//! Support-gated TSDF volumetric fusion producing welded, outward-oriented **`gaia::IndexedMesh`**
//! via **`gaia::MarchingTetrahedra`**.

use gaia::IndexedMesh;
use gaia::domain::geometry::isosurface::{Interior, MarchingTetrahedra};
use gaia::infrastructure::io::ply::write_ply;
use leto::Vector3;
use theia_core::{CameraModel, CameraPose, Result, RgbImage, TheiaError};

/// Dense truncated signed distance field (`TSDF`) volume with per-voxel weights and RGB colors.
#[derive(Clone, Debug)]
pub struct TsdfVolume {
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// World-space minimum corner `[x, y, z]`.
    pub origin: Vector3<f64>,
    /// Isotropic voxel size.
    pub voxel_size: f64,
    /// Truncation distance.
    pub truncation: f64,
    /// Truncated signed distances `[-1, 1]`.
    pub tsdf: Vec<f32>,
    /// Accumulated observation weights.
    pub weights: Vec<f32>,
    /// Accumulated RGB sums `[r, g, b]` weighted by observation weight.
    pub color_sum: Vec<[f32; 3]>,
}

impl TsdfVolume {
    /// Fallibly allocate an empty unmeasured TSDF volume, checking for dimension/allocation overflow.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if `dims[0] * dims[1] * dims[2]` overflows or fails to allocate.
    pub fn try_new(
        dims: [usize; 3],
        origin: Vector3<f64>,
        voxel_size: f64,
        truncation: f64,
    ) -> Result<Self> {
        let n = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or(TheiaError::Numerical("TSDF volume dimension overflow"))?;
        let vs = if voxel_size.is_finite() && voxel_size > 0.0 {
            voxel_size
        } else {
            1.0
        };
        let tr = if truncation.is_finite() && truncation > 0.0 {
            truncation.max(vs)
        } else {
            vs
        };
        let mut tsdf = Vec::new();
        tsdf.try_reserve_exact(n)
            .map_err(|_| TheiaError::Numerical("TSDF volume allocation failed"))?;
        tsdf.resize(n, 1.0_f32);
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(n)
            .map_err(|_| TheiaError::Numerical("TSDF volume allocation failed"))?;
        weights.resize(n, 0.0_f32);
        let mut color_sum = Vec::new();
        color_sum
            .try_reserve_exact(n)
            .map_err(|_| TheiaError::Numerical("TSDF volume allocation failed"))?;
        color_sum.resize(n, [0.0_f32; 3]);
        Ok(Self {
            dims,
            origin,
            voxel_size: vs,
            truncation: tr,
            tsdf,
            weights,
            color_sum,
        })
    }

    /// Allocate an empty unmeasured TSDF volume, falling back to an empty `[0, 0, 0]` volume on overflow.
    #[must_use]
    pub fn new(dims: [usize; 3], origin: Vector3<f64>, voxel_size: f64, truncation: f64) -> Self {
        Self::try_new(dims, origin, voxel_size, truncation).unwrap_or_else(|_| Self {
            dims: [0, 0, 0],
            origin,
            voxel_size: if voxel_size.is_finite() && voxel_size > 0.0 {
                voxel_size
            } else {
                1.0
            },
            truncation: if truncation.is_finite() && truncation > 0.0 {
                truncation
            } else {
                1.0
            },
            tsdf: Vec::new(),
            weights: Vec::new(),
            color_sum: Vec::new(),
        })
    }

    #[inline]
    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    fn gradient_at(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        let [nx, ny, nz] = self.dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return [0.0; 3];
        }
        let sample = |ii: usize, jj: usize, kk: usize| -> f64 {
            f64::from(self.tsdf[self.index(ii, jj, kk)])
        };
        let gx = sample((i + 1).min(nx - 1), j, k) - sample(i.saturating_sub(1), j, k);
        let gy = sample(i, (j + 1).min(ny - 1), k) - sample(i, j.saturating_sub(1), k);
        let gz = sample(i, j, (k + 1).min(nz - 1)) - sample(i, j, k.saturating_sub(1));
        [gx, gy, gz]
    }

    /// Integrate a single camera Z-depth map (and optional RGB image) into the TSDF volume.
    pub fn integrate<C: CameraModel<f64>>(
        &mut self,
        cam: &C,
        pose: &CameraPose,
        depth: &[f32],
        width: u32,
        height: u32,
        rgb: Option<&RgbImage>,
    ) {
        if width == 0
            || height == 0
            || depth.len() < (width as usize).saturating_mul(height as usize)
        {
            return;
        }
        let p_origin = pose.transform_point(self.origin);
        let step_x = pose.r * Vector3::new(self.voxel_size, 0.0, 0.0);
        let step_y = pose.r * Vector3::new(0.0, self.voxel_size, 0.0);
        let step_z = pose.r * Vector3::new(0.0, 0.0, self.voxel_size);
        let w_f = f64::from(width);
        let h_f = f64::from(height);
        let w_max = f64::from(width - 1);
        let h_max = f64::from(height - 1);
        let inv_trunc = 1.0 / self.truncation;
        let rgb_raw = rgb.map(RgbImage::as_raw);
        let [nx, ny, nz] = self.dims;
        let mut p_slice = p_origin;
        for k in 0..nz {
            let mut p_row = p_slice;
            let k_off = k * ny * nx;
            for j in 0..ny {
                let mut pc = p_row;
                let j_off = k_off + j * nx;
                for i in 0..nx {
                    if pc.z > 0.0
                        && let Some(uv) = cam.project(pc)
                        && uv.x.is_finite()
                        && uv.y.is_finite()
                        && uv.x >= 0.0
                        && uv.y >= 0.0
                        && uv.x < w_f
                        && uv.y < h_f
                    {
                        let u = uv.x.round().clamp(0.0, w_max) as u32;
                        let v = uv.y.round().clamp(0.0, h_max) as u32;
                        let pix_idx = (v * width + u) as usize;
                        let d_obs = depth[pix_idx];
                        if d_obs.is_finite() && d_obs > 0.0 {
                            let sdf = f64::from(d_obs) - pc.z;
                            if sdf >= -self.truncation {
                                let tsdf_val = (sdf * inv_trunc).min(1.0) as f32;
                                let idx = j_off + i;
                                let w_old = self.weights[idx];
                                let w_new = w_old + 1.0;
                                self.tsdf[idx] = (self.tsdf[idx] * w_old + tsdf_val) / w_new;
                                self.weights[idx] = w_new;
                                if let Some(raw) = rgb_raw {
                                    let ro = pix_idx * 3;
                                    if ro + 2 < raw.len() {
                                        self.color_sum[idx][0] += f32::from(raw[ro]);
                                        self.color_sum[idx][1] += f32::from(raw[ro + 1]);
                                        self.color_sum[idx][2] += f32::from(raw[ro + 2]);
                                    }
                                }
                            }
                        }
                    }
                    pc += step_x;
                }
                p_row += step_y;
            }
            p_slice += step_z;
        }
    }

    /// Extract a welded, outward-oriented support-gated triangle surface as **`gaia::IndexedMesh<f64>`**.
    ///
    /// Skips any cell containing an unmeasured voxel (`weight < min_support`), welds shared
    /// vertices across canonical grid edges, and orients every triangle consistently with the
    /// positive TSDF gradient (pointing toward free space / the camera).
    #[must_use]
    pub fn extract_mesh(&self, min_support: f32) -> IndexedMesh<f64> {
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ];
        let mut extractor = MarchingTetrahedra::<usize, f64>::new(Interior::Below);
        let [nx, ny, nz] = self.dims;
        if nx < 2 || ny < 2 || nz < 2 {
            return extractor.finish();
        }

        for k in 0..nz - 1 {
            for j in 0..ny - 1 {
                for i in 0..nx - 1 {
                    let mut vals = [0.0_f32; 8];
                    let mut idxs = [0usize; 8];
                    let mut valid = true;
                    let mut has_neg = false;
                    let mut has_pos = false;
                    for c in 0..8 {
                        let [di, dj, dk] = CORNERS[c];
                        let idx = self.index(i + di, j + dj, k + dk);
                        if self.weights[idx] < min_support {
                            valid = false;
                            break;
                        }
                        let v = self.tsdf[idx];
                        if v < 0.0 {
                            has_neg = true;
                        } else {
                            has_pos = true;
                        }
                        idxs[c] = idx;
                        vals[c] = v;
                    }
                    // Skip cells with missing support or no zero crossing before building positions/gradients.
                    if !(valid && has_neg && has_pos) {
                        continue;
                    }
                    let mut pts = [[0.0_f64; 3]; 8];
                    for (c, pt) in pts.iter_mut().enumerate() {
                        let [di, dj, dk] = CORNERS[c];
                        *pt = [
                            self.origin.x + (i + di) as f64 * self.voxel_size,
                            self.origin.y + (j + dj) as f64 * self.voxel_size,
                            self.origin.z + (k + dk) as f64 * self.voxel_size,
                        ];
                    }
                    let cell_grad = self.gradient_at(i, j, k);
                    extractor.extract_cell(idxs, pts, vals, cell_grad);
                }
            }
        }
        extractor.finish()
    }
}

/// Serialize a [`gaia::IndexedMesh`] to ASCII PLY format via **`gaia::infrastructure::io::ply::write_ply`**.
#[must_use]
pub fn export_mesh_ply(mesh: &IndexedMesh<f64>) -> String {
    let mut buf = Vec::new();
    let _ = write_ply(&mut buf, mesh);
    String::from_utf8(buf).unwrap_or_default()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::Pinhole;

    #[test]
    fn tsdf_integrates_frontoparallel_plane_and_extracts_welded_oriented_mesh() {
        let cam = Pinhole::try_new(100.0, 100.0, 32.0, 32.0).unwrap();
        let pose = CameraPose::identity();
        let depth = vec![2.0_f32; 64 * 64];
        let mut vol = TsdfVolume::new([16, 16, 16], Vector3::new(-0.5, -0.5, 1.5), 0.1, 0.25);
        // Guard short depth slices safely
        vol.integrate(&cam, &pose, &depth[..10], 64, 64, None);
        vol.integrate(&cam, &pose, &depth, 64, 64, None);
        let mesh = vol.extract_mesh(1.0);
        assert!(mesh.face_count() > 20, "faces={}", mesh.face_count());
        assert!(
            mesh.vertex_count() < mesh.face_count() * 2,
            "expected welded vertices: v={} f={}",
            mesh.vertex_count(),
            mesh.face_count()
        );
        // All triangle normals should face the camera (-Z direction since SDF decreases with +Z).
        let positions: Vec<_> = mesh.vertices.iter().map(|(_, v)| v.position).collect();
        for f in mesh.faces.iter() {
            let a = positions[f.vertices[0].as_usize()];
            let b = positions[f.vertices[1].as_usize()];
            let c = positions[f.vertices[2].as_usize()];
            let nz = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            assert!(nz < 0.0, "inverted normal nz={nz}");
        }
        let ply = export_mesh_ply(&mesh);
        assert!(ply.starts_with("ply\n"));
        assert!(TsdfVolume::try_new([usize::MAX, 2, 2], Vector3::zeros(), 0.1, 0.2).is_err());
    }
}
