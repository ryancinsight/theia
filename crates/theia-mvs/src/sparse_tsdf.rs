//! Block-hashed sparse TSDF fusion (Nießner et al. `VoxelHashing`, `8×8×8` blocks), `gaia` mesh
//! cleanup (`retain_largest_component` + `smooth_taubin`), and occlusion-aware vertex coloring.

use gaia::IndexedMesh;
use gaia::domain::geometry::isosurface::{Interior, MarchingTetrahedra};
use gaia::domain::mesh::indexed::smooth::TaubinSmoothing;
use leto::{Point2, Vector3};
use std::collections::HashMap;
use theia_core::{CameraModel, CameraPose, RgbImage};

const BLOCK_SIDE: usize = 8;
const BLOCK_VOXELS: usize = BLOCK_SIDE * BLOCK_SIDE * BLOCK_SIDE;

/// Configuration for [`SparseTsdfVolume`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseTsdfConfig {
    /// Isotropic voxel size (e.g. mm or m).
    pub voxel_size: f64,
    /// Truncation band distance (clamped to `>= voxel_size`).
    pub truncation: f64,
    /// Maximum number of `8×8×8` voxel blocks allowed in memory (prevents OOM on unbounded scenes).
    pub max_blocks: usize,
    /// Maximum accumulated observation weight per voxel.
    pub max_weight: f32,
}

impl Default for SparseTsdfConfig {
    fn default() -> Self {
        Self {
            voxel_size: 2.0,
            truncation: 6.0,
            max_blocks: 16_384,
            max_weight: 64.0,
        }
    }
}

/// Contiguous `8×8×8` voxel slab storing TSDF distances and observation weights.
#[derive(Clone, Debug)]
struct VoxelBlock {
    tsdf: [f32; BLOCK_VOXELS],
    weight: [f32; BLOCK_VOXELS],
}

impl Default for VoxelBlock {
    fn default() -> Self {
        Self {
            tsdf: [1.0_f32; BLOCK_VOXELS],
            weight: [0.0_f32; BLOCK_VOXELS],
        }
    }
}

/// Memory-bounded block-hashed sparse TSDF volume producing welded, outward-oriented
/// **`gaia::IndexedMesh<f64>`** surfaces at sub-millimetre resolution.
#[derive(Clone, Debug)]
pub struct SparseTsdfVolume {
    cfg: SparseTsdfConfig,
    inv_voxel: f64,
    inv_trunc: f64,
    blocks: Vec<VoxelBlock>,
    index: HashMap<[i32; 3], u32>,
}

impl SparseTsdfVolume {
    /// Construct an empty sparse TSDF volume with strict block budget `cfg.max_blocks`.
    #[must_use]
    pub fn new(cfg: SparseTsdfConfig) -> Self {
        let vs = if cfg.voxel_size.is_finite() && cfg.voxel_size > 0.0 {
            cfg.voxel_size
        } else {
            1.0
        };
        let tr = if cfg.truncation.is_finite() && cfg.truncation > 0.0 {
            cfg.truncation.max(vs)
        } else {
            vs * 3.0
        };
        Self {
            cfg: SparseTsdfConfig {
                voxel_size: vs,
                truncation: tr,
                max_blocks: cfg.max_blocks.max(1),
                max_weight: cfg.max_weight.max(1.0),
            },
            inv_voxel: 1.0 / vs,
            inv_trunc: 1.0 / tr,
            blocks: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// Number of allocated `8×8×8` voxel blocks.
    #[must_use]
    pub fn allocated_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Total number of allocated voxels (`allocated_blocks() * 512`).
    #[must_use]
    pub fn allocated_voxels(&self) -> usize {
        self.blocks.len() * BLOCK_VOXELS
    }

    #[inline]
    fn block_coord(vi: i32, vj: i32, vk: i32) -> ([i32; 3], usize) {
        let bx = vi.div_euclid(BLOCK_SIDE as i32);
        let by = vj.div_euclid(BLOCK_SIDE as i32);
        let bz = vk.div_euclid(BLOCK_SIDE as i32);
        let lx = vi.rem_euclid(BLOCK_SIDE as i32) as usize;
        let ly = vj.rem_euclid(BLOCK_SIDE as i32) as usize;
        let lz = vk.rem_euclid(BLOCK_SIDE as i32) as usize;
        ([bx, by, bz], (lz * BLOCK_SIDE + ly) * BLOCK_SIDE + lx)
    }

    #[inline]
    fn ensure_block(&mut self, bcoord: [i32; 3]) -> Option<u32> {
        if let Some(&id) = self.index.get(&bcoord) {
            return Some(id);
        }
        if self.blocks.len() >= self.cfg.max_blocks {
            return None;
        }
        let id = u32::try_from(self.blocks.len()).ok()?;
        self.blocks.push(VoxelBlock::default());
        self.index.insert(bcoord, id);
        Some(id)
    }

    #[inline]
    fn get_voxel(&self, vi: i32, vj: i32, vk: i32) -> Option<(f32, f32)> {
        let (bc, local) = Self::block_coord(vi, vj, vk);
        let &bid = self.index.get(&bc)?;
        let blk = &self.blocks[bid as usize];
        Some((blk.tsdf[local], blk.weight[local]))
    }

    /// Integrate a calibrated camera Z-depth map by allocating only `8×8×8` blocks intersecting
    /// each valid pixel's truncated band `[d - trunc, d + trunc]`, then updating touched blocks.
    #[allow(clippy::too_many_lines)]
    pub fn integrate<C: CameraModel<f64>>(
        &mut self,
        cam: &C,
        pose: &CameraPose,
        depth: &[f32],
        width: u32,
        height: u32,
    ) {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 || depth.len() < w.saturating_mul(h) {
            return;
        }
        let inv_r = pose.r.transpose();
        let cam_center = pose.center();
        let block_span_vox = BLOCK_SIDE as i32;
        let trunc = self.cfg.truncation;
        let inv_v = self.inv_voxel;

        // 1. Allocate blocks intersecting the surface truncation band (bounded by max_blocks).
        let mut touched = std::collections::HashSet::<u32>::new();
        for y in 0..h {
            let yf = y as f64;
            let row = y * w;
            for x in 0..w {
                let d_obs = depth[row + x];
                if !d_obs.is_finite() || d_obs <= 0.0 {
                    continue;
                }
                let Some(ray) = cam.unproject(Point2::new(x as f64, yf)) else {
                    continue;
                };
                if !ray.z.is_finite() || ray.z <= 1e-6 {
                    continue;
                }
                let d_f = f64::from(d_obs);
                let dir_w = inv_r * (ray * (1.0 / ray.z));
                let step = trunc * 0.5;
                let t_start = (d_f - trunc).max(0.0);
                let t_end = d_f + trunc;
                let mut t = t_start;
                while t <= t_end + 1e-9 {
                    let pw = cam_center + dir_w * t;
                    let bx = (pw.x * inv_v).floor() as i32;
                    let by = (pw.y * inv_v).floor() as i32;
                    let bz = (pw.z * inv_v).floor() as i32;
                    let bc = [
                        bx.div_euclid(block_span_vox),
                        by.div_euclid(block_span_vox),
                        bz.div_euclid(block_span_vox),
                    ];
                    if let Some(id) = self.ensure_block(bc) {
                        touched.insert(id);
                    }
                    t += step;
                }
            }
        }

        // 2. Project and fuse only voxels inside touched blocks.
        let vs = self.cfg.voxel_size;
        let step_x = pose.r * Vector3::new(vs, 0.0, 0.0);
        let step_y = pose.r * Vector3::new(0.0, vs, 0.0);
        let step_z = pose.r * Vector3::new(0.0, 0.0, vs);
        let inv_trunc = self.inv_trunc;
        let max_w = self.cfg.max_weight;
        let w_f = f64::from(width);
        let h_f = f64::from(height);
        let w_max = f64::from(width - 1);
        let h_max = f64::from(height - 1);

        let coord_by_id: Vec<([i32; 3], u32)> = self
            .index
            .iter()
            .filter_map(|(&bc, &id)| touched.contains(&id).then_some((bc, id)))
            .collect();

        for (bc, bid) in coord_by_id {
            let origin = Vector3::new(
                f64::from(bc[0] * block_span_vox) * vs,
                f64::from(bc[1] * block_span_vox) * vs,
                f64::from(bc[2] * block_span_vox) * vs,
            );
            let p0 = pose.transform_point(origin);
            let blk = &mut self.blocks[bid as usize];
            let mut pz = p0;
            for lz in 0..BLOCK_SIDE {
                let mut py = pz;
                let z_off = lz * BLOCK_SIDE * BLOCK_SIDE;
                for ly in 0..BLOCK_SIDE {
                    let mut pc = py;
                    let y_off = z_off + ly * BLOCK_SIDE;
                    for lx in 0..BLOCK_SIDE {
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
                            let d_obs = depth[(v * width + u) as usize];
                            if d_obs.is_finite() && d_obs > 0.0 {
                                let sdf = f64::from(d_obs) - pc.z;
                                if sdf >= -trunc {
                                    let val = (sdf * inv_trunc).min(1.0) as f32;
                                    let idx = y_off + lx;
                                    let w_old = blk.weight[idx];
                                    let w_new = (w_old + 1.0).min(max_w);
                                    blk.tsdf[idx] = (blk.tsdf[idx] * w_old + val) / (w_old + 1.0);
                                    blk.weight[idx] = w_new;
                                }
                            }
                        }
                        pc += step_x;
                    }
                    py += step_y;
                }
                pz += step_z;
            }
        }
    }

    fn gradient_at(&self, vi: i32, vj: i32, vk: i32) -> [f64; 3] {
        let s = |x: i32, y: i32, z: i32| -> f64 {
            f64::from(self.get_voxel(x, y, z).map_or(1.0, |v| v.0))
        };
        [
            s(vi + 1, vj, vk) - s(vi - 1, vj, vk),
            s(vi, vj + 1, vk) - s(vi, vj - 1, vk),
            s(vi, vj, vk + 1) - s(vi, vj, vk - 1),
        ]
    }

    /// Extract a welded, outward-oriented support-gated triangle surface as **`gaia::IndexedMesh<f64>`**.
    #[must_use]
    pub fn extract_mesh(&self, min_support: f32) -> IndexedMesh<f64> {
        const CORNERS: [[i32; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ];
        let mut extractor = MarchingTetrahedra::<[i32; 3], f64>::new(Interior::Below);
        let vs = self.cfg.voxel_size;
        let bs = BLOCK_SIDE as i32;

        let mut block_coords: Vec<[i32; 3]> = self.index.keys().copied().collect();
        block_coords.sort_unstable();
        for bc in block_coords {
            let ox = bc[0] * bs;
            let oy = bc[1] * bs;
            let oz = bc[2] * bs;
            for lz in 0..bs {
                for ly in 0..bs {
                    for lx in 0..bs {
                        let vi = ox + lx;
                        let vj = oy + ly;
                        let vk = oz + lz;
                        let mut c_idx = [[0i32; 3]; 8];
                        let mut c_val = [0.0_f32; 8];
                        let mut supported = true;
                        for ci in 0..8 {
                            let coord = [
                                vi + CORNERS[ci][0],
                                vj + CORNERS[ci][1],
                                vk + CORNERS[ci][2],
                            ];
                            if let Some((val, wt)) = self.get_voxel(coord[0], coord[1], coord[2])
                                && wt >= min_support
                            {
                                c_idx[ci] = coord;
                                c_val[ci] = val;
                            } else {
                                supported = false;
                                break;
                            }
                        }
                        if !supported {
                            continue;
                        }
                        if c_val.iter().all(|&v| v >= 0.0) || c_val.iter().all(|&v| v < 0.0) {
                            continue;
                        }
                        let mut pts = [[0.0_f64; 3]; 8];
                        for (pt, coord) in pts.iter_mut().zip(&c_idx) {
                            *pt = [
                                f64::from(coord[0]) * vs,
                                f64::from(coord[1]) * vs,
                                f64::from(coord[2]) * vs,
                            ];
                        }
                        let grad = self.gradient_at(vi, vj, vk);
                        extractor.extract_cell(c_idx, pts, c_val, grad);
                    }
                }
            }
        }
        extractor.finish()
    }
}

/// Clean an extracted **`gaia::IndexedMesh<f64>`** using `gaia`'s connected-component pruning
/// (`retain_largest_component`) and volume-preserving `smooth_taubin`.
pub fn clean_mesh_gaia(
    mesh: &mut IndexedMesh<f64>,
    keep_largest_component: bool,
    taubin_iterations: usize,
) {
    if keep_largest_component && mesh.faces.len() >= 4 {
        let _ = mesh.retain_largest_component();
    }
    if taubin_iterations > 0 && !mesh.faces.is_empty() {
        let params = TaubinSmoothing {
            iterations: taubin_iterations,
            ..TaubinSmoothing::default()
        };
        let _ = mesh.smooth_taubin(&params);
    }
}

/// Camera view input for occlusion-aware vertex coloring ([`color_mesh_vertices_occluded`]).
#[derive(Clone, Copy)]
pub struct ColorView<'a, C> {
    /// World-to-camera pose.
    pub pose: CameraPose,
    /// Full-resolution camera model matching `rgb`.
    pub cam: &'a C,
    /// Full-resolution RGB photo.
    pub rgb: &'a RgbImage,
    /// Optional depth map (at `depth_dims` resolution) for z-buffer occlusion gating.
    pub depth: Option<&'a [f32]>,
    /// `(width, height)` of `depth` (ignored when `depth` is `None`).
    pub depth_dims: (u32, u32),
}

/// Color mesh vertices in parallel using `moirai`, strictly gating out back-facing cameras
/// (`view_dir · n_world < min_normal_cos`) and occluded cameras (`|pc.z - depth| > depth_tol`).
/// Surviving samples are weighted by `cos(theta)` so frontal views dominate grazing views.
#[must_use]
pub fn color_mesh_vertices_occluded<C: CameraModel<f64> + Sync>(
    vertices: &[[f64; 3]],
    normals: &[[f64; 3]],
    views: &[ColorView<'_, C>],
    min_normal_cos: f64,
    depth_tol: f64,
) -> Vec<[u8; 3]> {
    let fallback = [169u8, 178, 190];
    if vertices.is_empty() || views.is_empty() {
        return vec![fallback; vertices.len()];
    }
    moirai::map_collect_index_with::<moirai::Parallel, _, _>(vertices.len(), |vi| {
        let pw = Vector3::from(vertices[vi]);
        let nw = normals.get(vi).copied().map(|n| {
            let v = Vector3::from(n);
            let len = v.norm();
            if len > 1e-8 {
                v * (1.0 / len)
            } else {
                Vector3::zeros()
            }
        });
        let (mut sr, mut sg, mut sb, mut wsum) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for view in views {
            let pc = view.pose.transform_point(pw);
            if !pc.z.is_finite() || pc.z <= 1e-3 {
                continue;
            }
            let cos_w = if let Some(n) = nw
                && n.norm_squared() > 0.5
            {
                let to_cam = view.pose.center() - pw;
                let dist = to_cam.norm();
                if dist <= 1e-6 {
                    continue;
                }
                let cos_theta = n.dot(to_cam * (1.0 / dist));
                if cos_theta < min_normal_cos {
                    continue;
                }
                cos_theta.max(1e-3)
            } else {
                1.0
            };
            let Some(uv) = view.cam.project(pc) else {
                continue;
            };
            let (fw, fh) = view.rgb.dimensions();
            if fw == 0 || fh == 0 {
                continue;
            }
            let px = uv.x.round() as i64;
            let py = uv.y.round() as i64;
            if px < 0 || py < 0 || (px as u32) >= fw || (py as u32) >= fh {
                continue;
            }
            if let Some(dm) = view.depth {
                let (dw, dh) = view.depth_dims;
                if dw > 0 && dh > 0 && dm.len() >= (dw as usize).saturating_mul(dh as usize) {
                    let dx = ((uv.x / f64::from(fw)) * f64::from(dw))
                        .round()
                        .clamp(0.0, f64::from(dw - 1)) as u32;
                    let dy = ((uv.y / f64::from(fh)) * f64::from(dh))
                        .round()
                        .clamp(0.0, f64::from(dh - 1)) as u32;
                    let d_obs = dm[(dy * dw + dx) as usize];
                    if !d_obs.is_finite() || (pc.z - f64::from(d_obs)).abs() > depth_tol {
                        continue;
                    }
                }
            }
            if let Some(p) = view.rgb.pixel(px as u32, py as u32) {
                sr += f64::from(p[0]) * cos_w;
                sg += f64::from(p[1]) * cos_w;
                sb += f64::from(p[2]) * cos_w;
                wsum += cos_w;
            }
        }
        if wsum > 0.0 {
            [
                (sr / wsum).round().clamp(0.0, 255.0) as u8,
                (sg / wsum).round().clamp(0.0, 255.0) as u8,
                (sb / wsum).round().clamp(0.0, 255.0) as u8,
            ]
        } else {
            fallback
        }
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{Pinhole, so3_exp};

    #[test]
    fn sparse_tsdf_recovers_submillimeter_sphere_with_bounded_memory() {
        let cam = Pinhole::try_new(90.0, 90.0, 32.0, 32.0).unwrap();
        let (w, h) = (64u32, 64u32);
        let radius = 15.0_f64;
        let center = Vector3::new(0.0, 0.0, 50.0);
        let mut vol = SparseTsdfVolume::new(SparseTsdfConfig {
            voxel_size: 1.0,
            truncation: 3.0,
            max_blocks: 4096,
            max_weight: 64.0,
        });

        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.3, 0.0)),
                Vector3::new(15.0, 0.0, 2.0),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.3, 0.0)),
                Vector3::new(-15.0, 0.0, 2.0),
            ),
        ];
        for pose in &poses {
            let mut depth = vec![f32::NAN; (w * h) as usize];
            let c_cam = pose.center();
            let inv_r = pose.r.transpose();
            for y in 0..h {
                for x in 0..w {
                    let ray = cam
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let dir = (inv_r * ray).normalize();
                    let oc = c_cam - center;
                    let b = oc.dot(dir);
                    let c = oc.dot(oc) - radius * radius;
                    let disc = b * b - c;
                    if disc >= 0.0 {
                        let t = -b - disc.sqrt();
                        if t > 1.0 {
                            let pw = c_cam + dir * t;
                            depth[(y * w + x) as usize] = pose.transform_point(pw).z as f32;
                        }
                    }
                }
            }
            vol.integrate(&cam, pose, &depth, w, h);
        }

        // Dense 40x40x40 = 64_000 voxels; sparse band should use far fewer.
        assert!(vol.allocated_blocks() > 0 && vol.allocated_blocks() <= 64);
        let mesh = vol.extract_mesh(2.0);
        assert!(mesh.vertices.len() > 100 && mesh.faces.len() > 100);
        let mut sq_err = 0.0_f64;
        for (_, v) in mesh.vertices.iter() {
            let p = Vector3::new(v.position.x, v.position.y, v.position.z);
            let e = (p - center).norm() - radius;
            sq_err += e * e;
        }
        let rms = (sq_err / mesh.vertices.len() as f64).sqrt();
        assert!(rms < 0.5, "sphere RMS={rms:.4} mm");
    }

    #[test]
    fn color_mesh_vertices_occluded_blocks_backside_bleed() {
        let cam = Pinhole::try_new(100.0, 100.0, 16.0, 16.0).unwrap();
        let red = RgbImage::from_pixel(32, 32, &[255, 0, 0]).unwrap();
        let blue = RgbImage::from_pixel(32, 32, &[0, 0, 255]).unwrap();
        let pose_front = CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 40.0));
        // Back camera rotated 180° around Y looking from +Z toward origin.
        let pose_back = CameraPose::new(
            so3_exp(Vector3::new(0.0, core::f64::consts::PI, 0.0)),
            Vector3::new(0.0, 0.0, 40.0),
        );
        let verts = [[0.0, 0.0, -5.0], [0.0, 0.0, 5.0]];
        let norms = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
        let views = [
            ColorView {
                pose: pose_front,
                cam: &cam,
                rgb: &red,
                depth: None,
                depth_dims: (0, 0),
            },
            ColorView {
                pose: pose_back,
                cam: &cam,
                rgb: &blue,
                depth: None,
                depth_dims: (0, 0),
            },
        ];
        let colors = color_mesh_vertices_occluded(&verts, &norms, &views, 0.2, 4.0);
        assert_eq!(colors[0], [255, 0, 0], "front vertex leaked blue!");
        assert_eq!(colors[1], [0, 0, 255], "back vertex leaked red!");
    }

    #[test]
    fn clean_mesh_gaia_drops_floater_component_and_preserves_main_shell() {
        let mut b = gaia::MeshBuilder::<f64>::new();
        // Main 2×2 quad patch (8 connected triangles, above gaia's min_keep = 4 threshold)
        let mut grid = [[None; 3]; 3];
        for (j, row) in grid.iter_mut().enumerate() {
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = Some(b.vertex_array([i as f64 * 5.0, j as f64 * 5.0, 0.0]));
            }
        }
        for j in 0..2 {
            for i in 0..2 {
                let (v00, v10) = (grid[j][i].unwrap(), grid[j][i + 1].unwrap());
                let (v01, v11) = (grid[j + 1][i].unwrap(), grid[j + 1][i + 1].unwrap());
                b.triangle(v00, v10, v11);
                b.triangle(v00, v11, v01);
            }
        }
        // Disconnected floater triangle
        let f0 = b.vertex_array([50.0, 50.0, 50.0]);
        let f1 = b.vertex_array([51.0, 50.0, 50.0]);
        let f2 = b.vertex_array([50.0, 51.0, 50.0]);
        b.triangle(f0, f1, f2);

        let mut mesh = b.build();
        assert_eq!(mesh.faces.len(), 9);
        clean_mesh_gaia(&mut mesh, true, 1);
        assert_eq!(mesh.faces.len(), 8);
    }

    #[test]
    fn sparse_tsdf_extract_mesh_is_bitwise_deterministic() {
        let cam = Pinhole::try_new(100.0, 100.0, 32.0, 32.0).unwrap();
        let depth = vec![20.0_f32; 64 * 64];
        let build_once = || {
            let mut vol = SparseTsdfVolume::new(SparseTsdfConfig {
                voxel_size: 1.5,
                truncation: 4.5,
                max_blocks: 1024,
                max_weight: 32.0,
            });
            vol.integrate(&cam, &CameraPose::identity(), &depth, 64, 64);
            vol.extract_mesh(0.5)
        };
        let m1 = build_once();
        let m2 = build_once();
        assert!(!m1.vertices.is_empty());
        assert_eq!(m1.vertices.len(), m2.vertices.len());
        assert_eq!(m1.faces.len(), m2.faces.len());
        for ((_, a), (_, b)) in m1.vertices.iter().zip(m2.vertices.iter()) {
            assert_eq!(a.position.x.to_bits(), b.position.x.to_bits());
            assert_eq!(a.position.y.to_bits(), b.position.y.to_bits());
            assert_eq!(a.position.z.to_bits(), b.position.z.to_bits());
        }
        for (fa, fb) in m1.faces.iter().zip(m2.faces.iter()) {
            assert_eq!(fa.vertices, fb.vertices);
        }
    }

    #[test]
    fn sparse_tsdf_has_no_degenerate_triangles_and_consistent_outward_normals() {
        let cam = Pinhole::try_new(100.0, 100.0, 32.0, 32.0).unwrap();
        let depth = vec![20.0_f32; 64 * 64];
        let mut vol = SparseTsdfVolume::new(SparseTsdfConfig {
            voxel_size: 1.5,
            truncation: 4.5,
            max_blocks: 1024,
            max_weight: 32.0,
        });
        vol.integrate(&cam, &CameraPose::identity(), &depth, 64, 64);
        let mesh = vol.extract_mesh(0.5);
        assert!(!mesh.faces.is_empty());
        let positions: Vec<_> = mesh.vertices.iter().map(|(_, v)| v.position).collect();
        for face in mesh.faces.iter() {
            let p0 = positions[face.vertices[0].as_usize()];
            let p1 = positions[face.vertices[1].as_usize()];
            let p2 = positions[face.vertices[2].as_usize()];
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let n = e1.cross(e2);
            let area2 = n.norm_squared();
            assert!(area2 >= 1e-18, "degenerate triangle found: area2={area2}");
            assert!(
                n.z < 0.0,
                "expected outward normal pointing toward camera (-Z), got {n:?}"
            );
        }
    }
}
