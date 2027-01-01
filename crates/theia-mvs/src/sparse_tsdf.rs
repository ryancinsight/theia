//! Block-hashed sparse TSDF fusion (Nießner et al. `VoxelHashing`, `8×8×8` blocks), `gaia` mesh
//! cleanup (`retain_largest_component` + `smooth_taubin`), and occlusion-aware vertex coloring.

use core::hash::{BuildHasherDefault, Hasher};
use gaia::IndexedMesh;
use gaia::domain::geometry::isosurface::{Interior, MarchingTetrahedra};
use gaia::domain::mesh::indexed::smooth::TaubinSmoothing;
use leto::{Point2, Vector3};
use std::collections::HashMap;
use theia_core::{CameraModel, CameraPose};

/// Fast deterministic spatial hasher for `[i32; 3]` voxel-block coordinates (zero external crate).
#[derive(Clone, Debug, Default)]
struct VoxelCoordHasher(u64);

impl Hasher for VoxelCoordHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x517C_C1B7_2722_0A95) ^ u64::from(b);
        }
        self.0 = h;
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.0 = self.0.wrapping_mul(0x517C_C1B7_2722_0A95) ^ u64::from(i.cast_unsigned());
    }
}

type VoxelIndex = HashMap<[i32; 3], u32, BuildHasherDefault<VoxelCoordHasher>>;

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
    block_coords: Vec<[i32; 3]>,
    index: VoxelIndex,
    touched: Vec<bool>,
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
            block_coords: Vec::new(),
            index: HashMap::default(),
            touched: Vec::new(),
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
        self.block_coords.push(bcoord);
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
    pub fn integrate<C: CameraModel<f64>>(
        &mut self,
        cam: &C,
        pose: &CameraPose,
        depth: &[f32],
        width: u32,
        height: u32,
    ) {
        self.integrate_with_normals(cam, pose, depth, None, width, height);
    }

    fn mark_touched_blocks<C: CameraModel<f64>>(
        &mut self,
        cam: &C,
        pose: &CameraPose,
        depth: &[f32],
        w: usize,
        h: usize,
    ) {
        let inv_r = pose.r.transpose();
        let cam_center = pose.center();
        let block_span_vox = BLOCK_SIDE as i32;
        let trunc = self.cfg.truncation;
        let inv_v = self.inv_voxel;
        let mut touched = core::mem::take(&mut self.touched);
        touched.clear();
        touched.resize(self.blocks.len(), false);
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
                let mut t = (d_f - trunc).max(0.0);
                let t_end = d_f + trunc;
                while t <= t_end + 1e-9 {
                    let pw = cam_center + dir_w * t;
                    let bc = [
                        ((pw.x * inv_v).floor() as i32).div_euclid(block_span_vox),
                        ((pw.y * inv_v).floor() as i32).div_euclid(block_span_vox),
                        ((pw.z * inv_v).floor() as i32).div_euclid(block_span_vox),
                    ];
                    if let Some(id) = self.ensure_block(bc) {
                        let iu = id as usize;
                        if iu >= touched.len() {
                            touched.resize(iu + 1, false);
                        }
                        touched[iu] = true;
                    }
                    t += step;
                }
            }
        }
        self.touched = touched;
    }

    /// Integrate a calibrated camera Z-depth map with optional camera-frame unit surface normals.
    ///
    /// Uses edge-preserving bilinear depth interpolation (falling back to nearest at discontinuities
    /// `> truncation`). When `normals` are supplied, voxel updates are weighted by viewing-angle
    /// cosine `(-ray_unit · normal_cam)` and grazing observations (`< 0.15`) are rejected.
    pub fn integrate_with_normals<C: CameraModel<f64>>(
        &mut self,
        cam: &C,
        pose: &CameraPose,
        depth: &[f32],
        normals: Option<&[[f32; 3]]>,
        width: u32,
        height: u32,
    ) {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 || depth.len() < w.saturating_mul(h) {
            return;
        }
        self.mark_touched_blocks(cam, pose, depth, w, h);
        if !self.touched.iter().any(|&flag| flag) {
            return;
        }

        let block_span_vox = BLOCK_SIDE as i32;
        let trunc = self.cfg.truncation;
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
        let block_coords = &self.block_coords;
        let touched_ref = &self.touched;
        let valid_normals = normals.filter(|n| n.len() >= w.saturating_mul(h));

        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            &mut self.blocks,
            1,
            |bid, blk_slice| {
                if !touched_ref.get(bid).copied().unwrap_or(false) {
                    return;
                }
                let bc = block_coords[bid];
                let blk = &mut blk_slice[0];
                let origin = Vector3::new(
                    f64::from(bc[0] * block_span_vox) * vs,
                    f64::from(bc[1] * block_span_vox) * vs,
                    f64::from(bc[2] * block_span_vox) * vs,
                );
                let p0 = pose.transform_point(origin);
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
                                let d_obs = Self::sample_depth_edge_preserving(
                                    depth, w, h, uv.x, uv.y, trunc,
                                );
                                if let Some(d_obs) = d_obs {
                                    let obs_w = Self::normal_weight(
                                        valid_normals,
                                        w,
                                        uv.x.round().clamp(0.0, w_max) as usize,
                                        uv.y.round().clamp(0.0, h_max) as usize,
                                        pc,
                                    );
                                    if obs_w > 0.0 {
                                        let sdf = d_obs - pc.z;
                                        if sdf >= -trunc {
                                            let tsdf_f = (sdf * inv_trunc).min(1.0);
                                            let prox_w =
                                                (1.0 - 0.5 * tsdf_f.abs()).max(0.25) as f32;
                                            let eff_w = obs_w * prox_w;
                                            let val = tsdf_f as f32;
                                            let idx = y_off + lx;
                                            let w_old = blk.weight[idx];
                                            let w_sum = w_old + eff_w;
                                            let w_new = w_sum.min(max_w);
                                            blk.tsdf[idx] =
                                                (blk.tsdf[idx] * w_old + val * eff_w) / w_sum;
                                            blk.weight[idx] = w_new;
                                        }
                                    }
                                }
                            }
                            pc += step_x;
                        }
                        py += step_y;
                    }
                    pz += step_z;
                }
            },
        );
    }

    #[inline]
    fn sample_depth_edge_preserving(
        depth: &[f32],
        w: usize,
        h: usize,
        x: f64,
        y: f64,
        trunc: f64,
    ) -> Option<f64> {
        let x0 = x.floor().clamp(0.0, (w - 1) as f64) as usize;
        let y0 = y.floor().clamp(0.0, (h - 1) as f64) as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let d00 = f64::from(depth[y0 * w + x0]);
        let d10 = f64::from(depth[y0 * w + x1]);
        let d01 = f64::from(depth[y1 * w + x0]);
        let d11 = f64::from(depth[y1 * w + x1]);
        if d00.is_finite()
            && d00 > 0.0
            && d10.is_finite()
            && d10 > 0.0
            && d01.is_finite()
            && d01 > 0.0
            && d11.is_finite()
            && d11 > 0.0
        {
            let d_min = d00.min(d10).min(d01).min(d11);
            let d_max = d00.max(d10).max(d01).max(d11);
            if d_max - d_min <= trunc {
                let fx = x - x0 as f64;
                let fy = y - y0 as f64;
                let top = d00 * (1.0 - fx) + d10 * fx;
                let bot = d01 * (1.0 - fx) + d11 * fx;
                return Some(top * (1.0 - fy) + bot * fy);
            }
        }
        let nx = x.round().clamp(0.0, (w - 1) as f64) as usize;
        let ny = y.round().clamp(0.0, (h - 1) as f64) as usize;
        let dn = f64::from(depth[ny * w + nx]);
        (dn.is_finite() && dn > 0.0).then_some(dn)
    }

    #[inline]
    fn normal_weight(
        normals: Option<&[[f32; 3]]>,
        w: usize,
        u: usize,
        v: usize,
        pc: Vector3<f64>,
    ) -> f32 {
        let Some(norms) = normals else {
            return 1.0;
        };
        let n = norms[v * w + u];
        if !n.iter().all(|c| c.is_finite()) {
            return 0.0;
        }
        let nc = Vector3::new(f64::from(n[0]), f64::from(n[1]), f64::from(n[2]));
        let n_len = nc.norm();
        let p_len = pc.norm();
        if n_len <= 1e-6 || p_len <= 1e-6 {
            return 0.0;
        }
        let cos_theta = -(pc.dot(nc)) / (p_len * n_len);
        if cos_theta < 0.15 {
            0.0
        } else {
            cos_theta.min(1.0) as f32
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

    #[inline]
    fn sample_cell_corners(
        &self,
        nbr: [Option<u32>; 8],
        blk0: &VoxelBlock,
        local: [usize; 3],
        min_support: f32,
    ) -> Option<[f32; 8]> {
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
        let [lx, ly, lz] = local;
        let mut c_val = [0.0_f32; 8];
        if lx + 1 < BLOCK_SIDE && ly + 1 < BLOCK_SIDE && lz + 1 < BLOCK_SIDE {
            // Interior fast path: all 8 corners live inside `blk0`.
            let i000 = (lz * BLOCK_SIDE + ly) * BLOCK_SIDE + lx;
            let idx8 = [
                i000,
                i000 + 1,
                i000 + BLOCK_SIDE + 1,
                i000 + BLOCK_SIDE,
                i000 + BLOCK_SIDE * BLOCK_SIDE,
                i000 + BLOCK_SIDE * BLOCK_SIDE + 1,
                i000 + BLOCK_SIDE * BLOCK_SIDE + BLOCK_SIDE + 1,
                i000 + BLOCK_SIDE * BLOCK_SIDE + BLOCK_SIDE,
            ];
            for (slot, k) in c_val.iter_mut().zip(idx8) {
                if blk0.weight[k] < min_support {
                    return None;
                }
                *slot = blk0.tsdf[k];
            }
            return Some(c_val);
        }
        for (slot, c) in c_val.iter_mut().zip(CORNERS) {
            let cx = lx + c[0];
            let cy = ly + c[1];
            let cz = lz + c[2];
            let bmask = usize::from(cx >= BLOCK_SIDE)
                | (usize::from(cy >= BLOCK_SIDE) << 1)
                | (usize::from(cz >= BLOCK_SIDE) << 2);
            let nbid = nbr[bmask]?;
            let idx = ((cz & 7) * BLOCK_SIDE + (cy & 7)) * BLOCK_SIDE + (cx & 7);
            let b = &self.blocks[nbid as usize];
            if b.weight[idx] < min_support {
                return None;
            }
            *slot = b.tsdf[idx];
        }
        Some(c_val)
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

        let mut block_entries: Vec<([i32; 3], u32)> = self
            .block_coords
            .iter()
            .enumerate()
            .map(|(id, &bc)| (bc, id as u32))
            .collect();
        block_entries.sort_unstable_by_key(|&(bc, _)| bc);

        for (bc, bid) in block_entries {
            let (ox, oy, oz) = (bc[0] * bs, bc[1] * bs, bc[2] * bs);
            // Cache the 8 (+x, +y, +z) neighbor block IDs once per block (zero HashMap lookups
            // inside the 8x8x8 voxel loop).
            let mut nbr = [None; 8];
            nbr[0] = Some(bid);
            for (mask, slot) in nbr.iter_mut().enumerate().skip(1) {
                let nbc = [
                    bc[0] + (mask & 1) as i32,
                    bc[1] + ((mask >> 1) & 1) as i32,
                    bc[2] + ((mask >> 2) & 1) as i32,
                ];
                *slot = self.index.get(&nbc).copied();
            }
            let blk0 = &self.blocks[bid as usize];
            for lz in 0..BLOCK_SIDE {
                let vk = oz + lz as i32;
                for ly in 0..BLOCK_SIDE {
                    let vj = oy + ly as i32;
                    for lx in 0..BLOCK_SIDE {
                        let Some(c_val) =
                            self.sample_cell_corners(nbr, blk0, [lx, ly, lz], min_support)
                        else {
                            continue;
                        };
                        if c_val.iter().all(|&v| v >= 0.0) || c_val.iter().all(|&v| v < 0.0) {
                            continue;
                        }
                        let vi = ox + lx as i32;
                        let mut c_idx = [[0i32; 3]; 8];
                        let mut pts = [[0.0_f64; 3]; 8];
                        for ci in 0..8 {
                            let coord = [
                                vi + CORNERS[ci][0],
                                vj + CORNERS[ci][1],
                                vk + CORNERS[ci][2],
                            ];
                            c_idx[ci] = coord;
                            pts[ci] = [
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

mod color;
pub use color::{
    ColorView, VertexColorConfig, color_mesh_vertices_occluded, color_mesh_vertices_with_config,
};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
