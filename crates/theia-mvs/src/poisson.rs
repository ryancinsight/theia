//! Pure-Atlas Screened Poisson surface reconstruction (Kazhdan & Hoppe, 2013).
//!
//! Architecture:
//! 1. **Oriented point extraction & voxel cleaning** ([`extract_oriented_points`],
//!    [`clean_oriented_points`]): outward camera-facing normal enforcement, grazing-angle
//!    rejection, spatial-hash weighted averaging, and dust-voxel pruning.
//! 2. **Stage 1 — Coarse global multigrid solve**: solves the SPD screened Poisson system
//!    `(-L + α W) χ = -∇·V` with zero-Neumann outer boundary on a dense `(2^coarse_depth + 1)^3`
//!    grid using V-cycle Red-Black Gauss-Seidel multigrid.
//! 3. **Stage 2 — Fine sparse `8×8×8` block-hashed narrow-band solve**: allocates a `±1` block
//!    band around input points at `N = 2^depth`, initializes from trilinearly interpolated coarse
//!    `χ_c`, pins missing-neighbor outer voxels, runs `moirai`-parallel split-parity Red-Black
//!    SOR, estimates sample-weighted isovalue and density quantile threshold, and extracts a
//!    welded outward-oriented [`gaia::IndexedMesh<f64>`] via [`MarchingTetrahedra`].
//!
//! **Sign convention:** for outward surface normals `N`, the indicator function `χ` is `< iso`
//! inside the object (matching `MarchingTetrahedra::new(Interior::Below)`) and `> iso` outside,
//! so `∇χ ≈ +N` and `(-L + α W) χ = -∇·V`.

use core::hash::{BuildHasherDefault, Hasher};
use gaia::IndexedMesh;
use gaia::domain::geometry::isosurface::{Interior, MarchingTetrahedra};
use leto::{Point2, Vector3};
use std::collections::HashMap;
use theia_core::CameraModel;

use crate::depth_filter::DepthView;

const BLOCK_SIDE: usize = 8;
const BLOCK_SIDE_I32: i32 = 8;
const BLOCK_VOXELS: usize = BLOCK_SIDE * BLOCK_SIDE * BLOCK_SIDE;
const BLOCK_HALF: usize = BLOCK_VOXELS / 2;
const NO_BLOCK: u32 = u32::MAX;

/// Fast deterministic spatial hasher for `[i32; 3]` voxel/block coordinates.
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

type BlockMap = HashMap<[i32; 3], u32, BuildHasherDefault<VoxelCoordHasher>>;

/// An oriented 3-D surface sample fed into Screened Poisson reconstruction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientedPoint {
    /// World-space 3-D point position.
    pub position: [f64; 3],
    /// Unit outward-facing surface normal.
    pub normal: [f64; 3],
    /// Positive sample confidence weight.
    pub weight: f64,
}

/// Configuration for [`extract_oriented_points`] and voxel-grid point cleaning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointCloudCleanConfig {
    /// Spatial-hash voxel size for merging duplicate/dense samples (`<= 0` disables voxel merging).
    pub voxel_size: f64,
    /// Minimum absolute viewing-angle cosine `|n · (cam_center - p)|` to retain a depth sample.
    pub min_view_cos: f64,
    /// Minimum sample count required in a voxel cell to survive dust pruning.
    pub min_samples_per_voxel: usize,
    /// Pixel subsampling stride (`>= 1`) when extracting from depth maps.
    pub pixel_stride: usize,
}

impl Default for PointCloudCleanConfig {
    fn default() -> Self {
        Self {
            voxel_size: 0.0,
            min_view_cos: 0.15,
            min_samples_per_voxel: 1,
            pixel_stride: 1,
        }
    }
}

/// Monomorphized 3-D splatting kernel used by [`reconstruct_screened_poisson_with`].
pub trait SplatKernel: Sync {
    /// Expected 1-D self-overlap integral `E[sum_k B(u - k)^2]` so area-normalized vector
    /// splatting produces unit indicator jump `Δχ ≈ 1.0` across grid resolutions.
    const SHEET_NORM: f64;

    /// Splat a sample at continuous grid coordinates `g = [gx, gy, gz]`, calling
    /// `f(ix, iy, iz, weight)` for every stencil node with positive weight.
    fn splat(g: [f64; 3], f: impl FnMut(i32, i32, i32, f64));
}

/// `2×2×2` trilinear splatting kernel (8 nodes).
#[derive(Clone, Copy, Debug, Default)]
pub struct TrilinearSplat;

impl SplatKernel for TrilinearSplat {
    const SHEET_NORM: f64 = 2.0 / 3.0;

    #[inline]
    fn splat(g: [f64; 3], mut f: impl FnMut(i32, i32, i32, f64)) {
        let bx = g[0].floor() as i32;
        let by = g[1].floor() as i32;
        let bz = g[2].floor() as i32;
        let fx = g[0] - f64::from(bx);
        let fy = g[1] - f64::from(by);
        let fz = g[2] - f64::from(bz);
        let wx = [1.0 - fx, fx];
        let wy = [1.0 - fy, fy];
        let wz = [1.0 - fz, fz];
        for (dz, &wz_v) in wz.iter().enumerate() {
            let iz = bz + dz as i32;
            for (dy, &wy_v) in wy.iter().enumerate() {
                let wyz = wy_v * wz_v;
                let iy = by + dy as i32;
                for (dx, &wx_v) in wx.iter().enumerate() {
                    let w = wx_v * wyz;
                    if w > 0.0 {
                        f(bx + dx as i32, iy, iz, w);
                    }
                }
            }
        }
    }
}

/// `3×3×3` quadratic B-spline splatting kernel (27 nodes, `C¹`-smooth divergence & density).
#[derive(Clone, Copy, Debug, Default)]
pub struct QuadraticBSplineSplat;

impl SplatKernel for QuadraticBSplineSplat {
    const SHEET_NORM: f64 = 11.0 / 20.0;

    #[inline]
    fn splat(g: [f64; 3], mut f: impl FnMut(i32, i32, i32, f64)) {
        #[inline]
        fn b2_weights(x: f64) -> (i32, [f64; 3]) {
            let c = (x + 0.5).floor() as i32;
            let u = x - f64::from(c);
            let wm = 0.5 * (0.5 - u) * (0.5 - u);
            let w0 = 0.75 - u * u;
            let wp = 0.5 * (0.5 + u) * (0.5 + u);
            (c - 1, [wm, w0, wp])
        }
        let (x0, wx) = b2_weights(g[0]);
        let (y0, wy) = b2_weights(g[1]);
        let (z0, wz) = b2_weights(g[2]);
        for (dz, &wz_v) in wz.iter().enumerate() {
            let iz = z0 + dz as i32;
            for (dy, &wy_v) in wy.iter().enumerate() {
                let wyz = wy_v * wz_v;
                let iy = y0 + dy as i32;
                for (dx, &wx_v) in wx.iter().enumerate() {
                    let w = wx_v * wyz;
                    if w > 0.0 {
                        f(x0 + dx as i32, iy, iz, w);
                    }
                }
            }
        }
    }
}

/// Configuration for Screened Poisson surface reconstruction ([`reconstruct_screened_poisson`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenedPoissonConfig {
    /// Fine grid resolution exponent (`N = 2^depth` cells across the padded bounding cube).
    pub depth: u32,
    /// Coarse dense multigrid resolution exponent (`(2^coarse_depth + 1)^3` nodes).
    pub coarse_depth: u32,
    /// Dimensionless Kazhdan-Hoppe point screening weight `α`.
    pub point_weight: f64,
    /// Lower quantile (`0.0..=1.0`) of point densities used to trim low-support ballooning caps.
    pub trim_density_quantile: f64,
    /// Hard minimum cell density threshold (maxed with the quantile threshold).
    pub min_density: f64,
    /// Over-relaxation factor for fine-grid Red-Black SOR (`1.0..2.0`).
    pub sor_omega: f64,
    /// Number of fine-grid Red-Black SOR iterations.
    pub fine_iterations: usize,
    /// Number of coarse-grid multigrid V-cycles.
    pub coarse_vcycles: usize,
    /// Fractional bounding-cube padding added on each side of the largest AABB extent.
    pub padding_fraction: f64,
    /// Maximum number of `8×8×8` fine narrow-band blocks allocated.
    pub max_blocks: usize,
}

impl Default for ScreenedPoissonConfig {
    fn default() -> Self {
        Self {
            depth: 8,
            coarse_depth: 6,
            point_weight: 4.0,
            trim_density_quantile: 0.05,
            min_density: 0.0,
            sor_omega: 1.55,
            fine_iterations: 40,
            coarse_vcycles: 12,
            padding_fraction: 0.12,
            max_blocks: 32_768,
        }
    }
}

/// Diagnostics returned alongside the reconstructed mesh from [`reconstruct_screened_poisson`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenedPoissonReport {
    /// Number of valid oriented input points processed.
    pub input_points: usize,
    /// Number of allocated `8×8×8` narrow-band blocks in the fine solve.
    pub active_blocks: usize,
    /// Fine-grid isotropic voxel size (world units).
    pub voxel_size: f64,
    /// Sample-weighted mean indicator isovalue extracted as the zero surface.
    pub isovalue: f64,
    /// Effective density threshold applied during surface trimming.
    pub density_threshold: f64,
    /// Relative `L2` residual norm `||b - A χ|| / ||b||` over interior fine voxels after SOR.
    pub residual_norm: f64,
    /// Vertex count of the output mesh.
    pub vertices: usize,
    /// Face (triangle) count of the output mesh.
    pub faces: usize,
}

#[inline]
fn valid_oriented_point(p: &OrientedPoint) -> Option<(Vector3<f64>, Vector3<f64>, f64)> {
    if !p.position.iter().all(|v| v.is_finite())
        || !p.normal.iter().all(|v| v.is_finite())
        || !p.weight.is_finite()
        || p.weight <= 0.0
    {
        return None;
    }
    let n = Vector3::new(p.normal[0], p.normal[1], p.normal[2]);
    let n_len = n.norm();
    if !n_len.is_finite() || n_len <= 1e-6 {
        return None;
    }
    Some((
        Vector3::new(p.position[0], p.position[1], p.position[2]),
        n * (1.0 / n_len),
        p.weight,
    ))
}

#[inline]
fn backproject_world<C: CameraModel<f64>>(
    view: &DepthView<'_, C>,
    x: usize,
    y: usize,
) -> Option<Vector3<f64>> {
    let w = view.width as usize;
    let d = view.depth[y * w + x];
    if !d.is_finite() || d <= 0.0 {
        return None;
    }
    let ray = view.cam.unproject(Point2::new(x as f64, y as f64))?;
    if !ray.z.is_finite() || ray.z <= 1e-6 {
        return None;
    }
    let p_cam = ray * (f64::from(d) / ray.z);
    let p_w = view.pose.r.transpose() * (p_cam - view.pose.t);
    (p_w.x.is_finite() && p_w.y.is_finite() && p_w.z.is_finite()).then_some(p_w)
}

fn estimate_depth_normal_world<C: CameraModel<f64>>(
    view: &DepthView<'_, C>,
    x: usize,
    y: usize,
    p_center: Vector3<f64>,
) -> Option<Vector3<f64>> {
    let w = view.width as usize;
    let h = view.height as usize;
    let p_r = if x + 1 < w {
        backproject_world(view, x + 1, y)
    } else {
        None
    };
    let p_l = if x > 0 {
        backproject_world(view, x - 1, y)
    } else {
        None
    };
    let p_d = if y + 1 < h {
        backproject_world(view, x, y + 1)
    } else {
        None
    };
    let p_u = if y > 0 {
        backproject_world(view, x, y - 1)
    } else {
        None
    };
    let dx = match (p_r, p_l) {
        (Some(r), Some(l)) => r - l,
        (Some(r), None) => r - p_center,
        (None, Some(l)) => p_center - l,
        (None, None) => return None,
    };
    let dy = match (p_d, p_u) {
        (Some(d), Some(u)) => d - u,
        (Some(d), None) => d - p_center,
        (None, Some(u)) => p_center - u,
        (None, None) => return None,
    };
    let n = dy.cross(dx);
    let len = n.norm();
    (len.is_finite() && len > 1e-9).then(|| n * (1.0 / len))
}

/// Extract outward-oriented, view-angle-filtered 3-D points from calibrated depth (and optional
/// normal) maps, optionally voxel-cleaned via [`clean_oriented_points`].
#[must_use]
pub fn extract_oriented_points<C: CameraModel<f64> + Sync>(
    views: &[DepthView<'_, C>],
    cfg: PointCloudCleanConfig,
) -> Vec<OrientedPoint> {
    if views.is_empty() {
        return Vec::new();
    }
    let stride = cfg.pixel_stride.max(1);
    let min_cos = cfg.min_view_cos.clamp(0.0, 1.0);

    let per_view: Vec<Vec<OrientedPoint>> =
        moirai::map_collect_index_with::<moirai::Parallel, _, _>(views.len(), |vi| {
            let rv = &views[vi];
            let w = rv.width as usize;
            let h = rv.height as usize;
            let n_pix = w.saturating_mul(h);
            if w == 0 || h == 0 || rv.depth.len() < n_pix {
                return Vec::new();
            }
            let valid_normals = rv.normals.filter(|n| n.len() >= n_pix);
            let inv_r = rv.pose.r.transpose();
            let cam_center = rv.pose.center();
            let mut pts = Vec::new();

            for y in (0..h).step_by(stride) {
                let row = y * w;
                for x in (0..w).step_by(stride) {
                    let Some(p_w) = backproject_world(rv, x, y) else {
                        continue;
                    };
                    let n_w = if let Some(norms) = valid_normals {
                        let raw = norms[row + x];
                        if !raw.iter().all(|v| v.is_finite()) {
                            continue;
                        }
                        let nc =
                            Vector3::new(f64::from(raw[0]), f64::from(raw[1]), f64::from(raw[2]));
                        let len = nc.norm();
                        if !len.is_finite() || len <= 1e-6 {
                            continue;
                        }
                        inv_r * (nc * (1.0 / len))
                    } else {
                        let Some(ne) = estimate_depth_normal_world(rv, x, y, p_w) else {
                            continue;
                        };
                        ne
                    };

                    let to_cam = cam_center - p_w;
                    let dist = to_cam.norm();
                    if !dist.is_finite() || dist <= 1e-9 {
                        continue;
                    }
                    let view_dir = to_cam * (1.0 / dist);
                    let mut n_out = n_w;
                    let mut cos_v = n_out.dot(view_dir);
                    if !cos_v.is_finite() {
                        continue;
                    }
                    if cos_v < 0.0 {
                        n_out = -n_out;
                        cos_v = -cos_v;
                    }
                    if cos_v < min_cos {
                        continue;
                    }
                    pts.push(OrientedPoint {
                        position: [p_w.x, p_w.y, p_w.z],
                        normal: [n_out.x, n_out.y, n_out.z],
                        weight: cos_v.clamp(0.0, 1.0),
                    });
                }
            }
            pts
        });

    let total: usize = per_view.iter().map(Vec::len).sum();
    let mut all = Vec::with_capacity(total);
    for mut chunk in per_view {
        all.append(&mut chunk);
    }

    if cfg.voxel_size > 0.0 || cfg.min_samples_per_voxel > 1 {
        clean_oriented_points(&all, cfg.voxel_size, cfg.min_samples_per_voxel)
    } else {
        all
    }
}

#[derive(Default)]
struct VoxelAcc {
    pos_sum: [f64; 3],
    norm_sum: [f64; 3],
    weight_sum: f64,
    count: usize,
}

/// Deduplicate and denoise an oriented point cloud using spatial-hash voxel averaging.
///
/// When `voxel_size > 0`, merges points falling in each `voxel_size`-cubed cell via weighted
/// position average and summed-then-normalized normal, pruning dust voxels with fewer than
/// `min_samples_per_voxel` samples. When `voxel_size <= 0`, filters to finite points with valid
/// normals and positive weights.
#[must_use]
pub fn clean_oriented_points(
    points: &[OrientedPoint],
    voxel_size: f64,
    min_samples_per_voxel: usize,
) -> Vec<OrientedPoint> {
    if points.is_empty() {
        return Vec::new();
    }
    if !voxel_size.is_finite() || voxel_size <= 0.0 {
        return points
            .iter()
            .filter_map(|p| {
                let (pos, n, w) = valid_oriented_point(p)?;
                Some(OrientedPoint {
                    position: [pos.x, pos.y, pos.z],
                    normal: [n.x, n.y, n.z],
                    weight: w,
                })
            })
            .collect();
    }

    let inv_v = 1.0 / voxel_size;
    let mut map: HashMap<[i32; 3], VoxelAcc, BuildHasherDefault<VoxelCoordHasher>> =
        HashMap::with_hasher(BuildHasherDefault::default());

    for p in points {
        let Some((pos, n, w)) = valid_oriented_point(p) else {
            continue;
        };
        let key = [
            (pos.x * inv_v).floor() as i32,
            (pos.y * inv_v).floor() as i32,
            (pos.z * inv_v).floor() as i32,
        ];
        let acc = map.entry(key).or_default();
        acc.pos_sum[0] += pos.x * w;
        acc.pos_sum[1] += pos.y * w;
        acc.pos_sum[2] += pos.z * w;
        acc.norm_sum[0] += n.x * w;
        acc.norm_sum[1] += n.y * w;
        acc.norm_sum[2] += n.z * w;
        acc.weight_sum += w;
        acc.count += 1;
    }

    let min_cnt = min_samples_per_voxel.max(1);
    let mut entries: Vec<([i32; 3], OrientedPoint)> = map
        .into_iter()
        .filter_map(|(k, acc)| {
            if acc.count < min_cnt || !acc.weight_sum.is_finite() || acc.weight_sum <= 0.0 {
                return None;
            }
            let n = Vector3::new(acc.norm_sum[0], acc.norm_sum[1], acc.norm_sum[2]);
            let nlen = n.norm();
            if !nlen.is_finite() || nlen <= 1e-6 {
                return None;
            }
            let inv_w = 1.0 / acc.weight_sum;
            let inv_n = 1.0 / nlen;
            Some((
                k,
                OrientedPoint {
                    position: [
                        acc.pos_sum[0] * inv_w,
                        acc.pos_sum[1] * inv_w,
                        acc.pos_sum[2] * inv_w,
                    ],
                    normal: [n.x * inv_n, n.y * inv_n, n.z * inv_n],
                    weight: acc.weight_sum,
                },
            ))
        })
        .collect();
    entries.sort_unstable_by_key(|&(k, _)| k);
    entries.into_iter().map(|(_, p)| p).collect()
}

// ============================================================================
// Stage 1 — Dense Coarse Global Multigrid Solver (zero-Neumann BC)
// ============================================================================

struct DenseGrid {
    n: usize, // nodes per axis = 2^level + 1
    u: Vec<f64>,
    rhs: Vec<f64>,
    scr: Vec<f64>,
}

impl DenseGrid {
    fn new(n: usize) -> Self {
        let len = n * n * n;
        Self {
            n,
            u: vec![0.0; len],
            rhs: vec![0.0; len],
            scr: vec![0.0; len],
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.n + y) * self.n + x
    }

    fn smooth_rbgs(&mut self, sweeps: usize) {
        let n = self.n;
        let stride_y = n;
        let stride_z = n * n;
        for _ in 0..sweeps {
            for color in 0..2 {
                for z in 0..n {
                    let z_off = z * stride_z;
                    let has_zm = z > 0;
                    let has_zp = z + 1 < n;
                    for y in 0..n {
                        let y_off = z_off + y * stride_y;
                        let has_ym = y > 0;
                        let has_yp = y + 1 < n;
                        let start_x = color ^ ((y + z) & 1);
                        let mut x = start_x;
                        while x < n {
                            let i = y_off + x;
                            let mut sum = 0.0;
                            let mut deg = 0.0;
                            if x > 0 {
                                sum += self.u[i - 1];
                                deg += 1.0;
                            }
                            if x + 1 < n {
                                sum += self.u[i + 1];
                                deg += 1.0;
                            }
                            if has_ym {
                                sum += self.u[i - stride_y];
                                deg += 1.0;
                            }
                            if has_yp {
                                sum += self.u[i + stride_y];
                                deg += 1.0;
                            }
                            if has_zm {
                                sum += self.u[i - stride_z];
                                deg += 1.0;
                            }
                            if has_zp {
                                sum += self.u[i + stride_z];
                                deg += 1.0;
                            }
                            let diag = deg + self.scr[i];
                            if diag > 0.0 {
                                self.u[i] = (sum + self.rhs[i]) / diag;
                            }
                            x += 2;
                        }
                    }
                }
            }
        }
    }

    fn compute_residual(&self, out: &mut [f64]) {
        let n = self.n;
        let stride_y = n;
        let stride_z = n * n;
        for z in 0..n {
            let z_off = z * stride_z;
            for y in 0..n {
                let y_off = z_off + y * stride_y;
                for x in 0..n {
                    let i = y_off + x;
                    let mut sum = 0.0;
                    let mut deg = 0.0;
                    if x > 0 {
                        sum += self.u[i - 1];
                        deg += 1.0;
                    }
                    if x + 1 < n {
                        sum += self.u[i + 1];
                        deg += 1.0;
                    }
                    if y > 0 {
                        sum += self.u[i - stride_y];
                        deg += 1.0;
                    }
                    if y + 1 < n {
                        sum += self.u[i + stride_y];
                        deg += 1.0;
                    }
                    if z > 0 {
                        sum += self.u[i - stride_z];
                        deg += 1.0;
                    }
                    if z + 1 < n {
                        sum += self.u[i + stride_z];
                        deg += 1.0;
                    }
                    out[i] = self.rhs[i] - ((deg + self.scr[i]) * self.u[i] - sum);
                }
            }
        }
    }

    #[inline]
    fn sample_trilinear(&self, gx: f64, gy: f64, gz: f64) -> f64 {
        let max_c = (self.n - 1) as f64;
        let cx = gx.clamp(0.0, max_c);
        let cy = gy.clamp(0.0, max_c);
        let cz = gz.clamp(0.0, max_c);
        let x0 = (cx.floor() as usize).min(self.n - 1);
        let y0 = (cy.floor() as usize).min(self.n - 1);
        let z0 = (cz.floor() as usize).min(self.n - 1);
        let x1 = (x0 + 1).min(self.n - 1);
        let y1 = (y0 + 1).min(self.n - 1);
        let z1 = (z0 + 1).min(self.n - 1);
        let fx = cx - x0 as f64;
        let fy = cy - y0 as f64;
        let fz = cz - z0 as f64;

        let u000 = self.u[self.idx(x0, y0, z0)];
        let u100 = self.u[self.idx(x1, y0, z0)];
        let u010 = self.u[self.idx(x0, y1, z0)];
        let u110 = self.u[self.idx(x1, y1, z0)];
        let u001 = self.u[self.idx(x0, y0, z1)];
        let u101 = self.u[self.idx(x1, y0, z1)];
        let u011 = self.u[self.idx(x0, y1, z1)];
        let u111 = self.u[self.idx(x1, y1, z1)];

        let c00 = u000 * (1.0 - fx) + u100 * fx;
        let c10 = u010 * (1.0 - fx) + u110 * fx;
        let c01 = u001 * (1.0 - fx) + u101 * fx;
        let c11 = u011 * (1.0 - fx) + u111 * fx;
        let c0 = c00 * (1.0 - fy) + c10 * fy;
        let c1 = c01 * (1.0 - fy) + c11 * fy;
        c0 * (1.0 - fz) + c1 * fz
    }
}

fn restrict_full_weighting(
    src: &[f64],
    n_fine: usize,
    dst: &mut [f64],
    n_coarse: usize,
    scale: f64,
) {
    let fw = [0.25_f64, 0.5, 0.25];
    let nf_i = n_fine as isize;
    let sy_f = n_fine;
    let sz_f = n_fine * n_fine;
    for cz in 0..n_coarse {
        let fz0 = (cz * 2) as isize;
        for cy in 0..n_coarse {
            let fy0 = (cy * 2) as isize;
            for cx in 0..n_coarse {
                let fx0 = (cx * 2) as isize;
                let mut num = 0.0;
                let mut den = 0.0;
                for dz in -1_isize..=1 {
                    let fz = fz0 + dz;
                    if fz < 0 || fz >= nf_i {
                        continue;
                    }
                    let wz = fw[(dz + 1) as usize];
                    let z_off = fz as usize * sz_f;
                    for dy in -1_isize..=1 {
                        let fy = fy0 + dy;
                        if fy < 0 || fy >= nf_i {
                            continue;
                        }
                        let wyz = wz * fw[(dy + 1) as usize];
                        let y_off = z_off + fy as usize * sy_f;
                        for dx in -1_isize..=1 {
                            let fx = fx0 + dx;
                            if fx < 0 || fx >= nf_i {
                                continue;
                            }
                            let w = wyz * fw[(dx + 1) as usize];
                            num += w * src[y_off + fx as usize];
                            den += w;
                        }
                    }
                }
                dst[(cz * n_coarse + cy) * n_coarse + cx] =
                    if den > 0.0 { scale * (num / den) } else { 0.0 };
            }
        }
    }
}

fn prolongate_add_trilinear(coarse: &[f64], n_coarse: usize, fine: &mut [f64], n_fine: usize) {
    let max_c = n_coarse - 1;
    let sy_c = n_coarse;
    let sz_c = n_coarse * n_coarse;
    for fz in 0..n_fine {
        let cz0 = (fz / 2).min(max_c);
        let cz1 = if fz.is_multiple_of(2) {
            cz0
        } else {
            (cz0 + 1).min(max_c)
        };
        let z0_off = cz0 * sz_c;
        let z1_off = cz1 * sz_c;
        for fy in 0..n_fine {
            let cy0 = (fy / 2).min(max_c);
            let cy1 = if fy.is_multiple_of(2) {
                cy0
            } else {
                (cy0 + 1).min(max_c)
            };
            let y00 = z0_off + cy0 * sy_c;
            let y10 = z0_off + cy1 * sy_c;
            let y01 = z1_off + cy0 * sy_c;
            let y11 = z1_off + cy1 * sy_c;
            let fine_row = (fz * n_fine + fy) * n_fine;
            for fx in 0..n_fine {
                let cx0 = (fx / 2).min(max_c);
                let cx1 = if fx.is_multiple_of(2) {
                    cx0
                } else {
                    (cx0 + 1).min(max_c)
                };
                let avg = 0.125
                    * (coarse[y00 + cx0]
                        + coarse[y00 + cx1]
                        + coarse[y10 + cx0]
                        + coarse[y10 + cx1]
                        + coarse[y01 + cx0]
                        + coarse[y01 + cx1]
                        + coarse[y11 + cx0]
                        + coarse[y11 + cx1]);
                fine[fine_row + fx] += avg;
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn solve_coarse_multigrid<K: SplatKernel>(
    points: &[(Vector3<f64>, Vector3<f64>, f64)],
    origin: Vector3<f64>,
    box_size: f64,
    coarse_depth: u32,
    point_weight: f64,
    vcycles: usize,
) -> DenseGrid {
    let coarse_cells = 1usize << coarse_depth;
    let n = coarse_cells + 1;
    let inv_h = coarse_cells as f64 / box_size;
    let len = n * n * n;

    // Pass 1: splat point weight density field `rho`.
    let mut rho = vec![0.0_f64; len];
    let n_i32 = n as i32;
    for &(pos, _, w) in points {
        let g = [
            (pos.x - origin.x) * inv_h,
            (pos.y - origin.y) * inv_h,
            (pos.z - origin.z) * inv_h,
        ];
        K::splat(g, |ix, iy, iz, kw| {
            if ix >= 0 && iy >= 0 && iz >= 0 && ix < n_i32 && iy < n_i32 && iz < n_i32 {
                let idx = (iz as usize * n + iy as usize) * n + ix as usize;
                rho[idx] += w * kw;
            }
        });
    }

    // Evaluate per-point density for area-normalized vector splatting.
    let mut rho_pts = Vec::with_capacity(points.len());
    let mut rho_sum = 0.0_f64;
    let mut rho_cnt = 0_usize;
    for &(pos, _, _) in points {
        let gx = ((pos.x - origin.x) * inv_h).clamp(0.0, (n - 1) as f64);
        let gy = ((pos.y - origin.y) * inv_h).clamp(0.0, (n - 1) as f64);
        let gz = ((pos.z - origin.z) * inv_h).clamp(0.0, (n - 1) as f64);
        let rp = sample_dense_trilinear(&rho, n, gx, gy, gz);
        rho_pts.push(rp);
        if rp > 0.0 {
            rho_sum += rp;
            rho_cnt += 1;
        }
    }
    let mean_rho = if rho_cnt > 0 {
        rho_sum / rho_cnt as f64
    } else {
        1.0
    };
    let min_rho_clamp = (0.25 * mean_rho).max(1e-9);

    // Pass 2: splat area-normalized outward normal vector field `V`.
    let mut vx = vec![0.0_f64; len];
    let mut vy = vec![0.0_f64; len];
    let mut vz = vec![0.0_f64; len];
    for (&(pos, norm, w), &rp) in points.iter().zip(&rho_pts) {
        let area_w = (w / rp.max(min_rho_clamp)) * K::SHEET_NORM;
        let g = [
            (pos.x - origin.x) * inv_h,
            (pos.y - origin.y) * inv_h,
            (pos.z - origin.z) * inv_h,
        ];
        K::splat(g, |ix, iy, iz, kw| {
            if ix >= 0 && iy >= 0 && iz >= 0 && ix < n_i32 && iy < n_i32 && iz < n_i32 {
                let idx = (iz as usize * n + iy as usize) * n + ix as usize;
                let s = area_w * kw;
                vx[idx] += s * norm.x;
                vy[idx] += s * norm.y;
                vz[idx] += s * norm.z;
            }
        });
    }

    // Build SPD linear system `(-L + scr) chi = -div(V)`.
    let mut top = DenseGrid::new(n);
    let sy = n;
    let sz = n * n;
    let scr_scale = point_weight.max(0.0) / (mean_rho.max(1e-9) * coarse_cells as f64);
    for z in 0..n {
        let z_off = z * sz;
        for y in 0..n {
            let y_off = z_off + y * sy;
            for x in 0..n {
                let i = y_off + x;
                let dvx = if x == 0 {
                    vx[i + 1] - vx[i]
                } else if x + 1 == n {
                    vx[i] - vx[i - 1]
                } else {
                    0.5 * (vx[i + 1] - vx[i - 1])
                };
                let dvy = if y == 0 {
                    vy[i + sy] - vy[i]
                } else if y + 1 == n {
                    vy[i] - vy[i - sy]
                } else {
                    0.5 * (vy[i + sy] - vy[i - sy])
                };
                let dvz = if z == 0 {
                    vz[i + sz] - vz[i]
                } else if z + 1 == n {
                    vz[i] - vz[i - sz]
                } else {
                    0.5 * (vz[i + sz] - vz[i - sz])
                };
                top.rhs[i] = -(dvx + dvy + dvz);
                top.scr[i] = rho[i] * scr_scale + if point_weight <= 0.0 { 1e-9 } else { 0.0 };
            }
        }
    }

    // Build multigrid hierarchy down to 5^3 (`depth = 2`).
    let mut levels: Vec<DenseGrid> = Vec::new();
    let mut residuals: Vec<Vec<f64>> = Vec::new();
    let mut cur_n = n;
    levels.push(top);
    residuals.push(vec![0.0_f64; len]);
    while cur_n > 5 {
        let next_n = (cur_n - 1) / 2 + 1;
        let mut next = DenseGrid::new(next_n);
        let prev = levels.last().map_or(&[][..], |g| &g.scr);
        restrict_full_weighting(prev, cur_n, &mut next.scr, next_n, 4.0);
        residuals.push(vec![0.0_f64; next_n * next_n * next_n]);
        levels.push(next);
        cur_n = next_n;
    }

    let n_levels = levels.len();
    for _ in 0..vcycles.max(1) {
        // Down-sweep.
        for lvl in 0..(n_levels - 1) {
            levels[lvl].smooth_rbgs(2);
            levels[lvl].compute_residual(&mut residuals[lvl]);
            let (nf, nc) = (levels[lvl].n, levels[lvl + 1].n);
            levels[lvl + 1].u.fill(0.0);
            restrict_full_weighting(&residuals[lvl], nf, &mut levels[lvl + 1].rhs, nc, 4.0);
        }
        // Coarsest solve.
        levels[n_levels - 1].smooth_rbgs(40);
        // Up-sweep.
        for lvl in (0..(n_levels - 1)).rev() {
            let (nc, nf) = (levels[lvl + 1].n, levels[lvl].n);
            let (left, right) = levels.split_at_mut(lvl + 1);
            prolongate_add_trilinear(&right[0].u, nc, &mut left[lvl].u, nf);
            left[lvl].smooth_rbgs(2);
        }
    }

    levels
        .into_iter()
        .next()
        .unwrap_or_else(|| DenseGrid::new(n))
}

#[inline]
fn sample_dense_trilinear(field: &[f64], n: usize, gx: f64, gy: f64, gz: f64) -> f64 {
    let max_c = (n - 1) as f64;
    let cx = gx.clamp(0.0, max_c);
    let cy = gy.clamp(0.0, max_c);
    let cz = gz.clamp(0.0, max_c);
    let x0 = (cx.floor() as usize).min(n - 1);
    let y0 = (cy.floor() as usize).min(n - 1);
    let z0 = (cz.floor() as usize).min(n - 1);
    let x1 = (x0 + 1).min(n - 1);
    let y1 = (y0 + 1).min(n - 1);
    let z1 = (z0 + 1).min(n - 1);
    let fx = cx - x0 as f64;
    let fy = cy - y0 as f64;
    let fz = cz - z0 as f64;
    let idx = |x: usize, y: usize, z: usize| (z * n + y) * n + x;
    let c00 = field[idx(x0, y0, z0)] * (1.0 - fx) + field[idx(x1, y0, z0)] * fx;
    let c10 = field[idx(x0, y1, z0)] * (1.0 - fx) + field[idx(x1, y1, z0)] * fx;
    let c01 = field[idx(x0, y0, z1)] * (1.0 - fx) + field[idx(x1, y0, z1)] * fx;
    let c11 = field[idx(x0, y1, z1)] * (1.0 - fx) + field[idx(x1, y1, z1)] * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    c0 * (1.0 - fz) + c1 * fz
}

// ============================================================================
// Stage 2 — Sparse 8×8×8 Block-Hashed Narrow-Band Solve (split-parity RB-SOR)
// ============================================================================

#[inline]
fn split_block_coord(ix: i32, iy: i32, iz: i32) -> ([i32; 3], usize) {
    let bc = [
        ix.div_euclid(BLOCK_SIDE_I32),
        iy.div_euclid(BLOCK_SIDE_I32),
        iz.div_euclid(BLOCK_SIDE_I32),
    ];
    let lx = ix.rem_euclid(BLOCK_SIDE_I32) as usize;
    let ly = iy.rem_euclid(BLOCK_SIDE_I32) as usize;
    let lz = iz.rem_euclid(BLOCK_SIDE_I32) as usize;
    (bc, (lz * BLOCK_SIDE + ly) * BLOCK_SIDE + lx)
}

#[inline]
fn voxel_half_and_parity(local: usize) -> (usize, usize) {
    let lx = local & 7;
    let ly = (local >> 3) & 7;
    let lz = local >> 6;
    (local >> 1, (lx + ly + lz) & 1)
}

struct FineVolume {
    block_coords: Vec<[i32; 3]>,
    index: BlockMap,
    nbr6: Vec<[u32; 6]>, // -x, +x, -y, +y, -z, +z
    chi_red: Vec<[f32; BLOCK_HALF]>,
    chi_black: Vec<[f32; BLOCK_HALF]>,
    rhs_red: Vec<[f32; BLOCK_HALF]>,
    rhs_black: Vec<[f32; BLOCK_HALF]>,
    scr_red: Vec<[f32; BLOCK_HALF]>,
    scr_black: Vec<[f32; BLOCK_HALF]>,
    rho: Vec<[f32; BLOCK_VOXELS]>,
}

impl FineVolume {
    fn allocate_band(
        points: &[(Vector3<f64>, Vector3<f64>, f64)],
        origin: Vector3<f64>,
        inv_h: f64,
        max_blocks: usize,
    ) -> Self {
        let cap = max_blocks.max(1);
        let mut index: BlockMap = HashMap::with_hasher(BuildHasherDefault::default());
        let mut block_coords = Vec::new();
        let mut core_blocks = Vec::new();

        // Pass 1: allocate core blocks directly containing input points first.
        for &(pos, _, _) in points {
            let gx = (pos.x - origin.x) * inv_h;
            let gy = (pos.y - origin.y) * inv_h;
            let gz = (pos.z - origin.z) * inv_h;
            let bc = [
                (gx.floor() as i32).div_euclid(BLOCK_SIDE_I32),
                (gy.floor() as i32).div_euclid(BLOCK_SIDE_I32),
                (gz.floor() as i32).div_euclid(BLOCK_SIDE_I32),
            ];
            if let std::collections::hash_map::Entry::Vacant(e) = index.entry(bc) {
                if block_coords.len() >= cap {
                    break;
                }
                let id = block_coords.len() as u32;
                e.insert(id);
                block_coords.push(bc);
                core_blocks.push(bc);
            }
        }

        // Pass 2: expand ±1 block neighborhood around core blocks.
        'outer: for bc in core_blocks {
            for dz in -1_i32..=1 {
                for dy in -1_i32..=1 {
                    for dx in -1_i32..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let nbc = [bc[0] + dx, bc[1] + dy, bc[2] + dz];
                        if let std::collections::hash_map::Entry::Vacant(e) = index.entry(nbc) {
                            if block_coords.len() >= cap {
                                break 'outer;
                            }
                            let id = block_coords.len() as u32;
                            e.insert(id);
                            block_coords.push(nbc);
                        }
                    }
                }
            }
        }

        let nb = block_coords.len();
        let mut nbr6 = Vec::with_capacity(nb);
        for &bc in &block_coords {
            nbr6.push([
                index
                    .get(&[bc[0] - 1, bc[1], bc[2]])
                    .copied()
                    .unwrap_or(NO_BLOCK),
                index
                    .get(&[bc[0] + 1, bc[1], bc[2]])
                    .copied()
                    .unwrap_or(NO_BLOCK),
                index
                    .get(&[bc[0], bc[1] - 1, bc[2]])
                    .copied()
                    .unwrap_or(NO_BLOCK),
                index
                    .get(&[bc[0], bc[1] + 1, bc[2]])
                    .copied()
                    .unwrap_or(NO_BLOCK),
                index
                    .get(&[bc[0], bc[1], bc[2] - 1])
                    .copied()
                    .unwrap_or(NO_BLOCK),
                index
                    .get(&[bc[0], bc[1], bc[2] + 1])
                    .copied()
                    .unwrap_or(NO_BLOCK),
            ]);
        }

        Self {
            block_coords,
            index,
            nbr6,
            chi_red: vec![[0.0; BLOCK_HALF]; nb],
            chi_black: vec![[0.0; BLOCK_HALF]; nb],
            rhs_red: vec![[0.0; BLOCK_HALF]; nb],
            rhs_black: vec![[0.0; BLOCK_HALF]; nb],
            scr_red: vec![[0.0; BLOCK_HALF]; nb],
            scr_black: vec![[0.0; BLOCK_HALF]; nb],
            rho: vec![[0.0; BLOCK_VOXELS]; nb],
        }
    }

    #[inline]
    fn get_chi(&self, ix: i32, iy: i32, iz: i32) -> Option<f64> {
        let (bc, local) = split_block_coord(ix, iy, iz);
        let &bid = self.index.get(&bc)?;
        let (h, p) = voxel_half_and_parity(local);
        let v = if p == 0 {
            self.chi_red[bid as usize][h]
        } else {
            self.chi_black[bid as usize][h]
        };
        Some(f64::from(v))
    }

    #[inline]
    fn get_rho(&self, ix: i32, iy: i32, iz: i32) -> Option<f64> {
        let (bc, local) = split_block_coord(ix, iy, iz);
        let &bid = self.index.get(&bc)?;
        Some(f64::from(self.rho[bid as usize][local]))
    }

    fn sample_chi_trilinear(&self, gx: f64, gy: f64, gz: f64) -> Option<f64> {
        sample_sparse_trilinear(gx, gy, gz, |x, y, z| self.get_chi(x, y, z))
    }

    fn sample_rho_trilinear(&self, gx: f64, gy: f64, gz: f64) -> Option<f64> {
        sample_sparse_trilinear(gx, gy, gz, |x, y, z| self.get_rho(x, y, z))
    }

    fn init_from_coarse(&mut self, coarse: &DenseGrid, fine_to_coarse: f64) {
        let coords = &self.block_coords;
        let chi_red = &mut self.chi_red;
        let chi_black = &mut self.chi_black;
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            chi_red,
            1,
            |bid, slot| {
                let bc = coords[bid];
                let (ox, oy, oz) = (
                    f64::from(bc[0] * BLOCK_SIDE_I32),
                    f64::from(bc[1] * BLOCK_SIDE_I32),
                    f64::from(bc[2] * BLOCK_SIDE_I32),
                );
                let out = &mut slot[0];
                for lz in 0..BLOCK_SIDE {
                    let cz = (oz + lz as f64) * fine_to_coarse;
                    for ly in 0..BLOCK_SIDE {
                        let cy = (oy + ly as f64) * fine_to_coarse;
                        let start_x = (ly + lz) & 1;
                        let base = (lz * BLOCK_SIDE + ly) * 4;
                        for hx in 0..4 {
                            let lx = 2 * hx + start_x;
                            let cx = (ox + lx as f64) * fine_to_coarse;
                            out[base + hx] = coarse.sample_trilinear(cx, cy, cz) as f32;
                        }
                    }
                }
            },
        );
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            chi_black,
            1,
            |bid, slot| {
                let bc = coords[bid];
                let (ox, oy, oz) = (
                    f64::from(bc[0] * BLOCK_SIDE_I32),
                    f64::from(bc[1] * BLOCK_SIDE_I32),
                    f64::from(bc[2] * BLOCK_SIDE_I32),
                );
                let out = &mut slot[0];
                for lz in 0..BLOCK_SIDE {
                    let cz = (oz + lz as f64) * fine_to_coarse;
                    for ly in 0..BLOCK_SIDE {
                        let cy = (oy + ly as f64) * fine_to_coarse;
                        let start_x = 1 ^ ((ly + lz) & 1);
                        let base = (lz * BLOCK_SIDE + ly) * 4;
                        for hx in 0..4 {
                            let lx = 2 * hx + start_x;
                            let cx = (ox + lx as f64) * fine_to_coarse;
                            out[base + hx] = coarse.sample_trilinear(cx, cy, cz) as f32;
                        }
                    }
                }
            },
        );
    }

    fn run_sor_pass(
        chi_self: &mut [[f32; BLOCK_HALF]],
        chi_other: &[[f32; BLOCK_HALF]],
        rhs_self: &[[f32; BLOCK_HALF]],
        scr_self: &[[f32; BLOCK_HALF]],
        nbr6: &[[u32; 6]],
        color: usize,
        omega: f64,
    ) {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            chi_self,
            1,
            |bid, self_slice| {
                let nbr = nbr6[bid];
                let [bx_m, bx_p, by_m, by_p, bz_m, bz_p] = nbr;
                let u_self = &mut self_slice[0];
                let u_oth = &chi_other[bid];
                let rhs = &rhs_self[bid];
                let scr = &scr_self[bid];

                for lz in 0..BLOCK_SIDE {
                    let z_edge_m = lz == 0;
                    let z_edge_p = lz == 7;
                    if (z_edge_m && bz_m == NO_BLOCK) || (z_edge_p && bz_p == NO_BLOCK) {
                        continue;
                    }
                    let u_zm = if z_edge_m {
                        &chi_other[bz_m as usize]
                    } else {
                        u_oth
                    };
                    let u_zp = if z_edge_p {
                        &chi_other[bz_p as usize]
                    } else {
                        u_oth
                    };
                    let zm_base = if z_edge_m { 7 * 32 } else { (lz - 1) * 32 };
                    let zp_base = if z_edge_p { 0 } else { (lz + 1) * 32 };

                    for ly in 0..BLOCK_SIDE {
                        let y_edge_m = ly == 0;
                        let y_edge_p = ly == 7;
                        if (y_edge_m && by_m == NO_BLOCK) || (y_edge_p && by_p == NO_BLOCK) {
                            continue;
                        }
                        let u_ym = if y_edge_m {
                            &chi_other[by_m as usize]
                        } else {
                            u_oth
                        };
                        let u_yp = if y_edge_p {
                            &chi_other[by_p as usize]
                        } else {
                            u_oth
                        };
                        let row_base = lz * 32 + ly * 4;
                        let ym_base = lz * 32 + if y_edge_m { 7 * 4 } else { (ly - 1) * 4 };
                        let yp_base = lz * 32 + if y_edge_p { 0 } else { (ly + 1) * 4 };
                        let zmb = zm_base + ly * 4;
                        let zpb = zp_base + ly * 4;

                        let start_x = color ^ ((ly + lz) & 1);
                        for hx in 0..4 {
                            let lx = 2 * hx + start_x;
                            if (lx == 0 && bx_m == NO_BLOCK) || (lx == 7 && bx_p == NO_BLOCK) {
                                continue;
                            }
                            let xm = if lx == 0 {
                                f64::from(chi_other[bx_m as usize][row_base + 3])
                            } else {
                                f64::from(u_oth[row_base + ((lx - 1) >> 1)])
                            };
                            let xp = if lx == 7 {
                                f64::from(chi_other[bx_p as usize][row_base])
                            } else {
                                f64::from(u_oth[row_base + ((lx + 1) >> 1)])
                            };
                            let ym = f64::from(u_ym[ym_base + hx]);
                            let yp = f64::from(u_yp[yp_base + hx]);
                            let zm = f64::from(u_zm[zmb + hx]);
                            let zp = f64::from(u_zp[zpb + hx]);
                            let idx = row_base + hx;
                            let diag = 6.0 + f64::from(scr[idx]);
                            let target = (xm + xp + ym + yp + zm + zp + f64::from(rhs[idx])) / diag;
                            let old = f64::from(u_self[idx]);
                            u_self[idx] = (old + omega * (target - old)) as f32;
                        }
                    }
                }
            },
        );
    }

    fn solve_sor(&mut self, iterations: usize, omega: f64) {
        let w = omega.clamp(1.0, 1.95);
        for _ in 0..iterations {
            Self::run_sor_pass(
                &mut self.chi_red,
                &self.chi_black,
                &self.rhs_red,
                &self.scr_red,
                &self.nbr6,
                0,
                w,
            );
            Self::run_sor_pass(
                &mut self.chi_black,
                &self.chi_red,
                &self.rhs_black,
                &self.scr_black,
                &self.nbr6,
                1,
                w,
            );
        }
    }

    fn relative_residual_norm(&self) -> f64 {
        let mut r2 = 0.0_f64;
        let mut b2 = 0.0_f64;
        for color in 0..2 {
            let (chi_s, chi_o, rhs_s, scr_s) = if color == 0 {
                (&self.chi_red, &self.chi_black, &self.rhs_red, &self.scr_red)
            } else {
                (
                    &self.chi_black,
                    &self.chi_red,
                    &self.rhs_black,
                    &self.scr_black,
                )
            };
            for (bid, &nbr) in self.nbr6.iter().enumerate() {
                let [bx_m, bx_p, by_m, by_p, bz_m, bz_p] = nbr;
                for lz in 0..BLOCK_SIDE {
                    if (lz == 0 && bz_m == NO_BLOCK) || (lz == 7 && bz_p == NO_BLOCK) {
                        continue;
                    }
                    let u_zm = if lz == 0 {
                        &chi_o[bz_m as usize]
                    } else {
                        &chi_o[bid]
                    };
                    let u_zp = if lz == 7 {
                        &chi_o[bz_p as usize]
                    } else {
                        &chi_o[bid]
                    };
                    let zm_base = if lz == 0 { 7 * 32 } else { (lz - 1) * 32 };
                    let zp_base = if lz == 7 { 0 } else { (lz + 1) * 32 };
                    for ly in 0..BLOCK_SIDE {
                        if (ly == 0 && by_m == NO_BLOCK) || (ly == 7 && by_p == NO_BLOCK) {
                            continue;
                        }
                        let u_ym = if ly == 0 {
                            &chi_o[by_m as usize]
                        } else {
                            &chi_o[bid]
                        };
                        let u_yp = if ly == 7 {
                            &chi_o[by_p as usize]
                        } else {
                            &chi_o[bid]
                        };
                        let row_base = lz * 32 + ly * 4;
                        let ym_base = lz * 32 + if ly == 0 { 7 * 4 } else { (ly - 1) * 4 };
                        let yp_base = lz * 32 + if ly == 7 { 0 } else { (ly + 1) * 4 };
                        let start_x = color ^ ((ly + lz) & 1);
                        for hx in 0..4 {
                            let lx = 2 * hx + start_x;
                            if (lx == 0 && bx_m == NO_BLOCK) || (lx == 7 && bx_p == NO_BLOCK) {
                                continue;
                            }
                            let xm = if lx == 0 {
                                f64::from(chi_o[bx_m as usize][row_base + 3])
                            } else {
                                f64::from(chi_o[bid][row_base + ((lx - 1) >> 1)])
                            };
                            let xp = if lx == 7 {
                                f64::from(chi_o[bx_p as usize][row_base])
                            } else {
                                f64::from(chi_o[bid][row_base + ((lx + 1) >> 1)])
                            };
                            let sum = xm
                                + xp
                                + f64::from(u_ym[ym_base + hx])
                                + f64::from(u_yp[yp_base + hx])
                                + f64::from(u_zm[zm_base + ly * 4 + hx])
                                + f64::from(u_zp[zp_base + ly * 4 + hx]);
                            let idx = row_base + hx;
                            let b = f64::from(rhs_s[bid][idx]);
                            let ax = (6.0 + f64::from(scr_s[bid][idx]))
                                * f64::from(chi_s[bid][idx])
                                - sum;
                            let r = b - ax;
                            r2 += r * r;
                            b2 += b * b;
                        }
                    }
                }
            }
        }
        if b2 > 0.0 {
            (r2 / b2).sqrt()
        } else {
            r2.sqrt()
        }
    }

    fn gradient_at(&self, vi: i32, vj: i32, vk: i32, center_val: f64) -> [f64; 3] {
        let axis_grad = |dx: i32, dy: i32, dz: i32| -> f64 {
            match (
                self.get_chi(vi + dx, vj + dy, vk + dz),
                self.get_chi(vi - dx, vj - dy, vk - dz),
            ) {
                (Some(p), Some(m)) => p - m,
                (Some(p), None) => p - center_val,
                (None, Some(m)) => center_val - m,
                (None, None) => 0.0,
            }
        };
        [axis_grad(1, 0, 0), axis_grad(0, 1, 0), axis_grad(0, 0, 1)]
    }

    fn extract_mesh(
        &self,
        origin: Vector3<f64>,
        fine_h: f64,
        iso: f64,
        density_threshold: f64,
    ) -> IndexedMesh<f64> {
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
        let mut block_entries: Vec<([i32; 3], u32)> = self
            .block_coords
            .iter()
            .enumerate()
            .map(|(id, &bc)| (bc, id as u32))
            .collect();
        block_entries.sort_unstable_by_key(|&(bc, _)| bc);

        for (bc, bid) in block_entries {
            let (ox, oy, oz) = (
                bc[0] * BLOCK_SIDE_I32,
                bc[1] * BLOCK_SIDE_I32,
                bc[2] * BLOCK_SIDE_I32,
            );
            let mut nbr8 = [NO_BLOCK; 8];
            nbr8[0] = bid;
            for (mask, slot) in nbr8.iter_mut().enumerate().skip(1) {
                let nbc = [
                    bc[0] + (mask & 1) as i32,
                    bc[1] + ((mask >> 1) & 1) as i32,
                    bc[2] + ((mask >> 2) & 1) as i32,
                ];
                *slot = self.index.get(&nbc).copied().unwrap_or(NO_BLOCK);
            }

            for lz in 0..BLOCK_SIDE {
                let vk = oz + lz as i32;
                for ly in 0..BLOCK_SIDE {
                    let vj = oy + ly as i32;
                    for lx in 0..BLOCK_SIDE {
                        let mut c_val = [0.0_f32; 8];
                        let mut rho_sum = 0.0_f64;
                        let mut ok = true;
                        for (ci, c) in CORNERS.iter().enumerate() {
                            let cx = lx + c[0] as usize;
                            let cy = ly + c[1] as usize;
                            let cz = lz + c[2] as usize;
                            let bmask = usize::from(cx >= BLOCK_SIDE)
                                | (usize::from(cy >= BLOCK_SIDE) << 1)
                                | (usize::from(cz >= BLOCK_SIDE) << 2);
                            let nbid = nbr8[bmask];
                            if nbid == NO_BLOCK {
                                ok = false;
                                break;
                            }
                            let nb_idx = nbid as usize;
                            let llocal = ((cz & 7) * BLOCK_SIDE + (cy & 7)) * BLOCK_SIDE + (cx & 7);
                            let (h, p) = voxel_half_and_parity(llocal);
                            let chi_v = if p == 0 {
                                self.chi_red[nb_idx][h]
                            } else {
                                self.chi_black[nb_idx][h]
                            };
                            c_val[ci] = (f64::from(chi_v) - iso) as f32;
                            rho_sum += f64::from(self.rho[nb_idx][llocal]);
                        }
                        if !ok {
                            continue;
                        }
                        if c_val.iter().all(|&v| v >= 0.0) || c_val.iter().all(|&v| v < 0.0) {
                            continue;
                        }
                        if density_threshold > 0.0 && rho_sum * 0.125 < density_threshold {
                            continue;
                        }
                        let vi = ox + lx as i32;
                        let mut c_idx = [[0i32; 3]; 8];
                        let mut pts = [[0.0_f64; 3]; 8];
                        for (ci, c) in CORNERS.iter().enumerate() {
                            let coord = [vi + c[0], vj + c[1], vk + c[2]];
                            c_idx[ci] = coord;
                            pts[ci] = [
                                origin.x + f64::from(coord[0]) * fine_h,
                                origin.y + f64::from(coord[1]) * fine_h,
                                origin.z + f64::from(coord[2]) * fine_h,
                            ];
                        }
                        let grad = self.gradient_at(vi, vj, vk, f64::from(c_val[0]) + iso);
                        extractor.extract_cell(c_idx, pts, c_val, grad);
                    }
                }
            }
        }
        extractor.finish()
    }
}

#[inline]
fn sample_sparse_trilinear(
    gx: f64,
    gy: f64,
    gz: f64,
    get: impl Fn(i32, i32, i32) -> Option<f64>,
) -> Option<f64> {
    let x0 = gx.floor() as i32;
    let y0 = gy.floor() as i32;
    let z0 = gz.floor() as i32;
    let fx = gx - f64::from(x0);
    let fy = gy - f64::from(y0);
    let fz = gz - f64::from(z0);
    let u000 = get(x0, y0, z0)?;
    let u100 = get(x0 + 1, y0, z0)?;
    let u010 = get(x0, y0 + 1, z0)?;
    let u110 = get(x0 + 1, y0 + 1, z0)?;
    let u001 = get(x0, y0, z0 + 1)?;
    let u101 = get(x0 + 1, y0, z0 + 1)?;
    let u011 = get(x0, y0 + 1, z0 + 1)?;
    let u111 = get(x0 + 1, y0 + 1, z0 + 1)?;
    let c00 = u000 * (1.0 - fx) + u100 * fx;
    let c10 = u010 * (1.0 - fx) + u110 * fx;
    let c01 = u001 * (1.0 - fx) + u101 * fx;
    let c11 = u011 * (1.0 - fx) + u111 * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    Some(c0 * (1.0 - fz) + c1 * fz)
}

#[inline]
fn splat_sparse_with_cache<K: SplatKernel>(
    index: &BlockMap,
    g: [f64; 3],
    mut f: impl FnMut(usize, usize, f64),
) {
    let mut last_bc = [i32::MAX; 3];
    let mut last_bid = NO_BLOCK;
    K::splat(g, |ix, iy, iz, kw| {
        let (bc, local) = split_block_coord(ix, iy, iz);
        let bid = if bc == last_bc {
            last_bid
        } else {
            let b = index.get(&bc).copied().unwrap_or(NO_BLOCK);
            last_bc = bc;
            last_bid = b;
            b
        };
        if bid != NO_BLOCK {
            f(bid as usize, local, kw);
        }
    });
}

/// Reconstruct a smooth, outward-oriented triangle surface from oriented 3-D points using the
/// default [`QuadraticBSplineSplat`] kernel.
#[must_use]
pub fn reconstruct_screened_poisson(
    points: &[OrientedPoint],
    cfg: ScreenedPoissonConfig,
) -> (IndexedMesh<f64>, ScreenedPoissonReport) {
    reconstruct_screened_poisson_with::<QuadraticBSplineSplat>(points, cfg)
}

/// Reconstruct a smooth, outward-oriented triangle surface from oriented 3-D points using an
/// explicit [`SplatKernel`] (`TrilinearSplat` or `QuadraticBSplineSplat`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn reconstruct_screened_poisson_with<K: SplatKernel>(
    points: &[OrientedPoint],
    cfg: ScreenedPoissonConfig,
) -> (IndexedMesh<f64>, ScreenedPoissonReport) {
    let empty_report = ScreenedPoissonReport {
        input_points: 0,
        active_blocks: 0,
        voxel_size: 0.0,
        isovalue: 0.0,
        density_threshold: 0.0,
        residual_norm: 0.0,
        vertices: 0,
        faces: 0,
    };

    let valid: Vec<(Vector3<f64>, Vector3<f64>, f64)> =
        points.iter().filter_map(valid_oriented_point).collect();
    if valid.len() < 4 {
        return (
            IndexedMesh::new(),
            ScreenedPoissonReport {
                input_points: valid.len(),
                ..empty_report
            },
        );
    }

    let mut min_p = valid[0].0;
    let mut max_p = valid[0].0;
    for &(p, _, _) in &valid {
        min_p.x = min_p.x.min(p.x);
        min_p.y = min_p.y.min(p.y);
        min_p.z = min_p.z.min(p.z);
        max_p.x = max_p.x.max(p.x);
        max_p.y = max_p.y.max(p.y);
        max_p.z = max_p.z.max(p.z);
    }
    let ext = max_p - min_p;
    let max_extent = ext.x.max(ext.y).max(ext.z);
    if !max_extent.is_finite() || max_extent <= 1e-12 {
        return (
            IndexedMesh::new(),
            ScreenedPoissonReport {
                input_points: valid.len(),
                ..empty_report
            },
        );
    }

    let depth = cfg.depth.clamp(3, 10);
    let coarse_depth = cfg.coarse_depth.clamp(3, depth.min(7));
    let pad = cfg.padding_fraction.max(0.05);
    let box_size = max_extent * (1.0 + 2.0 * pad);
    let center = (min_p + max_p) * 0.5;
    let origin = center - Vector3::new(box_size * 0.5, box_size * 0.5, box_size * 0.5);
    let fine_cells = 1usize << depth;
    let coarse_cells = 1usize << coarse_depth;
    let fine_h = box_size / fine_cells as f64;
    let inv_fine_h = 1.0 / fine_h;

    // Stage 1: coarse global multigrid solve.
    let coarse = solve_coarse_multigrid::<K>(
        &valid,
        origin,
        box_size,
        coarse_depth,
        cfg.point_weight,
        cfg.coarse_vcycles,
    );

    // Stage 2: allocate fine sparse narrow band and initialize from coarse solution.
    let mut vol = FineVolume::allocate_band(&valid, origin, inv_fine_h, cfg.max_blocks);
    let fine_to_coarse = coarse_cells as f64 / fine_cells as f64;
    vol.init_from_coarse(&coarse, fine_to_coarse);

    // Pass 1 on fine band: splat point weight density `rho`.
    for &(pos, _, w) in &valid {
        let g = [
            (pos.x - origin.x) * inv_fine_h,
            (pos.y - origin.y) * inv_fine_h,
            (pos.z - origin.z) * inv_fine_h,
        ];
        splat_sparse_with_cache::<K>(&vol.index, g, |bid, local, kw| {
            vol.rho[bid][local] += (w * kw) as f32;
        });
    }

    // Evaluate per-point fine densities for both area normalization and quantile trimming.
    let mut rho_pts = Vec::with_capacity(valid.len());
    let mut rho_sum = 0.0_f64;
    let mut rho_cnt = 0_usize;
    for &(pos, _, _) in &valid {
        let gx = (pos.x - origin.x) * inv_fine_h;
        let gy = (pos.y - origin.y) * inv_fine_h;
        let gz = (pos.z - origin.z) * inv_fine_h;
        let rp = vol.sample_rho_trilinear(gx, gy, gz).unwrap_or(0.0);
        rho_pts.push(rp);
        if rp > 0.0 {
            rho_sum += rp;
            rho_cnt += 1;
        }
    }
    let mean_rho = if rho_cnt > 0 {
        rho_sum / rho_cnt as f64
    } else {
        1.0
    };
    let min_rho_clamp = (0.25 * mean_rho).max(1e-9);

    // Pass 2 on fine band: splat area-normalized outward normal field `V`.
    let nb = vol.block_coords.len();
    let mut vx = vec![[0.0_f32; BLOCK_VOXELS]; nb];
    let mut vy = vec![[0.0_f32; BLOCK_VOXELS]; nb];
    let mut vz = vec![[0.0_f32; BLOCK_VOXELS]; nb];
    for (&(pos, norm, w), &rp) in valid.iter().zip(&rho_pts) {
        let area_w = (w / rp.max(min_rho_clamp)) * K::SHEET_NORM;
        let g = [
            (pos.x - origin.x) * inv_fine_h,
            (pos.y - origin.y) * inv_fine_h,
            (pos.z - origin.z) * inv_fine_h,
        ];
        splat_sparse_with_cache::<K>(&vol.index, g, |bid, local, kw| {
            let s = area_w * kw;
            vx[bid][local] += (s * norm.x) as f32;
            vy[bid][local] += (s * norm.y) as f32;
            vz[bid][local] += (s * norm.z) as f32;
        });
    }

    // Compute `rhs = -div(V)` and `scr` on split Red/Black arrays (HashMap-free via nbr6).
    let scr_scale = cfg.point_weight.max(0.0) / (mean_rho.max(1e-9) * fine_cells as f64);
    for (bid, &nbr) in vol.nbr6.iter().enumerate() {
        let [bx_m, bx_p, by_m, by_p, bz_m, bz_p] = nbr;
        for lz in 0..BLOCK_SIDE {
            for ly in 0..BLOCK_SIDE {
                for lx in 0..BLOCK_SIDE {
                    let local = (lz * BLOCK_SIDE + ly) * BLOCK_SIDE + lx;
                    let (h, p) = voxel_half_and_parity(local);
                    let s_val = (f64::from(vol.rho[bid][local]) * scr_scale) as f32;
                    let dvx = if lx == 0 {
                        if bx_m == NO_BLOCK {
                            f64::from(vx[bid][local + 1]) - f64::from(vx[bid][local])
                        } else {
                            0.5 * (f64::from(vx[bid][local + 1])
                                - f64::from(vx[bx_m as usize][local + 7]))
                        }
                    } else if lx == 7 {
                        if bx_p == NO_BLOCK {
                            f64::from(vx[bid][local]) - f64::from(vx[bid][local - 1])
                        } else {
                            0.5 * (f64::from(vx[bx_p as usize][local - 7])
                                - f64::from(vx[bid][local - 1]))
                        }
                    } else {
                        0.5 * (f64::from(vx[bid][local + 1]) - f64::from(vx[bid][local - 1]))
                    };
                    let dvy = if ly == 0 {
                        if by_m == NO_BLOCK {
                            f64::from(vy[bid][local + 8]) - f64::from(vy[bid][local])
                        } else {
                            0.5 * (f64::from(vy[bid][local + 8])
                                - f64::from(vy[by_m as usize][local + 56]))
                        }
                    } else if ly == 7 {
                        if by_p == NO_BLOCK {
                            f64::from(vy[bid][local]) - f64::from(vy[bid][local - 8])
                        } else {
                            0.5 * (f64::from(vy[by_p as usize][local - 56])
                                - f64::from(vy[bid][local - 8]))
                        }
                    } else {
                        0.5 * (f64::from(vy[bid][local + 8]) - f64::from(vy[bid][local - 8]))
                    };
                    let dvz = if lz == 0 {
                        if bz_m == NO_BLOCK {
                            f64::from(vz[bid][local + 64]) - f64::from(vz[bid][local])
                        } else {
                            0.5 * (f64::from(vz[bid][local + 64])
                                - f64::from(vz[bz_m as usize][local + 448]))
                        }
                    } else if lz == 7 {
                        if bz_p == NO_BLOCK {
                            f64::from(vz[bid][local]) - f64::from(vz[bid][local - 64])
                        } else {
                            0.5 * (f64::from(vz[bz_p as usize][local - 448])
                                - f64::from(vz[bid][local - 64]))
                        }
                    } else {
                        0.5 * (f64::from(vz[bid][local + 64]) - f64::from(vz[bid][local - 64]))
                    };
                    let rhs_val = (-(dvx + dvy + dvz)) as f32;
                    if p == 0 {
                        vol.rhs_red[bid][h] = rhs_val;
                        vol.scr_red[bid][h] = s_val;
                    } else {
                        vol.rhs_black[bid][h] = rhs_val;
                        vol.scr_black[bid][h] = s_val;
                    }
                }
            }
        }
    }
    drop(vx);
    drop(vy);
    drop(vz);

    // Parallel Red-Black SOR over interior voxels.
    vol.solve_sor(cfg.fine_iterations, cfg.sor_omega);
    let residual_norm = vol.relative_residual_norm();

    // Sample-weighted mean isovalue at input points.
    let mut iso_num = 0.0_f64;
    let mut iso_den = 0.0_f64;
    for &(pos, _, w) in &valid {
        let gx = (pos.x - origin.x) * inv_fine_h;
        let gy = (pos.y - origin.y) * inv_fine_h;
        let gz = (pos.z - origin.z) * inv_fine_h;
        if let Some(val) = vol.sample_chi_trilinear(gx, gy, gz) {
            iso_num += w * val;
            iso_den += w;
        }
    }
    let isovalue = if iso_den > 0.0 {
        iso_num / iso_den
    } else {
        0.0
    };

    // Quantile-based density trimming threshold.
    let q = cfg.trim_density_quantile.clamp(0.0, 1.0);
    let q_thresh = if q > 0.0 && !rho_pts.is_empty() {
        let mut sorted = rho_pts;
        sorted.sort_by(f64::total_cmp);
        let idx = ((sorted.len() - 1) as f64 * q).floor() as usize;
        sorted[idx]
    } else {
        0.0
    };
    let density_threshold = q_thresh.max(cfg.min_density.max(0.0));

    let mesh = vol.extract_mesh(origin, fine_h, isovalue, density_threshold);
    let report = ScreenedPoissonReport {
        input_points: valid.len(),
        active_blocks: nb,
        voxel_size: fine_h,
        isovalue,
        density_threshold,
        residual_norm,
        vertices: mesh.vertices.len(),
        faces: mesh.faces.len(),
    };
    (mesh, report)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::print_stderr)]
mod tests {
    use super::*;
    use theia_core::DeterministicRng;

    fn fibonacci_sphere(n: usize, min_z: f64) -> Vec<OrientedPoint> {
        let golden = core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            let y = 1.0 - (i as f64 / (n - 1).max(1) as f64) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f64;
            let x = theta.cos() * r;
            let z = theta.sin() * r;
            if z >= min_z {
                pts.push(OrientedPoint {
                    position: [x, y, z],
                    normal: [x, y, z],
                    weight: 1.0,
                });
            }
        }
        pts
    }

    fn face_normal(v0: Vector3<f64>, v1: Vector3<f64>, v2: Vector3<f64>) -> Vector3<f64> {
        (v1 - v0).cross(v2 - v0)
    }

    fn mesh_sphere_metrics(mesh: &IndexedMesh<f64>) -> (f64, f64, f64) {
        let positions: Vec<Vector3<f64>> = mesh
            .vertices
            .iter()
            .map(|(_, v)| Vector3::new(v.position.x, v.position.y, v.position.z))
            .collect();
        let radial_err_sum: f64 = positions.iter().map(|p| (p.norm() - 1.0).abs()).sum();
        let mean_radial_err = radial_err_sum / positions.len() as f64;

        let mut dot_sum = 0.0_f64;
        let mut face_count = 0usize;
        let mut edge_normals: HashMap<(usize, usize), Vec<Vector3<f64>>> = HashMap::new();
        for f in mesh.faces.iter() {
            let ids = [
                f.vertices[0].as_usize(),
                f.vertices[1].as_usize(),
                f.vertices[2].as_usize(),
            ];
            let p0 = positions[ids[0]];
            let p1 = positions[ids[1]];
            let p2 = positions[ids[2]];
            let fn_raw = face_normal(p0, p1, p2);
            let fn_len = fn_raw.norm();
            if fn_len <= 1e-12 {
                continue;
            }
            let fn_u = fn_raw * (1.0 / fn_len);
            let centroid = (p0 + p1 + p2) * (1.0 / 3.0);
            let r_u = centroid.normalize();
            dot_sum += fn_u.dot(r_u);
            face_count += 1;
            for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
                let key = if a < b { (a, b) } else { (b, a) };
                edge_normals.entry(key).or_default().push(fn_u);
            }
        }
        let mean_dot = dot_sum / face_count.max(1) as f64;
        let mut dihedrals = Vec::new();
        for norms in edge_normals.values() {
            if norms.len() == 2 {
                let ang = norms[0].dot(norms[1]).clamp(-1.0, 1.0).acos().to_degrees();
                dihedrals.push(ang);
            }
        }
        dihedrals.sort_by(f64::total_cmp);
        let median_dihedral = if dihedrals.is_empty() {
            0.0
        } else {
            dihedrals[dihedrals.len() / 2]
        };
        (mean_radial_err, mean_dot, median_dihedral)
    }

    #[test]
    fn screened_poisson_unit_sphere_accuracy_and_orientation() {
        let pts = fibonacci_sphere(2500, -1.0);
        let t0 = std::time::Instant::now();
        let (mesh, report) = reconstruct_screened_poisson(
            &pts,
            ScreenedPoissonConfig {
                depth: 6,
                coarse_depth: 5,
                trim_density_quantile: 0.0,
                ..ScreenedPoissonConfig::default()
            },
        );
        let elapsed = t0.elapsed();
        assert!(mesh.vertices.len() > 500 && mesh.faces.len() > 500);
        assert_eq!(report.vertices, mesh.vertices.len());
        assert_eq!(report.faces, mesh.faces.len());
        let (mean_rad_err, mean_dot, med_dihedral) = mesh_sphere_metrics(&mesh);
        eprintln!(
            "sphere depth=6: verts={} faces={} blocks={} rad_err={mean_rad_err:.5} normal_dot={mean_dot:.5} med_dihedral={med_dihedral:.2}deg res={:.3e} time={elapsed:?}",
            report.vertices, report.faces, report.active_blocks, report.residual_norm
        );
        assert!(
            mean_rad_err < 0.03,
            "mean radial error too high: {mean_rad_err:.5}"
        );
        assert!(
            mean_dot > 0.95,
            "mean outward normal dot too low: {mean_dot:.5}"
        );
        assert!(
            med_dihedral < 10.0,
            "median dihedral angle too high: {med_dihedral:.2}deg"
        );
    }

    #[test]
    fn screened_poisson_open_hemisphere_trims_ballooning_cap() {
        // 5000 full-sphere Fibonacci samples restricted to z >= 0 yields ~2500 hemisphere points.
        let pts = fibonacci_sphere(5000, 0.0);
        let (mesh, report) = reconstruct_screened_poisson(
            &pts,
            ScreenedPoissonConfig {
                depth: 6,
                coarse_depth: 5,
                trim_density_quantile: 0.05,
                ..ScreenedPoissonConfig::default()
            },
        );
        assert!(report.vertices > 500 && report.faces > report.vertices);
        let min_z = mesh
            .vertices
            .iter()
            .map(|(_, v)| v.position.z)
            .fold(f64::INFINITY, f64::min);
        eprintln!(
            "hemisphere depth=6: pts={} verts={} faces={} min_z={min_z:.4} density_thresh={:.4}",
            pts.len(),
            report.vertices,
            report.faces,
            report.density_threshold
        );
        assert!(
            min_z > -0.15,
            "expected open hemisphere cap to be trimmed, got min_z={min_z:.4}"
        );
    }

    #[test]
    fn extract_oriented_points_enforces_outward_normals_and_prunes_dust() {
        use theia_core::{CameraPose, Pinhole};
        let cam = Pinhole::try_new(80.0, 80.0, 16.0, 16.0).unwrap();
        let (w, h) = (32u32, 32u32);
        let depth = vec![2.0_f32; (w * h) as usize];
        // Intentionally point normals away from the camera (+Z); extractor must flip them to -Z.
        let normals = vec![[0.0_f32, 0.0, 1.0]; (w * h) as usize];
        let view = DepthView {
            cam: &cam,
            pose: CameraPose::identity(),
            width: w,
            height: h,
            depth: &depth,
            normals: Some(&normals),
        };
        let pts = extract_oriented_points(
            &[view],
            PointCloudCleanConfig {
                voxel_size: 0.1,
                min_view_cos: 0.15,
                min_samples_per_voxel: 2,
                pixel_stride: 1,
            },
        );
        assert!(!pts.is_empty());
        for p in &pts {
            assert!(
                p.normal[2] < -0.5,
                "expected normal flipped toward camera at origin, got {:?}",
                p.normal
            );
        }
    }

    #[test]
    #[ignore = "performance check for depth=8 on ~150k points in --release"]
    fn bench_screened_poisson_depth8_150k() {
        let pts = fibonacci_sphere(150_000, -1.0);
        let t0 = std::time::Instant::now();
        let (mesh, report) = reconstruct_screened_poisson(&pts, ScreenedPoissonConfig::default());
        let elapsed = t0.elapsed();
        let (mean_rad_err, mean_dot, med_dihedral) = mesh_sphere_metrics(&mesh);
        eprintln!(
            "sphere depth=8 150k: verts={} faces={} blocks={} rad_err={mean_rad_err:.5} normal_dot={mean_dot:.5} med_dihedral={med_dihedral:.2}deg res={:.3e} time={elapsed:?}",
            report.vertices, report.faces, report.active_blocks, report.residual_norm
        );
        assert!(elapsed.as_secs_f64() < 15.0, "too slow: {elapsed:?}");
        assert!(mean_rad_err < 0.01);
        assert!(mean_dot > 0.97);
    }

    #[test]
    fn screened_poisson_noisy_sphere_with_cleaning() {
        let mut pts = fibonacci_sphere(2500, -1.0);
        let mut rng = DeterministicRng::new(0x5EED_C0DE);
        let n_noisy = pts.len() / 20; // 5% flipped/outlier samples
        for i in 0..n_noisy {
            let idx = (i * 19) % pts.len();
            if i % 2 == 0 {
                // Flipped normal
                pts[idx].normal = [
                    -pts[idx].normal[0],
                    -pts[idx].normal[1],
                    -pts[idx].normal[2],
                ];
            } else {
                // Outlier dust point far outside the sphere
                let r = 1.6 + 0.3 * rng.next_f64();
                pts[idx].position = [
                    pts[idx].position[0] * r,
                    pts[idx].position[1] * r,
                    pts[idx].position[2] * r,
                ];
            }
        }
        let cleaned = clean_oriented_points(&pts, 0.08, 1);
        assert!(!cleaned.is_empty());
        let (mesh, report) = reconstruct_screened_poisson_with::<TrilinearSplat>(
            &cleaned,
            ScreenedPoissonConfig {
                depth: 6,
                coarse_depth: 5,
                trim_density_quantile: 0.05,
                ..ScreenedPoissonConfig::default()
            },
        );
        assert!(report.vertices > 200 && report.faces > 200);
        let (mean_rad_err, mean_dot, _) = mesh_sphere_metrics(&mesh);
        eprintln!(
            "noisy sphere trilinear depth=6: cleaned={} verts={} rad_err={mean_rad_err:.5} normal_dot={mean_dot:.5}",
            cleaned.len(),
            report.vertices
        );
        assert!(mean_rad_err < 0.08, "noisy rad_err={mean_rad_err:.5}");
        assert!(mean_dot > 0.90, "noisy normal_dot={mean_dot:.5}");
    }
}
