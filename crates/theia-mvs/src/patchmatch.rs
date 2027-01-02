//! `moirai`-parallel red-black slanted-plane `N`-view `PatchMatch` Multi-View Stereo
//! (Bleyer et al., BMVC 2011; Galliani et al., ICCV 2015; Schönberger et al., COLMAP ECCV 2016)
//! with deterministic per-pixel `tyche-core` sampling and exact plane-induced patch warps.

use leto::{FixedMatrix, Point2, Vector3};
use theia_core::{CameraModel, CameraPose, DeterministicRng, GrayImage, MaskPredicate};

/// A calibrated source view paired with its world-to-camera pose for `N`-view `PatchMatch` MVS.
#[derive(Clone, Copy, Debug)]
pub struct SourceView<'a> {
    /// Grayscale source image.
    pub image: &'a GrayImage,
    /// World-to-camera pose of this source view.
    pub pose: CameraPose,
}

/// A source view paired with its pass-1 camera Z-depth map for COLMAP-style 2nd-pass
/// geometric-consistency `PatchMatch` refinement.
#[derive(Clone, Copy, Debug)]
pub struct GeometricSourceView<'a> {
    /// Source image and pose.
    pub view: SourceView<'a>,
    /// Per-pixel Z-depth map aligned with `view.image` (`NaN` or `<= 0` = invalid).
    pub depth: &'a [f32],
}

/// Parameters controlling the reprojection-consistency penalty in 2nd-pass geometric `PatchMatch`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometricConsistencyConfig {
    /// Penalty weight per pixel of forward-backward reprojection error subtracted from ZNCC.
    pub weight: f64,
    /// Truncation cap (pixels) on the reprojection error penalty per source view.
    pub max_reproj_error: f64,
}

impl Default for GeometricConsistencyConfig {
    fn default() -> Self {
        Self {
            weight: 0.1,
            max_reproj_error: 3.0,
        }
    }
}

/// Configuration for slanted-plane `PatchMatch` stereo depth + surface normal estimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchMatchConfig {
    /// Minimum camera Z-depth.
    pub min_depth: f64,
    /// Maximum camera Z-depth.
    pub max_depth: f64,
    /// Half-size of square slanted patch window (`radius = 3` -> `7×7`, `radius = 5` -> `11×11`).
    pub patch_radius: isize,
    /// Sampling stride inside the patch window (`1` = dense, `2` = strided checkerboard).
    pub patch_stride: usize,
    /// Number of alternating forward/backward propagation + random-refinement sweeps.
    pub iterations: usize,
    /// Minimum ZNCC score to retain a pixel's depth and normal estimate.
    pub min_zncc: f64,
    /// Deterministic PRNG seed (`tyche-core`).
    pub seed: u64,
    /// COLMAP-style bilateral intensity weight gamma (`w = exp(-|I(p) - I(c)| / gamma)`).
    /// Values `<= 0.0` disable bilateral weighting (uniform box patch, best for high-contrast
    /// slanted texture). Use `35.0..=50.0` to sharpen silhouette depth discontinuities.
    pub bilateral_gamma: f64,
    /// Minimum reference patch standard deviation required to match a pixel (rejects dark/flat backgrounds).
    pub min_patch_std: f64,
}

impl Default for PatchMatchConfig {
    fn default() -> Self {
        Self {
            min_depth: 0.5,
            max_depth: 10.0,
            patch_radius: 3,
            patch_stride: 1,
            iterations: 4,
            min_zncc: 0.4,
            seed: 42,
            bilateral_gamma: 0.0,
            min_patch_std: 1e-3,
        }
    }
}

impl PatchMatchConfig {
    /// Wide strided checkerboard preset (`11×11` receptive field, `36` samples at `stride = 2`)
    /// capturing smooth low-texture shading gradients at lower compute than dense `7×7`.
    #[must_use]
    pub fn wide_slanted() -> Self {
        Self {
            patch_radius: 5,
            patch_stride: 2,
            min_patch_std: 1.5,
            bilateral_gamma: 35.0,
            iterations: 4,
            ..Self::default()
        }
    }
}

fn build_bilateral_lut(gamma: f64) -> [f64; 256] {
    if !gamma.is_finite() || gamma <= 0.0 {
        return [1.0; 256];
    }
    let inv_gamma = -1.0 / gamma;
    core::array::from_fn(|diff| (diff as f64 * inv_gamma).exp())
}

/// Input bundle for COLMAP-style 2nd-pass geometric-consistency `PatchMatch` MVS.
#[derive(Clone, Copy, Debug)]
pub struct GeometricConsistencyPass<'a> {
    /// Neighbor views paired with their pass-1 depth maps.
    pub sources: &'a [GeometricSourceView<'a>],
    /// Optional pass-1 result for warm-starting hypotheses.
    pub init: Option<&'a PatchMatchResult>,
    /// Geometric consistency penalty parameters.
    pub config: GeometricConsistencyConfig,
}

/// Output of slanted-plane `PatchMatch` stereo: per-pixel camera Z-depth, unit camera-frame
/// surface normal (pointing toward the reference camera, `nz < 0`), and photometric ZNCC score.
#[derive(Clone, Debug)]
pub struct PatchMatchResult {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Per-pixel reference camera Z-depth (`f32::NAN` where invalid or below `min_zncc`).
    pub depth: Vec<f32>,
    /// Per-pixel unit surface normal in reference camera frame (`[NAN; 3]` where invalid).
    pub normals: Vec<[f32; 3]>,
    /// Per-pixel best ZNCC photometric consistency score (`-1.0` where invalid).
    pub scores: Vec<f32>,
}

#[inline]
fn sample_bilinear_raw(src: &[u8], w: usize, h: usize, x: f64, y: f64) -> Option<f64> {
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || w < 2
        || h < 2
        || x >= (w - 1) as f64
        || y >= (h - 1) as f64
    {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let row0 = y0 * w + x0;
    let row1 = row0 + w;
    let a = f64::from(*src.get(row0)?);
    let b = f64::from(*src.get(row0 + 1)?);
    let c = f64::from(*src.get(row1)?);
    let d = f64::from(*src.get(row1 + 1)?);
    Some((a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy)
}

#[inline]
fn random_front_normal(rng: &mut DeterministicRng) -> Vector3<f64> {
    let nx = (rng.next_f64() * 2.0 - 1.0) * 0.75;
    let ny = (rng.next_f64() * 2.0 - 1.0) * 0.75;
    let nz = -0.35 - rng.next_f64() * 0.65;
    Vector3::new(nx, ny, nz).normalize()
}

#[inline]
fn pixel_seed(base: u64, phase: u64, x: usize, y: usize) -> u64 {
    let mut z = base
        .wrapping_add(phase.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((x as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Precomputed per-source-view data for `N`-view `PatchMatch` evaluation.
///
/// Stores only the 3×3 relative rotation and 3-vector translation (`96 bytes`) rather than a
/// per-pixel rotated ray buffer (`32 * W * H` bytes per source), eliminating tens of megabytes
/// of cache-thrashing scratch allocations.
struct PreparedSourceView<'a> {
    raw: &'a [u8],
    depth: Option<&'a [f32]>,
    back_uv_range: Option<(usize, usize)>,
    w: usize,
    h: usize,
    rel_r: FixedMatrix<f64, 3, 3>,
    rel_t: Vector3<f64>,
}

/// Precomputed per-pixel ray, reference patch `(mean, std)`, and multi-view image buffers.
struct PatchMatchContext<'a, C: CameraModel<f64>> {
    cam: &'a C,
    ref_raw: &'a [u8],
    ref_stats: &'a [(f64, f64)],
    sources: Vec<PreparedSourceView<'a>>,
    src_back_uvs: &'a [[f32; 2]],
    w: usize,
    h: usize,
    rays: Vec<Option<Vector3<f64>>>,
    radius: isize,
    stride: usize,
    bilateral_lut: [f64; 256],
    use_bilateral: bool,
    min_patch_std: f64,
    gc_weight: f64,
    gc_max_reproj: f64,
}

/// Reference patch center, precomputed statistics, and slanted-plane parameters.
#[derive(Clone, Copy)]
struct PatchPlaneQuery {
    cx: usize,
    cy: usize,
    d_plane: f64,
    normal: Vector3<f64>,
    mean_r: f64,
    std_r: f64,
}

/// Evaluate ZNCC photometric consistency against a single prepared source view using
/// precomputed reference patch `(mean_r, std_r)` and the exact 3×3 plane-induced homography
/// `H = R_rel + (t_rel * n^T) / d_plane` (avoiding per-pixel depth division & dot product).
fn eval_slanted_zncc_single<C: CameraModel<f64>>(
    ctx: &PatchMatchContext<'_, C>,
    src: &PreparedSourceView<'_>,
    query: &PatchPlaneQuery,
) -> Option<f64> {
    let rad = ctx.radius;
    let cxi = query.cx as isize;
    let cyi = query.cy as isize;
    let wi = ctx.w as isize;
    let hi = ctx.h as isize;
    if cxi - rad < 0 || cxi + rad >= wi || cyi - rad < 0 || cyi + rad >= hi {
        return None;
    }

    // Fast early cheirality reject at the 4 patch corners; per-pixel cheirality is also verified
    // inside the loop so nonlinear/fisheye distortion lenses never flip sign on bowed patch edges.
    let y_lo = (cyi - rad) as usize * ctx.w;
    let y_hi = (cyi + rad) as usize * ctx.w;
    let x_lo = (cxi - rad) as usize;
    let x_hi = (cxi + rad) as usize;
    for corner in [y_lo + x_lo, y_lo + x_hi, y_hi + x_lo, y_hi + x_hi] {
        let rp = ctx.rays[corner]?;
        if query.normal.dot(rp) >= -1e-6 {
            return None;
        }
    }

    // Exact plane-induced homography in camera-ray coordinates:
    //   p_src = (d_plane / (n · ray_p)) * H * ray_p,  where H = rel_r + (rel_t * n^T) / d_plane.
    // Because `d_plane < 0` and `n · ray_p < 0`, the positive scalar factor `zp = d_plane / (n · ray_p)`
    // cancels identically under projective division in `cam.project(...)`.
    let inv_d = 1.0 / query.d_plane;
    let n_scaled = query.normal * inv_d;
    let t = src.rel_t;
    let r = src.rel_r;
    let h00 = r[(0, 0)] + t.x * n_scaled.x;
    let h01 = r[(0, 1)] + t.x * n_scaled.y;
    let h02 = r[(0, 2)] + t.x * n_scaled.z;
    let h10 = r[(1, 0)] + t.y * n_scaled.x;
    let h11 = r[(1, 1)] + t.y * n_scaled.y;
    let h12 = r[(1, 2)] + t.y * n_scaled.z;
    let h20 = r[(2, 0)] + t.z * n_scaled.x;
    let h21 = r[(2, 1)] + t.z * n_scaled.y;
    let h22 = r[(2, 2)] + t.z * n_scaled.z;

    let mut sum_w = 0.0_f64;
    let mut sum_r = 0.0_f64;
    let mut sum_rr = 0.0_f64;
    let mut sum_s = 0.0_f64;
    let mut sum_ss = 0.0_f64;
    let mut sum_rs = 0.0_f64;
    let mut count = 0_usize;
    let center_i = ctx.ref_raw[query.cy * ctx.w + query.cx];

    let stride = ctx.stride.max(1);
    for py in ((cyi - rad) as usize..=(cyi + rad) as usize).step_by(stride) {
        let row_off = py * ctx.w;
        for px in (x_lo..=x_hi).step_by(stride) {
            let pidx = row_off + px;
            let ray_p = ctx.rays[pidx]?;
            if query.normal.dot(ray_p) >= -1e-6 {
                return None;
            }
            let p_src = Vector3::new(
                h00 * ray_p.x + h01 * ray_p.y + h02 * ray_p.z,
                h10 * ray_p.x + h11 * ray_p.y + h12 * ray_p.z,
                h20 * ray_p.x + h21 * ray_p.y + h22 * ray_p.z,
            );
            let uv_src = ctx.cam.project(p_src)?;
            let vs = sample_bilinear_raw(src.raw, src.w, src.h, uv_src.x, uv_src.y)?;
            if ctx.use_bilateral {
                let ir = ctx.ref_raw[pidx];
                let wt = ctx.bilateral_lut[usize::from(ir.abs_diff(center_i))];
                let vr = f64::from(ir) - query.mean_r;
                sum_w += wt;
                sum_r += wt * vr;
                sum_rr += wt * vr * vr;
                sum_s += wt * vs;
                sum_ss += wt * vs * vs;
                sum_rs += wt * vr * vs;
            } else {
                let vr = f64::from(ctx.ref_raw[pidx]) - query.mean_r;
                sum_s += vs;
                sum_ss += vs * vs;
                sum_rs += vr * vs;
            }
            count += 1;
        }
    }
    if count < 4 {
        return None;
    }
    if ctx.use_bilateral {
        if sum_w <= 1e-6 {
            return None;
        }
        let inv_w = 1.0 / sum_w;
        let mean_r = sum_r * inv_w;
        let mean_s = sum_s * inv_w;
        let var_r = (sum_rr * inv_w - mean_r * mean_r).max(0.0);
        let var_s = (sum_ss * inv_w - mean_s * mean_s).max(0.0);
        let cov = sum_rs * inv_w - mean_r * mean_s;
        let denom = (var_r * var_s).sqrt();
        return (denom > 1e-4).then_some((cov / denom).clamp(-1.0, 1.0));
    }
    let inv_n = 1.0 / count as f64;
    let mean_s = sum_s * inv_n;
    let var_s = (sum_ss * inv_n - mean_s * mean_s).max(0.0);
    // Since `sum(vr) == 0`, `cov = sum(vr * (vs - mean_s)) / n = sum(vr * vs) / n`.
    let cov = sum_rs * inv_n;
    let denom = query.std_r * var_s.sqrt();
    (denom > 1e-4).then_some((cov / denom).clamp(-1.0, 1.0))
}

#[inline]
fn sample_back_uv(back_uvs: &[[f32; 2]], w: usize, h: usize, x: f64, y: f64) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 || w == 0 || h == 0 {
        return None;
    }
    let wf = (w - 1) as f64;
    let hf = (h - 1) as f64;
    if x > wf || y > hf {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let p00 = *back_uvs.get(y0 * w + x0)?;
    let p10 = *back_uvs.get(y0 * w + x1)?;
    let p01 = *back_uvs.get(y1 * w + x0)?;
    let p11 = *back_uvs.get(y1 * w + x1)?;
    if p00[0] > -1e8 && p10[0] > -1e8 && p01[0] > -1e8 && p11[0] > -1e8 {
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;
        let bx = (f64::from(p00[0]) * (1.0 - fx) + f64::from(p10[0]) * fx) * (1.0 - fy)
            + (f64::from(p01[0]) * (1.0 - fx) + f64::from(p11[0]) * fx) * fy;
        let by = (f64::from(p00[1]) * (1.0 - fx) + f64::from(p10[1]) * fx) * (1.0 - fy)
            + (f64::from(p01[1]) * (1.0 - fx) + f64::from(p11[1]) * fx) * fy;
        return Some((bx, by));
    }
    let nx = x.round().clamp(0.0, wf) as usize;
    let ny = y.round().clamp(0.0, hf) as usize;
    let pn = *back_uvs.get(ny * w + nx)?;
    (pn[0] > -1e8).then_some((f64::from(pn[0]), f64::from(pn[1])))
}

#[inline]
fn eval_source_score<C: CameraModel<f64>>(
    ctx: &PatchMatchContext<'_, C>,
    src: &PreparedSourceView<'_>,
    query: &PatchPlaneQuery,
    ray0: Vector3<f64>,
    z: f64,
) -> Option<f64> {
    let photo = eval_slanted_zncc_single(ctx, src, query)?;
    if ctx.gc_weight <= 0.0 {
        return Some(photo);
    }
    let Some((b_start, b_end)) = src.back_uv_range else {
        return Some(photo);
    };
    let p_ref = ray0 * z;
    let p_src = src.rel_r * p_ref + src.rel_t;
    let err = if let Some(uv_s) = ctx.cam.project(p_src)
        && let Some((bx, by)) = sample_back_uv(
            &ctx.src_back_uvs[b_start..b_end],
            src.w,
            src.h,
            uv_s.x,
            uv_s.y,
        ) {
        (bx - query.cx as f64)
            .hypot(by - query.cy as f64)
            .min(ctx.gc_max_reproj)
    } else {
        ctx.gc_max_reproj
    };
    Some(photo - ctx.gc_weight * err)
}

/// Evaluate occlusion-robust `N`-view ZNCC score for slanted plane `(z, normal)` at `(cx, cy)`.
///
/// For `N == 1`, returns the exact single-view ZNCC score. For `N >= 2`, aggregates the top
/// `ceil(N_valid / 2)` visible source views (COLMAP-style occlusion-robust view selection).
fn eval_slanted_zncc_multiview<C: CameraModel<f64>>(
    ctx: &PatchMatchContext<'_, C>,
    cx: usize,
    cy: usize,
    z: f64,
    normal: Vector3<f64>,
) -> Option<f64> {
    if !z.is_finite() || z <= 1e-6 {
        return None;
    }
    let pidx0 = cy * ctx.w + cx;
    let (mean_r, std_r) = ctx.ref_stats[pidx0];
    if std_r <= ctx.min_patch_std {
        return None;
    }
    let ray0 = ctx.rays[pidx0]?;
    let denom0 = normal.dot(ray0);
    // Physically exact viewing-angle check: surface normal must face the viewing ray (works off-axis).
    if !denom0.is_finite() || denom0 >= -0.1 * ray0.norm() {
        return None;
    }
    let query = PatchPlaneQuery {
        cx,
        cy,
        d_plane: z * denom0,
        normal,
        mean_r,
        std_r,
    };

    if ctx.sources.len() == 1 {
        return eval_source_score(ctx, &ctx.sources[0], &query, ray0, z);
    }

    // Evaluate occlusion-robust `N`-view ZNCC score for slanted plane `(z, normal)` at `(cx, cy)`.
    // Stack-allocated fast path for `<= 16` source views avoids per-evaluation heap allocations.
    if ctx.sources.len() <= 16 {
        let mut buf = [0.0_f64; 16];
        let mut len = 0usize;
        for src in &ctx.sources {
            if let Some(sc) = eval_source_score(ctx, src, &query, ray0, z) {
                buf[len] = sc;
                len += 1;
            }
        }
        if len == 0 {
            return None;
        }
        let view_scores = &mut buf[..len];
        view_scores.sort_by(|a, b| b.total_cmp(a));
        let keep = len.div_ceil(2).max(1);
        let mean = view_scores[..keep].iter().sum::<f64>() / keep as f64;
        return Some(mean);
    }

    let mut view_scores = Vec::with_capacity(ctx.sources.len());
    for src in &ctx.sources {
        if let Some(sc) = eval_source_score(ctx, src, &query, ray0, z) {
            view_scores.push(sc);
        }
    }
    if view_scores.is_empty() {
        return None;
    }
    view_scores.sort_by(|a, b| b.total_cmp(a));
    let keep = view_scores.len().div_ceil(2).max(1);
    let mean = view_scores[..keep].iter().sum::<f64>() / keep as f64;
    Some(mean)
}

#[derive(Clone, Copy)]
struct PlaneState {
    depth: f64,
    normal: Vector3<f64>,
    score: f64,
}

impl Default for PlaneState {
    fn default() -> Self {
        Self {
            depth: 0.0,
            normal: Vector3::new(0.0, 0.0, -1.0),
            score: -2.0,
        }
    }
}

/// Reusable scratch buffer pool for zero-churn repeated [`patchmatch_mvs_with_workspace`] calls.
#[derive(Clone, Default)]
pub struct PatchMatchWorkspace {
    rays: Vec<Option<Vector3<f64>>>,
    ref_stats: Vec<(f64, f64)>,
    sat_i: Vec<u64>,
    sat_i2: Vec<u64>,
    src_back_uvs: Vec<[f32; 2]>,
    active: Vec<bool>,
    state: Vec<PlaneState>,
    next_state: Vec<PlaneState>,
}

impl PatchMatchWorkspace {
    /// Allocate an empty reusable `PatchMatch` workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `moirai`-parallel red-black checkerboard `N`-view slanted-plane `PatchMatch` MVS.
///
/// Propagates 3-D slanted plane hypotheses across opposite-parity neighbors (`±1, ±3, ±5` px
/// along both axes) in parallel using `moirai::Adaptive` with deterministic per-pixel
/// `tyche-core` sampling (bitwise identical across thread counts). For `N >= 2` source views,
/// evaluates occlusion-robust top-half view aggregation.
#[must_use]
pub fn patchmatch_mvs<C: CameraModel<f64> + Sync, M: MaskPredicate + Sync>(
    cam: &C,
    ref_img: &GrayImage,
    ref_pose: &CameraPose,
    sources: &[SourceView<'_>],
    mask: &M,
    cfg: PatchMatchConfig,
) -> PatchMatchResult {
    let mut ws = PatchMatchWorkspace::new();
    patchmatch_mvs_with_workspace(cam, ref_img, ref_pose, sources, mask, cfg, &mut ws)
}

fn prepare_source_views<'a>(
    ref_pose: &CameraPose,
    sources: &'a [SourceView<'a>],
) -> Vec<PreparedSourceView<'a>> {
    sources
        .iter()
        .map(|sv| {
            let rel_r = sv.pose.r * ref_pose.r.transpose();
            let rel_t = sv.pose.t - rel_r * ref_pose.t;
            PreparedSourceView {
                raw: sv.image.as_raw(),
                depth: None,
                back_uv_range: None,
                w: sv.image.width() as usize,
                h: sv.image.height() as usize,
                rel_r,
                rel_t,
            }
        })
        .collect()
}

/// Workspace-reusing variant of [`patchmatch_mvs`] eliminating repeated per-view buffer allocation.
#[must_use]
pub fn patchmatch_mvs_with_workspace<C: CameraModel<f64> + Sync, M: MaskPredicate + Sync>(
    cam: &C,
    ref_img: &GrayImage,
    ref_pose: &CameraPose,
    sources: &[SourceView<'_>],
    mask: &M,
    cfg: PatchMatchConfig,
    ws: &mut PatchMatchWorkspace,
) -> PatchMatchResult {
    let prepared = prepare_source_views(ref_pose, sources);
    patchmatch_mvs_core(cam, ref_img, prepared, mask, cfg, (None, 0.0, 0.0), ws)
}

/// Internal entry point seeding photometric `PatchMatch` MVS from an optional warm-start hypothesis.
pub(crate) fn patchmatch_mvs_with_init_workspace<
    C: CameraModel<f64> + Sync,
    M: MaskPredicate + Sync,
>(
    cam: &C,
    ref_view: SourceView<'_>,
    sources: &[SourceView<'_>],
    mask: &M,
    cfg: PatchMatchConfig,
    init: Option<&PatchMatchResult>,
    ws: &mut PatchMatchWorkspace,
) -> PatchMatchResult {
    let prepared = prepare_source_views(&ref_view.pose, sources);
    patchmatch_mvs_core(
        cam,
        ref_view.image,
        prepared,
        mask,
        cfg,
        (init, 0.0, 0.0),
        ws,
    )
}

/// COLMAP-style 2nd-pass geometric-consistency `PatchMatch` MVS reusing pass-1 neighbor depths.
#[must_use]
pub fn patchmatch_mvs_geometric<C: CameraModel<f64> + Sync, M: MaskPredicate + Sync>(
    cam: &C,
    ref_view: SourceView<'_>,
    pass: GeometricConsistencyPass<'_>,
    mask: &M,
    cfg: PatchMatchConfig,
) -> PatchMatchResult {
    let mut ws = PatchMatchWorkspace::new();
    patchmatch_mvs_geometric_with_workspace(cam, ref_view, pass, mask, cfg, &mut ws)
}

/// Workspace-reusing variant of [`patchmatch_mvs_geometric`].
#[must_use]
pub fn patchmatch_mvs_geometric_with_workspace<
    C: CameraModel<f64> + Sync,
    M: MaskPredicate + Sync,
>(
    cam: &C,
    ref_view: SourceView<'_>,
    pass: GeometricConsistencyPass<'_>,
    mask: &M,
    cfg: PatchMatchConfig,
    ws: &mut PatchMatchWorkspace,
) -> PatchMatchResult {
    let ref_img = ref_view.image;
    let ref_pose = &ref_view.pose;
    let prepared: Vec<PreparedSourceView<'_>> = pass
        .sources
        .iter()
        .map(|gv| {
            let sv = gv.view;
            let rel_r = sv.pose.r * ref_pose.r.transpose();
            let rel_t = sv.pose.t - rel_r * ref_pose.t;
            let n_px = (sv.image.width() as usize).saturating_mul(sv.image.height() as usize);
            let depth = (gv.depth.len() >= n_px).then_some(&gv.depth[..n_px]);
            PreparedSourceView {
                raw: sv.image.as_raw(),
                depth,
                back_uv_range: None,
                w: sv.image.width() as usize,
                h: sv.image.height() as usize,
                rel_r,
                rel_t,
            }
        })
        .collect();
    let gc_w = if pass.config.weight.is_finite() && pass.config.weight > 0.0 {
        pass.config.weight
    } else {
        0.0
    };
    let gc_max = if pass.config.max_reproj_error.is_finite() && pass.config.max_reproj_error > 0.0 {
        pass.config.max_reproj_error
    } else {
        3.0
    };
    patchmatch_mvs_core(
        cam,
        ref_img,
        prepared,
        mask,
        cfg,
        (pass.init, gc_w, gc_max),
        ws,
    )
}

fn compute_strided_ref_stats(
    ref_raw: &[u8],
    active: &mut [bool],
    ref_stats: &mut [(f64, f64)],
    dims: (usize, usize),
    rad: usize,
    stride: usize,
    min_std: f64,
) {
    let (w, h) = dims;
    for y in rad..h.saturating_sub(rad) {
        let row_idx = y * w;
        for x in rad..w.saturating_sub(rad) {
            let idx = row_idx + x;
            if !active[idx] {
                continue;
            }
            let mut sum_r = 0.0_f64;
            let mut sum_r2 = 0.0_f64;
            let mut cnt = 0.0_f64;
            let mut py = y - rad;
            while py <= y + rad {
                let r_off = py * w;
                let mut px = x - rad;
                while px <= x + rad {
                    let v = f64::from(ref_raw[r_off + px]);
                    sum_r += v;
                    sum_r2 += v * v;
                    cnt += 1.0;
                    px += stride;
                }
                py += stride;
            }
            let inv_n = 1.0 / cnt.max(1.0);
            let mean = sum_r * inv_n;
            let std = (sum_r2 * inv_n - mean * mean).max(0.0).sqrt();
            if std <= min_std {
                active[idx] = false;
            } else {
                ref_stats[idx] = (mean, std);
            }
        }
    }
}

fn try_acmh_arm_propagation<C: CameraModel<f64>>(
    ctx: &PatchMatchContext<'_, C>,
    prev: &[PlaneState],
    x: usize,
    y: usize,
    ray0: Vector3<f64>,
    limits: (isize, isize, isize, f64, f64),
    cur: &mut PlaneState,
) {
    const CARDINAL_DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    const CARDINAL_STEPS: [isize; 5] = [1, 3, 5, 11, 23];
    const DIAG_DIRS: [(isize, isize); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
    const DIAG_STEPS: [isize; 3] = [2, 6, 12];
    let (rad_i, x_end_i, y_end_i, min_d, max_d) = limits;
    let w = ctx.w;

    let eval_nb = |nb_idx: usize, cur: &mut PlaneState| {
        let nb = prev[nb_idx];
        if nb.score <= -1.5 {
            return;
        }
        let Some(ray_nb) = ctx.rays[nb_idx] else {
            return;
        };
        let d_plane = nb.depth * nb.normal.dot(ray_nb);
        let denom = nb.normal.dot(ray0);
        if denom >= -1e-6 {
            return;
        }
        let z_prop = d_plane / denom;
        if z_prop < min_d || z_prop > max_d || !z_prop.is_finite() {
            return;
        }
        if let Some(sc) = eval_slanted_zncc_multiview(ctx, x, y, z_prop, nb.normal)
            && sc > cur.score
        {
            *cur = PlaneState {
                depth: z_prop,
                normal: nb.normal,
                score: sc,
            };
        }
    };

    for &(dx, dy) in &CARDINAL_DIRS {
        let mut best_arm: Option<(usize, f64)> = None;
        for &step in &CARDINAL_STEPS {
            let nx = x as isize + dx * step;
            let ny = y as isize + dy * step;
            if nx < rad_i || ny < rad_i || nx >= x_end_i || ny >= y_end_i {
                break;
            }
            let nb_idx = ny as usize * w + nx as usize;
            let sc = prev[nb_idx].score;
            if sc <= -1.5 {
                continue;
            }
            if step == 1 {
                eval_nb(nb_idx, cur);
            } else if best_arm.is_none_or(|(_, bs)| sc > bs) {
                best_arm = Some((nb_idx, sc));
            }
        }
        if let Some((nb_idx, _)) = best_arm {
            eval_nb(nb_idx, cur);
        }
    }

    for &(dx, dy) in &DIAG_DIRS {
        let mut best_arm: Option<(usize, f64)> = None;
        for &step in &DIAG_STEPS {
            let nx = x as isize + dx * step;
            let ny = y as isize + dy * step;
            if nx < rad_i || ny < rad_i || nx >= x_end_i || ny >= y_end_i {
                break;
            }
            let nb_idx = ny as usize * w + nx as usize;
            let sc = prev[nb_idx].score;
            if sc > -1.5 && best_arm.is_none_or(|(_, bs)| sc > bs) {
                best_arm = Some((nb_idx, sc));
            }
        }
        if let Some((nb_idx, _)) = best_arm {
            eval_nb(nb_idx, cur);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn patchmatch_mvs_core<C: CameraModel<f64> + Sync, M: MaskPredicate + Sync>(
    cam: &C,
    ref_img: &GrayImage,
    mut prepared_sources: Vec<PreparedSourceView<'_>>,
    mask: &M,
    cfg: PatchMatchConfig,
    gc: (Option<&PatchMatchResult>, f64, f64),
    ws: &mut PatchMatchWorkspace,
) -> PatchMatchResult {
    let (init, gc_weight, gc_max_reproj) = gc;
    let stride = cfg.patch_stride.max(1);

    let w = ref_img.width() as usize;
    let h = ref_img.height() as usize;
    let empty = PatchMatchResult {
        width: ref_img.width(),
        height: ref_img.height(),
        depth: vec![f32::NAN; w * h],
        normals: vec![[f32::NAN; 3]; w * h],
        scores: vec![-1.0_f32; w * h],
    };
    if w < 4
        || h < 4
        || prepared_sources.is_empty()
        || cfg.patch_radius < 1
        || cfg.iterations == 0
        || !cfg.min_zncc.is_finite()
        || !(cfg.min_depth > 0.0
            && cfg.max_depth > cfg.min_depth
            && cfg.min_depth.is_finite()
            && cfg.max_depth.is_finite())
    {
        return empty;
    }

    let wf = w as f64;
    let hf = h as f64;
    let n_pix = w * h;
    let mut rays = core::mem::take(&mut ws.rays);
    rays.clear();
    rays.resize(n_pix, None);
    let mut active = core::mem::take(&mut ws.active);
    active.clear();
    active.resize(n_pix, false);
    let rad = cfg.patch_radius as usize;
    for y in 0..h {
        let yf = y as f64;
        for x in 0..w {
            let xf = x as f64;
            if let Some(r) = cam.unproject(Point2::new(xf, yf))
                && r.x.is_finite()
                && r.y.is_finite()
                && r.z.is_finite()
                && r.z > 1e-6
            {
                let ray_z1 = r * (1.0 / r.z);
                let idx = y * w + x;
                rays[idx] = Some(ray_z1);
                if x >= rad
                    && x + rad < w
                    && y >= rad
                    && y + rad < h
                    && mask.contains(xf, yf, wf, hf)
                {
                    active[idx] = true;
                }
            }
        }
    }

    // Precompute per-pixel reference patch `(mean, std)` in O(W * H) via 2-D integer summed-area
    // tables (exact integer sums eliminate catastrophic cancellation and cut work by (2r+1)^2).
    let ref_raw = ref_img.as_raw();
    let min_std = if cfg.min_patch_std.is_finite() && cfg.min_patch_std >= 0.0 {
        cfg.min_patch_std
    } else {
        1e-3
    };
    let sat_w = w + 1;
    let sat_len = sat_w * (h + 1);
    let mut sat_i = core::mem::take(&mut ws.sat_i);
    sat_i.clear();
    sat_i.resize(sat_len, 0);
    let mut sat_i2 = core::mem::take(&mut ws.sat_i2);
    sat_i2.clear();
    sat_i2.resize(sat_len, 0);
    for y in 0..h {
        let mut rs = 0u64;
        let mut rs2 = 0u64;
        let r_prev = y * sat_w;
        let r_cur = (y + 1) * sat_w;
        let src_row = &ref_raw[y * w..(y + 1) * w];
        for x in 0..w {
            let v = u64::from(src_row[x]);
            rs += v;
            rs2 += v * v;
            sat_i[r_cur + x + 1] = sat_i[r_prev + x + 1] + rs;
            sat_i2[r_cur + x + 1] = sat_i2[r_prev + x + 1] + rs2;
        }
    }
    let mut ref_stats = core::mem::take(&mut ws.ref_stats);
    ref_stats.clear();
    ref_stats.resize(n_pix, (0.0_f64, 0.0_f64));
    if stride == 1 {
        let side = (2 * rad + 1) as f64;
        let inv_patch_n = 1.0 / (side * side);
        for y in rad..h.saturating_sub(rad) {
            let row_idx = y * w;
            let y0 = (y - rad) * sat_w;
            let y1 = (y + rad + 1) * sat_w;
            for x in rad..w.saturating_sub(rad) {
                let idx = row_idx + x;
                if !active[idx] {
                    continue;
                }
                let x0 = x - rad;
                let x1 = x + rad + 1;
                let sr = (sat_i[y1 + x1] + sat_i[y0 + x0] - sat_i[y1 + x0] - sat_i[y0 + x1]) as f64;
                let srr =
                    (sat_i2[y1 + x1] + sat_i2[y0 + x0] - sat_i2[y1 + x0] - sat_i2[y0 + x1]) as f64;
                let mean = sr * inv_patch_n;
                let std = (srr * inv_patch_n - mean * mean).max(0.0).sqrt();
                if std <= min_std {
                    active[idx] = false;
                } else {
                    ref_stats[idx] = (mean, std);
                }
            }
        }
    } else {
        compute_strided_ref_stats(
            ref_raw,
            &mut active,
            &mut ref_stats,
            (w, h),
            rad,
            stride,
            min_std,
        );
    }

    // Precompute exact f64 source-to-reference back-projection UV maps once per source view
    // for Pass-2 GC (eliminates millions of inner-loop `cam.unproject` calls & matches GPU).
    let mut src_back_uvs = core::mem::take(&mut ws.src_back_uvs);
    src_back_uvs.clear();
    if gc_weight > 0.0 {
        let total_d: usize = prepared_sources
            .iter()
            .map(|s| s.depth.map_or(0, <[f32]>::len))
            .sum();
        src_back_uvs.reserve(total_d);
        for sv in &mut prepared_sources {
            let Some(d_slice) = sv.depth else {
                continue;
            };
            let sn = sv.w.saturating_mul(sv.h);
            let start = src_back_uvs.len();
            src_back_uvs.resize(start + sn, [-1e9_f32, -1e9_f32]);
            let rel_r_t = sv.rel_r.transpose();
            let rel_t = sv.rel_t;
            let sw = sv.w;
            let same_dims = sw == w && sv.h == h;
            let rays_ref: &[Option<Vector3<f64>>] = &rays;
            moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
                &mut src_back_uvs[start..start + sn],
                sw.max(1),
                |sy, out_row| {
                    let yf = sy as f64;
                    let row = sy * sw;
                    for (sx, slot) in out_row.iter_mut().enumerate().take(sw) {
                        let d_src = d_slice[row + sx];
                        if !d_src.is_finite() || d_src <= 0.0 {
                            continue;
                        }
                        let ray_z1 = if same_dims {
                            rays_ref[row + sx]
                        } else {
                            cam.unproject(Point2::new(sx as f64, yf))
                                .filter(|r| {
                                    r.x.is_finite()
                                        && r.y.is_finite()
                                        && r.z.is_finite()
                                        && r.z > 1e-6
                                })
                                .map(|r| r * (1.0 / r.z))
                        };
                        if let Some(ray_s) = ray_z1 {
                            let p_s = ray_s * f64::from(d_src);
                            let p_back = rel_r_t * (p_s - rel_t);
                            if let Some(uv_b) = cam.project(p_back)
                                && uv_b.x.is_finite()
                                && uv_b.y.is_finite()
                            {
                                *slot = [uv_b.x as f32, uv_b.y as f32];
                            }
                        }
                    }
                },
            );
            sv.back_uv_range = Some((start, start + sn));
        }
    }

    let use_bilateral = cfg.bilateral_gamma.is_finite() && cfg.bilateral_gamma > 0.0;
    let ctx = PatchMatchContext {
        cam,
        ref_raw,
        ref_stats: &ref_stats,
        sources: prepared_sources,
        src_back_uvs: &src_back_uvs,
        w,
        h,
        rays,
        radius: cfg.patch_radius,
        stride,
        bilateral_lut: build_bilateral_lut(cfg.bilateral_gamma),
        use_bilateral,
        min_patch_std: min_std,
        gc_weight,
        gc_max_reproj,
    };

    let depth_span = cfg.max_depth - cfg.min_depth;
    let y_end = h.saturating_sub(rad);
    let x_end = w.saturating_sub(rad);
    let valid_init = init.filter(|r| r.depth.len() == n_pix && r.normals.len() == n_pix);

    // Parallel deterministic per-pixel random initialization (seeded from pass-1 `init` when valid).
    let mut state = core::mem::take(&mut ws.state);
    state.clear();
    state.resize(n_pix, PlaneState::default());
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut state,
        w,
        |y, row_slice| {
            if y < rad || y >= y_end {
                return;
            }
            for (x, slot) in row_slice.iter_mut().enumerate().take(x_end).skip(rad) {
                let idx = y * w + x;
                if !active[idx] {
                    continue;
                }
                let mut best = PlaneState::default();
                if let Some(init_res) = valid_init {
                    let zi = f64::from(init_res.depth[idx]);
                    let ni = init_res.normals[idx];
                    if zi.is_finite()
                        && zi >= cfg.min_depth
                        && zi <= cfg.max_depth
                        && ni.iter().all(|c| c.is_finite())
                    {
                        let nv = Vector3::new(f64::from(ni[0]), f64::from(ni[1]), f64::from(ni[2]));
                        let n_len = nv.norm();
                        if n_len > 1e-6 {
                            let n_unit = nv * (1.0 / n_len);
                            if let Some(sc) = eval_slanted_zncc_multiview(&ctx, x, y, zi, n_unit) {
                                best = PlaneState {
                                    depth: zi,
                                    normal: n_unit,
                                    score: sc,
                                };
                            }
                        }
                    }
                }
                let mut rng = DeterministicRng::new(pixel_seed(cfg.seed, 0, x, y));
                for _ in 0..3 {
                    let z = cfg.min_depth + rng.next_f64() * depth_span;
                    let n = random_front_normal(&mut rng);
                    if let Some(sc) = eval_slanted_zncc_multiview(&ctx, x, y, z, n)
                        && sc > best.score
                    {
                        best = PlaneState {
                            depth: z,
                            normal: n,
                            score: sc,
                        };
                    }
                }
                *slot = best;
            }
        },
    );

    let mut next_state = core::mem::take(&mut ws.next_state);
    next_state.clear();
    next_state.extend_from_slice(&state);
    for iter in 0..cfg.iterations {
        for parity in 0..2usize {
            let phase = 1 + (iter as u64) * 2 + (parity as u64);
            let prev = &state;
            moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
                &mut next_state,
                w,
                |y, row_out| {
                    let row_start = y * w;
                    row_out.copy_from_slice(&prev[row_start..row_start + w]);
                    if y < rad || y >= y_end {
                        return;
                    }
                    let start_x = if (rad + y) % 2 == parity {
                        rad
                    } else {
                        rad + 1
                    };
                    let mut x = start_x;
                    while x < x_end {
                        let idx = row_start + x;
                        if active[idx]
                            && let Some(ray0) = ctx.rays[idx]
                        {
                            let mut cur = prev[idx];
                            // 1. ACMH 8-arm multi-range 3-D plane propagation.
                            try_acmh_arm_propagation(
                                &ctx,
                                prev,
                                x,
                                y,
                                ray0,
                                (
                                    rad as isize,
                                    x_end as isize,
                                    y_end as isize,
                                    cfg.min_depth,
                                    cfg.max_depth,
                                ),
                                &mut cur,
                            );

                            // 2. Deterministic exponentially shrinking depth + normal refinement.
                            let mut rng = DeterministicRng::new(pixel_seed(cfg.seed, phase, x, y));
                            let mut dz_max = 0.25 * depth_span;
                            let mut dn_max = 0.5_f64;
                            for _ in 0..4 {
                                let cur_z = if cur.score > -1.5 {
                                    cur.depth
                                } else {
                                    cfg.min_depth + 0.5 * depth_span
                                };
                                let z_cand = (cur_z + (rng.next_f64() * 2.0 - 1.0) * dz_max)
                                    .clamp(cfg.min_depth, cfg.max_depth);
                                let n_raw = cur.normal
                                    + Vector3::new(
                                        (rng.next_f64() * 2.0 - 1.0) * dn_max,
                                        (rng.next_f64() * 2.0 - 1.0) * dn_max,
                                        (rng.next_f64() * 2.0 - 1.0) * dn_max,
                                    );
                                let n_len = n_raw.norm();
                                if n_len > 1e-6 {
                                    let mut n_cand = n_raw * (1.0 / n_len);
                                    if n_cand.dot(ray0) >= -0.1 * ray0.norm() {
                                        n_cand = -n_cand;
                                    }
                                    if let Some(sc) =
                                        eval_slanted_zncc_multiview(&ctx, x, y, z_cand, n_cand)
                                        && sc > cur.score
                                    {
                                        cur = PlaneState {
                                            depth: z_cand,
                                            normal: n_cand,
                                            score: sc,
                                        };
                                    }
                                }
                                dz_max *= 0.5;
                                dn_max *= 0.5;
                            }
                            row_out[x] = cur;
                        }
                        x += 2;
                    }
                },
            );
            core::mem::swap(&mut state, &mut next_state);
        }
    }

    let min_keep_score = cfg.min_zncc - 0.5 * gc_weight * gc_max_reproj;
    let mut out_depth = vec![f32::NAN; w * h];
    let mut out_normals = vec![[f32::NAN; 3]; w * h];
    let mut out_scores = vec![-1.0_f32; w * h];
    for (i, st) in state.iter().enumerate() {
        if st.score >= min_keep_score {
            out_depth[i] = st.depth as f32;
            out_normals[i] = [st.normal.x as f32, st.normal.y as f32, st.normal.z as f32];
            out_scores[i] = st.score as f32;
        }
    }
    ws.rays = ctx.rays;
    ws.ref_stats = ref_stats;
    ws.sat_i = sat_i;
    ws.sat_i2 = sat_i2;
    ws.src_back_uvs = src_back_uvs;
    ws.active = active;
    ws.state = state;
    ws.next_state = next_state;
    PatchMatchResult {
        width: ref_img.width(),
        height: ref_img.height(),
        depth: out_depth,
        normals: out_normals,
        scores: out_scores,
    }
}

/// Slanted-plane `PatchMatch` MVS estimating per-pixel camera Z-depth and 3-D surface normals
/// from one source view (delegates to [`patchmatch_mvs`]).
///
/// Monomorphized over [`CameraModel`] and [`MaskPredicate`]; propagates 3-D slanted plane equations
/// across neighbors in parallel via `moirai` so oblique surfaces are reconstructed cleanly without
/// fronto-parallel staircasing.
#[must_use]
pub fn patchmatch_stereo<C: CameraModel<f64> + Sync, M: MaskPredicate + Sync>(
    cam: &C,
    ref_img: &GrayImage,
    ref_pose: &CameraPose,
    src_img: &GrayImage,
    src_pose: &CameraPose,
    mask: &M,
    cfg: PatchMatchConfig,
) -> PatchMatchResult {
    let sources = [SourceView {
        image: src_img,
        pose: *src_pose,
    }];
    patchmatch_mvs(cam, ref_img, ref_pose, &sources, mask, cfg)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{FullFrame, Pinhole, so3_exp};

    #[test]
    #[allow(clippy::too_many_lines)]
    fn patchmatch_recovers_steeply_slanted_plane_depth_and_normal() {
        let (w, h) = (64_u32, 48_u32);
        let cam = Pinhole::try_new(90.0, 90.0, 32.0, 24.0).unwrap();
        let ref_pose = CameraPose::identity();
        let src_pose = CameraPose::new(
            so3_exp(Vector3::new(0.02, -0.08, 0.01)),
            Vector3::new(-0.35, 0.03, 0.05),
        );

        // Steeply tilted 3-D plane (~32° slant): n · X = d_plane, facing camera (n.z < 0).
        let gt_normal = Vector3::new(0.45, -0.28, -0.848).normalize();
        let gt_center = Vector3::new(0.0, 0.0, 2.6);
        let d_plane = gt_normal.dot(gt_center);

        // Rich multi-frequency texture defined on the 3-D plane (projected consistently to both views).
        let tex_at = |p: Vector3<f64>| -> u8 {
            let v = 127.5
                + 45.0 * (p.x * 13.0 + p.y * 7.0).sin()
                + 38.0 * (p.x * 9.0 - p.y * 15.0).cos()
                + 28.0 * ((p.x * 21.0).cos() * (p.y * 19.0).sin())
                + 15.0 * ((p.x + p.y) * 29.0).sin();
            v.round().clamp(0.0, 255.0) as u8
        };

        let render_view = |pose: &CameraPose| -> GrayImage {
            let mut raw = vec![0_u8; (w * h) as usize];
            let r_inv = pose.r.transpose();
            let c_world = pose.center();
            for y in 0..h {
                for x in 0..w {
                    let ray_c = cam
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let dir_w = r_inv * ray_c;
                    let t = (d_plane - gt_normal.dot(c_world)) / gt_normal.dot(dir_w);
                    let p_w = c_world + dir_w * t;
                    raw[(y * w + x) as usize] = tex_at(p_w);
                }
            }
            GrayImage::from_raw(w, h, raw).unwrap()
        };

        let ref_img = render_view(&ref_pose);
        let src_img = render_view(&src_pose);

        let cfg = PatchMatchConfig {
            min_depth: 1.5,
            max_depth: 4.0,
            patch_radius: 3,
            patch_stride: 1,
            iterations: 4,
            min_zncc: 0.7,
            seed: 2026,
            ..PatchMatchConfig::default()
        };
        let res = patchmatch_stereo(
            &cam, &ref_img, &ref_pose, &src_img, &src_pose, &FullFrame, cfg,
        );

        let mut depth_errs = Vec::new();
        let mut normal_angles_deg = Vec::new();
        let mut visible_gt = 0_usize;
        for y in 6..(h - 6) {
            for x in 6..(w - 6) {
                let ray = cam
                    .unproject(Point2::new(f64::from(x), f64::from(y)))
                    .unwrap();
                let ray_z1 = ray * (1.0 / ray.z);
                let gt_z = d_plane / gt_normal.dot(ray_z1);
                let Some(uv_src) = cam.project(src_pose.transform_point(ray_z1 * gt_z)) else {
                    continue;
                };
                if uv_src.x < 4.0
                    || uv_src.x > f64::from(w) - 5.0
                    || uv_src.y < 4.0
                    || uv_src.y > f64::from(h) - 5.0
                {
                    continue;
                }
                visible_gt += 1;
                let idx = (y * w + x) as usize;
                let pred_z = f64::from(res.depth[idx]);
                if !pred_z.is_finite() {
                    continue;
                }
                depth_errs.push((pred_z - gt_z).abs());
                let pn = Vector3::new(
                    f64::from(res.normals[idx][0]),
                    f64::from(res.normals[idx][1]),
                    f64::from(res.normals[idx][2]),
                );
                let ang = pn.dot(gt_normal).clamp(-1.0, 1.0).acos().to_degrees();
                normal_angles_deg.push(ang);
            }
        }
        assert!(visible_gt > 500, "too few overlapping pixels: {visible_gt}");
        let cov = depth_errs.len() as f64 / visible_gt as f64;
        let mean_z_err = depth_errs.iter().sum::<f64>() / depth_errs.len() as f64;
        let mean_n_deg = normal_angles_deg.iter().sum::<f64>() / normal_angles_deg.len() as f64;
        assert!(cov > 0.95, "low PatchMatch overlap coverage: {cov:.3}");
        assert!(
            mean_z_err < 0.03,
            "slanted depth mean abs err too high: {mean_z_err:.4}"
        );
        assert!(
            mean_n_deg < 6.0,
            "slanted normal mean angle err too high: {mean_n_deg:.2}°"
        );

        // Determinism check: identical seed yields bitwise identical output.
        let res2 = patchmatch_stereo(
            &cam, &ref_img, &ref_pose, &src_img, &src_pose, &FullFrame, cfg,
        );
        assert_eq!(res.scores, res2.scores);

        // Degenerate bounds return all-NaN cleanly.
        let bad = patchmatch_stereo(
            &cam,
            &ref_img,
            &ref_pose,
            &src_img,
            &src_pose,
            &FullFrame,
            PatchMatchConfig {
                min_depth: 5.0,
                max_depth: 2.0,
                ..cfg
            },
        );
        assert!(bad.depth.iter().all(|v| v.is_nan()));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn patchmatch_mvs_recovers_depth_and_normal_with_occluded_source_view() {
        let (w, h) = (64_u32, 48_u32);
        let cam = Pinhole::try_new(90.0, 90.0, 32.0, 24.0).unwrap();
        let ref_pose = CameraPose::identity();
        let src1_pose = CameraPose::new(
            so3_exp(Vector3::new(0.02, -0.08, 0.01)),
            Vector3::new(-0.35, 0.02, 0.04),
        );
        let src2_pose = CameraPose::new(
            so3_exp(Vector3::new(-0.02, 0.07, -0.01)),
            Vector3::new(0.32, -0.03, 0.03),
        );
        let src3_pose = CameraPose::new(
            so3_exp(Vector3::new(0.05, 0.01, 0.0)),
            Vector3::new(0.02, -0.30, 0.02),
        );

        let gt_normal = Vector3::new(0.35, -0.22, -0.910).normalize();
        let gt_center = Vector3::new(0.0, 0.0, 2.5);
        let d_plane = gt_normal.dot(gt_center);

        let tex_at = |p: Vector3<f64>| -> u8 {
            let v = 127.5
                + 45.0 * (p.x * 13.0 + p.y * 7.0).sin()
                + 38.0 * (p.x * 9.0 - p.y * 15.0).cos()
                + 28.0 * ((p.x * 21.0).cos() * (p.y * 19.0).sin());
            v.round().clamp(0.0, 255.0) as u8
        };
        let render_view = |pose: &CameraPose| -> GrayImage {
            let mut raw = vec![0_u8; (w * h) as usize];
            let r_inv = pose.r.transpose();
            let c_world = pose.center();
            for y in 0..h {
                for x in 0..w {
                    let ray_c = cam
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let dir_w = r_inv * ray_c;
                    let t = (d_plane - gt_normal.dot(c_world)) / gt_normal.dot(dir_w);
                    raw[(y * w + x) as usize] = tex_at(c_world + dir_w * t);
                }
            }
            GrayImage::from_raw(w, h, raw).unwrap()
        };

        let ref_img = render_view(&ref_pose);
        let src1_img = render_view(&src1_pose);
        let src2_img = render_view(&src2_pose);
        // Third view is severely occluded / inverted noise across the entire frame!
        let mut occluded_raw = vec![0_u8; (w * h) as usize];
        for (i, b) in occluded_raw.iter_mut().enumerate() {
            *b = ((i * 73 + 19) % 251) as u8;
        }
        let src3_occluded = GrayImage::from_raw(w, h, occluded_raw).unwrap();

        let sources = [
            SourceView {
                image: &src1_img,
                pose: src1_pose,
            },
            SourceView {
                image: &src2_img,
                pose: src2_pose,
            },
            SourceView {
                image: &src3_occluded,
                pose: src3_pose,
            },
        ];
        let cfg = PatchMatchConfig {
            min_depth: 1.5,
            max_depth: 4.0,
            patch_radius: 3,
            patch_stride: 1,
            iterations: 4,
            min_zncc: 0.7,
            seed: 999,
            ..PatchMatchConfig::default()
        };
        let res = patchmatch_mvs(&cam, &ref_img, &ref_pose, &sources, &FullFrame, cfg);
        let mut errs = Vec::new();
        for y in 8..(h - 8) {
            for x in 8..(w - 8) {
                let ray = cam
                    .unproject(Point2::new(f64::from(x), f64::from(y)))
                    .unwrap();
                let ray_z1 = ray * (1.0 / ray.z);
                let gt_z = d_plane / gt_normal.dot(ray_z1);
                let z = f64::from(res.depth[(y * w + x) as usize]);
                if z.is_finite() {
                    errs.push((z - gt_z).abs());
                }
            }
        }
        assert!(
            errs.len() > 1000,
            "expected high MVS coverage despite occluded 3rd view, got {}",
            errs.len()
        );
        let mean_err = errs.iter().sum::<f64>() / errs.len() as f64;
        assert!(
            mean_err < 0.03,
            "N-view MVS mean depth err too high: {mean_err:.4}"
        );

        // Empty sources returns all-NaN cleanly.
        let empty = patchmatch_mvs(&cam, &ref_img, &ref_pose, &[], &FullFrame, cfg);
        assert!(empty.depth.iter().all(|v| v.is_nan()));

        // Workspace reuse produces bitwise-identical results across repeated calls.
        let mut ws = PatchMatchWorkspace::new();
        let ws1 = patchmatch_mvs_with_workspace(
            &cam, &ref_img, &ref_pose, &sources, &FullFrame, cfg, &mut ws,
        );
        let ws2 = patchmatch_mvs_with_workspace(
            &cam, &ref_img, &ref_pose, &sources, &FullFrame, cfg, &mut ws,
        );
        for (&a, &b) in res.depth.iter().zip(ws1.depth.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (&a, &b) in ws1.depth.iter().zip(ws2.depth.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn patchmatch_low_contrast_zncc_has_no_f32_truncation_bias() {
        // Low-contrast 7x7 patch around value 200 with 1 pixel differing by +1 (mean = 200 + 1/49,
        // std ≈ 0.1414). Storing `mean` as f32 previously leaked `sum(vr) * mean_s` into `cov`.
        let (w, h) = (15_usize, 15_usize);
        let cam = Pinhole::try_new(100.0, 100.0, 7.0, 7.0).unwrap();
        let mut ref_raw = vec![200u8; w * h];
        let mut src_raw = vec![200u8; w * h];
        ref_raw[7 * w + 7] = 201;
        // Anti-correlated source patch: exact ZNCC must be -1.0, never biased toward +1.0!
        src_raw[7 * w + 7] = 199;
        let rays: Vec<Option<Vector3<f64>>> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let r = cam.unproject(Point2::new(x as f64, y as f64))?;
                Some(r * (1.0 / r.z))
            })
            .collect();
        let mut ref_stats = vec![(0.0_f64, 0.0_f64); w * h];
        let mean: f64 = (48.0 * 200.0 + 201.0) / 49.0;
        let var: f64 = (48.0 * (200.0 - mean).powi(2) + (201.0 - mean).powi(2)) / 49.0;
        ref_stats[7 * w + 7] = (mean, var.sqrt());
        let ctx = PatchMatchContext {
            cam: &cam,
            ref_raw: &ref_raw,
            ref_stats: &ref_stats,
            sources: vec![PreparedSourceView {
                raw: &src_raw,
                depth: None,
                back_uv_range: None,
                w,
                h,
                rel_r: CameraPose::identity().r,
                rel_t: Vector3::zeros(),
            }],
            src_back_uvs: &[],
            w,
            h,
            rays,
            radius: 3,
            stride: 1,
            bilateral_lut: [1.0; 256],
            use_bilateral: false,
            min_patch_std: 1e-3,
            gc_weight: 0.0,
            gc_max_reproj: 0.0,
        };
        let sc = eval_slanted_zncc_multiview(&ctx, 7, 7, 2.0, Vector3::new(0.0, 0.0, -1.0))
            .expect("valid anti-correlated ZNCC");
        assert!(
            (sc + 1.0).abs() < 1e-6,
            "expected exact anti-correlated ZNCC = -1.0, got {sc}"
        );
    }

    #[test]
    fn patchmatch_rejects_grazing_interior_ray_even_when_corners_pass() {
        // Construct a synthetic ray field mimicking barrel lens curvature where all 4 corners
        // satisfy `n · ray < -1e-6` while the interior bows past `n · ray >= 0`.
        let (w, h) = (9_usize, 9_usize);
        let cam = Pinhole::try_new(100.0, 100.0, 4.0, 4.0).unwrap();
        let mut raw = vec![100u8; w * h];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = 100 + ((i * 17) % 50) as u8;
        }
        let mut rays = vec![Some(Vector3::new(0.0, 0.0, 1.0)); w * h];
        // Normal nearly vertical (+y, tiny -z): corners have y = -0.2 (n · ray < 0),
        // while interior pixel (4, 1) bows to y = +0.2 (n · ray > 0).
        for y in 0..h {
            for x in 0..w {
                rays[y * w + x] = Some(Vector3::new(0.0, -0.2, 1.0));
            }
        }
        rays[w + 4] = Some(Vector3::new(0.0, 0.2, 1.0));
        let ref_stats = vec![(120.0_f64, 15.0_f64); w * h];
        let ctx = PatchMatchContext {
            cam: &cam,
            ref_raw: &raw,
            ref_stats: &ref_stats,
            sources: vec![PreparedSourceView {
                raw: &raw,
                depth: None,
                back_uv_range: None,
                w,
                h,
                rel_r: CameraPose::identity().r,
                rel_t: Vector3::new(0.1, 0.0, 0.0),
            }],
            src_back_uvs: &[],
            w,
            h,
            rays,
            radius: 3,
            stride: 1,
            bilateral_lut: [1.0; 256],
            use_bilateral: false,
            min_patch_std: 1e-3,
            gc_weight: 0.0,
            gc_max_reproj: 0.0,
        };
        let n = Vector3::new(0.0, 0.995, -0.1).normalize();
        let query = PatchPlaneQuery {
            cx: 4,
            cy: 4,
            d_plane: -0.5,
            normal: n,
            mean_r: 120.0,
            std_r: 15.0,
        };
        assert!(
            eval_slanted_zncc_single(&ctx, &ctx.sources[0], &query).is_none(),
            "patch with interior behind-plane ray must be rejected"
        );
    }

    #[test]
    fn patchmatch_bilateral_weighting_preserves_depth_step_sharpness() {
        let (w, h) = (48_u32, 32_u32);
        let cam = Pinhole::try_new(90.0, 90.0, 24.0, 16.0).unwrap();
        let ref_pose = CameraPose::identity();
        let src_left_pose = CameraPose::new(CameraPose::identity().r, Vector3::new(0.35, 0.0, 0.0));
        let src_right_pose =
            CameraPose::new(CameraPose::identity().r, Vector3::new(-0.35, 0.0, 0.0));
        let fg_tex = |x: f64, y: f64| -> u8 {
            (205.0 + 35.0 * (x * 16.0).sin() * (y * 14.0).cos())
                .round()
                .clamp(160.0, 255.0) as u8
        };
        let bg_tex = |x: f64, y: f64| -> u8 {
            (45.0 + 25.0 * (x * 12.0 + y * 15.0).cos())
                .round()
                .clamp(0.0, 90.0) as u8
        };
        let render = |pose: &CameraPose| -> GrayImage {
            let mut raw = vec![0u8; (w * h) as usize];
            let c_w = pose.center();
            for y in 0..h {
                for x in 0..w {
                    let ray = cam
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let p_bg = c_w + ray * (4.0 / ray.z);
                    let p_fg = c_w + ray * (2.2 / ray.z);
                    raw[(y * w + x) as usize] = if p_fg.x > 0.0 {
                        fg_tex(p_fg.x, p_fg.y)
                    } else {
                        bg_tex(p_bg.x, p_bg.y)
                    };
                }
            }
            GrayImage::from_raw(w, h, raw).unwrap()
        };
        let ref_img = render(&ref_pose);
        let src_left = render(&src_left_pose);
        let src_right = render(&src_right_pose);
        let sources = [
            SourceView {
                image: &src_left,
                pose: src_left_pose,
            },
            SourceView {
                image: &src_right,
                pose: src_right_pose,
            },
        ];
        let base_cfg = PatchMatchConfig {
            min_depth: 1.5,
            max_depth: 5.0,
            patch_radius: 3,
            patch_stride: 1,
            iterations: 4,
            min_zncc: 0.45,
            seed: 123,
            bilateral_gamma: 0.0,
            min_patch_std: 1e-3,
        };
        let r_unw = patchmatch_mvs(&cam, &ref_img, &ref_pose, &sources, &FullFrame, base_cfg);
        let r_bil = patchmatch_mvs(
            &cam,
            &ref_img,
            &ref_pose,
            &sources,
            &FullFrame,
            PatchMatchConfig {
                bilateral_gamma: 40.0,
                ..base_cfg
            },
        );
        let err_near_edge = |r: &PatchMatchResult| -> f64 {
            let (mut s, mut n) = (0.0_f64, 0usize);
            for y in 8..(h - 8) {
                for x in 21..27_u32 {
                    let z = f64::from(r.depth[(y * w + x) as usize]);
                    let gt = if x >= 24 { 2.2 } else { 4.0 };
                    if z.is_finite() {
                        s += (z - gt).abs();
                        n += 1;
                    }
                }
            }
            s / n.max(1) as f64
        };
        let e_unw = err_near_edge(&r_unw);
        let e_bil = err_near_edge(&r_bil);
        assert!(
            e_bil < 0.20 && e_bil <= e_unw + 0.05,
            "bilateral edge err ({e_bil:.3}) too high vs unweighted ({e_unw:.3})"
        );
    }
}
