//! Coarse-to-fine Pyramid `PatchMatch` MVS (ACMH/ACMM style; Xu & Tao, CVPR 2019) with
//! exact pixel-center [`ScaledCamera`] adaptation, 3-D plane-projected hypothesis upsampling,
//! and confidence-gated coarse fallback for low-frequency regions.

use crate::adaptive_stereo::downsample_2x_gray;
use crate::depth_filter::{DepthFilterConfig, DepthView, filter_depth_maps};
use crate::patchmatch::{
    GeometricConsistencyConfig, GeometricConsistencyPass, GeometricSourceView, PatchMatchConfig,
    PatchMatchResult, PatchMatchWorkspace, SourceView, patchmatch_mvs_geometric_with_workspace,
    patchmatch_mvs_with_init_workspace,
};
use leto::{FixedMatrix, Point2, Vector3};
use theia_core::{CameraModel, CameraPose, GrayImage, MaskPredicate, Result};

/// Exact pixel-center-scaled camera adapter wrapping any [`CameraModel<f64>`].
///
/// Maps coarse pixel coordinates `uv_c` to fine pixel coordinates via
/// `uv_f = (uv_c + 0.5) * (sx, sy) - 0.5` and its exact algebraic inverse
/// `uv_c = (uv_f + 0.5) / (sx, sy) - 0.5`. Works identically for `Pinhole`,
/// `SimpleRadial`, `BrownConrady`, `KannalaBrandtFisheye`, and `DivisionModel`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaledCamera<C: CameraModel<f64>> {
    /// Underlying full-resolution camera model.
    pub cam: C,
    /// Horizontal scale factor (`fine_width / coarse_width`).
    pub sx: f64,
    /// Vertical scale factor (`fine_height / coarse_height`).
    pub sy: f64,
}

impl<C: CameraModel<f64>> ScaledCamera<C> {
    /// Construct a scaled camera adapter with explicit positive scale factors `(sx, sy)`.
    #[must_use]
    pub fn new(cam: C, sx: f64, sy: f64) -> Self {
        Self {
            cam,
            sx: if sx.is_finite() && sx > 0.0 { sx } else { 1.0 },
            sy: if sy.is_finite() && sy > 0.0 { sy } else { 1.0 },
        }
    }

    /// Construct a scaled camera adapter matching fine dimensions `(fine_w, fine_h)`
    /// to coarse dimensions `(coarse_w, coarse_h)`.
    #[must_use]
    pub fn from_dims(cam: C, fine_w: u32, fine_h: u32, coarse_w: u32, coarse_h: u32) -> Self {
        let sx = if coarse_w > 0 && fine_w > 0 {
            f64::from(fine_w) / f64::from(coarse_w)
        } else {
            1.0
        };
        let sy = if coarse_h > 0 && fine_h > 0 {
            f64::from(fine_h) / f64::from(coarse_h)
        } else {
            1.0
        };
        Self::new(cam, sx, sy)
    }

    #[inline]
    fn to_fine(self, uv_c: Point2<f64>) -> Point2<f64> {
        Point2::new(
            (uv_c.x + 0.5) * self.sx - 0.5,
            (uv_c.y + 0.5) * self.sy - 0.5,
        )
    }

    #[inline]
    fn to_coarse(self, uv_f: Point2<f64>) -> Point2<f64> {
        Point2::new(
            (uv_f.x + 0.5) / self.sx - 0.5,
            (uv_f.y + 0.5) / self.sy - 0.5,
        )
    }
}

impl<C: CameraModel<f64>> CameraModel<f64> for ScaledCamera<C> {
    const NUM_PARAMS: usize = C::NUM_PARAMS;
    const PRINCIPAL_POINT_INDICES: [usize; 2] = C::PRINCIPAL_POINT_INDICES;

    #[inline]
    fn project(&self, p_cam: Vector3<f64>) -> Option<Point2<f64>> {
        let uv_f = self.cam.project(p_cam)?;
        Some(self.to_coarse(uv_f))
    }

    #[inline]
    fn unproject(&self, uv: Point2<f64>) -> Option<Vector3<f64>> {
        self.cam.unproject(self.to_fine(uv))
    }

    fn project_jacobian(&self, p_cam: Vector3<f64>) -> Option<(FixedMatrix<f64, 2, 3>, [f64; 18])> {
        let (mut jp, mut jk) = self.cam.project_jacobian(p_cam)?;
        let inv_sx = 1.0 / self.sx;
        let inv_sy = 1.0 / self.sy;
        for col in 0..3 {
            jp[(0, col)] *= inv_sx;
            jp[(1, col)] *= inv_sy;
        }
        let n = C::NUM_PARAMS.min(9);
        for k in 0..n {
            jk[k] *= inv_sx;
            jk[n + k] *= inv_sy;
        }
        Some((jp, jk))
    }

    fn principal_point(&self) -> (f64, f64) {
        let (cx, cy) = self.cam.principal_point();
        ((cx + 0.5) / self.sx - 0.5, (cy + 0.5) / self.sy - 0.5)
    }

    fn focal_lengths(&self) -> (f64, f64) {
        let (fx, fy) = self.cam.focal_lengths();
        (fx / self.sx, fy / self.sy)
    }

    fn write_params(&self, out: &mut [f64]) {
        self.cam.write_params(out);
    }

    fn with_params(&self, params: &[f64]) -> Result<Self> {
        Ok(Self {
            cam: self.cam.with_params(params)?,
            sx: self.sx,
            sy: self.sy,
        })
    }
}

/// Pixel-center-scaled [`MaskPredicate`] adapter aligning a full-resolution mask to a pyramid level.
#[derive(Clone, Copy, Debug)]
pub struct ScaledMask<'a, M: MaskPredicate<f64>> {
    /// Underlying full-resolution mask predicate.
    pub mask: &'a M,
    /// Horizontal scale factor (`fine_width / coarse_width`).
    pub sx: f64,
    /// Vertical scale factor (`fine_height / coarse_height`).
    pub sy: f64,
    /// Full-resolution image width in pixels.
    pub fine_w: f64,
    /// Full-resolution image height in pixels.
    pub fine_h: f64,
}

impl<'a, M: MaskPredicate<f64>> ScaledMask<'a, M> {
    /// Construct a scaled mask adapter matching `(fine_w, fine_h)` to `(coarse_w, coarse_h)`.
    #[must_use]
    pub fn from_dims(mask: &'a M, fine_w: u32, fine_h: u32, coarse_w: u32, coarse_h: u32) -> Self {
        let sx = if coarse_w > 0 && fine_w > 0 {
            f64::from(fine_w) / f64::from(coarse_w)
        } else {
            1.0
        };
        let sy = if coarse_h > 0 && fine_h > 0 {
            f64::from(fine_h) / f64::from(coarse_h)
        } else {
            1.0
        };
        Self {
            mask,
            sx,
            sy,
            fine_w: f64::from(fine_w),
            fine_h: f64::from(fine_h),
        }
    }
}

impl<M: MaskPredicate<f64>> MaskPredicate<f64> for ScaledMask<'_, M> {
    #[inline]
    fn contains(&self, x: f64, y: f64, _w: f64, _h: f64) -> bool {
        let xf = (x + 0.5) * self.sx - 0.5;
        let yf = (y + 0.5) * self.sy - 0.5;
        self.mask.contains(xf, yf, self.fine_w, self.fine_h)
    }
}

/// Configuration for coarse-to-fine Pyramid `PatchMatch` MVS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyramidPatchMatchConfig {
    /// Base `PatchMatch` configuration applied at full resolution (depth bounds, patch radius,
    /// bilateral gamma, `min_zncc`, `min_patch_std`, and base PRNG seed).
    pub base: PatchMatchConfig,
    /// Number of pyramid levels (clamped to `1..=3`; `1` = full resolution only).
    pub levels: usize,
    /// Propagation/refinement iterations at each coarse level (`level > 0`).
    pub coarse_iterations: usize,
    /// Propagation/refinement iterations at full resolution (`level == 0`).
    pub fine_iterations: usize,
    /// Relaxed minimum patch standard deviation on coarse levels so low-frequency regions can
    /// lock onto broad texture gradients.
    pub coarse_min_patch_std: f64,
    /// If `Some(min_zncc)`, fine-level invalid pixels inherit a plane-projected coarse hypothesis
    /// whenever the coarse ZNCC score is at least `min_zncc` and the pixel lies inside `mask`.
    /// Defaults to `None` (opt-in) so unmasked noisy backdrops are not filled during Pass 1;
    /// enable with a tight foreground mask (e.g. `Some(0.65)`) when smooth interiors are desired.
    pub coarse_fallback_zncc: Option<f64>,
}

impl Default for PyramidPatchMatchConfig {
    fn default() -> Self {
        Self {
            base: PatchMatchConfig::default(),
            levels: 2,
            coarse_iterations: 4,
            fine_iterations: 3,
            coarse_min_patch_std: 1.5,
            coarse_fallback_zncc: None,
        }
    }
}

/// Reusable scratch buffer pool for zero-churn repeated [`patchmatch_mvs_pyramid_with_workspace`] calls.
#[derive(Clone, Default)]
pub struct PyramidPatchMatchWorkspace {
    /// Inner single-level `PatchMatch` workspace reused across all pyramid levels.
    pub pm_ws: PatchMatchWorkspace,
    ref_pyr: Vec<GrayImage>,
    src_pyrs: Vec<Vec<GrayImage>>,
}

impl PyramidPatchMatchWorkspace {
    /// Allocate an empty reusable pyramid `PatchMatch` workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

fn empty_patchmatch_result(width: u32, height: u32) -> PatchMatchResult {
    let n = (width as usize).saturating_mul(height as usize);
    PatchMatchResult {
        width,
        height,
        depth: vec![f32::NAN; n],
        normals: vec![[f32::NAN; 3]; n],
        scores: vec![-1.0_f32; n],
    }
}

fn build_pyramid_into(base: &GrayImage, levels: usize, out: &mut Vec<GrayImage>) {
    out.clear();
    if levels <= 1 {
        return;
    }
    let mut prev = base;
    // Note: store downsampled levels only (`level 1..levels`); level 0 borrows `base` directly.
    for _ in 1..levels {
        if prev.width() < 8 || prev.height() < 8 {
            break;
        }
        let next = downsample_2x_gray(prev);
        if next.width() < 4 || next.height() < 4 {
            break;
        }
        out.push(next);
        prev = &out[out.len() - 1];
    }
}

fn normalize_unit_normal(raw: [f32; 3], ray_z1: Vector3<f64>) -> Option<Vector3<f64>> {
    if !raw.iter().all(|c| c.is_finite()) {
        return None;
    }
    let v = Vector3::new(f64::from(raw[0]), f64::from(raw[1]), f64::from(raw[2]));
    let len = v.norm();
    if !len.is_finite() || len <= 1e-6 {
        return None;
    }
    let mut unit = v * (1.0 / len);
    if unit.dot(ray_z1) > 0.0 {
        unit = -unit;
    }
    Some(unit)
}

fn best_coarse_neighbor(
    coarse: &PatchMatchResult,
    xc: f64,
    yc: f64,
    min_depth: f64,
    max_depth: f64,
) -> Option<(usize, usize, usize)> {
    let cw = coarse.width as usize;
    let ch = coarse.height as usize;
    if cw == 0 || ch == 0 {
        return None;
    }
    let x0 = (xc.floor().max(0.0) as usize).min(cw - 1);
    let y0 = (yc.floor().max(0.0) as usize).min(ch - 1);
    let x1 = (x0 + 1).min(cw - 1);
    let y1 = (y0 + 1).min(ch - 1);

    let mut best: Option<(usize, usize, usize, f32, f64)> = None;
    let candidates = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
    for (cx, cy) in candidates {
        let idx = cy * cw + cx;
        let z = f64::from(coarse.depth[idx]);
        let score = coarse.scores[idx];
        if !z.is_finite() || z < min_depth || z > max_depth || !score.is_finite() {
            continue;
        }
        let dx = cx as f64 - xc;
        let dy = cy as f64 - yc;
        let dist2 = dx * dx + dy * dy;
        let replace = match best {
            None => true,
            Some((_, _, _, bs, bd2)) => score > bs || ((score - bs).abs() <= 1e-6 && dist2 < bd2),
        };
        if replace {
            best = Some((cx, cy, idx, score, dist2));
        }
    }
    best.map(|(cx, cy, idx, _, _)| (cx, cy, idx))
}

/// Upsample a coarse [`PatchMatchResult`] to `(fine_w, fine_h)` using exact 3-D plane projection.
///
/// For each fine pixel `(x_f, y_f)`, selects the highest-ZNCC valid coarse neighbor in the `2×2`
/// footprint, reconstructs its 3-D plane `n_c · X = d_plane` with
/// `d_plane = z_c * (n_c · ray_c)`, and intersects the fine ray via `z_f = d_plane / (n_c · ray_f)`.
/// Both `coarse_cam` and `fine_cam` may be arbitrary nonlinear [`CameraModel<f64>`] implementations.
#[must_use]
pub fn upsample_patchmatch_plane_projected<CC: CameraModel<f64>, CF: CameraModel<f64>>(
    coarse: &PatchMatchResult,
    coarse_cam: &CC,
    fine_cam: &CF,
    fine_w: u32,
    fine_h: u32,
    min_depth: f64,
    max_depth: f64,
) -> PatchMatchResult {
    let mut out = empty_patchmatch_result(fine_w, fine_h);
    let cw = coarse.width as usize;
    let ch = coarse.height as usize;
    let fw = fine_w as usize;
    let fh = fine_h as usize;
    let c_len = cw.saturating_mul(ch);
    if cw == 0
        || ch == 0
        || fw == 0
        || fh == 0
        || coarse.depth.len() != c_len
        || coarse.normals.len() != c_len
        || coarse.scores.len() != c_len
    {
        return out;
    }

    let sx = fw as f64 / cw as f64;
    let sy = fh as f64 / ch as f64;
    for yf in 0..fh {
        let yc = (yf as f64 + 0.5) / sy - 0.5;
        let row = yf * fw;
        for xf in 0..fw {
            let xc = (xf as f64 + 0.5) / sx - 0.5;
            let Some((cx, cy, c_idx)) = best_coarse_neighbor(coarse, xc, yc, min_depth, max_depth)
            else {
                continue;
            };
            let Some(ray_c) = coarse_cam.unproject(Point2::new(cx as f64, cy as f64)) else {
                continue;
            };
            let Some(ray_f) = fine_cam.unproject(Point2::new(xf as f64, yf as f64)) else {
                continue;
            };
            if ray_c.z <= 1e-6 || ray_f.z <= 1e-6 {
                continue;
            }
            let ray_c_z1 = ray_c * (1.0 / ray_c.z);
            let ray_f_z1 = ray_f * (1.0 / ray_f.z);
            let Some(n_c) = normalize_unit_normal(coarse.normals[c_idx], ray_c_z1) else {
                continue;
            };
            let z_c = f64::from(coarse.depth[c_idx]);
            let d_plane = z_c * n_c.dot(ray_c_z1);
            let denom = n_c.dot(ray_f_z1);
            if !denom.is_finite() || denom >= -1e-6 {
                continue;
            }
            let z_f = d_plane / denom;
            if !z_f.is_finite() || z_f < min_depth || z_f > max_depth {
                continue;
            }
            let f_idx = row + xf;
            out.depth[f_idx] = z_f as f32;
            out.normals[f_idx] = [n_c.x as f32, n_c.y as f32, n_c.z as f32];
            out.scores[f_idx] = coarse.scores[c_idx];
        }
    }
    out
}

fn merge_coarse_fallback<M: MaskPredicate<f64>>(
    fine: &mut PatchMatchResult,
    upsampled: &PatchMatchResult,
    mask: &M,
    fallback_min_zncc: f64,
) {
    let w = fine.width as usize;
    let h = fine.height as usize;
    let wf = w as f64;
    let hf = h as f64;
    let thresh = fallback_min_zncc as f32;
    for y in 0..h {
        let yf = y as f64;
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if fine.depth[idx].is_finite() {
                continue;
            }
            let z_c = upsampled.depth[idx];
            let s_c = upsampled.scores[idx];
            if z_c.is_finite()
                && s_c.is_finite()
                && s_c >= thresh
                && mask.contains(x as f64, yf, wf, hf)
            {
                fine.depth[idx] = z_c;
                fine.normals[idx] = upsampled.normals[idx];
                fine.scores[idx] = s_c;
            }
        }
    }
}

/// Coarse-to-fine Pyramid `PatchMatch` MVS (allocates a temporary workspace).
#[must_use]
pub fn patchmatch_mvs_pyramid<C: CameraModel<f64> + Sync, M: MaskPredicate<f64> + Sync>(
    cam: &C,
    ref_img: &GrayImage,
    ref_pose: &CameraPose,
    sources: &[SourceView<'_>],
    mask: &M,
    cfg: PyramidPatchMatchConfig,
) -> PatchMatchResult {
    let mut ws = PyramidPatchMatchWorkspace::new();
    patchmatch_mvs_pyramid_with_workspace(cam, ref_img, ref_pose, sources, mask, cfg, &mut ws)
}

fn run_coarse_levels<C: CameraModel<f64> + Sync, M: MaskPredicate<f64> + Sync>(
    cam: &C,
    ref_view: SourceView<'_>,
    sources: &[SourceView<'_>],
    mask: &M,
    cfg: PyramidPatchMatchConfig,
    ws: &mut PyramidPatchMatchWorkspace,
) -> Option<(PatchMatchResult, ScaledCamera<C>)> {
    let full_w = ref_view.image.width();
    let full_h = ref_view.image.height();
    let actual_coarse_levels = ws.ref_pyr.len();
    let mut prev_res: Option<(PatchMatchResult, ScaledCamera<C>)> = None;

    for lvl in (1..=actual_coarse_levels).rev() {
        let ref_lvl = &ws.ref_pyr[lvl - 1];
        let lvl_cam =
            ScaledCamera::from_dims(*cam, full_w, full_h, ref_lvl.width(), ref_lvl.height());
        let lvl_mask =
            ScaledMask::from_dims(mask, full_w, full_h, ref_lvl.width(), ref_lvl.height());
        let lvl_sources: Vec<SourceView<'_>> = sources
            .iter()
            .zip(ws.src_pyrs.iter())
            .filter_map(|(sv, pyr)| {
                let img = pyr.get(lvl - 1)?;
                Some(SourceView {
                    image: img,
                    pose: sv.pose,
                })
            })
            .collect();
        if lvl_sources.is_empty() {
            continue;
        }
        let init = prev_res.as_ref().map(|(pr, pcam)| {
            upsample_patchmatch_plane_projected(
                pr,
                pcam,
                &lvl_cam,
                ref_lvl.width(),
                ref_lvl.height(),
                cfg.base.min_depth,
                cfg.base.max_depth,
            )
        });
        let lvl_cfg = PatchMatchConfig {
            iterations: cfg.coarse_iterations.max(1),
            min_zncc: cfg.base.min_zncc.min(0.2),
            min_patch_std: cfg.coarse_min_patch_std,
            seed: cfg
                .base
                .seed
                .wrapping_add((lvl as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            ..cfg.base
        };
        let res = patchmatch_mvs_with_init_workspace(
            &lvl_cam,
            SourceView {
                image: ref_lvl,
                pose: ref_view.pose,
            },
            &lvl_sources,
            &lvl_mask,
            lvl_cfg,
            init.as_ref(),
            &mut ws.pm_ws,
        );
        prev_res = Some((res, lvl_cam));
    }
    prev_res
}

/// Workspace-reusing coarse-to-fine Pyramid `PatchMatch` MVS.
///
/// Builds a `levels`-stage (`1..=3`) 2× box-downsampled pyramid, runs slanted-plane `PatchMatch`
/// from coarsest to finest using [`ScaledCamera`] and [`ScaledMask`], seeds each finer stage via
/// exact 3-D plane projection ([`upsample_patchmatch_plane_projected`]), and optionally fills
/// remaining full-resolution invalid pixels from high-confidence coarse planes.
#[must_use]
pub fn patchmatch_mvs_pyramid_with_workspace<
    C: CameraModel<f64> + Sync,
    M: MaskPredicate<f64> + Sync,
>(
    cam: &C,
    ref_img: &GrayImage,
    ref_pose: &CameraPose,
    sources: &[SourceView<'_>],
    mask: &M,
    cfg: PyramidPatchMatchConfig,
    ws: &mut PyramidPatchMatchWorkspace,
) -> PatchMatchResult {
    let ref_view = SourceView {
        image: ref_img,
        pose: *ref_pose,
    };
    let levels = cfg.levels.clamp(1, 3);
    if levels == 1 || ref_img.width() < 8 || ref_img.height() < 8 || sources.is_empty() {
        let mut fine_cfg = cfg.base;
        fine_cfg.iterations = if cfg.fine_iterations > 0 {
            cfg.fine_iterations
        } else {
            cfg.base.iterations
        };
        return patchmatch_mvs_with_init_workspace(
            cam,
            ref_view,
            sources,
            mask,
            fine_cfg,
            None,
            &mut ws.pm_ws,
        );
    }

    build_pyramid_into(ref_img, levels, &mut ws.ref_pyr);
    let actual_coarse_levels = ws.ref_pyr.len();
    if actual_coarse_levels == 0 {
        let mut fine_cfg = cfg.base;
        fine_cfg.iterations = cfg.fine_iterations.max(1);
        return patchmatch_mvs_with_init_workspace(
            cam,
            ref_view,
            sources,
            mask,
            fine_cfg,
            None,
            &mut ws.pm_ws,
        );
    }

    ws.src_pyrs.resize_with(sources.len(), Vec::new);
    ws.src_pyrs.truncate(sources.len());
    for (sv, pyr) in sources.iter().zip(ws.src_pyrs.iter_mut()) {
        build_pyramid_into(sv.image, actual_coarse_levels + 1, pyr);
    }

    let full_w = ref_img.width();
    let full_h = ref_img.height();
    let prev_res = run_coarse_levels(cam, ref_view, sources, mask, cfg, ws);

    let fine_init = prev_res.as_ref().map(|(pr, pcam)| {
        upsample_patchmatch_plane_projected(
            pr,
            pcam,
            cam,
            full_w,
            full_h,
            cfg.base.min_depth,
            cfg.base.max_depth,
        )
    });
    let fine_cfg = PatchMatchConfig {
        iterations: cfg.fine_iterations.max(1),
        ..cfg.base
    };
    let mut fine_res = patchmatch_mvs_with_init_workspace(
        cam,
        ref_view,
        sources,
        mask,
        fine_cfg,
        fine_init.as_ref(),
        &mut ws.pm_ws,
    );

    if let (Some(fb_zncc), Some(up)) = (cfg.coarse_fallback_zncc, fine_init.as_ref())
        && fb_zncc.is_finite()
    {
        merge_coarse_fallback(&mut fine_res, up, mask, fb_zncc);
    }
    fine_res
}

fn apply_depth_filter_to_batch<C: CameraModel<f64> + Sync>(
    cam: &C,
    poses: &[CameraPose],
    dims: (u32, u32),
    batch: &mut [PatchMatchResult],
    filter_cfg: DepthFilterConfig,
) {
    let dviews: Vec<DepthView<'_, C>> = batch
        .iter()
        .zip(poses)
        .map(|(res, &pose)| DepthView {
            cam,
            pose,
            width: dims.0,
            height: dims.1,
            depth: &res.depth,
            normals: Some(&res.normals),
        })
        .collect();
    let filtered = filter_depth_maps(&dviews, filter_cfg);
    for (res, filt) in batch.iter_mut().zip(filtered) {
        for (px, fd) in filt.into_iter().enumerate() {
            if fd.is_finite() {
                res.depth[px] = fd;
            } else {
                res.depth[px] = f32::NAN;
                res.normals[px] = [f32::NAN; 3];
                res.scores[px] = -1.0;
            }
        }
    }
}

fn run_coarse_gc_verified_batch_with<
    'a,
    C: CameraModel<f64> + Sync,
    M: MaskPredicate<f64> + Sync + 'a,
>(
    cam: &C,
    views: &[SourceView<'_>],
    neighbors: &[Vec<usize>],
    mask_at: impl Fn(usize) -> &'a M,
    cfg: PyramidPatchMatchConfig,
    gc_cfg: GeometricConsistencyConfig,
    filter_cfg: DepthFilterConfig,
) -> (Vec<PatchMatchResult>, ScaledCamera<C>) {
    let full_w = views[0].image.width();
    let full_h = views[0].image.height();
    let coarse_imgs: Vec<GrayImage> = views.iter().map(|v| downsample_2x_gray(v.image)).collect();
    let cw = coarse_imgs[0].width();
    let ch = coarse_imgs[0].height();
    let c_cam = ScaledCamera::from_dims(*cam, full_w, full_h, cw, ch);
    let mut pm_ws = PatchMatchWorkspace::new();

    let n = views.len();
    let mut p1: Vec<PatchMatchResult> = Vec::with_capacity(n);
    for i in 0..n {
        let c_mask = ScaledMask::from_dims(mask_at(i), full_w, full_h, cw, ch);
        let srcs: Vec<SourceView<'_>> = neighbors[i]
            .iter()
            .filter(|&&s| s < n)
            .map(|&s| SourceView {
                image: &coarse_imgs[s],
                pose: views[s].pose,
            })
            .collect();
        let c_cfg = PatchMatchConfig {
            iterations: cfg.coarse_iterations.max(1),
            min_patch_std: cfg.coarse_min_patch_std,
            seed: cfg
                .base
                .seed
                .wrapping_add(i as u64)
                .wrapping_add(0x9E37_79B9_7F4A_7C15),
            ..cfg.base
        };
        p1.push(patchmatch_mvs_with_init_workspace(
            &c_cam,
            SourceView {
                image: &coarse_imgs[i],
                pose: views[i].pose,
            },
            &srcs,
            &c_mask,
            c_cfg,
            None,
            &mut pm_ws,
        ));
    }

    let mut p2: Vec<PatchMatchResult> = Vec::with_capacity(n);
    for i in 0..n {
        let c_mask = ScaledMask::from_dims(mask_at(i), full_w, full_h, cw, ch);
        let gsrcs: Vec<GeometricSourceView<'_>> = neighbors[i]
            .iter()
            .filter(|&&s| s < n)
            .map(|&s| GeometricSourceView {
                view: SourceView {
                    image: &coarse_imgs[s],
                    pose: views[s].pose,
                },
                depth: &p1[s].depth,
            })
            .collect();
        let c_cfg = PatchMatchConfig {
            iterations: 2,
            min_patch_std: cfg.coarse_min_patch_std,
            seed: cfg.base.seed.wrapping_add(1000 + i as u64),
            ..cfg.base
        };
        p2.push(patchmatch_mvs_geometric_with_workspace(
            &c_cam,
            SourceView {
                image: &coarse_imgs[i],
                pose: views[i].pose,
            },
            GeometricConsistencyPass {
                sources: &gsrcs,
                init: Some(&p1[i]),
                config: gc_cfg,
            },
            &c_mask,
            c_cfg,
            &mut pm_ws,
        ));
    }

    let poses: Vec<CameraPose> = views.iter().map(|v| v.pose).collect();
    apply_depth_filter_to_batch(&c_cam, &poses, (cw, ch), &mut p2, filter_cfg);
    (p2, c_cam)
}

fn patchmatch_mvs_pyramid_geometric_batch_with<
    'a,
    C: CameraModel<f64> + Sync,
    M: MaskPredicate<f64> + Sync + 'a,
>(
    cam: &C,
    views: &[SourceView<'_>],
    neighbors: &[Vec<usize>],
    mask_at: impl Fn(usize) -> &'a M,
    cfg: PyramidPatchMatchConfig,
    gc_cfg: GeometricConsistencyConfig,
    filter_cfg: DepthFilterConfig,
) -> Vec<PatchMatchResult> {
    let n = views.len();
    if n == 0 || neighbors.len() != n {
        return Vec::new();
    }
    let full_w = views[0].image.width();
    let full_h = views[0].image.height();
    let (coarse_verified, c_cam) =
        run_coarse_gc_verified_batch_with(cam, views, neighbors, &mask_at, cfg, gc_cfg, filter_cfg);

    let mut pm_ws = PatchMatchWorkspace::new();
    let mut upsampled_list: Vec<PatchMatchResult> = Vec::with_capacity(n);
    let mut fine_p1: Vec<PatchMatchResult> = Vec::with_capacity(n);

    for (i, cv) in coarse_verified.iter().enumerate() {
        let m_i = mask_at(i);
        let up = upsample_patchmatch_plane_projected(
            cv,
            &c_cam,
            cam,
            full_w,
            full_h,
            cfg.base.min_depth,
            cfg.base.max_depth,
        );
        let srcs: Vec<SourceView<'_>> = neighbors[i]
            .iter()
            .filter_map(|&s| (s < n).then_some(views[s]))
            .collect();
        let f_cfg = PatchMatchConfig {
            iterations: cfg.fine_iterations.max(1),
            seed: cfg.base.seed.wrapping_add(2000 + i as u64),
            ..cfg.base
        };
        let mut p1 = patchmatch_mvs_with_init_workspace(
            cam,
            views[i],
            &srcs,
            m_i,
            f_cfg,
            Some(&up),
            &mut pm_ws,
        );
        // Safe fill strictly from geometrically-verified coarse planes (backdrop noise already removed).
        merge_coarse_fallback(&mut p1, &up, m_i, cfg.base.min_zncc);
        upsampled_list.push(up);
        fine_p1.push(p1);
    }

    let mut fine_p2: Vec<PatchMatchResult> = Vec::with_capacity(n);
    for i in 0..n {
        let m_i = mask_at(i);
        let gsrcs: Vec<GeometricSourceView<'_>> = neighbors[i]
            .iter()
            .filter(|&&s| s < n)
            .map(|&s| GeometricSourceView {
                view: views[s],
                depth: &fine_p1[s].depth,
            })
            .collect();
        let f_cfg = PatchMatchConfig {
            iterations: 2,
            seed: cfg.base.seed.wrapping_add(3000 + i as u64),
            ..cfg.base
        };
        let mut p2 = patchmatch_mvs_geometric_with_workspace(
            cam,
            views[i],
            GeometricConsistencyPass {
                sources: &gsrcs,
                init: Some(&fine_p1[i]),
                config: gc_cfg,
            },
            m_i,
            f_cfg,
            &mut pm_ws,
        );
        merge_coarse_fallback(&mut p2, &upsampled_list[i], m_i, cfg.base.min_zncc);
        fine_p2.push(p2);
    }
    fine_p2
}

/// True 2-pass multi-scale geometric-consistency Pyramid `PatchMatch` MVS batch pipeline.
///
/// Runs Pass-1 photometric + Pass-2 GC + multi-view [`filter_depth_maps`] across all views at `1/2×`
/// scale first so dark/noisy backdrop matches are geometrically eliminated while wide coarse
/// patches capture smooth foreground surfaces. Then upsamples the **verified** coarse planes via
/// [`upsample_patchmatch_plane_projected`] to seed full-resolution Pass-1 + Pass-2 GC, safely
/// inheriting verified coarse planes into remaining smooth full-resolution interior gaps.
#[must_use]
pub fn patchmatch_mvs_pyramid_geometric_batch<
    C: CameraModel<f64> + Sync,
    M: MaskPredicate<f64> + Sync,
>(
    cam: &C,
    views: &[SourceView<'_>],
    neighbors: &[Vec<usize>],
    mask: &M,
    cfg: PyramidPatchMatchConfig,
    gc_cfg: GeometricConsistencyConfig,
    filter_cfg: DepthFilterConfig,
) -> Vec<PatchMatchResult> {
    patchmatch_mvs_pyramid_geometric_batch_with(
        cam,
        views,
        neighbors,
        |_| mask,
        cfg,
        gc_cfg,
        filter_cfg,
    )
}

/// Per-view masked variant of [`patchmatch_mvs_pyramid_geometric_batch`].
///
/// Applies `&masks[vi]` to view `vi` during both Pass-1 photometric and Pass-2 geometric
/// consistency `PatchMatch` at coarse and fine scales, avoiding background work and depth bleed
/// across object silhouettes. Returns an empty `Vec` if `views` is empty or `neighbors.len() !=
/// views.len()` or `masks.len() != views.len()`.
#[must_use]
pub fn patchmatch_mvs_pyramid_geometric_batch_masked<
    C: CameraModel<f64> + Sync,
    M: MaskPredicate<f64> + Sync,
>(
    cam: &C,
    views: &[SourceView<'_>],
    neighbors: &[Vec<usize>],
    masks: &[M],
    cfg: PyramidPatchMatchConfig,
    gc_cfg: GeometricConsistencyConfig,
    filter_cfg: DepthFilterConfig,
) -> Vec<PatchMatchResult> {
    if views.is_empty() || neighbors.len() != views.len() || masks.len() != views.len() {
        return Vec::new();
    }
    patchmatch_mvs_pyramid_geometric_batch_with(
        cam,
        views,
        neighbors,
        |i| &masks[i],
        cfg,
        gc_cfg,
        filter_cfg,
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{
        BrownConrady, DivisionModel, FullFrame, KannalaBrandtFisheye, Pinhole, SimpleRadial,
        so3_exp,
    };

    fn assert_scaled_roundtrip<C: CameraModel<f64>>(cam: C, sx: f64, sy: f64, p: Vector3<f64>) {
        let sc = ScaledCamera::new(cam, sx, sy);
        let uv_c = sc.project(p).unwrap();
        let ray_c = sc.unproject(uv_c).unwrap();
        let ray_ref = p.normalize();
        let err = (ray_c - ray_ref).norm();
        assert!(
            err < 1e-6,
            "ray roundtrip error {err:.3e} for sx={sx}, sy={sy}"
        );

        let (fx, fy) = cam.focal_lengths();
        let (sfx, sfy) = sc.focal_lengths();
        assert!((sfx - fx / sx).abs() < 1e-12);
        assert!((sfy - fy / sy).abs() < 1e-12);

        let uv_f = cam.project(p).unwrap();
        let expected_c = Point2::new((uv_f.x + 0.5) / sx - 0.5, (uv_f.y + 0.5) / sy - 0.5);
        assert!((uv_c.x - expected_c.x).abs() < 1e-12);
        assert!((uv_c.y - expected_c.y).abs() < 1e-12);

        // Verify finite-difference Jacobian agreement for ScaledCamera.
        let (jp, _) = sc.project_jacobian(p).unwrap();
        let eps = 1e-6;
        for axis in 0..3 {
            let mut dp = Vector3::zeros();
            dp[axis] = eps;
            let u_p = sc.project(p + dp).unwrap();
            let u_m = sc.project(p - dp).unwrap();
            let fd_x = (u_p.x - u_m.x) / (2.0 * eps);
            let fd_y = (u_p.y - u_m.y) / (2.0 * eps);
            assert!((jp[(0, axis)] - fd_x).abs() < 1e-5);
            assert!((jp[(1, axis)] - fd_y).abs() < 1e-5);
        }
    }

    #[test]
    fn scaled_camera_exact_roundtrip_for_nonlinear_models() {
        let p = Vector3::new(0.45, -0.32, 2.3);
        let pinhole = Pinhole::try_new(520.0, 515.0, 319.5, 239.5).unwrap();
        let radial = SimpleRadial::try_new(500.0, 320.0, 240.0, -0.18).unwrap();
        let brown = BrownConrady::try_new(
            540.0, 535.0, 315.0, 245.0, -0.12, 0.03, 0.001, -0.001, -0.005,
        )
        .unwrap();
        let fisheye =
            KannalaBrandtFisheye::try_new(310.0, 308.0, 320.0, 240.0, -0.04, 0.01, -0.002, 0.0)
                .unwrap();
        let division = DivisionModel::try_new(480.0, 320.0, 240.0, -0.22).unwrap();

        for (sx, sy) in [(2.0, 2.0), (4.0, 4.0), (2.5, 1.8)] {
            assert_scaled_roundtrip(pinhole, sx, sy, p);
            assert_scaled_roundtrip(radial, sx, sy, p);
            assert_scaled_roundtrip(brown, sx, sy, p);
            assert_scaled_roundtrip(fisheye, sx, sy, p);
            assert_scaled_roundtrip(division, sx, sy, p);
        }
    }

    #[test]
    fn plane_projected_upsampling_preserves_exact_slanted_plane() {
        let (fw, fh) = (64_u32, 48_u32);
        let (cw, ch) = (32_u32, 24_u32);
        let fine_cam = Pinhole::try_new(180.0, 175.0, 31.5, 23.5).unwrap();
        let coarse_cam = ScaledCamera::from_dims(fine_cam, fw, fh, cw, ch);

        // 35° slanted 3-D plane facing the camera.
        let tilt = 35.0_f64.to_radians();
        let gt_normal = Vector3::new(tilt.sin(), 0.0, -tilt.cos()).normalize();
        let d_plane = gt_normal.dot(Vector3::new(0.0, 0.0, 2.8));

        let mut coarse = empty_patchmatch_result(cw, ch);
        for y in 0..ch {
            for x in 0..cw {
                let ray = coarse_cam
                    .unproject(Point2::new(f64::from(x), f64::from(y)))
                    .unwrap();
                let ray_z1 = ray * (1.0 / ray.z);
                let z = d_plane / gt_normal.dot(ray_z1);
                let idx = (y * cw + x) as usize;
                coarse.depth[idx] = z as f32;
                coarse.normals[idx] = [gt_normal.x as f32, gt_normal.y as f32, gt_normal.z as f32];
                coarse.scores[idx] = 0.98;
            }
        }

        let up =
            upsample_patchmatch_plane_projected(&coarse, &coarse_cam, &fine_cam, fw, fh, 0.5, 8.0);
        let mut max_err = 0.0_f64;
        for y in 0..fh {
            for x in 0..fw {
                let ray = fine_cam
                    .unproject(Point2::new(f64::from(x), f64::from(y)))
                    .unwrap();
                let ray_z1 = ray * (1.0 / ray.z);
                let gt_z = d_plane / gt_normal.dot(ray_z1);
                let idx = (y * fw + x) as usize;
                let pred_z = f64::from(up.depth[idx]);
                assert!(pred_z.is_finite(), "missing upsampled depth at ({x}, {y})");
                max_err = max_err.max((pred_z - gt_z).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "plane-projected upsampling max depth error too high: {max_err:.3e}"
        );
    }

    fn render_slanted_plane<C: CameraModel<f64>>(
        cam: &C,
        pose: &CameraPose,
        w: u32,
        h: u32,
        gt_normal: Vector3<f64>,
        d_plane: f64,
    ) -> GrayImage {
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
                let p = c_world + dir_w * t;
                let v = 127.5
                    + 50.0 * (p.x * 11.0 + p.y * 7.5).sin()
                    + 40.0 * (p.x * 8.5 - p.y * 13.0).cos()
                    + 26.0 * ((p.x * 19.0).cos() * (p.y * 17.0).sin());
                raw[(y * w + x) as usize] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
        GrayImage::from_raw(w, h, raw).unwrap()
    }

    fn eval_plane_errors<C: CameraModel<f64>>(
        cam: &C,
        src_pose: &CameraPose,
        res: &PatchMatchResult,
        gt_normal: Vector3<f64>,
        d_plane: f64,
    ) -> (f64, f64, f64) {
        let (w, h) = (res.width, res.height);
        let mut rel_errs = Vec::new();
        let mut normal_degs = Vec::new();
        let mut vis = 0_usize;
        for y in 10..(h - 10) {
            for x in 10..(w - 10) {
                let ray = cam
                    .unproject(Point2::new(f64::from(x), f64::from(y)))
                    .unwrap();
                let ray_z1 = ray * (1.0 / ray.z);
                let gt_z = d_plane / gt_normal.dot(ray_z1);
                let Some(uv_src) = cam.project(src_pose.transform_point(ray_z1 * gt_z)) else {
                    continue;
                };
                if uv_src.x < 5.0
                    || uv_src.x > f64::from(w) - 6.0
                    || uv_src.y < 5.0
                    || uv_src.y > f64::from(h) - 6.0
                {
                    continue;
                }
                vis += 1;
                let idx = (y * w + x) as usize;
                let pred_z = f64::from(res.depth[idx]);
                if !pred_z.is_finite() {
                    continue;
                }
                rel_errs.push((pred_z - gt_z).abs() / gt_z);
                let pn = Vector3::new(
                    f64::from(res.normals[idx][0]),
                    f64::from(res.normals[idx][1]),
                    f64::from(res.normals[idx][2]),
                );
                normal_degs.push(pn.dot(gt_normal).clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        assert!(vis > 1000, "too few visible pixels: {vis}");
        let cov = rel_errs.len() as f64 / vis as f64;
        let mean_rel = rel_errs.iter().sum::<f64>() / rel_errs.len() as f64;
        let mean_deg = normal_degs.iter().sum::<f64>() / normal_degs.len() as f64;
        (cov, mean_rel, mean_deg)
    }

    #[test]
    fn pyramid_patchmatch_recovers_slanted_low_frequency_plane() {
        let (w, h) = (96_u32, 72_u32);
        let cam = Pinhole::try_new(135.0, 135.0, 47.5, 35.5).unwrap();
        let ref_pose = CameraPose::identity();
        let src_pose = CameraPose::new(
            so3_exp(Vector3::new(0.015, -0.07, 0.01)),
            Vector3::new(-0.32, 0.02, 0.04),
        );
        let gt_normal = Vector3::new(0.36, -0.22, -0.907).normalize();
        let d_plane = gt_normal.dot(Vector3::new(0.0, 0.0, 2.5));

        let ref_img = render_slanted_plane(&cam, &ref_pose, w, h, gt_normal, d_plane);
        let src_img = render_slanted_plane(&cam, &src_pose, w, h, gt_normal, d_plane);
        let sources = [SourceView {
            image: &src_img,
            pose: src_pose,
        }];
        let cfg = PyramidPatchMatchConfig {
            base: PatchMatchConfig {
                min_depth: 1.5,
                max_depth: 4.0,
                patch_radius: 3,
                iterations: 3,
                min_zncc: 0.75,
                seed: 2027,
                min_patch_std: 2.0,
                ..PatchMatchConfig::default()
            },
            levels: 2,
            coarse_iterations: 4,
            fine_iterations: 3,
            coarse_min_patch_std: 1.5,
            coarse_fallback_zncc: Some(0.65),
        };
        let mut ws = PyramidPatchMatchWorkspace::new();
        let res = patchmatch_mvs_pyramid_with_workspace(
            &cam, &ref_img, &ref_pose, &sources, &FullFrame, cfg, &mut ws,
        );

        let (cov, mean_rel, mean_deg) =
            eval_plane_errors(&cam, &src_pose, &res, gt_normal, d_plane);
        assert!(cov > 0.95, "low pyramid PatchMatch coverage: {cov:.3}");
        assert!(
            mean_rel < 0.01,
            "pyramid depth mean rel error >= 1%: {:.4}%",
            mean_rel * 100.0
        );
        assert!(
            mean_deg < 3.0,
            "pyramid normal mean angle error >= 3°: {mean_deg:.2}°"
        );
    }

    #[test]
    fn multiscale_gc_pyramid_recovers_slanted_surface_cleanly() {
        let (w, h) = (80_u32, 60_u32);
        let cam = Pinhole::try_new(115.0, 115.0, 39.5, 29.5).unwrap();
        let poses = [
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.06, 0.0)),
                Vector3::new(0.22, 0.0, 0.02),
            ),
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.06, 0.0)),
                Vector3::new(-0.22, 0.0, 0.02),
            ),
        ];
        let gt_normal = Vector3::new(0.25, -0.18, -0.951).normalize();
        let d_plane = gt_normal.dot(Vector3::new(0.0, 0.0, 2.4));
        let imgs: Vec<GrayImage> = poses
            .iter()
            .map(|p| render_slanted_plane(&cam, p, w, h, gt_normal, d_plane))
            .collect();
        let views: Vec<SourceView<'_>> = imgs
            .iter()
            .zip(&poses)
            .map(|(image, &pose)| SourceView { image, pose })
            .collect();
        let neighbors = vec![vec![1, 2], vec![0, 2], vec![0, 1]];
        let cfg = PyramidPatchMatchConfig {
            base: PatchMatchConfig {
                min_depth: 1.5,
                max_depth: 3.8,
                min_zncc: 0.55,
                ..PatchMatchConfig::wide_slanted()
            },
            levels: 2,
            coarse_iterations: 4,
            fine_iterations: 3,
            coarse_min_patch_std: 1.2,
            coarse_fallback_zncc: None,
        };
        let out = patchmatch_mvs_pyramid_geometric_batch(
            &cam,
            &views,
            &neighbors,
            &FullFrame,
            cfg,
            GeometricConsistencyConfig::default(),
            DepthFilterConfig {
                min_consistent_views: 2,
                ..DepthFilterConfig::default()
            },
        );
        assert_eq!(out.len(), 3);
        let (cov, mean_rel, _) = eval_plane_errors(&cam, &poses[2], &out[1], gt_normal, d_plane);
        assert!(cov > 0.90, "low multiscale GC coverage: {cov:.3}");
        assert!(
            mean_rel < 0.015,
            "multiscale GC depth rel err too high: {:.3}%",
            mean_rel * 100.0
        );
    }

    struct RectMask {
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
    }

    impl MaskPredicate<f64> for RectMask {
        fn contains(&self, x: f64, y: f64, _w: f64, _h: f64) -> bool {
            x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn multiscale_gc_pyramid_masked_uses_per_view_masks() {
        let (w, h) = (64_u32, 48_u32);
        let cam = Pinhole::try_new(95.0, 95.0, 31.5, 23.5).unwrap();
        let poses = [
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.06, 0.0)),
                Vector3::new(0.18, 0.0, 0.02),
            ),
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.06, 0.0)),
                Vector3::new(-0.18, 0.0, 0.02),
            ),
        ];
        let gt_normal = Vector3::new(0.15, -0.1, -0.98).normalize();
        let d_plane = gt_normal.dot(Vector3::new(0.0, 0.0, 2.4));
        let imgs: Vec<GrayImage> = poses
            .iter()
            .map(|p| render_slanted_plane(&cam, p, w, h, gt_normal, d_plane))
            .collect();
        let views: Vec<SourceView<'_>> = imgs
            .iter()
            .zip(&poses)
            .map(|(image, &pose)| SourceView { image, pose })
            .collect();
        let neighbors = vec![vec![1, 2], vec![0, 2], vec![0, 1]];
        let masks = [
            RectMask {
                x0: 10.0,
                x1: 54.0,
                y0: 8.0,
                y1: 40.0,
            },
            RectMask {
                x0: 18.0,
                x1: 46.0,
                y0: 10.0,
                y1: 38.0,
            },
            RectMask {
                x0: 10.0,
                x1: 54.0,
                y0: 8.0,
                y1: 40.0,
            },
        ];
        let cfg = PyramidPatchMatchConfig {
            base: PatchMatchConfig {
                min_depth: 1.5,
                max_depth: 3.8,
                min_zncc: 0.55,
                ..PatchMatchConfig::wide_slanted()
            },
            levels: 2,
            coarse_iterations: 3,
            fine_iterations: 2,
            coarse_min_patch_std: 1.2,
            coarse_fallback_zncc: None,
        };

        // Mismatched mask count returns empty cleanly.
        assert!(
            patchmatch_mvs_pyramid_geometric_batch_masked(
                &cam,
                &views,
                &neighbors,
                &masks[..2],
                cfg,
                GeometricConsistencyConfig::default(),
                DepthFilterConfig::default(),
            )
            .is_empty()
        );

        let out = patchmatch_mvs_pyramid_geometric_batch_masked(
            &cam,
            &views,
            &neighbors,
            &masks,
            cfg,
            GeometricConsistencyConfig::default(),
            DepthFilterConfig {
                min_consistent_views: 2,
                ..DepthFilterConfig::default()
            },
        );
        assert_eq!(out.len(), 3);
        let mut inside_valid = 0usize;
        for y in 0..h {
            for x in 0..w {
                let d = out[1].depth[(y * w + x) as usize];
                if masks[1].contains(f64::from(x), f64::from(y), f64::from(w), f64::from(h)) {
                    if d.is_finite() {
                        inside_valid += 1;
                    }
                } else {
                    assert!(
                        !d.is_finite(),
                        "masked-out pixel ({x}, {y}) in view 1 produced depth {d}"
                    );
                }
            }
        }
        assert!(
            inside_valid > 300,
            "expected substantial valid depth inside mask, got {inside_valid}"
        );
    }
}
