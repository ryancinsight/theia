//! Slanted-plane `PatchMatch` Stereo for rectified binocular pairs (Bleyer, Rhemann & Rother,
//! BMVC 2011) with adaptive support weights (ASW), multi-range 8-arm propagation, exact
//! cross-view plane propagation, left-right consistency checking, and edge-preserving bilateral
//! weighted median filtering.

use crate::sgm::{SgmConfig, SgmWorkspace, stereo_sgm_with_workspace};
use theia_core::{DeterministicRng, GrayImage};

/// Configuration for rectified slanted-plane `PatchMatch` stereo ([`patchmatch_stereo_rectified`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchMatchStereoConfig {
    /// Minimum allowed disparity in pixels (`>= 0`).
    pub min_disp: f32,
    /// Maximum allowed disparity in pixels (`> min_disp`).
    pub max_disp: f32,
    /// Half-size of the square ASW support window (`8` -> `17×17` receptive field).
    pub patch_radius: usize,
    /// Sampling stride inside the support window (`2` -> strided checkerboard, `81` samples at `r=8`).
    pub patch_stride: usize,
    /// Number of alternating red-black spatial + cross-view + refinement iterations.
    pub iterations: usize,
    /// Bilateral intensity decay scale `gamma` for ASW (`w = exp(-|I(p)-I(q)| / gamma)`).
    pub gamma_intensity: f32,
    /// Blend weight on gradient cost vs intensity cost (`0.85` favors illumination-robust gradients).
    pub alpha_grad: f32,
    /// Truncation threshold for absolute intensity difference.
    pub tau_intensity: f32,
    /// Truncation threshold for absolute horizontal gradient difference.
    pub tau_grad: f32,
    /// Optional left-right consistency check threshold in pixels (`Some(1.0)` rejects occlusions).
    pub lr_check_max_diff: Option<f32>,
    /// Radius of post-check bilateral weighted median filter on valid pixels (`0` disables).
    pub weighted_median_radius: usize,
    /// Deterministic PRNG seed (`tyche-core`).
    pub seed: u64,
}

impl Default for PatchMatchStereoConfig {
    fn default() -> Self {
        Self {
            min_disp: 0.0,
            max_disp: 64.0,
            patch_radius: 8,
            patch_stride: 2,
            iterations: 4,
            gamma_intensity: 12.0,
            alpha_grad: 0.85,
            tau_intensity: 12.0,
            tau_grad: 4.0,
            lr_check_max_diff: Some(1.0),
            weighted_median_radius: 5,
            seed: 42,
        }
    }
}

/// Output of rectified slanted-plane `PatchMatch` stereo.
#[derive(Clone, Debug)]
pub struct PatchMatchStereoResult {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Per-pixel left-view disparity (`f32::NAN` where invalid or occluded).
    pub disparity: Vec<f32>,
    /// Per-pixel horizontal plane tilt `∂d / ∂x` (`f32::NAN` where invalid).
    pub plane_dx: Vec<f32>,
    /// Per-pixel vertical plane tilt `∂d / ∂y` (`f32::NAN` where invalid).
    pub plane_dy: Vec<f32>,
    /// Per-pixel best ASW matching cost (`f32::INFINITY` where invalid).
    pub cost: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
struct PlaneHyp {
    d: f32,
    a: f32,
    b: f32,
    cost: f32,
}

impl Default for PlaneHyp {
    fn default() -> Self {
        Self {
            d: 0.0,
            a: 0.0,
            b: 0.0,
            cost: f32::INFINITY,
        }
    }
}

/// Reusable scratch buffer pool for zero-churn repeated [`patchmatch_stereo_rectified_with_workspace`] calls.
#[derive(Clone)]
pub struct PatchMatchStereoWorkspace {
    gx_l: Vec<f32>,
    gx_r: Vec<f32>,
    planes_l: Vec<PlaneHyp>,
    planes_r: Vec<PlaneHyp>,
    next_l: Vec<PlaneHyp>,
    next_r: Vec<PlaneHyp>,
    weight_lut: [f32; 256],
}

impl Default for PatchMatchStereoWorkspace {
    fn default() -> Self {
        Self {
            gx_l: Vec::new(),
            gx_r: Vec::new(),
            planes_l: Vec::new(),
            planes_r: Vec::new(),
            next_l: Vec::new(),
            next_r: Vec::new(),
            weight_lut: [1.0; 256],
        }
    }
}

impl PatchMatchStereoWorkspace {
    /// Allocate an empty reusable rectified `PatchMatch` stereo workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

struct StereoViewCtx<'a> {
    ref_raw: &'a [u8],
    ref_gx: &'a [f32],
    oth_raw: &'a [u8],
    oth_gx: &'a [f32],
    weight_lut: &'a [f32; 256],
    w: usize,
    h: usize,
    is_left: bool,
    cfg: PatchMatchStereoConfig,
    oob_cost: f32,
}

#[inline]
fn build_weight_lut(gamma: f32, out: &mut [f32; 256]) {
    let g = if gamma.is_finite() && gamma > 0.1 {
        gamma
    } else {
        12.0
    };
    let inv_g = -1.0 / g;
    for (diff, slot) in out.iter_mut().enumerate() {
        *slot = (diff as f32 * inv_g).exp();
    }
}

fn compute_grad_x(raw: &[u8], w: usize, h: usize, out: &mut Vec<f32>) {
    out.clear();
    out.resize(w * h, 0.0);
    if w == 0 || h == 0 {
        return;
    }
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(out, w, |y, row_out| {
        let row = y * w;
        for (x, slot) in row_out.iter_mut().enumerate().take(w) {
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(w - 1);
            *slot = 0.5 * (f32::from(raw[row + xr]) - f32::from(raw[row + xl]));
        }
    });
}

#[inline]
fn sample_bilinear_u8_f32(
    raw: &[u8],
    gx: &[f32],
    w: usize,
    x: f32,
    y: usize,
) -> Option<(f32, f32)> {
    if !x.is_finite() || w < 2 || x < 0.0 || x > (w - 1) as f32 {
        return None;
    }
    let x0 = x.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let fx = x - x0 as f32;
    let row = y * w;
    let i0 = f32::from(raw[row + x0]);
    let i1 = f32::from(raw[row + x1]);
    let g0 = gx[row + x0];
    let g1 = gx[row + x1];
    Some((i0 + (i1 - i0) * fx, g0 + (g1 - g0) * fx))
}

#[inline]
fn eval_asw_cost(ctx: &StereoViewCtx<'_>, cx: usize, cy: usize, d: f32, a: f32, b: f32) -> f32 {
    if !d.is_finite() || d < ctx.cfg.min_disp || d > ctx.cfg.max_disp {
        return f32::INFINITY;
    }
    if !a.is_finite() || !b.is_finite() || a.abs() > 1.2 || b.abs() > 1.2 {
        return f32::INFINITY;
    }
    let rad = ctx.cfg.patch_radius as isize;
    let stride = ctx.cfg.patch_stride.max(1) as isize;
    let wi = ctx.w as isize;
    let hi = ctx.h as isize;
    let center_i = ctx.ref_raw[cy * ctx.w + cx];
    let one_m_alpha = 1.0 - ctx.cfg.alpha_grad;
    let alpha = ctx.cfg.alpha_grad;
    let tau_i = ctx.cfg.tau_intensity;
    let tau_g = ctx.cfg.tau_grad;
    let sign = if ctx.is_left { -1.0_f32 } else { 1.0_f32 };

    let mut sum_w = 0.0_f32;
    let mut sum_c = 0.0_f32;
    let mut in_w = 0.0_f32;

    let mut dy = -rad;
    while dy <= rad {
        let qy = cy as isize + dy;
        if qy >= 0 && qy < hi {
            let qu = qy as usize;
            let row = qu * ctx.w;
            let b_dy = b * dy as f32;
            let mut dx = -rad;
            while dx <= rad {
                let qx = cx as isize + dx;
                if qx >= 0 && qx < wi {
                    let dq = d + a * dx as f32 + b_dy;
                    if dq >= ctx.cfg.min_disp - 2.0 && dq <= ctx.cfg.max_disp + 2.0 {
                        let q_idx = row + qx as usize;
                        let ri = ctx.ref_raw[q_idx];
                        let wt = ctx.weight_lut[usize::from(ri.abs_diff(center_i))];
                        let ox = qx as f32 + sign * dq;
                        if let Some((oi, og)) =
                            sample_bilinear_u8_f32(ctx.oth_raw, ctx.oth_gx, ctx.w, ox, qu)
                        {
                            let ci = (f32::from(ri) - oi).abs().min(tau_i);
                            let cg = (ctx.ref_gx[q_idx] - og).abs().min(tau_g);
                            sum_c += wt * (one_m_alpha * ci + alpha * cg);
                            in_w += wt;
                        } else {
                            sum_c += wt * ctx.oob_cost;
                        }
                        sum_w += wt;
                    }
                }
                dx += stride;
            }
        }
        dy += stride;
    }
    if sum_w <= 1e-4 || in_w <= 1e-4 {
        f32::INFINITY
    } else {
        sum_c / sum_w
    }
}

#[inline]
fn pixel_seed(base: u64, view_tag: u64, phase: u64, x: usize, y: usize) -> u64 {
    let mut z = base
        .wrapping_add(view_tag.wrapping_mul(0xD1B5_4A32_D192_ED03))
        .wrapping_add(phase.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((x as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn estimate_seed_slope(seed: &[f32], w: usize, h: usize, x: usize, y: usize) -> (f32, f32) {
    let row = y * w;
    let dc = seed[row + x];
    let ax =
        if x >= 1 && x + 1 < w && seed[row + x - 1].is_finite() && seed[row + x + 1].is_finite() {
            0.5 * (seed[row + x + 1] - seed[row + x - 1])
        } else if x >= 1 && seed[row + x - 1].is_finite() {
            dc - seed[row + x - 1]
        } else if x + 1 < w && seed[row + x + 1].is_finite() {
            seed[row + x + 1] - dc
        } else {
            0.0
        };
    let by = if y >= 1
        && y + 1 < h
        && seed[(y - 1) * w + x].is_finite()
        && seed[(y + 1) * w + x].is_finite()
    {
        0.5 * (seed[(y + 1) * w + x] - seed[(y - 1) * w + x])
    } else if y >= 1 && seed[(y - 1) * w + x].is_finite() {
        dc - seed[(y - 1) * w + x]
    } else if y + 1 < h && seed[(y + 1) * w + x].is_finite() {
        seed[(y + 1) * w + x] - dc
    } else {
        0.0
    };
    (ax.clamp(-0.8, 0.8), by.clamp(-0.8, 0.8))
}

fn init_planes(
    ctx: &StereoViewCtx<'_>,
    init_disp: Option<&[f32]>,
    view_tag: u64,
    out: &mut [PlaneHyp],
) {
    let span = ctx.cfg.max_disp - ctx.cfg.min_disp;
    let valid_seed = init_disp.filter(|s| s.len() >= ctx.w * ctx.h);
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(out, ctx.w, |y, row| {
        for (x, slot) in row.iter_mut().enumerate().take(ctx.w) {
            let mut rng = DeterministicRng::new(pixel_seed(ctx.cfg.seed, view_tag, 0, x, y));
            let mut best = PlaneHyp::default();
            let mut n_rand = 3usize;
            if let Some(seed) = valid_seed {
                let ds = seed[y * ctx.w + x];
                if ds.is_finite() && ds >= ctx.cfg.min_disp && ds <= ctx.cfg.max_disp {
                    let (a0, b0) = estimate_seed_slope(seed, ctx.w, ctx.h, x, y);
                    let cost = eval_asw_cost(ctx, x, y, ds, a0, b0);
                    if cost < best.cost {
                        best = PlaneHyp {
                            d: ds,
                            a: a0,
                            b: b0,
                            cost,
                        };
                    }
                    n_rand = 2;
                }
            }
            for _ in 0..n_rand {
                let d = ctx.cfg.min_disp + rng.next_f64() as f32 * span;
                let a = (rng.next_f64() as f32 * 2.0 - 1.0) * 0.45;
                let b = (rng.next_f64() as f32 * 2.0 - 1.0) * 0.45;
                let cost = eval_asw_cost(ctx, x, y, d, a, b);
                if cost < best.cost {
                    best = PlaneHyp { d, a, b, cost };
                }
            }
            *slot = best;
        }
    });
}

fn try_spatial_arm_propagation(
    ctx: &StereoViewCtx<'_>,
    prev_self: &[PlaneHyp],
    x: usize,
    y: usize,
    cur: &mut PlaneHyp,
) {
    const CARDINAL_DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    const CARDINAL_STEPS: [isize; 5] = [1, 3, 5, 11, 23];
    const DIAG_DIRS: [(isize, isize); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
    const DIAG_STEPS: [isize; 3] = [2, 6, 12];
    let wi = ctx.w as isize;
    let hi = ctx.h as isize;

    for &(dx, dy) in &CARDINAL_DIRS {
        let mut best_cand: Option<(usize, usize, PlaneHyp)> = None;
        for &step in &CARDINAL_STEPS {
            let nx = x as isize + dx * step;
            let ny = y as isize + dy * step;
            if nx < 0 || ny < 0 || nx >= wi || ny >= hi {
                break;
            }
            let nb = prev_self[ny as usize * ctx.w + nx as usize];
            if !nb.cost.is_finite() {
                continue;
            }
            if step == 1 {
                let d_prop = nb.d + nb.a * (x as f32 - nx as f32) + nb.b * (y as f32 - ny as f32);
                let cost = eval_asw_cost(ctx, x, y, d_prop, nb.a, nb.b);
                if cost < cur.cost {
                    *cur = PlaneHyp {
                        d: d_prop,
                        a: nb.a,
                        b: nb.b,
                        cost,
                    };
                }
            } else if best_cand.is_none_or(|(_, _, b)| nb.cost < b.cost) {
                best_cand = Some((nx as usize, ny as usize, nb));
            }
        }
        if let Some((nx, ny, nb)) = best_cand {
            let d_prop = nb.d + nb.a * (x as f32 - nx as f32) + nb.b * (y as f32 - ny as f32);
            let cost = eval_asw_cost(ctx, x, y, d_prop, nb.a, nb.b);
            if cost < cur.cost {
                *cur = PlaneHyp {
                    d: d_prop,
                    a: nb.a,
                    b: nb.b,
                    cost,
                };
            }
        }
    }

    for &(dx, dy) in &DIAG_DIRS {
        let mut best_cand: Option<(usize, usize, PlaneHyp)> = None;
        for &step in &DIAG_STEPS {
            let nx = x as isize + dx * step;
            let ny = y as isize + dy * step;
            if nx < 0 || ny < 0 || nx >= wi || ny >= hi {
                break;
            }
            let nb = prev_self[ny as usize * ctx.w + nx as usize];
            if nb.cost.is_finite() && best_cand.is_none_or(|(_, _, b)| nb.cost < b.cost) {
                best_cand = Some((nx as usize, ny as usize, nb));
            }
        }
        if let Some((nx, ny, nb)) = best_cand {
            let d_prop = nb.d + nb.a * (x as f32 - nx as f32) + nb.b * (y as f32 - ny as f32);
            let cost = eval_asw_cost(ctx, x, y, d_prop, nb.a, nb.b);
            if cost < cur.cost {
                *cur = PlaneHyp {
                    d: d_prop,
                    a: nb.a,
                    b: nb.b,
                    cost,
                };
            }
        }
    }
}

#[inline]
fn try_cross_view_propagation(
    ctx: &StereoViewCtx<'_>,
    prev_other: &[PlaneHyp],
    x: usize,
    y: usize,
    cur: &mut PlaneHyp,
) {
    if !cur.cost.is_finite() {
        return;
    }
    let sign = if ctx.is_left { -1.0_f32 } else { 1.0_f32 };
    let xo = (x as f32 + sign * cur.d).round() as isize;
    if xo < 0 || xo >= ctx.w as isize {
        return;
    }
    let nb = prev_other[y * ctx.w + xo as usize];
    if !nb.cost.is_finite() {
        return;
    }
    // Exact inverse disparity-plane tilt conversion between Left and Right views:
    //   a_L = a_R / (1 + a_R),  b_L = b_R / (1 + a_R)   (Left receives Right plane)
    //   a_R = a_L / (1 - a_L),  b_R = b_L / (1 - a_L)   (Right receives Left plane)
    let denom = if ctx.is_left { 1.0 + nb.a } else { 1.0 - nb.a };
    if denom.abs() <= 0.2 {
        return;
    }
    let a_cand = nb.a / denom;
    let b_cand = nb.b / denom;
    let x0_self = xo as f32 - sign * nb.d;
    let d_cand = nb.d + a_cand * (x as f32 - x0_self);
    let cost = eval_asw_cost(ctx, x, y, d_cand, a_cand, b_cand);
    if cost < cur.cost {
        *cur = PlaneHyp {
            d: d_cand,
            a: a_cand,
            b: b_cand,
            cost,
        };
    }
}

fn red_black_pass(
    ctx: &StereoViewCtx<'_>,
    prev_self: &[PlaneHyp],
    prev_other: &[PlaneHyp],
    params: (u64, u64, usize),
    out_self: &mut [PlaneHyp],
) {
    let (view_tag, phase, parity) = params;
    let span = ctx.cfg.max_disp - ctx.cfg.min_disp;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        out_self,
        ctx.w,
        |y, row_out| {
            let row_start = y * ctx.w;
            row_out.copy_from_slice(&prev_self[row_start..row_start + ctx.w]);
            let mut x = usize::from(y % 2 != parity);
            while x < ctx.w {
                let mut cur = prev_self[row_start + x];
                try_spatial_arm_propagation(ctx, prev_self, x, y, &mut cur);
                try_cross_view_propagation(ctx, prev_other, x, y, &mut cur);

                let mut rng =
                    DeterministicRng::new(pixel_seed(ctx.cfg.seed, view_tag, phase, x, y));
                let mut dz_max = 0.25 * span;
                let mut dab_max = 0.5_f32;
                for _ in 0..4 {
                    let base_d = if cur.cost.is_finite() {
                        cur.d
                    } else {
                        ctx.cfg.min_disp + 0.5 * span
                    };
                    let d_cand = (base_d + (rng.next_f64() as f32 * 2.0 - 1.0) * dz_max)
                        .clamp(ctx.cfg.min_disp, ctx.cfg.max_disp);
                    let a_cand =
                        (cur.a + (rng.next_f64() as f32 * 2.0 - 1.0) * dab_max).clamp(-1.1, 1.1);
                    let b_cand =
                        (cur.b + (rng.next_f64() as f32 * 2.0 - 1.0) * dab_max).clamp(-1.1, 1.1);
                    let cost = eval_asw_cost(ctx, x, y, d_cand, a_cand, b_cand);
                    if cost < cur.cost {
                        cur = PlaneHyp {
                            d: d_cand,
                            a: a_cand,
                            b: b_cand,
                            cost,
                        };
                    }
                    dz_max *= 0.5;
                    dab_max *= 0.5;
                }
                row_out[x] = cur;
                x += 2;
            }
        },
    );
}

fn sample_disp_r(planes_r: &[PlaneHyp], w: usize, xr: f32, y: usize) -> Option<f32> {
    if !xr.is_finite() || w < 2 || xr < 0.0 || xr > (w - 1) as f32 {
        return None;
    }
    let x0 = xr.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let row = y * w;
    let p0 = planes_r[row + x0];
    let p1 = planes_r[row + x1];
    if p0.cost.is_finite() && p1.cost.is_finite() {
        let fx = xr - x0 as f32;
        Some(p0.d + (p1.d - p0.d) * fx)
    } else if (xr - x0 as f32) <= 0.5 && p0.cost.is_finite() {
        Some(p0.d)
    } else if p1.cost.is_finite() {
        Some(p1.d)
    } else {
        None
    }
}

fn weighted_median_valid(
    res: &mut PatchMatchStereoResult,
    guide: &[u8],
    weight_lut: &[f32; 256],
    radius: usize,
) {
    let w = res.width as usize;
    let h = res.height as usize;
    if radius == 0 || w == 0 || h == 0 {
        return;
    }
    let orig_d = res.disparity.clone();
    let orig_a = &res.plane_dx;
    let orig_b = &res.plane_dy;
    let rad = radius as isize;
    let wi = w as isize;
    let hi = h as isize;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut res.disparity,
        w,
        |y, row_out| {
            let row = y * w;
            let mut items: Vec<(f32, f32)> = Vec::with_capacity((2 * radius + 1).pow(2));
            for (x, slot) in row_out.iter_mut().enumerate().take(w) {
                if !orig_d[row + x].is_finite() {
                    continue;
                }
                let c_i = guide[row + x];
                items.clear();
                let mut sum_w = 0.0_f32;
                for dy in -rad..=rad {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= hi {
                        continue;
                    }
                    let nrow = ny as usize * w;
                    for dx in -rad..=rad {
                        let nx = x as isize + dx;
                        if nx < 0 || nx >= wi {
                            continue;
                        }
                        let idx = nrow + nx as usize;
                        let dq = orig_d[idx];
                        if !dq.is_finite() {
                            continue;
                        }
                        // Project neighbor's slanted plane onto center pixel (x, y) to avoid
                        // fronto-parallel flattening on tilted surfaces.
                        let d_proj = dq - orig_a[idx] * dx as f32 - orig_b[idx] * dy as f32;
                        let wt = weight_lut[usize::from(guide[idx].abs_diff(c_i))];
                        items.push((d_proj, wt));
                        sum_w += wt;
                    }
                }
                if items.len() < 3 || sum_w <= 1e-6 {
                    continue;
                }
                items.sort_by(|a, b| a.0.total_cmp(&b.0));
                let half = 0.5 * sum_w;
                let mut acc = 0.0_f32;
                for &(d, wt) in &items {
                    acc += wt;
                    if acc >= half {
                        *slot = d;
                        break;
                    }
                }
            }
        },
    );
}

fn finalize_lr_check(
    planes_l: &[PlaneHyp],
    planes_r: &[PlaneHyp],
    width: u32,
    height: u32,
    lr_tol: Option<f32>,
) -> PatchMatchStereoResult {
    let w = width as usize;
    let h = height as usize;
    let mut res = empty_stereo_result(width, height);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let pl = planes_l[idx];
            if !pl.cost.is_finite() {
                continue;
            }
            if let Some(tol) = lr_tol
                && tol.is_finite()
                && tol >= 0.0
            {
                let xr = x as f32 - pl.d;
                let Some(dr) = sample_disp_r(planes_r, w, xr, y) else {
                    continue;
                };
                if (pl.d - dr).abs() > tol {
                    continue;
                }
            }
            res.disparity[idx] = pl.d;
            res.plane_dx[idx] = pl.a;
            res.plane_dy[idx] = pl.b;
            res.cost[idx] = pl.cost;
        }
    }
    res
}

fn empty_stereo_result(width: u32, height: u32) -> PatchMatchStereoResult {
    let n = (width as usize).saturating_mul(height as usize);
    PatchMatchStereoResult {
        width,
        height,
        disparity: vec![f32::NAN; n],
        plane_dx: vec![f32::NAN; n],
        plane_dy: vec![f32::NAN; n],
        cost: vec![f32::INFINITY; n],
    }
}

/// Compute rectified slanted-plane `PatchMatch` stereo disparity (allocates a temporary workspace).
#[must_use]
pub fn patchmatch_stereo_rectified(
    left: &GrayImage,
    right: &GrayImage,
    cfg: PatchMatchStereoConfig,
) -> PatchMatchStereoResult {
    let mut ws = PatchMatchStereoWorkspace::new();
    patchmatch_stereo_rectified_with_workspace(left, right, cfg, &mut ws)
}

/// Workspace-reusing rectified slanted-plane `PatchMatch` stereo (Bleyer et al., BMVC 2011).
///
/// Produces continuous sub-pixel disparities and surface tilts `(∂d/∂x, ∂d/∂y)` with zero
/// fronto-parallel staircasing, while leaving true half-occlusions as `NaN` when
/// `cfg.lr_check_max_diff` is `Some(...)`.
#[must_use]
pub fn patchmatch_stereo_rectified_with_workspace(
    left: &GrayImage,
    right: &GrayImage,
    cfg: PatchMatchStereoConfig,
    ws: &mut PatchMatchStereoWorkspace,
) -> PatchMatchStereoResult {
    patchmatch_stereo_seeded_with_workspace(left, right, None, None, cfg, ws)
}

/// Workspace-reusing rectified slanted-plane `PatchMatch` stereo seeded from optional left/right
/// disparity priors (e.g. `SGM` global solutions) so textureless regions keep global smoothness
/// while textured and slanted regions refine to continuous sub-pixel planes.
#[must_use]
pub fn patchmatch_stereo_seeded_with_workspace(
    left: &GrayImage,
    right: &GrayImage,
    init_left: Option<&[f32]>,
    init_right: Option<&[f32]>,
    cfg: PatchMatchStereoConfig,
    ws: &mut PatchMatchStereoWorkspace,
) -> PatchMatchStereoResult {
    let w = left.width() as usize;
    let h = left.height() as usize;
    if w < 4
        || h < 4
        || right.dimensions() != left.dimensions()
        || !cfg.min_disp.is_finite()
        || !cfg.max_disp.is_finite()
        || cfg.max_disp <= cfg.min_disp
        || cfg.iterations == 0
    {
        return empty_stereo_result(left.width(), left.height());
    }
    let alpha = cfg.alpha_grad.clamp(0.0, 1.0);
    let safe_cfg = PatchMatchStereoConfig {
        alpha_grad: alpha,
        patch_radius: cfg.patch_radius.max(1),
        patch_stride: cfg.patch_stride.max(1),
        ..cfg
    };
    let oob_cost = 0.5 * ((1.0 - alpha) * safe_cfg.tau_intensity + alpha * safe_cfg.tau_grad);

    build_weight_lut(safe_cfg.gamma_intensity, &mut ws.weight_lut);
    let l_raw = left.as_raw();
    let r_raw = right.as_raw();
    compute_grad_x(l_raw, w, h, &mut ws.gx_l);
    compute_grad_x(r_raw, w, h, &mut ws.gx_r);

    let n = w * h;
    ws.planes_l.clear();
    ws.planes_l.resize(n, PlaneHyp::default());
    ws.planes_r.clear();
    ws.planes_r.resize(n, PlaneHyp::default());
    ws.next_l.clear();
    ws.next_l.resize(n, PlaneHyp::default());
    ws.next_r.clear();
    ws.next_r.resize(n, PlaneHyp::default());

    let ctx_l = StereoViewCtx {
        ref_raw: l_raw,
        ref_gx: &ws.gx_l,
        oth_raw: r_raw,
        oth_gx: &ws.gx_r,
        weight_lut: &ws.weight_lut,
        w,
        h,
        is_left: true,
        cfg: safe_cfg,
        oob_cost,
    };
    let ctx_r = StereoViewCtx {
        ref_raw: r_raw,
        ref_gx: &ws.gx_r,
        oth_raw: l_raw,
        oth_gx: &ws.gx_l,
        weight_lut: &ws.weight_lut,
        w,
        h,
        is_left: false,
        cfg: safe_cfg,
        oob_cost,
    };

    init_planes(&ctx_l, init_left, 0, &mut ws.planes_l);
    init_planes(&ctx_r, init_right, 1, &mut ws.planes_r);

    for iter in 0..safe_cfg.iterations {
        for parity in 0..2usize {
            let phase = 1 + (iter as u64) * 2 + parity as u64;
            red_black_pass(
                &ctx_l,
                &ws.planes_l,
                &ws.planes_r,
                (0, phase, parity),
                &mut ws.next_l,
            );
            red_black_pass(
                &ctx_r,
                &ws.planes_r,
                &ws.planes_l,
                (1, phase, parity),
                &mut ws.next_r,
            );
            core::mem::swap(&mut ws.planes_l, &mut ws.next_l);
            core::mem::swap(&mut ws.planes_r, &mut ws.next_r);
        }
    }

    let mut res = finalize_lr_check(
        &ws.planes_l,
        &ws.planes_r,
        left.width(),
        left.height(),
        safe_cfg.lr_check_max_diff,
    );
    if safe_cfg.weighted_median_radius > 0 {
        weighted_median_valid(
            &mut res,
            l_raw,
            &ws.weight_lut,
            safe_cfg.weighted_median_radius,
        );
    }
    res
}

/// Hybrid global+continuous stereo: runs `SGM` first for global Census-invariant smoothness,
/// scatters verified disparities into the right view seed, and refines with slanted-plane
/// `PatchMatch` stereo.
#[must_use]
pub fn patchmatch_stereo_sgm_refined(
    left: &GrayImage,
    right: &GrayImage,
    sgm_cfg: SgmConfig,
    pm_cfg: PatchMatchStereoConfig,
) -> PatchMatchStereoResult {
    let mut sgm_ws = SgmWorkspace::default();
    let mut pm_ws = PatchMatchStereoWorkspace::new();
    let d_l = stereo_sgm_with_workspace(left, right, sgm_cfg, &mut sgm_ws);
    let w = left.width() as usize;
    let h = left.height() as usize;
    let mut d_r = vec![f32::NAN; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let dl = d_l[row + x];
            if !dl.is_finite() {
                continue;
            }
            let xr = (x as f32 - dl).round() as isize;
            if xr >= 0 && (xr as usize) < w {
                let slot = &mut d_r[row + xr as usize];
                if !slot.is_finite() || dl > *slot {
                    *slot = dl;
                }
            }
        }
    }
    patchmatch_stereo_seeded_with_workspace(left, right, Some(&d_l), Some(&d_r), pm_cfg, &mut pm_ws)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn textured_intensity(x: f64, y: f64) -> u8 {
        let v = 127.5
            + 48.0 * (x * 0.31 + y * 0.19).sin()
            + 40.0 * (x * 0.23 - y * 0.37).cos()
            + 28.0 * ((x * 0.61).cos() * (y * 0.53).sin())
            + 12.0 * ((x + y) * 0.89).sin();
        v.round().clamp(0.0, 255.0) as u8
    }

    #[test]
    fn patchmatch_stereo_recovers_exact_slanted_plane_subpixel() {
        let (w, h) = (96_u32, 64_u32);
        let d0 = 12.0_f64;
        let slope_x = 0.35_f64;
        let slope_y = -0.10_f64;
        let cx = f64::from(w) * 0.5;
        let cy = f64::from(h) * 0.5;

        let mut left_raw = vec![0_u8; (w * h) as usize];
        let mut right_raw = vec![0_u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let xf = f64::from(x);
                let yf = f64::from(y);
                let d_l = d0 + slope_x * (xf - cx) + slope_y * (yf - cy);
                // Texture lives on the 3-D plane parameterized by right coordinate x_r = x - d.
                left_raw[(y * w + x) as usize] = textured_intensity(xf - d_l, yf);
                right_raw[(y * w + x) as usize] = textured_intensity(xf, yf);
            }
        }
        let left = GrayImage::from_raw(w, h, left_raw).unwrap();
        let right = GrayImage::from_raw(w, h, right_raw).unwrap();
        let cfg = PatchMatchStereoConfig {
            min_disp: 0.0,
            max_disp: 32.0,
            patch_radius: 6,
            patch_stride: 2,
            iterations: 4,
            weighted_median_radius: 3,
            seed: 2027,
            ..PatchMatchStereoConfig::default()
        };
        let res = patchmatch_stereo_rectified(&left, &right, cfg);

        let mut errs = Vec::new();
        let mut slope_errs = Vec::new();
        let mut total = 0_usize;
        for y in 6..(h - 6) {
            for x in 28..(w - 6) {
                total += 1;
                let idx = (y * w + x) as usize;
                let d = f64::from(res.disparity[idx]);
                if !d.is_finite() {
                    continue;
                }
                let gt_d = d0 + slope_x * (f64::from(x) - cx) + slope_y * (f64::from(y) - cy);
                errs.push((d - gt_d).abs());
                slope_errs.push((f64::from(res.plane_dx[idx]) - slope_x).abs());
            }
        }
        let cov = errs.len() as f64 / total as f64;
        let epe = errs.iter().sum::<f64>() / errs.len() as f64;
        let mean_sx_err = slope_errs.iter().sum::<f64>() / slope_errs.len() as f64;
        assert!(cov > 0.94, "slanted coverage too low: {cov:.3}");
        assert!(epe < 0.12, "slanted EPE too high: {epe:.4} px");
        assert!(
            mean_sx_err < 0.05,
            "slanted slope error too high: {mean_sx_err:.4}"
        );
    }

    #[test]
    fn patchmatch_stereo_detects_half_occlusion_and_is_deterministic() {
        let (w, h) = (96_u32, 64_u32);
        let d_bg = 6.0_f64;
        let d_fg = 18.0_f64;
        let mut left_raw = vec![0_u8; (w * h) as usize];
        let mut right_raw = vec![0_u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let xf = f64::from(x);
                let yf = f64::from(y);
                let in_fg = (42..72).contains(&x) && (12..52).contains(&y);
                let in_fg_r = (42 - 18..72 - 18).contains(&x) && (12..52).contains(&y);
                left_raw[(y * w + x) as usize] = if in_fg {
                    textured_intensity(xf - d_fg + 50.0, yf + 30.0)
                } else {
                    textured_intensity(xf - d_bg, yf)
                };
                right_raw[(y * w + x) as usize] = if in_fg_r {
                    textured_intensity(xf + 50.0, yf + 30.0)
                } else {
                    textured_intensity(xf, yf)
                };
            }
        }
        let left = GrayImage::from_raw(w, h, left_raw).unwrap();
        let right = GrayImage::from_raw(w, h, right_raw).unwrap();
        let cfg = PatchMatchStereoConfig {
            min_disp: 0.0,
            max_disp: 26.0,
            patch_radius: 5,
            patch_stride: 1,
            iterations: 4,
            weighted_median_radius: 0,
            seed: 99,
            ..PatchMatchStereoConfig::default()
        };
        let mut ws = PatchMatchStereoWorkspace::new();
        let r1 = patchmatch_stereo_rectified(&left, &right, cfg);
        let r2 = patchmatch_stereo_rectified_with_workspace(&left, &right, cfg, &mut ws);
        assert_eq!(r1.disparity.len(), r2.disparity.len());
        for (a, b) in r1.disparity.iter().zip(&r2.disparity) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Left edge of foreground box (x in 30..42, since x_r = x - 6 lies inside right fg [24..54])
        // is truly half-occluded in the right view -> L-R rejects most of it.
        let mut occ_total = 0_usize;
        let mut occ_rejected = 0_usize;
        for y in 18..46 {
            for x in 31..41 {
                occ_total += 1;
                if !r1.disparity[(y * w + x) as usize].is_finite() {
                    occ_rejected += 1;
                }
            }
        }
        assert!(
            occ_rejected as f64 / occ_total as f64 > 0.65,
            "expected half-occlusion band to be rejected, got {occ_rejected}/{occ_total}"
        );
    }

    #[test]
    fn patchmatch_stereo_seeded_improves_or_preserves_slanted_plane() {
        let (w, h) = (96_u32, 64_u32);
        let d0 = 12.0_f64;
        let slope_x = 0.28_f64;
        let cx = f64::from(w) * 0.5;
        let mut left_raw = vec![0_u8; (w * h) as usize];
        let mut right_raw = vec![0_u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let xf = f64::from(x);
                let yf = f64::from(y);
                let d_l = d0 + slope_x * (xf - cx);
                left_raw[(y * w + x) as usize] = textured_intensity(xf - d_l, yf);
                right_raw[(y * w + x) as usize] = textured_intensity(xf, yf);
            }
        }
        let left = GrayImage::from_raw(w, h, left_raw).unwrap();
        let right = GrayImage::from_raw(w, h, right_raw).unwrap();
        let sgm_cfg = SgmConfig {
            num_disp: 32,
            ..SgmConfig::high_quality()
        };
        let pm_cfg = PatchMatchStereoConfig {
            min_disp: 0.0,
            max_disp: 32.0,
            patch_radius: 6,
            patch_stride: 2,
            iterations: 3,
            weighted_median_radius: 3,
            seed: 123,
            ..PatchMatchStereoConfig::default()
        };
        let res = patchmatch_stereo_sgm_refined(&left, &right, sgm_cfg, pm_cfg);
        let mut errs = Vec::new();
        let mut vis = 0usize;
        for y in 6..(h - 6) {
            for x in 26..(w - 6) {
                vis += 1;
                let d = f64::from(res.disparity[(y * w + x) as usize]);
                if d.is_finite() {
                    let gt = d0 + slope_x * (f64::from(x) - cx);
                    errs.push((d - gt).abs());
                }
            }
        }
        let cov = errs.len() as f64 / vis as f64;
        let epe = errs.iter().sum::<f64>() / errs.len() as f64;
        assert!(cov > 0.96, "seeded PMS coverage too low: {cov:.3}");
        assert!(epe < 0.12, "seeded PMS EPE too high: {epe:.4}");
    }
}
