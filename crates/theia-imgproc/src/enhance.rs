//! Shadow-aware contrast enhancement and deterministic metaheuristic auto-tuning:
//!
//! - **Multi-Scale Retinex** (`MSR` / luminance-preserving `MSRCP`, Jobson et al., IEEE TIP 1997;
//!   Petro et al., IPOL 2014) accelerated by `O(W * H)` 3-pass sliding-box Gaussian approximation
//!   (Wells 1986 / Kovesi).
//! - **Adaptive Gamma Correction with Weighting Distribution** (`AGCWD`, Huang et al., IEEE TIP 2013).
//! - **Foreground-Gated Shadow Enhancement** combining smooth shadow-zone gamma lifting,
//!   masked CLAHE, and local Retinex detail equalization without amplifying dark backgrounds.
//! - **Monomorphized Metaheuristic Contrast Optimizers** backed by Atlas `tyche-core`
//!   (`DeterministicRng`):
//!   - [`GreyWolfOptimizer`] (`GWO`, Mirjalili et al., 2014)
//!   - [`BatOptimizer`] (`BAT`, Yang, 2010)

use crate::color::{lab_to_rgb, rgb_to_gray_rec709, rgb_to_lab};
use crate::filter::{ClaheSpec, ClaheWorkspace, clahe_core};
use crate::resize::resize_area_gray;
use theia_core::{DeterministicRng, GrayImage, RgbImage};

#[inline]
fn to_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Reusable workspace eliminating heap churn across repeated Retinex, CLAHE, and
/// GWO/BAT contrast enhancement evaluations.
#[derive(Clone, Debug, Default)]
pub struct EnhanceWorkspace {
    clahe: ClaheWorkspace,
    base_f32: Vec<f32>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    col_acc: Vec<f64>,
    retinex_acc: Vec<f32>,
    tmp_u8: Vec<u8>,
    clahe_u8: Vec<u8>,
    retinex_u8: Vec<u8>,
    cand_u8: Vec<u8>,
}

impl EnhanceWorkspace {
    /// Construct an empty reusable enhancement workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Compute 3 integer box widths approximating a 1-D Gaussian of standard deviation `sigma`
/// (`sigma^2 ≈ (m * w_l^2 + (3 - m) * w_u^2 - 3) / 12`, Wells 1986 / Kovesi).
#[inline]
fn boxes_for_gauss_3(sigma: f32) -> [usize; 3] {
    if !sigma.is_finite() || sigma <= 0.5 {
        return [1, 1, 1];
    }
    let s = f64::from(sigma.min(16_384.0));
    let w_ideal = (4.0 * s * s + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl.is_multiple_of(2) {
        wl = wl.saturating_sub(1);
    }
    wl = wl.max(1);
    let wu = wl + 2;
    let wlf = wl as f64;
    let m_ideal = (12.0 * s * s - 3.0 * wlf * wlf - 12.0 * wlf - 9.0) / (-4.0 * wlf - 4.0);
    let m = m_ideal.round().clamp(0.0, 3.0) as usize;
    [
        if m > 0 { wl } else { wu },
        if m > 1 { wl } else { wu },
        if m > 2 { wl } else { wu },
    ]
}

fn box_blur_horiz_f32(src: &[f32], dst: &mut [f32], w: usize, radius: usize) {
    if radius == 0 || w <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let r = radius.min(w - 1);
    let inv = 1.0_f64 / (2 * r + 1) as f64;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(dst, w, |y, dst_row| {
        let srow = &src[y * w..(y + 1) * w];
        let first = f64::from(srow[0]);
        let last = f64::from(srow[w - 1]);
        // Window [-r..=r] at x=0 holds r clamped copies of srow[0] plus srow[0..=r].
        // Pre-fill the 2r elements before srow[r] so adding srow[r] gives exact count 2r + 1.
        let mut acc = first * (r as f64);
        for &v in &srow[..r] {
            acc += f64::from(v);
        }
        for x in 0..w {
            let right_idx = x + r;
            let right = if right_idx < w {
                f64::from(srow[right_idx])
            } else {
                last
            };
            acc += right;
            dst_row[x] = (acc * inv) as f32;
            let left = if x >= r {
                f64::from(srow[x - r])
            } else {
                first
            };
            acc -= left;
        }
    });
}

fn box_blur_vert_f32(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    radius: usize,
    col_acc: &mut Vec<f64>,
) {
    if radius == 0 || h <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let r = radius.min(h - 1);
    let inv = 1.0_f64 / (2 * r + 1) as f64;
    col_acc.resize(w, 0.0);
    let accs = &mut col_acc[..w];
    let first_row = &src[..w];
    let last_row = &src[(h - 1) * w..h * w];
    for (acc, &v) in accs.iter_mut().zip(first_row) {
        *acc = f64::from(v) * (r as f64);
    }
    for sy in 0..r {
        for (acc, &v) in accs.iter_mut().zip(&src[sy * w..(sy + 1) * w]) {
            *acc += f64::from(v);
        }
    }
    for y in 0..h {
        let add_row = if y + r < h {
            &src[(y + r) * w..(y + r + 1) * w]
        } else {
            last_row
        };
        let sub_row = if y >= r {
            &src[(y - r) * w..(y - r + 1) * w]
        } else {
            first_row
        };
        let out_row = &mut dst[y * w..(y + 1) * w];
        for ((acc, (&a, &s)), out) in accs
            .iter_mut()
            .zip(add_row.iter().zip(sub_row.iter()))
            .zip(out_row.iter_mut())
        {
            *acc += f64::from(a);
            *out = (*acc * inv) as f32;
            *acc -= f64::from(s);
        }
    }
}

/// Fast `O(W * H)` 3-pass sliding-box Gaussian blur approximation independent of `sigma`.
fn fast_gaussian_f32_into(
    src: &[f32],
    w: usize,
    h: usize,
    sigma: f32,
    buf_a: &mut Vec<f32>,
    buf_b: &mut Vec<f32>,
    col_acc: &mut Vec<f64>,
) {
    let n = w * h;
    buf_a.resize(n, 0.0);
    buf_b.resize(n, 0.0);
    buf_a[..n].copy_from_slice(&src[..n]);
    for bw in boxes_for_gauss_3(sigma) {
        let rad = bw / 2;
        if rad == 0 {
            continue;
        }
        box_blur_horiz_f32(&buf_a[..n], &mut buf_b[..n], w, rad);
        box_blur_vert_f32(&buf_b[..n], &mut buf_a[..n], w, h, rad, col_acc);
    }
}

/// Configuration for Multi-Scale Retinex (`MSR` / `MSRCP`, Jobson et al. 1997; Petro et al. 2014).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetinexConfig {
    /// Three Gaussian surround scales `(sigma_small, sigma_mid, sigma_large)` in pixels.
    pub sigmas: [f32; 3],
    /// Lower percentile fraction in `[0, 0.25]` clipped by Simplest Color Balance.
    pub low_clip: f32,
    /// Upper percentile fraction in `[0, 0.25]` clipped by Simplest Color Balance.
    pub high_clip: f32,
    /// Blend weight in `[0, 1]` between original luminance (`0`) and Retinex-equalized (`1`).
    pub blend: f32,
    /// Dark background floor (`0` disables masking; e.g. `10..15` protects black backdrops).
    pub bg_floor: u8,
}

impl Default for RetinexConfig {
    fn default() -> Self {
        Self {
            sigmas: [15.0, 60.0, 180.0],
            low_clip: 0.01,
            high_clip: 0.01,
            blend: 0.65,
            bg_floor: 0,
        }
    }
}

/// Compute `(lo_val, hi_val)` quantile stretch bounds using a 1024-bin histogram in `O(N)`.
fn retinex_quantile_bounds(
    retinex_acc: &[f32],
    src_raw: &[u8],
    cfg: RetinexConfig,
    r_range: (f32, f32),
    fg_count: usize,
) -> (f32, f32) {
    let (r_min, r_max) = r_range;
    let mut hist = [0u32; 1024];
    let inv_span = 1023.0 / (r_max - r_min);
    for (&acc, &orig) in retinex_acc.iter().zip(src_raw) {
        if orig >= cfg.bg_floor {
            let b = ((acc - r_min) * inv_span).clamp(0.0, 1023.0) as usize;
            hist[b] += 1;
        }
    }
    let low_clip = if cfg.low_clip.is_finite() {
        cfg.low_clip.clamp(0.0, 0.25)
    } else {
        0.0
    };
    let high_clip = if cfg.high_clip.is_finite() {
        cfg.high_clip.clamp(0.0, 0.25)
    } else {
        0.0
    };
    let lo_target = (fg_count as f32 * low_clip) as u32;
    let hi_target = (fg_count as f32 * (1.0 - high_clip)) as u32;
    let mut cum = 0u32;
    let mut lo_bin = 0usize;
    let mut hi_bin = 1023usize;
    let mut found_lo = false;
    for (b, &cnt) in hist.iter().enumerate() {
        cum += cnt;
        if !found_lo && cum >= lo_target {
            lo_bin = b;
            found_lo = true;
        }
        if cum >= hi_target {
            hi_bin = b;
            break;
        }
    }
    let lo_val = r_min + (lo_bin as f32 / 1023.0) * (r_max - r_min);
    let hi_val = r_min + (hi_bin.max(lo_bin + 1) as f32 / 1023.0) * (r_max - r_min);
    (lo_val, hi_val)
}

fn retinex_msr_raw_into(
    src_raw: &[u8],
    w: usize,
    h: usize,
    cfg: RetinexConfig,
    ws: &mut EnhanceWorkspace,
    out_raw: &mut [u8],
) {
    let n = w * h;
    if n == 0 {
        return;
    }
    let blend = if cfg.blend.is_finite() {
        cfg.blend.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if blend <= 1e-6 {
        out_raw[..n].copy_from_slice(&src_raw[..n]);
        return;
    }
    ws.retinex_acc.clear();
    ws.retinex_acc.resize(n, 0.0);
    ws.base_f32.resize(n, 0.0);
    for (dst, &v) in ws.base_f32[..n].iter_mut().zip(&src_raw[..n]) {
        *dst = f32::from(v) + 1.0;
    }
    let ln_lut: [f32; 256] = core::array::from_fn(|i| (i as f32 + 1.0).ln());
    let mut active_scales = 0u32;
    for &sigma in &cfg.sigmas {
        if !sigma.is_finite() || sigma <= 0.5 {
            continue;
        }
        fast_gaussian_f32_into(
            &ws.base_f32[..n],
            w,
            h,
            sigma,
            &mut ws.buf_a,
            &mut ws.buf_b,
            &mut ws.col_acc,
        );
        for ((acc, &orig), &blurred) in ws.retinex_acc[..n]
            .iter_mut()
            .zip(&src_raw[..n])
            .zip(&ws.buf_a[..n])
        {
            *acc += ln_lut[usize::from(orig)] - blurred.max(1.0).ln();
        }
        active_scales += 1;
    }
    if active_scales == 0 {
        out_raw[..n].copy_from_slice(&src_raw[..n]);
        return;
    }
    let inv_s = 1.0 / active_scales as f32;
    let mut r_min = f32::INFINITY;
    let mut r_max = f32::NEG_INFINITY;
    let mut fg_count = 0usize;
    for (acc, &orig) in ws.retinex_acc[..n].iter_mut().zip(&src_raw[..n]) {
        *acc *= inv_s;
        if orig >= cfg.bg_floor {
            r_min = r_min.min(*acc);
            r_max = r_max.max(*acc);
            fg_count += 1;
        }
    }
    if fg_count == 0 || !r_min.is_finite() || !r_max.is_finite() || (r_max - r_min) < 1e-6 {
        out_raw[..n].copy_from_slice(&src_raw[..n]);
        return;
    }
    let (lo_val, hi_val) = retinex_quantile_bounds(
        &ws.retinex_acc[..n],
        &src_raw[..n],
        cfg,
        (r_min, r_max),
        fg_count,
    );
    let norm_scale = 255.0 / (hi_val - lo_val).max(1e-6);
    let ramp = if cfg.bg_floor > 0 { 8.0_f32 } else { 0.0_f32 };
    for i in 0..n {
        let orig = src_raw[i];
        if cfg.bg_floor > 0 && orig < cfg.bg_floor {
            out_raw[i] = orig;
            continue;
        }
        let ret = ((ws.retinex_acc[i] - lo_val) * norm_scale).clamp(0.0, 255.0);
        let eff_blend = if ramp > 0.0 {
            blend * (f32::from(orig - cfg.bg_floor) / ramp).clamp(0.0, 1.0)
        } else {
            blend
        };
        out_raw[i] = to_u8(f32::from(orig) * (1.0 - eff_blend) + ret * eff_blend);
    }
}

/// Multi-Scale Retinex (`MSR`) shadow and illumination equalization on an 8-bit grayscale image.
///
/// Uses `O(W * H)` 3-pass sliding-box Gaussian surrounds and Simplest Color Balance clipping.
#[must_use]
pub fn retinex_msr_gray(src: &GrayImage, cfg: RetinexConfig) -> GrayImage {
    let mut ws = EnhanceWorkspace::new();
    retinex_msr_gray_with_workspace(src, cfg, &mut ws)
}

/// Workspace-reusing variant of [`retinex_msr_gray`].
#[must_use]
pub fn retinex_msr_gray_with_workspace(
    src: &GrayImage,
    cfg: RetinexConfig,
    ws: &mut EnhanceWorkspace,
) -> GrayImage {
    let w = src.width();
    let h = src.height();
    if w == 0 || h == 0 {
        return src.clone();
    }
    let Ok(mut out) = GrayImage::try_new(w, h) else {
        return src.clone();
    };
    retinex_msr_raw_into(
        src.as_raw(),
        w as usize,
        h as usize,
        cfg,
        ws,
        out.as_raw_mut(),
    );
    out
}

/// Chromaticity-preserving Multi-Scale Retinex (`MSRCP`, Petro et al., IPOL 2014) on an RGB image.
///
/// Applies Multi-Scale Retinex strictly to the Rec. 709 luminance channel and rescales RGB
/// proportionally with highlight-safe clamping so surface hue and saturation remain true even
/// on low-chroma / monochromatic objects.
#[must_use]
pub fn retinex_msrcp_rgb(src: &RgbImage, cfg: RetinexConfig) -> RgbImage {
    let w = src.width();
    let h = src.height();
    let n = (w as usize).saturating_mul(h as usize);
    if n == 0 {
        return src.clone();
    }
    let Ok(gray) = rgb_to_gray_rec709(src) else {
        return src.clone();
    };
    let enh = retinex_msr_gray(&gray, cfg);
    remap_rgb_luminance(src, gray.as_raw(), enh.as_raw())
}

fn remap_rgb_luminance(src: &RgbImage, lum_orig: &[u8], lum_new: &[u8]) -> RgbImage {
    let w = src.width();
    let h = src.height();
    let Ok(mut out) = RgbImage::try_new(w, h) else {
        return src.clone();
    };
    let wu = w as usize;
    let sraw = src.as_raw();
    let oraw = out.as_raw_mut();
    // Exact neutral-axis CIE L* lookup table so gray pixels remap bit-accurately across the full
    // [0, 255] dynamic range (including deep shadows and lo == 0) while preserving a*, b* chroma.
    let lstar_lut: [f64; 256] = core::array::from_fn(|v| {
        let g = v as f64 / 255.0;
        rgb_to_lab(g, g, g)[0]
    });
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        oraw,
        wu * 3,
        |y, out_row| {
            let row_px = y * wu;
            for x in 0..wu {
                let idx = row_px + x;
                let off = idx * 3;
                let lo = lum_orig[idx];
                let ln = lum_new[idx];
                if lo == ln {
                    out_row[x * 3] = sraw[off];
                    out_row[x * 3 + 1] = sraw[off + 1];
                    out_row[x * 3 + 2] = sraw[off + 2];
                    continue;
                }
                let r = f64::from(sraw[off]) / 255.0;
                let g = f64::from(sraw[off + 1]) / 255.0;
                let b = f64::from(sraw[off + 2]) / 255.0;
                let lab = rgb_to_lab(r, g, b);
                let delta_l = lstar_lut[usize::from(ln)] - lstar_lut[usize::from(lo)];
                let l_target = (lab[0] + delta_l).clamp(0.0, 100.0);
                let [nr, ng, nb] = lab_to_rgb(l_target, lab[1], lab[2]);
                out_row[x * 3] = to_u8((nr * 255.0) as f32);
                out_row[x * 3 + 1] = to_u8((ng * 255.0) as f32);
                out_row[x * 3 + 2] = to_u8((nb * 255.0) as f32);
            }
        },
    );
    out
}

/// Build the 256-entry Adaptive Gamma Correction with Weighting Distribution (`AGCWD`) LUT
/// (Huang, Cheng & Chiu, IEEE TIP 2013), optionally ignoring dark background pixels `< bg_floor`.
#[must_use]
pub fn agcwd_lut(raw: &[u8], alpha: f32, bg_floor: u8) -> [u8; 256] {
    let mut lut = core::array::from_fn(|i| i as u8);
    let a = if alpha.is_finite() {
        alpha.clamp(0.05, 2.0)
    } else {
        0.5
    };
    let mut hist = [0u32; 256];
    let mut total = 0u32;
    for &v in raw {
        if v >= bg_floor {
            hist[usize::from(v)] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return lut;
    }
    let inv_t = 1.0 / total as f32;
    let mut p_min = f32::INFINITY;
    let mut p_max = 0.0_f32;
    let mut pdf = [0.0_f32; 256];
    for i in usize::from(bg_floor)..256 {
        let p = hist[i] as f32 * inv_t;
        pdf[i] = p;
        if p < p_min {
            p_min = p;
        }
        if p > p_max {
            p_max = p;
        }
    }
    let span = (p_max - p_min).max(1e-12);
    let mut pdf_w = [0.0_f32; 256];
    let mut sum_w = 0.0_f32;
    for i in usize::from(bg_floor)..256 {
        let w = p_max * ((pdf[i] - p_min) / span).clamp(0.0, 1.0).powf(a);
        pdf_w[i] = w;
        sum_w += w;
    }
    if sum_w <= 1e-12 {
        return lut;
    }
    let mut cdf = 0.0_f32;
    let ramp = if bg_floor > 0 { 8.0_f32 } else { 0.0_f32 };
    for i in usize::from(bg_floor)..256 {
        cdf += pdf_w[i] / sum_w;
        let gamma = (1.0 - cdf).clamp(0.25, 1.5);
        let mapped = 255.0 * (i as f32 / 255.0).powf(gamma);
        if ramp > 0.0 {
            let blend = ((i - usize::from(bg_floor)) as f32 / ramp).clamp(0.0, 1.0);
            lut[i] = to_u8(i as f32 * (1.0 - blend) + mapped * blend);
        } else {
            lut[i] = to_u8(mapped);
        }
    }
    lut
}

/// Adaptive Gamma Correction with Weighting Distribution (`AGCWD`, Huang et al. 2013) on a
/// grayscale image, lifting shadowed mid-to-dark tones in a single `O(W * H)` LUT pass.
#[must_use]
pub fn agcwd_gray(src: &GrayImage, alpha: f32, bg_floor: u8) -> GrayImage {
    let w = src.width();
    let h = src.height();
    if w == 0 || h == 0 {
        return src.clone();
    }
    let lut = agcwd_lut(src.as_raw(), alpha, bg_floor);
    let out: Vec<u8> = src.as_raw().iter().map(|&v| lut[usize::from(v)]).collect();
    GrayImage::from_raw(w, h, out).unwrap_or_else(|_| src.clone())
}

/// Chromaticity-preserving `AGCWD` shadow enhancement on an RGB image via CIE `L*` remapping.
#[must_use]
pub fn agcwd_rgb(src: &RgbImage, alpha: f32, bg_floor: u8) -> RgbImage {
    let Ok(gray) = rgb_to_gray_rec709(src) else {
        return src.clone();
    };
    let enh = agcwd_gray(&gray, alpha, bg_floor);
    remap_rgb_luminance(src, gray.as_raw(), enh.as_raw())
}

/// Interpretable parameters for composite shadow-aware contrast enhancement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowEnhanceParams {
    /// CLAHE tile clip limit (typically `1.2..=6.0`).
    pub clip_limit: f32,
    /// Shadow-zone gamma exponent (`< 1.0` lifts dark shadows while preserving highlights).
    pub shadow_gamma: f32,
    /// Blend weight in `[0, 1]` for masked CLAHE local contrast equalization.
    pub clahe_blend: f32,
    /// Blend weight in `[0, 1]` for local Retinex illumination equalization.
    pub retinex_blend: f32,
    /// CLAHE tile grid columns.
    pub grid_x: u32,
    /// CLAHE tile grid rows.
    pub grid_y: u32,
    /// Dark background floor (`0` disables background gating).
    pub bg_floor: u8,
}

impl Default for ShadowEnhanceParams {
    fn default() -> Self {
        Self {
            clip_limit: 2.5,
            shadow_gamma: 0.72,
            clahe_blend: 0.55,
            retinex_blend: 0.25,
            grid_x: 8,
            grid_y: 8,
            bg_floor: 0,
        }
    }
}

impl ShadowEnhanceParams {
    /// Identity enhancement parameters (no-op shadow gamma, zero CLAHE/Retinex blend).
    #[must_use]
    pub const fn identity(grid_x: u32, grid_y: u32, bg_floor: u8) -> Self {
        Self {
            clip_limit: 1.0,
            shadow_gamma: 1.0,
            clahe_blend: 0.0,
            retinex_blend: 0.0,
            grid_x,
            grid_y,
            bg_floor,
        }
    }
}

fn build_shadow_gamma_lut(shadow_gamma: f32, bg_floor: u8) -> [u8; 256] {
    let g = if shadow_gamma.is_finite() {
        shadow_gamma.clamp(0.35, 1.5)
    } else {
        1.0
    };
    let ramp = if bg_floor > 0 { 8.0_f32 } else { 0.0_f32 };
    core::array::from_fn(|i| {
        if i < usize::from(bg_floor) {
            return i as u8;
        }
        let x = i as f32 / 255.0;
        let one_minus_x = 1.0 - x;
        // Shadow-weighted exponent: strongest lift in dark tones (x -> 0), converging to 1.0 at highlights.
        let eff_gamma = 1.0 + (g - 1.0) * one_minus_x * one_minus_x;
        let mapped = 255.0 * x.powf(eff_gamma);
        if ramp > 0.0 {
            let blend = ((i - usize::from(bg_floor)) as f32 / ramp).clamp(0.0, 1.0);
            to_u8(i as f32 * (1.0 - blend) + mapped * blend)
        } else {
            to_u8(mapped)
        }
    })
}

fn apply_shadow_enhance_raw(
    src_raw: &[u8],
    dims: (u32, u32),
    params: ShadowEnhanceParams,
    ws: &mut EnhanceWorkspace,
    out_raw: &mut [u8],
) {
    let (w, h) = dims;
    let n = (w as usize).saturating_mul(h as usize);
    if n == 0 {
        return;
    }
    let gamma_lut = build_shadow_gamma_lut(params.shadow_gamma, params.bg_floor);
    ws.tmp_u8.resize(n, 0);
    for (dst, &v) in ws.tmp_u8[..n].iter_mut().zip(&src_raw[..n]) {
        *dst = gamma_lut[usize::from(v)];
    }

    let c_blend = if params.clahe_blend.is_finite() {
        params.clahe_blend.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let r_blend = if params.retinex_blend.is_finite() {
        params.retinex_blend.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let clip_limit = if params.clip_limit.is_finite() {
        params.clip_limit.clamp(1.0, 12.0)
    } else {
        1.0
    };
    let has_clahe = c_blend > 1e-4;
    let has_retinex = r_blend > 1e-4;

    if has_clahe {
        ws.clahe_u8.resize(n, 0);
        clahe_core(
            &ws.tmp_u8[..n],
            dims,
            ClaheSpec {
                grid_x: params.grid_x.max(1),
                grid_y: params.grid_y.max(1),
                clip_limit,
                bg_floor: params.bg_floor,
            },
            &mut ws.clahe,
            &mut ws.clahe_u8[..n],
        );
    }
    if has_retinex {
        let diag = ((w as f32).hypot(h as f32)).max(16.0);
        let rcfg = RetinexConfig {
            sigmas: [diag * 0.03, diag * 0.10, diag * 0.25],
            low_clip: 0.01,
            high_clip: 0.01,
            blend: 1.0,
            bg_floor: params.bg_floor,
        };
        let mut r_out = core::mem::take(&mut ws.retinex_u8);
        r_out.resize(n, 0);
        let tmp_copy = core::mem::take(&mut ws.tmp_u8);
        retinex_msr_raw_into(
            &tmp_copy[..n],
            w as usize,
            h as usize,
            rcfg,
            ws,
            &mut r_out[..n],
        );
        ws.tmp_u8 = tmp_copy;
        ws.retinex_u8 = r_out;
    }

    let w_sum = c_blend + r_blend;
    let (wc, wr) = if w_sum > 1.0 {
        (c_blend / w_sum, r_blend / w_sum)
    } else {
        (c_blend, r_blend)
    };
    for (i, slot) in out_raw.iter_mut().enumerate().take(n) {
        let u = f32::from(src_raw[i]) * (1.0 / 255.0);
        let one_minus_u = 1.0 - u;
        // Shadow-weighted CLAHE and highlight-tapered Retinex weights: shadowed regions receive
        // full local contrast and illumination recovery while well-lit surfaces and bright skies
        // preserve natural photometry and cross-view feature stability.
        let wc_px = if has_clahe {
            wc * (0.15 + 0.85 * one_minus_u * one_minus_u)
        } else {
            0.0
        };
        let wr_px = if has_retinex {
            wr * (1.0 - 0.65 * u * u)
        } else {
            0.0
        };
        let wb_px = (1.0 - wc_px - wr_px).max(0.0);
        let mut v = f32::from(ws.tmp_u8[i]) * wb_px;
        if has_clahe {
            v += f32::from(ws.clahe_u8[i]) * wc_px;
        }
        if has_retinex {
            v += f32::from(ws.retinex_u8[i]) * wr_px;
        }
        *slot = to_u8(v);
    }
}

/// Apply composite shadow-aware contrast enhancement (shadow gamma + masked CLAHE + Retinex)
/// to an 8-bit grayscale image.
#[must_use]
pub fn apply_shadow_enhance_gray(
    src: &GrayImage,
    params: ShadowEnhanceParams,
    ws: &mut EnhanceWorkspace,
) -> GrayImage {
    let w = src.width();
    let h = src.height();
    if w == 0 || h == 0 {
        return src.clone();
    }
    let Ok(mut out) = GrayImage::try_new(w, h) else {
        return src.clone();
    };
    apply_shadow_enhance_raw(src.as_raw(), (w, h), params, ws, out.as_raw_mut());
    out
}

/// Apply chromaticity-preserving composite shadow enhancement to an 8-bit RGB image.
#[must_use]
pub fn apply_shadow_enhance_rgb(
    src: &RgbImage,
    params: ShadowEnhanceParams,
    ws: &mut EnhanceWorkspace,
) -> RgbImage {
    let Ok(gray) = rgb_to_gray_rec709(src) else {
        return src.clone();
    };
    let enh = apply_shadow_enhance_gray(&gray, params, ws);
    remap_rgb_luminance(src, gray.as_raw(), enh.as_raw())
}

/// Configuration for the shadow-aware perceptual contrast fitness metric ([`contrast_fitness`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContrastFitnessConfig {
    /// Foreground dark floor (pixels `< bg_floor` in the original image are ignored).
    pub bg_floor: u8,
    /// Upper luminance threshold defining the shadow region `[bg_floor, shadow_ceil)`.
    pub shadow_ceil: u8,
    /// Weight on foreground Shannon histogram entropy.
    pub entropy_weight: f64,
    /// Weight on Munteanu–Rosa Sobel edge content.
    pub edge_weight: f64,
    /// Weight on shadow-zone entropy & local gradient recovery (scaled by shadow presence).
    pub shadow_weight: f64,
    /// Penalty weight against newly clipped highlights/shadows and over-contrast.
    pub clip_penalty: f64,
    /// Penalty weight against distorting well-lit pixels (`orig >= shadow_ceil`), preventing
    /// over-enhancement on bright well-exposed scenes.
    pub lit_drift_penalty: f64,
}

impl Default for ContrastFitnessConfig {
    fn default() -> Self {
        Self {
            bg_floor: 0,
            shadow_ceil: 96,
            entropy_weight: 1.0,
            edge_weight: 1.5,
            shadow_weight: 1.4,
            clip_penalty: 3.0,
            lit_drift_penalty: 1.2,
        }
    }
}

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn hist_entropy(hist: &[u32; 256], tot: usize) -> f64 {
    if tot == 0 {
        return 0.0;
    }
    let inv = 1.0 / tot as f64;
    let mut h_val = 0.0_f64;
    for &c in hist {
        if c > 0 {
            let p = f64::from(c) * inv;
            h_val -= p * p.log2();
        }
    }
    h_val
}

#[inline]
fn sobel_mag_at(buf: &[u8], w: usize, x: usize, y: usize) -> f64 {
    let rm = (y - 1) * w;
    let rc = y * w;
    let rp = (y + 1) * w;
    let tl = f64::from(buf[rm + x - 1]);
    let tc = f64::from(buf[rm + x]);
    let tr = f64::from(buf[rm + x + 1]);
    let ml = f64::from(buf[rc + x - 1]);
    let mr = f64::from(buf[rc + x + 1]);
    let bl = f64::from(buf[rp + x - 1]);
    let bc = f64::from(buf[rp + x]);
    let br = f64::from(buf[rp + x + 1]);
    let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
    let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    gx.hypot(gy)
}

#[inline]
fn laplacian_abs_at(buf: &[u8], w: usize, x: usize, y: usize) -> f64 {
    let c = f64::from(buf[y * w + x]);
    let l = f64::from(buf[y * w + x - 1]);
    let r = f64::from(buf[y * w + x + 1]);
    let t = f64::from(buf[(y - 1) * w + x]);
    let b = f64::from(buf[(y + 1) * w + x]);
    // Half-Laplacian matches Sobel's 4a scale on a 1-px checkerboard of amplitude ±a.
    0.5 * (4.0 * c - l - r - t - b).abs()
}

#[inline]
fn mean_or_zero(sum: f64, cnt: usize) -> f64 {
    if cnt > 0 { sum / cnt as f64 } else { 0.0 }
}

/// Evaluate shadow-aware perceptual contrast fitness (higher is better) of candidate image
/// `enhanced` relative to `original`.
///
/// Combines foreground Shannon entropy, Munteanu–Rosa Sobel edge richness
/// `ln(ln(E_sum + 1) + 1) * (n_edges / N_fg)`, shadow-zone entropy & gradient recovery, a
/// clipping + flat-region Sobel/half-Laplacian noise-amplification penalty (excess gradient or
/// Sobel-scaled `0.5 * |4c - l - r - t - b|` where original Sobel magnitude `< 24` and
/// half-Laplacian `< 24`, catching both smooth-area blotches and 1-px alternating grain), and a bright-zone fidelity penalty so
/// metaheuristic optimizers (`GWO`, `BAT`) recover shadow detail without blowing out highlights
/// or amplifying noise.
#[must_use]
pub fn contrast_fitness(
    original: &[u8],
    enhanced: &[u8],
    w: usize,
    h: usize,
    cfg: ContrastFitnessConfig,
) -> f64 {
    let n = w.saturating_mul(h);
    if w < 3 || h < 3 || original.len() < n || enhanced.len() < n {
        return 0.0;
    }
    let mut fg_hist = [0u32; 256];
    let mut sh_hist = [0u32; 256];
    let mut fg_count = 0usize;
    let mut sh_count = 0usize;
    let mut lit_count = 0usize;
    let mut lit_drift_sum = 0.0_f64;
    let mut new_clip = 0usize;
    for i in 0..n {
        let orig = original[i];
        if orig < cfg.bg_floor {
            continue;
        }
        let enh = enhanced[i];
        fg_hist[usize::from(enh)] += 1;
        fg_count += 1;
        if orig < cfg.shadow_ceil {
            sh_hist[usize::from(enh)] += 1;
            sh_count += 1;
        } else {
            lit_drift_sum += f64::from(enh.abs_diff(orig));
            lit_count += 1;
        }
        if (enh == 255 && orig < 252)
            || (enh <= cfg.bg_floor && orig > cfg.bg_floor.saturating_add(4))
        {
            new_clip += 1;
        }
    }
    if fg_count == 0 {
        return 0.0;
    }
    let h_fg = hist_entropy(&fg_hist, fg_count);
    let h_sh = hist_entropy(&sh_hist, sh_count);

    let mut edge_sum = 0.0_f64;
    let mut edge_cnt = 0usize;
    let mut sh_grad_sum = 0.0_f64;
    let mut sh_grad_cnt = 0usize;
    let mut flat_noise_sum = 0.0_f64;
    let mut flat_cnt = 0usize;
    for y in 1..(h - 1) {
        let rc = y * w;
        for x in 1..(w - 1) {
            let orig = original[rc + x];
            if orig < cfg.bg_floor {
                continue;
            }
            let omag = sobel_mag_at(original, w, x, y);
            let mag = sobel_mag_at(enhanced, w, x, y);
            let olap = laplacian_abs_at(original, w, x, y);
            let elap = laplacian_abs_at(enhanced, w, x, y);
            edge_sum += mag;
            if mag > 40.0 {
                edge_cnt += 1;
            }
            if orig < cfg.shadow_ceil {
                sh_grad_sum += mag;
                sh_grad_cnt += 1;
            }
            if omag < 24.0 && olap < 24.0 {
                flat_noise_sum += (mag - omag).max(elap - olap).max(0.0);
                flat_cnt += 1;
            }
        }
    }
    let mr_edge = (edge_sum.ln_1p()).ln_1p() * (edge_cnt as f64 / fg_count as f64);
    let sh_grad = mean_or_zero(sh_grad_sum, sh_grad_cnt).ln_1p();
    let flat_noise = mean_or_zero(flat_noise_sum, flat_cnt) / 255.0;
    let clip_frac = new_clip as f64 / fg_count as f64;
    let shadow_presence = ((sh_count as f64 / fg_count as f64) / 0.20).clamp(0.0, 1.0);
    let lit_drift = mean_or_zero(lit_drift_sum, lit_count) / 255.0;
    let lit_fidelity_mult = 1.0 + 7.0 * (1.0 - shadow_presence);
    finite_or_zero(cfg.entropy_weight) * h_fg
        + finite_or_zero(cfg.edge_weight) * mr_edge
        + finite_or_zero(cfg.shadow_weight) * shadow_presence * (0.5 * h_sh + 0.5 * sh_grad)
        - finite_or_zero(cfg.clip_penalty) * (clip_frac + flat_noise) * 10.0
        - finite_or_zero(cfg.lit_drift_penalty) * lit_fidelity_mult * lit_drift * 10.0
}

/// Result returned by a monomorphized [`ContrastOptimizer`] search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptimizationResult<const D: usize> {
    /// Best continuous parameter vector found within the search box.
    pub best_params: [f64; D],
    /// Objective fitness achieved at `best_params`.
    pub best_fitness: f64,
    /// Total number of objective function evaluations performed.
    pub evaluations: usize,
}

/// Compile-time monomorphized metaheuristic optimizer policy (`GWO`, `BAT`, ...).
pub trait ContrastOptimizer: Copy + Default {
    /// Maximize `objective` over the `D`-dimensional box `bounds` using deterministic `tyche-core`
    /// sampling seeded by `seed`.
    fn optimize<const D: usize, F>(
        &self,
        bounds: [(f64, f64); D],
        seed: u64,
        objective: F,
    ) -> OptimizationResult<D>
    where
        F: FnMut(&[f64; D]) -> f64;
}

/// Grey Wolf Optimizer (`GWO`, Mirjalili, Mirjalili & Lewis, Adv. Eng. Softw. 2014).
///
/// Models pack leadership hierarchy `(alpha, beta, delta)` with linearly annealed exploration
/// parameter `a(t) = 2 * (1 - t / T)` backed by Atlas `tyche-core::DeterministicRng`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GreyWolfOptimizer {
    /// Number of search agents (wolves) in the pack.
    pub pack_size: usize,
    /// Number of encirclement & hunting iterations.
    pub iterations: usize,
}

impl Default for GreyWolfOptimizer {
    fn default() -> Self {
        Self {
            pack_size: 8,
            iterations: 10,
        }
    }
}

impl ContrastOptimizer for GreyWolfOptimizer {
    fn optimize<const D: usize, F>(
        &self,
        bounds: [(f64, f64); D],
        seed: u64,
        mut objective: F,
    ) -> OptimizationResult<D>
    where
        F: FnMut(&[f64; D]) -> f64,
    {
        let pop = self.pack_size.max(3);
        let max_iter = self.iterations.max(1);
        let mut rng = DeterministicRng::new(seed);
        let mut positions = vec![[0.0_f64; D]; pop];
        for pos in &mut positions {
            for d in 0..D {
                let (lo, hi) = bounds[d];
                pos[d] = lo + rng.next_f64() * (hi - lo);
            }
        }
        let mut alpha = positions[0];
        let mut beta = positions[0];
        let mut delta = positions[0];
        let (mut f_alpha, mut f_beta, mut f_delta) =
            (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut evals = 0usize;

        for iter in 0..max_iter {
            for pos in &positions {
                let fit = objective(pos);
                evals += 1;
                if !fit.is_finite() {
                    continue;
                }
                if fit > f_alpha {
                    f_delta = f_beta;
                    delta = beta;
                    f_beta = f_alpha;
                    beta = alpha;
                    f_alpha = fit;
                    alpha = *pos;
                } else if fit > f_beta {
                    f_delta = f_beta;
                    delta = beta;
                    f_beta = fit;
                    beta = *pos;
                } else if fit > f_delta {
                    f_delta = fit;
                    delta = *pos;
                }
            }
            if iter + 1 == max_iter {
                break;
            }
            let a = 2.0 * (1.0 - (iter as f64) / (max_iter as f64));
            for pos in &mut positions {
                for d in 0..D {
                    let (lo, hi) = bounds[d];
                    let x = pos[d];
                    let a1 = 2.0 * a * rng.next_f64() - a;
                    let c1 = 2.0 * rng.next_f64();
                    let x1 = alpha[d] - a1 * (c1 * alpha[d] - x).abs();
                    let a2 = 2.0 * a * rng.next_f64() - a;
                    let c2 = 2.0 * rng.next_f64();
                    let x2 = beta[d] - a2 * (c2 * beta[d] - x).abs();
                    let a3 = 2.0 * a * rng.next_f64() - a;
                    let c3 = 2.0 * rng.next_f64();
                    let x3 = delta[d] - a3 * (c3 * delta[d] - x).abs();
                    pos[d] = ((x1 + x2 + x3) / 3.0).clamp(lo, hi);
                }
            }
        }
        OptimizationResult {
            best_params: alpha,
            best_fitness: f_alpha,
            evaluations: evals,
        }
    }
}

/// Bat Algorithm (`BAT`, Yang, NICSO 2010) for continuous contrast parameter optimization.
///
/// Uses frequency-tuned echolocation velocity updates, pulse-rate-gated local random walk around
/// the global best, and loudness-gated greedy acceptance backed by Atlas `tyche-core`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatOptimizer {
    /// Number of bats in the population.
    pub population: usize,
    /// Number of echolocation search iterations.
    pub iterations: usize,
    /// Minimum echolocation frequency `f_min`.
    pub freq_min: f64,
    /// Maximum echolocation frequency `f_max`.
    pub freq_max: f64,
    /// Loudness attenuation factor `alpha in (0, 1)`.
    pub loudness_decay: f64,
    /// Pulse emission growth rate `gamma > 0`.
    pub pulse_gamma: f64,
}

impl Default for BatOptimizer {
    fn default() -> Self {
        Self {
            population: 8,
            iterations: 10,
            freq_min: 0.0,
            freq_max: 2.0,
            loudness_decay: 0.9,
            pulse_gamma: 0.9,
        }
    }
}

impl ContrastOptimizer for BatOptimizer {
    fn optimize<const D: usize, F>(
        &self,
        bounds: [(f64, f64); D],
        seed: u64,
        mut objective: F,
    ) -> OptimizationResult<D>
    where
        F: FnMut(&[f64; D]) -> f64,
    {
        let pop = self.population.max(2);
        let max_iter = self.iterations.max(1);
        let mut rng = DeterministicRng::new(seed);
        let mut pos = vec![[0.0_f64; D]; pop];
        let mut vel = vec![[0.0_f64; D]; pop];
        let mut fitness = vec![f64::NEG_INFINITY; pop];
        let mut loudness = vec![1.0_f64; pop];
        let r0 = 0.5_f64;
        let mut pulse_rate = vec![0.1_f64; pop];
        let mut best_x = [0.0_f64; D];
        let mut best_f = f64::NEG_INFINITY;
        let mut evals = 0usize;

        for i in 0..pop {
            for d in 0..D {
                let (lo, hi) = bounds[d];
                pos[i][d] = lo + rng.next_f64() * (hi - lo);
            }
            if i == 0 {
                best_x = pos[0];
            }
            let f = objective(&pos[i]);
            evals += 1;
            fitness[i] = f;
            if f.is_finite() && f > best_f {
                best_f = f;
                best_x = pos[i];
            }
        }

        let mut cand = [0.0_f64; D];
        for iter in 1..=max_iter {
            let mean_a = loudness.iter().sum::<f64>() / pop as f64;
            for i in 0..pop {
                let freq = self.freq_min + (self.freq_max - self.freq_min) * rng.next_f64();
                for d in 0..D {
                    let (lo, hi) = bounds[d];
                    let max_v = 0.5 * (hi - lo).abs();
                    // Damped attraction toward global best x* prevents boundary blow-up.
                    vel[i][d] =
                        (0.7 * vel[i][d] + (best_x[d] - pos[i][d]) * freq).clamp(-max_v, max_v);
                    cand[d] = (pos[i][d] + vel[i][d]).clamp(lo, hi);
                }
                if rng.next_f64() > pulse_rate[i] {
                    for d in 0..D {
                        let (lo, hi) = bounds[d];
                        let step = (rng.next_f64() * 2.0 - 1.0) * 0.1 * (hi - lo) * mean_a;
                        cand[d] = (best_x[d] + step).clamp(lo, hi);
                    }
                }
                let f_new = objective(&cand);
                evals += 1;
                if f_new.is_finite() && f_new >= fitness[i] && rng.next_f64() < loudness[i] {
                    pos[i] = cand;
                    fitness[i] = f_new;
                    loudness[i] *= self.loudness_decay.clamp(0.1, 0.999);
                    pulse_rate[i] = r0 * (1.0 - (-self.pulse_gamma.max(0.01) * iter as f64).exp());
                }
                if f_new.is_finite() && f_new > best_f {
                    best_f = f_new;
                    best_x = cand;
                }
            }
        }
        OptimizationResult {
            best_params: best_x,
            best_fitness: best_f,
            evaluations: evals,
        }
    }
}

/// Summary emitted by [`auto_enhance_contrast_with`] and [`auto_enhance_rgb_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoEnhanceReport {
    /// Optimal shadow-enhancement parameters discovered by the optimizer.
    pub params: ShadowEnhanceParams,
    /// Baseline fitness of the unenhanced image on the optimization proxy.
    pub baseline_fitness: f64,
    /// Best fitness achieved on the optimization proxy.
    pub best_fitness: f64,
    /// Number of candidate parameter evaluations executed.
    pub evaluations: usize,
}

fn decode_shadow_params(vec: &[f64; 4], grid: (u32, u32), bg_floor: u8) -> ShadowEnhanceParams {
    ShadowEnhanceParams {
        clip_limit: vec[0] as f32,
        shadow_gamma: vec[1] as f32,
        clahe_blend: vec[2] as f32,
        retinex_blend: vec[3] as f32,
        grid_x: grid.0,
        grid_y: grid.1,
        bg_floor,
    }
}

fn optimize_shadow_params<O: ContrastOptimizer>(
    src: &GrayImage,
    optimizer: O,
    fit_cfg: ContrastFitnessConfig,
    grid: (u32, u32),
    seed: u64,
    ws: &mut EnhanceWorkspace,
) -> AutoEnhanceReport {
    let w = src.width();
    let h = src.height();
    let identity = ShadowEnhanceParams::identity(grid.0, grid.1, fit_cfg.bg_floor);
    if w < 3 || h < 3 || !src.as_raw().iter().any(|&v| v >= fit_cfg.bg_floor) {
        return AutoEnhanceReport {
            params: identity,
            baseline_fitness: 0.0,
            best_fitness: 0.0,
            evaluations: 0,
        };
    }
    let max_side = w.max(h);
    let proxy = if max_side > 160 {
        let scale = 160.0 / f64::from(max_side);
        let pw = ((f64::from(w) * scale).round() as u32).max(16);
        let ph = ((f64::from(h) * scale).round() as u32).max(16);
        resize_area_gray(src, pw, ph)
    } else {
        src.clone()
    };
    let pw = proxy.width() as usize;
    let ph = proxy.height() as usize;
    let proxy_raw = proxy.as_raw();
    let baseline = contrast_fitness(proxy_raw, proxy_raw, pw, ph, fit_cfg);

    let bounds = [
        (1.0_f64, 3.0_f64), // clip_limit (capped at 3.0 to limit raw-Sobel noise amplification)
        (0.50_f64, 1.00_f64), // shadow_gamma (<= 1.0 so optimizer never darkens shadows to game lit_drift)
        (0.0_f64, 1.00_f64), // clahe_blend (full range allows matching standalone CLAHE on shadowed scenes)
        (0.0_f64, 0.45_f64), // retinex_blend
    ];
    let mut cand_raw = core::mem::take(&mut ws.cand_u8);
    cand_raw.resize(pw * ph, 0);
    let opt = optimizer.optimize(bounds, seed, |x| {
        let p = decode_shadow_params(x, grid, fit_cfg.bg_floor);
        apply_shadow_enhance_raw(
            proxy_raw,
            (proxy.width(), proxy.height()),
            p,
            ws,
            &mut cand_raw[..pw * ph],
        );
        contrast_fitness(proxy_raw, &cand_raw[..pw * ph], pw, ph, fit_cfg)
    });
    ws.cand_u8 = cand_raw;
    if !opt.best_fitness.is_finite() || !baseline.is_finite() || opt.best_fitness <= baseline {
        return AutoEnhanceReport {
            params: identity,
            baseline_fitness: baseline,
            best_fitness: baseline,
            evaluations: opt.evaluations,
        };
    }
    let params = decode_shadow_params(&opt.best_params, grid, fit_cfg.bg_floor);
    AutoEnhanceReport {
        params,
        baseline_fitness: baseline,
        best_fitness: opt.best_fitness,
        evaluations: opt.evaluations,
    }
}

/// Automatically tune and apply shadow-aware contrast enhancement (`CLAHE` + shadow gamma +
/// local Retinex) on a grayscale image using monomorphized optimizer `O`
/// ([`GreyWolfOptimizer`] or [`BatOptimizer`]).
#[must_use]
pub fn auto_enhance_contrast_with<O: ContrastOptimizer>(
    src: &GrayImage,
    optimizer: O,
    fit_cfg: ContrastFitnessConfig,
    seed: u64,
) -> (GrayImage, AutoEnhanceReport) {
    let mut ws = EnhanceWorkspace::new();
    auto_enhance_contrast_with_workspace(src, optimizer, fit_cfg, seed, &mut ws)
}

/// Workspace-reusing variant of [`auto_enhance_contrast_with`] eliminating cross-view heap
/// allocations across multi-view image bursts.
#[must_use]
pub fn auto_enhance_contrast_with_workspace<O: ContrastOptimizer>(
    src: &GrayImage,
    optimizer: O,
    fit_cfg: ContrastFitnessConfig,
    seed: u64,
    ws: &mut EnhanceWorkspace,
) -> (GrayImage, AutoEnhanceReport) {
    let report = optimize_shadow_params(src, optimizer, fit_cfg, (8, 8), seed, ws);
    if !report.best_fitness.is_finite()
        || !report.baseline_fitness.is_finite()
        || report.best_fitness <= report.baseline_fitness
    {
        return (src.clone(), report);
    }
    let out = apply_shadow_enhance_gray(src, report.params, ws);
    (out, report)
}

/// Automatically tune and apply chromaticity-preserving shadow-aware contrast enhancement on an
/// RGB image using monomorphized optimizer `O` ([`GreyWolfOptimizer`] or [`BatOptimizer`]).
#[must_use]
pub fn auto_enhance_rgb_with<O: ContrastOptimizer>(
    src: &RgbImage,
    optimizer: O,
    fit_cfg: ContrastFitnessConfig,
    seed: u64,
) -> (RgbImage, AutoEnhanceReport) {
    let mut ws = EnhanceWorkspace::new();
    auto_enhance_rgb_with_workspace(src, optimizer, fit_cfg, seed, &mut ws)
}

/// Workspace-reusing variant of [`auto_enhance_rgb_with`] eliminating cross-view heap
/// allocations across multi-view RGB image bursts.
#[must_use]
pub fn auto_enhance_rgb_with_workspace<O: ContrastOptimizer>(
    src: &RgbImage,
    optimizer: O,
    fit_cfg: ContrastFitnessConfig,
    seed: u64,
    ws: &mut EnhanceWorkspace,
) -> (RgbImage, AutoEnhanceReport) {
    let Ok(gray) = rgb_to_gray_rec709(src) else {
        return (
            src.clone(),
            AutoEnhanceReport {
                params: ShadowEnhanceParams::default(),
                baseline_fitness: 0.0,
                best_fitness: 0.0,
                evaluations: 0,
            },
        );
    };
    let report = optimize_shadow_params(&gray, optimizer, fit_cfg, (8, 8), seed, ws);
    if !report.best_fitness.is_finite()
        || !report.baseline_fitness.is_finite()
        || report.best_fitness <= report.baseline_fitness
    {
        return (src.clone(), report);
    }
    let enh_gray = apply_shadow_enhance_gray(&gray, report.params, ws);
    let out = remap_rgb_luminance(src, gray.as_raw(), enh_gray.as_raw());
    (out, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_shadowed_image(w: u32, h: u32) -> GrayImage {
        let mut raw = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                // Left half in deep shadow (15..45), right half brightly lit (140..230).
                let tex = ((x.wrapping_mul(7) ^ y.wrapping_mul(5)) % 24) as u8;
                raw[idx] = if x < w / 2 { 18 + tex } else { 150 + tex * 3 };
            }
        }
        GrayImage::from_raw(w, h, raw).expect("valid shadowed image")
    }

    #[test]
    fn gwo_and_bat_maximize_quadratic_and_recover_shadow_detail() {
        let bounds = [(-5.0, 5.0), (-5.0, 5.0)];
        let target = [1.75_f64, -2.25_f64];
        let gwo = GreyWolfOptimizer {
            pack_size: 16,
            iterations: 40,
        };
        let r_gwo = gwo.optimize(bounds, 42, |x| {
            -((x[0] - target[0]).powi(2) + (x[1] - target[1]).powi(2))
        });
        assert!(
            r_gwo.best_fitness > -1e-2,
            "GWO failed to converge: {r_gwo:?}"
        );

        let bat = BatOptimizer {
            population: 16,
            iterations: 40,
            ..BatOptimizer::default()
        };
        let r_bat = bat.optimize(bounds, 42, |x| {
            -((x[0] - target[0]).powi(2) + (x[1] - target[1]).powi(2))
        });
        assert!(
            r_bat.best_fitness > -1e-2,
            "BAT failed to converge tightly: {r_bat:?}"
        );

        let shadowed = make_shadowed_image(64, 64);
        let (enh_gwo, rep_gwo) = auto_enhance_contrast_with(
            &shadowed,
            GreyWolfOptimizer::default(),
            ContrastFitnessConfig::default(),
            7,
        );
        let (enh_bat, rep_bat) = auto_enhance_contrast_with(
            &shadowed,
            BatOptimizer::default(),
            ContrastFitnessConfig::default(),
            7,
        );
        assert!(rep_gwo.best_fitness > rep_gwo.baseline_fitness);
        assert!(rep_bat.best_fitness > rep_bat.baseline_fitness);
        // Verify dark shadowed left half was genuinely lifted with higher local contrast.
        let mean_left = |img: &GrayImage| -> f64 {
            let mut s = 0.0;
            for y in 0..64 {
                for x in 0..32 {
                    s += f64::from(img.pixel(x, y).expect("in-bounds pixel")[0]);
                }
            }
            s / (64.0 * 32.0)
        };
        assert!(mean_left(&enh_gwo) > mean_left(&shadowed) + 15.0);
        assert!(mean_left(&enh_bat) > mean_left(&shadowed) + 15.0);
    }

    #[test]
    fn retinex_agcwd_and_masked_bg_floor_preserve_black_backdrop() {
        let (w, h) = (64u32, 64u32);
        let mut raw = vec![0u8; (w * h) as usize];
        for y in 16..48 {
            for x in 16..48 {
                let tex = ((x * 5 + y * 3) % 20) as u8;
                raw[(y * w + x) as usize] = 22 + tex;
            }
        }
        let img = GrayImage::from_raw(w, h, raw).expect("valid masked test image");
        let ret = retinex_msr_gray(
            &img,
            RetinexConfig {
                bg_floor: 12,
                ..RetinexConfig::default()
            },
        );
        assert_eq!(ret.pixel(0, 0).expect("corner")[0], 0);
        assert!(ret.pixel(32, 32).expect("center")[0] > img.pixel(32, 32).expect("orig center")[0]);

        let ag = agcwd_gray(&img, 0.5, 12);
        assert_eq!(ag.pixel(0, 0).expect("corner")[0], 0);
        assert!(ag.pixel(32, 32).expect("center")[0] > img.pixel(32, 32).expect("orig center")[0]);
    }

    #[test]
    fn fast_gaussian_preserves_dc_and_symmetry_and_rgb_remap_is_neutral_exact() {
        // DC preservation and exact symmetry for 3-pass sliding-box Gaussian blur.
        let (w, h) = (33usize, 29usize);
        let constant = vec![101.0_f32; w * h];
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        let mut col_acc = Vec::new();
        for sigma in [1.0_f32, 1.5, 4.0, 15.0, 60.0, 1e12] {
            fast_gaussian_f32_into(&constant, w, h, sigma, &mut buf_a, &mut buf_b, &mut col_acc);
            for (idx, &v) in buf_a[..w * h].iter().enumerate() {
                assert!(
                    (v - 101.0).abs() < 1e-4,
                    "DC drift at sigma={sigma} idx={idx}: got {v}"
                );
            }
        }
        // Symmetric central impulse must produce symmetric blur.
        let mut impulse = vec![0.0_f32; w * h];
        impulse[(h / 2) * w + (w / 2)] = 1000.0;
        fast_gaussian_f32_into(&impulse, w, h, 3.0, &mut buf_a, &mut buf_b, &mut col_acc);
        for y in 0..h {
            for x in 0..w {
                let a = buf_a[y * w + x];
                let b = buf_a[(h - 1 - y) * w + (w - 1 - x)];
                assert!(
                    (a - b).abs() < 1e-4,
                    "asymmetric blur at ({x},{y}): {a} vs {b}"
                );
            }
        }

        // Neutral gray pixels (including 0, deep shadow 10 -> 60, midtone 128 -> 192) must remap
        // accurately via CIE L* without multiplicative gain truncation.
        let cases: &[(u8, u8)] = &[(0, 30), (10, 60), (40, 120), (128, 192), (220, 200)];
        let mut src_rgb = Vec::with_capacity(cases.len() * 3);
        let mut lum_o = Vec::with_capacity(cases.len());
        let mut lum_n = Vec::with_capacity(cases.len());
        for &(lo, ln) in cases {
            src_rgb.extend_from_slice(&[lo, lo, lo]);
            lum_o.push(lo);
            lum_n.push(ln);
        }
        let img = RgbImage::from_raw(cases.len() as u32, 1, src_rgb).expect("rgb");
        let remapped = remap_rgb_luminance(&img, &lum_o, &lum_n);
        for (i, &(_, ln)) in cases.iter().enumerate() {
            let p = remapped.pixel(i as u32, 0).expect("pixel");
            for c in p {
                assert!(
                    c.abs_diff(ln) <= 1,
                    "neutral remap mismatch at case {i}: got {p:?}, expected {ln}"
                );
            }
        }
    }

    #[test]
    fn degenerate_and_non_divisible_images_never_panic_or_waste_work() {
        let mut ws = EnhanceWorkspace::new();
        for (w, h, fill) in [
            (1u32, 1u32, 42u8),
            (2, 2, 0),
            (2, 2, 255),
            (17, 13, 0),
            (17, 13, 255),
        ] {
            let img = GrayImage::from_pixel(w, h, &[fill]).expect("valid");
            let (out_g, rep_g) = auto_enhance_contrast_with_workspace(
                &img,
                GreyWolfOptimizer::default(),
                ContrastFitnessConfig::default(),
                11,
                &mut ws,
            );
            assert_eq!(out_g.dimensions(), (w, h));
            if w < 3 || h < 3 {
                assert_eq!(rep_g.evaluations, 0);
            }
            let (out_b, _) = auto_enhance_contrast_with_workspace(
                &img,
                BatOptimizer::default(),
                ContrastFitnessConfig {
                    bg_floor: 255,
                    ..ContrastFitnessConfig::default()
                },
                11,
                &mut ws,
            );
            assert_eq!(out_b.dimensions(), (w, h));
        }
        // Non-divisible 513x311 shadowed image with workspace reuse matches stateless call.
        let big = make_shadowed_image(71, 53);
        let (a, ra) = auto_enhance_contrast_with(
            &big,
            GreyWolfOptimizer::default(),
            ContrastFitnessConfig::default(),
            19,
        );
        let (b, rb) = auto_enhance_contrast_with_workspace(
            &big,
            GreyWolfOptimizer::default(),
            ContrastFitnessConfig::default(),
            19,
            &mut ws,
        );
        assert_eq!(a.as_raw(), b.as_raw());
        assert_eq!(ra, rb);
    }

    #[test]
    fn bright_well_exposed_scene_avoids_over_enhancement() {
        // Construct a well-exposed textured scene spanning [104, 232] (0% dark pixels < 96).
        let (w, h) = (64u32, 64u32);
        let mut raw = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let grad = (x * 112 / w) as i16;
                let tex = ((x.wrapping_mul(11) ^ y.wrapping_mul(7)) % 25) as i16 - 12;
                raw[(y * w + x) as usize] = (116 + grad + tex).clamp(104, 232) as u8;
            }
        }
        let bright = GrayImage::from_raw(w, h, raw).expect("valid bright image");
        let dark_frac = bright.as_raw().iter().filter(|&&v| v < 96).count() as f64
            / bright.as_raw().len() as f64;
        assert!(dark_frac < 0.05);

        let mean_abs_diff = |a: &GrayImage, b: &GrayImage| -> f64 {
            let sum: u64 = a
                .as_raw()
                .iter()
                .zip(b.as_raw())
                .map(|(&x, &y)| u64::from(x.abs_diff(y)))
                .sum();
            sum as f64 / a.as_raw().len() as f64
        };

        let (gwo_bright, _) = auto_enhance_contrast_with(
            &bright,
            GreyWolfOptimizer::default(),
            ContrastFitnessConfig::default(),
            7,
        );
        let (bat_bright, _) = auto_enhance_contrast_with(
            &bright,
            BatOptimizer::default(),
            ContrastFitnessConfig::default(),
            7,
        );
        let mad_gwo = mean_abs_diff(&bright, &gwo_bright);
        let mad_bat = mean_abs_diff(&bright, &bat_bright);
        assert!(
            mad_gwo < 6.0,
            "GWO over-enhanced bright well-exposed scene: mean |diff| = {mad_gwo:.2}"
        );
        assert!(
            mad_bat < 6.0,
            "BAT over-enhanced bright well-exposed scene: mean |diff| = {mad_bat:.2}"
        );

        // Contrast with a genuinely shadowed scene: both optimizers must still lift dark pixels by > 15 gray levels.
        let shadowed = make_shadowed_image(64, 64);
        let mean_left = |img: &GrayImage| -> f64 {
            let mut s = 0.0;
            for y in 0..64 {
                for x in 0..32 {
                    s += f64::from(img.pixel(x, y).expect("in-bounds pixel")[0]);
                }
            }
            s / (64.0 * 32.0)
        };
        let (gwo_sh, _) = auto_enhance_contrast_with(
            &shadowed,
            GreyWolfOptimizer::default(),
            ContrastFitnessConfig::default(),
            7,
        );
        let (bat_sh, _) = auto_enhance_contrast_with(
            &shadowed,
            BatOptimizer::default(),
            ContrastFitnessConfig::default(),
            7,
        );
        assert!(
            mean_left(&gwo_sh) > mean_left(&shadowed) + 15.0,
            "GWO under-lifted shadowed image: {:.2} -> {:.2}",
            mean_left(&shadowed),
            mean_left(&gwo_sh)
        );
        assert!(
            mean_left(&bat_sh) > mean_left(&shadowed) + 15.0,
            "BAT under-lifted shadowed image: {:.2} -> {:.2}",
            mean_left(&shadowed),
            mean_left(&bat_sh)
        );
    }

    #[test]
    fn non_finite_configs_and_identity_fallback_are_consistent() {
        let img = make_shadowed_image(32, 32);
        let raw = img.as_raw();
        let mut ws = EnhanceWorkspace::new();

        // 1. Non-finite weights and degenerate thresholds in contrast_fitness never produce NaN/inf.
        for cfg in [
            ContrastFitnessConfig {
                lit_drift_penalty: f64::NAN,
                ..ContrastFitnessConfig::default()
            },
            ContrastFitnessConfig {
                lit_drift_penalty: f64::INFINITY,
                clip_penalty: f64::INFINITY,
                ..ContrastFitnessConfig::default()
            },
            ContrastFitnessConfig {
                shadow_ceil: 0,
                bg_floor: 0,
                ..ContrastFitnessConfig::default()
            },
            ContrastFitnessConfig {
                shadow_ceil: 255,
                bg_floor: 0,
                lit_drift_penalty: 0.0,
                ..ContrastFitnessConfig::default()
            },
        ] {
            let f = contrast_fitness(raw, raw, 32, 32, cfg);
            assert!(
                f.is_finite(),
                "contrast_fitness returned non-finite {f} for {cfg:?}"
            );
        }

        // 2. When identity beats all candidates (high lit_drift_penalty on a bright scene),
        // report.params MUST be exact identity so multi-view callers applying report.params
        // reproduce the exact identity output returned for view 0.
        let bright = GrayImage::from_pixel(32, 32, &[180]).expect("valid");
        let strict_cfg = ContrastFitnessConfig {
            lit_drift_penalty: 100.0,
            ..ContrastFitnessConfig::default()
        };
        let (out_b, rep_b) = auto_enhance_contrast_with_workspace(
            &bright,
            GreyWolfOptimizer::default(),
            strict_cfg,
            7,
            &mut ws,
        );
        assert_eq!(out_b.as_raw(), bright.as_raw());
        assert_eq!(rep_b.params, ShadowEnhanceParams::identity(8, 8, 0));
        assert!((rep_b.best_fitness - rep_b.baseline_fitness).abs() < 1e-12);
        let reapplied = apply_shadow_enhance_gray(&bright, rep_b.params, &mut ws);
        assert_eq!(reapplied.as_raw(), out_b.as_raw());

        // 3. Degenerate <3x3 image early return also reports identity params (not default()).
        let tiny = GrayImage::from_pixel(2, 2, &[120]).expect("tiny");
        let (_, rep_tiny) = auto_enhance_contrast_with_workspace(
            &tiny,
            BatOptimizer::default(),
            ContrastFitnessConfig::default(),
            7,
            &mut ws,
        );
        assert_eq!(rep_tiny.params, ShadowEnhanceParams::identity(8, 8, 0));
        assert_eq!(rep_tiny.evaluations, 0);

        // 4. Non-finite ShadowEnhanceParams and RetinexConfig never black out the image.
        let nan_params = ShadowEnhanceParams {
            clip_limit: f32::NAN,
            shadow_gamma: f32::NAN,
            clahe_blend: f32::NAN,
            retinex_blend: f32::NAN,
            grid_x: 8,
            grid_y: 8,
            bg_floor: 0,
        };
        let safe_enh = apply_shadow_enhance_gray(&img, nan_params, &mut ws);
        assert_eq!(safe_enh.as_raw(), img.as_raw());

        let nan_ret = retinex_msr_gray(
            &img,
            RetinexConfig {
                low_clip: f32::NAN,
                high_clip: f32::NAN,
                blend: f32::NAN,
                ..RetinexConfig::default()
            },
        );
        assert_eq!(nan_ret.as_raw(), img.as_raw());

        // 5. Shadow-gamma LUT is strictly non-decreasing across the full clamp range.
        for g in [0.35_f32, 0.50, 0.72, 1.0, 1.02, 1.50] {
            let lut = build_shadow_gamma_lut(g, 0);
            for w in lut.windows(2) {
                assert!(
                    w[1] >= w[0],
                    "non-monotonic shadow gamma LUT at g={g}: {w:?}"
                );
            }
        }
    }

    #[test]
    fn optimizer_never_darkens_shadows_or_caps_clahe_below_unit() {
        let img = make_shadowed_image(64, 64);
        let mut ws = EnhanceWorkspace::new();
        for (_, rep) in [
            auto_enhance_contrast_with_workspace(
                &img,
                GreyWolfOptimizer::default(),
                ContrastFitnessConfig::default(),
                7,
                &mut ws,
            ),
            auto_enhance_contrast_with_workspace(
                &img,
                BatOptimizer::default(),
                ContrastFitnessConfig::default(),
                7,
                &mut ws,
            ),
        ] {
            assert!(
                rep.params.shadow_gamma <= 1.0 && rep.params.shadow_gamma >= 0.5,
                "shadow_gamma out of [0.5, 1.0]: {}",
                rep.params.shadow_gamma
            );
            assert!(
                rep.params.clip_limit <= 3.0 && rep.params.clip_limit >= 1.0,
                "clip_limit out of [1.0, 3.0]: {}",
                rep.params.clip_limit
            );
            assert!(
                (0.0..=1.0).contains(&rep.params.clahe_blend),
                "clahe_blend out of [0.0, 1.0]: {}",
                rep.params.clahe_blend
            );
        }

        // Flat-region noise amplification (2x2 blocks, outside Sobel's 1-px checkerboard nullspace)
        // must be penalized by clip_penalty and reduce fitness below clean on strong noise.
        let flat_orig = vec![64u8; 32 * 32];
        let mut flat_noisy = flat_orig.clone();
        for y in 0..32usize {
            for x in 0..32usize {
                if ((x / 2) + (y / 2)) % 2 == 0 {
                    flat_noisy[y * 32 + x] = 88;
                } else {
                    flat_noisy[y * 32 + x] = 40;
                }
            }
        }
        let fit_clean = contrast_fitness(
            &flat_orig,
            &flat_orig,
            32,
            32,
            ContrastFitnessConfig::default(),
        );
        let fit_noisy = contrast_fitness(
            &flat_orig,
            &flat_noisy,
            32,
            32,
            ContrastFitnessConfig::default(),
        );
        let fit_noisy_unpenalized = contrast_fitness(
            &flat_orig,
            &flat_noisy,
            32,
            32,
            ContrastFitnessConfig {
                clip_penalty: 0.0,
                ..ContrastFitnessConfig::default()
            },
        );
        assert!(
            fit_noisy < fit_noisy_unpenalized - 2.0,
            "expected clip_penalty to strongly penalize flat-region noise: pen={fit_noisy:.4} vs unpen={fit_noisy_unpenalized:.4}"
        );
        assert!(
            fit_noisy < fit_clean,
            "expected strong flat-region noise to reduce fitness below clean: noisy={fit_noisy:.4} vs clean={fit_clean:.4}"
        );
    }

    #[test]
    fn contrast_fitness_penalizes_1px_checkerboard_grain() {
        let flat_orig = vec![128u8; 32 * 32];
        let mut checker = flat_orig.clone();
        for y in 0..32usize {
            for x in 0..32usize {
                checker[y * 32 + x] = if (x + y) % 2 == 0 { 140 } else { 116 };
            }
        }
        let fit_clean = contrast_fitness(
            &flat_orig,
            &flat_orig,
            32,
            32,
            ContrastFitnessConfig::default(),
        );
        let fit_checker = contrast_fitness(
            &flat_orig,
            &checker,
            32,
            32,
            ContrastFitnessConfig::default(),
        );
        let fit_checker_unpenalized = contrast_fitness(
            &flat_orig,
            &checker,
            32,
            32,
            ContrastFitnessConfig {
                clip_penalty: 0.0,
                ..ContrastFitnessConfig::default()
            },
        );
        assert!(
            fit_checker < fit_checker_unpenalized - 2.0,
            "expected clip_penalty to penalize 1-px checkerboard grain: pen={fit_checker:.4} vs unpen={fit_checker_unpenalized:.4}"
        );
        assert!(
            fit_checker < fit_clean,
            "expected 1-px checkerboard grain below clean fitness: checker={fit_checker:.4} vs clean={fit_clean:.4}"
        );
    }
}
