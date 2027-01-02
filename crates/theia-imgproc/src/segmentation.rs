//! Adaptive, zero-hardcoded-DN foreground/background mask estimation.
//!
//! Combines four complementary stages designed for both studio dark/lit backdrops
//! (e.g., `dinoRing`) and human head/portrait capture rigs (where rig lights, frames,
//! and shadows lie behind the subject while dark eyes/nostrils/hair sit inside):
//!
//! 1. **Robust border background model**: samples the outer frame border, trims top
//!    outliers (handling subjects touching the bottom edge), and estimates per-channel
//!    median and MAD scale alongside Scharr gradient magnitude.
//! 2. **Adaptive geodesic / edge-stopping border flood (hysteresis)**: computes per-pixel
//!    normalized distance `d_bg` to the border model, derives adaptive `tau_strict` and
//!    `tau_expand` thresholds via max-margin Otsu + MAD floor, and runs an 8-connected
//!    border-seeded BFS that absorbs smooth glow/shadow skirts without entering enclosed
//!    interior dark features.
//! 3. **GrabCut-lite boundary band MRF refinement**: constructs a trimap around the
//!    initial mask boundary, fits robust diagonal appearance models on definite regions,
//!    and runs checkerboard ICM Ising MRF energy minimization on the uncertain band.
//! 4. **Post-processing**: 4-connected border flood hole fill (guaranteeing 100% interior
//!    fill), optional morphological opening, connected-component pruning, and optional
//!    safety margin erosion.

use std::collections::VecDeque;

use theia_core::{BitmapMask, GrayImage, Reflect101, RgbImage};

use crate::color::rgb_to_lab;
use crate::contours::connected_components;
use crate::filter::scharr_3x3;

/// Configuration for multi-stage foreground/background mask estimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BackgroundMaskConfig {
    /// Fraction of `min(width, height)` sampled around the outer frame border (at least `4 px`).
    pub border_fraction: f32,
    /// Fraction of highest-distance border samples trimmed before fitting the background model.
    pub border_trim_fraction: f32,
    /// Half-width (pixels) of the uncertain boundary band for GrabCut-lite MRF refinement.
    pub band_radius: usize,
    /// Number of checkerboard ICM iterations over the uncertain boundary band.
    pub mrf_iterations: usize,
    /// Pairwise smoothness weight (`beta`) for the contrast-sensitive Ising MRF energy.
    pub smoothness_beta: f32,
    /// Structuring-element radius (pixels) for morphological opening (`0` disables opening).
    pub morph_open_radius: usize,
    /// Minimum foreground connected-component area as a fraction of total image pixels when
    /// [`Self::keep_largest_only`] is `false`.
    pub min_component_fraction: f32,
    /// Retain only the single largest foreground connected component after hole filling.
    pub keep_largest_only: bool,
    /// Final safety erosion radius in pixels (`0` disables margin erosion).
    pub erode_margin_px: usize,
}

impl Default for BackgroundMaskConfig {
    fn default() -> Self {
        Self {
            border_fraction: 0.06,
            border_trim_fraction: 0.15,
            band_radius: 5,
            mrf_iterations: 3,
            smoothness_beta: 2.0,
            morph_open_radius: 1,
            min_component_fraction: 0.01,
            keep_largest_only: true,
            erode_margin_px: 1,
        }
    }
}

/// Output of adaptive foreground/background mask estimation.
#[derive(Clone, Debug, PartialEq)]
pub struct ForegroundMaskResult {
    /// Binary foreground mask (`255` = foreground, `0` = background).
    pub mask: BitmapMask,
    /// Total number of foreground pixels (`mask > 0`).
    pub foreground_pixels: usize,
    /// Robust trimmed border background median in the active feature space.
    /// For [`GraySpace`], only lane `0` is active (lanes `1..3` are `0.0`).
    pub bg_mean: [f32; 3],
    /// Adaptive hysteresis expansion threshold (`tau_expand`) in normalized distance units.
    pub bg_threshold: f32,
}

/// Feature-space abstraction for monomorphized foreground/background segmentation.
pub trait ForegroundSpace: Copy {
    /// Source image type.
    type Image;
    /// Number of active feature lanes (`1` for grayscale, `3` for CIE `L*a*b*`).
    const CHANNELS: usize;
    /// Per-channel minimum MAD scale floor preventing division by zero on flat backgrounds.
    const MIN_SIGMA: [f32; 3];
    /// Minimum edge-stopping gradient magnitude in feature units per pixel.
    const MIN_EDGE_GRAD: f32;
    /// Minimum squared pairwise difference floor for MRF contrast sensitivity.
    const MIN_DIFF_SQ: f32;

    /// Return image dimensions `(width, height)`.
    fn dimensions(img: &Self::Image) -> (u32, u32);

    /// Extract row-major feature samples (`[f32; 3]`, unused lanes `0.0`) and per-pixel
    /// Scharr gradient magnitude in feature units per pixel.
    fn extract_features_and_grad(img: &Self::Image) -> (Vec<[f32; 3]>, Vec<f32>);
}

/// Zero-sized marker for single-channel 8-bit grayscale segmentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraySpace;

/// Zero-sized marker for perceptual CIE `L*a*b*` color segmentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LabColorSpace;

const SCHARR_NORM: f32 = 32.0;

impl ForegroundSpace for GraySpace {
    type Image = GrayImage;
    const CHANNELS: usize = 1;
    const MIN_SIGMA: [f32; 3] = [4.0, 1.0, 1.0];
    const MIN_EDGE_GRAD: f32 = 3.0;
    const MIN_DIFF_SQ: f32 = 16.0;

    fn dimensions(img: &Self::Image) -> (u32, u32) {
        img.dimensions()
    }

    fn extract_features_and_grad(img: &Self::Image) -> (Vec<[f32; 3]>, Vec<f32>) {
        let feats: Vec<[f32; 3]> = img
            .as_raw()
            .iter()
            .map(|&v| [f32::from(v), 0.0, 0.0])
            .collect();
        let (gx, gy) = scharr_3x3::<Reflect101>(img);
        let grad: Vec<f32> = gx
            .as_raw()
            .iter()
            .zip(gy.as_raw().iter())
            .map(|(&dx, &dy)| (dx * dx + dy * dy).sqrt() / SCHARR_NORM)
            .collect();
        (feats, grad)
    }
}

impl ForegroundSpace for LabColorSpace {
    type Image = RgbImage;
    const CHANNELS: usize = 3;
    const MIN_SIGMA: [f32; 3] = [4.0, 2.5, 2.5];
    const MIN_EDGE_GRAD: f32 = 3.0;
    const MIN_DIFF_SQ: f32 = 9.0;

    fn dimensions(img: &Self::Image) -> (u32, u32) {
        img.dimensions()
    }

    fn extract_features_and_grad(img: &Self::Image) -> (Vec<[f32; 3]>, Vec<f32>) {
        let (w, h) = img.dimensions();
        let n = w as usize * h as usize;
        let mut feats = Vec::with_capacity(n);
        let mut l_u8 = Vec::with_capacity(n);
        let mut a_u8 = Vec::with_capacity(n);
        let mut b_u8 = Vec::with_capacity(n);
        for c in img.as_raw().chunks_exact(3) {
            let [l, a, b] = rgb_to_lab(
                f64::from(c[0]) / 255.0,
                f64::from(c[1]) / 255.0,
                f64::from(c[2]) / 255.0,
            );
            let lf = l as f32;
            let af = a as f32;
            let bf = b as f32;
            feats.push([lf, af, bf]);
            l_u8.push((lf * 2.55).round().clamp(0.0, 255.0) as u8);
            a_u8.push((af + 128.0).round().clamp(0.0, 255.0) as u8);
            b_u8.push((bf + 128.0).round().clamp(0.0, 255.0) as u8);
        }
        let grad = match (
            GrayImage::from_raw(w, h, l_u8),
            GrayImage::from_raw(w, h, a_u8),
            GrayImage::from_raw(w, h, b_u8),
        ) {
            (Ok(li), Ok(ai), Ok(bi)) => {
                let (glx, gly) = scharr_3x3::<Reflect101>(&li);
                let (gax, gay) = scharr_3x3::<Reflect101>(&ai);
                let (gbx, gby) = scharr_3x3::<Reflect101>(&bi);
                let inv_l = 1.0 / (SCHARR_NORM * 2.55);
                let inv_ab = 1.0 / SCHARR_NORM;
                (0..n)
                    .map(|i| {
                        let gl2 = (glx.as_raw()[i] * glx.as_raw()[i]
                            + gly.as_raw()[i] * gly.as_raw()[i])
                            * inv_l
                            * inv_l;
                        let ga2 = (gax.as_raw()[i] * gax.as_raw()[i]
                            + gay.as_raw()[i] * gay.as_raw()[i])
                            * inv_ab
                            * inv_ab;
                        let gb2 = (gbx.as_raw()[i] * gbx.as_raw()[i]
                            + gby.as_raw()[i] * gby.as_raw()[i])
                            * inv_ab
                            * inv_ab;
                        (gl2 + ga2 + gb2).sqrt()
                    })
                    .collect()
            }
            _ => vec![0.0; n],
        };
        (feats, grad)
    }
}

/// Estimate an adaptive foreground/background mask over a grayscale image.
#[must_use]
pub fn estimate_foreground_mask_gray(
    img: &GrayImage,
    config: BackgroundMaskConfig,
) -> ForegroundMaskResult {
    estimate_foreground_mask::<GraySpace>(img, config)
}

/// Estimate an adaptive foreground/background mask over an RGB image using CIE `L*a*b*`.
#[must_use]
pub fn estimate_foreground_mask_rgb(
    img: &RgbImage,
    config: BackgroundMaskConfig,
) -> ForegroundMaskResult {
    estimate_foreground_mask::<LabColorSpace>(img, config)
}

/// Monomorphized adaptive foreground/background mask estimator over feature space `S`.
#[must_use]
pub fn estimate_foreground_mask<S: ForegroundSpace>(
    img: &S::Image,
    config: BackgroundMaskConfig,
) -> ForegroundMaskResult {
    let (w_u32, h_u32) = S::dimensions(img);
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    let total = w.saturating_mul(h);
    if w == 0 || h == 0 {
        let empty = GrayImage::try_new(w_u32, h_u32).unwrap_or_else(|_| unreachable!());
        return ForegroundMaskResult {
            mask: BitmapMask(empty),
            foreground_pixels: 0,
            bg_mean: [0.0; 3],
            bg_threshold: 0.0,
        };
    }

    let (feats, grad) = S::extract_features_and_grad(img);
    let (bg_med, bg_sigma) = fit_robust_border_model::<S>(&feats, w, h, &config);

    // Stage 2: normalized distance to border background model.
    let mut d_bg = Vec::with_capacity(total);
    let mut d_max = 0.0_f32;
    for p in &feats {
        let mut s2 = 0.0_f32;
        for c in 0..S::CHANNELS {
            let diff = (p[c] - bg_med[c]) / bg_sigma[c];
            s2 += diff * diff;
        }
        let d = s2.sqrt();
        if d > d_max {
            d_max = d;
        }
        d_bg.push(d);
    }

    // Constant/near-constant image has no foreground.
    if !d_max.is_finite() || d_max < 1e-3 {
        let empty =
            GrayImage::from_raw(w_u32, h_u32, vec![0u8; total]).unwrap_or_else(|_| unreachable!());
        return ForegroundMaskResult {
            mask: BitmapMask(empty),
            foreground_pixels: 0,
            bg_mean: bg_med,
            bg_threshold: 0.0,
        };
    }

    let (tau_strict, tau_expand) = adaptive_hysteresis_thresholds(&d_bg, d_max);
    let edge_stop_grad = adaptive_edge_stop(&grad, S::MIN_EDGE_GRAD);

    // 8-connected border-seeded hysteresis / edge-stopping BFS flood.
    let is_bg =
        flood_background_hysteresis(&d_bg, &grad, w, h, tau_strict, tau_expand, edge_stop_grad);

    // Initial foreground mask is complement of border-reached background.
    let mut fg: Vec<bool> = is_bg.iter().map(|&b| !b).collect();

    // Stage 3: GrabCut-lite boundary band MRF refinement.
    if config.band_radius > 0 && config.mrf_iterations > 0 {
        refine_boundary_mrf::<S>(&feats, &mut fg, w, h, &config);
    }

    // Stage 4: hole fill -> optional opening -> component pruning -> optional margin erosion.
    fill_interior_holes(&mut fg, w, h);

    if config.morph_open_radius > 0 {
        fg = morph_erode(&fg, w, h, config.morph_open_radius);
        fg = morph_dilate(&fg, w, h, config.morph_open_radius);
    }

    prune_components(&mut fg, w_u32, h_u32, &config);

    if config.erode_margin_px > 0 {
        fg = morph_erode(&fg, w, h, config.erode_margin_px);
    }

    let mut raw = Vec::with_capacity(total);
    let mut fg_count = 0usize;
    for &is_fg in &fg {
        if is_fg {
            raw.push(255u8);
            fg_count += 1;
        } else {
            raw.push(0u8);
        }
    }
    let mask_img = GrayImage::from_raw(w_u32, h_u32, raw).unwrap_or_else(|_| unreachable!());

    ForegroundMaskResult {
        mask: BitmapMask(mask_img),
        foreground_pixels: fg_count,
        bg_mean: bg_med,
        bg_threshold: tau_expand,
    }
}

#[inline]
fn seed_border_pixel(
    x: usize,
    y: usize,
    w: usize,
    d_bg: &[f32],
    tau_strict: f32,
    is_bg: &mut [bool],
    queue: &mut VecDeque<(usize, usize)>,
) {
    let idx = y * w + x;
    if !is_bg[idx] && d_bg[idx] < tau_strict {
        is_bg[idx] = true;
        queue.push_back((x, y));
    }
}

fn flood_background_hysteresis(
    d_bg: &[f32],
    grad: &[f32],
    w: usize,
    h: usize,
    tau_strict: f32,
    tau_expand: f32,
    edge_stop_grad: f32,
) -> Vec<bool> {
    let mut is_bg = vec![false; w * h];
    let mut queue = VecDeque::new();
    for x in 0..w {
        seed_border_pixel(x, 0, w, d_bg, tau_strict, &mut is_bg, &mut queue);
        if h > 1 {
            seed_border_pixel(x, h - 1, w, d_bg, tau_strict, &mut is_bg, &mut queue);
        }
    }
    for y in 1..h.saturating_sub(1) {
        seed_border_pixel(0, y, w, d_bg, tau_strict, &mut is_bg, &mut queue);
        if w > 1 {
            seed_border_pixel(w - 1, y, w, d_bg, tau_strict, &mut is_bg, &mut queue);
        }
    }
    while let Some((cx, cy)) = queue.pop_front() {
        let x0 = cx.saturating_sub(1);
        let x1 = (cx + 1).min(w - 1);
        let y0 = cy.saturating_sub(1);
        let y1 = (cy + 1).min(h - 1);
        for ny in y0..=y1 {
            let row = ny * w;
            for nx in x0..=x1 {
                if nx == cx && ny == cy {
                    continue;
                }
                let ni = row + nx;
                if is_bg[ni] {
                    continue;
                }
                let d = d_bg[ni];
                if d < tau_strict || (d < tau_expand && grad[ni] < edge_stop_grad) {
                    is_bg[ni] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
    }
    is_bg
}

fn median_f32(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    let (_, m, _) = values.select_nth_unstable_by(mid, f32::total_cmp);
    let hi = *m;
    if values.len().is_multiple_of(2) {
        let lo = values[..mid]
            .iter()
            .copied()
            .max_by(f32::total_cmp)
            .unwrap_or(hi);
        0.5 * (lo + hi)
    } else {
        hi
    }
}

fn fit_robust_border_model<S: ForegroundSpace>(
    feats: &[[f32; 3]],
    w: usize,
    h: usize,
    config: &BackgroundMaskConfig,
) -> ([f32; 3], [f32; 3]) {
    let min_dim = w.min(h);
    let frac = if config.border_fraction.is_finite() {
        config.border_fraction.clamp(0.0, 0.25)
    } else {
        0.06
    };
    let bw = ((min_dim as f32 * frac).round() as usize)
        .max(4)
        .min((min_dim / 2).max(1));

    let mut samples = Vec::new();
    for y in 0..h {
        let in_y = y < bw || y >= h.saturating_sub(bw);
        let row = y * w;
        for x in 0..w {
            if in_y || x < bw || x >= w.saturating_sub(bw) {
                samples.push(feats[row + x]);
            }
        }
    }
    if samples.is_empty() {
        return ([0.0; 3], S::MIN_SIGMA);
    }

    // Initial component-wise median resists moderate foreground intrusion on one edge.
    let mut init_med = [0.0_f32; 3];
    let mut buf = Vec::with_capacity(samples.len());
    for c in 0..S::CHANNELS {
        buf.clear();
        buf.extend(samples.iter().map(|s| s[c]));
        init_med[c] = median_f32(&mut buf);
    }

    // Trim top outlier fraction ranked by distance from initial median.
    let trim_frac = if config.border_trim_fraction.is_finite() {
        config.border_trim_fraction.clamp(0.0, 0.45)
    } else {
        0.15
    };
    let mut ranked: Vec<(f32, [f32; 3])> = samples
        .into_iter()
        .map(|s| {
            let mut d2 = 0.0_f32;
            for c in 0..S::CHANNELS {
                let diff = s[c] - init_med[c];
                d2 += diff * diff;
            }
            (d2, s)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let keep = ((ranked.len() as f32 * (1.0 - trim_frac)).round() as usize)
        .max(1)
        .min(ranked.len());
    let trimmed = &ranked[..keep];

    let mut med = [0.0_f32; 3];
    let mut sigma = S::MIN_SIGMA;
    for c in 0..S::CHANNELS {
        buf.clear();
        buf.extend(trimmed.iter().map(|(_, s)| s[c]));
        let m = median_f32(&mut buf);
        med[c] = m;
        for v in &mut buf {
            *v = (*v - m).abs();
        }
        let mad = median_f32(&mut buf) * 1.4826;
        sigma[c] = mad.max(S::MIN_SIGMA[c]);
    }
    (med, sigma)
}

/// Compute max-margin Otsu threshold on a continuous non-negative distribution.
/// Averages the first and last bins attaining maximum between-class variance so discrete
/// plateaus place the threshold strictly midway between clusters.
fn otsu_midpoint_f32(values: &[f32], max_val: f32) -> f32 {
    const BINS: usize = 256;
    if values.is_empty() || !(max_val.is_finite() && max_val > 0.0) {
        return 0.0;
    }
    let mut hist = [0u64; BINS];
    let inv = (BINS - 1) as f32 / max_val;
    for &v in values {
        let bin = (v * inv).round().clamp(0.0, (BINS - 1) as f32) as usize;
        hist[bin] += 1;
    }
    let total = values.len() as f64;
    let mut sum_all = 0.0_f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += i as f64 * c as f64;
    }
    let mut sum_b = 0.0_f64;
    let mut w_b = 0.0_f64;
    let mut best_var = -1.0_f64;
    let mut first_best = 0usize;
    let mut last_best = 0usize;
    for (t, &c) in hist.iter().enumerate() {
        w_b += c as f64;
        if w_b <= 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f <= 0.0 {
            break;
        }
        sum_b += t as f64 * c as f64;
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let var = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if var > best_var * (1.0 + 1e-12) {
            best_var = var;
            first_best = t;
            last_best = t;
        } else if (var - best_var).abs() <= best_var.abs() * 1e-12 {
            last_best = t;
        }
    }
    let mid_bin = 0.5 * (first_best as f32 + last_best as f32);
    mid_bin / (BINS - 1) as f32 * max_val
}

fn adaptive_hysteresis_thresholds(d_bg: &[f32], d_max: f32) -> (f32, f32) {
    let t_otsu = otsu_midpoint_f32(d_bg, d_max);
    let tau_strict = (0.55 * t_otsu).max(2.5);
    let tau_expand = (0.85 * t_otsu).max(tau_strict + 1.0).min(d_max * 0.99);
    (tau_strict, tau_expand)
}

fn adaptive_edge_stop(grad: &[f32], min_edge_grad: f32) -> f32 {
    let max_g = grad
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f32, f32::max);
    (0.45 * max_g).max(min_edge_grad)
}

fn boundary_distance_band(
    fg: &[bool],
    w: usize,
    h: usize,
    r_u32: u32,
) -> (Vec<u32>, Vec<(usize, usize, usize)>) {
    let mut dist = vec![u32::MAX; w * h];
    let mut queue = VecDeque::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let cur = fg[idx];
            let on_edge = (x > 0 && fg[idx - 1] != cur)
                || (x + 1 < w && fg[idx + 1] != cur)
                || (y > 0 && fg[idx - w] != cur)
                || (y + 1 < h && fg[idx + w] != cur);
            if on_edge {
                dist[idx] = 0;
                queue.push_back((x, y));
            }
        }
    }
    let mut band_pixels = Vec::new();
    while let Some((cx, cy)) = queue.pop_front() {
        let idx = cy * w + cx;
        let d = dist[idx];
        band_pixels.push((cx, cy, idx));
        let nd = d + 1;
        if nd > r_u32 {
            continue;
        }
        if cx > 0 && dist[idx - 1] == u32::MAX {
            dist[idx - 1] = nd;
            queue.push_back((cx - 1, cy));
        }
        if cx + 1 < w && dist[idx + 1] == u32::MAX {
            dist[idx + 1] = nd;
            queue.push_back((cx + 1, cy));
        }
        if cy > 0 && dist[idx - w] == u32::MAX {
            dist[idx - w] = nd;
            queue.push_back((cx, cy - 1));
        }
        if cy + 1 < h && dist[idx + w] == u32::MAX {
            dist[idx + w] = nd;
            queue.push_back((cx, cy + 1));
        }
    }
    (dist, band_pixels)
}

fn refine_boundary_mrf<S: ForegroundSpace>(
    feats: &[[f32; 3]],
    fg: &mut [bool],
    w: usize,
    h: usize,
    config: &BackgroundMaskConfig,
) {
    let r_u32 = config.band_radius as u32;
    let (dist, band_pixels) = boundary_distance_band(fg, w, h, r_u32);
    if band_pixels.is_empty() {
        return;
    }

    // Collect definite regions; fall back to full initial region if band swallows interior.
    let (mut bg_mean, mut bg_var, bg_n) = fit_gaussian::<S>(feats, fg, &dist, r_u32, false, true);
    let (mut fg_mean, mut fg_var, fg_n) = fit_gaussian::<S>(feats, fg, &dist, r_u32, true, true);
    if bg_n == 0 {
        let (m, v, n) = fit_gaussian::<S>(feats, fg, &dist, r_u32, false, false);
        if n == 0 {
            return;
        }
        bg_mean = m;
        bg_var = v;
    }
    if fg_n == 0 {
        let (m, v, n) = fit_gaussian::<S>(feats, fg, &dist, r_u32, true, false);
        if n == 0 {
            return;
        }
        fg_mean = m;
        fg_var = v;
    }

    // Balance variances so a uniform studio background cannot push low-contrast glow/shadow
    // pixels into a higher-variance textured foreground model.
    for c in 0..S::CHANNELS {
        let floor = S::MIN_SIGMA[c] * S::MIN_SIGMA[c];
        fg_var[c] = fg_var[c].max(floor);
        bg_var[c] = bg_var[c].max(floor).max(0.25 * fg_var[c]);
    }

    // Contrast-sensitivity parameter: mean squared neighbor feature difference inside the band.
    let mut sum_d2 = 0.0_f64;
    let mut count_d2 = 0u64;
    for &(x, y, idx) in &band_pixels {
        if x + 1 < w {
            sum_d2 += f64::from(feat_dist_sq::<S>(feats[idx], feats[idx + 1]));
            count_d2 += 1;
        }
        if y + 1 < h {
            sum_d2 += f64::from(feat_dist_sq::<S>(feats[idx], feats[idx + w]));
            count_d2 += 1;
        }
    }
    let mean_d2 = if count_d2 > 0 {
        (sum_d2 / count_d2 as f64) as f32
    } else {
        S::MIN_DIFF_SQ
    };
    let inv_two_sigma2 = 0.5 / mean_d2.max(S::MIN_DIFF_SQ);
    let beta = if config.smoothness_beta.is_finite() {
        config.smoothness_beta.max(0.0)
    } else {
        2.0
    };

    // Checkerboard ICM sweeps over the uncertain band.
    for _ in 0..config.mrf_iterations {
        for parity in 0..2 {
            for &(x, y, idx) in &band_pixels {
                if (x + y) & 1 != parity {
                    continue;
                }
                let p = feats[idx];
                let mut e_bg = 0.5 * mahalanobis_sq::<S>(p, bg_mean, bg_var);
                let mut e_fg = 0.5 * mahalanobis_sq::<S>(p, fg_mean, fg_var);

                let mut add_neighbor = |ni: usize| {
                    let d2 = feat_dist_sq::<S>(p, feats[ni]);
                    let wt = beta * (-d2 * inv_two_sigma2).exp();
                    if fg[ni] {
                        e_bg += wt;
                    } else {
                        e_fg += wt;
                    }
                };
                if x > 0 {
                    add_neighbor(idx - 1);
                }
                if x + 1 < w {
                    add_neighbor(idx + 1);
                }
                if y > 0 {
                    add_neighbor(idx - w);
                }
                if y + 1 < h {
                    add_neighbor(idx + w);
                }

                if e_fg < e_bg {
                    fg[idx] = true;
                } else if e_bg < e_fg {
                    fg[idx] = false;
                }
            }
        }
    }
}

fn fit_gaussian<S: ForegroundSpace>(
    feats: &[[f32; 3]],
    fg: &[bool],
    dist: &[u32],
    band_r: u32,
    want_fg: bool,
    definite_only: bool,
) -> ([f32; 3], [f32; 3], usize) {
    let mut sum = [0.0_f64; 3];
    let mut sum_sq = [0.0_f64; 3];
    let mut count = 0usize;
    for i in 0..feats.len() {
        if fg[i] != want_fg || (definite_only && dist[i] <= band_r) {
            continue;
        }
        for c in 0..S::CHANNELS {
            let v = f64::from(feats[i][c]);
            sum[c] += v;
            sum_sq[c] += v * v;
        }
        count += 1;
    }
    if count == 0 {
        return ([0.0; 3], [1.0; 3], 0);
    }
    let inv = 1.0 / count as f64;
    let mut mean = [0.0_f32; 3];
    let mut var = [1.0_f32; 3];
    for c in 0..S::CHANNELS {
        let m = sum[c] * inv;
        let v = (sum_sq[c] * inv - m * m).max(0.0);
        mean[c] = m as f32;
        var[c] = v as f32;
    }
    (mean, var, count)
}

#[inline]
fn feat_dist_sq<S: ForegroundSpace>(a: [f32; 3], b: [f32; 3]) -> f32 {
    let mut s = 0.0_f32;
    for c in 0..S::CHANNELS {
        let d = a[c] - b[c];
        s += d * d;
    }
    s
}

#[inline]
fn mahalanobis_sq<S: ForegroundSpace>(p: [f32; 3], mean: [f32; 3], var: [f32; 3]) -> f32 {
    let mut s = 0.0_f32;
    for c in 0..S::CHANNELS {
        let d = p[c] - mean[c];
        s += (d * d) / var[c];
    }
    s
}

/// Fill all interior holes not 4-connected to the outer image frame.
fn fill_interior_holes(fg: &mut [bool], w: usize, h: usize) {
    let total = w * h;
    let mut outside = vec![false; total];
    let mut queue = VecDeque::new();
    let mut try_seed = |x: usize, y: usize| {
        let idx = y * w + x;
        if !fg[idx] && !outside[idx] {
            outside[idx] = true;
            queue.push_back((x, y));
        }
    };
    for x in 0..w {
        try_seed(x, 0);
        if h > 1 {
            try_seed(x, h - 1);
        }
    }
    for y in 1..h.saturating_sub(1) {
        try_seed(0, y);
        if w > 1 {
            try_seed(w - 1, y);
        }
    }
    while let Some((cx, cy)) = queue.pop_front() {
        let idx = cy * w + cx;
        if cx > 0 && !fg[idx - 1] && !outside[idx - 1] {
            outside[idx - 1] = true;
            queue.push_back((cx - 1, cy));
        }
        if cx + 1 < w && !fg[idx + 1] && !outside[idx + 1] {
            outside[idx + 1] = true;
            queue.push_back((cx + 1, cy));
        }
        if cy > 0 && !fg[idx - w] && !outside[idx - w] {
            outside[idx - w] = true;
            queue.push_back((cx, cy - 1));
        }
        if cy + 1 < h && !fg[idx + w] && !outside[idx + w] {
            outside[idx + w] = true;
            queue.push_back((cx, cy + 1));
        }
    }
    for (slot, &is_out) in fg.iter_mut().zip(outside.iter()) {
        if !is_out {
            *slot = true;
        }
    }
}

/// Separable box erosion (out-of-bounds treated as foreground so border-touching subjects
/// remain flush with the frame edge).
fn morph_erode(src: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![true; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = x.saturating_add(radius).min(w - 1);
            let mut all = true;
            for nx in x0..=x1 {
                if !src[row + nx] {
                    all = false;
                    break;
                }
            }
            tmp[row + x] = all;
        }
    }
    let mut out = vec![true; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = y.saturating_add(radius).min(h - 1);
        for x in 0..w {
            let mut all = true;
            for ny in y0..=y1 {
                if !tmp[ny * w + x] {
                    all = false;
                    break;
                }
            }
            out[y * w + x] = all;
        }
    }
    out
}

/// Separable box dilation.
fn morph_dilate(src: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![false; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = x.saturating_add(radius).min(w - 1);
            let mut any = false;
            for nx in x0..=x1 {
                if src[row + nx] {
                    any = true;
                    break;
                }
            }
            tmp[row + x] = any;
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = y.saturating_add(radius).min(h - 1);
        for x in 0..w {
            let mut any = false;
            for ny in y0..=y1 {
                if tmp[ny * w + x] {
                    any = true;
                    break;
                }
            }
            out[y * w + x] = any;
        }
    }
    out
}

fn prune_components(fg: &mut [bool], w: u32, h: u32, config: &BackgroundMaskConfig) {
    let raw: Vec<u8> = fg.iter().map(|&b| if b { 255 } else { 0 }).collect();
    let Ok(gray) = GrayImage::from_raw(w, h, raw) else {
        return;
    };
    let (labels, props) = connected_components(&gray);
    if props.is_empty() {
        return;
    }
    let max_label = props.iter().map(|p| p.label).max().unwrap_or(0) as usize;
    let mut keep = vec![false; max_label + 1];
    if config.keep_largest_only {
        if let Some(largest) = props.iter().max_by_key(|p| p.area) {
            keep[largest.label as usize] = true;
        }
    } else {
        let frac = if config.min_component_fraction.is_finite() {
            config.min_component_fraction.clamp(0.0, 1.0)
        } else {
            0.01
        };
        let min_area = (fg.len() as f32 * frac).ceil().max(1.0) as usize;
        for p in &props {
            if p.area >= min_area {
                keep[p.label as usize] = true;
            }
        }
    }
    for (slot, &lbl) in fg.iter_mut().zip(labels.iter()) {
        *slot = lbl > 0 && keep.get(lbl as usize).copied().unwrap_or(false);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn dark_backdrop_rejects_glow_skirt_and_preserves_interior_crevice() {
        let (w, h) = (128u32, 128u32);
        let mut raw = vec![10u8; (w * h) as usize];
        // Smooth illuminated 35 DN glow skirt near the base of the object.
        for y in 74..108 {
            for x in 28..100 {
                let dx = (x as f32 - 64.0) / 36.0;
                let dy = (y as f32 - 90.0) / 16.0;
                let r2 = dx * dx + dy * dy;
                if r2 <= 1.0 {
                    let glow = 10.0 + 25.0 * (1.0 - r2).sqrt();
                    raw[(y * w + x) as usize] = glow.round() as u8;
                }
            }
        }
        // Bright object body with a dark 5 DN interior crevice completely enclosed inside.
        for y in 28..88 {
            for x in 40..88 {
                let in_crevice = (56..72).contains(&x) && (52..68).contains(&y);
                raw[(y * w + x) as usize] = if in_crevice { 5 } else { 185 };
            }
        }
        let img = GrayImage::from_raw(w, h, raw).unwrap();
        let res = estimate_foreground_mask_gray(&img, BackgroundMaskConfig::default());

        // Backdrop and glow skirt below the object must be rejected.
        assert_eq!(res.mask.0.pixel(64, 10).unwrap(), &[0]);
        assert_eq!(res.mask.0.pixel(64, 96).unwrap(), &[0]);
        assert_eq!(res.mask.0.pixel(34, 92).unwrap(), &[0]);
        // Object body and enclosed 5 DN dark crevice must be 100% foreground.
        for y in 52..68 {
            for x in 56..72 {
                assert_eq!(
                    res.mask.0.pixel(x, y).unwrap(),
                    &[255],
                    "interior crevice hole at ({x}, {y})"
                );
            }
        }
        assert_eq!(res.mask.0.pixel(45, 40).unwrap(), &[255]);
        assert!((res.bg_mean[0] - 10.0).abs() <= 1.0);
    }

    #[test]
    fn colored_lab_backdrop_with_cast_shadow_is_masked_cleanly() {
        let (w, h) = (128u32, 128u32);
        let mut raw = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let in_obj = {
                    let dx = (x as f32 - 60.0) / 22.0;
                    let dy = (y as f32 - 58.0) / 26.0;
                    dx * dx + dy * dy <= 1.0
                };
                let in_shadow = {
                    let dx = (x as f32 - 80.0) / 26.0;
                    let dy = (y as f32 - 86.0) / 14.0;
                    dx * dx + dy * dy <= 1.0
                };
                let px = if in_obj {
                    // Warm orange/coral subject contrasting strongly in CIE Lab.
                    [210u8, 115, 70]
                } else if in_shadow {
                    // Cast shadow: darker blue backdrop with preserved hue/chroma.
                    [26, 56, 108]
                } else {
                    // Studio blue backdrop.
                    [44, 96, 184]
                };
                raw.extend_from_slice(&px);
            }
        }
        let img = RgbImage::from_raw(w, h, raw).unwrap();
        let res = estimate_foreground_mask_rgb(&img, BackgroundMaskConfig::default());

        assert_eq!(res.mask.0.pixel(10, 10).unwrap(), &[0]);
        assert_eq!(res.mask.0.pixel(86, 86).unwrap(), &[0]);
        assert_eq!(res.mask.0.pixel(94, 88).unwrap(), &[0]);
        assert_eq!(res.mask.0.pixel(60, 58).unwrap(), &[255]);
        assert!(res.foreground_pixels > 1000 && res.foreground_pixels < 2500);
    }

    #[test]
    fn portrait_touching_bottom_edge_keeps_head_and_rejects_backdrop() {
        let (w, h) = (128u32, 128u32);
        let mut raw = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let in_head = {
                    let dx = (x as f32 - 64.0) / 22.0;
                    let dy = (y as f32 - 48.0) / 28.0;
                    dx * dx + dy * dy <= 1.0
                };
                let in_neck_shoulders = y >= 70 && y < h && {
                    let half_w = 11.0 + ((y - 70) as f32 * 0.75).min(38.0);
                    (x as f32 - 64.0).abs() <= half_w
                };
                let in_left_eye = (x as f32 - 56.0).hypot(y as f32 - 44.0) <= 4.0;
                let in_right_eye = (x as f32 - 72.0).hypot(y as f32 - 44.0) <= 4.0;
                let px = if in_left_eye || in_right_eye {
                    // Very dark eyes inside face must stay foreground.
                    [18u8, 16, 15]
                } else if in_head || in_neck_shoulders {
                    [188, 138, 108]
                } else {
                    // Neutral studio gray backdrop.
                    [42, 44, 48]
                };
                raw.extend_from_slice(&px);
            }
        }
        let img = RgbImage::from_raw(w, h, raw).unwrap();
        let res = estimate_foreground_mask_rgb(&img, BackgroundMaskConfig::default());

        // Top and side studio backdrop rejected.
        assert_eq!(res.mask.0.pixel(10, 10).unwrap(), &[0]);
        assert_eq!(res.mask.0.pixel(118, 40).unwrap(), &[0]);
        assert_eq!(res.mask.0.pixel(10, 120).unwrap(), &[0]);
        // Head, dark eyes, and neck/shoulders touching bottom edge stay foreground.
        assert_eq!(res.mask.0.pixel(64, 48).unwrap(), &[255]);
        assert_eq!(res.mask.0.pixel(56, 44).unwrap(), &[255]);
        assert_eq!(res.mask.0.pixel(72, 44).unwrap(), &[255]);
        assert_eq!(res.mask.0.pixel(64, 120).unwrap(), &[255]);
    }
}
