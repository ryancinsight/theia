//! Local feature descriptors: migrated 128-byte `RootSIFT`-like patch, ORB (`rBRIEF`), and multiscale Noble `RootSIFT`.

use crate::corners::{Keypoint, detect_fast9};
use theia_core::{DeterministicRng, GrayImage, MaskPredicate};
use theia_imgproc::gaussian_pyramid;

/// 128-byte `RootSIFT`-like gradient histogram descriptor migrated from `ritk-photogrammetry`.
#[must_use]
pub fn root_sift_patch(plane: &[f32], w: usize, h: usize, x: usize, y: usize) -> [u8; 128] {
    let mut d = [0.0_f32; 128];
    if x < 11
        || y < 11
        || x.saturating_add(11) >= w
        || y.saturating_add(11) >= h
        || plane.len() < w.saturating_mul(h)
    {
        return [0u8; 128];
    }
    for j in 0..20 {
        for i in 0..20 {
            let xx = x + i - 10;
            let yy = y + j - 10;
            let dx = plane[yy * w + xx + 1] - plane[yy * w + xx - 1];
            let dy = plane[(yy + 1) * w + xx] - plane[(yy - 1) * w + xx];
            let u = (dy.atan2(dx) * 4.0 / core::f32::consts::PI) + 4.0;
            let bin = u.max(0.0) as usize;
            let t = u - bin as f32;
            let r = (i as f32 - 9.5).powi(2) + (j as f32 - 9.5).powi(2);
            let m = (dx * dx + dy * dy).sqrt() / (64.0 + r);
            let cell = ((j / 5) * 4 + i / 5) * 8;
            d[cell + (bin & 7)] += m * (1.0 - t);
            d[cell + ((bin + 1) & 7)] += m * t;
        }
    }
    let sum = d.iter().sum::<f32>().max(1e-8);
    d.map(|v| ((v / sum).sqrt() * 400.0).round().clamp(0.0, 255.0) as u8)
}

/// Deterministic 256-pair rotated BRIEF pattern generated once from `tyche-core`.
fn brief_pairs() -> &'static [(i8, i8, i8, i8); 256] {
    static PAIRS: std::sync::OnceLock<[(i8, i8, i8, i8); 256]> = std::sync::OnceLock::new();
    PAIRS.get_or_init(|| {
        let mut rng = DeterministicRng::new(0x5448_4549_414F_5242);
        let mut pat = [(0i8, 0i8, 0i8, 0i8); 256];
        for slot in &mut pat {
            // Centered symmetric range [-11, 11] via uniform draw (no folded bias).
            let mut draw = || -> i8 { (rng.next_index(23) as isize - 11) as i8 };
            *slot = (draw(), draw(), draw(), draw());
        }
        pat
    })
}

/// Cached `(dx, dy)` disk offsets for `radius == 7` used by ORB orientation.
fn disk_offsets_r7() -> &'static [(isize, isize)] {
    static OFFSETS: std::sync::OnceLock<Vec<(isize, isize)>> = std::sync::OnceLock::new();
    OFFSETS.get_or_init(|| {
        let mut v = Vec::new();
        for dy in -7_isize..=7 {
            for dx in -7_isize..=7 {
                if dx * dx + dy * dy <= 49 {
                    v.push((dx, dy));
                }
            }
        }
        v
    })
}

/// Compute intensity-centroid orientation (radians) inside radius `r` around `(cx, cy)`.
#[must_use]
pub fn intensity_centroid_angle(img: &GrayImage, cx: isize, cy: isize, radius: isize) -> f32 {
    let w = img.width() as isize;
    let h = img.height() as isize;
    if w == 0 || h == 0 || radius <= 0 {
        return 0.0;
    }
    let wu = w as usize;
    let raw = img.as_raw();
    let interior = cx >= radius && cx + radius < w && cy >= radius && cy + radius < h;
    let mut m10 = 0.0_f32;
    let mut m01 = 0.0_f32;
    if radius == 7 {
        for &(dx, dy) in disk_offsets_r7() {
            let v = if interior {
                f32::from(raw[(cy + dy) as usize * wu + (cx + dx) as usize])
            } else {
                let x = (cx + dx).clamp(0, w - 1) as usize;
                let y = (cy + dy).clamp(0, h - 1) as usize;
                f32::from(raw[y * wu + x])
            };
            m10 += dx as f32 * v;
            m01 += dy as f32 * v;
        }
        return m01.atan2(m10);
    }
    let r2 = radius * radius;
    for dy in -radius..=radius {
        let y_clamped = (cy + dy).clamp(0, h - 1) as usize * wu;
        for dx in -radius..=radius {
            if dx * dx + dy * dy > r2 {
                continue;
            }
            let x = if interior {
                (cx + dx) as usize
            } else {
                (cx + dx).clamp(0, w - 1) as usize
            };
            let v = f32::from(raw[y_clamped + x]);
            m10 += dx as f32 * v;
            m01 += dy as f32 * v;
        }
    }
    m01.atan2(m10)
}

/// Extracted ORB feature (oriented FAST keypoint + 256-bit rotated BRIEF descriptor).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbFeature {
    /// Keypoint location, score, orientation, and octave.
    pub keypoint: Keypoint,
    /// 256-bit binary rBRIEF descriptor.
    pub descriptor: [u8; 32],
}

/// Extract multiscale oriented FAST + rotated 256-bit BRIEF (ORB) features.
#[must_use]
pub fn extract_orb<M: MaskPredicate>(
    img: &GrayImage,
    levels: usize,
    fast_threshold: u8,
    max_per_level: usize,
    mask: &M,
) -> Vec<OrbFeature> {
    let pyr = gaussian_pyramid(img, levels.max(1));
    let pairs = brief_pairs();
    let mut out = Vec::with_capacity(max_per_level.saturating_mul(pyr.len().min(8)));
    for (oct, level) in pyr.iter().enumerate() {
        let mut kps = detect_fast9(level, fast_threshold, mask);
        kps.truncate(max_per_level);
        let scale = f64::from(1u32 << oct);
        let w = level.width() as isize;
        let h = level.height() as isize;
        if w == 0 || h == 0 {
            continue;
        }
        let wu = w as usize;
        let raw = level.as_raw();
        for kp in kps {
            let cx = kp.x.round() as isize;
            let cy = kp.y.round() as isize;
            let angle = intensity_centroid_angle(level, cx, cy, 7);
            let ca = angle.cos();
            let sa = angle.sin();
            // Rotated `[-11, 11]` fits strictly inside `±16` (`11 * sqrt(2) = 15.56`).
            let interior = cx >= 16 && cx + 16 < w && cy >= 16 && cy + 16 < h;
            let mut desc = [0u8; 32];
            for (bit_idx, &(x0, y0, x1, y1)) in pairs.iter().enumerate() {
                let rx0 = (f32::from(x0) * ca - f32::from(y0) * sa).round() as isize;
                let ry0 = (f32::from(x0) * sa + f32::from(y0) * ca).round() as isize;
                let rx1 = (f32::from(x1) * ca - f32::from(y1) * sa).round() as isize;
                let ry1 = (f32::from(x1) * sa + f32::from(y1) * ca).round() as isize;
                let (p0, p1) = if interior {
                    (
                        raw[(cy + ry0) as usize * wu + (cx + rx0) as usize],
                        raw[(cy + ry1) as usize * wu + (cx + rx1) as usize],
                    )
                } else {
                    (
                        raw[(cy + ry0).clamp(0, h - 1) as usize * wu
                            + (cx + rx0).clamp(0, w - 1) as usize],
                        raw[(cy + ry1).clamp(0, h - 1) as usize * wu
                            + (cx + rx1).clamp(0, w - 1) as usize],
                    )
                };
                if p0 < p1 {
                    desc[bit_idx / 8] |= 1u8 << (bit_idx & 7);
                }
            }
            out.push(OrbFeature {
                keypoint: Keypoint {
                    x: kp.x * scale,
                    y: kp.y * scale,
                    score: kp.score,
                    angle,
                    octave: oct as u8,
                },
                descriptor: desc,
            });
        }
    }
    out
}

/// Extracted SIFT-like multiscale feature (keypoint + 128-byte `RootSIFT` descriptor).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SiftFeature {
    /// Keypoint coordinates, score, and octave.
    pub keypoint: Keypoint,
    /// L1-normalized, square-rooted 128-D `RootSIFT` descriptor quantized to `u8`.
    pub descriptor: [u8; 128],
}

/// Extract multiscale Noble-corner `RootSIFT`-like features across a Gaussian pyramid.
#[must_use]
pub fn extract_sift<M: MaskPredicate>(
    img: &GrayImage,
    levels: usize,
    threshold: f32,
    mask: &M,
) -> Vec<SiftFeature> {
    let pyr = gaussian_pyramid(img, levels.max(1));
    let mut out = Vec::new();
    let mut plane = Vec::new();
    for (oct, level) in pyr.iter().enumerate() {
        let w = level.width() as usize;
        let h = level.height() as usize;
        plane.clear();
        plane.extend(level.as_raw().iter().map(|&v| f32::from(v)));
        let kps = crate::corners::detect_noble(&plane, w, h, threshold, 9, mask);
        let scale = f64::from(1u32 << oct);
        for kp in kps {
            let xi = kp.x.round() as usize;
            let yi = kp.y.round() as usize;
            out.push(SiftFeature {
                keypoint: Keypoint {
                    x: kp.x * scale,
                    y: kp.y * scale,
                    score: kp.score,
                    angle: 0.0,
                    octave: oct as u8,
                },
                descriptor: root_sift_patch(&plane, w, h, xi, yi),
            });
        }
    }
    out
}

/// Hamming distance between two 256-bit ORB descriptors using 64-bit word popcounts.
#[inline]
#[must_use]
pub fn hamming_distance(a: &[u8; 32], b: &[u8; 32]) -> u32 {
    let mut total = 0u32;
    for (&ca, &cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0.iter()) {
        total += (u64::from_ne_bytes(ca) ^ u64::from_ne_bytes(cb)).count_ones();
    }
    total
}

/// L1 distance between two 128-byte `RootSIFT` descriptors.
///
/// Accumulates in 16-byte `u16` lanes (`128 * 255 = 32_640 <= u16::MAX`) to maximize
/// SIMD lane width on NEON and AVX2 targets without `unsafe`.
#[inline]
#[must_use]
pub fn l1_distance_128(a: &[u8; 128], b: &[u8; 128]) -> u32 {
    let mut acc = [0u16; 16];
    let (ca, _) = a.as_chunks::<16>();
    let (cb, _) = b.as_chunks::<16>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        for k in 0..16 {
            acc[k] += u16::from(xa[k].abs_diff(xb[k]));
        }
    }
    let mut total = 0u32;
    for v in acc {
        total += u32::from(v);
    }
    total
}

/// Configuration for Lowe-style Difference-of-Gaussians (`DoG`) `RootSIFT` feature extraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DogSiftConfig {
    /// Number of pyramid octaves (0 = auto-bounded by image size).
    pub octaves: usize,
    /// Number of detected scale intervals `s` per octave (builds `s + 3` Gaussian levels).
    pub scales_per_octave: usize,
    /// Assumed base blur sigma for octave 0 (Lowe default: `1.6`).
    pub base_sigma: f32,
    /// Minimum refined `|DoG|` contrast in normalized `[0, 1]` intensity units.
    pub contrast_threshold: f32,
    /// Maximum principal-curvature edge ratio `r` (Lowe default: `10.0`).
    pub edge_ratio: f32,
    /// Maximum number of features retained (highest contrast first).
    pub max_features: usize,
    /// Enable Lowe's octave `-1` (`2×` bilinear center-aligned upsampling before octave `0`).
    pub upsample_2x: bool,
}

impl Default for DogSiftConfig {
    fn default() -> Self {
        Self {
            octaves: 4,
            scales_per_octave: 3,
            base_sigma: 1.6,
            contrast_threshold: 0.03,
            edge_ratio: 10.0,
            max_features: 2000,
            upsample_2x: false,
        }
    }
}

fn gaussian_kernel_f32(sigma: f32) -> Vec<f32> {
    if sigma <= 0.1 {
        return vec![1.0];
    }
    let radius = (sigma * 3.0).ceil() as usize;
    let mut k = Vec::with_capacity(radius * 2 + 1);
    let inv2s2 = 0.5 / (sigma * sigma);
    let mut sum = 0.0_f32;
    for i in -(radius as isize)..=(radius as isize) {
        let x = i as f32;
        let w = (-x * x * inv2s2).exp();
        k.push(w);
        sum += w;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

fn blur_horiz_row(src_row: &[f32], tmp_row: &mut [f32], k: &[f32], r: usize) {
    let w = src_row.len();
    let w_max = (w - 1) as isize;
    let k_len = k.len();
    let left_end = r.min(w);
    for (x, slot) in tmp_row.iter_mut().enumerate().take(left_end) {
        let mut acc = 0.0_f32;
        for (ki, &wt) in k.iter().enumerate() {
            let sx = (x as isize + ki as isize - r as isize).clamp(0, w_max) as usize;
            acc += src_row[sx] * wt;
        }
        *slot = acc;
    }
    if w > 2 * r {
        for (x, slot) in tmp_row.iter_mut().enumerate().take(w - r).skip(r) {
            let base = x - r;
            let mut acc = 0.0_f32;
            for ki in 0..k_len {
                acc += src_row[base + ki] * k[ki];
            }
            *slot = acc;
        }
        for (x, slot) in tmp_row.iter_mut().enumerate().skip(w - r) {
            let mut acc = 0.0_f32;
            for (ki, &wt) in k.iter().enumerate() {
                let sx = (x as isize + ki as isize - r as isize).clamp(0, w_max) as usize;
                acc += src_row[sx] * wt;
            }
            *slot = acc;
        }
    } else {
        for (x, slot) in tmp_row.iter_mut().enumerate().skip(left_end) {
            let mut acc = 0.0_f32;
            for (ki, &wt) in k.iter().enumerate() {
                let sx = (x as isize + ki as isize - r as isize).clamp(0, w_max) as usize;
                acc += src_row[sx] * wt;
            }
            *slot = acc;
        }
    }
}

fn blur_vert_row(
    tmp: &[f32],
    dst_row: &mut [f32],
    w: usize,
    h: usize,
    y: usize,
    k: &[f32],
    r: usize,
) {
    let h_max = (h - 1) as isize;
    dst_row.fill(0.0);
    for (ki, &wt) in k.iter().enumerate() {
        let sy = (y as isize + ki as isize - r as isize).clamp(0, h_max) as usize;
        let src_row = &tmp[sy * w..sy * w + w];
        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
            *d += s * wt;
        }
    }
}

fn blur_separable_f32(
    src: &[f32],
    w: usize,
    h: usize,
    sigma: f32,
    tmp: &mut Vec<f32>,
    dst: &mut Vec<f32>,
) {
    let k = gaussian_kernel_f32(sigma);
    let r = k.len() / 2;
    let n = w * h;
    tmp.resize(n, 0.0);
    dst.resize(n, 0.0);
    if r == 0 || w == 0 || h == 0 {
        dst[..n].copy_from_slice(&src[..n]);
        return;
    }
    if n >= 32_768 {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
            &mut tmp[..n],
            w,
            |y, tmp_row| {
                blur_horiz_row(&src[y * w..y * w + w], tmp_row, &k, r);
            },
        );
        let tmp_ref = &tmp[..n];
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
            &mut dst[..n],
            w,
            |y, dst_row| {
                blur_vert_row(tmp_ref, dst_row, w, h, y, &k, r);
            },
        );
    } else {
        for y in 0..h {
            blur_horiz_row(&src[y * w..y * w + w], &mut tmp[y * w..y * w + w], &k, r);
        }
        let tmp_ref = &tmp[..n];
        for y in 0..h {
            blur_vert_row(tmp_ref, &mut dst[y * w..y * w + w], w, h, y, &k, r);
        }
    }
}

fn downsample_half_f32_into(src: &[f32], w: usize, h: usize, dst: &mut Vec<f32>) -> (usize, usize) {
    let nw = w / 2;
    let nh = h / 2;
    dst.clear();
    dst.reserve(nw * nh);
    for y in 0..nh {
        let row = (y * 2) * w;
        for x in 0..nw {
            dst.push(src[row + x * 2]);
        }
    }
    (nw, nh)
}

fn downsample_avg2_f32_into(src: &[f32], w: usize, h: usize, dst: &mut Vec<f32>) -> (usize, usize) {
    let nw = w / 2;
    let nh = h / 2;
    dst.clear();
    dst.reserve(nw * nh);
    for y in 0..nh {
        let r0 = (y * 2) * w;
        let r1 = r0 + w;
        for x in 0..nw {
            let c = x * 2;
            dst.push(0.25 * (src[r0 + c] + src[r0 + c + 1] + src[r1 + c] + src[r1 + c + 1]));
        }
    }
    (nw, nh)
}

/// Reusable scratch buffers for zero-churn repeated [`extract_dog_sift_with_workspace`] calls
/// across multi-view image bursts.
#[derive(Clone, Debug, Default)]
pub struct DogSiftWorkspace {
    base_plane: Vec<f32>,
    tmp: Vec<f32>,
    oct_input: Vec<f32>,
    next_oct_buf: Vec<f32>,
    gauss: Vec<Vec<f32>>,
    dogs: Vec<Vec<f32>>,
}

impl DogSiftWorkspace {
    /// Construct an empty reusable `DoG`-SIFT workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Clone, Copy)]
struct DogCandidate {
    rs: usize,
    sub_x: f32,
    sub_y: f32,
    kx: f64,
    ky: f64,
    sigma_oct: f32,
    score: f32,
}

fn fill_upsample_2x_bilinear_f32(raw: &[u8], w: usize, h: usize, out: &mut Vec<f32>) {
    let nw = w * 2;
    let nh = h * 2;
    let inv255 = 1.0 / 255.0_f32;
    out.resize(nw * nh, 0.0);
    let w_max = (w - 1) as f32;
    let h_max = (h - 1) as f32;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut out[..nw * nh],
        nw,
        |y, out_row| {
            let sy = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, h_max);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let fy = sy - y0 as f32;
            let r0 = &raw[y0 * w..(y0 + 1) * w];
            let r1 = &raw[y1 * w..(y1 + 1) * w];
            for (x, slot) in out_row.iter_mut().enumerate().take(nw) {
                let sx = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, w_max);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let fx = sx - x0 as f32;
                let a = f32::from(r0[x0]);
                let b = f32::from(r0[x1]);
                let c = f32::from(r1[x0]);
                let d = f32::from(r1[x1]);
                let v = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy;
                *slot = v * inv255;
            }
        },
    );
}

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let x0 = (b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]))
        * inv;
    let x1 = (a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
        - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]))
        * inv;
    let x2 = (a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
        - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
        * inv;
    (x0.is_finite() && x1.is_finite() && x2.is_finite()).then_some([x0, x1, x2])
}

fn dominant_orientations(
    plane: &[f32],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    sigma: f32,
) -> ([f32; 4], usize) {
    let mut hist = [0.0_f32; 36];
    let win_sigma = 1.5 * sigma;
    let radius = (win_sigma * 3.0).round().max(3.0) as isize;
    let inv2s2 = 0.5 / (win_sigma * win_sigma).max(0.25);
    let ix = cx.round() as isize;
    let iy = cy.round() as isize;
    for dy in -radius..=radius {
        let y = iy + dy;
        if y < 1 || y + 1 >= h as isize {
            continue;
        }
        for dx in -radius..=radius {
            let x = ix + dx;
            if x < 1 || x + 1 >= w as isize {
                continue;
            }
            let r2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
            let wt = (-r2 * inv2s2).exp();
            let yu = y as usize;
            let xu = x as usize;
            let gx = plane[yu * w + xu + 1] - plane[yu * w + xu - 1];
            let gy = plane[(yu + 1) * w + xu] - plane[(yu - 1) * w + xu];
            let mag = (gx * gx + gy * gy).sqrt();
            let ang = gy.atan2(gx); // [-pi, pi]
            let bin_f = (ang + core::f32::consts::PI) * (36.0 / (2.0 * core::f32::consts::PI));
            let bin = (bin_f.floor() as isize).rem_euclid(36) as usize;
            hist[bin] += mag * wt;
        }
    }
    // Lowe's 6-pass circular [1/3, 1/3, 1/3] histogram smoothing.
    let mut sm = [0.0_f32; 36];
    for _ in 0..6 {
        for i in 0..36 {
            sm[i] = (hist[(i + 35) % 36] + hist[i] + hist[(i + 1) % 36]) * (1.0 / 3.0);
        }
        hist = sm;
    }
    let max_val = hist.iter().copied().fold(0.0_f32, f32::max);
    if max_val <= 1e-8 {
        return ([0.0; 4], 1);
    }
    let thresh = 0.8 * max_val;
    let mut peaks = [(0.0_f32, 0.0_f32); 4];
    let mut count = 0usize;
    for i in 0..36 {
        let l = hist[(i + 35) % 36];
        let c = hist[i];
        let r = hist[(i + 1) % 36];
        if c >= thresh && c >= l && c > r {
            let denom = l - 2.0 * c + r;
            let offset = if denom.abs() > 1e-8 {
                (0.5 * (l - r) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let angle = ((i as f32 + 0.5 + offset) * (2.0 * core::f32::consts::PI / 36.0))
                - core::f32::consts::PI;
            if count < 4 {
                peaks[count] = (c, angle);
                count += 1;
            } else if c > peaks[3].0 {
                peaks[3] = (c, angle);
            }
            // Keep strongest peaks first.
            let mut k = count.saturating_sub(1);
            while k > 0 && peaks[k].0 > peaks[k - 1].0 {
                peaks.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    if count == 0 {
        let best_bin = hist
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        let angle = ((best_bin as f32 + 0.5) * (2.0 * core::f32::consts::PI / 36.0))
            - core::f32::consts::PI;
        return ([angle, 0.0, 0.0, 0.0], 1);
    }
    (peaks.map(|p| p.1), count)
}

fn rotated_root_sift_descriptor(
    plane: &[f32],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    sigma: f32,
    angle: f32,
) -> [u8; 128] {
    let mut desc = [0.0_f32; 128];
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let cell_width = (3.0 * sigma).max(2.0);
    let radius = (cell_width * core::f32::consts::SQRT_2 * 2.5).ceil() as isize;
    let half_w = radius.min(48);
    let inv_cell = 1.0 / cell_width;
    let inv_sig2 = 0.5 / 4.0; // Gaussian window over 4x4 descriptor grid (sigma = 2 cells)

    let ix = cx.round() as isize;
    let iy = cy.round() as isize;
    for dy in -half_w..=half_w {
        let y = iy + dy;
        if y < 1 || y + 1 >= h as isize {
            continue;
        }
        for dx in -half_w..=half_w {
            let x = ix + dx;
            if x < 1 || x + 1 >= w as isize {
                continue;
            }
            let rx = ((x as f32 - cx) * cos_a + (y as f32 - cy) * sin_a) * inv_cell;
            let ry = (-(x as f32 - cx) * sin_a + (y as f32 - cy) * cos_a) * inv_cell;
            let bx = rx + 1.5;
            let by = ry + 1.5;
            if bx <= -1.0 || bx >= 4.0 || by <= -1.0 || by >= 4.0 {
                continue;
            }
            let xu = x as usize;
            let yu = y as usize;
            let gx = plane[yu * w + xu + 1] - plane[yu * w + xu - 1];
            let gy = plane[(yu + 1) * w + xu] - plane[(yu - 1) * w + xu];
            let mag = (gx * gx + gy * gy).sqrt() * (-(rx * rx + ry * ry) * inv_sig2).exp();
            let rel_ang = (gy.atan2(gx) - angle).rem_euclid(2.0 * core::f32::consts::PI);
            let bo = rel_ang * (8.0 / (2.0 * core::f32::consts::PI));

            let x0 = bx.floor() as isize;
            let y0 = by.floor() as isize;
            let o0 = bo.floor() as isize;
            let fx = bx - x0 as f32;
            let fy = by - y0 as f32;
            let fo = bo - o0 as f32;

            for ky in 0..=1_isize {
                let yy = y0 + ky;
                if !(0..4).contains(&yy) {
                    continue;
                }
                let wy = if ky == 0 { 1.0 - fy } else { fy };
                for kx in 0..=1_isize {
                    let xx = x0 + kx;
                    if !(0..4).contains(&xx) {
                        continue;
                    }
                    let wx = if kx == 0 { 1.0 - fx } else { fx };
                    let wxy = mag * wx * wy;
                    let base = ((yy as usize) * 4 + (xx as usize)) * 8;
                    desc[base + (o0.rem_euclid(8) as usize)] += wxy * (1.0 - fo);
                    desc[base + ((o0 + 1).rem_euclid(8) as usize)] += wxy * fo;
                }
            }
        }
    }
    // Lowe illumination clamp: L2-normalize -> clamp <= 0.2 -> re-normalize.
    let l2 = desc.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-8);
    let inv_l2 = 1.0 / l2;
    for v in &mut desc {
        *v = (*v * inv_l2).min(0.2);
    }
    // RootSIFT: L1 normalize, elementwise sqrt (Hellinger kernel), quantize to u8.
    let l1 = desc.iter().sum::<f32>().max(1e-8);
    desc.map(|v| ((v / l1).sqrt() * 512.0).round().clamp(0.0, 255.0) as u8)
}

/// Extract rotation- and scale-invariant Lowe-style Difference-of-Gaussians (`DoG`) `RootSIFT`
/// features with 3-D quadratic sub-pixel/sub-scale refinement, edge rejection, and parallelized
/// dominant-orientation + descriptor extraction.
#[must_use]
pub fn extract_dog_sift<M: MaskPredicate>(
    img: &GrayImage,
    cfg: DogSiftConfig,
    mask: &M,
) -> Vec<SiftFeature> {
    let mut ws = DogSiftWorkspace::new();
    extract_dog_sift_with_workspace(img, cfg, mask, &mut ws)
}

/// Workspace-reusing variant of [`extract_dog_sift`] eliminating cross-view pyramid buffer
/// allocations across multi-view bursts.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn extract_dog_sift_with_workspace<M: MaskPredicate>(
    img: &GrayImage,
    cfg: DogSiftConfig,
    mask: &M,
    ws: &mut DogSiftWorkspace,
) -> Vec<SiftFeature> {
    let base_w = img.width() as usize;
    let base_h = img.height() as usize;
    if base_w < 16 || base_h < 16 || cfg.scales_per_octave == 0 || cfg.max_features == 0 {
        return Vec::new();
    }
    let s_per_oct = cfg.scales_per_octave.max(1);
    let n_gauss = s_per_oct + 3;
    let k_step = 2.0_f32.powf(1.0 / s_per_oct as f32);
    let edge_thresh = (cfg.edge_ratio + 1.0).powi(2) / cfg.edge_ratio.max(1e-4);

    // Account for assumed camera base blur sigma_n = 0.5 (1.0 after 2x bilinear upsampling).
    let (init_w, init_h, sigma_n_sq) = if cfg.upsample_2x {
        fill_upsample_2x_bilinear_f32(img.as_raw(), base_w, base_h, &mut ws.base_plane);
        (base_w * 2, base_h * 2, 1.0_f32)
    } else {
        ws.base_plane.clear();
        ws.base_plane.reserve(base_w * base_h);
        ws.base_plane
            .extend(img.as_raw().iter().map(|&v| f32::from(v) / 255.0));
        (base_w, base_h, 0.25_f32)
    };
    let init_sigma = (cfg.base_sigma * cfg.base_sigma - sigma_n_sq)
        .max(0.0)
        .sqrt();
    blur_separable_f32(
        &ws.base_plane,
        init_w,
        init_h,
        init_sigma,
        &mut ws.tmp,
        &mut ws.oct_input,
    );

    let mut cur_w = init_w;
    let mut cur_h = init_h;
    let max_oct = if cfg.octaves == 0 { 4 } else { cfg.octaves } + usize::from(cfg.upsample_2x);
    let mut features = Vec::new();
    if ws.gauss.len() < n_gauss {
        ws.gauss.resize_with(n_gauss, Vec::new);
    }
    if ws.dogs.len() < n_gauss - 1 {
        ws.dogs.resize_with(n_gauss - 1, Vec::new);
    }
    let mut oct_cands: Vec<DogCandidate> = Vec::with_capacity(512);

    for oct in 0..max_oct {
        if cur_w < 12 || cur_h < 12 {
            break;
        }
        let n_px = cur_w * cur_h;
        ws.gauss[0].clear();
        ws.gauss[0].extend_from_slice(&ws.oct_input[..n_px]);
        let mut prev_sigma = cfg.base_sigma;
        for si in 1..n_gauss {
            let target_sigma = cfg.base_sigma * k_step.powi(si as i32);
            let d_sigma = (target_sigma * target_sigma - prev_sigma * prev_sigma)
                .max(0.0)
                .sqrt();
            let (left, right) = ws.gauss.split_at_mut(si);
            blur_separable_f32(
                &left[si - 1][..n_px],
                cur_w,
                cur_h,
                d_sigma,
                &mut ws.tmp,
                &mut right[0],
            );
            prev_sigma = target_sigma;
        }

        for si in 0..(n_gauss - 1) {
            ws.dogs[si].clear();
            ws.dogs[si].extend(
                ws.gauss[si + 1][..n_px]
                    .iter()
                    .zip(&ws.gauss[si][..n_px])
                    .map(|(&a, &b)| a - b),
            );
        }

        let scale_factor = if cfg.upsample_2x {
            if oct == 0 {
                0.5
            } else {
                f64::from(1u32 << (oct - 1))
            }
        } else {
            f64::from(1u32 << oct)
        };
        let half_shift = cfg.upsample_2x && oct == 0;
        let dogs_len = n_gauss - 1;
        oct_cands.clear();
        for si in 1..=s_per_oct {
            let dm = &ws.dogs[si - 1];
            let dc = &ws.dogs[si];
            let dp = &ws.dogs[si + 1];
            for y in 2..(cur_h - 2) {
                for x in 2..(cur_w - 2) {
                    let idx = y * cur_w + x;
                    let val = dc[idx];
                    if val.abs() < cfg.contrast_threshold * 0.5 {
                        continue;
                    }
                    let mut is_max = true;
                    let mut is_min = true;
                    'nbr: for plane in [dm, dc, dp] {
                        for oy in -1_isize..=1 {
                            let row = (y as isize + oy) as usize * cur_w;
                            for ox in -1_isize..=1 {
                                let v = plane[row + (x as isize + ox) as usize];
                                if v > val {
                                    is_max = false;
                                }
                                if v < val {
                                    is_min = false;
                                }
                                if !is_max && !is_min {
                                    break 'nbr;
                                }
                            }
                        }
                    }
                    if !is_max && !is_min {
                        continue;
                    }
                    let (mut rx, mut ry, mut rs) = (x as isize, y as isize, si as isize);
                    let mut dx_hat = [0.0_f64; 3];
                    let mut refined_val = f64::from(val);
                    let mut accepted = false;
                    for iter in 0..5 {
                        if rx < 2
                            || ry < 2
                            || rx + 2 >= cur_w as isize
                            || ry + 2 >= cur_h as isize
                            || rs < 1
                            || rs + 1 >= dogs_len as isize
                        {
                            break;
                        }
                        let ru = rx as usize;
                        let ruy = ry as usize;
                        let rsu = rs as usize;
                        let p_c = &ws.dogs[rsu];
                        let p_m = &ws.dogs[rsu - 1];
                        let p_p = &ws.dogs[rsu + 1];
                        let c = f64::from(p_c[ruy * cur_w + ru]);
                        let gx =
                            0.5 * f64::from(p_c[ruy * cur_w + ru + 1] - p_c[ruy * cur_w + ru - 1]);
                        let gy = 0.5
                            * f64::from(p_c[(ruy + 1) * cur_w + ru] - p_c[(ruy - 1) * cur_w + ru]);
                        let gs = 0.5 * f64::from(p_p[ruy * cur_w + ru] - p_m[ruy * cur_w + ru]);
                        let dxx = f64::from(p_c[ruy * cur_w + ru + 1] + p_c[ruy * cur_w + ru - 1])
                            - 2.0 * c;
                        let dyy =
                            f64::from(p_c[(ruy + 1) * cur_w + ru] + p_c[(ruy - 1) * cur_w + ru])
                                - 2.0 * c;
                        let dss =
                            f64::from(p_p[ruy * cur_w + ru] + p_m[ruy * cur_w + ru]) - 2.0 * c;
                        let dxy = 0.25
                            * f64::from(
                                p_c[(ruy + 1) * cur_w + ru + 1]
                                    - p_c[(ruy + 1) * cur_w + ru - 1]
                                    - p_c[(ruy - 1) * cur_w + ru + 1]
                                    + p_c[(ruy - 1) * cur_w + ru - 1],
                            );
                        let dxs = 0.25
                            * f64::from(
                                p_p[ruy * cur_w + ru + 1]
                                    - p_p[ruy * cur_w + ru - 1]
                                    - p_m[ruy * cur_w + ru + 1]
                                    + p_m[ruy * cur_w + ru - 1],
                            );
                        let dys = 0.25
                            * f64::from(
                                p_p[(ruy + 1) * cur_w + ru]
                                    - p_p[(ruy - 1) * cur_w + ru]
                                    - p_m[(ruy + 1) * cur_w + ru]
                                    + p_m[(ruy - 1) * cur_w + ru],
                            );
                        let Some(step) = solve_3x3(
                            [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]],
                            [-gx, -gy, -gs],
                        ) else {
                            break;
                        };
                        let converged =
                            step[0].abs() < 0.5 && step[1].abs() < 0.5 && step[2].abs() < 0.5;
                        let final_clamp = iter == 4
                            && step[0].abs() <= 0.6
                            && step[1].abs() <= 0.6
                            && step[2].abs() <= 0.6;
                        if converged || final_clamp {
                            dx_hat = if converged {
                                step
                            } else {
                                [
                                    step[0].clamp(-0.5, 0.5),
                                    step[1].clamp(-0.5, 0.5),
                                    step[2].clamp(-0.5, 0.5),
                                ]
                            };
                            refined_val =
                                c + 0.5 * (gx * dx_hat[0] + gy * dx_hat[1] + gs * dx_hat[2]);
                            let det_h = dxx * dyy - dxy * dxy;
                            let tr_h = dxx + dyy;
                            if det_h > 0.0
                                && (tr_h * tr_h) < f64::from(edge_thresh) * det_h
                                && refined_val.abs() >= f64::from(cfg.contrast_threshold)
                            {
                                accepted = true;
                            }
                            break;
                        }
                        dx_hat = step;
                        refined_val = c + 0.5 * (gx * step[0] + gy * step[1] + gs * step[2]);
                        rx += step[0].round() as isize;
                        ry += step[1].round() as isize;
                        rs += step[2].round() as isize;
                    }
                    if !accepted {
                        continue;
                    }
                    let (kx, ky) = if half_shift {
                        (
                            (rx as f64 + dx_hat[0] + 0.5) * 0.5 - 0.5,
                            (ry as f64 + dx_hat[1] + 0.5) * 0.5 - 0.5,
                        )
                    } else {
                        (
                            (rx as f64 + dx_hat[0]) * scale_factor,
                            (ry as f64 + dx_hat[1]) * scale_factor,
                        )
                    };
                    if !mask.contains(kx, ky, base_w as f64, base_h as f64) {
                        continue;
                    }
                    let sigma_oct = cfg.base_sigma * k_step.powf((rs as f64 + dx_hat[2]) as f32);
                    oct_cands.push(DogCandidate {
                        rs: rs as usize,
                        sub_x: (rx as f64 + dx_hat[0]) as f32,
                        sub_y: (ry as f64 + dx_hat[1]) as f32,
                        kx,
                        ky,
                        sigma_oct,
                        score: refined_val.abs() as f32,
                    });
                }
            }
        }

        // Parallelize dominant-orientation + 128-D RootSIFT extraction across all candidates in
        // this octave (bitwise identical to sequential).
        let gauss_ref: &[Vec<f32>] = &ws.gauss;
        let cands_ref: &[DogCandidate] = &oct_cands;
        let oct_u8 = oct as u8;
        let extracted: Vec<([Option<SiftFeature>; 4], usize)> =
            moirai::map_collect_index_with::<moirai::Adaptive, _, _>(cands_ref.len(), |ci| {
                let c = cands_ref[ci];
                let g_plane = &gauss_ref[c.rs];
                let (angles, n_angles) =
                    dominant_orientations(g_plane, cur_w, cur_h, c.sub_x, c.sub_y, c.sigma_oct);
                let mut out4 = [None; 4];
                for (slot, &angle) in out4.iter_mut().zip(&angles[..n_angles]) {
                    let descriptor = rotated_root_sift_descriptor(
                        g_plane,
                        cur_w,
                        cur_h,
                        c.sub_x,
                        c.sub_y,
                        c.sigma_oct,
                        angle,
                    );
                    *slot = Some(SiftFeature {
                        keypoint: Keypoint {
                            x: c.kx,
                            y: c.ky,
                            score: c.score,
                            angle,
                            octave: oct_u8,
                        },
                        descriptor,
                    });
                }
                (out4, n_angles)
            });
        for (arr, n_ang) in extracted {
            for feat in arr.into_iter().take(n_ang).flatten() {
                features.push(feat);
            }
        }

        let (nw, nh) = if half_shift {
            downsample_avg2_f32_into(
                &ws.gauss[s_per_oct][..n_px],
                cur_w,
                cur_h,
                &mut ws.next_oct_buf,
            )
        } else {
            downsample_half_f32_into(
                &ws.gauss[s_per_oct][..n_px],
                cur_w,
                cur_h,
                &mut ws.next_oct_buf,
            )
        };
        core::mem::swap(&mut ws.oct_input, &mut ws.next_oct_buf);
        cur_w = nw;
        cur_h = nh;
    }

    features.sort_by(|a, b| {
        b.keypoint
            .score
            .total_cmp(&a.keypoint.score)
            .then_with(|| a.keypoint.x.total_cmp(&b.keypoint.x))
            .then_with(|| a.keypoint.y.total_cmp(&b.keypoint.y))
    });
    features.truncate(cfg.max_features);
    features
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod dog_sift_tests {
    use super::*;
    use crate::matcher::match_sift;
    use theia_core::FullFrame;

    fn render_textured_scene(w: u32, h: u32, angle_rad: f64) -> GrayImage {
        let mut rng = DeterministicRng::new(0x51F7_D060);
        let mut blobs = Vec::new();
        for _ in 0..32 {
            let bx = (rng.next_f64() - 0.5) * 90.0;
            let by = (rng.next_f64() - 0.5) * 90.0;
            let sigma = 2.0 + rng.next_f64() * 3.5;
            let amp = if rng.next_u64().is_multiple_of(2) {
                120.0
            } else {
                -110.0
            };
            blobs.push((bx, by, sigma, amp));
        }
        let cx = f64::from(w) * 0.5;
        let cy = f64::from(h) * 0.5;
        let (sa, ca) = angle_rad.sin_cos();
        let mut raw = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let dx = f64::from(x) - cx;
                let dy = f64::from(y) - cy;
                // Inverse rotate pixel into canonical scene coordinates.
                let sx = dx * ca + dy * sa;
                let sy = -dx * sa + dy * ca;
                let mut val = 128.0;
                for &(bx, by, sig, amp) in &blobs {
                    let r2 = (sx - bx).powi(2) + (sy - by).powi(2);
                    val += amp * (-r2 / (2.0 * sig * sig)).exp();
                }
                raw[(y * w + x) as usize] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
        GrayImage::from_raw(w, h, raw).unwrap()
    }

    #[test]
    fn dog_sift_matches_rotated_scene_and_rejects_pure_step_edge() {
        let im0 = render_textured_scene(160, 160, 0.0);
        let im1 = render_textured_scene(160, 160, 35.0_f64.to_radians());
        let cfg = DogSiftConfig {
            contrast_threshold: 0.025,
            max_features: 400,
            ..DogSiftConfig::default()
        };
        let f0 = extract_dog_sift(&im0, cfg, &FullFrame);
        let f1 = extract_dog_sift(&im1, cfg, &FullFrame);
        assert!(f0.len() >= 15, "f0={}", f0.len());
        assert!(f1.len() >= 15, "f1={}", f1.len());

        let d0: Vec<[u8; 128]> = f0.iter().map(|f| f.descriptor).collect();
        let d1: Vec<[u8; 128]> = f1.iter().map(|f| f.descriptor).collect();
        let matches = match_sift(&d0, &d1, 2500, 0.85);
        assert!(
            matches.len() >= 6,
            "expected rotation-invariant DoG SIFT matches >= 6, got {}",
            matches.len()
        );

        // Pure vertical step edge should produce zero accepted features.
        let mut edge_raw = vec![40u8; 96 * 96];
        for y in 0..96 {
            for x in 48..96 {
                edge_raw[y * 96 + x] = 220;
            }
        }
        let edge_img = GrayImage::from_raw(96, 96, edge_raw).unwrap();
        let edge_feats = extract_dog_sift(&edge_img, cfg, &FullFrame);
        assert!(
            edge_feats.is_empty(),
            "step edge should be rejected by Hessian ratio, got {}",
            edge_feats.len()
        );
    }

    #[test]
    fn dog_sift_upsample_2x_recovers_subpixel_blob_without_quarter_pixel_bias() {
        let (w, h) = (64u32, 64u32);
        let (bx, by, sigma) = (31.3_f64, 27.7_f64, 2.6_f64);
        let mut raw = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let r2 = (f64::from(x) - bx).powi(2) + (f64::from(y) - by).powi(2);
                let v = 128.0 + 110.0 * (-r2 / (2.0 * sigma * sigma)).exp();
                raw[(y * w + x) as usize] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
        let img = GrayImage::from_raw(w, h, raw).unwrap();
        for upsample_2x in [false, true] {
            let feats = extract_dog_sift(
                &img,
                DogSiftConfig {
                    octaves: 2,
                    contrast_threshold: 0.008,
                    max_features: 20,
                    upsample_2x,
                    ..DogSiftConfig::default()
                },
                &FullFrame,
            );
            let min_err = feats
                .iter()
                .map(|f| (f.keypoint.x - bx).hypot(f.keypoint.y - by))
                .fold(f64::INFINITY, f64::min);
            assert!(
                min_err < 0.1,
                "upsample_2x={upsample_2x} blob err={min_err:.4} px (n={})",
                feats.len()
            );
        }
        // Workspace reuse across upsample_2x=false and upsample_2x=true must match stateless exactly.
        let mut ws = DogSiftWorkspace::new();
        for upsample_2x in [false, true, false] {
            let cfg = DogSiftConfig {
                octaves: 2,
                contrast_threshold: 0.008,
                max_features: 20,
                upsample_2x,
                ..DogSiftConfig::default()
            };
            let a = extract_dog_sift(&img, cfg, &FullFrame);
            let b = extract_dog_sift_with_workspace(&img, cfg, &FullFrame, &mut ws);
            assert_eq!(a, b);
        }
    }
}
