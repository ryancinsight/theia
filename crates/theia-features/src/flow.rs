//! Sparse pyramidal inverse-compositional Lucas–Kanade, windowed dense LK, and Farnebäck
//! polynomial-expansion dense optical flow.
//!
//! Migrates `ritk-photogrammetry/src/features.rs` flow tracking parameterized
//! by [`theia_core::MaskPredicate`] and unified Rec. 709 luminance.

use theia_core::{GrayImage, RgbImage};
use theia_imgproc::rgb_to_gray_rec709_f32;

/// Ordered sequence of `(view_index, pixel)` observations forming a feature track.
pub type Track = Vec<(usize, [f64; 2])>;

/// Floating-point pyramid level used by inverse-compositional Lucas–Kanade.
#[derive(Clone, Debug)]
pub struct FloatPlane {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// Row-major luminance values.
    pub v: Vec<f32>,
}

impl FloatPlane {
    /// Construct from an [`RgbImage`] using unified Rec. 709 luminance.
    #[must_use]
    pub fn from_rgb_rec709(im: &RgbImage) -> Self {
        Self {
            w: im.width() as usize,
            h: im.height() as usize,
            v: rgb_to_gray_rec709_f32(im),
        }
    }

    /// Construct from a [`GrayImage`].
    #[must_use]
    pub fn from_gray(im: &GrayImage) -> Self {
        Self {
            w: im.width() as usize,
            h: im.height() as usize,
            v: im.as_raw().iter().map(|&p| f32::from(p)).collect(),
        }
    }

    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        self.v[y * self.w + x]
    }

    #[inline]
    fn interp(&self, x: f32, y: f32) -> f32 {
        let i = x as usize;
        let j = y as usize;
        let a = x - i as f32;
        let b = y - j as f32;
        (self.at(i, j) * (1.0 - a) + self.at(i + 1, j) * a) * (1.0 - b)
            + (self.at(i, j + 1) * (1.0 - a) + self.at(i + 1, j + 1) * a) * b
    }

    /// Downsample by 2× with a `[1, 2, 1]` separable binomial kernel.
    #[must_use]
    pub fn half(&self) -> Self {
        let w = self.w / 2;
        let h = self.h / 2;
        let mut v = vec![0.0_f32; w * h];
        if w == 0 || h == 0 || self.v.len() < self.w * self.h {
            return Self { w, h, v };
        }
        if w <= 2 || h <= 2 {
            for y in 0..h {
                for x in 0..w {
                    let sx = (2 * x).min(self.w - 1);
                    let sy = (2 * y).min(self.h - 1);
                    let sx1 = (sx + 1).min(self.w - 1);
                    let sy1 = (sy + 1).min(self.h - 1);
                    v[y * w + x] = 0.25
                        * (self.at(sx, sy)
                            + self.at(sx1, sy)
                            + self.at(sx, sy1)
                            + self.at(sx1, sy1));
                }
            }
            return Self { w, h, v };
        }
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let mut sum = 0.0_f32;
                for dy in 0..3 {
                    let i = (2 * y + dy - 1) * self.w + 2 * x;
                    sum += (self.v[i - 1] + self.v[i] * 2.0 + self.v[i + 1])
                        * if dy == 1 { 2.0 } else { 1.0 };
                }
                v[y * w + x] = sum / 16.0;
            }
        }
        // Replicate interior edges into the 1-px border to avoid dark zero-border gradients.
        if w >= 2 && h >= 2 {
            for y in 1..h.saturating_sub(1) {
                v[y * w] = v[y * w + 1];
                v[y * w + w - 1] = v[y * w + w - 2];
            }
            for x in 0..w {
                v[x] = v[w + x];
                v[(h - 1) * w + x] = v[(h - 2) * w + x];
            }
        }
        Self { w, h, v }
    }

    /// Build a `levels`-deep pyramid from this base plane.
    #[must_use]
    pub fn build_pyramid(self, levels: usize) -> Vec<Self> {
        let mut pyr = Vec::with_capacity(levels.min(64));
        if levels == 0 {
            return pyr;
        }
        pyr.push(self);
        for _ in 1..levels {
            let Some(prev) = pyr.last() else { break };
            if prev.w < 16 || prev.h < 16 {
                break;
            }
            pyr.push(prev.half());
        }
        pyr
    }
}

/// Inverse-compositional pyramidal Lucas–Kanade tracker (zero-mean exposure invariant).
#[must_use]
pub fn calc_optical_flow_pyr_lk(
    prev_pyr: &[FloatPlane],
    next_pyr: &[FloatPlane],
    pt: [f64; 2],
    seed: [f64; 2],
) -> Option<[f64; 2]> {
    let max_level = prev_pyr.len().min(next_pyr.len()).checked_sub(1)?.min(31);
    let mut q = seed;
    for l in (0..=max_level).rev() {
        let (src, dst) = (&prev_pyr[l], &next_pyr[l]);
        if src.v.len() < src.w * src.h || dst.v.len() < dst.w * dst.h {
            return None;
        }
        let s = f64::from(1u32 << l);
        let (x, y) = ((pt[0] / s) as f32, (pt[1] / s) as f32);
        let (mut u, mut v) = ((q[0] / s) as f32, (q[1] / s) as f32);
        let inside_src = |px: f32, py: f32| {
            px >= 7.0 && py >= 7.0 && px < src.w as f32 - 8.0 && py < src.h as f32 - 8.0
        };
        let inside_dst = |px: f32, py: f32| {
            px >= 7.0 && py >= 7.0 && px < dst.w as f32 - 8.0 && py < dst.h as f32 - 8.0
        };
        if !inside_src(x, y) || !inside_dst(u, v) {
            if l == 0 {
                return None;
            }
            continue;
        }
        let mut buf = [[0.0_f32; 3]; 121];
        let (mut sx, mut sy, mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (k, r) in buf.iter_mut().enumerate() {
            let i = x + (k % 11) as f32 - 5.0;
            let j = y + (k / 11) as f32 - 5.0;
            let gx = (src.interp(i + 1.0, j) - src.interp(i - 1.0, j)) * 0.5;
            let gy = (src.interp(i, j + 1.0) - src.interp(i, j - 1.0)) * 0.5;
            *r = [src.interp(i, j), gx, gy];
            sx += gx;
            sy += gy;
            xx += gx * gx;
            yy += gy * gy;
            xy += gx * gy;
        }
        xx -= sx * sx / 121.0;
        yy -= sy * sy / 121.0;
        xy -= sx * sy / 121.0;
        let det = xx * yy - xy * xy;
        if !det.is_finite() || det < 3.0 * (xx + yy) + 0.1 {
            if l == 0 {
                return None;
            }
            continue;
        }
        let mut last_err = 0.0_f32;
        let mut last_total = 0.0_f32;
        for _ in 0..12 {
            if !inside_dst(u, v) {
                return None;
            }
            let (mut dx, mut dy, mut total, mut err) = (0.0, 0.0, 0.0, 0.0);
            for (k, &[z, gx, gy]) in buf.iter().enumerate() {
                let val = z - dst.interp(u + (k % 11) as f32 - 5.0, v + (k / 11) as f32 - 5.0);
                dx += gx * val;
                dy += gy * val;
                total += val;
                err += val * val;
            }
            last_err = err;
            last_total = total;
            dx -= sx * total / 121.0;
            dy -= sy * total / 121.0;
            let du = (yy * dx - xy * dy) / det;
            let dv = (xx * dy - xy * dx) / det;
            let step2 = du * du + dv * dv;
            if !step2.is_finite() || step2 > 36.0 {
                return None;
            }
            u += du;
            v += dv;
            if step2 < 0.0025 {
                break;
            }
        }
        if !u.is_finite() || !v.is_finite() || !inside_dst(u, v) {
            return None;
        }
        let (final_err, final_total) = if l == 0 {
            let (mut total, mut err) = (0.0_f32, 0.0_f32);
            for (k, &[z, _, _]) in buf.iter().enumerate() {
                let val = z - dst.interp(u + (k % 11) as f32 - 5.0, v + (k / 11) as f32 - 5.0);
                total += val;
                err += val * val;
            }
            (err, total)
        } else {
            (last_err, last_total)
        };
        let resid = final_err - final_total * final_total / 121.0;
        if l == 0 && (!resid.is_finite() || resid > 121.0 * 81.0) {
            return None;
        }
        q = [f64::from(u) * s, f64::from(v) * s];
    }
    Some(q)
}

/// Windowed dense Lucas–Kanade optical flow `(u, v)` per pixel.
#[must_use]
pub fn dense_optical_flow_lk(
    prev: &GrayImage,
    next: &GrayImage,
    window_radius: isize,
) -> Vec<[f32; 2]> {
    let w = prev.width() as usize;
    let h = prev.height() as usize;
    if prev.dimensions() != next.dimensions() || w == 0 || h == 0 || window_radius < 0 {
        return vec![[0.0_f32; 2]; w * h];
    }
    let p0: Vec<f32> = prev.as_raw().iter().map(|&v| f32::from(v)).collect();
    let p1: Vec<f32> = next.as_raw().iter().map(|&v| f32::from(v)).collect();
    let mut flow = vec![[0.0_f32; 2]; w * h];
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let (mut xx, mut yy, mut xy, mut xt, mut yt) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for dy in -window_radius..=window_radius {
                let yy_i = (y as isize + dy).clamp(1, (h as isize) - 2) as usize;
                for dx in -window_radius..=window_radius {
                    let xx_i = (x as isize + dx).clamp(1, (w as isize) - 2) as usize;
                    let idx = yy_i * w + xx_i;
                    let ix = (p0[idx + 1] - p0[idx - 1]) * 0.5;
                    let iy = (p0[idx + w] - p0[idx - w]) * 0.5;
                    let it = p1[idx] - p0[idx];
                    xx += ix * ix;
                    yy += iy * iy;
                    xy += ix * iy;
                    xt += ix * it;
                    yt += iy * it;
                }
            }
            let det = xx * yy - xy * xy;
            let trace = xx + yy;
            let disc = ((xx - yy) * (xx - yy) + 4.0 * xy * xy).max(0.0).sqrt();
            let min_eig = 0.5 * (trace - disc);
            if det > 1.0 && min_eig > 1e-3 * trace + 1.0 {
                let u = (-yy * xt + xy * yt) / det;
                let v = (xy * xt - xx * yt) / det;
                flow[y * w + x] = [u.clamp(-20.0, 20.0), v.clamp(-20.0, 20.0)];
            }
        }
    }
    flow
}

/// Configuration for pyramidal Farnebäck dense optical flow (`cv2.calcOpticalFlowFarneback` equivalent).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarnebackConfig {
    /// Number of Gaussian pyramid levels (including the base level, `>= 1`).
    pub levels: usize,
    /// Averaging window diameter in pixels (odd `>= 3`, e.g., `15`).
    pub winsize: usize,
    /// Displacement refinement iterations per pyramid level (`>= 1`).
    pub iterations: usize,
    /// Polynomial expansion neighborhood half-width (`5` or `7`).
    pub poly_n: usize,
    /// Standard deviation of the Gaussian used for polynomial expansion (`1.1` for `poly_n=5`).
    pub poly_sigma: f32,
}

impl Default for FarnebackConfig {
    fn default() -> Self {
        Self {
            levels: 3,
            winsize: 15,
            iterations: 3,
            poly_n: 5,
            poly_sigma: 1.1,
        }
    }
}

/// Separable quadratic polynomial expansion `f(x, y) ~ r0 + r1 x + r2 y + r3 x^2 + r4 y^2 + r5 x y`.
///
/// Returns `[r1, r2, r3, r4, r5]` per pixel using exact Gaussian-weighted orthogonal moments.
#[allow(clippy::too_many_lines)]
fn farneback_poly_expand(plane: &FloatPlane, poly_n: usize, poly_sigma: f32) -> Vec<[f32; 5]> {
    let (w, h) = (plane.w, plane.h);
    let Some(len) = w.checked_mul(h) else {
        return Vec::new();
    };
    if w == 0 || h == 0 || plane.v.len() < len {
        return Vec::new();
    }
    let n = poly_n.clamp(2, 11);
    let sigma = if poly_sigma.is_finite() && poly_sigma > 0.1 {
        poly_sigma
    } else {
        1.1
    };
    let klen = 2 * n + 1;
    let mut g = [0.0_f32; 23];
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut sum_g = 0.0_f32;
    for (idx, val) in g[..klen].iter_mut().enumerate() {
        let k = (idx as isize - n as isize) as f32;
        let wt = (-k * k * inv_2s2).exp();
        *val = wt;
        sum_g += wt;
    }
    let inv_sum = 1.0 / sum_g;
    for val in &mut g[..klen] {
        *val *= inv_sum;
    }
    let mut xg = [0.0_f32; 23];
    let mut xxg = [0.0_f32; 23];
    let mut g2 = 0.0_f32;
    let mut g4 = 0.0_f32;
    for idx in 0..klen {
        let k = (idx as isize - n as isize) as f32;
        let k2 = k * k;
        xg[idx] = k * g[idx];
        xxg[idx] = k2 * g[idx];
        g2 += k2 * g[idx];
        g4 += k2 * k2 * g[idx];
    }
    let inv_g2 = 1.0 / g2.max(1e-6);
    let inv_g2_sq = inv_g2 * inv_g2;
    let inv_g4_sub = 1.0 / (g4 - g2 * g2).max(1e-6);

    // Horizontal separable pass: h0 = g*f, h1 = xg*f, h2 = xxg*f.
    let mut h0 = vec![0.0_f32; len];
    let mut h1 = vec![0.0_f32; len];
    let mut h2 = vec![0.0_f32; len];
    let w_max = (w as isize) - 1;
    let h_max = (h as isize) - 1;
    let ni = n as isize;
    let x_start = n.min(w);
    let x_end = w.saturating_sub(n);
    for y in 0..h {
        let row = y * w;
        let src_row = &plane.v[row..row + w];
        for x in 0..x_start {
            let (mut s0, mut s1, mut s2) = (0.0_f32, 0.0_f32, 0.0_f32);
            for k in -ni..=ni {
                let xx = (x as isize + k).clamp(0, w_max) as usize;
                let pix = src_row[xx];
                let ki = (k + ni) as usize;
                s0 += g[ki] * pix;
                s1 += xg[ki] * pix;
                s2 += xxg[ki] * pix;
            }
            h0[row + x] = s0;
            h1[row + x] = s1;
            h2[row + x] = s2;
        }
        if x_start < x_end {
            for x in x_start..x_end {
                let (mut s0, mut s1, mut s2) = (0.0_f32, 0.0_f32, 0.0_f32);
                let base = x - n;
                for ki in 0..klen {
                    let pix = src_row[base + ki];
                    s0 += g[ki] * pix;
                    s1 += xg[ki] * pix;
                    s2 += xxg[ki] * pix;
                }
                h0[row + x] = s0;
                h1[row + x] = s1;
                h2[row + x] = s2;
            }
        }
        for x in x_end.max(x_start)..w {
            let (mut s0, mut s1, mut s2) = (0.0_f32, 0.0_f32, 0.0_f32);
            for k in -ni..=ni {
                let xx = (x as isize + k).clamp(0, w_max) as usize;
                let pix = src_row[xx];
                let ki = (k + ni) as usize;
                s0 += g[ki] * pix;
                s1 += xg[ki] * pix;
                s2 += xxg[ki] * pix;
            }
            h0[row + x] = s0;
            h1[row + x] = s1;
            h2[row + x] = s2;
        }
    }

    // Vertical separable pass -> exact local quadratic coefficients [r1, r2, r3, r4, r5].
    let mut out = vec![[0.0_f32; 5]; len];
    let y_start = n.min(h);
    let y_end = h.saturating_sub(n);
    for y in 0..h {
        let row = y * w;
        if y >= y_start && y < y_end {
            for x in 0..w {
                let (mut m00, mut m10, mut m20) = (0.0_f32, 0.0_f32, 0.0_f32);
                let (mut m01, mut m11, mut m02) = (0.0_f32, 0.0_f32, 0.0_f32);
                let base_y = y - n;
                for ki in 0..klen {
                    let idx = (base_y + ki) * w + x;
                    let gk = g[ki];
                    let xgk = xg[ki];
                    let xxgk = xxg[ki];
                    m00 += gk * h0[idx];
                    m10 += gk * h1[idx];
                    m20 += gk * h2[idx];
                    m01 += xgk * h0[idx];
                    m11 += xgk * h1[idx];
                    m02 += xxgk * h0[idx];
                }
                out[row + x] = [
                    m10 * inv_g2,
                    m01 * inv_g2,
                    (m20 - g2 * m00) * inv_g4_sub,
                    (m02 - g2 * m00) * inv_g4_sub,
                    m11 * inv_g2_sq,
                ];
            }
        } else {
            for x in 0..w {
                let (mut m00, mut m10, mut m20) = (0.0_f32, 0.0_f32, 0.0_f32);
                let (mut m01, mut m11, mut m02) = (0.0_f32, 0.0_f32, 0.0_f32);
                for k in -ni..=ni {
                    let yy = (y as isize + k).clamp(0, h_max) as usize;
                    let idx = yy * w + x;
                    let ki = (k + ni) as usize;
                    let gk = g[ki];
                    let xgk = xg[ki];
                    let xxgk = xxg[ki];
                    m00 += gk * h0[idx];
                    m10 += gk * h1[idx];
                    m20 += gk * h2[idx];
                    m01 += xgk * h0[idx];
                    m11 += xgk * h1[idx];
                    m02 += xxgk * h0[idx];
                }
                out[row + x] = [
                    m10 * inv_g2,
                    m01 * inv_g2,
                    (m20 - g2 * m00) * inv_g4_sub,
                    (m02 - g2 * m00) * inv_g4_sub,
                    m11 * inv_g2_sq,
                ];
            }
        }
    }
    out
}

/// Bilinearly sample a 5-channel polynomial field with clamped border coordinates.
#[inline]
fn sample_poly5(poly: &[[f32; 5]], w: usize, h: usize, x: f32, y: f32) -> [f32; 5] {
    let xc = x.clamp(0.0, (w - 1) as f32);
    let yc = y.clamp(0.0, (h - 1) as f32);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = xc - x0 as f32;
    let fy = yc - y0 as f32;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let p00 = poly[y0 * w + x0];
    let p10 = poly[y0 * w + x1];
    let p01 = poly[y1 * w + x0];
    let p11 = poly[y1 * w + x1];
    core::array::from_fn(|c| w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c])
}

/// Separable Gaussian blur over a 5-channel per-pixel tensor field `[g00, g01, g11, h0, h1]`.
fn smooth_tensor5(src: &[[f32; 5]], w: usize, h: usize, winsize: usize) -> Vec<[f32; 5]> {
    let radius = (winsize.max(3) / 2).min(31);
    let sigma = (winsize as f32 * 0.15).max(0.8);
    let klen = 2 * radius + 1;
    let mut kern = vec![0.0_f32; klen];
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut ksum = 0.0_f32;
    for (idx, v) in kern.iter_mut().enumerate() {
        let d = (idx as isize - radius as isize) as f32;
        let wt = (-d * d * inv_2s2).exp();
        *v = wt;
        ksum += wt;
    }
    let inv_ksum = 1.0 / ksum;
    for v in &mut kern {
        *v *= inv_ksum;
    }
    let ri = radius as isize;
    let w_max = (w as isize) - 1;
    let h_max = (h as isize) - 1;

    let mut tmp = vec![[0.0_f32; 5]; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 5];
            for k in -ri..=ri {
                let xx = (x as isize + k).clamp(0, w_max) as usize;
                let wt = kern[(k + ri) as usize];
                let p = src[row + xx];
                for c in 0..5 {
                    acc[c] += wt * p[c];
                }
            }
            tmp[row + x] = acc;
        }
    }
    let mut dst = vec![[0.0_f32; 5]; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 5];
            for k in -ri..=ri {
                let yy = (y as isize + k).clamp(0, h_max) as usize;
                let wt = kern[(k + ri) as usize];
                let p = tmp[yy * w + x];
                for c in 0..5 {
                    acc[c] += wt * p[c];
                }
            }
            dst[row + x] = acc;
        }
    }
    dst
}

/// Bilinearly upsample a 2-D flow field from `(cw, ch)` to `(fw, fh)` scaling displacements.
fn upsample_flow(src: &[[f32; 2]], cw: usize, ch: usize, fw: usize, fh: usize) -> Vec<[f32; 2]> {
    let sx = fw as f32 / cw as f32;
    let sy = fh as f32 / ch as f32;
    let mut out = vec![[0.0_f32; 2]; fw * fh];
    for y in 0..fh {
        let fy_src = ((y as f32 + 0.5) / sy - 0.5).clamp(0.0, (ch - 1) as f32);
        let y0 = fy_src.floor() as usize;
        let y1 = (y0 + 1).min(ch - 1);
        let wy = fy_src - y0 as f32;
        for x in 0..fw {
            let fx_src = ((x as f32 + 0.5) / sx - 0.5).clamp(0.0, (cw - 1) as f32);
            let x0 = fx_src.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let wx = fx_src - x0 as f32;
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;
            let f00 = src[y0 * cw + x0];
            let f10 = src[y0 * cw + x1];
            let f01 = src[y1 * cw + x0];
            let f11 = src[y1 * cw + x1];
            let u = (w00 * f00[0] + w10 * f10[0] + w01 * f01[0] + w11 * f11[0]) * sx;
            let v = (w00 * f00[1] + w10 * f10[1] + w01 * f01[1] + w11 * f11[1]) * sy;
            out[y * fw + x] = [u, v];
        }
    }
    out
}

/// Pyramidal Gunner Farnebäck (2003) polynomial-expansion dense optical flow `(u, v)` per pixel.
///
/// Estimates dense subpixel motion between `prev` and `next` (`cv2.calcOpticalFlowFarneback`
/// equivalent). Returns `w * h` displacement vectors `[dx, dy]` mapping `prev(x, y)` to
/// `next(x + dx, y + dy)`.
#[must_use]
pub fn calc_optical_flow_farneback(
    prev: &GrayImage,
    next: &GrayImage,
    cfg: FarnebackConfig,
) -> Vec<[f32; 2]> {
    let w = prev.width() as usize;
    let h = prev.height() as usize;
    if prev.dimensions() != next.dimensions() || w == 0 || h == 0 {
        return vec![[0.0_f32; 2]; w * h];
    }
    if w < 4 || h < 4 {
        return vec![[0.0_f32; 2]; w * h];
    }
    let levels = cfg.levels.clamp(1, 8);
    let iterations = cfg.iterations.max(1);
    let winsize = cfg.winsize.max(3) | 1;
    let pyr0 = FloatPlane::from_gray(prev).build_pyramid(levels);
    let pyr1 = FloatPlane::from_gray(next).build_pyramid(levels);
    let n_levels = pyr0.len().min(pyr1.len());
    let mut flow: Vec<[f32; 2]> = Vec::new();
    let mut prev_dims = (0usize, 0usize);

    for l in (0..n_levels).rev() {
        let p0 = &pyr0[l];
        let p1 = &pyr1[l];
        let (lw, lh) = (p0.w, p0.h);
        if flow.is_empty() {
            flow = vec![[0.0_f32; 2]; lw * lh];
        } else {
            flow = upsample_flow(&flow, prev_dims.0, prev_dims.1, lw, lh);
        }
        prev_dims = (lw, lh);

        let poly0 = farneback_poly_expand(p0, cfg.poly_n, cfg.poly_sigma);
        let poly1 = farneback_poly_expand(p1, cfg.poly_n, cfg.poly_sigma);
        let max_disp = (lw.max(lh) as f32) * 0.5;
        let mut mat = vec![[0.0_f32; 5]; lw * lh];

        for _ in 0..iterations {
            for y in 0..lh {
                let row = y * lw;
                for x in 0..lw {
                    let [u, v] = flow[row + x];
                    let sx = x as f32 + u;
                    let sy = y as f32 + v;
                    let q0 = poly0[row + x];
                    let in_bounds =
                        sx >= 0.0 && sy >= 0.0 && sx <= (lw - 1) as f32 && sy <= (lh - 1) as f32;
                    let (a00, a01, a11, dx, dy, wt) = if in_bounds {
                        let q1 = sample_poly5(&poly1, lw, lh, sx, sy);
                        let a00 = 0.5 * (q0[2] + q1[2]);
                        let a11 = 0.5 * (q0[3] + q1[3]);
                        let a01 = 0.25 * (q0[4] + q1[4]);
                        let dx = -0.5 * (q1[0] - q0[0]) + a00 * u + a01 * v;
                        let dy = -0.5 * (q1[1] - q0[1]) + a01 * u + a11 * v;
                        // Gently attenuate samples very close to frame edges.
                        let border_x = x.min(lw - 1 - x);
                        let border_y = y.min(lh - 1 - y);
                        let b = border_x.min(border_y);
                        let wt = if b < 5 { 0.2 * (b as f32 + 1.0) } else { 1.0 };
                        (a00, a01, a11, dx, dy, wt)
                    } else {
                        let a00 = q0[2];
                        let a11 = q0[3];
                        let a01 = 0.5 * q0[4];
                        (a00, a01, a11, a00 * u + a01 * v, a01 * u + a11 * v, 0.2)
                    };
                    let g00 = (a00 * a00 + a01 * a01) * wt;
                    let g01 = a01 * (a00 + a11) * wt;
                    let g11 = (a01 * a01 + a11 * a11) * wt;
                    let h0 = (a00 * dx + a01 * dy) * wt;
                    let h1 = (a01 * dx + a11 * dy) * wt;
                    mat[row + x] = [g00, g01, g11, h0, h1];
                }
            }
            let smoothed = smooth_tensor5(&mat, lw, lh, winsize);
            for (dst, &[g00, g01, g11, h0, h1]) in flow.iter_mut().zip(smoothed.iter()) {
                let reg = 1e-4_f32;
                let a = g00 + reg;
                let c = g11 + reg;
                let det = a * c - g01 * g01;
                if det.is_finite() && det > 1e-8 {
                    let u = (c * h0 - g01 * h1) / det;
                    let v = (a * h1 - g01 * h0) / det;
                    if u.is_finite() && v.is_finite() {
                        *dst = [u.clamp(-max_disp, max_disp), v.clamp(-max_disp, max_disp)];
                    }
                }
            }
        }
    }
    flow
}

/// Configuration for Dense Inverse Search (`DIS`, Kroeger et al., ECCV 2016) dense optical flow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisConfig {
    /// Square patch side length in pixels (`>= 4`, default `8`).
    pub patch_size: usize,
    /// Stride between adjacent grid patches (`>= 1`, `<= patch_size`, default `4`).
    pub patch_stride: usize,
    /// Number of inverse-compositional gradient-descent iterations per patch (default `12`).
    pub gradient_descent_iterations: usize,
    /// Finest pyramid level to refine (`0` = full resolution, default `0`).
    pub finest_scale: usize,
    /// Number of Charbonnier variational smoothing iterations per level (`0` disables, default `3`).
    pub variational_refinement_iterations: usize,
    /// Variational smoothness weight `alpha` (default `20.0`).
    pub variational_alpha: f32,
    /// Variational data-fidelity weight `delta` (default `5.0`).
    pub variational_delta: f32,
    /// Subtract local patch mean for illumination-invariant matching (default `true`).
    pub use_mean_normalization: bool,
}

impl Default for DisConfig {
    fn default() -> Self {
        Self {
            patch_size: 8,
            patch_stride: 4,
            gradient_descent_iterations: 12,
            finest_scale: 0,
            variational_refinement_iterations: 3,
            variational_alpha: 20.0,
            variational_delta: 5.0,
            use_mean_normalization: true,
        }
    }
}

#[inline]
fn sample_clamped_bilinear(plane: &FloatPlane, x: f32, y: f32) -> f32 {
    if plane.w == 0 || plane.h == 0 {
        return 0.0;
    }
    let max_x = (plane.w - 1) as f32;
    let max_y = (plane.h - 1) as f32;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);
    let x0 = (cx.floor() as usize).min(plane.w - 1);
    let y0 = (cy.floor() as usize).min(plane.h - 1);
    let x1 = (x0 + 1).min(plane.w - 1);
    let y1 = (y0 + 1).min(plane.h - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let p00 = plane.v[y0 * plane.w + x0];
    let p10 = plane.v[y0 * plane.w + x1];
    let p01 = plane.v[y1 * plane.w + x0];
    let p11 = plane.v[y1 * plane.w + x1];
    (p00 * (1.0 - fx) + p10 * fx) * (1.0 - fy) + (p01 * (1.0 - fx) + p11 * fx) * fy
}

fn upsample_flow_2x(
    flow: &[[f32; 2]],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<[f32; 2]> {
    let mut out = vec![[0.0_f32; 2]; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    let u_gain = dw as f32 / sw as f32;
    let v_gain = dh as f32 / sh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let f00 = flow[y0 * sw + x0];
            let f10 = flow[y0 * sw + x1];
            let f01 = flow[y1 * sw + x0];
            let f11 = flow[y1 * sw + x1];
            let u = (f00[0] * (1.0 - wx) + f10[0] * wx) * (1.0 - wy)
                + (f01[0] * (1.0 - wx) + f11[0] * wx) * wy;
            let v = (f00[1] * (1.0 - wx) + f10[1] * wx) * (1.0 - wy)
                + (f01[1] * (1.0 - wx) + f11[1] * wx) * wy;
            out[y * dw + x] = [u * u_gain, v * v_gain];
        }
    }
    out
}

/// Coarse-to-fine Dense Inverse Search (`DIS`, Kroeger et al., ECCV 2016) optical flow.
///
/// Combines inverse-compositional patch search on a strided grid, inverse-residual weighted
/// spatial densification, and optional Charbonnier variational refinement. Returns row-major
/// `[u, v]` per-pixel displacement vectors mapping `prev(x, y)` to `next(x + u, y + v)`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn calc_optical_flow_dis(prev: &GrayImage, next: &GrayImage, cfg: DisConfig) -> Vec<[f32; 2]> {
    let w = prev.width() as usize;
    let h = prev.height() as usize;
    if w == 0
        || h == 0
        || next.width() != prev.width()
        || next.height() != prev.height()
        || cfg.patch_size < 4
        || cfg.patch_stride == 0
    {
        return vec![[0.0_f32; 2]; w * h];
    }
    let patch_size = cfg.patch_size;
    let stride = cfg.patch_stride.min(patch_size).max(1);
    let max_levels = {
        let mut lv = 1usize;
        let mut cw = w;
        let mut ch = h;
        while lv < 6 && cw / 2 >= patch_size + 2 && ch / 2 >= patch_size + 2 {
            cw /= 2;
            ch /= 2;
            lv += 1;
        }
        lv
    };
    let prev_pyr = FloatPlane::from_gray(prev).build_pyramid(max_levels);
    let next_pyr = FloatPlane::from_gray(next).build_pyramid(max_levels);
    let num_levels = prev_pyr.len().min(next_pyr.len());
    if num_levels == 0 {
        return vec![[0.0_f32; 2]; w * h];
    }
    let finest = cfg.finest_scale.min(num_levels - 1);

    let mut flow = vec![[0.0_f32; 2]; prev_pyr[num_levels - 1].w * prev_pyr[num_levels - 1].h];
    let mut prev_w = prev_pyr[num_levels - 1].w;
    let mut prev_h = prev_pyr[num_levels - 1].h;

    let patch_area = (patch_size * patch_size) as f32;
    let mut tmpl = vec![0.0_f32; patch_size * patch_size];
    let mut g_x = vec![0.0_f32; patch_size * patch_size];
    let mut g_y = vec![0.0_f32; patch_size * patch_size];
    let mut warped = vec![0.0_f32; patch_size * patch_size];

    for lvl in (finest..num_levels).rev() {
        let p_img = &prev_pyr[lvl];
        let n_img = &next_pyr[lvl];
        let lw = p_img.w;
        let lh = p_img.h;
        if lvl < num_levels - 1 {
            flow = upsample_flow_2x(&flow, prev_w, prev_h, lw, lh);
        }
        prev_w = lw;
        prev_h = lh;
        if lw < patch_size || lh < patch_size {
            continue;
        }

        // Precompute central spatial gradients on `p_img`.
        let mut ix = vec![0.0_f32; lw * lh];
        let mut iy = vec![0.0_f32; lw * lh];
        for y in 0..lh {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(lh - 1);
            let dy_inv = if yp > ym { 1.0 / (yp - ym) as f32 } else { 0.0 };
            for x in 0..lw {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(lw - 1);
                let dx_inv = if xp > xm { 1.0 / (xp - xm) as f32 } else { 0.0 };
                ix[y * lw + x] = (p_img.v[y * lw + xp] - p_img.v[y * lw + xm]) * dx_inv;
                iy[y * lw + x] = (p_img.v[yp * lw + x] - p_img.v[ym * lw + x]) * dy_inv;
            }
        }

        // Build patch origins covering the entire level including right/bottom edges.
        let mut xs = Vec::new();
        let mut x0 = 0usize;
        while x0 + patch_size < lw {
            xs.push(x0);
            x0 += stride;
        }
        xs.push(lw - patch_size);

        let mut ys = Vec::new();
        let mut y0 = 0usize;
        while y0 + patch_size < lh {
            ys.push(y0);
            y0 += stride;
        }
        ys.push(lh - patch_size);

        // Accumulation buffers for inverse-residual spatial densification.
        let mut sum_u = vec![0.0_f32; lw * lh];
        let mut sum_v = vec![0.0_f32; lw * lh];
        let mut sum_w = vec![0.0_f32; lw * lh];

        let max_step = patch_size as f32;
        for &py in &ys {
            for &px in &xs {
                let mut mean_t = 0.0_f32;
                let mut hxx = 1e-4_f32;
                let mut hxy = 0.0_f32;
                let mut hyy = 1e-4_f32;
                for dy in 0..patch_size {
                    let row = (py + dy) * lw + px;
                    let prow = dy * patch_size;
                    for dx in 0..patch_size {
                        let t = p_img.v[row + dx];
                        let gx = ix[row + dx];
                        let gy = iy[row + dx];
                        tmpl[prow + dx] = t;
                        g_x[prow + dx] = gx;
                        g_y[prow + dx] = gy;
                        mean_t += t;
                        hxx += gx * gx;
                        hxy += gx * gy;
                        hyy += gy * gy;
                    }
                }
                if cfg.use_mean_normalization {
                    mean_t /= patch_area;
                    for v in &mut tmpl {
                        *v -= mean_t;
                    }
                }
                let det = hxx * hyy - hxy * hxy;
                let cx = px + patch_size / 2;
                let cy = py + patch_size / 2;
                let [init_u, init_v] = flow[cy * lw + cx];
                let mut u = init_u;
                let mut v = init_v;

                if det > 1e-3 && cfg.gradient_descent_iterations > 0 {
                    let inv_det = 1.0 / det;
                    let ihxx = hyy * inv_det;
                    let ihxy = -hxy * inv_det;
                    let ihyy = hxx * inv_det;

                    let eval_patch_ssd = |cu: f32, cv: f32, buf: &mut [f32]| -> f32 {
                        let mut mean_w = 0.0_f32;
                        for dy in 0..patch_size {
                            let prow = dy * patch_size;
                            let sy = (py + dy) as f32 + cv;
                            for dx in 0..patch_size {
                                let sx = (px + dx) as f32 + cu;
                                let val = sample_clamped_bilinear(n_img, sx, sy);
                                buf[prow + dx] = val;
                                mean_w += val;
                            }
                        }
                        if cfg.use_mean_normalization {
                            mean_w /= patch_area;
                        } else {
                            mean_w = 0.0;
                        }
                        let mut ssd = 0.0_f32;
                        for k in 0..buf.len() {
                            let diff = (buf[k] - mean_w) - tmpl[k];
                            buf[k] = diff;
                            ssd += diff * diff;
                        }
                        ssd
                    };

                    let mut best_ssd = eval_patch_ssd(u, v, &mut warped);
                    let mut best_uv = [u, v];
                    // Also check zero flow if coarse initialization drifted badly.
                    if init_u.abs() > 1.0 || init_v.abs() > 1.0 {
                        let z_ssd = eval_patch_ssd(0.0, 0.0, &mut warped);
                        if z_ssd < best_ssd {
                            best_ssd = z_ssd;
                            best_uv = [0.0, 0.0];
                            u = 0.0;
                            v = 0.0;
                        }
                    }

                    for _ in 0..cfg.gradient_descent_iterations {
                        let ssd = eval_patch_ssd(u, v, &mut warped);
                        if ssd < best_ssd {
                            best_ssd = ssd;
                            best_uv = [u, v];
                        }
                        let mut bx = 0.0_f32;
                        let mut by = 0.0_f32;
                        for k in 0..warped.len() {
                            let d = warped[k];
                            bx += g_x[k] * d;
                            by += g_y[k] * d;
                        }
                        let du = -(ihxx * bx + ihxy * by);
                        let dv = -(ihxy * bx + ihyy * by);
                        if !du.is_finite() || !dv.is_finite() {
                            break;
                        }
                        let step_norm = du.hypot(dv);
                        let (sdu, sdv) = if step_norm > max_step {
                            let s = max_step / step_norm;
                            (du * s, dv * s)
                        } else {
                            (du, dv)
                        };
                        u = (u + sdu).clamp(-(lw as f32), lw as f32);
                        v = (v + sdv).clamp(-(lh as f32), lh as f32);
                        if sdu * sdu + sdv * sdv < 1e-4 {
                            let final_ssd = eval_patch_ssd(u, v, &mut warped);
                            if final_ssd < best_ssd {
                                best_uv = [u, v];
                            }
                            break;
                        }
                    }
                    u = best_uv[0];
                    v = best_uv[1];
                }

                // Inverse-residual weighted spatial densification (Kroeger et al., Eq. 3).
                for dy in 0..patch_size {
                    let y = py + dy;
                    let row = y * lw;
                    for dx in 0..patch_size {
                        let x = px + dx;
                        let diff = (sample_clamped_bilinear(n_img, x as f32 + u, y as f32 + v)
                            - p_img.v[row + x])
                            .abs();
                        let weight = 1.0 / diff.max(1.0);
                        sum_u[row + x] += weight * u;
                        sum_v[row + x] += weight * v;
                        sum_w[row + x] += weight;
                    }
                }
            }
        }

        for i in 0..(lw * lh) {
            if sum_w[i] > 1e-6 {
                flow[i] = [sum_u[i] / sum_w[i], sum_v[i] / sum_w[i]];
            }
        }

        // Optional Charbonnier variational refinement (smooths patch borders while keeping edges).
        if cfg.variational_refinement_iterations > 0
            && cfg.variational_alpha >= 0.0
            && cfg.variational_delta >= 0.0
        {
            let alpha = cfg.variational_alpha;
            let delta = cfg.variational_delta;
            let eps2 = 1e-3_f32;
            let mut next_flow = flow.clone();
            for _ in 0..cfg.variational_refinement_iterations {
                for y in 1..lh.saturating_sub(1) {
                    let row = y * lw;
                    for x in 1..lw.saturating_sub(1) {
                        let idx = row + x;
                        let [u0, v0] = flow[idx];
                        let w_val = sample_clamped_bilinear(n_img, x as f32 + u0, y as f32 + v0);
                        let gx = 0.5
                            * (sample_clamped_bilinear(n_img, x as f32 + u0 + 1.0, y as f32 + v0)
                                - sample_clamped_bilinear(
                                    n_img,
                                    x as f32 + u0 - 1.0,
                                    y as f32 + v0,
                                ));
                        let gy = 0.5
                            * (sample_clamped_bilinear(n_img, x as f32 + u0, y as f32 + v0 + 1.0)
                                - sample_clamped_bilinear(
                                    n_img,
                                    x as f32 + u0,
                                    y as f32 + v0 - 1.0,
                                ));
                        let it = w_val - p_img.v[idx];
                        let psi_d = delta / (it * it + eps2).sqrt();

                        // 4-neighbor Charbonnier smoothness terms.
                        let mut smooth_w = 0.0_f32;
                        let mut smooth_u = 0.0_f32;
                        let mut smooth_v = 0.0_f32;
                        for nb in [idx - 1, idx + 1, idx - lw, idx + lw] {
                            let [un, vn] = flow[nb];
                            let du = un - u0;
                            let dv = vn - v0;
                            let sw = alpha / (du * du + dv * dv + eps2).sqrt();
                            smooth_w += sw;
                            smooth_u += sw * un;
                            smooth_v += sw * vn;
                        }
                        let a11 = smooth_w + psi_d * gx * gx;
                        let a12 = psi_d * gx * gy;
                        let a22 = smooth_w + psi_d * gy * gy;
                        let rhs_u = smooth_u + psi_d * gx * (gx * u0 + gy * v0 - it);
                        let rhs_v = smooth_v + psi_d * gy * (gx * u0 + gy * v0 - it);
                        let d = a11 * a22 - a12 * a12;
                        if d > 1e-6 {
                            let nu = (a22 * rhs_u - a12 * rhs_v) / d;
                            let nv = (a11 * rhs_v - a12 * rhs_u) / d;
                            if nu.is_finite() && nv.is_finite() {
                                next_flow[idx] = [nu, nv];
                            }
                        }
                    }
                }
                core::mem::swap(&mut flow, &mut next_flow);
            }
        }
    }

    if prev_w != w || prev_h != h {
        flow = upsample_flow_2x(&flow, prev_w, prev_h, w, h);
    }
    flow
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn pyr_lk_recovers_known_translation() {
        let (w, h) = (96u32, 96u32);
        let mk = |sx: f64, sy: f64| {
            let mut data = vec![0u8; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let px = f64::from(x) - sx;
                    let py = f64::from(y) - sy;
                    let val = 127.0
                        + 50.0 * (px * 0.17).sin() * (py * 0.19).cos()
                        + 40.0 * (px * 0.31 + py * 0.13).cos();
                    data[(y * w + x) as usize] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
            FloatPlane::from_gray(&GrayImage::from_raw(w, h, data).unwrap()).build_pyramid(4)
        };
        let p0 = mk(0.0, 0.0);
        let p1 = mk(3.0, -2.0);
        let tracked = calc_optical_flow_pyr_lk(&p0, &p1, [48.0, 48.0], [48.0, 48.0]).unwrap();
        assert!(
            (tracked[0] - 51.0).abs() < 0.25 && (tracked[1] - 46.0).abs() < 0.25,
            "tracked={tracked:?}"
        );
        let tiny = FloatPlane {
            w: 4,
            h: 4,
            v: vec![100.0; 16],
        };
        let half = tiny.half();
        assert_eq!((half.w, half.h), (2, 2));
        assert!((half.v[0] - 100.0).abs() < 1e-4);
    }

    #[test]
    fn farneback_recovers_multi_pixel_shift_and_zero_motion() {
        let (w, h) = (96u32, 96u32);
        let mk = |sx: f64, sy: f64| {
            let mut data = vec![0u8; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let px = f64::from(x) - sx;
                    let py = f64::from(y) - sy;
                    let val = 127.0
                        + 55.0 * (px * 0.14).sin() * (py * 0.16).cos()
                        + 35.0 * (px * 0.23 - py * 0.11).cos();
                    data[(y * w + x) as usize] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
            GrayImage::from_raw(w, h, data).unwrap()
        };
        let im0 = mk(0.0, 0.0);
        let im1 = mk(3.5, -2.25);

        // Zero motion yields ~0 flow everywhere.
        let zf = calc_optical_flow_farneback(&im0, &im0, FarnebackConfig::default());
        assert_eq!(zf.len(), (w * h) as usize);
        let max_zero = zf.iter().map(|&[u, v]| u.hypot(v)).fold(0.0_f32, f32::max);
        assert!(max_zero < 1e-3, "max_zero={max_zero}");

        // Shifted motion recovers (3.5, -2.25) across interior to sub-0.2 px accuracy.
        let flow = calc_optical_flow_farneback(&im0, &im1, FarnebackConfig::default());
        let (mut sum_err, mut count) = (0.0_f64, 0usize);
        for y in 16..(h - 16) as usize {
            for x in 16..(w - 16) as usize {
                let [u, v] = flow[y * w as usize + x];
                sum_err += (f64::from(u) - 3.5).hypot(f64::from(v) + 2.25);
                count += 1;
            }
        }
        let mean_epe = sum_err / count as f64;
        assert!(mean_epe < 0.25, "farneback mean_epe={mean_epe}");

        // Degenerate / mismatched sizes never panic.
        let small = GrayImage::try_new(2, 2).unwrap();
        assert_eq!(
            calc_optical_flow_farneback(&small, &small, FarnebackConfig::default()).len(),
            4
        );
    }

    #[test]
    fn dis_recovers_large_shift_under_brightness_offset_and_zero_motion() {
        let (w, h) = (96u32, 96u32);
        let mk = |sx: f64, sy: f64, bias: f64| {
            let mut data = vec![0u8; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let px = f64::from(x) - sx;
                    let py = f64::from(y) - sy;
                    let val = 120.0
                        + bias
                        + 50.0 * (px * 0.15).sin() * (py * 0.17).cos()
                        + 35.0 * (px * 0.27 - py * 0.13).cos();
                    data[(y * w + x) as usize] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
            GrayImage::from_raw(w, h, data).unwrap()
        };
        let im0 = mk(0.0, 0.0, 0.0);
        let im1 = mk(4.5, -3.25, 12.0); // shifted + global brightness offset

        // Zero motion yields ~0 flow.
        let zf = calc_optical_flow_dis(&im0, &im0, DisConfig::default());
        assert_eq!(zf.len(), (w * h) as usize);
        let max_zero = zf.iter().map(|&[u, v]| u.hypot(v)).fold(0.0_f32, f32::max);
        assert!(max_zero < 1e-2, "dis max_zero={max_zero}");

        // Shifted + brightness-offset image recovers (4.5, -3.25) across interior.
        let flow = calc_optical_flow_dis(&im0, &im1, DisConfig::default());
        let (mut sum_err, mut count) = (0.0_f64, 0usize);
        for y in 16..(h - 16) as usize {
            for x in 16..(w - 16) as usize {
                let [u, v] = flow[y * w as usize + x];
                sum_err += (f64::from(u) - 4.5).hypot(f64::from(v) + 3.25);
                count += 1;
            }
        }
        let mean_epe = sum_err / count as f64;
        assert!(mean_epe < 0.35, "dis mean_epe={mean_epe}");

        // Degenerate / mismatched sizes never panic.
        let small = GrayImage::try_new(2, 2).unwrap();
        assert_eq!(
            calc_optical_flow_dis(&small, &small, DisConfig::default()).len(),
            4
        );
    }
}
