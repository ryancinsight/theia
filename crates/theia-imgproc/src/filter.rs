//! Border-monomorphized 2-D spatial filters: Gaussian, Box, Sobel, Scharr, Canny, Bilateral, Median, CLAHE.

use std::collections::VecDeque;
use theia_core::{BorderMode, GrayF32, GrayImage, Reflect101, RgbImage};

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn to_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Build a normalized 1-D Gaussian kernel with standard deviation `sigma` and odd size `ksize`.
#[must_use]
pub fn gaussian_kernel_1d(sigma: f32, ksize: usize) -> Vec<f32> {
    let k = if ksize.is_multiple_of(2) {
        ksize + 1
    } else {
        ksize.max(1)
    };
    #[allow(clippy::cast_precision_loss)]
    let half = (k / 2) as f32;
    let s2 = (2.0 * sigma * sigma).max(1e-6);
    let mut ker = Vec::with_capacity(k);
    let mut sum = 0.0_f32;
    for i in 0..k {
        #[allow(clippy::cast_precision_loss)]
        let x = i as f32 - half;
        let w = (-(x * x) / s2).exp();
        ker.push(w);
        sum += w;
    }
    if sum > 0.0 {
        for v in &mut ker {
            *v /= sum;
        }
    }
    ker
}

trait BlurSample: Copy {
    fn to_f32(self) -> f32;
}

impl BlurSample for f32 {
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
}

impl BlurSample for u8 {
    #[inline]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

fn separable_horizontal_pass<B: BorderMode, P: BlurSample>(
    src: &[P],
    tmp: &mut [f32],
    w: usize,
    h: usize,
    ker: &[f32],
) {
    let half_u = ker.len() / 2;
    #[allow(clippy::cast_possible_wrap)]
    let half = half_u as isize;
    let x_inner_start = half_u.min(w);
    let x_inner_end = w.saturating_sub(half_u);
    for y in 0..h {
        let row = y * w;
        let src_row = &src[row..row + w];
        let tmp_row = &mut tmp[row..row + w];
        for (x, slot) in tmp_row.iter_mut().enumerate().take(x_inner_start) {
            let mut acc = 0.0_f32;
            for (k, &wt) in ker.iter().enumerate() {
                #[allow(clippy::cast_possible_wrap)]
                let sx = x as isize + k as isize - half;
                if let Some(ix) = B::map_index(sx, w) {
                    acc += src_row[ix].to_f32() * wt;
                }
            }
            *slot = acc;
        }
        if x_inner_start < x_inner_end {
            for (x, slot) in tmp_row
                .iter_mut()
                .enumerate()
                .take(x_inner_end)
                .skip(x_inner_start)
            {
                let mut acc = 0.0_f32;
                let base = x - half_u;
                for (k, &wt) in ker.iter().enumerate() {
                    acc += src_row[base + k].to_f32() * wt;
                }
                *slot = acc;
            }
        }
        for (x, slot) in tmp_row
            .iter_mut()
            .enumerate()
            .skip(x_inner_end.max(x_inner_start))
        {
            let mut acc = 0.0_f32;
            for (k, &wt) in ker.iter().enumerate() {
                #[allow(clippy::cast_possible_wrap)]
                let sx = x as isize + k as isize - half;
                if let Some(ix) = B::map_index(sx, w) {
                    acc += src_row[ix].to_f32() * wt;
                }
            }
            *slot = acc;
        }
    }
}

fn separable_vertical_row<B: BorderMode>(
    tmp: &[f32],
    w: usize,
    h: usize,
    y: usize,
    ker: &[f32],
    dst_row: &mut [f32],
) {
    #[allow(clippy::cast_possible_wrap)]
    let half = (ker.len() / 2) as isize;
    for (k, &wt) in ker.iter().enumerate() {
        #[allow(clippy::cast_possible_wrap)]
        let sy = y as isize + k as isize - half;
        if let Some(iy) = B::map_index(sy, h) {
            let tmp_row = &tmp[iy * w..(iy + 1) * w];
            for (dst, &v) in dst_row.iter_mut().zip(tmp_row) {
                *dst += v * wt;
            }
        }
    }
}

/// Separable 2-D Gaussian blur over a row-major `f32` plane monomorphized over border policy `B`.
#[must_use]
pub fn gaussian_blur_f32<B: BorderMode>(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let Some(len) = w.checked_mul(h) else {
        return Vec::new();
    };
    if w == 0 || h == 0 || src.len() < len {
        return Vec::new();
    }
    if !(sigma.is_finite() && sigma > 1e-6) {
        return src[..len].to_vec();
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rad = ((sigma * 3.0).ceil() as usize).max(1);
    let ker = gaussian_kernel_1d(sigma, 2 * rad + 1);
    let mut tmp = Vec::new();
    if tmp.try_reserve_exact(len).is_err() {
        return Vec::new();
    }
    tmp.resize(len, 0.0_f32);
    separable_horizontal_pass::<B, f32>(&src[..len], &mut tmp, w, h, &ker);
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        return Vec::new();
    }
    out.resize(len, 0.0_f32);
    for y in 0..h {
        let out_row = &mut out[y * w..(y + 1) * w];
        separable_vertical_row::<B>(&tmp, w, h, y, &ker, out_row);
    }
    out
}

/// Separable 2-D Gaussian blur monomorphized over border policy `B`.
#[must_use]
pub fn gaussian_blur<B: BorderMode>(src: &GrayImage, sigma: f32, ksize: usize) -> GrayImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let Some(len) = w.checked_mul(h) else {
        return src.clone();
    };
    if w == 0 || h == 0 {
        return src.clone();
    }
    let ker = gaussian_kernel_1d(sigma, ksize);
    let mut tmp = Vec::new();
    if tmp.try_reserve_exact(len).is_err() {
        return src.clone();
    }
    tmp.resize(len, 0.0_f32);
    separable_horizontal_pass::<B, u8>(src.as_raw(), &mut tmp, w, h, &ker);
    let Ok(mut out) = GrayImage::try_new(src.width(), src.height()) else {
        return src.clone();
    };
    let mut row_acc = Vec::new();
    if row_acc.try_reserve_exact(w).is_err() {
        return src.clone();
    }
    row_acc.resize(w, 0.0_f32);
    let out_raw = out.as_raw_mut();
    for y in 0..h {
        row_acc.fill(0.0);
        separable_vertical_row::<B>(&tmp, w, h, y, &ker, &mut row_acc);
        let out_row = &mut out_raw[y * w..(y + 1) * w];
        for (dst, &acc) in out_row.iter_mut().zip(&row_acc) {
            *dst = to_u8(acc);
        }
    }
    out
}

fn box_horiz_pass<B: BorderMode>(
    src_raw: &[u8],
    tmp: &mut [f32],
    w: usize,
    h: usize,
    k: usize,
    half: isize,
) {
    let half_u = k / 2;
    let x_inner_start = half_u.min(w);
    let x_inner_end = w.saturating_sub(half_u);
    for y in 0..h {
        let row = y * w;
        let src_row = &src_raw[row..row + w];
        let tmp_row = &mut tmp[row..row + w];
        for (x, slot) in tmp_row.iter_mut().enumerate().take(x_inner_start) {
            let mut acc = 0.0_f32;
            let xi = isize::try_from(x).unwrap_or(0);
            for dx in -half..=half {
                if let Some(ix) = B::map_index(xi + dx, w) {
                    acc += f32::from(src_row[ix]);
                }
            }
            *slot = acc;
        }
        if x_inner_start < x_inner_end {
            let mut acc = 0u32;
            for &v in &src_row[x_inner_start - half_u..x_inner_start - half_u + k] {
                acc += u32::from(v);
            }
            tmp_row[x_inner_start] = acc as f32;
            for x in (x_inner_start + 1)..x_inner_end {
                acc = acc + u32::from(src_row[x + half_u]) - u32::from(src_row[x - 1 - half_u]);
                tmp_row[x] = acc as f32;
            }
        }
        for (x, slot) in tmp_row
            .iter_mut()
            .enumerate()
            .skip(x_inner_end.max(x_inner_start))
        {
            let mut acc = 0.0_f32;
            let xi = isize::try_from(x).unwrap_or(0);
            for dx in -half..=half {
                if let Some(ix) = B::map_index(xi + dx, w) {
                    acc += f32::from(src_row[ix]);
                }
            }
            *slot = acc;
        }
    }
}

fn box_vert_border_row<B: BorderMode>(
    tmp: &[f32],
    row_acc: &mut [f64],
    out_row: &mut [u8],
    dims: (usize, usize),
    y: usize,
    half: isize,
    inv: f64,
) {
    let (w, h) = dims;
    row_acc.fill(0.0);
    let yi = isize::try_from(y).unwrap_or(0);
    for dy in -half..=half {
        if let Some(ry) = B::map_index(yi + dy, h) {
            for (acc, &v) in row_acc.iter_mut().zip(&tmp[ry * w..(ry + 1) * w]) {
                *acc += f64::from(v);
            }
        }
    }
    for (dst, &acc) in out_row.iter_mut().zip(row_acc.iter()) {
        *dst = to_u8((acc * inv) as f32);
    }
}

/// Box (mean) filter monomorphized over border policy `B` using separable `O(W * H)`
/// sliding-window running sums (independent of kernel size `ksize`).
#[must_use]
pub fn box_filter<B: BorderMode>(src: &GrayImage, ksize: usize) -> GrayImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let Some(len) = w.checked_mul(h) else {
        return src.clone();
    };
    if w == 0 || h == 0 {
        return src.clone();
    }
    let k = if ksize.is_multiple_of(2) {
        ksize.saturating_add(1)
    } else {
        ksize.max(1)
    };
    let half_u = k / 2;
    let Ok(half) = isize::try_from(half_u) else {
        return src.clone();
    };
    let inv = 1.0_f64 / ((k as f64) * (k as f64));
    let mut tmp = Vec::new();
    if tmp.try_reserve_exact(len).is_err() {
        return src.clone();
    }
    tmp.resize(len, 0.0_f32);
    box_horiz_pass::<B>(src.as_raw(), &mut tmp, w, h, k, half);
    let Ok(mut out) = GrayImage::try_new(src.width(), src.height()) else {
        return src.clone();
    };
    let mut row_acc = vec![0.0_f64; w];
    let out_raw = out.as_raw_mut();
    let y_inner_start = half_u.min(h);
    let y_inner_end = h.saturating_sub(half_u);
    for y in 0..y_inner_start {
        box_vert_border_row::<B>(
            &tmp,
            &mut row_acc,
            &mut out_raw[y * w..(y + 1) * w],
            (w, h),
            y,
            half,
            inv,
        );
    }
    if y_inner_start < y_inner_end {
        row_acc.fill(0.0);
        for ry in (y_inner_start - half_u)..(y_inner_start - half_u + k) {
            for (acc, &v) in row_acc.iter_mut().zip(&tmp[ry * w..(ry + 1) * w]) {
                *acc += f64::from(v);
            }
        }
        for (dst, &acc) in out_raw[y_inner_start * w..(y_inner_start + 1) * w]
            .iter_mut()
            .zip(&row_acc)
        {
            *dst = to_u8((acc * inv) as f32);
        }
        for y in (y_inner_start + 1)..y_inner_end {
            let add_row = &tmp[(y + half_u) * w..(y + half_u + 1) * w];
            let sub_row = &tmp[(y - 1 - half_u) * w..(y - half_u) * w];
            let out_row = &mut out_raw[y * w..(y + 1) * w];
            for ((acc, (&a, &s)), dst) in row_acc
                .iter_mut()
                .zip(add_row.iter().zip(sub_row.iter()))
                .zip(out_row.iter_mut())
            {
                *acc += f64::from(a) - f64::from(s);
                *dst = to_u8((*acc * inv) as f32);
            }
        }
    }
    for y in y_inner_end.max(y_inner_start)..h {
        box_vert_border_row::<B>(
            &tmp,
            &mut row_acc,
            &mut out_raw[y * w..(y + 1) * w],
            (w, h),
            y,
            half,
            inv,
        );
    }
    out
}

/// 3×3 gradient convolution kernel weights parameterized at compile time.
pub trait GradientKernel3x3: Copy + Default + 'static {
    /// Corner weight (e.g. `1.0` for Sobel, `3.0` for Scharr, `1.0` for Prewitt).
    const W_CORNER: f32;
    /// Cardinal edge weight (e.g. `2.0` for Sobel, `10.0` for Scharr, `1.0` for Prewitt).
    const W_EDGE: f32;
}

/// Zero-sized tag for the 3×3 Sobel derivative kernel (`[1, 2, 1]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sobel3x3;
impl GradientKernel3x3 for Sobel3x3 {
    const W_CORNER: f32 = 1.0;
    const W_EDGE: f32 = 2.0;
}

/// Zero-sized tag for the 3×3 Scharr derivative kernel (`[3, 10, 3]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scharr3x3;
impl GradientKernel3x3 for Scharr3x3 {
    const W_CORNER: f32 = 3.0;
    const W_EDGE: f32 = 10.0;
}

/// Zero-sized tag for the 3×3 Prewitt derivative kernel (`[1, 1, 1]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prewitt3x3;
impl GradientKernel3x3 for Prewitt3x3 {
    const W_CORNER: f32 = 1.0;
    const W_EDGE: f32 = 1.0;
}

/// Generic 3×3 separable derivative gradients `(gx, gy)` monomorphized over kernel `K` and border `B`.
#[must_use]
pub fn gradient_3x3<K: GradientKernel3x3, B: BorderMode>(src: &GrayImage) -> (GrayF32, GrayF32) {
    let w = src.width();
    let h = src.height();
    let wu = w as usize;
    let hu = h as usize;
    let wc = K::W_CORNER;
    let we = K::W_EDGE;
    let len = wu.saturating_mul(hu);
    if wu == 0 || hu == 0 {
        return (
            GrayF32::try_new(w, h).unwrap_or_else(|_| unreachable!()),
            GrayF32::try_new(w, h).unwrap_or_else(|_| unreachable!()),
        );
    }
    let mut gx_data = vec![0.0_f32; len];
    let mut gy_data = vec![0.0_f32; len];
    let raw = src.as_raw();
    let compute_border_pixel = |x: usize, y: usize| -> (f32, f32) {
        #[allow(clippy::cast_possible_wrap)]
        let (xi, yi) = (x as isize, y as isize);
        let s = |dx: isize, dy: isize| f32::from(src.sample_border::<B>(xi + dx, yi + dy, 0));
        let tl = s(-1, -1);
        let tc = s(0, -1);
        let tr = s(1, -1);
        let ml = s(-1, 0);
        let mr = s(1, 0);
        let bl = s(-1, 1);
        let bc = s(0, 1);
        let br = s(1, 1);
        (
            -wc * tl + wc * tr - we * ml + we * mr - wc * bl + wc * br,
            -wc * tl - we * tc - wc * tr + wc * bl + we * bc + wc * br,
        )
    };
    for y in 0..hu {
        let row_off = y * wu;
        if y == 0 || y + 1 == hu || wu < 3 {
            for x in 0..wu {
                let (gx, gy) = compute_border_pixel(x, y);
                gx_data[row_off + x] = gx;
                gy_data[row_off + x] = gy;
            }
            continue;
        }
        let r_top = &raw[row_off - wu..row_off];
        let r_mid = &raw[row_off..row_off + wu];
        let r_bot = &raw[row_off + wu..row_off + 2 * wu];
        let (gx0, gy0) = compute_border_pixel(0, y);
        gx_data[row_off] = gx0;
        gy_data[row_off] = gy0;
        for x in 1..wu - 1 {
            let tl = f32::from(r_top[x - 1]);
            let tc = f32::from(r_top[x]);
            let tr = f32::from(r_top[x + 1]);
            let ml = f32::from(r_mid[x - 1]);
            let mr = f32::from(r_mid[x + 1]);
            let bl = f32::from(r_bot[x - 1]);
            let bc = f32::from(r_bot[x]);
            let br = f32::from(r_bot[x + 1]);
            gx_data[row_off + x] = -wc * tl + wc * tr - we * ml + we * mr - wc * bl + wc * br;
            gy_data[row_off + x] = -wc * tl - we * tc - wc * tr + wc * bl + we * bc + wc * br;
        }
        let last = wu - 1;
        let (gxl, gyl) = compute_border_pixel(last, y);
        gx_data[row_off + last] = gxl;
        gy_data[row_off + last] = gyl;
    }
    (
        GrayF32::from_raw(w, h, gx_data)
            .unwrap_or_else(|_| GrayF32::try_new(0, 0).unwrap_or_else(|_| unreachable!())),
        GrayF32::from_raw(w, h, gy_data)
            .unwrap_or_else(|_| GrayF32::try_new(0, 0).unwrap_or_else(|_| unreachable!())),
    )
}

/// 3×3 Sobel gradients `(gx, gy)` monomorphized over border policy `B`.
#[must_use]
pub fn sobel_3x3<B: BorderMode>(src: &GrayImage) -> (GrayF32, GrayF32) {
    gradient_3x3::<Sobel3x3, B>(src)
}

/// 3×3 Scharr gradients `(gx, gy)` monomorphized over border policy `B`.
#[must_use]
pub fn scharr_3x3<B: BorderMode>(src: &GrayImage) -> (GrayF32, GrayF32) {
    gradient_3x3::<Scharr3x3, B>(src)
}

/// Canny edge detector: Gaussian smoothing, Sobel gradients, NMS, and hysteresis.
#[must_use]
pub fn canny(src: &GrayImage, low_thresh: f32, high_thresh: f32, sigma: f32) -> GrayImage {
    const TAN_22_5: f32 = 0.414_213_57;
    const TAN_67_5: f32 = 2.414_213_6;
    let w = src.width() as usize;
    let h = src.height() as usize;
    if w == 0 || h == 0 {
        return src.clone();
    }
    let (low_thresh, high_thresh) = if low_thresh > high_thresh {
        (high_thresh, low_thresh)
    } else {
        (low_thresh, high_thresh)
    };
    let sigma = if sigma.is_finite() && sigma > 0.0 {
        sigma.min(20.0)
    } else {
        0.0
    };
    let ksize = if sigma > 0.0 {
        let r = (3.0 * sigma).ceil() as usize;
        (2 * r + 1).max(3)
    } else {
        3
    };
    let blurred = gaussian_blur::<Reflect101>(src, sigma, ksize);
    let (gx, gy) = sobel_3x3::<Reflect101>(&blurred);
    let gx_raw = gx.as_raw();
    let gy_raw = gy.as_raw();
    let len = w * h;
    let mut mag = vec![0.0_f32; len];
    for i in 0..len {
        let dx = gx_raw[i];
        let dy = gy_raw[i];
        mag[i] = (dx * dx + dy * dy).sqrt();
    }
    // Write strong (255) and weak (128) candidates directly into `out`, eliminating the separate `nms` plane.
    let mut out = vec![0u8; len];
    let mut queue = VecDeque::new();
    for y in 1..h.saturating_sub(1) {
        let row = y * w;
        for x in 1..w.saturating_sub(1) {
            let idx = row + x;
            let m = mag[idx];
            if m <= 0.0 {
                continue;
            }
            let dx = gx_raw[idx];
            let dy = gy_raw[idx];
            let ax = dx.abs();
            let ay = dy.abs();
            let (n1, n2) = if ay < ax * TAN_22_5 {
                (mag[idx - 1], mag[idx + 1])
            } else if ay >= ax * TAN_67_5 {
                (mag[idx - w], mag[idx + w])
            } else if (dx >= 0.0) == (dy >= 0.0) {
                // +x right, +y down: same sign points down-right
                (mag[idx - w - 1], mag[idx + w + 1])
            } else {
                // opposite sign points down-left
                (mag[idx - w + 1], mag[idx + w - 1])
            };
            if m >= n1 && m >= n2 {
                if m >= high_thresh {
                    out[idx] = 255;
                    queue.push_back(idx);
                } else if m >= low_thresh {
                    out[idx] = 128;
                }
            }
        }
    }
    while let Some(idx) = queue.pop_front() {
        let x = idx % w;
        let y = idx / w;
        for dy in -1_isize..=1 {
            for dx in -1_isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                #[allow(clippy::cast_possible_wrap)]
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
                if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                    let ni = ny as usize * w + nx as usize;
                    if out[ni] == 128 {
                        out[ni] = 255;
                        queue.push_back(ni);
                    }
                }
            }
        }
    }
    for v in &mut out {
        if *v != 255 {
            *v = 0;
        }
    }
    GrayImage::from_raw(src.width(), src.height(), out).unwrap_or_else(|_| src.clone())
}

/// Edge-preserving bilateral filter monomorphized over border policy `B` with range & spatial LUTs.
#[must_use]
pub fn bilateral_filter<B: BorderMode>(
    src: &GrayImage,
    radius: isize,
    sigma_color: f32,
    sigma_space: f32,
) -> GrayImage {
    if radius <= 0 || src.width() == 0 || src.height() == 0 {
        return src.clone();
    }
    let w = src.width() as usize;
    let h = src.height() as usize;
    let r = radius.min(256);
    let ru = r as usize;
    let Some(side) = ru.checked_mul(2).and_then(|n| n.checked_add(1)) else {
        return src.clone();
    };
    let Some(ker_len) = side.checked_mul(side) else {
        return src.clone();
    };
    let sc2 = (2.0 * sigma_color * sigma_color).max(1e-6);
    let ss2 = (2.0 * sigma_space * sigma_space).max(1e-6);
    let mut range_lut = [0.0_f32; 256];
    for (diff, slot) in range_lut.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let df = diff as f32;
        *slot = (-(df * df) / sc2).exp();
    }
    let mut space_lut = vec![0.0_f32; ker_len];
    for dy in -r..=r {
        let row = (dy + r) as usize * side;
        for dx in -r..=r {
            #[allow(clippy::cast_precision_loss)]
            let d2 = (dx * dx + dy * dy) as f32;
            space_lut[row + (dx + r) as usize] = (-d2 / ss2).exp();
        }
    }
    let Ok(mut out) = GrayImage::try_new(src.width(), src.height()) else {
        return src.clone();
    };
    let src_raw = src.as_raw();
    let out_raw = out.as_raw_mut();
    for y in 0..h {
        let y_interior = y >= ru && y + ru < h;
        let row_off = y * w;
        for x in 0..w {
            let center = src_raw[row_off + x];
            let mut sum = 0.0_f32;
            let mut wsum = 0.0_f32;
            if y_interior && x >= ru && x + ru < w {
                for dy in -r..=r {
                    #[allow(clippy::cast_possible_wrap)]
                    let sy = (y as isize + dy) as usize;
                    let srow = &src_raw[sy * w..];
                    let lrow = &space_lut[(dy + r) as usize * side..];
                    for dx in -r..=r {
                        #[allow(clippy::cast_possible_wrap)]
                        let v = srow[(x as isize + dx) as usize];
                        let wt =
                            lrow[(dx + r) as usize] * range_lut[usize::from(v.abs_diff(center))];
                        sum += f32::from(v) * wt;
                        wsum += wt;
                    }
                }
            } else {
                for dy in -r..=r {
                    #[allow(clippy::cast_possible_wrap)]
                    let ny = B::map_index(y as isize + dy, h);
                    let lrow = &space_lut[(dy + r) as usize * side..];
                    for dx in -r..=r {
                        #[allow(clippy::cast_possible_wrap)]
                        let nx = B::map_index(x as isize + dx, w);
                        let v = match (ny, nx) {
                            (Some(iy), Some(ix)) => src_raw[iy * w + ix],
                            _ => 0,
                        };
                        let wt =
                            lrow[(dx + r) as usize] * range_lut[usize::from(v.abs_diff(center))];
                        sum += f32::from(v) * wt;
                        wsum += wt;
                    }
                }
            }
            let val = if wsum > 0.0 {
                sum / wsum
            } else {
                f32::from(center)
            };
            out_raw[row_off + x] = to_u8(val);
        }
    }
    out
}

#[inline]
fn median9(mut a: [u8; 9]) -> u8 {
    macro_rules! cswap {
        ($i:expr, $j:expr) => {
            if a[$i] > a[$j] {
                a.swap($i, $j);
            }
        };
    }
    // Optimal 19-comparator 9-element median network.
    cswap!(1, 2);
    cswap!(4, 5);
    cswap!(7, 8);
    cswap!(0, 1);
    cswap!(3, 4);
    cswap!(6, 7);
    cswap!(1, 2);
    cswap!(4, 5);
    cswap!(7, 8);
    cswap!(0, 3);
    cswap!(5, 8);
    cswap!(4, 7);
    cswap!(3, 6);
    cswap!(1, 4);
    cswap!(2, 5);
    cswap!(4, 7);
    cswap!(4, 2);
    cswap!(6, 4);
    cswap!(4, 2);
    a[4]
}

/// Median filter with window radius `radius` monomorphized over border policy `B`.
#[must_use]
pub fn median_filter<B: BorderMode>(src: &GrayImage, radius: isize) -> GrayImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    if radius <= 0 || w == 0 || h == 0 {
        return src.clone();
    }
    let ru = radius as usize;
    let Some(side) = ru.checked_mul(2).and_then(|n| n.checked_add(1)) else {
        return src.clone();
    };
    let Some(win_len) = side.checked_mul(side) else {
        return src.clone();
    };
    let Ok(mut out) = GrayImage::try_new(src.width(), src.height()) else {
        return src.clone();
    };
    let src_raw = src.as_raw();
    let out_raw = out.as_raw_mut();
    if radius == 1 {
        for y in 0..h {
            let row_off = y * w;
            let y_int = y >= 1 && y + 1 < h;
            for x in 0..w {
                let win = if y_int && x >= 1 && x + 1 < w {
                    let top = &src_raw[row_off - w..row_off];
                    let mid = &src_raw[row_off..row_off + w];
                    let bot = &src_raw[row_off + w..row_off + 2 * w];
                    [
                        top[x - 1],
                        top[x],
                        top[x + 1],
                        mid[x - 1],
                        mid[x],
                        mid[x + 1],
                        bot[x - 1],
                        bot[x],
                        bot[x + 1],
                    ]
                } else {
                    let mut arr = [0u8; 9];
                    let mut k = 0;
                    for dy in -1_isize..=1 {
                        for dx in -1_isize..=1 {
                            #[allow(clippy::cast_possible_wrap)]
                            {
                                arr[k] =
                                    src.sample_border::<B>(x as isize + dx, y as isize + dy, 0);
                            }
                            k += 1;
                        }
                    }
                    arr
                };
                out_raw[row_off + x] = median9(win);
            }
        }
        return out;
    }
    let mut buf = Vec::with_capacity(win_len);
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            buf.clear();
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    #[allow(clippy::cast_possible_wrap)]
                    buf.push(src.sample_border::<B>(x as isize + dx, y as isize + dy, 0));
                }
            }
            let mid = buf.len() / 2;
            buf.select_nth_unstable(mid);
            out_raw[row_off + x] = buf[mid];
        }
    }
    out
}

/// Reusable scratch workspace for zero-churn repeated CLAHE calls across multi-view bursts.
#[derive(Clone, Debug, Default)]
pub struct ClaheWorkspace {
    luts: Vec<[u8; 256]>,
    valid: Vec<bool>,
    x_lut: Vec<(usize, usize, f32)>,
}

impl ClaheWorkspace {
    /// Construct an empty reusable CLAHE workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

fn build_tile_lut(hist: &mut [u32; 256], total: u32, clip_limit: f32, lut: &mut [u8; 256]) {
    if total == 0 {
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = i as u8;
        }
        return;
    }
    let limit = ((clip_limit * total as f32 / 256.0).max(1.0)) as u32;
    // Iterative clip + uniform Bresenham remainder redistribution (Zuiderveld 1994),
    // preventing dark-bin upward bias from dumping `excess % 256` into bins `0..rem`.
    for _ in 0..8 {
        let mut excess = 0u32;
        for bin in hist.iter_mut() {
            if *bin > limit {
                excess += *bin - limit;
                *bin = limit;
            }
        }
        if excess == 0 {
            break;
        }
        let redist = excess / 256;
        let rem = (excess % 256) as usize;
        for (i, bin) in hist.iter_mut().enumerate() {
            let extra = u32::from(((i + 1) * rem) / 256 > (i * rem) / 256);
            *bin += redist + extra;
        }
    }
    let mut cdf = 0u32;
    let scale = 255.0 / total as f32;
    for (i, &bin) in hist.iter().enumerate() {
        cdf += bin;
        lut[i] = to_u8(cdf as f32 * scale);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ClaheSpec {
    pub grid_x: u32,
    pub grid_y: u32,
    pub clip_limit: f32,
    pub bg_floor: u8,
}

pub(crate) fn clahe_core(
    src_raw: &[u8],
    dims: (u32, u32),
    spec: ClaheSpec,
    ws: &mut ClaheWorkspace,
    out_raw: &mut [u8],
) {
    let (w, h) = dims;
    let wu = w as usize;
    let gx = spec.grid_x.clamp(1, w);
    let gy = spec.grid_y.clamp(1, h);
    let gxu = gx as usize;
    let gyu = gy as usize;
    let tile_w = (w as f32) / (gx as f32);
    let tile_h = (h as f32) / (gy as f32);
    let n_tiles = gxu * gyu;
    ws.luts.resize(n_tiles, [0u8; 256]);
    ws.valid.resize(n_tiles, false);
    for ty in 0..gy {
        let y0 = (u64::from(ty) * u64::from(h) / u64::from(gy)) as usize;
        let y1 = (u64::from(ty + 1) * u64::from(h) / u64::from(gy)) as usize;
        for tx in 0..gx {
            let x0 = (u64::from(tx) * u64::from(w) / u64::from(gx)) as usize;
            let x1 = (u64::from(tx + 1) * u64::from(w) / u64::from(gx)) as usize;
            let mut hist = [0u32; 256];
            let mut total = 0u32;
            for y in y0..y1 {
                for &v in &src_raw[y * wu + x0..y * wu + x1] {
                    if v >= spec.bg_floor {
                        hist[usize::from(v)] += 1;
                        total += 1;
                    }
                }
            }
            let tid = ty as usize * gxu + tx as usize;
            ws.valid[tid] = total > 0;
            build_tile_lut(&mut hist, total, spec.clip_limit, &mut ws.luts[tid]);
        }
    }
    ws.x_lut.clear();
    ws.x_lut.reserve(wu);
    for x in 0..wu {
        let fx = (x as f32 + 0.5) / tile_w - 0.5;
        let tx0 = fx.floor().clamp(0.0, (gx - 1) as f32) as usize;
        let tx1 = (tx0 + 1).min(gxu - 1);
        let wx = (fx - tx0 as f32).clamp(0.0, 1.0);
        ws.x_lut.push((tx0, tx1, wx));
    }
    let luts = &ws.luts[..n_tiles];
    let valid = &ws.valid[..n_tiles];
    let x_lut = &ws.x_lut[..wu];
    let bg_floor = spec.bg_floor;
    let ramp = if bg_floor > 0 { 8.0_f32 } else { 0.0_f32 };
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(out_raw, wu, |y, orow| {
        let fy = (y as f32 + 0.5) / tile_h - 0.5;
        let ty0 = fy.floor().clamp(0.0, (gy - 1) as f32) as usize;
        let ty1 = (ty0 + 1).min(gyu - 1);
        let wy = (fy - ty0 as f32).clamp(0.0, 1.0);
        let row_y0 = ty0 * gxu;
        let row_y1 = ty1 * gxu;
        let srow = &src_raw[y * wu..(y + 1) * wu];
        for (x, &(tx0, tx1, wx)) in x_lut.iter().enumerate() {
            let v_u8 = srow[x];
            if bg_floor > 0 && v_u8 < bg_floor {
                orow[x] = v_u8;
                continue;
            }
            let v = usize::from(v_u8);
            let i00 = row_y0 + tx0;
            let i10 = row_y0 + tx1;
            let i01 = row_y1 + tx0;
            let i11 = row_y1 + tx1;
            let eq = if bg_floor == 0 || (valid[i00] && valid[i10] && valid[i01] && valid[i11]) {
                let a = f32::from(luts[i00][v]);
                let b = f32::from(luts[i10][v]);
                let c = f32::from(luts[i01][v]);
                let d = f32::from(luts[i11][v]);
                (a * (1.0 - wx) + b * wx) * (1.0 - wy) + (c * (1.0 - wx) + d * wx) * wy
            } else {
                // Normalized-convolution interpolation over valid foreground tiles prevents
                // empty dark-background tiles from pulling silhouette edges toward identity.
                let w00 = (1.0 - wx) * (1.0 - wy);
                let w10 = wx * (1.0 - wy);
                let w01 = (1.0 - wx) * wy;
                let w11 = wx * wy;
                let mut acc = 0.0_f32;
                let mut wsum = 0.0_f32;
                for (idx, wt) in [(i00, w00), (i10, w10), (i01, w01), (i11, w11)] {
                    if valid[idx] {
                        acc += f32::from(luts[idx][v]) * wt;
                        wsum += wt;
                    }
                }
                if wsum > 1e-6 {
                    acc / wsum
                } else {
                    f32::from(v_u8)
                }
            };
            if ramp > 0.0 {
                let blend = ((f32::from(v_u8 - bg_floor)) / ramp).clamp(0.0, 1.0);
                orow[x] = to_u8(f32::from(v_u8) * (1.0 - blend) + eq * blend);
            } else {
                orow[x] = to_u8(eq);
            }
        }
    });
}

/// Contrast Limited Adaptive Histogram Equalization (CLAHE) on an 8-bit grayscale image.
///
/// Uses Zuiderveld (1994) uniform remainder redistribution and `moirai::Adaptive` row interpolation.
#[must_use]
pub fn clahe(src: &GrayImage, grid_x: u32, grid_y: u32, clip_limit: f32) -> GrayImage {
    let mut ws = ClaheWorkspace::new();
    clahe_with_workspace(src, grid_x, grid_y, clip_limit, &mut ws)
}

/// Workspace-reusing variant of [`clahe`] for zero-churn multi-view pipelines.
#[must_use]
pub fn clahe_with_workspace(
    src: &GrayImage,
    grid_x: u32,
    grid_y: u32,
    clip_limit: f32,
    ws: &mut ClaheWorkspace,
) -> GrayImage {
    clahe_masked_with_workspace(src, grid_x, grid_y, clip_limit, 0, ws)
}

/// Foreground-gated CLAHE ignoring dark background pixels `< bg_floor` during histogram
/// construction and preserving clean dark backgrounds via a smooth transition ramp.
///
/// Eliminates background noise amplification on dark-backdrop turntable scenes while recovering
/// full micro-contrast in dark object shadows.
#[must_use]
pub fn clahe_masked_with_workspace(
    src: &GrayImage,
    grid_x: u32,
    grid_y: u32,
    clip_limit: f32,
    bg_floor: u8,
    ws: &mut ClaheWorkspace,
) -> GrayImage {
    let w = src.width();
    let h = src.height();
    if w == 0 || h == 0 {
        return src.clone();
    }
    let Ok(mut out) = GrayImage::try_new(w, h) else {
        return src.clone();
    };
    clahe_core(
        src.as_raw(),
        (w, h),
        ClaheSpec {
            grid_x,
            grid_y,
            clip_limit,
            bg_floor,
        },
        ws,
        out.as_raw_mut(),
    );
    out
}

/// Chromaticity-preserving CIE `L*a*b*` CLAHE on an 8-bit RGB image.
///
/// Applies CLAHE exclusively to the perceptual lightness channel `L*` (leaving `a*` and `b*`
/// intact) so shadowed RGB surfaces recover local detail without hue or saturation distortion.
#[must_use]
pub fn clahe_rgb_lab(
    src: &RgbImage,
    grid_x: u32,
    grid_y: u32,
    clip_limit: f32,
    bg_floor: u8,
) -> RgbImage {
    let w = src.width();
    let h = src.height();
    let n = (w as usize).saturating_mul(h as usize);
    if n == 0 {
        return src.clone();
    }
    let raw = src.as_raw();
    let wu = w as usize;
    let mut lab_buf = vec![[0.0_f32; 3]; n];
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut lab_buf,
        wu,
        |y, row| {
            let row_px = y * wu;
            for (x, slot) in row.iter_mut().enumerate() {
                let off = (row_px + x) * 3;
                let lab = crate::color::rgb_to_lab(
                    f64::from(raw[off]) / 255.0,
                    f64::from(raw[off + 1]) / 255.0,
                    f64::from(raw[off + 2]) / 255.0,
                );
                *slot = [lab[0] as f32, lab[1] as f32, lab[2] as f32];
            }
        },
    );
    let l_u8: Vec<u8> = lab_buf.iter().map(|p| to_u8(p[0] * 2.55)).collect();
    let mut l_eq = vec![0u8; n];
    let mut ws = ClaheWorkspace::new();
    clahe_core(
        &l_u8,
        (w, h),
        ClaheSpec {
            grid_x,
            grid_y,
            clip_limit,
            bg_floor,
        },
        &mut ws,
        &mut l_eq,
    );
    let Ok(mut out) = RgbImage::try_new(w, h) else {
        return src.clone();
    };
    let out_raw = out.as_raw_mut();
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        out_raw,
        wu * 3,
        |y, out_row| {
            let row_px = y * wu;
            for x in 0..wu {
                let idx = row_px + x;
                let off = x * 3;
                if l_eq[idx] == l_u8[idx] {
                    let soff = idx * 3;
                    out_row[off] = raw[soff];
                    out_row[off + 1] = raw[soff + 1];
                    out_row[off + 2] = raw[soff + 2];
                    continue;
                }
                let l_new = f64::from(l_eq[idx]) / 2.55;
                let [r, g, b] = crate::color::lab_to_rgb(
                    l_new,
                    f64::from(lab_buf[idx][1]),
                    f64::from(lab_buf[idx][2]),
                );
                out_row[off] = to_u8((r * 255.0) as f32);
                out_row[off + 1] = to_u8((g * 255.0) as f32);
                out_row[off + 2] = to_u8((b * 255.0) as f32);
            }
        },
    );
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn canny_detects_step_edge() {
        let mut data = vec![0u8; 32 * 32];
        for y in 0..32 {
            for x in 16..32 {
                data[y * 32 + x] = 255;
            }
        }
        let img = GrayImage::from_raw(32, 32, data).unwrap();
        let edges = canny(&img, 40.0, 100.0, 1.0);
        let count = edges
            .as_raw()
            .iter()
            .fold(0usize, |acc, &v| acc + usize::from(v == 255));
        assert!(count >= 24, "expected vertical edge pixels, got {count}");
    }

    #[test]
    fn median_removes_salt_pepper_spike() {
        let mut data = vec![100u8; 15 * 15];
        data[7 * 15 + 7] = 255;
        let img = GrayImage::from_raw(15, 15, data).unwrap();
        let med = median_filter::<Reflect101>(&img, 1);
        assert_eq!(med.pixel(7, 7).unwrap(), &[100]);
    }

    #[test]
    fn clahe_small_image_and_canny_edge_guards() {
        let bright = GrayImage::from_pixel(4, 4, &[200]).unwrap();
        let eq = clahe(&bright, 8, 8, 2.0);
        assert!(eq.pixel(2, 2).unwrap()[0] > 100);
        let _ = canny(&bright, 120.0, 40.0, f32::INFINITY);
        // Non-positive low threshold must not flood flat zero-gradient regions to 255.
        let mut step = vec![0u8; 32 * 32];
        for y in 0..32 {
            for x in 16..32 {
                step[y * 32 + x] = 255;
            }
        }
        let img = GrayImage::from_raw(32, 32, step).unwrap();
        for lo in [0.0_f32, -5.0_f32] {
            let edges = canny(&img, lo, 80.0, 1.0);
            assert_eq!(edges.pixel(0, 0).unwrap(), &[0], "lo={lo} flooded (0,0)");
            assert_eq!(
                edges.pixel(31, 31).unwrap(),
                &[0],
                "lo={lo} flooded (31,31)"
            );
        }
    }

    #[test]
    fn box_filter_sliding_sum_matches_brute_force_and_clahe_lab_preserves_hue() {
        let (w, h) = (24u32, 20u32);
        let raw: Vec<u8> = (0..(w * h))
            .map(|i| ((i.wrapping_mul(37) ^ (i / w).wrapping_mul(13)) & 0xFF) as u8)
            .collect();
        let img = GrayImage::from_raw(w, h, raw).unwrap();
        for k in [3usize, 5, 9] {
            let out = box_filter::<Reflect101>(&img, k);
            let half = isize::try_from(k / 2).unwrap();
            let inv = 1.0 / (k * k) as f32;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let mut sum = 0.0_f32;
                    let xi = isize::try_from(x).unwrap();
                    let yi = isize::try_from(y).unwrap();
                    for dy in -half..=half {
                        for dx in -half..=half {
                            sum += f32::from(img.sample_border::<Reflect101>(xi + dx, yi + dy, 0));
                        }
                    }
                    let expected = to_u8(sum * inv);
                    let got = out.pixel(x as u32, y as u32).unwrap()[0];
                    assert!(
                        got.abs_diff(expected) <= 1,
                        "k={k} at ({x},{y}): got={got} expected={expected}"
                    );
                }
            }
        }
        // Small images (1x1, 2x2) and workspace reuse must never panic.
        let one = GrayImage::from_pixel(1, 1, &[77]).unwrap();
        assert_eq!(box_filter::<Reflect101>(&one, 5).as_raw(), &[77]);
        let mut ws = ClaheWorkspace::new();
        let c1 = clahe_with_workspace(&img, 4, 4, 2.5, &mut ws);
        let c2 = clahe_with_workspace(&img, 4, 4, 2.5, &mut ws);
        assert_eq!(c1.as_raw(), c2.as_raw());

        // Masked CLAHE preserves dark background pixels below bg_floor while expanding foreground contrast.
        let mut bg_fg = vec![0u8; 64 * 64];
        for y in 16..48 {
            for x in 16..48 {
                bg_fg[y * 64 + x] = 24 + ((x + y) % 16) as u8;
            }
        }
        let bf_img = GrayImage::from_raw(64, 64, bg_fg).unwrap();
        let masked = clahe_masked_with_workspace(&bf_img, 4, 4, 4.0, 12, &mut ws);
        assert_eq!(masked.pixel(0, 0).unwrap()[0], 0);
        // Under CLAHE slope cap clip_limit=4.0, foreground range [24..39] expands ~3-4x while
        // keeping dark background clean 0.
        let fg_orig_span =
            f32::from(bf_img.pixel(32, 47).unwrap()[0] - bf_img.pixel(32, 32).unwrap()[0]);
        let fg_enh_span =
            f32::from(masked.pixel(32, 47).unwrap()[0] - masked.pixel(32, 32).unwrap()[0]);
        assert!(
            fg_enh_span > fg_orig_span * 2.5,
            "expected >2.5x foreground span expansion: orig={fg_orig_span} enh={fg_enh_span}"
        );

        // Lab CLAHE preserves dominant red channel hue while lifting shadowed luminance.
        let mut rgb_raw = vec![0u8; 32 * 32 * 3];
        for y in 0..32 {
            for x in 0..32 {
                let off = (y * 32 + x) * 3;
                let s = if x < 16 {
                    40 + (y % 8) as u8
                } else {
                    180 + (y % 16) as u8
                };
                rgb_raw[off] = s;
                rgb_raw[off + 1] = s / 4;
                rgb_raw[off + 2] = s / 4;
            }
        }
        let rgb = RgbImage::from_raw(32, 32, rgb_raw).unwrap();
        let eq_rgb = clahe_rgb_lab(&rgb, 4, 4, 2.5, 0);
        let p_sh = eq_rgb.pixel(8, 16).unwrap();
        assert!(p_sh[0] > p_sh[1] && p_sh[0] > p_sh[2], "hue lost: {p_sh:?}");
    }
}
