//! Border-monomorphized 2-D spatial filters: Gaussian, Box, Sobel, Scharr, Canny, Bilateral, Median, CLAHE.

use std::collections::VecDeque;
use theia_core::{BorderMode, GrayF32, GrayImage, Reflect101};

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

/// Box (mean) filter monomorphized over border policy `B` using separable 2-pass accumulation.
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
    #[allow(clippy::cast_possible_wrap)]
    let half = half_u as isize;
    #[allow(clippy::cast_precision_loss)]
    let inv = 1.0 / ((k as f32) * (k as f32));
    let mut tmp = Vec::new();
    if tmp.try_reserve_exact(len).is_err() {
        return src.clone();
    }
    tmp.resize(len, 0.0_f32);
    let src_raw = src.as_raw();
    let x_inner_start = half_u.min(w);
    let x_inner_end = w.saturating_sub(half_u);
    for y in 0..h {
        let row = y * w;
        let src_row = &src_raw[row..row + w];
        let tmp_row = &mut tmp[row..row + w];
        for (x, slot) in tmp_row.iter_mut().enumerate().take(x_inner_start) {
            let mut acc = 0.0_f32;
            for dx in -half..=half {
                #[allow(clippy::cast_possible_wrap)]
                if let Some(ix) = B::map_index(x as isize + dx, w) {
                    acc += f32::from(src_row[ix]);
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
                let start = x - half_u;
                for &v in &src_row[start..start + k] {
                    acc += f32::from(v);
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
            for dx in -half..=half {
                #[allow(clippy::cast_possible_wrap)]
                if let Some(ix) = B::map_index(x as isize + dx, w) {
                    acc += f32::from(src_row[ix]);
                }
            }
            *slot = acc;
        }
    }
    let Ok(mut out) = GrayImage::try_new(src.width(), src.height()) else {
        return src.clone();
    };
    let mut row_acc = vec![0.0_f32; w];
    let out_raw = out.as_raw_mut();
    for y in 0..h {
        row_acc.fill(0.0);
        for dy in -half..=half {
            #[allow(clippy::cast_possible_wrap)]
            if let Some(ry) = B::map_index(y as isize + dy, h) {
                let tmp_row = &tmp[ry * w..(ry + 1) * w];
                for (acc, &v) in row_acc.iter_mut().zip(tmp_row) {
                    *acc += v;
                }
            }
        }
        let out_row = &mut out_raw[y * w..(y + 1) * w];
        for (dst, &acc) in out_row.iter_mut().zip(&row_acc) {
            *dst = to_u8(acc * inv);
        }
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

/// Contrast Limited Adaptive Histogram Equalization (CLAHE) on an 8-bit grayscale image.
#[must_use]
pub fn clahe(src: &GrayImage, grid_x: u32, grid_y: u32, clip_limit: f32) -> GrayImage {
    let w = src.width();
    let h = src.height();
    if w == 0 || h == 0 {
        return src.clone();
    }
    let wu = w as usize;
    let hu = h as usize;
    let gx = grid_x.clamp(1, w);
    let gy = grid_y.clamp(1, h);
    let gxu = gx as usize;
    let tile_w = (w as f32) / (gx as f32);
    let tile_h = (h as f32) / (gy as f32);
    let src_raw = src.as_raw();
    let mut luts = vec![[0u8; 256]; gxu * (gy as usize)];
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
                    hist[usize::from(v)] += 1;
                    total += 1;
                }
            }
            if total == 0 {
                continue;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let limit = ((clip_limit * total as f32 / 256.0).max(1.0)) as u32;
            // Iterative clip + redistribution so no bin exceeds `limit` until residual is unclippable
            for _ in 0..8 {
                let mut excess = 0u32;
                for bin in &mut hist {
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
                    *bin += redist + u32::from(i < rem);
                }
            }
            let mut cdf = 0u32;
            let lut = &mut luts[ty as usize * gxu + tx as usize];
            for (i, &bin) in hist.iter().enumerate() {
                cdf += bin;
                lut[i] = to_u8(cdf as f32 * 255.0 / total as f32);
            }
        }
    }
    let x_lut: Vec<(usize, usize, f32)> = (0..wu)
        .map(|x| {
            let fx = (x as f32 + 0.5) / tile_w - 0.5;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let tx0 = fx.floor().clamp(0.0, (gx - 1) as f32) as usize;
            let tx1 = (tx0 + 1).min(gxu - 1);
            let wx = (fx - tx0 as f32).clamp(0.0, 1.0);
            (tx0, tx1, wx)
        })
        .collect();
    let Ok(mut out) = GrayImage::try_new(w, h) else {
        return src.clone();
    };
    let out_raw = out.as_raw_mut();
    for y in 0..hu {
        let fy = (y as f32 + 0.5) / tile_h - 0.5;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ty0 = fy.floor().clamp(0.0, (gy - 1) as f32) as usize;
        let ty1 = (ty0 + 1).min(gy as usize - 1);
        let wy = (fy - ty0 as f32).clamp(0.0, 1.0);
        let row_y0 = ty0 * gxu;
        let row_y1 = ty1 * gxu;
        let srow = &src_raw[y * wu..(y + 1) * wu];
        let orow = &mut out_raw[y * wu..(y + 1) * wu];
        for (x, &(tx0, tx1, wx)) in x_lut.iter().enumerate() {
            let v = usize::from(srow[x]);
            let a = f32::from(luts[row_y0 + tx0][v]);
            let b = f32::from(luts[row_y0 + tx1][v]);
            let c = f32::from(luts[row_y1 + tx0][v]);
            let d = f32::from(luts[row_y1 + tx1][v]);
            let top = a * (1.0 - wx) + b * wx;
            let bot = c * (1.0 - wx) + d * wx;
            orow[x] = to_u8(top * (1.0 - wy) + bot * wy);
        }
    }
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
}
