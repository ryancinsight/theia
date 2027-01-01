//! Monomorphized antialiased resampling (`Nearest`, `Bilinear`, `Bicubic`, `BicubicKeys`, `Triangle`, `Area`) and pyramids.
//!
//! Migrates `ritk-photogrammetry/src/raster.rs` resampling kernels using compile-time
//! [`PixelFormat`] and [`ResampleKernel`] dispatch.

use theia_core::{
    Area, Bicubic, Bilinear, BorderMode, Clamp, GrayImage, Image, Nearest, PixelFormat, RgbImage,
    Triangle,
};

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn to_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Zero-sized tag identifying OpenCV-compatible Keys bicubic resampling (`a = -0.75`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BicubicKeys;

/// Monomorphized hybrid resampling kernel: uses exact fractional box-area averaging ([`Area`])
/// when shrinking (`new_w <= src.width() && new_h <= src.height()`) and dispatches at compile time
/// to `U` (default [`Bilinear`]) when enlarging on either axis.
pub struct AreaOr<U: ResampleKernel = Bilinear>(core::marker::PhantomData<U>);

impl<U: ResampleKernel> Copy for AreaOr<U> {}

#[allow(clippy::expl_impl_clone_on_copy)]
impl<U: ResampleKernel> Clone for AreaOr<U> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<U: ResampleKernel> Default for AreaOr<U> {
    fn default() -> Self {
        Self(core::marker::PhantomData)
    }
}

impl<U: ResampleKernel> PartialEq for AreaOr<U> {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<U: ResampleKernel> Eq for AreaOr<U> {}

impl<U: ResampleKernel> core::fmt::Debug for AreaOr<U> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("AreaOr")
            .field(&core::any::type_name::<U>())
            .finish()
    }
}

impl<U: ResampleKernel> ResampleKernel for AreaOr<U> {
    fn resample<P: PixelFormat>(src: &Image<u8, P>, new_w: u32, new_h: u32) -> Image<u8, P> {
        if new_w <= src.width() && new_h <= src.height() {
            Area::resample(src, new_w, new_h)
        } else {
            U::resample(src, new_w, new_h)
        }
    }
}

/// Compile-time resampling kernel strategy over packed 8-bit [`Image<u8, P>`].
pub trait ResampleKernel: Copy + Default + 'static {
    /// Resample `src` to `(new_w, new_h)` for any pixel format `P: PixelFormat`.
    #[must_use]
    fn resample<P: PixelFormat>(src: &Image<u8, P>, new_w: u32, new_h: u32) -> Image<u8, P>;
}

/// Monomorphized 2-D image resize over pixel format `P` and kernel `K`.
#[must_use]
pub fn resize<P: PixelFormat, K: ResampleKernel>(
    src: &Image<u8, P>,
    new_w: u32,
    new_h: u32,
) -> Image<u8, P> {
    K::resample(src, new_w, new_h)
}

impl ResampleKernel for Nearest {
    fn resample<P: PixelFormat>(src: &Image<u8, P>, new_w: u32, new_h: u32) -> Image<u8, P> {
        let Ok(mut out) = Image::<u8, P>::try_new(new_w, new_h) else {
            return src.clone();
        };
        let sw = src.width() as usize;
        let sh = src.height() as usize;
        let dw = new_w as usize;
        let dh = new_h as usize;
        if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
            return out;
        }
        let ch = P::CHANNELS;
        let src_raw = src.as_raw();
        let out_raw = out.as_raw_mut();
        let x_map: Vec<usize> = (0..dw)
            .map(|x| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let sx = ((x as f64 + 0.5) * sw as f64 / dw as f64)
                    .floor()
                    .clamp(0.0, (sw - 1) as f64) as usize;
                sx * ch
            })
            .collect();
        for y in 0..dh {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let sy = ((y as f64 + 0.5) * sh as f64 / dh as f64)
                .floor()
                .clamp(0.0, (sh - 1) as f64) as usize;
            let srow = &src_raw[sy * sw * ch..(sy + 1) * sw * ch];
            let orow = &mut out_raw[y * dw * ch..(y + 1) * dw * ch];
            for (x, &sx_off) in x_map.iter().enumerate() {
                let d_off = x * ch;
                orow[d_off..d_off + ch].copy_from_slice(&srow[sx_off..sx_off + ch]);
            }
        }
        out
    }
}

impl ResampleKernel for Bilinear {
    fn resample<P: PixelFormat>(src: &Image<u8, P>, new_w: u32, new_h: u32) -> Image<u8, P> {
        let Ok(mut out) = Image::<u8, P>::try_new(new_w, new_h) else {
            return src.clone();
        };
        let sw = src.width() as usize;
        let sh = src.height() as usize;
        let dw = new_w as usize;
        let dh = new_h as usize;
        if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
            return out;
        }
        let ch = P::CHANNELS;
        let sx_scale = sw as f64 / dw as f64;
        let sy_scale = sh as f64 / dh as f64;
        let src_raw = src.as_raw();
        let out_raw = out.as_raw_mut();
        let x_lut: Vec<(usize, usize, f64)> = (0..dw)
            .map(|x| {
                let fx = (x as f64 + 0.5) * sx_scale - 0.5;
                let fl = fx.floor();
                let wx = fx - fl;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let x0 = fl.clamp(0.0, (sw - 1) as f64) as usize;
                let x1 = (if fl < 0.0 { 0 } else { x0 + 1 }).min(sw - 1);
                (x0 * ch, x1 * ch, wx)
            })
            .collect();
        for y in 0..dh {
            let fy = (y as f64 + 0.5) * sy_scale - 0.5;
            let fl = fy.floor();
            let wy = fy - fl;
            let inv_wy = 1.0 - wy;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let y0 = fl.clamp(0.0, (sh - 1) as f64) as usize;
            let y1 = (if fl < 0.0 { 0 } else { y0 + 1 }).min(sh - 1);
            let srow0 = &src_raw[y0 * sw * ch..(y0 + 1) * sw * ch];
            let srow1 = &src_raw[y1 * sw * ch..(y1 + 1) * sw * ch];
            let orow = &mut out_raw[y * dw * ch..(y + 1) * dw * ch];
            for (x, &(x0_off, x1_off, wx)) in x_lut.iter().enumerate() {
                let inv_wx = 1.0 - wx;
                let d_off = x * ch;
                for c in 0..ch {
                    let p00 = f64::from(srow0[x0_off + c]);
                    let p10 = f64::from(srow0[x1_off + c]);
                    let p01 = f64::from(srow1[x0_off + c]);
                    let p11 = f64::from(srow1[x1_off + c]);
                    let top = p00 * inv_wx + p10 * wx;
                    let bot = p01 * inv_wx + p11 * wx;
                    orow[d_off + c] = to_u8(top * inv_wy + bot * wy);
                }
            }
        }
        out
    }
}

impl ResampleKernel for Area {
    fn resample<P: PixelFormat>(src: &Image<u8, P>, new_w: u32, new_h: u32) -> Image<u8, P> {
        if new_w == src.width() && new_h == src.height() {
            return src.clone();
        }
        let Ok(mut out) = Image::<u8, P>::try_new(new_w, new_h) else {
            return src.clone();
        };
        let sw = src.width() as usize;
        let sh = src.height() as usize;
        let dw = new_w as usize;
        let dh = new_h as usize;
        if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
            return out;
        }
        let ch = P::CHANNELS;
        let sx = sw as f64 / dw as f64;
        let sy = sh as f64 / dh as f64;
        let src_raw = src.as_raw();
        let out_raw = out.as_raw_mut();
        // Precompute horizontal overlap span `(ix0, ix1, wx_first, wx_last)` once.
        let x_lut: Vec<(usize, usize, f64, f64)> = (0..dw)
            .map(|x| {
                let x0 = x as f64 * sx;
                let x1 = x0 + sx;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let ix0 = x0.floor() as usize;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let ix1 = (x1.ceil() as usize).min(sw);
                let wx_first = (x1.min(ix0 as f64 + 1.0) - x0.max(ix0 as f64)).max(0.0);
                let wx_last = if ix1 > ix0 + 1 {
                    let last = ix1 - 1;
                    (x1.min(last as f64 + 1.0) - x0.max(last as f64)).max(0.0)
                } else {
                    wx_first
                };
                (ix0, ix1, wx_first, wx_last)
            })
            .collect();
        let mut heap_sum = if ch > 4 {
            vec![0.0_f64; ch]
        } else {
            Vec::new()
        };
        for y in 0..dh {
            let y0 = y as f64 * sy;
            let y1 = y0 + sy;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let iy0 = y0.floor() as usize;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let iy1 = (y1.ceil() as usize).min(sh);
            let orow = &mut out_raw[y * dw * ch..(y + 1) * dw * ch];
            for (x, &(ix0, ix1, wx_first, wx_last)) in x_lut.iter().enumerate() {
                let mut stack_sum = [0.0_f64; 4];
                let sum = if ch <= 4 {
                    &mut stack_sum[..ch]
                } else {
                    heap_sum.fill(0.0);
                    &mut heap_sum[..ch]
                };
                let mut area = 0.0_f64;
                for j in iy0..iy1 {
                    let wy = (y1.min(j as f64 + 1.0) - y0.max(j as f64)).max(0.0);
                    let srow = &src_raw[j * sw * ch..(j + 1) * sw * ch];
                    for i in ix0..ix1 {
                        let wx = if i == ix0 {
                            wx_first
                        } else if i + 1 == ix1 {
                            wx_last
                        } else {
                            1.0
                        };
                        let wt = wx * wy;
                        let s_off = i * ch;
                        for (acc, &v) in sum.iter_mut().zip(&srow[s_off..s_off + ch]) {
                            *acc += f64::from(v) * wt;
                        }
                        area += wt;
                    }
                }
                let inv = if area > 0.0 { 1.0 / area } else { 0.0 };
                let d_off = x * ch;
                for (dst_c, &acc) in orow[d_off..d_off + ch].iter_mut().zip(sum.iter()) {
                    *dst_c = to_u8(acc * inv);
                }
            }
        }
        out
    }
}

impl ResampleKernel for Triangle {
    fn resample<P: PixelFormat>(src: &Image<u8, P>, new_w: u32, new_h: u32) -> Image<u8, P> {
        if new_w == src.width() && new_h == src.height() {
            return src.clone();
        }
        let raw = resize_triangle_channels(
            src.as_raw(),
            src.width(),
            src.height(),
            new_w,
            new_h,
            P::CHANNELS,
        );
        Image::<u8, P>::from_raw(new_w, new_h, raw).unwrap_or_else(|_| src.clone())
    }
}

fn resample_bicubic_param<P: PixelFormat>(
    src: &Image<u8, P>,
    new_w: u32,
    new_h: u32,
    a: f64,
) -> Image<u8, P> {
    let cubic = |x: f64| -> f64 {
        let t = x.abs();
        if t < 1.0 {
            (a + 2.0) * t * t * t - (a + 3.0) * t * t + 1.0
        } else if t < 2.0 {
            a * t * t * t - 5.0 * a * t * t + 8.0 * a * t - 4.0 * a
        } else {
            0.0
        }
    };
    let Ok(mut out) = Image::<u8, P>::try_new(new_w, new_h) else {
        return src.clone();
    };
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let dw = new_w as usize;
    let dh = new_h as usize;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    let ch = P::CHANNELS;
    let sx_scale = sw as f64 / dw as f64;
    let sy_scale = sh as f64 / dh as f64;
    let src_raw = src.as_raw();
    let out_raw = out.as_raw_mut();
    let x_lut: Vec<([usize; 4], [f64; 4])> = (0..dw)
        .map(|x| {
            let fx = (x as f64 + 0.5) * sx_scale - 0.5;
            #[allow(clippy::cast_possible_truncation)]
            let x0 = fx.floor() as isize;
            let mut idx = [0usize; 4];
            let mut wts = [0.0_f64; 4];
            for (k, i) in (-1_isize..=2).enumerate() {
                idx[k] = Clamp::map_index(x0 + i, sw).unwrap_or(0) * ch;
                #[allow(clippy::cast_precision_loss)]
                {
                    wts[k] = cubic(fx - (x0 + i) as f64);
                }
            }
            (idx, wts)
        })
        .collect();
    let mut heap_sum = if ch > 4 {
        vec![0.0_f64; ch]
    } else {
        Vec::new()
    };
    for y in 0..dh {
        let fy = (y as f64 + 0.5) * sy_scale - 0.5;
        #[allow(clippy::cast_possible_truncation)]
        let y0 = fy.floor() as isize;
        let mut y_rows = [0usize; 4];
        let mut y_wts = [0.0_f64; 4];
        for (k, j) in (-1_isize..=2).enumerate() {
            y_rows[k] = Clamp::map_index(y0 + j, sh).unwrap_or(0) * sw * ch;
            #[allow(clippy::cast_precision_loss)]
            {
                y_wts[k] = cubic(fy - (y0 + j) as f64);
            }
        }
        let orow = &mut out_raw[y * dw * ch..(y + 1) * dw * ch];
        for (x, &(x_idx, x_wts)) in x_lut.iter().enumerate() {
            let mut stack_sum = [0.0_f64; 4];
            let sum = if ch <= 4 {
                &mut stack_sum[..ch]
            } else {
                heap_sum.fill(0.0);
                &mut heap_sum[..ch]
            };
            let mut wsum = 0.0_f64;
            for ky in 0..4 {
                let wy = y_wts[ky];
                let srow = &src_raw[y_rows[ky]..y_rows[ky] + sw * ch];
                for kx in 0..4 {
                    let wt = wy * x_wts[kx];
                    let s_off = x_idx[kx];
                    for (s, &v) in sum.iter_mut().zip(&srow[s_off..s_off + ch]) {
                        *s += f64::from(v) * wt;
                    }
                    wsum += wt;
                }
            }
            let inv = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 0.0 };
            let d_off = x * ch;
            for (dst_c, &acc) in orow[d_off..d_off + ch].iter_mut().zip(sum.iter()) {
                *dst_c = to_u8(acc * inv);
            }
        }
    }
    out
}

impl ResampleKernel for Bicubic {
    fn resample<P: PixelFormat>(src: &Image<u8, P>, new_w: u32, new_h: u32) -> Image<u8, P> {
        resample_bicubic_param(src, new_w, new_h, -0.5)
    }
}

impl ResampleKernel for BicubicKeys {
    fn resample<P: PixelFormat>(src: &Image<u8, P>, new_w: u32, new_h: u32) -> Image<u8, P> {
        resample_bicubic_param(src, new_w, new_h, -0.75)
    }
}

/// Resize an [`RgbImage`] with nearest-neighbor sampling.
#[must_use]
pub fn resize_nearest_rgb(src: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    resize::<_, Nearest>(src, new_w, new_h)
}

/// Resize a [`GrayImage`] with nearest-neighbor sampling.
#[must_use]
pub fn resize_nearest_gray(src: &GrayImage, new_w: u32, new_h: u32) -> GrayImage {
    resize::<_, Nearest>(src, new_w, new_h)
}

/// Resize an [`RgbImage`] using bilinear interpolation (`OpenCV` pixel-center convention).
#[must_use]
pub fn resize_bilinear_rgb(src: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    resize::<_, Bilinear>(src, new_w, new_h)
}

/// Resize an [`RgbImage`] using exact fractional-overlap box-area averaging (`INTER_AREA`).
#[must_use]
pub fn resize_area_rgb(src: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    resize::<_, Area>(src, new_w, new_h)
}

/// Resize a [`GrayImage`] using exact fractional-overlap box-area averaging (`INTER_AREA`).
#[must_use]
pub fn resize_area_gray(src: &GrayImage, new_w: u32, new_h: u32) -> GrayImage {
    resize::<_, Area>(src, new_w, new_h)
}

/// Resize an [`RgbImage`] using a two-pass separable antialiased triangle/tent filter.
#[must_use]
pub fn resize_triangle_rgb(src: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    resize::<_, Triangle>(src, new_w, new_h)
}

/// Resize a [`GrayImage`] using a two-pass separable antialiased triangle/tent filter.
#[must_use]
pub fn resize_triangle_gray(src: &GrayImage, new_w: u32, new_h: u32) -> GrayImage {
    resize::<_, Triangle>(src, new_w, new_h)
}

/// Resize an [`RgbImage`] using Catmull-Rom bicubic interpolation (`a = -0.5`; use [`BicubicKeys`] for `OpenCV` `a = -0.75`).
#[must_use]
pub fn resize_bicubic_rgb(src: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    resize::<_, Bicubic>(src, new_w, new_h)
}

fn triangle_weights(src_len: u32, dst_len: u32) -> Vec<(usize, Vec<f64>)> {
    let ratio = f64::from(src_len) / f64::from(dst_len);
    let scale = ratio.max(1.0);
    let radius = scale;
    let mut taps = Vec::with_capacity(dst_len as usize);
    for d in 0..dst_len {
        let center = (f64::from(d) + 0.5) * ratio;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let start = (center - radius).floor().max(0.0) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let end = ((center + radius).ceil() as usize).min(src_len as usize);
        let mut w = Vec::with_capacity(end.saturating_sub(start));
        let mut sum = 0.0_f64;
        for s in start..end {
            #[allow(clippy::cast_precision_loss)]
            let dist = ((s as f64 + 0.5) - center).abs() / scale;
            let wt = (1.0 - dist).max(0.0);
            w.push(wt);
            sum += wt;
        }
        if sum > 0.0 {
            for v in &mut w {
                *v /= sum;
            }
        }
        taps.push((start, w));
    }
    taps
}

fn resize_triangle_channels(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    ch: usize,
) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        let Some(len) = (dst_w as usize)
            .checked_mul(dst_h as usize)
            .and_then(|n| n.checked_mul(ch))
        else {
            return Vec::new();
        };
        return vec![0u8; len];
    }
    let Some(tmp_len) = (src_h as usize)
        .checked_mul(dst_w as usize)
        .and_then(|n| n.checked_mul(ch))
    else {
        return Vec::new();
    };
    let Some(out_len) = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|n| n.checked_mul(ch))
    else {
        return Vec::new();
    };
    let x_taps = triangle_weights(src_w, dst_w);
    let y_taps = triangle_weights(src_h, dst_h);
    let mut tmp = vec![0.0_f64; tmp_len];
    for y in 0..src_h as usize {
        for (x, (start, weights)) in x_taps.iter().enumerate() {
            for c in 0..ch {
                let mut acc = 0.0_f64;
                for (k, &wt) in weights.iter().enumerate() {
                    let idx = (y * src_w as usize + start + k) * ch + c;
                    acc += f64::from(src.get(idx).copied().unwrap_or(0)) * wt;
                }
                if let Some(slot) = tmp.get_mut((y * dst_w as usize + x) * ch + c) {
                    *slot = acc;
                }
            }
        }
    }
    let mut out = vec![0u8; out_len];
    for (y, (start, weights)) in y_taps.iter().enumerate() {
        for x in 0..dst_w as usize {
            for c in 0..ch {
                let mut acc = 0.0_f64;
                for (k, &wt) in weights.iter().enumerate() {
                    let idx = ((start + k) * dst_w as usize + x) * ch + c;
                    acc += tmp.get(idx).copied().unwrap_or(0.0) * wt;
                }
                if let Some(slot) = out.get_mut((y * dst_w as usize + x) * ch + c) {
                    *slot = to_u8(acc);
                }
            }
        }
    }
    out
}

/// Build a grayscale Gaussian pyramid with `levels` levels (each half the previous).
#[must_use]
pub fn gaussian_pyramid(base: &GrayImage, levels: usize) -> Vec<GrayImage> {
    let mut pyr = Vec::with_capacity(levels.min(32));
    if levels == 0 {
        return pyr;
    }
    pyr.push(base.clone());
    for _ in 1..levels {
        let Some(prev) = pyr.last() else { break };
        if prev.width() < 2 || prev.height() < 2 {
            break;
        }
        pyr.push(downsample_half_gray::<Clamp>(prev));
    }
    pyr
}

fn downsample_half_gray<B: BorderMode>(src: &GrayImage) -> GrayImage {
    const K: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let w = src.width() / 2;
    let h = src.height() / 2;
    let wu = w as usize;
    let hu = h as usize;
    let Ok(mut dst) = GrayImage::try_new(w, h) else {
        return src.clone();
    };
    let src_raw = src.as_raw();
    let dst_raw = dst.as_raw_mut();
    for y in 0..hu {
        let y_int = y >= 1 && y * 2 + 2 < sh;
        for x in 0..wu {
            let mut sum = 0.0_f32;
            if y_int && x >= 1 && x * 2 + 2 < sw {
                let sy0 = y * 2 - 2;
                let sx0 = x * 2 - 2;
                for (ky, &wy) in K.iter().enumerate() {
                    let srow = &src_raw[(sy0 + ky) * sw + sx0..(sy0 + ky) * sw + sx0 + 5];
                    let mut row_s = 0.0_f32;
                    for (&wx, &v) in K.iter().zip(srow) {
                        row_s += wx * f32::from(v);
                    }
                    sum += wy * row_s;
                }
            } else {
                for (ky, &wy) in K.iter().enumerate() {
                    for (kx, &wx) in K.iter().enumerate() {
                        #[allow(clippy::cast_possible_wrap)]
                        let sx = (x * 2) as isize + kx as isize - 2;
                        #[allow(clippy::cast_possible_wrap)]
                        let sy = (y * 2) as isize + ky as isize - 2;
                        sum += wy * wx * f32::from(src.sample_border::<B>(sx, sy, 0));
                    }
                }
            }
            dst_raw[y * wu + x] = to_u8(f64::from(sum) / 256.0);
        }
    }
    dst
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn area_resize_preserves_constant_image() {
        let src = RgbImage::from_pixel(64, 48, &[42, 128, 210]).unwrap();
        let dst = resize_area_rgb(&src, 17, 13);
        assert_eq!(dst.dimensions(), (17, 13));
        assert_eq!(dst.pixel(8, 6).unwrap(), &[42, 128, 210]);
        let g = GrayImage::from_pixel(64, 48, &[123]).unwrap();
        assert_eq!(resize_area_gray(&g, 17, 13).pixel(8, 6).unwrap(), &[123]);
    }

    #[test]
    fn triangle_and_bicubic_preserve_constant_image() {
        let src = RgbImage::from_pixel(32, 24, &[10, 100, 200]).unwrap();
        let t = resize_triangle_rgb(&src, 16, 12);
        let b = resize_bicubic_rgb(&src, 48, 36);
        let k = resize::<_, BicubicKeys>(&src, 48, 36);
        assert_eq!(t.pixel(8, 6).unwrap(), &[10, 100, 200]);
        assert_eq!(b.pixel(24, 18).unwrap(), &[10, 100, 200]);
        assert_eq!(k.pixel(24, 18).unwrap(), &[10, 100, 200]);
    }

    #[test]
    fn area_or_dispatches_area_on_shrink_and_upsampler_on_enlarge() {
        let (w, h) = (32u32, 24u32);
        let mut raw = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let edge = if x >= 16 { 180u8 } else { 30u8 };
                raw.push((x * 7).min(255) as u8);
                raw.push((y * 10).min(255) as u8);
                raw.push(edge);
            }
        }
        let src = RgbImage::from_raw(w, h, raw).unwrap();

        // Downsample: matches Area identically.
        let shrunk_hybrid = resize::<_, AreaOr>(&src, 17, 13);
        let shrunk_area = resize::<_, Area>(&src, 17, 13);
        assert_eq!(shrunk_hybrid.as_raw(), shrunk_area.as_raw());

        // Upsample: dispatches to compile-time upsampler U identically.
        assert_eq!(
            resize::<_, AreaOr>(&src, 48, 36).as_raw(),
            resize::<_, Bilinear>(&src, 48, 36).as_raw()
        );
        assert_eq!(
            resize::<_, AreaOr<Bicubic>>(&src, 48, 36).as_raw(),
            resize::<_, Bicubic>(&src, 48, 36).as_raw()
        );
        assert_eq!(
            resize::<_, AreaOr<BicubicKeys>>(&src, 48, 36).as_raw(),
            resize::<_, BicubicKeys>(&src, 48, 36).as_raw()
        );

        // Mixed axis (shrink X, enlarge Y): dispatches to U.
        assert_eq!(
            resize::<_, AreaOr>(&src, 16, 36).as_raw(),
            resize::<_, Bilinear>(&src, 16, 36).as_raw()
        );

        // Identity: exact copy of src.
        assert_eq!(resize::<_, AreaOr>(&src, w, h).as_raw(), src.as_raw());
    }

    #[test]
    fn area_exact_rational_boundary_no_reciprocal_shift() {
        let (sw, sh) = (310u32, 4u32);
        let mut raw = Vec::with_capacity((sw * sh) as usize);
        for _y in 0..sh {
            for x in 0..sw {
                raw.push(if x <= 154 { 200 } else { 40 });
            }
        }
        let src = GrayImage::from_raw(sw, sh, raw).unwrap();
        let dst = resize::<_, Area>(&src, 416, sh);
        // Column 208 maps to [208 * 310/416, 209 * 310/416] = [155.0, 155.745],
        // strictly inside source pixel 155 (value 40), avoiding 1-ULP reciprocal floor to 154.
        for y in 0..sh {
            assert_eq!(dst.pixel(208, y).unwrap(), &[40]);
        }
    }
}
