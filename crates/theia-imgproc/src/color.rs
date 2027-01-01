//! Unified color-space conversions (`Rec. 709`, sRGB↔Linear, HSV, CIE Lab, `YCbCr`, Bayer).
//!
//! Unifies the inconsistent luminance formulas found between `raster.rs` and
//! `features.rs` (`ritk#1869`).

use theia_core::{GrayImage, Result, RgbImage};

/// Convert RGB8 to 8-bit grayscale using exact Rec. 709 luma weights (`0.2126 R + 0.7152 G + 0.0722 B`).
///
/// # Errors
/// Returns [`theia_core::TheiaError`] on buffer overflow.
pub fn rgb_to_gray_rec709(rgb: &RgbImage) -> Result<GrayImage> {
    let n = rgb.width() as usize * rgb.height() as usize;
    let mut out = Vec::with_capacity(n);
    for c in rgb.as_raw().chunks_exact(3) {
        let luma = (2126_u32 * u32::from(c[0])
            + 7152_u32 * u32::from(c[1])
            + 722_u32 * u32::from(c[2])
            + 5000)
            / 10_000;
        #[allow(clippy::cast_possible_truncation)]
        out.push(luma.min(255) as u8);
    }
    GrayImage::from_raw(rgb.width(), rgb.height(), out)
}

/// Convert RGB8 to `f32` grayscale using exact Rec. 709 luma weights in `[0, 255]`.
#[must_use]
pub fn rgb_to_gray_rec709_f32(rgb: &RgbImage) -> Vec<f32> {
    rgb.as_raw()
        .chunks_exact(3)
        .map(|c| 0.2126 * f32::from(c[0]) + 0.7152 * f32::from(c[1]) + 0.0722 * f32::from(c[2]))
        .collect()
}

/// Convert a single sRGB channel in `[0, 1]` to linear light.
#[inline]
#[must_use]
pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert a single linear light channel in `[0, 1]` to sRGB.
#[inline]
#[must_use]
pub fn linear_to_srgb(c: f64) -> f64 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert RGB in `[0, 1]` to HSV `(H in [0, 360), S in [0, 1], V in [0, 1])`.
#[must_use]
pub fn rgb_to_hsv(r: f64, g: f64, b: f64) -> [f64; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let h = if delta <= 1e-12 {
        0.0
    } else if (max - r).abs() <= 1e-12 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (max - g).abs() <= 1e-12 {
        60.0 * ((b - r) / delta + 2.0)
    } else {
        60.0 * ((r - g) / delta + 4.0)
    };
    let h = if h >= 360.0 || !h.is_finite() { 0.0 } else { h };
    let s = if max <= 1e-12 { 0.0 } else { delta / max };
    [h, s, max]
}

/// Convert HSV `(H in [0, 360), S in [0, 1], V in [0, 1])` to RGB in `[0, 1]`.
#[must_use]
pub fn hsv_to_rgb(h: f64, s: f64, v: f64) -> [f64; 3] {
    let h = h.rem_euclid(360.0);
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0).rem_euclid(2.0) - 1.0).abs());
    let m = v - c;
    let (r1, g1, b1) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    [r1 + m, g1 + m, b1 + m]
}

/// Convert sRGB `[0, 1]` to CIE `L*a*b*` (D65 white point).
#[must_use]
pub fn rgb_to_lab(r: f64, g: f64, b: f64) -> [f64; 3] {
    let f = |t: f64| -> f64 {
        let delta = 6.0 / 29.0;
        if t > delta * delta * delta {
            t.cbrt()
        } else {
            t / (3.0 * delta * delta) + 4.0 / 29.0
        }
    };
    let rl = srgb_to_linear(r);
    let gl = srgb_to_linear(g);
    let bl = srgb_to_linear(b);
    let x = (0.412_456_4 * rl + 0.357_576_1 * gl + 0.180_437_5 * bl) / 0.950_47;
    let y = 0.212_672_9 * rl + 0.715_152_2 * gl + 0.072_175_0 * bl;
    let z = (0.019_333_9 * rl + 0.119_192_0 * gl + 0.950_304_1 * bl) / 1.088_83;
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Convert CIE `L*a*b*` (D65 white point) to sRGB `[0, 1]`.
#[must_use]
pub fn lab_to_rgb(l: f64, a: f64, b_ch: f64) -> [f64; 3] {
    let finv = |t: f64| -> f64 {
        let delta = 6.0 / 29.0;
        if t > delta {
            t * t * t
        } else {
            3.0 * delta * delta * (t - 4.0 / 29.0)
        }
    };
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b_ch / 200.0;
    let x = 0.950_47 * finv(fx);
    let y = finv(fy);
    let z = 1.088_83 * finv(fz);
    let rl = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    let gl = -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z;
    let bl = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;
    [
        linear_to_srgb(rl.clamp(0.0, 1.0)),
        linear_to_srgb(gl.clamp(0.0, 1.0)),
        linear_to_srgb(bl.clamp(0.0, 1.0)),
    ]
}

/// Convert RGB8 to BT.601 `YCbCr` (`[Y, Cb, Cr]`).
#[must_use]
pub fn rgb_to_ycbcr(r: u8, g: u8, b: u8) -> [f64; 3] {
    let rf = f64::from(r);
    let gf = f64::from(g);
    let bf = f64::from(b);
    let y = 0.299 * rf + 0.587 * gf + 0.114 * bf;
    let cb = (bf - y) * 0.564 + 128.0;
    let cr = (rf - y) * 0.713 + 128.0;
    [y, cb, cr]
}

/// Convert RGB8 to BT.601 `YCrCb` (`[Y, Cr, Cb]` matching `OpenCV` `COLOR_RGB2YCrCb`).
#[must_use]
pub fn rgb_to_ycrcb(r: u8, g: u8, b: u8) -> [f64; 3] {
    let [y, cb, cr] = rgb_to_ycbcr(r, g, b);
    [y, cr, cb]
}

/// Bilinear demosaicing of an 8-bit `RGGB` Bayer mosaic into an [`RgbImage`].
///
/// # Errors
/// Returns [`theia_core::TheiaError`] if allocation overflows.
pub fn demosaic_bayer_rggb(raw: &GrayImage) -> Result<RgbImage> {
    let w = raw.width();
    let h = raw.height();
    let mut out = RgbImage::try_new(w, h)?;
    let reflect101 = |i: i32, len: i32| -> i32 {
        if len <= 1 {
            return 0;
        }
        let period = 2 * (len - 1);
        let m = i.rem_euclid(period);
        if m >= len { period - m } else { m }
    };
    let at = |x: i32, y: i32| -> f32 {
        #[allow(clippy::cast_possible_wrap)]
        let cx = reflect101(x, w as i32);
        #[allow(clippy::cast_possible_wrap)]
        let cy = reflect101(y, h as i32);
        #[allow(clippy::cast_sign_loss)]
        f32::from(raw.pixel(cx as u32, cy as u32).map_or(0, |p| p[0]))
    };
    let clamp_u8 = |v: f32| -> u8 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            v.round().clamp(0.0, 255.0) as u8
        }
    };
    for y in 0..h {
        for x in 0..w {
            #[allow(clippy::cast_possible_wrap)]
            let (xi, yi) = (x as i32, y as i32);
            let (r, g, b) = match (y % 2, x % 2) {
                (0, 0) => (
                    at(xi, yi),
                    0.25 * (at(xi - 1, yi) + at(xi + 1, yi) + at(xi, yi - 1) + at(xi, yi + 1)),
                    0.25 * (at(xi - 1, yi - 1)
                        + at(xi + 1, yi - 1)
                        + at(xi - 1, yi + 1)
                        + at(xi + 1, yi + 1)),
                ),
                (0, 1) => (
                    0.5 * (at(xi - 1, yi) + at(xi + 1, yi)),
                    at(xi, yi),
                    0.5 * (at(xi, yi - 1) + at(xi, yi + 1)),
                ),
                (1, 0) => (
                    0.5 * (at(xi, yi - 1) + at(xi, yi + 1)),
                    at(xi, yi),
                    0.5 * (at(xi - 1, yi) + at(xi + 1, yi)),
                ),
                _ => (
                    0.25 * (at(xi - 1, yi - 1)
                        + at(xi + 1, yi - 1)
                        + at(xi - 1, yi + 1)
                        + at(xi + 1, yi + 1)),
                    0.25 * (at(xi - 1, yi) + at(xi + 1, yi) + at(xi, yi - 1) + at(xi, yi + 1)),
                    at(xi, yi),
                ),
            };
            out.set_pixel(x, y, &[clamp_u8(r), clamp_u8(g), clamp_u8(b)]);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn hsv_and_lab_roundtrip() {
        for &(r, g, b) in &[(0.8, 0.2, 0.3), (0.1, 0.7, 0.4), (0.5, 0.5, 0.5)] {
            let [h, s, v] = rgb_to_hsv(r, g, b);
            let [r2, g2, b2] = hsv_to_rgb(h, s, v);
            assert!((r - r2).abs() < 1e-10 && (g - g2).abs() < 1e-10 && (b - b2).abs() < 1e-10);

            let [l, a, bc] = rgb_to_lab(r, g, b);
            let [rl, gl, bl] = lab_to_rgb(l, a, bc);
            assert!(
                (r - rl).abs() < 1e-4 && (g - gl).abs() < 1e-4 && (b - bl).abs() < 1e-4,
                "Lab roundtrip err: ({r},{g},{b}) vs ({rl},{gl},{bl})"
            );
        }
        let [h_wrap, _, _] = rgb_to_hsv(1.0, 0.0, 1e-17);
        assert!((0.0..360.0).contains(&h_wrap), "h_wrap={h_wrap}");
        assert_eq!(h_wrap.to_bits(), 0.0_f64.to_bits());
    }
}
