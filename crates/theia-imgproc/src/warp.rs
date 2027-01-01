//! Geometric warps (`warp_with`, `warp_affine`, `warp_perspective`, `remap`, `init_undistort_rectify_map`).

use leto::{FixedMatrix, Point2, Vector3};
use theia_core::{
    Bilinear, BorderMode, CameraModel, GrayImage, Image, Nearest, Pinhole, PixelFormat,
};

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn to_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Compile-time pixel sampling kernel for [`warp_with`].
pub trait WarpSampler: Copy + Default {
    /// Sample `src` at floating-point coordinate `(fx, fy)` into `out_px` (`len == P::CHANNELS`).
    fn sample_into<P: PixelFormat, B: BorderMode>(
        src: &Image<u8, P>,
        fx: f64,
        fy: f64,
        out_px: &mut [u8],
    );
}

impl WarpSampler for Nearest {
    #[inline]
    fn sample_into<P: PixelFormat, B: BorderMode>(
        src: &Image<u8, P>,
        fx: f64,
        fy: f64,
        out_px: &mut [u8],
    ) {
        if !fx.is_finite() || !fy.is_finite() {
            out_px.fill(0);
            return;
        }
        let max_c = (isize::MAX / 2) as f64;
        #[allow(clippy::cast_possible_truncation)]
        let xi = fx.round().clamp(-max_c, max_c) as isize;
        #[allow(clippy::cast_possible_truncation)]
        let yi = fy.round().clamp(-max_c, max_c) as isize;
        for (c, dst) in out_px.iter_mut().enumerate().take(P::CHANNELS) {
            *dst = src.sample_border::<B>(xi, yi, c);
        }
    }
}

impl WarpSampler for Bilinear {
    #[inline]
    fn sample_into<P: PixelFormat, B: BorderMode>(
        src: &Image<u8, P>,
        fx: f64,
        fy: f64,
        out_px: &mut [u8],
    ) {
        if !fx.is_finite() || !fy.is_finite() {
            out_px.fill(0);
            return;
        }
        let max_c = (isize::MAX / 2) as f64;
        let fx_floor = fx.floor();
        let fy_floor = fy.floor();
        #[allow(clippy::cast_possible_truncation)]
        let x0 = fx_floor.clamp(-max_c, max_c) as isize;
        #[allow(clippy::cast_possible_truncation)]
        let y0 = fy_floor.clamp(-max_c, max_c) as isize;
        let x1 = x0.saturating_add(1);
        let y1 = y0.saturating_add(1);
        let wx = (fx - fx_floor).clamp(0.0, 1.0);
        let wy = (fy - fy_floor).clamp(0.0, 1.0);
        for (c, dst) in out_px.iter_mut().enumerate().take(P::CHANNELS) {
            let p00 = f64::from(src.sample_border::<B>(x0, y0, c));
            let p10 = f64::from(src.sample_border::<B>(x1, y0, c));
            let p01 = f64::from(src.sample_border::<B>(x0, y1, c));
            let p11 = f64::from(src.sample_border::<B>(x1, y1, c));
            let top = p00 * (1.0 - wx) + p10 * wx;
            let bot = p01 * (1.0 - wx) + p11 * wx;
            *dst = to_u8(top * (1.0 - wy) + bot * wy);
        }
    }
}

/// Compile-time inverse coordinate generator for [`warp_with`].
pub trait CoordSource {
    /// Return the source pixel coordinate `(fx, fy)` for destination pixel `(x, y)`,
    /// or `None` to write zeros.
    fn map(&self, x: u32, y: u32) -> Option<(f64, f64)>;
}

/// Explicit per-pixel floating-point lookup coordinate maps `(map_x, map_y)`.
#[derive(Clone, Copy, Debug)]
pub struct LookupMap<'a> {
    /// Horizontal source coordinates (row-major `out_w * out_h`).
    pub map_x: &'a [f32],
    /// Vertical source coordinates (row-major `out_w * out_h`).
    pub map_y: &'a [f32],
    /// Output image width used to index the lookup slices.
    pub width: u32,
}

impl CoordSource for LookupMap<'_> {
    #[inline]
    fn map(&self, x: u32, y: u32) -> Option<(f64, f64)> {
        let idx = y as usize * self.width as usize + x as usize;
        let fx = f64::from(self.map_x.get(idx).copied()?);
        let fy = f64::from(self.map_y.get(idx).copied()?);
        (fx.is_finite() && fy.is_finite()).then_some((fx, fy))
    }
}

/// Pre-inverted 2×3 affine coordinate source.
#[derive(Clone, Copy, Debug)]
pub struct AffineInv {
    /// Inverse 2×3 affine matrix mapping destination `(x, y, 1)` to source `(fx, fy)`.
    pub m_inv: [[f64; 3]; 2],
}

impl AffineInv {
    /// Invert a forward 2×3 affine matrix `m`, returning `None` if singular.
    #[must_use]
    pub fn from_forward(m: [[f64; 3]; 2]) -> Option<Self> {
        if !m.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let fro_sq = m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[1][0] * m[1][0] + m[1][1] * m[1][1];
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        if !fro_sq.is_finite() || fro_sq <= 0.0 || !det.is_finite() || det.abs() <= 1e-12 * fro_sq {
            return None;
        }
        let inv_det = 1.0 / det;
        let a00 = m[1][1] * inv_det;
        let a01 = -m[0][1] * inv_det;
        let a10 = -m[1][0] * inv_det;
        let a11 = m[0][0] * inv_det;
        let a02 = -(a00 * m[0][2] + a01 * m[1][2]);
        let a12 = -(a10 * m[0][2] + a11 * m[1][2]);
        let m_inv = [[a00, a01, a02], [a10, a11, a12]];
        m_inv
            .iter()
            .flatten()
            .all(|v| v.is_finite())
            .then_some(Self { m_inv })
    }
}

impl CoordSource for AffineInv {
    #[inline]
    fn map(&self, x: u32, y: u32) -> Option<(f64, f64)> {
        let xf = f64::from(x);
        let yf = f64::from(y);
        let fx = self.m_inv[0][0] * xf + self.m_inv[0][1] * yf + self.m_inv[0][2];
        let fy = self.m_inv[1][0] * xf + self.m_inv[1][1] * yf + self.m_inv[1][2];
        (fx.is_finite() && fy.is_finite()).then_some((fx, fy))
    }
}

/// Pre-inverted 3×3 projective homography coordinate source.
#[derive(Clone, Copy, Debug)]
pub struct HomographyInv {
    /// Inverse 3×3 homography mapping destination homogeneous `(x, y, 1)` to source.
    pub h_inv: FixedMatrix<f64, 3, 3>,
}

impl HomographyInv {
    /// Invert a forward 3×3 homography `h`, returning `None` if singular.
    #[must_use]
    pub fn from_forward(h: &FixedMatrix<f64, 3, 3>) -> Option<Self> {
        let h_inv = h.try_inverse()?;
        let fro = h_inv.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !fro.is_finite() || fro <= 0.0 {
            return None;
        }
        let norm = h_inv * (1.0 / fro);
        norm.iter()
            .all(|v| v.is_finite())
            .then_some(Self { h_inv: norm })
    }
}

impl CoordSource for HomographyInv {
    #[inline]
    fn map(&self, x: u32, y: u32) -> Option<(f64, f64)> {
        let v = self.h_inv * Vector3::new(f64::from(x), f64::from(y), 1.0);
        if v.z.abs() > 1e-12 && v.x.is_finite() && v.y.is_finite() && v.z.is_finite() {
            let fx = v.x / v.z;
            let fy = v.y / v.z;
            (fx.is_finite() && fy.is_finite()).then_some((fx, fy))
        } else {
            None
        }
    }
}

/// Monomorphized geometric warp over pixel format `P`, border `B`, sampler `S`, and coordinate source `C`.
#[must_use]
pub fn warp_with<P: PixelFormat, B: BorderMode, S: WarpSampler, C: CoordSource>(
    src: &Image<u8, P>,
    coord: &C,
    out_w: u32,
    out_h: u32,
) -> Image<u8, P> {
    let Ok(mut out) = Image::<u8, P>::try_new(out_w, out_h) else {
        return src.clone();
    };
    let channels = P::CHANNELS;
    let raw = out.as_raw_mut();
    let row_len = out_w as usize * channels;
    for y in 0..out_h {
        let row_start = y as usize * row_len;
        for x in 0..out_w {
            let px_start = row_start + x as usize * channels;
            let out_px = &mut raw[px_start..px_start + channels];
            if let Some((fx, fy)) = coord.map(x, y) {
                S::sample_into::<P, B>(src, fx, fy, out_px);
            } else {
                out_px.fill(0);
            }
        }
    }
    out
}

/// Bilinearly remap an [`Image`] of any [`PixelFormat`] using lookup maps `(map_x, map_y)`.
#[must_use]
pub fn remap<P: PixelFormat, B: BorderMode>(
    src: &Image<u8, P>,
    map_x: &[f32],
    map_y: &[f32],
    out_w: u32,
    out_h: u32,
) -> Image<u8, P> {
    let coord = LookupMap {
        map_x,
        map_y,
        width: out_w,
    };
    warp_with::<P, B, Bilinear, _>(src, &coord, out_w, out_h)
}

/// Bilinearly apply an affine transform `dst_xy = m * [src_x, src_y, 1]` to any [`PixelFormat`].
#[must_use]
pub fn warp_affine<P: PixelFormat, B: BorderMode>(
    src: &Image<u8, P>,
    m: [[f64; 3]; 2],
    out_w: u32,
    out_h: u32,
) -> Image<u8, P> {
    let Some(coord) = AffineInv::from_forward(m) else {
        return Image::<u8, P>::try_new(out_w, out_h).unwrap_or_else(|_| src.clone());
    };
    warp_with::<P, B, Bilinear, _>(src, &coord, out_w, out_h)
}

/// Bilinearly apply a projective homography `H` (`dst ~ H * src`) to any [`PixelFormat`].
#[must_use]
pub fn warp_perspective<P: PixelFormat, B: BorderMode>(
    src: &Image<u8, P>,
    h: &FixedMatrix<f64, 3, 3>,
    out_w: u32,
    out_h: u32,
) -> Image<u8, P> {
    let Some(coord) = HomographyInv::from_forward(h) else {
        return Image::<u8, P>::try_new(out_w, out_h).unwrap_or_else(|_| src.clone());
    };
    warp_with::<P, B, Bilinear, _>(src, &coord, out_w, out_h)
}

/// Remap a [`GrayImage`] using floating-point lookup coordinate maps `(map_x, map_y)`.
#[must_use]
pub fn remap_gray<B: BorderMode>(
    src: &GrayImage,
    map_x: &[f32],
    map_y: &[f32],
    out_w: u32,
    out_h: u32,
) -> GrayImage {
    remap::<_, B>(src, map_x, map_y, out_w, out_h)
}

/// Apply an affine transform `dst_xy = m * [src_x, src_y, 1]` using inverse mapping.
#[must_use]
pub fn warp_affine_gray<B: BorderMode>(
    src: &GrayImage,
    m: [[f64; 3]; 2],
    out_w: u32,
    out_h: u32,
) -> GrayImage {
    warp_affine::<_, B>(src, m, out_w, out_h)
}

/// Apply a projective homography `H` (`dst ~ H * src`) using inverse mapping.
#[must_use]
pub fn warp_perspective_gray<B: BorderMode>(
    src: &GrayImage,
    h: &FixedMatrix<f64, 3, 3>,
    out_w: u32,
    out_h: u32,
) -> GrayImage {
    warp_perspective::<_, B>(src, h, out_w, out_h)
}

/// Precompute undistortion/rectification remap tables for any [`CameraModel`].
#[must_use]
pub fn init_undistort_rectify_map<C: CameraModel<f64>>(
    src_cam: &C,
    r_rect: &FixedMatrix<f64, 3, 3>,
    dst_cam: &Pinhole<f64>,
    width: u32,
    height: u32,
) -> (Vec<f32>, Vec<f32>) {
    let n = width as usize * height as usize;
    let mut map_x = vec![f32::NAN; n];
    let mut map_y = vec![f32::NAN; n];
    let r_inv = r_rect.transpose();
    for y in 0..height {
        for x in 0..width {
            let idx = y as usize * width as usize + x as usize;
            let ray_rect = dst_cam.unproject(Point2::new(f64::from(x), f64::from(y)));
            if let Some(rr) = ray_rect
                && let Some(uv_src) = src_cam.project(r_inv * rr)
            {
                #[allow(clippy::cast_possible_truncation)]
                {
                    map_x[idx] = uv_src.x as f32;
                    map_y[idx] = uv_src.y as f32;
                }
            }
        }
    }
    (map_x, map_y)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{Clamp, RgbImage};

    #[test]
    fn identity_warp_matches_source() {
        let data: Vec<u8> = (0u8..64).collect();
        let src = GrayImage::from_raw(8, 8, data).unwrap();
        let dst = warp_affine_gray::<Clamp>(&src, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 8, 8);
        assert_eq!(dst, src);
        // Horizon / extreme coordinates and NaN sentinel must not panic and must output 0 for NaN.
        let extreme = remap_gray::<Clamp>(&src, &[1e20_f32, f32::NAN], &[0.0_f32, f32::NAN], 2, 1);
        assert_eq!(extreme.pixel(1, 0).unwrap(), &[0]);
    }

    #[test]
    fn rgb_warp_and_nearest_vs_bilinear() {
        let mut raw = vec![0u8; 4 * 4 * 3];
        for y in 0..4usize {
            for x in 0..4usize {
                let i = (y * 4 + x) * 3;
                raw[i] = (x * 60) as u8;
                raw[i + 1] = (y * 60) as u8;
                raw[i + 2] = 100;
            }
        }
        let rgb = RgbImage::from_raw(4, 4, raw).unwrap();
        let id = warp_affine::<_, Clamp>(&rgb, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 4, 4);
        assert_eq!(id, rgb);
        let h = FixedMatrix::from_rows([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let p = warp_perspective::<_, Clamp>(&rgb, &h, 4, 4);
        assert_eq!(p, rgb);

        let coord = LookupMap {
            map_x: &[0.4_f32],
            map_y: &[0.0_f32],
            width: 1,
        };
        let nn = warp_with::<_, Clamp, Nearest, _>(&rgb, &coord, 1, 1);
        let bl = warp_with::<_, Clamp, Bilinear, _>(&rgb, &coord, 1, 1);
        assert_eq!(nn.pixel(0, 0).unwrap(), &[0, 0, 100]);
        assert_eq!(bl.pixel(0, 0).unwrap(), &[24, 0, 100]);
    }

    #[test]
    fn round4_warp_guards_overflow_nonfinite_and_scale() {
        let src = GrayImage::from_pixel(4, 4, &[77]).unwrap();
        // Oversized dimensions must return src clone without panicking on OOB slice index.
        let fallback =
            warp_affine_gray::<Clamp>(&src, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], u32::MAX, u32::MAX);
        assert_eq!(fallback, src);
        // Non-finite coords sample as zero.
        let mut px = [99u8];
        Nearest::sample_into::<_, Clamp>(&src, f64::NAN, 0.0, &mut px);
        assert_eq!(px, [0]);
        Bilinear::sample_into::<_, Clamp>(&src, f64::INFINITY, 0.0, &mut px);
        assert_eq!(px, [0]);
        // Scale-invariant singular affine check (small scaled rank-1 matrix).
        assert!(AffineInv::from_forward([[1e-8, 0.0, 0.0], [0.0, 1e-8, 0.0]]).is_some());
        assert!(AffineInv::from_forward([[1e-4, 2e-4, 0.0], [2e-4, 4e-4, 0.0]]).is_none());
        // Homography inverse is Frobenius-normalized.
        let big_h = FixedMatrix::from_rows([[1e12, 0.0, 0.0], [0.0, 1e12, 0.0], [0.0, 0.0, 1e12]]);
        let h_inv = HomographyInv::from_forward(&big_h).unwrap();
        let fro = h_inv.h_inv.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((fro - 1.0).abs() < 1e-12);
    }
}
