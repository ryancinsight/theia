#![allow(clippy::assign_op_pattern)]
//! Unified monomorphized camera models replacing duplicate `SimpleRadial` structs.
//!
//! All nonlinear distortion models implement damped Newton-Raphson undistortion
//! (fixing the undamped fixed-point oscillation bug tracked in `ritk#1868`),
//! analytic projection Jacobians, and `aequitas::Length`-typed physical
//! construction (addressing `ritk#1798`).

use crate::error::{Result, TheiaError};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use eunomia::RealField;
use leto::{FixedMatrix, Point2, Vector3};
use serde::{Deserialize, Serialize};

/// Unified projective camera model trait monomorphized over scalar field `T`.
pub trait CameraModel<T: RealField>: Clone + Copy + Send + Sync {
    /// Number of intrinsic + distortion scalar parameters.
    const NUM_PARAMS: usize;

    /// Indices of `(cx, cy)` inside the flat parameter vector written by [`Self::write_params`].
    const PRINCIPAL_POINT_INDICES: [usize; 2] = [2, 3];

    /// Project a 3-D point in camera coordinates onto pixel coordinates.
    /// Returns `None` if the point lies at or behind the camera plane (`z <= 0`).
    fn project(&self, p_cam: Vector3<T>) -> Option<Point2<T>>;

    /// Back-project a pixel coordinate into a unit ray direction in camera coordinates.
    fn unproject(&self, uv: Point2<T>) -> Option<Vector3<T>>;

    /// Compute `(d_uv / d_p_cam)` (`2x3`) and `(d_uv / d_params)` (`2xN` flattened row-major, up to `N = 9`).
    /// Returns `None` if the point lies behind the camera plane.
    fn project_jacobian(&self, p_cam: Vector3<T>) -> Option<(FixedMatrix<T, 2, 3>, [T; 18])>;

    /// Principal point `(cx, cy)` in pixels.
    fn principal_point(&self) -> (T, T);

    /// Effective focal lengths `(fx, fy)` in pixels.
    fn focal_lengths(&self) -> (T, T);

    /// Read intrinsic/distortion parameters into a slice of length `NUM_PARAMS`.
    fn write_params(&self, out: &mut [T]);

    /// Return a copy updated from a parameter slice of length `NUM_PARAMS`.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidCameraParameter`] if focal lengths are non-positive or non-finite.
    fn with_params(&self, params: &[T]) -> Result<Self>;
}

/// Helper computing focal length in pixels from physical focal length and sensor width.
///
/// Uses `aequitas::Length` so metre/millimetre mismatches cannot compile.
#[must_use]
pub fn focal_px_from_physical(
    focal: Length<f64>,
    sensor_width: Length<f64>,
    image_width_px: f64,
) -> Option<f64> {
    let f_mm = focal.in_unit::<Millimeter>();
    let s_mm = sensor_width.in_unit::<Millimeter>();
    if !f_mm.is_finite() || !s_mm.is_finite() || f_mm <= 0.0 || s_mm <= 0.0 || image_width_px <= 0.0
    {
        return None;
    }
    Some(image_width_px * (f_mm / s_mm))
}

/// Standard pinhole camera `(fx, fy, cx, cy)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pinhole<T> {
    /// Horizontal focal length in pixels.
    pub fx: T,
    /// Vertical focal length in pixels.
    pub fy: T,
    /// Principal point x-coordinate in pixels.
    pub cx: T,
    /// Principal point y-coordinate in pixels.
    pub cy: T,
}

impl<T: RealField> Pinhole<T> {
    /// Construct a validated pinhole camera.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidCameraParameter`] if focal lengths are non-positive.
    pub fn try_new(fx: T, fy: T, cx: T, cy: T) -> Result<Self> {
        let zero = T::ZERO;
        if !(fx > zero
            && fy > zero
            && fx.is_finite()
            && fy.is_finite()
            && cx.is_finite()
            && cy.is_finite())
        {
            return Err(TheiaError::InvalidCameraParameter(
                "pinhole parameters must be finite with positive focal lengths",
            ));
        }
        Ok(Self { fx, fy, cx, cy })
    }
}

impl<T: RealField> CameraModel<T> for Pinhole<T> {
    const NUM_PARAMS: usize = 4;

    #[inline]
    fn project(&self, p_cam: Vector3<T>) -> Option<Point2<T>> {
        if !(p_cam.z > T::ZERO && p_cam.z.is_finite() && p_cam.x.is_finite() && p_cam.y.is_finite())
        {
            return None;
        }
        let inv_z = T::ONE / p_cam.z;
        Some(Point2::new(
            self.fx * p_cam.x * inv_z + self.cx,
            self.fy * p_cam.y * inv_z + self.cy,
        ))
    }

    #[inline]
    fn unproject(&self, uv: Point2<T>) -> Option<Vector3<T>> {
        let x = (uv.x - self.cx) / self.fx;
        let y = (uv.y - self.cy) / self.fy;
        let n = (x * x + y * y + T::ONE).sqrt();
        if n <= T::ZERO || !n.is_finite() {
            return None;
        }
        Some(Vector3::new(x / n, y / n, T::ONE / n))
    }

    fn project_jacobian(&self, p_cam: Vector3<T>) -> Option<(FixedMatrix<T, 2, 3>, [T; 18])> {
        if !(p_cam.z > T::ZERO && p_cam.z.is_finite() && p_cam.x.is_finite() && p_cam.y.is_finite())
        {
            return None;
        }
        let inv_z = T::ONE / p_cam.z;
        let inv_z2 = inv_z * inv_z;
        let xn = p_cam.x * inv_z;
        let yn = p_cam.y * inv_z;
        let mut jp = FixedMatrix::<T, 2, 3>::zeros();
        jp[(0, 0)] = self.fx * inv_z;
        jp[(0, 2)] = -self.fx * p_cam.x * inv_z2;
        jp[(1, 1)] = self.fy * inv_z;
        jp[(1, 2)] = -self.fy * p_cam.y * inv_z2;

        let mut jk = [T::ZERO; 18];
        // Row 0: [d_u/dfx, d_u/dfy, d_u/dcx, d_u/dcy]
        jk[0] = xn;
        jk[2] = T::ONE;
        // Row 1: [d_v/dfx, d_v/dfy, d_v/dcx, d_v/dcy]
        jk[5] = yn;
        jk[7] = T::ONE;
        Some((jp, jk))
    }

    fn principal_point(&self) -> (T, T) {
        (self.cx, self.cy)
    }

    fn focal_lengths(&self) -> (T, T) {
        (self.fx, self.fy)
    }

    fn write_params(&self, out: &mut [T]) {
        if out.len() >= 4 {
            out[0] = self.fx;
            out[1] = self.fy;
            out[2] = self.cx;
            out[3] = self.cy;
        }
    }

    fn with_params(&self, params: &[T]) -> Result<Self> {
        if params.len() < 4 {
            return Err(TheiaError::InvalidCameraParameter("expected 4 parameters"));
        }
        Self::try_new(params[0], params[1], params[2], params[3])
    }
}

/// Pinhole camera with a single radial distortion term `(f, cx, cy, k1)`.
///
/// Unifies `ritk-spatial::sfm::Camera`, `ritk-photogrammetry::marker::Lens`,
/// `ritk-photogrammetry::dense::CameraModel`, and `opensdt-vision::CameraIntrinsics`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimpleRadial<T> {
    /// Shared focal length in pixels.
    pub f: T,
    /// Principal point x-coordinate in pixels.
    pub cx: T,
    /// Principal point y-coordinate in pixels.
    pub cy: T,
    /// First radial distortion coefficient.
    pub k1: T,
}

impl<T: RealField> SimpleRadial<T> {
    /// Construct a validated simple-radial camera.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidCameraParameter`] if focal length is non-positive or non-finite.
    pub fn try_new(f: T, cx: T, cy: T, k1: T) -> Result<Self> {
        if !(f > T::ZERO && f.is_finite() && cx.is_finite() && cy.is_finite() && k1.is_finite()) {
            return Err(TheiaError::InvalidCameraParameter(
                "simple radial parameters must be finite with positive focal length",
            ));
        }
        Ok(Self { f, cx, cy, k1 })
    }

    /// Solve `r_u * (1 + k1 * r_u^2) = r_d` using damped Newton-Raphson.
    fn undistort_radius(self, r_d: T) -> Option<T> {
        let eps = T::EPSILON * T::from_f64(16.0);
        if r_d <= eps || self.k1.abs() <= eps {
            return Some(r_d);
        }
        let two = T::from_f64(2.0);
        let three = T::from_f64(3.0);
        let half = T::from_f64(0.5);
        let mut r = r_d;
        let max_iter = 25;
        for _ in 0..max_iter {
            let r2 = r * r;
            let fval = r * (T::ONE + self.k1 * r2) - r_d;
            if fval.abs() <= eps * (T::ONE + r_d) {
                return Some(r);
            }
            let deriv = T::ONE + three * self.k1 * r2;
            if deriv.abs() < T::from_f64(1e-9) {
                return None;
            }
            let step = fval / deriv;
            // Damped backtracking line search for monotone residual decrease.
            let mut alpha = T::ONE;
            let f_abs = fval.abs();
            let mut accepted = false;
            for _ in 0..10 {
                let cand = r - alpha * step;
                if cand >= T::ZERO {
                    let c_res = (cand * (T::ONE + self.k1 * cand * cand) - r_d).abs();
                    if c_res < f_abs {
                        r = cand;
                        accepted = true;
                        break;
                    }
                }
                alpha = alpha * half;
            }
            if !accepted {
                let fallback = r - (fval / deriv).clamp(-r_d / two, r_d / two);
                if fallback < T::ZERO {
                    return None;
                }
                r = fallback;
            }
        }
        let residual = (r * (T::ONE + self.k1 * r * r) - r_d).abs();
        (residual <= T::from_f64(1e-6) * (T::ONE + r_d)).then_some(r)
    }
}

impl<T: RealField> CameraModel<T> for SimpleRadial<T> {
    const NUM_PARAMS: usize = 4;
    const PRINCIPAL_POINT_INDICES: [usize; 2] = [1, 2];

    #[inline]
    fn project(&self, p_cam: Vector3<T>) -> Option<Point2<T>> {
        if !(p_cam.z > T::ZERO && p_cam.z.is_finite() && p_cam.x.is_finite() && p_cam.y.is_finite())
        {
            return None;
        }
        let inv_z = T::ONE / p_cam.z;
        let x = p_cam.x * inv_z;
        let y = p_cam.y * inv_z;
        let r2 = x * x + y * y;
        let s = self.f * (T::ONE + self.k1 * r2);
        Some(Point2::new(x * s + self.cx, y * s + self.cy))
    }

    fn unproject(&self, uv: Point2<T>) -> Option<Vector3<T>> {
        let xd = (uv.x - self.cx) / self.f;
        let yd = (uv.y - self.cy) / self.f;
        let r_d = (xd * xd + yd * yd).sqrt();
        let (x, y) = if r_d <= T::EPSILON * T::from_f64(16.0) {
            (xd, yd)
        } else {
            let r_u = self.undistort_radius(r_d)?;
            let scale = r_u / r_d;
            (xd * scale, yd * scale)
        };
        let n = (x * x + y * y + T::ONE).sqrt();
        if n <= T::ZERO || !n.is_finite() {
            return None;
        }
        Some(Vector3::new(x / n, y / n, T::ONE / n))
    }

    fn project_jacobian(&self, p_cam: Vector3<T>) -> Option<(FixedMatrix<T, 2, 3>, [T; 18])> {
        if !(p_cam.z > T::ZERO && p_cam.z.is_finite() && p_cam.x.is_finite() && p_cam.y.is_finite())
        {
            return None;
        }
        let two = T::from_f64(2.0);
        let inv_z = T::ONE / p_cam.z;
        let x = p_cam.x * inv_z;
        let y = p_cam.y * inv_z;
        let r2 = x * x + y * y;
        let d = T::ONE + self.k1 * r2;
        let xd = x * d;
        let yd = y * d;

        let jxx = d + two * self.k1 * x * x;
        let jxy = two * self.k1 * x * y;
        let jyy = d + two * self.k1 * y * y;

        let mut jp = FixedMatrix::<T, 2, 3>::zeros();
        jp[(0, 0)] = self.f * jxx * inv_z;
        jp[(0, 1)] = self.f * jxy * inv_z;
        jp[(0, 2)] = -self.f * (jxx * x + jxy * y) * inv_z;
        jp[(1, 0)] = self.f * jxy * inv_z;
        jp[(1, 1)] = self.f * jyy * inv_z;
        jp[(1, 2)] = -self.f * (jxy * x + jyy * y) * inv_z;

        let mut jk = [T::ZERO; 18];
        // Row 0: [du/df, du/dcx, du/dcy, du/dk1]
        jk[0] = xd;
        jk[1] = T::ONE;
        jk[3] = self.f * x * r2;
        // Row 1: [dv/df, dv/dcx, dv/dcy, dv/dk1]
        jk[4] = yd;
        jk[6] = T::ONE;
        jk[7] = self.f * y * r2;
        Some((jp, jk))
    }

    fn principal_point(&self) -> (T, T) {
        (self.cx, self.cy)
    }

    fn focal_lengths(&self) -> (T, T) {
        (self.f, self.f)
    }

    fn write_params(&self, out: &mut [T]) {
        if out.len() >= 4 {
            out[0] = self.f;
            out[1] = self.cx;
            out[2] = self.cy;
            out[3] = self.k1;
        }
    }

    fn with_params(&self, params: &[T]) -> Result<Self> {
        if params.len() < 4 {
            return Err(TheiaError::InvalidCameraParameter("expected 4 parameters"));
        }
        Self::try_new(params[0], params[1], params[2], params[3])
    }
}

/// OpenCV-compatible Brown–Conrady radial + tangential camera model.
///
/// Parameters: `(fx, fy, cx, cy, k1, k2, p1, p2, k3)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BrownConrady<T> {
    /// Horizontal focal length in pixels.
    pub fx: T,
    /// Vertical focal length in pixels.
    pub fy: T,
    /// Principal point x-coordinate in pixels.
    pub cx: T,
    /// Principal point y-coordinate in pixels.
    pub cy: T,
    /// Radial distortion coefficient `k1`.
    pub k1: T,
    /// Radial distortion coefficient `k2`.
    pub k2: T,
    /// Tangential distortion coefficient `p1`.
    pub p1: T,
    /// Tangential distortion coefficient `p2`.
    pub p2: T,
    /// Radial distortion coefficient `k3`.
    pub k3: T,
}

impl<T: RealField> BrownConrady<T> {
    /// Construct a validated Brown–Conrady camera model.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidCameraParameter`] if focal lengths are non-positive or any parameter is non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(fx: T, fy: T, cx: T, cy: T, k1: T, k2: T, p1: T, p2: T, k3: T) -> Result<Self> {
        let zero = T::ZERO;
        if !(fx > zero
            && fy > zero
            && fx.is_finite()
            && fy.is_finite()
            && cx.is_finite()
            && cy.is_finite()
            && k1.is_finite()
            && k2.is_finite()
            && p1.is_finite()
            && p2.is_finite()
            && k3.is_finite())
        {
            return Err(TheiaError::InvalidCameraParameter(
                "Brown-Conrady parameters must be finite with positive focal lengths",
            ));
        }
        Ok(Self {
            fx,
            fy,
            cx,
            cy,
            k1,
            k2,
            p1,
            p2,
            k3,
        })
    }
}

impl<T: RealField> BrownConrady<T> {
    /// Evaluate forward normalized distortion `(x_u, y_u) -> (x_d, y_d)`.
    #[inline]
    fn distort(&self, x: T, y: T) -> (T, T) {
        let two = T::from_f64(2.0);
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let radial = T::ONE + self.k1 * r2 + self.k2 * r4 + self.k3 * r6;
        let xd = x * radial + two * self.p1 * x * y + self.p2 * (r2 + two * x * x);
        let yd = y * radial + self.p1 * (r2 + two * y * y) + two * self.p2 * x * y;
        (xd, yd)
    }

    /// Evaluate 2x2 Jacobian of normalized distortion w.r.t. `(x, y)`.
    #[inline]
    fn distort_jac(&self, x: T, y: T) -> (T, T, T, T) {
        let two = T::from_f64(2.0);
        let three = T::from_f64(3.0);
        let four = T::from_f64(4.0);
        let six = T::from_f64(6.0);
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let radial = T::ONE + self.k1 * r2 + self.k2 * r4 + self.k3 * r6;
        let dr_dr2 = self.k1 + two * self.k2 * r2 + three * self.k3 * r4;
        let j00 = radial + two * x * x * dr_dr2 + two * self.p1 * y + six * self.p2 * x;
        let j01 = two * x * y * dr_dr2 + two * self.p1 * x + two * self.p2 * y;
        let j10 = j01;
        let j11 = radial + two * y * y * dr_dr2 + six * self.p1 * y + two * self.p2 * x;
        let _ = four;
        (j00, j01, j10, j11)
    }
}

impl<T: RealField> CameraModel<T> for BrownConrady<T> {
    const NUM_PARAMS: usize = 9;

    fn project(&self, p_cam: Vector3<T>) -> Option<Point2<T>> {
        if !(p_cam.z > T::ZERO && p_cam.z.is_finite() && p_cam.x.is_finite() && p_cam.y.is_finite())
        {
            return None;
        }
        let inv_z = T::ONE / p_cam.z;
        let (xd, yd) = self.distort(p_cam.x * inv_z, p_cam.y * inv_z);
        let u = self.fx * xd + self.cx;
        let v = self.fy * yd + self.cy;
        (u.is_finite() && v.is_finite()).then_some(Point2::new(u, v))
    }

    fn unproject(&self, uv: Point2<T>) -> Option<Vector3<T>> {
        if !(uv.x.is_finite() && uv.y.is_finite()) {
            return None;
        }
        let xd_t = (uv.x - self.cx) / self.fx;
        let yd_t = (uv.y - self.cy) / self.fy;
        if !(xd_t.is_finite() && yd_t.is_finite()) {
            return None;
        }
        let eps = T::EPSILON * T::from_f64(16.0);
        let half = T::from_f64(0.5);
        let mut x = xd_t;
        let mut y = yd_t;
        for _ in 0..30 {
            let (xd, yd) = self.distort(x, y);
            let rx = xd - xd_t;
            let ry = yd - yd_t;
            let err2 = rx * rx + ry * ry;
            if err2 <= eps * eps {
                break;
            }
            let (j00, j01, j10, j11) = self.distort_jac(x, y);
            let det = j00 * j11 - j01 * j10;
            if det.abs() < T::from_f64(1e-12) {
                return None;
            }
            let inv_det = T::ONE / det;
            let dx = (j11 * rx - j01 * ry) * inv_det;
            let dy = (-j10 * rx + j00 * ry) * inv_det;
            let mut alpha = T::ONE;
            let mut improved = false;
            for _ in 0..10 {
                let nx = x - alpha * dx;
                let ny = y - alpha * dy;
                let (cxd, cyd) = self.distort(nx, ny);
                let cerr2 = (cxd - xd_t) * (cxd - xd_t) + (cyd - yd_t) * (cyd - yd_t);
                if cerr2 < err2 {
                    x = nx;
                    y = ny;
                    improved = true;
                    break;
                }
                alpha = alpha * half;
            }
            if !improved {
                break;
            }
        }
        let (xd, yd) = self.distort(x, y);
        let res = ((xd - xd_t) * (xd - xd_t) + (yd - yd_t) * (yd - yd_t)).sqrt();
        let tol = (T::EPSILON * T::from_f64(64.0)).max(T::from_f64(1e-6));
        if !res.is_finite() || res > tol {
            return None;
        }
        let n = (x * x + y * y + T::ONE).sqrt();
        (n.is_finite() && n > T::ZERO).then_some(Vector3::new(x / n, y / n, T::ONE / n))
    }

    fn project_jacobian(&self, p_cam: Vector3<T>) -> Option<(FixedMatrix<T, 2, 3>, [T; 18])> {
        if p_cam.z <= T::ZERO {
            return None;
        }
        let inv_z = T::ONE / p_cam.z;
        let x = p_cam.x * inv_z;
        let y = p_cam.y * inv_z;
        let (xd, yd) = self.distort(x, y);
        let (j00, j01, j10, j11) = self.distort_jac(x, y);
        let mut jp = FixedMatrix::<T, 2, 3>::zeros();
        jp[(0, 0)] = self.fx * j00 * inv_z;
        jp[(0, 1)] = self.fx * j01 * inv_z;
        jp[(0, 2)] = -self.fx * (j00 * x + j01 * y) * inv_z;
        jp[(1, 0)] = self.fy * j10 * inv_z;
        jp[(1, 1)] = self.fy * j11 * inv_z;
        jp[(1, 2)] = -self.fy * (j10 * x + j11 * y) * inv_z;

        let mut jk = [T::ZERO; 18];
        let two = T::from_f64(2.0);
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        // Row 0: [fx, fy, cx, cy, k1, k2, p1, p2, k3] (stride 9)
        jk[0] = xd;
        jk[2] = T::ONE;
        jk[4] = self.fx * x * r2;
        jk[5] = self.fx * x * r4;
        jk[6] = self.fx * two * x * y;
        jk[7] = self.fx * (r2 + two * x * x);
        jk[8] = self.fx * x * r6;
        // Row 1: [fx, fy, cx, cy, k1, k2, p1, p2, k3] (stride 9)
        jk[10] = yd;
        jk[12] = T::ONE;
        jk[13] = self.fy * y * r2;
        jk[14] = self.fy * y * r4;
        jk[15] = self.fy * (r2 + two * y * y);
        jk[16] = self.fy * two * x * y;
        jk[17] = self.fy * y * r6;
        Some((jp, jk))
    }

    fn principal_point(&self) -> (T, T) {
        (self.cx, self.cy)
    }

    fn focal_lengths(&self) -> (T, T) {
        (self.fx, self.fy)
    }

    fn write_params(&self, out: &mut [T]) {
        if out.len() >= 9 {
            out[0] = self.fx;
            out[1] = self.fy;
            out[2] = self.cx;
            out[3] = self.cy;
            out[4] = self.k1;
            out[5] = self.k2;
            out[6] = self.p1;
            out[7] = self.p2;
            out[8] = self.k3;
        }
    }

    fn with_params(&self, params: &[T]) -> Result<Self> {
        if params.len() < 9 {
            return Err(TheiaError::InvalidCameraParameter("expected 9 parameters"));
        }
        if !(params[0] > T::ZERO
            && params[1] > T::ZERO
            && params[..9].iter().all(|v| v.is_finite()))
        {
            return Err(TheiaError::InvalidCameraParameter(
                "Brown-Conrady parameters must be finite with positive focal lengths",
            ));
        }
        Ok(Self {
            fx: params[0],
            fy: params[1],
            cx: params[2],
            cy: params[3],
            k1: params[4],
            k2: params[5],
            p1: params[6],
            p2: params[7],
            k3: params[8],
        })
    }
}

/// Kannala–Brandt equidistant fisheye camera model (`fx, fy, cx, cy, k1, k2, k3, k4`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KannalaBrandtFisheye<T> {
    /// Horizontal focal length in pixels.
    pub fx: T,
    /// Vertical focal length in pixels.
    pub fy: T,
    /// Principal point x-coordinate in pixels.
    pub cx: T,
    /// Principal point y-coordinate in pixels.
    pub cy: T,
    /// Equidistant polynomial coefficient `k1` (`θ^3`).
    pub k1: T,
    /// Equidistant polynomial coefficient `k2` (`θ^5`).
    pub k2: T,
    /// Equidistant polynomial coefficient `k3` (`θ^7`).
    pub k3: T,
    /// Equidistant polynomial coefficient `k4` (`θ^9`).
    pub k4: T,
}

impl<T: RealField> KannalaBrandtFisheye<T> {
    /// Construct a validated Kannala–Brandt fisheye camera model.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidCameraParameter`] if focal lengths are non-positive or any parameter is non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(fx: T, fy: T, cx: T, cy: T, k1: T, k2: T, k3: T, k4: T) -> Result<Self> {
        let zero = T::ZERO;
        if !(fx > zero
            && fy > zero
            && fx.is_finite()
            && fy.is_finite()
            && cx.is_finite()
            && cy.is_finite()
            && k1.is_finite()
            && k2.is_finite()
            && k3.is_finite()
            && k4.is_finite())
        {
            return Err(TheiaError::InvalidCameraParameter(
                "Kannala-Brandt parameters must be finite with positive focal lengths",
            ));
        }
        Ok(Self {
            fx,
            fy,
            cx,
            cy,
            k1,
            k2,
            k3,
            k4,
        })
    }
    #[inline]
    fn theta_d(&self, theta: T) -> (T, T) {
        let t2 = theta * theta;
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        let t8 = t4 * t4;
        let td = theta * (T::ONE + self.k1 * t2 + self.k2 * t4 + self.k3 * t6 + self.k4 * t8);
        let dtd = T::ONE
            + T::from_f64(3.0) * self.k1 * t2
            + T::from_f64(5.0) * self.k2 * t4
            + T::from_f64(7.0) * self.k3 * t6
            + T::from_f64(9.0) * self.k4 * t8;
        (td, dtd)
    }
}

impl<T: RealField> CameraModel<T> for KannalaBrandtFisheye<T> {
    const NUM_PARAMS: usize = 8;

    fn project(&self, p_cam: Vector3<T>) -> Option<Point2<T>> {
        if !(p_cam.x.is_finite() && p_cam.y.is_finite() && p_cam.z.is_finite()) {
            return None;
        }
        let r = (p_cam.x * p_cam.x + p_cam.y * p_cam.y).sqrt();
        if r <= T::EPSILON * T::from_f64(16.0) {
            return (p_cam.z > T::ZERO).then_some(Point2::new(self.cx, self.cy));
        }
        let theta = r.atan2(p_cam.z);
        let (td, _) = self.theta_d(theta);
        let scale = td / r;
        let u = self.fx * p_cam.x * scale + self.cx;
        let v = self.fy * p_cam.y * scale + self.cy;
        (u.is_finite() && v.is_finite()).then_some(Point2::new(u, v))
    }

    fn unproject(&self, uv: Point2<T>) -> Option<Vector3<T>> {
        if !(uv.x.is_finite() && uv.y.is_finite()) {
            return None;
        }
        let xn = (uv.x - self.cx) / self.fx;
        let yn = (uv.y - self.cy) / self.fy;
        let td_target = (xn * xn + yn * yn).sqrt();
        if !td_target.is_finite() {
            return None;
        }
        if td_target <= T::EPSILON * T::from_f64(16.0) {
            return Some(Vector3::new(T::ZERO, T::ZERO, T::ONE));
        }
        let mut theta = td_target;
        let eps = T::EPSILON * T::from_f64(16.0);
        let half = T::from_f64(0.5);
        for _ in 0..30 {
            let (td, dtd) = self.theta_d(theta);
            let fval = td - td_target;
            if fval.abs() <= eps * (T::ONE + td_target) {
                break;
            }
            if dtd.abs() < T::from_f64(1e-9) {
                return None;
            }
            let step = fval / dtd;
            let f_abs = fval.abs();
            let mut alpha = T::ONE;
            let mut accepted = false;
            for _ in 0..10 {
                let cand = (theta - alpha * step).clamp(T::ZERO, T::PI);
                let (c_td, _) = self.theta_d(cand);
                if (c_td - td_target).abs() < f_abs {
                    theta = cand;
                    accepted = true;
                    break;
                }
                alpha = alpha * half;
            }
            if !accepted {
                theta = (theta - step.clamp(-half, half)).clamp(T::ZERO, T::PI);
            }
        }
        let (td_check, _) = self.theta_d(theta);
        let tol = (T::EPSILON * T::from_f64(64.0)).max(T::from_f64(1e-6)) * (T::ONE + td_target);
        if !(td_check - td_target).abs().is_finite() || (td_check - td_target).abs() > tol {
            return None;
        }
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        Some(Vector3::new(
            sin_t * xn / td_target,
            sin_t * yn / td_target,
            cos_t,
        ))
    }

    fn project_jacobian(&self, p_cam: Vector3<T>) -> Option<(FixedMatrix<T, 2, 3>, [T; 18])> {
        let r2 = p_cam.x * p_cam.x + p_cam.y * p_cam.y;
        let r = r2.sqrt();
        let eps = T::EPSILON * T::from_f64(16.0);
        let mut jp = FixedMatrix::<T, 2, 3>::zeros();
        let mut jk = [T::ZERO; 18];
        if r <= eps {
            if p_cam.z <= T::ZERO {
                return None;
            }
            let inv_z = T::ONE / p_cam.z;
            jp[(0, 0)] = self.fx * inv_z;
            jp[(1, 1)] = self.fy * inv_z;
            jk[2] = T::ONE;
            jk[11] = T::ONE;
            return Some((jp, jk));
        }
        let norm2 = r2 + p_cam.z * p_cam.z;
        let theta = r.atan2(p_cam.z);
        let (td, dtd) = self.theta_d(theta);
        let scale = td / r;
        let d_theta_dr = p_cam.z / norm2;
        let d_theta_dz = -r / norm2;
        let d_scale_dr = (dtd * d_theta_dr * r - td) / (r * r);
        let d_scale_dx = d_scale_dr * (p_cam.x / r);
        let d_scale_dy = d_scale_dr * (p_cam.y / r);
        let d_scale_dz = dtd * d_theta_dz / r;

        jp[(0, 0)] = self.fx * (scale + p_cam.x * d_scale_dx);
        jp[(0, 1)] = self.fx * (p_cam.x * d_scale_dy);
        jp[(0, 2)] = self.fx * (p_cam.x * d_scale_dz);
        jp[(1, 0)] = self.fy * (p_cam.y * d_scale_dx);
        jp[(1, 1)] = self.fy * (scale + p_cam.y * d_scale_dy);
        jp[(1, 2)] = self.fy * (p_cam.y * d_scale_dz);

        let t2 = theta * theta;
        let t3 = theta * t2;
        let t5 = t3 * t2;
        let t7 = t5 * t2;
        let t9 = t7 * t2;
        let xr = p_cam.x / r;
        let yr = p_cam.y / r;
        // Row 0: [fx, fy, cx, cy, k1, k2, k3, k4] (stride 8)
        jk[0] = xr * td;
        jk[2] = T::ONE;
        jk[4] = self.fx * xr * t3;
        jk[5] = self.fx * xr * t5;
        jk[6] = self.fx * xr * t7;
        jk[7] = self.fx * xr * t9;
        // Row 1: [fx, fy, cx, cy, k1, k2, k3, k4] (stride 8)
        jk[9] = yr * td;
        jk[11] = T::ONE;
        jk[12] = self.fy * yr * t3;
        jk[13] = self.fy * yr * t5;
        jk[14] = self.fy * yr * t7;
        jk[15] = self.fy * yr * t9;
        Some((jp, jk))
    }

    fn principal_point(&self) -> (T, T) {
        (self.cx, self.cy)
    }

    fn focal_lengths(&self) -> (T, T) {
        (self.fx, self.fy)
    }

    fn write_params(&self, out: &mut [T]) {
        if out.len() >= 8 {
            out[0] = self.fx;
            out[1] = self.fy;
            out[2] = self.cx;
            out[3] = self.cy;
            out[4] = self.k1;
            out[5] = self.k2;
            out[6] = self.k3;
            out[7] = self.k4;
        }
    }

    fn with_params(&self, params: &[T]) -> Result<Self> {
        if params.len() < 8
            || !(params[0] > T::ZERO
                && params[1] > T::ZERO
                && params[..8].iter().all(|v| v.is_finite()))
        {
            return Err(TheiaError::InvalidCameraParameter(
                "expected 8 finite valid fisheye parameters",
            ));
        }
        Ok(Self {
            fx: params[0],
            fy: params[1],
            cx: params[2],
            cy: params[3],
            k1: params[4],
            k2: params[5],
            k3: params[6],
            k4: params[7],
        })
    }
}

/// Fitzgibbon single-parameter division distortion model `(f, cx, cy, lambda)`.
///
/// Closed-form undistortion: `x_u = x_d / (1 + lambda * r_d^2)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DivisionModel<T> {
    /// Focal length in pixels.
    pub f: T,
    /// Principal point x-coordinate in pixels.
    pub cx: T,
    /// Principal point y-coordinate in pixels.
    pub cy: T,
    /// Division distortion coefficient `lambda`.
    pub lambda: T,
}

impl<T: RealField> DivisionModel<T> {
    /// Construct a validated single-parameter division camera model.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidCameraParameter`] if focal length is non-positive or any parameter is non-finite.
    pub fn try_new(f: T, cx: T, cy: T, lambda: T) -> Result<Self> {
        if !(f > T::ZERO && f.is_finite() && cx.is_finite() && cy.is_finite() && lambda.is_finite())
        {
            return Err(TheiaError::InvalidCameraParameter(
                "division model parameters must be finite with positive focal length",
            ));
        }
        Ok(Self { f, cx, cy, lambda })
    }
}

impl<T: RealField> CameraModel<T> for DivisionModel<T> {
    const NUM_PARAMS: usize = 4;
    const PRINCIPAL_POINT_INDICES: [usize; 2] = [1, 2];

    fn project(&self, p_cam: Vector3<T>) -> Option<Point2<T>> {
        if !(p_cam.z > T::ZERO && p_cam.x.is_finite() && p_cam.y.is_finite() && p_cam.z.is_finite())
        {
            return None;
        }
        let x = p_cam.x / p_cam.z;
        let y = p_cam.y / p_cam.z;
        let r2 = x * x + y * y;
        let eps = T::EPSILON * T::from_f64(16.0);
        let scale = if self.lambda.abs() <= eps || r2 <= eps {
            T::ONE
        } else {
            let disc = T::ONE - T::from_f64(4.0) * self.lambda * r2;
            if !(disc > T::ZERO && disc.is_finite()) {
                return None;
            }
            T::from_f64(2.0) / (T::ONE + disc.sqrt())
        };
        let u = self.f * x * scale + self.cx;
        let v = self.f * y * scale + self.cy;
        (u.is_finite() && v.is_finite()).then_some(Point2::new(u, v))
    }

    fn unproject(&self, uv: Point2<T>) -> Option<Vector3<T>> {
        if !(uv.x.is_finite() && uv.y.is_finite()) {
            return None;
        }
        let xd = (uv.x - self.cx) / self.f;
        let yd = (uv.y - self.cy) / self.f;
        let rd2 = xd * xd + yd * yd;
        let denom = T::ONE + self.lambda * rd2;
        if !(denom > T::ZERO && denom.is_finite()) {
            return None;
        }
        let x = xd / denom;
        let y = yd / denom;
        let n = (x * x + y * y + T::ONE).sqrt();
        (n.is_finite() && n > T::ZERO).then_some(Vector3::new(x / n, y / n, T::ONE / n))
    }

    fn project_jacobian(&self, p_cam: Vector3<T>) -> Option<(FixedMatrix<T, 2, 3>, [T; 18])> {
        if p_cam.z <= T::ZERO {
            return None;
        }
        let inv_z = T::ONE / p_cam.z;
        let x = p_cam.x * inv_z;
        let y = p_cam.y * inv_z;
        let r2 = x * x + y * y;
        let two = T::from_f64(2.0);
        let disc = T::ONE - T::from_f64(4.0) * self.lambda * r2;
        if disc <= T::ZERO {
            return None;
        }
        let sq = disc.sqrt();
        let scale = two / (T::ONE + sq);
        let s2 = scale * scale;
        let ds_dr2 = self.lambda * s2 / sq;
        let ds_dlam = r2 * s2 / sq;

        let jxx = scale + two * x * x * ds_dr2;
        let jxy = two * x * y * ds_dr2;
        let jyy = scale + two * y * y * ds_dr2;

        let mut jp = FixedMatrix::<T, 2, 3>::zeros();
        jp[(0, 0)] = self.f * jxx * inv_z;
        jp[(0, 1)] = self.f * jxy * inv_z;
        jp[(0, 2)] = -self.f * (jxx * x + jxy * y) * inv_z;
        jp[(1, 0)] = self.f * jxy * inv_z;
        jp[(1, 1)] = self.f * jyy * inv_z;
        jp[(1, 2)] = -self.f * (jxy * x + jyy * y) * inv_z;

        let mut jk = [T::ZERO; 18];
        // Row 0: [du/df, du/dcx, du/dcy, du/dlambda]
        jk[0] = x * scale;
        jk[1] = T::ONE;
        jk[3] = self.f * x * ds_dlam;
        // Row 1: [dv/df, dv/dcx, dv/dcy, dv/dlambda]
        jk[4] = y * scale;
        jk[6] = T::ONE;
        jk[7] = self.f * y * ds_dlam;
        Some((jp, jk))
    }

    fn principal_point(&self) -> (T, T) {
        (self.cx, self.cy)
    }

    fn focal_lengths(&self) -> (T, T) {
        (self.f, self.f)
    }

    fn write_params(&self, out: &mut [T]) {
        if out.len() >= 4 {
            out[0] = self.f;
            out[1] = self.cx;
            out[2] = self.cy;
            out[3] = self.lambda;
        }
    }

    fn with_params(&self, params: &[T]) -> Result<Self> {
        if params.len() < 4 || params[0] <= T::ZERO || !params[..4].iter().all(|v| v.is_finite()) {
            return Err(TheiaError::InvalidCameraParameter(
                "expected 4 finite valid division parameters",
            ));
        }
        Ok(Self {
            f: params[0],
            cx: params[1],
            cy: params[2],
            lambda: params[3],
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn all_five_camera_models_roundtrip_sub_1e10_px() {
        fn check<C: CameraModel<f64>>(cam: C, pts: &[Vector3<f64>]) {
            for &p in pts {
                let uv = cam.project(p).unwrap();
                let ray = cam.unproject(uv).unwrap();
                let uv2 = cam.project(ray).unwrap();
                let err = ((uv.x - uv2.x).powi(2) + (uv.y - uv2.y).powi(2)).sqrt();
                assert!(err < 1e-10, "round-trip error {err} too large");
            }
        }
        let p_list = [
            Vector3::new(0.0, 0.0, 5.0),
            Vector3::new(0.4, -0.3, 2.0),
            Vector3::new(-1.2, 0.9, 3.0),
            Vector3::new(2.0, 1.5, 4.0),
        ];

        let pinhole = Pinhole::try_new(800.0_f64, 805.0, 640.0, 480.0).unwrap();
        let radial = SimpleRadial::try_new(800.0_f64, 640.0, 480.0, -0.28).unwrap();
        let brown = BrownConrady {
            fx: 900.0_f64,
            fy: 910.0,
            cx: 640.0,
            cy: 480.0,
            k1: -0.22,
            k2: 0.08,
            p1: 0.001,
            p2: -0.0015,
            k3: -0.01,
        };
        let fisheye = KannalaBrandtFisheye {
            fx: 420.0_f64,
            fy: 422.0,
            cx: 640.0,
            cy: 480.0,
            k1: -0.02,
            k2: 0.004,
            k3: -0.0005,
            k4: 0.0001,
        };
        let div = DivisionModel {
            f: 700.0_f64,
            cx: 640.0,
            cy: 480.0,
            lambda: -0.15,
        };

        check(pinhole, &p_list);
        check(radial, &p_list);
        check(brown, &p_list);
        check(fisheye, &p_list);
        check(div, &p_list);
    }

    #[test]
    fn simple_radial_jacobian_matches_finite_difference() {
        let cam = SimpleRadial::try_new(820.0_f64, 640.0, 480.0, -0.14).unwrap();
        let p = Vector3::new(0.45, -0.32, 2.5);
        let (jp, jk) = cam.project_jacobian(p).unwrap();
        let h = 1e-6;
        for axis in 0..3 {
            let mut pp = p;
            let mut pm = p;
            match axis {
                0 => {
                    pp.x += h;
                    pm.x -= h;
                }
                1 => {
                    pp.y += h;
                    pm.y -= h;
                }
                _ => {
                    pp.z += h;
                    pm.z -= h;
                }
            }
            let up = cam.project(pp).unwrap();
            let um = cam.project(pm).unwrap();
            assert!(((up.x - um.x) / (2.0 * h) - jp[(0, axis)]).abs() < 1e-5);
            assert!(((up.y - um.y) / (2.0 * h) - jp[(1, axis)]).abs() < 1e-5);
        }
        // Check dk1 analytic vs FD
        let cp = SimpleRadial::try_new(cam.f, cam.cx, cam.cy, cam.k1 + h).unwrap();
        let cm = SimpleRadial::try_new(cam.f, cam.cx, cam.cy, cam.k1 - h).unwrap();
        let up = cp.project(p).unwrap();
        let um = cm.project(p).unwrap();
        assert!(((up.x - um.x) / (2.0 * h) - jk[3]).abs() < 1e-5);
        assert!(((up.y - um.y) / (2.0 * h) - jk[7]).abs() < 1e-5);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn all_five_camera_models_jacobians_match_finite_difference() {
        fn check_jac<C: CameraModel<f64>>(cam: C, p: Vector3<f64>, tol: f64) {
            let (jp, jk) = cam.project_jacobian(p).unwrap();
            let h = 1e-6;
            for axis in 0..3 {
                let mut pp = p;
                let mut pm = p;
                match axis {
                    0 => {
                        pp.x += h;
                        pm.x -= h;
                    }
                    1 => {
                        pp.y += h;
                        pm.y -= h;
                    }
                    _ => {
                        pp.z += h;
                        pm.z -= h;
                    }
                }
                let up = cam.project(pp).unwrap();
                let um = cam.project(pm).unwrap();
                let dux = (up.x - um.x) / (2.0 * h);
                let duy = (up.y - um.y) / (2.0 * h);
                assert!(
                    (dux - jp[(0, axis)]).abs() < tol,
                    "du/dp[{axis}]: {dux} vs {}",
                    jp[(0, axis)]
                );
                assert!(
                    (duy - jp[(1, axis)]).abs() < tol,
                    "dv/dp[{axis}]: {duy} vs {}",
                    jp[(1, axis)]
                );
            }
            let n = C::NUM_PARAMS;
            let mut params = vec![0.0_f64; n];
            cam.write_params(&mut params);
            for k in 0..n {
                let mut pp = params.clone();
                let mut pm = params.clone();
                let step = if k < 4 { 1e-4 } else { 1e-6 };
                pp[k] += step;
                pm[k] -= step;
                let up = cam.with_params(&pp).unwrap().project(p).unwrap();
                let um = cam.with_params(&pm).unwrap().project(p).unwrap();
                let dux = (up.x - um.x) / (2.0 * step);
                let duy = (up.y - um.y) / (2.0 * step);
                assert!((dux - jk[k]).abs() < tol, "du/dk[{k}]: {dux} vs {}", jk[k]);
                assert!(
                    (duy - jk[n + k]).abs() < tol,
                    "dv/dk[{k}]: {duy} vs {}",
                    jk[n + k]
                );
            }
        }
        let p = Vector3::new(0.45, -0.32, 2.5);
        check_jac(
            Pinhole::try_new(800.0, 805.0, 640.0, 480.0).unwrap(),
            p,
            1e-4,
        );
        check_jac(
            SimpleRadial::try_new(820.0, 640.0, 480.0, -0.14).unwrap(),
            p,
            1e-4,
        );
        check_jac(
            BrownConrady {
                fx: 900.0,
                fy: 910.0,
                cx: 640.0,
                cy: 480.0,
                k1: -0.22,
                k2: 0.08,
                p1: 0.001,
                p2: -0.0015,
                k3: -0.01,
            },
            p,
            1e-4,
        );
        check_jac(
            KannalaBrandtFisheye {
                fx: 420.0,
                fy: 422.0,
                cx: 640.0,
                cy: 480.0,
                k1: -0.02,
                k2: 0.004,
                k3: -0.0005,
                k4: 0.0001,
            },
            p,
            1e-4,
        );
        check_jac(
            DivisionModel {
                f: 700.0,
                cx: 640.0,
                cy: 480.0,
                lambda: -0.15,
            },
            p,
            1e-4,
        );
    }

    #[test]
    fn physical_focal_length_uses_aequitas_units() {
        let f = Length::<f64>::from_unit::<Millimeter>(5.0);
        let sensor = Length::<f64>::from_unit::<Millimeter>(6.4);
        let px = focal_px_from_physical(f, sensor, 1280.0).unwrap();
        assert!((px - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn f32_roundtrip_nan_guards_and_try_new() {
        let bc32 = BrownConrady::try_new(
            800.0_f32, 800.0, 320.0, 240.0, -0.15, 0.04, 0.001, -0.001, 0.0,
        )
        .unwrap();
        let p32 = Vector3::new(0.25_f32, -0.18, 1.0);
        let uv32 = bc32.project(p32).unwrap();
        let ray32 = bc32.unproject(uv32).unwrap();
        assert!((ray32.x / ray32.z - p32.x).abs() < 1e-4);
        assert!(bc32.unproject(Point2::new(f32::NAN, 100.0)).is_none());
        assert!(bc32.project(Vector3::new(f32::NAN, 0.0, 1.0)).is_none());

        let kb32 =
            KannalaBrandtFisheye::try_new(400.0_f32, 400.0, 320.0, 240.0, 0.05, -0.01, 0.0, 0.0)
                .unwrap();
        let kuv32 = kb32.project(Vector3::new(0.4_f32, 0.3, 1.0)).unwrap();
        assert!(kb32.unproject(kuv32).is_some());
        assert!(kb32.unproject(Point2::new(f32::NAN, 0.0)).is_none());

        let div = DivisionModel::try_new(700.0_f64, 320.0, 240.0, -1e-2).unwrap();
        assert!(div.unproject(Point2::new(f64::NAN, 0.0)).is_none());
        assert!(BrownConrady::try_new(-1.0, 800.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0).is_err());
        assert!(
            KannalaBrandtFisheye::try_new(400.0, f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0).is_err()
        );
        assert!(DivisionModel::try_new(0.0, 0.0, 0.0, 0.0).is_err());
    }

    #[test]
    fn principal_point_param_indices_match_write_params_layout() {
        fn verify_pp<C: CameraModel<f64>>(cam: C) {
            let mut params = [0.0_f64; 9];
            cam.write_params(&mut params);
            let [ix, iy] = C::PRINCIPAL_POINT_INDICES;
            let (cx, cy) = cam.principal_point();
            assert_eq!((params[ix], params[iy]), (cx, cy));
        }

        assert_eq!(Pinhole::<f64>::PRINCIPAL_POINT_INDICES, [2, 3]);
        assert_eq!(SimpleRadial::<f64>::PRINCIPAL_POINT_INDICES, [1, 2]);
        assert_eq!(DivisionModel::<f64>::PRINCIPAL_POINT_INDICES, [1, 2]);
        assert_eq!(BrownConrady::<f64>::PRINCIPAL_POINT_INDICES, [2, 3]);
        assert_eq!(KannalaBrandtFisheye::<f64>::PRINCIPAL_POINT_INDICES, [2, 3]);

        verify_pp(Pinhole::try_new(800.0, 810.0, 321.5, 241.5).unwrap());
        verify_pp(SimpleRadial::try_new(800.0, 321.5, 241.5, -0.05).unwrap());
        verify_pp(DivisionModel::try_new(800.0, 321.5, 241.5, -0.02).unwrap());
        verify_pp(
            BrownConrady::try_new(800.0, 810.0, 321.5, 241.5, -0.1, 0.01, 0.0, 0.0, 0.0).unwrap(),
        );
        verify_pp(
            KannalaBrandtFisheye::try_new(400.0, 405.0, 321.5, 241.5, 0.0, 0.0, 0.0, 0.0).unwrap(),
        );
    }
}
