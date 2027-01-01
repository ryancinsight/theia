//! Unified `SE(3)` camera pose and `SO(3)` Lie-algebra helpers generic over `T: RealField`.
//!
//! Defaults to `T = f64` for full backwards compatibility while enabling `f32` monomorphization.
//! Replaces duplicate `so3_exp` / `Camera` definitions across `ritk-spatial`,
//! `ritk-registration`, and `opensdt-vision`.

use eunomia::RealField;
use leto::{FixedMatrix, Vector3};

/// World-to-camera rigid pose `p_cam = R * p_world + t`, generic over `T: RealField`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPose<T: RealField = f64> {
    /// Orthonormal rotation matrix `R ∈ SO(3)`.
    pub r: FixedMatrix<T, 3, 3>,
    /// Translation vector `t ∈ ℝ³` in camera coordinates.
    pub t: Vector3<T>,
}

impl<T: RealField> Default for CameraPose<T> {
    fn default() -> Self {
        Self::identity()
    }
}

#[inline]
fn mat3_identity<T: RealField>() -> FixedMatrix<T, 3, 3> {
    let (z, o) = (T::ZERO, T::ONE);
    FixedMatrix::from_rows([[o, z, z], [z, o, z], [z, z, o]])
}

impl<T: RealField> CameraPose<T> {
    /// Identity world-to-camera pose.
    #[inline]
    #[must_use]
    pub fn identity() -> Self {
        Self {
            r: mat3_identity(),
            t: Vector3::new(T::ZERO, T::ZERO, T::ZERO),
        }
    }

    /// Construct from rotation matrix `r` and translation `t`.
    #[inline]
    #[must_use]
    pub const fn new(r: FixedMatrix<T, 3, 3>, t: Vector3<T>) -> Self {
        Self { r, t }
    }

    /// Construct from camera center `C` in world coordinates (`t = -R C`).
    #[inline]
    #[must_use]
    pub fn from_center(r: FixedMatrix<T, 3, 3>, center: Vector3<T>) -> Self {
        Self {
            r,
            t: -(r * center),
        }
    }

    /// Transform a world point into camera coordinates.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p_world: Vector3<T>) -> Vector3<T> {
        self.r * p_world + self.t
    }

    /// Camera center `C = -Rᵀ t` in world coordinates.
    #[inline]
    #[must_use]
    pub fn center(&self) -> Vector3<T> {
        -(self.r.transpose() * self.t)
    }

    /// Rotate a unit direction vector from camera coordinates to world coordinates.
    #[inline]
    #[must_use]
    pub fn ray_to_world(&self, dir_cam: Vector3<T>) -> Vector3<T> {
        self.r.transpose() * dir_cam
    }

    /// Inverse pose (camera-to-world).
    #[inline]
    #[must_use]
    pub fn inverse(&self) -> Self {
        let rt = self.r.transpose();
        Self {
            r: rt,
            t: -(rt * self.t),
        }
    }

    /// Compose `self ∘ other`, mapping `p -> self.transform(other.transform(p))`.
    #[inline]
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        Self {
            r: self.r * other.r,
            t: self.r * other.t + self.t,
        }
    }

    /// Left-multiply an incremental `SO(3)` rotation update `R <- exp(omega) * R`.
    #[inline]
    #[must_use]
    pub fn apply_left_so3(&self, omega: Vector3<T>) -> Self {
        Self {
            r: so3_exp(omega) * self.r,
            t: self.t,
        }
    }

    /// Geodesic angular distance between two rotations in radians (full machine precision near `0`).
    #[must_use]
    pub fn rotation_angle_rad(&self, other: &Self) -> T {
        let rel = self.r * other.r.transpose();
        so3_log(&rel).norm()
    }
}

/// Skew-symmetric cross-product matrix `[v]ₓ`, generic over `T: RealField`.
#[inline]
#[must_use]
pub fn skew<T: RealField>(v: Vector3<T>) -> FixedMatrix<T, 3, 3> {
    FixedMatrix::cross_matrix(v)
}

/// Exponential map `so(3) -> SO(3)` delegated to `leto::so3_exp`.
#[inline]
#[must_use]
pub fn so3_exp<T: RealField>(omega: Vector3<T>) -> FixedMatrix<T, 3, 3> {
    leto::so3_exp(omega)
}

/// Logarithm map `SO(3) -> so(3)` delegated to `leto::so3_log`.
#[inline]
#[must_use]
pub fn so3_log<T: RealField>(r: &FixedMatrix<T, 3, 3>) -> Vector3<T> {
    leto::so3_log(r)
}

/// Inverse left Jacobian `J_l⁻¹(φ)` of `SO(3)` mapping a small left tangent perturbation `ε`
/// in `log(exp(ε) · exp(φ)) ≈ φ + J_l⁻¹(φ) · ε`.
#[must_use]
pub fn so3_left_jacobian_inv(phi: Vector3<f64>) -> FixedMatrix<f64, 3, 3> {
    let theta = phi.norm();
    let k = skew(phi);
    let k2 = k * k;
    let coeff = if theta < 1e-4 {
        // Taylor expansion: 1/12 + θ²/720 + θ⁴/30240
        let t2 = theta * theta;
        (1.0 / 12.0) + t2 * (1.0 / 720.0)
    } else if (core::f64::consts::PI - theta).abs() < 1e-6 {
        // Near π, θ sin θ → 0 and 1 + cos θ → 0; use half-angle cot(θ/2) = sin(θ/2)/cos? No:
        // (1 + cos θ)/(2 θ sin θ) = cot(θ/2) / (2 θ), smooth as θ → π with cot(θ/2) → 0.
        let half = 0.5 * theta;
        let cot_half = half.cos() / half.sin().max(1e-12);
        1.0 / (theta * theta) - cot_half / (2.0 * theta)
    } else {
        let half = 0.5 * theta;
        1.0 / (theta * theta) - (half.cos() / half.sin()) / (2.0 * theta)
    };
    mat3_identity::<f64>() - k * 0.5 + k2 * coeff
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn so3_exp_log_roundtrip() {
        for w in [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1e-8, -2e-8, 3e-8),
            Vector3::new(0.3, -0.5, 0.8),
            Vector3::new(std::f64::consts::PI - 1e-4, 0.0, 0.0),
        ] {
            let r = so3_exp(w);
            let w2 = so3_log(&r);
            let r2 = so3_exp(w2);
            let diff = (r - r2).iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(diff < 1e-10, "SO(3) round-trip error {diff}");
        }
        // f32 monomorphization check
        let w32 = Vector3::new(0.2_f32, -0.3_f32, 0.4_f32);
        let p32 = CameraPose::<f32>::new(so3_exp(w32), Vector3::new(1.0_f32, -2.0_f32, 3.0_f32));
        let id32 = p32.compose(&p32.inverse());
        assert!(id32.rotation_angle_rad(&CameraPose::<f32>::identity()) < 1e-5_f32);
        assert!(id32.t.norm() < 1e-5_f32);
    }

    #[test]
    fn so3_exp_log_f32_near_zero_and_pi() {
        let axis = Vector3::new(1.0_f32, -2.0_f32, 3.0_f32).normalize();
        for angle in [
            1e-5_f32,
            1e-3_f32,
            core::f32::consts::PI - 1e-3_f32,
            core::f32::consts::PI - 1e-5_f32,
            core::f32::consts::PI,
        ] {
            let w = axis * angle;
            let r = so3_exp(w);
            let w2 = so3_log(&r);
            let r2 = so3_exp(w2);
            let diff = (r - r2).iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(diff < 1e-4_f32, "angle={angle} mat diff={diff}");
            if angle < core::f32::consts::PI - 1e-4_f32 {
                let w_err = (w - w2).norm();
                assert!(w_err < 5e-4_f32, "angle={angle} w_err={w_err}");
            } else {
                // Near pi, axis is unique up to sign.
                let a_err = (w - w2).norm().min((w + w2).norm());
                assert!(a_err < 1e-3_f32, "angle={angle} axis_err={a_err}");
            }
        }
    }

    #[test]
    fn pose_compose_and_inverse() {
        let a = CameraPose::new(
            so3_exp(Vector3::new(0.2, -0.3, 0.4)),
            Vector3::new(1.0, -2.0, 3.0),
        );
        let id = a.compose(&a.inverse());
        assert!(id.rotation_angle_rad(&CameraPose::identity()) < 1e-12);
        assert!(id.t.norm() < 1e-12);
    }

    #[test]
    fn so3_left_jacobian_inv_matches_finite_diff() {
        let eps_val = 1e-7_f64;
        for phi in [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1e-5, -2e-5, 1e-5),
            Vector3::new(0.3, -0.5, 0.8),
            Vector3::new(-1.1, 0.7, 0.4),
            Vector3::new(2.2, -1.0, 0.6),
        ] {
            let r0 = so3_exp(phi);
            let jl_inv = so3_left_jacobian_inv(phi);
            for col in 0..3 {
                let mut e = [0.0_f64; 3];
                e[col] = eps_val;
                let eps = Vector3::new(e[0], e[1], e[2]);
                let p_plus = so3_log(&(so3_exp(eps) * r0));
                let p_minus = so3_log(&(so3_exp(-eps) * r0));
                let fd = (p_plus - p_minus) * (0.5 / eps_val);
                let analytic = Vector3::new(jl_inv[(0, col)], jl_inv[(1, col)], jl_inv[(2, col)]);
                let err = (fd - analytic).norm();
                assert!(err < 1e-7, "phi={phi:?} col={col} err={err}");
            }
        }
    }
}
