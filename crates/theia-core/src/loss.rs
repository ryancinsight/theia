//! Robust M-estimator loss kernels for monomorphized optimization and BA.

use eunomia::RealField;

/// Robust loss function `ρ(s)` where `s = ||r||²` is the squared residual norm.
pub trait RobustLoss<T: RealField>: Clone + Copy + Send + Sync {
    /// Whether this loss is purely quadratic (`ρ(s) = s`, `ρ'(s) = 1`, `ρ''(s) = 0`), enabling
    /// compile-time dead-code elimination of robust curvature weighting.
    const IS_QUADRATIC: bool = false;

    /// Evaluate `ρ(r²)` (cost value).
    fn cost(&self, r2: T) -> T;

    /// IRLS weight `w(r²) = ρ'(r²)` such that minimizing `Σ w r²` matches the robust step.
    fn weight(&self, r2: T) -> T;

    /// Second derivative `ρ''(r²)` with respect to squared residual `s = r²` (for Triggs 1999
    /// second-order robust Hessian correction).
    #[inline]
    fn second_deriv(&self, _r2: T) -> T {
        T::ZERO
    }

    /// Triggs (1999) / Zach (ECCV 2014, Theorem 1) symmetric positive-definite `2×2` robust
    /// Hessian weight matrix for a 2-D residual `(r0, r1)`, returning `(w, [w00, w01, w11])` where
    /// `w = ρ'(s)` and `W = w I₂ + w (β - 1) r̂ r̂ᵀ`.
    ///
    /// When `raw_β = 1 + 2 s ρ''(s) / ρ'(s) <= 0` (outer linear/redescending tails), falls back to
    /// exact IRLS majorization (`β = 1.0`); otherwise clamps `β = max(0.75, raw_β)` so radial
    /// contraction remains strictly convergent (`|1 - 1/β| <= 1/3`).
    #[inline]
    fn triggs_weight_2x2(&self, r0: T, r1: T) -> (T, [T; 3]) {
        if Self::IS_QUADRATIC {
            return (T::ONE, [T::ONE, T::ZERO, T::ONE]);
        }
        let s = r0 * r0 + r1 * r1;
        let w = self.weight(s);
        if w <= T::ZERO || s <= T::from_f64(1e-24) {
            return (w, [w, T::ZERO, w]);
        }
        let d2 = self.second_deriv(s);
        let raw_beta = T::ONE + T::from_f64(2.0) * s * d2 / w;
        let beta = if raw_beta <= T::ZERO {
            T::ONE
        } else {
            raw_beta.max(T::from_f64(0.75))
        };
        let scale = w * (beta - T::ONE) / s;
        let w00 = w + scale * r0 * r0;
        let w01 = scale * r0 * r1;
        let w11 = w + scale * r1 * r1;
        (w, [w00, w01, w11])
    }
}

/// Standard squared L2 loss: `ρ(s) = s`, `w(s) = 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L2Loss;

impl<T: RealField> RobustLoss<T> for L2Loss {
    const IS_QUADRATIC: bool = true;

    #[inline]
    fn cost(&self, r2: T) -> T {
        r2
    }

    #[inline]
    fn weight(&self, _r2: T) -> T {
        T::ONE
    }

    #[inline]
    fn second_deriv(&self, _r2: T) -> T {
        T::ZERO
    }
}

/// Huber loss with transition scale `delta`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HuberLoss<T> {
    /// Linear-to-quadratic threshold `delta > 0`.
    pub delta: T,
}

impl<T: RealField> RobustLoss<T> for HuberLoss<T> {
    #[inline]
    fn cost(&self, r2: T) -> T {
        let r = r2.max(T::ZERO).sqrt();
        if self.delta <= T::ZERO || r <= self.delta {
            r2
        } else {
            T::from_f64(2.0) * self.delta * r - self.delta * self.delta
        }
    }

    #[inline]
    fn weight(&self, r2: T) -> T {
        let r = r2.max(T::ZERO).sqrt();
        if self.delta <= T::ZERO || r <= self.delta {
            T::ONE
        } else {
            self.delta / r
        }
    }

    #[inline]
    fn second_deriv(&self, r2: T) -> T {
        let s = r2.max(T::ZERO);
        let r = s.sqrt();
        if self.delta <= T::ZERO || r <= self.delta || s <= T::ZERO {
            T::ZERO
        } else {
            -self.delta / (T::from_f64(2.0) * r * s)
        }
    }
}

/// Cauchy (Lorentzian) loss with scale `delta`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CauchyLoss<T> {
    /// Scale parameter `delta > 0`.
    pub delta: T,
}

impl<T: RealField> RobustLoss<T> for CauchyLoss<T> {
    #[inline]
    fn cost(&self, r2: T) -> T {
        let r2 = r2.max(T::ZERO);
        if self.delta <= T::ZERO {
            return r2;
        }
        let d2 = self.delta * self.delta;
        d2 * (T::ONE + r2 / d2).ln()
    }

    #[inline]
    fn weight(&self, r2: T) -> T {
        let r2 = r2.max(T::ZERO);
        if self.delta <= T::ZERO {
            return T::ONE;
        }
        let d2 = self.delta * self.delta;
        T::ONE / (T::ONE + r2 / d2)
    }

    #[inline]
    fn second_deriv(&self, r2: T) -> T {
        let r2 = r2.max(T::ZERO);
        if self.delta <= T::ZERO {
            return T::ZERO;
        }
        let d2 = self.delta * self.delta;
        let denom = T::ONE + r2 / d2;
        -T::ONE / (d2 * denom * denom)
    }
}

/// Tukey biweight loss with cutoff `c` (zero weight for `|r| >= c`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TukeyLoss<T> {
    /// Rejection threshold `c > 0`.
    pub c: T,
}

impl<T: RealField> RobustLoss<T> for TukeyLoss<T> {
    #[inline]
    fn cost(&self, r2: T) -> T {
        let r2 = r2.max(T::ZERO);
        if self.c <= T::ZERO {
            return T::ZERO;
        }
        let c2 = self.c * self.c;
        if r2 >= c2 {
            c2 / T::from_f64(3.0)
        } else {
            let t = T::ONE - r2 / c2;
            (c2 / T::from_f64(3.0)) * (T::ONE - t * t * t)
        }
    }

    #[inline]
    fn weight(&self, r2: T) -> T {
        let r2 = r2.max(T::ZERO);
        if self.c <= T::ZERO {
            return T::ZERO;
        }
        let c2 = self.c * self.c;
        if r2 >= c2 {
            T::ZERO
        } else {
            let t = T::ONE - r2 / c2;
            t * t
        }
    }

    #[inline]
    fn second_deriv(&self, r2: T) -> T {
        let r2 = r2.max(T::ZERO);
        if self.c <= T::ZERO {
            return T::ZERO;
        }
        let c2 = self.c * self.c;
        if r2 >= c2 {
            T::ZERO
        } else {
            let t = T::ONE - r2 / c2;
            -T::from_f64(2.0) * t / c2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robust_losses_behave_and_guard_zero_scale() {
        assert!((L2Loss.cost(4.0_f64) - 4.0).abs() < 1e-12);
        let h = HuberLoss { delta: 2.0_f64 };
        assert!((h.weight(1.0) - 1.0).abs() < 1e-12);
        assert!((h.weight(16.0) - 0.5).abs() < 1e-12);
        let c = CauchyLoss { delta: 2.0_f64 };
        assert!(c.weight(16.0) < 0.25);
        assert!(CauchyLoss { delta: 0.0_f64 }.weight(4.0).is_finite());
        let t = TukeyLoss { c: 3.0_f64 };
        assert!((t.weight(9.0)).abs() < 1e-12);
        assert!(t.weight(1.0) > 0.7);
        assert!(TukeyLoss { c: 0.0_f64 }.cost(4.0).is_finite());
    }

    #[test]
    fn second_deriv_matches_finite_diff_and_triggs_is_spd() {
        let eps = 1e-6_f64;
        let check_loss = |loss: &dyn Fn(f64) -> (f64, f64), s: f64, label: &str| {
            let (wp, _) = loss(s + eps);
            let (wm, _) = loss(s - eps);
            let (_, d2) = loss(s);
            let fd = (wp - wm) / (2.0 * eps);
            assert!((d2 - fd).abs() < 1e-6, "{label} s={s}: d2={d2} vs fd={fd}");
        };
        let huber = HuberLoss { delta: 2.0_f64 };
        let cauchy = CauchyLoss { delta: 1.5_f64 };
        let tukey = TukeyLoss { c: 3.0_f64 };
        for s in [0.5_f64, 1.5, 5.0, 12.0] {
            check_loss(&|x| (L2Loss.weight(x), L2Loss.second_deriv(x)), s, "l2");
            check_loss(&|x| (huber.weight(x), huber.second_deriv(x)), s, "huber");
            check_loss(&|x| (cauchy.weight(x), cauchy.second_deriv(x)), s, "cauchy");
            if s < 8.5 {
                check_loss(&|x| (tukey.weight(x), tukey.second_deriv(x)), s, "tukey");
            }
        }
        for (r0, r1) in [(0.0, 0.0), (1.0, -0.5), (3.0, 4.0), (10.0, -7.0)] {
            for (name, (w, [w00, w01, w11])) in [
                ("l2", L2Loss.triggs_weight_2x2(r0, r1)),
                ("huber", huber.triggs_weight_2x2(r0, r1)),
                ("cauchy", cauchy.triggs_weight_2x2(r0, r1)),
                ("tukey", tukey.triggs_weight_2x2(r0, r1)),
            ] {
                if w > 0.0 {
                    let det = w00 * w11 - w01 * w01;
                    assert!(
                        w00 > 0.0 && det > 0.0,
                        "{name} not SPD at ({r0},{r1}): [{w00},{w01},{w11}] det={det}"
                    );
                } else {
                    assert!(
                        w00.abs() < 1e-15 && w01.abs() < 1e-15 && w11.abs() < 1e-15,
                        "{name} nonzero at ({r0},{r1}): [{w00},{w01},{w11}]"
                    );
                }
            }
        }
    }
}
