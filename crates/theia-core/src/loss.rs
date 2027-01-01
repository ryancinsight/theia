//! Robust M-estimator loss kernels for monomorphized optimization and BA.

use eunomia::RealField;

/// Robust loss function `ρ(s)` where `s = ||r||²` is the squared residual norm.
pub trait RobustLoss<T: RealField>: Clone + Copy + Send + Sync {
    /// Evaluate `ρ(r²)` (cost value).
    fn cost(&self, r2: T) -> T;

    /// IRLS weight `w(r²) = ρ'(r²)` such that minimizing `Σ w r²` matches the robust step.
    fn weight(&self, r2: T) -> T;
}

/// Standard squared L2 loss: `ρ(s) = s`, `w(s) = 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L2Loss;

impl<T: RealField> RobustLoss<T> for L2Loss {
    #[inline]
    fn cost(&self, r2: T) -> T {
        r2
    }

    #[inline]
    fn weight(&self, _r2: T) -> T {
        T::ONE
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
}
