//! Deterministic monomorphized RANSAC engine backed by `tyche-core::SplitMix64`.
//!
//! Replaces all private PRNG/hash copies tracked in `ritk#1866`.

use crate::error::{Result, TheiaError};
use eunomia::RealField;
use tyche_core::sampling::{Counter, Seed, SplitMix64, UserDomain};

/// Compile-time stream domain tag dedicated to `theia` RANSAC hypothesis sampling.
pub type RansacDomain = UserDomain<0x5448_4549_4152_4E53>; // "THEIARNS"

/// Counter-based deterministic PRNG stream backed by `tyche-core`.
#[derive(Clone, Copy, Debug)]
pub struct DeterministicRng {
    seed: Seed,
    draw: u64,
}

impl DeterministicRng {
    /// Create a deterministic stream from a 64-bit seed.
    #[inline]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            seed: Seed::new(seed),
            draw: 0,
        }
    }

    /// Generate the next pseudorandom `u64` via `tyche-core`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let word = Counter::<RansacDomain, SplitMix64>::word(self.seed, self.draw, 0);
        self.draw = self.draw.wrapping_add(1);
        word
    }

    /// Generate a uniform index in `[0, upper)`.
    #[inline]
    pub fn next_index(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            (self.next_u64() as usize) % upper
        }
    }

    /// Generate a uniform `f64` in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let word = Counter::<RansacDomain, SplitMix64>::unit::<f64>(self.seed, self.draw, 0);
        self.draw = self.draw.wrapping_add(1);
        word
    }
}

/// Minimal geometric model solver plugged into [`run_ransac`] / [`run_ransac_with`].
pub trait MinimalSolver<T: RealField = f64> {
    /// Candidate model type produced by this solver.
    type Model: Clone;

    /// Minimal sample count required to produce hypotheses.
    const MIN_SAMPLES: usize;

    /// Estimate zero or more candidate models from the given sample indices.
    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model>;

    /// Compute the non-negative scalar error (e.g. px or mm) for datum `idx`.
    fn error(&self, model: &Self::Model, idx: usize) -> T;

    /// Total number of available data points.
    fn len(&self) -> usize;

    /// Returns `true` when there are no data points.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Scoring policy monomorphized into [`run_ransac`] / [`run_ransac_with`].
pub trait ScoringPolicy<T: RealField = f64>: Copy + Default {
    /// Lower score is better. Returns `(score, inlier_count)`.
    fn score<M: MinimalSolver<T>>(solver: &M, model: &M::Model, threshold: T) -> (T, usize);
}

/// Classic RANSAC scoring: maximize inlier count (`score = -inliers`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StandardRansac;

impl<T: RealField> ScoringPolicy<T> for StandardRansac {
    fn score<M: MinimalSolver<T>>(solver: &M, model: &M::Model, threshold: T) -> (T, usize) {
        let mut inliers = 0usize;
        for i in 0..solver.len() {
            if solver.error(model, i) <= threshold {
                inliers += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        (-T::from_f64(inliers as f64), inliers)
    }
}

/// M-estimator sample consensus (MSAC): minimize truncated squared error.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Msac;

impl<T: RealField> ScoringPolicy<T> for Msac {
    fn score<M: MinimalSolver<T>>(solver: &M, model: &M::Model, threshold: T) -> (T, usize) {
        let mut cost = T::ZERO;
        let mut inliers = 0usize;
        if threshold == T::ZERO {
            for i in 0..solver.len() {
                let e = solver.error(model, i);
                if e.is_finite() && e <= T::ZERO {
                    inliers += 1;
                } else {
                    cost += T::ONE;
                }
            }
            return (cost, inliers);
        }
        for i in 0..solver.len() {
            let e = solver.error(model, i);
            let r = e / threshold;
            if r.is_finite() && r <= T::ONE {
                cost += r * r;
                inliers += 1;
            } else {
                cost += T::ONE;
            }
        }
        (cost, inliers)
    }
}

/// Configuration for [`run_ransac`] / [`run_ransac_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RansacConfig<T: RealField = f64> {
    /// Inlier residual threshold (units match `MinimalSolver::error`).
    pub threshold: T,
    /// Minimum iteration cap.
    pub min_iterations: usize,
    /// Maximum iteration cap.
    pub max_iterations: usize,
    /// Desired confidence in `[0, 1)`.
    pub confidence: T,
    /// Deterministic seed passed to `tyche-core`.
    pub seed: u64,
}

impl<T: RealField> Default for RansacConfig<T> {
    fn default() -> Self {
        Self {
            threshold: T::from_f64(2.0),
            min_iterations: 64,
            max_iterations: 2048,
            confidence: T::from_f64(0.995),
            seed: 0x5448_4549_4100_0001,
        }
    }
}

/// Result of a successful [`run_ransac`] / [`run_ransac_with`] run.
#[derive(Clone, Debug)]
pub struct RansacResult<Model, T: RealField = f64> {
    /// Best-scoring hypothesis.
    pub model: Model,
    /// Indices of inliers within `config.threshold`.
    pub inliers: Vec<usize>,
    /// Policy score (lower is better).
    pub score: T,
    /// Total iterations executed.
    pub iterations: usize,
}

/// Run deterministic adaptive RANSAC generic over scalar `T` with scoring policy `S`.
///
/// # Errors
/// Returns [`TheiaError::InsufficientSamples`] if `solver.len() < M::MIN_SAMPLES`,
/// or [`TheiaError::Numerical`] if no valid hypothesis is found.
pub fn run_ransac_with<T: RealField, M: MinimalSolver<T>, S: ScoringPolicy<T>>(
    solver: &M,
    config: RansacConfig<T>,
) -> Result<RansacResult<M::Model, T>> {
    let n = solver.len();
    let conf_f64 = config.confidence.to_f64();
    if n < M::MIN_SAMPLES
        || config.max_iterations == 0
        || !config.threshold.is_finite()
        || config.threshold < T::ZERO
        || !(0.0..1.0).contains(&conf_f64)
    {
        return Err(TheiaError::InsufficientSamples {
            required: M::MIN_SAMPLES,
            available: n,
        });
    }
    let min_iter = config.min_iterations.min(config.max_iterations);
    let mut rng = DeterministicRng::new(config.seed);
    let mut sample = vec![0usize; M::MIN_SAMPLES];
    let mut best: Option<(M::Model, T, usize)> = None;
    let mut dynamic_max = config.max_iterations;
    let mut iter = 0usize;

    while iter < dynamic_max && iter < config.max_iterations {
        iter += 1;
        // Draw M::MIN_SAMPLES unique indices deterministically.
        let mut drawn = 0usize;
        while drawn < M::MIN_SAMPLES {
            let idx = rng.next_index(n);
            if !sample[..drawn].contains(&idx) {
                sample[drawn] = idx;
                drawn += 1;
            }
        }
        for model in solver.estimate(&sample) {
            let (score, inlier_count) = S::score(solver, &model, config.threshold);
            if !score.is_finite() {
                continue;
            }
            let is_better = best.as_ref().is_none_or(|(_, b_score, b_inliers)| {
                score < *b_score || (score == *b_score && inlier_count > *b_inliers)
            });
            if is_better {
                best = Some((model, score, inlier_count));
                if inlier_count > M::MIN_SAMPLES {
                    #[allow(clippy::cast_precision_loss)]
                    let ratio = (inlier_count as f64) / (n as f64);
                    #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
                    let p_all = ratio.powi(M::MIN_SAMPLES as i32);
                    let p_fail = (1.0 - p_all).clamp(1e-12, 1.0 - 1e-12);
                    let needed = ((1.0 - conf_f64).max(1e-12).ln() / p_fail.ln()).ceil();
                    if needed.is_finite() && needed > 0.0 {
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let est = needed as usize;
                        dynamic_max = dynamic_max.min(est.clamp(min_iter, config.max_iterations));
                    }
                }
            }
        }
    }

    let Some((model, score, _)) = best else {
        return Err(TheiaError::Numerical("RANSAC produced no valid hypothesis"));
    };
    let inliers = (0..n)
        .filter(|&i| solver.error(&model, i) <= config.threshold)
        .collect();
    Ok(RansacResult {
        model,
        inliers,
        score,
        iterations: iter,
    })
}

/// Run deterministic adaptive RANSAC in `f64` with scoring policy `S`.
///
/// # Errors
/// Returns [`TheiaError::InsufficientSamples`] if `solver.len() < M::MIN_SAMPLES`,
/// or [`TheiaError::Numerical`] if no valid hypothesis is found.
pub fn run_ransac<M: MinimalSolver, S: ScoringPolicy>(
    solver: &M,
    config: RansacConfig,
) -> Result<RansacResult<M::Model>> {
    run_ransac_with::<f64, M, S>(solver, config)
}

/// Configuration for A-Contrario NFA RANSAC ([`run_ac_ransac`], Moisan–Moulon–Monasse IJCV 2012).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcRansacConfig {
    /// Hard upper bound on candidate inlier residual.
    pub max_threshold: f64,
    /// Characteristic error-domain scale (e.g. image diagonal for 2-D reprojection or epipolar distance).
    pub error_domain_scale: f64,
    /// Codimension of the residual (`1` for point-to-line epipolar distance, `2` for 2-D point distance).
    pub error_dim: usize,
    /// Minimum iteration count before early termination.
    pub min_iterations: usize,
    /// Maximum iteration cap.
    pub max_iterations: usize,
    /// Deterministic seed passed to `tyche-core`.
    pub seed: u64,
}

impl Default for AcRansacConfig {
    fn default() -> Self {
        Self {
            max_threshold: 16.0,
            error_domain_scale: 1000.0,
            error_dim: 1,
            min_iterations: 64,
            max_iterations: 2048,
            seed: 0x5448_4549_4141_4352,
        }
    }
}

/// Output of A-Contrario NFA RANSAC ([`run_ac_ransac`]).
#[derive(Clone, Debug)]
pub struct AcRansacResult<M> {
    /// Best model minimizing the log10 Number of False Alarms (NFA).
    pub model: M,
    /// Indices of inliers at the automatically selected `threshold`.
    pub inliers: Vec<usize>,
    /// Automatically selected residual threshold minimizing `log10_nfa`.
    pub threshold: f64,
    /// `log10(NFA)` (`< 0.0` indicates a statistically meaningful model).
    pub log10_nfa: f64,
    /// Number of sampling iterations executed.
    pub iterations: usize,
}

/// Run deterministic A-Contrario NFA RANSAC (Moisan–Moulon–Monasse, IJCV 2012) without a fixed
/// hand-tuned inlier threshold.
///
/// Precomputes the `log10(k!)` lookup table and reuses a single `(error, index)` scratch buffer
/// across all iterations (zero per-iteration heap allocations beyond model estimation).
///
/// # Errors
/// Returns [`TheiaError::InsufficientSamples`] if fewer than `MIN_SAMPLES + 1` points exist, or
/// [`TheiaError::Numerical`] on invalid configuration, overflow, or when no valid model hypothesis
/// is produced.
#[allow(clippy::too_many_lines)]
pub fn run_ac_ransac<M: MinimalSolver<f64>>(
    solver: &M,
    cfg: AcRansacConfig,
) -> Result<AcRansacResult<M::Model>> {
    let n = solver.len();
    let m_min = M::MIN_SAMPLES;
    if m_min == 0 || n <= m_min {
        return Err(TheiaError::InsufficientSamples {
            required: m_min.saturating_add(1),
            available: n,
        });
    }
    if !cfg.max_threshold.is_finite()
        || cfg.max_threshold <= 0.0
        || !cfg.error_domain_scale.is_finite()
        || cfg.error_domain_scale <= 0.0
        || cfg.error_dim == 0
    {
        return Err(TheiaError::Numerical("invalid AC-RANSAC configuration"));
    }

    // Precompute log10(k!) once in O(n) for exact binomial evaluation.
    let mut log10_fact = Vec::new();
    log10_fact
        .try_reserve_exact(n + 1)
        .map_err(|_| TheiaError::Numerical("AC-RANSAC table allocation failed"))?;
    log10_fact.push(0.0_f64);
    for k in 1..=n {
        #[allow(clippy::cast_precision_loss)]
        log10_fact.push(log10_fact[k - 1] + (k as f64).log10());
    }
    let log10_binom =
        |nn: usize, kk: usize| -> f64 { log10_fact[nn] - log10_fact[kk] - log10_fact[nn - kk] };
    #[allow(clippy::cast_precision_loss)]
    let log10_n_tests = ((n - m_min) as f64).log10();
    let inv_domain = 1.0 / cfg.error_domain_scale;
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let dim_i = cfg.error_dim.min(4) as i32;

    let mut errors = Vec::<(f64, usize)>::new();
    errors
        .try_reserve_exact(n)
        .map_err(|_| TheiaError::Numerical("AC-RANSAC scratch allocation failed"))?;
    let mut sample = vec![0usize; m_min];
    let mut rng = DeterministicRng::new(cfg.seed);

    let mut best_model: Option<M::Model> = None;
    let mut best_k = 0usize;
    let mut best_thresh = cfg.max_threshold;
    let mut best_nfa = f64::INFINITY;
    let mut max_iters = cfg.max_iterations.max(1);
    let mut iters = 0usize;

    while iters < max_iters {
        iters += 1;
        // Draw `m_min` distinct indices without replacement.
        for s in 0..m_min {
            let mut idx = rng.next_index(n);
            let mut tries = 0usize;
            while sample[..s].contains(&idx) && tries < 64 {
                idx = rng.next_index(n);
                tries += 1;
            }
            if sample[..s].contains(&idx) {
                idx = (0..n).find(|c| !sample[..s].contains(c)).unwrap_or(0);
            }
            sample[s] = idx;
        }
        for model in solver.estimate(&sample) {
            errors.clear();
            for i in 0..n {
                let e = solver.error(&model, i);
                if e.is_finite() && e >= 0.0 && e <= cfg.max_threshold {
                    errors.push((e, i));
                }
            }
            if errors.len() <= m_min {
                continue;
            }
            errors.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut local_best_nfa = f64::INFINITY;
            let mut local_best_k = 0usize;
            let mut local_best_thresh = cfg.max_threshold;
            for k in (m_min + 1)..=errors.len() {
                let e_k = errors[k - 1].0;
                // Signed 1-D distance spans [-e_k, +e_k] (factor 2); 2-D disk radius e_k scales as (2*e_k/scale)^2.
                let alpha = (2.0 * e_k * inv_domain).clamp(1e-12, 1.0).powi(dim_i);
                let log10_alpha = alpha.max(1e-300).log10();
                #[allow(clippy::cast_precision_loss)]
                let log10_nfa = log10_n_tests
                    + log10_binom(n, k)
                    + log10_binom(k, m_min)
                    + ((k - m_min) as f64) * log10_alpha;
                if log10_nfa < local_best_nfa {
                    local_best_nfa = log10_nfa;
                    local_best_k = k;
                    local_best_thresh = e_k;
                }
            }
            if local_best_nfa < best_nfa {
                best_nfa = local_best_nfa;
                best_k = local_best_k;
                best_thresh = local_best_thresh;
                best_model = Some(model);
                if best_nfa < -1.0 && best_k > m_min {
                    #[allow(clippy::cast_precision_loss)]
                    let ratio = (best_k as f64) / (n as f64);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let p_inlier = ratio.powi(m_min.min(8) as i32);
                    if p_inlier > 1e-12 && p_inlier < 1.0 {
                        let est = ((1.0_f64 - 0.995).ln() / (1.0 - p_inlier).ln()).ceil();
                        if est.is_finite() && est >= 1.0 {
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let adaptive = (est as usize).max(cfg.min_iterations);
                            max_iters = max_iters.min(adaptive.min(cfg.max_iterations.max(1)));
                        }
                    }
                }
            }
        }
    }

    let Some(model) = best_model else {
        return Err(TheiaError::Numerical("no valid AC-RANSAC hypothesis"));
    };
    let mut inliers = Vec::with_capacity(best_k);
    for i in 0..n {
        let e = solver.error(&model, i);
        if e.is_finite() && e >= 0.0 && e <= best_thresh {
            inliers.push(i);
        }
    }
    Ok(AcRansacResult {
        model,
        inliers,
        threshold: best_thresh,
        log10_nfa: best_nfa,
        iterations: iters,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    struct Line2D<'a>(&'a [[f64; 2]]);

    impl MinimalSolver for Line2D<'_> {
        type Model = [f64; 3]; // ax + by + c = 0, a^2+b^2 = 1
        const MIN_SAMPLES: usize = 2;

        fn estimate(&self, s: &[usize]) -> Vec<Self::Model> {
            let p0 = self.0[s[0]];
            let p1 = self.0[s[1]];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let norm = (dx * dx + dy * dy).sqrt();
            if norm < 1e-12 {
                return Vec::new();
            }
            let a = -dy / norm;
            let b = dx / norm;
            let c = -(a * p0[0] + b * p0[1]);
            vec![[a, b, c]]
        }

        fn error(&self, m: &Self::Model, idx: usize) -> f64 {
            let p = self.0[idx];
            (m[0] * p[0] + m[1] * p[1] + m[2]).abs()
        }

        fn len(&self) -> usize {
            self.0.len()
        }
    }

    #[test]
    fn standard_ransac_and_small_max_iterations_never_panic() {
        let pts = [
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
            [4.0, 4.0],
            [1.0, 5.0],
        ];
        let res = run_ransac::<_, StandardRansac>(
            &Line2D(&pts),
            RansacConfig {
                max_iterations: 10,
                min_iterations: 64,
                threshold: 0.1,
                confidence: 0.99,
                seed: 7,
            },
        )
        .unwrap();
        assert!(res.inliers.len() >= 2);
    }

    #[test]
    fn msac_recovers_line_with_outliers_deterministically() {
        let mut pts = Vec::new();
        for i in 0..40 {
            let x = f64::from(i);
            pts.push([x, 2.0 * x + 5.0]);
        }
        // Add 20 outliers
        for i in 0..20 {
            let x = f64::from(i * 2);
            pts.push([x, -3.0 * x + 100.0]);
        }
        let cfg = RansacConfig {
            threshold: 0.1,
            seed: 42,
            ..RansacConfig::default()
        };
        let r1 = run_ransac::<_, Msac>(&Line2D(&pts), cfg).unwrap();
        let r2 = run_ransac::<_, Msac>(&Line2D(&pts), cfg).unwrap();
        assert_eq!(r1.inliers, r2.inliers);
        assert_eq!(r1.inliers.len(), 40);
        let bad_cfg = RansacConfig {
            threshold: f64::NAN,
            ..RansacConfig::default()
        };
        assert!(run_ransac::<_, Msac>(&Line2D(&pts), bad_cfg).is_err());
    }

    #[test]
    fn ransac_with_f32_recovers_line() {
        struct Line2DF32<'a>(&'a [[f32; 2]]);
        impl MinimalSolver<f32> for Line2DF32<'_> {
            type Model = [f32; 3];
            const MIN_SAMPLES: usize = 2;
            fn estimate(&self, s: &[usize]) -> Vec<Self::Model> {
                let (p0, p1) = (self.0[s[0]], self.0[s[1]]);
                let (dx, dy) = (p1[0] - p0[0], p1[1] - p0[1]);
                let norm = (dx * dx + dy * dy).sqrt();
                if norm < 1e-6 {
                    return Vec::new();
                }
                let (a, b) = (-dy / norm, dx / norm);
                vec![[a, b, -(a * p0[0] + b * p0[1])]]
            }
            fn error(&self, m: &Self::Model, idx: usize) -> f32 {
                let p = self.0[idx];
                (m[0] * p[0] + m[1] * p[1] + m[2]).abs()
            }
            fn len(&self) -> usize {
                self.0.len()
            }
        }
        let mut pts: Vec<[f32; 2]> = (0u16..20)
            .map(|i| [f32::from(i), f32::from(i) + 1.0])
            .collect();
        pts.push([5.0, 50.0]);
        pts.push([12.0, -40.0]);
        let res = run_ransac_with::<f32, _, Msac>(
            &Line2DF32(&pts),
            RansacConfig::<f32> {
                threshold: 0.1,
                seed: 99,
                ..RansacConfig::<f32>::default()
            },
        )
        .unwrap();
        assert_eq!(res.inliers.len(), 20);
    }

    #[test]
    fn round4_ransac_threshold_zero_confidence_and_nonfinite() {
        let pts = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        // confidence == 1.0 or < 0.0 must error.
        for conf in [-0.1, 1.0, 1.5, f64::NAN] {
            assert!(
                run_ransac::<_, Msac>(
                    &Line2D(&pts),
                    RansacConfig {
                        confidence: conf,
                        ..RansacConfig::default()
                    },
                )
                .is_err()
            );
        }
        // threshold == 0.0 must score exact inliers without 0/0 NaN.
        let exact = run_ransac::<_, Msac>(
            &Line2D(&pts),
            RansacConfig {
                threshold: 0.0,
                max_iterations: 16,
                ..RansacConfig::default()
            },
        )
        .unwrap();
        assert!(exact.score.is_finite());
        assert_eq!(exact.inliers.len(), 4);
    }

    #[test]
    fn ac_ransac_recovers_line_without_fixed_threshold_and_rejects_noise() {
        let mut pts = Vec::new();
        let mut rng = DeterministicRng::new(0x1234_5678);
        // 30 inliers with small 0.25 px noise
        for i in 0..30 {
            let x = f64::from(i) * 10.0;
            let noise = (rng.next_f64() - 0.5) * 0.5;
            pts.push([x, 0.5 * x + 10.0 + noise]);
        }
        // 20 gross outliers spread over [0, 500] x [0, 500]
        for _ in 0..20 {
            pts.push([rng.next_f64() * 500.0, rng.next_f64() * 500.0]);
        }
        let res = run_ac_ransac(
            &Line2D(&pts),
            AcRansacConfig {
                max_threshold: 20.0,
                error_domain_scale: 500.0,
                error_dim: 1,
                seed: 77,
                ..AcRansacConfig::default()
            },
        )
        .unwrap();
        assert!(
            res.log10_nfa < -5.0,
            "expected strong NFA, got {}",
            res.log10_nfa
        );
        assert_eq!(res.inliers.len(), 30);
        assert!(
            res.threshold < 1.0,
            "auto threshold too large: {}",
            res.threshold
        );

        // Pure uniform random points should not yield a strong NFA.
        let noise_pts: Vec<[f64; 2]> = (0..40)
            .map(|_| [rng.next_f64() * 500.0, rng.next_f64() * 500.0])
            .collect();
        let noise_res = run_ac_ransac(
            &Line2D(&noise_pts),
            AcRansacConfig {
                max_threshold: 50.0,
                error_domain_scale: 500.0,
                error_dim: 1,
                max_iterations: 256,
                seed: 99,
                ..AcRansacConfig::default()
            },
        )
        .unwrap();
        assert!(
            noise_res.log10_nfa > -1.0,
            "pure noise should not be strongly meaningful: {}",
            noise_res.log10_nfa
        );
    }
}
