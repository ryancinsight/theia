//! Combinatorial minimal-subset multilateration, triangulation, and bearing+range fusion
//! returning multimodal anisotropic 3-D probability densities.
//!
//! Instead of collapsing all observations into a single unimodal least-squares solve (where a
//! single NLOS range, clock outlier, or mismatched ray corrupts the global estimate), every
//! minimal geometric subset yields exact closed-form candidate roots with exact linearized
//! Fisher covariance. Combining all subsets into a precision-weighted Gaussian mixture exposes
//! geometric ambiguities (e.g., coplanar mirror solutions or foreground/background bimodal depth),
//! flags outlier observations via exact Bayesian inlier responsibilities, and refines the MAP mode
//! with damped heteroscedastic IRLS.

use crate::triangulation::UnitRay;
use leto::{Array2, FixedMatrix, FixedVector, Vector3};
use leto_ops::symmetric_eigen_jacobi;
use theia_core::DeterministicRng;

const EPS_LEN: f64 = 1e-12;
const OUTLIER_Z_GATE: f64 = 3.5;

/// Candidate 3-D localization hypothesis emitted by a minimal subset solver.
#[derive(Clone, Copy, Debug)]
pub struct SubsetCandidate {
    /// World-frame 3-D position estimate.
    pub point: Vector3<f64>,
    /// Linearized `3×3` position covariance matrix (world frame).
    pub covariance: FixedMatrix<f64, 3, 3>,
    /// Dimensionless geometric dilution of precision (smaller is better conditioned).
    pub gdop: f64,
}

/// Compile-time monomorphized minimal-subset localization solver.
pub trait SubsetLocalizationSolver {
    /// Single geometric observation type.
    type Observation: Copy;
    /// Per-solve nuisance state (`()` ZST for range/ray/fusion, median clock bias `f64` for TDOA).
    type Context: Copy + Default;
    /// Minimal subset cardinality (`2`, `3`, or `4`).
    const MIN_SUBSET: usize;

    /// Solve the minimal subset indexed by `indices` (length `Self::MIN_SUBSET`), writing up to 2
    /// valid roots into `out` and returning how many roots were written.
    fn solve_subset(
        obs: &[Self::Observation],
        indices: &[usize],
        min_det: f64,
        max_gdop: f64,
        out: &mut [Option<SubsetCandidate>; 2],
    ) -> usize;

    /// Estimate nuisance context at candidate point `x` from all observations.
    fn estimate_context(_obs: &[Self::Observation], _x: Vector3<f64>) -> Self::Context {
        Self::Context::default()
    }

    /// Dimensionless normalized residual (`|r| / sigma`) for observation `o` at `(x, ctx)`.
    fn residual_zscore(o: &Self::Observation, x: Vector3<f64>, ctx: Self::Context) -> f64;

    /// Perform one damped weighted Gauss–Newton / IRLS polish step.
    fn polish_step(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        ctx: Self::Context,
        weights: &[f64],
        damping: f64,
    ) -> Option<(Vector3<f64>, Self::Context)>;

    /// Compute the weighted `3×3` Cramér–Rao / Fisher position covariance at `x`.
    fn fisher_covariance(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        weights: &[f64],
    ) -> Option<FixedMatrix<f64, 3, 3>>;
}

/// Range (TOA / sphere-radius) observation from a known 3-D anchor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeAnchor {
    /// Known anchor position in world coordinates.
    pub position: Vector3<f64>,
    /// Measured Euclidean distance from anchor to target.
    pub range: f64,
    /// 1-sigma range measurement standard deviation (same length unit as `position`/`range`).
    pub sigma: f64,
}

/// Pseudorange (TDOA / unknown-clock-bias) observation from a known 3-D anchor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TdoaAnchor {
    /// Known anchor position in world coordinates.
    pub position: Vector3<f64>,
    /// Measured pseudorange `||x - position|| + bias`.
    pub pseudorange: f64,
    /// 1-sigma pseudorange standard deviation.
    pub sigma: f64,
}

/// Passive calibrated camera bearing ray observation with angular uncertainty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BearingObservation {
    /// Oriented world-frame ray from camera optical center.
    pub ray: UnitRay,
    /// 1-sigma isotropic angular uncertainty in radians.
    pub angular_sigma_rad: f64,
}

/// Active / hybrid bearing + range observation (e.g., RGB-D, `LiDAR`, or stereo depth ray).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BearingRangeObservation {
    /// Oriented world-frame ray from sensor origin.
    pub ray: UnitRay,
    /// Measured range along the ray.
    pub range: f64,
    /// 1-sigma angular uncertainty in radians.
    pub angular_sigma_rad: f64,
    /// 1-sigma range uncertainty along the ray.
    pub range_sigma: f64,
}

/// Configuration for [`solve_combinatorial_posterior`] and its typed wrappers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CombinatorialConfig {
    /// Maximum minimal subsets evaluated (exact enumeration when `C(N, m) <= max_subsets`).
    pub max_subsets: usize,
    /// Multiplier on the Scott 3-D kernel bandwidth factor.
    pub bandwidth_scale: f64,
    /// Minimum normalized Jacobian determinant (or parallax `sin(theta)`) to accept a subset.
    pub min_gdop_det: f64,
    /// Maximum allowed dimensionless GDOP/PDOP for an accepted subset root.
    pub max_gdop: f64,
    /// Mahalanobis threshold for merging converged mean-shift modes.
    pub mode_merge_mahalanobis: f64,
    /// Maximum number of retained posterior modes (sorted descending by `peak_density`).
    pub max_modes: usize,
    /// Whether to run 8-step damped Bayes-weighted IRLS polish from the raw MAP mode.
    pub polish_map: bool,
    /// Deterministic seed used when `C(N, m) > max_subsets`.
    pub seed: u64,
}

impl Default for CombinatorialConfig {
    fn default() -> Self {
        Self {
            max_subsets: 512,
            bandwidth_scale: 1.0,
            min_gdop_det: 0.05,
            max_gdop: 50.0,
            mode_merge_mahalanobis: 2.5,
            max_modes: 8,
            polish_map: true,
            seed: 0x7E1A_C0AB,
        }
    }
}

/// Single accepted minimal-subset hypothesis stored in the posterior mixture.
#[derive(Clone, Copy, Debug)]
pub struct SubsetHypothesis {
    /// Candidate 3-D position.
    pub point: Vector3<f64>,
    /// Linearized `3×3` position covariance.
    pub covariance: FixedMatrix<f64, 3, 3>,
    /// Normalized precision weight (`sum = 1`).
    pub weight: f64,
    /// Dimensionless GDOP of the subset geometry.
    pub gdop: f64,
    /// Indices of the observations forming this minimal subset (valid prefix `..subset_len`).
    pub subset_indices: [usize; 4],
    /// Number of valid entries in `subset_indices`.
    pub subset_len: u8,
}

/// Identified local mode of the combinatorial 3-D posterior density.
#[derive(Clone, Copy, Debug)]
pub struct PosteriorMode {
    /// Peak 3-D position discovered by anisotropic Gaussian mean-shift.
    pub position: Vector3<f64>,
    /// Posterior probability density evaluated at `position`.
    pub peak_density: f64,
    /// Fraction of total hypothesis weight assigned to this mode (`0..=1`).
    pub mass: f64,
    /// Number of subset hypotheses assigned to this mode.
    pub component_count: usize,
    /// Weight-averaged covariance + between-point spread around `position`.
    pub spread_covariance: FixedMatrix<f64, 3, 3>,
}

#[derive(Clone, Copy, Debug)]
struct KernelEntry {
    mu: Vector3<f64>,
    h_inv: FixedMatrix<f64, 3, 3>,
    log_norm: f64,
}

/// Multimodal 3-D probability distribution formed from combinatorial minimal subsets.
#[derive(Clone, Debug)]
pub struct CombinatorialPosterior3D {
    /// Best point estimate (polished MAP mode when `polish_map` is true, else `raw_map_mode`).
    pub map_estimate: Vector3<f64>,
    /// Unpolished global mode peak from the combinatorial Gaussian mixture.
    pub raw_map_mode: Vector3<f64>,
    /// Weighted `3×3` Fisher / Cramér–Rao covariance at `map_estimate`.
    pub fisher_covariance: FixedMatrix<f64, 3, 3>,
    /// Discovered posterior modes sorted descending by `peak_density` (`modes[0]` is the global MAP mode).
    pub modes: Vec<PosteriorMode>,
    /// Secondary-to-primary peak density ratio (`0.0` if unimodal, up to `1.0` for symmetric mirror).
    pub ambiguity_ratio: f64,
    /// Per-observation Bayesian inlier probability in `[0, 1]` evaluated at `raw_map_mode`.
    pub observation_inlier_probs: Vec<f64>,
    /// Accepted subset hypotheses contributing to the posterior.
    pub hypotheses: Vec<SubsetHypothesis>,
    /// Kish effective sample size `1 / sum(w_i^2)`.
    pub effective_sample_size: f64,
    /// Total minimal subsets evaluated (accepted + rejected).
    pub total_subsets_evaluated: usize,
    kernels: Vec<KernelEntry>,
}

impl CombinatorialPosterior3D {
    /// Evaluate the exact log-sum-exp posterior log-density at `x` (never underflows).
    #[must_use]
    pub fn log_density(&self, x: Vector3<f64>) -> f64 {
        if self.kernels.is_empty() {
            return f64::NEG_INFINITY;
        }
        let mut max_term = f64::NEG_INFINITY;
        let mut terms = Vec::with_capacity(self.kernels.len());
        for k in &self.kernels {
            let d = x - k.mu;
            let q = quad_form_3(&k.h_inv, d);
            let t = k.log_norm - 0.5 * q;
            if t > max_term {
                max_term = t;
            }
            terms.push(t);
        }
        if !max_term.is_finite() {
            return f64::NEG_INFINITY;
        }
        let sum_exp: f64 = terms.iter().map(|&t| (t - max_term).exp()).sum();
        max_term + sum_exp.ln()
    }

    /// Evaluate the posterior probability density at `x`.
    #[must_use]
    pub fn density(&self, x: Vector3<f64>) -> f64 {
        self.log_density(x).exp()
    }

    /// Compute Mahalanobis distance `sqrt((x - map)^T Fisher^{-1} (x - map))`.
    #[must_use]
    pub fn mahalanobis_distance(&self, x: Vector3<f64>) -> f64 {
        let Some(inv) = inv_sym3(&self.fisher_covariance) else {
            return f64::INFINITY;
        };
        let q = quad_form_3(&inv, x - self.map_estimate);
        q.max(0.0).sqrt()
    }

    /// Returns `true` when the secondary-to-primary density ratio meets `threshold`.
    #[must_use]
    pub fn is_ambiguous(&self, threshold: f64) -> bool {
        self.ambiguity_ratio >= threshold
    }

    /// Sample posterior density on a regular `nx × ny` XY grid at constant `z`.
    #[must_use]
    pub fn sample_density_slice_xy(
        &self,
        z: f64,
        x_range: (f64, f64),
        y_range: (f64, f64),
        nx: usize,
        ny: usize,
    ) -> Vec<f64> {
        sample_density_plane(nx, ny, x_range, y_range, |u, v| {
            self.density(Vector3::new(u, v, z))
        })
    }

    /// Sample posterior density on a regular `nx × nz` XZ grid at constant `y`.
    #[must_use]
    pub fn sample_density_slice_xz(
        &self,
        y: f64,
        x_range: (f64, f64),
        z_range: (f64, f64),
        nx: usize,
        nz: usize,
    ) -> Vec<f64> {
        sample_density_plane(nx, nz, x_range, z_range, |u, v| {
            self.density(Vector3::new(u, y, v))
        })
    }

    /// Sample posterior density on a regular `ny × nz` YZ grid at constant `x`.
    #[must_use]
    pub fn sample_density_slice_yz(
        &self,
        x: f64,
        y_range: (f64, f64),
        z_range: (f64, f64),
        ny: usize,
        nz: usize,
    ) -> Vec<f64> {
        sample_density_plane(ny, nz, y_range, z_range, |u, v| {
            self.density(Vector3::new(x, u, v))
        })
    }
}

fn sample_density_plane(
    nu: usize,
    nv: usize,
    u_range: (f64, f64),
    v_range: (f64, f64),
    f: impl Fn(f64, f64) -> f64,
) -> Vec<f64> {
    if nu == 0 || nv == 0 {
        return Vec::new();
    }
    let du = if nu > 1 {
        (u_range.1 - u_range.0) / (nu - 1) as f64
    } else {
        0.0
    };
    let dv = if nv > 1 {
        (v_range.1 - v_range.0) / (nv - 1) as f64
    } else {
        0.0
    };
    let mut out = Vec::with_capacity(nu * nv);
    for j in 0..nv {
        let v = v_range.0 + dv * j as f64;
        for i in 0..nu {
            let u = u_range.0 + du * i as f64;
            out.push(f(u, v));
        }
    }
    out
}

/// Exact `3×3` matrix determinant from rows.
#[inline]
fn det3(m: &FixedMatrix<f64, 3, 3>) -> f64 {
    m[(0, 0)] * (m[(1, 1)] * m[(2, 2)] - m[(1, 2)] * m[(2, 1)])
        - m[(0, 1)] * (m[(1, 0)] * m[(2, 2)] - m[(1, 2)] * m[(2, 0)])
        + m[(0, 2)] * (m[(1, 0)] * m[(2, 1)] - m[(1, 1)] * m[(2, 0)])
}

/// Exact scale-invariant `3×3` matrix inverse via cofactor/adjugate (stack-only, zero alloc).
fn inv3(m: &FixedMatrix<f64, 3, 3>) -> Option<FixedMatrix<f64, 3, 3>> {
    let mut scale = 0.0_f64;
    for &v in m.iter() {
        if !v.is_finite() {
            return None;
        }
        let av = v.abs();
        if av > scale {
            scale = av;
        }
    }
    if scale <= 0.0 {
        return None;
    }
    let inv_s = 1.0 / scale;
    let n = *m * inv_s;
    let d = det3(&n);
    if !d.is_finite() || d.abs() < 1e-15 {
        return None;
    }
    let inv_d = inv_s / d;
    let mut out = FixedMatrix::<f64, 3, 3>::zeros();
    out[(0, 0)] = (n[(1, 1)] * n[(2, 2)] - n[(1, 2)] * n[(2, 1)]) * inv_d;
    out[(0, 1)] = (n[(0, 2)] * n[(2, 1)] - n[(0, 1)] * n[(2, 2)]) * inv_d;
    out[(0, 2)] = (n[(0, 1)] * n[(1, 2)] - n[(0, 2)] * n[(1, 1)]) * inv_d;
    out[(1, 0)] = (n[(1, 2)] * n[(2, 0)] - n[(1, 0)] * n[(2, 2)]) * inv_d;
    out[(1, 1)] = (n[(0, 0)] * n[(2, 2)] - n[(0, 2)] * n[(2, 0)]) * inv_d;
    out[(1, 2)] = (n[(0, 2)] * n[(1, 0)] - n[(0, 0)] * n[(1, 2)]) * inv_d;
    out[(2, 0)] = (n[(1, 0)] * n[(2, 1)] - n[(1, 1)] * n[(2, 0)]) * inv_d;
    out[(2, 1)] = (n[(0, 1)] * n[(2, 0)] - n[(0, 0)] * n[(2, 1)]) * inv_d;
    out[(2, 2)] = (n[(0, 0)] * n[(1, 1)] - n[(0, 1)] * n[(1, 0)]) * inv_d;
    out.iter().all(|v| v.is_finite()).then_some(out)
}

#[inline]
fn symmetrize3(m: FixedMatrix<f64, 3, 3>) -> FixedMatrix<f64, 3, 3> {
    let mut s = m;
    let a01 = 0.5 * (m[(0, 1)] + m[(1, 0)]);
    let a02 = 0.5 * (m[(0, 2)] + m[(2, 0)]);
    let a12 = 0.5 * (m[(1, 2)] + m[(2, 1)]);
    s[(0, 1)] = a01;
    s[(1, 0)] = a01;
    s[(0, 2)] = a02;
    s[(2, 0)] = a02;
    s[(1, 2)] = a12;
    s[(2, 1)] = a12;
    s
}

#[inline]
fn inv_sym3(m: &FixedMatrix<f64, 3, 3>) -> Option<FixedMatrix<f64, 3, 3>> {
    inv3(m).map(symmetrize3)
}

#[inline]
fn trace3(m: &FixedMatrix<f64, 3, 3>) -> f64 {
    m[(0, 0)] + m[(1, 1)] + m[(2, 2)]
}

#[inline]
fn quad_form_3(m: &FixedMatrix<f64, 3, 3>, v: Vector3<f64>) -> f64 {
    let x = [v.x, v.y, v.z];
    let mut s = 0.0_f64;
    for (r, &xr) in x.iter().enumerate() {
        for (c, &xc) in x.iter().enumerate() {
            s += xr * m[(r, c)] * xc;
        }
    }
    s
}

#[inline]
fn mat3_mul_vec(m: &FixedMatrix<f64, 3, 3>, v: Vector3<f64>) -> Vector3<f64> {
    Vector3::new(
        m[(0, 0)] * v.x + m[(0, 1)] * v.y + m[(0, 2)] * v.z,
        m[(1, 0)] * v.x + m[(1, 1)] * v.y + m[(1, 2)] * v.z,
        m[(2, 0)] * v.x + m[(2, 1)] * v.y + m[(2, 2)] * v.z,
    )
}

#[inline]
fn vec_is_finite(v: Vector3<f64>) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn outer_scale3(u: Vector3<f64>, s: f64) -> FixedMatrix<f64, 3, 3> {
    FixedMatrix::outer_product(u, u) * s
}

/// Floor eigenvalues of a symmetric `3×3` covariance matrix using `leto_ops::symmetric_eigen_jacobi`.
fn regularize_cov3(cov: &FixedMatrix<f64, 3, 3>, min_eig: f64) -> Option<FixedMatrix<f64, 3, 3>> {
    let s = symmetrize3(*cov);
    let data = vec![
        s[(0, 0)],
        s[(0, 1)],
        s[(0, 2)],
        s[(1, 0)],
        s[(1, 1)],
        s[(1, 2)],
        s[(2, 0)],
        s[(2, 1)],
        s[(2, 2)],
    ];
    let arr = Array2::from_shape_vec([3, 3], data).ok()?;
    let eig = symmetric_eigen_jacobi(&arr.view()).ok()?;
    let mut out = FixedMatrix::<f64, 3, 3>::zeros();
    for k in 0..3 {
        let lam = eig.eigenvalues[k];
        if !lam.is_finite() {
            return None;
        }
        let v = Vector3::new(
            eig.eigenvectors[[0, k]],
            eig.eigenvectors[[1, k]],
            eig.eigenvectors[[2, k]],
        );
        out += outer_scale3(v, lam.max(min_eig));
    }
    Some(symmetrize3(out))
}

fn solve_lin3(a: &FixedMatrix<f64, 3, 3>, b: Vector3<f64>) -> Option<Vector3<f64>> {
    let inv = inv3(a)?;
    let sol = mat3_mul_vec(&inv, b);
    vec_is_finite(sol).then_some(sol)
}

fn cov_from_j_diag(
    j: &FixedMatrix<f64, 3, 3>,
    var: [f64; 3],
) -> Option<(FixedMatrix<f64, 3, 3>, f64)> {
    let jinv = inv3(j)?;
    let mut gdop_sq = 0.0_f64;
    let mut cov = FixedMatrix::<f64, 3, 3>::zeros();
    for r in 0..3 {
        for c in 0..3 {
            let mut sum = 0.0_f64;
            for (k, &vk) in var.iter().enumerate() {
                sum += jinv[(r, k)] * vk * jinv[(c, k)];
            }
            cov[(r, c)] = sum;
        }
        for k in 0..3 {
            gdop_sq += jinv[(r, k)] * jinv[(r, k)];
        }
    }
    let gdop = gdop_sq.max(0.0).sqrt();
    (gdop.is_finite()).then_some((symmetrize3(cov), gdop))
}

/// Exact 3-sphere trilateration minimal solver (`MIN_SUBSET = 3`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Trilateration3Sphere;

fn trilaterate_root_candidate(
    anchors: &[RangeAnchor; 3],
    pt: Vector3<f64>,
    ez: Vector3<f64>,
    clamped_tangent: bool,
    min_det: f64,
    max_gdop: f64,
) -> Option<SubsetCandidate> {
    if !vec_is_finite(pt) {
        return None;
    }
    let mut j = FixedMatrix::<f64, 3, 3>::zeros();
    let mut var = [0.0_f64; 3];
    for (k, a) in anchors.iter().enumerate() {
        let diff = pt - a.position;
        let len = diff.norm();
        if !len.is_finite() || len < EPS_LEN {
            return None;
        }
        let u = diff * (1.0 / len);
        j[(k, 0)] = u.x;
        j[(k, 1)] = u.y;
        j[(k, 2)] = u.z;
        var[k] = a.sigma * a.sigma;
    }
    if det3(&j).abs() >= min_det {
        let (covariance, gdop) = cov_from_j_diag(&j, var)?;
        return (gdop <= max_gdop).then_some(SubsetCandidate {
            point: pt,
            covariance,
            gdop,
        });
    }
    if !clamped_tangent {
        return None;
    }
    let s_max = anchors[0].sigma.max(anchors[1].sigma).max(anchors[2].sigma);
    let mut info = outer_scale3(ez, 1.0 / (s_max * s_max));
    for (k, &vk) in var.iter().enumerate() {
        let u = Vector3::new(j[(k, 0)], j[(k, 1)], j[(k, 2)]);
        info += outer_scale3(u, 1.0 / vk);
    }
    let covariance = inv_sym3(&info)?;
    let gdop = trace3(&covariance).max(0.0).sqrt() / s_max;
    (gdop.is_finite() && gdop <= max_gdop).then_some(SubsetCandidate {
        point: pt,
        covariance,
        gdop,
    })
}

impl SubsetLocalizationSolver for Trilateration3Sphere {
    type Observation = RangeAnchor;
    type Context = ();
    const MIN_SUBSET: usize = 3;

    fn solve_subset(
        obs: &[Self::Observation],
        indices: &[usize],
        min_det: f64,
        max_gdop: f64,
        out: &mut [Option<SubsetCandidate>; 2],
    ) -> usize {
        if indices.len() < 3 {
            return 0;
        }
        let a = [obs[indices[0]], obs[indices[1]], obs[indices[2]]];
        if a.iter().any(|o| {
            !vec_is_finite(o.position)
                || !o.range.is_finite()
                || o.range < 0.0
                || !o.sigma.is_finite()
                || o.sigma <= 0.0
        }) {
            return 0;
        }
        let p10 = a[1].position - a[0].position;
        let d = p10.norm();
        if d < EPS_LEN || !d.is_finite() {
            return 0;
        }
        let ex = p10 * (1.0 / d);
        let p20 = a[2].position - a[0].position;
        let i_proj = ex.dot(p20);
        let ey_raw = p20 - ex * i_proj;
        let j_proj = ey_raw.norm();
        if j_proj < EPS_LEN || !j_proj.is_finite() {
            return 0;
        }
        let ey = ey_raw * (1.0 / j_proj);
        let ez = ex.cross(ey);
        let (r0, r1, r2) = (a[0].range, a[1].range, a[2].range);
        let x = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d);
        let y = (r0 * r0 - r2 * r2 + i_proj * i_proj + j_proj * j_proj) / (2.0 * j_proj)
            - (i_proj / j_proj) * x;
        let z_sq = r0 * r0 - x * x - y * y;
        let s_max = a[0].sigma.max(a[1].sigma).max(a[2].sigma);
        if !z_sq.is_finite() || z_sq < -(2.0 * s_max).powi(2) {
            return 0;
        }
        let base = a[0].position + ex * x + ey * y;
        let mut count = 0usize;
        if z_sq <= 1e-18 {
            if let Some(c) = trilaterate_root_candidate(&a, base, ez, true, min_det, max_gdop) {
                out[count] = Some(c);
                count += 1;
            }
        } else {
            let z = z_sq.sqrt();
            for sign in [1.0_f64, -1.0_f64] {
                if let Some(c) = trilaterate_root_candidate(
                    &a,
                    base + ez * (sign * z),
                    ez,
                    false,
                    min_det,
                    max_gdop,
                ) {
                    out[count] = Some(c);
                    count += 1;
                }
            }
        }
        count
    }

    fn residual_zscore(o: &Self::Observation, x: Vector3<f64>, _ctx: Self::Context) -> f64 {
        let dist = (x - o.position).norm();
        if !dist.is_finite() || !o.sigma.is_finite() || o.sigma <= 0.0 {
            return 1e6;
        }
        ((dist - o.range) / o.sigma).abs()
    }

    fn polish_step(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        _ctx: Self::Context,
        weights: &[f64],
        damping: f64,
    ) -> Option<(Vector3<f64>, Self::Context)> {
        let mut h = FixedMatrix::<f64, 3, 3>::zeros();
        let mut g = FixedVector::<f64, 3>::zeros();
        for (o, &w) in obs.iter().zip(weights) {
            if w <= 1e-12 || o.sigma <= 0.0 {
                continue;
            }
            let diff = x - o.position;
            let dist = diff.norm();
            if dist < EPS_LEN || !dist.is_finite() {
                continue;
            }
            let u = diff * (1.0 / dist);
            let iw = w / (o.sigma * o.sigma);
            let r = dist - o.range;
            h += outer_scale3(u, iw);
            g += FixedVector::new([u.x, u.y, u.z]) * (-iw * r);
        }
        for i in 0..3 {
            h[(i, i)] += damping * (h[(i, i)].abs() + 1.0);
        }
        let step = h.solve_cholesky(&g)?;
        let next = x + Vector3::new(step[0], step[1], step[2]);
        vec_is_finite(next).then_some((next, ()))
    }

    fn fisher_covariance(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        weights: &[f64],
    ) -> Option<FixedMatrix<f64, 3, 3>> {
        let mut f = FixedMatrix::<f64, 3, 3>::zeros();
        for (o, &w) in obs.iter().zip(weights) {
            if w <= 1e-12 || o.sigma <= 0.0 {
                continue;
            }
            let diff = x - o.position;
            let dist = diff.norm();
            if dist < EPS_LEN || !dist.is_finite() {
                continue;
            }
            let u = diff * (1.0 / dist);
            f += outer_scale3(u, w / (o.sigma * o.sigma));
        }
        inv_sym3(&f)
    }
}

/// Exact 4-anchor pseudorange (TDOA) minimal solver (`MIN_SUBSET = 4`).
///
/// Immune to reference-anchor corruption because each subset only couples the 4 anchors inside
/// that subset; outliers at anchor `0` never contaminate subsets excluding anchor `0`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MultilaterationTdoa4;

fn tdoa_schur_info(
    obs: &[TdoaAnchor],
    x: Vector3<f64>,
    weights: Option<&[f64]>,
    unit_sigma: bool,
) -> Option<(FixedMatrix<f64, 3, 3>, FixedMatrix<f64, 3, 3>)> {
    let mut f_xx = FixedMatrix::<f64, 3, 3>::zeros();
    let mut f_xb = Vector3::new(0.0, 0.0, 0.0);
    let mut f_bb = 0.0_f64;
    let mut f_unit_xx = FixedMatrix::<f64, 3, 3>::zeros();
    let mut f_unit_xb = Vector3::new(0.0, 0.0, 0.0);
    let mut f_unit_bb = 0.0_f64;
    for (idx, o) in obs.iter().enumerate() {
        let w = weights.map_or(1.0, |ws| ws[idx]);
        if w <= 1e-12 || o.sigma <= 0.0 {
            continue;
        }
        let diff = x - o.position;
        let dist = diff.norm();
        if dist < EPS_LEN || !dist.is_finite() {
            return None;
        }
        let u = diff * (1.0 / dist);
        let iw = if unit_sigma {
            w
        } else {
            w / (o.sigma * o.sigma)
        };
        f_xx += outer_scale3(u, iw);
        f_xb += u * iw;
        f_bb += iw;
        f_unit_xx += outer_scale3(u, w);
        f_unit_xb += u * w;
        f_unit_bb += w;
    }
    if f_bb <= 1e-18 || f_unit_bb <= 1e-18 {
        return None;
    }
    let f_marg = symmetrize3(f_xx - outer_scale3(f_xb, 1.0 / f_bb));
    let fu_marg = symmetrize3(f_unit_xx - outer_scale3(f_unit_xb, 1.0 / f_unit_bb));
    Some((f_marg, fu_marg))
}

fn tdoa_root_candidate(
    anchors: &[TdoaAnchor; 4],
    pt: Vector3<f64>,
    min_det: f64,
    max_gdop: f64,
) -> Option<SubsetCandidate> {
    if !vec_is_finite(pt) {
        return None;
    }
    let mut j4 = [[0.0_f64; 4]; 4];
    for (k, a) in anchors.iter().enumerate() {
        let diff = pt - a.position;
        let len = diff.norm();
        if !len.is_finite() || len < EPS_LEN {
            return None;
        }
        let u = diff * (1.0 / len);
        j4[k] = [u.x, u.y, u.z, 1.0];
    }
    // Determinant of 4×4 matrix with last column of 1s equals det of 3×3 row differences.
    let mut dmat = FixedMatrix::<f64, 3, 3>::zeros();
    for k in 0..3 {
        for c in 0..3 {
            dmat[(k, c)] = j4[k + 1][c] - j4[0][c];
        }
    }
    if det3(&dmat).abs() < min_det {
        return None;
    }
    let (f_marg, fu_marg) = tdoa_schur_info(anchors, pt, None, false)?;
    let cov = inv_sym3(&f_marg)?;
    let cov_unit = inv_sym3(&fu_marg)?;
    let gdop = trace3(&cov_unit).max(0.0).sqrt();
    (gdop.is_finite() && gdop <= max_gdop).then_some(SubsetCandidate {
        point: pt,
        covariance: cov,
        gdop,
    })
}

fn solve_tdoa_quadratic(qa: f64, qb: f64, qc: f64) -> ([f64; 2], usize) {
    if qa.abs() < 1e-12 {
        if qb.abs() < 1e-12 {
            return ([0.0, 0.0], 0);
        }
        return ([-qc / qb, 0.0], 1);
    }
    let disc = qb * qb - 4.0 * qa * qc;
    if !disc.is_finite() || disc < -1e-12 {
        return ([0.0, 0.0], 0);
    }
    if disc <= 1e-12 {
        return ([-qb / (2.0 * qa), 0.0], 1);
    }
    let s = disc.sqrt();
    let r1 = (-qb - s) / (2.0 * qa);
    let r2 = (-qb + s) / (2.0 * qa);
    ([r1, r2], 2)
}

impl SubsetLocalizationSolver for MultilaterationTdoa4 {
    type Observation = TdoaAnchor;
    type Context = f64;
    const MIN_SUBSET: usize = 4;

    fn solve_subset(
        obs: &[Self::Observation],
        indices: &[usize],
        min_det: f64,
        max_gdop: f64,
        out: &mut [Option<SubsetCandidate>; 2],
    ) -> usize {
        if indices.len() < 4 {
            return 0;
        }
        let a = [
            obs[indices[0]],
            obs[indices[1]],
            obs[indices[2]],
            obs[indices[3]],
        ];
        if a.iter().any(|o| {
            !vec_is_finite(o.position)
                || !o.pseudorange.is_finite()
                || !o.sigma.is_finite()
                || o.sigma <= 0.0
        }) {
            return 0;
        }
        let mut mat = FixedMatrix::<f64, 3, 3>::zeros();
        let mut ak = [Vector3::new(0.0, 0.0, 0.0); 3];
        let mut dk = [0.0_f64; 3];
        let mut u = [0.0_f64; 3];
        let mut v = [0.0_f64; 3];
        let mut scale = 1.0_f64;
        for k in 0..3 {
            let rel = a[k + 1].position - a[0].position;
            let n = rel.norm();
            if n < EPS_LEN || !n.is_finite() {
                return 0;
            }
            scale *= n;
            ak[k] = rel;
            dk[k] = a[k + 1].pseudorange - a[0].pseudorange;
            mat[(k, 0)] = rel.x;
            mat[(k, 1)] = rel.y;
            mat[(k, 2)] = rel.z;
            u[k] = 0.5 * (rel.norm_squared() - dk[k] * dk[k]);
            v[k] = -dk[k];
        }
        if det3(&mat).abs() < 1e-6 * scale {
            return 0;
        }
        let Some(y0) = solve_lin3(&mat, Vector3::new(u[0], u[1], u[2])) else {
            return 0;
        };
        let Some(y1) = solve_lin3(&mat, Vector3::new(v[0], v[1], v[2])) else {
            return 0;
        };
        let (roots, n_roots) =
            solve_tdoa_quadratic(y1.norm_squared() - 1.0, 2.0 * y0.dot(y1), y0.norm_squared());
        let mut count = 0usize;
        for &r0 in &roots[..n_roots] {
            if !r0.is_finite() || r0 <= 1e-9 {
                continue;
            }
            if dk.iter().any(|&d| r0 + d <= 1e-9) {
                continue;
            }
            let y = y0 + y1 * r0;
            let tol = 1e-5 * (1.0 + r0);
            let ok = (0..3).all(|k| (((y - ak[k]).norm() - r0) - dk[k]).abs() <= tol);
            if !ok {
                continue;
            }
            let pt = a[0].position + y;
            if let Some(c) = tdoa_root_candidate(&a, pt, min_det, max_gdop) {
                out[count] = Some(c);
                count += 1;
            }
        }
        count
    }

    fn estimate_context(obs: &[Self::Observation], x: Vector3<f64>) -> Self::Context {
        let mut biases: Vec<f64> = obs
            .iter()
            .filter_map(|o| {
                let d = (x - o.position).norm();
                let b = o.pseudorange - d;
                b.is_finite().then_some(b)
            })
            .collect();
        if biases.is_empty() {
            return 0.0;
        }
        biases.sort_by(f64::total_cmp);
        let mid = biases.len() / 2;
        if biases.len().is_multiple_of(2) {
            0.5 * (biases[mid - 1] + biases[mid])
        } else {
            biases[mid]
        }
    }

    fn residual_zscore(o: &Self::Observation, x: Vector3<f64>, bias: Self::Context) -> f64 {
        let dist = (x - o.position).norm();
        if !dist.is_finite() || !bias.is_finite() || !o.sigma.is_finite() || o.sigma <= 0.0 {
            return 1e6;
        }
        ((dist + bias - o.pseudorange) / o.sigma).abs()
    }

    fn polish_step(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        bias: Self::Context,
        weights: &[f64],
        damping: f64,
    ) -> Option<(Vector3<f64>, Self::Context)> {
        let mut h = FixedMatrix::<f64, 4, 4>::zeros();
        let mut g = FixedVector::<f64, 4>::zeros();
        for (o, &w) in obs.iter().zip(weights) {
            if w <= 1e-12 || o.sigma <= 0.0 {
                continue;
            }
            let diff = x - o.position;
            let dist = diff.norm();
            if dist < EPS_LEN || !dist.is_finite() {
                continue;
            }
            let u = diff * (1.0 / dist);
            let row = [u.x, u.y, u.z, 1.0];
            let iw = w / (o.sigma * o.sigma);
            let r = dist + bias - o.pseudorange;
            for r_i in 0..4 {
                g[r_i] += -iw * r * row[r_i];
                for c_i in 0..4 {
                    h[(r_i, c_i)] += iw * row[r_i] * row[c_i];
                }
            }
        }
        for i in 0..4 {
            h[(i, i)] += damping * (h[(i, i)].abs() + 1.0);
        }
        let step = h.solve_cholesky(&g)?;
        let next = x + Vector3::new(step[0], step[1], step[2]);
        let next_b = bias + step[3];
        (vec_is_finite(next) && next_b.is_finite()).then_some((next, next_b))
    }

    fn fisher_covariance(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        weights: &[f64],
    ) -> Option<FixedMatrix<f64, 3, 3>> {
        let (f_marg, _) = tdoa_schur_info(obs, x, Some(weights), false)?;
        inv_sym3(&f_marg)
    }
}

/// Exact pairwise passive-bearing ray intersection solver (`MIN_SUBSET = 2`).
#[derive(Clone, Copy, Debug, Default)]
pub struct BearingRayPairs;

impl SubsetLocalizationSolver for BearingRayPairs {
    type Observation = BearingObservation;
    type Context = ();
    const MIN_SUBSET: usize = 2;

    fn solve_subset(
        obs: &[Self::Observation],
        indices: &[usize],
        min_det: f64,
        max_gdop: f64,
        out: &mut [Option<SubsetCandidate>; 2],
    ) -> usize {
        if indices.len() < 2 {
            return 0;
        }
        let (a, b) = (obs[indices[0]], obs[indices[1]]);
        if !a.angular_sigma_rad.is_finite()
            || !b.angular_sigma_rad.is_finite()
            || a.angular_sigma_rad <= 0.0
            || b.angular_sigma_rad <= 0.0
        {
            return 0;
        }
        let (d0, d1) = (a.ray.dir, b.ray.dir);
        let c = d0.dot(d1);
        let sin_sq = (1.0 - c * c).max(0.0);
        let sin_t = sin_sq.sqrt();
        if sin_t < min_det || !sin_t.is_finite() {
            return 0;
        }
        let gdop = 1.0 / sin_t;
        if gdop > max_gdop {
            return 0;
        }
        let r = b.ray.origin - a.ray.origin;
        let r0 = d0.dot(r);
        let r1 = d1.dot(r);
        let t0 = (r0 - c * r1) / sin_sq;
        let t1 = (c * r0 - r1) / sin_sq;
        if !t0.is_finite() || !t1.is_finite() || t0 <= 1e-6 || t1 <= 1e-6 {
            return 0;
        }
        let p0 = a.ray.origin + d0 * t0;
        let p1 = b.ray.origin + d1 * t1;
        let s0 = t0 * a.angular_sigma_rad;
        let s1 = t1 * b.angular_sigma_rad;
        let skew_dist = (p1 - p0).norm();
        if skew_dist > 8.0 * (s0 * s0 + s1 * s1).sqrt() {
            return 0;
        }
        let eye = FixedMatrix::<f64, 3, 3>::identity();
        let i0 = (eye - FixedMatrix::outer_product(d0, d0)) * (1.0 / (s0 * s0));
        let i1 = (eye - FixedMatrix::outer_product(d1, d1)) * (1.0 / (s1 * s1));
        let info = symmetrize3(i0 + i1);
        let Some(cov) = inv_sym3(&info) else {
            return 0;
        };
        let pt = mat3_mul_vec(&cov, mat3_mul_vec(&i0, p0) + mat3_mul_vec(&i1, p1));
        if !vec_is_finite(pt) {
            return 0;
        }
        out[0] = Some(SubsetCandidate {
            point: pt,
            covariance: cov,
            gdop,
        });
        1
    }

    fn residual_zscore(o: &Self::Observation, x: Vector3<f64>, _ctx: Self::Context) -> f64 {
        let v = x - o.ray.origin;
        let t = v.dot(o.ray.dir);
        if !t.is_finite()
            || t <= 1e-6
            || !o.angular_sigma_rad.is_finite()
            || o.angular_sigma_rad <= 0.0
        {
            return 1e6;
        }
        let perp = (v - o.ray.dir * t).norm();
        perp / (t * o.angular_sigma_rad)
    }

    fn polish_step(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        _ctx: Self::Context,
        weights: &[f64],
        damping: f64,
    ) -> Option<(Vector3<f64>, Self::Context)> {
        let eye = FixedMatrix::<f64, 3, 3>::identity();
        let mut h = FixedMatrix::<f64, 3, 3>::zeros();
        let mut g = FixedVector::<f64, 3>::zeros();
        for (o, &w) in obs.iter().zip(weights) {
            if w <= 1e-12 || o.angular_sigma_rad <= 0.0 {
                continue;
            }
            let v = x - o.ray.origin;
            let t = v.dot(o.ray.dir);
            if t <= 1e-6 || !t.is_finite() {
                continue;
            }
            let sigma = t * o.angular_sigma_rad;
            let proj =
                (eye - FixedMatrix::outer_product(o.ray.dir, o.ray.dir)) * (w / (sigma * sigma));
            let res = mat3_mul_vec(&proj, v);
            h += proj;
            g += FixedVector::new([-res.x, -res.y, -res.z]);
        }
        for i in 0..3 {
            h[(i, i)] += damping * (h[(i, i)].abs() + 1.0);
        }
        let step = h.solve_cholesky(&g)?;
        let next = x + Vector3::new(step[0], step[1], step[2]);
        vec_is_finite(next).then_some((next, ()))
    }

    fn fisher_covariance(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        weights: &[f64],
    ) -> Option<FixedMatrix<f64, 3, 3>> {
        let eye = FixedMatrix::<f64, 3, 3>::identity();
        let mut info = FixedMatrix::<f64, 3, 3>::zeros();
        for (o, &w) in obs.iter().zip(weights) {
            if w <= 1e-12 || o.angular_sigma_rad <= 0.0 {
                continue;
            }
            let t = (x - o.ray.origin).dot(o.ray.dir);
            if t <= 1e-6 || !t.is_finite() {
                continue;
            }
            let sigma = t * o.angular_sigma_rad;
            info +=
                (eye - FixedMatrix::outer_product(o.ray.dir, o.ray.dir)) * (w / (sigma * sigma));
        }
        inv_sym3(&symmetrize3(info))
    }
}

/// Anisotropic bearing + range Gaussian pair fusion solver (`MIN_SUBSET = 2`).
#[derive(Clone, Copy, Debug, Default)]
pub struct BearingRangeFusion;

fn bearing_range_info(
    o: &BearingRangeObservation,
) -> Option<(Vector3<f64>, FixedMatrix<f64, 3, 3>)> {
    if !o.range.is_finite()
        || o.range <= 1e-6
        || !o.angular_sigma_rad.is_finite()
        || o.angular_sigma_rad <= 0.0
        || !o.range_sigma.is_finite()
        || o.range_sigma <= 0.0
    {
        return None;
    }
    let d = o.ray.dir;
    let mu = o.ray.origin + d * o.range;
    let eye = FixedMatrix::<f64, 3, 3>::identity();
    let dd = FixedMatrix::outer_product(d, d);
    let perp = eye - dd;
    let s_t = o.range * o.angular_sigma_rad;
    let info = dd * (1.0 / (o.range_sigma * o.range_sigma)) + perp * (1.0 / (s_t * s_t));
    vec_is_finite(mu).then_some((mu, symmetrize3(info)))
}

impl SubsetLocalizationSolver for BearingRangeFusion {
    type Observation = BearingRangeObservation;
    type Context = ();
    const MIN_SUBSET: usize = 2;

    fn solve_subset(
        obs: &[Self::Observation],
        indices: &[usize],
        _min_det: f64,
        max_gdop: f64,
        out: &mut [Option<SubsetCandidate>; 2],
    ) -> usize {
        if indices.len() < 2 {
            return 0;
        }
        let Some((mu_i, f_i)) = bearing_range_info(&obs[indices[0]]) else {
            return 0;
        };
        let Some((mu_j, f_j)) = bearing_range_info(&obs[indices[1]]) else {
            return 0;
        };
        let f_ij = symmetrize3(f_i + f_j);
        let Some(cov) = inv_sym3(&f_ij) else {
            return 0;
        };
        let pt = mat3_mul_vec(&cov, mat3_mul_vec(&f_i, mu_i) + mat3_mul_vec(&f_j, mu_j));
        if !vec_is_finite(pt) {
            return 0;
        }
        let chi2 = quad_form_3(&f_i, mu_i - pt) + quad_form_3(&f_j, mu_j - pt);
        if !chi2.is_finite() || chi2 > 36.0 {
            return 0;
        }
        let gdop = (1.0 + 0.1 * chi2).sqrt();
        if gdop > max_gdop {
            return 0;
        }
        out[0] = Some(SubsetCandidate {
            point: pt,
            covariance: cov,
            gdop,
        });
        1
    }

    fn residual_zscore(o: &Self::Observation, x: Vector3<f64>, _ctx: Self::Context) -> f64 {
        let Some((mu, info)) = bearing_range_info(o) else {
            return 1e6;
        };
        let chi2 = quad_form_3(&info, x - mu).max(0.0);
        (chi2 / 3.0).sqrt()
    }

    fn polish_step(
        obs: &[Self::Observation],
        x: Vector3<f64>,
        _ctx: Self::Context,
        weights: &[f64],
        damping: f64,
    ) -> Option<(Vector3<f64>, Self::Context)> {
        let mut h = FixedMatrix::<f64, 3, 3>::zeros();
        let mut g = FixedVector::<f64, 3>::zeros();
        for (o, &w) in obs.iter().zip(weights) {
            if w <= 1e-12 {
                continue;
            }
            let Some((mu, info)) = bearing_range_info(o) else {
                continue;
            };
            let wf = info * w;
            let rhs = mat3_mul_vec(&wf, mu - x);
            h += wf;
            g += FixedVector::new([rhs.x, rhs.y, rhs.z]);
        }
        for i in 0..3 {
            h[(i, i)] += damping * (h[(i, i)].abs() + 1.0);
        }
        let step = h.solve_cholesky(&g)?;
        let next = x + Vector3::new(step[0], step[1], step[2]);
        vec_is_finite(next).then_some((next, ()))
    }

    fn fisher_covariance(
        obs: &[Self::Observation],
        _x: Vector3<f64>,
        weights: &[f64],
    ) -> Option<FixedMatrix<f64, 3, 3>> {
        let mut f = FixedMatrix::<f64, 3, 3>::zeros();
        for (o, &w) in obs.iter().zip(weights) {
            if w <= 1e-12 {
                continue;
            }
            let Some((_, info)) = bearing_range_info(o) else {
                continue;
            };
            f += info * w;
        }
        inv_sym3(&symmetrize3(f))
    }
}

fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res = 1usize;
    for i in 0..k {
        res = res.saturating_mul(n - i) / (i + 1);
    }
    res
}

fn enumerate_subsets(n: usize, m: usize, max_subsets: usize, seed: u64) -> Vec<[usize; 4]> {
    let total = binomial(n, m);
    let mut out = Vec::with_capacity(total.min(max_subsets));
    if total <= max_subsets {
        let mut idx = [0usize; 4];
        for (k, slot) in idx.iter_mut().enumerate().take(m) {
            *slot = k;
        }
        loop {
            out.push(idx);
            let mut pos = m;
            while pos > 0 {
                pos -= 1;
                if idx[pos] != pos + n - m {
                    idx[pos] += 1;
                    for j in (pos + 1)..m {
                        idx[j] = idx[j - 1] + 1;
                    }
                    pos = usize::MAX;
                    break;
                }
            }
            if pos != usize::MAX {
                break;
            }
        }
        return out;
    }
    let mut rng = DeterministicRng::new(seed);
    let mut seen = std::collections::BTreeSet::<[usize; 4]>::new();
    let cap = max_subsets.saturating_mul(16).max(64);
    for _ in 0..cap {
        if out.len() >= max_subsets {
            break;
        }
        let mut pick = [0usize; 4];
        let mut k = 0usize;
        while k < m {
            let v = rng.next_index(n);
            if !pick[..k].contains(&v) {
                pick[k] = v;
                k += 1;
            }
        }
        pick[..m].sort_unstable();
        if seen.insert(pick) {
            out.push(pick);
        }
    }
    out
}

fn scene_scale_from_points(hyps: &[SubsetHypothesis]) -> f64 {
    let mut sum = Vector3::new(0.0, 0.0, 0.0);
    for h in hyps {
        sum += h.point;
    }
    let mean = sum * (1.0 / hyps.len() as f64);
    let mut max_r = 1e-3_f64;
    for h in hyps {
        let r = (h.point - mean).norm();
        if r.is_finite() && r > max_r {
            max_r = r;
        }
    }
    max_r
}

fn compute_bandwidth_scale(hyps: &[SubsetHypothesis], n_eff: f64, cfg_scale: f64) -> f64 {
    let h0 = (cfg_scale * n_eff.max(1.0).powf(-1.0 / 7.0)).clamp(0.75, 2.0);
    if hyps.len() < 6 {
        return h0;
    }
    let invs: Vec<Option<FixedMatrix<f64, 3, 3>>> =
        hyps.iter().map(|h| inv_sym3(&h.covariance)).collect();
    let mut nn2 = Vec::with_capacity(hyps.len());
    for i in 0..hyps.len() {
        let Some(inv_i) = invs[i] else {
            continue;
        };
        let (mut best1, mut best2) = (f64::INFINITY, f64::INFINITY);
        for (j, hj) in hyps.iter().enumerate() {
            if i == j {
                continue;
            }
            let d = quad_form_3(&inv_i, hj.point - hyps[i].point)
                .max(0.0)
                .sqrt();
            if d < best1 {
                best2 = best1;
                best1 = d;
            } else if d < best2 {
                best2 = d;
            }
        }
        if best2.is_finite() {
            nn2.push(best2);
        }
    }
    if nn2.len() < 4 {
        return h0;
    }
    nn2.sort_by(f64::total_cmp);
    let idx = ((nn2.len() - 1) as f64 * 0.15).round() as usize;
    let d15 = nn2[idx.min(nn2.len() - 1)];
    if d15 > 2.5 {
        h0 * (d15 / 2.0).min(20.0)
    } else {
        h0
    }
}

fn build_kernels(hyps: &[SubsetHypothesis], bw_scale: f64) -> Vec<KernelEntry> {
    let two_pi_3_ln = 3.0 * (2.0 * core::f64::consts::PI).ln();
    let bw2 = bw_scale * bw_scale;
    let mut kernels = Vec::with_capacity(hyps.len());
    for h in hyps {
        let scaled = h.covariance * bw2;
        let Some(h_inv) = inv_sym3(&scaled) else {
            continue;
        };
        let d = det3(&scaled);
        if !d.is_finite() || d <= 0.0 || h.weight <= 0.0 {
            continue;
        }
        let log_norm = h.weight.ln() - 0.5 * (two_pi_3_ln + d.ln());
        kernels.push(KernelEntry {
            mu: h.point,
            h_inv,
            log_norm,
        });
    }
    kernels
}

fn eval_log_density_kernels(kernels: &[KernelEntry], x: Vector3<f64>) -> f64 {
    let mut max_t = f64::NEG_INFINITY;
    for k in kernels {
        let t = k.log_norm - 0.5 * quad_form_3(&k.h_inv, x - k.mu);
        if t > max_t {
            max_t = t;
        }
    }
    if !max_t.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = kernels
        .iter()
        .map(|k| (k.log_norm - 0.5 * quad_form_3(&k.h_inv, x - k.mu) - max_t).exp())
        .sum();
    max_t + sum.ln()
}

fn mean_shift_ascent(kernels: &[KernelEntry], start: Vector3<f64>) -> Vector3<f64> {
    let mut x = start;
    let mut log_terms = vec![0.0_f64; kernels.len()];
    for _ in 0..25 {
        let mut max_t = f64::NEG_INFINITY;
        for (i, k) in kernels.iter().enumerate() {
            let t = k.log_norm - 0.5 * quad_form_3(&k.h_inv, x - k.mu);
            log_terms[i] = t;
            if t > max_t {
                max_t = t;
            }
        }
        if !max_t.is_finite() {
            break;
        }
        let mut num = Vector3::new(0.0, 0.0, 0.0);
        let mut den = FixedMatrix::<f64, 3, 3>::zeros();
        for (k, &lt) in kernels.iter().zip(&log_terms) {
            let w = (lt - max_t).exp();
            if w <= 1e-18 {
                continue;
            }
            let wh = k.h_inv * w;
            den += wh;
            num += mat3_mul_vec(&wh, k.mu);
        }
        let Some(next) = den.solve_cholesky(&FixedVector::new([num.x, num.y, num.z])) else {
            break;
        };
        let next_v = Vector3::new(next[0], next[1], next[2]);
        if !vec_is_finite(next_v) {
            break;
        }
        let delta = (next_v - x).norm();
        x = next_v;
        if delta < 1e-6 * (1.0 + x.norm()) {
            break;
        }
    }
    x
}

fn local_precision_at(kernels: &[KernelEntry], x: Vector3<f64>) -> Option<FixedMatrix<f64, 3, 3>> {
    let mut max_t = f64::NEG_INFINITY;
    for k in kernels {
        let t = k.log_norm - 0.5 * quad_form_3(&k.h_inv, x - k.mu);
        if t > max_t {
            max_t = t;
        }
    }
    let mut sum_w = 0.0_f64;
    let mut avg_inv = FixedMatrix::<f64, 3, 3>::zeros();
    for k in kernels {
        let w = (k.log_norm - 0.5 * quad_form_3(&k.h_inv, x - k.mu) - max_t).exp();
        sum_w += w;
        avg_inv += k.h_inv * w;
    }
    (sum_w > 0.0).then(|| symmetrize3(avg_inv * (1.0 / sum_w)))
}

fn discover_modes(
    hyps: &[SubsetHypothesis],
    kernels: &[KernelEntry],
    cfg: CombinatorialConfig,
) -> (Vec<PosteriorMode>, f64) {
    let mut order: Vec<(usize, f64)> = hyps
        .iter()
        .enumerate()
        .map(|(i, h)| (i, eval_log_density_kernels(kernels, h.point)))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut seeds = Vec::<Vector3<f64>>::with_capacity(24);
    for (idx, _) in order {
        if seeds.len() >= 24 {
            break;
        }
        let p = hyps[idx].point;
        let dup = seeds.iter().any(|&s| {
            let Some(inv) = inv_sym3(&hyps[idx].covariance) else {
                return false;
            };
            quad_form_3(&inv, p - s).max(0.0).sqrt() < 0.75
        });
        if !dup {
            seeds.push(p);
        }
    }

    let mut raw_modes: Vec<(Vector3<f64>, f64)> = Vec::new();
    for s in seeds {
        let peak = mean_shift_ascent(kernels, s);
        let ld = eval_log_density_kernels(kernels, peak);
        if !vec_is_finite(peak) || !ld.is_finite() {
            continue;
        }
        let prec = local_precision_at(kernels, peak);
        let merged = raw_modes.iter_mut().find(|(pos, _)| {
            if let Some(ref inv) = prec {
                quad_form_3(inv, peak - *pos).max(0.0).sqrt() <= cfg.mode_merge_mahalanobis
            } else {
                (peak - *pos).norm() < 1e-6
            }
        });
        if let Some((pos, best_ld)) = merged {
            if ld > *best_ld {
                *pos = peak;
                *best_ld = ld;
            }
        } else {
            raw_modes.push((peak, ld));
        }
    }
    if raw_modes.is_empty() {
        return (Vec::new(), 0.0);
    }

    // Assign every hypothesis to its nearest mode in mode-local Mahalanobis distance.
    let m_count = raw_modes.len();
    let mut mass = vec![0.0_f64; m_count];
    let mut counts = vec![0usize; m_count];
    let mut spread = vec![FixedMatrix::<f64, 3, 3>::zeros(); m_count];
    let mode_precs: Vec<Option<FixedMatrix<f64, 3, 3>>> = raw_modes
        .iter()
        .map(|&(p, _)| local_precision_at(kernels, p))
        .collect();
    for h in hyps {
        let mut best_m = 0usize;
        let mut best_d = f64::INFINITY;
        for (mi, &(mp, _)) in raw_modes.iter().enumerate() {
            let d = if let Some(ref inv) = mode_precs[mi] {
                quad_form_3(inv, h.point - mp).max(0.0)
            } else {
                (h.point - mp).norm_squared()
            };
            if d < best_d {
                best_d = d;
                best_m = mi;
            }
        }
        let delta = h.point - raw_modes[best_m].0;
        mass[best_m] += h.weight;
        counts[best_m] += 1;
        spread[best_m] += (h.covariance + FixedMatrix::outer_product(delta, delta)) * h.weight;
    }

    let mut modes: Vec<PosteriorMode> = raw_modes
        .into_iter()
        .enumerate()
        .filter(|(i, _)| counts[*i] > 0)
        .map(|(i, (position, ld))| PosteriorMode {
            position,
            peak_density: ld.exp(),
            mass: mass[i],
            component_count: counts[i],
            spread_covariance: symmetrize3(spread[i] * (1.0 / mass[i].max(1e-18))),
        })
        .collect();
    modes.sort_by(|a, b| b.peak_density.total_cmp(&a.peak_density));
    modes.truncate(cfg.max_modes.max(1));

    let ambiguity_ratio = if modes.len() >= 2 && modes[0].peak_density > 0.0 {
        (modes[1].peak_density / modes[0].peak_density).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (modes, ambiguity_ratio)
}

fn inlier_probs<S: SubsetLocalizationSolver>(
    obs: &[S::Observation],
    x: Vector3<f64>,
    ctx: S::Context,
) -> Vec<f64> {
    let out_ll = -0.5 * OUTLIER_Z_GATE * OUTLIER_Z_GATE;
    obs.iter()
        .map(|o| {
            let z = S::residual_zscore(o, x, ctx);
            if !z.is_finite() {
                return 0.0;
            }
            let in_ll = -0.5 * z * z;
            let m = in_ll.max(out_ll);
            let num = (in_ll - m).exp();
            num / (num + (out_ll - m).exp())
        })
        .collect()
}

/// Run combinatorial minimal-subset localization for any monomorphized [`SubsetLocalizationSolver`].
#[must_use]
pub fn solve_combinatorial_posterior<S: SubsetLocalizationSolver>(
    obs: &[S::Observation],
    cfg: CombinatorialConfig,
) -> Option<CombinatorialPosterior3D> {
    if obs.len() < S::MIN_SUBSET || S::MIN_SUBSET == 0 || S::MIN_SUBSET > 4 {
        return None;
    }
    let subsets = enumerate_subsets(obs.len(), S::MIN_SUBSET, cfg.max_subsets.max(1), cfg.seed);
    let mut hyps = Vec::<SubsetHypothesis>::with_capacity(subsets.len());
    for idxs in &subsets {
        let mut roots = [None; 2];
        let n_roots = S::solve_subset(
            obs,
            &idxs[..S::MIN_SUBSET],
            cfg.min_gdop_det,
            cfg.max_gdop,
            &mut roots,
        );
        for cand in roots.into_iter().take(n_roots).flatten() {
            if !vec_is_finite(cand.point) || !cand.gdop.is_finite() || cand.gdop <= 0.0 {
                continue;
            }
            hyps.push(SubsetHypothesis {
                point: cand.point,
                covariance: cand.covariance,
                weight: 1.0 / (cand.gdop * cand.gdop),
                gdop: cand.gdop,
                subset_indices: *idxs,
                subset_len: S::MIN_SUBSET as u8,
            });
        }
    }
    if hyps.is_empty() {
        return None;
    }

    let min_eig = (1e-6 * scene_scale_from_points(&hyps)).powi(2);
    for h in &mut hyps {
        if let Some(reg) = regularize_cov3(&h.covariance, min_eig) {
            h.covariance = reg;
        }
    }
    let w_sum: f64 = hyps.iter().map(|h| h.weight).sum();
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return None;
    }
    let mut w_sq_sum = 0.0_f64;
    for h in &mut hyps {
        h.weight /= w_sum;
        w_sq_sum += h.weight * h.weight;
    }
    let n_eff = 1.0 / w_sq_sum.max(1e-18);
    let bw = compute_bandwidth_scale(&hyps, n_eff, cfg.bandwidth_scale);
    let kernels = build_kernels(&hyps, bw);
    if kernels.is_empty() {
        return None;
    }

    let (modes, ambiguity_ratio) = discover_modes(&hyps, &kernels, cfg);
    let raw_map_mode = modes.first()?.position;
    let raw_ctx = S::estimate_context(obs, raw_map_mode);
    let obs_probs = inlier_probs::<S>(obs, raw_map_mode, raw_ctx);

    let mut map_estimate = raw_map_mode;
    let mut cur_ctx = raw_ctx;
    if cfg.polish_map {
        for _ in 0..8 {
            let p_w = inlier_probs::<S>(obs, map_estimate, cur_ctx);
            let Some((next, next_ctx)) = S::polish_step(obs, map_estimate, cur_ctx, &p_w, 1e-6)
            else {
                break;
            };
            let delta = (next - map_estimate).norm();
            map_estimate = next;
            cur_ctx = next_ctx;
            if delta < 1e-8 * (1.0 + map_estimate.norm()) {
                break;
            }
        }
    }

    let final_weights = inlier_probs::<S>(obs, map_estimate, cur_ctx);
    let fisher_covariance = S::fisher_covariance(obs, map_estimate, &final_weights)
        .and_then(|c| regularize_cov3(&c, min_eig))
        .unwrap_or(modes[0].spread_covariance);

    Some(CombinatorialPosterior3D {
        map_estimate,
        raw_map_mode,
        fisher_covariance,
        modes,
        ambiguity_ratio,
        observation_inlier_probs: obs_probs,
        hypotheses: hyps,
        effective_sample_size: n_eff,
        total_subsets_evaluated: subsets.len(),
        kernels,
    })
}

/// Combinatorial 3-sphere trilateration posterior over range anchors.
#[must_use]
pub fn trilaterate_posterior(
    anchors: &[RangeAnchor],
    cfg: CombinatorialConfig,
) -> Option<CombinatorialPosterior3D> {
    solve_combinatorial_posterior::<Trilateration3Sphere>(anchors, cfg)
}

/// Combinatorial 4-anchor pseudorange (TDOA) posterior immune to reference-anchor outliers.
#[must_use]
pub fn multilaterate_tdoa_posterior(
    anchors: &[TdoaAnchor],
    cfg: CombinatorialConfig,
) -> Option<CombinatorialPosterior3D> {
    solve_combinatorial_posterior::<MultilaterationTdoa4>(anchors, cfg)
}

/// Combinatorial pairwise bearing-ray triangulation posterior for passive photogrammetry.
#[must_use]
pub fn triangulate_rays_posterior(
    observations: &[BearingObservation],
    cfg: CombinatorialConfig,
) -> Option<CombinatorialPosterior3D> {
    solve_combinatorial_posterior::<BearingRayPairs>(observations, cfg)
}

/// Combinatorial anisotropic bearing + range Gaussian pair fusion posterior.
#[must_use]
pub fn fuse_bearing_range_posterior(
    observations: &[BearingRangeObservation],
    cfg: CombinatorialConfig,
) -> Option<CombinatorialPosterior3D> {
    solve_combinatorial_posterior::<BearingRangeFusion>(observations, cfg)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::triangulation::triangulate_multiview;
    use leto::Vector2;
    use theia_core::{CameraPose, so3_exp};

    fn synth_anchors() -> [Vector3<f64>; 8] {
        [
            Vector3::new(-400.0, -350.0, 0.0),
            Vector3::new(420.0, -300.0, 120.0),
            Vector3::new(400.0, 380.0, -80.0),
            Vector3::new(-380.0, 410.0, 220.0),
            Vector3::new(0.0, -450.0, 520.0),
            Vector3::new(450.0, 40.0, 460.0),
            Vector3::new(-440.0, 30.0, 480.0),
            Vector3::new(30.0, 430.0, 610.0),
        ]
    }

    #[test]
    fn trilateration_clean_accuracy_and_covariance_sanity() {
        let gt = Vector3::new(65.0, -40.0, 210.0);
        let sigma = 2.0;
        let obs: Vec<RangeAnchor> = synth_anchors()
            .iter()
            .map(|&p| RangeAnchor {
                position: p,
                range: (gt - p).norm(),
                sigma,
            })
            .collect();
        let post = trilaterate_posterior(&obs, CombinatorialConfig::default()).unwrap();
        assert!((post.map_estimate - gt).norm() < 1e-6);
        assert!(
            post.ambiguity_ratio < 0.08,
            "ambiguity_ratio={}",
            post.ambiguity_ratio
        );
        assert!(post.observation_inlier_probs.iter().all(|&p| p > 0.99));
        let trace = trace3(&post.fisher_covariance);
        assert!(trace > 0.1 && trace < 20.0, "trace={trace}");
    }

    #[test]
    fn trilateration_resists_37pct_nlos_outliers() {
        let gt = Vector3::new(50.0, -30.0, 190.0);
        let anchors = synth_anchors();
        let mut rng = DeterministicRng::new(0x1234_5678);
        let mut obs = Vec::new();
        for (i, &p) in anchors.iter().enumerate() {
            let noise = (rng.next_f64() - 0.5) * 1.5;
            let bias = if i >= 5 { 200.0 } else { 0.0 };
            obs.push(RangeAnchor {
                position: p,
                range: (gt - p).norm() + noise + bias,
                sigma: 2.0,
            });
        }
        let post = trilaterate_posterior(&obs, CombinatorialConfig::default()).unwrap();
        let map_err = (post.map_estimate - gt).norm();
        assert!(map_err < 10.0, "map_err={map_err}");
        // Plain unweighted least squares from origin should be severely pulled by 3/8 +200 mm outliers.
        let mut ls = Vector3::new(0.0, 0.0, 200.0);
        let ones = vec![1.0; obs.len()];
        for _ in 0..12 {
            ls = Trilateration3Sphere::polish_step(&obs, ls, (), &ones, 1e-6)
                .unwrap()
                .0;
        }
        let ls_err = (ls - gt).norm();
        assert!(ls_err > 10.0 * map_err, "map_err={map_err} ls_err={ls_err}");
        for (i, &p) in post.observation_inlier_probs.iter().enumerate() {
            if i < 5 {
                assert!(p > 0.85, "clean anchor {i} prob={p}");
            } else {
                assert!(p < 0.15, "outlier anchor {i} prob={p}");
            }
        }
    }

    #[test]
    fn coplanar_mirror_ambiguity_detected_and_broken_by_off_plane_anchor() {
        let gt = Vector3::new(1.0, 2.0, 3.0);
        let mirror = Vector3::new(1.0, 2.0, -3.0);
        let mut obs: Vec<RangeAnchor> = (0..6)
            .map(|k| {
                let th = f64::from(k) * core::f64::consts::TAU / 6.0;
                let p = Vector3::new(6.0 * th.cos(), 6.0 * th.sin(), 0.0);
                RangeAnchor {
                    position: p,
                    range: (gt - p).norm(),
                    sigma: 0.05,
                }
            })
            .collect();
        let amb = trilaterate_posterior(&obs, CombinatorialConfig::default()).unwrap();
        assert!(amb.modes.len() >= 2, "modes={}", amb.modes.len());
        assert!(amb.ambiguity_ratio > 0.85, "ratio={}", amb.ambiguity_ratio);
        assert!(amb.is_ambiguous(0.85));
        let d_gt = amb
            .modes
            .iter()
            .map(|m| (m.position - gt).norm())
            .fold(f64::INFINITY, f64::min);
        let d_mr = amb
            .modes
            .iter()
            .map(|m| (m.position - mirror).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(d_gt < 0.05 && d_mr < 0.05, "d_gt={d_gt} d_mr={d_mr}");

        let off_plane = Vector3::new(0.0, 0.0, 5.0);
        obs.push(RangeAnchor {
            position: off_plane,
            range: (gt - off_plane).norm(),
            sigma: 0.05,
        });
        let resolved = trilaterate_posterior(&obs, CombinatorialConfig::default()).unwrap();
        assert!(
            (resolved.modes[0].position - gt).norm() < 0.05,
            "primary={:?}",
            resolved.modes[0].position
        );
        // Exact combinatorics: 20 coplanar mirror roots vs 35 true roots -> ~20/35 ≈ 0.57.
        assert!(
            resolved.ambiguity_ratio < 0.65,
            "1 off-plane ratio={}",
            resolved.ambiguity_ratio
        );
        let off_plane_2 = Vector3::new(1.5, -1.0, 6.0);
        obs.push(RangeAnchor {
            position: off_plane_2,
            range: (gt - off_plane_2).norm(),
            sigma: 0.05,
        });
        let resolved2 = trilaterate_posterior(&obs, CombinatorialConfig::default()).unwrap();
        assert!(
            (resolved2.modes[0].position - gt).norm() < 0.05,
            "primary2={:?}",
            resolved2.modes[0].position
        );
        assert!(
            resolved2.ambiguity_ratio < amb.ambiguity_ratio * 0.45,
            "2 off-plane ratio={}",
            resolved2.ambiguity_ratio
        );
    }

    #[test]
    fn tdoa_recovers_target_with_corrupted_reference_anchor_zero() {
        let gt = Vector3::new(1.5, -2.0, 4.0);
        let clock_bias = 123.45;
        let positions = [
            Vector3::new(-5.0, -4.0, 0.0), // anchor 0 (will be corrupted!)
            Vector3::new(5.5, -3.5, 1.0),
            Vector3::new(4.8, 5.0, -0.5),
            Vector3::new(-4.5, 5.2, 2.0),
            Vector3::new(0.2, -5.8, 6.0),
            Vector3::new(6.0, 0.5, 5.2),
            Vector3::new(-6.0, 0.3, 5.5),
            Vector3::new(0.5, 6.0, 7.2),
            Vector3::new(2.0, -1.0, 8.5),
        ];
        let obs: Vec<TdoaAnchor> = positions
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let err = if i == 0 || i == 7 { 3.5 } else { 0.0 };
                TdoaAnchor {
                    position: p,
                    pseudorange: (gt - p).norm() + clock_bias + err,
                    sigma: 0.05,
                }
            })
            .collect();
        let post = multilaterate_tdoa_posterior(&obs, CombinatorialConfig::default()).unwrap();
        let err = (post.map_estimate - gt).norm();
        assert!(err < 0.05, "tdoa err={err}");
        assert!(post.observation_inlier_probs[0] < 0.1);
        assert!(post.observation_inlier_probs[7] < 0.1);
        for (i, &p) in post.observation_inlier_probs.iter().enumerate() {
            if i != 0 && i != 7 {
                assert!(p > 0.9, "clean tdoa anchor {i} prob={p}");
            }
        }
    }

    #[test]
    fn bearing_ray_pairs_beats_dlt_with_30pct_mismatched_rays() {
        let gt = Vector3::new(0.3, -0.2, 3.2);
        let mut poses = Vec::new();
        let mut norm_pts = Vec::new();
        let mut obs = Vec::new();
        for i in 0..10 {
            let th = -0.9 + 1.8 * (f64::from(i) / 9.0);
            let center = Vector3::new(
                2.2 * th.sin(),
                0.25 * (f64::from(i) - 4.5),
                2.2 * (1.0 - th.cos()),
            );
            let r = so3_exp(Vector3::new(0.05 * f64::from(i % 3), -th * 0.5, 0.0));
            let t = -(r * center);
            let pose = CameraPose::new(r, t);
            let q = pose.transform_point(gt);
            let mut uv = Vector2::new(q.x / q.z, q.y / q.z);
            if i >= 7 {
                uv = Vector2::new(uv.x + 0.12, uv.y - 0.09);
            }
            let dir_w = pose.ray_to_world(Vector3::new(uv.x, uv.y, 1.0));
            obs.push(BearingObservation {
                ray: UnitRay::try_new(pose.center(), dir_w).unwrap(),
                angular_sigma_rad: 0.002,
            });
            poses.push(pose);
            norm_pts.push(uv);
        }
        let dlt = triangulate_multiview(&poses, &norm_pts).unwrap();
        let post = triangulate_rays_posterior(&obs, CombinatorialConfig::default()).unwrap();
        let err_post = (post.map_estimate - gt).norm();
        let err_dlt = (dlt - gt).norm();
        assert!(err_post < 0.02, "post err={err_post}");
        assert!(err_post * 5.0 < err_dlt, "post={err_post} dlt={err_dlt}");
    }

    #[test]
    fn bearing_range_fusion_detects_bimodal_foreground_and_background() {
        let fg = Vector3::new(0.0, 0.0, 2.0);
        let bg = Vector3::new(0.0, 0.0, 4.5);
        let mut obs = Vec::new();
        for i in 0..8 {
            let th = (f64::from(i) / 4.0) * 0.45 - 0.22;
            let origin = Vector3::new(1.5 * th.sin(), 0.2 * (f64::from(i % 2) - 0.5), 0.0);
            let target = if i < 4 { fg } else { bg };
            let ray = UnitRay::try_new(origin, target - origin).unwrap();
            obs.push(BearingRangeObservation {
                ray,
                range: (target - origin).norm(),
                angular_sigma_rad: 0.01,
                range_sigma: 0.05,
            });
        }
        let post = fuse_bearing_range_posterior(&obs, CombinatorialConfig::default()).unwrap();
        assert!(post.modes.len() >= 2, "modes={}", post.modes.len());
        let d_fg = post
            .modes
            .iter()
            .map(|m| (m.position - fg).norm())
            .fold(f64::INFINITY, f64::min);
        let d_bg = post
            .modes
            .iter()
            .map(|m| (m.position - bg).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(d_fg < 0.05 && d_bg < 0.05, "d_fg={d_fg} d_bg={d_bg}");
    }

    #[test]
    fn inv3_and_bearing_ray_pairs_handle_meter_scale_submm_covariance() {
        // Covariance determinant ~(2.5e-7)^3 ≈ 1.56e-20 must not be dropped by any absolute floor.
        let mut tiny = FixedMatrix::<f64, 3, 3>::zeros();
        tiny[(0, 0)] = 2.5e-7;
        tiny[(1, 1)] = 3.1e-7;
        tiny[(2, 2)] = 1.9e-7;
        let inv = inv_sym3(&tiny).unwrap();
        assert!((inv[(0, 0)] - 4.0e6).abs() < 1e-3);

        let gt = Vector3::new(0.02, -0.01, 0.60);
        let obs: Vec<BearingObservation> = (0..6)
            .map(|i| {
                let th = -0.5 + 0.2 * f64::from(i);
                let origin = Vector3::new(
                    0.4 * th.sin(),
                    0.03 * f64::from(i % 2),
                    0.4 * (1.0 - th.cos()),
                );
                BearingObservation {
                    ray: UnitRay::try_new(origin, gt - origin).unwrap(),
                    angular_sigma_rad: 1.5 / 1520.0,
                }
            })
            .collect();
        let post = triangulate_rays_posterior(&obs, CombinatorialConfig::default()).unwrap();
        assert!((post.map_estimate - gt).norm() < 1e-6);
    }
}
