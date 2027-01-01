//! Monomorphized point-to-point, robust point-to-plane, and Generalized ICP (`GICP`) rigid
//! alignment over [`SurfaceIndex`].

use crate::surface::{SurfaceIndex, SurfacePoint};
use core::marker::PhantomData;
use leto::{FixedMatrix, FixedVector, Vector3};
use theia_calib::kabsch_rigid;
use theia_core::{CameraPose, L2Loss, RobustLoss, so3_exp};

/// Compile-time ICP alignment step policy.
pub trait IcpStep {
    /// Compute the next pose and post-update RMS error given matched correspondences.
    ///
    /// Returns `Some((next_pose, rms, converged))` or `None` if under-constrained/degenerate.
    fn step(
        &self,
        pose: &CameraPose,
        matches: &[(Vector3<f64>, SurfacePoint)],
        lambda: &mut f64,
    ) -> Option<(CameraPose, f64, bool)>;
}

/// Zero-sized tag for closed-form Kabsch point-to-point ICP steps.
#[derive(Clone, Copy, Debug, Default)]
pub struct PointToPoint;

impl IcpStep for PointToPoint {
    fn step(
        &self,
        pose: &CameraPose,
        matches: &[(Vector3<f64>, SurfacePoint)],
        _lambda: &mut f64,
    ) -> Option<(CameraPose, f64, bool)> {
        if matches.len() < 3 {
            return None;
        }
        let src_m: Vec<Vector3<f64>> = matches.iter().map(|(p, _)| *p).collect();
        let dst_m: Vec<Vector3<f64>> = matches.iter().map(|(_, h)| Vector3::from(h.xyz)).collect();
        let next = kabsch_rigid(&src_m, &dst_m)?;
        let post_sq: f64 = src_m
            .iter()
            .zip(&dst_m)
            .map(|(&p, &d)| (next.transform_point(p) - d).norm_squared())
            .sum();
        let rms = (post_sq / src_m.len() as f64).sqrt();
        let converged = pose.rotation_angle_rad(&next) < 1e-6 && (pose.t - next.t).norm() < 1e-5;
        Some((next, rms, converged))
    }
}

/// Levenberg–Marquardt damped IRLS point-to-plane ICP step parameterized by [`RobustLoss`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PointToPlane<L: RobustLoss<f64> = L2Loss> {
    /// Robust loss weighting function.
    pub loss: L,
    _marker: PhantomData<L>,
}

impl<L: RobustLoss<f64>> PointToPlane<L> {
    /// Construct a point-to-plane ICP step using the supplied robust `loss`.
    #[must_use]
    pub const fn new(loss: L) -> Self {
        Self {
            loss,
            _marker: PhantomData,
        }
    }
}

impl<L: RobustLoss<f64>> IcpStep for PointToPlane<L> {
    fn step(
        &self,
        pose: &CameraPose,
        matches: &[(Vector3<f64>, SurfacePoint)],
        lambda: &mut f64,
    ) -> Option<(CameraPose, f64, bool)> {
        if matches.len() < 6 {
            return None;
        }
        let eval_cost = |cand: &CameraPose| -> (f64, f64, usize) {
            let mut robust = 0.0_f64;
            let mut l2_sq = 0.0_f64;
            let mut count = 0usize;
            for &(p, hit) in matches {
                let n = Vector3::from(hit.normal);
                let nn = n.norm();
                if !nn.is_finite() || nn <= 1e-12 {
                    continue;
                }
                let n_unit = n * (1.0 / nn);
                let r = n_unit.dot(Vector3::from(hit.xyz) - cand.transform_point(p));
                if !r.is_finite() {
                    continue;
                }
                let r2 = r * r;
                robust += self.loss.cost(r2);
                l2_sq += r2;
                count += 1;
            }
            (robust, l2_sq, count)
        };
        let (cur_robust, cur_sq, cur_count) = eval_cost(pose);
        let cur_rms = if cur_count > 0 {
            (cur_sq / cur_count as f64).sqrt()
        } else {
            return None;
        };
        let mut h = FixedMatrix::<f64, 6, 6>::zeros();
        let mut g = FixedVector::<f64, 6>::zeros();
        let mut valid_count = 0usize;
        for &(p, hit) in matches {
            let n = Vector3::from(hit.normal);
            let nn = n.norm();
            if !nn.is_finite() || nn <= 1e-12 {
                continue;
            }
            let n_unit = n * (1.0 / nn);
            let q = pose.transform_point(p);
            let d = Vector3::from(hit.xyz);
            let r = n_unit.dot(d - q);
            if !r.is_finite() {
                continue;
            }
            let w = self.loss.weight(r * r);
            if !w.is_finite() || w <= 0.0 {
                continue;
            }
            // Matches update R' = exp(w) * R, t' = t + dt -> d(R' p + t')/dw = [R p]_x^T => (R p) x n.
            let c = (pose.r * p).cross(n_unit);
            let a = FixedVector::new([c.x, c.y, c.z, n_unit.x, n_unit.y, n_unit.z]);
            h += FixedMatrix::outer(a, a) * w;
            g += a * (w * r);
            valid_count += 1;
        }
        if valid_count < 6 {
            return None;
        }
        for i in 0..6 {
            let d = h[(i, i)].abs().max(1.0);
            h[(i, i)] += *lambda * d;
        }
        let dx = h.solve_cholesky(&g)?;
        if !dx.iter().all(|v| v.is_finite()) {
            *lambda = (*lambda * 5.0).min(1e9);
            return Some((*pose, cur_rms, false));
        }
        let cand = CameraPose::new(
            so3_exp(Vector3::new(dx[0], dx[1], dx[2])) * pose.r,
            pose.t + Vector3::new(dx[3], dx[4], dx[5]),
        );
        let (new_robust, new_sq, new_count) = eval_cost(&cand);
        if new_robust.is_finite() && new_robust <= cur_robust && new_count > 0 {
            *lambda = (*lambda * 0.3).max(1e-8);
            let rms = (new_sq / new_count as f64).sqrt();
            Some((cand, rms, dx.norm() < 1e-6))
        } else {
            *lambda = (*lambda * 5.0).min(1e9);
            Some((*pose, cur_rms, false))
        }
    }
}

/// Run monomorphized ICP alignment over step strategy `S: IcpStep`.
///
/// Returns `Some((pose, post_update_rms, matched_inliers))`, or `None` if `max_iter == 0`,
/// `target` is empty, or correspondences are insufficient.
#[must_use]
pub fn icp_align<S: IcpStep>(
    step: &S,
    source: &[Vector3<f64>],
    target: &[SurfacePoint],
    init: CameraPose,
    max_corr_dist: f64,
    max_iter: usize,
) -> Option<(CameraPose, f64, usize)> {
    if max_iter == 0 || source.is_empty() || !(max_corr_dist > 0.0 && max_corr_dist.is_finite()) {
        return None;
    }
    let index = SurfaceIndex::new(target)?;
    let mut pose = init;
    let mut rms = f64::INFINITY;
    let mut inliers = 0usize;
    let mut lambda = 1e-4_f64;
    let mut any_step = false;
    for _ in 0..max_iter {
        let mut matches = Vec::new();
        for &p in source {
            let q = pose.transform_point(p);
            if let Some((hit, _)) = index.nearest([q.x, q.y, q.z], max_corr_dist) {
                matches.push((p, hit));
            }
        }
        let Some((next, step_rms, converged)) = step.step(&pose, &matches, &mut lambda) else {
            break;
        };
        any_step = true;
        pose = next;
        rms = step_rms;
        inliers = matches.len();
        if converged {
            break;
        }
    }
    if any_step && rms.is_finite() {
        Some((pose, rms, inliers))
    } else {
        None
    }
}

/// Run point-to-point ICP aligning `source` onto oriented `target`.
///
/// Returns `(pose, post_update_rms, matched_inliers)`.
#[must_use]
pub fn icp_point_to_point_with_inliers(
    source: &[Vector3<f64>],
    target: &[SurfacePoint],
    init: CameraPose,
    max_corr_dist: f64,
    max_iter: usize,
) -> Option<(CameraPose, f64, usize)> {
    icp_align(&PointToPoint, source, target, init, max_corr_dist, max_iter)
}

/// Run point-to-point ICP aligning `source` onto oriented `target`.
#[must_use]
pub fn icp_point_to_point(
    source: &[Vector3<f64>],
    target: &[SurfacePoint],
    init: CameraPose,
    max_corr_dist: f64,
    max_iter: usize,
) -> Option<(CameraPose, f64)> {
    let (pose, rms, _) =
        icp_point_to_point_with_inliers(source, target, init, max_corr_dist, max_iter)?;
    Some((pose, rms))
}

/// Run LM-damped point-to-plane ICP aligning `source` onto oriented `target`.
#[must_use]
pub fn icp_point_to_plane(
    source: &[Vector3<f64>],
    target: &[SurfacePoint],
    init: CameraPose,
    max_corr_dist: f64,
    max_iter: usize,
) -> Option<(CameraPose, f64)> {
    let (pose, rms, _) = icp_align(
        &PointToPlane::new(L2Loss),
        source,
        target,
        init,
        max_corr_dist,
        max_iter,
    )?;
    Some((pose, rms))
}

/// Plane-to-plane covariance `C(n) = I - (1 - eps) n n^T` for a unit surface normal `n`.
#[inline]
fn gicp_plane_cov(n_unit: Vector3<f64>, eps: f64) -> FixedMatrix<f64, 3, 3> {
    let k = 1.0 - eps;
    FixedMatrix::from_rows([
        [
            1.0 - k * n_unit.x * n_unit.x,
            -k * n_unit.x * n_unit.y,
            -k * n_unit.x * n_unit.z,
        ],
        [
            -k * n_unit.y * n_unit.x,
            1.0 - k * n_unit.y * n_unit.y,
            -k * n_unit.y * n_unit.z,
        ],
        [
            -k * n_unit.z * n_unit.x,
            -k * n_unit.z * n_unit.y,
            1.0 - k * n_unit.z * n_unit.z,
        ],
    ])
}

/// Generalized ICP (`GICP`, Segal, Haehnel & Thrun, RSS 2009) configuration parameterized by
/// [`RobustLoss`].
///
/// Aligns oriented `source` and `target` clouds by minimizing the metric-normalized robust
/// Mahalanobis distance `Σ ρ(d_iᵀ (2ε (C_i^B + R C_i^A Rᵀ)^{-1}) d_i)` over both tangent-plane
/// covariances (normal weight `1.0`, tangent weight `ε`, so `RobustLoss` thresholds stay in
/// exact Euclidean distance units matching [`PointToPlane`]).
#[derive(Clone, Copy, Debug)]
pub struct GeneralizedIcp<L: RobustLoss<f64> = L2Loss> {
    /// Robust loss applied to metric-normalized squared plane-to-plane residuals.
    pub loss: L,
    /// Normal-direction variance ratio `ε ∈ (0, 1]` (`1e-3` gives plane-to-plane; `1.0` gives point-to-point).
    pub plane_epsilon: f64,
}

impl Default for GeneralizedIcp<L2Loss> {
    fn default() -> Self {
        Self {
            loss: L2Loss,
            plane_epsilon: 1e-3,
        }
    }
}

impl<L: RobustLoss<f64>> GeneralizedIcp<L> {
    /// Construct a `GICP` solver with the given robust `loss` and plane-normal variance `plane_epsilon`.
    #[must_use]
    pub const fn new(loss: L, plane_epsilon: f64) -> Self {
        Self {
            loss,
            plane_epsilon,
        }
    }
}

type GicpMatch = (Vector3<f64>, Vector3<f64>, FixedMatrix<f64, 3, 3>);

/// Run Generalized ICP (`GICP`) aligning oriented `source` samples onto oriented `target` samples.
///
/// Returns `Some((pose, post_update_rms_euclidean, matched_inliers))`, or `None` if under-constrained
/// or inputs are invalid.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn icp_generalized<L: RobustLoss<f64>>(
    cfg: &GeneralizedIcp<L>,
    source: &[SurfacePoint],
    target: &[SurfacePoint],
    init: CameraPose,
    max_corr_dist: f64,
    max_iter: usize,
) -> Option<(CameraPose, f64, usize)> {
    if max_iter == 0
        || source.len() < 6
        || !(max_corr_dist > 0.0 && max_corr_dist.is_finite())
        || !(cfg.plane_epsilon > 0.0 && cfg.plane_epsilon <= 1.0 && cfg.plane_epsilon.is_finite())
    {
        return None;
    }
    let index = SurfaceIndex::new(target)?;
    // Validate and normalize source normals once up front.
    let mut src_clean = Vec::with_capacity(source.len());
    for &s in source {
        if !s.xyz.iter().all(|v| v.is_finite()) {
            continue;
        }
        let n = Vector3::from(s.normal);
        let nn = n.norm();
        if nn.is_finite() && nn > 1e-12 {
            src_clean.push((Vector3::from(s.xyz), n * (1.0 / nn)));
        }
    }
    if src_clean.len() < 6 {
        return None;
    }

    let eps = cfg.plane_epsilon;
    let info_scale = 2.0 * eps;
    let mut pose = init;
    let mut lambda = 1e-4_f64;
    let mut rms = f64::INFINITY;
    let mut inliers = 0usize;
    let mut any_step = false;

    for _ in 0..max_iter {
        // E-step (Segal et al. 2009 §III.B): match correspondences and freeze metric-normalized
        // information matrices `M_i = 2ε (C_i^B + R C_i^A Rᵀ)^{-1}` for the M-step LM update.
        let mut matches: Vec<GicpMatch> = Vec::with_capacity(src_clean.len());
        for &(p, n_s) in &src_clean {
            let q = pose.transform_point(p);
            if let Some((hit, _)) = index.nearest([q.x, q.y, q.z], max_corr_dist) {
                let n_t = Vector3::from(hit.normal);
                let rn_s = pose.r * n_s;
                let cov = gicp_plane_cov(n_t, eps) + gicp_plane_cov(rn_s, eps);
                if let Some(inv_cov) = cov.try_inverse() {
                    let info = inv_cov * info_scale;
                    if info.iter().all(|v| v.is_finite()) {
                        matches.push((p, Vector3::from(hit.xyz), info));
                    }
                }
            }
        }
        if matches.len() < 6 {
            break;
        }

        let eval_cost = |cand: &CameraPose| -> (f64, f64, usize) {
            let mut robust = 0.0_f64;
            let mut euclid_sq = 0.0_f64;
            let mut count = 0usize;
            for &(p, d_pt, info) in &matches {
                let d = d_pt - cand.transform_point(p);
                let r2 = d.dot(info * d);
                if !r2.is_finite() || r2 < 0.0 {
                    continue;
                }
                robust += cfg.loss.cost(r2);
                euclid_sq += d.norm_squared();
                count += 1;
            }
            (robust, euclid_sq, count)
        };

        let (cur_robust, cur_sq, cur_cnt) = eval_cost(&pose);
        if cur_cnt < 6 || !cur_robust.is_finite() {
            break;
        }
        let cur_rms = (cur_sq / cur_cnt as f64).sqrt();

        let mut h = FixedMatrix::<f64, 6, 6>::zeros();
        let mut g = FixedVector::<f64, 6>::zeros();
        let mut valid = 0usize;
        for &(p, d_pt, info) in &matches {
            let rp = pose.r * p;
            let d = d_pt - (rp + pose.t);
            let r2 = d.dot(info * d);
            if !r2.is_finite() || r2 < 0.0 {
                continue;
            }
            let w = cfg.loss.weight(r2);
            if !w.is_finite() || w <= 0.0 {
                continue;
            }
            // d(exp(dw) R p + t + dt)/d(dw, dt) = [ -[R p]_x | I_3 ]
            let neg_skew = -FixedMatrix::cross_matrix(rp);
            let mut j = FixedMatrix::<f64, 3, 6>::zeros();
            for row in 0..3 {
                for col in 0..3 {
                    j[(row, col)] = neg_skew[(row, col)];
                }
                j[(row, row + 3)] = 1.0;
            }
            let jt = j.transpose();
            let jt_m = jt * info;
            h += (jt_m * j) * w;
            g += (jt_m * FixedVector::new([d.x, d.y, d.z])) * w;
            valid += 1;
        }
        if valid < 6 {
            break;
        }
        for i in 0..6 {
            let diag = h[(i, i)].abs().max(1.0);
            h[(i, i)] += lambda * diag;
        }
        let Some(dx) = h.solve_cholesky(&g) else {
            lambda = (lambda * 5.0).min(1e9);
            continue;
        };
        if !dx.iter().all(|v| v.is_finite()) || dx.norm() > 1e3 {
            lambda = (lambda * 5.0).min(1e9);
            continue;
        }
        let cand = CameraPose::new(
            so3_exp(Vector3::new(dx[0], dx[1], dx[2])) * pose.r,
            pose.t + Vector3::new(dx[3], dx[4], dx[5]),
        );
        let (new_robust, new_sq, new_cnt) = eval_cost(&cand);
        any_step = true;
        inliers = matches.len();
        if new_robust.is_finite() && new_robust <= cur_robust && new_cnt > 0 {
            pose = cand;
            rms = (new_sq / new_cnt as f64).sqrt();
            lambda = (lambda * 0.3).max(1e-8);
            if dx.norm() < 1e-6 {
                break;
            }
        } else {
            rms = cur_rms;
            lambda = (lambda * 5.0).min(1e9);
        }
    }
    (any_step && rms.is_finite()).then_some((pose, rms, inliers))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{HuberLoss, TukeyLoss};

    fn sample_surface(gt: &CameraPose) -> (Vec<Vector3<f64>>, Vec<SurfacePoint>) {
        let mut src = Vec::new();
        for x in -3..=3 {
            for y in -3..=3 {
                let fx = f64::from(x) * 4.0;
                let fy = f64::from(y) * 4.0;
                src.push(Vector3::new(fx, fy, 0.08 * fx * fx - 0.06 * fy * fy));
            }
        }
        let tgt: Vec<SurfacePoint> = src
            .iter()
            .map(|&p| {
                let n_local = Vector3::new(-0.16 * p.x, 0.12 * p.y, 1.0).normalize();
                let q = gt.transform_point(p);
                let n = gt.r * n_local;
                SurfacePoint {
                    xyz: [q.x, q.y, q.z],
                    normal: [n.x, n.y, n.z],
                }
            })
            .collect();
        (src, tgt)
    }

    #[test]
    fn icp_point_to_point_recovers_rigid_transform() {
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.08, -0.06, 0.05)),
            Vector3::new(1.5, -2.0, 0.8),
        );
        let (src, tgt) = sample_surface(&gt);
        assert!(icp_point_to_point(&src, &tgt, CameraPose::identity(), 10.0, 0).is_none());
        let (est, rms) = icp_point_to_point(&src, &tgt, CameraPose::identity(), 10.0, 40).unwrap();
        assert!(rms < 0.05, "rms={rms}");
        assert!(est.rotation_angle_rad(&gt) < 0.01);
        assert!((est.t - gt.t).norm() < 0.05);
    }

    #[test]
    fn icp_point_to_plane_converges_with_nonzero_translation_and_huber() {
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.06, -0.05, 0.04)),
            Vector3::new(5.0, -4.0, 3.0),
        );
        let init = CameraPose::new(
            so3_exp(Vector3::new(0.01, -0.01, 0.0)),
            Vector3::new(4.2, -3.5, 2.7),
        );
        let (src, tgt) = sample_surface(&gt);
        assert!(icp_point_to_plane(&src, &tgt, init, 10.0, 0).is_none());
        let (est, rms) = icp_point_to_plane(&src, &tgt, init, 10.0, 30).unwrap();
        assert!(rms < 0.05, "rms={rms}");
        assert!(est.rotation_angle_rad(&gt) < 0.02);
        assert!((est.t - gt.t).norm() < 0.1);
        let (est_h, rms_h, _) = icp_align(
            &PointToPlane::new(HuberLoss { delta: 1.0 }),
            &src,
            &tgt,
            init,
            10.0,
            30,
        )
        .unwrap();
        assert!(rms_h < 0.05, "rms_h={rms_h}");
        assert!(est_h.rotation_angle_rad(&gt) < 0.02);
    }

    #[test]
    fn icp_point_to_plane_rejects_negative_and_severe_outliers() {
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.05, -0.04, 0.03)),
            Vector3::new(2.0, -1.5, 1.0),
        );
        let init = CameraPose::new(
            so3_exp(Vector3::new(0.01, -0.01, 0.0)),
            Vector3::new(1.7, -1.2, 0.85),
        );
        let (mut src, tgt) = sample_surface(&gt);
        // Add large negative-side outliers (r < 0 along target normals).
        for idx in [0usize, 6, 42] {
            let p_orig = src[idx];
            let n_local = gt.r.transpose() * Vector3::from(tgt[idx].normal);
            src[idx] = p_orig + n_local * 0.8;
        }
        let (est_t, _rms_t, _) = icp_align(
            &PointToPlane::new(TukeyLoss { c: 0.2 }),
            &src,
            &tgt,
            init,
            10.0,
            40,
        )
        .unwrap();
        assert!(
            est_t.rotation_angle_rad(&gt) < 0.02,
            "tukey rot_err={}",
            est_t.rotation_angle_rad(&gt)
        );
        assert!(
            (est_t.t - gt.t).norm() < 0.1,
            "tukey t_err={}",
            (est_t.t - gt.t).norm()
        );

        let (est_h, _rms_h, _) = icp_align(
            &PointToPlane::new(HuberLoss { delta: 0.05 }),
            &src,
            &tgt,
            init,
            10.0,
            40,
        )
        .unwrap();
        assert!(
            est_h.rotation_angle_rad(&gt) < 0.03,
            "huber rot_err={}",
            est_h.rotation_angle_rad(&gt)
        );
        assert!(
            (est_h.t - gt.t).norm() < 0.2,
            "huber t_err={}",
            (est_h.t - gt.t).norm()
        );
    }

    #[test]
    fn gicp_converges_plane_to_plane_and_resists_outliers() {
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.11, -0.09, 0.07)),
            Vector3::new(3.5, -2.5, 1.8),
        );
        let init = CameraPose::new(
            so3_exp(Vector3::new(0.02, -0.02, 0.01)),
            Vector3::new(2.7, -2.0, 1.4),
        );
        let (src_pts, tgt) = sample_surface(&gt);
        let mut src_surf: Vec<SurfacePoint> = src_pts
            .iter()
            .map(|&p| {
                let n = Vector3::new(-0.16 * p.x, 0.12 * p.y, 1.0).normalize();
                SurfacePoint {
                    xyz: [p.x, p.y, p.z],
                    normal: [n.x, n.y, n.z],
                }
            })
            .collect();

        // Invalid epsilon or max_iter rejected.
        assert!(
            icp_generalized(
                &GeneralizedIcp::new(L2Loss, 0.0),
                &src_surf,
                &tgt,
                init,
                10.0,
                20
            )
            .is_none()
        );
        assert!(
            icp_generalized(&GeneralizedIcp::default(), &src_surf, &tgt, init, 10.0, 0).is_none()
        );

        let (est, rms, inl) =
            icp_generalized(&GeneralizedIcp::default(), &src_surf, &tgt, init, 10.0, 35).unwrap();
        assert_eq!(inl, src_surf.len());
        assert!(rms < 1e-4, "gicp rms={rms}");
        assert!(
            est.rotation_angle_rad(&gt) < 1e-4,
            "gicp rot_err={}",
            est.rotation_angle_rad(&gt)
        );
        assert!(
            (est.t - gt.t).norm() < 1e-3,
            "gicp t_err={}",
            (est.t - gt.t).norm()
        );

        // Inject 3 severe normal-direction outliers and verify Huber-GICP still recovers exact pose.
        for idx in [0usize, 10, 44] {
            let p: Vector3<f64> = Vector3::from(src_surf[idx].xyz);
            let n: Vector3<f64> = Vector3::from(src_surf[idx].normal);
            let shifted = p + n * 1.5;
            src_surf[idx].xyz = [shifted.x, shifted.y, shifted.z];
        }
        let (est_h, _rms_h, _) = icp_generalized(
            &GeneralizedIcp::new(HuberLoss { delta: 0.05 }, 1e-3),
            &src_surf,
            &tgt,
            init,
            10.0,
            40,
        )
        .unwrap();
        assert!(
            est_h.rotation_angle_rad(&gt) < 0.015,
            "huber gicp rot_err={}",
            est_h.rotation_angle_rad(&gt)
        );
        assert!(
            (est_h.t - gt.t).norm() < 0.05,
            "huber gicp t_err={}",
            (est_h.t - gt.t).norm()
        );
    }

    #[test]
    fn gicp_metric_tukey_converges_on_noisy_room_corner() {
        // Regression test: metric-scaled GICP with TukeyLoss { c: 0.5 } on a noisy 3-plane room
        // corner (±0.1 noise, well inside Tukey cutoff) must converge instead of zeroing all inliers.
        let mut rng = theia_core::DeterministicRng::new(2026);
        let gt_c = CameraPose::new(
            so3_exp(Vector3::new(0.15, -0.12, 0.08)),
            Vector3::new(2.0, -1.5, 1.0),
        );
        let init_c = CameraPose::new(
            so3_exp(Vector3::new(0.0, 0.0, 0.0)),
            Vector3::new(1.5, -1.0, 0.7),
        );
        let mut corner_src = Vec::new();
        let mut corner_tgt = Vec::new();
        for i in 1..=6 {
            for j in 1..=6 {
                let u = f64::from(i) * 1.5;
                let v = f64::from(j) * 1.5;
                for (p, n) in [
                    (Vector3::new(u, v, 0.0), Vector3::new(0.0, 0.0, 1.0)),
                    (Vector3::new(u, 0.0, v), Vector3::new(0.0, 1.0, 0.0)),
                    (Vector3::new(0.0, u, v), Vector3::new(1.0, 0.0, 0.0)),
                ] {
                    corner_src.push(SurfacePoint {
                        xyz: [p.x, p.y, p.z],
                        normal: [n.x, n.y, n.z],
                    });
                    let q = gt_c.transform_point(p);
                    let nt = gt_c.r * n;
                    let noise = Vector3::new(
                        (rng.next_f64() - 0.5) * 0.2,
                        (rng.next_f64() - 0.5) * 0.2,
                        (rng.next_f64() - 0.5) * 0.2,
                    );
                    corner_tgt.push(SurfacePoint {
                        xyz: [q.x + noise.x, q.y + noise.y, q.z + noise.z],
                        normal: [nt.x, nt.y, nt.z],
                    });
                }
            }
        }
        let (est_tk, _rms_tk, inl_tk) = icp_generalized(
            &GeneralizedIcp::new(TukeyLoss { c: 0.5 }, 1e-3),
            &corner_src,
            &corner_tgt,
            init_c,
            5.0,
            40,
        )
        .expect("metric-normalized Tukey GICP must converge on noisy room corner");
        assert_eq!(inl_tk, corner_src.len());
        assert!(
            est_tk.rotation_angle_rad(&gt_c) < 0.02,
            "tukey gicp rot_err={}",
            est_tk.rotation_angle_rad(&gt_c)
        );
        assert!(
            (est_tk.t - gt_c.t).norm() < 0.1,
            "tukey gicp t_err={}",
            (est_tk.t - gt_c.t).norm()
        );
    }
}
