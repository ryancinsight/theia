//! Multiview DLT/GN triangulation and bounded ray intersection (migrated from `ritk-spatial::rays`).
//!
//! Replaces raw `[f64; 3]` math, hand-rolled `solve_linear_3x3`, private `SplitMix` hash,
//! and raw `min_angle_deg` (`ritk#1798`, `ritk#1866`, `ritk#1868`).

use aequitas::systems::si::{quantities::Angle, units::Radian};
use leto::{FixedMatrix, FixedVector, Vector2, Vector3};
use theia_core::{CameraPose, DeterministicRng, skew};

/// Stack-allocated `4×4` cyclic Jacobi eigensolver returning the eigenvector associated with the
/// smallest eigenvalue of a symmetric `4×4` matrix `a` (zero heap allocations).
fn smallest_eigenvector_sym4(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..8 {
        let mut max_off = 0.0_f64;
        for p in 0..3 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= 1e-18 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..4 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
    }
    let mut min_i = 0usize;
    let mut min_val = a[0][0];
    for (i, row) in a.iter().enumerate().skip(1) {
        if row[i] < min_val {
            min_val = row[i];
            min_i = i;
        }
    }
    [v[0][min_i], v[1][min_i], v[2][min_i], v[3][min_i]]
}

#[inline]
fn accumulate_dlt_row(ata: &mut [[f64; 4]; 4], row: [f64; 4]) {
    for r in 0..4 {
        let rr = row[r];
        for c in r..4 {
            ata[r][c] += rr * row[c];
        }
    }
}

#[inline]
fn finish_sym4(mut ata: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    for r in 0..4 {
        let (upper, lower) = ata.split_at_mut(r);
        for (c, up_row) in upper.iter().enumerate() {
            lower[0][c] = up_row[r];
        }
    }
    ata
}

fn triangulate_two_view_dlt_stack(
    p1: &CameraPose,
    x1: Vector2<f64>,
    p2: &CameraPose,
    x2: Vector2<f64>,
) -> Option<Vector3<f64>> {
    let row =
        |p: &CameraPose, r: usize| -> [f64; 4] { [p.r[(r, 0)], p.r[(r, 1)], p.r[(r, 2)], p.t[r]] };
    let (p1r0, p1r1, p1r2) = (row(p1, 0), row(p1, 1), row(p1, 2));
    let (p2r0, p2r1, p2r2) = (row(p2, 0), row(p2, 1), row(p2, 2));
    let mut ata = [[0.0_f64; 4]; 4];
    accumulate_dlt_row(&mut ata, core::array::from_fn(|c| x1.x * p1r2[c] - p1r0[c]));
    accumulate_dlt_row(&mut ata, core::array::from_fn(|c| x1.y * p1r2[c] - p1r1[c]));
    accumulate_dlt_row(&mut ata, core::array::from_fn(|c| x2.x * p2r2[c] - p2r0[c]));
    accumulate_dlt_row(&mut ata, core::array::from_fn(|c| x2.y * p2r2[c] - p2r1[c]));
    let ev = smallest_eigenvector_sym4(finish_sym4(ata));
    let w = ev[3];
    if !w.is_finite() || w.abs() < 1e-12 {
        return None;
    }
    let pt = Vector3::new(ev[0] / w, ev[1] / w, ev[2] / w);
    (pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite()).then_some(pt)
}

/// Lindstrom (CVPR 2010) `L₂`-optimal two-view triangulation with zero heap allocations.
///
/// Projects normalized coordinates `(x1, x2)` onto the exact epipolar manifold `x2'ᵀ E x1' = 0`
/// minimizing `||x1' - x1||² + ||x2' - x2||²`, then triangulates the intersecting rays in
/// camera-1 frame. Returns `None` if rays are nearly parallel or the point fails cheirality.
#[must_use]
pub fn triangulate_two_view_optimal(
    p1: &CameraPose,
    x1: Vector2<f64>,
    p2: &CameraPose,
    x2: Vector2<f64>,
) -> Option<Vector3<f64>> {
    if !x1.x.is_finite() || !x1.y.is_finite() || !x2.x.is_finite() || !x2.y.is_finite() {
        return None;
    }
    let r_rel = p2.r * p1.r.transpose();
    let t_rel = p2.t - r_rel * p1.t;
    let t_norm = t_rel.norm();
    if !t_norm.is_finite() || t_norm < 1e-12 {
        return None;
    }
    let e_raw = skew(t_rel) * r_rel;
    let e_norm = e_raw.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !e_norm.is_finite() || e_norm < 1e-15 {
        return None;
    }
    let e = e_raw * (1.0 / e_norm);
    let et = e.transpose();

    let x1_0 = Vector3::new(x1.x, x1.y, 1.0);
    let x2_0 = Vector3::new(x2.x, x2.y, 1.0);
    let ex1_0 = e * x1_0;
    let etx2_0 = et * x2_0;
    let n1_0 = Vector2::new(etx2_0.x, etx2_0.y);
    let n2_0 = Vector2::new(ex1_0.x, ex1_0.y);
    let c0 = x2_0.dot(ex1_0);

    let mut x1_c = x1_0;
    let mut x2_c = x2_0;
    for _ in 0..4 {
        let ex1 = e * x1_c;
        let etx2 = et * x2_c;
        let n1 = Vector2::new(etx2.x, etx2.y);
        let n2 = Vector2::new(ex1.x, ex1.y);
        let a = n2.x * (e[(0, 0)] * n1.x + e[(0, 1)] * n1.y)
            + n2.y * (e[(1, 0)] * n1.x + e[(1, 1)] * n1.y);
        let b = 0.5 * (n1_0.x * n1.x + n1_0.y * n1.y + n2_0.x * n2.x + n2_0.y * n2.y);
        let disc = b * b - a * c0;
        if !disc.is_finite() || disc < 0.0 || b.abs() < 1e-18 {
            break;
        }
        let denom = b + b.signum() * disc.sqrt();
        if denom.abs() < 1e-18 {
            break;
        }
        let lam = c0 / denom;
        if !lam.is_finite() {
            break;
        }
        x1_c = Vector3::new(x1_0.x - lam * n1.x, x1_0.y - lam * n1.y, 1.0);
        x2_c = Vector3::new(x2_0.x - lam * n2.x, x2_0.y - lam * n2.y, 1.0);
        if x2_c.dot(e * x1_c).abs() < 1e-14 {
            break;
        }
    }

    // Closed-form midpoint of closest approach in camera-1 frame:
    //   ray1 = s1 * d1,  ray2 = c2 + s2 * d2,  c2 = -R^T t,  d2 = R^T x2'
    let d1 = x1_c;
    let r_rel_t = r_rel.transpose();
    let d2 = r_rel_t * x2_c;
    let c2 = -(r_rel_t * t_rel);
    let a11 = d1.dot(d1);
    let a12 = d1.dot(d2);
    let a22 = d2.dot(d2);
    let det = a11 * a22 - a12 * a12;
    if !det.is_finite() || det <= 1e-18 * a11 * a22 {
        return None;
    }
    let b1 = d1.dot(c2);
    let b2 = d2.dot(c2);
    let s1 = (a22 * b1 - a12 * b2) / det;
    let s2 = (a12 * b1 - a11 * b2) / det;
    if !s1.is_finite() || !s2.is_finite() {
        return None;
    }
    let p_cam1 = (d1 * s1 + (c2 + d2 * s2)) * 0.5;
    let p_cam2 = r_rel * p_cam1 + t_rel;
    if p_cam1.z <= 1e-9 || p_cam2.z <= 1e-9 {
        return None;
    }
    let pt = p1.r.transpose() * (p_cam1 - p1.t);
    (pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite()).then_some(pt)
}

/// Optimal two-view triangulation (Lindstrom CVPR 2010 `L₂` epipolar correction) with zero-alloc
/// stack `4×4` DLT fallback for degenerate/behind-camera edge cases.
#[must_use]
pub fn triangulate_two_view(
    p1: &CameraPose,
    x1: Vector2<f64>,
    p2: &CameraPose,
    x2: Vector2<f64>,
) -> Option<Vector3<f64>> {
    triangulate_two_view_optimal(p1, x1, p2, x2)
        .or_else(|| triangulate_two_view_dlt_stack(p1, x1, p2, x2))
}

/// Zero-alloc stack multiview DLT triangulation (`AᵀA` + `4×4` Jacobi) followed by
/// Levenberg–Marquardt reprojection refinement.
#[must_use]
pub fn triangulate_multiview(poses: &[CameraPose], rays: &[Vector2<f64>]) -> Option<Vector3<f64>> {
    if poses.len() < 2 || poses.len() != rays.len() {
        return None;
    }
    let mut ata = [[0.0_f64; 4]; 4];
    for (p, x) in poses.iter().zip(rays.iter()) {
        let r0 = [p.r[(0, 0)], p.r[(0, 1)], p.r[(0, 2)], p.t[0]];
        let r1 = [p.r[(1, 0)], p.r[(1, 1)], p.r[(1, 2)], p.t[1]];
        let r2 = [p.r[(2, 0)], p.r[(2, 1)], p.r[(2, 2)], p.t[2]];
        accumulate_dlt_row(&mut ata, core::array::from_fn(|c| x.x * r2[c] - r0[c]));
        accumulate_dlt_row(&mut ata, core::array::from_fn(|c| x.y * r2[c] - r1[c]));
    }
    let ev = smallest_eigenvector_sym4(finish_sym4(ata));
    let w = ev[3];
    if !w.is_finite() || w.abs() < 1e-12 {
        return None;
    }
    let mut pt = Vector3::new(ev[0] / w, ev[1] / w, ev[2] / w);
    if !pt.x.is_finite() || !pt.y.is_finite() || !pt.z.is_finite() {
        return None;
    }
    let mut lambda = 1e-4_f64;
    let cost_fn = |p_est: Vector3<f64>| -> Option<f64> {
        let mut s = 0.0_f64;
        for (p, &x) in poses.iter().zip(rays.iter()) {
            let q = p.transform_point(p_est);
            if !q.z.is_finite() || q.z <= 1e-9 {
                return None;
            }
            s += (x.x - q.x / q.z).powi(2) + (x.y - q.y / q.z).powi(2);
        }
        s.is_finite().then_some(s)
    };
    let mut cur_cost = cost_fn(pt)?;
    for _ in 0..8 {
        let mut h = FixedMatrix::<f64, 3, 3>::zeros();
        let mut g = FixedVector::<f64, 3>::zeros();
        for (p, &x) in poses.iter().zip(rays.iter()) {
            let q = p.transform_point(pt);
            if !q.z.is_finite() || q.z <= 1e-9 {
                return Some(pt);
            }
            let inv_z = 1.0 / q.z;
            let inv_z2 = inv_z * inv_z;
            let rx = x.x - q.x * inv_z;
            let ry = x.y - q.y * inv_z;
            let mut j_c = FixedMatrix::<f64, 2, 3>::zeros();
            j_c[(0, 0)] = inv_z;
            j_c[(0, 2)] = -q.x * inv_z2;
            j_c[(1, 1)] = inv_z;
            j_c[(1, 2)] = -q.y * inv_z2;
            let j = j_c * p.r;
            let jt = j.transpose();
            h += jt * j;
            g += jt * FixedVector::new([rx, ry]);
        }
        for i in 0..3 {
            h[(i, i)] += lambda * (h[(i, i)].abs() + 1.0);
        }
        let Some(step) = h.solve_cholesky(&g) else {
            lambda = (lambda * 10.0).min(1e9);
            continue;
        };
        let cand = pt + Vector3::new(step[0], step[1], step[2]);
        if let Some(nc) = cost_fn(cand)
            && nc < cur_cost
        {
            pt = cand;
            cur_cost = nc;
            lambda = (lambda * 0.3).max(1e-10);
            if step.norm() < 1e-10 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e9);
        }
    }
    Some(pt)
}

/// Oriented 3-D ray `(origin, unit_dir)` backed by `leto::Vector3`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitRay {
    /// Ray origin in world coordinates.
    pub origin: Vector3<f64>,
    /// Unit direction vector pointing away from origin.
    pub dir: Vector3<f64>,
}

impl UnitRay {
    /// Construct a normalized ray; returns `None` if direction is degenerate or non-finite.
    #[must_use]
    pub fn try_new(origin: Vector3<f64>, dir: Vector3<f64>) -> Option<Self> {
        let norm = dir.norm();
        if !norm.is_finite()
            || norm < 1e-12
            || !origin.x.is_finite()
            || !origin.y.is_finite()
            || !origin.z.is_finite()
        {
            return None;
        }
        Some(Self {
            origin,
            dir: dir * (1.0 / norm),
        })
    }

    /// Shortest perpendicular distance from point `p` to the forward half-ray.
    #[must_use]
    pub fn distance_to_point(&self, p: Vector3<f64>) -> f64 {
        let v = p - self.origin;
        let t = v.dot(self.dir);
        if t <= 0.0 {
            return f64::INFINITY;
        }
        (v - self.dir * t).norm()
    }
}

/// Least-squares intersection of rays minimizing sum of squared perpendicular distances.
fn fit_rays_ls(rays: &[UnitRay]) -> Option<Vector3<f64>> {
    if rays.len() < 2 {
        return None;
    }
    let anchor = rays[0].origin;
    let mut a = FixedMatrix::<f64, 3, 3>::zeros();
    let mut b = FixedVector::<f64, 3>::zeros();
    for ray in rays {
        let p = FixedMatrix::<f64, 3, 3>::identity() - FixedMatrix::outer_product(ray.dir, ray.dir);
        let rel = ray.origin - anchor;
        a += p;
        b += p * FixedVector::new([rel.x, rel.y, rel.z]);
    }
    let sol = a.solve_cholesky(&b)?;
    Some(anchor + Vector3::new(sol[0], sol[1], sol[2]))
}

/// Robust bounded pairwise ray intersection with `aequitas::Angle` baseline threshold
/// and deterministic `tyche-core` sampling (migrated from `ritk-spatial::rays`).
///
/// Returns `(intersection_point, inlier_ray_indices)`.
#[must_use]
pub fn intersect_rays(
    rays: &[UnitRay],
    min_baseline: Angle<f64>,
    inlier_threshold: f64,
    seed: u64,
) -> Option<(Vector3<f64>, Vec<usize>)> {
    let min_rad = min_baseline.in_unit::<Radian>();
    if rays.len() < 2
        || !min_rad.is_finite()
        || min_rad <= 0.0
        || min_rad >= core::f64::consts::PI
        || !inlier_threshold.is_finite()
        || inlier_threshold < 0.0
    {
        return None;
    }
    let cos_max = min_rad.cos();
    let mut rng = DeterministicRng::new(seed);
    let max_pairs = 256usize;
    let mut best_inliers: Vec<usize> = Vec::new();
    let total_pairs = rays
        .len()
        .checked_mul(rays.len() - 1)
        .map_or(usize::MAX, |p| p / 2);
    let sample_pair = |k: usize, rng: &mut DeterministicRng| -> (usize, usize) {
        if total_pairs <= max_pairs {
            let mut rem = k;
            for i in 0..rays.len() {
                let row = rays.len() - 1 - i;
                if rem < row {
                    return (i, i + 1 + rem);
                }
                rem -= row;
            }
        }
        let i = rng.next_index(rays.len());
        let mut j = rng.next_index(rays.len());
        if j == i {
            j = (j + 1) % rays.len();
        }
        (i, j)
    };
    let tries = total_pairs.min(max_pairs);
    for k in 0..tries {
        let (i, j) = sample_pair(k, &mut rng);
        let (r0, r1) = (rays[i], rays[j]);
        let d = r0.dir.dot(r1.dir);
        if d > cos_max || d <= -0.999 {
            continue;
        }
        let Some(cand) = fit_rays_ls(&[r0, r1]) else {
            continue;
        };
        let inliers: Vec<usize> = rays
            .iter()
            .enumerate()
            .filter_map(|(idx, r)| (r.distance_to_point(cand) <= inlier_threshold).then_some(idx))
            .collect();
        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
        }
    }
    if best_inliers.len() < 2 {
        return None;
    }
    let subset: Vec<UnitRay> = best_inliers.iter().map(|&i| rays[i]).collect();
    let refined = fit_rays_ls(&subset)?;
    let final_inliers: Vec<usize> = rays
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| (r.distance_to_point(refined) <= inlier_threshold).then_some(idx))
        .collect();
    let has_baseline = final_inliers.iter().enumerate().any(|(a, &ia)| {
        final_inliers[a + 1..].iter().any(|&ib| {
            let d = rays[ia].dir.dot(rays[ib].dir);
            d <= cos_max && d > -0.999
        })
    });
    (final_inliers.len() >= 2 && has_baseline).then_some((refined, final_inliers))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::Degree;

    #[test]
    fn intersect_rays_rejects_outliers_and_near_parallel() {
        let target = Vector3::new(1.0, -2.0, 5.0);
        let origins = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(2.0, 0.0, 0.0),
            Vector3::new(1.0, 1.5, 0.0),
            Vector3::new(0.5, -1.5, 0.5),
        ];
        let mut rays: Vec<_> = origins
            .iter()
            .map(|&o| UnitRay::try_new(o, target - o).unwrap())
            .collect();
        // Add an outlier ray
        rays.push(
            UnitRay::try_new(Vector3::new(3.0, 3.0, 0.0), Vector3::new(1.0, 0.0, 1.0)).unwrap(),
        );
        let (pt, inliers) =
            intersect_rays(&rays, Angle::from_unit::<Degree>(5.0), 0.05, 19).unwrap();
        assert_eq!(inliers, vec![0, 1, 2, 3]);
        assert!((pt - target).norm() < 1e-10);

        // Obtuse converging baseline (126.87° > 100°) must succeed.
        let r0 =
            UnitRay::try_new(Vector3::new(-1.0, 0.0, 0.0), Vector3::new(1.0, 0.0, 0.5)).unwrap();
        let r1 =
            UnitRay::try_new(Vector3::new(1.0, 0.0, 0.0), Vector3::new(-1.0, 0.0, 0.5)).unwrap();
        let (pt_obt, inl_obt) =
            intersect_rays(&[r0, r1], Angle::from_unit::<Degree>(100.0), 0.1, 1).unwrap();
        assert_eq!(inl_obt.len(), 2);
        assert!((pt_obt - Vector3::new(0.0, 0.0, 0.5)).norm() < 1e-10);

        // Antiparallel rays must still be rejected.
        let ap0 =
            UnitRay::try_new(Vector3::new(-1.0, 0.0, 0.0), Vector3::new(1.0, 0.0, 0.0)).unwrap();
        let ap1 =
            UnitRay::try_new(Vector3::new(1.0, 0.0, 0.0), Vector3::new(-1.0, 0.0, 0.0)).unwrap();
        assert!(intersect_rays(&[ap0, ap1], Angle::from_unit::<Degree>(10.0), 0.1, 1).is_none());
    }

    #[test]
    fn lindstrom_optimal_beats_dlt_on_noisy_pair_and_multiview_is_exact() {
        use theia_core::so3_exp;
        let p1 = CameraPose::identity();
        let p2 = CameraPose::new(
            so3_exp(Vector3::new(0.08, -0.22, 0.05)),
            Vector3::new(-1.1, 0.15, 0.25),
        );
        let gt = Vector3::new(0.7, -0.4, 3.8);
        let q1 = p1.transform_point(gt);
        let q2 = p2.transform_point(gt);
        let x1_gt = Vector2::new(q1.x / q1.z, q1.y / q1.z);
        let x2_gt = Vector2::new(q2.x / q2.z, q2.y / q2.z);

        // Exact recovery on noiseless pair.
        let est_opt = triangulate_two_view_optimal(&p1, x1_gt, &p2, x2_gt).unwrap();
        assert!((est_opt - gt).norm() < 1e-10);

        // On noisy correspondence, Lindstrom must achieve <= L2 reprojection error than linear DLT.
        let x1_n = Vector2::new(x1_gt.x + 0.008, x1_gt.y - 0.006);
        let x2_n = Vector2::new(x2_gt.x - 0.007, x2_gt.y + 0.009);
        let p_opt = triangulate_two_view_optimal(&p1, x1_n, &p2, x2_n).unwrap();
        let p_dlt = triangulate_two_view_dlt_stack(&p1, x1_n, &p2, x2_n).unwrap();
        let reproj_sq = |p: Vector3<f64>| -> f64 {
            let a = p1.transform_point(p);
            let b = p2.transform_point(p);
            (a.x / a.z - x1_n.x).powi(2)
                + (a.y / a.z - x1_n.y).powi(2)
                + (b.x / b.z - x2_n.x).powi(2)
                + (b.y / b.z - x2_n.y).powi(2)
        };
        assert!(
            reproj_sq(p_opt) <= reproj_sq(p_dlt) + 1e-15,
            "opt={} dlt={}",
            reproj_sq(p_opt),
            reproj_sq(p_dlt)
        );

        // Verify epipolar residual of corrected points is near machine precision.
        let r_rel = p2.r * p1.r.transpose();
        let t_rel = p2.t - r_rel * p1.t;
        let e = skew(t_rel) * r_rel;
        let a = p1.transform_point(p_opt);
        let b = p2.transform_point(p_opt);
        let x1p = Vector3::new(a.x / a.z, a.y / a.z, 1.0);
        let x2p = Vector3::new(b.x / b.z, b.y / b.z, 1.0);
        assert!(x2p.dot(e * x1p).abs() < 1e-13);

        // Zero-alloc stack 5-view triangulation must recover ground truth to < 1e-9.
        let poses = [
            p1,
            p2,
            CameraPose::new(
                so3_exp(Vector3::new(-0.05, 0.25, 0.02)),
                Vector3::new(0.9, -0.2, 0.3),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.18, 0.04, -0.06)),
                Vector3::new(0.1, 0.85, 0.15),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.15, -0.1, 0.08)),
                Vector3::new(-0.5, -0.7, 0.4),
            ),
        ];
        let rays: Vec<_> = poses
            .iter()
            .map(|p| {
                let q = p.transform_point(gt);
                Vector2::new(q.x / q.z, q.y / q.z)
            })
            .collect();
        let p_mv = triangulate_multiview(&poses, &rays).unwrap();
        assert!((p_mv - gt).norm() < 1e-9, "mv err={}", (p_mv - gt).norm());
    }
}
