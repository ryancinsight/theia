//! Multiview DLT/GN triangulation and bounded ray intersection (migrated from `ritk-spatial::rays`).
//!
//! Replaces raw `[f64; 3]` math, hand-rolled `solve_linear_3x3`, private `SplitMix` hash,
//! and raw `min_angle_deg` (`ritk#1798`, `ritk#1866`, `ritk#1868`).

use aequitas::systems::si::{quantities::Angle, units::Radian};
use leto::{Array2, FixedMatrix, FixedVector, Vector2, Vector3};
use leto_ops::svd_decompose;
use theia_core::{CameraPose, DeterministicRng};

/// Linear DLT two-view triangulation from normalized image points `(x1, x2)`.
#[must_use]
pub fn triangulate_two_view(
    p1: &CameraPose,
    x1: Vector2<f64>,
    p2: &CameraPose,
    x2: Vector2<f64>,
) -> Option<Vector3<f64>> {
    let row =
        |p: &CameraPose, r: usize| -> [f64; 4] { [p.r[(r, 0)], p.r[(r, 1)], p.r[(r, 2)], p.t[r]] };
    let (p1r0, p1r1, p1r2) = (row(p1, 0), row(p1, 1), row(p1, 2));
    let (p2r0, p2r1, p2r2) = (row(p2, 0), row(p2, 1), row(p2, 2));
    let mut a = Vec::with_capacity(16);
    for c in 0..4 {
        a.push(x1.x * p1r2[c] - p1r0[c]);
    }
    for c in 0..4 {
        a.push(x1.y * p1r2[c] - p1r1[c]);
    }
    for c in 0..4 {
        a.push(x2.x * p2r2[c] - p2r0[c]);
    }
    for c in 0..4 {
        a.push(x2.y * p2r2[c] - p2r1[c]);
    }
    let mat = Array2::from_shape_vec([4, 4], a).ok()?;
    let svd = svd_decompose(&mat.view()).ok()?;
    let v = &svd.right_singular_vectors;
    let w = v[[3, 3]];
    if w.abs() < 1e-12 {
        return None;
    }
    let pt = Vector3::new(v[[0, 3]] / w, v[[1, 3]] / w, v[[2, 3]] / w);
    (pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite()).then_some(pt)
}

/// Multiview DLT triangulation followed by Gauss-Newton reprojection refinement.
#[must_use]
pub fn triangulate_multiview(poses: &[CameraPose], rays: &[Vector2<f64>]) -> Option<Vector3<f64>> {
    if poses.len() < 2 || poses.len() != rays.len() {
        return None;
    }
    let mut a = Vec::with_capacity(poses.len() * 8);
    for (p, x) in poses.iter().zip(rays.iter()) {
        let r0 = [p.r[(0, 0)], p.r[(0, 1)], p.r[(0, 2)], p.t[0]];
        let r1 = [p.r[(1, 0)], p.r[(1, 1)], p.r[(1, 2)], p.t[1]];
        let r2 = [p.r[(2, 0)], p.r[(2, 1)], p.r[(2, 2)], p.t[2]];
        for c in 0..4 {
            a.push(x.x * r2[c] - r0[c]);
        }
        for c in 0..4 {
            a.push(x.y * r2[c] - r1[c]);
        }
    }
    let mat = Array2::from_shape_vec([poses.len() * 2, 4], a).ok()?;
    let svd = svd_decompose(&mat.view()).ok()?;
    let v = &svd.right_singular_vectors;
    let w = v[[3, 3]];
    if !w.is_finite() || w.abs() < 1e-12 {
        return None;
    }
    let mut pt = Vector3::new(v[[0, 3]] / w, v[[1, 3]] / w, v[[2, 3]] / w);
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
}
