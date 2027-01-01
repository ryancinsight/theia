//! RANSAC horizontal support plane detection migrated from `ritk-photogrammetry::support`.
//!
//! Uses `theia_core::run_ransac` (`tyche-core` PRNG, fixing `ritk#1866`) and
//! `leto_ops::symmetric_eigen_jacobi` (avoiding `leto#491` repeated-eigenvalue bug,
//! fixing `ritk#1867`).

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use leto::{Array2, Vector3};
use leto_ops::symmetric_eigen_jacobi;
use theia_core::{MinimalSolver, Msac, RansacConfig, run_ransac};

/// Fitted horizontal support plane (`n · p = offset`, typed with `aequitas::Length`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportPlane {
    /// Unit upward-pointing normal vector.
    pub normal: Vector3<f64>,
    /// Signed plane offset `n · p₀`.
    pub offset: Length<f64>,
}

impl SupportPlane {
    /// Signed height of world point `p_mm` above this plane.
    #[must_use]
    pub fn height(&self, p_mm: Vector3<f64>) -> Length<f64> {
        Length::from_unit::<Millimeter>(self.normal.dot(p_mm) - self.offset.in_unit::<Millimeter>())
    }
}

struct PlaneSolver<'a> {
    pts: &'a [Vector3<f64>],
}

impl MinimalSolver for PlaneSolver<'_> {
    type Model = (Vector3<f64>, f64);
    const MIN_SAMPLES: usize = 3;

    fn estimate(&self, s: &[usize]) -> Vec<Self::Model> {
        let a = self.pts[s[0]];
        let b = self.pts[s[1]];
        let c = self.pts[s[2]];
        let n = (b - a).cross(c - a);
        let len = n.norm();
        if len < 1e-6 || !len.is_finite() {
            return Vec::new();
        }
        let unit = n * (1.0 / len);
        let unit = if unit.z < 0.0 { -unit } else { unit };
        if unit.z < 0.85 {
            return Vec::new();
        }
        vec![(unit, unit.dot(a))]
    }

    fn error(&self, m: &Self::Model, idx: usize) -> f64 {
        (m.0.dot(self.pts[idx]) - m.1).abs()
    }

    fn len(&self) -> usize {
        self.pts.len()
    }
}

/// Fit a support plane via deterministic `tyche-core` RANSAC and verify planar spread
/// using **`leto_ops::symmetric_eigen_jacobi`** (safe on isotropic circular footprints).
#[must_use]
pub fn fit_support_plane(
    points_mm: &[Vector3<f64>],
    inlier_threshold_mm: f64,
    min_spread_mm: f64,
    seed: u64,
) -> Option<SupportPlane> {
    if points_mm.len() < 16 || !min_spread_mm.is_finite() || min_spread_mm < 0.0 {
        return None;
    }
    let res = run_ransac::<_, Msac>(
        &PlaneSolver { pts: points_mm },
        RansacConfig {
            threshold: inlier_threshold_mm,
            min_iterations: 64,
            max_iterations: 512,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok()?;
    if res.inliers.len() < 12 {
        return None;
    }
    let inv = 1.0 / res.inliers.len() as f64;
    let mean = res
        .inliers
        .iter()
        .map(|&i| points_mm[i])
        .sum::<Vector3<f64>>()
        * inv;
    let mut cov = [0.0_f64; 9];
    for &i in &res.inliers {
        let d = points_mm[i] - mean;
        let arr = [d.x, d.y, d.z];
        for r in 0..3 {
            for c in 0..3 {
                cov[r * 3 + c] += arr[r] * arr[c] * inv;
            }
        }
    }
    let mat = Array2::from_shape_vec([3, 3], cov.to_vec()).ok()?;
    let eig = symmetric_eigen_jacobi(&mat.view()).ok()?;
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
    // Verify second largest eigenvalue shows genuine 2-D planar spread (not a thin line).
    if eig.eigenvalues[order[1]] <= min_spread_mm * min_spread_mm {
        return None;
    }
    let k = order[2];
    let mut refined_n = Vector3::new(
        eig.eigenvectors[[0, k]],
        eig.eigenvectors[[1, k]],
        eig.eigenvectors[[2, k]],
    )
    .normalize();
    if refined_n.z < 0.0 {
        refined_n = -refined_n;
    }
    if !refined_n.z.is_finite() || refined_n.z < 0.85 {
        return None;
    }
    Some(SupportPlane {
        normal: refined_n,
        offset: Length::from_unit::<Millimeter>(refined_n.dot(mean)),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn support_plane_handles_isotropic_circular_footprint() {
        // Equal planar eigenvalues (λ_0 ≈ λ_1) — directly exercises the leto#491 case!
        let mut pts = Vec::new();
        for ring in 1..=6 {
            let r = f64::from(ring) * 10.0;
            for k in 0..16 {
                let th = core::f64::consts::TAU * f64::from(k) / 16.0;
                pts.push(Vector3::new(r * th.cos(), r * th.sin(), 12.5));
            }
        }
        // Add clutter above plane
        for i in 0..20 {
            pts.push(Vector3::new(f64::from(i), -f64::from(i), 80.0));
        }
        let plane = fit_support_plane(&pts, 0.5, 20.0, 39).unwrap();
        assert!((plane.offset.in_unit::<Millimeter>() - 12.5).abs() < 0.05);
        assert!(
            plane
                .height(Vector3::new(0.0, 0.0, 22.5))
                .in_unit::<Millimeter>()
                > 9.9
        );
        // Collinear line with NaN spread must return None.
        let line: Vec<_> = (0..16)
            .map(|i| Vector3::new(f64::from(i) * 5.0, 0.0, 10.0))
            .collect();
        assert!(fit_support_plane(&line, 0.5, f64::NAN, 39).is_none());
        // Negative spread threshold must return None.
        assert!(fit_support_plane(&pts, 0.5, -1.0, 39).is_none());
        // 40-degree tilted plane (n.z = cos(40°) ≈ 0.766 < 0.85) must be rejected.
        let th = 40.0_f64.to_radians();
        let u = Vector3::new(th.cos(), 0.0, -th.sin());
        let v = Vector3::new(0.0, 1.0, 0.0);
        let tilted: Vec<_> = (-3..=3)
            .flat_map(|ix| {
                (-3..=3).map(move |iy| u * (f64::from(ix) * 10.0) + v * (f64::from(iy) * 10.0))
            })
            .collect();
        assert!(fit_support_plane(&tilted, 10.0, 10.0, 39).is_none());
    }
}
