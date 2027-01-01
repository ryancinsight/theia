//! Generalized curved dot-rig metric calibration migrated from `ritk-photogrammetry::marker`.
//!
//! Eliminates all hardcoded Rev2 cranial rig dimensions, counts, and error strings
//! (`ritk#1869`), replaces undamped radial undistortion with [`SimpleRadial`]'s damped
//! Newton-Raphson solver (`ritk#1868`), and types check errors with `aequitas::Length`
//! (`ritk#1798`).

use aequitas::systems::si::{quantities::Length, units::Degree, units::Millimeter};
use leto::{FixedMatrix, FixedVector, Point2, Vector2, Vector3};
use std::collections::BTreeSet;
use theia_calib::{UnitRay, intersect_rays, resect};
use theia_core::{CameraModel, CameraPose, Result, SimpleRadial, TheiaError, so3_exp};

/// Parametric cylindrical dot-rig configuration (zero device-specific hardcodes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvedDotRigConfig {
    /// Cylinder radius of curvature along local `X` axis.
    pub radius: Length<f64>,
    /// Half-extent along local `X` axis.
    pub half_width: Length<f64>,
    /// Half-extent along local `Y` axis.
    pub half_height: Length<f64>,
    /// Minimum matched peaks to accept a polished view.
    pub min_matches: usize,
    /// Minimum holdout ray observations per check dot.
    pub min_check_rays: usize,
    /// Minimum ray baseline angle for holdout triangulation.
    pub min_baseline_deg: f64,
    /// Holdout triangulation inlier threshold.
    pub check_inlier_threshold: Length<f64>,
    /// Optional constraint requiring camera center `z > 0` (in front of rig).
    pub require_front_facing: bool,
    /// Deterministic seed for holdout ray intersection.
    pub seed: u64,
}

impl Default for CurvedDotRigConfig {
    fn default() -> Self {
        Self {
            radius: Length::from_unit::<Millimeter>(150.0),
            half_width: Length::from_unit::<Millimeter>(75.0),
            half_height: Length::from_unit::<Millimeter>(41.0),
            min_matches: 12,
            min_check_rays: 4,
            min_baseline_deg: 9.0,
            check_inlier_threshold: Length::from_unit::<Millimeter>(1.5),
            require_front_facing: false,
            seed: 0x5448_4549_414D_524B,
        }
    }
}

/// Calibrated camera intrinsics and holdout triangulation errors typed with `aequitas::Length`.
#[derive(Clone, Debug)]
pub struct RigCalibration {
    /// Refined camera model.
    pub lens: SimpleRadial<f64>,
    /// Number of views meeting calibration quality gates.
    pub matched_views: usize,
    /// Sorted holdout triangulation errors.
    pub check_errors: Vec<Length<f64>>,
}

/// Match detected image peaks to projected pattern points within `radius_px`.
#[must_use]
pub fn correspondences<C: CameraModel<f64>>(
    pose: &CameraPose,
    pattern: &[Vector3<f64>],
    peaks: &[[f64; 2]],
    lens: &C,
    radius_px: f64,
) -> Vec<(usize, [f64; 2])> {
    if !radius_px.is_finite() || radius_px <= 0.0 {
        return Vec::new();
    }
    let r2 = radius_px * radius_px;
    let mut owner = vec![(r2, usize::MAX); peaks.len()];
    for (i, &p) in pattern.iter().enumerate() {
        let pos = pose.transform_point(p);
        let Some(proj) = lens.project(pos) else {
            continue;
        };
        let mut best = (r2, usize::MAX);
        for (j, &[a, b]) in peaks.iter().enumerate() {
            if !a.is_finite() || !b.is_finite() {
                continue;
            }
            let d = (a - proj.x).powi(2) + (b - proj.y).powi(2);
            if d < best.0 {
                best = (d, j);
            }
        }
        if best.1 != usize::MAX && owner[best.1].0 > best.0 {
            owner[best.1] = (best.0, i);
        }
    }
    owner
        .into_iter()
        .zip(peaks)
        .filter_map(|((_, i), &p)| (i != usize::MAX).then_some((i, p)))
        .collect()
}

/// Refine a camera pose against matched dot observations using analytic Jacobians.
#[must_use]
pub fn polish_pose<C: CameraModel<f64>>(
    pose: &mut CameraPose,
    pattern: &[Vector3<f64>],
    pairs: &[(usize, [f64; 2])],
    lens: &C,
    min_pairs: usize,
) -> Option<f64> {
    if pairs.len() < min_pairs.max(6) {
        return None;
    }
    let mut cur = *pose;
    for _ in 0..12 {
        let mut h = FixedMatrix::<f64, 6, 6>::zeros();
        let mut rhs = FixedVector::<f64, 6>::zeros();
        for &(id, [u, v]) in pairs {
            let p_rot = cur.r * (*pattern.get(id)?);
            let q = p_rot + cur.t;
            let proj = lens.project(q)?;
            let (jp, _) = lens.project_jacobian(q)?;
            let neg_jp_px = -(jp * FixedMatrix::cross_matrix(p_rot));
            let mut a = FixedMatrix::<f64, 2, 6>::zeros();
            for row in 0..2 {
                for col in 0..3 {
                    a[(row, col)] = neg_jp_px[(row, col)];
                    a[(row, col + 3)] = jp[(row, col)];
                }
            }
            let d = FixedVector::new([u - proj.x, v - proj.y]);
            let w = 1.0 / d.norm().max(1.0);
            let at = a.transpose();
            h += (at * a) * w;
            rhs += at * (d * w);
        }
        let dx = h.solve_cholesky(&rhs)?;
        if !dx.norm().is_finite() || dx.norm() > 50.0 {
            return None;
        }
        cur = CameraPose::new(
            so3_exp(Vector3::new(dx[0], dx[1], dx[2])) * cur.r,
            cur.t + Vector3::new(dx[3], dx[4], dx[5]),
        );
        if dx.norm() < 1e-6 {
            break;
        }
    }
    let mut final_cost = 0.0_f64;
    for &(id, [u, v]) in pairs {
        let q = cur.transform_point(*pattern.get(id)?);
        let proj = lens.project(q)?;
        final_cost += (u - proj.x).powi(2) + (v - proj.y).powi(2);
    }
    if !final_cost.is_finite() {
        return None;
    }
    *pose = cur;
    Some((final_cost / pairs.len() as f64).sqrt())
}

/// Intersect a calibrated camera ray with the parametric cylindrical rig surface
/// `x² + (z + R)² = R²` bounded by `|x| < half_width`, `|y| < half_height`.
#[must_use]
fn intersect_cylinder_surface<C: CameraModel<f64>>(
    lens: &C,
    pose: &CameraPose,
    pixel: [f64; 2],
    cfg: &CurvedDotRigConfig,
) -> Option<Vector3<f64>> {
    let dir_cam = lens.unproject(Point2::new(pixel[0], pixel[1]))?;
    let d_raw = pose.ray_to_world(dir_cam);
    let d_norm = d_raw.norm();
    if !d_norm.is_finite() || d_norm <= 1e-12 {
        return None;
    }
    let d = d_raw * (1.0 / d_norm);
    let o = pose.center();
    let r = cfg.radius.in_unit::<Millimeter>();
    let hw = cfg.half_width.in_unit::<Millimeter>();
    let hh = cfg.half_height.in_unit::<Millimeter>();
    let a = d.x * d.x + d.z * d.z;
    if !a.is_finite() || a <= 1e-12 {
        return None;
    }
    let b = o.x * d.x + (o.z + r) * d.z;
    let k = o.x * o.x + (o.z + r).powi(2) - r * r;
    let disc = b * b - a * k;
    if !disc.is_finite() || disc < 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()) / a;
    if !t.is_finite() || t <= 0.0 {
        return None;
    }
    let v = o + d * t;
    (v.x.abs() < hw && v.y.abs() < hh).then_some(v)
}

/// Propagate calibrated curved-rig poses from initial seed views to overlapping views via
/// multiview feature tracks (`tracks[k] = &[(view_idx, [u, v]), ...]`) and coarse-to-fine
/// dot-correspondence polishing.
///
/// Updates `cams` in place with newly solved views and returns the number of propagated views.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if `cams.len() != clusters.len()`.
#[allow(clippy::too_many_lines)]
pub fn propagate_curved_rig<C: CameraModel<f64>>(
    pattern: &[Vector3<f64>],
    clusters: &[Vec<[f64; 2]>],
    cams: &mut [Option<CameraPose>],
    tracks: &[Vec<(usize, [f64; 2])>],
    lens: &C,
    cfg: &CurvedDotRigConfig,
) -> Result<usize> {
    type ResectPairs = (Vec<Vector3<f64>>, Vec<Vector2<f64>>);
    if cams.len() != clusters.len() {
        return Err(TheiaError::Numerical("camera/cluster length mismatch"));
    }
    let n_views = cams.len();
    if pattern.len() < cfg.min_matches || n_views == 0 {
        return Ok(0);
    }
    let min_prop_matches = (pattern.len() / 5).max(cfg.min_matches.max(12));
    let mut links: Vec<Vec<(usize, [f64; 2])>> = vec![Vec::new(); n_views];
    for (ti, track) in tracks.iter().enumerate() {
        for &(vi, uv) in track {
            if vi < n_views {
                links[vi].push((ti, uv));
            }
        }
    }
    let mut tried: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut propagated = 0usize;
    loop {
        let mut growth = 0usize;
        for i in 0..n_views {
            let Some(seed_pose) = cams[i] else {
                continue;
            };
            let mut pairs: Vec<ResectPairs> = vec![(Vec::new(), Vec::new()); n_views];
            for &(ti, uv_i) in &links[i] {
                if let Some(v) = intersect_cylinder_surface(lens, &seed_pose, uv_i, cfg) {
                    for &(j, uv_j) in &tracks[ti] {
                        if j < n_views && cams[j].is_none() && clusters[j].len() >= min_prop_matches
                        {
                            pairs[j].0.push(v);
                            pairs[j].1.push(Vector2::new(uv_j[0], uv_j[1]));
                        }
                    }
                }
            }
            for (j, (xyz, uvs)) in pairs.into_iter().enumerate() {
                if xyz.len() < 10 || !tried.insert((i, j)) {
                    continue;
                }
                let seed = cfg.seed ^ ((i as u64) << 16) ^ (j as u64);
                let Some((mut c, _, _)) = resect(lens, &xyz, &uvs, 4.0, seed) else {
                    continue;
                };
                for radius in [4.0, 3.0, 2.5, 2.0, 2.0] {
                    let obs = correspondences(&c, pattern, &clusters[j], lens, radius);
                    if obs.len() < min_prop_matches.saturating_mul(9) / 10 {
                        break;
                    }
                    if polish_pose(&mut c, pattern, &obs, lens, cfg.min_matches).is_none() {
                        break;
                    }
                }
                let obs = correspondences(&c, pattern, &clusters[j], lens, 2.0);
                let front_ok = !cfg.require_front_facing || c.center().z > 0.0;
                if obs.len() >= min_prop_matches
                    && obs.len() * 2 >= clusters[j].len()
                    && front_ok
                    && polish_pose(&mut c, pattern, &obs, lens, cfg.min_matches)
                        .is_some_and(|rms| rms < 1.1)
                {
                    cams[j] = Some(c);
                    growth += 1;
                    propagated += 1;
                }
            }
        }
        if growth == 0 {
            break;
        }
    }
    Ok(propagated)
}

/// Calibrate focal length & `k1` on a parametric curved dot rig with 1/5th holdout check.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if observations are insufficient or cancelled.
#[allow(clippy::too_many_lines)]
pub fn calibrate_curved_rig(
    pattern: &[Vector3<f64>],
    clusters: &[Vec<[f64; 2]>],
    cams: &mut [Option<CameraPose>],
    mut lens: SimpleRadial<f64>,
    cfg: &CurvedDotRigConfig,
) -> Result<RigCalibration> {
    if cams.len() != clusters.len() {
        return Err(TheiaError::Numerical("camera/cluster length mismatch"));
    }
    if !lens.f.is_finite() || lens.f <= 0.0 || !lens.k1.is_finite() {
        return Err(TheiaError::InvalidCameraParameter(
            "initial lens parameters must be finite with positive focal length",
        ));
    }
    let mut matched: Vec<Vec<(usize, [f64; 2])>> = cams
        .iter()
        .zip(clusters)
        .map(|(slot, peaks)| {
            slot.map_or_else(Vec::new, |c| {
                if cfg.require_front_facing && c.center().z <= 0.0 {
                    return Vec::new();
                }
                let mut pairs = correspondences(&c, pattern, peaks, &lens, 2.0);
                pairs.retain(|&(i, _)| !i.is_multiple_of(5));
                pairs
            })
        })
        .collect();
    let f0 = lens.f;
    for _ in 0..9 {
        let mut h = FixedMatrix::<f64, 2, 2>::zeros();
        let mut b = FixedVector::<f64, 2>::zeros();
        for (slot, pairs) in cams.iter_mut().zip(&matched) {
            let Some(c) = slot else { continue };
            let Some(rms) = polish_pose(c, pattern, pairs, &lens, cfg.min_matches) else {
                *slot = None;
                continue;
            };
            if rms > 1.4 {
                *slot = None;
                continue;
            }
            let l1 = SimpleRadial {
                f: lens.f + 0.5,
                ..lens
            };
            let l2 = SimpleRadial {
                k1: lens.k1 + 0.0005,
                ..lens
            };
            let mut c1 = *c;
            let mut c2 = *c;
            if polish_pose(&mut c1, pattern, pairs, &l1, cfg.min_matches).is_none()
                || polish_pose(&mut c2, pattern, pairs, &l2, cfg.min_matches).is_none()
            {
                continue;
            }
            for &(i, p) in pairs {
                let v = pattern[i];
                let (Some(q), Some(r), Some(s)) = (
                    lens.project(c.transform_point(v)),
                    l1.project(c1.transform_point(v)),
                    l2.project(c2.transform_point(v)),
                ) else {
                    continue;
                };
                for (pv, qv, rv, sv) in [(p[0], q.x, r.x, s.x), (p[1], q.y, r.y, s.y)] {
                    let a = FixedVector::new([(rv - qv) * 2.0, (sv - qv) * 2000.0]);
                    let d = pv - qv;
                    let w = 0.5 / d.abs().max(0.5);
                    h += FixedMatrix::outer(a, a) * w;
                    b += a * (w * d);
                }
            }
        }
        let Some(delta) = h.solve_cholesky(&b) else {
            return Err(TheiaError::Numerical(
                "insufficient overlapping observations of curved calibration rig",
            ));
        };
        let dv = Vector2::new(delta[0], delta[1]);
        if !dv.x.is_finite() || !dv.y.is_finite() {
            return Err(TheiaError::Numerical("non-finite calibration step"));
        }
        let (f_lo, f_hi) = (0.75 * f0.max(1.0), 1.35 * f0.max(1.0));
        lens.f = (lens.f + dv.x).clamp(f_lo, f_hi);
        lens.k1 = (lens.k1 + dv.y).clamp(-0.25, 0.25);
        if dv.x.abs() < 0.01 && dv.y.abs() < 0.0001 {
            break;
        }
    }
    let mut rays = vec![Vec::new(); pattern.len()];
    for ((slot, peaks), pairs) in cams.iter_mut().zip(clusters).zip(&mut matched) {
        let Some(c) = slot else { continue };
        if polish_pose(c, pattern, pairs, &lens, cfg.min_matches).is_none_or(|r| r > 1.05) {
            *slot = None;
            continue;
        }
        let origin = c.center();
        for (i, p) in correspondences(c, pattern, peaks, &lens, 2.0) {
            if i.is_multiple_of(5)
                && let Some(dir_cam) = lens.unproject(Point2::new(p[0], p[1]))
                && let Some(ray) = UnitRay::try_new(origin, c.ray_to_world(dir_cam))
            {
                rays[i].push(ray);
            }
        }
    }
    let matched_views = cams.iter().flatten().count();
    let min_angle =
        aequitas::systems::si::quantities::Angle::from_unit::<Degree>(cfg.min_baseline_deg);
    let inlier_mm = cfg.check_inlier_threshold.in_unit::<Millimeter>();
    let mut errors = Vec::new();
    for (p, obs) in pattern.iter().zip(rays) {
        if let Some((q, used)) = intersect_rays(&obs, min_angle, inlier_mm, cfg.seed)
            && used.len() >= cfg.min_check_rays
        {
            errors.push((q - *p).norm());
        }
    }
    errors.sort_by(f64::total_cmp);
    Ok(RigCalibration {
        lens,
        matched_views,
        check_errors: errors
            .into_iter()
            .map(Length::from_unit::<Millimeter>)
            .collect(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn curved_rig_migrated_recovers_calibration_and_holdout_errors() {
        let lens = SimpleRadial::try_new(1100.0, 600.0, 800.0, 0.03).unwrap();
        let cfg = CurvedDotRigConfig::default();
        let r_cyl = cfg.radius.in_unit::<Millimeter>();
        let points: Vec<Vector3<f64>> = (-6..=6)
            .flat_map(|x| {
                (-5..=5).map(move |y| {
                    let u = f64::from(x) * 8.0;
                    Vector3::new(
                        u,
                        f64::from(y) * 6.0,
                        (r_cyl * r_cyl - u * u).sqrt() - r_cyl,
                    )
                })
            })
            .collect();
        let mut cameras: Vec<_> = (-4..=4)
            .map(|i| {
                let r =
                    FixedMatrix::from_euler_xyz(core::f64::consts::PI, f64::from(i) * 0.104, 0.1);
                Some(CameraPose::new(r, Vector3::new(5.0, 2.0, 265.0)))
            })
            .collect();
        let peaks: Vec<_> = cameras
            .iter()
            .flatten()
            .map(|c| {
                points
                    .iter()
                    .map(|&p| {
                        let q = lens.project(c.transform_point(p)).unwrap();
                        [q.x, q.y]
                    })
                    .collect()
            })
            .collect();
        let init_lens = SimpleRadial { f: 1097.0, ..lens };
        let cal = calibrate_curved_rig(&points, &peaks, &mut cameras, init_lens, &cfg).unwrap();
        assert_eq!(cal.matched_views, 9);
        assert!((cal.lens.f - lens.f).abs() < 0.05);
        assert_eq!(cal.check_errors.len(), points.len().div_ceil(5));
        assert!(
            cal.check_errors
                .iter()
                .all(|e| e.in_unit::<Millimeter>() < 0.02)
        );
        // Invalid radius_px or lens parameters must return empty/Err safely.
        assert!(correspondences(&CameraPose::identity(), &points, &[], &lens, f64::NAN).is_empty());
        assert!(correspondences(&CameraPose::identity(), &points, &[], &lens, -2.0).is_empty());
        let bad_lens = SimpleRadial {
            f: f64::NAN,
            ..lens
        };
        let mut empty_cams: Vec<Option<CameraPose>> = Vec::new();
        assert!(calibrate_curved_rig(&points, &[], &mut empty_cams, bad_lens, &cfg).is_err());

        // Track-based curved-rig propagation grows 2 seed views into all 9 views.
        let mut sparse_cams: Vec<Option<CameraPose>> = vec![None; cameras.len()];
        sparse_cams[0] = cameras[0];
        sparse_cams[1] = cameras[1];
        // Build multi-view feature tracks on the cylindrical rig surface across all 9 views.
        let tracks: Vec<Vec<(usize, [f64; 2])>> = points
            .iter()
            .step_by(3)
            .map(|&p| {
                cameras
                    .iter()
                    .enumerate()
                    .filter_map(|(vi, cam_opt)| {
                        let c = cam_opt.as_ref()?;
                        let q = lens.project(c.transform_point(p))?;
                        Some((vi, [q.x, q.y]))
                    })
                    .collect()
            })
            .collect();
        let added =
            propagate_curved_rig(&points, &peaks, &mut sparse_cams, &tracks, &lens, &cfg).unwrap();
        assert_eq!(added, 7, "expected propagation to all 7 unseeded views");
        assert_eq!(sparse_cams.iter().flatten().count(), 9);
    }
}
