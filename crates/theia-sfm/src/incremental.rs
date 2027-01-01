//! Incremental Structure-from-Motion pipeline over `theia-calib` and `theia-sfm::ba`.

use crate::ba::{BaObservation, BundleAdjuster, SchurSolver};
use leto::{Point2, Vector2, Vector3};
use theia_calib::{
    Essential8PtSolver, find_homography_ransac, recover_pose_from_essential, resect,
    triangulate_multiview, triangulate_two_view,
};
use theia_core::{
    CameraModel, CameraPose, HuberLoss, Msac, RansacConfig, Result, TheiaError, run_ransac,
};

/// Reconstructed sparse `SfM` scene with registered cameras, 3-D points, and observations.
#[derive(Clone, Debug)]
pub struct SparseScene {
    /// Optional registered pose per view index.
    pub poses: Vec<Option<CameraPose>>,
    /// Triangulated 3-D landmark positions.
    pub points: Vec<Vector3<f64>>,
    /// Image observations referencing registered cameras and points.
    pub observations: Vec<BaObservation>,
}

/// Initialize a two-view `SfM` seed from matched pixel coordinates via Essential RANSAC.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if Essential estimation or cheirality fails.
pub fn initialize_two_view<C: CameraModel<f64>>(
    cam: &C,
    n_views: usize,
    view_a: usize,
    view_b: usize,
    pts_a_px: &[Vector2<f64>],
    pts_b_px: &[Vector2<f64>],
    seed: u64,
) -> Result<SparseScene> {
    if view_a >= n_views || view_b >= n_views || view_a == view_b {
        return Err(TheiaError::Numerical("invalid seed view indices"));
    }
    if pts_a_px.len() < 8 || pts_a_px.len() != pts_b_px.len() {
        return Err(TheiaError::InsufficientSamples {
            required: 8,
            available: pts_a_px.len().min(pts_b_px.len()),
        });
    }
    let to_norm = |pts: &[Vector2<f64>]| -> Option<Vec<Vector2<f64>>> {
        pts.iter()
            .map(|p| {
                let r = cam.unproject(Point2::new(p.x, p.y))?;
                (r.z > 1e-6).then_some(Vector2::new(r.x / r.z, r.y / r.z))
            })
            .collect()
    };
    let x1 = to_norm(pts_a_px).ok_or(TheiaError::Numerical("unproject view A failed"))?;
    let x2 = to_norm(pts_b_px).ok_or(TheiaError::Numerical("unproject view B failed"))?;
    let (fx, fy) = cam.focal_lengths();
    let thr_norm = 2.0 / (0.5 * (fx + fy));
    let res = run_ransac::<_, Msac>(
        &Essential8PtSolver { x1: &x1, x2: &x2 },
        RansacConfig {
            threshold: thr_norm,
            seed,
            ..RansacConfig::default()
        },
    )?;
    let in1: Vec<_> = res.inliers.iter().map(|&i| x1[i]).collect();
    let in2: Vec<_> = res.inliers.iter().map(|&i| x2[i]).collect();
    let (pose_b, _) = recover_pose_from_essential(&res.model, &in1, &in2)
        .ok_or(TheiaError::Numerical("Essential pose recovery failed"))?;
    let pose_a = CameraPose::identity();
    let mut poses = vec![None; n_views];
    poses[view_a] = Some(pose_a);
    poses[view_b] = Some(pose_b);
    let mut points = Vec::new();
    let mut observations = Vec::new();
    for idx in res.inliers {
        if let Some(pw) = triangulate_two_view(&pose_a, x1[idx], &pose_b, x2[idx])
            && pose_a.transform_point(pw).z > 0.0
            && pose_b.transform_point(pw).z > 0.0
        {
            let pi = points.len();
            points.push(pw);
            observations.push(BaObservation {
                camera_idx: view_a,
                point_idx: pi,
                uv: pts_a_px[idx],
            });
            observations.push(BaObservation {
                camera_idx: view_b,
                point_idx: pi,
                uv: pts_b_px[idx],
            });
        }
    }
    Ok(SparseScene {
        poses,
        points,
        observations,
    })
}

/// Register an additional camera view against existing triangulated 3-D points.
///
/// Returns the registered pose and inlier count, or `None` if registration fails.
#[must_use]
pub fn register_view<C: CameraModel<f64>>(
    cam: &C,
    world_pts: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
    threshold_px: f64,
    seed: u64,
) -> Option<(CameraPose, Vec<usize>)> {
    let (pose, inliers, _) = resect(cam, world_pts, pixels, threshold_px, seed)?;
    Some((pose, inliers))
}

/// Refine all registered cameras and 3-D points in a [`SparseScene`] using solver `S`.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if BA fails.
pub fn refine_scene<C: CameraModel<f64>, S: SchurSolver>(
    cam: &C,
    scene: &mut SparseScene,
    solver: S,
    max_iter: usize,
) -> Result<(f64, f64)> {
    let mut fixed = vec![false; scene.poses.len()];
    if let Some(first_reg) = scene.poses.iter().position(Option::is_some) {
        fixed[first_reg] = true;
    }
    refine_scene_with_fixed_cameras(cam, scene, &fixed, solver, max_iter)
}

/// Refine registered cameras and 3-D points in a [`SparseScene`] while holding cameras marked
/// `true` in `fixed_views` (indexed in the original `scene.poses` view space) exactly pinned.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if `fixed_views.len() != scene.poses.len()` or BA fails.
pub fn refine_scene_with_fixed_cameras<C: CameraModel<f64>, S: SchurSolver>(
    cam: &C,
    scene: &mut SparseScene,
    fixed_views: &[bool],
    solver: S,
    max_iter: usize,
) -> Result<(f64, f64)> {
    if fixed_views.len() != scene.poses.len() {
        return Err(TheiaError::Numerical("fixed_views/poses length mismatch"));
    }
    let mut cam_map = Vec::new();
    let mut dense_poses = Vec::new();
    let mut dense_fixed = Vec::new();
    let mut remap = vec![usize::MAX; scene.poses.len()];
    for (i, slot) in scene.poses.iter().enumerate() {
        if let Some(p) = slot {
            remap[i] = dense_poses.len();
            dense_poses.push(*p);
            dense_fixed.push(fixed_views[i]);
            cam_map.push(i);
        }
    }
    let dense_obs: Vec<BaObservation> = scene
        .observations
        .iter()
        .filter_map(|o| {
            let ci = *remap.get(o.camera_idx)?;
            (ci != usize::MAX && o.point_idx < scene.points.len()).then_some(BaObservation {
                camera_idx: ci,
                point_idx: o.point_idx,
                uv: o.uv,
            })
        })
        .collect();
    let report = BundleAdjuster::new(HuberLoss { delta: 3.0 }, solver, max_iter)
        .optimize_with_fixed_cameras(
            cam,
            &mut dense_poses,
            &mut scene.points,
            &dense_obs,
            &dense_fixed,
        )?;
    for (ci, &orig) in cam_map.iter().enumerate() {
        scene.poses[orig] = Some(dense_poses[ci]);
    }
    Ok((report.initial_rms_px, report.final_rms_px))
}

/// Configuration for the unified [`run_incremental_sfm`] pipeline (supports both marker-free
/// self-calibrating reconstruction and anchored metric reconstruction).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IncrementalSfmConfig {
    /// Pixel reprojection inlier threshold during triangulation and view resection.
    pub reproj_threshold_px: f64,
    /// Minimum shared tracks required to attempt a two-view seed pair.
    pub min_init_inliers: usize,
    /// Minimum 2-D/3-D inliers required to accept a resected view.
    pub min_resect_inliers: usize,
    /// Minimum median triangulation parallax (degrees) for the seed pair.
    pub min_parallax_deg: f64,
    /// Run intermediate Schur BA every `ba_interval` newly registered views.
    pub ba_interval: usize,
    /// Jointly optimize shared camera focal/distortion parameters during BA.
    pub optimize_intrinsics: bool,
    /// When `optimize_intrinsics` is enabled, also optimize principal point `(cx, cy)`.
    pub optimize_principal_point: bool,
    /// Maximum Levenberg–Marquardt iterations per BA pass.
    pub max_ba_iters: usize,
    /// Deterministic PRNG seed (`tyche-core`).
    pub seed: u64,
}

impl Default for IncrementalSfmConfig {
    fn default() -> Self {
        Self {
            reproj_threshold_px: 3.0,
            min_init_inliers: 16,
            min_resect_inliers: 10,
            min_parallax_deg: 2.0,
            ba_interval: 2,
            optimize_intrinsics: true,
            optimize_principal_point: false,
            max_ba_iters: 20,
            seed: 0x5448_4549_4153_464D,
        }
    }
}

/// Summary report emitted by [`run_incremental_sfm`].
#[derive(Clone, Debug)]
pub struct IncrementalSfmReport<C> {
    /// Number of registered camera views.
    pub registered_views: usize,
    /// Number of triangulated 3-D landmarks retained after outlier pruning.
    pub num_points: usize,
    /// Seed pair `(view_a, view_b)` when bootstrapped marker-free (`None` if anchored).
    pub initial_pair: Option<(usize, usize)>,
    /// Final reprojection RMS error in pixels.
    pub final_rms_px: f64,
    /// Refined camera model (equals `init_cam` when `optimize_intrinsics` is `false`).
    pub refined_camera: C,
}

fn triangulate_all_tracks<C: CameraModel<f64>>(
    cam: &C,
    tracks: &[Vec<(usize, [f64; 2])>],
    poses: &[Option<CameraPose>],
    max_reproj_px: f64,
) -> Vec<Option<Vector3<f64>>> {
    let mut points = vec![None; tracks.len()];
    for (ti, track) in tracks.iter().enumerate() {
        let mut c_poses = Vec::new();
        let mut n_rays = Vec::new();
        let mut uvs = Vec::new();
        for &(vi, uv) in track {
            if let Some(p) = poses.get(vi).copied().flatten()
                && let Some(r) = cam.unproject(Point2::new(uv[0], uv[1]))
                && r.z > 1e-6
            {
                c_poses.push(p);
                n_rays.push(Vector2::new(r.x / r.z, r.y / r.z));
                uvs.push(uv);
            }
        }
        if c_poses.len() < 2 {
            continue;
        }
        if let Some(pw) = triangulate_multiview(&c_poses, &n_rays)
            && pw.iter().all(|v| v.is_finite())
        {
            let ok = c_poses.iter().zip(&uvs).all(|(p, uv)| {
                let pc = p.transform_point(pw);
                pc.z > 1e-3
                    && cam
                        .project(pc)
                        .is_some_and(|q| (q.x - uv[0]).hypot(q.y - uv[1]) <= max_reproj_px)
            });
            if ok {
                points[ti] = Some(pw);
            }
        }
    }
    points
}

fn pack_sparse_scene(
    poses: &[Option<CameraPose>],
    points: &[Option<Vector3<f64>>],
    tracks: &[Vec<(usize, [f64; 2])>],
) -> SparseScene {
    let mut dense_pts = Vec::new();
    let mut obs = Vec::new();
    for (ti, track) in tracks.iter().enumerate() {
        let Some(pt) = points[ti] else { continue };
        let pidx = dense_pts.len();
        let mut t_obs = Vec::new();
        for &(vi, uv) in track {
            if poses.get(vi).copied().flatten().is_some() {
                t_obs.push(BaObservation {
                    camera_idx: vi,
                    point_idx: pidx,
                    uv: Vector2::new(uv[0], uv[1]),
                });
            }
        }
        if t_obs.len() >= 2 {
            dense_pts.push(pt);
            obs.extend(t_obs);
        }
    }
    SparseScene {
        poses: poses.to_vec(),
        points: dense_pts,
        observations: obs,
    }
}

fn run_scene_ba<C: CameraModel<f64>, S: SchurSolver + Copy>(
    cam: &mut C,
    scene: &mut SparseScene,
    fixed_views: &[bool],
    solver: S,
    cfg: &IncrementalSfmConfig,
) -> Option<f64> {
    let mut cam_map = Vec::new();
    let mut dense_poses = Vec::new();
    let mut dense_fixed = Vec::new();
    let mut remap = vec![usize::MAX; scene.poses.len()];
    for (i, slot) in scene.poses.iter().enumerate() {
        if let Some(p) = slot {
            remap[i] = dense_poses.len();
            dense_poses.push(*p);
            dense_fixed.push(fixed_views[i]);
            cam_map.push(i);
        }
    }
    if dense_poses.len() < 2 || scene.points.len() < 6 {
        return None;
    }
    let dense_obs: Vec<BaObservation> = scene
        .observations
        .iter()
        .filter_map(|o| {
            let ci = *remap.get(o.camera_idx)?;
            (ci != usize::MAX && o.point_idx < scene.points.len()).then_some(BaObservation {
                camera_idx: ci,
                point_idx: o.point_idx,
                uv: o.uv,
            })
        })
        .collect();
    if dense_obs.len() < 12 {
        return None;
    }
    let ba = BundleAdjuster::new(
        HuberLoss {
            delta: cfg.reproj_threshold_px.max(1.0),
        },
        solver,
        cfg.max_ba_iters,
    );
    let rep = if cfg.optimize_intrinsics {
        let mut mask = [true; 9];
        // Pin principal point (indices 1,2 for 4-param models; 2,3 for 8/9-param models) if requested.
        if !cfg.optimize_principal_point {
            match C::NUM_PARAMS {
                4 => {
                    mask[1] = false;
                    mask[2] = false;
                }
                8 | 9 => {
                    mask[2] = false;
                    mask[3] = false;
                }
                _ => {}
            }
        }
        ba.optimize_shared_intrinsics_masked(
            cam,
            &mut dense_poses,
            &mut scene.points,
            &dense_obs,
            &dense_fixed,
            &mask[..C::NUM_PARAMS],
        )
        .ok()?
    } else {
        ba.optimize_with_fixed_cameras(
            cam,
            &mut dense_poses,
            &mut scene.points,
            &dense_obs,
            &dense_fixed,
        )
        .ok()?
    };
    for (ci, &orig) in cam_map.iter().enumerate() {
        scene.poses[orig] = Some(dense_poses[ci]);
    }
    Some(rep.final_rms_px)
}

type SeedPair = (usize, usize, Vec<Vector2<f64>>, Vec<Vector2<f64>>);
type ScoredSeedPair = (f64, usize, usize, Vec<Vector2<f64>>, Vec<Vector2<f64>>);
type ResectCandidate = (usize, Vec<Vector3<f64>>, Vec<Vector2<f64>>);

fn select_initial_pair<C: CameraModel<f64>>(
    cam: &C,
    tracks: &[Vec<(usize, [f64; 2])>],
    num_views: usize,
    cfg: &IncrementalSfmConfig,
) -> Option<SeedPair> {
    // Score candidate pairs by shared track count, then prefer non-planar pairs with good parallax.
    let mut pair_pts =
        std::collections::BTreeMap::<(usize, usize), (Vec<Vector2<f64>>, Vec<Vector2<f64>>)>::new();
    for track in tracks {
        for i in 0..track.len() {
            let (va, ua) = track[i];
            for &(vb, ub) in &track[i + 1..] {
                if va == vb || va >= num_views || vb >= num_views {
                    continue;
                }
                let (key, pa, pb) = if va < vb {
                    ((va, vb), ua, ub)
                } else {
                    ((vb, va), ub, ua)
                };
                let entry = pair_pts.entry(key).or_default();
                entry.0.push(Vector2::new(pa[0], pa[1]));
                entry.1.push(Vector2::new(pb[0], pb[1]));
            }
        }
    }
    let mut candidates: Vec<_> = pair_pts
        .into_iter()
        .filter(|(_, (a, _))| a.len() >= cfg.min_init_inliers.max(8))
        .collect();
    candidates.sort_by_key(|(_, (a, _))| std::cmp::Reverse(a.len()));
    candidates.truncate(16);

    let mut best: Option<ScoredSeedPair> = None;
    for ((va, vb), (pa, pb)) in candidates {
        let h_inliers =
            find_homography_ransac(&pa, &pb, cfg.reproj_threshold_px, cfg.seed ^ (va as u64))
                .map_or(0, |(_, inl)| inl.len());
        let h_ratio = h_inliers as f64 / pa.len().max(1) as f64;
        // Try Essential pose recovery to measure actual median triangulation angle.
        let Ok(seed_scene) = initialize_two_view(cam, num_views, va, vb, &pa, &pb, cfg.seed) else {
            continue;
        };
        let (Some(p0), Some(p1)) = (seed_scene.poses[va], seed_scene.poses[vb]) else {
            continue;
        };
        let (c0, c1) = (p0.center(), p1.center());
        let mut angles: Vec<f64> = seed_scene
            .points
            .iter()
            .map(|&pw| (pw - c0).angle(pw - c1).to_degrees())
            .filter(|a| a.is_finite())
            .collect();
        if angles.len() < 8 {
            continue;
        }
        angles.sort_by(f64::total_cmp);
        let med_deg = angles[angles.len() / 2];
        if med_deg < cfg.min_parallax_deg {
            continue;
        }
        let score =
            (seed_scene.points.len() as f64) * (1.2 - h_ratio.min(0.95)) * med_deg.min(30.0);
        if best.as_ref().is_none_or(|b| score > b.0) {
            best = Some((score, va, vb, pa, pb));
        }
    }
    best.map(|(_, va, vb, pa, pb)| (va, vb, pa, pb))
}

/// Run a unified incremental `SfM` pipeline supporting both marker-free self-calibrating
/// reconstruction (`fixed_anchors` with `< 2` poses) and metric anchored reconstruction
/// (`fixed_anchors` with `>= 2` pinned poses).
///
/// # Errors
/// Returns [`TheiaError::InsufficientSamples`] or [`TheiaError::Numerical`] if fewer than two
/// views can be initialized.
#[allow(clippy::too_many_lines)]
pub fn run_incremental_sfm<C: CameraModel<f64>, S: SchurSolver + Copy>(
    init_cam: C,
    tracks: &[Vec<(usize, [f64; 2])>],
    num_views: usize,
    fixed_anchors: &[Option<CameraPose>],
    solver: S,
    cfg: IncrementalSfmConfig,
) -> Result<(SparseScene, IncrementalSfmReport<C>)> {
    if num_views < 2 || fixed_anchors.len() != num_views {
        return Err(TheiaError::Numerical(
            "invalid num_views or fixed_anchors length",
        ));
    }
    let mut cam = init_cam;
    let anchor_count = fixed_anchors.iter().flatten().count();
    let mut poses = vec![None; num_views];
    let mut fixed_views = vec![false; num_views];
    let initial_pair;

    if anchor_count >= 2 {
        for (i, a) in fixed_anchors.iter().enumerate() {
            if let Some(p) = a {
                poses[i] = Some(*p);
                fixed_views[i] = true;
            }
        }
        initial_pair = None;
    } else {
        let (va, vb, pa, pb) = select_initial_pair(&cam, tracks, num_views, &cfg).ok_or(
            TheiaError::Numerical("failed to find valid non-degenerate seed pair"),
        )?;
        let seed_scene = initialize_two_view(&cam, num_views, va, vb, &pa, &pb, cfg.seed)?;
        poses[va] = seed_scene.poses[va];
        poses[vb] = seed_scene.poses[vb];
        fixed_views[va] = true;
        initial_pair = Some((va, vb));
    }

    let mut points = triangulate_all_tracks(&cam, tracks, &poses, cfg.reproj_threshold_px * 1.5);
    let mut failed = vec![false; num_views];
    let mut since_ba = 0usize;
    let mut last_rms = 0.0_f64;

    for _round in 0..num_views {
        let mut best: Option<ResectCandidate> = None;
        for (vi, slot) in poses.iter().enumerate() {
            if slot.is_some() || failed[vi] {
                continue;
            }
            let mut w_pts = Vec::new();
            let mut i_pts = Vec::new();
            for (ti, track) in tracks.iter().enumerate() {
                if let Some(pw) = points[ti]
                    && let Some(&(_, uv)) = track.iter().find(|&&(v, _)| v == vi)
                {
                    w_pts.push(pw);
                    i_pts.push(Vector2::new(uv[0], uv[1]));
                }
            }
            if w_pts.len() >= cfg.min_resect_inliers
                && best.as_ref().is_none_or(|b| w_pts.len() > b.1.len())
            {
                best = Some((vi, w_pts, i_pts));
            }
        }
        let Some((vi, w_pts, i_pts)) = best else {
            break;
        };
        if let Some((pose, inliers)) = register_view(
            &cam,
            &w_pts,
            &i_pts,
            cfg.reproj_threshold_px,
            cfg.seed ^ vi as u64,
        ) && inliers.len() >= cfg.min_resect_inliers
        {
            poses[vi] = Some(pose);
            points = triangulate_all_tracks(&cam, tracks, &poses, cfg.reproj_threshold_px * 1.5);
            since_ba += 1;
            if cfg.ba_interval > 0 && since_ba >= cfg.ba_interval {
                let mut scene = pack_sparse_scene(&poses, &points, tracks);
                if let Some(rms) = run_scene_ba(&mut cam, &mut scene, &fixed_views, solver, &cfg) {
                    poses = scene.poses;
                    last_rms = rms;
                    points =
                        triangulate_all_tracks(&cam, tracks, &poses, cfg.reproj_threshold_px * 1.5);
                }
                since_ba = 0;
            }
        } else {
            failed[vi] = true;
        }
    }

    // Final global bundle adjustment + outlier re-triangulation pass.
    let mut final_scene = pack_sparse_scene(&poses, &points, tracks);
    if let Some(rms) = run_scene_ba(&mut cam, &mut final_scene, &fixed_views, solver, &cfg) {
        poses = final_scene.poses;
        points = triangulate_all_tracks(&cam, tracks, &poses, cfg.reproj_threshold_px * 1.5);
        final_scene = pack_sparse_scene(&poses, &points, tracks);
        last_rms =
            run_scene_ba(&mut cam, &mut final_scene, &fixed_views, solver, &cfg).unwrap_or(rms);
    }

    let registered_views = final_scene.poses.iter().flatten().count();
    let num_points = final_scene.points.len();
    Ok((
        final_scene,
        IncrementalSfmReport {
            registered_views,
            num_points,
            initial_pair,
            final_rms_px: last_rms,
            refined_camera: cam,
        },
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::ba::DenseCholesky;
    use theia_core::{Pinhole, so3_exp};

    #[test]
    fn incremental_sfm_initialize_register_and_refine() {
        let cam = Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
        let poses_gt = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.02, -0.18, 0.01)),
                Vector3::new(0.8, -0.05, 0.1),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.02, 0.15, -0.01)),
                Vector3::new(-0.7, 0.04, 0.08),
            ),
        ];
        let world_gt = [
            Vector3::new(-1.0, -0.8, 4.0),
            Vector3::new(1.1, -0.7, 4.5),
            Vector3::new(-0.9, 0.9, 5.0),
            Vector3::new(1.0, 0.85, 4.2),
            Vector3::new(0.1, 0.2, 6.0),
            Vector3::new(-0.4, 0.3, 3.8),
            Vector3::new(0.5, -0.5, 5.5),
            Vector3::new(0.2, 0.7, 4.7),
            Vector3::new(-0.7, -0.1, 5.2),
            Vector3::new(0.6, 0.1, 4.4),
        ];
        let proj = |p: &CameraPose, w: Vector3<f64>| {
            let uv = cam.project(p.transform_point(w)).unwrap();
            Vector2::new(uv.x, uv.y)
        };
        let pa: Vec<_> = world_gt.iter().map(|&w| proj(&poses_gt[0], w)).collect();
        let pb: Vec<_> = world_gt.iter().map(|&w| proj(&poses_gt[1], w)).collect();
        let mut scene = initialize_two_view(&cam, 3, 0, 1, &pa, &pb, 42).unwrap();
        assert!(scene.points.len() >= 8);
        let pc: Vec<_> = scene
            .points
            .iter()
            .map(|&w| proj(&poses_gt[2], w))
            .collect();
        let (_pose_c, inliers) = register_view(&cam, &scene.points, &pc, 2.0, 42).unwrap();
        assert!(inliers.len() >= 6);
        let (_init_rms, final_rms) = refine_scene(&cam, &mut scene, DenseCholesky, 15).unwrap();
        assert!(final_rms < 1e-3, "final_rms={final_rms}");
    }

    #[test]
    fn marker_free_incremental_sfm_self_calibrates_10_view_orbit() {
        use theia_core::SimpleRadial;
        let gt_cam = SimpleRadial::try_new(1000.0, 512.0, 384.0, -0.04).unwrap();
        let n_views = 10usize;
        let target = Vector3::new(0.0, 0.0, 5.0);
        let gt_poses: Vec<CameraPose> = (0..n_views)
            .map(|i| {
                let yaw = -0.35 + 0.70 * (i as f64) / ((n_views - 1) as f64);
                let elev = if i % 2 == 0 { -0.15 } else { 0.15 };
                let r = so3_exp(Vector3::new(elev * 0.25, yaw, 0.0));
                let pos = Vector3::new(2.2 * yaw.sin() * 2.3, elev, 5.0 - 5.0 * yaw.cos());
                CameraPose::new(r, -(r * pos))
            })
            .collect();
        let mut world = Vec::new();
        for ix in -2_i32..=2 {
            for iy in -2_i32..=2 {
                let z = target.z + 0.45 * f64::from((ix * 5 + iy * 3).rem_euclid(5)) - 0.9;
                world.push(Vector3::new(f64::from(ix) * 0.55, f64::from(iy) * 0.45, z));
            }
        }
        let tracks: Vec<Vec<(usize, [f64; 2])>> = world
            .iter()
            .filter_map(|&pw| {
                let obs: Vec<_> = gt_poses
                    .iter()
                    .enumerate()
                    .filter_map(|(vi, p)| {
                        let uv = gt_cam.project(p.transform_point(pw))?;
                        Some((vi, [uv.x, uv.y]))
                    })
                    .collect();
                (obs.len() >= 4).then_some(obs)
            })
            .collect();

        // Start with +10% wrong focal length and zero distortion, ZERO marker anchors.
        let init_cam = SimpleRadial::try_new(1100.0, 512.0, 384.0, 0.0).unwrap();
        let anchors = vec![None; n_views];
        let cfg = IncrementalSfmConfig {
            optimize_intrinsics: true,
            optimize_principal_point: false,
            min_init_inliers: 12,
            min_resect_inliers: 8,
            ..IncrementalSfmConfig::default()
        };
        let (scene, rep) =
            run_incremental_sfm(init_cam, &tracks, n_views, &anchors, DenseCholesky, cfg).unwrap();
        assert_eq!(
            rep.registered_views, n_views,
            "registered={}",
            rep.registered_views
        );
        assert!(rep.initial_pair.is_some());
        assert!(rep.num_points >= 20, "pts={}", rep.num_points);
        assert!(rep.final_rms_px < 0.1, "final_rms={}", rep.final_rms_px);
        assert!(
            (rep.refined_camera.f - 1000.0).abs() < 20.0,
            "expected f~1000, got {}",
            rep.refined_camera.f
        );
        assert_eq!(scene.poses.len(), n_views);
    }
}
