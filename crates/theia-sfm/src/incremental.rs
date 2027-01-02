//! Incremental Structure-from-Motion pipeline over `theia-calib` and `theia-sfm::ba`.

use crate::ba::{BaObservation, BundleAdjuster, IntrinsicPrior, SchurSolver};
use leto::{Point2, Vector2, Vector3};
use theia_calib::{
    BearingObservation, CombinatorialConfig, Essential5PtSolver, Essential8PtSolver, UnitRay,
    find_homography_ransac, recover_pose_from_essential, resect, triangulate_multiview,
    triangulate_rays_posterior, triangulate_two_view,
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

struct SeedViewPair<'a> {
    view_a: usize,
    view_b: usize,
    pts_a_px: &'a [Vector2<f64>],
    pts_b_px: &'a [Vector2<f64>],
    x1: &'a [Vector2<f64>],
    x2: &'a [Vector2<f64>],
}

fn triangulate_essential_seed<C: CameraModel<f64>>(
    cam: &C,
    pair: &SeedViewPair<'_>,
    res: &theia_core::RansacResult<leto::FixedMatrix<f64, 3, 3>>,
) -> Option<(CameraPose, Vec<Vector3<f64>>, Vec<BaObservation>)> {
    let in1: Vec<_> = res.inliers.iter().map(|&i| pair.x1[i]).collect();
    let in2: Vec<_> = res.inliers.iter().map(|&i| pair.x2[i]).collect();
    let (pose_b, _) = recover_pose_from_essential(&res.model, &in1, &in2)?;
    let pose_a = CameraPose::identity();
    let mut points = Vec::new();
    let mut observations = Vec::new();
    for &idx in &res.inliers {
        if let Some(pw) = triangulate_two_view(&pose_a, pair.x1[idx], &pose_b, pair.x2[idx])
            && pw.iter().all(|v| v.is_finite())
        {
            let pa = pose_a.transform_point(pw);
            let pb = pose_b.transform_point(pw);
            if pa.z > 1e-3
                && pb.z > 1e-3
                && let (Some(ua), Some(ub)) = (cam.project(pa), cam.project(pb))
                && (ua.x - pair.pts_a_px[idx].x).hypot(ua.y - pair.pts_a_px[idx].y) <= 4.0
                && (ub.x - pair.pts_b_px[idx].x).hypot(ub.y - pair.pts_b_px[idx].y) <= 4.0
            {
                let pi = points.len();
                points.push(pw);
                observations.push(BaObservation {
                    camera_idx: pair.view_a,
                    point_idx: pi,
                    uv: pair.pts_a_px[idx],
                });
                observations.push(BaObservation {
                    camera_idx: pair.view_b,
                    point_idx: pi,
                    uv: pair.pts_b_px[idx],
                });
            }
        }
    }
    (!points.is_empty()).then_some((pose_b, points, observations))
}

/// Initialize a two-view `SfM` seed from matched pixel coordinates via Essential RANSAC.
///
/// Uses Nistér 5-point MSAC (robust on planar architectural facades) with 8-point fallback,
/// selecting whichever hypothesis maximizes cheirality-consistent triangulated inliers.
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
    let pair = SeedViewPair {
        view_a,
        view_b,
        pts_a_px,
        pts_b_px,
        x1: &x1,
        x2: &x2,
    };

    let cand5 = run_ransac::<_, Msac>(
        &Essential5PtSolver { x1: &x1, x2: &x2 },
        RansacConfig {
            threshold: thr_norm,
            max_iterations: 128,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok()
    .and_then(|res| triangulate_essential_seed(cam, &pair, &res));

    // Only pay for the 8-point fallback when 5-point fails or finds too few cheirality inliers.
    let best_cand = if cand5.as_ref().is_some_and(|c| c.1.len() >= 24) {
        cand5
    } else {
        let cand8 = run_ransac::<_, Msac>(
            &Essential8PtSolver { x1: &x1, x2: &x2 },
            RansacConfig {
                threshold: thr_norm,
                seed: seed ^ 0x8E55_E71A,
                ..RansacConfig::default()
            },
        )
        .ok()
        .and_then(|res| triangulate_essential_seed(cam, &pair, &res));
        match (cand5, cand8) {
            (Some(c5), Some(c8)) => Some(if c5.1.len() >= c8.1.len() { c5 } else { c8 }),
            (Some(c5), None) => Some(c5),
            (None, Some(c8)) => Some(c8),
            (None, None) => None,
        }
    };

    let (pose_b, points, observations) =
        best_cand.ok_or(TheiaError::Numerical("Essential pose recovery failed"))?;

    let mut poses = vec![None; n_views];
    poses[view_a] = Some(CameraPose::identity());
    poses[view_b] = Some(pose_b);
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
    /// Relative 1-sigma Gaussian prior around initial focal length during intrinsic BA.
    pub focal_prior_sigma_rel: f64,
    /// Hard relative bounds `(min_rel, max_rel)` around initial focal length during intrinsic BA.
    pub focal_bounds_rel: (f64, f64),
    /// Defer intrinsic optimization until `registered_views >= min_views_for_intrinsics.min(num_views)`.
    pub min_views_for_intrinsics: usize,
    /// Fall back to combinatorial bearing-ray posterior triangulation when DLT fails on `>= 3` views.
    pub use_posterior_triangulation_fallback: bool,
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
            focal_prior_sigma_rel: 0.35,
            focal_bounds_rel: (0.5, 2.0),
            min_views_for_intrinsics: 4,
            use_posterior_triangulation_fallback: true,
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

fn has_min_parallax(
    poses: &[CameraPose],
    pw: Vector3<f64>,
    min_cos: f64,
    dirs: &mut Vec<Vector3<f64>>,
) -> bool {
    dirs.clear();
    for p in poses {
        let v = pw - p.center();
        let len = v.norm();
        if !len.is_finite() || len < 1e-9 {
            return false;
        }
        dirs.push(v * (1.0 / len));
    }
    let n = dirs.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let d = dirs[i].dot(dirs[j]);
            if d.is_finite() && d <= min_cos {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug)]
struct TriangulationParams {
    max_reproj_px: f64,
    min_parallax_deg: f64,
    use_posterior_fallback: bool,
    seed: u64,
}

#[derive(Default)]
struct TrackScratch {
    c_poses: Vec<CameraPose>,
    n_rays: Vec<Vector2<f64>>,
    uvs: Vec<[f64; 2]>,
    dirs: Vec<Vector3<f64>>,
    bearing_obs: Vec<BearingObservation>,
}

fn rescue_track_posterior<C: CameraModel<f64>>(
    cam: &C,
    params: TriangulationParams,
    track_idx: usize,
    scratch: &mut TrackScratch,
) -> Option<Vector3<f64>> {
    let min_cos = params.min_parallax_deg.to_radians().cos();
    let min_sin = params.min_parallax_deg.to_radians().sin().clamp(1e-3, 0.05);
    let (fx, fy) = cam.focal_lengths();
    let f_avg = (0.5 * (fx + fy)).max(1.0);
    let sigma_bearing_rad = (params.max_reproj_px / f_avg).clamp(1e-5, 0.1);
    scratch.bearing_obs.clear();
    for k in 0..scratch.c_poses.len() {
        let dir_w = scratch.c_poses[k].ray_to_world(Vector3::new(
            scratch.n_rays[k].x,
            scratch.n_rays[k].y,
            1.0,
        ));
        if let Some(ray) = UnitRay::try_new(scratch.c_poses[k].center(), dir_w) {
            scratch.bearing_obs.push(BearingObservation {
                ray,
                angular_sigma_rad: sigma_bearing_rad,
            });
        }
    }
    if scratch.bearing_obs.len() < 3 {
        return None;
    }
    let post_cfg = CombinatorialConfig {
        max_subsets: 64,
        min_gdop_det: min_sin,
        seed: params.seed ^ track_idx as u64,
        ..CombinatorialConfig::default()
    };
    let post = triangulate_rays_posterior(&scratch.bearing_obs, post_cfg)?;
    let pw = post.map_estimate;
    if !pw.iter().all(|v| v.is_finite()) {
        return None;
    }
    let inlier_poses: Vec<CameraPose> = (0..scratch.c_poses.len())
        .filter_map(|k| {
            let pc = scratch.c_poses[k].transform_point(pw);
            (pc.z > 1e-3
                && cam.project(pc).is_some_and(|q| {
                    (q.x - scratch.uvs[k][0]).hypot(q.y - scratch.uvs[k][1]) <= params.max_reproj_px
                }))
            .then_some(scratch.c_poses[k])
        })
        .collect();
    (inlier_poses.len() >= 2 && has_min_parallax(&inlier_poses, pw, min_cos, &mut scratch.dirs))
        .then_some(pw)
}

/// Triangulate uninitialized tracks (and robustly prune outlier observations in multi-view tracks)
/// while preserving already-refined valid 3-D points.
fn triangulate_and_update_tracks<C: CameraModel<f64>>(
    cam: &C,
    tracks: &[Vec<(usize, [f64; 2])>],
    poses: &[Option<CameraPose>],
    points: &mut [Option<Vector3<f64>>],
    params: TriangulationParams,
) {
    let max_reproj_px = params.max_reproj_px;
    let min_cos = params.min_parallax_deg.to_radians().cos();
    let mut s = TrackScratch {
        c_poses: Vec::with_capacity(16),
        n_rays: Vec::with_capacity(16),
        uvs: Vec::with_capacity(16),
        dirs: Vec::with_capacity(16),
        bearing_obs: Vec::with_capacity(16),
    };

    for (ti, track) in tracks.iter().enumerate() {
        // Keep existing BA-refined point if it still projects cleanly in >= 2 registered views.
        if let Some(existing) = points[ti] {
            s.c_poses.clear();
            for &(vi, uv) in track {
                if let Some(p) = poses.get(vi).copied().flatten() {
                    let pc = p.transform_point(existing);
                    if pc.z > 1e-3
                        && cam
                            .project(pc)
                            .is_some_and(|q| (q.x - uv[0]).hypot(q.y - uv[1]) <= max_reproj_px)
                    {
                        s.c_poses.push(p);
                    }
                }
            }
            if s.c_poses.len() >= 2 && has_min_parallax(&s.c_poses, existing, min_cos, &mut s.dirs)
            {
                continue;
            }
            points[ti] = None;
        }

        s.c_poses.clear();
        s.n_rays.clear();
        s.uvs.clear();
        for &(vi, uv) in track {
            if let Some(p) = poses.get(vi).copied().flatten()
                && let Some(r) = cam.unproject(Point2::new(uv[0], uv[1]))
                && r.z > 1e-6
            {
                s.c_poses.push(p);
                s.n_rays.push(Vector2::new(r.x / r.z, r.y / r.z));
                s.uvs.push(uv);
            }
        }
        if s.c_poses.len() < 2 {
            continue;
        }
        // Try full-track triangulation; if a single bad view spoils a >=3-view track, drop the
        // worst outlier observation and re-triangulate the inlier subset.
        let mut active: Vec<usize> = (0..s.c_poses.len()).collect();
        for _attempt in 0..2 {
            let sub_p: Vec<CameraPose> = active.iter().map(|&k| s.c_poses[k]).collect();
            let sub_r: Vec<Vector2<f64>> = active.iter().map(|&k| s.n_rays[k]).collect();
            let Some(pw) = triangulate_multiview(&sub_p, &sub_r) else {
                break;
            };
            if !pw.iter().all(|v| v.is_finite()) {
                break;
            }
            let mut inliers = Vec::with_capacity(active.len());
            let mut inlier_poses = Vec::with_capacity(active.len());
            for &k in &active {
                let pc = s.c_poses[k].transform_point(pw);
                if pc.z > 1e-3
                    && cam.project(pc).is_some_and(|q| {
                        (q.x - s.uvs[k][0]).hypot(q.y - s.uvs[k][1]) <= max_reproj_px
                    })
                {
                    inliers.push(k);
                    inlier_poses.push(s.c_poses[k]);
                }
            }
            if inliers.len() == active.len()
                && has_min_parallax(&inlier_poses, pw, min_cos, &mut s.dirs)
            {
                points[ti] = Some(pw);
                break;
            }
            if inliers.len() >= 2 && inliers.len() < active.len() {
                active = inliers;
            } else {
                break;
            }
        }

        // Combinatorial BearingRayPairs posterior fallback for >= 3-view tracks spoiled by outliers.
        if points[ti].is_none() && params.use_posterior_fallback && s.c_poses.len() >= 3 {
            points[ti] = rescue_track_posterior(cam, params, ti, &mut s);
        }
    }
}

fn pack_sparse_scene_filtered<C: CameraModel<f64>>(
    cam: &C,
    poses: &[Option<CameraPose>],
    points: &[Option<Vector3<f64>>],
    tracks: &[Vec<(usize, [f64; 2])>],
    max_reproj_px: f64,
) -> (SparseScene, Vec<usize>) {
    let mut dense_pts = Vec::new();
    let mut track_map = Vec::new();
    let mut obs = Vec::new();
    let mut t_obs = Vec::with_capacity(16);
    for (ti, track) in tracks.iter().enumerate() {
        let Some(pt) = points[ti] else { continue };
        let pidx = dense_pts.len();
        t_obs.clear();
        for &(vi, uv) in track {
            if let Some(p) = poses.get(vi).copied().flatten() {
                let pc = p.transform_point(pt);
                if pc.z > 1e-3
                    && cam
                        .project(pc)
                        .is_some_and(|q| (q.x - uv[0]).hypot(q.y - uv[1]) <= max_reproj_px)
                {
                    t_obs.push(BaObservation {
                        camera_idx: vi,
                        point_idx: pidx,
                        uv: Vector2::new(uv[0], uv[1]),
                    });
                }
            }
        }
        if t_obs.len() >= 2 {
            dense_pts.push(pt);
            track_map.push(ti);
            obs.extend_from_slice(&t_obs);
        }
    }
    (
        SparseScene {
            poses: poses.to_vec(),
            points: dense_pts,
            observations: obs,
        },
        track_map,
    )
}

fn run_scene_ba<C: CameraModel<f64>, S: SchurSolver + Copy>(
    cam: &mut C,
    scene: &mut SparseScene,
    fixed_views: &[bool],
    solver: S,
    cfg: &IncrementalSfmConfig,
    focal_prior_px: f64,
) -> Option<f64> {
    let num_views = scene.poses.len();
    let mut cam_map = Vec::new();
    let mut dense_poses = Vec::new();
    let mut dense_fixed = Vec::new();
    let mut remap = vec![usize::MAX; num_views];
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
            if ci == usize::MAX || o.point_idx >= scene.points.len() {
                return None;
            }
            let pc = dense_poses[ci].transform_point(scene.points[o.point_idx]);
            (pc.z > 1e-3 && cam.project(pc).is_some()).then_some(BaObservation {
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
    let allow_intrinsics =
        cfg.optimize_intrinsics && dense_poses.len() >= cfg.min_views_for_intrinsics.min(num_views);
    let rep = if allow_intrinsics {
        let mut mask = [true; 9];
        // Pin exact principal point `(cx, cy)` indices defined by the camera model SSOT.
        if !cfg.optimize_principal_point {
            let [cx_idx, cy_idx] = C::PRINCIPAL_POINT_INDICES;
            if cx_idx < C::NUM_PARAMS {
                mask[cx_idx] = false;
            }
            if cy_idx < C::NUM_PARAMS {
                mask[cy_idx] = false;
            }
        }
        let prior = IntrinsicPrior {
            focal_prior: (focal_prior_px.is_finite() && focal_prior_px > 0.0)
                .then_some(focal_prior_px),
            focal_sigma_rel: cfg.focal_prior_sigma_rel,
            focal_bounds_rel: cfg.focal_bounds_rel,
            ..IntrinsicPrior::default()
        };
        ba.optimize_shared_intrinsics_with_prior(
            cam,
            &mut dense_poses,
            &mut scene.points,
            &dense_obs,
            &dense_fixed,
            &mask[..C::NUM_PARAMS],
            prior,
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

type SeedSelection = (usize, usize, SparseScene);
type ScoredSeedPair = (f64, usize, usize, SparseScene);
type ResectCandidate = (usize, Vec<Vector3<f64>>, Vec<Vector2<f64>>);

fn select_initial_pair<C: CameraModel<f64>>(
    cam: &C,
    tracks: &[Vec<(usize, [f64; 2])>],
    num_views: usize,
    cfg: &IncrementalSfmConfig,
) -> Option<SeedSelection> {
    // Score candidate pairs by shared track count AND baseline spread, then prefer non-planar
    // pairs with good triangulation parallax.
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
    let min_req = cfg.min_init_inliers.max(8);
    let mut all_valid: Vec<_> = pair_pts
        .into_iter()
        .filter(|(_, (a, _))| a.len() >= min_req)
        .collect();
    if all_valid.is_empty() {
        return None;
    }
    // Evaluate top-12 by overlap PLUS up to 10 wider-baseline pairs (by view gap * sqrt(overlap))
    // so sequential low-baseline image walks still find a well-conditioned seed pair.
    all_valid.sort_by_key(|(_, (a, _))| std::cmp::Reverse(a.len()));
    let mut candidates = Vec::with_capacity(22);
    let mut chosen = std::collections::BTreeSet::new();
    for item in all_valid.iter().take(12) {
        chosen.insert(item.0);
        candidates.push(item.clone());
    }
    let mut wide: Vec<_> = all_valid
        .into_iter()
        .filter(|(k, _)| !chosen.contains(k))
        .collect();
    wide.sort_by(|((a1, b1), (p1, _)), ((a2, b2), (p2, _))| {
        let s1 = ((b1 - a1) as f64) * (p1.len() as f64).sqrt();
        let s2 = ((b2 - a2) as f64) * (p2.len() as f64).sqrt();
        s2.total_cmp(&s1)
    });
    candidates.extend(wide.into_iter().take(10));

    let mut best: Option<ScoredSeedPair> = None;
    for ((va, vb), (pa, pb)) in candidates {
        let h_inliers = find_homography_ransac(
            &pa,
            &pb,
            cfg.reproj_threshold_px,
            cfg.seed ^ ((va as u64) << 16) ^ (vb as u64),
        )
        .map_or(0, |(_, inl)| inl.len());
        let h_ratio = h_inliers as f64 / pa.len().max(1) as f64;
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
            best = Some((score, va, vb, seed_scene));
        }
    }
    best.map(|(_, va, vb, scene)| (va, vb, scene))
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
        let (va, vb, seed_scene) = select_initial_pair(&cam, tracks, num_views, &cfg).ok_or(
            TheiaError::Numerical("failed to find valid non-degenerate seed pair"),
        )?;
        poses[va] = seed_scene.poses[va];
        poses[vb] = seed_scene.poses[vb];
        fixed_views[va] = true;
        initial_pair = Some((va, vb));
    }

    // Precompute O(N_obs) inverted view -> (track_idx, uv) index for fast next-view selection.
    let mut view_tracks: Vec<Vec<(usize, [f64; 2])>> = vec![Vec::new(); num_views];
    for (ti, track) in tracks.iter().enumerate() {
        for &(vi, uv) in track {
            if vi < num_views {
                view_tracks[vi].push((ti, uv));
            }
        }
    }

    let (init_fx, init_fy) = init_cam.focal_lengths();
    let init_focal_prior = 0.5 * (init_fx + init_fy);
    let tri_reproj = cfg.reproj_threshold_px * 1.5;
    let tri_min_angle = (cfg.min_parallax_deg * 0.4).clamp(0.5, 1.5);
    let tri_params = TriangulationParams {
        max_reproj_px: tri_reproj,
        min_parallax_deg: tri_min_angle,
        use_posterior_fallback: cfg.use_posterior_triangulation_fallback,
        seed: cfg.seed,
    };
    let mut points = vec![None; tracks.len()];
    triangulate_and_update_tracks(&cam, tracks, &poses, &mut points, tri_params);
    let mut last_rms = 0.0_f64;

    // Clean seed poses & 3-D points with pose-only BA before first PnP resection.
    {
        let (mut seed_scene, tmap) =
            pack_sparse_scene_filtered(&cam, &poses, &points, tracks, tri_reproj);
        let seed_cfg = IncrementalSfmConfig {
            optimize_intrinsics: false,
            ..cfg
        };
        if let Some(rms) = run_scene_ba(
            &mut cam,
            &mut seed_scene,
            &fixed_views,
            solver,
            &seed_cfg,
            init_focal_prior,
        ) {
            poses = seed_scene.poses;
            last_rms = rms;
            for (pi, &ti) in tmap.iter().enumerate() {
                points[ti] = Some(seed_scene.points[pi]);
            }
            triangulate_and_update_tracks(&cam, tracks, &poses, &mut points, tri_params);
        }
    }

    let mut failed = vec![false; num_views];
    let mut since_ba = 0usize;

    // Allow retries of previously failed views after neighboring views register and triangulate
    // new 3-D points; bound total iterations to `num_views * 2` to prevent infinite loops.
    for _round in 0..(num_views * 2) {
        let mut best: Option<ResectCandidate> = None;
        for (vi, slot) in poses.iter().enumerate() {
            if slot.is_some() || failed[vi] {
                continue;
            }
            let mut w_pts = Vec::new();
            let mut i_pts = Vec::new();
            for &(ti, uv) in &view_tracks[vi] {
                if let Some(pw) = points[ti] {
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
            // A newly registered view unlocks fresh 3-D structure; allow retrying earlier failures.
            failed.fill(false);
            triangulate_and_update_tracks(&cam, tracks, &poses, &mut points, tri_params);
            since_ba += 1;
            if cfg.ba_interval > 0 && since_ba >= cfg.ba_interval {
                let (mut scene, tmap) =
                    pack_sparse_scene_filtered(&cam, &poses, &points, tracks, tri_reproj);
                if let Some(rms) = run_scene_ba(
                    &mut cam,
                    &mut scene,
                    &fixed_views,
                    solver,
                    &cfg,
                    init_focal_prior,
                ) {
                    poses = scene.poses;
                    last_rms = rms;
                    for (pi, &ti) in tmap.iter().enumerate() {
                        points[ti] = Some(scene.points[pi]);
                    }
                    triangulate_and_update_tracks(&cam, tracks, &poses, &mut points, tri_params);
                }
                since_ba = 0;
            }
        } else {
            failed[vi] = true;
        }
    }

    // COLMAP-style second registration recovery pass: if unregistered views remain, run global BA
    // + re-triangulation, then retry unregistered views once with a relaxed threshold (1.5x).
    if poses.iter().any(Option::is_none) {
        let (mut rec_scene, tmap) =
            pack_sparse_scene_filtered(&cam, &poses, &points, tracks, tri_reproj);
        if let Some(rms) = run_scene_ba(
            &mut cam,
            &mut rec_scene,
            &fixed_views,
            solver,
            &cfg,
            init_focal_prior,
        ) {
            poses = rec_scene.poses;
            last_rms = rms;
            for (pi, &ti) in tmap.iter().enumerate() {
                points[ti] = Some(rec_scene.points[pi]);
            }
            triangulate_and_update_tracks(&cam, tracks, &poses, &mut points, tri_params);
        }
        let relaxed_reproj = cfg.reproj_threshold_px * 1.5;
        let unreg: Vec<usize> = poses
            .iter()
            .enumerate()
            .filter_map(|(vi, s)| s.is_none().then_some(vi))
            .collect();
        let mut w_pts = Vec::new();
        let mut i_pts = Vec::new();
        for vi in unreg {
            w_pts.clear();
            i_pts.clear();
            for &(ti, uv) in &view_tracks[vi] {
                if let Some(pw) = points[ti] {
                    w_pts.push(pw);
                    i_pts.push(Vector2::new(uv[0], uv[1]));
                }
            }
            if w_pts.len() >= cfg.min_resect_inliers
                && let Some((pose, inliers)) = register_view(
                    &cam,
                    &w_pts,
                    &i_pts,
                    relaxed_reproj,
                    cfg.seed ^ (vi as u64) ^ 0x5EC0_0D00,
                )
                && inliers.len() >= cfg.min_resect_inliers
            {
                poses[vi] = Some(pose);
                triangulate_and_update_tracks(&cam, tracks, &poses, &mut points, tri_params);
            }
        }
    }

    // Final global bundle adjustment + strict outlier/parallax re-triangulation polish pass.
    let (mut final_scene, tmap) =
        pack_sparse_scene_filtered(&cam, &poses, &points, tracks, tri_reproj);
    if let Some(rms) = run_scene_ba(
        &mut cam,
        &mut final_scene,
        &fixed_views,
        solver,
        &cfg,
        init_focal_prior,
    ) {
        poses = final_scene.poses;
        for (pi, &ti) in tmap.iter().enumerate() {
            points[ti] = Some(final_scene.points[pi]);
        }
        let strict_params = TriangulationParams {
            max_reproj_px: cfg.reproj_threshold_px,
            min_parallax_deg: cfg.min_parallax_deg,
            use_posterior_fallback: cfg.use_posterior_triangulation_fallback,
            seed: cfg.seed,
        };
        triangulate_and_update_tracks(&cam, tracks, &poses, &mut points, strict_params);
        let (repacked, _) =
            pack_sparse_scene_filtered(&cam, &poses, &points, tracks, cfg.reproj_threshold_px);
        final_scene = repacked;
        last_rms = run_scene_ba(
            &mut cam,
            &mut final_scene,
            &fixed_views,
            solver,
            &cfg,
            init_focal_prior,
        )
        .unwrap_or(rms);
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

    #[test]
    fn pinhole_intrinsic_ba_pins_principal_point_not_fy() {
        let gt_cam = Pinhole::try_new(920.0, 960.0, 320.0, 240.0).unwrap();
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.05, -0.22, 0.01)),
                Vector3::new(1.0, -0.1, 0.15),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.04, 0.20, -0.02)),
                Vector3::new(-0.9, 0.12, 0.18),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.16, 0.04, 0.02)),
                Vector3::new(0.1, -0.75, 0.25),
            ),
        ];
        let mut tracks = Vec::new();
        for ix in -2_i32..=2 {
            for iy in -2_i32..=2 {
                let z = 4.0 + 0.5 * f64::from((ix * 3 + iy * 5).rem_euclid(5));
                let pw = Vector3::new(f64::from(ix) * 0.5, f64::from(iy) * 0.45, z);
                let obs: Vec<_> = poses
                    .iter()
                    .enumerate()
                    .filter_map(|(vi, p)| {
                        let uv = gt_cam.project(p.transform_point(pw))?;
                        Some((vi, [uv.x, uv.y]))
                    })
                    .collect();
                if obs.len() >= 3 {
                    tracks.push(obs);
                }
            }
        }
        let init_cam = Pinhole::try_new(900.0, 935.0, 320.0, 240.0).unwrap();
        let anchors: Vec<Option<CameraPose>> = poses.iter().copied().map(Some).collect();
        let cfg = IncrementalSfmConfig {
            reproj_threshold_px: 8.0,
            optimize_intrinsics: true,
            optimize_principal_point: false,
            max_ba_iters: 30,
            ..IncrementalSfmConfig::default()
        };
        let (_scene, rep) =
            run_incremental_sfm(init_cam, &tracks, poses.len(), &anchors, DenseCholesky, cfg)
                .unwrap();
        assert!(rep.num_points >= 15, "num_points={}", rep.num_points);
        assert!(
            (rep.refined_camera.cx - 320.0).abs() < 1e-12,
            "cx must remain pinned: {}",
            rep.refined_camera.cx
        );
        assert!(
            (rep.refined_camera.cy - 240.0).abs() < 1e-12,
            "cy must remain pinned: {}",
            rep.refined_camera.cy
        );
        assert!(
            (rep.refined_camera.fx - 920.0).abs() < 2.0
                && (rep.refined_camera.fy - 960.0).abs() < 2.0,
            "expected (fx, fy) ~ (920, 960), got ({}, {})",
            rep.refined_camera.fx,
            rep.refined_camera.fy
        );
    }

    #[test]
    fn long_track_parallax_beyond_16_views_is_not_truncated() {
        // 20 cameras where views 0..16 sit within 0.01 m (< 0.1° parallax on z=10),
        // while views 16..20 move 2.5 m laterally (> 12° parallax).
        let pw = Vector3::new(0.0, 0.0, 10.0);
        let mut poses = Vec::with_capacity(20);
        for i in 0..16 {
            poses.push(CameraPose::new(
                CameraPose::identity().r,
                Vector3::new(-0.0005 * f64::from(i), 0.0, 0.0),
            ));
        }
        for i in 0..4 {
            poses.push(CameraPose::new(
                CameraPose::identity().r,
                Vector3::new(-2.5 - 0.1 * f64::from(i), 0.0, 0.0),
            ));
        }
        let mut dirs = Vec::new();
        assert!(
            has_min_parallax(&poses, pw, 5.0_f64.to_radians().cos(), &mut dirs),
            "parallax provided by views 16..20 must not be truncated at 16"
        );
    }

    #[test]
    fn post_ba_strict_pruning_removes_low_parallax_sky_point() {
        let cam = Pinhole::try_new(900.0, 900.0, 320.0, 240.0).unwrap();
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.08, 0.0)),
                Vector3::new(0.8, 0.0, 0.05),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.08, 0.0)),
                Vector3::new(-0.8, 0.0, 0.05),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.05, 0.02, 0.0)),
                Vector3::new(0.1, -0.5, 0.1),
            ),
        ];
        let mut tracks = Vec::new();
        // Well-conditioned foreground 3-D grid (~20+ deg parallax).
        for ix in -2_i32..=2 {
            for iy in -2_i32..=2 {
                let z = 4.0 + 0.4 * f64::from((ix * 3 + iy * 5).rem_euclid(4));
                let pw = Vector3::new(f64::from(ix) * 0.45, f64::from(iy) * 0.4, z);
                let obs: Vec<_> = poses
                    .iter()
                    .enumerate()
                    .filter_map(|(vi, p)| {
                        let uv = cam.project(p.transform_point(pw))?;
                        Some((vi, [uv.x, uv.y]))
                    })
                    .collect();
                if obs.len() >= 3 {
                    tracks.push(obs);
                }
            }
        }
        let fg_count = tracks.len();
        // Distant "sky" track at z = 500 m (< 0.2 deg parallax across 1.6 m baseline).
        let sky_pw = Vector3::new(5.0, -2.0, 500.0);
        let sky_track: Vec<_> = poses
            .iter()
            .enumerate()
            .filter_map(|(vi, p)| {
                let uv = cam.project(p.transform_point(sky_pw))?;
                Some((vi, [uv.x, uv.y]))
            })
            .collect();
        assert_eq!(sky_track.len(), poses.len());
        tracks.push(sky_track);

        let anchors: Vec<Option<CameraPose>> = poses.iter().copied().map(Some).collect();
        let cfg = IncrementalSfmConfig {
            reproj_threshold_px: 2.0,
            min_parallax_deg: 2.0,
            optimize_intrinsics: false,
            max_ba_iters: 15,
            ..IncrementalSfmConfig::default()
        };
        let (_scene, rep) =
            run_incremental_sfm(cam, &tracks, poses.len(), &anchors, DenseCholesky, cfg).unwrap();
        assert_eq!(
            rep.num_points, fg_count,
            "expected distant low-parallax sky point to be pruned while preserving all {fg_count} foreground points, got {}",
            rep.num_points
        );
    }

    #[test]
    fn bearing_ray_pairs_fallback_rescues_4view_track_with_gross_outlier() {
        let cam = Pinhole::try_new(900.0, 900.0, 320.0, 240.0).unwrap();
        let poses = [
            Some(CameraPose::identity()),
            Some(CameraPose::new(
                so3_exp(Vector3::new(0.02, -0.22, 0.01)),
                Vector3::new(1.1, -0.05, 0.15),
            )),
            Some(CameraPose::new(
                so3_exp(Vector3::new(-0.02, 0.22, -0.01)),
                Vector3::new(-1.1, 0.05, 0.12),
            )),
            Some(CameraPose::new(
                so3_exp(Vector3::new(0.14, 0.03, 0.02)),
                Vector3::new(0.05, -0.8, 0.22),
            )),
        ];
        let gt = Vector3::new(0.25, -0.15, 4.2);
        let track: Vec<(usize, [f64; 2])> = poses
            .iter()
            .enumerate()
            .map(|(vi, p)| {
                let uv = cam.project(p.unwrap().transform_point(gt)).unwrap();
                let u = if vi == 3 { uv.x + 50.0 } else { uv.x };
                (vi, [u, uv.y])
            })
            .collect();
        let tracks = [track];

        let mut pts_no_fb = vec![None];
        triangulate_and_update_tracks(
            &cam,
            &tracks,
            &poses,
            &mut pts_no_fb,
            TriangulationParams {
                max_reproj_px: 3.0,
                min_parallax_deg: 2.0,
                use_posterior_fallback: false,
                seed: 42,
            },
        );
        assert!(
            pts_no_fb[0].is_none(),
            "expected plain DLT to fail on +50 px gross outlier, got {:?}",
            pts_no_fb[0]
        );

        let mut pts_fb = vec![None];
        triangulate_and_update_tracks(
            &cam,
            &tracks,
            &poses,
            &mut pts_fb,
            TriangulationParams {
                max_reproj_px: 3.0,
                min_parallax_deg: 2.0,
                use_posterior_fallback: true,
                seed: 42,
            },
        );
        let rescued = pts_fb[0].expect("BearingRayPairs fallback should rescue 4-view track");
        let err = (rescued - gt).norm();
        assert!(err < 1e-3, "rescued point error too high: {err}");
    }
}
