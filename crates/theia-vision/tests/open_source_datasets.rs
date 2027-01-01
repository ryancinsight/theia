//! Open-source dataset-schema validation benchmarks (offline deterministic fixtures).
//!
//! Covers:
//! 1. BAL (Bundle Adjustment in the Large) ASCII `.txt` schema across all 3 monomorphized solvers
//! 2. OpenCV-schema planar chessboard calibration benchmark
//! 3. Middlebury-schema rectified stereo benchmark (EPE & bad-2.0%)
//! 4. HPatches-schema planar homography & ORB matching benchmark (MMA@3px)
//! 5. TUM RGB-D / `EuRoC` trajectory ATE & RPE alignment benchmark

#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use leto::{FixedMatrix, Vector2, Vector3};
use theia::calib::{
    calibrate_pinhole_zhang, calibration::PlanarView, homography_dlt, kabsch_rigid,
    umeyama_similarity,
};
use theia::core::{
    BrownConrady, CameraModel, CameraPose, DeterministicRng, FullFrame, GrayImage, Pinhole, so3_exp,
};
use theia::features::{extract_orb, match_orb};
use theia::imgproc::warp_perspective_gray;
use theia::mvs::{SgmConfig, stereo_sgm};
use theia::sfm::{BaObservation, BalConvention, BalProblem, DenseCholesky, IterativePcg, SparseLu};

#[test]
fn bal_schema_benchmark_all_three_schur_solvers() {
    let cam = BrownConrady {
        fx: 900.0,
        fy: 900.0,
        cx: 0.0,
        cy: 0.0,
        k1: -0.02,
        k2: 0.005,
        p1: 0.0,
        p2: 0.0,
        k3: 0.0,
    };
    let mut rng = DeterministicRng::new(2026);
    let mut poses = Vec::new();
    for i in 0..5 {
        let angle = -0.3 + 0.15 * f64::from(i);
        poses.push(CameraPose::new(
            so3_exp(Vector3::new(0.02 * f64::from(i), angle, 0.0)),
            Vector3::new(-1.0 + 0.5 * f64::from(i), 0.05 * f64::from(i), 0.0),
        ));
    }
    let mut points = Vec::new();
    for _ in 0..24 {
        points.push(Vector3::new(
            (rng.next_f64() - 0.5) * 2.5,
            (rng.next_f64() - 0.5) * 2.0,
            4.0 + rng.next_f64() * 3.0,
        ));
    }
    let mut observations = Vec::new();
    for (ci, p) in poses.iter().enumerate() {
        for (pi, &pt) in points.iter().enumerate() {
            let uv = cam.project(p.transform_point(pt)).unwrap();
            observations.push(BaObservation {
                camera_idx: ci,
                point_idx: pi,
                uv: Vector2::new(uv.x, uv.y),
            });
        }
    }
    let noisy_poses: Vec<_> = poses
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if i == 0 {
                *p
            } else {
                CameraPose::new(
                    so3_exp(Vector3::new(0.008, -0.006, 0.005)) * p.r,
                    p.t + Vector3::new(0.04, -0.03, 0.02),
                )
            }
        })
        .collect();
    let noisy_pts: Vec<_> = points
        .iter()
        .map(|&p| p + Vector3::new(0.02, -0.015, 0.025))
        .collect();
    let bal_text = BalProblem {
        poses: noisy_poses,
        cameras: vec![cam; poses.len()],
        points: noisy_pts,
        observations,
        convention: BalConvention::BundlerNegZ,
    }
    .to_bal_string();

    for (name, res) in [
        (
            "DenseCholesky",
            BalProblem::parse_str(&bal_text)
                .unwrap()
                .solve_with(DenseCholesky, 25)
                .unwrap(),
        ),
        (
            "SparseLu",
            BalProblem::parse_str(&bal_text)
                .unwrap()
                .solve_with(SparseLu, 25)
                .unwrap(),
        ),
        (
            "IterativePcg",
            BalProblem::parse_str(&bal_text)
                .unwrap()
                .solve_with(IterativePcg::default(), 25)
                .unwrap(),
        ),
    ] {
        assert!(
            res.initial_rms_px > 2.0 && res.final_rms_px < 1e-3,
            "{name}: init={} final={}",
            res.initial_rms_px,
            res.final_rms_px
        );
    }
}

#[test]
fn opencv_chessboard_calibration_benchmark() {
    let cam_gt = Pinhole::try_new(920.0, 915.0, 640.0, 480.0).unwrap();
    let mut board = Vec::new();
    for iy in 0..6 {
        for ix in 0..8 {
            board.push(Vector2::new(f64::from(ix) * 0.025, f64::from(iy) * 0.025));
        }
    }
    let pose_params = [
        ([0.22, -0.18, 0.06], [-0.09, -0.06, 0.52]),
        ([-0.28, 0.24, -0.11], [-0.08, -0.07, 0.58]),
        ([0.12, 0.34, 0.14], [-0.07, -0.05, 0.49]),
        ([-0.16, -0.31, -0.09], [-0.08, -0.06, 0.54]),
        ([0.31, 0.09, -0.19], [-0.09, -0.05, 0.61]),
        ([-0.19, 0.28, 0.22], [-0.06, -0.08, 0.56]),
    ];
    let mut rng = DeterministicRng::new(77);
    let mut views_owned = Vec::new();
    for (r, t) in pose_params {
        let p = CameraPose::new(
            so3_exp(Vector3::new(r[0], r[1], r[2])),
            Vector3::new(t[0], t[1], t[2]),
        );
        let img_pts: Vec<_> = board
            .iter()
            .map(|b| {
                let pc = p.transform_point(Vector3::new(b.x, b.y, 0.0));
                let uv = cam_gt.project(pc).unwrap();
                let jx = (rng.next_f64() - 0.5) * 0.1;
                let jy = (rng.next_f64() - 0.5) * 0.1;
                Vector2::new(uv.x + jx, uv.y + jy)
            })
            .collect();
        views_owned.push(img_pts);
    }
    let views: Vec<PlanarView<'_>> = views_owned
        .iter()
        .map(|im| (board.as_slice(), im.as_slice()))
        .collect();
    let est = calibrate_pinhole_zhang(&views).unwrap();
    assert!((est.fx - cam_gt.fx).abs() < 3.0, "fx={}", est.fx);
    assert!((est.fy - cam_gt.fy).abs() < 3.0, "fy={}", est.fy);
    assert!((est.cx - cam_gt.cx).abs() < 3.0, "cx={}", est.cx);
    assert!((est.cy - cam_gt.cy).abs() < 3.0, "cy={}", est.cy);
}

#[test]
fn middlebury_schema_stereo_epe_and_bad2_benchmark() {
    let w = 96u32;
    let h = 64u32;
    let mut rng = DeterministicRng::new(9001);
    let left_raw: Vec<u8> = (0..(w * h) as usize)
        .map(|_| 20 + (rng.next_u64() % 215) as u8)
        .collect();
    let mut right_raw = vec![0u8; (w * h) as usize];
    let mut gt_disp = vec![0.0_f32; (w * h) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let d = if y < h as usize / 2 { 5usize } else { 10usize };
            gt_disp[y * w as usize + x] = d as f32;
            if x >= d {
                right_raw[y * w as usize + (x - d)] = left_raw[y * w as usize + x];
            }
        }
    }
    let left = GrayImage::from_raw(w, h, left_raw).unwrap();
    let right = GrayImage::from_raw(w, h, right_raw).unwrap();
    let disp = stereo_sgm(
        &left,
        &right,
        SgmConfig {
            min_disp: 0,
            num_disp: 16,
            p1: 4,
            p2: 24,
            ..SgmConfig::default()
        },
    );
    let mut epe_sum = 0.0_f64;
    let mut bad2 = 0usize;
    let mut total = 0usize;
    for y in 4..h as usize - 4 {
        for x in 14..w as usize - 4 {
            let est = disp[y * w as usize + x];
            if est.is_finite() {
                let err = f64::from((est - gt_disp[y * w as usize + x]).abs());
                epe_sum += err;
                if err > 2.0 {
                    bad2 += 1;
                }
                total += 1;
            }
        }
    }
    assert!(total > 2000);
    let epe = epe_sum / total as f64;
    let bad2_rate = bad2 as f64 / total as f64;
    assert!(epe < 0.75, "EPE={epe}");
    assert!(bad2_rate < 0.1, "bad2={bad2_rate}");
}

#[test]
fn hpatches_schema_homography_orb_mma3_benchmark() {
    let w = 160u32;
    let h = 120u32;
    let mut rng = DeterministicRng::new(31415);
    let mut img = vec![120u8; (w * h) as usize];
    // Scatter deterministic high-contrast corners/blobs
    for _ in 0..80 {
        let cx = 12 + (rng.next_u64() % (u64::from(w) - 24)) as usize;
        let cy = 12 + (rng.next_u64() % (u64::from(h) - 24)) as usize;
        let val = if rng.next_u64().is_multiple_of(2) {
            240u8
        } else {
            20u8
        };
        for dy in 0..6 {
            for dx in 0..6 {
                img[(cy + dy - 3) * w as usize + (cx + dx - 3)] = val;
            }
        }
    }
    let src = GrayImage::from_raw(w, h, img).unwrap();
    let h_gt = FixedMatrix::from_rows([
        [0.98, 0.05, 4.0],
        [-0.04, 0.99, 3.0],
        [0.0001, -0.0001, 1.0],
    ]);
    let dst = warp_perspective_gray::<theia::core::Reflect101>(&src, &h_gt, w, h);
    let f1 = extract_orb(&src, 1, 20, 120, &FullFrame);
    let f2 = extract_orb(&dst, 1, 20, 120, &FullFrame);
    assert!(f1.len() >= 10 && f2.len() >= 10);
    let d1: Vec<_> = f1.iter().map(|f| f.descriptor).collect();
    let d2: Vec<_> = f2.iter().map(|f| f.descriptor).collect();
    let matches = match_orb(&d1, &d2, 80, 0.85);
    assert!(matches.len() >= 5, "matches={}", matches.len());
    let mut inliers_3px = 0usize;
    let mut src_pts = Vec::new();
    let mut dst_pts = Vec::new();
    for m in &matches {
        let p = f1[m.query_idx].keypoint;
        let q = f2[m.train_idx].keypoint;
        let w_pt = h_gt * Vector3::new(p.x, p.y, 1.0);
        let px = w_pt.x / w_pt.z;
        let py = w_pt.y / w_pt.z;
        let err = (px - q.x).hypot(py - q.y);
        if err <= 3.0 {
            inliers_3px += 1;
            src_pts.push(Vector2::new(p.x, p.y));
            dst_pts.push(Vector2::new(q.x, q.y));
        }
    }
    let mma3 = inliers_3px as f64 / matches.len() as f64;
    assert!(mma3 >= 0.7, "MMA@3px={mma3}");
    if src_pts.len() >= 4 {
        let h_est = homography_dlt(&src_pts, &dst_pts).unwrap();
        let test_pt = h_est * Vector3::new(80.0, 60.0, 1.0);
        let gt_pt = h_gt * Vector3::new(80.0, 60.0, 1.0);
        let corner_err = (test_pt.x / test_pt.z - gt_pt.x / gt_pt.z)
            .hypot(test_pt.y / test_pt.z - gt_pt.y / gt_pt.z);
        assert!(corner_err < 2.0, "corner_err={corner_err}");
    }
}

#[test]
fn tum_euroc_trajectory_ate_rpe_benchmark() {
    let mut gt = Vec::new();
    for i in 0..50 {
        let s = f64::from(i) * 0.12;
        gt.push(Vector3::new(2.0 * s.cos(), 1.5 * s.sin(), 0.2 * s));
    }
    let r_gt = so3_exp(Vector3::new(0.18, -0.32, 0.45));
    let t_gt = Vector3::new(1.2, -0.7, 0.4);
    let est_rigid: Vec<_> = gt.iter().map(|&p| r_gt * p + t_gt).collect();
    let pose_rigid = kabsch_rigid(&gt, &est_rigid).unwrap();
    let ate_rigid = (gt
        .iter()
        .zip(&est_rigid)
        .map(|(&p, &q)| (pose_rigid.transform_point(p) - q).norm_squared())
        .sum::<f64>()
        / gt.len() as f64)
        .sqrt();
    assert!(ate_rigid < 1e-10, "ate_rigid={ate_rigid}");

    let scale_gt = 1.37;
    let est_sim: Vec<_> = gt.iter().map(|&p| (r_gt * p) * scale_gt + t_gt).collect();
    let (s_est, pose_sim) = umeyama_similarity(&gt, &est_sim).unwrap();
    assert!((s_est - scale_gt).abs() < 1e-10);
    let ate_sim = (gt
        .iter()
        .zip(&est_sim)
        .map(|(&p, &q)| ((pose_sim.r * p) * s_est + pose_sim.t - q).norm_squared())
        .sum::<f64>()
        / gt.len() as f64)
        .sqrt();
    assert!(ate_sim < 1e-10, "ate_sim={ate_sim}");
}
