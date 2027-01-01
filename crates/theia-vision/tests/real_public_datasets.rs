//! Real open-source photogrammetry & computer vision dataset benchmarks.
//!
//! - **Tier 1 (always on, offline, `datasets/tier1/` `< 1.5 MB`):**
//!   1. Real 12-camera connected subset of UW GRAIL BAL `ladybug/problem-49-7776-pre.txt`
//!   2. Real Apache-2.0 `OpenCV` VGG Graffiti pair (`graf1.png`, `graf3.png`, scaled `H1to3p.xml`)
//!   3. Real Apache-2.0 `OpenCV` chessboard JPEGs (`left01..06.jpg`) & Middlebury Aloe stereo pair (`aloeL/R.jpg`)
//! - **Tier 2 (`#[ignore]`, cached in `$THEIA_DATASET_DIR` or `~/.cache/theia-datasets`):**
//!   Run `python3 scripts/fetch_datasets.py --tier 2 --verify` first, then:
//!   `cargo test --release --test real_public_datasets -- --ignored --nocapture`

#![allow(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use consus_raster::{DecodeLimits, png};
use gaia::domain::core::index::VertexId;
use gaia::infrastructure::io::ply::read_ply;
use leto::{FixedMatrix, Vector2, Vector3};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use theia::calib::{
    essential_8pt, find_essential_ransac, find_homography_ransac, triangulate_two_view,
};
use theia::core::{
    CameraModel, CameraPose, DeterministicRng, FullFrame, GrayImage, HuberLoss, Pinhole,
    SimpleRadial, so3_exp,
};
use theia::features::{
    Hamming256, L1Sift128, corner_subpix, extract_orb, extract_sift, match_descriptors,
    shi_tomasi_corners,
};
use theia::imgproc::{
    Photo, SensorDatabase, extract_exif_app1, parse_optical_exif, resize_area_gray,
    rgb_to_gray_rec709,
};
use theia::localize::{PointToPlane, SurfacePoint, icp_align, localize_device_from_cad};
use theia::mvs::{
    PatchMatchConfig, PatchMatchWorkspace, SgmConfig, SourceView, SparseTsdfConfig,
    SparseTsdfVolume, patchmatch_mvs_with_workspace, stereo_sgm,
};
use theia::sfm::{
    BalProblem, DenseCholesky, IncrementalSfmConfig, IterativePcg, SparseLu, build_tracks,
    run_incremental_sfm,
};

const PNG_LIMITS: DecodeLimits = DecodeLimits {
    max_encoded_bytes: 64 * 1024 * 1024,
    max_dimension: 16_384,
    max_pixels: 64_000_000,
    max_working_bytes: 256 * 1024 * 1024,
};

fn tier1_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("datasets")
        .join("tier1")
}

fn tier2_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("THEIA_DATASET_DIR") {
        return PathBuf::from(env_dir);
    }
    let home = std::env::var("HOME").expect("HOME or THEIA_DATASET_DIR must be set");
    PathBuf::from(home).join(".cache").join("theia-datasets")
}

/// Decode a real camera JPEG natively via `consus-raster 0.8.1` (`decode_camera_base`).
fn decode_real_camera_jpeg(label: &str, bytes: &[u8], max_width: Option<u32>) -> Photo {
    Photo::decode_jpeg(bytes, max_width).unwrap_or_else(|e| {
        panic!("[{label}] consus-raster 0.8.1 JPEG decode failed: {e:?}");
    })
}

fn decode_png_gray(path: &Path) -> GrayImage {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let rgba = png::decode_rgba(&bytes, PNG_LIMITS).expect("consus-raster PNG decode");
    let (w, h) = rgba.dimensions();
    let raw = rgba.pixels();
    let mut gray = Vec::with_capacity((w * h) as usize);
    for px in raw.chunks_exact(4) {
        let g = (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]))
            .round()
            .clamp(0.0, 255.0) as u8;
        gray.push(g);
    }
    GrayImage::from_raw(w, h, gray).unwrap()
}

fn parse_opencv_matrix_xml(xml: &str) -> FixedMatrix<f64, 3, 3> {
    let start = xml.find("<data>").expect("<data> tag") + "<data>".len();
    let end = xml[start..].find("</data>").expect("</data> tag") + start;
    let vals: Vec<f64> = xml[start..end]
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(vals.len(), 9, "expected 3x3 matrix in XML");
    FixedMatrix::from_rows([
        [vals[0], vals[1], vals[2]],
        [vals[3], vals[4], vals[5]],
        [vals[6], vals[7], vals[8]],
    ])
}

fn bal_rms_px(prob: &BalProblem) -> f64 {
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for o in &prob.observations {
        let pc = prob.poses[o.camera_idx].transform_point(prob.points[o.point_idx]);
        if let Some(uv) = prob.cameras[o.camera_idx].project(pc) {
            let dx = uv.x - o.uv.x;
            let dy = uv.y - o.uv.y;
            let e2 = dx * dx + dy * dy;
            if e2.is_finite() {
                sum_sq += e2;
                count += 1;
            }
        }
    }
    assert!(count > 0, "no valid BAL projections");
    (sum_sq / count as f64).sqrt()
}

fn parse_pfm(path: &Path) -> (usize, usize, Vec<f32>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read PFM {}: {e}", path.display()));
    let mut pos = 0usize;
    let read_line = |pos: &mut usize| -> String {
        let start = *pos;
        while *pos < bytes.len() && bytes[*pos] != b'\n' {
            *pos += 1;
        }
        let s = String::from_utf8(bytes[start..*pos].to_vec()).unwrap();
        *pos += 1;
        s.trim().to_string()
    };
    let magic = read_line(&mut pos);
    assert_eq!(magic, "Pf", "expected grayscale PFM");
    let dims: Vec<usize> = read_line(&mut pos)
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let (w, h) = (dims[0], dims[1]);
    let scale: f32 = read_line(&mut pos).parse().unwrap();
    let little = scale < 0.0;
    let payload = &bytes[pos..];
    assert_eq!(payload.len(), w * h * 4);
    let mut out = vec![f32::NAN; w * h];
    for y in 0..h {
        // PFM rows are stored bottom-to-top.
        let src_row = h - 1 - y;
        for x in 0..w {
            let off = (src_row * w + x) * 4;
            let chunk: [u8; 4] = payload[off..off + 4].try_into().unwrap();
            let v = if little {
                f32::from_le_bytes(chunk)
            } else {
                f32::from_be_bytes(chunk)
            };
            out[y * w + x] = v;
        }
    }
    (w, h, out)
}

fn parse_middlebury_calib_width(path: &Path) -> (usize, usize, usize) {
    let txt = fs::read_to_string(path).unwrap();
    let mut w = 0usize;
    let mut h = 0usize;
    let mut ndisp = 0usize;
    for line in txt.lines() {
        if let Some(v) = line.strip_prefix("width=") {
            w = v.trim().parse().unwrap();
        } else if let Some(v) = line.strip_prefix("height=") {
            h = v.trim().parse().unwrap();
        } else if let Some(v) = line.strip_prefix("ndisp=") {
            ndisp = v.trim().parse().unwrap();
        }
    }
    (w, h, ndisp)
}

fn parse_temple_par(path: &Path) -> Vec<(String, Pinhole<f64>, CameraPose)> {
    let txt = fs::read_to_string(path).unwrap();
    let mut lines = txt.lines();
    let count: usize = lines.next().unwrap().trim().parse().unwrap();
    let mut out = Vec::with_capacity(count);
    for line in lines {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 22 {
            continue;
        }
        let name = toks[0].to_string();
        let vals: Vec<f64> = toks[1..22].iter().map(|s| s.parse().unwrap()).collect();
        let cam = Pinhole::try_new(vals[0], vals[4], vals[2], vals[5]).unwrap();
        let r = FixedMatrix::from_rows([
            [vals[9], vals[10], vals[11]],
            [vals[12], vals[13], vals[14]],
            [vals[15], vals[16], vals[17]],
        ]);
        let t = Vector3::new(vals[18], vals[19], vals[20]);
        out.push((name, cam, CameraPose::new(r, t)));
    }
    assert_eq!(out.len(), count);
    out
}

fn project_h(h: &FixedMatrix<f64, 3, 3>, x: f64, y: f64) -> [f64; 2] {
    let w = h[(2, 0)] * x + h[(2, 1)] * y + h[(2, 2)];
    [
        (h[(0, 0)] * x + h[(0, 1)] * y + h[(0, 2)]) / w,
        (h[(1, 0)] * x + h[(1, 1)] * y + h[(1, 2)]) / w,
    ]
}

fn rot_err_deg(r_est: &FixedMatrix<f64, 3, 3>, r_gt: &FixedMatrix<f64, 3, 3>) -> f64 {
    let d = *r_est * r_gt.transpose();
    let tr = (d[(0, 0)] + d[(1, 1)] + d[(2, 2)] - 1.0) * 0.5;
    tr.clamp(-1.0, 1.0).acos().to_degrees()
}

// ============================================================================
// Tier 1: Always-on offline tests on compact real public fixtures (< 1.5 MB)
// ============================================================================

#[test]
fn tier1_bal_real_ladybug_sub12_all_three_solvers() {
    let path = tier1_dir().join("bal_ladybug_sub12.txt");
    let raw = fs::read_to_string(&path).unwrap();
    let base = BalProblem::parse_str(&raw).expect("parse real BAL ladybug sub12");
    assert_eq!(base.poses.len(), 12);
    assert_eq!(base.points.len(), 400);
    assert!(base.observations.len() > 1000);

    // Round-trip check
    let rt = BalProblem::parse_str(&base.to_bal_string()).expect("BAL round-trip");
    assert_eq!(rt.poses.len(), base.poses.len());
    assert_eq!(rt.observations.len(), base.observations.len());

    let init_rms = bal_rms_px(&base);
    let mut finals = Vec::new();
    for (name, kind) in [("DenseCholesky", 0), ("SparseLu", 1), ("IterativePcg", 2)] {
        let mut p = base.clone();
        let rep = match kind {
            0 => p.solve_with(DenseCholesky, 12).unwrap(),
            1 => p.solve_with(SparseLu, 12).unwrap(),
            _ => p.solve_with(IterativePcg::default(), 12).unwrap(),
        };
        let post_rms = bal_rms_px(&p);
        println!(
            "[tier1 BAL ladybug-12] {name}: init={init_rms:.4} px -> final={post_rms:.4} px (iters={})",
            rep.iterations
        );
        assert!(
            post_rms.is_finite() && post_rms < init_rms,
            "{name} did not reduce RMS"
        );
        finals.push(post_rms);
    }
    assert!(
        (finals[0] - finals[1]).abs() < 0.05,
        "DenseCholesky ({}) vs SparseLu ({}) diverged",
        finals[0],
        finals[1]
    );
}

#[test]
fn tier1_opencv_real_graf_homography_and_features() {
    let dir = tier1_dir().join("opencv_graf");
    let g1 = decode_png_gray(&dir.join("graf1.png"));
    let g3 = decode_png_gray(&dir.join("graf3.png"));
    let h_gt = parse_opencv_matrix_xml(&fs::read_to_string(dir.join("H1to3p.xml")).unwrap());

    // SIFT + RootSIFT descriptor matching via monomorphized match_descriptors
    let f1 = extract_sift(&g1, 2, 8.0, &FullFrame);
    let f3 = extract_sift(&g3, 2, 8.0, &FullFrame);
    let d1: Vec<_> = f1.iter().map(|f| f.descriptor).collect();
    let d3: Vec<_> = f3.iter().map(|f| f.descriptor).collect();
    let matches = match_descriptors::<[u8; 128], L1Sift128>(&d1, &d3, 2500, 0.85);
    assert!(
        matches.len() >= 15,
        "too few real SIFT matches on graf1/3: {}",
        matches.len()
    );

    let mut mma3 = 0usize;
    let mut src = Vec::new();
    let mut dst = Vec::new();
    for m in &matches {
        let p = [f1[m.query_idx].keypoint.x, f1[m.query_idx].keypoint.y];
        let q = [f3[m.train_idx].keypoint.x, f3[m.train_idx].keypoint.y];
        let proj = project_h(&h_gt, p[0], p[1]);
        let err = (proj[0] - q[0]).hypot(proj[1] - q[1]);
        if err <= 3.0 {
            mma3 += 1;
        }
        src.push(Vector2::new(p[0], p[1]));
        dst.push(Vector2::new(q[0], q[1]));
    }
    let mma3_frac = mma3 as f64 / matches.len() as f64;
    let (h_est, inliers) = find_homography_ransac(&src, &dst, 3.0, 42).expect("RANSAC homography");
    // Measure corner transfer error inside the overlapping center patch
    let mut corner_errs = Vec::new();
    for [x, y] in [[100.0, 80.0], [300.0, 80.0], [300.0, 240.0], [100.0, 240.0]] {
        let gt = project_h(&h_gt, x, y);
        let es = project_h(&h_est, x, y);
        corner_errs.push((gt[0] - es[0]).hypot(gt[1] - es[1]));
    }
    let mean_corner_err = corner_errs.iter().sum::<f64>() / corner_errs.len() as f64;
    println!(
        "[tier1 graf1->graf3 SIFT] kps=({}, {}) matches={} mma@3px={:.3} ransac_inliers={} corner_err={:.3} px",
        f1.len(),
        f3.len(),
        matches.len(),
        mma3_frac,
        inliers.len(),
        mean_corner_err
    );
    assert!(
        inliers.len() >= 10,
        "too few RANSAC inliers: {}",
        inliers.len()
    );
    assert!(
        mean_corner_err < 5.0,
        "homography corner transfer error too high: {mean_corner_err}"
    );

    // Smoke-check ORB matching as well
    let o1 = extract_orb(&g1, 2, 20, 400, &FullFrame);
    let o3 = extract_orb(&g3, 2, 20, 400, &FullFrame);
    let od1: Vec<_> = o1.iter().map(|f| f.descriptor).collect();
    let od3: Vec<_> = o3.iter().map(|f| f.descriptor).collect();
    let om = match_descriptors::<[u8; 32], Hamming256>(&od1, &od3, 80, 0.85);
    println!(
        "[tier1 graf1->graf3 ORB] kps=({}, {}) matches={}",
        o1.len(),
        o3.len(),
        om.len()
    );
    assert!(
        !om.is_empty(),
        "expected non-empty ORB matches on real graf1/3"
    );
}

#[test]
fn tier1_opencv_real_chessboard_and_aloe_stereo_sgm() {
    let dir = tier1_dir().join("opencv_calib");
    let mut total_corners = 0usize;
    for idx in 1..=6 {
        let path = dir.join(format!("left0{idx}.jpg"));
        let bytes = fs::read(&path).unwrap();
        let photo = Photo::decode_jpeg(&bytes, None).expect("decode OpenCV chessboard JPEG");
        let gray = rgb_to_gray_rec709(&photo.rgb).unwrap();
        let kps = shi_tomasi_corners(&gray, 120, 0.05, 10.0, &FullFrame);
        assert!(
            kps.len() >= 40,
            "left0{idx}.jpg expected >= 40 chessboard corners, got {}",
            kps.len()
        );
        let refined = corner_subpix(&gray, [kps[0].x, kps[0].y], 5, 10);
        assert!(refined[0].is_finite() && refined[1].is_finite());
        total_corners += kps.len();
    }
    println!("[tier1 OpenCV left01..06] total Shi-Tomasi corners={total_corners}");

    // Middlebury Aloe stereo pair (downscaled to 160x138 for fast debug CI execution)
    let left_photo =
        decode_real_camera_jpeg("aloeL.jpg", &fs::read(dir.join("aloeL.jpg")).unwrap(), None);
    let right_photo =
        decode_real_camera_jpeg("aloeR.jpg", &fs::read(dir.join("aloeR.jpg")).unwrap(), None);
    let l_small = resize_area_gray(&rgb_to_gray_rec709(&left_photo.rgb).unwrap(), 160, 138);
    let r_small = resize_area_gray(&rgb_to_gray_rec709(&right_photo.rgb).unwrap(), 160, 138);
    let disp = stereo_sgm(
        &l_small,
        &r_small,
        SgmConfig {
            min_disp: 0,
            num_disp: 32,
            lr_check_max_diff: Some(1.5),
            ..SgmConfig::default()
        },
    );
    let valid: Vec<f32> = disp.iter().copied().filter(|d| d.is_finite()).collect();
    let cov = valid.len() as f64 / disp.len() as f64;
    let mean_d = valid.iter().sum::<f32>() / valid.len() as f32;
    println!(
        "[tier1 OpenCV aloeL/R 160x138] SGM valid={}/{} ({:.1}%) mean_disp={:.2} px",
        valid.len(),
        disp.len(),
        cov * 100.0,
        mean_d
    );
    assert!(
        cov > 0.45,
        "low valid disparity coverage on real Aloe stereo: {cov}"
    );
    assert!(
        mean_d > 1.0 && mean_d < 30.0,
        "unrealistic Aloe mean disparity: {mean_d}"
    );
}

// ============================================================================
// Tier 2: Opt-in real photogrammetry benchmarks (run scripts/fetch_datasets.py)
// ============================================================================

#[test]
#[ignore = "run scripts/fetch_datasets.py --tier 2 first"]
fn tier2_bal_full_ladybug_49_cameras_7776_points() {
    let path = tier2_dir()
        .join("bal_ladybug_49")
        .join("problem-49-7776-pre.txt");
    let raw = fs::read_to_string(&path).expect("missing BAL ladybug-49");
    let base = BalProblem::parse_str(&raw).expect("parse BAL ladybug-49");
    let init_rms = bal_rms_px(&base);
    println!(
        "[tier2 BAL ladybug-49] cams={} pts={} obs={} init_rms={init_rms:.4} px",
        base.poses.len(),
        base.points.len(),
        base.observations.len()
    );
    for (name, kind) in [("DenseCholesky", 0), ("SparseLu", 1), ("IterativePcg", 2)] {
        let mut p = base.clone();
        let t0 = Instant::now();
        let rep = match kind {
            0 => p.solve_with(DenseCholesky, 10).unwrap(),
            1 => p.solve_with(SparseLu, 10).unwrap(),
            _ => p.solve_with(IterativePcg::default(), 10).unwrap(),
        };
        let dt = t0.elapsed();
        let post_rms = bal_rms_px(&p);
        println!(
            "  {name}: final_rms={post_rms:.4} px iters={} elapsed={:.2}s",
            rep.iterations,
            dt.as_secs_f64()
        );
        assert!(post_rms.is_finite() && post_rms < init_rms);
    }
}

#[test]
#[ignore = "run scripts/fetch_datasets.py --tier 2 first"]
#[allow(clippy::too_many_lines)]
fn tier2_openmvg_sceaux_castle_11_exif_photos_sfm() {
    let dir = tier2_dir().join("openmvg_sceaux_castle");
    let mut db = SensorDatabase::new();
    // KODAK Z612 ZOOM DIGITAL CAMERA (5.85mm / 35mm-eq 35.0mm -> ~6.02mm effective sensor width)
    db.insert(
        "KODAK Z612 ZOOM DIGITAL CAMERA",
        Length::from_unit::<Millimeter>(6.02),
    );

    let mut photos = Vec::new();
    let mut grays = Vec::new();
    let mut exif_ok = 0usize;
    let mut decoded_indices = Vec::new();
    for i in 0..11 {
        let name = format!("100_{}.JPG", 7100 + i);
        let bytes = fs::read(dir.join(&name)).expect("missing Sceaux Castle JPEG");
        let raw_exif = extract_exif_app1(&bytes)
            .and_then(parse_optical_exif)
            .unwrap_or_default();
        if raw_exif.make.is_some() && raw_exif.focal_length.is_some() {
            exif_ok += 1;
        }
        let photo = decode_real_camera_jpeg(&name, &bytes, Some(640));
        if i == 0 {
            let f_px = photo.focal_estimate_px(&db);
            println!(
                "[tier2 SceauxCastle] 100_7100.JPG make={:?} model={:?} fl={:?} 35mm={:?} f_px@640={f_px:.2}",
                photo.exif.make,
                photo.exif.model,
                photo.exif.focal_length.map(|l| l.in_unit::<Millimeter>()),
                photo
                    .exif
                    .focal_length_35mm
                    .map(|l| l.in_unit::<Millimeter>()),
            );
        }
        decoded_indices.push(7100 + i);
        grays.push(rgb_to_gray_rec709(&photo.rgb).unwrap());
        photos.push(photo);
    }
    assert_eq!(exif_ok, 11, "expected EXIF metadata on all 11 Kodak JPEGs");
    assert_eq!(
        photos.len(),
        11,
        "expected all 11/11 Sceaux Castle JPEGs decoded natively"
    );

    // Focal length from real Kodak Z612 EXIF (5.85 mm / 6.02 mm sensor width * 640 px ≈ 621.9 px)
    let f_px = photos[0].focal_estimate_px(&db);
    let cam = Pinhole::try_new(
        f_px,
        f_px,
        f64::from(grays[0].width()) * 0.5,
        f64::from(grays[0].height()) * 0.5,
    )
    .unwrap();

    // Consecutive-pair SIFT + essential matrix verification
    let feats: Vec<_> = grays
        .iter()
        .map(|g| extract_sift(g, 2, 10.0, &FullFrame))
        .collect();
    let mut pairs_ok = 0usize;
    let total_pairs = feats.len() - 1;
    for i in 0..total_pairs {
        let d1: Vec<_> = feats[i].iter().map(|f| f.descriptor).collect();
        let d2: Vec<_> = feats[i + 1].iter().map(|f| f.descriptor).collect();
        let ms = match_descriptors::<[u8; 128], L1Sift128>(&d1, &d2, 2500, 0.8);
        let x1: Vec<Vector2<f64>> = ms
            .iter()
            .filter_map(|m| {
                let kp = &feats[i][m.query_idx].keypoint;
                let p = cam.unproject(leto::Point2::new(kp.x, kp.y))?;
                Some(Vector2::new(p.x / p.z, p.y / p.z))
            })
            .collect();
        let x2: Vec<Vector2<f64>> = ms
            .iter()
            .filter_map(|m| {
                let kp = &feats[i + 1][m.train_idx].keypoint;
                let p = cam.unproject(leto::Point2::new(kp.x, kp.y))?;
                Some(Vector2::new(p.x / p.z, p.y / p.z))
            })
            .collect();
        if x1.len() >= 12
            && x1.len() == x2.len()
            && let Some((e, inl)) = find_essential_ransac(&x1, &x2, 0.005, 42 + i as u64)
        {
            let _ = essential_8pt(&x1, &x2);
            let _ = e;
            println!(
                "  pair 100_{}->100_{}: kps=({}, {}) matches={} E_inliers={}",
                decoded_indices[i],
                decoded_indices[i + 1],
                feats[i].len(),
                feats[i + 1].len(),
                ms.len(),
                inl.len()
            );
            if inl.len() >= 12 {
                pairs_ok += 1;
            }
        }
    }
    assert!(
        pairs_ok >= 7,
        "expected >= 7/{total_pairs} strong consecutive Sceaux Castle pairs, got {pairs_ok}"
    );

    // End-to-end marker-free self-calibrating incremental SfM across all 11 views.
    let descs: Vec<Vec<[u8; 128]>> = feats
        .iter()
        .map(|fs| fs.iter().map(|f| f.descriptor).collect())
        .collect();
    let mut all_matches = Vec::new();
    for i in 0..feats.len() {
        for j in (i + 1)..(i + 4).min(feats.len()) {
            let ms = match_descriptors::<[u8; 128], L1Sift128>(&descs[i], &descs[j], 2500, 0.8);
            for m in ms {
                all_matches.push((i, m.query_idx, j, m.train_idx, m.distance));
            }
        }
    }
    let view_sizes: Vec<usize> = feats.iter().map(Vec::len).collect();
    let raw_tracks = build_tracks(&view_sizes, &all_matches, 2);
    let tracks_px: Vec<Vec<(usize, [f64; 2])>> = raw_tracks
        .iter()
        .map(|t| {
            t.iter()
                .map(|&(vi, ki)| (vi, [feats[vi][ki].keypoint.x, feats[vi][ki].keypoint.y]))
                .collect()
        })
        .collect();
    let init_cam = SimpleRadial::try_new(
        f_px,
        f64::from(grays[0].width()) * 0.5,
        f64::from(grays[0].height()) * 0.5,
        0.0,
    )
    .unwrap();
    let anchors = vec![None; grays.len()];
    let (_scene, sfm_rep) = run_incremental_sfm(
        init_cam,
        &tracks_px,
        grays.len(),
        &anchors,
        DenseCholesky,
        IncrementalSfmConfig::default(),
    )
    .expect("SceauxCastle incremental SfM");
    println!(
        "[tier2 SceauxCastle IncrementalSfM] reg={}/{} pts={} rms={:.3} px f={:.2} k1={:.4}",
        sfm_rep.registered_views,
        grays.len(),
        sfm_rep.num_points,
        sfm_rep.final_rms_px,
        sfm_rep.refined_camera.f,
        sfm_rep.refined_camera.k1
    );
    assert_eq!(sfm_rep.registered_views, grays.len());
    assert!(sfm_rep.num_points >= 1500 && sfm_rep.final_rms_px < 1.5);
}

#[test]
#[ignore = "run scripts/fetch_datasets.py --tier 2 first"]
fn tier2_middlebury_2014_motorcycle_stereo_sgm_vs_pfm_gt() {
    let base = tier2_dir().join("middlebury_2014_motorcycle");
    let sub = if base.join("Motorcycle-perfect").exists() {
        base.join("Motorcycle-perfect")
    } else {
        base
    };
    let (full_w, full_h, full_ndisp) = parse_middlebury_calib_width(&sub.join("calib.txt"));
    let (pw, ph, gt_full) = parse_pfm(&sub.join("disp0.pfm"));
    assert_eq!((pw, ph), (full_w, full_h));

    // Downscale 8x -> ~370x250 so 8-path SGM runs fast with full calibrated disparity scaling
    let factor = 8usize;
    let sw = (full_w / factor) as u32;
    let sh = (full_h / factor) as u32;
    let num_disp = (full_ndisp / factor + 4).max(32);

    let l_full = decode_png_gray(&sub.join("im0.png"));
    let r_full = decode_png_gray(&sub.join("im1.png"));
    let l = resize_area_gray(&l_full, sw, sh);
    let r = resize_area_gray(&r_full, sw, sh);

    let t0 = Instant::now();
    let pred = stereo_sgm(
        &l,
        &r,
        SgmConfig {
            min_disp: 0,
            num_disp,
            lr_check_max_diff: Some(1.5),
            ..SgmConfig::default()
        },
    );
    let dt = t0.elapsed();

    let mut abs_errs = Vec::new();
    let mut bad1 = 0usize;
    let mut bad2 = 0usize;
    let mut gt_valid = 0usize;
    for y in 0..sh as usize {
        for x in 0..sw as usize {
            let g = gt_full[(y * factor + factor / 2) * full_w + (x * factor + factor / 2)];
            if !g.is_finite() || g <= 0.0 || g > full_ndisp as f32 {
                continue;
            }
            gt_valid += 1;
            let p = pred[y * sw as usize + x];
            if !p.is_finite() {
                continue;
            }
            let e = (p - g / factor as f32).abs();
            abs_errs.push(e);
            if e > 1.0 {
                bad1 += 1;
            }
            if e > 2.0 {
                bad2 += 1;
            }
        }
    }
    let epe = abs_errs.iter().sum::<f32>() / abs_errs.len() as f32;
    let cov = abs_errs.len() as f64 / gt_valid as f64;
    let bad1_pct = bad1 as f64 / abs_errs.len() as f64 * 100.0;
    let bad2_pct = bad2 as f64 / abs_errs.len() as f64 * 100.0;
    println!(
        "[tier2 Middlebury 2014 Motorcycle {sw}x{sh} d={num_disp}] cov={:.1}% EPE={epe:.3} px bad-1={bad1_pct:.2}% bad-2={bad2_pct:.2}% elapsed={:.2}s",
        cov * 100.0,
        dt.as_secs_f64()
    );
    assert!(cov > 0.70 && epe < 1.2 && bad2_pct < 12.0);
}

#[test]
#[ignore = "run scripts/fetch_datasets.py --tier 2 first"]
fn tier2_middlebury_temple_ring_calibrated_multiview() {
    let dir = tier2_dir()
        .join("middlebury_temple_ring")
        .join("templeRing");
    let views = parse_temple_par(&dir.join("templeR_par.txt"));
    let load = |idx: usize| -> GrayImage { decode_png_gray(&dir.join(&views[idx].0)) };
    let (i0, i1, i2) = (0, 2, 4);
    let (g0, g1, _g2) = (load(i0), load(i1), load(i2));
    let (c0, p0) = (views[i0].1, views[i0].2);
    let (c1, p1) = (views[i1].1, views[i1].2);
    let (c2, p2) = (views[i2].1, views[i2].2);

    let f0 = extract_sift(&g0, 2, 8.0, &FullFrame);
    let f1 = extract_sift(&g1, 2, 8.0, &FullFrame);
    let d0: Vec<_> = f0.iter().map(|f| f.descriptor).collect();
    let d1: Vec<_> = f1.iter().map(|f| f.descriptor).collect();
    let ms = match_descriptors::<[u8; 128], L1Sift128>(&d0, &d1, 2500, 0.8);

    let mut tri_pts = Vec::new();
    let mut reproj_errs = Vec::new();
    for m in &ms {
        let kp0 = &f0[m.query_idx].keypoint;
        let kp1 = &f1[m.train_idx].keypoint;
        let Some(r0) = c0.unproject(leto::Point2::new(kp0.x, kp0.y)) else {
            continue;
        };
        let Some(r1) = c1.unproject(leto::Point2::new(kp1.x, kp1.y)) else {
            continue;
        };
        let Some(pt) = triangulate_two_view(
            &p0,
            Vector2::new(r0.x / r0.z, r0.y / r0.z),
            &p1,
            Vector2::new(r1.x / r1.z, r1.y / r1.z),
        ) else {
            continue;
        };
        if let (Some(u0), Some(u1), Some(u2)) = (
            c0.project(p0.transform_point(pt)),
            c1.project(p1.transform_point(pt)),
            c2.project(p2.transform_point(pt)),
        ) {
            let e0 = (u0.x - kp0.x).hypot(u0.y - kp0.y);
            let e1 = (u1.x - kp1.x).hypot(u1.y - kp1.y);
            if e0 < 2.0 && e1 < 2.0 && u2.x >= 0.0 && u2.y >= 0.0 {
                tri_pts.push(pt);
                reproj_errs.push(0.5 * (e0 + e1));
            }
        }
    }
    let mean_err = reproj_errs.iter().sum::<f64>() / reproj_errs.len() as f64;
    println!(
        "[tier2 Middlebury templeRing views ({i0},{i1},{i2})] matches={} inlier_3d_pts={} mean_reproj={mean_err:.3} px",
        ms.len(),
        tri_pts.len()
    );
    assert!(tri_pts.len() >= 10 && mean_err < 1.5);
}

#[test]
#[ignore = "run scripts/fetch_datasets.py --tier 2 first"]
fn tier2_bop_tless_cad_device_localization() {
    let dir = tier2_dir().join("bop_tless_models").join("models_cad");
    let gt_pose = CameraPose::new(
        so3_exp(Vector3::new(0.12, -0.18, 0.09)),
        Vector3::new(14.0, -9.0, 22.0),
    );
    let mut rng = DeterministicRng::new(2026);
    for obj in [1, 5, 10] {
        let path = dir.join(format!("obj_{obj:06}.ply"));
        let bytes = fs::read(&path).expect("missing T-LESS PLY");
        let mesh = read_ply(bytes.as_slice()).expect("gaia read_ply on T-LESS CAD");
        let n = mesh.vertices.len();
        let stride = (n / 350).max(1);
        let mut cad_pts = Vec::new();
        let mut scene = Vec::new();
        for i in (0..n).step_by(stride) {
            let v = mesh.vertices.get(VertexId(i as u32));
            let p = Vector3::new(v.position.x, v.position.y, v.position.z);
            let nm = Vector3::new(v.normal.x, v.normal.y, v.normal.z);
            let nm_len = nm.norm();
            if !nm_len.is_finite() || nm_len < 1e-6 {
                continue;
            }
            let n_unit = nm * (1.0 / nm_len);
            let pw = gt_pose.transform_point(p);
            let nw = gt_pose.r * n_unit;
            // Small synthetic measurement jitter (±0.1 mm)
            let noise = Vector3::new(
                (rng.next_f64() - 0.5) * 0.2,
                (rng.next_f64() - 0.5) * 0.2,
                (rng.next_f64() - 0.5) * 0.2,
            );
            cad_pts.push(p);
            scene.push(SurfacePoint {
                xyz: [pw.x + noise.x, pw.y + noise.y, pw.z + noise.z],
                normal: [nw.x, nw.y, nw.z],
            });
        }
        let init = CameraPose::new(
            gt_pose.r * so3_exp(Vector3::new(0.06, -0.05, 0.04)),
            gt_pose.t + Vector3::new(2.5, -1.8, 1.2),
        );
        let rep = localize_device_from_cad(
            &cad_pts,
            &scene,
            init,
            15.0,
            Length::from_unit::<Millimeter>(0.5),
        )
        .expect("localize_device_from_cad");
        let (pose_pl, rms_pl, _) = icp_align(
            &PointToPlane::new(HuberLoss { delta: 1.0 }),
            &cad_pts,
            &scene,
            init,
            15.0,
            40,
        )
        .expect("PointToPlane ICP");
        let t_err_pt = (rep.pose.t - gt_pose.t).norm();
        let r_err_pt = rot_err_deg(&rep.pose.r, &gt_pose.r);
        let t_err_pl = (pose_pl.t - gt_pose.t).norm();
        let r_err_pl = rot_err_deg(&pose_pl.r, &gt_pose.r);
        println!(
            "[tier2 BOP T-LESS obj_{obj:06}] verts={n} sampled={} | Pt2Pt: t={t_err_pt:.3}mm r={r_err_pt:.3}° rms={:.3}mm | Pt2Pl: t={t_err_pl:.3}mm r={r_err_pl:.3}° rms={rms_pl:.3}mm",
            cad_pts.len(),
            rep.rms_error.in_unit::<Millimeter>()
        );
        assert!(
            t_err_pl < 0.5 && r_err_pl < 0.5,
            "PointToPlane ICP error too large on obj_{obj}"
        );
    }
}

#[cfg(feature = "coeus")]
fn eval_homography_corner_err(
    f1: &[theia::features::CoeusLearnedFeature],
    f2: &[theia::features::CoeusLearnedFeature],
    matches: &[theia::features::CoeusMatch],
    scale: f64,
    h_gt: &FixedMatrix<f64, 3, 3>,
) -> (usize, f64) {
    let src: Vec<_> = matches
        .iter()
        .map(|m| {
            Vector2::new(
                f1[m.query_idx].keypoint.x * scale,
                f1[m.query_idx].keypoint.y * scale,
            )
        })
        .collect();
    let dst: Vec<_> = matches
        .iter()
        .map(|m| {
            Vector2::new(
                f2[m.train_idx].keypoint.x * scale,
                f2[m.train_idx].keypoint.y * scale,
            )
        })
        .collect();
    let (h_est, inliers) = find_homography_ransac(&src, &dst, 3.0, 42).expect("homography RANSAC");
    let errs: Vec<f64> = [[100.0, 80.0], [300.0, 80.0], [300.0, 240.0], [100.0, 240.0]]
        .into_iter()
        .map(|[x, y]| {
            let gt = project_h(h_gt, x, y);
            let es = project_h(&h_est, x, y);
            (gt[0] - es[0]).hypot(gt[1] - es[1])
        })
        .collect();
    (inliers.len(), errs.iter().sum::<f64>() / errs.len() as f64)
}

#[cfg(feature = "coeus")]
#[test]
#[ignore = "run scripts/fetch_datasets.py --dataset learned_vision_onnx or set THEIA_ONNX_CACHE"]
fn tier2_coeus_real_superpoint_lightglue_and_xfeat_on_graf() {
    use theia::features::{
        CoeusExtractorConfig, CoeusFeatureExtractor, CoeusFeatureMatcher, CoeusInputFormat,
        CoeusMatcherConfig, CoeusOutputMode, match_learned_descriptors,
    };

    let onnx_dir = std::env::var("THEIA_ONNX_CACHE")
        .map_or_else(|_| tier2_dir().join("learned_vision_onnx"), PathBuf::from);
    let graf_dir = tier1_dir().join("opencv_graf");
    let g1 = decode_png_gray(&graf_dir.join("graf1.png"));
    let g3 = decode_png_gray(&graf_dir.join("graf3.png"));
    let h_gt = parse_opencv_matrix_xml(&fs::read_to_string(graf_dir.join("H1to3p.xml")).unwrap());

    // 1. Real SuperPoint + LightGlue end-to-end on graf1 -> graf3 (400x320)
    let mut sp_cfg = CoeusExtractorConfig::xfeat_sparse_defaults();
    sp_cfg.max_keypoints = 512;
    let mut sp = CoeusFeatureExtractor::from_file(onnx_dir.join("superpoint.onnx"), sp_cfg)
        .expect("load real superpoint.onnx on coeus-nn");
    let f1 = sp.extract_gray(&g1, &FullFrame).expect("sp graf1");
    let f3 = sp.extract_gray(&g3, &FullFrame).expect("sp graf3");
    assert!(f1.len() >= 100 && f3.len() >= 100);

    let mut lg = CoeusFeatureMatcher::from_file(
        onnx_dir.join("superpoint_lightglue.onnx"),
        CoeusMatcherConfig::default(),
    )
    .expect("load real superpoint_lightglue.onnx on coeus-nn");
    let lg_matches = lg
        .match_features(&f1, g1.dimensions(), &f3, g3.dimensions())
        .expect("lightglue match graf1->graf3");
    let (lg_inliers, mean_corner_err) =
        eval_homography_corner_err(&f1, &f3, &lg_matches, 1.0, &h_gt);
    println!(
        "[tier2 Coeus SuperPoint+LightGlue graf1->graf3] kps=({}, {}) matches={} inliers={lg_inliers} corner_err={mean_corner_err:.3} px",
        f1.len(),
        f3.len(),
        lg_matches.len(),
    );
    assert!(lg_inliers >= 50 && mean_corner_err < 3.0);

    // 2. Real XFeat extraction + mutual-NN matching on graf1 -> graf3
    // (XFeat-ONNX V1.0.0 uses a fixed 800x640 internal coordinate grid; feed 2x resized 800x640
    // and scale coordinates back 0.5x to compare directly against H1to3p.)
    let g1_800 = theia::imgproc::resize::<_, theia::imgproc::AreaOr>(&g1, 800, 640);
    let g3_800 = theia::imgproc::resize::<_, theia::imgproc::AreaOr>(&g3, 800, 640);
    let xf_cfg = CoeusExtractorConfig {
        input_format: CoeusInputFormat::RgbF32,
        output_mode: CoeusOutputMode::SparseTensors {
            keypoints_name: Some("keypoints".to_owned()),
            scores_name: Some("scores".to_owned()),
            descriptors_name: Some("descriptors".to_owned()),
        },
        divisible_by: 32,
        max_keypoints: 1024,
        ..CoeusExtractorConfig::rgb_sparse_defaults()
    };
    let mut xf = CoeusFeatureExtractor::from_file(onnx_dir.join("xfeat.onnx"), xf_cfg)
        .expect("load real xfeat.onnx on coeus-nn");
    let xf1 = xf.extract_gray(&g1_800, &FullFrame).expect("xfeat graf1");
    let xf3 = xf.extract_gray(&g3_800, &FullFrame).expect("xfeat graf3");
    let xf_matches = match_learned_descriptors(&xf1, &xf3, 1.0, 0.92);
    let (xf_inliers, x_mean_err) = eval_homography_corner_err(&xf1, &xf3, &xf_matches, 0.5, &h_gt);
    println!(
        "[tier2 Coeus XFeat graf1->graf3] kps=({}, {}) matches={} inliers={xf_inliers} corner_err={x_mean_err:.3} px",
        xf1.len(),
        xf3.len(),
        xf_matches.len(),
    );
    assert!(xf_inliers >= 25 && x_mean_err < 5.0);
}

#[test]
#[ignore = "requires middlebury_dino_ring in tier2 cache"]
fn tier2_middlebury_dino_ring_calibrated_mvs_and_tsdf_mesh() {
    let dir = tier2_dir().join("middlebury_dino_ring").join("dinoRing");
    let views = parse_temple_par(&dir.join("dinoR_par.txt"));
    let n_sel = 12usize;
    let step = views.len() / n_sel;
    let imgs: Vec<GrayImage> = (0..n_sel)
        .map(|i| resize_area_gray(&decode_png_gray(&dir.join(&views[i * step].0)), 320, 240))
        .collect();
    let cam0 = views[0].1;
    let half_cam =
        Pinhole::try_new(cam0.fx * 0.5, cam0.fy * 0.5, cam0.cx * 0.5, cam0.cy * 0.5).unwrap();
    let mut ws = PatchMatchWorkspace::new();
    let mut tsdf = SparseTsdfVolume::new(SparseTsdfConfig {
        voxel_size: 0.0025,
        truncation: 0.010,
        max_blocks: 16_384,
        max_weight: 64.0,
    });
    let mut total_valid = 0usize;
    for i in 0..n_sel {
        let src_ids = [
            (i + n_sel - 2) % n_sel,
            (i + n_sel - 1) % n_sel,
            (i + 1) % n_sel,
            (i + 2) % n_sel,
        ];
        let srcs: Vec<SourceView<'_>> = src_ids
            .iter()
            .map(|&s| SourceView {
                image: &imgs[s],
                pose: views[s * step].2,
            })
            .collect();
        let res = patchmatch_mvs_with_workspace(
            &half_cam,
            &imgs[i],
            &views[i * step].2,
            &srcs,
            &FullFrame,
            PatchMatchConfig {
                min_depth: 0.45,
                max_depth: 0.85,
                patch_radius: 3,
                iterations: 3,
                min_zncc: 0.5,
                seed: 77 + i as u64,
                ..PatchMatchConfig::default()
            },
            &mut ws,
        );
        total_valid += res.depth.iter().filter(|d| d.is_finite()).count();
        tsdf.integrate(&half_cam, &views[i * step].2, &res.depth, 320, 240);
    }
    let mesh = tsdf.extract_mesh(2.0);
    println!(
        "[tier2 Middlebury dinoRing 12-view MVS+TSDF] valid_depth_px={total_valid} blocks={} verts={} faces={}",
        tsdf.allocated_blocks(),
        mesh.vertices.len(),
        mesh.faces.len()
    );
    assert!(total_valid > 10_000 && mesh.faces.len() > 2_000);
}

#[test]
#[ignore = "requires middlebury_2003_cones and middlebury_2003_teddy in tier2 cache"]
fn tier2_middlebury_2003_cones_and_teddy_stereo_sgm() {
    for (label, folder) in [
        ("Cones", "middlebury_2003_cones"),
        ("Teddy", "middlebury_2003_teddy"),
    ] {
        let dir = tier2_dir().join(folder);
        let l = decode_png_gray(&dir.join("im2.png"));
        let r = decode_png_gray(&dir.join("im6.png"));
        let gt = decode_png_gray(&dir.join("disp2.png"));
        let t0 = Instant::now();
        let pred = stereo_sgm(
            &l,
            &r,
            SgmConfig {
                min_disp: 0,
                num_disp: 64,
                lr_check_max_diff: Some(1.5),
                ..SgmConfig::default()
            },
        );
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut errs = Vec::new();
        let (mut bad1, mut bad2, mut gt_valid) = (0usize, 0usize, 0usize);
        for (i, &g_u8) in gt.as_raw().iter().enumerate() {
            if g_u8 == 0 {
                continue;
            }
            gt_valid += 1;
            let p = pred[i];
            if !p.is_finite() {
                continue;
            }
            let e = (p - f32::from(g_u8) * 0.25).abs();
            errs.push(e);
            if e > 1.0 {
                bad1 += 1;
            }
            if e > 2.0 {
                bad2 += 1;
            }
        }
        let epe = errs.iter().sum::<f32>() / errs.len() as f32;
        let cov = errs.len() as f64 / gt_valid as f64 * 100.0;
        let bad1_pct = bad1 as f64 / errs.len() as f64 * 100.0;
        let bad2_pct = bad2 as f64 / errs.len() as f64 * 100.0;
        println!(
            "[tier2 Middlebury 2003 {label} {}x{} d=64] cov={cov:.1}% EPE={epe:.3} px bad-1={bad1_pct:.2}% bad-2={bad2_pct:.2}% elapsed={dt_ms:.1} ms",
            l.width(),
            l.height()
        );
        assert!(cov > 80.0 && epe < 1.0 && bad2_pct < 8.0);
    }
}

fn run_outdoor_exif_sfm_proof(
    label: &str,
    dir: &Path,
    files: &[String],
    pair_window: usize,
    min_pts: usize,
    max_rms: f64,
) {
    let db = SensorDatabase::new();
    let mut grays = Vec::with_capacity(files.len());
    let mut focal_px = 640.0;
    for (i, name) in files.iter().enumerate() {
        let bytes = fs::read(dir.join(name)).expect(label);
        let photo = decode_real_camera_jpeg(name, &bytes, Some(640));
        if i == 0 {
            focal_px = photo.focal_estimate_px(&db);
        }
        grays.push(rgb_to_gray_rec709(&photo.rgb).unwrap());
    }
    let feats: Vec<_> = grays
        .iter()
        .map(|g| extract_sift(g, 2, 10.0, &FullFrame))
        .collect();
    let descs: Vec<Vec<[u8; 128]>> = feats
        .iter()
        .map(|fs| fs.iter().map(|f| f.descriptor).collect())
        .collect();
    let mut matches = Vec::new();
    for i in 0..grays.len() {
        let j_end = (i + pair_window).min(grays.len());
        for j in (i + 1)..j_end {
            let ms = match_descriptors::<[u8; 128], L1Sift128>(&descs[i], &descs[j], 2500, 0.8);
            for m in ms {
                matches.push((i, m.query_idx, j, m.train_idx, m.distance));
            }
        }
    }
    let sizes: Vec<usize> = feats.iter().map(Vec::len).collect();
    let tracks: Vec<Vec<(usize, [f64; 2])>> = build_tracks(&sizes, &matches, 2)
        .iter()
        .map(|t| {
            t.iter()
                .map(|&(vi, ki)| (vi, [feats[vi][ki].keypoint.x, feats[vi][ki].keypoint.y]))
                .collect()
        })
        .collect();
    let cam = SimpleRadial::try_new(
        focal_px,
        f64::from(grays[0].width()) * 0.5,
        f64::from(grays[0].height()) * 0.5,
        0.0,
    )
    .unwrap();
    let (_scene, rep) = run_incremental_sfm(
        cam,
        &tracks,
        grays.len(),
        &vec![None; grays.len()],
        DenseCholesky,
        IncrementalSfmConfig::default(),
    )
    .expect(label);
    println!(
        "[tier2 {label}] reg={}/{} pts={} rms={:.3} px f={:.2} k1={:.4}",
        rep.registered_views,
        grays.len(),
        rep.num_points,
        rep.final_rms_px,
        rep.refined_camera.f,
        rep.refined_camera.k1
    );
    assert_eq!(rep.registered_views, grays.len());
    assert!(rep.num_points >= min_pts && rep.final_rms_px < max_rms);
}

#[test]
#[ignore = "requires opensfm_lund and alicevision_monstree_mini6 in tier2 cache"]
fn tier2_opensfm_lund_and_alicevision_monstree_marker_free_sfm() {
    // 1. Mapillary OpenSfM Lund Cathedral (12 views)
    let lund_files: Vec<String> = (1..=12).map(|i| format!("{i:02}.jpg")).collect();
    run_outdoor_exif_sfm_proof(
        "OpenSfM Lund",
        &tier2_dir().join("opensfm_lund"),
        &lund_files,
        4,
        800,
        2.5,
    );

    // 2. AliceVision Monstree mini6 (6 outdoor iPhone 7 views)
    let mon_files: Vec<String> = [
        "IMG_1024.JPG",
        "IMG_1026.JPG",
        "IMG_1028.JPG",
        "IMG_1030.JPG",
        "IMG_1032.JPG",
        "IMG_1040.JPG",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    run_outdoor_exif_sfm_proof(
        "AliceVision Monstree",
        &tier2_dir().join("alicevision_monstree_mini6"),
        &mon_files,
        mon_files.len(),
        1000,
        1.5,
    );
}

#[test]
#[ignore = "requires bal_trafalgar_21, bal_dubrovnik_16, bal_venice_52, bal_ladybug_138 in tier2 cache"]
fn tier2_bal_multi_scene_large_scale_schur_ba() {
    for (name, rel) in [
        ("trafalgar-21", "bal_trafalgar_21/problem-21-11315-pre.txt"),
        ("dubrovnik-16", "bal_dubrovnik_16/problem-16-22106-pre.txt"),
        ("venice-52", "bal_venice_52/problem-52-64053-pre.txt"),
        ("ladybug-138", "bal_ladybug_138/problem-138-19878-pre.txt"),
    ] {
        let raw = fs::read_to_string(tier2_dir().join(rel)).expect(name);
        let mut prob = BalProblem::parse_str(&raw).expect(name);
        let t0 = Instant::now();
        let rep = prob.solve_with(DenseCholesky, 10).expect(name);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[tier2 BAL {name}] cams={} pts={} obs={} rms: {:.4} -> {:.4} px (iters={}) elapsed={dt_ms:.1} ms",
            prob.poses.len(),
            prob.points.len(),
            prob.observations.len(),
            rep.initial_rms_px,
            rep.final_rms_px,
            rep.iterations
        );
        assert!(
            rep.final_rms_px.is_finite() && rep.final_rms_px < rep.initial_rms_px * 0.5,
            "BAL {name} failed to reduce RMS: {rep:?}"
        );
    }
}

#[test]
#[ignore = "requires middlebury_2005_art in tier2 cache"]
fn tier2_middlebury_2005_art_stereo_sgm() {
    let dir = tier2_dir().join("middlebury_2005_art").join("Art");
    let l = decode_png_gray(&dir.join("view1.png"));
    let r = decode_png_gray(&dir.join("view5.png"));
    let gt = decode_png_gray(&dir.join("disp1.png"));
    let t0 = Instant::now();
    let pred = stereo_sgm(
        &l,
        &r,
        SgmConfig {
            min_disp: 0,
            num_disp: 80,
            lr_check_max_diff: Some(1.5),
            ..SgmConfig::default()
        },
    );
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut errs = Vec::new();
    let (mut bad1, mut bad2, mut gt_valid) = (0usize, 0usize, 0usize);
    for (i, &g_u8) in gt.as_raw().iter().enumerate() {
        if g_u8 == 0 {
            continue;
        }
        gt_valid += 1;
        let p = pred[i];
        if !p.is_finite() {
            continue;
        }
        let e = (p - f32::from(g_u8) / 3.0).abs();
        errs.push(e);
        if e > 1.0 {
            bad1 += 1;
        }
        if e > 2.0 {
            bad2 += 1;
        }
    }
    let epe = errs.iter().sum::<f32>() / errs.len() as f32;
    let cov = errs.len() as f64 / gt_valid as f64 * 100.0;
    let bad1_pct = bad1 as f64 / errs.len() as f64 * 100.0;
    let bad2_pct = bad2 as f64 / errs.len() as f64 * 100.0;
    println!(
        "[tier2 Middlebury 2005 Art {}x{} d=80] cov={cov:.1}% EPE={epe:.3} px bad-1={bad1_pct:.2}% bad-2={bad2_pct:.2}% elapsed={dt_ms:.1} ms",
        l.width(),
        l.height()
    );
    assert!(cov > 70.0 && epe < 2.0 && bad2_pct < 12.0);
}

#[test]
#[ignore = "requires bal_trafalgar_257, bal_ladybug_372, bal_ladybug_1723 in tier2 cache"]
fn tier2_bal_block_sparse_csr_257_to_1723_cameras() {
    for (name, rel, max_iters) in [
        (
            "trafalgar-257",
            "bal_trafalgar_257/problem-257-65132-pre.txt",
            8usize,
        ),
        (
            "ladybug-372",
            "bal_ladybug_372/problem-372-47423-pre.txt",
            8usize,
        ),
        (
            "ladybug-1723",
            "bal_ladybug_1723/problem-1723-156502-pre.txt",
            5usize,
        ),
    ] {
        let raw = fs::read_to_string(tier2_dir().join(rel)).expect(name);
        let mut prob = BalProblem::parse_str(&raw).expect(name);
        let t0 = Instant::now();
        let rep = prob
            .solve_with(
                IterativePcg {
                    max_iterations: 300,
                    rel_tol: 1e-6,
                },
                max_iters,
            )
            .expect(name);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[tier2 BAL SparseCSR PCG {name}] cams={} pts={} obs={} rms: {:.4} -> {:.4} px (iters={}) elapsed={dt_ms:.1} ms",
            prob.poses.len(),
            prob.points.len(),
            prob.observations.len(),
            rep.initial_rms_px,
            rep.final_rms_px,
            rep.iterations
        );
        assert!(
            rep.final_rms_px.is_finite() && rep.final_rms_px < rep.initial_rms_px * 0.4,
            "BAL SparseCSR {name} failed to converge: {rep:?}"
        );
    }
}

#[test]
#[ignore = "requires middlebury_2005_moebius, middlebury_2005_dolls, middlebury_2006_bowling1 in tier2 cache"]
fn tier2_middlebury_2005_2006_sgm_hq() {
    for (label, rel, num_disp, max_epe, max_bad2) in [
        (
            "Moebius",
            "middlebury_2005_moebius/Moebius",
            80usize,
            1.5,
            10.0,
        ),
        ("Dolls", "middlebury_2005_dolls/Dolls", 80usize, 1.2, 8.0),
        (
            "Bowling1",
            "middlebury_2006_bowling1/Bowling1",
            80usize,
            2.5,
            18.0,
        ),
    ] {
        let dir = tier2_dir().join(rel);
        let l = decode_png_gray(&dir.join("view1.png"));
        let r = decode_png_gray(&dir.join("view5.png"));
        let gt = decode_png_gray(&dir.join("disp1.png"));
        let t0 = Instant::now();
        let pred = stereo_sgm(
            &l,
            &r,
            SgmConfig {
                num_disp,
                ..SgmConfig::high_quality()
            },
        );
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut errs = Vec::new();
        let (mut bad1, mut bad2, mut gt_valid) = (0usize, 0usize, 0usize);
        for (i, &g_u8) in gt.as_raw().iter().enumerate() {
            if g_u8 == 0 {
                continue;
            }
            gt_valid += 1;
            let p = pred[i];
            if !p.is_finite() {
                continue;
            }
            let e = (p - f32::from(g_u8) / 3.0).abs();
            errs.push(e);
            if e > 1.0 {
                bad1 += 1;
            }
            if e > 2.0 {
                bad2 += 1;
            }
        }
        let epe = errs.iter().sum::<f32>() / errs.len() as f32;
        let cov = errs.len() as f64 / gt_valid as f64 * 100.0;
        let bad1_pct = bad1 as f64 / errs.len() as f64 * 100.0;
        let bad2_pct = bad2 as f64 / errs.len() as f64 * 100.0;
        println!(
            "[tier2 Middlebury {label} {}x{} d={num_disp} HQ] cov={cov:.1}% EPE={epe:.3} px bad-1={bad1_pct:.2}% bad-2={bad2_pct:.2}% elapsed={dt_ms:.1} ms",
            l.width(),
            l.height()
        );
        assert!(
            cov > 55.0 && epe < max_epe && bad2_pct < max_bad2,
            "{label} regression: cov={cov:.1}% epe={epe:.3} bad2={bad2_pct:.2}%"
        );
    }
}

fn rec709_lum(c: [u8; 3]) -> f64 {
    0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
}

fn mean_lum(slice: &[[u8; 3]]) -> f64 {
    slice.iter().copied().map(rec709_lum).sum::<f64>() / slice.len().max(1) as f64
}

fn load_rgb_png(path: &Path) -> theia::core::RgbImage {
    let bytes = fs::read(path).expect("read PNG");
    let rgba = png::decode_rgba(&bytes, PNG_LIMITS).expect("consus-raster PNG decode");
    let (bw, bh) = rgba.dimensions();
    let mut rgb = Vec::with_capacity((bw * bh * 3) as usize);
    for p in rgba.pixels().chunks_exact(4) {
        rgb.extend_from_slice(&[p[0], p[1], p[2]]);
    }
    theia::core::RgbImage::from_raw(bw, bh, rgb).expect("valid RgbImage")
}

fn build_dolls_noise_images(
    lit_samples: &[[u8; 3]],
    dark_samples: &[[u8; 3]],
    offsets: &[i16],
) -> Vec<theia::core::RgbImage> {
    let n_lit = lit_samples.len();
    let n_dark = dark_samples.len();
    let img_w = (n_lit + 4 * n_dark) as u32;
    let put_dn = |dst: &mut [u8], c: [u8; 3], dn: i16| {
        dst[0] = (i16::from(c[0]) + dn).clamp(0, 255) as u8;
        dst[1] = (i16::from(c[1]) + dn).clamp(0, 255) as u8;
        dst[2] = (i16::from(c[2]) + dn).clamp(0, 255) as u8;
    };
    offsets
        .iter()
        .map(|&d| {
            let mut raw = vec![0u8; (img_w * 8 * 3) as usize];
            for y in 0..8usize {
                let row = y * img_w as usize;
                for (i, &c) in lit_samples.iter().enumerate() {
                    raw[(row + i) * 3..(row + i) * 3 + 3].copy_from_slice(&c);
                }
                for (i, &c) in dark_samples.iter().enumerate() {
                    put_dn(&mut raw[(row + n_lit + i) * 3..], c, 0);
                    put_dn(
                        &mut raw[(row + n_lit + n_dark + i) * 3..],
                        c,
                        d.clamp(-2, 2),
                    );
                    put_dn(
                        &mut raw[(row + n_lit + 2 * n_dark + i) * 3..],
                        c,
                        d.clamp(-4, 4),
                    );
                    put_dn(&mut raw[(row + n_lit + 3 * n_dark + i) * 3..], c, d);
                }
            }
            theia::core::RgbImage::from_raw(img_w, 8, raw).unwrap()
        })
        .collect()
}

fn sample_dolls_materials(path: &Path) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
    let bytes = fs::read(path).expect("read Dolls view1.png");
    let rgba = png::decode_rgba(&bytes, PNG_LIMITS).expect("consus-raster PNG decode");
    let (bw, bh) = rgba.dimensions();
    let (mut dark_samples, mut lit_samples) = (Vec::new(), Vec::new());
    let raw = rgba.pixels();
    for y in (0..bh).step_by(8) {
        for x in (0..bw).step_by(8) {
            let off = ((y * bw + x) * 4) as usize;
            let c = [raw[off], raw[off + 1], raw[off + 2]];
            let yl = rec709_lum(c);
            if (6.0..=30.0).contains(&yl) && dark_samples.len() < 32 {
                dark_samples.push(c);
            } else if yl >= 180.0 && lit_samples.len() < 64 {
                lit_samples.push(c);
            }
        }
    }
    (dark_samples, lit_samples)
}

#[test]
#[ignore = "requires middlebury_2005_dolls in tier2 cache"]
fn tier2_dolls_multimaterial_dark_albedo_noise() {
    use theia::mvs::{ColorView, VertexColorConfig, color_mesh_vertices_with_config};

    let (dark_samples, lit_samples) =
        sample_dolls_materials(&tier2_dir().join("middlebury_2005_dolls/Dolls/view1.png"));
    assert!(
        dark_samples.len() >= 16 && lit_samples.len() >= 32,
        "insufficient real Dolls dark/lit material samples: dark={} lit={}",
        dark_samples.len(),
        lit_samples.len()
    );
    let (n_lit, n_dark) = (lit_samples.len(), dark_samples.len());
    let img_w = (n_lit + 4 * n_dark) as u32;
    let cam = Pinhole::try_new(100.0, 100.0, f64::from(img_w) * 0.5, 4.0).unwrap();
    let pose = CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 100.0));
    let imgs = build_dolls_noise_images(&lit_samples, &dark_samples, &[-12, -6, 6, 12]);
    let views: Vec<_> = imgs
        .iter()
        .map(|rgb| ColorView {
            pose,
            cam: &cam,
            rgb,
            depth: None,
            depth_dims: (0, 0),
        })
        .collect();
    let verts: Vec<[f64; 3]> = (0..img_w)
        .map(|x| [f64::from(x) - f64::from(img_w) * 0.5, 0.0, 0.0])
        .collect();
    let norms = vec![[0.0, 0.0, -1.0]; verts.len()];
    let out = color_mesh_vertices_with_config(
        &verts,
        &norms,
        &views,
        VertexColorConfig::shadow_aware(0.1, 4.0),
    );
    let orig_dark_mean = mean_lum(&dark_samples);
    let clean_dark_mean = mean_lum(&out[n_lit..n_lit + n_dark]);
    let noisy2_dark_mean = mean_lum(&out[n_lit + n_dark..n_lit + 2 * n_dark]);
    let noisy4_dark_mean = mean_lum(&out[n_lit + 2 * n_dark..n_lit + 3 * n_dark]);
    let cast_dark_mean = mean_lum(&out[n_lit + 3 * n_dark..]);
    println!(
        "[tier2 Dolls multi-material dark-albedo n={n_dark}] orig_Y={orig_dark_mean:.2} clean_Y={clean_dark_mean:.2} noisy(±2DN)_Y={noisy2_dark_mean:.2} noisy(±4DN)_Y={noisy4_dark_mean:.2} cast(±12DN)_Y={cast_dark_mean:.2} delta={:.2}",
        cast_dark_mean - noisy4_dark_mean
    );
    assert!(
        (noisy2_dark_mean - clean_dark_mean).abs() < 0.25,
        "±2 DN noise drifted dark albedo away from clean baseline: clean={clean_dark_mean:.2} noisy2={noisy2_dark_mean:.2}"
    );
    assert!(
        noisy4_dark_mean < clean_dark_mean + 3.0,
        "±4 DN high-ISO read noise over-lifted dark albedo: clean={clean_dark_mean:.2} noisy4={noisy4_dark_mean:.2}"
    );
    assert!(
        cast_dark_mean > noisy4_dark_mean + 8.0,
        "expected cast shadow ({cast_dark_mean:.2}) > ±4 DN noisy dark albedo ({noisy4_dark_mean:.2}) + 8.0"
    );
}

#[derive(Default)]
struct IllumBucket {
    count: usize,
    raw_min: f64,
    raw_max: f64,
    def_y: f64,
    q68_y: f64,
    sh_y: f64,
    err_def: f64,
    err_sh: f64,
}

impl IllumBucket {
    fn push(&mut self, mn: f64, mx: f64, yd: f64, yq: f64, ys: f64) {
        self.count += 1;
        self.raw_min += mn;
        self.raw_max += mx;
        self.def_y += yd;
        self.q68_y += yq;
        self.sh_y += ys;
        self.err_def += (yd - mx).abs();
        self.err_sh += (ys - mx).abs();
    }
}

#[test]
#[ignore = "requires middlebury_2005_dolls_illum in tier2 cache"]
fn tier2_dolls_real_multi_illumination_shadow_vs_dark_albedo() {
    use theia::mvs::{ColorView, VertexColorConfig, color_mesh_vertices_with_config};

    let dir = tier2_dir().join("middlebury_2005_dolls_illum");
    let imgs: Vec<_> = ["illum1_view1.png", "illum2_view1.png", "illum3_view1.png"]
        .into_iter()
        .map(|name| load_rgb_png(&dir.join(name)))
        .collect();
    let (w, h) = imgs[0].dimensions();
    assert!(imgs.iter().all(|im| im.dimensions() == (w, h)));

    let cam = Pinhole::try_new(100.0, 100.0, 0.0, 0.0).expect("valid identity pinhole");
    let pose = CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 100.0));
    let views: Vec<_> = imgs
        .iter()
        .map(|rgb| ColorView {
            pose,
            cam: &cam,
            rgb,
            depth: None,
            depth_dims: (0, 0),
        })
        .collect();

    let mut verts = Vec::new();
    let mut raw_stats = Vec::new();
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            verts.push([f64::from(x), f64::from(y), 0.0]);
            let (mut mn, mut mx) = (f64::INFINITY, 0.0_f64);
            for im in &imgs {
                let p = im.pixel(x, y).expect("in-bounds pixel");
                let yl = rec709_lum([p[0], p[1], p[2]]);
                mn = mn.min(yl);
                mx = mx.max(yl);
            }
            raw_stats.push((mn, mx));
        }
    }
    let norms = vec![[0.0, 0.0, -1.0]; verts.len()];
    let out_def =
        color_mesh_vertices_with_config(&verts, &norms, &views, VertexColorConfig::default());
    let q68_cfg = VertexColorConfig {
        shadow_lift: 0.0,
        ..VertexColorConfig::shadow_aware(0.1, 4.0)
    };
    let out_q68 = color_mesh_vertices_with_config(&verts, &norms, &views, q68_cfg);
    let out_sh = color_mesh_vertices_with_config(
        &verts,
        &norms,
        &views,
        VertexColorConfig::shadow_aware(0.1, 4.0),
    );

    let (mut dark, mut cast) = (IllumBucket::default(), IllumBucket::default());
    for (i, &(mn, mx)) in raw_stats.iter().enumerate() {
        let (yd, yq, ys) = (
            rec709_lum(out_def[i]),
            rec709_lum(out_q68[i]),
            rec709_lum(out_sh[i]),
        );
        if mx <= 30.0 && mx - mn <= 6.0 {
            dark.push(mn, mx, yd, yq, ys);
        } else if mn <= 30.0 && mx - mn >= 25.0 {
            cast.push(mn, mx, yd, yq, ys);
        }
    }
    let (nd, nc) = (dark.count.max(1) as f64, cast.count.max(1) as f64);
    let (d_sh_m, c_sh_m) = (dark.sh_y / nd, cast.sh_y / nc);
    println!(
        "[tier2 Dolls real Illum1..3] n_dark={} (raw={:.2}..{:.2}, def={:.2}, q68={:.2}, shadow_aware={d_sh_m:.2}) | n_cast={} (raw={:.2}..{:.2}, def={:.2}, q68={:.2}, shadow_aware={c_sh_m:.2}, mae_to_max: def={:.2} -> sh={:.2})",
        dark.count,
        dark.raw_min / nd,
        dark.raw_max / nd,
        dark.def_y / nd,
        dark.q68_y / nd,
        cast.count,
        cast.raw_min / nc,
        cast.raw_max / nc,
        cast.def_y / nc,
        cast.q68_y / nc,
        cast.err_def / nc,
        cast.err_sh / nc,
    );
    assert!(
        dark.count >= 32,
        "expected >=32 real dark-albedo vertices, got {}",
        dark.count
    );
    assert!(
        cast.count >= 32,
        "expected >=32 real cast-shadow vertices, got {}",
        cast.count
    );
    assert!(
        c_sh_m > d_sh_m + 15.0,
        "cast-shadow mean ({c_sh_m:.2}) should exceed dark-albedo mean ({d_sh_m:.2}) by >15"
    );
    assert!(
        cast.err_sh < cast.err_def,
        "shadow_aware should recover cast-shadow vertices closer to lit max_Y than default (sh_mae={:.2} vs def_mae={:.2})",
        cast.err_sh / nc,
        cast.err_def / nc
    );
}
