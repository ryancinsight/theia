//! Criterion benchmark suite for `theia` (ADR 0024).

#![allow(
    missing_docs,
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use leto::{Vector2, Vector3};
use theia::calib::{essential_8pt, pnp_dlt, refine_pnp_lm};
use theia::core::{
    CameraModel, CameraPose, DeterministicRng, FullFrame, GrayImage, HuberLoss, Pinhole,
    Reflect101, so3_exp,
};
use theia::features::{detect_fast9, extract_orb};
use theia::imgproc::{
    ContrastFitnessConfig, GreyWolfOptimizer, RetinexConfig, auto_enhance_contrast_with, canny,
    clahe, gaussian_blur, resize_area_gray, retinex_msr_gray,
};
use theia::mvs::{
    AdaptiveStereoWorkspace, HierarchicalSgmConfig, SgmConfig,
    stereo_hierarchical_sgm_with_workspace, stereo_sgm,
};
use theia::sfm::{BaObservation, BundleAdjuster, DenseCholesky, IterativePcg, SparseLu};

fn make_gray(w: u32, h: u32, seed: u64) -> GrayImage {
    let mut rng = DeterministicRng::new(seed);
    let data: Vec<u8> = (0..(w * h) as usize)
        .map(|_| (rng.next_u64() & 0xff) as u8)
        .collect();
    GrayImage::from_raw(w, h, data).unwrap()
}

fn bench_imgproc(c: &mut Criterion) {
    let img = make_gray(256, 256, 1);
    c.bench_function("resize_area_256_to_64", |b| {
        b.iter(|| resize_area_gray(black_box(&img), 64, 64));
    });
    c.bench_function("gaussian_blur_256_k5", |b| {
        b.iter(|| gaussian_blur::<Reflect101>(black_box(&img), 1.2, 5));
    });
    c.bench_function("canny_256", |b| {
        b.iter(|| canny(black_box(&img), 40.0, 100.0, 1.0));
    });
    c.bench_function("clahe_256", |b| {
        b.iter(|| clahe(black_box(&img), 8, 8, 2.5));
    });
    c.bench_function("retinex_msr_256", |b| {
        b.iter(|| retinex_msr_gray(black_box(&img), RetinexConfig::default()));
    });
    c.bench_function("auto_enhance_gwo_256", |b| {
        b.iter(|| {
            auto_enhance_contrast_with(
                black_box(&img),
                GreyWolfOptimizer {
                    pack_size: 6,
                    iterations: 6,
                },
                ContrastFitnessConfig::default(),
                42,
            )
        });
    });
}

fn bench_features(c: &mut Criterion) {
    let img = make_gray(256, 256, 2);
    c.bench_function("detect_fast9_256", |b| {
        b.iter(|| detect_fast9(black_box(&img), 25, &FullFrame));
    });
    c.bench_function("extract_orb_256", |b| {
        b.iter(|| extract_orb(black_box(&img), 2, 25, 200, &FullFrame));
    });
}

fn bench_geometry(c: &mut Criterion) {
    let mut rng = DeterministicRng::new(3);
    let cam = Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
    let pose = CameraPose::new(
        so3_exp(Vector3::new(0.1, -0.2, 0.05)),
        Vector3::new(0.7, -0.1, 0.2),
    );
    let world: Vec<_> = (0..24)
        .map(|_| {
            Vector3::new(
                (rng.next_f64() - 0.5) * 2.0,
                (rng.next_f64() - 0.5) * 2.0,
                4.0 + rng.next_f64() * 3.0,
            )
        })
        .collect();
    let x1: Vec<_> = world
        .iter()
        .map(|p| Vector2::new(p.x / p.z, p.y / p.z))
        .collect();
    let x2: Vec<_> = world
        .iter()
        .map(|&p| {
            let q = pose.transform_point(p);
            Vector2::new(q.x / q.z, q.y / q.z)
        })
        .collect();
    let pixels: Vec<_> = world
        .iter()
        .map(|&p| {
            let uv = cam.project(pose.transform_point(p)).unwrap();
            Vector2::new(uv.x, uv.y)
        })
        .collect();
    c.bench_function("essential_8pt_24pts", |b| {
        b.iter(|| essential_8pt(black_box(&x1), black_box(&x2)));
    });
    let init = pnp_dlt(&cam, &world, &pixels).unwrap();
    c.bench_function("pnp_lm_24pts", |b| {
        b.iter(|| {
            refine_pnp_lm(
                black_box(&cam),
                black_box(&world),
                black_box(&pixels),
                init,
                2.0,
                15,
            )
        });
    });
}

fn bench_sfm_ba(c: &mut Criterion) {
    let cam = Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
    let poses = [
        CameraPose::identity(),
        CameraPose::new(
            so3_exp(Vector3::new(0.02, -0.15, 0.0)),
            Vector3::new(-0.5, 0.0, 0.0),
        ),
        CameraPose::new(
            so3_exp(Vector3::new(-0.02, 0.15, 0.0)),
            Vector3::new(0.5, 0.0, 0.0),
        ),
    ];
    let pts: Vec<_> = (0..16)
        .map(|i| {
            Vector3::new(
                -1.0 + 0.13 * f64::from(i),
                (f64::from(i) * 0.7).sin(),
                4.5 + (f64::from(i) * 0.3).cos(),
            )
        })
        .collect();
    let mut obs = Vec::new();
    for (ci, p) in poses.iter().enumerate() {
        for (pi, &pt) in pts.iter().enumerate() {
            let uv = cam.project(p.transform_point(pt)).unwrap();
            obs.push(BaObservation {
                camera_idx: ci,
                point_idx: pi,
                uv: Vector2::new(uv.x, uv.y),
            });
        }
    }
    let noisy_p = [
        poses[0],
        CameraPose::new(
            so3_exp(Vector3::new(0.01, -0.01, 0.01)) * poses[1].r,
            poses[1].t + Vector3::new(0.03, -0.02, 0.01),
        ),
        CameraPose::new(
            so3_exp(Vector3::new(-0.01, 0.01, 0.0)) * poses[2].r,
            poses[2].t + Vector3::new(-0.02, 0.02, -0.01),
        ),
    ];
    c.bench_function("schur_ba_dense_cholesky", |b| {
        b.iter(|| {
            let mut p = noisy_p;
            let mut x = pts.clone();
            BundleAdjuster::new(HuberLoss { delta: 2.0 }, DenseCholesky, 10)
                .optimize(&cam, &mut p, &mut x, &obs)
                .unwrap()
        });
    });
    c.bench_function("schur_ba_sparse_lu", |b| {
        b.iter(|| {
            let mut p = noisy_p;
            let mut x = pts.clone();
            BundleAdjuster::new(HuberLoss { delta: 2.0 }, SparseLu, 10)
                .optimize(&cam, &mut p, &mut x, &obs)
                .unwrap()
        });
    });
    c.bench_function("schur_ba_iterative_pcg", |b| {
        b.iter(|| {
            let mut p = noisy_p;
            let mut x = pts.clone();
            BundleAdjuster::new(HuberLoss { delta: 2.0 }, IterativePcg::default(), 10)
                .optimize(&cam, &mut p, &mut x, &obs)
                .unwrap()
        });
    });
}

fn bench_mvs(c: &mut Criterion) {
    let left = make_gray(64, 48, 5);
    let right = make_gray(64, 48, 6);
    c.bench_function("stereo_sgm_64x48_d16", |b| {
        b.iter(|| {
            stereo_sgm(
                black_box(&left),
                black_box(&right),
                SgmConfig {
                    num_disp: 16,
                    ..SgmConfig::default()
                },
            )
        });
    });
    let mut aws = AdaptiveStereoWorkspace::default();
    let hcfg = HierarchicalSgmConfig {
        base: SgmConfig {
            num_disp: 16,
            ..SgmConfig::default()
        },
        levels: 2,
        search_radius: 4,
        ..HierarchicalSgmConfig::default()
    };
    c.bench_function("stereo_hierarchical_tsgm_64x48_d16", |b| {
        b.iter(|| {
            stereo_hierarchical_sgm_with_workspace(
                black_box(&left),
                black_box(&right),
                hcfg,
                &mut aws,
            )
        });
    });
}

criterion_group!(
    benches,
    bench_imgproc,
    bench_features,
    bench_geometry,
    bench_sfm_ba,
    bench_mvs
);
criterion_main!(benches);
