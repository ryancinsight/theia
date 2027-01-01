//! The same view must admit or exclude a sample in all three public paths.
use super::{trace, triangle};
use theia_core::{CameraPose, Pinhole, RgbImage};
use theia_mvs::{
    ColorView, TextureBakeConfig, WeightedAverageBlend, bake_texture_atlas,
    bake_texture_atlas_with, color_mesh_vertices_occluded,
};
use tracing::info_span;

const RED: [u8; 3] = [255, 0, 0];
const GREEN: [u8; 3] = [0, 255, 0];
const UNSEEN: [u8; 3] = [169, 178, 190];

fn check_views(views: &[ColorView<'_, Pinhole<f64>>], tol: f64, expected: [u8; 3]) {
    let (mut mesh, layout) = info_span!("arrange").in_scope(|| triangle(0.25));
    mesh.faces
        .iter_mut()
        .next()
        .expect("face")
        .vertices
        .swap(1, 2);
    let cfg = TextureBakeConfig {
        fallback_rgb: UNSEEN,
        gutter_dilation_px: 0,
        depth_tol: tol,
        ..Default::default()
    };
    let (colors, images) = info_span!("act", tol).in_scope(|| {
        (
            color_mesh_vertices_occluded(
                &[[0., 0., 1.]],
                &[[0., 0., -1.]],
                views,
                cfg.min_normal_cos,
                tol,
            ),
            [
                bake_texture_atlas(&mesh, &layout, views, cfg).expect("multiband"),
                bake_texture_atlas_with::<_, WeightedAverageBlend>(&mesh, &layout, views, cfg)
                    .expect("weighted"),
            ],
        )
    });
    let _assert = info_span!("assert", ?expected).entered();
    for image in images {
        for y in 0..8 {
            for x in 0..8 {
                // Unit right triangle, Y inverted. Diagonal pixel centers belong to the face.
                assert_eq!(
                    image.pixel(x, y).expect("texel"),
                    if x <= y { expected } else { UNSEEN },
                    "({x},{y})"
                );
            }
        }
    }
    assert_eq!(colors, [expected]);
}

#[test]
fn depth_projection_and_tolerance() {
    let _guard = trace();
    let camera = Pinhole::try_new(1., 1., 4., 3.).expect("camera");
    let rgb = RgbImage::from_pixel(8, 6, &RED).expect("image");
    // (4,3) on the 8x6 image maps to (2,1) on the 4x2 depth plane.
    // Every texel of this quarter-unit triangle rounds to this same point.
    let mut depths = [f32::NAN; 9];
    depths[6] = 1.25;
    let view = ColorView {
        pose: CameraPose::identity(),
        cam: &camera,
        rgb: &rgb,
        depth: Some(&depths),
        depth_dims: (4, 2),
    };
    check_views(&[view], 0.25_f64.next_down(), UNSEEN);
    check_views(&[view], 0.25, RED);
    check_views(&[view], 0.25_f64.next_up(), RED);
    check_views(
        &[ColorView {
            depth: None,
            depth_dims: (0, 0),
            ..view
        }],
        0.,
        RED,
    );
}

#[test]
fn malformed_depth_does_not_color_occluded_geometry() {
    let _guard = trace();
    let camera = Pinhole::try_new(1., 1., 4., 3.).expect("camera");
    let red = RgbImage::from_pixel(8, 6, &RED).expect("image");
    let green = RgbImage::from_pixel(8, 6, &GREEN).expect("image");
    let good = ColorView {
        pose: CameraPose::identity(),
        cam: &camera,
        rgb: &green,
        depth: Some(&[1.]),
        depth_dims: (1, 1),
    };
    for (samples, dims) in [
        (&[1.; 7][..], (4, 2)),
        (&[1.][..], (0, 1)),
        (&[1.][..], (u32::MAX, u32::MAX)),
        (&[f32::NAN][..], (1, 1)),
        (&[0.][..], (1, 1)),
        (&[-1.][..], (1, 1)),
    ] {
        let bad = ColorView {
            rgb: &red,
            depth: Some(samples),
            depth_dims: dims,
            ..good
        };
        check_views(&[bad], 4., UNSEEN);
        check_views(&[bad, good], 4., GREEN);
    }
}

#[test]
fn distant_projection_never_wraps_into_the_image() {
    let _guard = trace();
    let camera = Pinhole::try_new(1., 1., 0., 0.).expect("camera");
    let rgb = RgbImage::from_pixel(8, 6, &RED).expect("image");
    let view = ColorView {
        pose: CameraPose::identity(),
        cam: &camera,
        rgb: &rgb,
        depth: None,
        depth_dims: (0, 0),
    };
    let vertex = info_span!("arrange").in_scope(|| [2.0_f64.powi(32), 0., 1.]);
    let colors = info_span!("act")
        .in_scope(|| color_mesh_vertices_occluded(&[vertex], &[], &[view], 0., 0.));
    info_span!("assert").in_scope(|| assert_eq!(colors, [UNSEEN]));
}

#[test]
fn nearest_pixel_border_ties_are_outside() {
    let _guard = trace();
    let camera = Pinhole::try_new(1., 1., 0., 0.).expect("camera");
    let rgb = RgbImage::from_raw(2, 1, [RED, GREEN].concat()).expect("image");
    let view = ColorView {
        pose: CameraPose::identity(),
        cam: &camera,
        rgb: &rgb,
        depth: None,
        depth_dims: (0, 0),
    };
    let vertices = info_span!("arrange").in_scope(|| {
        [
            -0.5,
            (-0.5_f64).next_up(),
            0.5_f64.next_down(),
            0.5,
            1.5_f64.next_down(),
            1.5,
        ]
        .map(|x| [x, 0., 1.])
    });
    let colors = info_span!("act")
        .in_scope(|| color_mesh_vertices_occluded(&vertices, &[], &[view], 0., 0.));
    info_span!("assert").in_scope(|| assert_eq!(colors, [UNSEEN, RED, RED, GREEN, GREEN, UNSEEN]));
}
