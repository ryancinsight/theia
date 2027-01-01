use consus_raster::png;
use leto::Vector3;

use super::*;
use consus_raster::DecodeLimits;
use gaia::MeshBuilder;
use theia_core::{CameraPose, Pinhole, so3_exp};

fn build_two_sided_box_patch() -> IndexedMesh<f64> {
    let mut b = MeshBuilder::<f64>::new();
    // Front face at z = 0 (normal -Z) and right face at x = 10 (normal +X).
    let v0 = b.vertex_array([0.0, 0.0, 0.0]);
    let v1 = b.vertex_array([10.0, 0.0, 0.0]);
    let v2 = b.vertex_array([10.0, 10.0, 0.0]);
    let v3 = b.vertex_array([0.0, 10.0, 0.0]);
    let v4 = b.vertex_array([10.0, 0.0, 10.0]);
    let v5 = b.vertex_array([10.0, 10.0, 10.0]);
    // Front face (outward normal -Z): (v0, v2, v1) and (v0, v3, v2)
    b.triangle(v0, v2, v1);
    b.triangle(v0, v3, v2);
    // Right face (outward normal +X): (v1, v2, v5) and (v1, v5, v4)
    b.triangle(v1, v2, v5);
    b.triangle(v1, v5, v4);
    b.build()
}

#[test]
fn uv_parameterization_splits_orthogonal_charts_and_packs_in_unit_square() {
    let mesh = build_two_sided_box_patch();
    let layout = parameterize_mesh_uv(
        &mesh,
        UvAtlasConfig {
            atlas_size: 256,
            gutter_px: 4,
            max_chart_angle_deg: 45.0,
        },
    );
    assert_eq!(
        layout.chart_count, 2,
        "orthogonal faces must split into 2 charts"
    );
    assert_eq!(layout.face_uvs.len(), 4);
    assert!(layout.packing_efficiency > 0.25);
    for &[u, v] in &layout.uvs {
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
    }
}

#[test]
fn multiband_bake_and_obj_mtl_png_export_round_trip() {
    // Planar quad at z = 50 facing -Z (normal = [0, 0, -1]).
    let mut b = MeshBuilder::<f64>::new();
    let v0 = b.vertex_array([-10.0, -10.0, 50.0]);
    let v1 = b.vertex_array([10.0, -10.0, 50.0]);
    let v2 = b.vertex_array([10.0, 10.0, 50.0]);
    let v3 = b.vertex_array([-10.0, 10.0, 50.0]);
    b.triangle(v0, v2, v1);
    b.triangle(v0, v3, v2);
    let mesh = b.build();

    let layout = parameterize_mesh_uv(
        &mesh,
        UvAtlasConfig {
            atlas_size: 128,
            gutter_px: 4,
            max_chart_angle_deg: 45.0,
        },
    );
    assert_eq!(layout.chart_count, 1);

    let cam = Pinhole::try_new(160.0, 160.0, 64.0, 64.0).unwrap();
    // Front camera at origin sees red-green horizontal gradient; back camera sees pure blue.
    let mut front_raw = vec![0u8; 128 * 128 * 3];
    for y in 0..128usize {
        for x in 0..128usize {
            let off = (y * 128 + x) * 3;
            front_raw[off] = if x < 64 { 220 } else { 40 };
            front_raw[off + 1] = if x < 64 { 40 } else { 220 };
            front_raw[off + 2] = 30;
        }
    }
    let front_rgb = RgbImage::from_raw(128, 128, front_raw).unwrap();
    let back_rgb = RgbImage::from_pixel(128, 128, &[0, 0, 255]).unwrap();

    let pose_front = CameraPose::identity();
    let pose_back = CameraPose::new(
        so3_exp(Vector3::new(0.0, core::f64::consts::PI, 0.0)),
        Vector3::new(0.0, 0.0, 100.0),
    );
    let views = [
        ColorView {
            pose: pose_front,
            cam: &cam,
            rgb: &front_rgb,
            depth: None,
            depth_dims: (0, 0),
        },
        ColorView {
            pose: pose_back,
            cam: &cam,
            rgb: &back_rgb,
            depth: None,
            depth_dims: (0, 0),
        },
    ];

    let atlas_mb =
        bake_texture_atlas(&mesh, &layout, &views, TextureBakeConfig::default()).unwrap();
    let atlas_wa = bake_texture_atlas_with::<_, WeightedAverageBlend>(
        &mesh,
        &layout,
        &views,
        TextureBakeConfig::default(),
    )
    .unwrap();
    assert_eq!(atlas_mb.dimensions(), (128, 128));
    assert_eq!(atlas_wa.dimensions(), (128, 128));

    // Verify back camera (blue = 255) was strictly gated out everywhere in the atlas!
    let mut red_dom = 0usize;
    let mut green_dom = 0usize;
    for px in atlas_mb.as_raw().chunks_exact(3) {
        assert!(
            px[2] < 200,
            "backside blue leaked into front texture atlas: {px:?}"
        );
        if px[0] > 180 && px[1] < 90 {
            red_dom += 1;
        }
        if px[1] > 180 && px[0] < 90 {
            green_dom += 1;
        }
    }
    assert!(
        red_dom > 500 && green_dom > 500,
        "expected both gradient halves baked: r={red_dom} g={green_dom}"
    );

    // Verify OBJ + MTL + consus-raster PNG encode & decode round-trip!
    let assets = encode_textured_obj_assets(
        &mesh,
        &layout,
        &atlas_mb,
        "texturedMesh.mtl",
        "texture_1001.png",
    )
    .unwrap();
    assert!(assets.obj.contains("mtllib texturedMesh.mtl"));
    assert!(assets.obj.contains("vt "));
    assert!(assets.obj.contains("f 1/"));
    assert!(assets.mtl.contains("map_Kd texture_1001.png"));
    let limits = DecodeLimits {
        max_encoded_bytes: 16 * 1024 * 1024,
        max_dimension: 4096,
        max_pixels: 16_000_000,
        max_working_bytes: 64 * 1024 * 1024,
    };
    let decoded = png::decode_rgba(&assets.atlas_png, limits).unwrap();
    assert_eq!(decoded.dimensions(), (128, 128));
}

#[test]
fn texture_baking_gates_occluded_camera_via_depth_buffer() {
    let mut b = MeshBuilder::<f64>::new();
    let v0 = b.vertex_array([-10.0, -10.0, 50.0]);
    let v1 = b.vertex_array([10.0, -10.0, 50.0]);
    let v2 = b.vertex_array([10.0, 10.0, 50.0]);
    let v3 = b.vertex_array([-10.0, 10.0, 50.0]);
    b.triangle(v0, v2, v1);
    b.triangle(v0, v3, v2);
    let mesh = b.build();

    let layout = parameterize_mesh_uv(
        &mesh,
        UvAtlasConfig {
            atlas_size: 64,
            gutter_px: 2,
            max_chart_angle_deg: 45.0,
        },
    );
    let cam = Pinhole::try_new(100.0, 100.0, 32.0, 32.0).unwrap();
    // View 0 is occluded (depth = 20.0, while mesh is at z = 50.0) and painted pure red.
    let red = RgbImage::from_pixel(64, 64, &[255, 0, 0]).unwrap();
    let occluded_depth = vec![20.0_f32; 64 * 64];
    // View 1 is unoccluded (depth = 50.0) and painted pure green.
    let green = RgbImage::from_pixel(64, 64, &[0, 220, 0]).unwrap();
    let clear_depth = vec![50.0_f32; 64 * 64];

    let views = [
        ColorView {
            pose: CameraPose::identity(),
            cam: &cam,
            rgb: &red,
            depth: Some(&occluded_depth),
            depth_dims: (64, 64),
        },
        ColorView {
            pose: CameraPose::identity(),
            cam: &cam,
            rgb: &green,
            depth: Some(&clear_depth),
            depth_dims: (64, 64),
        },
    ];
    let atlas = bake_texture_atlas(
        &mesh,
        &layout,
        &views,
        TextureBakeConfig {
            depth_tol: 4.0,
            ..TextureBakeConfig::default()
        },
    )
    .unwrap();
    let mut green_cnt = 0usize;
    for px in atlas.as_raw().chunks_exact(3) {
        assert!(px[0] < 200, "occluded red camera leaked into atlas: {px:?}");
        if px[1] > 200 && px[0] < 20 {
            green_cnt += 1;
        }
    }
    assert!(
        green_cnt > 1000,
        "expected unoccluded green texels, got {green_cnt}"
    );
}

#[test]
fn empty_mesh_texturing_is_safe() {
    let empty = MeshBuilder::<f64>::new().build();
    let layout = parameterize_mesh_uv(&empty, UvAtlasConfig::default());
    assert_eq!(layout.chart_count, 0);
    let views: &[ColorView<'_, Pinhole<f64>>] = &[];
    let atlas = bake_texture_atlas(&empty, &layout, views, TextureBakeConfig::default()).unwrap();
    assert_eq!(atlas.dimensions(), (1024, 1024));
}

#[test]
fn write_textured_obj_writes_and_decodes_on_disk_and_rejects_bad_layout() {
    let mesh = build_two_sided_box_patch();
    let layout = parameterize_mesh_uv(
        &mesh,
        UvAtlasConfig {
            atlas_size: 64,
            gutter_px: 2,
            max_chart_angle_deg: 45.0,
        },
    );
    let cam = Pinhole::try_new(100.0, 100.0, 32.0, 32.0).unwrap();
    let rgb = RgbImage::from_pixel(64, 64, &[40, 160, 210]).unwrap();
    let views = [ColorView {
        pose: CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 30.0)),
        cam: &cam,
        rgb: &rgb,
        depth: None,
        depth_dims: (0, 0),
    }];
    let atlas = bake_texture_atlas(&mesh, &layout, &views, TextureBakeConfig::default()).unwrap();

    let dir = std::env::temp_dir().join(format!(
        "theia_mvs_textured_obj_test_{}",
        std::process::id()
    ));
    let paths = write_textured_obj(&dir, "texturedMesh", &mesh, &layout, &atlas).unwrap();
    assert!(paths.obj_path.exists());
    assert!(paths.mtl_path.exists());
    assert!(paths.atlas_png_path.exists());
    let obj_txt = std::fs::read_to_string(&paths.obj_path).unwrap();
    let mtl_txt = std::fs::read_to_string(&paths.mtl_path).unwrap();
    let png_bytes = std::fs::read(&paths.atlas_png_path).unwrap();
    assert!(obj_txt.contains("mtllib texturedMesh.mtl"));
    assert!(mtl_txt.contains("map_Kd texturedMesh_atlas.png"));
    let decoded = png::decode_rgba(
        &png_bytes,
        DecodeLimits {
            max_encoded_bytes: 16 * 1024 * 1024,
            max_dimension: 4096,
            max_pixels: 16_000_000,
            max_working_bytes: 64 * 1024 * 1024,
        },
    )
    .unwrap();
    assert_eq!(decoded.dimensions(), (64, 64));
    let _ = std::fs::remove_dir_all(&dir);

    // Invalid base_name rejected cleanly.
    assert!(write_textured_obj(&dir, "../evil", &mesh, &layout, &atlas).is_err());

    // Corrupted UV index returns Err instead of panicking.
    let mut bad_layout = layout;
    bad_layout.face_uvs[0][0] = 9999;
    assert!(bake_texture_atlas(&mesh, &bad_layout, &views, TextureBakeConfig::default()).is_err());
    assert!(encode_textured_obj_assets(&mesh, &bad_layout, &atlas, "a.mtl", "a.png").is_err());
}

#[test]
fn uv_parameterization_handles_extreme_chart_count_without_overlap_or_oob() {
    // 2500 disconnected tiny triangles -> 2500 charts in a compact 128x128 atlas.
    let mut b = MeshBuilder::<f64>::new();
    for i in 0..2500usize {
        let x = (i % 50) as f64 * 2.0;
        let y = (i / 50) as f64 * 2.0;
        let v0 = b.vertex_array([x, y, 0.0]);
        let v1 = b.vertex_array([x + 1.0, y, 0.0]);
        let v2 = b.vertex_array([x, y + 1.0, 0.0]);
        b.triangle(v0, v1, v2);
    }
    let mesh = b.build();
    let layout = parameterize_mesh_uv(
        &mesh,
        UvAtlasConfig {
            atlas_size: 128,
            gutter_px: 4,
            max_chart_angle_deg: 45.0,
        },
    );
    assert_eq!(layout.chart_count, 2500);
    assert_eq!(layout.face_uvs.len(), 2500);
    for &[u, v] in &layout.uvs {
        assert!(
            u.is_finite() && v.is_finite() && (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v),
            "UV out of bounds: [{u}, {v}]"
        );
    }
    // Verify each triangle stays compact inside its assigned cell (not overflowing neighbors).
    for &[t0, t1, t2] in &layout.face_uvs {
        let u0 = layout.uvs[t0][0];
        let u1 = layout.uvs[t1][0];
        let u2 = layout.uvs[t2][0];
        let span_u = u0.max(u1).max(u2) - u0.min(u1).min(u2);
        assert!(
            span_u < 0.05,
            "chart overflowed cell width: span_u={span_u}"
        );
    }
}
