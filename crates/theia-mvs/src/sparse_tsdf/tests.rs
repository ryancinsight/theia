use super::*;
use theia_core::{Pinhole, RgbImage, so3_exp};

#[test]
fn sparse_tsdf_recovers_submillimeter_sphere_with_bounded_memory() {
    let cam = Pinhole::try_new(90.0, 90.0, 32.0, 32.0).unwrap();
    let (w, h) = (64u32, 64u32);
    let radius = 15.0_f64;
    let center = Vector3::new(0.0, 0.0, 50.0);
    let mut vol = SparseTsdfVolume::new(SparseTsdfConfig {
        voxel_size: 1.0,
        truncation: 3.0,
        max_blocks: 4096,
        max_weight: 64.0,
    });

    let poses = [
        CameraPose::identity(),
        CameraPose::new(
            so3_exp(Vector3::new(0.0, -0.3, 0.0)),
            Vector3::new(15.0, 0.0, 2.0),
        ),
        CameraPose::new(
            so3_exp(Vector3::new(0.0, 0.3, 0.0)),
            Vector3::new(-15.0, 0.0, 2.0),
        ),
    ];
    for pose in &poses {
        let mut depth = vec![f32::NAN; (w * h) as usize];
        let c_cam = pose.center();
        let inv_r = pose.r.transpose();
        for y in 0..h {
            for x in 0..w {
                let ray = cam
                    .unproject(Point2::new(f64::from(x), f64::from(y)))
                    .unwrap();
                let dir = (inv_r * ray).normalize();
                let oc = c_cam - center;
                let b = oc.dot(dir);
                let c = oc.dot(oc) - radius * radius;
                let disc = b * b - c;
                if disc >= 0.0 {
                    let t = -b - disc.sqrt();
                    if t > 1.0 {
                        let pw = c_cam + dir * t;
                        depth[(y * w + x) as usize] = pose.transform_point(pw).z as f32;
                    }
                }
            }
        }
        vol.integrate(&cam, pose, &depth, w, h);
    }

    // Dense 40x40x40 = 64_000 voxels; sparse band should use far fewer.
    assert!(vol.allocated_blocks() > 0 && vol.allocated_blocks() <= 64);
    let mesh = vol.extract_mesh(2.0);
    assert!(mesh.vertices.len() > 100 && mesh.faces.len() > 100);
    let mut sq_err = 0.0_f64;
    for (_, v) in mesh.vertices.iter() {
        let p = Vector3::new(v.position.x, v.position.y, v.position.z);
        let e = (p - center).norm() - radius;
        sq_err += e * e;
    }
    let rms = (sq_err / mesh.vertices.len() as f64).sqrt();
    assert!(rms < 0.5, "sphere RMS={rms:.4} mm");
}

#[test]
fn color_mesh_vertices_occluded_blocks_backside_bleed() {
    let cam = Pinhole::try_new(100.0, 100.0, 16.0, 16.0).unwrap();
    let red = RgbImage::from_pixel(32, 32, &[255, 0, 0]).unwrap();
    let blue = RgbImage::from_pixel(32, 32, &[0, 0, 255]).unwrap();
    let pose_front = CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 40.0));
    // Back camera rotated 180° around Y looking from +Z toward origin.
    let pose_back = CameraPose::new(
        so3_exp(Vector3::new(0.0, core::f64::consts::PI, 0.0)),
        Vector3::new(0.0, 0.0, 40.0),
    );
    let verts = [[0.0, 0.0, -5.0], [0.0, 0.0, 5.0]];
    let norms = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
    let views = [
        ColorView {
            pose: pose_front,
            cam: &cam,
            rgb: &red,
            depth: None,
            depth_dims: (0, 0),
        },
        ColorView {
            pose: pose_back,
            cam: &cam,
            rgb: &blue,
            depth: None,
            depth_dims: (0, 0),
        },
    ];
    let colors = color_mesh_vertices_occluded(&verts, &norms, &views, 0.2, 4.0);
    assert_eq!(colors[0], [255, 0, 0], "front vertex leaked blue!");
    assert_eq!(colors[1], [0, 0, 255], "back vertex leaked red!");
}

#[test]
fn clean_mesh_gaia_drops_floater_component_and_preserves_main_shell() {
    let mut b = gaia::MeshBuilder::<f64>::new();
    // Main 2×2 quad patch (8 connected triangles, above gaia's min_keep = 4 threshold)
    let mut grid = [[None; 3]; 3];
    for (j, row) in grid.iter_mut().enumerate() {
        for (i, slot) in row.iter_mut().enumerate() {
            *slot = Some(b.vertex_array([i as f64 * 5.0, j as f64 * 5.0, 0.0]));
        }
    }
    for j in 0..2 {
        for i in 0..2 {
            let (v00, v10) = (grid[j][i].unwrap(), grid[j][i + 1].unwrap());
            let (v01, v11) = (grid[j + 1][i].unwrap(), grid[j + 1][i + 1].unwrap());
            b.triangle(v00, v10, v11);
            b.triangle(v00, v11, v01);
        }
    }
    // Disconnected floater triangle
    let f0 = b.vertex_array([50.0, 50.0, 50.0]);
    let f1 = b.vertex_array([51.0, 50.0, 50.0]);
    let f2 = b.vertex_array([50.0, 51.0, 50.0]);
    b.triangle(f0, f1, f2);

    let mut mesh = b.build();
    assert_eq!(mesh.faces.len(), 9);
    clean_mesh_gaia(&mut mesh, true, 1);
    assert_eq!(mesh.faces.len(), 8);
}

#[test]
fn sparse_tsdf_extract_mesh_is_bitwise_deterministic() {
    let cam = Pinhole::try_new(100.0, 100.0, 32.0, 32.0).unwrap();
    let depth = vec![20.0_f32; 64 * 64];
    let build_once = || {
        let mut vol = SparseTsdfVolume::new(SparseTsdfConfig {
            voxel_size: 1.5,
            truncation: 4.5,
            max_blocks: 1024,
            max_weight: 32.0,
        });
        vol.integrate(&cam, &CameraPose::identity(), &depth, 64, 64);
        vol.extract_mesh(0.5)
    };
    let m1 = build_once();
    let m2 = build_once();
    assert!(!m1.vertices.is_empty());
    assert_eq!(m1.vertices.len(), m2.vertices.len());
    assert_eq!(m1.faces.len(), m2.faces.len());
    for ((_, a), (_, b)) in m1.vertices.iter().zip(m2.vertices.iter()) {
        assert_eq!(a.position.x.to_bits(), b.position.x.to_bits());
        assert_eq!(a.position.y.to_bits(), b.position.y.to_bits());
        assert_eq!(a.position.z.to_bits(), b.position.z.to_bits());
    }
    for (fa, fb) in m1.faces.iter().zip(m2.faces.iter()) {
        assert_eq!(fa.vertices, fb.vertices);
    }
}

#[test]
fn sparse_tsdf_has_no_degenerate_triangles_and_consistent_outward_normals() {
    let cam = Pinhole::try_new(100.0, 100.0, 32.0, 32.0).unwrap();
    let depth = vec![20.0_f32; 64 * 64];
    let mut vol = SparseTsdfVolume::new(SparseTsdfConfig {
        voxel_size: 1.5,
        truncation: 4.5,
        max_blocks: 1024,
        max_weight: 32.0,
    });
    vol.integrate(&cam, &CameraPose::identity(), &depth, 64, 64);
    let mesh = vol.extract_mesh(0.5);
    assert!(!mesh.faces.is_empty());
    let positions: Vec<_> = mesh.vertices.iter().map(|(_, v)| v.position).collect();
    for face in mesh.faces.iter() {
        let p0 = positions[face.vertices[0].as_usize()];
        let p1 = positions[face.vertices[1].as_usize()];
        let p2 = positions[face.vertices[2].as_usize()];
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let n = e1.cross(e2);
        let area2 = n.norm_squared();
        assert!(area2 >= 1e-18, "degenerate triangle found: area2={area2}");
        assert!(
            n.z < 0.0,
            "expected outward normal pointing toward camera (-Z), got {n:?}"
        );
    }
}

#[test]
fn color_mesh_vertices_rejects_single_dark_outlier_view() {
    let cam = Pinhole::try_new(100.0, 100.0, 16.0, 16.0).unwrap();
    let bright = RgbImage::from_pixel(32, 32, &[200, 190, 180]).unwrap();
    let dark = RgbImage::from_pixel(32, 32, &[10, 10, 10]).unwrap();
    let pose = CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 40.0));
    let mk = |rgb| ColorView {
        pose,
        cam: &cam,
        rgb,
        depth: None,
        depth_dims: (0, 0),
    };
    let verts = [[0.0, 0.0, 0.0]];
    let norms = [[0.0, 0.0, -1.0]];
    let views = [mk(&bright), mk(&bright), mk(&bright), mk(&dark)];
    let colors = color_mesh_vertices_occluded(&verts, &norms, &views, 0.1, 4.0);
    assert_eq!(colors[0], [200, 190, 180]);
}

#[test]
fn shadow_aware_vertex_coloring_rejects_cast_shadows_and_lifts_dark_side() {
    let cam = Pinhole::try_new(100.0, 100.0, 16.0, 16.0).unwrap();
    let lit = RgbImage::from_pixel(32, 32, &[210, 180, 140]).unwrap();
    let shaded = RgbImage::from_pixel(32, 32, &[70, 60, 46]).unwrap();
    let pose = CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 40.0));
    let mk = |rgb| ColorView {
        pose,
        cam: &cam,
        rgb,
        depth: None,
        depth_dims: (0, 0),
    };
    // 2 shaded views + 2 lit views: upper-quartile quantile (0.68) selects the lit views.
    let verts = [[0.0, 0.0, 0.0]];
    let norms = [[0.0, 0.0, -1.0]];
    let views = [mk(&shaded), mk(&shaded), mk(&lit), mk(&lit)];
    let cfg = VertexColorConfig::shadow_aware(0.1, 4.0);
    let cols = color_mesh_vertices_with_config(&verts, &norms, &views, cfg);
    assert!(
        cols[0][0] >= 200 && cols[0][1] >= 170,
        "expected cast-shadow rejection to keep lit albedo, got {:?}",
        cols[0]
    );

    // 10 vertices split between a lit half (left) and permanently shaded half (right):
    // shadow_lift boosts shaded vertices while preserving warm R > G > B chromaticity and lit albedo.
    let mut split_raw = vec![0u8; 32 * 32 * 3];
    for y in 0..32 {
        for x in 0..32 {
            let off = (y * 32 + x) * 3;
            let c = if x < 16 {
                [210, 180, 140]
            } else {
                [60, 50, 38]
            };
            split_raw[off..off + 3].copy_from_slice(&c);
        }
    }
    let split_rgb = RgbImage::from_raw(32, 32, split_raw).unwrap();
    let split_view = [mk(&split_rgb)];
    let mut split_verts = Vec::new();
    for i in 0..5 {
        split_verts.push([-3.0 - f64::from(i) * 0.2, 0.0, 0.0]);
    }
    for i in 0..5 {
        split_verts.push([3.0 + f64::from(i) * 0.2, 0.0, 0.0]);
    }
    let split_norms = vec![[0.0, 0.0, -1.0]; 10];
    let lifted = color_mesh_vertices_with_config(
        &split_verts,
        &split_norms,
        &split_view,
        VertexColorConfig::shadow_aware(0.1, 4.0),
    );
    assert_eq!(lifted[0], [210, 180, 140]);
    assert!(
        lifted[5][0] > 80 && lifted[5][0] > lifted[5][1] && lifted[5][1] > lifted[5][2],
        "shadow lift failed or shifted chromaticity: {:?}",
        lifted[5]
    );

    // NaN luminance_quantile must fall back to median (0.5), matching default config exactly.
    let nan_q_cols = color_mesh_vertices_with_config(
        &verts,
        &norms,
        &views,
        VertexColorConfig {
            min_normal_cos: 0.1,
            depth_tol: 4.0,
            luminance_quantile: f64::NAN,
            ..VertexColorConfig::default()
        },
    );
    let med_cols = color_mesh_vertices_occluded(&verts, &norms, &views, 0.1, 4.0);
    assert_eq!(nan_q_cols, med_cols);
}
