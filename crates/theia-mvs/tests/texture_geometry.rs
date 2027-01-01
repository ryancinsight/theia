//! Public texture geometry contracts on borrowed Gaia meshes.
use gaia::domain::core::index::VertexId;
use leto::{Point3, Vector3};
use theia_core::{CameraPose, Pinhole, RgbImage, TheiaError};
use theia_mvs::sparse_tsdf::ColorView;
use theia_mvs::texturing::{
    IndexedMesh, TextureBakeConfig, UvAtlasLayout, WeightedAverageBlend, bake_texture_atlas,
    bake_texture_atlas_with, encode_textured_obj_assets,
};
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

// Counterclockwise in XY points away from the camera at the origin.
// Keep UVs independent of world units and exclude position welding.
fn triangle(edge: f64) -> (IndexedMesh<f64>, UvAtlasLayout) {
    let mut mesh = IndexedMesh::new();
    let [a, b, c] = [(0., 0.), (edge, 0.), (0., edge)]
        .map(|(x, y)| mesh.add_vertex_unique(Point3::new(x, y, 1.), Vector3::new(0., 0., -1.)));
    mesh.add_face(a, b, c);
    let layout = UvAtlasLayout {
        uvs: vec![[0., 0.], [1., 0.], [0., 1.]],
        face_uvs: vec![[0, 1, 2]],
        atlas_width: 8,
        atlas_height: 8,
        chart_count: 1,
        packing_efficiency: 1.,
        texels_per_unit: 8. / edge,
    };
    (mesh, layout)
}

#[test]
fn backface_rejection_is_independent_of_triangle_area() {
    let _guard = trace();
    let cam = Pinhole::try_new(1., 1., 2., 2.).expect("camera");
    let rgb = RgbImage::from_pixel(5, 5, &[255, 0, 0]).expect("image");
    let views = [ColorView {
        pose: CameraPose::identity(),
        cam: &cam,
        rgb: &rgb,
        depth: None,
        depth_dims: (0, 0),
    }];
    let cfg = TextureBakeConfig {
        fallback_rgb: [0, 0, 255],
        gutter_dilation_px: 0,
        ..Default::default()
    };
    for edge in [0.5, 2.0_f64.powi(-21), 2.0_f64.powi(-300)] {
        let (mut mesh, layout) = info_span!("arrange", edge).in_scope(|| triangle(edge));
        for front in [false, true] {
            let images = info_span!("act", edge, front).in_scope(|| {
                [
                    bake_texture_atlas(&mesh, &layout, &views, cfg).expect("multiband"),
                    bake_texture_atlas_with::<_, WeightedAverageBlend>(&mesh, &layout, &views, cfg)
                        .expect("weighted"),
                ]
            });
            let _assert = info_span!("assert", edge, front).entered();
            for image in images {
                let red = image
                    .as_raw()
                    .chunks_exact(3)
                    .filter(|px| *px == [255, 0, 0])
                    .count();
                // The 8x8 half square includes its diagonal (8+7+...+1).
                assert_eq!(red, if front { 36 } else { 0 });
            }
            assert!(
                mesh.vertices
                    .iter()
                    .all(|(_, v)| v.normal.z.to_bits() == (-1.0_f64).to_bits())
            );
            mesh.faces
                .iter_mut()
                .next()
                .expect("face")
                .vertices
                .swap(1, 2);
        }
    }
}

#[test]
fn invalid_vertex_is_a_typed_error() {
    let _guard = trace();
    let (mut mesh, layout) = info_span!("arrange").in_scope(|| triangle(0.5));
    mesh.faces.iter_mut().next().expect("face").vertices[2] = VertexId::from_usize(3);
    let result = info_span!("act").in_scope(|| {
        bake_texture_atlas::<Pinhole<f64>>(&mesh, &layout, &[], TextureBakeConfig::default())
    });
    let _assert = info_span!("assert").entered();
    assert!(matches!(result,Err(TheiaError::Numerical(msg)) if msg.contains("vertex")));
    let rgb = RgbImage::from_pixel(8, 8, &[1, 2, 3]).expect("image");
    assert!(
        matches!(encode_textured_obj_assets(&mesh,&layout,&rgb,"a.mtl","a.png"),Err(TheiaError::Numerical(msg)) if msg.contains("vertex"))
    );
}

#[global_allocator]
static ALLOCATOR: mnemosyne::counting::CountingAllocator<mnemosyne::Mnemosyne> =
    mnemosyne::counting::CountingAllocator::new(mnemosyne::Mnemosyne);

#[test]
fn geometry_storage() {
    let _guard = trace();
    let (mut mesh, mut layout) = triangle(0.5);
    let config = TextureBakeConfig::default();
    let mut previous = None;
    for n in [1, 100, 1000] {
        while mesh.faces.len() < n {
            let [a, b, c] = mesh.faces.iter().next().expect("face").vertices;
            mesh.add_face(a, b, c);
            layout.face_uvs.push([0, 1, 2]);
        }
        let run = || {
            bake_texture_atlas_with::<Pinhole<f64>, WeightedAverageBlend>(
                &mesh,
                &layout,
                &[],
                config,
            )
            .expect("bake")
        };
        drop(run());
        let (image, delta) = mnemosyne::counting::measure(run);
        tracing::info!(n, ?delta, "storage");
        assert_eq!(image.dimensions(), (8, 8));
        // Each duplicate spans all eight rows. Per face allow one borrowed
        // connectivity pointer, six UV coordinates, inverse area, four
        // raster bounds, and eight row indices. Mesh and image size are fixed.
        let raster = 7 * size_of::<f64>() + 3 * size_of::<usize>();
        let alignment = align_of::<f64>().max(align_of::<usize>());
        let per_face = raster.next_multiple_of(alignment) + 10 * size_of::<usize>();
        if let Some((count, bytes)) = previous {
            assert!(
                delta.bytes_allocated <= bytes + (n - count) * per_face,
                "{delta:?}"
            );
        }
        previous = Some((n, delta.bytes_allocated));
    }
}

#[test]
fn invalid_raster_size_and_missing_uv_face_are_errors() {
    let _guard = trace();
    let (mesh, mut layout) = info_span!("arrange").in_scope(|| triangle(0.5));
    let bake = |layout: &UvAtlasLayout| {
        info_span!("act").in_scope(|| {
            bake_texture_atlas::<Pinhole<f64>>(&mesh, layout, &[], TextureBakeConfig::default())
        })
    };
    layout.face_uvs.clear();
    let _assert = info_span!("assert").entered();
    assert!(matches!(bake(&layout), Err(TheiaError::Numerical(_))));
    layout.face_uvs.push([0, 1, 2]);
    layout.atlas_width = u32::MAX;
    layout.atlas_height = u32::MAX;
    assert!(matches!(
        bake(&layout),
        Err(TheiaError::InvalidImageBuffer { .. })
    ));
}

#[test]
fn invalid_uv_corner_is_rejected_by_both_kernels_and_export() {
    let _guard = trace();
    let (mesh, mut layout) = info_span!("arrange").in_scope(|| triangle(0.5));
    layout.face_uvs[0][1] = layout.uvs.len();
    let cfg = TextureBakeConfig::default();
    let rgb = RgbImage::from_pixel(8, 8, &[1, 2, 3]).expect("image");
    let errors = info_span!("act").in_scope(|| {
        [
            bake_texture_atlas::<Pinhole<f64>>(&mesh, &layout, &[], cfg).expect_err("invalid uv"),
            bake_texture_atlas_with::<Pinhole<f64>, WeightedAverageBlend>(&mesh, &layout, &[], cfg)
                .expect_err("invalid uv"),
            encode_textured_obj_assets(&mesh, &layout, &rgb, "a.mtl", "a.png")
                .expect_err("invalid uv"),
        ]
    });
    let _assert = info_span!("assert").entered();
    for error in errors {
        assert!(matches!(error,TheiaError::Numerical(msg) if msg.contains("face_uvs")));
    }
}

#[path = "texture_geometry/visibility.rs"]
mod visibility;
