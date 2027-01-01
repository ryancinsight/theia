//! Wavefront asset encoding and filesystem output.
use super::{IndexedMesh, UvAtlasLayout, geometry};
use consus_raster::png;
use gaia::infrastructure::io::obj::write_obj_with_uv;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use theia_core::{Result, RgbImage, TheiaError};
/// In-memory encoded Wavefront OBJ + MTL + `consus-raster` PNG texture atlas bundle.
#[derive(Clone, Debug)]
pub struct TexturedMeshAssets {
    /// Wavefront `.obj` text containing `v`, `vt`, `vn`, and `f v/vt/vn`.
    pub obj: String,
    /// Wavefront `.mtl` material file referencing the PNG texture atlas.
    pub mtl: String,
    /// Encoded PNG bytes of the baked RGB texture atlas (`consus-raster`).
    pub atlas_png: Vec<u8>,
}

/// On-disk file paths written by [`write_textured_obj`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TexturedMeshPaths {
    /// Path to `<base_name>.obj`.
    pub obj_path: PathBuf,
    /// Path to `<base_name>.mtl`.
    pub mtl_path: PathBuf,
    /// Path to `<base_name>_atlas.png`.
    pub atlas_png_path: PathBuf,
}

/// Encode a textured **`gaia::IndexedMesh<f64>`** into Wavefront OBJ, MTL, and `consus-raster`
/// PNG texture atlas bytes.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] for invalid mesh or UV connectivity, or if PNG
/// encoding fails.
pub fn encode_textured_obj_assets(
    mesh: &IndexedMesh<f64>,
    layout: &UvAtlasLayout,
    atlas_rgb: &RgbImage,
    mtl_filename: &str,
    texture_filename: &str,
) -> Result<TexturedMeshAssets> {
    geometry::validate(mesh, layout)?;
    let mut mesh_out = mesh.clone();
    mesh_out.recompute_normals_weighted(gaia::domain::mesh::indexed::NormalWeighting::Area);
    let mut obj_bytes = Vec::with_capacity(
        mesh_out.vertex_count() * 32 + layout.uvs.len() * 20 + mesh_out.face_count() * 36,
    );
    write_obj_with_uv(
        &mut obj_bytes,
        &mesh_out,
        layout,
        Some(mtl_filename),
        Some("material_0"),
    )
    .map_err(|_| TheiaError::Numerical("gaia write_obj_with_uv failed"))?;
    let obj = String::from_utf8(obj_bytes)
        .map_err(|_| TheiaError::Numerical("OBJ output is not valid UTF-8"))?;

    let mut mtl = String::with_capacity(192);
    let _ = writeln!(mtl, "# Material exported by Atlas theia-mvs");
    let _ = writeln!(mtl, "newmtl material_0");
    let _ = writeln!(mtl, "Ka 1.000000 1.000000 1.000000");
    let _ = writeln!(mtl, "Kd 1.000000 1.000000 1.000000");
    let _ = writeln!(mtl, "Ks 0.000000 0.000000 0.000000");
    let _ = writeln!(mtl, "d 1.000000");
    let _ = writeln!(mtl, "illum 1");
    let _ = writeln!(mtl, "map_Kd {texture_filename}");

    let atlas_png = png::encode_rgb(atlas_rgb.as_raw(), atlas_rgb.width(), atlas_rgb.height())
        .map_err(|_| TheiaError::Numerical("consus-raster PNG atlas encoding failed"))?;

    Ok(TexturedMeshAssets {
        obj,
        mtl,
        atlas_png,
    })
}

/// Write a textured mesh (`<base_name>.obj`, `<base_name>.mtl`, and `<base_name>_atlas.png`) to
/// `output_dir`.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if encoding or filesystem I/O fails.
pub fn write_textured_obj(
    output_dir: impl AsRef<Path>,
    base_name: &str,
    mesh: &IndexedMesh<f64>,
    layout: &UvAtlasLayout,
    atlas_rgb: &RgbImage,
) -> Result<TexturedMeshPaths> {
    if base_name.is_empty()
        || base_name.contains('/')
        || base_name.contains('\\')
        || base_name.contains("..")
    {
        return Err(TheiaError::Numerical(
            "base_name must be a non-empty filename stem without path separators",
        ));
    }
    let dir = output_dir.as_ref();
    std::fs::create_dir_all(dir)
        .map_err(|_| TheiaError::Numerical("failed to create textured OBJ output directory"))?;
    let mtl_name = format!("{base_name}.mtl");
    let png_name = format!("{base_name}_atlas.png");
    let assets = encode_textured_obj_assets(mesh, layout, atlas_rgb, &mtl_name, &png_name)?;

    let obj_path = dir.join(format!("{base_name}.obj"));
    let mtl_path = dir.join(&mtl_name);
    let atlas_png_path = dir.join(&png_name);
    std::fs::write(&obj_path, assets.obj.as_bytes())
        .map_err(|_| TheiaError::Numerical("failed to write textured OBJ file"))?;
    std::fs::write(&mtl_path, assets.mtl.as_bytes())
        .map_err(|_| TheiaError::Numerical("failed to write textured MTL file"))?;
    std::fs::write(&atlas_png_path, &assets.atlas_png)
        .map_err(|_| TheiaError::Numerical("failed to write PNG texture atlas file"))?;

    Ok(TexturedMeshPaths {
        obj_path,
        mtl_path,
        atlas_png_path,
    })
}
