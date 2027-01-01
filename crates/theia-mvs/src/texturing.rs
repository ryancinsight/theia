//! Chart-based UV parameterization, `moirai`-parallel occlusion-aware multi-band texture atlas
//! baking, gutter dilation, and Wavefront OBJ + MTL + `consus-raster` PNG export for
//! **`gaia::IndexedMesh<f64>`**.

use crate::sparse_tsdf::ColorView;
use gaia::domain::core::index::VertexId;
pub use gaia::{IndexedMesh, UvAtlasConfig, UvAtlasLayout, parameterize_mesh_uv};
mod filter;
mod geometry;
use filter::{
    compute_low_pass_rgb, dilate_atlas_gutters_rgba, sample_f32_plane_bilinear, sample_rgb_bilinear,
};
mod export;
pub use export::{
    TexturedMeshAssets, TexturedMeshPaths, encode_textured_obj_assets, write_textured_obj,
};
use theia_core::{CameraModel, Result, RgbImage, TheiaError};

/// Configuration for occlusion-aware texture atlas baking ([`bake_texture_atlas`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextureBakeConfig {
    /// Minimum viewing cosine `n_world · to_cam_dir` to accept a camera sample.
    pub min_normal_cos: f64,
    /// Depth-buffer occlusion tolerance `|pc.z - depth_obs| <= depth_tol` (when depth maps are supplied).
    pub depth_tol: f64,
    /// Number of gutter dilation passes applied after baking to eliminate chart-seam dark fringes.
    pub gutter_dilation_px: u32,
    /// Fallback RGB color for texels unseen by any valid camera.
    pub fallback_rgb: [u8; 3],
}

impl Default for TextureBakeConfig {
    fn default() -> Self {
        Self {
            min_normal_cos: 0.15,
            depth_tol: 8.0,
            gutter_dilation_px: 4,
            fallback_rgb: [169, 178, 190],
        }
    }
}

/// Monomorphized compile-time texture blending strategy for [`bake_texture_atlas_with`].
pub trait TextureBlendKernel: Copy + Default + Send + Sync + 'static {
    /// Whether this strategy requires precomputed low-pass RGB planes per camera view.
    const NEEDS_LOW_PASS: bool;

    /// Combine accumulated multi-view weighted low-frequency/full color and highest-weight
    /// frontal view residual into a final RGB texel.
    fn finalize(
        low_sum: [f64; 3],
        weight_sum: f64,
        best_rgb: [f64; 3],
        best_low: [f64; 3],
    ) -> [u8; 3];
}

/// Cosine-weighted occlusion-gated multi-view average blending.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightedAverageBlend;

impl TextureBlendKernel for WeightedAverageBlend {
    const NEEDS_LOW_PASS: bool = false;

    #[inline]
    fn finalize(
        low_sum: [f64; 3],
        weight_sum: f64,
        _best_rgb: [f64; 3],
        _best_low: [f64; 3],
    ) -> [u8; 3] {
        let inv = 1.0 / weight_sum;
        [
            (low_sum[0] * inv).round().clamp(0.0, 255.0) as u8,
            (low_sum[1] * inv).round().clamp(0.0, 255.0) as u8,
            (low_sum[2] * inv).round().clamp(0.0, 255.0) as u8,
        ]
    }
}

/// Two-band (Burt–Adelson / MVS-Texturing style) blending: combines smooth exposure-consistent
/// low-frequency color averaged across all visible views with crisp ghost-free high-frequency
/// detail `(I_best - L_best)` from the most frontal unoccluded camera.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultiBandBlend;

impl TextureBlendKernel for MultiBandBlend {
    const NEEDS_LOW_PASS: bool = true;

    #[inline]
    fn finalize(
        low_sum: [f64; 3],
        weight_sum: f64,
        best_rgb: [f64; 3],
        best_low: [f64; 3],
    ) -> [u8; 3] {
        let inv = 1.0 / weight_sum;
        let r = low_sum[0] * inv + (best_rgb[0] - best_low[0]);
        let g = low_sum[1] * inv + (best_rgb[1] - best_low[1]);
        let b = low_sum[2] * inv + (best_rgb[2] - best_low[2]);
        [
            r.round().clamp(0.0, 255.0) as u8,
            g.round().clamp(0.0, 255.0) as u8,
            b.round().clamp(0.0, 255.0) as u8,
        ]
    }
}

/// Bake an occlusion-aware multi-band blended RGB texture atlas (`MultiBandBlend`) in parallel
/// using `moirai` for a parameterized **`gaia::IndexedMesh<f64>`**.
///
/// # Errors
/// Returns [`TheiaError::InvalidImageBuffer`] if atlas dimensions fail image buffer allocation
/// or [`TheiaError::Numerical`] for out-of-range vertex or texture indices.
pub fn bake_texture_atlas<C: CameraModel<f64> + Sync>(
    mesh: &IndexedMesh<f64>,
    layout: &UvAtlasLayout,
    views: &[ColorView<'_, C>],
    cfg: TextureBakeConfig,
) -> Result<RgbImage> {
    bake_texture_atlas_with::<C, MultiBandBlend>(mesh, layout, views, cfg)
}

/// Monomorphized variant of [`bake_texture_atlas`] parameterized by compile-time blend strategy
/// `B: TextureBlendKernel` ([`MultiBandBlend`] or [`WeightedAverageBlend`]).
///
/// # Errors
/// Returns [`TheiaError::InvalidImageBuffer`] if atlas dimensions fail image buffer allocation
/// or [`TheiaError::Numerical`] for out-of-range vertex or texture indices.
#[allow(clippy::too_many_lines)]
pub fn bake_texture_atlas_with<C: CameraModel<f64> + Sync, B: TextureBlendKernel>(
    mesh: &IndexedMesh<f64>,
    layout: &UvAtlasLayout,
    views: &[ColorView<'_, C>],
    cfg: TextureBakeConfig,
) -> Result<RgbImage> {
    struct RasterTri<'a> {
        vertices: &'a [VertexId; 3],
        uv_px: [[f64; 2]; 3],
        inv_area: f64,
        min_x: usize,
        max_x: usize,
    }

    let aw = layout.atlas_width as usize;
    let ah = layout.atlas_height as usize;
    geometry::validate(mesh, layout)?;
    if aw == 0 || ah == 0 || mesh.faces.is_empty() {
        return RgbImage::from_pixel(
            layout.atlas_width.max(1),
            layout.atlas_height.max(1),
            &cfg.fallback_rgb,
        );
    }

    // Validate the pixel extent before allocating any row buckets.
    let mut rgba =
        theia_core::RgbaImage::try_new(layout.atlas_width, layout.atlas_height)?.into_raw();
    let normals = geometry::shading_normals(mesh);

    let low_pass_planes: Vec<Vec<[f32; 3]>> = if B::NEEDS_LOW_PASS {
        moirai::map_collect_with::<moirai::Parallel, _, _, _>(views, |v| {
            compute_low_pass_rgb(v.rgb)
        })
    } else {
        Vec::new()
    };

    // Precompute per-triangle UV pixel coordinates and flat CSR row-index buckets for race-free
    // parallel baking (2 allocations instead of `atlas_height` heap `Vec`s).
    let aw_f = aw as f64;
    let ah_f = ah as f64;
    let mut tris = Vec::<RasterTri>::with_capacity(mesh.faces.len());
    let mut tri_y_ranges = Vec::<(usize, usize)>::with_capacity(mesh.faces.len());
    let mut row_counts = vec![0usize; ah];

    for (face, &[t0, t1, t2]) in mesh.faces.iter().zip(&layout.face_uvs) {
        let [uv0, uv1, uv2] = [t0, t1, t2].map(|index| layout.uvs[index]);
        let q0 = [f64::from(uv0[0]) * aw_f, (1.0 - f64::from(uv0[1])) * ah_f];
        let q1 = [f64::from(uv1[0]) * aw_f, (1.0 - f64::from(uv1[1])) * ah_f];
        let q2 = [f64::from(uv2[0]) * aw_f, (1.0 - f64::from(uv2[1])) * ah_f];
        let area2 = (q1[0] - q0[0]) * (q2[1] - q0[1]) - (q2[0] - q0[0]) * (q1[1] - q0[1]);
        if area2.abs() < 1e-6 {
            continue;
        }
        let min_x = q0[0]
            .min(q1[0])
            .min(q2[0])
            .floor()
            .clamp(0.0, (aw - 1) as f64) as usize;
        let max_x = q0[0]
            .max(q1[0])
            .max(q2[0])
            .ceil()
            .clamp(0.0, (aw - 1) as f64) as usize;
        let min_y = q0[1]
            .min(q1[1])
            .min(q2[1])
            .floor()
            .clamp(0.0, (ah - 1) as f64) as usize;
        let max_y = q0[1]
            .max(q1[1])
            .max(q2[1])
            .ceil()
            .clamp(0.0, (ah - 1) as f64) as usize;
        tris.push(RasterTri {
            vertices: &face.vertices,
            uv_px: [q0, q1, q2],
            inv_area: 1.0 / area2,
            min_x,
            max_x,
        });
        tri_y_ranges.push((min_y, max_y));
        for count in &mut row_counts[min_y..=max_y] {
            *count += 1;
        }
    }
    let mut row_offsets = Vec::with_capacity(ah + 1);
    let mut total_refs = 0usize;
    row_offsets.push(0);
    for &c in &row_counts {
        total_refs = total_refs
            .checked_add(c)
            .ok_or(TheiaError::Numerical("atlas row reference count overflow"))?;
        row_offsets.push(total_refs);
    }
    let mut row_tris = Vec::new();
    row_tris
        .try_reserve_exact(total_refs)
        .map_err(|_| TheiaError::Numerical("atlas row references exceed capacity"))?;
    row_tris.resize(total_refs, 0usize);
    let mut write_heads = row_offsets[..ah].to_vec();
    for (tri_idx, &(min_y, max_y)) in tri_y_ranges.iter().enumerate() {
        for head in &mut write_heads[min_y..=max_y] {
            row_tris[*head] = tri_idx;
            *head += 1;
        }
    }

    // Single-buffer in-place parallel baking: `[R, G, B, filled_flag]` per texel avoids
    // per-row heap allocations and copy-back overhead.
    for px in rgba.chunks_exact_mut(4) {
        px[0] = cfg.fallback_rgb[0];
        px[1] = cfg.fallback_rgb[1];
        px[2] = cfg.fallback_rgb[2];
        px[3] = 0;
    }

    moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
        &mut rgba,
        aw * 4,
        |y, row_rgba| {
            let py = y as f64 + 0.5;
            for &ti in &row_tris[row_offsets[y]..row_offsets[y + 1]] {
                let tri = &tris[ti];
                let [q0, q1, q2] = tri.uv_px;
                let positions = tri.vertices.map(|id| *mesh.vertices.position(id).coords());
                let directions = tri.vertices.map(|id| normals[id.as_usize()]);
                for x in tri.min_x..=tri.max_x {
                    let off = x * 4;
                    if row_rgba[off + 3] != 0 {
                        continue;
                    }
                    let px = x as f64 + 0.5;
                    let w0 =
                        ((q1[0] - px) * (q2[1] - py) - (q2[0] - px) * (q1[1] - py)) * tri.inv_area;
                    let w1 =
                        ((q2[0] - px) * (q0[1] - py) - (q0[0] - px) * (q2[1] - py)) * tri.inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let pw = positions[0] * w0 + positions[1] * w1 + positions[2] * w2;
                    let n_raw = directions[0] * w0 + directions[1] * w1 + directions[2] * w2;
                    let n_len = n_raw.norm();
                    let nw = if n_len > 1e-8 {
                        Some(n_raw * (1.0 / n_len))
                    } else {
                        None
                    };

                    let mut low_sum = [0.0_f64; 3];
                    let mut weight_sum = 0.0_f64;
                    let mut best_w = -1.0_f64;
                    let mut best_rgb = [0.0_f64; 3];
                    let mut best_low = [0.0_f64; 3];

                    for (vi, view) in views.iter().enumerate() {
                        let pc = view.pose.transform_point(pw);
                        if !pc.z.is_finite() || pc.z <= 1e-3 {
                            continue;
                        }
                        let cos_w = if let Some(n) = nw {
                            let to_cam = view.pose.center() - pw;
                            let dist = to_cam.norm();
                            if dist <= 1e-6 {
                                continue;
                            }
                            let cos_t = n.dot(to_cam * (1.0 / dist));
                            if cos_t < cfg.min_normal_cos {
                                continue;
                            }
                            cos_t * cos_t
                        } else {
                            1.0
                        };
                        let Some(uv) = view.cam.project(pc) else {
                            continue;
                        };
                        let (fw, fh) = view.rgb.dimensions();
                        if fw < 2 || fh < 2 {
                            continue;
                        }
                        let Some(rgb_s) = sample_rgb_bilinear(view.rgb, uv.x, uv.y) else {
                            continue;
                        };
                        if let Some(dm) = view.depth {
                            let (dw, dh) = view.depth_dims;
                            if dw > 0
                                && dh > 0
                                && dm.len() >= (dw as usize).saturating_mul(dh as usize)
                            {
                                let dx = ((uv.x / f64::from(fw)) * f64::from(dw))
                                    .round()
                                    .clamp(0.0, f64::from(dw - 1))
                                    as u32;
                                let dy = ((uv.y / f64::from(fh)) * f64::from(dh))
                                    .round()
                                    .clamp(0.0, f64::from(dh - 1))
                                    as u32;
                                let d_obs = dm[(dy * dw + dx) as usize];
                                if !d_obs.is_finite()
                                    || (pc.z - f64::from(d_obs)).abs() > cfg.depth_tol
                                {
                                    continue;
                                }
                            }
                        }
                        // Smooth border feathering so camera edges never produce seam lines.
                        let edge_dist =
                            uv.x.min(uv.y)
                                .min(f64::from(fw - 1) - uv.x)
                                .min(f64::from(fh - 1) - uv.y)
                                .max(0.0);
                        let border_w = (edge_dist / 16.0).clamp(0.05, 1.0);
                        let w_total = (cos_w * border_w).max(1e-6);

                        let low_s = if B::NEEDS_LOW_PASS {
                            sample_f32_plane_bilinear(
                                &low_pass_planes[vi],
                                fw as usize,
                                fh as usize,
                                uv.x,
                                uv.y,
                            )
                        } else {
                            rgb_s
                        };
                        low_sum[0] += low_s[0] * w_total;
                        low_sum[1] += low_s[1] * w_total;
                        low_sum[2] += low_s[2] * w_total;
                        weight_sum += w_total;
                        if w_total > best_w {
                            best_w = w_total;
                            best_rgb = rgb_s;
                            best_low = low_s;
                        }
                    }

                    if weight_sum > 0.0 {
                        let col = B::finalize(low_sum, weight_sum, best_rgb, best_low);
                        row_rgba[off..off + 3].copy_from_slice(&col);
                        row_rgba[off + 3] = 255;
                    }
                }
            }
        },
    );

    dilate_atlas_gutters_rgba(&mut rgba, aw, ah, cfg.gutter_dilation_px);
    // Compact in increasing order. Each RGB destination ends before the
    // next unread RGBA source because 3(i+1) <= 4(i+1).
    for i in 0..rgba.len() / 4 {
        rgba.copy_within(4 * i..4 * i + 3, 3 * i);
    }
    rgba.truncate(aw * ah * 3);
    RgbImage::from_raw(layout.atlas_width, layout.atlas_height, rgba)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
