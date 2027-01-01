//! Chart-based UV parameterization, `moirai`-parallel occlusion-aware multi-band texture atlas
//! baking, gutter dilation, and Wavefront OBJ + MTL + `consus-raster` PNG export for
//! **`gaia::IndexedMesh<f64>`**.

use crate::sparse_tsdf::ColorView;
use consus_raster::png;
use gaia::infrastructure::io::obj::write_obj_with_uv;
pub use gaia::{IndexedMesh, UvAtlasConfig, UvAtlasLayout, parameterize_mesh_uv};
use leto::Vector3;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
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

/// Fast separable 5-tap box low-pass filter on an RGB image for two-band texture blending.
fn compute_low_pass_rgb(rgb: &RgbImage) -> Vec<[f32; 3]> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    let raw = rgb.as_raw();
    let mut tmp = vec![[0.0_f32; 3]; n];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            let inv = 1.0 / ((x1 - x0 + 1) as f32);
            let (mut sr, mut sg, mut sb) = (0.0_f32, 0.0_f32, 0.0_f32);
            for xi in x0..=x1 {
                let off = (row + xi) * 3;
                sr += f32::from(raw[off]);
                sg += f32::from(raw[off + 1]);
                sb += f32::from(raw[off + 2]);
            }
            tmp[row + x] = [sr * inv, sg * inv, sb * inv];
        }
    }
    let mut out = vec![[0.0_f32; 3]; n];
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h - 1);
        let inv = 1.0 / ((y1 - y0 + 1) as f32);
        let row = y * w;
        for x in 0..w {
            let (mut sr, mut sg, mut sb) = (0.0_f32, 0.0_f32, 0.0_f32);
            for yi in y0..=y1 {
                let p = tmp[yi * w + x];
                sr += p[0];
                sg += p[1];
                sb += p[2];
            }
            out[row + x] = [sr * inv, sg * inv, sb * inv];
        }
    }
    out
}

#[inline]
fn sample_rgb_bilinear(rgb: &RgbImage, x: f64, y: f64) -> Option<[f64; 3]> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    if w < 2 || h < 2 || !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
        return None;
    }
    let max_x = (w - 1) as f64;
    let max_y = (h - 1) as f64;
    if x > max_x || y > max_y {
        return None;
    }
    let x0 = (x.floor() as usize).min(w - 2);
    let y0 = (y.floor() as usize).min(h - 2);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let raw = rgb.as_raw();
    let i00 = (y0 * w + x0) * 3;
    let i10 = i00 + 3;
    let i01 = i00 + w * 3;
    let i11 = i01 + 3;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    Some([
        f64::from(raw[i00]) * w00
            + f64::from(raw[i10]) * w10
            + f64::from(raw[i01]) * w01
            + f64::from(raw[i11]) * w11,
        f64::from(raw[i00 + 1]) * w00
            + f64::from(raw[i10 + 1]) * w10
            + f64::from(raw[i01 + 1]) * w01
            + f64::from(raw[i11 + 1]) * w11,
        f64::from(raw[i00 + 2]) * w00
            + f64::from(raw[i10 + 2]) * w10
            + f64::from(raw[i01 + 2]) * w01
            + f64::from(raw[i11 + 2]) * w11,
    ])
}

#[inline]
fn sample_f32_plane_bilinear(plane: &[[f32; 3]], w: usize, h: usize, x: f64, y: f64) -> [f64; 3] {
    let x0 = (x.floor().max(0.0) as usize).min(w.saturating_sub(2));
    let y0 = (y.floor().max(0.0) as usize).min(h.saturating_sub(2));
    let fx = (x - x0 as f64).clamp(0.0, 1.0);
    let fy = (y - y0 as f64).clamp(0.0, 1.0);
    let i00 = y0 * w + x0;
    let i10 = i00 + 1;
    let i01 = i00 + w;
    let i11 = i01 + 1;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let p00 = plane[i00];
    let p10 = plane[i10];
    let p01 = plane[i01];
    let p11 = plane[i11];
    [
        f64::from(p00[0]) * w00
            + f64::from(p10[0]) * w10
            + f64::from(p01[0]) * w01
            + f64::from(p11[0]) * w11,
        f64::from(p00[1]) * w00
            + f64::from(p10[1]) * w10
            + f64::from(p01[1]) * w01
            + f64::from(p11[1]) * w11,
        f64::from(p00[2]) * w00
            + f64::from(p10[2]) * w10
            + f64::from(p01[2]) * w01
            + f64::from(p11[2]) * w11,
    ]
}

fn compute_vertex_normals(verts: &[Vector3<f64>], faces: &[[usize; 3]]) -> Vec<Vector3<f64>> {
    let mut normals = vec![Vector3::zeros(); verts.len()];
    for &[a, b, c] in faces {
        let fn_vec = (verts[b] - verts[a]).cross(verts[c] - verts[a]);
        normals[a] += fn_vec;
        normals[b] += fn_vec;
        normals[c] += fn_vec;
    }
    for n in &mut normals {
        let len = n.norm();
        if len > 1e-12 {
            *n *= 1.0 / len;
        }
    }
    normals
}

fn dilate_atlas_gutters_rgba(rgba: &mut [u8], w: usize, h: usize, passes: u32) {
    const OFFSETS: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    if passes == 0 || w == 0 || h == 0 {
        return;
    }
    let mut next = rgba.to_vec();
    for _ in 0..passes {
        let mut changed = false;
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                if rgba[off + 3] != 0 {
                    continue;
                }
                let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
                for &(dx, dy) in &OFFSETS {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let noff = (ny as usize * w + nx as usize) * 4;
                        if rgba[noff + 3] != 0 {
                            sr += u32::from(rgba[noff]);
                            sg += u32::from(rgba[noff + 1]);
                            sb += u32::from(rgba[noff + 2]);
                            cnt += 1;
                        }
                    }
                }
                if let (Some(r), Some(g), Some(b)) = (
                    sr.checked_div(cnt),
                    sg.checked_div(cnt),
                    sb.checked_div(cnt),
                ) {
                    next[off] = r as u8;
                    next[off + 1] = g as u8;
                    next[off + 2] = b as u8;
                    next[off + 3] = 255;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        rgba.copy_from_slice(&next);
    }
}

/// Bake an occlusion-aware multi-band blended RGB texture atlas (`MultiBandBlend`) in parallel
/// using `moirai` for a parameterized **`gaia::IndexedMesh<f64>`**.
///
/// # Errors
/// Returns [`TheiaError::InvalidImageBuffer`] if atlas dimensions fail image buffer allocation.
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
/// Returns [`TheiaError::InvalidImageBuffer`] if atlas dimensions fail image buffer allocation.
#[allow(clippy::too_many_lines)]
pub fn bake_texture_atlas_with<C: CameraModel<f64> + Sync, B: TextureBlendKernel>(
    mesh: &IndexedMesh<f64>,
    layout: &UvAtlasLayout,
    views: &[ColorView<'_, C>],
    cfg: TextureBakeConfig,
) -> Result<RgbImage> {
    struct RasterTri {
        p: [Vector3<f64>; 3],
        n: [Vector3<f64>; 3],
        uv_px: [[f64; 2]; 3],
        inv_area: f64,
        min_x: usize,
        max_x: usize,
    }

    let aw = layout.atlas_width as usize;
    let ah = layout.atlas_height as usize;
    if aw == 0 || ah == 0 || mesh.faces.is_empty() || layout.face_uvs.len() != mesh.faces.len() {
        return RgbImage::from_pixel(
            layout.atlas_width.max(1),
            layout.atlas_height.max(1),
            &cfg.fallback_rgb,
        );
    }

    let verts: Vec<Vector3<f64>> = mesh
        .vertices
        .iter()
        .map(|(_, v)| Vector3::new(v.position.x, v.position.y, v.position.z))
        .collect();
    let faces: Vec<[usize; 3]> = mesh
        .faces
        .iter()
        .map(|f| {
            [
                f.vertices[0].as_usize(),
                f.vertices[1].as_usize(),
                f.vertices[2].as_usize(),
            ]
        })
        .collect();
    let normals = compute_vertex_normals(&verts, &faces);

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
    let mut tris = Vec::<RasterTri>::with_capacity(faces.len());
    let mut tri_y_ranges = Vec::<(usize, usize)>::with_capacity(faces.len());
    let mut row_counts = vec![0usize; ah];

    for (&[v0, v1, v2], &[t0, t1, t2]) in faces.iter().zip(&layout.face_uvs) {
        let (Some(&uv0), Some(&uv1), Some(&uv2)) =
            (layout.uvs.get(t0), layout.uvs.get(t1), layout.uvs.get(t2))
        else {
            return Err(TheiaError::Numerical(
                "UV layout face_uvs index out of bounds for layout.uvs",
            ));
        };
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
            p: [verts[v0], verts[v1], verts[v2]],
            n: [normals[v0], normals[v1], normals[v2]],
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
        total_refs += c;
        row_offsets.push(total_refs);
    }
    let mut row_tris = vec![0usize; total_refs];
    let mut write_heads = row_offsets[..ah].to_vec();
    for (tri_idx, &(min_y, max_y)) in tri_y_ranges.iter().enumerate() {
        for head in &mut write_heads[min_y..=max_y] {
            row_tris[*head] = tri_idx;
            *head += 1;
        }
    }

    // Single-buffer in-place parallel baking: `[R, G, B, filled_flag]` per texel avoids
    // per-row heap allocations and copy-back overhead.
    let mut rgba = vec![0u8; aw * ah * 4];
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
                    let pw = tri.p[0] * w0 + tri.p[1] * w1 + tri.p[2] * w2;
                    let n_raw = tri.n[0] * w0 + tri.n[1] * w1 + tri.n[2] * w2;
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
    let mut raw = Vec::with_capacity(aw * ah * 3);
    for px in rgba.chunks_exact(4) {
        raw.extend_from_slice(&px[..3]);
    }
    RgbImage::from_raw(layout.atlas_width, layout.atlas_height, raw)
}

/// Encode a textured **`gaia::IndexedMesh<f64>`** into Wavefront OBJ, MTL, and `consus-raster`
/// PNG texture atlas bytes.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if `layout.face_uvs.len() != mesh.faces.len()` or PNG
/// encoding fails.
pub fn encode_textured_obj_assets(
    mesh: &IndexedMesh<f64>,
    layout: &UvAtlasLayout,
    atlas_rgb: &RgbImage,
    mtl_filename: &str,
    texture_filename: &str,
) -> Result<TexturedMeshAssets> {
    if layout.face_uvs.len() != mesh.faces.len() {
        return Err(TheiaError::Numerical(
            "UV layout face count does not match mesh face count",
        ));
    }
    if layout
        .face_uvs
        .iter()
        .any(|f| f.iter().any(|&ti| ti >= layout.uvs.len()))
    {
        return Err(TheiaError::Numerical(
            "UV layout face_uvs index out of bounds for layout.uvs",
        ));
    }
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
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
        let atlas =
            bake_texture_atlas(&empty, &layout, views, TextureBakeConfig::default()).unwrap();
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
        let atlas =
            bake_texture_atlas(&mesh, &layout, &views, TextureBakeConfig::default()).unwrap();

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
        assert!(
            bake_texture_atlas(&mesh, &bad_layout, &views, TextureBakeConfig::default()).is_err()
        );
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
                u.is_finite()
                    && v.is_finite()
                    && (0.0..=1.0).contains(&u)
                    && (0.0..=1.0).contains(&v),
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
}
