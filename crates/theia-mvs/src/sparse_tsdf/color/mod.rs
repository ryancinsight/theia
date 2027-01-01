//! Camera visibility, zero-churn stack-buffered multi-view vertex coloring, and shadow-aware
//! linear-light equalization.
use leto::Vector3;
use theia_core::{CameraModel, CameraPose, RgbImage};

mod visibility;

/// Camera view input for occlusion-aware vertex coloring ([`color_mesh_vertices_occluded`]).
#[derive(Clone, Copy)]
pub struct ColorView<'a, C> {
    /// World-to-camera pose.
    pub pose: CameraPose,
    /// Full-resolution camera model matching `rgb`.
    pub cam: &'a C,
    /// Full-resolution RGB photo.
    pub rgb: &'a RgbImage,
    /// Optional row-major camera-space depth map. With no map, depth gating
    /// is disabled. An empty extent, insufficient storage, or a nonpositive
    /// or nonfinite observation excludes this view at the sample. Trailing
    /// elements beyond the declared image are ignored.
    pub depth: Option<&'a [f32]>,
    /// `(width, height)` of `depth` (ignored when `depth` is `None`).
    pub depth_dims: (u32, u32),
}

/// Configuration for shadow-aware multi-view vertex coloring ([`color_mesh_vertices_with_config`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexColorConfig {
    /// Minimum viewing cosine `n_world · to_cam_dir` to accept a camera observation.
    pub min_normal_cos: f64,
    /// Depth-buffer occlusion tolerance `|pc.z - depth_obs| <= depth_tol`.
    pub depth_tol: f64,
    /// Target luminance quantile in `[0.0, 1.0]` used as reference when `>= 3` views observe a
    /// vertex (`0.5` = median; `0.65..0.75` rejects transient cast shadows across views).
    pub luminance_quantile: f64,
    /// Maximum allowed luminance drop below the reference quantile before rejecting a shadowed sample.
    pub dark_tol: f64,
    /// Maximum allowed luminance rise above the reference quantile before rejecting a specular sample.
    pub bright_tol: f64,
    /// Linear-light chromaticity-preserving mesh shadow-lift strength in `[0.0, 1.0]`
    /// (`0.0` disables post-blend shadow equalization).
    pub shadow_lift: f64,
    /// Use bilinear RGB sampling instead of nearest-pixel sampling.
    pub bilinear: bool,
    /// Fallback RGB color for vertices unseen by any valid camera.
    pub fallback_rgb: [u8; 3],
}

impl Default for VertexColorConfig {
    fn default() -> Self {
        Self {
            min_normal_cos: 0.2,
            depth_tol: 8.0,
            luminance_quantile: 0.5,
            dark_tol: 35.0,
            bright_tol: 35.0,
            shadow_lift: 0.0,
            bilinear: false,
            fallback_rgb: [169, 178, 190],
        }
    }
}

impl VertexColorConfig {
    /// Shadow-aware preset: uses bilinear sampling, upper-quartile (`0.68`) cast-shadow rejection,
    /// asymmetric dark/specular tolerances, and smooth linear-light shadow equalization (`0.72`).
    #[must_use]
    pub const fn shadow_aware(min_normal_cos: f64, depth_tol: f64) -> Self {
        Self {
            min_normal_cos,
            depth_tol,
            luminance_quantile: 0.68,
            dark_tol: 26.0,
            bright_tol: 38.0,
            shadow_lift: 0.72,
            bilinear: true,
            fallback_rgb: [169, 178, 190],
        }
    }
}

#[inline]
fn srgb_to_lin(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lin_to_srgb(c: f64) -> f64 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn sample_view_rgb(rgb: &RgbImage, x: f64, y: f64, bilinear: bool) -> Option<[f64; 3]> {
    let (fw, fh) = rgb.dimensions();
    if bilinear && fw >= 2 && fh >= 2 {
        let max_x = f64::from(fw - 1);
        let max_y = f64::from(fh - 1);
        if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 || x > max_x || y > max_y {
            return None;
        }
        let x0 = (x.floor() as usize).min(fw as usize - 2);
        let y0 = (y.floor() as usize).min(fh as usize - 2);
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;
        let raw = rgb.as_raw();
        let w = fw as usize;
        let i00 = (y0 * w + x0) * 3;
        let i10 = i00 + 3;
        let i01 = i00 + w * 3;
        let i11 = i01 + 3;
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        return Some([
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
        ]);
    }
    let (px, py) = (x.round(), y.round());
    // Validate the rounded coordinates before narrowing. Out-of-frame
    // values above u32::MAX must never alias a valid pixel.
    if px < 0.0 || py < 0.0 || px >= f64::from(fw) || py >= f64::from(fh) {
        return None;
    }
    let p = rgb.pixel(px as u32, py as u32)?;
    Some([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
}

fn blend_vertex_samples(
    samples: &[([f64; 3], f64, f64)],
    cfg: &VertexColorConfig,
) -> Option<[u8; 3]> {
    if samples.is_empty() {
        return None;
    }
    let ref_lum = if samples.len() >= 3 {
        let mut stack_lums = [0.0_f64; 32];
        let mut heap_lums = Vec::new();
        let lums: &mut [f64] = if samples.len() <= 32 {
            for (dst, s) in stack_lums.iter_mut().zip(samples) {
                *dst = s.2;
            }
            &mut stack_lums[..samples.len()]
        } else {
            heap_lums.extend(samples.iter().map(|s| s.2));
            &mut heap_lums
        };
        lums.sort_by(f64::total_cmp);
        let q = if cfg.luminance_quantile.is_finite() {
            cfg.luminance_quantile.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let q_idx = if (q - 0.5).abs() <= 1e-12 {
            lums.len() / 2
        } else {
            ((lums.len() - 1) as f64 * q).round() as usize
        };
        Some(lums[q_idx.min(lums.len() - 1)])
    } else {
        None
    };
    let (mut sr, mut sg, mut sb, mut wsum) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &(rgb, w, lum) in samples {
        if let Some(rl) = ref_lum
            && (lum < rl - cfg.dark_tol || lum > rl + cfg.bright_tol)
        {
            continue;
        }
        sr += rgb[0] * w;
        sg += rgb[1] * w;
        sb += rgb[2] * w;
        wsum += w;
    }
    if wsum <= 0.0 {
        for &(rgb, w, _) in samples {
            sr += rgb[0] * w;
            sg += rgb[1] * w;
            sb += rgb[2] * w;
            wsum += w;
        }
    }
    Some([
        (sr / wsum).round().clamp(0.0, 255.0) as u8,
        (sg / wsum).round().clamp(0.0, 255.0) as u8,
        (sb / wsum).round().clamp(0.0, 255.0) as u8,
    ])
}

/// Apply chromaticity-preserving linear-light shadow equalization across observed mesh vertices.
///
/// Lifts shadowed vertices smoothly toward the mesh's 90th-percentile lit luminance while
/// preserving highlights and exact CIE chromaticity ratios.
fn apply_mesh_shadow_lift(colors: &mut [[u8; 3]], observed: &[bool], strength: f64) {
    let lift = strength.clamp(0.0, 1.0);
    if lift <= 1e-6 || colors.is_empty() {
        return;
    }
    let mut y_vals = Vec::with_capacity(colors.len());
    for (col, &obs) in colors.iter().zip(observed) {
        if !obs {
            continue;
        }
        let rl = srgb_to_lin(f64::from(col[0]) / 255.0);
        let gl = srgb_to_lin(f64::from(col[1]) / 255.0);
        let bl = srgb_to_lin(f64::from(col[2]) / 255.0);
        let y = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl;
        if y > 1e-4 {
            y_vals.push(y);
        }
    }
    if y_vals.len() < 8 {
        return;
    }
    let k90 = (y_vals.len() - 1) * 90 / 100;
    let (_, nth, _) = y_vals.select_nth_unstable_by(k90, f64::total_cmp);
    let y_ref = (*nth).clamp(0.08, 0.95);
    for (col, &obs) in colors.iter_mut().zip(observed) {
        if !obs {
            continue;
        }
        let rl = srgb_to_lin(f64::from(col[0]) / 255.0);
        let gl = srgb_to_lin(f64::from(col[1]) / 255.0);
        let bl = srgb_to_lin(f64::from(col[2]) / 255.0);
        let y = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl;
        if y <= 1e-4 || y >= y_ref {
            continue;
        }
        let u = (y / y_ref).clamp(1e-4, 1.0);
        // Smooth shadow-only gamma curve: strongest lift for deeply shadowed surfaces (u << 1),
        // strictly C^1 continuous and monotonic on (0, 1] with unity gain at y_ref.
        let gamma = 1.0 - 0.72 * lift * (1.0 - u);
        let y_new = y_ref * u.powf(gamma);
        let gain = (y_new / y).clamp(1.0, 3.6);
        let max_c = (rl * gain).max(gl * gain).max(bl * gain);
        let eff_gain = if max_c > 1.0 { gain / max_c } else { gain };
        *col = [
            (lin_to_srgb(rl * eff_gain) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8,
            (lin_to_srgb(gl * eff_gain) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8,
            (lin_to_srgb(bl * eff_gain) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8,
        ];
    }
}

/// Color mesh vertices in parallel using `moirai` with configurable cast-shadow quantile
/// trimming, optional bilinear RGB sampling, and chromaticity-preserving linear-light shadow lift.
///
/// Uses a zero-heap stack buffer for up to 32 observing cameras per vertex, eliminating hundreds of
/// thousands of per-vertex heap allocations on dense meshes.
#[must_use]
pub fn color_mesh_vertices_with_config<C: CameraModel<f64> + Sync>(
    vertices: &[[f64; 3]],
    normals: &[[f64; 3]],
    views: &[ColorView<'_, C>],
    cfg: VertexColorConfig,
) -> Vec<[u8; 3]> {
    if vertices.is_empty() || views.is_empty() {
        return vec![cfg.fallback_rgb; vertices.len()];
    }
    let sample_vertex = |vi: usize| -> ([u8; 3], bool) {
        let pw = Vector3::from(vertices[vi]);
        let nw = normals.get(vi).copied().and_then(|n| {
            let v = Vector3::from(n);
            let len = v.norm();
            if len > 1e-8 {
                Some(v * (1.0 / len))
            } else {
                None
            }
        });
        let mut stack_buf = [([0.0_f64; 3], 0.0_f64, 0.0_f64); 32];
        let mut stack_len = 0usize;
        let mut heap_buf = Vec::<([f64; 3], f64, f64)>::new();
        for view in views {
            let Some((uv, cosine)) =
                view.visible_projection(pw, nw, cfg.min_normal_cos, cfg.depth_tol)
            else {
                continue;
            };
            let cos_w = cosine.max(1e-3);
            let w = cos_w * cos_w;
            let Some(rgb) = sample_view_rgb(view.rgb, uv.x, uv.y, cfg.bilinear) else {
                continue;
            };
            let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            let entry = (rgb, w, lum);
            if heap_buf.is_empty() && stack_len < stack_buf.len() {
                stack_buf[stack_len] = entry;
                stack_len += 1;
            } else {
                if heap_buf.is_empty() {
                    heap_buf.reserve(views.len());
                    heap_buf.extend_from_slice(&stack_buf[..stack_len]);
                }
                heap_buf.push(entry);
            }
        }
        let slice = if heap_buf.is_empty() {
            &stack_buf[..stack_len]
        } else {
            &heap_buf[..]
        };
        blend_vertex_samples(slice, &cfg).map_or((cfg.fallback_rgb, false), |col| (col, true))
    };

    if !(cfg.shadow_lift.is_finite() && cfg.shadow_lift > 0.0) {
        return moirai::map_collect_index_with::<moirai::Parallel, _, _>(vertices.len(), |vi| {
            sample_vertex(vi).0
        });
    }
    let per_vert: Vec<([u8; 3], bool)> =
        moirai::map_collect_index_with::<moirai::Parallel, _, _>(vertices.len(), sample_vertex);
    let mut colors = Vec::with_capacity(per_vert.len());
    let mut observed = Vec::with_capacity(per_vert.len());
    for (c, obs) in per_vert {
        colors.push(c);
        observed.push(obs);
    }
    apply_mesh_shadow_lift(&mut colors, &observed, cfg.shadow_lift);
    colors
}

/// Color mesh vertices in parallel using `moirai`, strictly gating out back-facing cameras
/// (`view_dir · n_world < min_normal_cos`) and occluded cameras (`|pc.z - depth| > depth_tol`).
/// Uses nearest-pixel RGB sampling (preserving border half-pixel tie rules), `cos^2(theta)`
/// frontal weighting, and median-luminance outlier rejection when `>= 3` views observe a vertex.
#[must_use]
pub fn color_mesh_vertices_occluded<C: CameraModel<f64> + Sync>(
    vertices: &[[f64; 3]],
    normals: &[[f64; 3]],
    views: &[ColorView<'_, C>],
    min_normal_cos: f64,
    depth_tol: f64,
) -> Vec<[u8; 3]> {
    color_mesh_vertices_with_config(
        vertices,
        normals,
        views,
        VertexColorConfig {
            min_normal_cos,
            depth_tol,
            ..VertexColorConfig::default()
        },
    )
}
