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
    // Validate the rounded coordinates before narrowing. Non-finite or out-of-frame
    // values above u32::MAX must never alias a valid pixel.
    if !px.is_finite()
        || !py.is_finite()
        || px < 0.0
        || py < 0.0
        || px >= f64::from(fw)
        || py >= f64::from(fh)
    {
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

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Compact per-vertex observation metadata computed from the stack-buffered multi-view samples
/// (zero per-vertex heap allocations) for cast-shadow vs dark-albedo discrimination.
#[derive(Clone, Copy)]
struct VertexShadowMeta {
    view_count: u16,
    /// Relative noise-aware multi-view luminance spread
    /// `((lum_max - lum_min - 4.0).max(0.0) / lum_max.max(32.0))` in `[0, 1]`.
    lum_spread: f32,
}

/// Apply chromaticity-preserving linear-light shadow equalization across observed mesh vertices.
///
/// Lifts shadowed vertices smoothly toward the mesh's 90th-percentile lit luminance while
/// preserving highlights and exact CIE chromaticity ratios. Uses multi-view luminance spread to
/// apply full lift to cast shadows and mid-dark recesses while smoothly attenuating lift on
/// vertices that are uniformly near-black across agreeing views (`0.5` confidence at 2 views,
/// full `0.35 * lift` attenuation at `>= 3` views), preserving genuine dark albedo on
/// multi-material scenes without introducing hard view-count seams.
fn apply_mesh_shadow_lift(per_vert: &mut [([u8; 3], VertexShadowMeta)], strength: f64) {
    if !strength.is_finite() {
        return;
    }
    let lift = strength.clamp(0.0, 1.0);
    if lift <= 1e-6 || per_vert.is_empty() {
        return;
    }
    let mut y_vals = Vec::with_capacity(per_vert.len());
    for (col, m) in per_vert.iter() {
        if m.view_count == 0 {
            continue;
        }
        let rl = srgb_to_lin(f64::from(col[0]) / 255.0);
        let gl = srgb_to_lin(f64::from(col[1]) / 255.0);
        let bl = srgb_to_lin(f64::from(col[2]) / 255.0);
        let y = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl;
        if y > 1e-4 {
            y_vals.push(y as f32);
        }
    }
    if y_vals.len() < 8 {
        return;
    }
    let k90 = (y_vals.len() - 1) * 90 / 100;
    let (_, nth, _) = y_vals.select_nth_unstable_by(k90, f32::total_cmp);
    let y_ref = f64::from(*nth).clamp(0.08, 0.95);
    for (col, m) in per_vert.iter_mut() {
        if m.view_count == 0 {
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
        // Multi-material dark-albedo discrimination: apply full lift when multi-view spread
        // indicates transient cast shadow / grazing occlusion OR for mid-dark recesses (`u >= 0.15`),
        // while smoothly attenuating toward `0.35 * lift` on vertices uniformly near-black across
        // agreeing views (`0.5` confidence at 2 views, `1.0` at `>= 3` views to avoid seams).
        // Because `eff_lift(u)` is non-decreasing in `u`, `y_new(u)` stays strictly monotonic on `(0, 1]`.
        let view_conf = match m.view_count {
            0..=1 => 0.0,
            2 => 0.5,
            _ => 1.0,
        };
        let atten = if view_conf > 0.0 {
            let spread_ev = smoothstep(0.08, 0.32, f64::from(m.lum_spread));
            let mid_ev = smoothstep(0.06, 0.15, u);
            let evidence = 1.0 - (1.0 - spread_ev) * (1.0 - mid_ev);
            1.0 - 0.65 * view_conf * (1.0 - evidence)
        } else {
            1.0
        };
        let eff_lift = lift * atten;
        // Smooth shadow-only gamma curve: strongest lift for deeply shadowed surfaces (u << 1),
        // strictly C^1 continuous and monotonic on (0, 1] with unity gain at y_ref. Scaling the
        // gain ceiling by `atten` ensures `view_count == 2` sits smoothly between 1- and 3-view
        // lift even in deep shadows where the raw gamma curve would saturate `3.6`.
        let gamma = 1.0 - 0.72 * eff_lift * (1.0 - u);
        let y_new = y_ref * u.powf(gamma);
        let max_gain = 1.0 + 2.6 * atten;
        let gain = (y_new / y).clamp(1.0, max_gain);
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
    let sample_vertex = |vi: usize| -> ([u8; 3], VertexShadowMeta) {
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
        let lum_spread = if slice.len() >= 2 {
            let mut lum_min = f64::INFINITY;
            let mut lum_max = 0.0_f64;
            for &(_, _, lum) in slice {
                lum_min = lum_min.min(lum);
                lum_max = lum_max.max(lum);
            }
            // Subtract a modest 8-bit quantization / low-light read-noise deadband (4.0 DN ≈ ±2 DN)
            // and floor the denominator at 32.0 (paired with smoothstep(0.08, 0.32)) so very dark
            // vertices and ±4 DN high-ISO read noise stay damped while genuine cast shadows
            // spanning tens of gray levels still trigger full lift.
            ((lum_max - lum_min - 4.0).max(0.0) / lum_max.max(32.0)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let view_count = slice.len().min(usize::from(u16::MAX)) as u16;
        blend_vertex_samples(slice, &cfg).map_or(
            (
                cfg.fallback_rgb,
                VertexShadowMeta {
                    view_count: 0,
                    lum_spread: 0.0,
                },
            ),
            |col| {
                (
                    col,
                    VertexShadowMeta {
                        view_count,
                        lum_spread,
                    },
                )
            },
        )
    };

    if !(cfg.shadow_lift.is_finite() && cfg.shadow_lift > 0.0) {
        return moirai::map_collect_index_with::<moirai::Parallel, _, _>(vertices.len(), |vi| {
            sample_vertex(vi).0
        });
    }
    let mut per_vert: Vec<([u8; 3], VertexShadowMeta)> =
        moirai::map_collect_index_with::<moirai::Parallel, _, _>(vertices.len(), sample_vertex);
    apply_mesh_shadow_lift(&mut per_vert, cfg.shadow_lift);
    per_vert.into_iter().map(|(c, _)| c).collect()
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

#[cfg(test)]
mod tests {
    use super::*;
    use theia_core::Pinhole;

    #[test]
    fn shadow_lift_preserves_uniform_dark_albedo_relative_to_cast_shadow() {
        // 4 identical-pose views observing a 32x32 image partitioned into three bands:
        // - x in [0, 10): bright lit surface [210, 195, 175] (sets global y_ref)
        // - x in [10, 21): uniformly dark-albedo material [42, 34, 24] across all 4 views (spread = 0)
        // - x in [21, 32): cast-shadowed surface varying across views around the SAME mean [42, 34, 24]
        //   with multi-view spread > 0.45 (all within dark_tol/bright_tol so blended RGB matches!)
        let cam = Pinhole::try_new(100.0, 100.0, 16.0, 16.0).expect("valid test pinhole");
        let pose = CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 40.0));
        let cast_colors: [[u8; 3]; 4] = [[28, 23, 16], [36, 29, 21], [48, 39, 27], [56, 45, 32]];
        let imgs: Vec<RgbImage> = cast_colors
            .iter()
            .map(|&cast_c| {
                let mut raw = vec![0u8; 32 * 32 * 3];
                for y in 0..32 {
                    for x in 0..32 {
                        let off = (y * 32 + x) * 3;
                        let c = if x < 10 {
                            [210, 195, 175]
                        } else if x < 21 {
                            [42, 34, 24]
                        } else {
                            cast_c
                        };
                        raw[off..off + 3].copy_from_slice(&c);
                    }
                }
                RgbImage::from_raw(32, 32, raw).expect("valid test rgb image")
            })
            .collect();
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

        // 6 bright vertices (establish y_ref), 2 uniform dark-albedo vertices, 2 cast-shadow vertices.
        let mut verts = Vec::new();
        for i in 0..6 {
            verts.push([-5.0 + f64::from(i) * 0.2, 0.0, 0.0]);
        }
        verts.push([-0.4, 0.0, 0.0]); // x ≈ 15 -> uniform dark albedo
        verts.push([0.4, 0.0, 0.0]); // x ≈ 17 -> uniform dark albedo
        verts.push([4.0, 0.0, 0.0]); // x ≈ 26 -> cast shadow (multi-view spread)
        verts.push([4.4, 0.0, 0.0]); // x ≈ 27 -> cast shadow (multi-view spread)
        let norms = vec![[0.0, 0.0, -1.0]; verts.len()];

        let cfg = VertexColorConfig::shadow_aware(0.1, 4.0);
        let lifted = color_mesh_vertices_with_config(&verts, &norms, &views, cfg);

        let lum = |c: [u8; 3]| -> f64 {
            0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
        };
        let dark_albedo = lifted[6];
        let cast_shadow = lifted[8];

        // Lit vertices remain unchanged at y_ref.
        assert_eq!(lifted[0], [210, 195, 175]);
        // Cast-shadowed vertex receives significantly stronger lift than uniform dark albedo.
        assert!(
            lum(cast_shadow) > lum(dark_albedo) + 15.0,
            "cast shadow ({cast_shadow:?}, Y={:.1}) should recover strongly relative to uniform dark albedo ({dark_albedo:?}, Y={:.1})",
            lum(cast_shadow),
            lum(dark_albedo)
        );
        // Chromaticity ordering (warm R > G > B) is preserved on both dark albedo and cast shadow.
        assert!(dark_albedo[0] > dark_albedo[1] && dark_albedo[1] > dark_albedo[2]);
        assert!(cast_shadow[0] > cast_shadow[1] && cast_shadow[1] > cast_shadow[2]);

        // Monotonicity check across the uniform dark-to-midtone transition (u in (0.01..1.0]).
        let ramp_levels: [u8; 8] = [20, 32, 46, 62, 82, 108, 145, 190];
        for view_count in [1u16, 2, 4] {
            let mut ramp_verts: Vec<([u8; 3], VertexShadowMeta)> = vec![
                (
                    [220, 210, 200],
                    VertexShadowMeta {
                        view_count,
                        lum_spread: 0.0,
                    },
                );
                4
            ];
            for &v in &ramp_levels {
                ramp_verts.push((
                    [
                        v,
                        (u16::from(v) * 4 / 5) as u8,
                        (u16::from(v) * 3 / 5) as u8,
                    ],
                    VertexShadowMeta {
                        view_count,
                        lum_spread: 0.0,
                    },
                ));
            }
            apply_mesh_shadow_lift(&mut ramp_verts, 0.72);
            let ramp_lums: Vec<f64> = ramp_verts[4..].iter().map(|&(c, _)| lum(c)).collect();
            for w in ramp_lums.windows(2) {
                assert!(
                    w[1] >= w[0],
                    "shadow lift violated luminance monotonicity (view_count={view_count}): {ramp_lums:?}"
                );
            }
        }
    }

    #[test]
    fn shadow_lift_view_count_progression_and_nan_safety() {
        let lum = |c: [u8; 3]| -> f64 {
            0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
        };
        // Smooth view-count progression on uniform dark albedo (1 -> 2 -> 3 views) avoids hard 2->3 cliff,
        // and non-finite strength is a safe no-op.
        let mut vc_verts: Vec<([u8; 3], VertexShadowMeta)> = vec![
            (
                [210, 200, 190],
                VertexShadowMeta {
                    view_count: 4,
                    lum_spread: 0.0,
                },
            );
            6
        ];
        for vc in [1u16, 2, 3, 4] {
            vc_verts.push((
                [36, 30, 24],
                VertexShadowMeta {
                    view_count: vc,
                    lum_spread: 0.0,
                },
            ));
        }
        let before_nan: Vec<[u8; 3]> = vc_verts.iter().map(|(c, _)| *c).collect();
        apply_mesh_shadow_lift(&mut vc_verts, f64::NAN);
        assert_eq!(
            vc_verts.iter().map(|(c, _)| *c).collect::<Vec<_>>(),
            before_nan
        );
        apply_mesh_shadow_lift(&mut vc_verts, 0.72);
        let l1 = lum(vc_verts[6].0);
        let l2 = lum(vc_verts[7].0);
        let l3 = lum(vc_verts[8].0);
        let l4 = lum(vc_verts[9].0);
        assert!(
            l1 > l2 && l2 > l3 && (l3 - l4).abs() < 1e-6,
            "expected smooth view_count progression l1 > l2 > l3 == l4, got ({l1:.1}, {l2:.1}, {l3:.1}, {l4:.1})"
        );
    }

    #[test]
    fn shadow_lift_dark_albedo_noise_immunity_and_occluded_matte() {
        let cam = Pinhole::try_new(100.0, 100.0, 16.0, 16.0).expect("valid test pinhole");
        let pose = CameraPose::new(CameraPose::identity().r, Vector3::new(0.0, 0.0, 40.0));
        let cfg = VertexColorConfig::shadow_aware(0.1, 4.0);
        let lum = |c: [u8; 3]| -> f64 {
            0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
        };

        let run_case = |base: i16, noise: i16| -> [u8; 3] {
            let offsets: [i16; 4] = [-noise, -noise / 2, noise / 2, noise];
            let imgs: Vec<RgbImage> = offsets
                .iter()
                .map(|&d| {
                    let mut raw = vec![0u8; 32 * 32 * 3];
                    for y in 0..32 {
                        for x in 0..32 {
                            let off = (y * 32 + x) * 3;
                            let c = if x < 16 {
                                [210, 200, 190]
                            } else {
                                let v = (base + d).clamp(0, 255) as u8;
                                [v, v, v]
                            };
                            raw[off..off + 3].copy_from_slice(&c);
                        }
                    }
                    RgbImage::from_raw(32, 32, raw).expect("valid test rgb")
                })
                .collect();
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
            for i in 0..10 {
                verts.push([-4.0 + f64::from(i) * 0.2, 0.0, 0.0]);
            }
            verts.push([3.0, 0.0, 0.0]);
            let norms = vec![[0.0, 0.0, -1.0]; verts.len()];
            color_mesh_vertices_with_config(&verts, &norms, &views, cfg)[10]
        };

        // ±1..2 DN 8-bit sensor noise on very dark albedo (lum=6, 10) must match clean protection.
        let clean6 = run_case(6, 0);
        let noisy6_1 = run_case(6, 1);
        let noisy6_2 = run_case(6, 2);
        assert_eq!(noisy6_1, clean6, "±1 DN noise broke lum=6 protection");
        assert_eq!(noisy6_2, clean6, "±2 DN noise broke lum=6 protection");
        assert!(
            lum(noisy6_2) <= 12.0,
            "lum=6 ±2 DN over-lifted to {:.1}",
            lum(noisy6_2)
        );

        let clean10 = run_case(10, 0);
        let noisy10_2 = run_case(10, 2);
        assert_eq!(noisy10_2, clean10, "±2 DN noise broke lum=10 protection");

        // At lum=20, ±3 DN stays exactly at clean protection, ±4 DN high-ISO read noise stays
        // strongly damped, and a genuine ±12 DN cast shadow still receives substantial lift.
        let clean20 = run_case(20, 0);
        let noisy20_3 = run_case(20, 3);
        let noisy20_4 = run_case(20, 4);
        let cast20_12 = run_case(20, 12);
        assert_eq!(noisy20_3, clean20, "±3 DN noise broke lum=20 protection");
        assert!(
            lum(noisy20_4) < lum(clean20) + 3.0,
            "±4 DN high-ISO noise at lum=20 over-lifted: clean={:.2} noisy4={:.2}",
            lum(clean20),
            lum(noisy20_4)
        );
        assert!(
            lum(cast20_12) > lum(noisy20_4) + 10.0,
            "cast shadow at lum=20 ({:.2}) should lift strongly above ±4 DN noise ({:.2})",
            lum(cast20_12),
            lum(noisy20_4)
        );

        // Permanently occluded matte surface (spread=0, >=3 views) stays conservatively attenuated.
        let matte36 = run_case(36, 0);
        // Genuine cast shadow spanning ±12 DN around the same mean still gets substantially higher lift.
        let cast36 = run_case(36, 12);
        assert!(
            lum(cast36) > lum(matte36) + 12.0,
            "cast shadow ({:.1}) should lift markedly above uniform dark/occluded matte ({:.1})",
            lum(cast36),
            lum(matte36)
        );
    }
}
