//! Camera visibility and nearest-pixel vertex coloring.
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
    let fallback = [169u8, 178, 190];
    if vertices.is_empty() || views.is_empty() {
        return vec![fallback; vertices.len()];
    }
    moirai::map_collect_index_with::<moirai::Parallel, _, _>(vertices.len(), |vi| {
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
        let mut samples = Vec::<([f64; 3], f64, f64)>::new();
        for view in views {
            let Some((uv, cosine)) = view.visible_projection(pw, nw, min_normal_cos, depth_tol)
            else {
                continue;
            };
            let cos_w = cosine.max(1e-3);
            let w = cos_w * cos_w;
            let (fw, fh) = view.rgb.dimensions();
            let (px, py) = (uv.x.round(), uv.y.round());
            // Validate the rounded coordinates before narrowing. Out-of-frame
            // values above u32::MAX must never alias a valid pixel.
            if px < 0. || py < 0. || px >= f64::from(fw) || py >= f64::from(fh) {
                continue;
            }
            if let Some(p) = view.rgb.pixel(px as u32, py as u32) {
                let rgb = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
                let lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
                samples.push((rgb, w, lum));
            }
        }
        if samples.is_empty() {
            return fallback;
        }
        let med_lum = if samples.len() >= 3 {
            let mut lums: Vec<f64> = samples.iter().map(|s| s.2).collect();
            lums.sort_by(f64::total_cmp);
            Some(lums[lums.len() / 2])
        } else {
            None
        };
        let (mut sr, mut sg, mut sb, mut wsum) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for &(rgb, w, lum) in &samples {
            if let Some(ml) = med_lum
                && (lum - ml).abs() > 35.0
            {
                continue;
            }
            sr += rgb[0] * w;
            sg += rgb[1] * w;
            sb += rgb[2] * w;
            wsum += w;
        }
        if wsum <= 0.0 {
            for &(rgb, w, _) in &samples {
                sr += rgb[0] * w;
                sg += rgb[1] * w;
                sb += rgb[2] * w;
                wsum += w;
            }
        }
        [
            (sr / wsum).round().clamp(0.0, 255.0) as u8,
            (sg / wsum).round().clamp(0.0, 255.0) as u8,
            (sb / wsum).round().clamp(0.0, 255.0) as u8,
        ]
    })
}
