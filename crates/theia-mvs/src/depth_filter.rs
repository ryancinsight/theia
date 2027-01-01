//! Multi-view geometric depth consistency filtering (`DepthMapFilter`, `AliceVision` / COLMAP style)
//! parallelized with `moirai`.

use leto::{Point2, Vector3};
use theia_core::{CameraModel, CameraPose};

/// Configuration for multi-view geometric depth consistency filtering ([`filter_depth_maps`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthFilterConfig {
    /// Maximum relative depth discrepancy `|d_proj - d_j| / d_proj` across views.
    pub max_rel_depth_err: f64,
    /// Maximum backward pixel reprojection error (px) when projecting neighbor depth back to ref.
    pub max_reproj_px: f64,
    /// Minimum number of neighbor views that must agree geometrically with the reference pixel.
    pub min_consistent_views: usize,
    /// Minimum cosine similarity between world-frame surface normals (when normals are supplied).
    pub min_normal_cos: f64,
}

impl Default for DepthFilterConfig {
    fn default() -> Self {
        Self {
            max_rel_depth_err: 0.02,
            max_reproj_px: 1.5,
            min_consistent_views: 2,
            min_normal_cos: 0.5,
        }
    }
}

/// Calibrated depth (and optional camera-frame normal) map supplied to [`filter_depth_maps`].
#[derive(Clone, Copy, Debug)]
pub struct DepthView<'a, C> {
    /// Intrinsic camera model.
    pub cam: &'a C,
    /// World-to-camera pose.
    pub pose: CameraPose,
    /// Map width in pixels.
    pub width: u32,
    /// Map height in pixels.
    pub height: u32,
    /// Row-major camera Z-depth buffer (`f32::NAN` or `<= 0` for invalid pixels).
    pub depth: &'a [f32],
    /// Optional row-major unit camera-frame surface normals.
    pub normals: Option<&'a [[f32; 3]]>,
}

#[inline]
fn sample_depth_bilinear_or_nearest(
    depth: &[f32],
    w: usize,
    h: usize,
    x: f64,
    y: f64,
) -> Option<f64> {
    if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 || w == 0 || h == 0 {
        return None;
    }
    let wf = (w - 1) as f64;
    let hf = (h - 1) as f64;
    if x > wf || y > hf {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let d00 = depth[y0 * w + x0];
    let d10 = depth[y0 * w + x1];
    let d01 = depth[y1 * w + x0];
    let d11 = depth[y1 * w + x1];
    if d00.is_finite()
        && d00 > 0.0
        && d10.is_finite()
        && d10 > 0.0
        && d01.is_finite()
        && d01 > 0.0
        && d11.is_finite()
        && d11 > 0.0
    {
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;
        let top = f64::from(d00) * (1.0 - fx) + f64::from(d10) * fx;
        let bot = f64::from(d01) * (1.0 - fx) + f64::from(d11) * fx;
        return Some(top * (1.0 - fy) + bot * fy);
    }
    let nx = x.round().clamp(0.0, wf) as usize;
    let ny = y.round().clamp(0.0, hf) as usize;
    let dn = depth[ny * w + nx];
    (dn.is_finite() && dn > 0.0).then_some(f64::from(dn))
}

#[inline]
fn sample_normal_world(
    normals: Option<&[[f32; 3]]>,
    pose: &CameraPose,
    w: usize,
    x: usize,
    y: usize,
) -> Option<Vector3<f64>> {
    let n_cam = normals?.get(y * w + x)?;
    if !n_cam.iter().all(|v| v.is_finite()) {
        return None;
    }
    let nc = Vector3::new(
        f64::from(n_cam[0]),
        f64::from(n_cam[1]),
        f64::from(n_cam[2]),
    );
    let len = nc.norm();
    if len <= 1e-6 {
        return None;
    }
    Some(pose.r.transpose() * (nc * (1.0 / len)))
}

/// Filter depth maps by multi-view geometric reprojection, relative depth, and optional normal
/// consistency. Returns one filtered Z-depth buffer per view (`f32::NAN` where rejected), replacing
/// surviving depths with the median of consistent reprojected estimates.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn filter_depth_maps<C: CameraModel<f64> + Sync>(
    views: &[DepthView<'_, C>],
    cfg: DepthFilterConfig,
) -> Vec<Vec<f32>> {
    if views.is_empty() {
        return Vec::new();
    }
    let max_rel = cfg.max_rel_depth_err.max(1e-6);
    let max_reproj_sq = cfg.max_reproj_px.max(0.0).powi(2);

    moirai::map_collect_index_with::<moirai::Parallel, _, _>(views.len(), |vi| {
        let rv = &views[vi];
        let rw = rv.width as usize;
        let rh = rv.height as usize;
        let n_pix = rw.saturating_mul(rh);
        let mut out = vec![f32::NAN; n_pix];
        if rw == 0 || rh == 0 || rv.depth.len() < n_pix {
            return out;
        }
        let inv_r_ref = rv.pose.r.transpose();
        let mut samples = Vec::<f64>::with_capacity(views.len());

        for y in 0..rh {
            let yf = y as f64;
            let row_off = y * rw;
            for x in 0..rw {
                let d_ref = rv.depth[row_off + x];
                if !d_ref.is_finite() || d_ref <= 0.0 {
                    continue;
                }
                let xf = x as f64;
                let Some(ray_ref) = rv.cam.unproject(Point2::new(xf, yf)) else {
                    continue;
                };
                if !ray_ref.z.is_finite() || ray_ref.z <= 1e-6 {
                    continue;
                }
                let d_ref_f64 = f64::from(d_ref);
                let p_ref = ray_ref * (d_ref_f64 / ray_ref.z);
                let p_world = inv_r_ref * (p_ref - rv.pose.t);
                let n_ref_w = sample_normal_world(rv.normals, &rv.pose, rw, x, y);

                samples.clear();
                samples.push(d_ref_f64);
                let mut consistent = 0usize;

                for (vj, sv) in views.iter().enumerate() {
                    if vj == vi {
                        continue;
                    }
                    let sw = sv.width as usize;
                    let sh = sv.height as usize;
                    if sw == 0 || sh == 0 || sv.depth.len() < sw.saturating_mul(sh) {
                        continue;
                    }
                    let p_src = sv.pose.transform_point(p_world);
                    if !p_src.z.is_finite() || p_src.z <= 1e-6 {
                        continue;
                    }
                    let Some(uv_s) = sv.cam.project(p_src) else {
                        continue;
                    };
                    let Some(d_src) =
                        sample_depth_bilinear_or_nearest(sv.depth, sw, sh, uv_s.x, uv_s.y)
                    else {
                        continue;
                    };
                    let rel_err = (p_src.z - d_src).abs() / p_src.z;
                    if rel_err > max_rel {
                        continue;
                    }
                    // Back-project neighbor depth into reference view and verify reprojection error.
                    let Some(ray_src) = sv.cam.unproject(uv_s) else {
                        continue;
                    };
                    if !ray_src.z.is_finite() || ray_src.z <= 1e-6 {
                        continue;
                    }
                    let p_src_est = ray_src * (d_src / ray_src.z);
                    let pw_est = sv.pose.r.transpose() * (p_src_est - sv.pose.t);
                    let pr_est = rv.pose.transform_point(pw_est);
                    if !pr_est.z.is_finite() || pr_est.z <= 1e-6 {
                        continue;
                    }
                    let Some(uv_back) = rv.cam.project(pr_est) else {
                        continue;
                    };
                    let reproj_sq = (uv_back.x - xf).powi(2) + (uv_back.y - yf).powi(2);
                    if reproj_sq > max_reproj_sq {
                        continue;
                    }
                    if let Some(nr) = n_ref_w {
                        let nx = uv_s.x.round().clamp(0.0, (sw - 1) as f64) as usize;
                        let ny = uv_s.y.round().clamp(0.0, (sh - 1) as f64) as usize;
                        if let Some(ns) = sample_normal_world(sv.normals, &sv.pose, sw, nx, ny)
                            && nr.dot(ns) < cfg.min_normal_cos
                        {
                            continue;
                        }
                    }
                    consistent += 1;
                    samples.push(pr_est.z);
                }

                if consistent >= cfg.min_consistent_views {
                    samples.sort_by(f64::total_cmp);
                    let mid = samples.len() / 2;
                    let med = if samples.len().is_multiple_of(2) {
                        0.5 * (samples[mid - 1] + samples[mid])
                    } else {
                        samples[mid]
                    };
                    out[row_off + x] = med as f32;
                }
            }
        }
        out
    })
}

/// Remove isolated floating depth pixels in a single parallel pass by requiring at least
/// `min_neighbors` (in the 8-neighborhood) to be finite, positive, and within `max_rel_diff`
/// relative depth of the center pixel.
pub fn prune_isolated_depth_speckles(
    depth: &mut [f32],
    w: usize,
    h: usize,
    min_neighbors: usize,
    max_rel_diff: f32,
) {
    let n = w.saturating_mul(h);
    if min_neighbors == 0 || w == 0 || h == 0 || depth.len() < n {
        return;
    }
    let src = depth[..n].to_vec();
    let wi = w as isize;
    let hi = h as isize;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut depth[..n],
        w,
        |y, out_row| {
            let row = y * w;
            for (x, slot) in out_row.iter_mut().enumerate().take(w) {
                let d0 = src[row + x];
                if !d0.is_finite() || d0 <= 0.0 {
                    continue;
                }
                let tol = d0 * max_rel_diff;
                let mut agreed = 0usize;
                for dy in -1_isize..=1 {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= hi {
                        continue;
                    }
                    let nr = ny as usize * w;
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as isize + dx;
                        if nx < 0 || nx >= wi {
                            continue;
                        }
                        let dn = src[nr + nx as usize];
                        if dn.is_finite() && dn > 0.0 && (dn - d0).abs() <= tol {
                            agreed += 1;
                        }
                    }
                }
                if agreed < min_neighbors {
                    *slot = f32::NAN;
                }
            }
        },
    );
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{DeterministicRng, Pinhole, so3_exp};

    #[test]
    fn depth_filter_eliminates_floaters_and_preserves_true_surface() {
        let cam = Pinhole::try_new(120.0, 120.0, 24.0, 24.0).unwrap();
        let (w, h) = (48u32, 48u32);
        let plane_z = 5.0_f64;
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.08, 0.0)),
                Vector3::new(0.4, 0.0, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.08, 0.0)),
                Vector3::new(-0.4, 0.0, 0.02),
            ),
        ];

        let mut rng = DeterministicRng::new(0xDE74_F117);
        let mut depths = Vec::new();
        let mut is_floater = vec![false; (w * h) as usize];
        for (vi, pose) in poses.iter().enumerate() {
            let mut d = vec![f32::NAN; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let ray = cam
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let r_w = pose.r.transpose() * ray;
                    if r_w.z.abs() > 1e-6 {
                        let c = pose.center();
                        let t = (plane_z - c.z) / r_w.z;
                        if t > 0.5 {
                            let pw = c + r_w * t;
                            let mut z = pose.transform_point(pw).z;
                            // Inject 15% gross floaters in view 0.
                            if vi == 0 && rng.next_f64() < 0.15 {
                                z *= 0.65;
                                is_floater[(y * w + x) as usize] = true;
                            }
                            d[(y * w + x) as usize] = z as f32;
                        }
                    }
                }
            }
            depths.push(d);
        }

        let views: Vec<DepthView<'_, Pinhole<f64>>> = poses
            .iter()
            .zip(&depths)
            .map(|(&pose, d)| DepthView {
                cam: &cam,
                pose,
                width: w,
                height: h,
                depth: d.as_slice(),
                normals: None,
            })
            .collect();

        let filtered = filter_depth_maps(&views, DepthFilterConfig::default());
        let (mut kept_true, mut total_true, mut kept_float, mut total_float) =
            (0usize, 0usize, 0usize, 0usize);
        for y in 6..(h - 6) {
            for x in 6..(w - 6) {
                let idx = (y * w + x) as usize;
                let ok = filtered[0][idx].is_finite();
                if is_floater[idx] {
                    total_float += 1;
                    if ok {
                        kept_float += 1;
                    }
                } else if depths[0][idx].is_finite() {
                    total_true += 1;
                    if ok {
                        kept_true += 1;
                    }
                }
            }
        }
        assert!(total_float > 50 && total_true > 500);
        assert!(
            kept_float == 0 || (kept_float as f64 / total_float as f64) < 0.05,
            "floaters kept={kept_float}/{total_float}"
        );
        assert!(
            (kept_true as f64 / total_true as f64) > 0.95,
            "true surface kept={kept_true}/{total_true}"
        );
    }
}
