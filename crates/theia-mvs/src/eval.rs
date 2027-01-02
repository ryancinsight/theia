//! Occlusion-aware Z-buffer ground-truth visibility filtering and MVS distance-metric
//! summarization (`Accuracy`, `Completeness`, `F1` across thresholds).

use leto::Vector3;
use theia_core::{CameraModel, CameraPose};

/// Configuration for occlusion-aware Z-buffer ground-truth visibility filtering
/// ([`filter_visible_gt_zbuffer`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZBufferVisibilityConfig {
    /// Half-width (in pixels) of the square depth-splat kernel written into each camera Z-buffer
    /// (`0` = single pixel, `1` = `3×3` footprint).
    pub splat_radius_px: usize,
    /// Absolute depth tolerance added to the frontmost Z-buffer depth when deciding whether a point
    /// is visible (`p_cam.z <= z_front + occlusion_margin`).
    pub occlusion_margin: f64,
    /// Minimum number of cameras in which a ground-truth point must be unoccluded to be retained.
    pub min_visible_views: usize,
    /// Minimum camera-space Z depth considered visible (rejects behind-camera and near-plane hits).
    pub min_depth: f64,
    /// Maximum camera-space Z depth considered visible.
    pub max_depth: f64,
}

impl Default for ZBufferVisibilityConfig {
    fn default() -> Self {
        Self {
            splat_radius_px: 1,
            occlusion_margin: 0.02,
            min_visible_views: 2,
            min_depth: 1e-3,
            max_depth: f64::INFINITY,
        }
    }
}

/// Accuracy, completeness, and F1 percentages at a single distance threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThresholdScore {
    /// Distance threshold evaluated (same spatial units as input distances).
    pub threshold: f64,
    /// Percentage of reconstructed-to-GT distances `<= threshold` (`0.0..=100.0`).
    pub accuracy_pct: f64,
    /// Percentage of GT-to-reconstructed distances `<= threshold` (`0.0..=100.0`).
    pub completeness_pct: f64,
    /// Harmonic mean of `accuracy_pct` and `completeness_pct` (`0.0..=100.0`).
    pub f1_pct: f64,
}

/// Summary statistics for MVS point-cloud / mesh evaluation distances.
#[derive(Clone, Debug, PartialEq)]
pub struct MvsEvalReport {
    /// Median (50th percentile) accuracy distance (reconstruction -> GT).
    pub acc_p50: f64,
    /// 90th percentile accuracy distance (reconstruction -> GT).
    pub acc_p90: f64,
    /// Median (50th percentile) completeness distance (GT -> reconstruction).
    pub comp_p50: f64,
    /// 90th percentile completeness distance (GT -> reconstruction).
    pub comp_p90: f64,
    /// Thresholded accuracy, completeness, and F1 scores.
    pub scores: Vec<ThresholdScore>,
}

/// Filter ground-truth 3-D points to those visible (unoccluded) in at least
/// `cfg.min_visible_views` calibrated cameras via per-view Z-buffer splatting.
///
/// Parallelized across cameras (Z-buffer construction) and points (visibility query) via `moirai`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn filter_visible_gt_zbuffer<C: CameraModel<f64> + Sync>(
    gt_points: &[[f64; 3]],
    cams: &[(&C, CameraPose, u32, u32)],
    cfg: ZBufferVisibilityConfig,
) -> Vec<[f64; 3]> {
    if gt_points.is_empty() || cams.is_empty() {
        return Vec::new();
    }
    let min_z = cfg.min_depth.max(1e-6);
    let max_z = cfg.max_depth;
    let radius = cfg.splat_radius_px as isize;
    let margin = cfg.occlusion_margin.max(0.0);

    // Stage 1: build one frontmost-depth Z-buffer per camera in parallel.
    let zbufs: Vec<Vec<f32>> =
        moirai::map_collect_index_with::<moirai::Parallel, _, _>(cams.len(), |ci| {
            let &(cam, pose, width, height) = &cams[ci];
            let w = width as usize;
            let h = height as usize;
            let n_pix = w.saturating_mul(h);
            let mut zbuf = vec![f32::INFINITY; n_pix];
            if w == 0 || h == 0 {
                return zbuf;
            }
            let w_f = w as f64;
            let h_f = h as f64;
            let wi = w as isize;
            let hi = h as isize;

            for p in gt_points {
                if !p.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let p_cam = pose.transform_point(Vector3::new(p[0], p[1], p[2]));
                if !p_cam.z.is_finite() || p_cam.z < min_z || p_cam.z > max_z {
                    continue;
                }
                let Some(uv) = cam.project(p_cam) else {
                    continue;
                };
                if !uv.x.is_finite()
                    || !uv.y.is_finite()
                    || uv.x < 0.0
                    || uv.y < 0.0
                    || uv.x >= w_f
                    || uv.y >= h_f
                {
                    continue;
                }
                let cx = (uv.x.round() as isize).clamp(0, wi - 1);
                let cy = (uv.y.round() as isize).clamp(0, hi - 1);
                let z = p_cam.z as f32;
                let y0 = (cy - radius).max(0);
                let y1 = (cy + radius).min(hi - 1);
                let x0 = (cx - radius).max(0);
                let x1 = (cx + radius).min(wi - 1);
                for py in y0..=y1 {
                    let row = py as usize * w;
                    for px in x0..=x1 {
                        let slot = &mut zbuf[row + px as usize];
                        if z < *slot {
                            *slot = z;
                        }
                    }
                }
            }
            zbuf
        });

    // Stage 2: retain points unoccluded in at least `min_visible_views` cameras.
    let keep: Vec<bool> =
        moirai::map_collect_index_with::<moirai::Parallel, _, _>(gt_points.len(), |pi| {
            let p = gt_points[pi];
            if !p.iter().all(|v| v.is_finite()) {
                return false;
            }
            let pw = Vector3::new(p[0], p[1], p[2]);
            let mut visible = 0usize;
            for (&(cam, pose, width, height), zbuf) in cams.iter().zip(&zbufs) {
                let w = width as usize;
                let h = height as usize;
                if w == 0 || h == 0 || zbuf.len() < w.saturating_mul(h) {
                    continue;
                }
                let p_cam = pose.transform_point(pw);
                if !p_cam.z.is_finite() || p_cam.z < min_z || p_cam.z > max_z {
                    continue;
                }
                let Some(uv) = cam.project(p_cam) else {
                    continue;
                };
                let w_f = w as f64;
                let h_f = h as f64;
                if !uv.x.is_finite()
                    || !uv.y.is_finite()
                    || uv.x < 0.0
                    || uv.y < 0.0
                    || uv.x >= w_f
                    || uv.y >= h_f
                {
                    continue;
                }
                let px = (uv.x.round() as usize).min(w - 1);
                let py = (uv.y.round() as usize).min(h - 1);
                let z_front = f64::from(zbuf[py * w + px]);
                if z_front.is_finite() && p_cam.z <= z_front + margin {
                    visible += 1;
                    if visible >= cfg.min_visible_views {
                        return true;
                    }
                }
            }
            cfg.min_visible_views == 0
        });

    gt_points
        .iter()
        .zip(keep)
        .filter_map(|(&p, ok)| ok.then_some(p))
        .collect()
}

fn sorted_finite_nonneg(dists: &[f64]) -> Vec<f64> {
    let mut v: Vec<f64> = dists
        .iter()
        .copied()
        .filter(|d| d.is_finite() && *d >= 0.0)
        .collect();
    v.sort_by(f64::total_cmp);
    v
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let t = idx - lo as f64;
    sorted[lo] * (1.0 - t) + sorted[hi] * t
}

fn pct_within(sorted: &[f64], threshold: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let count = sorted.partition_point(|&d| d <= threshold);
    100.0 * count as f64 / sorted.len() as f64
}

/// Summarize sorted/unsorted MVS accuracy and completeness distance arrays into percentiles and
/// thresholded accuracy/completeness/F1 percentages.
#[must_use]
pub fn summarize_distances(
    acc_dists: &[f64],
    comp_dists: &[f64],
    thresholds: &[f64],
) -> MvsEvalReport {
    let acc = sorted_finite_nonneg(acc_dists);
    let comp = sorted_finite_nonneg(comp_dists);
    let scores = thresholds
        .iter()
        .map(|&threshold| {
            let accuracy_pct = pct_within(&acc, threshold);
            let completeness_pct = pct_within(&comp, threshold);
            let denom = accuracy_pct + completeness_pct;
            let f1_pct = if denom > 0.0 {
                2.0 * accuracy_pct * completeness_pct / denom
            } else {
                0.0
            };
            ThresholdScore {
                threshold,
                accuracy_pct,
                completeness_pct,
                f1_pct,
            }
        })
        .collect();
    MvsEvalReport {
        acc_p50: percentile_sorted(&acc, 0.5),
        acc_p90: percentile_sorted(&acc, 0.9),
        comp_p50: percentile_sorted(&comp, 0.5),
        comp_p90: percentile_sorted(&comp, 0.9),
        scores,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{Pinhole, so3_exp};

    #[test]
    fn zbuffer_retains_front_wall_and_rejects_occluded_back_wall() {
        let cam = Pinhole::try_new(120.0, 120.0, 32.0, 32.0).unwrap();
        let (w, h) = (64u32, 64u32);
        let pose0 = CameraPose::new(
            so3_exp(Vector3::new(0.0, 0.03, 0.0)),
            Vector3::new(0.12, 0.0, 0.0),
        );
        let pose1 = CameraPose::new(
            so3_exp(Vector3::new(0.0, -0.03, 0.0)),
            Vector3::new(-0.12, 0.0, 0.0),
        );
        let cams = [(&cam, pose0, w, h), (&cam, pose1, w, h)];

        // Dense front wall at z = 2.0 (fully inside both cameras' frustums) and occluded back
        // wall directly behind it at z = 4.0.
        let mut gt = Vec::new();
        let n_front_rows = 31;
        for iy in 0..n_front_rows {
            let y = -0.3 + 0.02 * f64::from(iy);
            for ix in 0..n_front_rows {
                let x = -0.3 + 0.02 * f64::from(ix);
                gt.push([x, y, 2.0]);
            }
        }
        let n_front = gt.len();
        for iy in 0..9 {
            let y = -0.16 + 0.04 * f64::from(iy);
            for ix in 0..9 {
                let x = -0.16 + 0.04 * f64::from(ix);
                gt.push([x, y, 4.0]);
            }
        }

        let vis = filter_visible_gt_zbuffer(
            &gt,
            &cams,
            ZBufferVisibilityConfig {
                splat_radius_px: 1,
                occlusion_margin: 0.05,
                min_visible_views: 2,
                min_depth: 0.1,
                max_depth: 10.0,
            },
        );
        let front_kept = vis.iter().filter(|p| (p[2] - 2.0).abs() < 1e-9).count();
        let back_kept = vis.iter().filter(|p| (p[2] - 4.0).abs() < 1e-9).count();

        assert!(
            front_kept as f64 / n_front as f64 > 0.99,
            "expected nearly all front wall points kept: {front_kept}/{n_front}"
        );
        assert_eq!(
            back_kept, 0,
            "occluded back wall points should all be rejected, got {back_kept}"
        );
    }

    #[test]
    fn summarize_distances_computes_percentiles_and_f1() {
        let acc = [0.01, 0.02, 0.03, 0.04, 0.05, f64::NAN];
        let comp = [0.01, 0.02, 0.06, 0.08, 0.10];
        let report = summarize_distances(&acc, &comp, &[0.02, 0.05]);
        assert!((report.acc_p50 - 0.03).abs() < 1e-12);
        assert!((report.comp_p50 - 0.06).abs() < 1e-12);
        assert_eq!(report.scores.len(), 2);
        // At 0.02: acc = 2/5 = 40%, comp = 2/5 = 40%, f1 = 40%.
        assert!((report.scores[0].accuracy_pct - 40.0).abs() < 1e-12);
        assert!((report.scores[0].completeness_pct - 40.0).abs() < 1e-12);
        assert!((report.scores[0].f1_pct - 40.0).abs() < 1e-12);
        // At 0.05: acc = 100%, comp = 40%, f1 = 2*100*40/140.
        assert!((report.scores[1].accuracy_pct - 100.0).abs() < 1e-12);
        assert!((report.scores[1].completeness_pct - 40.0).abs() < 1e-12);
        assert!((report.scores[1].f1_pct - (8000.0 / 140.0)).abs() < 1e-12);
    }
}
