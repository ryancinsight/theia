//! Fast Point Feature Histograms (`FPFH`, Rusu, Blodow & Beetz, ICRA 2009) and initial-guess-free
//! global 3-D point-cloud registration via FPFH-RANSAC + Generalized ICP (`GICP`).

use crate::icp::{GeneralizedIcp, icp_generalized};
use crate::surface::{KdTree, SpatialPoint, SurfacePoint};
use leto::Vector3;
use theia_calib::kabsch_rigid;
use theia_core::{CameraPose, HuberLoss, MinimalSolver, Msac, RansacConfig, run_ransac};

/// 33-dimensional `FPFH` local geometric surface descriptor (3 × 11-bin Darboux angular histograms:
/// `α ∈ [-1, 1]`, `φ ∈ [-1, 1]`, `θ ∈ [-π, π]`), L2-normalized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FpfhDescriptor {
    /// Concatenated 33-bin histogram (`[0..11] = α`, `[11..22] = φ`, `[22..33] = θ`).
    pub bins: [f64; 33],
}

impl FpfhDescriptor {
    /// Squared Euclidean (`L2²`) distance between two `FPFH` descriptors.
    #[must_use]
    pub fn dist_sq(&self, other: &Self) -> f64 {
        self.bins
            .iter()
            .zip(other.bins.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum()
    }
}

#[derive(Clone, Copy, Debug)]
struct IndexedPoint {
    idx: usize,
    xyz: [f64; 3],
}

impl SpatialPoint<f64, 3> for IndexedPoint {
    #[inline]
    fn coords(&self) -> [f64; 3] {
        self.xyz
    }
}

#[inline]
fn bin_index(val: f64, lo: f64, hi: f64) -> usize {
    let t = ((val - lo) / (hi - lo)).clamp(0.0, 1.0);
    ((t * 11.0).floor() as usize).min(10)
}

/// Compute Darboux pair features `(α, φ, θ)` between oriented source `(p_s, n_s)` and target `(p_t, n_t)`.
#[inline]
fn darboux_pair_features(
    p_s: Vector3<f64>,
    n_s: Vector3<f64>,
    p_t: Vector3<f64>,
    n_t: Vector3<f64>,
) -> Option<(f64, f64, f64)> {
    let diff = p_t - p_s;
    let dist = diff.norm();
    if !dist.is_finite() || dist < 1e-12 {
        return None;
    }
    let d_unit = diff * (1.0 / dist);
    // Symmetric Darboux convention: choose source point with smaller angle between normal and diff
    // (larger cosine dot product).
    let (u, n2, dir) = if n_s.dot(d_unit) >= n_t.dot(-d_unit) {
        (n_s, n_t, d_unit)
    } else {
        (n_t, n_s, -d_unit)
    };
    let v_raw = dir.cross(u);
    let v_len = v_raw.norm();
    if !v_len.is_finite() || v_len < 1e-12 {
        return None;
    }
    let v = v_raw * (1.0 / v_len);
    let w = u.cross(v);
    let alpha = v.dot(n2).clamp(-1.0, 1.0);
    let phi = u.dot(dir).clamp(-1.0, 1.0);
    let theta = w.dot(n2).atan2(u.dot(n2));
    (alpha.is_finite() && phi.is_finite() && theta.is_finite()).then_some((alpha, phi, theta))
}

/// Compute `33`-D `FPFH` descriptors for an oriented 3-D point cloud using `KdTree` radius search
/// (`O(N log N)` for bounded neighborhood density).
///
/// Points with zero/non-finite normals or no neighbors within `radius` receive zero histograms.
#[must_use]
pub fn compute_fpfh(points: &[SurfacePoint], radius: f64) -> Vec<FpfhDescriptor> {
    let n = points.len();
    if n == 0 || !(radius > 0.0 && radius.is_finite()) {
        return Vec::new();
    }
    let mut indexed = Vec::with_capacity(n);
    let mut clean_pts = Vec::with_capacity(n);
    for (idx, &p) in points.iter().enumerate() {
        let nv = Vector3::from(p.normal);
        let nl = nv.norm();
        if p.xyz.iter().all(|v| v.is_finite()) && nl.is_finite() && nl > 1e-12 {
            indexed.push(IndexedPoint { idx, xyz: p.xyz });
            clean_pts.push(Some((Vector3::from(p.xyz), nv * (1.0 / nl))));
        } else {
            clean_pts.push(None);
        }
    }
    let Some(tree) = KdTree::new(&indexed) else {
        return vec![FpfhDescriptor { bins: [0.0; 33] }; n];
    };

    // Pass 1: Simplified Point Feature Histogram (SPFH) + cached neighbor lists.
    let min_dist_sq = (1e-9 * radius) * (1e-9 * radius);
    let mut spfh = vec![[0.0_f64; 33]; n];
    let mut nbrs: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        let Some((p_i, n_i)) = clean_pts[i] else {
            continue;
        };
        let found = tree.radius_search([p_i.x, p_i.y, p_i.z], radius);
        let mut count = 0_usize;
        for (hit, dist_sq) in found {
            if hit.idx == i || dist_sq <= min_dist_sq {
                continue;
            }
            let Some((p_j, n_j)) = clean_pts[hit.idx] else {
                continue;
            };
            let dist = dist_sq.sqrt();
            nbrs[i].push((hit.idx, dist));
            if let Some((alpha, phi, theta)) = darboux_pair_features(p_i, n_i, p_j, n_j) {
                spfh[i][bin_index(alpha, -1.0, 1.0)] += 1.0;
                spfh[i][11 + bin_index(phi, -1.0, 1.0)] += 1.0;
                spfh[i][22 + bin_index(theta, -core::f64::consts::PI, core::f64::consts::PI)] +=
                    1.0;
                count += 1;
            }
        }
        if count > 0 {
            let inv = 100.0 / count as f64;
            for v in &mut spfh[i] {
                *v *= inv;
            }
        }
    }

    // Pass 2: Scale-invariant inverse-distance-weighted neighbor SPFH aggregation -> FPFH, L2-normalized.
    let mut out = vec![FpfhDescriptor { bins: [0.0; 33] }; n];
    let inv_rad = 1.0 / radius;
    for i in 0..n {
        let mut hist = spfh[i];
        if !nbrs[i].is_empty() {
            let sum_w: f64 = nbrs[i]
                .iter()
                .map(|&(_, dist)| 1.0 / (dist * inv_rad).max(1e-6))
                .sum();
            if sum_w.is_finite() && sum_w > 0.0 {
                let inv_sum_w = 1.0 / sum_w;
                for &(j, dist) in &nbrs[i] {
                    let w = (1.0 / (dist * inv_rad).max(1e-6)) * inv_sum_w;
                    for b in 0..33 {
                        hist[b] += w * spfh[j][b];
                    }
                }
            }
        }
        let norm = hist.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm.is_finite() && norm > 1e-12 {
            let inv = 1.0 / norm;
            for v in &mut hist {
                *v *= inv;
            }
        } else {
            hist.fill(0.0);
        }
        out[i] = FpfhDescriptor { bins: hist };
    }
    out
}

/// Match `FPFH` descriptors from `src` to `dst` using nearest-neighbor L2 distance and Lowe's
/// ratio test (`best_dist <= ratio_threshold * second_best_dist`).
///
/// Returns `(src_idx, dst_idx, l2_distance)` tuples sorted by ascending distance.
#[must_use]
pub fn match_fpfh(
    src: &[FpfhDescriptor],
    dst: &[FpfhDescriptor],
    ratio_threshold: f64,
) -> Vec<(usize, usize, f64)> {
    if src.is_empty() || dst.len() < 2 || !(ratio_threshold > 0.0 && ratio_threshold.is_finite()) {
        return Vec::new();
    }
    let ratio_sq = ratio_threshold * ratio_threshold;
    let mut matches = Vec::new();
    for (i, s) in src.iter().enumerate() {
        let s_norm_sq: f64 = s.bins.iter().map(|v| v * v).sum();
        if s_norm_sq < 1e-12 {
            continue;
        }
        let mut best_j = 0usize;
        let mut best_d2 = f64::INFINITY;
        let mut second_d2 = f64::INFINITY;
        for (j, d) in dst.iter().enumerate() {
            let d_norm_sq: f64 = d.bins.iter().map(|v| v * v).sum();
            if d_norm_sq < 1e-12 {
                continue;
            }
            let d2 = s.dist_sq(d);
            if d2 < best_d2 {
                second_d2 = best_d2;
                best_d2 = d2;
                best_j = j;
            } else if d2 < second_d2 {
                second_d2 = d2;
            }
        }
        if best_d2.is_finite() && second_d2.is_finite() && best_d2 <= ratio_sq * second_d2 {
            matches.push((i, best_j, best_d2.sqrt()));
        }
    }
    matches.sort_by(|a, b| a.2.total_cmp(&b.2));
    matches
}

/// Match `FPFH` descriptors using bidirectional mutual nearest-neighbor cross-checking combined
/// with Lowe's ratio test (`best_dist <= ratio_threshold * second_best_dist` in the forward
/// direction and `dst -> src` nearest neighbor agreeing on `src_idx`).
///
/// Substantially reduces outlier correspondences under partial overlap or repetitive geometry.
/// Returns `(src_idx, dst_idx, l2_distance)` sorted by ascending distance.
#[must_use]
pub fn match_fpfh_mutual(
    src: &[FpfhDescriptor],
    dst: &[FpfhDescriptor],
    ratio_threshold: f64,
) -> Vec<(usize, usize, f64)> {
    if src.len() < 2 || dst.len() < 2 || !(ratio_threshold > 0.0 && ratio_threshold.is_finite()) {
        return Vec::new();
    }
    let ratio_sq = ratio_threshold * ratio_threshold;
    let src_valid: Vec<bool> = src
        .iter()
        .map(|s| s.bins.iter().map(|v| v * v).sum::<f64>() >= 1e-12)
        .collect();
    let dst_valid: Vec<bool> = dst
        .iter()
        .map(|d| d.bins.iter().map(|v| v * v).sum::<f64>() >= 1e-12)
        .collect();

    // Reverse nearest neighbor (`dst_j -> (best_src_i, best_d2)`) computed in a single pass.
    let mut rev_best_i = vec![usize::MAX; dst.len()];
    let mut rev_best_d2 = vec![f64::INFINITY; dst.len()];
    let mut fwd_cands: Vec<(usize, usize, f64)> = Vec::new();

    for (i, s) in src.iter().enumerate() {
        if !src_valid[i] {
            continue;
        }
        let mut best_j = usize::MAX;
        let mut best_d2 = f64::INFINITY;
        let mut second_d2 = f64::INFINITY;
        for (j, d) in dst.iter().enumerate() {
            if !dst_valid[j] {
                continue;
            }
            let d2 = s.dist_sq(d);
            if d2 < rev_best_d2[j] {
                rev_best_d2[j] = d2;
                rev_best_i[j] = i;
            }
            if d2 < best_d2 {
                second_d2 = best_d2;
                best_d2 = d2;
                best_j = j;
            } else if d2 < second_d2 {
                second_d2 = d2;
            }
        }
        if best_j != usize::MAX
            && best_d2.is_finite()
            && second_d2.is_finite()
            && best_d2 <= ratio_sq * second_d2
        {
            fwd_cands.push((i, best_j, best_d2.sqrt()));
        }
    }

    fwd_cands.retain(|&(i, j, _)| rev_best_i[j] == i);
    fwd_cands.sort_by(|a, b| a.2.total_cmp(&b.2));
    fwd_cands
}

struct FpfhRansacSolver<'a> {
    src_pts: &'a [Vector3<f64>],
    dst_pts: &'a [Vector3<f64>],
    src_normals: &'a [Vector3<f64>],
    dst_normals: &'a [Vector3<f64>],
    edge_tol: f64,
    min_normal_cos: f64,
}

impl MinimalSolver for FpfhRansacSolver<'_> {
    type Model = CameraPose;
    const MIN_SAMPLES: usize = 3;

    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model> {
        let (i, j, k) = (sample[0], sample[1], sample[2]);
        let s = [self.src_pts[i], self.src_pts[j], self.src_pts[k]];
        let d = [self.dst_pts[i], self.dst_pts[j], self.dst_pts[k]];
        // Fast pairwise rigid edge-length pre-check rejects inconsistent triples before SVD.
        for &(a, b) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let ls = (s[a] - s[b]).norm();
            let ld = (d[a] - d[b]).norm();
            if ls < 1e-6 || (ls - ld).abs() > self.edge_tol {
                return Vec::new();
            }
        }
        let Some(pose) = kabsch_rigid(&s, &d) else {
            return Vec::new();
        };
        // Reject hypotheses whose rotated source normals disagree with target normals
        // (or where either normal is zero/non-finite).
        for &idx in &[i, j, k] {
            let ns = self.src_normals[idx];
            let nd = self.dst_normals[idx];
            let dot = (pose.r * ns).dot(nd);
            if !dot.is_finite() || dot < self.min_normal_cos {
                return Vec::new();
            }
        }
        vec![pose]
    }

    fn error(&self, model: &Self::Model, idx: usize) -> f64 {
        let dot = (model.r * self.src_normals[idx]).dot(self.dst_normals[idx]);
        if !dot.is_finite() || dot < self.min_normal_cos {
            return f64::INFINITY;
        }
        (model.transform_point(self.src_pts[idx]) - self.dst_pts[idx]).norm()
    }

    fn len(&self) -> usize {
        self.src_pts.len().min(self.dst_pts.len())
    }
}

/// Initial-guess-free global 3-D registration via mutual-NN `FPFH` feature matching,
/// normal-consistent deterministic MSAC rigid RANSAC, and `GeneralizedIcp` refinement.
///
/// Recovers arbitrary large 6-DOF poses (including `> 90°` rotations and large translations)
/// without an initial guess. Returns `Some((pose, ransac_inliers))`.
#[must_use]
pub fn global_register_fpfh_ransac(
    source: &[SurfacePoint],
    target: &[SurfacePoint],
    feature_radius: f64,
    inlier_dist: f64,
    seed: u64,
) -> Option<(CameraPose, usize)> {
    if source.len() < 6
        || target.len() < 6
        || !(feature_radius > 0.0 && feature_radius.is_finite())
        || !(inlier_dist > 0.0 && inlier_dist.is_finite())
    {
        return None;
    }
    let f_src = compute_fpfh(source, feature_radius);
    let f_dst = compute_fpfh(target, feature_radius);
    // Prefer mutual nearest-neighbor matches (dramatically fewer false positives under partial
    // overlap), relaxing ratio or falling back to one-way matching only if too few pairs survive.
    let mut matches = match_fpfh_mutual(&f_src, &f_dst, 0.92);
    if matches.len() < 6 {
        matches = match_fpfh_mutual(&f_src, &f_dst, 0.99);
    }
    if matches.len() < 6 {
        matches = match_fpfh(&f_src, &f_dst, 0.95);
    }
    if matches.len() < 3 {
        return None;
    }
    let src_m: Vec<Vector3<f64>> = matches
        .iter()
        .map(|&(i, _, _)| Vector3::from(source[i].xyz))
        .collect();
    let dst_m: Vec<Vector3<f64>> = matches
        .iter()
        .map(|&(_, j, _)| Vector3::from(target[j].xyz))
        .collect();
    let safe_unit = |n: [f64; 3]| {
        let v = Vector3::from(n);
        let len = v.norm();
        if len.is_finite() && len > 1e-12 {
            v * (1.0 / len)
        } else {
            Vector3::zeros()
        }
    };
    let src_n: Vec<Vector3<f64>> = matches
        .iter()
        .map(|&(i, _, _)| safe_unit(source[i].normal))
        .collect();
    let dst_n: Vec<Vector3<f64>> = matches
        .iter()
        .map(|&(_, j, _)| safe_unit(target[j].normal))
        .collect();
    let solver = FpfhRansacSolver {
        src_pts: &src_m,
        dst_pts: &dst_m,
        src_normals: &src_n,
        dst_normals: &dst_n,
        edge_tol: inlier_dist * 2.0,
        min_normal_cos: 0.5, // <= 60° normal agreement
    };
    let res = run_ransac::<_, Msac>(
        &solver,
        RansacConfig {
            threshold: inlier_dist,
            min_iterations: 64,
            max_iterations: 2048,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok()?;
    if res.inliers.len() < 3 {
        return None;
    }
    let in_s: Vec<Vector3<f64>> = res.inliers.iter().map(|&idx| src_m[idx]).collect();
    let in_d: Vec<Vector3<f64>> = res.inliers.iter().map(|&idx| dst_m[idx]).collect();
    let coarse = kabsch_rigid(&in_s, &in_d).unwrap_or(res.model);
    let refined = icp_generalized(
        &GeneralizedIcp::new(HuberLoss { delta: inlier_dist }, 1e-3),
        source,
        target,
        coarse,
        inlier_dist * 2.5,
        25,
    )
    .map_or(coarse, |(p, _, _)| p);
    Some((refined, res.inliers.len()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::so3_exp;

    fn make_asymmetric_sculpted_surface() -> Vec<SurfacePoint> {
        // Asymmetric smooth 3-D surface with distinct local curvatures so FPFH descriptors are unique.
        let mut pts = Vec::new();
        for ix in -4..=4 {
            for iy in -4..=4 {
                let x = f64::from(ix) * 1.2;
                let y = f64::from(iy) * 1.2;
                let z = 0.06 * x * x - 0.04 * y * y
                    + 0.012 * x * x * x
                    + 0.9 * (0.35 * x).sin() * (0.45 * y).cos();
                let dz_dx =
                    0.12 * x + 0.036 * x * x + 0.9 * 0.35 * (0.35 * x).cos() * (0.45 * y).cos();
                let dz_dy = -0.08 * y - 0.9 * 0.45 * (0.35 * x).sin() * (0.45 * y).sin();
                let n = Vector3::new(-dz_dx, -dz_dy, 1.0).normalize();
                pts.push(SurfacePoint {
                    xyz: [x, y, z],
                    normal: [n.x, n.y, n.z],
                });
            }
        }
        pts
    }

    #[test]
    fn fpfh_is_rigid_invariant_and_registers_large_120deg_pose_without_init() {
        let src = make_asymmetric_sculpted_surface();
        // Large 120° rotation + large translation (far outside local ICP basin!).
        let gt = CameraPose::new(
            so3_exp(Vector3::new(1.1, -1.35, 1.15)),
            Vector3::new(42.0, -31.0, 27.5),
        );
        let tgt: Vec<SurfacePoint> = src
            .iter()
            .map(|p| {
                let q = gt.transform_point(Vector3::from(p.xyz));
                let n = gt.r * Vector3::from(p.normal);
                SurfacePoint {
                    xyz: [q.x, q.y, q.z],
                    normal: [n.x, n.y, n.z],
                }
            })
            .collect();

        // Rigid invariance: FPFH descriptors of identical surface points must match to machine precision!
        let f_src = compute_fpfh(&src, 3.0);
        let f_tgt = compute_fpfh(&tgt, 3.0);
        assert_eq!(f_src.len(), src.len());
        let max_desc_diff = f_src
            .iter()
            .zip(f_tgt.iter())
            .map(|(a, b)| a.dist_sq(b).sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            max_desc_diff < 1e-10,
            "FPFH must be SE(3)-invariant: max_desc_diff={max_desc_diff}"
        );

        // Global initial-guess-free registration recovers exact 120° pose!
        let (est, inliers) = global_register_fpfh_ransac(&src, &tgt, 3.0, 0.25, 1234).unwrap();
        assert!(
            inliers >= 20,
            "expected strong FPFH consensus, got {inliers}"
        );
        assert!(
            est.rotation_angle_rad(&gt) < 1e-4,
            "global FPFH+GICP rot_err={}",
            est.rotation_angle_rad(&gt)
        );
        assert!(
            (est.t - gt.t).norm() < 1e-3,
            "global FPFH+GICP t_err={}",
            (est.t - gt.t).norm()
        );

        // Scale invariance: identical geometry in millimeters vs meters must match to machine precision.
        let src_m: Vec<SurfacePoint> = src
            .iter()
            .map(|p| SurfacePoint {
                xyz: [p.xyz[0] * 1e-3, p.xyz[1] * 1e-3, p.xyz[2] * 1e-3],
                normal: p.normal,
            })
            .collect();
        let f_m = compute_fpfh(&src_m, 3.0e-3);
        let max_scale_diff = f_src
            .iter()
            .zip(f_m.iter())
            .map(|(a, b)| a.dist_sq(b).sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            max_scale_diff < 1e-10,
            "FPFH must be length-unit scale-invariant: max_scale_diff={max_scale_diff}"
        );

        // Degenerate inputs return empty / None cleanly.
        assert!(compute_fpfh(&[], 3.0).is_empty());
        assert!(compute_fpfh(&src, 0.0).is_empty());
        assert!(global_register_fpfh_ransac(&src[..3], &tgt[..3], 3.0, 0.25, 1).is_none());
    }

    #[test]
    fn fpfh_mutual_nn_and_normal_consistency_reject_inverted_clutter() {
        let src = make_asymmetric_sculpted_surface();
        let gt = CameraPose::new(
            so3_exp(Vector3::new(-0.85, 1.05, -0.70)),
            Vector3::new(-18.0, 24.0, 15.0),
        );
        // Build target from rotated surface PLUS an inverted-normal mirror clutter patch.
        let mut tgt: Vec<SurfacePoint> = src
            .iter()
            .map(|p| {
                let q = gt.transform_point(Vector3::from(p.xyz));
                let n = gt.r * Vector3::from(p.normal);
                SurfacePoint {
                    xyz: [q.x, q.y, q.z],
                    normal: [n.x, n.y, n.z],
                }
            })
            .collect();
        // Append mirrored + inverted-normal distractor points offset nearby.
        for p in src.iter().take(25) {
            let q = gt.transform_point(Vector3::from([p.xyz[0] + 18.0, p.xyz[1], p.xyz[2]]));
            let n = -(gt.r * Vector3::from(p.normal));
            tgt.push(SurfacePoint {
                xyz: [q.x, q.y, q.z],
                normal: [n.x, n.y, n.z],
            });
        }

        let f_src = compute_fpfh(&src, 3.0);
        let f_tgt = compute_fpfh(&tgt, 3.0);
        let mutual = match_fpfh_mutual(&f_src, &f_tgt, 0.95);
        assert!(
            mutual.len() >= 15,
            "expected >= 15 mutual FPFH matches, got {}",
            mutual.len()
        );
        // Every mutual match must be one-to-one (no duplicate dst indices).
        let mut seen_dst = std::collections::BTreeSet::new();
        for &(_, j, _) in &mutual {
            assert!(seen_dst.insert(j), "mutual match violated injectivity");
        }

        let (est, inliers) = global_register_fpfh_ransac(&src, &tgt, 3.0, 0.25, 4242).unwrap();
        assert!(inliers >= 15);
        assert!(
            est.rotation_angle_rad(&gt) < 1e-3,
            "rot_err={}",
            est.rotation_angle_rad(&gt)
        );
        assert!(
            (est.t - gt.t).norm() < 1e-2,
            "t_err={}",
            (est.t - gt.t).norm()
        );
    }
}
