//! Mutual-nearest-neighbor descriptor matching with Lowe ratio test and motion coherence.

use crate::descriptors::{hamming_distance, l1_distance_128};

/// Verified correspondence `(query_idx, train_idx, distance)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureMatch {
    /// Index in the query descriptor slice.
    pub query_idx: usize,
    /// Index in the train descriptor slice.
    pub train_idx: usize,
    /// Descriptor distance (L1 or Hamming).
    pub distance: u32,
}

/// Compile-time descriptor distance policy for [`match_descriptors`].
pub trait DescriptorMetric<D: ?Sized> {
    /// Non-negative distance between two descriptors (lower is closer).
    fn distance(a: &D, b: &D) -> u32;
}

/// Zero-sized Hamming distance metric for 256-bit ORB descriptors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hamming256;

impl DescriptorMetric<[u8; 32]> for Hamming256 {
    #[inline]
    fn distance(a: &[u8; 32], b: &[u8; 32]) -> u32 {
        hamming_distance(a, b)
    }
}

/// Zero-sized L1 distance metric for 128-byte `RootSIFT` descriptors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct L1Sift128;

impl DescriptorMetric<[u8; 128]> for L1Sift128 {
    #[inline]
    fn distance(a: &[u8; 128], b: &[u8; 128]) -> u32 {
        l1_distance_128(a, b)
    }
}

/// Match descriptors under compile-time metric `M` with Lowe ratio test and mutual cross-check.
#[must_use]
pub fn match_descriptors<D, M: DescriptorMetric<D>>(
    query: &[D],
    train: &[D],
    max_distance: u32,
    ratio: f32,
) -> Vec<FeatureMatch> {
    if query.is_empty() || train.is_empty() || !ratio.is_finite() || ratio <= 0.0 {
        return Vec::new();
    }
    let mut best_col: Vec<Option<(u32, usize)>> = vec![None; train.len()];
    let mut rows = Vec::new();
    for (qi, qd) in query.iter().enumerate() {
        let (mut best, mut second, mut best_j) = (u64::MAX, u64::MAX, None);
        for (ti, td) in train.iter().enumerate() {
            let d = M::distance(qd, td);
            let d_u64 = u64::from(d);
            if d_u64 < best {
                second = best;
                best = d_u64;
                best_j = Some(ti);
            } else if d_u64 < second {
                second = d_u64;
            }
            if best_col[ti].is_none_or(|(col_d, _)| d < col_d) {
                best_col[ti] = Some((d, qi));
            }
        }
        if let Some(bj) = best_j
            && best <= u64::from(max_distance)
            && (train.len() == 1 || (best as f64) < f64::from(ratio) * (second as f64))
            && let Ok(dist_u32) = u32::try_from(best)
        {
            rows.push((qi, bj, dist_u32));
        }
    }
    rows.into_iter()
        .filter(|&(qi, ti, _)| best_col[ti].is_some_and(|(_, owner)| owner == qi))
        .map(|(query_idx, train_idx, distance)| FeatureMatch {
            query_idx,
            train_idx,
            distance,
        })
        .collect()
}

/// Match 256-bit ORB descriptors with Lowe ratio test and mutual cross-check.
#[must_use]
pub fn match_orb(
    query: &[[u8; 32]],
    train: &[[u8; 32]],
    max_distance: u32,
    ratio: f32,
) -> Vec<FeatureMatch> {
    match_descriptors::<[u8; 32], Hamming256>(query, train, max_distance, ratio)
}

/// Match 128-byte `RootSIFT` descriptors with Lowe ratio test and mutual cross-check.
#[must_use]
pub fn match_sift(
    query: &[[u8; 128]],
    train: &[[u8; 128]],
    max_distance: u32,
    ratio: f32,
) -> Vec<FeatureMatch> {
    match_descriptors::<[u8; 128], L1Sift128>(query, train, max_distance, ratio)
}

/// Filter matches by local displacement coherence (`ritk-photogrammetry::features` policy).
#[must_use]
pub fn filter_motion_coherent(
    matches: &[FeatureMatch],
    pts_q: &[[f64; 2]],
    pts_t: &[[f64; 2]],
    radius_px: f64,
    min_neighbors: usize,
) -> Vec<FeatureMatch> {
    if !radius_px.is_finite() || radius_px <= 0.0 {
        return Vec::new();
    }
    let r2 = radius_px * radius_px;
    matches
        .iter()
        .copied()
        .filter(|m| {
            let (Some(&p), Some(&q)) = (pts_q.get(m.query_idx), pts_t.get(m.train_idx)) else {
                return false;
            };
            if !p[0].is_finite() || !p[1].is_finite() || !q[0].is_finite() || !q[1].is_finite() {
                return false;
            }
            let vx = q[0] - p[0];
            let vy = q[1] - p[1];
            let support = matches
                .iter()
                .filter(|other| {
                    let (Some(&u), Some(&w)) =
                        (pts_q.get(other.query_idx), pts_t.get(other.train_idx))
                    else {
                        return false;
                    };
                    if !u[0].is_finite()
                        || !u[1].is_finite()
                        || !w[0].is_finite()
                        || !w[1].is_finite()
                    {
                        return false;
                    }
                    let dist2 = (p[0] - u[0]).powi(2) + (p[1] - u[1]).powi(2);
                    let dv2 = (vx - (w[0] - u[0])).powi(2) + (vy - (w[1] - u[1])).powi(2);
                    dist2 > 16.0 && dist2 < r2 && dv2 < 100.0 + dist2 * 0.14
                })
                .take(min_neighbors)
                .count();
            support >= min_neighbors
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct AbsDiffU8;
    impl DescriptorMetric<u8> for AbsDiffU8 {
        fn distance(a: &u8, b: &u8) -> u32 {
            u32::from(a.abs_diff(*b))
        }
    }

    #[test]
    fn match_descriptors_custom_metric_and_wrappers() {
        let q = [10u8, 100u8, 200u8];
        let t = [201u8, 11u8, 99u8];
        let m = match_descriptors::<u8, AbsDiffU8>(&q, &t, 5, 0.8);
        assert_eq!(m.len(), 3);
        assert_eq!(
            m[0],
            FeatureMatch {
                query_idx: 0,
                train_idx: 1,
                distance: 1
            }
        );
        assert_eq!(
            m[1],
            FeatureMatch {
                query_idx: 1,
                train_idx: 2,
                distance: 1
            }
        );
        assert_eq!(
            m[2],
            FeatureMatch {
                query_idx: 2,
                train_idx: 0,
                distance: 1
            }
        );

        let orb_q = [[0u8; 32], [0xFFu8; 32]];
        let orb_t = [[0xFFu8; 32], [0u8; 32]];
        assert_eq!(
            match_orb(&orb_q, &orb_t, 64, 0.8),
            match_descriptors::<[u8; 32], Hamming256>(&orb_q, &orb_t, 64, 0.8)
        );
        let sift_q = [[0u8; 128], [20u8; 128]];
        let sift_t = [[20u8; 128], [0u8; 128]];
        assert_eq!(
            match_sift(&sift_q, &sift_t, 100, 0.8),
            match_descriptors::<[u8; 128], L1Sift128>(&sift_q, &sift_t, 100, 0.8)
        );
    }

    #[test]
    fn round4_matcher_single_train_and_nonfinite_coherence() {
        struct MaxDistMetric;
        impl DescriptorMetric<u8> for MaxDistMetric {
            fn distance(_a: &u8, _b: &u8) -> u32 {
                u32::MAX
            }
        }
        // Single train descriptor should match if within max_distance even at u32::MAX.
        let m = match_descriptors::<u8, MaxDistMetric>(&[1], &[2], u32::MAX, 0.8);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].distance, u32::MAX);
        // Invalid ratio returns empty.
        assert!(match_descriptors::<u8, AbsDiffU8>(&[1], &[1], 5, f32::NAN).is_empty());
        // Invalid radius or non-finite coords return empty in filter_motion_coherent.
        let pts = [[0.0, 0.0], [f64::NAN, 1.0]];
        let mm = [FeatureMatch {
            query_idx: 0,
            train_idx: 0,
            distance: 0,
        }];
        assert!(filter_motion_coherent(&mm, &pts, &pts, -1.0, 1).is_empty());
        assert!(filter_motion_coherent(&mm, &pts, &pts, f64::NAN, 1).is_empty());
    }
}
