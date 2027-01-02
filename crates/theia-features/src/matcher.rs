//! Mutual-nearest-neighbor descriptor matching with Lowe ratio test and motion coherence.

use crate::descriptors::{hamming_distance, l1_distance_128};
use crate::vocab::VocabIndex;
use std::collections::BTreeSet;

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
///
/// Parallelizes automatically via `moirai::Adaptive` for non-trivial descriptor sets using a
/// deterministic two-pass mutual check with exact tie-breaking (bitwise identical to sequential).
#[must_use]
pub fn match_descriptors<D: Sync, M: DescriptorMetric<D>>(
    query: &[D],
    train: &[D],
    max_distance: u32,
    ratio: f32,
) -> Vec<FeatureMatch> {
    if query.is_empty() || train.is_empty() || !ratio.is_finite() || ratio <= 0.0 {
        return Vec::new();
    }
    if query.len().saturating_mul(train.len()) < 16_384 {
        return match_descriptors_sequential::<D, M>(query, train, max_distance, ratio);
    }
    match_descriptors_parallel::<D, M>(query, train, max_distance, ratio)
}

fn match_descriptors_sequential<D, M: DescriptorMetric<D>>(
    query: &[D],
    train: &[D],
    max_distance: u32,
    ratio: f32,
) -> Vec<FeatureMatch> {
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

fn match_descriptors_parallel<D: Sync, M: DescriptorMetric<D>>(
    query: &[D],
    train: &[D],
    max_distance: u32,
    ratio: f32,
) -> Vec<FeatureMatch> {
    // Pass 1 (parallel over 4-query blocks, L1 cache-blocked over 64-train tiles):
    // each train descriptor cache line is reused across 4 queries with bitwise-identical tie-breaking.
    const Q_BLOCK: usize = 4;
    const T_BLOCK: usize = 64;
    let ratio_f64 = f64::from(ratio);
    let max_d_u64 = u64::from(max_distance);
    let single_train = train.len() == 1;
    let n_q_blocks = query.len().div_ceil(Q_BLOCK);
    let mut candidates: Vec<Option<(usize, u32)>> = vec![None; query.len()];
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut candidates,
        Q_BLOCK,
        |bi, out_slice| {
            let q_start = bi * Q_BLOCK;
            let q_len = out_slice.len();
            let mut best = [u64::MAX; Q_BLOCK];
            let mut second = [u64::MAX; Q_BLOCK];
            let mut best_j = [0usize; Q_BLOCK];
            let mut t_start = 0usize;
            while t_start < train.len() {
                let t_end = (t_start + T_BLOCK).min(train.len());
                for (ti, td) in train[t_start..t_end].iter().enumerate() {
                    let t_idx = t_start + ti;
                    for ql in 0..q_len {
                        let d = u64::from(M::distance(&query[q_start + ql], td));
                        if d < best[ql] {
                            second[ql] = best[ql];
                            best[ql] = d;
                            best_j[ql] = t_idx;
                        } else if d < second[ql] {
                            second[ql] = d;
                        }
                    }
                }
                t_start = t_end;
            }
            for (ql, slot) in out_slice.iter_mut().enumerate() {
                if best[ql] <= max_d_u64
                    && (single_train || (best[ql] as f64) < ratio_f64 * (second[ql] as f64))
                    && let Ok(dist_u32) = u32::try_from(best[ql])
                {
                    *slot = Some((best_j[ql], dist_u32));
                }
            }
        },
    );
    let _ = n_q_blocks;

    // Collapse duplicate `train_idx` candidates to the single best `(dist, query_idx)` per train
    // descriptor BEFORE mutual verification. Prevents an `O(|query|^2)` blowup when `train.len() == 1`
    // or many queries collide on identical descriptors, while preserving exact tie-breaking.
    let mut best_for_train: Vec<(u32, usize)> = vec![(u32::MAX, usize::MAX); train.len()];
    for (qi, opt) in candidates.into_iter().enumerate() {
        if let Some((ti, dist)) = opt {
            let cur = best_for_train[ti];
            if cur.1 == usize::MAX || dist < cur.0 || (dist == cur.0 && qi < cur.1) {
                best_for_train[ti] = (dist, qi);
            }
        }
    }
    let mut rows: Vec<(usize, usize, u32)> = best_for_train
        .into_iter()
        .enumerate()
        .filter_map(|(ti, (dist, qi))| (qi != usize::MAX).then_some((qi, ti, dist)))
        .collect();
    rows.sort_unstable_by_key(|&(qi, _, _)| qi);

    // Pass 2 (parallel over unique per-train winners only): exact mutual cross-check with early exit.
    let keep: Vec<bool> =
        moirai::map_collect_index_with::<moirai::Adaptive, _, _>(rows.len(), |k| {
            let (qi, ti, best_d) = rows[k];
            let td = &train[ti];
            for (q2, qd2) in query.iter().enumerate() {
                if q2 == qi {
                    continue;
                }
                let d = M::distance(qd2, td);
                if d < best_d || (d == best_d && q2 < qi) {
                    return false;
                }
            }
            true
        });

    rows.into_iter()
        .zip(keep)
        .filter_map(|((query_idx, train_idx, distance), ok)| {
            ok.then_some(FeatureMatch {
                query_idx,
                train_idx,
                distance,
            })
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

/// Compile-time policy generating canonical deduplicated image pairs `(i, j)` with `i < j`.
pub trait PairSchedule: Sync {
    /// Generate canonical `(i, j)` pairs (`i < j < num_views`) to match.
    fn generate_pairs(&self, num_views: usize) -> Vec<(usize, usize)>;
}

/// Exhaustive all-pairs matching schedule (`0 <= i < j < num_views`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExhaustivePairs;

impl PairSchedule for ExhaustivePairs {
    fn generate_pairs(&self, num_views: usize) -> Vec<(usize, usize)> {
        let mut pairs =
            Vec::with_capacity(num_views.saturating_mul(num_views.saturating_sub(1)) / 2);
        for i in 0..num_views {
            for j in (i + 1)..num_views {
                pairs.push((i, j));
            }
        }
        pairs
    }
}

/// Sequential sliding-window matching schedule with optional cyclic wrap-around.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequentialWindowPairs {
    /// Number of forward neighbor views paired with each view (`step in 1..=window`).
    pub window: usize,
    /// When `true`, wrap indices modulo `num_views` to connect loop ends.
    pub cyclic: bool,
}

impl PairSchedule for SequentialWindowPairs {
    fn generate_pairs(&self, num_views: usize) -> Vec<(usize, usize)> {
        if self.window == 0 || num_views < 2 {
            return Vec::new();
        }
        let mut pairs = BTreeSet::new();
        for i in 0..num_views {
            for step in 1..=self.window {
                let raw_j = i + step;
                let j = if raw_j < num_views {
                    raw_j
                } else if self.cyclic {
                    raw_j % num_views
                } else {
                    continue;
                };
                if j != i {
                    pairs.insert((i.min(j), i.max(j)));
                }
            }
        }
        pairs.into_iter().collect()
    }
}

/// Explicit caller-provided pair list, canonicalized, filtered, sorted, and deduplicated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExplicitPairs<'a>(pub &'a [(usize, usize)]);

impl PairSchedule for ExplicitPairs<'_> {
    fn generate_pairs(&self, num_views: usize) -> Vec<(usize, usize)> {
        let mut pairs: Vec<(usize, usize)> = self
            .0
            .iter()
            .copied()
            .filter(|&(i, j)| i < num_views && j < num_views && i != j)
            .map(|(i, j)| (i.min(j), i.max(j)))
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }
}

/// Generate canonical deduplicated image pairs `(i, j)` (`i < j`) uniting top-`k`
/// visual-vocabulary candidates from `vocab` with sequential window neighbors.
///
/// If `vocab` is already populated, [`VocabIndex::candidate_pairs`] is queried directly.
/// If `vocab` is empty and `descriptors` is non-empty, a temporary index is built from
/// `descriptors` via [`VocabIndex::add_sift_image`].
#[must_use]
pub fn generate_vocab_pairs(
    vocab: &VocabIndex,
    descriptors: &[&[[u8; 128]]],
    top_k: usize,
    sequential_window: usize,
) -> Vec<(usize, usize)> {
    if !vocab.is_empty() {
        return vocab.candidate_pairs(sequential_window, top_k);
    }
    if descriptors.is_empty() {
        return Vec::new();
    }
    let mut local = VocabIndex::new();
    for &descs in descriptors {
        local.add_sift_image(descs);
    }
    local.candidate_pairs(sequential_window, top_k)
}

/// Match descriptors across all image pairs produced by `schedule`, parallelized via `moirai`.
///
/// Returns `(i, query_idx, j, train_idx, distance)` tuples with `i < j`, deterministically
/// sorted by `(i, j, query_idx, train_idx)` for bitwise-reproducible downstream track building.
#[must_use]
pub fn match_image_pairs<D: Sync, M: DescriptorMetric<D>, P: PairSchedule>(
    descs: &[Vec<D>],
    schedule: &P,
    max_distance: u32,
    ratio: f32,
) -> Vec<(usize, usize, usize, usize, u32)> {
    let pairs = schedule.generate_pairs(descs.len());
    if pairs.is_empty() {
        return Vec::new();
    }
    let per_pair = moirai::map_collect_index_with::<moirai::Adaptive, _, _>(pairs.len(), |k| {
        let (i, j) = pairs[k];
        if i >= descs.len() || j >= descs.len() || i == j {
            return Vec::new();
        }
        let (a, b) = (i.min(j), i.max(j));
        match_descriptors::<D, M>(&descs[a], &descs[b], max_distance, ratio)
            .into_iter()
            .map(|m| (a, m.query_idx, b, m.train_idx, m.distance))
            .collect()
    });
    let total: usize = per_pair.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for chunk in per_pair {
        out.extend(chunk);
    }
    out.sort_unstable_by_key(|&(i, qi, j, ti, _)| (i, j, qi, ti));
    out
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

    #[test]
    fn parallel_matcher_matches_sequential_reference_with_ties() {
        let mut q = Vec::with_capacity(200);
        let mut t = Vec::with_capacity(200);
        for i in 0..200u8 {
            let mut d = [0u8; 128];
            for (k, slot) in d.iter_mut().enumerate() {
                *slot = i.wrapping_mul(17).wrapping_add((k as u8).wrapping_mul(7));
            }
            q.push(d);
            t.push(d);
        }
        // Duplicate query 0 at index 1 to test tie-breaking (lowest query index wins).
        q[1] = q[0];
        let par = match_sift(&q, &t, 2500, 0.85);
        // Sequential reference on the exact same inputs.
        let mut best_col: Vec<Option<(u32, usize)>> = vec![None; t.len()];
        let mut rows = Vec::new();
        for (qi, qd) in q.iter().enumerate() {
            let (mut best, mut second, mut best_j) = (u64::MAX, u64::MAX, None);
            for (ti, td) in t.iter().enumerate() {
                let d = L1Sift128::distance(qd, td);
                let du = u64::from(d);
                if du < best {
                    second = best;
                    best = du;
                    best_j = Some(ti);
                } else if du < second {
                    second = du;
                }
                if best_col[ti].is_none_or(|(cd, _)| d < cd) {
                    best_col[ti] = Some((d, qi));
                }
            }
            if let Some(bj) = best_j
                && best <= 2500
                && (best as f64) < 0.85_f64 * (second as f64)
            {
                rows.push((qi, bj, best as u32));
            }
        }
        let seq: Vec<FeatureMatch> = rows
            .into_iter()
            .filter(|&(qi, ti, _)| best_col[ti].is_some_and(|(_, owner)| owner == qi))
            .map(|(query_idx, train_idx, distance)| FeatureMatch {
                query_idx,
                train_idx,
                distance,
            })
            .collect();
        assert_eq!(par, seq);
        assert!(par.iter().any(|m| m.query_idx == 0 && m.train_idx == 0));
        assert!(!par.iter().any(|m| m.query_idx == 1 && m.train_idx == 0));
    }

    #[test]
    fn parallel_matcher_handles_single_train_and_all_zero_duplicates_in_linear_time() {
        // 20_000 queries vs 1 train crosses the 16_384 parallel threshold: collapsing per-train
        // winners prevents O(|query|^2) work and preserves lowest-index tie-breaking.
        let mut q = vec![10u8; 20_000];
        q[12_345] = 0;
        q[19_999] = 0;
        let t = [0u8];
        let m = match_descriptors::<u8, AbsDiffU8>(&q, &t, 50, 0.8);
        assert_eq!(
            m,
            vec![FeatureMatch {
                query_idx: 12_345,
                train_idx: 0,
                distance: 0,
            }]
        );

        // Identical all-zero descriptors across the 16_383 / 16_384 threshold with ratio = 1.0:
        // ratio test requires strict `<`, so best == second == 0 produces zero matches in both paths.
        let zq_seq = vec![[0u8; 128]; 128];
        let zt_seq = vec![[0u8; 128]; 127]; // 16_256 < 16_384
        let zq_par = vec![[0u8; 128]; 128];
        let zt_par = vec![[0u8; 128]; 128]; // 16_384 >= 16_384
        assert!(match_sift(&zq_seq, &zt_seq, 2500, 1.0).is_empty());
        assert!(match_sift(&zq_par, &zt_par, 2500, 1.0).is_empty());
    }

    #[test]
    fn pair_schedules_exhaustive_sequential_explicit_and_vocab() {
        assert_eq!(
            ExhaustivePairs.generate_pairs(4),
            vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        );
        assert!(ExhaustivePairs.generate_pairs(1).is_empty());

        let linear = SequentialWindowPairs {
            window: 2,
            cyclic: false,
        };
        assert_eq!(
            linear.generate_pairs(4),
            vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
        );

        let cyclic = SequentialWindowPairs {
            window: 1,
            cyclic: true,
        };
        assert_eq!(
            cyclic.generate_pairs(4),
            vec![(0, 1), (0, 3), (1, 2), (2, 3)]
        );
        assert!(
            SequentialWindowPairs {
                window: 0,
                cyclic: true,
            }
            .generate_pairs(4)
            .is_empty()
        );

        let raw_pairs = [(3, 1), (1, 3), (2, 2), (0, 9), (2, 0)];
        let explicit = ExplicitPairs(&raw_pairs);
        assert_eq!(explicit.generate_pairs(4), vec![(0, 2), (1, 3)]);

        // Vocab helper works with both empty and pre-populated VocabIndex.
        let make_desc = |seed: u8| -> [u8; 128] {
            let mut d = [0u8; 128];
            for (k, slot) in d.iter_mut().enumerate() {
                *slot = seed
                    .wrapping_mul(29)
                    .wrapping_add((k as u8).wrapping_mul(11));
            }
            d
        };
        let v0: Vec<_> = (0..12u8).map(make_desc).collect();
        let v1: Vec<_> = (50..62u8).map(make_desc).collect();
        let v2: Vec<_> = (100..112u8).map(make_desc).collect();
        let v3: Vec<_> = (0..12u8).map(make_desc).collect(); // revisits v0
        let refs: Vec<&[[u8; 128]]> = vec![&v0, &v1, &v2, &v3];
        let from_empty = generate_vocab_pairs(&VocabIndex::new(), &refs, 1, 1);
        assert!(from_empty.contains(&(0, 1)));
        assert!(from_empty.contains(&(0, 3)));
        let mut pre = VocabIndex::new();
        for &r in &refs {
            pre.add_sift_image(r);
        }
        assert_eq!(generate_vocab_pairs(&pre, &[], 1, 1), from_empty);
    }

    #[test]
    fn match_image_pairs_is_deterministic_and_sorted() {
        let mk = |vals: &[u8]| vals.to_vec();
        let descs = vec![
            mk(&[10, 50, 90]),
            mk(&[91, 11, 52]),
            mk(&[51, 92, 12]),
            mk(&[10, 50, 90]),
        ];
        let run1 = match_image_pairs::<u8, AbsDiffU8, _>(&descs, &ExhaustivePairs, 5, 0.8);
        let run2 = match_image_pairs::<u8, AbsDiffU8, _>(&descs, &ExhaustivePairs, 5, 0.8);
        assert_eq!(run1, run2);
        assert!(!run1.is_empty());
        // Verify strict canonical sort order (i, j, query_idx, train_idx) and i < j.
        for w in run1.windows(2) {
            let (i0, q0, j0, t0, _) = w[0];
            let (i1, q1, j1, t1, _) = w[1];
            assert!(i0 < j0 && i1 < j1);
            assert!((i0, j0, q0, t0) < (i1, j1, q1, t1));
        }
        // Sequential window excludes (0, 3) when window == 1 and cyclic == false.
        let seq = match_image_pairs::<u8, AbsDiffU8, _>(
            &descs,
            &SequentialWindowPairs {
                window: 1,
                cyclic: false,
            },
            5,
            0.8,
        );
        assert!(seq.iter().all(|&(i, _, j, _, _)| j - i == 1));
    }
}
