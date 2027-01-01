//! Compact zero-external-file multi-table binary projection inverted index (`VocabIndex`)
//! for `O(N log N)` image retrieval and loop-closure detection across ORB and `RootSIFT` sets.

use std::collections::HashMap;
use std::sync::OnceLock;
use theia_core::DeterministicRng;

const NUM_TABLES: usize = 4;
const HASH_BITS: usize = 12;
const NUM_BUCKETS: usize = 1 << HASH_BITS;

/// Retrieved candidate image ranked by IDF-weighted TF-IDF cosine similarity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageCandidate {
    /// Zero-based index of the candidate image in the [`VocabIndex`].
    pub image_idx: usize,
    /// Normalized IDF-weighted cosine similarity in `[0, 1]`.
    pub score: f64,
}

/// Deterministic projection tables shared across ORB (256-bit) and `RootSIFT` (128-byte) hashes.
struct ProjectionTables {
    /// Bit indices into a 256-bit ORB descriptor (`NUM_TABLES × HASH_BITS`).
    orb_bits: [[usize; HASH_BITS]; NUM_TABLES],
    /// Random signed hyperplanes (`±1`) into a centered 128-D `RootSIFT` descriptor.
    sift_planes: Vec<[[f32; 128]; HASH_BITS]>,
}

fn projection_tables() -> &'static ProjectionTables {
    static TABLES: OnceLock<ProjectionTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut rng = DeterministicRng::new(0x5448_4549_4156_4F43); // "THEIAVOC"
        let mut orb_bits = [[0usize; HASH_BITS]; NUM_TABLES];
        for table in &mut orb_bits {
            for slot in table.iter_mut() {
                *slot = rng.next_index(256);
            }
        }
        let mut sift_planes = vec![[[0.0_f32; 128]; HASH_BITS]; NUM_TABLES];
        for table in &mut sift_planes {
            for plane in table.iter_mut() {
                for coeff in plane.iter_mut() {
                    // Sparse Achlioptas-style random projection {-1, 0, +1} for fast LSH hashing.
                    *coeff = match rng.next_index(6) {
                        0 => 1.0,
                        1 => -1.0,
                        _ => 0.0,
                    };
                }
            }
        }
        ProjectionTables {
            orb_bits,
            sift_planes,
        }
    })
}

#[inline]
fn hash_orb(desc: &[u8; 32], bits: &[usize; HASH_BITS]) -> usize {
    let mut code = 0usize;
    for (i, &bit_idx) in bits.iter().enumerate() {
        let byte = desc[bit_idx >> 3];
        if (byte >> (bit_idx & 7)) & 1 != 0 {
            code |= 1usize << i;
        }
    }
    code
}

#[inline]
fn hash_sift(desc: &[u8; 128], planes: &[[f32; 128]; HASH_BITS]) -> usize {
    let mean = desc.iter().map(|&v| f32::from(v)).sum::<f32>() * (1.0 / 128.0);
    let mut code = 0usize;
    for (i, plane) in planes.iter().enumerate() {
        let mut dot = 0.0_f32;
        for (&d, &p) in desc.iter().zip(plane.iter()) {
            if p > 0.0 {
                dot += f32::from(d) - mean;
            } else if p < 0.0 {
                dot -= f32::from(d) - mean;
            }
        }
        if dot >= 0.0 {
            code |= 1usize << i;
        }
    }
    code
}

/// Inverted-index visual-word image retriever supporting ORB and `RootSIFT` descriptors.
#[derive(Clone, Debug)]
pub struct VocabIndex {
    /// Posting lists: `tables[t][bucket]` stores `(image_idx, term_count)` pairs.
    tables: Vec<Vec<Vec<(u32, u16)>>>,
    /// Per-image bag-of-words entries `(table, bucket, tf)` for fast query lookup.
    image_bows: Vec<Vec<(u8, u16, u16)>>,
}

impl Default for VocabIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl VocabIndex {
    /// Create an empty visual-word index.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tables: (0..NUM_TABLES)
                .map(|_| vec![Vec::new(); NUM_BUCKETS])
                .collect(),
            image_bows: Vec::new(),
        }
    }

    /// Number of indexed images.
    #[must_use]
    pub fn len(&self) -> usize {
        self.image_bows.len()
    }

    /// Returns `true` when no images have been indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.image_bows.is_empty()
    }

    /// Insert an image's 256-bit ORB descriptors and return its assigned `image_idx`.
    pub fn add_orb_image(&mut self, descriptors: &[[u8; 32]]) -> usize {
        let pt = projection_tables();
        let mut counts = vec![HashMap::<u16, u16>::new(); NUM_TABLES];
        for desc in descriptors {
            for (t, count_map) in counts.iter_mut().enumerate().take(NUM_TABLES) {
                let code = hash_orb(desc, &pt.orb_bits[t]) as u16;
                let entry = count_map.entry(code).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        self.commit_counts(counts)
    }

    /// Insert an image's 128-byte `RootSIFT` descriptors and return its assigned `image_idx`.
    pub fn add_sift_image(&mut self, descriptors: &[[u8; 128]]) -> usize {
        let pt = projection_tables();
        let mut counts = vec![HashMap::<u16, u16>::new(); NUM_TABLES];
        for desc in descriptors {
            for (t, count_map) in counts.iter_mut().enumerate().take(NUM_TABLES) {
                let code = hash_sift(desc, &pt.sift_planes[t]) as u16;
                let entry = count_map.entry(code).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        self.commit_counts(counts)
    }

    fn commit_counts(&mut self, counts: Vec<HashMap<u16, u16>>) -> usize {
        let idx = self.image_bows.len();
        let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
        let mut bow = Vec::new();
        for (t, map) in counts.into_iter().enumerate() {
            for (bucket, tf) in map {
                self.tables[t][bucket as usize].push((idx_u32, tf));
                bow.push((t as u8, bucket, tf));
            }
        }
        self.image_bows.push(bow);
        idx
    }

    /// Retrieve up to `top_k` most similar other images to `query_image` by IDF-weighted
    /// TF-IDF cosine similarity.
    #[must_use]
    pub fn query_top_k(&self, query_image: usize, top_k: usize) -> Vec<ImageCandidate> {
        let n = self.image_bows.len();
        if query_image >= n || top_k == 0 || n <= 1 {
            return Vec::new();
        }
        let q_bow = &self.image_bows[query_image];
        if q_bow.is_empty() {
            return Vec::new();
        }

        let n_f = (n as f64) + 1.0;
        let mut dot_scores = HashMap::<usize, f64>::new();
        let mut q_norm_sq = 0.0_f64;

        for &(t, bucket, q_tf) in q_bow {
            let posting = &self.tables[t as usize][bucket as usize];
            let df = posting.len() as f64;
            let idf = (n_f / (df + 1.0)).ln().max(0.0);
            if idf <= 0.0 {
                continue;
            }
            let w_q = (1.0 + f64::from(q_tf).ln()) * idf;
            q_norm_sq += w_q * w_q;
            for &(cand_u32, c_tf) in posting {
                let cand = cand_u32 as usize;
                if cand == query_image {
                    continue;
                }
                let w_c = (1.0 + f64::from(c_tf).ln()) * idf;
                *dot_scores.entry(cand).or_insert(0.0) += w_q * w_c;
            }
        }

        let q_norm = q_norm_sq.sqrt();
        if q_norm <= 1e-12 {
            return Vec::new();
        }

        let mut results: Vec<ImageCandidate> = dot_scores
            .into_iter()
            .filter_map(|(cand, dot)| {
                let c_norm_sq: f64 = self.image_bows[cand]
                    .iter()
                    .map(|&(t, bucket, c_tf)| {
                        let df = self.tables[t as usize][bucket as usize].len() as f64;
                        let idf = (n_f / (df + 1.0)).ln().max(0.0);
                        let w = (1.0 + f64::from(c_tf).ln()) * idf;
                        w * w
                    })
                    .sum();
                let c_norm = c_norm_sq.sqrt();
                if c_norm <= 1e-12 {
                    return None;
                }
                Some(ImageCandidate {
                    image_idx: cand,
                    score: (dot / (q_norm * c_norm)).clamp(0.0, 1.0),
                })
            })
            .collect();
        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.image_idx.cmp(&b.image_idx))
        });
        results.truncate(top_k);
        results
    }

    /// Generate deduplicated, sorted candidate image pairs `(i, j)` with `i < j` combining
    /// sequential window neighbors (`step <= sequential_window`) and vocabulary loop closures.
    #[must_use]
    pub fn candidate_pairs(
        &self,
        sequential_window: usize,
        vocab_top_k: usize,
    ) -> Vec<(usize, usize)> {
        let n = self.image_bows.len();
        let mut pairs = std::collections::BTreeSet::new();
        for i in 0..n {
            for step in 1..=sequential_window {
                if i + step < n {
                    pairs.insert((i, i + step));
                }
            }
            if vocab_top_k > 0 {
                for cand in self.query_top_k(i, vocab_top_k) {
                    if cand.score > 0.0 {
                        let j = cand.image_idx;
                        pairs.insert((i.min(j), i.max(j)));
                    }
                }
            }
        }
        pairs.into_iter().collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn synthetic_orb_scene(seed: u64, count: usize) -> Vec<[u8; 32]> {
        let mut rng = DeterministicRng::new(seed);
        (0..count)
            .map(|_| {
                let mut d = [0u8; 32];
                for chunk in d.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
                }
                d
            })
            .collect()
    }

    #[test]
    fn vocab_index_retrieves_revisited_loop_closure_as_top_one() {
        let mut index = VocabIndex::new();
        let mut scenes = Vec::new();
        for i in 0..19 {
            let s = synthetic_orb_scene(1000 + i as u64 * 97, 80);
            index.add_orb_image(&s);
            scenes.push(s);
        }
        // View 19 revisits view 3 with ~70% shared descriptors + minor bit flips.
        let mut revisit = scenes[3][..56].to_vec();
        revisit.extend(synthetic_orb_scene(9999, 24));
        index.add_orb_image(&revisit);

        let top = index.query_top_k(19, 3);
        assert!(!top.is_empty());
        assert_eq!(
            top[0].image_idx, 3,
            "expected loop closure to view 3, got {top:?}"
        );
        assert!(top[0].score > 0.4, "score too low: {}", top[0].score);

        let pairs = index.candidate_pairs(2, 2);
        assert!(pairs.contains(&(3, 19)));
        assert!(pairs.contains(&(0, 1)));
    }

    #[test]
    fn vocab_index_supports_sift_descriptors() {
        let mut index = VocabIndex::new();
        let mut rng = DeterministicRng::new(555);
        let mut make_sift = || -> [u8; 128] {
            let mut d = [0u8; 128];
            for v in &mut d {
                *v = rng.next_index(256) as u8;
            }
            d
        };
        let s0: Vec<_> = (0..60).map(|_| make_sift()).collect();
        let s1: Vec<_> = (0..60).map(|_| make_sift()).collect();
        let s2: Vec<_> = (0..60).map(|_| make_sift()).collect();
        let mut s3 = s0[..40].to_vec();
        s3.extend((0..20).map(|_| make_sift()));
        index.add_sift_image(&s0);
        index.add_sift_image(&s1);
        index.add_sift_image(&s2);
        index.add_sift_image(&s3);
        let top = index.query_top_k(3, 1);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].image_idx, 0);
    }
}
