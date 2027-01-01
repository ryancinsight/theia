//! Oriented surface samples, balanced k-d tree, rigid landmark consensus, and coherent patches.
//!
//! Migrated from `ritk-spatial/src/{surface.rs, surface_patches.rs}`.

pub use gaia::infrastructure::spatial::kdtree::{KdTree, SpatialPoint};
use leto::Vector3;
use std::collections::HashMap;

/// A 3-D point with a unit surface normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfacePoint {
    /// World-space 3-D coordinates.
    pub xyz: [f64; 3],
    /// Unit outward surface normal.
    pub normal: [f64; 3],
}

impl SpatialPoint<f64, 3> for SurfacePoint {
    #[inline]
    fn coords(&self) -> [f64; 3] {
        self.xyz
    }
}

/// Reject malformed, collinear, or mislabeled rigid landmark correspondences.
#[must_use]
pub fn rigid_landmark_inliers(
    pairs: &[([f64; 3], [f64; 3])],
    tolerance: f64,
    min_height: f64,
) -> Vec<usize> {
    let dist = |a: [f64; 3], b: [f64; 3]| (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2]);
    if !(3..=1024).contains(&pairs.len())
        || !tolerance.is_finite()
        || tolerance < 0.0
        || !min_height.is_finite()
        || min_height <= 0.0
        || pairs
            .iter()
            .any(|(a, b)| a.iter().chain(b).any(|x| !x.is_finite()))
    {
        return Vec::new();
    }
    let kept: Vec<_> = pairs
        .iter()
        .enumerate()
        .filter_map(|(i, &(a, b))| {
            let votes = pairs
                .iter()
                .filter(|&&(x, y)| (dist(a, x) - dist(b, y)).abs() <= tolerance)
                .count();
            (votes > pairs.len().div_ceil(2)).then_some(i)
        })
        .collect();
    if kept.len() < 3 {
        return Vec::new();
    }
    for target in [false, true] {
        let point = |i: usize| if target { pairs[i].1 } else { pairs[i].0 };
        let (mut a, mut b, mut longest) = ([0.0; 3], [0.0; 3], 0.0);
        for (k, &i) in kept.iter().enumerate() {
            for &j in &kept[k + 1..] {
                let d = dist(point(i), point(j));
                if d > longest {
                    (a, b, longest) = (point(i), point(j), d);
                }
            }
        }
        if longest < min_height
            || !longest.is_finite()
            || !kept.iter().any(|&i| {
                let c = point(i);
                let t =
                    (0..3).map(|k| (c[k] - a[k]) * (b[k] - a[k])).sum::<f64>() / longest.powi(2);
                dist(c, core::array::from_fn(|k| a[k] + t * (b[k] - a[k]))) >= min_height
            })
        {
            return Vec::new();
        }
    }
    kept
}

/// Balanced 3-D k-d tree over validated oriented surface samples.
#[derive(Debug)]
pub struct SurfaceIndex {
    tree: KdTree<SurfacePoint, f64, 3>,
}

impl SurfaceIndex {
    /// Validate points and normalize normals. Returns `None` if empty or invalid.
    #[must_use]
    pub fn new(points: &[SurfacePoint]) -> Option<Self> {
        if points.is_empty() {
            return None;
        }
        let mut validated = Vec::with_capacity(points.len());
        for &point in points {
            let [x, y, z] = point.normal;
            let len = x.hypot(y).hypot(z);
            if !len.is_finite() || len < 1e-12 || !point.xyz.iter().all(|v| v.is_finite()) {
                return None;
            }
            validated.push(SurfacePoint {
                xyz: point.xyz,
                normal: point.normal.map(|v| v / len),
            });
        }
        Some(Self {
            tree: KdTree::new(&validated)?,
        })
    }

    /// Return the nearest oriented sample and squared Euclidean distance within `radius`.
    #[must_use]
    pub fn nearest(&self, q: [f64; 3], radius: f64) -> Option<(SurfacePoint, f64)> {
        self.tree.nearest(q, radius)
    }

    /// Return all oriented samples and squared Euclidean distances within `radius` of `q`.
    #[must_use]
    pub fn radius_search(&self, q: [f64; 3], radius: f64) -> Vec<(SurfacePoint, f64)> {
        self.tree.radius_search(q, radius)
    }
}

/// Filter surface patches retaining only locally coherent area-weighted normals.
#[must_use]
pub fn coherent_patches(
    source: &[(SurfacePoint, f64)],
    radius: f64,
    minimum: f64,
) -> Vec<SurfacePoint> {
    if radius <= 0.0 || !radius.is_finite() || !(0.0..=1.0).contains(&minimum) {
        return Vec::new();
    }
    let bin = |p: [f64; 3]| -> Option<[i32; 3]> {
        let mut out = [0i32; 3];
        for k in 0..3 {
            let v = (p[k] / radius).floor();
            if !v.is_finite() || v < f64::from(i32::MIN + 1) || v > f64::from(i32::MAX - 1) {
                return None;
            }
            out[k] = v as i32;
        }
        Some(out)
    };
    let mut groups: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (i, (s, area)) in source.iter().enumerate() {
        let sn = Vector3::<f64>::from(s.normal);
        let sn_len = sn.norm();
        if area.is_finite()
            && *area > 0.0
            && sn_len.is_finite()
            && sn_len > 1e-12
            && let Some(key) = bin(s.xyz)
        {
            groups.entry(key).or_default().push(i);
        }
    }
    let r2 = radius * radius;
    source
        .iter()
        .filter_map(|&(s, area)| {
            let sn = Vector3::<f64>::from(s.normal);
            let sn_len = sn.norm();
            if !(area.is_finite() && area > 0.0 && sn_len.is_finite() && sn_len > 1e-12) {
                return None;
            }
            let [a, b, c] = bin(s.xyz)?;
            let p = Vector3::<f64>::from(s.xyz);
            let mut n = Vector3::new(0.0, 0.0, 0.0);
            let mut total = 0.0;
            for x in a - 1..=a + 1 {
                for y in b - 1..=b + 1 {
                    for z in c - 1..=c + 1 {
                        let Some(ids) = groups.get(&[x, y, z]) else {
                            continue;
                        };
                        for &i in ids {
                            let (t, area) = source[i];
                            let d2 = (Vector3::<f64>::from(t.xyz) - p).norm_squared();
                            if d2 >= r2 {
                                continue;
                            }
                            let tn = Vector3::<f64>::from(t.normal);
                            let tn_len = tn.norm();
                            if !tn_len.is_finite() || tn_len <= 1e-12 {
                                continue;
                            }
                            let w = area * (1.0 - d2 / r2);
                            n += tn * (w / tn_len);
                            total += w;
                        }
                    }
                }
            }
            let norm = n.norm();
            if total < 0.7 * r2 || !norm.is_finite() || norm <= 1e-12 || norm < minimum * total {
                return None;
            }
            Some(SurfacePoint {
                xyz: s.xyz,
                normal: (n * (1.0 / norm)).into(),
            })
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn landmark_consensus_and_kdtree_match_oracle() {
        let mut p = [
            [0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [0.0, 20.0, 0.0],
            [10.0, 10.0, 4.0],
            [0.0, 0.0, 6.0],
        ]
        .map(|a| (a, [a[1] + 19.0, -a[0], a[2]]));
        p[4].1[2] += 100.0;
        assert_eq!(rigid_landmark_inliers(&p, 1.0, 5.0), vec![0, 1, 2, 3]);
    }

    #[test]
    fn surface_index_and_coherent_patches_work() {
        let mut pts = Vec::new();
        for x in 0..5 {
            for y in 0..5 {
                pts.push((
                    SurfacePoint {
                        xyz: [f64::from(x), f64::from(y), 0.0],
                        normal: [0.0, 0.0, 1.0],
                    },
                    1.0,
                ));
            }
        }
        let raw: Vec<SurfacePoint> = pts.iter().map(|&(s, _)| s).collect();
        let idx = SurfaceIndex::new(&raw).unwrap();
        let (hit, d2) = idx.nearest([2.1, 2.0, 0.0], 1.0).unwrap();
        assert!((hit.xyz[0] - 2.0).abs() < 1e-12 && (hit.xyz[1] - 2.0).abs() < 1e-12);
        assert!(d2 < 0.02);
        let patches = coherent_patches(&pts, 2.0, 0.8);
        assert!(!patches.is_empty());
        // Huge/NaN coords never panic.
        let bad = [(
            SurfacePoint {
                xyz: [f64::NAN, 1e30, 0.0],
                normal: [0.0, 0.0, 0.0],
            },
            1.0,
        )];
        assert!(coherent_patches(&bad, 1.0, 0.0).is_empty());
        let nan_n = [(
            SurfacePoint {
                xyz: [0.0, 0.0, 0.0],
                normal: [f64::NAN, 0.0, 1.0],
            },
            10.0,
        )];
        assert!(coherent_patches(&nan_n, 1.0, 0.0).is_empty());
        // Invalid NaN-normal point amidst valid neighbors must still be excluded.
        let mut mixed = pts;
        mixed.push((
            SurfacePoint {
                xyz: [2.0, 2.0, 0.0],
                normal: [f64::NAN, 0.0, 1.0],
            },
            -5.0,
        ));
        let mp = coherent_patches(&mixed, 2.0, 0.8);
        assert_eq!(mp.len(), patches.len());
    }

    #[test]
    fn kdtree_2d_f32_nearest_works() {
        let pts = [[0.0_f32, 0.0], [3.0, 4.0], [1.0, 1.0], [2.5, -1.0]];
        let tree = KdTree::<[f32; 2], f32, 2>::new(&pts).unwrap();
        let (hit, d2) = tree.nearest([1.1_f32, 0.9_f32], 1.0_f32).unwrap();
        assert_eq!(hit.map(f32::to_bits), [1.0_f32, 1.0_f32].map(f32::to_bits));
        assert!((d2 - 0.02_f32).abs() < 1e-5);
        assert!(tree.nearest([100.0_f32, 100.0_f32], 1.0_f32).is_none());
        assert!(KdTree::<[f32; 2], f32, 2>::new(&[[f32::NAN, 0.0]]).is_none());
        // Large finite f32 coords must not overflow f32 dist_sq during k-d accumulation.
        let big = [[0.0_f32, 0.0], [1e20_f32, 0.0]];
        let big_tree = KdTree::<[f32; 2], f32, 2>::new(&big).unwrap();
        let (big_hit, _) = big_tree.nearest([1e20_f32, 0.0], 1.0_f32).unwrap();
        assert_eq!(big_hit.map(f32::to_bits), [1e20_f32, 0.0].map(f32::to_bits));
    }
}
