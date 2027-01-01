//! Deterministic conflict-free multiview feature tracks (migrated from `ritk-spatial::tracks`).
//!
//! Orders edges by 3-cycle support, reciprocal best-match status, bidirectional
//! observation status, descriptor distance, and canonical endpoint IDs, then merges
//! through a view-conflict-free disjoint-set union.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Node {
    view: usize,
    key: usize,
}

#[derive(Clone, Debug)]
struct Edge {
    u: usize,
    v: usize,
    distance: u32,
    is_bidirectional: bool,
    is_mutual_best: bool,
    cycle_support: u32,
    mutual_cycle_support: u32,
}

struct TrackDsu {
    parent: Vec<usize>,
    rank: Vec<u8>,
    views: Vec<BTreeSet<usize>>,
}

impl TrackDsu {
    fn new(nodes: &[Node]) -> Self {
        let n = nodes.len();
        let views = nodes
            .iter()
            .map(|node| {
                let mut set = BTreeSet::new();
                set.insert(node.view);
                set
            })
            .collect();
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
            views,
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn try_union(&mut self, a: usize, b: usize) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if !self.views[ra].is_disjoint(&self.views[rb]) {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            core::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        if self.rank[ra] == self.rank[rb] {
            self.rank[ra] += 1;
        }
        let other = core::mem::take(&mut self.views[rb]);
        self.views[ra].extend(other);
    }
}

/// Build deterministic, conflict-free multiview feature tracks from pairwise matches.
///
/// Each match tuple is `(view_a, key_a, view_b, key_b, distance)`.
/// Out-of-bounds indices and same-view matches are discarded. Every returned
/// track contains at most one keypoint per view, is sorted ascending by view
/// index, and has length at least `min_views.max(2)`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_tracks(
    view_sizes: &[usize],
    matches: &[(usize, usize, usize, usize, u32)],
    min_views: usize,
) -> Vec<Vec<(usize, usize)>> {
    let mut map: BTreeMap<(Node, Node), (u32, bool, bool)> = BTreeMap::new();
    for &(va, ka, vb, kb, dist) in matches {
        if va == vb
            || va >= view_sizes.len()
            || vb >= view_sizes.len()
            || ka >= view_sizes[va]
            || kb >= view_sizes[vb]
        {
            continue;
        }
        let na = Node { view: va, key: ka };
        let nb = Node { view: vb, key: kb };
        let (lo, hi, forward) = if na < nb {
            (na, nb, true)
        } else {
            (nb, na, false)
        };
        map.entry((lo, hi))
            .and_modify(|entry| {
                entry.0 = entry.0.min(dist);
                entry.1 |= forward;
                entry.2 |= !forward;
            })
            .or_insert((dist, forward, !forward));
    }
    if map.is_empty() {
        return Vec::new();
    }
    let mut node_set = BTreeSet::new();
    for &(lo, hi) in map.keys() {
        node_set.insert(lo);
        node_set.insert(hi);
    }
    let nodes: Vec<Node> = node_set.into_iter().collect();
    let node_id: BTreeMap<Node, usize> = nodes.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    let mut edges: Vec<Edge> = map
        .into_iter()
        .map(|((lo, hi), (distance, fwd, rev))| Edge {
            u: node_id[&lo],
            v: node_id[&hi],
            distance,
            is_bidirectional: fwd && rev,
            is_mutual_best: false,
            cycle_support: 0,
            mutual_cycle_support: 0,
        })
        .collect();

    // Mark mutual-best within each (node, other_view).
    let mut best_for: BTreeMap<(usize, usize), (u32, usize)> = BTreeMap::new();
    for (ei, e) in edges.iter().enumerate() {
        let vu = nodes[e.u].view;
        let vv = nodes[e.v].view;
        best_for
            .entry((e.u, vv))
            .and_modify(|cur| {
                if e.distance < cur.0 {
                    *cur = (e.distance, ei);
                }
            })
            .or_insert((e.distance, ei));
        best_for
            .entry((e.v, vu))
            .and_modify(|cur| {
                if e.distance < cur.0 {
                    *cur = (e.distance, ei);
                }
            })
            .or_insert((e.distance, ei));
    }
    for (ei, e) in edges.iter_mut().enumerate() {
        let vu = nodes[e.u].view;
        let vv = nodes[e.v].view;
        let bu = best_for.get(&(e.u, vv)).is_some_and(|&(_, id)| id == ei);
        let bv = best_for.get(&(e.v, vu)).is_some_and(|&(_, id)| id == ei);
        e.is_mutual_best = bu && bv;
    }

    // Count 3-cycle (triangle) support.
    let mut adj: Vec<BTreeMap<usize, usize>> = vec![BTreeMap::new(); nodes.len()];
    for (ei, e) in edges.iter().enumerate() {
        adj[e.u].insert(e.v, ei);
        adj[e.v].insert(e.u, ei);
    }
    let mut cycle = vec![0u32; edges.len()];
    let mut mcycle = vec![0u32; edges.len()];
    for (ei, e) in edges.iter().enumerate() {
        let (a, b) = if adj[e.u].len() <= adj[e.v].len() {
            (e.u, e.v)
        } else {
            (e.v, e.u)
        };
        for (&w, &e_aw) in &adj[a] {
            if w <= e.v {
                continue;
            }
            if let Some(&e_bw) = adj[b].get(&w) {
                cycle[ei] += 1;
                cycle[e_aw] += 1;
                cycle[e_bw] += 1;
                if e.is_mutual_best && edges[e_aw].is_mutual_best && edges[e_bw].is_mutual_best {
                    mcycle[ei] += 1;
                    mcycle[e_aw] += 1;
                    mcycle[e_bw] += 1;
                }
            }
        }
    }
    for (i, e) in edges.iter_mut().enumerate() {
        e.cycle_support = cycle[i];
        e.mutual_cycle_support = mcycle[i];
    }

    edges.sort_unstable_by_key(|e| {
        (
            Reverse(e.cycle_support),
            Reverse(e.mutual_cycle_support),
            Reverse(e.is_mutual_best),
            Reverse(e.is_bidirectional),
            e.distance,
            e.u,
            e.v,
        )
    });

    let mut dsu = TrackDsu::new(&nodes);
    for e in &edges {
        dsu.try_union(e.u, e.v);
    }

    let req = min_views.max(2);
    let mut groups: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (id, node) in nodes.iter().enumerate() {
        let root = dsu.find(id);
        groups.entry(root).or_default().push((node.view, node.key));
    }
    let mut tracks: Vec<Vec<(usize, usize)>> =
        groups.into_values().filter(|t| t.len() >= req).collect();
    tracks.sort_unstable();
    tracks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_conflict_free_triangle_supported_track() {
        let sizes = [5, 5, 5];
        let matches = [
            (0, 1, 1, 2, 10),
            (1, 2, 2, 3, 12),
            (0, 1, 2, 3, 14),
            (0, 1, 1, 4, 15), // conflicts with view 1 key 2 (stronger triangle)
            (1, 4, 1, 2, 1),  // same-view ignored
        ];
        let tracks = build_tracks(&sizes, &matches, 3);
        assert_eq!(tracks, vec![vec![(0, 1), (1, 2), (2, 3)]]);
    }
}
