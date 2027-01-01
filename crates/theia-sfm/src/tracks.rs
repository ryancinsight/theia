//! Deterministic conflict-free multiview feature tracks (migrated from `ritk-spatial::tracks`).
//!
//! Orders edges by 3-cycle support, reciprocal best-match status, bidirectional
//! observation status, descriptor distance, and canonical endpoint IDs, then merges
//! through a view-conflict-free disjoint-set union.

use std::cmp::Reverse;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Node {
    view: usize,
    key: usize,
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    u: usize,
    v: usize,
    distance: u32,
    is_bidirectional: bool,
    is_mutual_best: bool,
    cycle_support: u32,
    mutual_cycle_support: u32,
}

/// Returns `true` iff two strictly ascending slices share no element.
#[inline]
fn sorted_disjoint(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
            core::cmp::Ordering::Equal => return false,
        }
    }
    true
}

/// Merge two strictly ascending disjoint slices into a strictly ascending vector.
fn merge_sorted_disjoint(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] < b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

struct TrackDsu {
    parent: Vec<usize>,
    rank: Vec<u8>,
    views: Vec<Vec<usize>>,
}

impl TrackDsu {
    fn new(nodes: &[Node]) -> Self {
        let n = nodes.len();
        let views = nodes.iter().map(|node| vec![node.view]).collect();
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
        if !sorted_disjoint(&self.views[ra], &self.views[rb]) {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            core::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        if self.rank[ra] == self.rank[rb] {
            self.rank[ra] += 1;
        }
        let va = core::mem::take(&mut self.views[ra]);
        let vb = core::mem::take(&mut self.views[rb]);
        self.views[ra] = merge_sorted_disjoint(&va, &vb);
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
    let mut raw: Vec<(Node, Node, u32, bool)> = Vec::with_capacity(matches.len());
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
        if na < nb {
            raw.push((na, nb, dist, true));
        } else {
            raw.push((nb, na, dist, false));
        }
    }
    if raw.is_empty() {
        return Vec::new();
    }
    raw.sort_unstable_by_key(|&(lo, hi, _, _)| (lo, hi));

    // Coalesce duplicate undirected pairs into unique edges and collect unique nodes.
    let mut unique_pairs: Vec<(Node, Node, u32, bool)> = Vec::with_capacity(raw.len());
    let mut nodes: Vec<Node> = Vec::with_capacity(raw.len());
    let mut idx = 0usize;
    while idx < raw.len() {
        let (lo, hi, mut dist, fwd0) = raw[idx];
        let mut has_fwd = fwd0;
        let mut has_rev = !fwd0;
        idx += 1;
        while idx < raw.len() && raw[idx].0 == lo && raw[idx].1 == hi {
            dist = dist.min(raw[idx].2);
            has_fwd |= raw[idx].3;
            has_rev |= !raw[idx].3;
            idx += 1;
        }
        unique_pairs.push((lo, hi, dist, has_fwd && has_rev));
        nodes.push(lo);
        nodes.push(hi);
    }
    drop(raw);

    nodes.sort_unstable();
    nodes.dedup();
    let n_nodes = nodes.len();

    let mut edges: Vec<Edge> = unique_pairs
        .into_iter()
        .filter_map(|(lo, hi, distance, is_bidirectional)| {
            let u = nodes.binary_search(&lo).ok()?;
            let v = nodes.binary_search(&hi).ok()?;
            Some(Edge {
                u,
                v,
                distance,
                is_bidirectional,
                is_mutual_best: false,
                cycle_support: 0,
                mutual_cycle_support: 0,
            })
        })
        .collect();

    // Mark mutual-best within each `(node, other_view)` using a flat sorted array.
    let mut directed: Vec<(usize, usize, u32, usize)> = Vec::with_capacity(edges.len() * 2);
    for (ei, e) in edges.iter().enumerate() {
        directed.push((e.u, nodes[e.v].view, e.distance, ei));
        directed.push((e.v, nodes[e.u].view, e.distance, ei));
    }
    directed.sort_unstable_by_key(|&(n, ov, d, ei)| (n, ov, d, ei));
    let mut best_votes = vec![0u8; edges.len()];
    let mut di = 0usize;
    while di < directed.len() {
        let (n, ov, _, best_ei) = directed[di];
        best_votes[best_ei] += 1;
        di += 1;
        while di < directed.len() && directed[di].0 == n && directed[di].1 == ov {
            di += 1;
        }
    }
    drop(directed);
    for (ei, e) in edges.iter_mut().enumerate() {
        e.is_mutual_best = best_votes[ei] == 2;
    }
    drop(best_votes);

    // Build flat CSR adjacency list (each row sorted ascending by neighbor node ID)
    // and count 3-cycle (triangle) support via cache-local two-pointer intersection.
    let mut deg = vec![0usize; n_nodes];
    for e in &edges {
        deg[e.u] += 1;
        deg[e.v] += 1;
    }
    let mut adj_off = vec![0usize; n_nodes + 1];
    for i in 0..n_nodes {
        adj_off[i + 1] = adj_off[i] + deg[i];
    }
    let mut adj_cursor = adj_off[..n_nodes].to_vec();
    let mut adj_nbr = vec![(0usize, 0usize); edges.len() * 2];
    for (ei, e) in edges.iter().enumerate() {
        adj_nbr[adj_cursor[e.u]] = (e.v, ei);
        adj_cursor[e.u] += 1;
        adj_nbr[adj_cursor[e.v]] = (e.u, ei);
        adj_cursor[e.v] += 1;
    }
    for i in 0..n_nodes {
        adj_nbr[adj_off[i]..adj_off[i + 1]].sort_unstable_by_key(|&(nbr, _)| nbr);
    }

    let mut cycle = vec![0u32; edges.len()];
    let mut mcycle = vec![0u32; edges.len()];
    for (ei, e) in edges.iter().enumerate() {
        let sa = &adj_nbr[adj_off[e.u]..adj_off[e.u + 1]];
        let sb = &adj_nbr[adj_off[e.v]..adj_off[e.v + 1]];
        // Start both pointers at the first neighbor strictly greater than `e.v`.
        let mut ia = sa.partition_point(|&(w, _)| w <= e.v);
        let mut ib = sb.partition_point(|&(w, _)| w <= e.v);
        while ia < sa.len() && ib < sb.len() {
            match sa[ia].0.cmp(&sb[ib].0) {
                core::cmp::Ordering::Less => ia += 1,
                core::cmp::Ordering::Greater => ib += 1,
                core::cmp::Ordering::Equal => {
                    let e_aw = sa[ia].1;
                    let e_bw = sb[ib].1;
                    cycle[ei] += 1;
                    cycle[e_aw] += 1;
                    cycle[e_bw] += 1;
                    if e.is_mutual_best && edges[e_aw].is_mutual_best && edges[e_bw].is_mutual_best
                    {
                        mcycle[ei] += 1;
                        mcycle[e_aw] += 1;
                        mcycle[e_bw] += 1;
                    }
                    ia += 1;
                    ib += 1;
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
    let mut group_counts = vec![0usize; n_nodes];
    let mut roots = vec![0usize; n_nodes];
    for (id, slot) in roots.iter_mut().enumerate().take(n_nodes) {
        let r = dsu.find(id);
        *slot = r;
        group_counts[r] += 1;
    }
    let mut root_to_track = vec![usize::MAX; n_nodes];
    let mut tracks: Vec<Vec<(usize, usize)>> = Vec::new();
    for (r, &cnt) in group_counts.iter().enumerate() {
        if cnt >= req {
            root_to_track[r] = tracks.len();
            tracks.push(Vec::with_capacity(cnt));
        }
    }
    for (id, node) in nodes.iter().enumerate() {
        let ti = root_to_track[roots[id]];
        if ti != usize::MAX {
            tracks[ti].push((node.view, node.key));
        }
    }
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
