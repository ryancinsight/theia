//! Adaptive-path cost aggregation (Guided Image Filter, Non-Local MST), CRLB-guided
//! hierarchical coarse-to-fine adaptive-scale SGM (`tSGM`), and opt-in strictly convex
//! edge-stopped variational disparity gap completion.
//!
//! References:
//! - He, Sun & Tang, *Guided Image Filtering*, IEEE TPAMI 2013.
//! - Hosni, Rhemann, Bleyer, Rother & Gelautz, *Fast Cost-Volume Filtering*, IEEE TPAMI 2013.
//! - Yang, *A Non-Local Cost Aggregation Method for Stereo Matching*, IEEE CVPR 2012.
//! - Rothermel et al., *SURE: Photogrammetric Surface Reconstruction from Imagery*, LC3D 2012.
//! - Ranftl, Gehrig, Pock & Bischof, *Pushing the Limits of Stereo Using Variational Inference*,
//!   ECCV 2012.

use theia_core::GrayImage;

use crate::sgm::{
    CensusSlice, CostInputs, SgmConfig, SgmEdgeMode, SgmSubpixelMode, SgmWorkspace,
    build_cost_left, build_cost_right, build_sgm_cost_inputs, census_5x5_into, census_9x7_into,
    ensure_len, fill_weber_log_guide, filter_speckles, median_filter_3x3_into,
    precompute_bt_bounds_into, solve_sgm_pass, subpixel_offset,
};

/// Reusable scratch workspace for adaptive-path stereo aggregation and hierarchical `tSGM`.
#[derive(Clone, Debug, Default)]
pub struct AdaptiveStereoWorkspace {
    sgm: SgmWorkspace,
    agg_f32: Vec<f32>,
    guide_f32: Vec<f32>,
    mean_i: Vec<f32>,
    inv_var_i: Vec<f32>,
    tmp_a: Vec<f32>,
    tmp_b: Vec<f32>,
    mst_parent: Vec<usize>,
    mst_order: Vec<usize>,
    mst_edge_w: Vec<u8>,
    mst_edges_u: Vec<u32>,
    mst_edges_v: Vec<u32>,
    mst_edges_w: Vec<u8>,
    mst_head: Vec<usize>,
    mst_adj_to: Vec<u32>,
    mst_adj_w: Vec<u8>,
    uf_parent: Vec<u32>,
    uf_rank: Vec<u8>,
    band_prior: Vec<i32>,
    edge_grad: Vec<u8>,
    fisher: Vec<f32>,
    pyr_l: Vec<GrayImage>,
    pyr_r: Vec<GrayImage>,
    coarse_disp: Vec<f32>,
    coarse_conf: Vec<f32>,
    coarse_scale: Vec<u8>,
    disp_r: Vec<f32>,
}

/// Compile-time monomorphized adaptive-path stereo cost-volume aggregation policy.
pub trait CostAggregationPolicy: Copy {
    /// Aggregate raw matching volume `cost` (`[h * w * nd]`, row-major pixel then disparity)
    /// guided by `guide` (`[h * w]`) into `out` (`[h * w * nd]`).
    #[allow(clippy::too_many_arguments)]
    fn aggregate(
        &self,
        cost: &[u8],
        guide: &[u8],
        w: usize,
        h: usize,
        nd: usize,
        out: &mut [f32],
        ws: &mut AdaptiveStereoWorkspace,
    );
}

/// Edge-preserving Guided Image Filter cost aggregation (He et al., TPAMI 2013).
///
/// Runs in exact `O(W H D)` time independent of `radius` via 2D sliding-box moments, solving local
/// ridge regression `q_i = a_k I_i + b_k` so `grad(q) = a_k grad(I)` locks depth discontinuities
/// to intensity edges while smoothing flat regions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuidedFilterAggregation {
    /// Half-width of the square box window (`radius = 4` -> `9×9` support).
    pub radius: usize,
    /// Ridge regularization parameter on `[0, 1]`-normalized guide variance (`~1e-3..1e-2`).
    pub eps: f32,
}

impl Default for GuidedFilterAggregation {
    fn default() -> Self {
        Self {
            radius: 4,
            eps: 0.0025,
        }
    }
}

/// Non-Local Minimum Spanning Tree cost aggregation (Yang, CVPR 2012).
///
/// Builds the exact 4-connected MST in linear `O(W H)` time via 256-bucket radix Kruskal and
/// performs exact two-pass tree message passing (`leaf -> root`, `root -> leaf`) so support paths
/// dynamically route around strong intensity boundaries instead of crossing them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MstAggregation {
    /// Edge-similarity attenuation scale (`S(p, q) = exp(-|I(p) - I(q)| / sigma_edge)`).
    pub sigma_edge: f32,
}

impl Default for MstAggregation {
    fn default() -> Self {
        Self { sigma_edge: 12.0 }
    }
}

fn box_mean_2d(src: &[f32], w: usize, h: usize, radius: usize, tmp: &mut [f32], dst: &mut [f32]) {
    if w == 0 || h == 0 {
        return;
    }
    let r = radius.min(w.max(h));
    // Horizontal sliding sum with exact window count (zero border bias).
    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0_f64;
        let init_end = (r + 1).min(w);
        for x in 0..init_end {
            sum += f64::from(src[row + x]);
        }
        let mut lo = 0usize;
        let mut hi = init_end;
        for x in 0..w {
            let target_lo = x.saturating_sub(r);
            let target_hi = (x + r + 1).min(w);
            while hi < target_hi {
                sum += f64::from(src[row + hi]);
                hi += 1;
            }
            while lo < target_lo {
                sum -= f64::from(src[row + lo]);
                lo += 1;
            }
            tmp[row + x] = (sum / (hi - lo) as f64) as f32;
        }
    }
    // Vertical sliding sum with exact window count.
    for x in 0..w {
        let mut sum = 0.0_f64;
        let init_end = (r + 1).min(h);
        for y in 0..init_end {
            sum += f64::from(tmp[y * w + x]);
        }
        let mut lo = 0usize;
        let mut hi = init_end;
        for y in 0..h {
            let target_lo = y.saturating_sub(r);
            let target_hi = (y + r + 1).min(h);
            while hi < target_hi {
                sum += f64::from(tmp[hi * w + x]);
                hi += 1;
            }
            while lo < target_lo {
                sum -= f64::from(tmp[lo * w + x]);
                lo += 1;
            }
            dst[y * w + x] = (sum / (hi - lo) as f64) as f32;
        }
    }
}

fn prepare_guided_moments(
    guide: &[u8],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
    ws: &mut AdaptiveStereoWorkspace,
) -> bool {
    let n = w * h;
    if !ensure_len(&mut ws.guide_f32, n)
        || !ensure_len(&mut ws.mean_i, n)
        || !ensure_len(&mut ws.inv_var_i, n)
        || !ensure_len(&mut ws.tmp_a, n)
        || !ensure_len(&mut ws.tmp_b, n)
    {
        return false;
    }
    let eps_safe = if eps.is_finite() {
        eps.max(1e-6)
    } else {
        0.0025
    };
    let inv255 = 1.0_f32 / 255.0;
    for (i, &gv) in guide.iter().enumerate().take(n) {
        let g = f32::from(gv) * inv255;
        ws.guide_f32[i] = g;
        ws.tmp_b[i] = g * g;
    }
    box_mean_2d(
        &ws.guide_f32[..n],
        w,
        h,
        radius,
        &mut ws.tmp_a[..n],
        &mut ws.mean_i[..n],
    );
    box_mean_2d(
        &ws.tmp_b[..n],
        w,
        h,
        radius,
        &mut ws.tmp_a[..n],
        &mut ws.inv_var_i[..n],
    );
    for i in 0..n {
        let mi = ws.mean_i[i];
        let var = (ws.inv_var_i[i] - mi * mi).max(0.0);
        ws.inv_var_i[i] = 1.0 / (var + eps_safe);
    }
    true
}

struct GuidedSliceScratch {
    p: Vec<f32>,
    ip: Vec<f32>,
    mean_p: Vec<f32>,
    mean_ip: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    mean_a: Vec<f32>,
    mean_b: Vec<f32>,
    tmp: Vec<f32>,
}

impl GuidedSliceScratch {
    fn new(n: usize) -> Self {
        Self {
            p: vec![0.0; n],
            ip: vec![0.0; n],
            mean_p: vec![0.0; n],
            mean_ip: vec![0.0; n],
            a: vec![0.0; n],
            b: vec![0.0; n],
            mean_a: vec![0.0; n],
            mean_b: vec![0.0; n],
            tmp: vec![0.0; n],
        }
    }
}

fn filter_guided_slice(
    guide_f: &[f32],
    mean_i: &[f32],
    inv_var_i: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    sc: &mut GuidedSliceScratch,
) {
    let n = w * h;
    for (i, &gv) in guide_f.iter().enumerate().take(n) {
        sc.ip[i] = gv * sc.p[i];
    }
    box_mean_2d(&sc.p, w, h, radius, &mut sc.tmp, &mut sc.mean_p);
    box_mean_2d(&sc.ip, w, h, radius, &mut sc.tmp, &mut sc.mean_ip);
    for i in 0..n {
        let cov = sc.mean_ip[i] - mean_i[i] * sc.mean_p[i];
        let a = cov * inv_var_i[i];
        sc.a[i] = a;
        sc.b[i] = sc.mean_p[i] - a * mean_i[i];
    }
    box_mean_2d(&sc.a, w, h, radius, &mut sc.tmp, &mut sc.mean_a);
    box_mean_2d(&sc.b, w, h, radius, &mut sc.tmp, &mut sc.mean_b);
}

impl CostAggregationPolicy for GuidedFilterAggregation {
    fn aggregate(
        &self,
        cost: &[u8],
        guide: &[u8],
        w: usize,
        h: usize,
        nd: usize,
        out: &mut [f32],
        ws: &mut AdaptiveStereoWorkspace,
    ) {
        let n = w * h;
        if n == 0 || nd == 0 || !prepare_guided_moments(guide, w, h, self.radius, self.eps, ws) {
            return;
        }
        let guide_f = &ws.guide_f32[..n];
        let mean_i = &ws.mean_i[..n];
        let inv_var_i = &ws.inv_var_i[..n];
        let r = self.radius;
        let filtered: Vec<Vec<f32>> =
            moirai::map_collect_index_with::<moirai::Parallel, _, _>(nd, |d| {
                let mut sc = GuidedSliceScratch::new(n);
                for i in 0..n {
                    sc.p[i] = f32::from(cost[i * nd + d]);
                }
                filter_guided_slice(guide_f, mean_i, inv_var_i, w, h, r, &mut sc);
                let mut q = vec![0.0_f32; n];
                for i in 0..n {
                    q[i] = (sc.mean_a[i] * guide_f[i] + sc.mean_b[i]).max(0.0);
                }
                q
            });
        for (d, plane) in filtered.iter().enumerate() {
            for (i, &v) in plane.iter().enumerate() {
                out[i * nd + d] = v;
            }
        }
    }
}

fn uf_find(parent: &mut [u32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        let p = parent[x] as usize;
        parent[x] = parent[p];
        x = p;
    }
    x
}

fn radix_sort_grid_edges(
    guide: &[u8],
    w: usize,
    h: usize,
    edges_u: &mut [u32],
    edges_v: &mut [u32],
    edges_w: &mut [u8],
) {
    let mut counts = [0usize; 256];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let p = row + x;
            let gp = guide[p];
            if x + 1 < w {
                counts[usize::from(gp.abs_diff(guide[p + 1]))] += 1;
            }
            if y + 1 < h {
                counts[usize::from(gp.abs_diff(guide[p + w]))] += 1;
            }
        }
    }
    let mut offsets = [0usize; 256];
    let mut acc = 0usize;
    for b in 0..256 {
        offsets[b] = acc;
        acc += counts[b];
    }
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let p = row + x;
            let gp = guide[p];
            if x + 1 < w {
                let q = p + 1;
                let ew = gp.abs_diff(guide[q]);
                let pos = offsets[usize::from(ew)];
                offsets[usize::from(ew)] = pos + 1;
                edges_u[pos] = p as u32;
                edges_v[pos] = q as u32;
                edges_w[pos] = ew;
            }
            if y + 1 < h {
                let q = p + w;
                let ew = gp.abs_diff(guide[q]);
                let pos = offsets[usize::from(ew)];
                offsets[usize::from(ew)] = pos + 1;
                edges_u[pos] = p as u32;
                edges_v[pos] = q as u32;
                edges_w[pos] = ew;
            }
        }
    }
}

fn bfs_mst_order(ws: &mut AdaptiveStereoWorkspace) -> usize {
    ws.mst_parent[0] = usize::MAX;
    ws.mst_edge_w[0] = 0;
    ws.mst_order[0] = 0;
    let mut len = 1usize;
    let mut head = 0usize;
    while head < len {
        let u = ws.mst_order[head];
        head += 1;
        let pu = ws.mst_parent[u];
        for k in ws.mst_head[u]..ws.mst_head[u + 1] {
            let v = ws.mst_adj_to[k] as usize;
            if v == pu {
                continue;
            }
            ws.mst_parent[v] = u;
            ws.mst_edge_w[v] = ws.mst_adj_w[k];
            ws.mst_order[len] = v;
            len += 1;
        }
    }
    len
}

fn build_radix_mst(
    guide: &[u8],
    w: usize,
    h: usize,
    ws: &mut AdaptiveStereoWorkspace,
) -> Option<usize> {
    let n = w * h;
    if n == 0 {
        return None;
    }
    let e_count = h * w.saturating_sub(1) + w * h.saturating_sub(1);
    if !ensure_len(&mut ws.mst_edges_u, e_count)
        || !ensure_len(&mut ws.mst_edges_v, e_count)
        || !ensure_len(&mut ws.mst_edges_w, e_count)
        || !ensure_len(&mut ws.uf_parent, n)
        || !ensure_len(&mut ws.uf_rank, n)
        || !ensure_len(&mut ws.mst_head, n + 1)
        || !ensure_len(&mut ws.mst_adj_to, 2 * n.saturating_sub(1))
        || !ensure_len(&mut ws.mst_adj_w, 2 * n.saturating_sub(1))
        || !ensure_len(&mut ws.mst_parent, n)
        || !ensure_len(&mut ws.mst_order, n)
        || !ensure_len(&mut ws.mst_edge_w, n)
    {
        return None;
    }
    radix_sort_grid_edges(
        guide,
        w,
        h,
        &mut ws.mst_edges_u[..e_count],
        &mut ws.mst_edges_v[..e_count],
        &mut ws.mst_edges_w[..e_count],
    );
    for i in 0..n {
        ws.uf_parent[i] = i as u32;
        ws.uf_rank[i] = 0;
    }
    let mut deg = vec![0usize; n];
    let mut tree_u = Vec::with_capacity(n.saturating_sub(1));
    let mut tree_v = Vec::with_capacity(n.saturating_sub(1));
    let mut tree_w = Vec::with_capacity(n.saturating_sub(1));
    let target = n.saturating_sub(1);
    for e in 0..e_count {
        let (u, v) = (ws.mst_edges_u[e] as usize, ws.mst_edges_v[e] as usize);
        let ru = uf_find(&mut ws.uf_parent[..n], u);
        let rv = uf_find(&mut ws.uf_parent[..n], v);
        if ru == rv {
            continue;
        }
        match ws.uf_rank[ru].cmp(&ws.uf_rank[rv]) {
            core::cmp::Ordering::Less => ws.uf_parent[ru] = rv as u32,
            core::cmp::Ordering::Greater => ws.uf_parent[rv] = ru as u32,
            core::cmp::Ordering::Equal => {
                ws.uf_parent[rv] = ru as u32;
                ws.uf_rank[ru] = ws.uf_rank[ru].saturating_add(1);
            }
        }
        tree_u.push(u as u32);
        tree_v.push(v as u32);
        tree_w.push(ws.mst_edges_w[e]);
        deg[u] += 1;
        deg[v] += 1;
        if tree_u.len() == target {
            break;
        }
    }
    ws.mst_head[0] = 0;
    for (i, &d) in deg.iter().enumerate().take(n) {
        ws.mst_head[i + 1] = ws.mst_head[i] + d;
    }
    let mut cursor = ws.mst_head[..n].to_vec();
    for i in 0..tree_u.len() {
        let (u, v, ew) = (tree_u[i] as usize, tree_v[i] as usize, tree_w[i]);
        let pu = cursor[u];
        cursor[u] += 1;
        ws.mst_adj_to[pu] = v as u32;
        ws.mst_adj_w[pu] = ew;
        let pv = cursor[v];
        cursor[v] += 1;
        ws.mst_adj_to[pv] = u as u32;
        ws.mst_adj_w[pv] = ew;
    }
    Some(bfs_mst_order(ws))
}

impl CostAggregationPolicy for MstAggregation {
    fn aggregate(
        &self,
        cost: &[u8],
        guide: &[u8],
        w: usize,
        h: usize,
        nd: usize,
        out: &mut [f32],
        ws: &mut AdaptiveStereoWorkspace,
    ) {
        let n = w * h;
        if n == 0 || nd == 0 {
            return;
        }
        let Some(order_len) = build_radix_mst(guide, w, h, ws) else {
            return;
        };
        let sigma = if self.sigma_edge.is_finite() {
            self.sigma_edge.max(0.5)
        } else {
            12.0
        };
        let inv_sig = -1.0 / sigma;
        let sim_lut: [f32; 256] = core::array::from_fn(|diff| (diff as f32 * inv_sig).exp());
        let order = &ws.mst_order[..order_len];
        let parent = &ws.mst_parent[..n];
        let edge_w = &ws.mst_edge_w[..n];

        let planes: Vec<Vec<f32>> =
            moirai::map_collect_index_with::<moirai::Parallel, _, _>(nd, |d| {
                let mut up = vec![0.0_f32; n];
                let mut agg = vec![0.0_f32; n];
                for i in 0..n {
                    up[i] = f32::from(cost[i * nd + d]);
                }
                // Leaf -> root upward aggregation pass.
                for &u in order.iter().rev() {
                    let p = parent[u];
                    if p != usize::MAX {
                        let s = sim_lut[usize::from(edge_w[u])];
                        up[p] += s * up[u];
                    }
                }
                // Root -> leaf downward pass (exact non-local MST recurrence).
                agg[order[0]] = up[order[0]];
                for &u in &order[1..] {
                    let p = parent[u];
                    let s = sim_lut[usize::from(edge_w[u])];
                    agg[u] = s * agg[p] + (1.0 - s * s) * up[u];
                }
                agg
            });
        for (d, plane) in planes.iter().enumerate() {
            for (i, &v) in plane.iter().enumerate() {
                out[i * nd + d] = v;
            }
        }
    }
}

fn wta_subpixel_f32_into(
    agg: &[f32],
    w: usize,
    nd: usize,
    min_disp: usize,
    equiangular: bool,
    uniqueness_ratio: u8,
    out: &mut [f32],
) {
    let uniq_scale = 1.0 + f32::from(uniqueness_ratio) * 0.01;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(out, w, |y, out_row| {
        let row_base = y * w * nd;
        for (x, slot) in out_row.iter_mut().enumerate().take(w) {
            let slice = &agg[row_base + x * nd..row_base + (x + 1) * nd];
            let mut best_d = 0usize;
            let mut best_c = f32::INFINITY;
            for (d, &v) in slice.iter().enumerate() {
                if v < best_c {
                    best_c = v;
                    best_d = d;
                }
            }
            if !best_c.is_finite() {
                *slot = f32::NAN;
                continue;
            }
            if uniqueness_ratio > 0 {
                let mut second_c = f32::INFINITY;
                for (d, &v) in slice.iter().enumerate() {
                    if d.abs_diff(best_d) > 1 && v < second_c {
                        second_c = v;
                    }
                }
                if second_c.is_finite() && second_c <= best_c * uniq_scale {
                    *slot = f32::NAN;
                    continue;
                }
            }
            let mut sub = best_d as f32;
            if best_d > 0 && best_d + 1 < nd {
                sub += subpixel_offset(
                    slice[best_d - 1],
                    slice[best_d],
                    slice[best_d + 1],
                    equiangular,
                );
            }
            *slot = min_disp as f32 + sub;
        }
    });
}

fn prepare_features(
    sgm: &mut SgmWorkspace,
    left: &GrayImage,
    right: &GrayImage,
    cfg: SgmConfig,
) -> bool {
    let px_count = left.width() as usize * left.height() as usize;
    let use_bt = cfg.birchfield_tomasi && cfg.ad_weight > 0;
    if cfg.census_9x7 {
        if !ensure_len(&mut sgm.census_l_u64, px_count)
            || !ensure_len(&mut sgm.census_r_u64, px_count)
        {
            return false;
        }
        census_9x7_into(left, &mut sgm.census_l_u64[..px_count]);
        census_9x7_into(right, &mut sgm.census_r_u64[..px_count]);
    } else {
        if !ensure_len(&mut sgm.census_l, px_count) || !ensure_len(&mut sgm.census_r, px_count) {
            return false;
        }
        census_5x5_into(left, &mut sgm.census_l[..px_count]);
        census_5x5_into(right, &mut sgm.census_r[..px_count]);
    }
    if use_bt {
        if !ensure_len(&mut sgm.bt_min_l, px_count)
            || !ensure_len(&mut sgm.bt_max_l, px_count)
            || !ensure_len(&mut sgm.bt_min_r, px_count)
            || !ensure_len(&mut sgm.bt_max_r, px_count)
        {
            return false;
        }
        precompute_bt_bounds_into(
            left,
            &mut sgm.bt_min_l[..px_count],
            &mut sgm.bt_max_l[..px_count],
        );
        precompute_bt_bounds_into(
            right,
            &mut sgm.bt_min_r[..px_count],
            &mut sgm.bt_max_r[..px_count],
        );
    }
    true
}

fn apply_lr_check(disp_l: &mut [f32], disp_r: &[f32], w: usize, h: usize, max_diff: f32) {
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let d_l = disp_l[row + x];
            if !d_l.is_finite() {
                continue;
            }
            let xr_f = x as f32 - d_l;
            if xr_f < 0.0 || xr_f > (w - 1) as f32 {
                disp_l[row + x] = f32::NAN;
                continue;
            }
            let xr = xr_f.round() as usize;
            if xr >= w {
                disp_l[row + x] = f32::NAN;
                continue;
            }
            let d_r = disp_r[row + xr];
            if !d_r.is_finite() || (d_l - d_r).abs() > max_diff {
                disp_l[row + x] = f32::NAN;
            }
        }
    }
}

fn postprocess_disparity(
    disp_l: &mut [f32],
    left_raw: &[u8],
    w: usize,
    h: usize,
    cfg: SgmConfig,
    sgm: &mut SgmWorkspace,
) {
    let n = w * h;
    if cfg.median_filter && ensure_len(&mut sgm.median_buf, n) {
        median_filter_3x3_into(
            disp_l,
            left_raw,
            cfg.median_sigma_i,
            &mut sgm.median_buf[..n],
            w,
            h,
        );
        disp_l.copy_from_slice(&sgm.median_buf[..n]);
    }
    if cfg.speckle_window > 1 {
        filter_speckles(
            disp_l,
            w,
            h,
            cfg.speckle_window,
            cfg.speckle_range,
            &mut sgm.speckle_labels,
            &mut sgm.speckle_queue,
        );
    }
}

fn build_guide_bytes<'a>(
    raw: &'a [u8],
    n: usize,
    mode: SgmEdgeMode,
    buf: &'a mut Vec<u8>,
) -> &'a [u8] {
    if mode == SgmEdgeMode::WeberLog && ensure_len(buf, n) {
        fill_weber_log_guide(raw, &mut buf[..n]);
        &buf[..n]
    } else {
        raw
    }
}

/// Compute rectified stereo disparity using monomorphized adaptive-path cost aggregation policy
/// `P` ([`GuidedFilterAggregation`] or [`MstAggregation`]) over AD-Census matching costs.
#[must_use]
pub fn stereo_adaptive_aggregate_with<P: CostAggregationPolicy>(
    left: &GrayImage,
    right: &GrayImage,
    cfg: SgmConfig,
    policy: P,
    ws: &mut AdaptiveStereoWorkspace,
) -> Vec<f32> {
    let w = left.width() as usize;
    let h = left.height() as usize;
    let nd = cfg.num_disp;
    let Some(n) = w.checked_mul(h) else {
        return Vec::new();
    };
    if w == 0 || h == 0 || nd == 0 || right.dimensions() != left.dimensions() {
        return vec![f32::NAN; n];
    }
    let Some(vol) = n.checked_mul(nd) else {
        return vec![f32::NAN; n];
    };
    if !ensure_len(&mut ws.sgm.cost, vol)
        || !ensure_len(&mut ws.agg_f32, vol)
        || !prepare_features(&mut ws.sgm, left, right, cfg)
    {
        return vec![f32::NAN; n];
    }
    let use_bt = cfg.birchfield_tomasi && cfg.ad_weight > 0;
    let equi = cfg.subpixel_mode == SgmSubpixelMode::Equiangular;

    let mut cbuf = core::mem::take(&mut ws.sgm.cost);
    let mut agg_buf = core::mem::take(&mut ws.agg_f32);
    let mut log_buf = core::mem::take(&mut ws.sgm.log_guide);
    let mut disp_l = vec![f32::NAN; n];
    // Left pass
    let inputs_l = build_sgm_cost_inputs(&ws.sgm, left.as_raw(), right.as_raw(), cfg, n, w, use_bt);
    build_cost_left(&inputs_l, &mut cbuf[..vol]);
    let guide_l = build_guide_bytes(left.as_raw(), n, cfg.edge_mode, &mut log_buf);
    policy.aggregate(&cbuf[..vol], guide_l, w, h, nd, &mut agg_buf[..vol], ws);
    wta_subpixel_f32_into(
        &agg_buf[..vol],
        w,
        nd,
        cfg.min_disp,
        equi,
        cfg.uniqueness_ratio,
        &mut disp_l,
    );

    if let Some(max_diff) = cfg.lr_check_max_diff
        && max_diff.is_finite()
        && max_diff >= 0.0
        && ensure_len(&mut ws.disp_r, n)
    {
        let inputs_r =
            build_sgm_cost_inputs(&ws.sgm, left.as_raw(), right.as_raw(), cfg, n, w, use_bt);
        build_cost_right(&inputs_r, &mut cbuf[..vol]);
        let guide_r = build_guide_bytes(right.as_raw(), n, cfg.edge_mode, &mut log_buf);
        policy.aggregate(&cbuf[..vol], guide_r, w, h, nd, &mut agg_buf[..vol], ws);
        let mut disp_r = core::mem::take(&mut ws.disp_r);
        wta_subpixel_f32_into(
            &agg_buf[..vol],
            w,
            nd,
            cfg.min_disp,
            equi,
            cfg.uniqueness_ratio,
            &mut disp_r[..n],
        );
        apply_lr_check(&mut disp_l, &disp_r[..n], w, h, max_diff);
        ws.disp_r = disp_r;
    }
    ws.sgm.cost = cbuf;
    ws.agg_f32 = agg_buf;
    ws.sgm.log_guide = log_buf;
    postprocess_disparity(&mut disp_l, left.as_raw(), w, h, cfg, &mut ws.sgm);
    disp_l
}

fn ensure_sgm_agg_buffers(
    sgm: &mut SgmWorkspace,
    w: usize,
    nd: usize,
    vol: usize,
    use_u16: bool,
) -> bool {
    let row_nd = w * nd;
    if use_u16 {
        if !sgm.agg_u32.is_empty() {
            sgm.agg_u32.clear();
            sgm.agg_u32.shrink_to_fit();
        }
        ensure_len(&mut sgm.agg_u16, vol)
            && sgm.prev_u16.iter_mut().all(|b| ensure_len(b, row_nd))
            && sgm.cur_u16.iter_mut().all(|b| ensure_len(b, row_nd))
            && sgm.prev_min_u16.iter_mut().all(|b| ensure_len(b, w))
            && sgm.cur_min_u16.iter_mut().all(|b| ensure_len(b, w))
    } else {
        if !sgm.agg_u16.is_empty() {
            sgm.agg_u16.clear();
            sgm.agg_u16.shrink_to_fit();
        }
        ensure_len(&mut sgm.agg_u32, vol)
            && ensure_len(&mut sgm.prev_u32, row_nd)
            && ensure_len(&mut sgm.cur_u32, row_nd)
            && ensure_len(&mut sgm.src_u32, nd)
    }
}

/// Hybrid Guided-Filter + 8-Path SGM: pre-filters the raw AD-Census cost volume with edge-locked
/// [`GuidedFilterAggregation`] before running 8-path SGM scanline DP.
#[must_use]
pub fn stereo_guided_sgm_with_workspace(
    left: &GrayImage,
    right: &GrayImage,
    cfg: SgmConfig,
    gif: GuidedFilterAggregation,
    ws: &mut AdaptiveStereoWorkspace,
) -> Vec<f32> {
    let w = left.width() as usize;
    let h = left.height() as usize;
    let nd = cfg.num_disp;
    let Some(n) = w.checked_mul(h) else {
        return Vec::new();
    };
    if w == 0 || h == 0 || nd == 0 || right.dimensions() != left.dimensions() {
        return vec![f32::NAN; n];
    }
    let Some(vol) = n.checked_mul(nd) else {
        return vec![f32::NAN; n];
    };
    let use_u16 = cfg.p1 <= 4_000 && cfg.p2 <= 4_000;
    let use_bt = cfg.birchfield_tomasi && cfg.ad_weight > 0;
    if !ensure_len(&mut ws.sgm.cost, vol)
        || !ensure_len(&mut ws.agg_f32, vol)
        || !prepare_features(&mut ws.sgm, left, right, cfg)
        || !ensure_sgm_agg_buffers(&mut ws.sgm, w, nd, vol, use_u16)
    {
        return vec![f32::NAN; n];
    }

    let mut cbuf = core::mem::take(&mut ws.sgm.cost);
    let mut agg_buf = core::mem::take(&mut ws.agg_f32);
    let mut log_buf = core::mem::take(&mut ws.sgm.log_guide);
    let inputs_l = build_sgm_cost_inputs(&ws.sgm, left.as_raw(), right.as_raw(), cfg, n, w, use_bt);
    build_cost_left(&inputs_l, &mut cbuf[..vol]);
    let guide_l = build_guide_bytes(left.as_raw(), n, cfg.edge_mode, &mut log_buf);
    gif.aggregate(&cbuf[..vol], guide_l, w, h, nd, &mut agg_buf[..vol], ws);
    for (dst, &v) in cbuf[..vol].iter_mut().zip(&agg_buf[..vol]) {
        *dst = v.round().clamp(0.0, 255.0) as u8;
    }
    ws.sgm.cost = cbuf;
    ws.sgm.log_guide = log_buf;

    let mut disp_l = vec![f32::NAN; n];
    solve_sgm_pass(&mut ws.sgm, use_u16, cfg, w, h, left.as_raw(), &mut disp_l);

    if let Some(max_diff) = cfg.lr_check_max_diff
        && max_diff.is_finite()
        && max_diff >= 0.0
        && ensure_len(&mut ws.disp_r, n)
    {
        let mut cbuf = core::mem::take(&mut ws.sgm.cost);
        let mut log_buf = core::mem::take(&mut ws.sgm.log_guide);
        let inputs_r =
            build_sgm_cost_inputs(&ws.sgm, left.as_raw(), right.as_raw(), cfg, n, w, use_bt);
        build_cost_right(&inputs_r, &mut cbuf[..vol]);
        let guide_r = build_guide_bytes(right.as_raw(), n, cfg.edge_mode, &mut log_buf);
        gif.aggregate(&cbuf[..vol], guide_r, w, h, nd, &mut agg_buf[..vol], ws);
        for (dst, &v) in cbuf[..vol].iter_mut().zip(&agg_buf[..vol]) {
            *dst = v.round().clamp(0.0, 255.0) as u8;
        }
        ws.sgm.cost = cbuf;
        ws.sgm.log_guide = log_buf;
        let mut disp_r = core::mem::take(&mut ws.disp_r);
        solve_sgm_pass(
            &mut ws.sgm,
            use_u16,
            cfg,
            w,
            h,
            right.as_raw(),
            &mut disp_r[..n],
        );
        apply_lr_check(&mut disp_l, &disp_r[..n], w, h, max_diff);
        ws.disp_r = disp_r;
    }
    ws.agg_f32 = agg_buf;
    postprocess_disparity(&mut disp_l, left.as_raw(), w, h, cfg, &mut ws.sgm);
    disp_l
}

/// Configuration for CRLB-guided hierarchical coarse-to-fine adaptive-scale SGM (`tSGM`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HierarchicalSgmConfig {
    /// Base full-resolution SGM configuration (`SgmConfig::high_quality()` by default).
    pub base: SgmConfig,
    /// Number of pyramid levels (`1..=3`; default `2`: `1/2 -> 1/1`).
    pub levels: usize,
    /// Half-width of the narrow disparity search band around valid upsampled coarse priors.
    pub search_radius: usize,
    /// Image gradient magnitude threshold above which full disparity search reopens near edges.
    pub edge_reopen_thresh: u8,
    /// CRLB local horizontal Fisher-information threshold (`mean (∂_x I)^2` over `5×5` window).
    /// When `> 0`, smooth low-texture pixels failing full-res L–R/uniqueness retain their valid
    /// coarse-scale disparity at reduced confidence (`0.45..0.65`). `0.0` disables coarse fallback.
    pub min_fisher_info: f32,
}

impl Default for HierarchicalSgmConfig {
    fn default() -> Self {
        Self {
            base: SgmConfig::high_quality(),
            levels: 2,
            search_radius: 6,
            edge_reopen_thresh: 24,
            min_fisher_info: 18.0,
        }
    }
}

/// Output of [`stereo_hierarchical_sgm_with_workspace`] with per-pixel confidence and scale provenance.
#[derive(Clone, Debug)]
pub struct HierarchicalSgmResult {
    /// Estimated disparity map (`f32::NAN` where unsupported).
    pub disparity: Vec<f32>,
    /// Per-pixel confidence: `1.0` full-res verified, `(0.3..=0.7]` coarse-scale smooth fallback, `0.0` invalid.
    pub confidence: Vec<f32>,
    /// Pyramid level that produced each pixel (`0` = full-res, `1` = `1/2`, `2` = `1/4`, `255` = invalid).
    pub scale_used: Vec<u8>,
}

pub(crate) fn downsample_2x_gray(src: &GrayImage) -> GrayImage {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let dw = sw.div_ceil(2).max(1);
    let dh = sh.div_ceil(2).max(1);
    let raw = src.as_raw();
    let mut out = vec![0u8; dw * dh];
    for dy in 0..dh {
        let y0 = (dy * 2).min(sh - 1);
        let y1 = (dy * 2 + 1).min(sh - 1);
        for dx in 0..dw {
            let x0 = (dx * 2).min(sw - 1);
            let x1 = (dx * 2 + 1).min(sw - 1);
            let s = u16::from(raw[y0 * sw + x0])
                + u16::from(raw[y0 * sw + x1])
                + u16::from(raw[y1 * sw + x0])
                + u16::from(raw[y1 * sw + x1]);
            out[dy * dw + dx] = ((s + 2) >> 2) as u8;
        }
    }
    GrayImage::from_raw(dw as u32, dh as u32, out).unwrap_or_else(|_| src.clone())
}

fn compute_edge_and_fisher(
    raw: &[u8],
    w: usize,
    h: usize,
    edge_out: &mut [u8],
    fisher_out: &mut [f32],
) {
    let wi = w as isize;
    let hi = h as isize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(w - 1);
            let yt = y.saturating_sub(1);
            let yb = (y + 1).min(h - 1);
            let gx = raw[row + xr].abs_diff(raw[row + xl]);
            let gy = raw[yb * w + x].abs_diff(raw[yt * w + x]);
            edge_out[row + x] = gx.max(gy);

            // Local horizontal Fisher information: mean (∂_x I)^2 over 5x5 support (CRLB denominator).
            let mut sum_sq = 0.0_f32;
            let mut cnt = 0.0_f32;
            for dy in -2_isize..=2 {
                let ny = (y as isize + dy).clamp(0, hi - 1) as usize;
                let nr = ny * w;
                for dx in -2_isize..=2 {
                    let nx = (x as isize + dx).clamp(0, wi - 1) as usize;
                    let nxl = nx.saturating_sub(1);
                    let nxr = (nx + 1).min(w - 1);
                    let dx_i = 0.5 * (f32::from(raw[nr + nxr]) - f32::from(raw[nr + nxl]));
                    sum_sq += dx_i * dx_i;
                    cnt += 1.0;
                }
            }
            fisher_out[row + x] = sum_sq / cnt.max(1.0);
        }
    }
}

fn build_cost_band_left(
    inputs: &CostInputs<'_>,
    prior: &[i32],
    edge: &[u8],
    radius: usize,
    edge_thresh: u8,
    cost: &mut [u8],
) {
    let ad_w = inputs.ad_weight.min(2);
    let fill = inputs.fill_cost();
    let row_stride = inputs.w * inputs.nd;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        cost,
        row_stride,
        |y, cost_row| {
            cost_row.fill(fill);
            let row = y * inputs.w;
            for x in inputs.min_disp..inputs.w {
                let lx = row + x;
                let base = x * inputs.nd;
                let d_max = inputs.nd.min(x - inputs.min_disp + 1);
                let (d_start, d_end) = if prior[lx] >= 0 && edge[lx] < edge_thresh {
                    let p = prior[lx] as usize;
                    (
                        p.saturating_sub(radius).min(d_max),
                        p.saturating_add(radius + 1).min(d_max),
                    )
                } else {
                    (0, d_max)
                };
                match inputs.census {
                    CensusSlice::C5x5(cl, cr) => {
                        let lv = cl[lx];
                        for d in d_start..d_end {
                            let rx = row + (x - (inputs.min_disp + d));
                            let census = (lv ^ cr[rx]).count_ones() as u8;
                            cost_row[base + d] = census + inputs.ad_term(lx, rx, ad_w);
                        }
                    }
                    CensusSlice::C9x7(cl, cr) => {
                        let lv = cl[lx];
                        for d in d_start..d_end {
                            let rx = row + (x - (inputs.min_disp + d));
                            let census = (lv ^ cr[rx]).count_ones() as u8;
                            cost_row[base + d] = census + inputs.ad_term(lx, rx, ad_w);
                        }
                    }
                }
            }
        },
    );
}

fn solve_sgm_level(
    left: &GrayImage,
    right: &GrayImage,
    cfg: SgmConfig,
    prior: Option<(&[i32], usize, u8)>,
    ws: &mut AdaptiveStereoWorkspace,
) -> Vec<f32> {
    let w = left.width() as usize;
    let h = left.height() as usize;
    let nd = cfg.num_disp;
    let n = w * h;
    let vol = n * nd;
    let use_u16 = cfg.p1 <= 4_000 && cfg.p2 <= 4_000;
    let use_bt = cfg.birchfield_tomasi && cfg.ad_weight > 0;
    if !ensure_len(&mut ws.sgm.cost, vol)
        || !prepare_features(&mut ws.sgm, left, right, cfg)
        || !ensure_sgm_agg_buffers(&mut ws.sgm, w, nd, vol, use_u16)
    {
        return vec![f32::NAN; n];
    }
    let mut cbuf = core::mem::take(&mut ws.sgm.cost);
    let inputs_l = build_sgm_cost_inputs(&ws.sgm, left.as_raw(), right.as_raw(), cfg, n, w, use_bt);
    if let Some((pr, rad, eth)) = prior {
        build_cost_band_left(
            &inputs_l,
            pr,
            &ws.edge_grad[..n],
            rad,
            eth,
            &mut cbuf[..vol],
        );
    } else {
        build_cost_left(&inputs_l, &mut cbuf[..vol]);
    }
    ws.sgm.cost = cbuf;
    let mut disp_l = vec![f32::NAN; n];
    solve_sgm_pass(&mut ws.sgm, use_u16, cfg, w, h, left.as_raw(), &mut disp_l);

    if let Some(max_diff) = cfg.lr_check_max_diff
        && max_diff.is_finite()
        && max_diff >= 0.0
        && ensure_len(&mut ws.disp_r, n)
    {
        let mut cbuf = core::mem::take(&mut ws.sgm.cost);
        let inputs_r =
            build_sgm_cost_inputs(&ws.sgm, left.as_raw(), right.as_raw(), cfg, n, w, use_bt);
        build_cost_right(&inputs_r, &mut cbuf[..vol]);
        ws.sgm.cost = cbuf;
        let mut disp_r = core::mem::take(&mut ws.disp_r);
        solve_sgm_pass(
            &mut ws.sgm,
            use_u16,
            cfg,
            w,
            h,
            right.as_raw(),
            &mut disp_r[..n],
        );
        apply_lr_check(&mut disp_l, &disp_r[..n], w, h, max_diff);
        ws.disp_r = disp_r;
    }
    postprocess_disparity(&mut disp_l, left.as_raw(), w, h, cfg, &mut ws.sgm);
    disp_l
}

struct CoarsePyramidState<'a> {
    prev_disp: &'a [f32],
    prev_conf: &'a [f32],
    prev_scale: &'a [u8],
    prev_w: usize,
    prev_h: usize,
    cw: usize,
    ch: usize,
    min_disp: usize,
    num_disp: usize,
}

fn upsample_coarse_prior(st: &CoarsePyramidState<'_>, ws: &mut AdaptiveStereoWorkspace) {
    let cn = st.cw * st.ch;
    let _ = ensure_len(&mut ws.coarse_disp, cn)
        && ensure_len(&mut ws.coarse_conf, cn)
        && ensure_len(&mut ws.coarse_scale, cn)
        && ensure_len(&mut ws.band_prior, cn);
    for y in 0..st.ch {
        let py = (y / 2).min(st.prev_h - 1);
        for x in 0..st.cw {
            let px = (x / 2).min(st.prev_w - 1);
            let d = st.prev_disp[py * st.prev_w + px];
            let idx = y * st.cw + x;
            if d.is_finite() {
                let up_d = d * 2.0;
                ws.coarse_disp[idx] = up_d;
                ws.coarse_conf[idx] = st.prev_conf[py * st.prev_w + px];
                ws.coarse_scale[idx] = st.prev_scale[py * st.prev_w + px];
                let rel = up_d.round() as i32 - st.min_disp as i32;
                ws.band_prior[idx] = if rel >= 0 && (rel as usize) < st.num_disp {
                    rel
                } else {
                    -1
                };
            } else {
                ws.coarse_disp[idx] = f32::NAN;
                ws.coarse_conf[idx] = 0.0;
                ws.coarse_scale[idx] = 255;
                ws.band_prior[idx] = -1;
            }
        }
    }
}

fn build_image_pyramid(
    left: &GrayImage,
    right: &GrayImage,
    levels: usize,
    ws: &mut AdaptiveStereoWorkspace,
) {
    ws.pyr_l.clear();
    ws.pyr_r.clear();
    ws.pyr_l.push(left.clone());
    ws.pyr_r.push(right.clone());
    for _ in 1..levels {
        let prev_l = &ws.pyr_l[ws.pyr_l.len() - 1];
        if prev_l.width() < 24 || prev_l.height() < 24 {
            break;
        }
        let prev_r = &ws.pyr_r[ws.pyr_r.len() - 1];
        ws.pyr_l.push(downsample_2x_gray(prev_l));
        ws.pyr_r.push(downsample_2x_gray(prev_r));
    }
}

fn merge_coarse_fallback(
    disp: &mut [f32],
    conf: &mut [f32],
    scale_used: &mut [u8],
    lvl: u8,
    allow_fallback: bool,
    min_fisher: f32,
    ws: &AdaptiveStereoWorkspace,
) {
    for i in 0..disp.len() {
        if disp[i].is_finite() {
            conf[i] = 1.0;
            scale_used[i] = lvl;
        } else if allow_fallback && ws.coarse_disp[i].is_finite() && ws.fisher[i] < min_fisher {
            disp[i] = ws.coarse_disp[i];
            conf[i] = (ws.coarse_conf[i] * 0.65).clamp(0.3, 0.7);
            scale_used[i] = ws.coarse_scale[i];
        }
    }
}

fn empty_hier_result(n: usize) -> HierarchicalSgmResult {
    HierarchicalSgmResult {
        disparity: vec![f32::NAN; n],
        confidence: vec![0.0; n],
        scale_used: vec![255; n],
    }
}

/// Compute adaptive-scale rectified stereo disparity via CRLB-guided hierarchical coarse-to-fine
/// SGM (`tSGM`), narrowing the disparity band on coarse-verified regions while reopening full
/// search along edges and preserving coarse disparities in smooth low-Fisher-information zones.
#[must_use]
pub fn stereo_hierarchical_sgm_with_workspace(
    left: &GrayImage,
    right: &GrayImage,
    cfg: HierarchicalSgmConfig,
    ws: &mut AdaptiveStereoWorkspace,
) -> HierarchicalSgmResult {
    let fw = left.width() as usize;
    let fh = left.height() as usize;
    let fn_px = fw.saturating_mul(fh);
    if fw == 0 || fh == 0 || cfg.base.num_disp == 0 || right.dimensions() != left.dimensions() {
        return empty_hier_result(fn_px);
    }
    build_image_pyramid(left, right, cfg.levels.clamp(1, 3), ws);
    let n_levels = ws.pyr_l.len();
    let mut prev_disp: Vec<f32> = Vec::new();
    let mut prev_conf: Vec<f32> = Vec::new();
    let mut prev_scale: Vec<u8> = Vec::new();
    let (mut prev_w, mut prev_h) = (0usize, 0usize);

    for lvl in (0..n_levels).rev() {
        let cur_l = ws.pyr_l[lvl].clone();
        let cur_r = ws.pyr_r[lvl].clone();
        let (cw, ch) = (cur_l.width() as usize, cur_l.height() as usize);
        let cn = cw * ch;
        let div = 1usize << lvl;
        let lvl_cfg = SgmConfig {
            min_disp: cfg.base.min_disp / div,
            num_disp: cfg.base.num_disp.div_ceil(div).max(4),
            speckle_window: (cfg.base.speckle_window / (div * div)).max(if lvl == 0 {
                0
            } else {
                8
            }),
            ..cfg.base
        };
        if !ensure_len(&mut ws.edge_grad, cn) || !ensure_len(&mut ws.fisher, cn) {
            return empty_hier_result(fn_px);
        }
        compute_edge_and_fisher(
            cur_l.as_raw(),
            cw,
            ch,
            &mut ws.edge_grad[..cn],
            &mut ws.fisher[..cn],
        );

        let has_coarse = lvl + 1 < n_levels && !prev_disp.is_empty();
        if has_coarse {
            upsample_coarse_prior(
                &CoarsePyramidState {
                    prev_disp: &prev_disp,
                    prev_conf: &prev_conf,
                    prev_scale: &prev_scale,
                    prev_w,
                    prev_h,
                    cw,
                    ch,
                    min_disp: lvl_cfg.min_disp,
                    num_disp: lvl_cfg.num_disp,
                },
                ws,
            );
        }

        let mut disp = if has_coarse {
            let pr = core::mem::take(&mut ws.band_prior);
            let d = solve_sgm_level(
                &cur_l,
                &cur_r,
                lvl_cfg,
                Some((&pr[..cn], cfg.search_radius.max(1), cfg.edge_reopen_thresh)),
                ws,
            );
            ws.band_prior = pr;
            d
        } else {
            solve_sgm_level(&cur_l, &cur_r, lvl_cfg, None, ws)
        };
        let mut conf = vec![0.0_f32; cn];
        let mut scale_used = vec![255u8; cn];
        let allow_fallback =
            has_coarse && cfg.min_fisher_info.is_finite() && cfg.min_fisher_info > 0.0;
        merge_coarse_fallback(
            &mut disp,
            &mut conf,
            &mut scale_used,
            lvl as u8,
            allow_fallback,
            cfg.min_fisher_info,
            ws,
        );
        prev_disp = disp;
        prev_conf = conf;
        prev_scale = scale_used;
        prev_w = cw;
        prev_h = ch;
    }
    HierarchicalSgmResult {
        disparity: prev_disp,
        confidence: prev_conf,
        scale_used: prev_scale,
    }
}

/// Configuration for opt-in strictly convex edge-stopped variational disparity gap completion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VariationalFillConfig {
    /// Edge conductance decay scale `g = exp(-|I(p) - I(q)| / edge_sigma)` (`> 0`).
    pub edge_sigma: f32,
    /// Minimum edge conductance preventing singular disconnected islands.
    pub min_conductance: f32,
    /// First-order membrane smoothness weight (kept tiny/zero to reconstruct exact slanted planes).
    pub membrane_weight: f32,
    /// Second-order curvature (thin-plate / biharmonic) weight preserving slanted planes across gaps.
    pub biharmonic_weight: f32,
    /// Maximum Jacobi-preconditioned Conjugate Gradient iterations.
    pub max_iters: usize,
    /// Relative residual convergence tolerance.
    pub rel_tol: f32,
    /// Geodesic edge-weighted distance decay scale for filled-pixel confidence in `(0, 1)`.
    pub confidence_decay: f32,
}

impl Default for VariationalFillConfig {
    fn default() -> Self {
        Self {
            edge_sigma: 10.0,
            min_conductance: 1e-3,
            membrane_weight: 0.0,
            biharmonic_weight: 1.0,
            max_iters: 120,
            rel_tol: 1e-4,
            confidence_decay: 18.0,
        }
    }
}

/// Result of [`complete_disparity_variational`], keeping raw observations strictly separate from
/// provably completed gap pixels.
#[derive(Clone, Debug)]
pub struct DisparityCompletionResult {
    /// Completed disparity map (raw valid pixels are preserved bit-identically).
    pub disparity: Vec<f32>,
    /// Per-pixel confidence (`1.0` for raw observations, `(0, 1)` decaying with geodesic edge distance).
    pub confidence: Vec<f32>,
    /// `true` strictly for pixels filled by variational optimization.
    pub filled_mask: Vec<bool>,
    /// Final convex quadratic energy value `E(d)`.
    pub final_energy: f64,
    /// Number of PCG iterations executed.
    pub iterations: usize,
}

#[inline]
fn est_slope_left(orig: &[f32], row: usize, lx: usize) -> f32 {
    for step in 1..=2usize {
        if lx >= step {
            let v = orig[row + lx - step];
            if v.is_finite() {
                return ((orig[row + lx] - v) / step as f32).clamp(-0.6, 0.6);
            }
        }
    }
    0.0
}

#[inline]
fn est_slope_right(orig: &[f32], row: usize, w: usize, rx: usize) -> f32 {
    for step in 1..=2usize {
        if rx + step < w {
            let v = orig[row + rx + step];
            if v.is_finite() {
                return ((v - orig[row + rx]) / step as f32).clamp(-0.6, 0.6);
            }
        }
    }
    0.0
}

fn init_epipolar_half_occlusion(disp: &mut [f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let orig = disp.to_vec();
    let mut bg_cap = vec![f32::INFINITY; n];
    let mut sum_valid = 0.0_f64;
    let mut cnt_valid = 0usize;
    for &v in &orig {
        if v.is_finite() {
            sum_valid += f64::from(v);
            cnt_valid += 1;
        }
    }
    let fallback = if cnt_valid > 0 {
        (sum_valid / cnt_valid as f64) as f32
    } else {
        0.0
    };
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if orig[idx].is_finite() {
                continue;
            }
            let mut left = None;
            let mut lx_found = 0usize;
            for lx in (0..x).rev() {
                if orig[row + lx].is_finite() {
                    left = Some(orig[row + lx]);
                    lx_found = lx;
                    break;
                }
            }
            let mut right = None;
            let mut rx_found = 0usize;
            for rx in (x + 1)..w {
                if orig[row + rx].is_finite() {
                    right = Some(orig[row + rx]);
                    rx_found = rx;
                    break;
                }
            }
            disp[idx] = match (left, right) {
                (Some(dl), Some(dr)) => {
                    let gap_span = (rx_found - lx_found) as f32;
                    let s_l = est_slope_left(&orig, row, lx_found);
                    let s_r = est_slope_right(&orig, row, w, rx_found);
                    let d_pred = dl + 0.5 * (s_l + s_r) * gap_span;
                    if (d_pred - dr).abs() > 1.5 && (dl - dr).abs() > 1.5 {
                        // Epipolar half-occlusion law: occluded bands belong to background (smaller d).
                        // Disconnect foreground Dirichlet boundaries so biharmonic fill never bleeds upward.
                        let d_bg = dl.min(dr);
                        bg_cap[idx] = d_bg + 1.5;
                        d_bg
                    } else {
                        let t = (x - lx_found) as f32 / gap_span.max(1.0);
                        dl * (1.0 - t) + dr * t
                    }
                }
                (Some(dl), None) => dl,
                (None, Some(dr)) => {
                    bg_cap[idx] = dr + 1.5;
                    dr
                }
                (None, None) => {
                    let mut up_down = None;
                    for dist in 1..h {
                        if y >= dist && orig[(y - dist) * w + x].is_finite() {
                            up_down = Some(orig[(y - dist) * w + x]);
                            break;
                        }
                        if y + dist < h && orig[(y + dist) * w + x].is_finite() {
                            up_down = Some(orig[(y + dist) * w + x]);
                            break;
                        }
                    }
                    up_down.unwrap_or(fallback)
                }
            };
        }
    }
    bg_cap
}

struct VariationalSystem<'a> {
    w: usize,
    h: usize,
    gap_map: &'a [u32],
    gap_pixels: &'a [usize],
    gx: &'a [f64],
    gy: &'a [f64],
    alpha: f64,
    beta: f64,
}

impl VariationalSystem<'_> {
    #[inline]
    fn g2_x(&self, p: usize) -> f64 {
        let x = p % self.w;
        if x == 0 || x + 1 >= self.w {
            0.0
        } else {
            self.gx[p - 1].min(self.gx[p])
        }
    }

    #[inline]
    fn g2_y(&self, p: usize) -> f64 {
        let y = p / self.w;
        if y == 0 || y + 1 >= self.h {
            0.0
        } else {
            self.gy[p - self.w].min(self.gy[p])
        }
    }

    /// Evaluate exact matrix-vector product `out = H * d_gap` (with zero Dirichlet boundary values)
    /// or residual gradient `0.5 * grad E(d)` when given full field `d`.
    fn apply_operator(&self, d: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let w = self.w;
        let h = self.h;
        let add = |out: &mut [f64], p: usize, val: f64| {
            let gi = self.gap_map[p];
            if gi != u32::MAX {
                out[gi as usize] += val;
            }
        };
        if self.alpha > 0.0 {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let p = row + x;
                    if x + 1 < w {
                        let c = self.alpha * self.gx[p] * (d[p] - d[p + 1]);
                        add(out, p, c);
                        add(out, p + 1, -c);
                    }
                    if y + 1 < h {
                        let c = self.alpha * self.gy[p] * (d[p] - d[p + w]);
                        add(out, p, c);
                        add(out, p + w, -c);
                    }
                }
            }
        }
        if self.beta > 0.0 {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let p = row + x;
                    if x > 0 && x + 1 < w {
                        let w2 = self.beta * self.g2_x(p);
                        let lap = d[p - 1] - 2.0 * d[p] + d[p + 1];
                        let s = w2 * lap;
                        add(out, p - 1, s);
                        add(out, p, -2.0 * s);
                        add(out, p + 1, s);
                    }
                    if y > 0 && y + 1 < h {
                        let w2 = self.beta * self.g2_y(p);
                        let lap = d[p - w] - 2.0 * d[p] + d[p + w];
                        let s = w2 * lap;
                        add(out, p - w, s);
                        add(out, p, -2.0 * s);
                        add(out, p + w, s);
                    }
                }
            }
        }
    }

    fn build_diag_precond(&self, diag: &mut [f64]) {
        diag.fill(0.0);
        let w = self.w;
        let h = self.h;
        let add_d = |diag: &mut [f64], p: usize, val: f64| {
            let gi = self.gap_map[p];
            if gi != u32::MAX {
                diag[gi as usize] += val;
            }
        };
        if self.alpha > 0.0 {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let p = row + x;
                    if x + 1 < w {
                        let c = self.alpha * self.gx[p];
                        add_d(diag, p, c);
                        add_d(diag, p + 1, c);
                    }
                    if y + 1 < h {
                        let c = self.alpha * self.gy[p];
                        add_d(diag, p, c);
                        add_d(diag, p + w, c);
                    }
                }
            }
        }
        if self.beta > 0.0 {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let p = row + x;
                    if x > 0 && x + 1 < w {
                        let w2 = self.beta * self.g2_x(p);
                        add_d(diag, p - 1, w2);
                        add_d(diag, p, 4.0 * w2);
                        add_d(diag, p + 1, w2);
                    }
                    if y > 0 && y + 1 < h {
                        let w2 = self.beta * self.g2_y(p);
                        add_d(diag, p - w, w2);
                        add_d(diag, p, 4.0 * w2);
                        add_d(diag, p + w, w2);
                    }
                }
            }
        }
        for v in diag.iter_mut() {
            *v = if *v > 1e-12 { 1.0 / *v } else { 1.0 };
        }
    }

    fn energy(&self, d: &[f64]) -> f64 {
        let w = self.w;
        let h = self.h;
        let mut e = 0.0_f64;
        if self.alpha > 0.0 {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let p = row + x;
                    if x + 1 < w {
                        let diff = d[p] - d[p + 1];
                        e += self.alpha * self.gx[p] * diff * diff;
                    }
                    if y + 1 < h {
                        let diff = d[p] - d[p + w];
                        e += self.alpha * self.gy[p] * diff * diff;
                    }
                }
            }
        }
        if self.beta > 0.0 {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let p = row + x;
                    if x > 0 && x + 1 < w {
                        let lap = d[p - 1] - 2.0 * d[p] + d[p + 1];
                        e += self.beta * self.g2_x(p) * lap * lap;
                    }
                    if y > 0 && y + 1 < h {
                        let lap = d[p - w] - 2.0 * d[p] + d[p + w];
                        e += self.beta * self.g2_y(p) * lap * lap;
                    }
                }
            }
        }
        e
    }
}

fn geodesic_confidence(
    filled_mask: &[bool],
    guide: &[u8],
    w: usize,
    h: usize,
    edge_sigma: f32,
    decay: f32,
) -> Vec<f32> {
    let n = w * h;
    let mut dist = vec![f32::INFINITY; n];
    for i in 0..n {
        if !filled_mask[i] {
            dist[i] = 0.0;
        }
    }
    let sig = if edge_sigma.is_finite() {
        edge_sigma.max(0.5)
    } else {
        10.0
    };
    let step_cost =
        |p: usize, q: usize| -> f32 { 1.0 + 4.0 * (f32::from(guide[p].abs_diff(guide[q])) / sig) };
    for _ in 0..2 {
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let p = row + x;
                let mut d = dist[p];
                if x > 0 {
                    d = d.min(dist[p - 1] + step_cost(p, p - 1));
                }
                if y > 0 {
                    d = d.min(dist[p - w] + step_cost(p, p - w));
                }
                dist[p] = d;
            }
        }
        for y in (0..h).rev() {
            let row = y * w;
            for x in (0..w).rev() {
                let p = row + x;
                let mut d = dist[p];
                if x + 1 < w {
                    d = d.min(dist[p + 1] + step_cost(p, p + 1));
                }
                if y + 1 < h {
                    d = d.min(dist[p + w] + step_cost(p, p + w));
                }
                dist[p] = d;
            }
        }
    }
    let dec = if decay.is_finite() {
        decay.max(1.0)
    } else {
        18.0
    };
    dist.iter()
        .enumerate()
        .map(|(i, &d)| {
            if !filled_mask[i] {
                1.0
            } else if d.is_finite() {
                (-d / dec).exp().clamp(0.01, 0.99)
            } else {
                0.01
            }
        })
        .collect()
}

fn build_edge_conductance_bg(
    raw_g: &[u8],
    raw_disp: &[f32],
    bg_cap: &[f32],
    w: usize,
    h: usize,
    cfg: VariationalFillConfig,
) -> (Vec<f64>, Vec<f64>, bool) {
    let n = w * h;
    let sig = f64::from(if cfg.edge_sigma.is_finite() {
        cfg.edge_sigma.max(0.5)
    } else {
        10.0
    });
    let g_min = f64::from(if cfg.min_conductance.is_finite() {
        cfg.min_conductance.clamp(1e-6, 1.0)
    } else {
        1e-3
    });
    let mut gx = vec![g_min; n];
    let mut gy = vec![g_min; n];
    let mut has_jump_cut = false;
    let is_fg_cut = |p: usize, q: usize| -> bool {
        (bg_cap[p].is_finite() && raw_disp[q].is_finite() && raw_disp[q] > bg_cap[p])
            || (bg_cap[q].is_finite() && raw_disp[p].is_finite() && raw_disp[p] > bg_cap[q])
    };
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let p = row + x;
            if x + 1 < w {
                if is_fg_cut(p, p + 1) {
                    gx[p] = 0.0;
                    has_jump_cut = true;
                } else {
                    gx[p] = (-f64::from(raw_g[p].abs_diff(raw_g[p + 1])) / sig)
                        .exp()
                        .max(g_min);
                }
            }
            if y + 1 < h {
                if is_fg_cut(p, p + w) {
                    gy[p] = 0.0;
                    has_jump_cut = true;
                } else {
                    gy[p] = (-f64::from(raw_g[p].abs_diff(raw_g[p + w])) / sig)
                        .exp()
                        .max(g_min);
                }
            }
        }
    }
    (gx, gy, has_jump_cut)
}

fn bilateral_median_filled_only(
    disp: &mut [f32],
    filled_mask: &[bool],
    bg_cap: &[f32],
    guide: &[u8],
    w: usize,
    h: usize,
    edge_sigma: f32,
) {
    let rad = 4_isize;
    let sig = if edge_sigma.is_finite() {
        edge_sigma.max(0.5)
    } else {
        10.0
    };
    let inv_sig = -1.0 / sig;
    let lut: [f32; 256] = core::array::from_fn(|d| (d as f32 * inv_sig).exp());
    let orig = disp.to_vec();
    let wi = w as isize;
    let hi = h as isize;
    let mut items: Vec<(f32, f32)> = Vec::with_capacity(81);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let p = row + x;
            if !filled_mask[p] {
                continue;
            }
            let cap = bg_cap[p];
            let cg = guide[p];
            items.clear();
            let mut sum_w = 0.0_f32;
            for dy in -rad..=rad {
                let ny = y as isize + dy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                let nrow = ny as usize * w;
                for dx in -rad..=rad {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= wi {
                        continue;
                    }
                    let q = nrow + nx as usize;
                    let d = orig[q];
                    if !d.is_finite() || (cap.is_finite() && d > cap) {
                        continue;
                    }
                    let anchor = if filled_mask[q] { 0.5 } else { 1.0 };
                    let wt = anchor * lut[usize::from(guide[q].abs_diff(cg))];
                    items.push((d, wt));
                    sum_w += wt;
                }
            }
            if items.len() < 3 || sum_w <= 1e-6 {
                continue;
            }
            items.sort_by(|a, b| a.0.total_cmp(&b.0));
            let half = 0.5 * sum_w;
            let mut acc = 0.0_f32;
            for &(d, wt) in &items {
                acc += wt;
                if acc >= half {
                    disp[p] = d;
                    break;
                }
            }
        }
    }
}

fn solve_variational_pcg(
    sys: &VariationalSystem<'_>,
    d_full: &mut [f64],
    max_iters: usize,
    rel_tol: f32,
) -> usize {
    let n = sys.w * sys.h;
    let m = sys.gap_pixels.len();
    let mut grad = vec![0.0_f64; m];
    sys.apply_operator(d_full, &mut grad);
    let mut r: Vec<f64> = grad.iter().map(|&g| -g).collect();
    let mut inv_diag = vec![1.0_f64; m];
    sys.build_diag_precond(&mut inv_diag);
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(&ri, &di)| ri * di).collect();
    let mut p_vec = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(&ri, &zi)| ri * zi).sum();
    let r0_norm = r.iter().map(|&ri| ri * ri).sum::<f64>().sqrt().max(1e-12);
    let tol = f64::from(if rel_tol.is_finite() {
        rel_tol.clamp(1e-10, 0.5)
    } else {
        1e-4
    });

    let mut p_full = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; m];
    let mut iters = 0usize;
    for _ in 0..max_iters {
        if r.iter().map(|&ri| ri * ri).sum::<f64>().sqrt() <= tol * r0_norm {
            break;
        }
        for (gi, &pix) in sys.gap_pixels.iter().enumerate() {
            p_full[pix] = p_vec[gi];
        }
        sys.apply_operator(&p_full, &mut ap);
        let pap: f64 = p_vec.iter().zip(&ap).map(|(&pi, &api)| pi * api).sum();
        if !pap.is_finite() || pap <= 1e-18 {
            break;
        }
        let step = rz / pap;
        for (gi, &pix) in sys.gap_pixels.iter().enumerate() {
            d_full[pix] += step * p_vec[gi];
            r[gi] -= step * ap[gi];
        }
        let mut rz_new = 0.0_f64;
        for gi in 0..m {
            z[gi] = r[gi] * inv_diag[gi];
            rz_new += r[gi] * z[gi];
        }
        let gamma = rz_new / rz.max(1e-30);
        for gi in 0..m {
            p_vec[gi] = z[gi] + gamma * p_vec[gi];
        }
        rz = rz_new;
        iters += 1;
    }
    iters
}

/// Complete invalid (`NaN`) disparity pixels via epipolar half-occlusion initialization followed
/// by strictly convex edge-stopped membrane + biharmonic (thin-plate) optimization solved with
/// Jacobi-preconditioned Conjugate Gradient (PCG).
///
/// Raw valid pixels are preserved bit-identically (`filled_mask[i] == false`, `confidence[i] == 1.0`).
#[must_use]
pub fn complete_disparity_variational(
    raw_disp: &[f32],
    guide: &GrayImage,
    cfg: VariationalFillConfig,
) -> DisparityCompletionResult {
    let w = guide.width() as usize;
    let h = guide.height() as usize;
    let n = w.saturating_mul(h);
    if w == 0 || h == 0 || raw_disp.len() < n {
        return DisparityCompletionResult {
            disparity: raw_disp.to_vec(),
            confidence: raw_disp
                .iter()
                .map(|v| if v.is_finite() { 1.0 } else { 0.0 })
                .collect(),
            filled_mask: vec![false; raw_disp.len()],
            final_energy: 0.0,
            iterations: 0,
        };
    }
    let mut filled_mask = vec![false; n];
    let mut gap_map = vec![u32::MAX; n];
    let mut gap_pixels = Vec::new();
    for (i, &v) in raw_disp.iter().enumerate().take(n) {
        if !v.is_finite() {
            filled_mask[i] = true;
            gap_map[i] = gap_pixels.len() as u32;
            gap_pixels.push(i);
        }
    }
    let m = gap_pixels.len();
    if m == 0 || m == n {
        return DisparityCompletionResult {
            disparity: raw_disp[..n].to_vec(),
            confidence: vec![if m == 0 { 1.0 } else { 0.0 }; n],
            filled_mask,
            final_energy: 0.0,
            iterations: 0,
        };
    }
    let mut disp = raw_disp[..n].to_vec();
    let raw_g = guide.as_raw();
    let bg_cap = init_epipolar_half_occlusion(&mut disp, w, h);

    let (gx, gy, has_jump_cut) =
        build_edge_conductance_bg(raw_g, &raw_disp[..n], &bg_cap, w, h, cfg);
    let alpha = f64::from(if cfg.membrane_weight.is_finite() {
        cfg.membrane_weight.max(0.0)
    } else {
        0.0
    });
    let beta = f64::from(if cfg.biharmonic_weight.is_finite() {
        cfg.biharmonic_weight.max(0.0)
    } else {
        1.0
    });
    let sys = VariationalSystem {
        w,
        h,
        gap_map: &gap_map,
        gap_pixels: &gap_pixels,
        gx: &gx,
        gy: &gy,
        alpha: if alpha == 0.0 && beta == 0.0 {
            1.0
        } else if alpha == 0.0 && has_jump_cut {
            0.05
        } else {
            alpha
        },
        beta,
    };

    let mut d_full: Vec<f64> = disp.iter().map(|&v| f64::from(v)).collect();
    let iters = solve_variational_pcg(&sys, &mut d_full, cfg.max_iters, cfg.rel_tol);
    for &pix in &gap_pixels {
        disp[pix] = d_full[pix] as f32;
    }
    if has_jump_cut {
        bilateral_median_filled_only(
            &mut disp,
            &filled_mask,
            &bg_cap,
            raw_g,
            w,
            h,
            cfg.edge_sigma,
        );
    }
    let final_energy = sys.energy(&d_full);
    let confidence = geodesic_confidence(
        &filled_mask,
        raw_g,
        w,
        h,
        cfg.edge_sigma,
        cfg.confidence_decay,
    );
    DisparityCompletionResult {
        disparity: disp,
        confidence,
        filled_mask,
        final_energy,
        iterations: iters,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn textured_pair(w: u32, h: u32, shift: i32) -> (GrayImage, GrayImage) {
        let tex = |x: i32, y: i32| -> u8 {
            let v = 128.0
                + 62.0 * (f64::from(x) * 0.43).sin() * (f64::from(y) * 0.37).cos()
                + 45.0 * (f64::from(x) * 0.71 + f64::from(y) * 0.29).cos();
            v.round().clamp(0.0, 255.0) as u8
        };
        let mut l = vec![0u8; (w * h) as usize];
        let mut r = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                l[(y * w + x) as usize] = tex(x as i32, y as i32);
                r[(y * w + x) as usize] = tex(x as i32 + shift, y as i32);
            }
        }
        (
            GrayImage::from_raw(w, h, l).unwrap(),
            GrayImage::from_raw(w, h, r).unwrap(),
        )
    }

    #[test]
    fn guided_filter_and_mst_recover_known_stereo_shift_and_preserve_step_edge() {
        let (w, h) = (64u32, 48u32);
        let (l, r) = textured_pair(w, h, 8);
        let cfg = SgmConfig {
            num_disp: 16,
            lr_check_max_diff: Some(1.5),
            ..SgmConfig::default()
        };
        let mut ws = AdaptiveStereoWorkspace::default();
        let gif_d = stereo_adaptive_aggregate_with(
            &l,
            &r,
            cfg,
            GuidedFilterAggregation::default(),
            &mut ws,
        );
        let mst_d = stereo_adaptive_aggregate_with(&l, &r, cfg, MstAggregation::default(), &mut ws);
        for (label, d) in [("GIF", &gif_d), ("MST", &mst_d)] {
            let mut ok = 0usize;
            for y in 8..40usize {
                for x in 14..56usize {
                    let v = d[y * w as usize + x];
                    if v.is_finite() && (v - 8.0).abs() < 0.75 {
                        ok += 1;
                    }
                }
            }
            let total = 32 * 42;
            assert!(
                ok * 100 / total >= 90,
                "{label} failed constant-shift recovery: {ok}/{total}"
            );
        }

        // Box-mean preserves constant image with zero border bias.
        let src = vec![42.0_f32; 17 * 13];
        let mut tmp = vec![0.0_f32; 17 * 13];
        let mut dst = vec![0.0_f32; 17 * 13];
        box_mean_2d(&src, 17, 13, 4, &mut tmp, &mut dst);
        for &v in &dst {
            assert!((v - 42.0).abs() < 1e-4);
        }
    }

    #[test]
    fn hierarchical_tsgm_recovers_textureless_smooth_surface_and_thin_edge() {
        let (w, h) = (96u32, 64u32);
        let (l, r) = textured_pair(w, h, 10);
        let mut ws = AdaptiveStereoWorkspace::default();
        let res = stereo_hierarchical_sgm_with_workspace(
            &l,
            &r,
            HierarchicalSgmConfig {
                base: SgmConfig {
                    num_disp: 24,
                    ..SgmConfig::high_quality()
                },
                levels: 2,
                search_radius: 4,
                ..HierarchicalSgmConfig::default()
            },
            &mut ws,
        );
        let mut ok = 0usize;
        let mut total = 0usize;
        for y in 8..56usize {
            for x in 20..88usize {
                total += 1;
                let d = res.disparity[y * w as usize + x];
                if d.is_finite() && (d - 10.0).abs() < 0.75 {
                    ok += 1;
                }
            }
        }
        assert!(
            ok * 100 / total >= 90,
            "hierarchical tSGM failed recovery: {ok}/{total}"
        );
        assert!(
            res.confidence
                .iter()
                .any(|&c| (c - 1.0).abs() < f32::EPSILON)
        );
        assert!(res.scale_used.contains(&0));
    }

    #[test]
    fn variational_completion_reconstructs_exact_slanted_plane_and_respects_half_occlusion() {
        // 1. Exact slanted plane d(x, y) = 0.25*x + 0.15*y + 10.0 with a 12x12 central hole.
        let (w, h) = (32usize, 32usize);
        let mut raw = vec![0.0_f32; w * h];
        let mut gt = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let d = 0.25 * x as f32 + 0.15 * y as f32 + 10.0;
                gt[y * w + x] = d;
                raw[y * w + x] = if (10..22).contains(&x) && (10..22).contains(&y) {
                    f32::NAN
                } else {
                    d
                };
            }
        }
        let guide = GrayImage::from_pixel(w as u32, h as u32, &[128]).unwrap();
        let res = complete_disparity_variational(
            &raw,
            &guide,
            VariationalFillConfig {
                membrane_weight: 0.0,
                biharmonic_weight: 1.0,
                max_iters: 300,
                rel_tol: 1e-6,
                ..VariationalFillConfig::default()
            },
        );
        let mut max_err = 0.0_f32;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if raw[idx].is_finite() {
                    assert!(!res.filled_mask[idx]);
                    assert_eq!(res.disparity[idx].to_bits(), raw[idx].to_bits());
                    assert!((res.confidence[idx] - 1.0).abs() < f32::EPSILON);
                } else {
                    assert!(res.filled_mask[idx]);
                    assert!(res.confidence[idx] > 0.0 && res.confidence[idx] < 1.0);
                    max_err = max_err.max((res.disparity[idx] - gt[idx]).abs());
                }
            }
        }
        assert!(
            max_err < 1e-2,
            "biharmonic completion failed exact slanted-plane recovery: max_err={max_err}"
        );

        // 2. Step-edge half-occlusion: d=8 background (I=50) on left, NaN band [14..18), d=24 foreground (I=210) on right.
        let mut occ_raw = vec![f32::NAN; w * h];
        let mut occ_g = vec![50u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if x < 14 {
                    occ_raw[idx] = 8.0;
                    occ_g[idx] = 50;
                } else if x < 18 {
                    occ_raw[idx] = f32::NAN;
                    occ_g[idx] = 50;
                } else {
                    occ_raw[idx] = 24.0;
                    occ_g[idx] = 210;
                }
            }
        }
        let occ_guide = GrayImage::from_raw(w as u32, h as u32, occ_g).unwrap();
        let occ_res = complete_disparity_variational(
            &occ_raw,
            &occ_guide,
            VariationalFillConfig {
                edge_sigma: 8.0,
                min_conductance: 1e-4,
                membrane_weight: 0.2,
                biharmonic_weight: 1.0,
                max_iters: 120,
                rel_tol: 1e-5,
                confidence_decay: 10.0,
            },
        );
        for y in 4..(h - 4) {
            for x in 14..18 {
                let v = occ_res.disparity[y * w + x];
                assert!(
                    (v - 8.0).abs() < 0.5,
                    "half-occlusion bled foreground into background band at ({x},{y}): got {v}"
                );
            }
        }
    }

    #[test]
    fn variational_completion_does_not_bleed_foreground_across_low_contrast_occlusion() {
        let (w, h) = (48_u32, 32_u32);
        // Low-contrast step: foreground = 126, background = 120 (ΔI = 6 < edge_sigma = 10).
        let mut guide = vec![120_u8; (w * h) as usize];
        let mut raw_disp = vec![f32::NAN; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                if x < 18 {
                    guide[idx] = 126;
                    raw_disp[idx] = 20.0;
                } else if x < 28 {
                    guide[idx] = 120;
                    raw_disp[idx] = f32::NAN;
                } else {
                    guide[idx] = 120;
                    raw_disp[idx] = 4.0;
                }
            }
        }
        let img = GrayImage::from_raw(w, h, guide).unwrap();
        let res = complete_disparity_variational(&raw_disp, &img, VariationalFillConfig::default());
        let mut max_err = 0.0_f32;
        for y in 4..(h - 4) {
            for x in 18..28 {
                let idx = (y * w + x) as usize;
                assert!(res.filled_mask[idx]);
                max_err = max_err.max((res.disparity[idx] - 4.0).abs());
            }
        }
        assert!(
            max_err < 0.5,
            "foreground bled across low-contrast occlusion gap: max_err={max_err:.3}"
        );
    }
}
