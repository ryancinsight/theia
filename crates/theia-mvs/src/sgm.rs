//! Rectified 8-path Semi-Global Matching (`SGM`) with 5×5 Census transform, scanline DP,
//! parabolic subpixel refinement, and optional Left–Right consistency check.

use theia_core::GrayImage;

/// SGM configuration parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SgmConfig {
    /// Minimum disparity (inclusive, pixels).
    pub min_disp: usize,
    /// Number of disparity levels tested.
    pub num_disp: usize,
    /// Penalty `P1` for small `±1` disparity changes between neighbors.
    pub p1: u32,
    /// Penalty `P2` for larger `|d - d'| > 1` disparity jumps.
    pub p2: u32,
    /// Maximum allowed Left–Right disparity inconsistency in pixels (`None` disables check).
    pub lr_check_max_diff: Option<f32>,
}

impl Default for SgmConfig {
    fn default() -> Self {
        Self {
            min_disp: 0,
            num_disp: 32,
            p1: 4,
            p2: 24,
            lr_check_max_diff: Some(1.5),
        }
    }
}

/// Reusable scratch buffers for [`stereo_sgm_with_workspace`].
///
/// Stores the compact `u8` Census cost volume (`0..=24`) and uses `u16` aggregation whenever
/// `p1 <= 4_000 && p2 <= 4_000` (guaranteeing overflow-free intermediate sums `<= 32_192 <= u16::MAX`,
/// halving peak RAM vs `u32` aggregation, and doubling SIMD lane width), falling back to `u32` only
/// for extreme penalty settings (`p1 > 4_000 || p2 > 4_000`).
#[derive(Clone, Debug, Default)]
pub struct SgmWorkspace {
    census_l: Vec<u32>,
    census_r: Vec<u32>,
    cost: Vec<u8>,
    agg_u16: Vec<u16>,
    prev_u16: [Vec<u16>; 3],
    cur_u16: [Vec<u16>; 3],
    prev_min_u16: [Vec<u16>; 3],
    cur_min_u16: [Vec<u16>; 3],
    agg_u32: Vec<u32>,
    prev_u32: Vec<u32>,
    cur_u32: Vec<u32>,
    src_u32: Vec<u32>,
    disp_r: Vec<f32>,
}

fn ensure_len<T: Copy + Default>(buf: &mut Vec<T>, len: usize) -> bool {
    if buf.len() < len {
        let extra = len - buf.len();
        if buf.try_reserve_exact(extra).is_err() {
            return false;
        }
        buf.resize(len, T::default());
    }
    true
}

fn census_5x5_into(img: &GrayImage, out: &mut [u32]) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let raw = img.as_raw();
    if w == 0 || h == 0 {
        return;
    }
    let wi = w as isize;
    let hi = h as isize;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(out, w, |y, out_row| {
        let y_int = y >= 2 && y + 2 < h;
        let row_off = y * w;
        for (x, slot) in out_row.iter_mut().enumerate().take(w) {
            let center = raw[row_off + x];
            let mut bits = 0u32;
            let mut k = 0u32;
            if y_int && x >= 2 && x + 2 < w {
                for dy in -2_isize..=2 {
                    let srow = (y as isize + dy) as usize * w + x;
                    for dx in -2_isize..=2 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        if raw[(srow as isize + dx) as usize] < center {
                            bits |= 1u32 << k;
                        }
                        k += 1;
                    }
                }
            } else {
                for dy in -2_isize..=2 {
                    let ny = (y as isize + dy).clamp(0, hi - 1) as usize;
                    for dx in -2_isize..=2 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = (x as isize + dx).clamp(0, wi - 1) as usize;
                        if raw[ny * w + nx] < center {
                            bits |= 1u32 << k;
                        }
                        k += 1;
                    }
                }
            }
            *slot = bits;
        }
    });
}

/// Single-path branchless `u16` SGM recurrence step (overflow-free for `p1, p2 <= 4000`).
#[inline]
fn sgm_step_u16(
    c_slice: &[u8],
    prev_slice: &[u16],
    pmin: u16,
    p1: u16,
    c_other: u16,
    cur_dst: &mut [u16],
    agg_dst: &mut [u16],
) -> u16 {
    let nd = c_slice.len();
    debug_assert_eq!(prev_slice.len(), nd);
    debug_assert_eq!(cur_dst.len(), nd);
    debug_assert_eq!(agg_dst.len(), nd);
    if nd == 1 {
        let v = u16::from(c_slice[0]) + (prev_slice[0].min(c_other) - pmin);
        cur_dst[0] = v;
        agg_dst[0] += v;
        return v;
    }
    let last = nd - 1;
    let v0 = u16::from(c_slice[0]) + (prev_slice[0].min(prev_slice[1] + p1).min(c_other) - pmin);
    cur_dst[0] = v0;
    agg_dst[0] += v0;
    let mut cur_min = v0;

    // Slice exact lengths so LLVM elides bounds checks and auto-vectorizes into u16x8 NEON/AVX2.
    let c_mid = &c_slice[1..last];
    let p_l = &prev_slice[0..last - 1];
    let p_c = &prev_slice[1..last];
    let p_r = &prev_slice[2..nd];
    let cur_mid = &mut cur_dst[1..last];
    let agg_mid = &mut agg_dst[1..last];
    for i in 0..c_mid.len() {
        let best = p_c[i].min(p_l[i] + p1).min(p_r[i] + p1).min(c_other);
        let v = u16::from(c_mid[i]) + (best - pmin);
        cur_mid[i] = v;
        agg_mid[i] += v;
        if v < cur_min {
            cur_min = v;
        }
    }

    let vn = u16::from(c_slice[last])
        + (prev_slice[last].min(prev_slice[last - 1] + p1).min(c_other) - pmin);
    cur_dst[last] = vn;
    agg_dst[last] += vn;
    cur_min.min(vn)
}

#[derive(Clone, Copy)]
struct SgmParams<T> {
    w: usize,
    h: usize,
    nd: usize,
    p1: T,
    p2: T,
}

#[derive(Clone, Copy)]
struct Prev3Paths<'a> {
    slices: [&'a [u16]; 3],
    mins: [u16; 3],
}

struct SgmPathBuffersU16<'a> {
    prev: &'a mut [Vec<u16>; 3],
    cur: &'a mut [Vec<u16>; 3],
    prev_min: &'a mut [Vec<u16>; 3],
    cur_min: &'a mut [Vec<u16>; 3],
}

struct SgmPathBuffersU32<'a> {
    prev: &'a mut Vec<u32>,
    cur: &'a mut Vec<u32>,
    src: &'a mut [u32],
}

/// Fused 3-path branchless `u16` SGM recurrence step for interior columns (`1..w - 1`).
///
/// Reads `c_slice[d]` once and updates `agg_dst[d]` once per disparity (`+= v0 + v1 + v2`),
/// cutting L1/L2 traffic on `cost` and `agg` by 3× compared to three separate path passes.
#[inline]
fn sgm_step_3paths_u16(
    c_slice: &[u8],
    prev: Prev3Paths<'_>,
    penalties: (u16, u16),
    cur: [&mut [u16]; 3],
    agg_dst: &mut [u16],
) -> [u16; 3] {
    let [prev0, prev1, prev2] = prev.slices;
    let [pmin0, pmin1, pmin2] = prev.mins;
    let [cur0, cur1, cur2] = cur;
    let (p1, p2) = penalties;
    let nd = c_slice.len();
    let co0 = pmin0 + p2;
    let co1 = pmin1 + p2;
    let co2 = pmin2 + p2;
    if nd == 1 {
        let c = u16::from(c_slice[0]);
        let v0 = c + (prev0[0].min(co0) - pmin0);
        let v1 = c + (prev1[0].min(co1) - pmin1);
        let v2 = c + (prev2[0].min(co2) - pmin2);
        cur0[0] = v0;
        cur1[0] = v1;
        cur2[0] = v2;
        agg_dst[0] += v0 + v1 + v2;
        return [v0, v1, v2];
    }
    let last = nd - 1;
    let c0 = u16::from(c_slice[0]);
    let v0_0 = c0 + (prev0[0].min(prev0[1] + p1).min(co0) - pmin0);
    let v1_0 = c0 + (prev1[0].min(prev1[1] + p1).min(co1) - pmin1);
    let v2_0 = c0 + (prev2[0].min(prev2[1] + p1).min(co2) - pmin2);
    cur0[0] = v0_0;
    cur1[0] = v1_0;
    cur2[0] = v2_0;
    agg_dst[0] += v0_0 + v1_0 + v2_0;
    let (mut m0, mut m1, mut m2) = (v0_0, v1_0, v2_0);

    let c_mid = &c_slice[1..last];
    let p0_l = &prev0[0..last - 1];
    let p0_c = &prev0[1..last];
    let p0_r = &prev0[2..nd];
    let p1_l = &prev1[0..last - 1];
    let p1_c = &prev1[1..last];
    let p1_r = &prev1[2..nd];
    let p2_l = &prev2[0..last - 1];
    let p2_c = &prev2[1..last];
    let p2_r = &prev2[2..nd];
    let cur0_m = &mut cur0[1..last];
    let cur1_m = &mut cur1[1..last];
    let cur2_m = &mut cur2[1..last];
    let agg_m = &mut agg_dst[1..last];
    for i in 0..c_mid.len() {
        let c = u16::from(c_mid[i]);
        let b0 = p0_c[i].min(p0_l[i] + p1).min(p0_r[i] + p1).min(co0);
        let b1 = p1_c[i].min(p1_l[i] + p1).min(p1_r[i] + p1).min(co1);
        let b2 = p2_c[i].min(p2_l[i] + p1).min(p2_r[i] + p1).min(co2);
        let v0 = c + (b0 - pmin0);
        let v1 = c + (b1 - pmin1);
        let v2 = c + (b2 - pmin2);
        cur0_m[i] = v0;
        cur1_m[i] = v1;
        cur2_m[i] = v2;
        agg_m[i] += v0 + v1 + v2;
        if v0 < m0 {
            m0 = v0;
        }
        if v1 < m1 {
            m1 = v1;
        }
        if v2 < m2 {
            m2 = v2;
        }
    }

    let cn = u16::from(c_slice[last]);
    let v0_n = cn + (prev0[last].min(prev0[last - 1] + p1).min(co0) - pmin0);
    let v1_n = cn + (prev1[last].min(prev1[last - 1] + p1).min(co1) - pmin1);
    let v2_n = cn + (prev2[last].min(prev2[last - 1] + p1).min(co2) - pmin2);
    cur0[last] = v0_n;
    cur1[last] = v1_n;
    cur2[last] = v2_n;
    agg_dst[last] += v0_n + v1_n + v2_n;
    [m0.min(v0_n), m1.min(v1_n), m2.min(v2_n)]
}

#[inline]
fn seed_single_path_u16(c_sl: &[u8], cur_dst: &mut [u16], agg_dst: &mut [u16]) -> u16 {
    let mut m = u16::MAX;
    for ((&c, cur_v), agg_v) in c_sl.iter().zip(cur_dst.iter_mut()).zip(agg_dst.iter_mut()) {
        let v = u16::from(c);
        *cur_v = v;
        *agg_v += v;
        if v < m {
            m = v;
        }
    }
    m
}

fn init_3_paths_first_row_u16(
    cost_row: &[u8],
    agg_row: &mut [u16],
    cur_rows: &mut [Vec<u16>; 3],
    cur_mins: &mut [Vec<u16>; 3],
    nd: usize,
) {
    let [cur0, cur1, cur2] = cur_rows;
    let [min0, min1, min2] = cur_mins;
    for (x, (c_sl, a_sl)) in cost_row
        .chunks_exact(nd)
        .zip(agg_row.chunks_exact_mut(nd))
        .enumerate()
    {
        let x_off = x * nd;
        let mut m = u16::MAX;
        for (d, (&c, agg_v)) in c_sl.iter().zip(a_sl.iter_mut()).enumerate() {
            let v = u16::from(c);
            cur0[x_off + d] = v;
            cur1[x_off + d] = v;
            cur2[x_off + d] = v;
            *agg_v += v * 3;
            if v < m {
                m = v;
            }
        }
        min0[x] = m;
        min1[x] = m;
        min2[x] = m;
    }
}

fn step_3_paths_boundary_col_u16(
    c_sl: &[u8],
    a_sl: &mut [u16],
    bufs: &mut SgmPathBuffersU16<'_>,
    x: usize,
    params: SgmParams<u16>,
) {
    let SgmParams { w, nd, p1, p2, .. } = params;
    let x_off = x * nd;
    let [cur0, cur1, cur2] = bufs.cur;
    let [prev0, prev1, prev2] = bufs.prev;

    // Path 0 (vertical)
    let pmin0 = bufs.prev_min[0][x];
    bufs.cur_min[0][x] = sgm_step_u16(
        c_sl,
        &prev0[x_off..x_off + nd],
        pmin0,
        p1,
        pmin0 + p2,
        &mut cur0[x_off..x_off + nd],
        a_sl,
    );

    // Path 1: diagonal from left (DX = +1 => px = x - 1)
    bufs.cur_min[1][x] = if x > 0 {
        let p_off = (x - 1) * nd;
        let pmin1 = bufs.prev_min[1][x - 1];
        sgm_step_u16(
            c_sl,
            &prev1[p_off..p_off + nd],
            pmin1,
            p1,
            pmin1 + p2,
            &mut cur1[x_off..x_off + nd],
            a_sl,
        )
    } else {
        seed_single_path_u16(c_sl, &mut cur1[x_off..x_off + nd], a_sl)
    };

    // Path 2: diagonal from right (DX = -1 => px = x + 1)
    bufs.cur_min[2][x] = if x + 1 < w {
        let p_off = (x + 1) * nd;
        let pmin2 = bufs.prev_min[2][x + 1];
        sgm_step_u16(
            c_sl,
            &prev2[p_off..p_off + nd],
            pmin2,
            p1,
            pmin2 + p2,
            &mut cur2[x_off..x_off + nd],
            a_sl,
        )
    } else {
        seed_single_path_u16(c_sl, &mut cur2[x_off..x_off + nd], a_sl)
    };
}

fn aggregate_horizontal_row_u16(
    cost_row: &[u8],
    agg_row: &mut [u16],
    prev: &mut [u16],
    cur: &mut [u16],
    params: SgmParams<u16>,
) {
    let SgmParams { w, nd, p1, p2, .. } = params;
    agg_row.fill(0);
    // Left -> Right (+1, 0)
    let mut pmin = u16::MAX;
    for d in 0..nd {
        let v = u16::from(cost_row[d]);
        prev[d] = v;
        agg_row[d] = v;
        if v < pmin {
            pmin = v;
        }
    }
    for x in 1..w {
        let off = x * nd;
        let c_other = pmin + p2;
        pmin = sgm_step_u16(
            &cost_row[off..off + nd],
            prev,
            pmin,
            p1,
            c_other,
            cur,
            &mut agg_row[off..off + nd],
        );
        prev.swap_with_slice(cur);
    }
    // Right -> Left (-1, 0)
    let last_off = (w - 1) * nd;
    pmin = u16::MAX;
    for d in 0..nd {
        let v = u16::from(cost_row[last_off + d]);
        prev[d] = v;
        agg_row[last_off + d] += v;
        if v < pmin {
            pmin = v;
        }
    }
    for x in (0..w - 1).rev() {
        let off = x * nd;
        let c_other = pmin + p2;
        pmin = sgm_step_u16(
            &cost_row[off..off + nd],
            prev,
            pmin,
            p1,
            c_other,
            cur,
            &mut agg_row[off..off + nd],
        );
        prev.swap_with_slice(cur);
    }
}

fn aggregate_horizontal_u16(cost: &[u8], agg: &mut [u16], params: SgmParams<u16>) {
    let SgmParams { w, nd, .. } = params;
    let row_stride = w * nd;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
        agg,
        row_stride,
        |y, agg_row| {
            let cost_row = &cost[y * row_stride..(y + 1) * row_stride];
            if nd <= 256 {
                let mut prev = [0u16; 256];
                let mut cur = [0u16; 256];
                aggregate_horizontal_row_u16(
                    cost_row,
                    agg_row,
                    &mut prev[..nd],
                    &mut cur[..nd],
                    params,
                );
            } else {
                let mut prev = vec![0u16; nd];
                let mut cur = vec![0u16; nd];
                aggregate_horizontal_row_u16(cost_row, agg_row, &mut prev, &mut cur, params);
            }
        },
    );
}

/// Fused 3-path vertical+diagonal SGM pass (`DX in {0, +1, -1}` for a fixed `DY in {+1, -1}`).
///
/// Streams through `cost` and `agg` once instead of three times (3× DRAM bandwidth reduction).
fn aggregate_3_paths_u16<const DY: isize>(
    cost: &[u8],
    agg: &mut [u16],
    bufs: &mut SgmPathBuffersU16<'_>,
    params: SgmParams<u16>,
) {
    let SgmParams { w, h, nd, p1, p2 } = params;
    let row_stride = w * nd;
    for yi in 0..h {
        let y = if DY > 0 { yi } else { h - 1 - yi };
        let row_base = y * row_stride;
        if yi == 0 {
            init_3_paths_first_row_u16(
                &cost[row_base..row_base + row_stride],
                &mut agg[row_base..row_base + row_stride],
                bufs.cur,
                bufs.cur_min,
                nd,
            );
        } else {
            for x in 0..w {
                let x_off = x * nd;
                let base = row_base + x_off;
                let c_sl = &cost[base..base + nd];
                let a_sl = &mut agg[base..base + nd];

                if x > 0 && x + 1 < w {
                    let [cur0, cur1, cur2] = bufs.cur;
                    let [prev0, prev1, prev2] = bufs.prev;
                    let mins = sgm_step_3paths_u16(
                        c_sl,
                        Prev3Paths {
                            slices: [
                                &prev0[x_off..x_off + nd],
                                &prev1[x_off - nd..x_off],
                                &prev2[x_off + nd..x_off + 2 * nd],
                            ],
                            mins: [
                                bufs.prev_min[0][x],
                                bufs.prev_min[1][x - 1],
                                bufs.prev_min[2][x + 1],
                            ],
                        },
                        (p1, p2),
                        [
                            &mut cur0[x_off..x_off + nd],
                            &mut cur1[x_off..x_off + nd],
                            &mut cur2[x_off..x_off + nd],
                        ],
                        a_sl,
                    );
                    bufs.cur_min[0][x] = mins[0];
                    bufs.cur_min[1][x] = mins[1];
                    bufs.cur_min[2][x] = mins[2];
                } else {
                    step_3_paths_boundary_col_u16(c_sl, a_sl, bufs, x, params);
                }
            }
        }
        core::mem::swap(bufs.prev, bufs.cur);
        core::mem::swap(bufs.prev_min, bufs.cur_min);
    }
}

fn aggregate_8_paths_u16(
    cost: &[u8],
    agg: &mut [u16],
    bufs: &mut SgmPathBuffersU16<'_>,
    params: SgmParams<u16>,
) {
    // Horizontal paths (+1,0) & (-1,0) run in parallel across rows and initialize `agg`.
    aggregate_horizontal_u16(cost, agg, params);
    // Fused 3-path top-down `(0,+1), (+1,+1), (-1,+1)` and 3-path bottom-up `(0,-1), (+1,-1), (-1,-1)`.
    aggregate_3_paths_u16::<1>(cost, agg, bufs, params);
    aggregate_3_paths_u16::<-1>(cost, agg, bufs, params);
}

fn aggregate_path_u32<const DX: isize, const DY: isize>(
    cost: &[u8],
    agg: &mut [u32],
    bufs: &mut SgmPathBuffersU32<'_>,
    params: SgmParams<u32>,
) {
    let SgmParams { w, h, nd, p1, p2 } = params;
    for yi in 0..h {
        let y = if DY >= 0 { yi } else { h - 1 - yi };
        for xi in 0..w {
            let x = if DX >= 0 { xi } else { w - 1 - xi };
            let px = x as isize - DX;
            let py = y as isize - DY;
            let base = (y * w + x) * nd;
            let x_off = x * nd;
            if px < 0 || py < 0 || px >= w as isize || py >= h as isize {
                for d in 0..nd {
                    let v = u32::from(cost[base + d]);
                    bufs.cur[x_off + d] = v;
                    agg[base + d] = agg[base + d].saturating_add(v);
                }
                continue;
            }
            let p_off = px as usize * nd;
            let prev_slice = if DY == 0 {
                bufs.src[..nd].copy_from_slice(&bufs.cur[p_off..p_off + nd]);
                &bufs.src[..nd]
            } else {
                &bufs.prev[p_off..p_off + nd]
            };
            let mut pmin = u32::MAX;
            for &pv in prev_slice {
                if pv < pmin {
                    pmin = pv;
                }
            }
            let c_other = pmin.saturating_add(p2);
            for d in 0..nd {
                let c0 = prev_slice[d];
                let c_m = if d > 0 {
                    prev_slice[d - 1].saturating_add(p1)
                } else {
                    u32::MAX
                };
                let c_p = if d + 1 < nd {
                    prev_slice[d + 1].saturating_add(p1)
                } else {
                    u32::MAX
                };
                let best_prev = c0.min(c_m).min(c_p).min(c_other);
                let v = u32::from(cost[base + d]).saturating_add(best_prev - pmin);
                bufs.cur[x_off + d] = v;
                agg[base + d] = agg[base + d].saturating_add(v);
            }
        }
        core::mem::swap(bufs.prev, bufs.cur);
    }
}

fn aggregate_8_paths_u32(
    cost: &[u8],
    agg: &mut [u32],
    bufs: &mut SgmPathBuffersU32<'_>,
    params: SgmParams<u32>,
) {
    agg.fill(0);
    macro_rules! pass {
        ($dx:expr, $dy:expr) => {
            aggregate_path_u32::<$dx, $dy>(cost, agg, bufs, params);
        };
    }
    pass!(1, 0);
    pass!(-1, 0);
    pass!(0, 1);
    pass!(0, -1);
    pass!(1, 1);
    pass!(-1, 1);
    pass!(1, -1);
    pass!(-1, -1);
}

fn wta_subpixel_u16_into(agg: &[u16], w: usize, nd: usize, min_disp: usize, out: &mut [f32]) {
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(out, w, |y, out_row| {
        let row_base = y * w * nd;
        for (x, slot) in out_row.iter_mut().enumerate().take(w) {
            let base = row_base + x * nd;
            let slice = &agg[base..base + nd];
            let mut best_d = 0usize;
            let mut best_c = u16::MAX;
            for (d, &v) in slice.iter().enumerate() {
                if v < best_c {
                    best_c = v;
                    best_d = d;
                }
            }
            let mut sub = best_d as f32;
            if best_d > 0 && best_d + 1 < nd {
                let cm = f32::from(slice[best_d - 1]);
                let c0 = f32::from(slice[best_d]);
                let cp = f32::from(slice[best_d + 1]);
                let denom = 2.0 * (cm - 2.0 * c0 + cp);
                if denom.abs() > 1e-6 {
                    sub += ((cm - cp) / denom).clamp(-0.5, 0.5);
                }
            }
            *slot = min_disp as f32 + sub;
        }
    });
}

fn wta_subpixel_u32_into(agg: &[u32], w: usize, nd: usize, min_disp: usize, out: &mut [f32]) {
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(out, w, |y, out_row| {
        let row_base = y * w * nd;
        for (x, slot) in out_row.iter_mut().enumerate().take(w) {
            let base = row_base + x * nd;
            let slice = &agg[base..base + nd];
            let mut best_d = 0usize;
            let mut best_c = u32::MAX;
            for (d, &v) in slice.iter().enumerate() {
                if v < best_c {
                    best_c = v;
                    best_d = d;
                }
            }
            let mut sub = best_d as f32;
            if best_d > 0 && best_d + 1 < nd {
                let cm = slice[best_d - 1] as f32;
                let c0 = slice[best_d] as f32;
                let cp = slice[best_d + 1] as f32;
                let denom = 2.0 * (cm - 2.0 * c0 + cp);
                if denom.abs() > 1e-6 {
                    sub += ((cm - cp) / denom).clamp(-0.5, 0.5);
                }
            }
            *slot = min_disp as f32 + sub;
        }
    });
}

fn build_cost_left(cl: &[u32], cr: &[u32], cost: &mut [u8], w: usize, nd: usize, min_disp: usize) {
    let row_stride = w * nd;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        cost,
        row_stride,
        |y, cost_row| {
            cost_row.fill(24);
            let row = y * w;
            for x in min_disp..w {
                let lv = cl[row + x];
                let base = x * nd;
                let d_end = nd.min(x - min_disp + 1);
                for d in 0..d_end {
                    let rv = cr[row + (x - (min_disp + d))];
                    cost_row[base + d] = (lv ^ rv).count_ones() as u8;
                }
            }
        },
    );
}

fn build_cost_right(cl: &[u32], cr: &[u32], cost: &mut [u8], w: usize, nd: usize, min_disp: usize) {
    let row_stride = w * nd;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        cost,
        row_stride,
        |y, cost_row| {
            cost_row.fill(24);
            let row = y * w;
            for x in 0..w {
                if let Some(lx_min) = x.checked_add(min_disp)
                    && lx_min < w
                {
                    let rv = cr[row + x];
                    let base = x * nd;
                    let d_end = nd.min(w - lx_min);
                    for d in 0..d_end {
                        let lv = cl[row + lx_min + d];
                        cost_row[base + d] = (lv ^ rv).count_ones() as u8;
                    }
                }
            }
        },
    );
}

/// Compute subpixel rectified left-to-right disparity map via 8-path Census SGM using `ws`
/// to avoid per-frame allocations and halve peak memory.
///
/// Pixels failing the optional Left–Right consistency check (`lr_check_max_diff`) are marked
/// `f32::NAN`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn stereo_sgm_with_workspace(
    left: &GrayImage,
    right: &GrayImage,
    cfg: SgmConfig,
    ws: &mut SgmWorkspace,
) -> Vec<f32> {
    let w = left.width() as usize;
    let h = left.height() as usize;
    let nd = cfg.num_disp;
    let Some(px_count) = w.checked_mul(h) else {
        return Vec::new();
    };
    if w == 0 || h == 0 || nd == 0 || right.dimensions() != left.dimensions() {
        return vec![f32::NAN; px_count];
    }
    let Some(vol) = px_count.checked_mul(nd) else {
        return vec![f32::NAN; px_count];
    };
    let Some(row_nd) = w.checked_mul(nd) else {
        return vec![f32::NAN; px_count];
    };
    let use_u16 = cfg.p1 <= 4_000 && cfg.p2 <= 4_000;
    if !ensure_len(&mut ws.census_l, px_count)
        || !ensure_len(&mut ws.census_r, px_count)
        || !ensure_len(&mut ws.cost, vol)
    {
        return vec![f32::NAN; px_count];
    }
    if use_u16 {
        if !ws.agg_u32.is_empty() {
            ws.agg_u32.clear();
            ws.agg_u32.shrink_to_fit();
        }
        if !ensure_len(&mut ws.agg_u16, vol)
            || !ws.prev_u16.iter_mut().all(|b| ensure_len(b, row_nd))
            || !ws.cur_u16.iter_mut().all(|b| ensure_len(b, row_nd))
            || !ws.prev_min_u16.iter_mut().all(|b| ensure_len(b, w))
            || !ws.cur_min_u16.iter_mut().all(|b| ensure_len(b, w))
        {
            return vec![f32::NAN; px_count];
        }
    } else {
        if !ws.agg_u16.is_empty() {
            ws.agg_u16.clear();
            ws.agg_u16.shrink_to_fit();
        }
        if !ensure_len(&mut ws.agg_u32, vol)
            || !ensure_len(&mut ws.prev_u32, row_nd)
            || !ensure_len(&mut ws.cur_u32, row_nd)
            || !ensure_len(&mut ws.src_u32, nd)
        {
            return vec![f32::NAN; px_count];
        }
    }

    census_5x5_into(left, &mut ws.census_l[..px_count]);
    census_5x5_into(right, &mut ws.census_r[..px_count]);
    let cl = &ws.census_l[..px_count];
    let cr = &ws.census_r[..px_count];
    build_cost_left(cl, cr, &mut ws.cost[..vol], w, nd, cfg.min_disp);

    let mut disp_l = vec![f32::NAN; px_count];
    if use_u16 {
        let mut bufs = SgmPathBuffersU16 {
            prev: &mut ws.prev_u16,
            cur: &mut ws.cur_u16,
            prev_min: &mut ws.prev_min_u16,
            cur_min: &mut ws.cur_min_u16,
        };
        let params = SgmParams {
            w,
            h,
            nd,
            p1: cfg.p1 as u16,
            p2: cfg.p2 as u16,
        };
        aggregate_8_paths_u16(&ws.cost[..vol], &mut ws.agg_u16[..vol], &mut bufs, params);
        wta_subpixel_u16_into(&ws.agg_u16[..vol], w, nd, cfg.min_disp, &mut disp_l);
    } else {
        let mut bufs = SgmPathBuffersU32 {
            prev: &mut ws.prev_u32,
            cur: &mut ws.cur_u32,
            src: &mut ws.src_u32[..nd],
        };
        let params = SgmParams {
            w,
            h,
            nd,
            p1: cfg.p1,
            p2: cfg.p2,
        };
        aggregate_8_paths_u32(&ws.cost[..vol], &mut ws.agg_u32[..vol], &mut bufs, params);
        wta_subpixel_u32_into(&ws.agg_u32[..vol], w, nd, cfg.min_disp, &mut disp_l);
    }

    if let Some(max_diff) = cfg.lr_check_max_diff {
        if !max_diff.is_finite() || max_diff < 0.0 || !ensure_len(&mut ws.disp_r, px_count) {
            disp_l.fill(f32::NAN);
            return disp_l;
        }
        build_cost_right(cl, cr, &mut ws.cost[..vol], w, nd, cfg.min_disp);
        let disp_r = &mut ws.disp_r[..px_count];
        if use_u16 {
            let mut bufs = SgmPathBuffersU16 {
                prev: &mut ws.prev_u16,
                cur: &mut ws.cur_u16,
                prev_min: &mut ws.prev_min_u16,
                cur_min: &mut ws.cur_min_u16,
            };
            let params = SgmParams {
                w,
                h,
                nd,
                p1: cfg.p1 as u16,
                p2: cfg.p2 as u16,
            };
            aggregate_8_paths_u16(&ws.cost[..vol], &mut ws.agg_u16[..vol], &mut bufs, params);
            wta_subpixel_u16_into(&ws.agg_u16[..vol], w, nd, cfg.min_disp, disp_r);
        } else {
            let mut bufs = SgmPathBuffersU32 {
                prev: &mut ws.prev_u32,
                cur: &mut ws.cur_u32,
                src: &mut ws.src_u32[..nd],
            };
            let params = SgmParams {
                w,
                h,
                nd,
                p1: cfg.p1,
                p2: cfg.p2,
            };
            aggregate_8_paths_u32(&ws.cost[..vol], &mut ws.agg_u32[..vol], &mut bufs, params);
            wta_subpixel_u32_into(&ws.agg_u32[..vol], w, nd, cfg.min_disp, disp_r);
        }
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
    disp_l
}

/// Compute subpixel rectified left-to-right disparity map via 8-path Census SGM.
///
/// Pixels failing the optional Left–Right consistency check (`lr_check_max_diff`) are marked
/// `f32::NAN`.
#[must_use]
pub fn stereo_sgm(left: &GrayImage, right: &GrayImage, cfg: SgmConfig) -> Vec<f32> {
    let mut ws = SgmWorkspace::default();
    stereo_sgm_with_workspace(left, right, cfg, &mut ws)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn sgm_recovers_constant_disparity_on_textured_pair() {
        let (w, h, gt_d) = (64u32, 48u32, 6i32);
        let tex = |x: i32, y: i32| -> u8 {
            let v = 127.0
                + 60.0 * (f64::from(x) * 0.41).sin() * (f64::from(y) * 0.37).cos()
                + 45.0 * (f64::from(x) * 0.73 + f64::from(y) * 0.29).cos();
            v.round().clamp(0.0, 255.0) as u8
        };
        let mut l = vec![0u8; (w * h) as usize];
        let mut r = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                l[(y * w + x) as usize] = tex(x as i32, y as i32);
                r[(y * w + x) as usize] = tex(x as i32 + gt_d, y as i32);
            }
        }
        let disp = stereo_sgm(
            &GrayImage::from_raw(w, h, l).unwrap(),
            &GrayImage::from_raw(w, h, r).unwrap(),
            SgmConfig {
                min_disp: 0,
                num_disp: 16,
                ..SgmConfig::default()
            },
        );
        let mut ok = 0usize;
        let mut total = 0usize;
        for y in 4..h as usize - 4 {
            for x in 16..w as usize - 4 {
                let d = disp[y * w as usize + x];
                if d.is_finite() {
                    total += 1;
                    if (d - gt_d as f32).abs() < 0.75 {
                        ok += 1;
                    }
                }
            }
        }
        assert!(total > 0 && ok * 10 >= total * 9, "ok={ok}/{total}");
    }

    #[test]
    fn sgm_zero_num_disp_and_large_penalties_safe() {
        let img = GrayImage::from_pixel(16, 16, &[128]).unwrap();
        let disp = stereo_sgm(
            &img,
            &img,
            SgmConfig {
                min_disp: 0,
                num_disp: 0,
                ..SgmConfig::default()
            },
        );
        assert_eq!(disp.len(), 256);
        assert!(disp.iter().all(|d| d.is_nan()));

        let disp_hi = stereo_sgm(
            &img,
            &img,
            SgmConfig {
                min_disp: 0,
                num_disp: 4,
                p1: u32::MAX / 2,
                p2: u32::MAX / 2,
                ..SgmConfig::default()
            },
        );
        assert_eq!(disp_hi.len(), 256);
    }

    #[test]
    fn round4_sgm_invalid_lr_check_and_overflow_safe() {
        let img = GrayImage::from_pixel(8, 8, &[100]).unwrap();
        let disp_nan = stereo_sgm(
            &img,
            &img,
            SgmConfig {
                min_disp: 0,
                num_disp: 4,
                lr_check_max_diff: Some(f32::NAN),
                ..SgmConfig::default()
            },
        );
        assert!(disp_nan.iter().all(|d| d.is_nan()));
        let disp_ovf = stereo_sgm(
            &img,
            &img,
            SgmConfig {
                min_disp: 0,
                num_disp: usize::MAX,
                ..SgmConfig::default()
            },
        );
        assert_eq!(disp_ovf.len(), 64);
        assert!(disp_ovf.iter().all(|d| d.is_nan()));
    }

    #[test]
    fn sgm_workspace_matches_bitwise_across_sizes() {
        let mut ws = SgmWorkspace::default();
        for (w, h, nd) in [
            (24u32, 16u32, 8usize),
            (16u32, 12u32, 4usize),
            (32u32, 20u32, 12usize),
        ] {
            let l: Vec<u8> = (0..(w * h))
                .map(|i| ((i.wrapping_mul(37) ^ (i >> 2)) & 255) as u8)
                .collect();
            let r: Vec<u8> = (0..(w * h))
                .map(|i| ((i.wrapping_mul(37).wrapping_add(13) ^ (i >> 2)) & 255) as u8)
                .collect();
            let li = GrayImage::from_raw(w, h, l).unwrap();
            let ri = GrayImage::from_raw(w, h, r).unwrap();
            let cfg = SgmConfig {
                min_disp: 0,
                num_disp: nd,
                ..SgmConfig::default()
            };
            let a = stereo_sgm(&li, &ri, cfg);
            let b = stereo_sgm_with_workspace(&li, &ri, cfg, &mut ws);
            assert_eq!(
                a.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                b.iter().copied().map(f32::to_bits).collect::<Vec<_>>()
            );
        }
    }

    fn make_sgm_parity_pair(w: u32, h: u32) -> (GrayImage, GrayImage) {
        let l: Vec<u8> = (0..(w * h))
            .map(|i| ((i.wrapping_mul(53).wrapping_add(17)) & 255) as u8)
            .collect();
        let r: Vec<u8> = (0..(w * h))
            .map(|i| ((i.wrapping_mul(53).wrapping_add(29)) & 255) as u8)
            .collect();
        (
            GrayImage::from_raw(w, h, l).unwrap(),
            GrayImage::from_raw(w, h, r).unwrap(),
        )
    }

    #[test]
    fn sgm_u16_fused_matches_u32_reference_bitwise() {
        let (w, h) = (31u32, 23u32);
        let (li, ri) = make_sgm_parity_pair(w, h);
        let (wu, hu) = (w as usize, h as usize);
        let mut cl = vec![0u32; wu * hu];
        let mut cr = vec![0u32; wu * hu];
        census_5x5_into(&li, &mut cl);
        census_5x5_into(&ri, &mut cr);

        // Direct bitwise parity between fused u16 aggregation and u32 reference across
        // standard and max-threshold (4000, 4000) penalties and nd in {1, 2, 17}.
        for (nd, p1, p2) in [
            (1usize, 4u32, 24u32),
            (2, 4, 24),
            (17, 4, 24),
            (9, 4_000, 4_000),
        ] {
            let vol = wu * hu * nd;
            let mut cost = vec![0u8; vol];
            build_cost_left(&cl, &cr, &mut cost, wu, nd, 0);

            let mut agg16 = vec![0u16; vol];
            let mut prev16 = [
                vec![0u16; wu * nd],
                vec![0u16; wu * nd],
                vec![0u16; wu * nd],
            ];
            let mut cur16 = [
                vec![0u16; wu * nd],
                vec![0u16; wu * nd],
                vec![0u16; wu * nd],
            ];
            let mut pmin16 = [vec![0u16; wu], vec![0u16; wu], vec![0u16; wu]];
            let mut cmin16 = [vec![0u16; wu], vec![0u16; wu], vec![0u16; wu]];
            let mut bufs16 = SgmPathBuffersU16 {
                prev: &mut prev16,
                cur: &mut cur16,
                prev_min: &mut pmin16,
                cur_min: &mut cmin16,
            };
            aggregate_8_paths_u16(
                &cost,
                &mut agg16,
                &mut bufs16,
                SgmParams {
                    w: wu,
                    h: hu,
                    nd,
                    p1: p1 as u16,
                    p2: p2 as u16,
                },
            );

            let mut agg32 = vec![0u32; vol];
            let mut prev32 = vec![0u32; wu * nd];
            let mut cur32 = vec![0u32; wu * nd];
            let mut src32 = vec![0u32; nd];
            let mut bufs32 = SgmPathBuffersU32 {
                prev: &mut prev32,
                cur: &mut cur32,
                src: &mut src32,
            };
            aggregate_8_paths_u32(
                &cost,
                &mut agg32,
                &mut bufs32,
                SgmParams {
                    w: wu,
                    h: hu,
                    nd,
                    p1,
                    p2,
                },
            );

            for (i, (&a16, &a32)) in agg16.iter().zip(agg32.iter()).enumerate() {
                assert_eq!(
                    u32::from(a16),
                    a32,
                    "u16 vs u32 mismatch at idx={i} (nd={nd}, p1={p1}, p2={p2})"
                );
            }
        }
    }

    #[test]
    fn sgm_mode_switch_and_degenerate_boundaries() {
        let (li, ri) = make_sgm_parity_pair(31, 23);
        // Mode-switch boundary (`p2 = 4000` -> `p2 = 4001`) releases inactive buffer cleanly,
        // and degenerate `w == 1` / `h == 1` / `num_disp == 1` inputs never panic.
        let mut ws = SgmWorkspace::default();
        let d4000 = stereo_sgm_with_workspace(
            &li,
            &ri,
            SgmConfig {
                num_disp: 8,
                p1: 4_000,
                p2: 4_000,
                ..SgmConfig::default()
            },
            &mut ws,
        );
        assert!(!ws.agg_u16.is_empty() && ws.agg_u32.is_empty());
        let d4001 = stereo_sgm_with_workspace(
            &li,
            &ri,
            SgmConfig {
                num_disp: 8,
                p1: 4_000,
                p2: 4_001,
                ..SgmConfig::default()
            },
            &mut ws,
        );
        assert!(ws.agg_u16.is_empty() && !ws.agg_u32.is_empty());
        assert_eq!(d4000.len(), d4001.len());

        let col_img = GrayImage::from_pixel(1, 5, &[42]).unwrap();
        let row_img = GrayImage::from_pixel(5, 1, &[42]).unwrap();
        assert_eq!(
            stereo_sgm(
                &col_img,
                &col_img,
                SgmConfig {
                    num_disp: 1,
                    ..SgmConfig::default()
                }
            )
            .len(),
            5
        );
        assert_eq!(
            stereo_sgm(
                &row_img,
                &row_img,
                SgmConfig {
                    num_disp: 1,
                    ..SgmConfig::default()
                }
            )
            .len(),
            5
        );
    }
}
