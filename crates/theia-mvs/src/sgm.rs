//! Rectified 8-path Semi-Global Matching (`SGM`) with 5×5 Census transform, scanline DP,
//! parabolic subpixel refinement, and optional Left–Right consistency check.

use theia_core::GrayImage;

/// Subpixel disparity refinement model used after Winner-Takes-All selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SgmSubpixelMode {
    /// Classical 3-point parabolic fit.
    #[default]
    Parabolic,
    /// Equiangular / symmetric-V interpolation (Haller & Nedevschi, CVPR 2012) to eliminate
    /// parabolic pixel-locking bias.
    Equiangular,
}

/// Edge-gradient guide mode for Hirschmüller edge-adaptive `P2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SgmEdgeMode {
    /// Classical linear intensity difference `|I(p) - I(q)|`.
    #[default]
    LinearIntensity,
    /// Weber–Fechner log-luminance difference `|L(p) - L(q)|` (`L(I) = ln(I / 16 + 1)`),
    /// preserving depth-boundary relaxation inside dark shadows invariant to multiplicative
    /// illumination attenuation.
    WeberLog,
}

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
    /// Weight (`0..=2`) for truncated absolute-difference (`AD`) term combined with 5×5 Census.
    /// `0` uses pure 5×5 Census (`0..=24`); `> 0` adds `min(|I_L - I_R| / 4, 24) * ad_weight.min(2)`.
    pub ad_weight: u8,
    /// Gradient scale for Hirschmüller edge-adaptive `P2` (`0` = fixed `P2`).
    /// When `> 0`, `P2_eff(p, q) = max(P1, round(P2 / (1 + |I(p) - I(q)| / edge_grad_scale)))`.
    pub edge_grad_scale: u8,
    /// Apply a 3×3 valid-neighbor median filter after L–R check (preserves `NAN` occlusions).
    pub median_filter: bool,
    /// Minimum connected-component size for speckle removal (`0` disables speckle filtering).
    pub speckle_window: usize,
    /// Maximum disparity difference between adjacent pixels within one speckle component.
    pub speckle_range: f32,
    /// Use 9×7 Census transform (`u64`, 62 bits) instead of 5×5 (`u32`, 24 bits).
    pub census_9x7: bool,
    /// Use symmetric Birchfield–Tomasi (PAMI 1998) sampling-insensitive pixel dissimilarity
    /// for the `AD` term instead of raw `|I_L - I_R|`.
    pub birchfield_tomasi: bool,
    /// Subpixel disparity refinement mode.
    pub subpixel_mode: SgmSubpixelMode,
    /// Intensity sigma for bilateral-weighted 3×3 median filter (`0.0` = unweighted median).
    pub median_sigma_i: f32,
    /// Edge-gradient guide mode for Hirschmüller edge-adaptive `P2`.
    pub edge_mode: SgmEdgeMode,
    /// Optional Hirschmüller WTA uniqueness margin percentage (`0` = disabled; e.g. `5..=15`
    /// rejects ambiguous pixels whose best non-adjacent disparity `|d - d*| > 1` is within
    /// `uniqueness_ratio%` of the winning aggregated cost).
    pub uniqueness_ratio: u8,
}

impl Default for SgmConfig {
    fn default() -> Self {
        Self {
            min_disp: 0,
            num_disp: 32,
            p1: 4,
            p2: 24,
            lr_check_max_diff: Some(1.5),
            ad_weight: 0,
            edge_grad_scale: 0,
            median_filter: false,
            speckle_window: 0,
            speckle_range: 1.5,
            census_9x7: false,
            birchfield_tomasi: false,
            subpixel_mode: SgmSubpixelMode::Parabolic,
            median_sigma_i: 0.0,
            edge_mode: SgmEdgeMode::LinearIntensity,
            uniqueness_ratio: 0,
        }
    }
}

impl SgmConfig {
    /// High-quality preset enabling 5×5 Census + truncated AD, Weber–Fechner shadow-invariant
    /// edge-adaptive `P2`, 5% Hirschmüller uniqueness filtering, equiangular subpixel refinement
    /// (Haller & Nedevschi, CVPR 2012), bilateral 3×3 median, and speckle filtering.
    /// `census_9x7` and `birchfield_tomasi` remain opt-in flags.
    #[must_use]
    pub const fn high_quality() -> Self {
        Self {
            min_disp: 0,
            num_disp: 32,
            p1: 12,
            p2: 72,
            lr_check_max_diff: Some(1.5),
            ad_weight: 2,
            edge_grad_scale: 4,
            median_filter: true,
            speckle_window: 48,
            speckle_range: 1.5,
            census_9x7: false,
            birchfield_tomasi: false,
            subpixel_mode: SgmSubpixelMode::Equiangular,
            median_sigma_i: 15.0,
            edge_mode: SgmEdgeMode::WeberLog,
            uniqueness_ratio: 5,
        }
    }
}

/// Reusable scratch buffers for [`stereo_sgm_with_workspace`].
///
/// Stores the compact `u8` matching cost volume (`<= 110`) and uses `u16` aggregation whenever
/// `p1 <= 4_000 && p2 <= 4_000` (guaranteeing overflow-free intermediate sums `<= 32_880 <= u16::MAX`,
/// halving peak RAM vs `u32` aggregation, and doubling SIMD lane width), falling back to `u32` only
/// for extreme penalty settings (`p1 > 4_000 || p2 > 4_000`).
#[derive(Clone, Debug, Default)]
pub struct SgmWorkspace {
    pub(crate) census_l: Vec<u32>,
    pub(crate) census_r: Vec<u32>,
    pub(crate) census_l_u64: Vec<u64>,
    pub(crate) census_r_u64: Vec<u64>,
    pub(crate) bt_min_l: Vec<u16>,
    pub(crate) bt_max_l: Vec<u16>,
    pub(crate) bt_min_r: Vec<u16>,
    pub(crate) bt_max_r: Vec<u16>,
    pub(crate) cost: Vec<u8>,
    pub(crate) agg_u16: Vec<u16>,
    pub(crate) prev_u16: [Vec<u16>; 3],
    pub(crate) cur_u16: [Vec<u16>; 3],
    pub(crate) prev_min_u16: [Vec<u16>; 3],
    pub(crate) cur_min_u16: [Vec<u16>; 3],
    pub(crate) agg_u32: Vec<u32>,
    pub(crate) prev_u32: Vec<u32>,
    pub(crate) cur_u32: Vec<u32>,
    pub(crate) src_u32: Vec<u32>,
    pub(crate) disp_r: Vec<f32>,
    pub(crate) log_guide: Vec<u8>,
    pub(crate) median_buf: Vec<f32>,
    pub(crate) speckle_labels: Vec<u32>,
    pub(crate) speckle_queue: Vec<usize>,
}

fn build_p2_lut_u32(p1: u32, p2: u32, edge_grad_scale: u8) -> [u32; 256] {
    if edge_grad_scale == 0 {
        return [p2; 256];
    }
    let scale = f64::from(edge_grad_scale);
    let p2_f = f64::from(p2);
    let mut lut = [p2; 256];
    for (diff, slot) in lut.iter_mut().enumerate() {
        let denom = 1.0 + (diff as f64) / scale;
        let v = (p2_f / denom).round().clamp(0.0, p2_f) as u32;
        *slot = v.max(p1);
    }
    lut
}

fn build_p2_lut_u16(p1: u32, p2: u32, edge_grad_scale: u8) -> [u16; 256] {
    let lut32 = build_p2_lut_u32(p1, p2, edge_grad_scale);
    core::array::from_fn(|i| lut32[i] as u16)
}

pub(crate) fn ensure_len<T: Copy + Default>(buf: &mut Vec<T>, len: usize) -> bool {
    if buf.len() < len {
        let extra = len - buf.len();
        if buf.try_reserve_exact(extra).is_err() {
            return false;
        }
        buf.resize(len, T::default());
    }
    true
}

pub(crate) fn census_5x5_into(img: &GrayImage, out: &mut [u32]) {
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
struct SgmParams<'a, T> {
    w: usize,
    h: usize,
    nd: usize,
    p1: T,
    p2: T,
    ref_raw: &'a [u8],
    p2_lut: &'a [T; 256],
    adaptive_p2: bool,
}

impl<T: Copy> SgmParams<'_, T> {
    #[inline]
    fn p2_at(&self, cur_idx: usize, prev_idx: usize) -> T {
        if self.adaptive_p2 {
            self.p2_lut[usize::from(self.ref_raw[cur_idx].abs_diff(self.ref_raw[prev_idx]))]
        } else {
            self.p2
        }
    }
}

#[derive(Clone, Copy)]
struct Prev3Paths<'a> {
    slices: [&'a [u16]; 3],
    mins: [u16; 3],
    p2s: [u16; 3],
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
    p1: u16,
    cur: [&mut [u16]; 3],
    agg_dst: &mut [u16],
) -> [u16; 3] {
    let [prev0, prev1, prev2] = prev.slices;
    let [pmin0, pmin1, pmin2] = prev.mins;
    let [p2_0, p2_1, p2_2] = prev.p2s;
    let [cur0, cur1, cur2] = cur;
    let nd = c_slice.len();
    let co0 = pmin0 + p2_0;
    let co1 = pmin1 + p2_1;
    let co2 = pmin2 + p2_2;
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
    y: usize,
    py: usize,
    x: usize,
    params: SgmParams<'_, u16>,
) {
    let w = params.w;
    let nd = params.nd;
    let p1 = params.p1;
    let x_off = x * nd;
    let cur_px = y * w + x;
    let prev_row_px = py * w;
    let [cur0, cur1, cur2] = bufs.cur;
    let [prev0, prev1, prev2] = bufs.prev;

    // Path 0 (vertical)
    let pmin0 = bufs.prev_min[0][x];
    let p2_0 = params.p2_at(cur_px, prev_row_px + x);
    bufs.cur_min[0][x] = sgm_step_u16(
        c_sl,
        &prev0[x_off..x_off + nd],
        pmin0,
        p1,
        pmin0 + p2_0,
        &mut cur0[x_off..x_off + nd],
        a_sl,
    );

    // Path 1: diagonal from left (DX = +1 => px = x - 1)
    bufs.cur_min[1][x] = if x > 0 {
        let p_off = (x - 1) * nd;
        let pmin1 = bufs.prev_min[1][x - 1];
        let p2_1 = params.p2_at(cur_px, prev_row_px + (x - 1));
        sgm_step_u16(
            c_sl,
            &prev1[p_off..p_off + nd],
            pmin1,
            p1,
            pmin1 + p2_1,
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
        let p2_2 = params.p2_at(cur_px, prev_row_px + (x + 1));
        sgm_step_u16(
            c_sl,
            &prev2[p_off..p_off + nd],
            pmin2,
            p1,
            pmin2 + p2_2,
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
    y: usize,
    params: SgmParams<'_, u16>,
) {
    let w = params.w;
    let nd = params.nd;
    let p1 = params.p1;
    let row_px = y * w;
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
        let c_other = pmin + params.p2_at(row_px + x, row_px + x - 1);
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
        let c_other = pmin + params.p2_at(row_px + x, row_px + x + 1);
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

fn aggregate_horizontal_u16(cost: &[u8], agg: &mut [u16], params: SgmParams<'_, u16>) {
    let w = params.w;
    let nd = params.nd;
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
                    y,
                    params,
                );
            } else {
                let mut prev = vec![0u16; nd];
                let mut cur = vec![0u16; nd];
                aggregate_horizontal_row_u16(cost_row, agg_row, &mut prev, &mut cur, y, params);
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
    params: SgmParams<'_, u16>,
) {
    let w = params.w;
    let h = params.h;
    let nd = params.nd;
    let p1 = params.p1;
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
            let py = if DY > 0 { y - 1 } else { y + 1 };
            let cur_row_px = y * w;
            let prev_row_px = py * w;
            for x in 0..w {
                let x_off = x * nd;
                let base = row_base + x_off;
                let c_sl = &cost[base..base + nd];
                let a_sl = &mut agg[base..base + nd];

                if x > 0 && x + 1 < w {
                    let cur_px = cur_row_px + x;
                    let p2s = [
                        params.p2_at(cur_px, prev_row_px + x),
                        params.p2_at(cur_px, prev_row_px + x - 1),
                        params.p2_at(cur_px, prev_row_px + x + 1),
                    ];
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
                            p2s,
                        },
                        p1,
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
                    step_3_paths_boundary_col_u16(c_sl, a_sl, bufs, y, py, x, params);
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
    params: SgmParams<'_, u16>,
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
    params: SgmParams<'_, u32>,
) {
    let w = params.w;
    let h = params.h;
    let nd = params.nd;
    let p1 = params.p1;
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
            let p2_eff = params.p2_at(y * w + x, py as usize * w + px as usize);
            let c_other = pmin.saturating_add(p2_eff);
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
    params: SgmParams<'_, u32>,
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

pub(crate) fn census_9x7_into(img: &GrayImage, out: &mut [u64]) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let raw = img.as_raw();
    if w == 0 || h == 0 {
        return;
    }
    let wi = w as isize;
    let hi = h as isize;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(out, w, |y, out_row| {
        let y_int = y >= 3 && y + 3 < h;
        let row_off = y * w;
        for (x, slot) in out_row.iter_mut().enumerate().take(w) {
            let center = raw[row_off + x];
            let mut bits = 0u64;
            let mut k = 0u32;
            if y_int && x >= 4 && x + 4 < w {
                for dy in -3_isize..=3 {
                    let srow = (y as isize + dy) as usize * w + x;
                    for dx in -4_isize..=4 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        if raw[(srow as isize + dx) as usize] < center {
                            bits |= 1u64 << k;
                        }
                        k += 1;
                    }
                }
            } else {
                for dy in -3_isize..=3 {
                    let ny = (y as isize + dy).clamp(0, hi - 1) as usize;
                    for dx in -4_isize..=4 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = (x as isize + dx).clamp(0, wi - 1) as usize;
                        if raw[ny * w + nx] < center {
                            bits |= 1u64 << k;
                        }
                        k += 1;
                    }
                }
            }
            *slot = bits;
        }
    });
}

pub(crate) fn precompute_bt_bounds_into(img: &GrayImage, min2: &mut [u16], max2: &mut [u16]) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let raw = img.as_raw();
    if w == 0 || h == 0 {
        return;
    }
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(min2, w, |y, min_row| {
        let row = y * w;
        for (x, slot) in min_row.iter_mut().enumerate().take(w) {
            let ic = u16::from(raw[row + x]);
            let il = if x > 0 {
                u16::from(raw[row + x - 1])
            } else {
                ic
            };
            let ir = if x + 1 < w {
                u16::from(raw[row + x + 1])
            } else {
                ic
            };
            let c2 = ic << 1;
            *slot = c2.min(ic + il).min(ic + ir);
        }
    });
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(max2, w, |y, max_row| {
        let row = y * w;
        for (x, slot) in max_row.iter_mut().enumerate().take(w) {
            let ic = u16::from(raw[row + x]);
            let il = if x > 0 {
                u16::from(raw[row + x - 1])
            } else {
                ic
            };
            let ir = if x + 1 < w {
                u16::from(raw[row + x + 1])
            } else {
                ic
            };
            let c2 = ic << 1;
            *slot = c2.max(ic + il).max(ic + ir);
        }
    });
}

pub(crate) fn fill_weber_log_guide(src: &[u8], dst: &mut [u8]) {
    let scale = 255.0_f64 / (1.0_f64 + 255.0 / 16.0).ln();
    let lut: [u8; 256] = core::array::from_fn(|i| {
        ((1.0_f64 + (i as f64) / 16.0).ln() * scale)
            .round()
            .clamp(0.0, 255.0) as u8
    });
    for (out, &v) in dst.iter_mut().zip(src) {
        *out = lut[usize::from(v)];
    }
}

#[inline]
fn birchfield_tomasi_u8(i_l: u8, min_l: u16, max_l: u16, i_r: u8, min_r: u16, max_r: u16) -> u8 {
    let l2 = u16::from(i_l) << 1;
    let r2 = u16::from(i_r) << 1;
    let dl = l2.saturating_sub(max_r).max(min_r.saturating_sub(l2));
    let dr = r2.saturating_sub(max_l).max(min_l.saturating_sub(r2));
    (dl.min(dr) >> 3).min(24) as u8
}

#[inline]
pub(crate) fn subpixel_offset(cm: f32, c0: f32, cp: f32, equiangular: bool) -> f32 {
    if equiangular {
        let dmax = (cm - c0).max(cp - c0);
        if dmax > 1e-6 {
            (0.5 * (cm - cp) / dmax).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        let denom = 2.0 * (cm - 2.0 * c0 + cp);
        if denom.abs() > 1e-6 {
            ((cm - cp) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    }
}

fn wta_subpixel_u16_into(
    agg: &[u16],
    w: usize,
    nd: usize,
    min_disp: usize,
    equiangular: bool,
    uniqueness_ratio: u8,
    out: &mut [f32],
) {
    let uniq_scale = 100u32 + u32::from(uniqueness_ratio);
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
            if uniqueness_ratio > 0 {
                let mut second_c = u16::MAX;
                for (d, &v) in slice.iter().enumerate() {
                    if d.abs_diff(best_d) > 1 && v < second_c {
                        second_c = v;
                    }
                }
                if second_c != u16::MAX
                    && u32::from(second_c) * 100 <= u32::from(best_c) * uniq_scale
                {
                    *slot = f32::NAN;
                    continue;
                }
            }
            let mut sub = best_d as f32;
            if best_d > 0 && best_d + 1 < nd {
                sub += subpixel_offset(
                    f32::from(slice[best_d - 1]),
                    f32::from(slice[best_d]),
                    f32::from(slice[best_d + 1]),
                    equiangular,
                );
            }
            *slot = min_disp as f32 + sub;
        }
    });
}

fn wta_subpixel_u32_into(
    agg: &[u32],
    w: usize,
    nd: usize,
    min_disp: usize,
    equiangular: bool,
    uniqueness_ratio: u8,
    out: &mut [f32],
) {
    let uniq_scale = 100u64 + u64::from(uniqueness_ratio);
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
            if uniqueness_ratio > 0 {
                let mut second_c = u32::MAX;
                for (d, &v) in slice.iter().enumerate() {
                    if d.abs_diff(best_d) > 1 && v < second_c {
                        second_c = v;
                    }
                }
                if second_c != u32::MAX
                    && u64::from(second_c) * 100 <= u64::from(best_c) * uniq_scale
                {
                    *slot = f32::NAN;
                    continue;
                }
            }
            let mut sub = best_d as f32;
            if best_d > 0 && best_d + 1 < nd {
                sub += subpixel_offset(
                    slice[best_d - 1] as f32,
                    slice[best_d] as f32,
                    slice[best_d + 1] as f32,
                    equiangular,
                );
            }
            *slot = min_disp as f32 + sub;
        }
    });
}

pub(crate) enum CensusSlice<'a> {
    C5x5(&'a [u32], &'a [u32]),
    C9x7(&'a [u64], &'a [u64]),
}

pub(crate) struct BtBounds<'a> {
    pub(crate) min_l: &'a [u16],
    pub(crate) max_l: &'a [u16],
    pub(crate) min_r: &'a [u16],
    pub(crate) max_r: &'a [u16],
}

pub(crate) struct CostInputs<'a> {
    pub(crate) census: CensusSlice<'a>,
    pub(crate) left_raw: &'a [u8],
    pub(crate) right_raw: &'a [u8],
    pub(crate) bt: Option<BtBounds<'a>>,
    pub(crate) w: usize,
    pub(crate) nd: usize,
    pub(crate) min_disp: usize,
    pub(crate) ad_weight: u8,
}

impl CostInputs<'_> {
    #[inline]
    pub(crate) fn fill_cost(&self) -> u8 {
        let ad_w = self.ad_weight.min(2);
        let max_c = match self.census {
            CensusSlice::C5x5(..) => 24u8,
            CensusSlice::C9x7(..) => 62u8,
        };
        max_c.saturating_add(24u8.saturating_mul(ad_w))
    }

    #[inline]
    pub(crate) fn ad_term(&self, li_idx: usize, ri_idx: usize, ad_w: u8) -> u8 {
        if ad_w == 0 {
            return 0;
        }
        let d = if let Some(ref bt) = self.bt {
            birchfield_tomasi_u8(
                self.left_raw[li_idx],
                bt.min_l[li_idx],
                bt.max_l[li_idx],
                self.right_raw[ri_idx],
                bt.min_r[ri_idx],
                bt.max_r[ri_idx],
            )
        } else {
            (self.left_raw[li_idx].abs_diff(self.right_raw[ri_idx]) / 4).min(24)
        };
        d * ad_w
    }
}

pub(crate) fn build_cost_left(inputs: &CostInputs<'_>, cost: &mut [u8]) {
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
                let d_end = inputs.nd.min(x - inputs.min_disp + 1);
                match inputs.census {
                    CensusSlice::C5x5(cl, cr) => {
                        let lv = cl[lx];
                        for d in 0..d_end {
                            let rx = row + (x - (inputs.min_disp + d));
                            let census = (lv ^ cr[rx]).count_ones() as u8;
                            cost_row[base + d] = census + inputs.ad_term(lx, rx, ad_w);
                        }
                    }
                    CensusSlice::C9x7(cl, cr) => {
                        let lv = cl[lx];
                        for d in 0..d_end {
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

pub(crate) fn build_cost_right(inputs: &CostInputs<'_>, cost: &mut [u8]) {
    let ad_w = inputs.ad_weight.min(2);
    let fill = inputs.fill_cost();
    let row_stride = inputs.w * inputs.nd;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        cost,
        row_stride,
        |y, cost_row| {
            cost_row.fill(fill);
            let row = y * inputs.w;
            for x in 0..inputs.w {
                if let Some(lx_min) = x.checked_add(inputs.min_disp)
                    && lx_min < inputs.w
                {
                    let rx = row + x;
                    let base = x * inputs.nd;
                    let d_end = inputs.nd.min(inputs.w - lx_min);
                    match inputs.census {
                        CensusSlice::C5x5(cl, cr) => {
                            let rv = cr[rx];
                            for d in 0..d_end {
                                let lx = row + lx_min + d;
                                let census = (cl[lx] ^ rv).count_ones() as u8;
                                cost_row[base + d] = census + inputs.ad_term(lx, rx, ad_w);
                            }
                        }
                        CensusSlice::C9x7(cl, cr) => {
                            let rv = cr[rx];
                            for d in 0..d_end {
                                let lx = row + lx_min + d;
                                let census = (cl[lx] ^ rv).count_ones() as u8;
                                cost_row[base + d] = census + inputs.ad_term(lx, rx, ad_w);
                            }
                        }
                    }
                }
            }
        },
    );
}

fn build_median_weight_lut(sigma_i: f32) -> [f32; 256] {
    if !sigma_i.is_finite() || sigma_i <= 0.0 {
        return [1.0; 256];
    }
    let inv_s = -1.0 / sigma_i;
    core::array::from_fn(|diff| ((diff as f32) * inv_s).exp())
}

pub(crate) fn median_filter_3x3_into(
    src: &[f32],
    guide: &[u8],
    sigma_i: f32,
    dst: &mut [f32],
    w: usize,
    h: usize,
) {
    let wi = w as isize;
    let hi = h as isize;
    let use_bilat = sigma_i.is_finite() && sigma_i > 0.0;
    let lut = build_median_weight_lut(sigma_i);
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(dst, w, |y, out_row| {
        let row = y * w;
        for (x, slot) in out_row.iter_mut().enumerate().take(w) {
            let center = src[row + x];
            if !center.is_finite() {
                *slot = f32::NAN;
                continue;
            }
            let ic = guide[row + x];
            let mut vals = [(0.0_f32, 0.0_f32); 9];
            let mut len = 0usize;
            let mut total_w = 0.0_f32;
            for dy in -1_isize..=1 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= hi {
                    continue;
                }
                let nr = ny as usize * w;
                for dx in -1_isize..=1 {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= wi {
                        continue;
                    }
                    let idx = nr + nx as usize;
                    let v = src[idx];
                    if v.is_finite() {
                        let wt = if use_bilat {
                            lut[usize::from(guide[idx].abs_diff(ic))]
                        } else {
                            1.0
                        };
                        let mut pos = len;
                        while pos > 0 && vals[pos - 1].0 > v {
                            vals[pos] = vals[pos - 1];
                            pos -= 1;
                        }
                        vals[pos] = (v, wt);
                        total_w += wt;
                        len += 1;
                    }
                }
            }
            if len < 3 {
                *slot = center;
            } else if !use_bilat {
                *slot = vals[len / 2].0;
            } else {
                let half = 0.5 * total_w;
                let mut acc = 0.0_f32;
                let mut chosen = vals[len / 2].0;
                for &(v, wt) in &vals[..len] {
                    acc += wt;
                    if acc >= half {
                        chosen = v;
                        break;
                    }
                }
                *slot = chosen;
            }
        }
    });
}

pub(crate) fn filter_speckles(
    disp: &mut [f32],
    w: usize,
    h: usize,
    min_size: usize,
    max_diff: f32,
    labels: &mut Vec<u32>,
    queue: &mut Vec<usize>,
) {
    let n = w * h;
    if min_size <= 1 || !max_diff.is_finite() || max_diff < 0.0 || n == 0 {
        return;
    }
    if !ensure_len(labels, n) {
        return;
    }
    labels[..n].fill(0);
    let mut next_label = 1u32;
    for start in 0..n {
        if labels[start] != 0 || !disp[start].is_finite() {
            continue;
        }
        let lbl = next_label;
        next_label = next_label.saturating_add(1);
        labels[start] = lbl;
        queue.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let dc = disp[cur];
            let x = cur % w;
            let y = cur / w;
            if x > 0 {
                let nb = cur - 1;
                if labels[nb] == 0 && disp[nb].is_finite() && (disp[nb] - dc).abs() <= max_diff {
                    labels[nb] = lbl;
                    queue.push(nb);
                }
            }
            if x + 1 < w {
                let nb = cur + 1;
                if labels[nb] == 0 && disp[nb].is_finite() && (disp[nb] - dc).abs() <= max_diff {
                    labels[nb] = lbl;
                    queue.push(nb);
                }
            }
            if y > 0 {
                let nb = cur - w;
                if labels[nb] == 0 && disp[nb].is_finite() && (disp[nb] - dc).abs() <= max_diff {
                    labels[nb] = lbl;
                    queue.push(nb);
                }
            }
            if y + 1 < h {
                let nb = cur + w;
                if labels[nb] == 0 && disp[nb].is_finite() && (disp[nb] - dc).abs() <= max_diff {
                    labels[nb] = lbl;
                    queue.push(nb);
                }
            }
        }
        if queue.len() < min_size {
            for &idx in queue.iter() {
                disp[idx] = f32::NAN;
            }
        }
    }
}

pub(crate) fn solve_sgm_pass(
    ws: &mut SgmWorkspace,
    use_u16: bool,
    cfg: SgmConfig,
    w: usize,
    h: usize,
    ref_raw: &[u8],
    out: &mut [f32],
) {
    let nd = cfg.num_disp;
    let vol = w * h * nd;
    let adaptive_p2 = cfg.edge_grad_scale > 0;
    let use_log = adaptive_p2
        && cfg.edge_mode == SgmEdgeMode::WeberLog
        && ensure_len(&mut ws.log_guide, w * h);
    if use_log {
        fill_weber_log_guide(ref_raw, &mut ws.log_guide[..w * h]);
    }
    let guide_ref: &[u8] = if use_log {
        &ws.log_guide[..w * h]
    } else {
        ref_raw
    };
    if use_u16 {
        let lut16 = build_p2_lut_u16(cfg.p1, cfg.p2, cfg.edge_grad_scale);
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
            ref_raw: guide_ref,
            p2_lut: &lut16,
            adaptive_p2,
        };
        aggregate_8_paths_u16(&ws.cost[..vol], &mut ws.agg_u16[..vol], &mut bufs, params);
        wta_subpixel_u16_into(
            &ws.agg_u16[..vol],
            w,
            nd,
            cfg.min_disp,
            cfg.subpixel_mode == SgmSubpixelMode::Equiangular,
            cfg.uniqueness_ratio,
            out,
        );
    } else {
        let lut32 = build_p2_lut_u32(cfg.p1, cfg.p2, cfg.edge_grad_scale);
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
            ref_raw: guide_ref,
            p2_lut: &lut32,
            adaptive_p2,
        };
        aggregate_8_paths_u32(&ws.cost[..vol], &mut ws.agg_u32[..vol], &mut bufs, params);
        wta_subpixel_u32_into(
            &ws.agg_u32[..vol],
            w,
            nd,
            cfg.min_disp,
            cfg.subpixel_mode == SgmSubpixelMode::Equiangular,
            cfg.uniqueness_ratio,
            out,
        );
    }
}

pub(crate) fn build_sgm_cost_inputs<'a>(
    ws: &'a SgmWorkspace,
    left_raw: &'a [u8],
    right_raw: &'a [u8],
    cfg: SgmConfig,
    px_count: usize,
    w: usize,
    use_bt: bool,
) -> CostInputs<'a> {
    CostInputs {
        census: if cfg.census_9x7 {
            CensusSlice::C9x7(&ws.census_l_u64[..px_count], &ws.census_r_u64[..px_count])
        } else {
            CensusSlice::C5x5(&ws.census_l[..px_count], &ws.census_r[..px_count])
        },
        left_raw,
        right_raw,
        bt: if use_bt {
            Some(BtBounds {
                min_l: &ws.bt_min_l[..px_count],
                max_l: &ws.bt_max_l[..px_count],
                min_r: &ws.bt_min_r[..px_count],
                max_r: &ws.bt_max_r[..px_count],
            })
        } else {
            None
        },
        w,
        nd: cfg.num_disp,
        min_disp: cfg.min_disp,
        ad_weight: cfg.ad_weight,
    }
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
    let use_bt = cfg.birchfield_tomasi && cfg.ad_weight > 0;
    if !ensure_len(&mut ws.cost, vol) {
        return vec![f32::NAN; px_count];
    }
    if cfg.census_9x7 {
        if !ensure_len(&mut ws.census_l_u64, px_count)
            || !ensure_len(&mut ws.census_r_u64, px_count)
        {
            return vec![f32::NAN; px_count];
        }
    } else if !ensure_len(&mut ws.census_l, px_count) || !ensure_len(&mut ws.census_r, px_count) {
        return vec![f32::NAN; px_count];
    }
    if use_bt
        && (!ensure_len(&mut ws.bt_min_l, px_count)
            || !ensure_len(&mut ws.bt_max_l, px_count)
            || !ensure_len(&mut ws.bt_min_r, px_count)
            || !ensure_len(&mut ws.bt_max_r, px_count))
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

    if cfg.census_9x7 {
        census_9x7_into(left, &mut ws.census_l_u64[..px_count]);
        census_9x7_into(right, &mut ws.census_r_u64[..px_count]);
    } else {
        census_5x5_into(left, &mut ws.census_l[..px_count]);
        census_5x5_into(right, &mut ws.census_r[..px_count]);
    }
    if use_bt {
        precompute_bt_bounds_into(
            left,
            &mut ws.bt_min_l[..px_count],
            &mut ws.bt_max_l[..px_count],
        );
        precompute_bt_bounds_into(
            right,
            &mut ws.bt_min_r[..px_count],
            &mut ws.bt_max_r[..px_count],
        );
    }
    {
        let mut cost = core::mem::take(&mut ws.cost);
        let inputs =
            build_sgm_cost_inputs(ws, left.as_raw(), right.as_raw(), cfg, px_count, w, use_bt);
        build_cost_left(&inputs, &mut cost[..vol]);
        ws.cost = cost;
    }

    let mut disp_l = vec![f32::NAN; px_count];
    solve_sgm_pass(ws, use_u16, cfg, w, h, left.as_raw(), &mut disp_l);

    if let Some(max_diff) = cfg.lr_check_max_diff {
        if !max_diff.is_finite() || max_diff < 0.0 || !ensure_len(&mut ws.disp_r, px_count) {
            disp_l.fill(f32::NAN);
            return disp_l;
        }
        {
            let mut cost = core::mem::take(&mut ws.cost);
            let inputs_r =
                build_sgm_cost_inputs(ws, left.as_raw(), right.as_raw(), cfg, px_count, w, use_bt);
            build_cost_right(&inputs_r, &mut cost[..vol]);
            ws.cost = cost;
        }
        let mut disp_r = core::mem::take(&mut ws.disp_r);
        solve_sgm_pass(
            ws,
            use_u16,
            cfg,
            w,
            h,
            right.as_raw(),
            &mut disp_r[..px_count],
        );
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
        ws.disp_r = disp_r;
    }

    if cfg.median_filter && ensure_len(&mut ws.median_buf, px_count) {
        median_filter_3x3_into(
            &disp_l,
            left.as_raw(),
            cfg.median_sigma_i,
            &mut ws.median_buf[..px_count],
            w,
            h,
        );
        disp_l.copy_from_slice(&ws.median_buf[..px_count]);
    }
    if cfg.speckle_window > 1 {
        filter_speckles(
            &mut disp_l,
            w,
            h,
            cfg.speckle_window,
            cfg.speckle_range,
            &mut ws.speckle_labels,
            &mut ws.speckle_queue,
        );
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

    fn assert_u16_u32_agg_parity(
        li: &GrayImage,
        ri: &GrayImage,
        cl: &[u32],
        cr: &[u32],
        case: (usize, u32, u32, u8, u8),
    ) {
        let (nd, p1, p2, ad_w, grad_scale) = case;
        let (wu, hu) = (li.width() as usize, li.height() as usize);
        let vol = wu * hu * nd;
        let mut cost = vec![0u8; vol];
        let inputs = CostInputs {
            census: CensusSlice::C5x5(cl, cr),
            left_raw: li.as_raw(),
            right_raw: ri.as_raw(),
            bt: None,
            w: wu,
            nd,
            min_disp: 0,
            ad_weight: ad_w,
        };
        build_cost_left(&inputs, &mut cost);

        let lut16 = build_p2_lut_u16(p1, p2, grad_scale);
        let lut32 = build_p2_lut_u32(p1, p2, grad_scale);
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
                ref_raw: li.as_raw(),
                p2_lut: &lut16,
                adaptive_p2: grad_scale > 0,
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
                ref_raw: li.as_raw(),
                p2_lut: &lut32,
                adaptive_p2: grad_scale > 0,
            },
        );

        for (i, (&a16, &a32)) in agg16.iter().zip(agg32.iter()).enumerate() {
            assert_eq!(
                u32::from(a16),
                a32,
                "u16 vs u32 mismatch at idx={i} (nd={nd}, p1={p1}, p2={p2}, ad={ad_w}, g={grad_scale})"
            );
        }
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
        for case in [
            (1usize, 4u32, 24u32, 0u8, 0u8),
            (2, 4, 24, 0, 0),
            (17, 4, 24, 0, 0),
            (9, 4_000, 4_000, 0, 0),
            (17, 8, 48, 1, 12),
            (11, 8, 48, 2, 10),
        ] {
            assert_u16_u32_agg_parity(&li, &ri, &cl, &cr, case);
        }
    }

    #[test]
    fn sgm_high_quality_removes_speckles_and_matches_on_reuse() {
        let (w, h) = (64usize, 48usize);
        let mut disp = vec![8.0_f32; w * h];
        // Inject an isolated 3-pixel speckle island and a single-pixel spike.
        disp[10 * w + 10] = 24.0;
        disp[10 * w + 11] = 24.0;
        disp[11 * w + 10] = 24.0;
        disp[20 * w + 30] = 30.0;
        let mut labels = Vec::new();
        let mut queue = Vec::new();
        filter_speckles(&mut disp, w, h, 16, 1.5, &mut labels, &mut queue);
        assert!(disp[10 * w + 10].is_nan());
        assert!(disp[20 * w + 30].is_nan());
        assert!((disp[5 * w + 5] - 8.0).abs() < 1e-6);

        let (li, ri) = make_sgm_parity_pair(48, 36);
        let cfg = SgmConfig {
            num_disp: 12,
            ..SgmConfig::high_quality()
        };
        let mut ws = SgmWorkspace::default();
        let first = stereo_sgm_with_workspace(&li, &ri, cfg, &mut ws);
        let second = stereo_sgm_with_workspace(&li, &ri, cfg, &mut ws);
        assert_eq!(
            first.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            second.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn sgm_high_quality_sharpens_step_disparity_boundary() {
        let (w, h) = (80u32, 48u32);
        let tex_fg = |x: i32, y: i32| -> u8 {
            (180.0 + 50.0 * (f64::from(x) * 0.65).sin() * (f64::from(y) * 0.55).cos())
                .round()
                .clamp(120.0, 255.0) as u8
        };
        let tex_bg = |x: i32, y: i32| -> u8 {
            (60.0 + 35.0 * (f64::from(x) * 0.43 + f64::from(y) * 0.37).cos())
                .round()
                .clamp(0.0, 110.0) as u8
        };
        let mut l = vec![0u8; (w * h) as usize];
        let mut r = vec![0u8; (w * h) as usize];
        let mut gt = vec![f32::NAN; (w * h) as usize];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let idx = (y as u32 * w + x as u32) as usize;
                let (val_l, d_gt) = if (34..62).contains(&x) && (10..38).contains(&y) {
                    (tex_fg(x, y), 10.0_f32)
                } else {
                    (tex_bg(x, y), 2.0_f32)
                };
                l[idx] = val_l;
                gt[idx] = d_gt;
                // Render right image by forward-splatting background then foreground (occlusion-correct).
                let rx_bg = x - 2;
                if rx_bg >= 0 && rx_bg < w as i32 {
                    r[(y as u32 * w + rx_bg as u32) as usize] = tex_bg(x, y);
                }
            }
        }
        for y in 10..38_i32 {
            for x in 34..62_i32 {
                let rx_fg = x - 10;
                if rx_fg >= 0 && rx_fg < w as i32 {
                    r[(y as u32 * w + rx_fg as u32) as usize] = tex_fg(x, y);
                }
            }
        }
        let li = GrayImage::from_raw(w, h, l).unwrap();
        let ri = GrayImage::from_raw(w, h, r).unwrap();
        let d_base = stereo_sgm(
            &li,
            &ri,
            SgmConfig {
                num_disp: 18,
                ..SgmConfig::default()
            },
        );
        let d_hq = stereo_sgm(
            &li,
            &ri,
            SgmConfig {
                num_disp: 18,
                ..SgmConfig::high_quality()
            },
        );
        let epe = |d: &[f32]| -> (f64, usize) {
            let (mut s, mut n) = (0.0_f64, 0usize);
            for y in 12..36_usize {
                for x in 20..72_usize {
                    let i = y * w as usize + x;
                    if d[i].is_finite() {
                        s += f64::from((d[i] - gt[i]).abs());
                        n += 1;
                    }
                }
            }
            (s / n.max(1) as f64, n)
        };
        let (epe_base, n_base) = epe(&d_base);
        let (epe_hq, n_hq) = epe(&d_hq);
        assert!(n_hq > 200 && n_base > 200);
        assert!(
            epe_hq <= epe_base + 0.05,
            "expected high_quality EPE ({epe_hq:.3}) <= base ({epe_base:.3})"
        );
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

    #[test]
    fn sgm_equiangular_bt_census9x7_and_bilateral_median() {
        // 1. Equiangular subpixel eliminates pixel-locking bias on V-shaped cost curves.
        let cm = 1.25_f32;
        let c0 = 0.25_f32;
        let cp = 0.75_f32;
        let eq = subpixel_offset(cm, c0, cp, true);
        let par = subpixel_offset(cm, c0, cp, false);
        assert!((eq - 0.25).abs() < 1e-6, "eq={eq}");
        assert!((eq - 0.25).abs() < (par - 0.25).abs(), "eq={eq} par={par}");
        // Flat plateau must return 0.0 cleanly.
        assert!((subpixel_offset(5.0, 5.0, 5.0, true)).abs() < 1e-6);

        // 2. Birchfield-Tomasi is zero when shifted intensity lies within neighbor bracket.
        let bt = birchfield_tomasi_u8(100, 180, 220, 110, 180, 240);
        assert_eq!(bt, 0);

        // 3. 9x7 Census is shift-invariant on constant additive brightness offset.
        let (li, _) = make_sgm_parity_pair(24, 20);
        let brighter = GrayImage::from_raw(
            24,
            20,
            li.as_raw().iter().map(|&v| v.saturating_add(1)).collect(),
        )
        .unwrap();
        let mut c0_buf = vec![0u64; 24 * 20];
        let mut c1_buf = vec![0u64; 24 * 20];
        census_9x7_into(&li, &mut c0_buf);
        census_9x7_into(&brighter, &mut c1_buf);
        let exact = c0_buf.iter().zip(&c1_buf).filter(|(a, b)| a == b).count();
        assert!(exact > 400, "9x7 census shift invariance={exact}/480");

        // 4. Bilateral median preserves foreground disparity at sharp intensity boundary.
        let (w, h) = (7usize, 7usize);
        let mut disp = vec![2.0_f32; w * h];
        let mut guide = vec![40u8; w * h];
        for y in 0..h {
            for x in 3..w {
                disp[y * w + x] = 12.0;
                guide[y * w + x] = 220;
            }
        }
        let mut dst = vec![0.0_f32; w * h];
        median_filter_3x3_into(&disp, &guide, 15.0, &mut dst, w, h);
        // Pixel (3, 3) is on the bright foreground edge: unweighted median would pull toward 2? No,
        // 6 fg neighbors vs 3 bg, test a corner pixel (3, 3) with only 4 fg vs 5 bg:
        disp[2 * w + 3] = 2.0;
        disp[4 * w + 3] = 2.0;
        guide[2 * w + 3] = 40;
        guide[4 * w + 3] = 40;
        median_filter_3x3_into(&disp, &guide, 15.0, &mut dst, w, h);
        assert!(
            (dst[3 * w + 3] - 12.0).abs() < 1e-4,
            "bilateral median blurred edge: {}",
            dst[3 * w + 3]
        );
    }

    #[test]
    fn sgm_weber_log_and_uniqueness_ratio() {
        // WeberLog edge-adaptive P2 and uniqueness_ratio produce clean disparity & reject ambiguity.
        let (l_img, r_img) = make_sgm_parity_pair(36, 28);
        let d_weber = stereo_sgm(
            &l_img,
            &r_img,
            SgmConfig {
                num_disp: 12,
                edge_mode: SgmEdgeMode::WeberLog,
                uniqueness_ratio: 5,
                ..SgmConfig::high_quality()
            },
        );
        assert_eq!(d_weber.len(), 36 * 28);
        assert!(d_weber.iter().any(|v| v.is_finite()));
        // Direct exact unit test of Hirschmüller uniqueness ratio on both u16 and u32 WTA paths:
        // pixel 0: ambiguous non-adjacent minimum (d=0: 100, d=4: 110 -> 110*100 <= 100*120 -> NaN)
        // pixel 1: clear unique minimum (d=2: 100, neighbors 105, non-adjacent >= 150 -> valid)
        // pixel 2: exact zero tie (d=0: 0, d=3: 0 -> 0 <= 0 -> NaN)
        let agg16: Vec<u16> = vec![
            100, 140, 150, 160, 110, 170, // pixel 0: ambiguous at d=4
            200, 105, 100, 105, 150, 160, // pixel 1: unique at d=2
            0, 10, 10, 0, 10, 10, // pixel 2: exact 0-cost tie
        ];
        let mut out16 = vec![0.0_f32; 3];
        wta_subpixel_u16_into(&agg16, 3, 6, 0, false, 20, &mut out16);
        assert!(out16[0].is_nan(), "ambiguous d=0/d=4 should be rejected");
        assert!(
            (out16[1] - 2.0).abs() < 1e-4,
            "unique d=2 should survive: {}",
            out16[1]
        );
        assert!(out16[2].is_nan(), "exact 0-cost tie should be rejected");
        let agg32: Vec<u32> = agg16.iter().map(|&v| u32::from(v)).collect();
        let mut out32 = vec![0.0_f32; 3];
        wta_subpixel_u32_into(&agg32, 3, 6, 0, false, 20, &mut out32);
        assert!(out32[0].is_nan() && (out32[1] - 2.0).abs() < 1e-4 && out32[2].is_nan());

        // End-to-end ambiguity check: an untextured central wall (x in 20..36) flanked by textured
        // surfaces at d=6 (left) and d=2 (right) causes symmetric 8-path cost ties (d=2 vs d=6) in
        // the flat middle; uniqueness_ratio > 0 must reject the ambiguous central region.
        let (pw, ph) = (56usize, 24usize);
        let mut per_l = vec![128u8; pw * ph];
        let mut per_r = vec![128u8; pw * ph];
        let tex = |x: usize, y: usize| -> u8 {
            (((x.wrapping_mul(53) ^ y.wrapping_mul(97)) & 0x7f) + 64) as u8
        };
        for y in 0..ph {
            for x in 0..20 {
                let v = tex(x, y);
                per_l[y * pw + x] = v;
                if x >= 6 {
                    per_r[y * pw + (x - 6)] = v;
                }
            }
            for x in 36..pw {
                let v = tex(x, y);
                per_l[y * pw + x] = v;
                per_r[y * pw + (x - 2)] = v;
            }
        }
        let img_l = GrayImage::from_raw(pw as u32, ph as u32, per_l).unwrap();
        let img_r = GrayImage::from_raw(pw as u32, ph as u32, per_r).unwrap();
        let d_no_uniq = stereo_sgm(
            &img_l,
            &img_r,
            SgmConfig {
                num_disp: 12,
                ad_weight: 1,
                lr_check_max_diff: None,
                uniqueness_ratio: 0,
                median_filter: false,
                speckle_window: 0,
                ..SgmConfig::default()
            },
        );
        let d_uniq = stereo_sgm(
            &img_l,
            &img_r,
            SgmConfig {
                num_disp: 12,
                ad_weight: 1,
                lr_check_max_diff: None,
                uniqueness_ratio: 15,
                median_filter: false,
                speckle_window: 0,
                ..SgmConfig::default()
            },
        );
        let mid_valid = |d: &[f32]| -> usize {
            (4..ph - 4)
                .flat_map(|y| (22..34).map(move |x| d[y * pw + x]))
                .filter(|v| v.is_finite())
                .count()
        };
        let valid_no_uniq = mid_valid(&d_no_uniq);
        let valid_uniq = mid_valid(&d_uniq);
        assert_eq!(valid_no_uniq, 16 * 12);
        assert!(
            valid_uniq < valid_no_uniq * 8 / 10,
            "expected uniqueness_ratio=15 to reject ambiguous untextured center band: {valid_uniq} vs {valid_no_uniq}"
        );
    }
}
