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
/// Stores the compact `u8` Census cost volume (`0..=24`), reusing the same cost and aggregation
/// buffers across both Left and Right consistency passes (>60% peak RAM reduction vs separate `u16` volumes).
#[derive(Clone, Debug, Default)]
pub struct SgmWorkspace {
    census_l: Vec<u32>,
    census_r: Vec<u32>,
    cost: Vec<u8>,
    agg: Vec<u32>,
    prev: Vec<u32>,
    cur: Vec<u32>,
    src: Vec<u32>,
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
    for y in 0..h {
        let y_int = y >= 2 && y + 2 < h;
        let row_off = y * w;
        for x in 0..w {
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
            out[row_off + x] = bits;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn aggregate_path<const DX: isize, const DY: isize>(
    cost: &[u8],
    agg: &mut [u32],
    prev_row: &mut Vec<u32>,
    cur_row: &mut Vec<u32>,
    src_buf: &mut [u32],
    w: usize,
    h: usize,
    nd: usize,
    p1: u32,
    p2: u32,
) {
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
                    cur_row[x_off + d] = v;
                    agg[base + d] = agg[base + d].saturating_add(v);
                }
                continue;
            }
            let p_off = px as usize * nd;
            let prev_slice = if DY == 0 {
                src_buf[..nd].copy_from_slice(&cur_row[p_off..p_off + nd]);
                &src_buf[..nd]
            } else {
                &prev_row[p_off..p_off + nd]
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
                cur_row[x_off + d] = v;
                agg[base + d] = agg[base + d].saturating_add(v);
            }
        }
        core::mem::swap(prev_row, cur_row);
    }
}

#[allow(clippy::too_many_arguments)]
fn aggregate_8_paths_into(
    cost: &[u8],
    agg: &mut [u32],
    prev: &mut Vec<u32>,
    cur: &mut Vec<u32>,
    src: &mut [u32],
    w: usize,
    h: usize,
    nd: usize,
    p1: u32,
    p2: u32,
) {
    agg.fill(0);
    macro_rules! pass {
        ($dx:expr, $dy:expr) => {
            aggregate_path::<$dx, $dy>(cost, agg, prev, cur, src, w, h, nd, p1, p2);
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

fn wta_subpixel_into(agg: &[u32], w: usize, h: usize, nd: usize, min_disp: usize, out: &mut [f32]) {
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * nd;
            let mut best_d = 0usize;
            let mut best_c = u32::MAX;
            for d in 0..nd {
                let v = agg[base + d];
                if v < best_c {
                    best_c = v;
                    best_d = d;
                }
            }
            let mut sub = best_d as f32;
            if best_d > 0 && best_d + 1 < nd {
                let cm = agg[base + best_d - 1] as f32;
                let c0 = agg[base + best_d] as f32;
                let cp = agg[base + best_d + 1] as f32;
                let denom = 2.0 * (cm - 2.0 * c0 + cp);
                if denom.abs() > 1e-6 {
                    sub += ((cm - cp) / denom).clamp(-0.5, 0.5);
                }
            }
            out[y * w + x] = min_disp as f32 + sub;
        }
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
    if !ensure_len(&mut ws.census_l, px_count)
        || !ensure_len(&mut ws.census_r, px_count)
        || !ensure_len(&mut ws.cost, vol)
        || !ensure_len(&mut ws.agg, vol)
        || !ensure_len(&mut ws.prev, row_nd)
        || !ensure_len(&mut ws.cur, row_nd)
        || !ensure_len(&mut ws.src, nd)
    {
        return vec![f32::NAN; px_count];
    }
    census_5x5_into(left, &mut ws.census_l[..px_count]);
    census_5x5_into(right, &mut ws.census_r[..px_count]);
    let cl = &ws.census_l[..px_count];
    let cr = &ws.census_r[..px_count];
    let cost = &mut ws.cost[..vol];
    cost.fill(24);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let lv = cl[row + x];
            let base = (row + x) * nd;
            if x >= cfg.min_disp {
                let d_end = nd.min(x - cfg.min_disp + 1);
                for d in 0..d_end {
                    let rv = cr[row + (x - (cfg.min_disp + d))];
                    cost[base + d] = (lv ^ rv).count_ones() as u8;
                }
            }
        }
    }
    aggregate_8_paths_into(
        cost,
        &mut ws.agg[..vol],
        &mut ws.prev,
        &mut ws.cur,
        &mut ws.src[..nd],
        w,
        h,
        nd,
        cfg.p1,
        cfg.p2,
    );
    let mut disp_l = vec![f32::NAN; px_count];
    wta_subpixel_into(&ws.agg[..vol], w, h, nd, cfg.min_disp, &mut disp_l);

    if let Some(max_diff) = cfg.lr_check_max_diff {
        if !max_diff.is_finite() || max_diff < 0.0 || !ensure_len(&mut ws.disp_r, px_count) {
            disp_l.fill(f32::NAN);
            return disp_l;
        }
        // Reuse the same `ws.cost` and `ws.agg` buffers for the Right consistency pass.
        let cost = &mut ws.cost[..vol];
        cost.fill(24);
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let rv = cr[row + x];
                let base = (row + x) * nd;
                if let Some(lx_min) = x.checked_add(cfg.min_disp)
                    && lx_min < w
                {
                    let d_end = nd.min(w - lx_min);
                    for d in 0..d_end {
                        let lv = cl[row + lx_min + d];
                        cost[base + d] = (lv ^ rv).count_ones() as u8;
                    }
                }
            }
        }
        aggregate_8_paths_into(
            cost,
            &mut ws.agg[..vol],
            &mut ws.prev,
            &mut ws.cur,
            &mut ws.src[..nd],
            w,
            h,
            nd,
            cfg.p1,
            cfg.p2,
        );
        let disp_r = &mut ws.disp_r[..px_count];
        wta_subpixel_into(&ws.agg[..vol], w, h, nd, cfg.min_disp, disp_r);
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
}
