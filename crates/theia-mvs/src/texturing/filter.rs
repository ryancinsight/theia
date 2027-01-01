//! Texture sampling, low-pass filtering and gutter dilation.
use super::workspace;
use theia_core::{Result, RgbImage};
/// Fast separable 5-tap box low-pass filter on an RGB image for two-band texture blending.
pub(super) fn compute_low_pass_rgb(rgb: &RgbImage) -> Result<Vec<[f32; 3]>> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let n = w * h;
    if n == 0 {
        return Ok(Vec::new());
    }
    let raw = rgb.as_raw();
    let mut tmp = workspace::filled(n, [0.0_f32; 3])?;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            let inv = 1.0 / ((x1 - x0 + 1) as f32);
            let (mut sr, mut sg, mut sb) = (0.0_f32, 0.0_f32, 0.0_f32);
            for xi in x0..=x1 {
                let off = (row + xi) * 3;
                sr += f32::from(raw[off]);
                sg += f32::from(raw[off + 1]);
                sb += f32::from(raw[off + 2]);
            }
            tmp[row + x] = [sr * inv, sg * inv, sb * inv];
        }
    }
    let mut out = workspace::filled(n, [0.0_f32; 3])?;
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h - 1);
        let inv = 1.0 / ((y1 - y0 + 1) as f32);
        let row = y * w;
        for x in 0..w {
            let (mut sr, mut sg, mut sb) = (0.0_f32, 0.0_f32, 0.0_f32);
            for yi in y0..=y1 {
                let p = tmp[yi * w + x];
                sr += p[0];
                sg += p[1];
                sb += p[2];
            }
            out[row + x] = [sr * inv, sg * inv, sb * inv];
        }
    }
    Ok(out)
}

#[inline]
pub(super) fn sample_rgb_bilinear(rgb: &RgbImage, x: f64, y: f64) -> Option<[f64; 3]> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    if w < 2 || h < 2 || !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
        return None;
    }
    let max_x = (w - 1) as f64;
    let max_y = (h - 1) as f64;
    if x > max_x || y > max_y {
        return None;
    }
    let x0 = (x.floor() as usize).min(w - 2);
    let y0 = (y.floor() as usize).min(h - 2);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let raw = rgb.as_raw();
    let i00 = (y0 * w + x0) * 3;
    let i10 = i00 + 3;
    let i01 = i00 + w * 3;
    let i11 = i01 + 3;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    Some([
        f64::from(raw[i00]) * w00
            + f64::from(raw[i10]) * w10
            + f64::from(raw[i01]) * w01
            + f64::from(raw[i11]) * w11,
        f64::from(raw[i00 + 1]) * w00
            + f64::from(raw[i10 + 1]) * w10
            + f64::from(raw[i01 + 1]) * w01
            + f64::from(raw[i11 + 1]) * w11,
        f64::from(raw[i00 + 2]) * w00
            + f64::from(raw[i10 + 2]) * w10
            + f64::from(raw[i01 + 2]) * w01
            + f64::from(raw[i11 + 2]) * w11,
    ])
}

#[inline]
pub(super) fn sample_f32_plane_bilinear(
    plane: &[[f32; 3]],
    w: usize,
    h: usize,
    x: f64,
    y: f64,
) -> [f64; 3] {
    let x0 = (x.floor().max(0.0) as usize).min(w.saturating_sub(2));
    let y0 = (y.floor().max(0.0) as usize).min(h.saturating_sub(2));
    let fx = (x - x0 as f64).clamp(0.0, 1.0);
    let fy = (y - y0 as f64).clamp(0.0, 1.0);
    let i00 = y0 * w + x0;
    let i10 = i00 + 1;
    let i01 = i00 + w;
    let i11 = i01 + 1;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let p00 = plane[i00];
    let p10 = plane[i10];
    let p01 = plane[i01];
    let p11 = plane[i11];
    [
        f64::from(p00[0]) * w00
            + f64::from(p10[0]) * w10
            + f64::from(p01[0]) * w01
            + f64::from(p11[0]) * w11,
        f64::from(p00[1]) * w00
            + f64::from(p10[1]) * w10
            + f64::from(p01[1]) * w01
            + f64::from(p11[1]) * w11,
        f64::from(p00[2]) * w00
            + f64::from(p10[2]) * w10
            + f64::from(p01[2]) * w01
            + f64::from(p11[2]) * w11,
    ]
}

pub(super) fn dilate_atlas_gutters_rgba(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    passes: u32,
) -> Result<()> {
    const OFFSETS: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    if passes == 0 || w == 0 || h == 0 {
        return Ok(());
    }
    let mut next = workspace::reserve(rgba.len())?;
    next.extend_from_slice(rgba);
    for _ in 0..passes {
        let mut changed = false;
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                if rgba[off + 3] != 0 {
                    continue;
                }
                let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
                for &(dx, dy) in &OFFSETS {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let noff = (ny as usize * w + nx as usize) * 4;
                        if rgba[noff + 3] != 0 {
                            sr += u32::from(rgba[noff]);
                            sg += u32::from(rgba[noff + 1]);
                            sb += u32::from(rgba[noff + 2]);
                            cnt += 1;
                        }
                    }
                }
                if let (Some(r), Some(g), Some(b)) = (
                    sr.checked_div(cnt),
                    sg.checked_div(cnt),
                    sb.checked_div(cnt),
                ) {
                    next[off] = r as u8;
                    next[off + 1] = g as u8;
                    next[off + 2] = b as u8;
                    next[off + 3] = 255;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        rgba.copy_from_slice(&next);
    }
    Ok(())
}
