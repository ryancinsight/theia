//! Corner & keypoint detectors: Noble (migrated), Harris, Shi–Tomasi, `corner_subpix`, and FAST-9.
//!
//! All detectors accept a zero-cost [`MaskPredicate`] (replacing hardcoded
//! foreground ellipses from `ritk#1869`).

use theia_core::{GrayF32, GrayImage, MaskPredicate};

/// Detected 2-D keypoint with subpixel coordinates, response score, and orientation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keypoint {
    /// Horizontal coordinate in pixels.
    pub x: f64,
    /// Vertical coordinate in pixels.
    pub y: f64,
    /// Corner/blob response strength.
    pub score: f32,
    /// Dominant orientation in radians (`0.0` for unoriented detectors).
    pub angle: f32,
    /// Pyramid octave / scale index.
    pub octave: u8,
}

#[inline]
fn structure_tensor(plane: &[f32], w: usize, x: usize, y: usize, radius: usize) -> (f32, f32, f32) {
    let (mut xx, mut xy, mut yy) = (0.0_f32, 0.0_f32, 0.0_f32);
    for j in (y - radius)..=(y + radius) {
        for i in (x - radius)..=(x + radius) {
            let u = plane[j * w + i + 1] - plane[j * w + i - 1];
            let v = plane[(j + 1) * w + i] - plane[(j - 1) * w + i];
            xx += u * u;
            xy += u * v;
            yy += v * v;
        }
    }
    (xx, xy, yy)
}

/// Noble corner response `det(M) / (trace(M) + eps)` (migrated from `ritk-photogrammetry::features`).
#[must_use]
pub fn detect_noble<M: MaskPredicate>(
    plane: &[f32],
    w: usize,
    h: usize,
    threshold: f32,
    pitch: usize,
    mask: &M,
) -> Vec<Keypoint> {
    let mut peaks = Vec::new();
    if w < 24 || h < 24 || pitch == 0 || plane.len() < w.saturating_mul(h) {
        return peaks;
    }
    for y0 in (12..h - 12).step_by(pitch) {
        for x0 in (12..w - 12).step_by(pitch) {
            if !mask.contains(x0 as f64, y0 as f64, w as f64, h as f64) {
                continue;
            }
            let mut best = (threshold, 0usize, 0usize);
            for y in (y0..(y0 + pitch).min(h - 12)).step_by(2) {
                for x in (x0..(x0 + pitch).min(w - 12)).step_by(2) {
                    let (xx, xy, yy) = structure_tensor(plane, w, x, y, 2);
                    let score = (xx * yy - xy * xy) / (xx + yy + 0.01);
                    if score > best.0 {
                        best = (score, x, y);
                    }
                }
            }
            if best.1 != 0 {
                peaks.push(Keypoint {
                    x: best.1 as f64,
                    y: best.2 as f64,
                    score: best.0,
                    angle: 0.0,
                    octave: 0,
                });
            }
        }
    }
    peaks.sort_by(|a, b| b.score.total_cmp(&a.score));
    peaks
}

/// Harris corner response map `det(M) - k * trace(M)^2`.
#[must_use]
pub fn harris_response(img: &GrayImage, k: f32, radius: usize) -> GrayF32 {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let plane: Vec<f32> = img.as_raw().iter().map(|&v| f32::from(v)).collect();
    let mut out = vec![0.0_f32; w * h];
    let pad_opt = radius.checked_add(1);
    if let Some(pad) = pad_opt
        && let Some(two_pad) = pad.checked_mul(2)
        && w > two_pad
        && h > two_pad
    {
        for y in pad..h - pad {
            for x in pad..w - pad {
                let (xx, xy, yy) = structure_tensor(&plane, w, x, y, radius);
                let det = xx * yy - xy * xy;
                let tr = xx + yy;
                out[y * w + x] = det - k * tr * tr;
            }
        }
    }
    GrayF32::from_raw(img.width(), img.height(), out).unwrap_or_else(|_| unreachable!())
}

/// Shi–Tomasi (Good Features to Track) minimum-eigenvalue corner response.
#[must_use]
pub fn shi_tomasi_corners<M: MaskPredicate>(
    img: &GrayImage,
    max_corners: usize,
    quality_level: f32,
    min_distance: f64,
    mask: &M,
) -> Vec<Keypoint> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let plane: Vec<f32> = img.as_raw().iter().map(|&v| f32::from(v)).collect();
    let mut cands = Vec::new();
    let mut max_resp = 0.0_f32;
    if w > 6 && h > 6 {
        for y in 3..h - 3 {
            for x in 3..w - 3 {
                if !mask.contains(x as f64, y as f64, w as f64, h as f64) {
                    continue;
                }
                let (xx, xy, yy) = structure_tensor(&plane, w, x, y, 1);
                let tr = 0.5 * (xx + yy);
                let disc = ((0.5 * (xx - yy)).powi(2) + xy * xy).sqrt();
                let lmin = tr - disc;
                if lmin > 0.0 {
                    if lmin > max_resp {
                        max_resp = lmin;
                    }
                    cands.push((lmin, x, y));
                }
            }
        }
    }
    let thresh = max_resp * quality_level;
    cands.retain(|&(s, _, _)| s >= thresh);
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    let d2 = if min_distance.is_finite() && min_distance > 0.0 {
        min_distance * min_distance
    } else {
        0.0
    };
    let mut kept: Vec<Keypoint> = Vec::new();
    if max_corners == 0 {
        return kept;
    }
    for (score, x, y) in cands {
        let fx = x as f64;
        let fy = y as f64;
        if kept
            .iter()
            .any(|k| (k.x - fx).powi(2) + (k.y - fy).powi(2) < d2)
        {
            continue;
        }
        kept.push(Keypoint {
            x: fx,
            y: fy,
            score,
            angle: 0.0,
            octave: 0,
        });
        if kept.len() >= max_corners {
            break;
        }
    }
    kept
}

/// Iterative gradient-orthogonality subpixel corner refinement (`OpenCV` `cornerSubPix`).
#[must_use]
pub fn corner_subpix(img: &GrayImage, pt: [f64; 2], radius: isize, max_iter: usize) -> [f64; 2] {
    let w = img.width() as isize;
    let h = img.height() as isize;
    let (mut cx, mut cy) = (pt[0], pt[1]);
    if w < 3 || h < 3 || !cx.is_finite() || !cy.is_finite() || radius <= 0 {
        return pt;
    }
    let sample = |x: f64, y: f64| -> f64 {
        let x0 = x.floor() as isize;
        let y0 = y.floor() as isize;
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;
        let get = |ix: isize, iy: isize| -> f64 {
            let ax = ix.clamp(0, w - 1) as u32;
            let ay = iy.clamp(0, h - 1) as u32;
            f64::from(img.pixel(ax, ay).map_or(0, |p| p[0]))
        };
        let top = get(x0, y0) * (1.0 - fx) + get(x0 + 1, y0) * fx;
        let bot = get(x0, y0 + 1) * (1.0 - fx) + get(x0 + 1, y0 + 1) * fx;
        top * (1.0 - fy) + bot * fy
    };
    if radius <= 0 {
        return [cx, cy];
    }
    for _ in 0..max_iter {
        let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
        let (mut bb1, mut bb2) = (0.0, 0.0);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let px = cx + dx as f64;
                let py = cy + dy as f64;
                if px < 1.0 || py < 1.0 || px >= (w - 2) as f64 || py >= (h - 2) as f64 {
                    continue;
                }
                let gx = (sample(px + 1.0, py) - sample(px - 1.0, py)) * 0.5;
                let gy = (sample(px, py + 1.0) - sample(px, py - 1.0)) * 0.5;
                let gxx = gx * gx;
                let gxy = gx * gy;
                let gyy = gy * gy;
                let wt = (-(dx * dx + dy * dy) as f64 / (radius * radius) as f64).exp();
                a += wt * gxx;
                b += wt * gxy;
                c += wt * gyy;
                bb1 += wt * (gxx * dx as f64 + gxy * dy as f64);
                bb2 += wt * (gxy * dx as f64 + gyy * dy as f64);
            }
        }
        let det = a * c - b * b;
        if !det.is_finite() || det.abs() < 1e-12 {
            break;
        }
        let ox = (c * bb1 - b * bb2) / det;
        let oy = (a * bb2 - b * bb1) / det;
        if !ox.is_finite() || !oy.is_finite() || ox * ox + oy * oy > (radius as f64).powi(2) {
            break;
        }
        cx += ox;
        cy += oy;
        if ox * ox + oy * oy < 1e-8 {
            break;
        }
    }
    [cx, cy]
}

const FAST_CIRCLE: [(isize, isize); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

/// FAST-9 corner detector with 3×3 non-maximum suppression.
#[must_use]
pub fn detect_fast9<M: MaskPredicate>(img: &GrayImage, threshold: u8, mask: &M) -> Vec<Keypoint> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let raw = img.as_raw();
    let t = i32::from(threshold);
    let mut scores = vec![0i32; w * h];
    if w < 7 || h < 7 {
        return Vec::new();
    }
    let wi = w as isize;
    let ring_offsets: [isize; 16] = FAST_CIRCLE.map(|(dx, dy)| dy * wi + dx);
    let (off0, off4, off8, off12) = (
        ring_offsets[0],
        ring_offsets[4],
        ring_offsets[8],
        ring_offsets[12],
    );
    let mut ring = [0i32; 16];
    for y in 3..h - 3 {
        let row = y * w;
        for x in 3..w - 3 {
            if !mask.contains(x as f64, y as f64, w as f64, h as f64) {
                continue;
            }
            let idx = row + x;
            let ci = idx as isize;
            let center = i32::from(raw[idx]);
            // Quick cardinal rejection: load ONLY the 4 cardinals before touching the other 12 ring pixels.
            let d0 = i32::from(raw[(ci + off0) as usize]) - center;
            let d4 = i32::from(raw[(ci + off4) as usize]) - center;
            let d8 = i32::from(raw[(ci + off8) as usize]) - center;
            let d12 = i32::from(raw[(ci + off12) as usize]) - center;
            let bright_card = usize::from(d0 > t)
                + usize::from(d4 > t)
                + usize::from(d8 > t)
                + usize::from(d12 > t);
            let dark_card = usize::from(d0 < -t)
                + usize::from(d4 < -t)
                + usize::from(d8 < -t)
                + usize::from(d12 < -t);
            if bright_card < 2 && dark_card < 2 {
                continue;
            }
            ring[0] = d0;
            ring[4] = d4;
            ring[8] = d8;
            ring[12] = d12;
            for k in 0..16 {
                if (k & 3) != 0 {
                    ring[k] = i32::from(raw[(ci + ring_offsets[k]) as usize]) - center;
                }
            }
            let mut run_b = 0usize;
            let mut run_d = 0usize;
            let mut is_corner = false;
            for k in 0..25 {
                let d = ring[k & 15];
                run_b = if d > t { run_b + 1 } else { 0 };
                run_d = if d < -t { run_d + 1 } else { 0 };
                if run_b >= 9 || run_d >= 9 {
                    is_corner = true;
                    break;
                }
            }
            if is_corner {
                scores[idx] = ring.iter().map(|d| (d.abs() - t).max(0)).sum();
            }
        }
    }
    let mut kps = Vec::new();
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let s = scores[y * w + x];
            if s <= 0 {
                continue;
            }
            let mut is_max = true;
            'nms: for dy in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let ns = scores[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                    if ns > s || (ns == s && (dy < 0 || (dy == 0 && dx < 0))) {
                        is_max = false;
                        break 'nms;
                    }
                }
            }
            if is_max {
                kps.push(Keypoint {
                    x: x as f64,
                    y: y as f64,
                    score: s as f32,
                    angle: 0.0,
                    octave: 0,
                });
            }
        }
    }
    kps.sort_by(|a, b| b.score.total_cmp(&a.score));
    kps
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::FullFrame;

    #[test]
    fn fast9_and_shi_tomasi_find_bright_square_corners() {
        let mut data = vec![20u8; 40 * 40];
        for y in 12..28 {
            for x in 12..28 {
                data[y * 40 + x] = 230;
            }
        }
        let img = GrayImage::from_raw(40, 40, data).unwrap();
        let fast = detect_fast9(&img, 30, &FullFrame);
        assert!(
            fast.len() >= 4,
            "expected >=4 FAST corners, got {}",
            fast.len()
        );
        let gftt = shi_tomasi_corners(&img, 8, 0.1, 4.0, &FullFrame);
        assert!(gftt.len() >= 4, "expected >=4 Shi-Tomasi corners");
        assert!(shi_tomasi_corners(&img, 0, 0.1, 4.0, &FullFrame).is_empty());
        let empty = GrayImage::try_new(0, 0).unwrap();
        let nan_pt = corner_subpix(&empty, [f64::NAN, f64::NAN], 2, 5);
        assert!(nan_pt[0].is_nan() && nan_pt[1].is_nan());
    }
}
