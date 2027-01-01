//! Thresholding, contour tracing, convex hull, Douglas–Peucker, moments, `regionprops`, and Hough lines.

use std::collections::VecDeque;
use theia_core::GrayImage;

/// Compute Otsu's optimal global binary threshold in `[0, 255]`.
#[must_use]
pub fn otsu_threshold(img: &GrayImage) -> u8 {
    let mut hist = [0u64; 256];
    for &p in img.as_raw() {
        hist[usize::from(p)] += 1;
    }
    let total = img.as_raw().len() as f64;
    if total <= 0.0 {
        return 0;
    }
    let mut sum_all = 0.0_f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += i as f64 * c as f64;
    }
    let mut sum_b = 0.0_f64;
    let mut w_b = 0.0_f64;
    let mut best_var = -1.0_f64;
    let mut best_t = 0u8;
    for (t, &c) in hist.iter().enumerate() {
        w_b += c as f64;
        if w_b <= 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f <= 0.0 {
            break;
        }
        sum_b += t as f64 * c as f64;
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let var = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if var > best_var {
            best_var = var;
            #[allow(clippy::cast_possible_truncation)]
            {
                best_t = t as u8;
            }
        }
    }
    best_t
}

/// Apply global binary threshold (`> thresh -> 255`, else `0`).
#[must_use]
pub fn threshold_binary(img: &GrayImage, thresh: u8) -> GrayImage {
    let out: Vec<u8> = img
        .as_raw()
        .iter()
        .map(|&v| if v > thresh { 255 } else { 0 })
        .collect();
    GrayImage::from_raw(img.width(), img.height(), out).unwrap_or_else(|_| img.clone())
}

/// Apply `O(W*H)` local adaptive mean threshold (`pixel > local_mean - c -> 255`, else `0`).
///
/// Uses an overflow-safe 2-D `u64` summed-area table (`cv2.adaptiveThreshold` with
/// `ADAPTIVE_THRESH_MEAN_C` and `THRESH_BINARY` equivalent). `block_size` is coerced to an odd
/// window `>= 3`.
#[must_use]
pub fn adaptive_threshold_mean(img: &GrayImage, block_size: usize, c: f64) -> GrayImage {
    let w = img.width() as usize;
    let h = img.height() as usize;
    if w == 0 || h == 0 {
        return img.clone();
    }
    let radius = (block_size.max(3) | 1) / 2;
    let c_val = if c.is_finite() { c } else { 0.0 };
    let Some(stride) = w.checked_add(1) else {
        return img.clone();
    };
    let Some(int_len) = h.checked_add(1).and_then(|rows| rows.checked_mul(stride)) else {
        return img.clone();
    };
    let mut integral = Vec::new();
    if integral.try_reserve_exact(int_len).is_err() {
        return img.clone();
    }
    integral.resize(int_len, 0u64);
    let raw = img.as_raw();
    for y in 0..h {
        let mut row_sum = 0u64;
        let row_src = y * w;
        let row_cur = (y + 1) * stride;
        let row_prev = y * stride;
        for x in 0..w {
            row_sum += u64::from(raw[row_src + x]);
            integral[row_cur + x + 1] = integral[row_prev + x + 1] + row_sum;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = y.saturating_add(radius).saturating_add(1).min(h);
        let r0 = y0 * stride;
        let r1 = y1 * stride;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = x.saturating_add(radius).saturating_add(1).min(w);
            let sum = integral[r1 + x1] + integral[r0 + x0] - integral[r1 + x0] - integral[r0 + x1];
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            let mean = sum as f64 / area;
            if f64::from(raw[y * w + x]) > mean - c_val {
                out[y * w + x] = 255;
            }
        }
    }
    GrayImage::from_raw(img.width(), img.height(), out).unwrap_or_else(|_| img.clone())
}

/// Connected-component region properties (`skimage.measure.regionprops` analogue).
#[derive(Clone, Debug, PartialEq)]
pub struct RegionProps {
    /// Component label ID (`1..`).
    pub label: u32,
    /// Pixel area.
    pub area: usize,
    /// Centroid `(x, y)` in pixel coordinates.
    pub centroid: [f64; 2],
    /// Bounding box `[x_min, y_min, x_max, y_max]` (inclusive).
    pub bbox: [u32; 4],
}

/// Label 8-connected foreground components (`> 0`) and compute [`RegionProps`].
#[must_use]
pub fn connected_components(mask: &GrayImage) -> (Vec<u32>, Vec<RegionProps>) {
    let w = mask.width() as usize;
    let h = mask.height() as usize;
    let mut labels = vec![0u32; w * h];
    let mut props = Vec::new();
    let mut next_label = 1u32;
    let mut queue = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if mask.as_raw()[idx] == 0 || labels[idx] != 0 {
                continue;
            }
            let lbl = next_label;
            next_label += 1;
            labels[idx] = lbl;
            queue.push_back((x, y));
            let mut area = 0usize;
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (x, y, x, y);
            while let Some((cx, cy)) = queue.pop_front() {
                area += 1;
                sx += cx as f64;
                sy += cy as f64;
                min_x = min_x.min(cx);
                min_y = min_y.min(cy);
                max_x = max_x.max(cx);
                max_y = max_y.max(cy);
                for dy in -1_isize..=1 {
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        #[allow(clippy::cast_possible_wrap)]
                        let (nx, ny) = (cx as isize + dx, cy as isize + dy);
                        #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
                        if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                            let ni = ny as usize * w + nx as usize;
                            if mask.as_raw()[ni] > 0 && labels[ni] == 0 {
                                labels[ni] = lbl;
                                queue.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }
            #[allow(clippy::cast_possible_truncation)]
            props.push(RegionProps {
                label: lbl,
                area,
                centroid: [sx / area as f64, sy / area as f64],
                bbox: [min_x as u32, min_y as u32, max_x as u32, max_y as u32],
            });
        }
    }
    (labels, props)
}

/// Andrew's monotone-chain 2-D convex hull in counter-clockwise order, delegated to
/// `gaia::convex_hull_2d`.
#[must_use]
pub fn convex_hull(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let gaia_pts: Vec<leto::Point2<f64>> = points
        .iter()
        .map(|&[x, y]| leto::Point2::new(x, y))
        .collect();
    gaia::convex_hull_2d(&gaia_pts)
        .into_iter()
        .map(|p| [p.x, p.y])
        .collect()
}

/// Ramer–Douglas–Peucker polyline simplification delegated to `gaia::domain::geometry::polyline::simplify_polyline`.
#[must_use]
pub fn douglas_peucker(pts: &[[f64; 2]], epsilon: f64) -> Vec<[f64; 2]> {
    use gaia::domain::geometry::contour::{IndexOffset, IndexPosition};

    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
        return vec![a, b];
    }
    let eps = if epsilon.is_finite() {
        epsilon.max(0.0)
    } else {
        0.0
    };
    let gaia_pts: Vec<[IndexPosition<f64>; 2]> = pts
        .iter()
        .map(|&[x, y]| [IndexPosition::from_base(x), IndexPosition::from_base(y)])
        .collect();
    gaia::domain::geometry::polyline::simplify_polyline(&gaia_pts, IndexOffset::from_base(eps))
        .into_iter()
        .map(|[x, y]| [x.into_base(), y.into_base()])
        .collect()
}

/// Seven scale-, translation-, and rotation-invariant Hu moments of a binary/weighted image.
#[must_use]
pub fn hu_moments(img: &GrayImage) -> [f64; 7] {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let mut m00 = 0.0_f64;
    let mut m10 = 0.0_f64;
    let mut m01 = 0.0_f64;
    for y in 0..h {
        for x in 0..w {
            let v = f64::from(img.as_raw()[y * w + x]);
            m00 += v;
            m10 += x as f64 * v;
            m01 += y as f64 * v;
        }
    }
    if m00 <= 1e-12 {
        return [0.0; 7];
    }
    let cx = m10 / m00;
    let cy = m01 / m00;
    let (mut mu20, mut mu02, mut mu11) = (0.0, 0.0, 0.0);
    let (mut mu30, mut mu03, mut mu21, mut mu12) = (0.0, 0.0, 0.0, 0.0);
    for y in 0..h {
        let dy = y as f64 - cy;
        for x in 0..w {
            let v = f64::from(img.as_raw()[y * w + x]);
            let dx = x as f64 - cx;
            mu20 += dx * dx * v;
            mu02 += dy * dy * v;
            mu11 += dx * dy * v;
            mu30 += dx * dx * dx * v;
            mu03 += dy * dy * dy * v;
            mu21 += dx * dx * dy * v;
            mu12 += dx * dy * dy * v;
        }
    }
    let n2 = m00 * m00;
    let n3 = m00.powf(2.5);
    let (n20, n02, n11) = (mu20 / n2, mu02 / n2, mu11 / n2);
    let (n30, n03, n21, n12) = (mu30 / n3, mu03 / n3, mu21 / n3, mu12 / n3);
    let h1 = n20 + n02;
    let h2 = (n20 - n02).powi(2) + 4.0 * n11 * n11;
    let h3 = (n30 - 3.0 * n12).powi(2) + (3.0 * n21 - n03).powi(2);
    let h4 = (n30 + n12).powi(2) + (n21 + n03).powi(2);
    let h5 = (n30 - 3.0 * n12) * (n30 + n12) * ((n30 + n12).powi(2) - 3.0 * (n21 + n03).powi(2))
        + (3.0 * n21 - n03) * (n21 + n03) * (3.0 * (n30 + n12).powi(2) - (n21 + n03).powi(2));
    let h6 = (n20 - n02) * ((n30 + n12).powi(2) - (n21 + n03).powi(2))
        + 4.0 * n11 * (n30 + n12) * (n21 + n03);
    let h7 = (3.0 * n21 - n03) * (n30 + n12) * ((n30 + n12).powi(2) - 3.0 * (n21 + n03).powi(2))
        - (n30 - 3.0 * n12) * (n21 + n03) * (3.0 * (n30 + n12).powi(2) - (n21 + n03).powi(2));
    [h1, h2, h3, h4, h5, h6, h7]
}

/// Standard Hough line transform returning `(rho_px, theta_rad, votes)` above `min_votes`.
#[must_use]
pub fn hough_lines(edges: &GrayImage, theta_bins: usize, min_votes: u32) -> Vec<(f64, f64, u32)> {
    let w = edges.width() as usize;
    let h = edges.height() as usize;
    if w == 0 || h == 0 || theta_bins == 0 {
        return Vec::new();
    }
    let diag = f64::hypot(w as f64, h as f64).ceil();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rho_bins = (2.0 * diag) as usize + 1;
    let Some(acc_len) = rho_bins.checked_mul(theta_bins) else {
        return Vec::new();
    };
    let mut acc = vec![0u32; acc_len];
    let thetas: Vec<(f64, f64, f64)> = (0..theta_bins)
        .map(|i| {
            let t = std::f64::consts::PI * (i as f64) / (theta_bins as f64);
            (t, t.cos(), t.sin())
        })
        .collect();
    for y in 0..h {
        for x in 0..w {
            if edges.as_raw()[y * w + x] == 0 {
                continue;
            }
            for (ti, &(_, ct, st)) in thetas.iter().enumerate() {
                let rho = x as f64 * ct + y as f64 * st + diag;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let ri = rho.round().clamp(0.0, (rho_bins - 1) as f64) as usize;
                acc[ri * theta_bins + ti] += 1;
            }
        }
    }
    let mut lines = Vec::new();
    for ri in 0..rho_bins {
        for ti in 0..theta_bins {
            let votes = acc[ri * theta_bins + ti];
            if votes >= min_votes {
                lines.push((ri as f64 - diag, thetas[ti].0, votes));
            }
        }
    }
    lines.sort_by_key(|line| std::cmp::Reverse(line.2));
    lines
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn otsu_separates_bimodal_image() {
        let mut data = vec![20u8; 32 * 32];
        for v in &mut data[512..] {
            *v = 220;
        }
        let img = GrayImage::from_raw(32, 32, data).unwrap();
        let t = otsu_threshold(&img);
        assert!((20..220).contains(&t), "unexpected Otsu threshold {t}");

        // Adaptive threshold separates dark bars under a strong horizontal lighting ramp.
        let mut ramp = vec![0u8; 64 * 32];
        for y in 0..32usize {
            for x in 0..64usize {
                let bg = 60.0 + 180.0 * (x as f64 / 63.0);
                let is_dark = (8..14).contains(&x) || (50..56).contains(&x);
                ramp[y * 64 + x] = if is_dark { bg * 0.25 } else { bg }.round() as u8;
            }
        }
        let ramp_img = GrayImage::from_raw(64, 32, ramp).unwrap();
        let adapt = adaptive_threshold_mean(&ramp_img, 15, 7.0);
        assert_eq!(adapt.pixel(11, 16).unwrap()[0], 0);
        assert_eq!(adapt.pixel(53, 16).unwrap()[0], 0);
        assert_eq!(adapt.pixel(32, 16).unwrap()[0], 255);
    }

    #[test]
    fn convex_hull_square_with_interior_point() {
        let pts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]];
        let hull = convex_hull(&pts);
        assert_eq!(hull.len(), 4);
    }

    #[test]
    fn hu_moments_invariant_to_translation() {
        let mut d1 = vec![0u8; 32 * 32];
        let mut d2 = vec![0u8; 32 * 32];
        for y in 4..12 {
            for x in 4..10 {
                d1[y * 32 + x] = 255;
                d2[(y + 10) * 32 + (x + 12)] = 255;
            }
        }
        let h1 = hu_moments(&GrayImage::from_raw(32, 32, d1).unwrap());
        let h2 = hu_moments(&GrayImage::from_raw(32, 32, d2).unwrap());
        for i in 0..7 {
            assert!((h1[i] - h2[i]).abs() < 1e-10, "Hu[{i}] mismatch");
        }
    }

    #[test]
    fn douglas_peucker_handles_nan_and_negative_epsilon() {
        let out = douglas_peucker(&[[f64::NAN, 0.0], [1.0, 1.0], [2.0, 0.0]], -2.0);
        assert_eq!(out.len(), 2);
        let hull_nan = convex_hull(&[[0.0, 0.0], [1.0, 0.0], [f64::NAN, 0.0]]);
        assert_eq!(hull_nan, vec![[0.0, 0.0], [1.0, 0.0]]);
        let hull_inf = convex_hull(&[[0.0, 0.0], [1.0, 0.0], [f64::INFINITY, 0.0]]);
        assert_eq!(hull_inf, vec![[0.0, 0.0], [1.0, 0.0]]);
        let hull_dup = convex_hull(&[[0.0, 0.0], [0.0, 0.0]]);
        assert_eq!(hull_dup, vec![[0.0, 0.0]]);
    }

    #[test]
    fn adaptive_threshold_mean_handles_max_block_size() {
        let img = GrayImage::from_pixel(8, 8, &[120]).unwrap();
        let out = adaptive_threshold_mean(&img, usize::MAX, 2.0);
        assert_eq!(out.dimensions(), (8, 8));
        assert!(out.as_raw().iter().all(|&v| v == 255));
    }
}
