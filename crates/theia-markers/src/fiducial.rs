//! `ArUco` 4×4 fiducial detection, decoding, and metric 6-DOF pose estimation.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use leto::{Vector2, Vector3};
use theia_calib::{homography_dlt, pnp_planar_homography, resect};
use theia_core::{CameraModel, CameraPose, GrayImage, Reflect101};
use theia_features::corner_subpix;
use theia_imgproc::{
    adaptive_threshold_mean, connected_components, convex_hull, douglas_peucker, otsu_threshold,
    threshold_binary, warp_perspective_gray,
};

/// Detected square fiducial marker with decoded ID and subpixel corners (CCW from top-left).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectedMarker {
    /// Decoded marker identifier.
    pub id: u32,
    /// Ordered 2-D corner coordinates `[TL, TR, BR, BL]`.
    pub corners: [[f64; 2]; 4],
    /// Minimum Hamming distance to the matched dictionary codeword.
    pub hamming_errors: u32,
}

/// Compact 8-marker `4×4` sample dictionary (16-bit codewords, row-major) used in unit tests.
///
/// For OpenCV-interoperable `DICT_4X4_50` boards, use [`ARUCO_DICT_4X4_50`].
pub const ARUCO_4X4_SAMPLE_DICT: &[(u32, u16)] = &[
    (0, 0x456F),
    (1, 0x1A93),
    (2, 0x73D2),
    (3, 0xB8C5),
    (4, 0x2F68),
    (5, 0xE14A),
    (6, 0x9C36),
    (7, 0x67B1),
];

/// Canonical `OpenCV` `DICT_4X4_50` dictionary (50 16-bit codewords, row-major, bit-exact with
/// `cv2.aruco.DICT_4X4_50`).
pub const ARUCO_DICT_4X4_50: &[(u32, u16)] = &[
    (0, 0xB532),
    (1, 0x0F9A),
    (2, 0x332D),
    (3, 0x9946),
    (4, 0x549E),
    (5, 0x79CD),
    (6, 0x9E2E),
    (7, 0xC4F2),
    (8, 0xFEDA),
    (9, 0xCF56),
    (10, 0xF991),
    (11, 0x11A7),
    (12, 0x0EB7),
    (13, 0x2A0F),
    (14, 0x24B1),
    (15, 0x263E),
    (16, 0x4665),
    (17, 0x6600),
    (18, 0x6C5E),
    (19, 0x76AF),
    (20, 0x868B),
    (21, 0xB02B),
    (22, 0xCCD5),
    (23, 0xDD82),
    (24, 0xFE47),
    (25, 0x9471),
    (26, 0xACE4),
    (27, 0xA554),
    (28, 0x2123),
    (29, 0x346F),
    (30, 0x4415),
    (31, 0x57B2),
    (32, 0x9ECF),
    (33, 0xF0CB),
    (34, 0x08AE),
    (35, 0x0929),
    (36, 0x1875),
    (37, 0x04FF),
    (38, 0x0DF6),
    (39, 0x1C5A),
    (40, 0x1718),
    (41, 0x2A28),
    (42, 0x328C),
    (43, 0x38B2),
    (44, 0x24E8),
    (45, 0x2EEB),
    (46, 0x2D3F),
    (47, 0x4B64),
    (48, 0x502E),
    (49, 0x5013),
];

/// Rotate a 4×4 bitmask 90° clockwise.
#[must_use]
pub fn rotate_4x4_cw(bits: u16) -> u16 {
    let mut out = 0u16;
    for r in 0..4u16 {
        for c in 0..4u16 {
            let bit = (bits >> (15 - (r * 4 + c))) & 1;
            let nr = c;
            let nc = 3 - r;
            out |= bit << (15 - (nr * 4 + nc));
        }
    }
    out
}

/// Decode a sampled 4×4 binary codeword against a dictionary allowing up to `max_hamming` flips.
#[must_use]
pub fn decode_4x4_codeword(
    sampled: u16,
    dict: &[(u32, u16)],
    max_hamming: u32,
) -> Option<(u32, usize, u32)> {
    let mut best: Option<(u32, usize, u32)> = None;
    for &(id, code) in dict {
        let mut rot_bits = sampled;
        for rot in 0..4usize {
            let dist = (rot_bits ^ code).count_ones();
            if dist <= max_hamming && best.is_none_or(|(_, _, bd)| dist < bd) {
                best = Some((id, rot, dist));
            }
            rot_bits = rotate_4x4_cw(rot_bits);
        }
    }
    best
}

/// Sample a 6×6 grid (1-cell black border + 4×4 data) inside a rectified square patch.
#[must_use]
pub fn sample_marker_bits_4x4(patch: &GrayImage, threshold: u8) -> Option<u16> {
    if patch.width() < 6 || patch.height() < 6 {
        return None;
    }
    let cell_w = f64::from(patch.width()) / 6.0;
    let cell_h = f64::from(patch.height()) / 6.0;
    let mut bits = 0u16;
    for r in 0..6u32 {
        for c in 0..6u32 {
            let x = ((f64::from(c) + 0.5) * cell_w).floor() as u32;
            let y = ((f64::from(r) + 0.5) * cell_h).floor() as u32;
            let is_white = patch.pixel(x, y).map_or(0, |p| p[0]) > threshold;
            let is_border = r == 0 || r == 5 || c == 0 || c == 5;
            if is_border && is_white {
                return None;
            }
            if !is_border && is_white {
                let idx = (r - 1) * 4 + (c - 1);
                bits |= 1u16 << (15 - idx);
            }
        }
    }
    Some(bits)
}

/// Estimate metric 6-DOF pose of a square marker (`4` coplanar corners) or multi-point board.
#[must_use]
pub fn estimate_fiducial_pose<C: CameraModel<f64>>(
    cam: &C,
    corners_px: &[[f64; 2]],
    model_pts_mm: &[Vector3<f64>],
    threshold_px: f64,
    seed: u64,
) -> Option<(CameraPose, f64)> {
    let pixels: Vec<Vector2<f64>> = corners_px
        .iter()
        .map(|&c| Vector2::new(c[0], c[1]))
        .collect();
    if model_pts_mm.len() == pixels.len() && model_pts_mm.len() >= 4 {
        let is_planar = model_pts_mm.iter().all(|p| p.z.abs() < 1e-6);
        if is_planar {
            return pnp_planar_homography(cam, model_pts_mm, &pixels);
        }
    }
    let (pose, _, rms) = resect(cam, model_pts_mm, &pixels, threshold_px, seed)?;
    Some((pose, rms))
}

/// Extract and decode `4×4` `ArUco` marker candidates from an inverted foreground binary mask.
#[allow(clippy::too_many_lines)]
fn detect_aruco_from_mask(
    img: &GrayImage,
    inv: &GrayImage,
    dict: &[(u32, u16)],
    max_hamming: u32,
    found: &mut Vec<DetectedMarker>,
) {
    let (labels, props) = connected_components(inv);
    let w = img.width() as usize;
    let img_w = f64::from(img.width());
    let img_h = f64::from(img.height());
    for p in props {
        if p.area < 100 {
            continue;
        }
        let [min_x, min_y, max_x, max_y] = p.bbox;
        let mut pts = Vec::new();
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                if labels[y as usize * w + x as usize] == p.label
                    && (x == min_x
                        || x == max_x
                        || y == min_y
                        || y == max_y
                        || labels[y as usize * w + x as usize - 1] != p.label
                        || labels[y as usize * w + x as usize + 1] != p.label
                        || labels[(y as usize - 1) * w + x as usize] != p.label
                        || labels[(y as usize + 1) * w + x as usize] != p.label)
                {
                    pts.push([f64::from(x), f64::from(y)]);
                }
            }
        }
        if pts.len() < 4 {
            continue;
        }
        let mut hull = convex_hull(&pts);
        if hull.len() < 4 {
            continue;
        }
        // Start closed polygon at the hull vertex farthest from centroid so Douglas–Peucker
        // begins on a true corner rather than splitting along a quad edge.
        let inv_h = 1.0 / hull.len() as f64;
        let cx: f64 = hull.iter().map(|q| q[0]).sum::<f64>() * inv_h;
        let cy: f64 = hull.iter().map(|q| q[1]).sum::<f64>() * inv_h;
        if let Some((start_idx, _)) = hull.iter().enumerate().max_by(|(_, a), (_, b)| {
            let da = (a[0] - cx).powi(2) + (a[1] - cy).powi(2);
            let db = (b[0] - cx).powi(2) + (b[1] - cy).powi(2);
            da.total_cmp(&db)
        }) {
            hull.rotate_left(start_idx);
        }
        let mut closed = hull;
        closed.push(closed[0]);
        let diag = (f64::from(max_x - min_x)).hypot(f64::from(max_y - min_y));
        let mut approx = douglas_peucker(&closed, (0.04 * diag).max(1.5));
        if approx.len() > 1 {
            approx.pop();
        }
        if approx.len() != 4 {
            continue;
        }
        let src_quad: Vec<Vector2<f64>> = approx.iter().map(|c| Vector2::new(c[0], c[1])).collect();
        let patch_sz = 36u32;
        let last = f64::from(patch_sz - 1);
        let dst_quad = [
            Vector2::new(0.0, 0.0),
            Vector2::new(last, 0.0),
            Vector2::new(last, last),
            Vector2::new(0.0, last),
        ];
        let Some(h) = homography_dlt(&src_quad, &dst_quad) else {
            continue;
        };
        let patch = warp_perspective_gray::<Reflect101>(img, &h, patch_sz, patch_sz);
        // Use per-patch Otsu threshold + contrast guard so shadowed markers decode cleanly.
        let (mut p_min, mut p_max) = (255u8, 0u8);
        for &v in patch.as_raw() {
            p_min = p_min.min(v);
            p_max = p_max.max(v);
        }
        if p_max.saturating_sub(p_min) < 20 {
            continue;
        }
        let patch_thr = otsu_threshold(&patch);
        if let Some(bits) = sample_marker_bits_4x4(&patch, patch_thr)
            && let Some((id, rot, hamming_errors)) = decode_4x4_codeword(bits, dict, max_hamming)
        {
            let mut corners = [[0.0; 2]; 4];
            let shift = (4 - (rot % 4)) % 4;
            for i in 0..4 {
                corners[i] = approx[(i + shift) % 4];
            }
            let side_px = ((corners[1][0] - corners[0][0]).hypot(corners[1][1] - corners[0][1])
                + (corners[2][0] - corners[1][0]).hypot(corners[2][1] - corners[1][1]))
                * 0.5;
            let sub_r = ((side_px * 0.08).round() as isize).clamp(2, 4);
            let max_jump = (side_px * 0.08).clamp(1.5, 3.0);
            for corner in &mut corners {
                if corner[0] >= 2.0
                    && corner[1] >= 2.0
                    && corner[0] < img_w - 2.0
                    && corner[1] < img_h - 2.0
                {
                    let ref_c = corner_subpix(img, *corner, sub_r, 10);
                    let jump = (ref_c[0] - corner[0]).hypot(ref_c[1] - corner[1]);
                    if jump.is_finite() && jump <= max_jump {
                        *corner = ref_c;
                    }
                }
            }
            let center = [
                0.25 * (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]),
                0.25 * (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]),
            ];
            let dedup_r = (0.4 * side_px).max(6.0);
            let existing = found.iter_mut().find(|m| {
                let mc = [
                    0.25 * (m.corners[0][0] + m.corners[1][0] + m.corners[2][0] + m.corners[3][0]),
                    0.25 * (m.corners[0][1] + m.corners[1][1] + m.corners[2][1] + m.corners[3][1]),
                ];
                m.id == id && (mc[0] - center[0]).hypot(mc[1] - center[1]) < dedup_r
            });
            let cand = DetectedMarker {
                id,
                corners,
                hamming_errors,
            };
            if let Some(prev) = existing {
                if cand.hamming_errors < prev.hamming_errors {
                    *prev = cand;
                }
            } else {
                found.push(cand);
            }
        }
    }
}

/// Automatically detect `4×4` `ArUco` markers in a grayscale image via local adaptive mean + Otsu
/// thresholding -> quad extraction -> per-patch Otsu homography decode + subpixel corner refinement.
#[must_use]
pub fn detect_aruco_4x4_markers(
    img: &GrayImage,
    dict: &[(u32, u16)],
    max_hamming: u32,
) -> Vec<DetectedMarker> {
    if img.width() < 16 || img.height() < 16 || dict.is_empty() {
        return Vec::new();
    }
    let invert = |bin: &GrayImage| -> Option<GrayImage> {
        let inv_raw: Vec<u8> = bin
            .as_raw()
            .iter()
            .map(|&v| if v == 0 { 255 } else { 0 })
            .collect();
        GrayImage::from_raw(bin.width(), bin.height(), inv_raw).ok()
    };
    let mut found = Vec::new();
    // Pass 1: local adaptive mean thresholding handles uneven illumination & shadow gradients.
    let min_dim = (img.width().min(img.height()) as usize).max(16);
    let block = ((min_dim / 6) | 1).clamp(15, 51);
    let adapt_bin = adaptive_threshold_mean(img, block, 7.0);
    if let Some(inv_adapt) = invert(&adapt_bin) {
        detect_aruco_from_mask(img, &inv_adapt, dict, max_hamming, &mut found);
    }
    // Pass 2: global Otsu complements adaptive thresholding for very large markers whose dark
    // border exceeds the local window radius.
    let thr = otsu_threshold(img);
    let otsu_bin = threshold_binary(img, thr);
    if let Some(inv_otsu) = invert(&otsu_bin) {
        detect_aruco_from_mask(img, &inv_otsu, dict, max_hamming, &mut found);
    }
    found
}

/// Generate the 4 ordered 3-D corner coordinates of a square fiducial of given side length.
#[must_use]
pub fn square_marker_corners_mm(side_length: Length<f64>) -> [Vector3<f64>; 4] {
    let h = 0.5 * side_length.in_unit::<Millimeter>();
    [
        Vector3::new(-h, -h, 0.0),
        Vector3::new(h, -h, 0.0),
        Vector3::new(h, h, 0.0),
        Vector3::new(-h, h, 0.0),
    ]
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn square_marker_pose_and_image_detection() {
        let cam = theia_core::Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
        let corners_3d = square_marker_corners_mm(Length::from_unit::<Millimeter>(50.0));
        let gt = CameraPose::new(
            theia_core::so3_exp(Vector3::new(0.15, -0.2, 0.1)),
            Vector3::new(10.0, -5.0, 240.0),
        );
        let px: Vec<[f64; 2]> = corners_3d
            .iter()
            .map(|&w| {
                let p = cam.project(gt.transform_point(w)).unwrap();
                [p.x, p.y]
            })
            .collect();
        let (est, rms) = estimate_fiducial_pose(&cam, &px, &corners_3d, 2.0, 42).unwrap();
        assert!(rms < 1e-6, "rms={rms}");
        assert!(est.rotation_angle_rad(&gt) < 1e-6);

        // Render synthetic 6x6 ArUco marker ID 0 on white background and detect it.
        let code = ARUCO_4X4_SAMPLE_DICT[0].1;
        let (w, h) = (96u32, 96u32);
        let mut raw = vec![240u8; (w * h) as usize];
        let cell = 10u32;
        let ox = 18u32;
        let oy = 18u32;
        for r in 0..6u32 {
            for c in 0..6u32 {
                let is_white = if r == 0 || r == 5 || c == 0 || c == 5 {
                    false
                } else {
                    let bit = 15 - ((r - 1) * 4 + (c - 1));
                    (code >> bit) & 1 == 1
                };
                if !is_white {
                    for dy in 0..cell {
                        for dx in 0..cell {
                            raw[((oy + r * cell + dy) * w + ox + c * cell + dx) as usize] = 15;
                        }
                    }
                }
            }
        }
        let img = GrayImage::from_raw(w, h, raw).unwrap();
        let hits = detect_aruco_4x4_markers(&img, ARUCO_4X4_SAMPLE_DICT, 1);
        assert_eq!(hits.len(), 1, "hits={hits:?}");
        assert_eq!(hits[0].id, 0);
        assert_eq!(hits[0].hamming_errors, 0);
    }

    #[test]
    fn aruco_4x4_decode_handles_rotation_and_single_bit_flip() {
        let code = ARUCO_4X4_SAMPLE_DICT[2].1;
        let rotated = rotate_4x4_cw(rotate_4x4_cw(code));
        let noisy = rotated ^ (1u16 << 5);
        let (id, rot, errs) = decode_4x4_codeword(noisy, ARUCO_4X4_SAMPLE_DICT, 2).unwrap();
        assert_eq!(id, 2);
        assert_eq!(rot, 2);
        assert_eq!(errs, 1);

        // Verify detected TL corner orientation for 90° CW and 270° CW rotated markers.
        let code0 = ARUCO_4X4_SAMPLE_DICT[0].1;
        let (w, h, cell, ox, oy) = (96u32, 96u32, 10u32, 18u32, 18u32);
        for (cw_steps, expected_tl) in [(1usize, [77.0_f64, 18.0]), (3usize, [18.0_f64, 77.0])] {
            let mut rot_code = code0;
            for _ in 0..cw_steps {
                rot_code = rotate_4x4_cw(rot_code);
            }
            let mut raw = vec![240u8; (w * h) as usize];
            for r in 0..6u32 {
                for c in 0..6u32 {
                    let is_white = if r == 0 || r == 5 || c == 0 || c == 5 {
                        false
                    } else {
                        let bit = 15 - ((r - 1) * 4 + (c - 1));
                        (rot_code >> bit) & 1 == 1
                    };
                    if !is_white {
                        for dy in 0..cell {
                            for dx in 0..cell {
                                raw[((oy + r * cell + dy) * w + ox + c * cell + dx) as usize] = 15;
                            }
                        }
                    }
                }
            }
            let img = GrayImage::from_raw(w, h, raw).unwrap();
            let hits = detect_aruco_4x4_markers(&img, ARUCO_4X4_SAMPLE_DICT, 0);
            assert_eq!(hits.len(), 1, "cw_steps={cw_steps} hits={hits:?}");
            assert_eq!(hits[0].id, 0);
            let tl = hits[0].corners[0];
            let err = ((tl[0] - expected_tl[0]).powi(2) + (tl[1] - expected_tl[1]).powi(2)).sqrt();
            assert!(
                err < 3.0,
                "cw_steps={cw_steps} got TL={tl:?} expected={expected_tl:?}"
            );
        }
    }
}
