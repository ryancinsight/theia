//! `ChArUco` calibration board geometry, rendering, and occlusion-tolerant corner detection.
//!
//! Combines `4×4` `ArUco` marker identification with chessboard saddle interpolation and
//! subpixel corner refinement (`cv2.aruco.CharucoDetector` equivalent).

use crate::fiducial::detect_aruco_4x4_markers;
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use leto::{Vector2, Vector3};
use std::collections::BTreeMap;
use theia_calib::homography_dlt;
use theia_core::GrayImage;
use theia_features::corner_subpix;

/// A detected and subpixel-refined `ChArUco` inner chessboard corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharucoCorner {
    /// Row-major inner chessboard corner identifier `0..(squares_x - 1) * (squares_y - 1)`.
    pub id: u32,
    /// Subpixel-refined 2-D image coordinates `[x, y]`.
    pub pixel: [f64; 2],
    /// Metric 3-D board coordinates `[x_mm, y_mm, 0.0]` in millimeters.
    pub point_3d_mm: Vector3<f64>,
    /// Number of adjacent detected `ArUco` markers that voted for this corner (`1` or `2`).
    pub supporting_markers: usize,
}

/// Parametric `ChArUco` chessboard + `ArUco` `4×4` fiducial calibration board.
///
/// Chessboard cells `(cx, cy)` alternate black (`(cx + cy) % 2 == 0`) and white
/// (`(cx + cy) % 2 == 1`); each white cell carries a centered `4×4` `ArUco` marker assigned
/// sequentially from `dict` in row-major order.
#[derive(Clone, Debug)]
pub struct CharucoBoard {
    squares_x: u32,
    squares_y: u32,
    square_mm: f64,
    marker_mm: f64,
    dict: Vec<(u32, u16)>,
    marker_cells: BTreeMap<u32, (u32, u32)>,
}

impl CharucoBoard {
    /// Construct a validated `ChArUco` board using SI physical units (`aequitas::Length`).
    ///
    /// Returns `None` if `squares_x < 2`, `squares_y < 2`, lengths are non-positive or
    /// non-finite, `marker_length >= 0.92 * square_length`, or `dict` contains fewer entries
    /// than the number of white squares on the board.
    #[must_use]
    pub fn try_new(
        squares_x: u32,
        squares_y: u32,
        square_length: Length<f64>,
        marker_length: Length<f64>,
        dict: &[(u32, u16)],
    ) -> Option<Self> {
        let square_mm = square_length.in_unit::<Millimeter>();
        let marker_mm = marker_length.in_unit::<Millimeter>();
        if squares_x < 2
            || squares_y < 2
            || !square_mm.is_finite()
            || !marker_mm.is_finite()
            || square_mm <= 0.0
            || marker_mm <= 0.0
            || marker_mm >= 0.92 * square_mm
        {
            return None;
        }
        let mut marker_cells = BTreeMap::new();
        let mut next_idx = 0usize;
        for cy in 0..squares_y {
            for cx in 0..squares_x {
                if (cx + cy) % 2 == 1 {
                    let &(id, _) = dict.get(next_idx)?;
                    if marker_cells.insert(id, (cx, cy)).is_some() {
                        return None;
                    }
                    next_idx += 1;
                }
            }
        }
        Some(Self {
            squares_x,
            squares_y,
            square_mm,
            marker_mm,
            dict: dict[..next_idx].to_vec(),
            marker_cells,
        })
    }

    /// Number of chessboard squares along `(X, Y)`.
    #[must_use]
    pub const fn grid_size(&self) -> (u32, u32) {
        (self.squares_x, self.squares_y)
    }

    /// Total number of inner chessboard saddle corners `(squares_x - 1) * (squares_y - 1)`.
    #[must_use]
    pub const fn num_chessboard_corners(&self) -> usize {
        ((self.squares_x - 1) * (self.squares_y - 1)) as usize
    }

    /// Dictionary slice of `(id, codeword)` entries placed on this board.
    #[must_use]
    pub fn dictionary(&self) -> &[(u32, u16)] {
        &self.dict
    }

    /// 3-D metric coordinates (`z = 0`, millimeters) of inner chessboard corner `corner_id`.
    #[must_use]
    pub fn chessboard_corner_mm(&self, corner_id: u32) -> Option<Vector3<f64>> {
        let cols = self.squares_x - 1;
        let rows = self.squares_y - 1;
        let cx = corner_id % cols;
        let cy = corner_id / cols;
        if cy >= rows {
            return None;
        }
        Some(Vector3::new(
            f64::from(cx + 1) * self.square_mm,
            f64::from(cy + 1) * self.square_mm,
            0.0,
        ))
    }

    /// 3-D metric corners `[TL, TR, BR, BL]` (`z = 0`, millimeters) of marker `marker_id`.
    #[must_use]
    pub fn marker_corners_mm(&self, marker_id: u32) -> Option<[Vector3<f64>; 4]> {
        let &(cx, cy) = self.marker_cells.get(&marker_id)?;
        let margin = 0.5 * (self.square_mm - self.marker_mm);
        let x0 = f64::from(cx) * self.square_mm + margin;
        let y0 = f64::from(cy) * self.square_mm + margin;
        let x1 = x0 + self.marker_mm;
        let y1 = y0 + self.marker_mm;
        Some([
            Vector3::new(x0, y0, 0.0),
            Vector3::new(x1, y0, 0.0),
            Vector3::new(x1, y1, 0.0),
            Vector3::new(x0, y1, 0.0),
        ])
    }

    /// Inner chessboard corner IDs adjacent to `marker_id` (up to `4`).
    #[must_use]
    pub fn adjacent_corners(&self, marker_id: u32) -> Vec<u32> {
        let Some(&(cx, cy)) = self.marker_cells.get(&marker_id) else {
            return Vec::new();
        };
        let cols = self.squares_x - 1;
        let rows = self.squares_y - 1;
        let mut out = Vec::with_capacity(4);
        let candidates = [
            (cx.checked_sub(1), cy.checked_sub(1)),
            (Some(cx), cy.checked_sub(1)),
            (Some(cx), Some(cy)),
            (cx.checked_sub(1), Some(cy)),
        ];
        for (ox, oy) in candidates {
            if let (Some(ix), Some(iy)) = (ox, oy)
                && ix < cols
                && iy < rows
            {
                out.push(iy * cols + ix);
            }
        }
        out
    }

    /// Render a crisp synthetic grayscale image of this `ChArUco` board with white quiet margin.
    ///
    /// Returns `None` if `pixels_per_square < 18` or dimensions overflow.
    #[must_use]
    pub fn render_gray(&self, pixels_per_square: u32, margin_px: u32) -> Option<GrayImage> {
        if pixels_per_square < 18 {
            return None;
        }
        let w = self
            .squares_x
            .checked_mul(pixels_per_square)?
            .checked_add(margin_px.checked_mul(2)?)?;
        let h = self
            .squares_y
            .checked_mul(pixels_per_square)?
            .checked_add(margin_px.checked_mul(2)?)?;
        let mut data = vec![245u8; (w as usize).checked_mul(h as usize)?];
        let code_map: BTreeMap<u32, u16> = self.dict.iter().copied().collect();
        let marker_px = ((f64::from(pixels_per_square) * self.marker_mm / self.square_mm).round()
            as u32)
            .clamp(12, pixels_per_square.saturating_sub(4));
        let pad_px = (pixels_per_square - marker_px) / 2;

        // Paint black chessboard squares.
        for cy in 0..self.squares_y {
            for cx in 0..self.squares_x {
                if (cx + cy) % 2 == 0 {
                    let x0 = margin_px + cx * pixels_per_square;
                    let y0 = margin_px + cy * pixels_per_square;
                    for dy in 0..pixels_per_square {
                        let row = (y0 + dy) as usize * w as usize;
                        for dx in 0..pixels_per_square {
                            data[row + (x0 + dx) as usize] = 15;
                        }
                    }
                }
            }
        }

        // Paint 6x6 ArUco markers inside white squares.
        for (&id, &(cx, cy)) in &self.marker_cells {
            let Some(&code) = code_map.get(&id) else {
                continue;
            };
            let mx0 = margin_px + cx * pixels_per_square + pad_px;
            let my0 = margin_px + cy * pixels_per_square + pad_px;
            for dy in 0..marker_px {
                let cell_r = ((dy * 6) / marker_px).min(5);
                let row = (my0 + dy) as usize * w as usize;
                for dx in 0..marker_px {
                    let cell_c = ((dx * 6) / marker_px).min(5);
                    let is_border = cell_r == 0 || cell_r == 5 || cell_c == 0 || cell_c == 5;
                    let white = if is_border {
                        false
                    } else {
                        let bit_idx = (cell_r - 1) * 4 + (cell_c - 1);
                        ((code >> (15 - bit_idx)) & 1) == 1
                    };
                    data[row + (mx0 + dx) as usize] = if white { 245 } else { 15 };
                }
            }
        }
        GrayImage::from_raw(w, h, data).ok()
    }
}

/// Bilinearly sample a grayscale image at floating-point pixel coordinates `(x, y)`.
#[inline]
fn sample_gray_bilinear(img: &GrayImage, x: f64, y: f64) -> Option<f64> {
    let w = i64::from(img.width());
    let h = i64::from(img.height());
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x > (w - 1) as f64
        || y > (h - 1) as f64
    {
        return None;
    }
    let x0 = x.floor() as i64;
    let y0 = y.floor() as i64;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let at = |ix: i64, iy: i64| f64::from(img.pixel(ix as u32, iy as u32).map_or(0, |p| p[0]));
    let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
    let bot = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
    Some(top * (1.0 - fy) + bot * fy)
}

#[derive(Default)]
struct CornerVote {
    sum_u: f64,
    sum_v: f64,
    sum_side: f64,
    sum_du_x: f64,
    sum_du_y: f64,
    sum_dv_x: f64,
    sum_dv_y: f64,
    count: usize,
}

/// Verify that a refined `ChArUco` candidate sits on a genuine visible chessboard saddle corner
/// (rejects occluded corners covered by uniform patches or straight occluder edges).
fn is_valid_chessboard_saddle(
    img: &GrayImage,
    pixel: [f64; 2],
    du: [f64; 2],
    dv: [f64; 2],
    tl_is_black: bool,
    radius: isize,
) -> bool {
    // 1) Board-aligned 4-quadrant saddle polarity & contrast check (invariant to rotation/perspective).
    let Some(q_tl) = sample_gray_bilinear(img, pixel[0] - du[0] - dv[0], pixel[1] - du[1] - dv[1])
    else {
        return false;
    };
    let Some(q_tr) = sample_gray_bilinear(img, pixel[0] + du[0] - dv[0], pixel[1] + du[1] - dv[1])
    else {
        return false;
    };
    let Some(q_br) = sample_gray_bilinear(img, pixel[0] + du[0] + dv[0], pixel[1] + du[1] + dv[1])
    else {
        return false;
    };
    let Some(q_bl) = sample_gray_bilinear(img, pixel[0] - du[0] + dv[0], pixel[1] - du[1] + dv[1])
    else {
        return false;
    };
    let (black_max, white_min) = if tl_is_black {
        (q_tl.max(q_br), q_tr.min(q_bl))
    } else {
        (q_tr.max(q_bl), q_tl.min(q_br))
    };
    if white_min - black_max < 18.0 {
        return false;
    }

    // 2) Local gradient structure tensor must have two non-degenerate eigenvalues (rejects 1-D edges).
    let (mut gxx, mut gxy, mut gyy) = (0.0_f64, 0.0_f64, 0.0_f64);
    let r = radius.clamp(2, 6);
    for dy in -r..=r {
        for dx in -r..=r {
            let px = pixel[0] + dx as f64;
            let py = pixel[1] + dy as f64;
            let (Some(xp), Some(xm), Some(yp), Some(ym)) = (
                sample_gray_bilinear(img, px + 1.0, py),
                sample_gray_bilinear(img, px - 1.0, py),
                sample_gray_bilinear(img, px, py + 1.0),
                sample_gray_bilinear(img, px, py - 1.0),
            ) else {
                continue;
            };
            let gx = 0.5 * (xp - xm);
            let gy = 0.5 * (yp - ym);
            gxx += gx * gx;
            gxy += gx * gy;
            gyy += gy * gy;
        }
    }
    let trace = gxx + gyy;
    let disc = ((gxx - gyy).powi(2) + 4.0 * gxy * gxy).max(0.0).sqrt();
    let max_eig = 0.5 * (trace + disc);
    let min_eig = 0.5 * (trace - disc);
    min_eig.is_finite() && max_eig > 0.0 && min_eig > 20.0 && min_eig > 0.02 * max_eig
}

/// Detect and subpixel-refine visible `ChArUco` chessboard corners in `img`.
///
/// Tolerates partial board occlusion and uneven illumination: any inner chessboard corner adjacent
/// to at least one decoded `ArUco` marker is projected via that marker's local homography, averaged
/// across all supporting markers, refined to subpixel accuracy with [`theia_features::corner_subpix`],
/// and validated via board-aligned 4-quadrant saddle polarity and structure-tensor cornerness so
/// occluded corners are never hallucinated.
#[must_use]
pub fn detect_charuco_corners(
    img: &GrayImage,
    board: &CharucoBoard,
    max_hamming: u32,
) -> Vec<CharucoCorner> {
    let markers = detect_aruco_4x4_markers(img, board.dictionary(), max_hamming);
    if markers.is_empty() {
        return Vec::new();
    }
    // Offset from inner corner into the white quiet margin / black square (strictly avoids marker border).
    let delta_mm = 0.275 * (board.square_mm - board.marker_mm);
    let mut votes: BTreeMap<u32, CornerVote> = BTreeMap::new();
    for m in &markers {
        let Some(m_mm) = board.marker_corners_mm(m.id) else {
            continue;
        };
        let src: Vec<Vector2<f64>> = m_mm.iter().map(|p| Vector2::new(p.x, p.y)).collect();
        let dst: Vec<Vector2<f64>> = m
            .corners
            .iter()
            .map(|&c| Vector2::new(c[0], c[1]))
            .collect();
        let Some(h) = homography_dlt(&src, &dst) else {
            continue;
        };
        let proj_pt = |bx: f64, by: f64| -> Option<[f64; 2]> {
            let p = h * Vector3::new(bx, by, 1.0);
            if !p.z.is_finite() || p.z.abs() < 1e-9 {
                return None;
            }
            let u = p.x / p.z;
            let v = p.y / p.z;
            (u.is_finite() && v.is_finite()).then_some([u, v])
        };
        // Estimate marker side in pixels for adaptive subpixel search radius & jump guard.
        let side_px = ((dst[1] - dst[0]).norm() + (dst[2] - dst[1]).norm()) * 0.5;
        for cid in board.adjacent_corners(m.id) {
            let Some(c3) = board.chessboard_corner_mm(cid) else {
                continue;
            };
            let Some([u, v]) = proj_pt(c3.x, c3.y) else {
                continue;
            };
            if u < 2.0
                || v < 2.0
                || u >= f64::from(img.width()) - 2.0
                || v >= f64::from(img.height()) - 2.0
            {
                continue;
            }
            let Some([ux, uy]) = proj_pt(c3.x + delta_mm, c3.y) else {
                continue;
            };
            let Some([vx, vy]) = proj_pt(c3.x, c3.y + delta_mm) else {
                continue;
            };
            let entry = votes.entry(cid).or_default();
            entry.sum_u += u;
            entry.sum_v += v;
            entry.sum_side += side_px;
            entry.sum_du_x += ux - u;
            entry.sum_du_y += uy - v;
            entry.sum_dv_x += vx - u;
            entry.sum_dv_y += vy - v;
            entry.count += 1;
        }
    }

    let cols = board.squares_x - 1;
    let mut out = Vec::with_capacity(votes.len());
    for (cid, vote) in votes {
        let Some(point_3d_mm) = board.chessboard_corner_mm(cid) else {
            continue;
        };
        let inv = 1.0 / vote.count as f64;
        let seed = [vote.sum_u * inv, vote.sum_v * inv];
        let avg_marker_px = vote.sum_side * inv;
        let radius = ((avg_marker_px * 0.14).round() as isize).clamp(3, 9);
        let refined = corner_subpix(img, seed, radius, 15);
        let jump = (refined[0] - seed[0]).hypot(refined[1] - seed[1]);
        let pixel = if jump.is_finite() && jump <= (avg_marker_px * 0.45).max(4.0) {
            refined
        } else {
            seed
        };
        let du = [vote.sum_du_x * inv, vote.sum_du_y * inv];
        let dv = [vote.sum_dv_x * inv, vote.sum_dv_y * inv];
        let ix = cid % cols;
        let iy = cid / cols;
        let tl_is_black = (ix + iy).is_multiple_of(2);
        if !is_valid_chessboard_saddle(img, pixel, du, dv, tl_is_black, radius) {
            continue;
        }
        out.push(CharucoCorner {
            id: cid,
            pixel,
            point_3d_mm,
            supporting_markers: vote.count,
        });
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::fiducial::ARUCO_4X4_SAMPLE_DICT;
    use theia_calib::pnp_epnp;
    use theia_core::{CameraModel, CameraPose, Pinhole, Reflect101, so3_exp};
    use theia_imgproc::warp_perspective_gray;

    #[test]
    fn charuco_detects_all_corners_handles_occlusion_and_recovers_pose() {
        let board = CharucoBoard::try_new(
            4,
            4,
            Length::from_unit::<Millimeter>(40.0),
            Length::from_unit::<Millimeter>(28.0),
            ARUCO_4X4_SAMPLE_DICT,
        )
        .unwrap();
        assert_eq!(board.grid_size(), (4, 4));
        assert_eq!(board.num_chessboard_corners(), 9);

        let sq_px = 60u32;
        let margin = 24u32;
        let img = board.render_gray(sq_px, margin).unwrap();
        let corners = detect_charuco_corners(&img, &board, 1);
        assert_eq!(corners.len(), 9, "expected all 9 inner corners");
        for c in &corners {
            let col = c.id % 3;
            let row = c.id / 3;
            let gx = f64::from(margin + (col + 1) * sq_px);
            let gy = f64::from(margin + (row + 1) * sq_px);
            let err = (c.pixel[0] - gx).hypot(c.pixel[1] - gy);
            assert!(err < 1.5, "corner {} err={err}", c.id);
        }

        // Partial occlusion: paint white over the right half of the board.
        let mut occ_raw = img.as_raw().to_vec();
        let (w, h) = (img.width() as usize, img.height() as usize);
        for y in 0..h {
            for x in (w / 2 + 10)..w {
                occ_raw[y * w + x] = 245;
            }
        }
        let occ_img = GrayImage::from_raw(img.width(), img.height(), occ_raw).unwrap();
        let occ_corners = detect_charuco_corners(&occ_img, &board, 1);
        assert!(
            occ_corners.len() >= 4 && occ_corners.len() < 9,
            "expected partial recovery under occlusion, got {}",
            occ_corners.len()
        );

        // Perspective-warped board -> calibrated 6-DOF pose recovery via EPnP!
        let cam = Pinhole::try_new(700.0, 700.0, 200.0, 200.0).unwrap();
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.18, -0.22, 0.08)),
            Vector3::new(-75.0, -70.0, 420.0),
        );
        // Compute homography from rendered board image to camera image.
        let board_img_pts = [
            Vector2::new(f64::from(margin), f64::from(margin)),
            Vector2::new(f64::from(margin + 4 * sq_px), f64::from(margin)),
            Vector2::new(f64::from(margin + 4 * sq_px), f64::from(margin + 4 * sq_px)),
            Vector2::new(f64::from(margin), f64::from(margin + 4 * sq_px)),
        ];
        let board_3d_corners = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(160.0, 0.0, 0.0),
            Vector3::new(160.0, 160.0, 0.0),
            Vector3::new(0.0, 160.0, 0.0),
        ];
        let cam_pts: Vec<Vector2<f64>> = board_3d_corners
            .iter()
            .map(|&p| {
                let u = cam.project(gt.transform_point(p)).unwrap();
                Vector2::new(u.x, u.y)
            })
            .collect();
        let h_proj = homography_dlt(&board_img_pts, &cam_pts).unwrap();
        let warped = warp_perspective_gray::<Reflect101>(&img, &h_proj, 400, 400);
        let det = detect_charuco_corners(&warped, &board, 1);
        assert!(det.len() >= 6, "warped charuco detected {}", det.len());
        let w3: Vec<Vector3<f64>> = det.iter().map(|c| c.point_3d_mm).collect();
        let px: Vec<Vector2<f64>> = det
            .iter()
            .map(|c| Vector2::new(c.pixel[0], c.pixel[1]))
            .collect();
        let est = pnp_epnp(&cam, &w3, &px).unwrap();
        assert!(
            est.rotation_angle_rad(&gt) < 0.03,
            "rot_err={}",
            est.rotation_angle_rad(&gt)
        );
        assert!(
            (est.t - gt.t).norm() < 6.0,
            "t_err_mm={}",
            (est.t - gt.t).norm()
        );
    }

    #[test]
    fn charuco_rejects_occluded_corner_and_handles_lighting_gradient() {
        use crate::fiducial::ARUCO_DICT_4X4_50;

        let board = CharucoBoard::try_new(
            4,
            4,
            Length::from_unit::<Millimeter>(40.0),
            Length::from_unit::<Millimeter>(28.0),
            ARUCO_DICT_4X4_50,
        )
        .unwrap();
        let sq_px = 60u32;
        let margin = 24u32;
        let img = board.render_gray(sq_px, margin).unwrap();
        let (w, h) = (img.width() as usize, img.height() as usize);

        // 1) Occlude ONLY inner corner id=4 (center at margin + 2*sq_px) with a white patch
        // while keeping all 8 surrounding ArUco markers intact. Must NOT hallucinate corner 4!
        let mut patch_raw = img.as_raw().to_vec();
        let cx = (margin + 2 * sq_px) as usize;
        let cy = (margin + 2 * sq_px) as usize;
        for y in (cy - 14)..=(cy + 14) {
            for x in (cx - 14)..=(cx + 14) {
                patch_raw[y * w + x] = 245;
            }
        }
        let patch_img = GrayImage::from_raw(img.width(), img.height(), patch_raw).unwrap();
        let patch_corners = detect_charuco_corners(&patch_img, &board, 1);
        assert!(
            !patch_corners.iter().any(|c| c.id == 4),
            "occluded center corner id=4 was falsely hallucinated: {patch_corners:?}"
        );
        assert_eq!(
            patch_corners.len(),
            8,
            "expected exactly the 8 unoccluded corners, got {}",
            patch_corners.len()
        );

        // 2) Apply a strong horizontal illumination ramp (0.30x on left -> 1.0x on right + offset).
        let mut grad_raw = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let gain = 0.30 + 0.70 * (x as f64 / (w - 1) as f64);
                let bias = 45.0 * (x as f64 / (w - 1) as f64);
                let val = (f64::from(img.as_raw()[y * w + x]) * gain + bias).clamp(0.0, 255.0);
                grad_raw[y * w + x] = val.round() as u8;
            }
        }
        let grad_img = GrayImage::from_raw(img.width(), img.height(), grad_raw).unwrap();
        let grad_corners = detect_charuco_corners(&grad_img, &board, 1);
        assert_eq!(
            grad_corners.len(),
            9,
            "expected all 9 corners under illumination gradient, got {}",
            grad_corners.len()
        );
        for c in &grad_corners {
            let col = c.id % 3;
            let row = c.id / 3;
            let gx = f64::from(margin + (col + 1) * sq_px) - 0.5;
            let gy = f64::from(margin + (row + 1) * sq_px) - 0.5;
            let err = (c.pixel[0] - gx).hypot(c.pixel[1] - gy);
            assert!(err < 0.75, "gradient corner {} err={err}", c.id);
        }
    }
}
