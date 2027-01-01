//! Zhang planar camera calibration and Bouguet stereo rectification.

use crate::epipolar::homography_dlt;
use crate::pnp::pnp_planar_homography;
use leto::{Array2, FixedMatrix, Vector2, Vector3};
use leto_ops::svd_decompose;
use theia_core::{BrownConrady, CameraModel, CameraPose, Pinhole, so3_exp, so3_log};

/// A single planar calibration view pairing `(board_points_2d, image_points_2d)`.
pub type PlanarView<'a> = (&'a [Vector2<f64>], &'a [Vector2<f64>]);

/// Estimate pinhole intrinsics `(fx, fy, cx, cy)` from `>= 3` planar homography views (Zhang 2000).
#[must_use]
pub fn calibrate_pinhole_zhang(views: &[PlanarView<'_>]) -> Option<Pinhole<f64>> {
    if views.len() < 3 {
        return None;
    }
    let mut v_rows = Vec::with_capacity(views.len() * 12);
    let v_ij = |h: &FixedMatrix<f64, 3, 3>, i: usize, j: usize| -> [f64; 6] {
        [
            h[(0, i)] * h[(0, j)],
            h[(0, i)] * h[(1, j)] + h[(1, i)] * h[(0, j)],
            h[(1, i)] * h[(1, j)],
            h[(2, i)] * h[(0, j)] + h[(0, i)] * h[(2, j)],
            h[(2, i)] * h[(1, j)] + h[(1, i)] * h[(2, j)],
            h[(2, i)] * h[(2, j)],
        ]
    };
    let mut count = 0usize;
    for &(board, img) in views {
        let h = homography_dlt(board, img)?;
        let v01 = v_ij(&h, 0, 1);
        let v00 = v_ij(&h, 0, 0);
        let v11 = v_ij(&h, 1, 1);
        v_rows.extend_from_slice(&v01);
        for k in 0..6 {
            v_rows.push(v00[k] - v11[k]);
        }
        count += 2;
    }
    let mat = Array2::from_shape_vec([count, 6], v_rows).ok()?;
    let svd = svd_decompose(&mat.view()).ok()?;
    let v = &svd.right_singular_vectors;
    let b = [
        v[[0, 5]],
        v[[1, 5]],
        v[[2, 5]],
        v[[3, 5]],
        v[[4, 5]],
        v[[5, 5]],
    ];
    let (b11, b12, b22, b13, b23, b33) = (b[0], b[1], b[2], b[3], b[4], b[5]);
    let denom = b11 * b22 - b12 * b12;
    if !denom.is_finite() || denom.abs() < 1e-18 || !b11.is_finite() || b11.abs() < 1e-18 {
        return None;
    }
    let cy = (b12 * b13 - b11 * b23) / denom;
    let lambda = b33 - (b13 * b13 + cy * (b12 * b13 - b11 * b23)) / b11;
    if !lambda.is_finite() || lambda.abs() < 1e-18 {
        return None;
    }
    let fx_sq = lambda / b11;
    let fy_sq = lambda * b11 / denom;
    if !(fx_sq > 0.0 && fy_sq > 0.0 && fx_sq.is_finite() && fy_sq.is_finite()) {
        return None;
    }
    let fx = fx_sq.sqrt();
    let fy = fy_sq.sqrt();
    let gamma = -b12 * fx * fx * fy / lambda;
    let cx = gamma * cy / fy - b13 * fx * fx / lambda;
    Pinhole::try_new(fx, fy, cx, cy).ok()
}

/// Rectification rotation pair `(R1, R2)` aligning stereo epipolar lines horizontally (Bouguet).
///
/// Guarantees `R2 * R1^T * (R1 * (-R^T t))` lies along the rectified `±X` axis while keeping
/// the optical axis oriented toward `+Z`.
#[must_use]
pub fn stereo_rectify_rotations(
    rel_pose: &CameraPose,
) -> Option<(FixedMatrix<f64, 3, 3>, FixedMatrix<f64, 3, 3>)> {
    let t_norm = rel_pose.t.norm();
    if t_norm < 1e-12 || !t_norm.is_finite() {
        return None;
    }
    let omega = so3_log(&rel_pose.r);
    // R_half satisfies R_half * R_half = R, so R2 * R = R1 and R2 * t = R_rect * (R_half^T * t).
    let r_half = so3_exp(omega * 0.5);
    let mut e1 = (r_half.transpose() * rel_pose.t).normalize();
    // Bouguet planar rectification is undefined when baseline is collinear with the optical axis.
    if e1.z.abs() > 0.999 {
        return None;
    }
    // Canonicalize +X sign so standard left-to-right rigs (t.x < 0) stay upright (R[(1,1)] > 0).
    if e1.x < 0.0 || (e1.x.abs() <= 1e-12 && e1.y < 0.0) {
        e1 = -e1;
    }
    let e2 = Vector3::new(-e1.y, e1.x, 0.0).normalize();
    let mut e3 = e1.cross(e2).normalize();
    let mut e2_fix = e2;
    if e3.z < 0.0 {
        e2_fix = -e2_fix;
        e3 = -e3;
    }
    let r_rect = FixedMatrix::from_rows([
        [e1.x, e1.y, e1.z],
        [e2_fix.x, e2_fix.y, e2_fix.z],
        [e3.x, e3.y, e3.z],
    ]);
    let r1 = r_rect * r_half;
    let r2 = r_rect * r_half.transpose();
    Some((r1, r2))
}

/// Full nonlinear Zhang + `BrownConrady` camera calibration (`fx, fy, cx, cy, k1, k2, p1, p2, k3`).
///
/// Initializes intrinsics with [`calibrate_pinhole_zhang`], initializes per-view poses via
/// [`pnp_planar_homography`], and jointly refines all 9 intrinsic/distortion parameters and
/// per-view extrinsics with damped Levenberg–Marquardt (`cv2.calibrateCamera` equivalent).
/// Returns `(camera, per_view_poses, rms_px)`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn calibrate_camera_brown_conrady(
    views: &[PlanarView<'_>],
    max_iter: usize,
) -> Option<(BrownConrady<f64>, Vec<CameraPose>, f64)> {
    let init_pin = calibrate_pinhole_zhang(views)?;
    let mut cam = BrownConrady {
        fx: init_pin.fx,
        fy: init_pin.fy,
        cx: init_pin.cx,
        cy: init_pin.cy,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
        k3: 0.0,
    };
    let mut poses = Vec::with_capacity(views.len());
    for &(board, img) in views {
        let w3: Vec<Vector3<f64>> = board.iter().map(|b| Vector3::new(b.x, b.y, 0.0)).collect();
        let (p, _) = pnp_planar_homography(&init_pin, &w3, img)?;
        poses.push(p);
    }
    let total_obs: usize = views.iter().map(|(b, _)| b.len()).sum();
    if total_obs < 9 {
        return None;
    }
    let eval_cost = |c: &BrownConrady<f64>, ps: &[CameraPose]| -> Option<(f64, f64)> {
        let mut s = 0.0_f64;
        for ((board, img), pose) in views.iter().zip(ps.iter()) {
            for (&b, &uv) in board.iter().zip(img.iter()) {
                let q = pose.transform_point(Vector3::new(b.x, b.y, 0.0));
                let proj = c.project(q)?;
                s += (uv.x - proj.x).powi(2) + (uv.y - proj.y).powi(2);
            }
        }
        Some((s, (s / total_obs as f64).sqrt()))
    };
    let (mut cur_cost, mut cur_rms) = eval_cost(&cam, &poses)?;
    if !cur_cost.is_finite() || !cur_rms.is_finite() {
        return None;
    }
    let dim = 9 + views.len() * 6;
    let mut lambda = 1e-3_f64;
    for _ in 0..max_iter {
        let mut h = vec![0.0_f64; dim * dim];
        let mut g = vec![0.0_f64; dim];
        let mut ok = true;
        for (vi, ((board, img), pose)) in views.iter().zip(poses.iter()).enumerate() {
            let p_off = 9 + vi * 6;
            for (&b, &uv) in board.iter().zip(img.iter()) {
                let pw = Vector3::new(b.x, b.y, 0.0);
                let p_rot = pose.r * pw;
                let q = p_rot + pose.t;
                let (Some(proj), Some((jp, jk))) = (cam.project(q), cam.project_jacobian(q)) else {
                    ok = false;
                    break;
                };
                let rx = uv.x - proj.x;
                let ry = uv.y - proj.y;
                let neg_jp_px = -(jp * FixedMatrix::cross_matrix(p_rot));
                let mut jx = [0.0_f64; 15];
                let mut jy = [0.0_f64; 15];
                let mut idx = [0usize; 15];
                for k in 0..9 {
                    idx[k] = k;
                    jx[k] = jk[k];
                    jy[k] = jk[9 + k];
                }
                for c in 0..3 {
                    idx[9 + c] = p_off + c;
                    jx[9 + c] = neg_jp_px[(0, c)];
                    jy[9 + c] = neg_jp_px[(1, c)];
                    idx[12 + c] = p_off + 3 + c;
                    jx[12 + c] = jp[(0, c)];
                    jy[12 + c] = jp[(1, c)];
                }
                for a in 0..15 {
                    let ia = idx[a];
                    g[ia] += jx[a] * rx + jy[a] * ry;
                    for b_i in 0..15 {
                        let ib = idx[b_i];
                        h[ia * dim + ib] += jx[a] * jx[b_i] + jy[a] * jy[b_i];
                    }
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            break;
        }
        for i in 0..dim {
            h[i * dim + i] += lambda * (h[i * dim + i].abs() + 1.0);
        }
        let Some(dx) = solve_spd_dense(dim, &h, &g) else {
            lambda = (lambda * 10.0).min(1e9);
            continue;
        };
        if !dx.iter().all(|v| v.is_finite()) {
            lambda = (lambda * 10.0).min(1e9);
            continue;
        }
        let mut params = [0.0_f64; 9];
        cam.write_params(&mut params);
        for k in 0..9 {
            params[k] += dx[k];
        }
        let Ok(cand_cam) = cam.with_params(&params) else {
            lambda = (lambda * 10.0).min(1e9);
            continue;
        };
        let cand_poses: Vec<CameraPose> = poses
            .iter()
            .enumerate()
            .map(|(vi, p)| {
                let off = 9 + vi * 6;
                CameraPose::new(
                    so3_exp(Vector3::new(dx[off], dx[off + 1], dx[off + 2])) * p.r,
                    p.t + Vector3::new(dx[off + 3], dx[off + 4], dx[off + 5]),
                )
            })
            .collect();
        if let Some((new_cost, new_rms)) = eval_cost(&cand_cam, &cand_poses)
            && new_cost < cur_cost
        {
            cam = cand_cam;
            poses = cand_poses;
            cur_cost = new_cost;
            cur_rms = new_rms;
            lambda = (lambda * 0.3).max(1e-10);
            if dx.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-9 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e9);
        }
    }
    Some((cam, poses, cur_rms))
}

fn solve_spd_dense(dim: usize, mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let a = leto::Array2::from_shape_vec([dim, dim], mat.to_vec()).ok()?;
    let b = leto::Array1::from_vec(dim, rhs.to_vec()).ok()?;
    let x = leto_ops::cholesky_solve(&a.view(), &b.view()).ok()?;
    Some(x.iter().copied().collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn stereo_rectify_aligns_baseline_and_keeps_optical_axis_forward() {
        assert!(stereo_rectify_rotations(&CameraPose::identity()).is_none());
        let rel = CameraPose::new(
            so3_exp(Vector3::new(0.03, -0.08, 0.02)),
            Vector3::new(-0.12, 0.01, -0.02),
        );
        let (r1, r2) = stereo_rectify_rotations(&rel).unwrap();
        let t_rect = r2 * rel.t;
        assert!(
            t_rect.y.abs() < 1e-9 && t_rect.z.abs() < 1e-9,
            "t_rect={t_rect:?}"
        );
        let r_rel_rect = r2 * rel.r * r1.transpose();
        assert!(
            (r_rel_rect - FixedMatrix::identity())
                .iter()
                .all(|v| v.abs() < 1e-9)
        );
        let fwd = r1 * Vector3::new(0.0, 0.0, 1.0);
        assert!(fwd.z > 0.9, "optical axis rotated away: fwd={fwd:?}");
        // Standard left-to-right stereo pair (t.x < 0) must remain upright (not 180° rolled).
        assert!(r1[(1, 1)] > 0.5 && r2[(1, 1)] > 0.5, "flipped: r1={r1:?}");
        assert!(
            stereo_rectify_rotations(&CameraPose::new(
                FixedMatrix::identity(),
                Vector3::new(0.0, 0.0, 1.0)
            ))
            .is_none()
        );
    }

    #[test]
    fn brown_conrady_calibration_recovers_intrinsics_and_distortion() {
        let gt = BrownConrady {
            fx: 880.0,
            fy: 875.0,
            cx: 640.0,
            cy: 480.0,
            k1: -0.14,
            k2: 0.03,
            p1: 0.001,
            p2: -0.0008,
            k3: 0.0,
        };
        let mut board = Vec::new();
        for iy in 0..6 {
            for ix in 0..8 {
                board.push(Vector2::new(f64::from(ix) * 0.04, f64::from(iy) * 0.04));
            }
        }
        let extrinsics = [
            ([0.25, -0.2, 0.05], [-0.14, -0.1, 0.52]),
            ([-0.28, 0.22, -0.1], [-0.12, -0.11, 0.58]),
            ([0.14, 0.32, 0.16], [-0.13, -0.09, 0.50]),
            ([-0.18, -0.3, -0.08], [-0.15, -0.1, 0.55]),
            ([0.3, 0.1, -0.2], [-0.14, -0.08, 0.62]),
            ([-0.1, 0.26, 0.25], [-0.12, -0.12, 0.54]),
        ];
        let owned: Vec<Vec<Vector2<f64>>> = extrinsics
            .iter()
            .map(|&(rv, tv)| {
                let p = CameraPose::new(
                    so3_exp(Vector3::new(rv[0], rv[1], rv[2])),
                    Vector3::new(tv[0], tv[1], tv[2]),
                );
                board
                    .iter()
                    .map(|b| {
                        let uv = gt
                            .project(p.transform_point(Vector3::new(b.x, b.y, 0.0)))
                            .unwrap();
                        Vector2::new(uv.x, uv.y)
                    })
                    .collect()
            })
            .collect();
        let views: Vec<PlanarView<'_>> = owned
            .iter()
            .map(|im| (board.as_slice(), im.as_slice()))
            .collect();
        let (est, _poses, rms) = calibrate_camera_brown_conrady(&views, 40).unwrap();
        assert!(rms < 1e-4, "rms={rms}");
        assert!((est.fx - gt.fx).abs() < 0.5, "fx={}", est.fx);
        assert!((est.fy - gt.fy).abs() < 0.5, "fy={}", est.fy);
        assert!((est.k1 - gt.k1).abs() < 1e-3, "k1={}", est.k1);
    }
}
