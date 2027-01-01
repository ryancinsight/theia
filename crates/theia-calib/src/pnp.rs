//! Perspective-n-Point (`PnP`): Grunert P3P, `IPPE` dual-minimum planar `PnP` (Collins & Bartoli
//! 2014), `EPnP` (Lepetit et al. 2009), planar homography `PnP`, Huber-LM refinement, and
//! DLT-RANSAC resection.

use crate::epipolar::homography_dlt;
use crate::rigid::kabsch_rigid;
use leto::{Array2, FixedMatrix, FixedVector, Point2, Vector2, Vector3};
use leto_ops::{svd_decompose, symmetric_eigen_jacobi};
use theia_core::{
    CameraModel, CameraPose, HuberLoss, MinimalSolver, Msac, RansacConfig, RobustLoss, run_ransac,
    so3_exp,
};

/// Solve the minimal P3P problem (Grunert's quartic formulation) returning up to 4 candidate poses.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn p3p_grunert(world: [Vector3<f64>; 3], rays: [Vector3<f64>; 3]) -> Vec<CameraPose> {
    let u0 = rays[0].normalize();
    let u1 = rays[1].normalize();
    let u2 = rays[2].normalize();
    let ca = u1.dot(u2);
    let cb = u0.dot(u2);
    let cc = u0.dot(u1);
    let a2 = (world[1] - world[2]).norm_squared();
    let b2 = (world[0] - world[2]).norm_squared();
    let c2 = (world[0] - world[1]).norm_squared();
    if a2 < 1e-18 || b2 < 1e-18 || c2 < 1e-18 {
        return Vec::new();
    }
    if (world[1] - world[0]).cross(world[2] - world[0]).norm() < 1e-12 {
        return Vec::new();
    }
    // Parameterize s1 = u * s0, s2 = v * s0 and eliminate s0^2 via edge c:
    //   g1: v^2 - 2*ca*u*v + (1-p)*u^2 + 2*p*cc*u - p = 0
    //   g2: v^2 - 2*cb*v   - q*u^2     + 2*q*cc*u + (1-q) = 0
    // where p = a^2/c^2, q = b^2/c^2. Subtracting cancels v^2 -> v = N(u) / D(u).
    let p = a2 / c2;
    let q = b2 / c2;
    let d_poly = [2.0 * cb, -2.0 * ca];
    let n_poly = [1.0 + p - q, 2.0 * cc * (q - p), p - q - 1.0];
    let q_poly = [1.0 - q, 2.0 * q * cc, -q];
    let poly_mul_22 = |x: [f64; 2], y: [f64; 2]| -> [f64; 3] {
        [x[0] * y[0], x[0] * y[1] + x[1] * y[0], x[1] * y[1]]
    };
    let poly_mul_32 = |x: [f64; 3], y: [f64; 2]| -> [f64; 4] {
        [
            x[0] * y[0],
            x[0] * y[1] + x[1] * y[0],
            x[1] * y[1] + x[2] * y[0],
            x[2] * y[1],
        ]
    };
    let poly_mul_33 = |x: [f64; 3], y: [f64; 3]| -> [f64; 5] {
        [
            x[0] * y[0],
            x[0] * y[1] + x[1] * y[0],
            x[0] * y[2] + x[1] * y[1] + x[2] * y[0],
            x[1] * y[2] + x[2] * y[1],
            x[2] * y[2],
        ]
    };
    let n2 = poly_mul_33(n_poly, n_poly);
    let nd = poly_mul_32(n_poly, d_poly);
    let d2 = poly_mul_22(d_poly, d_poly);
    let qd2 = poly_mul_33(q_poly, d2);
    let mut raw = [0.0_f64; 5];
    for i in 0..5 {
        raw[i] = n2[i] + qd2[i];
    }
    for i in 0..4 {
        raw[i] -= 2.0 * cb * nd[i];
    }
    let (roots, n_roots) = if raw[4].abs() >= 1e-14 {
        solve_quartic_real(&[
            raw[0] / raw[4],
            raw[1] / raw[4],
            raw[2] / raw[4],
            raw[3] / raw[4],
        ])
    } else if raw[3].abs() >= 1e-14 {
        let mut out_r = [0.0_f64; 4];
        let (cr, n) = solve_cubic_real(raw[2] / raw[3], raw[1] / raw[3], raw[0] / raw[3]);
        out_r[..n].copy_from_slice(&cr[..n]);
        (out_r, n)
    } else if raw[2].abs() >= 1e-14 {
        let bq = raw[1] / raw[2];
        let cq = raw[0] / raw[2];
        let disc = bq * bq - 4.0 * cq;
        if disc >= 0.0 {
            let sd = disc.sqrt();
            ([0.5 * (-bq - sd), 0.5 * (-bq + sd), 0.0, 0.0], 2)
        } else {
            ([0.0; 4], 0)
        }
    } else if raw[1].abs() >= 1e-14 {
        ([-raw[0] / raw[1], 0.0, 0.0, 0.0], 1)
    } else {
        ([0.0; 4], 0)
    };
    let mut out = Vec::with_capacity(4);
    let mut push_uv = |u: f64, v: f64| {
        if u <= 0.0 || v <= 0.0 || !u.is_finite() || !v.is_finite() {
            return;
        }
        let denom = 1.0 + u * u - 2.0 * cc * u;
        if denom <= 1e-12 {
            return;
        }
        let s0 = (c2 / denom).sqrt();
        let s1 = u * s0;
        let s2 = v * s0;
        if s0 <= 0.0 || s1 <= 0.0 || s2 <= 0.0 {
            return;
        }
        let cam_pts = [u0 * s0, u1 * s1, u2 * s2];
        if let Some(pose) = align_three_points_exact(world, cam_pts) {
            out.push(pose);
        }
    };
    for &u in &roots[..n_roots] {
        if u <= 0.0 || !u.is_finite() {
            continue;
        }
        let d_val = d_poly[0] + d_poly[1] * u;
        if d_val.abs() > 1e-9 {
            let v = (n_poly[0] + n_poly[1] * u + n_poly[2] * u * u) / d_val;
            push_uv(u, v);
        } else {
            // Removable 0/0 singularity (e.g. symmetric isosceles view): solve g2(u, v) = 0 directly.
            let c_v = q_poly[0] + q_poly[1] * u + q_poly[2] * u * u;
            let disc = cb * cb - c_v;
            if disc >= -1e-12 {
                let sd = disc.max(0.0).sqrt();
                for v in [cb - sd, cb + sd] {
                    let g1 = v * v - 2.0 * ca * u * v + (1.0 - p) * u * u + 2.0 * p * cc * u - p;
                    if g1.abs() < 1e-5 {
                        push_uv(u, v);
                    }
                }
            }
        }
    }
    // Check the exact removable singularity u = cb / ca directly (avoids triple-root cbrt(eps) noise).
    if ca.abs() > 1e-12 {
        let u_sing = cb / ca;
        if u_sing > 0.0
            && (n_poly[0] + n_poly[1] * u_sing + n_poly[2] * u_sing * u_sing).abs() < 1e-8
        {
            let c_v = q_poly[0] + q_poly[1] * u_sing + q_poly[2] * u_sing * u_sing;
            let disc = cb * cb - c_v;
            if disc >= -1e-12 {
                let sd = disc.max(0.0).sqrt();
                for v in [cb - sd, cb + sd] {
                    let g1 = v * v - 2.0 * ca * u_sing * v
                        + (1.0 - p) * u_sing * u_sing
                        + 2.0 * p * cc * u_sing
                        - p;
                    if g1.abs() < 1e-8 {
                        push_uv(u_sing, v);
                    }
                }
            }
        }
    }
    out
}

/// Closed-form zero-alloc rigid alignment mapping 3 non-collinear world points to camera points.
#[inline]
fn align_three_points_exact(
    world: [Vector3<f64>; 3],
    cam: [Vector3<f64>; 3],
) -> Option<CameraPose> {
    let dw1 = world[1] - world[0];
    let n_w1 = dw1.norm();
    if n_w1 < 1e-12 || !n_w1.is_finite() {
        return None;
    }
    let ew1 = dw1 * (1.0 / n_w1);
    let dw2 = world[2] - world[0];
    let pw2 = dw2 - ew1 * dw2.dot(ew1);
    let n_w2 = pw2.norm();
    if n_w2 < 1e-12 || !n_w2.is_finite() {
        return None;
    }
    let ew2 = pw2 * (1.0 / n_w2);
    let ew3 = ew1.cross(ew2);

    let dc1 = cam[1] - cam[0];
    let n_c1 = dc1.norm();
    if n_c1 < 1e-12 || !n_c1.is_finite() {
        return None;
    }
    let ec1 = dc1 * (1.0 / n_c1);
    let dc2 = cam[2] - cam[0];
    let pc2 = dc2 - ec1 * dc2.dot(ec1);
    let n_c2 = pc2.norm();
    if n_c2 < 1e-12 || !n_c2.is_finite() {
        return None;
    }
    let ec2 = pc2 * (1.0 / n_c2);
    let ec3 = ec1.cross(ec2);

    let bw_t = FixedMatrix::from_rows([
        [ew1.x, ew1.y, ew1.z],
        [ew2.x, ew2.y, ew2.z],
        [ew3.x, ew3.y, ew3.z],
    ]);
    let bc = FixedMatrix::from_rows([
        [ec1.x, ec2.x, ec3.x],
        [ec1.y, ec2.y, ec3.y],
        [ec1.z, ec2.z, ec3.z],
    ]);
    let r = bc * bw_t;
    let cw = (world[0] + world[1] + world[2]) * (1.0 / 3.0);
    let cc = (cam[0] + cam[1] + cam[2]) * (1.0 / 3.0);
    let t = cc - r * cw;
    (t.x.is_finite() && t.y.is_finite() && t.z.is_finite()).then_some(CameraPose::new(r, t))
}

/// Real roots of monic cubic `x³ + a x² + b x + c = 0` via Cardano/trigonometric formula.
fn solve_cubic_real(a: f64, b: f64, c: f64) -> ([f64; 3], usize) {
    let p = b - a * a / 3.0;
    let q = (2.0 * a * a * a) / 27.0 - (a * b) / 3.0 + c;
    let disc = 0.25 * q * q + (p * p * p) / 27.0;
    let shift = -a / 3.0;
    let mut roots = [0.0_f64; 3];
    let disc_scale = (0.25 * q * q).max((p * p * p / 27.0).abs());
    let disc_tol = disc_scale * 1e-14;
    let n = if disc > disc_tol {
        let sd = disc.sqrt();
        let u = (-0.5 * q + sd).cbrt();
        let v = (-0.5 * q - sd).cbrt();
        roots[0] = u + v + shift;
        1
    } else if disc >= -disc_tol {
        let u = (-0.5 * q).cbrt();
        roots[0] = 2.0 * u + shift;
        roots[1] = -u + shift;
        2
    } else {
        let r = (-p / 3.0).max(0.0).sqrt();
        let cos_arg = (-0.5 * q / (r * r * r).max(1e-30)).clamp(-1.0, 1.0);
        let phi = cos_arg.acos() / 3.0;
        let tau = 2.0 * core::f64::consts::FRAC_PI_3;
        roots[0] = 2.0 * r * phi.cos() + shift;
        roots[1] = 2.0 * r * (phi - tau).cos() + shift;
        roots[2] = 2.0 * r * (phi - 2.0 * tau).cos() + shift;
        3
    };
    (roots, n)
}

#[inline]
fn polish_quartic_root(coeffs: &[f64; 4], mut x: f64) -> f64 {
    let [d, c, b, a] = *coeffs;
    for _ in 0..8 {
        let f = (((x + a) * x + b) * x + c) * x + d;
        let df = ((4.0 * x + 3.0 * a) * x + 2.0 * b) * x + c;
        let d2f = (12.0 * x + 6.0 * a) * x + 2.0 * b;
        // Halley step with Newton fallback.
        let denom = 2.0 * df * df - f * d2f;
        let step = if denom.abs() > 1e-24 {
            2.0 * f * df / denom
        } else if df.abs() > 1e-18 {
            f / df
        } else {
            break;
        };
        if !step.is_finite() {
            break;
        }
        let cand = x - step;
        let fc = (((cand + a) * cand + b) * cand + c) * cand + d;
        if fc.abs() <= f.abs() {
            x = cand;
            if step.abs() <= 1e-14 * x.abs().max(1.0) {
                break;
            }
        } else {
            break;
        }
    }
    x
}

fn solve_resolvent_root(p: f64, q: f64, r: f64) -> Option<f64> {
    // Resolvent cubic: m³ - 0.5 p m² - r m + (0.5 p r - 0.125 q²) = 0
    // Largest real root always guarantees 2m - p > 0.
    let rc2 = -0.5 * p;
    let rc1 = -r;
    let rc0 = 0.5 * p * r - 0.125 * q * q;
    let (m_roots, nm) = solve_cubic_real(rc2, rc1, rc0);
    if nm == 0 {
        return None;
    }
    let mut m = m_roots[..nm]
        .iter()
        .copied()
        .filter(|&cand| 2.0 * cand - p >= -1e-12)
        .fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        m = m_roots[..nm]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
    }
    let m_init = m;
    for _ in 0..6 {
        let fm = ((m + rc2) * m + rc1) * m + rc0;
        let dfm = (3.0 * m + 2.0 * rc2) * m + rc1;
        if dfm.abs() <= 1e-18 {
            break;
        }
        let step = fm / dfm;
        if !step.is_finite() {
            break;
        }
        m -= step;
        if step.abs() <= 1e-15 * m.abs().max(1.0) {
            break;
        }
    }
    if 2.0 * m - p < -1e-12 && 2.0 * m_init - p >= -1e-12 {
        m = m_init;
    }
    Some(m)
}

/// Zero-alloc Ferrari depressed-quartic solver for monic `x⁴ + c[3] x³ + c[2] x² + c[1] x + c[0] = 0`
/// with coefficient scale balancing, resolvent Newton polishing, and Halley/Newton root polishing.
fn solve_quartic_real(coeffs: &[f64; 4]) -> ([f64; 4], usize) {
    let [d0, c0, b0, a0] = *coeffs;
    if !a0.is_finite() || !b0.is_finite() || !c0.is_finite() || !d0.is_finite() {
        return ([0.0; 4], 0);
    }
    let scale = a0
        .abs()
        .max(b0.abs().sqrt())
        .max(c0.abs().cbrt())
        .max(d0.abs().powf(0.25))
        .clamp(1e-6, 1e6);
    let inv_s = 1.0 / scale;
    let a = a0 * inv_s;
    let b = b0 * inv_s * inv_s;
    let c = c0 * inv_s * inv_s * inv_s;
    let d = d0 * inv_s * inv_s * inv_s * inv_s;

    let a2 = a * a;
    let p = b - 0.375 * a2;
    let q = c - 0.5 * a * b + 0.125 * a2 * a;
    let r = d - 0.25 * a * c + 0.0625 * a2 * b - (3.0 / 256.0) * a2 * a2;
    let shift = -0.25 * a;

    let scaled_coeffs = [d, c, b, a];
    let mut out = [0.0_f64; 4];
    let mut count = 0usize;
    let mut push = |raw_y: f64| {
        if !raw_y.is_finite() {
            return;
        }
        let y = polish_quartic_root(&scaled_coeffs, raw_y);
        let raw_x = y * scale;
        if !raw_x.is_finite() {
            return;
        }
        let x = polish_quartic_root(coeffs, raw_x);
        if x.is_finite()
            && !out[..count]
                .iter()
                .any(|&prev| (prev - x).abs() < 1e-9 * x.abs().max(1.0))
        {
            let f = (((x + a0) * x + b0) * x + c0) * x + d0;
            let f_scale = 1.0 + a0.abs() + b0.abs() + c0.abs() + d0.abs();
            if f.abs() <= 1e-6 * f_scale * x.abs().max(1.0).powi(4) && count < 4 {
                out[count] = x;
                count += 1;
            }
        }
    };

    let solve_biquad = |out_push: &mut dyn FnMut(f64)| {
        let disc = p * p - 4.0 * r;
        if disc >= -1e-13 {
            let sd = disc.max(0.0).sqrt();
            for u in [0.5 * (-p - sd), 0.5 * (-p + sd)] {
                if u >= -1e-13 {
                    let su = u.max(0.0).sqrt();
                    out_push(su + shift);
                    out_push(-su + shift);
                }
            }
        }
    };

    if q.abs() <= 1e-13 * (1.0 + p.abs() + r.abs()) {
        solve_biquad(&mut push);
        return (out, count);
    }

    let Some(m) = solve_resolvent_root(p, q, r) else {
        solve_biquad(&mut push);
        return (out, count);
    };
    let alpha_sq = 2.0 * m - p;
    if !alpha_sq.is_finite() || alpha_sq < -1e-12 {
        solve_biquad(&mut push);
        return (out, count);
    }
    let alpha = alpha_sq.max(0.0).sqrt();
    if alpha <= 1e-10 {
        solve_biquad(&mut push);
        return (out, count);
    }
    let beta = q / (2.0 * alpha);
    let quad_disc_tol = -1e-5 * (alpha * alpha + 1.0);
    // (t² + α t + (m - β)) (t² - α t + (m + β)) = 0
    let d1 = alpha * alpha - 4.0 * (m - beta);
    if d1 >= quad_disc_tol {
        let s1 = d1.max(0.0).sqrt();
        push(0.5 * (-alpha - s1) + shift);
        push(0.5 * (-alpha + s1) + shift);
    }
    let d2 = alpha * alpha - 4.0 * (m + beta);
    if d2 >= quad_disc_tol {
        let s2 = d2.max(0.0).sqrt();
        push(0.5 * (alpha - s2) + shift);
        push(0.5 * (alpha + s2) + shift);
    }
    (out, count)
}

/// Refine a camera pose against `>= 4` 3D–2D correspondences with Huber-weighted Levenberg–Marquardt.
///
/// Works for any monomorphized [`CameraModel`]. Returns `(refined_pose, rms_px)`.
#[must_use]
pub fn refine_pnp_lm<C: CameraModel<f64>>(
    cam: &C,
    world: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
    init: CameraPose,
    huber_delta: f64,
    max_iter: usize,
) -> Option<(CameraPose, f64)> {
    if world.len() < 4
        || world.len() != pixels.len()
        || !huber_delta.is_finite()
        || huber_delta <= 0.0
    {
        return None;
    }
    let loss = HuberLoss { delta: huber_delta };
    let mut pose = init;
    let mut lambda = 1e-3_f64;
    let mut nu = 2.0_f64;
    let eval_cost = |p: &CameraPose| -> Option<(f64, f64)> {
        let mut robust = 0.0_f64;
        let mut sq = 0.0_f64;
        for (&w, &uv) in world.iter().zip(pixels.iter()) {
            let q = p.transform_point(w);
            let proj = cam.project(q)?;
            let r2 = (proj.x - uv.x).powi(2) + (proj.y - uv.y).powi(2);
            robust += loss.cost(r2);
            sq += r2;
        }
        Some((robust, (sq / world.len() as f64).sqrt()))
    };
    let (mut cur_cost, mut cur_rms) = eval_cost(&pose)?;
    if !cur_cost.is_finite() || !cur_rms.is_finite() {
        return None;
    }
    for _ in 0..max_iter {
        let mut h = FixedMatrix::<f64, 6, 6>::zeros();
        let mut g = FixedVector::<f64, 6>::zeros();
        for (&w, &uv) in world.iter().zip(pixels.iter()) {
            let p_rot = pose.r * w;
            let q = p_rot + pose.t;
            let proj = cam.project(q)?;
            let (jp, _) = cam.project_jacobian(q)?;
            let neg_jp_px = -(jp * FixedMatrix::cross_matrix(p_rot));
            let mut j = FixedMatrix::<f64, 2, 6>::zeros();
            for row in 0..2 {
                for col in 0..3 {
                    j[(row, col)] = neg_jp_px[(row, col)];
                    j[(row, col + 3)] = jp[(row, col)];
                }
            }
            let r0 = uv.x - proj.x;
            let r1 = uv.y - proj.y;
            let (wt, [w00, w01, w11]) = loss.triggs_weight_2x2(r0, r1);
            let w_mat = FixedMatrix::from_rows([[w00, w01], [w01, w11]]);
            let jt = j.transpose();
            h += jt * (w_mat * j);
            g += jt * FixedVector::new([r0 * wt, r1 * wt]);
        }
        let mut diag_scale = [0.0_f64; 6];
        for (i, d) in diag_scale.iter_mut().enumerate() {
            *d = h[(i, i)].abs() + 1.0;
            h[(i, i)] += lambda * *d;
        }
        let Some(dx) = h.solve_cholesky(&g) else {
            lambda = (lambda * nu).min(1e8);
            nu = (nu * 2.0).min(1e6);
            continue;
        };
        if dx.norm() > 1e3 || !dx.norm().is_finite() {
            lambda = (lambda * nu).min(1e8);
            nu = (nu * 2.0).min(1e6);
            continue;
        }
        let pred_red: f64 = (0..6)
            .map(|i| dx[i] * (g[i] + lambda * diag_scale[i] * dx[i]))
            .sum();
        let cand = CameraPose::new(
            so3_exp(Vector3::new(dx[0], dx[1], dx[2])) * pose.r,
            pose.t + Vector3::new(dx[3], dx[4], dx[5]),
        );
        if let Some((new_cost, new_rms)) = eval_cost(&cand)
            && new_cost < cur_cost
        {
            let rho = if pred_red > 1e-18 {
                (cur_cost - new_cost) / pred_red
            } else {
                1.0
            };
            pose = cand;
            cur_cost = new_cost;
            cur_rms = new_rms;
            let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
            lambda = (lambda * factor).max(1e-10);
            nu = 2.0;
            if dx.norm() < 1e-8 {
                break;
            }
        } else {
            lambda = (lambda * nu).min(1e8);
            nu = (nu * 2.0).min(1e6);
        }
    }
    Some((pose, cur_rms))
}

/// DLT-based `PnP` initializer for `>= 6` correspondences (works robustly across general depths).
#[must_use]
pub fn pnp_dlt<C: CameraModel<f64>>(
    cam: &C,
    world: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
) -> Option<CameraPose> {
    if world.len() < 6 || world.len() != pixels.len() {
        return None;
    }
    // Center world points for numerical stability.
    let inv_n = 1.0 / world.len() as f64;
    let center = world.iter().copied().sum::<Vector3<f64>>() * inv_n;
    let scale = world.iter().map(|&p| (p - center).norm()).sum::<f64>() * inv_n;
    if !scale.is_finite() || scale < 1e-9 {
        return None;
    }
    let mut a = Vec::with_capacity(world.len() * 24);
    for (&w, &uv) in world.iter().zip(pixels.iter()) {
        let ray = cam.unproject(Point2::new(uv.x, uv.y))?;
        if !ray.z.is_finite() || ray.z.abs() < 1e-9 {
            return None;
        }
        let xn = ray.x / ray.z;
        let yn = ray.y / ray.z;
        let p = (w - center) * (1.0 / scale);
        a.extend_from_slice(&[
            p.x,
            p.y,
            p.z,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -xn * p.x,
            -xn * p.y,
            -xn * p.z,
            -xn,
        ]);
        a.extend_from_slice(&[
            0.0,
            0.0,
            0.0,
            0.0,
            p.x,
            p.y,
            p.z,
            1.0,
            -yn * p.x,
            -yn * p.y,
            -yn * p.z,
            -yn,
        ]);
    }
    let mat = leto::Array2::from_shape_vec([world.len() * 2, 12], a).ok()?;
    let svd = leto_ops::svd_decompose(&mat.view()).ok()?;
    let v = &svd.right_singular_vectors;
    let mut p_mat = FixedMatrix::<f64, 3, 4>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| v[[r * 4 + c, 11]])
    }));
    // Fix sign so mean point is in front of camera.
    let mut r_raw = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| p_mat[(r, c)])
    }));
    let mut t_raw = Vector3::new(p_mat[(0, 3)], p_mat[(1, 3)], p_mat[(2, 3)]);
    if t_raw.z < 0.0 {
        r_raw = -r_raw;
        t_raw = -t_raw;
        p_mat = -p_mat;
    }
    let _ = p_mat;
    // Project r_raw onto SO(3).
    let r_arr = leto::Array2::from_shape_vec([3, 3], r_raw.iter().copied().collect()).ok()?;
    let r_svd = leto_ops::svd_decompose(&r_arr.view()).ok()?;
    let u = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| r_svd.left_singular_vectors[[r, c]])
    }));
    let vr = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| r_svd.right_singular_vectors[[r, c]])
    }));
    let vt = vr.transpose();
    let mut r = u * vt;
    if r.determinant() < 0.0 {
        let mut fix = FixedMatrix::<f64, 3, 3>::identity();
        fix[(2, 2)] = -1.0;
        r = u * fix * vt;
    }
    let r_scale =
        (r_svd.singular_values[0] + r_svd.singular_values[1] + r_svd.singular_values[2]) / 3.0;
    if !r_scale.is_finite() || r_scale < 1e-12 {
        return None;
    }
    let t_norm = t_raw * (scale / r_scale);
    let t = t_norm - r * center;
    (t.x.is_finite() && t.y.is_finite() && t.z.is_finite()).then_some(CameraPose::new(r, t))
}

struct P3pRansacSolver<'a, C: CameraModel<f64>> {
    cam: &'a C,
    world: &'a [Vector3<f64>],
    pixels: &'a [Vector2<f64>],
    rays: &'a [Option<Vector3<f64>>],
}

impl<C: CameraModel<f64>> MinimalSolver for P3pRansacSolver<'_, C> {
    type Model = CameraPose;
    const MIN_SAMPLES: usize = 3;

    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model> {
        let (Some(r0), Some(r1), Some(r2)) = (
            self.rays[sample[0]],
            self.rays[sample[1]],
            self.rays[sample[2]],
        ) else {
            return Vec::new();
        };
        p3p_grunert(
            [
                self.world[sample[0]],
                self.world[sample[1]],
                self.world[sample[2]],
            ],
            [r0, r1, r2],
        )
    }

    fn error(&self, model: &Self::Model, idx: usize) -> f64 {
        let q = model.transform_point(self.world[idx]);
        self.cam.project(q).map_or(f64::INFINITY, |proj| {
            (proj.x - self.pixels[idx].x).hypot(proj.y - self.pixels[idx].y)
        })
    }

    fn len(&self) -> usize {
        self.world.len().min(self.pixels.len())
    }
}

struct PnpRansacSolver<'a, C: CameraModel<f64>> {
    cam: &'a C,
    world: &'a [Vector3<f64>],
    pixels: &'a [Vector2<f64>],
}

impl<C: CameraModel<f64>> MinimalSolver for PnpRansacSolver<'_, C> {
    type Model = CameraPose;
    const MIN_SAMPLES: usize = 6;

    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model> {
        let w: Vec<_> = sample.iter().map(|&i| self.world[i]).collect();
        let p: Vec<_> = sample.iter().map(|&i| self.pixels[i]).collect();
        pnp_dlt(self.cam, &w, &p).into_iter().collect()
    }

    fn error(&self, model: &Self::Model, idx: usize) -> f64 {
        let q = model.transform_point(self.world[idx]);
        self.cam.project(q).map_or(f64::INFINITY, |proj| {
            (proj.x - self.pixels[idx].x).hypot(proj.y - self.pixels[idx].y)
        })
    }

    fn len(&self) -> usize {
        self.world.len().min(self.pixels.len())
    }
}

/// Robust camera resection (`>= 4` correspondences via Grunert P3P MSAC + Huber-LM, with DLT fallback).
///
/// Uses minimal 3-point P3P sampling inside MSAC (immune to coplanar facade degeneracies and
/// requiring far fewer trials at low inlier ratios than 6-point DLT), then refines on all
/// inliers via Huber-LM and re-evaluates the final inlier set.
#[must_use]
pub fn resect<C: CameraModel<f64>>(
    cam: &C,
    world: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
    threshold_px: f64,
    seed: u64,
) -> Option<(CameraPose, Vec<usize>, f64)> {
    if world.len() < 4 || world.len() != pixels.len() {
        return None;
    }
    let rays: Vec<Option<Vector3<f64>>> = pixels
        .iter()
        .map(|p| cam.unproject(Point2::new(p.x, p.y)))
        .collect();
    let p3p_solver = P3pRansacSolver {
        cam,
        world,
        pixels,
        rays: &rays,
    };
    let mut best = run_ransac::<_, Msac>(
        &p3p_solver,
        RansacConfig {
            threshold: threshold_px,
            min_iterations: 48,
            max_iterations: 512,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok();
    if best.as_ref().is_none_or(|r| r.inliers.len() < 4) && world.len() >= 6 {
        let dlt_solver = PnpRansacSolver { cam, world, pixels };
        best = run_ransac::<_, Msac>(
            &dlt_solver,
            RansacConfig {
                threshold: threshold_px,
                min_iterations: 32,
                max_iterations: 512,
                seed: seed ^ 0xD17_501E,
                ..RansacConfig::default()
            },
        )
        .ok();
    }
    let res = best?;
    if res.inliers.len() < 4 {
        return None;
    }
    let iw: Vec<_> = res.inliers.iter().map(|&i| world[i]).collect();
    let ip: Vec<_> = res.inliers.iter().map(|&i| pixels[i]).collect();
    let (pose, rms) = refine_pnp_lm(cam, &iw, &ip, res.model, threshold_px.max(1.0), 25)?;
    let refined_inliers: Vec<usize> = (0..world.len())
        .filter(|&i| {
            let q = pose.transform_point(world[i]);
            cam.project(q).is_some_and(|proj| {
                (proj.x - pixels[i].x).hypot(proj.y - pixels[i].y) <= threshold_px
            })
        })
        .collect();
    if refined_inliers.len() > res.inliers.len() {
        let riw: Vec<_> = refined_inliers.iter().map(|&i| world[i]).collect();
        let rip: Vec<_> = refined_inliers.iter().map(|&i| pixels[i]).collect();
        if let Some((pose2, rms2)) = refine_pnp_lm(cam, &riw, &rip, pose, threshold_px.max(1.0), 15)
        {
            return Some((pose2, refined_inliers, rms2));
        }
    }
    let final_inliers = if refined_inliers.len() >= res.inliers.len() {
        refined_inliers
    } else {
        res.inliers
    };
    Some((pose, final_inliers, rms))
}

/// Infinitesimal Plane-Based Pose Estimation (`IPPE`, Collins & Bartoli, IJCV 2014).
///
/// Analytically recovers both local-minimum pose hypotheses (`R+`, `R-`) from the infinitesimal
/// homography Jacobian at the plane centroid, computes optimal linear translations, and polishes
/// both branches independently via L2 Levenberg–Marquardt to eliminate planar Necker-cube flip ambiguity.
///
/// Works for `>= 4` coplanar or near-coplanar correspondences on any arbitrary tilted 3-D plane
/// and any monomorphized [`CameraModel`]. Returns `1` or `2` `(pose, rms_px)` solutions sorted by
/// ascending pixel reprojection RMS error (`cv2.solvePnPGeneric(..., SOLVEPNP_IPPE)` equivalent).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn pnp_ippe<C: CameraModel<f64>>(
    cam: &C,
    world: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
) -> Vec<(CameraPose, f64)> {
    let n = world.len();
    if n < 4 || n != pixels.len() {
        return Vec::new();
    }
    let Some(rays) = pixels
        .iter()
        .map(|p| {
            let r = cam.unproject(Point2::new(p.x, p.y))?;
            (r.x.is_finite() && r.y.is_finite() && r.z.is_finite() && r.z > 1e-6)
                .then_some(Vector2::new(r.x / r.z, r.y / r.z))
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Vec::new();
    };

    // Build centered canonical 2-D plane frame via PCA (supports arbitrary tilted 3-D planes).
    let inv_n = 1.0 / n as f64;
    let c0 = world.iter().copied().sum::<Vector3<f64>>() * inv_n;
    if !c0.x.is_finite() || !c0.y.is_finite() || !c0.z.is_finite() {
        return Vec::new();
    }
    let mut cov = [0.0_f64; 9];
    for &p in world {
        let d = p - c0;
        let arr = [d.x, d.y, d.z];
        for r in 0..3 {
            for c in 0..3 {
                cov[r * 3 + c] += arr[r] * arr[c] * inv_n;
            }
        }
    }
    let Ok(cov_mat) = Array2::from_shape_vec([3, 3], cov.to_vec()) else {
        return Vec::new();
    };
    let Ok(pca) = symmetric_eigen_jacobi(&cov_mat.view()) else {
        return Vec::new();
    };
    let mut ord = [0usize, 1, 2];
    ord.sort_by(|&a, &b| pca.eigenvalues[b].total_cmp(&pca.eigenvalues[a]));
    let s0 = pca.eigenvalues[ord[0]].max(0.0).sqrt();
    let s1 = pca.eigenvalues[ord[1]].max(0.0).sqrt();
    if !s0.is_finite() || s0 < 1e-9 || s1 < 1e-9 * s0 {
        return Vec::new();
    }
    let e0 = Vector3::new(
        pca.eigenvectors[[0, ord[0]]],
        pca.eigenvectors[[1, ord[0]]],
        pca.eigenvectors[[2, ord[0]]],
    )
    .normalize();
    let e1 = Vector3::new(
        pca.eigenvectors[[0, ord[1]]],
        pca.eigenvectors[[1, ord[1]]],
        pca.eigenvectors[[2, ord[1]]],
    )
    .normalize();
    let e2 = e0.cross(e1).normalize();
    let r_pca =
        FixedMatrix::from_rows([[e0.x, e1.x, e2.x], [e0.y, e1.y, e2.y], [e0.z, e1.z, e2.z]]);
    let r_pca_t = r_pca.transpose();

    let board: Vec<Vector2<f64>> = world
        .iter()
        .map(|&w| {
            let d = r_pca_t * (w - c0);
            Vector2::new(d.x, d.y)
        })
        .collect();

    let Some(mut h) = homography_dlt(&board, &rays) else {
        return Vec::new();
    };
    if !h[(2, 2)].is_finite() || h[(2, 2)].abs() < 1e-12 {
        return Vec::new();
    }
    h *= 1.0 / h[(2, 2)];

    // Infinitesimal Jacobian J of projective warp at centered plane origin (0, 0).
    let vx = h[(0, 2)];
    let vy = h[(1, 2)];
    let j00 = h[(0, 0)] - h[(2, 0)] * vx;
    let j01 = h[(0, 1)] - h[(2, 1)] * vx;
    let j10 = h[(1, 0)] - h[(2, 0)] * vy;
    let j11 = h[(1, 1)] - h[(2, 1)] * vy;

    // Minimal Rodrigues rotation R_v aligning ray [vx, vy, 1]/d onto [0, 0, 1].
    let d = (1.0 + vx * vx + vy * vy).sqrt();
    let inv_dd1 = 1.0 / (d * (d + 1.0));
    let rv00 = 1.0 - vx * vx * inv_dd1;
    let rv01 = -vx * vy * inv_dd1;
    let rv11 = 1.0 - vy * vy * inv_dd1;
    let r_v = FixedMatrix::from_rows([
        [rv00, rv01, -vx / d],
        [rv01, rv11, -vy / d],
        [vx / d, vy / d, 1.0 / d],
    ]);
    // Top-left 2x2 of R_v equals B^{-1}, yielding J_tilde = B^{-1} J = (1 / t_z) [r~1, r~2]_{1:2}.
    let jt00 = rv00 * j00 + rv01 * j10;
    let jt01 = rv00 * j01 + rv01 * j11;
    let jt10 = rv01 * j00 + rv11 * j10;
    let jt11 = rv01 * j01 + rv11 * j11;

    let Ok(jt_arr) = Array2::from_shape_vec([2, 2], vec![jt00, jt01, jt10, jt11]) else {
        return Vec::new();
    };
    let Ok(svd) = svd_decompose(&jt_arr.view()) else {
        return Vec::new();
    };
    let sig1 = svd.singular_values[0];
    let sig2 = svd.singular_values[1];
    if !sig1.is_finite() || sig1 < 1e-12 || !sig2.is_finite() {
        return Vec::new();
    }

    let u00 = svd.left_singular_vectors[[0, 0]];
    let mut u01 = svd.left_singular_vectors[[0, 1]];
    let u10 = svd.left_singular_vectors[[1, 0]];
    let mut u11 = svd.left_singular_vectors[[1, 1]];
    let v00 = svd.right_singular_vectors[[0, 0]];
    let mut v01 = svd.right_singular_vectors[[0, 1]];
    let v10 = svd.right_singular_vectors[[1, 0]];
    let mut v11 = svd.right_singular_vectors[[1, 1]];

    let mut alpha = (sig2 / sig1).clamp(0.0, 1.0);
    let det_u = u00 * u11 - u01 * u10;
    let det_v = v00 * v11 - v01 * v10;
    if det_u < 0.0 {
        u01 = -u01;
        u11 = -u11;
        alpha = -alpha;
    }
    if det_v < 0.0 {
        v01 = -v01;
        v11 = -v11;
        alpha = -alpha;
    }
    let b_tilt = (1.0 - alpha * alpha).max(0.0).sqrt();

    let u3 = FixedMatrix::from_rows([[u00, u01, 0.0], [u10, u11, 0.0], [0.0, 0.0, 1.0]]);
    let v3t = FixedMatrix::from_rows([[v00, v10, 0.0], [v01, v11, 0.0], [0.0, 0.0, 1.0]]);
    let r_v_t = r_v.transpose();
    let t_fallback = Vector3::new(vx / sig1, vy / sig1, 1.0 / sig1);

    let solve_linear_t = |r_local: &FixedMatrix<f64, 3, 3>| -> Vector3<f64> {
        let mut ata = FixedMatrix::<f64, 3, 3>::zeros();
        let mut atb = FixedVector::<f64, 3>::zeros();
        for (&p2, &q) in board.iter().zip(rays.iter()) {
            let rp = *r_local * Vector3::new(p2.x, p2.y, 0.0);
            let a0 = FixedVector::new([1.0, 0.0, -q.x]);
            let b0 = q.x * rp.z - rp.x;
            let a1 = FixedVector::new([0.0, 1.0, -q.y]);
            let b1 = q.y * rp.z - rp.y;
            ata += FixedMatrix::outer(a0, a0) + FixedMatrix::outer(a1, a1);
            atb += a0 * b0 + a1 * b1;
        }
        ata.solve_cholesky(&atb).map_or(t_fallback, |sol| {
            let t = Vector3::new(sol[0], sol[1], sol[2]);
            if t.x.is_finite() && t.y.is_finite() && t.z.is_finite() && t.z > 1e-6 {
                t
            } else {
                t_fallback
            }
        })
    };

    let mut out: Vec<(CameraPose, f64)> = Vec::with_capacity(2);
    for sign in [1.0_f64, -1.0_f64] {
        let sb = sign * b_tilt;
        let mid = FixedMatrix::from_rows([[1.0, 0.0, 0.0], [0.0, alpha, -sb], [0.0, sb, alpha]]);
        let r_tilde = u3 * mid * v3t;
        let r_local = r_v_t * r_tilde;
        let t_local = solve_linear_t(&r_local);
        let r_world = r_local * r_pca_t;
        let t_world = t_local - r_world * c0;
        let init = CameraPose::new(r_world, t_world);

        let raw =
            reproj_error_sq(cam, world, pixels, &init).map(|e2| (init, (e2 / n as f64).sqrt()));
        // Polish with pure L2 LM (delta = 1e6 px) so secondary Necker-cube branches with > 4 px
        // residuals converge to the exact L2 local minimum (matching Collins & Bartoli / OpenCV IPPE).
        let refined = refine_pnp_lm(cam, world, pixels, init, 1e6, 30);
        let cand = match (raw, refined) {
            (Some(a), Some(b)) => {
                if b.1 <= a.1 {
                    Some(b)
                } else {
                    Some(a)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some((pose, rms)) = cand
            && rms.is_finite()
        {
            let is_dup = out.iter().any(|(prev, _)| {
                prev.rotation_angle_rad(&pose) < 1e-6
                    && (prev.t - pose.t).norm() < 1e-6 * prev.t.norm().max(1.0)
            });
            if !is_dup {
                out.push((pose, rms));
            }
        }
    }
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out
}

/// Estimate pose of `>= 4` coplanar (`z = 0` or tilted) 3-D model points via `IPPE` + Huber-LM.
///
/// Essential for 4-corner square fiducials (`ArUco`/`AprilTag`) and planar calibration boards
/// where general 3-D DLT is rank-deficient and single-branch homography can suffer Necker-cube flips.
#[must_use]
pub fn pnp_planar_homography<C: CameraModel<f64>>(
    cam: &C,
    world: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
) -> Option<(CameraPose, f64)> {
    if world.len() < 4 || world.len() != pixels.len() {
        return None;
    }
    if let Some(&best) = pnp_ippe(cam, world, pixels).first() {
        return Some(best);
    }
    let board: Vec<Vector2<f64>> = world.iter().map(|w| Vector2::new(w.x, w.y)).collect();
    let rays: Vec<Vector2<f64>> = pixels
        .iter()
        .map(|p| {
            let r = cam.unproject(Point2::new(p.x, p.y))?;
            (r.z > 1e-6).then_some(Vector2::new(r.x / r.z, r.y / r.z))
        })
        .collect::<Option<Vec<_>>>()?;
    let h = homography_dlt(&board, &rays)?;
    let c0 = Vector3::new(h[(0, 0)], h[(1, 0)], h[(2, 0)]);
    let c1 = Vector3::new(h[(0, 1)], h[(1, 1)], h[(2, 1)]);
    let c2 = Vector3::new(h[(0, 2)], h[(1, 2)], h[(2, 2)]);
    let scale = 0.5 * (c0.norm() + c1.norm());
    if scale < 1e-12 || !scale.is_finite() {
        return None;
    }
    let mut r1 = c0 * (1.0 / scale);
    let mut r2 = c1 * (1.0 / scale);
    let mut t = c2 * (1.0 / scale);
    // Check board-centroid cheirality rather than world origin (0,0,0), which may sit behind camera.
    let inv_n = 1.0 / board.len() as f64;
    let mean_x: f64 = board.iter().map(|b| b.x).sum::<f64>() * inv_n;
    let mean_y: f64 = board.iter().map(|b| b.y).sum::<f64>() * inv_n;
    if (r1 * mean_x + r2 * mean_y + t).z < 0.0 {
        r1 = -r1;
        r2 = -r2;
        t = -t;
    }
    let r3 = r1.cross(r2);
    let m = Array2::from_shape_vec(
        [3, 3],
        vec![r1.x, r2.x, r3.x, r1.y, r2.y, r3.y, r1.z, r2.z, r3.z],
    )
    .ok()?;
    let svd = svd_decompose(&m.view()).ok()?;
    let u = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| svd.left_singular_vectors[[r, c]])
    }));
    let v = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| svd.right_singular_vectors[[r, c]])
    }));
    let mut r_mat = u * v.transpose();
    if r_mat.determinant() < 0.0 {
        let mut u_fix = u;
        for row in 0..3 {
            u_fix[(row, 2)] = -u_fix[(row, 2)];
        }
        r_mat = u_fix * v.transpose();
    }
    // Account for constant non-zero plane elevation z = z0 (t_homog = t + z0 * r3).
    let mean_z: f64 = world.iter().map(|w| w.z).sum::<f64>() * inv_n;
    let r3_orth = Vector3::new(r_mat[(0, 2)], r_mat[(1, 2)], r_mat[(2, 2)]);
    let init = CameraPose::new(r_mat, t - r3_orth * mean_z);
    if let Some(res) = refine_pnp_lm(cam, world, pixels, init, 2.0, 30) {
        return Some(res);
    }
    // Noisy near-collinear homography init can place a corner at z <= 0; fall back to Grunert P3P + LM.
    let pose = p3p_best_pose(cam, world, pixels, &rays)?;
    refine_pnp_lm(cam, world, pixels, pose, 2.0, 30)
}

/// Sum of squared pixel reprojection errors if all points project in front of `cam`.
fn reproj_error_sq<C: CameraModel<f64>>(
    cam: &C,
    world: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
    pose: &CameraPose,
) -> Option<f64> {
    let mut err_sq = 0.0_f64;
    for (&w, &uv) in world.iter().zip(pixels.iter()) {
        let proj = cam.project(pose.transform_point(w))?;
        err_sq += (proj.x - uv.x).powi(2) + (proj.y - uv.y).powi(2);
    }
    err_sq.is_finite().then_some(err_sq)
}

/// Solve minimal P3P across up to 4 well-spaced triples, disambiguate on all points, and LM-polish.
fn p3p_best_pose<C: CameraModel<f64>>(
    cam: &C,
    world: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
    rays: &[Vector2<f64>],
) -> Option<CameraPose> {
    let n = world.len();
    if n < 4 || n != pixels.len() || n != rays.len() {
        return None;
    }
    let triples: [(usize, usize, usize); 4] = if n == 4 {
        [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    } else {
        let mid = n / 2;
        [(0, 1, 2), (0, 1, n - 1), (0, mid, n - 1), (1, mid, n - 1)]
    };
    let mut best: Option<(CameraPose, f64)> = None;
    for (i, j, k) in triples {
        let w3 = [world[i], world[j], world[k]];
        let r3 = [
            Vector3::new(rays[i].x, rays[i].y, 1.0).normalize(),
            Vector3::new(rays[j].x, rays[j].y, 1.0).normalize(),
            Vector3::new(rays[k].x, rays[k].y, 1.0).normalize(),
        ];
        for pose in p3p_grunert(w3, r3) {
            if let Some(err_sq) = reproj_error_sq(cam, world, pixels, &pose)
                && best.is_none_or(|(_, b)| err_sq < b)
            {
                best = Some((pose, err_sq));
            }
        }
        if best.is_some_and(|(_, e)| e < 1e-12) {
            break;
        }
    }
    let (pose, err_sq) = best?;
    if err_sq > 1e-12
        && let Some((refined, _)) = refine_pnp_lm(cam, world, pixels, pose, 4.0, 15)
        && let Some(ref_err) = reproj_error_sq(cam, world, pixels, &refined)
        && ref_err < err_sq
    {
        return Some(refined);
    }
    Some(pose)
}

/// Solve a small dense linear system `A x = b` (`rows >= cols`) via thin SVD pseudoinverse.
fn solve_ls_svd(a: &[f64], rows: usize, cols: usize, b: &[f64]) -> Option<Vec<f64>> {
    let mat = Array2::from_shape_vec([rows, cols], a.to_vec()).ok()?;
    let svd = svd_decompose(&mat.view()).ok()?;
    let k = rows.min(cols);
    let s_max = svd.singular_values[0];
    if !s_max.is_finite() || s_max < 1e-14 {
        return None;
    }
    let tol = s_max * 1e-10;
    let mut x = vec![0.0_f64; cols];
    for j in 0..k {
        let s = svd.singular_values[j];
        if s <= tol {
            continue;
        }
        let mut ut_b = 0.0_f64;
        for (r, &br) in b.iter().enumerate().take(rows) {
            ut_b += svd.left_singular_vectors[[r, j]] * br;
        }
        let coeff = ut_b / s;
        for (c, xc) in x.iter_mut().enumerate().take(cols) {
            *xc += svd.right_singular_vectors[[c, j]] * coeff;
        }
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Gauss–Newton refinement of `EPnP` null-space weights `beta[0..4]` against 6 pairwise control-point distances.
fn epnp_gauss_newton(dv: &[[Vector3<f64>; 6]; 4], rho: &[f64; 6], mut beta: [f64; 4]) -> [f64; 4] {
    let eval_res = |b: &[f64; 4]| -> ([f64; 6], f64) {
        let mut r = [0.0_f64; 6];
        let mut cost = 0.0_f64;
        for k in 0..6 {
            let d = dv[0][k] * b[0] + dv[1][k] * b[1] + dv[2][k] * b[2] + dv[3][k] * b[3];
            let err = d.norm_squared() - rho[k];
            r[k] = err;
            cost += err * err;
        }
        (r, cost)
    };
    let (mut cur_r, mut cur_cost) = eval_res(&beta);
    let mut lambda = 1e-6_f64;
    for _ in 0..12 {
        let mut h = FixedMatrix::<f64, 4, 4>::zeros();
        let mut g = FixedVector::<f64, 4>::zeros();
        for k in 0..6 {
            let d =
                dv[0][k] * beta[0] + dv[1][k] * beta[1] + dv[2][k] * beta[2] + dv[3][k] * beta[3];
            let j_row = [
                2.0 * d.dot(dv[0][k]),
                2.0 * d.dot(dv[1][k]),
                2.0 * d.dot(dv[2][k]),
                2.0 * d.dot(dv[3][k]),
            ];
            for a in 0..4 {
                g[a] -= j_row[a] * cur_r[k];
                for b_i in 0..4 {
                    h[(a, b_i)] += j_row[a] * j_row[b_i];
                }
            }
        }
        for i in 0..4 {
            h[(i, i)] += lambda * (h[(i, i)].abs() + 1.0);
        }
        let Some(step) = h.solve_cholesky(&g) else {
            lambda = (lambda * 10.0).min(1e8);
            continue;
        };
        if !step.norm().is_finite() {
            break;
        }
        let cand = [
            beta[0] + step[0],
            beta[1] + step[1],
            beta[2] + step[2],
            beta[3] + step[3],
        ];
        let (new_r, new_cost) = eval_res(&cand);
        if new_cost < cur_cost {
            beta = cand;
            cur_r = new_r;
            cur_cost = new_cost;
            lambda = (lambda * 0.3).max(1e-12);
            if step.norm() < 1e-10 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e8);
        }
    }
    beta
}

/// Efficient Perspective-n-Point (`EPnP`, Lepetit, Moreno-Noguer & Fua, IJCV 2009) in `O(N)` time.
///
/// Works for `>= 4` correspondences across general 3-D and arbitrary tilted planar configurations,
/// and supports any monomorphized [`CameraModel`] (`cv2.solvePnP(..., SOLVEPNP_EPNP)` equivalent).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn pnp_epnp<C: CameraModel<f64>>(
    cam: &C,
    world: &[Vector3<f64>],
    pixels: &[Vector2<f64>],
) -> Option<CameraPose> {
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let n = world.len();
    if n < 4 || n != pixels.len() {
        return None;
    }
    // Unproject all pixels to normalized camera rays `(u_i, v_i)`.
    let mut rays = Vec::with_capacity(n);
    for &uv in pixels {
        let r = cam.unproject(Point2::new(uv.x, uv.y))?;
        if !r.x.is_finite() || !r.y.is_finite() || !r.z.is_finite() || r.z <= 1e-9 {
            return None;
        }
        rays.push(Vector2::new(r.x / r.z, r.y / r.z));
    }
    // Step 1: PCA-aligned 4 virtual control points in world coordinates.
    let inv_n = 1.0 / n as f64;
    let c0 = world.iter().copied().sum::<Vector3<f64>>() * inv_n;
    if !c0.x.is_finite() || !c0.y.is_finite() || !c0.z.is_finite() {
        return None;
    }
    let mut cov = [0.0_f64; 9];
    for &p in world {
        let d = p - c0;
        let arr = [d.x, d.y, d.z];
        for r in 0..3 {
            for c in 0..3 {
                cov[r * 3 + c] += arr[r] * arr[c] * inv_n;
            }
        }
    }
    let cov_mat = Array2::from_shape_vec([3, 3], cov.to_vec()).ok()?;
    let pca = symmetric_eigen_jacobi(&cov_mat.view()).ok()?;
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| pca.eigenvalues[b].total_cmp(&pca.eigenvalues[a]));
    let s0 = pca.eigenvalues[order[0]].max(0.0).sqrt();
    let s1 = pca.eigenvalues[order[1]].max(0.0).sqrt();
    let s2 = pca.eigenvalues[order[2]].max(0.0).sqrt();
    if !s0.is_finite() || s0 < 1e-9 || s1 < 1e-9 * s0 {
        return None;
    }
    let e0 = Vector3::new(
        pca.eigenvectors[[0, order[0]]],
        pca.eigenvectors[[1, order[0]]],
        pca.eigenvectors[[2, order[0]]],
    )
    .normalize();
    let e1 = Vector3::new(
        pca.eigenvectors[[0, order[1]]],
        pca.eigenvectors[[1, order[1]]],
        pca.eigenvectors[[2, order[1]]],
    )
    .normalize();
    let e2 = e0.cross(e1).normalize();

    // Planar / near-planar configuration (including arbitrary tilted 3-D planes): use dual-minimum
    // IPPE to explore both Necker-cube branches and eliminate planar flip ambiguity.
    if s2 < 1e-4 * s0 {
        let mut best: Option<(CameraPose, f64)> = pnp_ippe(cam, world, pixels)
            .into_iter()
            .next()
            .map(|(p, rms)| (p, rms * rms * n as f64));
        if best.is_none_or(|(_, e)| e > 1e-6 * n as f64)
            && let Some(p3p_pose) = p3p_best_pose(cam, world, pixels, &rays)
            && let Some(p3p_err) = reproj_error_sq(cam, world, pixels, &p3p_pose)
            && best.is_none_or(|(_, e)| p3p_err < e)
        {
            best = Some((p3p_pose, p3p_err));
        }
        return best.map(|(p, _)| p);
    }

    // Minimal 4-point non-coplanar case: M is 8x12 (4-D null space). Solve via exact Grunert P3P
    // on 3 non-collinear points, disambiguate on all 4 correspondences, and polish with LM.
    if n == 4
        && let Some(pose) = p3p_best_pose(cam, world, pixels, &rays)
    {
        return Some(pose);
    }

    let b0 = e0 * s0;
    let b1 = e1 * s1;
    let b2 = e2 * s2;
    let cw = [c0, c0 + b0, c0 + b1, c0 + b2];
    let inv_b0_sq = 1.0 / b0.norm_squared();
    let inv_b1_sq = 1.0 / b1.norm_squared();
    let inv_b2_sq = 1.0 / b2.norm_squared();

    // Step 2 & 3: Barycentric coordinates & O(N) accumulation of 12x12 M^T M.
    let mut alphas = Vec::with_capacity(n);
    let mut mtm = [0.0_f64; 144];
    for (&w, &ray) in world.iter().zip(rays.iter()) {
        let d = w - c0;
        let a1 = d.dot(b0) * inv_b0_sq;
        let a2 = d.dot(b1) * inv_b1_sq;
        let a3 = d.dot(b2) * inv_b2_sq;
        let a0 = 1.0 - a1 - a2 - a3;
        let a = [a0, a1, a2, a3];
        alphas.push(a);

        let mut r1 = [0.0_f64; 12];
        let mut r2 = [0.0_f64; 12];
        for j in 0..4 {
            r1[3 * j] = a[j];
            r1[3 * j + 2] = -a[j] * ray.x;
            r2[3 * j + 1] = a[j];
            r2[3 * j + 2] = -a[j] * ray.y;
        }
        for row in 0..12 {
            let v1 = r1[row];
            let v2 = r2[row];
            if v1 == 0.0 && v2 == 0.0 {
                continue;
            }
            for col in row..12 {
                mtm[row * 12 + col] += v1 * r1[col] + v2 * r2[col];
            }
        }
    }
    for row in 0..12 {
        for col in 0..row {
            mtm[row * 12 + col] = mtm[col * 12 + row];
        }
    }

    // Step 4: 4 smallest eigenvectors of M^T M via Atlas SSOT Jacobi eigensolver.
    let mtm_mat = Array2::from_shape_vec([12, 12], mtm.to_vec()).ok()?;
    let eig = symmetric_eigen_jacobi(&mtm_mat.view()).ok()?;
    let mut e_ord: [usize; 12] = core::array::from_fn(|i| i);
    e_ord.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));

    let mut null_vecs = [[Vector3::new(0.0, 0.0, 0.0); 4]; 4];
    for (m, vec_m) in null_vecs.iter_mut().enumerate() {
        let col = e_ord[m];
        for (j, cj) in vec_m.iter_mut().enumerate() {
            *cj = Vector3::new(
                eig.eigenvectors[[3 * j, col]],
                eig.eigenvectors[[3 * j + 1, col]],
                eig.eigenvectors[[3 * j + 2, col]],
            );
        }
    }

    // Step 5: Pairwise world squared distances and null-space difference vectors.
    let rho: [f64; 6] = core::array::from_fn(|k| {
        let (i, j) = PAIRS[k];
        (cw[i] - cw[j]).norm_squared()
    });
    let dv: [[Vector3<f64>; 6]; 4] = core::array::from_fn(|m| {
        core::array::from_fn(|k| {
            let (i, j) = PAIRS[k];
            null_vecs[m][i] - null_vecs[m][j]
        })
    });

    // Step 6: Evaluate N = 1, 2, 3, 4 null-space hypotheses + Gauss–Newton refinement.
    let mut candidates = Vec::with_capacity(4);

    // N = 1
    {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for k in 0..6 {
            let d = dv[0][k].norm();
            num += d * rho[k].sqrt();
            den += d * d;
        }
        if den > 1e-18 {
            candidates.push([num / den, 0.0, 0.0, 0.0]);
        }
    }

    // N = 2
    {
        let mut l2 = Vec::with_capacity(18);
        for (&d0, &d1) in dv[0].iter().zip(dv[1].iter()) {
            l2.extend_from_slice(&[d0.dot(d0), 2.0 * d0.dot(d1), d1.dot(d1)]);
        }
        if let Some(mut b2) = solve_ls_svd(&l2, 6, 3, &rho) {
            if b2[0] < 0.0 && b2[2] < 0.0 {
                for v in &mut b2 {
                    *v = -*v;
                }
            }
            let b0_v = b2[0].max(0.0).sqrt();
            let mut b1_v = b2[2].max(0.0).sqrt();
            if b2[1] < 0.0 {
                b1_v = -b1_v;
            }
            candidates.push([b0_v, b1_v, 0.0, 0.0]);
        }
    }

    // N = 3 (pivot signs on the largest |beta_i| to avoid noise-amplified sign flips when b0 ~ 0)
    {
        let mut l3 = Vec::with_capacity(36);
        for ((&d0, &d1), &d2) in dv[0].iter().zip(dv[1].iter()).zip(dv[2].iter()) {
            l3.extend_from_slice(&[
                d0.dot(d0),
                2.0 * d0.dot(d1),
                d1.dot(d1),
                2.0 * d0.dot(d2),
                2.0 * d1.dot(d2),
                d2.dot(d2),
            ]);
        }
        if let Some(mut b3) = solve_ls_svd(&l3, 6, 6, &rho) {
            let neg_diag =
                usize::from(b3[0] < 0.0) + usize::from(b3[2] < 0.0) + usize::from(b3[5] < 0.0);
            if neg_diag >= 2 {
                for v in &mut b3 {
                    *v = -*v;
                }
            }
            let mut b0_v = b3[0].max(0.0).sqrt();
            let mut b1_v = b3[2].max(0.0).sqrt();
            let mut b2_v = b3[5].max(0.0).sqrt();
            if b0_v >= b1_v && b0_v >= b2_v {
                if b3[1] < 0.0 {
                    b1_v = -b1_v;
                }
                if b3[3] < 0.0 {
                    b2_v = -b2_v;
                }
            } else if b1_v >= b2_v {
                if b3[1] < 0.0 {
                    b0_v = -b0_v;
                }
                if b3[4] < 0.0 {
                    b2_v = -b2_v;
                }
            } else {
                if b3[3] < 0.0 {
                    b0_v = -b0_v;
                }
                if b3[4] < 0.0 {
                    b1_v = -b1_v;
                }
            }
            candidates.push([b0_v, b1_v, b2_v, 0.0]);
        }
    }

    // N = 4 (minimum-norm 6x10 seed + Gauss–Newton for near-planar / 5-point configurations)
    {
        let mut l4 = Vec::with_capacity(60);
        for (((&d0, &d1), &d2), &d3) in dv[0]
            .iter()
            .zip(dv[1].iter())
            .zip(dv[2].iter())
            .zip(dv[3].iter())
        {
            l4.extend_from_slice(&[
                d0.dot(d0),
                2.0 * d0.dot(d1),
                d1.dot(d1),
                2.0 * d0.dot(d2),
                2.0 * d1.dot(d2),
                d2.dot(d2),
                2.0 * d0.dot(d3),
                2.0 * d1.dot(d3),
                2.0 * d2.dot(d3),
                d3.dot(d3),
            ]);
        }
        if let Some(mut b4) = solve_ls_svd(&l4, 6, 10, &rho) {
            let diag = [0usize, 2, 5, 9];
            let neg_diag = diag.iter().filter(|&&idx| b4[idx] < 0.0).count();
            if neg_diag >= 3 {
                for v in &mut b4 {
                    *v = -*v;
                }
            }
            let mut bv = [
                b4[0].max(0.0).sqrt(),
                b4[2].max(0.0).sqrt(),
                b4[5].max(0.0).sqrt(),
                b4[9].max(0.0).sqrt(),
            ];
            let pair_idx = |i: usize, j: usize| -> usize {
                let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                match (lo, hi) {
                    (0, 1) => 1,
                    (0, 2) => 3,
                    (1, 2) => 4,
                    (0, 3) => 6,
                    (1, 3) => 7,
                    _ => 8,
                }
            };
            let piv = (0..4).max_by(|&a, &b| bv[a].total_cmp(&bv[b])).unwrap_or(0);
            for i in 0..4 {
                if i != piv && b4[pair_idx(piv, i)] < 0.0 {
                    bv[i] = -bv[i];
                }
            }
            candidates.push(bv);
        }
    }

    let mut best_pose: Option<(CameraPose, f64)> = None;
    for init_beta in candidates {
        let beta = epnp_gauss_newton(&dv, &rho, init_beta);
        let cc: [Vector3<f64>; 4] = core::array::from_fn(|j| {
            null_vecs[0][j] * beta[0]
                + null_vecs[1][j] * beta[1]
                + null_vecs[2][j] * beta[2]
                + null_vecs[3][j] * beta[3]
        });
        let mut cam_pts: Vec<Vector3<f64>> = alphas
            .iter()
            .map(|a| cc[0] * a[0] + cc[1] * a[1] + cc[2] * a[2] + cc[3] * a[3])
            .collect();
        let mean_z: f64 = cam_pts.iter().map(|p| p.z).sum::<f64>() * inv_n;
        if mean_z < 0.0 {
            for p in &mut cam_pts {
                *p = -*p;
            }
        }
        let Some(pose) = kabsch_rigid(world, &cam_pts) else {
            continue;
        };
        if let Some(err_sq) = reproj_error_sq(cam, world, pixels, &pose)
            && best_pose.is_none_or(|(_, best)| err_sq < best)
        {
            best_pose = Some((pose, err_sq));
        }
    }
    // For near-planar clouds (any N) or tiny clouds (n <= 5), cross-check against dual-minimum
    // IPPE (and Grunert P3P for n <= 5) so noisy null-space seeds cannot lock into a flipped
    // Necker-cube minimum.
    if s2 < 0.05 * s0 || (n <= 5 && (s2 < 0.08 * s0 || best_pose.is_none_or(|(_, e)| e > n as f64)))
    {
        for (ippe_pose, _) in pnp_ippe(cam, world, pixels) {
            if let Some(ippe_err) = reproj_error_sq(cam, world, pixels, &ippe_pose)
                && best_pose.is_none_or(|(_, e)| ippe_err < e)
            {
                best_pose = Some((ippe_pose, ippe_err));
            }
        }
        if n <= 5
            && let Some(p3p_pose) = p3p_best_pose(cam, world, pixels, &rays)
            && let Some(p3p_err) = reproj_error_sq(cam, world, pixels, &p3p_pose)
            && best_pose.is_none_or(|(_, e)| p3p_err < e)
        {
            best_pose = Some((p3p_pose, p3p_err));
        }
    }
    best_pose.map(|(p, _)| p)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::SimpleRadial;

    #[test]
    fn p3p_grunert_recovers_exact_pose() {
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.18, -0.22, 0.09)),
            Vector3::new(0.3, -0.2, 4.5),
        );
        let world = [
            Vector3::new(-1.0, -0.8, 0.2),
            Vector3::new(1.2, -0.6, -0.3),
            Vector3::new(0.2, 1.1, 0.5),
        ];
        let rays = world.map(|w| gt.transform_point(w).normalize());
        let cands = p3p_grunert(world, rays);
        assert!(!cands.is_empty(), "expected at least one P3P candidate");
        let best_rot = cands
            .iter()
            .map(|p| p.rotation_angle_rad(&gt))
            .fold(f64::INFINITY, f64::min);
        let best_t = cands
            .iter()
            .map(|p| (p.t - gt.t).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(best_rot < 1e-6, "best_rot={best_rot}");
        assert!(best_t < 1e-6, "best_t={best_t}");
    }

    #[test]
    fn pnp_planar_homography_recovers_four_corner_square() {
        let cam = SimpleRadial::try_new(900.0, 640.0, 480.0, -0.05).unwrap();
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.2, -0.15, 0.1)),
            Vector3::new(12.0, -8.0, 260.0),
        );
        let world = [
            Vector3::new(-25.0, -25.0, 0.0),
            Vector3::new(25.0, -25.0, 0.0),
            Vector3::new(25.0, 25.0, 0.0),
            Vector3::new(-25.0, 25.0, 0.0),
        ];
        let pixels: Vec<_> = world
            .iter()
            .map(|&w| {
                let p = cam.project(gt.transform_point(w)).unwrap();
                Vector2::new(p.x, p.y)
            })
            .collect();
        let (est, rms) = pnp_planar_homography(&cam, &world, &pixels).unwrap();
        assert!(rms < 1e-6, "rms={rms}");
        assert!(est.rotation_angle_rad(&gt) < 1e-6);
        assert!((est.t - gt.t).norm() < 1e-4);
    }

    #[test]
    fn pnp_lm_and_resect_recover_pose_with_outliers() {
        let cam = SimpleRadial::try_new(900.0, 640.0, 480.0, -0.05).unwrap();
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.15, -0.25, 0.1)),
            Vector3::new(0.2, -0.1, 4.0),
        );
        let mut world = vec![
            Vector3::new(-1.0, -0.8, 0.2),
            Vector3::new(1.1, -0.7, -0.1),
            Vector3::new(-0.9, 0.9, 0.4),
            Vector3::new(1.0, 0.85, -0.3),
            Vector3::new(0.1, 0.0, 0.6),
            Vector3::new(-0.4, 0.3, -0.5),
            Vector3::new(0.5, -0.5, 0.3),
            Vector3::new(0.2, 0.7, 0.1),
            Vector3::new(-0.6, -0.2, 0.7),
            Vector3::new(0.8, 0.1, -0.4),
        ];
        let mut pixels: Vec<_> = world
            .iter()
            .map(|&w| {
                let p = cam.project(gt.transform_point(w)).unwrap();
                Vector2::new(p.x, p.y)
            })
            .collect();
        // Append 2 outliers
        world.push(Vector3::new(0.3, -0.3, 0.2));
        pixels.push(Vector2::new(50.0, 900.0));
        world.push(Vector3::new(-0.2, 0.4, -0.2));
        pixels.push(Vector2::new(1200.0, 40.0));

        let (est, inliers, rms) = resect(&cam, &world, &pixels, 2.0, 77).unwrap();
        assert_eq!(inliers.len(), 10);
        assert!(rms < 1e-6, "rms={rms}");
        assert!(est.rotation_angle_rad(&gt) < 1e-6);
        assert!((est.t - gt.t).norm() < 1e-6);
    }

    #[test]
    fn p3p_symmetric_cubic_collinear_and_offset_planar_pnp() {
        // Symmetric isosceles removable 0/0 singularity: camera centered in front.
        let w_sym = [
            Vector3::new(-1.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
        ];
        let gt_sym = CameraPose::new(FixedMatrix::identity(), Vector3::new(0.0, 0.0, 5.0));
        let rays_sym = w_sym.map(|p| gt_sym.transform_point(p).normalize());
        let poses_sym = p3p_grunert(w_sym, rays_sym);
        assert!(
            poses_sym
                .iter()
                .any(|p| p.rotation_angle_rad(&gt_sym) < 1e-6 && (p.t - gt_sym.t).norm() < 1e-6),
            "symmetric P3P missed true pose: {poses_sym:?}"
        );

        // Right isosceles triangle viewed at 45° (quartic leading coeff raw[4] == 0).
        let w_deg = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
        ];
        let gt_deg = CameraPose::new(
            FixedMatrix::identity(),
            Vector3::new(0.0, 0.0, 1.0 / (core::f64::consts::FRAC_PI_4).tan()),
        );
        let rays_deg = w_deg.map(|p| gt_deg.transform_point(p).normalize());
        let poses_deg = p3p_grunert(w_deg, rays_deg);
        assert!(
            poses_deg
                .iter()
                .any(|p| p.rotation_angle_rad(&gt_deg) < 1e-5 && (p.t - gt_deg.t).norm() < 1e-5),
            "cubic-degenerate P3P missed true pose: {poses_deg:?}"
        );

        // Collinear world points must return empty.
        let w_col = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(2.0, 0.0, 0.0),
        ];
        assert!(p3p_grunert(w_col, rays_sym).is_empty());

        // Offset planar board where world origin (0,0,0) has negative camera Z.
        let cam = theia_core::Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
        let w_off = [
            Vector3::new(10.0, 0.0, 0.0),
            Vector3::new(11.0, 0.0, 0.0),
            Vector3::new(11.0, 1.0, 0.0),
            Vector3::new(10.0, 1.0, 0.0),
        ];
        let gt_off = CameraPose::new(
            theia_core::so3_exp(Vector3::new(0.0, 0.9, 0.0)),
            Vector3::new(-7.0, -0.5, 4.0),
        );
        assert!(gt_off.t.z > 0.0 || gt_off.transform_point(Vector3::new(10.5, 0.5, 0.0)).z > 0.0);
        // Flip camera so origin sits behind camera while board centroid stays in front.
        let gt_off2 = CameraPose::new(
            theia_core::so3_exp(Vector3::new(0.0, -0.6, 0.0)),
            Vector3::new(-8.0, -0.5, -2.0),
        );
        assert!(gt_off2.t.z < 0.0);
        assert!(gt_off2.transform_point(Vector3::new(10.5, 0.5, 0.0)).z > 0.0);
        let px_off: Vec<Vector2<f64>> = w_off
            .iter()
            .map(|&p| {
                let u = cam.project(gt_off2.transform_point(p)).unwrap();
                Vector2::new(u.x, u.y)
            })
            .collect();
        let (est_off, rms_off) = pnp_planar_homography(&cam, &w_off, &px_off).unwrap();
        assert!(rms_off < 1e-6, "rms_off={rms_off}");
        assert!(est_off.rotation_angle_rad(&gt_off2) < 1e-6);
        assert!((est_off.t - gt_off2.t).norm() < 1e-6);
    }

    #[test]
    fn ferrari_quartic_multiple_and_large_real_roots() {
        // (u - 1.5)^2 (u - 2.0)^2 = u^4 - 7 u^3 + 18.25 u^2 - 21 u + 9
        let (mult_arr, n_mult) = solve_quartic_real(&[9.0, -21.0, 18.25, -7.0]);
        let mult = &mult_arr[..n_mult];
        assert!(mult.iter().all(|r| r.is_finite()), "non-finite: {mult:?}");
        assert!(
            mult.iter().any(|r| (r - 1.5).abs() < 1e-4)
                && mult.iter().any(|r| (r - 2.0).abs() < 1e-4),
            "missed double roots: {mult:?}"
        );
        // (u - 500)(u - 1)(u^2 + 1) = (u^2 - 501 u + 500)(u^2 + 1)
        let (large_arr, n_large) = solve_quartic_real(&[500.0, -501.0, 501.0, -501.0]);
        let large = &large_arr[..n_large];
        assert!(
            large.iter().any(|r| (r - 500.0).abs() < 1e-4)
                && large.iter().any(|r| (r - 1.0).abs() < 1e-4),
            "missed large/unit real roots: {large:?}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn pnp_epnp_recovers_general_3d_minimal_and_tilted_planar_poses() {
        let cam = SimpleRadial::try_new(850.0, 640.0, 480.0, -0.04).unwrap();
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.22, -0.31, 0.14)),
            Vector3::new(0.4, -0.25, 5.2),
        );
        let world_3d = [
            Vector3::new(-1.2, -0.9, 0.3),
            Vector3::new(1.3, -0.7, -0.4),
            Vector3::new(-0.8, 1.1, 0.6),
            Vector3::new(1.1, 0.95, -0.2),
            Vector3::new(0.0, 0.1, 0.9),
            Vector3::new(-0.5, 0.35, -0.7),
            Vector3::new(0.65, -0.45, 0.25),
            Vector3::new(0.2, 0.8, -0.5),
            Vector3::new(-0.9, -0.3, 0.55),
            Vector3::new(0.75, 0.15, 0.1),
        ];
        let px_3d: Vec<Vector2<f64>> = world_3d
            .iter()
            .map(|&w| {
                let p = cam.project(gt.transform_point(w)).unwrap();
                Vector2::new(p.x, p.y)
            })
            .collect();
        // Short input rejected.
        assert!(pnp_epnp(&cam, &world_3d[..3], &px_3d[..3]).is_none());

        // General 3-D (10 points).
        let est = pnp_epnp(&cam, &world_3d, &px_3d).unwrap();
        assert!(
            est.rotation_angle_rad(&gt) < 1e-6,
            "3d rot_err={}",
            est.rotation_angle_rad(&gt)
        );
        assert!(
            (est.t - gt.t).norm() < 1e-5,
            "3d t_err={}",
            (est.t - gt.t).norm()
        );

        // Minimal 4-point and 5-point non-coplanar cases (N = 4, N = 5).
        for count in [4usize, 5usize] {
            let est_k = pnp_epnp(&cam, &world_3d[..count], &px_3d[..count]).unwrap();
            assert!(
                est_k.rotation_angle_rad(&gt) < 1e-5,
                "{count}pt rot_err={}",
                est_k.rotation_angle_rad(&gt)
            );
            assert!(
                (est_k.t - gt.t).norm() < 1e-4,
                "{count}pt t_err={}",
                (est_k.t - gt.t).norm()
            );
        }

        // Arbitrary tilted 3-D planar target (non-zero z and tilted normal).
        let plane_rot = so3_exp(Vector3::new(0.45, -0.35, 0.2));
        let plane_off = Vector3::new(0.3, -0.2, 1.5);
        let world_tilted: Vec<Vector3<f64>> = [
            Vector3::new(-1.0, -0.8, 0.0),
            Vector3::new(1.0, -0.8, 0.0),
            Vector3::new(1.0, 0.8, 0.0),
            Vector3::new(-1.0, 0.8, 0.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.5, -0.3, 0.0),
        ]
        .iter()
        .map(|&p| plane_rot * p + plane_off)
        .collect();
        let px_tilted: Vec<Vector2<f64>> = world_tilted
            .iter()
            .map(|&w| {
                let p = cam.project(gt.transform_point(w)).unwrap();
                Vector2::new(p.x, p.y)
            })
            .collect();
        let est_planar = pnp_epnp(&cam, &world_tilted, &px_tilted).unwrap();
        assert!(
            est_planar.rotation_angle_rad(&gt) < 1e-6,
            "tilted planar rot_err={}",
            est_planar.rotation_angle_rad(&gt)
        );
        assert!(
            (est_planar.t - gt.t).norm() < 1e-5,
            "tilted planar t_err={}",
            (est_planar.t - gt.t).norm()
        );

        // Round 5 bug fix: constant non-zero z plane in pnp_planar_homography.
        let world_z5 = [
            Vector3::new(-1.0, -1.0, 5.0),
            Vector3::new(1.0, -1.0, 5.0),
            Vector3::new(1.0, 1.0, 5.0),
            Vector3::new(-1.0, 1.0, 5.0),
        ];
        let gt_z5 = CameraPose::new(
            so3_exp(Vector3::new(0.15, -0.2, 0.08)),
            Vector3::new(0.1, -0.2, 1.0),
        );
        let px_z5: Vec<Vector2<f64>> = world_z5
            .iter()
            .map(|&w| {
                let p = cam.project(gt_z5.transform_point(w)).unwrap();
                Vector2::new(p.x, p.y)
            })
            .collect();
        let (est_z5, rms_z5) = pnp_planar_homography(&cam, &world_z5, &px_z5).unwrap();
        assert!(rms_z5 < 1e-6, "rms_z5={rms_z5}");
        assert!(est_z5.rotation_angle_rad(&gt_z5) < 1e-6);
        assert!((est_z5.t - gt_z5.t).norm() < 1e-5);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn pnp_ippe_recovers_dual_minima_tilted_fronto_parallel_and_noisy_near_planar() {
        let cam = theia_core::Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
        let square = [
            Vector3::new(-0.25, -0.25, 0.0),
            Vector3::new(0.25, -0.25, 0.0),
            Vector3::new(0.25, 0.25, 0.0),
            Vector3::new(-0.25, 0.25, 0.0),
        ];
        // Oblique distant view where single-branch homography can exhibit Necker-cube ambiguity.
        let gt_oblique = CameraPose::new(
            so3_exp(Vector3::new(0.42, -0.36, 0.15)),
            Vector3::new(0.18, -0.12, 3.2),
        );
        let px_oblique: Vec<Vector2<f64>> = square
            .iter()
            .map(|&w| {
                let p = cam.project(gt_oblique.transform_point(w)).unwrap();
                Vector2::new(p.x, p.y)
            })
            .collect();
        let sols = pnp_ippe(&cam, &square, &px_oblique);
        assert_eq!(sols.len(), 2, "expected 2 IPPE branches for oblique plane");
        assert!(sols[0].1 <= sols[1].1);
        assert!(
            sols[0].1 < 1e-7,
            "best IPPE rms={} alt={}",
            sols[0].1,
            sols[1].1
        );
        assert!(
            sols[0].0.rotation_angle_rad(&gt_oblique) < 1e-7,
            "rot_err={}",
            sols[0].0.rotation_angle_rad(&gt_oblique)
        );
        assert!((sols[0].0.t - gt_oblique.t).norm() < 1e-6);
        // The secondary branch must represent a distinct mirrored Necker-cube pose.
        assert!(sols[0].0.rotation_angle_rad(&sols[1].0) > 0.15);

        // Fronto-parallel view (alpha ≈ 1, b_tilt ≈ 0): single unique pose.
        let gt_fronto = CameraPose::new(
            so3_exp(Vector3::new(0.0, 0.0, 0.3)),
            Vector3::new(0.0, 0.0, 2.5),
        );
        let px_fronto: Vec<Vector2<f64>> = square
            .iter()
            .map(|&w| {
                let p = cam.project(gt_fronto.transform_point(w)).unwrap();
                Vector2::new(p.x, p.y)
            })
            .collect();
        let fronto_sols = pnp_ippe(&cam, &square, &px_fronto);
        assert_eq!(fronto_sols.len(), 1);
        assert!(fronto_sols[0].0.rotation_angle_rad(&gt_fronto) < 1e-7);
        assert!((fronto_sols[0].0.t - gt_fronto.t).norm() < 1e-6);

        // Camera facing +z front of plane (det(J) < 0 case: R = diag(1, -1, -1) * tilt).
        let r_flip = FixedMatrix::from_rows([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]);
        let gt_back = CameraPose::new(
            r_flip * so3_exp(Vector3::new(0.3, 0.25, -0.1)),
            Vector3::new(-0.1, 0.15, 2.8),
        );
        let px_back: Vec<Vector2<f64>> = square
            .iter()
            .map(|&w| {
                let p = cam.project(gt_back.transform_point(w)).unwrap();
                Vector2::new(p.x, p.y)
            })
            .collect();
        let back_sols = pnp_ippe(&cam, &square, &px_back);
        assert!(!back_sols.is_empty());
        assert!(
            back_sols[0].0.rotation_angle_rad(&gt_back) < 1e-7,
            "det<0 rot_err={}",
            back_sols[0].0.rotation_angle_rad(&gt_back)
        );
        assert!((back_sols[0].0.t - gt_back.t).norm() < 1e-6);

        // 5-point slightly non-planar cloud with sub-pixel noise: EPnP + IPPE must avoid flip.
        let near_planar = [
            Vector3::new(-0.6, -0.5, 0.01),
            Vector3::new(0.6, -0.5, -0.01),
            Vector3::new(0.6, 0.5, 0.015),
            Vector3::new(-0.6, 0.5, -0.012),
            Vector3::new(0.05, 0.02, 0.02),
        ];
        let noise = [
            Vector2::new(0.15, -0.12),
            Vector2::new(-0.18, 0.1),
            Vector2::new(0.12, 0.16),
            Vector2::new(-0.1, -0.14),
            Vector2::new(0.08, -0.09),
        ];
        let px_np: Vec<Vector2<f64>> = near_planar
            .iter()
            .zip(noise.iter())
            .map(|(&w, &e)| {
                let p = cam.project(gt_oblique.transform_point(w)).unwrap();
                Vector2::new(p.x + e.x, p.y + e.y)
            })
            .collect();
        let est_np = pnp_epnp(&cam, &near_planar, &px_np).unwrap();
        assert!(
            est_np.rotation_angle_rad(&gt_oblique) < 0.03,
            "noisy near-planar flip: rot_err={}",
            est_np.rotation_angle_rad(&gt_oblique)
        );
        assert!((est_np.t - gt_oblique.t).norm() < 0.05);

        // Degenerate inputs return empty.
        assert!(pnp_ippe(&cam, &square[..3], &px_oblique[..3]).is_empty());
        let collinear = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(2.0, 0.0, 0.0),
            Vector3::new(3.0, 0.0, 0.0),
        ];
        assert!(pnp_ippe(&cam, &collinear, &px_oblique).is_empty());
    }

    #[test]
    fn resect_p3p_succeeds_on_planar_facade_with_gross_outliers() {
        let cam = theia_core::Pinhole::try_new(820.0, 820.0, 320.0, 240.0).unwrap();
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.18, -0.26, 0.07)),
            Vector3::new(-0.4, 0.25, 4.2),
        );
        let mut world = Vec::new();
        let mut pixels = Vec::new();
        for ix in -2_i32..=2 {
            for iy in -2_i32..=2 {
                // Strictly coplanar facade (z == 0) where 6-pt DLT is singular.
                let w = Vector3::new(f64::from(ix) * 0.45, f64::from(iy) * 0.35, 0.0);
                let p = cam.project(gt.transform_point(w)).unwrap();
                world.push(w);
                pixels.push(Vector2::new(p.x, p.y));
            }
        }
        // Corrupt 40% of correspondences into gross outliers.
        for i in (0..world.len()).step_by(3) {
            pixels[i] = Vector2::new(pixels[i].x + 140.0, pixels[i].y - 95.0);
        }
        let (pose, inliers, rms) = resect(&cam, &world, &pixels, 2.0, 123).unwrap();
        assert!(inliers.len() >= 15, "inliers={}", inliers.len());
        assert!(rms < 1e-3, "rms={rms}");
        assert!(pose.rotation_angle_rad(&gt) < 1e-4);
        assert!((pose.t - gt.t).norm() < 1e-4);
    }

    #[test]
    fn p3p_ferrari_recovers_50_random_poses_and_refine_lm_handles_outliers() {
        let mut rng = theia_core::DeterministicRng::new(0x9390_F388);
        let cam = theia_core::Pinhole::try_new(720.0, 720.0, 320.0, 240.0).unwrap();
        let mut recovered = 0usize;
        for _ in 0..50 {
            let gt = CameraPose::new(
                so3_exp(Vector3::new(
                    (rng.next_f64() - 0.5) * 0.9,
                    (rng.next_f64() - 0.5) * 0.9,
                    (rng.next_f64() - 0.5) * 0.9,
                )),
                Vector3::new(
                    (rng.next_f64() - 0.5) * 1.5,
                    (rng.next_f64() - 0.5) * 1.5,
                    3.0 + rng.next_f64() * 3.0,
                ),
            );
            let world = [
                Vector3::new(-0.8, -0.6, 0.2),
                Vector3::new(0.9, -0.5, -0.15),
                Vector3::new(0.1, 0.85, 0.35),
            ];
            let rays = world.map(|w| gt.transform_point(w).normalize());
            let sols = p3p_grunert(world, rays);
            let best_ok = sols
                .iter()
                .any(|p| p.rotation_angle_rad(&gt) < 1e-5 && (p.t - gt.t).norm() < 1e-5);
            if best_ok {
                recovered += 1;
            }
        }
        assert_eq!(recovered, 50, "expected 50/50 exact P3P Ferrari recoveries");

        // Outlier-contaminated Huber-Triggs LM refinement.
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.12, -0.18, 0.05)),
            Vector3::new(0.3, -0.2, 4.0),
        );
        let init = CameraPose::new(
            so3_exp(Vector3::new(0.16, -0.14, 0.02)),
            Vector3::new(0.45, -0.32, 4.25),
        );
        let mut world = Vec::new();
        let mut pixels = Vec::new();
        for ix in -2_i32..=2 {
            for iy in -2_i32..=2 {
                let z = 0.2 * f64::from((ix + iy).abs());
                let w = Vector3::new(f64::from(ix) * 0.4, f64::from(iy) * 0.35, z);
                let p = cam.project(gt.transform_point(w)).unwrap();
                world.push(w);
                pixels.push(Vector2::new(p.x, p.y));
            }
        }
        for i in (0..world.len()).step_by(6) {
            pixels[i] = Vector2::new(pixels[i].x + 25.0, pixels[i].y - 18.0);
        }
        let (est, _rms) = refine_pnp_lm(&cam, &world, &pixels, init, 2.0, 25).unwrap();
        assert!(
            est.rotation_angle_rad(&gt) < 0.01 && (est.t - gt.t).norm() < 0.04,
            "rot={} t={}",
            est.rotation_angle_rad(&gt),
            (est.t - gt.t).norm()
        );
    }
}
