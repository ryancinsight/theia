//! Minimal `SE(3)` pose-graph loop-closure optimization over `theia_core::so3_exp/log`.

use crate::ba::{DenseCholesky, SchurSolver};
use leto::{FixedMatrix, Vector3};
use theia_core::{CameraPose, skew, so3_exp, so3_left_jacobian_inv, so3_log};

/// Relative pose edge constraining `pose_j ≈ measurement ∘ pose_i`.
#[derive(Clone, Copy, Debug)]
pub struct PoseEdge {
    /// Source node index.
    pub i: usize,
    /// Target node index.
    pub j: usize,
    /// Measured relative transform from `i` to `j`.
    pub measurement: CameraPose,
    /// Scalar edge weight.
    pub weight: f64,
}

/// Analytic left-`SE(3)` Jacobians `(err, J_i, J_j)` for residual
/// `err = [log(M_R · R_i · R_jᵀ), M_R · (t_i - R_i · R_jᵀ · t_j) + M_t]`.
fn edge_error_and_jacobians(
    pi: &CameraPose,
    pj: &CameraPose,
    m: &CameraPose,
) -> ([f64; 6], FixedMatrix<f64, 6, 6>, FixedMatrix<f64, 6, 6>) {
    let rijt = pi.r * pj.r.transpose();
    let r_e = m.r * rijt;
    let p_ij = rijt * pj.t;
    let ew = so3_log(&r_e);
    let et = m.r * (pi.t - p_ij) + m.t;
    let err = [ew.x, ew.y, ew.z, et.x, et.y, et.z];

    let jl_inv = so3_left_jacobian_inv(ew);
    let jw_i = jl_inv * m.r;
    let jw_j = -(jl_inv * r_e);
    let jt_wi = m.r * skew(p_ij);
    let jt_wj = -(r_e * skew(pj.t));
    let neg_r_e = -r_e;

    let mut j_i = FixedMatrix::<f64, 6, 6>::zeros();
    let mut j_j = FixedMatrix::<f64, 6, 6>::zeros();
    for r in 0..3 {
        for c in 0..3 {
            j_i[(r, c)] = jw_i[(r, c)];
            j_i[(r + 3, c)] = jt_wi[(r, c)];
            j_i[(r + 3, c + 3)] = m.r[(r, c)];

            j_j[(r, c)] = jw_j[(r, c)];
            j_j[(r + 3, c)] = jt_wj[(r, c)];
            j_j[(r + 3, c + 3)] = neg_r_e[(r, c)];
        }
    }
    (err, j_i, j_j)
}

fn assemble_normal_equations(
    poses: &[CameraPose],
    edges: &[PoseEdge],
    h: &mut [f64],
    g: &mut [f64],
) {
    let n = poses.len();
    let dim = n * 6;
    h.fill(0.0);
    g.fill(0.0);
    for e in edges {
        if e.i == e.j || e.i >= n || e.j >= n || !(e.weight > 0.0 && e.weight.is_finite()) {
            continue;
        }
        let (err, j_i, j_j) = edge_error_and_jacobians(&poses[e.i], &poses[e.j], &e.measurement);
        let ji_off = e.i * 6;
        let jj_off = e.j * 6;
        let jt_i = j_i.transpose();
        let jt_j = j_j.transpose();
        for a in 0..6 {
            let mut gi = 0.0;
            let mut gj = 0.0;
            for r in 0..6 {
                gi += jt_i[(a, r)] * (-err[r]);
                gj += jt_j[(a, r)] * (-err[r]);
            }
            g[ji_off + a] += e.weight * gi;
            g[jj_off + a] += e.weight * gj;
        }
        let hii = jt_i * j_i;
        let hjj = jt_j * j_j;
        let hij = jt_i * j_j;
        for a in 0..6 {
            for b in 0..6 {
                h[(ji_off + a) * dim + (ji_off + b)] += e.weight * hii[(a, b)];
                h[(jj_off + a) * dim + (jj_off + b)] += e.weight * hjj[(a, b)];
                let v = e.weight * hij[(a, b)];
                h[(ji_off + a) * dim + (jj_off + b)] += v;
                h[(jj_off + b) * dim + (ji_off + a)] += v;
            }
        }
    }
}

/// Optimize an `SE(3)` pose graph with node `0` anchored using analytic Lie-algebra Jacobians,
/// pre-allocated buffers, and Nielsen gain-ratio Levenberg–Marquardt damping.
pub fn optimize_pose_graph(poses: &mut [CameraPose], edges: &[PoseEdge], max_iter: usize) {
    let n = poses.len();
    if n <= 1 || edges.is_empty() {
        return;
    }
    let dim = n * 6;
    let solver = DenseCholesky;
    let edge_error = |ps: &[CameraPose], e: &PoseEdge| -> [f64; 6] {
        let pred = ps[e.j].compose(&ps[e.i].inverse());
        let err_pose = e.measurement.compose(&pred.inverse());
        let ew = so3_log(&err_pose.r);
        let et = err_pose.t;
        [ew.x, ew.y, ew.z, et.x, et.y, et.z]
    };
    let total_cost = |ps: &[CameraPose]| -> f64 {
        edges
            .iter()
            .filter(|e| e.i != e.j && e.i < n && e.j < n && e.weight > 0.0 && e.weight.is_finite())
            .map(|e| {
                let err = edge_error(ps, e);
                e.weight * err.iter().map(|v| v * v).sum::<f64>()
            })
            .sum()
    };
    let mut cur_cost = total_cost(poses);
    let mut lambda = 1e-3_f64;
    let mut nu = 2.0_f64;
    let mut h = vec![0.0_f64; dim * dim];
    let mut g = vec![0.0_f64; dim];
    let mut diag_scale = vec![0.0_f64; dim];
    let mut cand = poses.to_vec();
    for _ in 0..max_iter {
        assemble_normal_equations(poses, edges, &mut h, &mut g);
        // Anchor node 0 + LM damping.
        for i in 0..dim {
            let d = h[i * dim + i].abs() + 1.0;
            diag_scale[i] = d;
            h[i * dim + i] += lambda * d;
        }
        for i in 0..6 {
            h[i * dim + i] += 1e9;
        }
        let Some(dx) = solver.solve_reduced(dim, &h, &g) else {
            lambda = (lambda * nu).min(1e9);
            nu = (nu * 2.0).min(1e6);
            continue;
        };
        let pred_red: f64 = (0..dim)
            .map(|i| dx[i] * (g[i] + lambda * diag_scale[i] * dx[i]))
            .sum();
        for (dst, (p, off)) in cand
            .iter_mut()
            .zip(poses.iter().enumerate().map(|(idx, p)| (p, idx * 6)))
        {
            *dst = CameraPose::new(
                so3_exp(Vector3::new(dx[off], dx[off + 1], dx[off + 2])) * p.r,
                p.t + Vector3::new(dx[off + 3], dx[off + 4], dx[off + 5]),
            );
        }
        let new_cost = total_cost(&cand);
        if new_cost < cur_cost {
            let rho = if pred_red > 1e-18 {
                (cur_cost - new_cost) / pred_red
            } else {
                1.0
            };
            poses.copy_from_slice(&cand);
            cur_cost = new_cost;
            let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
            lambda = (lambda * factor).max(1e-10);
            nu = 2.0;
            if dx.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-9 {
                break;
            }
        } else {
            lambda = (lambda * nu).min(1e9);
            nu = (nu * 2.0).min(1e6);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_graph_closes_four_node_loop_with_rotation_and_translation_drift() {
        let gt = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.2, 0.0)),
                Vector3::new(1.0, 0.0, 0.0),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.05, 0.4, -0.02)),
                Vector3::new(1.0, 1.0, 0.1),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.02, 0.15, 0.03)),
                Vector3::new(0.0, 1.0, -0.1),
            ),
        ];
        let edge = |i: usize, j: usize| PoseEdge {
            i,
            j,
            measurement: gt[j].compose(&gt[i].inverse()),
            weight: 1.0,
        };
        let edges = [edge(0, 1), edge(1, 2), edge(2, 3), edge(3, 0)];
        let mut est = [
            gt[0],
            CameraPose::new(
                so3_exp(Vector3::new(0.02, -0.03, 0.01)) * gt[1].r,
                gt[1].t + Vector3::new(0.08, -0.05, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.03, 0.02, 0.02)) * gt[2].r,
                gt[2].t + Vector3::new(-0.06, 0.09, -0.04),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.01, 0.04, -0.02)) * gt[3].r,
                gt[3].t + Vector3::new(0.05, 0.06, 0.05),
            ),
        ];
        optimize_pose_graph(&mut est, &edges, 25);
        for (e, g) in est.iter().zip(&gt) {
            assert!(
                e.rotation_angle_rad(g) < 1e-6,
                "rot_err={}",
                e.rotation_angle_rad(g)
            );
            assert!((e.t - g.t).norm() < 1e-6, "t_err={}", (e.t - g.t).norm());
        }
        // Self-edge and negative-weight edge must be ignored cleanly.
        let mut bad = edges.to_vec();
        bad.push(PoseEdge {
            i: 0,
            j: 0,
            measurement: CameraPose::new(
                so3_exp(Vector3::new(0.5, -0.3, 0.2)),
                Vector3::new(9.0, 9.0, 9.0),
            ),
            weight: 10.0,
        });
        bad.push(PoseEdge {
            i: 0,
            j: 1,
            measurement: CameraPose::identity(),
            weight: -5.0,
        });
        bad.push(PoseEdge {
            i: 1,
            j: 2,
            measurement: CameraPose::identity(),
            weight: f64::NAN,
        });
        // Start from perturbed poses (not gt) to verify invalid weights do not poison total_cost.
        let mut est2 = [
            gt[0],
            CameraPose::new(
                so3_exp(Vector3::new(0.02, -0.03, 0.01)) * gt[1].r,
                gt[1].t + Vector3::new(0.08, -0.05, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.03, 0.02, 0.02)) * gt[2].r,
                gt[2].t + Vector3::new(-0.06, 0.09, -0.04),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.01, 0.04, -0.02)) * gt[3].r,
                gt[3].t + Vector3::new(0.05, 0.06, 0.05),
            ),
        ];
        optimize_pose_graph(&mut est2, &bad, 25);
        for (e, g) in est2.iter().zip(&gt) {
            assert!(
                e.rotation_angle_rad(g) < 1e-6,
                "bad-edge rot_err={}",
                e.rotation_angle_rad(g)
            );
            assert!(
                (e.t - g.t).norm() < 1e-6,
                "bad-edge t_err={}",
                (e.t - g.t).norm()
            );
        }
    }

    #[test]
    fn analytic_pose_graph_jacobians_match_central_finite_diff() {
        let pi = CameraPose::new(
            so3_exp(Vector3::new(0.25, -0.35, 0.12)),
            Vector3::new(1.3, -0.7, 2.1),
        );
        let pj = CameraPose::new(
            so3_exp(Vector3::new(-0.18, 0.42, -0.27)),
            Vector3::new(-0.5, 1.4, 3.2),
        );
        let m = CameraPose::new(
            so3_exp(Vector3::new(0.11, -0.19, 0.31)),
            Vector3::new(0.8, 0.2, -0.4),
        );
        let eval_err = |a: &CameraPose, b: &CameraPose| -> [f64; 6] {
            let pred = b.compose(&a.inverse());
            let ep = m.compose(&pred.inverse());
            let ew = so3_log(&ep.r);
            [ew.x, ew.y, ew.z, ep.t.x, ep.t.y, ep.t.z]
        };
        let (_, ji, jj) = edge_error_and_jacobians(&pi, &pj, &m);
        let eps = 1e-7_f64;
        for c in 0..6 {
            let mut d = [0.0_f64; 6];
            d[c] = eps;
            let dw = Vector3::new(d[0], d[1], d[2]);
            let dt = Vector3::new(d[3], d[4], d[5]);
            let ep_i = eval_err(&CameraPose::new(so3_exp(dw) * pi.r, pi.t + dt), &pj);
            let em_i = eval_err(&CameraPose::new(so3_exp(-dw) * pi.r, pi.t - dt), &pj);
            let ep_j = eval_err(&pi, &CameraPose::new(so3_exp(dw) * pj.r, pj.t + dt));
            let em_j = eval_err(&pi, &CameraPose::new(so3_exp(-dw) * pj.r, pj.t - dt));
            for r in 0..6 {
                let fd_i = (ep_i[r] - em_i[r]) / (2.0 * eps);
                let fd_j = (ep_j[r] - em_j[r]) / (2.0 * eps);
                assert!(
                    (ji[(r, c)] - fd_i).abs() < 1e-8,
                    "Ji({r},{c}) analytic={} fd={fd_i}",
                    ji[(r, c)]
                );
                assert!(
                    (jj[(r, c)] - fd_j).abs() < 1e-8,
                    "Jj({r},{c}) analytic={} fd={fd_j}",
                    jj[(r, c)]
                );
            }
        }
    }
}
