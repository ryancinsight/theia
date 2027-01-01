//! Minimal `SE(3)` pose-graph loop-closure optimization over `theia_core::so3_exp/log`.

use crate::ba::{DenseCholesky, SchurSolver};
use leto::{FixedMatrix, Vector3};
use theia_core::{CameraPose, so3_exp, so3_log};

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

/// Optimize an `SE(3)` pose graph with node `0` anchored using damped Levenberg–Marquardt updates
/// and full rotation–translation coupling Jacobians.
#[allow(clippy::too_many_lines)]
pub fn optimize_pose_graph(poses: &mut [CameraPose], edges: &[PoseEdge], max_iter: usize) {
    let n = poses.len();
    if n <= 1 || edges.is_empty() {
        return;
    }
    let dim = n * 6;
    let solver = DenseCholesky;
    let edge_error = |ps: &[CameraPose], e: &PoseEdge| -> [f64; 6] {
        // pred = T_j * T_i^{-1}, err_pose = M * pred^{-1} = M * T_i * T_j^{-1}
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
    for _ in 0..max_iter {
        let mut h = vec![0.0_f64; dim * dim];
        let mut g = vec![0.0_f64; dim];
        for e in edges {
            if e.i == e.j || e.i >= n || e.j >= n || !(e.weight > 0.0 && e.weight.is_finite()) {
                continue;
            }
            let err = edge_error(poses, e);
            // Finite-difference residual Jacobians under left SE(3) update:
            //   R' = exp(dw) * R, t' = t + dt
            // Captures exact rotation-translation coupling terms across arbitrary baselines.
            let eps = 1e-6_f64;
            let mut j_i = FixedMatrix::<f64, 6, 6>::zeros();
            let mut j_j = FixedMatrix::<f64, 6, 6>::zeros();
            for c in 0..6 {
                let mut d = [0.0_f64; 6];
                d[c] = eps;
                let dw = Vector3::new(d[0], d[1], d[2]);
                let dt = Vector3::new(d[3], d[4], d[5]);
                let r_d = so3_exp(dw);
                let orig_i = poses[e.i];
                let mut tmp = [poses[e.i], poses[e.j]];
                let local_e = PoseEdge {
                    i: 0,
                    j: 1,
                    measurement: e.measurement,
                    weight: e.weight,
                };
                tmp[0] = CameraPose::new(r_d * orig_i.r, orig_i.t + dt);
                let ep_i = edge_error(&tmp, &local_e);
                let orig_j = poses[e.j];
                tmp[0] = orig_i;
                tmp[1] = CameraPose::new(r_d * orig_j.r, orig_j.t + dt);
                let ep_j = edge_error(&tmp, &local_e);
                for r in 0..6 {
                    // Gauss-Newton solves J * dx = -err
                    j_i[(r, c)] = (ep_i[r] - err[r]) / eps;
                    j_j[(r, c)] = (ep_j[r] - err[r]) / eps;
                }
            }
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
        // Anchor node 0 + LM damping.
        for i in 0..dim {
            h[i * dim + i] += lambda * (h[i * dim + i].abs() + 1.0);
        }
        for i in 0..6 {
            h[i * dim + i] += 1e9;
        }
        let Some(dx) = solver.solve_reduced(dim, &h, &g) else {
            lambda = (lambda * 10.0).min(1e9);
            continue;
        };
        let cand: Vec<CameraPose> = poses
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let off = idx * 6;
                CameraPose::new(
                    so3_exp(Vector3::new(dx[off], dx[off + 1], dx[off + 2])) * p.r,
                    p.t + Vector3::new(dx[off + 3], dx[off + 4], dx[off + 5]),
                )
            })
            .collect();
        let new_cost = total_cost(&cand);
        if new_cost < cur_cost {
            poses.copy_from_slice(&cand);
            cur_cost = new_cost;
            lambda = (lambda * 0.3).max(1e-10);
            if dx.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-9 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e9);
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
}
