//! Monomorphized Schur-complement Bundle Adjustment over Atlas SSOT solvers.
//!
//! Compile-time solver policy `S: SchurSolver`:
//! - [`DenseCholesky`] — dense symmetric positive-definite Cholesky solve
//! - [`SparseLu`] — **`leto_ops::application::sparse::SparseLuSolver`** (AMD + sparse LU)
//! - [`IterativePcg`] — **`athena_core::Cg`** on **`athena_leto::LetoBackend`**

use athena_core::{
    AbsoluteTolerance, Cg, CgWorkspace, ConvergencePolicy, Identity, RelativeTolerance,
};
use athena_leto::{BorrowedDenseOperator, LetoBackend};
use core::marker::PhantomData;
use leto::{Array1, Array2, FixedMatrix, FixedVector, Vector2, Vector3};
use leto_ops::application::sparse::{CooMatrix, CsrMatrix, SparseLuSolver};
use leto_ops::cholesky_solve;
use theia_core::{CameraModel, CameraPose, Result, RobustLoss, TheiaError, so3_exp};

/// Observation tying `(camera_idx, point_idx)` to measured pixel coordinate `uv`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaObservation {
    /// Camera index in `0..cameras.len()`.
    pub camera_idx: usize,
    /// 3-D point index in `0..points.len()`.
    pub point_idx: usize,
    /// Measured 2-D pixel coordinate.
    pub uv: Vector2<f64>,
}

/// Summary report returned after bundle adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaReport {
    /// Initial RMS reprojection error (pixels).
    pub initial_rms_px: f64,
    /// Final RMS reprojection error (pixels).
    pub final_rms_px: f64,
    /// Number of accepted Levenberg–Marquardt iterations.
    pub iterations: usize,
}

/// Compile-time linear solver strategy for the reduced camera Schur system `S Δc = rhs`.
pub trait SchurSolver: Default {
    /// Solve the symmetric positive-definite reduced system `S x = rhs` (`dim = 6 * n_cams`).
    fn solve_reduced(&self, dim: usize, s_mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>>;
}

/// Dense Cholesky solver (optimal for small `< 50` camera rigs).
#[derive(Clone, Copy, Debug, Default)]
pub struct DenseCholesky;

impl SchurSolver for DenseCholesky {
    fn solve_reduced(&self, dim: usize, s_mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
        if dim == 0 {
            return Some(Vec::new());
        }
        let mat = Array2::from_shape_vec([dim, dim], s_mat.to_vec()).ok()?;
        let b = Array1::from_vec(dim, rhs.to_vec()).ok()?;
        let x = cholesky_solve(&mat.view(), &b.view()).ok()?;
        Some(x.iter().copied().collect())
    }
}

/// Sparse direct solver backed by **`leto_ops::sparse::SparseLuSolver`**.
#[derive(Clone, Copy, Debug, Default)]
pub struct SparseLu;

impl SchurSolver for SparseLu {
    fn solve_reduced(&self, dim: usize, s_mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
        if dim == 0 {
            return Some(Vec::new());
        }
        let mut coo = CooMatrix::<f64>::new(dim, dim);
        for i in 0..dim {
            for j in 0..dim {
                let v = s_mat[i * dim + j];
                if v != 0.0 {
                    coo.push(i, j, v);
                }
            }
        }
        let csr: CsrMatrix<f64> = coo.to_csr();
        let solver = SparseLuSolver::default();
        solver.solve(&csr, rhs).ok()
    }
}

/// Iterative CG solver backed by **`athena_core::Cg`** on **`athena_leto::LetoBackend`**.
#[derive(Clone, Copy, Debug)]
pub struct IterativePcg {
    /// Maximum CG iterations.
    pub max_iterations: usize,
    /// Relative residual tolerance.
    pub rel_tol: f64,
}

impl Default for IterativePcg {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            rel_tol: 1e-10,
        }
    }
}

impl SchurSolver for IterativePcg {
    fn solve_reduced(&self, dim: usize, s_mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
        if dim == 0 {
            return Some(Vec::new());
        }
        // Symmetric Jacobi diagonal scaling so gauge-fixed cameras (1e9) stay well-conditioned.
        let inv_sqrt_d: Vec<f64> = (0..dim)
            .map(|i| {
                let d = s_mat[i * dim + i];
                if d > 1e-18 && d.is_finite() {
                    1.0 / d.sqrt()
                } else {
                    1.0
                }
            })
            .collect();
        let mut scaled = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                scaled[i * dim + j] = inv_sqrt_d[i] * s_mat[i * dim + j] * inv_sqrt_d[j];
            }
        }
        let b_scaled: Vec<f64> = (0..dim).map(|i| inv_sqrt_d[i] * rhs[i]).collect();

        let backend = LetoBackend::<f64>::default();
        let op = BorrowedDenseOperator::new(dim, &scaled).ok()?;
        let b = Array1::from_vec(dim, b_scaled).ok()?;
        let mut x = Array1::from_vec(dim, vec![0.0_f64; dim]).ok()?;
        let mut ws = CgWorkspace::new(&backend, dim).ok()?;
        let policy = ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(1e-14),
            RelativeTolerance::from_ratio(self.rel_tol),
            self.max_iterations,
        )
        .ok()?;
        let _report = Cg::solve_into(&backend, &op, &Identity, &b, &mut x, &mut ws, policy).ok()?;
        Some((0..dim).map(|i| x[i] * inv_sqrt_d[i]).collect())
    }
}

/// Monomorphized Schur-complement Bundle Adjuster over camera model `C`, loss `L`, and solver `S`.
#[derive(Clone, Debug)]
pub struct BundleAdjuster<C, L, S> {
    /// Robust M-estimator loss.
    pub loss: L,
    /// Reduced Schur-complement linear solver strategy.
    pub solver: S,
    /// Maximum Levenberg–Marquardt iterations.
    pub max_iterations: usize,
    /// Fix camera `0` to eliminate the 6-DOF global gauge freedom.
    pub fix_first_camera: bool,
    _cam: PhantomData<C>,
}

impl<C: CameraModel<f64>, L: RobustLoss<f64>, S: SchurSolver> BundleAdjuster<C, L, S> {
    /// Construct a new monomorphized bundle adjuster.
    #[must_use]
    pub fn new(loss: L, solver: S, max_iterations: usize) -> Self {
        Self {
            loss,
            solver,
            max_iterations,
            fix_first_camera: true,
            _cam: PhantomData,
        }
    }

    fn rms_and_cost_multi(
        &self,
        cams: &[C],
        poses: &[CameraPose],
        points: &[Vector3<f64>],
        obs: &[BaObservation],
    ) -> Option<(f64, f64)> {
        if obs.is_empty() || cams.len() != poses.len() {
            return None;
        }
        let mut robust = 0.0_f64;
        let mut sq = 0.0_f64;
        for o in obs {
            if o.camera_idx >= poses.len()
                || o.point_idx >= points.len()
                || !o.uv.x.is_finite()
                || !o.uv.y.is_finite()
            {
                return None;
            }
            let p_cam = poses[o.camera_idx].transform_point(points[o.point_idx]);
            let proj = cams[o.camera_idx].project(p_cam)?;
            let r2 = (o.uv.x - proj.x).powi(2) + (o.uv.y - proj.y).powi(2);
            robust += self.loss.cost(r2);
            sq += r2;
        }
        (robust.is_finite() && sq.is_finite()).then_some((robust, (sq / obs.len() as f64).sqrt()))
    }

    /// Optimize camera poses and 3-D point positions in place with a shared camera model `cam`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if points lie behind cameras or indices are invalid.
    pub fn optimize(
        &self,
        cam: &C,
        poses: &mut [CameraPose],
        points: &mut [Vector3<f64>],
        obs: &[BaObservation],
    ) -> Result<BaReport> {
        let cams = vec![*cam; poses.len()];
        self.optimize_multi_camera(&cams, poses, points, obs)
    }

    /// Optimize camera poses and 3-D point positions with a shared camera model while keeping
    /// cameras marked `true` in `fixed_cameras` pinned (eliminating scale and gauge drift on
    /// metric anchor rigs).
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if points lie behind cameras or slice lengths mismatch.
    pub fn optimize_with_fixed_cameras(
        &self,
        cam: &C,
        poses: &mut [CameraPose],
        points: &mut [Vector3<f64>],
        obs: &[BaObservation],
        fixed_cameras: &[bool],
    ) -> Result<BaReport> {
        let cams = vec![*cam; poses.len()];
        self.optimize_multi_camera_with_fixed_cameras(&cams, poses, points, obs, fixed_cameras)
    }

    /// Optimize camera poses and 3-D point positions in place with per-camera intrinsics `cams`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if points lie behind cameras or indices are invalid.
    pub fn optimize_multi_camera(
        &self,
        cams: &[C],
        poses: &mut [CameraPose],
        points: &mut [Vector3<f64>],
        obs: &[BaObservation],
    ) -> Result<BaReport> {
        let mut fixed = vec![false; poses.len()];
        if self.fix_first_camera && !fixed.is_empty() {
            fixed[0] = true;
        }
        self.optimize_multi_camera_with_fixed_cameras(cams, poses, points, obs, &fixed)
    }

    /// Optimize camera poses and 3-D point positions with per-camera intrinsics while holding
    /// cameras marked `true` in `fixed_cameras` exactly fixed.
    ///
    /// Fixed camera observations still constrain 3-D point positions (`V`, `g_p`), locking both
    /// the 6-DOF world frame and metric scale when two or more calibrated anchors are pinned.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if points lie behind cameras or indices are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn optimize_multi_camera_with_fixed_cameras(
        &self,
        cams: &[C],
        poses: &mut [CameraPose],
        points: &mut [Vector3<f64>],
        obs: &[BaObservation],
        fixed_cameras: &[bool],
    ) -> Result<BaReport> {
        let n_cams = poses.len();
        let n_pts = points.len();
        if cams.len() != n_cams || fixed_cameras.len() != n_cams {
            return Err(TheiaError::Numerical("camera/pose/fixed length mismatch"));
        }
        let (mut cur_cost, initial_rms_px) = self
            .rms_and_cost_multi(cams, poses, points, obs)
            .ok_or(TheiaError::Numerical("initial BA projection failed"))?;
        let mut cur_rms = initial_rms_px;
        let mut lambda = 1e-3_f64;
        let cam_dim = n_cams
            .checked_mul(6)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
        let u_len = cam_dim
            .checked_mul(cam_dim)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
        let mut accepted = 0usize;

        // Precompute flat CSR-indexed W-block capacity once before the LM loop (zero per-iter heap allocs).
        let mut w_counts = vec![0usize; n_pts];
        for o in obs {
            if !fixed_cameras[o.camera_idx] {
                w_counts[o.point_idx] += 1;
            }
        }
        let mut w_offsets = vec![0usize; n_pts + 1];
        for i in 0..n_pts {
            w_offsets[i + 1] = w_offsets[i] + w_counts[i];
        }
        let mut w_entries = Vec::new();
        w_entries
            .try_reserve_exact(w_offsets[n_pts])
            .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
        w_entries.resize(
            w_offsets[n_pts],
            (0usize, FixedMatrix::<f64, 6, 3>::zeros()),
        );
        let mut w_len = vec![0usize; n_pts];

        let mut u = Vec::new();
        u.try_reserve_exact(u_len)
            .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
        u.resize(u_len, 0.0_f64);
        let mut s_mat = Vec::new();
        s_mat
            .try_reserve_exact(u_len)
            .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
        s_mat.resize(u_len, 0.0_f64);
        let mut g_c = vec![0.0_f64; cam_dim];
        let mut rhs = vec![0.0_f64; cam_dim];
        let mut v = vec![FixedMatrix::<f64, 3, 3>::zeros(); n_pts];
        let mut g_p = vec![FixedVector::<f64, 3>::zeros(); n_pts];
        let mut v_inv = vec![FixedMatrix::<f64, 3, 3>::zeros(); n_pts];
        let mut cand_poses = poses.to_vec();
        let mut cand_pts = points.to_vec();

        for _ in 0..self.max_iterations {
            u.fill(0.0);
            g_c.fill(0.0);
            v.fill(FixedMatrix::<f64, 3, 3>::zeros());
            g_p.fill(FixedVector::<f64, 3>::zeros());
            w_len.fill(0);

            for o in obs {
                let pose = poses[o.camera_idx];
                let cam = &cams[o.camera_idx];
                let pw = points[o.point_idx];
                let p_rot = pose.r * pw;
                let q = p_rot + pose.t;
                let proj = cam
                    .project(q)
                    .ok_or(TheiaError::Numerical("point behind camera"))?;
                let (jp, _) = cam
                    .project_jacobian(q)
                    .ok_or(TheiaError::Numerical("jacobian failed"))?;
                let r = FixedVector::new([o.uv.x - proj.x, o.uv.y - proj.y]);
                let wt = self.loss.weight(r.norm_squared());
                let j_pt = jp * pose.r;
                let jt_p = j_pt.transpose();
                v[o.point_idx] += (jt_p * j_pt) * wt;
                g_p[o.point_idx] += jt_p * (r * wt);
                if fixed_cameras[o.camera_idx] {
                    continue;
                }
                let neg_jp_px = -(jp * FixedMatrix::cross_matrix(p_rot));
                let mut j_cam = FixedMatrix::<f64, 2, 6>::zeros();
                for row in 0..2 {
                    for col in 0..3 {
                        j_cam[(row, col)] = neg_jp_px[(row, col)];
                        j_cam[(row, col + 3)] = jp[(row, col)];
                    }
                }
                let jt_c = j_cam.transpose();
                let u_blk = (jt_c * j_cam) * wt;
                let c_off = o.camera_idx * 6;
                for a in 0..6 {
                    for b in 0..6 {
                        u[(c_off + a) * cam_dim + (c_off + b)] += u_blk[(a, b)];
                    }
                }
                let gc_blk = jt_c * (r * wt);
                for a in 0..6 {
                    g_c[c_off + a] += gc_blk[a];
                }
                let w_blk = (jt_c * j_pt) * wt;
                let p_idx = o.point_idx;
                let start = w_offsets[p_idx];
                let len = w_len[p_idx];
                if let Some((_, existing)) = w_entries[start..start + len]
                    .iter_mut()
                    .find(|(ci, _)| *ci == o.camera_idx)
                {
                    *existing += w_blk;
                } else {
                    w_entries[start + len] = (o.camera_idx, w_blk);
                    w_len[p_idx] = len + 1;
                }
            }

            // Apply LM damping on free cameras and identity decoupling on fixed cameras.
            for (ci, &is_fixed) in fixed_cameras.iter().enumerate() {
                if is_fixed {
                    for a in 0..6 {
                        let idx = ci * 6 + a;
                        u[idx * cam_dim + idx] = 1.0;
                        g_c[idx] = 0.0;
                    }
                } else {
                    for a in 0..6 {
                        let idx = ci * 6 + a;
                        u[idx * cam_dim + idx] += lambda * (u[idx * cam_dim + idx].abs() + 1.0);
                    }
                }
            }

            // Form symmetric Schur complement S = U - W V^{-1} W^T (upper triangle + mirror) and rhs.
            s_mat.copy_from_slice(&u);
            rhs.copy_from_slice(&g_c);
            v_inv.fill(FixedMatrix::<f64, 3, 3>::zeros());
            for p_idx in 0..n_pts {
                let len_p = w_len[p_idx];
                if len_p == 0 {
                    continue;
                }
                let mut vp = v[p_idx];
                for i in 0..3 {
                    vp[(i, i)] += lambda * (vp[(i, i)].abs() + 1.0);
                }
                let Some(vi) = vp.try_inverse() else {
                    continue;
                };
                v_inv[p_idx] = vi;
                let vig = vi * g_p[p_idx];
                let slice = &w_entries[w_offsets[p_idx]..w_offsets[p_idx] + len_p];
                for (ii, &(ci, wi)) in slice.iter().enumerate() {
                    let wi_vi = wi * vi;
                    let r_upd = wi * vig;
                    for a in 0..6 {
                        rhs[ci * 6 + a] -= r_upd[a];
                    }
                    for &(cj, wj) in &slice[ii..] {
                        let s_blk = wi_vi * wj.transpose();
                        if ci == cj {
                            for a in 0..6 {
                                for b in 0..6 {
                                    s_mat[(ci * 6 + a) * cam_dim + (cj * 6 + b)] -= s_blk[(a, b)];
                                }
                            }
                        } else {
                            for a in 0..6 {
                                for b in 0..6 {
                                    let val = s_blk[(a, b)];
                                    s_mat[(ci * 6 + a) * cam_dim + (cj * 6 + b)] -= val;
                                    s_mat[(cj * 6 + b) * cam_dim + (ci * 6 + a)] -= val;
                                }
                            }
                        }
                    }
                }
            }

            let Some(dc) = self
                .solver
                .solve_reduced(cam_dim, &s_mat, &rhs)
                .filter(|v| v.iter().all(|x| x.is_finite()))
            else {
                lambda = (lambda * 10.0).min(1e9);
                continue;
            };
            cand_poses.copy_from_slice(poses);
            for (ci, p) in cand_poses.iter_mut().enumerate() {
                if fixed_cameras[ci] {
                    continue;
                }
                let off = ci * 6;
                *p = CameraPose::new(
                    so3_exp(Vector3::new(dc[off], dc[off + 1], dc[off + 2])) * p.r,
                    p.t + Vector3::new(dc[off + 3], dc[off + 4], dc[off + 5]),
                );
            }
            cand_pts.copy_from_slice(points);
            let mut dp_sq = 0.0_f64;
            for (p_idx, pt) in cand_pts.iter_mut().enumerate() {
                let mut sum = g_p[p_idx];
                let start = w_offsets[p_idx];
                for &(ci, wi) in &w_entries[start..start + w_len[p_idx]] {
                    let off = ci * 6;
                    let dcv = FixedVector::new([
                        dc[off],
                        dc[off + 1],
                        dc[off + 2],
                        dc[off + 3],
                        dc[off + 4],
                        dc[off + 5],
                    ]);
                    sum -= wi.transpose() * dcv;
                }
                let dp = v_inv[p_idx] * sum;
                dp_sq += dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
                *pt += Vector3::new(dp[0], dp[1], dp[2]);
            }
            if let Some((new_cost, new_rms)) =
                self.rms_and_cost_multi(cams, &cand_poses, &cand_pts, obs)
                && new_cost < cur_cost
            {
                poses.copy_from_slice(&cand_poses);
                points.copy_from_slice(&cand_pts);
                cur_cost = new_cost;
                cur_rms = new_rms;
                lambda = (lambda * 0.3).max(1e-10);
                accepted += 1;
                let dc_sq: f64 = dc.iter().map(|v| v * v).sum();
                if (dc_sq + dp_sq).sqrt() < 1e-8 {
                    break;
                }
            } else {
                lambda = (lambda * 5.0).min(1e9);
            }
        }
        Ok(BaReport {
            initial_rms_px,
            final_rms_px: cur_rms,
            iterations: accepted,
        })
    }

    /// Jointly optimize camera poses, 3-D points, and shared camera intrinsics `cam` (all
    /// `C::NUM_PARAMS` parameters) using analytic [`CameraModel::project_jacobian`] derivatives
    /// and a single reduced Schur complement of dimension `n_cams * 6 + C::NUM_PARAMS`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on invalid lengths, allocation overflow, or projection failure.
    pub fn optimize_shared_intrinsics(
        &self,
        cam: &mut C,
        poses: &mut [CameraPose],
        points: &mut [Vector3<f64>],
        obs: &[BaObservation],
        fixed_cameras: &[bool],
    ) -> Result<BaReport> {
        let mask = [true; 9];
        self.optimize_shared_intrinsics_masked(
            cam,
            poses,
            points,
            obs,
            fixed_cameras,
            &mask[..C::NUM_PARAMS],
        )
    }

    /// Jointly optimize camera poses, 3-D points, and the subset of shared camera intrinsics
    /// marked `true` in `optimize_param` (length `C::NUM_PARAMS`), enabling e.g. `(f, k1)`
    /// self-calibration while holding principal point `(cx, cy)` fixed.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on invalid lengths, allocation overflow, or projection failure.
    #[allow(clippy::too_many_lines)]
    pub fn optimize_shared_intrinsics_masked(
        &self,
        cam: &mut C,
        poses: &mut [CameraPose],
        points: &mut [Vector3<f64>],
        obs: &[BaObservation],
        fixed_cameras: &[bool],
        optimize_param: &[bool],
    ) -> Result<BaReport> {
        let n_cams = poses.len();
        let n_pts = points.len();
        let n_p = C::NUM_PARAMS;
        if fixed_cameras.len() != n_cams || optimize_param.len() != n_p || n_p > 9 {
            return Err(TheiaError::Numerical(
                "BA intrinsic/pose/fixed length mismatch",
            ));
        }
        let cost_and_rms =
            |c_model: &C, ps: &[CameraPose], xs: &[Vector3<f64>]| -> Option<(f64, f64)> {
                if obs.is_empty() {
                    return None;
                }
                let mut robust = 0.0_f64;
                let mut sq = 0.0_f64;
                for o in obs {
                    if o.camera_idx >= ps.len()
                        || o.point_idx >= xs.len()
                        || !o.uv.x.is_finite()
                        || !o.uv.y.is_finite()
                    {
                        return None;
                    }
                    let p_cam = ps[o.camera_idx].transform_point(xs[o.point_idx]);
                    let proj = c_model.project(p_cam)?;
                    let r2 = (o.uv.x - proj.x).powi(2) + (o.uv.y - proj.y).powi(2);
                    robust += self.loss.cost(r2);
                    sq += r2;
                }
                (robust.is_finite() && sq.is_finite())
                    .then_some((robust, (sq / obs.len() as f64).sqrt()))
            };

        let (mut cur_cost, initial_rms_px) = cost_and_rms(cam, poses, points)
            .ok_or(TheiaError::Numerical("initial BA projection failed"))?;
        let mut cur_rms = initial_rms_px;
        let mut lambda = 1e-3_f64;
        let intr_off = n_cams
            .checked_mul(6)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
        let cam_dim = intr_off
            .checked_add(n_p)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
        let u_len = cam_dim
            .checked_mul(cam_dim)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
        let mut accepted = 0usize;

        let mut w_counts = vec![0usize; n_pts];
        for o in obs {
            if !fixed_cameras[o.camera_idx] {
                w_counts[o.point_idx] += 1;
            }
        }
        let mut w_offsets = vec![0usize; n_pts + 1];
        for i in 0..n_pts {
            w_offsets[i + 1] = w_offsets[i] + w_counts[i];
        }
        let mut w_entries = Vec::new();
        w_entries
            .try_reserve_exact(w_offsets[n_pts])
            .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
        w_entries.resize(
            w_offsets[n_pts],
            (0usize, FixedMatrix::<f64, 6, 3>::zeros()),
        );
        let mut w_len = vec![0usize; n_pts];
        let mut w_intr = vec![[0.0_f64; 27]; n_pts];

        let mut u = Vec::new();
        u.try_reserve_exact(u_len)
            .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
        u.resize(u_len, 0.0_f64);
        let mut s_mat = Vec::new();
        s_mat
            .try_reserve_exact(u_len)
            .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
        s_mat.resize(u_len, 0.0_f64);
        let mut g_c = vec![0.0_f64; cam_dim];
        let mut rhs = vec![0.0_f64; cam_dim];
        let mut v = vec![FixedMatrix::<f64, 3, 3>::zeros(); n_pts];
        let mut g_p = vec![FixedVector::<f64, 3>::zeros(); n_pts];
        let mut v_inv = vec![FixedMatrix::<f64, 3, 3>::zeros(); n_pts];
        let mut cand_poses = poses.to_vec();
        let mut cand_pts = points.to_vec();
        let mut cur_params = [0.0_f64; 9];
        let mut cand_params = [0.0_f64; 9];

        for _ in 0..self.max_iterations {
            u.fill(0.0);
            g_c.fill(0.0);
            v.fill(FixedMatrix::<f64, 3, 3>::zeros());
            g_p.fill(FixedVector::<f64, 3>::zeros());
            w_len.fill(0);
            w_intr.fill([0.0_f64; 27]);

            for o in obs {
                let pose = poses[o.camera_idx];
                let pw = points[o.point_idx];
                let p_rot = pose.r * pw;
                let q = p_rot + pose.t;
                let proj = cam
                    .project(q)
                    .ok_or(TheiaError::Numerical("point behind camera"))?;
                let (jp, jk_raw) = cam
                    .project_jacobian(q)
                    .ok_or(TheiaError::Numerical("jacobian failed"))?;
                let r = FixedVector::new([o.uv.x - proj.x, o.uv.y - proj.y]);
                let wt = self.loss.weight(r.norm_squared());
                let j_pt = jp * pose.r;
                let jt_p = j_pt.transpose();
                v[o.point_idx] += (jt_p * j_pt) * wt;
                g_p[o.point_idx] += jt_p * (r * wt);

                for a in 0..n_p {
                    if !optimize_param[a] {
                        continue;
                    }
                    let ja0 = jk_raw[a];
                    let ja1 = jk_raw[n_p + a];
                    g_c[intr_off + a] += (ja0 * r[0] + ja1 * r[1]) * wt;
                    for b in a..n_p {
                        if !optimize_param[b] {
                            continue;
                        }
                        let val = (ja0 * jk_raw[b] + ja1 * jk_raw[n_p + b]) * wt;
                        u[(intr_off + a) * cam_dim + (intr_off + b)] += val;
                        if a != b {
                            u[(intr_off + b) * cam_dim + (intr_off + a)] += val;
                        }
                    }
                    let wi = &mut w_intr[o.point_idx];
                    for col in 0..3 {
                        wi[a * 3 + col] += (ja0 * j_pt[(0, col)] + ja1 * j_pt[(1, col)]) * wt;
                    }
                }

                if fixed_cameras[o.camera_idx] {
                    continue;
                }
                let neg_jp_px = -(jp * FixedMatrix::cross_matrix(p_rot));
                let mut j_cam = FixedMatrix::<f64, 2, 6>::zeros();
                for row in 0..2 {
                    for col in 0..3 {
                        j_cam[(row, col)] = neg_jp_px[(row, col)];
                        j_cam[(row, col + 3)] = jp[(row, col)];
                    }
                }
                let jt_c = j_cam.transpose();
                let u_blk = (jt_c * j_cam) * wt;
                let c_off = o.camera_idx * 6;
                for a in 0..6 {
                    for b in 0..6 {
                        u[(c_off + a) * cam_dim + (c_off + b)] += u_blk[(a, b)];
                    }
                }
                for a in 0..6 {
                    for b in 0..n_p {
                        if !optimize_param[b] {
                            continue;
                        }
                        let val =
                            (j_cam[(0, a)] * jk_raw[b] + j_cam[(1, a)] * jk_raw[n_p + b]) * wt;
                        u[(c_off + a) * cam_dim + (intr_off + b)] += val;
                        u[(intr_off + b) * cam_dim + (c_off + a)] += val;
                    }
                }
                let gc_blk = jt_c * (r * wt);
                for a in 0..6 {
                    g_c[c_off + a] += gc_blk[a];
                }
                let w_blk = (jt_c * j_pt) * wt;
                let p_idx = o.point_idx;
                let start = w_offsets[p_idx];
                let len = w_len[p_idx];
                if let Some((_, existing)) = w_entries[start..start + len]
                    .iter_mut()
                    .find(|(ci, _)| *ci == o.camera_idx)
                {
                    *existing += w_blk;
                } else {
                    w_entries[start + len] = (o.camera_idx, w_blk);
                    w_len[p_idx] = len + 1;
                }
            }

            for (ci, &is_fixed) in fixed_cameras.iter().enumerate() {
                if is_fixed {
                    for a in 0..6 {
                        let idx = ci * 6 + a;
                        u[idx * cam_dim + idx] = 1.0;
                        g_c[idx] = 0.0;
                    }
                } else {
                    for a in 0..6 {
                        let idx = ci * 6 + a;
                        u[idx * cam_dim + idx] += lambda * (u[idx * cam_dim + idx].abs() + 1.0);
                    }
                }
            }
            for (a, &opt) in optimize_param.iter().enumerate() {
                let idx = intr_off + a;
                if opt {
                    u[idx * cam_dim + idx] += lambda * (u[idx * cam_dim + idx].abs() + 1.0);
                } else {
                    u[idx * cam_dim + idx] = 1.0;
                    g_c[idx] = 0.0;
                }
            }

            s_mat.copy_from_slice(&u);
            rhs.copy_from_slice(&g_c);
            v_inv.fill(FixedMatrix::<f64, 3, 3>::zeros());
            for p_idx in 0..n_pts {
                let mut vp = v[p_idx];
                for i in 0..3 {
                    vp[(i, i)] += lambda * (vp[(i, i)].abs() + 1.0);
                }
                let Some(vi) = vp.try_inverse() else {
                    continue;
                };
                v_inv[p_idx] = vi;
                let vig = vi * g_p[p_idx];
                let wi_k = &w_intr[p_idx];
                let mut wk_vi = [0.0_f64; 27];
                for a in 0..n_p {
                    if !optimize_param[a] {
                        continue;
                    }
                    let (w0, w1, w2) = (wi_k[a * 3], wi_k[a * 3 + 1], wi_k[a * 3 + 2]);
                    rhs[intr_off + a] -= w0 * vig[0] + w1 * vig[1] + w2 * vig[2];
                    for col in 0..3 {
                        wk_vi[a * 3 + col] =
                            w0 * vi[(0, col)] + w1 * vi[(1, col)] + w2 * vi[(2, col)];
                    }
                }
                for a in 0..n_p {
                    if !optimize_param[a] {
                        continue;
                    }
                    for b in a..n_p {
                        if !optimize_param[b] {
                            continue;
                        }
                        let val = wk_vi[a * 3] * wi_k[b * 3]
                            + wk_vi[a * 3 + 1] * wi_k[b * 3 + 1]
                            + wk_vi[a * 3 + 2] * wi_k[b * 3 + 2];
                        s_mat[(intr_off + a) * cam_dim + (intr_off + b)] -= val;
                        if a != b {
                            s_mat[(intr_off + b) * cam_dim + (intr_off + a)] -= val;
                        }
                    }
                }

                let len_p = w_len[p_idx];
                let slice = &w_entries[w_offsets[p_idx]..w_offsets[p_idx] + len_p];
                for (ii, &(ci, wi)) in slice.iter().enumerate() {
                    let wi_vi = wi * vi;
                    let r_upd = wi * vig;
                    for a in 0..6 {
                        rhs[ci * 6 + a] -= r_upd[a];
                    }
                    for a in 0..6 {
                        for b in 0..n_p {
                            if !optimize_param[b] {
                                continue;
                            }
                            let val = wi_vi[(a, 0)] * wi_k[b * 3]
                                + wi_vi[(a, 1)] * wi_k[b * 3 + 1]
                                + wi_vi[(a, 2)] * wi_k[b * 3 + 2];
                            s_mat[(ci * 6 + a) * cam_dim + (intr_off + b)] -= val;
                            s_mat[(intr_off + b) * cam_dim + (ci * 6 + a)] -= val;
                        }
                    }
                    for &(cj, wj) in &slice[ii..] {
                        let s_blk = wi_vi * wj.transpose();
                        if ci == cj {
                            for a in 0..6 {
                                for b in 0..6 {
                                    s_mat[(ci * 6 + a) * cam_dim + (cj * 6 + b)] -= s_blk[(a, b)];
                                }
                            }
                        } else {
                            for a in 0..6 {
                                for b in 0..6 {
                                    let val = s_blk[(a, b)];
                                    s_mat[(ci * 6 + a) * cam_dim + (cj * 6 + b)] -= val;
                                    s_mat[(cj * 6 + b) * cam_dim + (ci * 6 + a)] -= val;
                                }
                            }
                        }
                    }
                }
            }

            let Some(dc) = self
                .solver
                .solve_reduced(cam_dim, &s_mat, &rhs)
                .filter(|v| v.iter().all(|x| x.is_finite()))
            else {
                lambda = (lambda * 10.0).min(1e9);
                continue;
            };

            cam.write_params(&mut cur_params[..n_p]);
            for a in 0..n_p {
                cand_params[a] = if optimize_param[a] {
                    cur_params[a] + dc[intr_off + a]
                } else {
                    cur_params[a]
                };
            }
            let Ok(cand_cam) = cam.with_params(&cand_params[..n_p]) else {
                lambda = (lambda * 10.0).min(1e9);
                continue;
            };

            cand_poses.copy_from_slice(poses);
            for (ci, p) in cand_poses.iter_mut().enumerate() {
                if fixed_cameras[ci] {
                    continue;
                }
                let off = ci * 6;
                *p = CameraPose::new(
                    so3_exp(Vector3::new(dc[off], dc[off + 1], dc[off + 2])) * p.r,
                    p.t + Vector3::new(dc[off + 3], dc[off + 4], dc[off + 5]),
                );
            }
            cand_pts.copy_from_slice(points);
            let mut dp_sq = 0.0_f64;
            for (p_idx, pt) in cand_pts.iter_mut().enumerate() {
                let mut sum = g_p[p_idx];
                let start = w_offsets[p_idx];
                for &(ci, wi) in &w_entries[start..start + w_len[p_idx]] {
                    let off = ci * 6;
                    let dcv = FixedVector::new([
                        dc[off],
                        dc[off + 1],
                        dc[off + 2],
                        dc[off + 3],
                        dc[off + 4],
                        dc[off + 5],
                    ]);
                    sum -= wi.transpose() * dcv;
                }
                let wi_k = &w_intr[p_idx];
                for a in 0..n_p {
                    if !optimize_param[a] {
                        continue;
                    }
                    let dk = dc[intr_off + a];
                    sum[0] -= wi_k[a * 3] * dk;
                    sum[1] -= wi_k[a * 3 + 1] * dk;
                    sum[2] -= wi_k[a * 3 + 2] * dk;
                }
                let dp = v_inv[p_idx] * sum;
                dp_sq += dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
                *pt += Vector3::new(dp[0], dp[1], dp[2]);
            }
            if let Some((new_cost, new_rms)) = cost_and_rms(&cand_cam, &cand_poses, &cand_pts)
                && new_cost < cur_cost
            {
                *cam = cand_cam;
                poses.copy_from_slice(&cand_poses);
                points.copy_from_slice(&cand_pts);
                cur_cost = new_cost;
                cur_rms = new_rms;
                lambda = (lambda * 0.3).max(1e-10);
                accepted += 1;
                let dc_sq: f64 = dc.iter().map(|v| v * v).sum();
                if (dc_sq + dp_sq).sqrt() < 1e-8 {
                    break;
                }
            } else {
                lambda = (lambda * 5.0).min(1e9);
            }
        }
        Ok(BaReport {
            initial_rms_px,
            final_rms_px: cur_rms,
            iterations: accepted,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{HuberLoss, SimpleRadial};

    #[test]
    fn all_three_monomorphized_schur_solvers_converge_identically() {
        let cam = SimpleRadial::try_new(800.0, 320.0, 240.0, -0.05).unwrap();
        let gt_poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.02, -0.15, 0.01)),
                Vector3::new(-0.8, 0.05, 0.1),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.03, 0.12, -0.02)),
                Vector3::new(0.7, -0.04, 0.15),
            ),
        ];
        let gt_pts = [
            Vector3::new(-1.0, -0.8, 4.0),
            Vector3::new(1.0, -0.7, 4.5),
            Vector3::new(-0.8, 0.9, 5.0),
            Vector3::new(0.9, 0.8, 4.2),
            Vector3::new(0.0, 0.1, 3.8),
            Vector3::new(0.3, -0.4, 5.5),
            Vector3::new(-0.4, 0.2, 4.7),
            Vector3::new(0.5, 0.3, 4.1),
        ];
        let mut obs = Vec::new();
        for (ci, p) in gt_poses.iter().enumerate() {
            for (pi, &pt) in gt_pts.iter().enumerate() {
                let uv = cam.project(p.transform_point(pt)).unwrap();
                obs.push(BaObservation {
                    camera_idx: ci,
                    point_idx: pi,
                    uv: Vector2::new(uv.x, uv.y),
                });
            }
        }
        let noisy_poses = [
            gt_poses[0],
            CameraPose::new(
                so3_exp(Vector3::new(0.01, -0.01, 0.01)) * gt_poses[1].r,
                gt_poses[1].t + Vector3::new(0.05, -0.04, 0.03),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.01, 0.01, 0.0)) * gt_poses[2].r,
                gt_poses[2].t + Vector3::new(-0.04, 0.03, -0.02),
            ),
        ];
        let noisy_pts: Vec<_> = gt_pts
            .iter()
            .enumerate()
            .map(|(i, &p)| p + Vector3::new(0.03 * (i as f64).sin(), 0.03 * (i as f64).cos(), 0.02))
            .collect();

        let run = |res: Result<BaReport>| {
            let rep = res.unwrap();
            assert!(rep.initial_rms_px > 2.0);
            assert!(rep.final_rms_px < 1e-4, "final_rms={}", rep.final_rms_px);
        };

        let mut p1 = noisy_poses;
        let mut x1 = noisy_pts.clone();
        run(
            BundleAdjuster::new(HuberLoss { delta: 2.0 }, DenseCholesky, 20)
                .optimize(&cam, &mut p1, &mut x1, &obs),
        );

        let mut p2 = noisy_poses;
        let mut x2 = noisy_pts.clone();
        run(BundleAdjuster::new(HuberLoss { delta: 2.0 }, SparseLu, 20)
            .optimize(&cam, &mut p2, &mut x2, &obs));

        let mut p3 = noisy_poses;
        let mut x3 = noisy_pts;
        run(
            BundleAdjuster::new(HuberLoss { delta: 2.0 }, IterativePcg::default(), 20)
                .optimize(&cam, &mut p3, &mut x3, &obs),
        );

        // Non-finite observation uv must fail loudly instead of returning Ok(NaN).
        let mut bad_obs = obs.clone();
        bad_obs[0].uv = Vector2::new(f64::NAN, 0.0);
        assert!(
            BundleAdjuster::new(HuberLoss { delta: 2.0 }, DenseCholesky, 5)
                .optimize(&cam, &mut p1, &mut x1, &bad_obs)
                .is_err()
        );

        // Pinning multiple metric anchor cameras keeps them exact and recovers free camera + metric scale.
        let mut p_fixed = [gt_poses[0], gt_poses[1], noisy_poses[2]];
        let mut x_fixed: Vec<_> = gt_pts.iter().map(|&p| p * 1.15).collect(); // 15% scale perturbation
        let rep = BundleAdjuster::new(HuberLoss { delta: 2.0 }, DenseCholesky, 25)
            .optimize_with_fixed_cameras(
                &cam,
                &mut p_fixed,
                &mut x_fixed,
                &obs,
                &[true, true, false],
            )
            .unwrap();
        assert!(
            rep.final_rms_px < 1e-4,
            "fixed BA final_rms={}",
            rep.final_rms_px
        );
        assert_eq!(p_fixed[0].t, gt_poses[0].t);
        assert_eq!(p_fixed[1].t, gt_poses[1].t);
        assert!(
            (p_fixed[2].t - gt_poses[2].t).norm() < 1e-3,
            "free camera drifted from metric scale: {:?}",
            p_fixed[2].t - gt_poses[2].t
        );
    }

    #[test]
    fn joint_intrinsic_ba_self_calibrates_simple_radial_and_brown_conrady() {
        use theia_core::BrownConrady;
        let gt_cam = SimpleRadial::try_new(1200.0, 640.0, 480.0, -0.08).unwrap();
        let mut poses = vec![
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.04, -0.25, 0.02)),
                Vector3::new(1.1, -0.1, 0.2),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.05, 0.22, -0.03)),
                Vector3::new(-1.0, 0.12, 0.15),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.18, 0.05, 0.01)),
                Vector3::new(0.1, -0.8, 0.3),
            ),
        ];
        let mut pts = Vec::new();
        for ix in -2_i32..=2 {
            for iy in -2_i32..=2 {
                let z = 4.2 + 0.55 * f64::from((ix * 3 + iy * 7).rem_euclid(5));
                pts.push(Vector3::new(f64::from(ix) * 0.65, f64::from(iy) * 0.55, z));
            }
        }
        let mut obs = Vec::new();
        for (ci, p) in poses.iter().enumerate() {
            for (pi, &x) in pts.iter().enumerate() {
                if let Some(uv) = gt_cam.project(p.transform_point(x)) {
                    obs.push(BaObservation {
                        camera_idx: ci,
                        point_idx: pi,
                        uv: Vector2::new(uv.x, uv.y),
                    });
                }
            }
        }
        let mut est_cam = SimpleRadial::try_new(1080.0, 640.0, 480.0, 0.0).unwrap();
        let fixed = [true, false, false, false];
        let mask = [true, false, false, true];
        let rep = BundleAdjuster::new(HuberLoss { delta: 5.0 }, DenseCholesky, 30)
            .optimize_shared_intrinsics_masked(
                &mut est_cam,
                &mut poses,
                &mut pts,
                &obs,
                &fixed,
                &mask,
            )
            .unwrap();
        assert!(rep.final_rms_px < 0.05, "rms={}", rep.final_rms_px);
        assert!(
            (est_cam.f - 1200.0).abs() < 2.0,
            "expected f~1200, got {}",
            est_cam.f
        );
        assert!(
            (est_cam.k1 - (-0.08)).abs() < 0.01,
            "expected k1~-0.08, got {}",
            est_cam.k1
        );

        let gt_bc =
            BrownConrady::try_new(950.0, 955.0, 512.0, 384.0, -0.06, 0.02, 0.0, 0.0, 0.0).unwrap();
        let mut bc_obs = Vec::new();
        for (ci, p) in poses.iter().enumerate() {
            for (pi, &x) in pts.iter().enumerate() {
                if let Some(uv) = gt_bc.project(p.transform_point(x)) {
                    bc_obs.push(BaObservation {
                        camera_idx: ci,
                        point_idx: pi,
                        uv: Vector2::new(uv.x, uv.y),
                    });
                }
            }
        }
        let mut est_bc =
            BrownConrady::try_new(880.0, 890.0, 512.0, 384.0, 0.0, 0.0, 0.0, 0.0, 0.0).unwrap();
        let bc_mask = [true, true, false, false, true, true, false, false, false];
        let bc_rep = BundleAdjuster::new(HuberLoss { delta: 5.0 }, SparseLu, 30)
            .optimize_shared_intrinsics_masked(
                &mut est_bc,
                &mut poses,
                &mut pts,
                &bc_obs,
                &fixed,
                &bc_mask,
            )
            .unwrap();
        assert!(bc_rep.final_rms_px < 0.1, "bc rms={}", bc_rep.final_rms_px);
    }
}
