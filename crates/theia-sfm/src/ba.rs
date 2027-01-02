//! Monomorphized Schur-complement Bundle Adjustment over Atlas SSOT solvers.
//!
//! Compile-time solver policy `S: SchurSolver`:
//! - [`DenseCholesky`] — dense symmetric positive-definite Cholesky solve
//! - [`SparseLu`] — **`leto_ops::application::sparse::SparseLuSolver`** (AMD + sparse LU on direct block-CSR Schur complement)
//! - [`IterativePcg`] — **`athena_core::Cg`** + **`athena_leto::Jacobi`** on **`athena_leto::BorrowedCsrOperator`**

use athena_core::{
    AbsoluteTolerance, Cg, CgWorkspace, ConvergencePolicy, Identity, KrylovBackend, LinearOperator,
    Preconditioner, RelativeTolerance,
};
use athena_leto::{BorrowedDenseOperator, LetoBackend, LetoBackendError};
use core::marker::PhantomData;
use leto::{Array1, Array2, FixedMatrix, FixedVector, Vector2, Vector3};
use leto_ops::application::sparse::{CooMatrix, CsrMatrix, OrderingStrategy, SparseLuSolver};
use leto_ops::{cholesky_solve, spmv_into};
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

/// Soft Gaussian focal-length prior and hard focal/distortion drift guards for shared-intrinsics BA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntrinsicPrior {
    /// Optional anchor focal length in pixels (`None` disables the focal prior and focal bounds).
    pub focal_prior: Option<f64>,
    /// Relative 1-sigma Gaussian uncertainty around `focal_prior` (e.g. `0.35` for ±35%).
    pub focal_sigma_rel: f64,
    /// Hard relative bounds `(min_rel, max_rel)` multiplying `focal_prior`.
    pub focal_bounds_rel: (f64, f64),
    /// Maximum allowed absolute value of distortion parameters (indices after `cy_idx`).
    pub max_radial_k: f64,
}

impl Default for IntrinsicPrior {
    fn default() -> Self {
        Self {
            focal_prior: None,
            focal_sigma_rel: 0.35,
            focal_bounds_rel: (0.5, 2.0),
            max_radial_k: 0.5,
        }
    }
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

/// Opaque reusable scratch workspace owned by [`BundleAdjuster`] across Levenberg–Marquardt iterations.
#[doc(hidden)]
#[derive(Default)]
pub struct SolverScratch {
    pcg: Option<PcgSolveWorkspace>,
}

struct PcgSolveWorkspace {
    dim: usize,
    backend: LetoBackend<f64>,
    cg_ws: CgWorkspace<LetoBackend<f64>>,
    b: Array1<f64>,
    x: Array1<f64>,
    precond: BlockJacobi6x6Preconditioner,
}

impl PcgSolveWorkspace {
    fn new(dim: usize) -> Option<Self> {
        let backend = LetoBackend::<f64>::default();
        let cg_ws = CgWorkspace::new(&backend, dim).ok()?;
        let b = Array1::from_vec(dim, vec![0.0_f64; dim]).ok()?;
        let x = Array1::from_vec(dim, vec![0.0_f64; dim]).ok()?;
        let precond = BlockJacobi6x6Preconditioner {
            blocks6: Vec::with_capacity(dim / 6),
            tail: None,
        };
        Some(Self {
            dim,
            backend,
            cg_ws,
            b,
            x,
            precond,
        })
    }
}

/// Compile-time linear solver strategy for the reduced camera Schur system `S Δc = rhs`.
pub trait SchurSolver: Default {
    /// Whether this solver operates natively on a block-sparse CSR reduced Schur matrix
    /// (`SparseLu`, `IterativePcg`) without materializing a dense `(dim × dim)` buffer.
    const PREFERS_SPARSE: bool = false;

    /// Solve the symmetric positive-definite reduced system `S x = rhs` (`dim = 6 * n_cams`).
    fn solve_reduced(&self, dim: usize, s_mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>>;

    /// Solve the symmetric positive-definite reduced system directly in CSR format.
    ///
    /// Default implementation densifies `csr` and delegates to [`Self::solve_reduced`].
    fn solve_reduced_csr(&self, dim: usize, csr: &CsrMatrix<f64>, rhs: &[f64]) -> Option<Vec<f64>> {
        if dim == 0 {
            return Some(Vec::new());
        }
        let u_len = dim.checked_mul(dim)?;
        let mut dense = vec![0.0_f64; u_len];
        let (vals, cols, row_ptr) = csr.as_parts();
        for row in 0..dim {
            for p in row_ptr[row]..row_ptr[row + 1] {
                dense[row * dim + cols[p]] = vals[p];
            }
        }
        self.solve_reduced(dim, &dense, rhs)
    }

    /// Optional workspace-reusing inexact-Newton CSR solve for iterative Krylov solvers.
    #[doc(hidden)]
    fn solve_reduced_csr_inexact(
        &self,
        dim: usize,
        csr: &CsrMatrix<f64>,
        rhs: &[f64],
        _lm_iter: usize,
        _scratch: &mut SolverScratch,
    ) -> Option<Vec<f64>> {
        self.solve_reduced_csr(dim, csr, rhs)
    }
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
    const PREFERS_SPARSE: bool = true;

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
        self.solve_reduced_csr(dim, &csr, rhs)
    }

    fn solve_reduced_csr(&self, dim: usize, csr: &CsrMatrix<f64>, rhs: &[f64]) -> Option<Vec<f64>> {
        if dim == 0 {
            return Some(Vec::new());
        }
        let solver = SparseLuSolver {
            max_size: dim.max(4_096),
            ordering: OrderingStrategy::AmdApproxMinDegree,
            ..SparseLuSolver::default()
        };
        solver.solve(csr, rhs).ok()
    }
}

/// Iterative PCG solver backed by **`athena_core::Cg`** + **`athena_leto::Jacobi`** on
/// **`athena_leto::BorrowedCsrOperator`** (`O(nnz)` per CG iteration, zero dense matrix copy).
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

/// Zero-copy unscaled CSR linear operator delegating `SpMV` directly to Atlas SSOT
/// `leto_ops::spmv_into` with zero scratch allocations per CG iteration.
struct CsrLinearOperator<'a> {
    csr: &'a CsrMatrix<f64>,
    dim: usize,
}

impl LinearOperator<LetoBackend<f64>> for CsrLinearOperator<'_> {
    #[inline]
    fn dimension(&self) -> usize {
        self.dim
    }

    fn apply(
        &self,
        _backend: &LetoBackend<f64>,
        input: <LetoBackend<f64> as KrylovBackend>::View<'_>,
        mut output: <LetoBackend<f64> as KrylovBackend>::ViewMut<'_>,
    ) -> core::result::Result<(), LetoBackendError> {
        let out_slice = output
            .as_mut_slice()
            .ok_or(LetoBackendError::NonContiguousVector)?;
        spmv_into(self.csr, &input, out_slice)?;
        Ok(())
    }
}

/// Factor an `N×N` symmetric matrix into lower-triangular Cholesky `L` (`L L^T = A`) in place.
/// Falls back to a strictly positive diagonal factor if any pivot is non-positive or non-finite.
fn cholesky_factor_small(a: &mut [f64], n: usize) {
    let mut diag = [0.0_f64; 9];
    for i in 0..n {
        diag[i] = a[i * n + i];
    }
    let mut ok = true;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    ok = false;
                    break;
                }
                a[i * n + j] = sum.sqrt();
            } else {
                let d = a[j * n + j];
                if !d.is_finite() || d <= 1e-18 {
                    ok = false;
                    break;
                }
                a[i * n + j] = sum / d;
            }
        }
        if !ok {
            break;
        }
    }
    if !ok {
        a.fill(0.0);
        for i in 0..n {
            let d = diag[i];
            a[i * n + i] = if d.is_finite() && d > 1e-18 {
                d.sqrt()
            } else {
                1.0
            };
        }
    }
}

#[inline]
fn cholesky_solve_small(l: &[f64], n: usize, r: &[f64], z: &mut [f64]) {
    let mut y = [0.0_f64; 9];
    for i in 0..n {
        let mut s = r[i];
        let row = i * n;
        for k in 0..i {
            s -= l[row + k] * y[k];
        }
        y[i] = s / l[row + i];
    }
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * z[k];
        }
        z[i] = s / l[i * n + i];
    }
}

/// Strictly SPD `6×6` block-Jacobi Cholesky preconditioner for reduced camera Schur complements
/// (plus an optional trailing `rem <= 9` shared-intrinsics block).
///
/// Stores all camera factors in a single contiguous `Vec<[f64; 36]>` (`O(n_cams)` RAM) and solves
/// each block with zero heap allocations inside [`Preconditioner::apply`].
struct BlockJacobi6x6Preconditioner {
    blocks6: Vec<[f64; 36]>,
    tail: Option<(usize, [f64; 81])>,
}

impl BlockJacobi6x6Preconditioner {
    fn from_csr(dim: usize, csr: &CsrMatrix<f64>) -> Self {
        let mut pre = Self {
            blocks6: Vec::with_capacity(dim / 6),
            tail: None,
        };
        pre.update_from_csr(dim, csr);
        pre
    }

    fn update_from_csr(&mut self, dim: usize, csr: &CsrMatrix<f64>) {
        let n_full = dim / 6;
        let rem = dim % 6;
        let (vals, cols, row_ptr) = csr.as_parts();
        self.blocks6.resize(n_full, [0.0_f64; 36]);
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            &mut self.blocks6,
            1,
            |b, blk_slice| {
                let base = b * 6;
                let blk = &mut blk_slice[0];
                let r0_start = row_ptr[base];
                let r0_end = row_ptr[base + 1];
                let r0_cols = &cols[r0_start..r0_end];
                let is_diag_block = row_ptr[base + 6] - row_ptr[base] == 6
                    && (0..6).all(|d| {
                        let s = row_ptr[base + d];
                        row_ptr[base + d + 1] == s + 1 && cols[s] == base + d
                    });
                if is_diag_block {
                    // Pure diagonal 6×6 block (e.g. fixed camera identity block): L = diag(sqrt(D)).
                    blk.fill(0.0);
                    for d in 0..6 {
                        let v = vals[row_ptr[base + d]];
                        blk[d * 6 + d] = if v.is_finite() && v > 1e-18 {
                            v.sqrt()
                        } else {
                            1.0
                        };
                    }
                    return;
                }
                let k0 = r0_cols.partition_point(|&c| c < base);
                let is_aligned_dense6 = k0 + 6 <= r0_cols.len()
                    && r0_cols[k0] == base
                    && r0_cols[k0 + 5] == base + 5
                    && (1..6).all(|d| {
                        let s = row_ptr[base + d];
                        let e = row_ptr[base + d + 1];
                        s + k0 + 6 <= e && cols[s + k0] == base && cols[s + k0 + 5] == base + 5
                    });
                if is_aligned_dense6 {
                    for local_r in 0..6 {
                        let p = row_ptr[base + local_r] + k0;
                        blk[local_r * 6..local_r * 6 + 6].copy_from_slice(&vals[p..p + 6]);
                    }
                } else {
                    blk.fill(0.0);
                    for local_r in 0..6 {
                        let row = base + local_r;
                        for p in row_ptr[row]..row_ptr[row + 1] {
                            let col = cols[p];
                            if col >= base && col < base + 6 {
                                blk[local_r * 6 + (col - base)] = vals[p];
                            }
                        }
                    }
                }
                for i in 0..6 {
                    for j in (i + 1)..6 {
                        let sym = 0.5 * (blk[i * 6 + j] + blk[j * 6 + i]);
                        blk[i * 6 + j] = sym;
                        blk[j * 6 + i] = sym;
                    }
                }
                cholesky_factor_small(blk, 6);
            },
        );
        self.tail = if rem > 0 && rem <= 9 {
            let base = n_full * 6;
            let mut blk = [0.0_f64; 81];
            for local_r in 0..rem {
                let row = base + local_r;
                let r_cols = &cols[row_ptr[row]..row_ptr[row + 1]];
                let k0 = r_cols.partition_point(|&c| c < base);
                for (off, &col) in r_cols[k0..].iter().enumerate() {
                    if col >= base + rem {
                        break;
                    }
                    blk[local_r * rem + (col - base)] = vals[row_ptr[row] + k0 + off];
                }
            }
            for i in 0..rem {
                for j in (i + 1)..rem {
                    let sym = 0.5 * (blk[i * rem + j] + blk[j * rem + i]);
                    blk[i * rem + j] = sym;
                    blk[j * rem + i] = sym;
                }
            }
            cholesky_factor_small(&mut blk[..rem * rem], rem);
            Some((rem, blk))
        } else {
            None
        };
    }
}

impl Preconditioner<LetoBackend<f64>> for BlockJacobi6x6Preconditioner {
    fn apply(
        &self,
        _backend: &LetoBackend<f64>,
        residual: <LetoBackend<f64> as KrylovBackend>::View<'_>,
        mut output: <LetoBackend<f64> as KrylovBackend>::ViewMut<'_>,
    ) -> core::result::Result<(), LetoBackendError> {
        let r = residual
            .as_slice()
            .ok_or(LetoBackendError::NonContiguousVector)?;
        let z = output
            .as_mut_slice()
            .ok_or(LetoBackendError::NonContiguousVector)?;
        for (b, l) in self.blocks6.iter().enumerate() {
            let off = b * 6;
            cholesky_solve_small(l, 6, &r[off..off + 6], &mut z[off..off + 6]);
        }
        let tail_off = self.blocks6.len() * 6;
        if let Some((rem, ref l)) = self.tail {
            cholesky_solve_small(
                &l[..rem * rem],
                rem,
                &r[tail_off..tail_off + rem],
                &mut z[tail_off..tail_off + rem],
            );
        } else if tail_off < z.len() {
            z[tail_off..].copy_from_slice(&r[tail_off..]);
        }
        Ok(())
    }
}

impl SchurSolver for IterativePcg {
    const PREFERS_SPARSE: bool = true;

    fn solve_reduced(&self, dim: usize, s_mat: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
        if dim == 0 {
            return Some(Vec::new());
        }
        // Symmetric Jacobi diagonal scaling so gauge-fixed cameras stay well-conditioned.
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

    fn solve_reduced_csr(&self, dim: usize, csr: &CsrMatrix<f64>, rhs: &[f64]) -> Option<Vec<f64>> {
        if dim == 0 {
            return Some(Vec::new());
        }
        let backend = LetoBackend::<f64>::default();
        let op = CsrLinearOperator { csr, dim };
        let precond = BlockJacobi6x6Preconditioner::from_csr(dim, csr);
        let b = Array1::from_vec(dim, rhs.to_vec()).ok()?;
        let mut x = Array1::from_vec(dim, vec![0.0_f64; dim]).ok()?;
        let mut ws = CgWorkspace::new(&backend, dim).ok()?;
        let policy = ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(1e-14),
            RelativeTolerance::from_ratio(self.rel_tol),
            self.max_iterations,
        )
        .ok()?;
        let _report = Cg::solve_into(&backend, &op, &precond, &b, &mut x, &mut ws, policy).ok()?;
        Some(x.iter().copied().collect())
    }

    fn solve_reduced_csr_inexact(
        &self,
        dim: usize,
        csr: &CsrMatrix<f64>,
        rhs: &[f64],
        lm_iter: usize,
        scratch: &mut SolverScratch,
    ) -> Option<Vec<f64>> {
        if dim == 0 {
            return Some(Vec::new());
        }
        if scratch.pcg.as_ref().is_none_or(|p| p.dim != dim) {
            scratch.pcg = PcgSolveWorkspace::new(dim);
        }
        let ws = scratch.pcg.as_mut()?;
        ws.precond.update_from_csr(dim, csr);
        for (dst, &src) in ws.b.iter_mut().zip(rhs) {
            *dst = src;
        }
        for dst in ws.x.iter_mut() {
            *dst = 0.0;
        }
        // Eisenstat-Walker-style forcing sequence: looser early LM steps save CG SpMV work
        // while tightening quadratically toward `self.rel_tol` near convergence.
        let eta = if self.rel_tol >= 0.05 {
            self.rel_tol
        } else {
            let k = (lm_iter + 1) as f64;
            (0.05 / (k * k)).clamp(self.rel_tol, 0.05)
        };
        let op = CsrLinearOperator { csr, dim };
        let policy = ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(1e-14),
            RelativeTolerance::from_ratio(eta),
            self.max_iterations,
        )
        .ok()?;
        let _report = Cg::solve_into(
            &ws.backend,
            &op,
            &ws.precond,
            &ws.b,
            &mut ws.x,
            &mut ws.cg_ws,
            policy,
        )
        .ok()?;
        Some(ws.x.iter().copied().collect())
    }
}

/// Flat CSR bucketing of `BaObservation`s by `point_idx` built once before the LM loop.
struct PointObsCsr {
    off: Vec<usize>,
    obs: Vec<BaObservation>,
}

impl PointObsCsr {
    fn build(n_pts: usize, obs: &[BaObservation]) -> Result<Self> {
        let mut counts = vec![0usize; n_pts];
        for o in obs {
            counts[o.point_idx] += 1;
        }
        let mut off = vec![0usize; n_pts + 1];
        for i in 0..n_pts {
            off[i + 1] = off[i] + counts[i];
        }
        let mut bucketed = Vec::new();
        bucketed
            .try_reserve_exact(obs.len())
            .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
        bucketed.resize(
            obs.len(),
            BaObservation {
                camera_idx: 0,
                point_idx: 0,
                uv: Vector2::new(0.0, 0.0),
            },
        );
        let mut cursor = off[..n_pts].to_vec();
        for &o in obs {
            let dst = cursor[o.point_idx];
            bucketed[dst] = o;
            cursor[o.point_idx] = dst + 1;
        }
        Ok(Self { off, obs: bucketed })
    }
}

/// Precomputed block-sparse CSR pattern for the reduced camera (+ optional shared intrinsics)
/// Schur complement matrix `S`, supporting O(1) scatter-adds into `csr.values` with zero
/// per-iteration structural rebuilds or dense `O(dim^2)` allocations.
struct BlockCsrSchur {
    n_cams: usize,
    dim: usize,
    intr_off: usize,
    blk_row_ptr: Vec<usize>,
    blk_cols: Vec<usize>,
    /// Compact O(1) `(ci, cj) -> block_pos` LUT when `n_cams <= 512` (<= 512 KB).
    blk_lut: Vec<u16>,
    /// Precomputed CSR column offset of each camera's own `6×6` diagonal block (O(1) damping).
    diag_block_off: Vec<usize>,
    free_cam_rank: Vec<usize>,
    n_free_cams: usize,
    active_intr_rank: [usize; 9],
    csr: CsrMatrix<f64>,
}

struct CsrBuildInput<'a> {
    dim: usize,
    intr_off: usize,
    fixed_cameras: &'a [bool],
    optimize_param: &'a [bool],
    n_free_cams: usize,
    n_active_intr: usize,
}

fn build_covisibility_blocks(
    n_cams: usize,
    fixed_cameras: &[bool],
    pt_csr: &PointObsCsr,
) -> (Vec<usize>, Vec<usize>) {
    let mut blk_row_ptr = Vec::with_capacity(n_cams + 1);
    let mut blk_cols = Vec::new();
    blk_row_ptr.push(0);
    let n_pts = pt_csr.off.len().saturating_sub(1);
    let mut pt_cams: Vec<usize> = Vec::with_capacity(16);
    // Build symmetric co-visibility adjacency over free cameras using a compact bitset
    // (zero duplicate edge pushes even on 350k-obs BAL scenes; 372 KB for 1,723 cameras).
    if n_cams <= 4_096 {
        let words_per_row = n_cams.div_ceil(64);
        let mut bits = vec![0u64; n_cams * words_per_row];
        for (ci, &is_fixed) in fixed_cameras.iter().enumerate() {
            if !is_fixed {
                bits[ci * words_per_row + (ci >> 6)] |= 1u64 << (ci & 63);
            }
        }
        for p_idx in 0..n_pts {
            let slice = &pt_csr.obs[pt_csr.off[p_idx]..pt_csr.off[p_idx + 1]];
            pt_cams.clear();
            for o in slice {
                if !fixed_cameras[o.camera_idx] {
                    pt_cams.push(o.camera_idx);
                }
            }
            if pt_cams.len() <= 1 {
                continue;
            }
            pt_cams.sort_unstable();
            pt_cams.dedup();
            for (i, &ci) in pt_cams.iter().enumerate() {
                let row_ci = ci * words_per_row;
                for &cj in &pt_cams[i + 1..] {
                    bits[row_ci + (cj >> 6)] |= 1u64 << (cj & 63);
                    bits[cj * words_per_row + (ci >> 6)] |= 1u64 << (ci & 63);
                }
            }
        }
        for (ci, &is_fixed) in fixed_cameras.iter().enumerate() {
            if !is_fixed {
                let row = &bits[ci * words_per_row..(ci + 1) * words_per_row];
                for (wi, &word) in row.iter().enumerate() {
                    let mut w = word;
                    let base = wi * 64;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        blk_cols.push(base + tz);
                        w &= w - 1;
                    }
                }
            }
            blk_row_ptr.push(blk_cols.len());
        }
    } else {
        let mut cam_adj: Vec<Vec<usize>> = (0..n_cams)
            .map(|ci| {
                if fixed_cameras[ci] {
                    Vec::new()
                } else {
                    vec![ci]
                }
            })
            .collect();
        for p_idx in 0..n_pts {
            let slice = &pt_csr.obs[pt_csr.off[p_idx]..pt_csr.off[p_idx + 1]];
            pt_cams.clear();
            for o in slice {
                if !fixed_cameras[o.camera_idx] {
                    pt_cams.push(o.camera_idx);
                }
            }
            if pt_cams.len() <= 1 {
                continue;
            }
            pt_cams.sort_unstable();
            pt_cams.dedup();
            for (i, &ci) in pt_cams.iter().enumerate() {
                for &cj in &pt_cams[i + 1..] {
                    cam_adj[ci].push(cj);
                    cam_adj[cj].push(ci);
                }
            }
        }
        for nbrs in &mut cam_adj {
            nbrs.sort_unstable();
            nbrs.dedup();
            blk_cols.extend_from_slice(nbrs);
            blk_row_ptr.push(blk_cols.len());
        }
    }
    (blk_row_ptr, blk_cols)
}

fn expand_block_csr(
    spec: &CsrBuildInput<'_>,
    blk_row_ptr: &[usize],
    blk_cols: &[usize],
) -> Result<CsrMatrix<f64>> {
    let mut row_ptr = Vec::with_capacity(spec.dim + 1);
    row_ptr.push(0);
    let mut total_nnz = 0usize;
    for (ci, &is_fixed) in spec.fixed_cameras.iter().enumerate() {
        let row_nnz = if is_fixed {
            1usize
        } else {
            (blk_row_ptr[ci + 1] - blk_row_ptr[ci])
                .checked_mul(6)
                .and_then(|v| v.checked_add(spec.n_active_intr))
                .ok_or(TheiaError::Numerical("BA system allocation overflow"))?
        };
        for _ in 0..6 {
            total_nnz = total_nnz
                .checked_add(row_nnz)
                .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
            row_ptr.push(total_nnz);
        }
    }
    let intr_row_nnz = spec
        .n_free_cams
        .checked_mul(6)
        .and_then(|v| v.checked_add(spec.n_active_intr))
        .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
    for &opt in spec.optimize_param {
        let row_nnz = if opt { intr_row_nnz } else { 1 };
        total_nnz = total_nnz
            .checked_add(row_nnz)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
        row_ptr.push(total_nnz);
    }

    let mut col_indices = Vec::new();
    col_indices
        .try_reserve_exact(total_nnz)
        .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
    for (ci, &is_fixed) in spec.fixed_cameras.iter().enumerate() {
        if is_fixed {
            for a in 0..6 {
                col_indices.push(ci * 6 + a);
            }
        } else {
            let nbrs = &blk_cols[blk_row_ptr[ci]..blk_row_ptr[ci + 1]];
            for _a in 0..6 {
                for &cj in nbrs {
                    for b in 0..6 {
                        col_indices.push(cj * 6 + b);
                    }
                }
                for (b, &opt) in spec.optimize_param.iter().enumerate() {
                    if opt {
                        col_indices.push(spec.intr_off + b);
                    }
                }
            }
        }
    }
    for (a, &opt) in spec.optimize_param.iter().enumerate() {
        if opt {
            for (cj, &is_fixed) in spec.fixed_cameras.iter().enumerate() {
                if !is_fixed {
                    for b in 0..6 {
                        col_indices.push(cj * 6 + b);
                    }
                }
            }
            for (b, &opt_b) in spec.optimize_param.iter().enumerate() {
                if opt_b {
                    col_indices.push(spec.intr_off + b);
                }
            }
        } else {
            col_indices.push(spec.intr_off + a);
        }
    }

    let mut values = Vec::new();
    values
        .try_reserve_exact(total_nnz)
        .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
    values.resize(total_nnz, 0.0_f64);
    CsrMatrix::from_parts(values, col_indices, row_ptr, spec.dim, spec.dim)
        .map_err(|_| TheiaError::Numerical("BA sparse CSR construction failed"))
}

struct DampingSpec<'a> {
    fixed_cameras: &'a [bool],
    intr_off: usize,
    optimize_param: &'a [bool],
    u_diag: &'a [f64],
    lambda: f64,
}

impl BlockCsrSchur {
    fn build(
        n_cams: usize,
        fixed_cameras: &[bool],
        n_p: usize,
        optimize_param: &[bool],
        pt_csr: &PointObsCsr,
    ) -> Result<Self> {
        let intr_off = n_cams
            .checked_mul(6)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
        let dim = intr_off
            .checked_add(n_p)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;

        let mut free_cam_rank = vec![usize::MAX; n_cams];
        let mut n_free_cams = 0usize;
        for (ci, &is_fixed) in fixed_cameras.iter().enumerate() {
            if !is_fixed {
                free_cam_rank[ci] = n_free_cams;
                n_free_cams += 1;
            }
        }
        let mut active_intr_rank = [usize::MAX; 9];
        let mut n_active_intr = 0usize;
        for (a, &opt) in optimize_param.iter().enumerate().take(n_p) {
            if opt {
                active_intr_rank[a] = n_active_intr;
                n_active_intr += 1;
            }
        }

        let (blk_row_ptr, blk_cols) = build_covisibility_blocks(n_cams, fixed_cameras, pt_csr);
        let blk_lut = if n_cams <= 512 {
            let mut lut = vec![u16::MAX; n_cams * n_cams];
            for ci in 0..n_cams {
                let nbrs = &blk_cols[blk_row_ptr[ci]..blk_row_ptr[ci + 1]];
                for (pos, &cj) in nbrs.iter().enumerate() {
                    lut[ci * n_cams + cj] = pos as u16;
                }
            }
            lut
        } else {
            Vec::new()
        };
        let mut diag_block_off = vec![0usize; n_cams];
        for (ci, slot) in diag_block_off.iter_mut().enumerate() {
            if !fixed_cameras[ci] {
                *slot = blk_cols[blk_row_ptr[ci]..blk_row_ptr[ci + 1]]
                    .binary_search(&ci)
                    .unwrap_or(0)
                    * 6;
            }
        }

        let spec = CsrBuildInput {
            dim,
            intr_off,
            fixed_cameras,
            optimize_param: &optimize_param[..n_p],
            n_free_cams,
            n_active_intr,
        };
        let csr = expand_block_csr(&spec, &blk_row_ptr, &blk_cols)?;

        Ok(Self {
            n_cams,
            dim,
            intr_off,
            blk_row_ptr,
            blk_cols,
            blk_lut,
            diag_block_off,
            free_cam_rank,
            n_free_cams,
            active_intr_rank,
            csr,
        })
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.csr.nnz()
    }

    #[inline]
    fn apply_damping_and_fixed(&mut self, spec: &DampingSpec<'_>, rhs: &mut [f64]) {
        let (vals, _, rp) = self.csr.as_parts_mut();
        for (ci, &is_fixed) in spec.fixed_cameras.iter().enumerate() {
            if is_fixed {
                for a in 0..6 {
                    let idx = ci * 6 + a;
                    vals[rp[idx]] = 1.0;
                    rhs[idx] = 0.0;
                }
            } else {
                let diag_off = self.diag_block_off[ci];
                for a in 0..6 {
                    let idx = ci * 6 + a;
                    vals[rp[idx] + diag_off + a] += spec.lambda * (spec.u_diag[idx].abs() + 1.0);
                }
            }
        }
        let off = self.n_free_cams * 6;
        for (a, &opt) in spec.optimize_param.iter().enumerate() {
            let idx = self.intr_off + a;
            if opt {
                let ra = self.active_intr_rank[a];
                vals[rp[idx] + off + ra] += spec.lambda * (spec.u_diag[idx].abs() + 1.0);
            } else {
                vals[rp[idx]] = 1.0;
                rhs[idx] = 0.0;
            }
        }
    }
}

/// Borrowed immutable sparsity layout of a [`ReducedSchur`], decoupled from its mutable values
/// slice so single-chunk assembly writes directly into `ReducedSchur` with zero shadow buffer.
#[derive(Clone, Copy)]
enum ReducedSchurLayout<'a> {
    Dense {
        dim: usize,
    },
    Sparse {
        n_cams: usize,
        intr_off: usize,
        blk_row_ptr: &'a [usize],
        blk_cols: &'a [usize],
        blk_lut: &'a [u16],
        free_cam_rank: &'a [usize],
        n_free_cams: usize,
        active_intr_rank: &'a [usize; 9],
        row_ptr: &'a [usize],
    },
}

impl ReducedSchurLayout<'_> {
    #[inline]
    fn sparse_block_pos(
        n_cams: usize,
        blk_row_ptr: &[usize],
        blk_cols: &[usize],
        blk_lut: &[u16],
        ci: usize,
        cj: usize,
    ) -> usize {
        if !blk_lut.is_empty() {
            return usize::from(blk_lut[ci * n_cams + cj]);
        }
        let row = &blk_cols[blk_row_ptr[ci]..blk_row_ptr[ci + 1]];
        row.binary_search(&cj).unwrap_or(0)
    }

    #[inline]
    fn add_cam_block(
        self,
        vals: &mut [f64],
        ci: usize,
        cj: usize,
        blk: &FixedMatrix<f64, 6, 6>,
        sign: f64,
    ) {
        match self {
            Self::Dense { dim } => {
                for a in 0..6 {
                    let row = (ci * 6 + a) * dim + cj * 6;
                    for b in 0..6 {
                        vals[row + b] += sign * blk[(a, b)];
                    }
                }
            }
            Self::Sparse {
                n_cams,
                blk_row_ptr,
                blk_cols,
                blk_lut,
                row_ptr,
                ..
            } => {
                let col_off =
                    Self::sparse_block_pos(n_cams, blk_row_ptr, blk_cols, blk_lut, ci, cj) * 6;
                for a in 0..6 {
                    let base = row_ptr[ci * 6 + a] + col_off;
                    for b in 0..6 {
                        vals[base + b] += sign * blk[(a, b)];
                    }
                }
            }
        }
    }

    #[inline]
    fn add_cam_pair_sym(
        self,
        vals: &mut [f64],
        ci: usize,
        cj: usize,
        blk: &FixedMatrix<f64, 6, 6>,
        sign: f64,
    ) {
        match self {
            Self::Dense { dim } => {
                for a in 0..6 {
                    let row_ij = (ci * 6 + a) * dim + cj * 6;
                    for b in 0..6 {
                        let v = sign * blk[(a, b)];
                        vals[row_ij + b] += v;
                        vals[(cj * 6 + b) * dim + (ci * 6 + a)] += v;
                    }
                }
            }
            Self::Sparse {
                n_cams,
                blk_row_ptr,
                blk_cols,
                blk_lut,
                row_ptr,
                ..
            } => {
                let pos_ij =
                    Self::sparse_block_pos(n_cams, blk_row_ptr, blk_cols, blk_lut, ci, cj) * 6;
                let pos_ji =
                    Self::sparse_block_pos(n_cams, blk_row_ptr, blk_cols, blk_lut, cj, ci) * 6;
                for a in 0..6 {
                    let base_ij = row_ptr[ci * 6 + a] + pos_ij;
                    for b in 0..6 {
                        let v = sign * blk[(a, b)];
                        vals[base_ij + b] += v;
                        vals[row_ptr[cj * 6 + b] + pos_ji + a] += v;
                    }
                }
            }
        }
    }

    #[inline]
    fn add_cam_intr_sym(
        self,
        vals: &mut [f64],
        ci: usize,
        a: usize,
        intr_off: usize,
        intr_b: usize,
        delta: f64,
    ) {
        match self {
            Self::Dense { dim } => {
                vals[(ci * 6 + a) * dim + (intr_off + intr_b)] += delta;
                vals[(intr_off + intr_b) * dim + (ci * 6 + a)] += delta;
            }
            Self::Sparse {
                intr_off: s_intr_off,
                blk_row_ptr,
                free_cam_rank,
                active_intr_rank,
                row_ptr,
                ..
            } => {
                let cam_nnz = (blk_row_ptr[ci + 1] - blk_row_ptr[ci]) * 6;
                let rank_b = active_intr_rank[intr_b];
                vals[row_ptr[ci * 6 + a] + cam_nnz + rank_b] += delta;
                let rank_c = free_cam_rank[ci];
                vals[row_ptr[s_intr_off + intr_b] + rank_c * 6 + a] += delta;
            }
        }
    }

    #[inline]
    fn add_intr_sym(self, vals: &mut [f64], intr_off: usize, a: usize, b: usize, delta: f64) {
        match self {
            Self::Dense { dim } => {
                vals[(intr_off + a) * dim + (intr_off + b)] += delta;
                if a != b {
                    vals[(intr_off + b) * dim + (intr_off + a)] += delta;
                }
            }
            Self::Sparse {
                intr_off: s_intr_off,
                n_free_cams,
                active_intr_rank,
                row_ptr,
                ..
            } => {
                let off = n_free_cams * 6;
                let ra = active_intr_rank[a];
                let rb = active_intr_rank[b];
                vals[row_ptr[s_intr_off + a] + off + rb] += delta;
                if a != b {
                    vals[row_ptr[s_intr_off + b] + off + ra] += delta;
                }
            }
        }
    }
}

/// Unified reduced-system representation: dense for `DenseCholesky`, true block-sparse CSR
/// for `SparseLu` and `IterativePcg`.
enum ReducedSchur {
    Dense { dim: usize, vals: Vec<f64> },
    Sparse(Box<BlockCsrSchur>),
}

impl ReducedSchur {
    fn new<S: SchurSolver>(
        n_cams: usize,
        fixed_cameras: &[bool],
        n_p: usize,
        optimize_param: &[bool],
        pt_csr: &PointObsCsr,
    ) -> Result<Self> {
        if S::PREFERS_SPARSE {
            Ok(Self::Sparse(Box::new(BlockCsrSchur::build(
                n_cams,
                fixed_cameras,
                n_p,
                optimize_param,
                pt_csr,
            )?)))
        } else {
            let dim = n_cams
                .checked_mul(6)
                .and_then(|v| v.checked_add(n_p))
                .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
            let u_len = dim
                .checked_mul(dim)
                .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
            let mut vals = Vec::new();
            vals.try_reserve_exact(u_len)
                .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
            vals.resize(u_len, 0.0_f64);
            Ok(Self::Dense { dim, vals })
        }
    }

    #[inline]
    fn dim(&self) -> usize {
        match self {
            Self::Dense { dim, .. } => *dim,
            Self::Sparse(s) => s.dim,
        }
    }

    #[inline]
    fn val_len(&self) -> usize {
        match self {
            Self::Dense { vals, .. } => vals.len(),
            Self::Sparse(s) => s.nnz(),
        }
    }

    #[inline]
    fn values_mut(&mut self) -> &mut [f64] {
        match self {
            Self::Dense { vals, .. } => vals,
            Self::Sparse(s) => s.csr.as_parts_mut().0,
        }
    }

    #[inline]
    fn layout(&self) -> ReducedSchurLayout<'_> {
        match self {
            Self::Dense { dim, .. } => ReducedSchurLayout::Dense { dim: *dim },
            Self::Sparse(s) => ReducedSchurLayout::Sparse {
                n_cams: s.n_cams,
                intr_off: s.intr_off,
                blk_row_ptr: &s.blk_row_ptr,
                blk_cols: &s.blk_cols,
                blk_lut: &s.blk_lut,
                free_cam_rank: &s.free_cam_rank,
                n_free_cams: s.n_free_cams,
                active_intr_rank: &s.active_intr_rank,
                row_ptr: s.csr.row_ptr(),
            },
        }
    }

    #[inline]
    fn split_layout_and_values_mut(&mut self) -> (ReducedSchurLayout<'_>, &mut [f64]) {
        match self {
            Self::Dense { dim, vals } => (ReducedSchurLayout::Dense { dim: *dim }, vals),
            Self::Sparse(s) => {
                let s = &mut **s;
                let (vals, _, row_ptr) = s.csr.as_parts_mut();
                let layout = ReducedSchurLayout::Sparse {
                    n_cams: s.n_cams,
                    intr_off: s.intr_off,
                    blk_row_ptr: &s.blk_row_ptr,
                    blk_cols: &s.blk_cols,
                    blk_lut: &s.blk_lut,
                    free_cam_rank: &s.free_cam_rank,
                    n_free_cams: s.n_free_cams,
                    active_intr_rank: &s.active_intr_rank,
                    row_ptr,
                };
                (layout, vals)
            }
        }
    }

    fn apply_damping_and_fixed(&mut self, spec: &DampingSpec<'_>, rhs: &mut [f64]) {
        match self {
            Self::Dense { dim, vals } => {
                let d = *dim;
                for (ci, &is_fixed) in spec.fixed_cameras.iter().enumerate() {
                    if is_fixed {
                        for a in 0..6 {
                            let idx = ci * 6 + a;
                            vals[idx * d + idx] = 1.0;
                            rhs[idx] = 0.0;
                        }
                    } else {
                        for a in 0..6 {
                            let idx = ci * 6 + a;
                            vals[idx * d + idx] += spec.lambda * (spec.u_diag[idx].abs() + 1.0);
                        }
                    }
                }
                for (a, &opt) in spec.optimize_param.iter().enumerate() {
                    let idx = spec.intr_off + a;
                    if opt {
                        vals[idx * d + idx] += spec.lambda * (spec.u_diag[idx].abs() + 1.0);
                    } else {
                        vals[idx * d + idx] = 1.0;
                        rhs[idx] = 0.0;
                    }
                }
            }
            Self::Sparse(s) => s.apply_damping_and_fixed(spec, rhs),
        }
    }

    fn solve<S: SchurSolver>(
        &self,
        solver: &S,
        rhs: &[f64],
        lm_iter: usize,
        scratch: &mut SolverScratch,
    ) -> Option<Vec<f64>> {
        match self {
            Self::Dense { dim, vals } => solver.solve_reduced(*dim, vals, rhs),
            Self::Sparse(s) => {
                solver.solve_reduced_csr_inexact(s.dim, &s.csr, rhs, lm_iter, scratch)
            }
        }
    }
}

/// Cached point-block inverse `V_d⁻¹`, gradient `g_p`, and undamped diagonal `diag(V)` for
/// zero-allocation back-substitution and exact Nielsen predicted reduction.
type PointSchurEntry = (FixedMatrix<f64, 3, 3>, FixedVector<f64, 3>, [f64; 3]);

/// Reusable per-chunk workspace allocated ONCE before the LM loop (eliminating tens of MB of
/// per-iteration heap churn).
struct ChunkScratch {
    p_start: usize,
    p_end: usize,
    vals: Vec<f64>,
    u_diag: Vec<f64>,
    rhs: Vec<f64>,
    pt_inv_gp: Vec<PointSchurEntry>,
    w_tmp: Vec<(usize, FixedMatrix<f64, 6, 3>)>,
    err: Option<&'static str>,
}

struct ChunkOutputs<'a> {
    p_start: usize,
    p_end: usize,
    vals: &'a mut [f64],
    u_diag: &'a mut [f64],
    rhs: &'a mut [f64],
    pt_inv_gp: &'a mut [PointSchurEntry],
    w_tmp: &'a mut Vec<(usize, FixedMatrix<f64, 6, 3>)>,
}

struct PoseChunkInputs<'a, C, L> {
    cams: &'a [C],
    poses: &'a [CameraPose],
    points: &'a [Vector3<f64>],
    fixed_cameras: &'a [bool],
    pt_csr: &'a PointObsCsr,
    layout: ReducedSchurLayout<'a>,
    loss: L,
    lambda: f64,
}

struct SharedChunkInputs<'a, C, L> {
    cam: &'a C,
    poses: &'a [CameraPose],
    points: &'a [Vector3<f64>],
    fixed_cameras: &'a [bool],
    optimize_param: &'a [bool],
    intr_off: usize,
    pt_csr: &'a PointObsCsr,
    layout: ReducedSchurLayout<'a>,
    loss: L,
    lambda: f64,
}

impl ChunkScratch {
    #[inline]
    fn as_outputs(&mut self) -> ChunkOutputs<'_> {
        ChunkOutputs {
            p_start: self.p_start,
            p_end: self.p_end,
            vals: &mut self.vals,
            u_diag: &mut self.u_diag,
            rhs: &mut self.rhs,
            pt_inv_gp: &mut self.pt_inv_gp,
            w_tmp: &mut self.w_tmp,
        }
    }
    fn build_all(n_pts: usize, n_chunks: usize, val_len: usize, dim: usize) -> Result<Vec<Self>> {
        let pt_chunk_sz = n_pts.div_ceil(n_chunks).max(1);
        let actual_chunks = n_pts.div_ceil(pt_chunk_sz).max(1);
        let mut chunks = Vec::with_capacity(actual_chunks);
        for ci in 0..actual_chunks {
            let p_start = (ci * pt_chunk_sz).min(n_pts);
            let p_end = (p_start + pt_chunk_sz).min(n_pts);
            let len = p_end - p_start;
            let mut vals = Vec::new();
            if actual_chunks > 1 {
                vals.try_reserve_exact(val_len)
                    .map_err(|_| TheiaError::Numerical("BA system allocation overflow"))?;
                vals.resize(val_len, 0.0_f64);
            }
            chunks.push(Self {
                p_start,
                p_end,
                vals,
                u_diag: if actual_chunks > 1 {
                    vec![0.0_f64; dim]
                } else {
                    Vec::new()
                },
                rhs: if actual_chunks > 1 {
                    vec![0.0_f64; dim]
                } else {
                    Vec::new()
                },
                pt_inv_gp: vec![
                    (
                        FixedMatrix::<f64, 3, 3>::zeros(),
                        FixedVector::<f64, 3>::zeros(),
                        [0.0; 3],
                    );
                    len
                ],
                w_tmp: Vec::with_capacity(16),
                err: None,
            });
        }
        Ok(chunks)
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
        let loss = self.loss;
        let eval_slice = |slice: &[BaObservation]| -> Option<(f64, f64)> {
            let mut robust = 0.0_f64;
            let mut sq = 0.0_f64;
            for o in slice {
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
                robust += loss.cost(r2);
                sq += r2;
            }
            (robust.is_finite() && sq.is_finite()).then_some((robust, sq))
        };
        let (robust, sq) = if obs.len() < 4_096 {
            eval_slice(obs)?
        } else {
            let chunk_sz = obs.len().div_ceil(8).max(1_024);
            let n_chunks = obs.len().div_ceil(chunk_sz);
            let partials: Vec<Option<(f64, f64)>> =
                moirai::map_collect_index_with::<moirai::Parallel, _, _>(n_chunks, |ci| {
                    let s = ci * chunk_sz;
                    let e = (s + chunk_sz).min(obs.len());
                    eval_slice(&obs[s..e])
                });
            let mut tot_r = 0.0_f64;
            let mut tot_s = 0.0_f64;
            for p in partials {
                let (r, s) = p?;
                tot_r += r;
                tot_s += s;
            }
            (tot_r, tot_s)
        };
        (robust.is_finite() && sq.is_finite()).then_some((robust, (sq / obs.len() as f64).sqrt()))
    }

    fn rms_and_cost_shared(
        &self,
        cam: &C,
        poses: &[CameraPose],
        points: &[Vector3<f64>],
        obs: &[BaObservation],
    ) -> Option<(f64, f64)> {
        if obs.is_empty() {
            return None;
        }
        let loss = self.loss;
        let eval_slice = |slice: &[BaObservation]| -> Option<(f64, f64)> {
            let mut robust = 0.0_f64;
            let mut sq = 0.0_f64;
            for o in slice {
                if o.camera_idx >= poses.len()
                    || o.point_idx >= points.len()
                    || !o.uv.x.is_finite()
                    || !o.uv.y.is_finite()
                {
                    return None;
                }
                let p_cam = poses[o.camera_idx].transform_point(points[o.point_idx]);
                let proj = cam.project(p_cam)?;
                let r2 = (o.uv.x - proj.x).powi(2) + (o.uv.y - proj.y).powi(2);
                robust += loss.cost(r2);
                sq += r2;
            }
            (robust.is_finite() && sq.is_finite()).then_some((robust, sq))
        };
        let (robust, sq) = if obs.len() < 4_096 {
            eval_slice(obs)?
        } else {
            let chunk_sz = obs.len().div_ceil(8).max(1_024);
            let n_chunks = obs.len().div_ceil(chunk_sz);
            let partials: Vec<Option<(f64, f64)>> =
                moirai::map_collect_index_with::<moirai::Parallel, _, _>(n_chunks, |ci| {
                    let s = ci * chunk_sz;
                    let e = (s + chunk_sz).min(obs.len());
                    eval_slice(&obs[s..e])
                });
            let mut tot_r = 0.0_f64;
            let mut tot_s = 0.0_f64;
            for p in partials {
                let (r, s) = p?;
                tot_r += r;
                tot_s += s;
            }
            (tot_r, tot_s)
        };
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

    #[inline]
    fn cam_jacobian_and_u_block(
        jp: &FixedMatrix<f64, 2, 3>,
        w_jp: &FixedMatrix<f64, 2, 3>,
        p_rot: Vector3<f64>,
    ) -> ([[f64; 6]; 2], FixedMatrix<f64, 6, 6>) {
        let (px, py, pz) = (p_rot.x, p_rot.y, p_rot.z);
        // J_cam = [ -(J_p * [p_rot]_x) | J_p ]
        let jc = [
            [
                jp[(0, 2)] * py - jp[(0, 1)] * pz,
                jp[(0, 0)] * pz - jp[(0, 2)] * px,
                jp[(0, 1)] * px - jp[(0, 0)] * py,
                jp[(0, 0)],
                jp[(0, 1)],
                jp[(0, 2)],
            ],
            [
                jp[(1, 2)] * py - jp[(1, 1)] * pz,
                jp[(1, 0)] * pz - jp[(1, 2)] * px,
                jp[(1, 1)] * px - jp[(1, 0)] * py,
                jp[(1, 0)],
                jp[(1, 1)],
                jp[(1, 2)],
            ],
        ];
        let wjc = [
            [
                w_jp[(0, 2)] * py - w_jp[(0, 1)] * pz,
                w_jp[(0, 0)] * pz - w_jp[(0, 2)] * px,
                w_jp[(0, 1)] * px - w_jp[(0, 0)] * py,
                w_jp[(0, 0)],
                w_jp[(0, 1)],
                w_jp[(0, 2)],
            ],
            [
                w_jp[(1, 2)] * py - w_jp[(1, 1)] * pz,
                w_jp[(1, 0)] * pz - w_jp[(1, 2)] * px,
                w_jp[(1, 1)] * px - w_jp[(1, 0)] * py,
                w_jp[(1, 0)],
                w_jp[(1, 1)],
                w_jp[(1, 2)],
            ],
        ];
        let mut u_blk = FixedMatrix::<f64, 6, 6>::zeros();
        for a in 0..6 {
            let j0a = jc[0][a];
            let j1a = jc[1][a];
            for b in a..6 {
                let v = j0a * wjc[0][b] + j1a * wjc[1][b];
                u_blk[(a, b)] = v;
                u_blk[(b, a)] = v;
            }
        }
        (jc, u_blk)
    }

    /// Assemble pose-only Schur blocks for point range `out.p_start..out.p_end`.
    fn assemble_pose_chunk(
        inp: &PoseChunkInputs<'_, C, L>,
        out: &mut ChunkOutputs<'_>,
    ) -> core::result::Result<(), &'static str> {
        out.vals.fill(0.0);
        out.u_diag.fill(0.0);
        out.rhs.fill(0.0);
        for (local_i, p_idx) in (out.p_start..out.p_end).enumerate() {
            let slice = &inp.pt_csr.obs[inp.pt_csr.off[p_idx]..inp.pt_csr.off[p_idx + 1]];
            if slice.is_empty() {
                out.pt_inv_gp[local_i] = (
                    FixedMatrix::<f64, 3, 3>::zeros(),
                    FixedVector::<f64, 3>::zeros(),
                    [0.0; 3],
                );
                continue;
            }
            let pw = inp.points[p_idx];
            let mut vp = FixedMatrix::<f64, 3, 3>::zeros();
            let mut gp = FixedVector::<f64, 3>::zeros();
            out.w_tmp.clear();
            for o in slice {
                let pose = inp.poses[o.camera_idx];
                let cam = &inp.cams[o.camera_idx];
                let p_rot = pose.r * pw;
                let q = p_rot + pose.t;
                let proj = cam.project(q).ok_or("point behind camera")?;
                let (jp, _) = cam.project_jacobian(q).ok_or("jacobian failed")?;
                let r = FixedVector::new([o.uv.x - proj.x, o.uv.y - proj.y]);
                let (wt, [w00, w01, w11]) = inp.loss.triggs_weight_2x2(r[0], r[1]);
                let w_mat = FixedMatrix::from_rows([[w00, w01], [w01, w11]]);
                let w_jp = w_mat * jp;
                let j_pt = jp * pose.r;
                let w_j_pt = w_jp * pose.r;
                let jt_p = j_pt.transpose();
                vp += jt_p * w_j_pt;
                gp += jt_p * (r * wt);
                if inp.fixed_cameras[o.camera_idx] {
                    continue;
                }
                let (jc, u_blk) = Self::cam_jacobian_and_u_block(&jp, &w_jp, p_rot);
                let c_off = o.camera_idx * 6;
                for a in 0..6 {
                    out.u_diag[c_off + a] += u_blk[(a, a)];
                    out.rhs[c_off + a] += (jc[0][a] * r[0] + jc[1][a] * r[1]) * wt;
                }
                inp.layout
                    .add_cam_block(out.vals, o.camera_idx, o.camera_idx, &u_blk, 1.0);
                let mut w_blk = FixedMatrix::<f64, 6, 3>::zeros();
                for a in 0..6 {
                    let j0a = jc[0][a];
                    let j1a = jc[1][a];
                    for col in 0..3 {
                        w_blk[(a, col)] = j0a * w_j_pt[(0, col)] + j1a * w_j_pt[(1, col)];
                    }
                }
                if let Some((_, existing)) =
                    out.w_tmp.iter_mut().find(|(ci, _)| *ci == o.camera_idx)
                {
                    *existing += w_blk;
                } else {
                    out.w_tmp.push((o.camera_idx, w_blk));
                }
            }
            let vp_diag = [
                vp[(0, 0)].abs() + 1.0,
                vp[(1, 1)].abs() + 1.0,
                vp[(2, 2)].abs() + 1.0,
            ];
            Self::eliminate_point_block(inp.layout, inp.lambda, local_i, vp, gp, vp_diag, out);
        }
        Ok(())
    }

    #[inline]
    fn eliminate_point_block(
        layout: ReducedSchurLayout<'_>,
        lambda: f64,
        local_i: usize,
        mut vp: FixedMatrix<f64, 3, 3>,
        gp: FixedVector<f64, 3>,
        vp_diag: [f64; 3],
        out: &mut ChunkOutputs<'_>,
    ) {
        for (i, &di) in vp_diag.iter().enumerate() {
            vp[(i, i)] += lambda * di;
        }
        let Some(vi) = vp.try_inverse() else {
            out.pt_inv_gp[local_i] = (
                FixedMatrix::<f64, 3, 3>::zeros(),
                FixedVector::<f64, 3>::zeros(),
                [0.0; 3],
            );
            return;
        };
        out.pt_inv_gp[local_i] = (vi, gp, vp_diag);
        if out.w_tmp.is_empty() {
            return;
        }
        let vig = vi * gp;
        for (ii, &(ci, wi)) in out.w_tmp.iter().enumerate() {
            let wi_vi = wi * vi;
            let r_upd = wi * vig;
            for a in 0..6 {
                out.rhs[ci * 6 + a] -= r_upd[a];
            }
            for &(cj, wj) in &out.w_tmp[ii..] {
                let s_blk = wi_vi * wj.transpose();
                if ci == cj {
                    layout.add_cam_block(out.vals, ci, cj, &s_blk, -1.0);
                } else {
                    layout.add_cam_pair_sym(out.vals, ci, cj, &s_blk, -1.0);
                }
            }
        }
    }

    /// Optimize camera poses and 3-D point positions with per-camera intrinsics while holding
    /// cameras marked `true` in `fixed_cameras` exactly fixed.
    ///
    /// Uses point-bucketed flat CSR observations, pre-allocated parallel chunk workspaces (zero
    /// per-iteration heap churn), matrix-free back-substitution, and true block-sparse CSR Schur
    /// assembly when `S::PREFERS_SPARSE` is `true` (`SparseLu` / `IterativePcg`).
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
        let mut nu = 4.0_f64;
        let mut accepted = 0usize;
        let mut solver_scratch = SolverScratch::default();

        let pt_csr = PointObsCsr::build(n_pts, obs)?;
        let mut reduced = ReducedSchur::new::<S>(n_cams, fixed_cameras, 0, &[], &pt_csr)?;
        let cam_dim = reduced.dim();
        let val_len = reduced.val_len();

        // Bound parallel worker scratch (<= 8 workers, <= 32 MB total reduced-system scratch).
        let max_chunks_by_mem = (4 * 1024 * 1024 / val_len.max(1)).clamp(1, 8);
        let n_chunks = if obs.len() >= 2_048 && n_pts >= 64 {
            max_chunks_by_mem
        } else {
            1
        };
        let mut chunks = ChunkScratch::build_all(n_pts, n_chunks, val_len, cam_dim)?;
        let actual_chunks = chunks.len();
        let pt_chunk_sz = n_pts.div_ceil(actual_chunks).max(1);

        let mut u_diag = vec![0.0_f64; cam_dim];
        let mut rhs = vec![0.0_f64; cam_dim];
        let mut cand_poses = poses.to_vec();
        let mut cand_pts = points.to_vec();
        let loss = self.loss;

        for lm_iter in 0..self.max_iterations {
            let poses_ref: &[CameraPose] = poses;
            let pts_ref: &[Vector3<f64>] = points;

            if actual_chunks == 1 {
                // Split borrow: assemble directly into `reduced`'s value buffer with zero shadow copy.
                let (layout, vals) = reduced.split_layout_and_values_mut();
                let inp = PoseChunkInputs {
                    cams,
                    poses: poses_ref,
                    points: pts_ref,
                    fixed_cameras,
                    pt_csr: &pt_csr,
                    layout,
                    loss,
                    lambda,
                };
                let c0 = &mut chunks[0];
                let mut out = ChunkOutputs {
                    p_start: c0.p_start,
                    p_end: c0.p_end,
                    vals,
                    u_diag: &mut u_diag,
                    rhs: &mut rhs,
                    pt_inv_gp: &mut c0.pt_inv_gp,
                    w_tmp: &mut c0.w_tmp,
                };
                if let Err(msg) = Self::assemble_pose_chunk(&inp, &mut out) {
                    return Err(TheiaError::Numerical(msg));
                }
            } else {
                let inp = PoseChunkInputs {
                    cams,
                    poses: poses_ref,
                    points: pts_ref,
                    fixed_cameras,
                    pt_csr: &pt_csr,
                    layout: reduced.layout(),
                    loss,
                    lambda,
                };
                moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
                    &mut chunks,
                    1,
                    |_, sl| {
                        let c = &mut sl[0];
                        let mut out = c.as_outputs();
                        c.err = Self::assemble_pose_chunk(&inp, &mut out).err();
                    },
                );
                if let Some(msg) = chunks.iter().find_map(|c| c.err) {
                    return Err(TheiaError::Numerical(msg));
                }
                let dst_vals = reduced.values_mut();
                dst_vals.fill(0.0);
                u_diag.fill(0.0);
                rhs.fill(0.0);
                for c in &chunks {
                    for (dst, &src) in dst_vals.iter_mut().zip(&c.vals) {
                        *dst += src;
                    }
                    for (dst, &src) in u_diag.iter_mut().zip(&c.u_diag) {
                        *dst += src;
                    }
                    for (dst, &src) in rhs.iter_mut().zip(&c.rhs) {
                        *dst += src;
                    }
                }
            }

            reduced.apply_damping_and_fixed(
                &DampingSpec {
                    fixed_cameras,
                    intr_off: cam_dim,
                    optimize_param: &[],
                    u_diag: &u_diag,
                    lambda,
                },
                &mut rhs,
            );

            let Some(dc) = reduced
                .solve(&self.solver, &rhs, lm_iter, &mut solver_scratch)
                .filter(|v| v.iter().all(|x| x.is_finite()))
            else {
                lambda = (lambda * nu).min(1e9);
                nu = (nu * 2.0).min(1e6);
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

            // Matrix-free in-place parallel back-substitution:
            //   W_{i,p}^T * dc_i = wt * J_pt^T * (J_cam * dc_i)
            let dc_ref: &[f64] = &dc;
            let chunks_ref: &[ChunkScratch] = &chunks;
            let pt_csr_ref: &PointObsCsr = &pt_csr;
            let update_chunk = |ci: usize, out_slice: &mut [Vector3<f64>]| {
                let c = &chunks_ref[ci];
                for (local_i, dst) in out_slice.iter_mut().enumerate() {
                    let p_idx = c.p_start + local_i;
                    let pw = pts_ref[p_idx];
                    let slice = &pt_csr_ref.obs[pt_csr_ref.off[p_idx]..pt_csr_ref.off[p_idx + 1]];
                    if slice.is_empty() {
                        *dst = pw;
                        continue;
                    }
                    let (vi, mut sum, _) = c.pt_inv_gp[local_i];
                    for o in slice {
                        if fixed_cameras[o.camera_idx] {
                            continue;
                        }
                        let pose = poses_ref[o.camera_idx];
                        let cam = &cams[o.camera_idx];
                        let p_rot = pose.r * pw;
                        let q = p_rot + pose.t;
                        let (Some(proj), Some((jp, _))) = (cam.project(q), cam.project_jacobian(q))
                        else {
                            continue;
                        };
                        let (_, [w00, w01, w11]) =
                            loss.triggs_weight_2x2(o.uv.x - proj.x, o.uv.y - proj.y);
                        let off = o.camera_idx * 6;
                        let dw = Vector3::new(dc_ref[off], dc_ref[off + 1], dc_ref[off + 2]);
                        let dt = Vector3::new(dc_ref[off + 3], dc_ref[off + 4], dc_ref[off + 5]);
                        let dq = dw.cross(p_rot) + dt;
                        let j_dc0 = jp[(0, 0)] * dq.x + jp[(0, 1)] * dq.y + jp[(0, 2)] * dq.z;
                        let j_dc1 = jp[(1, 0)] * dq.x + jp[(1, 1)] * dq.y + jp[(1, 2)] * dq.z;
                        let wjdc = FixedVector::new([
                            w00 * j_dc0 + w01 * j_dc1,
                            w01 * j_dc0 + w11 * j_dc1,
                        ]);
                        let j_pt = jp * pose.r;
                        sum -= j_pt.transpose() * wjdc;
                    }
                    let dp = vi * sum;
                    *dst = pw + Vector3::new(dp[0], dp[1], dp[2]);
                }
            };
            if actual_chunks == 1 {
                update_chunk(0, &mut cand_pts);
            } else {
                moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
                    &mut cand_pts,
                    pt_chunk_sz,
                    update_chunk,
                );
            }

            if let Some((new_cost, new_rms)) =
                self.rms_and_cost_multi(cams, &cand_poses, &cand_pts, obs)
                && new_cost < cur_cost
            {
                let pred_red = Self::schur_predicted_reduction(
                    &dc, &rhs, &u_diag, &chunks, points, &cand_pts, lambda,
                );
                let rho = if pred_red > 1e-18 {
                    (cur_cost - new_cost) / pred_red
                } else {
                    1.0
                };
                let dp_sq: f64 = cand_pts
                    .iter()
                    .zip(points.iter())
                    .map(|(a, b)| (*a - *b).norm_squared())
                    .sum();
                poses.copy_from_slice(&cand_poses);
                points.copy_from_slice(&cand_pts);
                cur_cost = new_cost;
                cur_rms = new_rms;
                let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).clamp(1.0 / 3.0, 2.0);
                lambda = (lambda * factor).max(1e-10);
                nu = 4.0;
                accepted += 1;
                let dc_sq: f64 = dc.iter().map(|v| v * v).sum();
                if (dc_sq + dp_sq).sqrt() < 1e-8 {
                    break;
                }
            } else {
                lambda = (lambda * nu).min(1e9);
                nu = (nu * 2.0).min(1e6);
            }
        }
        Ok(BaReport {
            initial_rms_px,
            final_rms_px: cur_rms,
            iterations: accepted,
        })
    }

    fn schur_predicted_reduction(
        dc: &[f64],
        rhs: &[f64],
        u_diag: &[f64],
        chunks: &[ChunkScratch],
        points: &[Vector3<f64>],
        cand_pts: &[Vector3<f64>],
        lambda: f64,
    ) -> f64 {
        let mut pred = 0.0_f64;
        for (i, &d) in dc.iter().enumerate() {
            pred += d * (rhs[i] + lambda * (u_diag[i].abs() + 1.0) * d);
        }
        for c in chunks {
            for (local_i, &(vi, gp, vp_diag)) in c.pt_inv_gp.iter().enumerate() {
                let vig = vi * gp;
                let p_idx = c.p_start + local_i;
                let dp = cand_pts[p_idx] - points[p_idx];
                pred += gp[0] * vig[0] + gp[1] * vig[1] + gp[2] * vig[2];
                pred += lambda
                    * (vp_diag[0] * dp.x * dp.x
                        + vp_diag[1] * dp.y * dp.y
                        + vp_diag[2] * dp.z * dp.z);
            }
        }
        pred
    }

    #[inline]
    fn accumulate_shared_obs(
        inp: &SharedChunkInputs<'_, C, L>,
        o: &BaObservation,
        pw: Vector3<f64>,
        pt_acc: &mut (FixedMatrix<f64, 3, 3>, FixedVector<f64, 3>, [f64; 27]),
        out: &mut ChunkOutputs<'_>,
    ) -> core::result::Result<(), &'static str> {
        let n_p = inp.optimize_param.len();
        let pose = inp.poses[o.camera_idx];
        let p_rot = pose.r * pw;
        let q = p_rot + pose.t;
        let proj = inp.cam.project(q).ok_or("point behind camera")?;
        let (jp, jk_raw) = inp.cam.project_jacobian(q).ok_or("jacobian failed")?;
        let r = FixedVector::new([o.uv.x - proj.x, o.uv.y - proj.y]);
        let (wt, [w00, w01, w11]) = inp.loss.triggs_weight_2x2(r[0], r[1]);
        let w_mat = FixedMatrix::from_rows([[w00, w01], [w01, w11]]);
        let j_pt = jp * pose.r;
        let jt_p = j_pt.transpose();
        let w_j_pt = w_mat * j_pt;
        pt_acc.0 += jt_p * w_j_pt;
        pt_acc.1 += jt_p * (r * wt);

        for a in 0..n_p {
            if !inp.optimize_param[a] {
                continue;
            }
            let ja0 = jk_raw[a];
            let ja1 = jk_raw[n_p + a];
            let wja0 = w00 * ja0 + w01 * ja1;
            let wja1 = w01 * ja0 + w11 * ja1;
            out.rhs[inp.intr_off + a] += (ja0 * r[0] + ja1 * r[1]) * wt;
            for b in a..n_p {
                if !inp.optimize_param[b] {
                    continue;
                }
                let val = wja0 * jk_raw[b] + wja1 * jk_raw[n_p + b];
                if a == b {
                    out.u_diag[inp.intr_off + a] += val;
                }
                inp.layout.add_intr_sym(out.vals, inp.intr_off, a, b, val);
            }
            for col in 0..3 {
                pt_acc.2[a * 3 + col] += wja0 * j_pt[(0, col)] + wja1 * j_pt[(1, col)];
            }
        }

        if inp.fixed_cameras[o.camera_idx] {
            return Ok(());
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
        let w_j_cam = w_mat * j_cam;
        let u_blk = jt_c * w_j_cam;
        let c_off = o.camera_idx * 6;
        for a in 0..6 {
            out.u_diag[c_off + a] += u_blk[(a, a)];
        }
        inp.layout
            .add_cam_block(out.vals, o.camera_idx, o.camera_idx, &u_blk, 1.0);
        for a in 0..6 {
            let wc0 = w_j_cam[(0, a)];
            let wc1 = w_j_cam[(1, a)];
            for b in 0..n_p {
                if !inp.optimize_param[b] {
                    continue;
                }
                let val = wc0 * jk_raw[b] + wc1 * jk_raw[n_p + b];
                inp.layout
                    .add_cam_intr_sym(out.vals, o.camera_idx, a, inp.intr_off, b, val);
            }
        }
        let gc_blk = jt_c * (r * wt);
        for a in 0..6 {
            out.rhs[c_off + a] += gc_blk[a];
        }
        let w_blk = jt_c * w_j_pt;
        if let Some((_, existing)) = out.w_tmp.iter_mut().find(|(ci, _)| *ci == o.camera_idx) {
            *existing += w_blk;
        } else {
            out.w_tmp.push((o.camera_idx, w_blk));
        }
        Ok(())
    }

    #[inline]
    fn eliminate_shared_point(
        inp: &SharedChunkInputs<'_, C, L>,
        vi: FixedMatrix<f64, 3, 3>,
        vig: FixedVector<f64, 3>,
        wi_k: &[f64; 27],
        out: &mut ChunkOutputs<'_>,
    ) {
        let n_p = inp.optimize_param.len();
        let mut wk_vi = [0.0_f64; 27];
        for a in 0..n_p {
            if !inp.optimize_param[a] {
                continue;
            }
            let (w0, w1, w2) = (wi_k[a * 3], wi_k[a * 3 + 1], wi_k[a * 3 + 2]);
            out.rhs[inp.intr_off + a] -= w0 * vig[0] + w1 * vig[1] + w2 * vig[2];
            for col in 0..3 {
                wk_vi[a * 3 + col] = w0 * vi[(0, col)] + w1 * vi[(1, col)] + w2 * vi[(2, col)];
            }
        }
        for a in 0..n_p {
            if !inp.optimize_param[a] {
                continue;
            }
            for b in a..n_p {
                if !inp.optimize_param[b] {
                    continue;
                }
                let val = wk_vi[a * 3] * wi_k[b * 3]
                    + wk_vi[a * 3 + 1] * wi_k[b * 3 + 1]
                    + wk_vi[a * 3 + 2] * wi_k[b * 3 + 2];
                inp.layout.add_intr_sym(out.vals, inp.intr_off, a, b, -val);
            }
        }

        for (ii, &(ci, wi)) in out.w_tmp.iter().enumerate() {
            let wi_vi = wi * vi;
            let r_upd = wi * vig;
            for a in 0..6 {
                out.rhs[ci * 6 + a] -= r_upd[a];
            }
            for a in 0..6 {
                for b in 0..n_p {
                    if !inp.optimize_param[b] {
                        continue;
                    }
                    let val = wi_vi[(a, 0)] * wi_k[b * 3]
                        + wi_vi[(a, 1)] * wi_k[b * 3 + 1]
                        + wi_vi[(a, 2)] * wi_k[b * 3 + 2];
                    inp.layout
                        .add_cam_intr_sym(out.vals, ci, a, inp.intr_off, b, -val);
                }
            }
            for &(cj, wj) in &out.w_tmp[ii..] {
                let s_blk = wi_vi * wj.transpose();
                if ci == cj {
                    inp.layout.add_cam_block(out.vals, ci, cj, &s_blk, -1.0);
                } else {
                    inp.layout.add_cam_pair_sym(out.vals, ci, cj, &s_blk, -1.0);
                }
            }
        }
    }

    /// Assemble shared-intrinsics Schur blocks for point range `out.p_start..out.p_end`.
    fn assemble_shared_intrinsics_chunk(
        inp: &SharedChunkInputs<'_, C, L>,
        out: &mut ChunkOutputs<'_>,
    ) -> core::result::Result<(), &'static str> {
        out.vals.fill(0.0);
        out.u_diag.fill(0.0);
        out.rhs.fill(0.0);
        for (local_i, p_idx) in (out.p_start..out.p_end).enumerate() {
            let slice = &inp.pt_csr.obs[inp.pt_csr.off[p_idx]..inp.pt_csr.off[p_idx + 1]];
            if slice.is_empty() {
                out.pt_inv_gp[local_i] = (
                    FixedMatrix::<f64, 3, 3>::zeros(),
                    FixedVector::<f64, 3>::zeros(),
                    [0.0; 3],
                );
                continue;
            }
            let pw = inp.points[p_idx];
            let mut pt_acc = (
                FixedMatrix::<f64, 3, 3>::zeros(),
                FixedVector::<f64, 3>::zeros(),
                [0.0_f64; 27],
            );
            out.w_tmp.clear();
            for o in slice {
                Self::accumulate_shared_obs(inp, o, pw, &mut pt_acc, out)?;
            }
            let (mut vp, gp, wi_k) = pt_acc;
            let vp_diag = [
                vp[(0, 0)].abs() + 1.0,
                vp[(1, 1)].abs() + 1.0,
                vp[(2, 2)].abs() + 1.0,
            ];
            for (i, &di) in vp_diag.iter().enumerate() {
                vp[(i, i)] += inp.lambda * di;
            }
            let Some(vi) = vp.try_inverse() else {
                out.pt_inv_gp[local_i] = (
                    FixedMatrix::<f64, 3, 3>::zeros(),
                    FixedVector::<f64, 3>::zeros(),
                    [0.0; 3],
                );
                continue;
            };
            out.pt_inv_gp[local_i] = (vi, gp, vp_diag);
            Self::eliminate_shared_point(inp, vi, vi * gp, &wi_k, out);
        }
        Ok(())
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
    /// Delegates to [`Self::optimize_shared_intrinsics_with_prior`] using [`IntrinsicPrior::default`].
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on invalid lengths, allocation overflow, or projection failure.
    pub fn optimize_shared_intrinsics_masked(
        &self,
        cam: &mut C,
        poses: &mut [CameraPose],
        points: &mut [Vector3<f64>],
        obs: &[BaObservation],
        fixed_cameras: &[bool],
        optimize_param: &[bool],
    ) -> Result<BaReport> {
        self.optimize_shared_intrinsics_with_prior(
            cam,
            poses,
            points,
            obs,
            fixed_cameras,
            optimize_param,
            IntrinsicPrior::default(),
        )
    }

    /// Jointly optimize camera poses, 3-D points, and the subset of shared camera intrinsics
    /// marked `true` in `optimize_param` (length `C::NUM_PARAMS`) with optional Gaussian focal
    /// regularization and hard focal/distortion drift guards supplied by `prior`.
    ///
    /// Uses the same parallel, zero-`w_entries`, zero-per-iteration-churn point-bucketed CSR Schur
    /// engine (and block-sparse CSR solves for `SparseLu`/`IterativePcg`) as pose-only BA.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on invalid lengths, allocation overflow, or projection failure.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn optimize_shared_intrinsics_with_prior(
        &self,
        cam: &mut C,
        poses: &mut [CameraPose],
        points: &mut [Vector3<f64>],
        obs: &[BaObservation],
        fixed_cameras: &[bool],
        optimize_param: &[bool],
        prior: IntrinsicPrior,
    ) -> Result<BaReport> {
        let n_cams = poses.len();
        let n_pts = points.len();
        let n_p = C::NUM_PARAMS;
        if fixed_cameras.len() != n_cams || optimize_param.len() != n_p || n_p > 9 {
            return Err(TheiaError::Numerical(
                "BA intrinsic/pose/fixed length mismatch",
            ));
        }

        // CameraModel invariant across all models: focal params are `0..cx_idx`,
        // principal point is `[cx_idx, cy_idx]`, and distortion params are `(cy_idx + 1)..n_p`.
        let [cx_idx, cy_idx] = C::PRINCIPAL_POINT_INDICES;
        let focal_end = cx_idx.min(n_p);
        let dist_start = cy_idx.saturating_add(1).min(n_p);
        let focal_weight = prior
            .focal_prior
            .filter(|&f0| {
                f0.is_finite()
                    && f0 > 0.0
                    && prior.focal_sigma_rel.is_finite()
                    && prior.focal_sigma_rel > 0.0
            })
            .map(|f0| {
                let sigma = f0 * prior.focal_sigma_rel;
                (f0, 1.0 / (sigma * sigma))
            });
        // Matches `RobustLoss::cost` scaling (`r^2`, not `0.5 * r^2`): `E_prior = sum w_f (f - f0)^2`.
        let focal_prior_cost = |params: &[f64]| -> f64 {
            let Some((f0, w_f)) = focal_weight else {
                return 0.0;
            };
            let mut cost = 0.0_f64;
            for a in 0..focal_end {
                if optimize_param[a] {
                    let diff = params[a] - f0;
                    cost += w_f * diff * diff;
                }
            }
            cost
        };

        let mut cur_params = [0.0_f64; 9];
        let mut cand_params = [0.0_f64; 9];
        cam.write_params(&mut cur_params[..n_p]);
        let (raw_init_cost, initial_rms_px) = self
            .rms_and_cost_shared(cam, poses, points, obs)
            .ok_or(TheiaError::Numerical("initial BA projection failed"))?;
        let mut cur_cost = raw_init_cost + focal_prior_cost(&cur_params[..n_p]);
        let mut cur_rms = initial_rms_px;
        let mut lambda = 1e-3_f64;
        let mut nu = 4.0_f64;
        let intr_off = n_cams
            .checked_mul(6)
            .ok_or(TheiaError::Numerical("BA system allocation overflow"))?;
        let mut accepted = 0usize;
        let mut solver_scratch = SolverScratch::default();

        let pt_csr = PointObsCsr::build(n_pts, obs)?;
        let mut reduced =
            ReducedSchur::new::<S>(n_cams, fixed_cameras, n_p, optimize_param, &pt_csr)?;
        let cam_dim = reduced.dim();
        let val_len = reduced.val_len();

        let max_chunks_by_mem = (4 * 1024 * 1024 / val_len.max(1)).clamp(1, 8);
        let n_chunks = if obs.len() >= 2_048 && n_pts >= 64 {
            max_chunks_by_mem
        } else {
            1
        };
        let mut chunks = ChunkScratch::build_all(n_pts, n_chunks, val_len, cam_dim)?;
        let actual_chunks = chunks.len();
        let pt_chunk_sz = n_pts.div_ceil(actual_chunks).max(1);

        let mut u_diag = vec![0.0_f64; cam_dim];
        let mut rhs = vec![0.0_f64; cam_dim];
        let mut cand_poses = poses.to_vec();
        let mut cand_pts = points.to_vec();
        let loss = self.loss;

        for lm_iter in 0..self.max_iterations {
            let poses_ref: &[CameraPose] = poses;
            let pts_ref: &[Vector3<f64>] = points;
            let cam_val = *cam;

            if actual_chunks == 1 {
                let (layout, vals) = reduced.split_layout_and_values_mut();
                let inp = SharedChunkInputs {
                    cam: &cam_val,
                    poses: poses_ref,
                    points: pts_ref,
                    fixed_cameras,
                    optimize_param,
                    intr_off,
                    pt_csr: &pt_csr,
                    layout,
                    loss,
                    lambda,
                };
                let c0 = &mut chunks[0];
                let mut out = ChunkOutputs {
                    p_start: c0.p_start,
                    p_end: c0.p_end,
                    vals,
                    u_diag: &mut u_diag,
                    rhs: &mut rhs,
                    pt_inv_gp: &mut c0.pt_inv_gp,
                    w_tmp: &mut c0.w_tmp,
                };
                if let Err(msg) = Self::assemble_shared_intrinsics_chunk(&inp, &mut out) {
                    return Err(TheiaError::Numerical(msg));
                }
            } else {
                let inp = SharedChunkInputs {
                    cam: &cam_val,
                    poses: poses_ref,
                    points: pts_ref,
                    fixed_cameras,
                    optimize_param,
                    intr_off,
                    pt_csr: &pt_csr,
                    layout: reduced.layout(),
                    loss,
                    lambda,
                };
                moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
                    &mut chunks,
                    1,
                    |_, sl| {
                        let c = &mut sl[0];
                        let mut out = c.as_outputs();
                        c.err = Self::assemble_shared_intrinsics_chunk(&inp, &mut out).err();
                    },
                );
                if let Some(msg) = chunks.iter().find_map(|c| c.err) {
                    return Err(TheiaError::Numerical(msg));
                }
                let dst_vals = reduced.values_mut();
                dst_vals.fill(0.0);
                u_diag.fill(0.0);
                rhs.fill(0.0);
                for c in &chunks {
                    for (dst, &src) in dst_vals.iter_mut().zip(&c.vals) {
                        *dst += src;
                    }
                    for (dst, &src) in u_diag.iter_mut().zip(&c.u_diag) {
                        *dst += src;
                    }
                    for (dst, &src) in rhs.iter_mut().zip(&c.rhs) {
                        *dst += src;
                    }
                }
            }

            if let Some((f0, w_f)) = focal_weight {
                cam.write_params(&mut cur_params[..n_p]);
                let (layout, vals) = reduced.split_layout_and_values_mut();
                for a in 0..focal_end {
                    if optimize_param[a] {
                        layout.add_intr_sym(vals, intr_off, a, a, w_f);
                        u_diag[intr_off + a] += w_f;
                        rhs[intr_off + a] += w_f * (f0 - cur_params[a]);
                    }
                }
            }

            reduced.apply_damping_and_fixed(
                &DampingSpec {
                    fixed_cameras,
                    intr_off,
                    optimize_param,
                    u_diag: &u_diag,
                    lambda,
                },
                &mut rhs,
            );

            let Some(dc) = reduced
                .solve(&self.solver, &rhs, lm_iter, &mut solver_scratch)
                .filter(|v| v.iter().all(|x| x.is_finite()))
            else {
                lambda = (lambda * nu).min(1e9);
                nu = (nu * 2.0).min(1e6);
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
            let focal_out_of_bounds = prior
                .focal_prior
                .filter(|&f0| f0.is_finite() && f0 > 0.0)
                .is_some_and(|f0| {
                    let (lo, hi) = prior.focal_bounds_rel;
                    lo.is_finite()
                        && hi.is_finite()
                        && lo >= 0.0
                        && lo <= hi
                        && (0..focal_end).any(|a| {
                            optimize_param[a]
                                && (cand_params[a] < f0 * lo || cand_params[a] > f0 * hi)
                        })
                });
            let max_k = prior.max_radial_k.abs();
            let radial_out_of_bounds = max_k.is_finite()
                && (dist_start..n_p).any(|a| optimize_param[a] && cand_params[a].abs() > max_k);
            if focal_out_of_bounds || radial_out_of_bounds {
                lambda = (lambda * nu).min(1e9);
                nu = (nu * 2.0).min(1e6);
                continue;
            }
            let Ok(cand_cam) = cam.with_params(&cand_params[..n_p]) else {
                lambda = (lambda * nu).min(1e9);
                nu = (nu * 2.0).min(1e6);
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

            // Matrix-free in-place parallel back-substitution including shared-intrinsics term:
            //   W_{o,p}^T dc_i + W_{k,p}^T dk = wt * J_pt^T * (J_cam * dc_i + J_k * dk)
            let dc_ref: &[f64] = &dc;
            let chunks_ref: &[ChunkScratch] = &chunks;
            let pt_csr_ref: &PointObsCsr = &pt_csr;
            let update_chunk = |ci: usize, out_slice: &mut [Vector3<f64>]| {
                let c = &chunks_ref[ci];
                for (local_i, dst) in out_slice.iter_mut().enumerate() {
                    let p_idx = c.p_start + local_i;
                    let pw = pts_ref[p_idx];
                    let slice = &pt_csr_ref.obs[pt_csr_ref.off[p_idx]..pt_csr_ref.off[p_idx + 1]];
                    if slice.is_empty() {
                        *dst = pw;
                        continue;
                    }
                    let (vi, mut sum, _) = c.pt_inv_gp[local_i];
                    for o in slice {
                        let pose = poses_ref[o.camera_idx];
                        let p_rot = pose.r * pw;
                        let q = p_rot + pose.t;
                        let (Some(proj), Some((jp, jk_raw))) =
                            (cam_val.project(q), cam_val.project_jacobian(q))
                        else {
                            continue;
                        };
                        let (_, [w00, w01, w11]) =
                            loss.triggs_weight_2x2(o.uv.x - proj.x, o.uv.y - proj.y);
                        let (mut jdc0, mut jdc1) = (0.0_f64, 0.0_f64);
                        if !fixed_cameras[o.camera_idx] {
                            let off = o.camera_idx * 6;
                            let dw = Vector3::new(dc_ref[off], dc_ref[off + 1], dc_ref[off + 2]);
                            let dt =
                                Vector3::new(dc_ref[off + 3], dc_ref[off + 4], dc_ref[off + 5]);
                            let dq = dw.cross(p_rot) + dt;
                            jdc0 += jp[(0, 0)] * dq.x + jp[(0, 1)] * dq.y + jp[(0, 2)] * dq.z;
                            jdc1 += jp[(1, 0)] * dq.x + jp[(1, 1)] * dq.y + jp[(1, 2)] * dq.z;
                        }
                        for a in 0..n_p {
                            if optimize_param[a] {
                                let dk = dc_ref[intr_off + a];
                                jdc0 += jk_raw[a] * dk;
                                jdc1 += jk_raw[n_p + a] * dk;
                            }
                        }
                        let wjdc =
                            FixedVector::new([w00 * jdc0 + w01 * jdc1, w01 * jdc0 + w11 * jdc1]);
                        let j_pt = jp * pose.r;
                        sum -= j_pt.transpose() * wjdc;
                    }
                    let dp = vi * sum;
                    *dst = pw + Vector3::new(dp[0], dp[1], dp[2]);
                }
            };
            if actual_chunks == 1 {
                update_chunk(0, &mut cand_pts);
            } else {
                moirai::for_each_chunk_mut_enumerated_with::<moirai::Parallel, _, _>(
                    &mut cand_pts,
                    pt_chunk_sz,
                    update_chunk,
                );
            }

            let cand_eval = self
                .rms_and_cost_shared(&cand_cam, &cand_poses, &cand_pts, obs)
                .map(|(raw_cost, rms)| (raw_cost + focal_prior_cost(&cand_params[..n_p]), rms));
            if let Some((new_cost, new_rms)) = cand_eval
                && new_cost < cur_cost
            {
                let pred_red = Self::schur_predicted_reduction(
                    &dc, &rhs, &u_diag, &chunks, points, &cand_pts, lambda,
                );
                let rho = if pred_red > 1e-18 {
                    (cur_cost - new_cost) / pred_red
                } else {
                    1.0
                };
                let dp_sq: f64 = cand_pts
                    .iter()
                    .zip(points.iter())
                    .map(|(a, b)| (*a - *b).norm_squared())
                    .sum();
                *cam = cand_cam;
                poses.copy_from_slice(&cand_poses);
                points.copy_from_slice(&cand_pts);
                cur_cost = new_cost;
                cur_rms = new_rms;
                let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).clamp(1.0 / 3.0, 2.0);
                lambda = (lambda * factor).max(1e-10);
                nu = 4.0;
                accepted += 1;
                let dc_sq: f64 = dc.iter().map(|v| v * v).sum();
                if (dc_sq + dp_sq).sqrt() < 1e-8 {
                    break;
                }
            } else {
                lambda = (lambda * nu).min(1e9);
                nu = (nu * 2.0).min(1e6);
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
    use theia_core::{HuberLoss, Pinhole, SimpleRadial};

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

    fn make_self_cal_rig() -> (Vec<CameraPose>, Vec<Vector3<f64>>) {
        let poses = vec![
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
        (poses, pts)
    }

    fn project_rig_obs<C: CameraModel<f64>>(
        cam: &C,
        poses: &[CameraPose],
        pts: &[Vector3<f64>],
    ) -> Vec<BaObservation> {
        let mut obs = Vec::new();
        for (ci, p) in poses.iter().enumerate() {
            for (pi, &x) in pts.iter().enumerate() {
                if let Some(uv) = cam.project(p.transform_point(x)) {
                    obs.push(BaObservation {
                        camera_idx: ci,
                        point_idx: pi,
                        uv: Vector2::new(uv.x, uv.y),
                    });
                }
            }
        }
        obs
    }

    #[test]
    fn joint_intrinsic_ba_self_calibrates_simple_radial() {
        let gt_cam = SimpleRadial::try_new(1200.0, 640.0, 480.0, -0.08).unwrap();
        let (poses_init, pts_init) = make_self_cal_rig();
        let obs = project_rig_obs(&gt_cam, &poses_init, &pts_init);
        let fixed = [true, false, false, false];
        let mask = [true, false, false, true];
        for solver_kind in 0..3 {
            let mut est_cam = SimpleRadial::try_new(1080.0, 640.0, 480.0, 0.0).unwrap();
            let mut poses = poses_init.clone();
            let mut pts = pts_init.clone();
            let rep = match solver_kind {
                0 => BundleAdjuster::new(HuberLoss { delta: 5.0 }, DenseCholesky, 30)
                    .optimize_shared_intrinsics_masked(
                        &mut est_cam,
                        &mut poses,
                        &mut pts,
                        &obs,
                        &fixed,
                        &mask,
                    )
                    .unwrap(),
                1 => BundleAdjuster::new(HuberLoss { delta: 5.0 }, SparseLu, 30)
                    .optimize_shared_intrinsics_masked(
                        &mut est_cam,
                        &mut poses,
                        &mut pts,
                        &obs,
                        &fixed,
                        &mask,
                    )
                    .unwrap(),
                _ => BundleAdjuster::new(HuberLoss { delta: 5.0 }, IterativePcg::default(), 30)
                    .optimize_shared_intrinsics_masked(
                        &mut est_cam,
                        &mut poses,
                        &mut pts,
                        &obs,
                        &fixed,
                        &mask,
                    )
                    .unwrap(),
            };
            assert!(
                rep.final_rms_px < 0.05,
                "solver={solver_kind} rms={}",
                rep.final_rms_px
            );
            assert!(
                (est_cam.f - 1200.0).abs() < 2.0,
                "solver={solver_kind} expected f~1200, got {}",
                est_cam.f
            );
            assert!(
                (est_cam.k1 - (-0.08)).abs() < 0.01,
                "solver={solver_kind} expected k1~-0.08, got {}",
                est_cam.k1
            );
        }
    }

    #[test]
    fn joint_intrinsic_ba_self_calibrates_brown_conrady() {
        use theia_core::BrownConrady;
        let gt_bc =
            BrownConrady::try_new(950.0, 955.0, 512.0, 384.0, -0.06, 0.02, 0.0, 0.0, 0.0).unwrap();
        let (mut poses, mut pts) = make_self_cal_rig();
        let bc_obs = project_rig_obs(&gt_bc, &poses, &pts);
        let fixed = [true, false, false, false];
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

    #[test]
    fn fixed_camera_only_points_are_refined_during_ba() {
        let cam = Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.18, 0.0)),
                Vector3::new(-0.9, 0.0, 0.1),
            ),
        ];
        let gt_pts = [
            Vector3::new(-0.6, -0.4, 4.0),
            Vector3::new(0.7, 0.5, 4.5),
            Vector3::new(0.1, -0.3, 3.8),
        ];
        let mut obs = Vec::new();
        for (ci, p) in poses.iter().enumerate() {
            for (pi, &pt) in gt_pts.iter().enumerate() {
                let uv = cam.project(p.transform_point(pt)).unwrap();
                obs.push(BaObservation {
                    camera_idx: ci,
                    point_idx: pi,
                    uv: Vector2::new(uv.x, uv.y),
                });
            }
        }
        let mut p_arr = poses;
        let mut noisy_pts: Vec<_> = gt_pts
            .iter()
            .map(|&p| p + Vector3::new(0.12, -0.09, 0.15))
            .collect();
        // Both cameras are fixed: points observed only by fixed cameras MUST still converge!
        let rep = BundleAdjuster::new(HuberLoss { delta: 4.0 }, DenseCholesky, 25)
            .optimize_with_fixed_cameras(&cam, &mut p_arr, &mut noisy_pts, &obs, &[true, true])
            .unwrap();
        assert!(rep.final_rms_px < 1e-5, "rms={}", rep.final_rms_px);
        for (est, gt) in noisy_pts.iter().zip(&gt_pts) {
            assert!((*est - *gt).norm() < 1e-4, "err={}", (*est - *gt).norm());
        }
        // Verify sparse CSR path also refines fixed-camera-only points identically.
        let mut p_arr_sp = poses;
        let mut noisy_pts_sp: Vec<_> = gt_pts
            .iter()
            .map(|&p| p + Vector3::new(0.12, -0.09, 0.15))
            .collect();
        let rep_sp = BundleAdjuster::new(HuberLoss { delta: 4.0 }, SparseLu, 25)
            .optimize_with_fixed_cameras(
                &cam,
                &mut p_arr_sp,
                &mut noisy_pts_sp,
                &obs,
                &[true, true],
            )
            .unwrap();
        assert!(
            rep_sp.final_rms_px < 1e-5,
            "sparse rms={}",
            rep_sp.final_rms_px
        );
    }

    #[test]
    fn sparse_csr_ring_ba_converges_cleanly_on_many_cameras() {
        // 36-camera sparse ring (each 3-D point observed by only 3 adjacent cameras -> ~15% CSR density).
        let cam = Pinhole::try_new(700.0, 700.0, 320.0, 240.0).unwrap();
        let n_cams = 36usize;
        let radius = 5.0_f64;
        let mut gt_poses = Vec::with_capacity(n_cams);
        for ci in 0..n_cams {
            let theta = 2.0 * core::f64::consts::PI * (ci as f64) / (n_cams as f64);
            let center = Vector3::new(radius * theta.cos(), 0.0, radius * theta.sin());
            let fwd = (-center).normalize();
            let up_ref = Vector3::new(0.0, -1.0, 0.0);
            let right = up_ref.cross(fwd).normalize();
            let down = fwd.cross(right);
            let r = FixedMatrix::from_rows([
                [right.x, right.y, right.z],
                [down.x, down.y, down.z],
                [fwd.x, fwd.y, fwd.z],
            ]);
            gt_poses.push(CameraPose::new(r, -(r * center)));
        }
        let mut gt_pts = Vec::new();
        let mut obs = Vec::new();
        for ci in 0..n_cams {
            let theta = 2.0 * core::f64::consts::PI * (ci as f64) / (n_cams as f64);
            for k in 0..4 {
                let r_pt = 0.8 + 0.25 * f64::from(k);
                let y_pt = -0.6 + 0.4 * f64::from(k);
                let a = theta + 0.06 * f64::from(k - 1);
                let pw = Vector3::new(r_pt * a.cos(), y_pt, r_pt * a.sin());
                let pi = gt_pts.len();
                let mut vis = Vec::new();
                for off in [n_cams - 1, 0, 1] {
                    let cj = (ci + off) % n_cams;
                    if let Some(uv) = cam.project(gt_poses[cj].transform_point(pw)) {
                        vis.push((cj, uv));
                    }
                }
                if vis.len() >= 2 {
                    gt_pts.push(pw);
                    for (cj, uv) in vis {
                        obs.push(BaObservation {
                            camera_idx: cj,
                            point_idx: pi,
                            uv: Vector2::new(uv.x, uv.y),
                        });
                    }
                }
            }
        }
        let mut fixed = vec![false; n_cams];
        fixed[0] = true;
        fixed[1] = true;
        let noisy_poses: Vec<CameraPose> = gt_poses
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if fixed[i] {
                    *p
                } else {
                    CameraPose::new(
                        so3_exp(Vector3::new(0.005, -0.005, 0.004)) * p.r,
                        p.t + Vector3::new(0.02 * (i as f64).sin(), 0.015, -0.02),
                    )
                }
            })
            .collect();
        let noisy_pts: Vec<Vector3<f64>> = gt_pts
            .iter()
            .enumerate()
            .map(|(i, &p)| p + Vector3::new(0.02 * (i as f64).cos(), -0.015, 0.02))
            .collect();

        let mut p_lu = noisy_poses.clone();
        let mut x_lu = noisy_pts.clone();
        let rep_lu = BundleAdjuster::new(HuberLoss { delta: 4.0 }, SparseLu, 20)
            .optimize_with_fixed_cameras(&cam, &mut p_lu, &mut x_lu, &obs, &fixed)
            .unwrap();
        assert!(
            rep_lu.final_rms_px < 1e-4,
            "SparseLu rms={}",
            rep_lu.final_rms_px
        );

        let mut p_pcg = noisy_poses;
        let mut x_pcg = noisy_pts;
        let rep_pcg = BundleAdjuster::new(HuberLoss { delta: 4.0 }, IterativePcg::default(), 20)
            .optimize_with_fixed_cameras(&cam, &mut p_pcg, &mut x_pcg, &obs, &fixed)
            .unwrap();
        assert!(
            rep_pcg.final_rms_px < 1e-3,
            "IterativePcg rms={}",
            rep_pcg.final_rms_px
        );
    }

    #[test]
    fn single_chunk_direct_assembly_and_reused_scaled_csr_operator_scratch() {
        // 1. Verify single-chunk ChunkScratch keeps `vals` empty (0 bytes) and split-borrow writes
        // directly into ReducedSchur's value buffer.
        let obs = vec![
            BaObservation {
                camera_idx: 0,
                point_idx: 0,
                uv: Vector2::new(100.0, 100.0),
            },
            BaObservation {
                camera_idx: 1,
                point_idx: 0,
                uv: Vector2::new(120.0, 100.0),
            },
        ];
        let pt_csr = PointObsCsr::build(1, &obs).unwrap();
        let fixed = [true, false];
        let mut reduced = ReducedSchur::new::<SparseLu>(2, &fixed, 0, &[], &pt_csr).unwrap();
        let chunks = ChunkScratch::build_all(1, 1, reduced.val_len(), reduced.dim()).unwrap();
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].vals.is_empty());
        assert_eq!(chunks[0].vals.capacity(), 0);
        {
            let (layout, vals) = reduced.split_layout_and_values_mut();
            let blk = FixedMatrix::<f64, 6, 6>::identity();
            layout.add_cam_block(vals, 1, 1, &blk, 2.5);
        }
        assert_eq!(
            reduced
                .values_mut()
                .iter()
                .filter(|&&v| (v - 2.5).abs() < 1e-12)
                .count(),
            6
        );

        // 2. Verify CsrLinearOperator + BlockJacobi6x6Preconditioner satisfy M^{-1} (A x) = x
        // on a coupled 6×6 camera block plus 2×2 shared-intrinsics tail block.
        let dim = 8usize;
        let mut coo = CooMatrix::<f64>::new(dim, dim);
        for i in 0..6 {
            coo.push(i, i, 10.0 + i as f64);
            if i + 1 < 6 {
                coo.push(i, i + 1, 1.5);
                coo.push(i + 1, i, 1.5);
            }
        }
        coo.push(6, 6, 4.0);
        coo.push(6, 7, 1.0);
        coo.push(7, 6, 1.0);
        coo.push(7, 7, 9.0);
        let csr = coo.to_csr();
        let op = CsrLinearOperator { csr: &csr, dim };
        let precond = BlockJacobi6x6Preconditioner::from_csr(dim, &csr);
        let backend = LetoBackend::<f64>::default();
        let x = Array1::from_vec(dim, vec![1.0, -2.0, 0.5, 3.0, -1.5, 2.0, 0.25, -0.75]).unwrap();
        let mut ax = Array1::from_vec(dim, vec![0.0_f64; dim]).unwrap();
        let mut rec = Array1::from_vec(dim, vec![0.0_f64; dim]).unwrap();
        op.apply(&backend, x.view(), ax.view_mut()).unwrap();
        precond.apply(&backend, ax.view(), rec.view_mut()).unwrap();
        for i in 0..dim {
            assert!(
                (rec[i] - x[i]).abs() < 1e-12,
                "idx={i}: got {}, expected {}",
                rec[i],
                x[i]
            );
        }
    }

    #[test]
    fn block_jacobi_preconditioner_mixed_fixed_free_intrinsic_block() {
        // Mixed fixed/free 6-row block (simulating shared intrinsics with param[0] fixed and
        // param[1..6] active coupled to camera 0): must NOT trigger the fixed-camera diagonal fast
        // path and must satisfy M^{-1} (A_diag x) = x to machine precision.
        let dim_m = 12usize;
        let mut coo_m = CooMatrix::<f64>::new(dim_m, dim_m);
        for i in 0..6 {
            coo_m.push(i, i, 5.0 + i as f64);
        }
        coo_m.push(6, 6, 1.0);
        for i in 7..12 {
            coo_m.push(i, 0, -2.0);
            coo_m.push(0, i, -2.0);
            coo_m.push(i, i, 12.0 + (i - 7) as f64);
            if i + 1 < 12 {
                coo_m.push(i, i + 1, 1.25);
                coo_m.push(i + 1, i, 1.25);
            }
        }
        let csr_m = coo_m.to_csr();
        let pre_m = BlockJacobi6x6Preconditioner::from_csr(dim_m, &csr_m);
        let mut coo_diag = CooMatrix::<f64>::new(dim_m, dim_m);
        for i in 0..6 {
            coo_diag.push(i, i, 5.0 + i as f64);
        }
        coo_diag.push(6, 6, 1.0);
        for i in 7..12 {
            coo_diag.push(i, i, 12.0 + (i - 7) as f64);
            if i + 1 < 12 {
                coo_diag.push(i, i + 1, 1.25);
                coo_diag.push(i + 1, i, 1.25);
            }
        }
        let csr_diag = coo_diag.to_csr();
        let op_diag = CsrLinearOperator {
            csr: &csr_diag,
            dim: dim_m,
        };
        let backend = LetoBackend::<f64>::default();
        let xm = Array1::from_vec(
            dim_m,
            vec![
                1.0, -1.0, 2.0, -0.5, 0.75, 1.5, 3.0, -2.0, 0.5, 1.25, -0.8, 2.2,
            ],
        )
        .unwrap();
        let mut axm = Array1::from_vec(dim_m, vec![0.0_f64; dim_m]).unwrap();
        let mut recm = Array1::from_vec(dim_m, vec![0.0_f64; dim_m]).unwrap();
        op_diag.apply(&backend, xm.view(), axm.view_mut()).unwrap();
        pre_m.apply(&backend, axm.view(), recm.view_mut()).unwrap();
        for i in 0..dim_m {
            assert!(
                (recm[i] - xm[i]).abs() < 1e-12,
                "mixed fixed/free block idx={i}: got {}, expected {}",
                recm[i],
                xm[i]
            );
        }
    }

    #[test]
    fn block_csr_schur_lut_boundary_512_vs_513() {
        // Verify BlockCsrSchur LUT boundary (n_cams = 512 uses u16 blk_lut, n_cams = 513 uses
        // binary-search fallback) produces identical block scatter-adds and damping.
        for n_cams in [512usize, 513usize] {
            let mut obs_ring = Vec::with_capacity(n_cams * 2);
            for c in 0..n_cams {
                obs_ring.push(BaObservation {
                    camera_idx: c,
                    point_idx: c,
                    uv: Vector2::new(100.0, 100.0),
                });
                obs_ring.push(BaObservation {
                    camera_idx: (c + 1) % n_cams,
                    point_idx: c,
                    uv: Vector2::new(110.0, 100.0),
                });
            }
            let pt_csr = PointObsCsr::build(n_cams, &obs_ring).unwrap();
            let mut fixed_r = vec![false; n_cams];
            fixed_r[0] = true;
            let schur = BlockCsrSchur::build(n_cams, &fixed_r, 0, &[], &pt_csr).unwrap();
            assert_eq!(!schur.blk_lut.is_empty(), n_cams <= 512);
            let mut reduced = ReducedSchur::Sparse(Box::new(schur));
            {
                let (layout, vals) = reduced.split_layout_and_values_mut();
                let eye = FixedMatrix::<f64, 6, 6>::identity();
                layout.add_cam_block(vals, 1, 2, &eye, 3.0);
                layout.add_cam_block(vals, 2, 1, &eye, 3.0);
                layout.add_cam_block(vals, n_cams - 1, n_cams - 1, &eye, 7.0);
            }
            let u_diag = vec![2.0_f64; n_cams * 6];
            let mut rhs = vec![1.0_f64; n_cams * 6];
            let spec = DampingSpec {
                fixed_cameras: &fixed_r,
                intr_off: n_cams * 6,
                optimize_param: &[],
                u_diag: &u_diag,
                lambda: 0.5,
            };
            if let ReducedSchur::Sparse(ref mut s) = reduced {
                s.apply_damping_and_fixed(&spec, &mut rhs);
                let (vals, cols, rp) = s.csr.as_parts();
                let last_row = (n_cams - 1) * 6;
                let diag_val = (rp[last_row]..rp[last_row + 1])
                    .find(|&p| cols[p] == last_row)
                    .map(|p| vals[p])
                    .unwrap();
                assert!(
                    (diag_val - 8.5).abs() < 1e-12,
                    "n_cams={n_cams}: diag={diag_val}"
                );
            }
        }
    }

    #[test]
    fn intrinsic_prior_guards_near_planar_runaway_and_recovers_3d_orbit() {
        // 1. Near-planar low-parallax scene with noisy observations: prior prevents focal runaway.
        let gt_planar_cam = SimpleRadial::try_new(1000.0, 640.0, 480.0, 0.0).unwrap();
        let planar_poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.02, 0.0)),
                Vector3::new(0.18, 0.0, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.02, 0.0)),
                Vector3::new(-0.18, 0.0, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.015, 0.0, 0.0)),
                Vector3::new(0.0, -0.14, 0.01),
            ),
        ];
        let mut planar_pts = Vec::new();
        for ix in -2_i32..=2 {
            for iy in -2_i32..=2 {
                // Nearly planar wall at z = 6.0 m with tiny depth relief.
                let z = 6.0 + 0.01 * f64::from((ix * 3 + iy) % 3);
                planar_pts.push(Vector3::new(f64::from(ix) * 0.5, f64::from(iy) * 0.4, z));
            }
        }
        let mut planar_obs = project_rig_obs(&gt_planar_cam, &planar_poses, &planar_pts);
        for (k, o) in planar_obs.iter_mut().enumerate() {
            // Deterministic symmetric pixel noise to excite focal-depth ambiguity.
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            o.uv.x += sign * 0.4;
            o.uv.y -= sign * 0.3;
        }
        let fixed = [true, false, false, false];
        let mask = [true, false, false, true];
        let prior = IntrinsicPrior {
            focal_prior: Some(1000.0),
            focal_sigma_rel: 0.35,
            focal_bounds_rel: (0.5, 2.0),
            max_radial_k: 0.5,
        };
        let mut reg_cam = SimpleRadial::try_new(1000.0, 640.0, 480.0, 0.0).unwrap();
        let mut p_reg = planar_poses.to_vec();
        let mut x_reg = planar_pts;
        let _ = BundleAdjuster::new(HuberLoss { delta: 5.0 }, DenseCholesky, 30)
            .optimize_shared_intrinsics_with_prior(
                &mut reg_cam,
                &mut p_reg,
                &mut x_reg,
                &planar_obs,
                &fixed,
                &mask,
                prior,
            )
            .unwrap();
        assert!(
            (500.0..=2000.0).contains(&reg_cam.f),
            "focal escaped bounds: {}",
            reg_cam.f
        );
        assert!(
            (reg_cam.f - 1000.0).abs() < 250.0,
            "focal drifted excessively on near-planar scene: {}",
            reg_cam.f
        );
        assert!(
            reg_cam.k1.abs() <= 0.5,
            "radial k1 escaped guard: {}",
            reg_cam.k1
        );

        // 2. Well-conditioned 3-D orbit starting at +10% wrong focal length still recovers ground truth.
        let gt_cam = SimpleRadial::try_new(1000.0, 640.0, 480.0, -0.06).unwrap();
        let (mut orbit_poses, mut orbit_pts) = make_self_cal_rig();
        let orbit_obs = project_rig_obs(&gt_cam, &orbit_poses, &orbit_pts);
        let mut est_cam = SimpleRadial::try_new(1100.0, 640.0, 480.0, 0.0).unwrap();
        let orbit_prior = IntrinsicPrior {
            focal_prior: Some(1100.0),
            focal_sigma_rel: 0.35,
            focal_bounds_rel: (0.5, 2.0),
            max_radial_k: 0.5,
        };
        let rep = BundleAdjuster::new(HuberLoss { delta: 5.0 }, DenseCholesky, 30)
            .optimize_shared_intrinsics_with_prior(
                &mut est_cam,
                &mut orbit_poses,
                &mut orbit_pts,
                &orbit_obs,
                &fixed,
                &mask,
                orbit_prior,
            )
            .unwrap();
        assert!(rep.final_rms_px < 0.05, "orbit rms={}", rep.final_rms_px);
        assert!(
            (est_cam.f - 1000.0).abs() < 5.0,
            "expected f~1000 despite prior at 1100, got {}",
            est_cam.f
        );
        assert!(
            (est_cam.k1 - (-0.06)).abs() < 0.01,
            "expected k1~-0.06, got {}",
            est_cam.k1
        );
    }
}
