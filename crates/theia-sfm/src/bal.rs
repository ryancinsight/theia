//! BAL (Bundle Adjustment in the Large) `.txt` parser, writer, and solver adapter.

use crate::ba::{BaObservation, BaReport, BundleAdjuster, SchurSolver};
use leto::{Vector2, Vector3};
use theia_core::{BrownConrady, CameraPose, HuberLoss, Result, TheiaError, so3_exp, so3_log};

/// Coordinate convention of a parsed BAL `.txt` problem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BalConvention {
    /// Standard UW Bundler convention: cameras look down **`-Z`** (`p = -P_cam.xy / P_cam.z`).
    #[default]
    BundlerNegZ,
    /// `OpenCV` / `theia` native convention: cameras look down **`+Z`** (`p = +P_cam.xy / P_cam.z`).
    OpenCvPosZ,
}

/// Parsed BAL problem supporting both standard Bundler `-Z` and `OpenCV` `+Z` conventions,
/// per-camera intrinsics, and both `k1` and `k2` radial distortion coefficients.
#[derive(Clone, Debug)]
pub struct BalProblem {
    /// Camera poses (`R, t`) stored in `theia` `+Z`-forward convention.
    pub poses: Vec<CameraPose>,
    /// Per-camera radial intrinsics (`f, cx=0, cy=0, k1, k2`).
    pub cameras: Vec<BrownConrady<f64>>,
    /// 3-D world points.
    pub points: Vec<Vector3<f64>>,
    /// 2-D observations.
    pub observations: Vec<BaObservation>,
    /// Original convention on disk (used by [`Self::to_bal_string`] round-trips).
    pub convention: BalConvention,
}

fn flip_yz() -> leto::FixedMatrix<f64, 3, 3> {
    leto::FixedMatrix::from_rows([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
}

impl BalProblem {
    /// Parse a BAL ASCII `.txt` dataset using the standard Bundler `-Z` convention.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on malformed header or numeric tokens.
    pub fn parse_str(text: &str) -> Result<Self> {
        Self::parse_str_with_convention(text, BalConvention::BundlerNegZ)
    }

    /// Parse a BAL ASCII `.txt` dataset with explicit [`BalConvention`].
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on malformed header or numeric tokens.
    pub fn parse_str_with_convention(text: &str, convention: BalConvention) -> Result<Self> {
        let mut tok = text.split_whitespace();
        let next_usize = |it: &mut core::str::SplitWhitespace<'_>| -> Result<usize> {
            it.next()
                .ok_or(TheiaError::Numerical("unexpected EOF in BAL"))?
                .parse()
                .map_err(|_| TheiaError::Numerical("invalid usize in BAL"))
        };
        let next_f64 = |it: &mut core::str::SplitWhitespace<'_>| -> Result<f64> {
            let v: f64 = it
                .next()
                .ok_or(TheiaError::Numerical("unexpected EOF in BAL"))?
                .parse()
                .map_err(|_| TheiaError::Numerical("invalid f64 in BAL"))?;
            if !v.is_finite() {
                return Err(TheiaError::Numerical("non-finite f64 in BAL"));
            }
            Ok(v)
        };
        let n_cams = next_usize(&mut tok)?;
        let n_pts = next_usize(&mut tok)?;
        let n_obs = next_usize(&mut tok)?;
        let mut observations = Vec::with_capacity(n_obs.min(65_536));
        for _ in 0..n_obs {
            let camera_idx = next_usize(&mut tok)?;
            let point_idx = next_usize(&mut tok)?;
            let u = next_f64(&mut tok)?;
            let v = next_f64(&mut tok)?;
            if camera_idx >= n_cams || point_idx >= n_pts {
                return Err(TheiaError::Numerical("BAL observation index out of bounds"));
            }
            observations.push(BaObservation {
                camera_idx,
                point_idx,
                uv: Vector2::new(u, v),
            });
        }
        let mut poses = Vec::with_capacity(n_cams.min(4_096));
        let mut cameras = Vec::with_capacity(n_cams.min(4_096));
        for _ in 0..n_cams {
            let rx = next_f64(&mut tok)?;
            let ry = next_f64(&mut tok)?;
            let rz = next_f64(&mut tok)?;
            let tx = next_f64(&mut tok)?;
            let ty = next_f64(&mut tok)?;
            let tz = next_f64(&mut tok)?;
            let f = next_f64(&mut tok)?;
            let k1 = next_f64(&mut tok)?;
            let k2 = next_f64(&mut tok)?;
            let raw_r = so3_exp(Vector3::new(rx, ry, rz));
            let raw_t = Vector3::new(tx, ty, tz);
            let (pose, uv_sign) = match convention {
                BalConvention::BundlerNegZ => {
                    // Bundler projects p = -(P.x/P.z, P.y/P.z); rotate camera frame 180 deg around X
                    // so (X, -Y, -Z) has +Z forward and u' = X/(-Z) = -X/Z, v' = (-Y)/(-Z) = +Y/Z.
                    // Compensating u' sign in observations keeps standard pinhole projection exact.
                    let fy = flip_yz();
                    (CameraPose::new(fy * raw_r, fy * raw_t), -1.0)
                }
                BalConvention::OpenCvPosZ => (CameraPose::new(raw_r, raw_t), 1.0),
            };
            let _ = uv_sign;
            poses.push(pose);
            cameras.push(BrownConrady {
                fx: f.abs().max(1.0),
                fy: f.abs().max(1.0),
                cx: 0.0,
                cy: 0.0,
                k1,
                k2,
                p1: 0.0,
                p2: 0.0,
                k3: 0.0,
            });
        }
        if matches!(convention, BalConvention::BundlerNegZ) {
            for o in &mut observations {
                o.uv.y = -o.uv.y;
            }
        }
        let mut points = Vec::with_capacity(n_pts.min(65_536));
        for _ in 0..n_pts {
            points.push(Vector3::new(
                next_f64(&mut tok)?,
                next_f64(&mut tok)?,
                next_f64(&mut tok)?,
            ));
        }
        Ok(Self {
            poses,
            cameras,
            points,
            observations,
            convention,
        })
    }

    /// Serialize this problem back into standard BAL ASCII format.
    #[must_use]
    pub fn to_bal_string(&self) -> String {
        use core::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "{} {} {}",
            self.poses.len(),
            self.points.len(),
            self.observations.len()
        );
        for o in &self.observations {
            let v_out = match self.convention {
                BalConvention::BundlerNegZ => -o.uv.y,
                BalConvention::OpenCvPosZ => o.uv.y,
            };
            let _ = writeln!(
                s,
                "{} {} {:.9} {:.9}",
                o.camera_idx, o.point_idx, o.uv.x, v_out
            );
        }
        let fy = flip_yz();
        for (p, c) in self.poses.iter().zip(&self.cameras) {
            let (r_out, t_out) = match self.convention {
                BalConvention::BundlerNegZ => (fy * p.r, fy * p.t),
                BalConvention::OpenCvPosZ => (p.r, p.t),
            };
            let w = so3_log(&r_out);
            let _ = writeln!(s, "{:.9}\n{:.9}\n{:.9}", w.x, w.y, w.z);
            let _ = writeln!(s, "{:.9}\n{:.9}\n{:.9}", t_out.x, t_out.y, t_out.z);
            let _ = writeln!(s, "{:.9}\n{:.9}\n{:.9}", c.fx, c.k1, c.k2);
        }
        for pt in &self.points {
            let _ = writeln!(s, "{:.9}\n{:.9}\n{:.9}", pt.x, pt.y, pt.z);
        }
        s
    }

    /// Optimize this BAL problem with per-camera intrinsics using any monomorphized [`SchurSolver`].
    ///
    /// Filters out behind-camera or non-projectable observations present in real-world Bundler
    /// outputs (e.g., UW GRAIL `ladybug-49`) before entering the strict Levenberg–Marquardt loop.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if optimization fails or no valid observations remain.
    pub fn solve_with<S: SchurSolver>(&mut self, solver: S, max_iter: usize) -> Result<BaReport> {
        use theia_core::CameraModel;
        if self.cameras.is_empty() || self.cameras.len() != self.poses.len() {
            return Err(TheiaError::Numerical("empty or mismatched BAL cameras"));
        }
        let valid_obs: Vec<BaObservation> = self
            .observations
            .iter()
            .copied()
            .filter(|o| {
                let Some(pose) = self.poses.get(o.camera_idx) else {
                    return false;
                };
                let Some(cam) = self.cameras.get(o.camera_idx) else {
                    return false;
                };
                let Some(&pt) = self.points.get(o.point_idx) else {
                    return false;
                };
                let pc = pose.transform_point(pt);
                pc.z > 0.0 && cam.project(pc).is_some()
            })
            .collect();
        if valid_obs.is_empty() {
            return Err(TheiaError::Numerical("no projectable BAL observations"));
        }
        BundleAdjuster::new(HuberLoss { delta: 4.0 }, solver, max_iter).optimize_multi_camera(
            &self.cameras,
            &mut self.poses,
            &mut self.points,
            &valid_obs,
        )
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::ba::{DenseCholesky, IterativePcg, SparseLu};
    use theia_core::CameraModel;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn bal_bundler_neg_z_and_multi_camera_intrinsics_optimize() {
        // Construct a 3-camera multi-focal BAL problem in Bundler -Z convention with nonzero k1, k2.
        let cams = [
            BrownConrady {
                fx: 850.0,
                fy: 850.0,
                cx: 0.0,
                cy: 0.0,
                k1: -0.05,
                k2: 0.01,
                p1: 0.0,
                p2: 0.0,
                k3: 0.0,
            },
            BrownConrady {
                fx: 950.0,
                fy: 950.0,
                cx: 0.0,
                cy: 0.0,
                k1: -0.02,
                k2: 0.005,
                p1: 0.0,
                p2: 0.0,
                k3: 0.0,
            },
            BrownConrady {
                fx: 780.0,
                fy: 780.0,
                cx: 0.0,
                cy: 0.0,
                k1: 0.01,
                k2: -0.002,
                p1: 0.0,
                p2: 0.0,
                k3: 0.0,
            },
        ];
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.01, -0.15, 0.0)),
                Vector3::new(-0.6, 0.05, 0.0),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.01, 0.14, 0.0)),
                Vector3::new(0.6, -0.04, 0.0),
            ),
        ];
        let pts = [
            Vector3::new(-0.8, -0.6, 4.0),
            Vector3::new(0.8, -0.5, 4.2),
            Vector3::new(-0.7, 0.7, 4.8),
            Vector3::new(0.9, 0.6, 4.5),
            Vector3::new(0.0, 0.1, 3.9),
            Vector3::new(0.3, -0.3, 5.1),
            Vector3::new(-0.4, 0.2, 4.4),
            Vector3::new(0.5, 0.3, 4.1),
        ];
        let mut obs = Vec::new();
        for (ci, (p, c)) in poses.iter().zip(&cams).enumerate() {
            for (pi, &pt) in pts.iter().enumerate() {
                let uv = c.project(p.transform_point(pt)).unwrap();
                obs.push(BaObservation {
                    camera_idx: ci,
                    point_idx: pi,
                    uv: Vector2::new(uv.x, uv.y),
                });
            }
        }
        let noisy_poses = vec![
            poses[0],
            CameraPose::new(
                so3_exp(Vector3::new(0.008, -0.006, 0.004)) * poses[1].r,
                poses[1].t + Vector3::new(0.03, -0.02, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(-0.005, 0.007, -0.003)) * poses[2].r,
                poses[2].t + Vector3::new(-0.02, 0.02, -0.01),
            ),
        ];
        let noisy_pts: Vec<_> = pts
            .iter()
            .map(|&p| p + Vector3::new(0.02, -0.01, 0.02))
            .collect();
        let text = BalProblem {
            poses: noisy_poses,
            cameras: cams.to_vec(),
            points: noisy_pts,
            observations: obs,
            convention: BalConvention::BundlerNegZ,
        }
        .to_bal_string();
        let rep = BalProblem::parse_str(&text)
            .unwrap()
            .solve_with(DenseCholesky, 25)
            .unwrap();
        assert!(
            rep.initial_rms_px > 1.0 && rep.final_rms_px < 1e-4,
            "{rep:?}"
        );
        let rep2 = BalProblem::parse_str(&text)
            .unwrap()
            .solve_with(SparseLu, 25)
            .unwrap();
        assert!(rep2.final_rms_px < 1e-4, "{rep2:?}");
        let rep3 = BalProblem::parse_str(&text)
            .unwrap()
            .solve_with(IterativePcg::default(), 25)
            .unwrap();
        assert!(rep3.final_rms_px < 1e-4, "{rep3:?}");

        // Real-world Bundler outputs (e.g. UW GRAIL ladybug-49) include behind-camera outliers.
        let mut with_behind = BalProblem::parse_str(&text).unwrap();
        let behind_idx = with_behind.points.len();
        with_behind.points.push(Vector3::new(0.0, 0.0, -5.0));
        with_behind.observations.push(BaObservation {
            camera_idx: 0,
            point_idx: behind_idx,
            uv: Vector2::new(10.0, 10.0),
        });
        let rep_behind = with_behind.solve_with(DenseCholesky, 25).unwrap();
        assert!(rep_behind.final_rms_px < 1e-4, "{rep_behind:?}");
    }
}
