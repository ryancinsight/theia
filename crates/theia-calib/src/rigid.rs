//! Unified Kabsch rigid alignment and Umeyama similarity alignment delegated to `leto_ops`.
//!
//! Replaces duplicate `kabsch_rigid` implementations across `ritk-spatial::sfm`,
//! `ritk-registration`, and `opensdt-vision::surface_fit` (`ritk#1868`, `opensdt#13`).

use leto::Vector3;
use theia_core::CameraPose;

/// Estimate rigid transform `dst ≈ R * src + t` via `leto_ops::kabsch_rigid` (proper `det(R) = +1`).
#[must_use]
pub fn kabsch_rigid(src: &[Vector3<f64>], dst: &[Vector3<f64>]) -> Option<CameraPose> {
    leto_ops::kabsch_rigid(src, dst)
        .ok()
        .map(|tf| CameraPose::new(tf.rotation, tf.translation))
}

/// Estimate similarity transform `(scale, pose)` satisfying `dst ≈ scale * R * src + t`
/// via `leto_ops::umeyama_similarity`.
#[must_use]
pub fn umeyama_similarity(src: &[Vector3<f64>], dst: &[Vector3<f64>]) -> Option<(f64, CameraPose)> {
    leto_ops::umeyama_similarity(src, dst)
        .ok()
        .map(|tf| (tf.scale, CameraPose::new(tf.rotation, tf.translation)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::so3_exp;

    #[test]
    fn kabsch_and_umeyama_exact_recovery() {
        let r_gt = so3_exp(Vector3::new(0.3, -0.4, 0.5));
        let t_gt = Vector3::new(12.0, -5.0, 22.0);
        let src = vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(10.0, 0.0, 0.0),
            Vector3::new(0.0, 8.0, 0.0),
            Vector3::new(3.0, 4.0, 6.0),
        ];
        let dst: Vec<_> = src.iter().map(|&p| r_gt * p + t_gt).collect();
        let est = kabsch_rigid(&src, &dst).unwrap();
        assert!(est.rotation_angle_rad(&CameraPose::new(r_gt, t_gt)) < 1e-10);
        assert!((est.t - t_gt).norm() < 1e-10);

        let scale_gt = 2.5;
        let dst_s: Vec<_> = src.iter().map(|&p| r_gt * p * scale_gt + t_gt).collect();
        let (sc, est_s) = umeyama_similarity(&src, &dst_s).unwrap();
        assert!((sc - scale_gt).abs() < 1e-10);
        assert!((est_s.t - t_gt).norm() < 1e-10);
    }
}
