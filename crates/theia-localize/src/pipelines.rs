//! High-level metric device & person localization pipelines (driving `opensdt-vision`).

use crate::icp::icp_point_to_point_with_inliers;
use crate::surface::SurfacePoint;
use aequitas::systems::si::{quantities::Length, units::Degree, units::Millimeter};
use leto::{Point2, Vector3};
use theia_calib::{
    BearingObservation, CombinatorialConfig, CombinatorialPosterior3D, RangeAnchor, UnitRay,
    intersect_rays, kabsch_rigid, triangulate_rays_posterior, trilaterate_posterior,
};
use theia_core::{CameraModel, CameraPose};

/// Metric localization result with residual verification and explicit approval flag.
#[derive(Clone, Debug)]
pub struct LocalizationReport {
    /// Estimated 6-DOF pose transforming model coordinates to world coordinates.
    pub pose: CameraPose,
    /// RMS alignment residual.
    pub rms_error: Length<f64>,
    /// Number of inlier correspondences / observations used.
    pub inliers: usize,
    /// Automated accuracy gate status (`rms_error <= tolerance`).
    pub verified: bool,
}

/// Localize a device from matched 3-D dot-pattern coordinates and measured 3-D points.
#[must_use]
pub fn localize_device_from_dots(
    model_pts_mm: &[Vector3<f64>],
    measured_pts_mm: &[Vector3<f64>],
    tolerance: Length<f64>,
) -> Option<LocalizationReport> {
    let pose = kabsch_rigid(model_pts_mm, measured_pts_mm)?;
    let sq: f64 = model_pts_mm
        .iter()
        .zip(measured_pts_mm)
        .map(|(&m, &d)| (pose.transform_point(m) - d).norm_squared())
        .sum();
    let rms_mm = (sq / model_pts_mm.len() as f64).sqrt();
    let rms_error = Length::from_unit::<Millimeter>(rms_mm);
    Some(LocalizationReport {
        pose,
        rms_error,
        inliers: model_pts_mm.len(),
        verified: rms_mm <= tolerance.in_unit::<Millimeter>(),
    })
}

/// Localize a device CAD point cloud against a reconstructed oriented surface via ICP.
#[must_use]
pub fn localize_device_from_cad(
    cad_pts_mm: &[Vector3<f64>],
    scene_surface: &[SurfacePoint],
    init: CameraPose,
    max_corr_dist_mm: f64,
    tolerance: Length<f64>,
) -> Option<LocalizationReport> {
    let (pose, rms_mm, inliers) =
        icp_point_to_point_with_inliers(cad_pts_mm, scene_surface, init, max_corr_dist_mm, 50)?;
    let rms_error = Length::from_unit::<Millimeter>(rms_mm);
    Some(LocalizationReport {
        pose,
        rms_error,
        inliers,
        verified: rms_mm <= tolerance.in_unit::<Millimeter>(),
    })
}

/// Triangulate a single 3-D person landmark (e.g., facial/body keypoint) across multiple views.
#[must_use]
pub fn triangulate_person_landmark<C: CameraModel<f64>>(
    cam: &C,
    observations: &[(CameraPose, [f64; 2])],
    min_baseline_deg: f64,
    inlier_threshold: Length<f64>,
    seed: u64,
) -> Option<(Vector3<f64>, usize)> {
    let rays: Vec<UnitRay> = observations
        .iter()
        .filter_map(|(pose, uv)| {
            let dir_cam = cam.unproject(Point2::new(uv[0], uv[1]))?;
            UnitRay::try_new(pose.center(), pose.ray_to_world(dir_cam))
        })
        .collect();
    let angle = aequitas::systems::si::quantities::Angle::from_unit::<Degree>(min_baseline_deg);
    let (pt, inliers) =
        intersect_rays(&rays, angle, inlier_threshold.in_unit::<Millimeter>(), seed)?;
    Some((pt, inliers.len()))
}

/// Localize a 3-D point from range anchors `(position_mm, range, sigma)` returning the full
/// multimodal combinatorial posterior density and per-anchor inlier probabilities.
#[must_use]
pub fn localize_from_ranges_posterior(
    anchors_mm: &[(Vector3<f64>, Length<f64>, Length<f64>)],
    cfg: CombinatorialConfig,
) -> Option<CombinatorialPosterior3D> {
    let obs: Vec<RangeAnchor> = anchors_mm
        .iter()
        .map(|&(position, range, sigma)| RangeAnchor {
            position,
            range: range.in_unit::<Millimeter>(),
            sigma: sigma.in_unit::<Millimeter>(),
        })
        .collect();
    trilaterate_posterior(&obs, cfg)
}

/// Triangulate a 3-D person landmark across multiple views returning the full multimodal
/// combinatorial posterior density, uncertainty covariance, and per-view inlier probabilities.
#[must_use]
pub fn triangulate_person_landmark_posterior<C: CameraModel<f64>>(
    cam: &C,
    observations: &[(CameraPose, [f64; 2])],
    angular_sigma_rad: f64,
    cfg: CombinatorialConfig,
) -> Option<CombinatorialPosterior3D> {
    let obs: Vec<BearingObservation> = observations
        .iter()
        .filter_map(|(pose, uv)| {
            let dir_cam = cam.unproject(Point2::new(uv[0], uv[1]))?;
            let ray = UnitRay::try_new(pose.center(), pose.ray_to_world(dir_cam))?;
            Some(BearingObservation {
                ray,
                angular_sigma_rad,
            })
        })
        .collect();
    triangulate_rays_posterior(&obs, cfg)
}

/// Simple temporal background luminance accumulator for subject foreground separation.
#[derive(Clone, Debug)]
pub struct TemporalBackgroundModel {
    mean: Vec<f32>,
    frames: u32,
}

impl TemporalBackgroundModel {
    /// Initialize an empty background model of `pixel_count` pixels.
    #[must_use]
    pub fn new(pixel_count: usize) -> Self {
        Self {
            mean: vec![0.0; pixel_count],
            frames: 0,
        }
    }

    /// Update running pixel mean with a new grayscale frame.
    pub fn update(&mut self, frame: &[u8]) {
        if frame.len() != self.mean.len() {
            return;
        }
        self.frames += 1;
        let inv = 1.0 / self.frames as f32;
        for (m, &px) in self.mean.iter_mut().zip(frame) {
            *m += (f32::from(px) - *m) * inv;
        }
    }

    /// Compute binary foreground mask (`|px - mean| > threshold`).
    #[must_use]
    pub fn foreground_mask(&self, frame: &[u8], threshold: f32) -> Vec<u8> {
        self.mean
            .iter()
            .zip(frame)
            .map(|(&m, &px)| {
                if (f32::from(px) - m).abs() > threshold {
                    255
                } else {
                    0
                }
            })
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cad_localization_reports_real_inliers_and_bg_model_segments() {
        let mut cad = Vec::new();
        for x in -2..=2 {
            for y in -2..=2 {
                cad.push(Vector3::new(
                    f64::from(x) * 5.0,
                    f64::from(y) * 5.0,
                    0.05 * f64::from(x * x) - 0.03 * f64::from(y * y),
                ));
            }
        }
        let scene: Vec<SurfacePoint> = cad
            .iter()
            .map(|&p| SurfacePoint {
                xyz: [p.x + 1.0, p.y, p.z],
                normal: [0.0, 0.0, 1.0],
            })
            .collect();
        let rep = localize_device_from_cad(
            &cad,
            &scene,
            CameraPose::identity(),
            5.0,
            Length::from_unit::<Millimeter>(1.0),
        )
        .unwrap();
        assert!(rep.inliers >= 3 && rep.inliers <= cad.len());
        assert!(rep.verified);

        let mut bg = TemporalBackgroundModel::new(4);
        bg.update(&[100, 100, 100, 100]);
        let mask = bg.foreground_mask(&[100, 200, 102, 10], 20.0);
        assert_eq!(mask, vec![0, 255, 0, 255]);
    }

    #[test]
    fn posterior_pipeline_wrappers_reject_injected_outliers() {
        use theia_core::{Pinhole, so3_exp};

        let gt = Vector3::new(15.0, -25.0, 240.0);
        let anchor_pos = [
            Vector3::new(-300.0, -250.0, 0.0),
            Vector3::new(320.0, -240.0, 60.0),
            Vector3::new(310.0, 260.0, -40.0),
            Vector3::new(-290.0, 270.0, 110.0),
            Vector3::new(0.0, -320.0, 420.0),
            Vector3::new(340.0, 20.0, 390.0),
        ];
        let ranges: Vec<_> = anchor_pos
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let bias = if i == 5 { 180.0 } else { 0.0 };
                (
                    p,
                    Length::from_unit::<Millimeter>((gt - p).norm() + bias),
                    Length::from_unit::<Millimeter>(1.5),
                )
            })
            .collect();
        let rp = localize_from_ranges_posterior(&ranges, CombinatorialConfig::default()).unwrap();
        assert!((rp.map_estimate - gt).norm() < 1.0);
        assert!(rp.observation_inlier_probs[5] < 0.1);
        assert!(rp.observation_inlier_probs[..5].iter().all(|&p| p > 0.9));

        let cam = Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
        let poses: Vec<CameraPose> = (0..6)
            .map(|i| {
                let th = -0.6 + 0.24 * f64::from(i);
                let center = Vector3::new(
                    220.0 * th.sin(),
                    20.0 * (f64::from(i) - 2.5),
                    220.0 * (1.0 - th.cos()),
                );
                let r = so3_exp(Vector3::new(0.0, -th * 0.6, 0.0));
                CameraPose::new(r, -(r * center))
            })
            .collect();
        let obs: Vec<_> = poses
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let uv = cam.project(p.transform_point(gt)).unwrap();
                if i == 4 {
                    (p, [uv.x + 55.0, uv.y - 40.0])
                } else {
                    (p, [uv.x, uv.y])
                }
            })
            .collect();
        let lp = triangulate_person_landmark_posterior(
            &cam,
            &obs,
            0.002,
            CombinatorialConfig::default(),
        )
        .unwrap();
        assert!((lp.map_estimate - gt).norm() < 1.0);
        assert!(lp.observation_inlier_probs[4] < 0.1);
    }
}
