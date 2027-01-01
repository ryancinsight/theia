//! High-level metric device & person localization pipelines (driving `opensdt-vision`).

use crate::icp::icp_point_to_point_with_inliers;
use crate::surface::SurfacePoint;
use aequitas::systems::si::{quantities::Length, units::Degree, units::Millimeter};
use leto::{Point2, Vector3};
use theia_calib::{UnitRay, intersect_rays, kabsch_rigid};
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
}
