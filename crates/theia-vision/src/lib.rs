//! **theia** — Atlas photogrammetry and 2-D/3-D computer vision facade.
//!
//! Published on crates.io as `theia-vision` with `[lib] name = "theia"`.

pub use theia_calib as calib;
pub use theia_core as core;
pub use theia_features as features;
pub use theia_imgproc as imgproc;
#[cfg(feature = "gpu")]
pub mod ir;
pub use theia_localize as localize;
pub use theia_markers as markers;
pub use theia_mvs as mvs;
#[cfg(feature = "gpu")]
pub mod routing;
pub use theia_sfm as sfm;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::core::CameraModel;
    use super::*;
    use aequitas::systems::si::{quantities::Length, units::Millimeter};
    use leto::Vector3;

    #[test]
    fn end_to_end_device_and_person_localization_pipeline() {
        let cam = core::SimpleRadial::try_new(950.0, 640.0, 480.0, -0.04).unwrap();
        let device_pose = core::CameraPose::new(
            core::so3_exp(Vector3::new(0.15, -0.22, 0.08)),
            Vector3::new(35.0, -12.0, 260.0),
        );
        let model_pts = [
            Vector3::new(-25.0, -20.0, 0.0),
            Vector3::new(25.0, -20.0, 2.0),
            Vector3::new(25.0, 20.0, -1.0),
            Vector3::new(-25.0, 20.0, 3.0),
        ];
        let measured: Vec<_> = model_pts
            .iter()
            .map(|&p| device_pose.transform_point(p))
            .collect();
        let report = localize::localize_device_from_dots(
            &model_pts,
            &measured,
            Length::from_unit::<Millimeter>(0.5),
        )
        .unwrap();
        assert!(report.verified);
        assert!(report.rms_error.in_unit::<Millimeter>() < 1e-9);

        // Multi-view person landmark triangulation
        let landmark_mm = Vector3::new(10.0, -5.0, 380.0);
        let view_poses = [
            core::CameraPose::identity(),
            core::CameraPose::new(
                core::so3_exp(Vector3::new(0.0, -0.25, 0.0)),
                Vector3::new(-90.0, 0.0, 20.0),
            ),
            core::CameraPose::new(
                core::so3_exp(Vector3::new(0.0, 0.25, 0.0)),
                Vector3::new(90.0, 10.0, 15.0),
            ),
        ];
        let obs: Vec<_> = view_poses
            .iter()
            .map(|p| {
                let uv = cam.project(p.transform_point(landmark_mm)).unwrap();
                (*p, [uv.x, uv.y])
            })
            .collect();
        let (est_lm, inliers) = localize::triangulate_person_landmark(
            &cam,
            &obs,
            5.0,
            Length::from_unit::<Millimeter>(1.0),
            7,
        )
        .unwrap();
        assert_eq!(inliers, 3);
        assert!((est_lm - landmark_mm).norm() < 1e-6);
    }
}
