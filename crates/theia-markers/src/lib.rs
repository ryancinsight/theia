//! Parametric calibration targets, generalized curved dot rigs, and fiducial marker decoding.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

pub mod apriltag;
pub mod charuco;
pub mod curved_dot_rig;
pub mod fiducial;
pub mod target;

pub use apriltag::{
    APRILTAG_36H11_CODES, decode_apriltag_36h11, detect_apriltag_36h11, estimate_apriltag_pose,
    render_apriltag_36h11, rotate_6x6_cw, sample_apriltag_bits_6x6,
};
pub use charuco::{CharucoBoard, CharucoCorner, detect_charuco_corners};

pub use curved_dot_rig::{
    CurvedDotRigConfig, RigCalibration, calibrate_curved_rig, correspondences, polish_pose,
    propagate_curved_rig,
};
pub use fiducial::{
    ARUCO_4X4_SAMPLE_DICT, ARUCO_DICT_4X4_50, DetectedMarker, decode_4x4_codeword,
    detect_aruco_4x4_markers, estimate_fiducial_pose, rotate_4x4_cw, sample_marker_bits_4x4,
    square_marker_corners_mm,
};
pub use target::{CalibrationTarget, ChessboardTarget, CirclesGridTarget};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_targets_generate_expected_point_counts() {
        use aequitas::systems::si::{quantities::Length, units::Millimeter};
        let board = ChessboardTarget::new(7, 5, Length::from_unit::<Millimeter>(20.0));
        assert_eq!(board.points_mm().len(), 35);
        let circles = CirclesGridTarget::new(4, 3, Length::from_unit::<Millimeter>(15.0));
        assert_eq!(circles.points_mm().len(), 12);
    }
}
