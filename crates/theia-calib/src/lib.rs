//! Projective camera geometry, rigid/similarity alignment, epipolar solvers, `PnP`, triangulation, and calibration.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

pub mod calibration;
pub mod epipolar;
pub mod multilateration;
pub mod pnp;
pub mod rigid;
pub mod triangulation;

pub use calibration::{
    calibrate_camera_brown_conrady, calibrate_pinhole_zhang, stereo_rectify_rotations,
};
pub use epipolar::{
    Essential5PtSolver, Essential8PtSolver, Fundamental7PtSolver, Fundamental8PtSolver,
    HomographySolver, decompose_essential, essential_5pt, essential_8pt, essential_from_pose,
    find_essential_5pt_ransac, find_essential_ransac, find_fundamental_7pt_ransac,
    find_fundamental_ransac, find_homography_ransac, fundamental_7pt, fundamental_8pt,
    homography_dlt, recover_pose_from_essential, sampson_distance_sq,
};
pub use multilateration::{
    BearingObservation, BearingRangeFusion, BearingRangeObservation, BearingRayPairs,
    CombinatorialConfig, CombinatorialPosterior3D, MultilaterationTdoa4, PosteriorMode,
    RangeAnchor, SubsetCandidate, SubsetHypothesis, SubsetLocalizationSolver, TdoaAnchor,
    Trilateration3Sphere, fuse_bearing_range_posterior, multilaterate_tdoa_posterior,
    solve_combinatorial_posterior, triangulate_rays_posterior, trilaterate_posterior,
};
pub use pnp::{
    p3p_grunert, pnp_dlt, pnp_epnp, pnp_ippe, pnp_planar_homography, refine_pnp_lm, resect,
};
pub use rigid::{kabsch_rigid, umeyama_similarity};
pub use triangulation::{UnitRay, intersect_rays, triangulate_multiview, triangulate_two_view};
