//! Support-plane fitting, oriented surface indexing, ICP, and device/person localization.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::indexing_slicing
)]

pub mod fpfh;
pub mod icp;
pub mod pipelines;
pub mod support;
pub mod surface;

pub use fpfh::{
    FpfhDescriptor, compute_fpfh, global_register_fpfh_ransac, match_fpfh, match_fpfh_mutual,
};
pub use icp::{
    GeneralizedIcp, IcpStep, PointToPlane, PointToPoint, icp_align, icp_generalized,
    icp_point_to_plane, icp_point_to_point, icp_point_to_point_with_inliers,
};
pub use pipelines::{
    LocalizationReport, TemporalBackgroundModel, localize_device_from_cad,
    localize_device_from_dots, localize_from_ranges_posterior, triangulate_person_landmark,
    triangulate_person_landmark_posterior,
};
pub use support::{SupportPlane, fit_support_plane};
pub use surface::{
    KdTree, SpatialPoint, SurfaceIndex, SurfacePoint, coherent_patches, rigid_landmark_inliers,
};
