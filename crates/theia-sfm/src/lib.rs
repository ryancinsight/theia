//! Deterministic multiview tracks, incremental `SfM`, monomorphized Schur Bundle Adjustment,
//! `SE(3)` pose-graph optimization, and BAL `.txt` I/O.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

pub mod ba;
pub mod bal;
pub mod incremental;
pub mod pose_graph;
pub mod tracks;

pub use ba::{
    BaObservation, BaReport, BundleAdjuster, DenseCholesky, IntrinsicPrior, IterativePcg,
    SchurSolver, SparseLu,
};
pub use bal::{BalConvention, BalProblem};
pub use incremental::{
    IncrementalSfmConfig, IncrementalSfmReport, SparseScene, initialize_two_view, refine_scene,
    refine_scene_with_fixed_cameras, register_view, run_incremental_sfm,
};
pub use pose_graph::{PoseEdge, optimize_pose_graph};
pub use tracks::build_tracks;
