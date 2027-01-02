//! Dense stereo (`SGM`, ZNCC plane sweep, slanted-plane `PatchMatch` MVS), support-gated TSDF
//! fusion (`gaia`), and `iris` colormapping.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::indexing_slicing
)]

pub mod adaptive_stereo;
pub mod depth_filter;
pub mod eval;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod patchmatch;
pub mod patchmatch_pyramid;
pub mod patchmatch_stereo;
pub mod poisson;
pub mod sgm;
pub mod sparse_tsdf;
pub mod texturing;
pub mod tsdf;
pub mod zncc;

pub use adaptive_stereo::{
    AdaptiveStereoWorkspace, CostAggregationPolicy, DisparityCompletionResult,
    GuidedFilterAggregation, HierarchicalSgmConfig, HierarchicalSgmResult, MstAggregation,
    VariationalFillConfig, complete_disparity_variational, stereo_adaptive_aggregate_with,
    stereo_guided_sgm_with_workspace, stereo_hierarchical_sgm_with_workspace,
};

pub use depth_filter::{
    DepthFilterConfig, DepthView, SilhouetteCarveConfig, carve_depth_maps_by_masks,
    filter_depth_maps, prune_isolated_depth_speckles,
};
pub use eval::{
    MvsEvalReport, ThresholdScore, ZBufferVisibilityConfig, filter_visible_gt_zbuffer,
    summarize_distances,
};
#[cfg(feature = "gpu")]
pub use gpu::{GpuCameraParams, GpuMvsContext, GpuProjectableCamera, patchmatch_mvs_gpu_or_cpu};
pub use patchmatch::{
    GeometricConsistencyConfig, GeometricConsistencyPass, GeometricSourceView, PatchMatchConfig,
    PatchMatchResult, PatchMatchWorkspace, SourceView, patchmatch_mvs, patchmatch_mvs_geometric,
    patchmatch_mvs_geometric_with_workspace, patchmatch_mvs_with_workspace, patchmatch_stereo,
};
pub use patchmatch_pyramid::{
    PyramidPatchMatchConfig, PyramidPatchMatchWorkspace, ScaledCamera, ScaledMask,
    patchmatch_mvs_pyramid, patchmatch_mvs_pyramid_geometric_batch,
    patchmatch_mvs_pyramid_geometric_batch_masked, patchmatch_mvs_pyramid_with_workspace,
    upsample_patchmatch_plane_projected,
};
pub use patchmatch_stereo::{
    PatchMatchStereoConfig, PatchMatchStereoResult, PatchMatchStereoWorkspace,
    patchmatch_stereo_rectified, patchmatch_stereo_rectified_with_workspace,
    patchmatch_stereo_seeded_with_workspace, patchmatch_stereo_sgm_refined,
};
pub use poisson::{
    OrientedPoint, PointCloudCleanConfig, QuadraticBSplineSplat, ScreenedPoissonConfig,
    ScreenedPoissonReport, SplatKernel, TrilinearSplat, clean_oriented_points,
    extract_oriented_points, reconstruct_screened_poisson, reconstruct_screened_poisson_with,
};
pub use sgm::{
    SgmConfig, SgmEdgeMode, SgmSubpixelMode, SgmWorkspace, stereo_sgm, stereo_sgm_with_workspace,
};
pub use sparse_tsdf::{
    ColorView, SparseTsdfConfig, SparseTsdfVolume, VertexColorConfig, clean_mesh_gaia,
    color_mesh_vertices_occluded, color_mesh_vertices_with_config,
};
pub use texturing::{
    MultiBandBlend, TextureBakeConfig, TextureBlendKernel, TexturedMeshAssets, TexturedMeshPaths,
    UvAtlasConfig, UvAtlasLayout, WeightedAverageBlend, bake_texture_atlas,
    bake_texture_atlas_with, encode_textured_obj_assets, parameterize_mesh_uv, write_textured_obj,
};
pub use tsdf::{TsdfVolume, export_mesh_ply};
pub use zncc::{RoiConfig, colorize_depth_iris, depth_sweep_zncc, zncc_patch};
