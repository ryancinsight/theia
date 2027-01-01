# theia

**theia** (Greek Titan of Sight) is a candidate Atlas domain repository for 2-D computer
vision, projective camera geometry and calibration, feature extraction and
matching, optical flow, fiducial markers, Structure-from-Motion (SfM), dense
stereo / Multi-View Stereo (MVS), and metric device/person localization and 3-D
representation from photographs.

## Registry Name

Bare `theia` is already taken on crates.io, so the facade crate publishes as
`theia-vision` while restoring the ergonomic import path via `[lib] name = "theia"`
(Atlas ADR 0037 §3 & ADR 0056).

## Documentation

Full architectural documentation, competitive gap analysis, migration guide,
mathematics reference, and live measured parity/benchmark reports live in
[`docs/`](docs/src/SUMMARY.md).

## Atlas registration

[Atlas #1024](https://github.com/ryancinsight/atlas/issues/1024) tracks admission. The [Theia architecture decision](docs/adr/0001-theia-architecture.md) defines the vision boundary. Atlas ADR 0080 remains proposed. Atlas does not yet pin this repository.

## Atlas Single-Source-of-Truth Reuse

`theia` is a sibling Domain peer to `ritk` aligned with Atlas Decision 9:

- `eunomia` — scalar traits (`RealField`)
- `aequitas` — SI physical units (`Length`, `Angle`)
- `tyche-core` — deterministic counter-based PRNG (`SplitMix64`, `Seed`)
- `leto` / `leto-ops` — dense/sparse linear algebra, SVD, `FixedMatrix`, `SparseLuSolver`, `symmetric_eigen_jacobi`
- `athena-core` / `athena-leto` — iterative Krylov PCG solver (`Cg` on `LetoBackend`)
- `consus-raster` (`0.8.1`) — bounded JPEG (`decode_camera_base`)/PNG codecs and EXIF orientation
- `gaia` (`gaia-mesh`) — `IndexedMesh`, normals, connected-component pruning, Taubin smoothing, mesh export
- `iris` (`iris-viz`) — `CoolWarm` / `Normalized` depth colormap presentation
- `moirai` (`moirai-runtime`) — parallel runtime (active in `theia-mvs`; zero direct `rayon` production deps)
- `hephaestus-wgpu` (`0.51.16`, optional `gpu` / `gpu-dx12` / `shader-validation` features) — portable Metal/Vulkan/DX12 WGSL GPU compute acceleration for `PatchMatch` MVS and `DepthMapFilter`, Atlas SSOT offline shader validation & lowering (`ShaderValidationWorkspace`, `ShaderValidationCache` with bounded FIFO eviction, `validate_batch`, ZST targets with collision-free `Dx12HlslTarget` IDs; zero direct `naga` deps in `theia`), Stage 2 heterogeneous multi-accelerator routing (`hephaestus-core 0.53.5`, ZST policies, `HeterogeneousRouter` with read-lock cache hits & flat Viterbi DP, `MoiraiDispatchExecutor`), and Stage 3 compute-only typed IR (`hephaestus-ir 0.1.10`, **Themis**/**Mnemosyne**/**Moirai** adaptive kernel planner & closed-loop tuner, zero-sized monomorphized `IrExpr<T>` & packed 8-byte `FusedExprGraph<T>` with stack-first `INLINE_DAG_CAP = 64` analysis, CSE/FMA contraction, dead-node elimination, opt-in `strict_ieee()`, exact IEEE `±inf` reduction identities, overflow-safe `gelu_tanh`, std140-aligned uniform uploads, single-pass coalesced-unrolled elementwise & shared-memory map-reduce synthesis, bounded lazy `FusionPipelineCache`, `WgpuAdaptiveIrExecutor` with cached `DeviceProfile` & pooled-uniform-safe `execute_fused_elementwise_batched` / `execute_fused_graph_map_reduce`, internal `WgpuVectorOps` `f32` IR migration, CI-verified against Khronos `spirv-val`, NVIDIA `ptxas`, Microsoft `dxc.exe`, and Apple `Metal.framework`)
- `coeus` (`coeus-nn` / `coeus-tensor` + `OnnxWorkspace`, optional `coeus` feature) — pure-Rust offline execution for learned keypoint extractors and neural matchers (zero external ONNX runtimes)

See [ritk / theia / coeus / gaia Boundaries](docs/src/ritk-theia-coeus-boundaries.md)
for the filter-by-filter ownership matrix (`ritk#1873`).

## Workspace Crates

The workspace baseline is 0.1.0. The `theia-mvs` 0.1.2 candidate borrows Gaia connectivity and validates mesh and UV indices before use. Vertex coloring and texture baking share a camera visibility check. Omit depth to disable occlusion gating. A supplied depth image must cover its declared extent and contain a finite, positive camera-space depth at the sampled pixel.

- `theia-core` — `Image`/`ImageView`/`ImageViewMut`, `BorderMode`/`Interpolation` ZSTs, `CameraModel<T>` (`Pinhole`, `SimpleRadial`, `BrownConrady`, `KannalaBrandtFisheye`, `DivisionModel`, all with validated `try_new`), generic `CameraPose<T>`/`skew<T>`/`so3_exp<T>`/`so3_log<T>` (delegated to `leto 0.58.0`, defaults `T = f64`), generic `MaskPredicate<T>` (`FullFrame`, `EllipseMask<T>`, `BitmapMask`), `RobustLoss<T>`, deterministic `run_ransac`/`run_ransac_with<T, M, S>` (`StandardRansac`, `Msac`), and A-Contrario NFA `run_ac_ransac` (`AcRansacConfig`, `AcRansacResult`)
- `theia-imgproc` — bounded EXIF/capture adapter (`parse_optical_exif`, `SensorDatabase::with_common_defaults`, `Photo`, `Photo::read_clamped`, `Photo::focal_estimate_px`, `encode_png_rgb`), Rec. 709 & sRGB/HSV/CIE Lab/YCbCr/YCrCb/Bayer color spaces, monomorphized `resize<P, K>` (`ResampleKernel`: `Nearest`, `Bilinear`, `Bicubic`, `BicubicKeys`, `Area`, `AreaOr<U = Bilinear>`, `Triangle`, `resize_nearest_u8`) & Gaussian pyramid, monomorphized `gradient_3x3<K, B>` (`Sobel3x3`, `Scharr3x3`, `Prewitt3x3`), Gaussian (`gaussian_blur_f32_separable`)/box/Canny/bilateral/median/CLAHE filters, monomorphized `warp_with<P, B, S, C>`/`remap`/`warp_affine`/`warp_perspective` (`Nearest`/`Bilinear`, `LookupMap`/`AffineInv`/`HomographyInv`, plus `*_gray` wrappers), Otsu/`adaptive_threshold_mean`/connected components/convex hull/Douglas–Peucker (delegated to `gaia::domain::geometry::polyline::simplify_polyline`)/Hu moments/Hough lines
- `theia-features` — Noble/Harris/Shi–Tomasi/FAST-9 detectors & guarded `corner_subpix`, RootSIFT/ORB (`tyche-core` BRIEF)/multiscale SIFT & rotation-/scale-invariant Lowe DoG `RootSIFT` (`extract_dog_sift`, `DogSiftConfig`), `VocabIndex` multi-table binary-projection TF-IDF image retriever (`query_top_k`, `candidate_pairs`), optional `coeus` feature offline learned feature extractor & neural matcher (`CoeusFeatureExtractor`, `CoeusFeatureMatcher`, `match_learned_descriptors`, backed strictly by Atlas `coeus-nn` + `OnnxWorkspace` for `SuperPoint`/`XFeat`/`ALIKED`/`LightGlue` `.onnx` artifacts), monomorphized `match_descriptors<D, M>` (`DescriptorMetric`: `Hamming256`, `L1Sift128`, plus `match_orb`/`match_sift` wrappers) & motion-coherence filter, pyramidal IC-LK, conditioned dense LK, pyramidal Farnebäck (`calc_optical_flow_farneback`), and DIS (`calc_optical_flow_dis`, `DisFlowConfig`) dense optical flow, `KalmanFilter3D` backed by `tyche_core::ConstantVelocityKalman<f64, 3>`
- `theia-calib` — Kabsch/Umeyama rigid & similarity alignment (delegated to `leto_ops 0.63.0`), Nistér 5-pt Essential (`essential_5pt`/`Essential5PtSolver`/`find_essential_5pt_ransac` with `SO(4)` basis mixing, working on both 3-D and planar scenes), Hartley-normalized 7-pt (`fundamental_7pt`/`Fundamental7PtSolver`/`find_fundamental_7pt_ransac`) & zero-padded 8-pt Fundamental/Essential & singularity-guarded Homography DLT + RANSAC wrappers, singularity-safe `p3p_grunert`, dual-minimum `IPPE` planar `PnP` (`pnp_ippe`, Collins & Bartoli 2014), `O(N)` `pnp_epnp` (Lepetit et al. 2009, 3-D + IPPE-backed tilted/near-planar), `pnp_planar_homography`/`pnp_dlt`/`refine_pnp_lm`/`resect`, two-view/multiview LM triangulation & `intersect_rays`, Zhang planar & full Brown–Conrady calibration (`leto_ops::cholesky_solve`), upright Bouguet stereo rectification rotations
- `theia-markers` — `CalibrationTarget` (`ChessboardTarget`, `CirclesGridTarget`), `CurvedDotRig` calibration & multi-view track propagation (`calibrate_curved_rig`, `propagate_curved_rig`), adaptive-threshold + per-patch Otsu 4×4 ArUco detection/decode/pose (`ARUCO_DICT_4X4_50`, verified 0°/90°/270° corner orientation), canonical 587-code `AprilTag` `tag36h11` detector/decoder/renderer/`IPPE` pose (`APRILTAG_36H11_CODES`, `detect_apriltag_36h11`, `estimate_apriltag_pose`), occlusion-tolerant saddle-verified `ChArUco` boards (`CharucoBoard`, `detect_charuco_corners`)
- `theia-sfm` — deterministic track building (Chiba–Nishizeki 3-cycle + conflict-free DSU), incremental SfM (`SparseScene`, unified marker-free/anchored `run_incremental_sfm`), monomorphized Schur BA with fixed-camera metric anchoring (`fixed_cameras`; `DenseCholesky` via `leto_ops::cholesky_solve`, `SparseLu`, `IterativePcg`) and analytic joint intrinsics optimization (`optimize_shared_intrinsics`, `optimize_shared_intrinsics_masked`), self-edge-safe coupled pose graph optimization, bounded BAL `.txt` parse/write/solve (`BundlerNegZ`/`OpenCvPosZ`)
- `theia-mvs` — `moirai`-parallel ZNCC patch & depth sweep (stack patch buffers & hoisted reference patch, `iris-viz` colormaps), `moirai`-parallel red-black checkerboard N-view slanted-plane `PatchMatch` MVS (`patchmatch_stereo`, `patchmatch_mvs`, `patchmatch_mvs_with_workspace` / `PatchMatchWorkspace`, joint camera Z-depth & 3-D surface normals), multi-view geometric `filter_depth_maps` (`DepthFilterConfig`, `DepthView`), optional `gpu` / `gpu-dx12` / `shader-validation` features powered by `hephaestus-wgpu 0.51.16` (`GpuMvsContext::patchmatch_mvs`, `GpuMvsContext::filter_depth_maps`, `patchmatch_mvs_gpu_or_cpu`, reusable host & dynamic-uniform scratch, **15.4×** measured speedup on Apple Metal at `320×240`; both WGSL shaders validated & lowered via `hephaestus-wgpu`'s `PortableComputeTargets` + `ShaderValidationCache` with zero direct `naga` dep), const-generic 8-path (`aggregate_path<DX, DY>`) 5×5 Census SGM stereo with L–R consistency check, `u8` cost volume & reusable `SgmWorkspace` (`stereo_sgm_with_workspace`), checked-allocation `TsdfVolume::try_new`, memory-bounded `8×8×8` block-hashed `SparseTsdfVolume` (`SparseTsdfConfig`, sharing monomorphized `extract_marching_tets_cell<K>` with `TsdfVolume`), `clean_mesh_gaia` (`retain_largest_component` + `smooth_taubin`), `color_mesh_vertices_occluded` with `gaia::write_ply` export, and chart-based UV parameterization + `moirai`-parallel occlusion-aware multi-band texture atlas baking with flat CSR row buckets (`parameterize_mesh_uv`, `bake_texture_atlas`, `bake_texture_atlas_with<C, MultiBandBlend | WeightedAverageBlend>`, `encode_textured_obj_assets`, `write_textured_obj` producing `.obj` + `.mtl` + `consus-raster` PNG)
- `theia-localize` — Jacobi-refined `SupportPlane` (`leto_ops::symmetric_eigen_jacobi`), generic `KdTree<P, T, D>`/`SpatialPoint<T, D>` (`nearest` + `radius_search`) backing `SurfaceIndex` & NaN-safe coherent patches, monomorphized `icp_align<S>` (`PointToPoint`, LM-damped IRLS `PointToPlane<L>`), Generalized ICP (`GeneralizedIcp<L>`, `icp_generalized`), `FPFH` 33-D descriptors with mutual-NN matching, normal-consistency filtering & zero/NaN normal guard (`compute_fpfh`, `match_fpfh`, `global_register_fpfh_ransac`), device/person localization pipelines
- `theia-vision` — public facade (`[lib] name = "theia"`, optional features `gpu`, `gpu-dx12`, `shader-validation`, and `coeus`), optional `theia::routing` (`PhotogrammetryRouter`, `PhotogrammetryStage` across CPUs, discrete/integrated/virtual/software GPUs, NPUs, TPUs, FPGAs, DSPs, and ASICs) and optional `theia::ir` (`PhotogrammetryIrCatalog`, `build_depth_confidence_filter_kernel`, `build_image_box_filter_kernel`, `build_adaptive_photometric_ssd_kernel`, `WgpuIrCompiler`, `WgpuAdaptiveIrExecutor` backed by zero-`naga` `hephaestus-ir 0.1.10`), parity CLI (`theia_parity_cli`), **`126` default-feature Rust tests** (`148` with `--all-features` + `6/6` opt-in Tier 2 real photogrammetry & learned-vision ONNX dataset tests), `25/25` live `skimage.data`/OpenCV parity tests, Criterion suite (`11` benchmarks), multi-OS GPU CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))

## Optional Features

- `gpu` (`theia-vision` / `theia-mvs`) — enables `hephaestus-wgpu 0.51.16` + `hephaestus-ir 0.1.10` WGSL/IR GPU compute for `PatchMatch` MVS, `DepthMapFilter`, `theia::routing`, and `theia::ir` (default builds carry zero GPU dependencies).
- `coeus` (`theia-vision` / `theia-features`) — enables pure-Rust crates.io Atlas `coeus-nn 0.46.0` + `consus-onnx 0.6.0` + `OnnxWorkspace` execution for real upstream `SuperPoint`/`XFeat`/`ALIKED`/`LightGlue` `.onnx` artifacts (default builds carry zero ML dependencies; zero git pins).

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-features --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
cargo bench --workspace -- --test
.venv-parity/bin/pytest tests/parity/test_opencv_skimage_parity.py -v
```

## License

Dual-licensed under MIT or Apache-2.0.