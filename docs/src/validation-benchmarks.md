# Validation & Benchmarks

All metrics on this page were **live-executed on 2026-12-29** on macOS
`aarch64-apple-darwin` with Rust `1.97.0`, OpenCV `5.1.0.95`, scikit-image
`0.26.0`, NumPy `2.6.0`, SciPy `1.18.1`, and pytest `9.2.0`.

## 1. Live OpenCV & scikit-image Parity Suite (`25/25` passed in `0.74s`, post-Stage-16)

*Rust workspace test suite after Stage 16 (`5c96adf`):* **`105/105` always-on passed** (`theia-calib` 19, `theia-core` 16, `theia-features` 8, `theia-imgproc` 20, `theia-localize` 12, `theia-markers` 8, `theia-mvs` 8, `theia-sfm` 5, `theia-vision` 1, `open_source_datasets.rs` 5, `real_public_datasets.rs` Tier 1 3) + **`5/5` Tier 2 real photogrammetry tests passed** (`110/110`), `0` failed, plus `11/11` Criterion benchmarks verified via `cargo bench --workspace -- --test`.

Executed via `theia_parity_cli` (JSON bridge) and
`tests/parity/test_opencv_skimage_parity.py`.

### A. Real Offline Photographs (`skimage.data`)

| Dataset (size) | Operation | Reference | Measured Error / Result | Notes |
|---|---|---|---|---|
| `camera` (`128×128`) | `gaussian_blur` (`σ=1.2, k=5`) | `cv2.GaussianBlur` (`REFLECT_101`) | `max_abs = 1.000` | u8 rounding parity |
| `camera` (`128×128`) | `sobel_3x3` / `scharr_3x3` | `cv2.Sobel` / `cv2.Scharr` (`CV_32F`) | `max_abs = 0.00e+00` | Bit-exact match |
| `camera` (`128×128`) | `canny` (`40, 100, σ=1.0`) | `cv2.Canny` (1-px dilated tol.) | `prec = 1.000`, `rec = 0.894` | Real scene incl. diagonals |
| `camera` (`128×128`) | `median_filter` (`3×3` interior) | `cv2.medianBlur` | `max_abs = 0` | Exact interior match |
| `camera` (`128×128`) | `bilateral_filter` (`d=5`) | `cv2.bilateralFilter` | `mean_abs = 0.752` | Border/quantization diff |
| `camera` (`128×128`) | `otsu_threshold` | `cv2` / `skimage` | `103 / 103 / 103` | Exact 3-way agreement |
| `camera` (`128×128`) | `warp_affine_gray` (`17.5°`) | `cv2.warpAffine` (`REFLECT_101`) | `mean_abs = 0.000` | Bit-exact match |
| `camera` (`128×128`, shifted `+2.5, -1.75`) | `calc_optical_flow_farneback` | `cv2.calcOpticalFlowFarneback` | **`EPE = 0.0831 px`** (`cv2 = 0.1346 px`, `diff = 0.0746 px`) | 3-level Gaussian polynomial expansion |
| `camera` (`128×128`, shifted `+4.0, -2.5`) | `calc_optical_flow_dis` | `cv2.DISOpticalFlow` (`PRESET_MEDIUM`) | **`EPE = 0.0493 px`** (`cv2 = 0.0308 px`, `diff = 0.0501 px`) | Coarse-to-fine IC patch search + variational refinement |
| `astronaut` (`128×128`) | `rgb_to_hsv` (S/V) | `skimage.color.rgb2hsv` | `max_sv = 2.36e-16` | Machine precision |
| `astronaut` (`128×128`) | `rgb_to_lab` | `skimage.color.rgb2lab` | `max_abs = 0.0044` | D65 white point |
| `astronaut` (`128×128`) | `rgb_to_ycrcb` | `cv2.COLOR_RGB2YCrCb` | `max_abs = 0.78` | BT.601 rounding parity |
| `astronaut` (`128×128`) | `demosaic_bayer_rggb` | `cv2.COLOR_BAYER_BG2RGB` | interior `max = 0.0`, full `mean = 0.1849` | `Reflect101` vs OpenCV replicate |
| `astronaut` (`128→64`) | `resize_bilinear_rgb` | `cv2.resize(INTER_LINEAR)` | `mean_abs = 0.000` | Bit-exact match |
| `astronaut` (`128→64`) | `resize_bicubic_rgb` | `cv2.resize(INTER_CUBIC)` | `mean_abs = 1.160` | Catmull-Rom `a=-0.5` vs Keys `a=-0.75` |
| `coins` (`303×384`) | `otsu` / `connected_components` | `cv2` (8-connectivity) | `107 = 107`, `96` exact CCs | Sorted area vector exact |
| `coins` (`303×384`) | `hu_moments` | `cv2.HuMoments` | `max_rel = 5.46e-12` | Double-precision parity |
| `checkerboard` (`200×200`) | `shi_tomasi` + `corner_subpix` | `cv2.cornerSubPix` | `49` corners; `max = 0.0000`, `mean = 0.0000` | Sub-`1e-4` px parity |
| `stereo_motorcycle` (`185×125`, Middlebury 2014 4×) | `stereo_sgm` (`lr=None`) | GT disparity (`num_disp=20`) | `cov=1.000`, `EPE=0.683 px`, `bad-1=10.4%`, `bad-2=7.3%` | 8-path 5×5 Census SGM |
| `stereo_motorcycle` (`185×125`, Middlebury 2014 4×) | `stereo_sgm` (`lr=1.5`) | GT disparity (`num_disp=20`) | `cov=0.967`, `EPE=0.568 px`, `bad-1=8.1%`, `bad-2=5.5%` | L–R consistency filters occlusions |

### B. Synthetic Geometry, Calibration, RANSAC & Marker Parity

| Operation | Reference | Measured Error / Result | Notes |
|---|---|---|---|
| `rgb_to_gray_rec709` | Exact Rec. 709 | `max_abs = 1` (u8 rounding) | Unified integer luma |
| `resize_nearest_rgb` | `skimage.transform.resize(order=0)` | **Exact pixel equality (`True`)** | Pixel-center `(i+0.5)*src/dst` |
| `homography_dlt` | Ground truth / `cv2.findHomography(0)` | `err_vs_gt = 1.190e-13` (`err_vs_cv = 1.590e-05`) | Normalized DLT recovers exact GT |
| `find_homography_ransac` (30% outliers) | Ground truth | `inliers >= 21`, `err < 1e-6` | MSAC + DLT refit |
| `find_fundamental_ransac` (25% outliers) | Ground truth (`threshold_px=0.5`) | `24/24` inliers, `max_sampson < 1e-6` | Zero-padded 8-pt solver |
| `fundamental_7pt` / `find_fundamental_7pt_ransac` | `cv2.findFundamentalMat(FM_7POINT)` | `3/3` roots, **`sampson = 4.678e-13`** (`cv2 = 1.158e-5`), `16/16` inliers | Hartley-normalized cubic + Newton polish |
| `essential_5pt` / `find_essential_5pt_ransac` | `cv2.findEssentialMat(RANSAC)` | `6` roots, **`dist_gt = 4.965e-15`**, `16/16` inliers (27% outliers; works on planar & pure-axis scenes) | Nistér degree-10 Aberth–Ehrlich + `SO(4)` basis mixing |
| `essential_8pt` + pose | Ground truth | `rot_err_rad = 0.000e+00`, `t_dir_err = 4.670e-15` | 20/20 cheirality inliers |
| `p3p_grunert` | Ground truth | `min_t_err < 1e-8`, `min_r_err < 1e-8` | Grunert quartic |
| `pnp_ippe` | `cv2.solvePnPGeneric(SOLVEPNP_IPPE)` + `solvePnPRefineLM` | `2/2` dual minima, branch 0 **`r_err = 0.000e+00`, `t_err = 8.948e-16`**, branch 1 **`r_diff = 2.08e-5 rad`** | Pure L2 LM polish eliminates Necker-cube flip & matches OpenCV+LM on both branches |
| `pnp_epnp` | `cv2.solvePnP(SOLVEPNP_EPNP)` | **`r_err = 0.000e+00`, `t_err = 5.257e-15`** (`vs_cv = 0.0`) | `O(N)` 3-D & IPPE-backed tilted/near-planar EPnP |
| `pnp_planar_homography` / `pnp_dlt` + LM | Ground truth | `rms_px < 1e-6` (`6.72e-14` non-planar) | Exact recovery |
| `BrownConrady::unproject` | `cv2.projectPoints` round-trip | `max_abs = 1.110e-16` | Damped Newton inversion |
| `calibrate_camera_brown_conrady` | `cv2.calibrateCamera` | `rms_px < 1e-4`, `fx/fy/cx/cy < 1.0 px`, `k1 < 0.01` | Full 5-coeff distortion |
| `stereo_rectify_rotations` | `cv2.stereoRectify` invariants | `R2·R·R1ᵀ = I`, `t_rect.{y,z} = 0` (`< 1e-10`) | Orthonormal `det = +1` |
| `detect_aruco_4x4_markers` (warped + lighting ramp) | Rendered `id=0` (`0x456F`) & `ARUCO_DICT_4X4_50` | `1/1` warped (`< 3 px`), `2/2` lighting gradient | Local adaptive mean + per-patch Otsu + `corner_subpix` |
| `detect_apriltag_36h11` (`APRILTAG_36H11_CODES`, 587 tags) | `cv2.aruco.ArucoDetector(DICT_APRILTAG_36h11)` | `4/4` rotated tags (`0, 42, 255, 586`), **`max_err = 0.6078 px`**, `4/4` warped+gradient | Dual-pass adaptive + 6×6 mean-cell decode + `IPPE` pose |
| `detect_charuco_corners` (`ARUCO_DICT_4X4_50`) | `cv2.aruco.CharucoBoard` / `CharucoDetector` (`5×4`) | `12/12` corners (`max_err < 0.75 px`), `12/12` warped+gradient, `11/12` single-corner occlusion | Saddle-verified subpixel corners (no hallucination) |
| `kabsch_rigid` / `umeyama_similarity` | Ground truth | `r_err ~ 6.66e-16`, `s_err = 2.22e-16` | Double-precision parity |
| `stereo_sgm` (synthetic `d_gt=6`) | Ground truth | `bad-2.0 < 0.05` (pass) | 8-path + L–R check |

## 2. Dataset-Schema Validation Benchmarks (`open_source_datasets.rs`, `5/5` passed)

> These are **offline deterministic schema-compatible fixtures** (no network
> fetch required in CI) matching the exact file/evaluation schemas of standard
> public benchmarks:

1. **BAL (`.txt` schema):** Parses, serializes, and optimizes a 5-camera /
   24-point / 120-observation radial problem (`BalConvention::BundlerNegZ` default
   and `OpenCvPosZ`) across all three monomorphized solvers (`DenseCholesky`,
   `SparseLu`, `IterativePcg`), reducing RMS from `> 2.0 px` to `< 1e-3 px`.
2. **OpenCV Chessboard Calibration schema:** 6-view `8×6` planar target with
   subpixel jitter recovers `(fx, fy, cx, cy)` within `< 3.0 px` via Zhang's method.
3. **Middlebury Stereo schema:** Two-depth textured stereo pair (`96×64`,
   `d ∈ {5, 10}`) achieves `EPE < 0.75 px` and `bad-2.0 < 10%` under 8-path Census SGM.
4. **HPatches Homography + ORB schema:** Projective-warped textured frame
   (`160×120`) achieves `MMA@3px >= 0.70` and homography transfer error `< 2.0 px`.
5. **TUM RGB-D / EuRoC Trajectory schema:** 50-pose spiral trajectory alignment
   achieves `ATE < 1e-10` under both `kabsch_rigid` and `umeyama_similarity`.

## 3. Criterion Microbenchmarks (`theia_benchmarks.rs`, release profile, post-Stage-16 `5c96adf`)

Measured via `cargo +1.97.0 bench --manifest-path repos/theia/Cargo.toml --bench theia_benchmarks -- --sample-size 10 --warm-up-time 0.2 --measurement-time 0.5`:

| Benchmark | Mean Estimate | 95% Interval (low – high) | Change vs Pre-Stage-16 (`2eacb26`) |
|---|---:|---:|---:|
| `resize_area_256_to_64` | `50.225 µs` | `50.163 µs – 50.332 µs` | **`-13.97%`** (horizontal LUTs + stack accumulators) |
| `gaussian_blur_256_k5` | `163.41 µs` | `162.95 µs – 163.70 µs` | **`-67.26%`** (**`3.05×` faster**, interior slice + row-major pass) |
| `canny_256` | `934.48 µs` | `920.03 µs – 947.85 µs` | **`-68.85%`** (**`3.21×` faster**, tangent-sector NMS, no `nms` plane) |
| `detect_fast9_256` | `1.1405 ms` | `1.1317 ms – 1.1526 ms` | **`-10.11%`** (cardinal-first reject + precomputed ring offsets) |
| `extract_orb_256` | `2.2634 ms` | `2.2527 ms – 2.2769 ms` | **`-10.34%`** (`OnceLock` disk offsets + interior raw slice) |
| `essential_8pt_24pts` | `11.165 µs` | `11.142 µs – 11.205 µs` | `-0.00%` (untouched) |
| `pnp_lm_24pts` | `717.75 ns` | `716.08 ns – 720.38 ns` | `+5.48%` initial / `704.89 ns` (`-1.80%`, 20-sample recheck; noise on untouched `theia-calib`) |
| `schur_ba_dense_cholesky` | `42.881 µs` | `42.730 µs – 43.054 µs` | **`-7.82%`** (flat CSR + hoisted LM buffers + symmetric fill) |
| `schur_ba_sparse_lu` | `52.060 µs` | `51.967 µs – 52.197 µs` | **`-7.83%`** (flat CSR + hoisted LM buffers + symmetric fill) |
| `schur_ba_iterative_pcg` | `52.505 µs` | `52.371 µs – 52.660 µs` | **`-9.78%`** (flat CSR + hoisted LM buffers + symmetric fill) |
| `stereo_sgm_64x48_d16` | `1.1649 ms` | `1.1536 ms – 1.1819 ms` | **`-13.66%`** (`u8` cost vol, >60% peak RAM cut, reusable `SgmWorkspace`) |

## 4. Real Open-Source Photogrammetry Datasets (`real_public_datasets.rs`, Stage 12a)

### Tier 1 — Offline Committed Fixtures (`datasets/tier1/`, `1.1 MB` total, always on)

| Dataset | Pipeline | Measured Result |
|---|---|---|
| UW GRAIL BAL `ladybug-12` (`12` cams, `400` pts, `2,957` obs) | `DenseCholesky` / `SparseLu` / `IterativePcg` | `6.2046 → 0.6980 px` (all 3 identical, `12` iters; filters `11` behind-cam obs) |
| OpenCV VGG `graf1 → graf3` (`400×320`, scaled `H1to3p.xml`) | `extract_sift` + `match_descriptors` + `find_homography_ransac` | `1,706/1,706` kps, `75` matches, `MMA@3px = 0.533`, `31` inliers, `corner_err = 1.280 px` |
| OpenCV VGG `graf1 → graf3` | `extract_orb` + `Hamming256` | `800/800` kps, `59` matches |
| OpenCV `left01..06.jpg` | `Photo::decode_jpeg` + `shi_tomasi_corners` + `corner_subpix` | `720` real chessboard corners (`120/img`) |
| Middlebury `aloeL/R.jpg` (`160×138`, native `consus-raster 0.8.1` `decode_camera_base`) | 8-path `stereo_sgm` (`num_disp=32`, `lr=1.5`) | `19,394 / 22,080` valid (`87.8%`), `mean_disp = 9.27 px` |

### Tier 2 — Opt-in Cached Benchmarks (`scripts/fetch_datasets.py --tier 2 --verify`, `5/5` passed in `2.50s` release)

| Dataset | Pipeline | Measured Result |
|---|---|---|
| UW GRAIL BAL `ladybug-49` (`49` cams, `7,776` pts, `31,843` obs) | `DenseCholesky` / `SparseLu` / `IterativePcg` (`10` iters) | `7.3136 → 1.0553 px` (`0.08s` / `0.07s` / `0.11s`; filters `31` behind-cam obs) |
| OpenMVG `SceauxCastle` (`11` Kodak Z612 EXIF JPEGs; **`11/11` decoded natively** on `consus-raster 0.8.1` via `decode_camera_base`, closing [`consus#464`](https://github.com/ryancinsight/consus/issues/464)) | `parse_optical_exif` + `SensorDatabase` + SIFT + `find_essential_ransac` | `11/11` EXIF parsed (`5.85 mm`, `35 mm`-eq, `f_px@640=621.93`); `11/11` decoded; `E` RANSAC verified |
| Middlebury 2014 `Motorcycle` (`370×250`, GT `disp0.pfm`, `d=37`) | 8-path `stereo_sgm` (`lr=1.5`) | `cov = 92.1%`, **`EPE = 0.743 px`**, `bad-1 = 8.23%`, `bad-2 = 5.51%`, `0.08s` |
| Middlebury `templeRing` (views `0, 2, 4`, calibrated `templeR_par.txt`) | SIFT + `triangulate_two_view` | `276` matches, `266` inlier 3-D pts, **`mean_reproj = 0.276 px`** |
| BOP `T-LESS` CAD (`obj_000001`, `000005`, `000010`) | `gaia::read_ply` + `localize_device_from_cad` / `PointToPlane<HuberLoss>` | Pt2Pt `t = 0.005–0.007 mm`, `r = 0.012–0.019°`; Pt2Pl `t = 0.012–0.015 mm`, `r = 0.030–0.162°`, `rms = 0.057–0.059 mm` |

*Note: `pnp_lm_24pts` starts at the exact `pnp_dlt` solution of a noiseless scene, so LM converges on its initial residual check in 1 iteration.*

## 5. Meshroom / AliceVision Gap-Closure Validation (Stages M1–M5)

End-to-end validation on OpenSDT's real clinical MRI head (`Head-cleaned-LPS-mm.stl`) + `700-00021-rev2` curved dot veneer orbit (`opensdt-vision/tests/reprocess_mri_and_photogrammetry.rs`, `native::reconstruct`):

| Metric | Before (`depth_sweep_zncc`, `3 mm` dense `140³` TSDF, unoccluded color) | After (`VocabIndex`, `F-RANSAC`, `SparseLu`, `PatchMatch` MVS, `DepthMapFilter`, `2 mm` `SparseTsdfVolume`, `gaia` cleanup, occluded color) |
|---|---:|---:|
| Registered / matched cameras | `5 / 8` (pre-`AreaOr`: `6 / 8`) | **`6 / 8`** |
| Reliable tracks | `52` (pre: `59–60`) | **`66`** |
| Median BA reprojection error | `1.182 px` (pre: `1.438 px`) | **`1.100 px`** |
| Marker check median / p90 | `0.0124 / 0.0320 mm` | **`0.0100 / 0.0266 mm`** |
| Mesh triangles / vertices | `78,210 / 48,215` (pre: `82,112 / 50,898`) | **`110,084 / 60,579`** |
| Registered skin triangles (`archive::review_reconstruction`) | `2,366` (pre: `3,361`) | **`16,341`** (**`4.9×`–`6.9×`**) |
| Surface check inliers | `111` (pre: `125`) | **`408`** (**`3.3×`**) |
| Head-to-MRI fit median error | `0.89 mm` (pre: `1.35 mm`) | **`0.72 mm`** (**`-46.7%`**) |
| End-to-end release test runtime (3 tests) | `2.18–2.66 s` | **`3.59–3.65 s`** |

## 6. Real Upstream Learned-Vision ONNX Validation & Cross-Backend GPU Shaders

Executed natively on pure-Rust Atlas **`coeus-nn 0.46.0`** (`ryancinsight/Coeus#850` + `#851`, `bfbe88230515c3b2b51b24c50067574467c8f2eb`) + crates.io **`consus-onnx 0.6.0`** (`ryancinsight/consus#477`), with zero third-party ONNX runtime dependencies.

### A. Real Upstream `.onnx` Checkpoints on `graf1.png -> graf3.png` (`theia-vision --features coeus`)

`tier2_coeus_real_superpoint_lightglue_and_xfeat_on_graf` (**`1.06s`** release, `THEIA_ONNX_CACHE=/tmp/theia-onnx-cache`):

| Pipeline | Keypoints | Matches | RANSAC Inliers | `H1to3p` Corner Error |
|---|---:|---:|---:|---:|
| Classical `extract_sift` (baseline, Tier 1) | `1,706 / 1,706` | `75` | `31` | `1.280 px` |
| Real `superpoint.onnx` + `superpoint_lightglue.onnx` | `512 / 512` | `239` | **`226` (`94.6%`)** | **`0.352 px`** |
| Real `xfeat.onnx` + `match_learned_descriptors` | `1,024 / 1,024` | `190` | **`80`** | `3.297 px` |

*(Direct `coeus-nn` vs out-of-repo ONNX Runtime 1.32.0 oracle parity on `graf_crop0/1`: `xfeat.onnx` `971 == 971`, `max_abs kpts = 0.000e+00`, `max_abs desc = 3.949e-07`; `matching.onnx` `295 == 295`; `superpoint.onnx` exact shapes `(1, 353, 2) / (1, 353) / (1, 353, 256)`; `superpoint.onnx + superpoint_lightglue.onnx` `105/106` (`99.1%`) exact `(12.0, 8.0)` matches in `0.27s`.)*

### B. Cross-Backend WGSL Shader Lowering (via `hephaestus-wgpu 0.51.3` SSOT) & Multi-OS CI

- **Zero direct `naga` in `theia`:** Removed `[dev-dependencies] naga` from `theia-mvs/Cargo.toml` and moved portable shader validation/lowering into **`hephaestus-wgpu 0.51.3`** ([`ryancinsight/hephaestus#677`](https://github.com/ryancinsight/hephaestus/pull/677), live on crates.io alongside `hephaestus-metal 0.51.3`).
- `hephaestus-wgpu 0.51.3` adds opt-in `dx12 = ["wgpu/dx12"]` and `shader-validation = ["dep:naga"]` features, zero-copy packed `ShaderCapabilities`, ZST-monomorphized targets (`WgslTarget`, `VulkanSpirvTarget`, `Dx12HlslTarget<MAJOR, MINOR>`, `MetalMslTarget`, `PortableComputeTargets`), reusable `ShaderValidationWorkspace` (`Validator::reset()`, `spv::Writer`, retained `Vec<u32>`/`String` scratch buffers), lock-sharded 128-bit streaming content-hashed `ShaderValidationCache` on `moirai_sync::sync::ConcurrentHashMap`, and parallel `validate_batch<T>`.

### C. Stage 2 Heterogeneous Multi-Accelerator Routing (`hephaestus-core 0.53.2` / `hephaestus-wgpu 0.51.4`)

- Merged [`ryancinsight/hephaestus#678`](https://github.com/ryancinsight/hephaestus/pull/678) (`11/11` CI green) and published SemVer-compatible patch cohort (`hephaestus-core 0.53.2`, `hephaestus-host 0.50.2`, `hephaestus-wgpu 0.51.4`, `hephaestus-cuda 0.51.2`, `hephaestus-rocm 0.51.2`, `hephaestus-metal 0.51.4`) via [`Crates.io Release` run `52793165704`](https://github.com/ryancinsight/hephaestus/actions/runs/52793165704).
- Added `hephaestus_core::routing` (`DeviceKindSet` covering all 11 `DeviceKind`s incl. `Npu`, `Tpu`, `Fpga`, `Dsp`, `Asic`; `ExecutionModelSet` covering all 6 `ExecutionModel`s; `RouteConstraints`; ZST `RoutingPolicy` impls `ThroughputPolicy`, `LowLatencyPolicy`, `LowPowerPolicy`, `LocalityFirstPolicy`; `AcceleratorRouteRegistry` with symmetric peer links and deterministic fingerprinting; bounded `RouteDecisionCache` with 128-bit streaming key; `HeterogeneousRouter` with Viterbi linear DP, DAG aggregation, shared `MemoryRegulator` pressure shedding, and `AdaptiveDispatchRegulator::effective_weight_multiplier`), `TransferPlan::between` `DirectPeer` detection for same-vendor TPU/ASIC meshes + `TransferPlan::between_with_peer_link`, `AcceleratorTopology::Custom` compute weighting, `WgpuDevice::enumerate_device_profiles`, and ZST `MoiraiDispatchExecutor`.
- Wired optional `theia::routing` (`PhotogrammetryRouter`, `PhotogrammetryStage`, gated behind `gpu` in `theia-vision`; zero default GPU/ML/naga deps). Live verified: `theia` default **`125` passed**, `--all-features` **`143` passed** (incl. 3 new `routing::tests::*`), Tier 2 `--features coeus -- --ignored` **`6/6` in `2.53s`**, `pytest` parity **`25/25` in `1.66s`**, OpenSDT `opensdt-vision --features gpu-mvs,coeus-learned --release` **`59` unit + `3` integration in `2.11s`**.
- `crates/theia-mvs/src/gpu.rs` verifies both `theia-mvs-patchmatch` and `theia-mvs-depth-filter` via `validate_batch::<WgslTarget>` and `validate_batch::<PortableComputeTargets>` (`2/2` passed, cache hits confirmed on second pass).
- `.github/workflows/ci.yml`: enforces zero direct `naga` references and zero default `wgpu`/`coeus`/`onnx`/`naga` deps, plus multi-OS GPU CI (Linux Lavapipe Vulkan + `shader-validation`, Windows DX12 WARP via `gpu-dx12,shader-validation`, macOS Metal `--all-features`).
- **Staged Atlas Roadmap:** Stage 1 (completed here: Hephaestus SSOT + opt-in DX12 + CI), Stage 2 (heterogeneous routing across `themis` topologies, `moirai` queues, `mnemosyne` arenas, and concurrent DX12/Vulkan/CUDA/Metal/NPU backends), Stage 3 (compute-only typed `hephaestus-ir` over `mnemosyne-arena` + `DialectScalar` emitting SPIR-V/MSL/DXIL/PTX directly).

### D. Stage 3 Compute-Only Typed `hephaestus-ir 0.1.2` & Crates.io `coeus-nn 0.46.0`

- Merged [`ryancinsight/hephaestus#679`](https://github.com/ryancinsight/hephaestus/pull/679) (`11/11` CI green, `hephaestus-ir 0.1.0` / `hephaestus-wgpu 0.51.5` / `hephaestus-metal 0.51.5`), hardening PR [`ryancinsight/hephaestus#680`](https://github.com/ryancinsight/hephaestus/pull/680) (`11/11` CI green, `0.1.1` / `0.51.6`, SemVer gate extended to `hephaestus-ir`), and adversarial-review follow-up [`ryancinsight/hephaestus#681`](https://github.com/ryancinsight/hephaestus/pull/681) (`11/11` CI green), publishing **`hephaestus-ir 0.1.2`**, **`hephaestus-wgpu 0.51.7`**, and **`hephaestus-metal 0.51.7`** to crates.io ([`Crates.io Release` run `52818411301`](https://github.com/ryancinsight/hephaestus/actions/runs/52818411301)).
- `hephaestus-ir 0.1.2` provides a zero-`naga`, zero-GPU-driver compute-only typed SSA IR over `mnemosyne-arena` 64-byte-aligned `AlignedVec` symbol tables & reusable `EmitWorkspace`, `TypedValue<T>` zero-cost handles (`size_of == 4`), single-pass `O(N)` validator with lexical SSA scope dominance + host-shareable checks + 128-bit content hash, deterministic zero-initialization for all `VarId` locals across all 5 targets (SPIR-V `OpConstantNull`, WGSL `= T()`, MSL `= T(0)`, HLSL `= (T)0`, PTX single-immediate `mov.u32` + `setp.ne.u32` / `mov.*`), HLSL 4-lane-padded `Vec3` `_StorageElem` stride parity + explicit `cbuffer`/`packoffset` std140 layout, WGSL `@align(4)` & MSL `alignas(4)` / `alignas(align) packed_<T>3` uniform parity (verified live via `naga` struct offset inspection and Apple Metal 2.3 `static_assert(__builtin_offsetof(...))`), explicit MSL 2.3 `bf16` rejection, kernel-scoped PTX `.shared` symbols (`smem$<entry>$<name>`), `moirai_sync`-backed bounded `CompiledKernelCache`, and zero-sized `KernelDialect` + `DialectScalar` target emitters for binary SPIR-V 1.3 (`SpirvTarget`, independently cross-validated against `naga::front::spv` + `naga::valid::Validator`), WGSL (`WgslIrTarget`), Metal MSL 2.3 (`MslTarget`, compiled live on Apple Silicon `Metal.framework`), DX12 HLSL SM 6.0 (`HlslTarget`), and NVIDIA PTX 7.8 (`PtxTarget`).
- Measured release lowering benchmark on `hephaestus-ir 0.1.2` (Apple Silicon): **`9.10 µs/kernel`** across all 5 targets vs **`78.61 µs/kernel`** for `naga` (**`8.6×` faster** cold lowering; **`30.4 ns`** cached hit).
- Wired optional `theia::ir` (`PhotogrammetryIrCatalog`, `build_depth_confidence_filter_kernel`, `build_image_box_filter_kernel`, `WgpuIrCompiler`, gated behind `gpu`; zero default GPU/ML/naga deps) with live GPU depth-confidence filter verification matching CPU ground truth.
- Live verified on `hephaestus-wgpu 0.51.7` / `hephaestus-ir 0.1.2` / `coeus-nn 0.46.0`: `theia` default **`125` passed**, `--all-features` **`145` passed**, Tier 2 `--features coeus -- --ignored` **`6/6` in `2.60s`**, `pytest` parity **`25/25` in `2.16s`**, zero `naga` hits in manifests/`src/`, zero default GPU/ML/naga deps; OpenSDT `opensdt-vision --features gpu-mvs,coeus-learned --release` **`59` unit + `3` integration in `2.28s`**.
- Resolved [`ryancinsight/Coeus#852`](https://github.com/ryancinsight/Coeus/issues/852) (yanked broken `coeus-nn 0.45.0` and re-ran `rust-release.yml` run `52790589771`): **`coeus-nn 0.46.0`**, `coeus-tensor 0.45.0`, and `coeus-core 0.17.0` are live on crates.io; dropped all `Coeus.git` pins from `theia` and OpenSDT.

### E. Vendor-Compiler CI Verification (`spirv-val`, `ptxas`, `dxc`) & Native `consus-raster 0.8.1` Decoding

- Merged [`ryancinsight/hephaestus#686`](https://github.com/ryancinsight/hephaestus/pull/686) (`7c6e7a5`, **`12/12` CI checks green**), adding live vendor-compiler verification over 11 kernels and publishing **`hephaestus-ir 0.1.4`**, **`hephaestus-wgpu 0.51.9`**, and **`hephaestus-metal 0.51.9`** ([`Crates.io Release` run `52835242021`](https://github.com/ryancinsight/hephaestus/actions/runs/52835242021)):
  - **Khronos `spirv-val --target-env vulkan1.1`** (macOS Homebrew `SPIRV-Tools v2026.5` & CI `ubuntu-24.04`): caught and fixed `OpLoopMerge` placement in `Inst::ForRange` (`targets/spirv.rs`).
  - **NVIDIA `ptxas --gpu-name sm_75`** (CI `nvidia/cuda:13.2.1-devel-ubuntu24.04`): passed on first run.
  - **Microsoft Windows SDK `dxc.exe` (`cs_6_0` / `cs_6_2 -enable-16bit-types`)** (CI `windows-latest`): caught `float16_t3 : packoffset(c0.z)` overflow; fixed in `targets/hlsl.rs` by packing overflowing `f16` vector uniform fields into `uint` slots unpacked bit-exactly via `asfloat16((uint16_t)...)`.
  - **Apple `Metal.framework` MSL 2.3** (macOS CI & local): passed with compile-time `static_assert(__builtin_offsetof(...))`.
- Upgraded `theia` to **`consus-raster 0.8.1`** (`Photo::decode_jpeg` → `jpeg::decode_camera_base`) and removed the `strip_app1_app2` fallback and `100_7108.JPG` skip in `real_public_datasets.rs`: all **`11/11` SceauxCastle JPEGs** and `aloeL/R.jpg` now decode natively.
- Live verified on `consus-raster 0.8.1` / `hephaestus-core 0.53.3` / `hephaestus-ir 0.1.4` / `hephaestus-wgpu 0.51.9`: `theia` default **`125` passed**, `--all-features` **`145` passed**, Tier 2 `--features coeus -- --ignored` **`6/6` in `2.89s`**, `pytest` parity **`25/25` in `2.26s`**, zero `naga` hits in manifests/`src/`, zero default GPU/ML/naga deps; OpenSDT `opensdt-vision --features gpu-mvs,coeus-learned --release` **`59/59` unit (`0.33s`) + `3/3` integration (`2.28s`)**.

### F. Caching, Allocation & Correctness Hardening (`hephaestus-core 0.53.4`, `hephaestus-ir 0.1.5`, `hephaestus-wgpu 0.51.10`)

- Filed & resolved [`ryancinsight/hephaestus#693`](https://github.com/ryancinsight/hephaestus/issues/693), [`#694`](https://github.com/ryancinsight/hephaestus/issues/694), and [`#695`](https://github.com/ryancinsight/hephaestus/issues/695) via [`ryancinsight/hephaestus#696`](https://github.com/ryancinsight/hephaestus/pull/696) (**`12/12` CI checks green** incl. `macOS Metal`, `CUDA/ptxas`, `ROCm`, `WGPU`, `Host-side`/`spirv-val`, `DXC`, `SemVer`, `Lockfile`, and `Release identity`), publishing all 7 ADR 0068 patch crates via automated OIDC (`hephaestus-core 0.53.4`, `hephaestus-ir 0.1.5`, `hephaestus-wgpu 0.51.10`, `hephaestus-metal 0.51.10`, `hephaestus-host 0.50.5`, `hephaestus-cuda 0.51.5`, `hephaestus-rocm 0.51.5`; [`Crates.io Release` run `52874895549`](https://github.com/ryancinsight/hephaestus/actions/runs/52874895549), all HTTP `200`):
  - **`hephaestus-core 0.53.4` (`#693`):** Preserved valid prefix/interior segments in `HeterogeneousRouter::route_linear_viterbi` backtracking when an intermediate or tail stage is unroutable; added zero-alloc `RouteCacheKey::compute_with_pressures` and shared read-lock `RouteDecisionCache::get_shared` with `AtomicU64` counters; flattened Viterbi DP tables and CSR candidate lists; eliminated candidate `Vec` in `route_stage`.
  - **`hephaestus-ir 0.1.5` (`#694`):** Removed outer `RwLock` from `CompiledKernelCache` with bounded FIFO eviction via `ConcurrentHashMap::remove`; reused `EmitWorkspace` scratch across SPIR-V emission & structural verification; eliminated per-symbol `Vec` allocs in `encode_op_str` and per-field `String` allocs in `hlsl::write_packoffset`; inline stack control frames for SPIR-V/PTX/validator and packed `u8` SSA value flags for `<= 256` values; wrapped HLSL `packoffset` cleanly across 16-byte register boundaries and rejected uniform fields exceeding `byte_size`.
  - **`hephaestus-wgpu 0.51.10` (`#695`):** Added bounded device-scoped `WgpuIrPipelineCache` on `WgpuDevice` with cheaply cloneable `Arc`-backed `WgpuIrPipeline`, reusable `layout_entries` scratch in `WgpuIrCompiler`, and zero-alloc `core::array::from_fn` stack bind-group entries in `dispatch_sync` (`<= 16` bindings); bounded `ShaderValidationCache` with FIFO eviction (`DEFAULT_SHADER_VALIDATION_CACHE_CAPACITY`, `with_capacity`, `clear`); fixed `Dx12HlslTarget<MAJOR, MINOR>::TARGET_ID` collisions via `((MAJOR & 0x0F) << 4) | (MINOR & 0x0F)`.
- Release lowering benchmark (`hephaestus-ir 0.1.5` vs `naga`, Apple Silicon, clean idle run): **`9.11 µs/kernel`** (5 targets) vs **`77.63 µs/kernel`** (**`8.5×` faster** than `naga`, vs `8.3×` / `9.13 µs` baseline), cache hit **`28.5 ns`** (vs `29.8 ns` baseline), checksum `(6372800, 5948000, 1491200)` unchanged.
- `theia` allocation & cache hardening:
  - `theia-mvs/src/zncc.rs`: stack `[f64; 256]` patch buffers, hoisted per-pixel reference-patch sampling/centering/variance in `depth_sweep_zncc` (eliminating `steps`× redundant reference resamplings and heap allocations), factored `sample_centered_ref_patch` + `score_src_patch`, added direct-vs-hoisted parity test.
  - `theia-mvs/src/gpu.rs`: `Mutex<GpuMvsHostScratch>` + on-demand reusable dynamic uniform `wgpu::Buffer`s for `patchmatch_mvs` & `filter_depth_maps`, exact pre-allocation, single-pass `host_state` unpack.
  - `theia-mvs/src/texturing.rs`: flat 2-allocation CSR row buckets (`row_offsets`, `row_tris`) replacing `atlas_height` heap `Vec`s.
  - `theia-imgproc/src/capture.rs`: checked `Vec::with_capacity` for RGB/gray JPEG decode and zero-clone move when `Orientation::Normal`.
  - `theia-features/src/coeus_learned.rs`: reusable `heatmap_buf`, single-pass dustbin `exp` (50% fewer `expf` calls), zero-clone `sc == 1` slice borrow, deferred descriptor sampling after mask/sort/truncate, compact `Vec` output lookup replacing `HashMap`s, reusable matcher scratch buffers (`kpts0_buf`, `kpts1_buf`, `desc0_buf`, `desc1_buf`), and 4-way unrolled L2 loop in `match_learned_descriptors`.
- Live verified on `hephaestus-core 0.53.4` / `hephaestus-ir 0.1.5` / `hephaestus-wgpu 0.51.10`: `theia` default **`125` passed**, `--all-features` **`145` passed**, Tier 2 `--features coeus -- --ignored` **`6/6` in `2.91s`**, `pytest` parity **`25/25` in `1.92s`**, zero `naga` hits in manifests/`src/`, zero default GPU/ML/naga deps; OpenSDT `opensdt-vision --features gpu-mvs,coeus-learned --release` **`59/59` unit (`0.27s`) + `3/3` integration (`2.26s`)**.

### G. Automatic Monomorphized/DAG Fusion, Numerical-Integrity Hardening & Internal IR Migration (`hephaestus-core 0.53.5`, `hephaestus-ir 0.1.9`, `hephaestus-wgpu 0.51.14`)

- Filed & resolved [`ryancinsight/hephaestus#704`](https://github.com/ryancinsight/hephaestus/issues/704) and [`#705`](https://github.com/ryancinsight/hephaestus/issues/705) via [`ryancinsight/hephaestus#706`](https://github.com/ryancinsight/hephaestus/pull/706) (merged `3eb0ca5`, **`12/12` CI checks green**), publishing `hephaestus-ir 0.1.8`, `hephaestus-wgpu 0.51.13`, and `hephaestus-metal 0.51.13` via automated OIDC ([`Crates.io Release` run `53035396236`](https://github.com/ryancinsight/hephaestus/actions/runs/53035396236), HTTP `200`).
- Follow-up numerical-correctness & test-integrity audit filed as [`ryancinsight/hephaestus#707`](https://github.com/ryancinsight/hephaestus/issues/707) and resolved via [`ryancinsight/hephaestus#708`](https://github.com/ryancinsight/hephaestus/pull/708) (merged `479946d`, **`12/12` CI checks green** incl. `spirv-val`, `DXC`, `ptxas`, `macOS Metal`, `ROCm`, `WGPU`, `SemVer`, `Version bump guard`, `Published provider upgrade`, `Lockfile integrity`, `ADR index`, `Release identity`), publishing **`hephaestus-ir 0.1.9`**, **`hephaestus-wgpu 0.51.14`**, and **`hephaestus-metal 0.51.14`** via automated OIDC ([`Crates.io Release` run `53043843778`](https://github.com/ryancinsight/hephaestus/actions/runs/53043843778), all verified HTTP `200`):
  - **Exact IEEE `±inf` reduction identities (`fusion.rs`, `lib.rs`):** Floating-point `ReduceOp::Max`/`Min` initialize with `±inf` (`f32`/`f64`/`f16` cast of `±inf`) instead of finite `±MIN`/`±MAX` (`±65504`), verified across `spirv-val`, `ptxas`, `dxc.exe`, and Apple `Metal.framework`.
  - **Overflow-safe `gelu_tanh` (`fusion.rs`):** Clamped argument to `[-15.0, 15.0]` before `tanh` so `x = ±1e20` returns finite `1e20`/`0.0` instead of `NaN` on fast-math drivers.
  - **Dead-node elimination, canonical `fingerprint` & `strict_ieee()` (`fusion.rs`):** `FusedExprGraph` eliminates unreachable nodes from emission and hashes dense live-only node IDs; `FusedExprGraph::strict_ieee()` preserves unfused rounding and `-0.0` sign bits.
  - **Typed resource & uniform layout validation (`fusion.rs`, `adaptive_ir.rs`):** All four `synthesize_fused_*` entry points validate `required_inputs`/`required_params` (`Err(IrError::InvalidResourceRef)`); `WgpuAdaptiveIrExecutor::upload_params<T>` validates `params_extra.len()` divisibility and mirrors `ComputeBuilder::uniform_buffer` std140/WGSL alignment (`f64` at `8`, `f16` stepping by `4`).
  - **Replaced constant-input benchmark with rigorous non-uniform parity (`hephaestus-wgpu --release --test adaptive_ir_fusion`):** `n=65537` mixed-sign non-uniform inputs, separate fused/unfused output buffers, full-array elementwise check against both unfused and `f64` CPU reference: **`220 µs`** single-pass fused vs **`384 µs`** unfused 3-pass (**`1.75×` speedup**, **`max_vs_unfused=1.907e-6`**, **`max_vs_cpu=1.570e-6`**, **`range=15.276`**, **`0` vs `2` intermediates**); also verified every tuner candidate (`n=4099`, elementwise + all 4 `ReduceOp`s), tails `[1..4099]`, all-negative & `±inf` reductions, `gelu_tanh(±1e20)`, `dispatch_batched` (`batch_err=5.509e-6`), `WgpuVectorOps::<f32>` (`vec_ops_err=9.611e-7`), and error rejections.
- Pre-existing CI flake filed separately as [`ryancinsight/hephaestus#710`](https://github.com/ryancinsight/hephaestus/issues/710) (`integration_contract_cases_share_process_devices` 60s `nextest` timeout on both `master` and PR runners).
- Strengthened `theia::ir::adaptive_fused_photometric_ssd_lowers_and_matches_cpu_on_gpu` in `crates/theia-vision/src/ir.rs` to validate varying intensities on both `n = 4096` and non-power-of-two `n = 4099` against `f64` CPU SSD (`rel < 1e-5`).
- Live verified on `hephaestus-core 0.53.5` / `hephaestus-ir 0.1.9` / `hephaestus-wgpu 0.51.14` / `eunomia 0.14.7`: `theia` default **`125` passed**, `--all-features` **`146` passed** (incl. `7/7` `theia-vision --all-features --lib`), Tier 2 `--features coeus --release -- --ignored` **`6/6` in `2.93s`**, `pytest` parity **`25/25` in `2.46s`**, zero `naga` hits in manifests/`src/`, zero default GPU/ML/naga deps; OpenSDT `opensdt-vision --features gpu-mvs,coeus-learned --release` (`e299043`) **`59/59` unit (`0.28s`) + `3/3` integration (`2.30s`)**.

### H. Zero-Alloc DAG Analysis, Cached `DeviceProfile`, Batched Fused IR & `theia` Monomorphization (`hephaestus-ir 0.1.10`, `hephaestus-wgpu 0.51.16`, `hephaestus-metal 0.51.16`)

- Filed & resolved [`ryancinsight/hephaestus#714`](https://github.com/ryancinsight/hephaestus/issues/714) via [`ryancinsight/hephaestus#715`](https://github.com/ryancinsight/hephaestus/pull/715) (rebased onto Round 6 PR [`#712`](https://github.com/ryancinsight/hephaestus/pull/712) `40421ed`, merged `f88f726`, **`12/12` CI checks green**), publishing **`hephaestus-ir 0.1.10`**, **`hephaestus-wgpu 0.51.16`**, and **`hephaestus-metal 0.51.16`** via automated OIDC ([`Crates.io Release` run `53057059304`](https://github.com/ryancinsight/hephaestus/actions/runs/53057059304), all verified HTTP `200`):
  - **`hephaestus-ir 0.1.10` (`fusion.rs`):** Stack-first `INLINE_DAG_CAP = 64` helpers (`with_live_nodes`, `hash_live_nodes`) for `required_inputs_and_params`, `fingerprint`, and `emit_dag` (`0` heap allocations for DAGs `<= 64` nodes; spills cleanly to `Vec` past `64`, verified with `spirv-val` and live GPU).
  - **`hephaestus-wgpu 0.51.16` (`ir_dispatch.rs`, `adaptive_ir.rs`, `vector/kernels.rs`):** Extracted `validate_and_create_bind_group` (preserving `device.cached_limits()` from `#712`) and added `dispatch_batched_retaining` for safe pooled uniform retention inside `BatchGuard`; cached `DeviceProfile` keyed by `Weak<WgpuIrPipelineCache>` on `WgpuAdaptiveIrExecutor`; deduplicated elementwise/map-reduce paths via monomorphized helpers; added `execute_fused_graph_map_reduce` and `execute_fused_elementwise_batched`; collapsed `vector/kernels.rs` IR and fallback generators via `VectorIrOp` and `binary_vector_source<T, const SCALE_SOURCE: bool>`.
  - **Contract timing diagnostics (`contracts.rs`, addresses `#709` & `#710`):** `HEPHAESTUS_CONTRACT_TIMING=1` profiling on Apple Metal (`241` cases, `24.85 s`) pinpointed `contract::qr_accumulated_q_matches_host_reference` at **`17.58 s / 24.85 s` (`70.7%`)** — posted to [`#709`](https://github.com/ryancinsight/hephaestus/issues/709#issuecomment-8268019786) and [`#710`](https://github.com/ryancinsight/hephaestus/issues/710#issuecomment-8268020079).
  - **Live Apple Metal release measurements (`adaptive_ir_fusion`, `8/8`):**
    - Pre-rebase idle (`0.51.15` vs `0.51.14`): `n=65537 fused_single_pass_us=161` (down from `220 µs`, **`-26.8%`**, `2.57×` vs `413 µs` unfused 3-pass, `max_vs_unfused=1.907e-6`, `max_vs_cpu=1.570e-6`); `batched_3stage_us=226` vs `sync_3stage_us=2107` (**`9.32×`**, `max_err_vs_cpu=1.045e-6`, `0.000e0` vs sync).
    - Rebased on `40421ed` (`0.51.16`, parallel CPU load): `n=65537 batched_3stage_us=301 sync_3stage_us=593` (**`1.97×`**, `max_err_vs_cpu=1.045e-6`, `0.000e0` vs sync); `fused_single_pass_us=272 unfused_3pass_us=384` (**`1.41×`**, `max_vs_unfused=1.907e-6`, `max_vs_cpu=1.570e-6`, `0.05s` total).
- **`theia` monomorphizations & batched DAG IR test:**
  - `theia-imgproc/src/filter.rs`: unified `gaussian_blur_f32<B>` and `gaussian_blur<B>` via zero-cost `BlurSample` trait + `separable_horizontal_pass<B, P>` + `separable_vertical_row<B>` (with checked `try_reserve_exact` on `row_acc`).
  - `theia-mvs/src/{tsdf,sparse_tsdf}.rs`: unified `TsdfVolume::extract_mesh` and `SparseTsdfVolume::extract_mesh` via shared `extract_marching_tets_cell<K>` (`edge_vertex`, `emit_oriented_tri`, `tet_linear_gradient`), adding degenerate-triangle filtering & exact per-tet linear gradient orientation to `SparseTsdfVolume` (+ regression test `sparse_tsdf_has_no_degenerate_triangles_and_consistent_outward_normals`).
  - `theia-vision/src/ir.rs`: added live GPU test `batched_photometric_normalization_and_dag_ssd_match_cpu_on_gpu` exercising `execute_fused_elementwise_batched` + `execute_fused_graph_map_reduce` on `n = 4099`.
- **Live verified on `hephaestus-core 0.53.5` / `hephaestus-ir 0.1.10` / `hephaestus-wgpu 0.51.16`:** `fmt --check`, default & `--all-features` `clippy -D warnings`, `RUSTDOCFLAGS="-D warnings" doc --all-features --no-deps`, `theia` **`148` passed** (`--all-features`, incl. `8/8` `theia-vision --all-features --lib`), Tier 2 `--features coeus --release -- --ignored` **`6/6` in `2.96s`**, `pytest` parity **`25/25` in `2.38s`**, all `11` Criterion benchmarks `--test` OK, `ZERO_DEFAULT_GPU_ML_NAGA_DEPS`, `ZERO_NAGA_HITS`; OpenSDT `opensdt-vision --features gpu-mvs,coeus-learned --release` (`2bb5b23`) **`59/59` unit (`0.50s`) + `3/3` integration (`2.63s`)**.