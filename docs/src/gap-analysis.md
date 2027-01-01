# OpenCV & scikit-image Gap Analysis

Competitive review comparing **`theia v0.1.0`** against **OpenCV 5.1.0** and
**scikit-image 0.26.0** (the exact live versions installed in `.venv-parity`).

Legend:
- **✅ v0.1.0** — implemented, unit-tested, and/or parity-verified against live `cv2`/`skimage`
- **🗺️ Roadmap** — planned post-`v0.1.0` addition in `theia`
- **🔗 Atlas Peer** — intentionally owned by another Atlas crate (not duplicated in `theia`)

## Module-by-Module Parity Matrix

| Domain | OpenCV / scikit-image Capability | `theia` Status | Notes / Exact Module |
|---|---|---|---|
| **Core Image & Types** | `cv::Mat`, typed N-D arrays | ✅ v0.1.0 | `theia_core::Image<T, P>`, `ImageView`, `ImageViewMut`, ZST `BorderMode` / `Interpolation` |
| **I/O & EXIF** | `cv::imread`/`imwrite`, PIL/EXIF tags | ✅ v0.1.0 | `theia_imgproc::capture` (`consus-raster` + bounded `parse_optical_exif`, `SensorDatabase`) |
| **Color Spaces** | Rec. 709 gray, sRGB↔Linear, HSV, CIE Lab, YCbCr, YCrCb, Bayer RGGB | ✅ v0.1.0 | `theia_imgproc::color` (`astronaut` photo: `hsv` `2.36e-16`, `lab` `4.4e-3`, `ycrcb` `0.78`, Bayer interior `0.0` vs `cv2`) |
| **Resampling & Pyramids** | Nearest, bilinear, bicubic, area, triangle, Gaussian pyramid | ✅ v0.1.0 | `theia_imgproc::resize` (`nearest` exact vs `skimage`; `bilinear` `0.000` on `astronaut`; `bicubic` uses `a=-0.5` Catmull-Rom vs OpenCV `a=-0.75`) |
| **Filtering & Edges** | Gaussian, box, Sobel 3×3, Scharr 3×3, Canny, bilateral, median, CLAHE | ✅ v0.1.0 | `theia_imgproc::filter` (`camera` photo: `sobel`/`scharr` `0.0`, `median` interior `0`, `canny` `P/R = 1.000/0.894`) |
| **Morphology / EDT / Level Sets** | `erode`/`dilate`, `distanceTransform`, `morphological_chan_vese` | 🔗 Atlas Peer | Owned by **`coeus`** (Decision 9; `coeus#757`, `coeus#758`) |
| **3-D Medical Volumetric Filters** | Spacing-aware Gaussian, Zucker–Hummel Sobel, N4 bias, vesselness | 🔗 Atlas Peer | Owned by **`ritk-filter`** ([boundary guide](ritk-theia-coeus-boundaries.md), `ritk#1873`) |
| **Geometric Warps** | `remap`, `warpAffine`, `warpPerspective`, `initUndistortRectifyMap` | ✅ v0.1.0 | `theia_imgproc::warp` (`mean_abs = 0.0000` vs OpenCV) |
| **Segmentation & Shapes** | Otsu, binary threshold, 8-conn CC + props, convex hull, Douglas–Peucker, Hu moments, Hough lines | ✅ v0.1.0 | `theia_imgproc::contours` (`coins` photo: `otsu` `107=107`, `96` exact CCs, `hu` rel diff `5.46e-12`) |
| **Keypoints & Subpixel** | Noble, Harris, Shi–Tomasi, FAST-9, `cornerSubPix` | ✅ v0.1.0 | `theia_features::corners` (`checkerboard`: `49` corners, `corner_subpix` `max = 0.0000 px` vs `cv2`) |
| **Descriptors & Matching** | RootSIFT patch, ORB, SIFT, Hamming/L1 ratio match, motion coherence | ✅ v0.1.0 | `theia_features::{descriptors, matcher}` |
| **Optical Flow & Tracking** | Pyramidal IC-LK, dense LK, Farnebäck dense flow, DIS dense flow, 3-D Kalman filter | ✅ v0.1.0 | `theia_features::{flow, tracking}` (`camera` shifted `(+2.5, -1.75)` px: Farnebäck `EPE = 0.0831 px` vs `cv2` `0.1346 px`; `(+4.0, -2.5)` px: DIS `EPE = 0.0493 px` vs `cv2.DISOpticalFlow` `0.0308 px`) |
| **Dense Optical Flow (DIS)** | `DISOpticalFlow` (coarse-to-fine inverse compositional + variational refinement) | ✅ v0.1.0 | `theia_features::flow::calc_optical_flow_dis` (`DisFlowConfig`; `diff = 0.0501 px` vs `cv2.DISOPTICAL_FLOW_PRESET_MEDIUM` on `camera`) |
| **Camera Models** | Pinhole, SimpleRadial, Brown–Conrady (`k1,k2,p1,p2,k3`), Kannala–Brandt fisheye, Division | ✅ v0.1.0 | `theia_core::camera` (all 5 models round-trip `< 1e-10 px` & full analytic 2×N Jacobians) |
| **Rigid & Similarity Alignment** | Kabsch SE(3), Umeyama Sim(3) | ✅ v0.1.0 | `theia_calib::rigid` (`r_err = 6.66e-16`, `s_err = 2.22e-16`) |
| **Epipolar Geometry** | 5-pt Essential, 7-pt & 8-pt Fundamental/Essential, pose recovery, Homography DLT, RANSAC wrappers, Sampson | ✅ v0.1.0 | `theia_calib::epipolar` (5-pt `4.97e-15` vs GT, works on planar scenes & matches `cv2.findEssentialMat`; 7-pt `4.68e-13` vs `cv2.FM_7POINT` `1.16e-5`; `homography` `1.19e-13`) |
| **PnP & Triangulation** | P3P Grunert, `IPPE` dual-minimum planar PnP, `O(N)` EPnP (3-D + IPPE planar/near-planar), planar homography PnP, PnP DLT + Huber LM, `resect` (`>= 6` RANSAC / `>= 4` LM), 2-view/multiview triangulation, `intersect_rays` | ✅ v0.1.0 | `theia_calib::{pnp, triangulation}` (`pnp_ippe`: `r_err = 0.0`, `t_err = 8.95e-16` vs `cv2.SOLVEPNP_IPPE`; `pnp_epnp`: `r_err = 0.0`, `t_err = 5.26e-15`) |
| **Calibration & Rectification** | Zhang planar calibration, full Brown–Conrady LM calibration, stereo rectification rotations | ✅ v0.1.0 | `theia_calib::calibration` (matches `cv2.calibrateCamera` & `cv2.stereoRectify`) |
| **Fiducials & Targets** | `CalibrationTarget`, Chessboard, CirclesGrid, `CurvedDotRig` (`calibrate_curved_rig`, `propagate_curved_rig`), ArUco 4×4 (`DICT_4X4_50`), AprilTag `tag36h11` (all 587 codes), ChArUco boards | ✅ v0.1.0 | `theia_markers` (`detect_apriltag_36h11`: `4/4` rotated tags `max_err = 0.61 px` vs `cv2.aruco.DICT_APRILTAG_36h11` + `IPPE` pose; `CharucoBoard` saddle-verified) |
| **SfM & Bundle Adjustment** | Track graph (Chiba–Nishizeki 3-cycle + DSU), incremental SfM, Schur BA with fixed-camera metric anchoring (`fixed_cameras`; `DenseCholesky`, `SparseLu`, `IterativePcg`), coupled pose graph, BAL I/O (`BundlerNegZ`/`OpenCvPosZ`) | ✅ v0.1.0 | `theia_sfm` |
| **Dense Stereo / MVS** | ZNCC patch & depth sweep (`moirai`), `moirai`-parallel red-black checkerboard N-view slanted-plane `PatchMatch` MVS (`patchmatch_mvs` + stack view buffer, joint depth + 3-D normals), 8-path 5×5 Census SGM + L–R consistency, welded/oriented TSDF fusion & PLY export | ✅ v0.1.0 | `theia_mvs` (Middlebury 2014 `stereo_motorcycle` 4×: `EPE=0.568 px`, `bad-2.0=5.5%`; `patchmatch_stereo`/`patchmatch_mvs` recover 32° slanted plane & handle occluded source views) |
| **3-D Localization & ICP** | `SupportPlane` (Jacobi eigen), `SurfaceIndex` (`nearest` + `radius_search`), coherent patches, Point-to-Point / Point-to-Plane / Generalized ICP (`GICP`), `FPFH` 33-D descriptors (mutual-NN + normal-consistency + zero/NaN normal guard) + global RANSAC registration, device/person pipelines | ✅ v0.1.0 | `theia_localize` (`icp_generalized` + `global_register_fpfh_ransac` recovers 120° rigid pose with zero init `< 1e-4 rad`) |
| **Neural Vision / DNN** | `cv::dnn` | 🔗 Atlas Peer | `consus-onnx` (reader, [`consus#471`](https://github.com/ryancinsight/consus/pull/471) merged) + `coeus-nn` (optional `onnx` inference executor, [`Coeus#837`](https://github.com/ryancinsight/Coeus/pull/837)) |

## Key Differentiators vs OpenCV / scikit-image

1. **Pure safe Rust (`#![forbid(unsafe_code)]`)** with no C++/CMake toolchain or ABI friction.
2. **Physical units in the type system** via `aequitas` (`Length`, `Angle`) eliminating silent `mm` vs `m` bugs.
3. **Strict determinism** via `tyche-core::Counter<RansacDomain, SplitMix64>` so every RANSAC/test run reproduces identically across platforms.
4. **Damped Newton distortion inversion** across all five camera models, preventing divergence encountered in undamped iterations (`ritk#1868`).
5. **Exact geodesic angular metrics** (`so3_log(&rel).norm()`) avoiding `acos((tr - 1)/2)` precision collapse near zero rotation (`1e-15` vs `~2e-8`).