# Atlas SSOT & Monomorphization

`theia` enforces Atlas Single-Source-of-Truth (SSOT) reuse so foundational
mathematics, units, PRNGs, codecs, meshes, colormaps, parallelism, and iterative
solvers come from Atlas repositories rather than duplicated third-party crates.

## Atlas Provider Matrix

| Capability | Atlas Crate (workspace pin) | Replaces |
|---|---|---|
| Scalar traits (`RealField`) | `eunomia 0.14.1` | `num-traits` / ad-hoc float traits |
| Physical units (`Length`, `Angle`) | `aequitas 0.14.4` | raw `f64` millimeters/radians |
| Deterministic counter PRNG & Kalman | `tyche-core 0.8.0` | `rand` & private PRNGs (`ritk#1866` PR [`ritk#1907`](https://github.com/ryancinsight/ritk/pull/1907); `athena#277` PR [`athena#282`](https://github.com/ryancinsight/athena/pull/282); `CFDrs#864` PR [`CFDrs#866`](https://github.com/ryancinsight/CFDrs/pull/866); `kleio#214` PR [`kleio#216`](https://github.com/ryancinsight/kleio/pull/216); `hyperion#187` PR [`hyperion#188`](https://github.com/ryancinsight/hyperion/pull/188)); `KalmanFilter3D` delegates to `tyche_core::ConstantVelocityKalman<f64, 3>` |
| Dense/fixed matrices, vectors & `SO(3)` | `leto 0.58.0` | `nalgebra` (`leto#491` fixed & adopted; [`leto#636`](https://github.com/ryancinsight/leto/issues/636) **closed** via [`leto#638`](https://github.com/ryancinsight/leto/pull/638)); `theia-core::pose` delegates `skew`, `so3_exp`, and `so3_log` to `leto` |
| SVD, Cholesky, sparse LU, Jacobi eigen, rigid/similarity | `leto-ops 0.63.0` | hand-rolled decompositions (`leto_ops::cholesky_solve` in `theia-sfm`/`theia-calib`; `theia-calib::rigid` delegates `kabsch_rigid` & `umeyama_similarity` to `leto_ops`) |
| Iterative Krylov solvers (`Cg`) | `athena-core 0.9.0` + `athena-leto 0.10.2` | custom conjugate-gradient loops ([`athena#277`](https://github.com/ryancinsight/athena/issues/277) **closed** via [`athena#282`](https://github.com/ryancinsight/athena/pull/282), bumped to `0.10.2` in Stage 14a) |
| Image codecs & EXIF container | `consus-raster 0.8.0` | `image` crate / duplicate TIFF parser (`ritk#1865`; [`consus#450`](https://github.com/ryancinsight/consus/issues/450) closed via [`consus#456`](https://github.com/ryancinsight/consus/pull/456); [`consus#462`](https://github.com/ryancinsight/consus/issues/462) closed via [`consus#469`](https://github.com/ryancinsight/consus/pull/469); [`consus#464`](https://github.com/ryancinsight/consus/issues/464) **closed** via [`consus#470`](https://github.com/ryancinsight/consus/pull/470) — awaiting `consus-raster > 0.8.0` crates.io release to drop test workaround; `consus-onnx` executable model reader merged in [`consus#471`](https://github.com/ryancinsight/consus/pull/471); `theia-imgproc::parse_optical_exif` delegates to `consus_raster::exif::parse_optical`) |
| Mesh types, PLY export & RDP simplification | `gaia-mesh 0.16.2` | custom triangle soup structs & PLY writer (`theia-mvs` delegates to `gaia::infrastructure::io::ply::write_ply`; `theia-imgproc::douglas_peucker` delegates to `gaia::domain::geometry::polyline::simplify_polyline`; [`gaia#445`](https://github.com/ryancinsight/gaia/issues/445)/[`#461`](https://github.com/ryancinsight/gaia/issues/461)/[`#458`](https://github.com/ryancinsight/gaia/issues/458) **closed** via [`#459`](https://github.com/ryancinsight/gaia/pull/459)/[`#462`](https://github.com/ryancinsight/gaia/pull/462)/[`#468`](https://github.com/ryancinsight/gaia/pull/468), bumped to `0.16.2` in Stage 14a) |
| Depth colormaps | `iris-viz 0.4.2` | ad-hoc RGB LUTs |
| Parallel runtime | `moirai-runtime 0.12.1` | `rayon` (active in `theia-mvs::zncc` and `theia-mvs::patchmatch` red-black N-view MVS; zero direct `rayon` production deps) |

### Important Ownership Clarifications

- **`consus-onnx` vs `coeus-nn`:** `consus-onnx` ([`consus#471`](https://github.com/ryancinsight/consus/pull/471) merged) is a bounded, zero-copy ONNX **protobuf document reader**, not an inference runtime. Learned neural-network inference belongs to `coeus-nn` (optional `onnx` inference executor in [`Coeus#837`](https://github.com/ryancinsight/Coeus/pull/837), verified against `tract-onnx` across 14 real-image YuNet & FaceMesh 468 samples with `max_abs <= 7.63e-5`).
- **Image codecs vs EXIF ADRs:** ADR 0077 covers image codecs (PNG); EXIF
  parsing is governed by ADR 0063 (`consus#450`).
- **Decision 9 boundary:** N-D morphology, Euclidean/signed distance transforms,
  and level sets remain owned by `coeus` (`coeus#757`, `coeus#758`), not `theia`.
- **Filter boundary (`ritk-filter` vs `theia-imgproc` vs `gaia`):** See
  [ritk / theia / coeus / gaia Boundaries](ritk-theia-coeus-boundaries.md)
  (`ritk#1873`; `ritk-photogrammetry` / duplicate CV cleanup merged in [`ritk#1943`](https://github.com/ryancinsight/ritk/pull/1943)).

## Production Dependency Audit & Known Transitive Notes

Zero banned direct third-party dependencies (`nalgebra`, `rand`, `rayon`,
`image`, `opencv`, `tract-onnx`) appear in `Cargo.toml` or any
`crates/*/Cargo.toml`.

Known transitive dependency notes observed in `Cargo.lock` (post-Stage-14d):

- **Consolidated to single versions (zero Atlas math/codec/mesh duplicates):** `eunomia 0.14.1` (eliminated `0.13.18` via `consus-raster 0.8.0` / `apollo-dctdst-core 0.19.0`), `aequitas 0.14.4`, `athena-core 0.9.0`, `athena-leto 0.10.2`, `consus-core 0.5.2`, `consus-compression 0.6.2` (eliminated `0.5.0` via `gaia-mesh 0.16.2` / `consus-zip 0.6.0`), `consus-raster 0.8.0`, `gaia-cartesian 0.7.1`, `gaia-mesh 0.16.2`, `hermes-simd* 0.13.0`, `iris-viz 0.4.2`, `leto 0.58.0`, `leto-ops 0.63.0`, `moirai-* 0.12.0–0.12.2`, `tyche-core 0.8.0`.

1. **`criterion 0.5.1` (dev-dependency only):** pulls `rayon` exclusively when
   compiling the benchmark harness (`[[bench]] theia_benchmarks`), never for
   library or binary production builds.
2. **`moirai`/`leto`:** transitively resolve multiple `mnemosyne-*` lines
   (`0.8.0`/`0.13.0`, `mnemosyne-memory 0.11.0`/`0.16.0`,
   `mnemosyne-memory-core 0.3.1`/`0.4.0`/`0.8.0`), plus `getrandom 0.2`/`0.4` and `syn 2`/`3`.

## Compile-Time Monomorphization Seams

Rather than duplicating structs or introducing dynamic trait-object dispatch,
`theia` exposes compile-time generic seams across all crates (Stage 11b added
generic descriptor matching, format/sampler/coordinate warps, `f32`/`f64`
masks & RANSAC, `D`-D k-d tree, and const-generic SGM path directions):

| Seam | Trait / Type | Concrete Zero-Cost Implementations | Scalar / Const Genericity |
|---|---|---|---|
| Camera projection & distortion | `CameraModel<T: RealField>` | `Pinhole<T>`, `SimpleRadial<T>`, `BrownConrady<T>`, `KannalaBrandtFisheye<T>`, `DivisionModel<T>` | **Generic over `T: RealField`** |
| Robust loss weighting | `RobustLoss<T: RealField>` | `L2Loss`, `HuberLoss<T>`, `CauchyLoss<T>`, `TukeyLoss<T>` | **Generic over `T: RealField`** |
| Image border, resampling & 3×3 gradients | `BorderMode` / `ResampleKernel` / `GradientKernel3x3` | `Clamp`/`Reflect101`/`Wrap`/`ConstantZero`; `resize<P, K>` (`Nearest`, `Bilinear`, `Bicubic`, `BicubicKeys`, `Area`, `Triangle`); `gradient_3x3<K, B>` (`Sobel3x3`, `Scharr3x3`, `Prewitt3x3`) | Generic pixel format `P` on `Image<u8, P>` & kernel/border ZSTs |
| Geometric warps | `WarpSampler` / `CoordSource` via `warp_with<P, B, S, C>` | `Nearest`, `Bilinear`; `LookupMap`, `AffineInv`, `HomographyInv` (`remap`, `warp_affine`, `warp_perspective`, plus `*_gray` wrappers) | Generic over pixel format `P`, border `B`, sampler `S`, coord source `C` |
| Descriptor matching | `DescriptorMetric<D>` via `match_descriptors<D, M>` | `Hamming256` (`[u8; 32]`), `L1Sift128` (`[u8; 128]`), plus `match_orb`/`match_sift` wrappers | Generic over descriptor `D` & metric ZST `M` |
| Pose & Lie algebra | `CameraPose<T>`, `skew<T>`, `so3_exp<T>`, `so3_log<T>` | Defaults to `T = f64` with `f32` monomorphization | **Generic over `T: RealField`** |
| Masking & RANSAC | `MaskPredicate<T>`, `MinimalSolver<T>`, `ScoringPolicy<T>`, `run_ransac_with<T, M, S>` | `FullFrame`, `EllipseMask<T>`, `BitmapMask`; `StandardRansac`, `Msac`; `Essential5PtSolver`, `Essential8PtSolver`, `Fundamental7PtSolver`, `Fundamental8PtSolver`, `HomographySolver` | **Generic over `T: RealField = f64`** (`run_ransac` wraps `f64`) |
| Spatial indexing | `SpatialPoint<T, const D: usize>` via `KdTree<P, T, D>` | `SurfacePoint` (`SurfaceIndex`: `nearest` + `radius_search`), `[T; D]` (`axis: u8`) | **Generic over `T: RealField = f64` & `const D: usize = 3`** |
| Stereo SGM aggregation | `aggregate_path<const DX: isize, const DY: isize>` | All 8 compile-time `(DX, DY)` sweep directions (zero `Box<dyn Iterator>` allocations) | **Const-generic `(DX, DY)`** |
| ICP alignment | `IcpStep` via `icp_align<S>` + `GeneralizedIcp<L>` | `PointToPoint` (Kabsch), `PointToPlane<L: RobustLoss<f64>>` (LM-damped IRLS), `GeneralizedIcp<L: RobustLoss<f64>>` (`icp_generalized`) | Generic over `L: RobustLoss<f64>` & `S: IcpStep` |
| Schur Bundle Adjustment | `BundleAdjuster<C, L, S>` with `S: SchurSolver` | `DenseCholesky` (`leto_ops::cholesky_solve`), `SparseLu` (`leto_ops::application::sparse::SparseLuSolver`), `IterativePcg` (`athena_core::Cg` + `LetoBackend`) | Generic over `C: CameraModel<f64>`, `L: RobustLoss<f64>`, `S: SchurSolver` |