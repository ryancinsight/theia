# Introduction

**theia** (Greek Titan of Sight) is the Atlas Domain repository for 2-D
computer vision, projective camera geometry and calibration, feature extraction
and matching, optical flow, fiducial markers, Structure-from-Motion (SfM),
dense stereo / Multi-View Stereo (MVS), and metric device/person localization
and 3-D representation from photographs.

## Registry Naming

Bare `theia` is occupied on crates.io (HTTP 200 as of 2026-12-28). Per Atlas
ADR 0037 §3 and ADR 0056, the workspace facade crate publishes as
**`theia-vision`** while exposing the ergonomic library name **`theia`** via
`[lib] name = "theia"`. All sibling crates (`theia-core`, `theia-imgproc`,
`theia-features`, `theia-calib`, `theia-markers`, `theia-sfm`, `theia-mvs`,
`theia-localize`) were verified unclaimed (HTTP 404).

## Bounded Context

`theia` is a sibling **Domain peer** to `ritk` aligned with Atlas Decision 9:

- **`theia` owns:** 2-D raster vision primitives, EXIF optical metadata
  adaptation, camera models and distortion inversion, feature detectors/matchers,
  optical flow, epipolar/PnP/triangulation/calibration solvers, fiducials,
  SfM/bundle adjustment, dense stereo/TSDF fusion, and metric device/person
  localization.
- **`coeus` owns (Decision 9):** N-D morphology, Euclidean/signed distance
  transforms, level sets (`coeus#757`, `coeus#758`), and neural-network
  inference (`coeus-nn`).
- **`ritk` owns:** 3-D/N-D physical-world medical volume formats, spacing-aware
  ITK/SimpleITK filters (`Spacing<D>`, HU/SUV, N4 bias, vesselness, anisotropic
  diffusion, 3-D Zucker–Hummel Sobel, 3-D ITK zero-crossing Canny, 3-D
  bilateral/median), clinical registration/elastography block matching, and
  clinical domain workflows. See
  [ritk / theia / coeus / gaia Boundaries](ritk-theia-coeus-boundaries.md)
  (`ritk#1873`).
- **`consus` owns:** Bounded image codecs (ADR 0077 PNG, JPEG), EXIF container
  parsing (`consus#450`, ADR 0063), and zero-copy ONNX protobuf reading
  (`consus-onnx`).
- **`gaia` owns:** Triangle mesh data structures, normals, and validity-gated
  isosurface extraction (`gaia#445`).

## Workspace Architecture

```text
                       ┌──────────────────┐
                       │   theia-vision   │  ([lib] name = "theia")
                       └────────┬─────────┘
         ┌───────────┬──────────┼──────────┬───────────┐
         ▼           ▼          ▼          ▼           ▼
   theia-localize  theia-mvs  theia-sfm  theia-markers  theia-calib
         │           │          │          │           │
         └───────────┴──────┬───┴──────────┴─────┬─────┘
                            ▼                    │
                     theia-features              │
                            │                    │
                            ▼                    │
                     theia-imgproc               │
                            │                    │
                            └─────────┬──────────┘
                                      ▼
                                 theia-core
```

Every crate compiles with:

- `edition = "2024"`, `rust-version = "1.95"`, `resolver = "3"`
- `unsafe_code = "forbid"`
- `missing_docs = "deny"`
- `clippy::pedantic = "deny"` (allowing `many_single_char_names` and `similar_names` for linear-algebra/vision clarity)
- `unwrap_used = "deny"`, `print_stdout = "deny"`, `print_stderr = "deny"`, `dbg_macro = "deny"` (CLI bridge `theia_parity_cli` explicitly allows `print_stdout`)

## Incremental Version-Controlled Delivery

`theia` was implemented in audited, `--no-ff`-merged stages on `main`:

| Stage | Branch | Crates / Scope |
|---|---|---|
| Stage 0 | `feat/stage-0-bootstrap` | Workspace manifests, lints, licenses, ADR 0001 |
| Stage 1 | `feat/stage-1-core` | `theia-core` |
| Stage 2 | `feat/stage-2-imgproc` | `theia-imgproc` |
| Stage 3 | `feat/stage-3-features` | `theia-features` |
| Stage 4 | `feat/stage-4-calib-markers` | `theia-calib`, `theia-markers` |
| Stage 5a | `feat/stage-5a-sfm` | `theia-sfm` |
| Stage 5b | `feat/stage-5b-mvs-localize` | `theia-mvs`, `theia-localize`, `theia-vision` facade |
| Stage 6a | `feat/stage-6a-parity-datasets` | Live OpenCV/scikit-image parity CLI + pytest, dataset benchmarks, Criterion suite |
| Stage 6b | `feat/stage-6b-docs` | mdBook documentation & README alignment |
| Stage 7a | `feat/stage-7a-core-imgproc-features` | Analytic Jacobians (all 5 camera models), Canny diagonal NMS, CLAHE clip redistribution, Bayer `Reflect101`, `rgb_to_ycrcb`, `tyche-core` BRIEF, Joseph Kalman update |
| Stage 7b | `feat/stage-7b-calib-markers-sfm` | Zero-padded 8-pt F/E/H + RANSAC wrappers, Grunert P3P, planar PnP, Brown–Conrady calibration, stereo rectification, ArUco 4×4 detector, BAL `-Z` multi-cam & coupled pose graph |
| Stage 7c | `feat/stage-7c-mvs-localize` | `moirai` ZNCC depth sweep & ray-Z fix, 8-path scanline SGM + L–R check, welded/oriented TSDF mesh, point-to-plane ICP & Jacobi support plane, dropped unused `hermes-simd` |
| Stage 8 | `feat/stage-8-real-datasets-parity-docs` | Real `skimage.data` offline photo parity (`camera`, `coins`, `astronaut`, `checkerboard`, Middlebury 2014 `stereo_motorcycle`), filter boundary guide, updated Criterion & ADR 0080 |
| Stage 9a | `feat/stage-9a-ssot-monomorphize` | `leto_ops::cholesky_solve` (replacing 2× duplicate Cholesky), `gaia::write_ply` (replacing duplicate PLY writer), monomorphized `ResampleKernel`/`GradientKernel3x3`/`IcpStep`, generic `CameraPose<T>`/`so3_exp<T>`/`so3_log<T>`, validated `try_new` camera constructors |
| Stage 9b | `feat/stage-9b-bughunt-fixes` | Fixed all 24 verified bug-hunt defects (ArUco 90°/270° rotation, Bouguet `stereo_rectify` upright canonicalization, P3P removable `0/0` & triple-root singularity, offset planar PnP centroid cheirality, horizon-safe `remap_gray`, `f32` `unproject` tolerance, TSDF per-tet gradient, and NaN/bounds guards) |