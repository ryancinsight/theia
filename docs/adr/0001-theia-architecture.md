# ADR 0001: `theia` Photogrammetry & Computer Vision Architecture

- Status: Accepted
- Date: 2026-12-28
- Class: `[arch]`
- Relates to: Atlas ADR 0037 §3, ADR 0056, Decision 9
- Atlas registration remains proposed in ADR 0080 ([Atlas #1024](https://github.com/ryancinsight/atlas/issues/1024)). The separate Daedalus proposal is [Atlas PR #997](https://github.com/ryancinsight/atlas/pull/997). Acceptance here applies only to Theia.

## Context

Prior first-party photogrammetry and 2-D/3-D computer vision code was split
across `ritk-photogrammetry` (unpublished), `ritk-spatial::{sfm, tracks, rays, surface, surface_patches}`,
and `opensdt-vision::surface_fit`, with duplicated `SimpleRadial` structs,
private PRNGs, unchecked EXIF parsing, hand-rolled Levenberg–Marquardt,
and device-specific hardcodes.

## Decision

1. **Bounded context:** `theia` is a sibling Domain peer to `ritk` owning 2-D
   computer vision, projective camera geometry/calibration, features/flow,
   fiducials, SfM/BA, dense stereo/MVS, and metric device/person localization.
   N-D morphology, Euclidean distance transforms, and level sets remain owned
   by `coeus` (Atlas Decision 9). Medical volume formats and elastography
   block matching remain owned by `ritk`.
2. **Registry naming:** Bare `theia` is occupied on crates.io. The facade
   publishes as `theia-vision` with `[lib] name = "theia"`.
3. **Atlas SSOT first:** Zero third-party `nalgebra`, `rand`, `rayon`, `image`,
   `opencv`, or `tract-onnx` dependencies. All math, units, RNG, codecs,
   meshes, colormaps, parallelism, and iterative linear solvers resolve from
   Atlas providers (`eunomia`, `aequitas`, `tyche-core`, `leto`/`leto-ops`,
   `athena-core`, `consus-raster`, `gaia-mesh`, `iris-viz`, `moirai-runtime`,
   `hermes-simd`).
4. **Compile-time monomorphization:** Five static seams (`CameraModel<T>`,
   `ImageView<T, P>` + `BorderMode`/`Interpolation` ZSTs, `Ransac<M, S>`,
   `MaskPredicate`/`CalibrationTarget<T>`, and `BundleAdjuster<C, L, S>`)
   eliminate dynamic dispatch and duplicate structs.
5. **Strict quality bar:** `#![forbid(unsafe_code)]`, `missing_docs = "deny"`,
   `clippy::pedantic = "deny"`, `unwrap_used = "deny"`, `print_stdout = "deny"`,
   `print_stderr = "deny"`, `dbg_macro = "deny"`.
