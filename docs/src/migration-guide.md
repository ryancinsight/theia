# Migration Guide & Filed Issues

## Exact Migration Scope (Verified 2026-12-28)

Total identified duplicate/legacy CV code across sibling repos: **8,796 LOC** in `ritk` plus `opensdt-vision::surface_fit`.

| Source Crate / Module | LOC | Baseline Tests (`--locked`) | Registry Status | Target `theia` Crate |
|---|---:|---|---|---|
| `ritk-photogrammetry` | 3,952 | 12/12 passed (8.38s) | Unpublished (HTTP 404) | `theia-imgproc`, `theia-features`, `theia-markers`, `theia-mvs`, `theia-localize` |
| `ritk-spatial::{sfm, tracks, rays, surface, surface_patches}` | 4,844 | 25/25 passed (1.33s) | Published `0.10.0` (deletion requires **`0.11.0`**) | `theia-core`, `theia-calib`, `theia-sfm`, `theia-localize` |
| `opensdt-vision::surface_fit` | — | Active named consumer | — | `theia-localize` (`SupportPlane`, ICP), `tyche-core`, `consus-onnx`/`coeus-nn` |

## Symbol Replacement Map

| Legacy Symbol / Pattern | `theia` Replacement |
|---|---|
| `ritk_photogrammetry::capture` unchecked EXIF/TIFF & `"Pixel 10a"` `6.4 mm` hardcode | `theia::imgproc::capture::{parse_optical_exif, SensorDatabase, Photo}` (`consus#450`) |
| 3× private PRNG/hash functions (`sfm/geometry.rs`, `support.rs`, `rays.rs`) | `theia::core::DeterministicRng` (backed by `tyche_core::SplitMix64`) |
| `support.rs` calling `leto::FixedMatrix::symmetric_eigen` (`leto#491`) | `theia::localize::fit_support_plane` (uses `leto_ops::symmetric_eigen_jacobi`) |
| 3× duplicate `SimpleRadial` / `Lens` / `CameraModel` | `theia::core::SimpleRadial<T>` implementing `CameraModel<T>` |
| 2× duplicate Kabsch/SE(3) | `theia::calib::{kabsch_rigid, umeyama_similarity}` |
| Undamped radial undistortion (`marker.rs`) | `CameraModel::unproject` (damped backtracking Newton, `< 1e-10 px`) |
| Artificial `>= 8` limit in `resect` | `theia::calib::resect` (`>= 6` RANSAC / `>= 4` LM) |
| Raw `[f64; 3]` math in `rays.rs` | `theia::calib::{UnitRay, intersect_rays}` with `leto::Vector3<f64>` & `aequitas::Angle` |
| Inconsistent RGB→gray luminance formulas | `theia::imgproc::color::rgb_to_gray_rec709` (unified Rec. 709) |
| Rev2 cranial rig / hand-clutter hardcodes | Parameterized `theia::core::MaskPredicate` & `theia::markers::CurvedDotRigConfig` |

## Provider-First Branches (Prepared & Verified)

Three isolated upstream branches were prepared without modifying dirty user working trees:

| Repository | Branch | Commit | Verification |
|---|---|---|---|
| `atlas` | `docs/adr-0080-theia` | `26f272dd` | ADR 0080 (`docs/adr/0080-theia-photogrammetry-vision.md`); strict ADR index & stale-side checks passed. Rebase `docs/adr/INDEX.md` after PR `atlas#997` (ADR 0079 `daedalus`) lands. |
| `consus` | `feat/450-optical-exif` | `551264aa` | Exposes bounded `OpticalExif` / `parse_optical`; `fmt`, `clippy -D warnings`, **97/97** unit + **1/1** integration + **2/2** doc-tests passed. |
| `gaia` | `feat/445-isosurface-gating` | `10723051` | Adds `marching_cubes_gated` & `marching_cubes_masked` over monomorphized `extract_impl`; **29/29** isosurface tests, `clippy -D warnings`, rustdoc passed. |

## Merged Upstream PRs & Closed Issues (5/5)

| Issue | Status | Merged PR | Summary |
|---|---|---|---|
| [`consus#450`](https://github.com/ryancinsight/consus/issues/450) | **CLOSED** | [`consus#456`](https://github.com/ryancinsight/consus/pull/456) | Bounded `OpticalExif` / `parse_optical` in `consus-raster::exif` |
| [`gaia#445`](https://github.com/ryancinsight/gaia/issues/445) | **CLOSED** | [`gaia#459`](https://github.com/ryancinsight/gaia/pull/459) | `marching_cubes_gated` & `marching_cubes_masked` in `gaia::isosurface` |
| [`gaia#457`](https://github.com/ryancinsight/gaia/issues/457) | **CLOSED** | [`gaia#460`](https://github.com/ryancinsight/gaia/pull/460) | Replace production `rand` in `seeds.rs` with `tyche-core` |
| [`athena#275`](https://github.com/ryancinsight/athena/issues/275) | **CLOSED** | [`athena#276`](https://github.com/ryancinsight/athena/pull/276) | Bump `leto-ops` from `0.57.0` to `0.60.0` |
| [`leto#491`](https://github.com/ryancinsight/leto/issues/491) | **CLOSED** | [`leto#637`](https://github.com/ryancinsight/leto/pull/637) | Scale-invariant deviatoric `3×3`/`2×2` `FixedMatrix::symmetric_eigen` (bumps `leto 0.56.2` / `leto-ops 0.61.1`) |

## Filed GitHub Issues (17/17 across Rounds 1–3)

### Round 1 — Initial Migration & Provider Gaps (9)

- **ritk:**
  - [#1865](https://github.com/ryancinsight/ritk/issues/1865) — `ritk-photogrammetry::capture`: duplicate unchecked EXIF/TIFF parser & hardcoded `"Pixel 10a"` `6.4 mm` sensor width
  - [#1866](https://github.com/ryancinsight/ritk/issues/1866) — 3 private PRNG/hash holdouts instead of `tyche-core`
  - [#1867](https://github.com/ryancinsight/ritk/issues/1867) — `support.rs` calls `leto::FixedMatrix::symmetric_eigen` (`leto#491` now closed via `leto#637`)
  - [#1868](https://github.com/ryancinsight/ritk/issues/1868) — 3× `SimpleRadial`, 2× Kabsch/SE(3), undamped radial undistortion, raw `[f64; 3]` rays math, `*_leto` names, artificial `>= 8` limit in `resect`
  - [#1869](https://github.com/ryancinsight/ritk/issues/1869) — Rev2 cranial rig / hand-clutter mask / `"jaw or scalp"` hardcodes & inconsistent luminance formulas
  - [#1870](https://github.com/ryancinsight/ritk/issues/1870) — `ritk` `Cargo.lock` compiles duplicate `moirai` and `mnemosyne` versions
- **consus:** [#450](https://github.com/ryancinsight/consus/issues/450) (**CLOSED** via [`#456`](https://github.com/ryancinsight/consus/pull/456)) — expose bounded optical EXIF tags in `consus-raster::exif`
- **gaia:** [#445](https://github.com/ryancinsight/gaia/issues/445) (**CLOSED** via [`#459`](https://github.com/ryancinsight/gaia/pull/459)) — add zero-cost per-voxel validity & support gating to `gaia::isosurface`
- **opensdt:** [#13](https://github.com/ryancinsight/opensdt/issues/13) — consolidate `opensdt-vision` duplicate `surface_fit.rs` primitives + `tract-onnx`/`rand` onto `theia`, `consus-onnx`/`coeus-nn`, `tyche-core`

### Round 2 — Transitive Dependency & Filter Boundary Audit (4)

- **athena:** [#275](https://github.com/ryancinsight/athena/issues/275) (**CLOSED** via [`#276`](https://github.com/ryancinsight/athena/pull/276)) — `athena-leto 0.9.0` pins `leto-ops 0.57.0` instead of `0.60.0`
- **gaia:**
  - [#457](https://github.com/ryancinsight/gaia/issues/457) (**CLOSED** via [`#460`](https://github.com/ryancinsight/gaia/pull/460)) — `gaia-mesh` production dep on `rand 0.10.5` instead of `tyche-core`
  - [#458](https://github.com/ryancinsight/gaia/issues/458) — `gaia-mesh 0.13.0` pins `consus-zip 0.5.0` → `consus-compression 0.5.0`, duplicating `0.6.1`
- **ritk:** [#1873](https://github.com/ryancinsight/ritk/issues/1873) — clarify `ritk-filter` / `theia-imgproc` / `gaia` / `coeus` boundary (incl. migrating `ritk-filter/src/contour_extractor_2d.rs` 2-D marching squares under ADR 0077)

### Round 3 — Cross-Repo SSOT Redundancy Audit (4)

- **leto:** [#636](https://github.com/ryancinsight/leto/issues/636) — promote `SO(3)`/`SE(3)` Lie `exp`/`log` and Kabsch/Umeyama rigid SVD as shared SSOT in `leto` / `leto-ops`
- **ritk:** [#1875](https://github.com/ryancinsight/ritk/issues/1875) — consolidate `ritk-registration` Kabsch/Lie, `ScalarToRGBColormapFilter` → `iris-viz`, and `ritk-png`/`ritk-jpeg` `image` dep → `consus-raster`
- **kwavers:** [#2329](https://github.com/ryancinsight/kwavers/issues/2329) — consolidate constant-velocity 3-D Kalman filter with `theia-features` via generic `ConstantVelocityKalman<T, D>`
- **consus:** [#455](https://github.com/ryancinsight/consus/issues/455) — bump and release `consus-zip` against `consus-compression 0.6.1` to unblock `gaia#458`

*Pre-existing cross-referenced issues:* `atlas#996`, PR `atlas#997` (ADR 0079 `daedalus`), `atlas#983`, `ritk#1798`, `ritk#1850`, `ritk#1783`, `ritk#1473`, `leto#491` (**CLOSED**), `leto#545`, `leto#611`, `coeus#757`, `coeus#758`.