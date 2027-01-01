# Changelog

All notable changes to `theia` are documented in this file.

## theia-mvs 0.1.2

### Fixed

- [patch] Vertex coloring and both texture blend strategies share camera projection and depth checks. Depth offsets use the checked native address range. Truncated maps and invalid observations exclude the affected view (#10).
- [patch] Check rounded image bounds before narrowing projected coordinates. A distant vertex can no longer wrap to the first pixel (#11).

## theia-mvs 0.1.1

### Fixed

- [patch] Texture baking uses Gaia’s scale-aware triangle predicate. Small back-facing triangles no longer accept samples from the wrong side. Invalid vertex and UV references return numerical errors (#7).
- [patch] Check raster dimensions and row reference capacity. Borrow Gaia face connectivity, omit copied position and face buffers, and compact the raster in place (#8).

## [0.1.0] - 2026-12-28

- Initial incremental release implementing Stages 0–6b:
  - Atlas SSOT workspace bootstrap (`theia-vision` facade + 8 domain crates)
  - Migration of `ritk-photogrammetry` and `ritk-spatial::{sfm, tracks, rays, surface, surface_patches}`
  - OpenCV & scikit-image differential parity harness, open-source dataset validation, Criterion benchmarks, and mdBook documentation.
