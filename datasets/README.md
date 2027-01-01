# Public Photogrammetry Datasets for `theia`

`theia` validates against real open-source photogrammetry and computer vision
datasets using a two-tier layout:

1. **Tier 1 (`datasets/tier1/`, committed, `< 1.5 MB` total)** — runs offline in
   every `cargo test --workspace`.
2. **Tier 2 (`~/.cache/theia-datasets` or `$THEIA_DATASET_DIR`, opt-in)** —
   fetched via [`scripts/fetch_datasets.py`](../scripts/fetch_datasets.py) and
   exercised via `cargo test --release --test real_public_datasets -- --ignored --nocapture`.

## Dataset Catalog

| ID | Tier | License | Ground Truth | Pipeline Exercised |
|---|---|---|---|---|
| `bal_ladybug_sub12.txt` | 1 | UW GRAIL public release | Original 12-cam connected subset of `problem-49-7776-pre.txt` (Bundler `-Z`) | `BalProblem`, `DenseCholesky`, `SparseLu`, `IterativePcg` |
| `opencv_calib/` (`left01..06.jpg`, `aloeL.jpg`, `aloeR.jpg`) | 1 | Apache-2.0 | Real chessboard corners & Middlebury Aloe rectified stereo pair | `Photo::decode_jpeg`, `shi_tomasi_corners`, `corner_subpix`, `stereo_sgm` |
| `opencv_graf/` (`graf1.png`, `graf3.png`, `H1to3p.xml`) | 1 | Apache-2.0 | VGG Graffiti viewpoint pair + scaled GT 3×3 homography (`0.5×` grayscale PNGs) | `consus_raster::png`, `extract_sift`/`extract_orb`, `match_descriptors`, `find_homography_ransac` |
| `bal_ladybug_49` | 2 | UW GRAIL public release | Full 49 cams, 7,776 points, 31,843 observations (`448 KB` bz2) | Full-scale real BAL Schur BA |
| `openmvg_sceaux_castle` | 2 | OpenMVG sample | 11 Kodak Z612 JPEGs with real EXIF focal lengths (`5.85 mm`, `35 mm`-eq) | `consus_raster::exif::parse_optical`, `SensorDatabase`, SIFT, `find_essential_ransac` |
| `middlebury_2014_motorcycle` | 2 | Middlebury Stereo 2014 | Structured-light `disp0.pfm` + `calib.txt` (`~105 MB`) | Real `stereo_sgm` EPE, `bad-1.0`, `bad-2.0`, coverage |
| `middlebury_temple_ring` | 2 | Middlebury MVS | 47 calibrated views + `templeR_par.txt` (`~11.7 MB`) | Real calibrated `triangulate_two_view` + 3rd-view reprojection |
| `bop_tless_models` | 2 | CC BY 4.0 | 30 industrial device CAD `.ply` meshes (`~33.5 MB`) | `gaia::read_ply`, `SurfaceIndex`, `PointToPlane` ICP device localization |
| `eth3d_courtyard_dslr` *(explicit opt-in)* | 2 | CC BY-NC-SA 4.0 | DSLR images + laser-scanner GT (`.7z`) | Optional heavy DSLR SfM/MVS benchmark (`--dataset eth3d_courtyard_dslr`) |

## Usage

```bash
# Fetch default Tier 2 datasets into ~/.cache/theia-datasets (or $THEIA_DATASET_DIR)
python3 scripts/fetch_datasets.py --tier 2 --verify

# Run Tier 1 (offline, always on)
cargo test --workspace

# Run Tier 2 real photogrammetry suite
cargo test --release --test real_public_datasets -- --ignored --nocapture
```
