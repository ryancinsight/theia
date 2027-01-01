# `ritk` / `theia` / `coeus` / `gaia` Component & Filter Boundaries

This page defines the **authoritative ownership boundary** separating
2-D photographic computer vision (`theia`), 3-D/N-D physical-world medical
image processing (`ritk`), N-D tensor/morphology/level-set primitives
(`coeus`), geometric meshes/isosurfaces (`gaia`), colormaps (`iris`), and
bounded codecs/containers (`consus`).

## Design Principle: Frame, Dimensionality, and Physical Semantics

| Criterion | `theia` (`theia-imgproc`, `theia-*`) | `ritk` (`ritk-filter`, `ritk-segmentation`, …) | `coeus` (Decision 9) |
|---|---|---|---|
| **Coordinate frame** | 2-D **camera / pixel frame** (sensor grid, projective rays) | N-D **physical patient/world frame** (`Spacing<D>`, `origin`, `direction`) | N-D **index / tensor frame** (shape, stride, device) |
| **Dimensionality** | Primarily **2-D** rasters & 2-D↔3-D multi-view geometry | Primarily **3-D / 4-D** clinical volumes | Generic **N-D** tensors (`D = 1..=N`) |
| **Intensity semantics** | sRGB, linear RGB, HSV, CIE Lab, YCbCr/YCrCb, Bayer RGGB, 8-bit luma | Hounsfield Units (HU), SUV, T1/T2 MR, PET/CT attenuation | Generic numeric tensors |
| **Reference libraries** | **OpenCV** / **scikit-image** | **ITK** / **SimpleITK** | PyTorch / SciPy `ndimage` |
| **Typical consumers** | Device/person localization, photogrammetry, SfM, MVS, fiducials | Clinical imaging, radiology, surgical/dental volumes, elastography | Shared N-D ops, ML inference (`coeus-nn`) |

## Filter-by-Filter & Component Ownership Matrix

| Capability / Filter | Owner Crate | Boundary Rationale & Status |
|---|---|---|
| **Bayer RGGB demosaicing** | `theia-imgproc::color` | Sensor-grid photographic ISP filter; OpenCV `COLOR_BAYER_BG2RGB` parity |
| **Color spaces (Rec. 709, sRGB, HSV, Lab, YCbCr, YCrCb)** | `theia-imgproc::color` | Photographic/display color spaces (not HU/SUV clinical scalars) |
| **2-D separable Gaussian & box blur** | `theia-imgproc::filter` | Pixel-space isotropic/fixed-sigma 2-D CV smoothing (`REFLECT_101` OpenCV parity) |
| **N-D spacing-aware Gaussian smoothing** | `ritk-filter` | Anisotropic physical `Spacing<D>` sigma in millimeters (ITK `RecursiveGaussianImageFilter`) |
| **2-D 3×3 Sobel & Scharr** | `theia-imgproc::filter` | Pixel-grid finite differences matching `cv2.Sobel` / `cv2.Scharr` bit-for-bit |
| **3-D Zucker–Hummel Sobel** | `ritk-filter` | 3-D volumetric physical-spacing gradient operator (ITK parity) |
| **2-D NMS + hysteresis Canny** | `theia-imgproc::filter` | 2-D OpenCV-style directional NMS edge detector |
| **3-D ITK zero-crossing Canny** | `ritk-filter` | 3-D volumetric Canny edge detection respecting `Spacing<3>` |
| **2-D bilateral & median filters** | `theia-imgproc::filter` | Photographic denoising (`cv2.bilateralFilter` / `cv2.medianBlur` parity) |
| **3-D bilateral & median filters** | `ritk-filter` | Volumetric medical denoising over physical neighborhoods |
| **2-D CLAHE** | `theia-imgproc::filter` | Tile-interpolated 8-bit photographic contrast enhancement |
| **N4 bias field correction, vesselness, anisotropic diffusion** | `ritk-filter` | Strictly medical MRI/CT physics & tubular enhancement |
| **2-D resize / Gaussian pyramid (`nearest`, `bilinear`, `bicubic`, `area`, `triangle`)** | `theia-imgproc::resize` | Screen/pyramid resampling for features & optical flow |
| **2-D affine / perspective / undistort warps & `remap`** | `theia-imgproc::warp` | Camera-frame lens & homography warping |
| **Clinical volumetric registration / elastography block matching** | `ritk-registration` | Physical patient-space deformable/rigid registration |
| **Otsu, 2-D connected components, convex hull, Douglas–Peucker, Hu moments, Hough lines** | `theia-imgproc::contours` | 2-D silhouette/contour/fiducial analysis (`cv2`/`skimage` parity) |
| **N-D mathematical morphology (erode/dilate/open/close), EDT/SDF, level sets** | **`coeus`** (Decision 9) | Shared N-D substrate (`coeus#757`, `coeus#758`); neither `theia` nor `ritk` duplicates it |
| **3-D Marching Cubes & validity/support-gated isosurfaces** | **`gaia`** (ADR 0075/0077) | Geometry/mesh extraction (`gaia#445` branch `feat/445-isosurface-gating`) |
| **2-D Marching Squares (`contour_extractor_2d.rs`)** | **`gaia`** (ADR 0077 target) | Currently misplaced in `ritk-filter/src/contour_extractor_2d.rs`; tracked in **`ritk#1873`** |
| **Image codecs (PNG, JPEG) & EXIF container parsing** | **`consus-raster`** (ADR 0063/0077) | Bounded I/O & optical EXIF tags (`consus#450` branch `feat/450-optical-exif`) |
| **ONNX protobuf reading vs neural inference** | `consus-onnx` (reader) / `coeus-nn` (inference) | Zero-copy protobuf decoding vs runtime execution |
| **Colormaps (`CoolWarm`, `Normalized`)** | **`iris-viz`** (ADR 0077) | Shared visualization presentation layer |
| **Camera models, epipolar/PnP, calibration, ArUco, SfM, MVS/TSDF, ICP localization** | **`theia-*`** | Photogrammetry & 2-D/3-D vision domain (`ritk#1865`–`#1870`, `opensdt#13`) |
| **Linear algebra, sparse LU, Jacobi eigen, Krylov PCG** | `leto` / `leto-ops` / `athena-core` / `athena-leto` | Single-source math & solver substrate (`leto#491`, `athena#275`) |
| **Deterministic PRNG & parallel runtime** | `tyche-core` / `moirai-runtime` | Replaces `rand`/`rayon` (`ritk#1866`, `gaia#457`) |

## Decision Checklist for New Filters

Before adding a filter to `theia-imgproc` or `ritk-filter`, answer three questions:

1. **Does it operate on N-D morphology, distance transforms, or level sets?**
   → Put it in **`coeus`** (Decision 9).
2. **Does it extract 2-D contours/iso-lines or 3-D isosurfaces/meshes from scalar fields?**
   → Put it in **`gaia`** (ADR 0075/0077).
3. **Does it require physical `Spacing<D>`, `origin`/`direction`, or clinical units (HU/SUV), or is it 3-D+ volumetric?**
   → Put it in **`ritk-filter`**.
   Otherwise, if it is a **2-D pixel/camera-frame OpenCV/scikit-image operator**,
   → Put it in **`theia-imgproc`**.

## Tracking Issues

- **`ritk#1873`** — Clarify `ritk-filter` / `theia-imgproc` / `gaia` / `coeus` boundary, including migrating `ritk-filter/src/contour_extractor_2d.rs` (2-D marching squares) to `gaia` under ADR 0077.
- **`coeus#757` / `coeus#758`** — N-D morphology, EDT/SDF, and level-set ownership under Decision 9.
- **`gaia#445`** — Per-voxel validity/support gating in `gaia::isosurface` (`marching_cubes_gated`, `marching_cubes_masked`).
- **`consus#450`** — Bounded optical EXIF tags in `consus-raster::exif` (ADR 0063).
