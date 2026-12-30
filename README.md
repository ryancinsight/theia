# Theia

Atlas computer vision and photogrammetry in Rust.

The first crate, `theia-camera`, converts bounded Consus optical metadata into typed focal priors. Supply the active long-axis sensor width only when the lens and crop are known. A 35 mm equivalent is the second choice, followed by an image-size estimate. All three are initialization values for refinement.

Run `cargo test --workspace` to check the implementation. The borrowed EXIF fields require `consus-raster` 0.6.3 or later in the 0.6 series.

`theia-features::tracking::KalmanFilter3D` tracks reconstructed metric points in
one fixed coordinate frame. Supply the prior instant, then strictly later
capture instants on the same clock. Use one filter per independently visible
feature. Pixel detections require reconstruction before this interface.
The camera metadata crate does not depend on the tracker.
