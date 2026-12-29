# Theia

Atlas computer vision and photogrammetry in Rust.

The first crate, `theia-camera`, converts bounded Consus optical metadata into typed focal priors. Supply the active long-axis sensor width only when the lens and crop are known. A 35 mm equivalent is the second choice, followed by an image-size estimate. All three are initialization values for refinement.

Run `cargo test --workspace` to check the implementation. The workspace pins the Consus revision that provides borrowed EXIF fields until the corresponding registry release is available.
