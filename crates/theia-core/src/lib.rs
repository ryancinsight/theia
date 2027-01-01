//! Core monomorphized types and compile-time seams for `theia`.
//!
//! `theia-core` provides zero-cost abstractions shared across all `theia-*`
//! crates:
//! - [`Image`], [`ImageView`], [`ImageViewMut`] with static [`PixelFormat`],
//!   [`BorderMode`], and [`Interpolation`](Nearest) tags.
//! - [`CameraModel`] unifying `Pinhole`, `SimpleRadial`, `BrownConrady`,
//!   `KannalaBrandtFisheye`, and `DivisionModel` with damped Newton undistortion.
//! - [`CameraPose`] and `SO(3)` Lie-algebra helpers (`so3_exp`, `so3_log`) over `leto`.
//! - [`MaskPredicate`] replacing hardcoded ROI ellipses.
//! - [`RobustLoss`] M-estimator kernels.
//! - Deterministic [`run_ransac`] backed by `tyche-core::SplitMix64`.

pub mod camera;
pub mod error;
pub mod image;
pub mod loss;
pub mod mask;
pub mod pose;
pub mod ransac;

pub use camera::{
    BrownConrady, CameraModel, DivisionModel, KannalaBrandtFisheye, Pinhole, SimpleRadial,
    focal_px_from_physical,
};
pub use error::{Result, TheiaError};
pub use image::{
    Area, Bicubic, Bilinear, BorderMode, Clamp, ConstantZero, Gray, GrayF32, GrayF64, GrayImage,
    Image, ImageView, ImageViewMut, Nearest, PixelFormat, Reflect101, Replicate, Rgb, RgbImage,
    Rgba, RgbaImage, Triangle, Wrap,
};
pub use loss::{CauchyLoss, HuberLoss, L2Loss, RobustLoss, TukeyLoss};
pub use mask::{BitmapMask, EllipseMask, FullFrame, MaskPredicate};
pub use pose::{CameraPose, skew, so3_exp, so3_left_jacobian_inv, so3_log};
pub use ransac::{
    AcRansacConfig, AcRansacResult, DeterministicRng, MinimalSolver, Msac, RansacConfig,
    RansacDomain, RansacResult, ScoringPolicy, StandardRansac, run_ac_ransac, run_ransac,
    run_ransac_with,
};

/// Crate version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
