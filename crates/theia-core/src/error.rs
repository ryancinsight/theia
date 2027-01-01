//! Error types for `theia-core`.

use thiserror::Error;

/// Unified error type for core `theia` operations.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum TheiaError {
    /// Image dimensions overflowed `usize` or did not match buffer length.
    #[error(
        "invalid image buffer: expected {expected} elements for {width}x{height}, got {actual}"
    )]
    InvalidImageBuffer {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
        /// Expected element count.
        expected: usize,
        /// Actual buffer element count.
        actual: usize,
    },
    /// Invalid camera parameter (e.g., non-positive focal length or non-finite value).
    #[error("invalid camera parameter: {0}")]
    InvalidCameraParameter(&'static str),
    /// Invalid mask dimensions or parameters.
    #[error("invalid mask: {0}")]
    InvalidMask(&'static str),
    /// Degenerate or insufficient samples for a minimal solver / RANSAC run.
    #[error("insufficient samples: need at least {required}, got {available}")]
    InsufficientSamples {
        /// Minimum required sample count.
        required: usize,
        /// Provided sample count.
        available: usize,
    },
    /// Numerical failure (non-convergence or singular system).
    #[error("numerical failure: {0}")]
    Numerical(&'static str),
}

/// Convenience result alias for `theia-core`.
pub type Result<T> = core::result::Result<T, TheiaError>;
