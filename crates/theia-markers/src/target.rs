//! Generic [`CalibrationTarget`] trait and planar Chessboard / `CirclesGrid` targets.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use leto::Vector3;

/// Parametric calibration target whose 3-D model points are known in metric space.
pub trait CalibrationTarget: Sync {
    /// Target 3-D reference points in millimetres (target frame).
    fn points_mm(&self) -> &[Vector3<f64>];

    /// Physical spacing between adjacent target features.
    fn spacing(&self) -> Length<f64>;
}

/// Planar inner-corner chessboard calibration target (`cols x rows`).
#[derive(Clone, Debug)]
pub struct ChessboardTarget {
    /// Number of inner corners horizontally.
    pub cols: usize,
    /// Number of inner corners vertically.
    pub rows: usize,
    /// Square edge length.
    pub square_size: Length<f64>,
    points: Vec<Vector3<f64>>,
}

impl ChessboardTarget {
    /// Build a planar `cols x rows` chessboard target lying on `z = 0`.
    #[must_use]
    pub fn new(cols: usize, rows: usize, square_size: Length<f64>) -> Self {
        let s = square_size.in_unit::<Millimeter>();
        let mut points = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            for c in 0..cols {
                points.push(Vector3::new(c as f64 * s, r as f64 * s, 0.0));
            }
        }
        Self {
            cols,
            rows,
            square_size,
            points,
        }
    }
}

impl CalibrationTarget for ChessboardTarget {
    fn points_mm(&self) -> &[Vector3<f64>] {
        &self.points
    }

    fn spacing(&self) -> Length<f64> {
        self.square_size
    }
}

/// Symmetric planar circles-grid calibration target (`cols x rows`).
#[derive(Clone, Debug)]
pub struct CirclesGridTarget {
    /// Number of circle centers horizontally.
    pub cols: usize,
    /// Number of circle centers vertically.
    pub rows: usize,
    /// Center-to-center spacing.
    pub center_spacing: Length<f64>,
    points: Vec<Vector3<f64>>,
}

impl CirclesGridTarget {
    /// Build a planar circles grid lying on `z = 0`.
    #[must_use]
    pub fn new(cols: usize, rows: usize, center_spacing: Length<f64>) -> Self {
        let s = center_spacing.in_unit::<Millimeter>();
        let mut points = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            for c in 0..cols {
                points.push(Vector3::new(c as f64 * s, r as f64 * s, 0.0));
            }
        }
        Self {
            cols,
            rows,
            center_spacing,
            points,
        }
    }
}

impl CalibrationTarget for CirclesGridTarget {
    fn points_mm(&self) -> &[Vector3<f64>] {
        &self.points
    }

    fn spacing(&self) -> Length<f64> {
        self.center_spacing
    }
}
