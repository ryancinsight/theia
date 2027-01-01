//! Zero-cost foreground / ROI mask predicates replacing hardcoded ellipses (`ritk#1869`).

use crate::image::GrayImage;
use eunomia::RealField;

/// Predicate testing whether pixel `(x, y)` in a `(w, h)` image is active.
pub trait MaskPredicate<T: RealField = f64>: Sync {
    /// Returns `true` if pixel coordinate `(x, y)` belongs to the active region.
    fn contains(&self, x: T, y: T, w: T, h: T) -> bool;
}

/// Zero-sized predicate accepting every pixel in the frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FullFrame;

impl<T: RealField> MaskPredicate<T> for FullFrame {
    #[inline]
    fn contains(&self, x: T, y: T, w: T, h: T) -> bool {
        x >= T::ZERO && y >= T::ZERO && x < w && y < h
    }
}

/// Normalized elliptical foreground prior with optional lower-y cutoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipseMask<T: RealField = f64> {
    /// Normalized center X (`0.5` = image center).
    pub cx: T,
    /// Normalized center Y (`0.5` = image center).
    pub cy: T,
    /// Normalized horizontal semi-axis.
    pub rx: T,
    /// Normalized vertical semi-axis.
    pub ry: T,
    /// Optional normalized maximum Y cutoff (`1.0` = no cutoff).
    pub y_max: T,
}

impl<T: RealField> MaskPredicate<T> for EllipseMask<T> {
    #[inline]
    fn contains(&self, x: T, y: T, w: T, h: T) -> bool {
        if w <= T::ZERO || h <= T::ZERO || self.rx <= T::ZERO || self.ry <= T::ZERO {
            return false;
        }
        let xn = x / w;
        let yn = y / h;
        let dx = (xn - self.cx) / self.rx;
        let dy = (yn - self.cy) / self.ry;
        dx * dx + dy * dy < T::ONE && yn < self.y_max
    }
}

/// Pixel-exact binary bitmap mask (non-zero pixels are active).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitmapMask(pub GrayImage);

impl<T: RealField> MaskPredicate<T> for BitmapMask {
    #[inline]
    fn contains(&self, x: T, y: T, _w: T, _h: T) -> bool {
        let xf = x.to_f64();
        let yf = y.to_f64();
        if !xf.is_finite() || !yf.is_finite() || xf < 0.0 || yf < 0.0 {
            return false;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ix = xf.floor() as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let iy = yf.floor() as u32;
        self.0.pixel(ix, iy).is_some_and(|p| p[0] > 0)
    }
}

impl<T: RealField, F: Fn(T, T, T, T) -> bool + Sync> MaskPredicate<T> for F {
    #[inline]
    fn contains(&self, x: T, y: T, w: T, h: T) -> bool {
        self(x, y, w, h)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn masks_handle_bounds_and_nan() {
        assert!(FullFrame.contains(5.0, 5.0, 10.0, 10.0));
        assert!(!FullFrame.contains(f64::NAN, 5.0, 10.0, 10.0));
        let e = EllipseMask {
            cx: 0.5,
            cy: 0.5,
            rx: 0.4,
            ry: 0.4,
            y_max: 0.8,
        };
        assert!(e.contains(50.0, 50.0, 100.0, 100.0));
        assert!(!e.contains(50.0, 85.0, 100.0, 100.0));
        assert!(!e.contains(50.0, 50.0, 0.0, 100.0));
        let mut bm = GrayImage::try_new(8, 8).unwrap();
        bm.set_pixel(0, 0, &[255]);
        bm.set_pixel(3, 4, &[255]);
        let mask = BitmapMask(bm);
        assert!(mask.contains(3.5, 4.2, 8.0, 8.0));
        assert!(!mask.contains(f64::NAN, f64::NAN, 8.0, 8.0));
        // f32 monomorphization check
        assert!(FullFrame.contains(2.0_f32, 3.0_f32, 8.0_f32, 8.0_f32));
        let ef = EllipseMask::<f32> {
            cx: 0.5,
            cy: 0.5,
            rx: 0.4,
            ry: 0.4,
            y_max: 0.9,
        };
        assert!(ef.contains(5.0_f32, 5.0_f32, 10.0_f32, 10.0_f32));
        assert!(mask.contains(3.5_f32, 4.2_f32, 8.0_f32, 8.0_f32));
    }
}
