//! Initial pinhole estimates for oriented, uniformly resized images.
//! These estimates are starting values for refinement, not calibration.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub use aequitas::systems::si::{quantities::Length, units::Millimeter};
pub use consus_raster::exif::{OpticalView, Orientation, parse_optics};
pub use consus_raster::jpeg::{decode_camera, decode_camera_base};
pub use consus_raster::{DecodeError, DecodeLimits, DecodedImage, PixelFormat};

/// Independent optical inputs. A sensor width applies to the active crop's
/// long axis and must be supplied by the caller for the matching lens.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FocalPrior {
    /// Physical lens focal length.
    pub focal: Option<Length>,
    /// Equivalent focal length for a 36 mm wide frame.
    pub equivalent: Option<Length>,
}

impl From<OpticalView<'_>> for FocalPrior {
    fn from(tags: OpticalView<'_>) -> Self {
        Self {
            focal: tags.focal_length,
            equivalent: tags.equivalent_35mm,
        }
    }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl FocalPrior {
    /// Returns a focal estimate in pixels. Prefer physical optics with
    /// explicit width, then 35 mm equivalence, then 80% of the long edge.
    /// A degenerate image has no estimate. Focal-plane density alone does
    /// not specify the crop or the scale of the decoded image.
    #[must_use]
    pub fn estimate(self, width: u32, height: u32, sensor: Option<Length>) -> Option<f64> {
        if width == 0 || height == 0 {
            return None;
        }
        let side = f64::from(width.max(height));
        let project = |(lens, span): (Length, Length)| {
            let f = lens.in_unit::<Millimeter>();
            let w = span.in_unit::<Millimeter>();
            if !positive(f) || !positive(w) {
                return None;
            }
            let pixels = side * (f / w);
            positive(pixels).then_some(pixels)
        };
        self.focal
            .zip(sensor)
            .and_then(project)
            .or_else(|| {
                let frame = Length::from_unit::<Millimeter>(36.0);
                self.equivalent.and_then(|eq| project((eq, frame)))
            })
            .or(Some(side * 0.8))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_width_and_fallbacks() {
        let mm = |v: f64| Length::from_unit::<Millimeter>(v);
        let prior = FocalPrior {
            focal: Some(mm(4.53)),
            equivalent: Some(mm(27.0)),
        };
        for (w, h) in [(1152, 864), (864, 1152)] {
            let px = prior
                .estimate(w, h, Some(mm(6.4)))
                .expect("explicit sensor width");
            assert!((px - 815.4).abs() < 1e-10);
            for span in [None, Some(mm(0.0)), Some(mm(f64::NAN)), Some(mm(-5.0))] {
                assert!(
                    (prior.estimate(w, h, span).expect("equivalent fallback") - 864.0).abs()
                        < 1e-10
                );
            }
            let unknown = FocalPrior {
                focal: None,
                equivalent: Some(mm(f64::INFINITY)),
            };
            assert!(
                (unknown.estimate(w, h, None).expect("default fallback") - 921.6).abs() < 1e-10
            );
        }
        assert!(prior.estimate(0, 64, None).is_none());
    }
}
