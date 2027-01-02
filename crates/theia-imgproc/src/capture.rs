//! Bounded JPEG/PNG capture adapter over `consus-raster` and data-driven sensor database.
//!
//! Replaces `ritk-photogrammetry/src/capture.rs` (`ritk#1865`), enforcing zero
//! unchecked slice indexing/arithmetic on EXIF bytes and removing hardcoded
//! device sensor widths from library code.

#![deny(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use consus_raster::exif::{Coord, Extent, Orientation};
use consus_raster::{DecodeErrorKind, DecodeLimits, PixelFormat, jpeg, png};
use std::collections::BTreeMap;
use std::path::Path;
use theia_core::{GrayImage, Result, RgbImage, TheiaError};

use crate::resize::resize_triangle_rgb;

const MAX_ENCODED_BYTES: usize = 64 * 1024 * 1024;
const JPEG_LIMITS: DecodeLimits = DecodeLimits {
    max_encoded_bytes: MAX_ENCODED_BYTES,
    max_dimension: 16_384,
    max_pixels: 64_000_000,
    max_working_bytes: 1_536 * 1024 * 1024,
};

/// Optical camera metadata extracted from bounded EXIF IFD0 + `ExifIFD` traversal.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpticalExif {
    /// Camera manufacturer (`Make`, tag `0x010F`).
    pub make: Option<String>,
    /// Camera model (`Model`, tag `0x0110`).
    pub model: Option<String>,
    /// Physical focal length (`FocalLength`, tag `0x920A`).
    pub focal_length: Option<Length<f64>>,
    /// 35 mm-equivalent focal length (`FocalLengthIn35mmFilm`, tag `0xA405`).
    pub focal_length_35mm: Option<Length<f64>>,
}

/// Built-in table of common phone, action, drone, and interchangeable-lens sensor widths (mm).
const COMMON_SENSOR_WIDTHS_MM: &[(&str, f64)] = &[
    // Google Pixel
    ("Pixel 10 Pro", 9.8),
    ("Pixel 10a", 6.4),
    ("Pixel 10", 8.2),
    ("Pixel 9 Pro", 9.8),
    ("Pixel 9a", 6.4),
    ("Pixel 9", 8.2),
    ("Pixel 8 Pro", 9.8),
    ("Pixel 8a", 7.4),
    ("Pixel 8", 9.8),
    ("Pixel 7 Pro", 9.8),
    ("Pixel 7a", 7.4),
    ("Pixel 7", 9.8),
    ("Pixel 6 Pro", 9.8),
    ("Pixel 6a", 6.17),
    ("Pixel 6", 9.8),
    // Apple iPhone
    ("iPhone 17 Pro", 9.8),
    ("iPhone 17", 8.2),
    ("iPhone 16 Pro", 9.8),
    ("iPhone 16e", 7.6),
    ("iPhone 16", 8.2),
    ("iPhone 15 Pro", 9.8),
    ("iPhone 15", 8.2),
    ("iPhone 14 Pro", 9.8),
    ("iPhone 14", 7.6),
    ("iPhone 13 Pro", 7.6),
    ("iPhone 13", 7.6),
    ("iPhone 12 Pro", 6.4),
    ("iPhone 12", 5.6),
    // Samsung Galaxy / Xiaomi / OnePlus
    ("SM-S938", 9.8), // S25 Ultra
    ("SM-S928", 9.8), // S24 Ultra
    ("SM-S918", 9.8), // S23 Ultra
    ("SM-S908", 9.8), // S22 Ultra
    ("Galaxy S25", 8.2),
    ("Galaxy S24", 8.2),
    ("Galaxy S23", 8.2),
    ("Galaxy S22", 8.2),
    ("Galaxy S21", 7.4),
    ("Xiaomi 15 Ultra", 13.2),
    ("Xiaomi 14 Ultra", 13.2),
    ("OnePlus 13", 9.8),
    ("OnePlus 12", 9.8),
    // Mirrorless / DSLR (Sony, Canon, Nikon, Fujifilm, Panasonic, OM/Olympus, Leica)
    ("ILCE-7R", 35.9),
    ("ILCE-7M", 35.6),
    ("ILCE-7", 35.6),
    ("ILCE-6", 23.5),
    ("ILCE-1", 35.9),
    ("DSC-RX100", 13.2),
    ("Canon EOS R50", 22.3),
    ("Canon EOS R5", 36.0),
    ("Canon EOS R6", 35.9),
    ("Canon EOS R7", 22.3),
    ("Canon EOS R8", 35.9),
    ("Canon EOS R10", 22.3),
    ("Canon EOS R", 36.0),
    ("Canon EOS 5D", 36.0),
    ("Canon EOS 6D", 35.8),
    ("NIKON D3X", 35.9),
    ("NIKON D850", 35.9),
    ("NIKON D810", 35.9),
    ("NIKON Z 50", 23.5),
    ("NIKON Z 9", 35.9),
    ("NIKON Z 8", 35.9),
    ("NIKON Z 7", 35.9),
    ("NIKON Z 6", 35.9),
    ("NIKON Z 5", 35.9),
    ("NIKON Z fc", 23.5),
    ("GFX100", 43.8),
    ("X-T5", 23.5),
    ("X-T4", 23.5),
    ("X-S20", 23.5),
    ("DC-S5", 35.6),
    ("DC-GH6", 17.3),
    ("OM-1", 17.4),
    ("LEICA Q3", 36.0),
    ("LEICA M11", 36.0),
    // Drones / Action / Compact
    ("DJI FC", 13.2),
    ("Mavic 3", 17.3),
    ("Air 3", 9.6),
    ("Mini 4 Pro", 9.6),
    ("Mini 3 Pro", 9.6),
    ("HERO13", 6.4),
    ("HERO12", 6.4),
    ("HERO11", 6.4),
    ("Ace Pro", 9.6),
    ("KODAK Z612", 5.76),
];

/// Data-driven camera sensor width lookup table (replaces hardcoded `"Pixel 10a"`).
#[derive(Clone, Debug, Default)]
pub struct SensorDatabase {
    widths: BTreeMap<String, Length<f64>>,
    use_common_defaults: bool,
}

impl SensorDatabase {
    /// Create an empty sensor database.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a sensor database pre-populated with common phone, drone, action, and mirrorless
    /// sensor widths via a zero-allocation static lookup table. User entries inserted via
    /// [`Self::insert`] always take precedence over built-in defaults.
    #[must_use]
    pub fn with_common_defaults() -> Self {
        Self {
            widths: BTreeMap::new(),
            use_common_defaults: true,
        }
    }

    /// Register a camera model name with its physical sensor width.
    pub fn insert(&mut self, model: impl Into<String>, sensor_width: Length<f64>) {
        self.widths.insert(model.into(), sensor_width);
    }

    /// Look up the sensor width for a camera model name (exact user entry first, then
    /// zero-allocation longest case-insensitive substring match over built-in defaults when enabled).
    #[must_use]
    pub fn sensor_width(&self, model: &str) -> Option<Length<f64>> {
        if let Some(&w) = self.widths.get(model) {
            return Some(w);
        }
        if self.use_common_defaults {
            let haystack = model.as_bytes();
            let mut best: Option<(usize, f64)> = None;
            for &(name, width_mm) in COMMON_SENSOR_WIDTHS_MM {
                let needle = name.as_bytes();
                if needle.is_empty() || needle.len() > haystack.len() {
                    continue;
                }
                if haystack.eq_ignore_ascii_case(needle) {
                    return Some(Length::from_unit::<Millimeter>(width_mm));
                }
                let matched = haystack
                    .windows(needle.len())
                    .any(|w| w.eq_ignore_ascii_case(needle));
                if matched && best.is_none_or(|(best_len, _)| needle.len() > best_len) {
                    best = Some((needle.len(), width_mm));
                }
            }
            if let Some((_, width_mm)) = best {
                return Some(Length::from_unit::<Millimeter>(width_mm));
            }
        }
        None
    }
}

/// Decoded RGB photograph with bounded EXIF optical metadata.
#[derive(Clone, Debug)]
pub struct Photo {
    /// Oriented RGB image.
    pub rgb: RgbImage,
    /// Extracted optical EXIF metadata.
    pub exif: OpticalExif,
}

impl Photo {
    /// Decode a JPEG byte slice with default limits, apply EXIF orientation, and optionally
    /// downscale to `max_width`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on decode failure, limit violation, or invalid dimensions.
    pub fn decode_jpeg(bytes: &[u8], max_width: Option<u32>) -> Result<Self> {
        Self::decode_jpeg_with_limits(bytes, max_width, JPEG_LIMITS)
    }

    /// Decode a JPEG byte slice with caller-supplied [`DecodeLimits`], apply EXIF orientation,
    /// and optionally downscale to `max_width`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on decode failure, limit violation, or invalid dimensions.
    pub fn decode_jpeg_with_limits(
        bytes: &[u8],
        max_width: Option<u32>,
        limits: DecodeLimits,
    ) -> Result<Self> {
        let exif = extract_exif_app1(bytes)
            .and_then(parse_optical_exif)
            .unwrap_or_default();
        let (decoded, _optics) =
            jpeg::decode_camera_base(bytes, limits).map_err(|err| match err.kind() {
                DecodeErrorKind::TooLarge => TheiaError::Numerical("JPEG exceeds decode limits"),
                DecodeErrorKind::Allocation => {
                    TheiaError::Numerical("JPEG decode allocation refused")
                }
                DecodeErrorKind::Unsupported => {
                    TheiaError::Numerical("unsupported JPEG encoding or metadata")
                }
                DecodeErrorKind::Malformed => TheiaError::Numerical("malformed JPEG bitstream"),
                _ => TheiaError::Numerical("JPEG decode failed"),
            })?;
        let w = decoded.width();
        let h = decoded.height();
        let orient = decoded.orientation();
        let pixel_count = (w as usize)
            .checked_mul(h as usize)
            .ok_or(TheiaError::Numerical("image pixel count overflow"))?;
        let rgb_bytes = pixel_count
            .checked_mul(3)
            .ok_or(TheiaError::Numerical("RGB buffer size overflow"))?;
        let rgb = match decoded.format() {
            PixelFormat::Rgb | PixelFormat::RgbWide => {
                let mut buf = Vec::with_capacity(rgb_bytes);
                buf.extend(decoded.display_samples());
                RgbImage::from_raw(w, h, buf)?
            }
            PixelFormat::Gray | PixelFormat::GrayWide => {
                let mut buf = Vec::with_capacity(rgb_bytes);
                for g in decoded.display_samples() {
                    buf.extend_from_slice(&[g, g, g]);
                }
                RgbImage::from_raw(w, h, buf)?
            }
            _ => return Err(TheiaError::Numerical("unsupported JPEG pixel format")),
        };
        let oriented = if orient == Orientation::Normal {
            rgb
        } else {
            apply_orientation_rgb(&rgb, orient)?
        };
        let final_rgb = if let Some(target_max) = max_width
            && oriented.width() > target_max
            && target_max > 0
        {
            let scale = f64::from(target_max) / f64::from(oriented.width());
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let nh = (f64::from(oriented.height()) * scale).round().max(1.0) as u32;
            resize_triangle_rgb(&oriented, target_max, nh)
        } else {
            oriented
        };
        Ok(Self {
            rgb: final_rgb,
            exif,
        })
    }

    /// Read and decode a JPEG photograph from disk.
    ///
    /// # Errors
    /// Returns an error if file reading or decoding fails or file exceeds size limits.
    pub fn read(path: &Path, max_width: Option<u32>) -> Result<Self> {
        let meta = std::fs::metadata(path).map_err(|_| TheiaError::Numerical("stat failed"))?;
        if !meta.is_file() || meta.len() > MAX_ENCODED_BYTES as u64 {
            return Err(TheiaError::Numerical("unsupported image file size"));
        }
        let bytes = std::fs::read(path).map_err(|_| TheiaError::Numerical("read failed"))?;
        Self::decode_jpeg(&bytes, max_width)
    }

    /// Read and decode a JPEG photograph with EXIF orientation applied and minimum/maximum width clamping.
    ///
    /// # Errors
    /// Returns an error if reading, decoding, or dimension bounds fail.
    pub fn read_clamped(
        path: &Path,
        max_width: u32,
        min_width: u32,
        min_height: u32,
    ) -> Result<Self> {
        let photo = Self::read(path, Some(max_width))?;
        if photo.rgb.width() < min_width || photo.rgb.height() < min_height {
            return Err(TheiaError::Numerical(
                "decoded photo below minimum dimensions",
            ));
        }
        Ok(photo)
    }

    /// Estimate pinhole focal length in pixels using an explicit [`SensorDatabase`],
    /// delegating to [`theia_camera::FocalPrior`].
    #[must_use]
    pub fn focal_estimate_px(&self, sensors: &SensorDatabase) -> f64 {
        let prior = theia_camera::FocalPrior {
            focal: self.exif.focal_length,
            equivalent: self.exif.focal_length_35mm,
        };
        let sensor = self
            .exif
            .model
            .as_deref()
            .and_then(|model| sensors.sensor_width(model));
        prior
            .estimate(self.rgb.width(), self.rgb.height(), sensor)
            .unwrap_or_else(|| f64::from(self.rgb.width().max(self.rgb.height())) * 0.8)
    }
}

/// Apply an EXIF [`Orientation`] transform to an [`RgbImage`] using `consus-raster`.
///
/// # Errors
/// Returns [`TheiaError`] if allocation overflows.
pub fn apply_orientation_rgb(src: &RgbImage, orientation: Orientation) -> Result<RgbImage> {
    if orientation == Orientation::Normal {
        return Ok(src.clone());
    }
    let extent = Extent {
        width: src.width(),
        height: src.height(),
    };
    let (out_w, out_h) = if orientation.swaps_axes() {
        (src.height(), src.width())
    } else {
        (src.width(), src.height())
    };
    let mut dst = RgbImage::try_new(out_w, out_h)?;
    for y in 0..out_h {
        for x in 0..out_w {
            let coord = orientation
                .source_coordinate(extent, Coord { x, y })
                .map_err(|_| TheiaError::Numerical("invalid EXIF source coordinate"))?;
            if let Some(px) = src.pixel(coord.x, coord.y) {
                dst.set_pixel(x, y, px);
            }
        }
    }
    Ok(dst)
}

/// Encode an [`RgbImage`] as PNG via `consus-raster`.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if encoding fails.
pub fn encode_png_rgb(img: &RgbImage) -> Result<Vec<u8>> {
    png::encode_rgb(img.as_raw(), img.width(), img.height())
        .map_err(|_| TheiaError::Numerical("PNG encode failed"))
}

/// Encode a [`GrayImage`] as JPEG via `consus-raster`.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] if encoding fails.
pub fn encode_jpeg_gray(img: &GrayImage, quality: u8) -> Result<Vec<u8>> {
    jpeg::encode_gray(img.as_raw(), img.width(), img.height(), quality)
        .map_err(|_| TheiaError::Numerical("JPEG encode failed"))
}

/// Extract the first APP1 (`0xFFE1`) `Exif\0\0` payload from a JPEG byte slice.
#[must_use]
pub fn extract_exif_app1(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.first().copied() != Some(0xFF) || bytes.get(1).copied() != Some(0xD8) {
        return None;
    }
    let mut pos = 2usize;
    while pos.checked_add(1)? < bytes.len() {
        if bytes.get(pos).copied() != Some(0xFF) {
            return None;
        }
        while bytes.get(pos).copied() == Some(0xFF) {
            pos = pos.checked_add(1)?;
        }
        let marker = bytes.get(pos).copied()?;
        pos = pos.checked_add(1)?;
        if marker == 0xDA || marker == 0xD9 {
            return None;
        }
        if marker == 0x00 || (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
            continue;
        }
        let hi = bytes.get(pos).copied()?;
        let lo = bytes.get(pos.checked_add(1)?).copied()?;
        let seg_len = usize::from(u16::from_be_bytes([hi, lo]));
        if seg_len < 2 {
            return None;
        }
        let start = pos.checked_add(2)?;
        let end = pos.checked_add(seg_len)?;
        let payload = bytes.get(start..end)?;
        if marker == 0xE1 && payload.starts_with(b"Exif\0\0") {
            return Some(payload);
        }
        pos = end;
    }
    None
}

/// Parse bounded optical EXIF tags from a TIFF payload (with or without `Exif\0\0` prefix).
///
/// Delegates to `consus_raster::exif::parse_optical` (Atlas SSOT, `consus#450` / `consus#456`).
#[must_use]
pub fn parse_optical_exif(payload: &[u8]) -> Option<OpticalExif> {
    let tiff = payload.strip_prefix(b"Exif\0\0").unwrap_or(payload);
    let parsed = consus_raster::exif::parse_optical(tiff).ok()?;
    let focal_length = parsed.focal_length.and_then(|r| {
        let mm = f64::from(r.numerator) / f64::from(r.denominator);
        (0.1..2000.0)
            .contains(&mm)
            .then(|| Length::<f64>::from_unit::<Millimeter>(mm))
    });
    let focal_length_35mm = parsed
        .focal_length_35mm
        .filter(|&v| v > 0)
        .map(|v| Length::<f64>::from_unit::<Millimeter>(f64::from(v)));
    Some(OpticalExif {
        make: parsed.make,
        model: parsed.model,
        focal_length,
        focal_length_35mm,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_directory_never_panics() {
        assert!(parse_optical_exif(b"II*\0\xff\xff\xff\xff").is_none());
        assert!(parse_optical_exif(&[]).is_none());
        assert!(extract_exif_app1(&[]).is_none());
    }

    #[test]
    fn consus_jpeg_roundtrip_migrated() {
        let pixels = GrayImage::from_raw(256, 192, vec![128u8; 256 * 192]).unwrap();
        let encoded = encode_jpeg_gray(&pixels, 95).unwrap();
        let photo = Photo::decode_jpeg(&encoded, Some(128)).unwrap();
        assert_eq!(photo.rgb.dimensions(), (128, 96));
        let px = photo.rgb.pixel(64, 48).unwrap();
        assert!((i32::from(px[0]) - 128).abs() <= 4);
    }

    #[test]
    fn sensor_database_computes_focal_px() {
        let mut db = SensorDatabase::new();
        db.insert("TestCam", Length::<f64>::from_unit::<Millimeter>(6.4));
        let photo = Photo {
            rgb: RgbImage::try_new(1280, 960).unwrap(),
            exif: OpticalExif {
                make: Some("Acme".into()),
                model: Some("TestCam".into()),
                focal_length: Some(Length::<f64>::from_unit::<Millimeter>(5.0)),
                focal_length_35mm: None,
            },
        };
        assert!((photo.focal_estimate_px(&db) - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn sensor_database_common_defaults_and_override() {
        let mut db = SensorDatabase::with_common_defaults();
        let px = db.sensor_width("Google Pixel 10a").unwrap();
        assert!((px.in_unit::<Millimeter>() - 6.4).abs() < 1e-9);
        let kodak = db.sensor_width("KODAK Z612 ZOOM DIGITAL CAMERA").unwrap();
        assert!((kodak.in_unit::<Millimeter>() - 5.76).abs() < 1e-9);
        let iphone = db.sensor_width("iphone 15 pro").unwrap();
        assert!((iphone.in_unit::<Millimeter>() - 9.8).abs() < 1e-9);
        assert!(db.sensor_width("UnknownCustomSensor9000").is_none());

        // User entry takes precedence over built-in default.
        db.insert("Pixel 10a", Length::<f64>::from_unit::<Millimeter>(7.0));
        let overridden = db.sensor_width("Pixel 10a").unwrap();
        assert!((overridden.in_unit::<Millimeter>() - 7.0).abs() < 1e-9);

        // Longest substring match prevents shorter full-frame prefixes from shadowing APS-C models.
        let r50 = db.sensor_width("Canon EOS R50").unwrap();
        assert!((r50.in_unit::<Millimeter>() - 22.3).abs() < 1e-9);
        let z50 = db.sensor_width("NIKON Z 50").unwrap();
        assert!((z50.in_unit::<Millimeter>() - 23.5).abs() < 1e-9);
        let gfx = db.sensor_width("FUJIFILM GFX100 II").unwrap();
        assert!((gfx.in_unit::<Millimeter>() - 43.8).abs() < 1e-9);
        let x15u = db.sensor_width("Xiaomi 15 Ultra").unwrap();
        assert!((x15u.in_unit::<Millimeter>() - 13.2).abs() < 1e-9);
    }

    #[test]
    fn decode_jpeg_with_limits_reports_limit_exceeded() {
        let pixels = GrayImage::from_raw(256, 192, vec![128u8; 256 * 192]).unwrap();
        let encoded = encode_jpeg_gray(&pixels, 95).unwrap();
        let tight = DecodeLimits {
            max_working_bytes: 1024,
            ..JPEG_LIMITS
        };
        let err = Photo::decode_jpeg_with_limits(&encoded, Some(128), tight).unwrap_err();
        assert!(
            err.to_string().contains("JPEG exceeds decode limits"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn full_frame_dslr_sensor_widths_lookup() {
        let db = SensorDatabase::with_common_defaults();
        for &(model, expected_mm) in &[
            ("NIKON D3X", 35.9),
            ("NIKON D850", 35.9),
            ("NIKON D810", 35.9),
            ("NIKON Z 7", 35.9),
            ("Canon EOS 5D Mark IV", 36.0),
            ("Canon EOS R5", 36.0),
            ("ILCE-7RM5", 35.9),
            ("ILCE-7M4", 35.6),
        ] {
            let w = db.sensor_width(model).unwrap();
            assert!(
                (w.in_unit::<Millimeter>() - expected_mm).abs() < 1e-9,
                "model={model} got={} expected={expected_mm}",
                w.in_unit::<Millimeter>()
            );
        }
    }
}
