//! Bounded multi-format capture adapter over `consus-raster` and data-driven sensor database.
//!
//! Replaces `ritk-photogrammetry/src/capture.rs` (`ritk#1865`), enforcing zero
//! unchecked slice indexing/arithmetic on EXIF bytes and providing data-driven
//! camera sensor lookups and focal-plane resolution fallbacks.

#![deny(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use consus_raster::exif::{Coord, Extent};
pub use consus_raster::exif::{DensityUnit, Orientation};
use consus_raster::{DecodeErrorKind, DecodeLimits, PixelFormat, jpeg, png};
use std::collections::BTreeMap;
use std::path::Path;
use theia_core::{GrayImage, Result, RgbImage, TheiaError};

use crate::formats::{
    ImageFormat, decode_bmp_rgb, decode_netpbm_rgb, decode_png_rgb, decode_tiff_rgb,
    extract_png_exif, sanitize_jpeg_for_fallback,
};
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
    /// Horizontal focal-plane pixel density (`FocalPlaneXResolution`, tag `0xA20E`).
    pub focal_plane_x_res: Option<f64>,
    /// Vertical focal-plane pixel density (`FocalPlaneYResolution`, tag `0xA20F`).
    pub focal_plane_y_res: Option<f64>,
    /// Unit for focal-plane resolutions (`FocalPlaneResolutionUnit`, tag `0xA210`).
    pub focal_plane_unit: Option<DensityUnit>,
    /// Display orientation (`Orientation`, tag `0x0112`).
    pub orientation: Orientation,
    /// Original encoded image dimensions `(width, height)` before orientation or resizing.
    pub original_dimensions: Option<(u32, u32)>,
    /// Detected container image format.
    pub format: Option<ImageFormat>,
}

impl OpticalExif {
    /// Derive physical sensor width from `original_dimensions`, `FocalPlaneXResolution`,
    /// and `FocalPlaneResolutionUnit` (defaulting to inches per EXIF 2.32 when absent).
    ///
    /// Returns `None` when unit is [`DensityUnit::AspectOnly`], required fields are absent
    /// or non-positive/non-finite, or the computed width falls outside `1.0..120.0` mm.
    #[must_use]
    pub fn sensor_width_from_focal_plane(&self) -> Option<Length<f64>> {
        let (orig_w, orig_h) = self.original_dimensions?;
        if orig_w == 0 || orig_h == 0 {
            return None;
        }
        let res_x = self.focal_plane_x_res?;
        if !res_x.is_finite() || res_x <= 0.0 {
            return None;
        }
        let unit_mm = match self.focal_plane_unit {
            Some(DensityUnit::PerInch) | None => 25.4,
            Some(DensityUnit::PerCentimetre) => 10.0,
            Some(DensityUnit::AspectOnly) => return None,
        };
        let sensor_w_mm = f64::from(orig_w) * unit_mm / res_x;
        (1.0..120.0)
            .contains(&sensor_w_mm)
            .then(|| Length::<f64>::from_unit::<Millimeter>(sensor_w_mm))
    }
}

/// Policy controlling whether EXIF display orientation is applied during decoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OrientationPolicy {
    /// Transform pixels according to EXIF tag `0x0112`.
    #[default]
    ApplyExifOrientation,
    /// Keep pixels on the raw encoded grid without applying EXIF orientation.
    PreserveRawPixelGrid,
}

/// Options controlling multi-format image decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Optional maximum output width after orientation normalization.
    pub max_width: Option<u32>,
    /// Bounded decoder resource limits.
    pub limits: DecodeLimits,
    /// Orientation normalization policy.
    pub orientation_policy: OrientationPolicy,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            max_width: None,
            limits: JPEG_LIMITS,
            orientation_policy: OrientationPolicy::ApplyExifOrientation,
        }
    }
}

/// Provenance of a pinhole focal length estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocalEstimateSource {
    /// Physical focal length paired with a [`SensorDatabase`] width.
    FocalLengthAndSensorDb,
    /// Physical focal length paired with sensor width from `FocalPlaneXResolution`.
    FocalLengthAndFocalPlaneExif,
    /// 35 mm-equivalent focal length from EXIF tag `0xA405`.
    Equivalent35mmExif,
    /// Heuristic fallback (`0.8 * max(width, height)`).
    HeuristicFallback,
}

/// Estimated pinhole focal length in pixels together with its provenance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocalEstimate {
    /// Estimated focal length in pixels.
    pub focal_px: f64,
    /// Source that produced [`Self::focal_px`].
    pub source: FocalEstimateSource,
}

/// Built-in table of common phone, action, drone, industrial, and interchangeable-lens sensor widths (mm).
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
    ("Pixel 5", 5.6),
    ("Pixel 4", 5.6),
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
    ("iPhone 11", 5.76),
    ("iPhone X", 4.89),
    ("iPhone SE", 4.89),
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
    // Sony Mirrorless / Cinema / Compact
    ("ILCE-9", 35.6),
    ("ILCE-7R", 35.9),
    ("ILCE-7C", 35.6),
    ("ILCE-7S", 35.6),
    ("ILCE-7M", 35.6),
    ("ILCE-7", 35.6),
    ("ILCE-6700", 23.5),
    ("ILCE-6600", 23.5),
    ("ILCE-6500", 23.5),
    ("ILCE-6400", 23.5),
    ("ILCE-6300", 23.5),
    ("ILCE-6100", 23.5),
    ("ILCE-6000", 23.5),
    ("ILCE-6", 23.5),
    ("ILCE-1", 35.9),
    ("ILME-FX3", 35.6),
    ("ZV-E10", 23.5),
    ("DSC-RX100", 13.2),
    // Canon EOS
    ("Canon EOS R50", 22.3),
    ("Canon EOS R10", 22.3),
    ("Canon EOS R1", 36.0),
    ("Canon EOS R3", 36.0),
    ("Canon EOS R5", 36.0),
    ("Canon EOS R6", 35.9),
    ("Canon EOS R7", 22.3),
    ("Canon EOS R8", 35.9),
    ("Canon EOS R", 36.0),
    ("Canon EOS-1D X", 36.0),
    ("Canon EOS 1DX", 36.0),
    ("Canon EOS 5DS", 36.0),
    ("Canon EOS 5D", 36.0),
    ("Canon EOS 6D", 35.8),
    ("Canon EOS 7D", 22.3),
    ("Canon EOS 80D", 22.3),
    ("Canon EOS 90D", 22.3),
    ("Canon EOS 200D", 22.3),
    ("Canon EOS M50", 22.3),
    // Nikon DSLR / Z
    ("NIKON D3X", 35.9),
    ("NIKON D3", 36.0),
    ("NIKON D4", 36.0),
    ("NIKON D5", 35.9),
    ("NIKON D6", 35.9),
    ("NIKON D7500", 23.5),
    ("NIKON D750", 35.9),
    ("NIKON D780", 35.9),
    ("NIKON D800", 35.9),
    ("NIKON D810", 35.9),
    ("NIKON D850", 35.9),
    ("NIKON D500", 23.5),
    ("NIKON D5600", 23.5),
    ("NIKON D3500", 23.5),
    ("NIKON Z 50", 23.5),
    ("NIKON Z 30", 23.5),
    ("NIKON Z30", 23.5),
    ("NIKON Z 9", 35.9),
    ("NIKON Z 8", 35.9),
    ("NIKON Z 7_2", 35.9),
    ("NIKON Z7II", 35.9),
    ("NIKON Z 7", 35.9),
    ("NIKON Z 6_2", 35.9),
    ("NIKON Z6II", 35.9),
    ("NIKON Z 6", 35.9),
    ("NIKON Z 5", 35.9),
    ("NIKON Z f", 35.9),
    ("NIKON Zf", 35.9),
    ("NIKON Z fc", 23.5),
    // Fujifilm / Panasonic / Olympus / OM / Hasselblad / Leica / Phase One / Ricoh
    ("GFX100", 43.8),
    ("GFX50S", 43.8),
    ("X-H2", 23.5),
    ("X-T5", 23.5),
    ("X-T4", 23.5),
    ("X-T3", 23.5),
    ("X-Pro3", 23.5),
    ("X-S20", 23.5),
    ("X100VI", 23.5),
    ("X100V", 23.5),
    ("DC-S5", 35.6),
    ("DC-S1", 35.6),
    ("DC-GH6", 17.3),
    ("DC-GH5", 17.3),
    ("DC-G9", 17.3),
    ("OM-1", 17.4),
    ("E-M1", 17.3),
    ("E-M5", 17.3),
    ("X2D", 43.8),
    ("LEICA Q3", 36.0),
    ("LEICA M11", 36.0),
    ("LEICA SL2", 36.0),
    ("IQ4", 53.4),
    ("GR III", 23.5),
    // Drones / Action / Compact / 360
    ("DJI FC", 13.2),
    ("Mavic 3", 17.3),
    ("Air 3", 9.6),
    ("Mini 4 Pro", 9.6),
    ("Mini 3 Pro", 9.6),
    ("Mini 2", 6.17),
    ("Phantom 4 Pro", 13.2),
    ("Phantom 4", 6.17),
    ("Inspire", 17.3),
    ("Osmo Action", 6.17),
    ("HERO13", 6.4),
    ("HERO12", 6.4),
    ("HERO11", 6.4),
    ("HERO10", 6.17),
    ("HERO9", 6.17),
    ("Ace Pro", 9.6),
    ("Insta360", 6.4),
    ("KODAK Z612", 5.76),
    // Industrial / 3dMD sensors
    ("IMX183", 13.13),
    ("IMX250", 8.45),
    ("IMX253", 14.13),
    ("IMX264", 8.45),
    ("IMX477", 6.287),
    ("IMX530", 14.6),
    ("IMX540", 14.6),
    ("IMX577", 6.287),
    ("3dMD", 14.0),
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

    /// Load semicolon-delimited sensor widths in OpenMVG/COLMAP
    /// `sensor_width_camera_database.txt` format (`Model;width_mm` or `Make;Model;width_mm`).
    ///
    /// Skips blank lines, `#` comments, and entries with missing names or invalid/non-positive
    /// widths. Returns the number of entries inserted.
    pub fn load_delimited(&mut self, text: &str) -> usize {
        let mut inserted = 0usize;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split(';').map(str::trim);
            let Some(first) = parts.next() else {
                continue;
            };
            let Some(second) = parts.next() else {
                continue;
            };
            let (model, width_str) = match parts.next() {
                None => (first, second),
                Some(third) if parts.next().is_none() => (second, third),
                Some(_) => continue,
            };
            if model.is_empty() {
                continue;
            }
            let Ok(width_mm) = width_str.parse::<f64>() else {
                continue;
            };
            if !width_mm.is_finite() || width_mm <= 0.0 {
                continue;
            }
            self.insert(model, Length::<f64>::from_unit::<Millimeter>(width_mm));
            inserted = inserted.saturating_add(1);
        }
        inserted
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

fn map_jpeg_error(kind: DecodeErrorKind) -> TheiaError {
    match kind {
        DecodeErrorKind::TooLarge => TheiaError::Numerical("JPEG exceeds decode limits"),
        DecodeErrorKind::Allocation => TheiaError::Numerical("JPEG decode allocation refused"),
        DecodeErrorKind::Unsupported => {
            TheiaError::Numerical("unsupported JPEG encoding or metadata")
        }
        DecodeErrorKind::Malformed => TheiaError::Numerical("malformed JPEG bitstream"),
        _ => TheiaError::Numerical("JPEG decode failed"),
    }
}

fn finalize_photo(
    rgb: RgbImage,
    exif: OpticalExif,
    orient: Orientation,
    opts: DecodeOptions,
) -> Result<Photo> {
    let oriented = if opts.orientation_policy == OrientationPolicy::ApplyExifOrientation
        && orient != Orientation::Normal
    {
        apply_orientation_rgb(&rgb, orient)?
    } else {
        rgb
    };
    let final_rgb = if let Some(target_max) = opts.max_width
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
    Ok(Photo {
        rgb: final_rgb,
        exif,
    })
}

fn positive_length_mm(len: Length<f64>) -> bool {
    let mm = len.in_unit::<Millimeter>();
    mm.is_finite() && mm > 0.0
}

impl Photo {
    /// Auto-detect image format from magic bytes, decode with default options, apply EXIF
    /// orientation, and optionally downscale to `max_width`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on unrecognized format, decode failure, limit violation,
    /// or invalid dimensions.
    pub fn decode(bytes: &[u8], max_width: Option<u32>) -> Result<Self> {
        Self::decode_with_options(
            bytes,
            DecodeOptions {
                max_width,
                ..DecodeOptions::default()
            },
        )
    }

    /// Auto-detect image format from magic bytes and decode using caller-supplied [`DecodeOptions`].
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] on unrecognized format, decode failure, limit violation,
    /// or invalid dimensions.
    pub fn decode_with_options(bytes: &[u8], opts: DecodeOptions) -> Result<Self> {
        let format = ImageFormat::detect(bytes)
            .ok_or(TheiaError::Numerical("unrecognized image container format"))?;
        match format {
            ImageFormat::Jpeg => Self::decode_jpeg_with_options(bytes, opts),
            ImageFormat::Png => {
                let mut exif = extract_png_exif(bytes)
                    .and_then(parse_optical_exif)
                    .unwrap_or_default();
                let rgb = decode_png_rgb(bytes, opts.limits)?;
                let orient = exif.orientation;
                exif.original_dimensions = Some(rgb.dimensions());
                exif.format = Some(ImageFormat::Png);
                finalize_photo(rgb, exif, orient, opts)
            }
            ImageFormat::Bmp => {
                let rgb = decode_bmp_rgb(bytes, opts.limits)?;
                let exif = OpticalExif {
                    original_dimensions: Some(rgb.dimensions()),
                    format: Some(ImageFormat::Bmp),
                    ..OpticalExif::default()
                };
                finalize_photo(rgb, exif, Orientation::Normal, opts)
            }
            ImageFormat::Ppm | ImageFormat::Pgm | ImageFormat::Pfm => {
                let rgb = decode_netpbm_rgb(bytes, opts.limits)?;
                let exif = OpticalExif {
                    original_dimensions: Some(rgb.dimensions()),
                    format: Some(format),
                    ..OpticalExif::default()
                };
                finalize_photo(rgb, exif, Orientation::Normal, opts)
            }
            ImageFormat::Tiff => {
                let mut exif = parse_optical_exif(bytes).unwrap_or_default();
                let (rgb, tiff_orient) = decode_tiff_rgb(bytes, opts.limits)?;
                let orient = if exif.orientation == Orientation::Normal {
                    tiff_orient.unwrap_or(Orientation::Normal)
                } else {
                    exif.orientation
                };
                exif.orientation = orient;
                exif.original_dimensions = Some(rgb.dimensions());
                exif.format = Some(ImageFormat::Tiff);
                finalize_photo(rgb, exif, orient, opts)
            }
        }
    }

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
        Self::decode_jpeg_with_options(
            bytes,
            DecodeOptions {
                max_width,
                limits,
                orientation_policy: OrientationPolicy::ApplyExifOrientation,
            },
        )
    }

    fn decode_jpeg_with_options(bytes: &[u8], opts: DecodeOptions) -> Result<Self> {
        let mut exif = extract_exif_app1(bytes)
            .and_then(parse_optical_exif)
            .unwrap_or_default();
        let decoded = match jpeg::decode_camera_base(bytes, opts.limits) {
            Ok((img, _optics)) => img,
            Err(err) if err.kind() == DecodeErrorKind::Unsupported => {
                let sanitized =
                    sanitize_jpeg_for_fallback(bytes).ok_or_else(|| map_jpeg_error(err.kind()))?;
                jpeg::decode(&sanitized, opts.limits).map_err(|e| map_jpeg_error(e.kind()))?
            }
            Err(err) => return Err(map_jpeg_error(err.kind())),
        };
        let w = decoded.width();
        let h = decoded.height();
        let orient = if decoded.orientation() == Orientation::Normal {
            exif.orientation
        } else {
            decoded.orientation()
        };
        exif.orientation = orient;
        exif.original_dimensions = Some((w, h));
        exif.format = Some(ImageFormat::Jpeg);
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
        finalize_photo(rgb, exif, orient, opts)
    }

    /// Read and auto-detect decode a photograph from disk with default options.
    ///
    /// # Errors
    /// Returns an error if file reading or decoding fails or file exceeds size limits.
    pub fn read(path: &Path, max_width: Option<u32>) -> Result<Self> {
        Self::read_with_options(
            path,
            DecodeOptions {
                max_width,
                ..DecodeOptions::default()
            },
        )
    }

    /// Read and auto-detect decode a photograph from disk using caller-supplied [`DecodeOptions`].
    ///
    /// # Errors
    /// Returns an error if file reading or decoding fails or file exceeds size limits.
    pub fn read_with_options(path: &Path, opts: DecodeOptions) -> Result<Self> {
        let meta = std::fs::metadata(path).map_err(|_| TheiaError::Numerical("stat failed"))?;
        if !meta.is_file() || meta.len() > opts.limits.max_encoded_bytes as u64 {
            return Err(TheiaError::Numerical("unsupported image file size"));
        }
        let bytes = std::fs::read(path).map_err(|_| TheiaError::Numerical("read failed"))?;
        Self::decode_with_options(&bytes, opts)
    }

    /// Read and decode a photograph with EXIF orientation applied and minimum/maximum width clamping.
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

    /// Estimate pinhole focal length in pixels together with its provenance, using the priority:
    /// 1. Physical `focal_length` + [`SensorDatabase`] width
    /// 2. Physical `focal_length` + [`OpticalExif::sensor_width_from_focal_plane`]
    /// 3. `focal_length_35mm`
    /// 4. Heuristic fallback (`0.8 * max(width, height)`)
    #[must_use]
    pub fn focal_estimate(&self, sensors: &SensorDatabase) -> FocalEstimate {
        let (w, h) = (self.rgb.width(), self.rgb.height());
        let db_sensor = self
            .exif
            .model
            .as_deref()
            .and_then(|model| sensors.sensor_width(model))
            .filter(|&sw| positive_length_mm(sw));
        let focal = self.exif.focal_length.filter(|&f| positive_length_mm(f));
        if let (Some(f), Some(sw)) = (focal, db_sensor)
            && let Some(focal_px) = (theia_camera::FocalPrior {
                focal: Some(f),
                equivalent: None,
            })
            .estimate(w, h, Some(sw))
        {
            return FocalEstimate {
                focal_px,
                source: FocalEstimateSource::FocalLengthAndSensorDb,
            };
        }
        if let (Some(f), Some(fp_sw)) = (focal, self.exif.sensor_width_from_focal_plane())
            && let Some(focal_px) = (theia_camera::FocalPrior {
                focal: Some(f),
                equivalent: None,
            })
            .estimate(w, h, Some(fp_sw))
        {
            return FocalEstimate {
                focal_px,
                source: FocalEstimateSource::FocalLengthAndFocalPlaneExif,
            };
        }
        if let Some(eq) = self
            .exif
            .focal_length_35mm
            .filter(|&e| positive_length_mm(e))
            && let Some(focal_px) = (theia_camera::FocalPrior {
                focal: None,
                equivalent: Some(eq),
            })
            .estimate(w, h, None)
        {
            return FocalEstimate {
                focal_px,
                source: FocalEstimateSource::Equivalent35mmExif,
            };
        }
        FocalEstimate {
            focal_px: f64::from(w.max(h)) * 0.8,
            source: FocalEstimateSource::HeuristicFallback,
        }
    }

    /// Estimate pinhole focal length in pixels using an explicit [`SensorDatabase`],
    /// delegating to [`Self::focal_estimate`].
    #[must_use]
    pub fn focal_estimate_px(&self, sensors: &SensorDatabase) -> f64 {
        self.focal_estimate(sensors).focal_px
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
    let focal_plane_x_res = parsed
        .focal_plane_x_resolution
        .map(|r| f64::from(r.numerator) / f64::from(r.denominator))
        .filter(|v| v.is_finite() && *v > 0.0);
    let focal_plane_y_res = parsed
        .focal_plane_y_resolution
        .map(|r| f64::from(r.numerator) / f64::from(r.denominator))
        .filter(|v| v.is_finite() && *v > 0.0);
    let orientation = consus_raster::exif::parse(tiff).unwrap_or(Orientation::Normal);
    Some(OpticalExif {
        make: parsed.make,
        model: parsed.model,
        focal_length,
        focal_length_35mm,
        focal_plane_x_res,
        focal_plane_y_res,
        focal_plane_unit: parsed.focal_plane_resolution_unit,
        orientation,
        original_dimensions: None,
        format: None,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]
mod tests {
    use super::*;

    fn push_ifd_entry(out: &mut Vec<u8>, tag: u16, ftype: u16, count: u32, val: [u8; 4]) {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ftype.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&val);
    }

    fn build_exif_tiff(
        make: &str,
        model: &str,
        focal_mm: (u32, u32),
        fp_x_res: (u32, u32),
        fp_unit: u16,
        orientation: u16,
        include_uncalibrated_colorspace: bool,
    ) -> Vec<u8> {
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II*\0");
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8

        let make_bytes = format!("{make}\0");
        let model_bytes = format!("{model}\0");
        let pad_even = |n: usize| usize::from(!n.is_multiple_of(2));

        // IFD0: Make (0x010F), Model (0x0110), Orientation (0x0112), ExifIFD (0x8769)
        let ifd0_count: u16 = 4;
        let ifd0_end = 8 + 2 + usize::from(ifd0_count) * 12 + 4;
        let make_off = ifd0_end;
        let model_off = make_off + make_bytes.len() + pad_even(make_bytes.len());
        let exif_ifd_off = model_off + model_bytes.len() + pad_even(model_bytes.len());

        let exif_count: u16 = if include_uncalibrated_colorspace {
            5
        } else {
            4
        };
        let exif_end = exif_ifd_off + 2 + usize::from(exif_count) * 12 + 4;
        let focal_off = exif_end;
        let fpx_off = focal_off + 8;

        tiff.extend_from_slice(&ifd0_count.to_le_bytes());
        push_ifd_entry(
            &mut tiff,
            0x010F,
            2,
            make_bytes.len() as u32,
            (make_off as u32).to_le_bytes(),
        );
        push_ifd_entry(
            &mut tiff,
            0x0110,
            2,
            model_bytes.len() as u32,
            (model_off as u32).to_le_bytes(),
        );
        let o_bytes = orientation.to_le_bytes();
        push_ifd_entry(&mut tiff, 0x0112, 3, 1, [o_bytes[0], o_bytes[1], 0, 0]);
        push_ifd_entry(&mut tiff, 0x8769, 4, 1, (exif_ifd_off as u32).to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD

        tiff.extend_from_slice(make_bytes.as_bytes());
        if pad_even(make_bytes.len()) == 1 {
            tiff.push(0);
        }
        tiff.extend_from_slice(model_bytes.as_bytes());
        if pad_even(model_bytes.len()) == 1 {
            tiff.push(0);
        }

        // ExifIFD (tags sorted ascending)
        tiff.extend_from_slice(&exif_count.to_le_bytes());
        push_ifd_entry(&mut tiff, 0x920A, 5, 1, (focal_off as u32).to_le_bytes());
        if include_uncalibrated_colorspace {
            // ColorSpace = 0xFFFF (uncalibrated) without ICC profile triggers Unsupported in decode_camera_base
            push_ifd_entry(&mut tiff, 0xA001, 3, 1, [0xFF, 0xFF, 0, 0]);
        }
        push_ifd_entry(&mut tiff, 0xA20E, 5, 1, (fpx_off as u32).to_le_bytes());
        let u_bytes = fp_unit.to_le_bytes();
        push_ifd_entry(&mut tiff, 0xA210, 3, 1, [u_bytes[0], u_bytes[1], 0, 0]);
        // FocalLengthIn35mmFilm (0xA405) = 0 (unknown) to exercise focal-plane fallback
        push_ifd_entry(&mut tiff, 0xA405, 3, 1, [0, 0, 0, 0]);
        tiff.extend_from_slice(&0u32.to_le_bytes());

        tiff.extend_from_slice(&focal_mm.0.to_le_bytes());
        tiff.extend_from_slice(&focal_mm.1.to_le_bytes());
        tiff.extend_from_slice(&fp_x_res.0.to_le_bytes());
        tiff.extend_from_slice(&fp_x_res.1.to_le_bytes());
        tiff
    }

    fn inject_jpeg_segment(jpeg: &[u8], marker: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(jpeg.len() + payload.len() + 4);
        out.extend_from_slice(&jpeg[..2]); // SOI
        out.extend_from_slice(&[0xFF, marker]);
        out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn make_png_chunk(ctype: [u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&ctype);
        out.extend_from_slice(data);
        let crc = crc32_ieee(&out[4..]);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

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
        assert_eq!(photo.exif.original_dimensions, Some((256, 192)));
        assert_eq!(photo.exif.format, Some(ImageFormat::Jpeg));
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
                ..OpticalExif::default()
            },
        };
        let est = photo.focal_estimate(&db);
        assert_eq!(est.source, FocalEstimateSource::FocalLengthAndSensorDb);
        assert!((est.focal_px - 1000.0).abs() < 1e-9);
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
        let m50 = db.sensor_width("Canon EOS M50").unwrap();
        assert!((m50.in_unit::<Millimeter>() - 22.3).abs() < 1e-9);
        let d750 = db.sensor_width("NIKON D750").unwrap();
        assert!((d750.in_unit::<Millimeter>() - 35.9).abs() < 1e-9);
        let d7500 = db.sensor_width("NIKON D7500").unwrap();
        assert!((d7500.in_unit::<Millimeter>() - 23.5).abs() < 1e-9);
        let p4p = db.sensor_width("DJI Phantom 4 Pro").unwrap();
        assert!((p4p.in_unit::<Millimeter>() - 13.2).abs() < 1e-9);
    }

    #[test]
    fn sensor_database_load_delimited_parses_2_and_3_column_lines() {
        let mut db = SensorDatabase::new();
        let text = "\
# OpenMVG-style camera sensor database
CustomModelA;12.5
Acme;CustomModelB;23.4

# Invalid lines ignored
NoWidth
Bad;NaN
Neg;-5.0
Zero;0.0
";
        let loaded = db.load_delimited(text);
        assert_eq!(loaded, 2);
        assert!(
            (db.sensor_width("CustomModelA")
                .unwrap()
                .in_unit::<Millimeter>()
                - 12.5)
                .abs()
                < 1e-9
        );
        assert!(
            (db.sensor_width("CustomModelB")
                .unwrap()
                .in_unit::<Millimeter>()
                - 23.4)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn jpeg_sanitized_fallback_preserves_exif_and_pixels() {
        let pixels = GrayImage::from_raw(128, 96, vec![180u8; 128 * 96]).unwrap();
        let base_jpeg = encode_jpeg_gray(&pixels, 95).unwrap();
        let tiff = build_exif_tiff("Acme", "UnlistedCam", (50, 1), (1280, 10), 2, 1, true);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let with_app1 = inject_jpeg_segment(&base_jpeg, 0xE1, &app1);
        let with_mpf = inject_jpeg_segment(&with_app1, 0xE2, b"MPF\0fake-vendor-mpf");

        // Confirm raw decode_camera_base rejects the injected metadata with Unsupported.
        let base_err = jpeg::decode_camera_base(&with_mpf, JPEG_LIMITS).unwrap_err();
        assert_eq!(base_err.kind(), DecodeErrorKind::Unsupported);

        // Photo::decode falls back to sanitized decode while keeping OpticalExif + pixels.
        let photo = Photo::decode(&with_mpf, None).unwrap();
        assert_eq!(photo.rgb.dimensions(), (128, 96));
        assert_eq!(photo.exif.make.as_deref(), Some("Acme"));
        assert_eq!(photo.exif.model.as_deref(), Some("UnlistedCam"));
        assert_eq!(photo.exif.format, Some(ImageFormat::Jpeg));
        let px = photo.rgb.pixel(64, 48).unwrap();
        assert!((i32::from(px[0]) - 180).abs() <= 4);
    }

    #[test]
    fn focal_plane_resolution_survives_downscaling() {
        // Unlisted camera: 1280x960, sensor_w = 32.0 mm -> 1280 / (32 / 25.4) = 1016 px/in.
        // focal = 40.0 mm -> at width 640: fx = 640 * (40 / 32) = 800.0 px.
        let pixels = GrayImage::from_raw(1280, 960, vec![120u8; 1280 * 960]).unwrap();
        let base_jpeg = encode_jpeg_gray(&pixels, 90).unwrap();
        let tiff = build_exif_tiff("Acme", "GhostCam999", (40, 1), (1016, 1), 2, 1, false);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let jpeg_bytes = inject_jpeg_segment(&base_jpeg, 0xE1, &app1);

        let photo = Photo::decode(&jpeg_bytes, Some(640)).unwrap();
        assert_eq!(photo.rgb.dimensions(), (640, 480));
        assert_eq!(photo.exif.original_dimensions, Some((1280, 960)));
        let empty_db = SensorDatabase::new();
        let est = photo.focal_estimate(&empty_db);
        assert_eq!(
            est.source,
            FocalEstimateSource::FocalLengthAndFocalPlaneExif
        );
        assert!((est.focal_px - 800.0).abs() < 1e-6, "got {}", est.focal_px);
    }

    #[test]
    fn orientation_policy_controls_rotation() {
        // 64x32 image with RotateClockwise (6) -> (32, 64) when applied, (64, 32) when preserved.
        let pixels = GrayImage::from_raw(64, 32, vec![100u8; 64 * 32]).unwrap();
        let base_jpeg = encode_jpeg_gray(&pixels, 95).unwrap();
        let tiff = build_exif_tiff("Acme", "RotCam", (35, 1), (1000, 1), 2, 6, false);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let jpeg_bytes = inject_jpeg_segment(&base_jpeg, 0xE1, &app1);

        let applied = Photo::decode_with_options(
            &jpeg_bytes,
            DecodeOptions {
                orientation_policy: OrientationPolicy::ApplyExifOrientation,
                ..DecodeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(applied.rgb.dimensions(), (32, 64));
        assert_eq!(applied.exif.orientation, Orientation::RotateClockwise);
        assert_eq!(applied.exif.original_dimensions, Some((64, 32)));

        let preserved = Photo::decode_with_options(
            &jpeg_bytes,
            DecodeOptions {
                orientation_policy: OrientationPolicy::PreserveRawPixelGrid,
                ..DecodeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(preserved.rgb.dimensions(), (64, 32));
        assert_eq!(preserved.exif.orientation, Orientation::RotateClockwise);
    }

    #[test]
    fn photo_decode_png_with_exif_chunk() {
        let img = RgbImage::from_raw(4, 2, vec![90u8; 4 * 2 * 3]).unwrap();
        let png_bytes = encode_png_rgb(&img).unwrap();
        let tiff = build_exif_tiff("Acme", "PngCam", (25, 1), (1000, 10), 3, 1, false);
        let exif_chunk = make_png_chunk(*b"eXIf", &tiff);
        let iend_pos = png_bytes.len() - 12;
        let mut with_exif = Vec::new();
        with_exif.extend_from_slice(&png_bytes[..iend_pos]);
        with_exif.extend_from_slice(&exif_chunk);
        with_exif.extend_from_slice(&png_bytes[iend_pos..]);

        let photo = Photo::decode(&with_exif, None).unwrap();
        assert_eq!(photo.rgb.dimensions(), (4, 2));
        assert_eq!(photo.exif.format, Some(ImageFormat::Png));
        assert_eq!(photo.exif.model.as_deref(), Some("PngCam"));
        assert_eq!(
            photo.exif.focal_plane_unit,
            Some(DensityUnit::PerCentimetre)
        );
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

    #[test]
    #[ignore = "requires locally cached public datasets under ~/.cache/theia-datasets"]
    fn smoke_cached_dataset_images() {
        let home = std::env::var("HOME").unwrap();
        let base = std::path::PathBuf::from(home).join(".cache/theia-datasets");
        let candidates = [
            base.join("multiface_6795937_neutral/images/400002.png"),
            base.join("middlebury_dino_ring/dinoRing/dinoR0001.png"),
            base.join("eth3d_pipes/pipes/images/dslr_images/DSC_0634.JPG"),
        ];
        for path in &candidates {
            if path.is_file() {
                let photo = Photo::read(path, Some(640)).unwrap();
                assert!(photo.rgb.width() > 0 && photo.rgb.height() > 0);
            }
        }
    }
}
