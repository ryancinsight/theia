//! Bounded pure-Rust multi-format image detection, metadata extraction, and decoding.
//!
//! Supports magic-byte format detection, PNG `eXIf` extraction, JPEG metadata sanitization
//! for fallback decoding, and bounded decoders for PNG (via `consus-raster`), BMP, Netpbm
//! (`P2`/`P3`/`P5`/`P6`/`Pf`/`PF`), and baseline TIFF (uncompressed and `PackBits`).

#![deny(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use consus_raster::exif::Orientation;
use consus_raster::png::{self, PngPixels};
use consus_raster::{DecodeErrorKind, DecodeLimits};
use theia_core::{Result, RgbImage, TheiaError};

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const MAX_TIFF_IFD_ENTRIES: usize = 4096;

/// Recognized container image formats detected from leading magic bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    /// JPEG bitstream (`FF D8 FF`).
    Jpeg,
    /// Portable Network Graphics (`\x89PNG\r\n\x1a\n`).
    Png,
    /// Windows BMP bitmap (`BM`).
    Bmp,
    /// Netpbm Portable Pixmap (`P6` binary or `P3` ASCII).
    Ppm,
    /// Netpbm Portable Graymap (`P5` binary or `P2` ASCII).
    Pgm,
    /// Portable `FloatMap` (`PF` RGB or `Pf` grayscale).
    Pfm,
    /// Baseline TIFF (`II*\0` little-endian or `MM\0*` big-endian).
    Tiff,
}

impl ImageFormat {
    /// Detect the image format from leading magic bytes.
    #[must_use]
    pub fn detect(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            return Some(Self::Jpeg);
        }
        if bytes.starts_with(PNG_SIGNATURE) {
            return Some(Self::Png);
        }
        if bytes.starts_with(b"BM") {
            return Some(Self::Bmp);
        }
        if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
            return Some(Self::Tiff);
        }
        let magic2 = bytes.get(..2)?;
        let sep_ok = bytes
            .get(2)
            .is_none_or(|b| b.is_ascii_whitespace() || *b == b'#');
        if !sep_ok {
            return None;
        }
        match magic2 {
            b"P6" | b"P3" => Some(Self::Ppm),
            b"P5" | b"P2" => Some(Self::Pgm),
            b"PF" | b"Pf" => Some(Self::Pfm),
            _ => None,
        }
    }
}

/// Extract the raw TIFF payload from the first `eXIf` chunk of a PNG byte slice.
#[must_use]
pub fn extract_png_exif(bytes: &[u8]) -> Option<&[u8]> {
    if !bytes.starts_with(PNG_SIGNATURE) {
        return None;
    }
    let mut pos = PNG_SIGNATURE.len();
    loop {
        let len_end = pos.checked_add(4)?;
        let header_end = len_end.checked_add(4)?;
        let len_bytes: [u8; 4] = bytes.get(pos..len_end)?.try_into().ok()?;
        let chunk_type = bytes.get(len_end..header_end)?;
        let chunk_len = usize::try_from(u32::from_be_bytes(len_bytes)).ok()?;
        let data_end = header_end.checked_add(chunk_len)?;
        let next_pos = data_end.checked_add(4)?;
        let data = bytes.get(header_end..data_end)?;
        // Ensure trailing CRC bytes are present in the input slice.
        let _crc = bytes.get(data_end..next_pos)?;
        if chunk_type == b"eXIf" {
            return Some(data);
        }
        if chunk_type == b"IEND" {
            return None;
        }
        pos = next_pos;
    }
}

/// Strip vendor metadata segments (`APP1`–`APP13`, `APP15`, `COM`, non-JFIF/LJIF `APP0`,
/// and non-Adobe `APP14`) from a JPEG stream so strict decoders can recover pixel data.
///
/// Preserves `SOI` (`0xD8`), `SOF*` (`0xC0..=0xC3`, `0xC5..=0xC7`, `0xC9..=0xCB`,
/// `0xCD..=0xCF`), `DHT` (`0xC4`), `DQT` (`0xDB`), `DRI` (`0xDD`), `DAC` (`0xCC`),
/// `APP0` (`0xE0` JFIF/LJIF), `APP14` (`0xEE` Adobe), and copies `SOS` (`0xDA`) through
/// the end of `bytes` verbatim.
#[must_use]
pub fn sanitize_jpeg_for_fallback(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.first().copied() != Some(0xFF) || bytes.get(1).copied() != Some(0xD8) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&[0xFF, 0xD8]);
    let mut pos = 2usize;
    while pos < bytes.len() {
        if bytes.get(pos).copied() != Some(0xFF) {
            return None;
        }
        while bytes.get(pos).copied() == Some(0xFF) {
            pos = pos.checked_add(1)?;
        }
        let marker = bytes.get(pos).copied()?;
        pos = pos.checked_add(1)?;
        if marker == 0xDA {
            out.extend_from_slice(&[0xFF, 0xDA]);
            out.extend_from_slice(bytes.get(pos..)?);
            return Some(out);
        }
        if marker == 0xD9 {
            out.extend_from_slice(&[0xFF, 0xD9]);
            return Some(out);
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        let hi = bytes.get(pos).copied()?;
        let lo = bytes.get(pos.checked_add(1)?).copied()?;
        let seg_len = usize::from(u16::from_be_bytes([hi, lo]));
        if seg_len < 2 {
            return None;
        }
        let payload_start = pos.checked_add(2)?;
        let seg_end = pos.checked_add(seg_len)?;
        let payload = bytes.get(payload_start..seg_end)?;
        let keep = match marker {
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF | 0xC4 | 0xDB | 0xDD | 0xCC => {
                true
            }
            0xE0 => payload.starts_with(b"JFIF\0") || payload.starts_with(b"LJIF"),
            0xEE => payload.starts_with(b"Adobe"),
            _ => false,
        };
        if keep {
            out.extend_from_slice(&[0xFF, marker]);
            out.extend_from_slice(bytes.get(pos..seg_end)?);
        }
        pos = seg_end;
    }
    None
}

fn validate_dims(width: u32, height: u32, limits: DecodeLimits) -> Result<(usize, usize)> {
    if limits.max_encoded_bytes == 0 || width == 0 || height == 0 {
        return Err(TheiaError::Numerical("invalid image dimensions or limits"));
    }
    if width > limits.max_dimension || height > limits.max_dimension {
        return Err(TheiaError::Numerical(
            "image dimension exceeds decode limits",
        ));
    }
    let w = usize::try_from(width).map_err(|_| TheiaError::Numerical("image width overflow"))?;
    let h = usize::try_from(height).map_err(|_| TheiaError::Numerical("image height overflow"))?;
    let pixels = w
        .checked_mul(h)
        .ok_or(TheiaError::Numerical("image pixel count overflow"))?;
    if pixels > limits.max_pixels {
        return Err(TheiaError::Numerical(
            "image pixel count exceeds decode limits",
        ));
    }
    let rgb_bytes = pixels
        .checked_mul(3)
        .ok_or(TheiaError::Numerical("RGB buffer size overflow"))?;
    if rgb_bytes > limits.max_working_bytes {
        return Err(TheiaError::Numerical(
            "image working buffer exceeds decode limits",
        ));
    }
    Ok((pixels, rgb_bytes))
}

fn downshift16(v: u16) -> u8 {
    u8::try_from(v >> 8).unwrap_or(0)
}

/// Decode a PNG byte slice into an 8-bit [`RgbImage`] using `consus-raster`.
///
/// Supports `Gray8`, `GrayAlpha8`, `Rgb8`, `Rgba8`, `Gray16`, `GrayAlpha16`, `Rgb16`,
/// and `Rgba16`. 16-bit samples are downshifted by 8 bits; alpha channels are dropped.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] on decode failure, limit violation, or invalid dimensions.
pub fn decode_png_rgb(bytes: &[u8], limits: DecodeLimits) -> Result<RgbImage> {
    if bytes.len() > limits.max_encoded_bytes || limits.max_encoded_bytes == 0 {
        return Err(TheiaError::Numerical("PNG exceeds decode limits"));
    }
    let decoded = png::decode(bytes, limits).map_err(|err| match err.kind() {
        DecodeErrorKind::TooLarge => TheiaError::Numerical("PNG exceeds decode limits"),
        DecodeErrorKind::Allocation => TheiaError::Numerical("PNG decode allocation refused"),
        DecodeErrorKind::Unsupported => TheiaError::Numerical("unsupported PNG encoding"),
        DecodeErrorKind::Malformed => TheiaError::Numerical("malformed PNG bitstream"),
        _ => TheiaError::Numerical("PNG decode failed"),
    })?;
    let (w, h) = decoded.dimensions();
    let (_pixels, rgb_bytes) = validate_dims(w, h, limits)?;
    let rgb = match decoded.into_pixels() {
        PngPixels::Gray8(v) => {
            let mut out = Vec::with_capacity(rgb_bytes);
            for g in v {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        PngPixels::GrayAlpha8(v) => {
            let mut out = Vec::with_capacity(rgb_bytes);
            for pair in v.chunks_exact(2) {
                let g = pair.first().copied().unwrap_or(0);
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        PngPixels::Rgb8(v) => v,
        PngPixels::Rgba8(v) => {
            let mut out = Vec::with_capacity(rgb_bytes);
            for px in v.chunks_exact(4) {
                if let [r, g, b, _a] = *px {
                    out.extend_from_slice(&[r, g, b]);
                }
            }
            out
        }
        PngPixels::Gray16(v) => {
            let mut out = Vec::with_capacity(rgb_bytes);
            for g in v {
                let g8 = downshift16(g);
                out.extend_from_slice(&[g8, g8, g8]);
            }
            out
        }
        PngPixels::GrayAlpha16(v) => {
            let mut out = Vec::with_capacity(rgb_bytes);
            for pair in v.chunks_exact(2) {
                let g8 = downshift16(pair.first().copied().unwrap_or(0));
                out.extend_from_slice(&[g8, g8, g8]);
            }
            out
        }
        PngPixels::Rgb16(v) => {
            let mut out = Vec::with_capacity(rgb_bytes);
            for px in v.chunks_exact(3) {
                if let [r, g, b] = *px {
                    out.extend_from_slice(&[downshift16(r), downshift16(g), downshift16(b)]);
                }
            }
            out
        }
        PngPixels::Rgba16(v) => {
            let mut out = Vec::with_capacity(rgb_bytes);
            for px in v.chunks_exact(4) {
                if let [r, g, b, _a] = *px {
                    out.extend_from_slice(&[downshift16(r), downshift16(g), downshift16(b)]);
                }
            }
            out
        }
    };
    RgbImage::from_raw(w, h, rgb)
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16> {
    let end = off
        .checked_add(2)
        .ok_or(TheiaError::Numerical("buffer offset overflow"))?;
    let arr: [u8; 2] = bytes
        .get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or(TheiaError::Numerical("truncated header"))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let end = off
        .checked_add(4)
        .ok_or(TheiaError::Numerical("buffer offset overflow"))?;
    let arr: [u8; 4] = bytes
        .get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or(TheiaError::Numerical("truncated header"))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_i32_le(bytes: &[u8], off: usize) -> Result<i32> {
    let end = off
        .checked_add(4)
        .ok_or(TheiaError::Numerical("buffer offset overflow"))?;
    let arr: [u8; 4] = bytes
        .get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or(TheiaError::Numerical("truncated header"))?;
    Ok(i32::from_le_bytes(arr))
}

fn parse_bmp_palette(
    bytes: &[u8],
    dib_size: usize,
    colors_used: u32,
    pixel_offset: usize,
) -> Result<[[u8; 3]; 256]> {
    let pal_start = 14usize
        .checked_add(dib_size)
        .ok_or(TheiaError::Numerical("BMP palette offset overflow"))?;
    let count = if colors_used == 0 {
        256usize
    } else {
        usize::try_from(colors_used.min(256))
            .map_err(|_| TheiaError::Numerical("BMP palette count overflow"))?
    };
    let pal_bytes = count
        .checked_mul(4)
        .ok_or(TheiaError::Numerical("BMP palette size overflow"))?;
    let pal_end = pal_start
        .checked_add(pal_bytes)
        .ok_or(TheiaError::Numerical("BMP palette end overflow"))?;
    if pal_end > pixel_offset {
        return Err(TheiaError::Numerical("BMP palette overlaps pixel data"));
    }
    let raw_pal = bytes
        .get(pal_start..pal_end)
        .ok_or(TheiaError::Numerical("truncated BMP palette"))?;
    let mut lut = [[0u8; 3]; 256];
    for (dst, src) in lut.iter_mut().zip(raw_pal.chunks_exact(4)) {
        if let [b, g, r, _] = *src {
            *dst = [r, g, b];
        }
    }
    Ok(lut)
}

fn decode_bmp_row(
    row: &[u8],
    bpp: u16,
    palette: Option<&[[u8; 3]; 256]>,
    out: &mut Vec<u8>,
) -> Result<()> {
    match (bpp, palette) {
        (8, Some(lut)) => {
            for &idx in row {
                if let Some(rgb) = lut.get(usize::from(idx)) {
                    out.extend_from_slice(rgb);
                }
            }
        }
        (24, _) => {
            for px in row.chunks_exact(3) {
                if let [b, g, r] = *px {
                    out.extend_from_slice(&[r, g, b]);
                }
            }
        }
        (32, _) => {
            for px in row.chunks_exact(4) {
                if let [b, g, r, _a] = *px {
                    out.extend_from_slice(&[r, g, b]);
                }
            }
        }
        _ => return Err(TheiaError::Numerical("unsupported BMP bit depth")),
    }
    Ok(())
}

/// Decode an uncompressed Windows BMP (`BI_RGB`) byte slice into an [`RgbImage`].
///
/// Supports `BITMAPINFOHEADER`/`V4`/`V5` with 8-bit grayscale/palette, 24-bit BGR,
/// and 32-bit BGRA in both bottom-up (`height > 0`) and top-down (`height < 0`) layouts.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] on malformed, unsupported, or oversized BMP data.
pub fn decode_bmp_rgb(bytes: &[u8], limits: DecodeLimits) -> Result<RgbImage> {
    if bytes.len() > limits.max_encoded_bytes || limits.max_encoded_bytes == 0 {
        return Err(TheiaError::Numerical("BMP exceeds decode limits"));
    }
    if !bytes.starts_with(b"BM") || bytes.len() < 54 {
        return Err(TheiaError::Numerical("invalid BMP header"));
    }
    let pixel_offset = usize::try_from(read_u32_le(bytes, 10)?)
        .map_err(|_| TheiaError::Numerical("BMP pixel offset overflow"))?;
    let dib_size = usize::try_from(read_u32_le(bytes, 14)?)
        .map_err(|_| TheiaError::Numerical("BMP DIB size overflow"))?;
    if dib_size < 40 {
        return Err(TheiaError::Numerical("unsupported BMP DIB header"));
    }
    let width_i32 = read_i32_le(bytes, 18)?;
    let height_i32 = read_i32_le(bytes, 22)?;
    if width_i32 <= 0 || height_i32 == 0 || height_i32 == i32::MIN {
        return Err(TheiaError::Numerical("invalid BMP dimensions"));
    }
    let width =
        u32::try_from(width_i32).map_err(|_| TheiaError::Numerical("BMP width out of range"))?;
    let top_down = height_i32 < 0;
    let height = height_i32.unsigned_abs();
    let planes = read_u16_le(bytes, 26)?;
    let bpp = read_u16_le(bytes, 28)?;
    let compression = read_u32_le(bytes, 30)?;
    let colors_used = read_u32_le(bytes, 46)?;
    if planes != 1 || compression != 0 || !matches!(bpp, 8 | 24 | 32) {
        return Err(TheiaError::Numerical("unsupported BMP encoding"));
    }
    let (_pixels, rgb_bytes) = validate_dims(width, height, limits)?;
    let palette = if bpp == 8 {
        Some(parse_bmp_palette(
            bytes,
            dib_size,
            colors_used,
            pixel_offset,
        )?)
    } else {
        None
    };

    let bytes_per_px = usize::from(bpp / 8);
    let w_usize =
        usize::try_from(width).map_err(|_| TheiaError::Numerical("BMP width overflow"))?;
    let h_usize =
        usize::try_from(height).map_err(|_| TheiaError::Numerical("BMP height overflow"))?;
    let row_bytes = w_usize
        .checked_mul(bytes_per_px)
        .ok_or(TheiaError::Numerical("BMP row size overflow"))?;
    let stride = row_bytes
        .checked_add(3)
        .ok_or(TheiaError::Numerical("BMP stride overflow"))?
        & !3usize;
    let pixel_end = stride
        .checked_mul(h_usize)
        .and_then(|total| pixel_offset.checked_add(total))
        .ok_or(TheiaError::Numerical("BMP end offset overflow"))?;
    let pixel_data = bytes
        .get(pixel_offset..pixel_end)
        .ok_or(TheiaError::Numerical("truncated BMP pixel data"))?;

    let mut out = Vec::with_capacity(rgb_bytes);
    for y in 0..h_usize {
        let src_y = if top_down {
            y
        } else {
            h_usize
                .checked_sub(1)
                .and_then(|last| last.checked_sub(y))
                .ok_or(TheiaError::Numerical("BMP row index overflow"))?
        };
        let row_start = src_y
            .checked_mul(stride)
            .ok_or(TheiaError::Numerical("BMP row offset overflow"))?;
        let row_end = row_start
            .checked_add(row_bytes)
            .ok_or(TheiaError::Numerical("BMP row end overflow"))?;
        let row = pixel_data
            .get(row_start..row_end)
            .ok_or(TheiaError::Numerical("BMP row out of bounds"))?;
        decode_bmp_row(row, bpp, palette.as_ref(), &mut out)?;
    }
    RgbImage::from_raw(width, height, out)
}

struct NetpbmCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> NetpbmCursor<'a> {
    fn new(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    fn skip_ws_and_comments(&mut self) -> Result<()> {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos = self
                    .pos
                    .checked_add(1)
                    .ok_or(TheiaError::Numerical("Netpbm cursor overflow"))?;
            } else if b == b'#' {
                while let Some(&c) = self.bytes.get(self.pos) {
                    self.pos = self
                        .pos
                        .checked_add(1)
                        .ok_or(TheiaError::Numerical("Netpbm cursor overflow"))?;
                    if c == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
        Ok(())
    }

    fn next_token(&mut self) -> Result<&'a str> {
        self.skip_ws_and_comments()?;
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() || b == b'#' {
                break;
            }
            self.pos = self
                .pos
                .checked_add(1)
                .ok_or(TheiaError::Numerical("Netpbm cursor overflow"))?;
        }
        if self.pos == start {
            return Err(TheiaError::Numerical("unexpected EOF in Netpbm header"));
        }
        let slice = self
            .bytes
            .get(start..self.pos)
            .ok_or(TheiaError::Numerical("Netpbm token out of bounds"))?;
        std::str::from_utf8(slice).map_err(|_| TheiaError::Numerical("invalid ASCII in Netpbm"))
    }

    fn next_u32(&mut self) -> Result<u32> {
        self.next_token()?
            .parse::<u32>()
            .map_err(|_| TheiaError::Numerical("invalid integer in Netpbm"))
    }

    fn next_f32(&mut self) -> Result<f32> {
        self.next_token()?
            .parse::<f32>()
            .map_err(|_| TheiaError::Numerical("invalid float in Netpbm"))
    }

    fn skip_single_ws(&mut self) -> Result<()> {
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(TheiaError::Numerical("unexpected EOF before Netpbm data"));
        };
        if !b.is_ascii_whitespace() {
            return Err(TheiaError::Numerical(
                "missing whitespace before Netpbm data",
            ));
        }
        self.pos = self
            .pos
            .checked_add(1)
            .ok_or(TheiaError::Numerical("Netpbm cursor overflow"))?;
        // Handle CRLF header terminator cleanly while preserving leading 0x0A/0x20 payload bytes.
        if b == b'\r' && self.bytes.get(self.pos).copied() == Some(b'\n') {
            self.pos = self
                .pos
                .checked_add(1)
                .ok_or(TheiaError::Numerical("Netpbm cursor overflow"))?;
        }
        Ok(())
    }

    fn rest(&self) -> Result<&'a [u8]> {
        self.bytes
            .get(self.pos..)
            .ok_or(TheiaError::Numerical("Netpbm data offset out of bounds"))
    }
}

fn scale_netpbm_sample(val: u32, maxval: u32) -> u8 {
    if maxval == 255 {
        return u8::try_from(val.min(255)).unwrap_or(255);
    }
    let clamped = u64::from(val.min(maxval));
    let mv = u64::from(maxval);
    let num = clamped.saturating_mul(255).saturating_add(mv / 2);
    let scaled = num.checked_div(mv).unwrap_or(0);
    u8::try_from(scaled.min(255)).unwrap_or(255)
}

fn read_pfm_f32(chunk: &[u8], little_endian: bool) -> Option<f32> {
    let arr: [u8; 4] = chunk.try_into().ok()?;
    Some(if little_endian {
        f32::from_le_bytes(arr)
    } else {
        f32::from_be_bytes(arr)
    })
}

fn map_pfm_to_u8(val: f32, min_v: f32, max_v: f32) -> u8 {
    if !val.is_finite() {
        return 0;
    }
    let span = max_v - min_v;
    let normalized = if !span.is_finite() || span <= 1e-12 {
        if (0.0..=1.0).contains(&val) {
            val * 255.0
        } else {
            val.clamp(0.0, 255.0)
        }
    } else {
        ((val - min_v) / span) * 255.0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        normalized.clamp(0.0, 255.0).round() as u8
    }
}

fn decode_pnm_rgb(
    cur: &mut NetpbmCursor<'_>,
    is_color: bool,
    is_binary: bool,
    limits: DecodeLimits,
) -> Result<RgbImage> {
    let width = cur.next_u32()?;
    let height = cur.next_u32()?;
    let maxval = cur.next_u32()?;
    if maxval == 0 || maxval > 65_535 {
        return Err(TheiaError::Numerical("invalid Netpbm maxval"));
    }
    let (pixels, rgb_bytes) = validate_dims(width, height, limits)?;
    let samples = if is_color {
        pixels
            .checked_mul(3)
            .ok_or(TheiaError::Numerical("Netpbm sample count overflow"))?
    } else {
        pixels
    };
    let mut out = Vec::with_capacity(rgb_bytes);
    if is_binary {
        cur.skip_single_ws()?;
        let sample_bytes = if maxval < 256 { 1usize } else { 2usize };
        let needed = samples
            .checked_mul(sample_bytes)
            .ok_or(TheiaError::Numerical("Netpbm data size overflow"))?;
        let data = cur
            .rest()?
            .get(..needed)
            .ok_or(TheiaError::Numerical("truncated Netpbm pixel data"))?;
        if sample_bytes == 1 {
            for &s in data {
                let v = scale_netpbm_sample(u32::from(s), maxval);
                if is_color {
                    out.push(v);
                } else {
                    out.extend_from_slice(&[v, v, v]);
                }
            }
        } else {
            for pair in data.chunks_exact(2) {
                let hi = pair.first().copied().unwrap_or(0);
                let lo = pair.get(1).copied().unwrap_or(0);
                let v = scale_netpbm_sample(u32::from(u16::from_be_bytes([hi, lo])), maxval);
                if is_color {
                    out.push(v);
                } else {
                    out.extend_from_slice(&[v, v, v]);
                }
            }
        }
    } else {
        for _ in 0..samples {
            let v = scale_netpbm_sample(cur.next_u32()?, maxval);
            if is_color {
                out.push(v);
            } else {
                out.extend_from_slice(&[v, v, v]);
            }
        }
    }
    RgbImage::from_raw(width, height, out)
}

fn decode_pfm_rgb(
    cur: &mut NetpbmCursor<'_>,
    is_color: bool,
    limits: DecodeLimits,
) -> Result<RgbImage> {
    let width = cur.next_u32()?;
    let height = cur.next_u32()?;
    let scale = cur.next_f32()?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(TheiaError::Numerical("invalid PFM scale factor"));
    }
    let little_endian = scale < 0.0;
    let (pixels, rgb_bytes) = validate_dims(width, height, limits)?;
    cur.skip_single_ws()?;
    let channels = if is_color { 3usize } else { 1usize };
    let needed = pixels
        .checked_mul(channels)
        .and_then(|s| s.checked_mul(4))
        .ok_or(TheiaError::Numerical("PFM byte size overflow"))?;
    let data = cur
        .rest()?
        .get(..needed)
        .ok_or(TheiaError::Numerical("truncated PFM pixel data"))?;

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for chunk in data.chunks_exact(4) {
        if let Some(v) = read_pfm_f32(chunk, little_endian)
            && v.is_finite()
        {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        min_v = 0.0;
        max_v = 0.0;
    }

    let w_usize =
        usize::try_from(width).map_err(|_| TheiaError::Numerical("PFM width overflow"))?;
    let h_usize =
        usize::try_from(height).map_err(|_| TheiaError::Numerical("PFM height overflow"))?;
    let row_bytes = w_usize
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(4))
        .ok_or(TheiaError::Numerical("PFM row size overflow"))?;
    let mut out = Vec::with_capacity(rgb_bytes);
    for y in 0..h_usize {
        let src_y = h_usize
            .checked_sub(1)
            .and_then(|last| last.checked_sub(y))
            .ok_or(TheiaError::Numerical("PFM row index overflow"))?;
        let row_start = src_y
            .checked_mul(row_bytes)
            .ok_or(TheiaError::Numerical("PFM row offset overflow"))?;
        let row_end = row_start
            .checked_add(row_bytes)
            .ok_or(TheiaError::Numerical("PFM row end overflow"))?;
        let row = data
            .get(row_start..row_end)
            .ok_or(TheiaError::Numerical("PFM row out of bounds"))?;
        for chunk in row.chunks_exact(4) {
            let v = map_pfm_to_u8(
                read_pfm_f32(chunk, little_endian).unwrap_or(0.0),
                min_v,
                max_v,
            );
            if is_color {
                out.push(v);
            } else {
                out.extend_from_slice(&[v, v, v]);
            }
        }
    }
    RgbImage::from_raw(width, height, out)
}

/// Decode a Netpbm (`P2`, `P3`, `P5`, `P6`) or Portable `FloatMap` (`Pf`, `PF`) byte slice
/// into an 8-bit [`RgbImage`].
///
/// For PFM images, negative scale selects little-endian and positive scale selects big-endian;
/// finite sample values are linearly mapped (and non-finite values mapped to `0`) into `0..=255`,
/// with rows flipped from PFM's bottom-to-top storage order to top-to-bottom.
///
/// # Errors
/// Returns [`TheiaError::Numerical`] on malformed, unsupported, or oversized Netpbm data.
pub fn decode_netpbm_rgb(bytes: &[u8], limits: DecodeLimits) -> Result<RgbImage> {
    if bytes.len() > limits.max_encoded_bytes || limits.max_encoded_bytes == 0 {
        return Err(TheiaError::Numerical("Netpbm exceeds decode limits"));
    }
    let magic = bytes
        .get(..2)
        .ok_or(TheiaError::Numerical("truncated Netpbm magic"))?;
    let mut cur = NetpbmCursor::new(bytes, 2);
    match magic {
        b"P2" => decode_pnm_rgb(&mut cur, false, false, limits),
        b"P3" => decode_pnm_rgb(&mut cur, true, false, limits),
        b"P5" => decode_pnm_rgb(&mut cur, false, true, limits),
        b"P6" => decode_pnm_rgb(&mut cur, true, true, limits),
        b"Pf" => decode_pfm_rgb(&mut cur, false, limits),
        b"PF" => decode_pfm_rgb(&mut cur, true, limits),
        _ => Err(TheiaError::Numerical("unsupported Netpbm magic")),
    }
}

fn read_u16_end(bytes: &[u8], off: usize, le: bool) -> Result<u16> {
    let end = off
        .checked_add(2)
        .ok_or(TheiaError::Numerical("TIFF offset overflow"))?;
    let arr: [u8; 2] = bytes
        .get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or(TheiaError::Numerical("truncated TIFF data"))?;
    Ok(if le {
        u16::from_le_bytes(arr)
    } else {
        u16::from_be_bytes(arr)
    })
}

fn read_u32_end(bytes: &[u8], off: usize, le: bool) -> Result<u32> {
    let end = off
        .checked_add(4)
        .ok_or(TheiaError::Numerical("TIFF offset overflow"))?;
    let arr: [u8; 4] = bytes
        .get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or(TheiaError::Numerical("truncated TIFF data"))?;
    Ok(if le {
        u32::from_le_bytes(arr)
    } else {
        u32::from_be_bytes(arr)
    })
}

fn read_tiff_u32_array(
    bytes: &[u8],
    field_type: u16,
    count: u32,
    value_offset_bytes: &[u8],
    le: bool,
    max_items: usize,
) -> Result<Vec<u32>> {
    let elem_size: usize = match field_type {
        1 => 1, // BYTE
        3 => 2, // SHORT
        4 => 4, // LONG
        _ => return Err(TheiaError::Numerical("unsupported TIFF integer field type")),
    };
    let n = usize::try_from(count).map_err(|_| TheiaError::Numerical("TIFF count overflow"))?;
    if n > max_items {
        return Err(TheiaError::Numerical("TIFF tag array exceeds limit"));
    }
    let byte_len = n
        .checked_mul(elem_size)
        .ok_or(TheiaError::Numerical("TIFF tag byte length overflow"))?;
    let src = if byte_len <= 4 {
        value_offset_bytes
            .get(..byte_len)
            .ok_or(TheiaError::Numerical("truncated inline TIFF tag"))?
    } else {
        let off = usize::try_from(read_u32_end(value_offset_bytes, 0, le)?)
            .map_err(|_| TheiaError::Numerical("TIFF tag offset overflow"))?;
        let end = off
            .checked_add(byte_len)
            .ok_or(TheiaError::Numerical("TIFF tag end overflow"))?;
        bytes
            .get(off..end)
            .ok_or(TheiaError::Numerical("TIFF tag array out of bounds"))?
    };
    let mut vals = Vec::with_capacity(n);
    match field_type {
        1 => {
            for &b in src {
                vals.push(u32::from(b));
            }
        }
        3 => {
            for chunk in src.chunks_exact(2) {
                vals.push(u32::from(read_u16_end(chunk, 0, le)?));
            }
        }
        4 => {
            for chunk in src.chunks_exact(4) {
                vals.push(read_u32_end(chunk, 0, le)?);
            }
        }
        _ => return Err(TheiaError::Numerical("unsupported TIFF integer field type")),
    }
    Ok(vals)
}

fn decode_packbits(src: &[u8], expected_len: usize, out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    if out.capacity() < expected_len {
        out.reserve(expected_len.saturating_sub(out.len()));
    }
    let mut pos = 0usize;
    while out.len() < expected_len {
        let Some(&control) = src.get(pos) else {
            return Err(TheiaError::Numerical("truncated TIFF PackBits stream"));
        };
        pos = pos
            .checked_add(1)
            .ok_or(TheiaError::Numerical("PackBits cursor overflow"))?;
        if control <= 127 {
            let run = usize::from(control)
                .checked_add(1)
                .ok_or(TheiaError::Numerical("PackBits literal length overflow"))?;
            let end = pos
                .checked_add(run)
                .ok_or(TheiaError::Numerical("PackBits literal end overflow"))?;
            let lit = src
                .get(pos..end)
                .ok_or(TheiaError::Numerical("truncated TIFF PackBits literal run"))?;
            let new_len = out
                .len()
                .checked_add(run)
                .ok_or(TheiaError::Numerical("PackBits output overflow"))?;
            if new_len > expected_len {
                return Err(TheiaError::Numerical("TIFF PackBits literal exceeds strip"));
            }
            out.extend_from_slice(lit);
            pos = end;
        } else if control >= 129 {
            let run = 257usize
                .checked_sub(usize::from(control))
                .ok_or(TheiaError::Numerical("PackBits repeat length overflow"))?;
            let Some(&val) = src.get(pos) else {
                return Err(TheiaError::Numerical("truncated TIFF PackBits repeat byte"));
            };
            pos = pos
                .checked_add(1)
                .ok_or(TheiaError::Numerical("PackBits cursor overflow"))?;
            let new_len = out
                .len()
                .checked_add(run)
                .ok_or(TheiaError::Numerical("PackBits output overflow"))?;
            if new_len > expected_len {
                return Err(TheiaError::Numerical("TIFF PackBits repeat exceeds strip"));
            }
            out.resize(new_len, val);
        }
        // control == 128 is a PackBits no-op.
    }
    Ok(())
}

fn read_tiff_sample_u8(row: &[u8], off: usize, bps: u32, le: bool) -> Result<u8> {
    if bps == 8 {
        row.get(off)
            .copied()
            .ok_or(TheiaError::Numerical("TIFF sample out of bounds"))
    } else {
        Ok(downshift16(read_u16_end(row, off, le)?))
    }
}

struct TiffIfd {
    width: u32,
    height: u32,
    bits_per_sample: u32,
    compression: u32,
    photometric: u32,
    strip_offsets: Vec<u32>,
    strip_byte_counts: Vec<u32>,
    samples_per_pixel: u32,
    rows_per_strip: u32,
    orientation: Option<Orientation>,
}

struct RawTiffTags {
    width: Option<u32>,
    height: Option<u32>,
    bits_per_sample: Vec<u32>,
    compression: u32,
    photometric: Option<u32>,
    strip_offsets: Vec<u32>,
    strip_byte_counts: Vec<u32>,
    samples_per_pixel: u32,
    rows_per_strip: Option<u32>,
    planar_config: u32,
    orientation: Option<Orientation>,
}

fn validate_tiff_ifd(tags: RawTiffTags, limits: DecodeLimits) -> Result<TiffIfd> {
    let w = tags
        .width
        .ok_or(TheiaError::Numerical("TIFF missing ImageWidth"))?;
    let h = tags
        .height
        .ok_or(TheiaError::Numerical("TIFF missing ImageLength"))?;
    let _ = validate_dims(w, h, limits)?;
    if tags.planar_config != 1 {
        return Err(TheiaError::Numerical(
            "unsupported TIFF planar configuration",
        ));
    }
    if !matches!(tags.compression, 1 | 32_773) {
        return Err(TheiaError::Numerical("unsupported TIFF compression"));
    }
    if !matches!(tags.samples_per_pixel, 1 | 3 | 4) {
        return Err(TheiaError::Numerical("unsupported TIFF SamplesPerPixel"));
    }
    let bps = tags
        .bits_per_sample
        .first()
        .copied()
        .ok_or(TheiaError::Numerical("TIFF missing BitsPerSample"))?;
    if !matches!(bps, 8 | 16) || tags.bits_per_sample.iter().any(|&b| b != bps) {
        return Err(TheiaError::Numerical("unsupported TIFF BitsPerSample"));
    }
    if tags.bits_per_sample.len() > 1
        && tags.bits_per_sample.len() != usize::try_from(tags.samples_per_pixel).unwrap_or(0)
    {
        return Err(TheiaError::Numerical("TIFF BitsPerSample count mismatch"));
    }
    let photo = tags
        .photometric
        .unwrap_or(if tags.samples_per_pixel == 1 { 1 } else { 2 });
    let is_gray = matches!(photo, 0 | 1) && tags.samples_per_pixel == 1;
    let is_rgb = photo == 2 && matches!(tags.samples_per_pixel, 3 | 4);
    if !is_gray && !is_rgb {
        return Err(TheiaError::Numerical("unsupported TIFF photometric layout"));
    }
    Ok(TiffIfd {
        width: w,
        height: h,
        bits_per_sample: bps,
        compression: tags.compression,
        photometric: photo,
        strip_offsets: tags.strip_offsets,
        strip_byte_counts: tags.strip_byte_counts,
        samples_per_pixel: tags.samples_per_pixel,
        rows_per_strip: tags.rows_per_strip.unwrap_or(h).max(1),
        orientation: tags.orientation,
    })
}

fn parse_tiff_ifd(bytes: &[u8], le: bool, limits: DecodeLimits) -> Result<TiffIfd> {
    let ifd_offset = usize::try_from(read_u32_end(bytes, 4, le)?)
        .map_err(|_| TheiaError::Numerical("TIFF IFD offset overflow"))?;
    let entry_count = usize::from(read_u16_end(bytes, ifd_offset, le)?);
    if entry_count > MAX_TIFF_IFD_ENTRIES {
        return Err(TheiaError::Numerical("TIFF IFD entry count exceeds limit"));
    }
    let mut tags = RawTiffTags {
        width: None,
        height: None,
        bits_per_sample: vec![1],
        compression: 1,
        photometric: None,
        strip_offsets: Vec::new(),
        strip_byte_counts: Vec::new(),
        samples_per_pixel: 1,
        rows_per_strip: None,
        planar_config: 1,
        orientation: None,
    };
    let max_strips = usize::try_from(limits.max_dimension)
        .unwrap_or(16_384)
        .max(1024);
    let entries_start = ifd_offset
        .checked_add(2)
        .ok_or(TheiaError::Numerical("TIFF IFD start overflow"))?;
    for i in 0..entry_count {
        let entry_off = i
            .checked_mul(12)
            .and_then(|d| entries_start.checked_add(d))
            .ok_or(TheiaError::Numerical("TIFF entry offset overflow"))?;
        let tag = read_u16_end(bytes, entry_off, le)?;
        let field_type = read_u16_end(
            bytes,
            entry_off
                .checked_add(2)
                .ok_or(TheiaError::Numerical("TIFF field offset overflow"))?,
            le,
        )?;
        let count = read_u32_end(
            bytes,
            entry_off
                .checked_add(4)
                .ok_or(TheiaError::Numerical("TIFF count offset overflow"))?,
            le,
        )?;
        let val_start = entry_off
            .checked_add(8)
            .ok_or(TheiaError::Numerical("TIFF value offset overflow"))?;
        let val_end = val_start
            .checked_add(4)
            .ok_or(TheiaError::Numerical("TIFF value end overflow"))?;
        let val_bytes = bytes
            .get(val_start..val_end)
            .ok_or(TheiaError::Numerical("truncated TIFF IFD entry"))?;
        let single =
            |max_items| read_tiff_u32_array(bytes, field_type, count, val_bytes, le, max_items);
        match tag {
            0x0100 => tags.width = single(1)?.first().copied(),
            0x0101 => tags.height = single(1)?.first().copied(),
            0x0102 => tags.bits_per_sample = single(8)?,
            0x0103 => {
                if let Some(&v) = single(1)?.first() {
                    tags.compression = v;
                }
            }
            0x0106 => tags.photometric = single(1)?.first().copied(),
            0x0111 => tags.strip_offsets = single(max_strips)?,
            0x0112 => {
                if let Some(&v) = single(1)?.first()
                    && let Ok(code) = u16::try_from(v)
                {
                    tags.orientation = Orientation::try_from(code).ok();
                }
            }
            0x0115 => {
                if let Some(&v) = single(1)?.first() {
                    tags.samples_per_pixel = v;
                }
            }
            0x0116 => tags.rows_per_strip = single(1)?.first().copied(),
            0x0117 => tags.strip_byte_counts = single(max_strips)?,
            0x011C => {
                if let Some(&v) = single(1)?.first() {
                    tags.planar_config = v;
                }
            }
            _ => {}
        }
    }
    validate_tiff_ifd(tags, limits)
}

fn decode_tiff_strip_rows(
    decoded_strip: &[u8],
    strip_rows: usize,
    ifd: &TiffIfd,
    le: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    let is_gray = ifd.samples_per_pixel == 1;
    let w_usize =
        usize::try_from(ifd.width).map_err(|_| TheiaError::Numerical("TIFF width overflow"))?;
    let spp = usize::try_from(ifd.samples_per_pixel)
        .map_err(|_| TheiaError::Numerical("TIFF channel count overflow"))?;
    let bytes_per_sample = usize::try_from(ifd.bits_per_sample / 8)
        .map_err(|_| TheiaError::Numerical("TIFF sample size overflow"))?;
    let bytes_per_two = bytes_per_sample
        .checked_mul(2)
        .ok_or(TheiaError::Numerical("TIFF offset overflow"))?;
    let pixel_stride = spp
        .checked_mul(bytes_per_sample)
        .ok_or(TheiaError::Numerical("TIFF pixel stride overflow"))?;
    let row_bytes = w_usize
        .checked_mul(pixel_stride)
        .ok_or(TheiaError::Numerical("TIFF row byte size overflow"))?;
    for r in 0..strip_rows {
        let row_start = r
            .checked_mul(row_bytes)
            .ok_or(TheiaError::Numerical("TIFF row offset overflow"))?;
        let row_end = row_start
            .checked_add(row_bytes)
            .ok_or(TheiaError::Numerical("TIFF row end overflow"))?;
        let row = decoded_strip
            .get(row_start..row_end)
            .ok_or(TheiaError::Numerical("TIFF decoded row out of bounds"))?;
        for px in 0..w_usize {
            let px_off = px
                .checked_mul(pixel_stride)
                .ok_or(TheiaError::Numerical("TIFF pixel offset overflow"))?;
            if is_gray {
                let v = read_tiff_sample_u8(row, px_off, ifd.bits_per_sample, le)?;
                let g = if ifd.photometric == 0 {
                    255u8.saturating_sub(v)
                } else {
                    v
                };
                out.extend_from_slice(&[g, g, g]);
            } else {
                let rv = read_tiff_sample_u8(row, px_off, ifd.bits_per_sample, le)?;
                let g_off = px_off
                    .checked_add(bytes_per_sample)
                    .ok_or(TheiaError::Numerical("TIFF offset overflow"))?;
                let b_off = px_off
                    .checked_add(bytes_per_two)
                    .ok_or(TheiaError::Numerical("TIFF offset overflow"))?;
                let gv = read_tiff_sample_u8(row, g_off, ifd.bits_per_sample, le)?;
                let bv = read_tiff_sample_u8(row, b_off, ifd.bits_per_sample, le)?;
                out.extend_from_slice(&[rv, gv, bv]);
            }
        }
    }
    Ok(())
}

/// Decode a baseline TIFF (`II*\0` little-endian or `MM\0*` big-endian) into an [`RgbImage`]
/// and optional [`Orientation`] extracted from tag `0x0112`.
///
/// Supports `Compression = 1` (uncompressed) and `Compression = 32773` (`PackBits`),
/// `BitsPerSample` 8 or 16, `SamplesPerPixel` 1, 3, or 4, and
/// `PhotometricInterpretation` `WhiteIsZero` (`0`), `BlackIsZero` (`1`), or RGB (`2`).
///
/// # Errors
/// Returns [`TheiaError::Numerical`] on malformed, unsupported, or oversized TIFF data.
pub fn decode_tiff_rgb(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<(RgbImage, Option<Orientation>)> {
    if bytes.len() > limits.max_encoded_bytes || limits.max_encoded_bytes == 0 {
        return Err(TheiaError::Numerical("TIFF exceeds decode limits"));
    }
    let le = if bytes.starts_with(b"II*\0") {
        true
    } else if bytes.starts_with(b"MM\0*") {
        false
    } else {
        return Err(TheiaError::Numerical("invalid TIFF header"));
    };
    let ifd = parse_tiff_ifd(bytes, le, limits)?;
    let (_pixels, rgb_bytes) = validate_dims(ifd.width, ifd.height, limits)?;

    let expected_strips = usize::try_from(ifd.height.div_ceil(ifd.rows_per_strip))
        .map_err(|_| TheiaError::Numerical("TIFF strip count overflow"))?;
    if ifd.strip_offsets.len() < expected_strips || ifd.strip_byte_counts.len() < expected_strips {
        return Err(TheiaError::Numerical("TIFF missing strip offsets/counts"));
    }
    let bytes_per_sample = usize::try_from(ifd.bits_per_sample / 8)
        .map_err(|_| TheiaError::Numerical("TIFF sample size overflow"))?;
    let spp = usize::try_from(ifd.samples_per_pixel)
        .map_err(|_| TheiaError::Numerical("TIFF channel count overflow"))?;
    let w_usize =
        usize::try_from(ifd.width).map_err(|_| TheiaError::Numerical("TIFF width overflow"))?;
    let pixel_stride = spp
        .checked_mul(bytes_per_sample)
        .ok_or(TheiaError::Numerical("TIFF pixel stride overflow"))?;
    let row_bytes = w_usize
        .checked_mul(pixel_stride)
        .ok_or(TheiaError::Numerical("TIFF row byte size overflow"))?;

    let mut out = Vec::with_capacity(rgb_bytes);
    let mut strip_buf = Vec::new();
    let mut rows_remaining = ifd.height;
    for strip_idx in 0..expected_strips {
        let strip_rows = ifd.rows_per_strip.min(rows_remaining);
        rows_remaining = rows_remaining
            .checked_sub(strip_rows)
            .ok_or(TheiaError::Numerical("TIFF row counter underflow"))?;
        let strip_rows_usize = usize::try_from(strip_rows)
            .map_err(|_| TheiaError::Numerical("TIFF strip row overflow"))?;
        let expected_strip_bytes = strip_rows_usize
            .checked_mul(row_bytes)
            .ok_or(TheiaError::Numerical("TIFF strip byte size overflow"))?;
        if expected_strip_bytes > limits.max_working_bytes {
            return Err(TheiaError::Numerical("TIFF strip exceeds decode limits"));
        }
        let off = usize::try_from(
            ifd.strip_offsets
                .get(strip_idx)
                .copied()
                .ok_or(TheiaError::Numerical("TIFF strip offset missing"))?,
        )
        .map_err(|_| TheiaError::Numerical("TIFF strip offset overflow"))?;
        let cnt = usize::try_from(
            ifd.strip_byte_counts
                .get(strip_idx)
                .copied()
                .ok_or(TheiaError::Numerical("TIFF strip count missing"))?,
        )
        .map_err(|_| TheiaError::Numerical("TIFF strip count overflow"))?;
        let end = off
            .checked_add(cnt)
            .ok_or(TheiaError::Numerical("TIFF strip end overflow"))?;
        let raw_strip = bytes
            .get(off..end)
            .ok_or(TheiaError::Numerical("TIFF strip out of bounds"))?;
        let decoded_strip = if ifd.compression == 1 {
            raw_strip
                .get(..expected_strip_bytes)
                .ok_or(TheiaError::Numerical("truncated uncompressed TIFF strip"))?
        } else {
            decode_packbits(raw_strip, expected_strip_bytes, &mut strip_buf)?;
            strip_buf.as_slice()
        };
        decode_tiff_strip_rows(decoded_strip, strip_rows_usize, &ifd, le, &mut out)?;
    }

    Ok((
        RgbImage::from_raw(ifd.width, ifd.height, out)?,
        ifd.orientation,
    ))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]
mod tests {
    use super::*;

    const TEST_LIMITS: DecodeLimits = DecodeLimits {
        max_encoded_bytes: 16 * 1024 * 1024,
        max_dimension: 8192,
        max_pixels: 16_000_000,
        max_working_bytes: 128 * 1024 * 1024,
    };

    fn make_png_chunk(ctype: [u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&ctype);
        out.extend_from_slice(data);
        out.extend_from_slice(&[0u8; 4]); // CRC placeholder for chunk-walker tests
        out
    }

    #[test]
    fn detect_magic_bytes() {
        assert_eq!(
            ImageFormat::detect(&[0xFF, 0xD8, 0xFF, 0xE0]),
            Some(ImageFormat::Jpeg)
        );
        assert_eq!(ImageFormat::detect(PNG_SIGNATURE), Some(ImageFormat::Png));
        assert_eq!(ImageFormat::detect(b"BM\x36\0"), Some(ImageFormat::Bmp));
        assert_eq!(
            ImageFormat::detect(b"P6\n4 4\n255\n"),
            Some(ImageFormat::Ppm)
        );
        assert_eq!(ImageFormat::detect(b"P3 2 2 255"), Some(ImageFormat::Ppm));
        assert_eq!(
            ImageFormat::detect(b"P5\n4 4\n255\n"),
            Some(ImageFormat::Pgm)
        );
        assert_eq!(ImageFormat::detect(b"P2\t2 2 255"), Some(ImageFormat::Pgm));
        assert_eq!(
            ImageFormat::detect(b"PF\n2 2\n-1.0\n"),
            Some(ImageFormat::Pfm)
        );
        assert_eq!(
            ImageFormat::detect(b"Pf\n2 2\n1.0\n"),
            Some(ImageFormat::Pfm)
        );
        assert_eq!(ImageFormat::detect(b"P6FOO"), None);
        assert_eq!(ImageFormat::detect(b"PFX"), None);
        assert_eq!(
            ImageFormat::detect(b"II*\0\x08\0\0\0"),
            Some(ImageFormat::Tiff)
        );
        assert_eq!(
            ImageFormat::detect(b"MM\0*\0\0\0\x08"),
            Some(ImageFormat::Tiff)
        );
        assert_eq!(ImageFormat::detect(b"GIF89a"), None);
        assert_eq!(ImageFormat::detect(&[]), None);
    }

    #[test]
    fn png_decode_8bit_and_16bit_and_exif_extract() {
        let rgb = vec![255u8, 0, 128, 10, 20, 30, 40, 50, 60, 70, 80, 90];
        let enc_rgb8 = png::encode_rgb(&rgb, 2, 2).unwrap();
        let dec_rgb8 = decode_png_rgb(&enc_rgb8, TEST_LIMITS).unwrap();
        assert_eq!(dec_rgb8.as_raw(), rgb.as_slice());

        let gray16 = vec![0x1234u16, 0xABCD, 0xFF00, 0x00FF];
        let enc_g16 = png::encode_gray16(&gray16, 2, 2).unwrap();
        let dec_g16 = decode_png_rgb(&enc_g16, TEST_LIMITS).unwrap();
        assert_eq!(dec_g16.pixel(0, 0), Some([0x12, 0x12, 0x12].as_slice()));
        assert_eq!(dec_g16.pixel(1, 0), Some([0xAB, 0xAB, 0xAB].as_slice()));
        assert_eq!(dec_g16.pixel(0, 1), Some([0xFF, 0xFF, 0xFF].as_slice()));
        assert_eq!(dec_g16.pixel(1, 1), Some([0x00, 0x00, 0x00].as_slice()));

        let rgb16 = vec![0xAA11u16, 0xBB22, 0xCC33, 0x1100, 0x2200, 0x3300];
        let enc_r16 = png::encode_rgb16(&rgb16, 2, 1).unwrap();
        let dec_r16 = decode_png_rgb(&enc_r16, TEST_LIMITS).unwrap();
        assert_eq!(dec_r16.pixel(0, 0), Some([0xAA, 0xBB, 0xCC].as_slice()));
        assert_eq!(dec_r16.pixel(1, 0), Some([0x11, 0x22, 0x33].as_slice()));

        // Inject synthetic eXIf chunk before IEND.
        let fake_tiff = b"II*\0\x08\0\0\0\0\0\0\0\0\0";
        let exif_chunk = make_png_chunk(*b"eXIf", fake_tiff);
        let iend_pos = enc_rgb8.len() - 12;
        let mut with_exif = Vec::new();
        with_exif.extend_from_slice(&enc_rgb8[..iend_pos]);
        with_exif.extend_from_slice(&exif_chunk);
        with_exif.extend_from_slice(&enc_rgb8[iend_pos..]);
        assert_eq!(extract_png_exif(&with_exif), Some(fake_tiff.as_slice()));
        assert!(extract_png_exif(&enc_rgb8).is_none());
        assert!(extract_png_exif(b"not a png").is_none());
    }

    fn build_bmp(
        width: i32,
        height: i32,
        bpp: u16,
        palette: &[[u8; 4]],
        rows: &[Vec<u8>],
    ) -> Vec<u8> {
        let pixel_offset = 14 + 40 + palette.len() * 4;
        let row_bytes = (width as usize) * usize::from(bpp / 8);
        let stride = (row_bytes + 3) & !3;
        let pixel_data_len = stride * rows.len();
        let file_size = pixel_offset + pixel_data_len;
        let mut buf = Vec::with_capacity(file_size);
        buf.extend_from_slice(b"BM");
        buf.extend_from_slice(&(file_size as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(pixel_offset as u32).to_le_bytes());
        // BITMAPINFOHEADER
        buf.extend_from_slice(&40u32.to_le_bytes());
        buf.extend_from_slice(&width.to_le_bytes());
        buf.extend_from_slice(&height.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&bpp.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
        buf.extend_from_slice(&(pixel_data_len as u32).to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&(palette.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        for entry in palette {
            buf.extend_from_slice(entry);
        }
        for r in rows {
            buf.extend_from_slice(r);
            buf.resize(buf.len() + (stride - r.len()), 0);
        }
        buf
    }

    #[test]
    fn bmp_24bit_bottom_up_and_32bit_top_down_and_8bit() {
        // 2x2 24-bit bottom-up: row 0 in file is bottom row (green, blue), row 1 is top (red, white)
        let bmp24 = build_bmp(
            2,
            2,
            24,
            &[],
            &[
                vec![0, 255, 0, 255, 0, 0],     // bottom: G, B
                vec![0, 0, 255, 255, 255, 255], // top: R, W
            ],
        );
        let img24 = decode_bmp_rgb(&bmp24, TEST_LIMITS).unwrap();
        assert_eq!(img24.dimensions(), (2, 2));
        assert_eq!(img24.pixel(0, 0), Some([255, 0, 0].as_slice()));
        assert_eq!(img24.pixel(1, 0), Some([255, 255, 255].as_slice()));
        assert_eq!(img24.pixel(0, 1), Some([0, 255, 0].as_slice()));
        assert_eq!(img24.pixel(1, 1), Some([0, 0, 255].as_slice()));

        // 2x2 32-bit top-down (height = -2)
        let bmp32 = build_bmp(
            2,
            -2,
            32,
            &[],
            &[
                vec![10, 20, 30, 255, 40, 50, 60, 128],
                vec![70, 80, 90, 0, 100, 110, 120, 255],
            ],
        );
        let img32 = decode_bmp_rgb(&bmp32, TEST_LIMITS).unwrap();
        assert_eq!(img32.pixel(0, 0), Some([30, 20, 10].as_slice()));
        assert_eq!(img32.pixel(1, 0), Some([60, 50, 40].as_slice()));
        assert_eq!(img32.pixel(0, 1), Some([90, 80, 70].as_slice()));
        assert_eq!(img32.pixel(1, 1), Some([120, 110, 100].as_slice()));

        // 2x1 8-bit palette
        let palette: Vec<[u8; 4]> = (0..=255).map(|i| [0, i, 255 - i, 0]).collect();
        let bmp8 = build_bmp(2, -1, 8, &palette, &[vec![0, 255]]);
        let img8 = decode_bmp_rgb(&bmp8, TEST_LIMITS).unwrap();
        assert_eq!(img8.pixel(0, 0), Some([255, 0, 0].as_slice()));
        assert_eq!(img8.pixel(1, 0), Some([0, 255, 0].as_slice()));
    }

    #[test]
    fn netpbm_p2_p3_p5_p6_and_pfm_roundtrip() {
        let p2 = b"P2\n# comment\n2 2\n255\n0 128\n255 64\n";
        let i2 = decode_netpbm_rgb(p2, TEST_LIMITS).unwrap();
        assert_eq!(i2.pixel(0, 0), Some([0, 0, 0].as_slice()));
        assert_eq!(i2.pixel(1, 0), Some([128, 128, 128].as_slice()));
        assert_eq!(i2.pixel(0, 1), Some([255, 255, 255].as_slice()));
        assert_eq!(i2.pixel(1, 1), Some([64, 64, 64].as_slice()));

        let p3 = b"P3 # inline\n2 1 255\n10 20 30 200 100 50\n";
        let i3 = decode_netpbm_rgb(p3, TEST_LIMITS).unwrap();
        assert_eq!(i3.pixel(0, 0), Some([10, 20, 30].as_slice()));
        assert_eq!(i3.pixel(1, 0), Some([200, 100, 50].as_slice()));

        // P5 binary with 0x20 (space) and 0x23 ('#') as valid pixel bytes!
        let mut p5 = b"P5\n2 1\n255\n".to_vec();
        p5.extend_from_slice(&[0x20, 0x23]);
        let i5 = decode_netpbm_rgb(&p5, TEST_LIMITS).unwrap();
        assert_eq!(i5.pixel(0, 0), Some([0x20, 0x20, 0x20].as_slice()));
        assert_eq!(i5.pixel(1, 0), Some([0x23, 0x23, 0x23].as_slice()));

        // P6 16-bit binary
        let mut p6 = b"P6\n1 1\n65535\n".to_vec();
        p6.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x00, 0x80, 0x00]);
        let i6 = decode_netpbm_rgb(&p6, TEST_LIMITS).unwrap();
        assert_eq!(i6.pixel(0, 0), Some([255, 0, 128].as_slice()));

        // Pf little-endian (bottom-to-top: row 0 = [0.0, 1.0], row 1 = [0.5, inf])
        let mut pf = b"Pf\n2 2\n-1.0\n".to_vec();
        for v in [0.0f32, 1.0, 0.5, f32::INFINITY] {
            pf.extend_from_slice(&v.to_le_bytes());
        }
        let img_pf = decode_netpbm_rgb(&pf, TEST_LIMITS).unwrap();
        assert_eq!(img_pf.pixel(0, 0), Some([128, 128, 128].as_slice()));
        assert_eq!(img_pf.pixel(1, 0), Some([0, 0, 0].as_slice())); // non-finite -> 0
        assert_eq!(img_pf.pixel(0, 1), Some([0, 0, 0].as_slice()));
        assert_eq!(img_pf.pixel(1, 1), Some([255, 255, 255].as_slice()));

        // PF big-endian
        let mut pf_rgb = b"PF\n2 1\n1.0\n".to_vec();
        for v in [0.0f32, 0.5, 1.0, 1.0, 0.0, 0.5] {
            pf_rgb.extend_from_slice(&v.to_be_bytes());
        }
        let img_pfr = decode_netpbm_rgb(&pf_rgb, TEST_LIMITS).unwrap();
        assert_eq!(img_pfr.pixel(0, 0), Some([0, 128, 255].as_slice()));
        assert_eq!(img_pfr.pixel(1, 0), Some([255, 0, 128].as_slice()));
    }

    fn push_ifd_entry(out: &mut Vec<u8>, tag: u16, ftype: u16, count: u32, val: [u8; 4], le: bool) {
        let e16 = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let e32 = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        out.extend_from_slice(&e16(tag));
        out.extend_from_slice(&e16(ftype));
        out.extend_from_slice(&e32(count));
        out.extend_from_slice(&val);
    }

    fn build_tiff_rgb(
        w: u32,
        h: u32,
        le: bool,
        compression: u16,
        orient: Option<u16>,
        pixel_bytes: &[u8],
    ) -> Vec<u8> {
        let e16 = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let e32 = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let inline_u16 = |v: u16| {
            let b = e16(v);
            [b[0], b[1], 0, 0]
        };

        let mut out = Vec::new();
        out.extend_from_slice(if le { b"II*\0" } else { b"MM\0*" });
        out.extend_from_slice(&e32(8)); // IFD at offset 8

        let num_entries: u16 = if orient.is_some() { 10 } else { 9 };
        let bps_off = 8 + 2 + usize::from(num_entries) * 12 + 4;
        let data_off = bps_off + 6;

        out.extend_from_slice(&e16(num_entries));
        push_ifd_entry(&mut out, 0x0100, 4, 1, e32(w), le);
        push_ifd_entry(&mut out, 0x0101, 4, 1, e32(h), le);
        push_ifd_entry(&mut out, 0x0102, 3, 3, e32(bps_off as u32), le);
        push_ifd_entry(&mut out, 0x0103, 3, 1, inline_u16(compression), le);
        push_ifd_entry(&mut out, 0x0106, 3, 1, inline_u16(2), le);
        push_ifd_entry(&mut out, 0x0111, 4, 1, e32(data_off as u32), le);
        if let Some(o) = orient {
            push_ifd_entry(&mut out, 0x0112, 3, 1, inline_u16(o), le);
        }
        push_ifd_entry(&mut out, 0x0115, 3, 1, inline_u16(3), le);
        push_ifd_entry(&mut out, 0x0116, 4, 1, e32(h), le);
        push_ifd_entry(&mut out, 0x0117, 4, 1, e32(pixel_bytes.len() as u32), le);
        out.extend_from_slice(&e32(0)); // next IFD = 0

        for _ in 0..3 {
            out.extend_from_slice(&e16(8));
        }
        out.extend_from_slice(pixel_bytes);
        out
    }

    #[test]
    fn tiff_uncompressed_and_packbits_le_and_be() {
        let px = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let tiff_le = build_tiff_rgb(2, 2, true, 1, Some(6), &px);
        let (img_le, orient_le) = decode_tiff_rgb(&tiff_le, TEST_LIMITS).unwrap();
        assert_eq!(orient_le, Some(Orientation::RotateClockwise));
        assert_eq!(img_le.as_raw(), px.as_slice());

        // PackBits: literal 6 bytes + no-op (128) + repeat 0xAA 3 times + literal 3 bytes
        // Encodes: [1,2,3,4,5,6, 0xAA,0xAA,0xAA, 7,8,9]
        let packed = [5u8, 1, 2, 3, 4, 5, 6, 128, 254, 0xAA, 2, 7, 8, 9];
        let tiff_be = build_tiff_rgb(2, 2, false, 32_773, Some(3), &packed);
        let (img_be, orient_be) = decode_tiff_rgb(&tiff_be, TEST_LIMITS).unwrap();
        assert_eq!(orient_be, Some(Orientation::RotateHalf));
        assert_eq!(
            img_be.as_raw(),
            &[1, 2, 3, 4, 5, 6, 0xAA, 0xAA, 0xAA, 7, 8, 9]
        );
    }

    #[test]
    fn sanitize_jpeg_strips_vendor_app_and_preserves_sof_sos() {
        let mut jpeg = vec![0xFF, 0xD8];
        // APP0 JFIF (kept)
        jpeg.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10]);
        jpeg.extend_from_slice(b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00");
        // APP1 (stripped)
        jpeg.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x06, b'X', b'Y', b'Z', 0]);
        // APP2 (stripped)
        jpeg.extend_from_slice(&[0xFF, 0xE2, 0x00, 0x05, b'M', b'P', b'F']);
        // COM (stripped)
        jpeg.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x04, b'h', b'i']);
        // DQT (kept)
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x04, 0, 1]);
        // SOS + entropy + EOI (copied verbatim)
        jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x04, 1, 0, 0xAA, 0xBB, 0xFF, 0xD9]);

        let sanitized = sanitize_jpeg_for_fallback(&jpeg).unwrap();
        assert!(sanitized.windows(5).any(|w| w == b"JFIF\0"));
        assert!(!sanitized.windows(2).any(|w| w == [0xFF, 0xE1]));
        assert!(!sanitized.windows(2).any(|w| w == [0xFF, 0xE2]));
        assert!(!sanitized.windows(2).any(|w| w == [0xFF, 0xFE]));
        assert!(sanitized.windows(2).any(|w| w == [0xFF, 0xDB]));
        assert!(sanitized.ends_with(&[0xFF, 0xDA, 0x00, 0x04, 1, 0, 0xAA, 0xBB, 0xFF, 0xD9]));
    }
}
