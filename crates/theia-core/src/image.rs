//! Monomorphized typed 2-D images, borrowed views, border policies, and interpolation tags.

use crate::error::{Result, TheiaError};
use core::marker::PhantomData;

/// Static pixel-format descriptor encoding channel count at compile time.
pub trait PixelFormat: Copy + Default + 'static {
    /// Number of interleaved scalar channels per pixel.
    const CHANNELS: usize;
}

/// Single-channel grayscale format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Gray;
impl PixelFormat for Gray {
    const CHANNELS: usize = 1;
}

/// Three-channel RGB format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rgb;
impl PixelFormat for Rgb {
    const CHANNELS: usize = 3;
}

/// Four-channel RGBA format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rgba;
impl PixelFormat for Rgba {
    const CHANNELS: usize = 4;
}

/// Zero-cost border-handling policy for 2-D image filtering and sampling.
pub trait BorderMode: Copy + Default + 'static {
    /// Map signed coordinate `index` into `[0, len)`, or return `None` for constant-zero border.
    fn map_index(index: isize, len: usize) -> Option<usize>;
}

/// Clamp coordinates to the nearest valid edge pixel (`[0, len - 1]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clamp;
impl BorderMode for Clamp {
    #[inline]
    fn map_index(index: isize, len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        #[allow(clippy::cast_possible_wrap)]
        let max = (len - 1) as isize;
        #[allow(clippy::cast_sign_loss)]
        Some(index.clamp(0, max) as usize)
    }
}

/// Alias for [`Clamp`] matching `OpenCV` `BORDER_REPLICATE`.
pub type Replicate = Clamp;

/// Reflect across edge pixels without repeating the edge pixel (`gfedcb|abcdefgh|gfedcba`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reflect101;
impl BorderMode for Reflect101 {
    #[inline]
    fn map_index(mut index: isize, len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        if len == 1 {
            return Some(0);
        }
        #[allow(clippy::cast_possible_wrap)]
        let n = len as isize;
        let period = 2 * (n - 1);
        index = index.rem_euclid(period);
        if index >= n {
            index = period - index;
        }
        #[allow(clippy::cast_sign_loss)]
        Some(index as usize)
    }
}

/// Periodic wraparound border (`cdefgh|abcdefgh|abcdefg`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wrap;
impl BorderMode for Wrap {
    #[inline]
    fn map_index(index: isize, len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
        Some(index.rem_euclid(len as isize) as usize)
    }
}

/// Constant zero outside `[0, len)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConstantZero;
impl BorderMode for ConstantZero {
    #[inline]
    fn map_index(index: isize, len: usize) -> Option<usize> {
        #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
        if index >= 0 && index < len as isize {
            Some(index as usize)
        } else {
            None
        }
    }
}

/// Zero-sized tag identifying nearest-neighbor resampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nearest;
/// Zero-sized tag identifying bilinear resampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bilinear;
/// Zero-sized tag identifying bicubic Catmull-Rom / Keys resampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bicubic;
/// Zero-sized tag identifying exact fractional-overlap area resampling (`INTER_AREA`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Area;
/// Zero-sized tag identifying separable antialiased triangle/tent resampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Triangle;

/// Owned row-major packed 2-D image parameterized by scalar `T` and pixel format `P`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image<T, P: PixelFormat> {
    width: u32,
    height: u32,
    data: Vec<T>,
    _fmt: PhantomData<P>,
}

/// Convenience alias for an 8-bit grayscale image.
pub type GrayImage = Image<u8, Gray>;
/// Convenience alias for an 8-bit RGB image.
pub type RgbImage = Image<u8, Rgb>;
/// Convenience alias for an 8-bit RGBA image.
pub type RgbaImage = Image<u8, Rgba>;
/// Convenience alias for an `f32` grayscale image.
pub type GrayF32 = Image<f32, Gray>;
/// Convenience alias for an `f64` grayscale image.
pub type GrayF64 = Image<f64, Gray>;

impl<T: Copy + Default, P: PixelFormat> Image<T, P> {
    /// Allocate a default-initialized `width x height` image.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidImageBuffer`] if byte/element count overflows `usize`.
    pub fn try_new(width: u32, height: u32) -> Result<Self> {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(P::CHANNELS))
            .ok_or(TheiaError::InvalidImageBuffer {
                width,
                height,
                expected: usize::MAX,
                actual: 0,
            })?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| TheiaError::InvalidImageBuffer {
                width,
                height,
                expected: len,
                actual: 0,
            })?;
        data.resize(len, T::default());
        Ok(Self {
            width,
            height,
            data,
            _fmt: PhantomData,
        })
    }

    /// Allocate a `width x height` image filled with `pixel`.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidImageBuffer`] if `pixel.len() != P::CHANNELS` or overflows.
    pub fn from_pixel(width: u32, height: u32, pixel: &[T]) -> Result<Self> {
        if pixel.len() != P::CHANNELS {
            return Err(TheiaError::InvalidImageBuffer {
                width,
                height,
                expected: P::CHANNELS,
                actual: pixel.len(),
            });
        }
        let n = (width as usize).checked_mul(height as usize).ok_or(
            TheiaError::InvalidImageBuffer {
                width,
                height,
                expected: usize::MAX,
                actual: 0,
            },
        )?;
        let total = n
            .checked_mul(P::CHANNELS)
            .ok_or(TheiaError::InvalidImageBuffer {
                width,
                height,
                expected: usize::MAX,
                actual: 0,
            })?;
        let mut data = Vec::new();
        data.try_reserve_exact(total)
            .map_err(|_| TheiaError::InvalidImageBuffer {
                width,
                height,
                expected: total,
                actual: 0,
            })?;
        for _ in 0..n {
            data.extend_from_slice(pixel);
        }
        Ok(Self {
            width,
            height,
            data,
            _fmt: PhantomData,
        })
    }

    /// Wrap an existing packed buffer after verifying its exact length.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidImageBuffer`] if `data.len() != width * height * P::CHANNELS`.
    pub fn from_raw(width: u32, height: u32, data: Vec<T>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(P::CHANNELS))
            .ok_or(TheiaError::InvalidImageBuffer {
                width,
                height,
                expected: usize::MAX,
                actual: data.len(),
            })?;
        if data.len() != expected {
            return Err(TheiaError::InvalidImageBuffer {
                width,
                height,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
            _fmt: PhantomData,
        })
    }

    /// Image width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Dimensions `(width, height)` in pixels.
    #[inline]
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Borrow the raw packed buffer.
    #[inline]
    #[must_use]
    pub fn as_raw(&self) -> &[T] {
        &self.data
    }

    /// Mutably borrow the raw packed buffer.
    #[inline]
    pub fn as_raw_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consume the image and return its backing buffer.
    #[inline]
    #[must_use]
    pub fn into_raw(self) -> Vec<T> {
        self.data
    }

    /// Borrow an immutable zero-copy view.
    #[inline]
    #[must_use]
    pub fn view(&self) -> ImageView<'_, T, P> {
        ImageView {
            width: self.width,
            height: self.height,
            row_stride: self.width as usize * P::CHANNELS,
            data: &self.data,
            _fmt: PhantomData,
        }
    }

    /// Borrow a mutable zero-copy view.
    #[inline]
    pub fn view_mut(&mut self) -> ImageViewMut<'_, T, P> {
        let row_stride = self.width as usize * P::CHANNELS;
        ImageViewMut {
            width: self.width,
            height: self.height,
            row_stride,
            data: &mut self.data,
            _fmt: PhantomData,
        }
    }

    /// Return the channel slice at `(x, y)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<&[T]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let off = (y as usize * self.width as usize + x as usize) * P::CHANNELS;
        self.data.get(off..off + P::CHANNELS)
    }

    /// Return the mutable channel slice at `(x, y)`, or `None` if out of bounds.
    #[inline]
    pub fn pixel_mut(&mut self, x: u32, y: u32) -> Option<&mut [T]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let off = (y as usize * self.width as usize + x as usize) * P::CHANNELS;
        self.data.get_mut(off..off + P::CHANNELS)
    }

    /// Write a pixel at `(x, y)` if in bounds; returns `false` if out of bounds.
    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, value: &[T]) -> bool {
        if value.len() != P::CHANNELS {
            return false;
        }
        let Some(dst) = self.pixel_mut(x, y) else {
            return false;
        };
        dst.copy_from_slice(value);
        true
    }

    /// Fetch a single channel value using border policy `B`.
    #[inline]
    #[must_use]
    pub fn sample_border<B: BorderMode>(&self, x: isize, y: isize, channel: usize) -> T {
        if channel >= P::CHANNELS {
            return T::default();
        }
        let Some(ux) = B::map_index(x, self.width as usize) else {
            return T::default();
        };
        let Some(uy) = B::map_index(y, self.height as usize) else {
            return T::default();
        };
        let off = (uy * self.width as usize + ux) * P::CHANNELS + channel;
        self.data.get(off).copied().unwrap_or_default()
    }
}

/// Borrowed immutable strided 2-D image view.
#[derive(Clone, Copy, Debug)]
pub struct ImageView<'a, T, P: PixelFormat> {
    width: u32,
    height: u32,
    row_stride: usize,
    data: &'a [T],
    _fmt: PhantomData<P>,
}

impl<'a, T: Copy + Default, P: PixelFormat> ImageView<'a, T, P> {
    /// Wrap a raw buffer slice as a contiguous view.
    ///
    /// # Errors
    /// Returns [`TheiaError::InvalidImageBuffer`] if length does not match.
    pub fn from_contiguous(width: u32, height: u32, data: &'a [T]) -> Result<Self> {
        let row_stride =
            (width as usize)
                .checked_mul(P::CHANNELS)
                .ok_or(TheiaError::InvalidImageBuffer {
                    width,
                    height,
                    expected: usize::MAX,
                    actual: data.len(),
                })?;
        let expected =
            row_stride
                .checked_mul(height as usize)
                .ok_or(TheiaError::InvalidImageBuffer {
                    width,
                    height,
                    expected: usize::MAX,
                    actual: data.len(),
                })?;
        if data.len() != expected {
            return Err(TheiaError::InvalidImageBuffer {
                width,
                height,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            row_stride,
            data,
            _fmt: PhantomData,
        })
    }

    /// View width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// View height in pixels.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row stride in scalar elements.
    #[inline]
    #[must_use]
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Borrow row `y`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> Option<&'a [T]> {
        if y >= self.height {
            return None;
        }
        let start = y as usize * self.row_stride;
        let len = self.width as usize * P::CHANNELS;
        self.data.get(start..start + len)
    }

    /// Borrow the channel slice at `(x, y)`.
    #[inline]
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<&'a [T]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let off = y as usize * self.row_stride + x as usize * P::CHANNELS;
        self.data.get(off..off + P::CHANNELS)
    }

    /// Sample a channel with border policy `B`.
    #[inline]
    #[must_use]
    pub fn sample_border<B: BorderMode>(&self, x: isize, y: isize, channel: usize) -> T {
        if channel >= P::CHANNELS {
            return T::default();
        }
        let Some(ux) = B::map_index(x, self.width as usize) else {
            return T::default();
        };
        let Some(uy) = B::map_index(y, self.height as usize) else {
            return T::default();
        };
        let off = uy * self.row_stride + ux * P::CHANNELS + channel;
        self.data.get(off).copied().unwrap_or_default()
    }
}

/// Borrowed mutable strided 2-D image view.
#[derive(Debug)]
pub struct ImageViewMut<'a, T, P: PixelFormat> {
    width: u32,
    height: u32,
    row_stride: usize,
    data: &'a mut [T],
    _fmt: PhantomData<P>,
}

impl<T: Copy + Default, P: PixelFormat> ImageViewMut<'_, T, P> {
    /// View width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// View height in pixels.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Mutable row slice for row `y`.
    #[inline]
    pub fn row_mut(&mut self, y: u32) -> Option<&mut [T]> {
        if y >= self.height {
            return None;
        }
        let start = y as usize * self.row_stride;
        let len = self.width as usize * P::CHANNELS;
        self.data.get_mut(start..start + len)
    }

    /// Mutable pixel slice at `(x, y)`.
    #[inline]
    pub fn pixel_mut(&mut self, x: u32, y: u32) -> Option<&mut [T]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let off = y as usize * self.row_stride + x as usize * P::CHANNELS;
        self.data.get_mut(off..off + P::CHANNELS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn border_modes_map_correctly() {
        assert_eq!(Clamp::map_index(-3, 5), Some(0));
        assert_eq!(Clamp::map_index(7, 5), Some(4));
        assert_eq!(Reflect101::map_index(-1, 5), Some(1));
        assert_eq!(Reflect101::map_index(-2, 5), Some(2));
        assert_eq!(Reflect101::map_index(5, 5), Some(3));
        assert_eq!(Reflect101::map_index(6, 5), Some(2));
        assert_eq!(Wrap::map_index(-1, 5), Some(4));
        assert_eq!(Wrap::map_index(6, 5), Some(1));
        assert_eq!(ConstantZero::map_index(-1, 5), None);
        assert_eq!(ConstantZero::map_index(2, 5), Some(2));
        assert_eq!(ConstantZero::map_index(5, 5), None);
    }

    #[test]
    fn from_pixel_rejects_overflow_without_panicking() {
        assert!(GrayImage::from_pixel(u32::MAX, u32::MAX, &[0]).is_err());
        assert!(GrayImage::try_new(u32::MAX, u32::MAX).is_err());
    }
}
