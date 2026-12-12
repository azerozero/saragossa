//! Qwen preprocessing on already decoded RGB pixels, without a Metal device.

use crate::{InferError, Result};

mod normalize;
mod patches;
mod resize;

pub use normalize::TemporalImage;
pub use patches::{preprocess, PreprocessedImage};

/// Contiguous uint8 RGB image, in `[H, W, C]` order, no padding.
#[derive(Debug)]
pub struct RgbImage {
    height: u32,
    width: u32,
    pixels: Vec<u8>,
}

impl RgbImage {
    /// Validates the dimensions and the length of an already decoded RGB buffer.
    pub fn from_rgb8(height: u32, width: u32, pixels: Vec<u8>) -> Result<Self> {
        if pixels.len() != rgb_len(height, width)? {
            return Err(invalid("RGB length differs from H × W × 3"));
        }
        Ok(Self {
            height,
            width,
            pixels,
        })
    }

    /// Hauteur en pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Largeur en pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// RGB pixels in HWC order.
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Applies the Qwen dimensions then PIL's antialiased uint8 bicubic.
    pub fn resized(&self, profile: ImageProfile) -> Result<Self> {
        let (height, width) = smart_resize(self.height, self.width, profile)?;
        resize::bicubic(self, height, width)
    }

    /// Normalizes the RGB channels to f32 then repeats the image to T=2.
    /// The profile cap is checked before allocation (24 bytes per pixel).
    pub fn normalize_and_repeat(&self, profile: ImageProfile) -> Result<TemporalImage> {
        normalize::normalize_and_repeat(self, profile)
    }
}

/// Validates the cap shared with smart_resize before computing an allocation.
/// The resize minimum is not enforced on intermediate steps.
fn temporal_len(height: u32, width: u32, profile: ImageProfile) -> Result<usize> {
    let pixels = u64::from(height) * u64::from(width);
    let max_pixels = u64::from(profile.pixel_bounds().1);
    if pixels > max_pixels {
        return Err(InferError::VisionPixelBudget { pixels, max_pixels });
    }
    let len = rgb_len(height, width)?
        .checked_mul(2)
        .ok_or_else(|| invalid("temporal size not representable"))?;
    // Two f32 buffers coexist during into_patches: at most 48 bytes
    // per pixel, i.e. 768 MiB for Qwen and 75 MiB for THX/d3.
    len.checked_mul(2 * size_of::<f32>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| invalid("f32 buffer size not representable"))?;
    Ok(len)
}

fn rgb_len(height: u32, width: u32) -> Result<usize> {
    if height == 0 || width == 0 {
        return Err(invalid("dimensions nulles"));
    }
    (height as usize)
        .checked_mul(width as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| invalid("RGB size not representable"))
}

fn allocate<T: Default + Clone>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| invalid("buffer allocation failed"))?;
    data.resize(len, T::default());
    Ok(data)
}

/// Image budget profile; d3 uses its runtime limit, not the file's.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageProfile {
    /// Qwen3.8-27B: 65 536 to 16 777 216 pixels.
    Qwen38,
    /// Qwen3.6-35B: 65 536 to 16 777 216 pixels.
    Qwen36,
    /// THX-02: 65 536 to 1 638 400 pixels.
    Thx02,
    /// d3-flash: 65 536 to 1 638 400 pixels.
    D3Flash,
}

impl ImageProfile {
    /// (minimum, maximum) bounds of the preprocessing contract.
    pub const fn pixel_bounds(self) -> (u32, u32) {
        let maximum = match self {
            Self::Qwen38 | Self::Qwen36 => 16_777_216,
            Self::Thx02 | Self::D3Flash => 1_638_400,
        };
        (65_536, maximum)
    }
}

fn invalid(message: &str) -> InferError {
    InferError::Dimension(format!("vision preprocessing: {message}"))
}

/// Retourne (hauteur, largeur), multiples de 32, selon `smart_resize` Qwen.
///
/// The floor/ceil branches use the original dimensions, after the budget
/// test on dimensions rounded half to even. No second adjustment
/// of the bounds is applied: it would change the Python processor grids.
pub fn smart_resize(height: u32, width: u32, profile: ImageProfile) -> Result<(u32, u32)> {
    if height == 0 || width == 0 {
        return Err(invalid("dimensions nulles"));
    }
    let h = f64::from(height);
    let w = f64::from(width);
    if h.max(w) / h.min(w) > 200.0 {
        return Err(invalid("ratio above 200"));
    }
    let (min_pixels, max_pixels) = profile.pixel_bounds();
    let area = u128::from(height) * u128::from(width);
    let mut resized_h = (h / 32.0).round_ties_even() * 32.0;
    let mut resized_w = (w / 32.0).round_ties_even() * 32.0;
    if resized_h * resized_w > f64::from(max_pixels) {
        // Python divides the exact integer product: converting the area first
        // would introduce a double rounding. With these budgets, the quotient and
        // the remainder are exactly representable in f64.
        let maximum = u128::from(max_pixels);
        let ratio = (area / maximum) as f64 + (area % maximum) as f64 / f64::from(max_pixels);
        let beta = ratio.sqrt();
        resized_h = ((h / beta / 32.0).floor() * 32.0).max(32.0);
        resized_w = ((w / beta / 32.0).floor() * 32.0).max(32.0);
    } else if resized_h * resized_w < f64::from(min_pixels) {
        let beta = (f64::from(min_pixels) / area as f64).sqrt();
        resized_h = (h * beta / 32.0).ceil() * 32.0;
        resized_w = (w * beta / 32.0).ceil() * 32.0;
    }
    Ok((resized_h as u32, resized_w as u32))
}

#[cfg(test)]
mod fixtures;

#[cfg(test)]
mod patch_tests;

#[cfg(test)]
mod budget_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_resize_rounds_ties_to_even_before_testing_bounds() -> Result<()> {
        for (h, w, expected) in [
            (256, 256, (256, 256)),
            (272, 304, (256, 320)),
            (304, 336, (320, 320)),
            (240, 272, (256, 256)),
            (256, 255, (256, 256)),
            (255, 256, (256, 256)),
            (257, 257, (256, 256)),
            (1, 1, (256, 256)),
            (1, 200, (32, 3648)),
            (200, 1, (3648, 32)),
        ] {
            assert_eq!(smart_resize(h, w, ImageProfile::Qwen38)?, expected);
        }
        Ok(())
    }

    #[test]
    fn vision_resize_honors_each_model_budget() -> Result<()> {
        for profile in [ImageProfile::Qwen38, ImageProfile::Qwen36] {
            assert_eq!(smart_resize(4096, 4096, profile)?, (4096, 4096));
            assert_eq!(smart_resize(4128, 4128, profile)?, (4096, 4096));
            assert_eq!(smart_resize(6000, 3000, profile)?, (5792, 2880));
        }
        for profile in [ImageProfile::Thx02, ImageProfile::D3Flash] {
            assert_eq!(smart_resize(1280, 1280, profile)?, (1280, 1280));
            assert_eq!(smart_resize(1312, 1312, profile)?, (1280, 1280));
            assert_eq!(smart_resize(6000, 3000, profile)?, (1792, 896));
        }
        Ok(())
    }

    #[test]
    fn vision_resize_preserves_python_integer_area_division() -> Result<()> {
        for profile in [ImageProfile::Thx02, ImageProfile::D3Flash] {
            assert_eq!(
                smart_resize(1_946_413_361, 1_946_413_361, profile)?,
                (1280, 1280)
            );
        }
        Ok(())
    }

    #[test]
    fn vision_resize_rejects_invalid_sizes_and_handles_large_dimensions() -> Result<()> {
        for (h, w) in [(0, 1), (1, 0), (0, 0), (1, 201), (201, 1)] {
            assert!(smart_resize(h, w, ImageProfile::Qwen38).is_err());
        }
        assert_eq!(
            smart_resize(u32::MAX, u32::MAX, ImageProfile::Qwen38)?,
            (4096, 4096)
        );
        Ok(())
    }
}
