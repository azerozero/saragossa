//! Fused f32 normalization of the Qwen processor, then temporal duplication.

use super::{allocate, temporal_len, ImageProfile, Result, RgbImage};

/// Two identical normalized frames, contiguous in `[T, C, H, W]` order.
#[derive(Debug)]
pub struct TemporalImage {
    pub(super) height: u32,
    pub(super) width: u32,
    pub(super) pixels: Vec<f32>,
}

impl TemporalImage {
    /// Dimensions `[2, 3, H, W]`; the frames are repeated after normalization.
    pub fn shape(&self) -> [usize; 4] {
        [2, 3, self.height as usize, self.width as usize]
    }

    /// f32 pixels in TCHW order.
    pub fn pixels(&self) -> &[f32] {
        &self.pixels
    }
}

pub(super) fn normalize_and_repeat(
    image: &RgbImage,
    profile: ImageProfile,
) -> Result<TemporalImage> {
    let len = temporal_len(image.height, image.width, profile)?;
    let frame_len = image.pixels.len();
    let mut pixels = allocate::<f32>(len)?;
    let plane_len = frame_len / 3;
    let (first, second) = pixels.split_at_mut(frame_len);
    for (position, rgb) in image.pixels.chunks_exact(3).enumerate() {
        for c in 0..3 {
            // Fused form used by Transformers 5.8.1, equivalent
            // to (pixel / 255 - 0.5) / 0.5 up to f32 rounding.
            first[c * plane_len + position] = (f32::from(rgb[c]) - 127.5) / 127.5;
        }
    }
    second.copy_from_slice(first);
    Ok(TemporalImage {
        height: image.height,
        width: image.width,
        pixels,
    })
}
