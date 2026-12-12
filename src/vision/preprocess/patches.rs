//! Qwen patch permutation: 2 × 2 spatial groups, then C,T,H,W.

use super::{allocate, invalid, temporal_len, ImageProfile, Result, RgbImage, TemporalImage};

/// ViT input: one row of 1 536 values per 16 × 16 × 2 patch.
#[derive(Debug)]
pub struct PreprocessedImage {
    /// Matrice aplatie [grid_h × grid_w, 3 × 2 × 16 × 16].
    pub pixel_values: Vec<f32>,
    /// Grid [1,H/16,W/16], before the 2 × 2 spatial merge.
    pub grid_thw: [usize; 3],
}

impl TemporalImage {
    /// Groups the rows by `[block_h, block_w, intra_h, intra_w]`.
    /// Each row keeps `[C, T, patch_h, patch_w]`, not the MLX layout.
    /// Checks the profile cap before allocation; the two coexisting f32 buffers
    /// take at most 48 bytes per permitted pixel.
    pub fn into_patches(self, profile: ImageProfile) -> Result<PreprocessedImage> {
        let len = temporal_len(self.height, self.width, profile)?;
        let height = self.height as usize;
        let width = self.width as usize;
        if !height.is_multiple_of(32) || !width.is_multiple_of(32) {
            return Err(invalid(
                "patches require dimensions that are multiples of 32",
            ));
        }
        let plane = height * width;
        let frame = plane * 3;
        let mut pixel_values = allocate::<f32>(len)?;
        let mut destination = 0;
        for block_h in 0..height / 32 {
            for block_w in 0..width / 32 {
                for intra_h in 0..2 {
                    for intra_w in 0..2 {
                        let y = block_h * 32 + intra_h * 16;
                        let x = block_w * 32 + intra_w * 16;
                        for c in 0..3 {
                            for t in 0..2 {
                                for row in 0..16 {
                                    let source = t * frame + c * plane + (y + row) * width + x;
                                    pixel_values[destination..destination + 16]
                                        .copy_from_slice(&self.pixels[source..source + 16]);
                                    destination += 16;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(PreprocessedImage {
            pixel_values,
            grid_thw: [1, height / 16, width / 16],
        })
    }
}

/// Full preprocessing of an already decoded image: resize, normalization,
/// temporal repetition and patch permutation. No GPU or weights required.
pub fn preprocess(image: &RgbImage, profile: ImageProfile) -> Result<PreprocessedImage> {
    image
        .resized(profile)?
        .normalize_and_repeat(profile)?
        .into_patches(profile)
}
