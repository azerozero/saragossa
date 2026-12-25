//! Checked dimensions shared by the resident Metal paths.

use crate::{InferError, Result};

pub(super) fn checked_len(left: usize, right: usize, label: &'static str) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| InferError::Metal(format!("{label} too large")))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearAttentionStepSpec {
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel_dim: usize,
    pub rms_eps: f32,
    /// Flash-Next variant (`qwen4_exp`): q/k l2-normalized (`x/sqrt(sum(x^2)+eps)`) and
    /// output gate sigma(z). Only the unit dk128/dv128 paths support it;
    /// the others refuse it with an error.
    pub l2_qk_sigmoid_gate: bool,
}

/// Precomputed dimensions of a resident linear-attn step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearAttnResidentDims {
    pub in_dim: usize,
    pub conv_dim: usize,
    pub value_dim: usize,
    pub key_dim: usize,
}

impl LinearAttentionStepSpec {
    /// Widths of the key, value and concatenated QKV projections.
    pub(super) fn dimensions(self) -> Result<(usize, usize, usize)> {
        if self.num_key_heads == 0
            || self.num_value_heads == 0
            || self.key_head_dim == 0
            || self.value_head_dim == 0
            || self.conv_kernel_dim < 2
            || !self.num_value_heads.is_multiple_of(self.num_key_heads)
        {
            return Err(InferError::Dimension(format!(
                "resident linear-attn Metal invalid dims: key_heads={}, value_heads={}, key_dim={}, value_dim={}, kernel={}",
                self.num_key_heads,
                self.num_value_heads,
                self.key_head_dim,
                self.value_head_dim,
                self.conv_kernel_dim
            )));
        }
        let key_dim = checked_len(self.num_key_heads, self.key_head_dim, "linear-attn key_dim")?;
        let value_dim = checked_len(
            self.num_value_heads,
            self.value_head_dim,
            "linear-attn value_dim",
        )?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|twice| twice.checked_add(value_dim))
            .ok_or_else(|| InferError::Shape("linear-attn conv_dim too large".to_string()))?;
        Ok((key_dim, value_dim, conv_dim))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_linear_dimensions_check_gqa_and_products() -> Result<()> {
        let dims =
            |num_key_heads, num_value_heads, key_head_dim, value_head_dim, conv_kernel_dim| {
                LinearAttentionStepSpec {
                    num_key_heads,
                    num_value_heads,
                    key_head_dim,
                    value_head_dim,
                    conv_kernel_dim,
                    rms_eps: 1e-6,
                    l2_qk_sigmoid_gate: false,
                }
                .dimensions()
            };
        assert_eq!(dims(2, 6, 8, 3, 2)?, (16, 18, 50));
        for (k, v, dk, dv, kernel) in [
            (0, 2, 8, 3, 2),
            (1, 0, 8, 3, 2),
            (1, 2, 0, 3, 2),
            (1, 2, 8, 0, 2),
            (1, 2, 8, 3, 1),
            (2, 3, 8, 3, 2),
        ] {
            assert!(matches!(
                dims(k, v, dk, dv, kernel),
                Err(InferError::Dimension(_))
            ));
        }
        let max = usize::MAX;
        assert!(matches!(dims(2, 2, max, 1, 2), Err(InferError::Metal(_))));
        assert!(matches!(dims(1, 2, 1, max, 2), Err(InferError::Metal(_))));
        assert!(matches!(dims(1, 1, max, 1, 2), Err(InferError::Shape(_))));
        assert!(matches!(dims(1, 1, 1, max, 2), Err(InferError::Shape(_))));
        Ok(())
    }
}
