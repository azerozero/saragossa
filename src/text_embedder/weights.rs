//! Loads the HF `model.safetensors` (`BertModel` layout) into **typed**
//! structs: all keys and shapes are validated HERE, once, at load time, so the
//! forward pass (`model.rs`) then runs with no error path at all (no
//! `unwrap`, no risky indexing).
//!
//! The bytes to f32 conversion uses `f32::from_le_bytes` on
//! `chunks_exact(4)`: alignment and endianness are under control whatever the
//! tensor's offset in the buffer (safetensors does not guarantee 4-byte
//! alignment). F16/BF16 dtypes are upcast to f32 as a precaution (the E5
//! checkpoint is f32), as the mlx-rs port does.

use super::error::TextEmbedError;
use super::math::{LayerNormW, Linear};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

/// One `BertLayer` (HF weights `encoder.layer.N.*`), post-LayerNorm.
pub(super) struct BertLayerW {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    /// `attention.output.dense` (attention output projection).
    pub o: Linear,
    /// `attention.output.LayerNorm` (after the attention residual).
    pub ln_attn: LayerNormW,
    /// `intermediate.dense` (FFN up-projection, gelu applied by the caller).
    pub ff_in: Linear,
    /// `output.dense` (FFN down-projection).
    pub ff_out: Linear,
    /// `output.LayerNorm` (after the FFN residual).
    pub ln_ffn: LayerNormW,
}

/// All the weights of the `BertModel` body, shapes validated.
pub(super) struct BertWeights {
    /// `embeddings.word_embeddings.weight` `[vocab, h]`.
    pub word: Vec<f32>,
    pub vocab: usize,
    /// `embeddings.position_embeddings.weight` `[max_pos, h]`.
    pub pos: Vec<f32>,
    pub max_pos: usize,
    /// Row 0 of `embeddings.token_type_embeddings.weight` (single sequence,
    /// so token_type=0 everywhere, as in the mlx-rs port).
    pub tok_type0: Vec<f32>,
    /// `embeddings.LayerNorm`.
    pub ln_emb: LayerNormW,
    pub layers: Vec<BertLayerW>,
    /// `hidden_size` (=384), copied here so the forward pass is self-contained.
    pub h: usize,
    /// Number of attention heads (=12).
    pub heads: usize,
}

impl BertWeights {
    /// Loads and validates the weights from the raw buffer of a `model.safetensors`.
    ///
    /// `h`/`layers`/`heads` come from `config.json` (already guarded in
    /// [`super::model::TextEmbedder::load_local`]).
    ///
    /// # Errors
    ///
    /// [`TextEmbedError::Weights`] if the file is not a valid safetensors,
    /// if an expected key of the `BertModel` layout is missing, or if a shape
    /// or dtype is inconsistent.
    pub fn from_safetensors_bytes(
        buf: &[u8],
        h: usize,
        layers: usize,
        heads: usize,
    ) -> Result<Self, TextEmbedError> {
        let st = SafeTensors::deserialize(buf)
            .map_err(|e| TextEmbedError::Weights(format!("invalid safetensors: {e}")))?;

        let word = matrix(&st, "embeddings.word_embeddings.weight", None, h)?;
        let vocab = word.len() / h;
        let pos = matrix(&st, "embeddings.position_embeddings.weight", None, h)?;
        let max_pos = pos.len() / h;
        // token_type: only row 0 is kept (type_vocab_size >= 1).
        let tok_type = matrix(&st, "embeddings.token_type_embeddings.weight", None, h)?;
        if tok_type.len() < h {
            return Err(TextEmbedError::Weights(
                "token_type_embeddings: fewer than one row".to_string(),
            ));
        }
        let tok_type0 = tok_type[..h].to_vec();
        let ln_emb = layer_norm(&st, "embeddings.LayerNorm", h)?;

        if heads == 0 || !h.is_multiple_of(heads) {
            return Err(TextEmbedError::Weights(format!(
                "num_attention_heads={heads} does not divide hidden_size={h}"
            )));
        }

        let mut layer_ws = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("encoder.layer.{i}");
            // The FFN up-projection fixes the intermediate dim; the down-projection
            // must mirror it (checked by `linear` via expected_out/in).
            let ff_in = linear_w(&st, &format!("{p}.intermediate.dense"), None, h)?;
            let ffn = ff_in.out_dim;
            layer_ws.push(BertLayerW {
                q: linear_w(&st, &format!("{p}.attention.self.query"), Some(h), h)?,
                k: linear_w(&st, &format!("{p}.attention.self.key"), Some(h), h)?,
                v: linear_w(&st, &format!("{p}.attention.self.value"), Some(h), h)?,
                o: linear_w(&st, &format!("{p}.attention.output.dense"), Some(h), h)?,
                ln_attn: layer_norm(&st, &format!("{p}.attention.output.LayerNorm"), h)?,
                ff_in,
                ff_out: linear_w(&st, &format!("{p}.output.dense"), Some(h), ffn)?,
                ln_ffn: layer_norm(&st, &format!("{p}.output.LayerNorm"), h)?,
            });
        }

        Ok(Self {
            word,
            vocab,
            pos,
            max_pos,
            tok_type0,
            ln_emb,
            layers: layer_ws,
            h,
            heads,
        })
    }
}

/// Fetches a tensor by key and converts it to `Vec<f32>` (LE, defensive
/// F16/BF16 upcast).
fn tensor_f32(st: &SafeTensors<'_>, key: &str) -> Result<(Vec<f32>, Vec<usize>), TextEmbedError> {
    let view = st
        .tensor(key)
        .map_err(|_| TextEmbedError::Weights(format!("missing weight: {key}")))?;
    let data = to_f32(&view, key)?;
    Ok((data, view.shape().to_vec()))
}

fn to_f32(view: &TensorView<'_>, key: &str) -> Result<Vec<f32>, TextEmbedError> {
    let raw = view.data();
    match view.dtype() {
        Dtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        Dtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(TextEmbedError::Weights(format!(
            "{key}: dtype {other:?} unsupported (expected F32/F16/BF16)"
        ))),
    }
}

/// Converts an IEEE 754 half (binary16) to f32, including subnormals/inf/NaN.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let man = u32::from(bits & 0x3ff);
    match (exp, man) {
        (0, 0) => f32::from_bits(sign),
        // Subnormal: value = man · 2⁻²⁴ (binary16 min exponent −14, 10 bits).
        (0, m) => {
            let v = m as f32 * 5.960_464_5e-8;
            f32::from_bits(sign | v.to_bits())
        }
        (0x1f, 0) => f32::from_bits(sign | 0x7f80_0000),
        (0x1f, m) => f32::from_bits(sign | 0x7f80_0000 | (m << 13)),
        (e, m) => f32::from_bits(sign | ((e + 127 - 15) << 23) | (m << 13)),
    }
}

/// Loads a 2D `[rows, cols]` matrix, validating `cols` (and `rows` if given).
fn matrix(
    st: &SafeTensors<'_>,
    key: &str,
    expected_rows: Option<usize>,
    expected_cols: usize,
) -> Result<Vec<f32>, TextEmbedError> {
    let (data, shape) = tensor_f32(st, key)?;
    let (rows, cols) = match shape.as_slice() {
        [r, c] => (*r, *c),
        other => {
            return Err(TextEmbedError::Weights(format!(
                "{key}: shape {other:?}, expected 2D"
            )))
        }
    };
    if cols != expected_cols || expected_rows.is_some_and(|r| r != rows) {
        return Err(TextEmbedError::Weights(format!(
            "{key}: shape [{rows}, {cols}], expected [{}, {expected_cols}]",
            expected_rows.map_or_else(|| "*".to_string(), |r| r.to_string())
        )));
    }
    Ok(data)
}

/// Loads a 1D `[len]` vector, validating its length.
fn vector(
    st: &SafeTensors<'_>,
    key: &str,
    expected_len: usize,
) -> Result<Vec<f32>, TextEmbedError> {
    let (data, shape) = tensor_f32(st, key)?;
    if shape.as_slice() != [expected_len] {
        return Err(TextEmbedError::Weights(format!(
            "{key}: shape {shape:?}, expected [{expected_len}]"
        )));
    }
    Ok(data)
}

/// Loads `{prefix}.weight` `[out, in]` + `{prefix}.bias` `[out]` (BertModel has
/// a bias on all its linear layers).
fn linear_w(
    st: &SafeTensors<'_>,
    prefix: &str,
    expected_out: Option<usize>,
    expected_in: usize,
) -> Result<Linear, TextEmbedError> {
    let w = matrix(st, &format!("{prefix}.weight"), expected_out, expected_in)?;
    let out_dim = w.len() / expected_in;
    let b = vector(st, &format!("{prefix}.bias"), out_dim)?;
    Ok(Linear {
        w,
        b,
        out_dim,
        in_dim: expected_in,
    })
}

/// Loads the γ/β pair of a LayerNorm (`{prefix}.weight` / `{prefix}.bias`).
fn layer_norm(st: &SafeTensors<'_>, prefix: &str, h: usize) -> Result<LayerNormW, TextEmbedError> {
    Ok(LayerNormW {
        gamma: vector(st, &format!("{prefix}.weight"), h)?,
        beta: vector(st, &format!("{prefix}.bias"), h)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_to_f32_roundtrips_known_values() {
        // 1.0 = 0x3c00 ; -2.0 = 0xc000 ; 0.5 = 0x3800 ; +inf = 0x7c00.
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        // Smallest subnormal: 2⁻²⁴.
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        // Negative subnormal.
        assert!(f16_to_f32(0x8001) < 0.0);
    }

    #[test]
    fn missing_key_is_clear_error() {
        // Minimal safetensors: a single tensor, so the whole BertModel layout is missing.
        let bytes = le_bytes(&[0f32; 4]);
        let view = safetensors::tensor::TensorView::new(Dtype::F32, vec![2, 2], &bytes)
            .expect("invariant: valid view");
        let buf =
            safetensors::serialize([("other.weight", view)], None).expect("invariant: serialize");
        let err = match BertWeights::from_safetensors_bytes(&buf, 2, 1, 1) {
            Ok(_) => panic!("BertModel layout absent: loading should have failed"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("word_embeddings"),
            "expected error on the first structural key: {err}"
        );
        assert!(!err.is_retryable());
    }

    /// Encodes a `&[f32]` as LE bytes (the canonical safetensors writer).
    fn le_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}
