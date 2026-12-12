//! Reference MTP head (CPU f32) of `qwen4_exp`.
//!
//! Absent from transformers: a transcription of `graph_mtp` (llama.cpp,
//! `qwen4exp.cpp:580-674`). For pairs `(h_t, tok_{t+1})`, where `h_t` is the
//! trunk hc residual before the final mixer (`qwen4exp.cpp:555`):
//!
//! - `e = RMSNorm(embed(tok_{t+1}))·(1 + w_e)`, copied over the `hc` streams;
//! - `h_s = RMSNorm_flux(h_t)·(1 + w_h)`, normalized stream by stream;
//! - `res_s = fc_embedding·e + fc_hidden·h_s` (split form of
//!   `eh_proj(concat(e, h_s))`, `qwen4exp.cpp:644`);
//! - one QSA + MoE layer with hyper-connections, no PLE;
//! - hc output (the `h` of the next draft), then the head mixer and the shared lm_head.
//!
//! The converter folds each gain into `1 + w` (`qwen4exp.cpp:361`). Our
//! weights keep `w`, and `rms_norm_1p` adds 1 exactly once.
//!
//! Position convention: row `j` of the MTP history carries RoPE position `j`,
//! and its indexer blocks are `[4b, 4b + 4)` in row indices. RoPE is
//! relative, so a constant shift applied to both queries and keys (pooled
//! ones included) changes the dot products only up to rounding. It would
//! move the block boundaries if applied to them. The resident path will
//! follow the same convention.

use super::forward::{LayerOutput, Qwen4ExpReference};
use super::math::{linear, rms_norm_1p};
use crate::qwen_loader::qwen4_exp::Qwen4ExpLayerKind;
use crate::{InferError, Result, Tensor};

/// Prefix of the single MTP layer.
const MTP_LAYER: &str = "mtp.layers.0.";

impl Qwen4ExpReference {
    /// Input of the MTP layer `[T, hc·hidden]` for the pairs
    /// `(h[t], next_ids[t])`.
    ///
    /// # Errors
    ///
    /// Returns a shape, vocabulary or read error.
    pub(crate) fn mtp_input(&self, h: &Tensor, next_ids: &[usize]) -> Result<Tensor> {
        let c = &self.checkpoint().config;
        let (tokens, width) = h.as_matrix()?;
        if tokens != next_ids.len() || width != c.hc_width() {
            return Err(InferError::Shape(format!(
                "MTP: h [{tokens}, {width}] for {} tokens (width {})",
                next_ids.len(),
                c.hc_width()
            )));
        }
        let ckpt = self.checkpoint();
        let e = rms_norm_1p(
            self.embed_rows(next_ids)?.data(),
            c.hidden,
            c.hidden,
            &ckpt.floats("mtp.pre_fc_norm_embedding.weight")?,
            c.rms_eps,
        );
        let h_norm = rms_norm_1p(
            h.data(),
            width,
            c.hidden,
            &ckpt.floats("mtp.pre_fc_norm_hidden.weight")?,
            c.rms_eps,
        );
        let fe = linear(
            &Tensor::from_vec(vec![tokens, c.hidden], e)?,
            &ckpt.affine("mtp.fc_embedding")?,
        )?;
        // Flat streams: one `hidden` row per (token, stream).
        let fh = linear(
            &Tensor::from_vec(vec![tokens * c.hc_count, c.hidden], h_norm)?,
            &ckpt.affine("mtp.fc_hidden")?,
        )?;
        let mut out = fh.data().to_vec();
        for (t, row) in out.chunks_exact_mut(width).enumerate() {
            let e_row = &fe.data()[t * c.hidden..(t + 1) * c.hidden];
            for stream in row.chunks_exact_mut(c.hidden) {
                stream.iter_mut().zip(e_row).for_each(|(v, e)| *v += e);
            }
        }
        Tensor::from_vec(vec![tokens, width], out)
    }

    /// MTP layer (QSA + MoE with hyper-connections) on input `x`
    /// `[T, hc·hidden]`, with forceable selection and experts (oracles).
    ///
    /// # Errors
    ///
    /// Returns a read or shape error, or an error if a forced value is invalid.
    pub(crate) fn mtp_layer(
        &self,
        x: &Tensor,
        forced: Option<&[Vec<usize>]>,
        forced_routing: Option<&[Option<Vec<usize>>]>,
    ) -> Result<LayerOutput> {
        self.layer_at(
            MTP_LAYER,
            Qwen4ExpLayerKind::Full,
            None,
            x,
            forced,
            forced_routing,
        )
    }

    /// MTP head mixer (no injection): `[T, hidden]`, input of the shared
    /// lm_head.
    ///
    /// # Errors
    ///
    /// Returns a read or shape error.
    pub(crate) fn mtp_head(&self, h: &Tensor) -> Result<Tensor> {
        self.head_mixer("mtp.hyper_connection_mixer.", h)
    }
}
