//! Resident Flash-Next PLE (n-gram embedding of layer index 1).
//!
//! Before the step is committed, the CPU hashes the token and stages its rows
//! in a shared buffer. Flash-Next decodes the E4M3 bytes on the GPU with a
//! LUT. For Qwen4-MoE, the CPU reads the requested affine rows and supplies
//! the f32 values directly. The buffer is reused after the step ends.
//!
//! Resident state: n-gram context (2 previous tokens, CPU) and a ring of the
//! last `span = (k−1)·dilation` `normed` columns (GPU), indexed by step.

use metal::{Buffer, BufferRef, ComputeCommandEncoderRef};

use super::hc::HcDims;
use super::kernels::FlashNextKernels;
use super::{dispatch_1d, dispatch_groups, set_value};
use crate::metal_backend::{
    post_dispatch_barrier, write_f32_buffer, write_u8_buffer, MetalExecutor,
    MetalLinearWeightBuffers,
};
use crate::qwen4_exp::ngram::NgramContext;
use crate::{InferError, Result};

/// GPU weights of the PLE.
pub(crate) struct PleWeights {
    /// `[hc·hidden, ple_dim]`.
    pub(crate) key_proj: MetalLinearWeightBuffers,
    /// `[hidden, ple_dim]`.
    pub(crate) value_proj: MetalLinearWeightBuffers,
    pub(crate) norm_key: Buffer,
    pub(crate) norm_query: Buffer,
    pub(crate) norm_conv: Buffer,
    /// `[hc·hidden, 1, kernel]` flattened.
    pub(crate) conv: Buffer,
    /// E4M3 × per-tensor scale, 256 values.
    pub(crate) lut: Option<Buffer>,
    pub(crate) kernel: usize,
    pub(crate) dilation: usize,
    pub(crate) ple_dim: usize,
}

/// PLE intermediates (width `hc·hidden` unless noted).
pub(crate) struct PleScratch {
    /// `[ple_dim]`.
    pub(crate) emb: Buffer,
    pub(crate) key: Buffer,
    pub(crate) key_normed: Buffer,
    /// `[hidden]`.
    pub(crate) value: Buffer,
    pub(crate) query: Buffer,
    pub(crate) gated: Buffer,
    pub(crate) normed: Buffer,
}

/// PLE state of one sequence.
pub(crate) struct PleState {
    /// Shared input of the current token, E4M3 bytes or f32 values.
    pub(crate) bytes: Buffer,
    /// Ring `[span, hc·hidden]` of past `normed` columns.
    pub(crate) ring: Buffer,
    pub(crate) context: NgramContext,
    /// Position of the current token in the sequence.
    pub(crate) step: usize,
}

impl PleState {
    /// Resets the sequence: EOS context and empty conv history (the kernel
    /// ignores columns before step 0).
    pub(crate) fn reset(&mut self, ngram_size: usize, eos: u64) {
        self.context = NgramContext::new(ngram_size, eos);
        self.step = 0;
    }

    /// Copies the bytes read for the current token into the shared buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the length does not match the buffer.
    #[cfg(test)]
    pub(crate) fn stage_bytes(&mut self, rows: &[u8]) -> Result<()> {
        if rows.len() as u64 != self.bytes.length() {
            return Err(InferError::Dimension(format!(
                "PLE: {} bytes read, {} expected",
                rows.len(),
                self.bytes.length()
            )));
        }
        // NOTE: the GPU no longer reads `bytes`: the previous command buffer has
        // completed (see the module header).
        write_u8_buffer(&self.bytes, rows)?;
        Ok(())
    }
}

/// The shared buffer belongs to the current step (or to the verification row).
pub(crate) fn stage_rows(
    ckpt: &crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint,
    ids: &[u64],
    buffer: &BufferRef,
) -> Result<()> {
    if ckpt.has_affine_ngrams() {
        write_f32_buffer(buffer, &ckpt.ngram_rows(ids)?)
    } else {
        let mut bytes = vec![0; ckpt.config.ple_dim];
        ckpt.ngram_rows_raw(ids, &mut bytes)?;
        write_u8_buffer(buffer, &bytes)
    }
}

/// Adds the PLE contribution of the current token: `out = h + PLE(h, rows)`.
/// `bytes` holds the rows staged by [`stage_rows`] for this token.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: pipelines, weights, state, scratch and buffers are explicit"
)]
pub(crate) fn encode_ple(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    weights: &PleWeights,
    state: &mut PleState,
    bytes: &BufferRef,
    scratch: &PleScratch,
    dims: HcDims,
    h: &BufferRef,
    out: &BufferRef,
) -> Result<()> {
    encode_ple_at(
        kernels, executor, encoder, weights, state, bytes, scratch, dims, h, out, 0,
    )
}

/// [`encode_ple`] on the row of `h` and `out` at byte offset `offset`
/// (contiguous prefill rows).
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: pipelines, weights, state, scratch and buffers are explicit"
)]
pub(crate) fn encode_ple_at(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    weights: &PleWeights,
    state: &mut PleState,
    bytes: &BufferRef,
    scratch: &PleScratch,
    dims: HcDims,
    h: &BufferRef,
    out: &BufferRef,
    offset: u64,
) -> Result<()> {
    let width = dims.width();
    let embedding = if let Some(lut) = &weights.lut {
        encoder.set_compute_pipeline_state(&kernels.ple_gather);
        encoder.set_buffer(0, Some(bytes), 0);
        encoder.set_buffer(1, Some(lut), 0);
        encoder.set_buffer(2, Some(&scratch.emb), 0);
        set_value(encoder, 3, &(weights.ple_dim as u32));
        dispatch_1d(encoder, weights.ple_dim);
        post_dispatch_barrier(encoder);
        &*scratch.emb
    } else {
        // The MLX affine rows are already dequantized in the shared buffer.
        bytes
    };

    for (weight, target) in [
        (&weights.key_proj, &scratch.key),
        (&weights.value_proj, &scratch.value),
    ] {
        executor.encode_matmul_weight_buffers(
            encoder,
            embedding,
            1,
            weights.ple_dim,
            weight,
            target,
            true,
        )?;
    }
    post_dispatch_barrier(encoder);
    for (input, input_offset, norm, target) in [
        (&*scratch.key, 0, &weights.norm_key, &scratch.key_normed),
        (h, offset, &weights.norm_query, &scratch.query),
    ] {
        encode_rms_norm_1p_at(kernels, encoder, input, input_offset, norm, target, dims);
    }
    post_dispatch_barrier(encoder);

    encoder.set_compute_pipeline_state(&kernels.ple_gate);
    encoder.set_buffer(0, Some(&scratch.key_normed), 0);
    encoder.set_buffer(1, Some(&scratch.query), 0);
    encoder.set_buffer(2, Some(&scratch.value), 0);
    encoder.set_buffer(3, Some(&scratch.gated), 0);
    set_value(encoder, 4, &(dims.hidden as u32));
    dispatch_groups(encoder, dims.hc, 256);
    post_dispatch_barrier(encoder);

    encode_rms_norm_1p(
        kernels,
        encoder,
        &scratch.gated,
        &weights.norm_conv,
        &scratch.normed,
        dims,
    );
    post_dispatch_barrier(encoder);

    let step = u32::try_from(state.step)
        .map_err(|_| InferError::Dimension(format!("PLE: step {} out of u32 range", state.step)))?;
    encoder.set_compute_pipeline_state(&kernels.ple_conv_add);
    encoder.set_buffer(0, Some(h), offset);
    encoder.set_buffer(1, Some(&scratch.gated), 0);
    encoder.set_buffer(2, Some(&scratch.normed), 0);
    encoder.set_buffer(3, Some(&state.ring), 0);
    encoder.set_buffer(4, Some(&weights.conv), 0);
    encoder.set_buffer(5, Some(out), offset);
    set_value(
        encoder,
        6,
        &[
            width as u32,
            weights.kernel as u32,
            weights.dilation as u32,
            step,
        ],
    );
    dispatch_1d(encoder, width);
    post_dispatch_barrier(encoder);
    state.step += 1;
    Ok(())
}

/// RMS norm grouped by `hidden`, gain `1 + w` (width `hc·hidden`).
pub(crate) fn encode_rms_norm_1p(
    kernels: &FlashNextKernels,
    encoder: &ComputeCommandEncoderRef,
    input: &BufferRef,
    weight: &BufferRef,
    out: &BufferRef,
    dims: HcDims,
) {
    encode_rms_norm_1p_at(kernels, encoder, input, 0, weight, out, dims);
}

/// [`encode_rms_norm_1p`] reading `input` from byte offset `input_offset`.
pub(crate) fn encode_rms_norm_1p_at(
    kernels: &FlashNextKernels,
    encoder: &ComputeCommandEncoderRef,
    input: &BufferRef,
    input_offset: u64,
    weight: &BufferRef,
    out: &BufferRef,
    dims: HcDims,
) {
    encoder.set_compute_pipeline_state(&kernels.rms_norm_1p_groups);
    encoder.set_buffer(0, Some(input), input_offset);
    encoder.set_buffer(1, Some(weight), 0);
    encoder.set_buffer(2, Some(out), 0);
    set_value(encoder, 3, &(dims.hidden as u32));
    set_value(encoder, 4, &dims.eps);
    dispatch_groups(encoder, dims.hc, 1024);
}
