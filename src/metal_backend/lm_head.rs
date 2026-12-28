//! lm_head projection, argmax and Metal sampling.
//!
//! The samplers receive the model's final softcap: it is applied to the raw
//! logits in their first kernel, before temperature and filtering.
//! `None` or a non-positive cap disables it, like the CPU `finalize_logits`.
//! The argmax paths and the raw-logit readbacks stay unchanged.

use super::*;

#[cfg(feature = "devtools")]
use super::{at_encoder_stage, EncoderStageHook};

const LM_HEAD_TG_WIDTH: u64 = 256;

#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding wrappers: buffers, dimensions and offsets stay explicit"
)]
impl MetalExecutor {
    /// Samples a biasless linear projection without reading the logits.
    ///
    /// # Errors
    ///
    /// Returns an error if the input, the top-k or the projection are invalid.
    pub(crate) fn sample_linear_biasless_topk_topp(
        &self,
        input: &Tensor,
        linear: &Linear,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<usize> {
        ensure_biasless(linear, "sample")?;
        let (batch, in_dim) = input.as_matrix()?;
        if batch != 1 {
            return Err(InferError::Dimension(format!(
                "sample Metal expects batch=1, got {batch}"
            )));
        }
        if top_k == 0 || top_k > MAX_SAMPLER_TOP_K {
            return Err(InferError::Dimension(format!(
                "sample Metal top_k={top_k} invalid (max={MAX_SAMPLER_TOP_K})"
            )));
        }
        let out_dim = linear_out_dim(linear.weight())?;
        let input_buffer = self.upload_f32_buffer(input.data(), "sample_input")?;
        let logits_buffer = self.private_f32_buffer(out_dim, "sample_logits")?;
        let index_buffer = self.new_u32_buffer(1, "sample_index")?;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        let projected_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            batch,
            in_dim,
            linear.weight(),
            &logits_buffer,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "sample Metal projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        self.encode_sample_topk_topp(
            encoder,
            &logits_buffer,
            &index_buffer,
            out_dim,
            top_k,
            temperature,
            top_p,
            rng_state,
            softcap,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let index = read_u32_buffer(&index_buffer, 1)?
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("sample Metal has no index".to_string()))?;
        usize::try_from(index)
            .map_err(|_| InferError::Metal(format!("sample Metal index too large: {index}")))
    }

    /// Samples a biasless projection by exact Gumbel-max.
    ///
    /// # Errors
    ///
    /// Returns an error if the input or the projection are invalid.
    pub(crate) fn sample_linear_biasless_gumbel(
        &self,
        input: &Tensor,
        linear: &Linear,
        temperature: f32,
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<usize> {
        ensure_biasless(linear, "sample_gumbel")?;
        let (batch, in_dim) = input.as_matrix()?;
        if batch != 1 {
            return Err(InferError::Dimension(format!(
                "sample Gumbel Metal expects batch=1, got {batch}"
            )));
        }
        let out_dim = linear_out_dim(linear.weight())?;
        let input_buffer = self.upload_f32_buffer(input.data(), "sample_gumbel_input")?;
        let logits_buffer = self.private_f32_buffer(out_dim, "sample_gumbel_logits")?;
        let index_buffer = self.new_u32_buffer(1, "sample_gumbel_index")?;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        let projected_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            batch,
            in_dim,
            linear.weight(),
            &logits_buffer,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "sample Gumbel projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        self.encode_sample_gumbel(
            encoder,
            &logits_buffer,
            &index_buffer,
            out_dim,
            temperature,
            rng_state,
            softcap,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let index = read_u32_buffer(&index_buffer, 1)?
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("sample Gumbel Metal has no index".to_string()))?;
        usize::try_from(index)
            .map_err(|_| InferError::Metal(format!("sample Gumbel Metal index too large: {index}")))
    }

    /// Computes the argmax of a biasless linear projection without reading the full vocab.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is not a unit batch or if the
    /// projection is not compatible with the Metal kernel.
    pub(crate) fn argmax_linear_biasless(&self, input: &Tensor, linear: &Linear) -> Result<usize> {
        ensure_biasless(linear, "argmax")?;
        let (batch, in_dim) = input.as_matrix()?;
        if batch != 1 {
            return Err(InferError::Dimension(format!(
                "argmax Metal expects batch=1, got {batch}"
            )));
        }
        let input_buffer = self.upload_f32_buffer(input.data(), "argmax_input")?;
        let index_buffer = self.new_u32_buffer(1, "argmax_index")?;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_lm_head_argmax(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            linear,
            &index_buffer,
            in_dim,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let index = read_u32_buffer(&index_buffer, 1)?
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("argmax Metal has no index".to_string()))?;
        usize::try_from(index)
            .map_err(|_| InferError::Metal(format!("argmax Metal index too large: {index}")))
    }

    /// Greedy argmax of the TTS talker (cb0) on the GPU: `codec_head·input` matmul
    /// then `talker_greedy_argmax` (`floor(x*4)/4` quantization + suppression of
    /// the range `[suppress_start, vocab)` except `eos`, lowest-index tie-break).
    /// Returns the token id (1 `u32` read back), removing the full-vocab readback
    /// and the CPU argmax `greedy_talker_token`. Byte-identical to the CPU (same
    /// GPU logits, same exact quantization). `linear` must be biasless.
    ///
    /// # Errors
    ///
    /// Returns an error if `batch != 1`, if the projection overflows or if the
    /// Metal encoding fails.
    pub(crate) fn talker_greedy_token_biasless(
        &self,
        input: &Tensor,
        linear: &Linear,
        suppress_start: usize,
        eos: usize,
    ) -> Result<usize> {
        ensure_biasless(linear, "talker_greedy")?;
        let (batch, in_dim) = input.as_matrix()?;
        if batch != 1 {
            return Err(InferError::Dimension(format!(
                "talker greedy expects batch=1, got {batch}"
            )));
        }
        let out_dim = linear_out_dim(linear.weight())?;
        let input_buffer = self.upload_f32_buffer(input.data(), "talker_argmax_input")?;
        let logits_buffer = self.private_f32_buffer(out_dim, "talker_argmax_logits")?;
        let index_buffer = self.new_u32_buffer(1, "talker_argmax_index")?;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        let projected = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            batch,
            in_dim,
            linear.weight(),
            &logits_buffer,
        )?;
        if projected != out_dim {
            return Err(InferError::Dimension(format!(
                "talker greedy projection outputs {projected}, expected {out_dim}"
            )));
        }
        self.encode_talker_greedy_argmax(
            encoder,
            &logits_buffer,
            out_dim,
            suppress_start,
            eos,
            &index_buffer,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let index = read_u32_buffer(&index_buffer, 1)?
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("talker greedy has no index".to_string()))?;
        usize::try_from(index)
            .map_err(|_| InferError::Metal(format!("talker greedy index too large: {index}")))
    }

    /// Encodes the talker greedy argmax (quantized + range suppression) on an
    /// already computed logits buffer, writing 1 `u32` into `out_index`. A single
    /// 256 threadgroup, grid-stride (talker vocab = 3072).
    pub(crate) fn encode_talker_greedy_argmax(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits_buffer: &BufferRef,
        count: usize,
        suppress_start: usize,
        eos: usize,
        out_index: &BufferRef,
    ) -> Result<()> {
        let count = checked_u32(count, "talker argmax count")?;
        let suppress_start = checked_u32(suppress_start, "talker argmax suppress_start")?;
        let eos = checked_u32(eos, "talker argmax eos")?;
        encoder.set_compute_pipeline_state(&self.talker_greedy_argmax_f32);
        encoder.set_buffer(0, Some(logits_buffer), 0);
        set_u32_bytes(encoder, 1, &[count], "talker_argmax_count")?;
        set_u32_bytes(encoder, 2, &[suppress_start], "talker_argmax_suppress")?;
        set_u32_bytes(encoder, 3, &[eos], "talker_argmax_eos")?;
        encoder.set_buffer(4, Some(out_index), 0);
        profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(LM_HEAD_TG_WIDTH, 1, 1));
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes `lm_head·input` then the GPU argmax into the SHARED encoder,
    /// writing the token id (1 `u32`) into `index_buffer`. **No logits readback**
    /// (131K): the caller reads only the final `u32`. Core extracted from
    /// [`Self::argmax_linear_biasless`] (now a wrapper), reused by resident
    /// decode 1c to close the single command buffer. `lm_head` must be biasless
    /// (guaranteed upstream by `supports_resident_full_decode`).
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows or if the encoding fails.
    pub(crate) fn encode_lm_head_argmax(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<metal::Buffer>,
        input_buffer: &BufferRef,
        lm_head: &Linear,
        index_buffer: &BufferRef,
        in_dim: usize,
    ) -> Result<()> {
        let out_dim = linear_out_dim(lm_head.weight())?;
        let batch = 1;
        if let LinearWeight::AffineQuantized(weight) = lm_head.weight() {
            if can_use_fast_affine_argmax_qmv(batch, in_dim, weight) {
                let partial_count = out_dim.div_ceil(8);
                let partial_values =
                    self.private_f32_buffer(partial_count, "argmax_partial_values")?;
                let partial_indices =
                    self.private_u32_buffer(partial_count, "argmax_partial_indices")?;
                self.encode_affine_argmax_qmv_fast(
                    encoder,
                    input_buffer,
                    weight,
                    &partial_values,
                    &partial_indices,
                    batch,
                    in_dim,
                    out_dim,
                )?;
                self.encode_argmax_finalize(
                    encoder,
                    &partial_values,
                    &partial_indices,
                    index_buffer,
                    partial_count,
                )?;
                return Ok(());
            }
        }
        self.encode_argmax_projected(
            encoder,
            owned_buffers,
            input_buffer,
            lm_head.weight(),
            index_buffer,
            batch,
            in_dim,
            out_dim,
        )
    }

    pub(crate) fn encode_lm_head_argmax_buffers<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        owned_buffers: &mut Vec<metal::Buffer>,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        in_dim: usize,
    ) -> Result<()> {
        self.encode_lm_head_argmax_buffers_staged(
            encoder,
            owned_buffers,
            input_buffer,
            lm_head,
            index_buffer,
            in_dim,
            #[cfg(feature = "devtools")]
            None,
        )
    }

    /// Same head kernels, with optional projection and argmax boundaries.
    #[allow(clippy::needless_lifetimes)]
    pub(crate) fn encode_lm_head_argmax_buffers_staged<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        owned_buffers: &mut Vec<metal::Buffer>,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        in_dim: usize,
        #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        let out_dim = self.linear_weight_out_dim(lm_head);
        let batch = 1;
        if let MetalLinearWeightBuffers::Dense {
            rhs_bf16: Some(rhs_bf16),
            in_dim: rhs_in_dim,
            ..
        } = lm_head
        {
            if super::whisper_decode_bf16_qmv_enabled() && *rhs_in_dim == in_dim {
                let logits_buffer = self.private_f32_buffer(out_dim, "argmax_logits")?;
                let partial_count = out_dim.div_ceil(256);
                let partial_values =
                    self.private_f32_buffer(partial_count, "argmax_partial_values")?;
                let partial_indices =
                    self.private_u32_buffer(partial_count, "argmax_partial_indices")?;
                self.encode_dense_qmv_rhs_bf16(
                    encoder,
                    input_buffer,
                    rhs_bf16,
                    &logits_buffer,
                    batch,
                    out_dim,
                    in_dim,
                )?;
                #[cfg(feature = "devtools")]
                let encoder = at_encoder_stage(encoder, &mut stages, "argmax")?;
                self.encode_argmax(
                    encoder,
                    owned_buffers,
                    &logits_buffer,
                    &partial_values,
                    &partial_indices,
                    index_buffer,
                    out_dim,
                )?;
                return Ok(());
            }
        }
        if let MetalLinearWeightBuffers::AffineQuantized {
            group_size, bits, ..
        } = lm_head
        {
            if fast_argmax_qmv_enabled()
                && *bits == FAST_QMV_BITS
                && *group_size == FAST_QMV_GROUP_SIZE
                && in_dim.is_multiple_of(512)
                && self.linear_weight_in_dim(lm_head) == in_dim
            {
                self.encode_lm_head_argmax_fast_buffers_with_offsets(
                    encoder,
                    owned_buffers,
                    input_buffer,
                    lm_head,
                    index_buffer,
                    0,
                    0,
                    in_dim,
                    out_dim,
                    #[cfg(feature = "devtools")]
                    stages,
                )?;
                return Ok(());
            }
        }
        let logits_buffer = self.private_f32_buffer(out_dim, "argmax_logits")?;
        let partial_count = out_dim.div_ceil(256);
        let partial_values = self.private_f32_buffer(partial_count, "argmax_partial_values")?;
        let partial_indices = self.private_u32_buffer(partial_count, "argmax_partial_indices")?;
        let projected_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            batch,
            in_dim,
            lm_head,
            &logits_buffer,
            true,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "argmax Metal projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        #[cfg(test)]
        super::ops::shadow::save(
            self,
            &encoder,
            &[
                ("head state", input_buffer, in_dim),
                ("head logits", &logits_buffer, out_dim),
            ],
        )?;
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "argmax")?;
        self.encode_argmax(
            encoder,
            owned_buffers,
            &logits_buffer,
            &partial_values,
            &partial_indices,
            index_buffer,
            out_dim,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "lm_head sampler: buffers, dimensions and sampling parameters stay explicit"
    )]
    pub(crate) fn encode_lm_head_sample_topk_topp_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        in_dim: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<()> {
        let out_dim = self.linear_weight_out_dim(lm_head);
        let logits_buffer = self.private_f32_buffer(out_dim, "sample_logits")?;
        let projected_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            1,
            in_dim,
            lm_head,
            &logits_buffer,
            false,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "sample Metal projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        self.encode_sample_topk_topp(
            encoder,
            &logits_buffer,
            index_buffer,
            out_dim,
            top_k,
            temperature,
            top_p,
            rng_state,
            softcap,
        )
    }

    /// Encodes the `lm_head` then a Gumbel-max sampling (`top_k=0`, `top_p=1`).
    ///
    /// # Errors
    ///
    /// Returns an error if the projection yields an unexpected dimension.
    pub(crate) fn encode_lm_head_sample_gumbel_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        in_dim: usize,
        temperature: f32,
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<()> {
        let out_dim = self.linear_weight_out_dim(lm_head);
        let logits_buffer = self.private_f32_buffer(out_dim, "sample_gumbel_logits")?;
        let projected_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            1,
            in_dim,
            lm_head,
            &logits_buffer,
            false,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "sample Gumbel projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        self.encode_sample_gumbel(
            encoder,
            &logits_buffer,
            index_buffer,
            out_dim,
            temperature,
            rng_state,
            softcap,
        )
    }

    /// Encodes the `lm_head` into the provided shared buffer for exact CPU sampling.
    /// The caller keeps its lease until the end of the command buffer and the readback.
    ///
    /// # Errors
    ///
    /// Returns an error if the projection yields an unexpected dimension.
    pub(crate) fn encode_lm_head_logits_readback_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        in_dim: usize,
        logits_buffer: &BufferRef,
    ) -> Result<usize> {
        let out_dim = self.linear_weight_out_dim(lm_head);
        if logits_buffer.length() < byte_len::<f32>(out_dim)? {
            return Err(InferError::Dimension("readback buffer too small".into()));
        }
        let projected_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            1,
            in_dim,
            lm_head,
            logits_buffer,
            false,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "sample readback projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        Ok(out_dim)
    }

    /// Row-wise variant of [`Self::encode_lm_head_logits_readback_buffers`]:
    /// `rows` contiguous states, logits `[rows, vocab]` in a shared buffer.
    pub(crate) fn encode_lm_head_logits_rows_readback_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        rows: usize,
        in_dim: usize,
    ) -> Result<(metal::Buffer, usize)> {
        let out_dim = self.linear_weight_out_dim(lm_head);
        let len = rows
            .checked_mul(out_dim)
            .ok_or_else(|| InferError::Dimension("logits rows readback overflows".to_string()))?;
        let logits_buffer = self.uncached_f32_buffer(len, "sample_logits_rows_readback")?;
        let projected_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            lm_head,
            &logits_buffer,
            false,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "logits rows readback projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        Ok((logits_buffer, len))
    }

    pub(crate) fn encode_lm_head_argmax_buffers_with_index_offset(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<metal::Buffer>,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        input_offset: u64,
        index_offset: u64,
        in_dim: usize,
    ) -> Result<()> {
        let out_dim = self.linear_weight_out_dim(lm_head);
        if let MetalLinearWeightBuffers::AffineQuantized {
            group_size, bits, ..
        } = lm_head
        {
            if fast_argmax_qmv_enabled()
                && *bits == FAST_QMV_BITS
                && *group_size == FAST_QMV_GROUP_SIZE
                && in_dim.is_multiple_of(512)
                && self.linear_weight_in_dim(lm_head) == in_dim
            {
                self.encode_lm_head_argmax_fast_buffers_with_offsets(
                    encoder,
                    owned_buffers,
                    input_buffer,
                    lm_head,
                    index_buffer,
                    input_offset,
                    index_offset,
                    in_dim,
                    out_dim,
                    #[cfg(feature = "devtools")]
                    None,
                )?;
                return Ok(());
            }
        }

        let logits_buffer = self.private_f32_buffer(out_dim, "argmax_logits")?;
        let partial_count = out_dim.div_ceil(256);
        let partial_values = self.private_f32_buffer(partial_count, "argmax_partial_values")?;
        let partial_indices = self.private_u32_buffer(partial_count, "argmax_partial_indices")?;
        let row_input;
        let matmul_input = if input_offset == 0 {
            input_buffer
        } else {
            row_input = self.private_f32_buffer(in_dim, "argmax_row_input")?;
            self.encode_copy_with_offsets(
                encoder,
                input_buffer,
                input_offset,
                &row_input,
                0,
                in_dim,
            )?;
            &row_input
        };
        let projected_dim = self.encode_matmul_weight_buffers(
            encoder,
            matmul_input,
            1,
            in_dim,
            lm_head,
            &logits_buffer,
            false,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "argmax Metal projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        #[cfg(test)]
        super::ops::shadow::save(
            self,
            encoder,
            &[
                ("draft state", matmul_input, in_dim),
                ("draft logits", &logits_buffer, out_dim),
            ],
        )?;
        self.encode_argmax_blocks(
            encoder,
            &logits_buffer,
            &partial_values,
            &partial_indices,
            out_dim,
        )?;
        self.encode_argmax_finalize_with_offset(
            encoder,
            &partial_values,
            &partial_indices,
            index_buffer,
            index_offset,
            partial_count,
        )
    }

    /// Encodes `lm_head` + argmax for two contiguous, already resident rows.
    ///
    /// The projection goes through the batched matmul (`rows=2`), which routes to
    /// qmm2 for eligible quantized weights. The two argmaxes stay separate to
    /// keep the existing tie-break.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions diverge or if Metal fails.
    pub(crate) fn encode_lm_head_argmax_two_rows_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        input_offset: u64,
        index_offset: u64,
        in_dim: usize,
    ) -> Result<()> {
        self.encode_lm_head_argmax_rows_buffers(
            encoder,
            input_buffer,
            lm_head,
            index_buffer,
            input_offset,
            index_offset,
            2,
            in_dim,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "lm_head rows: buffers + offsets + dimensions explicites"
    )]
    pub(crate) fn encode_lm_head_argmax_rows_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        input_offset: u64,
        index_offset: u64,
        rows: usize,
        in_dim: usize,
    ) -> Result<()> {
        self.encode_lm_head_argmax_rows_buffers_staged(
            encoder,
            input_buffer,
            lm_head,
            index_buffer,
            input_offset,
            index_offset,
            rows,
            in_dim,
            #[cfg(feature = "devtools")]
            None,
        )
    }

    /// Same head kernels, with optional projection and argmax boundaries.
    #[allow(clippy::needless_lifetimes)]
    pub(crate) fn encode_lm_head_argmax_rows_buffers_staged<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        input_offset: u64,
        index_offset: u64,
        rows: usize,
        in_dim: usize,
        #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(InferError::Dimension(
                "argmax rows requires at least one row".to_string(),
            ));
        }
        let out_dim = self.linear_weight_out_dim(lm_head);
        let logits_len = rows
            .checked_mul(out_dim)
            .ok_or_else(|| InferError::Dimension("argmax rows logits overflows".to_string()))?;
        let logits_buffer = self.private_f32_buffer(logits_len, "argmax_rows_logits")?;
        let input_rows;
        let matmul_input = if input_offset == 0 {
            input_buffer
        } else {
            let input_len = rows
                .checked_mul(in_dim)
                .ok_or_else(|| InferError::Dimension("argmax rows input overflows".to_string()))?;
            input_rows = self.private_f32_buffer(input_len, "argmax_rows_input")?;
            self.encode_copy_with_offsets(
                encoder,
                input_buffer,
                input_offset,
                &input_rows,
                0,
                input_len,
            )?;
            &input_rows
        };
        let projected_dim = self.encode_matmul_weight_buffers(
            encoder,
            matmul_input,
            rows,
            in_dim,
            lm_head,
            &logits_buffer,
            true,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "argmax rows projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        #[cfg(test)]
        super::ops::shadow::save(
            self,
            &encoder,
            &[
                ("head state", matmul_input, rows * in_dim),
                ("head logits", &logits_buffer, logits_len),
            ],
        )?;
        #[cfg(all(test, feature = "devtools"))]
        if row_trace::active() {
            row_trace::save(
                self,
                &encoder,
                &[("verify_logits", &logits_buffer, logits_len)],
            )?;
        }
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "argmax")?;
        let partial_count = out_dim.div_ceil(256);
        for row in 0..rows {
            let partial_values = self.private_f32_buffer(partial_count, "argmax_partial_values")?;
            let partial_indices =
                self.private_u32_buffer(partial_count, "argmax_partial_indices")?;
            let logits_offset = byte_offset_f32(
                row.checked_mul(out_dim).ok_or_else(|| {
                    InferError::Dimension("argmax rows logits offset overflows".to_string())
                })?,
                "argmax rows logits offset",
            )?;
            let row_index_offset = row
                .checked_mul(std::mem::size_of::<u32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("argmax rows index offset overflows".to_string())
                })?;
            let out_offset = index_offset.checked_add(row_index_offset).ok_or_else(|| {
                InferError::Metal("argmax rows index offset overflows".to_string())
            })?;
            self.encode_argmax_blocks_with_offset(
                encoder,
                &logits_buffer,
                logits_offset,
                &partial_values,
                &partial_indices,
                out_dim,
            )?;
            self.encode_argmax_finalize_with_offset(
                encoder,
                &partial_values,
                &partial_indices,
                index_buffer,
                out_offset,
                partial_count,
            )?;
        }
        Ok(())
    }

    /// Logit rows `[rows, vocab]` -> one sampled token per row, with the RNG
    /// state specific to each row (`rng_states[row]`): same kernels as the solo
    /// resident sampler (Gumbel if `top_k = 0` and `top_p = 1`, top-k/top-p
    /// otherwise), one pass per row like the row-wise argmax head.
    ///
    /// # Errors
    ///
    /// Returns an error if `rng_states` is empty, if the offsets overflow or
    /// if the parameters fall outside the GPU sampler.
    pub(crate) fn encode_sample_rows_with_states(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits_buffer: &BufferRef,
        out_dim: usize,
        index_buffer: &BufferRef,
        index_offset: u64,
        (temperature, top_p, top_k): (f32, f32, usize),
        rng_states: &[u64],
        softcap: Option<f32>,
    ) -> Result<()> {
        if rng_states.is_empty() {
            return Err(InferError::Dimension(
                "sample rows requires at least one row".to_string(),
            ));
        }
        for (row, &rng_state) in rng_states.iter().enumerate() {
            let logits_offset = byte_offset_f32(
                row.checked_mul(out_dim).ok_or_else(|| {
                    InferError::Dimension("sample rows logits offset overflows".to_string())
                })?,
                "sample rows logits offset",
            )?;
            let out_offset = row
                .checked_mul(std::mem::size_of::<u32>())
                .and_then(|value| u64::try_from(value).ok())
                .and_then(|value| index_offset.checked_add(value))
                .ok_or_else(|| {
                    InferError::Metal("sample rows index offset overflows".to_string())
                })?;
            self.encode_sample_topk_topp_with_offsets(
                encoder,
                logits_buffer,
                logits_offset,
                index_buffer,
                out_offset,
                out_dim,
                top_k,
                temperature,
                top_p,
                rng_state,
                softcap,
            )?;
        }
        Ok(())
    }

    /// lm_head projected once for all rows, then one token sampled per row
    /// (`encode_sample_rows_with_states`): head of the sampled DFlash
    /// verification, no logit read back.
    ///
    /// # Errors
    ///
    /// Returns an error if the projection or the sampling fails.
    pub(crate) fn encode_lm_head_sample_rows_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        in_dim: usize,
        params: (f32, f32, usize),
        rng_states: &[u64],
        softcap: Option<f32>,
    ) -> Result<()> {
        let rows = rng_states.len();
        let out_dim = self.linear_weight_out_dim(lm_head);
        let logits_len = rows
            .checked_mul(out_dim)
            .ok_or_else(|| InferError::Dimension("sample rows logits overflows".to_string()))?;
        let logits_buffer = self.private_f32_buffer(logits_len, "sample_rows_logits")?;
        // NOTE: same option as the solo samplers (`prefer_fast_affine = false`);
        // the matmul kernel nevertheless depends on the row count, so the logits
        // may differ from those of single-row decode up to rounding.
        let projected_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            lm_head,
            &logits_buffer,
            false,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "sample rows projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        self.encode_sample_rows_with_states(
            encoder,
            &logits_buffer,
            out_dim,
            index_buffer,
            0,
            params,
            rng_states,
            softcap,
        )
    }

    pub(crate) fn argmax_linear_biasless_rows_buffers(
        &self,
        input: &Tensor,
        lm_head: &MetalLinearWeightBuffers,
    ) -> Result<Option<Vec<usize>>> {
        let (batch, in_dim) = input.as_matrix()?;
        if batch == 0 {
            return Ok(Some(Vec::new()));
        }
        let input_buffer = self.upload_f32_buffer(input.data(), "argmax_rows_input")?;
        let index_buffer = self.new_u32_buffer(batch, "argmax_rows_index")?;
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        let mut owned_buffers = Vec::new();
        for row in 0..batch {
            let input_offset = row
                .checked_mul(in_dim)
                .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("argmax rows input offset overflows".to_string())
                })?;
            let index_offset = row
                .checked_mul(std::mem::size_of::<u32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("argmax rows index offset overflows".to_string())
                })?;
            self.encode_lm_head_argmax_buffers_with_index_offset(
                encoder,
                &mut owned_buffers,
                &input_buffer,
                lm_head,
                &index_buffer,
                input_offset,
                index_offset,
                in_dim,
            )?;
        }
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let raw = read_u32_buffer(&index_buffer, batch)?;
        raw.into_iter()
            .map(|index| {
                usize::try_from(index)
                    .map_err(|_| InferError::Metal(format!("argmax rows index too large: {index}")))
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fast argmax with explicit offsets to batch the MTP verify"
    )]
    #[allow(clippy::needless_lifetimes)]
    fn encode_lm_head_argmax_fast_buffers_with_offsets<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        _owned_buffers: &mut Vec<metal::Buffer>,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        input_offset: u64,
        index_offset: u64,
        in_dim: usize,
        out_dim: usize,
        #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            packed_cols,
            group_size,
            bits,
            groups,
            ..
        } = lm_head
        else {
            return Err(InferError::Metal(
                "argmax fast offset requires affine quantized weights".to_string(),
            ));
        };
        if !fast_argmax_qmv_enabled()
            || *bits != FAST_QMV_BITS
            || *group_size != FAST_QMV_GROUP_SIZE
            || !in_dim.is_multiple_of(512)
            || self.linear_weight_in_dim(lm_head) != in_dim
        {
            return Err(InferError::Metal(
                "argmax fast offset unavailable".to_string(),
            ));
        }
        let partial_count = out_dim.div_ceil(8);
        let partial_values = self.private_f32_buffer(partial_count, "argmax_partial_values")?;
        let partial_indices = self.private_u32_buffer(partial_count, "argmax_partial_indices")?;
        let dims = [
            checked_u32(out_dim, "argmax fast out_dim")?,
            checked_u32(in_dim, "argmax fast in_dim")?,
            checked_u32(*packed_cols, "argmax fast packed_cols")?,
            checked_u32(*groups, "argmax fast groups")?,
        ];
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.bind_pipeline(&self.affine_argmax_qmv_fast_u4_gs64_f32)?;
        encoder.set_buffer(0, Some(input_buffer), input_offset);
        encoder.set_buffer(1, Some(packed), *packed_offset);
        encoder.set_buffer(2, Some(scales), *scales_offset);
        encoder.set_buffer(3, Some(biases), *biases_offset);
        encoder.set_buffer(4, Some(&partial_values), 0);
        encoder.set_buffer(5, Some(&partial_indices), 0);
        set_u32_bytes(&encoder, 6, &dims, "argmax_fast_dims")?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(1, "argmax fast batch")?,
                checked_nsuint(out_dim.div_ceil(8), "argmax fast out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "argmax")?;
        self.encode_argmax_finalize_with_offset(
            encoder,
            &partial_values,
            &partial_indices,
            index_buffer,
            index_offset,
            partial_count,
        )
    }

    pub(super) fn encode_argmax_projected(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<metal::Buffer>,
        input_buffer: &BufferRef,
        weight: &LinearWeight,
        output_index: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        let logits_buffer = self.private_f32_buffer(out_dim, "argmax_logits")?;
        let partial_count = out_dim.div_ceil(256);
        let partial_values = self.private_f32_buffer(partial_count, "argmax_partial_values")?;
        let partial_indices = self.private_u32_buffer(partial_count, "argmax_partial_indices")?;
        let projected_dim = self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            batch,
            in_dim,
            weight,
            &logits_buffer,
        )?;
        if projected_dim != out_dim {
            return Err(InferError::Dimension(format!(
                "argmax Metal projection outputs {projected_dim}, expected {out_dim}"
            )));
        }
        self.encode_argmax(
            encoder,
            owned_buffers,
            &logits_buffer,
            &partial_values,
            &partial_indices,
            output_index,
            out_dim,
        )
    }

    pub(super) fn encode_affine_argmax_qmv_fast(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        weight: &AffineQuantizedTensor,
        partial_values: &BufferRef,
        partial_indices: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        let [packed_rows, packed_cols] = weight.packed_shape() else {
            return Err(InferError::Dimension(format!(
                "argmax packed_shape expected rank 2, got {:?}",
                weight.packed_shape()
            )));
        };
        if *packed_rows != out_dim {
            return Err(InferError::Dimension(format!(
                "argmax packed_rows={packed_rows}, out_dim={out_dim}"
            )));
        }
        let groups = in_dim
            .checked_div(weight.group_size())
            .ok_or_else(|| InferError::Metal("group_size argmax nul".to_string()))?;
        let packed_buffer = self.cached_affine_packed(weight, "argmax_packed")?;
        let packed_offset = affine_packed_offset(weight)?;
        let scales_buffer = self.cached_affine_scales(weight, "argmax_scales")?;
        let scales_offset = affine_scales_offset(weight)?;
        let biases_buffer = self.cached_affine_biases(weight, "argmax_biases")?;
        let biases_offset = affine_biases_offset(weight)?;
        let dims = [
            checked_u32(out_dim, "argmax fast out_dim")?,
            checked_u32(in_dim, "argmax fast in_dim")?,
            checked_u32(*packed_cols, "argmax fast packed_cols")?,
            checked_u32(groups, "argmax fast groups")?,
        ];
        crate::chrome_trace::paths::Choice::Qmv.record();
        encoder.set_compute_pipeline_state(&self.affine_argmax_qmv_fast_u4_gs64_f32);
        encoder.set_buffer(0, Some(input_buffer), 0);
        encoder.set_buffer(1, Some(&packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(&scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(&biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(partial_values), 0);
        encoder.set_buffer(5, Some(partial_indices), 0);
        set_u32_bytes(encoder, 6, &dims, "argmax_fast_dims")?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "argmax fast batch")?,
                checked_nsuint(out_dim.div_ceil(8), "argmax fast out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    pub(super) fn encode_add_rms_norm(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        left_buffer: &BufferRef,
        right_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        summed_buffer: &BufferRef,
        normed_buffer: &BufferRef,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let dim = checked_u32(dim, "add rms dim")?;
        encoder.set_compute_pipeline_state(&self.add_rms_norm_row_f32);
        encoder.set_buffer(0, Some(left_buffer), 0);
        encoder.set_buffer(1, Some(right_buffer), 0);
        encoder.set_buffer(2, Some(weight_buffer), 0);
        encoder.set_buffer(3, Some(summed_buffer), 0);
        encoder.set_buffer(4, Some(normed_buffer), 0);
        set_u32_bytes(encoder, 5, &[dim], "add_rms_dim")?;
        set_f32_bytes(encoder, 6, &[eps], "add_rms_eps")?;
        profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(LM_HEAD_TG_WIDTH, 1, 1));
        post_dispatch_barrier(encoder);
        Ok(())
    }

    pub(super) fn encode_argmax(
        &self,
        encoder: impl DispatchEncoder,
        _owned_buffers: &mut Vec<metal::Buffer>,
        logits_buffer: &BufferRef,
        partial_values: &BufferRef,
        partial_indices: &BufferRef,
        output_index: &BufferRef,
        count: usize,
    ) -> Result<()> {
        let partial_count = count.div_ceil(256);
        self.encode_argmax_blocks(
            encoder,
            logits_buffer,
            partial_values,
            partial_indices,
            count,
        )?;
        self.encode_argmax_finalize(
            encoder,
            partial_values,
            partial_indices,
            output_index,
            partial_count,
        )
    }

    fn encode_argmax_blocks(
        &self,
        encoder: impl DispatchEncoder,
        logits_buffer: &BufferRef,
        partial_values: &BufferRef,
        partial_indices: &BufferRef,
        count: usize,
    ) -> Result<()> {
        self.encode_argmax_blocks_with_offset(
            encoder,
            logits_buffer,
            0,
            partial_values,
            partial_indices,
            count,
        )
    }

    pub(super) fn encode_argmax_blocks_with_offset(
        &self,
        encoder: impl DispatchEncoder,
        logits_buffer: &BufferRef,
        logits_offset: u64,
        partial_values: &BufferRef,
        partial_indices: &BufferRef,
        count: usize,
    ) -> Result<()> {
        let partial_count = count.div_ceil(256);
        let count = checked_u32(count, "argmax count")?;
        let partial_count = checked_u32(partial_count, "argmax partial_count")?;

        encoder.bind_pipeline(&self.argmax_blocks_f32)?;
        encoder.set_buffer(0, Some(logits_buffer), logits_offset);
        encoder.set_buffer(1, Some(partial_values), 0);
        encoder.set_buffer(2, Some(partial_indices), 0);
        set_u32_bytes(&encoder, 3, &[count], "argmax_count")?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(NSUInteger::from(partial_count), 1, 1),
            MTLSize::new(LM_HEAD_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    pub(super) fn encode_argmax_finalize(
        &self,
        encoder: impl DispatchEncoder,
        partial_values: &BufferRef,
        partial_indices: &BufferRef,
        output_index: &BufferRef,
        partial_count: usize,
    ) -> Result<()> {
        self.encode_argmax_finalize_with_offset(
            encoder,
            partial_values,
            partial_indices,
            output_index,
            0,
            partial_count,
        )
    }

    pub(super) fn encode_argmax_finalize_with_offset(
        &self,
        encoder: impl DispatchEncoder,
        partial_values: &BufferRef,
        partial_indices: &BufferRef,
        output_index: &BufferRef,
        output_offset: u64,
        partial_count: usize,
    ) -> Result<()> {
        let partial_count = checked_u32(partial_count, "argmax partial_count")?;
        encoder.bind_pipeline(&self.argmax_finalize_f32)?;
        encoder.set_buffer(0, Some(partial_values), 0);
        encoder.set_buffer(1, Some(partial_indices), 0);
        encoder.set_buffer(2, Some(output_index), output_offset);
        set_u32_bytes(&encoder, 3, &[partial_count], "argmax_partial_count")?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(LM_HEAD_TG_WIDTH, 1, 1));
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Gumbel encoding: buffers, offsets and sampling parameters stay explicit"
    )]
    pub(super) fn encode_sample_gumbel_with_offsets(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits_buffer: &BufferRef,
        logits_offset: u64,
        output_index: &BufferRef,
        index_offset: u64,
        count: usize,
        temperature: f32,
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<()> {
        let count_u32 = checked_u32(count, "sample Gumbel count")?;
        let partial_count = count.div_ceil(256);
        let partial_values = self.private_f32_buffer(partial_count, "gumbel_partial_values")?;
        let partial_indices = self.private_u32_buffer(partial_count, "gumbel_partial_indices")?;

        encoder.set_compute_pipeline_state(&self.sample_gumbel_blocks_f32);
        encoder.set_buffer(0, Some(logits_buffer), logits_offset);
        encoder.set_buffer(1, Some(&partial_values), 0);
        encoder.set_buffer(2, Some(&partial_indices), 0);
        set_u32_bytes(encoder, 3, &[count_u32], "gumbel_count")?;
        set_f32_bytes(encoder, 4, &[temperature], "gumbel_temperature")?;
        set_u64_bytes(encoder, 5, &[rng_state], "gumbel_rng")?;
        set_f32_bytes(encoder, 6, &[softcap.unwrap_or(0.0)], "gumbel_softcap")?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(partial_count, "gumbel partial_count")?, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(encoder);

        self.encode_argmax_finalize_with_offset(
            encoder,
            &partial_values,
            &partial_indices,
            output_index,
            index_offset,
            partial_count,
        )
    }

    fn encode_sample_gumbel(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits_buffer: &BufferRef,
        output_index: &BufferRef,
        count: usize,
        temperature: f32,
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<()> {
        self.encode_sample_gumbel_with_offsets(
            encoder,
            logits_buffer,
            0,
            output_index,
            0,
            count,
            temperature,
            rng_state,
            softcap,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "sampler encoding: sampling parameters and buffers stay explicit"
    )]
    fn encode_sample_topk_topp(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits_buffer: &BufferRef,
        output_index: &BufferRef,
        count: usize,
        top_k: usize,
        temperature: f32,
        top_p: f32,
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<()> {
        self.encode_sample_topk_topp_with_offsets(
            encoder,
            logits_buffer,
            0,
            output_index,
            0,
            count,
            top_k,
            temperature,
            top_p,
            rng_state,
            softcap,
        )
    }

    /// Offset variant of the top-k/top-p sampler: `logits_offset` addresses the
    /// stream's row in `[M, vocab]` logits, `index_offset` the stream's u32 slot
    /// (light-batch duo, `rng_state` PER STREAM). Same kernels as the solo.
    #[expect(
        clippy::too_many_arguments,
        reason = "sampler encoding: buffers + offsets + sampling parameters stay explicit"
    )]
    pub(super) fn encode_sample_topk_topp_with_offsets(
        &self,
        encoder: &ComputeCommandEncoderRef,
        logits_buffer: &BufferRef,
        logits_offset: u64,
        output_index: &BufferRef,
        index_offset: u64,
        count: usize,
        top_k: usize,
        temperature: f32,
        top_p: f32,
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<()> {
        if top_k == 0 && top_p >= 1.0 {
            return self.encode_sample_gumbel_with_offsets(
                encoder,
                logits_buffer,
                logits_offset,
                output_index,
                index_offset,
                count,
                temperature,
                rng_state,
                softcap,
            );
        }
        if top_k == 0 || top_k > MAX_SAMPLER_TOP_K || top_k > count {
            return Err(InferError::Dimension(format!(
                "sample top_k={top_k} invalid for count={count}"
            )));
        }
        let dims = [
            checked_u32(count, "sample count")?,
            checked_u32(top_k, "sample top_k")?,
        ];
        let params = [temperature, top_p];
        let partial_count = count.div_ceil(256);
        let scan_groups = count.div_ceil(SAMPLER_SCAN_GROUP);
        // The last 256 block must keep at least `top_k` logits: otherwise the
        // legacy path repeats indices, which the sweep does not reproduce.
        let scan = crate::runtime_flags::sampler_topk_scan_enabled()
            && (count.is_multiple_of(256) || count % 256 >= top_k)
            && scan_groups <= SAMPLER_SCAN_MAX_GROUPS
            && self
                .sample_topk_scan_blocks_f32
                .max_total_threads_per_threadgroup()
                >= 1024;
        let fallback = if scan {
            Some(self.encode_sample_topk_scan(
                encoder,
                (logits_buffer, logits_offset),
                (output_index, index_offset),
                dims,
                scan_groups,
                params,
                rng_state,
                softcap,
            )?)
        } else {
            None
        };
        let partial_len = partial_count
            .checked_mul(top_k)
            .ok_or_else(|| InferError::Metal("sample partial top-k overflows".to_string()))?;
        let partial_values = self.private_f32_buffer(partial_len, "sample_partial_values")?;
        let partial_indices = self.private_u32_buffer(partial_len, "sample_partial_indices")?;

        encoder.set_compute_pipeline_state(&self.sample_topk_blocks_f32);
        encoder.set_buffer(0, Some(logits_buffer), logits_offset);
        encoder.set_buffer(1, Some(&partial_values), 0);
        encoder.set_buffer(2, Some(&partial_indices), 0);
        set_u32_bytes(encoder, 3, &dims, "sample_block_dims")?;
        set_f32_bytes(encoder, 4, &[softcap.unwrap_or(0.0)], "sample_softcap")?;
        bind_sampler_run(encoder, 5, fallback.as_ref())?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(partial_count, "sample partial_count")?, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(encoder);

        let finalize_dims = [
            checked_u32(partial_len, "sample partial_len")?,
            checked_u32(top_k, "sample top_k")?,
        ];
        encoder.set_compute_pipeline_state(&self.sample_topk_finalize_f32);
        encoder.set_buffer(0, Some(&partial_values), 0);
        encoder.set_buffer(1, Some(&partial_indices), 0);
        encoder.set_buffer(2, Some(output_index), index_offset);
        set_u32_bytes(encoder, 3, &finalize_dims, "sample_finalize_dims")?;
        set_f32_bytes(encoder, 4, &params, "sample_params")?;
        set_u64_bytes(encoder, 5, &[rng_state], "sample_rng")?;
        bind_sampler_run(encoder, 6, fallback.as_ref())?;
        profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(128, 1, 1));
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Top-k sweep (`sample_topk_scan_*`): writes the token when every logit is
    /// regular and returns the flag that triggers a rerun, otherwise the legacy
    /// kernels encoded afterwards.
    #[expect(
        clippy::too_many_arguments,
        reason = "sampler encoding: buffers + offsets + sampling parameters stay explicit"
    )]
    fn encode_sample_topk_scan(
        &self,
        encoder: &ComputeCommandEncoderRef,
        (logits_buffer, logits_offset): (&BufferRef, u64),
        (output_index, index_offset): (&BufferRef, u64),
        dims: [u32; 2],
        groups: usize,
        params: [f32; 2],
        rng_state: u64,
        softcap: Option<f32>,
    ) -> Result<metal::Buffer> {
        let top_k = dims[1] as usize;
        let list_len = groups
            .checked_mul(top_k)
            .ok_or_else(|| InferError::Metal("sample scan top-k overflows".to_string()))?;
        let values = self.private_f32_buffer(list_len, "sample_scan_values")?;
        let indices = self.private_u32_buffer(list_len, "sample_scan_indices")?;
        let flags = self.private_u32_buffer(groups * 32, "sample_scan_flags")?;
        let run = self.private_u32_buffer(1, "sample_scan_run")?;

        encoder.set_compute_pipeline_state(&self.sample_topk_scan_blocks_f32);
        encoder.set_buffer(0, Some(logits_buffer), logits_offset);
        encoder.set_buffer(1, Some(&values), 0);
        encoder.set_buffer(2, Some(&indices), 0);
        encoder.set_buffer(3, Some(&flags), 0);
        set_u32_bytes(encoder, 4, &dims, "sample_scan_dims")?;
        set_f32_bytes(encoder, 5, &[softcap.unwrap_or(0.0)], "sample_scan_softcap")?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(groups, "sample scan groups")?, 1, 1),
            MTLSize::new(1024, 1, 1),
        );
        post_dispatch_barrier(encoder);

        let finalize_dims = [checked_u32(groups, "sample scan groups")?, dims[1]];
        encoder.set_compute_pipeline_state(&self.sample_topk_scan_finalize_f32);
        encoder.set_buffer(0, Some(&values), 0);
        encoder.set_buffer(1, Some(&indices), 0);
        encoder.set_buffer(2, Some(&flags), 0);
        encoder.set_buffer(3, Some(output_index), index_offset);
        encoder.set_buffer(4, Some(&run), 0);
        set_u32_bytes(encoder, 5, &finalize_dims, "sample_scan_finalize_dims")?;
        set_f32_bytes(encoder, 6, &params, "sample_scan_params")?;
        set_u64_bytes(encoder, 7, &[rng_state], "sample_scan_rng")?;
        profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
        post_dispatch_barrier(encoder);
        #[cfg(test)]
        SAMPLER_SCAN_RUNS.with(|runs| runs.borrow_mut().push(run.clone()));
        Ok(run)
    }
}

#[cfg(test)]
thread_local! {
    /// `run` flags of the encoded sweeps, so that the oracles verify the path
    /// actually taken (0: sweep, 1: legacy fallback).
    static SAMPLER_SCAN_RUNS: std::cell::RefCell<Vec<metal::Buffer>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Clears and returns the `run` flags of the sweeps encoded on this thread.
#[cfg(test)]
pub(super) fn take_sampler_scan_runs() -> Vec<metal::Buffer> {
    SAMPLER_SCAN_RUNS.with(|runs| std::mem::take(&mut *runs.borrow_mut()))
}

/// Logits per threadgroup of the top-k sweep (1024 threads x 8).
const SAMPLER_SCAN_GROUP: usize = 8192;
/// Lists merged by `sample_topk_scan_finalize_f32` (`heads[1024]`).
const SAMPLER_SCAN_MAX_GROUPS: usize = 1024;

/// Guard of the legacy kernels: the sweep's GPU flag, otherwise 1.
fn bind_sampler_run(
    encoder: &ComputeCommandEncoderRef,
    index: NSUInteger,
    run: Option<&metal::Buffer>,
) -> Result<()> {
    match run {
        Some(buffer) => {
            encoder.set_buffer(index, Some(buffer), 0);
            Ok(())
        }
        None => set_u32_bytes(encoder, index, &[1], "sample_run"),
    }
}
