//! Batched seeding of the MTP history: norms, FC, K/V projections, norm and
//! RoPE of the head's K, with no intermediate read-back. The blocks are encoded
//! in the prefill or in their own command buffer on the fallback path.
//! The CPU path of `seed_mtp_history_chunk` stays the oracle.

use super::buffers::embedding_indices;
use super::*;

/// MTP head weights read by the seeding.
#[derive(Clone, Copy)]
pub(crate) struct MtpSeedWeights<'a> {
    pub embed_tokens: &'a EmbeddingWeight,
    pub embed_scale: f32,
    pub embed_recast_bf16: bool,
    pub pre_fc_norm_embedding: &'a Tensor,
    pub pre_fc_norm_hidden: &'a Tensor,
    pub fc: &'a Linear,
    pub input_norm: &'a Tensor,
    pub k_proj: &'a Linear,
    pub v_proj: &'a Linear,
    pub k_norm: &'a Tensor,
}

/// Final states of a seeding block.
#[derive(Clone, Copy)]
pub(crate) enum MtpSeedStates<'a> {
    /// `[seq, hidden]` already normed, uploaded.
    Normed(&'a [f32]),
    /// Prefill scratch, consumed before its next GPU write.
    Buffer {
        buffer: &'a BufferRef,
        final_norm: &'a Tensor,
    },
    /// Rows `first_row..first_row + seq` of the un-normed final hidden, read in
    /// place in the prefill buffer; the final norm runs on the GPU
    /// instead of a read-back and a CPU norm of the whole prompt.
    Raw {
        rows: &'a SharedF32Rows,
        first_row: usize,
        final_norm: &'a Tensor,
    },
}

/// Seeding in blocks identical to the old path, independent of the
/// prefill chunking. Only one hidden block stays alive between two chunks.
pub(crate) struct MtpPrefillSeed<'a> {
    weights: MtpSeedWeights<'a>,
    spec: PrefillAttentionSpec,
    final_norm: &'a Tensor,
    tokens: &'a [usize],
    block_rows: usize,
    #[cfg(test)]
    pub(super) reuse_scratch_capacity: bool,
    pending: Buffer,
    filled: usize,
    seeded: usize,
    completed: bool,
    bf16: bool,
    output: [Buffer; 2],
}

impl<'a> MtpPrefillSeed<'a> {
    pub(crate) fn new(
        metal: &MetalExecutor,
        weights: MtpSeedWeights<'a>,
        spec: PrefillAttentionSpec,
        final_norm: &'a Tensor,
        tokens: &'a [usize],
        block_rows: usize,
        bf16_capacity: Option<usize>,
    ) -> Result<Self> {
        if tokens.is_empty() || block_rows == 0 {
            return Err(InferError::Dimension("MTP seeding empty".to_string()));
        }
        let kv_dim = checked_len(spec.kv_heads, spec.head_dim, "MTP seeding kv_dim")?;
        let capacity = bf16_capacity.unwrap_or(tokens.len());
        if capacity < tokens.len() {
            return Err(InferError::Dimension(
                "MTP seeding capacity insufficient".into(),
            ));
        }
        let len = checked_len(capacity, kv_dim, "MTP seeding history")?;
        let allocate = |label| {
            if bf16_capacity.is_some() {
                metal.uncached_bf16_buffer(len, label)
            } else {
                metal.uncached_f32_buffer(len, label)
            }
        };
        Ok(Self {
            weights,
            spec,
            final_norm,
            tokens,
            block_rows,
            #[cfg(test)]
            reuse_scratch_capacity: true,
            pending: metal.private_f32_buffer(
                checked_len(block_rows, spec.hidden_dim, "MTP seeding block")?,
                "mtp_seed_pending",
            )?,
            filled: 0,
            seeded: 0,
            completed: false,
            bf16: bf16_capacity.is_some(),
            output: [allocate("mtp_history_k")?, allocate("mtp_history_v")?],
        })
    }

    pub(super) fn encode_chunk(
        &mut self,
        metal: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        hidden: &BufferRef,
        start: usize,
        rows: usize,
    ) -> Result<()> {
        self.completed = false;
        if start != self.seeded + self.filled {
            return Err(InferError::Dimension(
                "MTP seeding not contiguous".to_string(),
            ));
        }
        let mut from = 0;
        let rows = rows.min(self.tokens.len().saturating_sub(start));
        let dim = self.spec.hidden_dim;
        let kv_dim = checked_len(self.spec.kv_heads, self.spec.head_dim, "MTP seeding kv_dim")?;
        while from < rows {
            let count = (self.block_rows - self.filled).min(rows - from);
            metal.encode_copy_with_offsets(
                encoder,
                hidden,
                byte_len::<f32>(from * dim)?,
                &self.pending,
                byte_len::<f32>(self.filled * dim)?,
                count * dim,
            )?;
            from += count;
            self.filled += count;
            if self.filled == self.block_rows || self.seeded + self.filled == self.tokens.len() {
                // The seeding has its own chunking, independent of the prefill.
                // Reuse the capacities of the full block down to the
                // internal GEMM scratch, without changing their dimensions.
                #[cfg(test)]
                let capacity = if self.reuse_scratch_capacity {
                    self.block_rows
                } else {
                    self.filled
                };
                #[cfg(not(test))]
                let capacity = self.block_rows;
                let _scratch_rows = enter_scratch_row_capacity(self.filled, capacity);
                let (k, v) = metal.encode_mtp_seed_kv_rows(
                    encoder,
                    &self.tokens[self.seeded..self.seeded + self.filled],
                    MtpSeedStates::Buffer {
                        buffer: &self.pending,
                        final_norm: self.final_norm,
                    },
                    self.weights,
                    PrefillAttentionSpec {
                        seq: self.filled,
                        ..self.spec
                    },
                    self.seeded,
                )?;
                for (source, target) in [(&k, &self.output[0]), (&v, &self.output[1])] {
                    // Same f32 computed, same RNE rounding as the seeding of the resident
                    // KV; no projection or block size changes.
                    if self.bf16 {
                        metal.encode_f32_to_bf16_offsets(
                            encoder,
                            source,
                            0,
                            target,
                            self.seeded * kv_dim,
                            self.filled * kv_dim,
                        )?;
                    } else {
                        metal.encode_copy_with_offsets(
                            encoder,
                            source,
                            0,
                            target,
                            byte_len::<f32>(self.seeded * kv_dim)?,
                            self.filled * kv_dim,
                        )?;
                    }
                }
                self.seeded += self.filled;
                self.filled = 0;
            }
        }
        Ok(())
    }

    /// The prefill publishes this barrier after waiting on the command buffer.
    pub(super) fn complete(&mut self) {
        self.completed = true;
    }

    /// Refuses to publish a view while the GPU may still write it.
    pub(crate) fn into_rows(self) -> Result<(PrefillKvRows, PrefillKvRows)> {
        if !self.completed || self.seeded != self.tokens.len() || self.filled != 0 {
            return Err(InferError::Dimension("MTP seeding incomplete".to_string()));
        }
        let len = checked_len(
            self.seeded,
            self.spec.kv_heads * self.spec.head_dim,
            "MTP seeding history",
        )?;
        let [k, v] = self.output;
        // SAFETY: shared buffers owned by the seeding, dtype and size validated at
        // allocation, GPU finished by the prefill; no writer remains.
        #[expect(unsafe_code, reason = "publication of the frozen MTP history")]
        unsafe {
            if self.bf16 {
                Ok((
                    PrefillKvRows::SharedBf16(SharedBf16Rows::new(k, 0, len)?),
                    PrefillKvRows::SharedBf16(SharedBf16Rows::new(v, 0, len)?),
                ))
            } else {
                Ok((
                    PrefillKvRows::Shared(SharedF32Rows::new(k, 0, len)?),
                    PrefillKvRows::Shared(SharedF32Rows::new(v, 0, len)?),
                ))
            }
        }
    }
}

impl MetalExecutor {
    /// K (normed, rotated from `position_offset`) and V of the MTP head for
    /// `spec.seq` pairs (next-token embedding, normed final state),
    /// each `[seq, kv_heads * head_dim]`.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection carries a bias, if the dimensions
    /// diverge from `spec` or if the Metal execution fails.
    pub(crate) fn mtp_seed_kv_rows(
        &self,
        tokens: &[usize],
        states: MtpSeedStates<'_>,
        weights: MtpSeedWeights<'_>,
        spec: PrefillAttentionSpec,
        position_offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let (k, v) =
            self.encode_mtp_seed_kv_rows(encoder, tokens, states, weights, spec, position_offset)?;
        guard.end();
        commit_and_wait(command_buffer)?;
        let kv_dim = checked_len(spec.kv_heads, spec.head_dim, "MTP seeding kv_dim")?;
        let len = checked_len(spec.seq, kv_dim, "MTP seeding kv")?;
        Ok((
            Tensor::from_vec(vec![spec.seq, kv_dim], read_f32_buffer(&k, len)?)?,
            Tensor::from_vec(vec![spec.seq, kv_dim], read_f32_buffer(&v, len)?)?,
        ))
    }

    /// Compact variant of the same f32 seeding for a suffix: conversion after
    /// the projections, before publication, with no prompt-sized f32 history.
    pub(crate) fn mtp_seed_bf16_rows(
        &self,
        tokens: &[usize],
        states: MtpSeedStates<'_>,
        weights: MtpSeedWeights<'_>,
        spec: PrefillAttentionSpec,
        position_offset: usize,
    ) -> Result<(PrefillKvRows, PrefillKvRows)> {
        let kv_dim = checked_len(spec.kv_heads, spec.head_dim, "MTP seeding kv_dim")?;
        let len = checked_len(spec.seq, kv_dim, "MTP seeding bf16")?;
        let output = [
            self.uncached_bf16_buffer(len, "mtp_suffix_k")?,
            self.uncached_bf16_buffer(len, "mtp_suffix_v")?,
        ];
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let (k, v) =
            self.encode_mtp_seed_kv_rows(encoder, tokens, states, weights, spec, position_offset)?;
        for (source, target) in [(&k, &output[0]), (&v, &output[1])] {
            self.encode_f32_to_bf16(encoder, source, target, len)?;
        }
        guard.end();
        commit_and_wait(command_buffer)?;
        let [k, v] = output;
        // SAFETY: new bf16 buffers of `len` elements, command buffer finished,
        // no later write; the views keep the allocations.
        #[expect(unsafe_code, reason = "publication of the frozen MTP suffix")]
        unsafe {
            Ok((
                PrefillKvRows::SharedBf16(SharedBf16Rows::new(k, 0, len)?),
                PrefillKvRows::SharedBf16(SharedBf16Rows::new(v, 0, len)?),
            ))
        }
    }

    fn encode_mtp_seed_kv_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        tokens: &[usize],
        states: MtpSeedStates<'_>,
        weights: MtpSeedWeights<'_>,
        spec: PrefillAttentionSpec,
        position_offset: usize,
    ) -> Result<(Buffer, Buffer)> {
        let rows = spec.seq;
        let hidden = spec.hidden_dim;
        let rows_hidden = checked_len(rows, hidden, "MTP seeding states")?;
        let states_len = match states {
            MtpSeedStates::Normed(states) => states.len(),
            MtpSeedStates::Buffer { buffer, .. } => {
                (buffer.length() as usize / std::mem::size_of::<f32>()).min(rows_hidden)
            }
            MtpSeedStates::Raw {
                rows: raw,
                first_row,
                ..
            } => raw
                .len()
                .saturating_sub(checked_len(first_row, hidden, "MTP seeding states")?)
                .min(rows_hidden),
        };
        if rows == 0 || tokens.len() != rows || states_len != rows_hidden {
            return Err(InferError::Dimension(format!(
                "MTP seeding: {} tokens and {states_len} states for {rows}×{hidden}",
                tokens.len(),
            )));
        }
        let concat_dim = checked_len(hidden, 2, "MTP seeding concat")?;
        let kv_dim = checked_len(spec.kv_heads, spec.head_dim, "MTP seeding kv_dim")?;
        // The kernels read `dim` coefficients per norm and split K|V at
        // `kv_dim`: a diverging shape would read outside the buffer or mix
        // K and V, where the CPU oracle refuses the sidecar.
        let final_norm = match states {
            MtpSeedStates::Raw { final_norm, .. } | MtpSeedStates::Buffer { final_norm, .. } => {
                Some(final_norm)
            }
            MtpSeedStates::Normed(_) => None,
        };
        for (norm, dim, label) in final_norm
            .map(|norm| (norm, hidden, "final_norm"))
            .into_iter()
            .chain([
                (
                    weights.pre_fc_norm_embedding,
                    hidden,
                    "pre_fc_norm_embedding",
                ),
                (weights.pre_fc_norm_hidden, hidden, "pre_fc_norm_hidden"),
                (weights.input_norm, hidden, "input_norm"),
                (weights.k_norm, spec.head_dim, "k_norm"),
            ])
        {
            if !matches!(norm.shape(), [n] | [1, n] if *n == dim) {
                return Err(InferError::Dimension(format!(
                    "MTP seeding: {label} {:?}, expected [{dim}]",
                    norm.shape()
                )));
            }
        }
        for (linear, out_dim, in_dim, label) in [
            (weights.fc, hidden, concat_dim, "fc"),
            (weights.k_proj, kv_dim, hidden, "k_proj"),
            (weights.v_proj, kv_dim, hidden, "v_proj"),
        ] {
            if !matches!(linear.weight().shape(), [out, input] if *out == out_dim && *input == in_dim)
            {
                return Err(InferError::Dimension(format!(
                    "MTP seeding: {label} {:?}, expected [{out_dim}, {in_dim}]",
                    linear.weight().shape()
                )));
            }
            ensure_biasless(linear, "MTP seeding")?;
        }
        if spec.rope_dims == 0
            || spec.rope_dims > spec.head_dim
            || !spec.rope_dims.is_multiple_of(2)
        {
            return Err(InferError::Dimension(format!(
                "MTP seeding: rope_dims {} for head_dim {}",
                spec.rope_dims, spec.head_dim
            )));
        }
        let kv_len = checked_len(rows, kv_dim, "MTP seeding kv")?;
        let state_input = match states {
            MtpSeedStates::Buffer { buffer, final_norm } => (
                buffer.to_owned(),
                0,
                Some(self.cached_buffer_from_f32(final_norm.data(), "mtp_seed_final_norm")?),
            ),
            MtpSeedStates::Normed(states) => {
                (self.upload_f32_buffer(states, "mtp_seed_states")?, 0, None)
            }
            MtpSeedStates::Raw {
                rows: raw,
                first_row,
                final_norm,
            } => {
                let offset = checked_len(first_row, hidden, "MTP seeding states")?
                    .checked_mul(std::mem::size_of::<f32>())
                    .and_then(|bytes| u64::try_from(bytes).ok())
                    .and_then(|bytes| bytes.checked_add(raw.byte_offset()))
                    .ok_or_else(|| {
                        InferError::Dimension("MTP seeding: states offset overflows".to_string())
                    })?;
                let norm = self.cached_buffer_from_f32(final_norm.data(), "mtp_seed_final_norm")?;
                (raw.buffer().to_owned(), offset, Some(norm))
            }
        };
        let state_buffer = match &state_input {
            (_, _, Some(_)) => self.new_f32_buffer(rows_hidden, "mtp_seed_states_normed")?,
            (buffer, _, None) => buffer.clone(),
        };
        let concat = self.new_f32_buffer(
            checked_len(rows, concat_dim, "MTP seeding concat")?,
            "mtp_seed_concat",
        )?;
        let fc_out = self.new_f32_buffer(rows_hidden, "mtp_seed_fc")?;
        let normed = self.new_f32_buffer(rows_hidden, "mtp_seed_normed")?;
        let k = self.new_f32_buffer(kv_len, "mtp_seed_k")?;
        let k_rope = self.new_f32_buffer(kv_len, "mtp_seed_k_rope")?;
        let v = self.new_f32_buffer(kv_len, "mtp_seed_v")?;
        let embedding_norm = self.cached_buffer_from_f32(
            weights.pre_fc_norm_embedding.data(),
            "mtp_seed_pre_fc_norm_embedding",
        )?;
        let hidden_norm = self.cached_buffer_from_f32(
            weights.pre_fc_norm_hidden.data(),
            "mtp_seed_pre_fc_norm_hidden",
        )?;
        let input_norm =
            self.cached_buffer_from_f32(weights.input_norm.data(), "mtp_seed_input_norm")?;
        let k_norm = self.cached_buffer_from_f32(weights.k_norm.data(), "mtp_seed_k_norm")?;

        let mut owned_buffers = Vec::new();
        // The indices stay local to the block: an upload into the scratch
        // would rewrite the tokens of the previous dispatches before the commit.
        let indices = self.buffer_from_slice(
            &embedding_indices(weights.embed_tokens, tokens)?,
            "mtp_seed_indices",
        )?;
        let embed_weights = self.resolve_embedding_weight_buffers(weights.embed_tokens)?;
        let [_, embed_dim] = weights.embed_tokens.shape() else {
            return Err(InferError::Dimension(
                "MTP seeding: embedding expected rank 2".to_string(),
            ));
        };
        let embed_dim = *embed_dim;
        if embed_dim != hidden {
            return Err(InferError::Dimension(format!(
                "MTP seeding: embedding {embed_dim}, expected {hidden}"
            )));
        }
        let embed_buffer = self.new_f32_buffer(rows_hidden, "mtp_seed_embedding")?;
        self.encode_embeddings_from_indices_scaled(
            encoder,
            &embed_weights,
            &indices,
            &embed_buffer,
            embed_dim,
            rows,
            weights.embed_scale,
            weights.embed_recast_bf16,
        )?;
        if let (raw, offset, Some(final_norm)) = &state_input {
            self.encode_rms_norm_rows_strided(
                encoder,
                raw,
                *offset,
                final_norm,
                &state_buffer,
                0,
                rows,
                hidden,
                hidden,
                spec.eps,
            )?;
        }
        // Concat row = [norm(embedding) | norm(state)], like `concat_rows`.
        for (input, weight, half) in [
            (&embed_buffer, &embedding_norm, 0),
            (&state_buffer, &hidden_norm, 1),
        ] {
            self.encode_rms_norm_rows_strided(
                encoder,
                input,
                0,
                weight,
                &concat,
                u64::try_from(half * hidden * std::mem::size_of::<f32>()).map_err(|_| {
                    InferError::Dimension("MTP seeding: concat offset overflows".to_string())
                })?,
                rows,
                hidden,
                concat_dim,
                spec.eps,
            )?;
        }
        let fc_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &concat,
            rows,
            concat_dim,
            weights.fc.weight(),
            &fc_out,
        )?;
        if fc_dim != hidden {
            return Err(InferError::Dimension(format!(
                "MTP seeding: fc outputs {fc_dim}, expected {hidden}"
            )));
        }
        self.encode_rms_norm_rows(
            encoder,
            &fc_out,
            &input_norm,
            &normed,
            rows,
            hidden,
            spec.eps,
        )?;
        // Concatenated K|V: the 2·kv_dim output passes the tiled GEMM threshold,
        // which each projection alone misses. Two matmuls if the weights do not
        // concatenate.
        let kv_sources = [weights.k_proj.weight(), weights.v_proj.weight()];
        let kv_concat = if self.concat_reusable(&kv_sources) {
            match self.resolve_concat_linear_weight_buffers(&kv_sources, "mtp_seed_kv_proj") {
                Ok(buffers) => Some(buffers),
                Err(InferError::Dimension(_)) => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        match kv_concat {
            Some(kv_weights) => {
                let kv_concat_dim = checked_len(kv_dim, 2, "MTP seeding kv concat")?;
                let kv =
                    self.new_f32_buffer(checked_len(kv_len, 2, "MTP seeding kv")?, "mtp_seed_kv")?;
                let out_dim = self.encode_matmul_weight_buffers(
                    encoder,
                    &normed,
                    rows,
                    hidden,
                    &kv_weights,
                    &kv,
                    false,
                )?;
                if out_dim != kv_concat_dim {
                    return Err(InferError::Dimension(format!(
                        "MTP seeding: K|V projection outputs {out_dim}, expected {kv_concat_dim}"
                    )));
                }
                for (column, output) in [(0, &k), (kv_dim, &v)] {
                    self.encode_copy_cols(
                        encoder,
                        &kv,
                        u64::try_from(column * std::mem::size_of::<f32>()).map_err(|_| {
                            InferError::Dimension("MTP seeding: K|V offset overflows".to_string())
                        })?,
                        output,
                        kv_dim,
                        kv_concat_dim,
                        kv_len,
                    )?;
                }
            }
            None => {
                for (linear, output) in [(weights.k_proj, &k), (weights.v_proj, &v)] {
                    let out_dim = self.encode_matmul_weight(
                        encoder,
                        &mut owned_buffers,
                        &normed,
                        rows,
                        hidden,
                        linear.weight(),
                        output,
                    )?;
                    if out_dim != kv_dim {
                        return Err(InferError::Dimension(format!(
                            "MTP seeding: K/V projection outputs {out_dim}, expected {kv_dim}"
                        )));
                    }
                }
            }
        }
        if spec.value_norm {
            self.encode_rms_norm_heads_no_scale_rows(
                encoder,
                &v,
                &v,
                rows,
                spec.kv_heads,
                spec.head_dim,
                spec.eps,
            )?;
        }
        self.encode_rms_norm_rope_heads(
            encoder,
            &k,
            &k_norm,
            &k_rope,
            spec,
            spec.kv_heads,
            position_offset,
        )?;
        Ok((k_rope, v))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "column copy: buffers, offset and dimensions explicit"
    )]
    pub(super) fn encode_copy_cols(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        input_offset: u64,
        output_buffer: &BufferRef,
        cols: usize,
        src_stride: usize,
        len: usize,
    ) -> Result<()> {
        encoder.set_compute_pipeline_state(&self.copy_cols_f32);
        encoder.set_buffer(0, Some(input_buffer), input_offset);
        encoder.set_buffer(1, Some(output_buffer), 0);
        set_u32_bytes(encoder, 2, &[checked_u32(cols, "copy cols")?], "copy_cols")?;
        set_u32_bytes(
            encoder,
            3,
            &[checked_u32(src_stride, "copy cols stride")?],
            "copy_cols_stride",
        )?;
        set_u32_bytes(
            encoder,
            4,
            &[checked_u32(len, "copy cols len")?],
            "copy_cols_len",
        )?;
        self.dispatch_1d(encoder, &self.copy_cols_f32, len)
    }
}
