use super::super::*;
#[cfg(gpu_metal)]
use crate::metal_backend::MetalExecutor;
#[cfg(all(test, not(gpu_metal)))]
use crate::metal_dimensions::{LinearAttentionStepSpec, LinearAttnResidentDims};

#[cfg(gpu_metal)]
type ResidentMtpSpecOneOutput = (usize, usize, MtpFinalState, Option<(usize, MtpFinalState)>);

/// Output of a resident MTP draft step: the GPU argmax or the logits row.
#[cfg(gpu_metal)]
enum MtpDraftResident {
    Token(usize),
    Logits(Vec<f32>),
}

#[cfg(gpu_metal)]
impl ResidentMtpLayer {
    /// Encodes the head layer on one row: the only dense/MoE dispatch point
    /// of all MTP cycles (draft, history, oracles).
    #[allow(
        clippy::too_many_arguments,
        reason = "same inputs as the trunk single-row encoders"
    )]
    pub(in crate::decoder) fn encode(
        &self,
        state: &DecodeResidentState,
        metal: &MetalExecutor,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        kv: &mut FullAttentionMetalState,
        dense_tail_score: &metal::Buffer,
        dims: FullAttnLayerDims,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<()> {
        match self {
            Self::Dense(layer) => {
                let weights = FullAttnDenseLayerWeights {
                    rope_frequencies: &layer.rope_frequencies,
                    input_norm: &layer.input_norm,
                    qkv_proj: layer.qkv_proj.as_ref(),
                    qkv_proj_without_gate: false,
                    value_norm: layer.value_norm,
                    q_proj: &layer.q_proj,
                    k_proj: &layer.k_proj,
                    v_proj: &layer.v_proj,
                    o_proj: &layer.o_proj,
                    q_norm: layer.q_norm.as_deref(),
                    k_norm: layer.k_norm.as_deref(),
                    post_norm: &layer.post_norm,
                    pre_feedforward_norm: layer.pre_feedforward_norm.as_ref(),
                    post_feedforward_norm: layer.post_feedforward_norm.as_ref(),
                    layer_scalar: layer.layer_scalar,
                    gate_proj: &layer.gate_proj,
                    up_proj: &layer.up_proj,
                    down_proj: &layer.down_proj,
                    tail_score: dense_tail_score,
                    parallel_moe: layer.parallel_moe_weights(),
                    sigmoid_moe: None,
                };
                state.encode_full_attn_dense_layer(
                    metal, encoder, owned, kv, weights, dims, layer_in, layer_out,
                )
            }
            Self::Moe(layer) => {
                let weights = FullAttnLayerWeights {
                    rope_frequencies: &layer.rope_frequencies,
                    input_norm: &layer.input_norm,
                    qkv_proj: layer.qkv_proj.as_ref(),
                    q_proj: &layer.q_proj,
                    k_proj: &layer.k_proj,
                    v_proj: &layer.v_proj,
                    o_proj: &layer.o_proj,
                    q_norm: &layer.q_norm,
                    k_norm: &layer.k_norm,
                    post_norm: &layer.post_norm,
                    pre_feedforward_norm: layer.pre_feedforward_norm.as_ref(),
                    post_feedforward_norm: layer.post_feedforward_norm.as_ref(),
                    layer_scalar: layer.layer_scalar,
                    moe: &layer.moe,
                    top_k: layer.top_k,
                };
                state.encode_full_attn_layer(
                    metal, encoder, owned, kv, weights, dims, layer_in, layer_out,
                )
            }
        }
    }
}

#[cfg(test)]
#[test]
fn mtp_linear_dims_follow_the_trunk() -> Result<()> {
    use crate::decoder::tests::{hybrid_config, hybrid_weights, test_weights};

    let full = CausalDecoder::from_tensors(test_weights(), CausalDecoderConfig::default())?;
    assert!(full.mtp_linear_dims(2)?.is_none());

    let mut model = CausalDecoder::from_tensors(hybrid_weights(2, 2), hybrid_config(2))?;
    model.config.linear_num_value_heads = Some(3);
    model.config.linear_value_head_dim = Some(5);
    let (spec, dims) = model.mtp_linear_dims(7)?.expect("invariant: hybrid trunk");
    assert_eq!((spec.num_key_heads, spec.num_value_heads), (1, 3));
    assert_eq!((spec.key_head_dim, spec.value_head_dim), (2, 5));
    assert_eq!(spec.conv_kernel_dim, 2);
    assert_eq!(spec.rms_eps.to_bits(), model.config.rms_eps.to_bits());
    assert!(!spec.l2_qk_sigmoid_gate);
    assert_eq!(
        (dims.in_dim, dims.key_dim, dims.value_dim, dims.conv_dim),
        (7, 2, 15, 19)
    );

    model.config.linear_key_head_dim = Some(usize::MAX);
    assert!(matches!(
        model.mtp_linear_dims(7),
        Err(InferError::Shape(_))
    ));
    model.config.linear_key_head_dim = None;
    assert!(matches!(
        model.mtp_linear_dims(7),
        Err(InferError::Config(_))
    ));
    Ok(())
}

impl CausalDecoder {
    #[cfg(any(test, gpu_metal))]
    fn mtp_linear_dims(
        &self,
        in_dim: usize,
    ) -> Result<Option<(LinearAttentionStepSpec, LinearAttnResidentDims)>> {
        if !self.has_resident_linear_attention_layer() {
            return Ok(None);
        }
        let la_config = self.config.linear_attention_config()?;
        let la_spec = LinearAttentionStepSpec {
            num_key_heads: la_config.num_key_heads,
            num_value_heads: la_config.num_value_heads,
            key_head_dim: la_config.key_head_dim,
            value_head_dim: la_config.value_head_dim,
            conv_kernel_dim: la_config.conv_kernel_dim,
            rms_eps: la_config.rms_eps,
            l2_qk_sigmoid_gate: false,
        };
        let key_dim = la_config.key_dim()?;
        let value_dim = la_config.value_dim()?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|twice| twice.checked_add(value_dim))
            .ok_or_else(|| {
                InferError::Shape("conv_dim overflows (resident MTP verify)".to_string())
            })?;
        Ok(Some((
            la_spec,
            LinearAttnResidentDims {
                in_dim,
                conv_dim,
                value_dim,
                key_dim,
            },
        )))
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn reset_mtp_append_oracle(mtp: &mut ResidentMtpArena) {
        mtp.append_oracle_len = 0;
    }

    #[cfg(all(gpu_metal, not(feature = "devtools")))]
    fn reset_mtp_append_oracle(_mtp: &mut ResidentMtpArena) {}

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn start_mtp_resident_draft(
        &self,
        cache: &mut CausalDecoderCache,
        final_state: &Tensor,
        history_len: Option<usize>,
    ) -> Result<bool> {
        if let Some(history_len) = history_len {
            self.flush_mtp_resident_pending_append(cache, history_len)?;
        }
        let Some(arena) = cache.resident.as_mut() else {
            return Ok(false);
        };
        let Some(mtp) = arena.mtp.as_mut() else {
            return Ok(false);
        };
        let (rows, hidden) = final_state.as_matrix()?;
        if rows != 1 || hidden != self.final_norm.data().len() {
            return Err(InferError::Dimension(format!(
                "resident MTP final_state=[{rows},{hidden}], expected [1,{}]",
                self.final_norm.data().len()
            )));
        }
        arena.state.upload(&mtp.hidden_a, final_state.as_row()?)?;
        mtp.kv.truncate(history_len.unwrap_or(0))?;
        mtp.current_is_a = true;
        Ok(true)
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn truncate_mtp_resident_history(
        &self,
        cache: &mut CausalDecoderCache,
        len: usize,
    ) -> Result<()> {
        let Some(arena) = cache.resident.as_mut() else {
            return Ok(());
        };
        let Some(mtp) = arena.mtp.as_mut() else {
            return Ok(());
        };
        mtp.pending_append_count = 0;
        Self::reset_mtp_append_oracle(mtp);
        mtp.kv.truncate(len)
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn flush_mtp_resident_pending_append(
        &self,
        cache: &mut CausalDecoderCache,
        expected_history_len: usize,
    ) -> Result<()> {
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(());
        };
        let head_dim = self
            .config
            .head_dim
            .ok_or_else(|| InferError::Dimension("head_dim missing (resident MTP)".to_string()))?;
        let theta = self
            .config
            .rope_theta
            .ok_or_else(|| InferError::Config("rope_theta missing (resident MTP)".to_string()))?;
        let hidden = self.final_norm.data().len();
        let CausalDecoderCache { resident, .. } = cache;
        let Some(arena) = resident.as_mut() else {
            return Ok(());
        };
        let pending = arena
            .mtp
            .as_ref()
            .map(|mtp| mtp.pending_append_count)
            .unwrap_or(0);
        if pending == 0 {
            if let Some(mtp) = arena.mtp.as_mut() {
                mtp.kv.truncate(expected_history_len)?;
            }
            return Ok(());
        }
        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let encoder_guard = crate::metal_backend::EncoderEndGuard::new(encoder);
        let mut owned = Vec::new();
        let mut scratch = Vec::new();
        let dims = FullAttnLayerDims {
            hidden,
            q_heads: self.config.num_attention_heads,
            kv_heads: self.config.num_key_value_heads,
            head_dim,
            attn_scalar: self.config.query_pre_attn_scalar.unwrap_or(head_dim as f32),
            rope_dims: self.config.rope_dims.unwrap_or(head_dim),
            rope_frequency_dim: self.config.rope_dims.unwrap_or(head_dim),
            position: 0,
            window_start: 0,
            eps: self.config.rms_eps,
            theta,
            attn_output_gate: self.config.attn_output_gate,
        };
        let Some(mtp) = arena.mtp.as_mut() else {
            return Ok(());
        };
        self.encode_mtp_pending_append_rows(
            metal,
            &arena.state,
            &arena.embed_tokens,
            &arena.dense_tail_score,
            mtp,
            encoder_guard.encoder(),
            &mut owned,
            dims,
            expected_history_len,
            &mut scratch,
        )?;
        encoder_guard.end();
        let timer = arena.state.gpu_timer();
        let started = timer.map(|_| std::time::Instant::now());
        crate::metal_backend::commit_and_wait(command_buffer)?;
        if let (Some(timer), Some(started)) = (timer, started) {
            timer.record_mtp_flush(started.elapsed().as_nanos());
        }
        #[cfg(feature = "devtools")]
        if crate::decoder::flags::env_flag("SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE", false) {
            if let Some(mtp) = arena.mtp.as_mut() {
                self.check_mtp_append_kv_oracle(mtp, expected_history_len)?;
            }
        }
        drop(scratch);
        Ok(())
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal MTP encoding: executor, arena, encoder, dims and scratch liveness"
    )]
    fn encode_mtp_pending_append_rows(
        &self,
        metal: &MetalExecutor,
        state: &DecodeResidentState,
        embed_tokens: &MetalEmbeddingWeightBuffers,
        dense_tail_score: &metal::Buffer,
        mtp: &mut ResidentMtpArena,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        expected_history_len: usize,
        scratch: &mut Vec<ScratchLease>,
    ) -> Result<()> {
        let pending_count = mtp.pending_append_count;
        if pending_count == 0 {
            mtp.kv.truncate(expected_history_len)?;
            return Ok(());
        }
        let pending_start = mtp.pending_append_start;
        let pending_end = pending_start
            .checked_add(pending_count)
            .ok_or_else(|| InferError::Dimension("MTP pending append overflows".to_string()))?;
        if pending_count > 2 || pending_end != expected_history_len {
            return Err(InferError::Dimension(format!(
                "MTP pending append inconsistent start={pending_start} count={pending_count} expected_end={expected_history_len}"
            )));
        }
        // A late activation must neither truncate the KV nor modify the
        // pending rows if the budget refuses the extra oracle.
        #[cfg(feature = "devtools")]
        let oracle_enabled =
            crate::decoder::flags::env_flag("SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE", false);
        #[cfg(feature = "devtools")]
        if oracle_enabled {
            ensure_mtp_append_oracle(
                &mut mtp.append_oracle_kv,
                state,
                &mtp.kv,
                (dims.q_heads, dims.kv_heads, dims.head_dim),
                self.memory_guard.as_ref(),
            )?;
        }
        {
            mtp.kv.truncate(pending_start)?;
            #[cfg(feature = "devtools")]
            if oracle_enabled {
                let oracle = mtp.append_oracle_kv.as_mut().ok_or_else(|| {
                    InferError::Config("MTP oracle KV missing after allocation".to_string())
                })?;
                Self::encode_copy_mtp_kv_prefix(metal, encoder, &mtp.kv, oracle, pending_start)?;
                oracle.truncate(pending_start)?;
                Self::encode_mtp_append_rows_serial_to_kv(
                    metal,
                    state,
                    embed_tokens,
                    dense_tail_score,
                    &mtp.pre_fc_norm_embedding,
                    &mtp.pre_fc_norm_hidden,
                    &mtp.fc,
                    &mtp.layer,
                    &mtp.verify_hidden_rows,
                    &mtp.pending_append_indices,
                    oracle,
                    encoder,
                    owned,
                    dims,
                    pending_count,
                    pending_start,
                    scratch,
                )?;
                mtp.append_oracle_len = pending_end;
            }
            #[cfg(feature = "devtools")]
            if !oracle_enabled {
                mtp.append_oracle_len = 0;
            }
            Self::encode_mtp_append_rows_serial_to_kv(
                metal,
                state,
                embed_tokens,
                dense_tail_score,
                &mtp.pre_fc_norm_embedding,
                &mtp.pre_fc_norm_hidden,
                &mtp.fc,
                &mtp.layer,
                &mtp.verify_hidden_rows,
                &mtp.pending_append_indices,
                &mut mtp.kv,
                encoder,
                owned,
                dims,
                pending_count,
                pending_start,
                scratch,
            )?;
            mtp.pending_append_count = 0;
            mtp.current_is_a = true;
        }
        Ok(())
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn encode_copy_mtp_kv_prefix(
        metal: &MetalExecutor,
        encoder: &metal::ComputeCommandEncoderRef,
        source: &FullAttentionMetalState,
        target: &FullAttentionMetalState,
        rows: usize,
    ) -> Result<()> {
        use crate::decode_resident::KvFormat;
        let cells = rows
            .checked_mul(source.kv_dim())
            .ok_or_else(|| InferError::Dimension("MTP oracle KV prefix overflows".to_string()))?;
        if cells == 0 {
            return Ok(());
        }
        if source.kv_dim() != target.kv_dim() || source.format() != target.format() {
            return Err(InferError::Dimension(
                "MTP oracle KV dtype/dim incompatible".to_string(),
            ));
        }
        match source.format() {
            KvFormat::F32 => {
                metal.encode_copy_with_offsets(
                    encoder,
                    source.keys().buffer(),
                    0,
                    target.keys().buffer(),
                    0,
                    cells,
                )?;
                metal.encode_copy_with_offsets(
                    encoder,
                    source.values().buffer(),
                    0,
                    target.values().buffer(),
                    0,
                    cells,
                )?;
            }
            KvFormat::Bf16 => {
                metal.encode_copy_u16_with_offsets(
                    encoder,
                    source.keys().buffer(),
                    0,
                    target.keys().buffer(),
                    0,
                    cells,
                )?;
                metal.encode_copy_u16_with_offsets(
                    encoder,
                    source.values().buffer(),
                    0,
                    target.values().buffer(),
                    0,
                    cells,
                )?;
            }
            // The MTP head arena is built dense (`full_attention_dense`):
            // a raw copy of a quantized KV would omit its scales.
            format @ (KvFormat::Q8 | KvFormat::K8V4 | KvFormat::Q4) => {
                return Err(InferError::Config(format!(
                    "MTP oracle KV: format {format:?} unsupported (dense only)"
                )));
            }
        }
        Ok(())
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "bit-identical oracle of the former serial MTP append"
    )]
    fn encode_mtp_append_rows_serial_to_kv(
        metal: &MetalExecutor,
        state: &DecodeResidentState,
        embed_tokens: &MetalEmbeddingWeightBuffers,
        dense_tail_score: &metal::Buffer,
        pre_fc_norm_embedding: &metal::Buffer,
        pre_fc_norm_hidden: &metal::Buffer,
        fc: &MetalLinearWeightBuffers,
        layer: &ResidentMtpLayer,
        hidden_rows: &GpuTensor,
        token_indices: &GpuTensor,
        kv: &mut FullAttentionMetalState,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        rows: usize,
        start_position: usize,
        scratch: &mut Vec<ScratchLease>,
    ) -> Result<()> {
        let hidden = dims.hidden;
        let concat_width = hidden
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("MTP oracle concat overflows".to_string()))?;
        for row in 0..rows {
            let row_offset = row
                .checked_mul(hidden)
                .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP oracle append row offset overflows".to_string())
                })?;
            let token_offset = row
                .checked_mul(std::mem::size_of::<u32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP oracle append token offset overflows".to_string())
                })?;
            let embed_row = state.scratch().lease(hidden, GpuElement::F32)?;
            let hidden_row = state.scratch().lease(hidden, GpuElement::F32)?;
            let embedding_norm = state.scratch().lease(hidden, GpuElement::F32)?;
            let hidden_norm = state.scratch().lease(hidden, GpuElement::F32)?;
            let concat = state.scratch().lease(concat_width, GpuElement::F32)?;
            let fc_out = state.scratch().lease(hidden, GpuElement::F32)?;
            let layer_out = state.scratch().lease(hidden, GpuElement::F32)?;
            metal.encode_embedding_from_index_buffers_with_offset(
                encoder,
                embed_tokens,
                token_indices.buffer(),
                token_offset,
                embed_row.tensor().buffer(),
                hidden,
            )?;
            metal.encode_copy_with_offsets(
                encoder,
                hidden_rows.buffer(),
                row_offset,
                hidden_row.tensor().buffer(),
                0,
                hidden,
            )?;
            metal.encode_rms_norm_rows(
                encoder,
                embed_row.tensor().buffer(),
                pre_fc_norm_embedding,
                embedding_norm.tensor().buffer(),
                1,
                hidden,
                dims.eps,
            )?;
            metal.encode_rms_norm_rows(
                encoder,
                hidden_row.tensor().buffer(),
                pre_fc_norm_hidden,
                hidden_norm.tensor().buffer(),
                1,
                hidden,
                dims.eps,
            )?;
            metal.encode_copy_with_offsets(
                encoder,
                embedding_norm.tensor().buffer(),
                0,
                concat.tensor().buffer(),
                0,
                hidden,
            )?;
            let hidden_offset = hidden
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP oracle concat offset overflows".to_string())
                })?;
            metal.encode_copy_with_offsets(
                encoder,
                hidden_norm.tensor().buffer(),
                0,
                concat.tensor().buffer(),
                hidden_offset,
                hidden,
            )?;
            let fc_dim = metal.encode_matmul_weight_buffers(
                encoder,
                concat.tensor().buffer(),
                1,
                concat_width,
                fc,
                fc_out.tensor().buffer(),
                false,
            )?;
            if fc_dim != hidden {
                return Err(InferError::Dimension(format!(
                    "MTP oracle fc yields {fc_dim}, expected {hidden}"
                )));
            }

            let mut row_dims = dims;
            row_dims.position = start_position.checked_add(row).ok_or_else(|| {
                InferError::Dimension("MTP oracle append position overflows".to_string())
            })?;
            layer.encode(
                state,
                metal,
                encoder,
                owned,
                kv,
                dense_tail_score,
                row_dims,
                fc_out.tensor().buffer(),
                layer_out.tensor().buffer(),
            )?;
            scratch.push(embed_row);
            scratch.push(hidden_row);
            scratch.push(embedding_norm);
            scratch.push(hidden_norm);
            scratch.push(concat);
            scratch.push(fc_out);
            scratch.push(layer_out);
        }
        Ok(())
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn check_mtp_append_kv_oracle(
        &self,
        mtp: &mut ResidentMtpArena,
        expected_len: usize,
    ) -> Result<()> {
        if mtp.append_oracle_len == 0 {
            return Ok(());
        }
        if mtp.append_oracle_len != expected_len {
            return Err(InferError::Dimension(format!(
                "MTP oracle KV len={} expected={expected_len}",
                mtp.append_oracle_len
            )));
        }
        let cells = expected_len
            .checked_mul(mtp.kv.kv_dim())
            .ok_or_else(|| InferError::Dimension("MTP oracle compare overflows".to_string()))?;
        let oracle = mtp.append_oracle_kv.as_ref().ok_or_else(|| {
            InferError::Config("MTP oracle KV missing for the comparison".to_string())
        })?;
        Self::compare_mtp_kv_buffer_bits("keys", mtp.kv.keys(), oracle.keys(), cells)?;
        Self::compare_mtp_kv_buffer_bits("values", mtp.kv.values(), oracle.values(), cells)?;
        stderrln!(
            "mtp_append_kv_oracle bit_equal=true rows={} cells={}",
            expected_len,
            cells
        );
        mtp.append_oracle_len = 0;
        Ok(())
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn compare_mtp_kv_buffer_bits(
        label: &str,
        actual: &GpuTensor,
        oracle: &GpuTensor,
        cells: usize,
    ) -> Result<()> {
        if actual.element() != oracle.element() {
            return Err(InferError::Dimension(format!(
                "MTP oracle {label} dtype {:?} != {:?}",
                actual.element(),
                oracle.element()
            )));
        }
        match actual.element() {
            GpuElement::F32 => {
                let left = crate::metal_backend::read_f32_buffer(actual.buffer(), cells)?;
                let right = crate::metal_backend::read_f32_buffer(oracle.buffer(), cells)?;
                for (index, (left, right)) in left.iter().zip(right.iter()).enumerate() {
                    if left.to_bits() != right.to_bits() {
                        return Err(InferError::Config(format!(
                            "MTP oracle KV {label} divergent index={index} actual={left:e} oracle={right:e}"
                        )));
                    }
                }
            }
            GpuElement::Bf16 => {
                let left = crate::metal_backend::read_u16_buffer(actual.buffer(), cells)?;
                let right = crate::metal_backend::read_u16_buffer(oracle.buffer(), cells)?;
                for (index, (left, right)) in left.iter().zip(right.iter()).enumerate() {
                    if left != right {
                        return Err(InferError::Config(format!(
                            "MTP oracle KV {label} divergent index={index} actual={left:#06x} oracle={right:#06x}"
                        )));
                    }
                }
            }
            element @ (GpuElement::U32 | GpuElement::U8) => {
                return Err(InferError::Metal(format!(
                    "MTP oracle KV {element:?} unexpected (dense only)"
                )));
            }
        }
        Ok(())
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn append_mtp_resident_history_steps(
        &self,
        cache: &mut CausalDecoderCache,
        entries: &[(Tensor, usize)],
        start_position: usize,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(());
        };
        let head_dim = self
            .config
            .head_dim
            .ok_or_else(|| InferError::Dimension("head_dim missing (resident MTP)".to_string()))?;
        let theta = self
            .config
            .rope_theta
            .ok_or_else(|| InferError::Config("rope_theta missing (resident MTP)".to_string()))?;
        let eps = self.config.rms_eps;
        let rope_dims = self.config.rope_dims.unwrap_or(head_dim);
        let q_heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let hidden = self.final_norm.data().len();
        let CausalDecoderCache { resident, .. } = cache;
        let arena = resident.as_mut().ok_or_else(|| {
            InferError::Metal("resident arena missing (resident MTP history)".to_string())
        })?;
        let mtp = arena
            .mtp
            .as_mut()
            .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
        if entries.len() > mtp.draft_indices.len() {
            return Err(InferError::Dimension(format!(
                "MTP history batch={} > resident capacity {}",
                entries.len(),
                mtp.draft_indices.len()
            )));
        }
        let mut hidden_rows = Vec::with_capacity(entries.len() * hidden);
        let mut token_ids = Vec::with_capacity(entries.len());
        for (state, token) in entries {
            let (rows, cols) = state.as_matrix()?;
            if rows != 1 || cols != hidden {
                return Err(InferError::Dimension(format!(
                    "MTP history hidden={:?}, expected [1,{hidden}]",
                    state.shape()
                )));
            }
            hidden_rows.extend_from_slice(state.as_row()?);
            token_ids.push(u32::try_from(*token).map_err(|_| {
                InferError::Dimension(format!("MTP history token out of u32 range: {token}"))
            })?);
        }
        arena.state.upload_u32(&mtp.draft_indices, &token_ids)?;
        let state_rows = arena
            .state
            .scratch()
            .lease(hidden_rows.len(), GpuElement::F32)?;
        arena.state.upload(state_rows.tensor(), &hidden_rows)?;

        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let encoder_guard = crate::metal_backend::EncoderEndGuard::new(encoder);
        let mut owned: Vec<metal::Buffer> = Vec::new();
        let mut scratch: Vec<ScratchLease> = vec![state_rows];

        for index in 0..entries.len() {
            let state_offset = index
                .checked_mul(hidden)
                .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP history state offset overflows".to_string())
                })?;
            let token_offset = index
                .checked_mul(std::mem::size_of::<u32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP history token offset overflows".to_string())
                })?;
            let position = start_position.checked_add(index).ok_or_else(|| {
                InferError::Dimension("MTP history position overflows".to_string())
            })?;
            let embedding_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let hidden_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let layer_out = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                scratch[0].tensor().buffer(),
                state_offset,
                mtp.hidden_a.buffer(),
                0,
                hidden,
            )?;
            metal.encode_embedding_from_index_buffers_with_offset(
                encoder_guard.encoder(),
                &arena.embed_tokens,
                mtp.draft_indices.buffer(),
                token_offset,
                mtp.embedding.buffer(),
                hidden,
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                mtp.embedding.buffer(),
                &mtp.pre_fc_norm_embedding,
                embedding_norm.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                mtp.hidden_a.buffer(),
                &mtp.pre_fc_norm_hidden,
                hidden_norm.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                embedding_norm.tensor().buffer(),
                0,
                mtp.concat.buffer(),
                0,
                hidden,
            )?;
            let hidden_offset = hidden
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP concat hidden offset overflows".to_string())
                })?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                hidden_norm.tensor().buffer(),
                0,
                mtp.concat.buffer(),
                hidden_offset,
                hidden,
            )?;
            let fc_dim = metal.encode_matmul_weight_buffers(
                encoder_guard.encoder(),
                mtp.concat.buffer(),
                1,
                hidden.checked_mul(2).ok_or_else(|| {
                    InferError::Dimension("MTP fc input hidden overflows".to_string())
                })?,
                &mtp.fc,
                mtp.fc_out.buffer(),
                false,
            )?;
            if fc_dim != hidden {
                return Err(InferError::Dimension(format!(
                    "MTP fc yields {fc_dim}, expected {hidden}"
                )));
            }

            let dims = FullAttnLayerDims {
                hidden,
                q_heads,
                kv_heads,
                head_dim,
                attn_scalar: self.config.query_pre_attn_scalar.unwrap_or(head_dim as f32),
                rope_dims,
                rope_frequency_dim: rope_dims,
                position,
                window_start: 0,
                eps,
                theta,
                attn_output_gate: self.config.attn_output_gate,
            };
            mtp.layer.encode(
                &arena.state,
                metal,
                encoder_guard.encoder(),
                &mut owned,
                &mut mtp.kv,
                &arena.dense_tail_score,
                dims,
                mtp.fc_out.buffer(),
                layer_out.tensor().buffer(),
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                layer_out.tensor().buffer(),
                &mtp.norm,
                mtp.hidden_b.buffer(),
                1,
                hidden,
                eps,
            )?;
            scratch.push(embedding_norm);
            scratch.push(hidden_norm);
            scratch.push(layer_out);
        }

        encoder_guard.end();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        drop(scratch);
        mtp.current_is_a = true;
        Ok(())
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn next_mtp_draft_resident(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
        position: usize,
    ) -> Result<usize> {
        match self.next_mtp_draft_resident_with(cache, token_id, position, false)? {
            MtpDraftResident::Token(token) => Ok(token),
            MtpDraftResident::Logits(_) => Err(InferError::Metal(
                "resident MTP draft: logits received, token expected".to_string(),
            )),
        }
    }

    /// Resident MTP draft whose head returns the full logits row (read
    /// on the CPU) instead of the GPU argmax: lossless sampling at T>0
    /// needs the draft distribution.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn next_mtp_draft_resident_logits(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
        position: usize,
    ) -> Result<Vec<f32>> {
        match self.next_mtp_draft_resident_with(cache, token_id, position, true)? {
            MtpDraftResident::Logits(logits) => Ok(logits),
            MtpDraftResident::Token(_) => Err(InferError::Metal(
                "resident MTP draft: token received, logits expected".to_string(),
            )),
        }
    }

    #[cfg(gpu_metal)]
    fn next_mtp_draft_resident_with(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
        position: usize,
        readback_logits: bool,
    ) -> Result<MtpDraftResident> {
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Err(InferError::Metal(
                "Metal executor missing for resident MTP".to_string(),
            ));
        };
        let head_dim = self
            .config
            .head_dim
            .ok_or_else(|| InferError::Dimension("head_dim missing (resident MTP)".to_string()))?;
        let theta = self
            .config
            .rope_theta
            .ok_or_else(|| InferError::Config("rope_theta missing (resident MTP)".to_string()))?;
        let eps = self.config.rms_eps;
        let rope_dims = self.config.rope_dims.unwrap_or(head_dim);
        let q_heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let hidden = self.final_norm.data().len();
        let token_u32 = u32::try_from(token_id).map_err(|_| {
            InferError::Dimension(format!("MTP token out of u32 range: {token_id}"))
        })?;

        let CausalDecoderCache { resident, .. } = cache;
        let arena = resident.as_mut().ok_or_else(|| {
            InferError::Metal("resident arena missing (resident MTP)".to_string())
        })?;
        let mtp = arena
            .mtp
            .as_mut()
            .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;

        arena.state.upload_u32(&mtp.index, &[token_u32])?;
        let (input_hidden, output_hidden) = if mtp.current_is_a {
            (mtp.hidden_a.buffer(), mtp.hidden_b.buffer())
        } else {
            (mtp.hidden_b.buffer(), mtp.hidden_a.buffer())
        };
        let embedding_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        let hidden_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        let layer_out = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let mut owned: Vec<metal::Buffer> = Vec::new();

        metal.encode_embedding_from_index_buffers(
            encoder,
            &arena.embed_tokens,
            mtp.index.buffer(),
            mtp.embedding.buffer(),
            hidden,
        )?;
        metal.encode_rms_norm_rows(
            encoder,
            mtp.embedding.buffer(),
            &mtp.pre_fc_norm_embedding,
            embedding_norm.tensor().buffer(),
            1,
            hidden,
            eps,
        )?;
        metal.encode_rms_norm_rows(
            encoder,
            input_hidden,
            &mtp.pre_fc_norm_hidden,
            hidden_norm.tensor().buffer(),
            1,
            hidden,
            eps,
        )?;
        metal.encode_copy_with_offsets(
            encoder,
            embedding_norm.tensor().buffer(),
            0,
            mtp.concat.buffer(),
            0,
            hidden,
        )?;
        let hidden_offset = hidden
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| InferError::Metal("MTP concat hidden offset overflows".to_string()))?;
        metal.encode_copy_with_offsets(
            encoder,
            hidden_norm.tensor().buffer(),
            0,
            mtp.concat.buffer(),
            hidden_offset,
            hidden,
        )?;
        let fc_dim = metal.encode_matmul_weight_buffers(
            encoder,
            mtp.concat.buffer(),
            1,
            hidden.checked_mul(2).ok_or_else(|| {
                InferError::Dimension("MTP fc input hidden overflows".to_string())
            })?,
            &mtp.fc,
            mtp.fc_out.buffer(),
            false,
        )?;
        if fc_dim != hidden {
            return Err(InferError::Dimension(format!(
                "MTP fc yields {fc_dim}, expected {hidden}"
            )));
        }

        let dims = FullAttnLayerDims {
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            attn_scalar: self.config.query_pre_attn_scalar.unwrap_or(head_dim as f32),
            rope_dims,
            rope_frequency_dim: rope_dims,
            position,
            window_start: 0,
            eps,
            theta,
            attn_output_gate: self.config.attn_output_gate,
        };
        mtp.layer.encode(
            &arena.state,
            metal,
            encoder,
            &mut owned,
            &mut mtp.kv,
            &arena.dense_tail_score,
            dims,
            mtp.fc_out.buffer(),
            layer_out.tensor().buffer(),
        )?;
        metal.encode_rms_norm_rows(
            encoder,
            layer_out.tensor().buffer(),
            &mtp.norm,
            output_hidden,
            1,
            hidden,
            eps,
        )?;
        let logits_readback = if readback_logits {
            let lease = arena.state.scratch().lease(
                metal.linear_weight_out_dim(&mtp.draft_lm_head),
                GpuElement::F32,
            )?;
            let len = metal.encode_lm_head_logits_readback_buffers(
                encoder,
                output_hidden,
                &mtp.draft_lm_head,
                hidden,
                lease.tensor().buffer(),
            )?;
            Some((lease, len))
        } else {
            metal.encode_lm_head_argmax_buffers(
                encoder,
                &mut owned,
                output_hidden,
                &mtp.draft_lm_head,
                mtp.index.buffer(),
                hidden,
            )?;
            None
        };
        encoder.end_encoding();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        mtp.current_is_a = !mtp.current_is_a;

        if let Some((lease, len)) = logits_readback {
            return Ok(MtpDraftResident::Logits(
                crate::metal_backend::read_f32_buffer(lease.tensor().buffer(), len)?,
            ));
        }
        let raw = crate::metal_backend::read_u32_buffer(mtp.index.buffer(), 1)?
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("resident MTP without index".to_string()))?;
        usize::try_from(raw)
            .map(MtpDraftResident::Token)
            .map_err(|_| InferError::Metal(format!("MTP index too large: {raw}")))
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn next_mtp_drafts_resident(
        &self,
        cache: &mut CausalDecoderCache,
        first_token_id: usize,
        max_draft_tokens: usize,
        position_offset: usize,
    ) -> Result<Option<Vec<usize>>> {
        if max_draft_tokens == 0 {
            return Ok(Some(Vec::new()));
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(None);
        };
        let head_dim = self
            .config
            .head_dim
            .ok_or_else(|| InferError::Dimension("head_dim missing (resident MTP)".to_string()))?;
        let theta = self
            .config
            .rope_theta
            .ok_or_else(|| InferError::Config("rope_theta missing (resident MTP)".to_string()))?;
        let eps = self.config.rms_eps;
        let rope_dims = self.config.rope_dims.unwrap_or(head_dim);
        let q_heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let hidden = self.final_norm.data().len();
        let token_u32 = u32::try_from(first_token_id).map_err(|_| {
            InferError::Dimension(format!("MTP token out of u32 range: {first_token_id}"))
        })?;

        let CausalDecoderCache { resident, .. } = cache;
        let arena = resident.as_mut().ok_or_else(|| {
            InferError::Metal("resident arena missing (resident MTP)".to_string())
        })?;
        let mtp = arena
            .mtp
            .as_mut()
            .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
        if max_draft_tokens > mtp.draft_indices.len() {
            return Err(InferError::Dimension(format!(
                "MTP draft max={max_draft_tokens} > resident capacity {}",
                mtp.draft_indices.len()
            )));
        }

        arena.state.upload_u32(&mtp.index, &[token_u32])?;
        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let encoder_guard = crate::metal_backend::EncoderEndGuard::new(encoder);
        let mut owned: Vec<metal::Buffer> = Vec::new();
        let mut scratch: Vec<ScratchLease> = Vec::new();
        let mut current_is_a = mtp.current_is_a;

        for position in 0..max_draft_tokens {
            let (input_hidden, output_hidden) = if current_is_a {
                (mtp.hidden_a.buffer(), mtp.hidden_b.buffer())
            } else {
                (mtp.hidden_b.buffer(), mtp.hidden_a.buffer())
            };
            let (index_buffer, index_offset) = if position == 0 {
                (mtp.index.buffer(), 0)
            } else {
                let offset = position
                    .checked_sub(1)
                    .and_then(|value| value.checked_mul(std::mem::size_of::<u32>()))
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        InferError::Metal("MTP draft input index offset overflows".to_string())
                    })?;
                (mtp.draft_indices.buffer(), offset)
            };
            let output_index_offset = position
                .checked_mul(std::mem::size_of::<u32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP draft output index offset overflows".to_string())
                })?;
            let embedding_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let hidden_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let layer_out = arena.state.scratch().lease(hidden, GpuElement::F32)?;

            metal.encode_embedding_from_index_buffers_with_offset(
                encoder_guard.encoder(),
                &arena.embed_tokens,
                index_buffer,
                index_offset,
                mtp.embedding.buffer(),
                hidden,
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                mtp.embedding.buffer(),
                &mtp.pre_fc_norm_embedding,
                embedding_norm.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                input_hidden,
                &mtp.pre_fc_norm_hidden,
                hidden_norm.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                embedding_norm.tensor().buffer(),
                0,
                mtp.concat.buffer(),
                0,
                hidden,
            )?;
            let hidden_offset = hidden
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP concat hidden offset overflows".to_string())
                })?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                hidden_norm.tensor().buffer(),
                0,
                mtp.concat.buffer(),
                hidden_offset,
                hidden,
            )?;
            let fc_dim = metal.encode_matmul_weight_buffers(
                encoder_guard.encoder(),
                mtp.concat.buffer(),
                1,
                hidden.checked_mul(2).ok_or_else(|| {
                    InferError::Dimension("MTP fc input hidden overflows".to_string())
                })?,
                &mtp.fc,
                mtp.fc_out.buffer(),
                false,
            )?;
            if fc_dim != hidden {
                return Err(InferError::Dimension(format!(
                    "MTP fc yields {fc_dim}, expected {hidden}"
                )));
            }

            let dims = FullAttnLayerDims {
                hidden,
                q_heads,
                kv_heads,
                head_dim,
                attn_scalar: self.config.query_pre_attn_scalar.unwrap_or(head_dim as f32),
                rope_dims,
                rope_frequency_dim: rope_dims,
                position: position_offset.checked_add(position).ok_or_else(|| {
                    InferError::Dimension("resident MTP position overflows".to_string())
                })?,
                window_start: 0,
                eps,
                theta,
                attn_output_gate: self.config.attn_output_gate,
            };
            mtp.layer.encode(
                &arena.state,
                metal,
                encoder_guard.encoder(),
                &mut owned,
                &mut mtp.kv,
                &arena.dense_tail_score,
                dims,
                mtp.fc_out.buffer(),
                layer_out.tensor().buffer(),
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                layer_out.tensor().buffer(),
                &mtp.norm,
                output_hidden,
                1,
                hidden,
                eps,
            )?;
            metal.encode_lm_head_argmax_buffers_with_index_offset(
                encoder_guard.encoder(),
                &mut owned,
                output_hidden,
                &mtp.draft_lm_head,
                mtp.draft_indices.buffer(),
                0,
                output_index_offset,
                hidden,
            )?;
            current_is_a = !current_is_a;
            scratch.push(embedding_norm);
            scratch.push(hidden_norm);
            scratch.push(layer_out);
        }

        encoder_guard.end();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        drop(scratch);
        mtp.current_is_a = current_is_a;
        let raw =
            crate::metal_backend::read_u32_buffer(mtp.draft_indices.buffer(), max_draft_tokens)?;
        raw.into_iter()
            .map(|index| {
                usize::try_from(index)
                    .map_err(|_| InferError::Metal(format!("MTP index too large: {index}")))
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "MTP cycle: cache, state, history, stop and callback after submission, all explicit"
    )]
    pub(in crate::decoder) fn next_mtp_spec_one_resident(
        &self,
        cache: &mut CausalDecoderCache,
        final_state: &MtpFinalState,
        primary: usize,
        history_len: usize,
        stop_token_ids: &[usize],
        retain_hidden: bool,
        after_submit: Option<&mut dyn FnMut() -> bool>,
    ) -> Result<Option<ResidentMtpSpecOneOutput>> {
        if cache.vision_positions.is_some() {
            return Ok(None);
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(None);
        };
        // Fused cycle: greedy only (zero temperature).
        let _greedy_guard = crate::metal_backend::install_verify_greedy_scope(true);
        let head_dim = self
            .config
            .head_dim
            .ok_or_else(|| InferError::Dimension("head_dim missing (resident MTP)".to_string()))?;
        let theta = self
            .config
            .rope_theta
            .ok_or_else(|| InferError::Config("rope_theta missing (resident MTP)".to_string()))?;
        let eps = self.config.rms_eps;
        let rope_dims = self.config.rope_dims.unwrap_or(head_dim);
        let q_heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let hidden = self.final_norm.data().len();
        // Fresh is opt-in: self-only MTP cache (position 0, emptied per step),
        // without the preparatory draft#2. It changes the proposals, not the AR oracle.
        // The default stays the committed history.
        let fresh = crate::decoder::flags::mtp_fresh_cache_enabled();
        let mtp_history = if fresh { 0 } else { history_len };
        let primary_u32 = u32::try_from(primary)
            .map_err(|_| InferError::Dimension(format!("MTP token out of u32 range: {primary}")))?;
        let linear_dims = self.mtp_linear_dims(hidden)?;

        let CausalDecoderCache {
            layers,
            position: cache_position,
            resident,
            ..
        } = cache;
        let Some(arena) = resident.as_mut() else {
            return Ok(None);
        };
        // Dense trunk, or MoE under `MOE_VERIFY_ROWS` and `PREFILL_MOE_ROWS`:
        // same contract as the general row verifier.
        if !self.resident_layer_batch_supported(arena) {
            return Ok(None);
        }
        let Some(mtp) = arena.mtp.as_mut() else {
            return Ok(None);
        };
        match final_state {
            MtpFinalState::Cpu(state) => {
                let (rows, state_hidden) = state.as_matrix()?;
                if rows != 1 || state_hidden != hidden {
                    return Err(InferError::Dimension(format!(
                        "MTP fused final_state=[{rows},{state_hidden}], expected [1,{hidden}]"
                    )));
                }
                arena.state.upload(&mtp.hidden_a, state.as_row()?)?;
                #[cfg(test)]
                MTP_D1_HIDDEN_TRANSFERS.with(|counts| {
                    let (reads, uploads) = counts.get();
                    counts.set((reads, uploads + 1));
                });
            }
            MtpFinalState::ResidentRow { .. } => final_state.validate_resident(hidden)?,
            MtpFinalState::Resident(lease) => {
                #[cfg(feature = "devtools")]
                crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::Hidden);
                if lease.tensor().len() != hidden || lease.tensor().element() != GpuElement::F32 {
                    return Err(InferError::Dimension(
                        "resident MTP state incompatible".into(),
                    ));
                }
            }
        }
        arena.state.upload_u32(&mtp.index, &[primary_u32])?;
        mtp.kv.truncate(mtp_history)?;
        mtp.current_is_a = true;

        // GPU embedding: verify row 0 gathered from `mtp.index` in the CB.
        // `arena.hidden_a` is read by no consumer without a prior
        // rewrite: ON does not fill it. OFF: historical CPU path unchanged.
        let gpu_embedding = crate::runtime_flags::mtp_gpu_embedding_enabled();
        let embed = if gpu_embedding {
            None
        } else {
            let embed = self.embed_scaled(&[primary])?;
            let (_, embed_hidden) = embed.as_matrix()?;
            if embed_hidden != hidden {
                return Err(InferError::Dimension(format!(
                    "embedding hidden={embed_hidden}, expected {hidden}"
                )));
            }
            arena.state.upload(&arena.hidden_a, embed.data())?;
            Some(embed)
        };
        let embed_scale = self.config.embed_scale.unwrap_or(1.0);
        let embed_bf16 = self.config.is_qwen && qwen_embed_bf16_enabled();

        let linear_captures = if linear_dims.is_some() {
            let capture_rows = 1usize;
            let linear_states = layers
                .iter()
                .map(|layer| layer.linear.metal_state())
                .collect::<Vec<_>>();
            Some(metal.lease_linear_attn_state_captures(
                arena.state.scratch(),
                &linear_states,
                capture_rows,
                false,
            )?)
        } else {
            None
        };
        // Verify leases taken BEFORE encoding the head: a slot freed by the
        // MTP layer would still be written by the GPU of this same command buffer, and
        // the CPU upload of row 0 below would be overwritten (35B: verify of
        // 2 × 2048 = q_dim, same size class as the head scratch).
        let verify_rows = 2usize;
        let verify_elements = verify_rows
            .checked_mul(hidden)
            .ok_or_else(|| InferError::Dimension("MTP verify rows overflows".to_string()))?;
        let verify_a = arena
            .state
            .scratch()
            .lease(verify_elements, GpuElement::F32)?;
        let verify_b = arena
            .state
            .scratch()
            .lease(verify_elements, GpuElement::F32)?;
        let draft_embed = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        if let Some(embed) = &embed {
            arena.state.upload(verify_a.tensor(), embed.data())?;
        }
        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let encoder_guard = crate::metal_backend::EncoderEndGuard::new(encoder);
        let mut owned: Vec<metal::Buffer> = Vec::new();
        let mut scratch: Vec<ScratchLease> = Vec::new();

        {
            let mtp = arena
                .mtp
                .as_mut()
                .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
            let embedding_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let hidden_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let layer_out = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            if matches!(final_state, MtpFinalState::ResidentRow { .. }) {
                final_state.encode_resident_copy(
                    metal,
                    encoder_guard.encoder(),
                    mtp.hidden_a.buffer(),
                    hidden,
                )?;
            }
            metal.encode_embedding_from_index_buffers(
                encoder_guard.encoder(),
                &arena.embed_tokens,
                mtp.index.buffer(),
                mtp.embedding.buffer(),
                hidden,
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                mtp.embedding.buffer(),
                &mtp.pre_fc_norm_embedding,
                embedding_norm.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                match final_state {
                    MtpFinalState::Cpu(_) | MtpFinalState::ResidentRow { .. } => {
                        mtp.hidden_a.buffer()
                    }
                    MtpFinalState::Resident(lease) => lease.tensor().buffer(),
                },
                &mtp.pre_fc_norm_hidden,
                hidden_norm.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                embedding_norm.tensor().buffer(),
                0,
                mtp.concat.buffer(),
                0,
                hidden,
            )?;
            let hidden_offset = hidden
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP concat hidden offset overflows".to_string())
                })?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                hidden_norm.tensor().buffer(),
                0,
                mtp.concat.buffer(),
                hidden_offset,
                hidden,
            )?;
            let fc_dim = metal.encode_matmul_weight_buffers(
                encoder_guard.encoder(),
                mtp.concat.buffer(),
                1,
                hidden.checked_mul(2).ok_or_else(|| {
                    InferError::Dimension("MTP fc input hidden overflows".to_string())
                })?,
                &mtp.fc,
                mtp.fc_out.buffer(),
                false,
            )?;
            if fc_dim != hidden {
                return Err(InferError::Dimension(format!(
                    "MTP fc yields {fc_dim}, expected {hidden}"
                )));
            }

            let dims = FullAttnLayerDims {
                hidden,
                q_heads,
                kv_heads,
                head_dim,
                attn_scalar: self.config.query_pre_attn_scalar.unwrap_or(head_dim as f32),
                rope_dims,
                rope_frequency_dim: rope_dims,
                position: mtp_history,
                window_start: 0,
                eps,
                theta,
                attn_output_gate: self.config.attn_output_gate,
            };
            mtp.layer.encode(
                &arena.state,
                metal,
                encoder_guard.encoder(),
                &mut owned,
                &mut mtp.kv,
                &arena.dense_tail_score,
                dims,
                mtp.fc_out.buffer(),
                layer_out.tensor().buffer(),
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                layer_out.tensor().buffer(),
                &mtp.norm,
                mtp.hidden_b.buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_lm_head_argmax_buffers_with_index_offset(
                encoder_guard.encoder(),
                &mut owned,
                mtp.hidden_b.buffer(),
                &mtp.draft_lm_head,
                mtp.draft_indices.buffer(),
                0,
                0,
                hidden,
            )?;
            scratch.push(embedding_norm);
            scratch.push(hidden_norm);
            scratch.push(layer_out);
        }

        {
            let mtp = arena
                .mtp
                .as_ref()
                .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
            if gpu_embedding {
                // Verify row 0 = embedding scaled for the primary token.
                metal.encode_embedding_from_index_buffers_scaled(
                    encoder_guard.encoder(),
                    &arena.embed_tokens,
                    mtp.index.buffer(),
                    verify_a.tensor().buffer(),
                    hidden,
                    embed_scale,
                    embed_bf16,
                )?;
                #[cfg(feature = "devtools")]
                crate::runtime_flags::pairwise::mark(
                    crate::runtime_flags::pairwise::Hit::Embedding,
                );
            }
            // Same gather as AR (Qwen scale and bf16 recast): the
            // draft row must be the exact embedding that decode would have read, otherwise the
            // bonus and the KV of this position drift (35B, u4 embedding).
            metal.encode_embedding_from_index_buffers_scaled(
                encoder_guard.encoder(),
                &arena.embed_tokens,
                mtp.draft_indices.buffer(),
                draft_embed.tensor().buffer(),
                hidden,
                embed_scale,
                embed_bf16,
            )?;
        }
        let draft_row_offset = hidden
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| InferError::Metal("verify draft row offset overflows".to_string()))?;
        metal.encode_copy_with_offsets(
            encoder_guard.encoder(),
            draft_embed.tensor().buffer(),
            0,
            verify_a.tensor().buffer(),
            draft_row_offset,
            hidden,
        )?;

        let mut current = verify_a.tensor().buffer();
        let mut other = verify_b.tensor().buffer();
        let target_position = *cache_position;
        for (index, layer) in self.layers.iter().enumerate() {
            let layer_cache = &mut layers[index];
            if self.plan.layers[index].resident_full {
                let dims = self.plan.layers[index]
                    .resident
                    .resident_windowed_full_attn_layer_dims(hidden, target_position, eps, theta)?;
                self.encode_resident_full_any_layer_rows(
                    metal,
                    arena,
                    layer_cache,
                    layer,
                    index,
                    encoder_guard.encoder(),
                    &mut owned,
                    dims,
                    verify_rows,
                    current,
                    other,
                )?;
            } else {
                let Some((la_spec, res_dims)) = linear_dims else {
                    return Err(InferError::Config(
                        "resident linear-attn dims missing".to_string(),
                    ));
                };
                let captures = linear_captures
                    .as_ref()
                    .and_then(|(captures, _)| captures.get(index))
                    .and_then(|captures| captures.as_ref())
                    .map(Vec::as_slice);
                self.encode_resident_linear_any_layer_rows(
                    metal,
                    arena,
                    layer_cache,
                    layer,
                    index,
                    encoder_guard.encoder(),
                    &mut owned,
                    la_spec,
                    res_dims,
                    verify_rows,
                    hidden,
                    eps,
                    current,
                    other,
                    captures,
                )?;
            }
            std::mem::swap(&mut current, &mut other);
        }

        let verify_final = arena
            .state
            .scratch()
            .lease(verify_elements, GpuElement::F32)?;
        let target_final = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        let bonus_final = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        let target_indices = arena.state.scratch().lease(verify_rows, GpuElement::U32)?;
        metal.encode_rms_norm_rows(
            encoder_guard.encoder(),
            current,
            &arena.final_norm,
            verify_final.tensor().buffer(),
            verify_rows,
            hidden,
            eps,
        )?;
        metal.encode_copy_with_offsets(
            encoder_guard.encoder(),
            verify_final.tensor().buffer(),
            0,
            target_final.tensor().buffer(),
            0,
            hidden,
        )?;
        metal.encode_copy_with_offsets(
            encoder_guard.encoder(),
            verify_final.tensor().buffer(),
            draft_row_offset,
            bonus_final.tensor().buffer(),
            0,
            hidden,
        )?;
        metal.encode_lm_head_argmax_two_rows_buffers(
            encoder_guard.encoder(),
            verify_final.tensor().buffer(),
            &arena.lm_head,
            target_indices.tensor().buffer(),
            0,
            0,
            hidden,
        )?;

        if !fresh {
            let mtp = arena
                .mtp
                .as_mut()
                .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
            let embedding_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let hidden_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let layer_out = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            metal.encode_embedding_from_index_buffers(
                encoder_guard.encoder(),
                &arena.embed_tokens,
                target_indices.tensor().buffer(),
                mtp.embedding.buffer(),
                hidden,
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                mtp.embedding.buffer(),
                &mtp.pre_fc_norm_embedding,
                embedding_norm.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                target_final.tensor().buffer(),
                &mtp.pre_fc_norm_hidden,
                hidden_norm.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                embedding_norm.tensor().buffer(),
                0,
                mtp.concat.buffer(),
                0,
                hidden,
            )?;
            let hidden_offset = hidden
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("MTP concat hidden offset overflows".to_string())
                })?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                hidden_norm.tensor().buffer(),
                0,
                mtp.concat.buffer(),
                hidden_offset,
                hidden,
            )?;
            let fc_dim = metal.encode_matmul_weight_buffers(
                encoder_guard.encoder(),
                mtp.concat.buffer(),
                1,
                hidden.checked_mul(2).ok_or_else(|| {
                    InferError::Dimension("MTP fc input hidden overflows".to_string())
                })?,
                &mtp.fc,
                mtp.fc_out.buffer(),
                false,
            )?;
            if fc_dim != hidden {
                return Err(InferError::Dimension(format!(
                    "MTP fc yields {fc_dim}, expected {hidden}"
                )));
            }

            let dims = FullAttnLayerDims {
                hidden,
                q_heads,
                kv_heads,
                head_dim,
                attn_scalar: self.config.query_pre_attn_scalar.unwrap_or(head_dim as f32),
                rope_dims,
                rope_frequency_dim: rope_dims,
                position: history_len.checked_add(1).ok_or_else(|| {
                    InferError::Dimension("MTP append position overflows".to_string())
                })?,
                window_start: 0,
                eps,
                theta,
                attn_output_gate: self.config.attn_output_gate,
            };
            mtp.layer.encode(
                &arena.state,
                metal,
                encoder_guard.encoder(),
                &mut owned,
                &mut mtp.kv,
                &arena.dense_tail_score,
                dims,
                mtp.fc_out.buffer(),
                layer_out.tensor().buffer(),
            )?;
            metal.encode_rms_norm_rows(
                encoder_guard.encoder(),
                layer_out.tensor().buffer(),
                &mtp.norm,
                mtp.hidden_a.buffer(),
                1,
                hidden,
                eps,
            )?;
            scratch.push(embedding_norm);
            scratch.push(hidden_norm);
            scratch.push(layer_out);
            mtp.current_is_a = true;
        }

        scratch.push(verify_a);
        scratch.push(verify_b);
        scratch.push(draft_embed);
        scratch.push(verify_final);

        encoder_guard.end();
        let timer = arena.state.gpu_timer();
        let started = timer.map(|_| std::time::Instant::now());
        let keep_going = if let Some(work) = after_submit {
            crate::metal_backend::commit_and_wait_with(command_buffer, work)?
        } else {
            crate::metal_backend::commit_and_wait(command_buffer)?;
            true
        };
        if let (Some(timer), Some(started)) = (timer, started) {
            timer.record_mtp_cycle(1, started.elapsed().as_nanos());
        }
        if !keep_going {
            return Ok(None);
        }
        let draft_raw = {
            let arena = resident.as_ref().ok_or_else(|| {
                InferError::Metal("resident arena missing after fused MTP".to_string())
            })?;
            crate::metal_backend::read_u32_buffer(
                arena
                    .mtp
                    .as_ref()
                    .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?
                    .draft_indices
                    .buffer(),
                1,
            )?
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("MTP fused without draft".to_string()))?
        };
        let mut target_rows =
            crate::metal_backend::read_u32_buffer(target_indices.tensor().buffer(), verify_rows)?
                .into_iter();
        let target_raw = target_rows
            .next()
            .ok_or_else(|| InferError::Metal("MTP fused without target".to_string()))?;
        let bonus_raw = target_rows
            .next()
            .ok_or_else(|| InferError::Metal("MTP fused without bonus".to_string()))?;
        // O2 oracle: rows of the fused D1 cycle (`verify_final`, last lease).
        #[cfg(all(test, feature = "devtools"))]
        if super::verify::verify_recorder_active() {
            if let Some(verify_final) = scratch.last() {
                let states = crate::metal_backend::read_f32_buffer(
                    verify_final.tensor().buffer(),
                    verify_rows * hidden,
                )?;
                super::verify::record_verify(
                    target_position,
                    &[primary, draft_raw as usize],
                    None,
                    &states,
                    true,
                    false,
                );
            }
        }
        // The wait above covers the writes of both states. In resident mode,
        // their leases survive the return and prevent any reuse of the scratch.
        let state = MtpFinalState::from_lease(target_final, retain_hidden)?;
        let bonus_state = MtpFinalState::from_lease(bonus_final, retain_hidden)?;
        drop(scratch);
        drop(target_indices);
        let draft = usize::try_from(draft_raw)
            .map_err(|_| InferError::Metal(format!("MTP draft too large: {draft_raw}")))?;
        let target = usize::try_from(target_raw)
            .map_err(|_| InferError::Metal(format!("MTP target too large: {target_raw}")))?;
        let bonus = usize::try_from(bonus_raw)
            .map_err(|_| InferError::Metal(format!("MTP bonus too large: {bonus_raw}")))?;
        let keep_bonus = draft == target && !stop_token_ids.contains(&target);
        if keep_bonus {
            *cache_position = target_position.checked_add(verify_rows).ok_or_else(|| {
                InferError::Dimension("MTP batch verify position overflows".to_string())
            })?;
        } else {
            let committed_position = target_position.checked_add(1).ok_or_else(|| {
                InferError::Dimension("MTP batch rollback position overflows".to_string())
            })?;
            *cache_position = committed_position;
            for layer in layers.iter_mut() {
                if let Some(full) = layer.full.as_mut() {
                    full.truncate(committed_position)?;
                }
            }
            if let Some(linear_captures) = linear_captures.as_ref() {
                let captured = layers
                    .iter()
                    .zip(linear_captures.0.iter())
                    .filter_map(|(layer, captures)| {
                        Some((layer.linear.metal_state()?, captures.as_deref()?))
                    })
                    .collect::<Vec<_>>();
                metal.restore_linear_attn_captures(&captured, 0)?;
            }
            if let Some(arena) = resident.as_mut() {
                if let Some(mtp) = arena.mtp.as_mut() {
                    mtp.kv.truncate(mtp_history.checked_add(1).ok_or_else(|| {
                        InferError::Dimension("MTP history size overflows".to_string())
                    })?)?;
                }
            }
        }
        let bonus = keep_bonus.then_some((bonus, bonus_state));
        Ok(Some((draft, target, state, bonus)))
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "MTP cycle: cache, state, history, stop and callback after submission, all explicit"
    )]
    pub(in crate::decoder) fn next_mtp_spec_two_resident(
        &self,
        cache: &mut CausalDecoderCache,
        final_state: &MtpFinalState,
        primary: usize,
        history_len: usize,
        stop_token_ids: &[usize],
        retain_hidden: bool,
        after_submit: Option<&mut dyn FnMut() -> bool>,
    ) -> Result<Option<ResidentMtpSpecTwoOutput>> {
        #[cfg(feature = "devtools")]
        let mut tour = TourTrace::start();
        if cache.vision_positions.is_some() {
            return Ok(None);
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(None);
        };
        // Fused cycle: greedy only (zero temperature).
        let _greedy_guard = crate::metal_backend::install_verify_greedy_scope(true);
        let head_dim = self
            .config
            .head_dim
            .ok_or_else(|| InferError::Dimension("head_dim missing (resident MTP)".to_string()))?;
        let theta = self
            .config
            .rope_theta
            .ok_or_else(|| InferError::Config("rope_theta missing (resident MTP)".to_string()))?;
        let eps = self.config.rms_eps;
        let rope_dims = self.config.rope_dims.unwrap_or(head_dim);
        let q_heads = self.config.num_attention_heads;
        let kv_heads = self.config.num_key_value_heads;
        let hidden = self.final_norm.data().len();
        let primary_u32 = u32::try_from(primary)
            .map_err(|_| InferError::Dimension(format!("MTP token out of u32 range: {primary}")))?;
        let linear_dims = self.mtp_linear_dims(hidden)?;

        let CausalDecoderCache {
            layers,
            position: cache_position,
            resident,
            ..
        } = cache;
        let Some(arena) = resident.as_mut() else {
            return Ok(None);
        };
        // Dense trunk, or MoE under `MOE_VERIFY_ROWS` and `PREFILL_MOE_ROWS`:
        // same contract as the general row verifier.
        if !self.resident_layer_batch_supported(arena) {
            return Ok(None);
        }
        let Some(mtp) = arena.mtp.as_mut() else {
            return Ok(None);
        };
        if mtp.draft_indices.len() < 2 {
            return Ok(None);
        }
        if let MtpFinalState::Cpu(state) = final_state {
            let (rows, state_hidden) = state.as_matrix()?;
            if rows != 1 || state_hidden != hidden {
                return Err(InferError::Dimension(format!(
                    "MTP fused D2 final_state=[{rows},{state_hidden}], expected [1,{hidden}]"
                )));
            }
            arena.state.upload(&mtp.hidden_a, state.as_row()?)?;
        } else {
            final_state.validate_resident(hidden)?;
        }
        arena.state.upload_u32(&mtp.index, &[primary_u32])?;
        let verify_rows = 3usize;
        let verify_elements = verify_rows
            .checked_mul(hidden)
            .ok_or_else(|| InferError::Dimension("MTP verify rows overflows".to_string()))?;
        let linear_captures = if linear_dims.is_some() {
            let capture_rows = verify_rows.saturating_sub(1);
            let linear_states = layers
                .iter()
                .map(|layer| layer.linear.metal_state())
                .collect::<Vec<_>>();
            Some(metal.lease_linear_attn_state_captures(
                arena.state.scratch(),
                &linear_states,
                capture_rows,
                false,
            )?)
        } else {
            None
        };
        // Verify leases taken before the head: the CPU upload of row 0 must
        // not land in a slot that the MTP layer still writes (see D1).
        let verify_a = arena
            .state
            .scratch()
            .lease(verify_elements, GpuElement::F32)?;
        let verify_b = arena
            .state
            .scratch()
            .lease(verify_elements, GpuElement::F32)?;
        let queue = arena.state.queue();
        let mut command_buffer = queue.new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let mut encoder_guard = crate::metal_backend::EncoderEndGuard::new(encoder);
        // GPU counters: the cycle is cut into command buffers timed on the CPU
        // (append, head, each verification layer, tail), GPU state unchanged.
        let timer = arena.state.gpu_timer();
        let mut segments = crate::decode_resident::MtpD2Segments::default();
        let mut owned: Vec<metal::Buffer> = Vec::new();
        let mut scratch: Vec<ScratchLease> = Vec::new();

        let append_dims = FullAttnLayerDims {
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            attn_scalar: self.config.query_pre_attn_scalar.unwrap_or(head_dim as f32),
            rope_dims,
            rope_frequency_dim: rope_dims,
            position: 0,
            window_start: 0,
            eps,
            theta,
            attn_output_gate: self.config.attn_output_gate,
        };
        {
            let mtp = arena
                .mtp
                .as_mut()
                .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
            self.encode_mtp_pending_append_rows(
                metal,
                &arena.state,
                &arena.embed_tokens,
                &arena.dense_tail_score,
                mtp,
                encoder_guard.encoder(),
                &mut owned,
                append_dims,
                history_len,
                &mut scratch,
            )?;
        }
        if timer.is_some() {
            let (wall, _gpu) = cut_fused_segment(queue, &mut command_buffer, &mut encoder_guard)?;
            segments.append_ns += wall;
            #[cfg(feature = "devtools")]
            tour.segment(0, _gpu);
        }

        {
            let mtp = arena
                .mtp
                .as_mut()
                .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
            mtp.current_is_a = true;
        }

        {
            let mtp = arena
                .mtp
                .as_mut()
                .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
            // The deferred append precedes the copy: it can reuse the MTP buffers.
            // The previous verify lease keeps the chosen row intact.
            final_state.encode_resident_copy(
                metal,
                encoder_guard.encoder(),
                mtp.hidden_a.buffer(),
                hidden,
            )?;
            let mut current_is_a = true;
            for draft_pos in 0..2usize {
                let (input_hidden, output_hidden) = if current_is_a {
                    (mtp.hidden_a.buffer(), mtp.hidden_b.buffer())
                } else {
                    (mtp.hidden_b.buffer(), mtp.hidden_a.buffer())
                };
                let (index_buffer, index_offset) = if draft_pos == 0 {
                    (mtp.index.buffer(), 0)
                } else {
                    (mtp.draft_indices.buffer(), 0)
                };
                let output_index_offset = draft_pos
                    .checked_mul(std::mem::size_of::<u32>())
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        InferError::Metal("MTP draft output index offset overflows".to_string())
                    })?;
                let embedding_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
                let hidden_norm = arena.state.scratch().lease(hidden, GpuElement::F32)?;
                let layer_out = arena.state.scratch().lease(hidden, GpuElement::F32)?;
                metal.encode_embedding_from_index_buffers_with_offset(
                    encoder_guard.encoder(),
                    &arena.embed_tokens,
                    index_buffer,
                    index_offset,
                    mtp.embedding.buffer(),
                    hidden,
                )?;
                metal.encode_rms_norm_rows(
                    encoder_guard.encoder(),
                    mtp.embedding.buffer(),
                    &mtp.pre_fc_norm_embedding,
                    embedding_norm.tensor().buffer(),
                    1,
                    hidden,
                    eps,
                )?;
                metal.encode_rms_norm_rows(
                    encoder_guard.encoder(),
                    input_hidden,
                    &mtp.pre_fc_norm_hidden,
                    hidden_norm.tensor().buffer(),
                    1,
                    hidden,
                    eps,
                )?;
                metal.encode_copy_with_offsets(
                    encoder_guard.encoder(),
                    embedding_norm.tensor().buffer(),
                    0,
                    mtp.concat.buffer(),
                    0,
                    hidden,
                )?;
                let hidden_offset = hidden
                    .checked_mul(std::mem::size_of::<f32>())
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        InferError::Metal("MTP concat hidden offset overflows".to_string())
                    })?;
                metal.encode_copy_with_offsets(
                    encoder_guard.encoder(),
                    hidden_norm.tensor().buffer(),
                    0,
                    mtp.concat.buffer(),
                    hidden_offset,
                    hidden,
                )?;
                let fc_dim = metal.encode_matmul_weight_buffers(
                    encoder_guard.encoder(),
                    mtp.concat.buffer(),
                    1,
                    hidden.checked_mul(2).ok_or_else(|| {
                        InferError::Dimension("MTP fc input hidden overflows".to_string())
                    })?,
                    &mtp.fc,
                    mtp.fc_out.buffer(),
                    false,
                )?;
                if fc_dim != hidden {
                    return Err(InferError::Dimension(format!(
                        "MTP fc yields {fc_dim}, expected {hidden}"
                    )));
                }

                let dims = FullAttnLayerDims {
                    hidden,
                    q_heads,
                    kv_heads,
                    head_dim,
                    attn_scalar: self.config.query_pre_attn_scalar.unwrap_or(head_dim as f32),
                    rope_dims,
                    rope_frequency_dim: rope_dims,
                    position: history_len.checked_add(draft_pos).ok_or_else(|| {
                        InferError::Dimension("resident MTP position overflows".to_string())
                    })?,
                    window_start: 0,
                    eps,
                    theta,
                    attn_output_gate: self.config.attn_output_gate,
                };
                mtp.layer.encode(
                    &arena.state,
                    metal,
                    encoder_guard.encoder(),
                    &mut owned,
                    &mut mtp.kv,
                    &arena.dense_tail_score,
                    dims,
                    mtp.fc_out.buffer(),
                    layer_out.tensor().buffer(),
                )?;
                metal.encode_rms_norm_rows(
                    encoder_guard.encoder(),
                    layer_out.tensor().buffer(),
                    &mtp.norm,
                    output_hidden,
                    1,
                    hidden,
                    eps,
                )?;
                metal.encode_lm_head_argmax_buffers_with_index_offset(
                    encoder_guard.encoder(),
                    &mut owned,
                    output_hidden,
                    &mtp.draft_lm_head,
                    mtp.draft_indices.buffer(),
                    0,
                    output_index_offset,
                    hidden,
                )?;
                current_is_a = !current_is_a;
                scratch.push(embedding_norm);
                scratch.push(hidden_norm);
                scratch.push(layer_out);
            }
            mtp.current_is_a = current_is_a;
        }
        if timer.is_some() {
            let (wall, _gpu) = cut_fused_segment(queue, &mut command_buffer, &mut encoder_guard)?;
            segments.head_ns += wall;
            #[cfg(feature = "devtools")]
            tour.segment(1, _gpu);
        }

        if crate::runtime_flags::mtp_gpu_embedding_enabled() {
            // D2: verify row 0 gathered from `mtp.index` (primary token).
            metal.encode_embedding_from_index_buffers_scaled(
                encoder_guard.encoder(),
                &arena.embed_tokens,
                arena
                    .mtp
                    .as_ref()
                    .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?
                    .index
                    .buffer(),
                verify_a.tensor().buffer(),
                hidden,
                self.config.embed_scale.unwrap_or(1.0),
                self.config.is_qwen && qwen_embed_bf16_enabled(),
            )?;
            #[cfg(feature = "devtools")]
            crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::Embedding);
        } else {
            let embed = self.embed_scaled(&[primary])?;
            let embed_hidden = embed.data().len();
            if embed_hidden != hidden {
                return Err(InferError::Dimension(format!(
                    "embedding hidden={embed_hidden}, expected {hidden}"
                )));
            }
            arena.state.upload(verify_a.tensor(), embed.data())?;
        }
        for row in 1..verify_rows {
            let draft_embed = arena.state.scratch().lease(hidden, GpuElement::F32)?;
            let source_index_offset = row
                .checked_sub(1)
                .and_then(|value| value.checked_mul(std::mem::size_of::<u32>()))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("verify draft index offset overflows".to_string())
                })?;
            // AR gather (scale, bf16 recast): see D1.
            metal.encode_embedding_from_index_buffers_with_offset_scaled(
                encoder_guard.encoder(),
                &arena.embed_tokens,
                arena
                    .mtp
                    .as_ref()
                    .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?
                    .draft_indices
                    .buffer(),
                source_index_offset,
                draft_embed.tensor().buffer(),
                hidden,
                1,
                self.config.embed_scale.unwrap_or(1.0),
                self.config.is_qwen && qwen_embed_bf16_enabled(),
            )?;
            let target_row_offset = row
                .checked_mul(hidden)
                .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| {
                    InferError::Metal("verify draft row offset overflows".to_string())
                })?;
            metal.encode_copy_with_offsets(
                encoder_guard.encoder(),
                draft_embed.tensor().buffer(),
                0,
                verify_a.tensor().buffer(),
                target_row_offset,
                hidden,
            )?;
            scratch.push(draft_embed);
        }

        let mut current = verify_a.tensor().buffer();
        let mut other = verify_b.tensor().buffer();
        let target_position = *cache_position;
        for (index, layer) in self.layers.iter().enumerate() {
            let layer_cache = &mut layers[index];
            let is_full = self.plan.layers[index].resident_full;
            if is_full {
                let dims = self.plan.layers[index]
                    .resident
                    .resident_windowed_full_attn_layer_dims(hidden, target_position, eps, theta)?;
                self.encode_resident_full_any_layer_rows(
                    metal,
                    arena,
                    layer_cache,
                    layer,
                    index,
                    encoder_guard.encoder(),
                    &mut owned,
                    dims,
                    verify_rows,
                    current,
                    other,
                )?;
            } else {
                let Some((la_spec, res_dims)) = linear_dims else {
                    return Err(InferError::Config(
                        "resident linear-attn dims missing".to_string(),
                    ));
                };
                let captures = linear_captures
                    .as_ref()
                    .and_then(|(captures, _)| captures.get(index))
                    .and_then(|captures| captures.as_ref())
                    .map(Vec::as_slice);
                self.encode_resident_linear_any_layer_rows(
                    metal,
                    arena,
                    layer_cache,
                    layer,
                    index,
                    encoder_guard.encoder(),
                    &mut owned,
                    la_spec,
                    res_dims,
                    verify_rows,
                    hidden,
                    eps,
                    current,
                    other,
                    captures,
                )?;
            }
            std::mem::swap(&mut current, &mut other);
            if timer.is_some() {
                let (elapsed, _gpu) =
                    cut_fused_segment(queue, &mut command_buffer, &mut encoder_guard)?;
                #[cfg(feature = "devtools")]
                tour.segment(if is_full { 2 } else { 3 }, _gpu);
                if is_full {
                    segments.verify_full_ns += elapsed;
                    segments.verify_full_layers += 1;
                } else {
                    segments.verify_linear_ns += elapsed;
                    segments.verify_linear_layers += 1;
                }
            }
        }

        let verify_final = arena
            .state
            .scratch()
            .lease(verify_elements, GpuElement::F32)?;
        let target_indices = arena.state.scratch().lease(verify_rows, GpuElement::U32)?;
        metal.encode_rms_norm_rows(
            encoder_guard.encoder(),
            current,
            &arena.final_norm,
            verify_final.tensor().buffer(),
            verify_rows,
            hidden,
            eps,
        )?;
        metal.encode_lm_head_argmax_rows_buffers(
            encoder_guard.encoder(),
            verify_final.tensor().buffer(),
            &arena.lm_head,
            target_indices.tensor().buffer(),
            0,
            0,
            verify_rows,
            hidden,
        )?;

        let committed_base_len = history_len.checked_add(1).ok_or_else(|| {
            InferError::Dimension("MTP append history size overflows".to_string())
        })?;
        {
            let mtp = arena
                .mtp
                .as_mut()
                .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
            for row in 0..verify_rows {
                let row_offset = row
                    .checked_mul(hidden)
                    .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        InferError::Metal("MTP verify hidden row offset overflows".to_string())
                    })?;
                metal.encode_copy_with_offsets(
                    encoder_guard.encoder(),
                    verify_final.tensor().buffer(),
                    row_offset,
                    mtp.verify_hidden_rows.buffer(),
                    row_offset,
                    hidden,
                )?;
            }
            mtp.kv.truncate(committed_base_len)?;
            mtp.current_is_a = true;
        }

        scratch.push(verify_a);
        scratch.push(verify_b);

        encoder_guard.end();
        #[cfg(feature = "devtools")]
        tour.commit();
        let started = timer.map(|_| std::time::Instant::now());
        let keep_going = if let Some(work) = after_submit {
            crate::metal_backend::commit_and_wait_with(command_buffer, work)?
        } else {
            crate::metal_backend::commit_and_wait(command_buffer)?;
            true
        };
        if let (Some(timer), Some(started)) = (timer, started) {
            segments.tail_ns = started.elapsed().as_nanos();
            segments.cycles = 1;
            timer.record_mtp_d2_segments(segments);
        }
        #[cfg(feature = "devtools")]
        tour.waited(command_buffer);
        if !keep_going {
            return Ok(None);
        }

        let (draft_values, target_values) = {
            let arena = resident.as_ref().ok_or_else(|| {
                InferError::Metal("resident arena missing after fused MTP D2".to_string())
            })?;
            let mtp = arena
                .mtp
                .as_ref()
                .ok_or_else(|| InferError::Metal("resident MTP arena missing".to_string()))?;
            (
                crate::metal_backend::read_u32_buffer(mtp.draft_indices.buffer(), 2)?,
                crate::metal_backend::read_u32_buffer(
                    target_indices.tensor().buffer(),
                    verify_rows,
                )?,
            )
        };
        let state_values = if retain_hidden {
            None
        } else {
            Some(crate::metal_backend::read_f32_buffer(
                verify_final.tensor().buffer(),
                verify_elements,
            )?)
        };
        // O2 oracle: rows of the fused cycle (input then two drafts).
        #[cfg(all(test, feature = "devtools"))]
        if super::verify::verify_recorder_active() {
            let states = crate::metal_backend::read_f32_buffer(
                verify_final.tensor().buffer(),
                verify_elements,
            )?;
            let mut tokens = vec![primary];
            tokens.extend(draft_values.iter().map(|&index| index as usize));
            super::verify::record_verify(target_position, &tokens, None, &states, true, false);
        }
        drop(scratch);
        drop(target_indices);

        #[cfg(feature = "devtools")]
        if crate::decoder::flags::env_flag("SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE", false) {
            if let Some(arena) = resident.as_mut() {
                if let Some(mtp) = arena.mtp.as_mut() {
                    self.check_mtp_append_kv_oracle(mtp, history_len)?;
                }
            }
        }

        let mut draft_iter = draft_values.into_iter();
        let draft0 = draft_iter
            .next()
            .ok_or_else(|| InferError::Metal("MTP fused D2 without draft0".to_string()))?;
        let draft1 = draft_iter
            .next()
            .ok_or_else(|| InferError::Metal("MTP fused D2 without draft1".to_string()))?;
        let mut target_iter = target_values.into_iter();
        let target0 = target_iter
            .next()
            .ok_or_else(|| InferError::Metal("MTP fused D2 without target0".to_string()))?;
        let target1 = target_iter
            .next()
            .ok_or_else(|| InferError::Metal("MTP fused D2 without target1".to_string()))?;
        let target2 = target_iter
            .next()
            .ok_or_else(|| InferError::Metal("MTP fused D2 without target2".to_string()))?;
        let drafts = [
            usize::try_from(draft0)
                .map_err(|_| InferError::Metal(format!("MTP draft too large: {draft0}")))?,
            usize::try_from(draft1)
                .map_err(|_| InferError::Metal(format!("MTP draft too large: {draft1}")))?,
        ];
        let targets = [
            usize::try_from(target0)
                .map_err(|_| InferError::Metal(format!("MTP target too large: {target0}")))?,
            usize::try_from(target1)
                .map_err(|_| InferError::Metal(format!("MTP target too large: {target1}")))?,
            usize::try_from(target2)
                .map_err(|_| InferError::Metal(format!("MTP target too large: {target2}")))?,
        ];

        let accepted0 = drafts[0] == targets[0];
        let mut accepted_for_stats = [accepted0, false];
        let mut checked = 1usize;
        let mut accepted_generated = 0usize;
        let mut committed_rows = 1usize;
        let mut final_row = 0usize;
        let mut pending = targets[0];
        let mut bonus_verified = false;
        if accepted0 && !stop_token_ids.contains(&targets[0]) {
            accepted_generated = 1;
            committed_rows = 2;
            final_row = 1;
            pending = targets[1];
            checked = 2;
            let accepted1 = drafts[1] == targets[1];
            accepted_for_stats[1] = accepted1;
            if accepted1 && !stop_token_ids.contains(&targets[1]) {
                accepted_generated = 2;
                committed_rows = 3;
                final_row = 2;
                pending = targets[2];
                bonus_verified = true;
            }
        }

        let committed_position = target_position
            .checked_add(committed_rows)
            .ok_or_else(|| InferError::Dimension("MTP D2 verify position overflows".to_string()))?;
        *cache_position = committed_position;
        if committed_rows < verify_rows {
            for layer in layers.iter_mut() {
                if let Some(full) = layer.full.as_mut() {
                    full.truncate(committed_position)?;
                }
            }
            if let Some(linear_captures) = linear_captures.as_ref() {
                let capture_row = committed_rows.checked_sub(1).ok_or_else(|| {
                    InferError::Dimension("MTP D2 rollback without position".to_string())
                })?;
                let captured = layers
                    .iter()
                    .zip(linear_captures.0.iter())
                    .filter_map(|(layer, captures)| {
                        Some((layer.linear.metal_state()?, captures.as_deref()?))
                    })
                    .collect::<Vec<_>>();
                #[cfg(feature = "devtools")]
                let restore = tour.restore_start();
                metal.restore_linear_attn_captures(&captured, capture_row)?;
                #[cfg(feature = "devtools")]
                tour.restore_end(restore);
            }
        }
        if let Some(arena) = resident.as_mut() {
            if let Some(mtp) = arena.mtp.as_mut() {
                mtp.kv.truncate(committed_base_len)?;
                let pending_append_count = committed_rows.saturating_sub(1);
                if pending_append_count > 0 {
                    let pending_tokens = [target0, target1];
                    arena.state.upload_u32(
                        &mtp.pending_append_indices,
                        &pending_tokens[..pending_append_count],
                    )?;
                    mtp.pending_append_start = committed_base_len;
                    mtp.pending_append_count = pending_append_count;
                } else {
                    mtp.pending_append_count = 0;
                }
                mtp.current_is_a = true;
            }
        }

        let final_offset = final_row
            .checked_mul(hidden)
            .ok_or_else(|| InferError::Dimension("MTP final_state offset overflows".to_string()))?;
        let final_end = final_offset
            .checked_add(hidden)
            .ok_or_else(|| InferError::Dimension("MTP final_state end overflows".to_string()))?;
        let final_state = if let Some(values) = state_values {
            let final_slice = values.get(final_offset..final_end).ok_or_else(|| {
                InferError::Dimension("MTP fused D2 final_state incomplete".to_string())
            })?;
            MtpFinalState::Cpu(Tensor::row(final_slice.to_vec())?)
        } else {
            MtpFinalState::ResidentRow {
                lease: verify_final,
                row: final_row,
                hidden,
            }
        };
        #[cfg(feature = "devtools")]
        tour.finish(target_position, committed_rows);
        Ok(Some(ResidentMtpSpecTwoOutput {
            drafts,
            targets,
            accepted_for_stats,
            checked,
            accepted_generated,
            committed_rows,
            pending,
            final_state,
            bonus_verified,
        }))
    }
}

/// GPU counters (`SARAGOSSA_RUST_GPU_COUNTERS`): closes the current command buffer of the
/// fused cycle, waits for its end (timed on the CPU) and restarts on a new one. Same
/// kernels, same order, persistent GPU state: identical numerical result.
#[cfg(gpu_metal)]
fn cut_fused_segment<'q>(
    queue: &'q metal::CommandQueue,
    command_buffer: &mut &'q metal::CommandBufferRef,
    encoder_guard: &mut crate::metal_backend::EncoderEndGuard<'q>,
) -> Result<(u128, u64)> {
    let next = queue.new_command_buffer();
    let previous = std::mem::replace(
        encoder_guard,
        crate::metal_backend::EncoderEndGuard::new(new_resident_compute_encoder(next)),
    );
    previous.end();
    let started = std::time::Instant::now();
    crate::metal_backend::commit_and_wait(command_buffer)?;
    let elapsed = started.elapsed().as_nanos();
    let gpu = crate::metal_backend::command_buffer_gpu_ns(command_buffer);
    *command_buffer = next;
    Ok((elapsed, gpu))
}

/// Per-turn trace of the fused D2 cycle (`SARAGOSSA_RUST_MTP_TOUR_TRACE`): one
/// stderr line per turn, without touching the kernels or the split into command
/// buffers. The CB count and the restore GPU time additionally require
/// `SARAGOSSA_RUST_DECODE_PROFILE` (zeros otherwise); `seg_gpu_us` is only filled
/// under `SARAGOSSA_RUST_GPU_COUNTERS` (append, head, full, linear).
#[cfg(all(gpu_metal, feature = "devtools"))]
struct TourTrace {
    started: std::time::Instant,
    cb0: u64,
    commit: Option<std::time::Instant>,
    waited: Option<std::time::Instant>,
    gpu_ns: u64,
    segments_gpu_ns: [u64; 4],
    restore_ns: u128,
    restore_gpu_ns: u64,
}

#[cfg(all(gpu_metal, feature = "devtools"))]
thread_local! {
    static TOUR_LAST_END: std::cell::Cell<Option<std::time::Instant>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(all(gpu_metal, feature = "devtools"))]
impl TourTrace {
    fn enabled() -> bool {
        crate::runtime_flags::mtp_tour_trace_enabled()
    }

    fn start() -> Option<Self> {
        Self::enabled().then(|| Self {
            started: std::time::Instant::now(),
            cb0: crate::metal_backend::decode_profile_snapshot().0,
            commit: None,
            waited: None,
            gpu_ns: 0,
            segments_gpu_ns: [0; 4],
            restore_ns: 0,
            restore_gpu_ns: 0,
        })
    }
}

#[cfg(all(gpu_metal, feature = "devtools"))]
trait TourTraceExt {
    fn segment(&mut self, index: usize, gpu_ns: u64);
    fn commit(&mut self);
    fn waited(&mut self, command_buffer: &metal::CommandBufferRef);
    fn restore_start(&self) -> Option<(std::time::Instant, u64)>;
    fn restore_end(&mut self, start: Option<(std::time::Instant, u64)>);
    fn finish(&mut self, position: usize, committed_rows: usize);
}

#[cfg(all(gpu_metal, feature = "devtools"))]
impl TourTraceExt for Option<TourTrace> {
    fn segment(&mut self, index: usize, gpu_ns: u64) {
        if let Some(slot) = self
            .as_mut()
            .and_then(|tour| tour.segments_gpu_ns.get_mut(index))
        {
            *slot += gpu_ns;
        }
    }

    fn commit(&mut self) {
        if let Some(tour) = self.as_mut() {
            tour.commit = Some(std::time::Instant::now());
        }
    }

    fn waited(&mut self, command_buffer: &metal::CommandBufferRef) {
        if let Some(tour) = self.as_mut() {
            tour.waited = Some(std::time::Instant::now());
            tour.gpu_ns = crate::metal_backend::command_buffer_gpu_ns(command_buffer);
        }
    }

    fn restore_start(&self) -> Option<(std::time::Instant, u64)> {
        self.as_ref().map(|_| {
            (
                std::time::Instant::now(),
                crate::metal_backend::decode_profile_gpu_ns(),
            )
        })
    }

    fn restore_end(&mut self, start: Option<(std::time::Instant, u64)>) {
        if let (Some(tour), Some((started, gpu0))) = (self.as_mut(), start) {
            tour.restore_ns = started.elapsed().as_nanos();
            tour.restore_gpu_ns =
                crate::metal_backend::decode_profile_gpu_ns().saturating_sub(gpu0);
        }
    }

    fn finish(&mut self, position: usize, committed_rows: usize) {
        let Some(tour) = self.take() else {
            return;
        };
        let end = std::time::Instant::now();
        let us = |from: std::time::Instant, to: std::time::Instant| {
            to.saturating_duration_since(from).as_secs_f64() * 1e6
        };
        let commit = tour.commit.unwrap_or(end);
        let waited = tour.waited.unwrap_or(end);
        let gap = TOUR_LAST_END
            .with(|last| last.replace(Some(end)))
            .map_or(-1.0, |last| us(last, tour.started));
        let cbs = crate::metal_backend::decode_profile_snapshot()
            .0
            .saturating_sub(tour.cb0);
        let [append, head, full, linear] = tour.segments_gpu_ns.map(|ns| ns as f64 / 1e3);
        stderrln!(
            "mtp_tour pos={position} rows={committed_rows} gap_us={gap:.0} enc_us={:.0} \
             wait_us={:.0} gpu_us={:.0} post_us={:.0} restore_us={:.0} restore_gpu_us={:.0} \
             cbs={cbs} seg_gpu_us={append:.0},{head:.0},{full:.0},{linear:.0}",
            us(tour.started, commit),
            us(commit, waited),
            tour.gpu_ns as f64 / 1e3,
            us(waited, end),
            tour.restore_ns as f64 / 1e3,
            tour.restore_gpu_ns as f64 / 1e3,
        );
    }
}

/// Reserves the oracle only once, after checking the current budget. The
/// f32 upper bound stays safe even if the runtime format changes after setup.
#[cfg(all(gpu_metal, feature = "devtools"))]
fn ensure_mtp_append_oracle(
    oracle: &mut Option<FullAttentionMetalState>,
    state: &DecodeResidentState,
    kv: &FullAttentionMetalState,
    (q_heads, kv_heads, head_dim): (usize, usize, usize),
    budget: Option<&MemoryGuard>,
) -> Result<()> {
    if oracle.is_some() {
        return Ok(());
    }
    if let Some(guard) = budget {
        let bytes = kv
            .capacity()
            .checked_mul(kv.kv_dim())
            .and_then(|cells| cells.checked_mul(2 * std::mem::size_of::<f32>()))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| InferError::Dimension("MTP oracle KV overflows".to_string()))?;
        guard
            .check_allocation(bytes)
            .map_err(InferError::MemoryGuard)?;
    }
    *oracle = Some(state.full_attention_dense(
        kv.capacity(),
        q_heads,
        kv_heads,
        head_dim,
        kv.format() == crate::decode_resident::KvFormat::Bf16,
    )?);
    Ok(())
}

#[cfg(all(test, gpu_metal, feature = "devtools"))]
mod tests {
    use super::*;

    #[test]
    fn late_append_oracle_checks_budget_before_allocation() -> Result<()> {
        let Some(device) = crate::test_support::require_metal_device() else {
            eprintln!("MTP oracle budget not run: no Metal device");
            return Ok(());
        };
        let state = DecodeResidentState::new(device)?;
        let dims = (4, 2, 128);
        let capacity = 16;
        let bytes = (2 * capacity * dims.1 * dims.2 * 4) as u64;
        let current = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let usage = current.clone();
        let budget = MemoryGuard::from_limits(
            true,
            crate::memory_guard::MemoryLimits {
                static_cap: Some(bytes),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            std::sync::Arc::new(move || Some(usage.load(std::sync::atomic::Ordering::Relaxed))),
        );
        // The setup admits an f32 KV; after that no budget is left.
        budget
            .check_allocation(bytes)
            .map_err(InferError::MemoryGuard)?;
        let mut kv = state.full_attention_f32_for_test(capacity, dims.0, dims.1, dims.2)?;
        kv.seed_segments(
            &[crate::decode_resident::KvSegment::Cpu(&vec![
                0.25;
                dims.1 * dims.2
            ])],
            &[crate::decode_resident::KvSegment::Cpu(&vec![
                0.5;
                dims.1 * dims.2
            ])],
            1,
        )?;
        current.store(bytes, std::sync::atomic::Ordering::Relaxed);
        let mut oracle = None;
        assert!(matches!(
            ensure_mtp_append_oracle(&mut oracle, &state, &kv, dims, Some(&budget)),
            Err(InferError::MemoryGuard(_))
        ));
        assert!(oracle.is_none());
        assert_eq!(kv.len(), 1);
        assert_eq!(kv.read_rows(0, 1)?.0, vec![0.25; dims.1 * dims.2]);
        // A new attempt with the exact budget can allocate.
        current.store(0, std::sync::atomic::Ordering::Relaxed);
        ensure_mtp_append_oracle(&mut oracle, &state, &kv, dims, Some(&budget))?;
        let allocation = oracle
            .as_ref()
            .expect("invariant: oracle allocated")
            .keys()
            .buffer()
            .contents();
        current.store(bytes, std::sync::atomic::Ordering::Relaxed);
        ensure_mtp_append_oracle(&mut oracle, &state, &kv, dims, Some(&budget))?;
        assert_eq!(
            oracle
                .as_ref()
                .expect("invariant: oracle kept")
                .keys()
                .buffer()
                .contents(),
            allocation
        );
        Ok(())
    }
}
