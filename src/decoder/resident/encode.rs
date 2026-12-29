use super::super::*;
#[cfg(gpu_metal)]
use crate::metal_backend::MetalExecutor;

impl CausalDecoder {
    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "resident routing: layer state + arena + ping-pong + encoder"
    )]
    pub(super) fn encode_resident_full_layer(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<()> {
        #[cfg(test)]
        if self.config.is_gemma4 {
            crate::metal_backend::ops::shadow::layer(index);
        }
        let AttentionBlock::Full(attention) = &layer.attention else {
            return Err(InferError::Config(
                "full-attn layer expected (resident decode)".to_string(),
            ));
        };
        // Without QK-norm, the RoPE kernels receive `None`: rotation only.
        if attention.q_norm.is_some() != attention.k_norm.is_some() {
            return Err(InferError::Config(
                "q_norm/k_norm mismatched (resident decode)".to_string(),
            ));
        }
        if layer.post_attention_norm.is_none() {
            return Err(InferError::Config(
                "post_norm missing (resident decode)".to_string(),
            ));
        }
        let kv = layer_cache.full.as_mut().ok_or_else(|| {
            InferError::Metal("resident full-attn KV missing (resident decode)".to_string())
        })?;
        // A flint MoE layer is resolved as `FullDense` (shared expert without
        // gate + sigmoid MoE): it takes the dense path.
        let dense_buffers = matches!(
            arena.layers.get(index),
            Some(ResidentLayerBuffers::FullDense(_))
        );
        match layer.mlp.as_ref() {
            Some(FeedForward::Moe(_)) if !dense_buffers => {
                match arena.layers.get(index).ok_or_else(|| {
                    InferError::Config(format!("resident weights missing for layer {index}"))
                })? {
                    ResidentLayerBuffers::FullMoe(resolved) => {
                        let weights = FullAttnLayerWeights {
                            rope_frequencies: &resolved.rope_frequencies,
                            input_norm: &resolved.input_norm,
                            qkv_proj: resolved.qkv_proj.as_ref(),
                            q_proj: &resolved.q_proj,
                            k_proj: &resolved.k_proj,
                            v_proj: &resolved.v_proj,
                            o_proj: &resolved.o_proj,
                            q_norm: &resolved.q_norm,
                            k_norm: &resolved.k_norm,
                            post_norm: &resolved.post_norm,
                            pre_feedforward_norm: resolved.pre_feedforward_norm.as_ref(),
                            post_feedforward_norm: resolved.post_feedforward_norm.as_ref(),
                            layer_scalar: resolved.layer_scalar,
                            moe: &resolved.moe,
                            top_k: resolved.top_k,
                        };
                        arena.state.encode_full_attn_layer(
                            metal, encoder, owned, kv, weights, dims, layer_in, layer_out,
                        )
                    }
                    ResidentLayerBuffers::FullRouted(resolved) => {
                        let weights = FullAttnRoutedLayerWeights {
                            rope_frequencies: &resolved.rope_frequencies,
                            input_norm: &resolved.input_norm,
                            qkv_proj: &resolved.qkv_proj,
                            o_proj: &resolved.o_proj,
                            q_norm: &resolved.q_norm,
                            k_norm: &resolved.k_norm,
                            post_norm: &resolved.post_norm,
                            pre_feedforward_norm: resolved.pre_feedforward_norm.as_ref(),
                            post_feedforward_norm: resolved.post_feedforward_norm.as_ref(),
                            layer_scalar: resolved.layer_scalar,
                            moe: &resolved.moe,
                            top_k: resolved.top_k,
                        };
                        arena.state.encode_full_attn_routed_layer(
                            metal, encoder, owned, kv, weights, dims, layer_in, layer_out,
                        )
                    }
                    _ => Err(InferError::Config(format!(
                        "resident full-attn MoE weights missing for layer {index}"
                    ))),
                }
            }
            Some(_) => {
                let ResidentLayerBuffers::FullDense(resolved) =
                    arena.layers.get(index).ok_or_else(|| {
                        InferError::Config(format!("resident weights missing for layer {index}"))
                    })?
                else {
                    return Err(InferError::Config(format!(
                        "resident full-attn dense weights missing for layer {index}"
                    )));
                };
                let weights = FullAttnDenseLayerWeights {
                    rope_frequencies: &resolved.rope_frequencies,
                    input_norm: &resolved.input_norm,
                    qkv_proj: resolved.qkv_proj.as_ref(),
                    qkv_proj_without_gate: attention.v_proj.is_none()
                        || self.config.attention_sinks,
                    value_norm: resolved.value_norm,
                    q_proj: &resolved.q_proj,
                    k_proj: &resolved.k_proj,
                    v_proj: &resolved.v_proj,
                    o_proj: &resolved.o_proj,
                    q_norm: resolved.q_norm.as_deref(),
                    k_norm: resolved.k_norm.as_deref(),
                    post_norm: &resolved.post_norm,
                    pre_feedforward_norm: resolved.pre_feedforward_norm.as_ref(),
                    post_feedforward_norm: resolved.post_feedforward_norm.as_ref(),
                    layer_scalar: resolved.layer_scalar,
                    gate_proj: &resolved.gate_proj,
                    up_proj: &resolved.up_proj,
                    down_proj: &resolved.down_proj,
                    tail_score: &arena.dense_tail_score,
                    parallel_moe: resolved.parallel_moe_weights(),
                    sigmoid_moe: resolved.sigmoid_moe_weights(),
                };
                arena.state.encode_full_attn_dense_layer(
                    metal, encoder, owned, kv, weights, dims, layer_in, layer_out,
                )
            }
            None => Err(InferError::Config(
                "MLP expected (resident decode)".to_string(),
            )),
        }
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "resident routing: layer state + arena + ping-pong + encoder"
    )]
    pub(super) fn encode_resident_linear_layer(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        la_spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        hidden: usize,
        eps: f32,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<()> {
        let AttentionBlock::Linear(_) = &layer.attention else {
            return Err(InferError::Config(
                "linear-attn layer expected (resident decode)".to_string(),
            ));
        };
        if layer.post_attention_norm.is_none() {
            return Err(InferError::Config(
                "post_norm missing (resident decode)".to_string(),
            ));
        }
        let state = layer_cache.linear.metal_state().ok_or_else(|| {
            InferError::Metal("resident linear-attn state missing (resident decode)".to_string())
        })?;
        match layer.mlp.as_ref() {
            Some(FeedForward::Moe(_)) => {
                let ResidentLayerBuffers::LinearMoe(resolved) =
                    arena.layers.get(index).ok_or_else(|| {
                        InferError::Config(format!("resident weights missing for layer {index}"))
                    })?
                else {
                    return Err(InferError::Config(format!(
                        "resident linear-attn MoE weights missing for layer {index}"
                    )));
                };
                let weights = LinearAttnLayerWeights {
                    input_norm: &resolved.input_norm,
                    linear: &resolved.linear,
                    post_norm: &resolved.post_norm,
                    moe: &resolved.moe,
                    top_k: resolved.top_k,
                };
                arena.state.encode_linear_attn_layer(
                    metal, encoder, owned, state, weights, la_spec, res_dims, hidden, eps,
                    layer_in, layer_out,
                )
            }
            Some(FeedForward::Dense(_)) => {
                let ResidentLayerBuffers::LinearDense(resolved) =
                    arena.layers.get(index).ok_or_else(|| {
                        InferError::Config(format!("resident weights missing for layer {index}"))
                    })?
                else {
                    return Err(InferError::Config(format!(
                        "resident linear-attn dense weights missing for layer {index}"
                    )));
                };
                let weights = LinearAttnDenseLayerWeights {
                    input_norm: &resolved.input_norm,
                    linear: &resolved.linear,
                    post_norm: &resolved.post_norm,
                    gate_proj: &resolved.gate_proj,
                    up_proj: &resolved.up_proj,
                    down_proj: &resolved.down_proj,
                    tail_score: &arena.dense_tail_score,
                };
                arena.state.encode_linear_attn_dense_layer(
                    metal, encoder, owned, state, weights, la_spec, res_dims, hidden, eps,
                    layer_in, layer_out,
                )
            }
            None => Err(InferError::Config(
                "MLP expected (resident decode)".to_string(),
            )),
        }
    }

    /// Full-attn trunk layer over `rows` rows, dense or shared MoE depending on
    /// the resident buffers: common loop of the fused MTP cycles.
    #[cfg(gpu_metal)]
    #[allow(
        clippy::too_many_arguments,
        reason = "same inputs as the dense and MoE row encoders"
    )]
    pub(super) fn encode_resident_full_any_layer_rows(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        rows: usize,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<()> {
        // flint (sigmoid MoE) is resolved as `FullDense`: only the buffer type
        // selects the shared MoE tail, as in the general verifier.
        if matches!(
            arena.layers.get(index),
            Some(ResidentLayerBuffers::FullMoe(_))
        ) {
            self.encode_resident_full_moe_layer_rows(
                metal,
                arena,
                layer_cache,
                index,
                encoder,
                owned,
                dims,
                rows,
                layer_in,
                layer_out,
            )
        } else {
            self.encode_resident_full_dense_layer_rows(
                metal,
                arena,
                layer_cache,
                layer,
                index,
                encoder,
                owned,
                dims,
                rows,
                layer_in,
                layer_out,
            )
        }
    }

    /// Linear-attn trunk layer over `rows` rows, dense or MoE tail.
    #[cfg(gpu_metal)]
    #[allow(
        clippy::too_many_arguments,
        reason = "same inputs as the dense and MoE row encoders"
    )]
    pub(super) fn encode_resident_linear_any_layer_rows(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        la_spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        rows: usize,
        hidden: usize,
        eps: f32,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
        captures: Option<&[LinearAttentionMetalState]>,
    ) -> Result<()> {
        if matches!(layer.mlp.as_ref(), Some(FeedForward::Moe(_))) {
            self.encode_resident_linear_layer_rows(
                metal,
                arena,
                layer_cache,
                layer,
                index,
                encoder,
                owned,
                la_spec,
                res_dims,
                rows,
                hidden,
                eps,
                layer_in,
                layer_out,
                captures,
            )
        } else {
            self.encode_resident_linear_dense_layer_rows(
                metal,
                arena,
                layer_cache,
                layer,
                index,
                encoder,
                owned,
                la_spec,
                res_dims,
                rows,
                hidden,
                eps,
                layer_in,
                layer_out,
                captures,
            )
        }
    }

    /// Full-attn shared MoE layer (`FullMoe`, Qwen3.5/3.6 MoE) over `rows`
    /// contiguous positions of the resident verification: row attention,
    /// then row shared MoE tail (router and top-k per row).
    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "batched resident full-attn MoE routing: layer state + arena + ping-pong + encoder"
    )]
    pub(super) fn encode_resident_full_moe_layer_rows(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        rows: usize,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<()> {
        let kv = layer_cache.full.as_mut().ok_or_else(|| {
            InferError::Metal("resident full-attn KV missing (batched MoE verify)".to_string())
        })?;
        let ResidentLayerBuffers::FullMoe(resolved) = arena.layers.get(index).ok_or_else(|| {
            InferError::Config(format!("resident weights missing for layer {index}"))
        })?
        else {
            return Err(InferError::Config(format!(
                "resident full-attn shared MoE weights missing for layer {index}"
            )));
        };
        let weights = FullAttnLayerWeights {
            rope_frequencies: &resolved.rope_frequencies,
            input_norm: &resolved.input_norm,
            qkv_proj: resolved.qkv_proj.as_ref(),
            q_proj: &resolved.q_proj,
            k_proj: &resolved.k_proj,
            v_proj: &resolved.v_proj,
            o_proj: &resolved.o_proj,
            q_norm: &resolved.q_norm,
            k_norm: &resolved.k_norm,
            post_norm: &resolved.post_norm,
            pre_feedforward_norm: resolved.pre_feedforward_norm.as_ref(),
            post_feedforward_norm: resolved.post_feedforward_norm.as_ref(),
            layer_scalar: resolved.layer_scalar,
            moe: &resolved.moe,
            top_k: resolved.top_k,
        };
        arena.state.encode_full_attn_moe_layer_rows(
            metal, encoder, owned, kv, weights, dims, rows, layer_in, layer_out,
        )
    }

    #[cfg(gpu_metal)]
    #[allow(
        dead_code,
        reason = "batched full-attn prototype kept off the hot path after an unfavorable measurement"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "batched resident full-attn routing: layer state + arena + ping-pong + encoder"
    )]
    pub(super) fn encode_resident_full_dense_layer_rows(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        rows: usize,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<()> {
        self.encode_resident_full_dense_layer_rows_impl(
            metal,
            arena,
            layer_cache,
            layer,
            index,
            encoder,
            owned,
            dims,
            rows,
            None,
            layer_in,
            layer_out,
        )
    }

    /// GPU-position adapter of [`Self::encode_resident_full_dense_layer_rows`]:
    /// row `row` at `ctrl[slot] + row`, attention over `ctrl[slot] + row + 1`.
    /// `dims.position` and `kv.len()` are ignored; `kv.len()` is unchanged (the caller
    /// resyncs with `truncate` after the block). Preconditions: see
    /// `DecodeResidentState::encode_full_attn_dense_layer_rows_gpu_position`.
    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "batched resident full-attn routing: layer state + arena + GPU position + encoder"
    )]
    pub(super) fn encode_resident_full_dense_layer_rows_gpu_position(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        position: crate::decode_resident::GpuPosition<'_>,
        rows: usize,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<()> {
        self.encode_resident_full_dense_layer_rows_impl(
            metal,
            arena,
            layer_cache,
            layer,
            index,
            encoder,
            owned,
            dims,
            rows,
            Some(position),
            layer_in,
            layer_out,
        )
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "batched resident full-attn routing: layer state + arena + ping-pong + encoder"
    )]
    fn encode_resident_full_dense_layer_rows_impl(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        rows: usize,
        position: Option<crate::decode_resident::GpuPosition<'_>>,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<()> {
        let AttentionBlock::Full(attention) = &layer.attention else {
            return Err(InferError::Config(
                "full-attn layer expected (batched resident verify)".to_string(),
            ));
        };
        if attention.q_norm.is_some() != attention.k_norm.is_some() {
            return Err(InferError::Config(
                "q_norm/k_norm mismatched (batched resident verify)".to_string(),
            ));
        }
        if !matches!(layer.mlp.as_ref(), Some(FeedForward::Dense(_))) {
            return Err(InferError::Config(
                "dense MLP expected (batched full resident verify)".to_string(),
            ));
        }
        if layer.post_attention_norm.is_none() {
            return Err(InferError::Config(
                "post_norm missing (batched full resident verify)".to_string(),
            ));
        }
        let kv = layer_cache.full.as_mut().ok_or_else(|| {
            InferError::Metal("resident full-attn KV missing (batched verify)".to_string())
        })?;
        let ResidentLayerBuffers::FullDense(resolved) =
            arena.layers.get(index).ok_or_else(|| {
                InferError::Config(format!("resident weights missing for layer {index}"))
            })?
        else {
            return Err(InferError::Config(format!(
                "resident full-attn dense weights missing for layer {index}"
            )));
        };
        let weights = FullAttnDenseLayerWeights {
            rope_frequencies: &resolved.rope_frequencies,
            input_norm: &resolved.input_norm,
            qkv_proj: resolved.qkv_proj.as_ref(),
            qkv_proj_without_gate: attention.v_proj.is_none() || self.config.attention_sinks,
            value_norm: resolved.value_norm,
            q_proj: &resolved.q_proj,
            k_proj: &resolved.k_proj,
            v_proj: &resolved.v_proj,
            o_proj: &resolved.o_proj,
            q_norm: resolved.q_norm.as_deref(),
            k_norm: resolved.k_norm.as_deref(),
            post_norm: &resolved.post_norm,
            pre_feedforward_norm: resolved.pre_feedforward_norm.as_ref(),
            post_feedforward_norm: resolved.post_feedforward_norm.as_ref(),
            layer_scalar: resolved.layer_scalar,
            gate_proj: &resolved.gate_proj,
            up_proj: &resolved.up_proj,
            down_proj: &resolved.down_proj,
            tail_score: &arena.dense_tail_score,
            parallel_moe: resolved.parallel_moe_weights(),
            sigmoid_moe: resolved.sigmoid_moe_weights(),
        };
        match position {
            Some(position) => arena.state.encode_full_attn_dense_layer_rows_gpu_position(
                metal, encoder, owned, kv, weights, dims, position, rows, layer_in, layer_out,
            ),
            None => arena.state.encode_full_attn_dense_layer_rows(
                metal, encoder, owned, kv, weights, dims, rows, layer_in, layer_out,
            ),
        }
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "batched resident routing: layer state + arena + ping-pong + encoder"
    )]
    pub(super) fn encode_resident_linear_layer_rows(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        la_spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        rows: usize,
        hidden: usize,
        eps: f32,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
        captures: Option<&[LinearAttentionMetalState]>,
    ) -> Result<()> {
        let AttentionBlock::Linear(_) = &layer.attention else {
            return Err(InferError::Config(
                "linear-attn layer expected (batched resident verify)".to_string(),
            ));
        };
        if !matches!(layer.mlp.as_ref(), Some(FeedForward::Moe(_))) {
            return Err(InferError::Config(
                "MoE MLP expected (batched resident verify)".to_string(),
            ));
        }
        if layer.post_attention_norm.is_none() {
            return Err(InferError::Config(
                "post_norm missing (batched resident verify)".to_string(),
            ));
        }
        let state = layer_cache.linear.metal_state().ok_or_else(|| {
            InferError::Metal("resident linear-attn state missing (batched verify)".to_string())
        })?;
        let ResidentLayerBuffers::LinearMoe(resolved) =
            arena.layers.get(index).ok_or_else(|| {
                InferError::Config(format!("resident weights missing for layer {index}"))
            })?
        else {
            return Err(InferError::Config(format!(
                "resident linear-attn MoE weights missing for layer {index}"
            )));
        };
        let weights = LinearAttnLayerWeights {
            input_norm: &resolved.input_norm,
            linear: &resolved.linear,
            post_norm: &resolved.post_norm,
            moe: &resolved.moe,
            top_k: resolved.top_k,
        };
        arena.state.encode_linear_attn_layer_rows(
            metal, encoder, owned, state, weights, la_spec, res_dims, rows, hidden, eps, layer_in,
            layer_out, captures,
        )
    }

    #[cfg(gpu_metal)]
    #[expect(
        clippy::too_many_arguments,
        reason = "batched resident routing: layer state + arena + ping-pong + encoder"
    )]
    pub(super) fn encode_resident_linear_dense_layer_rows(
        &self,
        metal: &MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        layer: &DecoderLayer,
        index: usize,
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        la_spec: LinearAttentionStepSpec,
        res_dims: LinearAttnResidentDims,
        rows: usize,
        hidden: usize,
        eps: f32,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
        captures: Option<&[LinearAttentionMetalState]>,
    ) -> Result<()> {
        let AttentionBlock::Linear(_) = &layer.attention else {
            return Err(InferError::Config(
                "linear-attn layer expected (batched resident verify)".to_string(),
            ));
        };
        if !matches!(layer.mlp.as_ref(), Some(FeedForward::Dense(_))) {
            return Err(InferError::Config(
                "dense MLP expected (batched resident verify)".to_string(),
            ));
        }
        if layer.post_attention_norm.is_none() {
            return Err(InferError::Config(
                "post_norm missing (batched resident verify)".to_string(),
            ));
        }
        let state = layer_cache.linear.metal_state().ok_or_else(|| {
            InferError::Metal("resident linear-attn state missing (batched verify)".to_string())
        })?;
        let ResidentLayerBuffers::LinearDense(resolved) =
            arena.layers.get(index).ok_or_else(|| {
                InferError::Config(format!("resident weights missing for layer {index}"))
            })?
        else {
            return Err(InferError::Config(format!(
                "resident linear-attn dense weights missing for layer {index}"
            )));
        };
        let weights = LinearAttnDenseLayerWeights {
            input_norm: &resolved.input_norm,
            linear: &resolved.linear,
            post_norm: &resolved.post_norm,
            gate_proj: &resolved.gate_proj,
            up_proj: &resolved.up_proj,
            down_proj: &resolved.down_proj,
            tail_score: &arena.dense_tail_score,
        };
        arena.state.encode_linear_attn_dense_layer_rows(
            metal, encoder, owned, state, weights, la_spec, res_dims, rows, hidden, eps, layer_in,
            layer_out, captures,
        )
    }

    /// Microbench (slice 3, `SARAGOSSA_RUST_GPU_COUNTERS`) isolating the **MoE** and the
    /// **commit/wait overhead per command buffer**, the two unknowns that the
    /// per-layer segmentation does not separate (each layer = attn + MoE + 1 CB).
    ///
    /// `overhead` = K EMPTY command buffers (commit/wait only). `moe` = K resident
    /// MoEs (layer 0) via [`MetalExecutor::moe_gated_router_topk_shared`]
    /// (1 CB each). `pure MoE ≈ moe − overhead`; this lets us subtract the MoE from the
    /// layer times to isolate the attention mechanism. Pure measurement (no
    /// effect on generation). `None` if the model/backend does not lend itself to it.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn profile_moe_and_overhead(
        &self,
        queue: &metal::CommandQueueRef,
    ) -> Option<String> {
        let metal = self.forward_runtime().metal_executor()?;
        let Some(FeedForward::Moe(mlp)) = self.layers.first()?.mlp.as_ref() else {
            return None;
        };
        let (router, experts, top_k, shared_expert, shared_gate) = mlp.shared_metal_parts()?;
        // VARIED inputs (distinct token embeddings) → the router selects
        // different experts at each iteration → COLD weight reads
        // (realistic) instead of a single cache-resident expert set.
        let inputs: Vec<Tensor> = (0..64_usize)
            .filter_map(|token| embed_weight_tokens(&self.embed_tokens, &[token]).ok())
            .collect();
        if inputs.is_empty() {
            return None;
        }
        let iters = 256_u32;
        let warmup = 32_u32;
        let empty_cb = || -> Result<()> {
            let command_buffer = queue.new_command_buffer();
            command_buffer.new_compute_command_encoder().end_encoding();
            crate::metal_backend::commit_and_wait(command_buffer)
        };
        for _ in 0..warmup {
            empty_cb().ok()?;
        }
        let overhead_started = Instant::now();
        for _ in 0..iters {
            empty_cb().ok()?;
        }
        let overhead_ms = overhead_started.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        let run_moe = |step: usize| {
            metal.moe_gated_router_topk_shared(
                &inputs[step % inputs.len()],
                router,
                experts,
                top_k,
                shared_expert,
                shared_gate,
            )
        };
        for step in 0..warmup as usize {
            run_moe(step).ok()?;
        }
        let moe_started = Instant::now();
        for step in 0..iters as usize {
            run_moe(step).ok()?;
        }
        let moe_ms = moe_started.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        let moe_pure = (moe_ms - overhead_ms).max(0.0);
        let layers = self.layers.len() as f64;
        let split = if crate::decoder::flags::moe_micro_split_enabled() {
            match metal.profile_moe_shared_segments(
                inputs.first()?,
                router,
                experts,
                top_k,
                shared_expert,
                shared_gate,
                overhead_ms,
            ) {
                Ok(report) => format!(" | {report}"),
                Err(error) => format!(" | MoE split error: {error}"),
            }
        } else {
            String::new()
        };
        let linear_split = if crate::decoder::flags::linear_micro_split_enabled() {
            let report = (|| -> Option<String> {
                let la_config = self.config.linear_attention_config().ok()?;
                let la_spec = LinearAttentionStepSpec {
                    num_key_heads: la_config.num_key_heads,
                    num_value_heads: la_config.num_value_heads,
                    key_head_dim: la_config.key_head_dim,
                    value_head_dim: la_config.value_head_dim,
                    conv_kernel_dim: la_config.conv_kernel_dim,
                    rms_eps: la_config.rms_eps,
                    l2_qk_sigmoid_gate: false,
                };
                let key_dim = la_config.key_dim().ok()?;
                let value_dim = la_config.value_dim().ok()?;
                let conv_dim = key_dim.checked_mul(2)?.checked_add(value_dim)?;
                let input = inputs.first()?;
                let (_, hidden) = input.as_matrix().ok()?;
                let (layer_index, layer, attention) =
                    self.layers.iter().enumerate().find_map(|(index, layer)| {
                        let AttentionBlock::Linear(attention) = &layer.attention else {
                            return None;
                        };
                        Some((index, layer, attention.as_ref()))
                    })?;
                let dims = LinearAttnResidentDims {
                    in_dim: hidden,
                    conv_dim,
                    value_dim,
                    key_dim,
                };
                Some(
                    match metal.profile_linear_attn_dense_segments(
                        input,
                        Some((&layer.input_norm, self.config.rms_eps)),
                        attention.resident_weights(),
                        la_spec,
                        dims,
                        overhead_ms,
                    ) {
                        Ok(report) => format!(" | linear-attn layer {layer_index}: {report}"),
                        Err(error) => format!(" | linear-attn split error: {error}"),
                    },
                )
            })()
            .unwrap_or_else(|| " | linear-attn split unavailable".to_string());
            report
        } else {
            String::new()
        };
        Some(format!(
            "gpu microbench (layer 0, {iters} iters): overhead/CB {overhead_ms:.3} ms | \
             MoE+CB {moe_ms:.3} ms | pure MoE ≈ {moe_pure:.3} ms/layer → \
             total MoE ≈ {total:.3} ms/token (×{n}){split}{linear_split}",
            total = moe_pure * layers,
            n = self.layers.len(),
        ))
    }
}
