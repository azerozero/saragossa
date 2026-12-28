use super::super::*;
#[cfg(gpu_metal)]
use super::types::*;
#[cfg(gpu_metal)]
use crate::MetalExecutor;

#[cfg(gpu_metal)]
type GemmaTailBuffers = (Option<metal::Buffer>, Option<metal::Buffer>, Option<f32>);

#[cfg(gpu_metal)]
fn resolve_gemma_tail_buffers(
    metal: &MetalExecutor,
    layer: &DecoderLayer,
) -> Result<GemmaTailBuffers> {
    let Some(pre_norm) = layer.pre_feedforward_norm.as_ref() else {
        return Ok((None, None, None));
    };
    let post_norm = layer
        .post_feedforward_norm
        .as_ref()
        .ok_or_else(|| InferError::Config("post_feedforward_norm Gemma missing".to_string()))?;
    let layer_scalar = layer
        .layer_scalar
        .as_ref()
        .map(|scalar| {
            scalar
                .data()
                .first()
                .copied()
                .ok_or_else(|| InferError::Dimension("layer_scalar Gemma4 empty".to_string()))
        })
        .transpose()?;
    Ok((
        Some(metal.cached_buffer_from_f32(pre_norm.data(), "resident_gemma_pre_feedforward_norm")?),
        Some(
            metal
                .cached_buffer_from_f32(post_norm.data(), "resident_gemma_post_feedforward_norm")?,
        ),
        layer_scalar,
    ))
}

#[cfg(gpu_metal)]
fn resolve_gemma_parallel_moe_buffers(
    metal: &MetalExecutor,
    layer: &DecoderLayer,
    hidden: usize,
    dense_inter_dim: usize,
) -> Result<Option<ResidentGemmaParallelMoeBuffers>> {
    let Some(parallel_moe) = layer.parallel_moe.as_ref() else {
        return Ok(None);
    };
    let FeedForward::Moe(parallel_moe) = parallel_moe else {
        return Err(InferError::Config(
            "parallel_moe Gemma4 is not an MoE".to_string(),
        ));
    };
    let parts = parallel_moe.gemma4_metal_parts().ok_or_else(|| {
        InferError::Config("parallel_moe Gemma4 not encodable on Metal".to_string())
    })?;
    let required_norm = |value: Option<&Tensor>, label: &'static str| -> Result<metal::Buffer> {
        let value = value.ok_or_else(|| InferError::Config(format!("{label} Gemma4 missing")))?;
        if value.len() != hidden {
            return Err(InferError::Dimension(format!(
                "{label} Gemma4 len={}, expected {hidden}",
                value.len()
            )));
        }
        metal.cached_buffer_from_f32(value.data(), label)
    };
    let router_norm = parts
        .router_norm
        .map(|(weight, eps)| {
            if weight.len() != hidden || !eps.is_finite() || eps <= 0.0 {
                return Err(InferError::Dimension(format!(
                    "router_norm Gemma4 len={} eps={eps}, expected {hidden}",
                    weight.len()
                )));
            }
            Ok((
                metal.cached_buffer_from_f32(weight.data(), "resident_gemma4_router_norm")?,
                eps,
            ))
        })
        .transpose()?;
    let per_expert_scale = parts
        .per_expert_scale
        .map(|scale| {
            if scale.len() != parts.experts.len() {
                return Err(InferError::Dimension(format!(
                    "per_expert_scale Gemma4 len={}, expected {}",
                    scale.len(),
                    parts.experts.len()
                )));
            }
            metal.cached_buffer_from_f32(scale.data(), "resident_gemma4_per_expert_scale")
        })
        .transpose()?;

    Ok(Some(ResidentGemmaParallelMoeBuffers {
        post_feedforward_norm_1: required_norm(
            layer.post_feedforward_norm_1.as_ref(),
            "resident_gemma4_post_feedforward_norm_1",
        )?,
        moe: metal.resolve_moe_routed_weights(parts.router, parts.experts)?,
        top_k: parts.top_k,
        router_norm,
        per_expert_scale,
        pre_feedforward_norm_2: required_norm(
            layer.pre_feedforward_norm_2.as_ref(),
            "resident_gemma4_pre_feedforward_norm_2",
        )?,
        post_feedforward_norm_2: required_norm(
            layer.post_feedforward_norm_2.as_ref(),
            "resident_gemma4_post_feedforward_norm_2",
        )?,
        dense_inter_dim,
    }))
}

/// True if all expert projections are affine: the resident MoE stack
/// (`build_stacked_affine`) accepts nothing else.
#[cfg(gpu_metal)]
fn experts_are_affine(experts: &[GatedMlp]) -> bool {
    experts.iter().all(|expert| {
        let (gate, up, down) = expert.projections();
        [gate, up, down]
            .iter()
            .all(|linear| linear.weight().affine_quantized().is_some())
    })
}

impl CausalDecoder {
    /// True if the MTP head meets the resident decode contract. Otherwise (MoE without
    /// output gate, non-softmax router, non-affine experts), the reason is
    /// traced and the MTP arena stays absent.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn resident_mtp_head_supported(&self, head: &MtpHead) -> bool {
        let FeedForward::Moe(mlp) = &head.layer.mlp else {
            return true;
        };
        let reason = if !self.config.attn_output_gate {
            Some("attn_output_gate missing")
        } else {
            match mlp.shared_metal_parts() {
                None => Some("MoE outside the contract (softmax + gated shared expert)"),
                Some((_, experts, ..)) if !experts_are_affine(experts) => {
                    Some("non-affine experts")
                }
                Some(_) => None,
            }
        };
        if let Some(reason) = reason {
            if crate::decoder::flags::trace_resident_enabled() {
                stderrln!("full resident decode: MTP arena disabled, MoE head: {reason}");
            }
            return false;
        }
        true
    }

    /// Resident buffers of the MTP head layer: dense MLP (27B) or MoE
    /// with a shared expert (35B-A3B), same resolution as the trunk layer.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an MoE head outside the resident contract
    /// (non-softmax router, missing shared expert, non-affine experts).
    #[cfg(gpu_metal)]
    fn resident_mtp_layer(
        &self,
        metal: &MetalExecutor,
        head: &MtpHead,
        qkv_proj: Option<MetalLinearWeightBuffers>,
        v_proj: &Linear,
        q_norm: &Tensor,
        k_norm: &Tensor,
    ) -> Result<ResidentMtpLayer> {
        let theta = self.config.rope_theta.ok_or_else(|| {
            InferError::Config("rope_theta missing (resident MTP setup)".to_string())
        })?;
        let head_dim = self.config.head_dim.ok_or_else(|| {
            InferError::Config("head_dim missing (resident MTP setup)".to_string())
        })?;
        let rope_frequencies =
            metal.rope_frequencies(theta, self.config.rope_dims.unwrap_or(head_dim))?;
        let input_norm = metal
            .cached_buffer_from_f32(head.layer.input_norm.data(), "resident_mtp_input_norm")?;
        let q_proj = metal.resolve_linear_weight_buffers(
            head.layer.attention.q_proj.weight(),
            "resident_mtp_q_proj",
        )?;
        let k_proj = metal.resolve_linear_weight_buffers(
            head.layer.attention.k_proj.weight(),
            "resident_mtp_k_proj",
        )?;
        let v_proj = metal.resolve_linear_weight_buffers(v_proj.weight(), "resident_mtp_v_proj")?;
        let o_proj = metal.resolve_linear_weight_buffers(
            head.layer.attention.o_proj.weight(),
            "resident_mtp_o_proj",
        )?;
        let q_norm = metal.cached_buffer_from_f32(q_norm.data(), "resident_mtp_q_norm")?;
        let k_norm = metal.cached_buffer_from_f32(k_norm.data(), "resident_mtp_k_norm")?;
        let post_norm = metal.cached_buffer_from_f32(
            head.layer.post_attention_norm.data(),
            "resident_mtp_post_norm",
        )?;
        match &head.layer.mlp {
            FeedForward::Dense(mlp) => {
                let (gate_proj, up_proj, down_proj) = mlp.projections();
                Ok(ResidentMtpLayer::Dense(ResidentFullDenseBuffers {
                    rope_frequencies,
                    sigmoid_moe: None,
                    input_norm,
                    qkv_proj,
                    value_norm: false,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm: Some(q_norm),
                    k_norm: Some(k_norm),
                    post_norm,
                    pre_feedforward_norm: None,
                    post_feedforward_norm: None,
                    layer_scalar: None,
                    gate_proj: metal
                        .resolve_linear_weight_buffers(gate_proj.weight(), "resident_mtp_gate")?,
                    up_proj: metal
                        .resolve_linear_weight_buffers(up_proj.weight(), "resident_mtp_up")?,
                    down_proj: metal
                        .resolve_linear_weight_buffers(down_proj.weight(), "resident_mtp_down")?,
                    parallel_moe: None,
                }))
            }
            FeedForward::Moe(mlp) => {
                if !self.config.attn_output_gate {
                    return Err(InferError::Config(
                        "resident MoE MTP head: attn_output_gate required".to_string(),
                    ));
                }
                let (router, experts, top_k, shared_expert, shared_gate) =
                    mlp.shared_metal_parts().ok_or_else(|| {
                        InferError::Config(
                            "MoE MTP head outside the resident contract (softmax + gated shared expert)"
                                .to_string(),
                        )
                    })?;
                if !experts_are_affine(experts) {
                    return Err(InferError::Config(
                        "resident MoE MTP head: affine experts required (quantize at load)"
                            .to_string(),
                    ));
                }
                Ok(ResidentMtpLayer::Moe(ResidentFullMoeBuffers {
                    rope_frequencies,
                    input_norm,
                    qkv_proj,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    post_norm,
                    pre_feedforward_norm: None,
                    post_feedforward_norm: None,
                    layer_scalar: None,
                    moe: metal.resolve_moe_shared_weights(
                        router,
                        experts,
                        shared_expert,
                        shared_gate,
                    )?,
                    top_k,
                }))
            }
        }
    }

    /// Returns `true` if the FULL resident decode (1c) applies: a
    /// Metal executor, valid GQA dimensions, a biasless lm_head (GPU argmax),
    /// and ALL layers encodable in resident mode
    /// ([`DecoderLayer::supports_resident_full`]).
    ///
    /// UPSTREAM validation (major reservation 6): the resident forward is
    /// all-or-nothing: either the single command buffer is entirely GPU, or we
    /// fall back to per-op BEFORE starting, never a CPU readback in the middle.
    #[cfg(gpu_metal)]
    pub(crate) fn supports_resident_full_decode(&self) -> bool {
        let unsupported = self.resident_full_decode_unsupported_reason();
        if let Some(reason) = unsupported.as_ref() {
            if crate::decoder::flags::trace_resident_enabled() {
                stderrln!("full resident decode disabled: {reason}");
            }
            return false;
        }
        true
    }

    #[cfg(gpu_metal)]
    fn resident_full_decode_unsupported_reason(&self) -> Option<String> {
        if self.resident_metal().is_none() {
            return Some("Metal executor missing".to_string());
        }
        if self.config.head_dim.is_none() {
            return Some("head_dim missing".to_string());
        }
        if self.config.num_attention_heads == 0 {
            return Some("num_attention_heads is zero".to_string());
        }
        for index in 0..self.layers.len() {
            if !self.plan.layers[index].resident_full {
                continue;
            }
            let Ok(head_dim) = self.plan.layers[index].resident.head_dim() else {
                return Some(format!("layer {index}: head_dim missing"));
            };
            let kv_heads = self.plan.layers[index].resident.kv_heads;
            if head_dim == 0
                || kv_heads == 0
                || !self.config.num_attention_heads.is_multiple_of(kv_heads)
            {
                return Some(format!(
                    "layer {index}: invalid GQA q_heads={} kv_heads={kv_heads} head_dim={head_dim}",
                    self.config.num_attention_heads
                ));
            }
        }
        if self.lm_head.bias().is_some() {
            return Some("biased lm_head".to_string());
        }
        // The resident full-attn path ALWAYS fuses norm+RoPE at the position
        // (`encode_rms_norm_rope_decode`) → require rope_theta present (otherwise the
        // per-op path would do rms_norm without RoPE, divergence).
        if self.config.rope_theta.is_none() {
            return Some("rope_theta missing".to_string());
        }
        // The resident kernels only implement rotate-half: any other
        // RoPE pairing falls back to the per-op path (which supports it).
        if self.config.rope_style != RopeStyle::Halves {
            return Some(format!(
                "rope_style {:?} unsupported",
                self.config.rope_style
            ));
        }
        // The resident kernels also apply raw RoPE positions:
        // exclude any model with linear rope_scaling (defense-in-depth — Gemma
        // is already out of scope through its per-layer double feed-forward norm).
        if self.config.rope_position_scale.is_some() {
            return Some("rope_position_scale present".to_string());
        }
        if !decode_resident_full_linear_enabled() && self.has_resident_linear_attention_layer() {
            return Some(
                "linear-attn layers in full resident decode disabled \
                 (SARAGOSSA_RUST_DECODE_RESIDENT_FULL_LINEAR=0)"
                    .to_string(),
            );
        }
        self.layers.iter().enumerate().find_map(|(index, layer)| {
            if layer.supports_resident_full() {
                None
            } else {
                let reason = resident_full_layer_unsupported_reason(layer)
                    .unwrap_or_else(|| "unknown reason".to_string());
                Some(format!("layer {index}: {reason}"))
            }
        })
    }

    /// bf16 resident KV by default for a generation: sampled, or
    /// greedy on a prompt of at least `kv_bf16_greedy_min_tokens` positions, where
    /// KV bandwidth dominates decode (greedy MTP 32k 35.6 → 40.9 tok/s,
    /// 64k 25.7 → 31.4 tok/s, footprint −2.3 / −4.6 GB, 25 Oct 2026, 27B 4-bit;
    /// only text divergence seen at 64k, a near-tie with margin 0.0015 against
    /// 3.09 median). Short greedy stays f32 for its md5 oracles; the
    /// extension arenas, TTS and oracles pass `false`: their rows read back
    /// to the CPU cache stay exact f32. Resident DFlash follows this rule.
    // NOTE: The md5 oracles of the pairwise harness cover short prompts
    // (≤ 3.5k tokens) and do not cross this threshold; ctxbench checks
    // markers, not md5.
    pub(in crate::decoder) fn resident_kv_bf16(sampled: bool, prompt_len: usize) -> bool {
        sampled || prompt_len >= crate::runtime_flags::kv_bf16_greedy_min_tokens()
    }

    /// Prepares resident full-attn decode: allocates the GPU KV buffers of the
    /// full-attn layers and seeds them from the prefill K/V (rope'd) (CPU,
    /// `keys`/`values`). A layer without a consistent prefill KV stays on the CPU
    /// path (`full` left as `None`) → activation is safe and incremental.
    ///
    /// # Errors
    ///
    /// Returns an error if the resident kernel compilation, an allocation or
    /// the seed fails.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn setup_resident_decode(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        kv_bf16: bool,
    ) -> Result<()> {
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(());
        };
        let q_heads = self.config.num_attention_heads;
        if q_heads == 0 {
            return Ok(());
        }
        let prefill_len = cache.position;
        let capacity = prefill_len
            .checked_add(max_new_tokens)
            .ok_or_else(|| InferError::Dimension("resident KV capacity overflows".to_string()))?;
        if capacity == 0 {
            return Ok(());
        }
        let arena = DecodeResidentState::new(metal.device().clone())?;
        for (index, layer_cache) in cache.layers.iter_mut().enumerate() {
            if !self.plan.layers[index].resident_full {
                continue;
            }
            let head_dim = self.plan.layers[index].resident.head_dim()?;
            let kv_heads = self.plan.layers[index].resident.kv_heads;
            if head_dim == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
                continue;
            }
            let kv_dim = kv_heads.checked_mul(head_dim).ok_or_else(|| {
                InferError::Dimension("resident full-attn kv_dim overflows".to_string())
            })?;
            // Seed from the prefill K/V (rope'd); if missing/inconsistent, the
            // layer stays on the CPU path (oracle), no error.
            if layer_cache.keys.len() != prefill_len * kv_dim
                || layer_cache.values.len() != prefill_len * kv_dim
            {
                continue;
            }
            layer_cache.full = Some(resident_full_attention_state(
                &arena,
                layer_cache,
                (capacity, prefill_len),
                (q_heads, kv_heads, head_dim),
                kv_bf16,
                (
                    self.plan.layers[index].resident.sliding_window.is_some(),
                    self.layer_kv_adoption_allowed(index),
                ),
                None,
            )?);
        }
        Ok(())
    }

    /// Prepares the FULL resident decode (1c): validates that ALL per-layer states
    /// are ready (full-attn KV seedable from the prefill, linear-attn conv/ssm state
    /// populated by the per-op resident prefill), allocates the arena + the
    /// hidden ping-pong + the token `u32` buffer, then seeds the full-attn KVs.
    ///
    /// Returns `Ok(false)` (all-or-nothing, MAJOR 6) if a precondition is missing
    /// → the caller falls back to per-op with NO mutation left (validation BEFORE
    /// seeding); `Ok(true)` if the resident arena is ready in `cache.resident`.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel compilation, an allocation or a seed
    /// fails.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn setup_resident_full_decode(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        draft_headroom: usize,
        kv_bf16: bool,
    ) -> Result<bool> {
        self.setup_resident_full_decode_with_slot(cache, max_new_tokens, draft_headroom, 0, kv_bf16)
    }

    /// Light-batch variant of [`Self::setup_resident_full_decode`]: `slot`
    /// namespaces the executor's label-keyed scratch for this stream
    /// (slot 0 = historical single-stream path, keys unchanged).
    ///
    /// `draft_headroom` = speculative draft depth (0 outside speculation). Speculative
    /// decode appends the draft rows BEFORE truncating the rejected ones:
    /// the KV length therefore transiently exceeds the number of committed tokens, by
    /// up to `max_draft`. Without this margin, a generation that runs to the end of its
    /// budget overflows (`resident KV append: capacity N reached`) — seen at D3,
    /// latent at D2 depending on the alignment of the last step.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn setup_resident_full_decode_with_slot(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        draft_headroom: usize,
        slot: u64,
        kv_bf16: bool,
    ) -> Result<bool> {
        self.setup_resident_full_decode_inner(
            cache,
            max_new_tokens,
            draft_headroom,
            slot,
            kv_bf16,
            None,
        )
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn setup_resident_full_decode_with_mtp_history(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        draft_headroom: usize,
        kv_bf16: bool,
        history: Option<&LayerKvCache>,
    ) -> Result<bool> {
        self.setup_resident_full_decode_inner(
            cache,
            max_new_tokens,
            draft_headroom,
            0,
            kv_bf16,
            history,
        )
    }

    #[cfg(gpu_metal)]
    #[allow(
        clippy::too_many_arguments,
        reason = "setup shared by the slots and the MTP seeding"
    )]
    fn setup_resident_full_decode_inner(
        &self,
        cache: &mut CausalDecoderCache,
        max_new_tokens: usize,
        draft_headroom: usize,
        slot: u64,
        kv_bf16: bool,
        mtp_history: Option<&LayerKvCache>,
    ) -> Result<bool> {
        let Some(metal) = self.resident_metal() else {
            return Ok(false);
        };
        let Some(base_head_dim) = self.config.head_dim else {
            return Ok(false);
        };
        let q_heads = self.config.num_attention_heads;
        let base_kv_heads = self.config.num_key_value_heads;
        if q_heads == 0 || base_kv_heads == 0 || base_head_dim == 0 {
            return Ok(false);
        }
        let hidden = self.final_norm.data().len();
        if hidden == 0 {
            return Ok(false);
        }
        let prefill_len = cache.position;
        let capacity = prefill_len
            .checked_add(max_new_tokens)
            .and_then(|value| value.checked_add(draft_headroom))
            .ok_or_else(|| InferError::Dimension("resident KV capacity overflows".to_string()))?;
        if capacity == 0 {
            return Ok(false);
        }
        // Validation BEFORE any mutation (all-or-nothing): full-attn KV seedable and
        // linear-attn conv/ssm state present (populated by the per-op resident prefill).
        for (index, layer_cache) in cache.layers.iter().enumerate() {
            if self.plan.layers[index].resident_full {
                let head_dim = self.plan.layers[index].resident.head_dim()?;
                let kv_heads = self.plan.layers[index].resident.kv_heads;
                if head_dim == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
                    return Ok(false);
                }
                let kv_dim = kv_heads.checked_mul(head_dim).ok_or_else(|| {
                    InferError::Dimension("resident full-attn kv_dim overflows".to_string())
                })?;
                if layer_cache.keys.len() != prefill_len * kv_dim
                    || layer_cache.values.len() != prefill_len * kv_dim
                {
                    if crate::decoder::flags::trace_resident_enabled() {
                        stderrln!(
                            "full resident decode setup disabled: layer {index} KV full len keys={} values={} expected={}",
                            layer_cache.keys.len(),
                            layer_cache.values.len(),
                            prefill_len * kv_dim
                        );
                    }
                    return Ok(false);
                }
            } else if layer_cache.linear.metal_state().is_none() {
                if crate::decoder::flags::trace_resident_enabled() {
                    stderrln!(
                        "full resident decode setup disabled: layer {index} Metal linear-attn state missing"
                    );
                }
                return Ok(false);
            }
        }
        // NOTE: arena over the memory budget → we DEGRADE to per-op decode
        // (lower footprint) instead of failing the generation — same fallback
        // pattern as the neighboring early returns. That is the spirit of the guard:
        // keep going with less memory, never freeze or break the turn.
        if let Err(error) = self.check_resident_full_decode_allocation(
            cache,
            capacity,
            hidden,
            max_new_tokens,
            kv_bf16,
            mtp_history,
        ) {
            if crate::decoder::flags::trace_resident_enabled() {
                stderrln!("full resident decode setup disabled: memory budget ({error})");
            }
            return Ok(false);
        }
        // Phase 2 instrumentation (byte-id, off the prod path): quantifies the
        // setup sub-items to tell the invariant (poolable) from the
        // prompt-dependent. See `SARAGOSSA_RUST_MTP_SETUP_TRACE`.
        let trace_setup = crate::decoder::flags::mtp_setup_trace_enabled();
        if trace_setup {
            // Empties the global accumulator before the loop to attribute only
            // the concats of THIS setup.
            let _ = crate::metal_backend::take_concat_profile();
        }
        let t_weights = trace_setup.then(std::time::Instant::now);
        // GPU alloc before building the weight buffers: the delta emitted in the
        // trace measures the VRAM added by the concats (held by the concat cache
        // when active, transient otherwise) — memory cost of the cache.
        let alloc_before = trace_setup.then(|| metal.device().current_allocated_size());
        let mut layer_buffers = Vec::with_capacity(self.layers.len());
        for (index, layer) in self.layers.iter().enumerate() {
            if self.plan.layers[index].resident_full {
                let AttentionBlock::Full(attention) = &layer.attention else {
                    return Ok(false);
                };
                // Without QK-norm (Llama, Mistral), only the dense tail is wired.
                let (q_norm, k_norm) = (attention.q_norm.as_ref(), attention.k_norm.as_ref());
                if q_norm.is_some() != k_norm.is_some() {
                    return Ok(false);
                }
                // Same geometry as decode, resolved once per layer.
                let theta = self.config.rope_theta.ok_or_else(|| {
                    InferError::Config("rope_theta missing (resident setup)".to_string())
                })?;
                let rope = self.plan.layers[index]
                    .resident
                    .resident_full_attn_layer_dims(0, 0, 0.0, theta)?;
                let rope_frequencies = metal.rope_frequencies_scaled(
                    rope.theta,
                    rope.rope_frequency_dim,
                    self.config.rope_llama3,
                )?;
                let v_proj = attention.resident_v_proj();
                let Some(post_norm) = layer.post_attention_norm.as_ref() else {
                    return Ok(false);
                };
                // flint MoE: shared expert without gate carried by the dense tail,
                // plus sigmoid routing (see `FullAttnDenseLayerWeights::sigmoid_moe`).
                let sigmoid_moe = match layer.mlp.as_ref() {
                    Some(FeedForward::Moe(mlp)) => mlp.sigmoid_metal_parts(),
                    _ => None,
                };
                match layer.mlp.as_ref() {
                    Some(FeedForward::Moe(mlp)) if sigmoid_moe.is_none() => {
                        let (Some(q_norm), Some(k_norm)) = (q_norm, k_norm) else {
                            return Ok(false);
                        };
                        let (pre_feedforward_norm, post_feedforward_norm, layer_scalar) =
                            resolve_gemma_tail_buffers(metal, layer)?;
                        let input_norm = metal.cached_buffer_from_f32(
                            layer.input_norm.data(),
                            "resident_full_input_norm",
                        )?;
                        let qkv_proj = if decode_resident_full_qkv_concat_enabled() {
                            match metal.resolve_concat_linear_weight_buffers(
                                &[
                                    attention.q_proj.weight(),
                                    attention.k_proj.weight(),
                                    v_proj.weight(),
                                ],
                                "resident_full_qkv_proj",
                            ) {
                                Ok(weights) => Some(weights),
                                Err(InferError::Dimension(_)) => None,
                                Err(error) => return Err(error),
                            }
                        } else {
                            None
                        };
                        let o_proj = metal.resolve_linear_weight_buffers(
                            attention.o_proj.weight(),
                            "resident_full_o_proj",
                        )?;
                        let q_norm =
                            metal.cached_buffer_from_f32(q_norm.data(), "resident_full_q_norm")?;
                        let k_norm =
                            metal.cached_buffer_from_f32(k_norm.data(), "resident_full_k_norm")?;
                        let post_norm = metal
                            .cached_buffer_from_f32(post_norm.data(), "resident_full_post_norm")?;
                        if let Some((router, experts, top_k, shared_expert, shared_gate)) =
                            mlp.shared_metal_parts()
                        {
                            layer_buffers.push(ResidentLayerBuffers::FullMoe(
                                ResidentFullMoeBuffers {
                                    rope_frequencies,
                                    input_norm,
                                    qkv_proj,
                                    q_proj: metal.resolve_linear_weight_buffers(
                                        attention.q_proj.weight(),
                                        "resident_full_q_proj",
                                    )?,
                                    k_proj: metal.resolve_linear_weight_buffers(
                                        attention.k_proj.weight(),
                                        "resident_full_k_proj",
                                    )?,
                                    v_proj: metal.resolve_linear_weight_buffers(
                                        v_proj.weight(),
                                        "resident_full_v_proj",
                                    )?,
                                    o_proj,
                                    q_norm,
                                    k_norm,
                                    post_norm,
                                    pre_feedforward_norm,
                                    post_feedforward_norm,
                                    layer_scalar,
                                    moe: metal.resolve_moe_shared_weights(
                                        router,
                                        experts,
                                        shared_expert,
                                        shared_gate,
                                    )?,
                                    top_k,
                                },
                            ));
                        } else if let Some((router, experts, top_k)) = mlp.metal_parts() {
                            let Some(qkv_proj) = qkv_proj else {
                                return Ok(false);
                            };
                            layer_buffers.push(ResidentLayerBuffers::FullRouted(
                                ResidentFullRoutedBuffers {
                                    rope_frequencies,
                                    input_norm,
                                    qkv_proj,
                                    o_proj,
                                    q_norm,
                                    k_norm,
                                    post_norm,
                                    pre_feedforward_norm,
                                    post_feedforward_norm,
                                    layer_scalar,
                                    moe: metal.resolve_moe_routed_weights(router, experts)?,
                                    top_k,
                                },
                            ));
                        } else {
                            return Ok(false);
                        }
                    }
                    Some(mlp) => {
                        let (dense_mlp, sigmoid_moe) = match (mlp, sigmoid_moe) {
                            (FeedForward::Dense(mlp), _) => (mlp.as_ref(), None),
                            (FeedForward::Moe(_), Some((router, experts, top_k, shared))) => (
                                shared,
                                Some((metal.resolve_moe_routed_weights(router, experts)?, top_k)),
                            ),
                            (FeedForward::Moe(_), None) => return Ok(false),
                        };
                        let (pre_feedforward_norm, post_feedforward_norm, layer_scalar) =
                            resolve_gemma_tail_buffers(metal, layer)?;
                        let (gate_proj, up_proj, down_proj) = dense_mlp.projections();
                        let dense_inter_dim =
                            gate_proj.weight().shape().first().copied().ok_or_else(|| {
                                InferError::Dimension(
                                    "Gemma4 gate_proj without an output dimension".to_string(),
                                )
                            })?;
                        let parallel_moe = resolve_gemma_parallel_moe_buffers(
                            metal,
                            layer,
                            hidden,
                            dense_inter_dim,
                        )?;
                        let qkv_sources = [
                            attention.q_proj.weight(),
                            attention.k_proj.weight(),
                            v_proj.weight(),
                        ];
                        // NOTE: flint (sinks) concatenates q/k/v: one projection
                        // instead of three, each qmv row computed
                        // identically. Its copy of the storage-backed weights
                        // (~250 MB) is only made if it fits, itself included,
                        // in the VRAM budget; otherwise three projections. The
                        // other models keep their rule: no duplication.
                        let concat_allowed = if self.config.attention_sinks {
                            metal.concat_copy_fits_vram_budget(&qkv_sources)
                        } else {
                            !metal.concat_would_duplicate_affine_storage(&qkv_sources)
                        };
                        let qkv_proj =
                            if decode_resident_full_qkv_concat_enabled() && concat_allowed {
                                match metal.resolve_concat_linear_weight_buffers(
                                    &qkv_sources,
                                    "resident_dense_full_qkv_proj",
                                ) {
                                    Ok(weights) => Some(weights),
                                    Err(InferError::Dimension(_)) => None,
                                    Err(error) => return Err(error),
                                }
                            } else {
                                None
                            };
                        layer_buffers.push(ResidentLayerBuffers::FullDense(
                            ResidentFullDenseBuffers {
                                rope_frequencies,
                                input_norm: metal.cached_buffer_from_f32(
                                    layer.input_norm.data(),
                                    "resident_dense_full_input_norm",
                                )?,
                                qkv_proj,
                                value_norm: attention.value_norm,
                                q_proj: metal.resolve_linear_weight_buffers(
                                    attention.q_proj.weight(),
                                    "resident_dense_full_q_proj",
                                )?,
                                k_proj: metal.resolve_linear_weight_buffers(
                                    attention.k_proj.weight(),
                                    "resident_dense_full_k_proj",
                                )?,
                                v_proj: metal.resolve_linear_weight_buffers(
                                    v_proj.weight(),
                                    "resident_dense_full_v_proj",
                                )?,
                                o_proj: metal.resolve_linear_weight_buffers(
                                    attention.o_proj.weight(),
                                    "resident_dense_full_o_proj",
                                )?,
                                q_norm: q_norm
                                    .map(|norm| {
                                        metal.cached_buffer_from_f32(
                                            norm.data(),
                                            "resident_dense_full_q_norm",
                                        )
                                    })
                                    .transpose()?,
                                k_norm: k_norm
                                    .map(|norm| {
                                        metal.cached_buffer_from_f32(
                                            norm.data(),
                                            "resident_dense_full_k_norm",
                                        )
                                    })
                                    .transpose()?,
                                post_norm: metal.cached_buffer_from_f32(
                                    post_norm.data(),
                                    "resident_dense_full_post_norm",
                                )?,
                                pre_feedforward_norm,
                                post_feedforward_norm,
                                layer_scalar,
                                gate_proj: metal.resolve_linear_weight_buffers(
                                    gate_proj.weight(),
                                    "resident_dense_gate_proj",
                                )?,
                                up_proj: metal.resolve_linear_weight_buffers(
                                    up_proj.weight(),
                                    "resident_dense_up_proj",
                                )?,
                                down_proj: metal.resolve_linear_weight_buffers(
                                    down_proj.weight(),
                                    "resident_dense_down_proj",
                                )?,
                                parallel_moe,
                                sigmoid_moe,
                            },
                        ));
                    }
                    _ => layer_buffers.push(ResidentLayerBuffers::Other),
                }
            } else {
                let AttentionBlock::Linear(linear) = &layer.attention else {
                    return Ok(false);
                };
                let Some(post_norm) = layer.post_attention_norm.as_ref() else {
                    return Ok(false);
                };
                match layer.mlp.as_ref() {
                    Some(FeedForward::Moe(mlp)) => {
                        let Some((router, experts, top_k, shared_expert, shared_gate)) =
                            mlp.shared_metal_parts()
                        else {
                            return Ok(false);
                        };
                        layer_buffers.push(ResidentLayerBuffers::LinearMoe(
                            ResidentLinearMoeBuffers {
                                input_norm: metal.cached_buffer_from_f32(
                                    layer.input_norm.data(),
                                    "resident_linear_input_norm",
                                )?,
                                linear: metal.resolve_linear_attn_resident_dense_weights(
                                    linear.resident_weights(),
                                )?,
                                post_norm: metal.cached_buffer_from_f32(
                                    post_norm.data(),
                                    "resident_linear_post_norm",
                                )?,
                                moe: metal.resolve_moe_shared_weights(
                                    router,
                                    experts,
                                    shared_expert,
                                    shared_gate,
                                )?,
                                top_k,
                            },
                        ));
                    }
                    Some(FeedForward::Dense(mlp)) => {
                        let (gate_proj, up_proj, down_proj) = mlp.projections();
                        layer_buffers.push(ResidentLayerBuffers::LinearDense(
                            ResidentLinearDenseBuffers {
                                input_norm: metal.cached_buffer_from_f32(
                                    layer.input_norm.data(),
                                    "resident_dense_linear_input_norm",
                                )?,
                                linear: metal.resolve_linear_attn_resident_dense_weights(
                                    linear.resident_weights(),
                                )?,
                                post_norm: metal.cached_buffer_from_f32(
                                    post_norm.data(),
                                    "resident_dense_linear_post_norm",
                                )?,
                                gate_proj: metal.resolve_linear_weight_buffers(
                                    gate_proj.weight(),
                                    "resident_dense_gate_proj",
                                )?,
                                up_proj: metal.resolve_linear_weight_buffers(
                                    up_proj.weight(),
                                    "resident_dense_up_proj",
                                )?,
                                down_proj: metal.resolve_linear_weight_buffers(
                                    down_proj.weight(),
                                    "resident_dense_down_proj",
                                )?,
                            },
                        ));
                    }
                    _ => layer_buffers.push(ResidentLayerBuffers::Other),
                }
            }
        }
        if let Some(t) = t_weights {
            let (concat_us, concat_count) = crate::metal_backend::take_concat_profile();
            let gpu_alloc_delta_mb = alloc_before
                .map(|before| {
                    metal
                        .device()
                        .current_allocated_size()
                        .saturating_sub(before) as f64
                        / 1e6
                })
                .unwrap_or(0.0);
            stderrln!(
                "mtp_setup weight_buffers_us={} concat_us={concat_us} concat_count={concat_count} layers={} gpu_alloc_delta_mb={gpu_alloc_delta_mb:.1}",
                t.elapsed().as_micros(),
                self.layers.len()
            );
        }
        let t_arena_new = trace_setup.then(std::time::Instant::now);
        let mut arena = DecodeResidentState::new(metal.device().clone())?;
        if let Some(t) = t_arena_new {
            stderrln!("mtp_setup arena_new_kernels_us={}", t.elapsed().as_micros());
        }
        arena.set_scratch_namespace(slot);
        if self.config.parallel_moe {
            arena.prepare_pipeline_scratch(RESIDENT_PIPELINE_WINDOW);
        } else if self.qwen_moe_ahead_enabled() {
            arena.prepare_pipeline_scratch(2);
        }
        let t_kv_seed = trace_setup.then(std::time::Instant::now);
        for (index, layer_cache) in cache.layers.iter_mut().enumerate() {
            if !self.plan.layers[index].resident_full {
                continue;
            }
            let head_dim = self.plan.layers[index].resident.head_dim()?;
            let kv_heads = self.plan.layers[index].resident.kv_heads;
            let sinks = match &self.layers[index].attention {
                AttentionBlock::Full(attention) => attention.sinks.as_ref(),
                AttentionBlock::Linear(_) => None,
            };
            match resident_full_attention_state(
                &arena,
                layer_cache,
                (capacity, prefill_len),
                (q_heads, kv_heads, head_dim),
                kv_bf16,
                // Sinks have no quantized variant: dense KV, like
                // a sliding window.
                (
                    self.plan.layers[index].resident.sliding_window.is_some() || sinks.is_some(),
                    self.layer_kv_adoption_allowed(index),
                ),
                self.memory_guard.as_ref(),
            ) {
                Ok(mut full) => {
                    if let Some(sinks) = sinks {
                        full.set_sinks(
                            &arena,
                            metal
                                .cached_buffer_from_f32(sinks.data(), "resident_attention_sinks")?,
                        )?;
                    }
                    layer_cache.full = Some(full);
                }
                // Adoption missed outside the budget: per-op decode, like the guard.
                Err(InferError::MemoryGuard(error)) => {
                    for layer_cache in &mut cache.layers {
                        layer_cache.full = None;
                    }
                    if crate::decoder::flags::trace_resident_enabled() {
                        stderrln!("full resident decode setup disabled: memory budget ({error})");
                    }
                    return Ok(false);
                }
                Err(error) => return Err(error),
            }
        }
        if let Some(t) = t_kv_seed {
            stderrln!(
                "mtp_setup kv_seed_us={} kv_bf16={kv_bf16}",
                t.elapsed().as_micros()
            );
        }
        let t_mtp_arena = trace_setup.then(std::time::Instant::now);
        let hidden_a = arena.persistent(hidden, GpuElement::F32)?;
        let hidden_b = arena.persistent(hidden, GpuElement::F32)?;
        let mut pipeline_hidden_ring = Vec::with_capacity(RESIDENT_PIPELINE_WINDOW);
        pipeline_hidden_ring.push((hidden_a.clone(), hidden_b.clone()));
        for _ in 1..RESIDENT_PIPELINE_WINDOW {
            pipeline_hidden_ring.push((
                arena.persistent(hidden, GpuElement::F32)?,
                arena.persistent(hidden, GpuElement::F32)?,
            ));
        }
        let index = arena.persistent(1, GpuElement::U32)?;
        let mut index_ring = Vec::with_capacity(RESIDENT_PIPELINE_WINDOW);
        for _ in 0..RESIDENT_PIPELINE_WINDOW {
            index_ring.push(arena.persistent(1, GpuElement::U32)?);
        }
        // A head outside the resident contract disables the MTP arena (trace) instead of
        // failing the whole resident decode: same policy as before the MoE head.
        let mtp =
            if let Some(head) = self
                .mtp
                .as_ref()
                .filter(|head| self.resident_mtp_head_supported(head))
            {
                let q_norm = head.layer.attention.q_norm.as_ref().ok_or_else(|| {
                    InferError::Config("MTP q_norm missing (resident)".to_string())
                })?;
                let k_norm = head.layer.attention.k_norm.as_ref().ok_or_else(|| {
                    InferError::Config("MTP k_norm missing (resident)".to_string())
                })?;
                let v_proj = head.layer.attention.v_proj.as_ref().ok_or_else(|| {
                    InferError::Config("MTP v_proj missing (resident)".to_string())
                })?;
                let qkv_sources = [
                    head.layer.attention.q_proj.weight(),
                    head.layer.attention.k_proj.weight(),
                    v_proj.weight(),
                ];
                let qkv_proj = if metal.concat_would_duplicate_affine_storage(&qkv_sources) {
                    None
                } else {
                    match metal
                        .resolve_concat_linear_weight_buffers(&qkv_sources, "resident_mtp_qkv_proj")
                    {
                        Ok(weights) => Some(weights),
                        Err(InferError::Dimension(_)) => None,
                        Err(error) => return Err(error),
                    }
                };
                // MTP arena KV: same resolved f32/bf16 dtype as the main KV,
                // never quantized (its oracle compares the raw bytes).
                let t_seed = trace_setup.then(std::time::Instant::now);
                let kv = if let Some(history) = mtp_history {
                    match resident_full_attention_state(
                        &arena,
                        history,
                        (capacity, history.len()),
                        (q_heads, base_kv_heads, base_head_dim),
                        kv_bf16,
                        (true, true),
                        self.memory_guard.as_ref(),
                    ) {
                        Ok(kv) => kv,
                        Err(InferError::MemoryGuard(error)) => {
                            // The claim can be taken after the estimate. The
                            // already installed trunk must return its allocations
                            // and its claims before the f32 rebuild.
                            for layer_cache in &mut cache.layers {
                                layer_cache.full = None;
                            }
                            cache.resident = None;
                            if crate::decoder::flags::trace_resident_enabled() {
                                stderrln!("resident MTP setup disabled: memory budget ({error})");
                            }
                            return Ok(false);
                        }
                        Err(error) => return Err(error),
                    }
                } else {
                    arena.full_attention_dense(
                        capacity,
                        q_heads,
                        base_kv_heads,
                        base_head_dim,
                        kv_bf16,
                    )?
                };
                if let (Some(start), Some(history)) = (t_seed, mtp_history) {
                    stderrln!(
                        "mtp_setup seed_mtp_history_us={} history_len={}",
                        start.elapsed().as_micros(),
                        history.len(),
                    );
                }
                // devtools is also active by default in release. Keep the
                // allocation cost at setup when the oracle is requested.
                #[cfg(feature = "devtools")]
                let append_oracle_kv =
                    crate::decoder::flags::env_flag("SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE", false)
                        .then(|| {
                            arena.full_attention_dense(
                                capacity,
                                q_heads,
                                base_kv_heads,
                                base_head_dim,
                                kv_bf16,
                            )
                        })
                        .transpose()?;
                let hidden_a = arena.persistent(hidden, GpuElement::F32)?;
                let hidden_b = arena.persistent(hidden, GpuElement::F32)?;
                let index = arena.persistent(1, GpuElement::U32)?;
                let draft_indices = arena.persistent(max_new_tokens.max(1), GpuElement::U32)?;
                let verify_hidden_rows = arena.persistent(
                    3usize.checked_mul(hidden).ok_or_else(|| {
                        InferError::Dimension("MTP verify hidden rows overflows".to_string())
                    })?,
                    GpuElement::F32,
                )?;
                let pending_append_indices = arena.persistent(2, GpuElement::U32)?;
                let embedding = arena.persistent(hidden, GpuElement::F32)?;
                let concat = arena.persistent(
                    hidden.checked_mul(2).ok_or_else(|| {
                        InferError::Dimension("MTP concat hidden overflows".to_string())
                    })?,
                    GpuElement::F32,
                )?;
                let fc_out = arena.persistent(hidden, GpuElement::F32)?;
                Some(ResidentMtpArena {
                    pre_fc_norm_embedding: metal.cached_buffer_from_f32(
                        head.pre_fc_norm_embedding.data(),
                        "resident_mtp_pre_fc_norm_embedding",
                    )?,
                    pre_fc_norm_hidden: metal.cached_buffer_from_f32(
                        head.pre_fc_norm_hidden.data(),
                        "resident_mtp_pre_fc_norm_hidden",
                    )?,
                    fc: metal.resolve_linear_weight_buffers(head.fc.weight(), "resident_mtp_fc")?,
                    layer: self
                        .resident_mtp_layer(metal, head, qkv_proj, v_proj, q_norm, k_norm)?,
                    norm: metal.cached_buffer_from_f32(head.norm.data(), "resident_mtp_norm")?,
                    draft_lm_head: metal.resolve_linear_weight_buffers(
                        self.mtp_draft_lm_head().weight(),
                        "resident_mtp_draft_lm_head",
                    )?,
                    kv,
                    #[cfg(feature = "devtools")]
                    append_oracle_kv,
                    #[cfg(feature = "devtools")]
                    append_oracle_len: 0,
                    hidden_a,
                    hidden_b,
                    current_is_a: true,
                    index,
                    draft_indices,
                    verify_hidden_rows,
                    pending_append_indices,
                    pending_append_start: 0,
                    pending_append_count: 0,
                    embedding,
                    concat,
                    fc_out,
                })
            } else {
                None
            };
        cache.resident = Some(ResidentArena {
            state: arena,
            hidden_a,
            hidden_b,
            pipeline_hidden_ring,
            index,
            index_ring,
            layers: layer_buffers,
            dense_tail_score: metal.cached_buffer_from_f32(&[1.0], "resident_dense_tail_score")?,
            embed_tokens: metal.resolve_embedding_weight_buffers(&self.embed_tokens)?,
            final_norm: metal
                .cached_buffer_from_f32(self.final_norm.data(), "resident_final_norm")?,
            lm_head: metal
                .resolve_linear_weight_buffers(self.lm_head.weight(), "resident_lm_head")?,
            mtp,
            #[cfg(feature = "tts")]
            tts_fused_qkv: None,
        });
        if let Some(t) = t_mtp_arena {
            stderrln!("mtp_setup mtp_arena_us={}", t.elapsed().as_micros());
        }
        Ok(true)
    }

    /// Can the arena adopt this layer's prefill K/V? Yes outside a
    /// sliding window, and for a windowed layer with sinks (flint): the arena
    /// keeps its rows at their absolute position and windowed decode reads
    /// `window_start..len`, as on a copy. A layer whose K/V is
    /// bounded to the window (`SARAGOSSA_RUST_FLINT_WINDOW_KV`, non-zero base)
    /// is never adopted: its tail is copied
    /// (`resident_full_attention_state`).
    ///
    /// TODO: also adopt windowed layers without sinks (Gemma 4, opt-in resident prefill,
    /// NAX d256) once covered by an adoption-versus-copy
    /// test; no synthetic model takes this path yet.
    #[cfg(gpu_metal)]
    fn layer_kv_adoption_allowed(&self, index: usize) -> bool {
        self.plan.layers[index].resident.sliding_window.is_none()
            || matches!(
                self.layers.get(index).map(|layer| &layer.attention),
                Some(AttentionBlock::Full(attention)) if attention.sinks.is_some()
            )
    }

    // Only used by the resident Metal path (`setup_resident_full_decode_with_slot`)
    // and references `RESIDENT_PIPELINE_WINDOW`, itself gated: without this `cfg`, the
    // build without the `metal` feature fails.
    #[cfg(gpu_metal)]
    fn check_resident_full_decode_allocation(
        &self,
        cache: &CausalDecoderCache,
        capacity: usize,
        hidden: usize,
        max_new_tokens: usize,
        kv_bf16: bool,
        mtp_history: Option<&LayerKvCache>,
    ) -> Result<()> {
        let Some(guard) = self.memory_guard.as_ref() else {
            return Ok(());
        };
        // A layer whose prefill buffers have room will be adopted,
        // without allocation; if adoption then fails (write right
        // already taken, longer view published in the meantime),
        // `resident_full_attention_state` re-checks the budget before allocating.
        let element = crate::decode_resident::kv_element_bytes(kv_bf16);
        let mut kv_bytes = 0_u64;
        for (index, layer_cache) in cache.layers.iter().enumerate() {
            if !self.plan.layers[index].resident_full {
                continue;
            }
            let kv_dim = self.plan.layers[index].resident.kv_dim()?;
            if self.layer_kv_adoption_allowed(index)
                && layer_cache.base_rows() == 0
                && layer_adoptable(
                    layer_cache,
                    capacity,
                    kv_dim,
                    kv_bf16,
                    self.plan.layers[index].resident.sliding_window.is_some(),
                )
            {
                continue;
            }
            // Layer bounded to its window: the arena only carries its tail, in the
            // format actually allocated (dense for window and sinks, as in
            // the `resident_full_attention_state` call).
            let dense = self.plan.layers[index].resident.sliding_window.is_some()
                || matches!(
                    &self.layers[index].attention,
                    AttentionBlock::Full(attention) if attention.sinks.is_some()
                );
            kv_bytes = kv_bytes.saturating_add(resident_kv_budget(
                kv_bf16,
                dense,
                (
                    self.config.num_attention_heads,
                    self.plan.layers[index].resident.kv_heads,
                    self.plan.layers[index].resident.head_dim()?,
                ),
                arena_rows(layer_cache, capacity)?,
            )?);
        }
        let base_bytes = checked_bytes(
            &[2, hidden],
            std::mem::size_of::<f32>(),
            "resident ping-pong",
        )?
        .saturating_add(checked_bytes(
            &[1 + RESIDENT_PIPELINE_WINDOW],
            std::mem::size_of::<u32>(),
            "resident index",
        )?);
        let mtp_bytes = if self.mtp.is_some() {
            let mut mtp_kv_states = 1 + usize::from(
                cfg!(feature = "devtools")
                    && crate::decoder::flags::env_flag(
                        "SARAGOSSA_RUST_MTP_APPEND_KV_ORACLE",
                        false,
                    ),
            );
            let mtp_head_dim = self.config.head_dim.ok_or_else(|| {
                InferError::Dimension("resident MTP head_dim missing".to_string())
            })?;
            let mtp_kv_dim = checked_product(
                &[self.config.num_key_value_heads, mtp_head_dim],
                "resident MTP kv_dim",
            )?;
            if mtp_history.is_some_and(|history| {
                history.base_rows() == 0
                    && layer_adoptable(history, capacity, mtp_kv_dim, kv_bf16, true)
            }) {
                mtp_kv_states -= 1;
            }
            checked_bytes(
                &[mtp_kv_states, 2, capacity, mtp_kv_dim],
                element,
                "resident MTP KV",
            )?
            .saturating_add(checked_bytes(
                &[10, hidden],
                std::mem::size_of::<f32>(),
                "resident MTP buffers",
            )?)
            .saturating_add(checked_bytes(
                &[max_new_tokens.max(1) + 3],
                std::mem::size_of::<u32>(),
                "resident MTP indices",
            )?)
        } else {
            0
        };
        guard
            .check_allocation(
                kv_bytes
                    .saturating_add(base_bytes)
                    .saturating_add(mtp_bytes),
            )
            .map_err(InferError::MemoryGuard)
    }
}

fn checked_product(factors: &[usize], label: &str) -> Result<usize> {
    factors.iter().try_fold(1_usize, |acc, value| {
        acc.checked_mul(*value)
            .ok_or_else(|| InferError::Dimension(format!("{label} overflows")))
    })
}

/// K/V bytes of a layer's arena in the format actually allocated.
#[cfg(gpu_metal)]
fn resident_kv_budget(
    kv_bf16: bool,
    dense: bool,
    heads: (usize, usize, usize),
    rows: usize,
) -> Result<u64> {
    crate::decode_resident::resident_kv_bytes(kv_bf16, dense, heads, rows)
        .ok_or_else(|| InferError::Dimension("resident KV bytes overflows".to_string()))
}

fn checked_bytes(factors: &[usize], element_bytes: usize, label: &str) -> Result<u64> {
    let elements = checked_product(factors, label)?;
    let bytes = elements
        .checked_mul(element_bytes)
        .ok_or_else(|| InferError::Dimension(format!("{label} bytes overflows")))?;
    u64::try_from(bytes).map_err(|_| InferError::Dimension(format!("{label} out of u64 range")))
}

/// Resident full-attn state of a layer: adopts the prefill's bf16 K/V buffers
/// when they have room (prefix left in place, following segments
/// seeded after it, with no second copy of the K/V), otherwise allocates and seeds everything.
/// `dense` (sliding window or sinks: attention without a quantized variant)
/// forces an f32 or bf16 KV even if `SARAGOSSA_RUST_KV_QUANT` is set;
/// `adoption_allowed` false forces the copy
/// ([`CausalDecoder::layer_kv_adoption_allowed`]).
#[cfg(gpu_metal)]
fn resident_full_attention_state(
    arena: &DecodeResidentState,
    layer_cache: &LayerKvCache,
    (capacity, prefill_len): (usize, usize),
    (q_heads, kv_heads, head_dim): (usize, usize, usize),
    kv_bf16: bool,
    (dense, adoption_allowed): (bool, bool),
    budget: Option<&MemoryGuard>,
) -> Result<crate::decode_resident::FullAttentionMetalState> {
    let (keys, values) = (layer_cache.keys.segments(), layer_cache.values.segments());
    let kv_dim = kv_heads * head_dim;
    // K/V bounded to the window (sliding layer with sinks): the arena seeds the
    // tail at row 0 of its buffer and translates the absolute positions.
    // NOTE: no adoption in v1, the tail (≈ 0.5 MiB per layer) is
    // copied; adopting would require a reserve behind the tail buffer.
    let base = layer_cache.base_rows();
    let capacity = arena_rows(layer_cache, capacity)?;
    let adoptable = adoption_allowed
        && base == 0
        && layer_adoptable(layer_cache, capacity, kv_dim, kv_bf16, dense);
    if let (true, Some(key_prefix), Some(value_prefix)) = (
        adoptable,
        layer_cache.keys.adoptable_bf16_prefix(),
        layer_cache.values.adoptable_bf16_prefix(),
    ) {
        let adopt = if dense {
            DecodeResidentState::full_attention_dense_adopting
        } else {
            DecodeResidentState::full_attention_adopting
        };
        if let Some(mut full) = adopt(
            arena,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            kv_bf16,
            [key_prefix, value_prefix],
        )? {
            let floor = full.len();
            full.seed_segments(&keys[1..], &values[1..], prefill_len)?;
            if crate::decoder::flags::trace_resident_enabled() {
                stderrln!(
                    "adopted resident kv: prefix {floor} rows, {} seeded",
                    prefill_len - floor
                );
            }
            return Ok(full);
        }
    }
    // Budget re-checked before any fallback allocation, whatever
    // the `adoptable` hint: it changes between the guard's estimate and here
    // (an in-place extension publishes a longer view, an arena takes
    // the reserve), and a layer the guard believed adopted was not
    // counted.
    if let Some(guard) = budget {
        guard
            .check_allocation(resident_kv_budget(
                kv_bf16,
                dense,
                (q_heads, kv_heads, head_dim),
                capacity,
            )?)
            .map_err(InferError::MemoryGuard)?;
    }
    let mut full = if dense {
        arena.full_attention_dense(capacity, q_heads, kv_heads, head_dim, kv_bf16)?
    } else {
        arena.full_attention(capacity, q_heads, kv_heads, head_dim, kv_bf16)?
    };
    full.rebase(base)?;
    full.seed_segments(&keys, &values, prefill_len)?;
    Ok(full)
}

/// Rows of a layer's arena for `capacity` absolute positions: without
/// the rows that left the window (`LayerKvCache::base_rows`).
#[cfg(gpu_metal)]
fn arena_rows(layer_cache: &LayerKvCache, capacity: usize) -> Result<usize> {
    let base = layer_cache.base_rows();
    capacity.checked_sub(base).ok_or_else(|| {
        InferError::Dimension(format!(
            "KV arena of {capacity} positions below base {base}"
        ))
    })
}

/// Will this layer's prefill K/V buffers be adopted by an
/// arena of `capacity` rows: resolved dense bf16, whole prefill views
/// with the necessary room.
/// The write right, for its part, is only taken at adoption.
#[cfg(gpu_metal)]
fn layer_adoptable(
    layer_cache: &LayerKvCache,
    capacity: usize,
    kv_dim: usize,
    kv_bf16: bool,
    dense: bool,
) -> bool {
    let bytes = capacity
        .checked_mul(kv_dim)
        .and_then(|cells| cells.checked_mul(std::mem::size_of::<u16>()))
        .and_then(|bytes| u64::try_from(bytes).ok());
    (crate::decode_resident::kv_bf16_dense(kv_bf16)
        || (dense && crate::decode_resident::kv_element_bytes(kv_bf16) == 2))
        && bytes.is_some_and(|bytes| {
            [&layer_cache.keys, &layer_cache.values].iter().all(|rows| {
                rows.adoptable_bf16_prefix()
                    .is_some_and(|prefix| prefix.buffer().length() >= bytes)
            })
        })
}

#[cfg(all(test, gpu_metal))]
mod tests {
    use super::*;
    use crate::decoder::attention_ops::AttentionLayout;

    /// Race between the memory guard and adoption: the layer was
    /// adoptable at the estimate (K/V over budget), then an in-place extension
    /// publishes a longer view. Adoption refuses, and the fallback
    /// allocation goes through the guard again instead of bypassing it.
    #[test]
    fn fallback_allocation_rechecks_budget_after_adoption_race() -> Result<()> {
        let Some(device) = crate::test_support::require_metal_device() else {
            return Ok(());
        };
        if !crate::decode_resident::kv_bf16_dense_by_default() {
            return Ok(());
        }
        let arena = DecodeResidentState::new(device.clone())?;
        let (q_heads, kv_heads, head_dim) = (8, 2, 128);
        let kv_dim = kv_heads * head_dim;
        let (prefix, published, capacity) = (5, 7, 10);
        let buffer = || {
            device.new_buffer(
                (capacity * kv_dim * std::mem::size_of::<u16>()) as u64,
                metal::MTLResourceOptions::StorageModeShared,
            )
        };
        // SAFETY: fresh buffers owned by the test, zeroed by Metal; only
        // the reserve, outside the views, would be written, under claim.
        #[expect(unsafe_code, reason = "shared views over test buffers")]
        let (key, value) = unsafe {
            (
                crate::metal_backend::SharedBf16Rows::new(buffer(), 0, prefix * kv_dim)?,
                crate::metal_backend::SharedBf16Rows::new(buffer(), 0, prefix * kv_dim)?,
            )
        };
        let layout = AttentionLayout {
            num_attention_heads: q_heads,
            num_key_value_heads: kv_heads,
            head_dim,
            rope_dims: head_dim,
            attn_scalar: head_dim as f32,
            sliding_window: None,
        };
        let mut layer_cache = LayerKvCache::default();
        layer_cache.append_prefill(
            crate::metal_backend::PrefillKvRows::SharedBf16(key.clone()),
            crate::metal_backend::PrefillKvRows::SharedBf16(value.clone()),
            kv_dim,
            0,
            &layout,
        )?;
        // Guard estimate: layer adopted, K/V over budget.
        assert!(layer_adoptable(&layer_cache, capacity, kv_dim, true, false));
        // In-place extension published between the estimate and the adoption.
        let claim = crate::metal_backend::InPlaceClaim::try_after([&key, &value])
            .expect("invariant: reserve free");
        // SAFETY: reserved rows zeroed by Metal, no command in
        // flight; only the published end matters here.
        #[expect(unsafe_code, reason = "publication of rows under claim")]
        let longer = unsafe {
            (
                key.extended(&claim, published * kv_dim)?,
                value.extended(&claim, published * kv_dim)?,
            )
        };
        drop(claim);
        let refusing = MemoryGuard::from_limits(
            true,
            crate::memory_guard::MemoryLimits {
                static_cap: Some(1),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            std::sync::Arc::new(|| Some(0)),
        );
        let state = |budget| {
            resident_full_attention_state(
                &arena,
                &layer_cache,
                (capacity, prefix),
                (q_heads, kv_heads, head_dim),
                true,
                (false, true),
                budget,
            )
        };
        assert!(
            matches!(state(Some(&refusing)), Err(InferError::MemoryGuard(_))),
            "fallback allocation over budget"
        );
        // Without the guard, the fallback allocates and seeds a clean arena.
        let fallback = state(None)?;
        assert_ne!(
            fallback.keys().buffer().contents(),
            longer.0.buffer().contents()
        );
        Ok(())
    }
}
