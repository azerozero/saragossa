//! Attention forward, decoder layers and K/V cache.

use super::attention_ops::*;
use super::*;

#[cfg(gpu_metal)]
const RESIDENT_SUPPORTED_BITS: &[usize] = &[2, 3, 4, 5, 6, 8];

#[cfg(gpu_metal)]
fn resident_projection_unsupported_bits(projection: &Linear) -> Option<usize> {
    let LinearWeight::AffineQuantized(weight) = projection.weight() else {
        return None;
    };
    // Each listed width has a resident kernel (`AffineMatmulKernel::FastQmvU{2,3,4,5,6,8}`);
    // the others fall back to per-op before encoding, never midway.
    (!RESIDENT_SUPPORTED_BITS.contains(&weight.bits())).then_some(weight.bits())
}

impl DecoderLayer {
    pub(super) fn from_tensors(
        tensors: &mut HashMap<String, DecoderTensor>,
        config: &CausalDecoderConfig,
        plan: &LayerPlan,
    ) -> Result<Self> {
        let layer_index = plan.index;
        let prefix = format!("layers.{layer_index}");
        let input_norm = take_dense(tensors, &format!("{prefix}.input_layernorm.weight"))?;
        let mut attention = if let MixerPlan::Full(full) = &plan.mixer {
            full_attention_from_tensors(config, tensors, &prefix, full)?
        } else {
            linear_attention_from_tensors(tensors, &prefix)?
        };
        // Gemma 3: local RoPE base + window of the local layers + linear
        // scale of the global layers' positions (rope_scaling >=4B).
        if let AttentionBlock::Full(full) = &mut attention {
            full.rope_theta = plan.resident.rope_theta_override;
            full.rope_position_scale = plan.resident.rope_position_scale;
            full.sliding_window = plan.resident.sliding_window;
            full.no_rope = plan.resident.no_rope;
        }
        let (post_attention_norm, mlp) = optional_mlp_from(config, tensors, &prefix)?;
        // `mlp_only_layers` decides the MLP kind layer by layer: a
        // checkpoint that contradicts it is rejected rather than assembled wrongly.
        if let Some(dense_expected) = plan.dense_mlp_expected {
            let mismatch = match &mlp {
                Some(FeedForward::Dense(_)) => !dense_expected,
                Some(FeedForward::Moe(_)) => dense_expected,
                None => true,
            };
            if mismatch {
                return Err(InferError::Config(format!(
                    "layer {layer_index}: MLP {} expected by mlp_only_layers",
                    if dense_expected { "dense" } else { "MoE" }
                )));
            }
        }
        let parallel_moe = if config.parallel_moe {
            optional_gemma4_parallel_moe_from(config, tensors, &prefix)?
        } else {
            None
        };
        // Gemma: double feed-forward norm (presence -> Gemma wiring at forward).
        let pre_feedforward_norm = take_optional_dense(
            tensors,
            &format!("{prefix}.pre_feedforward_layernorm.weight"),
        )?;
        let post_feedforward_norm = take_optional_dense(
            tensors,
            &format!("{prefix}.post_feedforward_layernorm.weight"),
        )?;
        let pre_feedforward_norm_2 = take_optional_dense(
            tensors,
            &format!("{prefix}.pre_feedforward_layernorm_2.weight"),
        )?;
        let post_feedforward_norm_1 = take_optional_dense(
            tensors,
            &format!("{prefix}.post_feedforward_layernorm_1.weight"),
        )?;
        let post_feedforward_norm_2 = take_optional_dense(
            tensors,
            &format!("{prefix}.post_feedforward_layernorm_2.weight"),
        )?;
        let layer_scalar = take_optional_dense(tensors, &format!("{prefix}.layer_scalar"))?;
        Ok(Self {
            input_norm,
            attention,
            post_attention_norm,
            mlp,
            parallel_moe,
            pre_feedforward_norm,
            post_feedforward_norm,
            pre_feedforward_norm_2,
            post_feedforward_norm_1,
            post_feedforward_norm_2,
            layer_scalar,
        })
    }

    /// Tells whether the layer carries a contract unknown to the Metal kernels
    /// (sinks, NoPE, sigmoid router, shared expert without gate).
    pub(super) fn metal_unsupported(&self) -> bool {
        let attention = match &self.attention {
            AttentionBlock::Full(attention) => attention.sinks.is_some() || attention.no_rope,
            AttentionBlock::Linear(_) => false,
        };
        let moe = [self.mlp.as_ref(), self.parallel_moe.as_ref()]
            .into_iter()
            .flatten()
            .any(|mlp| matches!(mlp, FeedForward::Moe(moe) if !moe.metal_compatible()));
        attention || moe
    }

    /// Rejects a Metal runtime on a layer unknown to the Metal kernels.
    ///
    /// `CausalDecoder` already refuses to attach Metal to such a model; this
    /// guard makes the error explicit if another caller bypassed it.
    fn ensure_runtime_supported(&self, runtime: ForwardRuntime<'_>) -> Result<()> {
        #[cfg(gpu_metal)]
        if runtime.metal_executor().is_some() && self.metal_unsupported() {
            return Err(InferError::Config(
                "flint layer (sinks, NoPE or sigmoid MoE) rejected by the Metal runtime"
                    .to_string(),
            ));
        }
        #[cfg(not(gpu_metal))]
        let _ = runtime;
        Ok(())
    }

    pub(super) fn forward(
        &self,
        config: &CausalDecoderConfig,
        x: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        self.ensure_runtime_supported(runtime)?;
        let normed = rms_norm(x, &self.input_norm, config.rms_eps)?;
        #[cfg(feature = "devtools")]
        crate::devtools::layer_dump::record("attention_input", &normed)?;
        let attn_out = match &self.attention {
            AttentionBlock::Full(attention) => {
                full_attention_forward(config, &normed, attention, runtime)?
            }
            AttentionBlock::Linear(linear) => {
                linear.forward_with_runtime(config.linear_attention_config()?, &normed, runtime)?
            }
        };
        self.combine_attention_and_mlp(config, x, &attn_out, runtime)
    }

    /// Recomposes residual + norm(s) + MLP around the attention output.
    ///
    /// Two wirings depending on the architecture: Qwen/Llama/Mistral (post-attention
    /// norm feeding the MLP, two residuals) or Gemma (norm *after* the attention
    /// before the residual, then double pre/post feed-forward norm), selected by
    /// the presence of `pre_feedforward_norm`. The standard wiring stays identical
    /// (byte-identical for non-Gemma models).
    pub(super) fn combine_attention_and_mlp(
        &self,
        config: &CausalDecoderConfig,
        x: &Tensor,
        attn_out: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        #[cfg(feature = "devtools")]
        crate::devtools::layer_dump::record("attention_raw", attn_out)?;
        if let Some(pre_ffn) = &self.pre_feedforward_norm {
            let post_attn = self.post_attention_norm.as_ref().ok_or_else(|| {
                InferError::Config("Gemma without post_attention_layernorm".to_string())
            })?;
            let post_ffn = self.post_feedforward_norm.as_ref().ok_or_else(|| {
                InferError::Config("Gemma without post_feedforward_layernorm".to_string())
            })?;
            let mlp = self
                .mlp
                .as_ref()
                .ok_or_else(|| InferError::Config("Gemma without MLP".to_string()))?;
            let normed_attn = rms_norm(attn_out, post_attn, config.rms_eps)?;
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("attention_out", &normed_attn)?;
            let hidden = x.add(&normed_attn)?;
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("post_attention_residual", &hidden)?;
            let ffn_out = if let Some(parallel_moe) = &self.parallel_moe {
                let post_ffn_1 = self.post_feedforward_norm_1.as_ref().ok_or_else(|| {
                    InferError::Config("Gemma4 without post_feedforward_layernorm_1".to_string())
                })?;
                let post_ffn_2 = self.post_feedforward_norm_2.as_ref().ok_or_else(|| {
                    InferError::Config("Gemma4 without post_feedforward_layernorm_2".to_string())
                })?;
                let pre_ffn_2 = self.pre_feedforward_norm_2.as_ref().ok_or_else(|| {
                    InferError::Config("Gemma4 without pre_feedforward_layernorm_2".to_string())
                })?;
                let dense_input = rms_norm(&hidden, pre_ffn, config.rms_eps)?;
                #[cfg(feature = "devtools")]
                crate::devtools::layer_dump::record("dense_input", &dense_input)?;
                let dense_out = mlp.forward_with_runtime(&dense_input, runtime)?;
                #[cfg(feature = "devtools")]
                crate::devtools::layer_dump::record("dense_raw", &dense_out)?;
                let dense_out = rms_norm(&dense_out, post_ffn_1, config.rms_eps)?;
                #[cfg(feature = "devtools")]
                crate::devtools::layer_dump::record("dense_out", &dense_out)?;
                let moe_input = rms_norm(&hidden, pre_ffn_2, config.rms_eps)?;
                #[cfg(feature = "devtools")]
                crate::devtools::layer_dump::record("moe_input", &moe_input)?;
                let moe_out =
                    parallel_moe.forward_with_router_source(&moe_input, &hidden, runtime)?;
                #[cfg(feature = "devtools")]
                crate::devtools::layer_dump::record("moe_raw", &moe_out)?;
                let moe_out = rms_norm(&moe_out, post_ffn_2, config.rms_eps)?;
                #[cfg(feature = "devtools")]
                crate::devtools::layer_dump::record("moe_out", &moe_out)?;
                dense_out.add(&moe_out)?
            } else {
                let ffn_input = rms_norm(&hidden, pre_ffn, config.rms_eps)?;
                mlp.forward_with_runtime(&ffn_input, runtime)?
            };
            let ffn_normed = rms_norm(&ffn_out, post_ffn, config.rms_eps)?;
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("ffn_sum", &ffn_out)?;
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("ffn_out", &ffn_normed)?;
            let mut output = hidden.add(&ffn_normed)?;
            #[cfg(feature = "devtools")]
            crate::devtools::layer_dump::record("pre_scalar", &output)?;
            if let Some(layer_scalar) = &self.layer_scalar {
                let scalar = layer_scalar.data().first().copied().ok_or_else(|| {
                    InferError::Dimension("Gemma4 layer_scalar is empty".to_string())
                })?;
                output = output.map(|value| value * scalar);
            }
            return Ok(output);
        }
        let attention_state = x.add(attn_out)?;
        match (&self.post_attention_norm, &self.mlp) {
            (Some(norm), Some(mlp)) => {
                let mlp_input = rms_norm(&attention_state, norm, config.rms_eps)?;
                attention_state.add(&mlp.forward_with_runtime(&mlp_input, runtime)?)
            }
            (None, None) => Ok(attention_state),
            _ => Err(InferError::Config(
                "MLP block partially initialized".to_string(),
            )),
        }
    }

    pub(super) fn supports_batched_prefill(&self, linear_enabled: bool) -> bool {
        match self.attention {
            AttentionBlock::Full(_) => true,
            AttentionBlock::Linear(_) => linear_enabled,
        }
    }

    /// Returns `true` if the layer can be encoded ENTIRELY as resident kernels
    /// (chained, with no readback or CPU fallback midway; Codex reserve
    /// MAJOR 6). Validated UPSTREAM by [`CausalDecoder::supports_resident_full_decode`]
    /// to guarantee the all-or-nothing of the single 1c command buffer.
    ///
    /// Requires: post-norm + encodable MLP tail (MoE shared-expert or Dense
    /// gate/up/down biasless); for full-attn, biasless Q/K/V/O projections and
    /// q_norm/k_norm present together, or absent together in front of a dense MLP
    /// (Llama, Mistral: RoPE only, `None` norm). The
    /// shared-expert/router biasless is re-checked at encoding (`ensure_biasless`).
    #[cfg(gpu_metal)]
    pub(super) fn supports_resident_full(&self) -> bool {
        // NOTE: Sinks, NoPE and flint MoE (sigmoid + shared expert without gate)
        // have their resident kernels; `metal_unsupported` here only guards
        // the per-op paths, which ignore them.
        // The resident Gemma tail requires the complete FFN norm pair.
        if self.pre_feedforward_norm.is_some() != self.post_feedforward_norm.is_some() {
            return false;
        }
        let Some(mlp) = self.mlp.as_ref() else {
            return false;
        };
        if self.post_attention_norm.is_none() {
            return false;
        }
        let mlp_supported = match mlp {
            FeedForward::Moe(mlp) if self.pre_feedforward_norm.is_some() => {
                mlp.shared_metal_parts().is_none() && mlp.metal_parts().is_some()
            }
            FeedForward::Moe(mlp) => {
                mlp.shared_metal_parts().is_some()
                    || mlp.metal_parts().is_some()
                    || mlp.sigmoid_metal_parts().is_some()
            }
            FeedForward::Dense(mlp) => {
                let (gate_proj, up_proj, down_proj) = mlp.projections();
                gate_proj.bias().is_none()
                    && up_proj.bias().is_none()
                    && down_proj.bias().is_none()
                    && self.resident_dense_activation_ok(mlp)
            }
        };
        if !mlp_supported {
            return false;
        }
        if self.resident_quantization_unsupported_bits().is_some() {
            return false;
        }
        match &self.attention {
            AttentionBlock::Full(attention) => {
                attention.q_proj.bias().is_none()
                    && attention.k_proj.bias().is_none()
                    && attention.resident_v_proj().bias().is_none()
                    && attention.o_proj.bias().is_none()
                    && attention.q_norm.is_some() == attention.k_norm.is_some()
                    && (attention.q_norm.is_some() || matches!(mlp, FeedForward::Dense(_)))
            }
            // Linear-attn: resident conv/ssm path already proven (phases 1a/1b).
            AttentionBlock::Linear(_) => true,
        }
    }

    /// The resident dense tail fixes the activation: GeGLU with the Gemma FFN
    /// norms, SwiGLU otherwise. Any other pair stays on per-op.
    #[cfg(gpu_metal)]
    pub(super) fn resident_dense_activation_ok(&self, mlp: &crate::GatedMlp) -> bool {
        let expected = if self.pre_feedforward_norm.is_some() {
            crate::Activation::GeluTanh
        } else {
            crate::Activation::Silu
        };
        mlp.activation() == expected
    }

    #[cfg(gpu_metal)]
    pub(super) fn resident_quantization_unsupported_bits(&self) -> Option<usize> {
        if let AttentionBlock::Full(attention) = &self.attention {
            for projection in [
                &attention.q_proj,
                &attention.k_proj,
                attention.resident_v_proj(),
                &attention.o_proj,
            ] {
                if let Some(bits) = resident_projection_unsupported_bits(projection) {
                    return Some(bits);
                }
            }
        }
        if let Some(FeedForward::Dense(mlp)) = self.mlp.as_ref() {
            let (gate_proj, up_proj, down_proj) = mlp.projections();
            for projection in [gate_proj, up_proj, down_proj] {
                if let Some(bits) = resident_projection_unsupported_bits(projection) {
                    return Some(bits);
                }
            }
        }
        None
    }

    #[cfg(gpu_metal)]
    pub(super) fn prefill_moe_layer(
        &self,
        config: &CausalDecoderConfig,
        base_spec: crate::metal_backend::PrefillAttentionSpec,
    ) -> Option<crate::metal_backend::PrefillMoeLayer<'_>> {
        // NOTE: Sinks, NoPE and flint MoE (sigmoid + shared expert without gate)
        // have their resident prefill kernels; any other MoE outside the softmax
        // contract (sigmoid without shared expert, Gemma 4 sigmoid) is rejected
        // further down, for lack of Metal parts.
        let post_norm = self.post_attention_norm.as_ref()?;
        let tail = if config.is_gemma4 {
            let dense = match self.mlp.as_ref()? {
                FeedForward::Dense(dense) => dense,
                FeedForward::Moe(_) => return None,
            };
            let (dense_gate_proj, dense_up_proj, dense_down_proj) = dense.projections();
            let dense_inter_dim = dense_gate_proj.weight().shape().first().copied()?;
            let pre_feedforward_norm = self.pre_feedforward_norm.as_ref()?;
            let post_feedforward_norm = self.post_feedforward_norm.as_ref()?;
            if config.parallel_moe {
                let parallel_moe = self.parallel_moe.as_ref()?;
                let FeedForward::Moe(parallel_moe) = parallel_moe else {
                    return None;
                };
                let parts = parallel_moe.gemma4_metal_parts()?;
                crate::metal_backend::PrefillMoeTail::GemmaParallel {
                    dense_gate_proj,
                    dense_up_proj,
                    dense_down_proj,
                    pre_feedforward_norm,
                    post_feedforward_norm_1: self.post_feedforward_norm_1.as_ref()?,
                    router: parts.router,
                    experts: parts.experts,
                    top_k: parts.top_k,
                    router_norm: parts.router_norm,
                    per_expert_scale: parts.per_expert_scale,
                    pre_feedforward_norm_2: self.pre_feedforward_norm_2.as_ref()?,
                    post_feedforward_norm_2: self.post_feedforward_norm_2.as_ref()?,
                    post_feedforward_norm,
                    layer_scalar: self.layer_scalar.as_ref(),
                    dense_inter_dim,
                }
            } else {
                crate::metal_backend::PrefillMoeTail::GemmaDense {
                    gate_proj: dense_gate_proj,
                    up_proj: dense_up_proj,
                    down_proj: dense_down_proj,
                    pre_feedforward_norm,
                    post_feedforward_norm,
                    layer_scalar: self.layer_scalar.as_ref(),
                    inter_dim: dense_inter_dim,
                }
            }
        } else {
            match self.mlp.as_ref()? {
                FeedForward::Dense(mlp) => {
                    if !prefill_dense_resident_enabled() {
                        return None;
                    }
                    let (gate_proj, up_proj, down_proj) = mlp.projections();
                    crate::metal_backend::PrefillMoeTail::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    }
                }
                FeedForward::Moe(mlp) => {
                    if let Some((router, experts, top_k, shared)) = mlp.sigmoid_metal_parts() {
                        crate::metal_backend::PrefillMoeTail::Routed {
                            router,
                            experts,
                            top_k,
                            sigmoid_shared: Some(shared),
                        }
                    } else if let Some((router, experts, top_k, shared_expert, shared_gate)) =
                        mlp.shared_metal_parts()
                    {
                        crate::metal_backend::PrefillMoeTail::Shared {
                            router,
                            experts,
                            top_k,
                            shared_expert,
                            shared_gate,
                        }
                    } else {
                        let (router, experts, top_k) = mlp.metal_parts()?;
                        crate::metal_backend::PrefillMoeTail::Routed {
                            router,
                            experts,
                            top_k,
                            sigmoid_shared: None,
                        }
                    }
                }
            }
        };
        let (prefill_attention, attention_spec) = match &self.attention {
            AttentionBlock::Full(attention) => {
                let q_norm = attention.q_norm.as_ref()?;
                let k_norm = attention.k_norm.as_ref()?;
                let head_dim = attention.head_dim.or(config.head_dim)?;
                let kv_heads = attention
                    .num_key_value_heads
                    .unwrap_or(config.num_key_value_heads);
                // NoPE (flint): `rope_dims = 0`, the fused kernel keeps
                // only the QK-RMSNorm.
                let rope_dims = if attention.no_rope {
                    0
                } else {
                    attention.rope_dims.or(config.rope_dims).unwrap_or(head_dim)
                };
                let rope_frequency_dim = attention.rope_frequency_dim.unwrap_or(rope_dims);
                let rope_theta = attention.rope_theta.or(config.rope_theta)?;
                (
                    crate::metal_backend::PrefillAttentionLayer::Full {
                        q_proj: &attention.q_proj,
                        k_proj: &attention.k_proj,
                        v_proj: attention.resident_v_proj(),
                        o_proj: &attention.o_proj,
                        q_norm,
                        k_norm,
                        gated: config.attn_output_gate,
                        sinks: attention.sinks.as_ref(),
                    },
                    crate::metal_backend::PrefillAttentionSpec {
                        kv_heads,
                        head_dim,
                        rope_dims,
                        rope_frequency_dim,
                        rope_theta,
                        // The historical Qwen prefill always scales by head_dim;
                        // only Gemma 4 enables query_pre_attn_scalar in this spine.
                        attn_scalar: if config.is_gemma4 {
                            config.query_pre_attn_scalar.unwrap_or(head_dim as f32)
                        } else {
                            head_dim as f32
                        },
                        window: attention.sliding_window.filter(|window| *window > 0),
                        k_eq_v: attention.v_proj.is_none(),
                        value_norm: attention.value_norm,
                        ..base_spec
                    },
                )
            }
            AttentionBlock::Linear(attention) => {
                let la_config = config.linear_attention_config().ok()?;
                let key_dim = la_config.key_dim().ok()?;
                let value_dim = la_config.value_dim().ok()?;
                let conv_dim = key_dim.checked_mul(2)?.checked_add(value_dim)?;
                (
                    crate::metal_backend::PrefillAttentionLayer::Linear {
                        weights: attention.resident_weights(),
                        spec: crate::metal_backend::LinearAttentionStepSpec {
                            num_key_heads: la_config.num_key_heads,
                            num_value_heads: la_config.num_value_heads,
                            key_head_dim: la_config.key_head_dim,
                            value_head_dim: la_config.value_head_dim,
                            conv_kernel_dim: la_config.conv_kernel_dim,
                            rms_eps: la_config.rms_eps,
                            l2_qk_sigmoid_gate: false,
                        },
                        dims: crate::metal_backend::LinearAttnResidentDims {
                            in_dim: self.input_norm.len(),
                            conv_dim,
                            value_dim,
                            key_dim,
                        },
                    },
                    base_spec,
                )
            }
        };
        Some(crate::metal_backend::PrefillMoeLayer {
            input_norm: &self.input_norm,
            attention: prefill_attention,
            attention_spec,
            post_norm,
            post_norm_before_residual: self.pre_feedforward_norm.is_some(),
            tail,
        })
    }

    pub(super) fn forward_prefill(
        &self,
        config: &CausalDecoderConfig,
        x: &Tensor,
        cache: &mut LayerKvCache,
        position_offset: usize,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        self.ensure_runtime_supported(runtime)?;
        let profile = profile_layer_enabled();
        let total_started = profile.then(Instant::now);
        #[cfg(gpu_metal)]
        let (prefill_seq, _) = x.as_matrix()?;
        #[cfg(gpu_metal)]
        if runtime.rope_positions().is_none() && position_offset == 0 && !config.attn_output_gate {
            if let (
                Some(metal),
                AttentionBlock::Full(attention),
                Some(post_norm),
                Some(FeedForward::Moe(mlp)),
                Some(q_norm),
                Some(k_norm),
                Some(rope_theta),
            ) = (
                runtime.metal_executor(),
                &self.attention,
                self.post_attention_norm.as_ref(),
                self.mlp.as_ref(),
                match &self.attention {
                    AttentionBlock::Full(attention) => attention.q_norm.as_ref(),
                    AttentionBlock::Linear(_) => None,
                },
                match &self.attention {
                    AttentionBlock::Full(attention) => attention.k_norm.as_ref(),
                    AttentionBlock::Linear(_) => None,
                },
                // The Metal prefill kernel applies a single RoPE base
                // (rotate-half only), raw positions and no windowed mask:
                // follow the per-layer override and opt out if the window
                // masks keys, if the layer is scaled (Gemma) or if
                // the pairing is not Halves; CPU fallback below.
                match &self.attention {
                    AttentionBlock::Full(attention) => {
                        attention.rope_theta.or(config.rope_theta).filter(|_| {
                            attention.sliding_window.is_none_or(|window| {
                                window >= prefill_seq && attention.sinks.is_none()
                            }) && attention.rope_position_scale.is_none()
                                && config.rope_style == RopeStyle::Halves
                        })
                    }
                    AttentionBlock::Linear(_) => None,
                },
            ) {
                if let Some((router, experts, top_k)) = mlp.metal_parts() {
                    let (seq, hidden_dim) = x.as_matrix()?;
                    let head_dim = config.head_dim.ok_or_else(|| {
                        InferError::Dimension("head_dim missing for Metal prefill".to_string())
                    })?;
                    let spec = crate::metal_backend::PrefillAttentionSpec {
                        seq,
                        hidden_dim,
                        q_heads: config.num_attention_heads,
                        kv_heads: config.num_key_value_heads,
                        head_dim,
                        rope_dims: config.rope_dims.unwrap_or(head_dim),
                        rope_frequency_dim: config.rope_dims.unwrap_or(head_dim),
                        rope_theta,
                        attn_scalar: head_dim as f32,
                        window: None,
                        k_eq_v: false,
                        value_norm: false,
                        eps: config.rms_eps,
                    };
                    match metal.full_attention_prefill_tail_moe(
                        x,
                        &self.input_norm,
                        &attention.q_proj,
                        &attention.k_proj,
                        attention.v_proj.as_ref().ok_or_else(|| {
                            InferError::Config("Metal prefill without v_proj".to_string())
                        })?,
                        &attention.o_proj,
                        q_norm,
                        k_norm,
                        post_norm,
                        router,
                        experts,
                        top_k,
                        spec,
                    ) {
                        Ok((output, key, value)) => {
                            let layout = AttentionLayout {
                                num_attention_heads: config.num_attention_heads,
                                num_key_value_heads: config.num_key_value_heads,
                                head_dim,
                                rope_dims: config.rope_dims.unwrap_or(head_dim),
                                attn_scalar: config
                                    .query_pre_attn_scalar
                                    .unwrap_or(head_dim as f32),
                                sliding_window: None,
                            };
                            cache.append_batch(&key, &value, &layout)?;
                            if let Some(total_started) = total_started {
                                eprintln!(
                                    "profile_layer prefill_gpu_total_us={}",
                                    total_started.elapsed().as_micros()
                                );
                            }
                            return Ok(output);
                        }
                        Err(error) => {
                            crate::thermal_guard::check_fallback(&error)?;
                            if trace_prefill_enabled() {
                                eprintln!("prefill gpu fallback: {error}");
                            }
                        }
                    }
                }
            }
        }
        // GATED + SHARED-EXPERT variant (Qwen3.5/3.6: `attn_output_gate`, MoE shared):
        // GPU-ifies the full-attn prefill (batched causal attention + MoE shared rows),
        // otherwise attention falls back to the O(seq²) CPU (prefill bottleneck at scale).
        #[cfg(gpu_metal)]
        if runtime.rope_positions().is_none() && position_offset == 0 && config.attn_output_gate {
            if let (
                Some(metal),
                AttentionBlock::Full(attention),
                Some(post_norm),
                Some(FeedForward::Moe(mlp)),
            ) = (
                runtime.metal_executor(),
                &self.attention,
                self.post_attention_norm.as_ref(),
                self.mlp.as_ref(),
            ) {
                if let (Some(q_norm), Some(k_norm), Some(v_proj), Some(rope_theta)) = (
                    attention.q_norm.as_ref(),
                    attention.k_norm.as_ref(),
                    attention.v_proj.as_ref(),
                    attention.rope_theta.or(config.rope_theta).filter(|_| {
                        attention
                            .sliding_window
                            .is_none_or(|window| window >= prefill_seq && attention.sinks.is_none())
                            && attention.rope_position_scale.is_none()
                            && config.rope_style == RopeStyle::Halves
                    }),
                ) {
                    if let Some((router, experts, top_k, shared_expert, shared_gate)) =
                        mlp.shared_metal_parts()
                    {
                        let (seq, hidden_dim) = x.as_matrix()?;
                        let head_dim = config.head_dim.ok_or_else(|| {
                            InferError::Dimension("head_dim missing for Metal prefill".to_string())
                        })?;
                        let spec = crate::metal_backend::PrefillAttentionSpec {
                            seq,
                            hidden_dim,
                            q_heads: config.num_attention_heads,
                            kv_heads: config.num_key_value_heads,
                            head_dim,
                            rope_dims: config.rope_dims.unwrap_or(head_dim),
                            rope_frequency_dim: config.rope_dims.unwrap_or(head_dim),
                            rope_theta,
                            attn_scalar: head_dim as f32,
                            window: None,
                            k_eq_v: false,
                            value_norm: false,
                            eps: config.rms_eps,
                        };
                        match metal.full_attention_prefill_tail_moe_shared_gated(
                            x,
                            &self.input_norm,
                            &attention.q_proj,
                            &attention.k_proj,
                            v_proj,
                            &attention.o_proj,
                            q_norm,
                            k_norm,
                            post_norm,
                            router,
                            experts,
                            shared_expert,
                            shared_gate,
                            top_k,
                            spec,
                        ) {
                            Ok((output, key, value)) => {
                                let layout = AttentionLayout {
                                    num_attention_heads: config.num_attention_heads,
                                    num_key_value_heads: config.num_key_value_heads,
                                    head_dim,
                                    rope_dims: config.rope_dims.unwrap_or(head_dim),
                                    attn_scalar: config
                                        .query_pre_attn_scalar
                                        .unwrap_or(head_dim as f32),
                                    sliding_window: None,
                                };
                                cache.append_batch(&key, &value, &layout)?;
                                return Ok(output);
                            }
                            Err(error) => {
                                crate::thermal_guard::check_fallback(&error)?;
                                if trace_prefill_enabled() {
                                    eprintln!("prefill gpu gated fallback: {error}");
                                }
                            }
                        }
                    }
                }
            }
        }
        let norm_started = profile.then(Instant::now);
        let normed = rms_norm(x, &self.input_norm, config.rms_eps)?;
        #[cfg(feature = "devtools")]
        crate::devtools::layer_dump::record("attention_input", &normed)?;
        let norm_elapsed = norm_started.map(|started| started.elapsed());
        let attention_started = profile.then(Instant::now);
        let attn_out = match &self.attention {
            AttentionBlock::Full(attention) => {
                let context = full_attention_context_prefill(
                    config,
                    &normed,
                    cache,
                    position_offset,
                    attention,
                    runtime,
                )?;
                attention.o_proj.forward_with_runtime(&context, runtime)?
            }
            AttentionBlock::Linear(linear) => linear.forward_cached_batch_with_runtime(
                config.linear_attention_config()?,
                &normed,
                &mut cache.linear,
                runtime,
            )?,
        };
        let attention_elapsed = attention_started.map(|started| started.elapsed());
        let tail_started = profile.then(Instant::now);
        let output = self.combine_attention_and_mlp(config, x, &attn_out, runtime)?;
        print_layer_profile(
            total_started,
            norm_elapsed,
            attention_elapsed,
            tail_started.map(|started| started.elapsed()),
        );
        Ok(output)
    }

    pub(super) fn forward_cached(
        &self,
        config: &CausalDecoderConfig,
        x: &Tensor,
        cache: &mut LayerKvCache,
        position: usize,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        self.ensure_runtime_supported(runtime)?;
        let profile = profile_layer_enabled();
        let total_started = profile.then(Instant::now);
        let norm_started = profile.then(Instant::now);
        let normed = rms_norm(x, &self.input_norm, config.rms_eps)?;
        #[cfg(feature = "devtools")]
        crate::devtools::layer_dump::record("attention_input", &normed)?;
        let norm_elapsed = norm_started.map(|started| started.elapsed());
        let attention_started = profile.then(Instant::now);
        let attn_out = match &self.attention {
            AttentionBlock::Full(attention) => {
                let context = full_attention_context_cached(
                    config, &normed, cache, position, attention, runtime,
                )?;
                let _attention_elapsed = attention_started.map(|started| started.elapsed());
                #[cfg(gpu_metal)]
                if let (Some(metal), Some(norm), Some(FeedForward::Moe(mlp))) = (
                    runtime.metal_executor(),
                    self.post_attention_norm.as_ref(),
                    self.mlp.as_ref(),
                ) {
                    if let Some((router, experts, top_k)) = mlp.metal_parts() {
                        let tail_started = profile.then(Instant::now);
                        let output = metal.full_attention_tail_moe(
                            x,
                            &context,
                            &attention.o_proj,
                            norm,
                            router,
                            experts,
                            top_k,
                            config.rms_eps,
                        );
                        if let Err(error) = &output {
                            crate::thermal_guard::check_fallback(error)?;
                        }
                        if let Ok(output) = output {
                            print_layer_profile(
                                total_started,
                                norm_elapsed,
                                _attention_elapsed,
                                tail_started.map(|started| started.elapsed()),
                            );
                            return Ok(output);
                        }
                    } else if let Some((router, experts, top_k, shared_expert, shared_gate)) =
                        mlp.shared_metal_parts()
                    {
                        let tail_started = profile.then(Instant::now);
                        let output = metal.full_attention_tail_moe_shared(
                            x,
                            &context,
                            &attention.o_proj,
                            norm,
                            router,
                            experts,
                            top_k,
                            shared_expert,
                            shared_gate,
                            config.rms_eps,
                        );
                        if let Err(error) = &output {
                            crate::thermal_guard::check_fallback(error)?;
                        }
                        if let Ok(output) = output {
                            print_layer_profile(
                                total_started,
                                norm_elapsed,
                                _attention_elapsed,
                                tail_started.map(|started| started.elapsed()),
                            );
                            return Ok(output);
                        }
                    }
                }
                attention.o_proj.forward_with_runtime(&context, runtime)?
            }
            AttentionBlock::Linear(linear) => linear.forward_cached_with_runtime(
                config.linear_attention_config()?,
                &normed,
                &mut cache.linear,
                runtime,
            )?,
        };
        let attention_elapsed = attention_started.map(|started| started.elapsed());
        let tail_started = profile.then(Instant::now);
        let output = self.combine_attention_and_mlp(config, x, &attn_out, runtime)?;
        print_layer_profile(
            total_started,
            norm_elapsed,
            attention_elapsed,
            tail_started.map(|started| started.elapsed()),
        );
        Ok(output)
    }
}

#[cfg(gpu_metal)]
impl FullAttention {
    /// Returns the effective V projection of the resident layout.
    ///
    /// Gemma 4 omits `v_proj` on its global layers because K and V share the
    /// same weights. The generic forward already clones K in this case; the resident
    /// setup must concatenate Q/K/K to keep exactly this contract.
    pub(super) fn resident_v_proj(&self) -> &Linear {
        self.v_proj.as_ref().unwrap_or(&self.k_proj)
    }
}

#[cfg(all(test, gpu_metal))]
mod tests {
    use super::*;

    fn quantized_projection(bits: usize, packed_cols: usize) -> Linear {
        let cols = packed_cols * 32 / bits;
        let scales = Tensor::from_vec(vec![1, 1], vec![1.0]).expect("invariant: valid scales");
        let biases = Tensor::from_vec(vec![1, 1], vec![0.0]).expect("invariant: valid biases");
        let weight = crate::AffineQuantizedTensor::new(
            &[1, packed_cols],
            vec![0; packed_cols],
            scales,
            biases,
            cols,
            bits,
        )
        .expect("invariant: valid quantized weight");
        Linear::new_quantized(weight, None).expect("invariant: valid quantized projection")
    }

    #[test]
    fn resident_projection_accepts_dense_and_kernel_backed_bits_only() {
        let dense = Linear::new(
            Tensor::from_vec(vec![1, 1], vec![0.0]).expect("invariant: valid dense weight"),
            None,
        )
        .expect("invariant: valid dense projection");
        assert_eq!(resident_projection_unsupported_bits(&dense), None);

        for (bits, packed_cols) in [(2, 1), (3, 3), (4, 1), (5, 5), (6, 3), (8, 1)] {
            let projection = quantized_projection(bits, packed_cols);
            assert_eq!(resident_projection_unsupported_bits(&projection), None);
        }

        // Valid affine formats, but without a specialized resident kernel.
        for bits in [1, 16] {
            let projection = quantized_projection(bits, 1);
            assert_eq!(
                resident_projection_unsupported_bits(&projection),
                Some(bits)
            );
        }
    }
}
