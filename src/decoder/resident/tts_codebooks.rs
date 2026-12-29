//! Sampled frame of the Qwen3-TTS code predictor in one command buffer.
//!
//! The step-by-step path makes 16 CPU↔GPU round trips per frame: `small_to_mtp`
//! projection on CPU, one command buffer per step, logits read back and
//! CPU sampling. Here the 16 steps (`final_state` seed, then cb0 and 14 codebooks)
//! chain in a single command buffer: projection and bias, 5 layers,
//! final norm, head, GPU top-k/top-p sampling and gather of the embedding of the
//! sampled code, which becomes the input of the next step. The CPU reads back 15 `u32` per frame.
//!
//! Arithmetic: layers and heads are the same kernels as the step-by-step
//! path; the projection moves from CPU to GPU (reduction-order rounding) and
//! sampling follows `tts_sampler`. Greedy never takes this path.

use super::super::*;
use crate::decode_resident::{TtsCodebookSample, TTS_SAMPLER_MAX_VOCAB, TTS_SAMPLER_TRACE_K};

/// GPU weights of a fused frame, resolved once per generation.
pub(crate) struct TtsCodebookWeights {
    projection: MetalLinearWeightBuffers,
    projection_bias: Option<metal::Buffer>,
    heads: Vec<MetalLinearWeightBuffers>,
    embeddings: Vec<MetalEmbeddingWeightBuffers>,
    talker_hidden: usize,
    vocab: usize,
    /// Concatenated QKV per layer for [`DecodeResidentState::encode_tts_cp_layer`];
    /// `None`: general path (kill-switch or ineligible layer).
    fused_qkv: Option<Vec<Vec<MetalLinearWeightBuffers>>>,
}

/// Distributions and logits read back for the test oracle.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "read by the fused_codebooks_match_cpu_oracle oracle"
    )
)]
pub(crate) struct TtsCodebookTrace {
    /// Logits of each head, `[heads, vocab]`.
    pub(crate) logits: Vec<f32>,
    /// Distribution retained by sampling: (token, normalized probability), by rank.
    pub(crate) distributions: Vec<Vec<(usize, f32)>>,
}

impl TtsCodebookWeights {
    /// Vocabulary size of each head.
    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    /// Removes the fused layers (test reference); `true` if they
    /// were active.
    #[cfg(test)]
    pub(crate) fn take_fused_kernels(&mut self) -> bool {
        self.fused_qkv.take().is_some()
    }
}

/// Layer eligible for the fused TTS frame: the kernel always applies
/// QK-norm, has no V norm and only encodes SwiGLU. A layer without
/// QK-norm (Llama, Mistral) keeps the general path instead of failing at
/// encoding.
pub(in crate::decoder) fn tts_cp_fused_layer_eligible(
    attention: &FullAttention,
    mlp: &GatedMlp,
) -> bool {
    attention.q_norm.is_some()
        && attention.k_norm.is_some()
        && !attention.value_norm
        && matches!(mlp.activation(), crate::mlp::Activation::Silu)
}

impl CausalDecoder {
    /// Resolves the code predictor weights for [`Self::decode_tts_codebooks_resident`].
    ///
    /// Returns `Ok(None)` without a Metal executor, without a possible resident arena, if
    /// a layer is not resident full-attn or if the vocabulary exceeds the
    /// sort of the sampling kernel: the caller then keeps the step-by-step path.
    ///
    /// # Errors
    ///
    /// Returns an error if a shape is inconsistent or an upload fails.
    pub(crate) fn resolve_tts_codebook_weights(
        &self,
        projection: &Linear,
        heads: &[Linear],
        embeddings: &[Tensor],
    ) -> Result<Option<TtsCodebookWeights>> {
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(None);
        };
        if !self.supports_resident_full_decode()
            || self.plan.layers.iter().any(|layer| !layer.resident_full)
            || heads.is_empty()
            || embeddings.len() + 1 < heads.len()
        {
            return Ok(None);
        }
        let projection_buffers =
            metal.resolve_linear_weight_buffers(projection.weight(), "tts_cp_projection")?;
        let hidden = self.final_norm.len();
        if metal.linear_weight_out_dim(&projection_buffers) != hidden {
            return Err(InferError::Dimension(
                "projection code predictor: sortie ≠ hidden".into(),
            ));
        }
        let [_, talker_hidden] = projection.weight().shape() else {
            return Err(InferError::Dimension(
                "projection code predictor rang ≠ 2".into(),
            ));
        };
        let projection_bias = projection
            .bias()
            .map(|bias| metal.cached_buffer_from_f32(bias.data(), "tts_cp_projection_bias"))
            .transpose()?;
        let heads = heads
            .iter()
            .map(|head| {
                if head.bias().is_some() {
                    return Err(InferError::Config(
                        "code predictor head with bias unsupported".into(),
                    ));
                }
                metal.resolve_linear_weight_buffers(head.weight(), "tts_cp_head")
            })
            .collect::<Result<Vec<_>>>()?;
        let vocab = metal.linear_weight_out_dim(&heads[0]);
        if vocab > TTS_SAMPLER_MAX_VOCAB
            || heads
                .iter()
                .any(|head| metal.linear_weight_out_dim(head) != vocab)
        {
            return Ok(None);
        }
        let embeddings = embeddings
            .iter()
            .take(heads.len() - 1)
            .map(|table| {
                let (rows, dim) = table.as_matrix()?;
                if rows != vocab || dim != *talker_hidden {
                    return Err(InferError::Dimension(format!(
                        "code predictor embedding [{rows}, {dim}], expected [{vocab}, {talker_hidden}]"
                    )));
                }
                // The caller checks at load that the tables are exact in bf16.
                Ok(MetalEmbeddingWeightBuffers::DenseBf16 {
                    table: metal.cached_buffer_from_f32_as_bf16(table.data(), "tts_cp_embedding")?,
                    vocab: rows,
                    dim,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let fused_qkv = if crate::runtime_flags::tts_cp_fused_kernels_enabled() {
            self.resolve_tts_cp_fused_qkv(metal)?
        } else {
            None
        };
        Ok(Some(TtsCodebookWeights {
            projection: projection_buffers,
            projection_bias,
            heads,
            embeddings,
            talker_hidden: *talker_hidden,
            vocab,
            fused_qkv,
        }))
    }

    /// Has the embedding steps of `cache` (TTS talker) encoded by the
    /// fused 8-dispatch layer, bit-identical to the general path. Returns
    /// `false` without changing anything if a layer is out of scope, without a resident
    /// arena or without Metal.
    ///
    /// NOTE: the QKV is only concatenated (weight copy freed with the arena) if
    /// the weights are not backed by storage; otherwise three qmv read the views.
    ///
    /// # Errors
    ///
    /// Returns an error if a shape is inconsistent or an upload fails.
    pub(crate) fn enable_tts_fused_layers(&self, cache: &mut CausalDecoderCache) -> Result<bool> {
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(false);
        };
        let Some(arena) = cache.resident.as_mut() else {
            return Ok(false);
        };
        if self.plan.layers.iter().any(|layer| !layer.resident_full) {
            return Ok(false);
        }
        arena.tts_fused_qkv = self.resolve_tts_cp_fused_qkv(metal)?;
        Ok(arena.tts_fused_qkv.is_some())
    }

    /// Concatenated QKV of each layer if all belong to the fused
    /// TTS layer: Qwen3 without output gate, sinks or V norm, dense MLP
    /// and aligned u6 gs64 projections. `None` otherwise.
    fn resolve_tts_cp_fused_qkv(
        &self,
        metal: &crate::metal_backend::MetalExecutor,
    ) -> Result<Option<Vec<Vec<MetalLinearWeightBuffers>>>> {
        use crate::metal_backend::MetalExecutor;
        if self.config.attn_output_gate || self.config.attention_sinks {
            return Ok(None);
        }
        let hidden = self.final_norm.len();
        let mut fused = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (AttentionBlock::Full(attention), Some(FeedForward::Dense(mlp))) =
                (&layer.attention, layer.mlp.as_ref())
            else {
                return Ok(None);
            };
            let Some(v_proj) = attention.v_proj.as_ref() else {
                return Ok(None);
            };
            if !tts_cp_fused_layer_eligible(attention, mlp) {
                return Ok(None);
            }
            let (gate_proj, up_proj, down_proj) = mlp.projections();
            let sources = [
                attention.q_proj.weight(),
                attention.k_proj.weight(),
                v_proj.weight(),
            ];
            // Weights backed by storage: a concat would copy them (≈ 190 MB on the
            // 1.7B talker), so q, k, v stay three views read without a copy.
            let qkv = if metal.concat_would_duplicate_affine_storage(&sources) {
                sources
                    .iter()
                    .map(|weight| metal.resolve_linear_weight_buffers(weight, "tts_cp_qkv_part"))
                    .collect::<Result<Vec<_>>>()?
            } else {
                match metal.resolve_concat_linear_weight_buffers(&sources, "tts_cp_qkv_proj") {
                    Ok(qkv) => vec![qkv],
                    Err(InferError::Dimension(_)) => return Ok(None),
                    Err(error) => return Err(error),
                }
            };
            let o_proj =
                metal.resolve_linear_weight_buffers(attention.o_proj.weight(), "tts_cp_o")?;
            let gate = metal.resolve_linear_weight_buffers(gate_proj.weight(), "tts_cp_gate")?;
            let up = metal.resolve_linear_weight_buffers(up_proj.weight(), "tts_cp_up")?;
            let down = metal.resolve_linear_weight_buffers(down_proj.weight(), "tts_cp_down")?;
            let inter = metal.linear_weight_out_dim(&gate);
            let q_dim = metal.linear_weight_in_dim(&o_proj);
            if !qkv
                .iter()
                .all(|part| MetalExecutor::is_aligned_u6_weight(part, hidden))
                || !MetalExecutor::is_aligned_u6_weight(&o_proj, q_dim)
                || !MetalExecutor::is_aligned_u6_weight(&gate, hidden)
                || !MetalExecutor::is_aligned_u6_weight(&up, hidden)
                || !MetalExecutor::is_aligned_u6_weight(&down, inter)
                || metal.linear_weight_out_dim(&up) != inter
                || metal.linear_weight_out_dim(&down) != hidden
                || metal.linear_weight_out_dim(&o_proj) != hidden
            {
                return Ok(None);
            }
            fused.push(qkv);
        }
        Ok(Some(fused))
    }

    /// Decodes the codebooks of a frame in one command buffer and returns the
    /// `heads.len()` sampled codes. `final_state` and `first_embedding` are
    /// talker rows (not projected). Draw `i` uses the RNG state
    /// `rng_state_for_draw(rng_state, i)`: the caller then advances its
    /// sampler by that many draws. The cache is zeroed at the start.
    ///
    /// Returns `Ok(None)` if the resident arena is missing.
    ///
    /// # Errors
    ///
    /// Returns an error if a shape is invalid or an encoding fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "cache, weights, two input rows, sampling parameters and trace"
    )]
    pub(crate) fn decode_tts_codebooks_resident(
        &self,
        cache: &mut CausalDecoderCache,
        weights: &TtsCodebookWeights,
        final_state: &[f32],
        first_embedding: &[f32],
        sample: TtsCodebookSample,
        rng_state: u64,
        trace: bool,
    ) -> Result<Option<(Vec<u32>, Option<TtsCodebookTrace>)>> {
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(None);
        };
        if final_state.len() != weights.talker_hidden
            || first_embedding.len() != weights.talker_hidden
        {
            return Err(InferError::Dimension(format!(
                "code predictor inputs expected to have {} elements",
                weights.talker_hidden
            )));
        }
        let heads = weights.heads.len();
        let vocab = weights.vocab;
        let hidden = self.final_norm.len();
        let theta = self.config.rope_theta.ok_or_else(|| {
            InferError::Config("rope_theta missing (resident TTS frame)".to_string())
        })?;
        let eps = self.config.rms_eps;
        self.reset_resident_decode_cache(cache)?;
        let CausalDecoderCache {
            layers,
            position: cache_position,
            resident,
            ..
        } = cache;
        let Some(arena) = resident.as_mut() else {
            return Ok(None);
        };

        let scratch = arena.state.scratch();
        let seed = scratch.lease(weights.talker_hidden, GpuElement::F32)?;
        let first = scratch.lease(weights.talker_hidden, GpuElement::F32)?;
        let embed = scratch.lease(weights.talker_hidden, GpuElement::F32)?;
        let codes = scratch.lease(heads, GpuElement::U32)?;
        let final_normed = scratch.lease(hidden, GpuElement::F32)?;
        let logits = (0..heads)
            .map(|_| scratch.lease(vocab, GpuElement::F32))
            .collect::<Result<Vec<_>>>()?;
        let trace_lease = trace
            .then(|| scratch.lease(heads * 2 * TTS_SAMPLER_TRACE_K, GpuElement::F32))
            .transpose()?;
        arena.state.upload(seed.tensor(), final_state)?;
        arena.state.upload(first.tensor(), first_embedding)?;

        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let mut owned: Vec<metal::Buffer> = Vec::new();
        let merged = crate::runtime_flags::tts_merged_dispatches_enabled();

        for step in 0..=heads {
            let input = match step {
                0 => seed.tensor().buffer(),
                1 => first.tensor().buffer(),
                _ => embed.tensor().buffer(),
            };
            let _fused_bias = if metal.tts_predictor_ops {
                crate::metal_backend::ops::linear::predictor::PredictorInput {
                    weight: &weights.projection,
                    bias: weights.projection_bias.as_deref(),
                    dims: [weights.talker_hidden, hidden],
                    merged,
                }
                .encode(metal, encoder, input, arena.hidden_a.buffer())?
            } else {
                // `bias + qmv` of the residual qmv equals `qmv` bit-exactly, then `+= bias`.
                let biased = match &weights.projection_bias {
                    Some(bias) if merged => metal.encode_qmv_u6_residual_buffers(
                        encoder,
                        input,
                        &weights.projection,
                        bias,
                        arena.hidden_a.buffer(),
                        weights.talker_hidden,
                        hidden,
                    )?,
                    _ => false,
                };
                if !biased {
                    let projected = metal.encode_matmul_weight_buffers(
                        encoder,
                        input,
                        1,
                        weights.talker_hidden,
                        &weights.projection,
                        arena.hidden_a.buffer(),
                        false,
                    )?;
                    if projected != hidden {
                        return Err(InferError::Dimension(format!(
                            "code predictor projection yields {projected}, expected {hidden}"
                        )));
                    }
                    if let Some(bias) = &weights.projection_bias {
                        metal.encode_add_row_bias(
                            encoder,
                            arena.hidden_a.buffer(),
                            0,
                            bias,
                            1,
                            hidden,
                        )?;
                    }
                }
                biased
            };
            #[cfg(test)]
            {
                use crate::metal_backend::ops::shadow;
                shadow::visit(if _fused_bias {
                    "bias_fused"
                } else if weights.projection_bias.is_some() {
                    "bias_separate"
                } else {
                    "unbiased"
                });
                shadow::save(
                    metal,
                    encoder,
                    &[("projected", arena.hidden_a.buffer(), hidden)],
                )?;
            }
            let position = *cache_position;
            let mut current = &arena.hidden_a;
            let mut other = &arena.hidden_b;
            for (index, layer) in self.layers.iter().enumerate() {
                let dims = self.plan.layers[index]
                    .resident
                    .resident_windowed_full_attn_layer_dims(hidden, position, eps, theta)?;
                let fused = match &weights.fused_qkv {
                    Some(fused_qkv) => self.encode_tts_cp_fused_layer(
                        metal,
                        arena,
                        &mut layers[index],
                        index,
                        &fused_qkv[index],
                        encoder,
                        &mut owned,
                        dims,
                        current.buffer(),
                        other.buffer(),
                    )?,
                    None => false,
                };
                #[cfg(test)]
                crate::metal_backend::ops::shadow::visit(if fused {
                    "cp_fused"
                } else {
                    "cp_general"
                });
                if !fused {
                    self.encode_resident_full_layer(
                        metal,
                        arena,
                        &mut layers[index],
                        layer,
                        index,
                        encoder,
                        &mut owned,
                        dims,
                        current.buffer(),
                        other.buffer(),
                    )?;
                }
                std::mem::swap(&mut current, &mut other);
            }
            *cache_position += 1;
            if step == 0 {
                // The seed produces only a KV: no norm, no head.
                continue;
            }
            let head = step - 1;
            metal.encode_rms_norm_rows(
                encoder,
                current.buffer(),
                &arena.final_norm,
                final_normed.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            if metal.tts_predictor_ops {
                // NOTE: Resolution checked each biasless head against the same
                // vocabulary. Keep the resident selector and the original
                // readback lease, immediately before this head's single draw.
                crate::metal_backend::ops::linear::predictor::single(
                    metal,
                    encoder,
                    final_normed.tensor().buffer(),
                    &weights.heads[head],
                    logits[head].tensor().buffer(),
                    hidden,
                )?;
                #[cfg(test)]
                crate::metal_backend::ops::shadow::visit_rows("shared_head", 1);
            } else {
                metal.encode_lm_head_logits_readback_buffers(
                    encoder,
                    final_normed.tensor().buffer(),
                    &weights.heads[head],
                    hidden,
                    logits[head].tensor().buffer(),
                )?;
            }
            arena.state.encode_tts_codebook_sample(
                encoder,
                logits[head].tensor().buffer(),
                vocab,
                codes.tensor().buffer(),
                head,
                trace_lease.as_ref().map(|lease| &**lease.tensor().buffer()),
                sample,
                crate::sampling::rng_state_for_draw(rng_state, head),
            )?;
            if head + 1 < heads {
                metal.encode_embedding_from_index_buffers_with_offset(
                    encoder,
                    &weights.embeddings[head],
                    codes.tensor().buffer(),
                    (head * std::mem::size_of::<u32>()) as u64,
                    embed.tensor().buffer(),
                    weights.talker_hidden,
                )?;
            }
        }
        encoder.end_encoding();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        drop(owned);
        let codes = crate::metal_backend::read_u32_buffer(codes.tensor().buffer(), heads)?;
        let trace = match trace_lease {
            None => None,
            Some(lease) => {
                let mut all_logits = Vec::with_capacity(heads * vocab);
                for lease in &logits {
                    all_logits.extend(crate::metal_backend::read_f32_buffer(
                        lease.tensor().buffer(),
                        vocab,
                    )?);
                }
                let raw = crate::metal_backend::read_f32_buffer(
                    lease.tensor().buffer(),
                    heads * 2 * TTS_SAMPLER_TRACE_K,
                )?;
                let distributions = raw
                    .chunks_exact(2 * TTS_SAMPLER_TRACE_K)
                    .map(|row| {
                        let (probs, ids) = row.split_at(TTS_SAMPLER_TRACE_K);
                        probs
                            .iter()
                            .zip(ids)
                            .map(|(prob, id)| (id.to_bits(), *prob))
                            .take_while(|(id, _)| *id != u32::MAX)
                            .map(|(id, prob)| (id as usize, prob))
                            .collect()
                    })
                    .collect();
                Some(TtsCodebookTrace {
                    logits: all_logits,
                    distributions,
                })
            }
        };
        #[cfg(test)]
        if crate::metal_backend::ops::shadow::active() {
            use crate::metal_backend::ops::shadow::{self, audio};
            shadow::terminal("rng", vec![rng_state as u32, (rng_state >> 32) as u32]);
            for (index, layer) in layers.iter().enumerate() {
                let kv = layer
                    .full
                    .as_ref()
                    .ok_or_else(|| InferError::Metal("missing predictor KV".into()))?;
                assert_eq!(kv.len(), heads + 1);
                let (k, v) = kv.read_rows(0, heads + 1)?;
                audio::floats(&format!("cp_k {index}"), &k);
                audio::floats(&format!("cp_v {index}"), &v);
            }
        }
        Ok(Some((codes, trace)))
    }
    /// Layer `index` through [`DecodeResidentState::encode_tts_cp_layer`] with the
    /// arena's resident weights and the frame's concatenated QKV.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident routing: layer state + arena + ping-pong + encoder"
    )]
    pub(in crate::decoder) fn encode_tts_cp_fused_layer(
        &self,
        metal: &crate::metal_backend::MetalExecutor,
        arena: &ResidentArena,
        layer_cache: &mut LayerKvCache,
        index: usize,
        qkv_proj: &[MetalLinearWeightBuffers],
        encoder: &metal::ComputeCommandEncoderRef,
        owned: &mut Vec<metal::Buffer>,
        dims: FullAttnLayerDims,
        layer_in: &metal::BufferRef,
        layer_out: &metal::BufferRef,
    ) -> Result<bool> {
        let Some(ResidentLayerBuffers::FullDense(resolved)) = arena.layers.get(index) else {
            return Err(InferError::Config(format!(
                "resident full-attn dense weights missing for layer {index} (TTS frame)"
            )));
        };
        let (Some(q_norm), Some(k_norm)) = (resolved.q_norm.as_ref(), resolved.k_norm.as_ref())
        else {
            // Without QK-norm (Llama, Mistral): the general path encodes the layer.
            return Ok(false);
        };
        if resolved.pre_feedforward_norm.is_some()
            || resolved.parallel_moe.is_some()
            || resolved.sigmoid_moe.is_some()
            || resolved.value_norm
        {
            // Out of scope: the general path encodes the layer.
            return Ok(false);
        }
        let kv = layer_cache.full.as_mut().ok_or_else(|| {
            InferError::Metal("resident full-attn KV missing (TTS frame)".to_string())
        })?;
        let weights = crate::decode_resident::TtsCpLayerWeights {
            rope_frequencies: &resolved.rope_frequencies,
            input_norm: &resolved.input_norm,
            qkv_proj,
            q_norm,
            k_norm,
            o_proj: &resolved.o_proj,
            post_norm: &resolved.post_norm,
            gate_proj: &resolved.gate_proj,
            up_proj: &resolved.up_proj,
            down_proj: &resolved.down_proj,
        };
        arena.state.encode_tts_cp_layer(
            metal, encoder, owned, kv, weights, dims, layer_in, layer_out,
        )
    }
}
