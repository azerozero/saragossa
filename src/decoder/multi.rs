//! Dense multi-stream decode step (light-batch with N streams): N tokens from N
//! different sequences in ONE command buffer.
//!
//! The projections (q/k/v/o, linear-attn in/out-proj, dense MLP, lm_head) are
//! batched over N rows, so the weights are read once per step instead of N times,
//! while RoPE, K/V append, attention and conv/SSM stay as dispatches
//! PER STREAM on each stream's state, with the solo kernels. The row
//! matmuls are not bit-identical to the solo single-row qmv: the drift
//! (~1e-6) is measured by the multi-stream oracle, hence the explicit opt-in.

#[cfg(gpu_metal)]
use super::*;

#[cfg(gpu_metal)]
use crate::decode_resident::MultiFullAttnStream;

#[cfg(gpu_metal)]
impl CausalDecoder {
    /// Returns `true` if the dense multi-stream step applies to the resident cache:
    /// dense full-attn layers (exit gate, no sliding window, sinks,
    /// Gemma norms or flint MoE) and dense linear-attn layers, resident buffers
    /// `FullDense`/`LinearDense`, exactly those the step encodes.
    pub(crate) fn supports_resident_multi_dense(&self, cache: &CausalDecoderCache) -> bool {
        let Some(arena) = cache.resident.as_ref() else {
            return false;
        };
        if !self.multi_dense_layers_eligible() {
            return false;
        }
        self.layers.iter().enumerate().all(|(index, _)| {
            if self.plan.layers[index].resident_full {
                matches!(
                    arena.layers.get(index),
                    Some(ResidentLayerBuffers::FullDense(resolved))
                        if resolved.parallel_moe_weights().is_none()
                            && resolved.sigmoid_moe_weights().is_none()
                            && resolved.pre_feedforward_norm.is_none()
                            && resolved.post_feedforward_norm.is_none()
                )
            } else {
                matches!(
                    arena.layers.get(index),
                    Some(ResidentLayerBuffers::LinearDense(_))
                )
            }
        })
    }

    /// Part of [`Self::supports_resident_multi_dense`] independent of
    /// the arena: executor, config and layer shapes. `serve` queries it
    /// before it has a cache, to decide whether to form a batch.
    pub(super) fn multi_dense_layers_eligible(&self) -> bool {
        if self.forward_runtime().metal_executor().is_none()
            || self.config.metal_unsupported_reason().is_some()
            || !self.config.attn_output_gate
            || self.config.head_dim.is_none()
            || self.config.attention_sinks
        {
            return false;
        }
        self.layers.iter().enumerate().all(|(index, layer)| {
            if !matches!(layer.mlp.as_ref(), Some(FeedForward::Dense(_))) {
                return false;
            }
            if self.plan.layers[index].resident_full {
                // `v_proj` missing (k_eq_v): the solo takes the `[q|k|v]` layout
                // without a gate, while the multi step assumes `[q+gate|k|v]`.
                matches!(&layer.attention, AttentionBlock::Full(attention) if attention.v_proj.is_some())
                    && self.plan.layers[index].resident.sliding_window.is_none()
            } else {
                matches!(&layer.attention, AttentionBlock::Linear(_))
            }
        })
    }

    /// Decodes ONE token for EACH of the `caches.len()` streams (at least 2) in a
    /// single command buffer, on-device argmax per row. Returns the tokens
    /// in cache order (compact row = rank in `caches`).
    ///
    /// The weights and the batched scratch come from the arena of the first stream; the
    /// per-stream scratch is namespaced by the arena slot of each stream.
    ///
    /// # Errors
    ///
    /// Returns an error if a precondition is missing (arena, per-layer state,
    /// dimensions, layer out of scope) or if a Metal encoding fails.
    pub(super) fn decode_tokens_resident_multi(
        &self,
        caches: &mut [&mut CausalDecoderCache],
        tokens: &[usize],
    ) -> Result<Vec<usize>> {
        let rows = caches.len();
        if rows < 2 || tokens.len() != rows {
            return Err(InferError::Dimension(format!(
                "multi decode: {rows} streams for {} tokens (at least 2)",
                tokens.len()
            )));
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Err(InferError::Metal(
                "multi decode without a Metal executor".to_string(),
            ));
        };
        let theta = self
            .config
            .rope_theta
            .ok_or_else(|| InferError::Config("rope_theta missing (multi decode)".to_string()))?;
        let eps = self.config.rms_eps;
        let hidden = self.final_norm.data().len();
        let linear_dims = if self.has_resident_linear_attention_layer() {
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
                    InferError::Shape("conv_dim overflows (multi decode)".to_string())
                })?;
            Some((
                la_spec,
                LinearAttnResidentDims {
                    in_dim: hidden,
                    conv_dim,
                    value_dim,
                    key_dim,
                },
            ))
        } else {
            None
        };

        // Disjoint borrows per stream: per-layer states (mutable) vs arena.
        let rope_positions = caches
            .iter()
            .map(|cache| cache.current_pos())
            .collect::<Result<Vec<_>>>()?;
        let mut parts = Vec::with_capacity(rows);
        for cache in caches.iter_mut() {
            let CausalDecoderCache {
                layers,
                position,
                resident,
                ..
            } = &mut **cache;
            let arena = resident
                .as_ref()
                .ok_or_else(|| InferError::Metal("resident arena missing (multi)".to_string()))?;
            parts.push((layers, position, arena));
        }
        let slots: Vec<u64> = parts
            .iter()
            .map(|(_, _, arena)| arena.state.scratch_namespace())
            .collect();
        let arena = parts
            .first()
            .map(|(_, _, arena)| *arena)
            .ok_or_else(|| InferError::Metal("multi decode without streams".to_string()))?;

        let embed = self.embed_scaled(tokens)?;
        let (batch, embed_hidden) = embed.as_matrix()?;
        if batch != rows || embed_hidden != hidden {
            return Err(InferError::Dimension(format!(
                "multi embedding [{batch},{embed_hidden}], expected [{rows},{hidden}]"
            )));
        }
        let elements = rows
            .checked_mul(hidden)
            .ok_or_else(|| InferError::Dimension("multi decode hidden overflows".to_string()))?;
        let rows_a = arena.state.scratch().lease(elements, GpuElement::F32)?;
        let rows_b = arena.state.scratch().lease(elements, GpuElement::F32)?;
        arena.state.upload(rows_a.tensor(), embed.data())?;

        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let encoder_guard = crate::metal_backend::EncoderEndGuard::new(encoder);
        let mut owned: Vec<metal::Buffer> = Vec::new();

        let mut current = &rows_a;
        let mut other = &rows_b;
        for (index, layer) in self.layers.iter().enumerate() {
            if !matches!(layer.mlp.as_ref(), Some(FeedForward::Dense(_))) {
                return Err(InferError::Config(format!(
                    "multi decode: dense MLP expected at layer {index}"
                )));
            }
            match arena.layers.get(index) {
                Some(ResidentLayerBuffers::FullDense(resolved))
                    if self.plan.layers[index].resident_full =>
                {
                    let AttentionBlock::Full(attention) = &layer.attention else {
                        return Err(InferError::Config(format!(
                            "multi decode: full-attn layer {index} expected"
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
                    let mut streams = Vec::with_capacity(rows);
                    for (((layers, _, _), slot), &rope_position) in
                        parts.iter_mut().zip(&slots).zip(&rope_positions)
                    {
                        let kv = layers[index].full.as_mut().ok_or_else(|| {
                            InferError::Metal("full-attn KV missing (multi)".to_string())
                        })?;
                        let dims = self.plan.layers[index]
                            .resident
                            .resident_windowed_full_attn_layer_dims(
                                hidden,
                                rope_position,
                                eps,
                                theta,
                            )?;
                        streams.push(MultiFullAttnStream {
                            kv,
                            dims,
                            slot: *slot,
                        });
                    }
                    arena.state.encode_full_attn_dense_layer_multi(
                        metal,
                        encoder_guard.encoder(),
                        &mut owned,
                        &mut streams,
                        weights,
                        current.tensor().buffer(),
                        other.tensor().buffer(),
                    )?;
                }
                Some(ResidentLayerBuffers::LinearDense(resolved))
                    if !self.plan.layers[index].resident_full =>
                {
                    let Some((la_spec, res_dims)) = linear_dims else {
                        return Err(InferError::Config(
                            "dims linear-attn multi absentes".to_string(),
                        ));
                    };
                    let states = parts
                        .iter()
                        .map(|(layers, _, _)| {
                            layers[index].linear.metal_state().ok_or_else(|| {
                                InferError::Metal("linear-attn state missing (multi)".to_string())
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let weights = LinearAttnDenseLayerWeights {
                        input_norm: &resolved.input_norm,
                        linear: &resolved.linear,
                        post_norm: &resolved.post_norm,
                        gate_proj: &resolved.gate_proj,
                        up_proj: &resolved.up_proj,
                        down_proj: &resolved.down_proj,
                        tail_score: &arena.dense_tail_score,
                    };
                    arena.state.encode_linear_attn_dense_layer_multi(
                        metal,
                        encoder_guard.encoder(),
                        &mut owned,
                        &states,
                        &slots,
                        weights,
                        la_spec,
                        res_dims,
                        hidden,
                        eps,
                        current.tensor().buffer(),
                        other.tensor().buffer(),
                    )?;
                }
                _ => {
                    return Err(InferError::Config(format!(
                        "multi decode: dense resident buffers missing for layer {index}"
                    )));
                }
            }
            std::mem::swap(&mut current, &mut other);
        }

        let final_rows = arena.state.scratch().lease(elements, GpuElement::F32)?;
        metal.encode_rms_norm_rows(
            encoder_guard.encoder(),
            current.tensor().buffer(),
            &arena.final_norm,
            final_rows.tensor().buffer(),
            rows,
            hidden,
            eps,
        )?;
        let indices = arena.state.scratch().lease(rows, GpuElement::U32)?;
        metal.encode_lm_head_argmax_rows_buffers(
            encoder_guard.encoder(),
            final_rows.tensor().buffer(),
            &arena.lm_head,
            indices.tensor().buffer(),
            0,
            0,
            rows,
            hidden,
        )?;
        encoder_guard.end();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        drop(owned);

        let raw = crate::metal_backend::read_u32_buffer(indices.tensor().buffer(), rows)?;
        if raw.len() != rows {
            return Err(InferError::Metal(format!(
                "multi decode: {} tokens read back for {rows} streams",
                raw.len()
            )));
        }
        for (_, position, _) in &mut parts {
            **position += 1;
        }
        raw.into_iter()
            .map(|token| {
                usize::try_from(token).map_err(|_| {
                    InferError::Metal(format!("multi token out of usize range: {token}"))
                })
            })
            .collect()
    }
}

/// Multi-stream oracles on the real hybrid dense model (Qwen3.8-27B):
/// `SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL` points to its weights. Strict mode
/// recommended: `SARAGOSSA_RUST_QMM_SKINNY=0`.
#[cfg(all(test, gpu_metal))]
mod tests {
    use super::*;

    fn real_model() -> Option<CausalDecoder> {
        let model_dir = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL")
            .map(std::path::PathBuf::from)
            .filter(|path| path.is_dir());
        let model_dir = crate::test_support::require_real_model(
            model_dir,
            "SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL pointing to the hybrid dense model",
        )?;
        let assets =
            crate::ModelAssets::load_local(&model_dir).expect("invariant: real model assets");
        Some(
            crate::load_causal_decoder(&assets)
                .and_then(CausalDecoder::with_metal_runtime)
                .expect("invariant: real model loaded with Metal"),
        )
    }

    /// Deterministic synthetic prompt of `len` tokens (ids from the current vocabulary).
    fn prompt(seed: usize, len: usize) -> Vec<usize> {
        (0..len)
            .map(|index| 1_000 + (seed * 7_919 + index * 104_729) % 30_000)
            .collect()
    }

    fn first_divergence(batch: &[usize], solo: &[usize]) -> Option<usize> {
        (batch != solo).then(|| {
            batch
                .iter()
                .zip(solo)
                .position(|(left, right)| left != right)
                .unwrap_or(batch.len().min(solo.len()))
        })
    }

    /// Gate 1: N streams with an identical prompt output the same bytes (no
    /// state leak between streams), through the multi-stream step actually exercised.
    #[test]
    #[ignore = "real hybrid dense model required"]
    fn multi_dense_identical_prompts_give_identical_streams() {
        let Some(model) = real_model() else {
            return;
        };
        let options = GenerationOptions::default();
        for streams in [2_usize, 4, 8] {
            let prompts = vec![prompt(0, 48); streams];
            let (outputs, profile) = model
                .generate_greedy_lightbatch_profiled(&prompts, &vec![32; streams], &options)
                .expect("invariant: light-batch multi");
            assert!(
                profile.multi_steps > 0,
                "N={streams}: multi step not exercised"
            );
            for (stream, output) in outputs.iter().enumerate() {
                assert_eq!(
                    output.tokens, outputs[0].tokens,
                    "N={streams} flux {stream}"
                );
            }
        }
    }

    /// Gate 2: prompts of different lengths, each stream compared to its
    /// solo. The first divergence per stream is printed; a divergence before
    /// the 16th token is a bug (a late near-tie drift is tolerated).
    #[test]
    #[ignore = "real hybrid dense model required"]
    fn multi_dense_streams_track_their_solo() {
        let Some(model) = real_model() else {
            return;
        };
        let options = GenerationOptions::default();
        let bases = [prompt(1, 64), prompt(2, 40)];
        let max_new = 48;
        for streams in [2_usize, 4, 8] {
            let prompts: Vec<Vec<usize>> = (0..streams)
                .map(|stream| bases[stream % 2][stream..].to_vec())
                .collect();
            let (outputs, profile) = model
                .generate_greedy_lightbatch_profiled(&prompts, &vec![max_new; streams], &options)
                .expect("invariant: light-batch multi");
            assert!(
                profile.multi_steps > 0,
                "N={streams}: multi step not exercised"
            );
            for (stream, (output, prompt)) in outputs.iter().zip(&prompts).enumerate() {
                let solo = model
                    .generate_greedy_timed_with_options(prompt, max_new, &options)
                    .expect("invariant: solo")
                    .tokens;
                let divergence = first_divergence(&output.tokens, &solo);
                eprintln!("multi N={streams} stream={stream} first_divergence={divergence:?}");
                // No divergence observed (default and QMM_SKINNY=0): the oracle requires
                // identity; a future kernel drift will have to be justified by
                // a measured near-tie, not absorbed by an index tolerance.
                assert!(
                    divergence.is_none(),
                    "N={streams} flux {stream}: divergence {divergence:?}"
                );
            }
        }
    }

    /// Transitions 5 → 4 → 3 → 2 → 1: distinct budgets (stream 0 finishes
    /// first, non-contiguous endings) and a stop token; each stream follows its solo
    /// with the same budget and N decreases step by step down to the solo.
    #[test]
    #[ignore = "real hybrid dense model required"]
    fn multi_dense_shrinks_as_streams_finish() {
        let Some(model) = real_model() else {
            return;
        };
        let prompts: Vec<Vec<usize>> = (0..5).map(|stream| prompt(10 + stream, 32)).collect();
        let budgets = [3_usize, 14, 6, 20, 9];
        // Stop token taken from the solo of stream 3: it stops it before its budget.
        let free = model
            .generate_greedy_timed_with_options(&prompts[3], budgets[3], &Default::default())
            .expect("invariant: free solo")
            .tokens;
        let options = GenerationOptions {
            stop_token_ids: vec![free[11]],
            ..GenerationOptions::default()
        };
        let (outputs, profile) = model
            .generate_greedy_lightbatch_profiled(&prompts, &budgets, &options)
            .expect("invariant: light-batch multi");
        assert!(profile.multi_steps > 0, "multi step not exercised");
        let widths: Vec<usize> = profile.steps.iter().map(|(width, _)| *width).collect();
        eprintln!("multi transitions widths={widths:?}");
        assert!(
            widths.windows(2).all(|pair| pair[1] <= pair[0]),
            "width must only decrease: {widths:?}"
        );
        assert_eq!(widths.first(), Some(&5), "{widths:?}");
        assert_eq!(widths.last(), Some(&1), "{widths:?}");
        for (stream, (output, prompt)) in outputs.iter().zip(&prompts).enumerate() {
            let solo = model
                .generate_greedy_timed_with_options(prompt, budgets[stream], &options)
                .expect("invariant: solo")
                .tokens;
            assert_eq!(output.tokens.len(), solo.len(), "stream {stream}: length");
            assert!(
                first_divergence(&output.tokens, &solo).is_none_or(|index| index >= 16),
                "flux {stream}: {:?} != {solo:?}",
                output.tokens
            );
        }
    }
}
