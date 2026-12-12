use super::super::*;
#[cfg(gpu_metal)]
use super::types::*;
#[cfg(gpu_metal)]
use crate::decoder::ResidentVerifyHead;

/// Verification recorded by the O2 oracle (tests only): position of the
/// first row, input tokens, parents of the optional tree, final states
/// normalized `[rows, hidden]` and the path actually executed (`batched`: row
/// kernels; false for the sequential fallback, one single-row step per token).
#[cfg(all(test, gpu_metal, feature = "devtools"))]
#[derive(Clone, Debug)]
pub(in crate::decoder) struct VerifyRecord {
    pub(in crate::decoder) base_position: usize,
    pub(in crate::decoder) tokens: Vec<usize>,
    pub(in crate::decoder) parents: Option<Vec<u32>>,
    pub(in crate::decoder) states: Vec<f32>,
    pub(in crate::decoder) batched: bool,
    /// Verification through the `Skip` head (fallback without GPU argmax, states only).
    pub(in crate::decoder) skip_head: bool,
}

#[cfg(all(test, gpu_metal, feature = "devtools"))]
thread_local! {
    /// Recorder of resident verifications: `Some` during an O2 oracle.
    pub(in crate::decoder) static VERIFY_RECORDER: std::cell::RefCell<Option<Vec<VerifyRecord>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(super) fn verify_recorder_active() -> bool {
    VERIFY_RECORDER.with(|slot| slot.borrow().is_some())
}

#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(super) fn record_verify(
    base_position: usize,
    tokens: &[usize],
    tree: Option<&crate::metal_backend::VerifyTree>,
    states: &[f32],
    batched: bool,
    skip_head: bool,
) {
    VERIFY_RECORDER.with(|slot| {
        if let Some(records) = slot.borrow_mut().as_mut() {
            records.push(VerifyRecord {
                base_position,
                tokens: tokens.to_vec(),
                parents: tree.map(|tree| tree.parents().to_vec()),
                states: states.to_vec(),
                batched,
                skip_head,
            });
        }
    });
}

impl CausalDecoder {
    /// Row MoE verification: the explicit value of
    /// `SARAGOSSA_RUST_MOE_VERIFY_ROWS`, otherwise active as soon as an MoE MTP head is
    /// loaded. Its fused D1/D2 cycles only exist in rows and carry all
    /// the gain (×1.2 to ×1.6 against AR, docs/perf/mtp-pairwise.md); without a head,
    /// the default stays OFF (lookup only: regression on T0 and T7).
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn moe_verify_rows(&self) -> bool {
        crate::runtime_flags::moe_verify_rows_override().unwrap_or_else(|| {
            matches!(
                self.mtp.as_ref().map(|head| &head.layer.mlp),
                Some(FeedForward::Moe(_))
            )
        })
    }

    /// True if all layers have their resident row buffers: batched
    /// verification (captures, rollback by truncation) is possible.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn resident_layer_batch_supported(&self, arena: &ResidentArena) -> bool {
        self.layers.iter().enumerate().all(|(index, layer)| {
            match (self.plan.layers[index].resident_full, layer.mlp.as_ref()) {
                // The full-attn rows require the output gate
                // (`encode_full_attn_dense_layer_rows_impl`): without it (Llama,
                // Mistral, Gemma), verification stays on ordinary decode.
                (true, _) if !self.config.attn_output_gate => false,
                (true, Some(FeedForward::Dense(_))) => {
                    matches!(
                        arena.layers.get(index),
                        Some(ResidentLayerBuffers::FullDense(_))
                    )
                }
                (true, Some(FeedForward::Moe(_))) if self.moe_verify_rows() => {
                    matches!(
                        arena.layers.get(index),
                        Some(ResidentLayerBuffers::FullMoe(_))
                    )
                }
                (false, Some(FeedForward::Moe(_))) if prefill_moe_rows_enabled() => {
                    matches!(
                        arena.layers.get(index),
                        Some(ResidentLayerBuffers::LinearMoe(_))
                    )
                }
                (false, Some(FeedForward::Dense(_))) => {
                    matches!(
                        arena.layers.get(index),
                        Some(ResidentLayerBuffers::LinearDense(_))
                    )
                }
                _ => false,
            }
        })
    }

    /// Resident verification of `token_ids` in rows. `tree` (DFlash): the
    /// rows form this tree (positions by depth, attention and linear
    /// states by ancestors); requires the batched path and captures, leaves
    /// the input linear states intact (rollback mandatory, see
    /// `restore_tree_resident_progress`).
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn next_final_states_resident_verify(
        &self,
        cache: &mut CausalDecoderCache,
        token_ids: &[usize],
        head: ResidentVerifyHead,
        capture_linear: bool,
        capture_layer_ids: Option<&[usize]>,
        tree: Option<std::rc::Rc<crate::metal_backend::VerifyTree>>,
    ) -> Result<Option<ResidentVerifyOutput>> {
        if token_ids.is_empty() {
            return Ok(None);
        }
        if let Some(tree) = &tree {
            tree.check_rows(token_ids.len(), "resident verification")?;
            if !capture_linear {
                return Err(InferError::Config(
                    "tree verification without linear captures".to_string(),
                ));
            }
        }
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(None);
        };
        let theta = self.config.rope_theta.ok_or_else(|| {
            InferError::Config("rope_theta missing (resident verify)".to_string())
        })?;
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
                    InferError::Shape("conv_dim overflows (resident verify)".to_string())
                })?;
            Some((la_spec, key_dim, value_dim, conv_dim))
        } else {
            None
        };

        let rope_position = cache.current_pos()?;
        let CausalDecoderCache {
            layers,
            position: cache_position,
            resident,
            ..
        } = cache;
        let Some(arena) = resident.as_mut() else {
            return Ok(None);
        };

        let layer_batch_supported =
            token_ids.len() > 1 && self.resident_layer_batch_supported(arena);
        if matches!(head, ResidentVerifyHead::Sample { .. }) && !layer_batch_supported {
            return Err(InferError::Config(
                "sampled verification: row layers and at least two rows required".to_string(),
            ));
        }
        if tree.is_some() && !layer_batch_supported {
            return Err(InferError::Config(
                "tree verification: row layers required".to_string(),
            ));
        }
        if layer_batch_supported {
            let base_position = *cache_position;
            let embed = self.embed_scaled(token_ids)?;
            let (batch, embed_hidden) = embed.as_matrix()?;
            if batch != token_ids.len() || embed_hidden != hidden {
                return Err(InferError::Dimension(format!(
                    "embedding batch={batch} hidden={embed_hidden}, expected batch={} hidden={hidden}",
                    token_ids.len()
                )));
            }
            let batch_elements = batch.checked_mul(hidden).ok_or_else(|| {
                InferError::Dimension("verify batch hidden overflows".to_string())
            })?;
            let batch_a = arena
                .state
                .scratch()
                .lease(batch_elements, GpuElement::F32)?;
            let batch_b = arena
                .state
                .scratch()
                .lease(batch_elements, GpuElement::F32)?;
            arena.state.upload(batch_a.tensor(), embed.data())?;

            let final_states = arena
                .state
                .scratch()
                .lease(batch_elements, GpuElement::F32)?;
            let target_capture_cols = capture_layer_ids
                .map(|layer_ids| layer_ids.len().saturating_mul(hidden))
                .unwrap_or(0);
            let target_captures = if target_capture_cols > 0 {
                let capture_elements = batch.checked_mul(target_capture_cols).ok_or_else(|| {
                    InferError::Dimension("resident hidden capture overflows".to_string())
                })?;
                Some(
                    arena
                        .state
                        .scratch()
                        .lease(capture_elements, GpuElement::F32)?,
                )
            } else {
                None
            };
            let linear_captures = if capture_linear {
                // Tree: one capture per row (the accepted leaf can be the
                // last one); chain: the last row lives in the state itself.
                let capture_rows = if tree.is_some() {
                    batch
                } else {
                    batch.saturating_sub(1)
                };
                if capture_rows == 0 {
                    None
                } else {
                    let linear_states = layers
                        .iter()
                        .map(|layer| layer.linear.metal_state())
                        .collect::<Vec<_>>();
                    Some(metal.lease_linear_attn_state_captures(
                        arena.state.scratch(),
                        &linear_states,
                        capture_rows,
                        tree.is_some(),
                    )?)
                }
            } else {
                None
            };
            let command_buffer = arena.state.queue().new_command_buffer();
            let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
                .then(crate::metal_backend::install_dispatch_barrier_scope);
            let _namespace_guard =
                crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
            let _tree_guard = tree
                .clone()
                .map(crate::metal_backend::install_verify_tree_scope);
            // Request exactness policy: set by the speculative
            // loop (zero temperature), whatever the head type
            // (`Skip` under `SARAGOSSA_RUST_GPU_ARGMAX=0`); by default, only the
            // argmax head is greedy.
            let _greedy_guard = crate::metal_backend::install_verify_greedy_scope(
                crate::metal_backend::request_greedy()
                    .unwrap_or(matches!(head, ResidentVerifyHead::Argmax)),
            );
            let encoder = new_resident_compute_encoder(command_buffer);
            let mut owned: Vec<metal::Buffer> = Vec::new();
            let mut current = batch_a.tensor().buffer();
            let mut other = batch_b.tensor().buffer();

            for (index, layer) in self.layers.iter().enumerate() {
                let layer_cache = &mut layers[index];
                if self.plan.layers[index].resident_full {
                    // All rows in one pass, like the fused D2 step:
                    // row by row, each row re-read the layer weights.
                    let dims = self.plan.layers[index]
                        .resident
                        .resident_windowed_full_attn_layer_dims(
                            hidden,
                            rope_position,
                            eps,
                            theta,
                        )?;
                    // flint (sigmoid MoE) is resolved as `FullDense`: only the
                    // type of the resident buffers selects the shared MoE tail.
                    if matches!(
                        arena.layers.get(index),
                        Some(ResidentLayerBuffers::FullMoe(_))
                    ) {
                        if crate::runtime_flags::verify_skip("full_layer") {
                            metal.encode_copy_with_offsets(
                                encoder,
                                current,
                                0,
                                other,
                                0,
                                batch * hidden,
                            )?;
                        } else {
                            self.encode_resident_full_moe_layer_rows(
                                metal,
                                arena,
                                layer_cache,
                                index,
                                encoder,
                                &mut owned,
                                dims,
                                batch,
                                current,
                                other,
                            )?;
                        }
                    } else {
                        self.encode_resident_full_dense_layer_rows(
                            metal,
                            arena,
                            layer_cache,
                            layer,
                            index,
                            encoder,
                            &mut owned,
                            dims,
                            batch,
                            current,
                            other,
                        )?;
                    }
                } else {
                    let Some((la_spec, key_dim, value_dim, conv_dim)) = linear_dims else {
                        return Err(InferError::Config(
                            "resident linear-attn dims missing".to_string(),
                        ));
                    };
                    let res_dims = LinearAttnResidentDims {
                        in_dim: hidden,
                        conv_dim,
                        value_dim,
                        key_dim,
                    };
                    let captures = linear_captures
                        .as_ref()
                        .and_then(|(captures, _)| captures.get(index))
                        .and_then(|captures| captures.as_deref());
                    match layer.mlp.as_ref() {
                        Some(FeedForward::Moe(_)) => self.encode_resident_linear_layer_rows(
                            metal,
                            arena,
                            layer_cache,
                            layer,
                            index,
                            encoder,
                            &mut owned,
                            la_spec,
                            res_dims,
                            batch,
                            hidden,
                            eps,
                            current,
                            other,
                            captures,
                        )?,
                        Some(FeedForward::Dense(_)) => self
                            .encode_resident_linear_dense_layer_rows(
                                metal,
                                arena,
                                layer_cache,
                                layer,
                                index,
                                encoder,
                                &mut owned,
                                la_spec,
                                res_dims,
                                batch,
                                hidden,
                                eps,
                                current,
                                other,
                                captures,
                            )?,
                        _ => {
                            return Err(InferError::Config(
                                "MLP expected (batched resident verify)".to_string(),
                            ));
                        }
                    }
                }
                if let (Some(layer_ids), Some(target_captures)) =
                    (capture_layer_ids, target_captures.as_ref())
                {
                    if let Some(slot) = resident_capture_slot(layer_ids, index) {
                        for row in 0..batch {
                            let source_offset = row
                                .checked_mul(hidden)
                                .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                                .and_then(|value| u64::try_from(value).ok())
                                .ok_or_else(|| {
                                    InferError::Metal(
                                        "hidden capture source offset overflows".to_string(),
                                    )
                                })?;
                            let target_offset = row
                                .checked_mul(target_capture_cols)
                                .and_then(|value| value.checked_add(slot * hidden))
                                .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                                .and_then(|value| u64::try_from(value).ok())
                                .ok_or_else(|| {
                                    InferError::Metal(
                                        "hidden capture target offset overflows".to_string(),
                                    )
                                })?;
                            metal.encode_copy_with_offsets(
                                encoder,
                                other,
                                source_offset,
                                target_captures.tensor().buffer(),
                                target_offset,
                                hidden,
                            )?;
                        }
                    }
                }
                std::mem::swap(&mut current, &mut other);
            }
            metal.encode_rms_norm_rows(
                encoder,
                current,
                &arena.final_norm,
                final_states.tensor().buffer(),
                batch,
                hidden,
                eps,
            )?;
            // Devtools ablation of the head: no token returned (the index scratch
            // is not reinitialized, it would be read as tokens).
            let skip_head = crate::runtime_flags::verify_skip("head");
            let final_indices = if head == ResidentVerifyHead::Argmax && !skip_head {
                let indices = arena.state.scratch().lease(batch, GpuElement::U32)?;
                // lm_head projected once for all rows, argmax per row.
                metal.encode_lm_head_argmax_rows_buffers(
                    encoder,
                    final_states.tensor().buffer(),
                    &arena.lm_head,
                    indices.tensor().buffer(),
                    0,
                    0,
                    batch,
                    hidden,
                )?;
                Some(indices)
            } else if head == ResidentVerifyHead::Argmax {
                None
            } else if let ResidentVerifyHead::Sample {
                temperature,
                top_p,
                top_k,
                seed,
                first_draw,
            } = head
            {
                let indices = arena.state.scratch().lease(batch, GpuElement::U32)?;
                // NOTE: sibling rows of a tree share the state of their
                // depth; the walk visits only one per depth.
                let rng_states = (0..batch)
                    .map(|row| {
                        let depth = match &tree {
                            Some(tree) => tree.depths()[row] as usize,
                            None => row,
                        };
                        crate::sampling::rng_state_for_draw(seed, first_draw + depth)
                    })
                    .collect::<Vec<_>>();
                metal.encode_lm_head_sample_rows_buffers(
                    encoder,
                    final_states.tensor().buffer(),
                    &arena.lm_head,
                    indices.tensor().buffer(),
                    hidden,
                    (temperature, top_p, top_k),
                    &rng_states,
                    self.config.final_logit_softcapping,
                )?;
                Some(indices)
            } else {
                None
            };
            let logits_readback = if head == ResidentVerifyHead::Logits {
                Some(metal.encode_lm_head_logits_rows_readback_buffers(
                    encoder,
                    final_states.tensor().buffer(),
                    &arena.lm_head,
                    batch,
                    hidden,
                )?)
            } else {
                None
            };
            encoder.end_encoding();
            crate::metal_backend::commit_and_wait(command_buffer)?;
            *cache_position += batch;
            let output = crate::metal_backend::read_f32_buffer(
                final_states.tensor().buffer(),
                batch_elements,
            )?;
            let tokens = final_indices
                .as_ref()
                .map(|indices| {
                    crate::metal_backend::read_u32_buffer(indices.tensor().buffer(), batch)?
                        .into_iter()
                        .map(|index| {
                            usize::try_from(index).map_err(|_| {
                                InferError::Metal(format!("verify argmax index too large: {index}"))
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?;
            let logits = logits_readback
                .map(|(buffer, len)| {
                    let values = crate::metal_backend::read_f32_buffer(&buffer, len)?;
                    Tensor::from_vec(vec![batch, len / batch.max(1)], values)
                })
                .transpose()?;
            let target_hidden = target_captures
                .as_ref()
                .map(|captures| {
                    let values = crate::metal_backend::read_f32_buffer(
                        captures.tensor().buffer(),
                        batch * target_capture_cols,
                    )?;
                    Tensor::from_vec(vec![batch, target_capture_cols], values)
                })
                .transpose()?;
            #[cfg(all(test, feature = "devtools"))]
            record_verify(
                base_position,
                token_ids,
                tree.as_deref(),
                &output,
                true,
                head == ResidentVerifyHead::Skip,
            );
            return Ok(Some(ResidentVerifyOutput {
                states: Tensor::from_vec(vec![batch, hidden], output)?,
                tokens,
                logits,
                captures: linear_captures.map(|linear| ResidentVerifyCaptures {
                    base_position,
                    linear: linear.0,
                    _linear_leases: linear.1,
                }),
                target_hidden,
            }));
        }

        let mut token_inputs = Vec::with_capacity(token_ids.len());
        for token_id in token_ids {
            let embed = self.embed_scaled(&[*token_id])?;
            let (_, embed_hidden) = embed.as_matrix()?;
            if embed_hidden != hidden {
                return Err(InferError::Dimension(format!(
                    "embedding hidden={embed_hidden}, expected {hidden}"
                )));
            }
            let input = arena.state.persistent(hidden, GpuElement::F32)?;
            arena.state.upload(&input, embed.data())?;
            token_inputs.push(input);
        }

        let final_states = arena
            .state
            .scratch()
            .lease(token_ids.len() * hidden, GpuElement::F32)?;
        let target_capture_cols = capture_layer_ids
            .map(|layer_ids| layer_ids.len().saturating_mul(hidden))
            .unwrap_or(0);
        let target_captures = if target_capture_cols > 0 {
            let capture_elements = token_ids
                .len()
                .checked_mul(target_capture_cols)
                .ok_or_else(|| {
                    InferError::Dimension("resident hidden capture overflows".to_string())
                })?;
            Some(
                arena
                    .state
                    .scratch()
                    .lease(capture_elements, GpuElement::F32)?,
            )
        } else {
            None
        };
        let final_normed = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let mut owned: Vec<metal::Buffer> = Vec::new();

        for (token_pos, input) in token_inputs.iter().enumerate() {
            let mut current = input.buffer();
            let mut other = arena.hidden_b.buffer();
            let position = rope_position + token_pos;
            for (index, layer) in self.layers.iter().enumerate() {
                let layer_cache = &mut layers[index];
                if self.plan.layers[index].resident_full {
                    let dims = self.plan.layers[index]
                        .resident
                        .resident_windowed_full_attn_layer_dims(hidden, position, eps, theta)?;
                    if crate::runtime_flags::verify_skip("full_layer") {
                        metal.encode_copy_with_offsets(encoder, current, 0, other, 0, hidden)?;
                    } else {
                        self.encode_resident_full_layer(
                            metal,
                            arena,
                            layer_cache,
                            layer,
                            index,
                            encoder,
                            &mut owned,
                            dims,
                            current,
                            other,
                        )?;
                    }
                } else {
                    let Some((la_spec, key_dim, value_dim, conv_dim)) = linear_dims else {
                        return Err(InferError::Config(
                            "resident linear-attn dims missing".to_string(),
                        ));
                    };
                    let res_dims = LinearAttnResidentDims {
                        in_dim: hidden,
                        conv_dim,
                        value_dim,
                        key_dim,
                    };
                    self.encode_resident_linear_layer(
                        metal,
                        arena,
                        layer_cache,
                        layer,
                        index,
                        encoder,
                        &mut owned,
                        la_spec,
                        res_dims,
                        hidden,
                        eps,
                        current,
                        other,
                    )?;
                }
                if let (Some(layer_ids), Some(target_captures)) =
                    (capture_layer_ids, target_captures.as_ref())
                {
                    if let Some(slot) = resident_capture_slot(layer_ids, index) {
                        let target_offset = token_pos
                            .checked_mul(target_capture_cols)
                            .and_then(|value| value.checked_add(slot * hidden))
                            .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                            .and_then(|value| u64::try_from(value).ok())
                            .ok_or_else(|| {
                                InferError::Metal(
                                    "hidden capture target offset overflows".to_string(),
                                )
                            })?;
                        metal.encode_copy_with_offsets(
                            encoder,
                            other,
                            0,
                            target_captures.tensor().buffer(),
                            target_offset,
                            hidden,
                        )?;
                    }
                }
                std::mem::swap(&mut current, &mut other);
            }
            metal.encode_rms_norm_rows(
                encoder,
                current,
                &arena.final_norm,
                final_normed.tensor().buffer(),
                1,
                hidden,
                eps,
            )?;
            let final_offset = token_pos
                .checked_mul(hidden)
                .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                .and_then(|value| u64::try_from(value).ok())
                .ok_or_else(|| InferError::Metal("verify final offset overflows".to_string()))?;
            metal.encode_copy_with_offsets(
                encoder,
                final_normed.tensor().buffer(),
                0,
                final_states.tensor().buffer(),
                final_offset,
                hidden,
            )?;
        }
        // Devtools ablation of the head: no token returned (see the row
        // path).
        let skip_head = crate::runtime_flags::verify_skip("head");
        let final_indices = if head == ResidentVerifyHead::Argmax && !skip_head {
            let indices = arena
                .state
                .scratch()
                .lease(token_ids.len(), GpuElement::U32)?;
            for row in 0..token_ids.len() {
                let input_offset = row
                    .checked_mul(hidden)
                    .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        InferError::Metal("verify argmax input offset overflows".to_string())
                    })?;
                let index_offset = row
                    .checked_mul(std::mem::size_of::<u32>())
                    .and_then(|value| u64::try_from(value).ok())
                    .ok_or_else(|| {
                        InferError::Metal("verify argmax index offset overflows".to_string())
                    })?;
                metal.encode_lm_head_argmax_buffers_with_index_offset(
                    encoder,
                    &mut owned,
                    final_states.tensor().buffer(),
                    &arena.lm_head,
                    indices.tensor().buffer(),
                    input_offset,
                    index_offset,
                    hidden,
                )?;
            }
            Some(indices)
        } else {
            None
        };
        encoder.end_encoding();
        crate::metal_backend::commit_and_wait(command_buffer)?;
        #[cfg(all(test, feature = "devtools"))]
        let base_position = *cache_position;
        *cache_position += token_ids.len();
        let output = crate::metal_backend::read_f32_buffer(
            final_states.tensor().buffer(),
            token_ids.len() * hidden,
        )?;
        #[cfg(all(test, feature = "devtools"))]
        record_verify(
            base_position,
            token_ids,
            None,
            &output,
            false,
            head == ResidentVerifyHead::Skip,
        );
        let tokens = final_indices
            .as_ref()
            .map(|indices| {
                crate::metal_backend::read_u32_buffer(indices.tensor().buffer(), token_ids.len())?
                    .into_iter()
                    .map(|index| {
                        usize::try_from(index).map_err(|_| {
                            InferError::Metal(format!("verify argmax index too large: {index}"))
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let target_hidden = target_captures
            .as_ref()
            .map(|captures| {
                let values = crate::metal_backend::read_f32_buffer(
                    captures.tensor().buffer(),
                    token_ids.len() * target_capture_cols,
                )?;
                Tensor::from_vec(vec![token_ids.len(), target_capture_cols], values)
            })
            .transpose()?;
        Ok(Some(ResidentVerifyOutput {
            states: Tensor::from_vec(vec![token_ids.len(), hidden], output)?,
            tokens,
            // NOTE: the sequential path does not return the logits; the caller
            // falls back to the CPU lm_head per row.
            logits: None,
            captures: None,
            target_hidden,
        }))
    }
}
