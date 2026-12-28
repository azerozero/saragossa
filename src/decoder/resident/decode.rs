use super::super::*;
#[cfg(gpu_metal)]
use super::types::*;

#[cfg(all(test, gpu_metal))]
thread_local! {
    // Per thread: parallel tests do not count each other.
    static REFERENCE_PREFILLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// `(tokens, share)`: the pipelined decode sets the duty share once it has
    /// produced `tokens` tokens (a throttle arriving mid-pipeline).
    pub(crate) static PIPELINE_SHARE_DROP: std::cell::Cell<Option<(usize, u8)>> =
        const { std::cell::Cell::new(None) };
    static REFERENCE_INITIAL_PROJECTIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Steps encoded by the full resident decode, without per-op fallback.
    pub(crate) static RESIDENT_DECODE_STEPS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

impl CausalDecoder {
    /// Forward of ONE decode token through the FULL resident path (1c): embed
    /// gather (CPU, input upload) → loop over the 40 layers in **ONE** command buffer →
    /// final_norm → lm_head + GPU argmax → read of **1 `u32`** (the id of the next
    /// token). No readback in the middle; the only remaining CPU round trip is the
    /// irreducible auto-regressive dependency (token embed as input, argmax as
    /// output). Returns the token directly (greedy on-device argmax).
    ///
    /// Preconditions validated upstream ([`Self::supports_resident_full_decode`]) and
    /// arena ready ([`Self::setup_resident_full_decode`]). The per-layer states
    /// (seeded full-attn KV, linear-attn conv/ssm populated at resident prefill)
    /// are reused in place.
    ///
    /// # Errors
    ///
    /// Returns an error if the arena or a resident state is missing, or if a
    /// Metal encoding fails.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn decode_token_resident(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
    ) -> Result<usize> {
        let inflight = self.encode_resident_token::<true>(
            cache,
            ResidentDecodeInput::CpuToken(token_id),
            None,
            None,
            None,
        )?;
        crate::metal_backend::wait_for_completion(&inflight.command_buffer)?;
        let raw = crate::metal_backend::read_u32_buffer(&inflight.index, 1)?
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("resident decode without a token".to_string()))?;
        usize::try_from(raw)
            .map_err(|_| InferError::Metal(format!("resident token out of usize range: {raw}")))
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn decode_token_resident_sampled(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
    ) -> Result<usize> {
        let sample = resident_sample_spec_for_solo(options, sampler)?;
        let inflight = self.encode_resident_token::<true>(
            cache,
            ResidentDecodeInput::CpuToken(token_id),
            None,
            None,
            Some(sample),
        )?;
        crate::metal_backend::wait_for_completion(&inflight.command_buffer)?;
        if let Some(readback) = inflight.logits_readback.as_ref() {
            let logits = crate::metal_backend::read_f32_buffer(
                readback.lease.tensor().buffer(),
                readback.len,
            )?;
            let logits = self.finalize_logits(&Tensor::from_vec(vec![1, readback.len], logits)?)?;
            return sample_token_top_k_top_p(
                logits.as_row()?,
                options.temperature,
                options.top_p,
                options.top_k,
                sampler,
            );
        }
        sampler.advance();
        let raw = crate::metal_backend::read_u32_buffer(&inflight.index, 1)?
            .into_iter()
            .next()
            .ok_or_else(|| InferError::Metal("resident decode without a token".to_string()))?;
        usize::try_from(raw)
            .map_err(|_| InferError::Metal(format!("resident token out of usize range: {raw}")))
    }

    /// Teacher forcing: prefill of `prompt`, then raw GPU logits after
    /// each token of `forced`. Keeps the historical prefill of the oracles;
    /// the KL modes use `resident_reference_start` exclusively.
    /// No resident decode fallback is allowed.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn resident_forced_logits(
        &self,
        prompt: &[usize],
        forced: &[usize],
        kv_bf16: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if !self.supports_resident_full_decode() {
            return Err(InferError::Config(
                "full resident decode unavailable".into(),
            ));
        }
        let (mut cache, _) = self.prefill_cache_state(prompt)?;
        if !self.setup_resident_full_decode(&mut cache, forced.len(), 0, kv_bf16)? {
            return Err(InferError::Config(
                "full resident decode unavailable".into(),
            ));
        }
        forced
            .iter()
            .map(|&token| self.resident_reference_step(&mut cache, token))
            .collect()
    }

    #[cfg(all(test, gpu_metal))]
    pub(crate) fn resident_forced_logits_for_test(
        &self,
        prompt: &[usize],
        forced: &[usize],
        kv_bf16: bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.resident_forced_logits(prompt, forced, kv_bf16)
    }

    /// Returns the last prefill row BEFORE the final norm.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    pub(crate) fn resident_reference_start(
        &self,
        prompt: &[usize],
        steps: usize,
        kv_bf16: bool,
    ) -> Result<(CausalDecoderCache, Tensor)> {
        if !self.supports_resident_full_decode() {
            return Err(InferError::Config(
                "full resident decode unavailable".into(),
            ));
        }
        // Does not consult the prefix cache: its state may come from per-op.
        // `None` means a refusal here, never a fallback authorization.
        let (mut cache, hidden, _) = self
            .prefill_resident_cache_hidden_and_captures(
                prompt,
                &[],
                usize::MAX,
                true,
                crate::runtime_flags::prefill_resident_chunk_tokens(),
            )?
            .ok_or_else(|| InferError::Config("resident prefill unavailable for KL".into()))?;
        #[cfg(test)]
        REFERENCE_PREFILLS.with(|count| count.set(count.get() + 1));
        let state = hidden.into_tensor(self.final_norm.data().len())?;
        if !self.setup_resident_full_decode(&mut cache, steps, 0, kv_bf16)? {
            return Err(InferError::Config(
                "full resident decode unavailable".into(),
            ));
        }
        Ok((cache, state))
    }

    /// Projects the last unnormed prefill row with the resident decode
    /// kernels, including for Flint whose per-op runtime is CPU.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    pub(crate) fn resident_reference_initial_logits(
        &self,
        cache: &CausalDecoderCache,
        hidden_state: &Tensor,
    ) -> Result<Vec<f32>> {
        let metal = self.resident_metal().ok_or_else(|| {
            InferError::Config("initial KL projection without a Metal executor".into())
        })?;
        let arena = cache.resident.as_ref().ok_or_else(|| {
            InferError::Config("initial KL projection without a resident arena".into())
        })?;
        let hidden = self.final_norm.data().len();
        arena
            .state
            .upload(&arena.hidden_a, hidden_state.as_row()?)?;
        let normed = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        metal.encode_rms_norm_rows(
            encoder,
            arena.hidden_a.buffer(),
            &arena.final_norm,
            normed.tensor().buffer(),
            1,
            hidden,
            self.config.rms_eps,
        )?;
        let logits = arena
            .state
            .scratch()
            .lease(metal.linear_weight_out_dim(&arena.lm_head), GpuElement::F32)?;
        let len = metal.encode_lm_head_logits_readback_buffers(
            encoder,
            normed.tensor().buffer(),
            &arena.lm_head,
            hidden,
            logits.tensor().buffer(),
        )?;
        encoder.end_encoding();
        crate::metal_backend::commit_nonblocking(command_buffer)?;
        crate::metal_backend::wait_for_completion(command_buffer)?;
        #[cfg(test)]
        REFERENCE_INITIAL_PROJECTIONS.with(|count| count.set(count.get() + 1));
        let raw = crate::metal_backend::read_f32_buffer(logits.tensor().buffer(), len)?;
        Ok(self.finalize_logits(&Tensor::row(raw)?)?.data().to_vec())
    }

    #[cfg(all(test, gpu_metal, feature = "devtools"))]
    pub(crate) fn resident_reference_counts_for_test(&self) -> (usize, usize) {
        (
            REFERENCE_PREFILLS.with(std::cell::Cell::get),
            REFERENCE_INITIAL_PROJECTIONS.with(std::cell::Cell::get),
        )
    }

    #[cfg(gpu_metal)]
    pub(crate) fn resident_reference_step(
        &self,
        cache: &mut CausalDecoderCache,
        token: usize,
    ) -> Result<Vec<f32>> {
        let spec = ResidentSampleSpec {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            rng_state: 0,
            mode: ResidentSampleMode::Readback,
        };
        let inflight = self.encode_resident_token::<true>(
            cache,
            ResidentDecodeInput::CpuToken(token),
            None,
            None,
            Some(spec),
        )?;
        crate::metal_backend::wait_for_completion(&inflight.command_buffer)?;
        let readback = inflight
            .logits_readback
            .as_ref()
            .ok_or_else(|| InferError::Metal("resident logits missing".into()))?;
        crate::metal_backend::read_f32_buffer(readback.lease.tensor().buffer(), readback.len)
    }

    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn decode_tokens_resident_pipelined(
        &self,
        cache: &mut CausalDecoderCache,
        first_token: usize,
        max_new_tokens: usize,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
    ) -> Result<Option<ResidentPipelineOutput>> {
        if self.qwen_ahead_eligible(cache, options, max_new_tokens) {
            return self
                .decode_qwen_ahead(cache, first_token, max_new_tokens, options)
                .map(Some);
        }
        self.decode_tokens_resident_pipelined_until(
            cache,
            first_token,
            max_new_tokens,
            options,
            sampler,
            |_| false,
        )
    }

    /// [`Self::decode_tokens_resident_pipelined`] interrupted as soon as `until`
    /// (called on the produced tokens, `first_token` first) returns true: no
    /// more steps are queued, the in-flight steps are read and kept (they are
    /// valid AR tokens), then `drained` is true. The last returned token is
    /// then not yet injected into the model.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn decode_tokens_resident_pipelined_until(
        &self,
        cache: &mut CausalDecoderCache,
        first_token: usize,
        max_new_tokens: usize,
        options: &GenerationOptions,
        sampler: &mut DeterministicSampler,
        mut until: impl FnMut(&[usize]) -> bool,
    ) -> Result<Option<ResidentPipelineOutput>> {
        let Some(arena) = cache.resident.as_ref() else {
            return Ok(None);
        };
        if arena.state.gpu_timer().is_some() || arena.index_ring.len() < RESIDENT_PIPELINE_WINDOW {
            return Ok(None);
        }

        let mut generated = Vec::with_capacity(max_new_tokens);
        if options.stop_token_ids.contains(&first_token) {
            return Ok(Some(ResidentPipelineOutput {
                tokens: generated,
                decode: Duration::ZERO,
                decode_tokens: 0,
                drained: false,
            }));
        }
        generated.push(first_token);
        if max_new_tokens == 1 {
            return Ok(Some(ResidentPipelineOutput {
                tokens: generated,
                decode: Duration::ZERO,
                decode_tokens: 0,
                drained: false,
            }));
        }

        let started = Instant::now();
        let mut inflight: std::collections::VecDeque<ResidentDecodeInflight> =
            std::collections::VecDeque::new();
        let mut enqueued = 0_usize;
        let decode_limit = max_new_tokens - 1;
        let mut previous_index: Option<metal::Buffer> = None;
        let mut stopped = false;
        let mut draining = false;
        while generated.len() < max_new_tokens && !stopped {
            let window = resident_pipeline_window(crate::runtime_flags::effective_gpu_share());
            while !draining && enqueued < decode_limit && inflight.len() < window {
                let slot = enqueued % RESIDENT_PIPELINE_WINDOW;
                let output_index = cache
                    .resident
                    .as_ref()
                    .and_then(|arena| arena.index_ring.get(enqueued % RESIDENT_PIPELINE_WINDOW))
                    .ok_or_else(|| InferError::Metal("resident argmax ring missing".to_string()))?
                    .buffer()
                    .clone();
                let input = match previous_index.as_ref() {
                    Some(index) => ResidentDecodeInput::GpuIndex(index),
                    None => ResidentDecodeInput::CpuToken(first_token),
                };
                let sample = if options.temperature > f32::EPSILON {
                    let spec = resident_sample_spec(options, sampler)?;
                    sampler.advance();
                    Some(spec)
                } else {
                    None
                };
                let pipeline_slot = self.config.parallel_moe.then_some(slot);
                let step = self.encode_resident_token::<true>(
                    cache,
                    input,
                    Some(&output_index),
                    pipeline_slot,
                    sample,
                )?;
                previous_index = Some(output_index);
                inflight.push_back(step);
                enqueued += 1;
            }

            let Some(step) = inflight.pop_front() else {
                break;
            };
            crate::metal_backend::wait_for_completion(&step.command_buffer)?;
            #[cfg(test)]
            if let Some((at, share)) = PIPELINE_SHARE_DROP.get() {
                if generated.len() == at {
                    crate::set_gpu_duty_share(share);
                }
            }
            let raw = crate::metal_backend::read_u32_buffer(&step.index, 1)?
                .into_iter()
                .next()
                .ok_or_else(|| InferError::Metal("pipeline decode without a token".to_string()))?;
            let token = usize::try_from(raw).map_err(|_| {
                InferError::Metal(format!("pipeline token out of usize range: {raw}"))
            })?;
            if options.stop_token_ids.contains(&token) {
                stopped = true;
            } else {
                generated.push(token);
                draining = draining || until(&generated);
            }
        }

        for step in inflight {
            crate::metal_backend::wait_for_completion(&step.command_buffer)?;
        }

        Ok(Some(ResidentPipelineOutput {
            drained: draining && !stopped && generated.len() < max_new_tokens,
            tokens: generated,
            decode: started.elapsed(),
            decode_tokens: enqueued,
        }))
    }

    #[cfg(gpu_metal)]
    pub(super) fn encode_resident_token<const SUBMIT: bool>(
        &self,
        cache: &mut CausalDecoderCache,
        input: ResidentDecodeInput<'_>,
        output_index: Option<&metal::BufferRef>,
        pipeline_slot: Option<usize>,
        sample: Option<ResidentSampleSpec>,
    ) -> Result<ResidentDecodeInflight<SUBMIT>> {
        let Some(metal) = self.resident_metal() else {
            return Err(InferError::Metal(
                "resident decode without a Metal executor".to_string(),
            ));
        };
        #[cfg(test)]
        RESIDENT_DECODE_STEPS.with(|steps| steps.set(steps.get() + 1));
        let theta = self.config.rope_theta.ok_or_else(|| {
            InferError::Config("rope_theta missing (resident decode)".to_string())
        })?;
        let eps = self.config.rms_eps;

        let hidden = self.final_norm.data().len();
        let position = cache.current_pos()?;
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
                    InferError::Shape("conv_dim overflows (resident decode)".to_string())
                })?;
            Some((la_spec, key_dim, value_dim, conv_dim))
        } else {
            None
        };

        // Disjoint borrows: the arena (`resident`) vs the per-layer states (`layers`).
        let CausalDecoderCache {
            layers,
            position: cache_position,
            resident,
            ..
        } = cache;
        let arena = resident.as_mut().ok_or_else(|| {
            InferError::Metal("resident arena missing (resident decode)".to_string())
        })?;

        // Per-section instrumentation (slice 3, `SARAGOSSA_RUST_GPU_COUNTERS`):
        // `Some` → forward segmented into 1 command buffer per layer + 1 for lm_head
        // (CPU timed); `None` → single command buffer 1c.4, unchanged. The
        // segmentation changes neither the kernels nor the order nor the persistent GPU
        // state (ping-pong/KV/ssm) → identical numerical result.
        let timer = arena.state.gpu_timer();

        let recording;
        let mut command_buffer = if SUBMIT {
            arena.state.queue().new_command_buffer()
        } else {
            if timer.is_some()
                || sample.is_some()
                || pipeline_slot.is_none()
                || crate::metal_backend::resident_concurrent_enabled()
                || crate::decoder::flags::oracle_dump_logits_topk().is_some()
            {
                return Err(InferError::Metal("invalid deferred Qwen decode".into()));
            }
            recording =
                crate::metal_backend::ops::encode_ahead::checked_command(arena.state.queue())?;
            recording.as_ref()
        };
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let scratch_namespace = match pipeline_slot {
            Some(slot) => pipeline_scratch_namespace(arena.state.scratch_namespace(), slot)?,
            None => arena.state.scratch_namespace(),
        };
        let _namespace_guard = crate::metal_backend::install_scratch_namespace(scratch_namespace);
        let _resident_scratch_guard = pipeline_slot.map(install_pipeline_scratch_slot);
        let deferred_guard = if SUBMIT {
            None
        } else {
            let enc =
                crate::metal_backend::ops::encode_ahead::checked_encoder(command_buffer, None)?;
            Some(crate::metal_backend::EncoderEndGuard::new(enc))
        };
        let mut encoder = match &deferred_guard {
            Some(guard) => guard.encoder(),
            None => new_resident_compute_encoder(command_buffer),
        };
        let mut owned: Vec<metal::Buffer> = Vec::new();

        let (hidden_a, hidden_b) = match pipeline_slot {
            Some(slot) => {
                let (hidden_a, hidden_b) =
                    arena.pipeline_hidden_ring.get(slot).ok_or_else(|| {
                        InferError::Metal(format!("ping-pong pipeline missing for slot {slot}"))
                    })?;
                (hidden_a, hidden_b)
            }
            None => (&arena.hidden_a, &arena.hidden_b),
        };

        match input {
            ResidentDecodeInput::CpuToken(token_id) => {
                // Embed gather (CPU): input upload, NOT a readback.
                let embed = self.embed_scaled(&[token_id])?;
                let (_, embed_hidden) = embed.as_matrix()?;
                if embed_hidden != hidden {
                    return Err(InferError::Dimension(format!(
                        "embedding hidden={embed_hidden}, expected {hidden}"
                    )));
                }
                arena.state.upload(hidden_a, embed.data())?;
            }
            ResidentDecodeInput::GpuIndex(index_buffer) => {
                metal.encode_embedding_from_index_buffers_scaled(
                    encoder,
                    &arena.embed_tokens,
                    index_buffer,
                    hidden_a.buffer(),
                    hidden,
                    self.config.embed_scale.unwrap_or(1.0),
                    self.config.is_qwen && qwen_embed_bf16_enabled(),
                )?;
            }
        }

        let mut current = hidden_a;
        let mut other = hidden_b;
        for (index, layer) in self.layers.iter().enumerate() {
            let layer_cache = &mut layers[index];
            let is_full = self.plan.layers[index].resident_full;
            if is_full {
                let dims = self.plan.layers[index]
                    .resident
                    .resident_windowed_full_attn_layer_dims(hidden, position, eps, theta)?;
                self.encode_resident_full_layer(
                    metal,
                    arena,
                    layer_cache,
                    layer,
                    index,
                    encoder,
                    &mut owned,
                    dims,
                    current.buffer(),
                    other.buffer(),
                )?;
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
                    current.buffer(),
                    other.buffer(),
                )?;
            }
            std::mem::swap(&mut current, &mut other);

            // Per-section segmentation: 1 command buffer per layer, CPU timed
            // via the wait (the GPU only executes at commit). Restarts on a fresh CB.
            if let Some(timer) = timer {
                encoder.end_encoding();
                let started = Instant::now();
                crate::metal_backend::commit_and_wait(command_buffer)?;
                let elapsed = started.elapsed().as_nanos();
                // NOTE: under the MTP tour trace, pure GPU time to compare with the D2 cycle.
                #[cfg(feature = "devtools")]
                let elapsed = if crate::runtime_flags::mtp_tour_trace_enabled() {
                    u128::from(crate::metal_backend::command_buffer_gpu_ns(command_buffer))
                } else {
                    elapsed
                };
                timer.record_layer(is_full, elapsed);
                command_buffer = arena.state.queue().new_command_buffer();
                encoder = new_resident_compute_encoder(command_buffer);
            }
        }

        // final_norm (scratch) → lm_head + argmax/sampler GPU → 1 u32.
        let final_normed = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        metal.encode_rms_norm_rows(
            encoder,
            current.buffer(),
            &arena.final_norm,
            final_normed.tensor().buffer(),
            1,
            hidden,
            eps,
        )?;
        let output = output_index.unwrap_or_else(|| arena.index.buffer());
        let mut logits_readback = None;
        if let Some(sample) = sample {
            match sample.mode {
                ResidentSampleMode::OnDevice if sample.top_k == 0 => {
                    metal.encode_lm_head_sample_gumbel_buffers(
                        encoder,
                        final_normed.tensor().buffer(),
                        &arena.lm_head,
                        output,
                        hidden,
                        sample.temperature,
                        sample.rng_state,
                        self.config.final_logit_softcapping,
                    )?;
                }
                ResidentSampleMode::OnDevice => {
                    metal.encode_lm_head_sample_topk_topp_buffers(
                        encoder,
                        &mut owned,
                        final_normed.tensor().buffer(),
                        &arena.lm_head,
                        output,
                        hidden,
                        sample.temperature,
                        sample.top_p,
                        sample.top_k,
                        sample.rng_state,
                        self.config.final_logit_softcapping,
                    )?;
                }
                ResidentSampleMode::Readback => {
                    // The lease is returned after wait + CPU read, never while
                    // a command buffer may still write its logits.
                    let lease = arena
                        .state
                        .scratch()
                        .lease(metal.linear_weight_out_dim(&arena.lm_head), GpuElement::F32)?;
                    let len = metal.encode_lm_head_logits_readback_buffers(
                        encoder,
                        final_normed.tensor().buffer(),
                        &arena.lm_head,
                        hidden,
                        lease.tensor().buffer(),
                    )?;
                    logits_readback = Some(ResidentLogitsReadback { lease, len });
                }
            }
        } else {
            metal.encode_lm_head_argmax_buffers(
                encoder,
                &mut owned,
                final_normed.tensor().buffer(),
                &arena.lm_head,
                output,
                hidden,
            )?;
        }
        // lm_head section (instrumented) or single commit of the token (1c.4 path).
        let lmhead_started = timer.map(|_| Instant::now());
        if let Some(guard) = deferred_guard {
            guard.end();
        } else {
            encoder.end_encoding();
            crate::metal_backend::commit_nonblocking(command_buffer)?;
        }
        if let (Some(timer), Some(started)) = (timer, lmhead_started) {
            timer.record_lmhead(started.elapsed().as_nanos());
        }
        // C1B diagnostic (non-prod, gated by `SARAGOSSA_RUST_ORACLE_DUMP_LOGITS`): rereads
        // the post-`final_norm` state of the current token and recomputes the full logits
        // (lm_head), to dump the top-k and measure the top1-top2 margin (bf16
        // near-tie vs degradation). No effect on the trajectory: the emitted token remains
        // the on-device argmax already encoded; this path is non-pipelined (see the guard
        // of the greedy loop) so the GPU completion forced here is safe.
        if let Some(k) = crate::decoder::flags::oracle_dump_logits_topk() {
            crate::metal_backend::wait_for_completion(command_buffer)?;
            let normed =
                crate::metal_backend::read_f32_buffer(final_normed.tensor().buffer(), hidden)?;
            let state = Tensor::from_vec(vec![1, hidden], normed)?;
            let logits = self.logits_from_final_state(&state)?;
            let row = logits.as_row()?;
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                row[b]
                    .partial_cmp(&row[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let top = order
                .iter()
                .take(k)
                .map(|&i| format!("{i}:{:.6}", row[i]))
                .collect::<Vec<_>>()
                .join(" ");
            stderrln!("oracle_logit_topk pos={position} {top}");
        }
        drop(final_normed);
        if SUBMIT {
            *cache_position += 1;
        }
        Ok(ResidentDecodeInflight {
            command_buffer: command_buffer.to_owned(),
            index: output_index
                .map(|buffer| buffer.to_owned())
                .unwrap_or_else(|| arena.index.buffer().clone()),
            logits_readback,
            _owned: owned,
        })
    }

    /// Decodes ONE resident step from an input EMBEDDING (TTS talker/cp): the
    /// layer loop runs in **ONE** command buffer, then depending on `head`:
    /// `None` rereads the post-norm `final_state`; `Greedy` projects the head and rereads
    /// the argmax; `Logits` rereads only the logits for CPU sampling;
    /// `StateLogits` also rereads the state needed by the talker code predictor.
    /// Every projection is encoded before synchronization. Reuses the KV seeded by
    /// [`Self::setup_resident_full_decode`].
    ///
    /// Returns `Ok(None)` if the Metal executor or the resident arena is missing
    /// (the caller falls back to per-op).
    ///
    /// # Errors
    ///
    /// Returns an error if the embedding does not have shape `[1, hidden]`, if a resident
    /// state is missing or if a Metal encoding fails.
    #[cfg(gpu_metal)]
    pub(in crate::decoder) fn next_resident_embedding_step(
        &self,
        cache: &mut CausalDecoderCache,
        embedding: &Tensor,
        head: Option<ResidentEmbeddingHead<'_>>,
    ) -> Result<Option<ResidentEmbeddingOut>> {
        let Some(metal) = self.forward_runtime().metal_executor() else {
            return Ok(None);
        };
        let hidden = self.final_norm.data().len();
        let (rows, embed_hidden) = embedding.as_matrix()?;
        if rows != 1 || embed_hidden != hidden {
            return Err(InferError::Dimension(format!(
                "resident embedding decode expected [1, {hidden}], got {:?}",
                embedding.shape()
            )));
        }
        let theta = self.config.rope_theta.ok_or_else(|| {
            InferError::Config("rope_theta missing (resident embedding decode)".to_string())
        })?;
        let eps = self.config.rms_eps;
        let position = cache.current_pos()?;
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
                    InferError::Shape("conv_dim overflows (resident embedding decode)".to_string())
                })?;
            Some((la_spec, key_dim, value_dim, conv_dim))
        } else {
            None
        };

        let CausalDecoderCache {
            layers,
            position: cache_position,
            resident,
            ..
        } = cache;
        let Some(arena) = resident.as_mut() else {
            return Ok(None);
        };

        // Embedding provided → input upload (NOT a readback).
        arena.state.upload(&arena.hidden_a, embedding.as_row()?)?;

        let command_buffer = arena.state.queue().new_command_buffer();
        let _barrier_guard = crate::metal_backend::resident_concurrent_enabled()
            .then(crate::metal_backend::install_dispatch_barrier_scope);
        let _namespace_guard =
            crate::metal_backend::install_scratch_namespace(arena.state.scratch_namespace());
        let encoder = new_resident_compute_encoder(command_buffer);
        let mut owned: Vec<metal::Buffer> = Vec::new();

        let mut current = &arena.hidden_a;
        let mut other = &arena.hidden_b;
        for (index, layer) in self.layers.iter().enumerate() {
            let layer_cache = &mut layers[index];
            if self.plan.layers[index].resident_full {
                let dims = self.plan.layers[index]
                    .resident
                    .resident_windowed_full_attn_layer_dims(hidden, position, eps, theta)?;
                #[cfg(feature = "tts")]
                let fused = match arena.tts_fused_qkv.as_ref().and_then(|qkv| qkv.get(index)) {
                    Some(qkv_proj) => self.encode_tts_cp_fused_layer(
                        metal,
                        arena,
                        layer_cache,
                        index,
                        qkv_proj,
                        encoder,
                        &mut owned,
                        dims,
                        current.buffer(),
                        other.buffer(),
                    )?,
                    None => false,
                };
                #[cfg(not(feature = "tts"))]
                let fused = false;
                #[cfg(all(test, feature = "tts"))]
                if fused {
                    crate::runtime_flags::TTS_FUSED_LAYER_ENCODES
                        .with(|count| count.set(count.get() + 1));
                }
                if !fused {
                    self.encode_resident_full_layer(
                        metal,
                        arena,
                        layer_cache,
                        layer,
                        index,
                        encoder,
                        &mut owned,
                        dims,
                        current.buffer(),
                        other.buffer(),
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
                    current.buffer(),
                    other.buffer(),
                )?;
            }
            std::mem::swap(&mut current, &mut other);
        }

        let final_normed = arena.state.scratch().lease(hidden, GpuElement::F32)?;
        metal.encode_rms_norm_rows(
            encoder,
            current.buffer(),
            &arena.final_norm,
            final_normed.tensor().buffer(),
            1,
            hidden,
            eps,
        )?;
        let keep_state = matches!(head, Some(ResidentEmbeddingHead::StateLogits(_)));
        match head {
            None => {
                encoder.end_encoding();
                crate::metal_backend::commit_and_wait(command_buffer)?;
                let state =
                    crate::metal_backend::read_f32_buffer(final_normed.tensor().buffer(), hidden)?;
                drop(final_normed);
                *cache_position += 1;
                Ok(Some(ResidentEmbeddingOut::State(Tensor::row(state)?)))
            }
            Some(ResidentEmbeddingHead::Greedy(head)) => {
                // Head provided: matmul + on-device greedy argmax in the SAME command
                // buffer → readback of 1 u32 (no cp_state reread + CPU head matmul).
                let token_index = arena.state.scratch().lease(1, GpuElement::U32)?;
                metal.encode_lm_head_argmax_buffers(
                    encoder,
                    &mut owned,
                    final_normed.tensor().buffer(),
                    head,
                    token_index.tensor().buffer(),
                    hidden,
                )?;
                encoder.end_encoding();
                crate::metal_backend::commit_and_wait(command_buffer)?;
                let raw = crate::metal_backend::read_u32_buffer(token_index.tensor().buffer(), 1)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| InferError::Metal("resident cp token missing".to_string()))?;
                drop(token_index);
                drop(final_normed);
                *cache_position += 1;
                let token = usize::try_from(raw).map_err(|_| {
                    InferError::Metal(format!("resident cp token out of usize range: {raw}"))
                })?;
                Ok(Some(ResidentEmbeddingOut::Token(token)))
            }
            Some(
                ResidentEmbeddingHead::Logits(head) | ResidentEmbeddingHead::StateLogits(head),
            ) => {
                let vocab = metal.linear_weight_out_dim(head);
                let logits = arena.state.scratch().lease(vocab, GpuElement::F32)?;
                metal.encode_lm_head_logits_readback_buffers(
                    encoder,
                    final_normed.tensor().buffer(),
                    head,
                    hidden,
                    logits.tensor().buffer(),
                )?;
                encoder.end_encoding();
                crate::metal_backend::commit_and_wait(command_buffer)?;
                let logits = Tensor::row(crate::metal_backend::read_f32_buffer(
                    logits.tensor().buffer(),
                    vocab,
                )?)?;
                *cache_position += 1;
                if keep_state {
                    // The talker also provides the state that bootstraps the code predictor.
                    let state = Tensor::row(crate::metal_backend::read_f32_buffer(
                        final_normed.tensor().buffer(),
                        hidden,
                    )?)?;
                    Ok(Some(ResidentEmbeddingOut::StateLogits(state, logits)))
                } else {
                    Ok(Some(ResidentEmbeddingOut::Logits(logits)))
                }
            }
        }
    }

    /// Dispatch of a per-op decode step (which itself takes the resident
    /// full-attn 1b path if `cache.full` is present). The FULL resident path (1c)
    /// is dispatched separately in the generation loop (returns the token).
    /// Outside metal, the inner guard is false and we fall back to per-op cache.
    ///
    /// # Errors
    ///
    /// Propagates the forward errors.
    pub(in crate::decoder) fn next_decode_state(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
    ) -> Result<Tensor> {
        #[cfg(gpu_metal)]
        if let Some(output) = self.next_final_states_resident_verify(
            cache,
            &[token_id],
            crate::decoder::ResidentVerifyHead::Skip,
            false,
            None,
            None,
        )? {
            return Tensor::row(output.states.row_slice(0)?.to_vec());
        }
        self.next_final_state_cached(cache, token_id)
    }
}

#[cfg(gpu_metal)]
fn pipeline_scratch_namespace(base: u64, slot: usize) -> Result<u64> {
    const TAG: u64 = 1_u64 << 63;
    const SLOT_BITS: u32 = 8;
    let slot = u64::try_from(slot + 1)
        .map_err(|_| InferError::Metal("slot pipeline out of u64 range".to_string()))?;
    if slot >= (1_u64 << SLOT_BITS) || base > ((TAG - 1) >> SLOT_BITS) {
        return Err(InferError::Metal(
            "namespace scratch pipeline out of range".to_string(),
        ));
    }
    Ok(TAG | (base << SLOT_BITS) | slot)
}

#[cfg(gpu_metal)]
pub(in crate::decoder) fn resident_sample_spec(
    options: &GenerationOptions,
    sampler: &DeterministicSampler,
) -> Result<ResidentSampleSpec> {
    if options.temperature <= f32::EPSILON {
        return Err(InferError::Config(
            "resident sampling called in greedy".to_string(),
        ));
    }
    if !resident_sampling_on_device(options) {
        return Err(InferError::Config(format!(
            "resident sampling top_k={} invalid (max={})",
            options.top_k,
            crate::metal_backend::MAX_SAMPLER_TOP_K
        )));
    }
    Ok(ResidentSampleSpec {
        temperature: options.temperature,
        top_p: options.top_p,
        top_k: options.top_k,
        rng_state: sampler.state(),
        mode: ResidentSampleMode::OnDevice,
    })
}

#[cfg(gpu_metal)]
pub(in crate::decoder) fn resident_sampling_on_device(options: &GenerationOptions) -> bool {
    if !resident_sampling_params_valid(options) || !crate::decoder::flags::gpu_sampler_enabled() {
        return false;
    }
    (options.top_k == 0 && options.top_p >= 1.0)
        || (options.top_k > 0 && options.top_k <= crate::metal_backend::MAX_SAMPLER_TOP_K)
}

#[cfg(gpu_metal)]
pub(in crate::decoder) fn resident_sampling_supported(options: &GenerationOptions) -> bool {
    resident_sampling_params_valid(options) && crate::decoder::flags::gpu_sampler_enabled()
}

#[cfg(gpu_metal)]
fn resident_sampling_params_valid(options: &GenerationOptions) -> bool {
    options.temperature > f32::EPSILON
        && options.temperature.is_finite()
        && options.top_p.is_finite()
        && options.top_p > 0.0
        && options.top_p <= 1.0
}

#[cfg(gpu_metal)]
fn resident_sample_spec_for_solo(
    options: &GenerationOptions,
    sampler: &DeterministicSampler,
) -> Result<ResidentSampleSpec> {
    if resident_sampling_on_device(options) {
        return resident_sample_spec(options, sampler);
    }
    if !resident_sampling_supported(options) {
        return Err(InferError::Config(
            "resident sampling invalid parameters".to_string(),
        ));
    }
    Ok(ResidentSampleSpec {
        temperature: options.temperature,
        top_p: options.top_p,
        top_k: options.top_k,
        rng_state: sampler.state(),
        mode: ResidentSampleMode::Readback,
    })
}
