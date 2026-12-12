//! Light-batch generation: M concurrent LLM streams of ONE conversation (E2.1).
//!
//! **Time-slicing** baseline: the streams are decoded alternately token by token
//! with the existing single-stream kernels. Each stream owns its own
//! [`CausalDecoderCache`] (per-layer KV + conv/ssm state + resident arena) and
//! its own [`DeterministicSampler`]. No state is shared between streams apart
//! from the weights (read-only), so each stream is **byte-identical** to the same
//! stream decoded alone (same kernels, same state, same per-stream order).
//!
//! The stream slot namespaces the label-keyed scratch of the shared executor
//! (E2.0): two resident arenas encoded on the same thread never alias,
//! even when their command buffers are one day in flight together.

use super::*;

/// Accumulator of the expert disjunction at M=2
/// (`SARAGOSSA_RUST_LIGHTBATCH_EXPERT_STATS=1`): for each (MoE layer, duo step),
/// n(2) = number of DISTINCT experts in the union of the top-k of the 2 streams
/// (top_k ≤ n(2) ≤ 2·top_k). This is THE figure for the ceiling of the batched MoE gain:
/// ideal deduplicated routed traffic = n(2)/(2·top_k) of the current per-stream traffic.
#[cfg(gpu_metal)]
#[derive(Default)]
struct ExpertStats {
    steps: u64,
    samples: u64,
    sum_distinct: u64,
    top_k: usize,
    /// `histogram[n]` = occurrences de n experts distincts (0 ≤ n ≤ 2·top_k).
    histogram: Vec<u64>,
    /// `(sum, count)` per MoE layer index (encoding order of the duo step).
    per_layer: Vec<(u64, u64)>,
}

#[cfg(gpu_metal)]
fn expert_stats() -> &'static Mutex<ExpertStats> {
    static STATS: OnceLock<Mutex<ExpertStats>> = OnceLock::new();
    STATS.get_or_init(|| Mutex::new(ExpertStats::default()))
}

#[cfg(gpu_metal)]
fn reset_expert_stats() {
    if let Ok(mut stats) = expert_stats().lock() {
        *stats = ExpertStats::default();
    }
}

/// Records the index pairs of a duo step (one entry per MoE layer).
/// Pure diagnostic: any read error is ignored (never affects
/// generation).
#[cfg(gpu_metal)]
pub(super) fn record_expert_stats(pairs: &[([metal::Buffer; 2], usize)]) {
    let Ok(mut stats) = expert_stats().lock() else {
        return;
    };
    stats.steps += 1;
    for (layer, ([first, second], top_k)) in pairs.iter().enumerate() {
        let (Ok(indices_a), Ok(indices_b)) = (
            crate::metal_backend::read_u32_buffer(first, *top_k),
            crate::metal_backend::read_u32_buffer(second, *top_k),
        ) else {
            continue;
        };
        let mut distinct: Vec<u32> = indices_a;
        for index in indices_b {
            if !distinct.contains(&index) {
                distinct.push(index);
            }
        }
        let n = distinct.len();
        stats.samples += 1;
        stats.sum_distinct += n as u64;
        stats.top_k = stats.top_k.max(*top_k);
        if stats.histogram.len() < 2 * *top_k + 1 {
            stats.histogram.resize(2 * *top_k + 1, 0);
        }
        if let Some(bucket) = stats.histogram.get_mut(n) {
            *bucket += 1;
        }
        if stats.per_layer.len() <= layer {
            stats.per_layer.resize(layer + 1, (0, 0));
        }
        stats.per_layer[layer].0 += n as u64;
        stats.per_layer[layer].1 += 1;
    }
}

/// Prints the summary of the run's expert disjunction (then resets it).
#[cfg(gpu_metal)]
fn report_expert_stats() {
    let Ok(stats) = expert_stats().lock() else {
        return;
    };
    if stats.samples == 0 {
        eprintln!(
            "lightbatch expert_stats: no samples (MoE duo step not exercised — \
             check SARAGOSSA_RUST_LIGHTBATCH_MOE2 and duo mode)"
        );
        return;
    }
    let mean = stats.sum_distinct as f64 / stats.samples as f64;
    let top_k = stats.top_k as f64;
    eprintln!(
        "lightbatch expert_stats: steps={} moe_layers={} top_k={} n2_mean={:.2} \
         (distinct/layer, bounds [{}..{}]) overlap_mean={:.2} \
         ideal_dedup_routed_traffic={:.3}x (vs 2x current per-stream)",
        stats.steps,
        stats.per_layer.len(),
        stats.top_k,
        mean,
        stats.top_k,
        2 * stats.top_k,
        2.0 * top_k - mean,
        mean / (2.0 * top_k),
    );
    let histogram = stats
        .histogram
        .iter()
        .enumerate()
        .skip(stats.top_k)
        .map(|(n, count)| format!("{n}:{count}"))
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!("lightbatch expert_stats n2 histogram: {histogram}");
    let per_layer = stats
        .per_layer
        .iter()
        .enumerate()
        .map(|(layer, (sum, count))| {
            let layer_mean = if *count > 0 {
                *sum as f64 / *count as f64
            } else {
                0.0
            };
            format!("L{layer}={layer_mean:.1}")
        })
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!("lightbatch expert_stats per layer: {per_layer}");
}

/// Profile of a light-batch run: one sample per encoded decode step.
#[derive(Clone, Debug, Default)]
pub(crate) struct LightBatchProfile {
    /// `(active width, duration)` of each step: a step shared by N streams is
    /// timed once with its width N.
    pub(crate) steps: Vec<(usize, Duration)>,
    /// Steps encoded by the dense multi-stream path (N ≥ 2 in one command buffer).
    pub(crate) multi_steps: usize,
}

/// Progress of ONE light-batch stream (time-slicing bookkeeping).
///
/// Reproduces EXACTLY the semantics of the solo loop
/// (`generate_greedy_timed_with_options`): push of the current token if not a stop,
/// then decode of the next one while `step + 1 < max_new_tokens`.
struct LightBatchStream {
    /// Stream index (0 = main stream, E2.5 convention).
    index: usize,
    /// Generation budget OWN to the stream (the streams of a batch can
    /// ask for different lengths).
    max_new: usize,
    cache: CausalDecoderCache,
    sampler: DeterministicSampler,
    /// Next input token (already sampled, not yet pushed).
    token: usize,
    generated: Vec<usize>,
    step: usize,
    done: bool,
    use_resident_full: bool,
    prefill: Duration,
    decode: Duration,
    decode_tokens: usize,
}

impl CausalDecoder {
    /// Generates M streams alternately token by token (light-batch, E2.1 baseline).
    ///
    /// Each prompt is prefilled sequentially, then the live streams are
    /// decoded one token each per round (time-slicing). Decode goes through the
    /// full resident path (1c) when the model supports it (scratch slot
    /// per stream), otherwise through per-op, like the solo loop. Outputs are
    /// returned in prompt order, with per-stream timings.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompts` is empty, if a prompt is empty or if a
    /// forward fails.
    pub fn generate_greedy_lightbatch_with_options(
        &self,
        prompts: &[Vec<usize>],
        max_new_tokens: usize,
        options: &GenerationOptions,
    ) -> Result<Vec<GenerationOutput>> {
        if max_new_tokens == 0 {
            return Ok(prompts
                .iter()
                .map(|_| GenerationOutput {
                    tokens: Vec::new(),
                    timings: GenerationTimings::default(),
                })
                .collect());
        }
        let maxes = vec![max_new_tokens; prompts.len()];
        self.generate_greedy_lightbatch_streaming_with_options(prompts, &maxes, options, |_, _| {})
    }

    /// Streaming variant of light-batch (E2.5): `on_token(stream, token)` is
    /// called for EVERY emitted token, in the emission order of each stream;
    /// stream 0 (main, priority) can be consumed incrementally
    /// while the background stream advances. `max_new_tokens` is PER STREAM
    /// (each stream follows the solo semantics with ITS budget). The priority of the
    /// main stream is set via `SARAGOSSA_RUST_LIGHTBATCH_BG_STRIDE` (background stream
    /// decoded 1 step in N, default 1).
    ///
    /// # Errors
    ///
    /// Returns an error if `prompts` is empty, if the lengths of `prompts` /
    /// `max_new_tokens` differ, if a budget is zero, or if a forward
    /// fails.
    pub fn generate_greedy_lightbatch_streaming_with_options(
        &self,
        prompts: &[Vec<usize>],
        max_new_tokens: &[usize],
        options: &GenerationOptions,
        mut on_token: impl FnMut(usize, usize),
    ) -> Result<Vec<GenerationOutput>> {
        // Historical public signature kept: per-stream stopping goes through
        // `generate_greedy_lightbatch_streaming_counted`.
        self.generate_greedy_lightbatch_streaming_counted(
            prompts,
            max_new_tokens,
            options,
            |stream, token| {
                on_token(stream, token);
                true
            },
        )
        .map(|(outputs, _)| outputs)
    }

    /// [`Self::generate_greedy_lightbatch_streaming_with_options`] whose
    /// callback can stop a single stream (`false`, after this token) and which also returns
    /// the number of dense multi-stream steps encoded (N ≥ 2 streams in one
    /// command buffer): 0 means the batch stayed in time-slicing.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::generate_greedy_lightbatch_streaming_with_options`].
    pub fn generate_greedy_lightbatch_streaming_counted(
        &self,
        prompts: &[Vec<usize>],
        max_new_tokens: &[usize],
        options: &GenerationOptions,
        on_token: impl FnMut(usize, usize) -> bool,
    ) -> Result<(Vec<GenerationOutput>, usize)> {
        #[cfg(gpu_metal)]
        let (stride, multi) = (
            lightbatch_background_stride(),
            lightbatch_multi_dense_enabled(),
        );
        #[cfg(not(gpu_metal))]
        let (stride, multi) = (1, false);
        let mut profile = LightBatchProfile::default();
        let outputs = self.lightbatch_generate(
            prompts,
            max_new_tokens,
            options,
            stride,
            multi,
            &mut profile,
            on_token,
        )?;
        Ok((outputs, profile.multi_steps))
    }

    /// Can the model serve a batch through the dense multi-stream step? Flag
    /// `SARAGOSSA_RUST_LIGHTBATCH_MULTI` active, full resident decode and
    /// eligible layer structure. The arena-dependent part stays
    /// checked per batch: if it fails, the batch falls back to time-slicing,
    /// correct but without gain.
    pub fn lightbatch_multi_dense_ready(&self) -> bool {
        #[cfg(gpu_metal)]
        {
            lightbatch_multi_dense_enabled()
                && decode_resident_full_enabled()
                && self.supports_resident_full_decode()
                && self.multi_dense_layers_eligible()
        }
        #[cfg(not(gpu_metal))]
        {
            false
        }
    }

    /// Profiled greedy light-batch (measurement harness): always tries the dense
    /// multi-stream step and returns, with the outputs, the duration and width of
    /// each encoded step. The background stream stride is the production one.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::generate_greedy_lightbatch_streaming_with_options`].
    #[cfg(any(feature = "devtools", test))]
    pub(crate) fn generate_greedy_lightbatch_profiled(
        &self,
        prompts: &[Vec<usize>],
        max_new_tokens: &[usize],
        options: &GenerationOptions,
    ) -> Result<(Vec<GenerationOutput>, LightBatchProfile)> {
        #[cfg(gpu_metal)]
        let stride = lightbatch_background_stride();
        #[cfg(not(gpu_metal))]
        let stride = 1;
        let mut profile = LightBatchProfile::default();
        let outputs = self.lightbatch_generate(
            prompts,
            max_new_tokens,
            options,
            stride,
            true,
            &mut profile,
            |_, _| true,
        )?;
        Ok((outputs, profile))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "light-batch loop: prompts, budgets, options, policy and profile"
    )]
    fn lightbatch_generate(
        &self,
        prompts: &[Vec<usize>],
        max_new_tokens: &[usize],
        options: &GenerationOptions,
        stride: u64,
        multi: bool,
        profile: &mut LightBatchProfile,
        mut on_token: impl FnMut(usize, usize) -> bool,
    ) -> Result<Vec<GenerationOutput>> {
        if prompts.is_empty() {
            return Err(InferError::Dimension(
                "light-batch without a prompt".to_string(),
            ));
        }
        // A constraint carries a single automaton state, which the streams would
        // share, and the resident decode does not mask the logits: the
        // solo serves it without resident, light-batch refuses it.
        if options.token_constraint.is_some() {
            return Err(InferError::Config(
                "light-batch: guided generation (token_constraint) not supported".to_string(),
            ));
        }
        if prompts.len() != max_new_tokens.len() {
            return Err(InferError::Dimension(format!(
                "light-batch: {} prompts for {} budgets",
                prompts.len(),
                max_new_tokens.len()
            )));
        }
        if max_new_tokens.contains(&0) {
            return Err(InferError::Dimension(
                "light-batch: zero generation budget".to_string(),
            ));
        }
        let mut streams = Vec::with_capacity(prompts.len());
        for (slot, (prompt, max_new)) in prompts.iter().zip(max_new_tokens).enumerate() {
            streams.push(self.prefill_lightbatch_stream(prompt, *max_new, options, slot)?);
        }
        // qmm2 duo step (E2.2): M=2 and supported model → 2 streams in ONE command
        // buffer, batched dense projections; greedy (argmax) or sampled
        // (E2.4, GPU sampler with rng PER STREAM; `use_resident_full` already
        // guarantees greedy OR resident_sampling). Otherwise time-slicing E2.1.
        #[cfg(gpu_metal)]
        let duo_ok = streams.len() == 2
            && lightbatch_qmm2_enabled()
            && (options.temperature <= f32::EPSILON
                || super::resident::resident_sampling_on_device(options))
            && streams.iter().all(|stream| {
                stream.use_resident_full && self.supports_resident_duo(&stream.cache)
            });
        // Dense multi-stream step: N ≥ 2 hybrid dense streams in greedy, each
        // on its full resident arena. Otherwise time-slicing E2.1.
        #[cfg(gpu_metal)]
        let multi_ok = multi
            && !duo_ok
            && streams.len() >= 2
            && options.temperature <= f32::EPSILON
            && streams.iter().all(|stream| {
                stream.use_resident_full && self.supports_resident_multi_dense(&stream.cache)
            });
        #[cfg(not(gpu_metal))]
        let _ = multi;
        #[cfg(gpu_metal)]
        if trace_lightbatch_enabled() {
            eprintln!(
                "lightbatch: mode={} (flux={})",
                if duo_ok {
                    "duo-qmm2"
                } else if multi_ok {
                    "multi-dense"
                } else {
                    "time-slicing"
                },
                streams.len()
            );
        }
        #[cfg(gpu_metal)]
        if lightbatch_expert_stats_enabled() {
            reset_expert_stats();
        }
        let mut round: u64 = 0;
        loop {
            let mut advanced = false;
            round = round.wrapping_add(1);
            // Main stream priority (E2.5): background streams (index > 0) only
            // decode one round out of `stride`, unless the main stream is finished.
            let background_turn = stride <= 1 || round.is_multiple_of(stride) || streams[0].done;
            #[cfg(gpu_metal)]
            if multi_ok {
                // Compact row = rank among the live streams of this step;
                // the stream identity stays `stream.index` (callback, outputs).
                let mut live = Vec::with_capacity(streams.len());
                for (row, stream) in streams.iter_mut().enumerate() {
                    if stream.index > 0 && !background_turn {
                        continue;
                    }
                    if self.resolve_lightbatch_push(stream, options, &mut on_token) {
                        live.push(row);
                    }
                }
                match live.as_slice() {
                    [] if streams.iter().all(|stream| stream.done) => break,
                    [] => {}
                    [single] => {
                        self.decode_lightbatch_step(&mut streams[*single], options, profile)?;
                    }
                    _ => self.decode_lightbatch_multi_step(&mut streams, &live, profile)?,
                }
                continue;
            }
            #[cfg(gpu_metal)]
            if duo_ok {
                if !background_turn {
                    let will_decode =
                        self.resolve_lightbatch_push(&mut streams[0], options, &mut on_token);
                    if will_decode {
                        self.decode_lightbatch_step(&mut streams[0], options, profile)?;
                    }
                    continue;
                }
                let will_decode = [
                    self.resolve_lightbatch_push(&mut streams[0], options, &mut on_token),
                    self.resolve_lightbatch_push(&mut streams[1], options, &mut on_token),
                ];
                if will_decode == [true, true] {
                    let decode_started = Instant::now();
                    let (left, right) = streams.split_at_mut(1);
                    let first = &mut left[0];
                    let second = &mut right[0];
                    // Sampled (E2.4): one spec per stream from ITS sampler,
                    // advanced by one notch per token like the solo.
                    let samples = if options.temperature > f32::EPSILON {
                        let specs = [
                            super::resident::resident_sample_spec(options, &first.sampler)?,
                            super::resident::resident_sample_spec(options, &second.sampler)?,
                        ];
                        first.sampler.advance();
                        second.sampler.advance();
                        Some(specs)
                    } else {
                        None
                    };
                    let tokens = self.decode_tokens_resident_duo(
                        &mut first.cache,
                        &mut second.cache,
                        [first.token, second.token],
                        samples,
                    )?;
                    let elapsed = decode_started.elapsed();
                    profile.steps.push((2, elapsed));
                    for (stream, token) in [first, second].into_iter().zip(tokens) {
                        stream.token = token;
                        stream.decode += elapsed;
                        stream.decode_tokens += 1;
                        stream.step += 1;
                    }
                    continue;
                }
                // Batch tail: at most one stream still decodes → solo step.
                for (stream, decode) in streams.iter_mut().zip(will_decode) {
                    if decode {
                        advanced |= self.decode_lightbatch_step(stream, options, profile)?;
                    }
                }
                if !advanced && streams.iter().all(|stream| stream.done) {
                    break;
                }
                continue;
            }
            for stream in &mut streams {
                if stream.index > 0 && !background_turn {
                    continue;
                }
                advanced |=
                    self.advance_lightbatch_stream(stream, options, profile, &mut on_token)?;
            }
            if !advanced && streams.iter().all(|stream| stream.done) {
                break;
            }
        }
        #[cfg(gpu_metal)]
        if lightbatch_expert_stats_enabled() {
            report_expert_stats();
        }
        Ok(streams
            .into_iter()
            .map(|stream| GenerationOutput {
                tokens: stream.generated,
                timings: GenerationTimings {
                    prefill: stream.prefill,
                    decode: stream.decode,
                    decode_tokens: stream.decode_tokens,
                },
            })
            .collect())
    }

    /// Prefills ONE stream and prepares its resident arena (dedicated scratch slot).
    fn prefill_lightbatch_stream(
        &self,
        prompt: &[usize],
        max_new_tokens: usize,
        options: &GenerationOptions,
        slot: usize,
    ) -> Result<LightBatchStream> {
        let prefill_started = Instant::now();
        let (mut cache, final_state) =
            with_prefill_kv_reserve(max_new_tokens, || self.prefill_cache_state(prompt))?;
        // Same predicates as the solo loop: full resident (1c) if supported
        // (greedy or GPU sampler), otherwise resident 1b then per-op.
        #[cfg(gpu_metal)]
        let use_resident_full = {
            let resident_sampling = super::resident::resident_sampling_supported(options);
            let kv_bf16 =
                Self::resident_kv_bf16(options.temperature > f32::EPSILON, cache.position);
            let mut use_resident_full = decode_resident_full_enabled()
                && (options.temperature <= f32::EPSILON || resident_sampling)
                && self.supports_resident_full_decode();
            if use_resident_full {
                use_resident_full = self.setup_resident_full_decode_with_slot(
                    &mut cache,
                    max_new_tokens,
                    0,
                    u64::try_from(slot).unwrap_or(u64::MAX),
                    kv_bf16,
                )?;
            }
            if decode_resident_enabled() && !use_resident_full {
                self.setup_resident_decode(&mut cache, max_new_tokens, kv_bf16)?;
            }
            use_resident_full
        };
        #[cfg(not(gpu_metal))]
        let use_resident_full = {
            let _ = slot;
            false
        };
        let mut sampler = DeterministicSampler::new(options.seed);
        let token = self.sample_token_from_state(&final_state, options, &mut sampler)?;
        Ok(LightBatchStream {
            index: slot,
            max_new: max_new_tokens,
            cache,
            sampler,
            token,
            generated: Vec::with_capacity(max_new_tokens),
            step: 0,
            done: false,
            use_resident_full,
            prefill: prefill_started.elapsed(),
            decode: Duration::ZERO,
            decode_tokens: 0,
        })
    }

    /// Advances ONE stream by one step (push of the current token + decode of the next).
    ///
    /// Returns `true` if a decode was encoded (the stream stays alive).
    fn advance_lightbatch_stream(
        &self,
        stream: &mut LightBatchStream,
        options: &GenerationOptions,
        profile: &mut LightBatchProfile,
        on_token: &mut impl FnMut(usize, usize) -> bool,
    ) -> Result<bool> {
        if !self.resolve_lightbatch_push(stream, options, on_token) {
            return Ok(false);
        }
        self.decode_lightbatch_step(stream, options, profile)
    }

    /// Resolves the round bookkeeping for ONE stream (stop check + push +
    /// streaming emission), without decoding. Returns `true` if the stream must
    /// decode a token this round (semantics strictly identical to the solo
    /// loop, with the stream's OWN budget).
    fn resolve_lightbatch_push(
        &self,
        stream: &mut LightBatchStream,
        options: &GenerationOptions,
        on_token: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        if stream.done {
            return false;
        }
        if options.stop_token_ids.contains(&stream.token) {
            self.finish_lightbatch_stream(stream);
            return false;
        }
        stream.generated.push(stream.token);
        // The consumer stops THIS stream (client gone, text stop): the
        // others continue, the next multi step only counts the live ones.
        if !on_token(stream.index, stream.token) {
            self.finish_lightbatch_stream(stream);
            return false;
        }
        if stream.step + 1 >= stream.max_new {
            self.finish_lightbatch_stream(stream);
            return false;
        }
        true
    }

    /// Marks the stream finished and immediately frees its KV and resident
    /// arena: a finished stream is never decoded again (solo, duo and
    /// multi steps only take live streams, multi the arena of the first
    /// live one) and the output only reads `generated` and the counters. Without
    /// this, the memory of a short stream stays held until the end of the batch.
    fn finish_lightbatch_stream(&self, stream: &mut LightBatchStream) {
        stream.done = true;
        stream.cache = self.empty_cache();
    }

    /// Decodes the next token of ONE stream (solo path) and updates its
    /// counters. Returns `true` (the stream stays alive).
    fn decode_lightbatch_step(
        &self,
        stream: &mut LightBatchStream,
        options: &GenerationOptions,
        profile: &mut LightBatchProfile,
    ) -> Result<bool> {
        let decode_started = Instant::now();
        stream.token = self.decode_lightbatch_token(stream, options)?;
        let elapsed = decode_started.elapsed();
        profile.steps.push((1, elapsed));
        stream.decode += elapsed;
        stream.decode_tokens += 1;
        stream.step += 1;
        Ok(true)
    }

    /// Decodes one token for each of the `live` streams (indices into `streams`, at
    /// least 2) in ONE dense multi-stream step, timed once for all.
    #[cfg(gpu_metal)]
    fn decode_lightbatch_multi_step(
        &self,
        streams: &mut [LightBatchStream],
        live: &[usize],
        profile: &mut LightBatchProfile,
    ) -> Result<()> {
        let decode_started = Instant::now();
        let mut batch: Vec<&mut LightBatchStream> = streams
            .iter_mut()
            .enumerate()
            .filter(|(row, _)| live.contains(row))
            .map(|(_, stream)| stream)
            .collect();
        let tokens: Vec<usize> = batch.iter().map(|stream| stream.token).collect();
        let mut caches: Vec<&mut CausalDecoderCache> =
            batch.iter_mut().map(|stream| &mut stream.cache).collect();
        let next = self.decode_tokens_resident_multi(&mut caches, &tokens)?;
        let elapsed = decode_started.elapsed();
        profile.steps.push((batch.len(), elapsed));
        profile.multi_steps += 1;
        for (stream, token) in batch.into_iter().zip(next) {
            stream.token = token;
            stream.decode += elapsed;
            stream.decode_tokens += 1;
            stream.step += 1;
        }
        Ok(())
    }

    /// Decodes ONE token of the stream through the matching solo path (resident 1c or
    /// per-op), on the stream's state only.
    fn decode_lightbatch_token(
        &self,
        stream: &mut LightBatchStream,
        options: &GenerationOptions,
    ) -> Result<usize> {
        #[cfg(gpu_metal)]
        if stream.use_resident_full {
            return if options.temperature > f32::EPSILON {
                self.decode_token_resident_sampled(
                    &mut stream.cache,
                    stream.token,
                    options,
                    &mut stream.sampler,
                )
            } else {
                self.decode_token_resident(&mut stream.cache, stream.token)
            };
        }
        let state = self.next_decode_state(&mut stream.cache, stream.token)?;
        self.sample_token_from_state(&state, options, &mut stream.sampler)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::gqa_weights;
    use super::*;

    fn tiny_model() -> CausalDecoder {
        let config = CausalDecoderConfig {
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: Some(2),
            rope_theta: Some(10_000.0),
            ..CausalDecoderConfig::default()
        };
        CausalDecoder::from_tensors(gqa_weights(), config).expect("invariant: valid GQA model")
    }

    #[test]
    fn lightbatch_rejects_empty_prompt_list() {
        let model = tiny_model();
        let err = model
            .generate_greedy_lightbatch_with_options(&[], 8, &GenerationOptions::default())
            .expect_err("invariant: empty light-batch rejected");
        assert!(matches!(err, InferError::Dimension(_)));
    }

    #[test]
    fn lightbatch_zero_budget_returns_empty_streams() {
        let model = tiny_model();
        let outputs = model
            .generate_greedy_lightbatch_with_options(
                &[vec![0, 1], vec![1, 0]],
                0,
                &GenerationOptions::default(),
            )
            .expect("invariant: zero budget valid");
        assert_eq!(outputs.len(), 2);
        assert!(outputs.iter().all(|output| output.tokens.is_empty()));
    }

    /// Byte-identity oracle (bookkeeping): each stream of the batch == the same stream
    /// decoded ALONE by the prod API, greedy T=0 (same prompts, same seed).
    #[test]
    fn lightbatch_streams_match_solo_greedy() {
        let model = tiny_model();
        let options = GenerationOptions::default();
        let max_new = 24;
        let prompt_a = vec![0_usize, 1];
        let prompt_b = vec![1_usize, 0, 1];

        let solo_a = model
            .generate_greedy_cached_with_options(&prompt_a, max_new, &options)
            .expect("invariant: solo A valid");
        let solo_b = model
            .generate_greedy_cached_with_options(&prompt_b, max_new, &options)
            .expect("invariant: solo B valid");
        let batch = model
            .generate_greedy_lightbatch_with_options(&[prompt_a, prompt_b], max_new, &options)
            .expect("invariant: light-batch valid");

        assert_eq!(batch[0].tokens, solo_a, "stream A differs from solo");
        assert_eq!(batch[1].tokens, solo_b, "stream B differs from solo");
    }

    /// A finished stream returns its KV right away, the others keep theirs.
    #[test]
    fn lightbatch_finished_stream_releases_its_cache() {
        let model = tiny_model();
        let options = GenerationOptions::default();
        let mut stream = model
            .prefill_lightbatch_stream(&[0, 1], 4, &options, 0)
            .expect("invariant: prefill valid");
        assert!(stream.cache.position > 0);
        assert!(model.resolve_lightbatch_push(&mut stream, &options, &mut |_, _| true));
        assert!(stream.cache.position > 0, "live stream: KV kept");
        assert!(!model.resolve_lightbatch_push(&mut stream, &options, &mut |_, _| false));
        assert!(stream.done);
        assert_eq!(stream.cache.position, 0);
        assert!(stream
            .cache
            .layers
            .iter()
            .all(|layer| layer.keys.len() == 0));
    }

    /// The stop token interrupts each stream independently, as in solo.
    #[test]
    fn lightbatch_streams_stop_independently() {
        let model = tiny_model();
        let max_new = 24;
        let prompt_a = vec![0_usize, 1];
        let prompt_b = vec![1_usize, 0, 1];
        let baseline = model
            .generate_greedy_lightbatch_with_options(
                &[prompt_a.clone(), prompt_b.clone()],
                max_new,
                &GenerationOptions::default(),
            )
            .expect("invariant: baseline valid");
        // Stops on the 3rd token of stream A: A must be truncated BEFORE this token,
        // B must follow the same rule on its own sequence.
        let stop = baseline[0].tokens[2];
        let options = GenerationOptions {
            stop_token_ids: vec![stop],
            ..GenerationOptions::default()
        };
        let solo_a = model
            .generate_greedy_cached_with_options(&prompt_a, max_new, &options)
            .expect("invariant: solo A stop valid");
        let solo_b = model
            .generate_greedy_cached_with_options(&prompt_b, max_new, &options)
            .expect("invariant: solo B stop valid");
        let stopped = model
            .generate_greedy_lightbatch_with_options(&[prompt_a, prompt_b], max_new, &options)
            .expect("invariant: light-batch stop valid");
        assert_eq!(stopped[0].tokens, solo_a);
        assert_eq!(stopped[1].tokens, solo_b);
    }

    /// Streaming (E2.5): the callback receives exactly the emitted tokens, per
    /// stream and in order, with each stream's OWN budget.
    #[test]
    fn lightbatch_streaming_callback_matches_outputs_with_per_stream_budgets() {
        let model = tiny_model();
        let options = GenerationOptions::default();
        let prompts = [vec![0_usize, 1], vec![1_usize, 0, 1]];
        let maxes = [3_usize, 5];
        let mut streamed: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let outputs = model
            .generate_greedy_lightbatch_streaming_with_options(
                &prompts,
                &maxes,
                &options,
                |stream, token| streamed[stream].push(token),
            )
            .expect("invariant: light-batch streaming valid");

        assert_eq!(
            outputs[0].tokens, streamed[0],
            "stream 0 streaming ≠ output"
        );
        assert_eq!(
            outputs[1].tokens, streamed[1],
            "stream 1 streaming ≠ output"
        );
        assert!(outputs[0].tokens.len() <= 3, "stream 0 budget exceeded");
        assert!(outputs[1].tokens.len() <= 5, "stream 1 budget exceeded");
        // Each stream == the solo with ITS budget.
        let solo_a = model
            .generate_greedy_cached_with_options(&prompts[0], 3, &options)
            .expect("invariant: solo A valid");
        let solo_b = model
            .generate_greedy_cached_with_options(&prompts[1], 5, &options)
            .expect("invariant: solo B valid");
        assert_eq!(outputs[0].tokens, solo_a);
        assert_eq!(outputs[1].tokens, solo_b);
    }

    /// Main stream priority (E2.5): the background stream stride does NOT change
    /// the per-stream sequences (only WHEN the background steps run).
    #[test]
    fn lightbatch_background_stride_preserves_per_stream_outputs() {
        let model = tiny_model();
        let options = GenerationOptions::default();
        let prompts = [vec![0_usize, 1], vec![1_usize, 0, 1]];
        let maxes = [16_usize, 16];
        let baseline = model
            .lightbatch_generate(
                &prompts,
                &maxes,
                &options,
                1,
                false,
                &mut LightBatchProfile::default(),
                |_, _| true,
            )
            .expect("invariant: stride 1 valid");
        for stride in [2_u64, 3] {
            let strided = model
                .lightbatch_generate(
                    &prompts,
                    &maxes,
                    &options,
                    stride,
                    false,
                    &mut LightBatchProfile::default(),
                    |_, _| true,
                )
                .expect("invariant: stride > 1 valid");
            assert_eq!(strided[0].tokens, baseline[0].tokens, "stride={stride}");
            assert_eq!(strided[1].tokens, baseline[1].tokens, "stride={stride}");
        }
    }

    /// Guided generation is refused: its constraint would have a single state
    /// for all streams and the resident decode would ignore it.
    #[test]
    fn lightbatch_rejects_token_constraint() {
        struct Constraint;
        impl crate::guided::TokenConstraint for Constraint {
            fn mask_logits(&self, _: &mut [f32]) -> Result<()> {
                Ok(())
            }
            fn accept_token(&self, _: usize) -> Result<()> {
                Ok(())
            }
            fn is_finished(&self) -> bool {
                false
            }
        }
        let options = GenerationOptions {
            token_constraint: Some(Arc::new(Constraint)),
            ..GenerationOptions::default()
        };
        let err = tiny_model()
            .generate_greedy_lightbatch_with_options(&[vec![0, 1], vec![1, 0]], 4, &options)
            .expect_err("invariant: constraint refused in light-batch");
        assert!(matches!(err, InferError::Config(_)));
    }

    /// Invalid budgets are rejected (differing lengths, zero budget).
    #[test]
    fn lightbatch_streaming_rejects_invalid_budgets() {
        let model = tiny_model();
        let options = GenerationOptions::default();
        let prompts = [vec![0_usize, 1], vec![1_usize]];
        let err = model
            .generate_greedy_lightbatch_streaming_with_options(&prompts, &[4], &options, |_, _| {})
            .expect_err("invariant: differing lengths rejected");
        assert!(matches!(err, InferError::Dimension(_)));
        let err = model
            .generate_greedy_lightbatch_streaming_with_options(
                &prompts,
                &[4, 0],
                &options,
                |_, _| {},
            )
            .expect_err("invariant: zero budget rejected");
        assert!(matches!(err, InferError::Dimension(_)));
    }
}
