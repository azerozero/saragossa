//! Long-lived inference state of the local server.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use saragossa::decoder::{GenerationOutput, GenerationTimings};
use saragossa::guided::{SchemaTokenCatalog, SchemaTokenConstraint};
use saragossa::memory_guard::{
    estimate_model_bytes, process_footprint_bytes, process_purge_registry, MemoryGuard,
    MemoryProjection, PurgeOutcome, PurgePressure, PurgeRegistry,
};
use saragossa::runtime_flags::{
    serve_lru_enabled, serve_model_pool_size, serve_prefix_cache_enabled,
};
use saragossa::{
    render_flint_chat, render_gemma_chat, CausalDecoder, CausalDecoderPromptState,
    GenerationOptions, JsonTokenCatalog, JsonTokenConstraint, ModelAssets, RuntimePreset,
    TokenConstraint,
};

use super::args::{ServeArgs, ServeModelConfig};
#[cfg(any(
    feature = "stt",
    feature = "tts",
    feature = "diar",
    feature = "denoise"
))]
use super::audio::AudioState;
use super::cache::{BlockAwarePrefixCache, BlockHash};
#[cfg(feature = "decision")]
use super::decision::DecisionState;
#[cfg(feature = "embed")]
use super::embeddings::EmbeddingsState;
use super::error::{ServeError, ServeResult};
use super::mtp;
use super::protocol::{ChatCompletionRequest, LogprobEntry, ResponseFormatMode, Usage};
use super::shared::EngineShared;
use super::status::{ModelLoad, ModelMetrics, Observation, Status};
use super::streaming::{
    CompletionSink, CompletionStreamEvent, StreamTerminalError, StreamingCompletionStart,
    StreamingTextDetokenizer, TextStop,
};
use super::warmup;
use crate::RuntimeKind;

mod qwen4;
mod shared_prefix;

/// Inference response ready to serialize as OpenAI.
#[derive(Debug)]
pub(super) struct ServedCompletion {
    /// OpenAI identifier of the model.
    pub(super) model: String,
    /// Generated assistant text.
    pub(super) content: String,
    /// Raison de fin OpenAI.
    pub(super) finish_reason: &'static str,
    /// Text stop sequence that ended the generation.
    pub(super) matched_stop: Option<String>,
    /// Usage token OpenAI.
    pub(super) usage: Usage,
    /// Nombre de tokens prompt.
    pub(super) prompt_tokens: usize,
    /// Number of tokens reused from an already seen prompt.
    pub(super) reused_prefix_tokens: usize,
    /// Engine timings.
    pub(super) timings: GenerationTimings,
    /// Total wall time of the generation.
    pub(super) total: Duration,
    /// Log-probabilities of the generated tokens, if the request asked for them.
    pub(super) logprobs: Option<Vec<LogprobEntry>>,
}

impl ServedCompletion {
    /// Final SSE diagnostics, alongside the optional OpenAI usage chunk.
    pub(super) fn final_timings(&self) -> serde_json::Value {
        serde_json::json!({
            "prefill_ms": self.timings.prefill.as_millis(),
            "decode_ms": self.timings.decode.as_millis(),
            "total_ms": self.total.as_millis(),
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.usage.completion_tokens(),
            "decode_tokens": self.timings.decode_tokens,
            "reused_prefix_tokens": self.reused_prefix_tokens,
        })
    }

    /// Returns the non-standard diagnostic headers.
    pub(super) fn metric_headers(&self) -> Vec<(&'static str, String)> {
        vec![
            (
                "x-saragossa-prefill-ms",
                self.timings.prefill.as_millis().to_string(),
            ),
            (
                "x-saragossa-decode-ms",
                self.timings.decode.as_millis().to_string(),
            ),
            (
                "x-saragossa-decode-tokens",
                self.timings.decode_tokens.to_string(),
            ),
            ("x-saragossa-prompt-tokens", self.prompt_tokens.to_string()),
            (
                "x-saragossa-reused-prefix-tokens",
                self.reused_prefix_tokens.to_string(),
            ),
            ("x-saragossa-total-ms", self.total.as_millis().to_string()),
        ]
    }
}

/// Mutable server state. Decoders stay alive between requests.
///
/// The state belongs to the engine thread, the one that built it: GPU arenas and
/// scratch pools are `thread_local`, so a decoder called from another thread
/// would lose its resident buffers. Under `--engines N`, each engine has its
/// own; the weights come from `shared`.
pub(super) struct ServeState {
    engine_thread: ThreadId,
    /// Weights and sessions shared by the `--engines` engines.
    shared: EngineShared,
    /// Launch arguments, used to build the secondary engines.
    args: Arc<ServeArgs>,
    /// Last SIGHUP reload applied (secondary engines).
    models_generation: u64,
    /// Dedicated audio lane: does not purge the process's LLM caches on idle.
    lane: bool,
    models: Vec<ModelSlot>,
    backend: RuntimeKind,
    max_tokens_cap: usize,
    clock: u64,
    memory_guard: MemoryGuard,
    #[cfg(any(
        feature = "stt",
        feature = "tts",
        feature = "diar",
        feature = "denoise"
    ))]
    audio: AudioState,
    #[cfg(feature = "embed")]
    embeddings: EmbeddingsState,
    #[cfg(feature = "decision")]
    decision: DecisionState,
}

/// Graine `Send` d'un moteur secondaire, construite sur le thread principal.
pub(super) struct EngineSeed {
    args: Arc<ServeArgs>,
    shared: EngineShared,
    engine: usize,
    lane: bool,
}

impl EngineSeed {
    /// Builds the engine's `ServeState` on the calling thread, which becomes
    /// its engine thread.
    pub(super) fn build(self) -> ServeState {
        #[cfg(gpu_metal)]
        saragossa::set_scratch_engine(
            u32::try_from(self.engine).expect("invariant: --engines bounded to 16"),
        );
        #[cfg(not(gpu_metal))]
        let _ = self.engine;
        let mut state = ServeState::for_engine(self.args, self.shared);
        state.lane = self.lane;
        state
    }
}

impl ServeState {
    /// Builds the state from the CLI paths, without loading the weights.
    #[cfg(test)]
    pub(super) fn new(args: &ServeArgs) -> Self {
        Self::with_shared(args, EngineShared::default())
    }

    /// Builds the state of one engine on the calling thread, its weights coming
    /// from the `shared` registry common to all engines.
    pub(super) fn with_shared(args: &ServeArgs, shared: EngineShared) -> Self {
        shared.status.configure_launch(args);
        Self::for_engine(Arc::new(args.clone()), shared)
    }

    fn for_engine(launch: Arc<ServeArgs>, shared: EngineShared) -> Self {
        let args = &*launch;
        Self {
            engine_thread: thread::current().id(),
            models_generation: 0,
            lane: false,
            models: args
                .models
                .iter()
                .map(|model| {
                    ModelSlot::with_metrics(model, args.backend, shared.status.metrics(model))
                })
                .collect(),
            backend: args.backend,
            max_tokens_cap: args.max_tokens_cap,
            clock: 0,
            memory_guard: shared.weights.memory_guard.clone(),
            #[cfg(any(
                feature = "stt",
                feature = "tts",
                feature = "diar",
                feature = "denoise"
            ))]
            audio: AudioState::with_shared(args, &shared),
            #[cfg(feature = "embed")]
            embeddings: EmbeddingsState::new(args, shared.weights.clone()),
            #[cfg(feature = "decision")]
            decision: DecisionState::new(args, shared.weights.clone()),
            shared,
            args: Arc::clone(&launch),
        }
    }

    /// Magasin `/v1/responses` commun aux moteurs.
    pub(super) fn responses(&self) -> Arc<super::responses::store::ResponseStore> {
        Arc::clone(&self.shared.responses)
    }

    /// Operational counters shared with the connection threads.
    pub(super) fn status(&self) -> Arc<Status> {
        Arc::clone(&self.shared.status)
    }

    /// Engines requested by `--engines`.
    pub(super) fn engines(&self) -> usize {
        self.args.engines
    }

    /// What is needed to build the secondary engine `engine` on its own thread.
    pub(super) fn engine_seed(&self, engine: usize) -> EngineSeed {
        EngineSeed {
            args: Arc::clone(&self.args),
            shared: self.shared.clone(),
            engine,
            lane: false,
        }
    }

    /// Seed of a dedicated audio lane, on the Metal scratch `engine`.
    pub(super) fn lane_seed(&self, engine: usize) -> EngineSeed {
        EngineSeed {
            lane: true,
            ..self.engine_seed(engine)
        }
    }

    /// Audio lanes to open: configured (STT or diarization, TTS); parsing
    /// already rejects a modality absent from the build. `enabled` set to false
    /// (`SARAGOSSA_SERVE_AUDIO_LANES=0`) opens none.
    pub(super) fn audio_lanes_with(&self, enabled: bool) -> (bool, bool) {
        let args = &*self.args;
        (
            enabled && (args.stt_model.is_some() || args.diar_model.is_some()),
            enabled && args.tts_model.is_some(),
        )
    }

    /// Counts the current job of an audio lane (`None` outside a lane).
    pub(super) fn lane_busy(&self) -> Option<super::shared::LaneBusy> {
        self.lane
            .then(|| super::shared::LaneBusy::enter(&self.shared.lanes_busy))
    }

    /// Serves, between two jobs, the evictions requested by an audio lane
    /// refused by the memory guard: the least recently used LLM is unloaded.
    pub(super) fn serve_evictions(&mut self) {
        // A lane has no LLM: acknowledging in its place would mislead the request.
        if self.lane {
            return;
        }
        let evictions = Arc::clone(&self.shared.weights.evictions);
        let Some(upto) = evictions.pending() else {
            return;
        };
        if let Some(id) = self.evict_lru_model(None) {
            serve_log!("saragossa serve evicted model={id} reason=voie-audio");
        }
        evictions.acknowledge(upto);
    }

    /// The current thread (main engine) serves the lanes' evictions.
    pub(super) fn serve_evictions_here(&self) {
        self.shared.weights.evictions.serve_from_current_thread();
    }

    /// No audio lane has a job in flight.
    pub(super) fn lanes_idle(&self) -> bool {
        self.shared
            .lanes_busy
            .load(std::sync::atomic::Ordering::Acquire)
            == 0
    }

    /// Order of the streamed STT chunks, shared across engines.
    pub(super) fn stt_order(&self) -> Arc<super::shared::SttOrder> {
        Arc::clone(&self.shared.stt_order)
    }

    /// Sets (or returns, with `None`) the STT turn of the job in flight.
    pub(super) fn set_stt_turn(&mut self, turn: Option<super::shared::SttTicket>) {
        #[cfg(feature = "stt")]
        {
            self.audio.stt_turn = turn;
        }
        #[cfg(not(feature = "stt"))]
        drop(turn);
    }

    pub(super) fn models_generation(&self) -> u64 {
        self.models_generation
    }

    pub(super) fn set_models_generation(&mut self, generation: u64) {
        self.models_generation = generation;
    }

    /// Returns the server cap on the generation budget.
    pub(super) fn max_tokens_cap(&self) -> usize {
        super::reload::max_tokens_cap(self.max_tokens_cap)
    }

    /// Returns the mutable audio state for the STT/TTS endpoints.
    #[cfg(any(
        feature = "stt",
        feature = "tts",
        feature = "diar",
        feature = "denoise"
    ))]
    pub(super) fn audio_mut(&mut self) -> &mut AudioState {
        self.assert_engine_thread();
        &mut self.audio
    }

    /// Returns the mutable embeddings state for the `/v1/embeddings` endpoint.
    #[cfg(feature = "embed")]
    pub(super) fn embeddings_mut(&mut self) -> &mut EmbeddingsState {
        self.assert_engine_thread();
        &mut self.embeddings
    }

    /// Returns the state of the `/v1/decide` and `/v1/systemone` endpoints.
    #[cfg(feature = "decision")]
    pub(super) fn decision_mut(&mut self) -> &mut DecisionState {
        self.assert_engine_thread();
        &mut self.decision
    }

    /// Counts with the generation template without opening the weights or the decoder.
    pub(super) fn count_tokens(&self, request: &ChatCompletionRequest) -> ServeResult<usize> {
        let slot = self
            .models
            .iter()
            .find(|slot| slot.id == request.model)
            .ok_or_else(|| ServeError::UnknownModel(request.model.clone()))?;
        if slot.is_qwen4 {
            self.validate_qwen4(request)?;
            let tokenizer = saragossa::qwen4_tokenizer::Qwen4Tokenizer::from_dir(&slot.path)?;
            return Ok(super::qwen4::encode_prompt(&tokenizer, request)?.len());
        }
        if let Some(loaded) = &slot.loaded {
            return Ok(loaded.prompt_encoding(request)?.tokens.len());
        }
        let config = saragossa::ModelConfig::from_file(slot.path.join("config.json"))?;
        let tokenizer = saragossa::RustTokenizer::from_file(slot.path.join("tokenizer.json"))?;
        Ok(encode_chat_prompt(&config, &tokenizer, request)?.len())
    }

    /// Picks the same parser as Chat without loading the weights.
    pub(super) fn response_output_parser(
        &self,
        request: &ChatCompletionRequest,
    ) -> ServeResult<Option<super::tool_output::ToolOutputParser>> {
        if self.validate_qwen4(request)? {
            return Ok(None);
        }
        let slot = self
            .models
            .iter()
            .find(|slot| slot.id == request.model)
            .ok_or_else(|| ServeError::UnknownModel(request.model.clone()))?;
        if let Some(loaded) = &slot.loaded {
            return output_parser_for_config(&loaded.llm.assets.config, request);
        }
        let config = saragossa::ModelConfig::from_file(slot.path.join("config.json"))?;
        output_parser_for_config(&config, request)
    }

    /// Loads all configured models.
    pub(super) fn preload(&mut self) -> ServeResult<()> {
        for index in 0..self.models.len() {
            self.ensure_loaded_index(index)?;
        }
        Ok(())
    }

    /// Identifiers exposed by `/v1/models`, frozen at startup: connection threads
    /// serve this route without touching the engine state.
    pub(super) fn model_ids(&self) -> Vec<String> {
        self.models.iter().map(|model| model.id.clone()).collect()
    }

    /// Replaces the model list (SIGHUP reload). A model with the same alias and
    /// path keeps its slot and weights; a removal or a change unloads the old
    /// one, an addition stays lazy (loaded by `ensure_loaded_index` on the first
    /// request). Called between two requests on the engine thread: nothing uses
    /// the unloaded models.
    pub(super) fn set_models(&mut self, wanted: &[ServeModelConfig]) {
        self.assert_engine_thread();
        self.shared.status.configure(wanted, false, self.engines());
        let mut old = std::mem::take(&mut self.models);
        self.models = wanted
            .iter()
            .map(|model| {
                match old
                    .iter()
                    .position(|slot| slot.id == model.id && slot.path == model.path)
                {
                    Some(index) => old.swap_remove(index),
                    None => ModelSlot::with_metrics(
                        model,
                        self.backend,
                        self.shared.status.metrics(model),
                    ),
                }
            })
            .collect();
        for slot in old {
            serve_log!(
                "saragossa serve removed model={} loaded={}",
                slot.id,
                slot.is_occupied()
            );
        }
    }

    /// NOTE: `catch_unwind` does not cover a panic between the creation of a
    /// Metal encoder and its `endEncoding`, nor a `Drop` that panics during the
    /// unwind (process abort): the invalidation stays best effort.
    ///
    /// Drops all loaded weights after an engine panic; the slots reload on the
    /// next request.
    pub(super) fn invalidate_models(&mut self) {
        for slot in &mut self.models {
            slot.unload();
        }
        #[cfg(any(
            feature = "stt",
            feature = "tts",
            feature = "diar",
            feature = "denoise"
        ))]
        self.audio.invalidate();
        #[cfg(feature = "embed")]
        self.embeddings.invalidate();
        #[cfg(feature = "decision")]
        self.decision.invalidate();
    }

    /// Garde de l'invariant thread moteur (voir [`ServeState`]).
    fn assert_engine_thread(&self) {
        debug_assert_eq!(
            thread::current().id(),
            self.engine_thread,
            "invariant: ServeState is only used on the engine thread"
        );
    }

    fn begin_request(&self, id: &str) -> Option<super::dispatch::Reservation> {
        self.models
            .iter()
            .find(|m| m.id == id)?
            .status
            .metrics
            .begin(1)
    }

    // Eviction needs the whole pool back, including the just-used model's caches.
    fn finish_generation(
        &mut self,
        index: usize,
        result: ServeResult<ServedCompletion>,
    ) -> ServeResult<ServedCompletion> {
        self.publish_cache(index);
        if let Err(error) = self.enforce_memory_budget(0, Some(index)) {
            if result.is_ok() {
                return Err(error);
            }
            serve_log!("saragossa serve memory guard after failed generation: {error}");
        }
        result
    }

    /// Runs an OpenAI chat completion.
    pub(super) fn complete(
        &mut self,
        request: ChatCompletionRequest,
        session_key: Option<&str>,
    ) -> ServeResult<ServedCompletion> {
        let max_tokens_cap = self.max_tokens_cap();
        let max_tokens = request.validate(max_tokens_cap)?;
        let _active = self.begin_request(&request.model);
        if self.validate_qwen4(&request)? {
            return self.complete_qwen4(&request, max_tokens, session_key, &mut |_| Ok(()));
        }
        if let Some(index) = self.olala_index(&request.model)? {
            let result = self.complete_olala(index, &request, max_tokens, &mut |_| Ok(()));
            return self.finish_generation(index, result);
        }
        let index = self
            .models
            .iter()
            .position(|model| model.id == request.model)
            .ok_or_else(|| ServeError::UnknownModel(request.model.clone()))?;
        self.ensure_loaded_index(index)?;
        self.clock = self.clock.saturating_add(1);
        self.models[index].last_used = self.clock;
        let model_id = self.models[index].id.clone();
        let memory_guard = self.memory_guard.clone();
        let completion = self.models[index]
            .loaded
            .as_mut()
            .ok_or_else(|| ServeError::args(format!("model {model_id} missing after loading")))?
            .complete(request, max_tokens, session_key, &memory_guard);
        self.finish_generation(index, completion)
    }

    /// Runs a chat completion, sending the deltas through `on_event`.
    pub(super) fn complete_streaming(
        &mut self,
        request: ChatCompletionRequest,
        session_key: Option<&str>,
        mut on_event: impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<ServedCompletion> {
        let max_tokens_cap = self.max_tokens_cap();
        let max_tokens = request.validate(max_tokens_cap)?;
        let _active = self.begin_request(&request.model);
        if self.validate_qwen4(&request)? {
            return self.complete_qwen4(&request, max_tokens, session_key, &mut on_event);
        }
        if let Some(index) = self.olala_index(&request.model)? {
            let result = self.complete_olala(index, &request, max_tokens, &mut on_event);
            return self.finish_generation(index, result);
        }
        let index = self
            .models
            .iter()
            .position(|model| model.id == request.model)
            .ok_or_else(|| ServeError::UnknownModel(request.model.clone()))?;
        self.ensure_loaded_index(index)?;
        self.clock = self.clock.saturating_add(1);
        self.models[index].last_used = self.clock;
        let model_id = self.models[index].id.clone();
        let memory_guard = self.memory_guard.clone();
        let completion = self.models[index]
            .loaded
            .as_mut()
            .ok_or_else(|| ServeError::args(format!("model {model_id} missing after loading")))?
            .complete_streaming(
                request,
                max_tokens,
                session_key,
                &memory_guard,
                &mut on_event,
            );
        self.finish_generation(index, completion)
    }

    /// Can the model `model` serve a dense multi-stream batch? Loads it if
    /// needed, like the completion that follows; a load error returns `false`
    /// and is reported by the solo path.
    pub(super) fn batch_ready(&mut self, model: &str) -> bool {
        let Some(index) = self.models.iter().position(|slot| slot.id == model) else {
            return false;
        };
        if self.models[index].is_qwen4 {
            return false;
        }
        self.ensure_loaded_index(index).is_ok()
            && self.models[index]
                .loaded
                .as_ref()
                .is_some_and(|loaded| loaded.llm.decoder.lightbatch_multi_dense_ready())
    }

    /// Runs a batch of greedy streamed chat completions on the same model.
    /// `sinks[i]` receives the events of `requests[i]` and is then finished;
    /// the `Err` outcome of a client has not been written yet, the caller sends
    /// the HTTP error.
    ///
    /// Requests are split into consecutive sub-batches that fit in the memory
    /// guard; a one-request sub-batch takes the unchanged solo path (MTP). Also
    /// returns the number of dense multi-stream steps encoded.
    pub(super) fn complete_streaming_batch(
        &mut self,
        requests: Vec<ChatCompletionRequest>,
        sinks: &mut [Box<dyn CompletionSink + '_>],
    ) -> (Vec<ServeResult<()>>, usize) {
        let mut results: Vec<Option<ServeResult<()>>> = requests.iter().map(|_| None).collect();
        let mut multi_steps = 0;
        let Some(model) = requests.first().map(|request| request.model.clone()) else {
            return (Vec::new(), 0);
        };
        let max_tokens_cap = self.max_tokens_cap();
        let loaded = self
            .models
            .iter()
            .position(|slot| slot.id == model)
            .ok_or_else(|| ServeError::UnknownModel(model.clone()))
            .and_then(|index| self.ensure_loaded_index(index).map(|()| index));
        let index = match loaded {
            Ok(index) => index,
            Err(error) => {
                let outcomes = sinks
                    .iter_mut()
                    .map(|sink| sink.finish(Err(error.replicate())))
                    .collect();
                return (outcomes, 0);
            }
        };
        self.clock = self.clock.saturating_add(1);
        self.models[index].last_used = self.clock;
        let mut prepared = Vec::with_capacity(requests.len());
        for (slot, request) in requests.iter().enumerate() {
            let outcome = request.validate(max_tokens_cap).and_then(|max| {
                self.models[index]
                    .loaded
                    .as_ref()
                    .ok_or_else(|| ServeError::args(format!("model {model} missing")))?
                    .prepare(request, max)
            });
            match outcome {
                Ok(request) => prepared.push((slot, request)),
                Err(error) => results[slot] = Some(sinks[slot].finish(Err(error))),
            }
        }
        let mut requests: Vec<Option<_>> = requests.into_iter().map(Some).collect();
        let memory_guard = self.memory_guard.clone();
        let mut rest = prepared.as_slice();
        while !rest.is_empty() {
            let take = self.models[index].loaded.as_ref().map_or(1, |loaded| {
                fitting_streams(&memory_guard, rest, |request| {
                    loaded.stream_bytes_upper(request.tokens.len(), request.max_tokens)
                })
            });
            let (chunk, tail) = rest.split_at(take);
            rest = tail;
            if let [(slot, _)] = chunk {
                // NOTE: alone in its sub-batch (memory): unchanged solo path, without a
                // session. A session request only gets here if solo would serve it with
                // MTP, which ignores the session (see `batch_chat`).
                let Some(request) = requests[*slot].take() else {
                    continue;
                };
                let sink = &mut sinks[*slot];
                let result = self.complete_streaming(request, None, |event| sink.event(event));
                results[*slot] = Some(sink.finish(result));
                continue;
            }
            let Some(loaded) = self.models[index].loaded.as_ref() else {
                continue;
            };
            let slots: Vec<usize> = chunk.iter().map(|(slot, _)| *slot).collect();
            let streams: Vec<&PreparedRequest> = chunk.iter().map(|(_, request)| request).collect();
            let mut chunk_sinks: Vec<&mut Box<dyn CompletionSink + '_>> = sinks
                .iter_mut()
                .enumerate()
                .filter(|(slot, _)| slots.contains(slot))
                .map(|(_, sink)| sink)
                .collect();
            let (outcomes, steps) = loaded.complete_lightbatch(&streams, &mut chunk_sinks);
            self.publish_cache(index);
            multi_steps += steps;
            for (slot, outcome) in slots.into_iter().zip(outcomes) {
                results[slot] = Some(outcome);
            }
        }
        if let Err(error) = self.enforce_memory_budget(0, Some(index)) {
            serve_log!("saragossa serve batch memory guard after batch: {error}");
        }
        let results = results
            .into_iter()
            .map(|result| {
                result
                    .unwrap_or_else(|| Err(ServeError::Batch("request not processed".to_string())))
            })
            .collect();
        (results, multi_steps)
    }

    /// Is the model `model` loaded with its MTP decode active? Loads nothing:
    /// an absent model answers `false`.
    pub(super) fn model_routes_mtp(&self, model: &str) -> bool {
        self.models
            .iter()
            .find(|slot| slot.id == model)
            .and_then(|slot| slot.loaded.as_ref())
            .is_some_and(|loaded| loaded.llm.mtp_active)
    }

    /// Picks the parser common to the APIs according to the family actually loaded.
    pub(super) fn output_parser(
        &mut self,
        request: &ChatCompletionRequest,
    ) -> ServeResult<Option<super::tool_output::ToolOutputParser>> {
        if self.validate_qwen4(request)? {
            return Ok(None);
        }
        if self.is_olala_model(&request.model) {
            return Ok(Some(super::tool_output::ToolOutputParser::olala(
                request.parallel_tool_calls(),
            )));
        }
        let index = self
            .models
            .iter()
            .position(|slot| slot.id == request.model)
            .ok_or_else(|| ServeError::UnknownModel(request.model.clone()))?;
        self.ensure_loaded_index(index)?;
        let loaded = self.models[index]
            .loaded
            .as_ref()
            .ok_or_else(|| ServeError::Http("model not loaded".into()))?;
        output_parser_for_config(&loaded.llm.assets.config, request)
    }

    /// True if `model` is an Olala model, served by its resident session outside
    /// the `CausalDecoder` (no batch, no server prefix cache).
    pub(super) fn is_olala_model(&self, model: &str) -> bool {
        self.models
            .iter()
            .find(|slot| slot.id == model)
            .is_some_and(|slot| slot.is_olala)
    }

    /// Index of the Olala slot `model`, loaded if needed; `None` outside Olala.
    fn olala_index(&mut self, model: &str) -> ServeResult<Option<usize>> {
        if !self.is_olala_model(model) {
            return Ok(None);
        }
        let index = self
            .models
            .iter()
            .position(|slot| slot.id == model)
            .ok_or_else(|| ServeError::UnknownModel(model.to_string()))?;
        self.assert_engine_thread();
        self.clock = self.clock.saturating_add(1);
        self.models[index].last_used = self.clock;
        #[cfg(gpu_metal)]
        if self.models[index].olala.is_none() {
            mtp::require_olala_ar()?;
            self.enforce_model_pool_limit(index);
            let started = Instant::now();
            let additional = self.models[index].estimated_model_bytes();
            self.enforce_memory_budget(additional, Some(index))?;
            let chat = saragossa::olala_chat::OlalaChat::load(
                &self.models[index].path,
                &self.shared.weights.memory_guard,
            )
            .map_err(|error| match error {
                saragossa::InferError::MemoryGuard(error) => ServeError::memory(error.to_string()),
                other => ServeError::from(other),
            })?;
            let kv = chat.kv_bytes();
            // The Olala admission estimate already includes the KV ring.
            self.models[index]
                .status
                .publish(additional.saturating_sub(kv), kv);
            self.models[index].olala = Some(Box::new(chat));
            serve_log!(
                "saragossa serve loaded model={} family=olala in_ms={}",
                self.models[index].id,
                started.elapsed().as_millis()
            );
        }
        Ok(Some(index))
    }

    /// Olala completion: `olala.rs` rendering, resident session, text with
    /// channel markers (split by the route's Olala parser).
    #[cfg(gpu_metal)]
    fn complete_olala(
        &mut self,
        index: usize,
        request: &ChatCompletionRequest,
        max_tokens: usize,
        on_event: &mut dyn FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<ServedCompletion> {
        if request.logprobs == Some(true)
            || request.response_format.is_some()
            || !request.stop_texts().is_empty()
            || request.n.is_some_and(|n| n > 1)
        {
            return Err(ServeError::Http(
                "olala : logprobs, response_format, stop et n > 1 not supported".into(),
            ));
        }
        let messages = request.template_messages();
        let tools: Vec<String> = request
            .active_tools()?
            .iter()
            .map(|tool| tool.json.clone())
            .collect();
        let effort = request.olala_reasoning_effort()?;
        let options = GenerationOptions {
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            temperature: request.temperature.unwrap_or(0.0),
            top_p: request.top_p.unwrap_or(1.0),
            top_k: request.top_k.unwrap_or(0),
            seed: request.sampler_seed(),
            token_constraint: None,
        };
        let model = self.models[index].id.clone();
        let chat = self.models[index]
            .olala
            .as_mut()
            .ok_or_else(|| ServeError::args(format!("model {model} missing after loading")))?;
        chat.check_options(&options)
            .map_err(|error| ServeError::Http(error.to_string()))?;
        let prompt = chat.encode_chat(&messages, &tools, effort)?;
        let prompt_tokens = prompt.len();
        if prompt_tokens.saturating_add(max_tokens) > chat.max_context() {
            return Err(ServeError::Http(format!(
                "olala : prompt {prompt_tokens} + max_tokens {max_tokens} > contexte {}",
                chat.max_context()
            )));
        }
        let started = Instant::now();
        let start = |model: &str| StreamingCompletionStart {
            model: model.to_string(),
            prompt_tokens,
            reused_prefix_tokens: 0,
            prefill: started.elapsed(),
        };
        let mut start_sent = false;
        let mut failure = None;
        let out = chat.generate(&prompt, max_tokens, &options, |delta| {
            let mut result = Ok(());
            if !start_sent {
                start_sent = true;
                result = on_event(CompletionStreamEvent::Start(&start(&model)));
            }
            match result.and_then(|()| on_event(CompletionStreamEvent::Delta(delta))) {
                Ok(()) => true,
                Err(error) => {
                    failure = Some(error);
                    false
                }
            }
        });
        if let Some(error) = failure {
            if let Err(second) = &out {
                serve_log!("saragossa serve Olala generation also failed after the client failure: {second}");
            }
            return Err(error);
        }
        let out = out?;
        if !start_sent {
            on_event(CompletionStreamEvent::Start(&start(&model)))?;
        }
        let timings = GenerationTimings {
            prefill: out.prefill,
            decode: out.decode,
            decode_tokens: out.tokens.len(),
        };
        self.models[index].status.metrics.record(
            prompt_tokens,
            out.tokens.len(),
            Some("ar"),
            None,
            Observation {
                timings,
                reused: 0,
                first_token: Some(out.prefill),
            },
        );
        Ok(ServedCompletion {
            model,
            finish_reason: if out.stopped { "stop" } else { "length" },
            matched_stop: None,
            usage: Usage::new(prompt_tokens, out.tokens.len()),
            prompt_tokens,
            reused_prefix_tokens: 0,
            timings,
            total: started.elapsed(),
            logprobs: None,
            content: out.text,
        })
    }

    #[cfg(not(gpu_metal))]
    fn complete_olala(
        &mut self,
        _index: usize,
        _request: &ChatCompletionRequest,
        _max_tokens: usize,
        _on_event: &mut dyn FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<ServedCompletion> {
        Err(ServeError::Http("olala : backend Metal requis".into()))
    }

    fn ensure_loaded_index(&mut self, index: usize) -> ServeResult<()> {
        // NOTE: every LLM decoder call goes through here, loaded or not.
        self.assert_engine_thread();
        if self.models[index].is_qwen4 {
            return self.ensure_qwen4_loaded(index);
        }
        if self.models[index].loaded.is_some() {
            return Ok(());
        }
        self.enforce_model_pool_limit(index);
        let started = Instant::now();
        let weights = self.shared.weights.clone();
        let path = self.models[index].path.clone();
        // Weights already held by another engine are attached without admission;
        // otherwise admission and loading happen under the registry lock, safe from
        // a concurrent load.
        let alias = self.models[index].id.clone();
        let llm = weights.get_or_load_alias("llm", &path, &alias, || {
            let additional = self.models[index].estimated_model_bytes();
            self.enforce_memory_budget(additional, Some(index))?;
            let slot = &self.models[index];
            load_shared_llm(&slot.id, &slot.path, slot.backend, &weights.memory_guard)
        })?;
        self.models[index].attach(llm)?;
        serve_log!(
            "saragossa serve loaded model={} in_ms={}",
            self.models[index].id,
            started.elapsed().as_millis()
        );
        Ok(())
    }

    /// Unloads all models (weights, arenas, KV, in-RAM prefix caches) after
    /// `secs` seconds of inactivity; the next job reloads them. LLM, STT, TTS,
    /// diarization and embeddings are unloaded; STT sessions survive (without
    /// weights) and the SSD prefix cache stays on disk. `--preload` models are
    /// not exempt.
    pub(super) fn unload_idle(&mut self, secs: u64) {
        self.assert_engine_thread();
        let started = Instant::now();
        let before = process_footprint_bytes();
        let mut any = self.loaded_count() > 0;
        for slot in &mut self.models {
            slot.unload();
        }
        #[cfg(any(
            feature = "stt",
            feature = "tts",
            feature = "diar",
            feature = "denoise"
        ))]
        {
            any |= self.audio.unload_models();
        }
        #[cfg(feature = "embed")]
        {
            any |= self.embeddings.unload();
        }
        #[cfg(feature = "decision")]
        {
            any |= self.decision.unload();
        }
        // The process's purgeable caches also serve the other engines: only the
        // single engine empties them on idle (memory pressure purges
        // always).
        if !any || self.engines() > 1 || self.lane {
            return;
        }
        // The purgeables (decoder prefix caches, including the TTS talker) also
        // serve the audio lanes: the idle purge stops as soon as a lane is working.
        // NOTE: a lane job starting during a `purge_one` sees at most one
        // purged entry (under the cache lock).
        while self.lanes_idle()
            && process_purge_registry()
                .lock()
                .ok()
                .and_then(|mut registry| registry.purge_one(&mut (), PurgePressure::Warn))
                .is_some()
        {}
        let freed = before
            .zip(process_footprint_bytes())
            .map(|(before, after)| before.saturating_sub(after));
        serve_log!(
            "saragossa serve unloaded idle_secs={secs} in_ms={} freed_bytes={freed:?}",
            started.elapsed().as_millis()
        );
    }

    fn enforce_model_pool_limit(&mut self, protected: usize) {
        if !serve_lru_enabled() {
            return;
        }
        let limit = serve_model_pool_size();
        while self.loaded_count() >= limit {
            if self.evict_lru_model(Some(protected)).is_none() {
                break;
            }
        }
    }

    fn enforce_memory_budget(
        &mut self,
        additional: u64,
        protected: Option<usize>,
    ) -> ServeResult<()> {
        while let Some(projection) = self.memory_guard.projection_over_limit(additional) {
            if self.purge_one_for_memory_budget(protected).is_some() {
                continue;
            }
            return Err(ServeError::memory(memory_error_message(projection)));
        }
        Ok(())
    }

    fn publish_cache(&mut self, index: usize) {
        // Avoid walking retained prompt state when no admin listener exists.
        if self.args.admin || self.args.admin_socket.is_some() {
            let slot = &mut self.models[index];
            #[cfg(gpu_metal)]
            if let Some(qwen4::Session::Metal(loaded)) = &slot.qwen4 {
                slot.status.set_kv(loaded.kv_bytes());
            }
            if let Some(loaded) = &slot.loaded {
                let bytes = (loaded.prefix_cache_bytes() as u64)
                    .saturating_add(loaded.llm.decoder.cached_prefix_bytes());
                slot.status.set_kv(bytes);
            }
        }
    }

    fn loaded_count(&self) -> usize {
        self.models
            .iter()
            .filter(|model| model.is_occupied())
            .count()
    }

    fn evict_one_prefix_block(&mut self) -> Option<usize> {
        let index = self
            .models
            .iter()
            .enumerate()
            .filter(|(_, model)| {
                #[cfg(gpu_metal)]
                if let Some(qwen4::Session::Metal(loaded)) = &model.qwen4 {
                    return loaded.has_evictable_cache();
                }
                model
                    .loaded
                    .as_ref()
                    .is_some_and(|loaded| loaded.prefix_cache_bytes() > 0)
            })
            .min_by_key(|(_, model)| model.last_used)
            .map(|(index, _)| index)?;
        let bytes = self.models[index].evict_prefix_block()?;
        self.publish_cache(index);
        serve_log!(
            "saragossa serve evicted prefix block model={} bytes={}",
            self.models[index].id,
            bytes
        );
        Some(bytes)
    }

    fn evict_lru_model(&mut self, protected: Option<usize>) -> Option<String> {
        if !serve_lru_enabled() {
            return None;
        }
        let index = self
            .models
            .iter()
            .enumerate()
            .filter(|(index, model)| Some(*index) != protected && model.is_occupied())
            .min_by_key(|(_, model)| model.last_used)
            .map(|(index, _)| index)?;
        let id = self.models[index].id.clone();
        self.models[index].unload();
        serve_log!("saragossa serve evicted model={id} reason=lru-memory");
        Some(id)
    }

    fn purge_one_for_memory_budget(&mut self, protected: Option<usize>) -> Option<String> {
        let mut registry = PurgeRegistry::<ServeState>::new();
        registry.register(10, "serve-prefix-block", |state, _| {
            state
                .evict_one_prefix_block()
                .map(|bytes| PurgeOutcome::Purged {
                    bytes: usize_to_u64_saturating(bytes),
                })
                .unwrap_or(PurgeOutcome::Empty)
        });
        // Decoder prefix cache (MTP path) and the process's other purgeables:
        // without them, an MTP request failed while they were
        // freeable.
        registry.register(15, "process-purgeables", |_, pressure| {
            process_purge_registry()
                .lock()
                .ok()
                .and_then(|mut registry| registry.purge_one(&mut (), pressure))
                .map(|report| PurgeOutcome::Purged {
                    bytes: report.bytes,
                })
                .unwrap_or(PurgeOutcome::Empty)
        });
        registry.register(20, "serve-model", move |state, _| {
            state
                .evict_lru_model(protected)
                .map(|_| PurgeOutcome::Purged { bytes: 0 })
                .unwrap_or(PurgeOutcome::Empty)
        });
        registry
            .purge_one(self, PurgePressure::Warn)
            .map(|report| report.name)
    }
}

fn memory_error_message(projection: MemoryProjection) -> String {
    saragossa::MemoryGuardError::from(projection).to_string()
}

struct ModelSlot {
    id: String,
    status: ModelLoad,
    path: PathBuf,
    backend: RuntimeKind,
    loaded: Option<LoadedModel>,
    /// Resident Olala session (family served outside `CausalDecoder`).
    #[cfg(gpu_metal)]
    olala: Option<Box<saragossa::olala_chat::OlalaChat>>,
    /// Flash-Next weights and mutable session belong only to this engine.
    #[cfg(any(gpu_metal, test))]
    qwen4: Option<qwen4::Session>,
    is_qwen4: bool,
    /// Olala family, read once from `config.json` when the slot is created.
    is_olala: bool,
    last_used: u64,
    estimated_model_bytes: u64,
}

impl ModelSlot {
    fn unload(&mut self) {
        self.status.set_loaded(false);
        self.loaded = None;
        #[cfg(gpu_metal)]
        {
            self.olala = None;
        }
        #[cfg(any(gpu_metal, test))]
        {
            self.qwen4 = None;
        }
    }

    fn evict_prefix_block(&mut self) -> Option<usize> {
        #[cfg(gpu_metal)]
        if let Some(qwen4::Session::Metal(loaded)) = &mut self.qwen4 {
            return loaded.evict_prefix_block();
        }
        self.loaded.as_mut()?.evict_prefix_block()
    }

    fn new(model: &ServeModelConfig, backend: RuntimeKind) -> Self {
        Self {
            id: model.id.clone(),
            status: ModelLoad::default(),
            path: model.path.clone(),
            backend,
            loaded: None,
            #[cfg(gpu_metal)]
            olala: None,
            #[cfg(any(gpu_metal, test))]
            qwen4: None,
            is_qwen4: super::qwen4::is_model_dir(&model.path),
            is_olala: saragossa::olala_chat::is_olala_model_dir(&model.path),
            last_used: 0,
            estimated_model_bytes: 0,
        }
    }

    fn with_metrics(
        model: &ServeModelConfig,
        backend: RuntimeKind,
        metrics: Arc<ModelMetrics>,
    ) -> Self {
        Self {
            status: ModelLoad::new(metrics),
            ..Self::new(model, backend)
        }
    }

    /// Weights present in memory: generic decoder or engine-owned session.
    fn is_occupied(&self) -> bool {
        #[cfg(gpu_metal)]
        if self.olala.is_some() {
            return true;
        }
        #[cfg(any(gpu_metal, test))]
        if self.qwen4.is_some() {
            return true;
        }
        self.loaded.is_some()
    }

    /// Estimated footprint; Olala keeps its non-expert weights in f32 on the GPU,
    /// beyond the file size.
    fn estimated_model_bytes(&mut self) -> u64 {
        if self.estimated_model_bytes == 0 {
            self.estimated_model_bytes = if self.is_olala {
                saragossa::olala_chat::resident_bytes_of_dir(&self.path)
                    .unwrap_or_else(|_| estimate_model_bytes(&self.path))
            } else {
                estimate_model_bytes(&self.path)
            };
        }
        self.estimated_model_bytes
    }

    /// Attaches loaded or shared weights to the slot; fresh caches.
    fn attach(&mut self, llm: Arc<SharedLlm>) -> ServeResult<()> {
        self.loaded = Some(LoadedModel {
            id: self.id.clone(),
            metrics: Arc::clone(&self.status.metrics),
            llm,
            json_token_catalog: OnceLock::new(),
            schema_token_catalog: OnceLock::new(),
            prefix_cache: BlockAwarePrefixCache::from_runtime_flags()?,
        });
        let weights = self.estimated_model_bytes();
        self.status.publish(weights, 0);
        Ok(())
    }
}

/// Loads and warms the weights of an LLM model; once per process.
fn load_shared_llm(
    id: &str,
    path: &Path,
    backend: RuntimeKind,
    memory_guard: &MemoryGuard,
) -> ServeResult<SharedLlm> {
    serve_log!(
        "saragossa serve loading model={} path={}",
        id,
        path.display()
    );
    let preset = saragossa::runtime_preset_for_model_dir(path);
    let assets = ModelAssets::load_local(path)?;
    let mut decoder = load_decoder_with_runtime(&assets, backend, memory_guard)?;
    let mtp_active = mtp::active_for(&assets, backend);
    mtp::require_dflash_path(mtp_active)?;
    if mtp_active {
        let path = assets.mtp.path.as_ref().ok_or_else(|| {
            ServeError::args(format!(
                "model {} qualified for MTP without a sidecar path",
                id
            ))
        })?;
        decoder = decoder.with_mtp_weights(&assets.mtp)?;
        serve_log!(
            "saragossa serve MTP actif model={} sidecar={} max_draft={}",
            id,
            path.display(),
            mtp::max_draft_tokens()
        );
    }
    // The drafter is only reachable through the MTP path: useless without it.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if mtp_active {
        decoder = decoder.with_dflash_draft_auto(&assets)?;
        if let Some(draft) = decoder.dflash_draft() {
            serve_log!(
                "saragossa serve drafter DFlash actif model={} block_size={} quant_bits={:?}",
                id,
                draft.info.block_size,
                draft.quant.map(|quant| quant.bits)
            );
        }
    }
    warmup::best_effort(id, || {
        warmup::decoder(&mut decoder, &assets, backend, id)?;
        if mtp_active {
            warmup::mtp_decoder(&decoder, &assets, backend, id)?;
        }
        Ok(())
    })?;
    Ok(SharedLlm {
        assets,
        decoder,
        preset,
        mtp_active,
    })
}

/// Weights and metadata of an LLM model, shared between engines through the
/// `SharedWeights` registry: generation only takes `&self`.
struct SharedLlm {
    assets: ModelAssets,
    decoder: CausalDecoder,
    preset: Option<RuntimePreset>,
    mtp_active: bool,
}

/// Model loaded by an engine: shared weights, engine-owned caches.
struct LoadedModel {
    id: String,
    metrics: Arc<ModelMetrics>,
    llm: Arc<SharedLlm>,
    /// Catalog of bytes per token, built lazily on the first `json_object` or
    /// `json_lines` request: a text-only deployment never pays for decoding the
    /// whole vocab nor its fallible load step.
    json_token_catalog: OnceLock<Arc<JsonTokenCatalog>>,
    schema_token_catalog: OnceLock<Arc<SchemaTokenCatalog>>,
    prefix_cache: BlockAwarePrefixCache,
}

struct PromptEncoding {
    tokens: Vec<usize>,
}

/// Validated and encoded chat request, ready for solo or a batch.
struct PreparedRequest {
    tokens: Vec<usize>,
    options: GenerationOptions,
    stop_texts: Vec<String>,
    response_format: ResponseFormatMode,
    max_tokens: usize,
}

/// Streaming state of one batch stream, owned by that stream.
struct BatchFlux<'a> {
    detokenizer: StreamingTextDetokenizer<'a>,
    tokens: Vec<usize>,
    first_token: Option<Instant>,
    started: bool,
    /// Client outcome, set as soon as its stream stops.
    outcome: Option<ServeResult<()>>,
}

/// Number of requests at the head of `rest` whose estimated byte sum fits
/// under the memory guard; at least one (solo keeps its own guard).
fn fitting_streams<T>(
    memory_guard: &MemoryGuard,
    rest: &[(usize, T)],
    bytes: impl Fn(&T) -> u64,
) -> usize {
    let mut total = 0_u64;
    let mut take = 0;
    for (_, request) in rest {
        total = total.saturating_add(bytes(request));
        if take > 0 && memory_guard.projection_over_limit(total).is_some() {
            break;
        }
        take += 1;
    }
    take.max(1)
}

/// Labels of the completion log.
struct CompletionPath {
    first_token: Option<Duration>,
    prefix_cache: &'static str,
    decode_path: &'static str,
    streaming: bool,
    /// Speculative counters (MTP or DFlash); `None` in AR.
    speculative: Option<saragossa::SpeculativeStats>,
}

/// `dflash` when the DFlash drafter served the request, otherwise `mtp` or `ar`.
fn speculative_decode_path(stats: Option<&saragossa::SpeculativeStats>) -> &'static str {
    match stats {
        Some(stats) if stats.dflash_tours.is_some() => "dflash",
        Some(_) => "mtp",
        None => "ar",
    }
}

/// Suffix ` spec_proposed=… spec_accepted=…` of the log, plus ` spec_tours=…`
/// (one draft + one verification) in DFlash; empty in AR.
fn speculative_log(stats: Option<&saragossa::SpeculativeStats>) -> String {
    stats.map_or_else(String::new, |stats| {
        let tours = stats
            .dflash_tours
            .map_or_else(String::new, |tours| format!(" spec_tours={tours}"));
        format!(
            " spec_proposed={} spec_accepted={}{tours}",
            stats.proposed, stats.accepted
        )
    })
}

impl LoadedModel {
    /// Mutable weights of a test model, sole holder of its `Arc`.
    #[cfg(test)]
    fn llm_mut(&mut self) -> &mut SharedLlm {
        Arc::get_mut(&mut self.llm).expect("invariant: test model not shared")
    }

    #[cfg(test)]
    fn into_llm(self) -> SharedLlm {
        Arc::try_unwrap(self.llm)
            .ok()
            .expect("invariant: test model not shared")
    }

    /// Does solo serve `request` with MTP? Same rule in non-stream and stream.
    fn routes_mtp(&self, request: &ChatCompletionRequest, prepared: &PreparedRequest) -> bool {
        let sampled = mtp::sampled_for(&self.llm.assets.config);
        // NOTE: logprobs force AR: the values come from the target's logits row at
        // each step, without going through verification.
        request.logprobs_top().is_none()
            && self.llm.mtp_active
            && mtp::routes_request(request, prepared.response_format, sampled)
            && mtp::supports_options(&prepared.options, sampled)
    }

    fn complete(
        &mut self,
        request: ChatCompletionRequest,
        max_tokens: usize,
        session_key: Option<&str>,
        memory_guard: &MemoryGuard,
    ) -> ServeResult<ServedCompletion> {
        let prepared = self.prepare(&request, max_tokens)?;
        let use_mtp = self.routes_mtp(&request, &prepared);
        let _disk_session = self.disk_session(&request, &prepared.tokens, session_key, use_mtp)?;
        let PreparedRequest {
            tokens: prompt_tokens_ids,
            options,
            stop_texts,
            ..
        } = &prepared;
        let token_constraint = options.token_constraint.clone();
        let started = Instant::now();
        let mut first_token = None;
        let _kv = self.metrics.working_kv(
            self.llm
                .decoder
                .cold_prefill_kv_bytes(prompt_tokens_ids.len()),
        );
        let mut logprobs = None;
        let (output, reused_prefix_tokens, prefix_cache, speculative) = if use_mtp {
            // NOTE: v1 MTP does its own prefill through the decoder's prefix cache
            // (longest-prefix + extension). It therefore bypasses serve's block
            // snapshots for these unguided greedy requests only; the AR path stays
            // strictly unchanged.
            let mut text_stop = TextStop::new(&self.llm.assets, stop_texts, max_tokens);
            let output = self.llm.decoder.generate_greedy_mtp_routed(
                prompt_tokens_ids,
                max_tokens,
                options,
                mtp::max_draft_tokens(),
                request.allows_dflash(),
                |token| {
                    first_token.get_or_insert_with(|| started.elapsed());
                    text_stop.push(token)
                },
            )?;
            text_stop.finish()?;
            let reused = output.stats.reused_prefix_tokens;
            let stats = output.stats.clone();
            (
                mtp::into_generation_output(output, started.elapsed()),
                reused,
                "decoder-longest-prefix",
                Some(stats),
            )
        } else {
            let (prompt_state, reused_prefix_tokens, prefill) = self
                .prefill_prompt_state_reserving(
                    prompt_tokens_ids,
                    max_tokens,
                    session_key,
                    memory_guard,
                )?;
            // TODO: Wire a non-stream cancellation once serve has a reliable shared signal.
            // Without a text stop, the callback-free variant keeps the decode pipelined.
            let output = if let Some(top) = request.logprobs_top() {
                let mut text_stop = TextStop::new(&self.llm.assets, stop_texts, max_tokens);
                let (output, entries) = self.llm.decoder.generate_with_logprobs_from_prompt_state(
                    prompt_state,
                    prefill,
                    max_tokens,
                    options,
                    top,
                    |entry| {
                        first_token.get_or_insert_with(|| started.elapsed());
                        text_stop.push(entry.token)
                    },
                )?;
                text_stop.finish()?;
                logprobs = Some(self.logprob_entries(&entries)?);
                output
            } else if stop_texts.is_empty() {
                let (output, first) = self.llm.decoder.generate_from_prompt_state_observed(
                    prompt_state,
                    prefill,
                    max_tokens,
                    options,
                )?;
                first_token = first.map(|time| time.duration_since(started));
                output
            } else {
                let mut text_stop = TextStop::new(&self.llm.assets, stop_texts, max_tokens);
                let output = self
                    .llm
                    .decoder
                    .generate_greedy_timed_from_prompt_state_with_options_and_callback(
                        prompt_state,
                        prefill,
                        max_tokens,
                        options,
                        |token| {
                            first_token.get_or_insert_with(|| started.elapsed());
                            text_stop.push(token)
                        },
                    )?;
                text_stop.finish()?;
                output
            };
            (output, reused_prefix_tokens, "block-snapshots", None)
        };
        ensure_guided_finished(token_constraint.as_deref())?;
        let mut completion = self.finish_completion(
            &prepared,
            output,
            reused_prefix_tokens,
            started.elapsed(),
            CompletionPath {
                first_token,
                prefix_cache,
                decode_path: speculative_decode_path(speculative.as_ref()),
                streaming: false,
                speculative,
            },
        )?;
        completion.logprobs = logprobs;
        Ok(completion)
    }

    fn complete_streaming(
        &mut self,
        request: ChatCompletionRequest,
        max_tokens: usize,
        session_key: Option<&str>,
        memory_guard: &MemoryGuard,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<ServedCompletion> {
        let prepared = self.prepare(&request, max_tokens)?;
        let use_mtp = self.routes_mtp(&request, &prepared);
        let _disk_session = self.disk_session(&request, &prepared.tokens, session_key, use_mtp)?;
        let PreparedRequest {
            tokens: prompt_tokens_ids,
            options,
            stop_texts,
            ..
        } = &prepared;
        let prompt_tokens = prompt_tokens_ids.len();
        let token_constraint = options.token_constraint.clone();
        let started = Instant::now();
        let mut first_token = None;
        let _kv = self.metrics.working_kv(
            self.llm
                .decoder
                .cold_prefill_kv_bytes(prompt_tokens_ids.len()),
        );
        let (prompt_state, mut reused_prefix_tokens, prefill) = if use_mtp {
            (None, 0, Duration::ZERO)
        } else {
            let (state, reused, elapsed) = self.prefill_prompt_state_reserving(
                prompt_tokens_ids,
                max_tokens,
                session_key,
                memory_guard,
            )?;
            (Some(state), reused, elapsed)
        };
        if !use_mtp {
            let start = StreamingCompletionStart {
                model: self.id.clone(),
                prompt_tokens,
                reused_prefix_tokens,
                prefill,
            };
            on_event(CompletionStreamEvent::Start(&start))?;
        }

        let mut detokenizer =
            StreamingTextDetokenizer::new(&self.llm.assets, stop_texts, max_tokens);
        let mut stream_error = None;
        let mut stream_started = !use_mtp;
        let mut speculative = None;
        let mut logprobs = None;
        let output = if use_mtp {
            // NOTE: like non-stream, MTP prefills through the decoder's longest-prefix
            // cache and bypasses the serve v1 snapshots. The callback only observes
            // committed tokens, then the existing detokenizer keeps the exact same
            // stop and visible-text policy.
            let output = self.llm.decoder.generate_greedy_mtp_routed(
                prompt_tokens_ids,
                max_tokens,
                options,
                mtp::max_draft_tokens(),
                request.allows_dflash(),
                |token| {
                    if stream_error.is_some() {
                        return false;
                    }
                    first_token.get_or_insert_with(|| started.elapsed());
                    if !stream_started {
                        let start = StreamingCompletionStart {
                            model: self.id.clone(),
                            prompt_tokens,
                            // NOTE: the MTP hit is only known at the end of generation; the header
                            // stays at 0, the end-of-run log carries it.
                            reused_prefix_tokens: 0,
                            // The MTP callback starts after its internal prefill.
                            // This measurement includes at most the first verify step.
                            prefill: started.elapsed(),
                        };
                        if let Err(error) = on_event(CompletionStreamEvent::Start(&start)) {
                            stream_error = Some(error);
                            return false;
                        }
                        stream_started = true;
                    }
                    // Text stop seen without a finished id sequence (different split): the
                    // decode stops there too.
                    match detokenizer.push_token(token, on_event) {
                        Ok(()) => !detokenizer.stopped(),
                        Err(error) => {
                            stream_error = Some(error);
                            false
                        }
                    }
                },
            )?;
            reused_prefix_tokens = output.stats.reused_prefix_tokens;
            speculative = Some(output.stats.clone());
            mtp::into_generation_output(output, started.elapsed())
        } else if let Some(top) = request.logprobs_top() {
            let state = prompt_state
                .ok_or_else(|| ServeError::args("AR prompt state missing before decode"))?;
            let mut entries = Vec::new();
            let (output, _) = self.llm.decoder.generate_with_logprobs_from_prompt_state(
                state,
                prefill,
                max_tokens,
                options,
                top,
                |raw| {
                    if stream_error.is_some() {
                        return false;
                    }
                    first_token.get_or_insert_with(|| started.elapsed());
                    let sent = self.logprob_entry(raw).and_then(|entry| {
                        on_event(CompletionStreamEvent::Logprob(&entry))?;
                        entries.push(entry);
                        detokenizer.push_token(raw.token, on_event)
                    });
                    match sent {
                        Ok(()) => !detokenizer.stopped(),
                        Err(error) => {
                            stream_error = Some(error);
                            false
                        }
                    }
                },
            )?;
            logprobs = Some(entries);
            output
        } else {
            self.llm
                .decoder
                .generate_greedy_timed_from_prompt_state_with_options_and_callback(
                    prompt_state
                        .ok_or_else(|| ServeError::args("AR prompt state missing before decode"))?,
                    prefill,
                    max_tokens,
                    options,
                    |token| {
                        if stream_error.is_some() {
                            return false;
                        }
                        first_token.get_or_insert_with(|| started.elapsed());
                        match detokenizer.push_token(token, on_event) {
                            Ok(()) => !detokenizer.stopped(),
                            Err(error) => {
                                stream_error = Some(error);
                                false
                            }
                        }
                    },
                )?
        };
        if let Some(error) = stream_error {
            return Err(error);
        }
        if !stream_started {
            let start = StreamingCompletionStart {
                model: self.id.clone(),
                prompt_tokens,
                reused_prefix_tokens,
                prefill: output.timings.prefill,
            };
            on_event(CompletionStreamEvent::Start(&start))?;
        }
        if let Err(error) = ensure_guided_finished(token_constraint.as_deref()) {
            if let Some(message) = error.incomplete_json_message() {
                let terminal = StreamTerminalError::incomplete_json(message);
                on_event(CompletionStreamEvent::TerminalError(&terminal))?;
            }
            return Err(error);
        }
        let mut completion = self.finish_completion(
            &prepared,
            output,
            reused_prefix_tokens,
            started.elapsed(),
            CompletionPath {
                first_token,
                prefix_cache: if use_mtp {
                    "decoder-longest-prefix"
                } else {
                    "block-snapshots"
                },
                decode_path: speculative_decode_path(speculative.as_ref()),
                streaming: true,
                speculative,
            },
        )?;
        completion.logprobs = logprobs;
        detokenizer.finish(&completion.content, on_event)?;
        Ok(completion)
    }

    /// Validates and encodes a chat request: stops, prompt, options.
    fn prepare(
        &self,
        request: &ChatCompletionRequest,
        max_tokens: usize,
    ) -> ServeResult<PreparedRequest> {
        let response_format = request.response_format_mode()?;
        let stop_texts = stop_texts_for_response_format(request, response_format)?;
        let tokens = self.prompt_encoding(request)?.tokens;
        let options = self.generation_options(request, &stop_texts, response_format)?;
        Ok(PreparedRequest {
            tokens,
            options,
            stop_texts,
            response_format,
            max_tokens,
        })
    }

    /// Final text, finish reason and log of a finished generation.
    fn finish_completion(
        &self,
        prepared: &PreparedRequest,
        output: GenerationOutput,
        reused_prefix_tokens: usize,
        total: Duration,
        path: CompletionPath,
    ) -> ServeResult<ServedCompletion> {
        let prompt_tokens = prepared.tokens.len();
        let generated = tokens_to_u32(&output.tokens)?;
        let decoded = super::streaming::decode_completion_tokens(&self.llm.assets, &generated)?;
        // The root closure ends json_object even when it consumes the last token of
        // the budget: no extra step for EOS is then available. An NDJSON boundary
        // stays extendable.
        let completed_json_object = matches!(
            prepared.response_format,
            ResponseFormatMode::JsonObject | ResponseFormatMode::JsonSchema
        ) && prepared
            .options
            .token_constraint
            .as_ref()
            .is_some_and(|constraint| constraint.is_finished());
        let (content, finish_reason, matched_stop) = completion_text(
            decoded,
            &prepared.stop_texts,
            output.tokens.len(),
            prepared.max_tokens,
            completed_json_object,
        );
        serve_log!(
            "saragossa serve completion model={} prompt_tokens={} completion_tokens={} prefill_ms={} decode_ms={} total_ms={} reused_prefix_tokens={} prefix_cache={} decode_path={}{}{} footprint_bytes={} prefix_cache_bytes={}{}",
            self.id,
            prompt_tokens,
            output.tokens.len(),
            output.timings.prefill.as_millis(),
            output.timings.decode.as_millis(),
            total.as_millis(),
            reused_prefix_tokens,
            path.prefix_cache,
            path.decode_path,
            speculative_log(path.speculative.as_ref()),
            if path.streaming { " streaming=true" } else { "" },
            process_footprint_bytes().unwrap_or(0),
            self.prefix_cache_bytes(),
            prompt_fingerprint_log(&prepared.tokens, saragossa::runtime_flags::serve_log_prompt_fingerprint_enabled())
        );
        self.metrics.record(
            prompt_tokens,
            output.tokens.len(),
            Some(speculative_decode_path(path.speculative.as_ref())),
            path.speculative.as_ref(),
            Observation {
                timings: output.timings,
                reused: reused_prefix_tokens,
                first_token: path.first_token,
            },
        );
        Ok(ServedCompletion {
            model: self.id.clone(),
            content,
            finish_reason,
            matched_stop,
            usage: Usage::new(prompt_tokens, output.tokens.len()),
            prompt_tokens,
            reused_prefix_tokens,
            timings: output.timings,
            total,
            logprobs: None,
        })
    }

    /// Decodes `streams` together through the light-batch (dense multi-stream
    /// step if eligible) and finishes each client; also returns the multi-step count.
    ///
    /// NOTE: prefill goes through the decoder's longest-prefix cache, like MTP,
    /// not through serve's block snapshots (session requests stay solo, except
    /// those solo would serve with MTP).
    fn complete_lightbatch(
        &self,
        streams: &[&PreparedRequest],
        sinks: &mut [&mut Box<dyn CompletionSink + '_>],
    ) -> (Vec<ServeResult<()>>, usize) {
        let _active = self.metrics.begin(streams.len());
        let kv = streams
            .iter()
            .map(|stream| self.llm.decoder.cold_prefill_kv_bytes(stream.tokens.len()))
            .fold(0, u64::saturating_add);
        let _kv = self.metrics.working_kv(kv);
        let prompts: Vec<Vec<usize>> = streams.iter().map(|stream| stream.tokens.clone()).collect();
        let budgets: Vec<usize> = streams.iter().map(|stream| stream.max_tokens).collect();
        let stop_ids = streams[0].options.stop_token_ids.clone();
        // Stop tokens and text stops are seen per stream in `drive_batch`: the
        // light-batch returns each token, which finalizes its stream immediately.
        let options = GenerationOptions {
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            ..streams[0].options.clone()
        };
        self.drive_batch(streams, sinks, &stop_ids, |on_token| {
            self.llm
                .decoder
                .generate_greedy_lightbatch_streaming_counted(
                    &prompts, &budgets, &options, on_token,
                )
                .map(|(_, multi_steps)| multi_steps)
        })
    }

    /// Distributes the tokens of `generate` to the streams: SSE, stops, then the
    /// outcome of each client as soon as ITS stream stops (stop token, text stop,
    /// budget, client gone). An error from `generate` only touches the streams
    /// that are still active.
    fn drive_batch(
        &self,
        streams: &[&PreparedRequest],
        sinks: &mut [&mut Box<dyn CompletionSink + '_>],
        stop_ids: &[usize],
        generate: impl FnOnce(&mut dyn FnMut(usize, usize) -> bool) -> saragossa::Result<usize>,
    ) -> (Vec<ServeResult<()>>, usize) {
        let started = Instant::now();
        let mut flux: Vec<BatchFlux<'_>> = streams
            .iter()
            .map(|stream| BatchFlux {
                detokenizer: StreamingTextDetokenizer::new(
                    &self.llm.assets,
                    &stream.stop_texts,
                    stream.max_tokens,
                ),
                tokens: Vec::with_capacity(stream.max_tokens),
                first_token: None,
                started: false,
                outcome: None,
            })
            .collect();
        let mut on_token = |index: usize, token: usize| {
            let (Some(flux), Some(sink), Some(stream)) = (
                flux.get_mut(index),
                sinks.get_mut(index),
                streams.get(index),
            ) else {
                return false;
            };
            if flux.outcome.is_some() {
                return false;
            }
            flux.first_token.get_or_insert_with(Instant::now);
            if let Err(error) = self.start_flux(flux, sink, stream, started.elapsed()) {
                flux.outcome = Some(sink.finish(Err(error)));
                return false;
            }
            if stop_ids.contains(&token) {
                flux.outcome = Some(self.finish_flux(flux, sink, stream, started));
                return false;
            }
            flux.tokens.push(token);
            let pushed = flux
                .detokenizer
                .push_token(token, &mut |event| sink.event(event));
            if let Err(error) = pushed {
                flux.outcome = Some(sink.finish(Err(error)));
                return false;
            }
            if flux.detokenizer.stopped() || flux.tokens.len() >= stream.max_tokens {
                flux.outcome = Some(self.finish_flux(flux, sink, stream, started));
                return false;
            }
            true
        };
        let generated = generate(&mut on_token).map_err(ServeError::from);
        let multi_steps = match &generated {
            Ok(steps) => *steps,
            Err(_) => 0,
        };
        serve_log!(
            "saragossa serve batch model={} streams={} multi_steps={} total_ms={}{}",
            self.id,
            streams.len(),
            multi_steps,
            started.elapsed().as_millis(),
            generated
                .as_ref()
                .err()
                .map_or(String::new(), |error| format!(" erreur: {error}"))
        );
        let outcomes = flux
            .iter_mut()
            .zip(sinks.iter_mut())
            .zip(streams)
            .map(|((flux, sink), stream)| {
                if let Some(outcome) = flux.outcome.take() {
                    return outcome;
                }
                match &generated {
                    // The light-batch stopped without a final token for this stream: we
                    // finish it with what it produced.
                    Ok(_) => self.finish_flux(flux, sink, stream, started),
                    Err(error) => {
                        let message = error.to_string();
                        if flux.started
                            && !matches!(
                                error,
                                ServeError::Inference(saragossa::InferError::ThermalPaused)
                            )
                        {
                            let terminal = StreamTerminalError {
                                message: &message,
                                error_type: "server_error",
                            };
                            let _ = sink.event(CompletionStreamEvent::TerminalError(&terminal));
                        }
                        sink.finish(Err(error.replicate()))
                    }
                }
            })
            .collect();
        (outcomes, multi_steps)
    }

    /// Sends the start of a stream's response if it has not gone out yet.
    fn start_flux(
        &self,
        flux: &mut BatchFlux<'_>,
        sink: &mut Box<dyn CompletionSink + '_>,
        stream: &PreparedRequest,
        prefill: Duration,
    ) -> ServeResult<()> {
        if flux.started {
            return Ok(());
        }
        let start = StreamingCompletionStart {
            model: self.id.clone(),
            prompt_tokens: stream.tokens.len(),
            reused_prefix_tokens: 0,
            // The prefills of the whole batch precede the first token.
            prefill,
        };
        sink.event(CompletionStreamEvent::Start(&start))?;
        flux.started = true;
        Ok(())
    }

    /// Finishes a client: final text, `finish_reason`, usage, log and end of
    /// SSE response.
    fn finish_flux(
        &self,
        flux: &mut BatchFlux<'_>,
        sink: &mut Box<dyn CompletionSink + '_>,
        stream: &PreparedRequest,
        batch_started: Instant,
    ) -> ServeResult<()> {
        let now = Instant::now();
        let first = flux.first_token.unwrap_or(now);
        let prefill = first.saturating_duration_since(batch_started);
        if let Err(error) = self.start_flux(flux, sink, stream, prefill) {
            return sink.finish(Err(error));
        }
        let tokens = std::mem::take(&mut flux.tokens);
        let output = GenerationOutput {
            timings: GenerationTimings {
                prefill,
                decode: now.saturating_duration_since(first),
                decode_tokens: tokens.len().saturating_sub(1),
            },
            tokens,
        };
        let completion = self.finish_completion(
            stream,
            output,
            0,
            batch_started.elapsed(),
            CompletionPath {
                first_token: flux.first_token.map(|_| prefill),
                prefix_cache: "decoder-longest-prefix",
                decode_path: "batch",
                streaming: true,
                speculative: None,
            },
        );
        let completion = match completion {
            Ok(completion) => completion,
            Err(error) => return sink.finish(Err(error)),
        };
        if let Err(error) = flux
            .detokenizer
            .finish(&completion.content, &mut |event| sink.event(event))
        {
            return sink.finish(Err(error));
        }
        sink.finish(Ok(completion))
    }

    /// Upper bound of the bytes specific to one batch stream: K/V of the
    /// full-attention layers in f32 (decode switches to bf16 above a context
    /// threshold, so the bound then overestimates), recurrent state of the
    /// linear-attention layers and a fixed margin for the per-stream scratch.
    ///
    /// NOTE: analytic estimate, not a measurement of the arena; replace it
    /// with the real arena size if the guard turns out wrong.
    fn stream_bytes_upper(&self, prompt_tokens: usize, max_tokens: usize) -> u64 {
        const F32: u64 = 4;
        const SCRATCH_MARGIN: u64 = 64 << 20;
        let config = &self.llm.assets.config;
        let layers = config.num_hidden_layers as u64;
        let full_layers = (0..config.num_hidden_layers)
            .filter(|layer| config.is_full_attention_layer(*layer))
            .count() as u64;
        let rows = prompt_tokens.saturating_add(max_tokens) as u64;
        let kv = full_layers
            .saturating_mul(rows)
            .saturating_mul((config.num_key_value_heads * config.head_dim()) as u64)
            .saturating_mul(2 * F32);
        let linear_state = match (
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
        ) {
            (Some(heads), Some(key), Some(value)) => layers
                .saturating_sub(full_layers)
                .saturating_mul((heads * key * value) as u64)
                .saturating_mul(F32),
            _ => 0,
        };
        kv.saturating_add(linear_state)
            .saturating_add(SCRATCH_MARGIN)
    }

    fn prompt_encoding(&self, request: &ChatCompletionRequest) -> ServeResult<PromptEncoding> {
        Ok(PromptEncoding {
            tokens: encode_chat_prompt(
                &self.llm.assets.config,
                &self.llm.assets.tokenizer,
                request,
            )?,
        })
    }

    /// [`Self::prefill_prompt_state`] with a K/V reserve for the prompt tail
    /// (less than one block) and `max_tokens`: the decode arena then adopts the
    /// prefill's K/V instead of copying it.
    fn prefill_prompt_state_reserving(
        &mut self,
        tokens: &[usize],
        max_tokens: usize,
        session_key: Option<&str>,
        memory_guard: &MemoryGuard,
    ) -> ServeResult<(CausalDecoderPromptState, usize, Duration)> {
        let rows = self.prefix_cache.block_tokens().saturating_add(max_tokens);
        saragossa::decoder::with_prefill_kv_reserve(rows, || {
            self.prefill_prompt_state(tokens, session_key, memory_guard)
        })
    }

    fn prefill_prompt_state(
        &mut self,
        tokens: &[usize],
        session_key: Option<&str>,
        memory_guard: &MemoryGuard,
    ) -> ServeResult<(CausalDecoderPromptState, usize, Duration)> {
        let started = Instant::now();
        // Flint cap checked before any lookup or construction of blocks: otherwise
        // the full blocks would be prefilled for nothing.
        self.llm
            .decoder
            .ensure_prompt_within_prefill_cap(tokens.len())?;
        // NOTE: line-wise extension costs ~2.3x a cold prefill per token (29k
        // extended in 127 s against 32k cold in 63 s, 27B): without a resident
        // prefill, a hit covering less than half the blocks is ignored.
        let cheap_extend = self
            .llm
            .decoder
            .prefix_extend_as_cheap_as_cold(tokens.len());
        // NOTE: serve uses the uncached/extend APIs; the decoder's internal cache
        // stays off the path to avoid sharing across sessions.
        if !prefix_blocks_usable(self.llm.assets.config.is_flint(), cheap_extend) {
            let state = self.llm.decoder.prefill_prompt_state_uncached(tokens)?;
            return Ok((state, 0, started.elapsed()));
        }

        let block_tokens = self.prefix_cache.block_tokens();
        // Effective tail of the decoder (alignment and threshold of the resident
        // extension): it goes through the resident prefill, like the same positions
        // of a cold prefill, and not through line-wise extension.
        let tail = self
            .llm
            .decoder
            .prefix_resume_align()
            .filter(|(align, _)| cheap_extend && block_tokens.is_multiple_of(*align))
            .map_or(0, |(_, tail)| tail);
        let full_block_tokens = tokens.len().saturating_sub(tail) / block_tokens * block_tokens;
        let root = BlockHash::for_session(session_key);
        let hit = self
            .prefix_cache
            .match_prefix(root, &tokens[..full_block_tokens])
            .filter(|hit| cheap_extend || hit.tokens.saturating_mul(2) >= full_block_tokens);
        let minimum = hit
            .as_ref()
            .map_or(0, |hit| hit.tokens)
            .max(if cheap_extend {
                0
            } else {
                full_block_tokens.div_ceil(2).saturating_sub(1)
            });
        let shared = self.llm.decoder.shared_prefill_split(tokens)?;
        if shared.is_some() {
            // Only a usable block discounts rows here. Each extension below
            // also checks any prefix copy before allocating Metal K/V buffers.
            let resident = hit.as_ref().map_or(0, |hit| hit.tokens);
            self.llm
                .decoder
                .ensure_prefill_kv_fits(tokens.len(), resident)?;
        }
        let split = shared_prefix::block_split(shared, minimum, full_block_tokens);
        let persistent = self.llm.decoder.load_persistent_prefix(
            &tokens[..full_block_tokens],
            block_tokens,
            minimum,
        )?;
        let reused_prefix_tokens = persistent.as_ref().map_or_else(
            || hit.as_ref().map_or(0, |hit| hit.tokens),
            CausalDecoderPromptState::position,
        );

        // NOTE: a single boundary is remembered per prompt, the last complete one.
        // A snapshot per block shared the KV Arc with the live state: each extension
        // copied the whole prefix, i.e. O(n^2) retained (~65 GiB at 16k).
        let mut state = if let Some(state) = persistent {
            self.extend_persistent_prefix(root, &tokens[..full_block_tokens], state, memory_guard)?
        } else if let Some(hit) = hit {
            let hit_kv = kv_allocations(&hit.state);
            let mut state = hit.state;
            let metal = self
                .llm
                .decoder
                .copy_prompt_state_metal_snapshot(&hit.metal)?;
            self.llm
                .decoder
                .restore_prompt_state_metal(&mut state, metal)?;
            // A shorter session block can seed a still-unpublished shared
            // boundary. Freeze it before private rows enter the live state.
            let mut covered = hit.tokens;
            if let Some(boundary) = split.filter(|&end| end < full_block_tokens) {
                self.llm
                    .decoder
                    .extend_prompt_state(&mut state, &tokens[covered..boundary])?;
                self.llm
                    .decoder
                    .persist_prompt(&tokens[..boundary], &state)?;
                covered = boundary;
            }
            self.llm
                .decoder
                .extend_prompt_state(&mut state, &tokens[covered..full_block_tokens])?;
            // Extension that copied the whole K/V into a fresh buffer: the session's
            // blocks holding the old buffer would retain a second full copy of the
            // conversation on every turn. Removed before the memory guard, so that
            // other sessions are not evicted.
            let live_kv = kv_allocations(&state);
            if !hit_kv.is_empty() && hit_kv.is_disjoint(&live_kv) {
                self.prefix_cache.remove_superseded(root, &hit_kv, &live_kv);
            }
            state
        } else if full_block_tokens > 0 {
            let blocks = &tokens[..full_block_tokens];
            let decoder = &self.llm.decoder;
            if saragossa::decoder::persistent_prefix_enabled() {
                // NOTE: a busy index can become readable after the miss above.
                // A second probe here would reuse rows without counting them.
                let boundary = split.unwrap_or(full_block_tokens);
                let mut state = decoder.prefill_prompt_state_cold(&blocks[..boundary])?;
                if boundary < full_block_tokens {
                    decoder.persist_prompt(&blocks[..boundary], &state)?;
                    decoder.extend_prompt_state(&mut state, &blocks[boundary..])?;
                }
                state
            } else {
                // Standalone diagnostic snapshots still use the uncached hooks.
                decoder.prefill_prompt_state_uncached(blocks)?
            }
        } else {
            let state = self.llm.decoder.prefill_prompt_state_uncached(tokens)?;
            return Ok((state, 0, started.elapsed()));
        };

        if reused_prefix_tokens < full_block_tokens {
            let hash = tokens[..full_block_tokens]
                .chunks_exact(block_tokens)
                .fold(root, |hash, block| hash.chain(block, &[]));
            self.llm
                .decoder
                .persist_prompt(&tokens[..full_block_tokens], &state)?;
            self.remember_prefix_block(root, hash, full_block_tokens, &state, memory_guard)?;
        }
        self.llm
            .decoder
            .extend_prompt_state(&mut state, &tokens[full_block_tokens..])?;

        Ok((state, reused_prefix_tokens, started.elapsed()))
    }

    /// The re-read already owns its independent Metal recurrence. Keeping it
    /// alive avoids snapshot + restore; only the RAM entry is copied.
    fn extend_persistent_prefix(
        &mut self,
        root: BlockHash,
        tokens: &[usize],
        mut state: CausalDecoderPromptState,
        memory_guard: &MemoryGuard,
    ) -> ServeResult<CausalDecoderPromptState> {
        let boundary = state.position();
        if boundary == tokens.len() {
            let hash = tokens
                .chunks_exact(self.prefix_cache.block_tokens())
                .fold(root, |hash, block| hash.chain(block, &[]));
            self.remember_prefix_block(root, hash, boundary, &state, memory_guard)?;
        }
        // An extended boundary will be remembered once by the caller.
        self.llm
            .decoder
            .extend_prompt_state(&mut state, &tokens[boundary..])?;
        Ok(state)
    }

    fn remember_prefix_block(
        &mut self,
        session: BlockHash,
        hash: BlockHash,
        tokens: usize,
        state: &CausalDecoderPromptState,
        memory_guard: &MemoryGuard,
    ) -> ServeResult<()> {
        let metal = self.llm.decoder.snapshot_prompt_state_metal(state)?;
        // The snapshot shares the KV segments of the live state, already in memory:
        // a second pass over the same `seen` only counts the rest.
        let mut seen = std::collections::HashSet::new();
        state.estimated_cpu_bytes_unseen(&mut seen);
        let additional = usize_to_u64_saturating(
            state
                .estimated_cpu_bytes_unseen(&mut seen)
                .saturating_add(metal.estimated_bytes()),
        );
        while memory_guard.projection_over_limit(additional).is_some() {
            if self.prefix_cache.evict_lru_block().is_none() {
                serve_log!(
                    "saragossa serve prefix-cache skip model={} reason=oom-guard tokens={tokens}",
                    self.id
                );
                return Ok(());
            }
        }
        self.prefix_cache
            .insert(session, hash, tokens, state.clone(), metal);
        Ok(())
    }

    fn prefix_cache_bytes(&self) -> usize {
        self.prefix_cache.estimated_bytes()
    }

    fn evict_prefix_block(&mut self) -> Option<usize> {
        self.prefix_cache.evict_lru_block()
    }

    fn json_catalog(&self) -> ServeResult<Arc<JsonTokenCatalog>> {
        if let Some(catalog) = self.json_token_catalog.get() {
            return Ok(Arc::clone(catalog));
        }
        let catalog = Arc::new(JsonTokenCatalog::from_tokenizer(
            &self.llm.assets.tokenizer,
        )?);
        // On a race, `set` fails and we reuse the value already installed (the
        // catalog is immutable, both builds are equal).
        let _ = self.json_token_catalog.set(Arc::clone(&catalog));
        Ok(self.json_token_catalog.get().map_or(catalog, Arc::clone))
    }

    fn generation_options(
        &self,
        request: &ChatCompletionRequest,
        stop_texts: &[String],
        response_format: ResponseFormatMode,
    ) -> ServeResult<GenerationOptions> {
        let temperature = request.temperature.unwrap_or(0.0);
        let top_p = request.top_p.unwrap_or_else(|| {
            if temperature > f32::EPSILON {
                self.llm
                    .preset
                    .map(|preset| preset.sampling_top_p)
                    .unwrap_or(1.0)
            } else {
                1.0
            }
        });
        let top_k = request.top_k.unwrap_or_else(|| {
            if temperature > f32::EPSILON {
                self.llm
                    .preset
                    .map(|preset| preset.sampling_top_k)
                    .unwrap_or(0)
            } else {
                0
            }
        });
        let stop_token_ids = self.llm.assets.stop_token_ids();
        let token_constraint = match response_format {
            ResponseFormatMode::Text => None,
            ResponseFormatMode::JsonSchema => {
                let schema = request
                    .response_format
                    .as_ref()
                    .ok_or_else(|| ServeError::Http("response_format.json_schema requis".into()))?
                    .compiled_schema()?;
                if self.schema_token_catalog.get().is_none() {
                    let catalog = SchemaTokenCatalog::from_tokenizer(
                        &self.llm.assets.tokenizer,
                        &stop_token_ids,
                    )?;
                    let _ = self.schema_token_catalog.set(Arc::new(catalog));
                }
                let catalog = self
                    .schema_token_catalog
                    .get()
                    .ok_or_else(|| ServeError::Http("json_schema: catalogue absent".into()))?;
                Some(Arc::new(
                    SchemaTokenConstraint::new(Arc::clone(catalog), &schema)
                        .map_err(|error| ServeError::Http(error.to_string()))?,
                ) as Arc<dyn TokenConstraint>)
            }
            ResponseFormatMode::JsonObject => Some(Arc::new(JsonTokenConstraint::new(
                self.json_catalog()?,
                &stop_token_ids,
                false,
            )) as Arc<dyn TokenConstraint>),
            ResponseFormatMode::JsonLines => Some(Arc::new(JsonTokenConstraint::new(
                self.json_catalog()?,
                &stop_token_ids,
                true,
            )) as Arc<dyn TokenConstraint>),
        };
        Ok(GenerationOptions {
            stop_token_ids,
            stop_sequences: if matches!(
                response_format,
                ResponseFormatMode::JsonObject
                    | ResponseFormatMode::JsonLines
                    | ResponseFormatMode::JsonSchema
            ) {
                Vec::new()
            } else {
                self.stop_sequences(stop_texts)?
            },
            temperature,
            top_p,
            top_k,
            seed: request.sampler_seed(),
            token_constraint,
        })
    }

    fn stop_sequences(&self, stop_texts: &[String]) -> ServeResult<Vec<Vec<usize>>> {
        let mut sequences = Vec::new();
        for stop in stop_texts {
            let ids = self.llm.assets.encode_prompt(stop)?;
            let sequence = tokens_to_usize(&ids)?;
            if !sequence.is_empty() {
                sequences.push(sequence);
            }
        }
        Ok(sequences)
    }
}

/// Shared preprocessing: no decoder resource or weights required.
pub(super) fn encode_chat_prompt(
    config: &saragossa::ModelConfig,
    tokenizer: &saragossa::RustTokenizer,
    request: &ChatCompletionRequest,
) -> ServeResult<Vec<usize>> {
    let profile = if config.model_type.starts_with("qwen") {
        tokenizer.qwen_profile()?
    } else {
        saragossa::chat_template::QwenProfile::Qwen36
    };
    let rendered = render_chat_prompt(config, profile, request)?;
    encode_full_rendered_prompt(config, tokenizer, &rendered)
}

fn encode_full_rendered_prompt(
    config: &saragossa::ModelConfig,
    tokenizer: &saragossa::RustTokenizer,
    rendered: &str,
) -> ServeResult<Vec<usize>> {
    let ids = if config.is_gemma() && !config.is_gemma4() {
        tokenizer.encode_with_special_tokens(rendered)?
    } else {
        tokenizer.encode(rendered)?
    };
    tokens_to_usize(&ids)
}

fn load_decoder_with_runtime(
    assets: &ModelAssets,
    backend: RuntimeKind,
    memory_guard: &MemoryGuard,
) -> ServeResult<CausalDecoder> {
    match backend {
        RuntimeKind::Cpu => Ok(saragossa::load_causal_decoder(assets)?),
        RuntimeKind::Metal => load_decoder_metal(assets),
    }
    // NOTE: the weights are admitted by `enforce_memory_budget` before the call;
    // the attached shared guard then budgets the prompt K/V and the arena, seeing
    // the reservations of the other engines and of the audio lanes.
    .map(|decoder| decoder.with_memory_guard(memory_guard.clone()))
}

#[cfg(gpu_metal)]
fn load_decoder_metal(assets: &ModelAssets) -> ServeResult<CausalDecoder> {
    let executor = saragossa::MetalExecutor::new_with_kernel_profile(
        saragossa::KernelProfile::for_model_dir(&assets.model_dir),
    )?;
    Ok(saragossa::load_causal_decoder_for_metal(assets, &executor)?
        .with_metal_executor(executor)?)
}

#[cfg(not(gpu_metal))]
fn load_decoder_metal(_assets: &ModelAssets) -> ServeResult<CausalDecoder> {
    Err(ServeError::args(
        "metal backend unavailable in this build; rebuild with --features metal",
    ))
}

fn stop_texts_for_response_format(
    request: &ChatCompletionRequest,
    response_format: ResponseFormatMode,
) -> ServeResult<Vec<String>> {
    let stop_texts = request.stop_texts();
    if matches!(
        response_format,
        ResponseFormatMode::JsonObject
            | ResponseFormatMode::JsonLines
            | ResponseFormatMode::JsonSchema
    ) && stop_texts.iter().any(|stop| !stop.is_empty())
    {
        let format = match response_format {
            ResponseFormatMode::JsonObject => "json_object",
            ResponseFormatMode::JsonLines => "json_lines",
            ResponseFormatMode::JsonSchema => "json_schema",
            ResponseFormatMode::Text => "text",
        };
        return Err(ServeError::Http(format!(
            "stop is not supported with response_format {format}"
        )));
    }
    Ok(stop_texts)
}

fn ensure_guided_finished(constraint: Option<&dyn TokenConstraint>) -> ServeResult<()> {
    let Some(constraint) = constraint else {
        return Ok(());
    };
    if constraint.is_finished() {
        return Ok(());
    }
    Err(ServeError::incomplete_json(
        "structured JSON output incomplete before the end of the max_tokens budget",
    ))
}

/// Is serve's block prefix cache usable for this model?
///
/// NOTE: flint only extends a block remainder or a hit's suffix through the
/// extended resident prefill (`resident_extend`), from one token; without it,
/// the extension would go through the per-op CPU forward (~0.6 s per token) and
/// its whole prompt stays on cold prefill, without blocks.
fn prefix_blocks_usable(flint: bool, resident_extend: bool) -> bool {
    serve_prefix_cache_enabled() && (!flint || resident_extend)
}

/// Common visible-text and finish-reason policy for every text generator.
pub(super) fn completion_text(
    mut decoded: String,
    stop_texts: &[String],
    generated_tokens: usize,
    max_tokens: usize,
    completed_json_object: bool,
) -> (String, &'static str, Option<String>) {
    if decoded.starts_with(saragossa::QWEN_EMPTY_THINK_BLOCK) {
        decoded.drain(..saragossa::QWEN_EMPTY_THINK_BLOCK.len());
    }
    let matched_stop =
        super::streaming::first_text_stop(&decoded, stop_texts).map(|(index, stop)| {
            decoded.truncate(index);
            stop.to_owned()
        });
    let finish_reason =
        if generated_tokens >= max_tokens && matched_stop.is_none() && !completed_json_object {
            "length"
        } else {
            "stop"
        };
    (decoded, finish_reason, matched_stop)
}

fn tokens_to_usize(ids: &[u32]) -> ServeResult<Vec<usize>> {
    ids.iter()
        .copied()
        .map(|id| {
            usize::try_from(id).map_err(|_| {
                ServeError::args(format!("token id out of range for this platform: {id}"))
            })
        })
        .collect()
}

fn tokens_to_u32(ids: &[usize]) -> ServeResult<Vec<u32>> {
    ids.iter()
        .copied()
        .map(|id| {
            u32::try_from(id)
                .map_err(|_| ServeError::args(format!("generated token out of range: {id}")))
        })
        .collect()
}

fn usize_to_u64_saturating(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// 64-bit FNV-1a fingerprint of the prompt ids, each as little-endian u32.
/// Published in the completion log, it proves to a client that the ids
/// actually ingested are the ones it computed on its side.
fn prompt_fingerprint_log(tokens: &[usize], enabled: bool) -> String {
    if enabled {
        format!(" prompt_fnv1a64={:016x}", prompt_fingerprint(tokens))
    } else {
        String::new()
    }
}

fn prompt_fingerprint(tokens: &[usize]) -> u64 {
    tokens
        .iter()
        .flat_map(|&token| u32::try_from(token).unwrap_or(u32::MAX).to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// Thinking requested by `chat_template_kwargs`: only `false` (the historical
/// rendering) is accepted, and only by a rendering that disables thinking
/// (`renders_off`: Qwen ChatML, Gemma 4). Flint and Gemma 3, without a
/// switch, reject any explicit value rather than ignore it.
///
/// NOTE: `validate()` already rejected `enable_thinking=true`, before loading.
fn check_thinking(requested: Option<bool>, renders_off: bool) -> ServeResult<()> {
    match requested {
        Some(false) if !renders_off => Err(ServeError::Http(
            "chat_template_kwargs.enable_thinking is not supported for this model".to_string(),
        )),
        _ => Ok(()),
    }
}

mod logprobs;
pub(super) use logprobs::ScoredPrompt;
#[cfg(test)]
pub(super) use logprobs::TokenText;

#[cfg(test)]
mod count_tests;

#[cfg(test)]
mod json_tests;

#[cfg(test)]
mod gemma_json_tests;

#[cfg(test)]
mod batch_drive_tests;

#[cfg(all(test, gpu_metal))]
mod batch_tests;

/// Identities of the K/V allocations (and other counted segments) of a prompt
/// state: two states that share none do not share K/V.
fn kv_allocations(state: &CausalDecoderPromptState) -> std::collections::HashSet<usize> {
    let mut seen = std::collections::HashSet::new();
    state.estimated_cpu_bytes_unseen(&mut seen);
    seen
}

pub(super) fn output_parser_for_config(
    config: &saragossa::ModelConfig,
    request: &ChatCompletionRequest,
) -> ServeResult<Option<super::tool_output::ToolOutputParser>> {
    use super::tool_output::{ToolFamily, ToolOutputParser};
    let tools = request.active_tools()?;
    let family = ToolFamily::from_config(config);
    let has_history = request
        .messages
        .iter()
        .any(|m| m.role == "tool" || m.tool_calls.as_ref().is_some_and(|c| !c.is_empty()));
    if family.is_none() && (!tools.is_empty() || has_history) {
        return Err(ServeError::Http(format!(
            "tools not supported for the family {}",
            config.model_type
        )));
    }
    Ok(family
        .filter(|f| *f == ToolFamily::Flint || !tools.is_empty())
        .map(|family| {
            ToolOutputParser::new(
                family,
                tools.iter().map(|t| t.value.clone()).collect(),
                request.parallel_tool_calls(),
            )
        }))
}

fn render_chat_prompt(
    config: &saragossa::ModelConfig,
    profile: saragossa::chat_template::QwenProfile,
    request: &ChatCompletionRequest,
) -> ServeResult<String> {
    let messages = request.template_messages();
    if config.is_gemma() && !config.is_gemma4() {
        render_gemma_chat(&messages, true).map_err(|e| ServeError::Http(e.to_string()))?;
    }
    output_parser_for_config(config, request)?;
    let thinking = request.enable_thinking()?;
    let rendered = if config.is_flint() {
        check_thinking(thinking, false)?;
        let tools: Vec<String> = request
            .active_tools()?
            .iter()
            .map(|tool| tool.json.clone())
            .collect();
        render_flint_chat(&messages, &tools, true)
    } else if config.is_gemma4() {
        check_thinking(thinking, true)?;
        saragossa::chat_template::render_gemma4_chat_with_tools(
            &messages,
            &request
                .active_tools()?
                .iter()
                .map(|t| t.json.clone())
                .collect::<Vec<_>>(),
            true,
            false,
        )
    } else if config.is_gemma() {
        check_thinking(thinking, false)?;
        render_gemma_chat(&messages, true).map_err(|e| ServeError::Http(e.to_string()))?
    } else if let Some(rendered) =
        saragossa::chat_template::render_llama_or_mistral_chat(config, &messages)
    {
        // Tools already rejected by `output_parser_for_config` (family without a parser).
        check_thinking(thinking, false)?;
        rendered.map_err(|e| ServeError::Http(e.to_string()))?
    } else {
        check_thinking(thinking, true)?;
        saragossa::chat_template::render_qwen_chatml_profile(
            &messages,
            &request
                .active_tools()?
                .iter()
                .map(|t| t.json.clone())
                .collect::<Vec<_>>(),
            true,
            false,
            profile,
        )
    };
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use saragossa::ChatTemplateMessage;

    #[test]
    fn speculative_log_distinguishes_dflash_from_mtp() {
        assert_eq!(speculative_decode_path(None), "ar");
        assert_eq!(speculative_log(None), "");
        let mut stats = saragossa::SpeculativeStats {
            proposed: 12,
            accepted: 7,
            verifications: 5,
            ..Default::default()
        };
        assert_eq!(speculative_decode_path(Some(&stats)), "mtp");
        assert_eq!(
            speculative_log(Some(&stats)),
            " spec_proposed=12 spec_accepted=7"
        );
        stats.dflash_tours = Some(3);
        assert_eq!(speculative_decode_path(Some(&stats)), "dflash");
        assert!(speculative_log(Some(&stats)).ends_with("spec_tours=3"));
    }

    fn cfg(id: &str, path: &str) -> ServeModelConfig {
        ServeModelConfig {
            id: id.to_string(),
            path: path.into(),
            hf_repo: None,
        }
    }

    #[test]
    fn olala_slot_is_detected_once_and_estimates_resident_bytes() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/olala_mini");
        let mut slot = ModelSlot::new(
            &cfg("o", dir.to_str().expect("invariant: path UTF-8")),
            RuntimeKind::Cpu,
        );
        assert!(slot.is_olala);
        assert!(!slot.is_occupied());
        let want = saragossa::olala_chat::resident_bytes_of_dir(&dir).expect("invariant: fixture");
        assert!(
            want > estimate_model_bytes(&dir),
            "footprint beyond the file"
        );
        assert_eq!(slot.estimated_model_bytes(), want);
        assert!(!ModelSlot::new(&cfg("a", "/x/a"), RuntimeKind::Cpu).is_olala);
    }

    #[cfg(gpu_metal)]
    #[test]
    #[ignore = "real weights : SARAGOSSA_OLALA_DIR"]
    fn olala_slot_counts_as_loaded_and_is_evicted_real() {
        let dir = std::env::var("SARAGOSSA_OLALA_DIR").expect("SARAGOSSA_OLALA_DIR requis");
        let args = ServeArgs::parse([
            "--model".to_string(),
            format!("o={dir}"),
            "--model".into(),
            "a=/x/a".into(),
        ])
        .expect("args");
        let mut state = ServeState::new(&args);
        assert_eq!(
            state.olala_index("o").expect("invariant: chargement"),
            Some(0)
        );
        assert_eq!(state.loaded_count(), 1);
        assert_eq!(state.evict_lru_model(Some(1)).as_deref(), Some("o"));
        assert_eq!(state.loaded_count(), 0);
        assert!(state.models[0].olala.is_none());
    }

    // The engine applies the list between two requests: until it has done so
    // (simulated in-flight request), the removed model stays in place with its
    // weights; modified = removal + lazy addition, unchanged = slot kept.
    #[test]
    fn set_models_waits_for_the_engine_and_keeps_unchanged_slots() {
        let args = ServeArgs::parse(
            ["--model", "a=/x/a", "--model", "b=/x/b", "--backend", "cpu"].map(String::from),
        )
        .expect("args");
        let mut state = ServeState::new(&args);
        state.models[1].last_used = 7;
        let wanted = [cfg("b", "/x/b"), cfg("c", "/x/c")];
        assert_eq!(
            state.model_ids(),
            ["a", "b"],
            "request in flight: nothing applied"
        );
        state.set_models(&wanted);
        assert_eq!(state.model_ids(), ["b", "c"]);
        assert_eq!(state.models[0].last_used, 7, "b garde son slot");
        assert!(state.models.iter().all(|slot| slot.loaded.is_none()));
        state.set_models(&[cfg("b", "/y/b")]);
        assert_eq!(state.models[0].last_used, 0, "modified = new slot");
    }

    #[test]
    fn set_models_keeps_status_metrics_when_an_engine_skips_a_reload() {
        let args = ServeArgs::parse(
            ["--model", "a=/x/a", "--backend", "cpu", "--engines", "2"].map(String::from),
        )
        .expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let mut busy = ServeState::for_engine(Arc::clone(&state.args), state.shared.clone());
        busy.models[0].last_used = 7;
        busy.models[0].status.set_loaded(true);
        let metrics = Arc::clone(&busy.models[0].status.metrics);
        metrics.record(2, 3, Some("ar"), None, Default::default());

        // The busy engine skips B and retains its original slot when A returns.
        let replacement = [cfg("a", "/y/a")];
        state.set_models(&replacement);
        assert!(Arc::ptr_eq(
            &metrics,
            &state.status().metrics(&replacement[0])
        ));
        state.set_models(&args.models);
        busy.set_models(&args.models);
        assert_eq!(busy.models[0].last_used, 7);
        assert!(Arc::ptr_eq(
            &metrics,
            &state.status().metrics(&args.models[0])
        ));
        busy.models[0]
            .status
            .metrics
            .record(5, 7, Some("ar"), None, Default::default());

        let snapshot = state.status().snapshot();
        let model = &snapshot["models"][0];
        assert_eq!(model["loaded"], true);
        assert_eq!(model["engines"], 2);
        assert_eq!(model["counters"]["requests"], 2);
        assert_eq!(model["counters"]["prompt_tokens"], 7);
        assert_eq!(model["counters"]["generated_tokens"], 10);
        drop(busy);
        assert_eq!(state.status().snapshot()["models"][0]["loaded"], false);

        state.set_models(&[]);
        assert_eq!(Arc::strong_count(&metrics), 1);
        state.set_models(&args.models);
        assert!(!Arc::ptr_eq(
            &metrics,
            &state.status().metrics(&args.models[0])
        ));
        assert_eq!(
            state.status().snapshot()["models"][0]["counters"]["requests"],
            0
        );
    }

    #[test]
    fn metal_loader_passes_model_profile_to_executor() {
        // Inspect the real path without creating a device or loading weights on CPU CI.
        let loader = include_str!("state.rs")
            .split_once("fn load_decoder_metal(assets: &ModelAssets)")
            .expect("invariant: Metal constructor present")
            .1
            .split_once("\n}")
            .expect("invariant: constructor tail present")
            .0;
        let compact: String = loader.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(compact.contains(
            "saragossa::MetalExecutor::new_with_kernel_profile(saragossa::KernelProfile::for_model_dir(&assets.model_dir)"
        ));
        assert!(!compact.contains("MetalExecutor::new()"));
    }

    /// Prefix cache blocks: always off for non-flint; for flint, only if the
    /// resident extension exists, otherwise the remainder would go through the
    /// CPU forward.
    #[test]
    fn flint_uses_prefix_blocks_only_with_resident_extend() {
        let enabled = serve_prefix_cache_enabled();
        assert_eq!(prefix_blocks_usable(false, false), enabled);
        assert_eq!(prefix_blocks_usable(true, true), enabled);
        assert!(!prefix_blocks_usable(true, false));
    }

    /// Vectors recomputed independently (reference 64-bit FNV-1a).
    #[test]
    fn prompt_fingerprint_matches_reference_fnv1a() {
        assert!(prompt_fingerprint_log(&[248_045, 872, 198], false).is_empty());
        assert_eq!(
            prompt_fingerprint_log(&[], true),
            " prompt_fnv1a64=cbf29ce484222325"
        );
        assert_eq!(prompt_fingerprint(&[]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(
            prompt_fingerprint(&[248_045, 872, 198]),
            0xa5c9_7340_54dc_81d8
        );
    }

    #[test]
    fn check_thinking_admits_only_disabled_thinking() {
        assert!(check_thinking(None, true).is_ok());
        assert!(check_thinking(Some(false), true).is_ok());
        assert!(check_thinking(None, false).is_ok());
        assert!(check_thinking(Some(false), false).is_err());
    }

    #[test]
    fn qwen_assistant_history_gets_empty_think_prefix() {
        let messages = vec![
            ChatTemplateMessage::new("user", "Bonjour"),
            ChatTemplateMessage::new("assistant", "Salut"),
        ];
        let rendered = saragossa::chat_template::render_qwen_chatml_profile(
            &messages,
            &[],
            false,
            false,
            saragossa::chat_template::QwenProfile::Qwen38,
        );
        assert!(rendered.contains("assistant\n<think>\n\n</think>\n\nSalut"));
        let rendered36 = saragossa::chat_template::render_qwen_chatml_profile(
            &messages,
            &[],
            false,
            false,
            saragossa::chat_template::QwenProfile::Qwen36,
        );
        assert!(rendered36.contains("assistant\n<think>\n\n</think>\n\nSalut"));
        let mut history = messages;
        history.push(ChatTemplateMessage::new("user", "Autre question"));
        let historical = saragossa::chat_template::render_qwen_chatml_profile(
            &history,
            &[],
            false,
            false,
            saragossa::chat_template::QwenProfile::Qwen36,
        );
        assert!(historical.contains("assistant\nSalut"));
        assert!(!historical.contains("<think>"));
    }

    #[test]
    fn completion_truncates_in_place_and_breaks_stop_ties_in_request_order() {
        for (first, second) in [("é🌍", "é"), ("é", "é🌍")] {
            let mut decoded = String::with_capacity(128);
            decoded.push_str("Bonjouré🌍 suite");
            let allocation = decoded.as_ptr();
            let capacity = decoded.capacity();
            let stops = [String::new(), "suite".into(), first.into(), second.into()];
            let (content, reason, matched) = completion_text(decoded, &stops, 8, 8, false);
            assert_eq!(content, "Bonjour");
            assert_eq!(reason, "stop");
            assert_eq!(matched.as_deref(), Some(first));
            assert_eq!(content.capacity(), capacity);
            assert_eq!(content.as_ptr(), allocation);
        }
    }

    #[test]
    fn stop_texts_strip_first_match() {
        let (text, _, _) = completion_text(
            "abc STOP def END".to_string(),
            &["END".into(), "STOP".into()],
            1,
            2,
            false,
        );

        assert_eq!(text, "abc ");
    }

    /// The sub-batch stops at the first stream that would trip the guard; a
    /// single stream always passes (solo applies its own guard).
    #[test]
    fn fitting_streams_cuts_batch_at_memory_limit() {
        let limits = saragossa::memory_guard::MemoryLimits {
            static_cap: Some(100),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        };
        let guard = MemoryGuard::from_limits(true, limits, Arc::new(|| Some(0)));
        let rest = [(0, 40_u64), (1, 40), (2, 40), (3, 40)];

        assert_eq!(fitting_streams(&guard, &rest, |bytes| *bytes), 2);
        assert_eq!(fitting_streams(&guard, &[(0, 500_u64)], |bytes| *bytes), 1);
        assert_eq!(
            fitting_streams(&MemoryGuard::disabled(), &rest, |bytes| *bytes),
            4
        );
    }

    #[test]
    fn generation_checks_memory_after_success_error_and_disconnect() -> crate::CliResult<()> {
        use crate::serve::http::test_chat;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        let args =
            ServeArgs::parse(["--model", "tiny=./tiny", "--backend", "cpu"].map(String::from))?;
        let mut state = ServeState::new(&args);
        let mut loaded =
            super::json_tests::tiny_loaded_model_with_vocab(r#"{"{":0,"}":1,"<eos>":2}"#, "{");
        // No prefix snapshot for this short prompt. Only the final check probes memory.
        loaded.prefix_cache = BlockAwarePrefixCache::new(1024, 0);
        state.models[0].loaded = Some(loaded);
        let probes = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&probes);
        state.memory_guard = MemoryGuard::from_limits(
            true,
            saragossa::memory_guard::MemoryLimits {
                static_cap: Some(1),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            Arc::new(move || {
                count.fetch_add(1, Relaxed);
                Some(2)
            }),
        );
        let request = |stream, guided| {
            let mut body = serde_json::json!({
                "model":"tiny", "messages":[{"role":"user","content":"JSON"}],
                "temperature":0, "max_tokens":1, "stream":stream
            });
            if guided {
                body["response_format"] = serde_json::json!({"type":"json_object"});
            }
            body
        };
        for stream in [false, true] {
            for guided in [false, true] {
                let wire = test_chat(&mut state, &request(stream, guided));
                assert_eq!(wire.matches("HTTP/1.1").count(), 1, "{wire}");
                assert_eq!(wire.matches("\"error\":").count(), 1, "{wire}");
                assert_eq!(wire.contains("insufficient memory"), !guided, "{wire}");
                assert_eq!(
                    wire.contains("structured JSON output incomplete"),
                    guided,
                    "{wire}"
                );
                if stream {
                    assert!(wire.contains("text/event-stream") && !wire.contains("[DONE]"));
                } else {
                    let status = if guided { 400 } else { 503 };
                    assert!(wire.starts_with(&format!("HTTP/1.1 {status} ")), "{wire}");
                }
                // A purge elsewhere in the process may cause an extra probe.
                assert!(probes.swap(0, Relaxed) > 0);
            }
        }
        let mut writes = 0;
        let chat = serde_json::from_value(request(true, false))?;
        let result = state.complete_streaming(chat, None, |event| {
            assert_eq!(probes.load(Relaxed), 0);
            if matches!(event, CompletionStreamEvent::Delta(_)) {
                writes += 1;
                return Err(ServeError::io(
                    "writing SSE",
                    std::io::ErrorKind::BrokenPipe.into(),
                ));
            }
            Ok(())
        });
        assert!(
            matches!(result, Err(ServeError::Io { source, .. }) if source.kind() == std::io::ErrorKind::BrokenPipe)
        );
        assert_eq!(writes, 1);
        assert!(probes.load(Relaxed) > 0);
        assert_eq!(state.loaded_count(), 1);
        Ok(())
    }

    #[test]
    fn persistent_prefix_keeps_one_reusable_frontier() {
        let mut loaded = super::json_tests::tiny_loaded_model();
        loaded.prefix_cache = BlockAwarePrefixCache::new(1, 8);
        let root = BlockHash::for_session(Some("ssd"));
        let guard = MemoryGuard::disabled();
        let make_state = |loaded: &LoadedModel| {
            loaded
                .llm
                .decoder
                .prefill_prompt_state_uncached(&[0, 1])
                .unwrap()
        };
        let state = make_state(&loaded);
        let state = loaded
            .extend_persistent_prefix(root, &[0, 1], state, &guard)
            .unwrap();
        let hit = loaded.prefix_cache.match_prefix(root, &[0, 1]).unwrap();
        assert_eq!(hit.tokens, 2);
        let generate = |state| {
            loaded
                .llm
                .decoder
                .generate_greedy_timed_from_prompt_state_with_options(
                    state,
                    Duration::ZERO,
                    4,
                    &GenerationOptions::default(),
                )
                .unwrap()
                .tokens
        };
        assert_eq!(generate(state), generate(hit.state));

        loaded.prefix_cache = BlockAwarePrefixCache::new(1, 8);
        let state = make_state(&loaded);
        let state = loaded
            .extend_persistent_prefix(root, &[0, 1, 2], state, &guard)
            .unwrap();
        assert_eq!(state.position(), 3);
        assert!(
            loaded.prefix_cache.match_prefix(root, &[0, 1, 2]).is_none(),
            "the intermediate boundary must not trigger a snapshot"
        );
    }

    /// `serve --engines N`: engines on their own threads, sharing the same Metal
    /// decoder (weights, executor), render in parallel the greedy tokens of the
    /// single engine, request by request.
    #[cfg(gpu_metal)]
    #[test]
    #[ignore = "requires a Metal device; synthetic GPU run by gpu-synthetic.yml"]
    fn engines_sharing_decoder_match_serial_greedy() {
        // Non-trivial head and attention: the tokens depend on the prefill and the
        // KV, so aliasing between engines would change the output.
        let mut weights = super::json_tests::tiny_weights();
        let mut set = |name: &str, shape: Vec<usize>, values: Vec<f32>| {
            weights.insert(
                name.to_string(),
                saragossa::Tensor::from_vec(shape, values).unwrap(),
            );
        };
        set(
            "lm_head.weight",
            vec![3, 2],
            vec![1.0, -1.0, -1.0, 1.1, 0.4, 0.3],
        );
        set(
            "layers.0.self_attn.q_proj.weight",
            vec![2, 2],
            vec![0.9, -0.4, 0.3, 1.2],
        );
        set(
            "layers.0.self_attn.k_proj.weight",
            vec![2, 2],
            vec![1.1, 0.5, -0.6, 0.8],
        );
        set(
            "layers.0.self_attn.v_proj.weight",
            vec![2, 2],
            vec![-0.7, 1.3, 0.9, 0.2],
        );
        set(
            "layers.0.self_attn.o_proj.weight",
            vec![2, 2],
            vec![1.4, -0.9, 0.6, 1.0],
        );
        let decoder = CausalDecoder::from_tensors(weights, Default::default())
            .unwrap()
            .with_metal_runtime()
            .expect("invariant: Metal runtime attached");
        let mut loaded = super::json_tests::tiny_loaded_model();
        loaded.llm_mut().decoder = decoder;
        let llm = Arc::clone(&loaded.llm);
        let prompts: Vec<Vec<usize>> = (0..4)
            .map(|k| (0..24 + 5 * k).map(|i| (i * 7 + i / 3 + k) % 3).collect())
            .collect();
        // Bits of the final prefill state (sensitive to the whole context) then
        // greedy tokens: a corrupted prefill or KV shows.
        let greedy = |prompt: &[usize]| {
            let state = llm.decoder.prefill_prompt_state_uncached(prompt).unwrap();
            let bits: Vec<u32> = state
                .final_state()
                .data()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let tokens = llm
                .decoder
                .generate_greedy_timed_from_prompt_state_with_options(
                    state,
                    Duration::ZERO,
                    12,
                    &GenerationOptions::default(),
                )
                .unwrap()
                .tokens;
            (bits, tokens)
        };
        let serial: Vec<_> = prompts.iter().map(|prompt| greedy(prompt)).collect();
        let distinct: std::collections::HashSet<_> = serial.iter().collect();
        assert!(distinct.len() > 1, "sorties indiscernables : {serial:?}");
        let start = std::sync::Barrier::new(prompts.len());
        let parallel: Vec<Vec<_>> = thread::scope(|scope| {
            let handles: Vec<_> = prompts
                .iter()
                .enumerate()
                .map(|(engine, prompt)| {
                    let (greedy, start) = (&greedy, &start);
                    scope.spawn(move || {
                        saragossa::set_scratch_engine(u32::try_from(engine + 1).unwrap());
                        start.wait();
                        (0..4).map(|_| greedy(prompt)).collect()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (expected, runs) in serial.iter().zip(&parallel) {
            for tokens in runs {
                assert_eq!(tokens, expected);
            }
        }
    }

    /// Agent turn: at turn N+1 only the new tokens are prefilled, the greedy
    /// output does not depend on the cache, and a change in the middle of the
    /// history invalidates the reuse.
    #[cfg(gpu_metal)]
    #[test]
    #[ignore = "requires a Metal device; synthetic GPU run by gpu-synthetic.yml"]
    fn agent_turn_prefills_only_new_tokens_and_matches_cold() {
        let mut loaded = super::json_tests::tiny_loaded_model();
        let llm = loaded.llm_mut();
        let decoder = std::mem::replace(
            &mut llm.decoder,
            super::json_tests::tiny_loaded_model().into_llm().decoder,
        );
        llm.decoder = decoder
            .with_metal_runtime()
            .expect("invariant: Metal runtime attached");
        loaded.prefix_cache = BlockAwarePrefixCache::new(1, 8);
        let guard = MemoryGuard::disabled();
        let history: Vec<usize> = (0..40).map(|i| (i * 7 + i / 3) % 2).collect();
        let mut next = history.clone();
        next.extend([1, 0, 1]);
        let generate = |loaded: &LoadedModel, state| {
            loaded
                .llm
                .decoder
                .generate_greedy_timed_from_prompt_state_with_options(
                    state,
                    Duration::ZERO,
                    6,
                    &GenerationOptions::default(),
                )
                .unwrap()
                .tokens
        };

        let (_, reused, _) = loaded
            .prefill_prompt_state(&history, Some("agent"), &guard)
            .unwrap();
        assert_eq!(reused, 0, "turn N cold");
        let (state, reused, _) = loaded
            .prefill_prompt_state(&next, Some("agent"), &guard)
            .unwrap();
        assert_eq!(
            reused,
            history.len(),
            "turn N+1: only the delta is prefilled"
        );
        let cold = loaded
            .llm
            .decoder
            .prefill_prompt_state_uncached(&next)
            .unwrap();
        assert_eq!(generate(&loaded, state), generate(&loaded, cold));

        let mut edited = next.clone();
        edited[history.len() / 2] ^= 1;
        let (_, reused, _) = loaded
            .prefill_prompt_state(&edited, Some("agent"), &guard)
            .unwrap();
        assert_eq!(reused, 0, "history changed: the cache must not serve");
    }

    #[test]
    fn usize_to_u64_saturating_keeps_small_values() {
        assert_eq!(usize_to_u64_saturating(42), 42);
    }

    /// An audio lane never acknowledges an eviction (it has no LLM); the main
    /// engine serves it and unblocks the requesting lane.
    #[test]
    fn only_the_main_engine_serves_lane_evictions() {
        let args = ServeArgs::parse(["--model", "alpha=/nonexistent/a"].map(String::from))
            .expect("invariant: valid args");
        let mut main = ServeState::new(&args);
        main.serve_evictions_here();
        let mut lane = main.lane_seed(1).build();
        let evictions = Arc::clone(&main.shared.weights.evictions);
        let requester = {
            let evictions = Arc::clone(&evictions);
            std::thread::spawn(move || evictions.request_and_wait(Duration::from_secs(30)))
        };
        while evictions.pending().is_none() {
            std::thread::sleep(Duration::from_millis(1));
        }
        lane.serve_evictions();
        assert!(
            evictions.pending().is_some(),
            "the lane does not acknowledge"
        );
        main.serve_evictions();
        assert!(evictions.pending().is_none());
        assert!(requester.join().expect("invariant: demandeur fini"));
    }

    #[test]
    fn matched_text_stop_returns_first_match() {
        let (_, _, matched) = completion_text(
            "abc STOP def END".into(),
            &["END".into(), "STOP".into()],
            1,
            2,
            false,
        );

        assert_eq!(matched.as_deref(), Some("STOP"));
    }
}

#[cfg(test)]
#[path = "state/template_tests.rs"]
mod template_tests;

#[cfg(test)]
#[path = "state/reference_goldens.rs"]
mod reference_goldens;
