//! Etat d'inférence longue durée du serveur local.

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
use super::streaming::{
    CompletionSink, CompletionStreamEvent, StreamTerminalError, StreamingCompletionStart,
    StreamingTextDetokenizer, TextStop,
};
use super::warmup;
use crate::RuntimeKind;

/// Réponse d'inférence prête à sérialiser en OpenAI.
#[derive(Debug)]
pub(super) struct ServedCompletion {
    /// Identifiant OpenAI du modèle.
    pub(super) model: String,
    /// Texte assistant généré.
    pub(super) content: String,
    /// Raison de fin OpenAI.
    pub(super) finish_reason: &'static str,
    /// Stop sequence textuelle qui a arrêté la génération.
    pub(super) matched_stop: Option<String>,
    /// Usage token OpenAI.
    pub(super) usage: Usage,
    /// Nombre de tokens prompt.
    pub(super) prompt_tokens: usize,
    /// Nombre de tokens repris d'un prompt déjà vu.
    pub(super) reused_prefix_tokens: usize,
    /// Timings du moteur.
    pub(super) timings: GenerationTimings,
    /// Mur total de génération.
    pub(super) total: Duration,
    /// Log-probabilités des tokens générés, si la requête les demandait.
    pub(super) logprobs: Option<Vec<LogprobEntry>>,
}

impl ServedCompletion {
    fn observed(self) -> Self {
        super::monitor::generation(&self);
        self
    }

    /// Renvoie les headers de diagnostic non standards.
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

/// Etat mutable du serveur. Les decodeurs restent vivants entre requêtes.
///
/// L'état appartient au thread moteur, celui qui l'a construit : les arènes et
/// pools scratch GPU sont `thread_local`, un décodeur appelé depuis un autre
/// thread perdrait ses buffers résidents. Sous `--engines N`, chaque moteur a
/// le sien ; les poids viennent de `shared`.
pub(super) struct ServeState {
    engine_thread: ThreadId,
    /// Poids et sessions communs aux moteurs de `--engines`.
    shared: EngineShared,
    /// Arguments du lancement, pour construire les moteurs secondaires.
    args: Arc<ServeArgs>,
    /// Dernier rechargement SIGHUP appliqué (moteurs secondaires).
    models_generation: u64,
    /// Voie audio dédiée : ne purge pas à l'inactivité les caches LLM du process.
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
    /// Construit le `ServeState` du moteur sur le thread appelant, qui devient
    /// son thread moteur.
    pub(super) fn build(self) -> ServeState {
        #[cfg(gpu_metal)]
        saragossa::set_scratch_engine(
            u32::try_from(self.engine).expect("invariant: --engines borné à 16"),
        );
        #[cfg(not(gpu_metal))]
        let _ = self.engine;
        let mut state = ServeState::for_engine(self.args, self.shared);
        state.lane = self.lane;
        state
    }
}

impl ServeState {
    /// Construit l'état à partir des chemins CLI, sans charger les poids.
    #[cfg(test)]
    pub(super) fn new(args: &ServeArgs) -> Self {
        Self::with_shared(args, EngineShared::default())
    }

    /// Construit l'état d'un moteur sur le thread appelant, ses poids venant
    /// du registre `shared` commun aux moteurs.
    pub(super) fn with_shared(args: &ServeArgs, shared: EngineShared) -> Self {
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
                .map(|model| ModelSlot::new(model, args.backend))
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

    /// Moteurs demandés par `--engines`.
    pub(super) fn engines(&self) -> usize {
        self.args.engines
    }

    /// De quoi construire le moteur secondaire `engine` sur son propre thread.
    pub(super) fn engine_seed(&self, engine: usize) -> EngineSeed {
        EngineSeed {
            args: Arc::clone(&self.args),
            shared: self.shared.clone(),
            engine,
            lane: false,
        }
    }

    /// Graine d'une voie audio dédiée, sur le scratch Metal `engine`.
    pub(super) fn lane_seed(&self, engine: usize) -> EngineSeed {
        EngineSeed {
            lane: true,
            ..self.engine_seed(engine)
        }
    }

    /// Voies audio à ouvrir : (STT ou diarisation, TTS) configurés ; le
    /// parsing refuse déjà une modalité absente de la compilation. `enabled`
    /// à faux (`SARAGOSSA_SERVE_AUDIO_LANES=0`) n'en ouvre aucune.
    pub(super) fn audio_lanes_with(&self, enabled: bool) -> (bool, bool) {
        let args = &*self.args;
        (
            enabled && (args.stt_model.is_some() || args.diar_model.is_some()),
            enabled && args.tts_model.is_some(),
        )
    }

    /// Compte le job courant d'une voie audio (`None` hors voie).
    pub(super) fn lane_busy(&self) -> Option<super::shared::LaneBusy> {
        self.lane
            .then(|| super::shared::LaneBusy::enter(&self.shared.lanes_busy))
    }

    /// Sert, entre deux jobs, les évictions demandées par une voie audio
    /// refusée par la garde mémoire : le LLM le moins récent est déchargé.
    pub(super) fn serve_evictions(&mut self) {
        // Une voie n'a pas de LLM : acquitter à sa place tromperait la demande.
        if self.lane {
            return;
        }
        let evictions = Arc::clone(&self.shared.weights.evictions);
        let Some(upto) = evictions.pending() else {
            return;
        };
        if let Some(id) = self.evict_lru_model(None) {
            eprintln!("saragossa serve evicted model={id} reason=voie-audio");
        }
        evictions.acknowledge(upto);
    }

    /// Le thread courant (moteur principal) sert les évictions des voies.
    pub(super) fn serve_evictions_here(&self) {
        self.shared.weights.evictions.serve_from_current_thread();
    }

    /// Aucune voie audio n'a de job en cours.
    pub(super) fn lanes_idle(&self) -> bool {
        self.shared
            .lanes_busy
            .load(std::sync::atomic::Ordering::Acquire)
            == 0
    }

    /// Ordre des morceaux STT streamés, commun aux moteurs.
    pub(super) fn stt_order(&self) -> Arc<super::shared::SttOrder> {
        Arc::clone(&self.shared.stt_order)
    }

    /// Pose (ou rend, avec `None`) le tour STT du job en cours.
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

    /// Renvoie le plafond serveur du budget de génération.
    pub(super) fn max_tokens_cap(&self) -> usize {
        super::reload::max_tokens_cap(self.max_tokens_cap)
    }

    /// Renvoie l'état audio mutable pour les endpoints STT/TTS.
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

    /// Renvoie l'état embeddings mutable pour l'endpoint `/v1/embeddings`.
    #[cfg(feature = "embed")]
    pub(super) fn embeddings_mut(&mut self) -> &mut EmbeddingsState {
        self.assert_engine_thread();
        &mut self.embeddings
    }

    /// Renvoie l'état des endpoints `/v1/decide` et `/v1/systemone`.
    #[cfg(feature = "decision")]
    pub(super) fn decision_mut(&mut self) -> &mut DecisionState {
        self.assert_engine_thread();
        &mut self.decision
    }

    /// Compte avec le template de génération sans ouvrir les poids ni le décodeur.
    pub(super) fn count_tokens(&self, request: &ChatCompletionRequest) -> ServeResult<usize> {
        let slot = self
            .models
            .iter()
            .find(|slot| slot.id == request.model)
            .ok_or_else(|| ServeError::UnknownModel(request.model.clone()))?;
        if let Some(loaded) = &slot.loaded {
            return Ok(loaded.prompt_encoding(request)?.tokens.len());
        }
        let config = saragossa::ModelConfig::from_file(slot.path.join("config.json"))?;
        let tokenizer = saragossa::RustTokenizer::from_file(slot.path.join("tokenizer.json"))?;
        Ok(encode_chat_prompt(&config, &tokenizer, request)?.len())
    }

    /// Choisit le même parseur que Chat sans charger les poids.
    pub(super) fn response_output_parser(
        &self,
        request: &ChatCompletionRequest,
    ) -> ServeResult<Option<super::tool_output::ToolOutputParser>> {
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

    /// Charge tous les modèles configurés.
    pub(super) fn preload(&mut self) -> ServeResult<()> {
        for index in 0..self.models.len() {
            self.ensure_loaded_index(index)?;
        }
        Ok(())
    }

    /// Identifiants exposés par `/v1/models`, figés au démarrage : les threads
    /// de connexion servent cette route sans toucher à l'état moteur.
    pub(super) fn model_ids(&self) -> Vec<String> {
        self.models.iter().map(|model| model.id.clone()).collect()
    }

    /// Remplace la liste des modèles (rechargement SIGHUP). Un modèle de même
    /// alias et chemin garde son slot et ses poids ; un retrait ou une
    /// modification décharge l'ancien, un ajout reste paresseux (chargé par
    /// `ensure_loaded_index` à la 1re requête). Appelé entre deux requêtes sur
    /// le thread moteur : rien n'utilise donc les modèles déchargés.
    pub(super) fn set_models(&mut self, wanted: &[ServeModelConfig]) {
        self.assert_engine_thread();
        let mut old = std::mem::take(&mut self.models);
        self.models = wanted
            .iter()
            .map(|model| {
                match old
                    .iter()
                    .position(|slot| slot.id == model.id && slot.path == model.path)
                {
                    Some(index) => old.swap_remove(index),
                    None => ModelSlot::new(model, self.backend),
                }
            })
            .collect();
        for slot in old {
            eprintln!(
                "saragossa serve retiré model={} loaded={}",
                slot.id,
                slot.loaded.is_some()
            );
        }
    }

    /// NOTE: `catch_unwind` ne couvre pas une panique entre la création d'un
    /// encodeur Metal et son `endEncoding`, ni un `Drop` qui panique pendant
    /// l'unwind (abandon du processus) : l'invalidation reste au mieux.
    ///
    /// Abandonne tous les poids chargés après une panique du moteur ; les
    /// slots se rechargent à la prochaine requête.
    pub(super) fn invalidate_models(&mut self) {
        for slot in &mut self.models {
            slot.loaded = None;
            #[cfg(gpu_metal)]
            {
                slot.olala = None;
            }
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
            "invariant: ServeState n'est utilisé que sur le thread moteur"
        );
    }

    /// Exécute une complétion chat OpenAI.
    pub(super) fn complete(
        &mut self,
        request: ChatCompletionRequest,
        session_key: Option<&str>,
    ) -> ServeResult<ServedCompletion> {
        let max_tokens_cap = self.max_tokens_cap();
        let max_tokens = request.validate(max_tokens_cap)?;
        if let Some(index) = self.olala_index(&request.model)? {
            return self.complete_olala(index, &request, max_tokens, &mut |_| Ok(()));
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
            .ok_or_else(|| ServeError::args(format!("modèle {model_id} absent après chargement")))?
            .complete(request, max_tokens, session_key, &memory_guard)?;
        self.enforce_memory_budget(0, Some(index))?;
        Ok(completion)
    }

    /// Exécute une complétion chat en envoyant les deltas via `on_event`.
    pub(super) fn complete_streaming(
        &mut self,
        request: ChatCompletionRequest,
        session_key: Option<&str>,
        mut on_event: impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<ServedCompletion> {
        let max_tokens_cap = self.max_tokens_cap();
        let max_tokens = request.validate(max_tokens_cap)?;
        if let Some(index) = self.olala_index(&request.model)? {
            return self.complete_olala(index, &request, max_tokens, &mut on_event);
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
            .ok_or_else(|| ServeError::args(format!("modèle {model_id} absent après chargement")))?
            .complete_streaming(
                request,
                max_tokens,
                session_key,
                &memory_guard,
                &mut on_event,
            )?;
        self.enforce_memory_budget(0, Some(index))?;
        Ok(completion)
    }

    /// Le modèle `model` peut-il servir un lot multi-flux dense ? Le charge au
    /// besoin, comme la complétion qui suit ; une erreur de chargement rend
    /// `false` et sera rapportée par le chemin solo.
    pub(super) fn batch_ready(&mut self, model: &str) -> bool {
        let Some(index) = self.models.iter().position(|slot| slot.id == model) else {
            return false;
        };
        self.ensure_loaded_index(index).is_ok()
            && self.models[index]
                .loaded
                .as_ref()
                .is_some_and(|loaded| loaded.llm.decoder.lightbatch_multi_dense_ready())
    }

    /// Exécute un lot de complétions chat streamées greedy d'un même modèle.
    /// `sinks[i]` reçoit les événements de `requests[i]` puis est terminé ;
    /// l'issue `Err` d'un client n'a pas encore été écrite, l'appelant envoie
    /// l'erreur HTTP.
    ///
    /// Les requêtes sont découpées en sous-lots consécutifs qui tiennent dans
    /// la garde mémoire ; un sous-lot d'une requête prend le chemin solo
    /// inchangé (MTP). Rend aussi le nombre de pas multi-flux dense encodés.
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
                    .ok_or_else(|| ServeError::args(format!("modèle {model} absent")))?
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
                // NOTE: seul dans son sous-lot (mémoire) : chemin solo inchangé,
                // sans session. Une requête-session n'arrive ici que si le solo
                // la servirait en MTP, qui ignore la session (cf. `batch_chat`).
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
            multi_steps += steps;
            for (slot, outcome) in slots.into_iter().zip(outcomes) {
                results[slot] = Some(outcome);
            }
        }
        if let Err(error) = self.enforce_memory_budget(0, Some(index)) {
            eprintln!("saragossa serve batch garde mémoire après lot: {error}");
        }
        let results = results
            .into_iter()
            .map(|result| {
                result.unwrap_or_else(|| Err(ServeError::Batch("requête non traitée".to_string())))
            })
            .collect();
        (results, multi_steps)
    }

    /// Le modèle `model` est-il chargé avec son decode MTP actif ? Ne charge
    /// rien : un modèle absent répond `false`.
    pub(super) fn model_routes_mtp(&self, model: &str) -> bool {
        self.models
            .iter()
            .find(|slot| slot.id == model)
            .and_then(|slot| slot.loaded.as_ref())
            .is_some_and(|loaded| loaded.llm.mtp_active)
    }

    /// Choisit le parseur commun aux API selon la famille réellement chargée.
    pub(super) fn output_parser(
        &mut self,
        request: &ChatCompletionRequest,
    ) -> ServeResult<Option<super::tool_output::ToolOutputParser>> {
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
            .ok_or_else(|| ServeError::Http("modèle non chargé".into()))?;
        output_parser_for_config(&loaded.llm.assets.config, request)
    }

    /// Vrai si `model` est un modèle Olala, servi par sa session résidente
    /// hors du `CausalDecoder` (ni lot, ni cache de préfixe serveur).
    pub(super) fn is_olala_model(&self, model: &str) -> bool {
        self.models
            .iter()
            .find(|slot| slot.id == model)
            .is_some_and(|slot| slot.is_olala)
    }

    /// Indice du slot Olala `model`, chargé au besoin ; `None` hors Olala.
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
            self.models[index].olala = Some(Box::new(chat));
            eprintln!(
                "saragossa serve loaded model={} family=olala in_ms={}",
                self.models[index].id,
                started.elapsed().as_millis()
            );
        }
        Ok(Some(index))
    }

    /// Complétion Olala : rendu `olala.rs`, session résidente, texte à
    /// marqueurs de canal (découpé par le parseur Olala de la route).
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
                "olala : logprobs, response_format, stop et n > 1 non pris en charge".into(),
            ));
        }
        let messages = request.template_messages();
        let tools: Vec<String> = request
            .active_tools()?
            .iter()
            .map(|tool| tool.json.clone())
            .collect();
        let effort = (request.enable_thinking()? == Some(false)).then_some("none");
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
            .ok_or_else(|| ServeError::args(format!("modèle {model} absent après chargement")))?;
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
        })?;
        if let Some(error) = failure {
            return Err(error);
        }
        if !start_sent {
            on_event(CompletionStreamEvent::Start(&start(&model)))?;
        }
        Ok(ServedCompletion {
            model,
            finish_reason: if out.stopped { "stop" } else { "length" },
            matched_stop: None,
            usage: Usage::new(prompt_tokens, out.tokens.len()),
            prompt_tokens,
            reused_prefix_tokens: 0,
            timings: GenerationTimings {
                prefill: out.prefill,
                decode: out.decode,
                decode_tokens: out.tokens.len(),
            },
            total: started.elapsed(),
            logprobs: None,
            content: out.text,
        }
        .observed())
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
        // NOTE: tout appel décodeur LLM passe par ici, chargé ou non.
        self.assert_engine_thread();
        if self.models[index].loaded.is_some() {
            return Ok(());
        }
        self.enforce_model_pool_limit(index);
        let started = Instant::now();
        let weights = self.shared.weights.clone();
        let path = self.models[index].path.clone();
        // Des poids déjà tenus par un autre moteur sont rattachés sans
        // admission ; sinon admission et chargement se font sous le verrou du
        // registre, à l'abri d'un chargement concurrent.
        let alias = self.models[index].id.clone();
        let llm = weights.get_or_load_alias("llm", &path, &alias, || {
            let additional = self.models[index].estimated_model_bytes();
            self.enforce_memory_budget(additional, Some(index))?;
            let slot = &self.models[index];
            load_shared_llm(&slot.id, &slot.path, slot.backend, &weights.memory_guard)
        })?;
        self.models[index].attach(llm);
        eprintln!(
            "saragossa serve loaded model={} in_ms={}",
            self.models[index].id,
            started.elapsed().as_millis()
        );
        Ok(())
    }

    /// Décharge tous les modèles (poids, arènes, KV, caches de préfixe en RAM)
    /// après `secs` secondes d'inactivité ; le prochain job les recharge. LLM,
    /// STT, TTS, diarisation et embeddings sont déchargés ; les sessions STT
    /// survivent (sans poids) et le cache de préfixe SSD reste sur disque. Les
    /// modèles `--preload` ne sont pas exemptés.
    pub(super) fn unload_idle(&mut self, secs: u64) {
        self.assert_engine_thread();
        let started = Instant::now();
        let before = process_footprint_bytes();
        let mut any = self.loaded_count() > 0;
        for slot in &mut self.models {
            slot.loaded = None;
            #[cfg(gpu_metal)]
            {
                slot.olala = None;
            }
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
        // Les purgeables du process servent aussi les autres moteurs : seul le
        // moteur unique les vide à l'inactivité (la pression mémoire purge
        // toujours).
        if !any || self.engines() > 1 || self.lane {
            return;
        }
        // Les purgeables (caches de préfixe des décodeurs, talker TTS compris)
        // servent aussi les voies audio : la purge d'inactivité s'arrête dès
        // qu'une voie travaille. ponytail: un job de voie qui démarre pendant
        // un `purge_one` voit au plus une entrée purgée (sous verrou du cache).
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
        eprintln!(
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
            .filter(|(_, model)| model.loaded.is_some())
            .filter(|(_, model)| {
                model
                    .loaded
                    .as_ref()
                    .is_some_and(|loaded| loaded.prefix_cache_bytes() > 0)
            })
            .min_by_key(|(_, model)| model.last_used)
            .map(|(index, _)| index)?;
        let loaded = self.models[index].loaded.as_mut()?;
        let bytes = loaded.evict_prefix_block()?;
        eprintln!(
            "saragossa serve evicted prefix block model={} bytes={}",
            self.models[index].id, bytes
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
        self.models[index].loaded = None;
        #[cfg(gpu_metal)]
        {
            self.models[index].olala = None;
        }
        eprintln!("saragossa serve evicted model={id} reason=lru-memory");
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
        // Cache de préfixe du décodeur (chemin MTP) et autres purgeables du
        // process : sans eux, une requête MTP échouait alors qu'ils étaient
        // libérables.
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
    path: PathBuf,
    backend: RuntimeKind,
    loaded: Option<LoadedModel>,
    /// Session Olala résidente (famille servie hors `CausalDecoder`).
    #[cfg(gpu_metal)]
    olala: Option<Box<saragossa::olala_chat::OlalaChat>>,
    /// Famille Olala, lue une fois dans `config.json` à la création du slot.
    is_olala: bool,
    last_used: u64,
    estimated_model_bytes: u64,
}

impl ModelSlot {
    fn new(model: &ServeModelConfig, backend: RuntimeKind) -> Self {
        Self {
            id: model.id.clone(),
            path: model.path.clone(),
            backend,
            loaded: None,
            #[cfg(gpu_metal)]
            olala: None,
            is_olala: saragossa::olala_chat::is_olala_model_dir(&model.path),
            last_used: 0,
            estimated_model_bytes: 0,
        }
    }

    /// Poids présents en mémoire : `CausalDecoder` ou session Olala.
    fn is_occupied(&self) -> bool {
        #[cfg(gpu_metal)]
        if self.olala.is_some() {
            return true;
        }
        self.loaded.is_some()
    }

    /// Occupation estimée ; Olala garde ses poids hors experts en f32 sur GPU,
    /// au-delà de la taille du fichier.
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

    /// Rattache au slot des poids chargés ou partagés ; caches neufs.
    fn attach(&mut self, llm: Arc<SharedLlm>) {
        self.loaded = Some(LoadedModel {
            id: self.id.clone(),
            llm,
            json_token_catalog: OnceLock::new(),
            schema_token_catalog: OnceLock::new(),
            prefix_cache: BlockAwarePrefixCache::from_runtime_flags(),
        });
    }
}

/// Charge et chauffe les poids d'un modèle LLM ; une fois par process.
fn load_shared_llm(
    id: &str,
    path: &Path,
    backend: RuntimeKind,
    memory_guard: &MemoryGuard,
) -> ServeResult<SharedLlm> {
    eprintln!(
        "saragossa serve loading model={} path={}",
        id,
        path.display()
    );
    let preset = saragossa::runtime_preset_for_model_dir(path);
    let assets = ModelAssets::load_local(path)?;
    let mut decoder = load_decoder_with_runtime(&assets, backend, memory_guard)?;
    let mtp_active = mtp::active_for(&assets, backend);
    if mtp_active {
        let path = assets.mtp.path.as_ref().ok_or_else(|| {
            ServeError::args(format!("modèle {} qualifié MTP sans chemin de sidecar", id))
        })?;
        decoder = decoder.with_mtp_weights(&assets.mtp)?;
        eprintln!(
            "saragossa serve MTP actif model={} sidecar={} max_draft={}",
            id,
            path.display(),
            mtp::max_draft_tokens()
        );
    }
    // Le drafter n'est joignable que par le chemin MTP : inutile sans lui.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    if mtp_active {
        decoder = decoder.with_dflash_draft_auto(&assets)?;
        if let Some(draft) = decoder.dflash_draft() {
            eprintln!(
                "saragossa serve drafter DFlash actif model={} block_size={} quant_bits={:?}",
                id,
                draft.info.block_size,
                draft.quant.map(|quant| quant.bits)
            );
        }
    }
    warmup::decoder(&mut decoder, &assets, backend, id)?;
    if mtp_active {
        warmup::mtp_decoder(&decoder, &assets, backend, id)?;
    }
    Ok(SharedLlm {
        assets,
        decoder,
        preset,
        mtp_active,
    })
}

/// Poids et métadonnées d'un modèle LLM, partagés entre moteurs par
/// le registre `SharedWeights` : la génération ne prend que `&self`.
struct SharedLlm {
    assets: ModelAssets,
    decoder: CausalDecoder,
    preset: Option<RuntimePreset>,
    mtp_active: bool,
}

/// Modèle chargé d'un moteur : poids partagés, caches propres au moteur.
struct LoadedModel {
    id: String,
    llm: Arc<SharedLlm>,
    /// Catalogue des bytes par token, bâti paresseusement à la 1ʳᵉ requête
    /// `json_object`/`json_lines` : un déploiement texte pur ne paie jamais le
    /// décodage du vocab entier ni son étape faillible au chargement.
    json_token_catalog: OnceLock<Arc<JsonTokenCatalog>>,
    schema_token_catalog: OnceLock<Arc<SchemaTokenCatalog>>,
    prefix_cache: BlockAwarePrefixCache,
}

struct PromptEncoding {
    tokens: Vec<usize>,
}

/// Requête chat validée et encodée, prête pour le solo ou un lot.
struct PreparedRequest {
    tokens: Vec<usize>,
    options: GenerationOptions,
    stop_texts: Vec<String>,
    response_format: ResponseFormatMode,
    max_tokens: usize,
}

/// Etat de streaming d'un flux du lot, possédé par ce flux.
struct BatchFlux<'a> {
    detokenizer: StreamingTextDetokenizer<'a>,
    tokens: Vec<usize>,
    first_token: Option<Instant>,
    started: bool,
    /// Issue du client, posée dès que son flux s'arrête.
    outcome: Option<ServeResult<()>>,
}

/// Nombre de requêtes en tête de `rest` dont la somme des octets estimés tient
/// sous la garde mémoire ; au moins une (le solo garde sa propre garde).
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

/// Etiquettes du journal de complétion.
struct CompletionPath {
    prefix_cache: &'static str,
    decode_path: &'static str,
    streaming: bool,
    /// Compteurs spéculatifs (MTP ou DFlash) ; `None` en AR.
    speculative: Option<saragossa::SpeculativeStats>,
}

/// `dflash` quand le drafter DFlash a servi la requête, sinon `mtp` ou `ar`.
fn speculative_decode_path(stats: Option<&saragossa::SpeculativeStats>) -> &'static str {
    match stats {
        Some(stats) if stats.dflash_tours.is_some() => "dflash",
        Some(_) => "mtp",
        None => "ar",
    }
}

/// Suffixe ` spec_proposed=… spec_accepted=…` du journal, plus ` spec_tours=…`
/// (un draft + une vérification) en DFlash ; vide en AR.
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
    /// Poids modifiables d'un modèle de test, seul détenteur de son `Arc`.
    #[cfg(test)]
    fn llm_mut(&mut self) -> &mut SharedLlm {
        Arc::get_mut(&mut self.llm).expect("invariant: modèle de test non partagé")
    }

    #[cfg(test)]
    fn into_llm(self) -> SharedLlm {
        Arc::try_unwrap(self.llm)
            .ok()
            .expect("invariant: modèle de test non partagé")
    }

    /// Le solo sert-il `request` en MTP ? Même règle en non-stream et stream.
    fn routes_mtp(&self, request: &ChatCompletionRequest, prepared: &PreparedRequest) -> bool {
        let sampled = mtp::sampled_for(&self.llm.assets.config);
        // NOTE: logprobs forcent l'AR : les valeurs viennent de la ligne de
        // logits de la cible à chaque pas, sans passer par la vérification.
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
        let _disk_session = saragossa::decoder::PrefixDiskSession::enter(session_key);
        let prepared = self.prepare(&request, max_tokens)?;
        let PreparedRequest {
            tokens: prompt_tokens_ids,
            options,
            stop_texts,
            ..
        } = &prepared;
        let token_constraint = options.token_constraint.clone();
        let started = Instant::now();
        let use_mtp = self.routes_mtp(&request, &prepared);
        let mut logprobs = None;
        let (output, reused_prefix_tokens, prefix_cache, speculative) = if use_mtp {
            // NOTE: v1 MTP assume son propre prefill via le prefix-cache du
            // décodeur (longest-prefix + extension). Il by-passe donc les
            // snapshots par blocs de serve pour ces seules requêtes greedy
            // non guidées ; le chemin AR reste strictement inchangé.
            let mut text_stop = TextStop::new(&self.llm.assets, stop_texts, max_tokens);
            let output = self.llm.decoder.generate_greedy_mtp_routed(
                prompt_tokens_ids,
                max_tokens,
                options,
                mtp::max_draft_tokens(),
                request.allows_dflash(),
                |token| text_stop.push(token),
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
            // TODO: Câbler une annulation non-stream quand serve aura un signal partagé fiable.
            // Sans stop texte, la variante sans callback garde le decode pipeliné.
            let output = if let Some(top) = request.logprobs_top() {
                let mut text_stop = TextStop::new(&self.llm.assets, stop_texts, max_tokens);
                let (output, entries) = self.llm.decoder.generate_with_logprobs_from_prompt_state(
                    prompt_state,
                    prefill,
                    max_tokens,
                    options,
                    top,
                    |entry| text_stop.push(entry.token),
                )?;
                text_stop.finish()?;
                logprobs = Some(self.logprob_entries(&entries)?);
                output
            } else if stop_texts.is_empty() {
                self.llm
                    .decoder
                    .generate_greedy_timed_from_prompt_state_with_options(
                        prompt_state,
                        prefill,
                        max_tokens,
                        options,
                    )?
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
                        |token| text_stop.push(token),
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
        let _disk_session = saragossa::decoder::PrefixDiskSession::enter(session_key);
        let prepared = self.prepare(&request, max_tokens)?;
        let PreparedRequest {
            tokens: prompt_tokens_ids,
            options,
            stop_texts,
            ..
        } = &prepared;
        let prompt_tokens = prompt_tokens_ids.len();
        let token_constraint = options.token_constraint.clone();
        let started = Instant::now();
        let use_mtp = self.routes_mtp(&request, &prepared);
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
            // NOTE: comme le non-stream, MTP préremplit via le cache longest-prefix
            // du décodeur et by-passe les snapshots serve v1. Le callback observe
            // uniquement les tokens committés, puis le detokenizer existant garde
            // l'exacte même politique de stops et de texte visible.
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
                    if !stream_started {
                        let start = StreamingCompletionStart {
                            model: self.id.clone(),
                            prompt_tokens,
                            // NOTE: le hit MTP n'est connu qu'en fin de génération ;
                            // l'en-tête reste à 0, le journal de fin le porte.
                            reused_prefix_tokens: 0,
                            // Le callback MTP commence après son prefill interne.
                            // Cette mesure inclut au plus le premier pas verify.
                            prefill: started.elapsed(),
                        };
                        if let Err(error) = on_event(CompletionStreamEvent::Start(&start)) {
                            stream_error = Some(error);
                            return false;
                        }
                        stream_started = true;
                    }
                    // Stop texte vu sans séquence d'ids terminée (découpe
                    // différente) : le decode s'arrête là aussi.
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
                .ok_or_else(|| ServeError::args("état de prompt AR absent avant decode"))?;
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
                        .ok_or_else(|| ServeError::args("état de prompt AR absent avant decode"))?,
                    prefill,
                    max_tokens,
                    options,
                    |token| {
                        if stream_error.is_some() {
                            return false;
                        }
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
        if !stream_started {
            let start = StreamingCompletionStart {
                model: self.id.clone(),
                prompt_tokens,
                reused_prefix_tokens,
                prefill: output.timings.prefill,
            };
            on_event(CompletionStreamEvent::Start(&start))?;
        }
        if let Some(error) = stream_error {
            return Err(error);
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

    /// Valide et encode une requête chat : stops, prompt, options.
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

    /// Texte final, raison de fin et journal d'une génération terminée.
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
        let decoded = strip_empty_think(super::streaming::decode_completion_tokens(
            &self.llm.assets,
            &generated,
        )?);
        let matched_stop = matched_text_stop(&decoded, &prepared.stop_texts);
        // La fermeture racine termine json_object même lorsqu'elle consomme
        // le dernier token du budget : aucun pas supplémentaire pour EOS
        // n'est alors disponible. Une frontière NDJSON reste prolongeable.
        let completed_json_object = matches!(
            prepared.response_format,
            ResponseFormatMode::JsonObject | ResponseFormatMode::JsonSchema
        ) && prepared
            .options
            .token_constraint
            .as_ref()
            .is_some_and(|constraint| constraint.is_finished());
        let finish_reason = if output.tokens.len() >= prepared.max_tokens
            && matched_stop.is_none()
            && !completed_json_object
        {
            "length"
        } else {
            "stop"
        };
        let content = strip_text_stops(decoded, &prepared.stop_texts);
        eprintln!(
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
        }
        .observed())
    }

    /// Décode `streams` ensemble par le light-batch (pas multi-flux dense si
    /// éligible) et termine chaque client ; rend aussi le nombre de pas multi.
    ///
    /// NOTE: le prefill passe par le cache longest-prefix du décodeur, comme
    /// MTP, pas par les snapshots par blocs de serve (les requêtes avec
    /// session restent en solo, sauf celles que le solo servirait en MTP).
    fn complete_lightbatch(
        &self,
        streams: &[&PreparedRequest],
        sinks: &mut [&mut Box<dyn CompletionSink + '_>],
    ) -> (Vec<ServeResult<()>>, usize) {
        let prompts: Vec<Vec<usize>> = streams.iter().map(|stream| stream.tokens.clone()).collect();
        let budgets: Vec<usize> = streams.iter().map(|stream| stream.max_tokens).collect();
        let stop_ids = streams[0].options.stop_token_ids.clone();
        // Tokens d'arrêt et stops texte sont vus par flux dans `drive_batch` :
        // le light-batch rend chaque token, qui finalise son flux sur-le-champ.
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

    /// Distribue les tokens de `generate` aux flux : SSE, stops, puis issue de
    /// chaque client dès que SON flux s'arrête (token d'arrêt, stop texte,
    /// budget, client parti). Une erreur de `generate` ne touche que les flux
    /// encore actifs.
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
        let generated = generate(&mut on_token);
        let multi_steps = match &generated {
            Ok(steps) => *steps,
            Err(_) => 0,
        };
        eprintln!(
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
                    // Le light-batch s'est arrêté sans token final pour ce
                    // flux : on le termine avec ce qu'il a produit.
                    Ok(_) => self.finish_flux(flux, sink, stream, started),
                    Err(error) => {
                        let message = error.to_string();
                        if flux.started {
                            let terminal = StreamTerminalError {
                                message: &message,
                                error_type: "server_error",
                            };
                            let _ = sink.event(CompletionStreamEvent::TerminalError(&terminal));
                        }
                        sink.finish(Err(ServeError::Batch(message)))
                    }
                }
            })
            .collect();
        (outcomes, multi_steps)
    }

    /// Envoie le début de réponse d'un flux s'il n'est pas encore parti.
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
            // Les prefills de tout le lot précèdent le premier token.
            prefill,
        };
        sink.event(CompletionStreamEvent::Start(&start))?;
        flux.started = true;
        Ok(())
    }

    /// Termine un client : texte final, `finish_reason`, usage, journal et
    /// fin de réponse SSE.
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

    /// Majorant des octets propres à un flux du lot : K/V des couches
    /// full-attention en f32 (le decode passe en bf16 au-delà d'un seuil de
    /// contexte, la borne surestime alors), état récurrent des couches
    /// linear-attention et une marge fixe pour le scratch par flux.
    ///
    /// ponytail: estimation analytique, pas une mesure de l'arène ; la
    /// remplacer par la taille réelle de l'arène si la garde se montre fausse.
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

    /// [`Self::prefill_prompt_state`] avec une réserve K/V pour la queue du
    /// prompt (moins d'un bloc) et `max_tokens` : l'arène de decode adopte
    /// alors le K/V du prefill au lieu de le recopier.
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
        // Plafond flint vérifié avant toute recherche ou construction de
        // blocs : sinon les blocs complets seraient préremplis pour rien.
        self.llm
            .decoder
            .ensure_prompt_within_prefill_cap(tokens.len())?;
        // NOTE: l'extension en lignes coûte ~2,3× un prefill à froid par token
        // (29k étendus en 127 s contre 32k à froid en 63 s, 27B) : sans prefill
        // résident, un hit qui couvre moins de la moitié des blocs est ignoré.
        let cheap_extend = self
            .llm
            .decoder
            .prefix_extend_as_cheap_as_cold(tokens.len());
        // NOTE: serve utilise les APIs uncached/extend ; le cache interne du
        // décodeur reste hors chemin pour éviter un partage inter-session.
        if !prefix_blocks_usable(self.llm.assets.config.is_flint(), cheap_extend) {
            let state = self.llm.decoder.prefill_prompt_state_uncached(tokens)?;
            return Ok((state, 0, started.elapsed()));
        }

        let block_tokens = self.prefix_cache.block_tokens();
        // Queue effective du décodeur (alignement et seuil du prolongement
        // résident) : elle passe par le prefill résident, comme les mêmes
        // positions d'un prefill à froid, et non par l'extension en lignes.
        let tail = self
            .llm
            .decoder
            .prefix_resume_align()
            .filter(|(align, _)| cheap_extend && block_tokens % align == 0)
            .map_or(0, |(_, tail)| tail);
        let full_block_tokens = tokens.len().saturating_sub(tail) / block_tokens * block_tokens;
        let root = BlockHash::for_session(session_key);
        let hit = self
            .prefix_cache
            .match_prefix(root, tokens)
            .filter(|hit| cheap_extend || hit.tokens.saturating_mul(2) >= full_block_tokens);
        let minimum = hit
            .as_ref()
            .map_or(0, |hit| hit.tokens)
            .max(if cheap_extend {
                0
            } else {
                full_block_tokens.div_ceil(2).saturating_sub(1)
            });
        let persistent = self.llm.decoder.load_persistent_prefix(
            &tokens[..full_block_tokens],
            block_tokens,
            minimum,
        )?;
        let reused_prefix_tokens = persistent.as_ref().map_or_else(
            || hit.as_ref().map_or(0, |hit| hit.tokens),
            CausalDecoderPromptState::position,
        );

        // NOTE: une seule frontière mémorisée par prompt, la dernière complète.
        // Un snapshot par bloc partageait l'Arc du KV avec l'état vivant : chaque
        // extension recopiait tout le préfixe, soit O(n²) retenu (~65 Gio en 16k).
        // ponytail: un préfixe commun plus court que le prompt servi (prompt
        // système partagé) n'est réutilisé que s'il a été servi seul ; ajouter
        // une frontière déclarée (fin du message système) si ce cas compte.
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
            self.llm
                .decoder
                .extend_prompt_state(&mut state, &tokens[hit.tokens..full_block_tokens])?;
            // Prolongement qui a recopié tout le K/V dans un buffer neuf : les
            // blocs de la session qui tiennent l'ancien buffer retiendraient une
            // seconde copie complète de la conversation à chaque tour. Retirés
            // avant la garde mémoire, pour ne pas évincer d'autres sessions.
            let live_kv = kv_allocations(&state);
            if !hit_kv.is_empty() && hit_kv.is_disjoint(&live_kv) {
                self.prefix_cache.remove_superseded(root, &hit_kv, &live_kv);
            }
            state
        } else if full_block_tokens > 0 {
            self.llm
                .decoder
                .prefill_prompt_state_uncached(&tokens[..full_block_tokens])?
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

    /// La relecture possède déjà sa récurrence Metal indépendante. La garder
    /// vivante évite snapshot + restauration ; seule l'entrée RAM est copiée.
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
        // Une frontière prolongée sera mémorisée une seule fois par l'appelant.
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
        // Le snapshot partage les segments KV de l'état vivant, déjà en mémoire :
        // un second passage sur le même `seen` ne compte que le reste.
        let mut seen = std::collections::HashSet::new();
        state.estimated_cpu_bytes_unseen(&mut seen);
        let additional = usize_to_u64_saturating(
            state
                .estimated_cpu_bytes_unseen(&mut seen)
                .saturating_add(metal.estimated_bytes()),
        );
        while memory_guard.projection_over_limit(additional).is_some() {
            if self.prefix_cache.evict_lru_block().is_none() {
                eprintln!(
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
        // En cas de course, `set` échoue et on réutilise la valeur déjà
        // installée (le catalogue est immutable, les deux builds sont égaux).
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

/// Prétraitement partagé : aucune ressource du décodeur ni poids requis.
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
    // NOTE: les poids sont admis par `enforce_memory_budget` avant l'appel ;
    // la garde partagée attachée budgète ensuite le K/V du prompt et l'arène,
    // en voyant les réservations des autres moteurs et des voies audio.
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
        "backend metal indisponible dans ce build — recompile avec --features metal",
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
            "stop n'est pas supporté avec response_format {format}"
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
        "structured output JSON incomplet avant la fin du budget max_tokens",
    ))
}

/// Le cache de préfixe par blocs de serve est-il utilisable pour ce modèle ?
///
/// NOTE: flint n'étend un reliquat de bloc ou le suffixe d'un hit que par le
/// prefill résident prolongé (`resident_extend`), dès un token ; sans lui,
/// l'extension passerait par le forward CPU per-op (~0,6 s par token) et son
/// prompt entier reste au prefill à froid, sans blocs.
fn prefix_blocks_usable(flint: bool, resident_extend: bool) -> bool {
    serve_prefix_cache_enabled() && (!flint || resident_extend)
}

fn strip_empty_think(text: String) -> String {
    text.strip_prefix(saragossa::QWEN_EMPTY_THINK_BLOCK)
        .map_or(text.clone(), ToString::to_string)
}

fn strip_text_stops(text: String, stop_texts: &[String]) -> String {
    let Some(index) = stop_texts
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
    else {
        return text;
    };
    text[..index].to_string()
}

fn matched_text_stop(text: &str, stop_texts: &[String]) -> Option<String> {
    stop_texts
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop).map(|index| (index, stop)))
        .min_by_key(|(index, _)| *index)
        .map(|(_, stop)| stop.clone())
}

fn tokens_to_usize(ids: &[u32]) -> ServeResult<Vec<usize>> {
    ids.iter()
        .copied()
        .map(|id| {
            usize::try_from(id).map_err(|_| {
                ServeError::args(format!("token id hors plage pour cette plateforme: {id}"))
            })
        })
        .collect()
}

fn tokens_to_u32(ids: &[usize]) -> ServeResult<Vec<u32>> {
    ids.iter()
        .copied()
        .map(|id| {
            u32::try_from(id)
                .map_err(|_| ServeError::args(format!("token généré hors plage: {id}")))
        })
        .collect()
}

fn usize_to_u64_saturating(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Empreinte FNV-1a 64 bits des ids du prompt, chacun en u32 little-endian.
/// Publiée dans le journal de complétion, elle prouve à un client que les ids
/// réellement ingérés sont ceux qu'il a calculés de son côté.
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

/// Thinking demandé par `chat_template_kwargs` : seul `false` (le rendu
/// historique) est admis, et seulement par un rendu qui désactive le thinking
/// (`renders_off` : Qwen ChatML, Gemma 4). Flint et Gemma 3, sans
/// interrupteur, refusent toute valeur explicite plutôt que de l'ignorer.
///
/// NOTE: `validate()` a déjà refusé `enable_thinking=true`, avant chargement.
fn check_thinking(requested: Option<bool>, renders_off: bool) -> ServeResult<()> {
    match requested {
        Some(false) if !renders_off => Err(ServeError::Http(
            "chat_template_kwargs.enable_thinking n'est pas supporté pour ce modèle".to_string(),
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

/// Identités des allocations K/V (et autres segments comptés) d'un état de
/// prompt : deux états qui n'en partagent aucune ne se partagent pas le K/V.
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
            "outils non pris en charge pour la famille {}",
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
        // Outils déjà refusés par `output_parser_for_config` (famille sans parseur).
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
            &cfg("o", dir.to_str().expect("invariant: chemin UTF-8")),
            RuntimeKind::Cpu,
        );
        assert!(slot.is_olala);
        assert!(!slot.is_occupied());
        let want = saragossa::olala_chat::resident_bytes_of_dir(&dir).expect("invariant: fixture");
        assert!(
            want > estimate_model_bytes(&dir),
            "occupation au-delà du fichier"
        );
        assert_eq!(slot.estimated_model_bytes(), want);
        assert!(!ModelSlot::new(&cfg("a", "/x/a"), RuntimeKind::Cpu).is_olala);
    }

    #[cfg(gpu_metal)]
    #[test]
    #[ignore = "poids réels : SARAGOSSA_OLALA_DIR"]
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

    // Le moteur applique la liste entre deux requêtes : tant qu'il ne l'a pas
    // fait (requête simulée en cours), le modèle retiré reste en place avec ses
    // poids ; modifié = retrait + ajout paresseux, inchangé = slot gardé.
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
            "requête en cours : rien appliqué"
        );
        state.set_models(&wanted);
        assert_eq!(state.model_ids(), ["b", "c"]);
        assert_eq!(state.models[0].last_used, 7, "b garde son slot");
        assert!(state.models.iter().all(|slot| slot.loaded.is_none()));
        state.set_models(&[cfg("b", "/y/b")]);
        assert_eq!(state.models[0].last_used, 0, "modifié = nouveau slot");
    }

    #[test]
    fn metal_loader_passes_model_profile_to_executor() {
        // Inspecter le chemin réel sans créer de device ni charger de poids en CI CPU.
        let loader = include_str!("state.rs")
            .split_once("fn load_decoder_metal(assets: &ModelAssets)")
            .expect("invariant: constructeur Metal présent")
            .1
            .split_once("\n}")
            .expect("invariant: fin du constructeur présente")
            .0;
        let compact: String = loader.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(compact.contains(
            "saragossa::MetalExecutor::new_with_kernel_profile(saragossa::KernelProfile::for_model_dir(&assets.model_dir)"
        ));
        assert!(!compact.contains("MetalExecutor::new()"));
    }

    /// Blocs du cache de préfixe : toujours hors flint ; pour flint, seulement
    /// si le prolongement résident existe, sans quoi le reliquat passerait par
    /// le forward CPU.
    #[test]
    fn flint_uses_prefix_blocks_only_with_resident_extend() {
        let enabled = serve_prefix_cache_enabled();
        assert_eq!(prefix_blocks_usable(false, false), enabled);
        assert_eq!(prefix_blocks_usable(true, true), enabled);
        assert!(!prefix_blocks_usable(true, false));
    }

    /// Vecteurs recalculés indépendamment (FNV-1a 64 de référence).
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
    fn stop_texts_strip_first_match() {
        let text = strip_text_stops(
            "abc STOP def END".to_string(),
            &["END".into(), "STOP".into()],
        );

        assert_eq!(text, "abc ");
    }

    /// Le sous-lot s'arrête au premier flux qui ferait passer la garde ; un
    /// flux seul passe toujours (le solo applique sa propre garde).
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
            "la frontière intermédiaire ne doit pas déclencher de snapshot"
        );
    }

    /// `serve --engines N` : des moteurs sur leurs threads, partageant le même
    /// décodeur Metal (poids, executor), rendent en parallèle les tokens greedy
    /// du moteur unique, requête par requête.
    #[cfg(gpu_metal)]
    #[test]
    #[ignore = "requiert un device Metal ; GPU synthétique exécuté par gpu-synthetic.yml"]
    fn engines_sharing_decoder_match_serial_greedy() {
        // Tête et attention non triviales : les tokens dépendent du prefill
        // et du KV, un aliasing entre moteurs changerait la sortie.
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
            .expect("invariant: runtime Metal attaché");
        let mut loaded = super::json_tests::tiny_loaded_model();
        loaded.llm_mut().decoder = decoder;
        let llm = Arc::clone(&loaded.llm);
        let prompts: Vec<Vec<usize>> = (0..4)
            .map(|k| (0..24 + 5 * k).map(|i| (i * 7 + i / 3 + k) % 3).collect())
            .collect();
        // Bits de l'état final du prefill (sensibles à tout le contexte) puis
        // tokens greedy : une corruption du prefill ou du KV se voit.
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

    /// Tour d'agent : au tour N+1 seuls les nouveaux tokens sont préremplis,
    /// la sortie greedy ne dépend pas du cache, et une modification au milieu
    /// de l'historique invalide la réutilisation.
    #[cfg(gpu_metal)]
    #[test]
    #[ignore = "requiert un device Metal ; GPU synthétique exécuté par gpu-synthetic.yml"]
    fn agent_turn_prefills_only_new_tokens_and_matches_cold() {
        let mut loaded = super::json_tests::tiny_loaded_model();
        let llm = loaded.llm_mut();
        let decoder = std::mem::replace(
            &mut llm.decoder,
            super::json_tests::tiny_loaded_model().into_llm().decoder,
        );
        llm.decoder = decoder
            .with_metal_runtime()
            .expect("invariant: runtime Metal attaché");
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
        assert_eq!(reused, 0, "tour N à froid");
        let (state, reused, _) = loaded
            .prefill_prompt_state(&next, Some("agent"), &guard)
            .unwrap();
        assert_eq!(
            reused,
            history.len(),
            "tour N+1 : seul le delta est préérempli"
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
        assert_eq!(
            reused, 0,
            "historique modifié : le cache ne doit pas servir"
        );
    }

    #[test]
    fn usize_to_u64_saturating_keeps_small_values() {
        assert_eq!(usize_to_u64_saturating(42), 42);
    }

    /// Une voie audio n'acquitte jamais une éviction (elle n'a pas de LLM) ;
    /// le moteur principal la sert et débloque la voie demandeuse.
    #[test]
    fn only_the_main_engine_serves_lane_evictions() {
        let args = ServeArgs::parse(["--model", "alpha=/nonexistent/a"].map(String::from))
            .expect("invariant: args valides");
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
        assert!(evictions.pending().is_some(), "la voie n'acquitte pas");
        main.serve_evictions();
        assert!(evictions.pending().is_none());
        assert!(requester.join().expect("invariant: demandeur fini"));
    }

    #[test]
    fn matched_text_stop_returns_first_match() {
        let matched = matched_text_stop("abc STOP def END", &["END".into(), "STOP".into()]);

        assert_eq!(matched.as_deref(), Some("STOP"));
    }
}

#[cfg(test)]
#[path = "state/template_tests.rs"]
mod template_tests;

#[cfg(test)]
#[path = "state/reference_goldens.rs"]
mod reference_goldens;
