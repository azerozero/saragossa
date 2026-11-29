//! Endpoints audio OpenAI-compatibles de `saragossa serve`.
//!
//! - `POST /v1/audio/transcriptions` et la session incrémentale
//!   `/v1/audio/transcriptions/stream` : voir [`super::stt`], qui emprunte le
//!   modèle Whisper de cet état.
//! - `POST /v1/audio/diarization` : diarisation Nemotron-3-Diarization, même
//!   multipart (`file` = WAV, `response_format` = `json` par défaut ou `rttm`),
//!   réponse `{"duration", "segments": [{"speaker", "start", "end"}]}`.
//! - `POST /v1/audio/speech` : TTS Qwen3, requête JSON `{"model", "input", "voice"?,
//!   "response_format"?, "stream"?}` : WAV (défaut) ou `pcm` (s16le mono, débit
//!   dans `X-Saragossa-Audio-Sample-Rate`), complet ou chunked avec `stream: true`.
//!   `mp3`, `opus`, `aac` et `flac` répondent 400 (aucun encodeur pur Rust).
//!   Une voix OpenAI (`alloy`…) absente du modèle retombe sur la voix par
//!   défaut ; toute autre voix inconnue répond 400 avec la liste des voix.
//!
//! - `POST /v1/audio/enhance` (extension saragossa) : débruitage DeepFilterNet3,
//!   WAV/multipart en duplex, réponse WAV mono 48 kHz : voir [`super::enhance`].
//!
//! Les modèles sont opt-in (`--stt-model`, `--tts-model`) et chargés paresseusement
//! au premier appel : sans configuration, la route renvoie une erreur 400 claire.

#[cfg(feature = "tts")]
use std::io::Cursor;
#[cfg(any(feature = "stt", feature = "tts", feature = "diar"))]
use std::io::Write;
use std::path::PathBuf;

#[cfg(feature = "diar")]
use super::http::send_json;
#[cfg(all(test, feature = "tts"))]
use hound::WavReader;
#[cfg(feature = "tts")]
use hound::{SampleFormat, WavSpec, WavWriter};
#[cfg(feature = "diar")]
use saragossa::wire_audio::extract_boundary;
#[cfg(feature = "tts")]
use serde::Deserialize;
#[cfg(any(feature = "diar", all(test, feature = "tts")))]
use serde_json::json;

#[cfg(feature = "tts")]
use saragossa::tts::TTS_GENERATION_HARD_CAP;
#[cfg(any(feature = "stt", feature = "diar"))]
use saragossa::ForwardRuntime;
#[cfg(gpu_metal)]
#[cfg(any(feature = "stt", feature = "diar"))]
use saragossa::MetalExecutor;
#[cfg(feature = "stt")]
use saragossa::WhisperModel;
#[cfg(feature = "tts")]
use saragossa::{TtsModel, TtsSynthesisOutput};

use super::args::ServeArgs;
#[cfg(any(feature = "stt", feature = "tts", feature = "diar"))]
use super::error::{ServeError, ServeResult};
#[cfg(any(feature = "stt", feature = "tts", feature = "diar"))]
use super::http::write_headers;
#[cfg(any(feature = "stt", feature = "tts", feature = "diar"))]
use super::shared::SharedWeights;
#[cfg(any(feature = "stt", feature = "diar"))]
use crate::RuntimeKind;
#[cfg(any(feature = "stt", feature = "tts", feature = "diar"))]
use std::sync::Arc;
#[cfg(feature = "stt")]
use std::sync::Mutex;

/// Budget minimal conservé pour les clauses courtes.
#[cfg(feature = "tts")]
const MIN_TTS_MAX_FRAMES: usize = 160;
/// Surcharge du cap de frames TTS pour les entrées longues.
#[cfg(feature = "tts")]
const TTS_MAX_FRAMES_ENV: &str = "SARAGOSSA_TTS_MAX_FRAMES";
#[cfg(feature = "stt")]
const STT_NOT_CONFIGURED: &str =
    "endpoint STT non configuré: relancez saragossa serve avec --stt-model <dir>";
#[cfg(feature = "tts")]
const TTS_NOT_CONFIGURED: &str =
    "endpoint TTS non configuré: relancez saragossa serve avec --tts-model <dir>";

/// Etat audio d'un moteur : slots STT/TTS chargés à la demande, poids
/// partagés entre moteurs par le registre `SharedWeights`.
pub(super) struct AudioState {
    #[cfg(any(feature = "stt", feature = "tts", feature = "diar"))]
    shared: SharedWeights,
    #[cfg(any(feature = "stt", feature = "diar"))]
    backend: RuntimeKind,
    #[cfg(feature = "stt")]
    stt: SttSlot,
    #[cfg(feature = "diar")]
    diar: DiarSlot,
    #[cfg(feature = "tts")]
    tts: TtsSlot,
    #[cfg(feature = "denoise")]
    enhance_path: Option<PathBuf>,
    /// Sessions STT à entrée incrémentale, indépendantes du modèle chargé et
    /// communes aux moteurs : deux morceaux d'une session peuvent tomber sur
    /// deux moteurs.
    #[cfg(feature = "stt")]
    pub(super) stt_sessions: Arc<Mutex<super::stt::SttSessions>>,
    /// Tour du morceau STT streamé en cours (moteurs multiples), attendu avant
    /// de toucher aux sessions.
    #[cfg(feature = "stt")]
    pub(super) stt_turn: Option<super::shared::SttTicket>,
}

/// Modèle audio et son exécuteur Metal, partagés entre moteurs : l'exécuteur
/// garde les poids GPU dérivés, le scratch y est cloisonné par moteur.
#[cfg(any(feature = "stt", feature = "diar"))]
struct AudioModel<M> {
    model: M,
    #[cfg(gpu_metal)]
    metal: Option<MetalExecutor>,
}

#[cfg(any(feature = "stt", feature = "diar"))]
impl<M> AudioModel<M> {
    fn load(model: M, backend: RuntimeKind) -> ServeResult<Self> {
        #[cfg(not(gpu_metal))]
        let _ = backend;
        Ok(Self {
            model,
            #[cfg(gpu_metal)]
            metal: if backend == RuntimeKind::Metal {
                Some(MetalExecutor::new()?)
            } else {
                None
            },
        })
    }

    fn forward_runtime(&self) -> ForwardRuntime<'_> {
        #[cfg(gpu_metal)]
        if let Some(metal) = self.metal.as_ref() {
            return ForwardRuntime::metal(metal);
        }
        ForwardRuntime::cpu()
    }
}

#[cfg(feature = "diar")]
struct DiarSlot {
    path: Option<PathBuf>,
    model: Option<Arc<AudioModel<saragossa::diarization::DiarizationModel>>>,
}

#[cfg(feature = "stt")]
struct SttSlot {
    path: Option<PathBuf>,
    model: Option<Arc<AudioModel<WhisperModel>>>,
}

#[cfg(feature = "tts")]
struct TtsSlot {
    path: Option<PathBuf>,
    model: Option<Arc<TtsModel>>,
    /// Voix (après repli) et graine de la requête en cours, posées par
    /// `configure_voice` et installées en portée autour de chaque synthèse.
    voice: Option<String>,
    seed: Option<u64>,
}

// Seule la synthèse est substituable : les tests conservent le choix WAV/PCM
// du gestionnaire de production, sans charger de poids ni initialiser Metal.
#[cfg(feature = "tts")]
pub(super) trait SpeechSynthesis {
    fn configure_voice(
        &mut self,
        _voice: Option<&str>,
        _seed: Option<u64>,
    ) -> ServeResult<Option<String>> {
        Ok(None)
    }

    fn synthesize(&mut self, text: &str, max_frames: usize) -> ServeResult<TtsSynthesisOutput>;
    fn stream_sample_rate(&mut self) -> ServeResult<u32>;
    fn synthesize_streaming(
        &mut self,
        text: &str,
        max_frames: usize,
        on_audio: &mut dyn FnMut(&[f32]) -> saragossa::Result<()>,
    ) -> ServeResult<TtsSynthesisOutput>;
}

impl AudioState {
    /// Construit l'état audio depuis les chemins CLI, sans charger les poids.
    #[cfg(test)]
    pub(super) fn new(args: &ServeArgs) -> Self {
        Self::with_shared(args, &super::shared::EngineShared::default())
    }

    /// Construit l'état audio d'un moteur sur les poids et sessions communs.
    pub(super) fn with_shared(args: &ServeArgs, shared: &super::shared::EngineShared) -> Self {
        #[cfg(not(any(feature = "stt", feature = "tts", feature = "diar")))]
        let _ = shared;
        Self {
            #[cfg(any(feature = "stt", feature = "tts", feature = "diar"))]
            shared: shared.weights.clone(),
            #[cfg(any(feature = "stt", feature = "diar"))]
            backend: args.backend,
            #[cfg(feature = "stt")]
            stt: SttSlot {
                path: args.stt_model.clone(),
                model: None,
            },
            #[cfg(feature = "diar")]
            diar: DiarSlot {
                path: args.diar_model.clone(),
                model: None,
            },
            #[cfg(feature = "tts")]
            tts: TtsSlot {
                path: args.tts_model.clone(),
                model: None,
                voice: None,
                seed: None,
            },
            #[cfg(feature = "denoise")]
            enhance_path: args.enhance_model.clone(),
            #[cfg(feature = "stt")]
            stt_sessions: Arc::clone(&shared.stt_sessions),
            #[cfg(feature = "stt")]
            stt_turn: None,
        }
    }

    /// Abandonne les modèles et sessions chargés (après une panique du moteur) ;
    /// ils se rechargent à la prochaine requête.
    pub(super) fn invalidate(&mut self) {
        self.unload_models();
        // NOTE: les sessions sont communes aux moteurs : une panique les vide
        // pour tous, comme le faisait le moteur unique.
        #[cfg(feature = "stt")]
        {
            // Empoisonnées par la panique elle-même : remises à neuf.
            *self
                .stt_sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                super::stt::SttSessions::default();
            self.stt_sessions.clear_poison();
        }
    }

    /// Libère les modèles audio, pas les sessions STT : elles ne portent pas de
    /// poids et un client peut les reprendre avant leur TTL. Vrai si un modèle
    /// était chargé.
    pub(super) fn unload_models(&mut self) -> bool {
        let mut was_loaded = false;
        #[cfg(feature = "stt")]
        {
            was_loaded |= self.stt.model.take().is_some();
        }
        #[cfg(feature = "diar")]
        {
            was_loaded |= self.diar.model.take().is_some();
        }
        #[cfg(feature = "tts")]
        {
            was_loaded |= self.tts.model.take().is_some();
        }
        was_loaded
    }

    #[cfg(feature = "denoise")]
    pub(super) fn enhance_path(&self) -> Option<PathBuf> {
        self.enhance_path.clone()
    }

    /// Transcrit des échantillons mono 16 kHz avec le backend Whisper.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le modèle STT n'est pas configuré ou si l'inférence échoue.
    #[cfg(feature = "stt")]
    pub(super) fn transcribe(&mut self, samples: &[f32], lang: &str) -> ServeResult<String> {
        self.with_stt(|model, runtime| Ok(model.transcribe(samples, lang, runtime)?.0))
    }

    /// Comme [`Self::with_stt`], en prêtant aussi les sessions incrémentales.
    ///
    /// ponytail: le verrou des sessions est tenu pendant l'inférence du
    /// morceau (STT streamé sérialisé entre moteurs) ; sortir la session du
    /// verrou si plusieurs flux STT incrémentaux doivent avancer en parallèle.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le modèle STT n'est pas configuré, ou celle de `use_model`.
    #[cfg(feature = "stt")]
    pub(super) fn with_stt_sessions<T>(
        &mut self,
        use_model: impl FnOnce(
            &WhisperModel,
            ForwardRuntime<'_>,
            &mut super::stt::SttSessions,
        ) -> ServeResult<T>,
    ) -> ServeResult<T> {
        let loaded = self.ensure_stt_loaded()?;
        if let Some(turn) = &self.stt_turn {
            turn.wait_turn();
        }
        let mut sessions = self
            .stt_sessions
            .lock()
            .map_err(|_| ServeError::args("sessions STT empoisonnées"))?;
        use_model(&loaded.model, loaded.forward_runtime(), &mut sessions)
    }

    /// Charge Whisper si besoin, puis prête le modèle et son runtime.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le modèle STT n'est pas configuré, ou celle de `use_model`.
    #[cfg(feature = "stt")]
    pub(super) fn with_stt<T>(
        &mut self,
        use_model: impl FnOnce(&WhisperModel, ForwardRuntime<'_>) -> ServeResult<T>,
    ) -> ServeResult<T> {
        let loaded = self.ensure_stt_loaded()?;
        use_model(&loaded.model, loaded.forward_runtime())
    }

    #[cfg(feature = "stt")]
    fn ensure_stt_loaded(&mut self) -> ServeResult<Arc<AudioModel<WhisperModel>>> {
        if let Some(loaded) = &self.stt.model {
            return Ok(Arc::clone(loaded));
        }
        let path = self
            .stt
            .path
            .clone()
            .ok_or_else(|| ServeError::args(STT_NOT_CONFIGURED))?;
        if !path.is_dir() {
            return Err(ServeError::args(format!(
                "dossier modèle STT introuvable: {}",
                path.display()
            )));
        }
        #[cfg(not(gpu_metal))]
        if self.backend == RuntimeKind::Metal {
            return Err(ServeError::args(
                "backend metal STT indisponible dans ce build — recompile avec --features metal",
            ));
        }
        let backend = self.backend;
        // L'exécuteur Metal vit avec le modèle : `ForwardRuntime::metal`
        // l'emprunte à chaque transcription.
        let loaded = self.shared.get_or_load("stt", &path, || {
            eprintln!("saragossa serve loading STT model path={}", path.display());
            AudioModel::load(WhisperModel::from_model_dir(&path)?, backend)
        })?;
        self.stt.model = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Diarise des échantillons mono 16 kHz avec son exécuteur Metal.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le modèle n'est pas configuré ou si l'inférence échoue.
    #[cfg(feature = "diar")]
    pub(super) fn diarize(
        &mut self,
        samples: &[f32],
    ) -> ServeResult<Vec<saragossa::diarization::SpeakerSegment>> {
        let loaded = match &self.diar.model {
            Some(loaded) => Arc::clone(loaded),
            None => {
                let path = self.diar.path.clone().ok_or_else(|| {
                    ServeError::args(
                        "endpoint diarisation non configuré: relancez saragossa serve avec --diar-model <dir>",
                    )
                })?;
                #[cfg(not(gpu_metal))]
                if self.backend == RuntimeKind::Metal {
                    return Err(ServeError::args(
                        "backend metal diarisation indisponible — recompiler avec --features metal",
                    ));
                }
                let backend = self.backend;
                let loaded = self.shared.get_or_load("diar", &path, || {
                    eprintln!(
                        "saragossa serve loading diarization model path={}",
                        path.display()
                    );
                    AudioModel::load(
                        saragossa::diarization::DiarizationModel::from_model_dir(&path)?,
                        backend,
                    )
                })?;
                self.diar.model = Some(Arc::clone(&loaded));
                loaded
            }
        };
        Ok(loaded
            .model
            .diarize(samples, loaded.forward_runtime())?
            .segments)
    }

    #[cfg(feature = "tts")]
    fn ensure_tts_loaded(&mut self) -> ServeResult<Arc<TtsModel>> {
        if let Some(model) = &self.tts.model {
            return Ok(Arc::clone(model));
        }
        let path = self
            .tts
            .path
            .clone()
            .ok_or_else(|| ServeError::args(TTS_NOT_CONFIGURED))?;
        if !path.is_dir() {
            return Err(ServeError::args(format!(
                "dossier modèle TTS introuvable: {}",
                path.display()
            )));
        }
        let model = self.shared.get_or_load("tts", &path, || {
            eprintln!("saragossa serve loading TTS model path={}", path.display());
            Ok(TtsModel::load_local(&path)?)
        })?;
        self.tts.model = Some(Arc::clone(&model));
        Ok(model)
    }

    /// Modèle TTS chargé, avec la voix et la graine de la requête en portée.
    #[cfg(feature = "tts")]
    fn tts_with_voice(&mut self) -> ServeResult<(Arc<TtsModel>, Option<String>, Option<u64>)> {
        let model = self.ensure_tts_loaded()?;
        Ok((model, self.tts.voice.clone(), self.tts.seed))
    }
}

#[cfg(feature = "tts")]
impl SpeechSynthesis for AudioState {
    fn configure_voice(
        &mut self,
        voice: Option<&str>,
        seed: Option<u64>,
    ) -> ServeResult<Option<String>> {
        let model = self.ensure_tts_loaded()?;
        self.tts.seed = seed;
        // La résolution valide la voix sans toucher au modèle partagé ; la
        // portée effective est posée autour de chaque synthèse.
        match model.with_request_voice(voice, seed, || ()) {
            Ok(_) => {
                self.tts.voice = voice.map(str::to_owned);
                Ok(None)
            }
            Err(cause) => {
                let Some(requested) = voice else {
                    return Err(cause.into());
                };
                if !is_openai_voice(requested) {
                    let voices = &model.assets.model_config.talker_config.spk_id;
                    return Err(unknown_voice(requested, voices.keys()));
                }
                // Le défaut est résolu à nouveau pour ne pas conserver la voix
                // d'une requête précédente. Un défaut invalide reste une erreur.
                model.with_request_voice(None, seed, || ())?;
                self.tts.voice = None;
                eprintln!("saragossa serve TTS: {cause} ; repli sur serena");
                Ok(Some(requested.to_owned()))
            }
        }
    }

    fn synthesize(&mut self, text: &str, max_frames: usize) -> ServeResult<TtsSynthesisOutput> {
        let (model, voice, seed) = self.tts_with_voice()?;
        Ok(model.with_request_voice(voice.as_deref(), seed, || {
            model.synthesize_default(text, max_frames)
        })??)
    }

    fn stream_sample_rate(&mut self) -> ServeResult<u32> {
        Ok(self.ensure_tts_loaded()?.sample_rate())
    }

    fn synthesize_streaming(
        &mut self,
        text: &str,
        max_frames: usize,
        on_audio: &mut dyn FnMut(&[f32]) -> saragossa::Result<()>,
    ) -> ServeResult<TtsSynthesisOutput> {
        let (model, voice, seed) = self.tts_with_voice()?;
        Ok(model.with_request_voice(voice.as_deref(), seed, || {
            model.synthesize_default_streaming(text, max_frames, on_audio)
        })??)
    }
}

/// Budget de trames de `/v1/audio/speech` pour `text`, surcharge comprise :
/// `/v1/realtime` synthétise ses clauses avec le même budget.
#[cfg(all(feature = "ws", feature = "stt", feature = "tts"))]
pub(super) fn speech_max_frames(text: &str) -> usize {
    tts_max_frames(
        text,
        saragossa::runtime_flags::env_var_exact(TTS_MAX_FRAMES_ENV).as_deref(),
    )
}

/// Voix de l'API OpenAI : un client qui n'en connaît pas d'autre (Open WebUI,
/// SDK) obtient la voix par défaut plutôt qu'une erreur.
#[cfg(feature = "tts")]
const OPENAI_VOICES: [&str; 13] = [
    "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage",
    "shimmer", "verse",
];

#[cfg(feature = "tts")]
fn is_openai_voice(voice: &str) -> bool {
    OPENAI_VOICES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(voice))
}

/// Erreur 400 d'une voix hors modèle, avec les voix disponibles triées.
#[cfg(feature = "tts")]
fn unknown_voice<'a>(requested: &str, voices: impl Iterator<Item = &'a String>) -> ServeError {
    let mut voices: Vec<&str> = voices.map(String::as_str).collect();
    voices.sort_unstable();
    ServeError::Http(format!(
        "voix inconnue {requested:?} pour ce modèle TTS; voix disponibles: {}",
        voices.join(", ")
    ))
}

/// Conteneur de sortie TTS (`response_format`).
#[cfg(feature = "tts")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AudioContainer {
    /// WAV PCM s16 mono, défaut.
    Wav,
    /// PCM s16le mono brut, comme `response_format: "pcm"` d'OpenAI.
    Pcm,
}

#[cfg(feature = "tts")]
impl AudioContainer {
    /// Sans `response_format` : WAV, ou PCM en flux (comportement historique
    /// de `stream: true`). OpenAI choisirait mp3, que saragossa n'encode pas.
    fn parse(value: Option<&str>, stream: bool) -> ServeResult<Self> {
        match value.map(str::to_ascii_lowercase).as_deref() {
            None if stream => Ok(Self::Pcm),
            None | Some("wav") => Ok(Self::Wav),
            Some("pcm") => Ok(Self::Pcm),
            Some("mp3" | "opus" | "aac" | "flac") => Err(ServeError::InvalidParameter {
                param: "response_format",
                message: "seuls wav et pcm sont produits (aucun encodeur mp3, opus, aac ou flac pur Rust embarqué)",
            }),
            Some(_) => Err(ServeError::InvalidParameter {
                param: "response_format",
                message: "valeurs acceptées: wav, pcm",
            }),
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }
}

/// Sortie demandée par une requête `/v1/audio/speech`.
#[cfg(feature = "tts")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SpeechFormat {
    pub(super) container: AudioContainer,
    /// Corps chunked émis pendant la synthèse (`stream: true`).
    pub(super) stream: bool,
}

#[cfg(feature = "tts")]
fn tts_max_frames(text: &str, override_value: Option<&str>) -> usize {
    override_value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or_else(|| {
            text.chars()
                .count()
                .saturating_mul(2)
                .max(MIN_TTS_MAX_FRAMES)
        })
        .min(TTS_GENERATION_HARD_CAP)
}

/// Sert `POST /v1/audio/diarization`.
#[cfg(feature = "diar")]
pub(super) fn handle_diarization<S: Write>(
    stream: &mut S,
    audio: &mut AudioState,
    content_type: Option<&str>,
    body: &[u8],
) -> ServeResult<()> {
    let content_type = content_type
        .ok_or_else(|| ServeError::Http("Content-Type multipart/form-data requis".to_string()))?;
    let boundary = extract_boundary(content_type).ok_or_else(|| {
        ServeError::Http("boundary multipart absente du Content-Type".to_string())
    })?;
    let fields = parse_multipart(body, &boundary)?;
    let file = fields
        .iter()
        .find(|field| field.name == "file")
        .ok_or_else(|| ServeError::Http("champ multipart 'file' requis".to_string()))?;
    let response_format = text_field(&fields, "response_format").unwrap_or_default();
    let samples = audio_to_mono_16k(&file.data)?;
    let segments = audio.diarize(&samples)?;
    if response_format.eq_ignore_ascii_case("rttm") {
        return send_text(stream, &saragossa::diarization::to_rttm(&segments, "audio"));
    }
    let duration = samples.len() as f64 / 16_000.0;
    send_json(
        stream,
        200,
        &json!({ "duration": duration, "segments": saragossa::diarization::to_json(&segments) }),
        Vec::new(),
    )
}

/// Sert `POST /v1/audio/speech`.
#[cfg(feature = "tts")]
pub(super) fn handle_speech<S: Write>(
    stream: &mut S,
    audio: &mut impl SpeechSynthesis,
    body: &[u8],
) -> ServeResult<()> {
    handle_speech_with(
        stream,
        body,
        // Nom canonique depuis l'origine : pas d'alias `RETI_` à honorer ici.
        saragossa::runtime_flags::env_var_exact(TTS_MAX_FRAMES_ENV).as_deref(),
        |stream, text, max_frames, format, voice, seed| {
            let fallback = audio.configure_voice(voice, seed)?;
            if !format.stream {
                return send_speech(
                    stream,
                    format.container,
                    &audio.synthesize(text, max_frames)?,
                    fallback.as_deref(),
                );
            }
            // Le chargement peut encore produire une erreur HTTP avant les en-têtes.
            let sample_rate = audio.stream_sample_rate()?;
            send_speech_stream(
                stream,
                format.container,
                sample_rate,
                fallback.as_deref(),
                |on_audio| audio.synthesize_streaming(text, max_frames, on_audio),
            )
        },
    )
}

// L'injection permet de vérifier les arguments transmis par la route sans
// charger de poids ni initialiser Metal.
#[cfg(feature = "tts")]
fn handle_speech_with<S: Write>(
    stream: &mut S,
    body: &[u8],
    override_value: Option<&str>,
    synthesize: impl FnOnce(
        &mut S,
        &str,
        usize,
        SpeechFormat,
        Option<&str>,
        Option<u64>,
    ) -> ServeResult<()>,
) -> ServeResult<()> {
    let request: SpeechRequest = serde_json::from_slice(body)
        .map_err(|e| ServeError::json("désérialisation audio/speech", e))?;
    let container = AudioContainer::parse(request.response_format.as_deref(), request.stream)?;
    // `audio` (défaut OpenAI) est le flux d'octets bruts servi ici ; pas de SSE.
    if request
        .stream_format
        .as_deref()
        .is_some_and(|value| !value.eq_ignore_ascii_case("audio"))
    {
        return Err(ServeError::InvalidParameter {
            param: "stream_format",
            message: "seul 'audio' est pris en charge",
        });
    }
    let input = request.input.trim();
    if input.is_empty() {
        return Err(ServeError::Http(
            "champ 'input' requis pour audio/speech".to_string(),
        ));
    }
    synthesize(
        stream,
        input,
        tts_max_frames(input, override_value),
        SpeechFormat {
            container,
            stream: request.stream,
        },
        request.voice.as_deref(),
        request.seed,
    )
}

// Valeur fournie par le client : échapper les contrôles et l'UTF-8 pour ne
// jamais injecter une ligne HTTP. Les noms usuels (alloy, nova…) restent tels quels.
#[cfg(feature = "tts")]
fn voice_fallback_header(voice: Option<&str>) -> Option<(&'static str, String)> {
    voice.map(|voice| {
        let value = voice
            .bytes()
            .map(|byte| {
                if (b' '..=b'~').contains(&byte) && byte != b'%' {
                    char::from(byte).to_string()
                } else {
                    format!("%{byte:02X}")
                }
            })
            .collect();
        ("X-Saragossa-TTS-Voice-Fallback", value)
    })
}

#[cfg(feature = "tts")]
fn send_speech<S: Write>(
    stream: &mut S,
    container: AudioContainer,
    output: &TtsSynthesisOutput,
    fallback: Option<&str>,
) -> ServeResult<()> {
    let audio = match container {
        AudioContainer::Wav => mono_f32_to_wav(&output.samples, output.sample_rate)?,
        AudioContainer::Pcm => pcm_s16le(&output.samples),
    };
    let mut headers = vec![
        (
            "X-Saragossa-TTS-Frame-Limit-Reached",
            output.frame_limit_reached.to_string(),
        ),
        (
            "X-Saragossa-TTS-Stop-Reason",
            output.stop_reason.as_str().into(),
        ),
    ];
    if container == AudioContainer::Pcm {
        headers.push((
            "X-Saragossa-Audio-Sample-Rate",
            output.sample_rate.to_string(),
        ));
    }
    headers.extend(voice_fallback_header(fallback));
    write_headers(
        stream,
        200,
        "OK",
        container.content_type(),
        Some(audio.len()),
        headers,
    )?;
    stream
        .write_all(&audio)
        .map_err(|e| ServeError::io("écriture réponse audio", e))?;
    stream
        .flush()
        .map_err(|e| ServeError::io("flush réponse audio", e))
}

// L'écriture reste synchrone sur le thread moteur : pas de producteur détaché
// ni de file audio non bornée. Les sockets ont déjà un timeout d'écriture.
#[cfg(feature = "tts")]
fn send_speech_stream<S: Write>(
    stream: &mut S,
    container: AudioContainer,
    sample_rate: u32,
    fallback: Option<&str>,
    synthesize: impl FnOnce(
        &mut dyn FnMut(&[f32]) -> saragossa::Result<()>,
    ) -> ServeResult<TtsSynthesisOutput>,
) -> ServeResult<()> {
    let result = (|| {
        write_headers(
            stream,
            200,
            "OK",
            container.content_type(),
            None,
            [
                ("Transfer-Encoding", "chunked".into()),
                ("X-Saragossa-Audio-Sample-Rate", sample_rate.to_string()),
                (
                    "Trailer",
                    "X-Saragossa-TTS-Frame-Limit-Reached, X-Saragossa-TTS-Stop-Reason".into(),
                ),
            ]
            .into_iter()
            .chain(voice_fallback_header(fallback))
            .collect(),
        )?;
        if container == AudioContainer::Wav {
            write_chunk(stream, &streaming_wav_header(sample_rate))
                .map_err(|e| ServeError::io("en-tête WAV streamé", e))?;
        }
        stream
            .flush()
            .map_err(|e| ServeError::io("flush en-têtes PCM", e))?;
        let output = synthesize(&mut |samples| {
            write_pcm_chunk(stream, samples).map_err(|source| saragossa::InferError::Io {
                path: PathBuf::from("/v1/audio/speech"),
                source,
            })
        })?;
        // Le budget atteint n'est connu qu'après la génération : trailer HTTP.
        write!(
            stream,
            "0\r\nX-Saragossa-TTS-Frame-Limit-Reached: {}\r\nX-Saragossa-TTS-Stop-Reason: {}\r\n\r\n",
            output.frame_limit_reached, output.stop_reason.as_str()
        )
        .and_then(|()| stream.flush())
        .map_err(|e| ServeError::io("fin réponse PCM", e))
    })();
    if let Err(error) = result {
        // Une réponse a pu commencer, même si l'écriture des en-têtes a échoué.
        // Fermer sans chunk terminal signale la troncature ; pas de second HTTP.
        eprintln!("saragossa serve audio stream interrompu: {error}");
    }
    Ok(())
}

#[cfg(feature = "tts")]
fn write_pcm_chunk<S: Write>(stream: &mut S, samples: &[f32]) -> std::io::Result<()> {
    if samples.is_empty() {
        return Ok(());
    }
    write_chunk(stream, &pcm_s16le(samples))?;
    stream.flush()
}

#[cfg(feature = "tts")]
fn write_chunk<S: Write>(stream: &mut S, bytes: &[u8]) -> std::io::Result<()> {
    write!(stream, "{:x}\r\n", bytes.len())?;
    stream.write_all(bytes)?;
    stream.write_all(b"\r\n")
}

#[cfg(feature = "tts")]
fn pcm_s16le(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|&sample| pcm_i16(sample).to_le_bytes())
        .collect()
}

/// En-tête WAV PCM s16 mono d'un flux de longueur inconnue : tailles RIFF et
/// data à `u32::MAX`, convention des lecteurs pour un WAV streamé.
#[cfg(feature = "tts")]
fn streaming_wav_header(sample_rate: u32) -> [u8; 44] {
    let mut header = [0_u8; 44];
    let fields: [&[u8]; 12] = [
        b"RIFF",
        &u32::MAX.to_le_bytes(),
        b"WAVEfmt ",
        &16_u32.to_le_bytes(),
        &1_u16.to_le_bytes(),
        &1_u16.to_le_bytes(),
        &sample_rate.to_le_bytes(),
        &sample_rate.saturating_mul(2).to_le_bytes(),
        &2_u16.to_le_bytes(),
        &16_u16.to_le_bytes(),
        b"data",
        &u32::MAX.to_le_bytes(),
    ];
    let mut at = 0;
    for field in fields {
        header[at..at + field.len()].copy_from_slice(field);
        at += field.len();
    }
    header
}

#[cfg(any(feature = "tts", feature = "denoise"))]
pub(super) fn pcm_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16
}

/// Requête `/v1/audio/speech` : `voice` sélectionne un locuteur CustomVoice.
#[derive(Debug, Deserialize)]
#[cfg(feature = "tts")]
struct SpeechRequest {
    /// Texte à synthétiser.
    input: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
    /// Corps chunked émis pendant la synthèse au lieu d'un fichier complet.
    #[serde(default)]
    stream: bool,
    /// `wav` (défaut) ou `pcm` ; les autres formats OpenAI répondent 400.
    #[serde(default)]
    response_format: Option<String>,
    /// `audio` seul (défaut OpenAI) ; `sse` répond 400.
    #[serde(default)]
    stream_format: Option<String>,
}

#[cfg(any(feature = "stt", feature = "diar"))]
pub(super) fn send_text<S: Write>(stream: &mut S, text: &str) -> ServeResult<()> {
    let body = text.as_bytes();
    write_headers(
        stream,
        200,
        "OK",
        "text/plain; charset=utf-8",
        Some(body.len()),
        Vec::new(),
    )?;
    stream
        .write_all(body)
        .map_err(|e| ServeError::io("écriture réponse texte", e))?;
    stream
        .flush()
        .map_err(|e| ServeError::io("flush réponse texte", e))
}

// Les cibles fuzz et le serveur exécutent le même décodeur, sans copie.
#[cfg(any(feature = "diar", all(test, feature = "stt", feature = "tts")))]
use saragossa::wire_audio::text_field;
#[cfg(any(feature = "stt", feature = "diar"))]
use saragossa::wire_audio::MultipartField;
#[cfg(all(test, feature = "stt", feature = "tts"))]
use saragossa::wire_audio::MAX_WAV_SAMPLES;

#[cfg(all(test, feature = "stt", feature = "tts"))]
fn downsample(samples: &[f32], input_rate: u32, target_rate: u32) -> ServeResult<Vec<f32>> {
    saragossa::wire_audio::downsample(samples, input_rate, target_rate)
        .map_err(|e| ServeError::Http(e.0))
}

#[cfg(any(feature = "stt", feature = "diar"))]
pub(super) fn parse_multipart(body: &[u8], boundary: &str) -> ServeResult<Vec<MultipartField>> {
    saragossa::wire_audio::parse_multipart(body, boundary).map_err(|e| ServeError::Http(e.0))
}

#[cfg(any(feature = "stt", feature = "diar"))]
pub(super) fn audio_to_mono_16k(bytes: &[u8]) -> ServeResult<Vec<f32>> {
    saragossa::wire_audio::audio_to_mono_16k(bytes).map_err(|e| ServeError::Http(e.0))
}

/// Encode des échantillons mono f32 en WAV PCM i16 en mémoire.
#[cfg(feature = "tts")]
fn mono_f32_to_wav(samples: &[f32], sample_rate: u32) -> ServeResult<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|e| ServeError::Http(format!("initialisation WAV: {e}")))?;
        for &sample in samples {
            let value = pcm_i16(sample);
            writer
                .write_sample(value)
                .map_err(|e| ServeError::Http(format!("écriture sample WAV: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| ServeError::Http(format!("finalisation WAV: {e}")))?;
    }
    Ok(cursor.into_inner())
}

#[cfg(all(test, feature = "tts"))]
fn find_sub(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(all(test, feature = "stt", feature = "tts"))]
mod tests {
    use std::io::Cursor;

    use super::super::args::ServeArgs;
    use super::super::stt::handle_transcription;
    use super::*;
    use saragossa::wire_audio::extract_boundary;

    fn multipart_body(boundary: &str, file: &[u8], language: Option<&str>) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n",
        );
        body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
        body.extend_from_slice(file);
        body.extend_from_slice(b"\r\n");
        if let Some(language) = language {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            body.extend_from_slice(b"Content-Disposition: form-data; name=\"language\"\r\n\r\n");
            body.extend_from_slice(language.as_bytes());
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        body
    }

    #[test]
    fn tts_budget_tracks_unicode_text_and_respects_bounded_override() {
        assert_eq!(tts_max_frames("", None), 160);
        assert_eq!(tts_max_frames("Bonjour.", None), 160);
        assert_eq!(tts_max_frames(&"é".repeat(200), None), 400);
        assert_eq!(tts_max_frames(&"a".repeat(320), None), 640);
        assert_eq!(tts_max_frames(&"a".repeat(10_000), None), 800);
        for invalid in ["", "0", "-1", "bad", "99999999999999999999999999999"] {
            assert_eq!(tts_max_frames(&"a".repeat(200), Some(invalid)), 400);
        }
        assert_eq!(tts_max_frames(&"a".repeat(200), Some(" 12 ")), 12);
        assert_eq!(tts_max_frames("Bonjour.", Some("640")), 640);
        assert_eq!(tts_max_frames("Bonjour.", Some("2000")), 800);
        assert_eq!(
            tts_max_frames("Bonjour.", Some(&usize::MAX.to_string())),
            800
        );
    }

    #[test]
    fn speech_passes_cleaned_text_and_budget_to_synthesis() -> ServeResult<()> {
        for (text, override_value, expected_frames) in [
            ("Bonjour.".to_string(), None, 160),
            ("é".repeat(200), None, 400),
            ("a".repeat(500), None, 800),
            ("é".repeat(200), Some("160"), 160),
            ("é".repeat(200), Some("12"), 12),
            ("é".repeat(200), Some("2000"), 800),
            ("é".repeat(200), Some("0"), 400),
        ] {
            let body = json!({ "input": format!("  {text}\n"), "voice": "vivian", "seed": 123 })
                .to_string();
            let mut response = Vec::new();
            let mut called = false;
            handle_speech_with(
                &mut response,
                body.as_bytes(),
                override_value,
                |stream, input, max_frames, format, voice, seed| {
                    assert_eq!(voice, Some("vivian"));
                    assert_eq!(seed, Some(123));
                    called = true;
                    assert_eq!(
                        format,
                        SpeechFormat {
                            container: AudioContainer::Wav,
                            stream: false
                        }
                    );
                    assert_eq!(input, text);
                    assert_eq!(max_frames, expected_frames);
                    send_speech(
                        stream,
                        AudioContainer::Wav,
                        &TtsSynthesisOutput {
                            codes: Vec::new(),
                            samples: vec![0.0],
                            sample_rate: 24_000,
                            frame_limit_reached: false,
                            stop_reason: saragossa::TtsStopReason::Eos,
                        },
                        None,
                    )
                },
            )?;
            assert!(called);
            assert!(response.starts_with(b"HTTP/1.1 200 OK\r\n"));
        }
        Ok(())
    }

    #[test]
    fn speech_returns_wav_and_explicit_limit_header() -> ServeResult<()> {
        for reached in [false, true] {
            let output = TtsSynthesisOutput {
                codes: vec![vec![1; 16]],
                samples: vec![0.0, 0.25, -0.25],
                sample_rate: 24_000,
                frame_limit_reached: reached,
                stop_reason: if reached {
                    saragossa::TtsStopReason::Cap
                } else {
                    saragossa::TtsStopReason::Eos
                },
            };
            let mut response = Vec::new();
            send_speech(&mut response, AudioContainer::Wav, &output, None)?;
            let split = response
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .expect("invariant: réponse HTTP avec en-têtes");
            let headers = String::from_utf8_lossy(&response[..split]);
            assert!(headers.starts_with("HTTP/1.1 200 OK"));
            assert!(headers.contains("Content-Type: audio/wav"));
            assert!(headers.contains(&format!("X-Saragossa-TTS-Frame-Limit-Reached: {reached}")));
            assert_eq!(
                &response[split + 4..],
                mono_f32_to_wav(&output.samples, 24_000)?
            );
        }
        Ok(())
    }

    #[test]
    fn extract_boundary_reads_content_type_param() {
        assert_eq!(
            extract_boundary("multipart/form-data; boundary=abc123").as_deref(),
            Some("abc123")
        );
        assert_eq!(
            extract_boundary("multipart/form-data; boundary=\"quoted\"").as_deref(),
            Some("quoted")
        );
        assert_eq!(extract_boundary("application/json"), None);
    }

    #[test]
    fn parse_multipart_extracts_file_and_text_fields() {
        let body = multipart_body("XBOUND", b"RIFFDATA", Some("fr"));

        let fields = parse_multipart(&body, "XBOUND").expect("invariant: multipart parsable");

        let file = fields
            .iter()
            .find(|field| field.name == "file")
            .expect("invariant: champ file présent");
        assert_eq!(file.data, b"RIFFDATA");
        assert_eq!(file.filename.as_deref(), Some("a.wav"));
        assert_eq!(text_field(&fields, "language").as_deref(), Some("fr"));
    }

    #[test]
    fn parse_multipart_preserves_binary_payload_with_crlf() {
        let payload = vec![0x00, 0x0d, 0x0a, 0xff, 0x52, 0x49];
        let body = multipart_body("BND", &payload, None);

        let fields = parse_multipart(&body, "BND").expect("invariant: multipart binaire parsable");

        let file = fields
            .iter()
            .find(|field| field.name == "file")
            .expect("invariant: champ file présent");
        assert_eq!(file.data, payload);
    }

    #[test]
    fn parse_multipart_missing_delimiter_errors() {
        let error = parse_multipart(b"pas de delimiteur ici", "BND")
            .expect_err("invariant: délimiteur requis");

        assert!(error.to_string().contains("délimiteur multipart absent"));
    }

    #[test]
    fn wav_roundtrips_through_mono_16k() {
        let samples: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let wav = mono_f32_to_wav(&samples, 16_000).expect("invariant: WAV encodé");
        assert_eq!(&wav[..4], b"RIFF");

        let decoded = audio_to_mono_16k(&wav).expect("invariant: WAV décodé");

        assert_eq!(decoded.len(), samples.len());
        for (a, b) in samples.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3, "diff trop grand: {a} vs {b}");
        }
    }

    #[test]
    fn wav_decode_downmixes_and_resamples() {
        // Stéréo 8 kHz → mono 16 kHz : la longueur double (upsampling ×2).
        let spec = WavSpec {
            channels: 2,
            sample_rate: 8_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = WavWriter::new(&mut cursor, spec).expect("invariant: writer WAV");
            for _ in 0..800 {
                writer.write_sample(1000_i16).expect("invariant: L");
                writer.write_sample(-1000_i16).expect("invariant: R");
            }
            writer.finalize().expect("invariant: finalize");
        }

        let decoded = audio_to_mono_16k(&cursor.into_inner()).expect("invariant: WAV décodé");

        // 800 frames @ 8 kHz → 1600 échantillons @ 16 kHz, moyenne L/R ≈ 0.
        assert_eq!(decoded.len(), 1600);
        assert!(decoded.iter().all(|sample| sample.abs() < 1e-3));
    }

    fn pcm_wav(rate: u32, channels: u16, bits: u16, samples: u32) -> Vec<u8> {
        let block_align = channels * (bits / 8);
        let data_len = samples * u32::from(bits / 8);
        let mut wav = b"RIFF".to_vec();
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0");
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&bits.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.resize(44 + data_len as usize, 0);
        wav
    }

    fn assert_wav_rejected(wav: &[u8], expected: &str) {
        let error = audio_to_mono_16k(wav).expect_err("invariant: WAV hostile refusé");
        assert!(
            matches!(&error, ServeError::Http(message) if message.contains(expected)),
            "{error}"
        );

        // Exerce l'appelant du thread moteur : l'erreur doit précéder le STT,
        // puis devenir une réponse 400, sans device ni interception de panique.
        let body = multipart_body("BND", wav, None);
        let mut raw = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=BND\r\nContent-Length: {}\r\n\r\n",
            body.len()
        ).into_bytes();
        raw.extend_from_slice(&body);
        let request = super::super::http::read_request(
            &mut Cursor::new(raw),
            std::time::Instant::now() + std::time::Duration::from_secs(30),
        )
        .expect("invariant: requête HTTP valide")
        .expect("invariant: requête présente");
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: args valides");
        let mut state = super::super::state::ServeState::new(&args);
        let mut response = Vec::new();
        let error = super::super::http::handle_job(&mut response, &mut state, &request)
            .expect_err("invariant: WAV refusé avant inférence");
        assert!(matches!(error, ServeError::Http(_)));
        assert!(response.starts_with(b"HTTP/1.1 400 Bad Request\r\n"));
        assert!(state.audio_mut().stt.model.is_none());
    }

    #[test]
    fn wav_rejects_invalid_rates() {
        for rate in [0, 1, 7_999, 192_001] {
            assert_wav_rejected(&pcm_wav(rate, 1, 16, 8), "taux WAV");
        }
        assert_wav_rejected(&pcm_wav(1, 1, 16, 512_000), "taux WAV");
    }

    #[test]
    fn wav_rejects_zero_channels() {
        assert_wav_rejected(&pcm_wav(16_000, 0, 16, 8), "zero channels");
    }

    #[test]
    fn wav_rejects_lying_headers_and_truncation() {
        let wav = pcm_wav(16_000, 1, 16, 8);
        let mut lying = wav.clone();
        lying[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_wav_rejected(&lying, "taille RIFF");
        lying = wav.clone();
        lying[40..44].copy_from_slice(&(u32::MAX - 1).to_le_bytes());
        assert_wav_rejected(&lying, "bloc data");
        assert_wav_rejected(&wav[..wav.len() - 1], "tronqué");
        // La taille totale suffit ici ; seul le contrôle depuis le début de
        // data détecte le sample manquant, même si RIFF a été réajusté.
        lying = wav[..wav.len() - 1].to_vec();
        let riff_len = (lying.len() - 8) as u32;
        lying[4..8].copy_from_slice(&riff_len.to_le_bytes());
        assert_wav_rejected(&lying, "bloc data");
    }

    #[test]
    fn wav_rejects_unreadable_samples_in_every_format() {
        for (format, bits, storage_bits) in [(1_u16, 16_u16, 24), (1, 24, 40), (3, 32, 40)] {
            let mut wav = pcm_wav(16_000, 1, storage_bits, 2);
            wav[20..22].copy_from_slice(&format.to_le_bytes());
            wav[34..36].copy_from_slice(&bits.to_le_bytes());
            assert_wav_rejected(&wav, "sample has more bits");
        }
    }

    /// Trames MPEG-1 Layer III mono 128 kb/s 44,1 kHz à zéro : silence valide.
    fn silent_mp3(frames: usize) -> Vec<u8> {
        let mut frame = vec![0_u8; 417];
        frame[..4].copy_from_slice(&[0xFF, 0xFB, 0x90, 0xC0]);
        frame.repeat(frames)
    }

    /// CRC Ogg (polynôme 0x04C11DB7, sans réflexion).
    fn ogg_crc(bytes: &[u8]) -> u32 {
        bytes.iter().fold(0_u32, |mut crc, &byte| {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 {
                    (crc << 1) ^ 0x04C1_1DB7
                } else {
                    crc << 1
                };
            }
            crc
        })
    }

    fn ogg_page(flags: u8, granule: u64, sequence: u32, packet: &[u8]) -> Vec<u8> {
        let mut page = b"OggS\0".to_vec();
        page.push(flags);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&7_u32.to_le_bytes());
        page.extend_from_slice(&sequence.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(1);
        page.push(u8::try_from(packet.len()).expect("invariant: paquet < 255 octets"));
        page.extend_from_slice(packet);
        let crc = ogg_crc(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    /// Ogg Opus mono : OpusHead, OpusTags et `packets` trames CELT 20 ms.
    fn ogg_opus(packets: u32) -> Vec<u8> {
        let mut head = b"OpusHead".to_vec();
        head.extend_from_slice(&[1, 1, 0, 0]);
        head.extend_from_slice(&48_000_u32.to_le_bytes());
        head.extend_from_slice(&[0, 0, 0]);
        let mut tags = b"OpusTags".to_vec();
        tags.extend_from_slice(&4_u32.to_le_bytes());
        tags.extend_from_slice(b"test");
        tags.extend_from_slice(&0_u32.to_le_bytes());
        let mut ogg = ogg_page(0x02, 0, 0, &head);
        ogg.extend(ogg_page(0, 0, 1, &tags));
        for index in 1..=packets {
            let flags = if index == packets { 0x04 } else { 0 };
            // TOC 0xF8 : CELT pleine bande 20 ms, mono, une trame.
            let packet = [0xF8, 0, 0, 0, 0, 0, 0, 0];
            ogg.extend(ogg_page(flags, u64::from(index) * 960, index + 1, &packet));
        }
        ogg
    }

    #[test]
    fn compressed_inputs_decode_to_mono_16k() {
        let mp3 = audio_to_mono_16k(&silent_mp3(40)).expect("invariant: MP3 décodé");
        // 40 trames de 1152 échantillons à 44,1 kHz, à quelques trames près
        // (délai du décodeur), rééchantillonnées vers 16 kHz.
        let expected = 40 * 1152 * 16_000 / 44_100;
        assert!(
            (expected / 2..=expected).contains(&mp3.len()),
            "{}",
            mp3.len()
        );
        assert!(mp3.iter().all(|sample| sample.abs() < 1e-3));

        let opus = audio_to_mono_16k(&ogg_opus(10)).expect("invariant: Ogg Opus décodé");
        assert!((1_000..=3_200).contains(&opus.len()), "{}", opus.len());
        assert!(opus.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn unknown_audio_format_is_a_clear_400() {
        assert_wav_rejected(
            b"not audio at all, just text",
            "format audio non pris en charge",
        );
        assert_wav_rejected(b"", "format audio non pris en charge");
    }

    #[test]
    fn wav_rejects_unsupported_8_bit_pcm() {
        assert_wav_rejected(&pcm_wav(16_000, 1, 8, 8), "non supportée: 8 bits");
    }

    #[test]
    fn wav_sample_limit_is_inclusive() {
        let limit = MAX_WAV_SAMPLES as u32;
        let decoded = audio_to_mono_16k(&pcm_wav(32_000, 2, 16, limit))
            .expect("invariant: plafond exact accepté");
        assert_eq!(decoded.len(), limit as usize / 4);
        assert!(decoded.iter().all(|&sample| sample == 0.0));
        assert_wav_rejected(&pcm_wav(32_000, 1, 16, limit + 1), "échantillons");
    }

    #[test]
    fn downsample_checks_limits_before_copy_or_resampling() {
        for rate in [0, 1, 7_999, 192_001] {
            for samples in [&[][..], &[1.0][..]] {
                assert!(matches!(
                    downsample(samples, rate, 16_000),
                    Err(ServeError::Http(_))
                ));
                assert!(matches!(
                    downsample(samples, 16_000, rate),
                    Err(ServeError::Http(_))
                ));
            }
        }
        let too_long = vec![0.0; (MAX_WAV_SAMPLES + 1) as usize];
        assert!(matches!(
            downsample(&too_long, 8_000, 8_000),
            Err(ServeError::Http(_))
        ));
        assert!(matches!(
            downsample(&too_long[..400_000], 8_000, 192_000),
            Err(ServeError::Http(_))
        ));
    }

    #[test]
    fn downsample_preserves_valid_samples() -> ServeResult<()> {
        assert_eq!(
            downsample(&[1.0, -1.0], 8_000, 16_000)?,
            [1.0, 1.0, -1.0, -1.0]
        );
        assert_eq!(
            downsample(&[1.0, -1.0, 0.5, 0.5], 32_000, 16_000)?,
            [0.0, 0.5]
        );
        assert_eq!(downsample(&[1.0, -1.0], 16_000, 16_000)?, [1.0, -1.0]);
        let decoded = audio_to_mono_16k(&pcm_wav(192_000, 1, 16, 12))?;
        assert_eq!(decoded, [0.0]);
        Ok(())
    }

    #[test]
    fn wav_preserves_supported_sample_formats() -> ServeResult<()> {
        for bits in [16, 24, 32] {
            let mut wav = pcm_wav(16_000, 1, bits, 1);
            wav[44..].fill(0xff);
            wav[44 + usize::from(bits / 8) - 1] = 0x7f;
            assert_eq!(audio_to_mono_16k(&wav)?, [1.0]);
        }
        let mut wav = pcm_wav(16_000, 1, 32, 1);
        wav[20..22].copy_from_slice(&3_u16.to_le_bytes());
        wav[44..].copy_from_slice(&0.5_f32.to_le_bytes());
        assert_eq!(audio_to_mono_16k(&wav)?, [0.5]);
        Ok(())
    }

    #[test]
    fn transcription_without_model_returns_clear_error() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: args valides");
        let mut audio = AudioState::new(&args);
        let mut stream = Cursor::new(Vec::new());
        let wav = mono_f32_to_wav(&[0.1_f32; 1600], 16_000).expect("invariant: WAV");
        let body = multipart_body("BND", &wav, None);

        let error = handle_transcription(
            &mut stream,
            &mut audio,
            Some("multipart/form-data; boundary=BND"),
            &body,
        )
        .expect_err("invariant: STT non configuré refusé");

        assert!(error.to_string().contains("STT non configuré"));
    }

    #[test]
    #[cfg(feature = "denoise")]
    fn enhance_model_flag_is_parsed() {
        let args = ServeArgs::parse([
            "--enhance-model".to_string(),
            "dfn3.safetensors".to_string(),
        ])
        .expect("invariant: args valides");
        assert_eq!(args.enhance_model, Some(PathBuf::from("dfn3.safetensors")));
    }

    #[test]
    fn speech_without_model_returns_clear_error() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: args valides");
        let mut audio = AudioState::new(&args);
        let mut stream = Cursor::new(Vec::new());
        for streaming in [false, true] {
            let body = json!({"input": "Bonjour", "stream": streaming}).to_string();
            let error = handle_speech(&mut stream, &mut audio, body.as_bytes())
                .expect_err("invariant: TTS non configuré refusé");
            assert!(error.to_string().contains("TTS non configuré"));
            assert!(stream.get_ref().is_empty());
        }
    }

    #[test]
    fn speech_rejects_empty_input() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: args valides");
        let mut audio = AudioState::new(&args);
        let mut stream = Cursor::new(Vec::new());
        let body = br#"{"model":"reti-tts","input":"   "}"#;

        let error =
            handle_speech(&mut stream, &mut audio, body).expect_err("invariant: input vide refusé");

        assert!(error.to_string().contains("'input' requis"));
    }
}

#[cfg(all(test, feature = "tts"))]
mod stream_tests;

#[cfg(all(test, feature = "tts"))]
mod mutation_tests;
