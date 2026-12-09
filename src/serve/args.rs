//! Parsing des options de `saragossa serve`.

use std::env;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::error::{ServeError, ServeResult};
use crate::{hf_resolve, RuntimeKind};
use saragossa::runtime_flags::{ModelEntry, Profile};

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8081;
const DEFAULT_SOCKET: &str = "/tmp/saragossa-serve.sock";
const API_KEY_ENV: &str = "SARAGOSSA_API_KEY";
const DEFAULT_READ_TIMEOUT_SECS: u64 = 30;
const DEFAULT_MAX_TOKENS_CAP: usize = 4096;
/// Plafond de `--engines` : au-delà, la mémoire par moteur et le partage GPU
/// rendent le gain illusoire sur une seule machine.
const MAX_ENGINES: usize = 16;

/// Configuration de lancement du serveur.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ServeArgs {
    /// Adresse TCP locale.
    pub(super) host: String,
    /// Port TCP local si activé.
    pub(super) port: Option<u16>,
    /// Socket Unix locale.
    pub(super) socket: PathBuf,
    /// Jeton bearer optionnel pour le transport TCP.
    pub(super) api_key: Option<String>,
    /// Registre des modèles exposés.
    pub(super) models: Vec<ServeModelConfig>,
    /// Répertoire du modèle STT Whisper exposé sur `/v1/audio/transcriptions`.
    pub(super) stt_model: Option<PathBuf>,
    /// Répertoire du modèle de diarisation exposé sur `/v1/audio/diarization`.
    pub(super) diar_model: Option<PathBuf>,
    /// Répertoire du modèle TTS Qwen3 exposé sur `/v1/audio/speech`.
    pub(super) tts_model: Option<PathBuf>,
    /// Répertoire du modèle d'embeddings e5-small exposé sur `/v1/embeddings`.
    pub(super) embed_model: Option<PathBuf>,
    /// Modèle de décision (pplx-decider, THX-02, d3) exposé sur `/v1/decide`.
    pub(super) decide_model: Option<PathBuf>,
    /// Modèle Clef exposé sur `/v1/systemone`.
    pub(super) systemone_model: Option<PathBuf>,
    /// Poids DeepFilterNet3 (`dfn3.safetensors`) exposés sur `/v1/audio/enhance`.
    pub(super) enhance_model: Option<PathBuf>,
    /// Backend d'inférence.
    pub(super) backend: RuntimeKind,
    /// Charge tous les modèles au démarrage.
    pub(super) preload: bool,
    /// Timeout de lecture par connexion acceptée.
    pub(super) read_timeout: Duration,
    /// Plafond dur du budget de génération par requête.
    pub(super) max_tokens_cap: usize,
    /// Plafond de decode en tokens par seconde, rechargeable à chaud.
    pub(super) max_tok_s: Option<f64>,
    /// Part de GPU et de CPU visée (1 à 100), rechargeable à chaud.
    pub(super) gpu_share: Option<u8>,
    /// Délai sans requête avant déchargement des modèles (0 : jamais), rechargeable à chaud.
    pub(super) idle_unload_secs: u64,
    /// Cédage automatique du GPU quand l'utilisateur se sert du Mac (`None` : off).
    pub(super) auto_yield: Option<super::auto_yield::AutoYield>,
    /// Mode silencieux (`--power`, `serve.power`).
    pub(super) power: crate::power_mode::PowerConfig,
    /// Cache persistant opt-in.
    pub(super) prefix_ssd: saragossa::runtime_flags::ServePrefixSsdOptions,
    /// Moteurs d'inférence parallèles partageant les poids (1 : moteur sériel).
    pub(super) engines: usize,
    /// Modèles de classe « fond » (vide : aucune classe, comportement d'avant).
    pub(super) background_models: Vec<String>,
    /// Part de GPU du fond pendant une requête temps réel (10 à 100).
    pub(super) background_share: u8,
    /// Plafond du magasin `/v1/responses` en Mio (0 : `store` ignoré).
    pub(super) responses_store_mib: usize,
}

/// Modèle exposé par `saragossa serve`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ServeModelConfig {
    /// Identifiant OpenAI servi.
    pub(super) id: String,
    /// Répertoire local du modèle.
    pub(super) path: PathBuf,
    /// Identifiant HF nu à résoudre avant de lancer le serveur.
    pub(super) hf_repo: Option<String>,
}

// `parse_with` lit l'environnement : chaque appel de test prend la lecture,
// [`with_env`] l'écriture. Le fil qui tient l'écriture lit sans verrou.
#[cfg(test)]
static ENV_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());
#[cfg(test)]
thread_local!(static ENV_OWNER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// Exécute `f` avec `name=value`, à l'abri des autres `parse_with` de test,
/// puis restaure la valeur d'origine, même sur panique.
#[cfg(test)]
pub(super) fn with_env<R>(name: &'static str, value: &str, f: impl FnOnce() -> R) -> R {
    struct Restore(&'static str, Option<std::ffi::OsString>);
    impl Drop for Restore {
        fn drop(&mut self) {
            match self.1.take() {
                Some(value) => std::env::set_var(self.0, value),
                None => std::env::remove_var(self.0),
            }
            ENV_OWNER.set(false);
        }
    }
    let _write = ENV_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let _restore = Restore(name, std::env::var_os(name));
    ENV_OWNER.set(true);
    std::env::set_var(name, value);
    f()
}

impl ServeArgs {
    /// Parse les options sans profil.
    #[cfg(test)]
    pub(super) fn parse(args: impl IntoIterator<Item = String>) -> ServeResult<Self> {
        Self::parse_with(&Profile::default(), args)
    }

    /// Parse les options ; `profile` fournit les défauts, la CLI gagne.
    pub(super) fn parse_with(
        profile: &Profile,
        args: impl IntoIterator<Item = String>,
    ) -> ServeResult<Self> {
        #[cfg(test)]
        let _env = (!ENV_OWNER.get()).then(|| ENV_LOCK.read().unwrap_or_else(|e| e.into_inner()));
        let mut host = DEFAULT_HOST.to_string();
        let mut port = None;
        let mut socket = PathBuf::from(DEFAULT_SOCKET);
        let mut api_key = env::var(API_KEY_ENV).ok().filter(|value| !value.is_empty());
        let mut models = Vec::new();
        let mut stt_model = None;
        let mut tts_model = None;
        let mut diar_model = None;
        let mut embed_model = None;
        let mut decide_model = None;
        let mut systemone_model = None;
        let mut enhance_model = None;
        let mut backend = match &profile.engine.backend {
            Some(name) => RuntimeKind::parse(name).map_err(|e| ServeError::args(e.to_string()))?,
            None => RuntimeKind::default_backend(),
        };
        let mut preload = profile.engine.preload.unwrap_or(false);
        let mut read_timeout = Duration::from_secs(
            profile
                .serve
                .read_timeout_secs
                .unwrap_or(DEFAULT_READ_TIMEOUT_SECS),
        );
        let mut max_tokens_cap = match profile.serve.max_tokens_cap {
            Some(cap) => usize::try_from(cap)
                .map_err(|_| ServeError::args("serve.max_tokens_cap hors plage"))?,
            None => DEFAULT_MAX_TOKENS_CAP,
        };
        // `env_var` applique la convention des autres clés : CLI > `--set` > env > profil.
        let mut max_tok_s = saragossa::runtime_flags::env_var("SARAGOSSA_RUST_MAX_TOK_S")
            .and_then(|v| saragossa::parse_max_tok_s(v.trim()).ok())
            .or(profile.serve.max_tok_s);
        // invariant: `Profile::validate` borne `serve.gpu_share` à 10..=100.
        let mut gpu_share = profile.serve.gpu_share.map(|v| v as u8);
        let mut idle_unload_secs =
            saragossa::runtime_flags::env_var("SARAGOSSA_RUST_IDLE_UNLOAD_SECS")
                .and_then(|v| v.trim().parse().ok())
                .or(profile.serve.idle_unload_secs)
                .unwrap_or(0);
        let mut auto_yield = saragossa::runtime_flags::env_flag(
            "SARAGOSSA_SERVE_AUTO_YIELD",
            profile.serve.auto_yield.unwrap_or(false),
        );
        // invariant: `Profile::validate` n'admet que des modes et seuils valides.
        let mut power = crate::power_mode::PowerConfig {
            mode: match profile.serve.power.as_deref() {
                Some("quiet") => crate::power_mode::Power::Quiet,
                Some("auto") => crate::power_mode::Power::Auto,
                Some("guarded") => crate::power_mode::Power::Guarded,
                _ => crate::power_mode::Power::Default,
            },
            temp_c: profile
                .serve
                .power_temp_c
                .unwrap_or(crate::power_mode::DEFAULT_TEMP_C),
            watts: profile
                .serve
                .power_watts
                .unwrap_or(crate::power_mode::DEFAULT_WATTS),
        };
        let mut prefix_ssd = saragossa::runtime_flags::ServePrefixSsdOptions::from_env()?;
        // invariant: `Profile::validate` borne `serve.engines` à 1..=16.
        // Validé après la CLI : `--engines` l'emporte sur un environnement invalide.
        let engines_env = saragossa::runtime_flags::env_var("SARAGOSSA_SERVE_ENGINES");
        let mut background_models = profile.serve.background_models.clone().unwrap_or_default();
        // invariant: `Profile::validate` borne `serve.background_share` à 10..=100.
        let mut background_share = profile.serve.background_share.map_or(10, |v| v as u8);
        let mut engines_cli = None;
        let mut responses_store_mib = super::responses::store::DEFAULT_STORE_MIB;
        let mut iter = args.into_iter();

        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--host" => host = next_value(&mut iter, "--host")?,
                "--port" => {
                    port = Some(
                        next_value(&mut iter, "--port")?
                            .parse::<u16>()
                            .map_err(|e| ServeError::args(format!("--port invalide: {e}")))?,
                    )
                }
                "--socket" => socket = next_value(&mut iter, "--socket")?.into(),
                "--api-key" | "--bearer-token" => {
                    api_key = Some(next_value(&mut iter, "--api-key")?)
                }
                "--model" => {
                    let model = parse_model_registration(&next_value(&mut iter, "--model")?)?;
                    upsert_model(&mut models, model)?;
                }
                "--model-27b" => {
                    upsert_model(
                        &mut models,
                        ServeModelConfig {
                            id: "reti-27b".to_string(),
                            path: next_value(&mut iter, "--model-27b")?.into(),
                            hf_repo: None,
                        },
                    )?;
                }
                "--model-35b" => {
                    upsert_model(
                        &mut models,
                        ServeModelConfig {
                            id: "reti-35b".to_string(),
                            path: next_value(&mut iter, "--model-35b")?.into(),
                            hf_repo: None,
                        },
                    )?;
                }
                "--stt-model" => {
                    require_feature("--stt-model", "stt", cfg!(feature = "stt"))?;
                    stt_model = Some(next_value(&mut iter, "--stt-model")?.into());
                }
                "--diar-model" => {
                    require_feature("--diar-model", "diar", cfg!(feature = "diar"))?;
                    diar_model = Some(next_value(&mut iter, "--diar-model")?.into());
                }
                "--tts-model" => {
                    require_feature("--tts-model", "tts", cfg!(feature = "tts"))?;
                    tts_model = Some(next_value(&mut iter, "--tts-model")?.into());
                }
                "--embed-model" => {
                    require_feature("--embed-model", "embed", cfg!(feature = "embed"))?;
                    embed_model = Some(next_value(&mut iter, "--embed-model")?.into());
                }
                "--decide-model" => {
                    require_feature("--decide-model", "decision", cfg!(feature = "decision"))?;
                    decide_model = Some(next_value(&mut iter, "--decide-model")?.into());
                }
                "--systemone-model" => {
                    require_feature("--systemone-model", "decision", cfg!(feature = "decision"))?;
                    systemone_model = Some(next_value(&mut iter, "--systemone-model")?.into());
                }
                "--enhance-model" => {
                    require_feature("--enhance-model", "denoise", cfg!(feature = "denoise"))?;
                    enhance_model = Some(next_value(&mut iter, "--enhance-model")?.into());
                }
                "--backend" | "--runtime" => {
                    backend = RuntimeKind::parse(&next_value(&mut iter, "--backend")?)
                        .map_err(|e| ServeError::args(e.to_string()))?;
                }
                "--prefix-cache-ssd-dir" => {
                    prefix_ssd.directory =
                        Some(next_value(&mut iter, "--prefix-cache-ssd-dir")?.into())
                }
                "--prefix-cache-ssd-gib" => {
                    prefix_ssd.gib = parse_positive_u64("--prefix-cache-ssd-gib", &mut iter)?
                }
                "--prefix-cache-ssd-priority-tokens" => {
                    prefix_ssd.priority_tokens =
                        next_value(&mut iter, "--prefix-cache-ssd-priority-tokens")?
                            .parse()
                            .map_err(|_| ServeError::args("priorité SSD invalide"))?;
                }
                "--preload" => preload = true,
                "--read-timeout-secs" => {
                    read_timeout =
                        Duration::from_secs(parse_positive_u64("--read-timeout-secs", &mut iter)?);
                }
                "--responses-store-mib" => {
                    // Borne haute : la taille reste un plafond mémoire local.
                    responses_store_mib = next_value(&mut iter, "--responses-store-mib")?
                        .parse()
                        .ok()
                        .filter(|mib| *mib <= 1 << 16)
                        .ok_or_else(|| {
                            ServeError::args("--responses-store-mib attend un entier de 0 à 65536")
                        })?;
                }
                "--max-tokens-cap" => {
                    max_tokens_cap = parse_positive_usize("--max-tokens-cap", &mut iter)?;
                }
                "--max-tok-s" => {
                    max_tok_s = Some(
                        saragossa::parse_max_tok_s(&next_value(&mut iter, "--max-tok-s")?)
                            .map_err(ServeError::args)?,
                    );
                }
                "--gpu-share" => {
                    gpu_share = Some(
                        saragossa::parse_gpu_share(&next_value(&mut iter, "--gpu-share")?)
                            .map_err(ServeError::args)?,
                    );
                }
                "--engines" => {
                    engines_cli = Some(parse_engines(&next_value(&mut iter, "--engines")?)?);
                }
                "--idle-unload-secs" => {
                    idle_unload_secs = next_value(&mut iter, "--idle-unload-secs")?
                        .parse()
                        .map_err(|_| ServeError::args("--idle-unload-secs attend un entier"))?;
                }
                "--auto-yield" => auto_yield = true,
                "--power" => {
                    let value = next_value(&mut iter, "--power")?;
                    crate::power_mode::apply_flag(&mut power, "--power", &value)
                        .map_err(ServeError::args)?;
                }
                "--power-temp-c" => {
                    let value = next_value(&mut iter, "--power-temp-c")?;
                    crate::power_mode::apply_flag(&mut power, "--power-temp-c", &value)
                        .map_err(ServeError::args)?;
                }
                "--power-watts" => {
                    let value = next_value(&mut iter, "--power-watts")?;
                    crate::power_mode::apply_flag(&mut power, "--power-watts", &value)
                        .map_err(ServeError::args)?;
                }
                "--background-model" => {
                    let id = next_value(&mut iter, "--background-model")?;
                    if !background_models.contains(&id) {
                        background_models.push(id);
                    }
                }
                "--background-share" => {
                    background_share =
                        saragossa::parse_gpu_share(&next_value(&mut iter, "--background-share")?)
                            .map_err(|e| {
                            ServeError::args(e.replace("--gpu-share", "--background-share"))
                        })?;
                }
                "--help" | "-h" => return Err(ServeError::args(help_text())),
                other => return Err(ServeError::args(format!("argument serve inconnu: {other}"))),
            }
        }
        let engines = match (engines_cli, engines_env) {
            (Some(engines), _) => engines,
            (None, Some(value)) => parse_engines(&value)?,
            (None, None) => profile
                .serve
                .engines
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(1),
        };
        // La CLI gagne : une entrée TOML de même id est ignorée.
        for entry in &profile.models {
            if !models.iter().any(|model| model.id == entry.id) {
                models.push(config_from_entry(entry)?);
            }
        }
        prefix_ssd.bytes()?;
        if engines > 1 && prefix_ssd.directory.is_some() {
            // Le cache SSD est un singleton du process, partagé par les moteurs.
            return Err(ServeError::args(
                "--prefix-cache-ssd-dir est incompatible avec --engines > 1 (cache commun aux moteurs)",
            ));
        }
        validate_tcp_args(&host, port, api_key.as_deref())?;
        Ok(Self {
            host,
            port,
            socket,
            api_key,
            models,
            stt_model,
            diar_model,
            tts_model,
            embed_model,
            decide_model,
            systemone_model,
            enhance_model,
            backend,
            preload,
            read_timeout,
            max_tokens_cap,
            max_tok_s,
            gpu_share,
            idle_unload_secs,
            // invariant: `Profile::validate` borne la part à 10..=100 et le délai à >= 5.
            auto_yield: auto_yield.then(|| super::auto_yield::AutoYield {
                share: profile.serve.auto_yield_share.unwrap_or(25) as u8,
                idle: Duration::from_secs(profile.serve.auto_yield_idle_secs.unwrap_or(60)),
                dynamic: saragossa::runtime_flags::env_flag(
                    "SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC",
                    profile.serve.auto_yield_dynamic.unwrap_or(true),
                ),
            }),
            power,
            prefix_ssd,
            engines,
            background_models,
            background_share,
            responses_store_mib,
        })
    }

    /// Renvoie l'adresse TCP `host:port` si TCP est activé (IPv6 entre crochets).
    pub(super) fn tcp_addr(&self) -> Option<String> {
        self.port.map(|port| match self.host.parse::<IpAddr>() {
            Ok(ip) => SocketAddr::new(ip, port).to_string(),
            Err(_) => format!("{}:{port}", self.host),
        })
    }

    /// L'écoute TCP sort-elle de la machine (hôte non loopback) ?
    pub(super) fn tcp_exposed(&self) -> bool {
        self.port.is_some() && !self.host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
    }

    /// Ajoute un modèle choisi après le parsing, notamment par le picker.
    pub(super) fn add_model(&mut self, model: ServeModelConfig) -> ServeResult<()> {
        upsert_model(&mut self.models, model)
    }
}

fn parse_engines(value: &str) -> ServeResult<usize> {
    value
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|engines| (1..=MAX_ENGINES).contains(engines))
        .ok_or_else(|| ServeError::args(format!("--engines attend un entier de 1 à {MAX_ENGINES}")))
}

/// Renvoie l'aide concise de `serve`.
pub(super) fn help_text() -> String {
    let mut modality_options = String::new();
    let mut modality_help = String::new();
    for (enabled, flag, description) in [
        (
            cfg!(feature = "diar"),
            "--diar-model",
            "Nemotron-3-Diarization on /v1/audio/diarization",
        ),
        (
            cfg!(feature = "stt"),
            "--stt-model",
            "Whisper STT on /v1/audio/transcriptions",
        ),
        (
            cfg!(feature = "tts"),
            "--tts-model",
            "Qwen3 TTS on /v1/audio/speech",
        ),
        (
            cfg!(feature = "embed"),
            "--embed-model",
            "e5-small on /v1/embeddings",
        ),
        (
            cfg!(feature = "decision"),
            "--decide-model",
            "decision model (pplx-decider, THX-02, d3) on /v1/decide",
        ),
        (
            cfg!(feature = "decision"),
            "--systemone-model",
            "Clef on /v1/systemone",
        ),
        (
            cfg!(feature = "denoise"),
            "--enhance-model",
            "DeepFilterNet3 denoising on /v1/audio/enhance",
        ),
    ] {
        if enabled {
            let value = if flag == "--enhance-model" {
                "FILE"
            } else {
                "DIR"
            };
            modality_options.push_str(&format!("[{flag} {value}] "));
            modality_help.push_str(&format!(
                "{flag} enables {description} (opt-in, lazy-loaded).\n"
            ));
        }
    }
    format!(
        "Usage: saragossa serve [--socket PATH] [--port {DEFAULT_PORT}] [--host IP] \\
         [--api-key TOKEN (deprecated, use SARAGOSSA_API_KEY)] [--model ID=DIR|DIR|ORG/REPO]... \\
         [--model-27b DIR] [--model-35b DIR] \\
         {modality_options}[--backend cpu|metal] [--preload] [--max-tok-s R] [--gpu-share 10-100] [--auto-yield] [--power default|quiet|auto|guarded] [--power-temp-c C] [--power-watts W] [--idle-unload-secs N] [--engines N] [--responses-store-mib N] [--profile FILE|low-mem|throughput] [--set section.key=value]...\n\
         Config: optional TOML profile (--profile/--config or SARAGOSSA_CONFIG; `extends = \"low-mem\"` inside a file); precedence CLI/--set > env > TOML > preset > default. SIGHUP reloads serve.read_timeout_secs, serve.max_tokens_cap, serve.max_tok_s, serve.gpu_share, serve.idle_unload_secs and the [[models]] list (id, path) only. See `saragossa config print`.\n\
         Upgrade (Unix): SIGUSR2 starts the same binary path (or --upgrade-binary PATH) with the same arguments on the inherited listening socket, then the old process drains for at most serve.drain_timeout_secs (30) and exits; enhance h2/WebTransport listeners follow. serve.relay_mode=auto|parallel|sequential (auto: sequential only if the memory guard refuses two resident processes).\n\
         SSD (opt-in): --prefix-cache-ssd-dir DIR --prefix-cache-ssd-gib 32; \
         --prefix-cache-ssd-priority-tokens 4096 (0 disables priority).\n\
         Models: repeat --model to expose any supported checkpoint. A bare path \\
         gets its directory name as alias; ORG/REPO is resolved through the local \\
         Hugging Face cache and downloaded when incomplete. Without --model, a TTY \\
         opens a local-model picker. \\
         Backward-compatible aliases: --model-27b registers reti-27b, \\
         --model-35b registers reti-35b.\n\
         {modality_help}Safety defaults: --read-timeout-secs {DEFAULT_READ_TIMEOUT_SECS}, \\
         --max-tokens-cap {DEFAULT_MAX_TOKENS_CAP}.\n\
         Idle unload: --idle-unload-secs N (serve.idle_unload_secs, \
         SARAGOSSA_RUST_IDLE_UNLOAD_SECS, hot-reloadable, 0 = off, default) drops all \
         models after N idle seconds; the next request reloads them. --preload models \
         are unloaded too.\n\
         Auto yield (macOS, opt-in): --auto-yield (serve.auto_yield, SARAGOSSA_SERVE_AUTO_YIELD) \
         lowers the GPU share while keyboard or mouse input is seen, and restores the \
         configured share after serve.auto_yield_idle_secs (60) idle seconds; output tokens \
         are unchanged, only timing. The share follows the GPU use of other processes \
         (100 - theirs - 10, within 10..=50, ioreg average over 5 s); \
         serve.auto_yield_dynamic = false (SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC=0) pins it to \
         serve.auto_yield_share (25), also the starting and fallback share.\n\
         Quiet mode (macOS Metal, opt-in): --power quiet (serve.power) lowers the GPU share \
         (10..=90) to keep the mean GPU temperature (SMC Tg*) under --power-temp-c (55) and \
         the mean system power (SMC PSTR, 5 s) under --power-watts (30), which kept the fans \
         off on an M5 Max (about 5 tok/s on a 27B); --power auto does \
         it on battery only. Unreadable sensors pin the share to 25. Combined with \
         --gpu-share and --auto-yield by minimum; SARAGOSSA_RUST_POWER_QUIET=0 disables it.\n\
         Guarded mode: --power guarded anticipates heating using the maximum readable GPU sensor,\n\
         pauses new Metal submissions near --power-temp-c and resumes after cooling.\n\
         Missing/stale sensors close admission; a wait over 10 s fails the request. This is not a hardware temperature guarantee.\n\
         Priorities: --background-model ID (repeatable, serve.background_models) marks a \
         chat model as background; while any other request runs (realtime: audio routes, \
         chat on other models), background generation drops to --background-share N \
         (serve.background_share, 10..=100, default 10) of the GPU, the minimum with \
         --gpu-share and --auto-yield; useful with --engines > 1. Output tokens are \
         unchanged. SARAGOSSA_SERVE_PRIORITY=0 disables it.\n\
         Engines: --engines N (serve.engines, SARAGOSSA_SERVE_ENGINES, 1..={MAX_ENGINES}, \
         default 1, not hot-reloadable) runs N inference threads on one shared copy of the \
         weights, each with its own KV, scratch and block prefix cache; 1 keeps the serial \
         engine. With N > 1 the decoder's internal prefix cache (MTP/DFlash) and the TTS \
         prefill memo are disabled, --prefix-cache-ssd-dir is refused, request batching is \
         off and a request panic stops the process. Limits: one Metal command queue per model is shared (first sound grows \
         about linearly with N), streamed STT chunks are serialized across engines, a model \
         load holds the weight registry lock, a derived weight may be built twice on the \
         first concurrent call. See docs/perf/serve-multi-moteur.md.\n\
         Default transport: Unix socket {DEFAULT_SOCKET} (0600). \\
         --port enables TCP on --host (default {DEFAULT_HOST}) and requires \\
         {API_KEY_ENV} (or --api-key); a non-loopback --host such as 0.0.0.0 is \\
         plain HTTP: put an HTTPS proxy in front (tailscale serve, Caddy).\n\
         Responses store: POST /v1/responses keeps each response in memory (store, default \
         true; never on disk) for GET|DELETE /v1/responses/ID, GET /v1/responses/ID/input_items \
         and previous_response_id; --responses-store-mib N (default 64, 0 disables) caps \
         its size, with at most 1024 responses kept 24 h each, least recently used evicted.\n\
         Endpoints: GET /v1/models, POST /v1/chat/completions, POST /v1/responses, \\
         POST /v1/audio/transcriptions, POST /v1/audio/translations, POST /v1/audio/transcriptions/stream, \
         POST /v1/audio/diarization, POST /v1/audio/speech, POST /v1/audio/enhance, POST /v1/embeddings, POST /v1/decide, POST /v1/systemone, \
         GET /v1/realtime (WebSocket)"
    )
}

fn require_feature(flag: &str, feature: &str, enabled: bool) -> ServeResult<()> {
    if !enabled {
        return Err(ServeError::args(format!(
            "{flag} indisponible: compilé sans la feature {feature}"
        )));
    }
    Ok(())
}

fn validate_tcp_args(host: &str, port: Option<u16>, api_key: Option<&str>) -> ServeResult<()> {
    if port.is_none() {
        return Ok(());
    }
    // NOTE: une IP seulement, pas de nom résolu : l'interface d'écoute reste
    // explicite. Le bearer est exigé sur toute écoute TCP, loopback ou non.
    if host.parse::<IpAddr>().is_err() {
        return Err(ServeError::args(format!(
            "--host attend une adresse IP (127.0.0.1, 0.0.0.0, ::), reçu {host:?}"
        )));
    }
    if api_key.map(str::is_empty).unwrap_or(true) {
        return Err(ServeError::args(format!(
            "--port requiert --api-key TOKEN ou {API_KEY_ENV}=TOKEN"
        )));
    }
    Ok(())
}

pub(super) fn parse_model_registration(value: &str) -> ServeResult<ServeModelConfig> {
    let value = value.trim();
    if let Some((id, path)) = value.split_once('=') {
        let id = id.trim();
        let path = path.trim();
        if id.is_empty() {
            return Err(ServeError::args("--model: id vide"));
        }
        if path.is_empty() {
            return Err(ServeError::args(format!("--model {id}: chemin vide")));
        }
        return Ok(ServeModelConfig {
            id: id.to_string(),
            path: PathBuf::from(path),
            hf_repo: None,
        });
    }
    if value.is_empty() {
        return Err(ServeError::args("--model: référence vide"));
    }
    let id = model_alias(value)?;
    let hf_repo = (!Path::new(value).exists() && hf_resolve::is_hf_model_id(value))
        .then(|| value.to_string());
    Ok(ServeModelConfig {
        id,
        path: PathBuf::from(value),
        hf_repo,
    })
}

/// Convertit une entrée `[[models]]` ; une référence HF nue est résolue au lancement.
pub(super) fn config_from_entry(entry: &ModelEntry) -> ServeResult<ServeModelConfig> {
    if entry.id.trim().is_empty() || entry.path.trim().is_empty() {
        return Err(ServeError::args("[[models]]: id et path requis"));
    }
    let hf_repo = (!Path::new(&entry.path).exists() && hf_resolve::is_hf_model_id(&entry.path))
        .then(|| entry.path.clone());
    Ok(ServeModelConfig {
        id: entry.id.trim().to_string(),
        path: PathBuf::from(entry.path.trim()),
        hf_repo,
    })
}

fn model_alias(value: &str) -> ServeResult<String> {
    Path::new(value)
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .map(ToString::to_string)
        .ok_or_else(|| {
            ServeError::args(format!(
                "--model {value}: impossible de déduire un alias depuis le dernier segment"
            ))
        })
}
fn upsert_model(models: &mut Vec<ServeModelConfig>, model: ServeModelConfig) -> ServeResult<()> {
    if let Some(index) = models.iter().position(|entry| entry.id == model.id) {
        models[index] = model;
        return Ok(());
    }
    models.push(model);
    Ok(())
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &'static str) -> ServeResult<String> {
    iter.next()
        .ok_or_else(|| ServeError::args(format!("valeur manquante pour {flag}")))
}

fn parse_positive_u64(
    flag: &'static str,
    iter: &mut impl Iterator<Item = String>,
) -> ServeResult<u64> {
    let value = next_value(iter, flag)?;
    let parsed = value
        .parse::<u64>()
        .map_err(|e| ServeError::args(format!("{flag} invalide: {e}")))?;
    if parsed == 0 {
        return Err(ServeError::args(format!("{flag} doit être > 0")));
    }
    Ok(parsed)
}

fn parse_positive_usize(
    flag: &'static str,
    iter: &mut impl Iterator<Item = String>,
) -> ServeResult<usize> {
    let value = next_value(iter, flag)?;
    let parsed = value
        .parse::<usize>()
        .map_err(|e| ServeError::args(format!("{flag} invalide: {e}")))?;
    if parsed == 0 {
        return Err(ServeError::args(format!("{flag} doit être > 0")));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_power_mode_is_opt_in_and_parses_target() {
        let off = ServeArgs::parse(["--model", "a=/x/a"].map(String::from))
            .expect("invariant: valid minimal arguments");
        assert_eq!(off.power.mode, crate::power_mode::Power::Default);
        let guarded = ServeArgs::parse(
            [
                "--model",
                "a=/x/a",
                "--power",
                "guarded",
                "--power-temp-c",
                "60",
            ]
            .map(String::from),
        )
        .expect("invariant: valid guarded arguments");
        assert_eq!(guarded.power.mode, crate::power_mode::Power::Guarded);
        assert_eq!(guarded.power.temp_c, 60.0);
    }

    #[test]
    fn idle_unload_secs_defaults_to_off_and_parses() {
        let off = ServeArgs::parse(["--model".into(), "a=/x/a".into()]).expect("args");
        assert_eq!(off.idle_unload_secs, 0);
        let on =
            ServeArgs::parse(["--model", "a=/x/a", "--idle-unload-secs", "90"].map(String::from))
                .expect("args");
        assert_eq!(on.idle_unload_secs, 90);
    }

    #[test]
    fn background_models_default_to_none_and_merge_profile_and_cli() {
        let off = ServeArgs::parse(["--model".into(), "a=/x/a".into()]).expect("args");
        assert_eq!((off.background_models.len(), off.background_share), (0, 10));
        let profile = saragossa::runtime_flags::Profile::parse(
            "[serve]\nbackground_models = [\"a\"]\nbackground_share = 30\n",
        )
        .expect("profil");
        let args = ServeArgs::parse_with(
            &profile,
            ["--background-model", "b", "--background-model", "a"].map(String::from),
        )
        .expect("args");
        assert_eq!(args.background_models, ["a", "b"]);
        assert_eq!(args.background_share, 30);
        let cli = ServeArgs::parse_with(&profile, ["--background-share", "15"].map(String::from))
            .expect("args");
        assert_eq!(cli.background_share, 15, "la CLI gagne");
        assert!(ServeArgs::parse(["--background-share", "5"].map(String::from)).is_err());
        assert!(
            saragossa::runtime_flags::Profile::parse("[serve]\nbackground_share = 5\n").is_err()
        );
    }

    #[test]
    fn auto_yield_is_off_by_default_and_set_by_cli_env_or_profile() {
        use super::super::auto_yield::AutoYield;
        let base = ["--model", "a=/x/a"].map(String::from);
        let off = ServeArgs::parse(base.clone()).expect("args");
        assert_eq!(off.auto_yield, None, "défaut inchangé");
        let default = Some(AutoYield {
            share: 25,
            idle: Duration::from_secs(60),
            dynamic: true,
        });
        let mut cli = base.to_vec();
        cli.push("--auto-yield".into());
        assert_eq!(ServeArgs::parse(cli).expect("cli").auto_yield, default);
        with_env("SARAGOSSA_SERVE_AUTO_YIELD", "1", || {
            assert_eq!(
                ServeArgs::parse(base.clone()).expect("env").auto_yield,
                default
            );
        });
        let profile = saragossa::runtime_flags::Profile::parse(
            "[serve]\nauto_yield = true\nauto_yield_share = 40\nauto_yield_idle_secs = 9\nauto_yield_dynamic = false\n",
        )
        .expect("profil");
        let tuned = Some(AutoYield {
            share: 40,
            idle: Duration::from_secs(9),
            dynamic: false,
        });
        let parsed = ServeArgs::parse_with(&profile, base.to_vec()).expect("profil");
        assert_eq!(parsed.auto_yield, tuned);
        with_env("SARAGOSSA_SERVE_AUTO_YIELD", "0", || {
            let parsed = ServeArgs::parse_with(&profile, base.to_vec()).expect("env 0");
            assert_eq!(
                parsed.auto_yield, None,
                "l'environnement prime sur le profil"
            );
        });
        for bad in ["auto_yield_share = 5", "auto_yield_idle_secs = 4"] {
            assert!(
                saragossa::runtime_flags::Profile::parse(&format!("[serve]\n{bad}\n")).is_err()
            );
        }
    }

    #[test]
    fn engines_default_to_one_and_are_bounded() {
        let parse = |value: &str| {
            ServeArgs::parse(["--model", "a=/x/a", "--engines", value].map(String::from))
                .map(|args| args.engines)
        };
        let default = ServeArgs::parse(["--model".into(), "a=/x/a".into()]).expect("args");
        assert_eq!(default.engines, 1);
        assert_eq!(parse("6").ok(), Some(6));
        for refused in ["0", "17", "x"] {
            assert!(parse(refused).is_err(), "{refused}");
        }
        // CLI > environnement, même invalide ; sans CLI, l'environnement compte.
        with_env("SARAGOSSA_SERVE_ENGINES", "17", || {
            assert_eq!(parse("2").ok(), Some(2));
            assert!(ServeArgs::parse(["--model".into(), "a=/x/a".into()]).is_err());
        });
        let ssd = ServeArgs::parse(
            [
                "--model",
                "a=/x/a",
                "--engines",
                "2",
                "--prefix-cache-ssd-dir",
                "/tmp/x",
            ]
            .map(String::from),
        );
        assert!(ssd.is_err_and(|e| e.to_string().contains("incompatible")));
        with_env("SARAGOSSA_SERVE_ENGINES", "3", || {
            let args = ServeArgs::parse(["--model".into(), "a=/x/a".into()]).expect("args");
            assert_eq!(args.engines, 3);
        });
    }

    #[test]
    fn profile_sets_defaults_and_cli_wins() {
        let profile = Profile::parse(
            "[engine]\nbackend = \"cpu\"\npreload = true\n\
             [serve]\nread_timeout_secs = 9\nmax_tokens_cap = 100\n",
        )
        .expect("profil valide");
        let from_file = ServeArgs::parse_with(&profile, Vec::new()).expect("args");
        assert_eq!(from_file.backend, RuntimeKind::Cpu);
        assert!(from_file.preload);
        assert_eq!(from_file.read_timeout, Duration::from_secs(9));
        assert_eq!(from_file.max_tokens_cap, 100);
        let cli = ServeArgs::parse_with(
            &profile,
            ["--read-timeout-secs", "5", "--max-tokens-cap", "7"].map(String::from),
        )
        .expect("args");
        assert_eq!(cli.read_timeout, Duration::from_secs(5));
        assert_eq!(cli.max_tokens_cap, 7);
    }

    #[test]
    fn modality_options_follow_compiled_features() {
        let help = help_text();
        for (enabled, flag, feature) in [
            (cfg!(feature = "diar"), "--diar-model", "diar"),
            (cfg!(feature = "stt"), "--stt-model", "stt"),
            (cfg!(feature = "tts"), "--tts-model", "tts"),
            (cfg!(feature = "embed"), "--embed-model", "embed"),
            (cfg!(feature = "denoise"), "--enhance-model", "denoise"),
            (cfg!(feature = "decision"), "--decide-model", "decision"),
            (cfg!(feature = "decision"), "--systemone-model", "decision"),
        ] {
            assert_eq!(help.contains(flag), enabled, "{flag}");
            let parsed = ServeArgs::parse([flag.to_string(), "/m/modality".to_string()]);
            if enabled {
                let args = parsed.expect("invariant: modalité compilée acceptée");
                let path = match feature {
                    "decision" if flag == "--decide-model" => args.decide_model,
                    "decision" => args.systemone_model,
                    "diar" => args.diar_model,
                    "stt" => args.stt_model,
                    "tts" => args.tts_model,
                    "denoise" => args.enhance_model,
                    _ => args.embed_model,
                };
                assert_eq!(path, Some(PathBuf::from("/m/modality")));
            } else {
                let expected = format!("compilé sans la feature {feature}");
                let error = parsed.expect_err("invariant: modalité absente refusée");
                assert!(error.to_string().contains(&expected));
                for values in [
                    vec![flag],
                    vec!["--model", "llm=/m/llm", flag, "/m/modality"],
                    vec![flag, "/m/modality", "--model", "llm=/m/llm"],
                ] {
                    let error = ServeArgs::parse(values.into_iter().map(str::to_string))
                        .expect_err("invariant: option absente refusée avant la sélection LLM");
                    assert!(error.to_string().contains(&expected));
                }
            }
        }
    }

    #[test]
    fn parse_defaults_to_unix_socket_without_implicit_models() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: defaults valides");

        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, None);
        assert_eq!(args.socket, PathBuf::from(DEFAULT_SOCKET));
        assert_eq!(args.api_key, None);
        assert!(args.models.is_empty());
        assert_eq!(args.backend, RuntimeKind::default_backend());
        assert!(!args.preload);
        assert_eq!(
            args.read_timeout,
            Duration::from_secs(DEFAULT_READ_TIMEOUT_SECS)
        );
        assert_eq!(args.max_tokens_cap, DEFAULT_MAX_TOKENS_CAP);
    }

    #[test]
    fn parse_accepts_repeatable_models_socket_and_tcp_token() {
        let args = ServeArgs::parse([
            "--port".to_string(),
            "8090".to_string(),
            "--socket".to_string(),
            "/tmp/saragossa.sock".to_string(),
            "--model".to_string(),
            "reti-35b=/m/35".to_string(),
            "--model".to_string(),
            "qwen-7b=/m/7".to_string(),
            "--api-key".to_string(),
            "secret".to_string(),
            "--preload".to_string(),
            "--read-timeout-secs".to_string(),
            "12".to_string(),
            "--max-tokens-cap".to_string(),
            "2048".to_string(),
        ])
        .expect("invariant: args valides");

        assert_eq!(args.port, Some(8090));
        assert_eq!(args.socket, PathBuf::from("/tmp/saragossa.sock"));
        assert_eq!(args.api_key, Some("secret".to_string()));
        assert_eq!(
            args.tcp_addr().expect("invariant: tcp activé"),
            "127.0.0.1:8090"
        );
        assert_eq!(
            args.models,
            vec![
                ServeModelConfig {
                    id: "reti-35b".to_string(),
                    path: PathBuf::from("/m/35"),
                    hf_repo: None,
                },
                ServeModelConfig {
                    id: "qwen-7b".to_string(),
                    path: PathBuf::from("/m/7"),
                    hf_repo: None,
                },
            ]
        );
        assert!(args.preload);
        assert_eq!(args.read_timeout, Duration::from_secs(12));
        assert_eq!(args.max_tokens_cap, 2048);
    }

    #[test]
    fn parse_accepts_legacy_model_aliases() {
        let args = ServeArgs::parse([
            "--model-27b".to_string(),
            "/m/27".to_string(),
            "--model-35b".to_string(),
            "/m/35".to_string(),
        ])
        .expect("invariant: aliases valides");

        assert_eq!(
            args.models,
            vec![
                ServeModelConfig {
                    id: "reti-27b".to_string(),
                    path: PathBuf::from("/m/27"),
                    hf_repo: None,
                },
                ServeModelConfig {
                    id: "reti-35b".to_string(),
                    path: PathBuf::from("/m/35"),
                    hf_repo: None,
                },
            ]
        );
    }

    #[test]
    fn parse_alias_overrides_repeatable_model_id() {
        let args = ServeArgs::parse([
            "--model".to_string(),
            "reti-35b=/old".to_string(),
            "--model-35b".to_string(),
            "/new".to_string(),
        ])
        .expect("invariant: override valide");

        assert_eq!(args.models.len(), 1);
        assert_eq!(args.models[0].id, "reti-35b");
        assert_eq!(args.models[0].path, PathBuf::from("/new"));
    }

    #[test]
    fn parse_accepts_bare_path_with_automatic_alias() {
        let temp = tempfile::tempdir().expect("invariant: tempdir disponible");
        let model = temp.path().join("Qwen-local");
        std::fs::create_dir(&model).expect("invariant: dossier modèle créé");

        let args = ServeArgs::parse(["--model".to_string(), model.to_string_lossy().into_owned()])
            .expect("invariant: chemin nu accepté");

        assert_eq!(args.models[0].id, "Qwen-local");
        assert_eq!(args.models[0].path, model);
        assert_eq!(args.models[0].hf_repo, None);
    }

    #[test]
    fn parse_accepts_hf_id_with_repo_alias() {
        let args = ServeArgs::parse(["--model".to_string(), "mlx-community/Qwen3-4B".to_string()])
            .expect("invariant: id HF accepté");

        assert_eq!(args.models[0].id, "Qwen3-4B");
        assert_eq!(
            args.models[0].hf_repo.as_deref(),
            Some("mlx-community/Qwen3-4B")
        );
    }

    #[test]
    fn parse_keeps_explicit_alias_path_lazy() {
        let args = ServeArgs::parse(["--model".to_string(), "custom=missing/local".to_string()])
            .expect("invariant: alias historique accepté");

        assert_eq!(args.models[0].id, "custom");
        assert_eq!(args.models[0].path, PathBuf::from("missing/local"));
        assert_eq!(args.models[0].hf_repo, None);
    }

    #[test]
    fn parse_rejects_tcp_without_token() {
        let error = validate_tcp_args(DEFAULT_HOST, Some(8090), None)
            .expect_err("invariant: token requis en TCP");

        assert!(error.to_string().contains("--port requiert --api-key"));
    }

    #[test]
    fn parse_accepts_explicit_network_host_with_token_only() {
        let args = |host: &str, key: Option<&str>| {
            let mut raw = vec!["--port", "8090", "--host", host];
            raw.extend(key.map(|key| ["--api-key", key]).into_iter().flatten());
            ServeArgs::parse(raw.into_iter().map(str::to_string))
        };
        let lan = args("0.0.0.0", Some("secret")).expect("invariant: hôte réseau explicite");
        assert_eq!(lan.tcp_addr().as_deref(), Some("0.0.0.0:8090"));
        assert!(lan.tcp_exposed());
        let v6 = args("::", Some("secret")).expect("invariant: IPv6 accepté");
        assert_eq!(v6.tcp_addr().as_deref(), Some("[::]:8090"));
        let local = args("127.0.0.1", Some("secret")).expect("invariant: loopback");
        assert!(!local.tcp_exposed());

        let error = args("0.0.0.0", None).expect_err("invariant: bearer requis hors loopback");
        assert!(error.to_string().contains("--port requiert --api-key"));
        let error = args("box.local", Some("secret")).expect_err("invariant: IP exigée");
        assert!(error.to_string().contains("adresse IP"));
    }

    #[test]
    fn parse_rejects_zero_limits() {
        let timeout = ServeArgs::parse(["--read-timeout-secs".to_string(), "0".to_string()])
            .expect_err("invariant: timeout nul refusé");
        assert!(timeout.to_string().contains("> 0"));

        let cap = ServeArgs::parse(["--max-tokens-cap".to_string(), "0".to_string()])
            .expect_err("invariant: cap nul refusé");
        assert!(cap.to_string().contains("> 0"));
    }
}

#[cfg(test)]
mod ssd_tests {
    use super::*;
    #[test]
    fn explicit_ssd_options_and_invalid_budgets() {
        let args = ServeArgs::parse(
            [
                "--prefix-cache-ssd-dir",
                "/cache",
                "--prefix-cache-ssd-gib",
                "8",
                "--prefix-cache-ssd-priority-tokens",
                "0",
            ]
            .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(args.prefix_ssd.directory, Some(PathBuf::from("/cache")));
        assert_eq!(args.prefix_ssd.bytes().unwrap(), 8 << 30);
        assert_eq!(args.prefix_ssd.priority_tokens, 0);
        for value in ["0", "18446744073709551615", "wrong"] {
            assert!(
                ServeArgs::parse(["--prefix-cache-ssd-gib", value].map(str::to_owned)).is_err()
            );
        }
    }
}
