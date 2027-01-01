//! Parsing des options de `saragossa serve`.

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
/// Cap on `--engines`: beyond it, per-engine memory and GPU sharing
/// make the gain illusory on a single machine.
const MAX_ENGINES: usize = 16;

/// Launch configuration of the server.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ServeArgs {
    /// Adresse TCP locale.
    pub(super) host: String,
    /// Local TCP port if enabled.
    pub(super) port: Option<u16>,
    /// Socket Unix locale.
    pub(super) socket: PathBuf,
    /// Opt in to same-user control on the Unix listener.
    pub(super) admin: bool,
    /// Dedicated control socket when the inference listener uses TCP.
    pub(super) admin_socket: Option<PathBuf>,
    /// Re-read the complete registry from a separate TOML on SIGHUP.
    pub(super) models_file: bool,
    /// Optional bearer token for the TCP transport.
    pub(super) api_key: Option<String>,
    /// Registry of the exposed models.
    pub(super) models: Vec<ServeModelConfig>,
    /// Directory of the Whisper STT model exposed on `/v1/audio/transcriptions`.
    pub(super) stt_model: Option<PathBuf>,
    /// Directory of the diarization model exposed on `/v1/audio/diarization`.
    pub(super) diar_model: Option<PathBuf>,
    /// Directory of the Qwen3 TTS model exposed on `/v1/audio/speech`.
    pub(super) tts_model: Option<PathBuf>,
    /// Directory of the e5-small embeddings model exposed on `/v1/embeddings`.
    pub(super) embed_model: Option<PathBuf>,
    /// Decision model (pplx-decider, THX-02, d3) exposed on `/v1/decide`.
    pub(super) decide_model: Option<PathBuf>,
    /// Clef model exposed on `/v1/systemone`.
    pub(super) systemone_model: Option<PathBuf>,
    /// DeepFilterNet3 weights (`dfn3.safetensors`) exposed on `/v1/audio/enhance`.
    pub(super) enhance_model: Option<PathBuf>,
    /// Inference backend.
    pub(super) backend: RuntimeKind,
    /// Loads all models at startup.
    pub(super) preload: bool,
    /// Read timeout per accepted connection.
    pub(super) read_timeout: Duration,
    /// Hard cap on the per-request generation budget.
    pub(super) max_tokens_cap: usize,
    /// Decode cap in tokens per second, hot-reloadable.
    pub(super) max_tok_s: Option<f64>,
    /// Target GPU and CPU share (1 to 100), hot-reloadable.
    pub(super) gpu_share: Option<u8>,
    /// Idle time without requests before models are unloaded (0: never), hot-reloadable.
    pub(super) idle_unload_secs: u64,
    /// Automatic GPU yielding while the user is using the Mac (`None`: off).
    pub(super) auto_yield: Option<super::auto_yield::AutoYield>,
    /// Quiet mode (`--power`, `serve.power`).
    pub(super) power: crate::power_mode::PowerConfig,
    /// Opt-in persistent cache.
    pub(super) prefix_ssd: saragossa::runtime_flags::ServePrefixSsdOptions,
    /// Operator-defined namespace, scoped to this server's authenticated tenant.
    pub(super) prefix_ssd_namespace: Option<[u8; 32]>,
    /// Parallel inference engines sharing the weights (1: serial engine).
    pub(super) engines: usize,
    /// "Background" class models (empty: no class, previous behavior).
    pub(super) background_models: Vec<String>,
    /// GPU share of the background class during a realtime request (10 to 100).
    pub(super) background_share: u8,
    /// Cap on the `/v1/responses` store in MiB (0: `store` ignored).
    pub(super) responses_store_mib: usize,
    /// Explicit launch features unavailable to Flash-Next; checked before loading.
    pub(super) qwen4_unsupported_option: Option<&'static str>,
    pub(super) qwen4_prefix_cache: Option<bool>,
    pub(super) qwen4_prefix_bytes: usize,
    pub(super) qwen4_prefix_blocks: usize,
}

/// Model exposed by `saragossa serve`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ServeModelConfig {
    /// Identifiant OpenAI servi.
    pub(super) id: String,
    /// Local directory of the model.
    pub(super) path: PathBuf,
    /// Bare HF identifier to resolve before starting the server.
    pub(super) hf_repo: Option<String>,
}

// `parse_with` reads the environment: each test call takes the read lock,
// [`with_env`] the write lock. The thread holding the write lock reads without locking.
#[cfg(test)]
static ENV_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());
#[cfg(test)]
thread_local!(static ENV_OWNER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// Runs `f` with `name=value`, shielded from the other test `parse_with` calls,
/// then restores the original value, even on panic.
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
    let _restore = Restore(name, saragossa::runtime_flags::env_var_os_exact(name));
    ENV_OWNER.set(true);
    std::env::set_var(name, value);
    f()
}

impl ServeArgs {
    /// The parser rejects options for modalities omitted from this build.
    pub(super) fn has_non_chat_model(&self) -> bool {
        self.embed_model.is_some()
            || self.stt_model.is_some()
            || self.tts_model.is_some()
            || self.enhance_model.is_some()
            || self.diar_model.is_some()
            || self.decide_model.is_some()
            || self.systemone_model.is_some()
    }

    /// Parses the options without a profile.
    #[cfg(test)]
    pub(super) fn parse(args: impl IntoIterator<Item = String>) -> ServeResult<Self> {
        Self::parse_with(&Profile::default(), args)
    }

    /// Parses the options; `profile` provides the defaults, the CLI wins.
    pub(super) fn parse_with(
        profile: &Profile,
        args: impl IntoIterator<Item = String>,
    ) -> ServeResult<Self> {
        #[cfg(test)]
        let _env = (!ENV_OWNER.get()).then(|| ENV_LOCK.read().unwrap_or_else(|e| e.into_inner()));
        let mut host = DEFAULT_HOST.to_string();
        let mut port = None;
        let mut socket = PathBuf::from(DEFAULT_SOCKET);
        let mut admin = false;
        let mut admin_socket = None;
        let mut models_file = None;
        let mut api_key =
            saragossa::runtime_flags::env_var_exact(API_KEY_ENV).filter(|value| !value.is_empty());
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
                .map_err(|_| ServeError::args("serve.max_tokens_cap out of range"))?,
            None => DEFAULT_MAX_TOKENS_CAP,
        };
        // `env_var` applies the convention of the other keys: CLI > `--set` > env > profile.
        let mut max_tok_s = saragossa::runtime_flags::env_var("SARAGOSSA_RUST_MAX_TOK_S")
            .and_then(|v| saragossa::parse_max_tok_s(v.trim()).ok())
            .or(profile.serve.max_tok_s);
        // invariant: `Profile::validate` bounds `serve.gpu_share` to 10..=100.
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
        let mut auto_yield_adaptive = saragossa::runtime_flags::env_flag(
            "SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE",
            profile.serve.auto_yield_adaptive.unwrap_or(false),
        );
        // invariant: `Profile::validate` only admits valid modes and thresholds.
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
            watts: profile.serve.power_watts,
        };
        let mut prefix_ssd = saragossa::runtime_flags::ServePrefixSsdOptions::from_env()?;
        let mut namespace = None;
        let mut qwen4_unsupported_option = None;
        // The generic caches default on. Only an explicit switch opts this
        // family in. A profile supplying just a budget leaves reuse off.
        use saragossa::runtime_flags as flags;
        let mut qwen4_prefix_cache = [
            "SARAGOSSA_SERVE_PREFIX_CACHE",
            "SARAGOSSA_RUST_PREFIX_CACHE",
        ]
        .into_iter()
        .find(|name| flags::env_var(name).is_some())
        .map(|name| flags::env_flag(name, false));
        let mut qwen4_prefix_bytes_cli = None;
        // invariant: `Profile::validate` bounds `serve.engines` to 1..=16.
        // Validated after the CLI: `--engines` wins over an invalid environment value.
        let engines_env = saragossa::runtime_flags::env_var("SARAGOSSA_SERVE_ENGINES");
        let mut background_models = profile.serve.background_models.clone().unwrap_or_default();
        // invariant: `Profile::validate` bounds `serve.background_share` to 10..=100.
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
                            .map_err(|e| ServeError::args(format!("--port invalid: {e}")))?,
                    )
                }
                "--socket" => socket = next_value(&mut iter, "--socket")?.into(),
                "--admin" => admin = true,
                #[cfg(unix)]
                "--admin-socket" => {
                    admin_socket = Some(PathBuf::from(next_value(&mut iter, "--admin-socket")?))
                }
                "--models-file" => models_file = Some(next_value(&mut iter, "--models-file")?),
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
                "--qwen4-prefix-cache" => qwen4_prefix_cache = Some(true),
                "--qwen4-prefix-cache-bytes" => {
                    qwen4_prefix_bytes_cli = Some(
                        next_value(&mut iter, "--qwen4-prefix-cache-bytes")?
                            .parse()
                            .map_err(|_| ServeError::args("invalid Qwen4 prefix byte cap"))?,
                    );
                }
                "--prefix-cache-ssd-dir" => {
                    qwen4_unsupported_option = Some("SSD caching");
                    prefix_ssd.directory =
                        Some(next_value(&mut iter, "--prefix-cache-ssd-dir")?.into())
                }
                "--prefix-cache-ssd-share" => {
                    namespace = Some(next_value(&mut iter, "--prefix-cache-ssd-share")?);
                }
                "--prefix-cache-ssd-gib" => {
                    qwen4_unsupported_option = Some("SSD caching");
                    prefix_ssd.gib = parse_positive_u64("--prefix-cache-ssd-gib", &mut iter)?
                }
                "--prefix-cache-ssd-priority-tokens" => {
                    qwen4_unsupported_option = Some("SSD caching");
                    prefix_ssd.priority_tokens =
                        next_value(&mut iter, "--prefix-cache-ssd-priority-tokens")?
                            .parse()
                            .map_err(|_| ServeError::args("invalid SSD priority"))?;
                }
                "--preload" => preload = true,
                "--read-timeout-secs" => {
                    read_timeout =
                        Duration::from_secs(parse_positive_u64("--read-timeout-secs", &mut iter)?);
                }
                "--responses-store-mib" => {
                    // Upper bound: the size stays a local memory cap.
                    responses_store_mib = next_value(&mut iter, "--responses-store-mib")?
                        .parse()
                        .ok()
                        .filter(|mib| *mib <= 1 << 16)
                        .ok_or_else(|| {
                            ServeError::args(
                                "--responses-store-mib expects an integer from 0 to 65536",
                            )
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
                        .map_err(|_| ServeError::args("--idle-unload-secs expects an integer"))?;
                }
                "--auto-yield" => auto_yield = true,
                "--auto-yield-adaptive" => {
                    auto_yield = true;
                    auto_yield_adaptive = true;
                }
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
                other => return Err(ServeError::args(format!("unknown serve argument: {other}"))),
            }
        }
        // The generic caches still use their own limits with a Qwen4 override.
        let limit =
            |name| flags::prefix_cache_limit(name).map_err(|e| ServeError::args(e.to_string()));
        let capacity = limit("SARAGOSSA_RUST_PREFIX_CACHE_CAP")?;
        let decoder_bytes = limit("SARAGOSSA_RUST_PREFIX_CACHE_BYTES")?;
        let serve_bytes = limit("SARAGOSSA_SERVE_PREFIX_CACHE_BYTES")?;
        let qwen4_prefix_blocks = flags::serve_prefix_cache_blocks()
            .min(flags::serve_prefix_blocks_per_session())
            .min(capacity.unwrap_or(usize::MAX));
        let qwen4_prefix_bytes = qwen4_prefix_bytes_cli
            .or(serve_bytes)
            .or(decoder_bytes)
            .or(profile.serve.prefix_cache_bytes.map(|bytes| bytes as usize))
            .unwrap_or(flags::DEFAULT_PREFIX_CACHE_BYTES);
        let engines = match (engines_cli, engines_env) {
            (Some(engines), _) => engines,
            (None, Some(value)) => parse_engines(&value)?,
            (None, None) => profile
                .serve
                .engines
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(1),
        };
        if let Some(path) = &models_file {
            if !models.is_empty() || !profile.models.is_empty() {
                return Err(ServeError::args(
                    "--models-file must be the only source of models",
                ));
            }
            models = read_models(path)?;
        }
        if admin_socket.is_some() && port.is_none() {
            return Err(ServeError::args(
                "--admin-socket requires --port, use --admin with --socket",
            ));
        }
        // The CLI wins: a TOML entry with the same id is ignored.
        for entry in &profile.models {
            if !models.iter().any(|model| model.id == entry.id) {
                models.push(config_from_entry(entry)?);
            }
        }
        super::qwen4::validate_engines(&models, engines)?;
        prefix_ssd.bytes()?;
        if prefix_ssd.directory.is_none() && profile.serve.prefix_ssd == Some(true) {
            prefix_ssd.directory = Some(default_ssd_directory(
                saragossa::runtime_flags::env_var_os_exact,
            )?);
        }
        if prefix_ssd.directory.is_some() {
            qwen4_unsupported_option = Some("SSD caching");
        } else if namespace.is_some() {
            return Err(ServeError::args(
                "--prefix-cache-ssd-share requires --prefix-cache-ssd-dir or serve.prefix_ssd=true",
            ));
        }
        if admin && port.is_some() {
            return Err(ServeError::args(
                "--admin requires a Unix socket and cannot use --port",
            ));
        }
        validate_tcp_args(&host, port, api_key.as_deref())?;
        let prefix_ssd_namespace = namespace
            .as_deref()
            .map(|name| ssd_namespace(name, port.and(api_key.as_deref()), &socket))
            .transpose()?;
        Ok(Self {
            host,
            port,
            socket,
            admin,
            admin_socket,
            models_file: models_file.is_some(),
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
            // invariant: `Profile::validate` bounds the share to 10..=100 and the delay to >= 5.
            // The adaptive mode implies auto-yield from any source.
            auto_yield: (auto_yield || auto_yield_adaptive).then(|| super::auto_yield::AutoYield {
                share: profile.serve.auto_yield_share.unwrap_or(25) as u8,
                idle: Duration::from_secs(profile.serve.auto_yield_idle_secs.unwrap_or(60)),
                dynamic: saragossa::runtime_flags::env_flag(
                    "SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC",
                    profile.serve.auto_yield_dynamic.unwrap_or(true),
                ),
                adaptive: auto_yield_adaptive,
            }),
            power,
            prefix_ssd,
            prefix_ssd_namespace,
            engines,
            background_models,
            background_share,
            responses_store_mib,
            qwen4_unsupported_option,
            qwen4_prefix_cache,
            qwen4_prefix_bytes,
            qwen4_prefix_blocks,
        })
    }

    /// Returns the TCP address `host:port` if TCP is enabled (IPv6 in brackets).
    pub(super) fn tcp_addr(&self) -> Option<String> {
        self.port.map(|port| match self.host.parse::<IpAddr>() {
            Ok(ip) => SocketAddr::new(ip, port).to_string(),
            Err(_) => format!("{}:{port}", self.host),
        })
    }

    /// Does the TCP listener leave the machine (non-loopback host)?
    pub(super) fn tcp_exposed(&self) -> bool {
        self.port.is_some() && !self.host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
    }

    /// Adds a model chosen after parsing, notably by the picker.
    pub(super) fn add_model(&mut self, model: ServeModelConfig) -> ServeResult<()> {
        upsert_model(&mut self.models, model)
    }
}

fn default_ssd_directory(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> ServeResult<PathBuf> {
    let absolute = |name| {
        env(name)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    let cache = if cfg!(target_os = "macos") {
        "Library/Caches"
    } else {
        ".cache"
    };
    let root = absolute("XDG_CACHE_HOME")
        .or_else(|| absolute("HOME").map(|home| home.join(cache)))
        .ok_or_else(|| {
            ServeError::args("no absolute user cache directory, use --prefix-cache-ssd-dir")
        })?;
    Ok(root.join("saragossa/prefix-ssd"))
}

// Only TCP passes its accepted bearer. Unix servers use the private socket
// path even when an API key is configured. Clients cannot select the tenant.
fn ssd_namespace(name: &str, bearer: Option<&str>, socket: &Path) -> ServeResult<[u8; 32]> {
    use sha2::{Digest, Sha256};
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return Err(ServeError::args(
            "--prefix-cache-ssd-share expects 1..128 ASCII letters, digits, dots, underscores or hyphens",
        ));
    }
    let mut hash = Sha256::new();
    hash.update(b"saragossa:serve:shared-prefix:v1\0");
    hash.update(name.as_bytes());
    if let Some(key) = bearer {
        hash.update(b"\0tcp\0");
        hash.update(key.as_bytes());
    } else {
        hash.update(b"\0unix\0");
        let socket = std::path::absolute(socket)
            .map_err(|error| ServeError::io("resolving the SSD socket scope", error))?;
        hash.update(socket.as_os_str().as_encoded_bytes());
    }
    Ok(hash.finalize().into())
}

fn parse_engines(value: &str) -> ServeResult<usize> {
    value
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|engines| (1..=MAX_ENGINES).contains(engines))
        .ok_or_else(|| {
            ServeError::args(format!(
                "--engines expects an integer from 1 to {MAX_ENGINES}"
            ))
        })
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
        "Usage: saragossa serve [--socket PATH] [--admin] [--port {DEFAULT_PORT} [--admin-socket PATH]] [--models-file TOML] [--host IP] \\
         [--api-key TOKEN (deprecated, use SARAGOSSA_API_KEY)] [--model ID=DIR|ID=ORG/REPO|DIR|ORG/REPO]... \\
         [--model-27b DIR] [--model-35b DIR] \\
         {modality_options}[--backend cpu|metal] [--preload] [--max-tok-s R] [--gpu-share 10-100] [--auto-yield] [--power default|quiet|auto|guarded] [--power-temp-c C] [--power-watts W] [--idle-unload-secs N] [--engines N] [--responses-store-mib N] [--profile NAME|FILE] [--set section.key=value]...\n\
         Profiles: exact, fast, low-mem, throughput or a TOML file (--profile/--config or SARAGOSSA_CONFIG; `extends = \"low-mem\"` inside a file); precedence CLI > --set > env > TOML > preset > default. See `saragossa config print`.\n\
         Use --models-file TOML as the sole source of [[models]] entries (id, path). It works with or without a profile.\n\
         On Unix, SIGHUP reloads the profile, --models-file or both. The server keeps serving, even under nohup. Only serve.read_timeout_secs, serve.max_tokens_cap, serve.max_tok_s, serve.gpu_share, serve.idle_unload_secs and the model list can change.\n\
         With neither a profile nor --models-file, SIGHUP drains connections for at most serve.drain_timeout_secs and exits unless the launcher ignored SIGHUP. --set alone does not enable reloads.\n\
         Speculation: --speculation off|auto|mtp|dflash, --draft-model PATH, --mtp-sidecar PATH (equivalent to --set speculation.*; DFlash requires a loadable drafter). Qwen4 DFlash requires --draft-model PATH and temperature 0.\n\
         Same-user GET /admin/status, POST /admin/gpu_share and GET /metrics require --admin on Unix or a separate Unix --admin-socket PATH with TCP.\n\
         Upgrade (Unix): SIGUSR2 starts the same binary path (or --upgrade-binary PATH) with the same arguments on the inherited listening socket, then the old process drains for at most serve.drain_timeout_secs (30) and exits; enhance h2/WebTransport listeners follow. serve.relay_mode=auto|parallel|sequential (auto: sequential only if the memory guard refuses two resident processes).\n\
         Qwen4: --qwen4-prefix-cache [--qwen4-prefix-cache-bytes N] reuses 2048-row chunks within a named session.\n\
         SSD (opt-in): --prefix-cache-ssd-dir DIR --prefix-cache-ssd-gib 32; \
         --prefix-cache-ssd-priority-tokens 4096 (0 disables priority). Use --set serve.prefix_ssd=true \
         for the private user cache directory. Add --prefix-cache-ssd-share NAME to persist only \
         system/tool prefixes across sessions of one tenant. With any SSD cache, SIGUSR2 is refused. Stop and restart serve to upgrade.\n\
         Models: repeat --model to expose any supported checkpoint. A bare path \\
         gets its directory name as alias; ORG/REPO (also ID=ORG/REPO) is resolved through the local \\
         Hugging Face cache and downloaded when incomplete. Use `saragossa pull ORG/REPO` to download first. \
         Local paths (./, ../, / or ~) need to exist only at load time (on first use or at startup with --preload). \
         ~/ expands HOME. With no model configured, a TTY opens a local-model picker. \\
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
         (100 - theirs - 10, within 10..=50, average over 5 s); \
         serve.auto_yield_dynamic = false (SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC=0) pins it to \
         serve.auto_yield_share (25), also the starting and fallback share. \
         --auto-yield-adaptive (serve.auto_yield_adaptive, SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE, \
         implies --auto-yield) ignores input and yields only while another process uses \
         the GPU (>= 15 %, sampled every second): 10..=50 then, the configured share \
         after 5 idle seconds.\n\
         Quiet mode (macOS Metal, opt-in): --power quiet (serve.power) lowers the GPU share \
         (10..=90) to keep the mean GPU temperature (SMC Tg*) under --power-temp-c (55) and \
         the mean system power (SMC PSTR, 5 s) under --power-watts (30), which kept the fans \
         off on an M5 Max (about 5 tok/s on a 27B); --power auto does \
         it on battery only. Unreadable sensors pin the share to 25. Combined with \
         --gpu-share and --auto-yield by minimum; SARAGOSSA_RUST_POWER_QUIET=0 disables it.\n\
         Guarded mode: --power guarded anticipates heating using the maximum readable GPU sensor,\n\
         pauses new Metal submissions near --power-temp-c and resumes after cooling.\n\
         It applies no system power cap unless --power-watts is given.\n\
         Missing/stale sensors close admission; a wait over 120 s returns HTTP 503 with Retry-After: 30. This is not a hardware temperature guarantee.\n\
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
         prefill memo are disabled, the optional SSD store is shared, request batching is \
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
         Endpoints: GET /health, GET /ready, GET /v1/status, GET /v1/models, POST /v1/chat/completions, POST /v1/responses, \\
         POST /v1/audio/transcriptions, POST /v1/audio/translations, POST /v1/audio/transcriptions/stream, \
         POST /v1/audio/diarization, POST /v1/audio/speech, POST /v1/audio/enhance, POST /v1/embeddings, POST /v1/decide, POST /v1/systemone, \
         GET /v1/realtime (WebSocket)"
    )
}

fn require_feature(flag: &str, feature: &str, enabled: bool) -> ServeResult<()> {
    if !enabled {
        return Err(ServeError::args(format!(
            "{flag} unavailable: built without the {feature} feature"
        )));
    }
    Ok(())
}

fn validate_tcp_args(host: &str, port: Option<u16>, api_key: Option<&str>) -> ServeResult<()> {
    if port.is_none() {
        return Ok(());
    }
    // NOTE: an IP only, no resolved name: the listening interface stays
    // explicit. The bearer is required on any TCP listener, loopback or not.
    if host.parse::<IpAddr>().is_err() {
        return Err(ServeError::args(format!(
            "--host expects an IP address (127.0.0.1, 0.0.0.0, ::), got {host:?}"
        )));
    }
    if api_key.map(str::is_empty).unwrap_or(true) {
        return Err(ServeError::args(format!(
            "--port requires --api-key TOKEN or {API_KEY_ENV}=TOKEN"
        )));
    }
    Ok(())
}

/// Read only the registry. In particular this file cannot change the active preset.
fn read_models(path: &str) -> ServeResult<Vec<ServeModelConfig>> {
    #[derive(serde::Deserialize)]
    struct Registry {
        models: Vec<ModelEntry>,
    }
    let text =
        std::fs::read_to_string(path).map_err(|e| ServeError::io("reading --models-file", e))?;
    let registry: Registry = toml::from_str(&text)
        .map_err(|e| ServeError::args(format!("--models-file: {}", e.message())))?;
    let mut models = Vec::new();
    for entry in &registry.models {
        let model = config_from_entry(entry)?;
        if models.iter().any(|m: &ServeModelConfig| m.id == model.id) {
            return Err(ServeError::args("duplicate id in --models-file"));
        }
        models.push(model);
    }
    if models.is_empty() {
        return Err(ServeError::args(
            "--models-file requires at least one model",
        ));
    }
    Ok(models)
}

pub(super) fn parse_model_registration(value: &str) -> ServeResult<ServeModelConfig> {
    let value = value.trim();
    if let Some((id, path)) = value.split_once('=') {
        let id = id.trim();
        let path = path.trim();
        if id.is_empty() {
            return Err(ServeError::args("--model: empty id"));
        }
        if path.is_empty() {
            return Err(ServeError::args(format!("--model {id}: empty path")));
        }
        return model_registration(id.to_string(), path);
    }
    if value.is_empty() {
        return Err(ServeError::args("--model: empty reference"));
    }
    let id = model_alias(value)?;
    model_registration(id, value)
}

/// Converts a `[[models]]` entry; HF references are resolved at launch.
pub(super) fn config_from_entry(entry: &ModelEntry) -> ServeResult<ServeModelConfig> {
    if entry.id.trim().is_empty() || entry.path.trim().is_empty() {
        return Err(ServeError::args("[[models]]: id and path required"));
    }
    model_registration(entry.id.trim().to_string(), entry.path.trim())
}

fn model_registration(id: String, value: &str) -> ServeResult<ServeModelConfig> {
    // NOTE: serve registers models lazily and reloads them on SIGHUP, so a local
    // path may appear after startup; only run/pull reject a missing path up front.
    let reference = match hf_resolve::ModelReference::parse(value) {
        Err(hf_resolve::HfResolveError::PathNotFound(path)) => {
            hf_resolve::ModelReference::Local(path)
        }
        other => other.map_err(|error| ServeError::args(format!("--model {id}: {error}")))?,
    };
    let (path, hf_repo) = match reference {
        hf_resolve::ModelReference::Local(path) => (path, None),
        hf_resolve::ModelReference::HuggingFace(repo) => (PathBuf::from(&repo), Some(repo)),
    };
    Ok(ServeModelConfig { id, path, hf_repo })
}

fn model_alias(value: &str) -> ServeResult<String> {
    Path::new(value)
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .map(ToString::to_string)
        .ok_or_else(|| {
            ServeError::args(format!(
                "--model {value}: cannot derive an alias from the last segment"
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
        .ok_or_else(|| ServeError::args(format!("missing value for {flag}")))
}

fn parse_positive_u64(
    flag: &'static str,
    iter: &mut impl Iterator<Item = String>,
) -> ServeResult<u64> {
    let value = next_value(iter, flag)?;
    let parsed = value
        .parse::<u64>()
        .map_err(|e| ServeError::args(format!("{flag} invalid: {e}")))?;
    if parsed == 0 {
        return Err(ServeError::args(format!("{flag} must be > 0")));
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
        .map_err(|e| ServeError::args(format!("{flag} invalid: {e}")))?;
    if parsed == 0 {
        return Err(ServeError::args(format!("{flag} must be > 0")));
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
        assert_eq!(cli.background_share, 15, "the CLI wins");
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
        assert_eq!(off.auto_yield, None, "default unchanged");
        let default = Some(AutoYield {
            share: 25,
            idle: Duration::from_secs(60),
            dynamic: true,
            adaptive: false,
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
            adaptive: false,
        });
        let parsed = ServeArgs::parse_with(&profile, base.to_vec()).expect("profil");
        assert_eq!(parsed.auto_yield, tuned);
        // Adaptive mode: opt-in, implies auto-yield, by CLI, env or profile.
        let adaptive = default.map(|config| AutoYield {
            adaptive: true,
            ..config
        });
        let mut cli = base.to_vec();
        cli.push("--auto-yield-adaptive".into());
        assert_eq!(ServeArgs::parse(cli).expect("cli").auto_yield, adaptive);
        with_env("SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE", "1", || {
            assert_eq!(
                ServeArgs::parse(base.clone()).expect("env").auto_yield,
                adaptive
            );
        });
        let adaptive_profile =
            saragossa::runtime_flags::Profile::parse("[serve]\nauto_yield_adaptive = true\n")
                .expect("profile");
        assert_eq!(
            ServeArgs::parse_with(&adaptive_profile, base.to_vec())
                .expect("profile")
                .auto_yield,
            adaptive
        );
        with_env("SARAGOSSA_SERVE_AUTO_YIELD", "0", || {
            let parsed = ServeArgs::parse_with(&profile, base.to_vec()).expect("env 0");
            assert_eq!(
                parsed.auto_yield, None,
                "the environment wins over the profile"
            );
        });
        for bad in ["auto_yield_share = 5", "auto_yield_idle_secs = 4"] {
            assert!(
                saragossa::runtime_flags::Profile::parse(&format!("[serve]\n{bad}\n")).is_err()
            );
        }
    }

    #[test]
    fn prefix_cache_caps_reject_malformed_values_and_ignore_blanks() {
        let profile = Profile::parse("[serve]\nprefix_cache_bytes = 4096\n").unwrap();
        let cli = |value: &str| {
            ServeArgs::parse(["--qwen4-prefix-cache-bytes", value].map(String::from))
                .map(|args| args.qwen4_prefix_bytes)
        };
        assert!(cli("bad").is_err());
        let cap = "SARAGOSSA_RUST_PREFIX_CACHE_CAP";
        for name in [
            "SARAGOSSA_SERVE_PREFIX_CACHE_BYTES",
            "SARAGOSSA_RUST_PREFIX_CACHE_BYTES",
            cap,
        ] {
            for value in ["bad", "-1", "18446744073709551616"] {
                with_env(name, value, || {
                    let error = ServeArgs::parse([]).unwrap_err().to_string();
                    assert!(error.contains(name) && !error.contains("Qwen4"), "{error}");
                    let error = cli("1024").unwrap_err().to_string();
                    assert!(error.contains(name), "{error}");
                });
            }
            for blank in ["", "  \t"] {
                with_env(name, blank, || {
                    let args = ServeArgs::parse_with(&profile, []).unwrap();
                    assert_eq!(args.qwen4_prefix_bytes, 4096);
                    assert!(args.qwen4_prefix_blocks > 0);
                });
            }
            with_env(name, " 0 ", || {
                let args = ServeArgs::parse([]).unwrap();
                if name == cap {
                    assert_eq!(args.qwen4_prefix_blocks, 0);
                } else {
                    assert_eq!(args.qwen4_prefix_bytes, 0);
                    assert_eq!(cli("1024").unwrap(), 1024);
                }
            });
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
        // CLI > environment, even invalid; without a CLI value, the environment counts.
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
        assert_eq!(ssd.unwrap().engines, 2);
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
    fn dedicated_options_override_set_layer() {
        let resolved = saragossa::runtime_flags::Resolved::resolve(
            Some("exact"),
            &[
                "serve.max_tokens_cap=100".into(),
                "engine.backend=cpu".into(),
            ],
        )
        .expect("invariant: valid preset and overrides");
        let parsed = ServeArgs::parse_with(
            &resolved.profile,
            ["--max-tokens-cap", "7", "--backend", "metal"].map(String::from),
        )
        .expect("invariant: parse without loading a model");
        assert_eq!(parsed.max_tokens_cap, 7);
        assert_eq!(parsed.backend, RuntimeKind::Metal);
    }

    #[test]
    fn serve_help_describes_lazy_paths_and_status_routes() {
        let help = help_text();
        assert!(help.contains("only at load time"));
        assert!(!help.contains("must exist"));
        assert!(help.contains("GET /ready"));
        assert!(help.contains("GET /v1/status"));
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
                let args = parsed.expect("invariant: compiled modality accepted");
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
                let expected = format!("built without the {feature} feature");
                let error = parsed.expect_err("invariant: missing modality rejected");
                assert!(error.to_string().contains(&expected));
                for values in [
                    vec![flag],
                    vec!["--model", "llm=/m/llm", flag, "/m/modality"],
                    vec![flag, "/m/modality", "--model", "llm=/m/llm"],
                ] {
                    let error = ServeArgs::parse(values.into_iter().map(str::to_string))
                        .expect_err("invariant: missing option rejected before LLM selection");
                    assert!(error.to_string().contains(&expected));
                }
            }
        }
    }

    #[test]
    fn parse_defaults_to_unix_socket_without_implicit_models() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid defaults");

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
        .expect("invariant: valid args");

        assert_eq!(args.port, Some(8090));
        assert_eq!(args.socket, PathBuf::from("/tmp/saragossa.sock"));
        assert_eq!(args.api_key, Some("secret".to_string()));
        assert_eq!(
            args.tcp_addr().expect("invariant: tcp enabled"),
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
        .expect("invariant: valid aliases");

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
        .expect("invariant: valid override");

        assert_eq!(args.models.len(), 1);
        assert_eq!(args.models[0].id, "reti-35b");
        assert_eq!(args.models[0].path, PathBuf::from("/new"));
    }

    #[test]
    fn parse_accepts_bare_path_with_automatic_alias() {
        let temp = tempfile::tempdir().expect("invariant: tempdir disponible");
        let model = temp.path().join("Qwen-local");
        std::fs::create_dir(&model).expect("invariant: model directory created");

        let args = ServeArgs::parse(["--model".to_string(), model.to_string_lossy().into_owned()])
            .expect("invariant: bare path accepted");

        assert_eq!(args.models[0].id, "Qwen-local");
        assert_eq!(args.models[0].path, model);
        assert_eq!(args.models[0].hf_repo, None);
    }

    #[test]
    fn parse_accepts_hf_id_with_repo_alias() {
        let args = ServeArgs::parse(["--model".to_string(), "mlx-community/Qwen3-4B".to_string()])
            .expect("invariant: HF id accepted");

        assert_eq!(args.models[0].id, "Qwen3-4B");
        assert_eq!(
            args.models[0].hf_repo.as_deref(),
            Some("mlx-community/Qwen3-4B")
        );
    }

    #[test]
    fn parse_keeps_explicit_local_path_lazy() {
        let args = ServeArgs::parse(["--model".to_string(), "custom=./missing/local".to_string()])
            .expect("invariant: legacy alias accepted");

        assert_eq!(args.models[0].id, "custom");
        assert_eq!(args.models[0].path, PathBuf::from("./missing/local"));
        assert_eq!(args.models[0].hf_repo, None);
    }

    #[test]
    fn explicit_alias_keeps_invalid_hf_characters_local() -> ServeResult<()> {
        for path in ["C:/model", "org/model=4", "org/model name"] {
            let model = parse_model_registration(&format!("chat={path}"))?;
            assert_eq!(model.id, "chat");
            assert_eq!(model.path, PathBuf::from(path));
            assert_eq!(model.hf_repo, None);
        }
        Ok(())
    }

    #[test]
    fn parse_resolves_hf_id_with_explicit_alias() -> ServeResult<()> {
        let args = ServeArgs::parse(["--model", "chat=mlx-community/Qwen3-4B"].map(String::from))?;
        assert_eq!(args.models[0].id, "chat");
        assert_eq!(
            args.models[0].hf_repo.as_deref(),
            Some("mlx-community/Qwen3-4B")
        );
        let profile =
            Profile::parse("[[models]]\nid = \"chat\"\npath = \"mlx-community/Qwen3-4B\"\n")
                .expect("invariant: valid model profile");
        let from_profile = ServeArgs::parse_with(&profile, Vec::new())?;
        assert_eq!(args.models, from_profile.models);
        Ok(())
    }

    #[test]
    fn explicit_alias_keeps_existing_model_local() -> ServeResult<()> {
        let temp = tempfile::tempdir()?;
        let value = format!("chat={}", temp.path().display());
        let model = parse_model_registration(&value)?;
        assert_eq!(model.id, "chat");
        assert_eq!(model.path, temp.path());
        assert_eq!(model.hf_repo, None);
        Ok(())
    }

    #[test]
    fn admin_is_opt_in_and_incompatible_with_tcp() {
        assert!(!ServeArgs::parse([]).expect("invariant: default args").admin);
        let args = ["--admin", "--port", "8090", "--api-key", "test"];
        let error = ServeArgs::parse(args.map(String::from)).expect_err("no admin on TCP");
        assert!(error.to_string().contains("--admin requires a Unix socket"));
    }

    #[test]
    fn parse_rejects_tcp_without_token() {
        let error = validate_tcp_args(DEFAULT_HOST, Some(8090), None)
            .expect_err("invariant: token requis en TCP");

        assert!(error.to_string().contains("--port requires --api-key"));
    }

    #[test]
    fn parse_accepts_explicit_network_host_with_token_only() {
        let args = |host: &str, key: Option<&str>| {
            let mut raw = vec!["--port", "8090", "--host", host];
            raw.extend(key.map(|key| ["--api-key", key]).into_iter().flatten());
            ServeArgs::parse(raw.into_iter().map(str::to_string))
        };
        let lan = args("0.0.0.0", Some("secret")).expect("invariant: explicit network host");
        assert_eq!(lan.tcp_addr().as_deref(), Some("0.0.0.0:8090"));
        assert!(lan.tcp_exposed());
        let v6 = args("::", Some("secret")).expect("invariant: IPv6 accepted");
        assert_eq!(v6.tcp_addr().as_deref(), Some("[::]:8090"));
        let local = args("127.0.0.1", Some("secret")).expect("invariant: loopback");
        assert!(!local.tcp_exposed());

        let error = args("0.0.0.0", None).expect_err("invariant: bearer requis hors loopback");
        assert!(error.to_string().contains("--port requires --api-key"));
        let error = args("box.local", Some("secret")).expect_err("invariant: IP required");
        assert!(error.to_string().contains("IP address"));
    }

    #[test]
    fn parse_rejects_zero_limits() {
        let timeout = ServeArgs::parse(["--read-timeout-secs".to_string(), "0".to_string()])
            .expect_err("invariant: zero timeout rejected");
        assert!(timeout.to_string().contains("> 0"));

        let cap = ServeArgs::parse(["--max-tokens-cap".to_string(), "0".to_string()])
            .expect_err("invariant: zero cap rejected");
        assert!(cap.to_string().contains("> 0"));
    }
}

#[cfg(test)]
mod ssd_tests {
    use super::*;

    #[test]
    fn default_ssd_directory_requires_an_absolute_cache_or_home() {
        let resolve = |xdg: Option<&str>, home: Option<&str>| {
            default_ssd_directory(|name| match name {
                "XDG_CACHE_HOME" => xdg.map(Into::into),
                "HOME" => home.map(Into::into),
                _ => None,
            })
        };
        let home = std::env::temp_dir().join("home");
        let cache = std::env::temp_dir().join("custom");
        let suffix = "saragossa/prefix-ssd";
        assert_eq!(
            resolve(cache.to_str(), home.to_str()).unwrap(),
            cache.join(suffix)
        );
        assert_eq!(resolve(cache.to_str(), None).unwrap(), cache.join(suffix));
        let fallback = home.join(if cfg!(target_os = "macos") {
            "Library/Caches"
        } else {
            ".cache"
        });
        for xdg in [None, Some(""), Some("relative")] {
            assert_eq!(resolve(xdg, home.to_str()).unwrap(), fallback.join(suffix));
            assert!(resolve(xdg, None).is_err());
            assert!(resolve(xdg, Some("relative")).is_err());
        }
    }

    #[test]
    fn shared_ssd_is_explicit_and_scoped_by_tenant() {
        // HOME also affects unrelated tests that do not take ENV_LOCK.
        let Some(root) = std::env::var_os("SSD_ARGS_FIXTURE") else {
            let dir = tempfile::tempdir().unwrap();
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            for prefix in ["SARAGOSSA", "RETI"] {
                for setting in ["DIR", "GIB", "PRIORITY_TOKENS"] {
                    child.env_remove(format!("{prefix}_SERVE_PREFIX_SSD_{setting}"));
                }
            }
            let output = child
                .args([
                    "--exact",
                    "serve::args::ssd_tests::shared_ssd_is_explicit_and_scoped_by_tenant",
                    "--nocapture",
                ])
                .env("SSD_ARGS_FIXTURE", dir.path())
                .env("HOME", dir.path().join("home"))
                .env("XDG_CACHE_HOME", dir.path().join("xdg"))
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            return;
        };
        {
            let args = ServeArgs::parse([]).unwrap();
            assert!(args.prefix_ssd.directory.is_none());
            assert!(args.prefix_ssd_namespace.is_none());
            let share = ["--prefix-cache-ssd-share", "team"];
            assert!(ServeArgs::parse(share.map(String::from)).is_err());
            let profile = Profile::parse("[serve]\nprefix_ssd = true").unwrap();
            let args = ServeArgs::parse_with(&profile, share.map(String::from)).unwrap();
            assert_eq!(
                args.prefix_ssd.directory,
                Some(PathBuf::from(root).join("xdg/saragossa/prefix-ssd"))
            );
            assert_eq!(args.prefix_ssd.bytes().unwrap(), 32 << 30);
            assert!(args.prefix_ssd_namespace.is_some());
            let args = ServeArgs::parse_with(
                &profile,
                ["--prefix-cache-ssd-dir", "/custom"].map(String::from),
            )
            .unwrap();
            assert_eq!(args.prefix_ssd.directory, Some("/custom".into()));
            assert!(args.prefix_ssd_namespace.is_none());
        }
        let socket = Path::new("/server");
        let key = ssd_namespace("team", Some("one"), socket).unwrap();
        assert_ne!(key, ssd_namespace("team", Some("two"), socket).unwrap());
        assert_ne!(key, ssd_namespace("team2", Some("one"), socket).unwrap());
        assert_ne!(key, ssd_namespace("team", None, socket).unwrap());
        assert_ne!(
            ssd_namespace("team", None, socket).unwrap(),
            ssd_namespace("team", None, Path::new("/other")).unwrap()
        );
        let parse = |transport, address, key| {
            ServeArgs::parse(
                [
                    "--prefix-cache-ssd-dir",
                    "/cache",
                    "--prefix-cache-ssd-share",
                    "team",
                    transport,
                    address,
                    "--api-key",
                    key,
                ]
                .map(str::to_owned),
            )
            .unwrap()
            .prefix_ssd_namespace
        };
        assert_eq!(parse("--port", "8301", "one"), Some(key));
        assert_ne!(parse("--port", "8301", "two"), Some(key));
        assert_eq!(
            parse("--socket", "/server", "one"),
            Some(ssd_namespace("team", None, socket).unwrap())
        );
        for invalid in ["", " ", "../cache", &"x".repeat(129)] {
            assert!(ssd_namespace(invalid, None, socket).is_err());
        }
    }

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
