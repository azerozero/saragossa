//! Optional TOML profile: fallback values for engine and server settings.
//!
//! Priority per key: CLI > `--set` > environment > TOML > preset > default. The
//! profile never overrides an environment variable: [`lookup`] is only
//! consulted by `env_var` after the environment and its legacy alias (so a
//! variable that is set but empty wins over the profile). With no profile
//! installed, nothing changes.
//!
//! Added layers: `extends = "preset"` (an embedded preset, see
//! [`PRESETS`]) then `--set section.key=value`, which has CLI priority:
//! it also wins over the environment ([`forced`]).

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use serde::Deserialize;
use toml::{Table, Value};

mod acceleration;
pub use acceleration::AccelerationSection;

/// Embedded presets. Without a selected profile, all defaults stay unchanged.
///
/// NOTE: `low-mem` and `throughput` are unmeasured starting points from the defaults
/// (`serve`: 64 connections, queue 32, pool 2, prefix cache 16 GiB).
pub const PRESETS: [(&str, &str); 4] = [
    // Reference paths: Qwen4 replay arithmetic (including NA and dense Steel off),
    // sequential prefill, f32 state/KV, per-row matmuls, strict verification and
    // Olala's f32 oracle. Keep the previous Flash-Next decode paths too.
    ("exact", acceleration::EXACT),
    // Explicit Qwen4 FAST, cooperative MoE, dense Steel and dense bf16 b/a GEMMs.
    // X1 and shared u8 keep their model-specific defaults.
    ("fast", acceleration::FAST),
    // Smaller server admission, model/cache budgets and larger memory headroom.
    (
        "low-mem",
        "[serve]\nmax_connections = 16\nqueue = 8\nmax_streams = 2\nmodel_pool = 1\n\
         max_inflight_bytes = 67108864\nprefix_cache_bytes = 2147483648\n\
         [enhance]\nmax_streams = 1\n\
         [memory]\nheadroom_bytes = 4294967296\n",
    ),
    // Larger server admission, model/cache budgets and enhance concurrency.
    (
        "throughput",
        "[serve]\nmax_connections = 128\nqueue = 64\nmodel_pool = 4\n\
         max_inflight_bytes = 1073741824\nprefix_cache_bytes = 34359738368\n\
         [enhance]\nmax_streams = 4\n",
    ),
];

/// Keys a SIGHUP reload can apply without a restart.
pub const HOT_KEYS: [&str; 5] = [
    "serve.read_timeout_secs",
    "serve.max_tokens_cap",
    "serve.max_tok_s",
    "serve.gpu_share",
    "serve.idle_unload_secs",
];

/// Profile read or validation error.
#[derive(Debug, thiserror::Error)]
#[error("profile {context}: {message}")]
pub struct ProfileError {
    context: String,
    message: String,
}

fn err(context: &str, message: impl ToString) -> ProfileError {
    ProfileError {
        context: context.to_string(),
        message: message.to_string(),
    }
}

fn unknown_preset(context: &str, name: &str) -> ProfileError {
    let known: Vec<_> = PRESETS.iter().map(|(n, _)| *n).collect();
    err(
        context,
        format!(
            "unknown preset {name:?}; expected {} or a profile path (e.g. ./custom.toml)",
            known.join(", ")
        ),
    )
}

/// `[engine]` section: options also exposed on the CLI.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EngineSection {
    /// `cpu` or `metal` (equivalent of `--backend`).
    pub backend: Option<String>,
    /// Loads the models at startup (equivalent of `--preload`).
    pub preload: Option<bool>,
}

/// `[speculation]`: decode policy and optional local draft weights.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SpeculationSection {
    /// `off`, `auto`, `mtp` or `dflash` (requires a loadable drafter).
    pub mode: Option<String>,
    /// `SARAGOSSA_RUST_DFLASH_DRAFT_DIR`; empty or `0` disables discovery.
    pub draft_model: Option<String>,
    /// `SARAGOSSA_RUST_MTP_SIDECAR`.
    pub mtp_sidecar: Option<String>,
}

/// `[[models]]` entry: equivalent of `--model ID=PATH`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    /// Identifier exposed on `/v1/models`.
    pub id: String,
    /// Local model directory (or an HF reference at launch only).
    pub path: String,
}

/// Section `[serve]`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ServeSection {
    /// `SARAGOSSA_SERVE_MAX_CONNECTIONS`.
    pub max_connections: Option<u64>,
    /// `SARAGOSSA_SERVE_QUEUE`.
    pub queue: Option<u64>,
    /// `SARAGOSSA_SERVE_MAX_STREAMS`.
    pub max_streams: Option<u64>,
    /// `SARAGOSSA_SERVE_MODEL_POOL`.
    pub model_pool: Option<u64>,
    /// `SARAGOSSA_SERVE_MAX_INFLIGHT_BYTES`.
    pub max_inflight_bytes: Option<u64>,
    /// `SARAGOSSA_SERVE_PREFIX_CACHE_BYTES`.
    pub prefix_cache_bytes: Option<u64>,
    /// Opt in to a dedicated persistent prefix cache under the user cache directory.
    pub prefix_ssd: Option<bool>,
    /// Équivalent de `--read-timeout-secs`.
    pub read_timeout_secs: Option<u64>,
    /// Équivalent de `--max-tokens-cap`.
    pub max_tokens_cap: Option<u64>,
    /// Equivalent of `--max-tok-s`: decode cap in tokens per second.
    pub max_tok_s: Option<f64>,
    /// Equivalent of `--gpu-share`: target GPU and CPU share, 10 to 100.
    pub gpu_share: Option<u64>,
    /// Equivalent of `--idle-unload-secs`: unloads the models after this delay
    /// with no request (0 or absent: never).
    pub idle_unload_secs: Option<u64>,
    /// Equivalent of `--auto-yield`: lowers `gpu_share` while the user
    /// while the user is using the Mac (keyboard, mouse).
    pub auto_yield: Option<bool>,
    /// GPU share during automatic yielding, 10 to 100 (default 25); in
    /// dynamic mode, the starting share and the fallback if the GPU measurement fails.
    pub auto_yield_share: Option<u64>,
    /// Yield share adjusted between 10 and 50 % from other processes' GPU
    /// activity (default `true`); `false` keeps the fixed `auto_yield_share`.
    pub auto_yield_dynamic: Option<bool>,
    /// Equivalent of `--auto-yield-adaptive`: yields only while another
    /// process uses the GPU, whatever the input (default `false`).
    pub auto_yield_adaptive: Option<bool>,
    /// Idle seconds before giving back the configured share (default 60).
    pub auto_yield_idle_secs: Option<u64>,
    /// Equivalent of `--power`: `default`, `quiet`, `auto` (battery only) or `guarded`.
    pub power: Option<String>,
    /// Equivalent of `--power-temp-c`: GPU temperature threshold for silent mode.
    pub power_temp_c: Option<f64>,
    /// Equivalent of `--power-watts`: average system power cap.
    pub power_watts: Option<f64>,
    /// Max drain time after a SIGUSR2 relay or a SIGHUP with no reloadable source.
    pub drain_timeout_secs: Option<u64>,
    /// SIGUSR2 relay: `auto` (default), `parallel` or `sequential`.
    pub relay_mode: Option<String>,
    /// Equivalent of `--engines`: engines sharing weights, 1 to 16.
    pub engines: Option<u64>,
    /// Equivalent of `--background-model`: "background" class models, throttled
    /// while a real-time request runs (default: none).
    pub background_models: Option<Vec<String>>,
    /// Equivalent of `--background-share`: background GPU share during
    /// real-time, 10 to 100 (default 10).
    pub background_share: Option<u64>,
}

/// Section `[enhance]`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EnhanceSection {
    /// `SARAGOSSA_ENHANCE_MAX_STREAMS`.
    pub max_streams: Option<u64>,
    /// `SARAGOSSA_ENHANCE_IDLE_TIMEOUT_SECS`.
    pub idle_timeout_secs: Option<u64>,
}

/// Section `[memory]`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct MemorySection {
    /// `SARAGOSSA_SERVE_MEMORY_CAP_BYTES`.
    pub cap_bytes: Option<u64>,
    /// `SARAGOSSA_SERVE_MEMORY_HEADROOM_BYTES`.
    pub headroom_bytes: Option<u64>,
}

/// Profile file; any unknown key is rejected.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    /// Embedded preset whose values this profile overrides.
    pub extends: Option<String>,
    /// Backend and preload.
    #[serde(default)]
    pub engine: EngineSection,
    /// Kernel policy, installed before any cached runtime flag is read.
    #[serde(default)]
    pub acceleration: AccelerationSection,
    /// Speculative decode policy, resolved before loading weights.
    #[serde(default)]
    pub speculation: SpeculationSection,
    /// `serve` limits and caches.
    #[serde(default)]
    pub serve: ServeSection,
    /// DFN3 denoising limits.
    #[serde(default)]
    pub enhance: EnhanceSection,
    /// Global memory guard.
    #[serde(default)]
    pub memory: MemorySection,
    /// Served models, hot-reloadable via SIGHUP.
    #[serde(default)]
    pub models: Vec<ModelEntry>,
}

/// A profile key with its environment origin and its reader default.
struct Row {
    key: &'static str,
    env: Option<&'static str>,
    default: &'static str,
    value: Option<String>,
}

impl Row {
    /// Mirror the owning reader, including zero/disable and fractional values.
    fn normalize_env(&self, value: &str) -> Option<String> {
        if self.key == "acceleration.qwen4_prefill_moe_seg_variant" {
            // The runtime matches this selector verbatim, including whitespace.
            let variant = super::qwen4_moe_seg_variant_value(Some(value));
            return Some(variant.as_str().into());
        }
        if matches!(
            self.key,
            "speculation.draft_model" | "speculation.mtp_sidecar" | "acceleration.olala_fast"
        ) {
            return Some(value.into());
        }
        let value = value.trim();
        match self.key {
            "acceleration.qwen4_moe_decode" => {
                super::parse_qwen4_moe_decode(value).map(|v| v.to_string())
            }
            "acceleration.opt_profile" => Some(
                match value.to_ascii_lowercase().as_str() {
                    "qwen36-oq8" | "qwen3.6-oq8" | "linear-bf16" | "bf16" => "qwen36-oq8",
                    "explore-fused" | "fused" => "explore-fused",
                    _ => "default",
                }
                .into(),
            ),
            "acceleration.na_exact" => match value {
                "off" | "0" => Some("off".into()),
                "1" | "b" => Some("b".into()),
                "a" => Some("a".into()),
                "c" => Some("c".into()),
                _ => None,
            },
            "acceleration.small_nax_gemm" => match value.to_ascii_lowercase().as_str() {
                "0" | "false" | "off" => Some("0".into()),
                "1" | "true" | "on" => Some("1 (family variant)".into()),
                "x4" => Some("x4".into()),
                "x3" => Some("x3".into()),
                _ => None,
            },
            _ if self.key.starts_with("acceleration.")
                || matches!(self.default, "true" | "false") =>
            {
                super::env_flag_value(value).map(|v| v.to_string())
            }
            "serve.max_tok_s" => crate::parse_max_tok_s(value).ok().map(|v| v.to_string()),
            "serve.engines" => value
                .parse::<u64>()
                .ok()
                .filter(|v| (1..=16).contains(v))
                .map(|v| v.to_string()),
            _ => value
                .parse::<u64>()
                .ok()
                .filter(|v| {
                    *v > 0
                        || matches!(
                            self.key,
                            "serve.max_inflight_bytes"
                                | "serve.prefix_cache_bytes"
                                | "serve.idle_unload_secs"
                                | "memory.headroom_bytes"
                        )
                })
                .map(|v| v.to_string()),
        }
    }

    /// These readers use the profile as their invalid-environment fallback.
    /// Other readers fall back to their compiled default after an invalid value.
    fn invalid_env_uses_profile(&self) -> bool {
        matches!(
            self.key,
            "acceleration.qwen4_moe_decode"
                | "acceleration.qwen4_encode_ahead"
                | "serve.max_tok_s"
                | "serve.idle_unload_secs"
                | "serve.auto_yield"
                | "serve.auto_yield_dynamic"
                | "serve.auto_yield_adaptive"
        )
    }
}

/// Select by presence before parsing: an invalid canonical value still masks
/// its legacy alias and, for most readers, the profile layer.
fn environment_value(
    name: &str,
    read: &impl Fn(&str) -> Option<String>,
) -> Option<(String, String)> {
    read(name).map(|v| (name.to_string(), v)).or_else(|| {
        let legacy = super::legacy_alias(name)?;
        Some((legacy.clone(), read(&legacy)?))
    })
}

impl Profile {
    /// Parses and validates a profile, `extends` resolved; without `--set`.
    pub fn parse(text: &str) -> Result<Self, ProfileError> {
        Ok(Resolved::from_text(text, "TOML", &[])?.profile)
    }

    /// Reads and validates the file `path`.
    pub fn load(path: &Path) -> Result<Self, ProfileError> {
        Ok(Resolved::resolve(Some(&path.display().to_string()), &[])?.profile)
    }

    fn validate(self) -> Result<Self, ProfileError> {
        self.acceleration.validate()?;
        if self
            .speculation
            .mode
            .as_deref()
            .is_some_and(|mode| !matches!(mode, "off" | "auto" | "mtp" | "dflash"))
        {
            return Err(err("speculation.mode", "expected off, auto, mtp or dflash"));
        }
        let positive = [
            ("serve.max_connections", self.serve.max_connections),
            ("serve.queue", self.serve.queue),
            ("serve.max_streams", self.serve.max_streams),
            ("serve.model_pool", self.serve.model_pool),
            ("serve.max_inflight_bytes", self.serve.max_inflight_bytes),
            ("serve.read_timeout_secs", self.serve.read_timeout_secs),
            ("serve.max_tokens_cap", self.serve.max_tokens_cap),
            ("serve.drain_timeout_secs", self.serve.drain_timeout_secs),
            ("enhance.max_streams", self.enhance.max_streams),
            ("enhance.idle_timeout_secs", self.enhance.idle_timeout_secs),
            ("memory.cap_bytes", self.memory.cap_bytes),
        ];
        if let Some((key, _)) = positive.iter().find(|(_, v)| *v == Some(0)) {
            return Err(err(key, "must be strictly positive"));
        }
        for (i, model) in self.models.iter().enumerate() {
            if model.id.trim().is_empty() || model.path.trim().is_empty() {
                return Err(err("models", "id and path required"));
            }
            if self.models[..i].iter().any(|m| m.id == model.id) {
                return Err(err("models", format!("id en double: {}", model.id)));
            }
        }
        if !self
            .serve
            .max_tok_s
            .is_none_or(|v| v.is_finite() && v > 0.0)
        {
            return Err(err("serve.max_tok_s", "must be a float > 0"));
        }
        if !self.serve.engines.is_none_or(|v| (1..=16).contains(&v)) {
            return Err(err("serve.engines", "must be in 1..=16"));
        }
        if !self.serve.gpu_share.is_none_or(|v| (10..=100).contains(&v)) {
            return Err(err("serve.gpu_share", "must be in 10..=100"));
        }
        if !self
            .serve
            .background_share
            .is_none_or(|v| (10..=100).contains(&v))
        {
            return Err(err("serve.background_share", "must be in 10..=100"));
        }
        if !self
            .serve
            .auto_yield_share
            .is_none_or(|v| (10..=100).contains(&v))
        {
            return Err(err("serve.auto_yield_share", "must be in 10..=100"));
        }
        // Below this, the 5 s activity threshold of yielding would win.
        if self.serve.auto_yield_idle_secs.is_some_and(|v| v < 5) {
            return Err(err("serve.auto_yield_idle_secs", "must be >= 5"));
        }
        if let Some(backend) = &self.engine.backend {
            if !matches!(backend.as_str(), "cpu" | "metal") {
                return Err(err("engine.backend", "expected \"cpu\" or \"metal\""));
            }
        }
        if let Some(power) = &self.serve.power {
            if !matches!(power.as_str(), "default" | "quiet" | "auto" | "guarded") {
                return Err(err(
                    "serve.power",
                    "expected \"default\", \"quiet\", \"auto\" or \"guarded\"",
                ));
            }
        }
        if !self
            .serve
            .power_temp_c
            .is_none_or(|v| (30.0..=105.0).contains(&v))
        {
            return Err(err("serve.power_temp_c", "must be in 30..=105"));
        }
        if !self
            .serve
            .power_watts
            .is_none_or(|v| (5.0..=300.0).contains(&v))
        {
            return Err(err("serve.power_watts", "must be in 5..=300"));
        }
        if let Some(mode) = &self.serve.relay_mode {
            if !matches!(mode.as_str(), "auto" | "parallel" | "sequential") {
                return Err(err(
                    "serve.relay_mode",
                    "expected \"auto\", \"parallel\" or \"sequential\"",
                ));
            }
        }
        Ok(self)
    }

    /// All keys, in display order.
    fn rows(&self) -> Vec<Row> {
        let (s, e, m) = (&self.serve, &self.enhance, &self.memory);
        let num = |v: Option<u64>| v.map(|v| v.to_string());
        let r = |key, env, default, value| Row {
            key,
            env,
            default,
            value,
        };
        let mut rows = vec![
            r(
                "speculation.mode",
                None,
                "auto",
                self.speculation.mode.clone(),
            ),
            r(
                "speculation.draft_model",
                Some("SARAGOSSA_RUST_DFLASH_DRAFT_DIR"),
                "auto-discover",
                self.speculation.draft_model.clone(),
            ),
            r(
                "speculation.mtp_sidecar",
                Some("SARAGOSSA_RUST_MTP_SIDECAR"),
                "auto-detect",
                self.speculation.mtp_sidecar.clone(),
            ),
            r(
                "engine.backend",
                None,
                "metal when available, otherwise cpu",
                self.engine.backend.clone(),
            ),
            r(
                "engine.preload",
                None,
                "false",
                self.engine.preload.map(|v| v.to_string()),
            ),
            r(
                "serve.max_connections",
                Some("SARAGOSSA_SERVE_MAX_CONNECTIONS"),
                "64",
                num(s.max_connections),
            ),
            r(
                "serve.queue",
                Some("SARAGOSSA_SERVE_QUEUE"),
                "32",
                num(s.queue),
            ),
            r(
                "serve.max_streams",
                Some("SARAGOSSA_SERVE_MAX_STREAMS"),
                "8",
                num(s.max_streams),
            ),
            r(
                "serve.model_pool",
                Some("SARAGOSSA_SERVE_MODEL_POOL"),
                "2",
                num(s.model_pool),
            ),
            r(
                "serve.max_inflight_bytes",
                Some("SARAGOSSA_SERVE_MAX_INFLIGHT_BYTES"),
                "268435456",
                num(s.max_inflight_bytes),
            ),
            r(
                "serve.prefix_cache_bytes",
                Some("SARAGOSSA_SERVE_PREFIX_CACHE_BYTES"),
                "17179869184",
                num(s.prefix_cache_bytes),
            ),
            r(
                "serve.prefix_ssd",
                None,
                "false",
                s.prefix_ssd.map(|v| v.to_string()),
            ),
            r(
                "serve.read_timeout_secs",
                None,
                "30",
                num(s.read_timeout_secs),
            ),
            r("serve.max_tokens_cap", None, "4096", num(s.max_tokens_cap)),
            r(
                "serve.max_tok_s",
                Some("SARAGOSSA_RUST_MAX_TOK_S"),
                "unlimited",
                s.max_tok_s.map(|v| v.to_string()),
            ),
            r("serve.gpu_share", None, "100", num(s.gpu_share)),
            r(
                "serve.idle_unload_secs",
                Some("SARAGOSSA_RUST_IDLE_UNLOAD_SECS"),
                "0",
                num(s.idle_unload_secs),
            ),
            r(
                "serve.auto_yield",
                Some("SARAGOSSA_SERVE_AUTO_YIELD"),
                "false",
                s.auto_yield.map(|v| v.to_string()),
            ),
            r(
                "serve.auto_yield_share",
                None,
                "25",
                num(s.auto_yield_share),
            ),
            r(
                "serve.auto_yield_dynamic",
                Some("SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC"),
                "true",
                s.auto_yield_dynamic.map(|v| v.to_string()),
            ),
            r(
                "serve.auto_yield_adaptive",
                Some("SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE"),
                "false",
                s.auto_yield_adaptive.map(|v| v.to_string()),
            ),
            r(
                "serve.auto_yield_idle_secs",
                None,
                "60",
                num(s.auto_yield_idle_secs),
            ),
            r("serve.power", None, "default", s.power.clone()),
            r(
                "serve.power_temp_c",
                None,
                "55",
                s.power_temp_c.map(|v| v.to_string()),
            ),
            r(
                "serve.power_watts",
                None,
                "30 (quiet/auto), none (guarded)",
                s.power_watts.map(|v| v.to_string()),
            ),
            r(
                "serve.drain_timeout_secs",
                None,
                "30",
                num(s.drain_timeout_secs),
            ),
            r("serve.relay_mode", None, "auto", s.relay_mode.clone()),
            r(
                "serve.engines",
                Some("SARAGOSSA_SERVE_ENGINES"),
                "1",
                num(s.engines),
            ),
            r(
                "serve.background_models",
                None,
                "none",
                s.background_models.as_ref().map(|v| v.join(",")),
            ),
            r(
                "serve.background_share",
                None,
                "10",
                num(s.background_share),
            ),
            r(
                "enhance.max_streams",
                Some("SARAGOSSA_ENHANCE_MAX_STREAMS"),
                "2",
                num(e.max_streams),
            ),
            r(
                "enhance.idle_timeout_secs",
                Some("SARAGOSSA_ENHANCE_IDLE_TIMEOUT_SECS"),
                "30",
                num(e.idle_timeout_secs),
            ),
            r(
                "memory.cap_bytes",
                Some("SARAGOSSA_SERVE_MEMORY_CAP_BYTES"),
                "auto-detect",
                num(m.cap_bytes),
            ),
            r(
                "memory.headroom_bytes",
                Some("SARAGOSSA_SERVE_MEMORY_HEADROOM_BYTES"),
                "2147483648",
                num(m.headroom_bytes),
            ),
        ];
        rows.extend(self.acceleration.rows());
        rows
    }

    /// Settings read via `env_var`, under their canonical name.
    fn env_entries(&self) -> HashMap<&'static str, String> {
        let mut entries: HashMap<_, _> = self
            .rows()
            .into_iter()
            .filter_map(|r| Some((r.env?, r.value?)))
            .collect();
        if let Some(mode) = &self.speculation.mode {
            // Internal profile key, not another environment variable. Keep the
            // requested mode for capability checks after resolving legacy flags.
            entries.insert("speculation.mode", mode.clone());
            if mode == "off" {
                entries.insert("SARAGOSSA_RUST_MTP_DECODE", "0".into());
            }
            if matches!(mode.as_str(), "off" | "mtp") {
                entries.insert("SARAGOSSA_RUST_DFLASH_DRAFT_DIR", "0".into());
            }
        }
        entries
    }

    /// Keys whose value differs from `other`.
    pub fn changed_keys(&self, other: &Self) -> Vec<&'static str> {
        self.rows()
            .into_iter()
            .zip(other.rows())
            .filter(|(a, b)| a.value != b.value)
            .map(|(a, _)| a.key)
            .collect()
    }

    /// Installs the settings read by `env_var`; call before any reader
    /// using `OnceLock`. Returns false if a profile was already installed.
    pub fn install(&self) -> bool {
        INSTALLED.set(self.env_entries()).is_ok()
    }
}

/// Resolved profile: preset, file and `--set` merged, with their provenance.
pub struct Resolved {
    /// Effective values of the profile layer (preset < file < `--set`).
    pub profile: Profile,
    /// Values coming from `--set` only.
    forced: Profile,
    file: Table,
    set: Table,
    preset: Option<(&'static str, Table)>,
    label: String,
}

fn merge(base: &mut Table, over: Table) {
    for (k, v) in over {
        match (base.get_mut(&k), v) {
            (Some(Value::Table(b)), Value::Table(o)) => merge(b, o),
            (_, v) => {
                base.insert(k, v);
            }
        }
    }
}

fn has(table: &Table, key: &str) -> bool {
    key.split_once('.')
        .and_then(|(s, k)| table.get(s)?.as_table()?.get(k))
        .is_some()
}

fn from_table(table: Table, ctx: &str) -> Result<Profile, ProfileError> {
    table
        .try_into::<Profile>()
        .map_err(|e| err(ctx, e))?
        .validate()
}

impl Resolved {
    /// Resolves `source` (file path or preset name; `None` = empty),
    /// then applies the `--set section.key=value` entries.
    /// Bare names select built-ins; paths contain a separator or extension.
    /// `./fast` is a file and must exist; missing paths never become presets.
    pub fn resolve(source: Option<&str>, sets: &[String]) -> Result<Self, ProfileError> {
        match source {
            None => Self::from_text("", "default", sets),
            Some(name) if PRESETS.iter().any(|(n, _)| *n == name) => {
                Self::from_text(&format!("extends = \"{name}\"\n"), name, sets)
            }
            Some(name)
                if !name.chars().any(std::path::is_separator)
                    && Path::new(name).extension().is_none() =>
            {
                Err(unknown_preset("--profile", name))
            }
            Some(path) => {
                let text = std::fs::read_to_string(path).map_err(|e| err(path, e))?;
                Self::from_text(&text, path, sets)
                    .map_err(|e| err(path, format!("{}: {}", e.context, e.message)))
            }
        }
    }

    fn from_text(text: &str, label: &str, sets: &[String]) -> Result<Self, ProfileError> {
        // First pass on the raw text: syntax and schema errors
        // then carry line and column.
        let typed: Profile = toml::from_str(text).map_err(|e| err("TOML", e.to_string()))?;
        let mut file: Table = text.parse().map_err(|e: toml::de::Error| err("TOML", e))?;
        file.remove("extends");
        let mut merged = Table::new();
        let mut preset = None;
        if let Some(name) = &typed.extends {
            let (n, body) = PRESETS
                .iter()
                .find(|(n, _)| n == name)
                .ok_or_else(|| unknown_preset("extends", name))?;
            let table: Table = body.parse().map_err(|e: toml::de::Error| err(n, e))?;
            merged = table.clone();
            preset = Some((*n, table));
        }
        merge(&mut merged, file.clone());
        let mut set = Table::new();
        for item in sets {
            let (key, value) = item
                .split_once('=')
                .ok_or_else(|| err("--set", format!("{item:?}: expected section.key=value")))?;
            let (section, name) = key
                .trim()
                .split_once('.')
                .ok_or_else(|| err("--set", format!("{key:?}: expected section.key")))?;
            // TOML value (number, boolean, quoted string), otherwise raw text.
            let value = format!("v = {}", value.trim())
                .parse::<Table>()
                .ok()
                .and_then(|mut t| t.remove("v"))
                .unwrap_or_else(|| Value::String(value.trim().to_string()));
            let entry = set
                .entry(section.to_string())
                .or_insert_with(|| Value::Table(Table::new()));
            if let Value::Table(t) = entry {
                t.insert(name.to_string(), value);
            }
        }
        let forced = from_table(set.clone(), "--set")?;
        merge(&mut merged, set.clone());
        Ok(Self {
            profile: from_table(merged, label)?,
            forced,
            file,
            set,
            preset,
            label: label.to_string(),
        })
    }

    /// Installs the profile and the `--set` layer.
    pub fn install(&self) -> bool {
        let _ = FORCED.set(self.forced.env_entries());
        self.profile.install()
    }

    /// Read a setting without installing global state, with the same precedence
    /// as `env_var`. Useful when parsing CLI options before starting the engine.
    pub fn env_var(&self, name: &str) -> Option<String> {
        self.env_var_with(name, &|name| std::env::var(name).ok())
    }

    fn env_var_with(&self, name: &str, read: &impl Fn(&str) -> Option<String>) -> Option<String> {
        self.forced
            .env_entries()
            .remove(name)
            .or_else(|| {
                (name != "speculation.mode")
                    .then(|| environment_value(name, read).map(|(_, v)| v))
                    .flatten()
            })
            .or_else(|| self.profile.env_entries().remove(name))
    }

    /// Effective configuration: one `key = value  # origin` line per key.
    ///
    /// The environment is read here under its canonical name; the dedicated
    /// `serve` CLI options (`--max-tokens-cap`...) are not known.
    pub fn report(&self) -> String {
        self.report_with(&|name| std::env::var(name).ok())
    }

    fn report_with(&self, read: &impl Fn(&str) -> Option<String>) -> String {
        let mut out = String::new();
        for mut row in self.profile.rows() {
            let profile_key = if row.key == "speculation.draft_model"
                && matches!(
                    self.profile.speculation.mode.as_deref(),
                    Some("off" | "mtp")
                ) {
                row.value = Some("0".into());
                "speculation.mode"
            } else {
                row.key
            };
            let from_env = row.env.and_then(|n| environment_value(n, read));
            let from_profile = || {
                if has(&self.file, profile_key) {
                    (row.value.clone(), format!("profile {}", self.label))
                } else if let Some((name, _)) =
                    self.preset.iter().find(|(_, t)| has(t, profile_key))
                {
                    (row.value.clone(), format!("preset {name}"))
                } else {
                    (None, "default".to_string())
                }
            };
            let forced = row
                .env
                .and_then(|name| self.forced.env_entries().remove(name));
            let (value, origin) = if let Some(value) = forced {
                (Some(value), "--set".to_string())
            } else if has(&self.set, row.key) {
                (row.value.clone(), "--set".to_string())
            } else if let Some((name, v)) = from_env {
                match row.normalize_env(&v) {
                    Some(value) => (Some(value), format!("env {name}")),
                    None if row.invalid_env_uses_profile() => from_profile(),
                    None if row.key == "serve.engines" => (
                        Some(format!("{v:?} (invalid: expected 1..=16)")),
                        format!("env {name}"),
                    ),
                    None => (None, "default".to_string()),
                }
            } else {
                from_profile()
            };
            let shown = if row.key == "acceleration.olala_fast" {
                acceleration::olala_fast_report(value.as_deref(), |name| {
                    self.env_var_with(name, read)
                })
            } else {
                value.unwrap_or_else(|| row.default.to_string())
            };
            out.push_str(&format!("{} = {shown}  # {origin}\n", row.key));
        }
        out
    }
}

static INSTALLED: OnceLock<HashMap<&'static str, String>> = OnceLock::new();
static FORCED: OnceLock<HashMap<&'static str, String>> = OnceLock::new();

/// Value forced by `--set`: takes priority over the environment.
pub(super) fn forced(name: &str) -> Option<String> {
    FORCED.get()?.get(name).cloned()
}

/// Value from the profile for `name`, if a profile is installed and defines it.
pub(super) fn lookup(name: &str) -> Option<String> {
    INSTALLED.get()?.get(name).cloned()
}

/// Provenance only. The caller supplies the value from the actual reader.
/// An invalid boolean masks the file and falls back to the reader default.
#[cfg(gpu_metal)]
pub(crate) fn switch_source(name: &str, boolean: bool) -> &'static str {
    if forced(name).is_some() {
        return "profile";
    }
    if let Some((_, value)) = environment_value(name, &|key| std::env::var(key).ok()) {
        if boolean && super::env_flag_value(&value).is_none() {
            return "default";
        }
        return "env";
    }
    if lookup(name).is_some() {
        "profile"
    } else {
        "default"
    }
}

#[cfg(all(test, gpu_metal))]
pub(crate) fn acceleration_keys() -> impl Iterator<Item = &'static str> {
    AccelerationSection::default()
        .rows()
        .into_iter()
        .filter_map(|row| row.env)
}

#[cfg(test)]
mod tests;
