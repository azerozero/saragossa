//! Small shared snapshots for probes, independent of the inference queues.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod prometheus;

use serde::Serialize;
use serde_json::{json, Value};

use super::admin_protocol;
use super::args::{ServeArgs, ServeModelConfig};

pub(super) struct Status {
    started: Instant,
    listen: std::sync::OnceLock<String>,
    models: Mutex<Vec<Model>>,
    non_chat_configured: AtomicBool,
    pub(super) active: Arc<AtomicUsize>,
}

impl Default for Status {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            listen: Default::default(),
            models: Mutex::default(),
            non_chat_configured: AtomicBool::default(),
            active: Arc::default(),
        }
    }
}

struct Model {
    config: ServeModelConfig,
    family: Option<String>,
    preload: bool,
    engines: usize,
    metrics: Arc<ModelMetrics>,
}

#[derive(Default)]
pub(super) struct ModelMetrics {
    loaded: AtomicUsize,
    active: Arc<AtomicUsize>,
    weights: AtomicU64,
    kv: AtomicU64,
    working: Arc<AtomicUsize>,
    completions: Mutex<CompletionMetrics>,
}

#[derive(Default, Serialize)]
struct CompletionMetrics {
    requests: u64,
    prompt_tokens: u64,
    generated_tokens: u64,
    #[serde(skip)]
    speculation: Option<&'static str>,
    #[serde(skip)]
    last: Option<(Instant, Option<f64>)>,
    #[serde(skip)]
    prefill_rate: Option<f64>,
    #[serde(skip)]
    first_tokens: VecDeque<Duration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speculative: Option<SpeculativeMetrics>,
}

#[derive(Default, Serialize)]
struct SpeculativeMetrics {
    proposed: u64,
    accepted: u64,
}

/// Each engine owns one handle; eviction or dropping the slot releases it.
#[derive(Default)]
pub(super) struct ModelLoad {
    pub(super) metrics: Arc<ModelMetrics>,
    loaded: bool,
    kv: u64,
}

impl ModelLoad {
    pub(super) fn new(metrics: Arc<ModelMetrics>) -> Self {
        Self {
            metrics,
            loaded: false,
            kv: 0,
        }
    }

    /// Weights are shared by all engines, caches belong to the slot.
    pub(super) fn publish(&mut self, weights: u64, kv: u64) {
        self.metrics.weights.store(weights, Ordering::Relaxed);
        self.set_kv(kv);
        self.set_loaded(true);
    }

    pub(super) fn set_kv(&mut self, bytes: u64) {
        if bytes >= self.kv {
            self.metrics
                .kv
                .fetch_add(bytes - self.kv, Ordering::Relaxed);
        } else {
            self.metrics
                .kv
                .fetch_sub(self.kv - bytes, Ordering::Relaxed);
        }
        self.kv = bytes;
    }

    pub(super) fn set_loaded(&mut self, loaded: bool) {
        if loaded != self.loaded {
            if loaded {
                self.metrics.loaded.fetch_add(1, Ordering::Relaxed);
            } else {
                self.set_kv(0);
                self.metrics.loaded.fetch_sub(1, Ordering::Relaxed);
            }
            self.loaded = loaded;
        }
    }
}

impl Drop for ModelLoad {
    fn drop(&mut self) {
        self.set_loaded(false);
    }
}

#[derive(Default)]
pub(super) struct Observation {
    pub(super) timings: saragossa::GenerationTimings,
    pub(super) reused: usize,
    pub(super) first_token: Option<Duration>,
}

impl ModelMetrics {
    pub(super) fn begin(&self, count: usize) -> Option<super::dispatch::Reservation> {
        super::dispatch::Reservation::acquire(&self.active, count, usize::MAX)
    }

    pub(super) fn working_kv(&self, bytes: u64) -> Option<super::dispatch::Reservation> {
        super::dispatch::Reservation::acquire(&self.working, bytes as usize, usize::MAX)
    }

    fn snapshot(&self, id: &str, counters: &CompletionMetrics) -> admin_protocol::Model {
        let loaded = self.loaded.load(Ordering::Relaxed) != 0;
        let kv = if loaded {
            self.kv
                .load(Ordering::Relaxed)
                .saturating_add(self.working.load(Ordering::Relaxed) as u64)
        } else {
            0
        };
        admin_protocol::Model {
            name: id.to_owned(),
            loaded,
            tok_s: counters.last.and_then(|(_, rate)| rate),
            badge: counters.speculation.map(|path| badge(path).to_owned()),
            memory_bytes: if loaded {
                self.weights.load(Ordering::Relaxed).saturating_add(kv)
            } else {
                0
            },
            kv_bytes: kv,
            active_requests: self.active.load(Ordering::Relaxed),
        }
    }

    /// Counts finished generations once, across APIs, streams and engines.
    pub(super) fn record(
        &self,
        prompt: usize,
        generated: usize,
        path: Option<&'static str>,
        speculative: Option<&saragossa::SpeculativeStats>,
        sample: Observation,
    ) {
        let mut counters = self.completions.lock().unwrap_or_else(|e| e.into_inner());
        counters.requests = counters.requests.saturating_add(1);
        counters.prompt_tokens = counters.prompt_tokens.saturating_add(prompt as u64);
        counters.generated_tokens = counters.generated_tokens.saturating_add(generated as u64);
        let Observation {
            timings,
            reused,
            first_token,
        } = sample;
        if generated > 0 {
            if let Some(ttft) = first_token {
                if counters.first_tokens.len() == 128 {
                    counters.first_tokens.pop_front();
                }
                counters.first_tokens.push_back(ttft);
            }
        }
        if path.is_some() {
            let fresh = prompt.saturating_sub(reused);
            counters.prefill_rate = (!timings.prefill.is_zero() && fresh > 0)
                .then(|| fresh as f64 / timings.prefill.as_secs_f64());
            counters.speculation = path;
            let rate = (!timings.decode.is_zero() && timings.decode_tokens > 0)
                .then(|| timings.decode_tokens as f64 / timings.decode.as_secs_f64());
            counters.last = Some((Instant::now(), rate));
        }
        if let Some(stats) = speculative {
            let total = counters.speculative.get_or_insert_with(Default::default);
            total.proposed = total.proposed.saturating_add(stats.proposed as u64);
            total.accepted = total.accepted.saturating_add(stats.accepted as u64);
        }
    }
}

fn badge(path: &str) -> &'static str {
    match path {
        "dflash" => "DFlash",
        "mtp" => "MTP",
        _ => "AR",
    }
}

impl Status {
    /// Only read published counters. Never ask an engine to inspect its weights.
    pub(super) fn admin_snapshot(&self, profile: &str) -> admin_protocol::Status {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows = Vec::with_capacity(models.len());
        let mut loaded = None;
        let mut latest = None;
        for model in models.iter() {
            let counters = model
                .metrics
                .completions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let id = &model.config.id;
            let finished = counters.last.map(|(at, _)| at);
            let row = model.metrics.snapshot(id, &counters);
            if row.loaded && loaded.is_none_or(|(at, _)| finished > at) {
                loaded = Some((finished, id));
            }
            rows.push(row);
            if let Some((at, rate)) = counters.last {
                if latest.is_none_or(|(previous, _, _, _)| at > previous) {
                    latest = Some((at, id, rate, counters.speculation));
                }
            }
        }
        let (requested, effective) = super::auto_yield::shares();
        admin_protocol::Status {
            pid: std::process::id(),
            profile: profile.to_owned(),
            active: self.active.load(Ordering::Relaxed) > 0,
            gpu_share: admin_protocol::GpuShare {
                requested,
                effective,
            },
            listen: self.listen.get().cloned().unwrap_or_default(),
            models: rows,
            reload_failed: super::reload::failed(),
            loaded_model: loaded.map(|(_, id)| id.clone()),
            last_generation: latest.map(|(_, id, tok_s, path)| admin_protocol::Generation {
                model: id.clone(),
                tok_s,
                badge: badge(path.unwrap_or("ar")).to_owned(),
            }),
        }
    }

    /// Publish the bound endpoint, including the port assigned for `--port 0`.
    pub(super) fn set_listen(&self, address: String) {
        let _ = self.listen.set(address);
    }

    pub(super) fn configure_launch(&self, args: &ServeArgs) {
        // These modalities load lazily and their configuration is not hot-reloaded.
        self.non_chat_configured.store(
            args.stt_model.is_some() || args.tts_model.is_some() || args.embed_model.is_some(),
            Ordering::Relaxed,
        );
        self.configure(&args.models, args.preload, args.engines);
    }

    /// Keeps counters for surviving aliases, including across path changes.
    pub(super) fn configure(&self, configs: &[ServeModelConfig], preload: bool, engines: usize) {
        let mut models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        let mut old = std::mem::take(&mut *models);
        *models = configs.iter().map(|config| {
            let metrics = if let Some(index) = old.iter().position(|m| m.config.id == config.id) {
                let model = old.swap_remove(index);
                if super::reload::same_model(&model.config, config) {
                    return model;
                }
                model.metrics
            } else {
                Arc::default()
            };
            // Only metadata is read here; probes never load weights or tokenizers.
            let family = std::fs::read(config.path.join("config.json")).ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                .and_then(|value| value["model_type"].as_str().map(|name| {
                    if saragossa::qwen_loader::qwen4_exp::Qwen4ExpConfig::supports_model_type(name) {
                        "qwen4".to_string()
                    } else {
                        name.to_string()
                    }
                }));
            Model { config: config.clone(), family, preload, engines, metrics }
        }).collect();
    }

    pub(super) fn metrics(&self, config: &ServeModelConfig) -> Arc<ModelMetrics> {
        self.models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|model| super::reload::same_model(&model.config, config))
            .map(|model| Arc::clone(&model.metrics))
            .unwrap_or_default()
    }

    pub(super) fn not_ready_reason(&self) -> Option<&'static str> {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        if models.is_empty() && !self.non_chat_configured.load(Ordering::Relaxed) {
            Some("no models configured")
        } else if models
            .iter()
            .any(|model| model.preload && model.metrics.loaded.load(Ordering::Relaxed) == 0)
        {
            Some("preloaded models are not all loaded")
        } else {
            None
        }
    }

    pub(super) fn snapshot(&self) -> Value {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        let models: Vec<_> = models
            .iter()
            .map(|model| {
                let counters = model
                    .metrics
                    .completions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                json!({
                    "id": model.config.id,
                    "family": model.family,
                    "loaded": model.metrics.loaded.load(Ordering::Relaxed) > 0,
                    "engines": model.engines,
                    "speculation": counters.speculation,
                    "counters": &*counters,
                })
            })
            .collect();
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "uptime_seconds": self.started.elapsed().as_secs_f64(),
            "models": models,
            "memory": {
                "resident_bytes": saragossa::memory_guard::process_footprint_bytes(),
                "headroom_bytes": saragossa::runtime_flags::serve_memory_headroom_bytes(),
            },
        })
    }
}
