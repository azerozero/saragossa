//! Small shared snapshots for probes, independent of the inference queues.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Serialize;
use serde_json::{json, Value};

use super::args::{ServeArgs, ServeModelConfig};

pub(super) struct Status {
    started: Instant,
    models: Mutex<Vec<Model>>,
    non_chat_configured: AtomicBool,
}

impl Default for Status {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            models: Mutex::default(),
            non_chat_configured: AtomicBool::default(),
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
    completions: Mutex<CompletionMetrics>,
}

#[derive(Default, Serialize)]
struct CompletionMetrics {
    requests: u64,
    prompt_tokens: u64,
    generated_tokens: u64,
    #[serde(skip)]
    speculation: Option<&'static str>,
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
}

impl ModelLoad {
    pub(super) fn new(metrics: Arc<ModelMetrics>) -> Self {
        Self {
            metrics,
            loaded: false,
        }
    }

    pub(super) fn set_loaded(&mut self, loaded: bool) {
        if loaded != self.loaded {
            if loaded {
                self.metrics.loaded.fetch_add(1, Ordering::Relaxed);
            } else {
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

impl ModelMetrics {
    /// Counts finished generations once, across APIs, streams and engines.
    pub(super) fn record(
        &self,
        prompt: usize,
        generated: usize,
        path: Option<&'static str>,
        speculative: Option<&saragossa::SpeculativeStats>,
    ) {
        let mut counters = self.completions.lock().unwrap_or_else(|e| e.into_inner());
        counters.requests = counters.requests.saturating_add(1);
        counters.prompt_tokens = counters.prompt_tokens.saturating_add(prompt as u64);
        counters.generated_tokens = counters.generated_tokens.saturating_add(generated as u64);
        if path.is_some() {
            counters.speculation = path;
        }
        if let Some(stats) = speculative {
            let total = counters.speculative.get_or_insert_with(Default::default);
            total.proposed = total.proposed.saturating_add(stats.proposed as u64);
            total.accepted = total.accepted.saturating_add(stats.accepted as u64);
        }
    }
}

impl Status {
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
