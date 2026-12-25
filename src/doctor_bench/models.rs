//! Inventory metadata and role-specific checks; never load weight payloads.

use std::path::{Path, PathBuf};

use saragossa::qwen_loader::qwen4_exp::Qwen4ExpConfig;
use serde_json::Value;

use super::{
    health::{Check, Status},
    ModelAssets, ModelConfig,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModelScope {
    Inventory,
    Named,
}

impl ModelScope {
    pub fn label(self) -> &'static str {
        match self {
            Self::Inventory => "inventory",
            Self::Named => "named",
        }
    }

    pub fn problem_status(self) -> Status {
        match self {
            Self::Inventory => Status::Warn,
            Self::Named => Status::Fail,
        }
    }
}

#[derive(Debug)]
pub(super) struct ModelTarget {
    pub path: PathBuf,
    pub scope: ModelScope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModelRole {
    Llm,
    Qwen4,
    Whisper,
    Tts,
    Embedder,
    Unsupported,
}

impl ModelRole {
    pub fn detect(name: &str, raw: &Value) -> Self {
        let model_type = raw["model_type"].as_str().unwrap_or_default();
        // Flash-Next has its own tokenizer and config, even for causal LM exports.
        if Qwen4ExpConfig::supports_model_type(model_type) {
            return Self::Qwen4;
        }
        let model_type = model_type.to_ascii_lowercase();
        let architectures = raw.get("architectures").and_then(Value::as_array);
        let has_arch = |needle: &str| {
            architectures.is_some_and(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|arch| arch.to_ascii_lowercase().contains(needle))
            })
        };
        // Audio and encoder families must be classified before causal text models.
        if model_type == "whisper" || has_arch("whisper") {
            return Self::Whisper;
        }
        if matches!(model_type.as_str(), "qwen3_tts" | "qwen3-tts") || has_arch("qwen3tts") {
            return Self::Tts;
        }
        if model_type == "bert" || (has_arch("bertmodel") && !has_arch("roberta")) {
            return Self::Embedder;
        }
        if model_type.contains("voxtral")
            || model_type.contains("chatterbox")
            || model_type.contains("tts")
            || has_arch("embedding")
            || has_arch("encoder")
            || has_arch("voxtral")
            || has_arch("chatterbox")
        {
            return Self::Unsupported;
        }
        if has_arch("forcausallm")
            || matches!(
                model_type.as_str(),
                "qwen2"
                    | "qwen2_moe"
                    | "qwen3"
                    | "qwen3_moe"
                    | "qwen3_next"
                    | "qwen3_5"
                    | "qwen3_5_text"
                    | "qwen3_5_moe"
                    | "qwen3_5_moe_text"
                    | "qwen3_8"
                    | "qwen3_8_moe"
                    | "gemma"
                    | "gemma2"
                    | "gemma3"
                    | "gemma3_text"
                    | "gemma4"
                    | "gemma4_text"
                    | "llama"
                    | "mistral"
                    | "mixtral"
                    | "phi3"
            )
        {
            return Self::Llm;
        }
        // Only use repository names when config metadata does not identify a family.
        if model_type.is_empty() && architectures.is_none_or(Vec::is_empty) {
            let name = name.to_ascii_lowercase();
            if name.contains("whisper") {
                return Self::Whisper;
            }
            if name.contains("qwen3-tts") || name.contains("qwen3_tts") {
                return Self::Tts;
            }
            if name.contains("e5-small") {
                return Self::Embedder;
            }
        }
        Self::Unsupported
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Llm | Self::Qwen4 => "LLM",
            Self::Whisper => "STT Whisper",
            Self::Tts => "TTS Qwen3",
            Self::Embedder => "embedder",
            Self::Unsupported => "unsupported",
        }
    }

    pub fn is_supported(self) -> bool {
        match self {
            Self::Llm | Self::Qwen4 => true,
            Self::Whisper => cfg!(feature = "stt"),
            Self::Tts => cfg!(feature = "tts"),
            Self::Embedder => cfg!(feature = "embed"),
            Self::Unsupported => false,
        }
    }
}

pub(super) fn model_name(path: &Path) -> String {
    let basename = path
        .file_name()
        .and_then(|part| part.to_str())
        .unwrap_or("<model>");
    if let Some(snapshots) = path
        .parent()
        .filter(|parent| parent.file_name().is_some_and(|name| name == "snapshots"))
    {
        if let Some(repo) = snapshots
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .and_then(crate::hf_resolve::repo_id_from_cache_folder)
        {
            let revision = basename.chars().take(8).collect::<String>();
            return format!("{repo}@{revision}");
        }
    }
    basename.to_string()
}

/// Discovery must retain incomplete snapshots and continue past unreadable repos.
pub(super) fn cached_snapshots(cache_dir: &Path, checks: &mut Vec<Check>) -> Vec<PathBuf> {
    let mut snapshots = Vec::new();
    if !cache_dir.exists() {
        return snapshots;
    }
    for repo in inventory_entries(cache_dir, checks) {
        if repo
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(crate::hf_resolve::repo_id_from_cache_folder)
            .is_none()
        {
            continue;
        }
        let root = repo.join("snapshots");
        if root.is_dir() {
            snapshots.extend(
                inventory_entries(&root, checks)
                    .into_iter()
                    .filter(|path| path.is_dir()),
            );
        }
    }
    snapshots
}

fn inventory_entries(path: &Path, checks: &mut Vec<Check>) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let mut warn = |error| {
        checks.push(Check::new(
            Status::Warn,
            "model inventory",
            format!("reading {}: {error}", path.display()),
        ))
    };
    match std::fs::read_dir(path) {
        Ok(entries) => {
            for entry in entries {
                match entry {
                    Ok(entry) => paths.push(entry.path()),
                    Err(error) => warn(error),
                }
            }
        }
        Err(error) => warn(error),
    }
    paths
}

/// Presence checks are inventory warnings; semantic validation is only for named models.
pub(super) fn missing_artifacts(path: &Path, role: ModelRole) -> Vec<String> {
    let required: &[&str] = match role {
        ModelRole::Llm | ModelRole::Whisper => &["tokenizer.json"],
        ModelRole::Qwen4 => &[
            "tiktoken.model",
            "tokenizer_config.json",
            "model.safetensors.index.json",
        ],
        ModelRole::Tts => &[
            "vocab.json",
            "merges.txt",
            "model.safetensors",
            "speech_tokenizer/config.json",
            "speech_tokenizer/model.safetensors",
        ],
        ModelRole::Embedder => &["tokenizer.json", "model.safetensors"],
        ModelRole::Unsupported => return Vec::new(),
    };
    let mut missing = required
        .iter()
        .filter(|file| !path.join(file).is_file())
        .map(|file| format!("incomplete download: missing {file}"))
        .collect::<Vec<_>>();
    if matches!(role, ModelRole::Llm | ModelRole::Qwen4) {
        if let Ok(shards) = super::list_safetensors(path) {
            if !shards.iter().any(|shard| shard.is_file()) {
                missing.push("incomplete download: missing *.safetensors".to_string());
            }
        }
    }
    #[cfg(feature = "stt")]
    if role == ModelRole::Whisper {
        let _ = record(
            saragossa::whisper::whisper_weights_path(path),
            "Whisper weights",
            &mut missing,
        );
    }
    let index = path.join("model.safetensors.index.json");
    if index.is_file() {
        match super::read_json(&index) {
            Ok(raw) => {
                if let Some(map) = raw.get("weight_map").and_then(Value::as_object) {
                    let shards = map
                        .values()
                        .filter_map(Value::as_str)
                        .collect::<std::collections::BTreeSet<_>>();
                    for shard in shards {
                        if !path.join(shard).is_file() {
                            missing.push(format!("incomplete download: missing {shard}"));
                        }
                    }
                }
            }
            Err(error) => missing.push(error.to_string()),
        }
    }
    missing
}

pub(super) fn validate_model(
    path: &Path,
    role: ModelRole,
    raw: &Value,
    errors: &mut Vec<String>,
) -> (Option<ModelConfig>, Option<ModelAssets>) {
    match role {
        ModelRole::Llm => {
            let config = record(
                ModelConfig::from_file(path.join("config.json")),
                "LLM config",
                errors,
            );
            let assets = record(ModelAssets::load_local(path), "LLM assets", errors);
            return (config, assets);
        }
        ModelRole::Qwen4 => {
            let config = record(Qwen4ExpConfig::from_json(raw), "Qwen4 config", errors);
            let tokenizer = record(
                saragossa::qwen4_tokenizer::Qwen4Tokenizer::from_dir(path),
                "Qwen4 tokenizer",
                errors,
            );
            if let (Some(config), Some(tokenizer)) = (config, tokenizer) {
                if tokenizer.vocab_size() != config.vocab {
                    errors.push("Qwen4 tokenizer/model vocabulary mismatch".into());
                }
            }
        }
        #[cfg(feature = "stt")]
        ModelRole::Whisper => {
            let _ = record(
                saragossa::whisper::WhisperConfig::from_file(path.join("config.json")),
                "Whisper config",
                errors,
            );
            let _ = record(
                saragossa::RustTokenizer::from_file(path.join("tokenizer.json")),
                "Whisper tokenizer",
                errors,
            );
        }
        #[cfg(feature = "tts")]
        ModelRole::Tts => {
            let _ = record(
                saragossa::tts::TtsAssets::load_local(path),
                "TTS assets",
                errors,
            );
        }
        #[cfg(feature = "embed")]
        ModelRole::Embedder => {
            let _ = record(
                saragossa::text_embedder::TextEmbedder::validate_local_config(path),
                "embedder config",
                errors,
            );
            let _ = record(
                saragossa::RustTokenizer::from_file(path.join("tokenizer.json")),
                "embedder tokenizer",
                errors,
            );
        }
        _ => {}
    }
    (None, None)
}

fn record<T, E: std::fmt::Display>(
    result: Result<T, E>,
    label: &str,
    errors: &mut Vec<String>,
) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            errors.push(format!("{label}: {error}"));
            None
        }
    }
}

#[cfg(test)]
mod tests;
