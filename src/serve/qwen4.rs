//! Flash-Next capabilities and engine-owned chat generation.

use std::path::Path;

use saragossa::qwen4_generation::{validate_speculation as resolve_mode, DEFAULT_MTP_DEPTH};
use saragossa::qwen4_tokenizer::{ChatOptions, Qwen4ChatEncoder, Qwen4Tokenizer};

use super::args::{ServeArgs, ServeModelConfig};
use super::error::{ServeError, ServeResult};
use super::protocol::{ChatCompletionRequest, ResponseFormatMode};
use crate::RuntimeKind;

impl From<saragossa::qwen4_tokenizer::Qwen4Error> for ServeError {
    fn from(error: saragossa::qwen4_tokenizer::Qwen4Error) -> Self {
        match error {
            saragossa::qwen4_tokenizer::Qwen4Error::Io { path, source } => {
                Self::io(format!("Qwen4 tokenizer {}", path.display()), source)
            }
            other => Self::Http(other.to_string()),
        }
    }
}

pub(super) fn is_model_dir(path: &Path) -> bool {
    // Missing paths retain serve's lazy load error, like the other families.
    saragossa::qwen4_generation::is_model_dir(path).unwrap_or(false)
}

pub(super) fn validate_engines(models: &[ServeModelConfig], engines: usize) -> ServeResult<()> {
    if engines > 1 {
        if let Some(model) = models.iter().find(|model| is_model_dir(&model.path)) {
            return Err(ServeError::args(format!(
                "Qwen4 model {} requires --engines 1: Flash-Next sessions own their weights; multiple engines would duplicate them",
                model.id
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_token_rate(
    models: &[ServeModelConfig],
    max_tok_s: Option<f64>,
) -> ServeResult<()> {
    if max_tok_s.is_some() {
        if let Some(model) = models.iter().find(|model| is_model_dir(&model.path)) {
            return Err(ServeError::args(format!(
                "Qwen4 model {} does not support token-rate limits (--max-tok-s / serve.max_tok_s); remove the limit or unregister the model",
                model.id
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_speculation(
    models: &[ServeModelConfig],
    lookup: impl Fn(&str) -> Option<String>,
) -> ServeResult<()> {
    if models.iter().any(|model| is_model_dir(&model.path)) {
        resolve_mode(lookup, 0.0, DEFAULT_MTP_DEPTH)?;
    }
    Ok(())
}

#[cfg(any(gpu_metal, test))]
fn request_capacity(prompt_tokens: usize, max_tokens: usize) -> ServeResult<usize> {
    let limit = saragossa::qwen4_generation::MAX_SESSION_CAPACITY;
    prompt_tokens
        .saturating_sub(1)
        .checked_add(max_tokens)
        .filter(|&capacity| capacity <= limit)
        .ok_or_else(|| {
            ServeError::Http(format!(
                "Qwen4 context length: prompt {prompt_tokens} - 1 + max_tokens {max_tokens} exceeds session capacity {limit}"
            ))
        })
}

fn unsupported(feature: &'static str) -> ServeError {
    ServeError::InvalidParameter {
        param: feature,
        message: "not supported for Qwen4 Flash-Next",
    }
}

// Defaults in the generic decoder do not opt Flash-Next into these features.
const UNSUPPORTED_ENV: &[(&str, &str)] = &[
    ("SARAGOSSA_RUST_PREFIX_CACHE", "prefix cache"),
    ("SARAGOSSA_RUST_PREFIX_CACHE_CAP", "prefix cache"),
    ("SARAGOSSA_RUST_PREFIX_CACHE_BYTES", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_CACHE", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_CACHE_BYTES", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_CACHE_BLOCKS", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_BLOCK_TOKENS", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_BLOCKS_PER_SESSION", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_SSD_DIR", "SSD caching"),
    ("SARAGOSSA_SERVE_PREFIX_SSD_GIB", "SSD caching"),
    ("SARAGOSSA_SERVE_PREFIX_SSD_PRIORITY_TOKENS", "SSD caching"),
    ("SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB", "SSD caching"),
    ("SARAGOSSA_SERVE_BATCH", "light-batch"),
    ("SARAGOSSA_RUST_LIGHTBATCH_MULTI", "light-batch"),
    ("SARAGOSSA_RUST_LIGHTBATCH_QMM2", "light-batch"),
    ("SARAGOSSA_RUST_LIGHTBATCH_MOE2", "light-batch"),
    ("SARAGOSSA_RUST_DFLASH_TREE", "DFlash"),
];

fn enabled(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null | serde_json::Value::Bool(false) => false,
        serde_json::Value::Number(number) => number.as_f64() != Some(0.0),
        serde_json::Value::String(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "off" | "no" | "none"
        ),
        _ => true,
    }
}

pub(super) fn validate_request(
    request: &ChatCompletionRequest,
    args: &ServeArgs,
    lookup: impl Fn(&str) -> Option<String>,
) -> ServeResult<()> {
    if args.engines > 1 {
        return Err(unsupported("--engines > 1"));
    }
    if args.backend != RuntimeKind::Metal {
        return Err(unsupported("CPU backend; use --backend metal"));
    }
    if request.logprobs == Some(true) || request.top_logprobs.is_some() {
        return Err(unsupported("logprobs"));
    }
    if !matches!(request.response_format_mode()?, ResponseFormatMode::Text) {
        return Err(unsupported("guided decoding (response_format)"));
    }
    if request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty())
        || request.tool_choice.as_ref().is_some_and(enabled)
        || request.parallel_tool_calls == Some(true)
        || request.messages.iter().any(|message| {
            matches!(message.role.as_str(), "tool" | "function")
                || message
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
                || message.tool_call_id.is_some()
                || message.function_call.as_ref().is_some_and(enabled)
        })
    {
        return Err(unsupported("tools"));
    }
    for fields in std::iter::once(&request.extensions).chain(
        request
            .extensions
            .get("extra_body")
            .and_then(serde_json::Value::as_object),
    ) {
        for (name, value) in fields {
            if !enabled(value) {
                continue;
            }
            let feature = match name.as_str() {
                name if name.contains("ssd") && name.contains("cache") => "SSD caching",
                name if name.starts_with("prefix_cache") || name == "cache_prompt" => {
                    "prefix cache"
                }
                "light_batch" | "light-batch" => "light-batch",
                name if name.starts_with("dflash") => "DFlash",
                name if name.starts_with("guided_") || name == "grammar" => "guided decoding",
                "functions" | "function_call" => "tools",
                _ => continue,
            };
            return Err(unsupported(feature));
        }
    }
    if let Some(feature) = args.qwen4_unsupported_option {
        return Err(unsupported(feature));
    }
    for &(name, feature) in UNSUPPORTED_ENV {
        if lookup(name).is_some_and(|value| enabled(&value.into())) {
            return Err(unsupported(feature));
        }
    }
    if request
        .temperature
        .is_some_and(|v| !v.is_finite() || v < 0.0)
    {
        return Err(ServeError::InvalidParameter {
            param: "temperature",
            message: "expected a finite nonnegative number",
        });
    }
    if request
        .top_p
        .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 1.0)
    {
        return Err(ServeError::InvalidParameter {
            param: "top_p",
            message: "expected a number in (0, 1]",
        });
    }
    resolve_mode(
        &lookup,
        request.temperature.unwrap_or(0.0),
        DEFAULT_MTP_DEPTH,
    )
    .map_err(|error| match error {
        saragossa::InferError::UnsupportedQwen4Option(message) => ServeError::InvalidParameter {
            param: "temperature",
            message,
        },
        other => ServeError::Inference(other),
    })?;
    Ok(())
}

pub(super) fn encode_prompt(
    tokenizer: &Qwen4Tokenizer,
    request: &ChatCompletionRequest,
) -> ServeResult<Vec<usize>> {
    let messages: Vec<_> = request
        .messages
        .iter()
        .map(|message| {
            serde_json::json!({
                "role": message.role,
                "content": message.content,
                "reasoning_content": message.reasoning_content,
            })
        })
        .collect();
    Ok(Qwen4ChatEncoder::new(tokenizer)
        .render_tokens(
            &messages,
            None,
            &ChatOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..ChatOptions::default()
            },
        )?
        .into_iter()
        .map(|id| id as usize)
        .collect())
}

#[cfg(any(gpu_metal, test))]
fn generation_options(
    request: &ChatCompletionRequest,
    stop_token_ids: Vec<usize>,
    stop_sequences: Vec<Vec<usize>>,
) -> saragossa::GenerationOptions {
    saragossa::GenerationOptions {
        stop_token_ids,
        stop_sequences,
        temperature: request.temperature.unwrap_or(0.0),
        top_p: request.top_p.unwrap_or(1.0),
        top_k: request.top_k.unwrap_or(0),
        seed: request.sampler_seed(),
        token_constraint: None,
    }
}

#[cfg(gpu_metal)]
pub(super) use metal::LoadedQwen4;

#[cfg(gpu_metal)]
mod metal {
    use std::path::PathBuf;
    use std::time::Instant;

    use saragossa::qwen4_generation::{FlashNextGenerator, GenerationMode};
    use saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

    use super::*;
    use crate::serve::protocol::Usage;
    use crate::serve::state::{completion_text, ServedCompletion};
    use crate::serve::streaming::{
        CompletionStreamEvent, StreamingCompletionStart, StreamingTextDetokenizer,
    };

    pub(in crate::serve) struct LoadedQwen4 {
        directory: PathBuf,
        tokenizer: Qwen4Tokenizer,
        checkpoint: Option<Qwen4ExpCheckpoint>,
        generator: Option<FlashNextGenerator>,
        pub(in crate::serve) memory: (u64, u64),
        pub(in crate::serve) first_token: Option<std::time::Duration>,
        stop_token_ids: Vec<usize>,
        mode: GenerationMode,
    }

    impl LoadedQwen4 {
        pub(in crate::serve) fn is_loaded(&self) -> bool {
            self.generator.is_some()
        }

        pub(in crate::serve) fn load(
            directory: &Path,
            checkpoint: Qwen4ExpCheckpoint,
            initial_capacity: usize,
            mode: GenerationMode,
        ) -> ServeResult<Self> {
            let tokenizer = Qwen4Tokenizer::from_dir(directory)?;
            if tokenizer.vocab_size() != checkpoint.config.vocab {
                return Err(ServeError::args(
                    "Qwen4 tokenizer/model vocabulary mismatch",
                ));
            }
            let eos = usize::try_from(checkpoint.config.eos)
                .map_err(|_| ServeError::args("Qwen4 EOS token out of range"))?;
            let mut stop_token_ids = vec![eos];
            for name in ["<|endoftext|>", "<|im_end|>", "<|endofprompt|>"] {
                if let Some(id) = tokenizer.token_to_id(name) {
                    if !stop_token_ids.contains(&(id as usize)) {
                        stop_token_ids.push(id as usize);
                    }
                }
            }
            let mut loaded = Self {
                directory: directory.into(),
                tokenizer,
                checkpoint: Some(checkpoint),
                generator: None,
                memory: (0, 0),
                first_token: None,
                stop_token_ids,
                mode,
            };
            // Preload must upload weights and allocate a session, just like
            // the first request. Larger valid requests can still grow it.
            loaded.reserve(initial_capacity, None)?;
            serve_log!("saragossa speculation: {}", loaded.mode.decode_path());
            Ok(loaded)
        }

        fn reserve(
            &mut self,
            capacity: usize,
            guard: Option<&saragossa::MemoryGuard>,
        ) -> ServeResult<()> {
            if self
                .generator
                .as_ref()
                .is_some_and(|generator| generator.capacity() >= capacity)
            {
                return Ok(());
            }
            // Drop the old session before reopening: growing a request never
            // holds two weight copies. Every request prefills its entire history.
            self.generator = None;
            let mut checkpoint = match self.checkpoint.take() {
                Some(checkpoint) => checkpoint,
                None => Qwen4ExpCheckpoint::open(&self.directory)?,
            };
            if self.mode.mtp_depth() == 0 {
                checkpoint.config.mtp_layers = 0;
            }
            // The slot already checked initial admission. A growing context
            // needs a new projection after dropping the previous allocation.
            if let Some(guard) = guard {
                guard
                    .check_allocation(FlashNextGenerator::load_bytes(
                        &checkpoint,
                        capacity,
                        &self.mode,
                    )?)
                    .map_err(saragossa::InferError::MemoryGuard)?;
            }
            let c = &checkpoint.config;
            let full = c
                .layer_kinds
                .iter()
                .filter(|kind| **kind == saragossa::qwen_loader::qwen4_exp::Qwen4ExpLayerKind::Full)
                .count();
            let kv = (full * capacity.max(1) * c.kv_heads * c.head_dim * 8) as u64;
            self.memory = (FlashNextGenerator::resident_weight_bytes(&checkpoint), kv);
            self.generator = Some(FlashNextGenerator::open(checkpoint, capacity)?);
            Ok(())
        }

        pub(in crate::serve) fn complete(
            &mut self,
            request: &ChatCompletionRequest,
            max_tokens: usize,
            guard: &saragossa::MemoryGuard,
            on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
        ) -> ServeResult<(ServedCompletion, &'static str)> {
            let started = Instant::now();
            let prompt = encode_prompt(&self.tokenizer, request)?;
            // Reject before reserve can discard a healthy session or emit SSE.
            let capacity = request_capacity(prompt.len(), max_tokens)?;
            let stop_texts = request.stop_texts();
            let stop_sequences = stop_texts
                .iter()
                .map(|text| {
                    self.tokenizer
                        .encode(text)
                        .map(|ids| ids.into_iter().map(|id| id as usize).collect())
                })
                .collect::<saragossa::qwen4_tokenizer::Result<Vec<Vec<usize>>>>()?;
            let options = generation_options(request, self.stop_token_ids.clone(), stop_sequences);
            let depth = self.mode.mtp_depth();
            let mode = GenerationMode::from_options(&options, depth)?;
            self.reserve(capacity, Some(guard))?;
            let generator = self
                .generator
                .as_mut()
                .ok_or_else(|| ServeError::args("Qwen4 session missing after allocation"))?;
            let mut detokenizer =
                StreamingTextDetokenizer::qwen4(&self.tokenizer, &stop_texts, max_tokens);
            self.first_token = None;
            let mut stream_started = false;
            let mut failure = None;
            let generated = generator.generate(&prompt, max_tokens, &options, depth, |token| {
                let result = (|| {
                    if !stream_started {
                        self.first_token = Some(started.elapsed());
                        on_event(CompletionStreamEvent::Start(&StreamingCompletionStart {
                            model: request.model.clone(),
                            prompt_tokens: prompt.len(),
                            reused_prefix_tokens: 0,
                            prefill: started.elapsed(),
                        }))?;
                        stream_started = true;
                    }
                    detokenizer.push_token(token, on_event)
                })();
                match result {
                    Ok(()) => !detokenizer.stopped(),
                    Err(error) => {
                        failure = Some(error);
                        false
                    }
                }
            });
            // Reset on success, cancellation and inference errors, including a
            // zero-token request. A failed reset invalidates the whole session.
            let reset = generator.reset();
            if reset.is_err() {
                self.generator = None;
            }
            let output = generated?;
            reset?;
            if let Some(error) = failure {
                return Err(error);
            }
            if !stream_started {
                on_event(CompletionStreamEvent::Start(&StreamingCompletionStart {
                    model: request.model.clone(),
                    prompt_tokens: prompt.len(),
                    reused_prefix_tokens: 0,
                    prefill: output.timings.prefill,
                }))?;
            }
            let ids = output
                .tokens
                .iter()
                .map(|&id| {
                    u32::try_from(id)
                        .map_err(|_| ServeError::args("Qwen4 generated token out of range"))
                })
                .collect::<ServeResult<Vec<_>>>()?;
            let decoded = self.tokenizer.decode(&ids, true)?;
            let (content, finish_reason, matched_stop) =
                completion_text(decoded, &stop_texts, output.tokens.len(), max_tokens, false);
            detokenizer.finish(&content, on_event)?;
            let completion = ServedCompletion {
                model: request.model.clone(),
                content,
                finish_reason,
                matched_stop,
                usage: Usage::new(prompt.len(), output.tokens.len()),
                prompt_tokens: prompt.len(),
                reused_prefix_tokens: 0,
                timings: output.timings,
                total: started.elapsed(),
                logprobs: None,
            };
            Ok((completion, mode.decode_path()))
        }
    }
}

#[cfg(test)]
mod tests;
