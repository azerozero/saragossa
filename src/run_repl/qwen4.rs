//! Flash-Next dispatch for Qwen4 interactive and one-shot chat.

use std::path::Path;

use saragossa::InferError;

use super::RunArgs;
#[cfg(any(gpu_metal, test))]
use crate::CliResult;
use crate::RuntimeKind;

pub(super) fn is_model_dir(directory: &Path) -> saragossa::Result<bool> {
    saragossa::qwen4_generation::is_model_dir(directory)
}

pub(super) fn unsupported_flag(flag: &str) -> Option<(&'static str, bool)> {
    let name = flag.split('=').next()?;
    match name {
        "--dflash" => Some(("DFlash", false)),
        "--dflash-draft-dir" => Some(("DFlash", true)),
        "--light-batch" | "--batch" => Some(("light-batch", false)),
        "--prefix-cache" => Some(("prefix cache", false)),
        name if name.starts_with("--prefix-cache-") => Some(("prefix cache", true)),
        _ => None,
    }
}

// Only explicit settings are rejected. The generic decoder's default-on
// caches and light-batch kernels do not enable these features on Flash-Next.
const UNSUPPORTED_ENV: &[(&str, &str)] = &[
    ("SARAGOSSA_RUST_DFLASH_TREE", "DFlash"),
    ("SARAGOSSA_SERVE_BATCH", "light-batch"),
    ("SARAGOSSA_RUST_LIGHTBATCH_MULTI", "light-batch"),
    ("SARAGOSSA_RUST_LIGHTBATCH_QMM2", "light-batch"),
    ("SARAGOSSA_RUST_LIGHTBATCH_MOE2", "light-batch"),
    ("SARAGOSSA_RUST_PREFIX_CACHE", "prefix cache"),
    ("SARAGOSSA_RUST_PREFIX_CACHE_CAP", "prefix cache"),
    ("SARAGOSSA_RUST_PREFIX_CACHE_BYTES", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_CACHE", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_CACHE_BYTES", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_CACHE_BLOCKS", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_BLOCK_TOKENS", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_BLOCKS_PER_SESSION", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_SSD_DIR", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_SSD_GIB", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_SSD_PRIORITY_TOKENS", "prefix cache"),
    ("SARAGOSSA_SERVE_PREFIX_SSD_STAGING_MIB", "prefix cache"),
];

pub(super) fn validate_options(
    args: &RunArgs,
    lookup: impl Fn(&str) -> Option<String>,
) -> saragossa::Result<()> {
    if args.backend != RuntimeKind::Metal {
        return Err(InferError::UnsupportedQwen4Option(
            "CPU backend; use --backend metal",
        ));
    }
    // NOTE: the Flash-Next loops do not pace on decode_min_interval yet.
    if args.max_tok_s.is_some() {
        return Err(InferError::UnsupportedQwen4Option("--max-tok-s"));
    }
    if let Some(option) = args.unsupported_option {
        return Err(InferError::UnsupportedQwen4Option(option));
    }
    saragossa::qwen4_generation::validate_speculation(
        &lookup,
        args.temperature,
        saragossa::qwen4_generation::DEFAULT_MTP_DEPTH,
    )?;
    for &(name, feature) in UNSUPPORTED_ENV {
        if lookup(name).is_some_and(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "false" | "off" | "no"
            )
        }) {
            return Err(InferError::UnsupportedQwen4Option(feature));
        }
    }
    Ok(())
}

#[cfg(any(gpu_metal, test))]
fn generation_options(args: &RunArgs, stop_token_ids: Vec<usize>) -> saragossa::GenerationOptions {
    saragossa::GenerationOptions {
        stop_token_ids,
        temperature: args.temperature,
        top_p: args.top_p.unwrap_or(1.0),
        top_k: args.top_k.unwrap_or(0),
        seed: args.seed,
        ..saragossa::GenerationOptions::default()
    }
}

/// Keep a partial stop out of stdout until the next verified delta resolves it.
#[cfg(any(gpu_metal, test))]
fn flush_text(
    writer: &mut dyn std::io::Write,
    answer: &mut String,
    written: &mut usize,
    stops: &[String],
    finished: bool,
) -> std::io::Result<bool> {
    use crate::serve::streaming::{first_stop, longest_stop_prefix_suffix_len};

    let pending = &answer[*written..];
    let stop = first_stop(pending, stops);
    let end = if let Some(index) = stop {
        answer.truncate(*written + index);
        answer.len()
    } else if finished {
        answer.len()
    } else {
        answer.len() - longest_stop_prefix_suffix_len(pending, stops)
    };
    writer.write_all(&answer.as_bytes()[*written..end])?;
    writer.flush()?;
    *written = end;
    Ok(stop.is_some())
}

#[cfg(gpu_metal)]
pub(super) use metal::Qwen4Repl;

#[cfg(gpu_metal)]
mod metal {
    use std::io::Write;
    use std::path::PathBuf;

    use saragossa::qwen4_generation::{FlashNextGenerator, GenerationMode, DEFAULT_MTP_DEPTH};
    use saragossa::qwen4_tokenizer::{ChatOptions, Qwen4ChatEncoder, Qwen4Tokenizer};
    use saragossa::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
    use saragossa::{ChatTemplateMessage, GenerationOptions};

    use super::*;
    use crate::run_repl::ChatTurnGenerator;

    pub(crate) struct Qwen4Repl {
        directory: PathBuf,
        tokenizer: Qwen4Tokenizer,
        checkpoint: Option<Qwen4ExpCheckpoint>,
        generator: Option<FlashNextGenerator>,
        options: GenerationOptions,
        max_tokens: usize,
        mode: GenerationMode,
        timings: bool,
        stops: Vec<String>,
    }

    impl Qwen4Repl {
        pub(in crate::run_repl) fn load(directory: &Path, args: &RunArgs) -> CliResult<Self> {
            let tokenizer = Qwen4Tokenizer::from_dir(directory)?;
            let checkpoint = Qwen4ExpCheckpoint::open(directory)?;
            if tokenizer.vocab_size() != checkpoint.config.vocab {
                return Err(
                    InferError::Config("Qwen4 tokenizer/model vocabulary mismatch".into()).into(),
                );
            }
            let mut stop_token_ids = vec![usize::try_from(checkpoint.config.eos)?];
            for name in ["<|endoftext|>", "<|im_end|>", "<|endofprompt|>"] {
                if let Some(id) = tokenizer.token_to_id(name) {
                    if !stop_token_ids.contains(&(id as usize)) {
                        stop_token_ids.push(id as usize);
                    }
                }
            }
            let options = generation_options(args, stop_token_ids);
            let depth = DEFAULT_MTP_DEPTH.min(checkpoint.config.mtp_layers);
            let mode = GenerationMode::from_options(&options, depth)?;
            eprintln!("saragossa speculation: {}", mode.decode_path());
            Ok(Self {
                directory: directory.into(),
                tokenizer,
                checkpoint: Some(checkpoint),
                generator: None,
                options,
                max_tokens: args.max_tokens,
                mode,
                timings: args.timings,
                stops: args.stops.clone(),
            })
        }

        fn reserve(&mut self, capacity: usize) -> CliResult<()> {
            if self
                .generator
                .as_ref()
                .is_some_and(|generator| generator.capacity() >= capacity)
            {
                return Ok(());
            }
            // Release before reopening: a longer conversation must never hold
            // two copies of the weights. Every turn prefills its full history.
            self.generator = None;
            let mut checkpoint = match self.checkpoint.take() {
                Some(checkpoint) => checkpoint,
                None => Qwen4ExpCheckpoint::open(&self.directory)?,
            };
            if self.mode.mtp_depth() == 0 {
                checkpoint.config.mtp_layers = 0;
            }
            self.generator = Some(FlashNextGenerator::open(checkpoint, capacity)?);
            Ok(())
        }
    }

    impl ChatTurnGenerator for Qwen4Repl {
        fn generate_turn(
            &mut self,
            history: &[ChatTemplateMessage],
            writer: &mut dyn Write,
        ) -> CliResult<String> {
            let messages: Vec<_> = history
                .iter()
                .map(|message| {
                    serde_json::json!({
                        "role": message.role, "content": message.content,
                    })
                })
                .collect();
            let prompt: Vec<_> = Qwen4ChatEncoder::new(&self.tokenizer)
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
                .collect();
            let capacity = prompt
                .len()
                .saturating_sub(1)
                .checked_add(self.max_tokens)
                .ok_or_else(|| InferError::Config("Qwen4 capacity too large".into()))?;
            self.reserve(capacity)?;
            let generator = self.generator.as_mut().ok_or_else(|| {
                InferError::Config("Qwen4 session missing after allocation".into())
            })?;
            let mut stream = self.tokenizer.byte_level_decode_stream(true);
            let mut failure = None;
            let mut answer = String::new();
            let mut written = 0;
            let mut stopped = false;
            let stops = &self.stops;
            let generated = generator.generate(
                &prompt,
                self.max_tokens,
                &self.options,
                self.mode.mtp_depth(),
                |token| {
                    let result = (|| -> CliResult<()> {
                        if let Some(delta) = stream.step(u32::try_from(token)?)? {
                            answer.push_str(&delta);
                            stopped = flush_text(writer, &mut answer, &mut written, stops, false)?;
                        }
                        Ok(())
                    })();
                    match result {
                        Ok(()) => !stopped,
                        Err(error) => {
                            failure = Some(error);
                            false
                        }
                    }
                },
            )?;
            if let Some(error) = failure {
                return Err(error);
            }
            if !stopped {
                answer.push_str(&stream.pending_text()?);
                flush_text(writer, &mut answer, &mut written, stops, true)?;
            }
            if self.timings {
                eprintln!(
                    "{}",
                    serde_json::json!({
                        "speculation": self.mode.decode_path(),
                        "prompt": prompt.len(),
                        "tokens": generated.tokens.len(),
                        "prefill_s": generated.timings.prefill.as_secs_f64(),
                        "decode_s": generated.timings.decode.as_secs_f64(),
                    })
                );
            }
            Ok(answer)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_holds_cross_block_stops_and_flushes_incomplete_matches() -> CliResult<()> {
        let stops = ["é. END".to_owned()];
        let mut answer = "OK é.".to_owned();
        let mut written = 0;
        let mut out = Vec::new();
        assert!(!flush_text(
            &mut out,
            &mut answer,
            &mut written,
            &stops,
            false
        )?);
        assert_eq!(out.as_slice(), b"OK ");
        answer.push_str(" END ignored");
        assert!(flush_text(
            &mut out,
            &mut answer,
            &mut written,
            &stops,
            false
        )?);
        assert_eq!(answer, "OK ");
        assert_eq!(out.as_slice(), b"OK ");
        answer.push_str("é.");
        assert!(!flush_text(
            &mut out,
            &mut answer,
            &mut written,
            &stops,
            true
        )?);
        assert_eq!(out, answer.as_bytes());
        Ok(())
    }

    #[test]
    fn run_resolves_dflash_flags_before_loading_a_model() -> CliResult<()> {
        let parsed = crate::profile_args::ProfileArgs::take_with_source(
            [
                "--speculation",
                "dflash",
                "model",
                "--draft-model",
                "draft dir",
                "--backend",
                "metal",
                "--timings",
                "--stop",
                "END",
                "--max-tokens",
                "0",
            ]
            .map(str::to_owned),
            None,
        )?;
        let resolved = parsed.resolve()?;
        let mut args =
            RunArgs::parse_with(&resolved, parsed.rest)?.expect("invariant: model supplied");
        assert!(args.timings);
        assert_eq!(args.stops, ["END"]);
        assert_eq!(args.max_tokens, 0);
        validate_options(&args, |name| resolved.env_var(name))?;
        args.temperature = 0.1;
        let error = validate_options(&args, |name| resolved.env_var(name)).unwrap_err();
        assert!(error.to_string().contains("temperature"));
        Ok(())
    }

    #[test]
    fn maps_cli_sampling_options_without_losing_the_seed() -> CliResult<()> {
        let args = RunArgs::parse(
            [
                "model",
                "--temperature",
                "0.7",
                "--top-p",
                "0.8",
                "--top-k",
                "17",
                "--seed",
                "42",
            ]
            .map(str::to_string),
        )?
        .expect("invariant: model supplied");
        let options = generation_options(&args, vec![7, 9]);
        assert_eq!(options.temperature, 0.7);
        assert_eq!(options.top_p, 0.8);
        assert_eq!(options.top_k, 17);
        assert_eq!(options.seed, 42);
        assert_eq!(options.stop_token_ids, vec![7, 9]);
        assert!(options.stop_sequences.is_empty());
        let args = RunArgs::parse(["model".into()])?.expect("invariant: model supplied");
        let options = generation_options(&args, vec![]);
        assert_eq!(options.temperature, 0.0);
        assert_eq!(options.top_p, 1.0);
        assert_eq!(options.top_k, 0);
        Ok(())
    }

    #[test]
    fn dispatches_all_flash_next_exports_before_generic_loading() -> CliResult<()> {
        let directory = tempfile::tempdir()?;
        for (model_type, expected) in [
            ("qwen4_moe", true),
            ("qwen4_moe_text", true),
            ("qwen4_exp", true),
            ("qwen4_exp_text", true),
            ("qwen3_moe", false),
            ("qwen4_moe_vision", false),
            ("gemma4", false),
        ] {
            std::fs::write(
                directory.path().join("config.json"),
                serde_json::to_vec(
                    &serde_json::json!({"model_type": model_type, "text_config": {"model_type": "qwen4_moe_text"}}),
                )?,
            )?;
            assert_eq!(is_model_dir(directory.path())?, expected, "{model_type}");
        }
        std::fs::write(directory.path().join("config.json"), b"{")?;
        assert!(matches!(
            is_model_dir(directory.path()),
            Err(InferError::Json { .. })
        ));
        Ok(())
    }

    #[test]
    fn capability_errors_are_typed_and_defaults_do_not_enable_caches() -> CliResult<()> {
        let mut args = RunArgs::parse(["model", "--backend", "metal"].map(str::to_string))?
            .expect("invariant: model supplied");
        validate_options(&args, |_| None)?;
        for &(name, feature) in UNSUPPORTED_ENV {
            let error = validate_options(&args, |key| (key == name).then(|| "1".into()));
            assert!(
                matches!(error, Err(InferError::UnsupportedQwen4Option(actual)) if actual == feature)
            );
            validate_options(&args, |key| (key == name).then(|| "0".into()))?;
        }
        args.backend = RuntimeKind::Cpu;
        assert!(matches!(
            validate_options(&args, |_| None),
            Err(InferError::UnsupportedQwen4Option(_))
        ));
        Ok(())
    }

    #[test]
    fn rejects_explicit_cli_capabilities_after_model_dispatch() -> CliResult<()> {
        for flag in [
            "--dflash",
            "--light-batch",
            "--prefix-cache",
            "--prefix-cache-ssd-dir=cache",
        ] {
            let args = RunArgs::parse(["model", "--backend", "metal", flag].map(str::to_string))?
                .expect("invariant: model supplied");
            assert!(matches!(
                validate_options(&args, |_| None),
                Err(InferError::UnsupportedQwen4Option(_))
            ));
        }
        Ok(())
    }
}
