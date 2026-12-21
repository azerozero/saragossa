//! Interactive and one-shot chat for `saragossa run`.

use std::io::{self, BufRead, Read, Write};
use std::path::Path;

use saragossa::{
    render_flint_chat, render_gemma4_chat, render_gemma_chat, ChatTemplateMessage,
    GenerationOptions, ModelAssets,
};

use crate::hf_resolve;
use crate::serve::error::ServeError;
use crate::serve::streaming::{CompletionStreamEvent, StreamingTextDetokenizer};
use crate::{cli_error, load_decoder_with_runtime, next_value, CliResult, RuntimeKind};

mod qwen4;

/// Starts the interactive REPL or generates a single response.
pub(super) fn run(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    let raw: Vec<_> = args.into_iter().collect();
    if raw
        .iter()
        .any(|arg| matches!(arg.as_str(), "--help" | "-h"))
    {
        print_run_help();
        return Ok(());
    }
    let profile_args = crate::profile_args::ProfileArgs::take(raw)?;
    let resolved = profile_args.resolve()?;
    let Some(args) = RunArgs::parse_with(&resolved, profile_args.rest)? else {
        print_run_help();
        return Ok(());
    };
    resolved.install();
    saragossa::runtime_flags::validate_prefix_cache_limits()?;
    saragossa::initialize_kernel_environment();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    // Read stdin before downloading or loading a model so input errors fail early.
    let prompt = args
        .prompt
        .as_deref()
        .map(|prompt| read_prompt(prompt, &mut reader))
        .transpose()?;
    if let Some(rate) = args.max_tok_s {
        saragossa::set_decode_max_tokens_per_s(Some(rate));
    }
    if let Some(share) = args.gpu_share {
        saragossa::set_gpu_share(share);
    }
    crate::power_mode::spawn(args.power);
    let model_dir = hf_resolve::resolve_model(&args.model)?;
    eprintln!("saragossa run loading {}", model_dir.display());
    if qwen4::is_model_dir(&model_dir)? {
        qwen4::validate_options(&args, |name| resolved.env_var(name))?;
        #[cfg(gpu_metal)]
        {
            let mut generator = qwen4::Qwen4Repl::load(&model_dir, &args)?;
            return run_session(prompt.as_deref(), &mut reader, &mut writer, &mut generator);
        }
        #[cfg(not(gpu_metal))]
        return Err(
            saragossa::InferError::UnsupportedQwen4Option("Metal backend unavailable").into(),
        );
    }
    if args.max_tokens == 0 {
        return Err(cli_error("--max-tokens must be > 0"));
    }
    if args.timings || !args.stops.is_empty() {
        return Err(cli_error(
            "run --timings and --stop require Qwen4 Flash-Next",
        ));
    }
    if let Some(option) = args.unsupported_option {
        return Err(cli_error(format!("unsupported run option: {option}")));
    }
    if saragossa::olala_chat::is_olala_model_dir(&model_dir) {
        crate::serve::mtp::require_olala_ar()?;
        #[cfg(gpu_metal)]
        {
            let mut generator = olala::OlalaRepl::load(&model_dir, &args)?;
            return run_session(prompt.as_deref(), &mut reader, &mut writer, &mut generator);
        }
        #[cfg(not(gpu_metal))]
        return Err(cli_error("olala : backend Metal requis"));
    }
    let mut generator = ReplModel::load(&model_dir, &args)?;
    run_session(prompt.as_deref(), &mut reader, &mut writer, &mut generator)
}

fn read_prompt(value: &str, reader: &mut impl Read) -> CliResult<String> {
    if value != "-" {
        return Ok(value.to_string());
    }
    let mut prompt = String::new();
    reader.read_to_string(&mut prompt)?;
    Ok(prompt)
}

fn run_session(
    prompt: Option<&str>,
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    generator: &mut impl ChatTurnGenerator,
) -> CliResult<()> {
    if let Some(prompt) = prompt {
        let history = [ChatTemplateMessage::new("user", prompt)];
        generator.generate_turn(&history, writer)?;
        writer.flush()?;
        Ok(())
    } else {
        run_repl_once(reader, writer, generator)
    }
}

/// Runs the actual one-shot path with an in-memory writer for serve parity tests.
#[cfg(all(test, gpu_metal, feature = "serve"))]
pub(crate) fn qwen4_completion_for_test(
    directory: &Path,
    prompt: &str,
    max_tokens: usize,
) -> CliResult<String> {
    let args = RunArgs::parse([
        directory.to_string_lossy().into_owned(),
        "--backend".into(),
        "metal".into(),
        "--max-tokens".into(),
        max_tokens.to_string(),
        "--temperature".into(),
        "0".into(),
    ])?
    .ok_or_else(|| cli_error("missing Qwen4 test arguments"))?;
    let mut generator = qwen4::Qwen4Repl::load(directory, &args)?;
    let mut output = Vec::new();
    run_session(
        Some(prompt),
        &mut io::Cursor::new(Vec::new()),
        &mut output,
        &mut generator,
    )?;
    Ok(String::from_utf8(output)?)
}

/// Olala REPL: resident Metal session, only the `final` channel is displayed
/// and kept in the history.
#[cfg(gpu_metal)]
mod olala {
    use std::io::Write;
    use std::path::Path;

    use saragossa::{ChatTemplateMessage, GenerationOptions};

    use super::{ChatTurnGenerator, RunArgs};
    use crate::{cli_error, CliResult, RuntimeKind};

    pub(super) struct OlalaRepl {
        chat: saragossa::olala_chat::OlalaChat,
        max_tokens: usize,
        options: GenerationOptions,
    }

    impl OlalaRepl {
        pub(super) fn load(model_dir: &Path, args: &RunArgs) -> CliResult<Self> {
            if args.backend != RuntimeKind::Metal {
                return Err(cli_error("olala : backend Metal requis"));
            }
            Ok(Self {
                chat: saragossa::olala_chat::OlalaChat::load(
                    model_dir,
                    saragossa::memory_guard::process_memory_guard(),
                )?,
                max_tokens: args.max_tokens,
                options: GenerationOptions {
                    stop_token_ids: Vec::new(),
                    stop_sequences: Vec::new(),
                    temperature: args.temperature,
                    top_p: args.top_p.unwrap_or(1.0),
                    top_k: args.top_k.unwrap_or(0),
                    seed: args.seed,
                    token_constraint: None,
                },
            })
        }
    }

    impl ChatTurnGenerator for OlalaRepl {
        fn generate_turn(
            &mut self,
            history: &[ChatTemplateMessage],
            writer: &mut dyn Write,
        ) -> CliResult<String> {
            use saragossa::olala_chat::{OlalaChannel, OlalaChannels};
            let prompt = self.chat.encode_chat(history, &[], None)?;
            let mut channels = OlalaChannels::default();
            let mut answer = String::new();
            let mut failure = None;
            let mut show = |parts: Vec<(OlalaChannel, String)>, answer: &mut String| {
                for (channel, text) in parts {
                    if channel == OlalaChannel::Final {
                        answer.push_str(&text);
                        writer.write_all(text.as_bytes())?;
                        writer.flush()?;
                    }
                }
                std::io::Result::Ok(())
            };
            self.chat
                .generate(&prompt, self.max_tokens, &self.options, |delta| match show(
                    channels.push(delta),
                    &mut answer,
                ) {
                    Ok(()) => true,
                    Err(error) => {
                        failure = Some(error);
                        false
                    }
                })?;
            if let Some(error) = failure {
                return Err(Box::new(error));
            }
            show(channels.finish(), &mut answer)?;
            Ok(answer.trim().to_string())
        }
    }
}

fn print_run_help() {
    println!(
        "Usage: saragossa run <path|org/repo> [--prompt TEXT|-] [--backend cpu|metal] [--max-tokens N] [--stop TEXT]... [--timings] [--temperature T] [--top-k N] [--top-p P] [--seed N] [--max-tok-s R] [--gpu-share 10-100] [--power default|quiet|auto|guarded] [--power-temp-c C] [--power-watts W] [--profile NAME|FILE] [--set section.key=value]...\n\n\
         --prompt generates one response, writes only generated text to stdout, and exits.\n\
         --prompt - reads all of stdin. Errors go to stderr with a non-zero exit status.\n\
         Without --prompt, opens the REPL; Ctrl-D quits.\n\
         Use saragossa pull <org/repo> to download without loading.\n\
         Paths starting with ./, ../, / or ~ must exist; ~/ expands HOME.\n\
         Profiles: exact, fast, low-mem, throughput or a TOML file; --config is an alias.\n\
         Speculation: --speculation off|auto|mtp|dflash, --draft-model PATH, --mtp-sidecar PATH (equivalent to --set speculation.*). Qwen4 DFlash requires --draft-model PATH and temperature 0. --timings reports the Qwen4 decode path on stderr.\n\
         SARAGOSSA_CONFIG supplies the default profile. Default max generated tokens: 512.\n\
         HF_TOKEN or HUGGING_FACE_HUB_TOKEN is required for gated models."
    );
}

#[derive(Debug)]
struct RunArgs {
    model: String,
    prompt: Option<String>,
    backend: RuntimeKind,
    max_tokens: usize,
    timings: bool,
    stops: Vec<String>,
    temperature: f32,
    top_p: Option<f32>,
    top_k: Option<usize>,
    seed: u64,
    max_tok_s: Option<f64>,
    gpu_share: Option<u8>,
    power: crate::power_mode::PowerConfig,
    unsupported_option: Option<&'static str>,
}

impl RunArgs {
    #[cfg(test)]
    fn parse(args: impl IntoIterator<Item = String>) -> CliResult<Option<Self>> {
        Self::parse_with(
            &saragossa::runtime_flags::Resolved::resolve(None, &[])?,
            args,
        )
    }

    fn parse_with(
        resolved: &saragossa::runtime_flags::Resolved,
        args: impl IntoIterator<Item = String>,
    ) -> CliResult<Option<Self>> {
        let profile = &resolved.profile;
        let mut model: Option<String> = None;
        let mut prompt = None;
        let mut backend = match profile.engine.backend.as_deref() {
            Some(value) => RuntimeKind::parse(value)?,
            None => RuntimeKind::default_backend(),
        };
        let mut max_tokens = crate::DEFAULT_MAX_TOKENS;
        let mut timings = false;
        let mut stops = Vec::new();
        let mut temperature = 0.0_f32;
        let mut top_p: Option<f32> = None;
        let mut top_k: Option<usize> = None;
        let mut seed = 0_u64;
        let mut unsupported_option = None;
        let mut max_tok_s = resolved
            .env_var("SARAGOSSA_RUST_MAX_TOK_S")
            .and_then(|v| saragossa::parse_max_tok_s(v.trim()).ok())
            .or(profile.serve.max_tok_s);
        // invariant: profile validation bounds the share to 10..=100.
        let mut gpu_share = profile.serve.gpu_share.map(|v| v as u8);
        let mut power = crate::power_mode::PowerConfig::default();
        if let Some(mode) = &profile.serve.power {
            crate::power_mode::apply_flag(&mut power, "--power", mode).map_err(cli_error)?;
        }
        if let Some(temp_c) = profile.serve.power_temp_c {
            power.temp_c = temp_c;
        }
        power.watts = profile.serve.power_watts;
        let mut iter = args.into_iter();

        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--help" | "-h" => return Ok(None),
                "--prompt" => prompt = Some(next_value(&mut iter, "--prompt")?),
                "--backend" | "--runtime" => {
                    backend = RuntimeKind::parse(&next_value(&mut iter, "--backend")?)?;
                }
                "--max-tokens" => {
                    max_tokens = next_value(&mut iter, "--max-tokens")?.parse()?;
                }
                "--timings" => timings = true,
                "--stop" => stops.push(next_value(&mut iter, "--stop")?),
                "--temperature" => {
                    temperature = next_value(&mut iter, "--temperature")?.parse()?;
                }
                "--top-p" => {
                    top_p = Some(next_value(&mut iter, "--top-p")?.parse()?);
                }
                "--top-k" => {
                    top_k = Some(next_value(&mut iter, "--top-k")?.parse()?);
                }
                "--seed" => {
                    seed = next_value(&mut iter, "--seed")?.parse()?;
                }
                "--max-tok-s" => {
                    max_tok_s = Some(
                        saragossa::parse_max_tok_s(&next_value(&mut iter, "--max-tok-s")?)
                            .map_err(cli_error)?,
                    );
                }
                "--gpu-share" => {
                    gpu_share = Some(
                        saragossa::parse_gpu_share(&next_value(&mut iter, "--gpu-share")?)
                            .map_err(cli_error)?,
                    );
                }
                "--power" => {
                    let value = next_value(&mut iter, "--power")?;
                    crate::power_mode::apply_flag(&mut power, "--power", &value)
                        .map_err(cli_error)?;
                }
                "--power-temp-c" => {
                    let value = next_value(&mut iter, "--power-temp-c")?;
                    crate::power_mode::apply_flag(&mut power, "--power-temp-c", &value)
                        .map_err(cli_error)?;
                }
                "--power-watts" => {
                    let value = next_value(&mut iter, "--power-watts")?;
                    crate::power_mode::apply_flag(&mut power, "--power-watts", &value)
                        .map_err(cli_error)?;
                }
                other if other.starts_with('-') => {
                    if let Some((option, takes_value)) = qwen4::unsupported_flag(other) {
                        unsupported_option.get_or_insert(option);
                        if takes_value && !other.contains('=') {
                            next_value(&mut iter, option)?;
                        }
                        continue;
                    }
                    return Err(cli_error(format!("unknown run argument: {other}")));
                }
                other => {
                    if model.replace(other.to_string()).is_some() {
                        return Err(cli_error("saragossa run accepts a single model"));
                    }
                }
            }
        }

        let Some(model) = model else {
            if prompt.is_some() {
                return Err(cli_error("saragossa run --prompt requires a model"));
            }
            return Ok(None);
        };
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(cli_error("--temperature must be a positive float"));
        }
        if let Some(top_p) = top_p {
            if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) || top_p <= 0.0 {
                return Err(cli_error("--top-p must be in ]0, 1]"));
            }
        }
        Ok(Some(Self {
            model,
            prompt,
            backend,
            max_tokens,
            timings,
            stops,
            temperature,
            top_p,
            top_k,
            seed,
            max_tok_s,
            gpu_share,
            power,
            unsupported_option,
        }))
    }
}

pub(super) trait ChatTurnGenerator {
    /// Generates an assistant turn, streaming the deltas into `writer`.
    fn generate_turn(
        &mut self,
        history: &[ChatTemplateMessage],
        writer: &mut dyn Write,
    ) -> CliResult<String>;
}

/// Runs a REPL session on injectable streams.
pub(super) fn run_repl_once<R, W, G>(
    reader: &mut R,
    writer: &mut W,
    generator: &mut G,
) -> CliResult<()>
where
    R: BufRead,
    W: Write,
    G: ChatTurnGenerator,
{
    run_repl_with_errors(reader, writer, &mut io::stderr(), generator)
}

fn run_repl_with_errors(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    errors: &mut impl Write,
    generator: &mut impl ChatTurnGenerator,
) -> CliResult<()> {
    let mut history = Vec::new();
    let mut line = String::new();
    loop {
        writer.write_all(b"> ")?;
        writer.flush()?;
        line.clear();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            return Ok(());
        }
        let user = line.trim_end_matches(['\r', '\n']).to_string();
        if user.trim().is_empty() {
            continue;
        }
        history.push(ChatTemplateMessage::new("user", user));
        let assistant = match generator.generate_turn(&history, writer) {
            Ok(assistant) => assistant,
            Err(error) => {
                // A recoverable error on a turn must not bring down the
                // session: print it and remove the user message left
                // unanswered (otherwise the history would carry an unpaired turn).
                history.pop();
                writeln!(errors, "\nerror: {error}")?;
                errors.flush()?;
                continue;
            }
        };
        writer.write_all(b"\n")?;
        writer.flush()?;
        history.push(ChatTemplateMessage::new("assistant", assistant));
    }
}

struct ReplModel {
    assets: ModelAssets,
    decoder: saragossa::CausalDecoder,
    max_tokens: usize,
    options: GenerationOptions,
    mtp_active: bool,
}

impl ReplModel {
    fn load(model_dir: &Path, args: &RunArgs) -> CliResult<Self> {
        let preset = saragossa::runtime_preset_for_model_dir(model_dir);
        let assets = ModelAssets::load_local(model_dir)?;
        let mut decoder = load_decoder_with_runtime(&assets, args.backend)?;
        let mtp_active = args.temperature.abs() <= f32::EPSILON
            && crate::serve::mtp::active_for(&assets, args.backend);
        crate::serve::mtp::require_dflash_path(mtp_active)?;
        if mtp_active && assets.mtp.path.is_some() {
            decoder = decoder.with_mtp_weights(&assets.mtp)?;
        }
        #[cfg(all(gpu_metal, feature = "devtools"))]
        if mtp_active {
            decoder = decoder.with_dflash_draft_auto(&assets)?;
        }
        #[cfg(gpu_metal)]
        if args.backend == RuntimeKind::Metal {
            let prompt = assets.encode_prompt_with_special("warmup")?;
            let prompt = prompt
                .into_iter()
                .map(|id| {
                    usize::try_from(id)
                        .map_err(|_| cli_error(format!("warmup token out of range: {id}")))
                })
                .collect::<CliResult<Vec<_>>>()?;
            if !prompt.is_empty() {
                let _ = decoder.warmup_and_release_cpu_weights(&prompt)?;
            }
        }
        let top_p = args.top_p.unwrap_or_else(|| {
            if args.temperature > f32::EPSILON {
                preset.map(|preset| preset.sampling_top_p).unwrap_or(1.0)
            } else {
                1.0
            }
        });
        let top_k = args.top_k.unwrap_or_else(|| {
            if args.temperature > f32::EPSILON {
                preset.map(|preset| preset.sampling_top_k).unwrap_or(0)
            } else {
                0
            }
        });
        let options = GenerationOptions {
            stop_token_ids: assets.stop_token_ids(),
            stop_sequences: Vec::new(),
            temperature: args.temperature,
            top_p,
            top_k,
            seed: args.seed,
            token_constraint: None,
        };
        Ok(Self {
            assets,
            decoder,
            max_tokens: args.max_tokens,
            options,
            mtp_active,
        })
    }
}

impl ChatTurnGenerator for ReplModel {
    fn generate_turn(
        &mut self,
        history: &[ChatTemplateMessage],
        writer: &mut dyn Write,
    ) -> CliResult<String> {
        let prompt_ids = encode_chat_prompt(&self.assets, history)?;
        if prompt_ids.is_empty() {
            return Err(cli_error("empty prompt token"));
        }
        let stop_texts = Vec::new();
        let mut detokenizer =
            StreamingTextDetokenizer::new(&self.assets, &stop_texts, self.max_tokens);
        let mut stream_error = None;
        let on_token = |token| {
            if stream_error.is_some() {
                return false;
            }
            let result = detokenizer.push_token(token, &mut |event| {
                if let CompletionStreamEvent::Delta(delta) = event {
                    writer
                        .write_all(delta.as_bytes())
                        .map_err(|source| ServeError::io("writing stdout", source))?;
                    writer
                        .flush()
                        .map_err(|source| ServeError::io("flush stdout", source))?;
                }
                Ok(())
            });
            match result {
                Ok(()) => true,
                Err(error) => {
                    stream_error = Some(error);
                    false
                }
            }
        };
        // The REPL enables MTP only in greedy (see `load`): no sampled mode.
        let tokens = if self.mtp_active && crate::serve::mtp::supports_options(&self.options, false)
        {
            self.decoder
                .generate_greedy_mtp_routed(
                    &prompt_ids,
                    self.max_tokens,
                    &self.options,
                    crate::serve::mtp::max_draft_tokens(),
                    saragossa::spec_route::allows_dflash(
                        history.iter().map(|message| {
                            (
                                message.role.as_str(),
                                message.content.as_deref().unwrap_or(""),
                            )
                        }),
                        false,
                    ),
                    on_token,
                )?
                .tokens
        } else {
            // Prefill through the prefix cache: each turn extends the previous
            // turn's prompt, which is therefore not recomputed (and the
            // generation reserve is passed to prefill so the arena adopts it).
            self.decoder
                .generate_greedy_streaming_with_options(
                    &prompt_ids,
                    self.max_tokens,
                    &self.options,
                    on_token,
                )?
                .tokens
        };
        if let Some(error) = stream_error {
            return Err(Box::new(error));
        }
        let generated = tokens
            .iter()
            .copied()
            .map(|id| {
                u32::try_from(id)
                    .map_err(|_| cli_error(format!("generated token out of range: {id}")))
            })
            .collect::<CliResult<Vec<_>>>()?;
        let decoded = strip_empty_think(self.assets.decode_tokens(&generated, true)?);
        detokenizer.finish(&decoded, &mut |event| {
            if let CompletionStreamEvent::Delta(delta) = event {
                writer
                    .write_all(delta.as_bytes())
                    .map_err(|source| ServeError::io("writing stdout", source))?;
            }
            Ok(())
        })?;
        writer.flush()?;
        Ok(decoded)
    }
}

fn encode_chat_prompt(
    assets: &ModelAssets,
    history: &[ChatTemplateMessage],
) -> CliResult<Vec<usize>> {
    let messages = history;
    let rendered = if assets.config.is_flint() {
        render_flint_chat(messages, &[], true)
    } else if assets.config.is_gemma4() {
        render_gemma4_chat(messages, true, false)
    } else if assets.config.is_gemma() {
        render_gemma_chat(messages, true)?
    } else if let Some(rendered) =
        saragossa::chat_template::render_llama_or_mistral_chat(&assets.config, messages)
    {
        rendered?
    } else {
        saragossa::chat_template::render_qwen_chatml_profile(
            messages,
            &[],
            true,
            false,
            if assets.config.model_type.starts_with("qwen") {
                assets.tokenizer.qwen_profile()?
            } else {
                saragossa::chat_template::QwenProfile::Qwen36
            },
        )
    };
    let ids = if assets.config.is_gemma() && !assets.config.is_gemma4() {
        assets.encode_prompt_with_special(&rendered)?
    } else {
        assets.encode_prompt(&rendered)?
    };
    ids.into_iter()
        .map(|id| {
            usize::try_from(id).map_err(|_| cli_error(format!("token id out of range: {id}")))
        })
        .collect()
}

fn strip_empty_think(text: String) -> String {
    text.strip_prefix(saragossa::QWEN_EMPTY_THINK_BLOCK)
        .map_or(text.clone(), ToString::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[derive(Default)]
    struct FakeGenerator {
        prompts: Vec<Vec<ChatTemplateMessage>>,
    }

    impl ChatTurnGenerator for FakeGenerator {
        fn generate_turn(
            &mut self,
            history: &[ChatTemplateMessage],
            writer: &mut dyn Write,
        ) -> CliResult<String> {
            self.prompts.push(history.to_vec());
            let reply = format!("réponse {}", self.prompts.len());
            writer.write_all(reply.as_bytes())?;
            Ok(reply)
        }
    }

    #[test]
    fn repl_keeps_history_between_turns() {
        let input = b"bonjour\nsuite\n";
        let mut reader = Cursor::new(input);
        let mut writer = Vec::new();
        let mut generator = FakeGenerator::default();

        run_repl_once(&mut reader, &mut writer, &mut generator)
            .expect("invariant: valid REPL fake");

        assert_eq!(generator.prompts.len(), 2);
        assert_eq!(generator.prompts[0][0].role, "user");
        assert_eq!(generator.prompts[0][0].content.as_deref(), Some("bonjour"));
        assert_eq!(generator.prompts[1].len(), 3);
        assert_eq!(generator.prompts[1][1].role, "assistant");
        assert_eq!(
            generator.prompts[1][1].content.as_deref(),
            Some("réponse 1")
        );
        assert_eq!(
            String::from_utf8(writer).expect("invariant: UTF-8 output"),
            "> réponse 1\n> réponse 2\n> "
        );
    }

    #[test]
    fn run_args_without_model_requests_help() {
        let args = RunArgs::parse(Vec::<String>::new()).expect("invariant: parse without args");
        assert!(args.is_none());
    }

    #[test]
    fn profile_and_set_supply_defaults_but_dedicated_cli_wins() {
        let resolved = saragossa::runtime_flags::Resolved::resolve(
            Some("fast"),
            &[
                "engine.backend=cpu".into(),
                "serve.max_tok_s=2.5".into(),
                "serve.gpu_share=25".into(),
            ],
        )
        .expect("invariant: valid profile overrides");
        let defaults = RunArgs::parse_with(&resolved, ["local-model".into()])
            .expect("invariant: valid arguments")
            .expect("invariant: model supplied");
        assert_eq!(defaults.backend, RuntimeKind::Cpu);
        assert_eq!(defaults.max_tokens, crate::DEFAULT_MAX_TOKENS);
        assert_eq!(defaults.max_tok_s, Some(2.5));
        assert_eq!(defaults.gpu_share, Some(25));
        let cli = RunArgs::parse_with(
            &resolved,
            [
                "local-model",
                "--backend",
                "metal",
                "--max-tokens",
                "7",
                "--max-tok-s",
                "3.5",
                "--gpu-share",
                "50",
            ]
            .map(String::from),
        )
        .expect("invariant: valid CLI")
        .expect("invariant: model supplied");
        assert_eq!(cli.backend, RuntimeKind::Metal);
        assert_eq!(cli.max_tokens, 7);
        assert_eq!(cli.max_tok_s, Some(3.5));
        assert_eq!(cli.gpu_share, Some(50));
    }

    #[test]
    fn run_args_parse_prompt_and_keep_repl_defaults() -> CliResult<()> {
        for prompt in ["Hello world", "-", ""] {
            let args = RunArgs::parse(["org/repo", "--prompt", prompt].map(String::from))?
                .ok_or_else(|| cli_error("expected run arguments"))?;
            assert_eq!(args.model, "org/repo");
            assert_eq!(args.prompt.as_deref(), Some(prompt));
            assert_eq!(args.max_tokens, 512);
        }
        let args = RunArgs::parse(["org/repo".to_string()])?
            .ok_or_else(|| cli_error("expected run arguments"))?;
        assert!(args.prompt.is_none());
        let args = RunArgs::parse(
            [
                "--prompt",
                "Hello",
                "./model",
                "--max-tokens",
                "64",
                "--backend",
                "cpu",
            ]
            .map(String::from),
        )?
        .ok_or_else(|| cli_error("expected run arguments"))?;
        assert_eq!(args.max_tokens, 64);
        assert_eq!(args.backend, RuntimeKind::Cpu);
        Ok(())
    }

    #[test]
    fn run_args_reject_missing_prompt_or_model() {
        for args in [
            vec!["org/repo", "--prompt"],
            vec!["--prompt", "Hello"],
            vec!["org/repo", "other/model", "--prompt", "Hello"],
        ] {
            assert!(RunArgs::parse(args.into_iter().map(String::from)).is_err());
        }
    }

    #[test]
    fn prompt_reads_stdin_verbatim_only_for_dash() -> CliResult<()> {
        let mut reader = Cursor::new(b"first line\nsecond line\n");
        assert_eq!(read_prompt("literal", &mut reader)?, "literal");
        assert_eq!(reader.position(), 0);
        assert_eq!(read_prompt("-", &mut reader)?, "first line\nsecond line\n");
        assert!(read_prompt("-", &mut Cursor::new([0xff])).is_err());
        Ok(())
    }

    #[test]
    fn one_shot_outputs_only_generated_text() -> CliResult<()> {
        let mut reader = Cursor::new(b"unused\n");
        let mut writer = Vec::new();
        let mut generator = FakeGenerator::default();
        run_session(
            Some("Hello\nworld"),
            &mut reader,
            &mut writer,
            &mut generator,
        )?;
        assert_eq!(String::from_utf8(writer)?, "réponse 1");
        assert_eq!(reader.position(), 0);
        assert_eq!(generator.prompts.len(), 1);
        assert_eq!(generator.prompts[0].len(), 1);
        assert_eq!(
            generator.prompts[0][0].content.as_deref(),
            Some("Hello\nworld")
        );
        Ok(())
    }

    struct FailsOnce {
        failed: bool,
        subsequent: FakeGenerator,
    }

    impl ChatTurnGenerator for FailsOnce {
        fn generate_turn(
            &mut self,
            history: &[ChatTemplateMessage],
            writer: &mut dyn Write,
        ) -> CliResult<String> {
            if !self.failed {
                self.failed = true;
                return Err(cli_error("generation failed"));
            }
            self.subsequent.generate_turn(history, writer)
        }
    }

    #[test]
    fn one_shot_propagates_generation_errors() {
        let mut writer = Vec::new();
        let mut generator = FailsOnce {
            failed: false,
            subsequent: FakeGenerator::default(),
        };
        let result = run_session(
            Some("Hello"),
            &mut Cursor::new(b""),
            &mut writer,
            &mut generator,
        );
        assert!(result.is_err_and(|error| error.to_string() == "generation failed"));
        assert!(writer.is_empty());
    }

    #[test]
    fn one_shot_propagates_stdout_errors() {
        let mut reader = Cursor::new(b"");
        let mut buffer = [];
        let mut writer = Cursor::new(&mut buffer[..]);
        let mut generator = FakeGenerator::default();
        assert!(run_session(Some("Hello"), &mut reader, &mut writer, &mut generator).is_err());
    }

    #[test]
    fn repl_reports_errors_separately_and_recovers() -> CliResult<()> {
        let mut reader = Cursor::new(b"first\nsecond\n");
        let mut writer = Vec::new();
        let mut errors = Vec::new();
        let mut generator = FailsOnce {
            failed: false,
            subsequent: FakeGenerator::default(),
        };
        run_repl_with_errors(&mut reader, &mut writer, &mut errors, &mut generator)?;
        assert_eq!(String::from_utf8(errors)?, "\nerror: generation failed\n");
        assert_eq!(String::from_utf8(writer)?, "> > réponse 1\n> ");
        assert_eq!(generator.subsequent.prompts[0].len(), 1);
        assert_eq!(
            generator.subsequent.prompts[0][0].content.as_deref(),
            Some("second")
        );
        Ok(())
    }
}
