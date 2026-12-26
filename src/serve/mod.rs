//! The `saragossa serve` subcommand.
//! The error, mtp and streaming modules are also shared with the LLM REPL.
//!
//! I/O concurrency only (see `dispatch`): one accept thread and one thread per
//! connection read requests, reject an invalid bearer before reading the body,
//! and serve `/health` and `/v1/models` even during a generation. Inference
//! stays serial on the engine thread, the main thread that owns `ServeState`,
//! except for configured STT and TTS, which each have their own lane (engine
//! thread and queue). A client that leaves while waiting in the queue is only
//! detected when the response is written. A panic in a connection thread costs
//! only that connection and no longer takes the process down; an engine panic
//! still does.
//!
//! Opt-in parallel engines (`--engines N`, `SARAGOSSA_SERVE_ENGINES`): N engine
//! threads drain the same queue, each with its own `ServeState` (KV, isolated
//! Metal scratch, block prefix cache), on a single copy of the LLM, Whisper,
//! TTS, diarization and embedding weights (see `shared`); the memory guard is
//! common. From N > 1: the decoder's internal prefix cache (MTP, DFlash) and
//! the TTS prefill memo, both carried by the shared weights, are disabled,
//! as are batches. The optional SSD store has a single writer. A request
//! panic stops the process, since the shared state is no longer safe. Known
//! limits: the Metal command queue of a model (prefill, Whisper, diarization,
//! TTS codec) is shared, so the first-audio latency grows roughly linearly with
//! N; streamed STT chunks are serialized across engines, in arrival order; a
//! load holds the registry lock; a weight derivative may be built twice on the
//! first concurrent call. Measurements: `docs/perf/serve-multi-moteur.md`.
//!
//! Opt-in batches (`SARAGOSSA_SERVE_BATCH=1` with
//! `SARAGOSSA_RUST_LIGHTBATCH_MULTI=1`): when the engine picks up a streamed
//! greedy chat request for an eligible dense model, it joins the eligible
//! requests for the same model already queued (`SARAGOSSA_SERVE_MAX_STREAMS`,
//! 8) and decodes them together with the dense multi-stream step. A batch of
//! one request keeps the solo path (MTP, block prefix cache).
//!
//! Caps, each answering 503 immediately once reached:
//! - `SARAGOSSA_SERVE_MAX_CONNECTIONS` (64): connections being read;
//! - `SARAGOSSA_SERVE_QUEUE` (32): requests waiting for the engine, channel
//!   queue and local batch queue combined;
//! - `SARAGOSSA_SERVE_MAX_INFLIGHT_BYTES` (256 MiB): body bytes read or
//!   queued.
//!
//! SIGHUP re-reads the profile (`--profile`/`--config`, `--set` included)
//! and the `--models-file` registry, even under `nohup`. Without either
//! source it drains connections and exits unless the launcher ignored it.
//! A reload applies only `serve.read_timeout_secs`, `serve.max_tokens_cap`,
//! `serve.max_tok_s`, `serve.gpu_share`, `serve.idle_unload_secs` and the
//! `[[models]]` list. Any other change or an unreadable model path blocks
//! the whole reload (see `reload`). `--auto-yield` (opt-in, macOS) lowers `gpu_share`
//! while the user is working on the Mac (see `auto_yield`). `--background-model
//! ID` (opt-in) throttles that model's requests during real-time work (see
//! `priority`).
//!
//! SIGUSR2 relays without downtime to the binary at the same path (or
//! `--upgrade-binary PATH`): the child inherits the listening socket, then the
//! old process drains its connections and exits (see `relay`). With an SSD
//! prefix cache, SIGUSR2 is refused and the current process keeps serving.
//!
//! Outside duplex denoising (`enhance`), the parser accepts `Content-Length`
//! bodies. `Transfer-Encoding` alone answers 501; with `Content-Length`, or a
//! repeated or non-numeric `Content-Length`, the ambiguous framing answers 400.

macro_rules! serve_log {
    ($($arg:tt)*) => {
        stderrln!($($arg)*)
    };
}

#[cfg(feature = "serve")]
mod admin;
#[cfg(all(feature = "serve", any(target_vendor = "apple", target_os = "linux")))]
pub(crate) mod admin_peer;
#[cfg(feature = "serve")]
pub(crate) mod admin_protocol;
#[cfg(feature = "serve")]
mod anthropic;
#[cfg(feature = "serve")]
mod args;
#[cfg(any(
    feature = "stt",
    feature = "tts",
    feature = "diar",
    feature = "denoise"
))]
#[cfg(feature = "serve")]
mod audio;
#[cfg(feature = "serve")]
mod auto_yield;
#[cfg(feature = "serve")]
mod cache;
#[cfg(feature = "serve")]
mod cancel;
#[cfg(feature = "serve")]
mod completions;
#[cfg(all(feature = "serve", feature = "decision"))]
mod decision;
#[cfg(feature = "serve")]
mod dispatch;
#[cfg(feature = "serve")]
mod duty;
#[cfg(feature = "embed")]
#[cfg(feature = "serve")]
mod embeddings;
#[cfg(all(feature = "serve", feature = "denoise"))]
mod enhance;
#[cfg(all(feature = "serve", feature = "denoise"))]
mod enhance_body;
pub(crate) mod error;
#[cfg(feature = "serve")]
mod flint_output;
#[cfg(feature = "serve")]
mod http;
#[cfg(feature = "serve")]
mod model_selection;
pub(crate) mod mtp;
#[cfg(feature = "serve")]
mod priority;
#[cfg(feature = "serve")]
mod protocol;
#[cfg(feature = "serve")]
mod qwen4;
#[cfg(all(feature = "ws", feature = "stt", feature = "tts"))]
mod realtime;
#[cfg(all(feature = "serve", unix))]
mod relay;
#[cfg(feature = "serve")]
mod reload;
#[cfg(feature = "serve")]
mod responses;
#[cfg(feature = "serve")]
mod shared;
#[cfg(feature = "serve")]
mod state;
#[cfg(feature = "serve")]
mod status;
pub(crate) mod streaming;
#[cfg(feature = "stt")]
#[cfg(feature = "serve")]
mod stt;
#[cfg(feature = "serve")]
mod tool_output;
#[cfg(feature = "serve")]
mod warmup;

#[cfg(feature = "serve")]
use std::error::Error;

#[cfg(feature = "serve")]
use args::ServeArgs;

#[cfg(feature = "serve")]
use super::CliResult;

#[cfg(feature = "serve")]
/// Extracts `--profile`/`--config` (otherwise `SARAGOSSA_CONFIG`) and the repeatable `--set`.
fn take_config_args(
    args: Vec<String>,
) -> error::ServeResult<(Option<String>, Vec<String>, Vec<String>)> {
    let mut rest = Vec::with_capacity(args.len());
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let missing = || error::ServeError::args(format!("{arg} expects a value"));
        match arg.as_str() {
            // NOTE: a value in argv is visible to `ps`; it therefore goes through
            // the environment, which the SIGUSR2 relay passes on to the child.
            "--api-key" | "--bearer-token" => {
                let key = iter.next().ok_or_else(missing)?;
                serve_log!(
                    "saragossa serve: --api-key is deprecated (visible in `ps`), use SARAGOSSA_API_KEY"
                );
                // NOTE: `set_var` is only sound because this code runs at startup,
                // before any thread; the key then flows to all child processes.
                std::env::set_var("SARAGOSSA_API_KEY", key);
            }
            _ => rest.push(arg),
        }
    }
    let parsed = crate::profile_args::ProfileArgs::take(rest)
        .map_err(|e| error::ServeError::args(e.to_string()))?;
    Ok((parsed.source, parsed.sets, parsed.rest))
}

/// Runs the local OpenAI-compatible server.
#[cfg(feature = "serve")]
pub(super) fn run(args: impl IntoIterator<Item = String>) -> CliResult<()> {
    #[cfg(feature = "devtools")]
    saragossa::runtime_flags::disable_dev_layer_limit();
    let raw_args = args.into_iter().collect::<Vec<_>>();
    if raw_args
        .iter()
        .any(|arg| matches!(arg.as_str(), "--help" | "-h"))
    {
        println!("{}", args::help_text());
        return Ok(());
    }
    let (config_path, sets, mut raw_args) = take_config_args(raw_args).map_err(boxed_error)?;
    let resolved = saragossa::runtime_flags::Resolved::resolve(config_path.as_deref(), &sets)?;
    resolved.install();
    saragossa::initialize_kernel_environment();
    let profile = resolved.profile.clone();
    #[cfg(unix)]
    relay::configure(&mut raw_args, &profile.serve).map_err(boxed_error)?;
    let mut args = ServeArgs::parse_with(&profile, raw_args.clone()).map_err(boxed_error)?;
    let admin_profile = (args.admin || args.admin_socket.is_some())
        .then(|| admin::profile_name(config_path.as_deref()));
    reload::watch(config_path, args.models_file, sets, raw_args, profile);
    let shared = shared::EngineShared {
        responses: std::sync::Arc::new(responses::store::ResponseStore::new(
            args.responses_store_mib << 20,
        )),
        ..Default::default()
    };
    if let Some(root) = &args.prefix_ssd.directory {
        saragossa::decoder::configure_serve_prefix_disk_cache(
            root,
            args.prefix_ssd.bytes()?,
            args.prefix_ssd.priority_tokens,
            (args.engines > 1).then(|| shared.weights.memory_guard.clone()),
            args.prefix_ssd_namespace,
        )?;
    }
    model_selection::select_if_missing(&mut args).map_err(boxed_error)?;
    model_selection::resolve_models(&mut args).map_err(boxed_error)?;
    qwen4::validate_engines(&args.models, args.engines).map_err(boxed_error)?;
    qwen4::validate_token_rate(&args.models, args.max_tok_s).map_err(boxed_error)?;
    qwen4::validate_speculation(&args.models, saragossa::runtime_flags::env_var)
        .map_err(boxed_error)?;
    if let Some(rate) = args.max_tok_s {
        saragossa::set_decode_max_tokens_per_s(Some(rate));
    }
    if let Some(share) = args.gpu_share {
        auto_yield::set_configured(share);
    }
    if let Some(config) = args.auto_yield {
        auto_yield::spawn(config);
    }
    if let Some(id) = args
        .background_models
        .iter()
        .find(|id| !args.models.iter().any(|model| &model.id == *id))
    {
        return Err(boxed_error(error::ServeError::args(format!(
            "--background-model {id}: model not registered"
        ))));
    }
    priority::configure(args.background_models.clone(), args.background_share);
    crate::power_mode::spawn(args.power);
    reload::set_launch_models(&args.models);
    reload::set_idle_unload_secs(args.idle_unload_secs);
    saragossa::force_resident_full_linear_decode();
    if args.engines > 1 {
        saragossa::runtime_flags::disable_shared_model_caches();
        serve_log!(
            "saragossa serve engines={}: decoder prefix cache and TTS prefill memo disabled (shared across engines)",
            args.engines
        );
    }
    let mut state = state::ServeState::with_shared(&args, shared.clone());
    // NOTE: in sequential relay, the engine preloads after the parent exits.
    #[cfg(unix)]
    let deferred = relay::defer_preload(args.preload);
    #[cfg(not(unix))]
    let deferred = false;
    if args.preload && !deferred {
        state.preload().map_err(boxed_error)?;
    }
    if let Some(addr) = args.tcp_addr() {
        if args.tcp_exposed() {
            serve_log!(
                "saragossa serve: listening on the network at {addr} over plain HTTP (bearer required); \
                 expose it through an HTTPS proxy (tailscale serve, Caddy)"
            );
        }
        let api_key = args
            .api_key
            .as_deref()
            .ok_or_else(|| error::ServeError::args("TCP requires a bearer token"))
            .map_err(boxed_error)?;
        http::serve_tcp(
            &addr,
            api_key,
            &mut state,
            args.read_timeout,
            args.admin_socket.as_deref().zip(admin_profile),
        )
        .map_err(boxed_error)
    } else {
        http::serve_unix(&args.socket, &mut state, args.read_timeout, admin_profile)
            .map_err(boxed_error)
    }
}

#[cfg(feature = "serve")]
fn boxed_error<E>(error: E) -> Box<dyn Error>
where
    E: Error + 'static,
{
    Box::new(error)
}
