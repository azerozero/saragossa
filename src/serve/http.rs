//! Minimal local HTTP server for the OpenAI-compatible API.

#[cfg(unix)]
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::str;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};

use serde::Serialize;

use super::anthropic::{
    anthropic_chat, handle_anthropic_messages, send_anthropic_error, AnthropicSse,
};
#[cfg(feature = "diar")]
use super::audio::handle_diarization;
#[cfg(feature = "tts")]
use super::audio::handle_speech;
#[cfg(feature = "decision")]
use super::decision::{handle_decide, handle_systemone};
use super::dispatch::{self, Front};
#[cfg(feature = "embed")]
use super::embeddings::handle_embeddings;
use super::error::{ServeError, ServeResult};
use super::flint_output::FlintEvent;
use super::protocol::{
    created_now, json_bytes, sse_done, sse_event, AssistantMessage, ChatCompletionChunk,
    ChatCompletionRequest, ChatCompletionResponse, HealthResponse, LogprobEntry, ModelInfo,
    ModelsResponse, ResponseFormatMode, StreamErrorEvent,
};
use super::state::{ServeState, ServedCompletion};
use super::streaming::{CompletionSink, CompletionStreamEvent};
#[cfg(feature = "stt")]
use super::stt::{
    handle_transcription, handle_transcription_stream, handle_translation, StreamChunkHeaders,
    STT_FINAL_HEADER, STT_LANGUAGE_HEADER, STT_SESSION_HEADER,
};
use super::tool_output::ToolOutputParser;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const SESSION_HEADER: &str = "x-saragossa-session";
const RETRY_AFTER_SECONDS: u64 = 30;

type ParsedHeaders = (String, String, Vec<(String, String)>);

/// Sert en HTTP TCP local.
pub(super) fn serve_tcp(
    addr: &str,
    api_key: &str,
    state: &mut ServeState,
    read_timeout: Duration,
    admin: Option<(&Path, &'static str)>,
) -> ServeResult<()> {
    #[cfg(unix)]
    let listener = match super::relay::inherited()? {
        Some(fd) => adopt_tcp(TcpListener::from(fd), addr)?,
        None => bind_tcp(addr)?,
    };
    #[cfg(not(unix))]
    let listener = bind_tcp(addr)?;
    let bound = listener
        .local_addr()
        .map_err(|e| ServeError::io("TCP listener address", e))?;
    state.status().set_listen(bound.to_string());
    serve_log!("saragossa serve TCP listening on http://{bound}/v1");
    serve_log!("saragossa serve TCP bearer auth enabled");
    let front = Front::new(Some(api_key.to_string()), state.model_ids());
    #[cfg(unix)]
    if let Some((path, profile)) = admin {
        let mut local = Front::new(None, Vec::new());
        local.admin_profile = Some(profile);
        local.status = state.status();
        local.waiting = front.waiting.clone();
        let inherited = super::relay::inherited_named("admin", libc::SOCK_STREAM)?;
        super::admin::listen(unix_listener(path, inherited)?, local)?;
    }
    #[cfg(not(unix))]
    let _ = admin;
    dispatch::serve(state, front, read_timeout, move |dispatcher| {
        // NOTE: without TCP_NODELAY, Nagle and the delayed ACK batch the small
        // SSE events of a stream; a failure to set the option leaves the default.
        let nodelay = |stream: std::io::Result<TcpStream>| {
            stream.inspect(|stream| {
                let _ = stream.set_nodelay(true);
            })
        };
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let fd = listener.as_raw_fd();
            super::relay::watch(fd);
            super::relay::ready()?;
            listener
                .set_nonblocking(true)
                .map_err(|e| ServeError::io("listener TCP non bloquant", e))?;
            // NOTE: macOS passes O_NONBLOCK from the listener to the accepted socket.
            let incoming = super::relay::incoming(fd, || {
                let (stream, _) = listener.accept()?;
                stream.set_nonblocking(false).map(|()| stream)
            });
            dispatcher.accept_all(incoming.map(nodelay), "accept TCP")
        }
        #[cfg(not(unix))]
        dispatcher.accept_all(listener.incoming().map(nodelay), "accept TCP")
    })
}

fn bind_tcp(addr: &str) -> ServeResult<TcpListener> {
    TcpListener::bind(addr).map_err(|e| ServeError::io(format!("bind TCP {addr}"), e))
}

/// Rejects an inherited socket that does not listen on the requested address.
#[cfg(unix)]
fn adopt_tcp(listener: TcpListener, addr: &str) -> ServeResult<TcpListener> {
    use std::net::ToSocketAddrs;
    let local = listener
        .local_addr()
        .map_err(|e| ServeError::io("inherited socket address", e))?;
    let wanted = addr
        .to_socket_addrs()
        .map_err(|e| ServeError::io(format!("resolving {addr}"), e))?;
    let mut wanted = wanted;
    // Port zero asks the kernel to choose a port on the first bind only.
    if wanted.any(|candidate| {
        candidate == local || (candidate.port() == 0 && candidate.ip() == local.ip())
    }) {
        Ok(listener)
    } else {
        Err(ServeError::args(format!(
            "inherited socket on {local}, expected on {addr}"
        )))
    }
}

/// Both the main and the admin listener accept requests without a bearer token.
#[cfg(unix)]
fn unix_listener(
    path: &Path,
    inherited: Option<std::os::fd::OwnedFd>,
) -> ServeResult<UnixListener> {
    if let Some(fd) = inherited {
        return adopt_unix(UnixListener::from(fd), path);
    }
    prepare_socket_path(path)?;
    bind_unix(path).map_err(|e| ServeError::io(format!("bind socket {}", path.display()), e))
}

/// Check the socket path as well as the address. Unix clients need no bearer
/// token, and the descriptor's mode need not match the filesystem entry.
#[cfg(unix)]
fn adopt_unix(listener: UnixListener, path: &Path) -> ServeResult<UnixListener> {
    let local = listener
        .local_addr()
        .map_err(|e| ServeError::io("inherited socket address", e))?;
    if local.as_pathname() != Some(path) {
        return Err(ServeError::args(format!(
            "inherited socket on {local:?}, expected on {}",
            path.display()
        )));
    }
    let metadata = fs::symlink_metadata(path)
        .map_err(|e| ServeError::io(format!("stat inherited socket {}", path.display()), e))?;
    if !metadata.file_type().is_socket() {
        return Err(ServeError::args(format!(
            "inherited path {} is not a socket",
            path.display()
        )));
    }
    let mode = metadata.permissions().mode() & 0o777;
    if mode != 0o600 {
        return Err(ServeError::args(format!(
            "inherited socket {} has mode {mode:04o}, expected 0600",
            path.display()
        )));
    }
    Ok(listener)
}

/// Serves HTTP on a Unix socket with owner-only permissions.
#[cfg(unix)]
pub(super) fn serve_unix(
    path: &Path,
    state: &mut ServeState,
    read_timeout: Duration,
    admin_profile: Option<&'static str>,
) -> ServeResult<()> {
    let listener = unix_listener(path, super::relay::inherited()?)?;
    state.status().set_listen(path.display().to_string());
    serve_log!(
        "saragossa serve Unix socket listening on {} (0600)",
        path.display()
    );
    let mut front = Front::new(None, state.model_ids());
    front.admin_profile = admin_profile;
    dispatch::serve(state, front, read_timeout, move |dispatcher| {
        use std::os::fd::AsRawFd;
        let fd = listener.as_raw_fd();
        super::relay::watch(fd);
        super::relay::ready()?;
        listener
            .set_nonblocking(true)
            .map_err(|e| ServeError::io("listener Unix non bloquant", e))?;
        // NOTE: macOS passes O_NONBLOCK from the listener to the accepted socket.
        let incoming = super::relay::incoming(fd, || {
            let (stream, _) = listener.accept()?;
            stream.set_nonblocking(false).map(|()| stream)
        });
        dispatcher.accept_all(incoming, "accept socket Unix")
    })
}

/// Echec explicite hors Unix.
#[cfg(not(unix))]
pub(super) fn serve_unix(
    _path: &Path,
    _state: &mut ServeState,
    _read_timeout: Duration,
    _admin_profile: Option<&'static str>,
) -> ServeResult<()> {
    Err(ServeError::args(
        "Unix socket transport unavailable; use --port and --api-key for TCP",
    ))
}

pub(super) fn configure_tcp_stream(stream: &TcpStream, read_timeout: Duration) -> ServeResult<()> {
    stream
        .set_read_timeout(Some(read_timeout))
        .map_err(|e| ServeError::io("set read timeout TCP", e))?;
    stream
        .set_write_timeout(Some(read_timeout))
        .map_err(|e| ServeError::io("set write timeout TCP", e))
}

#[cfg(unix)]
pub(super) fn configure_unix_stream(
    stream: &UnixStream,
    read_timeout: Duration,
) -> ServeResult<()> {
    stream
        .set_read_timeout(Some(read_timeout))
        .map_err(|e| ServeError::io("set read timeout socket Unix", e))?;
    stream
        .set_write_timeout(Some(read_timeout))
        .map_err(|e| ServeError::io("set write timeout socket Unix", e))
}

#[cfg(unix)]
#[allow(unsafe_code, reason = "std has no wrapper for the process umask")]
fn replace_umask(mask: libc::mode_t) -> libc::mode_t {
    // SAFETY: umask takes and returns a mode by value and retains no references.
    unsafe { libc::umask(mask) }
}

/// Create the socket as 0600. A chmod after bind would leave a window for
/// other users to connect before the unauthenticated listener is restricted.
#[cfg(unix)]
fn bind_unix(path: &Path) -> std::io::Result<UnixListener> {
    struct RestoreUmask(libc::mode_t);
    impl Drop for RestoreUmask {
        fn drop(&mut self) {
            replace_umask(self.0);
        }
    }

    // The mask is process-wide. Background threads already running at this
    // point create no files before dispatch. Restore it even if bind fails.
    let _restore = RestoreUmask(replace_umask(0o177));
    UnixListener::bind(path)
}

#[cfg(unix)]
fn prepare_socket_path(path: &Path) -> ServeResult<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_socket() => {
            // A second launcher must never unlink a live server or a replacement socket.
            if let Err(error) = UnixStream::connect(path) {
                if error.kind() == std::io::ErrorKind::ConnectionRefused
                    && fs::symlink_metadata(path)
                        .is_ok_and(|now| now.dev() == metadata.dev() && now.ino() == metadata.ino())
                {
                    return fs::remove_file(path).map_err(|e| {
                        ServeError::io(format!("remove stale socket {}", path.display()), e)
                    });
                }
            }
            Err(ServeError::args(format!(
                "socket {} is in use",
                path.display()
            )))
        }
        Ok(_) => Err(ServeError::args(format!(
            "{} already exists and is not a socket",
            path.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(ServeError::io(
            format!("stat socket {}", path.display()),
            error,
        )),
    }
}

/// Reads with `read`; an unreadable request gets its error reply here.
pub(super) fn read_or_reject<S: Read + Write, T>(
    stream: &mut S,
    read: impl FnOnce(&mut S) -> ServeResult<T>,
) -> ServeResult<T> {
    read(stream).inspect_err(|error| {
        let _ = send_failure(stream, error, false);
    })
}

fn is_anthropic_route(path: &str) -> bool {
    matches!(path, "/v1/messages" | "/v1/messages/count_tokens")
}

/// Error in the format of the route: Anthropic for `/v1/messages`, like the
/// other errors of this route.
pub(super) fn send_route_error<S: Write>(
    stream: &mut S,
    request: &HttpRequest,
    status: u16,
    message: &str,
) -> ServeResult<()> {
    if is_anthropic_route(request.route()) {
        send_anthropic_error(stream, status, message)
    } else {
        send_error(stream, status, message)
    }
}

/// Tries to send an error reply before propagating the failure.
pub(super) fn reply_on_error<S: Write>(stream: &mut S, result: ServeResult<()>) -> ServeResult<()> {
    result.inspect_err(|error| {
        let _ = send_failure(stream, error, false);
    })
}

/// Routes independent of `ServeState`, served by the connection thread
/// even during a generation: probes, status, bearer and the model list. `None`
/// leaves the request to the engine thread.
pub(super) fn route_front<S: Write>(
    stream: &mut S,
    front: &Front,
    request: &HttpRequest,
) -> Option<ServeResult<()>> {
    let path = request.route();
    if request.method == "GET" && path == "/health" {
        return Some(send_json(stream, 200, &HealthResponse::ok(), Vec::new()));
    }
    if request.method == "GET" && path == "/ready" {
        let (status, body) = match front.status.not_ready_reason() {
            Some(reason) => (
                503,
                serde_json::json!({"status": "not_ready", "reason": reason}),
            ),
            None => (200, serde_json::json!({"status": "ready"})),
        };
        return Some(send_json(
            stream,
            status,
            &body,
            vec![("Cache-Control", "no-store".into())],
        ));
    }
    if let Some(expected) = front.api_key.as_deref() {
        if !is_authorized(request, expected) {
            if is_anthropic_route(path) {
                return Some(send_anthropic_error(
                    stream,
                    401,
                    "bearer authentication required",
                ));
            }
            return Some(send_error(stream, 401, "bearer authentication required"));
        }
    }
    if request.method == "GET" && path == "/v1/status" {
        let mut status = front.status.snapshot();
        status["admission"] = serde_json::json!({
            "connections": {
                "in_use": front.connections.load(std::sync::atomic::Ordering::Relaxed),
                "max": saragossa::runtime_flags::serve_max_connections(),
            },
            "queue": {
                "depth": front.waiting.load(std::sync::atomic::Ordering::Relaxed),
                "max": saragossa::runtime_flags::serve_queue_depth(),
            },
        });
        return Some(send_json(
            stream,
            200,
            &status,
            vec![("Cache-Control", "no-store".into())],
        ));
    }
    #[cfg(feature = "webtransport")]
    if request.method == "GET" && path == "/v1/audio/enhance/certificate" {
        return Some((|| match front.enhance.certificate_info()? {
            Some(info) => send_json(
                stream,
                200,
                &info,
                vec![("Cache-Control", "no-store".into())],
            ),
            None => send_error(stream, 503, "WebTransport listener not enabled"),
        })());
    }
    if let Some(result) = super::responses::route_stored(
        stream,
        &front.responses,
        &request.method,
        path,
        request.path.split_once('?').map_or("", |(_, query)| query),
    ) {
        return Some(result);
    }
    if request.method == "GET" && path == "/v1/models" {
        let models = ModelsResponse::from_ids(&super::reload::model_ids(&front.model_ids));
        return Some(send_json(stream, 200, &models, Vec::new()));
    }
    if request.method == "GET" {
        if let Some(id) = path.strip_prefix("/v1/models/") {
            let id = match decode_model_id(id) {
                Ok(id) => id,
                Err(error) => return Some(send_failure(stream, &error, false)),
            };
            return Some(
                if super::reload::model_ids(&front.model_ids).contains(&id) {
                    send_json(stream, 200, &ModelInfo::new(&id), Vec::new())
                } else {
                    send_failure(stream, &ServeError::UnknownModel(id), false)
                },
            );
        }
    }
    None
}

/// Decodes the suffix after routing: `%2F` and `%3F` belong to the alias,
/// `+` stays literal and `%25` never triggers a second decoding.
fn decode_model_id(encoded: &str) -> ServeResult<String> {
    let invalid = || ServeError::Http("invalid URL encoding of the model".to_string());
    let mut decoded = Vec::with_capacity(encoded.len());
    let mut bytes = encoded.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'%' {
            let high = bytes.next().and_then(|b| char::from(b).to_digit(16));
            let low = bytes.next().and_then(|b| char::from(b).to_digit(16));
            match (high, low) {
                (Some(high), Some(low)) => decoded.push((high * 16 + low) as u8),
                _ => return Err(invalid()),
            }
        } else {
            decoded.push(byte);
        }
    }
    String::from_utf8(decoded).map_err(|_| invalid())
}

/// Handles on the engine thread a request already authenticated by
/// [`route_front`].
pub(super) fn handle_job<S: Write>(
    stream: &mut S,
    state: &mut ServeState,
    request: &HttpRequest,
) -> ServeResult<()> {
    let result = route_engine(stream, state, request);
    reply_on_error(stream, result)
}

fn route_engine<S: Write>(
    stream: &mut S,
    state: &mut ServeState,
    request: &HttpRequest,
) -> ServeResult<()> {
    match request.endpoint() {
        Route::Chat => handle_chat(stream, state, request),
        Route::CountTokens => {
            match super::anthropic::handle_count_tokens(stream, state, &request.body) {
                Ok(()) => Ok(()),
                Err(error) => send_failure(stream, &error, true),
            }
        }
        Route::Responses => super::responses::handle(stream, state, &request.body),
        Route::Completions => super::completions::handle(stream, state, &request.body),
        Route::Messages => match handle_anthropic_messages(
            stream,
            state,
            request.header(SESSION_HEADER),
            &request.body,
        ) {
            Ok(()) => Ok(()),
            Err(error) => send_failure(stream, &error, true),
        },
        #[cfg(feature = "stt")]
        Route::Transcriptions => handle_transcription(
            stream,
            state.audio_mut(),
            request.header("content-type"),
            &request.body,
        ),
        #[cfg(feature = "stt")]
        Route::Translations => handle_translation(
            stream,
            state.audio_mut(),
            request.header("content-type"),
            &request.body,
        ),
        #[cfg(feature = "diar")]
        Route::Diarization => handle_diarization(
            stream,
            state.audio_mut(),
            request.header("content-type"),
            &request.body,
        ),
        #[cfg(feature = "stt")]
        Route::TranscriptionStream => handle_transcription_stream(
            stream,
            state.audio_mut(),
            &StreamChunkHeaders {
                session: request.header(STT_SESSION_HEADER),
                is_final: request
                    .header(STT_FINAL_HEADER)
                    .is_some_and(|value| value.eq_ignore_ascii_case("true")),
                language: request.header(STT_LANGUAGE_HEADER),
            },
            &request.body,
        ),
        #[cfg(feature = "tts")]
        Route::Speech => handle_speech(stream, state.audio_mut(), &request.body),
        #[cfg(feature = "embed")]
        Route::Embeddings => handle_embeddings(stream, state.embeddings_mut(), &request.body),
        #[cfg(feature = "decision")]
        Route::Decide => handle_decide(stream, state.decision_mut(), &request.body),
        #[cfg(feature = "decision")]
        Route::SystemOne => handle_systemone(stream, state.decision_mut(), &request.body),
        #[cfg(not(feature = "decision"))]
        Route::Decide | Route::SystemOne => send_error(
            stream,
            501,
            "decision modality missing: rebuild with --features decision",
        ),
        #[cfg(not(feature = "stt"))]
        Route::Transcriptions | Route::Translations | Route::TranscriptionStream => send_error(
            stream,
            501,
            "STT modality missing: rebuild with --features stt",
        ),
        #[cfg(not(feature = "diar"))]
        Route::Diarization => send_error(
            stream,
            501,
            "diarization modality missing: rebuild with --features diar",
        ),
        #[cfg(not(feature = "tts"))]
        Route::Speech => send_error(
            stream,
            501,
            "TTS modality missing: rebuild with --features tts",
        ),
        #[cfg(not(feature = "denoise"))]
        Route::Enhance => send_error(
            stream,
            501,
            "denoise modality missing: rebuild with --features denoise",
        ),
        #[cfg(not(feature = "embed"))]
        Route::Embeddings => send_error(
            stream,
            501,
            "embeddings modality missing: rebuild with --features embed",
        ),
        _ => send_error(stream, 404, "unknown endpoint"),
    }
}

fn handle_chat<S: Write>(
    stream: &mut S,
    state: &mut ServeState,
    request: &HttpRequest,
) -> ServeResult<()> {
    let chat = ChatCompletionRequest::parse(&request.body)?;
    chat.validate(state.max_tokens_cap())?;
    let session_key = chat.session_key(request.header(SESSION_HEADER));
    let parser = state.output_parser(&chat)?;
    let stream_enabled = chat.stream;
    if stream_enabled {
        send_sse_streaming(stream, state, chat, session_key, parser)
    } else {
        let completion = state.complete(chat, session_key.as_deref())?;
        let headers = completion.metric_headers();
        let mut finish_reason = completion.finish_reason;
        let message = if let Some(parser) = parser {
            let output = parser.parse(&completion.content);
            finish_reason = flint_finish_reason(finish_reason, !output.tool_calls.is_empty());
            let content = if output.content.is_empty() && !output.tool_calls.is_empty() {
                None
            } else {
                Some(output.content)
            };
            AssistantMessage::new(content, output.reasoning, output.tool_calls)
        } else {
            AssistantMessage::text(completion.content)
        };
        let response = ChatCompletionResponse::new(
            &completion.model,
            message,
            finish_reason,
            completion.usage,
        )
        .with_logprobs(completion.logprobs);
        send_json(stream, 200, &response, headers)
    }
}

/// Chat request eligible for a batch.
pub(super) struct BatchChat {
    chat: ChatCompletionRequest,
    anthropic: bool,
}

impl BatchChat {
    /// Target model: a batch gathers only requests for the same model.
    pub(super) fn model(&self) -> &str {
        &self.chat.model
    }
}

/// Analyzes `request` for a batch: streamed OpenAI chat or Anthropic Messages,
/// valid, greedy, without structured output. `None` leaves the request to the
/// solo path, which reports its errors before any loading. `mtp_model` says whether a
/// model is loaded with its MTP decode active.
///
/// NOTE: a request with a session keeps the solo path and its block prefix cache;
/// in a batch, it would lose the TTFT of its next turn. Except when
/// the solo path would serve it with MTP (MTP model and `mtp::routes_request`, `stop`
/// included): that path already ignores the session (see `complete_streaming`), so the
/// batch loses nothing; its text stops end the stream (`drive_batch`).
pub(super) fn batch_chat(
    request: &HttpRequest,
    max_tokens_cap: usize,
    mtp_model: impl Fn(&str) -> bool,
) -> Option<BatchChat> {
    let header = request.header(SESSION_HEADER);
    let (chat, session_key, stream, anthropic) = match request.endpoint() {
        Route::Chat => {
            let chat: ChatCompletionRequest = serde_json::from_slice(&request.body).ok()?;
            let session_key = chat.session_key(header);
            let stream = chat.stream;
            (chat, session_key, stream, false)
        }
        Route::Messages => {
            let (chat, session_key, stream) = anthropic_chat(&request.body, header).ok()?;
            (chat, session_key, stream, true)
        }
        _ => return None,
    };
    // `batchable` guarantees greedy and free text; the solo path then takes MTP
    // if the model has it and its options allow it.
    let session_ignored = || {
        mtp_model(&chat.model)
            // Greedy batch only (`batchable`): the sampling rule is irrelevant.
            && super::mtp::routes_request(&chat, ResponseFormatMode::Text, false)
    };
    (stream && chat.batchable(max_tokens_cap) && (session_key.is_none() || session_ignored()))
        .then_some(BatchChat { chat, anthropic })
}

/// Serves together requests accepted by [`batch_chat`] for the same
/// model: each client receives the same SSE stream as on the solo path, or
/// its error in the format of its route.
pub(super) fn handle_batch<S: Write>(state: &mut ServeState, jobs: &mut [(&mut S, &HttpRequest)]) {
    let cap = state.max_tokens_cap();
    let mut batched = Vec::with_capacity(jobs.len());
    let mut solo = Vec::new();
    for (index, (_, request)) in jobs.iter().enumerate() {
        match batch_chat(request, cap, |model| state.model_routes_mtp(model))
            .filter(|chat| !state.is_olala_model(chat.model()))
        {
            Some(chat) => batched.push((index, chat)),
            None => solo.push(index),
        }
    }
    let mut requests = Vec::with_capacity(batched.len());
    let mut sinks: Vec<Box<dyn CompletionSink + '_>> = Vec::with_capacity(batched.len());
    let mut slots = Vec::with_capacity(batched.len());
    let mut batched = batched.into_iter().peekable();
    for (index, (stream, _)) in jobs.iter_mut().enumerate() {
        let Some((_, batch)) = batched.next_if(|(slot, _)| *slot == index) else {
            continue;
        };
        let stream: &mut S = stream;
        let parser = match state.output_parser(&batch.chat) {
            Ok(parser) => parser,
            Err(error) => {
                let _ = if batch.anthropic {
                    send_anthropic_error(stream, error_status(&error), &error.to_string())
                } else {
                    send_error(stream, error_status(&error), &error.to_string())
                };
                continue;
            }
        };
        if batch.anthropic {
            sinks.push(Box::new(AnthropicSse::with_parser(stream, parser)));
        } else {
            sinks.push(Box::new(OpenAiSse::new(
                stream,
                parser,
                batch.chat.include_usage(),
            )));
        }
        requests.push(batch.chat);
        slots.push(index);
    }
    let (outcomes, _) = state.complete_streaming_batch(requests, &mut sinks);
    drop(sinks);
    for (index, outcome) in slots.into_iter().zip(outcomes) {
        if let Err(error) = outcome {
            let (stream, request) = &mut jobs[index];
            serve_log!("saragossa serve request error: {error}");
            let _ = send_failure(*stream, &error, is_anthropic_route(request.route()));
        }
    }
    // NOTE: the analysis is deterministic, so this case does not occur; the solo
    // path stays the safe answer if it did.
    for index in solo {
        let (stream, request) = &mut jobs[index];
        if let Err(error) = handle_job(*stream, state, request) {
            serve_log!("saragossa serve request error: {error}");
        }
    }
}

/// `stop` becomes `tool_calls` when the turn called tools (SGLang).
fn flint_finish_reason(finish_reason: &'static str, has_tool_calls: bool) -> &'static str {
    if has_tool_calls && finish_reason == "stop" {
        "tool_calls"
    } else {
        finish_reason
    }
}

fn write_flint_events<S: Write>(
    stream: &mut S,
    id: &str,
    created: u64,
    include_usage: bool,
    model: &str,
    events: Vec<FlintEvent>,
    logprobs: &mut Vec<LogprobEntry>,
) -> ServeResult<()> {
    for event in events {
        let chunk = match event {
            FlintEvent::Reasoning(text) => ChatCompletionChunk::reasoning(model, text),
            FlintEvent::Content(text) => {
                ChatCompletionChunk::content(model, text).with_logprobs(std::mem::take(logprobs))
            }
            FlintEvent::ToolCall(call) => ChatCompletionChunk::tool_call(model, call),
        };
        write_sse_event(
            stream,
            &chunk
                .with_identity(id, created)
                .with_usage_option(include_usage),
        )?;
    }
    Ok(())
}

fn send_sse_streaming<S: Write>(
    stream: &mut S,
    state: &mut ServeState,
    chat: ChatCompletionRequest,
    session_key: Option<String>,
    flint: Option<ToolOutputParser>,
) -> ServeResult<()> {
    let mut sink = OpenAiSse::new(stream, flint, chat.include_usage());
    let result = state.complete_streaming(chat, session_key.as_deref(), |event| sink.event(event));
    sink.finish(result)
}

/// OpenAI SSE response `chat.completion.chunk` of one client.
struct OpenAiSse<'a, S> {
    stream: &'a mut S,
    flint: Option<ToolOutputParser>,
    started: bool,
    model: String,
    /// `stream_options.include_usage`: usage chunk before `[DONE]`.
    include_usage: bool,
    /// Identifier shared by all chunks of the stream.
    id: String,
    /// Timestamp captured once when the stream opens.
    created: u64,
    /// Logprobs of tokens whose text has not gone out yet: carried
    /// by the next content chunk, the rest before the final chunk.
    logprobs: Vec<LogprobEntry>,
}

impl<'a, S: Write> OpenAiSse<'a, S> {
    fn new(stream: &'a mut S, flint: Option<ToolOutputParser>, include_usage: bool) -> Self {
        Self {
            stream,
            flint,
            started: false,
            model: String::new(),
            include_usage,
            id: ChatCompletionChunk::stream_id(),
            created: created_now(),
            logprobs: Vec::new(),
        }
    }

    fn flush(&mut self) -> ServeResult<()> {
        self.stream
            .flush()
            .map_err(|e| ServeError::io("flush SSE", e))
    }
}

impl<S: Write> CompletionSink for OpenAiSse<'_, S> {
    fn event(&mut self, event: CompletionStreamEvent<'_>) -> ServeResult<()> {
        match event {
            CompletionStreamEvent::Start(start) => {
                self.model = start.model.clone();
                self.started = true;
                write_headers(
                    self.stream,
                    200,
                    "OK",
                    "text/event-stream; charset=utf-8",
                    None,
                    start.metric_headers(),
                )?;
                write_sse_event(
                    self.stream,
                    &ChatCompletionChunk::role(&start.model)
                        .with_identity(&self.id, self.created)
                        .with_usage_option(self.include_usage),
                )?;
            }
            CompletionStreamEvent::Delta(delta) => {
                if delta.is_empty() {
                    return Ok(());
                }
                match self.flint.as_mut() {
                    Some(parser) => {
                        write_flint_events(
                            self.stream,
                            &self.id,
                            self.created,
                            self.include_usage,
                            &self.model,
                            parser.push(delta),
                            &mut self.logprobs,
                        )?;
                    }
                    None => write_sse_event(
                        self.stream,
                        &ChatCompletionChunk::content(&self.model, delta.to_string())
                            .with_logprobs(std::mem::take(&mut self.logprobs))
                            .with_identity(&self.id, self.created)
                            .with_usage_option(self.include_usage),
                    )?,
                }
            }
            CompletionStreamEvent::Logprob(entry) => {
                self.logprobs.push(entry.clone());
                return Ok(());
            }
            CompletionStreamEvent::TerminalError(error) => {
                write_sse_event(
                    self.stream,
                    &StreamErrorEvent::new(error.message, error.error_type),
                )?;
            }
        }
        self.flush()
    }

    fn finish(&mut self, result: ServeResult<ServedCompletion>) -> ServeResult<()> {
        finish_sse(self.started, self.write_end(result))
    }
}

impl<S: Write> OpenAiSse<'_, S> {
    fn write_end(&mut self, result: ServeResult<ServedCompletion>) -> ServeResult<()> {
        let completion = match result {
            Ok(completion) => completion,
            Err(error) if self.started => {
                serve_log!("saragossa serve stream interrompu: {error}");
                if let Some(error) = generation_error_event(&error) {
                    write_sse_event(self.stream, &serde_json::json!({"error": error}))?;
                    self.flush()?;
                }
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let mut finish_reason = completion.finish_reason;
        if let Some(parser) = self.flint.as_mut() {
            write_flint_events(
                self.stream,
                &self.id,
                self.created,
                self.include_usage,
                &completion.model,
                parser.finish(),
                &mut self.logprobs,
            )?;
            finish_reason = flint_finish_reason(finish_reason, parser.has_tool_calls());
        }
        if !self.logprobs.is_empty() {
            write_sse_event(
                self.stream,
                &ChatCompletionChunk::content(&completion.model, String::new())
                    .with_logprobs(std::mem::take(&mut self.logprobs))
                    .with_identity(&self.id, self.created)
                    .with_usage_option(self.include_usage),
            )?;
        }
        write_sse_event(
            self.stream,
            &ChatCompletionChunk::done(&completion.model, finish_reason)
                .with_identity(&self.id, self.created)
                .with_usage_option(self.include_usage),
        )?;
        if self.include_usage {
            write_sse_event(
                self.stream,
                &ChatCompletionChunk::usage(&completion.model, completion.usage)
                    .with_timings(completion.final_timings())
                    .with_identity(&self.id, self.created),
            )?;
        }
        self.stream
            .write_all(&sse_done())
            .map_err(|e| ServeError::io("writing SSE [DONE]", e))?;
        self.flush()
    }
}

// Once headers have gone out, even a failed final write must not trigger
// another HTTP response from the caller.
pub(super) fn finish_sse(started: bool, result: ServeResult<()>) -> ServeResult<()> {
    if !started {
        return result;
    }
    if let Err(error) = result {
        serve_log!("saragossa serve SSE final write failed: {error}");
    }
    Ok(())
}

pub(super) fn generation_error_event(error: &ServeError) -> Option<serde_json::Value> {
    match error {
        // These already sent TerminalError. A failed write must not be retried either.
        ServeError::IncompleteJson(_) | ServeError::Batch(_) | ServeError::Io { .. } => None,
        ServeError::Inference(saragossa::InferError::ThermalPaused) => thermal_pause_error(error),
        _ => Some(serde_json::json!({
            "message": error.to_string(),
            "type": if error_status(error) < 500 { "invalid_request_error" } else { "server_error" },
            "status": error_status(error)
        })),
    }
}

fn write_sse_event<S: Write, T: Serialize>(stream: &mut S, value: &T) -> ServeResult<()> {
    stream
        .write_all(&sse_event(value)?)
        .map_err(|e| ServeError::io("writing SSE", e))
}

pub(super) fn send_json<S: Write, T: Serialize>(
    stream: &mut S,
    status: u16,
    value: &T,
    extra_headers: Vec<(&'static str, String)>,
) -> ServeResult<()> {
    let body = json_bytes(value)?;
    write_headers(
        stream,
        status,
        reason_phrase(status),
        "application/json; charset=utf-8",
        Some(body.len()),
        extra_headers,
    )?;
    stream
        .write_all(&body)
        .map_err(|e| ServeError::io("writing JSON response", e))?;
    stream
        .flush()
        .map_err(|e| ServeError::io("flushing JSON response", e))
}

/// Keeps the typed details that clients use to handle the error.
fn send_failure<S: Write>(stream: &mut S, error: &ServeError, anthropic: bool) -> ServeResult<()> {
    let status = error_status(error);
    let anthropic = anthropic || matches!(error, ServeError::BodyTooLarge { anthropic: true });
    let (code, param) = match error {
        ServeError::UnknownModel(_) => (Some("model_not_found"), Some("model")),
        ServeError::InvalidParameter { param, .. } => (None, Some(*param)),
        ServeError::NotImplementedParameter { param, .. } => (None, Some(param.as_str())),
        _ => {
            return if anthropic {
                send_anthropic_error(stream, status, &error.to_string())
            } else {
                send_error(stream, status, &error.to_string())
            };
        }
    };
    let mut body = serde_json::json!({"error": {
        "message": error.to_string(),
        "type": if anthropic && status == 404 { "not_found_error" } else { "invalid_request_error" }
    }});
    if anthropic {
        body["type"] = "error".into();
    } else if let Some(param) = param {
        body["error"]["param"] = param.into();
    }
    if let Some(code) = code {
        body["error"]["code"] = code.into();
    }
    send_json(stream, status, &body, Vec::new())
}

pub(super) fn send_error<S: Write>(stream: &mut S, status: u16, message: &str) -> ServeResult<()> {
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": if status == 400 { "invalid_request_error" } else { "saragossa_error" }
        }
    });
    send_json(stream, status, &body, Vec::new())
}

pub(super) fn write_headers<S: Write>(
    stream: &mut S,
    status: u16,
    reason: &str,
    content_type: &str,
    content_length: Option<usize>,
    extra_headers: Vec<(&'static str, String)>,
) -> ServeResult<()> {
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nConnection: close\r\n"
    );
    if status == 503 {
        head.push_str(&format!("Retry-After: {RETRY_AFTER_SECONDS}\r\n"));
    }
    if let Some(length) = content_length {
        head.push_str(&format!("Content-Length: {length}\r\n"));
    }
    for (name, value) in extra_headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(&sanitize_header_value(&value));
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream
        .write_all(head.as_bytes())
        .map_err(|e| ServeError::io("writing HTTP headers", e))
}

fn sanitize_header_value(value: &str) -> String {
    value.replace(['\r', '\n'], " ")
}

pub(in crate::serve) fn error_status(error: &ServeError) -> u16 {
    match error {
        ServeError::UnknownModel(_) => 404,
        ServeError::Args(_)
        | ServeError::Json { .. }
        | ServeError::Http(_)
        | ServeError::BodyTooLarge { .. }
        | ServeError::InvalidParameter { .. }
        | ServeError::IncompleteJson(_) => 400,
        ServeError::NotImplemented(_) | ServeError::NotImplementedParameter { .. } => 501,
        ServeError::Memory(_)
        | ServeError::Inference(
            saragossa::InferError::MemoryGuard(_) | saragossa::InferError::ThermalPaused,
        ) => 503,
        ServeError::Io { .. } | ServeError::Inference(_) | ServeError::Batch(_) => 500,
    }
}

/// Once SSE headers have gone out, report the retry in a terminal event.
pub(super) fn thermal_pause_error(error: &ServeError) -> Option<serde_json::Value> {
    matches!(
        error,
        ServeError::Inference(saragossa::InferError::ThermalPaused)
    )
    .then(|| {
        serde_json::json!({
            "message": error.to_string(),
            "type": "thermal_paused",
            "code": "thermal_paused",
            "status": 503,
            "retry_after": RETRY_AFTER_SECONDS
        })
    })
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        501 => "Not Implemented",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

pub(in crate::serve) fn is_authorized(request: &HttpRequest, expected: &str) -> bool {
    // A browser cannot set `Authorization` on a WebSocket: the key
    // goes through a subprotocol (`openai-insecure-api-key.`: OpenAI client).
    #[cfg(feature = "ws")]
    if request.method == "GET"
        && matches!(request.route(), "/v1/audio/enhance/ws" | "/v1/realtime")
        && request
            .header("sec-websocket-protocol")
            .is_some_and(|protocols| {
                protocols.split(',').any(|p| {
                    let p = p.trim();
                    p.strip_prefix("bearer.")
                        .or_else(|| {
                            (request.route() == "/v1/realtime")
                                .then(|| p.strip_prefix("openai-insecure-api-key."))
                                .flatten()
                        })
                        .is_some_and(|token| {
                            constant_time_eq(token.as_bytes(), expected.as_bytes())
                        })
                })
            })
    {
        return true;
    }
    if is_anthropic_route(request.route()) {
        if let Some(key) = request.header("x-api-key") {
            if constant_time_eq(key.as_bytes(), expected.as_bytes()) {
                return true;
            }
        }
    }
    let Some(header) = request.header("authorization") else {
        return false;
    };
    let Some(token) = bearer_token(header) else {
        return false;
    };
    constant_time_eq(token.as_bytes(), expected.as_bytes())
}

/// Token of an `Authorization: Bearer <token>` header; scheme is case-
/// insensitive (RFC 7235 section 2.1).
pub(in crate::serve) fn bearer_token(header: &str) -> Option<&str> {
    let (scheme, token) = header.split_once(' ')?;
    scheme.eq_ignore_ascii_case("Bearer").then_some(token)
}

pub(super) fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut diff = left.len() ^ right.len();
    let max_len = left.len().max(right.len());
    for index in 0..max_len {
        let a = left.get(index).copied().unwrap_or(0);
        let b = right.get(index).copied().unwrap_or(0);
        diff |= usize::from(a ^ b);
    }
    diff == 0
}

#[derive(Debug)]
pub(super) struct HttpRequest {
    pub(super) method: String,
    path: String,
    endpoint: Route,
    headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
}

/// POST route served by the engine, resolved once when reading the
/// headers; lane ([`Route::lane`]) and priority class follow from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    Chat,
    Completions,
    Responses,
    Messages,
    CountTokens,
    Transcriptions,
    Translations,
    TranscriptionStream,
    Diarization,
    Speech,
    Enhance,
    Embeddings,
    Decide,
    SystemOne,
    /// Other method or path: front routes, upgrades or 404.
    Other,
}

impl Route {
    fn resolve(method: &str, path: &str) -> Self {
        if method != "POST" {
            return Self::Other;
        }
        match path.split('?').next().unwrap_or(path) {
            "/v1/chat/completions" => Self::Chat,
            "/v1/completions" => Self::Completions,
            "/v1/responses" => Self::Responses,
            "/v1/messages" => Self::Messages,
            "/v1/messages/count_tokens" => Self::CountTokens,
            "/v1/audio/transcriptions" => Self::Transcriptions,
            "/v1/audio/translations" => Self::Translations,
            "/v1/audio/transcriptions/stream" => Self::TranscriptionStream,
            "/v1/audio/diarization" => Self::Diarization,
            "/v1/audio/speech" => Self::Speech,
            "/v1/audio/enhance" => Self::Enhance,
            "/v1/embeddings" => Self::Embeddings,
            "/v1/decide" => Self::Decide,
            "/v1/systemone" => Self::SystemOne,
            _ => Self::Other,
        }
    }

    /// GPU route whose body names the model (chat, decision).
    pub(super) fn names_model(self) -> bool {
        matches!(
            self,
            Self::Chat
                | Self::Completions
                | Self::Responses
                | Self::Messages
                | Self::Decide
                | Self::SystemOne
        )
    }

    /// Audio route (STT, diarization, TTS, denoising).
    pub(super) fn is_audio(self) -> bool {
        matches!(
            self,
            Self::Transcriptions
                | Self::Translations
                | Self::TranscriptionStream
                | Self::Diarization
                | Self::Speech
                | Self::Enhance
        )
    }
}

impl HttpRequest {
    #[cfg(feature = "ws")]
    pub(super) fn query(&self) -> &str {
        self.path.split_once('?').map_or("", |(_, query)| query)
    }
    #[cfg(feature = "ws")]
    pub(super) fn header_count(&self, name: &str) -> usize {
        self.headers.iter().filter(|(key, _)| key == name).count()
    }
    pub(super) fn is_enhance(&self) -> bool {
        self.endpoint == Route::Enhance
    }

    pub(super) fn is_admin(&self) -> bool {
        self.route().starts_with("/admin/") || matches!(self.route(), "/admin" | "/metrics")
    }

    /// Engine route resolved when reading.
    pub(super) fn endpoint(&self) -> Route {
        self.endpoint
    }
    #[cfg(feature = "denoise")]
    pub(super) fn take_prefix(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.body)
    }

    /// Path without the query string.
    pub(super) fn route(&self) -> &str {
        self.path.split('?').next().unwrap_or(self.path.as_str())
    }

    pub(super) fn header(&self, name: &str) -> Option<&str> {
        let target = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(header, _)| header == &target)
            .map(|(_, value)| value.as_str())
    }
}

/// Reads headers then body in one go (path of the tests without threads).
#[cfg(test)]
pub(super) fn read_request<S: Read>(
    stream: &mut S,
    deadline: Instant,
) -> ServeResult<Option<HttpRequest>> {
    let Some((mut request, content_length)) = read_head(stream, deadline)? else {
        return Ok(None);
    };
    read_body(stream, &mut request, content_length, deadline)?;
    Ok(Some(request))
}

/// A signal can interrupt a timed socket read, including SIGCONT on Linux.
/// Retry against the same deadline so neither signals nor slow clients can
/// keep the connection open indefinitely.
fn read_request_chunk(
    stream: &mut impl Read,
    chunk: &mut [u8],
    deadline: Instant,
    context: &'static str,
) -> ServeResult<usize> {
    loop {
        if Instant::now() >= deadline {
            return Err(ServeError::Http(
                "request read timeout exceeded".to_string(),
            ));
        }
        match stream.read(chunk) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            result => return result.map_err(|error| ServeError::io(context, error)),
        }
    }
}

/// Reads the headers only: the body stays on the socket so that an
/// unauthenticated client never makes the server allocate its 16 MiB. The body of the
/// returned request holds only the bytes already received; the announced length follows.
pub(super) fn read_head<S: Read>(
    stream: &mut S,
    deadline: Instant,
) -> ServeResult<Option<(HttpRequest, usize)>> {
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 1024];
    let header_end = loop {
        if let Some(index) = find_header_end(&buffer) {
            break index;
        }
        if buffer.len() > MAX_HEADER_BYTES {
            return Err(ServeError::Http("headers too large".to_string()));
        }
        let read = read_request_chunk(stream, &mut chunk, deadline, "reading HTTP request")?;
        if read == 0 {
            if buffer.is_empty() {
                return Ok(None);
            }
            return Err(ServeError::Http(
                "connection closed before the end of the headers".to_string(),
            ));
        }
        buffer.extend_from_slice(&chunk[..read]);
    };
    let header_bytes = &buffer[..header_end];
    let header_text = str::from_utf8(header_bytes)
        .map_err(|e| ServeError::Http(format!("headers not UTF-8: {e}")))?;
    let (method, path, headers) = parse_headers(header_text)?;
    let endpoint = Route::resolve(&method, &path);
    let enhance = endpoint == Route::Enhance;
    let chunked = enhance && enhance_chunked(&headers)?;
    let content_length = if chunked {
        0
    } else {
        content_length(&headers)?
    };
    let request = HttpRequest {
        method,
        path,
        endpoint,
        headers,
        body: buffer[header_end + 4..].to_vec(),
    };
    // Admin checks credentials first and applies its own smaller limit before reading.
    if !enhance && !request.is_admin() && content_length > MAX_BODY_BYTES {
        return Err(ServeError::BodyTooLarge {
            anthropic: is_anthropic_route(request.route()),
        });
    }
    Ok(Some((request, content_length)))
}

/// Completes the body bounded by [`read_head`] or the admin handler.
pub(super) fn read_body<S: Read>(
    stream: &mut S,
    request: &mut HttpRequest,
    content_length: usize,
    deadline: Instant,
) -> ServeResult<()> {
    let mut chunk = [0_u8; 1024];
    let body = &mut request.body;
    while body.len() < content_length {
        let read = read_request_chunk(stream, &mut chunk, deadline, "lecture body HTTP")?;
        if read == 0 {
            return Err(ServeError::Http("truncated HTTP body".to_string()));
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(content_length);
    Ok(())
}

fn parse_headers(header_text: &str) -> ServeResult<ParsedHeaders> {
    let mut lines = header_text.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| ServeError::Http("request line missing".to_string()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ServeError::Http("method missing".to_string()))?
        .to_string();
    let path = parts
        .next()
        .ok_or_else(|| ServeError::Http("path missing".to_string()))?
        .to_string();
    let version = parts
        .next()
        .ok_or_else(|| ServeError::Http("HTTP version missing".to_string()))?;
    if !version.starts_with("HTTP/")
        || (path.split('?').next() == Some("/v1/audio/enhance/ws") && version != "HTTP/1.1")
    {
        return Err(ServeError::Http(format!("invalid HTTP version: {version}")));
    }
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ServeError::Http(format!("invalid header: {line}")));
        };
        headers.push((
            name.trim().to_ascii_lowercase(),
            value.trim_start().trim_end().to_string(),
        ));
    }
    Ok((method, path, headers))
}

/// Chunked is only allowed for enhance, with no ambiguity with Content-Length.
fn enhance_chunked(headers: &[(String, String)]) -> ServeResult<bool> {
    let encodings: Vec<_> = headers
        .iter()
        .filter(|(name, _)| name == "transfer-encoding")
        .collect();
    if encodings.is_empty() {
        return Ok(false);
    }
    if encodings.len() != 1
        || !encodings[0].1.eq_ignore_ascii_case("chunked")
        || headers.iter().any(|(name, _)| name == "content-length")
    {
        return Err(ServeError::Http(
            "ambiguous enhance framing or unsupported Transfer-Encoding".into(),
        ));
    }
    Ok(true)
}

/// Only `Content-Length` frames a body. `Transfer-Encoding` is refused:
/// alone, it is not read (501); with `Content-Length`, or a repeated or
/// non-numeric `Content-Length`, the framing is ambiguous (400); this is the door to
/// request smuggling behind a proxy.
fn content_length(headers: &[(String, String)]) -> ServeResult<usize> {
    let mut lengths = headers
        .iter()
        .filter(|(name, _)| name == "content-length")
        .map(|(_, value)| value);
    let length = lengths.next();
    let ambiguous = |why: &str| ServeError::Http(format!("ambiguous HTTP framing: {why}"));
    if lengths.next().is_some() {
        return Err(ambiguous("repeated Content-Length"));
    }
    if headers.iter().any(|(name, _)| name == "transfer-encoding") {
        return Err(match length {
            Some(_) => ambiguous("Transfer-Encoding and Content-Length"),
            None => ServeError::NotImplemented(
                "Transfer-Encoding (chunked) is not supported: send Content-Length".to_string(),
            ),
        });
    }
    let Some(value) = length else {
        return Ok(0);
    };
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(ServeError::Http(format!(
            "Content-Length invalide: {value:?}"
        )));
    }
    value
        .parse::<usize>()
        .map_err(|e| ServeError::Http(format!("Content-Length invalide: {e}")))
}

fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|window| window == b"\r\n\r\n")
}

#[cfg(test)]
#[path = "http/qwen4_tests.rs"]
mod qwen4_tests;
#[cfg(test)]
pub(super) use qwen4_tests::chat as test_chat;

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::net::TcpStream;
    use std::time::Duration;

    #[cfg(unix)]
    use std::os::unix::net::UnixStream;

    use super::super::args::ServeArgs;
    use super::super::state::ServeState;
    use super::*;

    #[cfg(unix)]
    #[test]
    fn inherited_listeners_must_match_the_requested_endpoint() -> std::io::Result<()> {
        let tcp = TcpListener::bind("127.0.0.1:0")?;
        assert!(adopt_tcp(tcp.try_clone()?, "127.0.0.2:0").is_err());
        assert!(adopt_tcp(tcp.try_clone()?, "127.0.0.1:0").is_ok());
        let mut different = tcp.local_addr()?;
        different.set_port(if different.port() == 1 { 2 } else { 1 });
        assert!(adopt_tcp(tcp, &different.to_string()).is_err());

        let dir = tempfile::tempdir()?;
        let original = dir.path().join("admin.sock");
        let other = dir.path().join("other.sock");
        let listener = UnixListener::bind(&original)?;
        assert!(unix_listener(&other, Some(listener.into())).is_err());
        assert!(!other.exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn socket_path_keeps_a_live_listener_and_cleans_up_after_exit() -> std::io::Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("live.sock");
        let listener = UnixListener::bind(&path)?;
        assert!(prepare_socket_path(&path).is_err());
        assert!(UnixStream::connect(&path).is_ok());
        drop(listener);
        // A concurrent fork can briefly keep the listener alive after drop.
        // Only exercise stale cleanup once the kernel refuses connections.
        let deadline = Instant::now() + Duration::from_secs(2);
        while UnixStream::connect(&path).is_ok() {
            assert!(
                Instant::now() < deadline,
                "listener still accepting after drop"
            );
            std::thread::sleep(Duration::from_millis(25));
        }
        prepare_socket_path(&path).expect("invariant: stale socket");
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn memory_guard_refusal_is_a_503_not_a_500() {
        let refusal = saragossa::MemoryGuardError {
            current: 0,
            reserved: 0,
            requested: 2,
            projected: 2,
            limit: 1,
            available: 1,
        };
        let error = ServeError::Inference(saragossa::InferError::MemoryGuard(refusal));
        assert_eq!(error_status(&error), 503);
        assert!(error.to_string().contains("insufficient memory"));
    }

    #[test]
    fn thermal_pause_survives_batch_replication_and_sse() {
        for anthropic in [false, true] {
            for started in [false, true] {
                let error = ServeError::from(saragossa::InferError::ThermalPaused);
                for error in [error.replicate(), error] {
                    assert_eq!(error_status(&error), 503);
                    let mut bytes = Vec::new();
                    let mut sink: Box<dyn CompletionSink + '_> = if anthropic {
                        Box::new(AnthropicSse::with_parser(&mut bytes, None))
                    } else {
                        Box::new(OpenAiSse::new(&mut bytes, None, false))
                    };
                    let start = super::super::streaming::StreamingCompletionStart {
                        model: "fixture".into(),
                        prompt_tokens: 1,
                        reused_prefix_tokens: 0,
                        prefill: Duration::ZERO,
                    };
                    if started {
                        sink.event(CompletionStreamEvent::Start(&start))
                            .expect("invariant: start");
                    }
                    let outcome = sink.finish(Err(error));
                    drop(sink);
                    if started {
                        outcome.expect("invariant: error reported in SSE");
                    } else {
                        let error = outcome.expect_err("invariant: no headers sent");
                        send_failure(&mut bytes, &error, anthropic)
                            .expect("invariant: error response");
                    }
                    let wire = String::from_utf8(bytes).expect("invariant: UTF-8");
                    assert_eq!(wire.matches("HTTP/1.1").count(), 1);
                    assert!(!wire.contains("HTTP/1.1 500"));
                    assert!(wire.contains("submission paused for 120 s, retry later"));
                    if started {
                        assert!(wire.starts_with("HTTP/1.1 200 "));
                        assert!(!wire.contains("[DONE]"));
                        assert!(!wire.contains("message_stop"));
                        let data = wire
                            .lines()
                            .filter_map(|line| line.strip_prefix("data: "))
                            .next_back()
                            .expect("invariant: terminal event");
                        let event: serde_json::Value =
                            serde_json::from_str(data).expect("invariant: JSON event");
                        assert_eq!(event["error"]["type"], "thermal_paused");
                        assert_eq!(event["error"]["status"], 503);
                        assert_eq!(event["error"]["retry_after"], 30);
                    } else {
                        assert!(wire.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
                        assert!(wire.contains("\r\nRetry-After: 30\r\n"));
                    }
                }
            }
        }
    }

    /// Full path of a connection without threads: front then engine.
    pub(super) fn handle_connection<S: Read + Write>(
        stream: &mut S,
        state: &mut ServeState,
        api_key: Option<&str>,
        read_deadline: Instant,
    ) -> ServeResult<()> {
        let Some(request) = read_or_reject(stream, |s| read_request(s, read_deadline))? else {
            return Ok(());
        };
        let front = Front {
            responses: state.responses(),
            status: state.status(),
            ..Front::new(api_key.map(str::to_string), state.model_ids())
        };
        if let Some(result) = route_front(stream, &front, &request) {
            return reply_on_error(stream, result);
        }
        handle_job(stream, state, &request)
    }

    fn far_deadline() -> Instant {
        Instant::now() + Duration::from_secs(30)
    }

    #[test]
    fn new_endpoints_reject_before_loading_with_protocol_envelopes() {
        let args = super::super::args::ServeArgs::parse([
            "--model".to_owned(),
            "fixture=/nonexistent/fixture".to_owned(),
        ])
        .expect("invariant: args");
        let mut state = ServeState::new(&args);
        for (route, body, status) in [
            (
                "/v1/messages/count_tokens",
                r#"{"model":"absent","messages":[]}"#,
                404,
            ),
            (
                "/v1/messages/count_tokens",
                r#"{"model":"fixture","messages":[{"role":"user","content":[{"type":"image","source":{}}]}]}"#,
                501,
            ),
            ("/v1/messages/count_tokens", "{", 400),
            (
                "/v1/responses",
                r#"{"model":"fixture","input":"x","previous_response_id":"resp_absent"}"#,
                400,
            ),
            (
                "/v1/responses",
                r#"{"model":"fixture","input":"x","include":["reasoning.encrypted_content"]}"#,
                501,
            ),
            (
                "/v1/completions",
                r#"{"model":"fixture","prompt":"x","max_tokens":16}"#,
                501,
            ),
            (
                "/v1/completions",
                r#"{"model":"fixture","prompt":"x","echo":true,"max_tokens":0,"logprobs":21}"#,
                400,
            ),
            (
                "/v1/chat/completions",
                r#"{"model":"fixture","messages":[],"logprobs":true,"top_logprobs":21}"#,
                400,
            ),
            ("/v1/responses", r#"{"model":"absent","input":"x"}"#, 404),
            ("/v1/responses", r#"{"model":"fixture","input":42}"#, 400),
        ] {
            let raw = format!(
                "POST {route} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let request = read_request(
                &mut std::io::Cursor::new(raw),
                std::time::Instant::now() + std::time::Duration::from_secs(5),
            )
            .expect("invariant: read")
            .expect("invariant: request");
            let mut wire = Vec::new();
            let _ = handle_job(&mut wire, &mut state, &request);
            let wire = String::from_utf8(wire).expect("invariant: UTF-8");
            assert!(wire.starts_with(&format!("HTTP/1.1 {status} ")), "{wire}");
            assert_eq!(wire.matches("HTTP/1.1").count(), 1);
            let value: serde_json::Value =
                serde_json::from_str(wire.split_once("\r\n\r\n").expect("invariant: HTTP").1)
                    .expect("invariant: JSON");
            assert_eq!(value.get("type").is_some(), is_anthropic_route(route));
        }
    }

    #[test]
    fn count_tokens_auth_and_oversized_body_keep_anthropic_envelope() {
        let raw = "POST /v1/messages/count_tokens?x=1 HTTP/1.1\r\nx-api-key: secret\r\nContent-Length: 0\r\n\r\n";
        let request = read_request(
            &mut std::io::Cursor::new(raw),
            std::time::Instant::now() + std::time::Duration::from_secs(5),
        )
        .expect("invariant: read")
        .expect("invariant: request");
        assert!(is_authorized(&request, "secret"));
        let front = Front::new(Some("other".into()), vec![]);
        let mut wire = Vec::new();
        route_front(&mut wire, &front, &request)
            .expect("invariant: refus")
            .expect("invariant: write");
        assert!(String::from_utf8(wire)
            .expect("invariant: UTF-8")
            .contains(r#""type":"authentication_error""#));
        let raw = "POST /v1/messages/count_tokens HTTP/1.1\r\nContent-Length: 16777217\r\n\r\n";
        let error = read_request(
            &mut std::io::Cursor::new(raw),
            std::time::Instant::now() + std::time::Duration::from_secs(5),
        )
        .expect_err("invariant: too large");
        assert!(matches!(
            error,
            ServeError::BodyTooLarge { anthropic: true }
        ));
    }

    #[test]
    fn model_lookup_decodes_path_once_and_rejects_invalid_encoding() {
        let ids = ["mon modèle", "日本語", "a/b?c#d+e%f", "%20", "a+b"];
        let front = Front::new(None, ids.iter().map(|id| (*id).to_string()).collect());
        for (suffix, status, expected) in [
            ("mon%20mod%C3%A8le", 200, "mon modèle"),
            ("%E6%97%A5%E6%9C%AC%E8%AA%9E", 200, "日本語"),
            ("a%2fb%3Fc%23d%2Be%25f?ignored=1", 200, "a/b?c#d+e%f"),
            ("%2520", 200, "%20"),
            ("a+b", 200, "a+b"),
            ("mon%2520mod%C3%A8le", 404, ""),
            ("%", 400, ""),
            ("%2", 400, ""),
            ("%GG", 400, ""),
            ("%FF", 400, ""),
            ("%C3%28", 400, ""),
        ] {
            let raw = format!("GET /v1/models/{suffix} HTTP/1.1\r\n\r\n");
            let request = read_request(&mut Cursor::new(raw), far_deadline())
                .expect("invariant: request readable")
                .expect("invariant: request present");
            let mut reply = Vec::new();
            route_front(&mut reply, &front, &request)
                .expect("invariant: model route handled")
                .expect("invariant: reply written");
            let reply = String::from_utf8(reply).expect("invariant: UTF-8 reply");
            assert!(
                reply.starts_with(&format!("HTTP/1.1 {status} ")),
                "{suffix}: {reply}"
            );
            let (_, body) = reply.split_once("\r\n\r\n").expect("invariant: corps HTTP");
            let body: serde_json::Value =
                serde_json::from_str(body).expect("invariant: corps JSON");
            if status == 200 {
                assert_eq!(body["id"], expected);
            } else {
                assert_eq!(body["error"]["type"], "invalid_request_error");
            }
        }
    }

    #[test]
    fn read_request_resumes_interrupted_headers_and_body() {
        struct InterruptedRequest(usize);

        impl Read for InterruptedRequest {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.0 += 1;
                match self.0 {
                    1 => b"POST /test HTTP/1.1\r\n".as_slice().read(buf),
                    2 | 4 => Err(std::io::ErrorKind::Interrupted.into()),
                    3 => b"Content-Length: 4\r\n\r\nab".as_slice().read(buf),
                    5 => b"cd".as_slice().read(buf),
                    _ => Ok(0),
                }
            }
        }

        let request = read_request(&mut InterruptedRequest(0), far_deadline())
            .expect("interrupted read")
            .expect("request");
        assert_eq!(request.route(), "/test");
        assert_eq!(request.body, b"abcd");
    }

    /// Drip-feeding client: one useful byte every 5 ms, never an
    /// end of headers.
    struct SlowLorisStream;

    impl Read for SlowLorisStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            std::thread::sleep(Duration::from_millis(5));
            if buf.is_empty() {
                return Ok(0);
            }
            buf[0] = b'A';
            Ok(1)
        }
    }

    #[test]
    fn read_request_cuts_slow_loris_at_absolute_deadline() {
        let mut stream = SlowLorisStream;

        let error = read_request(&mut stream, Instant::now() + Duration::from_millis(20))
            .expect_err("invariant: drip-feeding client cut at the deadline");

        assert!(error.to_string().contains("timeout"));
    }

    #[test]
    fn vision_media_refusal_follows_compiled_feature() {
        for content in [
            serde_json::json!([{"type": "image_url", "image_url": {"url": "unused"}}]),
            serde_json::json!([{"type": "input_video"}]),
            serde_json::json!("<|image_pad|>"),
        ] {
            let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "unused", "messages": [{"role": "user", "content": content}]
            }))
            .expect("invariant: valid synthetic request");
            let error = chat.validate(512).expect_err("media not supported");
            let mut response = Vec::new();
            send_failure(&mut response, &error, false).expect("invariant: write into a Vec");
            let response = String::from_utf8_lossy(&response);
            let status = if cfg!(feature = "vision") { 400 } else { 501 };
            assert!(
                response.starts_with(&format!("HTTP/1.1 {status} ")),
                "{response}"
            );
            assert!(response.contains("messages.content"), "{response}");
            if !cfg!(feature = "vision") {
                assert!(response.contains("--features vision"), "{response}");
            }
        }
    }

    #[test]
    fn rejects_chunked_and_ambiguous_framing() {
        for (headers, status) in [
            ("Transfer-Encoding: chunked\r\n", "501"),
            ("Transfer-Encoding: chunked\r\nContent-Length: 2\r\n", "400"),
            (
                "Content-Length: 2\r\nTransfer-Encoding: identity\r\n",
                "400",
            ),
            ("Content-Length: 2\r\nContent-Length: 2\r\n", "400"),
            ("Content-Length: 2\r\nContent-Length: 3\r\n", "400"),
            ("Content-Length: +2\r\n", "400"),
            ("Content-Length: 2, 2\r\n", "400"),
            ("Content-Length: \r\n", "400"),
        ] {
            let raw = format!(
                "POST /v1/audio/transcriptions/stream HTTP/1.1\r\n{headers}\r\n2\r\n{{}}\r\n0\r\n\r\n"
            );
            let error = read_request(&mut Cursor::new(raw.into_bytes()), far_deadline())
                .expect_err("invariant: framing rejected");
            let mut response = Vec::new();
            let _ = send_failure(&mut response, &error, false);
            let response = String::from_utf8_lossy(&response);
            assert!(
                response.starts_with(&format!("HTTP/1.1 {status} ")),
                "{headers}: {response}"
            );
        }
    }

    #[test]
    fn parses_request_with_body() {
        let raw = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}";
        let mut cursor = Cursor::new(raw.to_vec());

        let request = read_request(&mut cursor, far_deadline())
            .expect("invariant: request readable")
            .expect("invariant: request present");

        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/chat/completions");
        assert_eq!(request.body, b"{}");
    }

    #[test]
    fn chat_session_header_is_available_for_request_namespace() {
        let body = br#"{"model":"reti-35b","messages":[],"user":"body-user"}"#;
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nX-Saragossa-Session: header-user\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            str::from_utf8(body).expect("invariant: JSON test UTF-8")
        );
        let mut cursor = Cursor::new(raw.into_bytes());

        let request = read_request(&mut cursor, far_deadline())
            .expect("invariant: request readable")
            .expect("invariant: request present");
        let chat: ChatCompletionRequest =
            serde_json::from_slice(&request.body).expect("invariant: valid chat JSON");

        assert_eq!(
            chat.session_key(request.header(SESSION_HEADER)).as_deref(),
            Some("header-user")
        );
    }

    fn post(route: &str, body: &str) -> HttpRequest {
        let raw = format!(
            "POST {route} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        read_request(&mut Cursor::new(raw.into_bytes()), far_deadline())
            .expect("invariant: request readable")
            .expect("invariant: request present")
    }

    fn admit(request: &HttpRequest) -> Option<BatchChat> {
        batch_chat(request, 1024, |_| false)
    }

    /// Only streamed greedy chat requests with free text enter
    /// a batch; the rest keeps the solo path, which reports its errors.
    #[test]
    fn batch_chat_admits_only_streamed_greedy_text() {
        let chat = |extra: &str| {
            post(
                "/v1/chat/completions",
                &format!(r#"{{"model":"m","messages":[],"stream":true{extra}}}"#),
            )
        };

        let admitted = admit(&chat("")).expect("invariant: streamed greedy chat admitted");
        assert_eq!(admitted.model(), "m");
        assert!(!admitted.anthropic);
        assert!(admit(&chat(r#","temperature":0"#)).is_some());
        assert!(admit(&chat(r#","temperature":0.7"#)).is_none());
        assert!(admit(&chat(r#","response_format":{"type":"json_object"}"#)).is_none());
        assert!(admit(&chat(r#","max_tokens":0"#)).is_none());
        assert!(admit(&chat(r#","tool_choice":"required""#)).is_none());
        // Invalid: the solo path answers 400 without loading the model.
        assert!(admit(&chat(r#","max_tokens":1025"#)).is_none());
        assert!(admit(&chat(&format!(r#","stop":{:?}"#, vec![""; 17]))).is_none());
        // With a session: solo, to keep the block prefix cache.
        assert!(admit(&chat(r#","user":"alice""#)).is_none());
        assert!(admit(&post(
            "/v1/chat/completions",
            r#"{"model":"m","messages":[]}"#
        ))
        .is_none());
        assert!(admit(&post("/v1/chat/completions", "{")).is_none());
        assert!(admit(&post("/v1/embeddings", r#"{"model":"m","input":"x"}"#)).is_none());
    }

    /// With a session, the batch admits only what the solo path would serve with MTP, which
    /// already ignores the session: MTP model loaded, `stop` included.
    #[test]
    fn batch_chat_admits_session_only_when_solo_would_route_mtp() {
        let chat = |extra: &str| {
            post(
                "/v1/chat/completions",
                &format!(r#"{{"model":"m","messages":[],"stream":true,"user":"alice"{extra}}}"#),
            )
        };
        let mtp = |model: &str| model == "m";

        assert!(batch_chat(&chat(""), 1024, mtp).is_some());
        assert!(batch_chat(&chat(""), 1024, |_| false).is_none());
        assert!(batch_chat(&chat(r#","stop":"fin""#), 1024, mtp).is_some());
        assert!(batch_chat(&chat(r#","stop":"fin""#), 1024, |_| false).is_none());
        let body = r#"{"model":"m","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"x"}]}"#;
        let raw = format!(
            "POST /v1/messages HTTP/1.1\r\n{SESSION_HEADER}: s1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let anthropic = read_request(&mut Cursor::new(raw.into_bytes()), far_deadline())
            .expect("invariant: request readable")
            .expect("invariant: request present");
        assert!(batch_chat(&anthropic, 1024, |_| false).is_none());
        assert!(batch_chat(&anthropic, 1024, mtp).is_some());
    }

    #[test]
    fn batch_chat_admits_streamed_anthropic_messages() {
        let body = r#"{"model":"m","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"x"}]}"#;

        let admitted =
            admit(&post("/v1/messages", body)).expect("invariant: streamed Messages admitted");

        assert_eq!(admitted.model(), "m");
        assert!(admitted.anthropic);
        assert!(admit(&post("/v1/messages", &body.replace("true", "false"))).is_none());
    }

    #[test]
    fn bearer_auth_uses_authorization_header() {
        let request = HttpRequest {
            method: "GET".to_string(),
            path: "/v1/models".to_string(),
            endpoint: Route::Other,
            headers: vec![("authorization".to_string(), "Bearer secret".to_string())],
            body: Vec::new(),
        };

        assert!(is_authorized(&request, "secret"));
        assert!(!is_authorized(&request, "other"));
    }

    #[test]
    fn health_route_skips_bearer_without_leaking_models() {
        let args = ServeArgs::parse([
            "--model".to_string(),
            "alpha=/m/a".to_string(),
            "--model".to_string(),
            "beta=/m/b".to_string(),
        ])
        .expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let raw = b"GET /health HTTP/1.1\r\n\r\n";
        let mut stream = Cursor::new(raw.to_vec());

        handle_connection(&mut stream, &mut state, Some("secret"), far_deadline())
            .expect("invariant: health non authentifie");

        let response = String::from_utf8(stream.into_inner()).expect("invariant: reponse UTF-8");
        assert!(response.contains("HTTP/1.1 200 OK"));
        assert!(response.contains(r#""status":"ok""#));
        // The model list lives behind the bearer (/v1/models): the endpoint
        // exempt from auth must not repeat it.
        assert!(!response.contains("alpha"));
        assert!(!response.contains("models"));
    }

    #[test]
    fn ready_route_tracks_preloads_without_authentication() {
        use super::super::status::ModelLoad;

        let args = ServeArgs::parse(
            [
                "--model",
                "alpha=/nonexistent/a",
                "--model",
                "beta=/nonexistent/b",
                "--preload",
            ]
            .map(String::from),
        )
        .expect("invariant: valid args");
        let state = ServeState::new(&args);
        let front = Front {
            status: state.status(),
            ..Front::new(Some("secret".into()), state.model_ids())
        };
        let request = HttpRequest {
            method: "GET".into(),
            path: "/ready".into(),
            endpoint: Route::Other,
            headers: Vec::new(),
            body: Vec::new(),
        };
        let probe = |status| {
            let mut wire = Vec::new();
            route_front(&mut wire, &front, &request)
                .expect("invariant: front route")
                .expect("invariant: readiness reply");
            response_json(wire, status)
        };
        assert_eq!(probe(503)["reason"], "preloaded models are not all loaded");
        let mut first = ModelLoad::new(front.status.metrics(&args.models[0]));
        let mut second = ModelLoad::new(front.status.metrics(&args.models[1]));
        first.set_loaded(true);
        assert_eq!(probe(503)["status"], "not_ready");
        second.set_loaded(true);
        assert_eq!(probe(200), serde_json::json!({"status": "ready"}));
        first.set_loaded(false);
        assert_eq!(probe(503)["status"], "not_ready");
        // A replacement is lazy, even if the launch requested preload.
        let mut lazy = args.models[0].clone();
        lazy.path = "/nonexistent/replacement".into();
        front.status.configure(&[lazy], false, 1);
        assert_eq!(probe(200)["status"], "ready");
        front.status.configure(&[], false, 1);
        assert_eq!(probe(503)["reason"], "no models configured");
    }

    #[test]
    fn ready_route_accepts_configured_non_chat_models() {
        for (enabled, flag) in [
            (cfg!(feature = "decision"), "--decide-model"),
            (cfg!(feature = "decision"), "--systemone-model"),
            (cfg!(feature = "diar"), "--diar-model"),
            (cfg!(feature = "denoise"), "--enhance-model"),
            (cfg!(feature = "stt"), "--stt-model"),
            (cfg!(feature = "tts"), "--tts-model"),
            (cfg!(feature = "embed"), "--embed-model"),
        ] {
            if !enabled {
                continue;
            }
            for preload in [false, true] {
                let mut values = vec![flag, "/nonexistent/modality", "--backend", "cpu"];
                if preload {
                    values.push("--preload");
                }
                let args = ServeArgs::parse(values.into_iter().map(String::from))
                    .expect("invariant: compiled modality accepted");
                let mut state = ServeState::new(&args);
                let front = Front {
                    status: state.status(),
                    ..Front::new(Some("secret".into()), state.model_ids())
                };
                let request = HttpRequest {
                    method: "GET".into(),
                    path: "/ready".into(),
                    endpoint: Route::Other,
                    headers: Vec::new(),
                    body: Vec::new(),
                };
                for reload in [false, true] {
                    if reload {
                        state.set_models(&[]);
                    }
                    let mut wire = Vec::new();
                    route_front(&mut wire, &front, &request)
                        .expect("invariant: front route")
                        .expect("invariant: readiness reply");
                    assert_eq!(response_json(wire, 200)["status"], "ready", "{flag}");
                }
            }
        }
    }

    #[test]
    fn status_route_requires_bearer_and_reports_shared_model_counters() {
        use super::super::status::ModelLoad;
        use std::sync::atomic::Ordering;

        let directory = tempfile::tempdir().expect("invariant: temporary model");
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .expect("invariant: config written");
        let args = ServeArgs::parse([
            "--model".into(),
            format!("chat={}", directory.path().display()),
        ])
        .expect("invariant: valid args");
        let state = ServeState::new(&args);
        let front = Front {
            status: state.status(),
            ..Front::new(Some("secret".into()), state.model_ids())
        };
        let mut request = HttpRequest {
            method: "GET".into(),
            path: "/v1/status".into(),
            endpoint: Route::Other,
            headers: Vec::new(),
            body: Vec::new(),
        };
        let get = |request: &HttpRequest, status| {
            let mut wire = Vec::new();
            route_front(&mut wire, &front, request)
                .expect("invariant: front route")
                .expect("invariant: status reply");
            response_json(wire, status)
        };
        assert!(get(&request, 401).get("models").is_none());
        request
            .headers
            .push(("authorization".into(), "Bearer wrong".into()));
        get(&request, 401);
        request.headers[0].1 = "Bearer secret".into();
        let initial = get(&request, 200);
        assert_eq!(initial["version"], env!("CARGO_PKG_VERSION"));
        assert!(initial["uptime_seconds"].as_f64().is_some_and(|s| s >= 0.0));
        assert_eq!(initial["models"][0]["id"], "chat");
        assert_eq!(initial["models"][0]["family"], "qwen4");
        assert_eq!(initial["models"][0]["loaded"], false);
        assert_eq!(initial["models"][0]["engines"], 1);
        assert_eq!(initial["models"][0]["counters"]["requests"], 0);
        assert!(initial["models"][0]["speculation"].is_null());
        assert!(initial["models"][0]["counters"]
            .get("speculative")
            .is_none());
        assert!(initial["memory"].get("resident_bytes").is_some());
        assert!(initial["memory"]["headroom_bytes"].is_u64());
        assert!(!initial
            .to_string()
            .contains(&directory.path().display().to_string()));

        let metrics = front.status.metrics(&args.models[0]);
        let mut first = ModelLoad::new(metrics.clone());
        let mut second = ModelLoad::new(metrics.clone());
        first.set_loaded(true);
        second.set_loaded(true);
        drop(first);
        metrics.record(
            7,
            3,
            Some("dflash"),
            Some(&saragossa::SpeculativeStats {
                proposed: 4,
                accepted: 2,
                ..Default::default()
            }),
            Default::default(),
        );
        metrics.record(5, 1, Some("ar"), None, Default::default());
        front.connections.store(3, Ordering::Relaxed);
        front.waiting.store(2, Ordering::Relaxed);
        let status = get(&request, 200);
        assert_eq!(status["models"][0]["loaded"], true);
        assert_eq!(status["models"][0]["speculation"], "ar");
        assert_eq!(
            status["models"][0]["counters"],
            serde_json::json!({
                "requests": 2, "prompt_tokens": 12, "generated_tokens": 4,
                "speculative": {"proposed": 4, "accepted": 2},
            })
        );
        assert_eq!(status["admission"]["connections"]["in_use"], 3);
        assert_eq!(
            status["admission"]["connections"]["max"],
            saragossa::runtime_flags::serve_max_connections()
        );
        assert_eq!(status["admission"]["queue"]["depth"], 2);
        assert_eq!(
            status["admission"]["queue"]["max"],
            saragossa::runtime_flags::serve_queue_depth()
        );
        drop(second);
        assert_eq!(get(&request, 200)["models"][0]["loaded"], false);
    }

    #[test]
    fn bearer_still_protects_other_routes() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let raw = b"GET /v1/models HTTP/1.1\r\n\r\n";
        let mut stream = Cursor::new(raw.to_vec());

        handle_connection(&mut stream, &mut state, Some("secret"), far_deadline())
            .expect("invariant: erreur auth serialisee");

        let response = String::from_utf8(stream.into_inner()).expect("invariant: reponse UTF-8");
        assert!(response.contains("HTTP/1.1 401 Unauthorized"));
        assert!(response.contains("bearer authentication required"));
    }

    #[test]
    fn accepted_tcp_stream_gets_read_and_write_timeout() {
        let listener = match TcpListener::bind("127.0.0.1:0") {
            Ok(listener) => listener,
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => return,
            Err(error) => panic!("invariant: port local disponible: {error}"),
        };
        let addr = listener
            .local_addr()
            .expect("invariant: adresse listener disponible");
        let client = TcpStream::connect(addr).expect("invariant: connexion local possible");
        let (stream, _) = listener.accept().expect("invariant: accept local possible");
        let timeout = Duration::from_secs(7);

        configure_tcp_stream(&stream, timeout).expect("invariant: timeout TCP applicable");

        assert_eq!(
            stream
                .read_timeout()
                .expect("invariant: readable timeout TCP"),
            Some(timeout)
        );
        assert_eq!(
            stream
                .write_timeout()
                .expect("invariant: TCP write timeout readable"),
            Some(timeout)
        );
        drop(client);
    }

    #[cfg(unix)]
    #[test]
    fn unix_bind_is_private_and_restores_umask() -> std::io::Result<()> {
        // Isolate the process-wide mask from the other tests.
        const CHILD: &str = "SARAGOSSA_TEST_UMASK_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "serve::http::tests::unix_bind_is_private_and_restores_umask",
                ])
                .env(CHILD, "1")
                .output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("serve.sock");
        replace_umask(0);
        let listener = bind_unix(&path)?;
        assert_eq!(replace_umask(0o027), 0);
        assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o777, 0o600);
        assert_eq!(listener.local_addr()?.as_pathname(), Some(path.as_path()));
        assert!(bind_unix(&path).is_err());
        assert_eq!(replace_umask(0), 0o027);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn accepted_unix_stream_gets_read_and_write_timeout() {
        let (stream, peer) = UnixStream::pair().expect("invariant: paire Unix local possible");
        let timeout = Duration::from_secs(7);

        configure_unix_stream(&stream, timeout).expect("invariant: timeout Unix applicable");

        assert_eq!(
            stream
                .read_timeout()
                .expect("invariant: readable timeout Unix"),
            Some(timeout)
        );
        assert_eq!(
            stream
                .write_timeout()
                .expect("invariant: Unix write timeout readable"),
            Some(timeout)
        );
        drop(peer);
    }

    #[test]
    #[cfg(feature = "diar")]
    fn diarization_route_without_model_returns_400() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let mut wav = Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(&mut wav, spec).expect("invariant: in-memory WAV");
        writer.write_sample(0_i16).expect("invariant: valid sample");
        writer.finalize().expect("invariant: WAV finished");
        let mut body =
            b"--BND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n"
                .to_vec();
        body.extend_from_slice(&wav.into_inner());
        body.extend_from_slice(b"\r\n--BND--\r\n");
        let mut raw = format!("POST /v1/audio/diarization HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=BND\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
        raw.extend_from_slice(&body);
        let mut stream = Cursor::new(raw);
        let error = handle_connection(&mut stream, &mut state, None, far_deadline())
            .expect_err("invariant: unconfigured model");
        assert!(error.to_string().contains("diarization not configured"));
        let response = String::from_utf8_lossy(&stream.into_inner()).into_owned();
        assert!(response.contains("HTTP/1.1 400 Bad Request"));
        assert!(response.contains("--diar-model"));
    }

    #[test]
    fn missing_modalities_return_501_before_parsing_body() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        for (enabled, route, feature) in [
            (cfg!(feature = "stt"), "/v1/audio/transcriptions", "stt"),
            (
                cfg!(feature = "stt"),
                "/v1/audio/transcriptions/stream",
                "stt",
            ),
            (cfg!(feature = "diar"), "/v1/audio/diarization", "diar"),
            (cfg!(feature = "tts"), "/v1/audio/speech", "tts"),
            (cfg!(feature = "embed"), "/v1/embeddings", "embed"),
            (cfg!(feature = "denoise"), "/v1/audio/enhance", "denoise"),
        ] {
            if enabled {
                continue;
            }
            let mut wire = Vec::new();
            handle_job(&mut wire, &mut state, &post(route, "invalid body"))
                .expect("invariant: 501 reply written");
            let response = response_json(wire, 501);
            let message = response["error"]["message"]
                .as_str()
                .expect("invariant: message d'erreur JSON");
            assert!(
                message.contains(&format!("--features {feature}")),
                "{message}"
            );
        }
    }

    fn response_json(bytes: Vec<u8>, status: u16) -> serde_json::Value {
        let response = String::from_utf8(bytes).expect("invariant: UTF-8 reply");
        assert!(
            response.starts_with(&format!("HTTP/1.1 {status} ")),
            "{response}"
        );
        serde_json::from_str(
            response
                .split_once("\r\n\r\n")
                .expect("invariant: corps HTTP")
                .1,
        )
        .expect("invariant: JSON reply")
    }

    #[test]
    fn chat_rejects_multiple_choices_but_accepts_one_or_absent() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        for n in [None, Some(1), Some(2), Some(0)] {
            for streaming in [false, true] {
                let mut body =
                    serde_json::json!({"model":"missing", "messages":[], "stream":streaming});
                if let Some(n) = n {
                    body["n"] = n.into();
                }
                let request = post("/v1/chat/completions", &body.to_string());
                let mut response = Vec::new();
                handle_job(&mut response, &mut state, &request)
                    .expect_err("invariant: no model loaded");
                let rejected = n.is_some_and(|n| n != 1);
                let value = response_json(response, if rejected { 400 } else { 404 });
                if rejected {
                    assert_eq!(value["error"]["type"], "invalid_request_error");
                    assert_eq!(value["error"]["param"], "n");
                    assert!(batch_chat(&request, 4096, |_| false).is_none());
                } else {
                    assert_eq!(value["error"]["code"], "model_not_found");
                }
            }
        }
    }

    #[test]
    #[cfg(any(
        feature = "stt",
        feature = "tts",
        feature = "diar",
        feature = "embed",
        feature = "decision",
        feature = "denoise"
    ))]
    fn auxiliary_only_startup_keeps_llm_routes_explicitly_unavailable() {
        for flags in [
            #[cfg(feature = "decision")]
            vec!["--decide-model"],
            #[cfg(feature = "decision")]
            vec!["--systemone-model"],
            #[cfg(feature = "denoise")]
            vec!["--enhance-model"],
            #[cfg(feature = "diar")]
            vec!["--diar-model"],
            #[cfg(feature = "embed")]
            vec!["--embed-model"],
            #[cfg(feature = "stt")]
            vec!["--stt-model"],
            #[cfg(feature = "tts")]
            vec!["--tts-model"],
            #[cfg(all(feature = "stt", feature = "tts", feature = "embed"))]
            vec!["--stt-model", "--tts-model", "--embed-model"],
        ] {
            let mut args = ServeArgs::parse(
                flags
                    .into_iter()
                    .flat_map(|flag| [flag.to_string(), "unused".into()]),
            )
            .expect("invariant: valid auxiliary options");
            super::super::model_selection::select_if_missing(&mut args)
                .expect("invariant: no LLM selector for auxiliary models");
            super::super::model_selection::resolve_models(&mut args)
                .expect("invariant: no remote model to resolve");
            let mut state = ServeState::new(&args);
            state.preload().expect("invariant: no LLM to preload");
            assert!(state.model_ids().is_empty());
            for route in ["/v1/chat/completions", "/v1/messages"] {
                for streaming in [false, true] {
                    let request = post(
                        route,
                        &serde_json::json!({"model":"missing", "messages":[],
                        "max_tokens":1, "stream":streaming})
                        .to_string(),
                    );
                    let mut response = Vec::new();
                    let _ = handle_job(&mut response, &mut state, &request);
                    let value = response_json(response, 404);
                    assert!(value["error"]["message"]
                        .as_str()
                        .is_some_and(|s| s.contains("model not loaded")));
                    assert_eq!(value["error"]["code"], "model_not_found");
                    assert_eq!(value.get("type").is_some(), route == "/v1/messages");
                }
            }
        }
    }

    #[test]
    fn unknown_model_has_code_in_both_envelopes_before_streaming() {
        let args = ServeArgs::parse(["--model".into(), "known=unused".into()])
            .expect("invariant: model declared without loading");
        let mut state = ServeState::new(&args);
        for route in ["/v1/chat/completions", "/v1/messages"] {
            for streaming in [false, true] {
                let request = post(
                    route,
                    &serde_json::json!({"model":"missing", "messages":[],
                    "max_tokens":1, "stream":streaming})
                    .to_string(),
                );
                let mut response = Vec::new();
                let _ = handle_job(&mut response, &mut state, &request);
                let value = response_json(response, 404);
                assert_eq!(value["error"]["code"], "model_not_found");
                if route == "/v1/messages" {
                    assert_eq!(value["type"], "error");
                    assert_eq!(value["error"]["type"], "not_found_error");
                } else {
                    assert_eq!(value["error"]["type"], "invalid_request_error");
                    assert_eq!(value["error"]["param"], "model");
                    assert!(value.get("type").is_none());
                }
            }
        }
    }

    #[test]
    fn chat_request_above_max_tokens_cap_returns_400() {
        let args = ServeArgs::parse(["--max-tokens-cap".to_string(), "4".to_string()])
            .expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let body = br#"{"model":"reti-35b","messages":[],"max_tokens":5}"#;
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            str::from_utf8(body).expect("invariant: JSON test UTF-8")
        );
        let mut stream = Cursor::new(raw.into_bytes());

        let error = handle_connection(&mut stream, &mut state, None, far_deadline())
            .expect_err("invariant: max_tokens above the cap rejected");

        assert!(error.to_string().contains("server cap 4"));
        let response = String::from_utf8(stream.into_inner()).expect("invariant: UTF-8 reply");
        assert!(response.contains("HTTP/1.1 400 Bad Request"));
        assert!(response.contains("server cap 4"));
    }

    #[test]
    fn chat_json_schema_invalid_requests_return_400_before_model_loading() {
        for format in [
            serde_json::json!({"type":"json_schema"}),
            serde_json::json!({"type":"json_schema", "json_schema":{"name":"x", "schema":{"type":"object", "required":42}}}),
            serde_json::json!({"type":"json_schema", "json_schema":{"name":"x", "schema":{"type":"object", "properties":{"x":{"minimum":0}}}}}),
            serde_json::json!({"type":"json_schema", "json_schema":{"name":"x", "schema":{"type":"object"}, "strict":"true"}}),
        ] {
            let args = ServeArgs::parse(Vec::<String>::new()).expect("args");
            let mut state = ServeState::new(&args);
            let body =
                serde_json::json!({"model":"missing", "messages":[], "response_format":format})
                    .to_string();
            let raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let mut stream = Cursor::new(raw.into_bytes());
            handle_connection(&mut stream, &mut state, None, far_deadline())
                .expect_err("schema refused");
            let response = String::from_utf8(stream.into_inner()).expect("UTF-8");
            assert!(response.contains("HTTP/1.1 400 Bad Request"), "{response}");
            assert!(!response.contains("unknown model"), "{response}");
        }
    }

    #[test]
    #[cfg(feature = "tts")]
    fn audio_speech_route_without_model_returns_400() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let body = br#"{"model":"reti-tts","input":"Bonjour"}"#;
        let raw = format!(
            "POST /v1/audio/speech HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            str::from_utf8(body).expect("invariant: JSON test UTF-8")
        );
        let mut stream = Cursor::new(raw.into_bytes());

        let error = handle_connection(&mut stream, &mut state, None, far_deadline())
            .expect_err("invariant: unconfigured TTS rejected");

        assert!(error.to_string().contains("TTS not configured"));
        let response = String::from_utf8(stream.into_inner()).expect("invariant: UTF-8 reply");
        assert!(response.contains("HTTP/1.1 400 Bad Request"));
        assert!(response.contains("TTS not configured"));
    }

    #[test]
    #[cfg(feature = "stt")]
    fn audio_transcription_route_without_model_returns_400() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let boundary = "BND";
        let mut body = Vec::new();
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n",
        );
        body.extend_from_slice(b"RIFF0000WAVE");
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        let raw_head = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let mut raw = raw_head.into_bytes();
        raw.extend_from_slice(&body);
        let mut stream = Cursor::new(raw);

        let error = handle_connection(&mut stream, &mut state, None, far_deadline())
            .expect_err("invariant: unconfigured STT or WAV rejected");

        // The dummy WAV is rejected before the model loads: in both cases
        // the route is wired and returns a 400 error.
        let response = String::from_utf8_lossy(&stream.into_inner()).to_string();
        assert!(response.contains("HTTP/1.1 400 Bad Request"));
        assert!(error.to_string().contains("WAV") || error.to_string().contains("STT"));
    }

    #[test]
    #[cfg(feature = "embed")]
    fn embeddings_route_without_model_returns_400() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let body = br#"{"model":"e5","input":"bonjour"}"#;
        let raw = format!(
            "POST /v1/embeddings HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            str::from_utf8(body).expect("invariant: JSON test UTF-8")
        );
        let mut stream = Cursor::new(raw.into_bytes());

        let error = handle_connection(&mut stream, &mut state, None, far_deadline())
            .expect_err("invariant: unconfigured embeddings rejected");

        assert!(error.to_string().contains("embeddings not configured"));
        let response = String::from_utf8(stream.into_inner()).expect("invariant: UTF-8 reply");
        assert!(response.contains("HTTP/1.1 400 Bad Request"));
        assert!(response.contains("embeddings not configured"));
    }

    #[test]
    #[cfg(feature = "decision")]
    fn decision_routes_without_model_return_400() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        for (route, flag) in [
            ("/v1/decide", "--decide-model"),
            ("/v1/systemone", "--systemone-model"),
        ] {
            let body = r#"{"model":"m","state":"s","questions":{"q":{"type":"noul"}}}"#;
            let raw = format!(
                "POST {route} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let mut stream = Cursor::new(raw.into_bytes());
            let error = handle_connection(&mut stream, &mut state, None, far_deadline())
                .expect_err("invariant: unconfigured decision rejected");
            assert!(error.to_string().contains(flag), "{route}");
            let response = String::from_utf8(stream.into_inner()).expect("invariant: UTF-8 reply");
            assert!(response.contains("HTTP/1.1 400 Bad Request"), "{route}");
        }
    }

    #[test]
    fn anthropic_messages_errors_use_anthropic_shape() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let body = br#"{"model":"reti-35b","messages":[{"role":"user","content":"Bonjour"}]}"#;
        let raw = format!(
            "POST /v1/messages HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            str::from_utf8(body).expect("invariant: JSON test UTF-8")
        );
        let mut stream = Cursor::new(raw.into_bytes());

        handle_connection(&mut stream, &mut state, None, far_deadline())
            .expect("invariant: Anthropic error serialized");

        let response = String::from_utf8(stream.into_inner()).expect("invariant: UTF-8 reply");
        assert!(response.contains("HTTP/1.1 400 Bad Request"));
        let response_start = response
            .rfind("HTTP/1.1 400 Bad Request")
            .expect("invariant: HTTP reply present");
        let body = response[response_start..]
            .split_once("\r\n\r\n")
            .map(|(_, body)| body)
            .expect("invariant: HTTP body present");
        let value: serde_json::Value = serde_json::from_str(body).expect("invariant: JSON erreur");
        assert_eq!(value["type"], "error");
        assert_eq!(value["error"]["type"], "invalid_request_error");
        assert!(value["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("max_tokens")));
    }

    #[test]
    fn logit_bias_returns_400_before_model_loading() {
        for streaming in [false, true] {
            for bias in [
                serde_json::json!({"42": -100}),
                serde_json::json!({"42": 0}),
                serde_json::json!(false),
            ] {
                let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
                let mut state = ServeState::new(&args);
                let body = serde_json::json!({
                    "model": "modele-inexistant", "messages": [], "max_tokens": 1,
                    "stream": streaming, "logit_bias": bias
                })
                .to_string();
                let raw = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                let mut stream = Cursor::new(raw.into_bytes());
                handle_connection(&mut stream, &mut state, None, far_deadline())
                    .expect_err("invariant: unsupported bias");
                let response = String::from_utf8(stream.into_inner()).expect("invariant: UTF-8");
                let start = response
                    .rfind("HTTP/1.1 400 Bad Request")
                    .expect("invariant: HTTP 400");
                assert!(!response[start..].contains("text/event-stream"));
                let (_, body) = response[start..]
                    .split_once("\r\n\r\n")
                    .expect("invariant: corps HTTP");
                let value: serde_json::Value = serde_json::from_str(body).expect("invariant: JSON");
                assert_eq!(value["error"]["type"], "invalid_request_error");
                assert_eq!(value["error"]["param"], "logit_bias");
                assert!(value["error"]["message"]
                    .as_str()
                    .is_some_and(|message| message.contains("logit_bias")));
            }
        }
    }

    #[test]
    fn neutral_or_anthropic_logit_bias_reaches_model_lookup() {
        for route in ["/v1/chat/completions", "/v1/messages"] {
            for streaming in [false, true] {
                let mut biases = vec![
                    None,
                    Some(serde_json::json!(null)),
                    Some(serde_json::json!({})),
                ];
                if route == "/v1/messages" {
                    biases.extend([
                        Some(serde_json::json!({"42": -100})),
                        Some(serde_json::json!(false)),
                    ]);
                }
                for bias in biases {
                    let args =
                        ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
                    let mut state = ServeState::new(&args);
                    let mut body = serde_json::json!({
                        "model": "modele-inexistant", "messages": [], "max_tokens": 1,
                        "stream": streaming
                    });
                    if let Some(bias) = bias {
                        body["logit_bias"] = bias;
                    }
                    let body = body.to_string();
                    let raw = format!(
                        "POST {route} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    );
                    let mut stream = Cursor::new(raw.into_bytes());
                    let _ = handle_connection(&mut stream, &mut state, None, far_deadline());
                    let response =
                        String::from_utf8(stream.into_inner()).expect("invariant: UTF-8");
                    let start = response
                        .rfind("HTTP/1.1 404 Not Found")
                        .expect("invariant: model lookup reached");
                    let (_, body) = response[start..]
                        .split_once("\r\n\r\n")
                        .expect("invariant: corps HTTP");
                    let value: serde_json::Value =
                        serde_json::from_str(body).expect("invariant: JSON");
                    let message = value["error"]["message"]
                        .as_str()
                        .expect("invariant: message d'erreur");
                    assert!(message.contains("modele-inexistant"));
                    assert!(!message.contains("logit_bias"));
                }
            }
        }
    }

    #[test]
    fn unsupported_sampling_returns_permanent_400() {
        for (field, value) in [
            ("min_p", 0.1),
            ("presence_penalty", 0.5),
            ("frequency_penalty", -1.0),
            ("repetition_penalty", 1.1),
        ] {
            let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
            let mut state = ServeState::new(&args);
            let body = serde_json::json!({"model":"m", "messages":[], "max_tokens":1,
                field: value})
            .to_string();
            let raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let mut stream = Cursor::new(raw.into_bytes());
            let error = handle_connection(&mut stream, &mut state, None, far_deadline())
                .expect_err("invariant: unimplemented parameter");
            assert!(error.to_string().contains(field));
            let response = String::from_utf8(stream.into_inner()).expect("invariant: UTF-8");
            let start = response
                .rfind("HTTP/1.1 400 Bad Request")
                .expect("invariant: erreur permanente 400");
            let (_, body) = response[start..]
                .split_once("\r\n\r\n")
                .expect("invariant: corps HTTP");
            let value: serde_json::Value = serde_json::from_str(body).expect("invariant: JSON");
            assert_eq!(value["error"]["type"], "invalid_request_error");
        }
    }

    #[test]
    fn sse_identity_is_shared_by_text_reasoning_tools_finish_and_usage() {
        for flint in [false, true] {
            let mut bytes = Vec::new();
            let parser = flint.then(|| {
                ToolOutputParser::new(
                    super::super::tool_output::ToolFamily::Flint,
                    vec![serde_json::json!({
                        "type":"function", "function":{"name":"heure"}
                    })],
                    true,
                )
            });
            let mut sink = OpenAiSse::new(&mut bytes, parser, true);
            // A date independent of the clock reveals any chunk that
            // would recreate its metadata, without waiting in the test.
            sink.created = 42;
            let start = super::super::streaming::StreamingCompletionStart {
                model: "m".into(),
                prompt_tokens: 1,
                reused_prefix_tokens: 0,
                prefill: Duration::ZERO,
            };
            sink.event(CompletionStreamEvent::Start(&start))
                .expect("invariant: SSE start");
            let delta = if flint {
                "<think>raison</think>texte<tool_call>heure</tool_call>"
            } else {
                "texte"
            };
            sink.event(CompletionStreamEvent::Delta(delta))
                .expect("invariant: delta SSE");
            sink.finish(Ok(ServedCompletion {
                logprobs: None,
                model: "m".into(),
                content: String::new(),
                finish_reason: "stop",
                matched_stop: None,
                usage: super::super::protocol::Usage::new(1, 1),
                prompt_tokens: 1,
                reused_prefix_tokens: 0,
                timings: saragossa::GenerationTimings::default(),
                total: Duration::ZERO,
            }))
            .expect("invariant: fin SSE");
            let response = String::from_utf8(bytes).expect("invariant: SSE UTF-8");
            let frames: Vec<serde_json::Value> = response
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str(data).expect("invariant: chunk JSON"))
                .collect();
            assert_eq!(frames.len(), if flint { 6 } else { 4 });
            for chunk in &frames {
                assert_eq!(chunk["id"], frames[0]["id"]);
                assert_eq!(chunk["created"], 42);
            }
            if flint {
                assert!(frames
                    .iter()
                    .any(|c| c["choices"][0]["delta"]["reasoning_content"].is_string()));
                assert!(frames
                    .iter()
                    .any(|c| c["choices"][0]["delta"]["tool_calls"].is_array()));
            }
            assert_eq!(response.matches("data: [DONE]").count(), 1);
        }
    }

    #[test]
    fn openai_stream_converts_qwen_and_gemma_calls_without_leaking_markers() {
        use super::super::tool_output::ToolFamily;
        for (family, text) in [
            (ToolFamily::Qwen, "Avant <tool_call><function=weather><parameter=city>Paris</parameter></function></tool_call>"),
            (ToolFamily::Gemma4, "Avant <|tool_call>call:weather{city:<|\"|>Paris<|\"|>}<tool_call|>"),
        ] {
            let tools = vec![serde_json::json!({"type":"function","function":{"name":"weather","parameters":{"properties":{"city":{"type":"string"}}}}})];
            let expected = ToolOutputParser::new(family, tools.clone(), true).parse(text);
            let mut bytes = Vec::new();
            let mut sink = OpenAiSse::new(&mut bytes, Some(ToolOutputParser::new(family, tools, true)), false);
            let start = super::super::streaming::StreamingCompletionStart { model:"m".into(), prompt_tokens:7, reused_prefix_tokens:0, prefill:Duration::ZERO };
            sink.event(CompletionStreamEvent::Start(&start)).expect("start");
            for ch in text.chars() { sink.event(CompletionStreamEvent::Delta(&ch.to_string())).expect("delta"); }
            sink.finish(Ok(ServedCompletion {
 logprobs: None, model:"m".into(), content:text.into(), finish_reason:"stop", matched_stop:None, usage:super::super::protocol::Usage::new(7,3), prompt_tokens:7, reused_prefix_tokens:0, timings:saragossa::GenerationTimings::default(), total:Duration::ZERO })).expect("finish");
            let response = String::from_utf8(bytes).expect("utf8");
            let frames: Vec<serde_json::Value> = response.split_once("\r\n\r\n").expect("headers").1.split("\n\n").filter_map(|f| f.strip_prefix("data: ")).filter(|f| *f != "[DONE]").map(|f| serde_json::from_str(f).expect("frame")).collect();
            let content: String = frames.iter().filter_map(|f| f["choices"][0]["delta"]["content"].as_str()).collect();
            assert_eq!(content, expected.content);
            let calls: Vec<_> = frames.iter().filter_map(|f| f["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["function"]["arguments"], expected.tool_calls[0].function.arguments);
            assert_eq!(calls[0]["function"]["name"], "weather");
            assert_eq!(calls[0]["index"], 0);
            assert!(calls[0]["id"].as_str().is_some_and(|s| !s.is_empty()));
            assert_eq!(frames.last().expect("finish")["choices"][0]["finish_reason"], "tool_calls");
            assert!(frames.iter().all(|f| f["id"] == frames[0]["id"]));
        }
    }

    /// `stream_options.include_usage`: usage chunk between the final chunk
    /// and `[DONE]`; without the option, the stream stays unchanged.
    #[test]
    fn openai_sse_attaches_logprobs_to_content_and_flushes_the_rest() {
        let entry = |token: &str| LogprobEntry {
            token: token.into(),
            logprob: -0.5,
            bytes: token.as_bytes().to_vec(),
            top_logprobs: Vec::new(),
        };
        let mut bytes = Vec::new();
        let mut sink = OpenAiSse::new(&mut bytes, None, false);
        let start = super::super::streaming::StreamingCompletionStart {
            model: "m".into(),
            prompt_tokens: 1,
            reused_prefix_tokens: 0,
            prefill: Duration::ZERO,
        };
        sink.event(CompletionStreamEvent::Start(&start))
            .expect("invariant: start");
        let (first, held) = (entry("ok"), entry("<stop>"));
        sink.event(CompletionStreamEvent::Logprob(&first))
            .expect("invariant: logprob");
        sink.event(CompletionStreamEvent::Delta("ok"))
            .expect("invariant: delta");
        sink.event(CompletionStreamEvent::Logprob(&held))
            .expect("invariant: logprob retenu");
        sink.finish(Ok(ServedCompletion {
            logprobs: None,
            model: "m".into(),
            content: "ok".into(),
            finish_reason: "stop",
            matched_stop: None,
            usage: super::super::protocol::Usage::new(1, 2),
            prompt_tokens: 1,
            reused_prefix_tokens: 0,
            timings: saragossa::GenerationTimings::default(),
            total: Duration::ZERO,
        }))
        .expect("invariant: fin");
        let body = String::from_utf8(bytes).expect("invariant: UTF-8");
        let chunks: Vec<serde_json::Value> = body
            .split("\n\n")
            .filter_map(|frame| frame.split("data: ").nth(1))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).expect("invariant: JSON"))
            .collect();
        let logprobs: Vec<_> = chunks
            .iter()
            .map(|chunk| chunk["choices"][0].get("logprobs").cloned())
            .collect();
        assert_eq!(logprobs.len(), 4, "{body}");
        assert_eq!(logprobs[0], None, "role");
        assert_eq!(
            logprobs[1],
            Some(serde_json::json!({"content":[{"token":"ok","logprob":-0.5,
                "bytes":[111,107],"top_logprobs":[]}],"refusal":null}))
        );
        assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "");
        assert_eq!(
            logprobs[2]
                .as_ref()
                .map(|l| l["content"][0]["token"].clone()),
            Some(serde_json::json!("<stop>"))
        );
        assert_eq!(logprobs[3], None, "chunk final");
    }

    #[test]
    fn openai_sse_writes_usage_chunk_only_on_request() {
        let completion = || ServedCompletion {
            logprobs: None,
            model: "m".to_string(),
            content: "ok".to_string(),
            finish_reason: "stop",
            matched_stop: None,
            usage: super::super::protocol::Usage::new(7, 3),
            prompt_tokens: 7,
            reused_prefix_tokens: 2,
            timings: saragossa::GenerationTimings {
                prefill: Duration::from_millis(5),
                decode: Duration::from_millis(11),
                decode_tokens: 2,
            },
            total: Duration::from_millis(19),
        };
        let frames = |include_usage: bool| -> Vec<serde_json::Value> {
            let mut bytes = Vec::new();
            let mut sink = OpenAiSse::new(&mut bytes, None, include_usage);
            sink.created = 42;
            let start = super::super::streaming::StreamingCompletionStart {
                model: "m".into(),
                prompt_tokens: 7,
                reused_prefix_tokens: 0,
                prefill: Duration::ZERO,
            };
            sink.event(CompletionStreamEvent::Start(&start))
                .expect("invariant: in-memory HTTP start");
            sink.event(CompletionStreamEvent::Delta("ok"))
                .expect("invariant: in-memory delta");
            sink.finish(Ok(completion()))
                .expect("invariant: in-memory write");
            let response = String::from_utf8(bytes).expect("invariant: SSE UTF-8");
            assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
            assert!(response.contains("x-saragossa-decode-ms: 0\r\n"));
            assert!(response.ends_with("data: [DONE]\n\n"));
            response
                .split_once("\r\n\r\n")
                .expect("invariant: corps HTTP")
                .1
                .split("\n\n")
                .filter_map(|frame| frame.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str(data).expect("invariant: data JSON"))
                .collect()
        };

        let with_usage = frames(true);
        assert_eq!(with_usage.len(), 4);
        assert_eq!(with_usage[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(with_usage[1]["choices"][0]["delta"]["content"], "ok");
        assert_eq!(with_usage[2]["choices"][0]["finish_reason"], "stop");
        for chunk in &with_usage[..3] {
            assert_eq!(chunk.get("usage"), Some(&serde_json::Value::Null));
            assert!(chunk.get("timings").is_none());
            assert_eq!(chunk["id"], with_usage[3]["id"]);
            assert_eq!(chunk["created"], 42);
        }
        assert_eq!(with_usage[3]["created"], 42);
        assert_eq!(with_usage[3]["choices"], serde_json::json!([]));
        assert_eq!(with_usage[3]["usage"]["prompt_tokens"], 7);
        assert_eq!(with_usage[3]["usage"]["completion_tokens"], 3);
        assert_eq!(
            with_usage[3]["timings"],
            serde_json::json!({
                "prefill_ms": 5, "decode_ms": 11, "total_ms": 19,
                "prompt_tokens": 7, "generated_tokens": 3, "decode_tokens": 2,
                "reused_prefix_tokens": 2,
            })
        );
        assert_eq!(frames(false).len(), 3);
        assert!(frames(false)
            .iter()
            .all(|chunk| chunk.get("timings").is_none()));
        for chunk in [
            ChatCompletionChunk::role("m"),
            ChatCompletionChunk::content("m", "ok".into()),
            ChatCompletionChunk::reasoning("m", "r".into()),
        ] {
            let value = serde_json::to_value(chunk.with_usage_option(true))
                .expect("invariant: serializable chunk");
            assert_eq!(value.get("usage"), Some(&serde_json::Value::Null));
        }
        let non_stream: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"m","messages":[],"stream_options":{"include_usage":"ignored"}}"#,
        )
        .expect("invariant: non-streamed options ignored");
        assert!(non_stream.validate(1024).is_ok());
        assert!(!non_stream.include_usage());
        for (options, expected) in [
            ("", false),
            (r#", "stream_options": null"#, false),
            (r#", "stream_options": {}"#, false),
            (r#", "stream_options": {"include_usage": null}"#, false),
            (r#", "stream_options": {"include_usage": true}"#, true),
            (r#", "stream_options": {"include_usage": false}"#, false),
        ] {
            for stream in [false, true] {
                let http = post(
                    "/v1/chat/completions",
                    &format!(r#"{{"model":"m","messages":[],"stream":{stream}{options}}}"#),
                );
                let request = ChatCompletionRequest::parse(&http.body)
                    .expect("invariant: options tolerated over HTTP");
                assert!(request.validate(1024).is_ok());
                let chunks = frames(request.include_usage());
                assert_eq!(chunks.len(), if stream && expected { 4 } else { 3 });
                for chunk in &chunks[..3] {
                    assert_eq!(chunk.get("usage").is_some(), stream && expected);
                }
            }
        }
    }
}
