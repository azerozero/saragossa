//! `GET /v1/realtime`: WebSocket voice loop, a subset of the OpenAI GA
//! Realtime API (text and `audio/pcm`).
//!
//! saragossa is the server side of the loop: the client sends the microphone
//! PCM, the server detects turns (VAD), transcribes, generates and synthesizes.
//!
//! Threads: the WebSocket connection keeps its connection thread, which is the
//! only writer of the socket (session loop). A reader (second descriptor of the
//! socket) decodes frames, reads events, holds the input buffer and the VAD,
//! and pushes its messages into the session channel. Inferences are internal
//! jobs, each on its own lane: the transcription of a turn on the STT lane,
//! the streamed LLM on the main engine, then one clause at a time, in order, on
//! the TTS lane. Synthesis of clause k therefore overlaps the rest of the LLM.
//! Under `SARAGOSSA_SERVE_AUDIO_LANES=0` everything goes through the main
//! engine: the LLM finishes before the first clause, except with
//! `--engines N > 1`.
//!
//! Interruption: a `speech_started` during a response (if
//! `interrupt_response`) or `response.cancel` makes the turn stale; the decode
//! or synthesis in progress stops at the next token or batch, and
//! `response.done` is sent right away with `status: cancelled`.
//!
//! Limits: one LLM model per session (`?model=` or the first served), a
//! conversation memory bounded to [`MEMORY_TOKENS`] estimated tokens, no
//! tools, no text-only output, `conversation.item.truncate` cut at the
//! clause that was heard.

mod clauses;
mod events;
mod vad;

use std::collections::VecDeque;
use std::io::{self, Cursor, Read, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Duration;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};

use self::clauses::Clauses;
use self::events::{ClientEvent, SessionConfig, OUTPUT_RATE};
use self::vad::{InputBuffer, VadEvent};
use super::cancel::{TurnToken, Turns};
use super::dispatch::{EngineWork, Lane, ServeStream};
use super::enhance::pcm::loopback_origin;
use super::enhance::ws::{handshake, read_frame_max, valid_close, write_frame};
use super::error::{ServeError, ServeResult};
use super::http::{reply_on_error, send_error, HttpRequest};
use super::protocol::ChatCompletionRequest;
use super::state::ServeState;
use super::streaming::CompletionStreamEvent;

/// Socket idle timeout (for reads and writes).
const IDLE: Duration = Duration::from_secs(300);
/// Maximum client message (base64): about 65 s of 24 kHz PCM.
const MAX_MESSAGE: usize = 4 << 20;
/// Counted messages waiting for the session loop; beyond that, a job that
/// produces deltas cuts its response (client too slow) and the reader waits.
const CHANNEL: usize = 256;
/// Conversation memory, in estimated tokens.
const MEMORY_TOKENS: usize = 4096;
/// Minimum audio of an `input_audio_buffer.commit` (as in OpenAI).
const MIN_COMMIT_MS: u64 = 100;
const WHISPER_RATE: u32 = 16_000;

/// What the session asks of the engine: `ServeState` in production, a
/// simulated engine in tests.
trait Engine {
    fn transcribe(&mut self, audio: &[f32], language: &str) -> ServeResult<String>;
    fn complete(
        &mut self,
        chat: ChatCompletionRequest,
        on_delta: &mut dyn FnMut(&str) -> ServeResult<()>,
    ) -> ServeResult<()>;
    fn speak(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_audio: &mut dyn FnMut(&[f32]) -> saragossa::Result<()>,
    ) -> ServeResult<()>;
}

impl Engine for ServeState {
    fn transcribe(&mut self, audio: &[f32], language: &str) -> ServeResult<String> {
        self.audio_mut().transcribe(audio, language)
    }

    fn complete(
        &mut self,
        chat: ChatCompletionRequest,
        on_delta: &mut dyn FnMut(&str) -> ServeResult<()>,
    ) -> ServeResult<()> {
        self.complete_streaming(chat, None, |event| match event {
            CompletionStreamEvent::Delta(delta) => on_delta(delta),
            CompletionStreamEvent::Start(_)
            | CompletionStreamEvent::TerminalError(_)
            | CompletionStreamEvent::Logprob(_) => Ok(()),
        })
        .map(drop)
    }

    fn speak(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_audio: &mut dyn FnMut(&[f32]) -> saragossa::Result<()>,
    ) -> ServeResult<()> {
        use super::audio::SpeechSynthesis;
        let audio = self.audio_mut();
        // Same voice resolution (fallback included) and same budget as
        // `/v1/audio/speech`, hence the same PCM.
        audio.configure_voice(voice, None)?;
        audio
            .synthesize_streaming(text, super::audio::speech_max_frames(text), on_audio)
            .map(drop)
    }
}

type Work = Box<dyn FnOnce(&mut dyn Engine) + Send>;
/// Queues a job on the engine; `false` if the queue is full.
type Run<'a> = &'a dyn Fn(TurnToken, Lane, Work) -> bool;

/// Serves an already authenticated `GET /v1/realtime` connection.
pub(super) fn handle<S: ServeStream>(
    mut socket: S,
    request: &mut HttpRequest,
    models: &[String],
    submit: &dyn Fn(TurnToken, Lane, EngineWork) -> bool,
) -> ServeResult<()> {
    // A third-party page must not drive the local microphone and LLM.
    if request
        .header("origin")
        .is_some_and(|origin| !loopback_origin(origin))
    {
        return send_error(&mut socket, 403, "non-loopback WebSocket origin refused");
    }
    let accept = match handshake(request) {
        Ok(accept) => accept,
        Err(error) => return reply_on_error(&mut socket, Err(error)),
    };
    let model = query_model(request.query())
        .filter(|model| models.contains(model))
        .or_else(|| models.first().cloned());
    socket.configure(IDLE)?;
    let reader = socket
        .try_clone_stream()
        .map_err(|e| ServeError::io("realtime reader", e))?;
    let mut head = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n"
    );
    if let Some(protocol) = chosen_protocol(request.header("sec-websocket-protocol")) {
        head.push_str(&format!("Sec-WebSocket-Protocol: {protocol}\r\n"));
    }
    head.push_str("\r\n");
    socket
        .write_all(head.as_bytes())
        .and_then(|()| socket.flush())
        .map_err(|e| ServeError::io("handshake WS realtime", e))?;
    let reader = Cursor::new(request.take_prefix()).chain(reader);
    let run = |token: TurnToken, lane: Lane, work: Work| {
        submit(
            token,
            lane,
            Box::new(move |state: &mut ServeState| work(state as &mut dyn Engine)) as EngineWork,
        )
    };
    let outcome = serve_session(reader, &mut socket, model, &run);
    // Wakes the blocked reader; it also exits when the channel closes.
    socket.shutdown_stream();
    outcome
}

/// `?model=` of the OpenAI URL (`/v1/realtime?model=...`).
fn query_model(query: &str) -> Option<String> {
    query
        .split('&')
        .find_map(|pair| pair.strip_prefix("model="))
        .filter(|model| !model.is_empty())
        .map(str::to_owned)
}

/// Subprotocol sent back: `realtime` if offered. A key-carrying subprotocol
/// (`bearer.`, `openai-insecure-api-key.`) is never sent back; a browser must
/// therefore also offer `realtime`, like the OpenAI client.
fn chosen_protocol(offered: Option<&str>) -> Option<&'static str> {
    offered
        .unwrap_or("")
        .split(',')
        .any(|p| p.trim() == "realtime")
        .then_some("realtime")
}

/// Message to the session loop, from the reader or from an engine job.
enum Msg {
    Client(ClientEvent),
    SessionUpdated,
    SpeechStarted {
        item_id: String,
        audio_start_ms: u64,
    },
    SpeechStopped {
        item_id: String,
        audio_end_ms: u64,
    },
    /// Committed audio at 16 kHz; `respond`: automatic response (VAD).
    Committed {
        item_id: String,
        audio: Vec<f32>,
        respond: bool,
    },
    Cleared,
    Error {
        code: &'static str,
        message: String,
        event_id: Option<String>,
    },
    Pong(Vec<u8>),
    /// End of reading, with the close code to send back.
    Closed(u16),
    Transcribed {
        item_id: String,
        result: Result<String, String>,
    },
    Delta {
        seq: u64,
        text: String,
    },
    Completed {
        seq: u64,
        result: Result<(), String>,
    },
    Audio {
        seq: u64,
        pcm: Vec<u8>,
    },
    Spoken {
        seq: u64,
        result: Result<(), String>,
    },
}

/// Channel to the session. Unbounded, but counted messages (reader, LLM
/// deltas, audio) are capped at [`CHANNEL`] pending; job completions, which are
/// rare and small, are never refused or lost.
#[derive(Clone)]
struct Outbox {
    tx: Sender<(bool, Msg)>,
    pending: Arc<AtomicUsize>,
}

impl Outbox {
    /// Takes a slot among [`CHANNEL`], atomically; `false` if full.
    fn reserve(&self) -> bool {
        // NOTE: compare-exchange rather than `fetch_update`, like
        // `Reservation::acquire` (MSRV 1.85).
        let mut pending = self.pending.load(Ordering::Acquire);
        while pending < CHANNEL {
            match self.pending.compare_exchange_weak(
                pending,
                pending + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => pending = actual,
            }
        }
        false
    }

    /// Gives a slot back without going below zero: the session may have reset
    /// the counter to 0 between `reserve` and a refused `send`.
    fn release(&self) {
        let mut pending = self.pending.load(Ordering::Acquire);
        while pending > 0 {
            match self.pending.compare_exchange_weak(
                pending,
                pending - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => pending = actual,
            }
        }
    }

    /// Delta or audio from a job: refused if the session is behind
    /// (`WouldBlock`) or gone (`BrokenPipe`); the job then stops.
    fn try_stream(&self, msg: Msg) -> io::Result<()> {
        if !self.reserve() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "realtime client too slow, response cut",
            ));
        }
        if self.tx.send((true, msg)).is_err() {
            self.release();
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "realtime session closed",
            ));
        }
        Ok(())
    }

    /// Message from the reader: waits for a slot (backpressure on the
    /// client); `false` if the session is gone.
    ///
    /// ponytail: polls every 5 ms; use a `Condvar` if the reader latency under
    /// backpressure matters.
    fn send_waiting(&self, msg: Msg) -> bool {
        while !self.reserve() {
            thread::sleep(Duration::from_millis(5));
        }
        if self.tx.send((true, msg)).is_err() {
            self.release();
            return false;
        }
        true
    }

    /// Job completion: always delivered while the session lives.
    fn send_final(&self, msg: Msg) {
        let _ = self.tx.send((false, msg));
    }
}

/// Result of an engine job: sent once, or `fallback` if the job panics midway
/// (created at the start of the job, on the engine thread).
struct Reply {
    tx: Outbox,
    fallback: Option<Msg>,
}

impl Reply {
    fn new(tx: Outbox, fallback: Msg) -> Self {
        Self {
            tx,
            fallback: Some(fallback),
        }
    }

    fn send(mut self, msg: Msg) {
        self.fallback = None;
        self.tx.send_final(msg);
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        if let Some(msg) = self.fallback.take() {
            self.tx.send_final(msg);
        }
    }
}

/// `prefix_n` identifiers, unique per session.
#[derive(Default)]
struct Ids(AtomicU64);

impl Ids {
    fn next(&self, prefix: &str) -> String {
        format!("{prefix}_{}", self.0.fetch_add(1, Ordering::Relaxed) + 1)
    }
}

fn lock(config: &Mutex<SessionConfig>) -> MutexGuard<'_, SessionConfig> {
    config.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Starts the reader, then runs the session loop until close.
fn serve_session<R, W>(
    reader: R,
    out: &mut W,
    model: Option<String>,
    run: Run<'_>,
) -> ServeResult<()>
where
    R: Read + Send + 'static,
    W: Write,
{
    let (tx, rx) = channel();
    let tx = Outbox {
        tx,
        pending: Arc::new(AtomicUsize::new(0)),
    };
    let config = Arc::new(Mutex::new(SessionConfig::new(model)));
    let ids = Arc::new(Ids::default());
    {
        let (tx, config, ids) = (tx.clone(), Arc::clone(&config), Arc::clone(&ids));
        thread::Builder::new()
            .name("saragossa-realtime-read".to_string())
            .spawn(move || read_loop(reader, &tx, &config, &ids))
            .map_err(|e| ServeError::io("realtime reader thread", e))?;
    }
    let turns = Turns::default();
    let mut session = Session {
        id: ids.next("sess"),
        out,
        config,
        ids,
        turns: turns.clone(),
        tx,
        run,
        memory: Memory::default(),
        response: None,
        seq: 0,
        transcribing: 0,
        auto_respond: false,
        manual_respond: false,
        last_item: None,
    };
    let outcome = session.run(&rx);
    turns.close();
    // Unblocks a reader waiting for a slot: its next send fails.
    session.tx.pending.store(0, Ordering::Release);
    drop(rx);
    outcome
}

/// Reads client frames until close or an error.
fn read_loop(mut reader: impl Read, tx: &Outbox, config: &Mutex<SessionConfig>, ids: &Ids) {
    let mut input = InputBuffer::default();
    let mut speech_item = None;
    let mut message = Vec::new();
    let mut fragmented = false;
    let code = loop {
        let (fin, opcode, bytes) = match read_frame_max(&mut reader, MAX_MESSAGE) {
            Ok(frame) => frame,
            Err((code, error)) => {
                break match error.kind() {
                    io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::TimedOut
                    | io::ErrorKind::WouldBlock => 1001,
                    _ => code,
                }
            }
        };
        match opcode {
            8 => {
                break match bytes.get(..2) {
                    _ if !valid_close(&bytes) => 1002,
                    Some(code) => u16::from_be_bytes([code[0], code[1]]),
                    None => 1000,
                }
            }
            9 => {
                if !tx.send_waiting(Msg::Pong(bytes)) {
                    return;
                }
                continue;
            }
            10 => continue,
            1 if !fragmented => message = bytes,
            0 if fragmented => message.extend(bytes),
            // Binary or invalid fragmentation.
            _ => break 1002,
        }
        fragmented = !fin;
        if message.len() > MAX_MESSAGE {
            break 1009;
        }
        if fin {
            let msgs = on_text(&message, &mut input, &mut speech_item, config, ids);
            message.clear();
            for msg in msgs {
                if !tx.send_waiting(msg) {
                    return;
                }
            }
        }
    };
    tx.send_final(Msg::Closed(code));
}

/// Handles a client event on the reader side: audio and configuration here,
/// the rest goes to the session.
fn on_text(
    text: &[u8],
    input: &mut InputBuffer,
    speech_item: &mut Option<String>,
    config: &Mutex<SessionConfig>,
    ids: &Ids,
) -> Vec<Msg> {
    let invalid = |message: String| Msg::Error {
        code: "invalid_event",
        message,
        event_id: None,
    };
    let event = match events::parse_client(text) {
        Ok(event) => event,
        Err(error) => {
            return vec![Msg::Error {
                code: "invalid_event",
                message: error.message,
                event_id: error.event_id,
            }]
        }
    };
    match event {
        ClientEvent::SessionUpdate { session } => match lock(config).apply(*session) {
            Ok(()) => vec![Msg::SessionUpdated],
            Err(message) => vec![invalid(message)],
        },
        ClientEvent::Append { audio } => {
            let (rate, vad) = {
                let config = lock(config);
                (config.input_rate, config.turn_detection)
            };
            let samples = match decode_pcm16(&audio) {
                Ok(samples) => samples,
                Err(message) => return vec![invalid(message)],
            };
            let transitions = match input.push(&samples, rate, vad) {
                Ok(transitions) => transitions,
                Err(message) => return vec![invalid(message.to_string())],
            };
            let respond = vad.is_some_and(|vad| vad.create_response);
            let mut msgs = Vec::new();
            for transition in transitions {
                match transition {
                    VadEvent::Started { audio_start_ms } => {
                        let item_id = ids.next("item");
                        *speech_item = Some(item_id.clone());
                        msgs.push(Msg::SpeechStarted {
                            item_id,
                            audio_start_ms,
                        });
                    }
                    VadEvent::Stopped {
                        audio_end_ms,
                        audio,
                    } => {
                        let item_id = speech_item.take().unwrap_or_else(|| ids.next("item"));
                        msgs.push(Msg::SpeechStopped {
                            item_id: item_id.clone(),
                            audio_end_ms,
                        });
                        msgs.push(committed(item_id, &audio, rate, respond));
                    }
                }
            }
            msgs
        }
        ClientEvent::Commit {} => {
            if input.buffered_ms() < MIN_COMMIT_MS {
                return vec![Msg::Error {
                    code: "input_audio_buffer_commit_empty",
                    message: format!("input audio buffer below {MIN_COMMIT_MS} ms"),
                    event_id: None,
                }];
            }
            let item_id = speech_item.take().unwrap_or_else(|| ids.next("item"));
            let rate = input.rate();
            vec![committed(item_id, &input.take(), rate, false)]
        }
        ClientEvent::Clear {} => {
            input.clear();
            *speech_item = None;
            vec![Msg::Cleared]
        }
        other => vec![Msg::Client(other)],
    }
}

/// Committed audio, resampled to 16 kHz for Whisper.
fn committed(item_id: String, audio: &[f32], rate: u32, respond: bool) -> Msg {
    match saragossa::wire_audio::downsample(audio, rate, WHISPER_RATE) {
        Ok(audio) => Msg::Committed {
            item_id,
            audio,
            respond,
        },
        Err(error) => Msg::Error {
            code: "invalid_event",
            message: error.0,
            event_id: None,
        },
    }
}

/// Base64 mono s16le PCM to f32, scaled like the WAV decoder of
/// `/v1/audio/transcriptions` (same PCM, same transcription).
fn decode_pcm16(audio: &str) -> Result<Vec<f32>, String> {
    let bytes = STANDARD
        .decode(audio)
        .map_err(|e| format!("invalid base64 audio: {e}"))?;
    if bytes.len() % 2 != 0 {
        return Err("PCM16 expected: odd number of bytes".to_string());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / f32::from(i16::MAX))
        .collect())
}

/// Conversation item kept for the following turns.
struct Entry {
    id: String,
    role: String,
    text: String,
    /// Audio end (ms) and text length of each synthesized clause.
    cuts: Vec<(u64, usize)>,
}

/// Bounded history: the oldest items go first.
#[derive(Default)]
struct Memory {
    items: VecDeque<Entry>,
}

impl Memory {
    fn push(&mut self, id: String, role: &str, text: String, cuts: Vec<(u64, usize)>) {
        self.items.push_back(Entry {
            id,
            role: role.to_string(),
            text,
            cuts,
        });
        while self.items.len() > 1 && self.tokens() > MEMORY_TOKENS {
            self.items.pop_front();
        }
    }

    // ponytail: estimate of 3 bytes per token, no tokenizer on this thread;
    // count with the model tokenizer if the bound must be exact.
    fn tokens(&self) -> usize {
        self.items.iter().map(|e| e.text.len().div_ceil(3)).sum()
    }

    /// Cuts an assistant item at the last finished clause before `audio_end_ms`.
    fn truncate(&mut self, id: &str, audio_end_ms: u64) -> bool {
        let Some(entry) = self
            .items
            .iter_mut()
            .find(|entry| entry.id == id && entry.role == "assistant")
        else {
            return false;
        };
        let cut = entry
            .cuts
            .iter()
            .take_while(|(end, _)| *end <= audio_end_ms)
            .last()
            .map_or(0, |(_, cut)| *cut);
        if cut < entry.text.len() {
            entry.text.truncate(cut);
            entry.cuts.retain(|(_, len)| *len <= cut);
        }
        true
    }

    fn chat(&self, config: &SessionConfig, model: String) -> ServeResult<ChatCompletionRequest> {
        let mut messages = Vec::new();
        if !config.instructions.is_empty() {
            messages.push(json!({"role": "system", "content": config.instructions}));
        }
        messages.extend(
            self.items
                .iter()
                .filter(|entry| !entry.text.trim().is_empty())
                .map(|entry| json!({"role": entry.role, "content": entry.text})),
        );
        let mut body = json!({"model": model, "messages": messages, "stream": true});
        if let Some(temperature) = config.temperature {
            body["temperature"] = json!(temperature);
        }
        if let Some(max_tokens) = config.max_output_tokens {
            body["max_tokens"] = json!(max_tokens);
        }
        serde_json::from_value(body).map_err(|e| ServeError::json("realtime chat request", e))
    }
}

/// Response in progress.
struct Response {
    seq: u64,
    id: String,
    item_id: String,
    clauses: Clauses,
    queue: VecDeque<String>,
    /// LLM finished.
    completed: bool,
    /// A clause is being synthesized.
    speaking: bool,
    /// Text of the clauses sent as `output_audio_transcript.delta`.
    transcript: String,
    cuts: Vec<(u64, usize)>,
    samples: u64,
}

/// Session loop, the only writer of the socket.
struct Session<'a, W> {
    id: String,
    out: &'a mut W,
    config: Arc<Mutex<SessionConfig>>,
    ids: Arc<Ids>,
    turns: Turns,
    tx: Outbox,
    run: Run<'a>,
    memory: Memory,
    response: Option<Response>,
    seq: u64,
    /// Transcriptions in progress: a requested response waits for them.
    transcribing: usize,
    auto_respond: bool,
    manual_respond: bool,
    last_item: Option<String>,
}

impl<W: Write> Session<'_, W> {
    fn run(&mut self, rx: &Receiver<(bool, Msg)>) -> ServeResult<()> {
        let session = lock(&self.config).to_json(&self.id);
        self.send(json!({"type": "session.created", "session": session}))?;
        loop {
            let Ok((counted, msg)) = rx.recv() else {
                return Ok(());
            };
            if counted {
                self.tx.release();
            }
            match msg {
                Msg::Closed(code) => {
                    let _ = write_frame(self.out, 8, &code.to_be_bytes());
                    return Ok(());
                }
                Msg::Pong(bytes) => write_frame(self.out, 10, &bytes)?,
                msg => self.on_message(msg)?,
            }
        }
    }

    fn send(&mut self, mut event: Value) -> ServeResult<()> {
        if let Some(fields) = event.as_object_mut() {
            fields.insert("event_id".to_string(), json!(self.ids.next("event")));
        }
        let text = serde_json::to_vec(&event).map_err(|e| ServeError::json("realtime event", e))?;
        write_frame(self.out, 1, &text)
    }

    fn error(&mut self, code: &str, message: &str) -> ServeResult<()> {
        self.send(events::error(code, message, None))
    }

    fn is_current(&self, seq: u64) -> bool {
        self.response.as_ref().is_some_and(|r| r.seq == seq)
    }

    fn on_message(&mut self, msg: Msg) -> ServeResult<()> {
        match msg {
            Msg::Client(event) => self.on_client(event),
            Msg::SessionUpdated => {
                let session = lock(&self.config).to_json(&self.id);
                self.send(json!({"type": "session.updated", "session": session}))
            }
            Msg::SpeechStarted {
                item_id,
                audio_start_ms,
            } => {
                self.send(json!({"type": "input_audio_buffer.speech_started",
                    "audio_start_ms": audio_start_ms, "item_id": item_id}))?;
                let interrupt = lock(&self.config)
                    .turn_detection
                    .is_some_and(|d| d.interrupt_response);
                if interrupt {
                    self.cancel_response("turn_detected")?;
                }
                Ok(())
            }
            Msg::SpeechStopped {
                item_id,
                audio_end_ms,
            } => self.send(json!({"type": "input_audio_buffer.speech_stopped",
                "audio_end_ms": audio_end_ms, "item_id": item_id})),
            Msg::Committed {
                item_id,
                audio,
                respond,
            } => {
                self.send(json!({"type": "input_audio_buffer.committed",
                    "previous_item_id": self.last_item, "item_id": item_id}))?;
                self.last_item = Some(item_id.clone());
                self.auto_respond |= respond;
                self.transcribe(item_id, audio)
            }
            Msg::Cleared => self.send(json!({"type": "input_audio_buffer.cleared"})),
            Msg::Error {
                code,
                message,
                event_id,
            } => self.send(events::error(code, &message, event_id.as_deref())),
            Msg::Transcribed { item_id, result } => {
                self.transcribing = self.transcribing.saturating_sub(1);
                match result {
                    Ok(text) => {
                        self.send(
                            json!({"type": "conversation.item.input_audio_transcription.completed",
                            "item_id": item_id, "content_index": 0, "transcript": text}),
                        )?;
                        if text.trim().is_empty() {
                            // Noise mistaken for speech: no automatic response.
                            self.auto_respond = false;
                        } else {
                            self.memory.push(item_id, "user", text, Vec::new());
                        }
                    }
                    Err(message) => {
                        self.auto_respond = false;
                        self.send(json!({"type": "conversation.item.input_audio_transcription.failed",
                            "item_id": item_id, "content_index": 0,
                            "error": {"type": "transcription_error", "code": null, "message": message}}))?;
                    }
                }
                if self.transcribing == 0 && (self.auto_respond || self.manual_respond) {
                    self.auto_respond = false;
                    self.manual_respond = false;
                    self.start_response()?;
                }
                Ok(())
            }
            Msg::Delta { seq, text } if self.is_current(seq) => {
                if let Some(r) = self.response.as_mut() {
                    let clauses = r.clauses.push(&text);
                    r.queue.extend(clauses);
                }
                self.pump()
            }
            Msg::Completed { seq, result } if self.is_current(seq) => match result {
                Ok(()) => {
                    if let Some(r) = self.response.as_mut() {
                        r.completed = true;
                        let rest = r.clauses.finish();
                        r.queue.extend(rest);
                    }
                    self.pump()
                }
                Err(message) => self.fail(&message),
            },
            Msg::Audio { seq, pcm } if self.is_current(seq) => {
                let Some(r) = self.response.as_mut() else {
                    return Ok(());
                };
                r.samples += pcm.len() as u64 / 2;
                let event = json!({"type": "response.output_audio.delta",
                    "response_id": r.id, "item_id": r.item_id, "output_index": 0,
                    "content_index": 0, "delta": STANDARD.encode(&pcm)});
                self.send(event)
            }
            Msg::Spoken { seq, result } if self.is_current(seq) => match result {
                Ok(()) => {
                    if let Some(r) = self.response.as_mut() {
                        r.speaking = false;
                        r.cuts.push((
                            r.samples * 1000 / u64::from(OUTPUT_RATE),
                            r.transcript.len(),
                        ));
                    }
                    self.pump()
                }
                Err(message) => self.fail(&message),
            },
            // Message from a stale turn (interrupted or finished).
            Msg::Delta { .. } | Msg::Completed { .. } | Msg::Audio { .. } | Msg::Spoken { .. } => {
                Ok(())
            }
            Msg::Pong(_) | Msg::Closed(_) => Ok(()),
        }
    }

    fn on_client(&mut self, event: ClientEvent) -> ServeResult<()> {
        match event {
            ClientEvent::ItemCreate { item } => {
                let text = match item.text() {
                    Ok(text) => text,
                    Err(message) => return self.error("invalid_event", &message),
                };
                let id = item.id.clone().unwrap_or_else(|| self.ids.next("item"));
                let kind = if item.role == "assistant" {
                    "output_text"
                } else {
                    "input_text"
                };
                let object = json!({"id": id, "object": "realtime.item", "type": "message",
                    "role": item.role, "status": "completed",
                    "content": [{"type": kind, "text": text}]});
                self.memory.push(id.clone(), &item.role, text, Vec::new());
                let previous = self.last_item.replace(id);
                self.send(json!({"type": "conversation.item.added",
                    "previous_item_id": previous, "item": object}))?;
                self.send(json!({"type": "conversation.item.done",
                    "previous_item_id": previous, "item": object}))
            }
            ClientEvent::ResponseCreate {} => {
                if self.transcribing > 0 {
                    self.manual_respond = true;
                    return Ok(());
                }
                self.start_response()
            }
            ClientEvent::ResponseCancel {} => self.cancel_response("client_cancelled"),
            ClientEvent::ItemTruncate {
                item_id,
                content_index,
                audio_end_ms,
            } => {
                if !self.memory.truncate(&item_id, audio_end_ms) {
                    return self.error("item_not_found", "unknown assistant item");
                }
                self.send(
                    json!({"type": "conversation.item.truncated", "item_id": item_id,
                    "content_index": content_index, "audio_end_ms": audio_end_ms}),
                )
            }
            // Handled by the reader.
            ClientEvent::SessionUpdate { .. }
            | ClientEvent::Append { .. }
            | ClientEvent::Commit {}
            | ClientEvent::Clear {} => Ok(()),
        }
    }

    fn transcribe(&mut self, item_id: String, audio: Vec<f32>) -> ServeResult<()> {
        let language = lock(&self.config).language.clone();
        let tx = self.tx.clone();
        let job_item = item_id.clone();
        let work: Work = Box::new(move |engine: &mut dyn Engine| {
            let reply = Reply::new(
                tx,
                Msg::Transcribed {
                    item_id: job_item.clone(),
                    result: Err("transcription interrupted".to_string()),
                },
            );
            let result = engine
                .transcribe(&audio, &language)
                .map_err(|e| e.to_string());
            reply.send(Msg::Transcribed {
                item_id: job_item,
                result,
            });
        });
        if !(self.run)(self.turns.session_token(), Lane::Stt, work) {
            return self.error("queue_full", "inference queue full, turn ignored");
        }
        self.transcribing += 1;
        Ok(())
    }

    fn start_response(&mut self) -> ServeResult<()> {
        if self.response.is_some() {
            return self.error(
                "conversation_already_has_active_response",
                "a response is already in progress",
            );
        }
        let config = lock(&self.config).clone();
        let Some(model) = config.model.clone() else {
            return self.error("model_not_found", "no LLM model served");
        };
        let chat = match self.memory.chat(&config, model) {
            Ok(chat) => chat,
            Err(error) => return self.error("server_error", &error.to_string()),
        };
        self.seq += 1;
        let seq = self.seq;
        let response = Response {
            seq,
            id: self.ids.next("resp"),
            item_id: self.ids.next("item"),
            clauses: Clauses::default(),
            queue: VecDeque::new(),
            completed: false,
            speaking: false,
            transcript: String::new(),
            cuts: Vec::new(),
            samples: 0,
        };
        let created = events::response(&response.id, "in_progress", None, &response.item_id, None);
        self.response = Some(response);
        self.send(json!({"type": "response.created", "response": created}))?;
        let (id, item_id) = self
            .response
            .as_ref()
            .map(|r| (r.id.clone(), r.item_id.clone()))
            .unwrap_or_default();
        self.send(
            json!({"type": "response.output_item.added", "response_id": id,
            "output_index": 0, "item": events::assistant_item(&item_id, "in_progress", None)}),
        )?;
        self.send(
            json!({"type": "response.content_part.added", "response_id": id,
            "item_id": item_id, "output_index": 0, "content_index": 0,
            "part": {"type": "output_audio", "transcript": ""}}),
        )?;
        let token = self.turns.token();
        let tx = self.tx.clone();
        let check = token.clone();
        let work: Work = Box::new(move |engine: &mut dyn Engine| {
            let reply = Reply::new(
                tx.clone(),
                Msg::Completed {
                    seq,
                    result: Err("generation interrupted".to_string()),
                },
            );
            let result = engine.complete(chat, &mut |delta| {
                check.check()?;
                tx.try_stream(Msg::Delta {
                    seq,
                    text: delta.to_owned(),
                })
                .map_err(|e| ServeError::io("/v1/realtime", e))
            });
            reply.send(Msg::Completed {
                seq,
                result: result.map_err(|e| e.to_string()),
            });
        });
        if !(self.run)(token, Lane::Main, work) {
            return self.queue_full();
        }
        Ok(())
    }

    /// Starts the next clause if none is being synthesized; finishes the
    /// response when the LLM and the clauses are exhausted.
    fn pump(&mut self) -> ServeResult<()> {
        let Some(mut r) = self.response.take() else {
            return Ok(());
        };
        while !r.speaking {
            let Some(clause) = r.queue.pop_front() else {
                break;
            };
            r.transcript.push_str(&clause);
            self.send(json!({"type": "response.output_audio_transcript.delta",
                "response_id": r.id, "item_id": r.item_id, "output_index": 0,
                "content_index": 0, "delta": clause}))?;
            let text = clause.trim();
            if text.is_empty() {
                continue;
            }
            if !self.speak(r.seq, text.to_string()) {
                self.response = Some(r);
                return self.queue_full();
            }
            r.speaking = true;
        }
        if r.completed && !r.speaking && r.queue.is_empty() {
            return self.finish(r, "completed", None);
        }
        self.response = Some(r);
        Ok(())
    }

    fn speak(&mut self, seq: u64, text: String) -> bool {
        let voice = lock(&self.config).voice.clone();
        let token = self.turns.token();
        let check = token.clone();
        let tx = self.tx.clone();
        let work: Work = Box::new(move |engine: &mut dyn Engine| {
            let reply = Reply::new(
                tx.clone(),
                Msg::Spoken {
                    seq,
                    result: Err("synthesis interrupted".to_string()),
                },
            );
            let result = engine.speak(&text, voice.as_deref(), &mut |samples| {
                check.check_infer()?;
                let pcm = samples
                    .iter()
                    .flat_map(|&s| super::audio::pcm_i16(s).to_le_bytes())
                    .collect();
                tx.try_stream(Msg::Audio { seq, pcm })
                    .map_err(|source| saragossa::InferError::Io {
                        path: std::path::PathBuf::from("/v1/realtime"),
                        source,
                    })
            });
            reply.send(Msg::Spoken {
                seq,
                result: result.map_err(|e| e.to_string()),
            });
        });
        (self.run)(token, Lane::Tts, work)
    }

    fn queue_full(&mut self) -> ServeResult<()> {
        self.error("queue_full", "inference queue full, response dropped")?;
        self.abort("failed", None)
    }

    fn fail(&mut self, message: &str) -> ServeResult<()> {
        self.error("server_error", message)?;
        self.abort("failed", None)
    }

    fn cancel_response(&mut self, reason: &str) -> ServeResult<()> {
        self.abort("cancelled", Some(reason))
    }

    /// Ends the response in progress before the LLM or the clauses finish.
    fn abort(&mut self, status: &str, reason: Option<&str>) -> ServeResult<()> {
        let Some(r) = self.response.take() else {
            return Ok(());
        };
        // Jobs still queued or running see their turn become stale.
        self.turns.cancel();
        self.finish(r, status, reason)
    }

    fn finish(&mut self, r: Response, status: &str, reason: Option<&str>) -> ServeResult<()> {
        if status == "completed" {
            self.send(
                json!({"type": "response.output_audio.done", "response_id": r.id,
                "item_id": r.item_id, "output_index": 0, "content_index": 0}),
            )?;
            self.send(json!({"type": "response.output_audio_transcript.done",
                "response_id": r.id, "item_id": r.item_id, "output_index": 0,
                "content_index": 0, "transcript": r.transcript}))?;
        }
        // Interrupted: the memory keeps the fully synthesized clauses.
        let heard = if status == "completed" {
            r.transcript.len()
        } else {
            r.cuts.last().map_or(0, |(_, len)| *len)
        };
        let text = r.transcript[..heard].to_string();
        self.send(
            json!({"type": "response.content_part.done", "response_id": r.id,
            "item_id": r.item_id, "output_index": 0, "content_index": 0,
            "part": {"type": "output_audio", "transcript": text}}),
        )?;
        self.send(
            json!({"type": "response.output_item.done", "response_id": r.id,
            "output_index": 0, "item": events::assistant_item(&r.item_id, status, Some(&text))}),
        )?;
        let done = events::response(&r.id, status, reason, &r.item_id, Some(&text));
        self.memory
            .push(r.item_id.clone(), "assistant", text, r.cuts);
        self.last_item = Some(r.item_id);
        self.send(json!({"type": "response.done", "response": done}))
    }
}

#[cfg(test)]
mod tests;
