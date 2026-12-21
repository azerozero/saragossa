//! STT routes of `saragossa serve`.
//!
//! - `POST /v1/audio/transcriptions`: OpenAI-compatible `multipart/form-data`
//!   (`file` WAV, `language`, `response_format`, `stream`,
//!   `timestamp_granularities[]`). `json` and `text` decode without timestamps;
//!   `verbose_json` adds `language`, `duration` and `segments[]` derived from the
//!   `<|t.tt|>` tokens. `stream=true` answers with SSE: one
//!   `transcript.text.delta` per decoded text chunk, then
//!   `transcript.text.done` with the full text, identical to `json`.
//! - `POST /v1/audio/translations`: same multipart and same output formats
//!   (without `stream`), Whisper `<|translate|>` task: English text.
//!   As in OpenAI, no target language; the source language is detected.
//! - `POST /v1/audio/transcriptions/stream`: session with incremental input.
//!   The body is raw s16le mono 16 kHz PCM; `X-Saragossa-STT-Session`
//!   resumes a session (absent: new session), `X-Saragossa-STT-Language`
//!   configures it on opening and `X-Saragossa-STT-Final: true` ends it. Each
//!   JSON response carries `committed` (stabilized by LocalAgreement-2) and
//!   `partial`; the final response carries `text`, equal to the batch of the
//!   same PCM. One request per chunk suits the sequential HTTP server (no
//!   chunked body) and a blocking client; see `docs/stt-streaming.md`.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use saragossa::whisper::{StreamLimit, MAX_CHUNK_SAMPLES};
use saragossa::wire_audio::{extract_boundary, text_field};
use saragossa::WhisperStream;
use serde::Serialize;
use serde_json::json;

use super::audio::{audio_to_mono_16k, parse_multipart, send_text, AudioState};
use super::error::{ServeError, ServeResult};
use super::http::{send_json, write_headers};
use super::protocol::sse_event;

pub(super) const STT_SESSION_HEADER: &str = "x-saragossa-stt-session";
pub(super) const STT_FINAL_HEADER: &str = "x-saragossa-stt-final";
pub(super) const STT_LANGUAGE_HEADER: &str = "x-saragossa-stt-language";
/// Concurrent sessions; each window keeps at most 60 s of f32 PCM
/// (3.8 MB) and its closed windows at most 30 min of text.
const MAX_STT_SESSIONS: usize = 8;
/// A session idle for longer is closed, with its retained text.
const STT_SESSION_IDLE_TTL: Duration = Duration::from_secs(300);

/// Open sessions; the oldest is evicted beyond the bound.
#[derive(Default)]
pub(super) struct SttSessions {
    clock: u64,
    open: HashMap<String, SttSession>,
}

struct SttSession {
    stream: WhisperStream,
    language: String,
    /// Logical clock: `Instant` can tie two close accesses.
    last_used: u64,
    /// Last access, for expiry.
    touched: Instant,
}

impl SttSessions {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn evict_idle(&mut self, now: Instant) {
        self.open
            .retain(|_, session| now.duration_since(session.touched) < STT_SESSION_IDLE_TTL);
    }

    fn open(&mut self, language: String, now: Instant) -> ServeResult<(String, SttSession)> {
        // Draw before eviction so an entropy failure leaves active sessions intact.
        let id = loop {
            let mut bytes = [0; 16];
            getrandom::fill(&mut bytes)
                .map_err(|error| ServeError::io("STT session ID", error.into()))?;
            let id = format!("stt-{:032x}", u128::from_be_bytes(bytes));
            if !self.open.contains_key(&id) {
                break id;
            }
        };
        if self.open.len() >= MAX_STT_SESSIONS {
            let oldest = self
                .open
                .iter()
                .min_by_key(|(_, session)| session.last_used)
                .map(|(id, _)| id.clone());
            if let Some(id) = oldest {
                self.open.remove(&id);
            }
        }
        let session = SttSession {
            stream: WhisperStream::new(),
            language,
            last_used: self.tick(),
            touched: now,
        };
        Ok((id, session))
    }
}

/// SSE transcription events, in the recent OpenAI format.
#[derive(Serialize)]
#[serde(tag = "type")]
enum TranscriptEvent<'a> {
    #[serde(rename = "transcript.text.delta")]
    Delta { delta: &'a str },
    #[serde(rename = "transcript.text.done")]
    Done { text: &'a str },
}

/// Response for one chunk of an incremental session.
#[derive(Debug, Serialize)]
struct StreamChunkResponse {
    session: String,
    #[serde(rename = "final")]
    is_final: bool,
    committed: String,
    partial: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    audio_seconds: f32,
}

/// Headers of the incremental session.
pub(super) struct StreamChunkHeaders<'a> {
    pub(super) session: Option<&'a str>,
    pub(super) is_final: bool,
    pub(super) language: Option<&'a str>,
}

/// Sert `POST /v1/audio/transcriptions`.
pub(super) fn handle_transcription<S: Write>(
    stream: &mut S,
    audio: &mut AudioState,
    content_type: Option<&str>,
    body: &[u8],
) -> ServeResult<()> {
    handle_audio_text(stream, audio, content_type, body, false)
}

/// Serves `POST /v1/audio/translations`: into English, source language detected.
pub(super) fn handle_translation<S: Write>(
    stream: &mut S,
    audio: &mut AudioState,
    content_type: Option<&str>,
    body: &[u8],
) -> ServeResult<()> {
    handle_audio_text(stream, audio, content_type, body, true)
}

fn handle_audio_text<S: Write>(
    stream: &mut S,
    audio: &mut AudioState,
    content_type: Option<&str>,
    body: &[u8],
    translate: bool,
) -> ServeResult<()> {
    let content_type = content_type
        .ok_or_else(|| ServeError::Http("Content-Type multipart/form-data requis".to_string()))?;
    let boundary = extract_boundary(content_type).ok_or_else(|| {
        ServeError::Http("multipart boundary missing from the Content-Type".to_string())
    })?;
    let fields = parse_multipart(body, &boundary)?;
    let file = fields
        .iter()
        .find(|field| field.name == "file")
        .ok_or_else(|| ServeError::Http("champ multipart 'file' requis".to_string()))?;
    // Translation has no target language (always English): a `language` field
    // is ignored there, as at OpenAI, which does not define it.
    let language = match text_field(&fields, "language") {
        Some(language) if !translate => language,
        _ => "auto".to_string(),
    };
    let format = text_field(&fields, "response_format")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !matches!(
        format.as_str(),
        "" | "json" | "text" | "verbose_json" | "srt" | "vtt"
    ) {
        return Err(ServeError::InvalidParameter {
            param: "response_format",
            message: "accepted values: json, text, srt, vtt, verbose_json",
        });
    }
    // `srt` and `vtt` are rendered from the timestamped segments.
    let subtitles = matches!(format.as_str(), "srt" | "vtt");
    let verbose = format == "verbose_json";
    let streaming = text_field(&fields, "stream").is_some_and(|v| v.eq_ignore_ascii_case("true"));
    check_granularities(
        fields
            .iter()
            .filter(|field| field.name.starts_with("timestamp_granularities"))
            .map(|field| {
                String::from_utf8_lossy(&field.data)
                    .trim()
                    .to_ascii_lowercase()
            }),
        verbose,
    )?;
    if streaming && subtitles {
        return Err(ServeError::InvalidParameter {
            param: "stream",
            message: "incompatible with response_format=srt|vtt",
        });
    }
    if streaming && translate {
        return Err(ServeError::InvalidParameter {
            param: "stream",
            message: "not supported by /v1/audio/translations",
        });
    }
    if streaming && verbose {
        return Err(ServeError::InvalidParameter {
            param: "stream",
            message: "incompatible with response_format=verbose_json",
        });
    }
    let samples = audio_to_mono_16k(&file.data)?;
    if streaming {
        return send_transcription_sse(stream, audio, &samples, &language);
    }
    if verbose || subtitles {
        let transcript = audio.with_stt(|model, runtime| {
            Ok(if translate {
                require_translation(model)?;
                model.translate_verbose(&samples, &language, runtime)?
            } else {
                model.transcribe_verbose(&samples, &language, runtime)?
            })
        })?;
        if subtitles {
            return send_text(
                stream,
                &subtitles_text(&transcript.segments, format == "vtt"),
            );
        }
        return send_json(stream, 200, &transcript, Vec::new());
    }
    let text = if translate {
        audio.with_stt(|model, runtime| {
            require_translation(model)?;
            Ok(model.translate(&samples, &language, runtime)?.0)
        })?
    } else {
        audio.transcribe(&samples, &language)?
    };
    if format == "text" {
        return send_text(stream, &text);
    }
    send_json(stream, 200, &json!({ "text": text }), Vec::new())
}

/// An English-only model (`*.en`) has no `<|translate|>`: client error
/// (400), not an inference failure.
fn require_translation(model: &saragossa::WhisperModel) -> ServeResult<()> {
    if model.can_translate() {
        Ok(())
    } else {
        Err(TRANSLATION_UNSUPPORTED)
    }
}

const TRANSLATION_UNSUPPORTED: ServeError = ServeError::InvalidParameter {
    param: "model",
    message: "English-only Whisper model (no <|translate|>): translation unavailable, serve a multilingual model",
};

/// SRT or WebVTT subtitles, one block per timestamped segment.
fn subtitles_text(segments: &[saragossa::whisper::WhisperSegment], vtt: bool) -> String {
    let stamp = |seconds: f32| {
        let millis = (f64::from(seconds.max(0.0)) * 1000.0).round() as u64;
        let (h, m, s, ms) = (
            millis / 3_600_000,
            millis / 60_000 % 60,
            millis / 1000 % 60,
            millis % 1000,
        );
        let sep = if vtt { '.' } else { ',' };
        format!("{h:02}:{m:02}:{s:02}{sep}{ms:03}")
    };
    let mut out = String::from(if vtt { "WEBVTT\n\n" } else { "" });
    for (index, segment) in segments.iter().enumerate() {
        if !vtt {
            out.push_str(&format!("{}\n", index + 1));
        }
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            stamp(segment.start),
            stamp(segment.end),
            segment.text.trim()
        ));
    }
    out
}

fn check_granularities(values: impl Iterator<Item = String>, verbose: bool) -> ServeResult<()> {
    const PARAM: &str = "timestamp_granularities[]";
    for value in values {
        match value.as_str() {
            "segment" if verbose => {}
            "segment" => {
                return Err(ServeError::InvalidParameter {
                    param: PARAM,
                    message: "exige response_format=verbose_json",
                })
            }
            // Words would require DTW alignment of the cross-attention heads.
            "word" => {
                return Err(ServeError::NotImplementedParameter {
                    param: PARAM.to_string(),
                    message: "word non disponible, utiliser segment",
                })
            }
            _ => {
                return Err(ServeError::InvalidParameter {
                    param: PARAM,
                    message: "accepted values: segment",
                })
            }
        }
    }
    Ok(())
}

fn sse_frame(event: &TranscriptEvent<'_>) -> ServeResult<Vec<u8>> {
    sse_event(event)
}

// The model is loaded before the headers: a configuration error remains
// an HTTP response. After the headers, a failure becomes an `error` event.
fn send_transcription_sse<S: Write>(
    stream: &mut S,
    audio: &mut AudioState,
    samples: &[f32],
    language: &str,
) -> ServeResult<()> {
    audio.with_stt(|model, runtime| {
        write_transcription_sse(stream, |on_delta| {
            model
                .transcribe_with_deltas(samples, language, runtime, on_delta)
                .map(|(text, _)| text)
        })
    })
}

/// Writes the SSE response; `transcribe` emits the deltas then returns the text.
/// A client that left makes a delta write fail, which stops decoding.
fn write_transcription_sse<S: Write>(
    stream: &mut S,
    transcribe: impl FnOnce(&mut dyn FnMut(&str) -> saragossa::Result<()>) -> saragossa::Result<String>,
) -> ServeResult<()> {
    write_headers(
        stream,
        200,
        "OK",
        "text/event-stream; charset=utf-8",
        None,
        Vec::new(),
    )?;
    let result = (|| -> ServeResult<()> {
        let text = transcribe(&mut |delta| write_frame(stream, &TranscriptEvent::Delta { delta }))?;
        write_frame(stream, &TranscriptEvent::Done { text: &text })?;
        Ok(())
    })();
    if let Err(error) = result {
        serve_log!("saragossa serve STT stream interrompu: {error}");
        let error = super::http::thermal_pause_error(&error)
            .unwrap_or_else(|| json!({"message": error.to_string()}));
        let frame = sse_event(&json!({"type": "error", "error": error}))?;
        let _ = stream.write_all(&frame).and_then(|()| stream.flush());
    }
    Ok(())
}

fn write_frame<S: Write>(stream: &mut S, event: &TranscriptEvent<'_>) -> saragossa::Result<()> {
    let io = |source| saragossa::InferError::Io {
        path: PathBuf::from("/v1/audio/transcriptions"),
        source,
    };
    let frame = sse_frame(event).map_err(|e| io(std::io::Error::other(e.to_string())))?;
    stream.write_all(&frame).map_err(io)?;
    stream.flush().map_err(io)
}

/// Sert `POST /v1/audio/transcriptions/stream`.
pub(super) fn handle_transcription_stream<S: Write>(
    stream: &mut S,
    audio: &mut AudioState,
    headers: &StreamChunkHeaders<'_>,
    body: &[u8],
) -> ServeResult<()> {
    // Refused before any copy: a maximal body (256 MiB) would make 524 s of audio.
    if body.len() > MAX_CHUNK_SAMPLES * 2 {
        return Err(limit_error(StreamLimit::ChunkTooLarge));
    }
    let chunk = pcm_s16le_to_f32(body)?;
    audio.with_stt_sessions(|model, runtime, sessions| {
        serve_stream_chunk(
            stream,
            sessions,
            headers,
            &chunk,
            Instant::now(),
            &mut |samples, language| {
                model
                    .transcribe(samples, language, runtime)
                    .map(|(text, _)| text)
            },
        )
    })
}

fn limit_error(limit: StreamLimit) -> ServeError {
    ServeError::InvalidParameter {
        param: "body",
        message: limit.message(),
    }
}

/// Advances a session and writes its response, without depending on the model.
///
/// Admission comes before any change: a refusal leaves the session
/// intact. An inference error abandons the session, whose state may be
/// partial.
fn serve_stream_chunk<S: Write>(
    stream: &mut S,
    sessions: &mut SttSessions,
    headers: &StreamChunkHeaders<'_>,
    chunk: &[f32],
    now: Instant,
    transcribe: &mut dyn FnMut(&[f32], &str) -> saragossa::Result<String>,
) -> ServeResult<()> {
    sessions.evict_idle(now);
    let (id, mut session) = match headers.session {
        Some(id) => {
            let existing = sessions.open.get(id).ok_or(ServeError::InvalidParameter {
                param: "X-Saragossa-STT-Session",
                message: "unknown, closed, expired or evicted STT session",
            })?;
            existing.stream.admit(chunk.len()).map_err(limit_error)?;
            let mut session = sessions
                .open
                .remove(id)
                .ok_or(ServeError::InvalidParameter {
                    param: "X-Saragossa-STT-Session",
                    message: "unknown, closed, expired or evicted STT session",
                })?;
            session.last_used = sessions.tick();
            session.touched = now;
            (id.to_string(), session)
        }
        None => {
            WhisperStream::new()
                .admit(chunk.len())
                .map_err(limit_error)?;
            sessions.open(headers.language.unwrap_or("auto").to_string(), now)?
        }
    };
    let language = session.language.clone();
    let mut transcribe = |samples: &[f32]| transcribe(samples, &language);
    let audio_seconds = (session.stream.received_samples() + chunk.len()) as f32 / 16_000.0;
    let response = if headers.is_final {
        let text = session.stream.finish(chunk, &mut transcribe)?;
        StreamChunkResponse {
            session: id.clone(),
            is_final: true,
            committed: text.clone(),
            partial: String::new(),
            text: Some(text),
            audio_seconds,
        }
    } else {
        let update = session.stream.push(chunk, &mut transcribe)?;
        sessions.open.insert(id.clone(), session);
        StreamChunkResponse {
            session: id.clone(),
            is_final: false,
            committed: update.committed,
            partial: update.partial,
            text: None,
            audio_seconds,
        }
    };
    send_json(
        stream,
        200,
        &response,
        vec![("X-Saragossa-STT-Session", id)],
    )
}

fn pcm_s16le_to_f32(body: &[u8]) -> ServeResult<Vec<f32>> {
    if !body.len().is_multiple_of(2) {
        return Err(ServeError::Http(
            "PCM s16le attendu: nombre d'octets impair".to_string(),
        ));
    }
    Ok(body
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::super::args::ServeArgs;
    use super::*;

    // Idle unloading frees the models but keeps the sessions:
    // a pause longer than the delay must not turn into an "unknown session".
    #[test]
    fn idle_unload_keeps_stt_sessions() {
        let args = ServeArgs::parse(["--model", "a=/x/a", "--backend", "cpu"].map(String::from))
            .expect("args");
        let mut audio = super::super::audio::AudioState::new(&args);
        let (id, session) = audio
            .stt_sessions
            .lock()
            .expect("invariant: sessions saines")
            .open("fr".into(), Instant::now())
            .expect("invariant: session opened");
        audio
            .stt_sessions
            .lock()
            .expect("invariant: sessions saines")
            .open
            .insert(id.clone(), session);
        assert!(!audio.unload_models(), "nothing loaded");
        assert!(audio
            .stt_sessions
            .lock()
            .expect("invariant: sessions saines")
            .open
            .contains_key(&id));
        audio.invalidate();
        assert!(
            audio
                .stt_sessions
                .lock()
                .expect("invariant: sessions saines")
                .open
                .is_empty(),
            "panic: everything goes"
        );
    }

    // A panic under the sessions lock does not condemn them: engine
    // recovery resets them.
    #[test]
    fn invalidate_recovers_poisoned_sessions() {
        let args = ServeArgs::parse(["--model", "a=/x/a", "--backend", "cpu"].map(String::from))
            .expect("args");
        let mut audio = super::super::audio::AudioState::new(&args);
        let sessions = std::sync::Arc::clone(&audio.stt_sessions);
        let _ = std::thread::spawn(move || {
            let _guard = sessions.lock();
            panic!("panic under the sessions lock");
        })
        .join();
        assert!(audio.stt_sessions.is_poisoned());
        audio.invalidate();
        assert!(!audio.stt_sessions.is_poisoned());
    }

    #[test]
    fn sse_events_follow_openai_transcript_format() -> ServeResult<()> {
        assert_eq!(
            sse_frame(&TranscriptEvent::Delta {
                delta: " Bon\"jour"
            })?,
            b"data: {\"type\":\"transcript.text.delta\",\"delta\":\" Bon\\\"jour\"}\n\n"
        );
        assert_eq!(
            sse_frame(&TranscriptEvent::Done { text: "Bonjour." })?,
            b"data: {\"type\":\"transcript.text.done\",\"text\":\"Bonjour.\"}\n\n"
        );
        Ok(())
    }

    #[test]
    fn granularities_accept_segment_only_with_verbose_json() {
        let values = |list: &[&str]| list.iter().map(|v| v.to_string()).collect::<Vec<_>>();
        assert!(check_granularities(values(&[]).into_iter(), false).is_ok());
        assert!(check_granularities(values(&["segment"]).into_iter(), true).is_ok());
        assert!(matches!(
            check_granularities(values(&["segment"]).into_iter(), false),
            Err(ServeError::InvalidParameter { .. })
        ));
        assert!(matches!(
            check_granularities(values(&["segment", "word"]).into_iter(), true),
            Err(ServeError::NotImplementedParameter { .. })
        ));
        assert!(matches!(
            check_granularities(values(&["phrase"]).into_iter(), true),
            Err(ServeError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn pcm_chunks_decode_s16le_and_reject_odd_length() -> ServeResult<()> {
        let body = [0x00, 0x80, 0xff, 0x7f, 0x00, 0x00];
        assert_eq!(pcm_s16le_to_f32(&body)?, [-1.0, 32_767.0 / 32_768.0, 0.0]);
        assert!(pcm_s16le_to_f32(&body[..3]).is_err());
        Ok(())
    }

    #[test]
    fn stream_session_without_model_fails_before_creating_state() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut audio = AudioState::new(&args);
        let mut response = Vec::new();
        let headers = StreamChunkHeaders {
            session: None,
            is_final: false,
            language: Some("fr"),
        };
        let error = handle_transcription_stream(&mut response, &mut audio, &headers, &[0; 320])
            .expect_err("invariant: unconfigured STT rejected");
        assert!(error.to_string().contains("STT not configured"));
        assert!(audio
            .stt_sessions
            .lock()
            .expect("invariant: sessions saines")
            .open
            .is_empty());
        // A body over the limit is refused before any copy or loading.
        let huge = vec![0; MAX_CHUNK_SAMPLES * 2 + 2];
        assert!(matches!(
            handle_transcription_stream(&mut response, &mut audio, &headers, &huge),
            Err(ServeError::InvalidParameter { .. })
        ));
        assert!(response.is_empty());
    }

    fn headers(session: Option<&str>, is_final: bool) -> StreamChunkHeaders<'_> {
        StreamChunkHeaders {
            session,
            is_final,
            language: Some("fr"),
        }
    }

    /// Fake transcription: one word per 250 ms slice, counts the calls.
    fn fake(
        calls: &std::cell::Cell<usize>,
    ) -> impl FnMut(&[f32], &str) -> saragossa::Result<String> + '_ {
        move |samples, language| {
            calls.set(calls.get() + 1);
            assert_eq!(language, "fr");
            Ok(vec!["mot"; samples.len() / 4_000].join(" "))
        }
    }

    fn json_body(response: &[u8]) -> serde_json::Value {
        let text = String::from_utf8_lossy(response);
        let (head, body) = text
            .split_once("\r\n\r\n")
            .expect("invariant: HTTP headers");
        assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
        serde_json::from_str(body).expect("invariant: corps JSON")
    }

    #[test]
    fn session_ids_are_independent_of_the_lru_clock() -> ServeResult<()> {
        let now = Instant::now();
        let first = || {
            SttSessions::default()
                .open("fr".into(), now)
                .map(|(id, _)| id)
        };
        let (a, b) = (first()?, first()?);
        assert_ne!(a, b);
        for id in [a, b] {
            let suffix = id.strip_prefix("stt-").expect("invariant: STT prefix");
            assert_eq!(suffix.len(), 32);
            assert!(suffix.bytes().all(|b| b.is_ascii_hexdigit()));
        }
        Ok(())
    }

    #[test]
    fn stream_session_http_round_trip_reaches_final_text() -> ServeResult<()> {
        let calls = std::cell::Cell::new(0);
        let mut transcribe = fake(&calls);
        let mut sessions = SttSessions::default();
        let now = Instant::now();
        let quarter = vec![0.0; 4_000];
        let mut response = Vec::new();
        serve_stream_chunk(
            &mut response,
            &mut sessions,
            &headers(None, false),
            &quarter,
            now,
            &mut transcribe,
        )?;
        let first = json_body(&response);
        let id = first["session"].as_str().expect("invariant: session ID");
        assert_eq!(first["final"], false);
        assert_eq!(first["partial"], "mot");
        assert!(String::from_utf8_lossy(&response)
            .contains(&format!("X-Saragossa-STT-Session: {id}\r\n")));
        let mut response = Vec::new();
        serve_stream_chunk(
            &mut response,
            &mut sessions,
            &headers(Some(id), false),
            &quarter,
            now,
            &mut transcribe,
        )?;
        assert_eq!(json_body(&response)["committed"], "mot");
        // Empty chunk: identical response, without inference.
        let before = calls.get();
        let mut response = Vec::new();
        serve_stream_chunk(
            &mut response,
            &mut sessions,
            &headers(Some(id), false),
            &[],
            now,
            &mut transcribe,
        )?;
        assert_eq!(calls.get(), before);
        let unchanged = json_body(&response);
        assert_eq!(
            (unchanged["committed"].clone(), unchanged["partial"].clone()),
            ("mot".into(), "mot".into())
        );
        let mut response = Vec::new();
        serve_stream_chunk(
            &mut response,
            &mut sessions,
            &headers(Some(id), true),
            &quarter,
            now,
            &mut transcribe,
        )?;
        let done = json_body(&response);
        assert_eq!(
            (done["final"].clone(), done["text"].clone()),
            (true.into(), "mot mot mot".into())
        );
        assert!(
            sessions.open.is_empty(),
            "session closed after the final chunk"
        );
        let error = serve_stream_chunk(
            &mut Vec::new(),
            &mut sessions,
            &headers(Some(id), false),
            &[],
            now,
            &mut transcribe,
        );
        assert!(matches!(error, Err(ServeError::InvalidParameter { .. })));
        Ok(())
    }

    #[test]
    fn rejected_chunk_keeps_session_and_skips_inference() -> ServeResult<()> {
        let calls = std::cell::Cell::new(0);
        let mut transcribe = fake(&calls);
        let mut sessions = SttSessions::default();
        let now = Instant::now();
        let mut response = Vec::new();
        serve_stream_chunk(
            &mut response,
            &mut sessions,
            &headers(None, false),
            &[0.0; 4_000],
            now,
            &mut transcribe,
        )?;
        let first = json_body(&response);
        let id = first["session"].as_str().expect("invariant: session ID");
        let too_big = vec![0.0; MAX_CHUNK_SAMPLES + 1];
        for session in [None, Some(id)] {
            let error = serve_stream_chunk(
                &mut Vec::new(),
                &mut sessions,
                &headers(session, false),
                &too_big,
                now,
                &mut transcribe,
            );
            assert!(matches!(
                error,
                Err(ServeError::InvalidParameter { param: "body", .. })
            ));
        }
        assert_eq!(calls.get(), 1);
        assert_eq!(sessions.open.len(), 1);
        assert_eq!(sessions.open[id].stream.received_samples(), 4_000);
        Ok(())
    }

    /// Writer that fails after `budget` bytes, like a client that left.
    struct Disconnecting {
        written: Vec<u8>,
        budget: usize,
    }

    impl Write for Disconnecting {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.written.len() + buf.len() > self.budget {
                return Err(std::io::ErrorKind::BrokenPipe.into());
            }
            self.written.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn transcription_sse_reports_thermal_pause_without_a_second_response() {
        let mut bytes = Vec::new();
        write_transcription_sse(&mut bytes, |_| Err(saragossa::InferError::ThermalPaused))
            .expect("invariant: terminal event written");
        let wire = String::from_utf8(bytes).expect("invariant: UTF-8");
        assert!(wire.starts_with("HTTP/1.1 200 OK\r\n"));
        assert_eq!(wire.matches("HTTP/1.1").count(), 1);
        assert!(!wire.contains("transcript.text.done"));
        let data = wire
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .expect("invariant: terminal event");
        let event: serde_json::Value = serde_json::from_str(data).expect("invariant: JSON event");
        assert_eq!(event["error"]["type"], "thermal_paused");
        assert_eq!(event["error"]["status"], 503);
        assert_eq!(event["error"]["retry_after"], 30);
    }

    #[test]
    fn sse_round_trip_and_client_disconnect_stops_decoding() -> ServeResult<()> {
        let mut response = Vec::new();
        write_transcription_sse(&mut response, |on_delta| {
            on_delta("Bon")?;
            on_delta("jour.")?;
            Ok("Bonjour.".to_string())
        })?;
        let text = String::from_utf8_lossy(&response);
        assert!(text.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"));
        assert!(text.ends_with(
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"jour.\"}\n\n\
             data: {\"type\":\"transcript.text.done\",\"text\":\"Bonjour.\"}\n\n"
        ));
        let mut gone = Disconnecting {
            written: Vec::new(),
            budget: 160,
        };
        let mut deltas = 0;
        write_transcription_sse(&mut gone, |on_delta| {
            for _ in 0..100 {
                deltas += 1;
                on_delta("mot ")?;
            }
            Ok(String::new())
        })?;
        assert!(deltas < 100, "decoding stops at the first rejected write");
        Ok(())
    }

    #[test]
    fn session_survives_response_write_failure() -> ServeResult<()> {
        let calls = std::cell::Cell::new(0);
        let mut transcribe = fake(&calls);
        let mut sessions = SttSessions::default();
        let mut gone = Disconnecting {
            written: Vec::new(),
            budget: 0,
        };
        let error = serve_stream_chunk(
            &mut gone,
            &mut sessions,
            &headers(None, false),
            &[0.0; 4_000],
            Instant::now(),
            &mut transcribe,
        );
        assert!(matches!(error, Err(ServeError::Io { .. })));
        assert_eq!(sessions.open.len(), 1);
        let session = sessions
            .open
            .values()
            .next()
            .expect("invariant: one session");
        assert_eq!(session.stream.received_samples(), 4_000);
        Ok(())
    }

    #[test]
    fn access_refreshes_lru_and_idle_sessions_expire() -> ServeResult<()> {
        let calls = std::cell::Cell::new(0);
        let mut transcribe = fake(&calls);
        let mut sessions = SttSessions::default();
        let now = Instant::now();
        let mut ids = Vec::new();
        for _ in 0..MAX_STT_SESSIONS {
            let mut response = Vec::new();
            serve_stream_chunk(
                &mut response,
                &mut sessions,
                &headers(None, false),
                &[],
                now,
                &mut transcribe,
            )?;
            ids.push(
                json_body(&response)["session"]
                    .as_str()
                    .expect("invariant: session ID")
                    .to_owned(),
            );
        }
        // Refresh the oldest session so the second one is evicted.
        serve_stream_chunk(
            &mut Vec::new(),
            &mut sessions,
            &headers(Some(&ids[0]), false),
            &[],
            now,
            &mut transcribe,
        )?;
        serve_stream_chunk(
            &mut Vec::new(),
            &mut sessions,
            &headers(None, false),
            &[],
            now,
            &mut transcribe,
        )?;
        assert!(sessions.open.contains_key(&ids[0]));
        assert!(
            !sessions.open.contains_key(&ids[1]),
            "the least recent is evicted"
        );
        assert_eq!(sessions.open.len(), MAX_STT_SESSIONS);
        let later = now + STT_SESSION_IDLE_TTL;
        let error = serve_stream_chunk(
            &mut Vec::new(),
            &mut sessions,
            &headers(Some(&ids[0]), false),
            &[],
            later,
            &mut transcribe,
        );
        assert!(matches!(error, Err(ServeError::InvalidParameter { .. })));
        assert!(sessions.open.is_empty(), "idle sessions expired");
        Ok(())
    }

    /// Full request on the engine thread, without a model: only the
    /// validations done before loading can answer.
    fn route(head: &str, body: &[u8]) -> (ServeResult<()>, String) {
        let mut raw = format!("{head}Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        raw.extend_from_slice(body);
        let request = super::super::http::read_request(
            &mut std::io::Cursor::new(raw),
            Instant::now() + Duration::from_secs(30),
        )
        .expect("invariant: valid HTTP request")
        .expect("invariant: request present");
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = super::super::state::ServeState::new(&args);
        let mut response = Vec::new();
        let result = super::super::http::handle_job(&mut response, &mut state, &request);
        (result, String::from_utf8_lossy(&response).into_owned())
    }

    fn form(fields: &[(&str, &str)]) -> Vec<u8> {
        let mut body = Vec::new();
        for (name, value) in fields {
            body.extend_from_slice(
                format!(
                    "--B\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(b"--B--\r\n");
        body
    }

    #[test]
    fn routes_validate_stt_parameters_before_loading_the_model() {
        let multipart = "POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=B\r\n";
        for (fields, status) in [
            (
                vec![
                    ("file", "x"),
                    ("response_format", "verbose_json"),
                    ("timestamp_granularities[]", "word"),
                ],
                "501",
            ),
            (
                vec![("file", "x"), ("timestamp_granularities[]", "segment")],
                "400",
            ),
            (
                vec![
                    ("file", "x"),
                    ("response_format", "verbose_json"),
                    ("stream", "true"),
                ],
                "400",
            ),
        ] {
            let (result, response) = route(multipart, &form(&fields));
            assert!(result.is_err());
            assert!(
                response.starts_with(&format!("HTTP/1.1 {status} ")),
                "{fields:?}: {response}"
            );
        }
        let stream =
            "POST /v1/audio/transcriptions/stream HTTP/1.1\r\nX-Saragossa-STT-Final: true\r\n";
        let (_, response) = route(stream, &[0; 3]);
        assert!(
            response.starts_with("HTTP/1.1 400 ") && response.contains("impair"),
            "{response}"
        );
        let (_, response) = route(stream, &vec![0; MAX_CHUNK_SAMPLES * 2 + 2]);
        assert!(
            response.starts_with("HTTP/1.1 400 ") && response.contains("30 s"),
            "{response}"
        );
    }

    #[test]
    fn translations_route_validates_like_transcriptions() {
        // `stream=true` alone is only refused by the translation route.
        let multipart = "POST /v1/audio/translations HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=B\r\n";
        for (fields, status, needle) in [
            (vec![("file", "x"), ("stream", "true")], "400", "stream"),
            (
                vec![
                    ("file", "x"),
                    ("response_format", "srt"),
                    ("stream", "true"),
                ],
                "400",
                "stream",
            ),
            (
                vec![("file", "x"), ("response_format", "docx")],
                "400",
                "response_format",
            ),
            (vec![("model", "whisper-1")], "400", "file"),
        ] {
            let (result, response) = route(multipart, &form(&fields));
            assert!(result.is_err());
            assert!(
                response.starts_with(&format!("HTTP/1.1 {status} ")) && response.contains(needle),
                "{fields:?}: {response}"
            );
        }
    }

    #[test]
    fn english_only_model_translation_is_a_client_error() {
        assert_eq!(
            super::super::http::error_status(&TRANSLATION_UNSUPPORTED),
            400
        );
        assert!(matches!(
            TRANSLATION_UNSUPPORTED,
            ServeError::InvalidParameter { param: "model", .. }
        ));
    }

    #[test]
    fn subtitles_follow_srt_and_webvtt_layouts() {
        let segment = |id, start, end, text: &str| saragossa::whisper::WhisperSegment {
            id,
            seek: 0,
            start,
            end,
            text: text.to_string(),
            tokens: Vec::new(),
            temperature: 0.0,
            avg_logprob: 0.0,
            compression_ratio: 1.0,
            no_speech_prob: 0.0,
        };
        let segments = [
            segment(0, 0.0, 2.5, " Hello."),
            segment(1, 3_661.25, 3_662.0, " World."),
        ];
        assert_eq!(
            subtitles_text(&segments, false),
            "1\n00:00:00,000 --> 00:00:02,500\nHello.\n\n2\n01:01:01,250 --> 01:01:02,000\nWorld.\n\n"
        );
        assert_eq!(
            subtitles_text(&segments, true),
            "WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nHello.\n\n01:01:01.250 --> 01:01:02.000\nWorld.\n\n"
        );
    }

    #[test]
    fn sessions_evict_the_least_recently_used() -> ServeResult<()> {
        let mut sessions = SttSessions::default();
        let mut ids = Vec::new();
        for _ in 0..MAX_STT_SESSIONS + 2 {
            let (id, session) = sessions.open("fr".to_string(), Instant::now())?;
            ids.push(id.clone());
            sessions.open.insert(id, session);
        }
        assert_eq!(sessions.open.len(), MAX_STT_SESSIONS);
        assert!(!sessions.open.contains_key(&ids[0]));
        assert!(!sessions.open.contains_key(&ids[1]));
        assert!(ids[2..].iter().all(|id| sessions.open.contains_key(id)));
        Ok(())
    }
}
