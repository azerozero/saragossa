//! Safe text deltas for SSE responses.

// These types are also used by the REPL without an HTTP transport.
#![cfg_attr(not(feature = "serve"), allow(dead_code))]

use std::time::Duration;

use saragossa::ModelAssets;

use super::error::{ServeError, ServeResult};
#[cfg(feature = "serve")]
use super::state::ServedCompletion;

#[cfg(test)]
pub(super) mod incremental_tests;

/// Metadata known before the first streamed token.
#[derive(Debug)]
pub(crate) struct StreamingCompletionStart {
    /// OpenAI identifier of the model.
    pub(super) model: String,
    /// Number of prompt tokens.
    pub(super) prompt_tokens: usize,
    /// Number of tokens reused from an already seen prompt.
    pub(super) reused_prefix_tokens: usize,
    /// Duration of the prefill already executed.
    pub(super) prefill: Duration,
}

impl StreamingCompletionStart {
    /// Returns the diagnostic headers available when the stream starts.
    /// Final decode values travel in the optional usage chunk's `timings` object.
    pub(super) fn metric_headers(&self) -> Vec<(&'static str, String)> {
        vec![
            (
                "x-saragossa-prefill-ms",
                self.prefill.as_millis().to_string(),
            ),
            ("x-saragossa-decode-ms", "0".to_string()),
            ("x-saragossa-decode-tokens", "0".to_string()),
            ("x-saragossa-prompt-tokens", self.prompt_tokens.to_string()),
            (
                "x-saragossa-reused-prefix-tokens",
                self.reused_prefix_tokens.to_string(),
            ),
            ("x-saragossa-total-ms", self.prefill.as_millis().to_string()),
        ]
    }
}

/// Event produced by a streamed completion.
pub(crate) enum CompletionStreamEvent<'a> {
    /// Signals that the prefill is finished and the headers can go out.
    Start(&'a StreamingCompletionStart),
    /// Carries a text delta ready to be written to the client.
    Delta(&'a str),
    /// Signals a terminal error after the stream has started.
    TerminalError(&'a StreamTerminalError<'a>),
    /// Carries the log-probability of the next token, emitted before its text
    /// (`logprobs` requests only).
    #[cfg(feature = "serve")]
    Logprob(&'a super::protocol::LogprobEntry),
}

/// Terminal error serializable by each SSE dialect.
pub(crate) struct StreamTerminalError<'a> {
    /// Message readable by the client.
    pub(crate) message: &'a str,
    /// Stable type on the client side.
    pub(crate) error_type: &'static str,
}

impl<'a> StreamTerminalError<'a> {
    /// Builds the terminal error for a truncated JSON object.
    pub(crate) fn incomplete_json(message: &'a str) -> Self {
        Self {
            message,
            error_type: "incomplete_json",
        }
    }
}

/// Streamed response of a client: receives the events of a completion,
/// then its outcome. The solo path and the batch thus share the same
/// SSE format per dialect (OpenAI, Anthropic).
#[cfg(feature = "serve")]
pub(super) trait CompletionSink {
    /// Writes an event; an error stops the generation for this client.
    fn event(&mut self, event: CompletionStreamEvent<'_>) -> ServeResult<()>;

    /// Ends the response. A returned error has not been written yet: the
    /// response has not started, the caller sends the HTTP error.
    fn finish(&mut self, result: ServeResult<ServedCompletion>) -> ServeResult<()>;
}

/// Non-streamed decode stop on a text stop, same rule as streaming:
/// a stop whose ids close no sequence also cuts the decode, hence
/// identical content and usage between the two modes.
pub(crate) struct TextStop<'a> {
    detokenizer: Option<StreamingTextDetokenizer<'a>>,
    error: Option<ServeError>,
}

impl<'a> TextStop<'a> {
    pub(crate) fn new(
        assets: &'a ModelAssets,
        stop_texts: &'a [String],
        max_tokens: usize,
    ) -> Self {
        Self {
            detokenizer: (!stop_texts.is_empty())
                .then(|| StreamingTextDetokenizer::new(assets, stop_texts, max_tokens)),
            error: None,
        }
    }

    /// `true` while the generation continues.
    pub(crate) fn push(&mut self, token: usize) -> bool {
        let Some(detokenizer) = self.detokenizer.as_mut() else {
            return true;
        };
        match detokenizer.push_token(token, &mut |_| Ok(())) {
            Ok(()) => !detokenizer.stopped(),
            Err(error) => {
                self.error = Some(error);
                false
            }
        }
    }

    /// Returns the detokenization error that stopped the decode, if there is one.
    pub(crate) fn finish(self) -> ServeResult<()> {
        self.error.map_or(Ok(()), Err)
    }
}

enum CompletionTokenizer<'a> {
    Standard(&'a ModelAssets),
    #[cfg(all(feature = "serve", gpu_metal))]
    Qwen4(&'a saragossa::qwen4_tokenizer::Qwen4Tokenizer),
}

impl<'a> CompletionTokenizer<'a> {
    fn stream(&self) -> Option<CompletionDecodeStream<'a>> {
        match self {
            Self::Standard(assets) => (!assets.config.is_gemma4())
                .then(|| assets.tokenizer.byte_level_decode_stream(true))
                .flatten()
                .map(CompletionDecodeStream::Standard),
            #[cfg(all(feature = "serve", gpu_metal))]
            Self::Qwen4(tokenizer) => Some(CompletionDecodeStream::Qwen4(
                tokenizer.byte_level_decode_stream(true),
            )),
        }
    }

    fn decode(&self, ids: &[u32], controls: &[(u32, &'static str)]) -> ServeResult<String> {
        match self {
            Self::Standard(assets) => decode_with_controls(assets, ids, controls),
            #[cfg(all(feature = "serve", gpu_metal))]
            Self::Qwen4(tokenizer) => Ok(tokenizer.decode(ids, true)?),
        }
    }
}

enum CompletionDecodeStream<'a> {
    Standard(saragossa::tokenizer::ByteLevelDecodeStream<'a>),
    #[cfg(all(feature = "serve", gpu_metal))]
    Qwen4(saragossa::qwen4_tokenizer::Qwen4DecodeStream<'a>),
}

impl CompletionDecodeStream<'_> {
    fn step(&mut self, token: u32) -> ServeResult<Option<String>> {
        match self {
            Self::Standard(stream) => Ok(stream.step(token)?),
            #[cfg(all(feature = "serve", gpu_metal))]
            Self::Qwen4(stream) => Ok(stream.step(token)?),
        }
    }

    fn pending_text(&self) -> ServeResult<String> {
        match self {
            Self::Standard(stream) => Ok(stream.pending_text()?),
            #[cfg(all(feature = "serve", gpu_metal))]
            Self::Qwen4(stream) => Ok(stream.pending_text()?),
        }
    }

    fn pending_tokens(&self) -> usize {
        match self {
            Self::Standard(stream) => stream.pending_tokens(),
            #[cfg(all(feature = "serve", gpu_metal))]
            Self::Qwen4(stream) => stream.pending_tokens(),
        }
    }
}

pub(crate) struct StreamingTextDetokenizer<'a> {
    tokenizer: CompletionTokenizer<'a>,
    stop_texts: &'a [String],
    generated: Vec<u32>,
    stream: Option<CompletionDecodeStream<'a>>,
    decoded: String,
    stable_len: usize,
    max_stop_len: usize,
    fallback_decodes: usize,
    degraded: bool,
    controls: Vec<(u32, &'static str)>,
    emitter: StreamingTextEmitter,
    stopped: bool,
}

impl<'a> StreamingTextDetokenizer<'a> {
    pub(crate) fn new(
        assets: &'a ModelAssets,
        stop_texts: &'a [String],
        max_tokens: usize,
    ) -> Self {
        Self::with_tokenizer(
            CompletionTokenizer::Standard(assets),
            completion_controls(assets),
            stop_texts,
            max_tokens,
        )
    }

    #[cfg(all(feature = "serve", gpu_metal))]
    pub(super) fn qwen4(
        tokenizer: &'a saragossa::qwen4_tokenizer::Qwen4Tokenizer,
        stop_texts: &'a [String],
        max_tokens: usize,
    ) -> Self {
        Self::with_tokenizer(
            CompletionTokenizer::Qwen4(tokenizer),
            Vec::new(),
            stop_texts,
            max_tokens,
        )
    }

    fn with_tokenizer(
        tokenizer: CompletionTokenizer<'a>,
        controls: Vec<(u32, &'static str)>,
        stop_texts: &'a [String],
        max_tokens: usize,
    ) -> Self {
        let stream = tokenizer.stream();
        Self {
            tokenizer,
            stop_texts,
            generated: Vec::with_capacity(max_tokens),
            stream,
            decoded: String::new(),
            stable_len: 0,
            max_stop_len: stop_texts.iter().map(String::len).max().unwrap_or(0),
            fallback_decodes: 0,
            degraded: false,
            controls,
            emitter: StreamingTextEmitter::default(),
            stopped: false,
        }
    }

    pub(crate) fn push_token(
        &mut self,
        token: usize,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        if self.stopped {
            return Ok(());
        }
        let token = u32::try_from(token)
            .map_err(|_| ServeError::args(format!("generated token out of range: {token}")))?;
        self.generated.push(token);
        let previous_len = strip_empty_think_streaming(&self.decoded).len();
        if let Some(stream) = &mut self.stream {
            match stream.step(token) {
                Ok(delta) if stream.pending_tokens() <= 64 => {
                    self.decoded.truncate(self.stable_len);
                    if let Some(delta) = delta {
                        self.decoded.push_str(&delta);
                        self.stable_len = self.decoded.len();
                    } else {
                        self.decoded.push_str(&stream.pending_text()?);
                    }
                }
                // A pathological window (repeated U+FFFD) or a divergence
                // must neither grow without bound nor compromise the oracle.
                _ => {
                    self.degraded = true;
                    self.stream = None;
                }
            }
        }
        let incremental = self.stream.is_some();
        if !incremental {
            self.fallback_decodes += 1;
            let decoded = self.tokenizer.decode(&self.generated, &self.controls)?;
            self.emitter.check_prefix(
                strip_empty_think_streaming(&self.decoded),
                strip_empty_think_streaming(&decoded),
            )?;
            self.decoded = decoded;
            // A full decode closes a ByteLevel boundary as soon as it no longer
            // ends with U+FFFD. Restarting without history is then exact:
            // no incomplete byte can change this prefix afterwards.
            if self.degraded && !self.decoded.ends_with('\u{FFFD}') {
                self.stream = self.tokenizer.stream();
                self.stable_len = self.decoded.len();
            }
        }
        let text = strip_empty_think_streaming(&self.decoded);
        // A new match starts at most L-1 bytes before the delta.
        // Three extra bytes cover U+FFFD replaced by a completed UTF-8
        // sequence; going back to a char boundary costs at most three bytes.
        let mut start = if incremental {
            previous_len.saturating_sub(self.max_stop_len.saturating_add(3))
        } else {
            0 // Scan the whole fallback snapshot, even at the resume step.
        };
        start = start.min(text.len());
        while !text.is_char_boundary(start) {
            start -= 1;
        }
        let stop = first_stop(&text[start..], self.stop_texts).map(|index| start + index);
        self.stopped = stop.is_some();
        let visible = &text[..stop.unwrap_or(text.len())];
        let hold = longest_stop_prefix_suffix_len(visible, self.stop_texts);
        let visible = &visible[..visible.len() - hold];
        self.emitter.emit_streaming(visible, on_event)
    }

    /// Has a text stop sequence appeared? The batch lacks the solo's stop on a
    /// token sequence: it stops the stream on this signal.
    pub(crate) fn stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn finish(
        &mut self,
        content: &str,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        self.emitter
            .check_prefix(strip_empty_think_streaming(&self.decoded), content)?;
        self.emitter.emit_final(content, on_event)
    }
}

impl Drop for StreamingTextDetokenizer<'_> {
    fn drop(&mut self) {
        if self.degraded {
            serve_log!(
                "saragossa serve detokenizer fallback_decodes={} generated_tokens={}",
                self.fallback_decodes,
                self.generated.len()
            );
        }
    }
}

#[derive(Default)]
struct StreamingTextEmitter {
    emitted: usize,
    // The control prefix only exists in debug; no copy in release.
    #[cfg(debug_assertions)]
    emitted_prefix: String,
}

impl StreamingTextEmitter {
    fn check_prefix(&self, previous: &str, next: &str) -> ServeResult<()> {
        if previous.get(..self.emitted) != next.get(..self.emitted) {
            return Err(ServeError::args("streaming detokenizer desynchronization"));
        }
        Ok(())
    }

    fn emit_streaming(
        &mut self,
        visible: &str,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        self.emit_until(visible, false, on_event)
    }

    fn emit_final(
        &mut self,
        visible: &str,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        self.emit_until(visible, true, on_event)
    }

    fn emit_until(
        &mut self,
        visible: &str,
        final_snapshot: bool,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        #[cfg(debug_assertions)]
        debug_assert!(
            visible.starts_with(&self.emitted_prefix),
            "the text must extend the already emitted prefix"
        );
        let Some(delta) = visible.get(self.emitted..) else {
            return Err(ServeError::args("streaming detokenizer desynchronization"));
        };
        if delta.is_empty() {
            return Ok(());
        }
        if !final_snapshot && visible.ends_with('\u{FFFD}') {
            return Ok(());
        }
        on_event(CompletionStreamEvent::Delta(delta))?;
        #[cfg(debug_assertions)]
        self.emitted_prefix.push_str(delta);
        self.emitted = visible.len();
        Ok(())
    }
}

#[cfg(test)]
fn streaming_visible_text<'a>(decoded: &'a str, stop_texts: &[String]) -> &'a str {
    let text = strip_empty_think_streaming(decoded);
    let text = strip_after_first_stop(text, stop_texts);
    let hold = longest_stop_prefix_suffix_len(text, stop_texts);
    &text[..text.len().saturating_sub(hold)]
}

fn strip_empty_think_streaming(text: &str) -> &str {
    let prefix = saragossa::QWEN_EMPTY_THINK_BLOCK;
    if let Some(stripped) = text.strip_prefix(prefix) {
        return stripped;
    }
    if prefix.starts_with(text) {
        return "";
    }
    text
}

#[cfg(test)]
fn contains_stop(text: &str, stop_texts: &[String]) -> bool {
    stop_texts
        .iter()
        .any(|stop| !stop.is_empty() && text.contains(stop.as_str()))
}

pub(crate) fn first_stop(text: &str, stop_texts: &[String]) -> Option<usize> {
    first_text_stop(text, stop_texts).map(|(index, _)| index)
}

/// At equal byte offsets, keep the first stop in request order.
pub(super) fn first_text_stop<'a>(
    text: &str,
    stop_texts: &'a [String],
) -> Option<(usize, &'a str)> {
    stop_texts
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop).map(|index| (index, stop.as_str())))
        .min_by_key(|(index, _)| *index)
}

#[cfg(test)]
fn strip_after_first_stop<'a>(text: &'a str, stop_texts: &[String]) -> &'a str {
    &text[..first_stop(text, stop_texts).unwrap_or(text.len())]
}

pub(crate) fn longest_stop_prefix_suffix_len(text: &str, stop_texts: &[String]) -> usize {
    let mut hold = 0;
    for stop in stop_texts.iter().filter(|stop| !stop.is_empty()) {
        for (index, _) in stop.char_indices().skip(1) {
            if text.ends_with(&stop[..index]) {
                hold = hold.max(index);
            }
        }
        if text.ends_with(stop) {
            hold = hold.max(stop.len());
        }
    }
    hold
}

/// Keeps only the control tokens the Gemma 4 parser needs.
/// EOS and other special tokens stay invisible as before.
pub(super) fn decode_completion_tokens(assets: &ModelAssets, ids: &[u32]) -> ServeResult<String> {
    decode_with_controls(assets, ids, &completion_controls(assets))
}

fn completion_controls(assets: &ModelAssets) -> Vec<(u32, &'static str)> {
    if !assets.config.is_gemma4() {
        return Vec::new();
    }
    [
        "<|tool_call>",
        "<tool_call|>",
        "<|\"|>",
        "<|channel>",
        "<channel|>",
    ]
    .into_iter()
    .filter_map(|marker| assets.tokenizer.token_to_id(marker).map(|id| (id, marker)))
    .collect()
}

fn decode_with_controls(
    assets: &ModelAssets,
    ids: &[u32],
    controls: &[(u32, &'static str)],
) -> ServeResult<String> {
    if controls.is_empty() {
        return Ok(assets.decode_tokens(ids, true)?);
    }
    let mut out = String::new();
    let mut start = 0;
    for (index, id) in ids.iter().enumerate() {
        if let Some((_, marker)) = controls.iter().find(|(control, _)| control == id) {
            out.push_str(&assets.decode_tokens(&ids[start..index], true)?);
            out.push_str(marker);
            start = index + 1;
        }
    }
    out.push_str(&assets.decode_tokens(&ids[start..], true)?);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The template's empty think block does not stop a stream whose stop is
    /// `\n\n`; only the visible text counts.
    #[test]
    fn contains_stop_ignores_empty_think_block() {
        let stops = vec!["\n\n".to_string(), String::new()];
        let think = saragossa::QWEN_EMPTY_THINK_BLOCK;

        assert!(!contains_stop(strip_empty_think_streaming(think), &stops));
        assert!(!contains_stop(
            strip_empty_think_streaming(&format!("{think}Bonjour")),
            &stops
        ));
        assert!(contains_stop(
            strip_empty_think_streaming(&format!("{think}Bonjour\n\nSuite")),
            &stops
        ));
    }

    #[test]
    fn streamed_deltas_match_non_stream_oracle_without_model() {
        let stop_texts = vec![" STOP".to_string()];
        let final_decoded = format!("{}Bonjour STOP ignoré", saragossa::QWEN_EMPTY_THINK_BLOCK);
        #[cfg(feature = "serve")]
        assert_eq!(
            crate::serve::state::completion_text(final_decoded.clone(), &stop_texts, 8, 8, false),
            ("Bonjour".into(), "stop", Some(" STOP".into()))
        );
        let snapshots = [
            "<think>".to_string(),
            format!("{}Bon", saragossa::QWEN_EMPTY_THINK_BLOCK),
            format!("{}Bonjour S", saragossa::QWEN_EMPTY_THINK_BLOCK),
            format!("{}Bonjour ST", saragossa::QWEN_EMPTY_THINK_BLOCK),
            final_decoded,
        ];

        let streamed = collect_visible_deltas(&snapshots, "Bonjour", &stop_texts);

        assert_eq!(streamed, "Bonjour");
    }

    #[test]
    fn split_utf8_stop_is_hidden_from_the_first_byte() -> ServeResult<()> {
        let assets = incremental_tests::synthetic();
        let stops = ["é🌍".into(), "é🌍!".into()];
        let mut stream = StreamingTextDetokenizer::new(&assets, &stops, 32);
        let mut output = String::new();
        for byte in "Bonjour".bytes().chain("é🌍".bytes()) {
            stream.push_token(usize::from(byte), &mut |event| {
                if let CompletionStreamEvent::Delta(text) = event {
                    output.push_str(text);
                }
                Ok(())
            })?;
            assert!("Bonjour".starts_with(&output));
        }
        assert!(stream.stopped());
        assert_eq!(output, "Bonjour");
        Ok(())
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the text must extend the already emitted prefix")]
    fn emitter_rejects_rewritten_prefix_even_at_the_same_length() {
        let mut emitter = StreamingTextEmitter::default();
        emit_streaming_snapshot(&mut emitter, "abc", &mut Vec::new());
        emit_streaming_snapshot(&mut emitter, "abd", &mut Vec::new());
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the text must extend the already emitted prefix")]
    fn emitter_rejects_rewritten_final_prefix() {
        let mut emitter = StreamingTextEmitter::default();
        emit_streaming_snapshot(&mut emitter, "abc", &mut Vec::new());
        emit_final_snapshot(&mut emitter, "abd suite", &mut Vec::new());
    }

    #[test]
    fn emitter_does_not_record_a_failed_delta() {
        let mut emitter = StreamingTextEmitter::default();
        assert!(emitter
            .emit_streaming("abc", &mut |_| Err(ServeError::args("sink failure")))
            .is_err());
        let mut deltas = Vec::new();
        emit_streaming_snapshot(&mut emitter, "xyz", &mut deltas);
        assert_eq!(deltas, ["xyz"]);
    }

    #[test]
    fn emitter_holds_incomplete_utf8_replacement_until_snapshot_is_stable() {
        let mut emitter = StreamingTextEmitter::default();
        let mut deltas = Vec::new();

        emit_streaming_snapshot(&mut emitter, "…", &mut deltas);
        deltas.clear();
        emit_streaming_snapshot(&mut emitter, "…\u{FFFD}", &mut deltas);
        emit_streaming_snapshot(&mut emitter, "…é", &mut deltas);

        assert_eq!(deltas, vec!["é".to_string()]);
    }

    #[test]
    fn emitter_releases_legitimate_replacement_character_at_finish() {
        let mut emitter = StreamingTextEmitter::default();
        let mut deltas = Vec::new();

        emit_streaming_snapshot(&mut emitter, "abc", &mut deltas);
        emit_streaming_snapshot(&mut emitter, "abc\u{FFFD}", &mut deltas);
        emit_final_snapshot(&mut emitter, "abc\u{FFFD}", &mut deltas);

        assert_eq!(deltas.concat(), "abc\u{FFFD}");
        assert_eq!(deltas, vec!["abc".to_string(), "\u{FFFD}".to_string()]);
    }

    fn collect_visible_deltas(
        snapshots: &[String],
        final_content: &str,
        stop_texts: &[String],
    ) -> String {
        let mut emitter = StreamingTextEmitter::default();
        let mut streamed = String::new();
        for snapshot in snapshots {
            let visible = streaming_visible_text(snapshot, stop_texts);
            emitter
                .emit_streaming(visible, &mut |event| {
                    if let CompletionStreamEvent::Delta(delta) = event {
                        streamed.push_str(delta);
                    }
                    Ok(())
                })
                .expect("invariant: valid streaming snapshot");
        }
        emitter
            .emit_final(final_content, &mut |event| {
                if let CompletionStreamEvent::Delta(delta) = event {
                    streamed.push_str(delta);
                }
                Ok(())
            })
            .expect("invariant: non-stream final extends the stream");
        streamed
    }

    fn emit_streaming_snapshot(
        emitter: &mut StreamingTextEmitter,
        snapshot: &str,
        deltas: &mut Vec<String>,
    ) {
        emitter
            .emit_streaming(snapshot, &mut |event| {
                if let CompletionStreamEvent::Delta(delta) = event {
                    deltas.push(delta.to_string());
                }
                Ok(())
            })
            .expect("invariant: valid streaming snapshot");
    }

    fn emit_final_snapshot(
        emitter: &mut StreamingTextEmitter,
        snapshot: &str,
        deltas: &mut Vec<String>,
    ) {
        emitter
            .emit_final(snapshot, &mut |event| {
                if let CompletionStreamEvent::Delta(delta) = event {
                    deltas.push(delta.to_string());
                }
                Ok(())
            })
            .expect("invariant: valid final snapshot");
    }
}
