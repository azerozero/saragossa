//! Olala chat (OVH Olala-v1.0) for `saragossa run` and `saragossa serve`.
//!
//! [`OlalaChat`] holds the resident Metal session (rounded upstream state), the
//! tokenizer and the stop tokens (`<|im_end|>`, `<|endoftext|>`, the config's
//! EOS). The generated text keeps its channel markers; [`OlalaChannels`]
//! splits it into the `analysis` (reasoning), `final` (answer) and `tools`
//! (XML `<toolcalls>` calls) streams, the generation prompt opening `analysis`.

use std::path::Path;

/// True if `dir/config.json` declares `model_type = "olala"`.
pub fn is_olala_model_dir(dir: &Path) -> bool {
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .is_some_and(|c| c.get("model_type").and_then(serde_json::Value::as_str) == Some("olala"))
}

pub use crate::qwen_loader::olala::resident_bytes;

/// [`resident_bytes`] of the checkpoint in `dir`.
///
/// # Errors
///
/// Returns an error if the checkpoint is unreadable or rejected.
pub fn resident_bytes_of_dir(dir: &Path) -> crate::Result<u64> {
    let ckpt = crate::qwen_loader::olala::OlalaCheckpoint::open(dir)?;
    let ckpt = match crate::runtime_flags::olala_quant_bits() {
        Some(bits) => ckpt.with_quant_bits(bits)?,
        None => ckpt,
    };
    Ok(resident_bytes(&ckpt))
}

const CHANNEL_START: &str = "<|channel_start|>";
const CONTENT: &str = "<|content|>";
const CHANNEL_END: &str = "<|channel_end|>";

/// Canal de sortie d'Olala.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OlalaChannel {
    /// Private reasoning (`analysis`).
    Analysis,
    /// Visible answer (only the `final` channel).
    Final,
    /// Appels d'outils XML (`tools`).
    Tools,
}

enum Cursor {
    In(OlalaChannel),
    /// After `<|channel_end|>`, before the next channel.
    Between,
    /// Current channel name, between `<|channel_start|>` and `<|content|>`.
    Header,
}

/// Splits the generated text into per-channel streams.
pub struct OlalaChannels {
    cursor: Cursor,
    pending: String,
    name: String,
}

impl Default for OlalaChannels {
    fn default() -> Self {
        Self {
            cursor: Cursor::In(OlalaChannel::Analysis),
            pending: String::new(),
            name: String::new(),
        }
    }
}

/// Length of the longest suffix of `text` that starts `marker`.
fn partial_marker(text: &str, marker: &str) -> usize {
    (1..marker.len().min(text.len() + 1))
        .rev()
        .find(|&n| {
            text.is_char_boundary(text.len() - n) && marker.starts_with(&text[text.len() - n..])
        })
        .unwrap_or(0)
}

impl OlalaChannels {
    /// Appends `delta` and returns the complete text pieces per channel.
    pub fn push(&mut self, delta: &str) -> Vec<(OlalaChannel, String)> {
        self.pending.push_str(delta);
        let mut out = Vec::new();
        loop {
            // Inside a channel, `<|channel_start|>` is an implicit end: this is the
            // case after a prompt that already closes `analysis` (effort `none`).
            let markers: &[&str] = match self.cursor {
                Cursor::In(_) => &[CHANNEL_END, CHANNEL_START],
                Cursor::Between => &[CHANNEL_START],
                Cursor::Header => &[CONTENT],
            };
            let found = markers
                .iter()
                .filter_map(|m| self.pending.find(m).map(|at| (at, *m)))
                .min_by_key(|(at, _)| *at);
            let Some((at, marker)) = found else {
                let keep = markers
                    .iter()
                    .map(|m| partial_marker(&self.pending, m))
                    .max()
                    .unwrap_or(0);
                let ready = self.pending.len() - keep;
                let text: String = self.pending.drain(..ready).collect();
                self.emit(text, &mut out);
                return out;
            };
            let text: String = self.pending.drain(..at).collect();
            self.pending.drain(..marker.len());
            self.emit(text, &mut out);
            self.cursor = match self.cursor {
                Cursor::In(_) if marker == CHANNEL_START => Cursor::Header,
                Cursor::In(_) => Cursor::Between,
                Cursor::Between => Cursor::Header,
                Cursor::Header => match std::mem::take(&mut self.name).trim() {
                    "analysis" => Cursor::In(OlalaChannel::Analysis),
                    "tools" => Cursor::In(OlalaChannel::Tools),
                    "final" => Cursor::In(OlalaChannel::Final),
                    _ => Cursor::Between,
                },
            };
        }
    }

    /// Flush text only inside a recognized channel. An unfinished header is
    /// framing, even when generation stops at the token limit.
    pub fn finish(&mut self) -> Vec<(OlalaChannel, String)> {
        let mut out = Vec::new();
        let text = std::mem::take(&mut self.pending);
        self.emit(text, &mut out);
        out
    }

    fn emit(&mut self, text: String, out: &mut Vec<(OlalaChannel, String)>) {
        if text.is_empty() {
            return;
        }
        match self.cursor {
            Cursor::In(channel) => out.push((channel, text)),
            // Warn once across streaming deltas without exposing generated text.
            #[cfg(debug_assertions)]
            Cursor::Between if !text.trim().is_empty() => {
                static DROPPED: std::sync::Once = std::sync::Once::new();
                DROPPED.call_once(|| {
                    stderrln!("saragossa: Olala dropped text outside a recognized channel");
                });
            }
            Cursor::Between => {}
            Cursor::Header => self.name.push_str(&text),
        }
    }

    /// Splits a complete text: `(reasoning, answer, tools)`.
    pub fn split(text: &str) -> (String, String, String) {
        let mut parser = Self::default();
        let mut parts = parser.push(text);
        parts.extend(parser.finish());
        let mut out = (String::new(), String::new(), String::new());
        for (channel, text) in parts {
            match channel {
                OlalaChannel::Analysis => out.0.push_str(&text),
                OlalaChannel::Final => out.1.push_str(&text),
                OlalaChannel::Tools => out.2.push_str(&text),
            }
        }
        out
    }
}

/// Tool call read from the `tools` channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OlalaToolCall {
    pub id: String,
    pub name: String,
    /// Arguments JSON bruts.
    pub arguments: String,
}

fn between<'a>(text: &'a str, open: &str, close: &str) -> Option<(&'a str, &'a str)> {
    let start = text.find(open)? + open.len();
    let end = start + text[start..].find(close)?;
    Some((&text[start..end], &text[end + close.len()..]))
}

/// Reads the `<call id="…"><name>…</name><arguments>…</arguments></call>` of the
/// `tools` channel (shape of the system instruction); an incomplete call is ignored.
pub fn parse_olala_tool_calls(text: &str) -> Vec<OlalaToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((call, after)) = between(rest, "<call", "</call>") {
        rest = after;
        let id = between(call, "id=\"", "\"").map(|(id, _)| id.to_owned());
        let name = between(call, "<name>", "</name>").map(|(n, _)| n.trim().to_owned());
        let arguments =
            between(call, "<arguments>", "</arguments>").map(|(a, _)| a.trim().to_owned());
        if let (Some(name), Some(arguments)) = (name, arguments) {
            let id = id.unwrap_or_else(|| format!("call_{}", calls.len()));
            calls.push(OlalaToolCall {
                id,
                name,
                arguments,
            });
        }
    }
    calls
}

/// Accumulates exactly the stable text delivered to the chat callback.
#[cfg(any(gpu_metal, test))]
struct OlalaText<'a> {
    tokenizer: &'a crate::RustTokenizer,
    stream: Option<crate::tokenizer::ByteLevelDecodeStream<'a>>,
    fallback_ids: Vec<u32>,
    text: String,
}

#[cfg(any(gpu_metal, test))]
impl<'a> OlalaText<'a> {
    fn new(tokenizer: &'a crate::RustTokenizer) -> Self {
        Self {
            tokenizer,
            // Channel markers are special tokens and belong in the output.
            stream: tokenizer.byte_level_decode_stream(false),
            fallback_ids: Vec::new(),
            text: String::new(),
        }
    }

    fn push(&mut self, id: u32) -> crate::Result<&str> {
        let start = self.text.len();
        if let Some(stream) = &mut self.stream {
            if let Some(delta) = stream.step(id)? {
                self.text.push_str(&delta);
            }
        } else {
            // Custom decoders can apply context-dependent whitespace cleanup.
            self.fallback_ids.push(id);
            let all = self.tokenizer.decode(&self.fallback_ids, false)?;
            if !all.ends_with('\u{fffd}') {
                self.text = all;
            }
        }
        Ok(self.text.get(start..).unwrap_or_default())
    }
}

#[cfg(gpu_metal)]
pub use engine::{OlalaChat, OlalaCompletion};

#[cfg(gpu_metal)]
mod engine {
    use std::path::Path;
    use std::time::{Duration, Instant};

    use super::OlalaText;
    use crate::decode_resident::{OlalaSampling, OlalaSession, OlalaStateMode};
    use crate::olala_ref::OlalaReference;
    use crate::qwen_loader::olala::OlalaCheckpoint;
    use crate::{
        ChatTemplateMessage, GenerationOptions, InferError, MemoryGuard, Result, RustTokenizer,
    };

    /// Result of a generation: text with channel markers.
    #[derive(Debug)]
    pub struct OlalaCompletion {
        pub text: String,
        pub tokens: Vec<usize>,
        /// Stopped on an end token (`stop`) rather than on `max_tokens`.
        pub stopped: bool,
        pub prefill: Duration,
        pub decode: Duration,
    }

    /// Loaded Olala model: resident session and tokenizer.
    pub struct OlalaChat {
        session: OlalaSession,
        tokenizer: RustTokenizer,
        stop: Vec<usize>,
        max_context: usize,
        kv_bytes: u64,
    }

    fn sampling(options: &GenerationOptions) -> Option<OlalaSampling> {
        (options.temperature > f32::EPSILON).then_some(OlalaSampling {
            temperature: options.temperature,
            top_p: options.top_p,
            top_k: options.top_k,
            seed: options.seed,
        })
    }

    impl OlalaChat {
        /// Loads `dir` (config, `model.safetensors`, `tokenizer.json`) on
        /// Metal after memory admission by `guard`.
        ///
        /// # Errors
        ///
        /// Returns a config, memory guard, read or Metal error.
        pub fn load(dir: &Path, guard: &MemoryGuard) -> Result<Self> {
            let mut ckpt = OlalaCheckpoint::open(dir)?;
            if let Some(bits) = crate::runtime_flags::olala_quant_bits() {
                ckpt = ckpt.with_quant_bits(bits)?;
            }
            let max_context = ckpt.config.max_positions;
            let config = &ckpt.config;
            let attention = config
                .layer_kinds
                .iter()
                .filter(|kind| **kind == crate::qwen_loader::olala::OlalaLayerKind::Attention)
                .count();
            let rows = config.window + crate::runtime_flags::olala_prefill_chunk_tokens();
            let kv_bytes = (attention * rows * config.noise_heads() * config.head_dim * 4) as u64;
            let eos = usize::try_from(ckpt.config.eos)
                .map_err(|_| InferError::Config("olala: eos_token_id out of range".into()))?;
            let reference = OlalaReference::new(ckpt);
            let session = OlalaSession::new(&reference, OlalaStateMode::Upstream, guard)?;
            let tokenizer = RustTokenizer::from_file(dir.join("tokenizer.json"))?;
            let mut stop = vec![eos];
            for marker in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(id) = tokenizer.token_to_id(marker) {
                    stop.push(id as usize);
                }
            }
            Ok(Self {
                session,
                tokenizer,
                stop,
                max_context,
                kv_bytes,
            })
        }

        /// Bytes held by all bf16 K/V rings, including the prefill reserve.
        pub fn kv_bytes(&self) -> u64 {
            self.kv_bytes
        }

        /// Maximum prompt + generation context (`max_position_embeddings`
        /// of the config, 100,000 for Olala-v1.0-mini).
        pub fn max_context(&self) -> usize {
            self.max_context
        }

        /// Checks the sampling options without running anything.
        ///
        /// # Errors
        ///
        /// Returns a config error outside the sampler domain.
        pub fn check_options(&self, options: &GenerationOptions) -> Result<()> {
            sampling(options).map_or(Ok(()), |s| s.check())
        }

        /// Renders and tokenizes `messages` with the generation prompt.
        ///
        /// # Errors
        ///
        /// Returns an error if the tokenizer rejects the text.
        pub fn encode_chat(
            &self,
            messages: &[ChatTemplateMessage],
            tools: &[String],
            reasoning_effort: Option<&str>,
        ) -> Result<Vec<usize>> {
            let text =
                crate::chat_template::render_olala_chat(messages, tools, true, reasoning_effort);
            Ok(self
                .tokenizer
                .encode(&text)?
                .into_iter()
                .map(|id| id as usize)
                .collect())
        }

        /// Generates at most `max_tokens` after `prompt` (greedy if temperature
        /// is zero); `on_text` receives each text delta (markers kept)
        /// and returns false to stop.
        ///
        /// # Errors
        ///
        /// Returns an error on an empty prompt, invalid sampler or Metal failure.
        pub fn generate(
            &mut self,
            prompt: &[usize],
            max_tokens: usize,
            options: &GenerationOptions,
            mut on_text: impl FnMut(&str) -> bool,
        ) -> Result<OlalaCompletion> {
            let sampling = sampling(options);
            let started = Instant::now();
            let mut first = None;
            let mut output = OlalaText::new(&self.tokenizer);
            let mut failure = None;
            let stop = self.stop.clone();
            let tokens = self
                .session
                .generate(prompt, max_tokens, &stop, sampling, |token| {
                    first.get_or_insert_with(Instant::now);
                    match output.push(token as u32) {
                        Ok(delta) => delta.is_empty() || on_text(delta),
                        Err(error) => {
                            failure = Some(error);
                            false
                        }
                    }
                })?;
            if let Some(error) = failure {
                return Err(error);
            }
            let stopped = tokens.last().is_some_and(|t| stop.contains(t));
            let first = first.unwrap_or_else(Instant::now);
            Ok(OlalaCompletion {
                text: output.text,
                tokens,
                stopped,
                prefill: first.duration_since(started),
                decode: first.elapsed(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_text_keeps_markers_and_waits_for_complete_utf8() -> crate::Result<()> {
        let tokenizer = crate::RustTokenizer::from_json(
            "tokenizer.json",
            &serde_json::json!({
                "version": "1.0",
                "added_tokens": [{"id": 0, "content": CHANNEL_END, "special": true,
                    "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}],
                "decoder": {"type": "ByteLevel", "add_prefix_space": true,
                    "trim_offsets": true, "use_regex": true},
                "model": {"type": "WordLevel", "unk_token": "x",
                    "vocab": {(CHANNEL_END): 0, "Ġcaf": 1, "Ã": 2, "©": 3, "x": 4}}
            })
            .to_string(),
        )?;
        let mut output = OlalaText::new(&tokenizer);
        let mut streamed = String::new();
        // The last token is an unfinished character at the generation limit.
        let ids = [4, 0, 1, 2, 3, 2];
        for (i, &id) in ids.iter().enumerate() {
            let delta = output.push(id)?;
            assert!(!delta.contains('\u{fffd}'));
            if id == 2 {
                assert!(delta.is_empty());
            }
            streamed.push_str(delta);
            let full = tokenizer.decode(&ids[..=i], false)?;
            if !full.ends_with('\u{fffd}') {
                assert_eq!(streamed, full);
            }
        }
        assert_eq!(streamed, "x<|channel_end|> café");
        assert_eq!(output.text, streamed);
        assert!(output.fallback_ids.is_empty());
        Ok(())
    }

    #[test]
    fn channels_split_across_deltas() {
        let text = "pense<|channel_end|><|channel_start|>final<|content|>Rome.<|channel_end|>";
        for cut in 0..=text.len() {
            if !text.is_char_boundary(cut) {
                continue;
            }
            let mut parser = OlalaChannels::default();
            let mut parts = parser.push(&text[..cut]);
            parts.extend(parser.push(&text[cut..]));
            parts.extend(parser.finish());
            let (mut reasoning, mut answer) = (String::new(), String::new());
            for (channel, t) in parts {
                match channel {
                    OlalaChannel::Analysis => reasoning.push_str(&t),
                    OlalaChannel::Final => answer.push_str(&t),
                    OlalaChannel::Tools => panic!("canal tools inattendu"),
                }
            }
            assert_eq!(
                (reasoning.as_str(), answer.as_str()),
                ("pense", "Rome."),
                "coupe {cut}"
            );
        }
    }

    #[test]
    fn channel_start_closes_the_current_channel() {
        // Prompt with effort `none`: `analysis` already closed, the model opens `final`.
        let text = "<|channel_start|>final<|content|>Rome.<|channel_end|>";
        for cut in 0..=text.len() {
            let mut parser = OlalaChannels::default();
            let mut parts = parser.push(&text[..cut]);
            parts.extend(parser.push(&text[cut..]));
            parts.extend(parser.finish());
            assert_eq!(
                by_channel(&parts),
                (String::new(), "Rome.".to_string()),
                "coupe {cut}"
            );
        }
        assert_eq!(
            OlalaChannels::split("a<|channel_start|>final<|content|>b"),
            ("a".into(), "b".into(), String::new())
        );
    }

    #[test]
    fn discarded_text_never_enters_a_recognized_channel() {
        let mut parser = OlalaChannels::default();
        assert!(parser.push("<|channel_end|>outside").is_empty());
        assert!(parser
            .push("<|channel_start|>other<|content|>private")
            .is_empty());
        assert_eq!(
            parser.push("more<|channel_start|>final<|content|>answer"),
            [(OlalaChannel::Final, "answer".to_owned())]
        );
        assert!(parser.finish().is_empty());
    }

    #[test]
    fn unfinished_header_is_not_an_answer() {
        let (reasoning, answer, _) = OlalaChannels::split("r<|channel_end|><|channel_start|>fin");
        assert_eq!((reasoning.as_str(), answer.as_str()), ("r", ""));
    }

    fn by_channel(parts: &[(OlalaChannel, String)]) -> (String, String) {
        let pick = |c: OlalaChannel| -> String {
            parts
                .iter()
                .filter(|(ch, _)| *ch == c)
                .map(|(_, t)| t.as_str())
                .collect()
        };
        (pick(OlalaChannel::Analysis), pick(OlalaChannel::Final))
    }

    #[test]
    fn tool_calls_are_parsed_from_tools_channel() {
        let text = "<|channel_end|><|channel_start|>tools<|content|><toolcalls><call id=\"call_1\"><name>meteo</name><arguments>{\"ville\": \"Lyon\"}</arguments></call><call><name>x</name></call></toolcalls><|channel_end|>";
        let (reasoning, answer, tools) = OlalaChannels::split(text);
        assert!(reasoning.is_empty() && answer.is_empty());
        assert_eq!(
            parse_olala_tool_calls(&tools),
            vec![OlalaToolCall {
                id: "call_1".into(),
                name: "meteo".into(),
                arguments: "{\"ville\": \"Lyon\"}".into(),
            }]
        );
    }
}
