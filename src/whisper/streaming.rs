//! Streaming Whisper transcription: text deltas and incremental audio input.
//!
//! [`WhisperStream`] receives PCM in chunks. The current audio forms a window
//! of at most 30 s: each chunk reruns the resident encoder on the window
//! (Whisper has no causal encoder), and stabilization follows LocalAgreement-2
//! (whisper_streaming): the words shared by the last two hypotheses become
//! `committed`, the rest is `partial`.
//!
//! The window closes as soon as the batch cut is known, that is when 30 s +
//! 10 ms of audio are present: [`super::segments::audio_segments`] reads
//! nothing beyond that. The final text is therefore the batch text on the same
//! PCM, and the final latency depends only on the last open window.
//!
//! A session is bounded in memory and compute (see [`StreamLimit`]): chunks of
//! at most 30 s, 30 min of audio, a finite number of chunks and inferences. A
//! chunk that adds less than 250 ms since the last hypothesis does not rerun
//! inference.

use super::{segments::audio_segments, HOP, N_SAMPLES, SAMPLE_RATE};
use crate::{InferError, Result};

/// Largest accepted chunk: one Whisper window.
pub const MAX_CHUNK_SAMPLES: usize = N_SAMPLES;
/// Total audio per session: 30 min, i.e. at most 62 closed windows.
pub const MAX_SESSION_SAMPLES: usize = 30 * 60 * SAMPLE_RATE;
/// Minimum new audio before a new partial hypothesis.
pub const MIN_PARTIAL_SAMPLES: usize = SAMPLE_RATE / 4;
/// Chunks per session: one every 100 ms over the maximum duration.
pub const MAX_SESSION_CHUNKS: usize = MAX_SESSION_SAMPLES / (SAMPLE_RATE / 10);
/// Inferences per session: partials spaced 250 ms apart, closings and the final.
pub const MAX_SESSION_INFERENCES: usize = MAX_SESSION_SAMPLES / MIN_PARTIAL_SAMPLES + 128;
/// Capacity kept by the window after a closing (two windows).
const RETAINED_WINDOW_SAMPLES: usize = 2 * N_SAMPLES;

/// Admission refused before any computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamLimit {
    ChunkTooLarge,
    SessionTooLong,
    TooManyChunks,
    ComputeBudget,
}

impl StreamLimit {
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::ChunkTooLarge => "audio chunk > 30 s",
            Self::SessionTooLong => "STT session > 30 min of audio",
            Self::TooManyChunks => "session chunk quota exhausted",
            Self::ComputeBudget => "session inference budget exhausted",
        }
    }
}

/// Turns successive decodings of a prefix into append-only deltas.
///
/// Trailing whitespace and incomplete UTF-8 (`U+FFFD`) wait for the next
/// token, so that the concatenation of the deltas equals the trimmed final text.
pub(super) struct TextDeltas {
    emitted: String,
    separator: bool,
}

impl TextDeltas {
    /// `separator` prefixes the first delta with a space (non-initial window).
    pub(super) fn new(separator: bool) -> Self {
        Self {
            emitted: String::new(),
            separator,
        }
    }

    pub(super) fn update(&mut self, decoded: &str) -> Option<String> {
        let visible = decoded.trim();
        if visible.ends_with('\u{FFFD}')
            || visible.len() <= self.emitted.len()
            || !visible.starts_with(self.emitted.as_str())
        {
            return None;
        }
        let mut delta = visible[self.emitted.len()..].to_string();
        if self.emitted.is_empty() && self.separator {
            delta.insert(0, ' ');
        }
        self.emitted = visible.to_string();
        Some(delta)
    }

    /// Emits the rest of the final text, trailing `U+FFFD` included: after the
    /// last token nothing will complete the character, and the concatenation of
    /// the deltas must equal the returned text.
    ///
    /// The ByteLevel decoding of a prefix only changes by a trailing `U+FFFD`,
    /// held back by [`Self::update`]: the emitted text stays a prefix of the final one.
    pub(super) fn finish(&mut self, decoded: &str) -> Option<String> {
        let visible = decoded.trim();
        let rest = visible.strip_prefix(self.emitted.as_str())?;
        if rest.is_empty() {
            return None;
        }
        let mut delta = rest.to_string();
        if self.emitted.is_empty() && self.separator {
            delta.insert(0, ' ');
        }
        self.emitted = visible.to_string();
        Some(delta)
    }
}

/// State visible after an audio chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WhisperStreamUpdate {
    /// Stabilized text: closed windows, then the LocalAgreement-2 agreement.
    pub committed: String,
    /// Remainder of the last hypothesis, still liable to change.
    pub partial: String,
}

/// STT session with incremental input (mono 16 kHz PCM).
#[derive(Debug, Default)]
pub struct WhisperStream {
    window: Vec<f32>,
    closed: Vec<String>,
    committed: Vec<String>,
    previous: Vec<String>,
    /// Hypothesis computed on exactly `window.len()` samples.
    last: Option<(usize, String)>,
    /// Last returned state; its `partial` is served again when inference is skipped.
    last_update: WhisperStreamUpdate,
    received: usize,
    chunks: usize,
    inferences: usize,
}

impl WhisperStream {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Samples received since the session was opened.
    #[must_use]
    pub fn received_samples(&self) -> usize {
        self.received
    }

    /// Inferences consumed since opening.
    #[must_use]
    pub fn inferences(&self) -> usize {
        self.inferences
    }

    /// Checks that a chunk of `samples` samples can be accepted.
    ///
    /// # Errors
    ///
    /// Returns the limit that was hit; the session is left unchanged.
    pub fn admit(&self, samples: usize) -> std::result::Result<(), StreamLimit> {
        if samples > MAX_CHUNK_SAMPLES {
            return Err(StreamLimit::ChunkTooLarge);
        }
        if self.received + samples > MAX_SESSION_SAMPLES {
            return Err(StreamLimit::SessionTooLong);
        }
        if self.chunks >= MAX_SESSION_CHUNKS {
            return Err(StreamLimit::TooManyChunks);
        }
        // Worst case for a chunk: two closings and one hypothesis or the final.
        if self.inferences + 3 > MAX_SESSION_INFERENCES {
            return Err(StreamLimit::ComputeBudget);
        }
        Ok(())
    }

    /// Adds a chunk, closes the complete windows and updates the hypothesis.
    ///
    /// Less than 250 ms of new audio (empty chunk included) returns the last
    /// state without running inference.
    ///
    /// `transcribe` is the batch transcription of at most 30 s.
    ///
    /// # Errors
    ///
    /// Returns an error if the chunk exceeds a session limit
    /// ([`Self::admit`]), or propagates the failure of `transcribe`.
    pub fn push(
        &mut self,
        chunk: &[f32],
        transcribe: &mut dyn FnMut(&[f32]) -> Result<String>,
    ) -> Result<WhisperStreamUpdate> {
        self.append(chunk, transcribe)?;
        let fresh = match &self.last {
            Some((len, _)) => self.window.len().saturating_sub(*len),
            None => self.window.len(),
        };
        if fresh < MIN_PARTIAL_SAMPLES {
            // A closing may have completed `committed` without a new hypothesis.
            let partial = match self.last {
                Some(_) => std::mem::take(&mut self.last_update.partial),
                None => String::new(),
            };
            return Ok(self.snapshot(partial));
        }
        self.inferences += 1;
        let hypothesis = transcribe(&self.window[..self.window.len().min(N_SAMPLES)])?;
        let words: Vec<String> = hypothesis.split_whitespace().map(str::to_owned).collect();
        let agreed = self
            .previous
            .iter()
            .zip(&words)
            .take_while(|(a, b)| a == b)
            .count();
        if agreed > self.committed.len() && words.starts_with(&self.committed) {
            self.committed = words[..agreed].to_vec();
        }
        let partial = words[self.committed.len().min(words.len())..].join(" ");
        self.previous = words;
        self.last = Some((self.window.len(), hypothesis));
        Ok(self.snapshot(partial))
    }

    fn snapshot(&mut self, partial: String) -> WhisperStreamUpdate {
        let committed = self
            .closed
            .iter()
            .map(String::as_str)
            .chain(self.committed.iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join(" ");
        self.last_update = WhisperStreamUpdate { committed, partial };
        self.last_update.clone()
    }

    /// Adds the PCM and transcribes each window whose batch cut is known.
    fn append(
        &mut self,
        chunk: &[f32],
        transcribe: &mut dyn FnMut(&[f32]) -> Result<String>,
    ) -> Result<()> {
        self.admit(chunk.len())
            .map_err(|limit| InferError::Config(limit.message().to_string()))?;
        self.window.extend_from_slice(chunk);
        self.received += chunk.len();
        self.chunks += 1;
        while self.window.len() > N_SAMPLES + HOP {
            let cut = audio_segments(&self.window[..=N_SAMPLES + HOP])
                .first()
                .map_or(N_SAMPLES, |range| range.end);
            self.inferences += 1;
            let text = transcribe(&self.window[..cut])?;
            if !text.is_empty() {
                self.closed.push(text);
            }
            self.window.drain(..cut);
            // `drain` keeps the capacity: a peak must not stay allocated.
            self.window.shrink_to(RETAINED_WINDOW_SAMPLES);
            self.committed.clear();
            self.previous.clear();
            self.last = None;
        }
        Ok(())
    }

    /// Adds a last chunk (possibly empty), ends the session and returns the
    /// final text, identical to the batch text over all the PCM received.
    ///
    /// With no audio since the last [`Self::push`], the hypothesis already
    /// decoded on the same window is reused: greedy decoding is deterministic.
    ///
    /// # Errors
    ///
    /// Propagates the failure of `transcribe`.
    pub fn finish(
        mut self,
        chunk: &[f32],
        transcribe: &mut dyn FnMut(&[f32]) -> Result<String>,
    ) -> Result<String> {
        self.append(chunk, transcribe)?;
        let mut texts = self.closed;
        match self.last {
            Some((len, text)) if len == self.window.len() && len <= N_SAMPLES => texts.push(text),
            _ => {
                for range in audio_segments(&self.window) {
                    if !range.is_empty() {
                        self.inferences += 1;
                        texts.push(transcribe(&self.window[range])?);
                    }
                }
            }
        }
        texts.retain(|text| !text.is_empty());
        Ok(texts.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deltas_concatenate_to_the_trimmed_text() {
        let mut deltas = TextDeltas::new(false);
        let steps = [
            " Bon",
            " Bonjour",
            " Bonjour ",
            " Bonjour \u{FFFD}",
            " Bonjour à",
            " Bonjour à tous.",
        ];
        let out: String = steps.iter().filter_map(|s| deltas.update(s)).collect();
        assert_eq!(out, "Bonjour à tous.");
        // A final text ending in an invalid byte is still emitted in full.
        let mut broken = TextDeltas::new(false);
        let mut out: String = [" Ça", " Ça va \u{FFFD}"]
            .iter()
            .filter_map(|s| broken.update(s))
            .collect();
        assert_eq!(out, "Ça");
        out.extend(broken.finish(" Ça va \u{FFFD}"));
        assert_eq!(out, "Ça va \u{FFFD}");
        assert_eq!(broken.finish(" Ça va \u{FFFD}"), None);
        let mut sep = TextDeltas::new(true);
        assert_eq!(sep.finish("\u{FFFD}").as_deref(), Some(" \u{FFFD}"));
        let mut next = TextDeltas::new(true);
        assert_eq!(next.update(" Suite").as_deref(), Some(" Suite"));
        assert_eq!(next.update(" Suite.").as_deref(), Some("."));
    }

    /// Fake transcription: one word per second of audio, `w<absolute second>`.
    fn fake(samples: &[f32]) -> Result<String> {
        let base = samples.first().map_or(0, |&s| s as usize);
        Ok((0..samples.len() / 16_000)
            .map(|second| format!("w{}", base + second))
            .collect::<Vec<_>>()
            .join(" "))
    }

    /// PCM where each sample equals its absolute second (increasing energy).
    fn pcm(seconds: usize) -> Vec<f32> {
        (0..seconds * 16_000).map(|i| (i / 16_000) as f32).collect()
    }

    fn batch(samples: &[f32]) -> Result<String> {
        let mut texts = Vec::new();
        for range in audio_segments(samples) {
            texts.push(fake(&samples[range])?);
        }
        texts.retain(|text| !text.is_empty());
        Ok(texts.join(" "))
    }

    #[test]
    fn local_agreement_commits_words_seen_twice() -> Result<()> {
        let mut stream = WhisperStream::new();
        let mut hypotheses = ["a b", "a b c", "a x c d", "a x c d"].into_iter();
        let mut transcribe = |_: &[f32]| Ok(hypotheses.next().unwrap_or_default().to_string());
        let first = stream.push(&[0.0; MIN_PARTIAL_SAMPLES], &mut transcribe)?;
        assert_eq!(
            (first.committed.as_str(), first.partial.as_str()),
            ("", "a b")
        );
        let second = stream.push(&[0.0; MIN_PARTIAL_SAMPLES], &mut transcribe)?;
        assert_eq!(
            (second.committed.as_str(), second.partial.as_str()),
            ("a b", "c")
        );
        // A hypothesis that contradicts the agreement removes nothing from the stabilized text.
        let third = stream.push(&[0.0; MIN_PARTIAL_SAMPLES], &mut transcribe)?;
        assert_eq!(
            (third.committed.as_str(), third.partial.as_str()),
            ("a b", "c d")
        );
        Ok(())
    }

    #[test]
    fn long_stream_matches_batch_cuts_and_reuses_last_hypothesis() -> Result<()> {
        let samples = pcm(75);
        let expected = batch(&samples)?;
        for chunk in [1_600, 16_000, 7_777, N_SAMPLES] {
            let mut stream = WhisperStream::new();
            let calls = std::cell::Cell::new(0);
            let mut counted = |s: &[f32]| {
                calls.set(calls.get() + 1);
                fake(s)
            };
            for part in samples.chunks(chunk) {
                stream.push(part, &mut counted)?;
                assert!(stream.window.len() <= N_SAMPLES + HOP);
            }
            let before = calls.get();
            assert_eq!(stream.received_samples(), samples.len());
            assert_eq!(stream.finish(&[], &mut counted)?, expected);
            // A last chunk < 250 ms skips the hypothesis: the final recomputes it.
            let tail = samples.len() % chunk;
            if chunk >= MIN_PARTIAL_SAMPLES && (tail == 0 || tail >= MIN_PARTIAL_SAMPLES) {
                assert_eq!(calls.get(), before, "last hypothesis reused");
            }
            // Partials spaced at least 250 ms apart, plus closings and the final.
            assert!(calls.get() <= samples.len() / MIN_PARTIAL_SAMPLES + 4);
        }
        Ok(())
    }

    #[test]
    fn empty_and_short_chunks_skip_inference_but_keep_state() -> Result<()> {
        let mut stream = WhisperStream::new();
        let calls = std::cell::Cell::new(0);
        let mut counted = |s: &[f32]| {
            calls.set(calls.get() + 1);
            Ok(format!("mot{}", s.len()))
        };
        assert_eq!(
            stream.push(&[], &mut counted)?,
            WhisperStreamUpdate::default()
        );
        assert_eq!(calls.get(), 0, "empty window: no inference");
        let first = stream.push(&[0.0; MIN_PARTIAL_SAMPLES], &mut counted)?;
        assert_eq!(calls.get(), 1);
        for _ in 0..3 {
            assert_eq!(stream.push(&[], &mut counted)?, first);
            assert_eq!(stream.push(&[0.0; 100], &mut counted)?, first);
        }
        assert_eq!(calls.get(), 1, "empty or < 250 ms chunks: no inference");
        stream.push(&[0.0; MIN_PARTIAL_SAMPLES], &mut counted)?;
        assert_eq!((calls.get(), stream.inferences()), (2, 2));
        Ok(())
    }

    #[test]
    fn admission_limits_reject_before_any_change() {
        let mut stream = WhisperStream::new();
        let mut never = |_: &[f32]| -> Result<String> { panic!("no inference expected") };
        assert_eq!(stream.admit(MAX_CHUNK_SAMPLES), Ok(()));
        assert_eq!(
            stream.admit(MAX_CHUNK_SAMPLES + 1),
            Err(StreamLimit::ChunkTooLarge)
        );
        assert!(stream
            .push(&vec![0.0; MAX_CHUNK_SAMPLES + 1], &mut never)
            .is_err());
        assert_eq!((stream.received_samples(), stream.window.len()), (0, 0));
        stream.received = MAX_SESSION_SAMPLES - 10;
        assert_eq!(stream.admit(11), Err(StreamLimit::SessionTooLong));
        assert_eq!(stream.admit(10), Ok(()));
        stream.chunks = MAX_SESSION_CHUNKS;
        assert_eq!(stream.admit(0), Err(StreamLimit::TooManyChunks));
        stream.chunks = 0;
        stream.inferences = MAX_SESSION_INFERENCES - 2;
        assert_eq!(stream.admit(0), Err(StreamLimit::ComputeBudget));
        assert!(stream.finish(&[], &mut never).is_err());
    }

    #[test]
    fn closed_windows_release_retained_memory() -> Result<()> {
        let mut stream = WhisperStream::new();
        let samples = pcm(150);
        for part in samples.chunks(MAX_CHUNK_SAMPLES) {
            stream.push(part, &mut fake)?;
            assert!(stream.window.len() <= N_SAMPLES + HOP);
            assert!(stream.window.capacity() <= RETAINED_WINDOW_SAMPLES);
        }
        assert_eq!(stream.finish(&[], &mut fake)?, batch(&samples)?);
        Ok(())
    }

    #[test]
    fn finish_after_window_overflow_splits_like_batch() -> Result<()> {
        // 30 s + 5 ms: the batch cut goes past the partial window.
        let samples: Vec<f32> = pcm(31)[..N_SAMPLES + 80].to_vec();
        let mut stream = WhisperStream::new();
        stream.push(&samples[..1600], &mut fake)?;
        assert_eq!(
            stream.finish(&samples[1600..], &mut fake)?,
            batch(&samples)?
        );
        Ok(())
    }
}
