//! Input audio buffer and `server_vad` speech detection.
//!
//! Energy-based VAD: RMS over 20 ms frames, with hysteresis (hold threshold
//! below the entry threshold). Speech starts after [`MIN_SPEECH_MS`] of
//! consecutive voiced frames, so a click or a breath does not interrupt a
//! response; it stops after `silence_duration_ms` of silence. The committed
//! utterance keeps `prefix_padding_ms` of audio before the detected start.
//!
//! NOTE: fixed energy threshold, no model and no adaptation to background
//! noise; switch to a learned VAD (Silero) if false starts show up in noisy rooms.

use super::events::TurnDetection;

/// Minimum speech duration before `speech_started`.
pub(super) const MIN_SPEECH_MS: u32 = 250;
/// Maximum utterance or manual buffer, beyond which audio is rejected (VAD
/// off) or the utterance is force-committed (VAD on).
pub(super) const MAX_BUFFER_MS: u64 = 120_000;
/// Ratio between the hold threshold and the entry threshold.
const HYSTERESIS: f32 = 0.6;
/// Two PCM16 steps keep even the lower hold threshold above one step of noise.
const MIN_RMS: f32 = 2.0 / 32_768.0;

/// Entry RMS for `threshold` (0..1, OpenAI default 0.5 -> 0.02, about
/// -34 dBFS). The client tunes it through `threshold`.
pub(super) fn rms_threshold(threshold: f32) -> f32 {
    (threshold * threshold * 0.08).max(MIN_RMS)
}

/// VAD transition.
#[derive(Debug, PartialEq)]
pub(super) enum VadEvent {
    Started { audio_start_ms: u64 },
    Stopped { audio_end_ms: u64, audio: Vec<f32> },
}

/// Audio received since the last commit, at the input rate.
#[derive(Default)]
pub(super) struct InputBuffer {
    rate: u32,
    audio: Vec<f32>,
    /// Tail of `audio` not yet cut into a frame.
    pending: usize,
    /// Samples cut into frames since the session start, at `rate`.
    framed: u64,
    /// Milliseconds already counted before the last rate change.
    base_ms: u64,
    speech: bool,
    voiced: usize,
    silence: usize,
}

impl InputBuffer {
    /// Appends `samples` at `rate`; with `vad`, returns the transitions. `Err` if
    /// the manual buffer overflows (the audio is dropped).
    pub(super) fn push(
        &mut self,
        samples: &[f32],
        rate: u32,
        vad: Option<TurnDetection>,
    ) -> Result<Vec<VadEvent>, &'static str> {
        if rate != self.rate {
            // Format change: the audio in progress is no longer meaningful.
            self.base_ms = self.position_ms();
            self.framed = 0;
            self.rate = rate;
            self.clear();
        }
        let max = (MAX_BUFFER_MS * u64::from(rate) / 1000) as usize;
        let Some(vad) = vad else {
            if self.audio.len() + samples.len() > max {
                return Err("input audio buffer full (120 s), commit or clear");
            }
            self.audio.extend_from_slice(samples);
            return Ok(Vec::new());
        };
        self.audio.extend_from_slice(samples);
        self.pending += samples.len();
        let frame = (rate / 50) as usize;
        let samples_of = |ms: u32| (u64::from(ms) * u64::from(rate) / 1000) as usize;
        let on = rms_threshold(vad.threshold);
        let mut events = Vec::new();
        while self.pending >= frame {
            let start = self.audio.len() - self.pending;
            let chunk = &self.audio[start..start + frame];
            let rms = (chunk.iter().map(|s| s * s).sum::<f32>() / frame as f32).sqrt();
            self.pending -= frame;
            self.framed += frame as u64;
            if !self.speech {
                self.voiced = if rms >= on { self.voiced + frame } else { 0 };
                if self.voiced >= samples_of(MIN_SPEECH_MS) {
                    self.speech = true;
                    self.silence = 0;
                    events.push(VadEvent::Started {
                        audio_start_ms: self.ms_at(self.framed - self.voiced as u64),
                    });
                } else {
                    // Outside speech, only the prefix and the current voiced run count.
                    let keep = samples_of(vad.prefix_padding_ms) + self.voiced + self.pending;
                    if self.audio.len() > keep {
                        self.audio.drain(..self.audio.len() - keep);
                    }
                }
            } else {
                self.silence = if rms < on * HYSTERESIS {
                    self.silence + frame
                } else {
                    0
                };
                let full = self.audio.len() - self.pending >= max;
                if self.silence >= samples_of(vad.silence_duration_ms) || full {
                    let tail = self.audio.split_off(self.audio.len() - self.pending);
                    let audio = std::mem::replace(&mut self.audio, tail);
                    events.push(VadEvent::Stopped {
                        audio_end_ms: self.ms_at(self.framed - self.silence as u64),
                        audio,
                    });
                    self.speech = false;
                    self.voiced = 0;
                    self.silence = 0;
                }
            }
        }
        Ok(events)
    }

    /// True while an utterance is detected.
    #[cfg(test)]
    pub(super) fn in_speech(&self) -> bool {
        self.speech
    }

    /// Commits the buffer: returns all received audio and restarts empty.
    pub(super) fn take(&mut self) -> Vec<f32> {
        let audio = std::mem::take(&mut self.audio);
        self.clear();
        audio
    }

    /// Clears the buffer.
    pub(super) fn clear(&mut self) {
        self.audio.clear();
        self.pending = 0;
        self.speech = false;
        self.voiced = 0;
        self.silence = 0;
    }

    /// Rate of the buffered audio (0 before the first append).
    pub(super) fn rate(&self) -> u32 {
        self.rate
    }

    /// Duration of the current buffer.
    pub(super) fn buffered_ms(&self) -> u64 {
        if self.rate == 0 {
            return 0;
        }
        self.audio.len() as u64 * 1000 / u64::from(self.rate)
    }

    fn position_ms(&self) -> u64 {
        self.ms_at(self.framed)
    }

    fn ms_at(&self, samples: u64) -> u64 {
        if self.rate == 0 {
            return self.base_ms;
        }
        self.base_ms + samples * 1000 / u64::from(self.rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;

    fn tone(ms: u32, amplitude: f32) -> Vec<f32> {
        let n = (RATE / 1000 * ms) as usize;
        (0..n)
            .map(|i| amplitude * (i as f32 * 440.0 * std::f32::consts::TAU / RATE as f32).sin())
            .collect()
    }

    fn vad() -> Option<TurnDetection> {
        Some(TurnDetection {
            silence_duration_ms: 300,
            prefix_padding_ms: 100,
            ..TurnDetection::default()
        })
    }

    /// Pushes in 30 ms chunks (not aligned with the 20 ms frames).
    fn feed(buffer: &mut InputBuffer, samples: &[f32]) -> Vec<VadEvent> {
        samples
            .chunks(480)
            .flat_map(|chunk| {
                buffer
                    .push(chunk, RATE, vad())
                    .expect("invariant: VAD active")
            })
            .collect()
    }

    #[test]
    fn speech_between_silences_starts_and_stops_with_prefix_padding() {
        let mut buffer = InputBuffer::default();
        let mut signal = tone(1000, 0.0);
        signal.extend(tone(800, 0.3));
        signal.extend(tone(600, 0.0));
        let events = feed(&mut buffer, &signal);
        let [VadEvent::Started { audio_start_ms }, VadEvent::Stopped {
            audio_end_ms,
            audio,
        }] = events.as_slice()
        else {
            panic!("invariant: one start then one stop: {events:?}");
        };
        assert_eq!(*audio_start_ms, 1000);
        assert_eq!(*audio_end_ms, 1800);
        // 100 ms prefix + speech + trailing silence (300 ms).
        assert_eq!(audio.len(), (RATE / 1000 * (100 + 800 + 300)) as usize);
        assert!(!buffer.in_speech());
    }

    #[test]
    fn short_burst_and_quiet_noise_never_start_speech() {
        let mut buffer = InputBuffer::default();
        let mut signal = tone(200, 0.0);
        signal.extend(tone(200, 0.3)); // < 250 ms
        signal.extend(tone(500, 0.0));
        signal.extend(tone(2000, 0.005)); // below the threshold
        assert!(feed(&mut buffer, &signal).is_empty());
        // Outside speech, the buffer keeps only the prefix.
        assert!(buffer.buffered_ms() <= 100 + 30);
    }

    #[test]
    fn silence_neither_starts_nor_holds_speech_at_tiny_thresholds() {
        for threshold in [0.0, 1.0e-6] {
            let mut buffer = InputBuffer::default();
            let detection = TurnDetection {
                threshold,
                silence_duration_ms: 300,
                ..TurnDetection::default()
            };
            let mut signal = tone(400, 0.0);
            let quiet = vec![1.0 / 32_768.0; RATE as usize * 300 / 1000];
            signal.extend_from_slice(&quiet);
            signal.extend(tone(400, 0.3));
            signal.extend(quiet);
            let events = buffer
                .push(&signal, RATE, Some(detection))
                .expect("invariant: VAD active");
            assert!(matches!(
                events.as_slice(),
                [
                    VadEvent::Started {
                        audio_start_ms: 700
                    },
                    VadEvent::Stopped {
                        audio_end_ms: 1100,
                        ..
                    }
                ]
            ));
            assert!(!buffer.in_speech());
        }
        assert_eq!(rms_threshold(0.5), 0.02);
    }

    #[test]
    fn hysteresis_keeps_speech_through_a_softer_passage() {
        let mut buffer = InputBuffer::default();
        let on = rms_threshold(0.5);
        // Amplitude of a sine whose RMS is 0.8 x the entry threshold: below the
        // entry, above the hold (0.6).
        let soft = 0.8 * on * std::f32::consts::SQRT_2;
        let mut signal = tone(400, 0.3);
        signal.extend(tone(1000, soft));
        signal.extend(tone(400, 0.3));
        let events = feed(&mut buffer, &signal);
        assert!(
            matches!(events.as_slice(), [VadEvent::Started { .. }]),
            "{events:?}"
        );
        assert!(buffer.in_speech());
    }

    #[test]
    fn manual_buffer_takes_everything_and_refuses_overflow() {
        let mut buffer = InputBuffer::default();
        buffer.push(&tone(500, 0.0), RATE, None).expect("buffer");
        assert_eq!(buffer.buffered_ms(), 500);
        assert_eq!(buffer.take().len(), 8000);
        assert_eq!(buffer.buffered_ms(), 0);
        let huge = vec![0.0; (MAX_BUFFER_MS as usize + 1) * 16];
        assert!(buffer.push(&huge, RATE, None).is_err());
        assert_eq!(buffer.buffered_ms(), 0);
    }
}
