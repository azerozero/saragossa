//! Tampon d'entrée audio et détection de parole `server_vad`.
//!
//! VAD à énergie : RMS sur des trames de 20 ms, avec hystérésis (seuil de
//! maintien plus bas que le seuil d'entrée). La parole commence après
//! [`MIN_SPEECH_MS`] de trames voisées consécutives, pour qu'un clic ou un
//! souffle n'interrompe pas une réponse ; elle s'arrête après
//! `silence_duration_ms` de silence. L'énoncé validé garde `prefix_padding_ms`
//! d'audio avant le début détecté.
//!
//! ponytail: seuil d'énergie fixe, sans modèle ni adaptation au bruit de fond ;
//! un VAD appris (Silero) si les faux départs se voient en salle bruyante.

use super::events::TurnDetection;

/// Durée minimale de parole avant `speech_started`.
pub(super) const MIN_SPEECH_MS: u32 = 250;
/// Énoncé ou tampon manuel maximal, au-delà duquel l'audio est refusé (VAD
/// coupée) ou l'énoncé validé de force (VAD active).
pub(super) const MAX_BUFFER_MS: u64 = 120_000;
/// Rapport entre seuil de maintien et seuil d'entrée.
const HYSTERESIS: f32 = 0.6;

/// RMS d'entrée pour `threshold` (0..1, défaut OpenAI 0,5 → 0,02, soit
/// environ −34 dBFS). Le réglage passe par `threshold` du client.
pub(super) fn rms_threshold(threshold: f32) -> f32 {
    threshold * threshold * 0.08
}

/// Transition de la VAD.
#[derive(Debug, PartialEq)]
pub(super) enum VadEvent {
    Started { audio_start_ms: u64 },
    Stopped { audio_end_ms: u64, audio: Vec<f32> },
}

/// Audio reçu depuis la dernière validation, à la fréquence d'entrée.
#[derive(Default)]
pub(super) struct InputBuffer {
    rate: u32,
    audio: Vec<f32>,
    /// Queue de `audio` pas encore découpée en trame.
    pending: usize,
    /// Échantillons découpés en trames depuis le début de session, à `rate`.
    framed: u64,
    /// Millisecondes déjà comptées avant le dernier changement de fréquence.
    base_ms: u64,
    speech: bool,
    voiced: usize,
    silence: usize,
}

impl InputBuffer {
    /// Ajoute `samples` à `rate` ; avec `vad`, rend les transitions. `Err` si
    /// le tampon manuel déborde (audio ignoré).
    pub(super) fn push(
        &mut self,
        samples: &[f32],
        rate: u32,
        vad: Option<TurnDetection>,
    ) -> Result<Vec<VadEvent>, &'static str> {
        if rate != self.rate {
            // Changement de format : l'audio en cours n'a plus de sens.
            self.base_ms = self.position_ms();
            self.framed = 0;
            self.rate = rate;
            self.clear();
        }
        let max = (MAX_BUFFER_MS * u64::from(rate) / 1000) as usize;
        let Some(vad) = vad else {
            if self.audio.len() + samples.len() > max {
                return Err("tampon audio d'entrée plein (120 s), valider ou vider");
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
                    // Hors parole, seuls le préfixe et la série voisée en cours comptent.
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

    /// Vrai pendant un énoncé détecté.
    #[cfg(test)]
    pub(super) fn in_speech(&self) -> bool {
        self.speech
    }

    /// Valide le tampon : rend tout l'audio reçu et repart à vide.
    pub(super) fn take(&mut self) -> Vec<f32> {
        let audio = std::mem::take(&mut self.audio);
        self.clear();
        audio
    }

    /// Vide le tampon.
    pub(super) fn clear(&mut self) {
        self.audio.clear();
        self.pending = 0;
        self.speech = false;
        self.voiced = 0;
        self.silence = 0;
    }

    /// Fréquence de l'audio en tampon (0 avant le premier ajout).
    pub(super) fn rate(&self) -> u32 {
        self.rate
    }

    /// Durée du tampon courant.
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

    /// Pousse par morceaux de 30 ms (non alignés sur les trames de 20 ms).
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
            panic!("invariant: un départ puis un arrêt: {events:?}");
        };
        assert_eq!(*audio_start_ms, 1000);
        assert_eq!(*audio_end_ms, 1800);
        // Préfixe de 100 ms + parole + silence de fin (300 ms).
        assert_eq!(audio.len(), (RATE / 1000 * (100 + 800 + 300)) as usize);
        assert!(!buffer.in_speech());
    }

    #[test]
    fn short_burst_and_quiet_noise_never_start_speech() {
        let mut buffer = InputBuffer::default();
        let mut signal = tone(200, 0.0);
        signal.extend(tone(200, 0.3)); // < 250 ms
        signal.extend(tone(500, 0.0));
        signal.extend(tone(2000, 0.005)); // sous le seuil
        assert!(feed(&mut buffer, &signal).is_empty());
        // Hors parole, le tampon ne garde que le préfixe.
        assert!(buffer.buffered_ms() <= 100 + 30);
    }

    #[test]
    fn hysteresis_keeps_speech_through_a_softer_passage() {
        let mut buffer = InputBuffer::default();
        let on = rms_threshold(0.5);
        // Amplitude d'une sinusoïde dont la RMS vaut 0,8 × seuil d'entrée :
        // sous l'entrée, au-dessus du maintien (0,6).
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
        buffer.push(&tone(500, 0.0), RATE, None).expect("tampon");
        assert_eq!(buffer.buffered_ms(), 500);
        assert_eq!(buffer.take().len(), 8000);
        assert_eq!(buffer.buffered_ms(), 0);
        let huge = vec![0.0; (MAX_BUFFER_MS as usize + 1) * 16];
        assert!(buffer.push(&huge, RATE, None).is_err());
        assert_eq!(buffer.buffered_ms(), 0);
    }
}
