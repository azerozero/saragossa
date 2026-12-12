//! NeMo log-mel front end of Nemotron-3-Diarization and frame stacking.
//!
//! Reproduces `NemotronAsrStreamingFeatureExtractor` (transformers 5.22) in
//! offline mode: pre-emphasis 0.97, centered 512-point STFT (zero padding),
//! symmetric 400-point Hann window centered in the frame, power spectrum,
//! 128-band Slaney mel bank (0-8 kHz, librosa Slaney normalization),
//! `ln(x + 2^-24)`, no per-band normalization. The `floor(L / hop)` frame
//! produced by centering is masked (zeroed), as in the reference.

use crate::{InferError, Result};
use rayon::prelude::*;
use rustfft::num_complex::Complex;
use std::sync::{Arc, OnceLock};

pub(super) const SAMPLE_RATE: usize = 16_000;
pub(super) const HOP: usize = 160;
const N_FFT: usize = 512;
const WIN: usize = 400;
const N_FREQS: usize = N_FFT / 2 + 1;
const PREEMPHASIS: f32 = 0.97;
const LOG_GUARD: f32 = 1.0 / 16_777_216.0; // 2^-24

/// Log-mel `[frames_total, n_mels]` (frame-major) and number of valid frames.
pub(super) struct MelFeatures {
    pub data: Vec<f32>,
    pub frames_total: usize,
    pub frames_valid: usize,
}

/// Mel bank with the bounds of the non-zero bins of each filter.
pub(super) struct MelBank {
    filters: Vec<f32>,
    spans: Vec<(usize, usize)>,
}

impl MelBank {
    pub(super) fn new(n_mels: usize) -> Self {
        let filters = build_mel_filters(n_mels);
        // Sparse bins: each frequency touches at most two triangular filters.
        let spans = filters
            .chunks_exact(N_FREQS)
            .map(|row| {
                let first = row.iter().position(|w| *w != 0.0).unwrap_or(0);
                let last = row.iter().rposition(|w| *w != 0.0).map_or(first, |i| i + 1);
                (first, last)
            })
            .collect();
        Self { filters, spans }
    }

    /// One frame: `buf` already holds the windowed signal, `out` receives the `n_mels` log-mel values.
    fn row(&self, buf: &mut [Complex<f32>], out: &mut [f32]) {
        fft_512().process(buf);
        let mut power = [0.0_f32; N_FREQS];
        for (p, value) in power.iter_mut().zip(buf.iter()) {
            // The reference takes the magnitude, then squares it again.
            let magnitude = (value.re * value.re + value.im * value.im).sqrt();
            *p = magnitude * magnitude;
        }
        for ((o, &(first, last)), filter) in out
            .iter_mut()
            .zip(&self.spans)
            .zip(self.filters.chunks_exact(N_FREQS))
        {
            let acc: f32 = filter[first..last]
                .iter()
                .zip(&power[first..])
                .map(|(w, p)| w * p)
                .sum();
            *o = (acc + LOG_GUARD).ln();
        }
    }
}

pub(super) fn log_mel(samples: &[f32], n_mels: usize) -> Result<MelFeatures> {
    if samples.is_empty() {
        return Err(InferError::Dimension("diarization: empty audio".into()));
    }
    let bank = MelBank::new(n_mels);
    let window = window();
    let pad = N_FFT / 2;
    let mut padded = vec![0.0_f32; samples.len() + 2 * pad];
    padded[pad] = samples[0];
    for i in 1..samples.len() {
        padded[pad + i] = samples[i] - PREEMPHASIS * samples[i - 1];
    }
    let frames_total = 1 + samples.len() / HOP;
    let frames_valid = samples.len() / HOP;
    let mut data = vec![0.0_f32; frames_total * n_mels];
    data.par_chunks_mut(n_mels)
        .take(frames_valid)
        .enumerate()
        .for_each_init(
            || vec![Complex::new(0.0_f32, 0.0); N_FFT],
            |buf, (frame, row)| {
                let start = frame * HOP;
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = Complex::new(padded[start + i] * window[i], 0.0);
                }
                bank.row(buf, row);
            },
        );
    Ok(MelFeatures {
        data,
        frames_total,
        frames_valid,
    })
}

/// Incremental log-mel: same operations as `log_mel`, state bounded to one
/// window of 512 pre-emphasized samples.
pub(super) struct MelStream {
    bank: MelBank,
    n_mels: usize,
    /// Pre-emphasized samples starting at absolute index `base`.
    pre: Vec<f32>,
    base: usize,
    total: usize,
    last_raw: f32,
    next_frame: usize,
}

impl MelStream {
    pub(super) fn new(n_mels: usize) -> Self {
        Self {
            bank: MelBank::new(n_mels),
            n_mels,
            pre: Vec::new(),
            base: 0,
            total: 0,
            last_raw: 0.0,
            next_frame: 0,
        }
    }

    pub(super) fn push(&mut self, samples: &[f32]) {
        for &s in samples {
            self.pre.push(if self.total == 0 {
                s
            } else {
                s - PREEMPHASIS * self.last_raw
            });
            self.last_raw = s;
            self.total += 1;
        }
    }

    /// Valid frames: `floor(total / HOP)` once the signal is finished.
    pub(super) fn frames_valid(&self) -> usize {
        self.total / HOP
    }

    /// Computes the frames whose window is fully known (or all valid
    /// frames if `finished`, the rest of the signal being zero).
    pub(super) fn ready(&mut self, finished: bool) -> Vec<f32> {
        let window = window();
        let half = N_FFT / 2;
        let mut out = Vec::new();
        let mut buf = vec![Complex::new(0.0_f32, 0.0); N_FFT];
        loop {
            let f = self.next_frame;
            let known = if finished {
                f < self.frames_valid()
            } else {
                f * HOP + half <= self.total
            };
            if !known {
                break;
            }
            for (i, slot) in buf.iter_mut().enumerate() {
                let v = (f * HOP + i)
                    .checked_sub(half)
                    .filter(|&idx| idx < self.total)
                    .map_or(0.0, |idx| self.pre[idx - self.base]);
                *slot = Complex::new(v * window[i], 0.0);
            }
            let at = out.len();
            out.resize(at + self.n_mels, 0.0);
            self.bank.row(&mut buf, &mut out[at..]);
            self.next_frame += 1;
        }
        // The next frame reads from `next_frame * HOP - half`.
        let keep_from = (self.next_frame * HOP).saturating_sub(half).min(self.total);
        self.pre.drain(..keep_from - self.base);
        self.base = keep_from;
        out
    }
}

/// Stacks `factor` consecutive frames (zeros for the incomplete final group):
/// `[ceil(frames / factor), factor * n_mels]`, row `t` = frames `t*factor..`.
pub(super) fn stack_frames(mel: &[f32], frames: usize, n_mels: usize, factor: usize) -> Vec<f32> {
    let groups = frames.div_ceil(factor);
    let mut out = vec![0.0_f32; groups * factor * n_mels];
    out[..frames * n_mels].copy_from_slice(&mel[..frames * n_mels]);
    out
}

fn window() -> &'static [f32; N_FFT] {
    static WINDOW: OnceLock<[f32; N_FFT]> = OnceLock::new();
    WINDOW.get_or_init(|| {
        // torch.hann_window(400, periodic=False), centered by torch.stft in 512.
        let mut w = [0.0_f32; N_FFT];
        let offset = (N_FFT - WIN) / 2;
        for i in 0..WIN {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / (WIN - 1) as f64;
            w[offset + i] = (0.5 - 0.5 * phase.cos()) as f32;
        }
        w
    })
}

fn fft_512() -> &'static Arc<dyn rustfft::Fft<f32>> {
    static FFT: OnceLock<Arc<dyn rustfft::Fft<f32>>> = OnceLock::new();
    FFT.get_or_init(|| rustfft::FftPlanner::<f32>::new().plan_fft_forward(N_FFT))
}

/// Banc mel `librosa.filters.mel(sr=16000, n_fft=512, norm="slaney")` en f32,
/// `[n_mels, 257]`, computed in f64 with the two f32 roundings of librosa.
pub(super) fn build_mel_filters(n_mels: usize) -> Vec<f32> {
    let hz_to_mel = |f: f64| {
        let f_sp = 200.0 / 3.0;
        let logstep = 6.4_f64.ln() / 27.0;
        if f >= 1000.0 {
            15.0 + (f / 1000.0).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| {
        let f_sp = 200.0 / 3.0;
        let logstep = 6.4_f64.ln() / 27.0;
        if m >= 15.0 {
            1000.0 * (logstep * (m - 15.0)).exp()
        } else {
            f_sp * m
        }
    };
    let fmax = SAMPLE_RATE as f64 / 2.0;
    let (mel_min, mel_max) = (hz_to_mel(0.0), hz_to_mel(fmax));
    let points = n_mels + 2;
    let mel_f: Vec<f64> = (0..points)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f64 / (points - 1) as f64))
        .collect();
    let fft_freqs: Vec<f64> = (0..N_FREQS)
        .map(|i| i as f64 * SAMPLE_RATE as f64 / N_FFT as f64)
        .collect();
    let mut weights = vec![0.0_f32; n_mels * N_FREQS];
    for m in 0..n_mels {
        let enorm = 2.0 / (mel_f[m + 2] - mel_f[m]);
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = -(mel_f[m] - freq) / (mel_f[m + 1] - mel_f[m]);
            let upper = (mel_f[m + 2] - freq) / (mel_f[m + 2] - mel_f[m + 1]);
            let w = lower.min(upper).max(0.0) as f32;
            weights[m * N_FREQS + k] = (f64::from(w) * enorm) as f32;
        }
    }
    weights
}
