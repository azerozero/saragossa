//! STFT, iSTFT and ERB features of DeepFilterNet3, ported from `libDF/src/lib.rs`.
//!
//! The libDF STFT is "real time": each frame concatenates the last `N - H`
//! samples and the new hop of `H` samples, without centering. The
//! `1 / (N² / 2H)` normalization is applied in analysis only; synthesis is
//! an unnormalized iFFT, windowed and then summed by overlap-add.

use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

/// Model sample rate.
pub const SAMPLE_RATE: u32 = 48_000;
/// FFT and window size (20 ms).
pub const FFT_SIZE: usize = 960;
/// Analysis hop (10 ms).
pub const HOP_SIZE: usize = 480;
/// Number of frequency bins.
pub const FREQ_BINS: usize = FFT_SIZE / 2 + 1;
/// Number of ERB bands.
pub const NB_ERB: usize = 32;
/// Number of low-frequency bins filtered by deep filtering.
pub const NB_DF: usize = 96;
/// Exponential smoothing coefficient of the normalizations: `round(exp(-H/sr/τ), 3)` with τ = 1 s.
const NORM_ALPHA: f32 = 0.99;
const MIN_NB_ERB_FREQS: usize = 2;

/// Vorbis window `sin(π/2 · sin²(π(n + ½)/N))`, whose squares sum to a constant at 50 % overlap.
pub(crate) fn vorbis_window() -> Vec<f32> {
    let half = (FFT_SIZE / 2) as f64;
    (0..FFT_SIZE)
        .map(|i| {
            let s = (0.5 * std::f64::consts::PI * (i as f64 + 0.5) / half).sin();
            (0.5 * std::f64::consts::PI * s * s).sin() as f32
        })
        .collect()
}

fn freq2erb(freq_hz: f32) -> f32 {
    9.265 * (freq_hz / (24.7 * 9.265)).ln_1p()
}

fn erb2freq(n_erb: f32) -> f32 {
    24.7 * 9.265 * ((n_erb / 9.265).exp() - 1.0)
}

/// ERB band widths, in bins, computed like `libDF::erb_fb`.
pub(crate) fn erb_widths() -> Vec<usize> {
    let freq_width = SAMPLE_RATE as f32 / FFT_SIZE as f32;
    let erb_low = freq2erb(0.0);
    let erb_high = freq2erb((SAMPLE_RATE / 2) as f32);
    let step = (erb_high - erb_low) / NB_ERB as f32;
    let mut widths = vec![0_usize; NB_ERB];
    let (mut prev, mut over) = (0_i64, 0_i64);
    for (i, width) in widths.iter_mut().enumerate() {
        let fb = (erb2freq(erb_low + (i + 1) as f32 * step) / freq_width).round() as i64;
        let mut nb = fb - prev - over;
        if nb < MIN_NB_ERB_FREQS as i64 {
            over = MIN_NB_ERB_FREQS as i64 - nb;
            nb = MIN_NB_ERB_FREQS as i64;
        } else {
            over = 0;
        }
        *width = nb.max(0) as usize;
        prev = fb;
    }
    // libDF adds the Nyquist bin to the last band, then removes the excess.
    widths[NB_ERB - 1] += 1;
    let total: usize = widths.iter().sum();
    widths[NB_ERB - 1] = widths[NB_ERB - 1].saturating_sub(total.saturating_sub(FREQ_BINS));
    widths
}

/// Incremental STFT analysis: one hop of `HOP_SIZE` samples yields one frame.
pub(crate) struct Analysis {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    mem: Vec<f32>,
    buf: Vec<Complex32>,
}

impl Analysis {
    pub(crate) fn new(planner: &mut FftPlanner<f32>, window: &[f32]) -> Self {
        Self {
            fft: planner.plan_fft_forward(FFT_SIZE),
            window: window.to_vec(),
            mem: vec![0.0; FFT_SIZE - HOP_SIZE],
            buf: vec![Complex32::default(); FFT_SIZE],
        }
    }

    /// Writes the `FREQ_BINS` bins of the current frame into `out`.
    pub(crate) fn process(&mut self, hop: &[f32], out: &mut [Complex32]) {
        let split = FFT_SIZE - HOP_SIZE;
        for (i, slot) in self.buf.iter_mut().enumerate() {
            let x = if i < split {
                self.mem[i]
            } else {
                hop[i - split]
            };
            *slot = Complex32::new(x * self.window[i], 0.0);
        }
        self.mem.copy_from_slice(hop);
        self.fft.process(&mut self.buf);
        let norm = (2 * HOP_SIZE) as f32 / (FFT_SIZE * FFT_SIZE) as f32;
        for (o, &x) in out.iter_mut().zip(&self.buf[..FREQ_BINS]) {
            *o = x * norm;
        }
    }
}

/// Incremental iSTFT synthesis by overlap-add.
pub(crate) struct Synthesis {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    mem: Vec<f32>,
    buf: Vec<Complex32>,
}

impl Synthesis {
    pub(crate) fn new(planner: &mut FftPlanner<f32>, window: &[f32]) -> Self {
        Self {
            fft: planner.plan_fft_inverse(FFT_SIZE),
            window: window.to_vec(),
            mem: vec![0.0; FFT_SIZE - HOP_SIZE],
            buf: vec![Complex32::default(); FFT_SIZE],
        }
    }

    /// Reconstructs `HOP_SIZE` samples from the half-spectrum `spec`.
    pub(crate) fn process(&mut self, spec: &[Complex32], out: &mut [f32]) {
        // Hermitian spectrum: the imaginary part of DC and Nyquist does not change
        // the real part of the output, like realfft's `c2r`.
        self.buf[..FREQ_BINS].copy_from_slice(spec);
        for (k, &c) in spec
            .iter()
            .enumerate()
            .take(FFT_SIZE - FREQ_BINS + 1)
            .skip(1)
        {
            self.buf[FFT_SIZE - k] = c.conj();
        }
        self.fft.process(&mut self.buf);
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.buf[i].re * self.window[i] + self.mem[i];
        }
        for i in 0..FFT_SIZE - HOP_SIZE {
            self.mem[i] = self.buf[HOP_SIZE + i].re * self.window[HOP_SIZE + i];
        }
    }
}

/// Exponential normalizations of the input features (`band_mean_norm_erb`, `band_unit_norm`).
pub(crate) struct FeatureState {
    widths: Vec<usize>,
    mean: Vec<f32>,
    unit: Vec<f32>,
}

impl FeatureState {
    pub(crate) fn new(widths: Vec<usize>) -> Self {
        let lin = |a: f32, b: f32, n: usize| {
            (0..n)
                .map(|i| a + i as f32 * (b - a) / (n - 1) as f32)
                .collect::<Vec<_>>()
        };
        Self {
            widths,
            mean: lin(-60.0, -90.0, NB_ERB),
            unit: lin(0.001, 0.0001, NB_DF),
        }
    }

    /// Computes `erb[NB_ERB]` (normalized dB) and `cplx[2][NB_DF]` (real plane, then imaginary plane).
    pub(crate) fn process(&mut self, spec: &[Complex32], erb: &mut [f32], cplx: &mut [f32]) {
        let mut start = 0;
        for (band, &width) in self.widths.iter().enumerate() {
            let k = 1.0 / width as f32;
            let power: f32 = spec[start..start + width]
                .iter()
                .map(|c| (c.re * c.re + c.im * c.im) * k)
                .sum();
            start += width;
            let db = (power + 1e-10).log10() * 10.0;
            let s = &mut self.mean[band];
            *s = db * (1.0 - NORM_ALPHA) + *s * NORM_ALPHA;
            erb[band] = (db - *s) / 40.0;
        }
        let (re, im) = cplx.split_at_mut(NB_DF);
        for f in 0..NB_DF {
            let s = &mut self.unit[f];
            *s = spec[f].norm() * (1.0 - NORM_ALPHA) + *s * NORM_ALPHA;
            let d = s.sqrt();
            re[f] = spec[f].re / d;
            im[f] = spec[f].im / d;
        }
    }
}
