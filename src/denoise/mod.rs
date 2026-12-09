//! Real-time DeepFilterNet3 denoising (48 kHz, 10 ms hop), on CPU.
//!
//! Rust port of the model by Schröter et al. (2023), with the official
//! `Rikorose/DeepFilterNet` weights under the MIT / Apache-2.0 dual license.
//! See `docs/voice-isolation.md` for the specification and the measurements.
//!
//! The stream is causal with a two-frame lookahead: each 480-sample hop fed to
//! [`DfStream::process_hop`] returns the hop delayed by
//! [`DfStream::DELAY_SAMPLES`] samples (30 ms, plus one hop of buffering).
//! The low-latency variant `DeepFilterNet3_ll` (no lookahead, 10 ms delay) is
//! selected by the metadata of the loaded model, see
//! `tools/voice/convert_dfn3_onnx.py` and [`DfStream::delay_samples`].

mod dsp;
mod exact_math;
#[cfg(gpu_metal)]
mod gpu;
#[cfg(all(test, gpu_metal))]
mod gpu_probe;
mod layers;
mod network;
mod resample;
mod stream;
pub use resample::StreamResampler;
pub mod wav;
pub use stream::DenoiseStream;
#[cfg(test)]
mod tests;

use std::path::Path;

use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

pub use crate::audio_resample::resample;
use dsp::{Analysis, FeatureState, Synthesis, FREQ_BINS, NB_DF, NB_ERB};
pub use dsp::{FFT_SIZE, HOP_SIZE, SAMPLE_RATE};
use layers::Math;
use network::{Config, NetState, Network, ORDER};

use crate::{InferError, Result};

/// Lookahead (`conv_lookahead` = `df_lookahead`) of standard DFN3, in frames.
#[cfg(test)]
const CONV_LOOKAHEAD: usize = Config::STD.lookahead;

/// Decodes a whole WAV; prefer [`wav::WavStream`] for long files.
///
/// # Errors
/// Rejects invalid headers and samples.
pub fn decode_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let mut reader = wav::WavStream::new(std::io::Cursor::new(bytes)).map_err(InferError::Audio)?;
    let rate = reader.sample_rate();
    let mut output = Vec::new();
    loop {
        let chunk = reader.read_chunk().map_err(InferError::Audio)?;
        if chunk.is_empty() {
            break;
        }
        output.extend(chunk);
    }
    reader
        .finish_input()
        .map_err(|e| InferError::Audio(crate::wire_audio::AudioParseError(e.to_string())))?;
    Ok((output, rate))
}

/// Loaded DeepFilterNet3 model.
pub struct DeepFilterNet3 {
    net: Network,
    widths: Vec<usize>,
    window: Vec<f32>,
}

impl DeepFilterNet3 {
    /// Loads `dfn3.safetensors` (official state dict converted by `tools/voice/convert_dfn3.py`),
    /// or an ONNX-exported variant converted by `tools/voice/convert_dfn3_onnx.py`
    /// (DeepFilterNet3_ll), recognized by its metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if a weight is missing, has an unexpected shape, or if the
    /// checkpoint's ERB bank does not match the libDF one.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let config = Config::from_metadata(&crate::safetensor::load_metadata(path)?)?;
        let weights = crate::safetensor::load_f32_tensors(path)?;
        let net = Network::load(weights, FREQ_BINS, config)?;
        let widths = dsp::erb_widths();
        let mut start = 0;
        for (band, &width) in widths.iter().enumerate() {
            for f in 0..FREQ_BINS {
                let inside = (start..start + width).contains(&f);
                let fb = net.erb_fb[f * NB_ERB + band];
                let inv = net.erb_inv[band * FREQ_BINS + f];
                let ok = if inside {
                    (fb - 1.0 / width as f32).abs() < 1e-6 && inv == 1.0
                } else {
                    fb == 0.0 && inv == 0.0
                };
                if !ok {
                    return Err(InferError::Config(format!(
                        "inconsistent DeepFilterNet3 ERB bank (band {band}, bin {f})"
                    )));
                }
            }
            start += width;
        }
        Ok(Self {
            net,
            widths,
            window: dsp::vorbis_window(),
        })
    }

    /// Denoises a whole mono 48 kHz signal, without delay: equivalent to `df.enhance(pad=True)`.
    ///
    /// # Errors
    ///
    /// Propagates frame processing errors.
    pub fn enhance(&self, audio: &[f32]) -> Result<Vec<f32>> {
        let mut stream = DenoiseStream::new(self);
        let mut out = stream.push(audio)?;
        out.extend(stream.finish()?);
        Ok(out)
    }

    /// Like [`Self::enhance`], with the network batched on the Metal GPU (offline).
    ///
    /// Output is bit-identical to [`Self::enhance_common`]: `exp`, `tanh` and the
    /// sigmoid follow `exact_math` instead of libm, which puts it a few ulp
    /// away from [`Self::enhance`].
    ///
    /// # Errors
    /// Metal errors (no GPU, compilation, execution).
    #[cfg(gpu_metal)]
    pub fn enhance_gpu(&self, audio: &[f32]) -> Result<Vec<f32>> {
        if !self.net.is_std() {
            return Err(InferError::Config(
                "DFN3 GPU path is limited to the standard model (low-latency variant: CPU)".into(),
            ));
        }
        // Pass 1: features of each step, without the network; same frames as the stream.
        let mut record = self.stream();
        record.steps = Steps::Record(Vec::new(), Vec::new());
        let mut stream = DenoiseStream::from_stream(record);
        stream.push(audio)?;
        stream.finish()?;
        let Steps::Record(erb, cplx) =
            std::mem::replace(&mut stream.stream_mut().steps, Steps::Live)
        else {
            return Err(InferError::Config("DFN3 recording lost".into()));
        };
        let (mask, coefs) = gpu::run(&self.net, &erb, &cplx)?;
        // Pass 2: same frames, network outputs replayed.
        let mut replay = self.stream();
        replay.steps = Steps::Replay {
            mask,
            coefs,
            next: 0,
        };
        let mut stream = DenoiseStream::from_stream(replay);
        let mut out = stream.push(audio)?;
        out.extend(stream.finish()?);
        Ok(out)
    }

    /// [`Self::enhance`] in the `Math::Common` variant: CPU reference of the GPU path.
    ///
    /// # Errors
    /// Propagates frame processing errors.
    pub fn enhance_common(&self, audio: &[f32]) -> Result<Vec<f32>> {
        let mut inner = self.stream();
        inner.state.math = Math::Common;
        let mut stream = DenoiseStream::from_stream(inner);
        let mut out = stream.push(audio)?;
        out.extend(stream.finish()?);
        Ok(out)
    }

    /// [`Self::enhance`] in the `Math::Libm` variant (historical, default),
    /// regardless of `SARAGOSSA_DENOISE_COMMON`.
    ///
    /// # Errors
    /// Propagates frame processing errors.
    pub fn enhance_libm(&self, audio: &[f32]) -> Result<Vec<f32>> {
        let mut inner = self.stream();
        inner.state.math = Math::Libm;
        let mut stream = DenoiseStream::from_stream(inner);
        let mut out = stream.push(audio)?;
        out.extend(stream.finish()?);
        Ok(out)
    }

    /// Opens a real-time stream.
    #[must_use]
    pub fn stream(&self) -> DfStream<'_> {
        let mut planner = FftPlanner::new();
        DfStream {
            model: self,
            analysis: Analysis::new(&mut planner, &self.window),
            synthesis: Synthesis::new(&mut planner, &self.window),
            features: FeatureState::new(self.widths.clone()),
            state: self.net.new_state(),
            spec_ring: vec![vec![Complex32::default(); FREQ_BINS]; ORDER],
            lookahead: self.net.config.lookahead,
            frames: 0,
            last_lsnr: 0.0,
            steps: Steps::Live,
            threads: 1,
        }
    }
}

/// Source of a stream's network outputs.
#[cfg_attr(
    not(gpu_metal),
    allow(dead_code, reason = "only the Metal path records and replays")
)]
enum Steps {
    /// CPU network, step by step.
    Live,
    /// Collects the features `[step][NB_ERB]` and `[step][2·NB_DF]` without running the network.
    Record(Vec<f32>, Vec<f32>),
    /// Replays outputs computed in a batch: masks `[step][NB_ERB]`, coefficients `[step][NB_DF·2·ORDER]`.
    Replay {
        mask: Vec<f32>,
        coefs: Vec<f32>,
        next: usize,
    },
}

/// DeepFilterNet3 stream: one 10 ms hop in, one delayed hop out.
pub struct DfStream<'a> {
    model: &'a DeepFilterNet3,
    analysis: Analysis,
    synthesis: Synthesis,
    features: FeatureState,
    state: NetState,
    /// Spectra `t - 4 ..= t`, i.e. `τ − 4 + la ..= τ + la` for the output frame τ = t − la.
    spec_ring: Vec<Vec<Complex32>>,
    /// Model lookahead `la`, in frames (2 in standard, 0 in low latency).
    lookahead: usize,
    frames: usize,
    last_lsnr: f32,
    steps: Steps,
    /// Cores of [`DfStream::process_hops`]; 1 keeps the frame-by-frame path.
    threads: usize,
}

impl DfStream<'_> {
    /// Input → output delay of standard DFN3: `N − H` (STFT) + two lookahead frames.
    pub const DELAY_SAMPLES: usize = FFT_SIZE - HOP_SIZE + 2 * HOP_SIZE;

    /// Input → output delay of the loaded model: `N − H` + `la` lookahead frames
    /// (30 ms in standard, 10 ms in low latency), plus the hop being filled.
    #[must_use]
    pub fn delay_samples(&self) -> usize {
        FFT_SIZE - HOP_SIZE + self.lookahead * HOP_SIZE
    }

    /// Estimated local SNR (dB) of the last frame produced; 0 on the GPU path
    /// (`DeepFilterNet3::enhance_gpu`), which does not compute the LSNR.
    #[must_use]
    pub fn last_lsnr(&self) -> f32 {
        self.last_lsnr
    }

    /// Processes one hop of `HOP_SIZE` samples and writes the output hop.
    ///
    /// # Errors
    ///
    /// Returns an error if `input` or `output` does not have `HOP_SIZE` samples.
    pub fn process_hop(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        if input.len() != HOP_SIZE || output.len() != HOP_SIZE {
            return Err(InferError::Dimension(format!(
                "DeepFilterNet3 hop of {HOP_SIZE} samples expected, got {} → {}",
                input.len(),
                output.len()
            )));
        }
        self.spec_ring.rotate_left(1);
        let (mut erb, mut cplx) = ([0.0_f32; NB_ERB], [0.0_f32; 2 * NB_DF]);
        if let Some(slot) = self.spec_ring.last_mut() {
            self.analysis.process(input, slot);
            self.features.process(slot, &mut erb, &mut cplx);
        }
        self.frames = (self.frames + 1).min(self.lookahead + 1);
        // `pad_feat` skips the first `la` feature frames.
        if self.frames <= self.lookahead {
            output.fill(0.0);
            return Ok(());
        }
        self.emit(&erb, &cplx, output);
        Ok(())
    }

    /// Drains the lookahead at the end of the signal (zero features and spectra, like PyTorch padding).
    #[must_use]
    pub fn finish(&mut self) -> Vec<f32> {
        let mut out = vec![0.0; self.lookahead * HOP_SIZE];
        let zeros = ([0.0_f32; NB_ERB], [0.0_f32; 2 * NB_DF]);
        for hop in out.chunks_exact_mut(HOP_SIZE) {
            self.spec_ring.rotate_left(1);
            if let Some(slot) = self.spec_ring.last_mut() {
                slot.fill(Complex32::default());
            }
            self.emit(&zeros.0, &zeros.1, hop);
        }
        out
    }

    fn emit(&mut self, erb: &[f32], cplx: &[f32], output: &mut [f32]) {
        let live;
        let (mask, coefs): (&[f32], &[f32]) = match &mut self.steps {
            Steps::Live => {
                live = self.model.net.step(&mut self.state, erb, cplx);
                self.last_lsnr = live.lsnr;
                (&live.mask, &live.coefs)
            }
            Steps::Record(e, c) => {
                e.extend_from_slice(erb);
                c.extend_from_slice(cplx);
                output.fill(0.0);
                return;
            }
            Steps::Replay { mask, coefs, next } => {
                let (i, width) = (*next, NB_DF * 2 * ORDER);
                *next += 1;
                (
                    mask.get(i * NB_ERB..(i + 1) * NB_ERB)
                        .expect("invariant: replay follows the recorded frames, same audio"),
                    coefs
                        .get(i * width..(i + 1) * width)
                        .expect("invariant: replay follows the recorded frames, same audio"),
                )
            }
        };
        render(
            &self.model.net,
            &mut self.synthesis,
            &self.spec_ring,
            (mask, coefs),
            output,
        );
    }

    /// Like `process_hop` on each hop of `input`, with the network running on
    /// `threads` cores (see `network::batch`). Output is bit-identical.
    /// Recording and replay on the GPU path stay hop by hop.
    fn process_hops(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        if !matches!(self.steps, Steps::Live) {
            let mut pairs = input
                .chunks_exact(HOP_SIZE)
                .zip(output.chunks_exact_mut(HOP_SIZE));
            return pairs.try_for_each(|(i, o)| self.process_hop(i, o));
        }
        let (mut erbs, mut cplxs, mut rings, mut emits) = (vec![], vec![], vec![], vec![]);
        for hop in input.chunks_exact(HOP_SIZE) {
            self.spec_ring.rotate_left(1);
            let (mut erb, mut cplx) = ([0.0_f32; NB_ERB], [0.0_f32; 2 * NB_DF]);
            if let Some(slot) = self.spec_ring.last_mut() {
                self.analysis.process(hop, slot);
                self.features.process(slot, &mut erb, &mut cplx);
            }
            self.frames = (self.frames + 1).min(self.lookahead + 1);
            let emit = self.frames > self.lookahead;
            if emit {
                erbs.extend(erb);
                cplxs.extend(cplx);
                rings.push(self.spec_ring.clone());
            }
            emits.push(emit);
        }
        let net = &self.model.net;
        let steps = net.step_batch(&mut self.state, &erbs, &cplxs, self.threads);
        let mut steps = steps.iter().zip(&rings);
        for (out, emit) in output.chunks_exact_mut(HOP_SIZE).zip(emits) {
            let next = if emit { steps.next() } else { None };
            match next {
                Some((step, ring)) => {
                    self.last_lsnr = step.lsnr;
                    render(
                        net,
                        &mut self.synthesis,
                        ring,
                        (&step.mask, &step.coefs),
                        out,
                    );
                }
                None => out.fill(0.0),
            }
        }
        Ok(())
    }
}

/// Applies the ERB mask and deep filter to the central spectrum of `ring`, then synthesizes the hop.
fn render(
    net: &Network,
    synthesis: &mut Synthesis,
    ring: &[Vec<Complex32>],
    (mask, coefs): (&[f32], &[f32]),
    output: &mut [f32],
) {
    let center = &ring[ORDER - 1 - net.config.lookahead];
    let inv = &net.erb_inv;
    let mut spec = vec![Complex32::default(); FREQ_BINS];
    for f in NB_DF..FREQ_BINS {
        let gain: f32 = (0..NB_ERB).map(|b| mask[b] * inv[b * FREQ_BINS + f]).sum();
        spec[f] = center[f] * gain;
    }
    for (f, slot) in spec.iter_mut().enumerate().take(NB_DF) {
        let mut acc = Complex32::default();
        for (n, frame) in ring.iter().enumerate().take(ORDER) {
            let c = &coefs[(f * ORDER + n) * 2..][..2];
            acc += frame[f] * Complex32::new(c[0], c[1]);
        }
        *slot = acc;
    }
    synthesis.process(&spec, output);
}
