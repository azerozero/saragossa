//! Offline diarization with `nvidia/Nemotron-3-Diarization` (Streaming Sortformer).
//!
//! Weights published by NVIDIA under the OpenMDW-1.1 license: use, modification and
//! redistribution are allowed, provided the license and its
//! notices are kept with the weights. This module embeds no weights.
//!
//! Pipeline, after transformers 5.22 (`modeling_nemotron3_diarization.py`):
//!
//! 1. NeMo log-mel, 128 bands, 10 ms frames (`frontend`);
//! 2. stacking of 8 frames (no conv2D) then a `1024 → 512` projection;
//! 3. split into chunks of 340 frames of 80 ms (+40 lookahead),
//!    preceded by the speaker cache and the FIFO (`cache`);
//! 4. input LayerNorm, 31 pre-norm Transformer layers (d = 512, 8 heads,
//!    RoPE rotate-half θ = 10⁴, positions reset to zero at each chunk,
//!    GELU FFN 2048), final LayerNorm;
//! 5. `512 → 192` projection, sub-pixel conv1d (k = 3) that goes back up to 10 ms,
//!    head `ReLU → dense → ReLU → 8 logits`, sigmoid;
//! 6. segments: probability > 0.5 per speaker, no merging and no minimum duration.
//!
//! On Metal, the 31 layers go through Whisper's resident encoder (one
//! command buffer per chunk) with in-place RoPE on q and k.

mod cache;
mod frontend;
mod stream;

pub use stream::{DiarizationStream, StreamUpdate};
#[cfg(gpu_metal)]
type Resident = Option<crate::metal_backend::WhisperResidentEncoder>;
#[cfg(not(gpu_metal))]
type Resident = ();

use crate::{
    gelu, layer_norm, load_float_tensors, ForwardRuntime, InferError, Linear, Result, Tensor,
};
use cache::{CachePolicy, SpeakerCache};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

const LAYER_NORM_EPS: f32 = 1.0e-5;
/// Activity threshold of `Nemotron3DiarizationProcessor.extract_speaker_dict`.
pub const DEFAULT_THRESHOLD: f32 = 0.5;

#[derive(Deserialize)]
struct RawConfig {
    audio_config: RawAudioConfig,
    head_config: RawHeadConfig,
    streaming_config: RawStreamingConfig,
    chunk_length: usize,
    chunk_right_context: usize,
    #[serde(default)]
    chunk_left_context: usize,
    fifo_length: usize,
    speaker_cache_update_period: usize,
}

#[derive(Deserialize)]
struct RawAudioConfig {
    hidden_act: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_hidden_layers: usize,
    num_mel_bins: usize,
    subsampling_factor: usize,
    rope_parameters: RawRope,
}

#[derive(Deserialize)]
struct RawRope {
    rope_theta: f32,
    #[serde(default = "one")]
    partial_rotary_factor: f32,
}

fn one() -> f32 {
    1.0
}

#[derive(Deserialize)]
struct RawHeadConfig {
    hidden_size: usize,
    num_speakers: usize,
}

#[derive(Deserialize)]
struct RawStreamingConfig {
    speaker_cache_length: usize,
    speaker_cache_silence_frames_per_speaker: usize,
    prediction_score_threshold: f32,
    latest_frames_score_boost: f32,
    strong_boost_rate: f32,
    weak_boost_rate: f32,
    min_positive_scores_rate: f32,
}

/// Relevant configuration of `config.json`.
#[derive(Clone, Debug)]
pub struct DiarizationConfig {
    pub hidden_size: usize,
    pub heads: usize,
    pub layers: usize,
    pub num_mel_bins: usize,
    pub subsampling: usize,
    pub rope_theta: f32,
    pub head_hidden: usize,
    pub num_speakers: usize,
    pub chunk_length: usize,
    pub chunk_right_context: usize,
    pub chunk_left_context: usize,
    cache: CachePolicy,
}

impl DiarizationConfig {
    /// Reads and validates `config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is missing, invalid or describes an
    /// unsupported variant (activation, GQA, partial RoPE).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|source| InferError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let raw: RawConfig = serde_json::from_slice(&bytes)
            .map_err(|e| InferError::Config(format!("{}: {e}", path.display())))?;
        let a = &raw.audio_config;
        let unsupported = |what: String| Err(InferError::Config(format!("diarisation: {what}")));
        if a.hidden_act != "gelu" {
            return unsupported(format!("hidden_act={} (gelu expected)", a.hidden_act));
        }
        if a.num_key_value_heads != a.num_attention_heads {
            return unsupported("GQA not supported".into());
        }
        if a.rope_parameters.partial_rotary_factor != 1.0 {
            return unsupported("partial RoPE not supported".into());
        }
        if a.intermediate_size == 0 || raw.head_config.num_speakers == 0 {
            return unsupported("inconsistent dimensions".into());
        }
        let s = &raw.streaming_config;
        let speakers = raw.head_config.num_speakers;
        let budget = (s.speaker_cache_length / speakers)
            .checked_sub(s.speaker_cache_silence_frames_per_speaker)
            .ok_or_else(|| InferError::Config("diarization: speaker cache too short".into()))?
            as f32;
        let config = Self {
            hidden_size: a.hidden_size,
            heads: a.num_attention_heads,
            layers: a.num_hidden_layers,
            num_mel_bins: a.num_mel_bins,
            subsampling: a.subsampling_factor,
            rope_theta: a.rope_parameters.rope_theta,
            head_hidden: raw.head_config.hidden_size,
            num_speakers: speakers,
            chunk_length: raw.chunk_length,
            chunk_right_context: raw.chunk_right_context,
            chunk_left_context: raw.chunk_left_context,
            cache: CachePolicy {
                cache_length: s.speaker_cache_length,
                fifo_length: raw.fifo_length,
                update_period: raw.speaker_cache_update_period,
                silence_frames: s.speaker_cache_silence_frames_per_speaker,
                score_threshold: s.prediction_score_threshold,
                latest_boost: s.latest_frames_score_boost,
                min_positive: (budget * s.min_positive_scores_rate).floor() as usize,
                strong_boosted: (budget * s.strong_boost_rate).floor() as usize,
                weak_boosted: (budget * s.weak_boost_rate).floor() as usize,
                num_speakers: speakers,
            },
        };
        config.validate()?;
        Ok(config)
    }

    // Public fields can be modified after the file is read.
    fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.heads == 0
            || !self.hidden_size.is_multiple_of(self.heads)
            || !(self.hidden_size / self.heads).is_multiple_of(2)
            || self.subsampling == 0
            || self.num_mel_bins == 0
            || self.head_hidden == 0
            || self.chunk_length == 0
            || self.num_speakers == 0
        {
            return Err(InferError::Config(
                "diarization: inconsistent dimensions".into(),
            ));
        }
        if self.cache.num_speakers != self.num_speakers
            || self.cache.cache_length / self.num_speakers < self.cache.silence_frames
        {
            return Err(InferError::Config(
                "diarization: inconsistent speaker cache".into(),
            ));
        }
        Ok(())
    }
}

struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        layer_norm(x, &self.weight, &self.bias, LAYER_NORM_EPS)
    }
}

struct Layer {
    ln1: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    /// `[q; k; v]` stacked into a single GEMM (opt-in, see `with_fused_qkv`).
    qkv: Option<Linear>,
    o: Linear,
    ln2: Norm,
    fc1: Linear,
    fc2: Linear,
}

/// Diarization model loaded in f32.
pub struct DiarizationModel {
    config: DiarizationConfig,
    embed: Linear,
    input_ln: Norm,
    layers: Vec<Layer>,
    final_ln: Norm,
    proj: Linear,
    /// Conv1d `[out, in, 3]` reread as `[out, in * 3]` for an im2col GEMM.
    upsampler: Linear,
    dense: Linear,
    out_proj: Linear,
    silence: Vec<f32>,
}

/// Speech interval of a speaker, in 10 ms frames (`end` exclusive).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SpeakerSegment {
    pub speaker: usize,
    pub start_frame: usize,
    pub end_frame: usize,
}

impl SpeakerSegment {
    /// Start in seconds.
    #[must_use]
    pub fn start_seconds(&self) -> f64 {
        self.start_frame as f64 * FRAME_SECONDS
    }

    /// End in seconds.
    #[must_use]
    pub fn end_seconds(&self) -> f64 {
        self.end_frame as f64 * FRAME_SECONDS
    }
}

const FRAME_SECONDS: f64 = frontend::HOP as f64 / frontend::SAMPLE_RATE as f64;

/// Per-frame probabilities at 10 ms and thresholded segments.
#[derive(Clone, Debug)]
pub struct Diarization {
    /// `[frames, num_speakers]`, speakers in order of arrival.
    pub probabilities: Tensor,
    pub segments: Vec<SpeakerSegment>,
}

fn take(tensors: &mut HashMap<String, Tensor>, key: &str) -> Result<Tensor> {
    tensors
        .remove(key)
        .ok_or_else(|| InferError::MissingWeight(key.to_string()))
}

fn take_linear(tensors: &mut HashMap<String, Tensor>, prefix: &str) -> Result<Linear> {
    let weight = take(tensors, &format!("{prefix}.weight"))?;
    let bias = tensors.remove(&format!("{prefix}.bias"));
    Linear::new(weight, bias)
}

fn take_norm(tensors: &mut HashMap<String, Tensor>, prefix: &str) -> Result<Norm> {
    Ok(Norm {
        weight: take(tensors, &format!("{prefix}.weight"))?,
        bias: take(tensors, &format!("{prefix}.bias"))?,
    })
}

fn expect_shape(tensor: &Tensor, shape: &[usize], key: &str) -> Result<()> {
    if tensor.shape() == shape {
        Ok(())
    } else {
        Err(InferError::Shape(format!(
            "{key}: expected {shape:?}, got {:?}",
            tensor.shape()
        )))
    }
}

impl DiarizationModel {
    /// Loads `config.json` and `model.safetensors` from a local directory.
    ///
    /// # Errors
    ///
    /// Returns an error if a file, a weight or a shape is missing.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let config = DiarizationConfig::from_file(dir.join("config.json"))?;
        let weights = dir.join("model.safetensors");
        if !weights.is_file() {
            return Err(InferError::MissingArtifact {
                path: weights,
                what: "model.safetensors",
            });
        }
        Self::from_tensors(config, load_float_tensors(weights)?)
    }

    /// Builds the model from already loaded tensors (🤗 keys).
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration is invalid, if a weight is missing
    /// or does not have the expected shape.
    pub fn from_tensors(config: DiarizationConfig, mut t: HashMap<String, Tensor>) -> Result<Self> {
        config.validate()?;
        let (d, sub, mels) = (config.hidden_size, config.subsampling, config.num_mel_bins);
        let p = "model.audio_tower";
        let embed_w = take(&mut t, &format!("{p}.embedder.projection.weight"))?;
        expect_shape(&embed_w, &[d, sub * mels], "embedder.projection")?;
        let mut layers = Vec::with_capacity(config.layers);
        for i in 0..config.layers {
            let l = format!("{p}.layers.{i}");
            layers.push(Layer {
                ln1: take_norm(&mut t, &format!("{l}.layer_norm1"))?,
                q: take_linear(&mut t, &format!("{l}.self_attn.q_proj"))?,
                k: take_linear(&mut t, &format!("{l}.self_attn.k_proj"))?,
                v: take_linear(&mut t, &format!("{l}.self_attn.v_proj"))?,
                qkv: None,
                o: take_linear(&mut t, &format!("{l}.self_attn.o_proj"))?,
                ln2: take_norm(&mut t, &format!("{l}.layer_norm2"))?,
                fc1: take_linear(&mut t, &format!("{l}.mlp.fc1"))?,
                fc2: take_linear(&mut t, &format!("{l}.mlp.fc2"))?,
            });
        }
        let hh = config.head_hidden;
        let proj_w = take(&mut t, "model.proj.weight")?;
        expect_shape(&proj_w, &[hh, d], "model.proj.weight")?;
        let proj = Linear::new(proj_w, t.remove("model.proj.bias"))?;
        let up_w = take(&mut t, "model.upsampler.conv.weight")?;
        expect_shape(&up_w, &[hh * sub, hh, 3], "upsampler.conv")?;
        let up_w = Tensor::from_vec(vec![hh * sub, hh * 3], up_w.data().to_vec())?;
        let up_b = take(&mut t, "model.upsampler.conv.bias")?;
        let silence = take(&mut t, "silence_embeds")?;
        expect_shape(&silence, &[d], "silence_embeds")?;
        let out_proj = take_linear(&mut t, "classifier.out_proj")?;
        if out_proj.weight().shape() != [config.num_speakers, hh] {
            return Err(InferError::Shape("classifier.out_proj".into()));
        }
        let fused = crate::runtime_flags::diar_fused_qkv();
        let model = Self {
            embed: Linear::new(embed_w, None)?,
            input_ln: take_norm(&mut t, &format!("{p}.input_layer_norm"))?,
            layers,
            final_ln: take_norm(&mut t, &format!("{p}.layer_norm"))?,
            proj,
            upsampler: Linear::new(up_w, Some(up_b))?,
            dense: take_linear(&mut t, "classifier.dense")?,
            out_proj,
            silence: silence.data().to_vec(),
            config,
        };
        if fused {
            model.with_fused_qkv(true)
        } else {
            Ok(model)
        }
    }

    /// Groups (or ungroups) the q, k, v projections of each layer into a
    /// single `[3d, d]` matmul. Opt-in: `SARAGOSSA_DIAR_FUSED_QKV=1` at
    /// construction. Also applies to the resident Metal encoder, built after
    /// the call (one `[3d, d]` GEMM then an exact split).
    ///
    /// # Errors
    ///
    /// Returns an error if the projection shapes differ.
    pub fn with_fused_qkv(mut self, on: bool) -> Result<Self> {
        for l in &mut self.layers {
            l.qkv = if on {
                fuse_qkv(&l.q, &l.k, &l.v)?
            } else {
                None
            };
        }
        Ok(self)
    }

    /// Model configuration.
    #[must_use]
    pub fn config(&self) -> &DiarizationConfig {
        &self.config
    }

    /// Diarizes a 16 kHz mono signal: probabilities then segments at threshold 0.5.
    ///
    /// # Errors
    ///
    /// Returns an error if the audio is empty or if a computation fails.
    pub fn diarize(&self, samples: &[f32], runtime: ForwardRuntime<'_>) -> Result<Diarization> {
        let probabilities = self.speaker_probabilities(samples, runtime)?;
        let segments = speaker_segments(&probabilities, DEFAULT_THRESHOLD)?;
        Ok(Diarization {
            probabilities,
            segments,
        })
    }

    /// Activity probabilities `[frames, num_speakers]`, one frame per 10 ms
    /// (`floor(len / 160)` frames, the masked centering frame excluded).
    ///
    /// # Errors
    ///
    /// Returns an error if the audio is empty or if a computation fails.
    pub fn speaker_probabilities(
        &self,
        samples: &[f32],
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let c = &self.config;
        let (d, sub, s) = (c.hidden_size, c.subsampling, c.num_speakers);
        let mel = frontend::log_mel(samples, c.num_mel_bins)?;
        let stacked = frontend::stack_frames(&mel.data, mel.frames_total, c.num_mel_bins, sub);
        let groups = mel.frames_total.div_ceil(sub);
        let stacked = Tensor::from_vec(vec![groups, sub * c.num_mel_bins], stacked)?;
        let embeds = self.embed.forward_batched(&stacked, runtime)?;
        // An encoder frame is valid if its first mel frame is. Only the
        // last one may not be: it stays a query (the head's conv1d
        // reads its neighbor) but drops out of the attention keys.
        let frames_enc = groups;
        let valid_enc = (0..groups)
            .take_while(|g| g * sub < mel.frames_valid)
            .count();
        if valid_enc == 0 {
            return Err(InferError::Dimension(
                "diarization: audio shorter than one frame".into(),
            ));
        }
        let embeds = embeds.data();

        let resident = self.resident_for(runtime)?;
        let mut cache = SpeakerCache::new(c.cache.clone(), d);
        let mut probs = Vec::with_capacity(frames_enc * sub * s);
        let mut start = 0;
        while start < frames_enc {
            let end = (start + c.chunk_length).min(frames_enc);
            let context_start = start.saturating_sub(c.chunk_left_context);
            let chunk_end = (end + c.chunk_right_context).min(frames_enc);
            probs.extend(self.encode_chunk(
                &mut cache,
                &embeds[context_start * d..chunk_end * d],
                (start - context_start, end - start),
                chunk_end.saturating_sub(valid_enc),
                &resident,
                runtime,
            )?);
            start = end;
        }
        probs.truncate(mel.frames_valid * s);
        Tensor::from_vec(vec![mel.frames_valid, s], probs)
    }

    /// Resident Metal encoder, or nothing on CPU.
    fn resident_for(&self, runtime: ForwardRuntime<'_>) -> Result<Resident> {
        #[cfg(gpu_metal)]
        {
            runtime
                .metal_executor()
                .map(|metal| self.build_resident(metal))
                .transpose()
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = runtime;
            Ok(())
        }
    }

    /// One chunk: `window` = embeddings `[left context, chunk, lookahead]`
    /// (`lookback`, `new` in encoder frames), `masked_tail` frames masked at
    /// the end. Updates the cache and returns the probabilities of the `new` frames.
    fn encode_chunk(
        &self,
        cache: &mut SpeakerCache,
        window: &[f32],
        (lookback, new): (usize, usize),
        masked_tail: usize,
        resident: &Resident,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let (d, sub, s) = (c.hidden_size, c.subsampling, c.num_speakers);
        let mut input = cache.prefix();
        let cached = input.len() / d;
        input.extend_from_slice(window);
        let rows = input.len() / d;
        // The masked frame, if present, is always the last of the input.
        let key_rows = rows - masked_tail;
        let input = Tensor::from_vec(vec![rows, d], input)?;
        let normed = self.input_ln.forward(&input)?;
        #[cfg(gpu_metal)]
        let hidden = match (runtime.metal_executor(), resident.as_ref()) {
            (Some(metal), Some(enc)) => {
                metal.encode_whisper_encoder_keys(&normed, enc, key_rows)?
            }
            _ => self.encode_cpu(normed, key_rows, runtime)?,
        };
        #[cfg(not(gpu_metal))]
        let hidden = {
            let _ = resident;
            self.encode_cpu(normed, key_rows, runtime)?
        };
        let step_probs = self.head(&hidden, runtime)?;
        // Mean of the 8 sub-frames: per-encoder-frame probabilities of the cache.
        let mut pooled: Vec<f32> = step_probs
            .chunks_exact(sub * s)
            .flat_map(|group| {
                (0..s).map(move |k| (0..sub).map(|j| group[j * s + k]).sum::<f32>() / sub as f32)
            })
            .collect();
        // Zero probabilities on the masked frame, like `probs * mask`.
        pooled[key_rows * s..].fill(0.0);
        cache.update(input.data(), &pooled, &self.silence, new, lookback);
        let first = (cached + lookback) * sub * s;
        Ok(step_probs[first..first + new * sub * s].to_vec())
    }

    /// CPU oracle of the 31 layers (or per-op Metal for the GEMMs); only the first
    /// `key_rows` frames serve as keys.
    fn encode_cpu(
        &self,
        mut h: Tensor,
        key_rows: usize,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let heads = self.config.heads;
        let head_dim = self.config.hidden_size / heads;
        let inv_freq = crate::rope::inv_freq(head_dim, self.config.rope_theta);
        for layer in &self.layers {
            let x = layer.ln1.forward(&h)?;
            let (mut q, mut k, v) = match &layer.qkv {
                Some(qkv) => split_qkv(&qkv.forward_batched(&x, runtime)?)?,
                None => (
                    layer.q.forward_batched(&x, runtime)?,
                    layer.k.forward_batched(&x, runtime)?,
                    layer.v.forward_batched(&x, runtime)?,
                ),
            };
            rope_in_place(&mut q, heads, &inv_freq)?;
            rope_in_place(&mut k, heads, &inv_freq)?;
            let (rows, dim) = k.as_matrix()?;
            let (k, v) = if key_rows < rows {
                (
                    Tensor::from_vec(vec![key_rows, dim], k.data()[..key_rows * dim].to_vec())?,
                    Tensor::from_vec(vec![key_rows, dim], v.data()[..key_rows * dim].to_vec())?,
                )
            } else {
                (k, v)
            };
            let ctx =
                crate::audio_attention::multi_head_attention(&q, &k, &v, heads, false, runtime)?;
            h = h.add(&layer.o.forward_batched(&ctx, runtime)?)?;
            let x = layer.ln2.forward(&h)?;
            let ff = layer
                .fc2
                .forward_batched(&gelu(&layer.fc1.forward_batched(&x, runtime)?), runtime)?;
            h = h.add(&ff)?;
        }
        self.final_ln.forward(&h)
    }

    /// `[rows, d]` → sigmoids `[rows * 8, S]`: proj, sub-pixel conv1d, head.
    fn head(&self, hidden: &Tensor, runtime: ForwardRuntime<'_>) -> Result<Vec<f32>> {
        let (rows, _) = hidden.as_matrix()?;
        let hh = self.config.head_hidden;
        let sub = self.config.subsampling;
        let x = self.proj.forward_batched(hidden, runtime)?;
        let cols = conv3_im2col(x.data(), rows, hh);
        let up = self
            .upsampler
            .forward_batched(&Tensor::from_vec(vec![rows, hh * 3], cols)?, runtime)?;
        // `[rows, sub * hh]` reread as `[rows * sub, hh]` (reference reshape).
        let up = Tensor::from_vec(
            vec![rows * sub, hh],
            up.data().iter().map(|v| v.max(0.0)).collect(),
        )?;
        let x = self
            .dense
            .forward_batched(&up, runtime)?
            .map(|v| v.max(0.0));
        let logits = self.out_proj.forward_batched(&x, runtime)?;
        Ok(logits
            .data()
            .iter()
            .map(|&v| 1.0 / (1.0 + (-v).exp()))
            .collect())
    }

    #[cfg(gpu_metal)]
    fn build_resident(
        &self,
        metal: &crate::MetalExecutor,
    ) -> Result<crate::metal_backend::WhisperResidentEncoder> {
        use crate::metal_backend::{
            WhisperResidentEncoder, WhisperResidentLayer, WhisperResidentNorm, WhisperResidentProj,
        };
        let proj = |linear: &Linear| -> Result<WhisperResidentProj> {
            let crate::LinearWeight::Dense(tensor) = linear.weight() else {
                return Err(InferError::Config(
                    "resident diarization: non-dense projection".into(),
                ));
            };
            Ok(WhisperResidentProj {
                weight: Some(metal.cached_buffer_from_f32(tensor.data(), "diar_proj_w")?),
                bias: match linear.bias() {
                    Some(b) => Some(metal.cached_buffer_from_f32(b.data(), "diar_proj_b")?),
                    None => None,
                },
                // NOTE: f32 GEMM; Whisper's bf16 path is not enabled here.
                weight_na: None,
                weight_bf16: None,
            })
        };
        // NOTE: inert slot of a q/k/v replaced by `qkv`.
        let separate = |linear: &Linear, fused: bool| -> Result<WhisperResidentProj> {
            if !fused {
                return proj(linear);
            }
            Ok(WhisperResidentProj {
                weight: None,
                bias: None,
                weight_na: None,
                weight_bf16: None,
            })
        };
        let norm = |n: &Norm| -> Result<WhisperResidentNorm> {
            Ok(WhisperResidentNorm {
                weight: metal.cached_buffer_from_f32(n.weight.data(), "diar_ln_w")?,
                bias: metal.cached_buffer_from_f32(n.bias.data(), "diar_ln_b")?,
            })
        };
        let layers = self
            .layers
            .iter()
            .map(|l| {
                Ok(WhisperResidentLayer {
                    self_ln: norm(&l.ln1)?,
                    // Fused: the separate q/k/v are never read, so avoid
                    // duplicating ~3d² weights per layer on the GPU.
                    q: separate(&l.q, l.qkv.is_some())?,
                    k: separate(&l.k, l.qkv.is_some())?,
                    v: separate(&l.v, l.qkv.is_some())?,
                    qkv: l.qkv.as_ref().map(proj).transpose()?,
                    o: proj(&l.o)?,
                    final_ln: norm(&l.ln2)?,
                    fc1: proj(&l.fc1)?,
                    fc2: proj(&l.fc2)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(WhisperResidentEncoder {
            layers,
            encoder_ln: norm(&self.final_ln)?,
            d_model: self.config.hidden_size,
            heads: self.config.heads,
            ffn_dim: self.layers.first().map_or(0, |l| l.fc1.weight().shape()[0]),
            eps: LAYER_NORM_EPS,
            rope_theta: Some(self.config.rope_theta),
        })
    }
}

/// Stacks the dense q, k, v weights (zero biases if only one has one);
/// `None` if a projection is not dense.
fn fuse_qkv(q: &Linear, k: &Linear, v: &Linear) -> Result<Option<Linear>> {
    let parts = [q, k, v];
    let mut weights = Vec::new();
    for l in parts {
        let crate::LinearWeight::Dense(w) = l.weight() else {
            return Ok(None);
        };
        weights.push(w);
    }
    let (rows, cols) = weights[0].as_matrix()?;
    if weights.iter().any(|w| w.shape() != [rows, cols]) {
        return Err(InferError::Shape(
            "diarization: q/k/v of different shapes".into(),
        ));
    }
    let data: Vec<f32> = weights
        .iter()
        .flat_map(|w| w.data().iter().copied())
        .collect();
    let bias = if parts.iter().any(|l| l.bias().is_some()) {
        let b: Vec<f32> = parts
            .iter()
            .flat_map(|l| l.bias().map_or(vec![0.0; rows], |b| b.data().to_vec()))
            .collect();
        Some(Tensor::from_vec(vec![3 * rows], b)?)
    } else {
        None
    };
    Linear::new(Tensor::from_vec(vec![3 * rows, cols], data)?, bias).map(Some)
}

/// `[rows, 3d]` → three `[rows, d]` matrices.
fn split_qkv(x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let (rows, width) = x.as_matrix()?;
    let d = width / 3;
    let part = |i: usize| {
        let data: Vec<f32> = x
            .data()
            .chunks_exact(width)
            .flat_map(|r| r[i * d..(i + 1) * d].iter().copied())
            .collect();
        Tensor::from_vec(vec![rows, d], data)
    };
    Ok((part(0)?, part(1)?, part(2)?))
}

/// RoPE rotate-half (convention 🤗 `rotate_half`), positions `0..rows`.
fn rope_in_place(x: &mut Tensor, heads: usize, inv_freq: &[f32]) -> Result<()> {
    let (rows, dim) = x.as_matrix()?;
    let head_dim = dim / heads;
    let half = head_dim / 2;
    let mut data = x.data().to_vec();
    for pos in 0..rows {
        for head in 0..heads {
            let base = pos * dim + head * head_dim;
            for (i, f) in inv_freq.iter().enumerate().take(half) {
                let (sin, cos) = (pos as f32 * f).sin_cos();
                let (a, b) = (data[base + i], data[base + i + half]);
                data[base + i] = a * cos - b * sin;
                data[base + i + half] = b * cos + a * sin;
            }
        }
    }
    *x = Tensor::from_vec(vec![rows, dim], data)?;
    Ok(())
}

/// im2col of a k = 3 conv1d, padding 1: row `t` = `[x[t-1+k][c]]` stored at
/// `c * 3 + k`, the memory order of the `[out, in, k]` weight.
fn conv3_im2col(x: &[f32], rows: usize, channels: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * channels * 3];
    for t in 0..rows {
        for k in 0..3 {
            let Some(src) = (t + k).checked_sub(1).filter(|&s| s < rows) else {
                continue;
            };
            for c in 0..channels {
                out[(t * channels + c) * 3 + k] = x[src * channels + c];
            }
        }
    }
    out
}

/// Segments `probability > threshold` per speaker, sorted by start then
/// speaker (`extract_speaker_dict` of the reference).
///
/// # Errors
///
/// Returns an error if `probabilities` is not a matrix.
pub fn speaker_segments(probabilities: &Tensor, threshold: f32) -> Result<Vec<SpeakerSegment>> {
    let (frames, speakers) = probabilities.as_matrix()?;
    let p = probabilities.data();
    let mut segments = Vec::new();
    for speaker in 0..speakers {
        let mut open = None;
        for t in 0..=frames {
            let active = t < frames && p[t * speakers + speaker] > threshold;
            match (active, open) {
                (true, None) => open = Some(t),
                (false, Some(start_frame)) => {
                    segments.push(SpeakerSegment {
                        speaker,
                        start_frame,
                        end_frame: t,
                    });
                    open = None;
                }
                _ => {}
            }
        }
    }
    segments.sort_by_key(|s| (s.start_frame, s.speaker));
    Ok(segments)
}

/// Segments in RTTM format (`SPEAKER uri 1 start duration <NA> <NA> speaker_k <NA> <NA>`).
#[must_use]
pub fn to_rttm(segments: &[SpeakerSegment], uri: &str) -> String {
    let mut out = String::new();
    for s in segments {
        let _ = writeln!(
            out,
            "SPEAKER {uri} 1 {:.2} {:.2} <NA> <NA> speaker_{} <NA> <NA>",
            s.start_seconds(),
            s.end_seconds() - s.start_seconds(),
            s.speaker
        );
    }
    out
}

/// Segments as JSON: `[{"speaker", "start", "end"}]`, seconds.
#[must_use]
pub fn to_json(segments: &[SpeakerSegment]) -> serde_json::Value {
    serde_json::Value::Array(
        segments
            .iter()
            .map(|s| {
                serde_json::json!({
                    "speaker": s.speaker,
                    "start": (s.start_seconds() * 100.0).round() / 100.0,
                    "end": (s.end_seconds() * 100.0).round() / 100.0,
                })
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests;
