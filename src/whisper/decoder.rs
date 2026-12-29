//! CPU Whisper decoder, with cross-attention over the audio features.

use super::streaming::TextDeltas;
use super::timestamps::{
    parse_segments, RulesMode, TimestampRules, WhisperSegment, WhisperTranscript,
};
use super::{
    take, take_layer_norm, take_linear, validate_vector, whisper_weights_path, WhisperConfig,
    WhisperEncoder, WhisperLayerNorm, WhisperSelfAttention,
};
use crate::{
    argmax, load_float_tensors, ForwardRuntime, InferError, Linear, Result, RustTokenizer, Tensor,
};
use std::collections::HashMap;
use std::path::Path;

const SOT_TOKEN: &str = "<|startoftranscript|>";
const EOT_TOKEN: &str = "<|endoftext|>";
const TRANSCRIBE_TOKEN: &str = "<|transcribe|>";
const NO_TIMESTAMPS_TOKEN: &str = "<|notimestamps|>";
const TRANSLATE_TOKEN: &str = "<|translate|>";
const FIRST_TIMESTAMP_TOKEN: &str = "<|0.00|>";
/// `<|nospeech|>` depuis large-v3, `<|nocaptions|>` avant.
/// Default openai-whisper thresholds (`no_speech_threshold`, `logprob_threshold`).
const NO_SPEECH_THRESHOLD: f32 = 0.6;
const LOGPROB_THRESHOLD: f64 = -1.0;
const NO_SPEECH_TOKENS: [&str; 2] = ["<|nospeech|>", "<|nocaptions|>"];

/// Receives each decoded piece of text.
type DeltaSink<'a> = dyn FnMut(&str) -> Result<()> + 'a;

#[cfg(all(test, gpu_metal))]
#[path = "audio_ops.rs"]
mod audio_ops;
#[cfg(test)]
#[path = "reference_goldens.rs"]
mod reference_goldens;

#[derive(Clone, Debug)]
struct WhisperDecoderLayer {
    self_attn_layer_norm: WhisperLayerNorm,
    self_attn: WhisperSelfAttention,
    encoder_attn_layer_norm: WhisperLayerNorm,
    encoder_attn: WhisperSelfAttention,
    final_layer_norm: WhisperLayerNorm,
    fc1: Linear,
    fc2: Linear,
}

/// Whisper text decoder with audio cross-attention.
#[derive(Clone, Debug)]
pub struct WhisperDecoder {
    config: WhisperConfig,
    token_embeddings: Tensor,
    positions: Tensor,
    layers: Vec<WhisperDecoderLayer>,
    layer_norm: WhisperLayerNorm,
}

/// Whisper task of the prefix: text in the spoken language, or in English.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WhisperTask {
    /// `<|transcribe|>`: text in the source language.
    Transcribe,
    /// `<|translate|>`: text translated into English (multilingual models).
    Translate,
}

/// Complete Whisper STT pipeline, from PCM to text.
#[derive(Clone, Debug)]
pub struct WhisperModel {
    encoder: WhisperEncoder,
    decoder: WhisperDecoder,
    tokenizer: RustTokenizer,
    sot_token: u32,
    transcribe_token: u32,
    /// Absent from English-only models (`.en`): translation is refused.
    translate_token: Option<u32>,
    eot_token: u32,
    no_timestamps_token: u32,
    /// `<|0.00|>`: when absent, `verbose_json` is refused.
    timestamp_begin: Option<u32>,
    no_speech_token: Option<u32>,
    /// Language tokens, from SOT exclusive to `<|translate|>` exclusive.
    language_tokens: std::ops::Range<u32>,
}

/// OpenAI verdict: no speech if `no_speech_prob > 0.6` and mean logprob <= -1.0.
fn silence_verdict(no_speech_prob: f32, avg_logprob: f64) -> bool {
    no_speech_prob > NO_SPEECH_THRESHOLD && avg_logprob <= LOGPROB_THRESHOLD
}

/// State of the RESIDENT decode (GPU weights + resident KV) tied to one generation.
#[cfg(gpu_metal)]
struct ResidentDecode<'a> {
    metal: &'a crate::MetalExecutor,
    dec: crate::metal_backend::WhisperResidentDecoder,
    kv: crate::metal_backend::WhisperDecodeKv,
}

/// Encoder features: host tensor, or buffer left on the GPU since
/// the resident encoder ([`super::WhisperEncoder::encode_samples_resident`]).
#[derive(Clone, Copy)]
enum AudioFeatures<'a> {
    Host(&'a Tensor),
    #[cfg(gpu_metal)]
    Resident(&'a crate::metal_backend::WhisperResidentMatrix),
}

enum DecodeStep {
    Advanced,
    Logits(Tensor),
    Token(u32),
}

impl WhisperDecoder {
    /// Loads the decoder from a local HF directory.
    ///
    /// # Errors
    ///
    /// Returns an error if the config or the required weights are missing.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let config = WhisperConfig::from_file(model_dir.join("config.json"))?;
        let weights = whisper_weights_path(model_dir)?;
        let mut tensors = load_float_tensors(weights)?;
        Self::from_tensor_map(config, &mut tensors)
    }

    pub(super) fn from_tensor_map(
        config: WhisperConfig,
        tensors: &mut HashMap<String, Tensor>,
    ) -> Result<Self> {
        config.validate()?;
        let token_embeddings = take(tensors, "model.decoder.embed_tokens.weight")?;
        let positions = take(tensors, "model.decoder.embed_positions.weight")?;
        let mut layers = Vec::with_capacity(config.decoder_layers);
        for layer in 0..config.decoder_layers {
            let prefix = format!("model.decoder.layers.{layer}");
            layers.push(WhisperDecoderLayer {
                self_attn_layer_norm: take_layer_norm(
                    tensors,
                    &format!("{prefix}.self_attn_layer_norm"),
                )?,
                self_attn: WhisperSelfAttention {
                    q_proj: take_linear(tensors, &format!("{prefix}.self_attn.q_proj"))?,
                    k_proj: take_linear(tensors, &format!("{prefix}.self_attn.k_proj"))?,
                    v_proj: take_linear(tensors, &format!("{prefix}.self_attn.v_proj"))?,
                    out_proj: take_linear(tensors, &format!("{prefix}.self_attn.out_proj"))?,
                },
                encoder_attn_layer_norm: take_layer_norm(
                    tensors,
                    &format!("{prefix}.encoder_attn_layer_norm"),
                )?,
                encoder_attn: WhisperSelfAttention {
                    q_proj: take_linear(tensors, &format!("{prefix}.encoder_attn.q_proj"))?,
                    k_proj: take_linear(tensors, &format!("{prefix}.encoder_attn.k_proj"))?,
                    v_proj: take_linear(tensors, &format!("{prefix}.encoder_attn.v_proj"))?,
                    out_proj: take_linear(tensors, &format!("{prefix}.encoder_attn.out_proj"))?,
                },
                final_layer_norm: take_layer_norm(tensors, &format!("{prefix}.final_layer_norm"))?,
                fc1: take_linear(tensors, &format!("{prefix}.fc1"))?,
                fc2: take_linear(tensors, &format!("{prefix}.fc2"))?,
            });
        }
        let layer_norm = take_layer_norm(tensors, "model.decoder.layer_norm")?;
        let decoder = Self {
            config,
            token_embeddings,
            positions,
            layers,
            layer_norm,
        };
        decoder.validate_shapes()?;
        Ok(decoder)
    }

    /// Decodes greedily from a token prefix and audio features.
    ///
    /// **Incremental** decode: the self-attn KV is cached and grows by one
    /// row per token; the cross-attn KV (frozen encoder) is **precomputed
    /// once**. Each step only processes the new token (single-query), which
    /// removes the O(n²) cost and the re-projection of the 1500 frames per token of
    /// the old `forward_tokens(&context)`. Byte-identical: same matmuls,
    /// LayerNorm, GELU, attention (same values, merely hoisted), same head.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions or the projections fail, or if
    /// the token/position budget is exhausted without an end token (EOT).
    pub fn generate_greedy(
        &self,
        audio_features: &Tensor,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eot_token: u32,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Vec<u32>> {
        self.generate(
            AudioFeatures::Host(audio_features),
            prompt_tokens,
            (max_new_tokens, eot_token),
            runtime,
            None,
            &mut |_| Ok(()),
        )
    }

    /// Shared greedy loop. With `rules`, the full logits are read back at
    /// every step (including after SOT) for timestamps and logprobs;
    /// without rules, the resident path keeps the GPU argmax. `on_token` receives
    /// the generated tokens after each addition.
    fn generate(
        &self,
        features: AudioFeatures<'_>,
        prompt_tokens: &[u32],
        (max_new_tokens, eot_token): (usize, u32),
        runtime: ForwardRuntime<'_>,
        mut rules: Option<&mut TimestampRules>,
        on_token: &mut dyn FnMut(&[u32]) -> Result<()>,
    ) -> Result<Vec<u32>> {
        let want_sot = rules.is_some();
        // `Probe` mode only reads back the SOT logits: the GPU argmax carries on.
        let want_logits = rules.as_deref().is_some_and(|r| r.mode != RulesMode::Probe);
        if prompt_tokens.is_empty() {
            return Err(InferError::Config("empty Whisper prefix".to_string()));
        }
        // Decode backend: RESIDENT (GPU, one command buffer/token, zero readback)
        // by default on Metal; `SARAGOSSA_STT_DECODER_PEROP=1` switches back to per-op.
        #[cfg(gpu_metal)]
        let mut resident: Option<ResidentDecode<'_>> = match runtime.metal_executor() {
            Some(metal)
                if crate::runtime_flags::env_var_os("SARAGOSSA_STT_DECODER_PEROP").is_none() =>
            {
                let t_kv = std::time::Instant::now();
                let dec = self.build_resident_decoder(metal)?;
                let capacity = self.config.max_target_positions;
                let kv = match features {
                    AudioFeatures::Host(audio_features) => {
                        metal.build_whisper_decode_kv_resident(audio_features, &dec, capacity)?
                    }
                    AudioFeatures::Resident(matrix) => {
                        metal.build_whisper_decode_kv_from_resident(matrix, &dec, capacity)?
                    }
                };
                if crate::runtime_flags::env_var_os("SARAGOSSA_STT_TIMING").is_some() {
                    stderrln!("[dec] kv cross: {} us", t_kv.elapsed().as_micros());
                }
                Some(ResidentDecode { metal, dec, kv })
            }
            _ => None,
        };
        #[cfg(not(gpu_metal))]
        let mut resident: Option<()> = None;

        let cross = match (resident.is_none(), features) {
            (true, AudioFeatures::Host(audio_features)) => {
                self.precompute_cross_kv(audio_features, runtime)?
            }
            #[cfg(gpu_metal)]
            (true, AudioFeatures::Resident(_)) => {
                return Err(InferError::Config(
                    "resident Whisper features without a resident decoder".to_string(),
                ));
            }
            (false, _) => Vec::new(),
        };
        let mut self_kv: Vec<LayerSelfKv> = (0..self.layers.len())
            .map(|_| LayerSelfKv::new(self.config.d_model))
            .collect();

        let cross_ref = &cross;
        let mut step = |token: u32,
                        position: usize,
                        emit_next: bool,
                        want_logits: bool,
                        self_kv: &mut [LayerSelfKv]|
         -> Result<DecodeStep> {
            #[cfg(gpu_metal)]
            if let Some(rd) = resident.as_mut() {
                use crate::metal_backend::{WhisperStepEmit, WhisperStepOutput};
                let h = self.embed_tokens_at(&[token], position)?;
                let emit = match (emit_next, want_logits) {
                    (false, _) => WhisperStepEmit::Nothing,
                    (true, false) => WhisperStepEmit::Argmax,
                    (true, true) => WhisperStepEmit::Hidden,
                };
                return Ok(
                    match rd
                        .metal
                        .encode_whisper_decode_step(&h, &rd.dec, &mut rd.kv, emit)?
                    {
                        WhisperStepOutput::Advanced => DecodeStep::Advanced,
                        WhisperStepOutput::Token(token) => DecodeStep::Token(token),
                        WhisperStepOutput::Hidden(hidden) => {
                            DecodeStep::Logits(self.decoder_head(&Tensor::row(hidden)?, runtime)?)
                        }
                    },
                );
            }
            let logits = self.forward_step(token, position, cross_ref, self_kv, runtime)?;
            if emit_next {
                Ok(DecodeStep::Logits(logits))
            } else {
                Ok(DecodeStep::Advanced)
            }
        };

        // Prefill: the prefix is fed token by token (the self KV accumulates);
        // the logits after the last prefix token predict the first generated token.
        let mut next_from_resident = None;
        let mut logits = None;
        for (position, &token) in prompt_tokens.iter().enumerate() {
            let last = position + 1 == prompt_tokens.len();
            let emit_next = last || (want_sot && position == 0);
            let wants = want_logits || (want_sot && position == 0);
            match step(token, position, emit_next, wants, &mut self_kv)? {
                DecodeStep::Advanced => {}
                DecodeStep::Token(token) => next_from_resident = Some(token),
                DecodeStep::Logits(value) => {
                    if position == 0 {
                        if let Some(rules) = rules.as_deref_mut() {
                            rules.observe_sot(value.data());
                        }
                    }
                    if last {
                        logits = Some(value);
                    }
                }
            }
        }
        if next_from_resident.is_none() && logits.is_none() {
            return Err(InferError::Config("empty Whisper prefix".to_string()));
        }

        // `Probe` mode: only the SOT logits mattered.
        if rules.as_deref().is_some_and(|r| r.mode == RulesMode::Probe) {
            return Ok(Vec::new());
        }
        let mut generated = Vec::new();
        let budget = max_new_tokens.min(self.config.max_target_positions);
        let mut ctx_len = prompt_tokens.len();
        for _step in 0..budget {
            let next = match next_from_resident.take() {
                Some(token) => token,
                None => {
                    let logits = logits.take().ok_or_else(|| {
                        InferError::Config("Whisper decode without logits".to_string())
                    })?;
                    match rules.as_deref_mut().filter(|r| r.mode != RulesMode::Probe) {
                        Some(rules) => rules.select(logits.into_data(), &generated),
                        None => u32::try_from(argmax(logits.data())?).map_err(|_| {
                            InferError::Dimension("token argmax hors plage u32".to_string())
                        })?,
                    }
                }
            };
            if next == eot_token {
                return Ok(generated);
            }
            generated.push(next);
            on_token(&generated)?;
            let position = ctx_len;
            ctx_len += 1;
            if ctx_len >= self.config.max_target_positions {
                break;
            }
            match step(next, position, true, want_logits, &mut self_kv)? {
                DecodeStep::Advanced => {}
                DecodeStep::Token(token) => next_from_resident = Some(token),
                DecodeStep::Logits(value) => logits = Some(value),
            }
        }
        // Without timestamps, resuming decoding at the right moment is not safe:
        // better to reject the partial result than to silently lose words.
        Err(InferError::Dimension(format!(
            "incomplete Whisper transcription: limit reached without EOT (positions={}, budget_tokens={budget})",
            self.config.max_target_positions
        )))
    }

    /// Precomputes the cross-attn KV of each layer from the encoder features
    /// (frozen for the utterance), once instead of at every token.
    fn precompute_cross_kv(
        &self,
        audio_features: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Vec<LayerCrossKv>> {
        let [frames, _dim] = audio_features.shape() else {
            return Err(InferError::Dimension(format!(
                "audio features expected rank 2, got {:?}",
                audio_features.shape()
            )));
        };
        self.layers
            .iter()
            .map(|layer| {
                let k = layer.encoder_attn.project_k(audio_features, runtime)?;
                let v = layer.encoder_attn.project_v(audio_features, runtime)?;
                Ok(LayerCrossKv {
                    k: k.into_data(),
                    v: v.into_data(),
                    frames: *frames,
                })
            })
            .collect()
    }

    /// Prepares the (memoized) GPU weights of the resident decoder.
    #[cfg(gpu_metal)]
    fn build_resident_decoder(
        &self,
        metal: &crate::MetalExecutor,
    ) -> Result<crate::metal_backend::WhisperResidentDecoder> {
        use crate::metal_backend::{
            MetalLinearWeightBuffers, WhisperDecodeLayer, WhisperResidentDecoder,
            WhisperResidentNorm, WhisperResidentProj,
        };
        let proj = |linear: &Linear| -> Result<WhisperResidentProj> {
            let tensor = match linear.weight() {
                crate::LinearWeight::Dense(tensor) => tensor,
                crate::LinearWeight::MicroScaled(_)
                | crate::LinearWeight::AffineQuantized(_)
                | crate::LinearWeight::DenseBf16(_)
                | crate::LinearWeight::DenseShared(_) => {
                    return Err(InferError::Config(
                        "resident decoder: non-dense projection".to_string(),
                    ));
                }
            };
            let weight = Some(metal.cached_buffer_from_f32(tensor.data(), "whisper_dec_w")?);
            let weight_na = if crate::metal_backend::whisper_bf16_gemm_enabled() {
                Some(metal.cached_rhs_t_bf16(tensor)?)
            } else {
                None
            };
            let weight_bf16 = if crate::metal_backend::whisper_decode_bf16_qmv_enabled() {
                Some(metal.cached_buffer_from_f32_as_bf16(tensor.data(), "whisper_dec_w_bf16")?)
            } else {
                None
            };
            let bias = match linear.bias() {
                Some(bias) => Some(metal.cached_buffer_from_f32(bias.data(), "whisper_dec_b")?),
                None => None,
            };
            Ok(WhisperResidentProj {
                weight,
                bias,
                weight_na,
                weight_bf16,
            })
        };
        let norm = |ln: &super::WhisperLayerNorm| -> Result<WhisperResidentNorm> {
            Ok(WhisperResidentNorm {
                weight: metal.cached_buffer_from_f32(ln.weight.data(), "whisper_dec_ln_w")?,
                bias: metal.cached_buffer_from_f32(ln.bias.data(), "whisper_dec_ln_b")?,
            })
        };

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (q, k, v, o) = layer.self_attn.linears();
            let (cross_q, cross_k, cross_v, cross_o) = layer.encoder_attn.linears();
            layers.push(WhisperDecodeLayer {
                self_ln: norm(&layer.self_attn_layer_norm)?,
                q: proj(q)?,
                k: proj(k)?,
                v: proj(v)?,
                o: proj(o)?,
                cross_ln: norm(&layer.encoder_attn_layer_norm)?,
                cross_q: proj(cross_q)?,
                cross_k: proj(cross_k)?,
                cross_v: proj(cross_v)?,
                cross_o: proj(cross_o)?,
                final_ln: norm(&layer.final_layer_norm)?,
                fc1: proj(&layer.fc1)?,
                fc2: proj(&layer.fc2)?,
            });
        }
        let ffn_dim = self
            .layers
            .first()
            .and_then(|l| l.fc1.weight().shape().first().copied())
            .unwrap_or(0);
        let [vocab, in_dim] = self.token_embeddings.shape() else {
            return Err(InferError::Dimension(format!(
                "lm_head Whisper expected rank 2, got {:?}",
                self.token_embeddings.shape()
            )));
        };
        Ok(WhisperResidentDecoder {
            layers,
            final_ln: norm(&self.layer_norm)?,
            lm_head: MetalLinearWeightBuffers::Dense {
                rhs: metal
                    .cached_buffer_from_f32(self.token_embeddings.data(), "whisper_lm_head")?,
                rhs_bf16: if crate::metal_backend::whisper_decode_bf16_qmv_enabled() {
                    Some(metal.cached_buffer_from_f32_as_bf16(
                        self.token_embeddings.data(),
                        "whisper_lm_head_bf16",
                    )?)
                } else {
                    None
                },
                out_dim: *vocab,
                in_dim: *in_dim,
            },
            d_model: self.config.d_model,
            heads: self.config.decoder_attention_heads,
            ffn_dim,
            eps: super::LAYER_NORM_EPS,
        })
    }

    /// Processes ONE token at `position`: embed + 4 layers (cached-KV self-attn,
    /// cross-attn over static KV, FFN) + head. Appends the token's self K/V to
    /// `self_kv`. Returns the `[1, vocab]` logits.
    fn forward_step(
        &self,
        token: u32,
        position: usize,
        cross: &[LayerCrossKv],
        self_kv: &mut [LayerSelfKv],
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let heads = self.config.decoder_attention_heads;
        let mut h = self.embed_tokens_at(&[token], position)?;

        for ((layer, xkv), skv) in self.layers.iter().zip(cross).zip(self_kv.iter_mut()) {
            let residual = h.clone();
            let normed = layer.self_attn_layer_norm.forward(&h)?;
            let q = layer.self_attn.project_q(&normed, runtime)?;
            let k = layer.self_attn.project_k(&normed, runtime)?;
            let v = layer.self_attn.project_v(&normed, runtime)?;
            skv.append(k.data(), v.data())?;
            let ctx = single_query_attention(q.data(), &skv.k, &skv.v, skv.len, heads)?;
            let attn = layer.self_attn.project_out(&Tensor::row(ctx)?, runtime)?;
            h = residual.add(&attn)?;

            let residual = h.clone();
            let normed = layer.encoder_attn_layer_norm.forward(&h)?;
            let q = layer.encoder_attn.project_q(&normed, runtime)?;
            let ctx = single_query_attention(q.data(), &xkv.k, &xkv.v, xkv.frames, heads)?;
            let attn = layer
                .encoder_attn
                .project_out(&Tensor::row(ctx)?, runtime)?;
            h = residual.add(&attn)?;

            let residual = h.clone();
            let normed = layer.final_layer_norm.forward(&h)?;
            let ff = feed_forward(&normed, &layer.fc1, &layer.fc2, runtime)?;
            h = residual.add(&ff)?;
        }

        self.decoder_head(&h, runtime)
    }

    fn embed_tokens_at(&self, tokens: &[u32], offset: usize) -> Result<Tensor> {
        let [vocab, dim] = self.token_embeddings.shape() else {
            return Err(InferError::Dimension(format!(
                "model.decoder.embed_tokens.weight expected rank 2, got {:?}",
                self.token_embeddings.shape()
            )));
        };
        let [pos_count, pos_dim] = self.positions.shape() else {
            return Err(InferError::Dimension(format!(
                "model.decoder.embed_positions.weight expected rank 2, got {:?}",
                self.positions.shape()
            )));
        };
        if *pos_dim != *dim || offset + tokens.len() > *pos_count {
            return Err(InferError::Dimension(format!(
                "positions decodeur shape={:?}, offset={offset}, tokens={}",
                self.positions.shape(),
                tokens.len()
            )));
        }
        let mut out = Vec::with_capacity(tokens.len() * *dim);
        for (idx, token) in tokens.iter().copied().enumerate() {
            let token = usize::try_from(token)
                .map_err(|_| InferError::Dimension("token Whisper hors plage usize".to_string()))?;
            if token >= *vocab {
                return Err(InferError::Dimension(format!(
                    "token Whisper {token} hors vocab {vocab}"
                )));
            }
            let token_base = token * *dim;
            let pos_base = (offset + idx) * *dim;
            for col in 0..*dim {
                out.push(
                    self.token_embeddings.data()[token_base + col]
                        + self.positions.data()[pos_base + col],
                );
            }
        }
        Tensor::from_vec(vec![tokens.len(), *dim], out)
    }

    fn decoder_head(&self, h: &Tensor, runtime: ForwardRuntime<'_>) -> Result<Tensor> {
        let h = self.layer_norm.forward(h)?;
        let last = Tensor::row(h.last_row()?.to_vec())?;
        // Head = tied embeddings (biasless). On Metal, the vocab matmul (51866×1280)
        // goes to the GPU (weight buffer memoized by ptr) instead of the 66 M
        // MAC/token CPU matmul; the argmax stays on the CPU over the read-back logits (~207 kB).
        #[cfg(gpu_metal)]
        if let Some(metal) = runtime.metal_executor() {
            return metal.matmul_rhs_t_dense(&last, &self.token_embeddings);
        }
        #[cfg(not(gpu_metal))]
        let _ = runtime;
        last.matmul_rhs_t(&self.token_embeddings)
    }

    fn validate_shapes(&self) -> Result<()> {
        match self.token_embeddings.shape() {
            [vocab, dim] if *vocab == self.config.vocab_size && *dim == self.config.d_model => {}
            shape => {
                return Err(InferError::Dimension(format!(
                    "model.decoder.embed_tokens.weight expected [{},{}], got {shape:?}",
                    self.config.vocab_size, self.config.d_model
                )));
            }
        }
        match self.positions.shape() {
            [positions, dim]
                if *positions >= self.config.max_target_positions
                    && *dim == self.config.d_model => {}
            shape => {
                return Err(InferError::Dimension(format!(
                    "model.decoder.embed_positions.weight expected [>={},{}], got {shape:?}",
                    self.config.max_target_positions, self.config.d_model
                )));
            }
        }
        validate_vector(
            &self.layer_norm.weight,
            self.config.d_model,
            "model.decoder.layer_norm.weight",
        )?;
        validate_vector(
            &self.layer_norm.bias,
            self.config.d_model,
            "model.decoder.layer_norm.bias",
        )
    }
}

impl WhisperModel {
    /// Loads the complete Whisper pipeline from a local HF directory.
    ///
    /// # Errors
    ///
    /// Returns an error if an artifact, a weight or a special token is missing.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let config = WhisperConfig::from_file(model_dir.join("config.json"))?;
        let mut tensors = load_float_tensors(whisper_weights_path(model_dir)?)?;
        let encoder = WhisperEncoder::from_tensor_map(config.clone(), &mut tensors)?;
        let decoder = WhisperDecoder::from_tensor_map(config, &mut tensors)?;
        let tokenizer = RustTokenizer::from_file(model_dir.join("tokenizer.json"))?;
        let sot_token = token_id(&tokenizer, SOT_TOKEN)?;
        let transcribe_token = token_id(&tokenizer, TRANSCRIBE_TOKEN)?;
        let eot_token = token_id(&tokenizer, EOT_TOKEN)?;
        let no_timestamps_token = token_id(&tokenizer, NO_TIMESTAMPS_TOKEN)?;
        let timestamp_begin = tokenizer.token_to_id(FIRST_TIMESTAMP_TOKEN);
        let no_speech_token = NO_SPEECH_TOKENS
            .iter()
            .find_map(|token| tokenizer.token_to_id(token));
        let translate_token = tokenizer.token_to_id(TRANSLATE_TOKEN);
        let language_end = translate_token.unwrap_or(sot_token + 1);
        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            sot_token,
            transcribe_token,
            translate_token,
            eot_token,
            no_timestamps_token,
            timestamp_begin,
            no_speech_token,
            language_tokens: sot_token + 1..language_end.max(sot_token + 1),
        })
    }

    /// Transcribes all of the mono 16 kHz f32 PCM, in segments of at most 30 seconds
    /// cut at a local energy minimum. Each segment keeps `notimestamps`.
    ///
    /// # Errors
    ///
    /// Returns an error if encoding, decoding or the tokenizer fails,
    /// notably if a segment exhausts the decoder positions without an EOT.
    pub fn transcribe(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(String, String)> {
        self.transcribe_inner(samples, lang, WhisperTask::Transcribe, runtime, None)
    }

    /// `false` for an English-only model (`*.en`), which has no `<|translate|>`.
    #[must_use]
    pub fn can_translate(&self) -> bool {
        self.translate_token.is_some()
    }

    /// Like [`Self::transcribe`] with the `<|translate|>` task: the returned
    /// text is in English. `lang` is the SOURCE language (`auto`: no
    /// language token, as in transcription).
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::transcribe`], plus a refusal if the tokenizer
    /// has no `<|translate|>` (English-only model).
    pub fn translate(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(String, String)> {
        self.transcribe_inner(samples, lang, WhisperTask::Translate, runtime, None)
    }

    /// Like [`Self::transcribe`], calling `on_delta` as soon as a piece of
    /// text is decoded. The concatenation of the deltas equals the returned text.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::transcribe`], plus those of `on_delta`.
    pub fn transcribe_with_deltas(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
        on_delta: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<(String, String)> {
        self.transcribe_inner(
            samples,
            lang,
            WhisperTask::Transcribe,
            runtime,
            Some(on_delta),
        )
    }

    fn transcribe_inner(
        &self,
        samples: &[f32],
        lang: &str,
        task: WhisperTask,
        runtime: ForwardRuntime<'_>,
        mut on_delta: Option<&mut DeltaSink<'_>>,
    ) -> Result<(String, String)> {
        if samples.len() <= super::N_SAMPLES {
            return self.decode_segment(samples, (lang, task), runtime, on_delta, false);
        }
        let mut texts: Vec<String> = Vec::new();
        for range in super::segments::audio_segments(samples) {
            let separator = !texts.is_empty();
            let (text, _) = self.decode_segment(
                &samples[range],
                (lang, task),
                runtime,
                on_delta.as_deref_mut(),
                separator,
            )?;
            if !text.is_empty() {
                texts.push(text);
            }
        }
        Ok((texts.join(" "), lang.to_string()))
    }

    #[cfg(test)]
    fn transcribe_segment(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(String, String)> {
        self.decode_segment(
            samples,
            (lang, WhisperTask::Transcribe),
            runtime,
            None,
            false,
        )
    }

    fn decode_segment(
        &self,
        samples: &[f32],
        lang: (&str, WhisperTask),
        runtime: ForwardRuntime<'_>,
        on_delta: Option<&mut DeltaSink<'_>>,
        separator: bool,
    ) -> Result<(String, String)> {
        // Features kept on the GPU up to the cross KV (bit-identical:
        // only f32 copies disappear). `SARAGOSSA_STT_FEATURES_HOST=1`
        // restores the readback; the per-op fallbacks restore it too.
        #[cfg(gpu_metal)]
        if let Some(metal) = runtime.metal_executor() {
            if !crate::runtime_flags::stt_features_host()
                && crate::runtime_flags::env_var_os("SARAGOSSA_STT_DECODER_PEROP").is_none()
            {
                if let Some(features) = self.encoder.encode_samples_resident(samples, metal)? {
                    return self.decode_text(
                        AudioFeatures::Resident(&features),
                        lang,
                        runtime,
                        on_delta,
                        separator,
                    );
                }
            }
        }
        let features = self.encode_segment(samples, runtime)?;
        self.decode_text(
            AudioFeatures::Host(&features),
            lang,
            runtime,
            on_delta,
            separator,
        )
    }

    fn encode_segment(&self, samples: &[f32], runtime: ForwardRuntime<'_>) -> Result<Tensor> {
        let timing = crate::runtime_flags::env_var_os("SARAGOSSA_STT_TIMING").is_some();
        let t_enc = std::time::Instant::now();
        let audio_features = self.encoder.encode_samples(samples, runtime)?;
        if timing {
            stderrln!("[stt] encode: {} ms", t_enc.elapsed().as_millis());
        }
        Ok(audio_features)
    }

    /// Transcribes from already encoded Whisper audio features.
    ///
    /// The ANE path of `reti` injects the hidden states of the CoreML
    /// encoder here, while `transcribe` keeps the existing saragossa encoding.
    ///
    /// # Errors
    ///
    /// Returns an error if decoding or the tokenizer fails.
    pub fn transcribe_with_features(
        &self,
        audio_features: &Tensor,
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(String, String)> {
        self.decode_text(
            AudioFeatures::Host(audio_features),
            (lang, WhisperTask::Transcribe),
            runtime,
            None,
            false,
        )
    }

    fn prompt(&self, lang: &str, task: WhisperTask, timestamps: bool) -> Result<Vec<u32>> {
        let task_token = match task {
            WhisperTask::Transcribe => self.transcribe_token,
            WhisperTask::Translate => self.translate_token.ok_or_else(|| {
                InferError::Config(format!(
                    "Whisper tokenizer has no {TRANSLATE_TOKEN}: English-only model, translation unavailable"
                ))
            })?,
        };
        let mut prompt = Vec::with_capacity(4);
        prompt.push(self.sot_token);
        if let Some(language_token) = self.language_token(lang) {
            prompt.push(language_token);
        }
        prompt.push(task_token);
        if !timestamps {
            prompt.push(self.no_timestamps_token);
        }
        Ok(prompt)
    }

    fn token_budget(&self) -> usize {
        self.decoder.config.max_target_positions.min(448)
    }

    /// openai-whisper rule: a window has no speech if `no_speech_prob` (SOT
    /// logits) exceeds 0.6 AND the mean logprob of the greedy decode does not exceed
    /// -1.0. Without it, whisper-tiny hallucinates "..." on silence. Probing
    /// the SOT is cheap; the full decode only happens if the window
    /// is suspect, so speech keeps the resident path unchanged.
    ///
    /// NOTE: the logprob is computed without `suppress_tokens` or `suppress_blank`,
    /// so it differs slightly from openai near the threshold. The language
    /// token is never counted: it is part of the prefix, even in auto mode.
    fn is_silence(
        &self,
        features: AudioFeatures<'_>,
        prompt: &[u32],
        runtime: ForwardRuntime<'_>,
    ) -> Result<bool> {
        if self.no_speech_token.is_none() {
            return Ok(false);
        }
        let budget = (self.token_budget(), self.eot_token);
        let mut probe =
            TimestampRules::scoring(self.eot_token, self.no_speech_token, RulesMode::Probe);
        self.decoder.generate(
            features,
            prompt,
            budget,
            runtime,
            Some(&mut probe),
            &mut |_| Ok(()),
        )?;
        if probe.no_speech_prob <= NO_SPEECH_THRESHOLD {
            return Ok(false);
        }
        let mut plain = TimestampRules::scoring(self.eot_token, None, RulesMode::Plain);
        let generated = self.decoder.generate(
            features,
            prompt,
            budget,
            runtime,
            Some(&mut plain),
            &mut |_| Ok(()),
        )?;
        // `generated` excludes the EOT but `select` accumulated its logprob: +1.
        Ok(silence_verdict(
            probe.no_speech_prob,
            plain.sum_logprob / (generated.len() + 1) as f64,
        ))
    }

    /// Most probable language after the SOT, like openai-whisper's detection.
    fn detect_language(
        &self,
        features: AudioFeatures<'_>,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Option<u32>> {
        let mut probe =
            TimestampRules::new(self.eot_token, u32::MAX, None, self.language_tokens.clone());
        probe.mode = RulesMode::Probe;
        self.decoder.generate(
            features,
            &[self.sot_token],
            (self.token_budget(), self.eot_token),
            runtime,
            Some(&mut probe),
            &mut |_| Ok(()),
        )?;
        Ok(probe.language)
    }

    fn decode_text(
        &self,
        features: AudioFeatures<'_>,
        (lang, task): (&str, WhisperTask),
        runtime: ForwardRuntime<'_>,
        on_delta: Option<&mut DeltaSink<'_>>,
        separator: bool,
    ) -> Result<(String, String)> {
        let timing = crate::runtime_flags::env_var_os("SARAGOSSA_STT_TIMING").is_some();
        let mut prompt = self.prompt(lang, task, false)?;
        // Without a language token, `<|translate|>` directly follows the SOT, out of
        // distribution: whisper-tiny then translates noise. The language read from
        // the SOT logits (a single-step probe) is placed in the prefix.
        // Transcription keeps its historical `auto` prefix (goldens).
        if task == WhisperTask::Translate && lang == "auto" {
            if let Some(language) = self.detect_language(features, runtime)? {
                prompt.insert(1, language);
            }
        }
        let effective_lang = if lang == "auto" { "auto" } else { lang }.to_string();
        if self.is_silence(features, &prompt, runtime)? {
            return Ok((String::new(), effective_lang));
        }
        let t_dec = std::time::Instant::now();
        let generated = match on_delta {
            None => self.decoder.generate(
                features,
                &prompt,
                (self.token_budget(), self.eot_token),
                runtime,
                None,
                &mut |_| Ok(()),
            )?,
            Some(on_delta) => {
                // Re-decoding the prefix at every token (≤ 448) stays negligible
                // next to a GPU step and follows the final decoding exactly.
                let mut deltas = TextDeltas::new(separator);
                let generated = self.decoder.generate(
                    features,
                    &prompt,
                    (self.token_budget(), self.eot_token),
                    runtime,
                    None,
                    &mut |tokens| {
                        let decoded = decode_generated_tokens(&self.tokenizer, tokens)?;
                        match deltas.update(&decoded) {
                            Some(delta) => on_delta(&delta),
                            None => Ok(()),
                        }
                    },
                )?;
                let text = decode_generated_tokens(&self.tokenizer, &generated)?;
                // The held-back remainder (whitespace, trailing `U+FFFD`) goes out with the last token.
                if let Some(delta) = deltas.finish(&text) {
                    on_delta(&delta)?;
                }
                generated
            }
        };
        if timing {
            stderrln!(
                "[stt] decode: {} ms ({} tokens)",
                t_dec.elapsed().as_millis(),
                generated.len()
            );
        }
        let text = decode_generated_tokens(&self.tokenizer, &generated)?;
        Ok((text.trim().to_string(), effective_lang))
    }

    /// Timestamped transcription (`verbose_json`): same 30 s windows as
    /// [`Self::transcribe`], decoded with the `<|t.tt|>` tokens.
    ///
    /// Timestamped decoding differs from `notimestamps` mode: its text may
    /// deviate slightly from [`Self::transcribe`].
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer has no timestamps, or if
    /// encoding, decoding or the tokenizer fails.
    pub fn transcribe_verbose(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<WhisperTranscript> {
        self.verbose(samples, lang, WhisperTask::Transcribe, runtime)
    }

    /// Like [`Self::transcribe_verbose`] with the `<|translate|>` task:
    /// timestamped segments in English, `language` stays the source language.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::transcribe_verbose`] and [`Self::translate`].
    pub fn translate_verbose(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<WhisperTranscript> {
        self.verbose(samples, lang, WhisperTask::Translate, runtime)
    }

    fn verbose(
        &self,
        samples: &[f32],
        lang: &str,
        task: WhisperTask,
        runtime: ForwardRuntime<'_>,
    ) -> Result<WhisperTranscript> {
        let ts_begin = self.timestamp_begin.ok_or_else(|| {
            InferError::Config(format!("Whisper tokenizer has no {FIRST_TIMESTAMP_TOKEN}"))
        })?;
        let prompt = self.prompt(lang, task, true)?;
        let mut segments: Vec<WhisperSegment> = Vec::new();
        let mut language = None;
        for range in super::segments::audio_segments(samples) {
            if range.is_empty() {
                continue;
            }
            let offset = range.start as f32 / super::SAMPLE_RATE as f32;
            let window_seconds = range.len() as f32 / super::SAMPLE_RATE as f32;
            let seek = range.start / super::HOP;
            let features = self.encode_segment(&samples[range], runtime)?;
            let mut rules = TimestampRules::new(
                self.eot_token,
                ts_begin,
                self.no_speech_token,
                self.language_tokens.clone(),
            );
            // Same prefix as `decode_text`: translating `auto` requires the language.
            let mut window_prompt = prompt.clone();
            if task == WhisperTask::Translate && lang == "auto" {
                if let Some(language) =
                    self.detect_language(AudioFeatures::Host(&features), runtime)?
                {
                    window_prompt.insert(1, language);
                }
            }
            let generated = self.decoder.generate(
                AudioFeatures::Host(&features),
                &window_prompt,
                (self.token_budget(), self.eot_token),
                runtime,
                Some(&mut rules),
                &mut |_| Ok(()),
            )?;
            language = language.or(rules.language);
            let avg_logprob = (rules.sum_logprob / (generated.len() + 1) as f64) as f32;
            let compression_ratio = super::timestamps::compression_ratio(
                decode_generated_tokens(&self.tokenizer, &generated)?.trim(),
            );
            for (start, end, tokens) in
                parse_segments(&generated, self.eot_token, ts_begin, window_seconds)
            {
                segments.push(WhisperSegment {
                    id: segments.len(),
                    seek,
                    start: round_centis(offset + start),
                    end: round_centis(offset + end),
                    text: decode_generated_tokens(&self.tokenizer, &tokens)?,
                    tokens,
                    temperature: 0.0,
                    avg_logprob,
                    compression_ratio,
                    no_speech_prob: rules.no_speech_prob,
                });
            }
        }
        let text = segments
            .iter()
            .map(|segment| segment.text.trim())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let language = match (lang, language) {
            ("auto", Some(token)) => self
                .tokenizer
                .decode(&[token], false)?
                .trim_start_matches("<|")
                .trim_end_matches("|>")
                .to_string(),
            _ => lang.to_string(),
        };
        Ok(WhisperTranscript {
            text,
            language,
            duration: samples.len() as f32 / super::SAMPLE_RATE as f32,
            segments,
        })
    }

    fn language_token(&self, lang: &str) -> Option<u32> {
        if lang == "auto" {
            return None;
        }
        self.tokenizer.token_to_id(&format!("<|{lang}|>"))
    }
}

/// Self-attn KV of ONE layer, in CPU cache, append-only (grows by one row per
/// decoded token). Replaces re-projecting the whole context at every step.
struct LayerSelfKv {
    k: Vec<f32>,
    v: Vec<f32>,
    len: usize,
    dim: usize,
}

impl LayerSelfKv {
    fn new(dim: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
            dim,
        }
    }

    fn append(&mut self, k_row: &[f32], v_row: &[f32]) -> Result<()> {
        if k_row.len() != self.dim || v_row.len() != self.dim {
            return Err(InferError::Dimension(format!(
                "self KV append: expected {}, got k={} v={}",
                self.dim,
                k_row.len(),
                v_row.len()
            )));
        }
        self.k.extend_from_slice(k_row);
        self.v.extend_from_slice(v_row);
        self.len += 1;
        Ok(())
    }
}

/// Cross-attn KV of ONE layer, precomputed once on the encoder features.
struct LayerCrossKv {
    k: Vec<f32>,
    v: Vec<f32>,
    frames: usize,
}

/// Single-query multi-head attention (the current token attends to the whole cached KV).
/// Exact mirror of `multi_head_attention` (whisper.rs) for `q_seq = 1`, without
/// a mask (the cache only holds positions ≤ current in self, all the
/// frames in cross): stable softmax, `scale = 1/sqrt(head_dim)`, same
/// accumulation orders → byte-identical to the last row of the old path.
fn single_query_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_seq: usize,
    heads: usize,
) -> Result<Vec<f32>> {
    let dim = q.len();
    if heads == 0 || !dim.is_multiple_of(heads) {
        return Err(InferError::Dimension(format!(
            "single-query attention dim={dim} heads={heads}"
        )));
    }
    let expected = kv_seq
        .checked_mul(dim)
        .ok_or_else(|| InferError::Dimension("single-query attention kv overflows".to_string()))?;
    if k.len() != expected || v.len() != expected {
        return Err(InferError::Dimension(format!(
            "single-query attention k={} v={} expected {expected}",
            k.len(),
            v.len()
        )));
    }
    let head_dim = dim / heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; dim];
    let mut scores = vec![0.0_f32; kv_seq];
    for head in 0..heads {
        let head_base = head * head_dim;
        let mut max_score = f32::NEG_INFINITY;
        for row_k in 0..kv_seq {
            let mut dot = 0.0_f32;
            for col in 0..head_dim {
                dot += q[head_base + col] * k[row_k * dim + head_base + col];
            }
            let score = dot * scale;
            scores[row_k] = score;
            max_score = max_score.max(score);
        }
        let mut denom = 0.0_f32;
        for score in scores.iter_mut() {
            *score = (*score - max_score).exp();
            denom += *score;
        }
        for col in 0..head_dim {
            let mut acc = 0.0_f32;
            for (row_v, prob) in scores.iter().enumerate() {
                acc += (*prob / denom) * v[row_v * dim + head_base + col];
            }
            out[head_base + col] = acc;
        }
    }
    Ok(out)
}

fn feed_forward(
    x: &Tensor,
    fc1: &Linear,
    fc2: &Linear,
    runtime: ForwardRuntime<'_>,
) -> Result<Tensor> {
    let h = fc1.forward_with_runtime(x, runtime)?;
    fc2.forward_with_runtime(&crate::gelu(&h), runtime)
}

fn round_centis(seconds: f32) -> f32 {
    (seconds * 100.0).round() / 100.0
}

// Keep Whisper's special-token policy shared with the CPU tokenizer golden.
fn decode_generated_tokens(tokenizer: &RustTokenizer, generated: &[u32]) -> Result<String> {
    tokenizer.decode(generated, true)
}

fn token_id(tokenizer: &RustTokenizer, token: &str) -> Result<u32> {
    tokenizer
        .token_to_id(token)
        .ok_or_else(|| InferError::Config(format!("token Whisper introuvable: {token}")))
}

#[cfg(test)]
mod golden_tests {
    use super::{decode_generated_tokens, RustTokenizer};
    use crate::tokenizer::golden_tests::{check_family, compare_rows, TestResult};

    #[test]
    fn whisper() -> TestResult {
        check_family("whisper", |path, rows| {
            let tokenizer = RustTokenizer::from_file(path)?;
            compare_rows(
                rows,
                |text, special| {
                    Ok(if special {
                        tokenizer.encode_with_special_tokens(text)?
                    } else {
                        tokenizer.encode(text)?
                    })
                },
                |ids| Ok(decode_generated_tokens(&tokenizer, ids)?),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    mod quality;

    #[test]
    fn embed_tokens_adds_positional_offset() {
        let decoder = tiny_decoder_without_layers();
        let out = decoder
            .embed_tokens_at(&[0, 2], 1)
            .expect("invariant: valid embeddings");
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.data(), &[11.0, 22.0, 35.0, 46.0]);
    }

    #[test]
    fn generate_greedy_rejects_empty_prompt() {
        let decoder = tiny_decoder_without_layers();
        let audio = Tensor::from_vec(vec![1, 2], vec![0.0, 0.0]).expect("invariant: audio");
        let err = decoder
            .generate_greedy(&audio, &[], 1, 0, ForwardRuntime::cpu())
            .expect_err("invariant: empty prefix rejected");
        assert!(matches!(err, InferError::Config(_)));
    }

    #[test]
    fn generate_greedy_reports_token_and_position_limits_without_eot() -> Result<()> {
        let mut decoder = tiny_decoder_without_layers();
        decoder.config.max_target_positions = 448;
        decoder.positions = Tensor::zeros(vec![448, 2])?;
        decoder.token_embeddings = Tensor::zeros(vec![3, 2])?;
        let audio = Tensor::zeros(vec![1, 2])?;
        for budget in [0, 1, 448] {
            let err = decoder
                .generate_greedy(&audio, &[0, 0, 0, 0], budget, 2, ForwardRuntime::cpu())
                .expect_err("invariant: without EOT the result is incomplete");
            assert!(err.to_string().contains("limit reached without EOT"));
        }
        assert!(decoder
            .generate_greedy(&audio, &[0], 448, 0, ForwardRuntime::cpu())?
            .is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "inference: local Whisper snapshot and Metal required"]
    fn long_audio_matches_concatenated_segments() -> Result<()> {
        let model_dir = local_whisper_tiny_dir()
            .ok_or_else(|| InferError::Config("local Whisper snapshot required".to_string()))?;
        let (_, samples) = crate::golden::read_f32("whisper_samples16k")?;
        assert!(samples.len() <= super::super::N_SAMPLES);
        let model = WhisperModel::from_model_dir(model_dir)?;
        let runtime = live_runtime();
        let mut long = vec![0.0; super::super::N_SAMPLES];
        long[..samples.len()].copy_from_slice(&samples);
        assert_eq!(
            model.transcribe(&long, "fr", runtime)?,
            model.transcribe_segment(&long, "fr", runtime)?
        );
        long.extend_from_slice(&samples);
        let mut expected = Vec::new();
        for range in super::super::segments::audio_segments(&long) {
            let (text, _) = model.transcribe_segment(&long[range], "fr", runtime)?;
            if !text.is_empty() {
                expected.push(text);
            }
        }
        assert_eq!(
            model.transcribe(&long, "fr", runtime)?.0,
            expected.join(" ")
        );
        Ok(())
    }

    /// metal-rs transcription ≡ frozen mlx-rs golden (no mlx-rs; loads whisper-tiny
    /// for metal-rs inference on the golden 16 kHz PCM input). Exact text+lang equality.
    #[test]
    #[ignore = "golden: loads whisper-tiny (HF cache) for metal-rs transcription"]
    fn golden_transcribe_matches_fixture() -> Result<()> {
        let Some(model_dir) = local_whisper_tiny_dir() else {
            eprintln!("skip: openai/whisper-tiny snapshot missing from the HF cache");
            return Ok(());
        };
        let (_, samples) = crate::golden::read_f32("whisper_samples16k")?;
        let expected = crate::golden::read_text("whisper_transcribe_text")?;
        let expected_lang = crate::golden::read_text("whisper_transcribe_lang")?;

        let model = WhisperModel::from_model_dir(model_dir)?;
        let runtime = live_runtime();
        let (got, got_lang) = model.transcribe(&samples, "fr", runtime)?;
        assert_eq!(got_lang, expected_lang);
        assert_eq!(got, expected);
        Ok(())
    }

    fn local_whisper_tiny_dir() -> Option<PathBuf> {
        if let Some(path) = crate::runtime_flags::env_var("SARAGOSSA_WHISPER_TINY_DIR") {
            let path = PathBuf::from(path);
            if path.join("config.json").is_file() && path.join("model.safetensors").is_file() {
                return Some(path);
            }
        }
        let snapshot = crate::hf_resolve::hf_cache_dir_from_env().and_then(|hub| {
            let snapshots = hub.join("models--openai--whisper-tiny/snapshots");
            std::fs::read_dir(snapshots)
                .ok()?
                .flatten()
                .map(|entry| entry.path())
                .find(|path| {
                    path.join("config.json").is_file() && path.join("model.safetensors").is_file()
                })
        });
        crate::test_support::require_real_model(snapshot, "snapshot openai/whisper-tiny")
    }

    #[cfg(gpu_metal)]
    fn live_runtime() -> ForwardRuntime<'static> {
        let metal = Box::leak(Box::new(
            crate::MetalExecutor::new().expect("invariant: Metal is available for the live test"),
        ));
        ForwardRuntime::metal(metal)
    }

    #[cfg(not(gpu_metal))]
    fn live_runtime() -> ForwardRuntime<'static> {
        ForwardRuntime::cpu()
    }

    #[test]
    fn silence_verdict_needs_both_thresholds() {
        assert!(silence_verdict(0.9, -1.5));
        assert!(silence_verdict(0.61, -1.0));
        assert!(!silence_verdict(0.6, -2.0));
        assert!(!silence_verdict(0.9, -0.5));
    }

    fn tiny_decoder_without_layers() -> WhisperDecoder {
        WhisperDecoder {
            config: WhisperConfig {
                d_model: 2,
                encoder_attention_heads: 1,
                encoder_layers: 1,
                decoder_attention_heads: 1,
                decoder_layers: 1,
                num_mel_bins: 80,
                max_target_positions: 4,
                vocab_size: 3,
            },
            token_embeddings: Tensor::from_vec(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
                .expect("invariant: embeddings"),
            positions: Tensor::from_vec(
                vec![4, 2],
                vec![0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            )
            .expect("invariant: positions"),
            layers: Vec::new(),
            layer_norm: WhisperLayerNorm {
                weight: Tensor::from_vec(vec![2], vec![1.0, 1.0]).expect("invariant: ln weight"),
                bias: Tensor::from_vec(vec![2], vec![0.0, 0.0]).expect("invariant: ln bias"),
            },
        }
    }
}
