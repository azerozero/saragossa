//! Décodeur Whisper CPU, avec cross-attention sur les features audio.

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
/// Seuils par défaut d'openai-whisper (`no_speech_threshold`, `logprob_threshold`).
const NO_SPEECH_THRESHOLD: f32 = 0.6;
const LOGPROB_THRESHOLD: f64 = -1.0;
const NO_SPEECH_TOKENS: [&str; 2] = ["<|nospeech|>", "<|nocaptions|>"];

/// Reçoit chaque morceau de texte décodé.
type DeltaSink<'a> = dyn FnMut(&str) -> Result<()> + 'a;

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

/// Décodeur texte Whisper avec cross-attention audio.
#[derive(Clone, Debug)]
pub struct WhisperDecoder {
    config: WhisperConfig,
    token_embeddings: Tensor,
    positions: Tensor,
    layers: Vec<WhisperDecoderLayer>,
    layer_norm: WhisperLayerNorm,
}

/// Tâche Whisper du préfixe : texte dans la langue parlée, ou en anglais.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WhisperTask {
    /// `<|transcribe|>` : texte dans la langue source.
    Transcribe,
    /// `<|translate|>` : texte traduit en anglais (modèles multilingues).
    Translate,
}

/// Pipeline STT Whisper complet, du PCM vers le texte.
#[derive(Clone, Debug)]
pub struct WhisperModel {
    encoder: WhisperEncoder,
    decoder: WhisperDecoder,
    tokenizer: RustTokenizer,
    sot_token: u32,
    transcribe_token: u32,
    /// Absent des modèles anglais seuls (`.en`) : la traduction est refusée.
    translate_token: Option<u32>,
    eot_token: u32,
    no_timestamps_token: u32,
    /// `<|0.00|>` : absent, `verbose_json` est refusé.
    timestamp_begin: Option<u32>,
    no_speech_token: Option<u32>,
    /// Tokens de langue, de SOT exclu à `<|translate|>` exclu.
    language_tokens: std::ops::Range<u32>,
}

/// Verdict openai : sans parole si `no_speech_prob > 0,6` et logprob moyen <= -1,0.
fn silence_verdict(no_speech_prob: f32, avg_logprob: f64) -> bool {
    no_speech_prob > NO_SPEECH_THRESHOLD && avg_logprob <= LOGPROB_THRESHOLD
}

/// État du decode RÉSIDENT (poids GPU + KV résident) lié à une génération.
#[cfg(gpu_metal)]
struct ResidentDecode<'a> {
    metal: &'a crate::MetalExecutor,
    dec: crate::metal_backend::WhisperResidentDecoder,
    kv: crate::metal_backend::WhisperDecodeKv,
}

/// Features encodeur : tenseur hôte, ou buffer resté sur le GPU depuis
/// l'encodeur résident ([`super::WhisperEncoder::encode_samples_resident`]).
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
    /// Charge le décodeur depuis un dossier HF local.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la config ou les poids nécessaires sont absents.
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

    /// Décode greedily depuis un préfixe de tokens et des features audio.
    ///
    /// Decode **incrémental** : le KV self-attn est mis en cache et grandit d'une
    /// ligne par token ; le KV cross-attn (encodeur figé) est **précalculé une
    /// fois**. Chaque pas ne traite que le nouveau token (single-query), ce qui
    /// supprime le coût O(n²) et la re-projection des 1500 frames par token de
    /// l'ancien `forward_tokens(&context)`. Byte-identique : mêmes matmuls,
    /// LayerNorm, GELU, attention (mêmes valeurs, simplement hoistées), même head.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si les dimensions ou les projections échouent, ou si
    /// le budget de tokens/positions est épuisé sans token de fin (EOT).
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

    /// Boucle greedy commune. Avec `rules`, les logits complets sont relus à
    /// chaque pas (y compris après SOT) pour les timestamps et les logprobs ;
    /// sans règles, le chemin résident garde l'argmax GPU. `on_token` reçoit
    /// les tokens générés après chaque ajout.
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
        // Le mode `Probe` ne relit que les logits du SOT : l'argmax GPU continue.
        let want_logits = rules.as_deref().is_some_and(|r| r.mode != RulesMode::Probe);
        if prompt_tokens.is_empty() {
            return Err(InferError::Config("préfixe Whisper vide".to_string()));
        }
        // Backend decode : RÉSIDENT (GPU, un command buffer/token, zéro readback)
        // par défaut sur Metal ; `SARAGOSSA_STT_DECODER_PEROP=1` rebascule per-op.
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
                    eprintln!("[dec] kv cross: {} us", t_kv.elapsed().as_micros());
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
                    "features Whisper résidentes sans décodeur résident".to_string(),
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

        // Prefill : on alimente le préfixe token par token (le KV self s'accumule) ;
        // les logits après le dernier token du préfixe prédisent le 1er token généré.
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
            return Err(InferError::Config("préfixe Whisper vide".to_string()));
        }

        // Mode `Probe` : seuls les logits du SOT comptaient.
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
                        InferError::Config("decode Whisper sans logits".to_string())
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
        // Sans timestamps, reprendre le décodage au bon instant n'est pas sûr :
        // mieux vaut refuser le résultat partiel que perdre des mots en silence.
        Err(InferError::Dimension(format!(
            "transcription Whisper incomplète: limite atteinte sans EOT (positions={}, budget_tokens={budget})",
            self.config.max_target_positions
        )))
    }

    /// Précalcule le KV cross-attn de chaque couche depuis les features encodeur
    /// (figées pour l'énoncé) — une seule fois, au lieu d'à chaque token.
    fn precompute_cross_kv(
        &self,
        audio_features: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Vec<LayerCrossKv>> {
        let [frames, _dim] = audio_features.shape() else {
            return Err(InferError::Dimension(format!(
                "features audio attendues rang 2, reçu {:?}",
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

    /// Prépare les poids GPU (mémoïsés) du décodeur résident.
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
                        "décodeur résident: projection non dense".to_string(),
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
                "lm_head Whisper attendu rang 2, reçu {:?}",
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

    /// Traite UN token à `position` : embed + 4 couches (self-attn KV-caché,
    /// cross-attn sur KV statique, FFN) + head. Append la K/V self du token dans
    /// `self_kv`. Renvoie les logits `[1, vocab]`.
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
                "model.decoder.embed_tokens.weight attendu rang 2, reçu {:?}",
                self.token_embeddings.shape()
            )));
        };
        let [pos_count, pos_dim] = self.positions.shape() else {
            return Err(InferError::Dimension(format!(
                "model.decoder.embed_positions.weight attendu rang 2, reçu {:?}",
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
        // Head = embeddings liés (biasless). Sur Metal, le matmul vocab (51866×1280)
        // part sur GPU (buffer poids mémoïsé par ptr) au lieu du matmul CPU 66 M
        // MAC/token ; l'argmax reste CPU sur les logits relus (~207 ko).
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
                    "model.decoder.embed_tokens.weight attendu [{},{}], reçu {shape:?}",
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
                    "model.decoder.embed_positions.weight attendu [>={},{}], reçu {shape:?}",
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
    /// Charge le pipeline Whisper complet depuis un dossier HF local.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si un artefact, un poids ou un token spécial manque.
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

    /// Transcrit tout le PCM f32 mono 16 kHz, par segments d'au plus 30 secondes
    /// coupés au minimum d'énergie local. Chaque segment garde `notimestamps`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si l'encodage, le décodage ou le tokenizer échoue,
    /// notamment si un segment épuise les positions du décodeur sans EOT.
    pub fn transcribe(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(String, String)> {
        self.transcribe_inner(samples, lang, WhisperTask::Transcribe, runtime, None)
    }

    /// `false` pour un modèle anglais seul (`*.en`), sans `<|translate|>`.
    #[must_use]
    pub fn can_translate(&self) -> bool {
        self.translate_token.is_some()
    }

    /// Comme [`Self::transcribe`] avec la tâche `<|translate|>` : le texte
    /// rendu est en anglais. `lang` désigne la langue SOURCE (`auto` : aucun
    /// token de langue, comme la transcription).
    ///
    /// # Errors
    ///
    /// Mêmes erreurs que [`Self::transcribe`], plus un refus si le tokenizer
    /// n'a pas `<|translate|>` (modèle anglais seul).
    pub fn translate(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(String, String)> {
        self.transcribe_inner(samples, lang, WhisperTask::Translate, runtime, None)
    }

    /// Comme [`Self::transcribe`], en appelant `on_delta` dès qu'un morceau de
    /// texte est décodé. La concaténation des deltas égale le texte renvoyé.
    ///
    /// # Errors
    ///
    /// Mêmes erreurs que [`Self::transcribe`], plus celles de `on_delta`.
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
        // Features gardées sur le GPU jusqu'au KV cross (identiques au bit :
        // seules des copies f32 disparaissent). `SARAGOSSA_STT_FEATURES_HOST=1`
        // rétablit le readback ; les replis per-op le rétablissent aussi.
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
            eprintln!("[stt] encode: {} ms", t_enc.elapsed().as_millis());
        }
        Ok(audio_features)
    }

    /// Transcrit depuis des features audio Whisper déjà encodées.
    ///
    /// Le chemin ANE de `reti` injecte ici les hidden states de l'encodeur
    /// CoreML, tandis que `transcribe` conserve l'encodage saragossa existant.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le décodage ou le tokenizer échoue.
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
                    "tokenizer Whisper sans {TRANSLATE_TOKEN} : modèle anglais seul, traduction indisponible"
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

    /// Règle d'openai-whisper : fenêtre sans parole si `no_speech_prob` (logits du
    /// SOT) dépasse 0,6 ET que le logprob moyen du décodage greedy ne dépasse pas
    /// -1,0. Sans cela, whisper-tiny hallucine « ... » sur du silence. Le sondage
    /// du SOT est peu coûteux ; le décodage complet n'a lieu que si la fenêtre
    /// est suspecte, donc la parole garde le chemin résident inchangé.
    ///
    /// NOTE: le logprob est calculé sans `suppress_tokens` ni `suppress_blank`,
    /// donc avec un petit écart par rapport à openai près du seuil. Le token de
    /// langue n'est jamais compté : il fait partie du préfixe, même en mode auto.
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
        // `generated` exclut l'EOT mais `select` en a cumulé le logprob : +1.
        Ok(silence_verdict(
            probe.no_speech_prob,
            plain.sum_logprob / (generated.len() + 1) as f64,
        ))
    }

    /// Langue la plus probable après le SOT, comme la détection d'openai-whisper.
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
        // Sans token de langue, `<|translate|>` suit directement le SOT, hors
        // distribution : whisper-tiny traduit alors du bruit. La langue lue sur
        // les logits du SOT (sondage d'un seul pas) est posée dans le préfixe.
        // La transcription garde son préfixe `auto` historique (goldens).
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
                // Redécoder le préfixe à chaque token (≤ 448) reste négligeable
                // devant un pas GPU et suit exactement le décodage final.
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
                // Le reste retenu (blancs, `U+FFFD` final) part avec le dernier token.
                if let Some(delta) = deltas.finish(&text) {
                    on_delta(&delta)?;
                }
                generated
            }
        };
        if timing {
            eprintln!(
                "[stt] decode: {} ms ({} tokens)",
                t_dec.elapsed().as_millis(),
                generated.len()
            );
        }
        let text = decode_generated_tokens(&self.tokenizer, &generated)?;
        Ok((text.trim().to_string(), effective_lang))
    }

    /// Transcription horodatée (`verbose_json`) : mêmes fenêtres de 30 s que
    /// [`Self::transcribe`], décodées avec les tokens `<|t.tt|>`.
    ///
    /// Le décodage horodaté diffère du mode `notimestamps` : son texte peut
    /// s'écarter légèrement de [`Self::transcribe`].
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le tokenizer n'a pas de timestamps, ou si
    /// l'encodage, le décodage ou le tokenizer échoue.
    pub fn transcribe_verbose(
        &self,
        samples: &[f32],
        lang: &str,
        runtime: ForwardRuntime<'_>,
    ) -> Result<WhisperTranscript> {
        self.verbose(samples, lang, WhisperTask::Transcribe, runtime)
    }

    /// Comme [`Self::transcribe_verbose`] avec la tâche `<|translate|>` :
    /// segments horodatés en anglais, `language` reste la langue source.
    ///
    /// # Errors
    ///
    /// Mêmes erreurs que [`Self::transcribe_verbose`] et [`Self::translate`].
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
            InferError::Config(format!("tokenizer Whisper sans {FIRST_TIMESTAMP_TOKEN}"))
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
            // Même préfixe que `decode_text` : traduire `auto` exige la langue.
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

/// KV self-attn d'UNE couche, en cache CPU, append-only (grandit d'une ligne par
/// token décodé). Remplace la re-projection de tout le contexte à chaque pas.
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
                "append KV self: attendu {}, reçu k={} v={}",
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

/// KV cross-attn d'UNE couche, précalculé une fois sur les features encodeur.
struct LayerCrossKv {
    k: Vec<f32>,
    v: Vec<f32>,
    frames: usize,
}

/// Attention multi-têtes single-query (le token courant attend tout le KV caché).
/// Miroir exact de `multi_head_attention` (whisper.rs) pour `q_seq = 1`, sans
/// masque (le cache ne contient que des positions ≤ courante en self, toutes les
/// frames en cross) : softmax stable, `scale = 1/sqrt(head_dim)`, mêmes ordres
/// d'accumulation → byte-identique à la dernière ligne de l'ancien chemin.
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
        .ok_or_else(|| InferError::Dimension("single-query attention kv déborde".to_string()))?;
    if k.len() != expected || v.len() != expected {
        return Err(InferError::Dimension(format!(
            "single-query attention k={} v={} attendu {expected}",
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
            .expect("invariant: embeddings valides");
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.data(), &[11.0, 22.0, 35.0, 46.0]);
    }

    #[test]
    fn generate_greedy_rejects_empty_prompt() {
        let decoder = tiny_decoder_without_layers();
        let audio = Tensor::from_vec(vec![1, 2], vec![0.0, 0.0]).expect("invariant: audio");
        let err = decoder
            .generate_greedy(&audio, &[], 1, 0, ForwardRuntime::cpu())
            .expect_err("invariant: préfixe vide rejeté");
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
                .expect_err("invariant: sans EOT le résultat est incomplet");
            assert!(err.to_string().contains("limite atteinte sans EOT"));
        }
        assert!(decoder
            .generate_greedy(&audio, &[0], 448, 0, ForwardRuntime::cpu())?
            .is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "inférence: snapshot Whisper local et Metal requis"]
    fn long_audio_matches_concatenated_segments() -> Result<()> {
        let model_dir = local_whisper_tiny_dir()
            .ok_or_else(|| InferError::Config("snapshot Whisper local requis".to_string()))?;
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

    /// Transcription metal-rs ≡ golden mlx-rs figé (sans mlx-rs ; charge whisper-tiny
    /// pour l'inférence metal-rs sur l'entrée PCM16k golden). Égalité exacte texte+lang.
    #[test]
    #[ignore = "golden: charge whisper-tiny (cache HF) pour la transcription metal-rs"]
    fn golden_transcribe_matches_fixture() -> Result<()> {
        let Some(model_dir) = local_whisper_tiny_dir() else {
            eprintln!("skip: snapshot openai/whisper-tiny absent du cache HF");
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
            crate::MetalExecutor::new().expect("invariant: Metal disponible pour le test live"),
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
