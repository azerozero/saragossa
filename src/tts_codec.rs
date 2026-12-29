//! Qwen3-TTS f32 codec decoder for the saragossa TTS pipeline.

use crate::tts::{SafetensorPayload, TtsCodecConfig, TtsDecoderConfig};
use crate::{rms_norm, InferError, Result, Tensor};
use rayon::prelude::*;
use std::collections::HashMap;

mod weights;
use weights::CodecWeights;

/// Frames per batch for batch decoding on the GPU prefix: bounds the memory of the
/// attention scores without changing the PCM (invariant to the chunking).
#[cfg(gpu_metal)]
const CODEC_GPU_PREFIX_LOT_FRAMES: usize = 64;

#[derive(Debug)]
pub(crate) struct TtsCodec {
    cfg: TtsDecoderConfig,
    sample_rate: u32,
    weights: CodecWeights,
    /// GPU-resident forward of the hot section (`decoder.decoder.*`), built
    /// at load time when Metal is available and `SARAGOSSA_TTS_CODEC_GPU` is on (default).
    /// CPU fallback (byte-identical) if absent.
    #[cfg(gpu_metal)]
    gpu: Option<crate::tts_codec_gpu::CodecGpu>,
}

#[derive(Debug, Default)]
pub(crate) struct TtsCodecStreamState {
    /// GPU prefix requested; `false`: exact CPU prefix (greedy, oracles).
    gpu_prefix: bool,
    generated_frames: usize,
    hidden_time: usize,
    emitted_samples: usize,
    prefix: TtsCodecPrefixStreamState,
    #[cfg(gpu_metal)]
    gpu: Option<crate::tts_codec_gpu::CodecGpuStream>,
}

impl TtsCodecStreamState {
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn capture_audio_state(&self) -> Result<()> {
        use crate::metal_backend::ops::shadow::{self, audio};
        shadow::terminal(
            "stream_state",
            vec![
                self.generated_frames as u32,
                self.hidden_time as u32,
                self.emitted_samples as u32,
            ],
        );
        let save = |name, data: &Option<Nlc>| {
            if let Some(x) = data {
                audio::floats(name, &x.data);
            }
        };
        save("pre_conv", &self.prefix.pre_conv.context);
        for layer in &self.prefix.transformer.layers {
            save("stream_k", &layer.k);
            save("stream_v", &layer.v);
        }
        for layer in &self.prefix.upsample {
            save("transpose", &layer.transpose.context);
            save("convnext", &layer.convnext.context);
        }
        self.gpu
            .as_ref()
            .ok_or_else(|| InferError::Metal("missing stream".into()))?
            .capture_audio_state()
    }

    /// The CPU fallback re-decodes the whole prefix despite the name of this state.
    pub(crate) fn is_incremental(&self) -> bool {
        #[cfg(gpu_metal)]
        {
            self.gpu.is_some()
        }
        #[cfg(not(gpu_metal))]
        {
            false
        }
    }
}

#[derive(Debug, Default)]
struct TtsCodecPrefixStreamState {
    pre_conv: CpuConvStreamState,
    transformer: PreTransformerStreamState,
    upsample: Vec<UpsampleStreamState>,
}

#[derive(Debug, Default)]
struct CpuConvStreamState {
    context: Option<Nlc>,
}

#[derive(Debug, Default)]
struct PreTransformerStreamState {
    layers: Vec<CodecAttentionStreamState>,
}

#[derive(Debug, Default)]
struct CodecAttentionStreamState {
    k: Option<Nlc>,
    v: Option<Nlc>,
}

#[derive(Debug, Default)]
struct UpsampleStreamState {
    transpose: CpuConvStreamState,
    convnext: CpuConvStreamState,
}

#[derive(Clone, Debug)]
struct Nlc {
    time: usize,
    channels: usize,
    data: Vec<f32>,
}

impl TtsCodec {
    pub(crate) fn load(payload: &SafetensorPayload, config: &TtsCodecConfig) -> Result<Self> {
        let cfg = config.decoder_config.clone();
        let sample_rate = u32::try_from(config.output_sample_rate).map_err(|_| {
            InferError::Config(format!(
                "TTS output_sample_rate is negative: {}",
                config.output_sample_rate
            ))
        })?;
        let mut weights = HashMap::new();
        let mut cluster = HashMap::new();
        let mut embsum = HashMap::new();
        let decoder_only = crate::runtime_flags::tts_codec_decoder_only_enabled();

        for name in payload.names() {
            // The cloning Mimi encoder has its own loader. Synthesis
            // reads no `encoder.*` weight from this shared checkpoint.
            if decoder_only && name.starts_with("encoder.") {
                continue;
            }
            if let Some(base) = name.strip_suffix("._codebook.cluster_usage") {
                cluster.insert(
                    format!("{base}.codebook"),
                    payload.read_dense_tensor(&name)?,
                );
            } else if let Some(base) = name.strip_suffix("._codebook.embedding_sum") {
                embsum.insert(
                    format!("{base}.codebook"),
                    payload.read_dense_tensor(&name)?,
                );
            } else if let Some(base) = name.strip_suffix(".codebook.cluster_usage") {
                cluster.insert(
                    format!("{base}.codebook"),
                    payload.read_dense_tensor(&name)?,
                );
            } else if let Some(base) = name.strip_suffix(".codebook.embed_sum") {
                embsum.insert(
                    format!("{base}.codebook"),
                    payload.read_dense_tensor(&name)?,
                );
            } else if name.ends_with(".codebook.initialized") {
                continue;
            } else {
                weights.insert(name.clone(), payload.read_dense_tensor(&name)?);
            }
        }

        for (base, usage) in cluster {
            let sum = embsum
                .get(&base)
                .ok_or_else(|| InferError::MissingWeight(format!("{base}.embedding_sum codec")))?;
            weights.insert(format!("{base}.embed.weight"), codebook_embed(&usage, sum)?);
        }

        // GPU-resident forward of the hot section: best-effort at load time.
        if crate::tts::memory::enabled() {
            crate::tts::memory::checkpoint(
                "codec_cpu",
                &[(
                    "codec_cpu",
                    weights.values().map(Tensor::capacity_bytes).sum(),
                )],
            );
        }
        // Failure (no Metal, broken kernel, missing weight) ⇒ silent CPU fallback.
        #[cfg(gpu_metal)]
        let gpu = if crate::runtime_flags::env_flag("SARAGOSSA_TTS_CODEC_GPU", true) {
            match crate::tts_codec_gpu::CodecGpu::new(&weights, &cfg) {
                Ok(gpu) => Some(gpu),
                Err(error) => {
                    stderrln!("GPU codec unavailable, falling back to CPU: {error}");
                    None
                }
            }
        } else {
            None
        };
        crate::tts::memory::checkpoint("codec_gpu", &[]);

        let lazy_cpu = crate::runtime_flags::tts_codec_lazy_cpu_enabled();
        #[cfg(gpu_metal)]
        let discard = |name: &str| {
            lazy_cpu
                && gpu.as_ref().is_some_and(|gpu| {
                    name.starts_with("decoder.decoder.")
                        || (gpu.has_prefix()
                            && name.starts_with("decoder.")
                            && !name.starts_with("decoder.quantizer."))
                })
        };
        #[cfg(not(gpu_metal))]
        let discard = |_name: &str| {
            let _ = lazy_cpu;
            false
        };
        let weights = CodecWeights::new(weights, payload, discard);
        if crate::tts::memory::enabled() {
            crate::tts::memory::checkpoint(
                "codec_retained",
                &[("codec_cpu", weights.retained_bytes())],
            );
        }

        Ok(Self {
            cfg,
            sample_rate,
            weights,
            #[cfg(gpu_metal)]
            gpu,
        })
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Tells whether the codec's GPU-resident forward is active (parity tests).
    #[cfg(test)]
    pub(crate) fn gpu_active(&self) -> bool {
        #[cfg(gpu_metal)]
        {
            self.gpu.is_some()
        }
        #[cfg(not(gpu_metal))]
        {
            false
        }
    }

    pub(crate) fn decode_codes(&self, generated: &[Vec<i32>]) -> Result<Vec<f32>> {
        self.decode_codes_with(generated, true)
    }

    /// Decodes with the CPU prefix: bit-for-bit historical PCM, for the
    /// greedy decoding and its goldens.
    pub(crate) fn decode_codes_exact(&self, generated: &[Vec<i32>]) -> Result<Vec<f32>> {
        self.decode_codes_with(generated, false)
    }

    fn decode_codes_with(&self, generated: &[Vec<i32>], gpu_prefix: bool) -> Result<Vec<f32>> {
        if generated.is_empty() {
            return Ok(Vec::new());
        }
        // GPU prefix: the batch goes through fixed streaming chunks, PCM
        // bit-identical whatever the chunking. The chunks bound the
        // attention scores to `chunk × heads × keys` instead of `T² × heads`.
        #[cfg(gpu_metal)]
        if gpu_prefix && self.gpu_prefix_active() {
            return self.decode_codes_in_lots(generated, CODEC_GPU_PREFIX_LOT_FRAMES);
        }
        #[cfg(not(gpu_metal))]
        let _ = gpu_prefix;
        let hidden = self.decode_prefix(generated)?;
        // Hot section (`decoder.decoder.*`, ~94 % of the cost): GPU-resident forward
        // when available, otherwise a byte-identical CPU fallback (the parity oracle).
        #[cfg(gpu_metal)]
        if let Some(gpu) = self.gpu.as_ref() {
            let pcm = gpu.decode_tail(hidden.time, hidden.channels, &hidden.data)?;
            return Ok(pcm.into_iter().map(|s| s.clamp(-1.0, 1.0)).collect());
        }
        self.decode_tail_cpu(&hidden)
    }

    /// Decodes `generated` in streaming chunks of `lot` frames (GPU prefix if
    /// active) and concatenates the PCM.
    #[cfg(gpu_metal)]
    pub(crate) fn decode_codes_in_lots(
        &self,
        generated: &[Vec<i32>],
        lot: usize,
    ) -> Result<Vec<f32>> {
        let lot = lot.max(1);
        let mut state = self.new_stream_state();
        let mut pcm = Vec::new();
        let mut end = 0;
        while end < generated.len() {
            end = end.saturating_add(lot).min(generated.len());
            pcm.extend(self.decode_codes_streaming(&mut state, &generated[..end])?);
        }
        Ok(pcm)
    }

    pub(crate) fn new_stream_state(&self) -> TtsCodecStreamState {
        TtsCodecStreamState {
            gpu_prefix: true,
            #[cfg(gpu_metal)]
            gpu: self.gpu.as_ref().map(|gpu| gpu.new_stream()),
            ..TtsCodecStreamState::default()
        }
    }

    /// Streaming state on the CPU prefix (see [`Self::decode_codes_exact`]).
    pub(crate) fn new_stream_state_exact(&self) -> TtsCodecStreamState {
        TtsCodecStreamState {
            gpu_prefix: false,
            ..self.new_stream_state()
        }
    }

    /// Decodes a growing prefix and returns only the new PCM.
    ///
    /// The Metal path advances the causal CPU prefix incrementally, then the hot section
    /// `decoder.decoder.*` with the conv/transpose contexts and the attention K/V.
    ///
    /// # Errors
    ///
    /// Returns an error if the prefix regresses or if the codec fails.
    pub(crate) fn decode_codes_streaming(
        &self,
        state: &mut TtsCodecStreamState,
        generated: &[Vec<i32>],
    ) -> Result<Vec<f32>> {
        let gpu_prefix = state.gpu_prefix && self.gpu_prefix_active();
        self.decode_codes_streaming_with(state, generated, gpu_prefix)
    }
    /// GPU prefix active: GPU forward present together with its prefix, RVQ in two
    /// groups (semantic then acoustic).
    fn gpu_prefix_active(&self) -> bool {
        #[cfg(gpu_metal)]
        {
            self.gpu.as_ref().is_some_and(|gpu| gpu.has_prefix())
                && self.cfg.num_quantizers > self.cfg.num_semantic_quantizers
        }
        #[cfg(not(gpu_metal))]
        {
            false
        }
    }

    fn decode_codes_streaming_with(
        &self,
        state: &mut TtsCodecStreamState,
        generated: &[Vec<i32>],
        gpu_prefix: bool,
    ) -> Result<Vec<f32>> {
        if generated.len() < state.generated_frames {
            return Err(InferError::Dimension(format!(
                "codec streaming prefix went backwards: {} < {}",
                generated.len(),
                state.generated_frames
            )));
        }
        if generated.is_empty() || generated.len() == state.generated_frames {
            return Ok(Vec::new());
        }

        #[cfg(gpu_metal)]
        if let (true, Some(gpu), Some(gpu_state)) =
            (gpu_prefix, self.gpu.as_ref(), state.gpu.as_mut())
        {
            let new_codes = &generated[state.generated_frames..];
            let semantic =
                usize_from_i32(self.cfg.num_semantic_quantizers, "num_semantic_quantizers")?;
            let total = usize_from_i32(self.cfg.num_quantizers, "num_quantizers")?;
            let first = self.rvq_sum(new_codes, 0, semantic, "decoder.quantizer.rvq_first")?;
            let rest = self.rvq_sum(
                new_codes,
                semantic,
                total - semantic,
                "decoder.quantizer.rvq_rest",
            )?;
            let pcm = gpu.decode_rvq_streaming(gpu_state, first.time, &first.data, &rest.data)?;
            state.generated_frames = generated.len();
            state.emitted_samples = state.emitted_samples.saturating_add(pcm.len());
            return Ok(pcm.into_iter().map(|s| s.clamp(-1.0, 1.0)).collect());
        }
        #[cfg(gpu_metal)]
        if let Some(gpu_state) = state.gpu.as_mut() {
            let hidden = self
                .decode_prefix_streaming(&mut state.prefix, &generated[state.generated_frames..])?;
            let pcm = self
                .gpu
                .as_ref()
                .ok_or_else(|| {
                    InferError::Metal(
                        "GPU codec streaming without an active GPU forward".to_string(),
                    )
                })?
                .decode_tail_streaming(gpu_state, hidden.time, hidden.channels, &hidden.data)?;
            state.hidden_time = state.hidden_time.saturating_add(hidden.time);
            state.generated_frames = generated.len();
            state.emitted_samples = state.emitted_samples.saturating_add(pcm.len());
            return Ok(pcm.into_iter().map(|s| s.clamp(-1.0, 1.0)).collect());
        }

        // Same prefix as the state: an exact state never falls back to the GPU.
        let pcm = self.decode_codes_with(generated, gpu_prefix)?;
        if pcm.len() < state.emitted_samples {
            return Err(InferError::Dimension(format!(
                "codec streaming PCM went backwards: {} < {}",
                pcm.len(),
                state.emitted_samples
            )));
        }
        let delta = pcm[state.emitted_samples..].to_vec();
        state.emitted_samples = pcm.len();
        state.generated_frames = generated.len();
        Ok(delta)
    }

    /// CPU prefix (RVQ → `pre_conv` → `pre_transformer` → upsampling loop),
    /// producing the `hidden` input of the `decoder.decoder` section (shared by
    /// the GPU and CPU paths).
    fn decode_prefix(&self, generated: &[Vec<i32>]) -> Result<Nlc> {
        let mut hidden = self.rvq_decode(generated)?;
        hidden = self.causal_conv1d(
            &hidden,
            "decoder.pre_conv.conv.weight",
            "decoder.pre_conv.conv.bias",
            1,
            1,
        )?;
        hidden = self.pre_transformer(&hidden)?;

        for (idx, factor) in self.cfg.upsampling_ratios.iter().copied().enumerate() {
            hidden = self.causal_transpose1d(
                &hidden,
                &format!("decoder.upsample.{idx}.0.conv.weight"),
                &format!("decoder.upsample.{idx}.0.conv.bias"),
                usize_from_i32(factor, "upsampling ratio")?,
            )?;
            hidden = self.convnext_block(
                &hidden,
                &format!("decoder.upsample.{idx}.1"),
                usize_from_i32(self.cfg.latent_dim, "latent_dim")?,
            )?;
        }
        Ok(hidden)
    }

    fn decode_prefix_streaming(
        &self,
        state: &mut TtsCodecPrefixStreamState,
        new_codes: &[Vec<i32>],
    ) -> Result<Nlc> {
        if new_codes.is_empty() {
            return Nlc::new(
                0,
                usize_from_i32(self.cfg.latent_dim, "latent_dim")?,
                Vec::new(),
            );
        }
        let mut hidden = self.rvq_decode(new_codes)?;
        hidden = self.causal_conv1d_stream(
            &mut state.pre_conv,
            &hidden,
            "decoder.pre_conv.conv.weight",
            "decoder.pre_conv.conv.bias",
            1,
            1,
        )?;
        hidden = self.pre_transformer_stream(&mut state.transformer, &hidden)?;

        let blocks = self.cfg.upsampling_ratios.len();
        if state.upsample.len() < blocks {
            state
                .upsample
                .resize_with(blocks, UpsampleStreamState::default);
        }
        for (idx, factor) in self.cfg.upsampling_ratios.iter().copied().enumerate() {
            hidden = self.causal_transpose1d_stream(
                &mut state.upsample[idx].transpose,
                &hidden,
                &format!("decoder.upsample.{idx}.0.conv.weight"),
                &format!("decoder.upsample.{idx}.0.conv.bias"),
                usize_from_i32(factor, "upsampling ratio")?,
            )?;
            hidden = self.convnext_block_stream(
                &mut state.upsample[idx].convnext,
                &hidden,
                &format!("decoder.upsample.{idx}.1"),
                usize_from_i32(self.cfg.latent_dim, "latent_dim")?,
            )?;
        }
        Ok(hidden)
    }

    /// Switches the GPU convolutions to tiled kernels (oracles).
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn set_gpu_conv_tiled(&mut self, enabled: bool) {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_conv_tiled(enabled);
        }
    }

    /// Per-kernel profile of the streaming GPU section: CPU prefix, chunks of
    /// `lot` frames, the first chunk (empty contexts) discarded. Also returns the
    /// GPU duration of a single command buffer per chunk, on a second state.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn profile_gpu_tail(
        &self,
        codes: &[Vec<i32>],
        lot: usize,
    ) -> Result<(Vec<crate::tts_codec_gpu::KernelTime>, f64, usize)> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| InferError::Metal("profile: GPU codec missing".to_string()))?;
        let hidden = self.decode_prefix(codes)?;
        let rows = hidden.time / codes.len().max(1);
        let chunk = lot * rows * hidden.channels;
        let mut split = gpu.new_stream();
        let mut whole = gpu.new_stream();
        let (mut kernels, mut single_ns, mut frames) = (Vec::new(), 0.0, 0);
        for (index, part) in hidden.data.chunks(chunk).enumerate() {
            let time = part.len() / hidden.channels;
            let rec = gpu.profile_tail_stream(&mut split, time, hidden.channels, part)?;
            let ns = gpu.time_tail_stream(&mut whole, time, hidden.channels, part)?;
            if index > 0 {
                kernels.extend(rec);
                single_ns += ns;
                frames += time / rows;
            }
        }
        Ok((kernels, single_ns, frames))
    }

    /// Decodes entirely on the CPU (parity oracle, bypasses the GPU forward).
    #[cfg(test)]
    pub(crate) fn decode_codes_cpu(&self, generated: &[Vec<i32>]) -> Result<Vec<f32>> {
        if generated.is_empty() {
            return Ok(Vec::new());
        }
        let hidden = self.decode_prefix(generated)?;
        self.decode_tail_cpu(&hidden)
    }

    /// Section `decoder.decoder.0` → tail on the CPU (scalar rayon). Parity oracle:
    /// the output of [`Self::decode_codes`] on the GPU is compared to this
    /// path (audio tolerance). `hidden` = output of the upsampling loop.
    fn decode_tail_cpu(&self, hidden: &Nlc) -> Result<Vec<f32>> {
        let mut wav = self.causal_conv1d(
            hidden,
            "decoder.decoder.0.conv.weight",
            "decoder.decoder.0.conv.bias",
            1,
            1,
        )?;
        for (idx, rate) in self.cfg.upsample_rates.iter().copied().enumerate() {
            let block = idx + 1;
            wav = self.snake_beta(
                &wav,
                &format!("decoder.decoder.{block}.block.0.alpha"),
                &format!("decoder.decoder.{block}.block.0.beta"),
            )?;
            wav = self.causal_transpose1d(
                &wav,
                &format!("decoder.decoder.{block}.block.1.conv.weight"),
                &format!("decoder.decoder.{block}.block.1.conv.bias"),
                usize_from_i32(rate, "upsample rate")?,
            )?;
            for (slot, dilation) in [(2_usize, 1_usize), (3, 3), (4, 9)] {
                wav = self.decoder_residual_unit(
                    &wav,
                    &format!("decoder.decoder.{block}.block.{slot}"),
                    dilation,
                )?;
            }
        }
        wav = self.snake_beta(&wav, "decoder.decoder.5.alpha", "decoder.decoder.5.beta")?;
        wav = self.causal_conv1d(
            &wav,
            "decoder.decoder.6.conv.weight",
            "decoder.decoder.6.conv.bias",
            1,
            1,
        )?;
        if wav.channels != 1 {
            return Err(InferError::Dimension(format!(
                "codec wav expected mono, got {} channels",
                wav.channels
            )));
        }
        Ok(wav.data.into_iter().map(|s| s.clamp(-1.0, 1.0)).collect())
    }

    fn rvq_decode(&self, generated: &[Vec<i32>]) -> Result<Nlc> {
        let semantic = usize_from_i32(self.cfg.num_semantic_quantizers, "num_semantic_quantizers")?;
        let total = usize_from_i32(self.cfg.num_quantizers, "num_quantizers")?;
        let first = self.rvq_decode_one(generated, 0, semantic, "decoder.quantizer.rvq_first")?;
        if total <= semantic {
            return Ok(first);
        }
        let rest = self.rvq_decode_one(
            generated,
            semantic,
            total - semantic,
            "decoder.quantizer.rvq_rest",
        )?;
        first.add(&rest)
    }

    fn rvq_decode_one(
        &self,
        generated: &[Vec<i32>],
        group_offset: usize,
        n_q: usize,
        prefix: &str,
    ) -> Result<Nlc> {
        let acc = self.rvq_sum(generated, group_offset, n_q, prefix)?;
        self.conv1x1(&acc, &format!("{prefix}.output_proj.weight"))
    }

    /// Sum of the embeddings of the `n_q` codebooks of an RVQ group, `[time, dim]`.
    fn rvq_sum(
        &self,
        generated: &[Vec<i32>],
        group_offset: usize,
        n_q: usize,
        prefix: &str,
    ) -> Result<Nlc> {
        let emb0 = self.weight(&format!("{prefix}.vq.layers.0.codebook.embed.weight"))?;
        let inner = matrix_shape(emb0)?.1;
        let mut acc = Nlc::zeros(generated.len(), inner);
        for q in 0..n_q {
            let emb = self.weight(&format!("{prefix}.vq.layers.{q}.codebook.embed.weight"))?;
            for (time, frame) in generated.iter().enumerate() {
                let code = frame.get(group_offset + q).ok_or_else(|| {
                    InferError::Dimension(format!(
                        "TTS frame without codebook {}",
                        group_offset + q
                    ))
                })?;
                let row = row_i32(emb, *code)?;
                acc.add_row_in_place(time, row)?;
            }
        }
        Ok(acc)
    }

    fn pre_transformer(&self, x: &Nlc) -> Result<Nlc> {
        let mut h = self.linear(x, "decoder.pre_transformer.input_proj")?;
        for layer in 0..usize_from_i32(self.cfg.num_hidden_layers, "codec layers")? {
            let prefix = format!("decoder.pre_transformer.layers.{layer}");
            let residual = h.clone();
            let hn = self.rms_norm_nlc(
                &h,
                &format!("{prefix}.input_layernorm.weight"),
                self.cfg.rms_norm_eps,
            )?;
            let attn = self.codec_attention(&hn, &format!("{prefix}.self_attn"))?;
            let attn = self.mul_channel(&attn, &format!("{prefix}.self_attn_layer_scale.scale"))?;
            h = residual.add(&attn)?;

            let residual = h.clone();
            let hn = self.rms_norm_nlc(
                &h,
                &format!("{prefix}.post_attention_layernorm.weight"),
                self.cfg.rms_norm_eps,
            )?;
            let gate = self.linear(&hn, &format!("{prefix}.mlp.gate_proj"))?;
            let up = self.linear(&hn, &format!("{prefix}.mlp.up_proj"))?;
            let act = gate.map(silu_scalar);
            let ff = self.linear(&act.mul(&up)?, &format!("{prefix}.mlp.down_proj"))?;
            let ff = self.mul_channel(&ff, &format!("{prefix}.mlp_layer_scale.scale"))?;
            h = residual.add(&ff)?;
        }
        let h = self.rms_norm_nlc(
            &h,
            "decoder.pre_transformer.norm.weight",
            self.cfg.rms_norm_eps,
        )?;
        self.linear(&h, "decoder.pre_transformer.output_proj")
    }

    fn pre_transformer_stream(
        &self,
        state: &mut PreTransformerStreamState,
        x: &Nlc,
    ) -> Result<Nlc> {
        let mut h = self.linear(x, "decoder.pre_transformer.input_proj")?;
        let layers = usize_from_i32(self.cfg.num_hidden_layers, "codec layers")?;
        if state.layers.len() < layers {
            state
                .layers
                .resize_with(layers, CodecAttentionStreamState::default);
        }
        for (layer, layer_state) in state.layers.iter_mut().enumerate().take(layers) {
            let prefix = format!("decoder.pre_transformer.layers.{layer}");
            let residual = h.clone();
            let hn = self.rms_norm_nlc(
                &h,
                &format!("{prefix}.input_layernorm.weight"),
                self.cfg.rms_norm_eps,
            )?;
            let attn =
                self.codec_attention_stream(layer_state, &hn, &format!("{prefix}.self_attn"))?;
            let attn = self.mul_channel(&attn, &format!("{prefix}.self_attn_layer_scale.scale"))?;
            h = residual.add(&attn)?;

            let residual = h.clone();
            let hn = self.rms_norm_nlc(
                &h,
                &format!("{prefix}.post_attention_layernorm.weight"),
                self.cfg.rms_norm_eps,
            )?;
            let gate = self.linear(&hn, &format!("{prefix}.mlp.gate_proj"))?;
            let up = self.linear(&hn, &format!("{prefix}.mlp.up_proj"))?;
            let act = gate.map(silu_scalar);
            let ff = self.linear(&act.mul(&up)?, &format!("{prefix}.mlp.down_proj"))?;
            let ff = self.mul_channel(&ff, &format!("{prefix}.mlp_layer_scale.scale"))?;
            h = residual.add(&ff)?;
        }
        let h = self.rms_norm_nlc(
            &h,
            "decoder.pre_transformer.norm.weight",
            self.cfg.rms_norm_eps,
        )?;
        self.linear(&h, "decoder.pre_transformer.output_proj")
    }

    fn codec_attention(&self, x: &Nlc, prefix: &str) -> Result<Nlc> {
        let head_dim = usize_from_i32(self.cfg.head_dim, "codec head_dim")?;
        let n_heads = usize_from_i32(self.cfg.num_attention_heads, "codec heads")?;
        let n_kv = usize_from_i32(self.cfg.num_key_value_heads, "codec kv heads")?;
        if n_heads % n_kv != 0 {
            return Err(InferError::Dimension(format!(
                "codec heads {n_heads} not divisible by kv_heads {n_kv}"
            )));
        }
        let q = self.linear(x, &format!("{prefix}.q_proj"))?;
        let k = self.linear(x, &format!("{prefix}.k_proj"))?;
        let v = self.linear(x, &format!("{prefix}.v_proj"))?;
        let q = rope_heads(&q, n_heads, head_dim, self.cfg.rope_theta)?;
        let k = rope_heads(&k, n_kv, head_dim, self.cfg.rope_theta)?;
        let scale = (head_dim as f32).powf(-0.5);
        let mut out = Nlc::zeros(x.time, n_heads * head_dim);
        let kv_repeat = n_heads / n_kv;

        for time in 0..x.time {
            for head in 0..n_heads {
                let kv_head = head / kv_repeat;
                let mut scores = vec![0.0_f32; time + 1];
                for (key_time, score) in scores.iter_mut().enumerate().take(time + 1) {
                    let mut dot = 0.0_f32;
                    for dim in 0..head_dim {
                        dot += q.get(time, head * head_dim + dim)
                            * k.get(key_time, kv_head * head_dim + dim);
                    }
                    *score = dot * scale;
                }
                softmax_in_place(&mut scores);
                for dim in 0..head_dim {
                    let mut acc = 0.0_f32;
                    for (key_time, score) in scores.iter().copied().enumerate() {
                        acc += score * v.get(key_time, kv_head * head_dim + dim);
                    }
                    out.set(time, head * head_dim + dim, acc);
                }
            }
        }
        self.linear(&out, &format!("{prefix}.o_proj"))
    }

    fn codec_attention_stream(
        &self,
        state: &mut CodecAttentionStreamState,
        x: &Nlc,
        prefix: &str,
    ) -> Result<Nlc> {
        let head_dim = usize_from_i32(self.cfg.head_dim, "codec head_dim")?;
        let n_heads = usize_from_i32(self.cfg.num_attention_heads, "codec heads")?;
        let n_kv = usize_from_i32(self.cfg.num_key_value_heads, "codec kv heads")?;
        if n_heads % n_kv != 0 {
            return Err(InferError::Dimension(format!(
                "codec heads {n_heads} not divisible by kv_heads {n_kv}"
            )));
        }
        let past = state.k.as_ref().map_or(0, |cache| cache.time);
        let q = self.linear(x, &format!("{prefix}.q_proj"))?;
        let k = self.linear(x, &format!("{prefix}.k_proj"))?;
        let v = self.linear(x, &format!("{prefix}.v_proj"))?;
        let q = rope_heads_at(&q, n_heads, head_dim, self.cfg.rope_theta, past)?;
        let k = rope_heads_at(&k, n_kv, head_dim, self.cfg.rope_theta, past)?;
        state.k = Some(append_optional_nlc(state.k.as_ref(), &k)?);
        state.v = Some(append_optional_nlc(state.v.as_ref(), &v)?);
        let k_cache = state
            .k
            .as_ref()
            .ok_or_else(|| InferError::Dimension("codec K cache empty".to_string()))?;
        let v_cache = state
            .v
            .as_ref()
            .ok_or_else(|| InferError::Dimension("codec V cache empty".to_string()))?;
        let scale = (head_dim as f32).powf(-0.5);
        let mut out = Nlc::zeros(x.time, n_heads * head_dim);
        let kv_repeat = n_heads / n_kv;

        for time in 0..x.time {
            let global_time = past + time;
            for head in 0..n_heads {
                let kv_head = head / kv_repeat;
                let mut scores = vec![0.0_f32; global_time + 1];
                for (key_time, score) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0_f32;
                    for dim in 0..head_dim {
                        dot += q.get(time, head * head_dim + dim)
                            * k_cache.get(key_time, kv_head * head_dim + dim);
                    }
                    *score = dot * scale;
                }
                softmax_in_place(&mut scores);
                for dim in 0..head_dim {
                    let mut acc = 0.0_f32;
                    for (key_time, score) in scores.iter().copied().enumerate() {
                        acc += score * v_cache.get(key_time, kv_head * head_dim + dim);
                    }
                    out.set(time, head * head_dim + dim, acc);
                }
            }
        }
        self.linear(&out, &format!("{prefix}.o_proj"))
    }

    fn convnext_block(&self, x: &Nlc, prefix: &str, dim: usize) -> Result<Nlc> {
        let residual = x.clone();
        let h = self.causal_conv1d(
            x,
            &format!("{prefix}.dwconv.conv.weight"),
            &format!("{prefix}.dwconv.conv.bias"),
            1,
            dim,
        )?;
        let h = self.layer_norm_nlc(
            &h,
            &format!("{prefix}.norm.weight"),
            &format!("{prefix}.norm.bias"),
            1.0e-6,
        )?;
        let h = self
            .linear(&h, &format!("{prefix}.pwconv1"))?
            .map(gelu_scalar);
        let h = self.linear(&h, &format!("{prefix}.pwconv2"))?;
        let h = self.mul_channel(&h, &format!("{prefix}.gamma"))?;
        residual.add(&h)
    }

    fn convnext_block_stream(
        &self,
        state: &mut CpuConvStreamState,
        x: &Nlc,
        prefix: &str,
        dim: usize,
    ) -> Result<Nlc> {
        let residual = x.clone();
        let h = self.causal_conv1d_stream(
            state,
            x,
            &format!("{prefix}.dwconv.conv.weight"),
            &format!("{prefix}.dwconv.conv.bias"),
            1,
            dim,
        )?;
        let h = self.layer_norm_nlc(
            &h,
            &format!("{prefix}.norm.weight"),
            &format!("{prefix}.norm.bias"),
            1.0e-6,
        )?;
        let h = self
            .linear(&h, &format!("{prefix}.pwconv1"))?
            .map(gelu_scalar);
        let h = self.linear(&h, &format!("{prefix}.pwconv2"))?;
        let h = self.mul_channel(&h, &format!("{prefix}.gamma"))?;
        residual.add(&h)
    }

    fn decoder_residual_unit(&self, x: &Nlc, prefix: &str, dilation: usize) -> Result<Nlc> {
        let residual = x.clone();
        let h = self.snake_beta(
            x,
            &format!("{prefix}.act1.alpha"),
            &format!("{prefix}.act1.beta"),
        )?;
        let h = self.causal_conv1d(
            &h,
            &format!("{prefix}.conv1.conv.weight"),
            &format!("{prefix}.conv1.conv.bias"),
            dilation,
            1,
        )?;
        let h = self.snake_beta(
            &h,
            &format!("{prefix}.act2.alpha"),
            &format!("{prefix}.act2.beta"),
        )?;
        let h = self.conv1d_nopad(
            &h,
            &format!("{prefix}.conv2.conv.weight"),
            &format!("{prefix}.conv2.conv.bias"),
            1,
        )?;
        residual.add(&h)
    }

    fn linear(&self, x: &Nlc, prefix: &str) -> Result<Nlc> {
        let weight = self.weight(&format!("{prefix}.weight"))?;
        let (out_dim, in_dim) = matrix_shape(weight)?;
        if x.channels != in_dim {
            return Err(InferError::Dimension(format!(
                "linear {prefix} expected in={in_dim}, got {}",
                x.channels
            )));
        }
        let bias = match self.opt(&format!("{prefix}.bias"))? {
            Some(b) => Some(channel_slice(b)?),
            None => None,
        };
        let wdata = weight.data();
        let xdata = &x.data;
        let mut out = vec![0.0_f32; x.time * out_dim];
        out.par_chunks_mut(out_dim)
            .enumerate()
            .for_each(|(time, out_row)| {
                let row = &xdata[time * in_dim..time * in_dim + in_dim];
                for out_ch in 0..out_dim {
                    let w = &wdata[out_ch * in_dim..out_ch * in_dim + in_dim];
                    let mut acc = dot(row, w);
                    if let Some(b) = bias {
                        acc += b[out_ch];
                    }
                    out_row[out_ch] = acc;
                }
            });
        Nlc::new(x.time, out_dim, out)
    }

    fn conv1x1(&self, x: &Nlc, weight_key: &str) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        match weight.shape() {
            [out_dim, in_dim, 1] => {
                if *in_dim != x.channels {
                    return Err(InferError::Dimension(format!(
                        "conv1x1 {weight_key} expected in={in_dim}, got {}",
                        x.channels
                    )));
                }
                let out_dim = *out_dim;
                let in_dim = *in_dim;
                let wdata = weight.data();
                let xdata = &x.data;
                let mut out = vec![0.0_f32; x.time * out_dim];
                out.par_chunks_mut(out_dim)
                    .enumerate()
                    .for_each(|(time, out_row)| {
                        let row = &xdata[time * in_dim..time * in_dim + in_dim];
                        for (out_ch, slot) in out_row.iter_mut().enumerate() {
                            let start = out_ch * in_dim;
                            *slot = dot(row, &wdata[start..start + in_dim]);
                        }
                    });
                Nlc::new(x.time, out_dim, out)
            }
            shape => Err(InferError::Dimension(format!(
                "conv1x1 {weight_key} expected [out,in,1], got {shape:?}"
            ))),
        }
    }

    fn causal_conv1d(
        &self,
        x: &Nlc,
        weight_key: &str,
        bias_key: &str,
        dilation: usize,
        groups: usize,
    ) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        let [out_dim, in_per_group, kernel] = conv_weight_shape(weight, weight_key)?;
        if groups == 0 || x.channels != in_per_group * groups || out_dim % groups != 0 {
            return Err(InferError::Dimension(format!(
                "conv {weight_key} incompatible with x_channels={} groups={groups} weight={:?}",
                x.channels,
                weight.shape()
            )));
        }
        let bias = match self.opt(bias_key)? {
            Some(b) => Some(channel_slice(b)?),
            None => None,
        };
        let pad = (kernel - 1) * dilation;
        let out_per_group = out_dim / groups;
        let wdata = weight.data();
        // `[out, in, k]` weight rearranged to `[out, k, in]`: the inner reduction
        // (over `in_ch`) then reads contiguous slices instead of a strided access of
        // step `kernel`. Pure rearrangement → byte-identical.
        let mut wkc = vec![0.0_f32; out_dim * in_per_group * kernel];
        wkc.par_chunks_mut(kernel * in_per_group)
            .enumerate()
            .for_each(|(out_ch, seg)| {
                for kk in 0..kernel {
                    let dst = &mut seg[kk * in_per_group..kk * in_per_group + in_per_group];
                    for (in_ch, slot) in dst.iter_mut().enumerate() {
                        *slot = wdata[(out_ch * in_per_group + in_ch) * kernel + kk];
                    }
                }
            });
        let xdata = &x.data;
        let chans = x.channels;
        let x_time = x.time;
        let mut out = vec![0.0_f32; x.time * out_dim];
        // Each output row (instant `time`) only reads rows of the
        // input, read-only → parallelizable without changing the accumulation
        // order (byte-identical to the scalar version).
        out.par_chunks_mut(out_dim)
            .enumerate()
            .for_each(|(time, out_row)| {
                for out_ch in 0..out_dim {
                    let group = out_ch / out_per_group;
                    let in_start = group * in_per_group;
                    let mut acc = bias.map_or(0.0, |b| b[out_ch]);
                    for k in 0..kernel {
                        let Some(src_time) = conv_source_time(time, k, pad, dilation) else {
                            continue;
                        };
                        if src_time >= x_time {
                            continue;
                        }
                        let xrow = &xdata[src_time * chans + in_start..];
                        let wseg = &wkc[(out_ch * kernel + k) * in_per_group..][..in_per_group];
                        for in_ch in 0..in_per_group {
                            acc += xrow[in_ch] * wseg[in_ch];
                        }
                    }
                    out_row[out_ch] = acc;
                }
            });
        Nlc::new(x.time, out_dim, out)
    }

    fn causal_conv1d_stream(
        &self,
        state: &mut CpuConvStreamState,
        x: &Nlc,
        weight_key: &str,
        bias_key: &str,
        dilation: usize,
        groups: usize,
    ) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        let [_, _, kernel] = conv_weight_shape(weight, weight_key)?;
        let keep_rows = (kernel - 1).checked_mul(dilation).ok_or_else(|| {
            InferError::Dimension(format!("streaming conv context overflows {weight_key}"))
        })?;
        let context_time = state.context.as_ref().map_or(0, |context| context.time);
        let local = append_optional_nlc(state.context.as_ref(), x)?;
        let out = self.causal_conv1d(&local, weight_key, bias_key, dilation, groups)?;
        let suffix = out.slice_rows(context_time, x.time)?;
        state.context = tail_nlc(&local, keep_rows)?;
        Ok(suffix)
    }

    fn conv1d_nopad(
        &self,
        x: &Nlc,
        weight_key: &str,
        bias_key: &str,
        groups: usize,
    ) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        let [out_dim, in_per_group, kernel] = conv_weight_shape(weight, weight_key)?;
        if kernel > x.time {
            return Err(InferError::Dimension(format!(
                "valid conv {weight_key} kernel={kernel} > time={}",
                x.time
            )));
        }
        let out_time = x.time - kernel + 1;
        let bias = match self.opt(bias_key)? {
            Some(b) => Some(channel_slice(b)?),
            None => None,
        };
        let out_per_group = out_dim / groups;
        let wdata = weight.data();
        // See `causal_conv1d`: `[out, in, k]` → `[out, k, in]` for
        // contiguous reads in the reduction (byte-identical).
        let mut wkc = vec![0.0_f32; out_dim * in_per_group * kernel];
        wkc.par_chunks_mut(kernel * in_per_group)
            .enumerate()
            .for_each(|(out_ch, seg)| {
                for kk in 0..kernel {
                    let dst = &mut seg[kk * in_per_group..kk * in_per_group + in_per_group];
                    for (in_ch, slot) in dst.iter_mut().enumerate() {
                        *slot = wdata[(out_ch * in_per_group + in_ch) * kernel + kk];
                    }
                }
            });
        let xdata = &x.data;
        let chans = x.channels;
        let mut out = vec![0.0_f32; out_time * out_dim];
        out.par_chunks_mut(out_dim)
            .enumerate()
            .for_each(|(time, out_row)| {
                for out_ch in 0..out_dim {
                    let group = out_ch / out_per_group;
                    let in_start = group * in_per_group;
                    let mut acc = bias.map_or(0.0, |b| b[out_ch]);
                    for k in 0..kernel {
                        let xrow = &xdata[(time + k) * chans + in_start..];
                        let wseg = &wkc[(out_ch * kernel + k) * in_per_group..][..in_per_group];
                        for in_ch in 0..in_per_group {
                            acc += xrow[in_ch] * wseg[in_ch];
                        }
                    }
                    out_row[out_ch] = acc;
                }
            });
        Nlc::new(out_time, out_dim, out)
    }

    fn causal_transpose1d(
        &self,
        x: &Nlc,
        weight_key: &str,
        bias_key: &str,
        stride: usize,
    ) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        let [in_dim, out_dim, kernel] = conv_weight_shape(weight, weight_key)?;
        if x.channels != in_dim || stride == 0 {
            return Err(InferError::Dimension(format!(
                "conv transpose {weight_key} expected in={in_dim}, stride={stride}, got {}",
                x.channels
            )));
        }
        let raw_time = (x.time - 1) * stride + kernel;
        let trim = kernel - stride;
        let out_time = raw_time.checked_sub(trim).ok_or_else(|| {
            InferError::Dimension(format!("invalid conv transpose trim {weight_key}"))
        })?;
        let bias = match self.opt(bias_key)? {
            Some(b) => Some(channel_slice(b)?),
            None => None,
        };
        let wdata = weight.data();
        // The transposed weight is stored `[in, out, k]`. The gather loop reduces
        // over `in_ch`: we rearrange it once into `[out, k, in]` so that this
        // reduction reads contiguous slices (otherwise each `in_ch` step jumps
        // `out_dim*kernel` elements → one cache line wasted per element).
        // Pure rearrangement (same values) → byte-identical.
        let mut wkc = vec![0.0_f32; in_dim * out_dim * kernel];
        wkc.par_chunks_mut(kernel * in_dim)
            .enumerate()
            .for_each(|(out_ch, seg)| {
                for kk in 0..kernel {
                    let dst = &mut seg[kk * in_dim..kk * in_dim + in_dim];
                    for (in_ch, slot) in dst.iter_mut().enumerate() {
                        *slot = wdata[(in_ch * out_dim + out_ch) * kernel + kk];
                    }
                }
            });
        let xdata = &x.data;
        let x_time = x.time;
        // Gather reformulation: the scalar version scattered each
        // input into several outputs (overlapping writes → not
        // parallelizable). Here each output row `p` gathers its
        // contributions from the input instants `t` such that `t*stride + k = p`,
        // visited in the SAME order (t ascending, in_ch ascending) as the
        // scatter, then adds the bias last → byte-identical.
        let mut out = vec![0.0_f32; out_time * out_dim];
        out.par_chunks_mut(out_dim)
            .enumerate()
            .for_each(|(p, out_row)| {
                let t_max = (p / stride).min(x_time - 1);
                let t_min = if p >= kernel {
                    (p - kernel) / stride + 1
                } else {
                    0
                };
                for out_ch in 0..out_dim {
                    let mut acc = 0.0_f32;
                    let mut t = t_min;
                    while t <= t_max {
                        let k = p - t * stride;
                        let xrow = &xdata[t * in_dim..t * in_dim + in_dim];
                        let wseg = &wkc[(out_ch * kernel + k) * in_dim..][..in_dim];
                        for in_ch in 0..in_dim {
                            acc += xrow[in_ch] * wseg[in_ch];
                        }
                        t += 1;
                    }
                    if let Some(b) = bias {
                        acc += b[out_ch];
                    }
                    out_row[out_ch] = acc;
                }
            });
        Nlc::new(out_time, out_dim, out)
    }

    fn causal_transpose1d_stream(
        &self,
        state: &mut CpuConvStreamState,
        x: &Nlc,
        weight_key: &str,
        bias_key: &str,
        stride: usize,
    ) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        let [_, _, kernel] = conv_weight_shape(weight, weight_key)?;
        let keep_rows = kernel.saturating_sub(1);
        let context_time = state.context.as_ref().map_or(0, |context| context.time);
        let local = append_optional_nlc(state.context.as_ref(), x)?;
        let out = self.causal_transpose1d(&local, weight_key, bias_key, stride)?;
        let start = context_time.checked_mul(stride).ok_or_else(|| {
            InferError::Dimension(format!("streaming transpose offset overflows {weight_key}"))
        })?;
        let len = x.time.checked_mul(stride).ok_or_else(|| {
            InferError::Dimension(format!("streaming transpose size overflows {weight_key}"))
        })?;
        let suffix = out.slice_rows(start, len)?;
        state.context = tail_nlc(&local, keep_rows)?;
        Ok(suffix)
    }

    fn snake_beta(&self, x: &Nlc, alpha_key: &str, beta_key: &str) -> Result<Nlc> {
        let alpha = self.weight(alpha_key)?;
        let beta = self.weight(beta_key)?;
        let alpha_s = channel_slice(alpha)?;
        let beta_s = channel_slice(beta)?;
        let chans = x.channels;
        if alpha_s.len() < chans || beta_s.len() < chans {
            return Err(InferError::Dimension(format!(
                "snake_beta channels={chans} alpha={} beta={}",
                alpha_s.len(),
                beta_s.len()
            )));
        }
        // `exp(alpha[ch])` and `exp(beta[ch])` depend only on the channel:
        // precomputed once (the scalar version recomputed them at every
        // instant). Identical values → byte-identical.
        let a_exp: Vec<f32> = (0..chans).map(|ch| alpha_s[ch].exp()).collect();
        let b_exp: Vec<f32> = (0..chans).map(|ch| beta_s[ch].exp()).collect();
        let xdata = &x.data;
        let mut out = vec![0.0_f32; x.data.len()];
        out.par_chunks_mut(chans)
            .enumerate()
            .for_each(|(time, out_row)| {
                let xrow = &xdata[time * chans..time * chans + chans];
                for ch in 0..chans {
                    let value = xrow[ch];
                    out_row[ch] = value + (value * a_exp[ch]).sin().powi(2) / (b_exp[ch] + 1.0e-9);
                }
            });
        Nlc::new(x.time, chans, out)
    }

    fn rms_norm_nlc(&self, x: &Nlc, weight_key: &str, eps: f32) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        let tensor = Tensor::from_vec(vec![x.time, x.channels], x.data.clone())?;
        let out = rms_norm(&tensor, weight, eps)?;
        Nlc::new(x.time, x.channels, out.into_data())
    }

    fn layer_norm_nlc(&self, x: &Nlc, weight_key: &str, bias_key: &str, eps: f32) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        let bias = self.weight(bias_key)?;
        let mut out = vec![0.0_f32; x.data.len()];
        for time in 0..x.time {
            let row = x.row(time);
            let mean = row.iter().sum::<f32>() / x.channels as f32;
            let var = row
                .iter()
                .map(|value| {
                    let centered = value - mean;
                    centered * centered
                })
                .sum::<f32>()
                / x.channels as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for ch in 0..x.channels {
                out[time * x.channels + ch] =
                    (row[ch] - mean) * inv * channel_value(weight, ch)? + channel_value(bias, ch)?;
            }
        }
        Nlc::new(x.time, x.channels, out)
    }

    fn mul_channel(&self, x: &Nlc, weight_key: &str) -> Result<Nlc> {
        let weight = self.weight(weight_key)?;
        let mut out = x.clone();
        for time in 0..x.time {
            for ch in 0..x.channels {
                out.set(time, ch, x.get(time, ch) * channel_value(weight, ch)?);
            }
        }
        Ok(out)
    }

    fn weight(&self, key: &str) -> Result<&Tensor> {
        self.weights
            .get(key)?
            .ok_or_else(|| InferError::MissingWeight(key.to_string()))
    }

    fn opt(&self, key: &str) -> Result<Option<&Tensor>> {
        self.weights.get(key)
    }
}

/// Decoded PCM + time per sub-step `(label, duration)` (output of the codec profiler).
#[cfg(test)]
type ProfiledDecode = (Vec<f32>, Vec<(&'static str, std::time::Duration)>);

#[cfg(test)]
impl TtsCodec {
    /// Decodes like [`Self::decode_codes`] but times each sub-step.
    ///
    /// Profiling tool (STEP 1 of the codec perf work): the body follows
    /// exactly `decode_codes` so that the measured times reflect the
    /// production path. Test-only (`#[cfg(test)]`).
    pub(crate) fn decode_codes_profiled(&self, generated: &[Vec<i32>]) -> Result<ProfiledDecode> {
        use std::time::Instant;
        let mut timings: Vec<(&'static str, std::time::Duration)> = Vec::new();
        if generated.is_empty() {
            return Ok((Vec::new(), timings));
        }
        macro_rules! timed {
            ($label:expr, $body:expr) => {{
                let start = Instant::now();
                let value = $body;
                timings.push(($label, start.elapsed()));
                value
            }};
        }

        let mut hidden = timed!("rvq_decode", self.rvq_decode(generated))?;
        hidden = timed!(
            "pre_conv",
            self.causal_conv1d(
                &hidden,
                "decoder.pre_conv.conv.weight",
                "decoder.pre_conv.conv.bias",
                1,
                1,
            )
        )?;
        hidden = timed!("pre_transformer", self.pre_transformer(&hidden))?;

        for (idx, factor) in self.cfg.upsampling_ratios.iter().copied().enumerate() {
            hidden = timed!(
                "upsample.transpose",
                self.causal_transpose1d(
                    &hidden,
                    &format!("decoder.upsample.{idx}.0.conv.weight"),
                    &format!("decoder.upsample.{idx}.0.conv.bias"),
                    usize_from_i32(factor, "upsampling ratio")?,
                )
            )?;
            hidden = timed!(
                "upsample.convnext",
                self.convnext_block(
                    &hidden,
                    &format!("decoder.upsample.{idx}.1"),
                    usize_from_i32(self.cfg.latent_dim, "latent_dim")?,
                )
            )?;
        }

        let mut wav = timed!(
            "decoder.0",
            self.causal_conv1d(
                &hidden,
                "decoder.decoder.0.conv.weight",
                "decoder.decoder.0.conv.bias",
                1,
                1,
            )
        )?;
        for (idx, rate) in self.cfg.upsample_rates.iter().copied().enumerate() {
            let block = idx + 1;
            wav = timed!(
                "blk_snake0",
                self.snake_beta(
                    &wav,
                    &format!("decoder.decoder.{block}.block.0.alpha"),
                    &format!("decoder.decoder.{block}.block.0.beta"),
                )
            )?;
            wav = timed!(
                "blk_transpose",
                self.causal_transpose1d(
                    &wav,
                    &format!("decoder.decoder.{block}.block.1.conv.weight"),
                    &format!("decoder.decoder.{block}.block.1.conv.bias"),
                    usize_from_i32(rate, "upsample rate")?,
                )
            )?;
            for (slot, dilation) in [(2_usize, 1_usize), (3, 3), (4, 9)] {
                // Decomposition of the residual unit (same calls as
                // decoder_residual_unit) to attribute the inner cost.
                let prefix = format!("decoder.decoder.{block}.block.{slot}");
                let residual = wav.clone();
                let h = timed!(
                    "ru_snake",
                    self.snake_beta(
                        &wav,
                        &format!("{prefix}.act1.alpha"),
                        &format!("{prefix}.act1.beta")
                    )
                )?;
                let h = timed!(
                    "ru_conv1",
                    self.causal_conv1d(
                        &h,
                        &format!("{prefix}.conv1.conv.weight"),
                        &format!("{prefix}.conv1.conv.bias"),
                        dilation,
                        1,
                    )
                )?;
                let h = timed!(
                    "ru_snake",
                    self.snake_beta(
                        &h,
                        &format!("{prefix}.act2.alpha"),
                        &format!("{prefix}.act2.beta")
                    )
                )?;
                let h = timed!(
                    "ru_conv2",
                    self.conv1d_nopad(
                        &h,
                        &format!("{prefix}.conv2.conv.weight"),
                        &format!("{prefix}.conv2.conv.bias"),
                        1
                    )
                )?;
                wav = residual.add(&h)?;
            }
        }
        wav = timed!(
            "tail_snake",
            self.snake_beta(&wav, "decoder.decoder.5.alpha", "decoder.decoder.5.beta")
        )?;
        wav = timed!(
            "tail_conv",
            self.causal_conv1d(
                &wav,
                "decoder.decoder.6.conv.weight",
                "decoder.decoder.6.conv.bias",
                1,
                1,
            )
        )?;
        if wav.channels != 1 {
            return Err(InferError::Dimension(format!(
                "codec wav expected mono, got {} channels",
                wav.channels
            )));
        }
        let pcm = wav.data.into_iter().map(|s| s.clamp(-1.0, 1.0)).collect();
        Ok((pcm, timings))
    }
}

impl Nlc {
    fn new(time: usize, channels: usize, data: Vec<f32>) -> Result<Self> {
        if time
            .checked_mul(channels)
            .ok_or_else(|| InferError::Shape("NLC too large".to_string()))?
            != data.len()
        {
            return Err(InferError::Shape(format!(
                "NLC [{time},{channels}] incompatible with {} values",
                data.len()
            )));
        }
        Ok(Self {
            time,
            channels,
            data,
        })
    }

    fn zeros(time: usize, channels: usize) -> Self {
        Self {
            time,
            channels,
            data: vec![0.0; time * channels],
        }
    }

    fn row(&self, time: usize) -> &[f32] {
        let start = time * self.channels;
        &self.data[start..start + self.channels]
    }

    fn slice_rows(&self, start: usize, len: usize) -> Result<Self> {
        let end = start
            .checked_add(len)
            .ok_or_else(|| InferError::Shape("NLC slice overflows".to_string()))?;
        if end > self.time {
            return Err(InferError::Dimension(format!(
                "NLC slice [{start}..{end}] outside time {}",
                self.time
            )));
        }
        let data_start = start
            .checked_mul(self.channels)
            .ok_or_else(|| InferError::Shape("NLC slice offset overflows".to_string()))?;
        let data_end = end
            .checked_mul(self.channels)
            .ok_or_else(|| InferError::Shape("NLC slice end overflows".to_string()))?;
        Self::new(len, self.channels, self.data[data_start..data_end].to_vec())
    }

    fn get(&self, time: usize, channel: usize) -> f32 {
        self.data[time * self.channels + channel]
    }

    fn set(&mut self, time: usize, channel: usize, value: f32) {
        self.data[time * self.channels + channel] = value;
    }

    fn add(&self, rhs: &Self) -> Result<Self> {
        if self.time != rhs.time || self.channels != rhs.channels {
            return Err(InferError::Dimension(format!(
                "NLC add left=[{},{}] right=[{},{}]",
                self.time, self.channels, rhs.time, rhs.channels
            )));
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(left, right)| left + right)
            .collect();
        Self::new(self.time, self.channels, data)
    }

    fn mul(&self, rhs: &Self) -> Result<Self> {
        if self.time != rhs.time || self.channels != rhs.channels {
            return Err(InferError::Dimension(format!(
                "NLC mul left=[{},{}] right=[{},{}]",
                self.time, self.channels, rhs.time, rhs.channels
            )));
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(left, right)| left * right)
            .collect();
        Self::new(self.time, self.channels, data)
    }

    fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Self {
            time: self.time,
            channels: self.channels,
            data: self.data.iter().copied().map(f).collect(),
        }
    }

    /// Accumulates a dequantized RVQ code into frame `time` (`frame += code`).
    ///
    /// Reconstruction by summing the residual stages of the RVQ decoder: each
    /// stage `q` adds its code, and the sum over `0..n_q` approximates the input.
    fn add_row_in_place(&mut self, time: usize, row: &[f32]) -> Result<()> {
        if row.len() != self.channels {
            return Err(InferError::Dimension(format!(
                "row len={} incompatible with channels={}",
                row.len(),
                self.channels
            )));
        }
        let start = time * self.channels;
        for (idx, value) in row.iter().copied().enumerate() {
            self.data[start + idx] += value;
        }
        Ok(())
    }
}

fn append_optional_nlc(left: Option<&Nlc>, right: &Nlc) -> Result<Nlc> {
    let Some(left) = left else {
        return Ok(right.clone());
    };
    append_nlc(left, right)
}

fn append_nlc(left: &Nlc, right: &Nlc) -> Result<Nlc> {
    if left.channels != right.channels {
        return Err(InferError::Dimension(format!(
            "NLC append channels left={} right={}",
            left.channels, right.channels
        )));
    }
    let rows = left
        .time
        .checked_add(right.time)
        .ok_or_else(|| InferError::Shape("NLC append time overflows".to_string()))?;
    let mut data = Vec::with_capacity(rows * left.channels);
    data.extend_from_slice(&left.data);
    data.extend_from_slice(&right.data);
    Nlc::new(rows, left.channels, data)
}

fn tail_nlc(tensor: &Nlc, keep_rows: usize) -> Result<Option<Nlc>> {
    if keep_rows == 0 || tensor.time == 0 {
        return Ok(None);
    }
    let keep = keep_rows.min(tensor.time);
    tensor.slice_rows(tensor.time - keep, keep).map(Some)
}

fn codebook_embed(usage: &Tensor, sum: &Tensor) -> Result<Tensor> {
    let rows = match usage.shape() {
        [n] => *n,
        shape => {
            return Err(InferError::Dimension(format!(
                "cluster_usage expected [N], got {shape:?}"
            )));
        }
    };
    let (sum_rows, cols) = matrix_shape(sum)?;
    if rows != sum_rows {
        return Err(InferError::Dimension(format!(
            "cluster_usage rows={rows} incompatible with embedding_sum rows={sum_rows}"
        )));
    }
    let mut out = vec![0.0_f32; rows * cols];
    for row in 0..rows {
        let denom = usage.data()[row].max(1.0e-5);
        for col in 0..cols {
            out[row * cols + col] = sum.data()[row * cols + col] / denom;
        }
    }
    Tensor::from_vec(vec![rows, cols], out)
}

/// Dequantizes an RVQ code: returns the codebook row pointed to by
/// the generated code index (the code is an index, not a value).
///
/// # Errors
///
/// Returns an error if `row` is negative or outside the codebook bounds.
fn row_i32(tensor: &Tensor, row: i32) -> Result<&[f32]> {
    let row = usize_from_i32(row, "codebook id")?;
    tensor.row_slice(row)
}

fn matrix_shape(tensor: &Tensor) -> Result<(usize, usize)> {
    tensor.as_matrix()
}

fn conv_weight_shape(weight: &Tensor, name: &str) -> Result<[usize; 3]> {
    match weight.shape() {
        [a, b, c] => Ok([*a, *b, *c]),
        shape => Err(InferError::Dimension(format!(
            "conv weight {name} expected rank 3, got {shape:?}"
        ))),
    }
}

fn conv_source_time(time: usize, kernel_idx: usize, pad: usize, dilation: usize) -> Option<usize> {
    let offset = kernel_idx.checked_mul(dilation)?;
    (time + offset).checked_sub(pad)
}

fn channel_value(tensor: &Tensor, idx: usize) -> Result<f32> {
    match tensor.shape() {
        [n] if idx < *n => Ok(tensor.data()[idx]),
        [1, n] if idx < *n => Ok(tensor.data()[idx]),
        shape => Err(InferError::Dimension(format!(
            "channel parameter idx={idx} incompatible with shape={shape:?}"
        ))),
    }
}

/// Returns a per-channel parameter `[n]` or `[1, n]` as a contiguous slice.
///
/// Gives access to biases/scales in parallel loops without redoing
/// the `match` of [`channel_value`] per element.
///
/// # Errors
///
/// Returns an error if the shape is neither `[n]` nor `[1, n]`.
fn channel_slice(tensor: &Tensor) -> Result<&[f32]> {
    match tensor.shape() {
        [n] | [1, n] => Ok(&tensor.data()[..*n]),
        shape => Err(InferError::Dimension(format!(
            "channel parameter incompatible with shape={shape:?}"
        ))),
    }
}

fn rope_heads(x: &Nlc, heads: usize, head_dim: usize, base: f32) -> Result<Nlc> {
    rope_heads_at(x, heads, head_dim, base, 0)
}

fn rope_heads_at(
    x: &Nlc,
    heads: usize,
    head_dim: usize,
    base: f32,
    position_offset: usize,
) -> Result<Nlc> {
    if x.channels != heads * head_dim {
        return Err(InferError::Dimension(format!(
            "codec RoPE channels={} expected {}",
            x.channels,
            heads * head_dim
        )));
    }
    let mut out = x.clone();
    let pairs = head_dim / 2;
    for time in 0..x.time {
        for pair in 0..pairs {
            let position = position_offset + time;
            let angle = position as f32 / base.powf((2 * pair) as f32 / head_dim as f32);
            let cos = angle.cos();
            let sin = angle.sin();
            for head in 0..heads {
                let start = head * head_dim;
                let left_idx = start + pair;
                let right_idx = start + pairs + pair;
                let left = x.get(time, left_idx);
                let right = x.get(time, right_idx);
                out.set(time, left_idx, left * cos - right * sin);
                out.set(time, right_idx, left * sin + right * cos);
            }
        }
    }
    Ok(out)
}

fn softmax_in_place(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    if sum > 0.0 {
        for value in values.iter_mut() {
            *value /= sum;
        }
    }
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| left * right)
        .sum()
}

fn usize_from_i32(value: i32, what: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| InferError::Config(format!("{what} is negative: {value}")))
}

fn silu_scalar(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn gelu_scalar(value: f32) -> f32 {
    0.5 * value * (1.0 + erf_approx(value * std::f32::consts::FRAC_1_SQRT_2))
}

fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * (-x * x).exp();
    sign * y
}

#[cfg(test)]
mod tests;
