//! Causal decoder, KV cache and CPU/GPU orchestration of the model.

#[cfg(gpu_metal)]
use crate::decode_resident::{
    install_pipeline_scratch_slot, DecodeResidentState, FullAttentionMetalState,
    FullAttnDenseLayerWeights, FullAttnLayerDims, FullAttnLayerWeights, FullAttnRoutedLayerWeights,
    GemmaParallelMoeTailWeights, GpuElement, GpuSectionTimer, GpuTensor,
    LinearAttnDenseLayerWeights, LinearAttnLayerWeights, ScratchLease,
};
use crate::linear_attention::{
    LinearAttention, LinearAttentionCache, LinearAttentionConfig, LinearAttentionWeights,
};
#[cfg(gpu_metal)]
use crate::metal_backend::{
    LinearAttentionMetalState, LinearAttentionStepSpec, LinearAttnResidentDims,
    MetalEmbeddingWeightBuffers, MetalLinearAttnResidentDenseWeights, MetalLinearWeightBuffers,
    MetalMoeRoutedWeights, MetalMoeSharedWeights,
};
use crate::runtime_flags::qwen_embed_bf16_enabled;
#[cfg(gpu_metal)]
use crate::runtime_flags::trace_gpu_alloc_enabled;
use crate::{
    embed_weight_tokens, load_f32_tensors, process_purge_registry, rms_norm,
    sample_token_top_k_top_p, softmax, DeterministicSampler, EmbeddingWeight, FeedForward,
    ForwardRuntime, GatedMlp, InferError, Linear, LinearWeight, MemoryGuard, ModelConfig,
    PurgeOutcome, Result, Tensor,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

mod attention;
mod attention_cache;
mod attention_ops;
mod kv_rows;
pub(crate) mod layer_plan;
use layer_plan::{FullPlan, LayerPlan, MixerPlan, ModelPlan};
mod state_snapshot;
pub use state_snapshot::persistent::{
    configure_prefix_disk_cache, configure_serve_prefix_disk_cache,
    enabled as persistent_prefix_enabled, flush_prefix_disk_cache, PrefixDiskSession,
};
pub(crate) use state_snapshot::{ReadSource, SnapshotSources};
#[cfg(feature = "tts")]
mod tts_prefill;
mod vision;
#[cfg(test)]
pub(crate) use attention_ops::{
    attention_probs_in_place, gemma_global_attention_prefill_oracle, GemmaGlobalAttentionOracleSpec,
};
mod duo;
pub(crate) mod flags;
mod generation;
#[cfg(any(test, gpu_metal))]
pub(crate) use generation::longest_prefix_index;
mod lightbatch;
mod loading;
mod logprobs;
mod lookup;
pub(crate) mod suffix;
pub use logprobs::{token_logprob, TokenLogprob};
pub(crate) use suffix::SuffixParams;
mod mtp;
mod mtp_adaptive;
mod mtp_history;
mod multi;
mod resident;
#[cfg(gpu_metal)]
#[cfg(feature = "tts")]
pub(crate) use resident::tts_codebooks::TtsCodebookWeights;

use self::flags::*;
pub(in crate::decoder) use self::loading::*;

/// Forces the full resident decode on the process's linear layers.
pub fn force_resident_full_linear_decode() {
    flags::force_resident_full_linear_decode();
}

#[cfg(test)]
mod flint_oracle_tests;

/// Counts the steps encoded by the full resident decode (flint tests).
#[cfg(all(test, gpu_metal))]
pub(crate) fn resident_decode_steps_for_test() -> usize {
    resident::RESIDENT_DECODE_STEPS.with(std::cell::Cell::get)
}
#[cfg(all(test, gpu_metal, feature = "devtools"))]
mod gemma_ops;
#[cfg(test)]
mod layer_plan_tests;
#[cfg(all(test, gpu_metal, feature = "devtools"))]
mod mtp_moe_oracles;
#[cfg(all(test, gpu_metal, feature = "devtools"))]
mod prefix_align_tests;
#[cfg(all(test, gpu_metal, feature = "devtools"))]
mod qwen35_oracles;
#[cfg(all(test, gpu_metal, feature = "devtools"))]
mod qwen_ops;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// Selects how the rotated dimensions are paired by RoPE.
///
/// NOTE: The engine convention is `Halves` ("rotate-half", mlx's
/// `traditional=false`): it is the one used by the Qwen, Llama,
/// Mistral and Gemma checkpoints. The engine used to apply `Interleaved`,
/// which diverged from mlx_lm on every model. `Interleaved` is kept
/// as a test reference and a diagnostic lever; the resident Metal kernels
/// implement ONLY `Halves` (gated upstream).
pub enum RopeStyle {
    /// Rotates the halves `(i, i+d/2)` ("rotate-half", engine convention).
    #[default]
    Halves,
    /// Rotates adjacent pairs `(2i, 2i+1)` (legacy, tests/diagnostics).
    Interleaved,
}

/// `(in_dim, out_dim)` shape of the full-attention k/v of a dense Qwen with hidden
/// 5120 and 4 K/V heads of 256 (Qwen3.8 27B), the only Qwen shape validated below
/// the NA u4 GEMM floor by its oracles (f64 reference, real greedy).
#[cfg(gpu_metal)]
const QWEN_27B_KV_SHAPE: (usize, usize) = (5120, 1024);

/// Does the target model open its full-attention k/v to the NA u4 bf16x3 GEMM?
/// Yes for a dense Qwen (no experts, no sinks, not Gemma 4) whose
/// full layers all have k weights (`kv_shapes`, weights `[out, in]`) of
/// shape [`QWEN_27B_KV_SHAPE`]. The Qwen MoEs (30B, Qwen3-Next) have
/// shared experts below the floor, unvalidated, and stay excluded like
/// flint and Gemma. Only the k/v weights of these layers are opened, not the
/// shape: the DFlash drafter and the MTP head keep qmv.
#[cfg(gpu_metal)]
fn qwen_kv_nax_x3_shape(
    config: &CausalDecoderConfig,
    kv_shapes: &[&[usize]],
) -> Option<(usize, usize)> {
    let dense_qwen = config.is_qwen
        && config.num_experts.unwrap_or(0) == 0
        && !config.attention_sinks
        && !config.is_gemma4;
    let validated = |shape: &&[usize]| matches!(shape, [out_dim, in_dim] if (*in_dim, *out_dim) == QWEN_27B_KV_SHAPE);
    (dense_qwen && !kv_shapes.is_empty() && kv_shapes.iter().all(validated))
        .then_some(QWEN_27B_KV_SHAPE)
}

/// Origin of an MTP head, which fixes the convention of its norms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MtpHeadSource {
    /// Separate sidecar file: norms as stored (heuristic).
    Sidecar,
    /// Model shard: same norm convention as the trunk.
    Embedded,
}

impl MtpHeadSource {
    /// Origin detected by `ModelAssets` (model shard or sidecar).
    fn of(weights: &crate::MtpWeightsInfo) -> Self {
        if weights.embedded {
            Self::Embedded
        } else {
            Self::Sidecar
        }
    }
}

#[derive(Clone, Debug)]
/// Describes the dimensions and options of a causal decoder.
pub struct CausalDecoderConfig {
    /// Sets the epsilon of the RMS norms.
    pub rms_eps: f32,
    /// Sets the optional RoPE base.
    pub rope_theta: Option<f32>,
    /// Bounds the opportunistic growth of the K/V, without shrinking the requested reserve.
    pub max_position_embeddings: Option<usize>,
    /// Sets the number of decoder layers.
    pub num_hidden_layers: usize,
    /// Sets the number of query attention heads.
    pub num_attention_heads: usize,
    /// Sets the number of key/value heads.
    pub num_key_value_heads: usize,
    /// Overrides the K/V heads of the Gemma 4 global layers.
    pub num_global_key_value_heads: Option<usize>,
    /// Overrides the head dimension.
    pub head_dim: Option<usize>,
    /// Overrides the head dimension of the Gemma 4 global layers.
    pub global_head_dim: Option<usize>,
    /// Surcharge la dimension RoPE.
    pub rope_dims: Option<usize>,
    /// Surcharge la dimension RoPE des couches globales Gemma 4.
    pub rope_full_dims: Option<usize>,
    /// Surcharge la dimension RoPE des couches locales Gemma 4.
    pub rope_sliding_dims: Option<usize>,
    /// Active la porte de sortie attention.
    pub attn_output_gate: bool,
    /// Liste le type d'attention de chaque couche Gemma 4.
    pub layer_types: Vec<String>,
    /// Sets the interval of the full-attention layers.
    pub full_attention_interval: Option<usize>,
    /// Sets the number of linear value heads.
    pub linear_num_value_heads: Option<usize>,
    /// Sets the number of linear key heads.
    pub linear_num_key_heads: Option<usize>,
    /// Sets the dimension of the linear key heads.
    pub linear_key_head_dim: Option<usize>,
    /// Sets the dimension of the linear value heads.
    pub linear_value_head_dim: Option<usize>,
    /// Sets the linear convolution width.
    pub linear_conv_kernel_dim: Option<usize>,
    /// Sets the number of MoE experts.
    pub num_experts: Option<usize>,
    /// Sets the number of experts selected per token.
    pub num_experts_per_tok: usize,
    /// Sets the intermediate dimension of the experts.
    pub moe_intermediate_size: usize,
    /// Sets the intermediate dimension of the shared expert.
    pub shared_expert_intermediate_size: usize,
    /// Scales the input embeddings (Gemma `sqrt(hidden)`; `None` elsewhere).
    pub embed_scale: Option<f32>,
    /// Sets the RoPE base of the Gemma 3 local layers (sliding-window).
    pub rope_local_base_freq: Option<f32>,
    /// Sets the RoPE base of the Gemma 4 global layers.
    pub rope_full_base_freq: Option<f32>,
    /// Scales the RoPE positions (`1/factor` of the linear rope_scaling).
    pub rope_position_scale: Option<f32>,
    /// Parameters of the `llama3` frequency table (Llama 3.1+); `None` elsewhere.
    pub rope_llama3: Option<crate::rope::Llama3RopeScaling>,
    /// Sets the window size of the Gemma 3 local layers.
    pub sliding_window: Option<usize>,
    /// Sets the period of the Gemma 3 global layer.
    pub sliding_window_pattern: Option<usize>,
    /// Indique si les couches globales Gemma 4 partagent K et V.
    pub attention_k_eq_v: bool,
    /// Active la RMSNorm sans poids sur V (Gemma 4).
    pub attention_value_norm: bool,
    /// Enables the Gemma 4 parallel MoE block.
    pub parallel_moe: bool,
    /// Declares the final Gemma logit softcapping.
    pub final_logit_softcapping: Option<f32>,
    /// Overrides the attention score scale factor (Gemma).
    pub query_pre_attn_scalar: Option<f32>,
    /// Selects the MLP activation (GeGLU for Gemma, SwiGLU otherwise).
    pub activation: crate::Activation,
    /// Selects the RoPE pairing (rotate-half for Gemma).
    pub rope_style: RopeStyle,
    /// Tells whether the model really is a Gemma 4. The `full_attention`/
    /// `sliding_attention` layer types are shared with other hybrid
    /// architectures (Qwen3.5/3.6 `qwen3_5_moe` also uses them):
    /// without this flag, the `is_gemma4_*_layer` helpers fired wrongly
    /// outside Gemma and baked `rope_dims = head_dim` (full RoPE) instead of the
    /// correct partial RoPE (`partial_rotary_factor`).
    pub is_gemma4: bool,
    /// Marks that the decoder belongs to the Qwen family.
    pub is_qwen: bool,
    /// Honors the `sliding_attention` labels of `layer_types` outside Gemma 4
    /// (flint). False for Gemma 2/3, whose window follows `sliding_window_pattern`.
    pub sliding_from_layer_types: bool,
    /// Liste les couches sans RoPE : QK-RMSNorm seule (NoPE, flint).
    pub no_rope_layers: Vec<usize>,
    /// Requires a learned sink per head (`self_attn.softmax_offset`, flint).
    pub attention_sinks: bool,
    /// Selects the MoE router scoring function.
    pub router_score: crate::RouterScore,
    /// Sums the shared expert without a gate (flint) instead of weighting it.
    pub ungated_shared_expert: bool,
    /// Lists the dense-MLP layers of a MoE model.
    pub mlp_only_layers: Vec<usize>,
}

#[derive(Clone)]
/// Configures an autoregressive generation.
pub struct GenerationOptions {
    /// Lists the tokens that stop generation.
    pub stop_token_ids: Vec<usize>,
    /// Lists the token sequences that stop generation after being emitted.
    pub stop_sequences: Vec<Vec<usize>>,
    /// Sets the sampling temperature.
    pub temperature: f32,
    /// Sets the nucleus sampling threshold.
    pub top_p: f32,
    /// Sets the top-k sampling (`0` = disabled).
    pub top_k: usize,
    /// Sets the seed of the deterministic sampler.
    pub seed: u64,
    /// Applies a CPU-side token constraint before sampling.
    pub token_constraint: Option<Arc<dyn crate::guided::TokenConstraint>>,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            token_constraint: None,
        }
    }
}

impl std::fmt::Debug for GenerationOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenerationOptions")
            .field("stop_token_ids", &self.stop_token_ids)
            .field("stop_sequences", &self.stop_sequences)
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("top_k", &self.top_k)
            .field("seed", &self.seed)
            .field("token_constraint", &self.token_constraint.is_some())
            .finish()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// Measures the prefill and decode durations.
pub struct GenerationTimings {
    /// Measures the time spent in prefill.
    pub prefill: Duration,
    /// Measures the time spent in decode.
    pub decode: Duration,
    /// Compte les tokens produits en decode.
    pub decode_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Holds the generated tokens and their timings.
pub struct GenerationOutput {
    /// Lists the generated tokens.
    pub tokens: Vec<usize>,
    /// Measures the generation timings.
    pub timings: GenerationTimings,
}

#[derive(Clone, Debug)]
/// Captures an exact prefill at a prompt boundary.
pub struct CausalDecoderPromptState {
    cache: CausalDecoderCache,
    final_state: Tensor,
}

impl CausalDecoderPromptState {
    /// Builds a prompt state from a cache and a final state.
    #[must_use]
    pub fn new(cache: CausalDecoderCache, final_state: Tensor) -> Self {
        Self { cache, final_state }
    }

    /// Renvoie la position absolue du prochain token.
    #[must_use]
    pub fn position(&self) -> usize {
        self.cache.position()
    }

    /// Estime l'empreinte CPU du snapshot.
    #[must_use]
    pub fn estimated_cpu_bytes(&self) -> usize {
        self.estimated_cpu_bytes_unseen(&mut std::collections::HashSet::new())
    }

    /// Like [`Self::estimated_cpu_bytes`], without the KV segments already present
    /// in `seen`, to which its own are added.
    pub fn estimated_cpu_bytes_unseen(&self, seen: &mut std::collections::HashSet<usize>) -> usize {
        self.cache.estimated_cpu_bytes_unseen(seen).saturating_add(
            self.final_state
                .len()
                .saturating_mul(std::mem::size_of::<f32>()),
        )
    }

    /// Normed state of the last prompt position.
    #[must_use]
    pub fn final_state(&self) -> &Tensor {
        &self.final_state
    }

    /// `(base, stored rows)` of the K/V of each full-attention layer:
    /// proves in a test that a sliding layer keeps only its window.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn kv_rows_for_test(&self) -> Vec<(usize, usize)> {
        self.cache
            .layers
            .iter()
            .filter(|layer| layer.len() > 0)
            .map(|layer| (layer.base_rows(), layer.len() - layer.base_rows()))
            .collect()
    }

    /// Whole bf16 K/V views, adoptable by an arena, of each layer that
    /// has them: tests retake the claim there to see who holds the reserve.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn kv_bf16_prefixes_for_test(
        &self,
    ) -> Vec<[crate::metal_backend::SharedBf16Rows; 2]> {
        self.cache
            .layers
            .iter()
            .filter_map(|layer| {
                Some([
                    layer.keys.adoptable_bf16_prefix()?.clone(),
                    layer.values.adoptable_bf16_prefix()?.clone(),
                ])
            })
            .collect()
    }

    fn into_parts(self) -> (CausalDecoderCache, Tensor) {
        (self.cache, self.final_state)
    }
}

#[derive(Clone, Debug, Default)]
/// Captures the Metal states associated with a prompt state.
pub struct CausalDecoderPromptMetalSnapshot {
    #[cfg(gpu_metal)]
    linear: Vec<Option<crate::metal_backend::LinearAttentionMetalState>>,
}

impl CausalDecoderPromptMetalSnapshot {
    /// Estime l'empreinte GPU du snapshot.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        #[cfg(gpu_metal)]
        {
            self.linear
                .iter()
                .flatten()
                .map(crate::metal_backend::LinearAttentionMetalState::estimated_bytes)
                .sum()
        }
        #[cfg(not(gpu_metal))]
        {
            0
        }
    }
}

#[cfg(all(gpu_metal, feature = "devtools"))]
#[derive(Clone, Debug, PartialEq)]
/// Describes the divergence of one layer of the resident decode.
pub struct ResidentLinearXrayLayerDiff {
    /// Index of the compared layer.
    pub layer_index: usize,
    /// Type d'attention de la couche (`full` ou `linear`).
    pub attention_kind: String,
    /// Maximum absolute difference between the reference and the resident.
    pub max_abs: f32,
    /// Mean absolute difference between the reference and the resident.
    pub mean_abs: f32,
}

#[cfg(all(gpu_metal, feature = "devtools"))]
#[derive(Clone, Debug, PartialEq)]
/// Holds the diagnostic of a resident-linear step.
pub struct ResidentLinearXrayReport {
    /// Token injected into the compared decode step.
    pub input_token: usize,
    /// Greedy token produced by the per-op reference.
    pub reference_token: usize,
    /// Greedy token produced by the full resident.
    pub resident_token: usize,
    /// Ecart absolu maximum sur le final state post-norm.
    pub final_max_abs: f32,
    /// Ecart absolu moyen sur le final state post-norm.
    pub final_mean_abs: f32,
    /// Index of the finely probed linear-attn layer.
    pub probe_layer_index: Option<usize>,
    /// Maximum difference after the input RMSNorm of the probed layer.
    pub probe_normed_max_abs: Option<f32>,
    /// Mean difference after the input RMSNorm of the probed layer.
    pub probe_normed_mean_abs: Option<f32>,
    /// Maximum difference after the probed layer's linear-attn.
    pub probe_attn_max_abs: Option<f32>,
    /// Mean difference after the probed layer's linear-attn.
    pub probe_attn_mean_abs: Option<f32>,
    /// Maximum difference after linear-attn with the CPU `normed` injected.
    pub probe_attn_cpu_normed_max_abs: Option<f32>,
    /// Mean difference after linear-attn with the CPU `normed` injected.
    pub probe_attn_cpu_normed_mean_abs: Option<f32>,
    /// Ecart maximum du cache conv avant le step resident.
    pub probe_init_state_conv_max_abs: Option<f32>,
    /// Ecart moyen du cache conv avant le step resident.
    pub probe_init_state_conv_mean_abs: Option<f32>,
    /// Ecart maximum du cache SSM avant le step resident.
    pub probe_init_state_ssm_max_abs: Option<f32>,
    /// Ecart moyen du cache SSM avant le step resident.
    pub probe_init_state_ssm_mean_abs: Option<f32>,
    /// Maximum difference of the conv cache after linear-attn.
    pub probe_state_conv_max_abs: Option<f32>,
    /// Mean difference of the conv cache after linear-attn.
    pub probe_state_conv_mean_abs: Option<f32>,
    /// Maximum difference of the SSM cache after linear-attn.
    pub probe_state_ssm_max_abs: Option<f32>,
    /// Mean difference of the SSM cache after linear-attn.
    pub probe_state_ssm_mean_abs: Option<f32>,
    /// Maximum difference of the conv cache with the CPU `normed` injected.
    pub probe_state_cpu_normed_conv_max_abs: Option<f32>,
    /// Mean difference of the conv cache with the CPU `normed` injected.
    pub probe_state_cpu_normed_conv_mean_abs: Option<f32>,
    /// Maximum difference of the SSM cache with the CPU `normed` injected.
    pub probe_state_cpu_normed_ssm_max_abs: Option<f32>,
    /// Mean difference of the SSM cache with the CPU `normed` injected.
    pub probe_state_cpu_normed_ssm_mean_abs: Option<f32>,
    /// Divergence measured after each layer.
    pub layer_diffs: Vec<ResidentLinearXrayLayerDiff>,
}

#[cfg(gpu_metal)]
fn new_resident_compute_encoder(
    command_buffer: &metal::CommandBufferRef,
) -> &metal::ComputeCommandEncoderRef {
    if crate::metal_backend::resident_concurrent_enabled() {
        command_buffer
            .compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent)
    } else {
        command_buffer.new_compute_command_encoder()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
/// Counts the decisions of a speculative generation.
///
/// With stop sequences, MTP counts the whole turn, including the drafts
/// accepted after the sequence and then removed from the output; DFlash stops
/// counting at the stop.
pub struct SpeculativeStats {
    /// Number of tokens proposed by the draft.
    pub proposed: usize,
    /// Number of draft tokens accepted by the trunk argmax.
    pub accepted: usize,
    /// Number of rejected proposals.
    pub rejected: usize,
    /// Number of trunk forwards used to verify the proposals.
    pub verifications: usize,
    /// Number of cache restorations after a rejection.
    pub rollbacks: usize,
    /// Number of proposals verified per draft position.
    pub proposed_by_position: Vec<usize>,
    /// Number of proposals accepted per draft position.
    pub accepted_by_position: Vec<usize>,
    /// DFlash loop interrupted by the switch on observed acceptance, after
    /// this number of generated tokens (the rest goes back to the MTP loop).
    pub dflash_switched_at: Option<usize>,
    /// Prompt tokens taken from the prefix cache instead of being prefilled.
    pub reused_prefix_tokens: usize,
    /// Turns of the DFlash loop (one draft + one verification); `None` when
    /// the MTP head served alone.
    pub dflash_tours: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Holds the output and the speculative statistics.
pub struct SpeculativeOutput {
    /// Tokens generated by the speculative loop.
    pub tokens: Vec<usize>,
    /// Verification and acceptance counters.
    pub stats: SpeculativeStats,
    /// Decode-only time of the speculative loop.
    pub loop_duration: Duration,
}

#[derive(Clone, Debug)]
struct MtpHead {
    pre_fc_norm_embedding: Tensor,
    pre_fc_norm_hidden: Tensor,
    fc: Linear,
    layer: MtpLayer,
    norm: Tensor,
}

#[derive(Clone, Debug)]
struct MtpLayer {
    input_norm: Tensor,
    attention: FullAttention,
    post_attention_norm: Tensor,
    // FeedForward (Dense GatedMlp OR MoE): the 27B-OptiQ has an MTP head with a
    // quantized 4-bit DENSE MLP; the A3B variants have a MoE MLP.
    mlp: FeedForward,
}

/// K/V cache of a causal decoder.
#[derive(Debug)]
pub struct CausalDecoderCache {
    layers: Vec<LayerKvCache>,
    position: usize,
    rope_delta: i64,
    vision_positions: Option<crate::vision::prompt::VisionPositions>,
    // Arena of the FULL resident decode (1c): hidden ping-pong + u32 buffer of the
    // token + pool/queue/pipelines. Tied to the session, so never cloned (see below).
    #[cfg(gpu_metal)]
    resident: Option<ResidentArena>,
}

// MANUAL Clone (like LayerKvCache / LinearAttentionCache): the resident arena
// holds GPU buffers tied to the session; the prefix cache CLONES the cache, so
// the arena is reset to `None` on clone (otherwise MTLBuffer double ownership).
impl Clone for CausalDecoderCache {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            position: self.position,
            rope_delta: self.rope_delta,
            vision_positions: self.vision_positions.clone(),
            #[cfg(gpu_metal)]
            resident: None,
        }
    }
}

/// Persistent arena of the full resident decode (1c), stored in the cache to
/// live for the whole generation session: the `DecodeResidentState` (leased
/// scratch pool, queue, gate/RoPE pipelines), the two ping-pong hidden buffers
/// and the `u32` buffer receiving the token argmax. Not cloneable (Codex D reserve).
#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentArena {
    state: DecodeResidentState,
    hidden_a: GpuTensor,
    hidden_b: GpuTensor,
    pipeline_hidden_ring: Vec<(GpuTensor, GpuTensor)>,
    index: GpuTensor,
    index_ring: Vec<GpuTensor>,
    layers: Vec<ResidentLayerBuffers>,
    dense_tail_score: metal::Buffer,
    embed_tokens: MetalEmbeddingWeightBuffers,
    final_norm: metal::Buffer,
    lm_head: MetalLinearWeightBuffers,
    mtp: Option<ResidentMtpArena>,
    /// QKV concatenated per layer when the embedding step encodes the fused
    /// TTS layer ([`CausalDecoder::enable_tts_fused_layers`]); `None` otherwise.
    #[cfg(feature = "tts")]
    tts_fused_qkv: Option<Vec<Vec<MetalLinearWeightBuffers>>>,
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentMtpArena {
    pre_fc_norm_embedding: metal::Buffer,
    pre_fc_norm_hidden: metal::Buffer,
    fc: MetalLinearWeightBuffers,
    layer: ResidentMtpLayer,
    norm: metal::Buffer,
    draft_lm_head: MetalLinearWeightBuffers,
    kv: FullAttentionMetalState,
    #[cfg(feature = "devtools")]
    append_oracle_kv: Option<FullAttentionMetalState>,
    #[cfg(feature = "devtools")]
    append_oracle_len: usize,
    hidden_a: GpuTensor,
    hidden_b: GpuTensor,
    current_is_a: bool,
    index: GpuTensor,
    draft_indices: GpuTensor,
    verify_hidden_rows: GpuTensor,
    pending_append_indices: GpuTensor,
    pending_append_start: usize,
    pending_append_count: usize,
    embedding: GpuTensor,
    concat: GpuTensor,
    fc_out: GpuTensor,
}

/// Single layer of the resident MTP head: dense MLP (27B) or MoE with a
/// shared expert (35B-A3B), encoded by the single-row queue of the matching trunk.
#[cfg(gpu_metal)]
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "a single instance per arena, never moved during decode"
)]
enum ResidentMtpLayer {
    Dense(ResidentFullDenseBuffers),
    Moe(ResidentFullMoeBuffers),
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentVerifyCaptures {
    base_position: usize,
    linear: Vec<Option<Vec<LinearAttentionMetalState>>>,
    _linear_leases: Vec<ScratchLease>,
}

#[cfg(not(gpu_metal))]
#[derive(Debug)]
struct ResidentVerifyCaptures;

/// Head applied to the final states of the resident verify.
#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    not(feature = "devtools"),
    allow(dead_code, reason = "The sampled variant is used by DFlash")
)]
enum ResidentVerifyHead {
    Skip,
    Argmax,
    /// Full logits row per state, read back on the CPU (sampled).
    Logits,
    /// One token sampled on the GPU per row (sampled DFlash): the
    /// row at depth `d` draws with `rng_state_for_draw(seed, first_draw + d)`,
    /// the index of the token it would produce in the output. Depth = row index
    /// in a chain, node depth in a tree.
    Sample {
        temperature: f32,
        top_p: f32,
        top_k: usize,
        seed: u64,
        first_draw: usize,
    },
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentVerifyOutput {
    states: Tensor,
    tokens: Option<Vec<usize>>,
    logits: Option<Tensor>,
    captures: Option<ResidentVerifyCaptures>,
    #[cfg_attr(
        not(feature = "devtools"),
        expect(dead_code, reason = "read by the resident-linear xray (devtools)")
    )]
    target_hidden: Option<Tensor>,
}

#[cfg(all(test, gpu_metal))]
thread_local! {
    // Lectures hidden et uploads hidden du seul chemin D1, pas du prefill.
    static MTP_D1_HIDDEN_TRANSFERS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// The lease keeps the scratch out of the pool until the end of the next cycle.
/// The CPU fallback consumes the state: no stale CPU tensor is kept.
#[derive(Debug)]
enum MtpFinalState {
    Cpu(Tensor),
    #[cfg(gpu_metal)]
    Resident(ScratchLease),
    #[cfg(gpu_metal)]
    ResidentRow {
        lease: ScratchLease,
        row: usize,
        hidden: usize,
    },
}

impl MtpFinalState {
    fn into_cpu(self) -> Result<Tensor> {
        match self {
            Self::Cpu(state) => Ok(state),
            #[cfg(gpu_metal)]
            Self::Resident(lease) => {
                #[cfg(test)]
                MTP_D1_HIDDEN_TRANSFERS.with(|counts| {
                    let (reads, uploads) = counts.get();
                    counts.set((reads + 1, uploads));
                });
                Tensor::row(crate::metal_backend::read_f32_buffer(
                    lease.tensor().buffer(),
                    lease.tensor().len(),
                )?)
            }
            #[cfg(gpu_metal)]
            Self::ResidentRow { lease, row, hidden } => {
                let values = crate::metal_backend::read_f32_buffer(
                    lease.tensor().buffer(),
                    lease.tensor().len(),
                )?;
                let range = Self::row_range(row, hidden)?;
                let values = values
                    .get(range)
                    .ok_or_else(|| InferError::Dimension("ligne hidden hors bail".into()))?;
                Tensor::row(values.to_vec())
            }
        }
    }

    #[cfg(gpu_metal)]
    fn row_range(row: usize, hidden: usize) -> Result<std::ops::Range<usize>> {
        let start = row
            .checked_mul(hidden)
            .ok_or_else(|| InferError::Dimension("hidden offset overflows".into()))?;
        let end = start
            .checked_add(hidden)
            .ok_or_else(|| InferError::Dimension("hidden end overflows".into()))?;
        Ok(start..end)
    }

    #[cfg(gpu_metal)]
    fn validate_resident(&self, hidden: usize) -> Result<()> {
        let (lease, end) = match self {
            Self::Cpu(_) => return Ok(()),
            Self::Resident(lease) => (lease, hidden),
            Self::ResidentRow {
                lease,
                row,
                hidden: width,
            } if *width == hidden => (lease, Self::row_range(*row, hidden)?.end),
            _ => return Err(InferError::Dimension("largeur hidden incompatible".into())),
        };
        if lease.tensor().element() != GpuElement::F32 || lease.tensor().len() < end {
            return Err(InferError::Dimension("bail hidden incompatible".into()));
        }
        Ok(())
    }

    #[cfg(gpu_metal)]
    fn encode_resident_copy(
        &self,
        metal: &crate::metal_backend::MetalExecutor,
        encoder: &metal::ComputeCommandEncoderRef,
        dst: &metal::BufferRef,
        hidden: usize,
    ) -> Result<()> {
        self.validate_resident(hidden)?;
        let (lease, row) = match self {
            Self::Cpu(_) => return Ok(()),
            Self::Resident(lease) => (lease, 0),
            Self::ResidentRow { lease, row, .. } => (lease, *row),
        };
        let offset = Self::row_range(row, hidden)?
            .start
            .checked_mul(4)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| InferError::Dimension("hidden byte offset overflows".into()))?;
        metal.encode_copy_with_offsets(encoder, lease.tensor().buffer(), offset, dst, 0, hidden)?;
        #[cfg(feature = "devtools")]
        crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::Hidden);
        Ok(())
    }

    #[cfg(gpu_metal)]
    fn from_lease(lease: ScratchLease, retain_hidden: bool) -> Result<Self> {
        let state = Self::Resident(lease);
        if retain_hidden {
            Ok(state)
        } else {
            Ok(Self::Cpu(state.into_cpu()?))
        }
    }
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentMtpSpecTwoOutput {
    drafts: [usize; 2],
    targets: [usize; 3],
    accepted_for_stats: [bool; 2],
    checked: usize,
    accepted_generated: usize,
    committed_rows: usize,
    pending: usize,
    final_state: MtpFinalState,
    bonus_verified: bool,
}

#[cfg(gpu_metal)]
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "resident arena allocated once: boxing the variants would add an allocation and an indirection to decode"
)]
enum ResidentLayerBuffers {
    FullMoe(ResidentFullMoeBuffers),
    FullRouted(ResidentFullRoutedBuffers),
    FullDense(ResidentFullDenseBuffers),
    LinearMoe(ResidentLinearMoeBuffers),
    LinearDense(ResidentLinearDenseBuffers),
    Other,
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentFullMoeBuffers {
    rope_frequencies: metal::Buffer,
    input_norm: metal::Buffer,
    qkv_proj: Option<MetalLinearWeightBuffers>,
    q_proj: MetalLinearWeightBuffers,
    k_proj: MetalLinearWeightBuffers,
    v_proj: MetalLinearWeightBuffers,
    o_proj: MetalLinearWeightBuffers,
    q_norm: metal::Buffer,
    k_norm: metal::Buffer,
    post_norm: metal::Buffer,
    pre_feedforward_norm: Option<metal::Buffer>,
    post_feedforward_norm: Option<metal::Buffer>,
    layer_scalar: Option<f32>,
    moe: MetalMoeSharedWeights,
    top_k: usize,
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentFullRoutedBuffers {
    rope_frequencies: metal::Buffer,
    input_norm: metal::Buffer,
    qkv_proj: MetalLinearWeightBuffers,
    o_proj: MetalLinearWeightBuffers,
    q_norm: metal::Buffer,
    k_norm: metal::Buffer,
    post_norm: metal::Buffer,
    pre_feedforward_norm: Option<metal::Buffer>,
    post_feedforward_norm: Option<metal::Buffer>,
    layer_scalar: Option<f32>,
    moe: MetalMoeRoutedWeights,
    top_k: usize,
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentLinearMoeBuffers {
    input_norm: metal::Buffer,
    linear: MetalLinearAttnResidentDenseWeights,
    post_norm: metal::Buffer,
    moe: MetalMoeSharedWeights,
    top_k: usize,
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentFullDenseBuffers {
    rope_frequencies: metal::Buffer,
    input_norm: metal::Buffer,
    qkv_proj: Option<MetalLinearWeightBuffers>,
    value_norm: bool,
    q_proj: MetalLinearWeightBuffers,
    k_proj: MetalLinearWeightBuffers,
    v_proj: MetalLinearWeightBuffers,
    o_proj: MetalLinearWeightBuffers,
    /// `None` sans QK-norm (Llama, Mistral) : RoPE seule.
    q_norm: Option<metal::Buffer>,
    k_norm: Option<metal::Buffer>,
    post_norm: metal::Buffer,
    pre_feedforward_norm: Option<metal::Buffer>,
    post_feedforward_norm: Option<metal::Buffer>,
    layer_scalar: Option<f32>,
    gate_proj: MetalLinearWeightBuffers,
    up_proj: MetalLinearWeightBuffers,
    down_proj: MetalLinearWeightBuffers,
    parallel_moe: Option<ResidentGemmaParallelMoeBuffers>,
    /// Sigmoid routed MoE of flint `(weights, top_k)`; `gate/up/down` are then
    /// those of the ungated shared expert.
    sigmoid_moe: Option<(MetalMoeRoutedWeights, usize)>,
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentGemmaParallelMoeBuffers {
    post_feedforward_norm_1: metal::Buffer,
    moe: MetalMoeRoutedWeights,
    top_k: usize,
    router_norm: Option<(metal::Buffer, f32)>,
    per_expert_scale: Option<metal::Buffer>,
    pre_feedforward_norm_2: metal::Buffer,
    post_feedforward_norm_2: metal::Buffer,
    dense_inter_dim: usize,
}

#[cfg(gpu_metal)]
impl ResidentFullDenseBuffers {
    fn sigmoid_moe_weights(&self) -> Option<(&MetalMoeRoutedWeights, usize)> {
        self.sigmoid_moe.as_ref().map(|(moe, top_k)| (moe, *top_k))
    }

    fn parallel_moe_weights(&self) -> Option<GemmaParallelMoeTailWeights<'_>> {
        let parallel = self.parallel_moe.as_ref()?;
        Some(GemmaParallelMoeTailWeights {
            dense_gate_proj: &self.gate_proj,
            dense_up_proj: &self.up_proj,
            dense_down_proj: &self.down_proj,
            pre_feedforward_norm: self.pre_feedforward_norm.as_ref()?,
            post_feedforward_norm_1: &parallel.post_feedforward_norm_1,
            moe: &parallel.moe,
            top_k: parallel.top_k,
            router_norm: parallel
                .router_norm
                .as_ref()
                .map(|(weight, eps)| (weight.as_ref(), *eps)),
            per_expert_scale: parallel
                .per_expert_scale
                .as_ref()
                .map(metal::Buffer::as_ref),
            pre_feedforward_norm_2: &parallel.pre_feedforward_norm_2,
            post_feedforward_norm_2: &parallel.post_feedforward_norm_2,
            post_feedforward_norm: self.post_feedforward_norm.as_ref()?,
            layer_scalar: self.layer_scalar,
            dense_inter_dim: parallel.dense_inter_dim,
        })
    }
}

#[cfg(gpu_metal)]
#[derive(Debug)]
struct ResidentLinearDenseBuffers {
    input_norm: metal::Buffer,
    linear: MetalLinearAttnResidentDenseWeights,
    post_norm: metal::Buffer,
    gate_proj: MetalLinearWeightBuffers,
    up_proj: MetalLinearWeightBuffers,
    down_proj: MetalLinearWeightBuffers,
}

#[derive(Debug, Default)]
struct LayerKvCache {
    // NOTE: segments shared with the prefix cache and the snapshots: a
    // clone (1.1 GB at 8k tokens) is O(segments) and an append never copies
    // the prefix (see `kv_rows`).
    keys: kv_rows::KvRows,
    values: kv_rows::KvRows,
    kv_dim: Option<usize>,
    linear: LinearAttentionCache,
    // GPU-resident full-attn KV (resident decode, flag SARAGOSSA_RUST_DECODE_RESIDENT).
    #[cfg(gpu_metal)]
    full: Option<FullAttentionMetalState>,
}

// MANUAL Clone (Codex R2 reserve): the resident Metal state (`full`) is tied to a
// session, so it is reset to `None` on clone, like `LinearAttentionCache::clone` sets its
// `metal` to `None`. Otherwise the prefix cache (which CLONES the cache, decoder.rs:565/594)
// would duplicate the MTLBuffer handle, causing double ownership / GPU aliasing.
impl Clone for LayerKvCache {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            kv_dim: self.kv_dim,
            linear: self.linear.clone(),
            #[cfg(gpu_metal)]
            full: None,
        }
    }
}

impl CausalDecoderCache {
    /// Full-attention layers whose whole K/V is stored in bf16, and full-attention
    /// layers with a non-empty K/V: proves in a test that the bf16 storage of the
    /// prefill was actually taken.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn bf16_kv_layers_for_test(&self) -> (usize, usize) {
        use crate::decode_resident::KvSegment;
        let full = self
            .layers
            .iter()
            .filter(|layer| layer.keys.len() > 0)
            .collect::<Vec<_>>();
        let bf16 = full
            .iter()
            .filter(|layer| {
                [&layer.keys, &layer.values].iter().all(|rows| {
                    rows.segments().iter().all(|segment| {
                        matches!(segment, KvSegment::SharedBf16(_) | KvSegment::CpuBf16(_))
                    })
                })
            })
            .count();
        (bf16, full.len())
    }

    /// Renvoie la position absolue du prochain token.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Renvoie le nombre de caches de couche.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns `true` if no token has been prefilled.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.position == 0
    }

    /// Estime l'empreinte CPU du cache.
    #[must_use]
    pub fn estimated_cpu_bytes(&self) -> usize {
        self.estimated_cpu_bytes_unseen(&mut std::collections::HashSet::new())
    }

    /// Like [`Self::estimated_cpu_bytes`], without the KV segments already present
    /// in `seen` (shared with another snapshot); adds its own.
    pub fn estimated_cpu_bytes_unseen(&self, seen: &mut std::collections::HashSet<usize>) -> usize {
        self.layers
            .iter()
            .map(|layer| {
                layer
                    .keys
                    .capacity_bytes_unseen(seen)
                    .saturating_add(layer.values.capacity_bytes_unseen(seen))
                    .saturating_add(layer.linear.estimated_cpu_bytes())
            })
            .sum::<usize>()
            .saturating_add(
                self.vision_positions
                    .as_ref()
                    .map_or(0, |p| p.estimated_bytes()),
            )
    }

    #[cfg(test)]
    pub(crate) fn layer_kv_for_test(
        &self,
        layer_index: usize,
    ) -> Option<(Vec<f32>, Vec<f32>, Option<usize>)> {
        self.layers
            .get(layer_index)
            .map(|layer| (layer.keys.to_vec(), layer.values.to_vec(), layer.kv_dim))
    }
}

#[cfg(all(test, gpu_metal))]
impl CausalDecoder {
    /// Prefill of `prompt` in chunks of `chunk` tokens (reserve of
    /// `new_tokens` rows, bf16 K/V from the first row if the model
    /// stores it so), then decode of `new_tokens` tokens, twice: the reserve
    /// held by the test (the arena seeds by copy), then free. Requires a whole
    /// bf16 view at each resident full-attn layer. Returns the tokens of the
    /// two decodes and, per full-attn layer in order, whether in the second one
    /// the arena held its reserve at every token: only the adopter takes it,
    /// the arena then writes into the two K/V buffers of the prefill, without a second
    /// copy.
    pub(crate) fn decode_with_and_without_adoption_for_test(
        &self,
        prompt: &[usize],
        chunk: usize,
        new_tokens: usize,
        options: &GenerationOptions,
    ) -> (Vec<usize>, Vec<usize>, Vec<bool>) {
        use crate::metal_backend::InPlaceClaim;
        let attention_layers = (0..self.layers.len())
            .filter(|&index| self.plan.layers[index].resident_full)
            .count();
        let run = |hold_reserve: bool| {
            // Forced chunks: bf16 storage requires a chunked prefill.
            let state = crate::metal_backend::with_prefill_kv_layout_override(chunk, 0, || {
                with_prefill_kv_reserve(new_tokens, || self.prefill_prompt_state_uncached(prompt))
            })
            .expect("invariant: resident prefill");
            let prefixes = state.kv_bf16_prefixes_for_test();
            assert_eq!(
                prefixes.len(),
                attention_layers,
                "whole bf16 view expected at each full-attn layer"
            );
            let held: Vec<_> = if hold_reserve {
                prefixes
                    .iter()
                    .map(|[key, value]| {
                        InPlaceClaim::try_after([key, value]).expect("invariant: free reserve")
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut adopted = vec![true; prefixes.len()];
            let tokens = self
                .generate_greedy_timed_from_prompt_state_with_options_and_callback(
                    state,
                    Duration::ZERO,
                    new_tokens,
                    options,
                    |_| {
                        for (adopted, [key, value]) in adopted.iter_mut().zip(&prefixes) {
                            *adopted &= InPlaceClaim::try_after([key, value]).is_none();
                        }
                        true
                    },
                )
                .expect("invariant: resident decode")
                .tokens;
            drop(held);
            assert!(
                prefixes
                    .iter()
                    .all(|[key, value]| InPlaceClaim::try_after([key, value]).is_some()),
                "reserve returned after the decode"
            );
            (tokens, adopted)
        };
        let (copied, _) = run(true);
        let (tokens, adopted) = run(false);
        (copied, tokens, adopted)
    }
}

/// Runs `run` with a reserve of at least `rows` rows behind the bf16-stored
/// K/V of any cold prefill launched on this thread: the decode that
/// follows (`max_tokens` + speculative margin, prompt tail served) writes there
/// instead of copying the whole K/V into a fresh arena. No effect outside Metal.
pub fn with_prefill_kv_reserve<R>(rows: usize, run: impl FnOnce() -> R) -> R {
    #[cfg(gpu_metal)]
    {
        crate::metal_backend::with_prefill_kv_reserve(rows, run)
    }
    #[cfg(not(gpu_metal))]
    {
        let _ = rows;
        run()
    }
}

impl Default for CausalDecoderConfig {
    fn default() -> Self {
        Self {
            rms_eps: 1.0e-6,
            rope_theta: Some(10_000.0),
            max_position_embeddings: None,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            num_global_key_value_heads: None,
            head_dim: None,
            global_head_dim: None,
            rope_dims: None,
            rope_full_dims: None,
            rope_sliding_dims: None,
            attn_output_gate: false,
            layer_types: Vec::new(),
            full_attention_interval: None,
            linear_num_value_heads: None,
            linear_num_key_heads: None,
            linear_key_head_dim: None,
            linear_value_head_dim: None,
            linear_conv_kernel_dim: None,
            num_experts: None,
            num_experts_per_tok: 1,
            moe_intermediate_size: 0,
            shared_expert_intermediate_size: 0,
            embed_scale: None,
            rope_local_base_freq: None,
            rope_full_base_freq: None,
            rope_position_scale: None,
            rope_llama3: None,
            sliding_window: None,
            sliding_window_pattern: None,
            attention_k_eq_v: false,
            attention_value_norm: false,
            parallel_moe: false,
            final_logit_softcapping: None,
            query_pre_attn_scalar: None,
            activation: crate::Activation::Silu,
            rope_style: RopeStyle::Halves,
            is_gemma4: false,
            is_qwen: false,
            sliding_from_layer_types: false,
            no_rope_layers: Vec::new(),
            attention_sinks: false,
            router_score: crate::RouterScore::Softmax,
            ungated_shared_expert: false,
            mlp_only_layers: Vec::new(),
        }
    }
}

impl From<&ModelConfig> for CausalDecoderConfig {
    fn from(config: &ModelConfig) -> Self {
        Self {
            rms_eps: config.rms_norm_eps,
            rope_theta: Some(config.rope_theta),
            max_position_embeddings: config.max_position_embeddings,
            num_hidden_layers: config.num_hidden_layers,
            num_attention_heads: config.num_attention_heads,
            num_key_value_heads: config.num_key_value_heads,
            num_global_key_value_heads: config.num_global_key_value_heads,
            head_dim: Some(config.head_dim()),
            global_head_dim: config.global_head_dim,
            rope_dims: Some(config.rope_dims()),
            rope_full_dims: config.is_gemma4().then(|| {
                (config.global_head_dim.unwrap_or_else(|| config.head_dim()) as f32
                    * config.rope_full_partial_rotary_factor.unwrap_or(1.0))
                    as usize
            }),
            rope_sliding_dims: config.is_gemma4().then(|| {
                (config.head_dim() as f32
                    * config.rope_sliding_partial_rotary_factor.unwrap_or(1.0))
                    as usize
            }),
            attn_output_gate: config.attn_output_gate.unwrap_or(false),
            layer_types: config.layer_types.clone(),
            full_attention_interval: config.full_attention_interval,
            linear_num_value_heads: config.linear_num_value_heads,
            linear_num_key_heads: config.linear_num_key_heads,
            linear_key_head_dim: config.linear_key_head_dim,
            linear_value_head_dim: config.linear_value_head_dim,
            linear_conv_kernel_dim: config.linear_conv_kernel_dim,
            num_experts: config.num_experts,
            num_experts_per_tok: config.num_experts_per_tok.unwrap_or(1),
            moe_intermediate_size: config.moe_intermediate_size.unwrap_or(0),
            shared_expert_intermediate_size: config.shared_expert_intermediate_size.unwrap_or(0),
            embed_scale: config.embed_scale(),
            rope_local_base_freq: config.rope_local_base_freq,
            rope_full_base_freq: config.rope_full_base_freq,
            rope_position_scale: config.rope_position_scale(),
            rope_llama3: config.rope_llama3_scaling(),
            sliding_window: config.sliding_window,
            sliding_window_pattern: config.sliding_window_pattern,
            attention_k_eq_v: config.attention_k_eq_v,
            attention_value_norm: config.is_gemma4(),
            parallel_moe: config.enable_moe_block,
            final_logit_softcapping: config.final_logit_softcapping,
            query_pre_attn_scalar: if config.is_gemma4() {
                Some(config.query_pre_attn_scalar.unwrap_or(1.0))
            } else {
                config.query_pre_attn_scalar
            },
            activation: if config.uses_gelu_tanh() {
                crate::Activation::GeluTanh
            } else {
                crate::Activation::Silu
            },
            // Rotate-half for the WHOLE supported family (Qwen, Llama, Mistral,
            // Gemma): checkpoint training convention, aligned with mlx_lm.
            rope_style: RopeStyle::Halves,
            is_gemma4: config.is_gemma4(),
            is_qwen: config.model_type.starts_with("qwen"),
            sliding_from_layer_types: config.is_gemma4() || !config.is_gemma(),
            no_rope_layers: config.no_rope_layer_indices.clone(),
            attention_sinks: config.has_attention_sinks(),
            // NOTE: An unknown function is rejected by the loader before
            // this conversion; the softmax fallback only serves callers
            // that build the config without going through it.
            router_score: config.router_score().unwrap_or_default(),
            ungated_shared_expert: !config.shared_expert_gated(),
            mlp_only_layers: config.mlp_only_layers.clone(),
        }
    }
}

impl CausalDecoderConfig {
    /// Returns the reason why the per-op and speculative Metal paths
    /// do not know this model, or `None` if they cover it.
    ///
    /// These kernels (per-op, MTP, DFlash, light-batch duo step, row extension)
    /// ignore the sinks, NoPE, the sigmoid router and the ungated shared
    /// expert: letting them run would silently produce a wrong result.
    /// Only the resident prefill (chunked and prefix extension
    /// included) and the full resident decode cover flint; for such a
    /// model, the Metal runtime serves only those (CPU fallback otherwise).
    pub fn metal_unsupported_reason(&self) -> Option<&'static str> {
        if self.attention_sinks {
            Some("learned attention sinks (softmax_offset)")
        } else if !self.no_rope_layers.is_empty() {
            Some("layers without RoPE (no_rope_layer_indices)")
        } else if self.router_score != crate::RouterScore::Softmax {
            Some("sigmoid MoE router")
        } else if self.ungated_shared_expert {
            Some("shared expert without gate")
        } else {
            None
        }
    }

    fn linear_attention_config(&self) -> Result<LinearAttentionConfig> {
        Ok(LinearAttentionConfig {
            num_key_heads: self
                .linear_num_key_heads
                .ok_or_else(|| InferError::Config("linear_num_key_heads manquant".to_string()))?,
            num_value_heads: self
                .linear_num_value_heads
                .ok_or_else(|| InferError::Config("linear_num_value_heads manquant".to_string()))?,
            key_head_dim: self
                .linear_key_head_dim
                .ok_or_else(|| InferError::Config("linear_key_head_dim manquant".to_string()))?,
            value_head_dim: self
                .linear_value_head_dim
                .ok_or_else(|| InferError::Config("linear_value_head_dim manquant".to_string()))?,
            conv_kernel_dim: self
                .linear_conv_kernel_dim
                .ok_or_else(|| InferError::Config("linear_conv_kernel_dim manquant".to_string()))?,
            rms_eps: self.rms_eps,
        })
    }
}

#[derive(Clone, Debug)]
/// Runs a Qwen causal model on CPU or Metal.
pub struct CausalDecoder {
    config: CausalDecoderConfig,
    plan: Arc<ModelPlan>,
    embed_tokens: EmbeddingWeight,
    layers: Vec<DecoderLayer>,
    final_norm: Tensor,
    lm_head: Linear,
    mtp: Option<MtpHead>,
    mtp_draft_lm_head: Option<Linear>,
    /// Resident DFlash 2 drafter, opt-in: when loaded, the MTP greedy
    /// goes through the DFlash loop (`generate_greedy_mtp_inner`).
    #[cfg(all(gpu_metal, feature = "devtools"))]
    dflash: Option<crate::DFlashDraft>,
    snapshot_sources: SnapshotSources,
    /// The trunk loader applied the `1 + weight` offset of the norms of a raw
    /// transformers checkpoint (`qwen_loader::bake_qwen35_norm_offset`).
    trunk_hf_raw_norms: bool,
    prefix_cache: Arc<Mutex<PrefixCache>>,
    /// Alignment and tail of prefix-cache resumes, chosen at
    /// load time (`runtime_flags::prefix_align_for_model`).
    prefix_align: Option<(usize, usize)>,
    memory_guard: Option<MemoryGuard>,
    #[cfg(gpu_metal)]
    runtime: DecoderRuntime,
}

#[cfg(feature = "devtools")]
impl CausalDecoder {
    /// Bounded diagnostic identity: config and weight sample, without a path.
    pub(crate) fn kl_reference_identity(&self) -> Result<(usize, String, String)> {
        use sha2::{Digest, Sha256};
        let vocab = self
            .embed_tokens
            .shape()
            .first()
            .copied()
            .filter(|&v| v > 0)
            .ok_or_else(|| InferError::Config("vocabulaire KL vide".into()))?;
        let config = crate::hex(Sha256::digest(format!("{:?}", self.config).as_bytes()));
        let mut weights = Sha256::new();
        // The existing gather also works after the CPU weights are freed.
        let sample = self.embed_scaled(&[0, vocab / 2, vocab - 1])?;
        for value in sample.data().iter().chain(self.final_norm.data()) {
            weights.update(value.to_le_bytes());
        }
        Ok((vocab, config, crate::hex(weights.finalize())))
    }
}

#[derive(Clone, Debug, Default)]
struct PrefixCache {
    entries: Vec<PrefixCacheEntry>,
}

#[derive(Clone, Debug)]
struct PrefixCacheEntry {
    tokens: Vec<usize>,
    cache: CausalDecoderCache,
    final_state: Tensor,
    // Committed MTP history seeded on `tokens`; absent if the entry comes from the
    // AR or fresh path. The committed path requires it for a hit.
    mtp_history: Option<LayerKvCache>,
    /// Captures of the DFlash drafter target layers on `tokens`; absent if
    /// the entry comes from the AR or MTP path. The DFlash path requires them for a hit.
    captures: Option<PrefixCaptures>,
    #[cfg(gpu_metal)]
    linear_metal: Vec<Option<crate::metal_backend::LinearAttentionMetalState>>,
}

/// Hidden states of the `layer_ids` layers for the positions `from..` of a prompt,
/// bounded to the drafter window (earlier positions are never read).
#[derive(Clone, Debug)]
pub(crate) struct PrefixCaptures {
    pub(crate) layer_ids: Vec<usize>,
    pub(crate) from: usize,
    /// `[positions, layer_ids.len() * hidden]`, immutable and shared with the
    /// DFlash consumer: inserting or rereading an entry does not copy the f32s.
    pub(crate) hidden: Arc<Tensor>,
}

impl PrefixCaptures {
    fn new(layer_ids: &[usize], from: usize, hidden: impl Into<Arc<Tensor>>) -> Self {
        Self {
            layer_ids: layer_ids.to_vec(),
            from,
            hidden: hidden.into(),
        }
    }

    /// Shares the captures untouched; a shorter window copies only
    /// its tail so as not to retain the full allocation through this view.
    fn clone_tail(&self, keep_rows: usize) -> Result<Self> {
        Self::tail(
            &self.layer_ids,
            self.from,
            Arc::clone(&self.hidden),
            keep_rows,
        )
    }

    /// Keeps at most the last `keep_rows` rows of `hidden` (positions
    /// `from..`), advancing `from` by the same amount.
    pub(crate) fn tail(
        layer_ids: &[usize],
        from: usize,
        hidden: impl Into<Arc<Tensor>>,
        keep_rows: usize,
    ) -> Result<Self> {
        let hidden = hidden.into();
        let (rows, cols) = hidden.as_matrix()?;
        let drop = rows.saturating_sub(keep_rows.max(1));
        let hidden = if drop == 0 {
            hidden
        } else {
            Tensor::from_vec(
                vec![rows - drop, cols],
                hidden.data()[drop * cols..].to_vec(),
            )?
            .into()
        };
        Ok(Self::new(layer_ids, from + drop, hidden))
    }
}

impl PrefixCacheEntry {
    /// Footprint of the entry, without the allocations already in `seen`; adds
    /// its own, even if an external consumer also holds them.
    fn estimated_bytes_unseen(&self, seen: &mut std::collections::HashSet<usize>) -> u64 {
        let mut bytes = self
            .tokens
            .len()
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(self.cache.estimated_cpu_bytes_unseen(seen))
            .saturating_add(
                self.final_state
                    .len()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
            .saturating_add(self.mtp_history.as_ref().map_or(0, |history| {
                history
                    .keys
                    .capacity_bytes_unseen(seen)
                    .saturating_add(history.values.capacity_bytes_unseen(seen))
            }))
            .saturating_add(self.captures.as_ref().map_or(0, |captures| {
                if seen.insert(Arc::as_ptr(&captures.hidden) as usize) {
                    captures.hidden.capacity_bytes()
                } else {
                    0
                }
            }));
        #[cfg(gpu_metal)]
        {
            bytes = bytes.saturating_add(
                self.linear_metal
                    .iter()
                    .flatten()
                    .map(crate::metal_backend::LinearAttentionMetalState::estimated_bytes)
                    .sum::<usize>(),
            );
        }
        usize_to_u64_saturating(bytes)
    }
}

impl PrefixCache {
    /// Evicts the least recent entry; estimates the freeable bytes, without
    /// the KV segments shared with the remaining entries nor the captures
    /// still held by another entry or an external consumer.
    fn evict_lru_entry(&mut self) -> Option<u64> {
        let entry = self.entries.pop()?;
        let mut seen = std::collections::HashSet::new();
        for kept in &self.entries {
            kept.estimated_bytes_unseen(&mut seen);
        }
        if let Some(captures) = &entry.captures {
            // The cap counts the shared allocation, but the purge cannot
            // free it while another owner holds it.
            if Arc::strong_count(&captures.hidden) > 1 {
                seen.insert(Arc::as_ptr(&captures.hidden) as usize);
            }
        }
        Some(entry.estimated_bytes_unseen(&mut seen))
    }

    /// Before inserting `live` on `prompt`, removes the entries that hold
    /// a K/V allocation of the longest strict-prefix entry of `prompt`
    /// without sharing any with `live`: the extension copied their K/V
    /// into the new state, keeping them would retain a second full copy of
    /// the conversation. Same rule as `serve::cache::remove_superseded`. A
    /// shorter entry with its own buffer (REPL backtrack) stays.
    /// The MTP history and DFlash captures of the removed entries are lost:
    /// `prefix_cache_hit` only looks at the longest entry, which becomes the
    /// new one. The prefix entry is removed even if its hit was declined
    /// (cold prefill), and a diverging branch that shares the replaced
    /// allocation is removed too, as in serve.
    fn remove_superseded(&mut self, prompt: &[usize], live: &CausalDecoderCache) {
        let Some(index) = generation::longest_prefix_entry_index(&self.entries, prompt) else {
            return;
        };
        if self.entries[index].tokens.len() == prompt.len() {
            return;
        }
        let mut superseded = std::collections::HashSet::new();
        self.entries[index]
            .cache
            .estimated_cpu_bytes_unseen(&mut superseded);
        let mut live_allocations = std::collections::HashSet::new();
        live.estimated_cpu_bytes_unseen(&mut live_allocations);
        self.entries.retain(|entry| {
            let mut allocations = std::collections::HashSet::new();
            entry.cache.estimated_cpu_bytes_unseen(&mut allocations);
            allocations.is_disjoint(&superseded) || !allocations.is_disjoint(&live_allocations)
        });
    }

    /// Evicts the least recent entries beyond `max_bytes`, shared
    /// segments counted once; the most recent entry always stays.
    fn enforce_byte_cap(&mut self, max_bytes: u64) {
        let mut seen = std::collections::HashSet::new();
        let mut total = 0u64;
        let keep = self
            .entries
            .iter()
            .position(|entry| {
                total = total.saturating_add(entry.estimated_bytes_unseen(&mut seen));
                total > max_bytes
            })
            .map_or(self.entries.len(), |index| index.max(1));
        self.entries.truncate(keep);
    }
}

/// True if a trunk projection is a dense bf16 weight eligible for the NA
/// GEMM (`can_use_dense_bf16_gemm`: dimensions multiples of 64, flag on):
/// below 64 rows it goes through qmv. The head and the embedding, applied
/// row by row, do not count.
fn uses_dense_bf16_gemm(tensors: &HashMap<String, DecoderTensor>) -> bool {
    #[cfg(gpu_metal)]
    {
        crate::runtime_flags::dense_bf16_gemm_enabled()
            && tensors.iter().any(|(name, tensor)| {
                !name.starts_with("lm_head")
                    && !name.contains("embed_tokens")
                    && matches!(
                        tensor,
                        DecoderTensor::LinearWeight(LinearWeight::DenseBf16(weight))
                            if matches!(weight.shape(), [out, input] if out % 64 == 0 && input % 64 == 0)
                    )
            })
    }
    #[cfg(not(gpu_metal))]
    {
        let _ = tensors;
        false
    }
}

fn usize_to_u64_saturating(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

impl CausalDecoder {
    /// True if an MTP sidecar is loaded (fallback of the DFlash switch).
    pub fn has_mtp_head(&self) -> bool {
        self.mtp.is_some()
    }
}

fn purge_prefix_cache(cache: &Mutex<PrefixCache>) -> PurgeOutcome {
    let mut cache = match cache.lock() {
        Ok(cache) => cache,
        Err(poisoned) => {
            stderrln!("warn: saragossa: prefix cache poisoned, recovering for purge");
            poisoned.into_inner()
        }
    };
    cache
        .evict_lru_entry()
        .map(|bytes| PurgeOutcome::Purged { bytes })
        .unwrap_or(PurgeOutcome::Empty)
}

impl CausalDecoder {
    fn register_prefix_cache_purgeable(&self) {
        let cache = Arc::downgrade(&self.prefix_cache);
        let name = format!("decoder-prefix-cache:{:p}", Arc::as_ptr(&self.prefix_cache));
        if let Ok(mut registry) = process_purge_registry().lock() {
            registry.register(100, name, move |_, _| {
                let Some(cache) = cache.upgrade() else {
                    return PurgeOutcome::Empty;
                };
                purge_prefix_cache(&cache)
            });
        }
    }
}

#[cfg(gpu_metal)]
#[derive(Clone, Debug, Default)]
struct DecoderRuntime {
    metal: Option<Arc<crate::MetalExecutor>>,
    cpu_weights_released: bool,
    /// Metal gather of the embedding verified byte for byte against the CPU at warmup: the
    /// resident prefill can then embed its chunks on the GPU.
    embed_gather_byte_exact: bool,
    /// Flint prompt cap derived from memory at the first prefill, see
    /// [`crate::runtime_flags::flint_prefill_max_tokens_override`].
    flint_prefill_cap: OnceLock<usize>,
}

#[cfg(gpu_metal)]
#[derive(Clone, Copy, Debug)]
struct GpuAllocSnapshot {
    allocated_bytes: u64,
    scratch_entries: usize,
    scratch_bytes: u64,
}

#[cfg(gpu_metal)]
struct GpuAllocTrace<'a> {
    executor: &'a crate::MetalExecutor,
    scope: &'static str,
    id: u64,
    before: GpuAllocSnapshot,
}

#[cfg(gpu_metal)]
impl GpuAllocTrace<'_> {
    fn capture(executor: &crate::MetalExecutor) -> Option<GpuAllocSnapshot> {
        let (scratch_entries, scratch_bytes) = match executor.scratch_buffer_stats() {
            Ok(stats) => stats,
            Err(error) => {
                stderrln!("gpu_alloc_trace event=error error={error}");
                return None;
            }
        };
        Some(GpuAllocSnapshot {
            allocated_bytes: executor.device().current_allocated_size(),
            scratch_entries,
            scratch_bytes,
        })
    }

    fn log(&self, event: &str, snapshot: GpuAllocSnapshot) {
        const MIB: f64 = 1_048_576.0;
        let delta_mb = (snapshot.allocated_bytes as f64 - self.before.allocated_bytes as f64) / MIB;
        stderrln!(
            "gpu_alloc_trace scope={} id={} event={event} allocated_bytes={} \
             allocated_mb={:.1} delta_mb={delta_mb:.1} scratch_entries={} \
             scratch_bytes={} scratch_mb={:.1}",
            self.scope,
            self.id,
            snapshot.allocated_bytes,
            snapshot.allocated_bytes as f64 / MIB,
            snapshot.scratch_entries,
            snapshot.scratch_bytes,
            snapshot.scratch_bytes as f64 / MIB,
        );
    }
}

#[cfg(gpu_metal)]
impl Drop for GpuAllocTrace<'_> {
    fn drop(&mut self) {
        if let Some(after) = Self::capture(self.executor) {
            self.log("after", after);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DecoderTensor {
    Dense(Tensor),
    LinearWeight(LinearWeight),
    ExpertLinearWeights {
        shape: Vec<usize>,
        weights: Vec<LinearWeight>,
    },
}

impl DecoderTensor {
    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Self::Dense(tensor) => tensor.shape(),
            Self::LinearWeight(weight) => weight.shape(),
            Self::ExpertLinearWeights { shape, .. } => shape,
        }
    }
}

impl From<Tensor> for DecoderTensor {
    fn from(value: Tensor) -> Self {
        Self::Dense(value)
    }
}

#[derive(Clone, Debug)]
struct DecoderLayer {
    input_norm: Tensor,
    attention: AttentionBlock,
    post_attention_norm: Option<Tensor>,
    mlp: Option<FeedForward>,
    parallel_moe: Option<FeedForward>,
    // NOTE: Present only on Gemma (double feed-forward norm); their
    // presence switches the forward to the Gemma wiring (post-attn + pre/post FFN).
    pre_feedforward_norm: Option<Tensor>,
    post_feedforward_norm: Option<Tensor>,
    pre_feedforward_norm_2: Option<Tensor>,
    post_feedforward_norm_1: Option<Tensor>,
    post_feedforward_norm_2: Option<Tensor>,
    layer_scalar: Option<Tensor>,
}

#[derive(Clone, Debug)]
enum AttentionBlock {
    Full(Box<FullAttention>),
    Linear(Box<LinearAttention>),
}

#[derive(Clone, Debug)]
struct FullAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Option<Linear>,
    o_proj: Linear,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rope_dims: Option<usize>,
    rope_frequency_dim: Option<usize>,
    value_norm: bool,
    // NOTE: Surcharge la base RoPE de la couche (Gemma 3 : locale vs globale) ;
    // `None` = base unique `config.rope_theta` (Qwen/Llama/Mistral, byte-identique).
    rope_theta: Option<f32>,
    // NOTE: RoPE position scale of the layer (linear rope_scaling of the Gemma 3
    // global layers >=4B); `None` = raw positions (byte-identical).
    rope_position_scale: Option<f32>,
    // NOTE: Attention window of the local layers (Gemma 3, flint); `None` =
    // full causal attention.
    sliding_window: Option<usize>,
    // NOTE: Learned per-head logit added once to the softmax
    // denominator, with no associated value (flint); `None` = standard softmax.
    sinks: Option<Tensor>,
    // NOTE: Couche NoPE (flint) : QK-RMSNorm sans rotation. Distinct de
    // `rope_theta = None`, qui retombe sur la base globale.
    no_rope: bool,
}

#[cfg(gpu_metal)]
impl FullAttention {
    fn materialize_metal_weight_buffers(&self, metal: &crate::MetalExecutor) -> Result<()> {
        let v_proj = self.resident_v_proj();
        let _ =
            metal.resolve_linear_weight_buffers(self.q_proj.weight(), "cpu_release_full_q_proj")?;
        let _ =
            metal.resolve_linear_weight_buffers(self.k_proj.weight(), "cpu_release_full_k_proj")?;
        let _ = metal.resolve_linear_weight_buffers(v_proj.weight(), "cpu_release_full_v_proj")?;
        let _ =
            metal.resolve_linear_weight_buffers(self.o_proj.weight(), "cpu_release_full_o_proj")?;
        let qkv_sources = [self.q_proj.weight(), self.k_proj.weight(), v_proj.weight()];
        if metal.concat_would_duplicate_affine_storage(&qkv_sources) {
            return Ok(());
        }
        match metal.resolve_concat_linear_weight_buffers(&qkv_sources, "cpu_release_full_qkv_proj")
        {
            Ok(_) | Err(InferError::Dimension(_)) => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn release_affine_cpu_data(&mut self, released: &mut Vec<(u64, usize)>) {
        self.q_proj.release_affine_cpu_data(released);
        self.k_proj.release_affine_cpu_data(released);
        if let Some(v_proj) = &mut self.v_proj {
            v_proj.release_affine_cpu_data(released);
        }
        self.o_proj.release_affine_cpu_data(released);
    }

    fn move_packed_to_metal_shared(&mut self, metal: &crate::MetalExecutor) -> Result<()> {
        self.q_proj.move_packed_to_metal_shared(metal)?;
        self.k_proj.move_packed_to_metal_shared(metal)?;
        if let Some(v_proj) = &mut self.v_proj {
            v_proj.move_packed_to_metal_shared(metal)?;
        }
        self.o_proj.move_packed_to_metal_shared(metal)
    }
}

#[cfg(gpu_metal)]
impl DecoderLayer {
    fn materialize_metal_weight_buffers(
        &mut self,
        metal: &crate::MetalExecutor,
        layer_index: Option<usize>,
    ) -> Result<()> {
        match &mut self.attention {
            AttentionBlock::Full(attention) => {
                attention.materialize_metal_weight_buffers(metal)?;
            }
            AttentionBlock::Linear(attention) => {
                attention.materialize_metal_weight_buffers(metal)?;
            }
        }
        if let Some(mlp) = &self.mlp {
            materialize_feed_forward_weight_buffers(metal, mlp, layer_index)?;
        }
        if let Some(parallel_moe) = &self.parallel_moe {
            materialize_feed_forward_weight_buffers(metal, parallel_moe, layer_index)?;
        }
        Ok(())
    }

    fn release_affine_cpu_data(&mut self, released: &mut Vec<(u64, usize)>) {
        match &mut self.attention {
            AttentionBlock::Full(attention) => attention.release_affine_cpu_data(released),
            AttentionBlock::Linear(attention) => attention.release_affine_cpu_data(released),
        }
        if let Some(mlp) = &mut self.mlp {
            mlp.release_affine_cpu_data(released);
        }
        if let Some(parallel_moe) = &mut self.parallel_moe {
            parallel_moe.release_affine_cpu_data(released);
        }
    }

    fn move_packed_to_metal_shared(&mut self, metal: &crate::MetalExecutor) -> Result<()> {
        match &mut self.attention {
            AttentionBlock::Full(attention) => {
                attention.move_packed_to_metal_shared(metal)?;
            }
            AttentionBlock::Linear(attention) => {
                attention.move_packed_to_metal_shared(metal)?;
            }
        }
        if let Some(mlp) = &mut self.mlp {
            mlp.move_packed_to_metal_shared(metal)?;
        }
        if let Some(parallel_moe) = &mut self.parallel_moe {
            parallel_moe.move_packed_to_metal_shared(metal)?;
        }
        Ok(())
    }
}

#[cfg(gpu_metal)]
fn materialize_feed_forward_weight_buffers(
    metal: &crate::MetalExecutor,
    feed_forward: &FeedForward,
    layer_index: Option<usize>,
) -> Result<()> {
    match feed_forward {
        FeedForward::Dense(mlp) => {
            let (gate_proj, up_proj, down_proj) = mlp.projections();
            for (weight, label) in [
                (gate_proj.weight(), "cpu_release_dense_gate"),
                (up_proj.weight(), "cpu_release_dense_up"),
                (down_proj.weight(), "cpu_release_dense_down"),
            ] {
                let _ = metal.resolve_linear_weight_buffers(weight, label)?;
            }
        }
        FeedForward::Moe(mlp) => {
            if let Some((router, experts, _, shared_expert, shared_gate)) = mlp.shared_metal_parts()
            {
                let _ = metal.resolve_moe_shared_weights_for_cpu_release(
                    router,
                    experts,
                    shared_expert,
                    shared_gate,
                    layer_index,
                )?;
            } else if let Some(parts) = mlp.gemma4_metal_parts() {
                let _ = metal.resolve_moe_routed_weights_for_cpu_release(
                    parts.router,
                    parts.experts,
                    layer_index,
                )?;
            } else if let Some((router, experts, _)) = mlp.metal_parts() {
                let _ = metal.resolve_moe_routed_weights_for_cpu_release(
                    router,
                    experts,
                    layer_index,
                )?;
            } else {
                return Err(InferError::Config(
                    "MoE cannot be materialized before CPU release".to_string(),
                ));
            }
        }
    }
    Ok(())
}

impl CausalDecoder {
    #[cfg(any(test, gpu_metal))]
    fn has_resident_linear_attention_layer(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| matches!(&layer.attention, AttentionBlock::Linear(_)))
    }

    /// Loads a decoder from a safetensors file.
    ///
    /// # Errors
    ///
    /// Returns an error if loading or construction fails.
    pub fn from_safetensors(path: impl AsRef<Path>, config: CausalDecoderConfig) -> Result<Self> {
        let sources = SnapshotSources::capture([path.as_ref()]);
        Ok(Self::from_tensors(load_f32_tensors(&path)?, config)?.with_snapshot_sources(sources))
    }

    /// Builds a decoder from dense tensors.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si des poids requis manquent ou sont invalides.
    pub fn from_tensors(
        tensors: HashMap<String, Tensor>,
        config: CausalDecoderConfig,
    ) -> Result<Self> {
        let tensors = tensors
            .into_iter()
            .map(|(name, tensor)| (name, DecoderTensor::Dense(tensor)))
            .collect();
        Self::from_decoder_tensors(tensors, config)
    }

    pub(crate) fn from_decoder_tensors(
        mut tensors: HashMap<String, DecoderTensor>,
        config: CausalDecoderConfig,
    ) -> Result<Self> {
        let prefix_align =
            crate::runtime_flags::prefix_align_for_model(uses_dense_bf16_gemm(&tensors));
        let embed_tokens = take_embedding_weight(&mut tensors, "embed_tokens.weight")?;
        if config.num_hidden_layers == 0 {
            return Err(InferError::Config(
                "decoder without hidden layers".to_string(),
            ));
        }
        let plan = Arc::new(ModelPlan::build(&config));
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_plan in plan.layers.iter().take(config.num_hidden_layers) {
            layers.push(DecoderLayer::from_tensors(
                &mut tensors,
                &config,
                layer_plan,
            )?);
        }
        let final_norm = take_dense(&mut tensors, "norm.weight")?;
        let lm_head = if crate::runtime_flags::decision_headless() {
            // NOTE: head of a null row, never run by a decision;
            // a stored head may have been read (optional spec) and is then dropped.
            tensors.remove("lm_head.weight");
            Linear::new(
                Tensor::from_vec(vec![1, final_norm.len()], vec![0.0; final_norm.len()])?,
                None,
            )?
        } else {
            linear_from(&mut tensors, "lm_head")?
        };
        // Strict contract of the sink models (flint): a loaded tensor that is
        // never assembled (e.g. `mlp.gate_proj.bias` on a MoE layer) would be
        // silently ignored. The other families keep their tolerance.
        if config.attention_sinks && !tensors.is_empty() {
            let mut leftovers = tensors.keys().cloned().collect::<Vec<_>>();
            leftovers.sort();
            return Err(InferError::Config(format!(
                "tensors loaded but not assembled: {leftovers:?}"
            )));
        }
        plan.log();
        Ok(Self {
            config,
            plan,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            mtp: None,
            mtp_draft_lm_head: None,
            #[cfg(all(gpu_metal, feature = "devtools"))]
            dflash: None,
            snapshot_sources: SnapshotSources::default(),
            trunk_hf_raw_norms: false,
            prefix_cache: Arc::new(Mutex::new(PrefixCache::default())),
            prefix_align,
            memory_guard: None,
            #[cfg(gpu_metal)]
            runtime: DecoderRuntime::default(),
        })
    }

    /// Effective alignment and minimum tail (tokens) of the prefill resumes
    /// of this model, `None` if alignment is off. The tail also covers the
    /// threshold of the resident extension (`SARAGOSSA_RUST_PREFIX_EXTEND_RESIDENT_MIN`),
    /// below which the extension would go through rows.
    #[must_use]
    pub fn prefix_resume_align(&self) -> Option<(usize, usize)> {
        let (align, tail) = self.prefix_align?;
        #[cfg(gpu_metal)]
        let tail = tail.max(crate::runtime_flags::prefix_extend_resident_min_tokens());
        Some((align, tail))
    }

    /// Attaches a memory guard to the resident allocations of this decoder.
    #[must_use]
    pub fn with_memory_guard(mut self, guard: MemoryGuard) -> Self {
        self.register_prefix_cache_purgeable();
        self.memory_guard = Some(guard);
        self
    }

    /// Embeds tokens and applies the optional embedding scale (Gemma `sqrt(hidden)`).
    ///
    /// # Errors
    ///
    /// Returns an error if the embedding fails.
    pub(in crate::decoder) fn embed_scaled(&self, token_ids: &[usize]) -> Result<Tensor> {
        #[cfg(gpu_metal)]
        if !self.embed_tokens.cpu_data_available() {
            let metal = self.forward_runtime().metal_executor().ok_or_else(|| {
                InferError::Config(
                    "CPU embedding freed without an available Metal executor".to_string(),
                )
            })?;
            return metal.embed_weight_tokens(
                &self.embed_tokens,
                token_ids,
                self.config.embed_scale.unwrap_or(1.0),
                self.config.is_qwen && qwen_embed_bf16_enabled(),
            );
        }
        let hidden = embed_weight_tokens(&self.embed_tokens, token_ids)?;
        let hidden = match self.config.embed_scale {
            Some(scale) => hidden.map(|value| value * scale),
            None => hidden,
        };
        Ok(recast_qwen_embedding(
            hidden,
            self.config.is_qwen,
            qwen_embed_bf16_enabled(),
        ))
    }

    /// Calcule les logits du prochain token sans cache.
    ///
    /// # Errors
    ///
    /// Returns an error if the forward fails.
    pub fn next_logits(&self, token_ids: &[usize]) -> Result<Tensor> {
        let runtime = self.forward_runtime();
        let mut hidden = self.embed_scaled(token_ids)?;
        for layer in &self.layers {
            hidden = layer.forward(&self.config, &hidden, runtime)?;
        }
        let final_state = rms_norm(&hidden, &self.final_norm, self.config.rms_eps)?;
        let logits = self.lm_head.forward_with_runtime(&final_state, runtime)?;
        self.finalize_logits(&logits)
    }

    /// Normed hidden states of the `rows` positions of a joint text decision.
    /// Full layers see the whole sequence, the gated-delta layers stay
    /// causal. No prefix cache or vocabulary head is used.
    ///
    /// # Errors
    /// Rejects out-of-contract sequences and non-Qwen3.5 architectures.
    #[cfg(feature = "decision")]
    pub fn decision_hidden(&self, token_ids: &[usize], rows: &[usize]) -> Result<Tensor> {
        self.decision_hidden_packed(&[(token_ids, rows)])?
            .pop()
            .ok_or_else(|| InferError::Config("decision without a sequence".into()))
    }

    /// [`Self::decision_hidden`] for several independent sequences, read
    /// in a single Metal prefill: the row-by-row layers (norms, MLP)
    /// read their weights once, each sequence keeps its positions, its
    /// gated-delta state and its attention. Same result, up to GEMM
    /// tiling noise, as separate calls; the CPU fallback chains them.
    ///
    /// # Errors
    /// Same as [`Self::decision_hidden`], for each sequence.
    #[cfg(feature = "decision")]
    pub fn decision_hidden_packed(
        &self,
        sequences: &[(&[usize], &[usize])],
    ) -> Result<Vec<Tensor>> {
        self.decision_rows(sequences, true)
    }

    /// Normed hidden states of all positions, usual causal mask
    /// (Clef: joint head on the backbone outputs), 16,384 tokens at most.
    ///
    /// # Errors
    /// Comme [`Self::decision_hidden`].
    #[cfg(feature = "decision")]
    pub fn decision_hidden_causal(&self, tokens: &[usize]) -> Result<Tensor> {
        let rows: Vec<usize> = (0..tokens.len()).collect();
        self.decision_rows(&[(tokens, &rows)], false)?
            .pop()
            .ok_or_else(|| InferError::Config("decision without a sequence".into()))
    }

    #[cfg(feature = "decision")]
    fn decision_rows(
        &self,
        sequences: &[(&[usize], &[usize])],
        noncausal: bool,
    ) -> Result<Vec<Tensor>> {
        let hidden_dim = self.final_norm.len();
        // The non-causal path is validated up to 2048 tokens; the causal one
        // up to Clef's default `max_length`.
        let limit = if noncausal { 2048 } else { 16_384 };
        if sequences.is_empty()
            || !self.config.is_qwen
            || !self.config.attn_output_gate
            || sequences.iter().any(|(tokens, rows)| {
                tokens.is_empty()
                    || tokens.len() > limit
                    || rows.iter().any(|&row| row >= tokens.len())
            })
        {
            return Err(InferError::Config(format!(
                "Qwen3.5 decision: 1 to {limit} tokens required"
            )));
        }
        // Seules les lignes lues par le readout passent par la norme finale.
        let normed = |data: &[f32], first: usize, rows: &[usize]| -> Result<Tensor> {
            let mut picked = Vec::with_capacity(rows.len() * hidden_dim);
            for &row in rows {
                let row = first + row;
                let slice = data
                    .get(row * hidden_dim..(row + 1) * hidden_dim)
                    .ok_or_else(|| {
                        InferError::Config("decision row outside the sequence".into())
                    })?;
                picked.extend_from_slice(slice);
            }
            let picked = Tensor::from_vec(vec![rows.len(), hidden_dim], picked)?;
            rms_norm(&picked, &self.final_norm, self.config.rms_eps)
        };
        let run = || {
            #[cfg(gpu_metal)]
            if self.resident_metal().is_some() {
                let tokens: Vec<usize> = sequences
                    .iter()
                    .flat_map(|(tokens, _)| tokens.iter().copied())
                    .collect();
                let lengths: Vec<usize> =
                    sequences.iter().map(|(tokens, _)| tokens.len()).collect();
                // A single sequence: usual path, without splitting.
                let prefill = || {
                    self.prefill_resident_cache_hidden_and_captures(
                        &tokens,
                        &[],
                        usize::MAX,
                        false,
                        0,
                    )
                };
                let (_, hidden, _) = if lengths.len() == 1 {
                    prefill()
                } else {
                    crate::metal_backend::with_decision_segments(&lengths, prefill)
                }?
                .ok_or_else(|| {
                    InferError::Config("resident decision prefill unavailable".into())
                })?;
                let data = match &hidden {
                    crate::metal_backend::PrefillKvRows::Owned(data) => data.as_slice(),
                    crate::metal_backend::PrefillKvRows::Shared(rows) => rows.as_slice(),
                    _ => return Err(InferError::Config("unexpected bf16 decision hidden".into())),
                };
                let mut first = 0;
                return sequences
                    .iter()
                    .map(|(tokens, rows)| {
                        let out = normed(data, first, rows);
                        first += tokens.len();
                        out
                    })
                    .collect();
            }
            let runtime = self.forward_runtime();
            sequences
                .iter()
                .map(|(tokens, rows)| {
                    let mut hidden = self.embed_scaled(tokens)?;
                    for layer in &self.layers {
                        hidden = layer.forward(&self.config, &hidden, runtime)?;
                    }
                    normed(hidden.data(), 0, rows)
                })
                .collect()
        };
        if noncausal {
            crate::runtime_flags::with_decision_noncausal(run)
        } else {
            run()
        }
    }

    /// Prefills the cache from already prepared embeddings.
    ///
    /// Qwen3-TTS prepares its inputs as a text+codec overlay; they do not
    /// come directly from `embed_tokens(token_id)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the embedding shape or the forward fails.
    pub fn prefill_cache_from_embeddings(
        &self,
        input_embeds: &Tensor,
    ) -> Result<(CausalDecoderCache, Tensor)> {
        let (seq, hidden_dim) = input_embeds.as_matrix()?;
        if seq == 0 {
            return Err(InferError::Dimension("empty prefix embeddings".to_string()));
        }
        let expected_hidden = self.final_norm.len();
        if hidden_dim != expected_hidden {
            return Err(InferError::Dimension(format!(
                "prefix embeddings expected hidden={expected_hidden}, got {hidden_dim}"
            )));
        }
        // NOTE: this entry point only serves TTS decoders. The TTS policy must
        // therefore follow the prefill whoever the caller is: a bf16 `QmmNaDequant`
        // here would break the identity with the single-row extension (qmv f32).
        let _qmm_scope = crate::runtime_flags::install_tts_qmm_na_dequant_scope(
            crate::runtime_flags::tts_qmm_na_dequant_enabled(),
        );
        let runtime = self.forward_runtime();
        let mut cache = self.empty_cache();
        let mut hidden = input_embeds.clone();
        for (layer_index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_prefill(
                &self.config,
                &hidden,
                &mut cache.layers[layer_index],
                0,
                runtime,
            )?;
        }
        cache.position = seq;
        let final_hidden = Tensor::row(hidden.last_row()?.to_vec())?;
        let final_state = rms_norm(&final_hidden, &self.final_norm, self.config.rms_eps)?;
        Ok((cache, final_state))
    }

    /// Advances the decoder by one position from an already prepared embedding.
    ///
    /// # Errors
    ///
    /// Returns an error if the embedding shape or the forward fails.
    pub fn next_state_from_embedding(
        &self,
        cache: &mut CausalDecoderCache,
        input_embed: &Tensor,
    ) -> Result<Tensor> {
        let (rows, hidden_dim) = input_embed.as_matrix()?;
        if rows != 1 {
            return Err(InferError::Dimension(format!(
                "decode embedding expected [1, hidden], got {:?}",
                input_embed.shape()
            )));
        }
        let expected_hidden = self.final_norm.len();
        if hidden_dim != expected_hidden {
            return Err(InferError::Dimension(format!(
                "decode embedding expected hidden={expected_hidden}, got {hidden_dim}"
            )));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(InferError::Dimension(format!(
                "cache layers={} incompatible with decoder layers={}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let position = cache.current_pos()?;
        let runtime = self.forward_runtime();
        let mut hidden = input_embed.clone();
        for (layer_index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_cached(
                &self.config,
                &hidden,
                &mut cache.layers[layer_index],
                position,
                runtime,
            )?;
        }
        cache.position += 1;
        rms_norm(&hidden, &self.final_norm, self.config.rms_eps)
    }

    /// Prepares the resident GPU arena to decode from embeddings (TTS).
    ///
    /// Returns `true` if the arena is ready (full resident decode applicable and
    /// KV seeded from the prefill); `false` otherwise (the caller stays on
    /// per-op via [`Self::next_state_from_embedding`]). Without the Metal feature,
    /// always returns `false`.
    ///
    /// # Errors
    ///
    /// Returns an error if kernel compilation, an allocation or a resident
    /// seed fails.
    pub fn setup_resident_decode_from_prefill(
        &self,
        cache: &mut CausalDecoderCache,
        max_steps: usize,
    ) -> Result<bool> {
        #[cfg(gpu_metal)]
        {
            // The embedding step (`next_resident_embedding_step`) only uses
            // the per-op runtime: out of scope for flint, no arena.
            if self.config.metal_unsupported_reason().is_some()
                || !self.supports_resident_full_decode()
            {
                return Ok(false);
            }
            // Greedy paths (TTS talker argmax, CPU reference DFlash loop) ->
            // exact f32 KV. The resident DFlash follows `resident_kv_bf16`.
            self.setup_resident_full_decode(cache, max_steps, 0, false)
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (cache, max_steps);
            Ok(false)
        }
    }

    /// Advances the decoder by one position from an embedding via the resident
    /// GPU decode (1 token = 1 command buffer) and returns the post-norm `final_state`.
    ///
    /// Returns `Ok(None)` if the resident path is not available (Metal executor or
    /// arena missing, or build without Metal) -> the caller falls back on
    /// [`Self::next_state_from_embedding`]. Requires a prior successful call to
    /// [`Self::setup_resident_decode_from_prefill`].
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la forme de l'embedding est invalide ou si un encodage
    /// Metal encoding fails.
    pub fn decode_step_resident_from_embedding(
        &self,
        cache: &mut CausalDecoderCache,
        embedding: &Tensor,
    ) -> Result<Option<Tensor>> {
        #[cfg(gpu_metal)]
        {
            match self.next_resident_embedding_step(cache, embedding, None)? {
                Some(crate::decoder::resident::ResidentEmbeddingOut::State(state)) => {
                    Ok(Some(state))
                }
                Some(_) => Err(InferError::Metal(
                    "resident embedding step: unexpected token".to_string(),
                )),
                None => Ok(None),
            }
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (cache, embedding);
            Ok(None)
        }
    }

    /// Advances the decoder by one step from an embedding via the resident GPU decode
    /// and directly returns the token = on-device greedy argmax of `head`
    /// (lm_head/supplied head). Matmul + argmax are fused in the command buffer of the
    /// step: no `final_state` readback, no CPU head matmul. Reserved for
    /// greedy heads WITHOUT suppression (TTS code_predictor); the head is resolved into
    /// Metal buffers internally (pointer cache).
    ///
    /// Returns `Ok(None)` if the resident path is not available (per-op fallback).
    ///
    /// # Errors
    ///
    /// Returns an error if the embedding shape is invalid, if the head has a
    /// bias or if a Metal encoding fails.
    pub fn decode_token_resident_from_embedding_head(
        &self,
        cache: &mut CausalDecoderCache,
        embedding: &Tensor,
        head: &crate::Linear,
    ) -> Result<Option<usize>> {
        #[cfg(gpu_metal)]
        {
            let Some(metal) = self.forward_runtime().metal_executor() else {
                return Ok(None);
            };
            let head_buffers = metal.resolve_linear_weight_buffers(head.weight(), "tts_cp_head")?;
            match self.next_resident_embedding_step(
                cache,
                embedding,
                Some(resident::ResidentEmbeddingHead::Greedy(&head_buffers)),
            )? {
                Some(crate::decoder::resident::ResidentEmbeddingOut::Token(token)) => {
                    Ok(Some(token))
                }
                Some(_) => Err(InferError::Metal(
                    "resident head step: unexpected state".to_string(),
                )),
                None => Ok(None),
            }
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (cache, embedding, head);
            Ok(None)
        }
    }

    /// Decodes an embedding and projects the head in the same command buffer.
    /// Seuls les logits sont relus ; le sampler CPU conserve son ordre de tirage.
    /// Returns `None` if the resident path is unavailable, without advancing the cache.
    ///
    /// # Errors
    /// Returns an error for a head with a bias or an invalid Metal encoding.
    pub fn decode_logits_resident_from_embedding_head(
        &self,
        cache: &mut CausalDecoderCache,
        embedding: &Tensor,
        head: &crate::Linear,
    ) -> Result<Option<Tensor>> {
        #[cfg(gpu_metal)]
        {
            if head.bias().is_some() {
                return Err(InferError::Config(
                    "resident head with bias not supported".into(),
                ));
            }
            let Some(metal) = self.forward_runtime().metal_executor() else {
                return Ok(None);
            };
            let buffers = metal.resolve_linear_weight_buffers(head.weight(), "tts_cp_head")?;
            match self.next_resident_embedding_step(
                cache,
                embedding,
                Some(resident::ResidentEmbeddingHead::Logits(&buffers)),
            )? {
                Some(resident::ResidentEmbeddingOut::Logits(logits)) => Ok(Some(logits)),
                Some(_) => Err(InferError::Metal(
                    "resident head step: logits missing".into(),
                )),
                None => Ok(None),
            }
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (cache, embedding, head);
            Ok(None)
        }
    }

    /// Decodes an embedding with the model head, and reads back state and logits.
    /// The TTS talker needs the state to bootstrap its code predictor.
    ///
    /// # Errors
    /// Returns an error for a head with a bias or an invalid Metal encoding.
    pub fn decode_state_logits_resident_from_embedding(
        &self,
        cache: &mut CausalDecoderCache,
        embedding: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        #[cfg(gpu_metal)]
        {
            if self.lm_head.bias().is_some() {
                return Err(InferError::Config(
                    "resident head with bias not supported".into(),
                ));
            }
            let Some(metal) = self.forward_runtime().metal_executor() else {
                return Ok(None);
            };
            let buffers =
                metal.resolve_linear_weight_buffers(self.lm_head.weight(), "tts_talker_head")?;
            match self.next_resident_embedding_step(
                cache,
                embedding,
                Some(resident::ResidentEmbeddingHead::StateLogits(&buffers)),
            )? {
                Some(resident::ResidentEmbeddingOut::StateLogits(state, logits)) => {
                    Ok(Some((state, self.finalize_logits(&logits)?)))
                }
                Some(_) => Err(InferError::Metal(
                    "resident head step: state/logits missing".into(),
                )),
                None => Ok(None),
            }
        }
        #[cfg(not(gpu_metal))]
        {
            let _ = (cache, embedding);
            Ok(None)
        }
    }

    /// Creates a "from scratch" resident cache (no prefix) to decode a
    /// short sequence entirely on the GPU from embeddings (TTS
    /// code_predictor). The arena is allocated once; reset it to zero between
    /// sequences with [`Self::reset_resident_decode_cache`].
    ///
    /// Returns `Ok(None)` if the resident decode is not applicable (build without
    /// Metal, or ineligible model).
    ///
    /// # Errors
    ///
    /// Returns an error if kernel compilation or an allocation fails.
    pub fn new_resident_decode_cache(
        &self,
        max_steps: usize,
    ) -> Result<Option<CausalDecoderCache>> {
        let mut cache = self.empty_cache();
        if self.setup_resident_decode_from_prefill(&mut cache, max_steps)? {
            Ok(Some(cache))
        } else {
            Ok(None)
        }
    }

    /// Resets a resident cache to zero for a new from-scratch decode: empties
    /// the resident KV of each full-attn layer (`len = 0`) and resets the position
    /// to 0. Reserved for full-attn decoders (the TTS code_predictor); the
    /// linear-attn states are not reset here.
    ///
    /// # Errors
    ///
    /// Returns an error if truncating a resident KV state fails.
    pub fn reset_resident_decode_cache(&self, cache: &mut CausalDecoderCache) -> Result<()> {
        #[cfg(gpu_metal)]
        for layer_cache in cache.layers.iter_mut() {
            if let Some(full) = layer_cache.full.as_mut() {
                full.truncate(0)?;
            }
        }
        cache.position = 0;
        cache.rope_delta = 0;
        cache.vision_positions = None;
        Ok(())
    }

    /// Active le runtime Metal pour les kernels de couche disponibles.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si Metal est indisponible ou si un kernel ne compile pas.
    #[cfg(gpu_metal)]
    pub fn with_metal_runtime(self) -> Result<Self> {
        self.with_metal_executor(crate::MetalExecutor::new()?)
    }

    /// Enables the Metal runtime with an already initialized executor.
    #[cfg(gpu_metal)]
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si la conversion single-copy d'un poids est invalide.
    pub fn with_metal_executor(mut self, mut executor: crate::MetalExecutor) -> Result<Self> {
        // The executor belongs to this decoder alone: lowering the NA u4 GEMM
        // floor here touches no other model. Learned sinks and an ungated
        // shared expert identify flint; Qwen and Gemma have neither.
        let flint = self.config.attention_sinks && self.config.ungated_shared_expert;
        // NOTE: ModelConfig supplies an embedding scale only for Gemma.
        // Gemma 2/3 already folded the gain offset into their loaded weights.
        if self.config.is_gemma4
            || (!self.config.is_qwen && !flint && self.config.embed_scale.is_some())
        {
            executor.gemma_ops = crate::runtime_flags::GemmaOps::resolve();
        } else if self.config.is_qwen && !flint {
            executor.qwen_ops = crate::runtime_flags::QwenOps::resolve();
        }
        // NOTE: on a MoE Qwen, the lowered floor applies to the whole executor,
        // MTP head seeding included (batch >= 32): no effect on the output,
        // the greedy verification stays exact; only acceptance may move.
        let family = if flint {
            crate::runtime_flags::SmallNaxFamily::Flint
        } else if self.config.is_qwen && self.config.num_experts.is_some() {
            crate::runtime_flags::SmallNaxFamily::QwenMoe
        } else {
            crate::runtime_flags::SmallNaxFamily::Other
        };
        if let Some(variant) = crate::runtime_flags::small_nax_gemm(family) {
            executor.enable_flint_small_nax_gemm();
            executor.set_small_nax_gemm_x4(variant == crate::runtime_flags::SmallNaxGemm::X4);
        }
        self.enable_single_copy_weights(&executor)?;
        if self.qwen_kv_nax_x3_shape().is_some() && crate::runtime_flags::qwen_kv_nax_x3_enabled() {
            for attention in self.full_attentions() {
                for linear in [&attention.k_proj, attention.resident_v_proj()] {
                    if let LinearWeight::AffineQuantized(weight) = linear.weight() {
                        executor.allow_qmm_na_u4_x3_weight(weight);
                    }
                }
            }
        }
        self.runtime.metal = Some(Arc::new(executor));
        Ok(self)
    }

    /// Full-attention layers of the target model (MTP head excluded).
    #[cfg(gpu_metal)]
    fn full_attentions(&self) -> impl Iterator<Item = &FullAttention> {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.attention {
                AttentionBlock::Full(attention) => Some(attention.as_ref()),
                AttentionBlock::Linear(_) => None,
            })
    }

    /// k/v shape to open to the NA u4 bf16x3 GEMM ([`qwen_kv_nax_x3_shape`]).
    #[cfg(gpu_metal)]
    fn qwen_kv_nax_x3_shape(&self) -> Option<(usize, usize)> {
        let kv_shapes = self
            .full_attentions()
            .map(|attention| attention.k_proj.weight().shape())
            .collect::<Vec<_>>();
        qwen_kv_nax_x3_shape(&self.config, &kv_shapes)
    }

    /// Rejects the per-op and speculative Metal paths for a model they do not
    /// know (flint): an explicit error rather than a wrong result.
    fn ensure_metal_supported(&self) -> Result<()> {
        match self.config.metal_unsupported_reason() {
            Some(reason) => Err(InferError::Config(format!(
                "Metal and speculative paths not supported for this model ({reason}): \
                 use the CPU backend"
            ))),
            None => Ok(()),
        }
    }

    #[cfg(gpu_metal)]
    fn enable_single_copy_weights(&mut self, metal: &crate::MetalExecutor) -> Result<()> {
        if !crate::runtime_flags::single_copy_weights_enabled() {
            return Ok(());
        }
        self.embed_tokens.move_packed_to_metal_shared(metal)?;
        for layer in &mut self.layers {
            layer.move_packed_to_metal_shared(metal)?;
        }
        self.lm_head.move_packed_to_metal_shared(metal)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.move_packed_to_metal_shared(metal)?;
        }
        if let Some(draft_lm_head) = &mut self.mtp_draft_lm_head {
            draft_lm_head.move_packed_to_metal_shared(metal)?;
        }
        Ok(())
    }

    /// Frees the per-layer CPU payloads then warms up the resident Metal path.
    ///
    /// The structural pass materializes all the individual and derived buffers
    /// of a layer before freeing its weights. The warmup then runs from
    /// the resident buffers, without making the two copies of the model coexist.
    ///
    /// # Errors
    ///
    /// Returns an error if Metal is absent or if the warmup fails.
    #[cfg(gpu_metal)]
    pub fn warmup_and_release_cpu_weights(&mut self, prompt: &[usize]) -> Result<usize> {
        let _warmup = crate::runtime_flags::StateSnapshotWarmup::enter();
        if self.runtime.cpu_weights_released {
            return Ok(0);
        }
        // Prefill CPU (flint) : ses poids CPU restent indispensables.
        if self.config.metal_unsupported_reason().is_some() {
            return Ok(0);
        }
        // CPU release is only proven byte-identical on dense
        // models. The default therefore stays dense-only; MoE only opens through
        // an explicit acceptance flag, while its GPU gates are qualified.
        if self.config.num_experts.unwrap_or(0) > 0
            && !crate::runtime_flags::free_cpu_weights_moe_enabled()
        {
            return Ok(0);
        }
        if prompt.is_empty() {
            return Err(InferError::Dimension(
                "empty prompt for CPU weight release".to_string(),
            ));
        }
        let metal = self.runtime.metal.clone().ok_or_else(|| {
            InferError::Config("CPU weight release without a Metal runtime".to_string())
        })?;
        metal.prepare_cpu_weight_release();
        let cpu_embedding = self.embed_scaled(prompt)?;
        let metal_embedding = metal.embed_weight_tokens(
            &self.embed_tokens,
            prompt,
            self.config.embed_scale.unwrap_or(1.0),
            self.config.is_qwen && qwen_embed_bf16_enabled(),
        )?;
        let release_embedding =
            self.embed_tokens.metal_release_byte_exact() && cpu_embedding == metal_embedding;
        if !release_embedding {
            stderrln!(
                "cpu_weights_release embedding kept: Metal gather not byte-identical to the CPU"
            );
        }

        let mut released = Vec::new();
        if release_embedding {
            self.embed_tokens.release_affine_cpu_data(&mut released);
        }
        self.runtime.embed_gather_byte_exact = release_embedding;
        self.materialize_and_release_cpu_weight_buffers(&metal, &mut released)?;
        self.runtime.cpu_weights_released = true;
        let _ = self.generate_greedy(prompt, 2)?;
        // The warmup generate_greedy just put `prompt` into the
        // prefix cache: a real run on the SAME prompt would hit exactly and
        // restore the linear-attn snapshot instead of a fresh prefill, a
        // non-byte-identical near-tie on a long prompt (this was the "divergent
        // md5 d62b5537" wrongly blamed on the MoE drop for 6 rounds).
        // We purge: the cache repopulates cleanly from the first real turn.
        self.clear_prefix_cache();

        let bytes = released
            .iter()
            .map(|(_, bytes)| *bytes)
            .fold(0usize, usize::saturating_add);
        let unique_weights = released
            .iter()
            .map(|(weight_id, _)| *weight_id)
            .collect::<std::collections::HashSet<_>>()
            .len();
        stderrln!(
            "cpu_weights_released mode=incremental bytes={bytes} payloads={} unique_weights={unique_weights}",
            released.len()
        );
        Ok(bytes)
    }

    #[cfg(gpu_metal)]
    fn materialize_and_release_cpu_weight_buffers(
        &mut self,
        metal: &crate::MetalExecutor,
        released: &mut Vec<(u64, usize)>,
    ) -> Result<()> {
        for (layer_index, layer) in self.layers.iter_mut().enumerate() {
            layer.materialize_metal_weight_buffers(metal, Some(layer_index))?;
            // A dense layer is no longer resolved from the CPU after this pass:
            // the unit buffers and the required concats are now retained.
            layer.release_affine_cpu_data(released);
        }
        let _ =
            metal.resolve_linear_weight_buffers(self.lm_head.weight(), "cpu_release_lm_head")?;
        self.lm_head.release_affine_cpu_data(released);
        if let Some(mtp) = &mut self.mtp {
            let _ = metal.resolve_linear_weight_buffers(mtp.fc.weight(), "cpu_release_mtp_fc")?;
            mtp.layer
                .attention
                .materialize_metal_weight_buffers(metal)?;
            // K|V concat for the MTP seeding (`mtp_seed_kv_rows`), to build while the
            // CPU payloads exist.
            if let Some(v_proj) = &mtp.layer.attention.v_proj {
                match metal.resolve_concat_linear_weight_buffers(
                    &[mtp.layer.attention.k_proj.weight(), v_proj.weight()],
                    "mtp_seed_kv_proj",
                ) {
                    Ok(_) | Err(InferError::Dimension(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            materialize_feed_forward_weight_buffers(metal, &mtp.layer.mlp, None)?;
            mtp.fc.release_affine_cpu_data(released);
            mtp.layer.attention.release_affine_cpu_data(released);
            mtp.layer.mlp.release_affine_cpu_data(released);
        }
        if let Some(draft_lm_head) = &mut self.mtp_draft_lm_head {
            let _ = metal.resolve_linear_weight_buffers(
                draft_lm_head.weight(),
                "cpu_release_mtp_draft_lm_head",
            )?;
            draft_lm_head.release_affine_cpu_data(released);
        }
        Ok(())
    }

    /// Estimated retained prompt state bytes. Count shared KV segments once.
    pub fn cached_prefix_bytes(&self) -> u64 {
        let cache = self.prefix_cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        cache
            .entries
            .iter()
            .map(|entry| entry.estimated_bytes_unseen(&mut seen))
            .fold(0, u64::saturating_add)
    }

    /// Empties the prefix cache. A warmup that populated it would change the
    /// path of the real run (prefix extension instead of a cold prefill,
    /// possible near-tie against AR).
    pub fn clear_prefix_cache(&self) {
        if let Ok(mut cache) = self.prefix_cache.lock() {
            cache.entries.clear();
        }
    }

    /// Loads an MTP head from a separate sidecar file, norms as
    /// stored. For the head detected by `ModelAssets` (sidecar or model
    /// shard), use [`Self::with_mtp_weights`].
    ///
    /// # Errors
    ///
    /// Returns an error if the sidecar is incomplete or incompatible.
    pub fn with_mtp_sidecar(self, path: impl AsRef<Path>) -> Result<Self> {
        self.with_mtp_head(path, MtpHeadSource::Sidecar)
    }

    /// Loads the MTP head detected by `ModelAssets`: path and origin
    /// (sidecar or model shard) travel together, so the norm convention
    /// follows the real source.
    ///
    /// # Errors
    ///
    /// Returns an error if no head is detected, or if it is incomplete or
    /// incompatible.
    pub fn with_mtp_weights(self, weights: &crate::MtpWeightsInfo) -> Result<Self> {
        let path = weights.path.as_ref().ok_or_else(|| {
            InferError::MissingWeight("MTP head (no sidecar or mtp.* shard)".to_string())
        })?;
        self.with_mtp_head(path, MtpHeadSource::of(weights))
    }

    pub(crate) fn with_trunk_hf_raw_norms(mut self, hf_raw: bool) -> Self {
        self.trunk_hf_raw_norms = hf_raw;
        self
    }

    #[cfg(test)]
    pub(crate) fn trunk_hf_raw_norms(&self) -> bool {
        self.trunk_hf_raw_norms
    }

    /// Loads an MTP head from `path`, a sidecar file or a model shard. When embedded in a raw transformers trunk,
    /// the dense head gets the same `1 + weight` norm offset as the trunk
    /// (kill-switch `SARAGOSSA_RUST_MTP_HF_NORM_OFFSET=0`).
    ///
    /// # Errors
    ///
    /// Returns an error if the head is incomplete or incompatible.
    fn with_mtp_head(mut self, path: impl AsRef<Path>, source: MtpHeadSource) -> Result<Self> {
        let hf_norm_offset = source == MtpHeadSource::Embedded
            && self.trunk_hf_raw_norms
            && crate::runtime_flags::mtp_hf_norm_offset_enabled();
        self.ensure_metal_supported()?;
        let sources = SnapshotSources::capture([path.as_ref()]);
        #[cfg(gpu_metal)]
        let context = self
            .runtime
            .metal
            .as_deref()
            .map_or_else(mtp::MtpLoadContext::cpu, mtp::MtpLoadContext::metal);
        #[cfg(not(gpu_metal))]
        let context = mtp::MtpLoadContext::cpu();
        #[cfg_attr(
            not(gpu_metal),
            expect(unused_mut, reason = "single-copy Metal seulement")
        )]
        let mut head = MtpHead::from_sidecar(
            &path,
            &self.config,
            self.final_norm.data().len(),
            &context,
            hf_norm_offset,
        )?;
        // The head arrives after the trunk's `enable_single_copy_weights`: without this
        // pass, its linears quantized at load time (fc, attention, shared
        // expert, router) kept a CPU copy with f32 scales on top of the
        // GPU copy. The scales go to bf16, which the kernels already
        // read. The experts are quantized directly in Metal.
        #[cfg(gpu_metal)]
        if let Some(metal) = self.runtime.metal.as_deref() {
            if crate::runtime_flags::single_copy_weights_enabled() {
                head.move_packed_to_metal_shared(metal)?;
            }
        }
        self.snapshot_sources.append(sources);
        self.mtp = Some(head);
        #[cfg(gpu_metal)]
        // NOTE: a sidecar draft head replaces this one afterwards; do not
        // quantize for nothing (0.64 GB and CPU time at load).
        if self.mtp_draft_lm_head.is_none()
            && crate::runtime_flags::mtp_draft_lm_head_u4_enabled()
            && crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_DRAFT_LM_HEAD").is_none()
        {
            if let Some(mut draft) = mtp::quantize_draft_lm_head_u4(&self.lm_head)? {
                if let Some(metal) = self.runtime.metal.as_deref() {
                    if crate::runtime_flags::single_copy_weights_enabled() {
                        draft.move_packed_to_metal_shared(metal)?;
                    }
                }
                self.mtp_draft_lm_head = Some(draft);
            }
        }
        Ok(self)
    }

    /// Loads the DFlash 2 drafter designated by `SARAGOSSA_RUST_DFLASH_DRAFT_DIR`
    /// (quantization `SARAGOSSA_RUST_DFLASH_QUANT_BITS`, u4 gs64 if absent:
    /// the configuration measured in phase 7). Without the variable, or at `0`, the
    /// decoder is returned unchanged: this is the kill-switch.
    ///
    /// # Errors
    ///
    /// Returns an error if the Metal runtime is absent, if the checkpoint is
    /// incompatible with `target` or if the requested quantization is invalid.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    pub fn with_dflash_draft_from_env(self, target: &crate::ModelConfig) -> Result<Self> {
        match crate::runtime_flags::dflash_draft_dir() {
            Some(dir) => self.with_dflash_draft_dir(target, dir),
            None => Ok(self),
        }
    }

    /// Like [`Self::with_dflash_draft_from_env`], but the drafter is also
    /// discovered: variable, `dflash/` subfolder of the model, then HF cache
    /// (see [`crate::devtools::resolve_dflash_draft`]). Logs the choice.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::with_dflash_draft_from_env`]. Explicit `dflash`
    /// mode also fails if no candidate can be loaded; `auto` may fall back to MTP.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    pub fn with_dflash_draft_auto(mut self, assets: &crate::ModelAssets) -> Result<Self> {
        let required = crate::runtime_flags::dflash_required();
        let env = crate::runtime_flags::env_var_os(crate::devtools::DFLASH_DRAFT_DIR_ENV);
        let hf_cache = crate::hf_resolve::hf_cache_dir_from_env();
        let found = crate::devtools::resolve_dflash_draft(
            &assets.model_dir,
            &assets.config,
            env.as_deref(),
            hf_cache.as_deref(),
        );
        let dense_bf16 = self.dense_bf16_mlp();
        let fallback = match found.dir.clone() {
            Some(_)
                if !required && !crate::devtools::dflash_beats_mtp(found.forced, dense_bf16) =>
            {
                stderrln!("saragossa {}", crate::devtools::DFLASH_SKIPPED_NOTE);
                "dflash: MTP is faster on this target"
            }
            Some(dir) => {
                stderrln!("saragossa {}", found.note);
                if found.forced {
                    self.load_dflash_draft_dir(&assets.config, dir)?;
                } else {
                    // Auto may fall back to MTP; explicit DFlash must load a candidate.
                    let config = &assets.config;
                    let loaded = crate::devtools::first_loadable(found.candidates(), |dir| {
                        self.load_dflash_draft_dir(config, dir.to_path_buf())
                    });
                    if let Some((dir, ())) = loaded {
                        if Some(dir) != found.dir.as_deref() {
                            stderrln!("saragossa DFlash: fallback drafter {}", dir.display());
                        }
                    }
                }
                "dflash: no loadable drafter found"
            }
            None => {
                stderrln!("saragossa {}", found.note);
                if env
                    .as_deref()
                    .is_some_and(crate::runtime_flags::dflash_draft_dir_is_off)
                {
                    "dflash: disabled"
                } else {
                    "dflash: no drafter found"
                }
            }
        };
        if self.dflash_draft().is_some() {
            stderrln!("saragossa speculation: dflash");
        } else if required {
            return Err(InferError::Config(format!(
                "speculation mode dflash requires a loadable drafter ({fallback}); \
                 use --draft-model PATH or [speculation] draft_model = \"PATH\", \
                 or select --speculation auto to allow fallback"
            )));
        } else {
            stderrln!("saragossa speculation: mtp ({fallback})");
        }
        Ok(self)
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn with_dflash_draft_dir(
        mut self,
        target: &crate::ModelConfig,
        dir: std::path::PathBuf,
    ) -> Result<Self> {
        self.load_dflash_draft_dir(target, dir)?;
        Ok(self)
    }

    #[cfg(all(gpu_metal, feature = "devtools"))]
    fn load_dflash_draft_dir(
        &mut self,
        target: &crate::ModelConfig,
        dir: std::path::PathBuf,
    ) -> Result<()> {
        self.ensure_metal_supported()?;
        let metal = self.runtime.metal.as_deref().ok_or_else(|| {
            InferError::Config("drafter DFlash : runtime Metal requis".to_string())
        })?;
        let quant = if crate::runtime_flags::env_var("SARAGOSSA_RUST_DFLASH_QUANT_BITS").is_none() {
            Some(crate::DFlashQuant {
                group_size: 64,
                bits: 4,
            })
        } else {
            crate::DFlashQuant::from_env()?
        };
        self.dflash = Some(
            crate::devtools::dflash::load_dflash_draft_weights_with_runtime(
                target,
                dir,
                quant,
                ForwardRuntime::metal(metal),
            )?,
        );
        if crate::runtime_flags::state_snapshot_dir().is_some()
            || state_snapshot::persistent::enabled()
        {
            if let Some(draft) = &self.dflash {
                self.snapshot_sources.append(draft.snapshot_sources.clone());
            }
        }
        Ok(())
    }

    /// DFlash drafter loaded by `with_dflash_draft_from_env`, if any.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    pub fn dflash_draft(&self) -> Option<&crate::DFlashDraft> {
        self.dflash.as_ref()
    }

    /// Loads a logits projection dedicated to the MTP drafts.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur si le sidecar est incomplet ou incompatible.
    pub fn with_mtp_draft_lm_head_sidecar(mut self, path: impl AsRef<Path>) -> Result<Self> {
        self.ensure_metal_supported()?;
        let sources = SnapshotSources::capture([path.as_ref()]);
        #[cfg(gpu_metal)]
        let context = self
            .runtime
            .metal
            .as_deref()
            .map_or_else(mtp::MtpLoadContext::cpu, mtp::MtpLoadContext::metal);
        #[cfg(not(gpu_metal))]
        let context = mtp::MtpLoadContext::cpu();
        self.mtp_draft_lm_head = Some(mtp::load_mtp_draft_lm_head(
            &path,
            self.final_norm.data().len(),
            &context,
        )?);
        self.snapshot_sources.append(sources);
        Ok(self)
    }

    fn mtp_draft_lm_head(&self) -> &Linear {
        match self.mtp_draft_lm_head.as_ref() {
            Some(head) => head,
            None => &self.lm_head,
        }
    }

    /// Runtime of the per-op and speculative paths: CPU for a model that their
    /// kernels do not know (flint), which uses Metal only through
    /// [`Self::resident_metal`].
    fn forward_runtime(&self) -> ForwardRuntime<'_> {
        #[cfg(gpu_metal)]
        if let Some(metal) = self
            .resident_metal()
            .filter(|_| self.config.metal_unsupported_reason().is_none())
        {
            return ForwardRuntime::metal(metal);
        }
        ForwardRuntime::cpu()
    }

    /// Executor of the resident prefill and the full resident decode, the only
    /// Metal paths covering flint. Identical to
    /// `forward_runtime().metal_executor()` for the other models.
    #[cfg(gpu_metal)]
    fn resident_metal(&self) -> Option<&crate::MetalExecutor> {
        self.runtime.metal.as_deref()
    }

    #[cfg(gpu_metal)]
    fn trace_gpu_alloc_scope(&self, scope: &'static str) -> Option<GpuAllocTrace<'_>> {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT_ID: AtomicU64 = AtomicU64::new(1);

        if !trace_gpu_alloc_enabled() {
            return None;
        }
        let executor = self.resident_metal()?;
        let before = GpuAllocTrace::capture(executor)?;
        let trace = GpuAllocTrace {
            executor,
            scope,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            before,
        };
        trace.log("before", before);
        Some(trace)
    }

    /// Purge scope of the Metal scratch. `resident_metal` and not
    /// `forward_runtime`: the flint resident prefill allocates its scratch on
    /// this executor while its per-op runtime is the CPU; without a scope, this
    /// scratch was never made volatile nor capped.
    #[cfg(gpu_metal)]
    fn scratch_buffer_scope(&self) -> Option<impl Drop + '_> {
        self.resident_metal()
            .map(crate::MetalExecutor::scratch_buffer_scope)
    }

    /// Test Metal scratch: `(entries, bytes, passes of the purge scope)`.
    ///
    /// # Errors
    ///
    /// Returns an error without a Metal executor or if the cache is poisoned.
    #[cfg(all(test, gpu_metal))]
    pub(crate) fn scratch_stats_for_test(&self) -> Result<(usize, u64, usize)> {
        let metal = self
            .resident_metal()
            .ok_or_else(|| InferError::Metal("executor Metal absent".to_string()))?;
        let (entries, bytes) = metal.scratch_buffer_stats()?;
        Ok((entries, bytes, metal.scratch_releases_for_test()))
    }

    /// Creates an empty K/V cache for this decoder.
    #[must_use]
    pub fn empty_cache(&self) -> CausalDecoderCache {
        CausalDecoderCache {
            layers: vec![LayerKvCache::default(); self.layers.len()],
            position: 0,
            rope_delta: 0,
            vision_positions: None,
            #[cfg(gpu_metal)]
            resident: None,
        }
    }

    /// Advances the decoder by one token, feeding the K/V cache.
    ///
    /// # Errors
    ///
    /// Returns an error if the cached forward fails.
    pub fn next_logits_cached(
        &self,
        cache: &mut CausalDecoderCache,
        token_id: usize,
    ) -> Result<Tensor> {
        let final_state = self.next_final_state_cached(cache, token_id)?;
        self.logits_from_final_state(&final_state)
    }
}

fn bf16_round_f32(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounding = 0x7fff_u32 + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(rounding) & 0xffff_0000)
}

fn recast_qwen_embedding(hidden: Tensor, is_qwen: bool, enabled: bool) -> Tensor {
    if is_qwen && enabled {
        hidden.map(bf16_round_f32)
    } else {
        hidden
    }
}
