//! Pure Rust inference engine for Apple Silicon: LLM, Whisper STT and Qwen3 TTS.
//! Metal kernels through metal-rs, with CPU reference and fallback paths.

#![deny(unsafe_code)]
// A panic in the engine aborts its caller, so the compiler forbids
// `unwrap()` in production code to force error propagation.
// Tests keep `unwrap()`, exempted by `cfg_attr(test, …)`.
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

#[macro_use]
mod diagnostic;

pub mod activation;
pub mod assets;
#[cfg(any(feature = "stt", feature = "diar"))]
mod audio_attention;
#[cfg(any(feature = "tts", feature = "denoise", all(test, feature = "stt")))]
mod audio_resample;
pub mod catalog;
pub mod chat_template;
#[cfg(any(test, gpu_metal))]
mod chrome_trace;
pub mod config;
#[cfg(gpu_metal)]
pub(crate) mod decode_resident;
pub mod decoder;
#[cfg(feature = "denoise")]
pub mod denoise;
#[cfg(feature = "devtools")]
pub mod devtools;
#[cfg(any(gpu_metal, feature = "devtools"))]
#[path = "devtools/dflash.rs"]
pub mod dflash;
// Exercise the selector on CPU-only builds too.
#[cfg(all(test, not(gpu_metal)))]
#[path = "decode_resident/flash_next/dflash/width.rs"]
mod dflash_width;
#[cfg(feature = "diar")]
pub mod diarization;
pub mod embedding;
pub mod error;
#[cfg(test)]
mod golden;
pub mod guided;
#[cfg(any(test, all(gpu_metal, feature = "devtools")))]
#[path = "hf_cache.rs"]
pub(crate) mod hf_resolve;
pub mod linear;
pub mod linear_attention;
pub mod memory_guard;
#[cfg(gpu_metal)]
pub mod metal_backend;
#[cfg(all(test, not(gpu_metal)))]
#[path = "metal_backend/dimensions.rs"]
mod metal_dimensions;
pub mod mlp;
#[cfg(all(test, not(gpu_metal)))]
#[path = "metal_backend/ops/moe/oracle.rs"]
mod moe_decode_oracle;
pub mod norm;
pub mod olala_chat;
#[cfg(all(test, not(gpu_metal)))]
#[path = "decode_resident/olala/decode_limits.rs"]
mod olala_decode_limits;
pub mod olala_ref;
#[cfg(feature = "tts")]
mod ops {
    pub(crate) mod cpu;
}
pub mod quantization;
pub mod qwen4_exp;
pub mod qwen4_generation;
pub mod qwen4_tokenizer;
#[cfg(all(gpu_metal, feature = "devtools"))]
pub use decode_resident::{dflash_qwen4_ids, Qwen4DFlashStats};
#[cfg(gpu_metal)]
pub use decode_resident::{greedy_qwen4_ids, speculative_qwen4_ids, Qwen4GreedyRun};
pub mod qwen_loader;
pub(crate) mod rope;
pub mod runtime;
pub mod runtime_flags;
pub mod runtime_preset;
pub mod safetensor;
pub mod sampling;
pub mod spec_route;
#[doc(hidden)]
pub mod sse;
pub mod tensor;
#[cfg(feature = "embed")]
pub mod text_embedder;
pub mod thermal_guard;
pub mod tokenizer;
#[cfg(feature = "tts")]
pub mod tts;
#[cfg(feature = "tts")]
pub mod tts_clone;
#[cfg(feature = "tts")]
pub(crate) mod tts_codec;
#[cfg(gpu_metal)]
#[cfg(feature = "tts")]
pub(crate) mod tts_codec_gpu;
#[cfg(feature = "tts")]
pub mod tts_mimi;
#[cfg(feature = "tts")]
pub mod tts_speaker;
#[cfg(feature = "vision")]
pub mod vision;
#[cfg(not(feature = "vision"))]
pub(crate) mod vision;
#[cfg(feature = "stt")]
pub mod whisper;
#[doc(hidden)]
#[cfg(any(
    feature = "stt",
    feature = "tts",
    feature = "diar",
    feature = "denoise"
))]
pub mod wire_audio;

#[cfg(test)]
pub(crate) mod test_support;

#[cfg(all(test, gpu_metal))]
pub(crate) use metal_backend::tests::oracle;
#[cfg(all(test, not(gpu_metal)))]
#[path = "metal_backend/tests/oracle.rs"]
pub(crate) mod oracle;
#[cfg(all(test, not(gpu_metal)))]
#[path = "metal_backend/prefill/admission.rs"]
mod prefill_admission;
#[cfg(all(test, not(gpu_metal)))]
#[path = "decode_resident/flash_next/prefill_profile.rs"]
mod prefill_profile;
#[cfg(all(test, not(all(gpu_metal, feature = "devtools"))))]
#[path = "decode_resident/flash_next/profile/intervals.rs"]
mod profile_intervals;

pub use activation::{gelu, gelu_tanh, silu};
pub use assets::{ModelAssets, MtpWeightsInfo};
pub use catalog::WeightCatalog;
pub use chat_template::{
    qwen_assistant_history_content, render_flint_chat, render_gemma4_chat, render_gemma_chat,
    render_qwen_chatml, ChatTemplateMessage, GEMMA4_END_OF_TURN, GEMMA4_START_OF_TURN,
    GEMMA_END_OF_TURN, GEMMA_START_OF_TURN, QWEN_EMPTY_THINK_BLOCK, QWEN_IM_END, QWEN_IM_START,
};
pub use config::{ModelConfig, QuantConfig, RawModelConfig, RopeScalingConfig};
pub use decoder::{
    force_resident_full_linear_decode, CausalDecoder, CausalDecoderCache, CausalDecoderConfig,
    CausalDecoderPromptMetalSnapshot, CausalDecoderPromptState, GenerationOptions,
    GenerationOutput, GenerationTimings, RopeStyle, SpeculativeOutput, SpeculativeStats,
    TokenLogprob,
};
#[cfg(all(gpu_metal, feature = "devtools"))]
pub use decoder::{ResidentLinearXrayLayerDiff, ResidentLinearXrayReport};
#[cfg(feature = "devtools")]
pub use devtools::{
    load_dflash_draft_for_target, load_dflash_draft_weights_for_target,
    load_dflash_draft_weights_quantized, DFlashAttentionWeights, DFlashCodebook, DFlashConv,
    DFlashDraft, DFlashDraftInfo, DFlashDraftLayer, DFlashQuant, DFlashSelector,
};
pub use embedding::{embed_tokens, embed_weight_tokens, EmbeddingWeight};
pub use error::{InferError, Result};
pub use guided::{JsonTokenCatalog, JsonTokenConstraint, TokenConstraint};
pub use linear::{Linear, LinearWeight};
pub use memory_guard::{
    ensure_process_memory_pressure_watcher, process_memory_guard, process_purge_registry,
    MemoryGuard, MemoryGuardError, MemoryLimits, MemoryPressureLevel, MemoryProjection,
    MemoryReservation, PurgeOutcome, PurgePressure, PurgeRegistry, PurgeReport,
};
#[cfg(gpu_metal)]
pub use metal_backend::{set_scratch_engine, MetalExecutor};
pub use mlp::{Activation, FeedForward, GatedMlp, MoeMlp, RouterScore};
pub use norm::{layer_norm, rms_norm};
#[cfg(gpu_metal)]
pub use quantization::DenseBf16Tensor;
pub use quantization::{dequantize_affine_u32, AffineQuantizedTensor};
pub use quantization::{MicroMode, MicroQuantizedTensor};
pub use qwen_loader::{
    load_causal_decoder, load_causal_decoder_from_shards, load_causal_decoder_with_memory_guard,
    load_qwen_causal_decoder, load_qwen_causal_decoder_from_shards,
    load_qwen_causal_decoder_from_shards_with_memory_guard,
    load_qwen_causal_decoder_with_memory_guard, verify_decoder_contract,
    verify_decoder_contract_from_shards, verify_qwen_decoder_contract,
    verify_qwen_decoder_contract_from_shards, DecoderContract, QwenDecoderContract,
};
#[cfg(gpu_metal)]
pub use qwen_loader::{
    load_causal_decoder_for_metal, load_causal_decoder_for_metal_with_memory_guard,
};
pub use runtime::ForwardRuntime;
pub use runtime_flags::{
    decode_max_tokens_per_s, gpu_share, parse_gpu_share, parse_max_tok_s,
    set_decode_max_tokens_per_s, set_gpu_duty_share, set_gpu_share,
};
#[allow(deprecated)]
pub use runtime_preset::apply_runtime_preset_for_model_dir;
pub use runtime_preset::{
    initialize_kernel_environment, runtime_preset_for_model_dir, KernelProfile, RuntimePreset,
};
pub use safetensor::{load_f32_tensor, load_f32_tensors, load_float_tensor, load_float_tensors};
pub use sampling::{argmax, sample_token, sample_token_top_k_top_p, softmax, DeterministicSampler};
pub use tensor::Tensor;
#[cfg(feature = "embed")]
pub use text_embedder::{TextEmbedError, TextEmbedder, DEFAULT_TEXT_EMBED_REPO, TEXT_EMBED_DIM};
pub use tokenizer::RustTokenizer;
#[cfg(feature = "tts")]
pub use tts::{
    TtsAssets, TtsCodecCatalog, TtsForwardOutput, TtsModel, TtsModelConfig, TtsModelKind,
    TtsPayloadSummary, TtsStopReason, TtsSynthesisOutput, TtsTalkerCatalog,
};
#[cfg(feature = "stt")]
pub use whisper::{
    log_mel_spectrogram, WhisperConfig, WhisperDecoder, WhisperEncoder, WhisperModel,
    WhisperSegment, WhisperStream, WhisperStreamUpdate, WhisperTranscript,
};
#[cfg(feature = "decision")]
pub mod decision;

/// Encodes a digest as lowercase hexadecimal.
///
/// `sha2` 0.11 returns a `hybrid_array::Array` without `LowerHex`: this explicit
/// format keeps the historical byte-by-byte `{:x}` encoding.
pub(crate) fn hex(digest: impl AsRef<[u8]>) -> String {
    digest
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
