//! Kernels Metal pilotés en Rust pour le backend GPU expérimental.

use crate::{
    AffineQuantizedTensor, EmbeddingWeight, GatedMlp, InferError, Linear, LinearWeight, Result,
    Tensor,
};
use metal::foreign_types::ForeignTypeRef;
use metal::objc::runtime::{sel_registerName, Object, Sel};
use metal::{
    Buffer, BufferRef, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLCommandBufferStatus, MTLPurgeableState, MTLResourceOptions, MTLSize, NSUInteger,
};
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

const MATMUL_KERNELS: &str = include_str!("../kernels.metal");
#[cfg(gpu_metal)]
const STEEL_ATTENTION_KERNELS: &str =
    include_str!(concat!(env!("OUT_DIR"), "/steel_attention.metal"));
#[cfg(gpu_metal)]
const STEEL_ATTN_F32_BQ32_BK32_BD64: &str =
    "steel_attention_float32_bq32_bk32_bd64_wm4_wn1_maskfloat32";
const STEEL_CAUSAL_ATTN_D256_F32_BQ32_BK64_BD64X4: &str =
    "steel_attention_float32_bq32_bk64_bd64x4_wm4_wn1_causal_d256";
const STEEL_SINK_ATTN_D128_F32: &str = "steel_attention_float32_bq32_bk16_bd128_wm4_wn1_sinks";
const STEEL_SINK_ATTN_D128_KV_BF16: &str =
    "steel_attention_float32_bq32_bk16_bd128_wm4_wn1_sinks_kvbf16";
#[cfg(gpu_metal)]
const STEEL_ATTENTION_NAX_KERNELS: &str = include_str!("../../assets/steel_attention_nax.metal");
const GATED_DELTA_NAX_KERNELS: &str = include_str!("../../assets/gated_delta_nax.metal");
const GATED_DELTA_NAX_HK16_HV32: &str = "gated_delta_fused_nax_f32_dk128_dv128_hk16_hv32_c16";
const GATED_DELTA_NAX_HK16_HV48: &str = "gated_delta_fused_nax_f32_dk128_dv128_hk16_hv48_c16";
const MAX_MOE_TOP_K: usize = 16;
pub(crate) const MAX_SAMPLER_TOP_K: usize = 32;
const FAST_QMV_GROUP_SIZE: usize = 64;
const QMM_NA_GS128_GROUP_SIZE: usize = 128;
const FAST_QMV_BITS: usize = 4;
/// Lignes par tuile (un seul expert) des kernels MoE groupés tuilés.
const MOE_COOP_TILED_BM: usize = 32;
/// Lignes par tuile des kernels MoE groupés 16 × 32.
const MOE_COOP_TILE_M: usize = 16;
const FAST_QMV_U2_BITS: usize = 2;
const FAST_QMV_U3_BITS: usize = 3;
const FAST_QMV_U5_BITS: usize = 5;
const FAST_QMV_U6_BITS: usize = 6;
/// Synchronisé avec `U6_QMM_MAX_BATCH` pour découper les lots sans dépassement.
const U6_QMM_BATCH_TILE: usize = 8;

mod attention;
mod attention_checks;
mod micro;
mod na_exact;
pub(crate) use attention_checks::check_threadgroup_size;
mod barriers;
mod buffers;
mod byte_helpers;
mod core;
mod eligibility;
mod flags;
mod kernel_timing;
mod lightbatch_duo;
mod lightbatch_multi;
mod linear_attention;
mod memory;
mod state_snapshot;
pub(crate) use state_snapshot::LinearSnapshotLayout;
mod linear_attention_encode;
pub(super) use linear_attention_encode::LinearAttnBatchLayout;
mod lm_head;
mod matmul;
#[cfg(feature = "decision")]
pub(crate) use matmul::DENSE_BF16_GEMM_MIN_BATCH;
mod matmul_align64;
mod matmul_encode;
mod matmul_resident;
mod matmul_select;
mod matmul_weight;
mod moe;
mod moe_encode;
#[cfg(test)]
pub(crate) use self::moe_encode::{force_next_topk, forced_topk_pending, take_last_topk_indices};
mod moe_na;
mod moe_shared;
mod moe_slot_order;
pub(crate) mod mtp_control;
mod mtp_seed;
mod shared_rows;
pub(crate) use self::mtp_seed::{MtpPrefillSeed, MtpSeedStates, MtpSeedWeights};
pub(crate) use self::shared_rows::{
    allocation_identity, InPlaceClaim, PrefillKvRows, SharedBf16Rows, SharedF32Rows, SharedRows,
};
mod na_gemm;
mod nax_rows;
pub(crate) use self::nax_rows::{NaxRowsAttention, NaxRowsBuffers, NaxRowsDispatch};
mod pipelines;
#[cfg(test)]
pub(crate) use self::flags::with_metal_fast_math_override;
pub use self::pipelines::compile_options;
mod prefill;
#[cfg(test)]
pub(crate) use self::eligibility::with_qmm_skinny_min_batch_override;
#[cfg(test)]
pub(crate) use self::flags::qmm_na_u4_x3_dispatches_for_test;
#[cfg(test)]
pub(crate) use self::flags::with_flint_moe_coop_override;
#[cfg(test)]
pub(crate) use self::flags::with_flint_moe_coop_tiled_override;
#[cfg(test)]
pub(crate) use self::flags::with_moe_coop_override;
#[cfg(test)]
pub(crate) use self::flags::with_qmm_na_u4_min_dim_override;
#[cfg(test)]
pub(crate) use self::flags::MMAP_WEIGHT_VIEWS;
#[cfg(test)]
pub(crate) use self::matmul::with_concat_vram_fraction_override;
#[cfg(test)]
pub(crate) use self::moe_na::moe_coop_tiled_trace_for_test;
#[cfg(test)]
pub(crate) use self::prefill::routed_coop_trace_for_test;
#[cfg(feature = "decision")]
pub(crate) use self::prefill::with_decision_segments;
#[cfg(test)]
pub(crate) use self::prefill::with_prefill_kv_layout_override;
pub(crate) use self::prefill::with_prefill_kv_reserve;
#[cfg(test)]
pub(crate) use self::prefill::{with_router_capture, RouterCapture};
mod profiling;
pub(crate) mod rope;
mod scratch;
// Fondation du K/V sparse : seuls ses tests l'utilisent avant A2 (hors
// `checked_buffer`, allocation vérifiée partagée).
mod bf16_encode;
#[cfg_attr(not(test), expect(dead_code, reason = "branché en A2"))]
mod sparse;
pub(crate) use self::sparse::checked_buffer;
#[cfg(test)]
pub(crate) mod tests;
#[cfg_attr(not(test), expect(dead_code, reason = "branché en A2"))]
mod transfer;
// Arbre de vérification DFlash : construit par la boucle DFlash (devtools).
#[cfg_attr(
    not(any(feature = "devtools", test)),
    expect(dead_code, reason = "arbre construit par la boucle DFlash (devtools)")
)]
mod verify_tree;
#[cfg(any(feature = "stt", feature = "diar"))]
#[cfg_attr(not(feature = "stt"), allow(dead_code))]
mod whisper_encode;

pub(crate) use self::barriers::command_buffer_gpu_ns;
#[doc(hidden)]
pub use self::barriers::dump_commit_components;
pub(crate) use self::barriers::{
    commit_and_wait, commit_and_wait_with, commit_nonblocking, duty_pause,
    install_dispatch_barrier_scope, post_dispatch_barrier, wait_for_completion, EncoderEndGuard,
};
pub(crate) use self::byte_helpers::read_u16_buffer;
#[cfg(any(feature = "tts", feature = "denoise"))]
pub(crate) use self::byte_helpers::shared_f32_buffer;
pub(crate) use self::byte_helpers::{read_f32_buffer, read_f32_buffer_at, read_u32_buffer};
pub(crate) use self::byte_helpers::{write_f32_buffer, write_u16_buffer_at, write_u8_buffer};
use self::core::*;
#[cfg(feature = "devtools")]
pub(crate) use self::eligibility::dflash_skinny_bf16;
#[cfg(any(feature = "devtools", test))]
pub(crate) use self::eligibility::install_qmm_skinny_bf16_scope;
pub(crate) use self::eligibility::{row_exact_scope, with_row_exact_matmuls};
pub(crate) use self::flags::resident_concurrent_enabled;
#[cfg(test)]
pub(crate) use self::flags::with_na_exact_variant;
pub(crate) use self::lightbatch_duo::{
    begin_expert_indices_collection, take_expert_indices_collection, DuoSampleParams,
};
#[cfg(feature = "devtools")]
pub(crate) use self::linear_attention::linear_tree_journal_refusal;
#[cfg(all(test, feature = "devtools"))]
pub(crate) use self::linear_attention::{linear_tree_refusal, LinearTreeShape};
#[cfg(gpu_metal)]
pub(crate) use self::matmul::take_concat_profile;
#[cfg(any(feature = "stt", feature = "diar"))]
pub(crate) use self::matmul::whisper_bf16_gemm_enabled;
#[cfg(any(feature = "stt", feature = "diar"))]
pub(crate) use self::matmul::whisper_decode_attn_bf16_enabled;
pub(crate) use self::matmul::whisper_decode_bf16_qmv_enabled;
#[cfg(test)]
pub(crate) use self::na_exact::NA_EXACT_MIN_BATCH;
use self::na_gemm::NA_GEMM_SRC;
#[cfg(test)]
use self::pipelines::KernelSources;
#[cfg(any(feature = "tts", feature = "denoise"))]
pub(crate) use self::pipelines::{compile_library, pipeline};
#[doc(hidden)]
pub use self::profiling::{
    decode_profile_dispatch_shapes_snapshot, decode_profile_dispatch_sites_snapshot,
    decode_profile_gpu_ns, decode_profile_snapshot, DispatchProfileShape, DispatchProfileSite,
};
pub(crate) use self::profiling::{profile_dispatch, profile_dispatch_shape, trace_dispatch_path};
pub(crate) use self::scratch::install_scratch_namespace;
pub use self::scratch::set_scratch_engine;
#[cfg(test)]
pub(crate) use self::verify_tree::with_verify_strict_override;
pub(crate) use self::verify_tree::{
    install_request_greedy_scope, install_verify_greedy_scope, install_verify_tree_scope,
    request_greedy, verify_rows_nax_allowed, verify_strict_active, verify_tree, VerifyTree,
};

/// Dispatches qmv-T encodés sur ce thread (oracles du mode strict).
#[cfg(test)]
pub(crate) fn qmvt_dispatches_for_test() -> usize {
    matmul_encode::QMVT_DISPATCHES.with(std::cell::Cell::get)
}
#[cfg(feature = "stt")]
pub(crate) use self::whisper_encode::{
    WhisperConvWeights, WhisperDecodeKv, WhisperDecodeLayer, WhisperResidentDecoder,
    WhisperResidentMatrix, WhisperStepEmit, WhisperStepOutput,
};
#[cfg(any(feature = "stt", feature = "diar"))]
pub(crate) use self::whisper_encode::{
    WhisperResidentEncoder, WhisperResidentLayer, WhisperResidentNorm, WhisperResidentProj,
};

fn ensure_valid_top_k(top_k: usize, expert_count: usize) -> Result<()> {
    if top_k == 0 || top_k > MAX_MOE_TOP_K || top_k > expert_count {
        return Err(InferError::Config(format!(
            "MoE Metal top_k={top_k} invalide pour {expert_count} experts (max={MAX_MOE_TOP_K})"
        )));
    }
    Ok(())
}

fn affine_packed_offset(weight: &AffineQuantizedTensor) -> Result<NSUInteger> {
    let offset = weight
        .packed_metal_view()
        .map_or(0, |(_, offset_bytes)| offset_bytes);
    checked_nsuint(offset, "offset poids packed")
}

fn affine_scales_offset(weight: &AffineQuantizedTensor) -> Result<NSUInteger> {
    let offset = weight
        .scales_metal_view()
        .map_or(0, |(_, offset_bytes)| offset_bytes);
    checked_nsuint(offset, "offset scales affines")
}

fn affine_biases_offset(weight: &AffineQuantizedTensor) -> Result<NSUInteger> {
    let offset = weight
        .biases_metal_view()
        .map_or(0, |(_, offset_bytes)| offset_bytes);
    checked_nsuint(offset, "offset biases affines")
}

/// Exécute les premiers kernels Metal du backend Rust expérimental.
#[derive(Debug)]
#[cfg_attr(
    not(all(feature = "stt", feature = "tts")),
    allow(
        dead_code,
        reason = "Les pipelines partagés gardent une initialisation uniforme entre builds"
    )
)]
pub struct MetalExecutor {
    kernel_profile: crate::KernelProfile,
    rope_frequencies: rope::RopeFrequencyCache,
    device: Device,
    queue: CommandQueue,
    dense_matmul_rhs_t_f32: ComputePipelineState,
    dense_qmv_rhs_bf16_f32: ComputePipelineState,
    dense_qmv_rhs_bf16_stage_f32: ComputePipelineState,
    dense_qmv_fast_f32: ComputePipelineState,
    dense_gemm_rhs_t_f32: ComputePipelineState,
    affine_matmul_rhs_t_u32_f32: ComputePipelineState,
    affine_qmv_fast_u4_gs64_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u2_gs64_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u4_gs64_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u4_gs64_residual_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u3_gs64_f32: ComputePipelineState,
    affine_qmv_fast_u4_gs64_align64_f32: ComputePipelineState,
    affine_qmv_fast_u5_gs64_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u5_gs64_f32: ComputePipelineState,
    affine_qmv_fast_u6_gs64_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u6_gs64_f32: ComputePipelineState,
    affine_gate_up_swiglu_aligned_u6_gs64_f32: ComputePipelineState,
    affine_qmv_residual_aligned_u6_gs64_f32: ComputePipelineState,
    affine_qkv3_aligned_u6_gs64_f32: ComputePipelineState,
    affine_qmm_batched_u6_gs64_f32: ComputePipelineState,
    affine_qmm2_fast_aligned_u4_gs64_f32: ComputePipelineState,
    affine_qmm8_fast_aligned_u4_gs64_f32: ComputePipelineState,
    na_gemm_skinny_u4: Option<ComputePipelineState>,
    na_gemm_skinny_u4_x3: Option<ComputePipelineState>,
    na_gemm_skinny_u4_x2: Option<ComputePipelineState>,
    na_gemm_skinny_u3_x2: Option<ComputePipelineState>,
    na_gemm_skinny_u2_x2: Option<ComputePipelineState>,
    affine_qmm2_fast_aligned_u3_gs64_f32: ComputePipelineState,
    affine_qmm2_fast_aligned_u8_gs64_f32: ComputePipelineState,
    affine_qmm2_fast_aligned_u8_gs128_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u8_gs64_f32: ComputePipelineState,
    affine_qmv_fast_u8_gs64_align64_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u8_gs128_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u8_gs64_dot4_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u8_gs128_dot4_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u8_gs64_tg128_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u8_gs128_tg128_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u8_gs64_tg256_f32: ComputePipelineState,
    affine_qmv_fast_aligned_u8_gs128_tg256_f32: ComputePipelineState,
    affine_qmv_plus_one_fast_aligned_u8_gs64_f32: ComputePipelineState,
    affine_qmv_one_fast_u8_gs64_f32: ComputePipelineState,
    affine_qkv_split_qmv_fast_u4_gs64_f32: ComputePipelineState,
    affine_qkv_split_qmv_fast_u3_gs64_f32: ComputePipelineState,
    affine_qmv_rms_fast_u4_gs64_f32: ComputePipelineState,
    affine_qmv_rms_fast_u8_gs64_f32: ComputePipelineState,
    affine_qmv_rms_fast_u8_gs128_f32: ComputePipelineState,
    affine_qkv_split_rms_qmv_fast_u4_gs64_f32: ComputePipelineState,
    affine_qkv_split_rms_qmv_fast_u3_gs64_f32: ComputePipelineState,
    affine_qkv_split_rms_qmv_fast_u8_gs64_f32: ComputePipelineState,
    affine_qmv_gated_input_fast_u4_gs64_f32: ComputePipelineState,
    affine_qmv_gated_input_fast_u8_gs64_f32: ComputePipelineState,
    embed_gather_dense_from_u32_f32: ComputePipelineState,
    embed_gather_bf16_from_u32_f32: ComputePipelineState,
    embed_gather_affine_from_u32_f32: ComputePipelineState,
    swiglu_f32: ComputePipelineState,
    geglu_tanh_f32: ComputePipelineState,
    split_q_gate_rows_f32: ComputePipelineState,
    attn_gate_rows_f32: ComputePipelineState,
    accumulate_scaled_f32: ComputePipelineState,
    add_scaled_f32: ComputePipelineState,
    linear_attn_conv_silu_f32: ComputePipelineState,
    linear_attn_conv_silu_k4_f32: ComputePipelineState,
    linear_attn_norm_gates_f32: ComputePipelineState,
    linear_attn_norm_gates_dk128_f32: ComputePipelineState,
    linear_attn_norm_gates_inv_dk128_f32: ComputePipelineState,
    /// Flash-Next : normes l2 de q/k (ε non mis à l'échelle).
    linear_attn_norm_gates_l2_dk128_f32: ComputePipelineState,
    linear_attn_conv_norm_gates_k4_dk128_f32: ComputePipelineState,
    linear_attn_conv_norm_gates_k4_dk128_batch_f32: ComputePipelineState,
    /// Flash-Next: batched conv + l2 norms + gates, bits of the single-row sequence.
    linear_attn_conv_norm_gates_k4_dk128_l2_batch_f32: ComputePipelineState,
    linear_attn_conv_state_shift_f32: ComputePipelineState,
    /// Vérification en arbre (DFlash) : conv par ancêtres, fenêtre conv d'une
    /// ligne et scan gated-delta par parent.
    linear_attn_conv_norm_gates_k4_dk128_tree_f32: ComputePipelineState,
    linear_attn_conv_state_tree_f32: ComputePipelineState,
    linear_attn_gated_delta_tree_journal_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_f32: ComputePipelineState,
    linear_attn_gated_delta_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_seq_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_seq_capture_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_replay_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_seq_dk128_bf16_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_dk128_bf16_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_inv_dk128_tg4_f32: ComputePipelineState,
    linear_attn_rms_gate_f32: ComputePipelineState,
    linear_attn_rms_gate_dv128_f32: ComputePipelineState,
    /// Flash-Next : gate de sortie σ(z) au lieu de SiLU(z).
    linear_attn_rms_gate_sigmoid_dv128_f32: ComputePipelineState,
    linear_attn_rms_gate_batch_dv128_f32: ComputePipelineState,
    /// Flash-Next: batched σ(z) output gate.
    linear_attn_rms_gate_sigmoid_batch_dv128_f32: ComputePipelineState,
    affine_gather_matmul_rhs_t_u32_f32: ComputePipelineState,
    affine_gather_qmv_fast_u3_gs64_f32: ComputePipelineState,
    affine_gather_qmv_fast_u4_gs64_f32: ComputePipelineState,
    /// Twin of the u4 gather visiting the slots in a given order (`moe_slot_order`).
    affine_gather_qmv_fast_u4_gs64_ordered_f32: ComputePipelineState,
    affine_gather_qmv_fast_u8_gs64_f32: ComputePipelineState,
    affine_gather_qmv_fast_u8_gs128_f32: ComputePipelineState,
    affine_gather_qmv_fast_u8_gs64_tg128_f32: ComputePipelineState,
    affine_gather_qmv_fast_u8_gs128_tg128_f32: ComputePipelineState,
    affine_gather_qmv_fast_u8_gs64_tg256_f32: ComputePipelineState,
    affine_gather_qmv_fast_u8_gs128_tg256_f32: ComputePipelineState,
    affine_gather_qmv_tail_u3_gs64_f32: ComputePipelineState,
    affine_gather_qmv_tail_u4_gs64_f32: ComputePipelineState,
    affine_gather_gate_up_swiglu_fast_u3_gs64_f32: ComputePipelineState,
    affine_gather_gate_up_swiglu_fast_u4_gs64_f32: ComputePipelineState,
    /// Twin of the fused u4 gate/up gather visiting the slots in a given order.
    affine_gather_gate_up_swiglu_fast_u4_gs64_ordered_f32: ComputePipelineState,
    affine_gather_gate_up_swiglu_fast_u8_gs64_f32: ComputePipelineState,
    affine_gather_gate_up_swiglu_fast_u8_gs128_f32: ComputePipelineState,
    affine_gate_up_swiglu_fast_u4_gs64_f32: ComputePipelineState,
    affine_gate_up_swiglu_fast_u8_gs64_f32: ComputePipelineState,
    affine_gate_up_swiglu_gate_fast_u8_gs64_f32: ComputePipelineState,
    affine_gate_up_swiglu_gate_fast_u8_gs128_f32: ComputePipelineState,
    affine_gate_up_swiglu_fast_u8_gs128_f32: ComputePipelineState,
    affine_argmax_qmv_fast_u4_gs64_f32: ComputePipelineState,
    weighted_sum_topk_f32: ComputePipelineState,
    scale_topk_scores_f32: ComputePipelineState,
    weighted_sum_grouped_topk_f32: ComputePipelineState,
    weighted_sum_add_grouped_topk_f32: ComputePipelineState,
    weighted_sum_add_topk_f32: ComputePipelineState,
    weighted_sum_add_shared_topk_f32: ComputePipelineState,
    affine_gather_down_weighted_shared_fast_u8_gs64_f32: ComputePipelineState,
    add_sigmoid_scaled_f32: ComputePipelineState,
    add_sigmoid_scaled_rows_f32: ComputePipelineState,
    copy_f32: ComputePipelineState,
    copy_cols_f32: ComputePipelineState,
    copy_u16: ComputePipelineState,
    rms_norm_rows_f32: ComputePipelineState,
    rms_norm_simd_rows_f32: ComputePipelineState,
    rms_norm_simd_u3_rows_f32: ComputePipelineState,
    add_rms_norm_rows_f32: ComputePipelineState,
    layer_norm_rows_f32: ComputePipelineState,
    add_layer_norm_rows_f32: ComputePipelineState,
    gelu_f32: ComputePipelineState,
    layer_norm_rows_f32_bf16out: ComputePipelineState,
    add_layer_norm_rows_f32_bf16out: ComputePipelineState,
    gelu_f32_bf16out: ComputePipelineState,
    add_row_bias_f32: ComputePipelineState,
    whisper_attn_decode_f32: ComputePipelineState,
    whisper_attn_decode_vec64_f32: ComputePipelineState,
    im2col_f32: ComputePipelineState,
    rms_norm_rope_heads_f32: ComputePipelineState,
    #[cfg(feature = "diar")]
    rope_heads_inplace_f32: ComputePipelineState,
    #[cfg(feature = "diar")]
    split_qkv_rows_f32: ComputePipelineState,
    rms_norm_mrope_heads_f32: ComputePipelineState,
    rms_norm_heads_no_scale_f32: ComputePipelineState,
    causal_attention_prefill_f32: ComputePipelineState,
    causal_attention_prefill_mid_f32: ComputePipelineState,
    causal_attention_prefill_long_f32: ComputePipelineState,
    causal_attention_prefill_long_d512_f32: ComputePipelineState,
    windowed_attention_prefill_f32: ComputePipelineState,
    windowed_attention_prefill_mid_f32: ComputePipelineState,
    windowed_attention_prefill_long_f32: ComputePipelineState,
    attention_prefill_sink_f32: ComputePipelineState,
    /// Jumeau de `attention_prefill_sink_f32` sur un K/V stocké en bf16.
    attention_prefill_sink_bf16: ComputePipelineState,
    causal_attention_prefill_batch_long_d128_f32: ComputePipelineState,
    causal_attention_prefill_batch_long_d256_f32: ComputePipelineState,
    causal_attention_prefill_batch_gqa8x4_d256_f32: ComputePipelineState,
    causal_attention_prefill_steel_d256_f32: Option<ComputePipelineState>,
    /// Steel causal d128 avec sinks (couches pleines flint) ; `None` s'il ne
    /// compile pas, le kernel `attention_prefill_sink_f32` prend alors le relais.
    attention_prefill_steel_sink_d128_f32: Option<ComputePipelineState>,
    /// Même Steel d128 avec sinks, K/V lus en bf16 ; `None` s'il ne compile
    /// pas, le jumeau `attention_prefill_sink_bf16` prend alors le relais.
    attention_prefill_steel_sink_d128_kv_bf16: Option<ComputePipelineState>,
    /// Stockage bf16 du K/V de prefill permis aux couches à sinks (lu du flag
    /// opt-in, forcé en test).
    prefill_kv_bf16_store_sinks: bool,
    /// Choix du Steel avec sinks (lu du flag, forcé en test).
    prefill_sink_steel: bool,
    /// Plancher de `in_dim`/`out_dim` du GEMM NA u4 gs64 : 2048 par défaut,
    /// abaissé pour flint et les Qwen MoE par [`Self::enable_flint_small_nax_gemm`].
    qmm_na_u4_min_dim: usize,
    /// Sous le plancher, bf16×4 au lieu du bf16×3 : Qwen MoE par défaut
    /// ([`Self::set_small_nax_gemm_x4`]), jamais flint ni les k/v du 27B.
    qmm_na_u4_x4: bool,
    /// `weight_id` des poids ouverts au GEMM NA u4 sous le plancher : les k/v
    /// des couches full du modèle cible
    /// ([`Self::allow_qmm_na_u4_x3_weight`]). Vide par défaut.
    qmm_na_u4_x3_weights: Vec<u64>,
    /// K/V des couches glissantes à sinks borné à la fenêtre (lu du flag,
    /// forcé en test).
    prefill_window_kv: bool,
    /// NAX d128 sans sinks ; repli naïf si absent.
    causal_attention_prefill_nax_d128: Option<attention::NaxCausalAttention>,
    causal_attention_prefill_steel_nax_d256: Option<attention::NaxCausalAttention>,
    /// NAX d128 avec sinks (couches pleines flint, K/V bf16) ; `None` hors
    /// flag ou s'il ne compile pas, le Steel d128 bf16 prend alors le relais.
    attention_prefill_nax_sink_d128: Option<attention::NaxCausalAttention>,
    /// NAX d128 avec sinks et fenêtre (couches glissantes flint, K/V bf16) ;
    /// `None` hors flag ou s'il ne compile pas, le naïf bf16 prend le relais.
    attention_prefill_nax_sink_d128_window: Option<attention::NaxCausalAttention>,
    /// Miroir bf16 du K/V pour le NAX par morceaux (lu du flag, forcé en test).
    prefill_kv_bf16_mirror: bool,
    /// Longueur minimale (lignes totales) d'un prefill par morceaux dont le
    /// K/V est stocké en bf16 ; `None` hors flag ou arène non bf16 (forcé en
    /// test).
    prefill_kv_bf16_store_min_rows: Option<usize>,
    noncausal_attention_prefill_f32: ComputePipelineState,
    steel_attention_f32_bq32_bk32_bd64: Option<ComputePipelineState>,
    decision_attention_nax: Option<attention::NaxCausalAttention>,
    add_rms_norm_row_f32: ComputePipelineState,
    topk_softmax_f32: ComputePipelineState,
    /// Top-k softmax 256 < experts ≤ 1024, un thread par logit.
    topk_softmax_wide_f32: ComputePipelineState,
    /// Top-k imposé des oracles, compilé seulement pour les tests.
    #[cfg(test)]
    topk_softmax_forced_f32: ComputePipelineState,
    topk_sigmoid_f32: ComputePipelineState,
    topk_sigmoid_rows_f32: ComputePipelineState,
    topk_softmax_serial_f32: ComputePipelineState,
    topk8_softmax_256_f32: ComputePipelineState,
    topk8_softmax_256_rows_f32: ComputePipelineState,
    topk_softmax_rows_f32: ComputePipelineState,
    sample_gumbel_blocks_f32: ComputePipelineState,
    sample_topk_blocks_f32: ComputePipelineState,
    sample_topk_finalize_f32: ComputePipelineState,
    sample_topk_scan_blocks_f32: ComputePipelineState,
    sample_topk_scan_finalize_f32: ComputePipelineState,
    argmax_blocks_f32: ComputePipelineState,
    argmax_finalize_f32: ComputePipelineState,
    talker_greedy_argmax_f32: ComputePipelineState,
    f32_to_bf16: ComputePipelineState,
    dequant_u5_to_bf16_t_gs64: ComputePipelineState,
    dequant_u6_to_bf16_t_gs64: ComputePipelineState,
    dequant_u8_to_bf16_t_gs64: ComputePipelineState,
    /// GEMM Neural Accelerators (`matmul2d`, bf16-in/f32-out) ; `None` si la
    /// MetalPerformancePrimitives n'est pas dispo (macOS < 26).
    na_gemm_bf16: Option<ComputePipelineState>,
    /// Variante encodeur Whisper plus proche du tiling MLX Steel NAX (BN=128).
    na_gemm_bf16_bn128: Option<ComputePipelineState>,
    /// Gated delta NAX de MLX (MoE : 16/32 têtes, dk = dv = 128).
    pub(super) gated_delta_nax_hk16_hv32: Option<ComputePipelineState>,
    /// Gated delta NAX de MLX (27B : 16/48 têtes, dk = dv = 128).
    pub(super) gated_delta_nax_hk16_hv48: Option<ComputePipelineState>,
    na_gemm_coop_qb: Option<ComputePipelineState>,
    na_gemm_coop_qb_gs128: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_gs128: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u4: Option<ComputePipelineState>,
    /// GEMM tuilés u3/u5/u6 gs64 du prefill, même tuilage que le u4.
    na_gemm_coop_qb_tiled_u3: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u5: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u6: Option<ComputePipelineState>,
    /// GEMM tuilé u4 bf16×3 à lhs f32, réservé aux projections sous le
    /// plancher par défaut (petites formes de flint, `=x3` sur les Qwen MoE).
    na_gemm_coop_qb_tiled_u4_x3: Option<ComputePipelineState>,
    /// Variante bf16×4 (lo·lo en plus), défaut des Qwen MoE
    /// (`SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM=0` la coupe).
    na_gemm_coop_qb_tiled_u4_x4: Option<ComputePipelineState>,
    /// GEMM tuilé à poids bf16 denses `[N,K]` et lhs f32 scindé hi + lo,
    /// pour le prefill des modèles BF16.
    na_gemm_bf16_nt_tiled_x2: Option<ComputePipelineState>,
    /// Même GEMM hi + lo, N quelconque (projections b/a, opt-in).
    na_gemm_bf16_nt_tiled_x2_maskn: Option<ComputePipelineState>,
    /// matmul2d MPP A et B bf16, B `[N,K]` : réservé aux décisions THX-02.
    na_gemm_bf16_nt_bn128: Option<ComputePipelineState>,
    /// Même matmul2d que `na_gemm_bf16_nt_bn128` sur gate et up, SwiGLU en
    /// épilogue et H bf16 (MLP dense bf16 fusionné du prefill, opt-in).
    na_gemm_bf16_nt_gate_up_swiglu: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u4_align64: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u4_gate_up_swiglu: Option<ComputePipelineState>,
    #[cfg(test)]
    na_gemm_coop_qb_grouped: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_gather: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_gate_up_swiglu: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_gate_up_swiglu_u4: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_scatter: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_scatter_u4: Option<ComputePipelineState>,
    /// MoE groupé u4 tuilé (flint) : tuiles d'un expert de
    /// [`MOE_COOP_TILED_BM`] lignes × 64 colonnes.
    na_gemm_coop_qb_grouped_gate_up_swiglu_u4_tiled: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_scatter_u4_tiled: Option<ComputePipelineState>,
    moe_g_fill_u32: Option<ComputePipelineState>,
    moe_g_histogram: Option<ComputePipelineState>,
    moe_g_offsets: Option<ComputePipelineState>,
    moe_g_perm: Option<ComputePipelineState>,
    weight_buffers: Mutex<HashMap<MetalBufferKey, Buffer>>,
    /// Cache des poids transposés bf16 (rhs^T) pour le GEMM NA, par ptr source.
    bf16_rhs_t_cache: Mutex<HashMap<usize, Buffer>>,
    scratch_buffers: Mutex<ScratchBufferCache>,
    moe_stacks: Mutex<HashMap<MoeWeightKey, StackedMoeBuffers>>,
    /// Cache des concaténations de poids linéaires (qkv, linear-attn) : l'issue
    /// est une fonction pure des poids sources (invariants) → mémoïsée par process
    /// au lieu d'être re-payée à chaque génération. Clé = suite des identités
    /// stables des poids sources (cf. [`ConcatWeightKey`]).
    concat_buffers: Mutex<HashMap<ConcatWeightKey, ConcatCacheEntry>>,
    /// Bibliothèque `kernels.metal` compilée, gardée pour les pipelines créés à la
    /// demande (qmv-T du mode strict, une instance par largeur de lot).
    library: metal::Library,
    micro_library: Mutex<Option<metal::Library>>,
    /// Bibliothèque micro compilée en fast-math, réservée au MLP fusionné.
    micro_fast_library: Mutex<Option<metal::Library>>,
    /// `na_exact.metal`, compiled on first use of the exact NA GEMM.
    na_exact_library: Mutex<Option<metal::Library>>,
    /// Pipelines qmv-T déjà créés, par nom de kernel.
    qmvt_pipelines: Mutex<HashMap<String, ComputePipelineState>>,
    /// Force la rétention des dérivés de poids avant de libérer leurs payloads CPU.
    preserve_weight_caches: std::sync::atomic::AtomicBool,
    /// Passages du scope de purge du scratch, vérifiés par les tests.
    #[cfg(test)]
    scratch_releases: std::sync::atomic::AtomicUsize,
}

/// Identifie un poids dense par adresse ou un poids quantifié par ID stable.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum LinearWeightId {
    Dense(usize),
    Affine(u64),
}

/// Clé du cache de concaténation : suite ordonnée des identités sources.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct ConcatWeightKey {
    weights: Vec<LinearWeightId>,
}

/// Clé stable des trois projections de tous les experts d'un bloc MoE.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct MoeWeightKey {
    weights: Vec<[u64; 3]>,
}

/// Issue mémoïsée d'une concaténation de poids.
///
/// `Incompatible` capture le verdict structurel « ces poids ne se concatènent
/// pas » (mélange dense/quantifié, `in_dim`/quantification hétérogènes) : c'est
/// une propriété invariante des poids, donc l'appelant re-basculera toujours sur
/// le chemin `split`. Le mémoïser évite le `extend_from_slice` partiel (recopie
/// du gros bloc packé qkv) re-payé à chaque génération avant l'échec.
#[derive(Clone, Debug)]
pub(crate) enum ConcatCacheEntry {
    Buffers(MetalLinearWeightBuffers),
    Incompatible,
}

#[derive(Clone, Debug)]
pub(crate) struct StackedMoeBuffers {
    gate: StackedAffineBuffers,
    up: StackedAffineBuffers,
    down: StackedAffineBuffers,
}

#[derive(Clone, Debug)]
pub(crate) struct StackedAffineBuffers {
    packed: Buffer,
    packed_offset: NSUInteger,
    scales: Buffer,
    scales_offset: NSUInteger,
    biases: Buffer,
    biases_offset: NSUInteger,
    experts: usize,
    out_dim: usize,
    in_dim: usize,
    packed_cols: usize,
    group_size: usize,
    bits: usize,
    groups: usize,
}

#[derive(Clone, Debug)]
pub(crate) enum MetalLinearWeightBuffers {
    MicroScaled(micro::MicroWeightBuffers),
    DenseBf16 {
        rhs: Buffer,
        out_dim: usize,
        in_dim: usize,
    },
    Dense {
        rhs: Buffer,
        rhs_bf16: Option<Buffer>,
        out_dim: usize,
        in_dim: usize,
    },
    AffineQuantized {
        packed: Buffer,
        packed_offset: NSUInteger,
        scales: Buffer,
        scales_offset: NSUInteger,
        biases: Buffer,
        biases_offset: NSUInteger,
        out_dim: usize,
        in_dim: usize,
        packed_cols: usize,
        group_size: usize,
        bits: usize,
        groups: usize,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum MetalEmbeddingWeightBuffers {
    MicroScaled(micro::MicroWeightBuffers),
    DenseBf16 {
        table: Buffer,
        vocab: usize,
        dim: usize,
    },
    Dense {
        table: Buffer,
        vocab: usize,
        dim: usize,
    },
    AffineQuantized {
        packed: Buffer,
        packed_offset: NSUInteger,
        scales: Buffer,
        scales_offset: NSUInteger,
        biases: Buffer,
        biases_offset: NSUInteger,
        vocab: usize,
        dim: usize,
        packed_cols: usize,
        group_size: usize,
        bits: usize,
        groups: usize,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct MetalLinearAttnResidentWeights {
    pub in_proj: MetalLinearWeightBuffers,
    pub out_proj: MetalLinearWeightBuffers,
    pub conv_weight: Buffer,
    pub a_log: Buffer,
    pub dt_bias: Buffer,
    pub norm_weight: Buffer,
}

#[derive(Clone, Debug)]
pub(crate) enum MetalLinearAttnResidentPairWeights {
    Concat(MetalLinearWeightBuffers),
    Split {
        first: MetalLinearWeightBuffers,
        second: MetalLinearWeightBuffers,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct MetalLinearAttnResidentDenseWeights {
    pub full: Option<MetalLinearAttnResidentWeights>,
    pub qkv_z: MetalLinearAttnResidentPairWeights,
    pub beta_gate: MetalLinearAttnResidentPairWeights,
    pub z_beta_gate: Option<MetalLinearWeightBuffers>,
    pub out_proj: MetalLinearWeightBuffers,
    pub conv_weight: Buffer,
    pub a_log: Buffer,
    pub dt_bias: Buffer,
    pub norm_weight: Buffer,
}

#[cfg(feature = "devtools")]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LinearAttentionStateDiff {
    pub conv_max_abs: f32,
    pub conv_mean_abs: f32,
    pub ssm_max_abs: f32,
    pub ssm_mean_abs: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct MetalMoeSharedWeights {
    router: MetalLinearWeightBuffers,
    stacked: StackedMoeBuffers,
    shared_gate: MetalLinearWeightBuffers,
    shared_gate_proj: MetalLinearWeightBuffers,
    shared_up_proj: MetalLinearWeightBuffers,
    shared_down_proj: MetalLinearWeightBuffers,
}

impl MetalMoeSharedWeights {
    /// Renvoie vrai si les experts routés peuvent passer par le chemin coop.
    ///
    /// Prérequis du chemin coop (`encode_moe_shared_rows_coop`) dont les kernels
    /// groupés (`gemm_nax_coop_qb_grouped_*`) erreuraient sinon. Le routage doit
    /// retomber sur le chemin générique quand c'est faux. Le shared passe déjà par
    /// le matmul générique (toute quantification), donc seuls les experts comptent.
    pub(crate) fn coop_compatible(&self) -> bool {
        MetalMoeRoutedWeights::stacked_coop_compatible(&self.stacked)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MetalMoeRoutedWeights {
    router: MetalLinearWeightBuffers,
    stacked: StackedMoeBuffers,
}

impl MetalMoeRoutedWeights {
    /// Renvoie vrai si le tail routed-only peut utiliser les kernels coop groupés.
    ///
    /// Teste la compat coop des seuls experts empilés, sans routeur résolu : le
    /// routeur ne conditionne pas le chemin coop, donc cette décision se prend
    /// avant de résoudre ses buffers pour que le chemin OFF (défaut) ne paie
    /// aucune résolution inutile.
    pub(crate) fn stacked_coop_compatible(stacked: &StackedMoeBuffers) -> bool {
        let bits = stacked.gate.bits;
        let ok = |b: &StackedAffineBuffers| {
            // Les chargeurs ne masquent ni les groupes quantifiés (64), ni
            // les fragments K (16), ni les colonnes de sortie N (32).
            b.bits == bits
                && b.group_size == 64
                && b.in_dim > 0
                && b.out_dim > 0
                && b.in_dim.is_multiple_of(64)
                && b.in_dim.is_multiple_of(16)
                && b.out_dim.is_multiple_of(32)
        };
        let dims_ok = stacked.gate.experts == stacked.up.experts
            && stacked.gate.experts == stacked.down.experts
            && stacked.gate.out_dim == stacked.up.out_dim
            && stacked.gate.in_dim == stacked.up.in_dim
            && stacked.down.in_dim == stacked.gate.out_dim;
        let quant_ok = bits == 8
            || (bits == FAST_QMV_BITS && moe_coop_u4_enabled() && moe_coop_fused_swiglu_enabled());
        ok(&stacked.gate) && ok(&stacked.up) && ok(&stacked.down) && dims_ok && quant_ok
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PrefillAttentionSpec {
    pub seq: usize,
    pub hidden_dim: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_frequency_dim: usize,
    pub rope_theta: f32,
    pub attn_scalar: f32,
    pub window: Option<usize>,
    pub k_eq_v: bool,
    pub value_norm: bool,
    pub eps: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearAttentionStepSpec {
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel_dim: usize,
    pub rms_eps: f32,
    /// Variante Flash-Next (`qwen4_exp`) : q/k normés en l2 (`x/√(Σx²+ε)`) et
    /// gate de sortie σ(z). Seuls les chemins dk128/dv128 unitaires la prennent
    /// en charge ; les autres la refusent par une erreur.
    pub l2_qk_sigmoid_gate: bool,
}

/// Poids d'un pas linear-attn résident (références ; partagés per-op ↔ 1c).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearAttnResidentWeights<'a> {
    pub in_proj_qkv: &'a Linear,
    pub in_proj_z: &'a Linear,
    pub in_proj_b: &'a Linear,
    pub in_proj_a: &'a Linear,
    pub out_proj: &'a Linear,
    pub conv_weight: &'a Tensor,
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    pub norm_weight: &'a [f32],
}

/// Dimensions pré-calculées d'un pas linear-attn résident.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearAttnResidentDims {
    pub in_dim: usize,
    pub conv_dim: usize,
    pub value_dim: usize,
    pub key_dim: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct LinearAttentionMetalState {
    conv: Buffer,
    ssm: Buffer,
    conv_len: usize,
    ssm_len: usize,
    conv_dim: usize,
    conv_kernel_dim: usize,
    num_value_heads: usize,
    value_head_dim: usize,
    key_head_dim: usize,
    ssm_bf16: bool,
    /// Capture 0 d'une série en mode journal (`lease_linear_attn_state_captures`) :
    /// son `ssm` reçoit l'état d'entrée et le `ssm` de la capture 1 le journal
    /// delta/k/decay ; les `ssm` des captures suivantes ne sont pas écrits. Faux
    /// partout ailleurs.
    ssm_journal: bool,
    /// Série de captures d'un arbre de vérification (DFlash) : le `ssm` de la
    /// capture 0 reçoit le journal du scan arbre (l'état d'entrée reste dans
    /// l'état lui-même), chaque capture `r` la fenêtre conv après la ligne `r`.
    /// Les `ssm` des captures suivantes ne sont jamais lus ni écrits.
    tree: bool,
}

#[cfg(test)]
impl LinearAttentionMetalState {
    /// Oracles : bits de l'état, fenêtre conv puis SSM (bf16 élargi en `u32`).
    pub(crate) fn state_bits(&self) -> Result<Vec<u32>> {
        let mut bits = read_u32_buffer(&self.conv, self.conv_len)?;
        if self.ssm_bf16 {
            bits.extend(
                read_u16_buffer(&self.ssm, self.ssm_len)?
                    .into_iter()
                    .map(u32::from),
            );
        } else {
            bits.extend(read_u32_buffer(&self.ssm, self.ssm_len)?);
        }
        Ok(bits)
    }
}

impl LinearAttentionMetalState {
    pub(crate) fn estimated_bytes(&self) -> usize {
        let conv = self.conv_len.saturating_mul(std::mem::size_of::<f32>());
        let ssm_element = if self.ssm_bf16 {
            std::mem::size_of::<u16>()
        } else {
            std::mem::size_of::<f32>()
        };
        conv.saturating_add(self.ssm_len.saturating_mul(ssm_element))
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum PrefillAttentionLayer<'a> {
    Full {
        q_proj: &'a Linear,
        k_proj: &'a Linear,
        v_proj: &'a Linear,
        o_proj: &'a Linear,
        q_norm: &'a Tensor,
        k_norm: &'a Tensor,
        gated: bool,
        /// Sinks appris `[q_heads]` (flint) : attention par
        /// `attention_prefill_sink_f32`, sinon kernels sans sink inchangés.
        sinks: Option<&'a Tensor>,
    },
    Linear {
        weights: LinearAttnResidentWeights<'a>,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum PrefillMoeTail<'a> {
    Dense {
        gate_proj: &'a Linear,
        up_proj: &'a Linear,
        down_proj: &'a Linear,
    },
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "variante construite seulement par l'oracle avant l'ouverture du gate en phase 5"
        )
    )]
    GemmaDense {
        gate_proj: &'a Linear,
        up_proj: &'a Linear,
        down_proj: &'a Linear,
        pre_feedforward_norm: &'a Tensor,
        post_feedforward_norm: &'a Tensor,
        layer_scalar: Option<&'a Tensor>,
        inter_dim: usize,
    },
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "variante construite seulement par l'oracle avant l'ouverture du gate en phase 5"
        )
    )]
    GemmaParallel {
        dense_gate_proj: &'a Linear,
        dense_up_proj: &'a Linear,
        dense_down_proj: &'a Linear,
        pre_feedforward_norm: &'a Tensor,
        post_feedforward_norm_1: &'a Tensor,
        router: &'a Linear,
        experts: &'a [GatedMlp],
        top_k: usize,
        router_norm: Option<(&'a Tensor, f32)>,
        per_expert_scale: Option<&'a Tensor>,
        pre_feedforward_norm_2: &'a Tensor,
        post_feedforward_norm_2: &'a Tensor,
        post_feedforward_norm: &'a Tensor,
        layer_scalar: Option<&'a Tensor>,
        dense_inter_dim: usize,
    },
    Routed {
        router: &'a Linear,
        experts: &'a [GatedMlp],
        top_k: usize,
        /// MoE flint : routeur sigmoïde et expert partagé sans gate, ajouté
        /// tel quel ; `None` garde le routage softmax historique.
        sigmoid_shared: Option<&'a GatedMlp>,
    },
    Shared {
        router: &'a Linear,
        experts: &'a [GatedMlp],
        top_k: usize,
        shared_expert: &'a GatedMlp,
        shared_gate: &'a Linear,
    },
}

impl PrefillMoeTail<'_> {
    pub(crate) fn top_k(self) -> usize {
        match self {
            Self::Dense { .. } | Self::GemmaDense { .. } => 1,
            Self::GemmaParallel { top_k, .. }
            | Self::Routed { top_k, .. }
            | Self::Shared { top_k, .. } => top_k,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PrefillMoeLayer<'a> {
    pub input_norm: &'a Tensor,
    pub attention: PrefillAttentionLayer<'a>,
    pub attention_spec: PrefillAttentionSpec,
    pub post_norm: &'a Tensor,
    pub post_norm_before_residual: bool,
    pub tail: PrefillMoeTail<'a>,
}

/// Captures résidentes bornées, dans l'ordre des couches demandé par l'appelant.
pub(crate) struct PrefillCaptures {
    /// Position absolue de la première ligne conservée, préfixe compris.
    pub from: usize,
    /// `[kept, couches * hidden]`, directement utilisable par le drafter.
    pub hidden: Tensor,
}

/// Entrée d'un prefill résident.
#[derive(Clone, Copy)]
pub(crate) enum PrefillInput<'a> {
    /// Flux résiduel déjà plongé `[rows, hidden]`.
    Hidden(&'a Tensor),
    /// Embeddings fournis et positions par ligne, sans encodeur vision.
    PositionedHidden(&'a Tensor, &'a [[usize; 3]]),
    /// Jetons plongés sur le GPU morceau par morceau : ni `[rows, hidden]` CPU
    /// ni sa copie GPU (2 × 5,4 Go à 256k sur le 27B). Réservé à un embedding
    /// dont le gather Metal est l'octet près celui du CPU.
    Tokens {
        ids: &'a [usize],
        embedding: &'a EmbeddingWeight,
        scale: f32,
        recast_bf16: bool,
    },
}

/// Préfixe déjà calculé d'un prefill prolongé : `rows` positions, puis par
/// couche le KV CPU `[rows, kv_dim]` ou l'état linéaire GPU, mis à jour en place.
pub(crate) struct PrefillResidentPrefix<'a> {
    pub rows: usize,
    pub layers: Vec<PrefillResidentPrefixLayer<'a>>,
}

pub(crate) enum PrefillResidentPrefixLayer<'a> {
    /// Lignes K et V du préfixe, en segments contigus mis bout à bout.
    /// `in_place` : buffers K et V qui portent déjà tout le préfixe depuis
    /// leur début (vue partagée d'un prefill à froid) ; s'ils ont la place
    /// des lignes nouvelles, le prolongement y écrit à la suite au lieu de
    /// recopier le préfixe dans un buffer neuf.
    /// `base` : lignes absentes devant les segments (couche glissante
    /// bornée à sa fenêtre), qui couvrent alors `[base, rows)`.
    Full {
        key: Vec<crate::decode_resident::KvSegment<'a>>,
        value: Vec<crate::decode_resident::KvSegment<'a>>,
        in_place: Option<[metal::Buffer; 2]>,
        base: usize,
    },
    Linear {
        state: &'a LinearAttentionMetalState,
    },
}

/// Ce que portent `key`/`value` d'un [`PrefillResidentLayerCache::Full`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PrefillKvPlacement {
    /// Les lignes nouvelles seules (ou tout un prefill à froid) : elles
    /// s'ajoutent aux segments du cache.
    Appended,
    /// Tout le K/V, préfixe recopié compris, en vue entière d'un buffer neuf.
    CopiedPrefix,
    /// Tout le K/V, en vue entière de la même allocation que le préfixe,
    /// dérivée de sa vue : les lignes nouvelles y ont été écrites en place
    /// sous claim, sans copie ni nouvelle réserve.
    ExtendedInPlace,
}

impl PrefillKvPlacement {
    /// `key`/`value` remplacent les segments du cache au lieu de s'y ajouter
    /// (les snapshots gardent les leurs).
    pub(crate) fn replaces_segments(self) -> bool {
        self != Self::Appended
    }
}

#[derive(Debug)]
pub(crate) enum PrefillResidentLayerCache {
    /// `base` : lignes absolues absentes devant `key`/`value` (couche
    /// glissante bornée à sa fenêtre), 0 sinon.
    Full {
        key: PrefillKvRows,
        value: PrefillKvRows,
        kv_dim: usize,
        placement: PrefillKvPlacement,
        base: usize,
    },
    Linear {
        state: LinearAttentionMetalState,
    },
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct MetalBufferKey {
    source: MetalBufferSource,
    len: usize,
    element: MetalBufferElement,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum MetalBufferSource {
    Micro {
        weight_id: u64,
        scales: bool,
    },
    Pointer(usize),
    Affine {
        weight_id: u64,
        part: AffineWeightPart,
    },
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum AffineWeightPart {
    Packed,
    Scales,
    Biases,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ScratchBufferKey {
    label: &'static str,
    len: usize,
    element: MetalBufferElement,
    // Slot de flux (light-batch) : deux flux concurrents qui passent par les
    // mêmes labels reçoivent des buffers DISJOINTS au lieu de s'aliaser.
    namespace: u64,
    /// Moteur serve (`--engines`) : 0 hors multi-moteur.
    engine: u32,
}

#[derive(Debug)]
struct ScratchBufferEntry {
    buffer: Buffer,
    last_used: u64,
}

#[derive(Debug, Default)]
struct ScratchBufferCache {
    entries: HashMap<ScratchBufferKey, ScratchBufferEntry>,
    total_bytes: u64,
    clock: u64,
}

impl ScratchBufferCache {
    fn next_use(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum MetalBufferElement {
    U8,
    F32,
    U32,
    Bf16,
}

#[cfg(test)]
pub(crate) mod weight_file_tests;

#[cfg(test)]
pub(crate) use linear_attention_encode::{linear_nax_hv32_calls, with_linear_nax_disabled};
