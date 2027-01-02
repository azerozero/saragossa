//! Metal kernels driven from Rust for the experimental GPU backend.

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
/// Rows per tile (single expert) of the tiled grouped MoE kernels.
const MOE_COOP_TILED_BM: usize = 32;
/// Rows per tile of the 16 x 32 grouped MoE kernels.
pub(crate) const MOE_COOP_TILE_M: usize = 16;
const FAST_QMV_U2_BITS: usize = 2;
const FAST_QMV_U3_BITS: usize = 3;
const FAST_QMV_U5_BITS: usize = 5;
const FAST_QMV_U6_BITS: usize = 6;
/// Kept in sync with `U6_QMM_MAX_BATCH` to split batches without overflow.
const U6_QMM_BATCH_TILE: usize = 8;

mod attention;
pub(crate) use attention::{
    check_kv_ring, dispatch_row_groups, DifferentialOutput, OnlineAttention, OnlineAttentionSpec,
    RowRmsNorm, TiledAttention,
};
mod attention_checks;
mod micro;
mod na_exact;
pub(crate) use attention_checks::check_threadgroup_size;
mod barriers;
mod buffers;
mod byte_helpers;
mod core;
mod dimensions;
mod dn_prefill;
mod eligibility;
mod encoder_stage;
pub(crate) use encoder_stage::{at_encoder_stage, EncoderStageHook};
#[cfg(test)]
pub(crate) use encoder_stage::{capture_dispatch_paths, time_encoder_stages};
mod flags;
mod hc_up_mix;
pub(crate) use hc_up_mix::HcUpMix;
mod kernel_timing;
#[cfg(any(feature = "devtools", test))]
pub(crate) use kernel_timing::device_counter_sets;
#[cfg(feature = "devtools")]
pub(crate) use kernel_timing::{resolve_range as resolve_timestamp_range, resolve_timestamps};
pub(crate) use kernel_timing::{DispatchSlot, KernelTiming, Passes};
mod lightbatch_duo;
mod lightbatch_multi;
mod linear_attention;
mod memory;
mod state_snapshot;
pub(crate) use state_snapshot::LinearSnapshotLayout;
mod linear_attention_encode;
pub(super) use linear_attention_encode::LinearAttnBatchLayout;
pub(crate) use linear_attention_encode::StatefulScan;
mod lm_head;
mod matmul;
#[cfg(feature = "decision")]
pub(crate) use matmul::DENSE_BF16_GEMM_MIN_BATCH;
mod matmul_align64;
mod matmul_encode;
mod matmul_linear;
mod matmul_u8;
pub(crate) use matmul_linear::LinearNaxInput;
mod matmul_resident;
mod matmul_select;
mod matmul_weight;
mod moe;
mod moe_encode;
#[cfg(test)]
pub(crate) use self::moe_encode::{force_next_topk, forced_topk_pending, take_last_topk_indices};
mod moe_na;
mod moe_seg;
mod moe_shared;
mod moe_slot_order;
pub(crate) mod mtp_control;
mod mtp_seed;
#[cfg(all(test, feature = "devtools"))]
pub(crate) mod row_trace;
mod shared_rows;
pub(crate) use self::mtp_seed::{MtpPrefillSeed, MtpSeedStates, MtpSeedWeights};
pub(crate) use self::shared_rows::{
    allocation_identity, InPlaceClaim, KvSegment, PrefillKvRows, SharedBf16Rows, SharedF32Rows,
    SharedRows,
};
mod na_gemm;
mod nax_rows;
pub(crate) use self::nax_rows::{NaxRowsAttention, NaxRowsBuffers, NaxRowsDispatch};
pub(crate) mod ops;
mod pipelines;
#[cfg(test)]
pub(crate) use self::flags::with_metal_fast_math_override;
pub use self::pipelines::compile_options;
pub(crate) use self::pipelines::supports_native_nax;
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
pub(crate) use self::moe_seg::moe_seg_calls;
#[cfg(test)]
pub(crate) use self::prefill::routed_coop_trace_for_test;
#[cfg(feature = "decision")]
pub(crate) use self::prefill::with_decision_segments;
#[cfg(test)]
pub(crate) use self::prefill::with_prefill_kv_layout_override;
pub(crate) use self::prefill::with_prefill_kv_reserve;
#[cfg(test)]
pub(crate) use self::prefill::{with_router_capture, RouterCapture};
pub(crate) mod observer;
mod profiling;
pub(crate) mod resident_buffers;
pub(crate) mod rope;
mod scratch;
pub(crate) use scratch::{ScratchLease, ScratchPool};
// Foundation of the sparse K/V: only its tests use it before A2 (outside
// `checked_buffer`, the shared checked allocation).
mod bf16_encode;
#[cfg_attr(not(test), expect(dead_code, reason = "wired in A2"))]
mod sparse;
pub(crate) use self::sparse::checked_buffer;
#[cfg(test)]
pub(crate) mod tests;
#[cfg_attr(not(test), expect(dead_code, reason = "wired in A2"))]
mod transfer;
// DFlash verification tree: built by the DFlash loop (devtools).
#[cfg_attr(
    not(any(feature = "devtools", test)),
    expect(dead_code, reason = "tree built by the DFlash loop (devtools)")
)]
mod verify_tree;
#[cfg(any(feature = "stt", feature = "diar"))]
#[cfg_attr(not(feature = "stt"), allow(dead_code))]
mod whisper_encode;

#[doc(hidden)]
pub use self::barriers::dump_commit_components;
pub(crate) use self::barriers::{command_buffer_gpu_ns, command_buffer_gpu_times};
pub(crate) use self::barriers::{
    commit_and_wait, commit_and_wait_measured, commit_and_wait_with, commit_and_wait_with_measured,
    commit_nonblocking, duty_pause, install_dispatch_barrier_scope, post_dispatch_barrier,
    submit_unobserved, wait_for_completion, EncoderEndGuard,
};
#[cfg(test)]
pub(crate) use self::barriers::{take_duty_trace, TRACE_UNTHROTTLED_DUTY};
pub(crate) use self::byte_helpers::read_u16_buffer;
#[cfg(any(feature = "tts", feature = "denoise"))]
pub(crate) use self::byte_helpers::shared_f32_buffer;
#[cfg(test)]
pub(crate) use self::byte_helpers::write_u8_buffer;
pub(crate) use self::byte_helpers::{
    read_f32_buffer, read_f32_buffer_at, read_step_buffer, read_u32_buffer,
};
pub(crate) use self::byte_helpers::{
    write_f32_buffer, write_f32_buffer_at, write_f32_rows, write_step_buffer, write_step_buffer_at,
    write_u16_buffer_at, write_u32_buffer,
};
use self::core::*;
pub(crate) use self::dimensions::{LinearAttentionStepSpec, LinearAttnResidentDims};
#[cfg(feature = "devtools")]
pub(crate) use self::eligibility::dflash_skinny_bf16;
#[cfg(any(feature = "devtools", test))]
pub(crate) use self::eligibility::install_qmm_skinny_bf16_scope;
pub(crate) use self::eligibility::{
    qmm8_enabled, qmm_na_min_batch, qmv_rows_enabled, row_exact_scope, trace_skinny_settings,
    with_fast_matmuls, with_row_exact_matmuls,
};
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
pub(crate) use self::na_exact::NA_EXACT_MIN_BATCH;
use self::na_gemm::NA_GEMM_SRC;
use self::observer::{DispatchEncoder, StageEncoder};
#[cfg(test)]
use self::pipelines::KernelSources;
use self::pipelines::{cached_pipeline, LazyPipeline};
pub(crate) use self::pipelines::{compile_batches, compile_library, named_pipeline, pipeline};
#[cfg(test)]
pub(crate) use self::profiling::{capturing_paths, take_dispatch_shapes_for_test};
#[doc(hidden)]
pub use self::profiling::{
    decode_profile_dispatch_shapes_snapshot, decode_profile_dispatch_sites_snapshot,
    decode_profile_gpu_ns, decode_profile_snapshot, DispatchProfileShape, DispatchProfileSite,
};
pub(crate) use self::profiling::{decode_profile_sites_enabled, decode_profile_thread_dispatches};
pub(crate) use self::profiling::{profile_dispatch, profile_dispatch_shape, trace_dispatch_path};
pub(crate) use self::scratch::install_scratch_namespace;
pub use self::scratch::set_scratch_engine;
#[cfg(test)]
pub(crate) use self::verify_tree::with_verify_strict_override;
pub(crate) use self::verify_tree::{
    install_request_greedy_scope, install_verify_greedy_scope, install_verify_tree_scope,
    request_greedy, verify_rows_nax_allowed, verify_strict_active, verify_tree, VerifyTree,
};

/// qmv-T dispatches encoded on this thread (strict-mode oracles).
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
            "MoE Metal top_k={top_k} invalid for {expert_count} experts (max={MAX_MOE_TOP_K})"
        )));
    }
    Ok(())
}

fn affine_packed_offset(weight: &AffineQuantizedTensor) -> Result<NSUInteger> {
    let offset = weight
        .packed_metal_view()
        .map_or(0, |(_, offset_bytes)| offset_bytes);
    checked_nsuint(offset, "packed weight offset")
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

/// Runs the first Metal kernels of the experimental Rust backend.
#[derive(Debug)]
#[cfg_attr(
    not(all(feature = "stt", feature = "tts")),
    allow(
        dead_code,
        reason = "the shared pipelines keep a uniform initialization across builds"
    )
)]
pub struct MetalExecutor {
    pub(crate) qwen_ops: crate::runtime_flags::QwenOps,
    pub(crate) gemma_ops: crate::runtime_flags::GemmaOps,
    #[cfg(feature = "tts")]
    pub(crate) tts_predictor_ops: bool,
    kernel_profile: crate::KernelProfile,
    rope_frequencies: rope::RopeFrequencyCache,
    pub(crate) native_nax: bool,
    device: Device,
    queue: CommandQueue,
    dense_matmul_rhs_t_f32: ComputePipelineState,
    dense_qmv_rhs_bf16_f32: ComputePipelineState,
    dense_qmv_rhs_bf16_stage_f32: ComputePipelineState,
    dense_qmv_fast_f32: ComputePipelineState,
    qwen4_dec_router_wide_f32: ComputePipelineState,
    qwen4_dec_topk8_par_f32: ComputePipelineState,
    qwen4_dec_combine_f32: ComputePipelineState,
    shared_u8: Option<moe_shared::shared_u8::Pipelines>,
    moe_decode: Option<ops::moe::decode::Pipelines>,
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
    swiglu_bf16: LazyPipeline,
    dn_rms_gate_bf16: LazyPipeline,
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
    /// Flash-Next: l2 norms of q/k (unscaled epsilon).
    linear_attn_norm_gates_l2_dk128_f32: ComputePipelineState,
    linear_attn_conv_norm_gates_k4_dk128_f32: ComputePipelineState,
    linear_attn_conv_norm_gates_k4_dk128_batch_f32: ComputePipelineState,
    /// Flash-Next: batched conv + l2 norms + gates, bits of the single-row sequence.
    linear_attn_conv_norm_gates_k4_dk128_l2_batch_f32: ComputePipelineState,
    linear_attn_conv_state_shift_f32: ComputePipelineState,
    /// Tree verification (DFlash): conv by ancestors, one-row conv window and
    /// gated-delta scan per parent.
    linear_attn_conv_norm_gates_k4_dk128_tree_f32: ComputePipelineState,
    linear_attn_conv_state_tree_f32: ComputePipelineState,
    linear_attn_gated_delta_tree_journal_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_f32: ComputePipelineState,
    linear_attn_gated_delta_dk128_tg4_f32: ComputePipelineState,
    dn_pipelined: LazyPipeline<Option<ComputePipelineState>>,
    hc_up_mix: LazyPipeline<hc_up_mix::Pipelines>,
    na_source: std::borrow::Cow<'static, str>,
    dn_u8_library: LazyPipeline<metal::Library>,
    dn_u8_gemm: [LazyPipeline<Option<ComputePipelineState>>; 2],
    dn_prework: LazyPipeline,
    dn_norm_gate: LazyPipeline,
    linear_attn_gated_delta_seq_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_seq_capture_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_replay_dk128_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_seq_dk128_bf16_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_dk128_bf16_tg4_f32: ComputePipelineState,
    linear_attn_gated_delta_inv_dk128_tg4_f32: ComputePipelineState,
    linear_attn_rms_gate_f32: ComputePipelineState,
    linear_attn_rms_gate_dv128_f32: ComputePipelineState,
    /// Flash-Next: output gate sigma(z) instead of SiLU(z).
    linear_attn_rms_gate_sigmoid_dv128_f32: ComputePipelineState,
    linear_attn_rms_gate_batch_dv128_f32: ComputePipelineState,
    /// Flash-Next: batched σ(z) output gate.
    linear_attn_rms_gate_sigmoid_batch_dv128_f32: ComputePipelineState,
    affine_gather_matmul_rhs_t_u32_f32: ComputePipelineState,
    affine_gather_qmv_fast_u3_gs64_f32: ComputePipelineState,
    affine_gather_qmv_fast_u4_gs64_f32: ComputePipelineState,
    /// Twin of the u4 gather visiting the slots in a given order (`moe_slot_order`).
    affine_gather_qmv_fast_u4_gs64_ordered_f32: ComputePipelineState,
    /// Two-slot twin of the ordered u4 gather, with two slots of one
    /// expert per threadgroup (`moe_slot_order`).
    affine_gather_qmv_fast_u4_gs64_multi2_f32: ComputePipelineState,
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
    /// Two-slot twin of the ordered fused u4 gate/up gather.
    affine_gather_gate_up_swiglu_fast_u4_gs64_multi2_f32: ComputePipelineState,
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
    /// Twin of `attention_prefill_sink_f32` on a K/V stored in bf16.
    attention_prefill_sink_bf16: ComputePipelineState,
    causal_attention_prefill_batch_long_d128_f32: ComputePipelineState,
    causal_attention_prefill_batch_long_d256_f32: ComputePipelineState,
    causal_attention_prefill_batch_gqa8x4_d256_f32: ComputePipelineState,
    causal_attention_prefill_steel_d256_f32: Option<ComputePipelineState>,
    /// Causal Steel d128 with sinks (flint full layers); `None` if it does not
    /// compile, the `attention_prefill_sink_f32` kernel then takes over.
    attention_prefill_steel_sink_d128_f32: Option<ComputePipelineState>,
    /// Same Steel d128 with sinks, K/V read in bf16; `None` if it does not
    /// compile, the `attention_prefill_sink_bf16` twin then takes over.
    attention_prefill_steel_sink_d128_kv_bf16: Option<ComputePipelineState>,
    /// bf16 storage of the prefill K/V allowed for the sink layers (read from the
    /// opt-in flag, forced in tests).
    prefill_kv_bf16_store_sinks: bool,
    /// Choice of the Steel with sinks (read from the flag, forced in tests).
    prefill_sink_steel: bool,
    /// Floor of `in_dim`/`out_dim` of the NA u4 gs64 GEMM: 2048 by default,
    /// lowered for flint and the Qwen MoE by [`Self::enable_flint_small_nax_gemm`].
    qmm_na_u4_min_dim: usize,
    /// Under the floor, bf16x4 instead of bf16x3: Qwen MoE by default
    /// ([`Self::set_small_nax_gemm_x4`]), never flint nor the k/v of the 27B.
    qmm_na_u4_x4: bool,
    /// `weight_id` of the weights opened to the NA u4 GEMM under the floor: the
    /// k/v of the full layers of the target model
    /// ([`Self::allow_qmm_na_u4_x3_weight`]). Empty by default.
    qmm_na_u4_x3_weights: Vec<u64>,
    /// K/V of the sliding sink layers bounded to the window (read from the flag,
    /// forced in tests).
    prefill_window_kv: bool,
    /// NAX d128 without sinks; naive fallback if absent.
    causal_attention_prefill_nax_d128: Option<attention::NaxCausalAttention>,
    causal_attention_prefill_steel_nax_d256: Option<attention::NaxCausalAttention>,
    /// NAX d128 with sinks (flint full layers, bf16 K/V); `None` without the
    /// flag or if it does not compile, the bf16 Steel d128 then takes over.
    attention_prefill_nax_sink_d128: Option<attention::NaxCausalAttention>,
    /// NAX d128 with sinks and window (flint sliding layers, bf16 K/V);
    /// `None` without the flag or if it does not compile, the bf16 naive kernel takes over.
    attention_prefill_nax_sink_d128_window: Option<attention::NaxCausalAttention>,
    /// bf16 mirror of the K/V for the chunked NAX (read from the flag, forced in tests).
    prefill_kv_bf16_mirror: bool,
    /// Minimum length (total rows) of a chunked prefill whose K/V is stored in
    /// bf16; `None` without the flag or with a non-bf16 arena (forced in
    /// tests).
    prefill_kv_bf16_store_min_rows: Option<usize>,
    noncausal_attention_prefill_f32: ComputePipelineState,
    steel_attention_f32_bq32_bk32_bd64: Option<ComputePipelineState>,
    decision_attention_nax: Option<attention::NaxCausalAttention>,
    add_rms_norm_row_f32: ComputePipelineState,
    topk_softmax_f32: ComputePipelineState,
    /// Top-k softmax 256 < experts <= 1024, one thread per logit.
    topk_softmax_wide_f32: ComputePipelineState,
    /// Forced top-k of the oracles, compiled only for tests.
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
    /// Neural Accelerators GEMM (`matmul2d`, bf16-in/f32-out); `None` if
    /// MetalPerformancePrimitives is not available (macOS < 26).
    na_gemm_bf16: Option<ComputePipelineState>,
    /// Non-transposed weights, including narrow output tails, for opt-in linear GEMMs.
    na_gemm_bf16_nt: Option<ComputePipelineState>,
    /// Whisper encoder variant closer to the MLX Steel NAX tiling (BN=128).
    na_gemm_bf16_bn128: Option<ComputePipelineState>,
    /// MLX NAX gated delta (MoE: 16/32 heads, dk = dv = 128).
    pub(super) gated_delta_nax_hk16_hv32: Option<ComputePipelineState>,
    /// MLX NAX gated delta (27B: 16/48 heads, dk = dv = 128).
    pub(super) gated_delta_nax_hk16_hv48: Option<ComputePipelineState>,
    na_gemm_coop_qb: Option<ComputePipelineState>,
    na_gemm_coop_qb_gs128: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_gs128: Option<ComputePipelineState>,
    qwen4_u8_tiled: [Option<ComputePipelineState>; matmul_u8::U8_PIPELINES.len()],
    qwen4_u8_reduce: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u4: Option<ComputePipelineState>,
    /// Prefill tiled u3/u5/u6 gs64 GEMMs, same tiling as u4.
    na_gemm_coop_qb_tiled_u3: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u5: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u6: Option<ComputePipelineState>,
    /// Tiled u4 bf16x3 GEMM with an f32 lhs, reserved for the projections under
    /// the default floor (small flint shapes, `=x3` on the Qwen MoE).
    na_gemm_coop_qb_tiled_u4_x3: Option<ComputePipelineState>,
    /// bf16x4 variant (lo*lo added), default of the Qwen MoE
    /// (`SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM=0` turns it off).
    na_gemm_coop_qb_tiled_u4_x4: Option<ComputePipelineState>,
    /// Tiled GEMM with dense bf16 weights `[N,K]` and an f32 lhs split into hi + lo,
    /// for the prefill of BF16 models.
    na_gemm_bf16_nt_tiled_x2: Option<ComputePipelineState>,
    /// Same hi + lo GEMM, any N (b/a projections, opt-in).
    na_gemm_bf16_nt_tiled_x2_maskn: Option<ComputePipelineState>,
    /// MPP matmul2d with bf16 A and B, B `[N,K]`: reserved for THX-02 decisions.
    na_gemm_bf16_nt_bn128: Option<ComputePipelineState>,
    /// Same matmul2d as `na_gemm_bf16_nt_bn128` on gate and up, SwiGLU as an
    /// epilogue and bf16 H (fused dense bf16 MLP of the prefill, opt-in).
    na_gemm_bf16_nt_gate_up_swiglu: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u4_align64: Option<ComputePipelineState>,
    na_gemm_coop_qb_tiled_u4_gate_up_swiglu: Option<ComputePipelineState>,
    #[cfg(test)]
    na_gemm_coop_qb_grouped: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_gather: Option<ComputePipelineState>,
    /// Retain the same library (including runtime overrides) for lazy Olala pipelines.
    na_library: Option<metal::Library>,
    moe_seg: OnceLock<Option<moe_seg::Pipelines>>,
    /// Gather + ReLU² and scatter share a compact bf16 intermediate.
    na_grouped_relu2: OnceLock<Option<[ComputePipelineState; 2]>>,
    /// Split inputs with a compact f32 intermediate.
    na_grouped_relu2_precise: OnceLock<Option<[ComputePipelineState; 2]>>,
    na_gemm_coop_qb_grouped_gate_up_swiglu: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_gate_up_swiglu_u4: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_scatter: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_scatter_u4: Option<ComputePipelineState>,
    /// Tiled grouped u4 MoE (flint): tiles of one expert with
    /// [`MOE_COOP_TILED_BM`] rows x 64 columns.
    na_gemm_coop_qb_grouped_gate_up_swiglu_u4_tiled: Option<ComputePipelineState>,
    na_gemm_coop_qb_grouped_scatter_u4_tiled: Option<ComputePipelineState>,
    moe_g_fill_u32: Option<ComputePipelineState>,
    moe_g_histogram: Option<ComputePipelineState>,
    moe_g_offsets: Option<ComputePipelineState>,
    moe_g_perm: Option<ComputePipelineState>,
    weight_buffers: Mutex<HashMap<MetalBufferKey, Buffer>>,
    /// Cache of the transposed bf16 weights (rhs^T) for the NA GEMM, keyed by source ptr.
    bf16_rhs_t_cache: Mutex<HashMap<usize, Buffer>>,
    scratch_buffers: Mutex<ScratchBufferCache>,
    moe_stacks: Mutex<HashMap<MoeWeightKey, StackedMoeBuffers>>,
    /// Cache of the concatenations of linear weights (qkv, linear-attn): the
    /// outcome is a pure function of the source weights (invariants), so it is
    /// memoized per process instead of being paid again at each generation.
    /// Key = sequence of the stable identities of the source weights (see
    /// [`ConcatWeightKey`]).
    concat_buffers: Mutex<HashMap<ConcatWeightKey, ConcatCacheEntry>>,
    /// Compiled `kernels.metal` library, kept for the pipelines created on
    /// demand (strict-mode qmv-T, one instance per batch width).
    library: metal::Library,
    micro_library: Mutex<Option<metal::Library>>,
    /// Micro library compiled with fast-math, reserved for the fused MLP.
    micro_fast_library: Mutex<Option<metal::Library>>,
    /// `na_exact.metal`, compiled on first use of the exact NA GEMM.
    na_exact_library: Mutex<Option<metal::Library>>,
    /// qmv-T pipelines already created, per kernel name.
    qmvt_pipelines: Mutex<HashMap<String, ComputePipelineState>>,
    /// Forces the retention of the weight derivatives before freeing their CPU payloads.
    preserve_weight_caches: std::sync::atomic::AtomicBool,
    /// Passes of the scratch purge scope, checked by the tests.
    #[cfg(test)]
    scratch_releases: std::sync::atomic::AtomicUsize,
}

/// Identifies a dense weight by address or a quantized weight by stable ID.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum LinearWeightId {
    Dense(usize),
    Affine(u64),
}

/// Key of the concatenation cache: ordered sequence of the source identities.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct ConcatWeightKey {
    weights: Vec<LinearWeightId>,
}

/// Stable key of the three projections of all the experts of a MoE block.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct MoeWeightKey {
    weights: Vec<[u64; 3]>,
}

/// Memoized outcome of a weight concatenation.
///
/// `Incompatible` captures the structural verdict "these weights do not
/// concatenate" (dense/quantized mix, heterogeneous `in_dim`/quantization):
/// it is an invariant property of the weights, so the caller will always fall
/// back to the `split` path. Memoizing it avoids the partial
/// `extend_from_slice` (copy of the big packed qkv block) paid again at each
/// generation before the failure.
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

/// Flash-Next prefill can collect DFlash taps without rollback captures.
pub(crate) struct LinearAttnRowPrefill<'a> {
    pub pool: &'a mut ScratchPool,
    pub capture_taps: bool,
    /// HC branch mirror, valid through this layer's input projections only.
    pub input_bf16: Option<&'a Buffer>,
    pub projection: Option<ops::linear::ProjectionRows>,
    pub shared_scan: bool,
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
    /// Returns true if the routed experts can go through the coop path.
    ///
    /// Prerequisites of the coop path (`encode_moe_shared_rows_coop`) whose
    /// grouped kernels (`gemm_nax_coop_qb_grouped_*`) would otherwise error. The
    /// routing must fall back to the generic path when false. The shared expert
    /// already goes through the generic matmul (any quantization), so only the
    /// experts count.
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
    /// Returns true if the routed-only tail can use the grouped coop kernels.
    ///
    /// Tests the coop compatibility of the stacked experts alone, without a
    /// resolved router: the router does not condition the coop path, so this
    /// decision is taken before resolving its buffers so that the OFF path
    /// (default) pays no useless resolution.
    pub(crate) fn stacked_coop_compatible(stacked: &StackedMoeBuffers) -> bool {
        let bits = stacked.gate.bits;
        let ok = |b: &StackedAffineBuffers| {
            // The loaders mask neither the quantized groups (64), nor
            // the K fragments (16), nor the N output columns (32).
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

/// Weights of a resident linear-attn step (references; shared per-op <-> 1c).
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
    /// Capture 0 of a series in journal mode (`lease_linear_attn_state_captures`):
    /// its `ssm` receives the input state and the `ssm` of capture 1 the
    /// delta/k/decay journal; the `ssm` of the following captures are not
    /// written. False everywhere else.
    ssm_journal: bool,
    /// Capture series of a verification tree (DFlash): the `ssm` of capture 0
    /// receives the tree scan journal (the input state stays in the state
    /// itself), each capture `r` the conv window after row `r`.
    /// The `ssm` of the following captures are never read nor written.
    tree: bool,
}

#[cfg(test)]
impl LinearAttentionMetalState {
    /// Oracles: state bits, conv window then SSM (bf16 widened to `u32`).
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
        /// Learned sinks `[q_heads]` (flint): attention through
        /// `attention_prefill_sink_f32`, otherwise the sink-less kernels unchanged.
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
            reason = "variant built only by the oracle before the gate opens in phase 5"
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
            reason = "variant built only by the oracle before the gate opens in phase 5"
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
        /// Flint MoE: sigmoid router and shared expert without a gate, added
        /// as is; `None` keeps the legacy softmax routing.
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

/// Bounded resident captures, in the layer order requested by the caller.
pub(crate) struct PrefillCaptures {
    /// Absolute position of the first kept row, prefix included.
    pub from: usize,
    /// `[kept, layers * hidden]`, directly usable by the drafter.
    pub hidden: Tensor,
}

/// Input of a resident prefill.
#[derive(Clone, Copy)]
pub(crate) enum PrefillInput<'a> {
    /// Residual stream already embedded `[rows, hidden]`.
    Hidden(&'a Tensor),
    /// Supplied embeddings and per-row positions, without a vision encoder.
    PositionedHidden(&'a Tensor, &'a [[usize; 3]]),
    /// Tokens embedded on the GPU chunk by chunk: neither a CPU `[rows, hidden]`
    /// nor its GPU copy (2 x 5.4 GB at 256k on the 27B). Reserved for an
    /// embedding whose Metal gather is byte-for-byte the CPU one.
    Tokens {
        ids: &'a [usize],
        embedding: &'a EmbeddingWeight,
        scale: f32,
        recast_bf16: bool,
    },
}

/// Already computed prefix of an extended prefill: `rows` positions, then per
/// layer the CPU KV `[rows, kv_dim]` or the GPU linear state, updated in place.
pub(crate) struct PrefillResidentPrefix<'a> {
    pub rows: usize,
    pub layers: Vec<PrefillResidentPrefixLayer<'a>>,
    /// Recheck shared prefill admission once the in-place claims are held.
    pub copy_guard: Option<&'a crate::memory_guard::MemoryGuard>,
}

pub(crate) enum PrefillResidentPrefixLayer<'a> {
    /// K and V rows of the prefix, in contiguous segments laid end to end.
    /// `in_place`: K and V buffers that already carry the whole prefix from
    /// their start (shared view of a cold prefill); if they have room for the
    /// new rows, the extension writes there after it instead of copying the
    /// prefix into a new buffer.
    /// `base`: rows absent in front of the segments (sliding layer bounded to
    /// its window), which then cover `[base, rows)`.
    Full {
        key: Vec<KvSegment<'a>>,
        value: Vec<KvSegment<'a>>,
        in_place: Option<[metal::Buffer; 2]>,
        base: usize,
    },
    Linear {
        state: &'a LinearAttentionMetalState,
    },
}

/// What the `key`/`value` of a [`PrefillResidentLayerCache::Full`] carry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PrefillKvPlacement {
    /// The new rows alone (or a whole cold prefill): they are appended to the
    /// cache segments.
    Appended,
    /// The whole K/V, prefix copy included, as the full view of a new buffer.
    CopiedPrefix,
    /// The whole K/V, as the full view of the same allocation as the prefix,
    /// derived from its view: the new rows were written there in place under
    /// claim, with no copy and no new reservation.
    ExtendedInPlace,
}

impl PrefillKvPlacement {
    /// `key`/`value` replace the cache segments instead of being appended to
    /// them (the snapshots keep theirs).
    pub(crate) fn replaces_segments(self) -> bool {
        self != Self::Appended
    }
}

#[derive(Debug)]
pub(crate) enum PrefillResidentLayerCache {
    /// `base`: absolute rows absent in front of `key`/`value` (sliding layer
    /// bounded to its window), 0 otherwise.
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
pub(crate) struct ScratchBufferKey {
    label: &'static str,
    len: usize,
    element: MetalBufferElement,
    // Stream slot (light-batch): two concurrent streams going through the same
    // labels get DISJOINT buffers instead of aliasing.
    namespace: u64,
    /// Serve engine (`--engines`): 0 outside multi-engine.
    engine: u32,
}

impl ScratchBufferKey {
    fn current(label: &'static str, len: usize, element: MetalBufferElement) -> Self {
        Self {
            label,
            len,
            element,
            namespace: current_scratch_namespace(),
            engine: current_scratch_engine(),
        }
    }

    fn bytes(self) -> u64 {
        let width = match self.element {
            MetalBufferElement::U8 => 1,
            MetalBufferElement::Bf16 => 2,
            MetalBufferElement::F32 | MetalBufferElement::U32 => 4,
        };
        (self.len as u64).saturating_mul(width)
    }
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
    fn resolved_key(&self, key: ScratchBufferKey) -> ScratchBufferKey {
        let len = scratch_len_for_rows(key.len, |len| {
            self.entries.contains_key(&ScratchBufferKey { len, ..key })
        });
        ScratchBufferKey { len, ..key }
    }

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
