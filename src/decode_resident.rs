//! Resident GPU state for "1 token = 1 command buffer" decode.
//!
//! Foundation of slice 1b/1c of resident decode. The current decode does one
//! `commit`+`wait`+readback per operation (~80-120 syncs/token,
//! `wait_us` ≈ 91 % of the measured time/token): the CPU and the GPU never
//! overlap. The resident path aims for a single command buffer per token, with
//! intermediate tensors staying **GPU-resident** and a single CPU read
//! at the end (the token id).
//!
//! This module isolates the **ownership/liveness discipline of Metal buffers** out of
//! the `metal_backend` module and locks it down with differential tests.
//! It answers three reservations from the Codex review:
//!  - **(B) scratch aliasing.** `MetalExecutor::scratch_buffer` returns the SAME
//!    `MTLBuffer` per label (`metal_backend`), so two live
//!    tensors sharing a label alias silently. Here the scratch is **leased**
//!    ([`ScratchLease`]): two live leases NEVER share a buffer;
//!    only leases with disjoint liveness reuse one. The scratch handle is
//!    a `&GpuTensor` borrowed from the lease, so the borrow checker forbids encoding an
//!    op after the scratch is released (no clobbering of a buffer returned to the
//!    pool while the GPU still references it).
//!  - **(C) concurrency.** A [`DecodeResidentState`] = ONE decode; never
//!    shared between two simultaneous decodes. Serialization of decodes is
//!    guaranteed on the reti side (one active LLM decode at a time); here the state is
//!    deliberately designed to live as a local of the generation session.
//!  - **(D) resident state cloneable without aliasing.** No `Clone` impl: like
//!    `LinearAttentionCache` (which sets its Metal state to `None` on clone), a
//!    resident GPU state is bound to a session and must never be aliased by copy.
//!
//! Reservation **(E)**: this module IS milestone 1a.5 (minimal building blocks + liveness test
//! on synthetic layers) to de-risk before 1b.

use crate::metal_backend::{
    commit_and_wait, read_f32_buffer, LinearAttentionMetalState, LinearAttentionStepSpec,
    LinearAttnResidentDims, MetalExecutor, MetalLinearAttnResidentDenseWeights,
    MetalLinearWeightBuffers, MetalMoeRoutedWeights, MetalMoeSharedWeights,
};
use crate::{InferError, Result};
use metal::{
    Buffer, BufferRef, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLResourceOptions, MTLSize,
};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

mod arena;
mod attention;
mod dense_tail;
#[cfg(feature = "devtools")]
pub(crate) mod dflash;
mod duo;
mod flash_next;
#[cfg(feature = "devtools")]
pub use flash_next::{dflash_qwen4_ids, Qwen4DFlashStats};
pub use flash_next::{greedy_qwen4_ids, speculative_qwen4_ids, FlashNextGenerator, Qwen4GreedyRun};
mod gpu_position;
mod kernels;
mod kv_quant;
mod layers;
mod moe_tail;
mod multi;
mod olala;
pub(crate) use olala::{OlalaSampling, OlalaSession, OlalaStateMode};
mod rows;
#[cfg(feature = "tts")]
mod tts_layer;
#[cfg(feature = "tts")]
mod tts_sampler;
mod types;
mod utils;

#[cfg(test)]
mod rope_tests;
#[cfg(test)]
mod rows_nax_tests;
#[cfg(test)]
mod rows_tree_tests;
#[cfg(test)]
mod sink_tests;
#[cfg(test)]
mod tests;

pub(crate) use self::arena::{
    install_pipeline_scratch_slot, GpuElement, GpuTensor, ScratchLease, ScratchPool,
};
#[cfg(test)]
pub(crate) use self::attention::ROPE_APPEND_KV_HITS;
pub(crate) use self::attention::{FullAttentionMetalState, KvSegment};
pub(crate) use self::gpu_position::{check_gpu_position_rows, GpuPosition};
pub(crate) use self::kv_quant::KvFormat;
#[cfg(test)]
pub(crate) use self::layers::QKV_CONCAT_NO_GATE_HITS;
pub(crate) use self::multi::MultiFullAttnStream;
#[cfg(feature = "tts")]
pub(crate) use self::tts_layer::TtsCpLayerWeights;
#[cfg(feature = "tts")]
pub(crate) use self::tts_sampler::{TtsCodebookSample, TTS_SAMPLER_MAX_VOCAB, TTS_SAMPLER_TRACE_K};
pub(crate) use self::types::{
    FullAttnDenseLayerWeights, FullAttnLayerDims, FullAttnLayerWeights, FullAttnRoutedLayerWeights,
    GemmaDenseTailWeights, GemmaMoeTailWeights, GemmaParallelMoeTailWeights, GpuSectionTimer,
    LinearAttnDenseLayerWeights, LinearAttnLayerWeights, MtpD2Segments,
};
#[cfg(test)]
pub(crate) use self::utils::with_kv_format_override;
pub(crate) use self::utils::{
    kv_bf16_dense, kv_bf16_dense_by_default, kv_element_bytes, resident_kv_bytes,
};

/// Resident state of ONE decode (reservations C/D).
///
/// Holds the `Device`, the **persistent** buffers (future full-attn KV cache,
/// conv/ssm linear-attn, residual ping-pong, alive until drop) and the
/// [`ScratchPool`] of transient intermediates. Deliberately **not
/// cloneable**: a resident GPU state is bound to a session.
#[derive(Debug)]
pub(crate) struct DecodeResidentState {
    device: Device,
    queue: CommandQueue,
    options: MTLResourceOptions,
    persistent: Vec<Buffer>,
    scratch: ScratchPool,
    pipeline_scratch: Vec<ScratchPool>,
    attention_decode_naive: ComputePipelineState,
    attention_decode_flash: ComputePipelineState,
    attention_decode_flash_d256: ComputePipelineState,
    attention_decode_2pass_1: ComputePipelineState,
    attention_decode_2pass_1_d128: ComputePipelineState,
    attention_decode_naive_bf16: ComputePipelineState,
    attention_decode_flash_bf16: ComputePipelineState,
    attention_decode_flash_d256_bf16: ComputePipelineState,
    attention_decode_2pass_1_bf16: ComputePipelineState,
    attention_decode_2pass_1_d128_bf16: ComputePipelineState,
    attention_decode_2pass_2: ComputePipelineState,
    attention_decode_2pass_2_d128: ComputePipelineState,
    split_q_gate_kernel: ComputePipelineState,
    attn_gate_kernel: ComputePipelineState,
    rope_decode_kernel: ComputePipelineState,
    copy_at_kernel: ComputePipelineState,
    copy_at_f32_to_bf16_kernel: ComputePipelineState,
    copy_at_bf16_kernel: ComputePipelineState,
    copy_at_bf16_to_f32_kernel: ComputePipelineState,
    /// Rotation of K and fused K/V append, f32 then bf16 KV.
    rope_append_kv_kernels: [ComputePipelineState; 4],
    /// GPU position kernels (MTP block), compiled on first use only.
    gpu_position_kernels: OnceLock<gpu_position::GpuPositionKernels>,
    /// Kernels of the fused row-wise full-attn path, compiled on first use.
    rows_kernels: OnceLock<rows::RowsKernels>,
    /// Quantized KV kernels, compiled when the first quantized KV is built.
    kv_quant_kernels: OnceLock<kv_quant::KvQuantKernels>,
    /// Attention kernels with learned sinks (flint), compiled on first use.
    sink_kernels: OnceLock<attention::SinkKernels>,
    /// TTS codebook sampling on GPU, compiled on first use.
    #[cfg(feature = "tts")]
    tts_sampler_kernel: OnceLock<tts_sampler::TtsSamplerKernel>,
    /// Per-section instrumentation (slice 3), active if `SARAGOSSA_RUST_GPU_COUNTERS`.
    timer: Option<GpuSectionTimer>,
    /// Stream slot (light-batch): namespace of the label-keyed scratch of
    /// the shared executor. `0` = historical single stream.
    scratch_namespace: u64,
}
