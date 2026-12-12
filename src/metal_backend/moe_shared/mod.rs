//! Metal encoding of the MoE with shared expert (Qwen3-MoE: routed + shared).
//!
//! RESIDENT path: everything is encoded in the encoder supplied by the caller
//! (resident decode, prefill, light-batch duo), with no commit or intermediate
//! readback; the selected expert indices stay on the GPU.
//!
//! # Phases of a forward (one token)
//!
//! 1. **Router**: QMV `input × router` → router logits (`expert_count`).
//! 2. **Top-k gating**: `topk_softmax` kernel → `indices` (u32) + `scores`
//!    (f32). "norm_topk_prob" semantics: stable softmax (max subtracted)
//!    restricted to the k max logits, so the k scores sum to 1. Ties
//!    broken by the lowest index, same rule as the stable CPU sort
//!    of `mlp::top_k_indices` (up to the sign of zero: `total_cmp` orders
//!    `-0.0 < +0.0` where the kernel treats them as equal).
//! 3. **Routed gather**: gate/up projections of the k experts, read through
//!    GPU indirection in the stacked weights (`stacked`) via `indices`.
//! 4. **Expert activation**: `silu(gate) ⊙ up → hidden` for Qwen, or
//!    `gelu_tanh(gate) ⊙ up` for Gemma. The gate+up+SwiGLU fusion stays reserved
//!    to the Qwen path; Gemma reuses the unfused gather then `geglu_tanh_f32`.
//! 5. **Down**: down-proj gather per expert → `top_k` rows of `out_dim`.
//! 6. **Combine**: `Σ scores·down` (+ attention residual if `residual`)
//!    then gated shared expert: `out += σ(gate_scalar) · shared_down`.
//!
//! The shared expert (dense SwiGLU MLP + sigmoid scalar gate) follows the same
//! projection/SwiGLU/down steps, without routing. Opportunistic u8 fusions
//! (qmv+scalar gate, gate+up+SwiGLU+gate, weighted down+residual+shared)
//! reduce the number of dispatches (the MoE decode is dispatch-bound), and
//! each keeps an unfused fallback with an identical result.
//!
//! # Routed‖shared overlap (`moe_shared_route_overlap_enabled`)
//!
//! By default, `encode_moe_shared_buffers` reorders the encoding into waves:
//! routed AND shared projections, barrier, remaining SwiGLUs, barrier, routed
//! AND shared down, barrier, combine. As the two chains have no cross
//! dependency before the combine, they can overlap on the GPU.
//! In this window the per-dispatch barriers (`post_dispatch_barrier`)
//! are suspended (`suspend_dispatch_barrier_scope`), with no effect under the
//! SERIAL encoder, which already orders its dispatches. Under the
//! CONCURRENT encoder (`resident_concurrent_enabled`), the overlap corrupts the
//! output (gibberish) despite disjoint scratch and explicit phase barriers
//! (subtle semantics of concurrent dispatch), so the per-dispatch barriers
//! stay ACTIVE (`install_dispatch_barrier_scope`) in
//! this mode, routed/shared serialized but correct. The prod serial path
//! stays byte-identical with or without the reordering.
//!
//! # Scratch: memoization and aliasing invariants
//!
//! The scratch buffers come from `private_*_buffer`, memoized by (label, size,
//! element, namespace): the same label returns the SAME `MTLBuffer` from one call
//! to the next, so all the layers of a forward share a single set of
//! scratch. This is valid because the phases of a layer are ordered by
//! the barriers and the layers follow each other in the command buffer.
//! Invariants:
//!
//! - the routed and shared labels are pairwise DISJOINT (test
//!   `moe_shared_route_overlap_buffers_are_disjoint`), a precondition of the
//!   routed‖shared overlap;
//! - `output_buffer` is written by the routed combine then re-read/rewritten
//!   by the shared add (`add_sigmoid_scaled`): never aliased to a scratch;
//! - the light-batch isolates its streams by scratch namespace
//!   (`install_scratch_namespace`), without changing the single-stream keys.

use super::*;

mod profiling;
mod routed;
mod scratch;
mod shapes;
mod shared;

/// Groups the validated dimensions of a shared MoE block.
pub(super) struct MoeSharedBufferShape {
    /// Number of routed experts (= router outputs).
    pub(super) expert_count: usize,
    /// Intermediate dimension of the routed experts (gate/up output).
    pub(super) inter_dim: usize,
    /// Output dimension of the block (down-proj, = model hidden).
    pub(super) out_dim: usize,
    /// Intermediate dimension of the shared expert.
    pub(super) shared_inter_dim: usize,
}

struct MoeSharedLinearShape<'a> {
    expert_count: usize,
    inter_dim: usize,
    out_dim: usize,
    shared_inter_dim: usize,
    stacked: StackedMoeBuffers,
    shared_gate_proj: &'a Linear,
    shared_up_proj: &'a Linear,
    shared_down_proj: &'a Linear,
}

struct MoeRoutedSharedPhase<'a> {
    encoder: &'a ComputeCommandEncoderRef,
    owned_buffers: &'a mut Vec<Buffer>,
    input_buffer: &'a BufferRef,
    rows: usize,
    stacked: &'a StackedMoeBuffers,
    indices: &'a BufferRef,
    gate: &'a BufferRef,
    up: &'a BufferRef,
    hidden: &'a BufferRef,
    down: &'a BufferRef,
    slots: usize,
    inter_dim: usize,
    swiglu_label: &'static str,
}

/// Groups the GPU scratch of a single-token shared MoE forward.
///
/// Buffers memoized by label (see module doc); the `shared_*` fields
/// are disjoint from the routed fields, an invariant of the routed‖shared overlap.
pub(super) struct MoeSharedScratch {
    /// Router logits (`expert_count`).
    pub(super) router: Buffer,
    /// u32 indices of the k selected experts.
    pub(super) indices: Buffer,
    /// Softmax-top-k scores of the k experts (sum = 1).
    pub(super) scores: Buffer,
    /// Gate outputs of the k experts (`top_k × inter_dim`), unfused path.
    pub(super) gate: Buffer,
    /// Up outputs of the k experts (`top_k × inter_dim`), unfused path.
    pub(super) up: Buffer,
    /// SwiGLU activations of the k experts (`top_k × inter_dim`).
    pub(super) hidden: Buffer,
    /// Down outputs per expert (`top_k × out_dim`), before weighting.
    pub(super) down: Buffer,
    /// Scalar logit of the shared gate (sigmoid applied at the combine).
    pub(super) shared_gate: Buffer,
    /// gate_proj output of the shared expert (`shared_inter_dim`), unfused path.
    pub(super) shared_proj_gate: Buffer,
    /// up_proj output of the shared expert (`shared_inter_dim`), unfused path.
    pub(super) shared_up: Buffer,
    /// SwiGLU activations of the shared expert (`shared_inter_dim`).
    pub(super) shared_hidden: Buffer,
    /// down_proj output of the shared expert (`out_dim`).
    pub(super) shared_down: Buffer,
}

/// Groups the GPU scratch of a batched shared MoE forward (`rows` tokens).
///
/// Same roles as [`MoeSharedScratch`], sized `rows × …`; the gating
/// produces `rows × top_k` contiguous slots (row-major).
pub(super) struct MoeSharedRowsScratch {
    /// Router logits (`rows × expert_count`).
    pub(super) router: Buffer,
    /// u32 indices of the selected experts (`rows × top_k`).
    pub(super) indices: Buffer,
    /// Softmax-top-k scores (`rows × top_k`, sum = 1 per row).
    pub(super) scores: Buffer,
    /// Routed gate outputs per slot (`rows × top_k × inter_dim`).
    #[allow(
        dead_code,
        reason = "the coop path does not use these per-slot routed scratch buffers"
    )]
    pub(super) gate: Buffer,
    /// Routed up outputs per slot (`rows × top_k × inter_dim`).
    #[allow(
        dead_code,
        reason = "the coop path does not use these per-slot routed scratch buffers"
    )]
    pub(super) up: Buffer,
    /// Routed SwiGLU activations per slot (`rows × top_k × inter_dim`).
    #[allow(
        dead_code,
        reason = "the coop path does not use these per-slot routed scratch buffers"
    )]
    pub(super) hidden: Buffer,
    /// Down outputs per slot (`rows × top_k × out_dim`), before weighting.
    pub(super) down: Buffer,
    /// Scalar logits of the shared gates (`rows`).
    pub(super) shared_gate: Buffer,
    /// gate_proj outputs of the shared expert (`rows × shared_inter_dim`).
    pub(super) shared_proj_gate: Buffer,
    /// up_proj outputs of the shared expert (`rows × shared_inter_dim`).
    pub(super) shared_up: Buffer,
    /// SwiGLU activations of the shared expert (`rows × shared_inter_dim`).
    pub(super) shared_hidden: Buffer,
    /// down_proj outputs of the shared expert (`rows × out_dim`).
    pub(super) shared_down: Buffer,
}

/// Groups the validated dimensions of a routed-only MoE (no shared expert).
pub(super) struct MoeRoutedBufferShape {
    pub(super) expert_count: usize,
    pub(super) inter_dim: usize,
    pub(super) out_dim: usize,
}

/// Groups the GPU scratch of a single-token routed-only MoE forward.
struct MoeRoutedScratch {
    router: Buffer,
    indices: Buffer,
    scores: Buffer,
    gate: Buffer,
    up: Buffer,
    hidden: Buffer,
    down: Buffer,
}

/// Groups the GPU scratch of a batched routed-only MoE forward.
struct MoeRoutedRowsScratch {
    router: Buffer,
    indices: Buffer,
    scores: Buffer,
    gate: Buffer,
    up: Buffer,
    hidden: Buffer,
    down: Buffer,
}
