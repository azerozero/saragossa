//! Flash-Next resident decode session: one token = one command buffer.
//!
//! Per token: embedding (CPU, one dequantized u8 row, copied across the
//! `hc` streams), n-gram hashing and parallel read of the PLE rows before the
//! commit, then on the GPU the trunk layers (attention hc, DeltaNet or dense QSA,
//! MLP hc, MoE), the final mixer and the lm_head. Decode waits on each
//! token. With encode-ahead the next command can already bind shared
//! buffers, but the CPU writes embedding and PLE bytes only after the
//! previous command completes and before the recorded command commits.

use metal::{Buffer, CommandQueue, MTLResourceOptions};

use super::attention::{
    dense_max_visible, encode_qsa, encode_qsa_seed, IndexerDims, IndexerScratch, IndexerState,
    QsaDecodeDims, QsaScratch, QsaSparse,
};
use super::cycle_profile::CycleProfile;
use super::draft_head::DraftHead;
use super::encoders::{Brick, Encoders};
use super::hc::{encode_hc_mix, encode_hc_mix_rows, HcDecode, HcDims, HcScratch, HcWeights};
use super::kernels::FlashNextKernels;
use super::ple::{encode_ple, encode_rms_norm_1p, stage_rows, PleScratch, PleState};
use super::prefill_profile::PrefillProfile;
use super::weights::{FlashNextWeights, LayerWeights, LoadStage, MixerWeights};
use crate::chrome_trace::flash::{Stage, Tracing};
#[cfg(test)]
use crate::chrome_trace::warm::Phase as HostPhase;
use crate::decode_resident::{DecodeResidentState, FullAttentionMetalState};
use crate::metal_backend::observer::{Active, DispatchEncoder, Observer};
use crate::metal_backend::{
    checked_buffer, read_step_buffer, write_f32_rows, write_step_buffer, EncoderEndGuard,
    KernelTiming, LinearAttentionMetalState, LinearAttentionStepSpec, LinearAttnResidentDims,
    MetalExecutor, ScratchPool,
};
#[cfg(test)]
use crate::metal_backend::{read_f32_buffer, read_u32_buffer};
use crate::qwen4_exp::ngram::NgramContext;
use crate::qwen_loader::qwen4_exp::{Qwen4ExpCheckpoint, Qwen4ExpConfig};
use crate::{InferError, MemoryGuard, Result};

/// Devtools labels disappear from the production encoder path.
macro_rules! step_stage {
    ($encoders:expr, $brick:ident, $label:expr) => {{
        #[cfg(feature = "devtools")]
        let encoder = $encoders.at_stage(Brick::$brick, $label)?;
        #[cfg(not(feature = "devtools"))]
        let encoder = $encoders.at(Brick::$brick)?;
        encoder
    }};
}

mod ahead;
pub(super) use ahead::VerifyAhead;
pub(super) mod dflash;
pub(super) mod prefill;
mod prefix;
mod rebuild;

pub(super) use prefill::is_row_prefill;
#[cfg(all(test, feature = "devtools"))]
pub(super) use prefill::prefill_rows;

/// Recurrent state or KV cache of a layer.
enum LayerState {
    Linear(LinearAttentionMetalState),
    /// KV of the QSA layer and the state of its indexer.
    Full(Box<(FullAttentionMetalState, IndexerState)>),
}

/// Buffers specific to the MTP head: ping-pong residuals (never the trunk's,
/// whose pre-mixer residual stays intact), fc input and hc output.
struct MtpBuffers {
    h: [Buffer; 2],
    embed: Buffer,
    e_normed: Buffer,
    fe: Buffer,
    h_normed: Buffer,
    fh: Buffer,
    /// Output hc residual: `h` of the next draft.
    out: Buffer,
    /// Snapshot of the MTP indexer's raw key ring
    /// (`[compress, head_dim]`), taken by [`FlashNextSession::mtp_snapshot_raw`].
    raw_snapshot: Buffer,
}

/// Input residual of an MTP step: copied from the host, or from a resident
/// buffer (output of a previous MTP step, without a host round trip).
pub(crate) enum MtpInput<'a> {
    Host(&'a [f32]),
    Resident(&'a metal::BufferRef),
}

/// Last observable output of a single MTP row.
enum MtpWork {
    SeedState,
    Residual,
    Predict {
        logits: bool,
        reduced: bool,
        draft: bool,
    },
}

enum MtpSource {
    History,
    Draft { prepare_verify: bool },
}

/// Output of an MTP step.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "MTP head: speculation at step 6 C")
)]
pub(crate) struct MtpOutput {
    /// Draft: argmax of the shared lm_head over the head mixer.
    pub(crate) argmax: u32,
    /// Only a mapped argmax consumed by the proposal loop counts as usage.
    #[cfg(all(test, feature = "devtools"))]
    pub(super) compact_argmax: bool,
    pub(crate) logits: Option<Vec<f32>>,
    /// Output hc residual (`[hc·hidden]`), read back on demand.
    pub(crate) hidden: Option<Vec<f32>>,
    /// Oracles: fc input of the layer (`[hc·hidden]`), QSA selection (sparse
    /// regime) and routed experts.
    #[cfg(test)]
    pub(crate) input: Vec<f32>,
    #[cfg(test)]
    pub(crate) qsa: Option<QsaCapture>,
    #[cfg(test)]
    pub(crate) routing: Option<Vec<u32>>,
}

/// Maximum rows of a verification: the pending token and 7 drafts.
pub(crate) const VERIFY_ROWS: usize = 8;
const _: () = {
    assert!(VERIFY_ROWS <= 8);
    assert!(VERIFY_ROWS < crate::metal_backend::NA_EXACT_MIN_BATCH);
};

/// Preallocated buffers of a verification: inputs and outputs specific to each
/// row (no host rewrite while a command is in flight), and captures of the trunk
/// state after each row `r < VERIFY_ROWS − 1`, for rollback.
struct VerifyBuffers {
    /// Shared prefill/verify row trunk buffers and contiguous row argmaxes.
    batched: prefill::RowBuffers,
    indices: Buffer,
    /// Packed attention HC inputs `[rows, taps * hidden]`, only for DFlash.
    dflash_taps: Option<Buffer>,
    /// `[row]`: embedding repeated across the streams (`[hc·hidden]`).
    embed: Vec<Buffer>,
    /// `[row]`: PLE E4M3 bytes (`[ple_dim]`).
    ple_bytes: Vec<Buffer>,
    /// `[row]`: lm_head argmax.
    index: Vec<Buffer>,
    /// `[row]`: hc residual before the final mixer.
    residual: Vec<Buffer>,
    /// `[row][DeltaNet layer]`: SSM states and conv windows.
    linear: Vec<Vec<LinearAttentionMetalState>>,
    /// `[row][trunk QSA layer]`: raw indexer keys.
    raw: Vec<Vec<Buffer>>,
    /// `[row]`: PLE ring.
    ring: Vec<Buffer>,
}

/// Oracles: mutation of the verification or of the acceptance (strength of the
/// rollback tests).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum VerifyMutation {
    /// Restores the capture of the next row.
    CaptureNext,
    /// Forgets the KV truncation.
    NoTruncate,
    /// Keeps the n-gram context of the previous row.
    StaleContext,
    /// Committed PLE step shifted by one.
    PleStepOff,
    /// All rows read the embedding and PLE bytes of row 0.
    AliasFirstRow,
    /// Residual read back from the wrong ping-pong buffer.
    WrongResidual,
    /// Reproduce the original shared QMM2 or narrow QMV grid in the row trunk.
    LegacySharedGrid,
}

/// Oracles: observable trunk state (valid prefixes only).
#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(crate) struct StateDigest {
    pub(crate) bits: Vec<u32>,
    pub(crate) context: NgramContext,
}

/// Row profile: DeltaNet layers (weights, state) and trunk MoE.
#[cfg(all(test, feature = "devtools"))]
pub(crate) struct DeltaNetAndMoe<'a> {
    pub(crate) linear: Vec<(
        &'a crate::metal_backend::MetalLinearAttnResidentDenseWeights,
        &'a LinearAttentionMetalState,
    )>,
    pub(crate) moe: Vec<&'a crate::metal_backend::MetalMoeSharedWeights>,
    pub(crate) spec: LinearAttentionStepSpec,
    pub(crate) dims: LinearAttnResidentDims,
    pub(crate) top_k: usize,
}

#[derive(Clone, Copy)]
enum VerifyPhase {
    Prefill,
    Decode,
}

/// Submitted verification, waiting for [`FlashNextSession::accept`].
struct PendingVerify {
    phase: VerifyPhase,
    position: usize,
    ple_step: usize,
    /// N-gram context after each row.
    contexts: Vec<NgramContext>,
    rows: usize,
}

/// Output of a verification row.
pub(crate) struct VerifyRow {
    pub(crate) argmax: u32,
    /// Selected attention HC inputs for the CPU verification oracle.
    #[cfg(all(test, feature = "devtools"))]
    pub(crate) dflash_taps: Option<crate::Tensor>,
    /// hc residual before the final mixer (the MTP's `h` for the next cycle).
    pub(crate) residual: Vec<f32>,
}

/// Maximum capacity of a session: 256k tokens (target context, plan §8.1).
pub(crate) use crate::qwen4_generation::MAX_SESSION_CAPACITY as MAX_CAPACITY;

/// QSA blocks kept and indexer scores of a layer (oracles).
#[cfg(test)]
pub(crate) type QsaCapture = (Vec<u32>, Vec<f32>);

/// Resume point of a session ([`FlashNextSession::checkpoint`]).
pub(crate) struct SessionCheckpoint {
    id: u64,
    position: usize,
    epoch: u64,
    linear: Vec<Option<LinearAttentionMetalState>>,
    kv_lens: Vec<Option<usize>>,
    /// Raw keys of the current block of each QSA layer (unaligned position).
    indexer_raw: Vec<Option<Buffer>>,
    ple_ring: Buffer,
    ple_context: NgramContext,
    ple_step: usize,
}

/// Indexer tensors read back after a step (oracles).
#[cfg(test)]
pub(crate) struct IndexerProbe {
    /// Raw projection `[(heads + 1)·d]` (queries then key).
    pub(crate) qk: Vec<f32>,
    /// Normed and rotated queries `[heads·d]`.
    pub(crate) q: Vec<f32>,
    pub(crate) pooled: Vec<f32>,
    pub(crate) raw: Vec<f32>,
}

/// Outputs of a step.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "no production entry point yet (serve, step 9): exercised by the oracles"
    )
)]
pub(crate) struct StepOutput {
    pub(crate) argmax: u32,
    /// Logits `[vocab]` if requested.
    pub(crate) logits: Option<Vec<f32>>,
    /// Widened residual `[hc·hidden]` after each layer, if requested.
    pub(crate) layers: Option<Vec<Vec<f32>>>,
    /// Attention HC mixed inputs `[1, taps * hidden]`, when DFlash capture is enabled.
    pub(crate) dflash_taps: Option<crate::Tensor>,
    /// Experts routed by the GPU `[layer][slot]`, if the residuals are requested
    /// (oracles only).
    #[cfg(test)]
    pub(crate) routing: Option<Vec<Vec<u32>>>,
    /// QSA blocks kept and indexer scores per layer (QSA in sparse regime
    /// only), if the residuals are requested (oracles).
    #[cfg(test)]
    pub(crate) qsa: Option<Vec<Option<QsaCapture>>>,
    /// CPU preparation before the commit (embedding, hashing, PLE reads).
    pub(crate) host: std::time::Duration,
    /// CPU encoding time, including work overlapped with the preceding step.
    pub(crate) encode: std::time::Duration,
}

/// Selected attention inputs, copied before the shared `x` scratch is reused.
struct DFlashTapCapture {
    /// The resident consumer reads captures directly; the CPU oracle requests tensors.
    readback: bool,
    layers: Vec<usize>,
    buffer: Buffer,
}

/// Flash-Next resident decode of one sequence up to [`MAX_CAPACITY`].
pub(crate) struct FlashNextSession {
    ckpt: Qwen4ExpCheckpoint,
    executor: MetalExecutor,
    arena: DecodeResidentState,
    kernels: FlashNextKernels,
    queue: CommandQueue,
    weights: FlashNextWeights,
    /// Only proposal encoders can substitute this head for the target.
    pub(super) draft_head: Option<DraftHead>,
    /// A trunk-only session defers the decision until its first resident draft.
    draft_head_checked: bool,
    memory_guard: Option<MemoryGuard>,
    /// States of the trunk layers, then, last, that of the MTP layer if
    /// the head is loaded: `reset`, resume points and budgets thus cover it
    /// automatically, the trunk encoding stopping at the layers.
    states: Vec<LayerState>,
    /// MTP head buffers (absent without a head).
    mtp: Option<MtpBuffers>,
    /// Verification buffers and captures (taken out during a verification).
    verify: Option<VerifyBuffers>,
    /// Submitted verification not yet accepted: any other step is refused.
    pending: Option<PendingVerify>,
    /// MTP history rows at the time of the raw-key snapshot
    /// (`None`: no valid snapshot).
    mtp_raw_rows: Option<usize>,
    ple_state: PleState,
    h: [Buffer; 2],
    x: Buffer,
    branch: Buffer,
    logits: Buffer,
    index: Buffer,
    capture: Buffer,
    dflash_taps: Option<DFlashTapCapture>,
    /// The implicit route requires both the pipelines and compatible weights.
    moe_decode_available: bool,
    /// Set only around a greedy token or a depth-one draft/verify call.
    fold_moe: bool,
    /// Keep one high-water mark per row role across chunks and session resets.
    prefill_scratch: ScratchPool,
    /// One idle trunk workspace. A prefill owns it until the last consumer finishes.
    prefill_buffers: Option<Box<prefill::RowBuffers>>,
    hc_scratch: HcScratch,
    ple_scratch: PleScratch,
    qsa_scratch: QsaScratch,
    /// Compact gather KV (sparse regime), shared across QSA layers.
    gathered: FullAttentionMetalState,
    indexer_scratch: IndexerScratch,
    indexer_dims: IndexerDims,
    hc_dims: HcDims,
    qsa_dims: QsaDecodeDims,
    linear_spec: LinearAttentionStepSpec,
    linear_dims: LinearAttnResidentDims,
    position: usize,
    capacity: usize,
    /// Current history branch: incremented on each `reset` and each
    /// resume, it invalidates points taken on another branch.
    epoch: u64,
    /// Resume point the current branch starts from (reusable).
    base_checkpoint: Option<u64>,
    /// Id counter for resume points.
    next_checkpoint: std::cell::Cell<u64>,
    /// Only this session can own references to its append-only KV rows.
    prefix: Option<crate::qwen4_generation::prefix::History<prefix::PrefixPoint>>,
    pub(super) reused_prefix_tokens: usize,
    /// Initial (zero) DeltaNet states, for [`Self::reset`].
    initial_linear: Vec<Option<LinearAttentionMetalState>>,
    pub(super) trace: Tracing,
    /// Resolve instrumentation once, before recording any dispatches.
    pub(super) observe: bool,
    decode_profile: bool,
    decode_trace: bool,
    sections: Option<Box<KernelTiming>>,
    spare_sections: Option<crate::metal_backend::ops::encode_ahead::SectionPool>,
    /// Per-block GPU profile (`SARAGOSSA_FLASH_NEXT_PROFILE=1`).
    #[cfg(feature = "devtools")]
    profiler: Option<super::profile::StepProfiler>,
    /// Dedicated counters so prompt and target work cannot enter draft totals.
    #[cfg(all(test, feature = "devtools"))]
    pub(super) draft_profile: Option<super::profile::StepProfiler>,
    /// GPU and host state may disagree until a successful reset or restore.
    poisoned: bool,
    /// Completed commands recorded during an earlier submission (AR, verify).
    #[cfg(all(test, feature = "devtools"))]
    pub(super) prepared_steps: [usize; 2],
    /// Chunk size selected by the last row prefill's memory guard.
    #[cfg(test)]
    pub(crate) guarded_chunk_rows: usize,
    /// Oracles: number of MTP rows encoded without the residual path.
    #[cfg(test)]
    mtp_seed_state_rows: usize,
    /// Subset of state-only rows dispatched by the batched seed.
    #[cfg(test)]
    pub(super) mtp_seed_batched_rows: usize,
    /// Oracles: experts routed per layer in the last step `[layers × top_k]`.
    #[cfg(test)]
    routing_capture: Buffer,
    /// Oracles: next n-gram read to fail.
    #[cfg(test)]
    pub(crate) fail_next_ngram_read: bool,
    /// Oracles: `reset` failure injected after restoring the given layer.
    #[cfg(test)]
    pub(crate) fail_reset_after_layer: Option<usize>,
    /// Oracles: encoding failure injected after the given layer.
    #[cfg(test)]
    pub(crate) fail_encode_after_layer: Option<usize>,
    /// Oracles: experts forced at the next step, per layer (consumed).
    #[cfg(test)]
    pub(crate) forced_routing: Vec<Option<Vec<u32>>>,
    /// Oracles: QSA blocks forced at the next step, per layer (consumed).
    #[cfg(test)]
    pub(crate) forced_selection: Vec<Option<Vec<u32>>>,
    /// Oracles: blocks and experts forced at the next MTP step (consumed).
    #[cfg(test)]
    pub(crate) mtp_forced_selection: Option<Vec<u32>>,
    #[cfg(test)]
    pub(crate) mtp_forced_routing: Option<Vec<u32>>,
    /// Oracles: fc input of the last MTP step.
    #[cfg(test)]
    mtp_input_capture: Buffer,
    /// Oracles: active verification mutation.
    #[cfg(test)]
    pub(crate) verify_mutation: Option<VerifyMutation>,
    /// Oracles force either implementation without changing process flags.
    #[cfg(test)]
    pub(crate) verify_batched: Option<bool>,
    /// Oracles: encoding failure injected at the given row of a verification.
    #[cfg(test)]
    pub(crate) fail_verify_row: Option<usize>,
    /// Ceiling ablation: reuse stale QSA selection without encoding top-k.
    #[cfg(test)]
    pub(crate) skip_index_topk: bool,
    /// Oracles: MTP truncation without restoring the raw keys.
    #[cfg(test)]
    pub(crate) skip_mtp_raw_restore: bool,
    /// Oracles: MTP raw-key restore copy failing.
    #[cfg(test)]
    pub(crate) fail_mtp_raw_restore: bool,
    /// Oracles: completion failure of the next submitted MTP rebuild.
    #[cfg(test)]
    pub(crate) fail_mtp_rebuild_completion: bool,
    /// Oracles: indexer selection and scores per layer of the last step
    /// (`[layers, keep]` u32, `[layers, max blocks]` f32).
    #[cfg(test)]
    selection_capture: Buffer,
    #[cfg(test)]
    score_capture: Buffer,
}

fn zeros(executor: &MetalExecutor, len: usize) -> Buffer {
    executor.device().new_buffer(
        (len.max(1) * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Bytes of the states and intermediates of a session of `capacity` tokens:
/// - f32 KV of the QSA layers;
/// - DeltaNet conv/SSM states, **twice** (live states and initial
///   `reset` snapshots);
/// - PLE ring and bytes, session buffers (residuals, logits, capture,
///   hc/PLE/QSA scratch);
/// - internal executor scratch, allocated at the first step (DeltaNet, MoE,
///   argmax), upper-bounded.
pub(crate) fn session_state_bytes(c: &Qwen4ExpConfig, capacity: usize) -> u64 {
    let f32_bytes = std::mem::size_of::<f32>();
    let width = c.hc_width();
    let full = c
        .layer_kinds
        .iter()
        .filter(|k| **k == crate::qwen_loader::qwen4_exp::Qwen4ExpLayerKind::Full)
        .count();
    let linear = c.layer_kinds.len() - full;
    let kv = full * capacity * 2 * c.kv_heads * c.head_dim;
    let dense = dense_max_visible(c.indexer_budget, c.indexer_compress);
    let conv_dim =
        2 * c.linear_key_heads * c.linear_key_dim + c.linear_value_heads * c.linear_value_dim;
    let value_dim = c.linear_value_heads * c.linear_value_dim;
    let deltanet = 2
        * linear
        * ((c.conv_kernel - 1) * conv_dim
            + c.linear_value_heads * c.linear_value_dim * c.linear_key_dim);
    let ple = (c.ple_conv_kernel - 1) * c.ngram_size * width + c.ple_dim;
    let q_dim = c.heads * c.head_dim;
    let kv_dim = c.kv_heads * c.head_dim;
    let session = 2 * width // ping-pong residuals
        + 2 * c.hidden // branch input and mixer output
        + c.vocab + 1 // logits and argmax
        + c.layer_kinds.len() * width // residual capture
        + 2 * width + c.hc_lowrank * (1 + super::hc::DOWN_CHUNKS) + c.hc_count * super::hc::INJECT_CHUNKS // scratch hc
        + c.ple_dim + 5 * width + c.hidden // scratch PLE
        + 6 * q_dim + 3 * kv_dim + c.heads * dense; // scratch QSA
                                                    // Indexer: pooled keys and current block per QSA layer, compact KV of the
                                                    // gather (`dense` rows), scratch (qk, q, scores, selection).
    let blocks = capacity / c.indexer_compress + 1;
    let indexer = full * (blocks + c.indexer_compress) * c.indexer_head_dim
        + 2 * dense * kv_dim
        + (2 * c.indexer_heads + 1) * c.indexer_head_dim
        + blocks
        + c.indexer_budget / c.indexer_compress
        + super::index_topk::TopkScratch::words(capacity / c.indexer_compress);
    let executor = 4 * conv_dim + 6 * value_dim + 4 * c.linear_value_heads // DeltaNet
        + 2 * c.experts + 2 * c.top_k * (3 * c.moe_inter + c.hidden) // routed MoE
        + 3 * c.shared_inter + 2 * c.hidden // shared expert
        + c.vocab; // lm_head argmax
                   // MTP head: KV and indexer of one QSA layer, residuals and fc input.
    let mtp = if c.mtp_layers == 1 {
        capacity * 2 * kv_dim
            + (blocks + c.indexer_compress) * c.indexer_head_dim
            + 5 * width // ping-pong residuals, normed h, fc_hidden, output
            + 3 * c.hidden // embedding, normed e, fc_embedding
            + c.indexer_compress * c.indexer_head_dim // raw-key snapshot
    } else {
        0
    };
    // Verification: inputs and outputs per row, DeltaNet captures, raw keys
    // and PLE ring after each row except the last.
    let verify = if c.mtp_layers == 1 {
        VERIFY_ROWS * (2 * width + c.ple_dim.div_ceil(f32_bytes) + 1)
            + (VERIFY_ROWS - 1)
                * (deltanet / 2 + full * c.indexer_compress * c.indexer_head_dim + ple - c.ple_dim)
    } else {
        0
    };
    let row_verify = if c.mtp_layers == 1 {
        prefill::row_buffers_bytes(c, capacity, VERIFY_ROWS, c.ple_dim as u64)
            // Scratch is cached by exact length: retain R = 2..=VERIFY_ROWS
            // sets of lazy row executor scratch and logits (35 rows at R <= 8).
            + (VERIFY_ROWS * (VERIFY_ROWS + 1) / 2 - 1) as u64
                * (prefill::EXECUTOR_ROW_BYTES + ((c.vocab + 1) * f32_bytes) as u64)
    } else {
        0
    };
    ((kv + deltanet + ple + session + executor + indexer + mtp + verify) * f32_bytes) as u64
        + row_verify
}

/// Rejects, before any allocation, the variants the resident path does not
/// support, and returns the maximum visibility of the dense regime.
///
/// # Errors
///
/// Returns [`InferError::Config`] for an unsupported variant.
pub(crate) fn validate_resident_config(c: &Qwen4ExpConfig) -> Result<usize> {
    let refuse = |what: String| -> Result<usize> {
        Err(InferError::Config(format!(
            "resident Flash-Next: {what} not supported"
        )))
    };
    if !c.norm_topk_prob {
        return refuse("norm_topk_prob = false".to_string());
    }
    if !c.sigmoid_output_gate {
        return refuse("gate DeltaNet SiLU".to_string());
    }
    if c.top_k == 0 || c.top_k > 16 || c.top_k > c.experts {
        return refuse(format!("top-k {} over {} experts", c.top_k, c.experts));
    }
    if c.linear_key_dim != 128 || c.linear_value_dim != 128 || c.conv_kernel != 4 {
        return refuse(format!(
            "DeltaNet d_k {} / d_v {} / kernel {}",
            c.linear_key_dim, c.linear_value_dim, c.conv_kernel
        ));
    }
    if c.linear_key_heads == 0 || !c.linear_value_heads.is_multiple_of(c.linear_key_heads) {
        return refuse(format!(
            "DeltaNet {} V heads for {} K heads",
            c.linear_value_heads, c.linear_key_heads
        ));
    }
    // Per-head norm + RoPE: one threadgroup of d threads (<= 256, multiple of 32).
    if c.kv_heads == 0
        || !c.heads.is_multiple_of(c.kv_heads)
        || c.rotary_dim > c.head_dim
        || c.head_dim > 256
        || !c.head_dim.is_multiple_of(32)
    {
        return refuse(format!(
            "attention {} heads / {} KV, RoPE {} over {}",
            c.heads, c.kv_heads, c.rotary_dim, c.head_dim
        ));
    }
    // Pooling (one threadgroup of d threads, `values[256]`, `partial[8]`) and
    // indexer RoPE (rotated dimensions <= d).
    if c.indexer_head_dim == 0
        || c.indexer_head_dim > 256
        || !c.indexer_head_dim.is_multiple_of(32)
        || c.rotary_dim > c.indexer_head_dim
        || c.indexer_heads == 0
    {
        return refuse(format!(
            "indexer {} heads of {} (RoPE {})",
            c.indexer_heads, c.indexer_head_dim, c.rotary_dim
        ));
    }
    if c.indexer_compress == 0 || !c.indexer_budget.is_multiple_of(c.indexer_compress) {
        return refuse(format!(
            "QSA budget {} per blocks of {}",
            c.indexer_budget, c.indexer_compress
        ));
    }
    if c.ple_conv_kernel == 0 || c.ple_layer >= c.layer_kinds.len() {
        return refuse(format!(
            "PLE layer {} kernel {}",
            c.ple_layer, c.ple_conv_kernel
        ));
    }
    Ok(dense_max_visible(c.indexer_budget, c.indexer_compress))
}

fn ple_input_bytes(ckpt: &Qwen4ExpCheckpoint) -> u64 {
    let element = if ckpt.has_affine_ngrams() {
        std::mem::size_of::<f32>()
    } else {
        1
    };
    (ckpt.config.ple_dim * element) as u64
}

/// The MTP estimate also includes its head state, so this bounds the
/// verifier allocation even for a target with no MTP loaded.
pub(super) fn trunk_verifier_bytes(ckpt: &Qwen4ExpCheckpoint, capacity: usize) -> u64 {
    let mut config = ckpt.config.clone();
    config.mtp_layers = 1;
    let with_verify = session_state_bytes(&config, capacity);
    config.mtp_layers = 0;
    with_verify.saturating_sub(session_state_bytes(&config, capacity))
        + 2 * VERIFY_ROWS as u64 * ple_input_bytes(ckpt)
}

impl FlashNextSession {
    /// Opens the checkpoint, loads the trunk onto the GPU and allocates the states for
    /// `capacity` tokens (within the limit of [`MAX_CAPACITY`]).
    ///
    /// # Errors
    ///
    /// Returns a read, load or memory-guard error, or if
    /// `capacity` exceeds the session limit.
    pub(crate) fn open(
        ckpt: Qwen4ExpCheckpoint,
        capacity: usize,
        guard: Option<&MemoryGuard>,
    ) -> Result<Self> {
        let dense_max = validate_resident_config(&ckpt.config)?;
        if capacity == 0 || capacity > MAX_CAPACITY {
            return Err(InferError::Config(format!(
                "resident Flash-Next: capacity {capacity} outside ]0, {MAX_CAPACITY}]"
            )));
        }
        let ple_bytes = ple_input_bytes(&ckpt);
        let executor = MetalExecutor::new_for_flash_next()?;
        let arena = DecodeResidentState::new(executor.device().clone())?;
        let kernels = FlashNextKernels::new(executor.device())?;
        let weights = FlashNextWeights::load(&executor, &ckpt, guard)?;
        let draft_head = if weights.mtp.is_some() {
            DraftHead::load(&executor, &ckpt, &weights.lm_head, guard)?
        } else {
            None
        };
        let c = &ckpt.config;
        LoadStage {
            resident: session_state_bytes(c, capacity)
                + (ple_bytes - c.ple_dim as u64)
                    * (1 + if c.mtp_layers == 1 {
                        // Solo PLE inputs plus the two row staging slots.
                        (3 * VERIFY_ROWS) as u64
                    } else {
                        0
                    }),
            transient: 0,
        }
        .check(guard)?;
        let hc_dims = HcDims {
            hidden: c.hidden,
            hc: c.hc_count,
            lowrank: c.hc_lowrank,
            eps: c.rms_eps,
        };
        let qsa_dims = QsaDecodeDims {
            hidden: c.hidden,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            rotary_dim: c.rotary_dim,
            eps: c.rms_eps,
            dense_max,
            #[cfg(test)]
            query_offset: 0,
            #[cfg(test)]
            index_query_offset: 0,
        };
        let linear_spec = LinearAttentionStepSpec {
            num_key_heads: c.linear_key_heads,
            num_value_heads: c.linear_value_heads,
            key_head_dim: c.linear_key_dim,
            value_head_dim: c.linear_value_dim,
            conv_kernel_dim: c.conv_kernel,
            rms_eps: c.rms_eps,
            l2_qk_sigmoid_gate: true,
        };
        let key_dim = c.linear_key_heads * c.linear_key_dim;
        let value_dim = c.linear_value_heads * c.linear_value_dim;
        let linear_dims = LinearAttnResidentDims {
            in_dim: c.hidden,
            conv_dim: 2 * key_dim + value_dim,
            value_dim,
            key_dim,
        };
        let width = hc_dims.width();
        let (q_dim, kv_dim) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        // Compact KV of the sparse regime: `keep·compress` kept rows + the tail.
        let gathered = arena.full_attention_with_format(
            dense_max,
            c.heads,
            c.kv_heads,
            c.head_dim,
            crate::decode_resident::KvFormat::F32,
            None,
        )?;
        #[cfg(feature = "devtools")]
        let counters = super::profile::profile_requested();
        #[cfg(not(feature = "devtools"))]
        let counters = false;
        if counters && crate::runtime_flags::trace_gpu_dispatch() {
            return Err(InferError::Config(
                "dispatch timing requires SARAGOSSA_FLASH_NEXT_PROFILE to be off".into(),
            ));
        }
        let moe_decode_available = crate::metal_backend::ops::moe::decode::available(
            &executor,
            c.hidden,
            c.top_k,
            weights
                .layers
                .iter()
                .chain(weights.mtp.iter().map(|mtp| &mtp.layer))
                .map(|layer| &layer.moe),
        );
        let trace = Tracing::configured(ckpt.trace_path, counters, || {
            super::accelerations::snapshot(
                &executor,
                &kernels,
                &ckpt,
                draft_head.as_ref(),
                moe_decode_available,
            )
        });
        let sections = if trace.decode("AR step").sections_enabled() {
            match KernelTiming::new(executor.device(), c.layer_kinds.len()) {
                Ok(timer) => Some(Box::new(timer)),
                Err(error) if crate::runtime_flags::trace_gpu_dispatch() => return Err(error),
                Err(error) => {
                    stderrln!("warning: GPU sections unavailable: {error}");
                    None
                }
            }
        } else {
            None
        };
        let decode_profile = crate::runtime_flags::decode_profile_enabled();
        let decode_trace = crate::runtime_flags::qwen4_decode_trace();
        let observe = ckpt.trace_path.is_some()
            || counters
            || decode_trace
            || crate::runtime_flags::commit_components_enabled()
            || decode_profile
            || crate::metal_backend::decode_profile_sites_enabled()
            || crate::runtime_flags::trace_dispatch_path_enabled();
        let mut session = Self {
            observe,
            decode_profile,
            decode_trace,
            trace,
            spare_sections: sections.as_ref().map(|_| Default::default()),
            sections,
            arena,
            kernels,
            queue: executor.device().new_command_queue(),
            mtp: weights.mtp.as_ref().map(|_| MtpBuffers {
                h: [zeros(&executor, width), zeros(&executor, width)],
                embed: zeros(&executor, c.hidden),
                e_normed: zeros(&executor, c.hidden),
                fe: zeros(&executor, c.hidden),
                h_normed: zeros(&executor, width),
                fh: zeros(&executor, width),
                out: zeros(&executor, width),
                raw_snapshot: zeros(&executor, c.indexer_compress * c.indexer_head_dim),
            }),
            draft_head_checked: weights.mtp.is_some(),
            memory_guard: guard.cloned(),
            moe_decode_available,
            weights,
            draft_head,
            verify: None,
            pending: None,
            mtp_raw_rows: None,
            states: Vec::with_capacity(c.layer_kinds.len() + 1),
            ple_state: PleState {
                bytes: executor
                    .device()
                    .new_buffer(ple_bytes, MTLResourceOptions::StorageModeShared),
                ring: zeros(&executor, (c.ple_conv_kernel - 1) * c.ngram_size * width),
                context: NgramContext::new(c.ngram_size, c.eos),
                step: 0,
            },
            h: [zeros(&executor, width), zeros(&executor, width)],
            x: zeros(&executor, c.hidden),
            branch: zeros(&executor, c.hidden),
            logits: zeros(&executor, c.vocab),
            index: executor
                .device()
                .new_buffer(4, MTLResourceOptions::StorageModeShared),
            capture: zeros(&executor, c.layer_kinds.len() * width),
            dflash_taps: None,
            fold_moe: false,
            prefill_scratch: ScratchPool::default(),
            prefill_buffers: None,
            hc_scratch: HcScratch {
                normed_bf16: None,
                normed: zeros(&executor, width),
                low: zeros(&executor, c.hc_lowrank),
                up: zeros(&executor, width),
                inject: zeros(&executor, c.hc_count * super::hc::INJECT_CHUNKS),
                down_partial: zeros(&executor, c.hc_lowrank * super::hc::DOWN_CHUNKS),
            },
            ple_scratch: PleScratch {
                emb: zeros(&executor, c.ple_dim),
                key: zeros(&executor, width),
                key_normed: zeros(&executor, width),
                value: zeros(&executor, c.hidden),
                query: zeros(&executor, width),
                gated: zeros(&executor, width),
                normed: zeros(&executor, width),
            },
            qsa_scratch: QsaScratch {
                q_gate: zeros(&executor, 2 * q_dim),
                q_raw: zeros(&executor, q_dim),
                gate: zeros(&executor, q_dim),
                q_roped: zeros(&executor, q_dim),
                k_raw: zeros(&executor, kv_dim),
                k_roped: zeros(&executor, kv_dim),
                v: zeros(&executor, kv_dim),
                scores: zeros(&executor, c.heads * dense_max),
                ctx: zeros(&executor, q_dim),
                gated: zeros(&executor, q_dim),
            },
            gathered,
            indexer_scratch: IndexerScratch {
                qk: zeros(&executor, (c.indexer_heads + 1) * c.indexer_head_dim),
                q: zeros(&executor, c.indexer_heads * c.indexer_head_dim),
                scores: zeros(&executor, capacity / c.indexer_compress + 1),
                selected: executor.device().new_buffer(
                    ((c.indexer_budget / c.indexer_compress) * std::mem::size_of::<u32>()) as u64,
                    MTLResourceOptions::StorageModeShared,
                ),
                topk: super::index_topk::TopkScratch::new(
                    executor.device(),
                    capacity / c.indexer_compress,
                ),
            },
            indexer_dims: IndexerDims {
                heads: c.indexer_heads,
                head_dim: c.indexer_head_dim,
                compress: c.indexer_compress,
                keep: c.indexer_budget / c.indexer_compress,
            },
            hc_dims,
            qsa_dims,
            linear_spec,
            linear_dims,
            position: 0,
            capacity,
            epoch: 0,
            base_checkpoint: None,
            next_checkpoint: std::cell::Cell::new(0),
            prefix: None,
            reused_prefix_tokens: 0,
            initial_linear: Vec::new(),
            #[cfg(feature = "devtools")]
            profiler: if counters {
                Some(super::profile::StepProfiler::new(executor.device())?)
            } else {
                None
            },
            poisoned: false,
            #[cfg(all(test, feature = "devtools"))]
            draft_profile: None,
            #[cfg(all(test, feature = "devtools"))]
            prepared_steps: [0; 2],
            #[cfg(test)]
            guarded_chunk_rows: 0,
            #[cfg(test)]
            mtp_seed_state_rows: 0,
            #[cfg(test)]
            mtp_seed_batched_rows: 0,
            #[cfg(test)]
            routing_capture: executor.device().new_buffer(
                ((c.layer_kinds.len() + 1) * c.top_k * std::mem::size_of::<u32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            ),
            #[cfg(test)]
            fail_next_ngram_read: false,
            #[cfg(test)]
            fail_reset_after_layer: None,
            #[cfg(test)]
            fail_encode_after_layer: None,
            #[cfg(test)]
            forced_routing: Vec::new(),
            #[cfg(test)]
            forced_selection: Vec::new(),
            #[cfg(test)]
            mtp_forced_selection: None,
            #[cfg(test)]
            mtp_forced_routing: None,
            #[cfg(test)]
            mtp_input_capture: zeros(&executor, width),
            #[cfg(test)]
            verify_mutation: None,
            #[cfg(test)]
            verify_batched: None,
            #[cfg(test)]
            fail_verify_row: None,
            #[cfg(test)]
            skip_index_topk: false,
            #[cfg(test)]
            skip_mtp_raw_restore: false,
            #[cfg(test)]
            fail_mtp_raw_restore: false,
            #[cfg(test)]
            fail_mtp_rebuild_completion: false,
            #[cfg(test)]
            selection_capture: executor.device().new_buffer(
                ((c.layer_kinds.len() + 1) * (c.indexer_budget / c.indexer_compress) * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            ),
            #[cfg(test)]
            score_capture: zeros(
                &executor,
                (c.layer_kinds.len() + 1) * (capacity / c.indexer_compress + 1),
            ),
            executor,
            ckpt,
        };
        session.states = session.fresh_states(capacity)?;
        session.initial_linear = session
            .states
            .iter()
            .map(|state| match state {
                LayerState::Linear(state) => {
                    session.executor.snapshot_linear_attn_state(state).map(Some)
                }
                LayerState::Full(_) => Ok(None),
            })
            .collect::<Result<_>>()?;
        // Trunk-only sessions admit a verifier on demand for suffix or DFlash.
        if session.weights.mtp.is_some() {
            session.verify = Some(session.verify_buffers()?);
        }
        Ok(session)
    }

    /// Allocates the verification buffers and captures (`VERIFY_ROWS` rows).
    fn verify_buffers(&self) -> Result<VerifyBuffers> {
        let c = &self.ckpt.config;
        let width = self.hc_dims.width();
        let device = self.executor.device();
        let trunk = &self.states[..c.layer_kinds.len()];
        let captures = VERIFY_ROWS - 1;
        let mut linear = Vec::with_capacity(captures);
        let mut raw = Vec::with_capacity(captures);
        let mut ring = Vec::with_capacity(captures);
        for _ in 0..captures {
            // One submission per capture row (layers copied in a group).
            let live: Vec<Option<&LinearAttentionMetalState>> = trunk
                .iter()
                .filter_map(|state| match state {
                    LayerState::Linear(state) => Some(Some(state)),
                    LayerState::Full(_) => None,
                })
                .collect();
            linear.push(
                self.executor
                    .snapshot_linear_attn_states(&live)?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>(),
            );
            raw.push(
                trunk
                    .iter()
                    .filter_map(|state| match state {
                        LayerState::Full(full) => {
                            Some(zeros(&self.executor, (full.1.raw.length() / 4) as usize))
                        }
                        LayerState::Linear(_) => None,
                    })
                    .collect(),
            );
            ring.push(zeros(
                &self.executor,
                (self.ple_state.ring.length() / 4) as usize,
            ));
        }
        let rows = |len: usize| {
            (0..VERIFY_ROWS)
                .map(|_| zeros(&self.executor, len))
                .collect()
        };
        let batched = self.row_buffers(VERIFY_ROWS);
        Ok(VerifyBuffers {
            dflash_taps: batched.dflash_taps.clone(),
            batched,
            indices: zeros(&self.executor, VERIFY_ROWS),
            embed: rows(width),
            ple_bytes: (0..VERIFY_ROWS)
                .map(|_| {
                    device.new_buffer(
                        ple_input_bytes(&self.ckpt),
                        MTLResourceOptions::StorageModeShared,
                    )
                })
                .collect(),
            index: (0..VERIFY_ROWS)
                .map(|_| device.new_buffer(4, MTLResourceOptions::StorageModeShared))
                .collect(),
            residual: rows(width),
            linear,
            raw,
            ring,
        })
    }

    /// Error on an invalidated session (GPU error, incomplete reset or
    /// missed MTP restore): only a successful `reset` or resume
    /// rehabilitates it.
    fn refuse_poisoned(&self) -> Result<()> {
        if self.poisoned {
            return Err(InferError::Metal(
                "resident Flash-Next: session invalidated (GPU error or incomplete reset)"
                    .to_string(),
            ));
        }
        Ok(())
    }

    // Once submitted, a failed wait or counter read cannot roll back the GPU.
    // Discard only the incomplete samples and refuse reuse before a reset.
    fn finish_submission<O: Observer>(
        &mut self,
        _command: &metal::CommandBufferRef,
        result: Result<()>,
        end: usize,
    ) -> Result<()> {
        #[cfg(feature = "devtools")]
        let result = if O::ENABLED {
            match &mut self.profiler {
                Some(p) => result
                    .and_then(|()| p.end_step(_command))
                    .inspect_err(|_| p.abort_step()),
                None => result,
            }
        } else {
            result
        };
        self.publish_position(result, end)
    }

    fn publish_position(&mut self, result: Result<()>, end: usize) -> Result<()> {
        crate::qwen4_generation::publish_position(
            result,
            &mut self.poisoned,
            &mut self.position,
            end,
        )
    }

    /// Error if a verification is waiting for its [`Self::accept`].
    fn refuse_pending(&self) -> Result<()> {
        if self.pending.is_some() {
            return Err(InferError::Config(
                "Flash-Next: verification pending acceptance".to_string(),
            ));
        }
        Ok(())
    }

    /// Verifies `tokens` (pending token then drafts) at the following positions:
    /// one exact row trunk pass in **one** command buffer, with the replay
    /// loop retained behind the kill switch. Each row has
    /// its own inputs and outputs; the state after each row `r < R − 1` is captured.
    /// The session then waits for [`Self::accept`].
    ///
    /// # Errors
    ///
    /// Returns an error if a verification is already pending, on an invalid number of
    /// rows, token or capacity, an n-gram read, or Metal encoding and
    /// execution (nothing is committed if encoding fails; a GPU error
    /// invalidates the session).
    pub(crate) fn verify(&mut self, tokens: &[usize]) -> Result<Vec<VerifyRow>> {
        self.verify_readback(tokens, true)
    }

    pub(super) fn verify_readback(
        &mut self,
        tokens: &[usize],
        readback: bool,
    ) -> Result<Vec<VerifyRow>> {
        self.verify_readback_profiled(tokens, readback, VerifyPhase::Decode, &mut ())
    }

    /// Legacy MTP replays the trunk up to, but excluding, the first decode step.
    pub(super) fn verify_replay(&mut self, token: usize) -> Result<Vec<VerifyRow>> {
        self.verify_readback_profiled(&[token], true, VerifyPhase::Prefill, &mut ())
    }

    fn batched_verify(&self) -> bool {
        let batched = crate::runtime_flags::qwen4_verify_batched_enabled();
        #[cfg(test)]
        let batched = self.verify_batched.unwrap_or(batched);
        // Row-exact matmuls do not cover dot4's reduction order, including presets.
        batched && !crate::KernelProfile::for_legacy_executor().qmv_u8_dot4
    }

    fn verify_readback_profiled(
        &mut self,
        tokens: &[usize],
        readback: bool,
        phase: VerifyPhase,
        profile: &mut impl CycleProfile,
    ) -> Result<Vec<VerifyRow>> {
        self.verify_prepared(tokens, readback, phase, profile, None)
    }

    pub(super) fn verify_after_draft(
        &mut self,
        tokens: &[usize],
        readback: bool,
        prepared: Option<VerifyAhead>,
    ) -> Result<Vec<VerifyRow>> {
        if self.decode_trace && self.dflash_taps.is_none() {
            let mut trace = ahead::VerifyTrace {
                position: self.position,
                started: None,
                recorded: None,
            };
            return self.verify_prepared(
                tokens,
                readback,
                VerifyPhase::Decode,
                &mut trace,
                prepared,
            );
        }
        self.verify_prepared(tokens, readback, VerifyPhase::Decode, &mut (), prepared)
    }

    fn verify_prepared(
        &mut self,
        tokens: &[usize],
        readback: bool,
        phase: VerifyPhase,
        profile: &mut impl CycleProfile,
        prepared: Option<VerifyAhead>,
    ) -> Result<Vec<VerifyRow>> {
        if self.observing() {
            self.verify_prepared_observer::<Active>(tokens, readback, phase, profile, prepared)
        } else {
            self.verify_prepared_observer::<()>(tokens, readback, phase, profile, prepared)
        }
    }

    fn verify_prepared_observer<O: Observer>(
        &mut self,
        tokens: &[usize],
        readback: bool,
        phase: VerifyPhase,
        profile: &mut impl CycleProfile,
        prepared: Option<VerifyAhead>,
    ) -> Result<Vec<VerifyRow>> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        let c = &self.ckpt.config;
        let rows = tokens.len();
        if rows == 0 || rows > VERIFY_ROWS || tokens.iter().any(|&t| t >= c.vocab) {
            return Err(InferError::Shape(format!(
                "verification: {rows} rows (1 to {VERIFY_ROWS}), tokens {tokens:?}"
            )));
        }
        if self.position + rows > self.capacity {
            return Err(InferError::Config(format!(
                "Flash-Next: verification of {rows} rows beyond the capacity {}",
                self.capacity
            )));
        }
        let width = self.hc_dims.width();
        let batched = self.batched_verify();
        let buffers = self
            .verify
            .take()
            .ok_or_else(|| InferError::Config("verification buffers missing".to_string()))?;
        let result = self.verify_with::<O>(&buffers, tokens, batched, phase, profile, prepared);
        self.verify = Some(buffers);
        let pending = result?;
        // The rows are committed on the GPU: a failed read-back invalidates the
        // session rather than leaving a transaction without outputs.
        let out = profile.span("target_readback", |_| {
            self.verify
                .as_ref()
                .ok_or_else(|| InferError::Config("verification buffers missing".to_string()))
                .and_then(|buffers| {
                    let indices = batched
                        .then(|| read_step_buffer::<O, u32>(&buffers.indices, rows))
                        .transpose()?;
                    #[cfg(all(test, feature = "devtools"))]
                    let tap_width = self
                        .dflash_taps
                        .as_ref()
                        .map_or(0, |taps| taps.layers.len() * self.ckpt.config.hidden);
                    #[cfg(all(test, feature = "devtools"))]
                    let taps = buffers
                        .dflash_taps
                        .as_ref()
                        .filter(|_| readback)
                        .map(|buffer| read_step_buffer::<O, f32>(buffer, rows * tap_width))
                        .transpose()?;
                    (0..rows)
                        .map(|r| {
                            Ok(VerifyRow {
                                #[cfg(all(test, feature = "devtools"))]
                                dflash_taps: taps
                                    .as_ref()
                                    .map(|packed| {
                                        crate::Tensor::from_vec(
                                            vec![1, tap_width],
                                            packed[r * tap_width..(r + 1) * tap_width].to_vec(),
                                        )
                                    })
                                    .transpose()?,
                                argmax: if let Some(indices) = &indices {
                                    indices.get(r).copied()
                                } else {
                                    read_step_buffer::<O, u32>(&buffers.index[r], 1)?
                                        .first()
                                        .copied()
                                }
                                .ok_or_else(|| {
                                    InferError::Metal("verification argmax missing".to_string())
                                })?,
                                residual: if readback {
                                    read_step_buffer::<O, f32>(&buffers.residual[r], width)?
                                } else {
                                    Vec::new()
                                },
                            })
                        })
                        .collect::<Result<Vec<_>>>()
                })
        });
        match out {
            Ok(rows) => {
                self.pending = Some(pending);
                Ok(rows)
            }
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    #[inline]
    fn observing(&self) -> bool {
        // Test probes can start after opening the session.
        #[cfg(test)]
        if crate::metal_backend::capturing_paths() {
            return true;
        }
        #[cfg(all(test, feature = "devtools"))]
        if self.draft_profile.is_some() {
            return true;
        }
        self.observe
    }

    fn verify_with<O: Observer>(
        &mut self,
        buffers: &VerifyBuffers,
        tokens: &[usize],
        batched: bool,
        phase: VerifyPhase,
        profile: &mut impl CycleProfile,
        prepared: Option<VerifyAhead>,
    ) -> Result<PendingVerify> {
        let c = &self.ckpt.config;
        let rows = tokens.len();
        let _observation = O::observe(|| self.trace.observe());
        let trace = O::observe(|| match phase {
            VerifyPhase::Prefill => self.trace.prefill("prefill MTP verify"),
            VerifyPhase::Decode if self.mtp.is_some() => self.trace.decode("MTP verify"),
            VerifyPhase::Decode => self.trace.decode("target verify"),
        });
        let staging = O::observe(|| trace.start());
        // NOTE: A prepared verifier already binds these slots. Fill them only
        // after the draft has finished and before either path commits.
        let p = &self.ckpt.ngram_params;
        let mut context = self.ple_state.context.clone();
        let mut contexts = Vec::with_capacity(rows);
        if batched {
            self.stage_chunk::<O>(
                &buffers.batched,
                0,
                tokens,
                &mut context,
                Some(&mut contexts),
            )?;
        }
        for (r, &token) in tokens.iter().enumerate().filter(|_| !batched) {
            self.stage_embeddings::<O>(&[token], &buffers.embed[r])?;
            let ids = context.step(
                token as u64,
                c.heads_per_ngram,
                &p.multipliers,
                &p.vocab_sizes,
                &p.offsets,
            );
            stage_rows::<O>(&self.ckpt, &ids, &buffers.ple_bytes[r])?;
            contexts.push(context.clone());
        }
        O::observe(|| trace.finish("staging", staging));
        let encoding = O::observe(|| trace.start());
        let base = (self.position, self.ple_state.step);
        let pending = PendingVerify {
            phase,
            position: base.0,
            ple_step: base.1,
            contexts,
            rows,
        };
        // NOTE: A stale or ineligible command is inert. Record the current
        // request normally. A matching command's deferred error must propagate.
        if let Some(prepared) = prepared.filter(|p| batched && rows == 2 && p.matches(self)) {
            prepared.submit::<O>(self, profile, trace)?;
            return Ok(pending);
        }
        profile.begin_verify(None);
        let kv_lens: Vec<Option<usize>> = self
            .states
            .iter()
            .map(|state| match state {
                LayerState::Full(full) => Some(full.0.len()),
                LayerState::Linear(_) => None,
            })
            .collect();
        let queue = self.queue.clone();
        let command_buffer = queue.new_command_buffer();
        #[cfg(feature = "devtools")]
        let mut profiler = O::observe(|| self.profiler.take());
        let dispatch = crate::metal_backend::Passes::new(command_buffer);
        #[cfg(feature = "devtools")]
        let mut encoders = match profiler.as_mut() {
            Some(profiler) => {
                profiler.begin_step();
                Encoders::<O>::profiled(command_buffer, profiler)
            }
            None => Encoders::<O>::for_step(command_buffer, trace, &mut self.sections, &dispatch),
        };
        #[cfg(not(feature = "devtools"))]
        let mut encoders =
            Encoders::<O>::for_step(command_buffer, trace, &mut self.sections, &dispatch);
        let encoded = if batched {
            self.encode_exact_verify(&mut encoders, buffers, rows, base.0)
        } else {
            let mut encoded = Ok(());
            for r in 0..rows {
                self.position = base.0 + r;
                encoded = self.encode_verify_row(&mut encoders, buffers, r, r + 1 < rows);
                if encoded.is_err() {
                    break;
                }
            }
            encoded
        };
        let encoded = encoded.and(encoders.end_step(&mut self.sections));
        if let Err(error) = encoded {
            #[cfg(feature = "devtools")]
            if O::ENABLED {
                if let Some(profiler) = profiler.as_mut() {
                    profiler.abort_step();
                }
                self.profiler = profiler;
            }
            self.position = base.0;
            self.ple_state.step = base.1;
            for (state, len) in self.states.iter_mut().zip(kv_lens) {
                if let (LayerState::Full(kv), Some(len)) = (state, len) {
                    if kv.0.truncate(len).is_err() {
                        self.poisoned = true;
                    }
                }
            }
            return Err(error);
        }
        #[cfg(feature = "devtools")]
        if O::ENABLED {
            self.profiler = profiler;
        }
        O::observe(|| trace.finish("encode", encoding));
        let submitted = profile.submit::<O>("verify", command_buffer, trace);
        profile.span("counter_readback", |_| {
            self.finish_submission::<O>(command_buffer, submitted, base.0 + rows)
        })?;
        O::observe(|| trace.emit_sections(command_buffer, self.sections.as_deref()));
        Ok(pending)
    }

    fn encode_exact_verify<O: Observer>(
        &mut self,
        encoders: &mut Encoders<'_, O>,
        buffers: &VerifyBuffers,
        rows: usize,
        position: usize,
    ) -> Result<()> {
        crate::metal_backend::with_row_exact_matmuls(|| {
            super::qsa_rows::with_qsa_dense_steel(false, || {
                self.encode_verify_rows(encoders, buffers, rows, position)
            })
        })
    }

    /// Row `r` of a verification: embedding of the row into `h[0]`, trunk step
    /// (PLE, layers, mixer, argmax), residual copy, then state captures
    /// if a row follows.
    fn encode_verify_row<O: Observer>(
        &mut self,
        encoders: &mut Encoders<'_, O>,
        buffers: &VerifyBuffers,
        r: usize,
        capture: bool,
    ) -> Result<()> {
        #[cfg(test)]
        crate::metal_backend::ops::shadow::verify(false, 1);
        #[cfg(test)]
        if self.fail_verify_row == Some(r) {
            return Err(InferError::Metal(format!(
                "verification: injected encoding failure at row {r}"
            )));
        }
        #[cfg(test)]
        let input = if self.verify_mutation == Some(VerifyMutation::AliasFirstRow) {
            0
        } else {
            r
        };
        #[cfg(not(test))]
        let input = r;
        encoders.clear_layer();
        let encoder = encoders.at(Brick::Hc)?;
        self.encode_embeddings(encoder, &buffers.embed[input], &self.h[0], 1)?;
        crate::metal_backend::post_dispatch_barrier(&encoder);
        let io = TokenIo {
            ple_bytes: buffers.ple_bytes[input].clone(),
            index: buffers.index[r].clone(),
            residual: Some(buffers.residual[r].clone()),
        };
        self.encode_token(encoders, false, false, true, &io, false)?;
        if let (Some(taps), Some(output)) = (&self.dflash_taps, &buffers.dflash_taps) {
            let width = taps.layers.len() * self.ckpt.config.hidden;
            let encoder = encoders.at(Brick::Hc)?;
            crate::metal_backend::post_dispatch_barrier(&encoder);
            self.executor.encode_copy_with_offsets(
                encoder,
                &taps.buffer,
                0,
                output,
                (r * width * 4) as u64,
                width,
            )?;
            crate::metal_backend::post_dispatch_barrier(&encoder);
        }
        if !capture {
            return Ok(());
        }
        let encoder = encoders.at(Brick::Hc)?;
        crate::metal_backend::post_dispatch_barrier(&encoder);
        let c = &self.ckpt.config;
        let (mut linear, mut full) = (0, 0);
        for state in &self.states[..c.layer_kinds.len()] {
            match state {
                LayerState::Linear(state) => {
                    self.executor.encode_capture_linear_attn_states(
                        encoder,
                        &[(state, &buffers.linear[r][linear])],
                    )?;
                    linear += 1;
                }
                LayerState::Full(kv) => {
                    let len = (kv.1.raw.length() / 4) as usize;
                    self.executor.encode_copy_with_offsets(
                        encoder,
                        &kv.1.raw,
                        0,
                        &buffers.raw[r][full],
                        0,
                        len,
                    )?;
                    full += 1;
                }
            }
        }
        let ring = (self.ple_state.ring.length() / 4) as usize;
        self.executor.encode_copy_with_offsets(
            encoder,
            &self.ple_state.ring,
            0,
            &buffers.ring[r],
            0,
            ring,
        )?;
        crate::metal_backend::post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Commits the first `k + 1` rows of the pending verification
    /// (pending token and `k` accepted drafts): restores the state captured after
    /// row `k` (in one command buffer), truncates the KVs, and resumes the
    /// context and PLE step of that row. The pooled blocks and the indexer keys
    /// of the rejected rows are rewritten before being read: selection uses
    /// only `visible / compress` complete blocks, and the step completing a
    /// block pools its restored raw ring before scoring that block.
    ///
    /// # Errors
    ///
    /// Returns an error without a pending verification, if `k` is outside the verified
    /// rows, or on Metal execution (session invalidated).
    pub(crate) fn accept(&mut self, k: usize) -> Result<()> {
        self.accept_profiled(k, &mut ())
    }

    fn accept_profiled(&mut self, k: usize, profile: &mut impl CycleProfile) -> Result<()> {
        if self.observing() {
            self.accept_profiled_observer::<Active>(k, profile)
        } else {
            self.accept_profiled_observer::<()>(k, profile)
        }
    }

    fn accept_profiled_observer<O: Observer>(
        &mut self,
        k: usize,
        profile: &mut impl CycleProfile,
    ) -> Result<()> {
        let rows = self
            .pending
            .as_ref()
            .map(|pending| pending.rows)
            .ok_or_else(|| InferError::Config("no pending verification".to_string()))?;
        if k >= rows {
            return Err(InferError::Config(format!(
                "acceptance up to row {k} of {rows} verified"
            )));
        }
        if self.verify.is_none() {
            return Err(InferError::Config(
                "verification buffers missing".to_string(),
            ));
        }
        let pending = self
            .pending
            .take()
            .ok_or_else(|| InferError::Config("no pending verification".to_string()))?;
        let c = &self.ckpt.config;
        #[cfg(test)]
        let mutation = self.verify_mutation;
        #[cfg(test)]
        let capture = if mutation == Some(VerifyMutation::CaptureNext) && k + 2 < rows {
            k + 1
        } else {
            k
        };
        #[cfg(not(test))]
        let capture = k;
        let trace = O::observe(|| match pending.phase {
            VerifyPhase::Prefill => self.trace.prefill("prefill MTP commit"),
            VerifyPhase::Decode if self.mtp.is_some() => self.trace.decode("MTP commit"),
            VerifyPhase::Decode => self.trace.decode("target commit"),
        });
        let commit = O::observe(|| trace.start());
        if k + 1 < pending.rows {
            let encoding = O::observe(|| trace.start());
            let buffers = self
                .verify
                .as_ref()
                .ok_or_else(|| InferError::Config("verification buffers missing".to_string()))?;
            let command_buffer = self.queue.new_command_buffer();
            let encoder = O::Encoder::from(command_buffer.new_compute_command_encoder());
            let (mut linear, mut full) = (0, 0);
            let mut restored = Ok(());
            for state in &self.states[..c.layer_kinds.len()] {
                restored = match state {
                    LayerState::Linear(state) => {
                        linear += 1;
                        self.executor.encode_capture_linear_attn_states(
                            encoder,
                            &[(&buffers.linear[capture][linear - 1], state)],
                        )
                    }
                    LayerState::Full(kv) => {
                        full += 1;
                        let len = (kv.1.raw.length() / 4) as usize;
                        self.executor.encode_copy_with_offsets(
                            encoder,
                            &buffers.raw[capture][full - 1],
                            0,
                            &kv.1.raw,
                            0,
                            len,
                        )
                    }
                };
                if restored.is_err() {
                    break;
                }
            }
            if restored.is_ok() {
                let ring = (self.ple_state.ring.length() / 4) as usize;
                restored = self.executor.encode_copy_with_offsets(
                    encoder,
                    &buffers.ring[capture],
                    0,
                    &self.ple_state.ring,
                    0,
                    ring,
                );
            }
            encoder.end_encoding();
            O::observe(|| trace.finish("encode", encoding));
            // A partial restore would leave mixed states.
            if let Err(error) =
                restored.and_then(|()| profile.submit::<O>("rollback", command_buffer, trace))
            {
                self.poisoned = true;
                return Err(error);
            }
            let engaged = pending.position + k + 1;
            #[cfg(test)]
            let truncate = mutation != Some(VerifyMutation::NoTruncate);
            #[cfg(not(test))]
            let truncate = true;
            for state in self.states[..c.layer_kinds.len()]
                .iter_mut()
                .filter(|_| truncate)
            {
                if let LayerState::Full(full) = state {
                    if let Err(error) = full.0.truncate(engaged) {
                        self.poisoned = true;
                        return Err(error);
                    }
                }
            }
        }
        self.position = pending.position + k + 1;
        self.ple_state.step = pending.ple_step + k + 1;
        self.ple_state.context = pending.contexts[k].clone();
        O::observe(|| trace.finish("accept", commit));
        #[cfg(test)]
        match mutation {
            Some(VerifyMutation::PleStepOff) => self.ple_state.step -= 1,
            Some(VerifyMutation::StaleContext) if k > 0 => {
                self.ple_state.context = pending.contexts[k - 1].clone();
            }
            _ => {}
        }
        Ok(())
    }

    /// Oracles: observable trunk state, valid prefixes only (committed positions):
    /// DeltaNet states, KV rows `[0, len)`, complete pooled blocks,
    /// raw keys of the current block, ring, PLE step and context.
    #[cfg(test)]
    pub(crate) fn state_digest(&self) -> Result<StateDigest> {
        let c = &self.ckpt.config;
        let mut bits = vec![self.position as u32, self.ple_state.step as u32];
        for state in &self.states[..c.layer_kinds.len()] {
            match state {
                LayerState::Linear(state) => bits.extend(state.state_bits()?),
                LayerState::Full(full) => self.full_bits(&full.0, &full.1, &mut bits)?,
            }
        }
        bits.extend(read_u32_buffer(
            &self.ple_state.ring,
            (self.ple_state.ring.length() / 4) as usize,
        )?);
        Ok(StateDigest {
            bits,
            context: self.ple_state.context.clone(),
        })
    }

    /// Full trunk raw rings, including slots outside the current block's
    /// valid prefix: verification must restore those bytes as well.
    #[cfg(test)]
    pub(crate) fn raw_ring_bits(&self) -> Result<Vec<u32>> {
        let mut bits = Vec::new();
        for state in &self.states[..self.weights.layers.len()] {
            if let LayerState::Full(full) = state {
                bits.extend(read_u32_buffer(
                    &full.1.raw,
                    (full.1.raw.length() / 4) as usize,
                )?);
            }
        }
        Ok(bits)
    }

    /// Include unused raw slots so a no-op restore cannot pass the rollback gate.
    #[cfg(all(test, feature = "devtools"))]
    pub(super) fn mtp_raw_ring(&self) -> Result<(usize, Vec<u32>)> {
        let Some(LayerState::Full(full)) = self.states.get(self.ckpt.config.layer_kinds.len())
        else {
            return Err(InferError::Config("missing MTP ring".into()));
        };
        let raw = &full.1.raw;
        Ok((
            self.indexer_dims.compress,
            read_u32_buffer(raw, (raw.length() / 4) as usize)?,
        ))
    }

    /// Oracles: fingerprint of the MTP history (KV, pooled keys of the
    /// complete blocks, raw keys of the current block).
    #[cfg(test)]
    pub(crate) fn mtp_state_digest(&self) -> Result<Vec<u32>> {
        match self.states.get(self.ckpt.config.layer_kinds.len()) {
            Some(LayerState::Full(full)) => {
                let mut bits = Vec::new();
                self.full_bits(&full.0, &full.1, &mut bits)?;
                Ok(bits)
            }
            _ => Err(InferError::Config(
                "Flash-Next: MTP head missing".to_string(),
            )),
        }
    }

    /// Oracles: observable bits of a QSA layer (KV, pooled keys of the
    /// complete blocks, raw keys of the current block).
    #[cfg(test)]
    fn full_bits(
        &self,
        kv: &FullAttentionMetalState,
        indexer: &IndexerState,
        bits: &mut Vec<u32>,
    ) -> Result<()> {
        let c = &self.ckpt.config;
        let compress = self.indexer_dims.compress;
        let d = self.indexer_dims.head_dim;
        let kv_dim = c.kv_heads * c.head_dim;
        let len = kv.len();
        let (keys, values) = kv.dense_f32_buffers()?;
        bits.push(len as u32);
        bits.extend(read_u32_buffer(keys, len * kv_dim)?);
        bits.extend(read_u32_buffer(values, len * kv_dim)?);
        bits.extend(read_u32_buffer(&indexer.pooled, (len / compress) * d)?);
        bits.extend(read_u32_buffer(&indexer.raw, (len % compress) * d)?);
        Ok(())
    }

    fn full_storage(&self, capacity: usize) -> Result<(FullAttentionMetalState, Buffer)> {
        let c = &self.ckpt.config;
        // Flash-Next pins KV to f32, including when a session grows.
        let kv = self.arena.full_attention_with_format(
            capacity,
            c.heads,
            c.kv_heads,
            c.head_dim,
            crate::decode_resident::KvFormat::F32,
            None,
        )?;
        let pooled = zeros(
            &self.executor,
            (capacity / c.indexer_compress + 1) * c.indexer_head_dim,
        );
        Ok((kv, pooled))
    }

    fn fresh_states(&self, capacity: usize) -> Result<Vec<LayerState>> {
        let c = &self.ckpt.config;
        let spec = self.linear_spec;
        let dims = self.linear_dims;
        let conv_len = (spec.conv_kernel_dim - 1) * dims.conv_dim;
        let ssm_len = spec.num_value_heads * spec.value_head_dim * spec.key_head_dim;
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .map(|_| crate::qwen_loader::qwen4_exp::Qwen4ExpLayerKind::Full);
        c.layer_kinds
            .iter()
            .chain(mtp.iter())
            .map(|kind| match kind {
                crate::qwen_loader::qwen4_exp::Qwen4ExpLayerKind::Linear => {
                    let mut state = None;
                    self.executor.ensure_linear_attention_metal_state(
                        &mut state,
                        &vec![0.0; conv_len],
                        &vec![0.0; ssm_len],
                        dims.conv_dim,
                        conv_len,
                        ssm_len,
                        spec,
                    )?;
                    state.map(LayerState::Linear).ok_or_else(|| {
                        InferError::Metal("DeltaNet state not allocated".to_string())
                    })
                }
                crate::qwen_loader::qwen4_exp::Qwen4ExpLayerKind::Full => {
                    let (kv, pooled) = self.full_storage(capacity)?;
                    let indexer = IndexerState {
                        pooled,
                        raw: zeros(&self.executor, c.indexer_compress * c.indexer_head_dim),
                    };
                    Ok(LayerState::Full(Box::new((kv, indexer))))
                }
            })
            .collect()
    }

    /// Bytes allocated by the session excluding weights (oracles): own buffers,
    /// DeltaNet states and snapshots, f32 KV. The oracle capture buffers
    /// (`#[cfg(test)]`) are excluded from the measure as from the production
    /// budget.
    #[cfg(test)]
    pub(crate) fn owned_state_bytes(&self) -> u64 {
        let c = &self.ckpt.config;
        let own = [
            &self.h[0],
            &self.h[1],
            &self.x,
            &self.branch,
            &self.logits,
            &self.index,
            &self.capture,
            &self.hc_scratch.normed,
            &self.hc_scratch.low,
            &self.hc_scratch.up,
            &self.hc_scratch.inject,
            &self.hc_scratch.down_partial,
            &self.ple_scratch.emb,
            &self.ple_scratch.key,
            &self.ple_scratch.key_normed,
            &self.ple_scratch.value,
            &self.ple_scratch.query,
            &self.ple_scratch.gated,
            &self.ple_scratch.normed,
            &self.qsa_scratch.q_gate,
            &self.qsa_scratch.q_raw,
            &self.qsa_scratch.gate,
            &self.qsa_scratch.q_roped,
            &self.qsa_scratch.k_raw,
            &self.qsa_scratch.k_roped,
            &self.qsa_scratch.v,
            &self.qsa_scratch.scores,
            &self.qsa_scratch.ctx,
            &self.qsa_scratch.gated,
            &self.ple_state.bytes,
            &self.ple_state.ring,
            &self.indexer_scratch.qk,
            &self.indexer_scratch.q,
            &self.indexer_scratch.scores,
            &self.indexer_scratch.selected,
            &self.indexer_scratch.topk.partials,
            &self.indexer_scratch.topk.state,
        ]
        .iter()
        .map(|b| b.length())
        .sum::<u64>()
            + self
                .dflash_taps
                .as_ref()
                .map_or(0, |taps| taps.buffer.length())
            + self.verify.as_ref().map_or(0, |v| {
                v.embed
                    .iter()
                    .chain(&v.ple_bytes)
                    .chain(&v.index)
                    .chain(&v.residual)
                    .chain(v.raw.iter().flatten())
                    .chain(&v.ring)
                    .map(|b| b.length())
                    .sum::<u64>()
                    + v.linear
                        .iter()
                        .flatten()
                        .map(MetalExecutor::linear_attn_state_bytes)
                        .sum::<u64>()
                    + v.batched.allocated_bytes()
                    + v.indices.length()
            })
            + self.mtp.as_ref().map_or(0, |m| {
                [
                    &m.h[0],
                    &m.h[1],
                    &m.embed,
                    &m.e_normed,
                    &m.fe,
                    &m.h_normed,
                    &m.fh,
                    &m.out,
                    &m.raw_snapshot,
                ]
                .iter()
                .map(|b| b.length())
                .sum::<u64>()
            });
        let states: u64 = self
            .states
            .iter()
            .map(|state| match state {
                LayerState::Linear(state) => MetalExecutor::linear_attn_state_bytes(state),
                LayerState::Full(full) => {
                    (full.0.capacity() * 2 * c.kv_heads * c.head_dim * std::mem::size_of::<f32>())
                        as u64
                        + full.1.pooled.length()
                        + full.1.raw.length()
                }
            })
            .sum();
        let snapshots: u64 = self
            .initial_linear
            .iter()
            .flatten()
            .map(MetalExecutor::linear_attn_state_bytes)
            .sum();
        let gathered =
            (self.gathered.capacity() * 2 * c.kv_heads * c.head_dim * std::mem::size_of::<f32>())
                as u64;
        own + states + snapshots + gathered
    }

    /// Bytes allocated on the session's Metal device (oracles, `qwen4-greedy --timings`).
    pub(crate) fn device_allocated_bytes(&self) -> u64 {
        self.executor.device().current_allocated_size()
    }

    /// Accumulated GPU profile, if active.
    #[cfg(feature = "devtools")]
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the profiling oracles read the profiler")
    )]
    pub(crate) fn profiler_mut(&mut self) -> Option<&mut super::profile::StepProfiler> {
        self.profiler.as_mut()
    }

    #[cfg(all(test, feature = "devtools"))]
    pub(super) fn enable_profiling(&mut self) -> Result<()> {
        self.profiler = Some(super::profile::StepProfiler::new(self.executor.device())?);
        self.observe = true;
        Ok(())
    }

    /// Runs diagnostic setup without opening sampled encoders.
    #[cfg(all(test, feature = "devtools"))]
    pub(crate) fn without_profiling<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let profiler = self.profiler.take();
        let result = run(self);
        self.profiler = profiler;
        result
    }

    /// Reads back the QSA selection and scores of the last step (oracles). The
    /// position has already advanced: the step read back is `position − 1`.
    #[cfg(test)]
    fn read_qsa_capture<O: Observer>(&self) -> Result<Vec<Option<QsaCapture>>> {
        let c = &self.ckpt.config;
        let keep = self.indexer_dims.keep;
        let complete = self.position / self.indexer_dims.compress;
        let stride = self.capacity / self.indexer_dims.compress + 1;
        let selections =
            read_step_buffer::<O, u32>(&self.selection_capture, c.layer_kinds.len() * keep)?;
        let scores = read_step_buffer::<O, f32>(&self.score_capture, c.layer_kinds.len() * stride)?;
        Ok(c.layer_kinds
            .iter()
            .enumerate()
            .map(|(index, kind)| {
                (*kind == crate::qwen_loader::qwen4_exp::Qwen4ExpLayerKind::Full && complete > keep)
                    .then(|| {
                        (
                            selections[index * keep..(index + 1) * keep].to_vec(),
                            scores[index * stride..index * stride + complete].to_vec(),
                        )
                    })
            })
            .collect())
    }

    /// Probe of the indexer of layer `layer` after a step (oracles):
    /// indexer queries (valid for the last QSA layer of the step),
    /// pooled keys of the first `blocks` blocks and raw keys of the current block.
    #[cfg(test)]
    pub(crate) fn indexer_probe(&self, layer: usize, blocks: usize) -> Result<IndexerProbe> {
        let d = self.indexer_dims.head_dim;
        let LayerState::Full(full) = &self.states[layer] else {
            return Err(InferError::Config(format!("layer {layer} has no indexer")));
        };
        Ok(IndexerProbe {
            qk: read_f32_buffer(&self.indexer_scratch.qk, (self.indexer_dims.heads + 1) * d)?,
            q: read_f32_buffer(&self.indexer_scratch.q, self.indexer_dims.heads * d)?,
            pooled: read_f32_buffer(&full.1.pooled, blocks * d)?,
            raw: read_f32_buffer(&full.1.raw, self.indexer_dims.compress * d)?,
        })
    }

    /// Position of the next token.
    pub(crate) fn position(&self) -> usize {
        self.position
    }

    /// Borrows the live trunk QSA caches and scratch for isolated kernel timings.
    #[cfg(all(test, feature = "devtools"))]
    pub(super) fn qsa_profile_parts(&self) -> super::profile_long::QsaProfileParts<'_> {
        super::profile_long::QsaProfileParts {
            arena: &self.arena,
            layers: self.states[..self.weights.layers.len()]
                .iter()
                .filter_map(|state| match state {
                    LayerState::Full(full) => Some((&full.0, &full.1)),
                    LayerState::Linear(_) => None,
                })
                .collect(),
            scratch: &self.qsa_scratch,
            indexer: &self.indexer_scratch,
            dims: self.qsa_dims,
            idx: self.indexer_dims,
        }
    }

    /// Executor, kernels, lm_head and hidden width (row profile).
    #[cfg(all(test, feature = "devtools"))]
    pub(crate) fn head_parts(
        &self,
    ) -> (
        &MetalExecutor,
        &FlashNextKernels,
        &crate::metal_backend::MetalLinearWeightBuffers,
        usize,
    ) {
        (
            &self.executor,
            &self.kernels,
            &self.weights.lm_head,
            self.ckpt.config.hidden,
        )
    }

    /// DeltaNet layers (weights, state) and MoE of all layers, with their
    /// dimensions (row profile of step 6 D).
    #[cfg(all(test, feature = "devtools"))]
    pub(crate) fn deltanet_and_moe(&self) -> DeltaNetAndMoe<'_> {
        let mut linear = Vec::new();
        for (layer, state) in self.weights.layers.iter().zip(&self.states) {
            if let (MixerWeights::Linear(w), LayerState::Linear(state)) = (&layer.mixer, state) {
                linear.push((&**w, state));
            }
        }
        DeltaNetAndMoe {
            linear,
            moe: self.weights.layers.iter().map(|layer| &layer.moe).collect(),
            spec: self.linear_spec,
            dims: self.linear_dims,
            top_k: self.ckpt.config.top_k,
        }
    }

    /// Width of the hc residual (oracles).
    #[cfg(test)]
    pub(crate) fn hc_width(&self) -> usize {
        self.hc_dims.width()
    }

    /// Capacity of the session (tokens).
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Resets the session to the start of a sequence: initial DeltaNet states, empty
    /// KV, PLE zeroed. The session is invalidated during the
    /// restore and only becomes usable again after a full success, which
    /// also lifts the invalidation from an earlier GPU error.
    ///
    /// # Errors
    ///
    /// Returns a Metal copy or KV truncation error.
    pub(crate) fn reset(&mut self) -> Result<()> {
        #[cfg(test)]
        let mut host = HostPhase::new("prompt", "clear prefix state");
        self.clear_prefixes();
        // Invalidated during the restore: a partial failure leaves mixed states,
        // which only a complete `reset` rehabilitates.
        self.poisoned = true;
        self.pending = None;
        #[cfg(test)]
        host.next("restore DeltaNet and truncate KV");
        for (index, (state, initial)) in
            self.states.iter_mut().zip(&self.initial_linear).enumerate()
        {
            #[cfg(not(test))]
            let _ = index;
            #[cfg(test)]
            if self
                .fail_reset_after_layer
                .take_if(|after| *after < index)
                .is_some()
            {
                return Err(InferError::Metal(format!(
                    "reset failure at layer {index} (injected)"
                )));
            }
            match (state, initial) {
                (LayerState::Linear(state), Some(initial)) => {
                    self.executor.restore_linear_attn_state(state, initial)?;
                }
                (LayerState::Full(full), None) => full.0.truncate(0)?,
                _ => {
                    return Err(InferError::Config(
                        "Flash-Next reset: states and snapshots misaligned".to_string(),
                    ))
                }
            }
        }
        #[cfg(test)]
        host.next("reset PLE and position");
        let c = &self.ckpt.config;
        self.ple_state.reset(c.ngram_size, c.eos);
        self.position = 0;
        self.mtp_raw_rows = None;
        self.epoch += 1;
        #[cfg(test)]
        {
            self.mtp_seed_state_rows = 0;
            self.mtp_seed_batched_rows = 0;
        }
        self.base_checkpoint = None;
        self.poisoned = false;
        Ok(())
    }

    fn checkpoint_buffer_bytes(&self) -> u64 {
        self.states
            .iter()
            .map(|state| match state {
                LayerState::Linear(state) => MetalExecutor::linear_attn_state_bytes(state),
                LayerState::Full(full) => full.1.raw.length(),
            })
            .sum::<u64>()
            + self.ple_state.ring.length()
    }

    fn checkpoint_buffer(&self, bytes: u64) -> Result<Buffer> {
        checked_buffer(
            self.executor.device(),
            bytes,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn snapshot_ring(&self, source: &Buffer) -> Result<Buffer> {
        let copy = self.checkpoint_buffer(source.length())?;
        self.copy_f32(source, &copy, (source.length() / 4) as usize)?;
        Ok(copy)
    }

    /// Resume point at the current position: DeltaNet states, KV lengths,
    /// ring and PLE context. The KV and pooled keys of earlier positions
    /// are not copied: the resume is valid as long as the
    /// session is not reset (only positions >= the point are
    /// rewritten afterwards).
    ///
    /// # Errors
    ///
    /// Returns a Metal copy error, or if the session is invalidated: its
    /// state is partial and a later `restore` would pass it off as sound.
    pub(crate) fn checkpoint(&mut self, guard: Option<&MemoryGuard>) -> Result<SessionCheckpoint> {
        self.refuse_pending()?;
        self.refuse_poisoned()?;
        if let Some(guard) = guard {
            self.prefill_buffers = None;
            guard
                .check_allocation(self.checkpoint_buffer_bytes())
                .map_err(InferError::MemoryGuard)?;
        }
        let states: Vec<_> = self
            .states
            .iter()
            .map(|state| match state {
                LayerState::Linear(state) => Some(state),
                LayerState::Full(_) => None,
            })
            .collect();
        let linear = self.executor.snapshot_linear_attn_states(&states)?;
        let kv_lens = self
            .states
            .iter()
            .map(|state| match state {
                LayerState::Full(full) => Some(full.0.len()),
                LayerState::Linear(_) => None,
            })
            .collect();
        let ple_ring = self.snapshot_ring(&self.ple_state.ring)?;
        let indexer_raw = self
            .states
            .iter()
            .map(|state| match state {
                LayerState::Full(full) => self.snapshot_ring(&full.1.raw).map(Some),
                LayerState::Linear(_) => Ok(None),
            })
            .collect::<Result<_>>()?;
        let id = self.next_checkpoint.get();
        self.next_checkpoint.set(id + 1);
        Ok(SessionCheckpoint {
            id,
            position: self.position,
            epoch: self.epoch,
            linear,
            kv_lens,
            indexer_raw,
            ple_ring,
            ple_context: self.ple_state.context.clone(),
            ple_step: self.ple_state.step,
        })
    }

    /// Resumes at `checkpoint`. The session is invalidated during the
    /// restore and refuses a point from an epoch before a `reset`.
    ///
    /// # Errors
    ///
    /// Returns a Metal copy or truncation error, or a stale point.
    pub(crate) fn restore(&mut self, checkpoint: &SessionCheckpoint) -> Result<()> {
        self.refuse_pending()?;
        // Valid if taken on the current branch, or if it is the base of this
        // branch (repeated resumes from the same point).
        let same_branch = checkpoint.epoch == self.epoch && checkpoint.position <= self.position;
        if !same_branch && self.base_checkpoint != Some(checkpoint.id) {
            return Err(InferError::Config(
                "stale Flash-Next resume point (other history branch)".to_string(),
            ));
        }
        self.clear_prefixes();
        self.poisoned = true;
        let mut pairs = Vec::new();
        for ((state, linear), len) in self
            .states
            .iter_mut()
            .zip(&checkpoint.linear)
            .zip(&checkpoint.kv_lens)
        {
            match (state, linear, len) {
                (LayerState::Linear(state), Some(snapshot), None) => {
                    pairs.push((&*state, snapshot));
                }
                (LayerState::Full(full), None, Some(len)) => full.0.truncate(*len)?,
                _ => {
                    return Err(InferError::Config(
                        "Flash-Next resume point misaligned".to_string(),
                    ))
                }
            }
        }
        self.executor.restore_linear_attn_states(&pairs)?;
        for (state, raw) in self.states.iter().zip(&checkpoint.indexer_raw) {
            if let (LayerState::Full(full), Some(raw)) = (state, raw) {
                let len = (raw.length() / 4) as usize;
                self.copy_f32(raw, &full.1.raw, len)?;
            }
        }
        let ring_len = (checkpoint.ple_ring.length() / 4) as usize;
        self.copy_f32(&checkpoint.ple_ring, &self.ple_state.ring, ring_len)?;
        self.ple_state.context = checkpoint.ple_context.clone();
        self.ple_state.step = checkpoint.ple_step;
        self.position = checkpoint.position;
        self.mtp_raw_rows = None;
        self.epoch += 1;
        self.base_checkpoint = Some(checkpoint.id);
        self.poisoned = false;
        Ok(())
    }

    /// Copies `len` f32 from `src` to `dst` (command buffer awaited).
    fn copy_f32(&self, src: &Buffer, dst: &Buffer, len: usize) -> Result<()> {
        self.copy_f32_traced(src, dst, len, Stage::default())
    }

    fn copy_f32_traced(&self, src: &Buffer, dst: &Buffer, len: usize, trace: Stage) -> Result<()> {
        if self.observing() {
            self.copy_f32_traced_observer::<Active>(src, dst, len, trace)
        } else {
            self.copy_f32_traced_observer::<()>(src, dst, len, trace)
        }
    }

    fn copy_f32_traced_observer<O: Observer>(
        &self,
        src: &Buffer,
        dst: &Buffer,
        len: usize,
        trace: Stage,
    ) -> Result<()> {
        let encoding = O::observe(|| trace.start());
        let command_buffer = self.queue.new_command_buffer();
        let encoder = O::Encoder::from(command_buffer.new_compute_command_encoder());
        let guard = EncoderEndGuard::new(&encoder);
        self.executor
            .encode_copy_with_offsets(encoder, src, 0, dst, 0, len)?;
        guard.end();
        O::observe(|| trace.finish("encode", encoding));
        O::submit(command_buffer, trace)
    }

    pub(super) fn draft_target(&self) -> &Qwen4ExpCheckpoint {
        &self.ckpt
    }

    pub(super) fn ensure_verifier(&mut self) -> Result<()> {
        if self.verify.is_none() {
            crate::memory_guard::process_memory_guard()
                .check_allocation(trunk_verifier_bytes(&self.ckpt, self.capacity))
                .map_err(InferError::MemoryGuard)?;
            self.verify = Some(self.verify_buffers()?);
        }
        Ok(())
    }

    /// Enables selected HC taps on a fresh sequence; no allocation in ordinary AR.
    pub(super) fn enable_dflash_taps(&mut self, taps: &[usize]) -> Result<()> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        if self.position != 0 {
            return Err(InferError::Config(
                "DFlash taps require a fresh session".into(),
            ));
        }
        let layers =
            crate::qwen4_exp::dflash_capture_layers(taps, self.ckpt.config.layer_kinds.len())?;
        if self
            .dflash_taps
            .as_ref()
            .is_some_and(|taps| taps.layers == layers)
            && self.verify.is_some()
        {
            return Ok(());
        }
        let tap_bytes = ((VERIFY_ROWS + 1) * layers.len() * self.ckpt.config.hidden * 4) as u64;
        // The row capture width is part of the prefill layout.
        self.prefill_buffers = None;
        let verify_bytes = if self.verify.is_none() {
            trunk_verifier_bytes(&self.ckpt, self.capacity)
        } else {
            0
        };
        crate::memory_guard::process_memory_guard()
            .check_allocation(tap_bytes.saturating_add(verify_bytes))
            .map_err(InferError::MemoryGuard)?;
        self.dflash_taps = Some(DFlashTapCapture {
            readback: true,
            buffer: zeros(&self.executor, layers.len() * self.ckpt.config.hidden),
            layers,
        });
        let width = self.dflash_tap_width()?;
        if let Some(verify) = self.verify.as_mut() {
            let taps = zeros(&self.executor, VERIFY_ROWS * width);
            verify.dflash_taps = Some(taps.clone());
            verify.batched.dflash_taps = Some(taps);
        } else {
            self.verify = Some(self.verify_buffers()?);
        }
        Ok(())
    }

    pub(super) fn dflash_tap_width(&self) -> Result<usize> {
        self.dflash_taps
            .as_ref()
            .map(|taps| taps.layers.len() * self.ckpt.config.hidden)
            .ok_or_else(|| InferError::Config("DFlash requires enabled taps".into()))
    }

    /// Committed prompt taps in row order, using the same prefill kernels as AR.
    #[cfg(all(test, feature = "devtools"))]
    pub(super) fn prefill_dflash_taps(&mut self, tokens: &[usize]) -> Result<crate::Tensor> {
        let width = self.dflash_tap_width()?;
        let mut packed = Vec::with_capacity(tokens.len() * width);
        self.prefill_dflash_with(tokens, false, &mut |_, rows, buffer| {
            packed.extend(read_f32_buffer(buffer, rows * width)?);
            Ok(())
        })?;
        crate::Tensor::from_vec(vec![tokens.len(), width], packed)
    }

    fn resident_embedding(&self) -> Option<&crate::metal_backend::MetalEmbeddingWeightBuffers> {
        self.dflash_taps
            .as_ref()
            .filter(|taps| !taps.readback)
            .and(self.weights.embedding.as_ref())
    }

    fn stage_embeddings<O: Observer>(
        &self,
        tokens: &[usize],
        output: &metal::BufferRef,
    ) -> Result<()> {
        let c = &self.ckpt.config;
        if tokens.iter().any(|&token| token >= c.vocab) {
            return Err(InferError::Config(
                "embedding token outside vocabulary".into(),
            ));
        }
        if self.resident_embedding().is_some() {
            let indices: Vec<_> = tokens
                .iter()
                .flat_map(|&id| std::iter::repeat_n(id as u32, c.hc_count))
                .collect();
            write_step_buffer::<O, _>(output, &indices)
        } else {
            // Write directly into the idle shared slot. A second host copy
            // of 2048 × 8192 f32 streams would allocate 64 MiB per pass.
            let table = Qwen4ExpCheckpoint::trunk("embed_tokens");
            let rows = tokens.iter().map(|&token| {
                self.ckpt
                    .affine_rows(&table, None, token..token + 1)
                    .map(crate::Tensor::into_data)
            });
            write_f32_rows::<O>(output, rows, c.hc_count)
        }
    }

    fn encode_embeddings(
        &self,
        encoder: impl DispatchEncoder,
        input: &metal::BufferRef,
        output: &metal::BufferRef,
        rows: usize,
    ) -> Result<()> {
        if let Some(embedding) = self.resident_embedding() {
            self.executor.encode_embeddings_from_indices_scaled(
                encoder,
                embedding,
                input,
                output,
                self.ckpt.config.hidden,
                rows * self.ckpt.config.hc_count,
                1.0,
                false,
            )?;
        } else {
            self.executor.encode_copy_with_offsets(
                encoder,
                input,
                0,
                output,
                0,
                rows * self.hc_dims.width(),
            )?;
        }
        crate::metal_backend::post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Scope the optimization to one internal operation. Do not infer the
    /// generation mode from a short final batch or a host-resident draft.
    pub(super) fn with_moe_decode<T>(
        &mut self,
        eligible: bool,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let enabled = eligible && crate::runtime_flags::qwen4_moe_decode(self.moe_decode_available);
        let previous = std::mem::replace(&mut self.fold_moe, enabled);
        let result = run(self);
        self.fold_moe = previous;
        result
    }

    #[cfg(all(test, feature = "devtools"))]
    pub(super) fn greedy_step(
        &mut self,
        token: usize,
        logits: bool,
        layers: bool,
    ) -> Result<StepOutput> {
        self.with_moe_decode(true, |s| s.step(token, logits, layers))
    }

    /// Decodes `token` at the current position. `logits` and `layers` request
    /// reading back the logits and the per-layer residuals (oracles).
    ///
    /// # Errors
    ///
    /// Returns an error if the capacity is reached, on an n-gram read or
    /// on Metal encoding and execution.
    pub(crate) fn step(&mut self, token: usize, logits: bool, layers: bool) -> Result<StepOutput> {
        self.step_with(token, logits, layers, true, true, &mut ())
    }

    /// Replays `token` (context) without final mixer or lm_head: states, KV and
    /// indexer advance, no argmax is produced.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::step`].
    pub(crate) fn replay(&mut self, token: usize) -> Result<()> {
        self.replay_profiled(token, &mut ())
    }

    fn replay_profiled(&mut self, token: usize, profile: &mut impl PrefillProfile) -> Result<()> {
        self.step_with(token, false, false, false, false, profile)
            .map(|_| ())
    }

    fn stage_token_ple<O: Observer>(&mut self, token: usize) -> Result<NgramContext> {
        let c = &self.ckpt.config;
        // PLE: hashing on a clone of the context (committed only if the step
        // succeeds) and n-gram reads finished before the commit.
        let p = &self.ckpt.ngram_params;
        let mut context = self.ple_state.context.clone();
        let ids = context.step(
            token as u64,
            c.heads_per_ngram,
            &p.multipliers,
            &p.vocab_sizes,
            &p.offsets,
        );
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_ngram_read) {
            return Err(InferError::Config(
                "n-gram read failure (injected)".to_string(),
            ));
        }
        stage_rows::<O>(&self.ckpt, &ids, &self.ple_state.bytes)?;
        Ok(context)
    }

    fn check_step(&self) -> Result<()> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        if self.position >= self.capacity {
            return Err(InferError::Config(format!(
                "resident Flash-Next: capacity of {} tokens reached",
                self.capacity
            )));
        }
        Ok(())
    }

    fn step_with(
        &mut self,
        token: usize,
        logits: bool,
        layers: bool,
        head: bool,
        qwen4_resident_decode: bool,
        profile: &mut impl PrefillProfile,
    ) -> Result<StepOutput> {
        if self.observing() {
            self.step_with_observer::<Active>(
                token,
                logits,
                layers,
                head,
                qwen4_resident_decode,
                profile,
            )
        } else {
            self.step_with_observer::<()>(
                token,
                logits,
                layers,
                head,
                qwen4_resident_decode,
                profile,
            )
        }
    }

    fn step_with_observer<O: Observer>(
        &mut self,
        token: usize,
        logits: bool,
        layers: bool,
        head: bool,
        qwen4_resident_decode: bool,
        profile: &mut impl PrefillProfile,
    ) -> Result<StepOutput> {
        #[cfg(test)]
        let mut decode = HostPhase::new("decode host", "last embedding");
        self.check_step()?;
        let host_started = std::time::Instant::now();
        // The capture scratch is not read until after the input gather, so it
        // also stages the HC-stream indices without aliasing the output h[0].
        let gpu_embedding = self.resident_embedding().is_some();
        self.stage_embeddings::<O>(
            &[token],
            if gpu_embedding {
                &self.capture
            } else {
                &self.h[0]
            },
        )?;
        #[cfg(test)]
        decode.next("last n-gram and PLE");
        let context = self.stage_token_ple::<O>(token)?;
        let host = host_started.elapsed();

        // Metadata advanced during encoding, restored if it fails:
        // nothing is submitted, so the GPU has modified nothing.
        #[cfg(test)]
        decode.next("step rollback metadata");
        let kv_lens: Vec<Option<usize>> = self
            .states
            .iter()
            .map(|state| match state {
                LayerState::Full(full) => Some(full.0.len()),
                LayerState::Linear(_) => None,
            })
            .collect();
        let ple_step = self.ple_state.step;
        let _observation = O::observe(|| self.trace.observe());
        let trace = O::observe(|| {
            if head {
                self.trace.decode("AR step")
            } else {
                self.trace.prefill("prefill replay")
            }
        });
        #[cfg(test)]
        decode.next("step command and encoder");
        let encode_started = std::time::Instant::now();
        let queue = self.queue.clone();
        let command_buffer = queue.new_command_buffer();
        #[cfg(feature = "devtools")]
        let mut profiler = O::observe(|| self.profiler.take());
        let dispatch = crate::metal_backend::Passes::new(command_buffer);
        #[cfg(feature = "devtools")]
        let mut encoders = match profiler.as_mut() {
            Some(profiler) => {
                profiler.begin_step();
                Encoders::<O>::profiled(command_buffer, profiler)
            }
            None => Encoders::<O>::for_step(command_buffer, trace, &mut self.sections, &dispatch),
        };
        #[cfg(not(feature = "devtools"))]
        let mut encoders =
            Encoders::<O>::for_step(command_buffer, trace, &mut self.sections, &dispatch);
        let io = TokenIo {
            ple_bytes: self.ple_state.bytes.clone(),
            index: self.index.clone(),
            residual: None,
        };
        #[cfg(test)]
        decode.next("encode last token");
        let encoded = (|| {
            if gpu_embedding {
                self.encode_embeddings(encoders.at(Brick::Hc)?, &self.capture, &self.h[0], 1)?;
            }
            self.encode_token(
                &mut encoders,
                logits,
                layers,
                head,
                &io,
                qwen4_resident_decode,
            )
        })();
        #[cfg(test)]
        decode.next("end step encoding");
        let encoded = encoded.and(encoders.end_step(&mut self.sections));
        if let Err(error) = encoded {
            #[cfg(feature = "devtools")]
            if O::ENABLED {
                if let Some(profiler) = profiler.as_mut() {
                    profiler.abort_step();
                }
                self.profiler = profiler;
            }
            self.ple_state.step = ple_step;
            for (state, len) in self.states.iter_mut().zip(kv_lens) {
                if let (LayerState::Full(kv), Some(len)) = (state, len) {
                    if kv.0.truncate(len).is_err() {
                        self.poisoned = true;
                    }
                }
            }
            return Err(error);
        }
        let encode = encode_started.elapsed();
        #[cfg(feature = "devtools")]
        if O::ENABLED {
            self.profiler = profiler;
        }
        O::observe(|| {
            trace.host("staging", host_started, host);
            trace.host("encode", encode_started, encode);
        });
        #[cfg(test)]
        decode.next("step submit through completion");
        self.finish_submission::<O>(
            command_buffer,
            if !O::ENABLED && head {
                O::submit(command_buffer, trace)
            } else {
                profile.submit(trace, command_buffer, None)
            },
            self.position + 1,
        )?;
        O::observe(|| trace.emit_sections(command_buffer, self.sections.as_deref()));
        #[cfg(test)]
        decode.next("publish and read argmax");
        self.ple_state.context = context;
        self.read_step::<O>(head, logits, layers, host, encode)
    }

    fn read_step<O: Observer>(
        &self,
        head: bool,
        logits: bool,
        layers: bool,
        host: std::time::Duration,
        encode: std::time::Duration,
    ) -> Result<StepOutput> {
        let width = self.hc_dims.width();
        let (vocab, layer_count) = (self.ckpt.config.vocab, self.ckpt.config.layer_kinds.len());
        let argmax = if head {
            read_step_buffer::<O, u32>(&self.index, 1)?
                .first()
                .copied()
                .ok_or_else(|| InferError::Metal("resident argmax missing".to_string()))?
        } else {
            u32::MAX
        };
        Ok(StepOutput {
            argmax,
            dflash_taps: self
                .dflash_taps
                .as_ref()
                .filter(|taps| taps.readback)
                .map(|taps| {
                    let width = taps.layers.len() * self.ckpt.config.hidden;
                    crate::Tensor::from_vec(
                        vec![1, width],
                        read_step_buffer::<O, f32>(&taps.buffer, width)?,
                    )
                })
                .transpose()?,
            logits: logits
                .then(|| read_step_buffer::<O, f32>(&self.logits, vocab))
                .transpose()?,
            layers: layers
                .then(|| {
                    read_step_buffer::<O, f32>(&self.capture, layer_count * width)
                        .map(|all| all.chunks_exact(width).map(<[f32]>::to_vec).collect())
                })
                .transpose()?,
            #[cfg(test)]
            qsa: layers.then(|| self.read_qsa_capture::<O>()).transpose()?,
            #[cfg(test)]
            routing: layers
                .then(|| {
                    read_step_buffer::<O, u32>(
                        &self.routing_capture,
                        layer_count * self.ckpt.config.top_k,
                    )
                    .map(|all| {
                        all.chunks_exact(self.ckpt.config.top_k)
                            .map(<[u32]>::to_vec)
                            .collect()
                    })
                })
                .transpose()?,
            host,
            encode,
        })
    }

    /// Oracles: raw gains of the MTP input norms (embedding, streams), for the
    /// gain mutations.
    #[cfg(test)]
    pub(crate) fn mtp_norm_buffers(&self) -> Option<(&Buffer, &Buffer)> {
        self.weights
            .mtp
            .as_ref()
            .map(|w| (&w.norm_embedding, &w.norm_hidden))
    }

    /// Truncates the MTP history to `rows` rows: removes the rows of the chained
    /// drafts, built on speculative residuals, and restores
    /// the raw-key ring of the indexer from the snapshot taken at `rows` rows
    /// ([`Self::mtp_snapshot_raw`]). The pooled blocks of those rows are
    /// rewritten before being read.
    ///
    /// # Errors
    ///
    /// Returns an error on an invalidated session, without an MTP head, if `rows`
    /// exceeds the history, or if the current block is non-empty with no
    /// snapshot taken at `rows` rows. A failure of the restore copy
    /// invalidates the session.
    pub(crate) fn mtp_truncate(&mut self, rows: usize) -> Result<()> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        let (Some(mtp), Some(LayerState::Full(full))) = (&self.mtp, self.states.last_mut()) else {
            return Err(InferError::Config(
                "Flash-Next: MTP head missing".to_string(),
            ));
        };
        let len = full.0.len();
        if rows > len {
            return Err(InferError::Config(format!(
                "MTP truncation to {rows} rows beyond the history ({len})"
            )));
        }
        if len == rows {
            return Ok(());
        }
        // The removed rows wrote `raw[row % compress]`: without a
        // snapshot taken at `rows` rows, the current block would be pooled with
        // the key of a removed row. An empty current block reads none.
        let restore = !rows.is_multiple_of(self.indexer_dims.compress);
        if restore && self.mtp_raw_rows != Some(rows) {
            return Err(InferError::Config(format!(
                "MTP truncation to {rows} rows without a raw-key snapshot"
            )));
        }
        full.0.truncate(rows)?;
        #[cfg(test)]
        let restore = restore && !self.skip_mtp_raw_restore;
        if !restore {
            return Ok(());
        }
        let words = (mtp.raw_snapshot.length() / 4) as usize;
        let (snapshot, raw) = (mtp.raw_snapshot.clone(), full.1.raw.clone());
        // Length already reduced: a missed restore would leave removed raw
        // keys under a seemingly valid history.
        #[cfg(test)]
        let restored = if self.fail_mtp_raw_restore {
            Err(InferError::Metal(
                "MTP raw-key restore failure (injected)".to_string(),
            ))
        } else {
            self.copy_f32_traced(
                &snapshot,
                &raw,
                words,
                self.trace.decode("MTP commit restore"),
            )
        };
        #[cfg(not(test))]
        let restored = self.copy_f32_traced(
            &snapshot,
            &raw,
            words,
            self.trace.decode("MTP commit restore"),
        );
        if restored.is_err() {
            self.poisoned = true;
        }
        restored
    }

    /// Snapshot of the MTP indexer's raw-key ring at the current
    /// rows: the chained drafts that follow write into this ring,
    /// and [`Self::mtp_truncate`] restores it when returning to these rows.
    ///
    /// # Errors
    ///
    /// Returns an error on an invalidated session, if a verification is
    /// pending, without an MTP head, or on a Metal copy (which invalidates the session).
    pub(crate) fn mtp_snapshot_raw(&mut self) -> Result<()> {
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        self.mtp_raw_rows = None;
        let (Some(mtp), Some(LayerState::Full(full))) = (&self.mtp, self.states.last()) else {
            return Err(InferError::Config(
                "Flash-Next: MTP head missing".to_string(),
            ));
        };
        let len = (mtp.raw_snapshot.length() / 4) as usize;
        let rows = full.0.len();
        // A failed copy is a GPU matter: session invalidated, as elsewhere.
        if let Err(error) = self.copy_f32_traced(
            &full.1.raw,
            &mtp.raw_snapshot,
            len,
            self.trace.decode("MTP draft snapshot"),
        ) {
            self.poisoned = true;
            return Err(error);
        }
        self.mtp_raw_rows = Some(rows);
        Ok(())
    }

    /// Output residual of the last MTP step, resident (input of the next draft).
    pub(crate) fn mtp_hidden_buffer(&self) -> Option<&Buffer> {
        self.mtp.as_ref().map(|m| &m.out)
    }

    /// Oracles: offsets of the queries only, attention and indexer.
    #[cfg(test)]
    pub(crate) fn set_query_offsets(&mut self, attention: usize, indexer: usize) {
        self.qsa_dims.query_offset = attention;
        self.qsa_dims.index_query_offset = indexer;
    }

    /// Rows of the MTP history (KV length of the head); `None` without a head.
    pub(crate) fn mtp_rows(&self) -> Option<usize> {
        self.mtp.as_ref()?;
        match self.states.last() {
            Some(LayerState::Full(full)) => Some(full.0.len()),
            _ => None,
        }
    }

    /// MTP step on the pair `(h, token)`: `h` is a trunk hc residual before
    /// the final mixer (or the output of a previous MTP step), `token` the next
    /// token. Appends row `rows` to the head's history (RoPE position
    /// and indexer blocks as row indices) and returns the draft.
    ///
    /// # Errors
    ///
    /// Returns an error without an MTP head, on an invalid shape or token, capacity
    /// reached, or on Metal encoding and execution (session invalidated in this
    /// last case, like [`Self::step`]).
    pub(crate) fn mtp_step(
        &mut self,
        h: MtpInput<'_>,
        token: usize,
        logits: bool,
        hidden: bool,
    ) -> Result<MtpOutput> {
        self.mtp_step_with(h, token, logits, hidden, MtpSource::History)
            .map(|(output, _)| output)
    }

    /// The mask oracle reads full logits. Only ordinary speculative predictions
    /// may return a local index, which must be mapped before chaining.
    pub(super) fn mtp_draft(
        &mut self,
        h: MtpInput<'_>,
        token: usize,
        logits: bool,
        prepare_verify: bool,
    ) -> Result<(MtpOutput, Option<VerifyAhead>)> {
        self.mtp_step_with(h, token, logits, false, MtpSource::Draft { prepare_verify })
    }

    fn mtp_step_with(
        &mut self,
        h: MtpInput<'_>,
        token: usize,
        logits: bool,
        hidden: bool,
        source: MtpSource,
    ) -> Result<(MtpOutput, Option<VerifyAhead>)> {
        if self.observing() {
            self.mtp_step_with_observer::<Active>(h, token, logits, hidden, source)
        } else {
            self.mtp_step_with_observer::<()>(h, token, logits, hidden, source)
        }
    }

    fn mtp_step_with_observer<O: Observer>(
        &mut self,
        h: MtpInput<'_>,
        token: usize,
        logits: bool,
        hidden: bool,
        source: MtpSource,
    ) -> Result<(MtpOutput, Option<VerifyAhead>)> {
        let _observation = O::observe(|| self.trace.observe());
        self.refuse_poisoned()?;
        self.refuse_pending()?;
        let c = &self.ckpt.config;
        let width = self.hc_dims.width();
        let rows = self
            .mtp_rows()
            .ok_or_else(|| InferError::Config("Flash-Next: MTP head missing".to_string()))?;
        let len = match h {
            MtpInput::Host(h) => h.len(),
            MtpInput::Resident(buffer) => (buffer.length() / 4) as usize,
        };
        if len != width || token >= c.vocab {
            return Err(InferError::Shape(format!(
                "MTP: h of {len} values (width {width}), token {token} (vocabulary {})",
                c.vocab
            )));
        }
        if rows >= self.capacity {
            return Err(InferError::Config(format!(
                "Flash-Next MTP: capacity of {} rows reached",
                self.capacity
            )));
        }
        // Prompt replay also predicts a token, but uses the full head and legacy MoE.
        let draft = matches!(source, MtpSource::Draft { .. });
        let reduced = draft && !logits && self.draft_head.is_some();
        let trace = O::observe(|| match source {
            MtpSource::History => self.trace.prefill("prefill MTP replay"),
            MtpSource::Draft { .. } => self.trace.decode("MTP draft"),
        });
        let staging = O::observe(|| trace.start());
        let row = self.ckpt.affine_rows(
            &Qwen4ExpCheckpoint::trunk("embed_tokens"),
            None,
            token..token + 1,
        )?;
        let buffers = self
            .mtp
            .as_ref()
            .ok_or_else(|| InferError::Config("Flash-Next: MTP head missing".to_string()))?;
        write_step_buffer::<O, _>(&buffers.embed, row.data())?;
        O::observe(|| trace.finish("staging", staging));
        let encoding = O::observe(|| trace.start());
        let decode_started =
            (O::ENABLED && draft && self.decode_trace).then(std::time::Instant::now);
        let queue = self.queue.clone();
        let command_buffer = queue.new_command_buffer();
        #[cfg(all(test, feature = "devtools"))]
        let mut profile = self.draft_profile.take();
        let dispatch = crate::metal_backend::Passes::new(command_buffer);
        #[cfg(all(test, feature = "devtools"))]
        let mut encoders = match profile.as_mut() {
            Some(p) => {
                p.begin_step();
                Encoders::<O>::profiled(command_buffer, p)
            }
            None => Encoders::<O>::for_step(command_buffer, trace, &mut self.sections, &dispatch),
        };
        #[cfg(not(all(test, feature = "devtools")))]
        let mut encoders =
            Encoders::<O>::for_step(command_buffer, trace, &mut self.sections, &dispatch);
        encoders.layer(c.layer_kinds.len());
        let encoded = match h {
            MtpInput::Host(h) => write_step_buffer::<O, _>(&buffers.h[0], h),
            MtpInput::Resident(source) => encoders.at(Brick::Hc).and_then(|encoder| {
                self.executor.encode_copy_with_offsets(
                    encoder,
                    source,
                    0,
                    &buffers.h[0],
                    0,
                    width,
                )?;
                crate::metal_backend::post_dispatch_barrier(&encoder);
                Ok(())
            }),
        }
        .and_then(|()| {
            self.encode_mtp(
                &mut encoders,
                rows,
                MtpWork::Predict {
                    logits,
                    reduced,
                    draft,
                },
            )
        });
        let encoded = encoded.and(encoders.end_step(&mut self.sections));
        if let Err(error) = encoded {
            #[cfg(all(test, feature = "devtools"))]
            if let Some(mut p) = profile {
                p.abort_step();
                self.draft_profile = Some(p);
            }
            // Nothing is submitted: only the KV length advanced.
            if let Some(LayerState::Full(full)) = self.states.last_mut() {
                if full.0.truncate(rows).is_err() {
                    self.poisoned = true;
                }
            }
            return Err(error);
        }
        #[cfg(all(test, feature = "devtools"))]
        {
            self.draft_profile = profile;
        }
        O::observe(|| trace.finish("encode", encoding));
        let submitted = if matches!(
            source,
            MtpSource::Draft {
                prepare_verify: true
            }
        ) && self.can_record_ahead()
            && self.batched_verify()
        {
            self.submit_draft_ahead::<O>(command_buffer, decode_started, trace)
        } else if let Some(started) = decode_started {
            let encode = started.elapsed();
            trace.blocking_wait(command_buffer).map(|wait| {
                ahead::trace("draft", self.position, false, encode, wait);
                None
            })
        } else {
            O::submit(command_buffer, trace).map(|()| None)
        };
        let prepared = submitted.inspect_err(|_| {
            #[cfg(all(test, feature = "devtools"))]
            if let Some(p) = &mut self.draft_profile {
                p.abort_step();
            }
            self.poisoned = true;
        })?;
        O::observe(|| trace.emit_sections(command_buffer, self.sections.as_deref()));
        // The step is committed (row `rows` appended): a failed read-back
        // reports it explicitly, so that no resume replays the pair.
        let engaged = |error: InferError| {
            InferError::Metal(format!(
                "MTP step committed (row {rows} appended), read-back failed: {error}"
            ))
        };
        #[cfg(all(test, feature = "devtools"))]
        if let Some(p) = &mut self.draft_profile {
            p.end_step(command_buffer)
                .inspect_err(|_| p.abort_step())
                .map_err(engaged)?;
        }
        let mut output = self
            .mtp_post_commit::<O>(rows, logits, hidden)
            .map_err(engaged)?;
        if let Some(head) = self.draft_head.as_ref().filter(|_| reduced) {
            output.argmax = head.global(output.argmax).map_err(|error| {
                self.poisoned = true;
                engaged(error)
            })?;
            #[cfg(all(test, feature = "devtools"))]
            {
                output.compact_argmax = true;
            }
        }
        Ok((output, prepared))
    }

    /// Read-backs of a submitted, finished MTP step.
    fn mtp_post_commit<O: Observer>(
        &self,
        rows: usize,
        logits: bool,
        hidden: bool,
    ) -> Result<MtpOutput> {
        // `rows` is only used for oracle captures.
        #[cfg(not(test))]
        let _ = rows;
        let width = self.hc_dims.width();
        let argmax = read_step_buffer::<O, u32>(&self.index, 1)?
            .first()
            .copied()
            .ok_or_else(|| InferError::Metal("argmax MTP absent".to_string()))?;
        let c = &self.ckpt.config;
        #[cfg(test)]
        let slot = c.layer_kinds.len();
        Ok(MtpOutput {
            argmax,
            #[cfg(all(test, feature = "devtools"))]
            compact_argmax: false,
            logits: logits
                .then(|| read_step_buffer::<O, f32>(&self.logits, c.vocab))
                .transpose()?,
            hidden: match (hidden, &self.mtp) {
                (true, Some(m)) => Some(read_step_buffer::<O, f32>(&m.out, width)?),
                _ => None,
            },
            #[cfg(test)]
            input: read_step_buffer::<O, f32>(&self.mtp_input_capture, width)?,
            #[cfg(test)]
            qsa: {
                let complete = (rows + 1) / self.indexer_dims.compress;
                let keep = self.indexer_dims.keep;
                if complete > keep {
                    let stride = self.capacity / self.indexer_dims.compress + 1;
                    let selection =
                        read_step_buffer::<O, u32>(&self.selection_capture, (slot + 1) * keep)?;
                    let scores =
                        read_step_buffer::<O, f32>(&self.score_capture, (slot + 1) * stride)?;
                    Some((
                        selection[slot * keep..(slot + 1) * keep].to_vec(),
                        scores[slot * stride..slot * stride + complete].to_vec(),
                    ))
                } else {
                    None
                }
            },
            #[cfg(test)]
            routing: Some(
                read_step_buffer::<O, u32>(&self.routing_capture, (slot + 1) * c.top_k)?
                    [slot * c.top_k..(slot + 1) * c.top_k]
                    .to_vec(),
            ),
        })
    }

    /// Encodes the per-stream FC input and advances MTP history at row `rows`.
    /// Only residuals and predictions require the rest of the layer.
    fn encode_mtp<O: Observer>(
        &mut self,
        encoders: &mut Encoders<'_, O>,
        rows: usize,
        work: MtpWork,
    ) -> Result<()> {
        let c = &self.ckpt.config;
        let width = self.hc_dims.width();
        let missing = || InferError::Config("Flash-Next: MTP head missing".to_string());
        let weights = self.weights.mtp.as_ref().ok_or_else(missing)?;
        let buffers = self.mtp.as_ref().ok_or_else(missing)?;
        let state = self.states.last_mut().ok_or_else(missing)?;
        let encoder = encoders.at(Brick::Hc)?;
        // Norms: `e` as one group of `hidden`, `h` stream by stream.
        encode_rms_norm_1p(
            &self.kernels,
            encoder,
            &buffers.embed,
            &weights.norm_embedding,
            &buffers.e_normed,
            HcDims {
                hc: 1,
                ..self.hc_dims
            },
        )?;
        encode_rms_norm_1p(
            &self.kernels,
            encoder,
            &buffers.h[0],
            &weights.norm_hidden,
            &buffers.h_normed,
            self.hc_dims,
        )?;
        crate::metal_backend::post_dispatch_barrier(&encoder);
        self.executor.encode_matmul_weight_buffers(
            encoder,
            &buffers.e_normed,
            1,
            c.hidden,
            &weights.fc_embedding,
            &buffers.fe,
            true,
        )?;
        // `fc_hidden` shared by the streams: one row of `hidden` per stream.
        self.executor.encode_matmul_weight_buffers(
            encoder,
            &buffers.h_normed,
            c.hc_count,
            c.hidden,
            &weights.fc_hidden,
            &buffers.fh,
            true,
        )?;
        crate::metal_backend::post_dispatch_barrier(&encoder);
        super::hc::encode_mtp_add_streams(
            &self.kernels,
            encoder,
            self.hc_dims,
            1,
            &buffers.fh,
            &buffers.fe,
            &buffers.h[1],
        )?;
        if matches!(work, MtpWork::SeedState) {
            #[cfg(test)]
            {
                self.mtp_seed_state_rows += 1;
            }
            // The next pair overwrites h[0] with its own trunk residual.
            // No combine consumes the HC injection and no later MTP layer
            // needs this row's branch output.
            let (MixerWeights::Full(qsa), LayerState::Full(full)) = (&weights.layer.mixer, state)
            else {
                return Err(InferError::Config("MTP seed requires a QSA layer".into()));
            };
            encode_hc_mix_rows(
                &self.kernels,
                &self.executor,
                encoder,
                &weights.layer.attn_hc,
                None,
                std::slice::from_ref(&self.hc_scratch),
                self.hc_dims,
                &[&buffers.h[1]],
                &self.x,
                None,
                &mut HcDecode::default(),
                #[cfg(feature = "devtools")]
                None,
            )?;
            let (kv, indexer) = &mut **full;
            return encode_qsa_seed(
                &self.kernels,
                &self.executor,
                encoders.at(Brick::Qsa)?,
                kv,
                qsa,
                &self.qsa_scratch,
                self.qsa_dims,
                indexer,
                &self.indexer_scratch,
                self.indexer_dims,
                rows,
                &self.x,
            );
        }
        #[cfg(test)]
        {
            self.executor.encode_copy_with_offsets(
                encoder,
                &buffers.h[1],
                0,
                &self.mtp_input_capture,
                0,
                width,
            )?;
            crate::metal_backend::post_dispatch_barrier(&encoder);
        }
        let ctx = LayerEncoder {
            kernels: &self.kernels,
            executor: &self.executor,
            arena: &self.arena,
            hc_scratch: &self.hc_scratch,
            hc_dims: self.hc_dims,
            qsa_scratch: &self.qsa_scratch,
            qsa_dims: self.qsa_dims,
            indexer_scratch: &self.indexer_scratch,
            indexer_dims: self.indexer_dims,
            linear_spec: self.linear_spec,
            linear_dims: self.linear_dims,
            x: &self.x,
            branch: &self.branch,
            hidden: c.hidden,
            top_k: c.top_k,
            qwen4_resident_decode: false,
            moe_decode: self.fold_moe && matches!(work, MtpWork::Predict { draft: true, .. }),
            dflash_taps: None,
        };
        let mut cur = 1;
        let mut owned = Vec::new();
        #[cfg(test)]
        let hooks = LayerHooks {
            skip_index_topk: self.skip_index_topk,
            forced_selection: Some(&mut self.mtp_forced_selection),
            forced_routing: Some(&mut self.mtp_forced_routing),
            capture: Some(CaptureSlot {
                slot: c.layer_kinds.len(),
                selection: &self.selection_capture,
                scores: &self.score_capture,
                routing: &self.routing_capture,
                stride: self.capacity / self.indexer_dims.compress + 1,
            }),
        };
        ctx.encode(
            encoders,
            &mut owned,
            &mut self.gathered,
            &weights.layer,
            state,
            &buffers.h,
            &mut cur,
            rows,
            c.layer_kinds.len(),
            &mut HcDecode::default(),
            None,
            #[cfg(test)]
            hooks,
        )?;
        let encoder = encoders.at(Brick::Mixer)?;
        self.executor.encode_copy_with_offsets(
            encoder,
            &buffers.h[cur],
            0,
            &buffers.out,
            0,
            width,
        )?;
        let MtpWork::Predict {
            logits, reduced, ..
        } = work
        else {
            // Protect the exposed residual before a rebuild reuses h.
            crate::metal_backend::post_dispatch_barrier(&encoder);
            return Ok(());
        };
        encode_hc_mix(
            &self.kernels,
            &self.executor,
            encoder,
            &weights.mixer,
            &self.hc_scratch,
            self.hc_dims,
            &buffers.h[cur],
            &self.x,
            &mut HcDecode::default(),
            #[cfg(feature = "devtools")]
            None,
        )?;
        let encoder = encoders.at(Brick::LmHead)?;
        if logits {
            self.executor.encode_matmul_weight_buffers(
                encoder,
                &self.x,
                1,
                c.hidden,
                &self.weights.lm_head,
                &self.logits,
                true,
            )?;
        }
        let head = self
            .draft_head
            .as_ref()
            .filter(|_| reduced)
            .map_or(&self.weights.lm_head, |head| &head.weight);
        self.executor.encode_lm_head_argmax_buffers(
            encoder,
            &mut owned,
            &self.x,
            head,
            &self.index,
            c.hidden,
        )?;
        Ok(())
    }

    /// Encodes the layers, the final mixer and the lm_head of the current token.
    fn encode_token<O: Observer>(
        &mut self,
        encoders: &mut Encoders<'_, O>,
        logits: bool,
        layers: bool,
        head: bool,
        io: &TokenIo,
        qwen4_resident_decode: bool,
    ) -> Result<()> {
        let c = &self.ckpt.config;
        let mut owned = Vec::new();
        let width = self.hc_dims.width();
        let mut cur = 0_usize;
        #[cfg(test)]
        let mut head_phase = HostPhase::new("decode encode", "last trunk");
        let mut decode = HcDecode::new(&self.kernels, qwen4_resident_decode);
        let ctx = LayerEncoder {
            kernels: &self.kernels,
            executor: &self.executor,
            arena: &self.arena,
            hc_scratch: &self.hc_scratch,
            hc_dims: self.hc_dims,
            qsa_scratch: &self.qsa_scratch,
            qsa_dims: self.qsa_dims,
            indexer_scratch: &self.indexer_scratch,
            indexer_dims: self.indexer_dims,
            linear_spec: self.linear_spec,
            linear_dims: self.linear_dims,
            x: &self.x,
            branch: &self.branch,
            hidden: c.hidden,
            top_k: c.top_k,
            qwen4_resident_decode,
            moe_decode: self.fold_moe && qwen4_resident_decode,
            dflash_taps: self.dflash_taps.as_ref(),
        };
        for (index, (layer, state)) in self
            .weights
            .layers
            .iter()
            .zip(self.states.iter_mut())
            .enumerate()
        {
            encoders.layer(index);
            if index == c.ple_layer {
                let encoder = step_stage!(encoders, Ple, "lookup/project/gate (merged)");
                encode_ple(
                    &self.kernels,
                    &self.executor,
                    encoder,
                    &self.weights.ple,
                    &mut self.ple_state,
                    &io.ple_bytes,
                    &self.ple_scratch,
                    self.hc_dims,
                    &self.h[cur],
                    &self.h[1 - cur],
                )?;
                cur = 1 - cur;
            }
            #[cfg(test)]
            let hooks = LayerHooks {
                skip_index_topk: self.skip_index_topk,
                forced_selection: self.forced_selection.get_mut(index),
                forced_routing: self.forced_routing.get_mut(index),
                capture: layers.then_some(CaptureSlot {
                    slot: index,
                    selection: &self.selection_capture,
                    scores: &self.score_capture,
                    routing: &self.routing_capture,
                    stride: self.capacity / self.indexer_dims.compress + 1,
                }),
            };
            // PLE rewrites the residual before the next attention mix.
            // The final combine can feed the head mixer directly.
            let next_hc = match self.weights.layers.get(index + 1) {
                Some(_) if index + 1 == c.ple_layer => None,
                Some(next) => Some(&next.attn_hc),
                None => head.then_some(&self.weights.mixer),
            };
            ctx.encode(
                encoders,
                &mut owned,
                &mut self.gathered,
                layer,
                state,
                &self.h,
                &mut cur,
                self.position,
                index,
                &mut decode,
                next_hc,
                #[cfg(test)]
                hooks,
            )?;
            let encoder = encoders.at(Brick::Hc)?;
            #[cfg(test)]
            if self
                .fail_encode_after_layer
                .take_if(|after| *after == index)
                .is_some()
            {
                return Err(InferError::Metal(format!(
                    "encoding failure after layer {index} (injected)"
                )));
            }
            if layers {
                self.executor.encode_copy_with_offsets(
                    encoder,
                    &self.h[cur],
                    0,
                    &self.capture,
                    (index * width * std::mem::size_of::<f32>()) as u64,
                    width,
                )?;
            }
        }
        encoders.clear_layer();
        if let Some(residual) = &io.residual {
            #[cfg(test)]
            let source = if self.verify_mutation == Some(VerifyMutation::WrongResidual) {
                1 - cur
            } else {
                cur
            };
            #[cfg(not(test))]
            let source = cur;
            let encoder = encoders.at(Brick::Hc)?;
            self.executor.encode_copy_with_offsets(
                encoder,
                &self.h[source],
                0,
                residual,
                0,
                width,
            )?;
        }
        if !head {
            return Ok(());
        }
        #[cfg(test)]
        head_phase.next("final mixer");
        let encoder = step_stage!(encoders, Mixer, decode.mix_stage());
        {
            #[cfg(feature = "devtools")]
            let mut stages = encoders.stage_hook(Brick::Mixer);
            encode_hc_mix(
                &self.kernels,
                &self.executor,
                encoder,
                &self.weights.mixer,
                &self.hc_scratch,
                self.hc_dims,
                &self.h[cur],
                &self.x,
                &mut decode,
                #[cfg(feature = "devtools")]
                stages.as_mut().map(|hook| hook as &mut _),
            )?;
        }
        #[cfg(test)]
        head_phase.next("lm_head and argmax");
        let encoder = step_stage!(encoders, LmHead, "projection (may fuse partial argmax)");
        if logits {
            self.executor.encode_matmul_weight_buffers(
                encoder,
                &self.x,
                1,
                c.hidden,
                &self.weights.lm_head,
                &self.logits,
                true,
            )?;
        }
        #[cfg(feature = "devtools")]
        let mut stages = encoders.head_hook();
        self.executor.encode_lm_head_argmax_buffers_staged(
            encoder,
            &mut owned,
            &self.x,
            &self.weights.lm_head,
            &io.index,
            c.hidden,
            #[cfg(feature = "devtools")]
            stages.as_mut().map(|hook| hook as &mut _),
        )?;
        Ok(())
    }
}

/// Inputs and outputs of a trunk step: PLE bytes of the token, argmax and, for
/// a verification row, the copy of the hc residual before the final mixer. The
/// rows of one verification each have their own slots. Recording binds
/// them early. Host writes finish before commit and resume only after wait.
struct TokenIo {
    ple_bytes: Buffer,
    index: Buffer,
    residual: Option<Buffer>,
}

/// Encoding resources shared by the layers, trunk and MTP: kernels,
/// scratch and dimensions. Layers are encoded one after another in a
/// single command order; the scratch is never shared by two layers
/// in flight.
struct LayerEncoder<'s> {
    kernels: &'s FlashNextKernels,
    executor: &'s MetalExecutor,
    arena: &'s DecodeResidentState,
    hc_scratch: &'s HcScratch,
    hc_dims: HcDims,
    qsa_scratch: &'s QsaScratch,
    qsa_dims: QsaDecodeDims,
    indexer_scratch: &'s IndexerScratch,
    indexer_dims: IndexerDims,
    linear_spec: LinearAttentionStepSpec,
    linear_dims: LinearAttnResidentDims,
    x: &'s Buffer,
    branch: &'s Buffer,
    hidden: usize,
    top_k: usize,
    qwen4_resident_decode: bool,
    // NOTE: Draft predictions may fold the MoE. Replay and MTP seed rows retain their path.
    moe_decode: bool,
    dflash_taps: Option<&'s DFlashTapCapture>,
}

/// Capture slot of a layer in the oracle buffers.
#[cfg(test)]
struct CaptureSlot<'s> {
    slot: usize,
    selection: &'s Buffer,
    scores: &'s Buffer,
    routing: &'s Buffer,
    /// Stride of the scores per slot (`capacity / compress + 1`).
    stride: usize,
}

/// Oracles of a layer: impositions (consumed at the same points as before
/// the refactoring: selection in the QSA branch, experts just before the
/// MoE) and captures.
#[cfg(test)]
struct LayerHooks<'s> {
    skip_index_topk: bool,
    forced_selection: Option<&'s mut Option<Vec<u32>>>,
    forced_routing: Option<&'s mut Option<Vec<u32>>>,
    capture: Option<CaptureSlot<'s>>,
}

impl LayerEncoder<'_> {
    /// Encodes a layer (attention hc, DeltaNet or QSA, MLP hc, MoE) at
    /// `position`: input `h[cur]`, intermediate `h[1 − cur]`, output back
    /// into `h[cur]` after the two combines (`cur` unchanged overall).
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: explicit state, compact KV, residuals and oracles"
    )]
    fn encode<'weights, O: Observer>(
        &self,
        encoders: &mut Encoders<'_, O>,
        owned: &mut Vec<Buffer>,
        gathered: &mut FullAttentionMetalState,
        layer: &'weights LayerWeights,
        state: &mut LayerState,
        h: &[Buffer; 2],
        cur: &mut usize,
        position: usize,
        index: usize,
        decode: &mut HcDecode<'weights>,
        next_hc: Option<&'weights HcWeights>,
        #[cfg(test)] hooks: LayerHooks<'_>,
    ) -> Result<()> {
        #[cfg(test)]
        let LayerHooks {
            skip_index_topk,
            forced_selection,
            forced_routing,
            capture,
        } = hooks;
        let encoder = step_stage!(encoders, Hc, decode.mix_stage());
        {
            #[cfg(feature = "devtools")]
            let mut stages = encoders.stage_hook(Brick::Hc);
            encode_hc_mix(
                self.kernels,
                self.executor,
                encoder,
                &layer.attn_hc,
                self.hc_scratch,
                self.hc_dims,
                &h[*cur],
                self.x,
                decode,
                #[cfg(feature = "devtools")]
                stages.as_mut().map(|hook| hook as &mut _),
            )?;
        }
        if let Some(taps) = self.dflash_taps {
            if let Some(slot) = taps.layers.iter().position(|&layer| layer == index) {
                let encoder = encoders.at(Brick::Hc)?;
                self.executor.encode_copy_with_offsets(
                    encoder,
                    self.x,
                    0,
                    &taps.buffer,
                    (slot * self.hidden * std::mem::size_of::<f32>()) as u64,
                    self.hidden,
                )?;
            }
        }
        match (&layer.mixer, state) {
            (MixerWeights::Linear(w), LayerState::Linear(state)) => {
                let encoder = step_stage!(encoders, DeltaNet, "recurrent decode (merged)");
                self.executor.encode_linear_attn_resident_dense_buffers(
                    encoder,
                    self.x,
                    None,
                    self.branch,
                    w,
                    state,
                    self.linear_spec,
                    self.linear_dims,
                )?;
            }
            (MixerWeights::Full(w), LayerState::Full(full)) => {
                let encoder = step_stage!(encoders, Qsa, "decode attention/indexing (merged)");
                let (kv, indexer_state) = &mut **full;
                let indexer = w.indexer.as_ref().ok_or_else(|| {
                    InferError::Config(format!("layer {index}: QSA indexer missing"))
                })?;
                encode_qsa(
                    self.arena,
                    self.kernels,
                    self.executor,
                    encoder,
                    kv,
                    w,
                    self.qsa_scratch,
                    self.qsa_dims,
                    Some(QsaSparse {
                        weights: indexer,
                        state: indexer_state,
                        scratch: self.indexer_scratch,
                        gathered,
                        dims: self.indexer_dims,
                        allow_indexed: self.qwen4_resident_decode,
                        #[cfg(test)]
                        skip_index_topk,
                        #[cfg(test)]
                        forced: forced_selection.and_then(Option::take),
                    }),
                    position,
                    self.x,
                    self.branch,
                )?;
                #[cfg(test)]
                if let Some(capture) = &capture {
                    let complete = (position + 1) / self.indexer_dims.compress;
                    if complete > self.indexer_dims.keep {
                        let keep = self.indexer_dims.keep;
                        encoder.bind_pipeline(&self.kernels.copy_u32)?;
                        encoder.set_buffer(0, Some(&self.indexer_scratch.selected), 0);
                        encoder.set_buffer(1, Some(capture.selection), 0);
                        super::set_value(&encoder, 2, &[keep as u32, (capture.slot * keep) as u32]);
                        super::dispatch_1d(encoder, keep);
                        self.executor.encode_copy_with_offsets(
                            encoder,
                            &self.indexer_scratch.scores,
                            0,
                            capture.scores,
                            (capture.slot * capture.stride * std::mem::size_of::<f32>()) as u64,
                            complete,
                        )?;
                        crate::metal_backend::post_dispatch_barrier(&encoder);
                    }
                }
            }
            _ => {
                return Err(InferError::Config(format!(
                    "layer {index}: weights and state of different types"
                )))
            }
        }
        let encoder = step_stage!(encoders, Hc, "combine");
        crate::metal_backend::post_dispatch_barrier(&encoder);
        decode.combine(
            self.kernels,
            self.executor,
            encoder,
            self.hc_scratch,
            self.hc_dims,
            &h[*cur],
            self.branch,
            &h[1 - *cur],
            Some(&layer.mlp_hc),
        )?;
        *cur = 1 - *cur;
        let encoder = step_stage!(encoders, Hc, decode.mix_stage());
        {
            #[cfg(feature = "devtools")]
            let mut stages = encoders.stage_hook(Brick::Hc);
            encode_hc_mix(
                self.kernels,
                self.executor,
                encoder,
                &layer.mlp_hc,
                self.hc_scratch,
                self.hc_dims,
                &h[*cur],
                self.x,
                decode,
                #[cfg(feature = "devtools")]
                stages.as_mut().map(|hook| hook as &mut _),
            )?;
        }
        #[cfg(test)]
        if let Some(experts) = forced_routing.and_then(Option::take) {
            crate::metal_backend::force_next_topk(experts);
        }
        let encoder = step_stage!(
            encoders,
            Moe,
            if self.moe_decode {
                "router"
            } else {
                "router/top-k"
            }
        );
        {
            let mut stages = encoders.moe_hook();
            if self.moe_decode {
                crate::metal_backend::ops::moe::decode::Decode {
                    input: self.x,
                    output: self.branch,
                    weights: &layer.moe,
                    hidden: self.hidden,
                    top_k: self.top_k,
                    residual: None,
                }
                .encode(
                    self.executor,
                    encoder,
                    owned,
                    self.qwen4_resident_decode,
                    None,
                    stages.as_mut().map(|hook| hook as &mut _),
                )?;
            } else {
                self.executor.encode_moe_shared_buffers_staged(
                    encoder,
                    owned,
                    self.x,
                    None,
                    self.branch,
                    self.hidden,
                    &layer.moe,
                    self.top_k,
                    self.qwen4_resident_decode,
                    stages.as_mut().map(|hook| hook as &mut _),
                )?;
            }
        }
        #[cfg(test)]
        let encoder = encoders.at(Brick::Moe)?;
        #[cfg(test)]
        if crate::metal_backend::forced_topk_pending() {
            return Err(InferError::Metal(format!(
                "layer {index}: forced routing not consumed by the MoE"
            )));
        }
        #[cfg(test)]
        if let Some(capture) = &capture {
            let indices = crate::metal_backend::take_last_topk_indices().ok_or_else(|| {
                InferError::Metal(format!("layer {index}: GPU routing not captured"))
            })?;
            encoder.bind_pipeline(&self.kernels.copy_u32)?;
            encoder.set_buffer(0, Some(&indices), 0);
            encoder.set_buffer(1, Some(capture.routing), 0);
            super::set_value(
                &encoder,
                2,
                &[self.top_k as u32, (capture.slot * self.top_k) as u32],
            );
            super::dispatch_1d(encoder, self.top_k);
            crate::metal_backend::post_dispatch_barrier(&encoder);
        }
        let encoder = step_stage!(encoders, Hc, "combine");
        crate::metal_backend::post_dispatch_barrier(&encoder);
        decode.combine(
            self.kernels,
            self.executor,
            encoder,
            self.hc_scratch,
            self.hc_dims,
            &h[*cur],
            self.branch,
            &h[1 - *cur],
            next_hc,
        )?;
        *cur = 1 - *cur;
        Ok(())
    }
}
