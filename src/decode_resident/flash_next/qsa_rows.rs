//! Causal QSA core of a prefill chunk as row batches.
//!
//! The per-row path ([`super::attention::encode_qsa_core`]) runs about fifteen
//! small dispatches per token, each behind a barrier. Here each step runs
//! once for all the rows of the chunk, through row twins of the decode
//! kernels (same arithmetic, pointers offset by the row): q/gate split,
//! norm + RoPE, K/V append, pooling of the blocks completed inside the chunk,
//! index queries, block scores and top-k. Sparse d128 prefill tiles four
//! queries by four blocks, or eight with `SARAGOSSA_QWEN4_QSA_SCORE_TILE=4x8`.
//! `SARAGOSSA_QWEN4_QSA_BATCH=0` restores row scores for either tile.
//! Dense rows keep every complete block and use the Steel f32 prefill
//! kernel by default (not bit-exact).
//! `SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0` disables it and restores the row
//! attention of the MTP verify (`encode_attention_decode_rows_chunked`).
//! Eligible sparse FAST rows use one-pass BF16 tensor attention by default.
//! `SARAGOSSA_QWEN4_QSA_ONEPASS=0` restores indexed split-K, also used
//! outside FAST and on unsupported GPUs. Both use the same f32 cache and
//! top-k selection. One-pass can mirror that cache with
//! `SARAGOSSA_QWEN4_QSA_BF16_KV`, on by default, to amortize the bf16 casts
//! across queries.

use crate::metal_backend::observer::{DispatchEncoder, StageEncoder};
#[cfg(feature = "devtools")]
use crate::metal_backend::{at_encoder_stage, EncoderStageHook};

use metal::{Buffer, BufferRef, ComputeCommandEncoderRef, MTLSize};

use super::super::utils::{
    flash_sdpa_enabled, sdpa_2pass_blocks, sdpa_2pass_enabled, sdpa_2pass_min_len,
};
use super::attention::{IndexerDims, IndexerState, IndexerWeights, QsaDecodeDims, QsaLayerWeights};
use super::kernels::FlashNextKernels;
use super::session::is_row_prefill;
use super::set_value;
use crate::decode_resident::{DecodeResidentState, FullAttentionMetalState};
use crate::metal_backend::{post_dispatch_barrier, MetalExecutor, PrefillAttentionSpec};
use crate::runtime_flags::QsaScoreTile;
use crate::{InferError, Result};

mod mirror;
pub(super) use mirror::{KvMirror, MirrorPlan};

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "devtools"))]
pub(super) fn take_onepass_rows() -> usize {
    tests::ONEPASS_ROWS.replace(0)
}

/// Indexed twin of `attention_decode_2pass_1_d256_f32` (decode arena), in the
/// form of the row twin of `rows.rs`: threadgroup (32, gqa) per (kv_head,
/// split-K block, row). Row `row` sees `visible = dims.z + row` tokens; its
/// position `i < keep·c` reads the token `selected[row·keep + i/c]·c + i%c`,
/// then the tail `[complete·c, visible)`, which is the order of the gathered
/// copy. Partials at `slot = row·q_heads + q_head`, read by the one-row pass 2.
pub(super) const ATTENTION_INDEXED_SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

kernel void flash_next_attention_2pass_1_indexed_d256_f32(
    device const float* q [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint4& dims [[buffer(6)]],
    device const uint* selected [[buffer(7)]],
    constant uint2& sel [[buffer(8)]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]
) {
    constexpr uint BD = 32u;
    constexpr uint D = 256u;
    constexpr uint QK = D / BD;
    const uint q_heads = dims.x;
    const uint kv_heads = dims.y;
    const uint blocks = dims.w;
    const uint gqa = q_heads / kv_heads;
    const uint kv_head = tid.x;
    const uint block_idx = tid.y;
    const uint row = tid.z;
    const uint q_in_group = tidtg.y;
    const uint keep = sel.x;
    const uint compress = sel.y;
    const uint visible = dims.z + row;
    const uint complete = visible / compress;
    const uint picked = keep * compress;
    const uint len = picked + (visible - complete * compress);
    const device uint* chosen = selected + row * keep;
    const uint q_head = kv_head * gqa + q_in_group;
    if (q_head >= q_heads || block_idx >= blocks) { return; }
    const uint slot = row * q_heads + q_head;
    const uint kv_dim = kv_heads * D;
    const float scale = rsqrt(float(D));

    float ql[QK];
    {
        const device float* q_ = q + slot * D + simd_lid * QK;
        for (uint j = 0u; j < QK; ++j) { ql[j] = scale * q_[j]; }
    }

    float o[QK];
    for (uint j = 0u; j < QK; ++j) { o[j] = 0.0f; }
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint i = block_idx; i < len; i += blocks) {
        const uint token = i < picked
            ? chosen[i / compress] * compress + i % compress
            : complete * compress + (i - picked);
        const device float* k_ = keys + token * kv_dim + kv_head * D + simd_lid * QK;
        const device float* v_ = values + token * kv_dim + kv_head * D + simd_lid * QK;
        float score = 0.0f;
        for (uint j = 0u; j < QK; ++j) { score += ql[j] * k_[j]; }
        score = simd_sum(score);
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;
        for (uint j = 0u; j < QK; ++j) { o[j] = o[j] * factor + exp_score * v_[j]; }
    }

    if (simd_lid == 0u) {
        sums[slot * blocks + block_idx] = sum_exp;
        maxs[slot * blocks + block_idx] = max_score;
    }
    device float* out_ = partials + (slot * blocks + block_idx) * D + simd_lid * QK;
    for (uint j = 0u; j < QK; ++j) { out_[j] = o[j]; }
}
"#;

/// Same split-K arithmetic with eight selected K/V rows shared by the GQA heads.
pub(super) const ATTENTION_INDEXED_STAGED_SOURCE: &str = include_str!("qsa_stage.metal");

/// Sparse rows per indexed attention dispatch: bounds the split-K partials.
const ATTENTION_ROWS: usize = 64;

/// Row buffers of the batched QSA core, beside the projections of
/// `RowBuffers::qsa`.
pub(super) struct QsaRowsScratch {
    q_raw: Buffer,
    gate: Buffer,
    q_roped: Buffer,
    k_roped: Buffer,
    ctx: Buffer,
    /// Index queries `[rows, heads·d]`, block scores `[rows, capacity / c]`
    /// and the selection `[rows, keep]`.
    index_q: Buffer,
    scores: Buffer,
    selected: Buffer,
    /// Split-K partials of [`ATTENTION_ROWS`] rows.
    partials: Buffer,
    sums: Buffer,
    maxs: Buffer,
    /// Row stride of `scores` (blocks of the capacity).
    score_stride: usize,
    /// Split-K blocks the partials hold per slot.
    max_blocks: usize,
}

impl QsaRowsScratch {
    pub(super) fn allocated_bytes(&self) -> u64 {
        [
            &self.q_raw,
            &self.gate,
            &self.q_roped,
            &self.k_roped,
            &self.ctx,
            &self.index_q,
            &self.scores,
            &self.selected,
            &self.partials,
            &self.sums,
            &self.maxs,
        ]
        .iter()
        .map(|b| b.length())
        .sum()
    }

    /// f32 lengths of the buffers, in field order (shared with [`Self::bytes`]).
    fn lengths(rows: usize, dims: QsaDecodeDims, idx: IndexerDims, capacity: usize) -> [usize; 11] {
        let q_dim = dims.heads * dims.head_dim;
        let kv_dim = dims.kv_heads * dims.head_dim;
        let score_stride = capacity / idx.compress;
        let max_blocks = sdpa_2pass_blocks(idx.keep * idx.compress + idx.compress - 1);
        let slots = ATTENTION_ROWS.min(rows) * dims.heads * max_blocks;
        [
            rows * q_dim,
            rows * q_dim,
            rows * q_dim,
            rows * kv_dim,
            rows * q_dim,
            rows * idx.heads * idx.head_dim,
            rows * score_stride.max(1),
            rows * idx.keep,
            slots * dims.head_dim,
            slots,
            slots,
        ]
    }

    /// Bytes [`Self::new`] allocates.
    pub(super) fn bytes(
        rows: usize,
        dims: QsaDecodeDims,
        idx: IndexerDims,
        capacity: usize,
    ) -> u64 {
        let floats: usize = Self::lengths(rows, dims, idx, capacity).iter().sum();
        (floats * std::mem::size_of::<f32>()) as u64
    }

    pub(super) fn new(
        alloc: impl Fn(usize) -> Buffer,
        rows: usize,
        dims: QsaDecodeDims,
        idx: IndexerDims,
        capacity: usize,
    ) -> Self {
        let [q_raw, gate, q_roped, k_roped, ctx, index_q, scores, selected, partials, sums, maxs] =
            Self::lengths(rows, dims, idx, capacity).map(&alloc);
        Self {
            q_raw,
            gate,
            q_roped,
            k_roped,
            ctx,
            index_q,
            scores,
            selected,
            partials,
            sums,
            maxs,
            score_stride: capacity / idx.compress,
            max_blocks: sdpa_2pass_blocks(idx.keep * idx.compress + idx.compress - 1),
        }
    }
}

/// One QSA layer of a chunk: kernels, cache and weights.
pub(super) struct QsaRowsLayer<'a> {
    pub(super) arena: &'a DecodeResidentState,
    pub(super) kernels: &'a FlashNextKernels,
    pub(super) executor: &'a MetalExecutor,
    pub(super) kv: &'a mut FullAttentionMetalState,
    pub(super) weights: &'a QsaLayerWeights,
    pub(super) indexer: &'a IndexerWeights,
    pub(super) state: &'a IndexerState,
    pub(super) dims: QsaDecodeDims,
    pub(super) idx: IndexerDims,
    pub(super) is_verify: bool,
}

/// Sparse rows start at row zero in the index buffers, even when the chunk
/// begins with dense rows. Only the complete blocks of each row are valid.
pub(super) struct IndexRows {
    pub(super) idx: IndexerDims,
    pub(super) first_visible: usize,
    pub(super) rows: usize,
    pub(super) stride: usize,
}

impl IndexRows {
    pub(super) fn supports_batch(&self, is_verify: bool) -> bool {
        !is_verify && self.rows > 1 && self.idx.head_dim == 128
    }

    pub(super) fn score_grid(&self, tile: Option<QsaScoreTile>) -> Result<(usize, usize)> {
        let max_complete = (self.first_visible + self.rows - 1) / self.idx.compress;
        if max_complete > self.stride {
            return Err(InferError::Dimension(format!(
                "QSA rows: {max_complete} blocks beyond the {} of the capacity",
                self.stride
            )));
        }
        // Eight SIMD groups advance along the block axis only.
        let (rows, blocks) = match tile {
            None => (1, 1),
            Some(QsaScoreTile::Simd4x4) => (4, 4),
            Some(QsaScoreTile::Simd4x8) => (4, 8),
        };
        Ok((max_complete.div_ceil(8 * blocks), self.rows.div_ceil(rows)))
    }

    pub(super) fn encode_scores(
        &self,
        kernels: &FlashNextKernels,
        encoder: impl DispatchEncoder,
        [queries, pooled, scores]: [&BufferRef; 3],
        is_verify: bool,
    ) -> Result<()> {
        let idx = self.idx;
        let batch = kernels
            .index_scores_batch
            .as_ref()
            .filter(|_| self.supports_batch(is_verify));
        let (x, y) = self.score_grid(batch.map(|(tile, _)| *tile))?;
        if let Some((_, pipeline)) = batch {
            encoder.bind_pipeline(pipeline)?;
            set_value(&encoder, 4, &[self.stride as u32, self.rows as u32]);
        } else {
            encoder.bind_pipeline(&kernels.index_scores_rows)?;
            set_value(&encoder, 4, &(self.stride as u32));
        }
        encoder.set_buffer(0, Some(queries), 0);
        encoder.set_buffer(1, Some(pooled), 0);
        encoder.set_buffer(2, Some(scores), 0);
        set_value(
            &encoder,
            3,
            &[
                idx.heads as u32,
                idx.head_dim as u32,
                self.first_visible as u32,
                idx.compress as u32,
            ],
        );
        encoder.profile_dispatch();
        encoder
            .dispatch_thread_groups(MTLSize::new(x as u64, y as u64, 1), MTLSize::new(256, 1, 1));
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    pub(super) fn encode_topk(
        &self,
        kernels: &FlashNextKernels,
        encoder: impl DispatchEncoder,
        scores: &BufferRef,
        selected: &BufferRef,
    ) -> crate::Result<()> {
        let c = self.idx.compress as u32;
        encoder.choice(crate::chrome_trace::paths::Choice::Rows);
        encoder.bind_pipeline(&kernels.index_topk_rows)?;
        encoder.set_buffer(0, Some(scores), 0);
        encoder.set_buffer(1, Some(selected), 0);
        set_value(
            &encoder,
            2,
            &[self.first_visible as u32, c, c, self.stride as u32],
        );
        set_value(&encoder, 3, &(self.idx.keep as u32));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(self.rows as u64, 1, 1),
            MTLSize::new(1024, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }
}

fn indexed_rows_allowed(is_verify: bool) -> bool {
    !is_verify || crate::runtime_flags::qwen4_qsa_indexed_ar()
}

fn split_k_supported(q_heads: usize, kv_heads: usize, idx: IndexerDims) -> bool {
    sdpa_2pass_enabled()
        && kv_heads > 0
        && q_heads > kv_heads
        && q_heads.is_multiple_of(kv_heads)
        && idx.keep * idx.compress >= sdpa_2pass_min_len()
}

/// Kill switch: `SARAGOSSA_QWEN4_QSA_ROWS=0` keeps the per-row core.
pub(super) fn qsa_rows_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_QWEN4_QSA_ROWS", true))
}

/// Dense rows use the Steel f32 causal prefill kernel by default;
/// `SARAGOSSA_QWEN4_QSA_DENSE_STEEL=0` restores the row attention.
/// It is not bit-identical to the replay because of another f32 summation
/// order, but it passed the K2 v2 tier-1 criterion against the shipped default.
pub(super) fn qsa_dense_steel_enabled() -> bool {
    if let Some(forced) = QSA_DENSE_STEEL_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_QWEN4_QSA_DENSE_STEEL", true))
}

thread_local! {
    // Verification must keep the replay bits without changing concurrent prefills.
    static QSA_DENSE_STEEL_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Runs `run` with dense Steel forced to `enabled` on this thread, restoring
/// the previous value even on unwind so other encodes keep their policy.
pub(super) fn with_qsa_dense_steel<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            QSA_DENSE_STEEL_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(QSA_DENSE_STEEL_OVERRIDE.with(|cell| cell.replace(Some(enabled))));
    run()
}

impl QsaRowsLayer<'_> {
    /// Append independent seed rows without evaluating attention.
    pub(super) fn encode_seed(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        scratch: &QsaRowsScratch,
        x: &BufferRef,
        [k, v, key]: [&BufferRef; 3],
        rows: usize,
    ) -> Result<()> {
        let base = self.kv.len();
        let dims = self.dims;
        let kv_dim = dims.kv_heads * dims.head_dim;
        let d = self.idx.head_dim;
        for (weight, output) in [(&self.weights.k_proj, k), (&self.weights.v_proj, v)] {
            self.executor.encode_affine_qmv_rows(
                encoder,
                x,
                rows,
                dims.hidden,
                weight,
                output,
                0,
            )?;
        }
        let key_offset = self.indexer.encode_seed_key(
            self.executor,
            encoder,
            x,
            [rows, dims.hidden],
            key,
            self.idx,
        )?;
        post_dispatch_barrier(encoder);
        self.norm_rope_rows(
            encoder,
            (k, 0, kv_dim),
            &self.weights.k_norm,
            (&scratch.k_roped, kv_dim),
            dims.kv_heads,
            dims.head_dim,
            base,
            rows,
        )?;
        self.pool_rows(encoder, key, key_offset + d, key_offset, base, rows)?;
        self.kv.encode_append_kv_rows(
            encoder,
            self.arena.rows_kernels()?,
            &scratch.k_roped,
            0,
            kv_dim,
            v,
            0,
            kv_dim,
            rows,
        )
    }

    /// Whether the batched core keeps the per-row bits for rows `[base,
    /// base + rows)`: f32 d256 KV with no window, sinks nor quantization, and
    /// the sparse rows on the split-K path (as the gathered copy picks it).
    pub(super) fn supported(&self, base: usize, rows: usize) -> bool {
        let kv = &*self.kv;
        let (q_heads, kv_heads) = (kv.q_heads(), kv.kv_heads());
        let plain = kv.head_dim() == 256
            && self.dims.head_dim == 256
            && kv.quant().is_none()
            && !kv.has_sinks()
            && kv.len() == kv.stored_len()
            && kv.dense_f32_buffers().is_ok()
            && flash_sdpa_enabled();
        let sparse = base + rows > self.dims.dense_max;
        let two_pass = split_k_supported(q_heads, kv_heads, self.idx);
        // The sparse row kernel already reads indexed KV. Select the existing
        // per-query gather oracle before appending anything when opted out.
        plain && (!sparse || (two_pass && indexed_rows_allowed(self.is_verify)))
    }

    /// Encodes the core of rows `[base, base + rows)`: projections are in
    /// `proj` (`q|gate`, k, v, indexer qk, each `[rows, ...]`), the gated
    /// attention goes to `gated [rows, heads·d]`.
    #[cfg_attr(
        feature = "devtools",
        expect(clippy::too_many_arguments, reason = "optional stage boundary hook")
    )]
    // NOTE: The named lifetime binds the devtools stage hook. Without devtools
    // clippy calls it needless, and only under some feature sets, so `expect`
    // would be unfulfilled elsewhere.
    #[allow(clippy::needless_lifetimes)]
    pub(super) fn encode<'encoder>(
        &mut self,
        encoder: impl StageEncoder<'encoder>,
        scratch: &QsaRowsScratch,
        [q_gate, k, v, qk]: [&BufferRef; 4],
        gated: &BufferRef,
        (base, rows): (usize, usize),
        mirror: Option<&KvMirror>,
        #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        let dims = self.dims;
        let idx = self.idx;
        let q_dim = dims.heads * dims.head_dim;
        let kv_dim = dims.kv_heads * dims.head_dim;
        let qk_stride = (idx.heads + 1) * idx.head_dim;
        let f32_size = std::mem::size_of::<f32>();
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "split/norm/rope")?;
        self.arena.encode_split_q_gate(
            encoder,
            q_gate,
            &scratch.q_raw,
            &scratch.gate,
            rows * dims.heads,
            dims.head_dim,
        )?;
        #[cfg(test)]
        let q_position = base + dims.query_offset;
        #[cfg(not(test))]
        let q_position = base;
        self.norm_rope_rows(
            encoder,
            (&scratch.q_raw, 0, q_dim),
            &self.weights.q_norm,
            (&scratch.q_roped, q_dim),
            dims.heads,
            dims.head_dim,
            q_position,
            rows,
        )?;
        self.norm_rope_rows(
            encoder,
            (k, 0, kv_dim),
            &self.weights.k_norm,
            (&scratch.k_roped, kv_dim),
            dims.kv_heads,
            dims.head_dim,
            base,
            rows,
        )?;
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "index pool")?;
        self.pool_rows(encoder, qk, qk_stride, idx.heads * idx.head_dim, base, rows)?;
        let rows_kernels = self.arena.rows_kernels()?;
        // Dense rows see every complete block: plain causal attention on the
        // KV, appended first so the row attention reads its own length.
        let dense = dims.dense_max.saturating_sub(base).min(rows);
        if dense > 0 {
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, &mut stages, "kv append")?;
            self.kv.encode_append_kv_rows(
                encoder,
                rows_kernels,
                &scratch.k_roped,
                0,
                kv_dim,
                v,
                0,
                kv_dim,
                dense,
            )?;
            #[cfg(feature = "devtools")]
            let encoder =
                at_encoder_stage(encoder, &mut stages, "dense attention (passes merged)")?;
            self.encode_dense_attention(encoder, scratch, base, dense)?;
        }
        let sparse = rows - dense;
        if sparse > 0 {
            let offset = (dense * kv_dim * f32_size) as u64;
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, &mut stages, "kv append")?;
            self.kv.encode_append_kv_rows(
                encoder,
                rows_kernels,
                &scratch.k_roped,
                offset,
                kv_dim,
                v,
                offset,
                kv_dim,
                sparse,
            )?;
            self.select_rows(
                encoder,
                scratch,
                qk,
                qk_stride,
                base + dense,
                dense,
                sparse,
                #[cfg(feature = "devtools")]
                &mut stages,
            )?;
            SparseRows {
                kernels: self.kernels,
                kv: self.kv,
                mirror: mirror.map(|m| (self.executor, m)),
                idx,
                is_verify: self.is_verify,
            }
            .encode(
                encoder,
                scratch,
                base + dense,
                dense,
                sparse,
                #[cfg(feature = "devtools")]
                &mut stages,
            )?;
        }
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "gate")?;
        self.arena
            .encode_attn_gate(encoder, &scratch.ctx, &scratch.gate, gated, rows * q_dim)
    }

    /// Computes causal attention for the first `dense` rows (whose K/V are
    /// already appended) with the Steel f32 prefill kernel by default when in
    /// scope, or the MTP verify row attention when disabled or out of scope.
    fn encode_dense_attention(
        &self,
        encoder: impl DispatchEncoder,
        scratch: &QsaRowsScratch,
        base: usize,
        dense: usize,
    ) -> Result<()> {
        let dims = self.dims;
        let spec = PrefillAttentionSpec {
            seq: dense,
            hidden_dim: dims.heads * dims.head_dim,
            q_heads: dims.heads,
            kv_heads: dims.kv_heads,
            head_dim: dims.head_dim,
            rope_dims: dims.head_dim,
            rope_frequency_dim: dims.head_dim,
            rope_theta: 0.0,
            // Scale 1/sqrt(head_dim), as the row attention.
            attn_scalar: dims.head_dim as f32,
            window: None,
            k_eq_v: false,
            value_norm: false,
            eps: 0.0,
        };
        // `Ok(false)` (Steel f32 pipeline missing, shape or length out of its
        // scope) encodes nothing: the row attention below takes over.
        if qsa_dense_steel_enabled() {
            let (keys, values) = self.kv.dense_f32_buffers()?;
            if self.executor.encode_steel_causal_attention_prefill(
                encoder,
                &scratch.q_roped,
                keys,
                values,
                &scratch.ctx,
                spec,
                base + dense,
                self.kv.capacity(),
                None,
                false,
            )? {
                encoder.choice(crate::chrome_trace::paths::Choice::Steel);
                return Ok(());
            }
        }
        encoder.choice(crate::chrome_trace::paths::Choice::DenseRows);
        self.kv.encode_attention_decode_rows_chunked(
            encoder,
            self.arena.rows_kernels()?,
            &scratch.q_roped,
            &scratch.ctx,
            dense,
            None,
            None,
        )
    }

    /// Row twin of `encode_norm_rope`: `heads` heads per row, input row `r`
    /// at `offset + r·stride` (bytes, elements), output at `r·stride`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: buffers with offsets and strides, dimensions"
    )]
    fn norm_rope_rows(
        &self,
        encoder: impl DispatchEncoder,
        (input, offset, in_stride): (&BufferRef, u64, usize),
        gains: &BufferRef,
        (out, out_stride): (&BufferRef, usize),
        heads: usize,
        head_dim: usize,
        position: usize,
        rows: usize,
    ) -> Result<()> {
        let position = u32::try_from(position)
            .map_err(|_| InferError::Dimension("RoPE position outside u32".to_string()))?;
        encoder.bind_pipeline(&self.kernels.norm_rope_rows)?;
        encoder.set_buffer(0, Some(input), offset);
        encoder.set_buffer(1, Some(gains), 0);
        encoder.set_buffer(2, Some(&self.weights.freqs), 0);
        encoder.set_buffer(3, Some(out), 0);
        set_value(
            &encoder,
            4,
            &[
                head_dim as u32,
                (self.dims.rotary_dim / 2) as u32,
                position,
                0,
            ],
        );
        set_value(&encoder, 5, &self.dims.eps);
        set_value(&encoder, 6, &[in_stride as u32, out_stride as u32]);
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(heads as u64, rows as u64, 1),
            MTLSize::new(head_dim as u64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Pools the blocks completed inside the chunk, then leaves in the ring
    /// the raw keys of the block in progress, as the per-row path does.
    fn pool_rows(
        &self,
        encoder: impl DispatchEncoder,
        qk: &BufferRef,
        qk_stride: usize,
        key_offset: usize,
        base: usize,
        rows: usize,
    ) -> Result<()> {
        let idx = self.idx;
        let (c, d) = (idx.compress, idx.head_dim);
        let end = base + rows;
        let first_block = base / c;
        let blocks = end / c - first_block;
        if blocks > 0 {
            encoder.bind_pipeline(&self.kernels.index_pool_rows)?;
            encoder.set_buffer(0, Some(&self.state.raw), 0);
            encoder.set_buffer(1, Some(&self.indexer.k_norm), 0);
            encoder.set_buffer(2, Some(&self.weights.freqs), 0);
            encoder.set_buffer(3, Some(&self.state.pooled), 0);
            set_value(
                &encoder,
                4,
                &[
                    d as u32,
                    c as u32,
                    first_block as u32,
                    (self.dims.rotary_dim / 2) as u32,
                ],
            );
            set_value(&encoder, 5, &self.dims.eps);
            set_value(
                &encoder,
                6,
                &[base as u32, qk_stride as u32, key_offset as u32, 0],
            );
            encoder.set_buffer(7, Some(qk), 0);
            encoder.profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(blocks as u64, 1, 1),
                MTLSize::new(d as u64, 1, 1),
            );
            post_dispatch_barrier(&encoder);
        }
        let f32_size = std::mem::size_of::<f32>() as u64;
        // Keep every ring slot identical to replay, including the suffix of
        // the last completed block. A short accepted prefix may need it again.
        for p in end.saturating_sub(c).max(base)..end {
            self.executor.encode_copy_with_offsets(
                encoder,
                qk,
                (((p - base) * qk_stride + key_offset) as u64) * f32_size,
                &self.state.raw,
                ((p % c) * d) as u64 * f32_size,
                d,
            )?;
        }
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Index queries, block scores and top-k of the `rows` sparse rows,
    /// chunk rows `[first, first + rows)` at position `position` onward.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: scratch, projections and row range"
    )]
    // NOTE: The named lifetime binds the devtools stage hook. Without devtools
    // clippy calls it needless, and only under some feature sets, so `expect`
    // would be unfulfilled elsewhere.
    #[allow(clippy::needless_lifetimes)]
    fn select_rows<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        scratch: &QsaRowsScratch,
        qk: &BufferRef,
        qk_stride: usize,
        position: usize,
        first: usize,
        rows: usize,
        #[cfg(feature = "devtools")] stages: &mut Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        let idx = self.idx;
        let d = idx.head_dim;
        #[cfg(test)]
        let q_position = position + self.dims.index_query_offset;
        #[cfg(not(test))]
        let q_position = position;
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, stages, "index query norm/rope")?;
        self.norm_rope_rows(
            encoder,
            (
                qk,
                (first * qk_stride * std::mem::size_of::<f32>()) as u64,
                qk_stride,
            ),
            &self.indexer.q_norm,
            (&scratch.index_q, idx.heads * d),
            idx.heads,
            d,
            q_position,
            rows,
        )?;
        let index = IndexRows {
            idx,
            first_visible: position + 1,
            rows,
            stride: scratch.score_stride,
        };
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, stages, "index scores")?;
        index.encode_scores(
            self.kernels,
            encoder,
            [&scratch.index_q, &self.state.pooled, &scratch.scores],
            self.is_verify,
        )?;
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, stages, "top-k")?;
        index.encode_topk(self.kernels, encoder, &scratch.scores, &scratch.selected)?;
        Ok(())
    }
}

/// Attention alone, after the indexer has frozen the selected blocks.
struct SparseRows<'a> {
    kernels: &'a FlashNextKernels,
    kv: &'a FullAttentionMetalState,
    mirror: Option<(&'a MetalExecutor, &'a KvMirror)>,
    idx: IndexerDims,
    is_verify: bool,
}

// NOTE: Each reason has one call site, so each expansion gets its own Once.
macro_rules! warn_onepass_fallback {
    ($reason:literal $(,)?) => {{
        static WARNED: std::sync::Once = std::sync::Once::new();
        if crate::runtime_flags::qwen4_qsa_onepass_override() == Some(true) {
            WARNED.call_once(|| {
                stderrln!(
                    "warning: SARAGOSSA_QWEN4_QSA_ONEPASS=1 ignored: {}",
                    $reason
                );
            });
        }
    }};
}

pub(super) fn warn_unbatched_onepass(rows_enabled: bool) {
    if rows_enabled {
        warn_onepass_fallback!("batched sparse QSA requires d256, dense f32 KV and split-K");
    } else {
        warn_onepass_fallback!("row batching is disabled (SARAGOSSA_QWEN4_QSA_ROWS=0)");
    }
}

fn onepass_eligible(
    heads: (usize, usize, usize),
    idx: IndexerDims,
    chunk_rows: usize,
    is_verify: bool,
) -> bool {
    if !is_row_prefill(chunk_rows, is_verify)
        || !crate::runtime_flags::qwen4_qsa_onepass_requested()
    {
        return false;
    }
    if !crate::runtime_flags::qwen4_prefill_fast() {
        warn_onepass_fallback!("FAST prefill is disabled");
        return false;
    }
    if heads != (16, 2, 256) || idx.keep != 512 || idx.compress != 4 {
        warn_onepass_fallback!(
            "unsupported geometry (requires 16 Q heads, 2 KV heads, d256, keep=512, compress=4)",
        );
        return false;
    }
    true
}

impl SparseRows<'_> {
    /// One dispatch for eligible FAST chunks. Otherwise group split-K
    /// passes by gathered length and bound the intermediate storage.
    // NOTE: The named lifetime binds the devtools stage hook. Without devtools
    // clippy calls it needless, and only under some feature sets, so `expect`
    // would be unfulfilled elsewhere.
    #[allow(clippy::needless_lifetimes)]
    fn encode<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        scratch: &QsaRowsScratch,
        position: usize,
        first: usize,
        rows: usize,
        #[cfg(feature = "devtools")] stages: &mut Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        let idx = self.idx;
        let heads = (self.kv.q_heads(), self.kv.kv_heads(), self.kv.head_dim());
        let (q_heads, kv_heads, d) = heads;
        let gqa = q_heads / kv_heads;
        let (keys, values) = self.kv.dense_f32_buffers()?;
        let f32_size = std::mem::size_of::<f32>();
        let onepass = if onepass_eligible(heads, idx, first + rows, self.is_verify) {
            let pipeline = self.kernels.fast_prefill()?.qsa_onepass.as_ref();
            if pipeline.is_none() {
                warn_onepass_fallback!("NAX pipeline unavailable (requires Apple GPU family 10)");
            }
            pipeline
        } else {
            None
        };
        if let Some(pipeline) = onepass {
            #[cfg(feature = "devtools")]
            let encoder = if self.mirror.is_some() {
                at_encoder_stage(encoder, stages, "kv bf16 mirror")?
            } else {
                encoder
            };
            let (pipeline, keys, values) = if let Some((executor, mirror)) = self.mirror {
                let reader = self
                    .kernels
                    .fast_prefill()?
                    .qsa_onepass_bf16_kv
                    .as_ref()
                    .ok_or_else(|| InferError::Metal("QSA bf16 KV reader missing".into()))?;
                let end = position + rows;
                if end > self.kv.len() {
                    return Err(InferError::Dimension("QSA mirror beyond live KV".into()));
                }
                encoder.observe(|| {
                    crate::metal_backend::trace_dispatch_path(
                        "qsa_onepass_bf16_kv",
                        rows,
                        end,
                        end.saturating_sub(mirror.filled.get()),
                    )
                });
                mirror.extend(executor, encoder, keys, values, end)?;
                (reader, &*mirror.keys, &*mirror.values)
            } else {
                (pipeline, keys, values)
            };
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, stages, "sparse attention one-pass")?;
            // Q and context include the dense prefix. Selection starts at
            // the first sparse row, and KV positions are absolute.
            let offset = (first * q_heads * d * f32_size) as u64;
            encoder.bind_pipeline(pipeline)?;
            encoder.set_buffer(0, Some(&scratch.q_roped), offset);
            encoder.set_buffer(1, Some(keys), 0);
            encoder.set_buffer(2, Some(values), 0);
            encoder.set_buffer(3, Some(&scratch.selected), 0);
            encoder.set_buffer(4, Some(&scratch.ctx), offset);
            set_value(&encoder, 5, &((position + 1) as u32));
            encoder.profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(rows as u64, kv_heads as u64, 1),
                MTLSize::new(64, 1, 1),
            );
            post_dispatch_barrier(&encoder);
            #[cfg(test)]
            tests::record_onepass(rows);
            encoder.choice(crate::chrome_trace::paths::Choice::OnePass);
            encoder.observe(|| {
                crate::metal_backend::trace_dispatch_path("qsa_onepass", rows, q_heads, d)
            });
            return Ok(());
        }
        let blocks_of = |row: usize| {
            let visible = position + row + 1;
            sdpa_2pass_blocks(idx.keep * idx.compress + visible % idx.compress)
        };
        let mut start = 0;
        while start < rows {
            let blocks = blocks_of(start);
            let mut count = 1;
            while start + count < rows
                && count < ATTENTION_ROWS
                && blocks_of(start + count) == blocks
            {
                count += 1;
            }
            if blocks > scratch.max_blocks {
                return Err(InferError::Dimension(format!(
                    "QSA rows: {blocks} split-K blocks beyond {}",
                    scratch.max_blocks
                )));
            }
            let q_offset = ((first + start) * q_heads * d * f32_size) as u64;
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, stages, "sparse attention pass 1")?;
            // Verification shares the AR pass with one selection per query.
            #[cfg(test)]
            if self.is_verify {
                encoder.observe(|| {
                    crate::metal_backend::trace_dispatch_path(
                        "qsa_indexed_rows",
                        count,
                        idx.keep,
                        position + start + 1,
                    )
                });
            }
            let pipeline = if self.is_verify {
                encoder.choice(crate::chrome_trace::paths::Choice::IndexedRows);
                &self.kernels.attention_indexed
            } else {
                self.kernels.attention_indexed_rows(d, gqa)
            };
            encoder.bind_pipeline(pipeline)?;
            encoder.set_buffer(0, Some(&scratch.q_roped), q_offset);
            encoder.set_buffer(1, Some(keys), 0);
            encoder.set_buffer(2, Some(values), 0);
            encoder.set_buffer(3, Some(&scratch.partials), 0);
            encoder.set_buffer(4, Some(&scratch.sums), 0);
            encoder.set_buffer(5, Some(&scratch.maxs), 0);
            set_value(
                &encoder,
                6,
                &[
                    q_heads as u32,
                    kv_heads as u32,
                    (position + start + 1) as u32,
                    blocks as u32,
                ],
            );
            encoder.set_buffer(
                7,
                Some(&scratch.selected),
                (start * idx.keep * std::mem::size_of::<u32>()) as u64,
            );
            set_value(&encoder, 8, &[idx.keep as u32, idx.compress as u32]);
            encoder.profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(kv_heads as u64, blocks as u64, count as u64),
                MTLSize::new(32, gqa as u64, 1),
            );
            post_dispatch_barrier(&encoder);
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, stages, "sparse attention pass 2")?;
            encoder.bind_pipeline(self.kv.attention_2pass_2())?;
            encoder.set_buffer(0, Some(&scratch.partials), 0);
            encoder.set_buffer(1, Some(&scratch.sums), 0);
            encoder.set_buffer(2, Some(&scratch.maxs), 0);
            encoder.set_buffer(3, Some(&scratch.ctx), q_offset);
            set_value(&encoder, 4, &(blocks as u32));
            encoder.profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new((q_heads * count) as u64, 1, 1),
                MTLSize::new(32, 32, 1),
            );
            post_dispatch_barrier(&encoder);
            start += count;
        }
        Ok(())
    }
}
