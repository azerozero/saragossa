//! Resident QSA attention of Flash-Next.
//!
//! Up to `budget + compress − 1 = 2051` visible tokens, the indexer keeps
//! all complete blocks plus the tail: the selection is dense causal attention
//! over the KV. Beyond that (sparse regime), the indexer scores the complete blocks,
//! and keeps the best `budget / compress` (top-512, exact radix). Eligible AR
//! and verification rows read those blocks in split-K pass 1, then the tail.
//! `SARAGOSSA_QWEN4_QSA_INDEXED_AR=0` restores the compact gather (≤ 2051 rows).
//!
//! The indexer's pooled-key cache is fed from the dense regime on: a
//! block is pooled at the token that completes it, before that token's scores.
//!
//! Primitives reused without the Qwen orchestrator: no `input_norm`
//! (the input already comes out of the hyper-connection), q/k norms loaded with their
//! `1 + w` gain applied only once, `q_proj` interleaved (query | gate) per
//! head, partial RoPE, f32 KV, `σ` gate before `o_proj`.

use crate::metal_backend::observer::DispatchEncoder;
use metal::{Buffer, BufferRef};

use metal::MTLSize;

use super::index_topk::{encode_topk, DecodeTopk, TopkScratch};
use super::kernels::FlashNextKernels;
use super::set_value;
use crate::decode_resident::{DecodeResidentState, FullAttentionMetalState};
use crate::metal_backend::ops::linear::ProjectionRows;
use crate::metal_backend::{post_dispatch_barrier, MetalExecutor, MetalLinearWeightBuffers};
use crate::{InferError, Result};

/// Maximum visibility of the dense regime: `budget + compress − 1` (2051 for
/// Flash-Next). Beyond it, the indexer discards blocks.
pub(crate) fn dense_max_visible(budget: usize, compress: usize) -> usize {
    budget + compress.saturating_sub(1)
}

/// GPU weights of a QSA layer (indexer outside the dense regime).
pub(crate) struct QsaLayerWeights {
    /// `[2·heads·head_dim, hidden]`, query and gate interleaved per head.
    pub(crate) q_proj: MetalLinearWeightBuffers,
    pub(crate) k_proj: MetalLinearWeightBuffers,
    pub(crate) v_proj: MetalLinearWeightBuffers,
    pub(crate) o_proj: MetalLinearWeightBuffers,
    /// Gains `1 + w` of `q_norm` / `k_norm` (`[head_dim]`).
    pub(crate) q_norm: Buffer,
    pub(crate) k_norm: Buffer,
    /// Inverse frequencies of the partial RoPE (`[rotary_dim / 2]`), computed
    /// like the CPU reference; shared by the attention and the indexer.
    pub(crate) freqs: Buffer,
    /// Indexer (absent from the dense-regime-only oracles).
    pub(crate) indexer: Option<IndexerWeights>,
}

/// GPU weights of the indexer of a QSA layer.
pub(crate) struct IndexerWeights {
    /// `[(heads + 1)·d_idx, hidden]`: queries then raw key.
    pub(crate) qk_proj: MetalLinearWeightBuffers,
    /// Gains `1 + w` of `q_layernorm` / `k_layernorm` (`[d_idx]`).
    pub(crate) q_norm: Buffer,
    pub(crate) k_norm: Buffer,
}

impl IndexerWeights {
    /// Return the raw key's offset within each output row. Affine QMV can
    /// skip the queries. Dense matmul writes the full row into QK scratch.
    pub(super) fn encode_seed_key(
        &self,
        executor: &MetalExecutor,
        encoder: impl DispatchEncoder,
        x: &BufferRef,
        shape: [usize; 2],
        qk: &BufferRef,
        idx: IndexerDims,
    ) -> Result<usize> {
        let [rows, hidden] = shape;
        let offset = idx.heads * idx.head_dim;
        if matches!(
            self.qk_proj,
            MetalLinearWeightBuffers::AffineQuantized { .. }
        ) {
            executor.encode_affine_qmv_rows(encoder, x, rows, hidden, &self.qk_proj, qk, offset)?;
            Ok(0)
        } else {
            executor.encode_matmul_weight_buffers(
                encoder,
                x,
                rows,
                hidden,
                &self.qk_proj,
                qk,
                true,
            )?;
            Ok(offset)
        }
    }
}

/// Dimensions of the indexer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexerDims {
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) compress: usize,
    /// Blocks kept in the sparse regime (`budget / compress` = 512).
    pub(crate) keep: usize,
}

impl IndexerDims {
    /// Compact length for a sparse query. The unfinished block is always kept.
    pub(super) fn sparse_len(self, visible: usize) -> Option<usize> {
        (visible / self.compress > self.keep)
            .then(|| self.keep * self.compress + visible % self.compress)
    }
}

/// State of a layer's indexer: pooled keys of the complete blocks and raw
/// keys of the block in progress (row `position mod compress`).
pub(crate) struct IndexerState {
    pub(crate) pooled: Buffer,
    pub(crate) raw: Buffer,
}

/// Indexer intermediates, shared across layers.
pub(crate) struct IndexerScratch {
    pub(crate) qk: Buffer,
    pub(crate) q: Buffer,
    pub(crate) scores: Buffer,
    /// `[keep]` u32, kept blocks sorted.
    pub(crate) selected: Buffer,
    /// Decode histogram rows and radix state, sized once for session capacity.
    pub(super) topk: TopkScratch,
}

/// Sparse regime of a layer: indexer and compact gather KV.
pub(crate) struct QsaSparse<'a> {
    pub(crate) weights: &'a IndexerWeights,
    pub(crate) state: &'a IndexerState,
    pub(crate) scratch: &'a IndexerScratch,
    pub(crate) gathered: &'a mut FullAttentionMetalState,
    pub(crate) dims: IndexerDims,
    /// AR and the per-query verification core can both bypass the gather.
    pub(crate) allow_indexed: bool,
    /// Ceiling ablation: leave `selected` untouched, including oracle overrides.
    #[cfg(test)]
    pub(crate) skip_index_topk: bool,
    /// Oracles: forced blocks instead of the top-k (CPU near-ties).
    #[cfg(test)]
    pub(crate) forced: Option<Vec<u32>>,
}

/// Dimensions of the attention.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QsaDecodeDims {
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) rotary_dim: usize,
    pub(crate) eps: f32,
    /// Maximum visibility of the dense regime ([`dense_max_visible`]).
    pub(crate) dense_max: usize,
    /// Oracles: position offset of the attention queries only
    /// (mutation, the keys keep the token's position).
    #[cfg(test)]
    pub(crate) query_offset: usize,
    /// Oracles: offset of the indexer queries only (mutation).
    #[cfg(test)]
    pub(crate) index_query_offset: usize,
}

impl QsaDecodeDims {
    fn q_dim(self) -> usize {
        self.heads * self.head_dim
    }
}

/// Attention intermediates.
pub(crate) struct QsaScratch {
    pub(crate) q_gate: Buffer,
    pub(crate) q_raw: Buffer,
    pub(crate) gate: Buffer,
    pub(crate) q_roped: Buffer,
    pub(crate) k_raw: Buffer,
    pub(crate) k_roped: Buffer,
    pub(crate) v: Buffer,
    /// `[heads, capacity]`.
    pub(crate) scores: Buffer,
    pub(crate) ctx: Buffer,
    pub(crate) gated: Buffer,
}

/// Encodes the attention of the token at `position`: `x [hidden]` → `out [hidden]`,
/// appending its K/V to the cache. Without `sparse`, only the dense regime is allowed.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit arena, executor, cache, weights, scratch and buffers"
)]
pub(crate) fn encode_qsa(
    arena: &DecodeResidentState,
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    kv: &mut FullAttentionMetalState,
    weights: &QsaLayerWeights,
    scratch: &QsaScratch,
    dims: QsaDecodeDims,
    sparse: Option<QsaSparse<'_>>,
    position: usize,
    x: &BufferRef,
    out: &BufferRef,
) -> Result<()> {
    let qk = sparse
        .as_ref()
        .map(|s| (&s.weights.qk_proj, &*s.scratch.qk));
    encode_qsa_projections(
        executor,
        encoder,
        weights,
        dims,
        x,
        1,
        [&scratch.q_gate, &scratch.k_raw, &scratch.v],
        qk,
        false,
        None,
        None,
    )?;
    encode_qsa_core(
        arena, kernels, executor, encoder, kv, weights, scratch, dims, sparse, position,
    )?;
    encode_qsa_output(
        executor,
        encoder,
        weights,
        dims,
        &scratch.gated,
        1,
        out,
        None,
    )
}

/// Append the history of one independent MTP seed row. Both writes use
/// the same single-row kernels and absolute position as full attention.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit KV and indexer state, weights and scratch"
)]
pub(super) fn encode_qsa_seed(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    kv: &mut FullAttentionMetalState,
    weights: &QsaLayerWeights,
    scratch: &QsaScratch,
    dims: QsaDecodeDims,
    state: &IndexerState,
    index_scratch: &IndexerScratch,
    idx: IndexerDims,
    position: usize,
    x: &BufferRef,
) -> Result<()> {
    let indexer = weights
        .indexer
        .as_ref()
        .ok_or_else(|| InferError::Config("MTP seed: QSA indexer missing".into()))?;
    for (weight, target) in [
        (&weights.k_proj, &scratch.k_raw),
        (&weights.v_proj, &scratch.v),
    ] {
        executor.encode_matmul_weight_buffers(encoder, x, 1, dims.hidden, weight, target, true)?;
    }
    let key_offset = indexer.encode_seed_key(
        executor,
        encoder,
        x,
        [1, dims.hidden],
        &index_scratch.qk,
        idx,
    )?;
    post_dispatch_barrier(&encoder);
    encode_qsa_kv(kernels, encoder, kv, weights, scratch, dims, position)?;
    encode_index_key(
        kernels,
        executor,
        encoder,
        &weights.freqs,
        indexer,
        state,
        &index_scratch.qk,
        key_offset,
        idx,
        dims,
        position,
    )
}

/// Projections q (interleaved with the gate), k, v and, in the sparse regime, the indexer's
/// qk, over `rows` rows `x [rows, hidden]`: the weights are read once
/// for all rows. Ends with a barrier.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit executor, weights and buffers"
)]
pub(crate) fn encode_qsa_projections(
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    weights: &QsaLayerWeights,
    dims: QsaDecodeDims,
    x: &BufferRef,
    rows: usize,
    [q_gate, k, v]: [&BufferRef; 3],
    qk: Option<(&MetalLinearWeightBuffers, &BufferRef)>,
    share_bf16_input: bool,
    mirror: Option<&Buffer>,
    projection: Option<ProjectionRows>,
) -> Result<()> {
    let projections = [
        (&weights.q_proj, q_gate),
        (&weights.k_proj, k),
        (&weights.v_proj, v),
    ]
    .into_iter()
    .chain(qk);
    if let Some(plan) = projection {
        plan.encode_group(executor, encoder, x, dims.hidden, projections)?;
        #[cfg(test)]
        crate::metal_backend::ops::shadow::visit_rows("qsa_group", rows);
    } else if share_bf16_input {
        executor.encode_shared_projections_with_mirror(
            encoder,
            x,
            rows,
            dims.hidden,
            mirror,
            projections,
        )?;
    } else {
        for (weight, target) in projections {
            executor.encode_matmul_weight_buffers(
                encoder,
                x,
                rows,
                dims.hidden,
                weight,
                target,
                true,
            )?;
        }
    }
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// Core of the attention of the token at `position`, projections already in
/// `scratch` (and `sparse.scratch.qk`): norms, RoPE, K/V append, indexer,
/// attention and gate. The gated result stays in `scratch.gated`.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit arena, executor, cache, weights and scratch"
)]
pub(crate) fn encode_qsa_core(
    arena: &DecodeResidentState,
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    kv: &mut FullAttentionMetalState,
    weights: &QsaLayerWeights,
    scratch: &QsaScratch,
    dims: QsaDecodeDims,
    sparse: Option<QsaSparse<'_>>,
    position: usize,
) -> Result<()> {
    if sparse.is_none() && position >= dims.dense_max {
        return Err(InferError::Config(format!(
            "Flash-Next resident: position {position}, sparse QSA selection beyond \
             {} visible tokens without an indexer",
            dims.dense_max
        )));
    }
    arena.encode_split_q_gate(
        encoder,
        &scratch.q_gate,
        &scratch.q_raw,
        &scratch.gate,
        dims.heads,
        dims.head_dim,
    )?;
    #[cfg(test)]
    let q_position = position + dims.query_offset;
    #[cfg(not(test))]
    let q_position = position;
    encode_norm_rope(
        kernels,
        encoder,
        &scratch.q_raw,
        &weights.q_norm,
        &weights.freqs,
        &scratch.q_roped,
        dims.heads,
        dims.head_dim,
        dims.rotary_dim,
        q_position,
        dims.eps,
    )?;
    encode_qsa_kv(kernels, encoder, kv, weights, scratch, dims, position)?;
    let selection = match sparse {
        Some(sparse) => encode_indexer(
            kernels,
            executor,
            encoder,
            &weights.freqs,
            sparse,
            dims,
            position,
        )?,
        None => None,
    };
    if selection.is_none() {
        encoder.choice(crate::chrome_trace::paths::Choice::Dense);
    }
    match selection {
        Some(selection) => selection.encode(
            kernels,
            encoder,
            kv,
            [&scratch.q_roped, &scratch.scores, &scratch.ctx],
        )?,
        None => kv.encode_attention_decode_windowed(
            encoder,
            &scratch.q_roped,
            &scratch.scores,
            &scratch.ctx,
            0,
        )?,
    }
    arena.encode_attn_gate(
        encoder,
        &scratch.ctx,
        &scratch.gate,
        &scratch.gated,
        dims.q_dim(),
    )?;
    Ok(())
}

fn encode_qsa_kv(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    kv: &mut FullAttentionMetalState,
    weights: &QsaLayerWeights,
    scratch: &QsaScratch,
    dims: QsaDecodeDims,
    position: usize,
) -> Result<()> {
    encode_norm_rope(
        kernels,
        encoder,
        &scratch.k_raw,
        &weights.k_norm,
        &weights.freqs,
        &scratch.k_roped,
        dims.kv_heads,
        dims.head_dim,
        dims.rotary_dim,
        position,
        dims.eps,
    )?;
    kv.encode_append_kv(encoder, &scratch.k_roped, &scratch.v)
}

/// `o_proj` over `rows` gated rows `[rows, heads·head_dim]` → `out
/// [rows, hidden]`. Ends with a barrier.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit row buffers and projection policy"
)]
pub(crate) fn encode_qsa_output(
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    weights: &QsaLayerWeights,
    dims: QsaDecodeDims,
    gated: &BufferRef,
    rows: usize,
    out: &BufferRef,
    projection: Option<ProjectionRows>,
) -> Result<()> {
    if let Some(plan) = projection {
        plan.encode_resident(
            executor,
            encoder,
            gated,
            &weights.o_proj,
            out,
            dims.q_dim(),
            true,
        )?;
        #[cfg(test)]
        crate::metal_backend::ops::shadow::visit_rows("qsa_output", rows);
    } else {
        executor.encode_matmul_weight_buffers(
            encoder,
            gated,
            rows,
            dims.q_dim(),
            &weights.o_proj,
            out,
            true,
        )?;
    }
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// RMS norm per head (gains `1 + w`) then partial RoPE at `position`, angle
/// `position·inv_freq` like the CPU reference (`flash_next_rms_norm_rope_f32`).
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit buffers and dimensions"
)]
pub(crate) fn encode_norm_rope(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    input: &BufferRef,
    gains: &BufferRef,
    freqs: &BufferRef,
    out: &BufferRef,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    position: usize,
    eps: f32,
) -> Result<()> {
    let position = u32::try_from(position)
        .map_err(|_| InferError::Dimension("RoPE position outside u32".to_string()))?;
    encoder.bind_pipeline(&kernels.norm_rope)?;
    encoder.set_buffer(0, Some(input), 0);
    encoder.set_buffer(1, Some(gains), 0);
    encoder.set_buffer(2, Some(freqs), 0);
    encoder.set_buffer(3, Some(out), 0);
    set_value(
        &encoder,
        4,
        &[head_dim as u32, (rotary_dim / 2) as u32, position, 0],
    );
    set_value(&encoder, 5, &eps);
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(heads as u64, 1, 1),
        MTLSize::new(head_dim as u64, 1, 1),
    );
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// Update the raw ring and pool a completed block before any query reads it
/// or the next row reuses projection scratch.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit key source, ring, pooling weights and dimensions"
)]
fn encode_index_key(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    freqs: &BufferRef,
    weights: &IndexerWeights,
    state: &IndexerState,
    source: &BufferRef,
    key_offset: usize,
    idx: IndexerDims,
    dims: QsaDecodeDims,
    position: usize,
) -> Result<()> {
    let d = idx.head_dim;
    let f32_size = std::mem::size_of::<f32>() as u64;
    // Raw key → row `position mod compress` of the block in progress.
    executor.encode_copy_with_offsets(
        encoder,
        source,
        key_offset as u64 * f32_size,
        &state.raw,
        ((position % idx.compress) * d) as u64 * f32_size,
        d,
    )?;
    post_dispatch_barrier(&encoder);
    if position % idx.compress == idx.compress - 1 {
        let block = position / idx.compress;
        encoder.bind_pipeline(&kernels.index_pool)?;
        encoder.set_buffer(0, Some(&state.raw), 0);
        encoder.set_buffer(1, Some(&weights.k_norm), 0);
        encoder.set_buffer(2, Some(freqs), 0);
        encoder.set_buffer(3, Some(&state.pooled), 0);
        set_value(
            &encoder,
            4,
            &[
                d as u32,
                idx.compress as u32,
                block as u32,
                (dims.rotary_dim / 2) as u32,
            ],
        );
        set_value(&encoder, 5, &dims.eps);
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(d as u64, 1, 1));
        post_dispatch_barrier(&encoder);
    }
    Ok(())
}

/// Indexer of the token at `position`: stores its raw key, pools the block it
/// completes, then, in the sparse regime, scores the complete blocks, keeps the
/// best `keep` and returns their indices. Dense queries attend to the full KV.
fn encode_indexer<'a>(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl DispatchEncoder,
    freqs: &BufferRef,
    sparse: QsaSparse<'a>,
    dims: QsaDecodeDims,
    position: usize,
) -> Result<Option<SelectedKv<'a>>> {
    let QsaSparse {
        weights,
        state,
        scratch,
        gathered,
        dims: idx,
        allow_indexed,
        #[cfg(test)]
        skip_index_topk,
        #[cfg(test)]
        forced,
    } = sparse;
    let d = idx.head_dim;
    encode_index_key(
        kernels,
        executor,
        encoder,
        freqs,
        weights,
        state,
        &scratch.qk,
        idx.heads * d,
        idx,
        dims,
        position,
    )?;
    let visible = position + 1;
    let Some(selection) = SelectedKv::new(&scratch.selected, gathered, idx, visible, allow_indexed)
    else {
        return Ok(None);
    };
    let complete = visible / idx.compress;
    // Indexer queries: `q_layernorm` then RoPE at the token's position.
    #[cfg(test)]
    let index_q_position = position + dims.index_query_offset;
    #[cfg(not(test))]
    let index_q_position = position;
    encode_norm_rope(
        kernels,
        encoder,
        &scratch.qk,
        &weights.q_norm,
        freqs,
        &scratch.q,
        idx.heads,
        d,
        dims.rotary_dim,
        index_q_position,
        dims.eps,
    )?;
    encoder.bind_pipeline(&kernels.index_scores)?;
    encoder.set_buffer(0, Some(&scratch.q), 0);
    encoder.set_buffer(1, Some(&state.pooled), 0);
    encoder.set_buffer(2, Some(&scratch.scores), 0);
    set_value(
        &encoder,
        3,
        &[idx.heads as u32, d as u32, complete as u32, 0],
    );
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(complete.div_ceil(8) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    post_dispatch_barrier(&encoder);
    #[cfg(not(test))]
    let skip_index_topk = false;
    if !skip_index_topk {
        // Default after card 21 (exact, bit-identical selection to the oracle; decode
        // 115k x1.058). The non-batched prefill fallback shares this core and this
        // decode kernel; only batched QSA prefill keeps the rows twin.
        let topk = DecodeTopk::B;
        encode_topk(
            kernels,
            encoder,
            &scratch.scores,
            &scratch.selected,
            &scratch.topk,
            complete,
            idx.keep,
            topk,
        )?;
        // Oracles: forced selection instead of the top-k (mutation).
        #[cfg(test)]
        if let Some(blocks) = forced {
            if blocks.len() != idx.keep || blocks.iter().any(|&b| b as usize >= complete) {
                return Err(InferError::Dimension(format!(
                    "invalid forced QSA selection ({} blocks out of {complete})",
                    blocks.len()
                )));
            }
            // NOTE: the command buffer retains the buffers bound to the encoder
            // (retained references by default) until its execution ends.
            let forced_buffer = executor.device().new_buffer_with_data(
                blocks.as_ptr().cast(),
                (blocks.len() * std::mem::size_of::<u32>()) as u64,
                metal::MTLResourceOptions::StorageModeShared,
            );
            encoder.bind_pipeline(&kernels.copy_u32)?;
            encoder.set_buffer(0, Some(&forced_buffer), 0);
            encoder.set_buffer(1, Some(&scratch.selected), 0);
            set_value(&encoder, 2, &[idx.keep as u32, 0]);
            super::dispatch_1d(encoder, idx.keep);
            post_dispatch_barrier(&encoder);
        }
    }
    Ok(Some(selection))
}

/// One query's block list, shared by the indexed path and its gather oracle.
pub(super) struct SelectedKv<'a> {
    selected: &'a BufferRef,
    gathered: &'a mut FullAttentionMetalState,
    idx: IndexerDims,
    visible: usize,
    count: usize,
    allow_indexed: bool,
}

impl<'a> SelectedKv<'a> {
    pub(super) fn new(
        selected: &'a BufferRef,
        gathered: &'a mut FullAttentionMetalState,
        idx: IndexerDims,
        visible: usize,
        allow_indexed: bool,
    ) -> Option<Self> {
        Some(Self {
            selected,
            gathered,
            idx,
            visible,
            count: idx.sparse_len(visible)?,
            allow_indexed,
        })
    }

    pub(super) fn encode(
        self,
        kernels: &FlashNextKernels,
        encoder: impl DispatchEncoder,
        kv: &FullAttentionMetalState,
        [q, scores, ctx]: [&BufferRef; 3],
    ) -> Result<()> {
        let Self {
            selected,
            gathered,
            idx,
            visible,
            count,
            allow_indexed,
        } = self;
        let complete = visible / idx.compress;
        if allow_indexed
            && crate::runtime_flags::qwen4_qsa_indexed_ar()
            && kv.len() == visible
            && kv.try_encode_indexed_decode(
                encoder,
                &kernels.attention_indexed,
                [q, ctx, selected],
                [idx.keep, idx.compress],
                count,
            )?
        {
            encoder.choice(crate::chrome_trace::paths::Choice::Indexed);
            #[cfg(test)]
            encoder.observe(|| {
                crate::metal_backend::trace_dispatch_path(
                    "qsa_indexed_single",
                    1,
                    idx.keep,
                    visible,
                )
            });
            return Ok(());
        }
        encoder.choice(crate::chrome_trace::paths::Choice::GatherAttention);
        #[cfg(test)]
        encoder.observe(|| {
            crate::metal_backend::trace_dispatch_path("qsa_gather", 1, idx.keep, visible)
        });
        let kv_dim = kv.kv_dim();
        let (keys, values) = kv.dense_f32_buffers()?;
        let (gathered_keys, gathered_values) = gathered.dense_f32_buffers()?;
        encoder.bind_pipeline(&kernels.gather_kv)?;
        encoder.set_buffer(0, Some(keys), 0);
        encoder.set_buffer(1, Some(values), 0);
        encoder.set_buffer(2, Some(selected), 0);
        encoder.set_buffer(3, Some(gathered_keys), 0);
        encoder.set_buffer(4, Some(gathered_values), 0);
        set_value(
            &encoder,
            5,
            &[
                kv_dim as u32,
                idx.keep as u32,
                complete as u32,
                visible as u32,
            ],
        );
        set_value(&encoder, 6, &(idx.compress as u32));
        encoder.profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(kv_dim as u64, count as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        gathered.set_gathered_len(count)?;
        gathered.encode_attention_decode_windowed(encoder, q, scores, ctx, 0)
    }
}
