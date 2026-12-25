//! MTP seed parity for the fused BF16 QSA indexer, without a checkpoint.

use super::*;
use crate::decode_resident::flash_next::attention::{
    encode_qsa_seed, IndexerDims, IndexerScratch, IndexerState, IndexerWeights,
};
use crate::decode_resident::flash_next::index_topk::TopkScratch;
use crate::decode_resident::flash_next::qsa_rows::{QsaRowsLayer, QsaRowsScratch};
use crate::decode_resident::{DecodeResidentState, FullAttentionMetalState};
use crate::metal_backend::{
    install_dispatch_barrier_scope, read_f32_buffer_at, read_u32_buffer,
    take_dispatch_shapes_for_test, DispatchProfileShape, EncoderEndGuard,
};
use crate::qwen4_exp::attention::{pooled_block_keys, QsaDims};

const TOKENS: usize = 18;
const IDX: IndexerDims = IndexerDims {
    heads: 2,
    head_dim: 128,
    compress: 4,
    keep: 4,
};
const STRIDE: usize = (IDX.heads + 1) * IDX.head_dim;
const BLOCKS: usize = TOKENS / IDX.compress;

fn check_row(label: &str, row: usize, batch: &[f32], single: &[f32], cpu: &[f32]) {
    assert_eq!(batch.len(), IDX.head_dim);
    assert_eq!(single.len(), batch.len());
    assert_eq!(cpu.len(), batch.len());
    for (col, (a, b)) in batch.iter().zip(single).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{label}[{row}, {col}]");
    }
    // The CPU sums f32 products serially, Metal uses SIMD reductions for
    // both projection and RMS norm. Bound relative L2 per row by 1e-5,
    // as in the sparse QSA oracle, including the partial RoPE on pool rows.
    let (error, max) = relative_error(batch, cpu);
    assert!(error <= 1e-5, "{label}[{row}] vs CPU: {error} (max {max})");
}

fn check_indexer_dispatch(hidden: usize, rows: usize) {
    // Only encode_resident_dense_qmv_fast records this shape. A fallback
    // on both paths would otherwise pass the bitwise comparison.
    let fast = DispatchProfileShape::matmul("dense_qmv_f32", rows, hidden, STRIDE, 0, 32);
    let dispatches = take_dispatch_shapes_for_test();
    assert_eq!(
        dispatches.contains(&fast),
        hidden == 1024,
        "dense_qmv_fast_f32 hidden={hidden} rows={rows}, check SARAGOSSA_RUST_DENSE_QMV_FAST: {dispatches:?}"
    );
}

fn check_kv(
    batch: &FullAttentionMetalState,
    single: &FullAttentionMetalState,
    end: usize,
    dims: QsaDecodeDims,
) -> Result<()> {
    // Replicated affine QMV selects the one-row reduction. Both K paths
    // then use rms_norm_rope_head at the same absolute positions.
    assert_eq!(batch.len(), end);
    assert_eq!(single.len(), end);
    let kv_dim = dims.kv_heads * dims.head_dim;
    let (batch_k, batch_v) = batch.dense_f32_buffers()?;
    let (single_k, single_v) = single.dense_f32_buffers()?;
    for (label, batched, replay) in [("K", batch_k, single_k), ("V", batch_v, single_v)] {
        let actual = read_u32_buffer(batched, end * kv_dim)?;
        let expected = read_u32_buffer(replay, end * kv_dim)?;
        // Both paths could agree on an unwritten row.
        for (row, values) in actual.chunks_exact(kv_dim).enumerate() {
            assert!(
                values.iter().any(|&bits| f32::from_bits(bits).abs() > 0.0),
                "{label}[{row}] is all zero after {end} tokens, hidden={}",
                dims.hidden
            );
        }
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a,
                b,
                "{label}[{}, {}] after {end} tokens, hidden={}",
                i / kv_dim,
                i % kv_dim,
                dims.hidden
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Metal QSA seed identity and CPU oracle on synthetic BF16 weights"]
fn qwen4_qsa_dense_indexer_seed_bitwise() -> Result<()> {
    let executor = MetalExecutor::new()?;
    let arena = DecodeResidentState::new(executor.device().clone())?;
    let kernels = FlashNextKernels::new(executor.device())?;
    let _barriers = install_dispatch_barrier_scope();
    // Test the fallback and two 512-wide QMV tiles.
    for hidden in [256, 1024] {
        check_seed(&executor, &arena, &kernels, hidden)?;
    }
    Ok(())
}

struct Fixture {
    weights: QsaLayerWeights,
    input: Tensor,
    raw: Tensor,
    pooled: Vec<f32>,
}

fn fixture(executor: &MetalExecutor, dims: QsaDecodeDims) -> Result<Fixture> {
    let hidden = dims.hidden;
    let cpu_dims = QsaDims {
        heads: dims.heads,
        kv_heads: dims.kv_heads,
        head_dim: dims.head_dim,
        rotary_dim: dims.rotary_dim,
        rope_theta: 1e7,
        index_heads: IDX.heads,
        index_head_dim: IDX.head_dim,
        budget: IDX.keep * IDX.compress,
        compress: IDX.compress,
        eps: dims.eps,
    };
    let d = IDX.head_dim;
    let freqs = crate::rope::inv_freq(dims.rotary_dim, cpu_dims.rope_theta as f32);
    let mut rng = DeterministicF32::new(0x051a_bf16);
    let input = Tensor::from_vec(vec![TOKENS, hidden], rng.fill(TOKENS * hidden, -1.0, 1.0))?;
    // The loader expands BF16 into Dense f32 storage. Project just the
    // trailing K matrix on CPU, independent of GPU output offsets/strides.
    let qk: Vec<_> = rng
        .fill(STRIDE * hidden, -0.05, 0.05)
        .into_iter()
        .map(bf16_round_f32)
        .collect();
    let norm: Vec<_> = rng
        .fill(d, -0.3, 0.3)
        .into_iter()
        .map(bf16_round_f32)
        .collect();
    let key = Tensor::from_vec(vec![d, hidden], qk[(STRIDE - d) * hidden..].to_vec())?;
    let raw = input.matmul_rhs_t(&key)?;
    let pooled = pooled_block_keys(raw.data(), BLOCKS, &norm, cpu_dims, &freqs);
    let kv_dim = dims.kv_heads * dims.head_dim;
    let (k_proj, _) = affine_weight(executor, &mut rng, kv_dim, hidden, 0.05, 4)?;
    let (v_proj, _) = affine_weight(executor, &mut rng, kv_dim, hidden, 0.05, 4)?;
    let weights = QsaLayerWeights {
        // Seed never evaluates the attention query or output projections.
        q_proj: k_proj.clone(),
        o_proj: v_proj.clone(),
        k_proj,
        v_proj,
        q_norm: zeros(executor, dims.head_dim),
        k_norm: buffer(executor, &vec![1.0; dims.head_dim]),
        freqs: buffer(executor, &freqs),
        indexer: Some(IndexerWeights {
            qk_proj: MetalLinearWeightBuffers::Dense {
                rhs: buffer(executor, &qk),
                rhs_bf16: None,
                in_dim: hidden,
                out_dim: STRIDE,
            },
            q_norm: zeros(executor, d),
            k_norm: buffer(executor, &norm.iter().map(|w| 1.0 + w).collect::<Vec<_>>()),
        }),
    };
    Ok(Fixture {
        weights,
        input,
        raw,
        pooled,
    })
}

fn check_seed(
    executor: &MetalExecutor,
    arena: &DecodeResidentState,
    kernels: &FlashNextKernels,
    hidden: usize,
) -> Result<()> {
    let dims = QsaDecodeDims {
        hidden,
        heads: 2,
        kv_heads: 1,
        head_dim: 256,
        rotary_dim: 64,
        eps: 1e-6,
        dense_max: dense_max_visible(IDX.keep * IDX.compress, IDX.compress),
        query_offset: 0,
        index_query_offset: 0,
    };
    let Fixture {
        weights,
        input,
        raw,
        pooled,
    } = fixture(executor, dims)?;
    let d = IDX.head_dim;
    let kv_dim = dims.kv_heads * dims.head_dim;
    let alloc = |n| zeros(executor, n);
    let indexer = weights
        .indexer
        .as_ref()
        .expect("invariant: synthetic indexer");
    let new_kv =
        || arena.full_attention_f32_for_test(TOKENS, dims.heads, dims.kv_heads, dims.head_dim);
    let (mut batch_kv, mut single_kv) = (new_kv()?, new_kv()?);
    let [batch, single] = [(); 2].map(|_| IndexerState {
        raw: alloc(IDX.compress * d),
        pooled: alloc(BLOCKS * d),
    });
    let scratch = qsa_scratch(executor, dims, TOKENS);
    let index_scratch = IndexerScratch {
        qk: alloc(STRIDE),
        q: alloc(IDX.heads * d),
        scores: alloc(BLOCKS),
        selected: alloc(IDX.keep),
        topk: TopkScratch::new(executor.device(), BLOCKS),
    };
    let rows_scratch = QsaRowsScratch::new(alloc, TOKENS, dims, IDX, TOKENS);
    let [k, v] = [(); 2].map(|_| alloc(TOKENS * kv_dim));
    let projected = alloc(TOKENS * STRIDE);
    let queue = executor.device().new_command_queue();
    take_dispatch_shapes_for_test();
    // Start with a partial block, complete several at once, then pool at
    // a nonzero block offset and leave a tail in the wrapped ring.
    for end in [3, 13, TOKENS] {
        let base = batch_kv.len();
        let x = buffer(executor, &input.data()[base * hidden..end * hidden]);
        let command = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(command.new_compute_command_encoder());
        QsaRowsLayer {
            arena,
            kernels,
            executor,
            kv: &mut batch_kv,
            weights: &weights,
            indexer,
            state: &batch,
            dims,
            idx: IDX,
            is_verify: false,
        }
        .encode_seed(
            guard.encoder(),
            &rows_scratch,
            &x,
            [&k, &v, &projected],
            end - base,
        )?;
        guard.end();
        commit_and_wait(command)?;
        check_indexer_dispatch(hidden, end - base);
        for pos in base..end {
            let x = buffer(executor, &input.data()[pos * hidden..(pos + 1) * hidden]);
            let command = queue.new_command_buffer();
            let guard = EncoderEndGuard::new(command.new_compute_command_encoder());
            encode_qsa_seed(
                kernels,
                executor,
                guard.encoder(),
                &mut single_kv,
                &weights,
                &scratch,
                dims,
                &single,
                &index_scratch,
                IDX,
                pos,
                &x,
            )?;
            guard.end();
            commit_and_wait(command)?;
            check_indexer_dispatch(hidden, 1);
            check_row(
                "key",
                pos,
                &read_f32_buffer_at(&projected, (pos - base + 1) * STRIDE - d, d)?,
                &read_f32_buffer_at(&single.raw, (pos % IDX.compress) * d, d)?,
                &raw.data()[pos * d..(pos + 1) * d],
            );
        }
        check_kv(&batch_kv, &single_kv, end, dims)?;
        assert_eq!(
            read_u32_buffer(&batch.raw, IDX.compress * d)?,
            read_u32_buffer(&single.raw, IDX.compress * d)?,
            "raw ring after {end} tokens"
        );
        for block in base / IDX.compress..end / IDX.compress {
            check_row(
                "pool",
                block,
                &read_f32_buffer_at(&batch.pooled, block * d, d)?,
                &read_f32_buffer_at(&single.pooled, block * d, d)?,
                &pooled[block * d..(block + 1) * d],
            );
        }
    }
    Ok(())
}
