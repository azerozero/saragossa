//! Sparse score and selection identity without a checkpoint.

use super::*;
use crate::decode_resident::flash_next::{attention::IndexerDims, qsa_rows::IndexRows, set_value};
use crate::metal_backend::{
    install_dispatch_barrier_scope, post_dispatch_barrier, read_u32_buffer, EncoderEndGuard,
};
use crate::qwen4_exp::attention::{select_for_query, QsaDims};
use crate::runtime_flags::{with_qwen4_qsa_score_tile, QsaScoreTile};
use metal::{ComputeCommandEncoderRef, MTLSize};

const IDX: IndexerDims = IndexerDims {
    heads: 4,
    head_dim: 128,
    compress: 4,
    keep: 512,
};
const GUARD: u32 = 0x7fc0_dead;

#[derive(Clone, Copy, Debug)]
enum Scorer {
    Single,
    Rows,
    Batch,
}

/// CPU only. Exercise the real dispatch dimensions without a device.
#[test]
fn qsa_score_grid_cpu() -> Result<()> {
    let standard = Some(QsaScoreTile::Simd4x4);
    let wide = Some(QsaScoreTile::Simd4x8);
    let mut index = IndexRows {
        idx: IDX,
        first_visible: 2052,
        rows: 2045,
        stride: 1024,
    };
    assert!(index.supports_batch(false));
    assert!(!index.supports_batch(true));
    assert_eq!(index.score_grid(None)?, (128, 2045));
    assert_eq!(index.score_grid(standard)?, (32, 512));
    assert_eq!(index.score_grid(wide)?, (16, 512));
    index.stride -= 1;
    assert!(index.score_grid(standard).is_err());
    assert!(index.score_grid(wide).is_err());
    index.rows = 2;
    assert_eq!(index.score_grid(standard)?, (17, 1));
    assert_eq!(index.score_grid(wide)?, (9, 1));
    index.rows = 1;
    assert!(!index.supports_batch(false));
    index.rows = 2048;
    index.first_visible = 30721;
    index.stride = 8192;
    assert_eq!(index.score_grid(standard)?, (256, 512));
    assert_eq!(index.score_grid(wide)?, (128, 512));
    index.idx.head_dim = 256;
    assert!(!index.supports_batch(false));
    Ok(())
}

/// Independent single-query score and radix kernels, with no row-grid math.
fn per_row(
    index: &IndexRows,
    kernels: &FlashNextKernels,
    encoder: &ComputeCommandEncoderRef,
    [q, pooled, scores, selected]: [&Buffer; 4],
) {
    let bytes = |n: usize| (n * std::mem::size_of::<u32>()) as u64;
    for row in 0..index.rows {
        let count = (index.first_visible + row) / IDX.compress;
        encoder.set_compute_pipeline_state(&kernels.index_scores);
        encoder.set_buffer(0, Some(q), bytes(row * IDX.heads * IDX.head_dim));
        encoder.set_buffer(1, Some(pooled), 0);
        encoder.set_buffer(2, Some(scores), bytes(row * index.stride));
        set_value(
            encoder,
            3,
            &[IDX.heads as u32, IDX.head_dim as u32, count as u32, 0],
        );
        encoder.dispatch_thread_groups(
            MTLSize::new(count.div_ceil(8) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(encoder);
        encoder.set_compute_pipeline_state(&kernels.index_topk);
        encoder.set_buffer(0, Some(scores), bytes(row * index.stride));
        encoder.set_buffer(1, Some(selected), bytes(row * IDX.keep));
        set_value(encoder, 2, &[count as u32, IDX.keep as u32]);
        encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1024, 1, 1));
        post_dispatch_barrier(encoder);
    }
}

#[test]
#[ignore = "Metal score and selection identity; run under gpulock"]
fn qwen4_qsa_batch_selection_bitwise() -> Result<()> {
    let executor = MetalExecutor::new()?;
    let kernels = with_qwen4_qsa_score_tile(QsaScoreTile::Simd4x4, || {
        FlashNextKernels::new(executor.device())
    })?;
    assert!(kernels.index_scores_batch.is_some());
    let queue = executor.device().new_command_queue();
    let _barriers = install_dispatch_barrier_scope();
    let mut rng = DeterministicF32::new(0x0512_ba7c);
    let dims = QsaDims {
        heads: 16,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1.0e7,
        index_heads: IDX.heads,
        index_head_dim: IDX.head_dim,
        budget: IDX.keep * IDX.compress,
        compress: IDX.compress,
        eps: 1.0e-6,
    };
    // Include the last dense row for the all-kept case, a mixed chunk's
    // sparse suffix, unaligned causal edges, and a full chunk ending at 32k.
    for (first_visible, rows) in [
        (2051, 2),
        (2052, 2045),
        (4093, 7),
        (32761, 11),
        (30721, 2048),
    ] {
        let blocks = (first_visible + rows - 1) / IDX.compress;
        let index = IndexRows {
            idx: IDX,
            first_visible,
            rows,
            stride: blocks.next_multiple_of(16) + 16,
        };
        assert!(index.supports_batch(false));
        assert!(!index.supports_batch(true));
        let mut queries = rng.fill(rows * IDX.heads * IDX.head_dim, -2.0, 2.0);
        // Force a zero threshold and, near 32k, two groups of tied keys
        // separated by one ULP in the only component read by query 1.
        queries[..IDX.heads * IDX.head_dim].fill(-0.0);
        let mut keys = rng.fill(blocks * IDX.head_dim, -2.0, 2.0);
        if rows == 11 {
            queries[IDX.heads * IDX.head_dim..2 * IDX.heads * IDX.head_dim].fill(0.0);
            queries[IDX.heads * IDX.head_dim] = 1.0;
            for (b, key) in keys.chunks_exact_mut(IDX.head_dim).enumerate() {
                key[0] = f32::from_bits(1.0_f32.to_bits() + u32::from(b % 19 == 0));
            }
        }
        let q = buffer(&executor, &queries);
        let pooled = buffer(&executor, &keys);
        let score_len = rows * index.stride + 32;
        let selected_len = rows * IDX.keep + 32;
        let run = |scorer: Scorer| -> Result<(Vec<u32>, Vec<u32>)> {
            let scores = buffer(&executor, &vec![f32::from_bits(GUARD); score_len]);
            let selected = buffer(&executor, &vec![f32::from_bits(GUARD); selected_len]);
            let command = queue.new_command_buffer();
            let guard = EncoderEndGuard::new(command.new_compute_command_encoder());
            let encoder = guard.encoder();
            if matches!(scorer, Scorer::Single) {
                per_row(&index, &kernels, encoder, [&q, &pooled, &scores, &selected]);
            } else {
                // Verification forces the ordinary row grid. Prefill takes the tile.
                let is_verify = matches!(scorer, Scorer::Rows);
                index.encode_scores(&kernels, encoder, [&q, &pooled, &scores], is_verify)?;
                index.encode_topk(&kernels, encoder, &scores, &selected)?;
            }
            guard.end();
            commit_and_wait(command)?;
            Ok((
                read_u32_buffer(&scores, score_len)?,
                read_u32_buffer(&selected, selected_len)?,
            ))
        };
        let (scores, selected) = run(Scorer::Single)?;
        assert!(scores[rows * index.stride..].iter().all(|&x| x == GUARD));
        assert!(selected[rows * IDX.keep..].iter().all(|&x| x == GUARD));
        for row in 0..rows {
            let visible = first_visible + row;
            let count = visible / IDX.compress;
            let (valid, padding) =
                scores[row * index.stride..(row + 1) * index.stride].split_at(count);
            assert!(valid.iter().all(|&x| f32::from_bits(x).is_finite()));
            assert!(padding.iter().all(|&x| x == GUARD));
            let chosen = &selected[row * IDX.keep..(row + 1) * IDX.keep];
            assert!(chosen.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(chosen[IDX.keep - 1] < count as u32);
            // Cross-check the scalar GPU oracle against CPU tie-breaking.
            if row < 2 || row + 1 == rows {
                let values: Vec<_> = valid.iter().copied().map(f32::from_bits).collect();
                let tokens = select_for_query(&values, visible, dims);
                let want: Vec<_> = tokens
                    .chunks_exact(IDX.compress)
                    .map(|block| (block[0] / IDX.compress) as u32)
                    .collect();
                assert_eq!(chosen, want);
            }
        }
        for scorer in [Scorer::Rows, Scorer::Batch] {
            let (got_scores, got_selected) = run(scorer)?;
            for (label, got, want, stride) in [
                ("selected", &got_selected, &selected, IDX.keep),
                ("score bits", &got_scores, &scores, index.stride),
            ] {
                if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
                    return Err(InferError::Metal(format!(
                        "{scorer:?} {label} differ at visible={}, column={}: {:#x} vs {:#x}",
                        first_visible + i / stride,
                        i % stride,
                        got[i],
                        want[i]
                    )));
                }
            }
        }
    }
    Ok(())
}
