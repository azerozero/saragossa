//! Sparse AR attention on a fixed selection, independent of top-k and weights.

use super::*;
use crate::decode_resident::attention::CAPTURE_SPLIT_K;
use crate::decode_resident::flash_next::attention::{IndexerDims, SelectedKv};
use crate::decode_resident::utils::sdpa_2pass_blocks;
use crate::decode_resident::DecodeResidentState;
use crate::metal_backend::{install_dispatch_barrier_scope, write_f32_buffer, EncoderEndGuard};
use crate::runtime_flags::with_qwen4_qsa_indexed_ar;

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const D: usize = 256;
const COMPRESS: usize = 4;
const IDX: IndexerDims = IndexerDims {
    heads: 4,
    head_dim: 128,
    keep: 512,
    compress: COMPRESS,
};

#[test]
fn qsa_indexed_ar_sparse_lengths_cpu() {
    assert_eq!(IDX.sparse_len(2048), None);
    assert_eq!(IDX.sparse_len(2051), None);
    for base in [2052, 4096, 32768] {
        for tail in 0..COMPRESS {
            assert_eq!(IDX.sparse_len(base + tail), Some(2048 + tail));
        }
    }
}

#[test]
#[ignore = "Metal sparse QSA AR bitwise oracle on synthetic inputs"]
fn qwen4_qsa_indexed_ar_bitwise() -> Result<()> {
    let executor = MetalExecutor::new()?;
    let arena = DecodeResidentState::new(executor.device().clone())?;
    let kernels = FlashNextKernels::new(executor.device())?;
    let queue = executor.device().new_command_queue();
    let _barriers = install_dispatch_barrier_scope();
    let mut rng = DeterministicF32::new(0x051a_00a4);
    let capacity = 32768 + COMPRESS - 1;
    let mut kv = arena.full_attention_f32_for_test(capacity, HEADS, KV_HEADS, D)?;
    let cells = capacity * KV_HEADS * D;
    kv.seed(
        &rng.fill(cells, -2.0, 2.0),
        &rng.fill(cells, -3.0, 3.0),
        capacity,
    )?;

    // Descend so each case truncates the same seeded KV. The wider selection
    // exercises 64 splits at default settings. 2052 is the first sparse row.
    for (base, keep) in [(32768, 512), (8192, 1056), (4096, 512), (2052, 512)] {
        let idx = IndexerDims { keep, ..IDX };
        let complete = base / COMPRESS;
        // Include both ends and leave holes in the middle, even at 2052.
        let chosen: Vec<u32> = (0..keep)
            .map(|i| (i * (complete - 1) / (keep - 1)) as u32)
            .collect();
        let selected = executor.device().new_buffer_with_data(
            chosen.as_ptr().cast(),
            std::mem::size_of_val(chosen.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let mut gathered = arena.full_attention_f32_for_test(
            keep * COMPRESS + COMPRESS - 1,
            HEADS,
            KV_HEADS,
            D,
        )?;
        let scores = zeros(&executor, HEADS * gathered.capacity());
        for tail in (0..COMPRESS).rev() {
            let visible = base + tail;
            kv.truncate(visible)?;
            let count = keep * COMPRESS + tail;
            let slots = HEADS * sdpa_2pass_blocks(count);
            let q = buffer(&executor, &rng.fill(HEADS * D, -2.0, 2.0));
            let outputs = [(); 2].map(|_| buffer(&executor, &vec![f32::NAN; HEADS * D]));
            let command = queue.new_command_buffer();
            let guard = EncoderEndGuard::new(command.new_compute_command_encoder());
            CAPTURE_SPLIT_K.set(Some(Vec::new()));
            for (indexed, output) in [false, true].into_iter().zip(&outputs) {
                gathered.truncate(0)?;
                with_qwen4_qsa_indexed_ar(indexed, || {
                    SelectedKv::new(&selected, &mut gathered, idx, visible, true)
                        .ok_or_else(|| InferError::Dimension("expected sparse selection".into()))?
                        .encode(&kernels, guard.encoder(), &kv, [&q, &scores, output])
                })?;
                assert_eq!(gathered.len(), if indexed { 0 } else { count });
            }
            guard.end();
            let captures = CAPTURE_SPLIT_K
                .take()
                .ok_or_else(|| InferError::Metal("missing split-K capture".into()))?;
            let [reference, indexed] = captures.as_slice() else {
                return Err(InferError::Metal(
                    "expected two split-K dispatch pairs".into(),
                ));
            };
            // Both arms retain independent leases. Poison them before submission
            // so stale or unwritten values cannot match by accident.
            for arm in &captures {
                for (lease, len) in arm.iter().zip([slots * D, slots, slots]) {
                    assert_eq!(lease.tensor().len(), len);
                    write_f32_buffer(lease.tensor().buffer(), &vec![f32::NAN; len])?;
                }
            }
            commit_and_wait(command)?;
            let compare = |label: &str, a: &Buffer, b: &Buffer, len| -> Result<()> {
                let expected = read_f32_buffer(a, len)?;
                let actual = read_f32_buffer(b, len)?;
                for (i, (a, b)) in expected.iter().zip(&actual).enumerate() {
                    assert!(a.is_finite(), "non-finite {label}[{i}] at {visible}");
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{label}[{i}] at {visible}, keep={keep}"
                    );
                }
                Ok(())
            };
            for ((a, b), label) in reference
                .iter()
                .zip(indexed)
                .zip(["partials", "sums", "maxs"])
            {
                compare(
                    label,
                    a.tensor().buffer(),
                    b.tensor().buffer(),
                    a.tensor().len(),
                )?;
            }
            compare("context", &outputs[0], &outputs[1], HEADS * D)?;
        }
    }
    Ok(())
}
