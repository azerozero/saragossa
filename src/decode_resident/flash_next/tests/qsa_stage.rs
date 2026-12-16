//! Card 40 G0: synthetic pass-1 parity, run explicitly under the GPU lock.

use super::*;
use crate::decode_resident::flash_next::set_value;
use crate::runtime_flags::{with_qwen4_prefill_fast, with_qwen4_qsa_stage};
use metal::MTLSize;

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const D: usize = 256;
const COMPRESS: usize = 4;
const GUARD: u32 = 0x7fc0_dead;
const GUARD_LEN: usize = 32;

struct Pass1Case<'a> {
    q: &'a Buffer,
    keys: &'a Buffer,
    values: &'a Buffer,
    selected: &'a Buffer,
    rows: usize,
    keep: usize,
    visible: usize,
    blocks: usize,
}

fn pass1(
    executor: &MetalExecutor,
    kernels: &FlashNextKernels,
    case: &Pass1Case<'_>,
    staged: bool,
    fast: bool,
) -> Result<[Vec<f32>; 3]> {
    let slots = case.rows * HEADS * case.blocks;
    let lengths = [slots * D, slots, slots];
    let outputs = lengths.map(|len| {
        let guarded = vec![f32::from_bits(GUARD); len + 2 * GUARD_LEN];
        buffer(executor, &guarded)
    });
    let queue = executor.device().new_command_queue();
    let command = queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    // Exercise the production selector with FAST both off and on, without
    // mutating process environment or its cached flags.
    with_qwen4_prefill_fast(fast, || {
        with_qwen4_qsa_stage(staged, || {
            let pipeline = kernels.attention_indexed_rows(D, HEADS / KV_HEADS);
            let expected = if staged {
                kernels
                    .attention_indexed_staged
                    .as_ref()
                    .expect("invariant: G0 compiled the staged pipeline")
            } else {
                &kernels.attention_indexed
            };
            assert!(std::ptr::eq(pipeline, expected), "staged={staged}");
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(case.q), 0);
            encoder.set_buffer(1, Some(case.keys), 0);
            encoder.set_buffer(2, Some(case.values), 0);
            for (index, output) in outputs.iter().enumerate() {
                encoder.set_buffer(
                    (3 + index) as u64,
                    Some(output),
                    (GUARD_LEN * std::mem::size_of::<f32>()) as u64,
                );
            }
            set_value(
                encoder,
                6,
                &[
                    HEADS as u32,
                    KV_HEADS as u32,
                    case.visible as u32,
                    case.blocks as u32,
                ],
            );
            encoder.set_buffer(7, Some(case.selected), 0);
            set_value(encoder, 8, &[case.keep as u32, COMPRESS as u32]);
            encoder.dispatch_thread_groups(
                MTLSize::new(KV_HEADS as u64, case.blocks as u64, case.rows as u64),
                MTLSize::new(32, (HEADS / KV_HEADS) as u64, 1),
            );
        });
    });
    encoder.end_encoding();
    commit_and_wait(command)?;
    let mut result = [
        read_f32_buffer(&outputs[0], lengths[0] + 2 * GUARD_LEN)?,
        read_f32_buffer(&outputs[1], lengths[1] + 2 * GUARD_LEN)?,
        read_f32_buffer(&outputs[2], lengths[2] + 2 * GUARD_LEN)?,
    ];
    for (values, len) in result.iter_mut().zip(lengths) {
        assert!(
            values[..GUARD_LEN]
                .iter()
                .chain(&values[GUARD_LEN + len..])
                .all(|v| v.to_bits() == GUARD),
            "pass 1 wrote outside its output: staged={staged}, rows={}, keep={}",
            case.rows,
            case.keep
        );
        // Empty splits have zero partials/sums and -inf maxima, never NaN.
        assert!(
            values[GUARD_LEN..GUARD_LEN + len]
                .iter()
                .all(|v| !v.is_nan()),
            "pass 1 left unwritten or NaN outputs: staged={staged}"
        );
        values.truncate(GUARD_LEN + len);
        drop(values.drain(..GUARD_LEN));
    }
    assert!(result[1].iter().any(|&sum| sum > 0.0));
    Ok(result)
}

#[test]
#[ignore = "G0 GPU oracle; run only under the orchestrator's gpulock"]
fn qwen4_qsa_stage_pass1_g0_bitwise() -> Result<()> {
    // Fail explicitly when Metal is unavailable; an unrun oracle is not a pass.
    let executor = MetalExecutor::new()?;
    let kernels = with_qwen4_qsa_stage(true, || FlashNextKernels::new(executor.device()))?;
    let staged = kernels
        .attention_indexed_staged
        .as_ref()
        .expect("invariant: G0 enabled staging during pipeline construction");
    assert!(staged.static_threadgroup_memory_length() <= 16 * 1024);
    with_qwen4_qsa_stage(true, || {
        for (d, gqa) in [(128, 8), (256, 4)] {
            assert!(std::ptr::eq(
                kernels.attention_indexed_rows(d, gqa),
                &kernels.attention_indexed
            ));
        }
    });

    let mut rng = DeterministicF32::new(0x0040_a001);
    let base_visible = 32 * 1024;
    let capacity = base_visible + 3 + 63;
    let keys = buffer(&executor, &rng.fill(capacity * KV_HEADS * D, -2.0, 2.0));
    let values = buffer(&executor, &rng.fill(capacity * KV_HEADS * D, -3.0, 3.0));
    for rows in [1, 31, 64] {
        let q = buffer(&executor, &rng.fill(rows * HEADS * D, -2.0, 2.0));
        // 2048 selected tokens plus tails, and both neighboring block counts
        // to exercise incomplete stages. keep=1 also leaves empty splits.
        for keep in [1, 511, 512, 513] {
            for tail in 0..COMPRESS {
                let visible = base_visible + tail;
                let chosen: Vec<u32> = (0..rows)
                    .flat_map(|row| {
                        let complete = (visible + row) / COMPRESS;
                        // Sorted, scattered, row-dependent selections: exercise
                        // gathers near both ends of a 32k cache and both KV heads.
                        (0..keep).map(move |block| {
                            (block * (complete - 1) / keep + row % 2) as u32
                        })
                    })
                    .collect();
                let selected = executor.device().new_buffer_with_data(
                    chosen.as_ptr().cast(),
                    std::mem::size_of_val(chosen.as_slice()) as u64,
                    MTLResourceOptions::StorageModeShared,
                );
                // 32 is the Qwen4 default; 64 also checks a different split
                // assignment without depending on the process's split-K flag.
                for blocks in [32, 64] {
                    let case = Pass1Case {
                        q: &q,
                        keys: &keys,
                        values: &values,
                        selected: &selected,
                        rows,
                        keep,
                        visible,
                        blocks,
                    };
                    for fast in [false, true] {
                        let old = pass1(&executor, &kernels, &case, false, fast)?;
                        let new = pass1(&executor, &kernels, &case, true, fast)?;
                        for ((label, expected), actual) in ["partials", "sums", "maxs"]
                            .into_iter()
                            .zip(&old)
                            .zip(&new)
                        {
                            assert_eq!(actual.len(), expected.len());
                            for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "{label}[{i}]: rows={rows}, selected={}, tail={tail}, blocks={blocks}, fast={fast}",
                                    keep * COMPRESS
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
