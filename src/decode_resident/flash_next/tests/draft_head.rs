use super::*;
use crate::decode_resident::flash_next::draft_head::DraftHead;
use crate::metal_backend::read_u32_buffer;
use crate::quantization::{bf16_value, quantize_affine_bitstream_bf16};
use crate::qwen4_generation::draft_vocab::{DraftVocab, GROUP, HIDDEN};

fn native_weight(
    executor: &MetalExecutor,
    rng: &mut DeterministicF32,
) -> Result<MetalLinearWeightBuffers> {
    let rows = 512;
    let groups = HIDDEN / GROUP;
    let packed_cols = HIDDEN * 6 / 32;
    let mut packed = vec![0; rows * packed_cols];
    let mut scales = vec![0; rows * groups];
    let mut biases = vec![0; rows * groups];
    // Six-bit codes straddle u32 boundaries in the native format.
    quantize_affine_bitstream_bf16(
        &rng.fill(rows * HIDDEN, -0.1, 0.1),
        HIDDEN,
        GROUP,
        6,
        &mut packed,
        &mut scales,
        &mut biases,
    )?;
    let plane = |values: Vec<u16>| {
        Tensor::from_vec(
            vec![rows, groups],
            values.into_iter().map(bf16_value).collect(),
        )
    };
    let weight = AffineQuantizedTensor::new(
        &[rows, packed_cols],
        packed,
        plane(scales)?,
        plane(biases)?,
        GROUP,
        6,
    )?;
    executor.resolve_linear_weight_buffers(&LinearWeight::AffineQuantized(weight), "draft_u6")
}

#[test]
#[ignore = "synthetic Metal: compact u6 projection and GPU argmax"]
fn native_u6_subset_matches_masked_logits() -> Result<()> {
    let executor = MetalExecutor::new()?;
    let queue = executor.device().new_command_queue();
    let mut rng = DeterministicF32::new(0x6416_0326);
    let full = native_weight(&executor, &mut rng)?;
    let ids = (0..256).rev().map(|id| id * 2 + 1).collect();
    let compact = DraftHead::gather(&executor, &full, DraftVocab::from_ranked(ids, 512, 511)?)?;
    for rows in [1, 8] {
        let input = buffer(&executor, &rng.fill(rows * HIDDEN, -1.0, 1.0));
        let logits = zeros(&executor, 512 * rows);
        let subset = zeros(&executor, 256 * rows);
        let index = zeros(&executor, 1);
        let command = queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        let mut owned = Vec::new();
        for (weight, output) in [(&full, &logits), (&compact.weight, &subset)] {
            executor.encode_matmul_weight_buffers(
                encoder,
                &input,
                rows,
                HIDDEN,
                weight,
                output,
                rows == 1,
            )?;
        }
        if rows == 1 {
            executor.encode_lm_head_argmax_buffers(
                encoder,
                &mut owned,
                &input,
                &compact.weight,
                &index,
                HIDDEN,
            )?;
        }
        encoder.end_encoding();
        commit_and_wait(command)?;
        let logits = read_f32_buffer(&logits, rows * 512)?;
        let subset = read_f32_buffer(&subset, rows * 256)?;
        for (row, actual) in subset.chunks_exact(256).enumerate() {
            for (local, &value) in actual.iter().enumerate() {
                let global = compact.global(local as u32)? as usize;
                assert_eq!(global, 2 * local + 1);
                assert_eq!(value.to_bits(), logits[512 * row + global].to_bits());
            }
        }
        if rows == 1 {
            let expected = (1..512)
                .step_by(2)
                .reduce(|a, b| if logits[b] > logits[a] { b } else { a })
                .expect("invariant: the odd-ID subset is nonempty");
            let local = read_u32_buffer(&index, 1)?[0];
            assert_eq!(compact.global(local)? as usize, expected);
        }
    }
    Ok(())
}
