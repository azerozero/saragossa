//! RoPE precision gates and K identity between prefill and decode.
//! These tests need a dedicated GPU phase; compilation does not run them.

use super::tests::{
    encode_legacy_rope, lease_with, read_bf16_as_f32, read_f32, LEGACY_ROPE_DECODE_KERNEL,
};
use super::*;
use crate::metal_backend::rope::create_rope_frequencies;
use crate::metal_backend::{install_verify_tree_scope, PrefillAttentionSpec, VerifyTree};
use std::rc::Rc;

const POSITIONS: [usize; 6] = [1, 5, 2051, 32_767, 131_071, 262_143];
const HEADS: usize = 2;
const ROWS: usize = 3;

#[derive(Clone, Copy, Debug)]
enum Path {
    Decode,
    Append,
    Rows,
    Tree,
    Prefill,
}

fn geometries() -> impl Iterator<Item = (usize, usize, usize, f32)> {
    [128, 256, 512].into_iter().flat_map(|head_dim| {
        // Full RoPE, partial, Gemma global (fd > rope_dims), NoPE.
        [
            (head_dim, head_dim),
            (head_dim / 2, head_dim / 2),
            (head_dim / 2, head_dim),
            (head_dim / 4, head_dim),
            (0, 0),
            (0, head_dim),
        ]
        .into_iter()
        .flat_map(move |(rope_dims, fd)| {
            [10_000.0, 1_000_000.0]
                .into_iter()
                .map(move |theta| (head_dim, rope_dims, fd, theta))
        })
    })
}

fn dims(
    head_dim: usize,
    rope_dims: usize,
    fd: usize,
    theta: f32,
    position: usize,
) -> FullAttnLayerDims {
    FullAttnLayerDims {
        hidden: HEADS * head_dim,
        q_heads: HEADS,
        kv_heads: HEADS,
        head_dim,
        attn_scalar: head_dim as f32,
        rope_dims,
        rope_frequency_dim: fd,
        position,
        window_start: 0,
        eps: 1.0e-6,
        theta,
        attn_output_gate: false,
    }
}

fn data(head_dim: usize, rows: usize) -> (Vec<f32>, Vec<f32>) {
    let mut input: Vec<f32> = (0..rows * HEADS * head_dim)
        .map(|i| ((i * 17 + 3) % 97) as f32 / 32.0 - 1.5)
        .collect();
    for row in input.chunks_exact_mut(HEADS * head_dim) {
        row[..head_dim].fill(0.0);
        row[0] = 1.0;
    }
    let weight = (0..head_dim)
        .map(|i| 0.5 + (i % 13) as f32 / 16.0)
        .collect();
    (input, weight)
}

/// Scalar RMS then independent MLX oracle, without a production table.
fn reference(input: &[f32], weight: &[f32], dims: FullAttnLayerDims) -> Vec<f32> {
    let mut out = input.to_vec();
    for head in out.chunks_exact_mut(dims.head_dim) {
        let sum = head.iter().map(|x| x * x).sum::<f32>();
        let inv_rms = 1.0 / (sum / dims.head_dim as f32 + dims.eps).sqrt();
        for (x, w) in head.iter_mut().zip(weight) {
            *x = *x * inv_rms * w;
        }
        let rotated = crate::rope::reference_rotate_half(
            head,
            dims.rope_dims,
            dims.rope_frequency_dim,
            dims.theta,
            dims.position,
        );
        head.copy_from_slice(&rotated);
    }
    out
}

fn error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn assert_precise(actual: &[f32], expected: &[f32], label: &str) {
    assert!(
        actual.iter().all(|v| v.is_finite()),
        "{label}: non-finite output"
    );
    let max_abs = error(actual, expected);
    let relative = (actual
        .iter()
        .zip(expected)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / expected
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .max(1.0e-30))
    .sqrt();
    assert!(
        max_abs < 1.0e-5 && relative < 1.0e-5,
        "{label}: max_abs={max_abs:e}, relative={relative:e}"
    );
}

fn prefill_spec(dims: FullAttnLayerDims, rows: usize) -> PrefillAttentionSpec {
    PrefillAttentionSpec {
        seq: rows,
        hidden_dim: dims.hidden,
        q_heads: dims.q_heads,
        kv_heads: dims.kv_heads,
        head_dim: dims.head_dim,
        rope_dims: dims.rope_dims,
        rope_frequency_dim: dims.rope_frequency_dim,
        rope_theta: dims.theta,
        attn_scalar: dims.attn_scalar,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: dims.eps,
    }
}

fn gpu_state() -> Result<DecodeResidentState> {
    tests::try_state()?.ok_or_else(|| InferError::Metal("RoPE test: GPU required".to_string()))
}

fn check_path(path: Path) -> Result<()> {
    let state = gpu_state()?;
    let executor = if matches!(path, Path::Prefill) {
        Some(MetalExecutor::new()?)
    } else {
        None
    };
    let legacy = kernels::compile_kernel(
        state.device(),
        LEGACY_ROPE_DECODE_KERNEL,
        "rms_norm_rope_heads_decode_f32",
    )?;
    let mut legacy_long_error = 0.0_f32;
    for (head_dim, rope_dims, fd, theta) in geometries() {
        let frequencies = create_rope_frequencies(state.device(), theta, fd)?;
        let rows = if matches!(path, Path::Rows | Path::Tree | Path::Prefill) {
            ROWS
        } else {
            1
        };
        let width = HEADS * head_dim;
        let (input, weight) = data(head_dim, rows);
        let input_gpu = lease_with(&state, &input)?;
        let weight_gpu = lease_with(&state, &weight)?;
        let output = state.scratch().lease(rows * width, GpuElement::F32)?;
        let old_output = state.scratch().lease(width, GpuElement::F32)?;
        for position in POSITIONS {
            // The requested position also appears on a non-zero row,
            // to test the offset addition and the tree depths.
            let base = position - usize::from(rows > 1);
            let dims = dims(head_dim, rope_dims, fd, theta, base);
            assert_eq!(frequencies.length(), (fd / 2).max(1) as u64 * 4);
            let mut kv = state.full_attention(1, HEADS, HEADS, head_dim, false)?;
            let command = state.queue().new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            match path {
                Path::Decode => state.encode_rms_norm_rope_decode(
                    encoder,
                    input_gpu.tensor().buffer(),
                    Some(weight_gpu.tensor().buffer()),
                    output.tensor().buffer(),
                    HEADS,
                    head_dim,
                    rope_dims,
                    &frequencies,
                    base,
                    dims.eps,
                )?,
                Path::Append => {
                    let hit = crate::runtime_flags::with_rope_append_kv_override(true, || {
                        kv.encode_rope_append_kv(
                            encoder,
                            input_gpu.tensor().buffer(),
                            0,
                            Some(weight_gpu.tensor().buffer()),
                            input_gpu.tensor().buffer(),
                            0,
                            &dims,
                            &frequencies,
                        )
                    })?;
                    assert!(hit, "fused append expected");
                }
                Path::Rows | Path::Tree => {
                    let tree = if matches!(path, Path::Tree) {
                        Some(Rc::new(VerifyTree::new(
                            &[0, 0, 0],
                            &[0, 1, 1],
                            &[1, 3, 5],
                        )?))
                    } else {
                        None
                    };
                    let _scope = tree.map(install_verify_tree_scope);
                    state.encode_rms_norm_rope_decode_rows(
                        encoder,
                        state.rows_kernels()?,
                        input_gpu.tensor().buffer(),
                        0,
                        width,
                        Some(weight_gpu.tensor().buffer()),
                        output.tensor().buffer(),
                        width,
                        HEADS,
                        head_dim,
                        rope_dims,
                        &frequencies,
                        base,
                        rows,
                        dims.eps,
                    )?;
                }
                Path::Prefill => executor
                    .as_ref()
                    .expect("invariant: prefill executor created")
                    .encode_rms_norm_rope_heads(
                        encoder,
                        input_gpu.tensor().buffer(),
                        weight_gpu.tensor().buffer(),
                        output.tensor().buffer(),
                        prefill_spec(dims, rows),
                        HEADS,
                        base,
                    )?,
            }
            encode_legacy_rope(
                encoder,
                &legacy,
                input_gpu.tensor(),
                weight_gpu.tensor(),
                old_output.tensor(),
                &dims,
            )?;
            encoder.end_encoding();
            commit_and_wait(command)?;
            let actual = if matches!(path, Path::Append) {
                read_f32(kv.keys())
            } else {
                read_f32(output.tensor())
            };
            for row in 0..rows {
                let offset = if matches!(path, Path::Tree) {
                    usize::from(row > 0)
                } else {
                    row
                };
                let expected = reference(
                    &input[row * width..(row + 1) * width],
                    &weight,
                    FullAttnLayerDims {
                        position: base + offset,
                        ..dims
                    },
                );
                let label = format!(
                    "{path:?} d={head_dim} rd={rope_dims} fd={fd} θ={theta} pos={} row={row}",
                    base + offset
                );
                assert_precise(&actual[row * width..(row + 1) * width], &expected, &label);
                for head in 0..HEADS {
                    let start = row * width + head * head_dim;
                    let expected_start = head * head_dim;
                    let half = fd / 2;
                    for col in 0..head_dim {
                        let active =
                            col < rope_dims / 2 || (col >= half && col < half + rope_dims / 2);
                        if !active {
                            assert_precise(
                                &actual[start + col..start + col + 1],
                                &expected[expected_start + col..expected_start + col + 1],
                                &label,
                            );
                        }
                    }
                }
                if row == 0 && position >= 32_767 {
                    legacy_long_error =
                        legacy_long_error.max(error(&read_f32(old_output.tensor()), &expected));
                }
            }
        }
    }
    assert!(
        legacy_long_error > 1.0e-4,
        "legacy witness insensitive: {legacy_long_error:e}"
    );
    Ok(())
}

#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn rope_decode_matches_common_cpu_at_long_positions() -> Result<()> {
    check_path(Path::Decode)
}

#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn rope_append_matches_common_cpu_at_long_positions() -> Result<()> {
    check_path(Path::Append)
}

#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn rope_rows_matches_common_cpu_at_long_positions() -> Result<()> {
    check_path(Path::Rows)?;
    check_path(Path::Tree)
}

#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn rope_prefill_matches_common_cpu_at_long_positions() -> Result<()> {
    check_path(Path::Prefill)
}

/// The same raw inputs go through RMSNorm+RoPE only, with no QKV or
/// attention. For pos + offset < 2^24, the f32 integer addition of the
/// prefill and the integer conversion of the decode are exact: K must be
/// identical in f32, then after the GPU conversion to bf16.
#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn rope_prefill_and_decode_keys_are_bit_identical() -> Result<()> {
    let state = gpu_state()?;
    let executor = MetalExecutor::new()?;
    for (head_dim, rope_dims, fd, theta) in geometries() {
        let frequencies = create_rope_frequencies(state.device(), theta, fd)?;
        let width = HEADS * head_dim;
        let (input, weight) = data(head_dim, ROWS);
        let input_gpu = lease_with(&state, &input)?;
        let weight_gpu = lease_with(&state, &weight)?;
        let prefill = state.scratch().lease(ROWS * width, GpuElement::F32)?;
        let decode = (0..ROWS)
            .map(|_| state.scratch().lease(width, GpuElement::F32))
            .collect::<Result<Vec<_>>>()?;
        for position in POSITIONS {
            let base = position - 1;
            assert!(
                base + ROWS - 1 < 1 << 24,
                "invariant: positions exactly representable in f32"
            );
            let dims = dims(head_dim, rope_dims, fd, theta, base);
            let mut prefill_kv =
                state.full_attention_bf16_for_test(ROWS, HEADS, HEADS, head_dim)?;
            let mut decode_kv = state.full_attention_bf16_for_test(ROWS, HEADS, HEADS, head_dim)?;
            let command = state.queue().new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            executor.encode_rms_norm_rope_heads(
                encoder,
                input_gpu.tensor().buffer(),
                weight_gpu.tensor().buffer(),
                prefill.tensor().buffer(),
                prefill_spec(dims, ROWS),
                HEADS,
                base,
            )?;
            for (row, output) in decode.iter().enumerate() {
                let offset = (row * width * std::mem::size_of::<f32>()) as u64;
                state.encode_rms_norm_rope_decode_with_offset(
                    encoder,
                    input_gpu.tensor().buffer(),
                    offset,
                    Some(weight_gpu.tensor().buffer()),
                    output.tensor().buffer(),
                    HEADS,
                    head_dim,
                    rope_dims,
                    &frequencies,
                    base + row,
                    dims.eps,
                )?;
                prefill_kv.encode_append_kv_with_offsets(
                    encoder,
                    prefill.tensor().buffer(),
                    offset,
                    input_gpu.tensor().buffer(),
                    offset,
                )?;
                decode_kv.encode_append_kv_with_offsets(
                    encoder,
                    output.tensor().buffer(),
                    0,
                    input_gpu.tensor().buffer(),
                    offset,
                )?;
            }
            encoder.end_encoding();
            commit_and_wait(command)?;
            let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let prefill_bits = bits(read_f32(prefill.tensor()));
            let decode_bits = decode
                .iter()
                .flat_map(|x| bits(read_f32(x.tensor())))
                .collect::<Vec<_>>();
            let label = format!("d={head_dim} rd={rope_dims} fd={fd} θ={theta} pos={position}");
            assert_eq!(prefill_bits, decode_bits, "{label}: K f32");
            assert_eq!(
                bits(read_bf16_as_f32(prefill_kv.keys())),
                bits(read_bf16_as_f32(decode_kv.keys())),
                "{label}: K bf16"
            );
        }
    }
    Ok(())
}

/// Without QK-norm (Llama, Mistral), a missing norm reduces the decode kernels
/// and rows to RoPE alone: same gate as the normed rotation.
#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn rope_only_rotates_without_norm() -> Result<()> {
    let state = gpu_state()?;
    let (head_dim, theta) = (128, 1.0e6);
    let frequencies = create_rope_frequencies(state.device(), theta, head_dim)?;
    let width = HEADS * head_dim;
    let (input, _) = data(head_dim, ROWS);
    let input_gpu = lease_with(&state, &input)?;
    let decode = state.scratch().lease(width, GpuElement::F32)?;
    let rows = state.scratch().lease(ROWS * width, GpuElement::F32)?;
    for position in POSITIONS {
        let base = position - 1;
        let command = state.queue().new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        state.encode_rms_norm_rope_decode(
            encoder,
            input_gpu.tensor().buffer(),
            None,
            decode.tensor().buffer(),
            HEADS,
            head_dim,
            head_dim,
            &frequencies,
            base,
            1.0e-6,
        )?;
        state.encode_rms_norm_rope_decode_rows(
            encoder,
            state.rows_kernels()?,
            input_gpu.tensor().buffer(),
            0,
            width,
            None,
            rows.tensor().buffer(),
            width,
            HEADS,
            head_dim,
            head_dim,
            &frequencies,
            base,
            ROWS,
            1.0e-6,
        )?;
        encoder.end_encoding();
        commit_and_wait(command)?;
        let actual = read_f32(rows.tensor());
        for row in 0..ROWS {
            let expected: Vec<f32> = input[row * width..(row + 1) * width]
                .chunks_exact(head_dim)
                .flat_map(|head| {
                    crate::rope::reference_rotate_half(head, head_dim, head_dim, theta, base + row)
                })
                .collect();
            let label = format!("RoPE only pos={} row={row}", base + row);
            assert_precise(&actual[row * width..(row + 1) * width], &expected, &label);
            if row == 0 {
                assert_precise(&read_f32(decode.tensor()), &expected, &label);
            }
        }
    }
    Ok(())
}

/// RoPE alone on llama3 tables (Llama 3.2 1B d64 ×32, Llama 3.1 8B d128 ×8):
/// the decode and row kernels read the scaled table of the Metal cache, around the
/// original context 8192 and at long positions. The cache separates
/// entries by factor and returns the same handle for the same key.
#[test]
#[ignore = "Metal GPU required: fails explicitly without a device"]
fn rope_only_llama3_tables_rotate_at_long_positions() -> Result<()> {
    use crate::rope::{inv_freq_scaled, Llama3RopeScaling};
    let state = gpu_state()?;
    let executor = MetalExecutor::new()?;
    let theta = 500_000.0;
    let llama3 = |factor| Llama3RopeScaling {
        factor,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192.0,
    };
    let x32 = executor.rope_frequencies_scaled(theta, 64, Some(llama3(32.0)))?;
    let x8 = executor.rope_frequencies_scaled(theta, 64, Some(llama3(8.0)))?;
    let plain = executor.rope_frequencies_scaled(theta, 64, None)?;
    assert_eq!(
        executor
            .rope_frequencies_scaled(theta, 64, Some(llama3(32.0)))?
            .gpu_address(),
        x32.gpu_address(),
        "same key, same table"
    );
    let read = |buffer: &metal::Buffer| crate::metal_backend::read_f32_buffer(buffer, 32);
    let (t32, t8, t1) = (read(&x32)?, read(&x8)?, read(&plain)?);
    assert_eq!(t32, inv_freq_scaled(64, theta, Some(llama3(32.0))));
    assert_eq!(t8, inv_freq_scaled(64, theta, Some(llama3(8.0))));
    assert_eq!(t1, inv_freq_scaled(64, theta, None));
    assert_ne!(t32, t8, "cache keys separated by factor");
    for (head_dim, factor) in [(64, 32.0), (128, 8.0)] {
        let scaling = llama3(factor);
        let table = inv_freq_scaled(head_dim, theta, Some(scaling));
        let base = inv_freq_scaled(head_dim, theta, None);
        // Bands: high frequencies intact (to the ulp of `powf`), low ones
        // divided by the factor, interpolated in between.
        let (mut high, mut low, mut mid) = (0, 0, 0);
        for (&scaled, &plain) in table.iter().zip(&base) {
            let ratio = plain / scaled;
            if (ratio - 1.0).abs() < 1.0e-6 {
                high += 1;
            } else if (ratio - factor).abs() < 1.0e-4 * factor {
                low += 1;
            } else {
                assert!(ratio > 1.0 && ratio < factor, "d{head_dim} ratio {ratio}");
                mid += 1;
            }
        }
        assert!(
            high > 0 && low > 0 && mid > 0,
            "d{head_dim}: {high}/{mid}/{low}"
        );
        let frequencies = executor.rope_frequencies_scaled(theta, head_dim, Some(scaling))?;
        let width = HEADS * head_dim;
        let (input, _) = data(head_dim, ROWS);
        let input_gpu = lease_with(&state, &input)?;
        let decode = state.scratch().lease(width, GpuElement::F32)?;
        let rows = state.scratch().lease(ROWS * width, GpuElement::F32)?;
        for start in [8190_usize, 8191, 8192, 32_767, 131_071] {
            let command = state.queue().new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            state.encode_rms_norm_rope_decode(
                encoder,
                input_gpu.tensor().buffer(),
                None,
                decode.tensor().buffer(),
                HEADS,
                head_dim,
                head_dim,
                &frequencies,
                start,
                1.0e-6,
            )?;
            state.encode_rms_norm_rope_decode_rows(
                encoder,
                state.rows_kernels()?,
                input_gpu.tensor().buffer(),
                0,
                width,
                None,
                rows.tensor().buffer(),
                width,
                HEADS,
                head_dim,
                head_dim,
                &frequencies,
                start,
                ROWS,
                1.0e-6,
            )?;
            encoder.end_encoding();
            commit_and_wait(command)?;
            let actual = read_f32(rows.tensor());
            for row in 0..ROWS {
                let position = start + row;
                let rotate = |table: &[f32]| -> Vec<f32> {
                    input[row * width..(row + 1) * width]
                        .chunks_exact(head_dim)
                        .flat_map(|head| {
                            let mut out = head.to_vec();
                            let half = head_dim / 2;
                            for (pair, &frequency) in table.iter().enumerate() {
                                let (sin, cos) = (position as f32 * frequency).sin_cos();
                                out[pair] = head[pair] * cos - head[pair + half] * sin;
                                out[pair + half] = head[pair] * sin + head[pair + half] * cos;
                            }
                            out
                        })
                        .collect()
                };
                let expected = rotate(&table);
                let label = format!("llama3 d{head_dim} ×{factor} pos={position}");
                let got = &actual[row * width..(row + 1) * width];
                assert_precise(got, &expected, &label);
                if row == 0 {
                    assert_precise(&read_f32(decode.tensor()), &expected, &label);
                }
                // Witness: the unscaled table clearly differs at these positions.
                assert!(error(got, &rotate(&base)) > 1.0e-3, "{label}: witness");
            }
        }
    }
    Ok(())
}
