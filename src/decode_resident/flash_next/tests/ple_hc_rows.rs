//! Synthetic scan oracles for FAST PLE batching and HC elementwise fusion.
//! Missing Metal on Apple Silicon fails these tests. Only machines without
//! Apple Silicon and a Metal device may skip; pipeline and execution errors fail.

use super::*;
use crate::decode_resident::flash_next::hc::{
    encode_hc_combine_norm_rows, encode_hc_combine_rows_contig, encode_hc_mix_rows_contig,
    encode_hc_mix_rows_contig_fast, hc_combine_norm_supported, HcRowsScratch, DOWN_CHUNKS,
    INJECT_CHUNKS,
};
use crate::decode_resident::flash_next::ple::{encode_ple_at, encode_ple_rows, PleRowsScratch};
use crate::metal_backend::{post_dispatch_barrier, with_fast_matmuls, with_row_exact_matmuls};
use crate::qwen4_exp::ngram::NgramContext;

fn card_executor() -> Result<Option<MetalExecutor>> {
    match executor()? {
        None if cfg!(target_arch = "aarch64") => Err(InferError::Metal(
            "card 30: no Metal device on Apple Silicon; GPU oracle did not run".into(),
        )),
        other => Ok(other),
    }
}

fn assert_bits(got: &[f32], expected: &[f32], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{label}[{i}]: {a} != {b}");
    }
}

fn compare(got: &[f32], expected: &[f32], exact: bool, label: &str) {
    if exact {
        assert_bits(got, expected, label);
    } else {
        let (relative, max) = relative_error(got, expected);
        assert!(
            relative <= 2.0e-2 && max <= 5.0e-2,
            "{label}: relative {relative}, max {max}"
        );
    }
}

pub(super) fn row_scratch(executor: &MetalExecutor, rows: usize, dims: HcDims) -> HcRowsScratch {
    HcRowsScratch {
        normed: zeros(executor, rows * dims.width()),
        normed_bf16: None,
        low: zeros(executor, rows * dims.lowrank),
        up: zeros(executor, rows * dims.width()),
        inject: zeros(executor, rows * dims.hc * INJECT_CHUNKS),
        down_partial: zeros(executor, rows * dims.lowrank * DOWN_CHUNKS),
    }
}

/// A single nonzero per output makes projection accumulation exact at every
/// batch size. The nonlinear PLE tail still sees nontrivial synthetic values.
fn selector_weight(
    executor: &MetalExecutor,
    output: usize,
    input: usize,
) -> Result<MetalLinearWeightBuffers> {
    let mut values = vec![0.0; output * input];
    for r in 0..output {
        values[r * input + r % input] = 1.0;
    }
    executor.resolve_linear_weight_buffers(
        &LinearWeight::Dense(Tensor::from_vec(vec![output, input], values)?),
        "ple_rows_selector",
    )
}

/// Full batched PLE versus the current per-row scan, including captures of
/// every ring slot. Chunk lengths cross both the conv span and GEMM thresholds;
/// the same allocation is reused with alternating input slots and short tails.
#[test]
fn ple_rows_match_scan_outputs_states_and_captures() -> Result<()> {
    let Some(executor) = card_executor()? else {
        return Ok(());
    };
    let mut kernels = FlashNextKernels::new(executor.device())?;
    assert!(kernels.fast_prefill().is_err());
    kernels.prepare_fast_prefill(executor.device())?;
    for (hidden, hc, affine, kernel, start) in [
        (37, 3, false, 4, 0),
        (256, 4, true, 4, 5),
        (2560, 4, false, 4, 0),
        (256, 4, false, 1, 0),
    ] {
        let dims = HcDims {
            hidden,
            hc,
            lowrank: 64,
            eps: 1.0e-6,
        };
        check_ple_scan(&executor, &kernels, dims, affine, kernel, start, true)?;
    }
    // Quantized FAST GEMMs may round their operands and change the reduction
    // order. This oracle bounds the drift; it does not assert FAST identity.
    for affine in [false, true] {
        let dims = HcDims {
            hidden: 2560,
            hc: 4,
            lowrank: 320,
            eps: 1.0e-6,
        };
        check_ple_scan(&executor, &kernels, dims, affine, 4, 5, false)?;
    }
    Ok(())
}

fn check_ple_scan(
    executor: &MetalExecutor,
    kernels: &FlashNextKernels,
    dims: HcDims,
    affine: bool,
    kernel: usize,
    start: usize,
    exact: bool,
) -> Result<()> {
    let chunks = [2, 7, 3, 33, 1, 16];
    let tokens = chunks.iter().sum::<usize>();
    let ple_dim = if exact { 256 } else { dims.hidden };
    let (width, dilation, max_rows) = (dims.width(), 3, 33);
    let mut rng = DeterministicF32::new(0x3091_e000);
    let (key_proj, value_proj) = if exact {
        (
            selector_weight(executor, width, ple_dim)?,
            selector_weight(executor, dims.hidden, ple_dim)?,
        )
    } else {
        (
            u8_weight(executor, &mut rng, width, ple_dim, 0.02)?.0,
            u8_weight(executor, &mut rng, dims.hidden, ple_dim, 0.02)?.0,
        )
    };
    let lut: Vec<f32> = (0..=255_u8)
        .map(|b| crate::safetensor::f8_e4m3_to_f32(b).map_or(f32::NAN, |v| v / 256.0))
        .collect();
    let bytes: Vec<u8> = (0..tokens * ple_dim)
        .map(|i| {
            let b = ((i * 37 + i / ple_dim * 11) % 256) as u8;
            if b & 0x7f == 0x7f {
                0x80
            } else {
                b
            }
        })
        .collect();
    let embedding: Vec<f32> = bytes.iter().map(|&b| lut[usize::from(b)]).collect();
    let input_bytes = (ple_dim * if affine { 4 } else { 1 }) as u64;
    let weights = PleWeights {
        key_proj,
        value_proj,
        norm_key: buffer(executor, &rng.fill(width, -0.2, 0.2)),
        norm_query: buffer(executor, &rng.fill(width, -0.2, 0.2)),
        norm_conv: buffer(executor, &rng.fill(width, -0.2, 0.2)),
        conv: buffer(executor, &rng.fill(width * kernel, -0.2, 0.2)),
        lut: (!affine).then(|| buffer(executor, &lut)),
        kernel,
        dilation,
        ple_dim,
    };
    let single = PleRowsScratch::new(executor, 1, dims, ple_dim, input_bytes);
    let batch = PleRowsScratch::new(executor, max_rows, dims, ple_dim, input_bytes);
    assert_eq!(
        batch.allocated_bytes(),
        PleRowsScratch::bytes(max_rows, dims, ple_dim, input_bytes)
    );
    let span = (kernel - 1) * dilation;
    let ring_len = span * width;
    let initial = rng.fill(ring_len.max(1), -0.5, 0.5);
    let state = || PleState {
        bytes: single.input[0].clone(),
        ring: buffer(executor, &initial),
        context: NgramContext::new(3, 0),
        step: start,
    };
    let mut reference = state();
    let mut batched = state();
    let h_all = rng.fill(tokens * width, -1.0, 1.0);
    let queue = executor.device().new_command_queue();
    let mut offset = 0;
    for (chunk, rows) in chunks.into_iter().enumerate() {
        let slot = chunk % 2;
        if affine {
            crate::metal_backend::write_f32_buffer(
                &batch.input[slot],
                &embedding[offset * ple_dim..(offset + rows) * ple_dim],
            )?;
        } else {
            crate::metal_backend::write_u8_buffer(
                &batch.input[slot],
                &bytes[offset * ple_dim..(offset + rows) * ple_dim],
            )?;
        }
        let h = buffer(executor, &h_all[offset * width..(offset + rows) * width]);
        let got = zeros(executor, rows * width);
        let want = zeros(executor, rows * width);
        let captures = zeros(executor, (rows * ring_len).max(1));
        let reference_captures = zeros(executor, (rows * ring_len).max(1));
        // Each scalar dispatch reads immutable bytes until the command ends.
        let inputs: Vec<_> = (offset..offset + rows)
            .map(|r| {
                if affine {
                    buffer(executor, &embedding[r * ple_dim..(r + 1) * ple_dim])
                } else {
                    executor.device().new_buffer_with_data(
                        bytes[r * ple_dim..(r + 1) * ple_dim].as_ptr().cast(),
                        ple_dim as u64,
                        MTLResourceOptions::StorageModeShared,
                    )
                }
            })
            .collect();
        let command = queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        with_row_exact_matmuls(|| -> Result<()> {
            for (r, input) in inputs.iter().enumerate() {
                encode_ple_at(
                    kernels,
                    executor,
                    encoder,
                    &weights,
                    &mut reference,
                    input,
                    &single.work,
                    dims,
                    &h,
                    &want,
                    (r * width * 4) as u64,
                )?;
                if ring_len > 0 {
                    executor.encode_copy_with_offsets(
                        encoder,
                        &reference.ring,
                        0,
                        &reference_captures,
                        (r * ring_len * 4) as u64,
                        ring_len,
                    )?;
                    post_dispatch_barrier(encoder);
                }
            }
            with_fast_matmuls(true, || {
                encode_ple_rows(
                    kernels,
                    executor,
                    encoder,
                    &weights,
                    &mut batched,
                    &batch.input[slot],
                    &batch,
                    dims,
                    rows,
                    &h,
                    &got,
                    Some(&captures),
                    None,
                )
            })
        })?;
        encoder.end_encoding();
        commit_and_wait(command)?;
        compare(
            &read_f32_buffer(&got, rows * width)?,
            &read_f32_buffer(&want, rows * width)?,
            exact,
            "PLE outputs",
        );
        compare(
            &read_f32_buffer(&batched.ring, ring_len.max(1))?,
            &read_f32_buffer(&reference.ring, ring_len.max(1))?,
            exact,
            "PLE final ring",
        );
        compare(
            &read_f32_buffer(&captures, (rows * ring_len).max(1))?,
            &read_f32_buffer(&reference_captures, (rows * ring_len).max(1))?,
            exact,
            "PLE captures",
        );
        assert_eq!(batched.step, reference.step);
        assert_eq!(batched.step, start + offset + rows);
        offset += rows;
    }
    Ok(())
}

/// Fused residuals, next-site norms, mixed branch inputs and injection state
/// must retain every bit of the old row kernels. Includes non-four-stream
/// shapes, partial SIMD groups, the four-register boundary and no-next-norm
/// sites (PLE boundary and final layer).
#[test]
fn hc_combine_norm_and_local_mix_match_reference_bits() -> Result<()> {
    let Some(executor) = card_executor()? else {
        return Ok(());
    };
    let mut kernels = FlashNextKernels::new(executor.device())?;
    assert!(kernels.fast_prefill().is_err());
    kernels.prepare_fast_prefill(executor.device())?;
    let mut rng = DeterministicF32::new(0x304c_0004);
    for (hidden, hc, rows) in [(37, 3, 3), (1025, 4, 7), (2560, 4, 2), (4096, 1, 1)] {
        let dims = HcDims {
            hidden,
            hc,
            lowrank: 64,
            eps: 1.0e-6,
        };
        assert!(hc_combine_norm_supported(dims));
        let width = dims.width();
        let weights = HcWeights {
            norm: buffer(&executor, &rng.fill(width, -0.2, 0.2)),
            down: executor.resolve_linear_weight_buffers(
                &LinearWeight::Dense(Tensor::from_vec(
                    vec![dims.lowrank, width],
                    rng.fill(dims.lowrank * width, -0.01, 0.01),
                )?),
                "hc_rows_down",
            )?,
            up: executor.resolve_linear_weight_buffers(
                &LinearWeight::Dense(Tensor::from_vec(
                    vec![width, dims.lowrank],
                    rng.fill(width * dims.lowrank, -0.02, 0.02),
                )?),
                "hc_rows_up",
            )?,
            inject: Some(buffer(&executor, &rng.fill(hc * width, -0.01, 0.01))),
            up_mix: None,
            inject_bf16: None,
        };
        for fuse_norm in [false, true] {
            let old = row_scratch(&executor, rows, dims);
            let new = row_scratch(&executor, rows, dims);
            let partial = rng.fill(rows * hc * INJECT_CHUNKS, -4.0, 4.0);
            crate::metal_backend::write_f32_buffer(&old.inject, &partial)?;
            crate::metal_backend::write_f32_buffer(&new.inject, &partial)?;
            let h = buffer(&executor, &rng.fill(rows * width, -1.0, 1.0));
            let f = buffer(&executor, &rng.fill(rows * hidden, -0.5, 0.5));
            let old_out = zeros(&executor, rows * width);
            let new_out = zeros(&executor, rows * width);
            let old_x = zeros(&executor, rows * hidden);
            let new_x = zeros(&executor, rows * hidden);
            let queue = executor.device().new_command_queue();
            let command = queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            encode_hc_combine_rows_contig(&kernels, encoder, &old, dims, rows, &h, &f, &old_out)?;
            encode_hc_combine_norm_rows(
                &kernels,
                encoder,
                &new,
                dims,
                rows,
                &h,
                &f,
                &new_out,
                fuse_norm.then_some(&*weights.norm),
            )?;
            with_row_exact_matmuls(|| -> Result<()> {
                encode_hc_mix_rows_contig(
                    &kernels,
                    &executor,
                    encoder,
                    &weights,
                    &old,
                    dims,
                    rows,
                    &old_out,
                    &old_x,
                    true,
                    None,
                    #[cfg(feature = "devtools")]
                    None,
                )?;
                encode_hc_mix_rows_contig_fast(
                    &kernels,
                    &executor,
                    encoder,
                    &weights,
                    &new,
                    dims,
                    rows,
                    &new_out,
                    &new_x,
                    fuse_norm,
                    None,
                    #[cfg(feature = "devtools")]
                    None,
                )
                .map(|_| ())
            })?;
            encoder.end_encoding();
            commit_and_wait(command)?;
            for (got, want, len, label) in [
                (&new_out, &old_out, rows * width, "HC residual capture"),
                (&new.normed, &old.normed, rows * width, "HC norm"),
                (&new.up, &old.up, rows * width, "HC up"),
                (&new.low, &old.low, rows * dims.lowrank, "HC low"),
                (
                    &new.inject,
                    &old.inject,
                    rows * hc * INJECT_CHUNKS,
                    "HC injection",
                ),
                (&new_x, &old_x, rows * hidden, "HC branch input"),
            ] {
                assert_bits(
                    &read_f32_buffer(got, len)?,
                    &read_f32_buffer(want, len)?,
                    label,
                );
            }
        }
    }
    assert!(!hc_combine_norm_supported(HcDims {
        hidden: 4097,
        hc: 4,
        lowrank: 64,
        eps: 1.0e-6
    }));
    Ok(())
}
