//! Card 43 G0: exact single-row kernels on synthetic Qwen4-35B shapes.
//! Run explicitly under the campaign GPU lock. No weights or CPU tolerance oracle.

use super::*;
use crate::runtime_flags::with_qwen4_dec_flags;

const GUARD: u32 = 0x7fc0_dead;
const GUARD_LEN: usize = 8;

struct Rng(u64);

impl Rng {
    fn word(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((v ^ (v >> 31)) >> 32) as u32
    }

    fn signed(&mut self) -> f32 {
        (self.word() >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

fn inputs(k: usize, pattern: usize) -> Vec<f32> {
    let mut rng = Rng(43 + pattern as u64);
    (0..k)
        .map(|i| match pattern {
            0 => rng.signed(),
            1 => rng.signed() * f32::from_bits(((107 + i % 41) as u32) << 23),
            2 => [1.0e8, 1.0, -1.0e8, -1.0][i % 4],
            _ => {
                if i.is_multiple_of(2) {
                    0.0
                } else {
                    -0.0
                }
            }
        })
        .collect()
}

fn guarded(ex: &MetalExecutor, n: usize) -> Result<Buffer> {
    ex.buffer_from_slice(&vec![GUARD; n + GUARD_LEN], "decode_g0_output")
}

fn bits_equal(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label} element {i}: {a:?} != {b:?}"
        );
    }
}

fn compare(exact: &BufferRef, candidate: &BufferRef, n: usize, label: &str) -> Result<()> {
    let expected = read_f32_buffer(exact, n + GUARD_LEN)?;
    let actual = read_f32_buffer(candidate, n + GUARD_LEN)?;
    bits_equal(label, &expected[..n], &actual[..n]);
    for values in [&expected, &actual] {
        assert!(
            values[n..].iter().all(|v| v.to_bits() == GUARD),
            "{label} guard"
        );
    }
    Ok(())
}

/// Exercise both compilation policies. A G0 needs a device; absence must not
/// silently turn an explicitly requested identity gate into a passing skip.
fn math_modes(mut run: impl FnMut(&MetalExecutor) -> Result<()>) -> Result<()> {
    for fast_math in [true, false] {
        with_metal_fast_math_override(fast_math, || {
            let mut ex = MetalExecutor::new()?;
            ex.kernel_profile.qmv_u8_dot4 = false;
            ex.kernel_profile.qmv_u8_tg128 = false;
            ex.kernel_profile.qmv_u8_tg256 = false;
            run(&ex)
        })?;
    }
    Ok(())
}

fn shared_weight(
    ex: &MetalExecutor,
    n: usize,
    k: usize,
    seed: u64,
) -> Result<MetalLinearWeightBuffers> {
    let mut rng = Rng(seed);
    // Nonzero, independently aligned view offsets exercise the loader guards.
    let mut packed = vec![GUARD; 4];
    packed.extend((0..n * k / 4).map(|_| rng.word()));
    let mut scales = vec![0.0; 8];
    let mut biases = vec![0.0; 8];
    for _ in 0..n * k / 128 {
        let scale = bf16_round((1.0 + rng.signed() * 0.5) / 2048.0);
        scales.push(scale);
        biases.push(bf16_round(-128.0 * scale + rng.signed() / 128.0));
    }
    Ok(MetalLinearWeightBuffers::AffineQuantized {
        packed: ex.buffer_from_slice(&packed, "decode_g0_packed")?,
        packed_offset: 16,
        scales: ex.buffer_from_f32_as_bf16(&scales, "decode_g0_scales")?,
        scales_offset: 16,
        biases: ex.buffer_from_f32_as_bf16(&biases, "decode_g0_biases")?,
        biases_offset: 16,
        out_dim: n,
        in_dim: k,
        packed_cols: k / 4,
        group_size: 128,
        bits: 8,
        groups: k / 128,
    })
}

fn legacy_shared(
    ex: &MetalExecutor,
    enc: &ComputeCommandEncoderRef,
    input: &BufferRef,
    weight: &MetalLinearWeightBuffers,
    output: &BufferRef,
) -> Result<()> {
    let MetalLinearWeightBuffers::AffineQuantized {
        packed,
        packed_offset,
        scales,
        scales_offset,
        biases,
        biases_offset,
        out_dim,
        in_dim,
        packed_cols,
        groups,
        ..
    } = weight
    else {
        return Err(InferError::Config("G0 shared weight must be affine".into()));
    };
    enc.set_compute_pipeline_state(&ex.affine_qmv_fast_aligned_u8_gs128_f32);
    enc.set_buffer(0, Some(input), 0);
    enc.set_buffer(1, Some(packed), *packed_offset);
    enc.set_buffer(2, Some(scales), *scales_offset);
    enc.set_buffer(3, Some(biases), *biases_offset);
    enc.set_buffer(4, Some(output), 0);
    set_u32_bytes(
        enc,
        5,
        &[
            *out_dim as u32,
            *in_dim as u32,
            *packed_cols as u32,
            *groups as u32,
        ],
        "g0_shared_dims",
    )?;
    enc.dispatch_thread_groups(
        MTLSize::new(1, (out_dim / 8) as u64, 1),
        MTLSize::new(64, 1, 1),
    );
    post_dispatch_barrier(enc);
    Ok(())
}

#[test]
#[ignore = "G0 bitwise Metal gate; run explicitly under the campaign GPU lock"]
fn g0_moe_decode_shared_vec_bitwise() -> Result<()> {
    math_modes(|ex| {
        for (n, k) in [(512, 2048), (2048, 512)] {
            let gate = shared_weight(ex, n, k, 43)?;
            let up = shared_weight(ex, n, k, 131)?;
            for pattern in 0..4 {
                let input = ex.buffer_from_slice(&inputs(k, pattern), "decode_g0_input")?;
                let gate_old = guarded(ex, n)?;
                let gate_new = guarded(ex, n)?;
                let up_old = guarded(ex, n)?;
                let up_new = guarded(ex, n)?;
                let solo_new = guarded(ex, n)?;
                let hidden_old = guarded(ex, n)?;
                let hidden_new = guarded(ex, n)?;
                let cb = ex.queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                let _barriers = install_dispatch_barrier_scope();
                legacy_shared(ex, enc, &input, &gate, &gate_old)?;
                legacy_shared(ex, enc, &input, &up, &up_old)?;
                with_qwen4_dec_flags([true, false, false, false], || -> Result<()> {
                    assert!(
                        ex.encode_qwen4_dec_shared_vec(enc, &input, &gate, &solo_new, None, k, n)?
                    );
                    if n == 512 {
                        assert!(ex.encode_qwen4_dec_shared_vec(
                            enc,
                            &input,
                            &gate,
                            &gate_new,
                            Some((&up, &up_new)),
                            k,
                            n,
                        )?);
                        memory_barrier_buffers(enc);
                        let mut owned = Vec::new();
                        ex.encode_swiglu(enc, &mut owned, &gate_old, &up_old, &hidden_old, n)?;
                        ex.encode_swiglu(enc, &mut owned, &gate_new, &up_new, &hidden_new, n)?;
                    }
                    Ok(())
                })?;
                // Flag-off declines without writing; the original dispatch is
                // still available and is the reference above.
                with_qwen4_dec_flags([false; 4], || -> Result<()> {
                    assert!(
                        !ex.encode_qwen4_dec_shared_vec(enc, &input, &gate, &solo_new, None, k, n)?
                    );
                    Ok(())
                })?;
                enc.end_encoding();
                commit_and_wait(cb)?;
                compare(&gate_old, &solo_new, n, "shared vector QMV")?;
                if n == 512 {
                    compare(&gate_old, &gate_new, n, "joint gate")?;
                    compare(&up_old, &up_new, n, "joint up")?;
                    compare(&hidden_old, &hidden_new, n, "joint gate/up then SwiGLU")?;
                }
            }
            // Ineligible views must fall back, including a misaligned second
            // weight in the paired dispatch (no partially encoded gate).
            let mut misaligned = shared_weight(ex, n, k, 17)?;
            if let MetalLinearWeightBuffers::AffineQuantized { packed_offset, .. } = &mut misaligned
            {
                *packed_offset = 4;
            }
            let input = ex.buffer_from_slice(&inputs(k, 0), "decode_g0_fallback_input")?;
            let output = guarded(ex, n)?;
            let cb = ex.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            with_qwen4_dec_flags([true, false, false, false], || -> Result<()> {
                assert!(!ex.encode_qwen4_dec_shared_vec(
                    enc,
                    &input,
                    &misaligned,
                    &output,
                    None,
                    k,
                    n
                )?);
                if n == 512 {
                    assert!(!ex.encode_qwen4_dec_shared_vec(
                        enc,
                        &input,
                        &gate,
                        &output,
                        Some((&misaligned, &output)),
                        k,
                        n,
                    )?);
                }
                assert!(!ex.encode_qwen4_dec_shared_vec(
                    enc,
                    &input,
                    &gate,
                    &output,
                    None,
                    k + 1,
                    n
                )?);
                Ok(())
            })?;
            enc.end_encoding();
            commit_and_wait(cb)?;
            assert!(read_u32_buffer(&output, n + GUARD_LEN)?
                .iter()
                .all(|&v| v == GUARD));
        }
        Ok(())
    })
}

fn topk_case(ex: &MetalExecutor, logits: &[f32]) -> Result<(Vec<u32>, Vec<f32>)> {
    let input = ex.buffer_from_slice(logits, "decode_g0_logits")?;
    let mut results = Vec::new();
    for (pipeline, width) in [
        (&ex.topk8_softmax_256_f32, 32),
        (&ex.qwen4_dec_topk8_par_f32, 256),
    ] {
        let indices = guarded(ex, 8)?;
        let scores = guarded(ex, 8)?;
        let cb = ex.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&input), 0);
        enc.set_buffer(1, Some(&indices), 0);
        enc.set_buffer(2, Some(&scores), 0);
        set_u32_bytes(enc, 3, &[256, 8], "g0_topk_dims")?;
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(width, 1, 1));
        enc.end_encoding();
        commit_and_wait(cb)?;
        results.push((
            read_u32_buffer(&indices, 8 + GUARD_LEN)?,
            read_f32_buffer(&scores, 8 + GUARD_LEN)?,
        ));
    }
    assert_eq!(results[0].0, results[1].0, "top-k indices");
    bits_equal("top-k scores", &results[0].1, &results[1].1);
    assert!(results[1].0[..8].iter().all(|&i| i < 256));
    assert!(results[1].0[8..].iter().all(|&i| i == GUARD));
    assert!(results[1].1[8..].iter().all(|v| v.to_bits() == GUARD));
    // Cover both host flags and caller contexts. The dispatch trace must keep
    // generic callers on the old kernel even when the decode flag is enabled.
    assert!(
        topk8_fast_enabled(),
        "G0 requires the legacy topk8 flag enabled"
    );
    for (enabled, qwen4_resident_decode) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let indices = guarded(ex, 8)?;
        let scores = guarded(ex, 8)?;
        let cb = ex.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let mut owned = Vec::new();
        let previous_trace =
            super::profiling::OFFSET_TEST_DISPATCHES.with(|trace| trace.replace(Some(Vec::new())));
        let encoded = with_qwen4_dec_flags([false, enabled, false, false], || {
            ex.encode_topk_softmax(
                enc,
                &mut owned,
                &input,
                &indices,
                &scores,
                256,
                8,
                qwen4_resident_decode,
            )
        });
        let trace = super::profiling::OFFSET_TEST_DISPATCHES
            .with(|trace| trace.replace(previous_trace))
            .expect("invariant: top-k dispatch capture active");
        enc.end_encoding();
        encoded?;
        let expected_kernel = if enabled && qwen4_resident_decode {
            "qwen4_dec_topk8_par_f32"
        } else {
            "topk8_softmax_256_f32"
        };
        assert_eq!(trace, [format!("{expected_kernel} M=1 N=8 K=256")]);
        commit_and_wait(cb)?;
        assert_eq!(results[0].0, read_u32_buffer(&indices, 8 + GUARD_LEN)?);
        bits_equal(
            "top-k flag route",
            &results[0].1,
            &read_f32_buffer(&scores, 8 + GUARD_LEN)?,
        );
    }
    Ok((results[1].0[..8].to_vec(), results[1].1[..8].to_vec()))
}

#[test]
#[ignore = "G0 bitwise Metal gate; run explicitly under the campaign GPU lock"]
fn g0_moe_decode_topk_par_bitwise() -> Result<()> {
    math_modes(|ex| {
        topk_case(ex, &inputs(256, 0))?;
        topk_case(ex, &(0..256).map(|i| i as f32).collect::<Vec<_>>())?;
        topk_case(ex, &(0..256).map(|i| -(i as f32)).collect::<Vec<_>>())?;
        // Ties span every SIMD group and the eighth-slot boundary.
        let ties: Vec<f32> = (0..256).map(|i| (i % 7) as f32).collect();
        let (indices, _) = topk_case(ex, &ties)?;
        assert_eq!(indices, (0..8).map(|i| 6 + i * 7).collect::<Vec<u32>>());
        let zeros: Vec<f32> = (0..256_usize)
            .map(|i| if i.is_multiple_of(2) { -0.0 } else { 0.0 })
            .collect();
        let (indices, _) = topk_case(ex, &zeros)?;
        assert_eq!(indices, (0..8).collect::<Vec<u32>>());
        topk_case(
            ex,
            &(0..256)
                .map(|i| f32::from_bits(1.0f32.to_bits() + i % 11))
                .collect::<Vec<_>>(),
        )?;
        // Exactly the finite sentinel is a valid candidate (index tie-break).
        let (indices, _) = topk_case(ex, &vec![-f32::MAX; 256])?;
        assert_eq!(indices, (0..8).collect::<Vec<u32>>());
        for invalid in [f32::NEG_INFINITY, f32::NAN, f32::from_bits(0xffc1_2345)] {
            for finite in [0, 1, 2, 7, 8] {
                let mut logits = vec![invalid; 256];
                for i in 0..finite {
                    logits[10 + i * 31] = 0.0;
                }
                let (indices, scores) = topk_case(ex, &logits)?;
                for slot in 0..8 {
                    if slot < finite {
                        assert_eq!(indices[slot], (10 + slot * 31) as u32);
                        assert!(scores[slot].is_finite() && scores[slot] > 0.0);
                    } else {
                        assert_eq!(indices[slot], 0, "invalid logit must not export sentinel");
                        assert_eq!(scores[slot].to_bits(), 0, "empty slot must have +0 score");
                    }
                }
            }
        }
        // Positive infinity is accepted today, including the resulting NaNs
        // in softmax. Compare their actual bits; do not normalize or reject them.
        let mut logits = inputs(256, 0);
        logits[3] = f32::INFINITY;
        logits[200] = f32::INFINITY;
        logits[255] = f32::NAN;
        topk_case(ex, &logits)?;
        // Preserve the host dimension rejection before any dispatch.
        let buffer = guarded(ex, 256)?;
        let cb = ex.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let mut owned = Vec::new();
        for (enabled, qwen4_resident_decode) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            with_qwen4_dec_flags([false, enabled, false, false], || {
                for (count, k) in [(256, 0), (256, 17), (4, 8)] {
                    assert!(ex
                        .encode_topk_softmax(
                            enc,
                            &mut owned,
                            &buffer,
                            &buffer,
                            &buffer,
                            count,
                            k,
                            qwen4_resident_decode,
                        )
                        .is_err());
                }
            });
        }
        enc.end_encoding();
        Ok(())
    })
}

#[test]
#[ignore = "G0 bitwise Metal gate; run explicitly under the campaign GPU lock"]
fn g0_moe_decode_combine_fused_bitwise() -> Result<()> {
    math_modes(|ex| {
        let n = 2048;
        let scores = ex.buffer_from_slice(
            &[0.04f32, 0.19, 0.03, 0.08, 0.21, 0.17, 0.11, 0.17],
            "decode_g0_scores",
        )?;
        for pattern in 0..4 {
            let src = ex.buffer_from_slice(&inputs(n * 8, pattern), "decode_g0_routed")?;
            let shared = ex.buffer_from_slice(&inputs(n, (pattern + 1) % 4), "decode_g0_shared")?;
            for scalar in [
                -100.0f32,
                -1.0,
                -0.0,
                0.0,
                1.0,
                100.0,
                f32::NEG_INFINITY,
                f32::INFINITY,
            ] {
                let gate = ex.buffer_from_slice(&[scalar], "decode_g0_gate")?;
                let old = guarded(ex, n)?;
                let new = guarded(ex, n)?;
                let cb = ex.queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                let _barriers = install_dispatch_barrier_scope();
                let mut owned = Vec::new();
                ex.encode_weighted_sum_topk(enc, &mut owned, &src, &scores, &old, 8, n)?;
                memory_barrier_buffers(enc);
                ex.encode_add_sigmoid_scaled(enc, &shared, &gate, &old, n)?;
                with_qwen4_dec_flags([false, false, true, false], || -> Result<()> {
                    assert!(ex.encode_qwen4_dec_combine(
                        enc, &src, &scores, &shared, &gate, &new, 8, n
                    )?);
                    assert!(!ex.encode_qwen4_dec_combine(
                        enc, &src, &scores, &shared, &gate, &new, 7, n
                    )?);
                    Ok(())
                })?;
                with_qwen4_dec_flags([false; 4], || -> Result<()> {
                    assert!(!ex.encode_qwen4_dec_combine(
                        enc, &src, &scores, &shared, &gate, &new, 8, n
                    )?);
                    Ok(())
                })?;
                enc.end_encoding();
                commit_and_wait(cb)?;
                compare(&old, &new, n, "no-residual combine")?;
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "G0 bitwise Metal gate; run explicitly under the campaign GPU lock"]
fn g0_moe_decode_router_wide_bitwise() -> Result<()> {
    math_modes(|ex| {
        let (n, k) = (256, 2048);
        for seed in [43, 73, 193] {
            let mut rng = Rng(seed);
            let weights: Vec<f32> = (0..n * k).map(|_| rng.signed() / 32.0).collect();
            let rhs = ex.buffer_from_slice(&weights, "decode_g0_router")?;
            let weight = MetalLinearWeightBuffers::Dense {
                rhs: rhs.clone(),
                rhs_bf16: None,
                out_dim: n,
                in_dim: k,
            };
            for pattern in 0..4 {
                let input = ex.buffer_from_slice(&inputs(k, pattern), "decode_g0_hidden")?;
                let old = guarded(ex, n)?;
                let new = guarded(ex, n)?;
                let cb = ex.queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&ex.dense_qmv_fast_f32);
                enc.set_buffer(0, Some(&input), 0);
                enc.set_buffer(1, Some(&rhs), 0);
                enc.set_buffer(2, Some(&old), 0);
                set_u32_bytes(enc, 3, &[1, n as u32, k as u32], "g0_router_dims")?;
                enc.dispatch_thread_groups(MTLSize::new(1, 32, 1), MTLSize::new(64, 1, 1));
                with_qwen4_dec_flags([false, false, false, true], || -> Result<()> {
                    assert!(ex.encode_qwen4_dec_router(enc, &input, &weight, &new, k)?);
                    assert!(!ex.encode_qwen4_dec_router(enc, &input, &weight, &new, k + 1)?);
                    Ok(())
                })?;
                with_qwen4_dec_flags([false; 4], || -> Result<()> {
                    assert!(!ex.encode_qwen4_dec_router(enc, &input, &weight, &new, k)?);
                    Ok(())
                })?;
                enc.end_encoding();
                commit_and_wait(cb)?;
                compare(&old, &new, n, "wide router")?;
            }
        }
        Ok(())
    })
}
