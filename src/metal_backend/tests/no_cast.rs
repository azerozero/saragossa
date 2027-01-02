//! Compare producer epilogues with the original Metal conversion, including
//! lengths that cross a SIMD group or a tile boundary.
use super::*;
use crate::linear_attention::tests::DeterministicF32;
use crate::runtime_flags::{
    with_qwen4_prefill_fast, with_qwen4_prefill_no_cast, with_qwen4_u8_flags, DnU8Gemm,
};

const GUARD: u16 = 0x7fcd;

fn check_producer(
    ex: &MetalExecutor,
    len: usize,
    kernel: &str,
    mut encode: impl FnMut(&ComputeCommandEncoderRef, &BufferRef, bool) -> Result<()>,
) -> Result<()> {
    let f32 = ex.buffer_from_slice(&vec![f32::NAN; len], "producer f32")?;
    let reference = ex.buffer_from_slice(&vec![0_u16; len], "converted")?;
    let actual = ex.buffer_from_slice(&vec![GUARD; len + 32], "direct")?;
    let cb = ex.queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    let enc = guard.encoder();
    encode(enc, &f32, false)?;
    ex.encode_f32_to_bf16(enc, &f32, &reference, len)?;
    let paths = capture_dispatch_paths(|| encode(enc, &actual, true))?;
    assert_eq!(paths.len(), 1, "{paths:?}");
    assert_eq!(
        paths[0].split_whitespace().next(),
        Some(kernel),
        "{paths:?}"
    );
    guard.end();
    commit_and_wait(cb)?;
    let got = read_u16_buffer(&actual, len + 32)?;
    assert!(got[len..].iter().all(|&x| x == GUARD));
    for (i, (&a, b)) in got
        .iter()
        .zip(read_u16_buffer(&reference, len)?)
        .enumerate()
    {
        assert_eq!(a, b, "bf16 output at {i} of {len}");
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal shared expert SwiGLU followed by native bf16 conversion"]
fn swiglu_bf16_bitwise() -> Result<()> {
    let ex = MetalExecutor::new()?;
    let mut rng = DeterministicF32::new(0x35b8_0512);
    for len in [31, 33, 65 * 512, 2048 * 512] {
        let mut gates = rng.fill(len, -12.0, 12.0);
        let mut values = rng.fill(len, -3.0, 3.0);
        // Sigmoid(64) rounds to one. Exercise both midpoint parities,
        // both signs and the adjacent f32 numbers at a power-of-two scale.
        for (i, bits) in [
            0x3f80_7fff,
            0x3f80_8000,
            0x3f80_8001,
            0x3f81_8000,
            0xbf80_8000,
            0xbf81_8000,
            0,
            0x8000_0000,
        ]
        .into_iter()
        .enumerate()
        {
            gates[i] = 64.0;
            values[i] = f32::from_bits(bits);
        }
        let gate = ex.buffer_from_slice(&gates, "gate")?;
        let up = ex.buffer_from_slice(&values, "up")?;
        check_producer(&ex, len, "swiglu_bf16", |enc, out, direct| {
            ex.encode_swiglu_rows(enc, &gate, &up, out, len, direct)
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal sigmoid RMS gate with joined and split DeltaNet inputs"]
fn dn_rms_gate_bf16_bitwise() -> Result<()> {
    let ex = MetalExecutor::new()?;
    let spec = LinearAttentionStepSpec {
        num_key_heads: 16,
        num_value_heads: 32,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1e-6,
        l2_qk_sigmoid_gate: true,
    };
    let mut rng = DeterministicF32::new(0x35b8_d128);
    let norm = ex.buffer_from_slice(&rng.fill(128, -1.0, 1.0), "norm")?;
    for (rows, offset, stride) in [(32, 0, 4096), (65, 8192, 12288), (127, 0, 4096)] {
        let len = rows * 4096;
        let y = ex.buffer_from_slice(&rng.fill(len, -2.0, 2.0), "scan")?;
        let z = ex.buffer_from_slice(&rng.fill(rows * stride, -8.0, 8.0), "z")?;
        let kernel = "linear_attn_rms_gate_sigmoid_batch_dv128_bf16";
        check_producer(&ex, len, kernel, |enc, out, direct| {
            ex.encode_rms_gate_rows(
                enc,
                [&y, &z, &norm, out],
                (offset * 4, stride),
                rows,
                spec,
                direct,
            )
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal FAST projections with a prepared branch and packed gate outputs"]
fn prepared_projections_bitwise() -> Result<()> {
    let ex = MetalExecutor::new_for_flash_next()?;
    if !ex.linear_nax_test_pipelines_available() {
        return Ok(());
    }
    with_qwen4_prefill_fast(true, || {
        with_qwen4_u8_flags([true; 5], || {
            with_fast_matmuls(true, || {
                with_qwen4_prefill_no_cast(true, || check_projections(&ex))
            })
        })
    })
}

fn check_projections(ex: &MetalExecutor) -> Result<()> {
    let mut rng = DeterministicF32::new(0x35b8_2048);
    let rows = 65;
    for (k, n, gs) in [(2048, 512, 64), (4096, 2048, 64), (512, 2048, 128)] {
        let weight = ex.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(test_affine_varied_u8_group(n, k, gs)?),
            "projection",
        )?;
        let input = ex.buffer_from_slice(&rng.fill(rows * k, -1.0, 1.0), "input")?;
        let mirror = ex.buffer_from_slice(&vec![GUARD; rows * k], "mirror")?;
        let out = || ex.buffer_from_slice(&vec![f32::NAN; rows * n + 32], "out");
        let (reference, actual) = (out()?, out()?);
        let mode = (k == 4096 && ex.native_nax).then_some(DnU8Gemm::Simd2x2);
        let cb = ex.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let enc = guard.encoder();
        ex.encode_f32_to_bf16(enc, &input, &mirror, rows * k)?;
        let run = |out: &BufferRef, direct: bool| -> Result<()> {
            let prepared = direct.then_some(&mirror);
            if k == 2048 {
                return ex.encode_shared_projections_with_mirror(
                    enc,
                    &input,
                    rows,
                    k,
                    prepared,
                    std::iter::once((&weight, out)),
                );
            }
            if direct {
                let plan = ex
                    .bf16_projection(&weight, rows, k, mode)?
                    .expect("invariant: FAST u8 tile available");
                return plan.encode(ex, enc, &mirror, out);
            }
            ex.encode_dn_projection(
                enc,
                &mut LinearNaxInput::new(&input, rows, k),
                &weight,
                out,
                mode,
            )
        };
        let before = capture_dispatch_paths(|| run(&reference, false))?;
        let after = capture_dispatch_paths(|| run(&actual, true))?;
        guard.end();
        commit_and_wait(cb)?;
        let casts = |paths: &[String]| {
            paths
                .iter()
                .filter(|p| p.starts_with("f32_to_bf16 "))
                .count()
        };
        assert_eq!(
            (casts(&before), casts(&after)),
            (1, 0),
            "{before:?} {after:?}"
        );
        assert_eq!(before[1..], after);
        let bits = read_u32_buffer(&actual, rows * n + 32)?;
        assert_eq!(bits, read_u32_buffer(&reference, rows * n + 32)?);
        assert!(bits[rows * n..].iter().all(|&b| b == f32::NAN.to_bits()));
        assert!(bits[..rows * n]
            .iter()
            .all(|&b| f32::from_bits(b).is_finite()));
        assert!(ex.bf16_projection(&weight, 31, k, mode)?.is_none());
        with_qwen4_prefill_no_cast(false, || -> Result<()> {
            assert!(ex.bf16_projection(&weight, rows, k, mode)?.is_none());
            Ok(())
        })?;
    }
    Ok(())
}
