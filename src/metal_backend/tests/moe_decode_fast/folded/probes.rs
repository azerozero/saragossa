//! Exercise the real bindings with adversarial inputs that a dense router
//! cannot produce reliably (zero times NaN contaminates every output).

use super::*;
use crate::metal_backend::ops::moe::decode::available;
use crate::runtime_flags::{metal_flags::with_moe_shared_u8, with_moe_verify_limits};

#[test]
#[ignore = "synthetic Metal cold construction, declines and invalid views"]
fn moe_decode_guards() -> Result<()> {
    let cold = with_qwen4_moe_decode(false, MetalExecutor::new_for_flash_next)?;
    assert!(cold.moe_decode.is_none());
    let w = moe_segments::with_shared_u8(&cold, moe_segments::weights(&cold)?)?;
    assert!(!available(&cold, H, 8, [&w].into_iter()));
    let input = cold.buffer_from_slice(&inputs(2 * H, 0), "MoE input")?;
    let output = guarded(&cold, 2 * H)?;
    let op = Decode {
        input: &input,
        weights: &w,
        output: &output,
        hidden: H,
        top_k: 8,
        residual: None,
    };
    for residual in [None, Some(input.as_ref())] {
        let paths =
            with_qwen4_moe_decode(false, || encode(&cold, Decode { residual, ..op }, None))?;
        assert!(paths
            .iter()
            .any(|p| p.starts_with("affine_gather_qmv_fast_u4_")));
        assert!(!paths.iter().any(|p| p.starts_with("moe_select_swiglu ")));
    }
    with_qwen4_moe_decode(true, || {
        let ex = MetalExecutor::new_for_flash_next()?;
        assert!(ex.moe_decode.is_some());
        assert!(available(&ex, H, 8, [&w].into_iter()));
        assert!(!available(&ex, H, 7, [&w].into_iter()));
        let mut other = w.clone();
        other.stacked.gate.group_size = 128;
        assert!(!available(&ex, H, 8, [&w, &other].into_iter()));
        // NOTE: Exercise fallback after optional pipeline refusal as well.
        fallback(&cold, op)?;
        for residual in [None, Some(input.as_ref())] {
            let op = Decode { residual, ..op };
            malformed(&ex, op)?;
            with_moe_shared_u8(false, || fallback(&ex, op))?;
            fallback(&ex, Decode { top_k: 7, ..op })?;
            if residual.is_none() {
                for flags in [
                    [false, true, true],
                    [true, false, true],
                    [true, true, false],
                ] {
                    with_qwen4_dec_flags(flags, || fallback(&ex, op))?;
                }
            } else {
                for (level, limit) in [(0, 16), (1, 16), (2, 1)] {
                    with_moe_verify_limits(level, limit, || fallback(&ex, op))?;
                }
            }
        }
        Ok(())
    })
}

fn fallback(ex: &MetalExecutor, op: Decode<'_>) -> Result<()> {
    let n = if op.residual.is_some() { 2 * H } else { H };
    let old = guarded(ex, n)?;
    let new = guarded(ex, n)?;
    let reference =
        with_qwen4_moe_decode(false, || encode(ex, Decode { output: &old, ..op }, None))?;
    let paths = encode(ex, Decode { output: &new, ..op }, None)?;
    assert_eq!(paths, reference);
    assert!(!paths.iter().any(|p| p.starts_with("moe_select_swiglu ")));
    compare(&old, &new, n, "legacy fallback")?;
    assert!(read_f32_buffer(&new, n)?.iter().all(|v| v.is_finite()));
    Ok(())
}

fn malformed(ex: &MetalExecutor, op: Decode<'_>) -> Result<()> {
    let short = guarded(ex, 1)?;
    let out = guarded(ex, 2 * H)?;
    let op = Decode { output: &out, ..op };
    let reject = |bad: Decode<'_>| -> Result<()> {
        let before = TEST_DISPATCHES.get();
        let n = bad.output.length() as usize / 4;
        let cb = ex.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let mut owned = Vec::new();
        let paths = capture_dispatch_paths(|| {
            let result = bad.encode(
                ex,
                guard.encoder(),
                &mut owned,
                true,
                None,
                #[cfg(feature = "devtools")]
                None,
            );
            assert!(
                matches!(result, Err(InferError::Dimension(_))),
                "{result:?}"
            );
            Ok(())
        })?;
        guard.end();
        assert_eq!(TEST_DISPATCHES.get(), before);
        assert!(paths.is_empty());
        commit_and_wait(cb)?;
        assert!(read_u32_buffer(bad.output, n)?
            .iter()
            .all(|&word| word == GUARD));
        Ok(())
    };
    reject(Decode {
        input: &short,
        ..op
    })?;
    reject(Decode {
        output: &short,
        ..op
    })?;
    if op.residual.is_some() {
        reject(Decode {
            residual: Some(&short),
            ..op
        })?;
    }
    let mutate = |change: fn(&mut MetalMoeSharedWeights)| -> Result<()> {
        let mut w = op.weights.clone();
        change(&mut w);
        reject(Decode { weights: &w, ..op })
    };
    mutate(|w| w.stacked.up.experts -= 1)?;
    mutate(|w| w.stacked.down.experts -= 1)?;
    mutate(|w| {
        if let MetalLinearWeightBuffers::Dense { in_dim, .. } = &mut w.shared_gate {
            *in_dim -= 1;
        }
    })?;
    mutate(|w| w.stacked.gate.packed_offset = 2)?;
    mutate(|w| w.stacked.up.scales_offset = u64::MAX - 1)?;
    mutate(|w| w.stacked.down.biases_offset = w.stacked.down.biases.length())?;
    mutate(|w| w.stacked.up.packed_cols += 1)?;
    mutate(|w| w.stacked.gate.groups -= 1)?;
    mutate(|w| w.stacked.down.bits = 8)?;
    mutate(|w| {
        if let MetalLinearWeightBuffers::AffineQuantized { scales_offset, .. } =
            &mut w.shared_gate_proj
        {
            *scales_offset = 1;
        }
    })?;
    mutate(|w| {
        if let MetalLinearWeightBuffers::AffineQuantized { groups, .. } = &mut w.shared_up_proj {
            *groups = 0;
        }
    })?;
    mutate(|w| {
        if let MetalLinearWeightBuffers::AffineQuantized {
            biases_offset,
            biases,
            ..
        } = &mut w.shared_down_proj
        {
            *biases_offset = biases.length();
        }
    })?;
    for router in [true, false] {
        let mut w = op.weights.clone();
        let dense = if router {
            &mut w.router
        } else {
            &mut w.shared_gate
        };
        if let MetalLinearWeightBuffers::Dense { rhs, .. } = dense {
            *rhs = short.clone();
        }
        reject(Decode { weights: &w, ..op })?;
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal sentinel routes and independent u4 projection oracle"]
fn moe_decode_projection_and_routes() -> Result<()> {
    with_private_scratch_override(false, || {
        for fast in [true, false] {
            with_metal_fast_math_override(fast, || -> Result<()> {
                let ex = with_qwen4_moe_decode(true, MetalExecutor::new_for_flash_next)?;
                let mut w = moe_segments::with_shared_u8(&ex, moe_segments::weights(&ex)?)?;
                let x = ex.buffer_from_slice(&inputs(2 * H, 0), "MoE sentinel input")?;
                let out = guarded(&ex, 2 * H)?;
                sentinels(
                    &ex,
                    Decode {
                        input: &x,
                        output: &out,
                        weights: &w,
                        residual: None,
                        hidden: H,
                        top_k: 8,
                    },
                )?;
                prepare_down(&ex, &mut w.stacked.down)?;
                for rows in [1, 2] {
                    for case in 0..3 {
                        products(&ex, &w, rows, case)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    })
}

fn sentinels(ex: &MetalExecutor, op: Decode<'_>) -> Result<()> {
    let scratch = Scratch::new(ex, 1, None)?;
    let ids = guarded(ex, 8)?;
    let scores = guarded(ex, 8)?;
    for valid in [0, 1, 2, 7] {
        let mut logits = [f32::NEG_INFINITY; 256];
        logits[1] = f32::NAN;
        logits[128] = f32::from_bits(0xffc1_2345);
        for i in 0..valid {
            logits[254 - i * 33] = if i == 0 { -f32::MAX } else { 0.0 };
        }
        write_f32_buffer(&scratch.logits, &logits)?;
        write_u32_buffer(&scratch.ids, &[GUARD; 8])?;
        write_u32_buffer(&scratch.scores, &[GUARD; 8])?;
        submit(ex, |enc| {
            ex.encode_topk_softmax(
                enc,
                &mut Vec::new(),
                &scratch.logits,
                &ids,
                &scores,
                256,
                8,
                true,
            )?;
            op.fixture(ex, enc, &scratch, true)
        })?;
        let expected = read_u32_buffer(&ids, 8)?;
        assert_eq!(expected, oracle::routes(&logits).0);
        assert_eq!(expected, read_u32_buffer(&scratch.ids, 8)?);
        let weights = read_u32_buffer(&scratch.scores, 8)?;
        assert_eq!(weights, read_u32_buffer(&scores, 8)?);
        assert!(weights[valid..].iter().all(|&v| v == 0));
    }
    Ok(())
}

const PACKED: u64 = 0xfedc_ba98_7654_3210;

// NOTE: Only lane zero of the first eight experts sees nonzero input.
// Alternate a sixteen-nibble product with a pass-through of input zero.
fn prepare_down(ex: &MetalExecutor, w: &mut StackedAffineBuffers) -> Result<()> {
    let n = w.experts * H;
    let mut packed = vec![0_u32; n * 64];
    let mut scales = vec![0.0; n * 8];
    let mut biases = vec![0.0; n * 8];
    for row in 0..8 * H {
        if row % 2 == 0 {
            packed[row * 64] = PACKED as u32;
            packed[row * 64 + 1] = (PACKED >> 32) as u32;
            scales[row * 8] = 0.5;
            biases[row * 8] = -1.;
        } else {
            packed[row * 64] = 1;
            scales[row * 8] = 1.;
        }
    }
    w.packed = ex.weight_buffer_from_u32(&packed)?;
    w.scales = ex.weight_buffer_from_f32_as_bf16(&scales)?;
    w.biases = ex.weight_buffer_from_f32_as_bf16(&biases)?;
    w.packed_offset = 0;
    w.scales_offset = 0;
    w.biases_offset = 0;
    Ok(())
}

fn products(ex: &MetalExecutor, w: &MetalMoeSharedWeights, rows: usize, case: usize) -> Result<()> {
    let scratch = Scratch::new(ex, rows, None)?;
    let mut hidden = vec![0.; rows * 8 * 512];
    let mut down = vec![0.; rows * 8 * H];
    let mut scores = [0.; 8];
    let mut initial = 0.;
    let mut cols = [[0.; 8]; 2];
    for slot in 0..8 {
        let mut x = [0.; 16];
        match case {
            0 => {
                scores[slot] = 0.125;
                for (i, v) in x.iter_mut().enumerate() {
                    *v = (i * i + 3 * slot) as f32 - 40.;
                }
            }
            1 => {
                // NOTE: The first two terms cancel only when the second
                // product is rounded independently of the accumulation.
                initial = if rows == 2 { -1. } else { 0. };
                scores[0] = 1.;
                scores[1] = 1. - f32::EPSILON;
                x[0] = match slot {
                    0 if rows == 1 => -1.,
                    1 => 1. + f32::EPSILON,
                    _ => 0.,
                };
            }
            _ => {
                scores[slot] = 0.125;
                x[0] = -0.;
            }
        }
        cols[0][slot] = oracle::lane(&x, PACKED, 0.5, -1., 0.);
        cols[1][slot] = oracle::lane(&x, 1, 1., 0., 0.);
        for row in 0..rows {
            let index = row * 8 + slot;
            hidden[index * 512..][..16].copy_from_slice(&x);
            for (col, value) in down[index * H..][..H].iter_mut().enumerate() {
                *value = cols[col % 2][slot];
            }
        }
    }
    write_f32_buffer(&scratch.hidden, &hidden)?;
    write_f32_buffer(&scratch.shared_hidden, &vec![0.; rows * 512])?;
    write_u32_buffer(&scratch.ids, &[0, 1, 2, 3, 4, 5, 6, 7].repeat(rows))?;
    write_f32_buffer(&scratch.scores, &scores.repeat(rows))?;
    write_f32_buffer(&scratch.scalar, &vec![0.; rows])?;
    let residual = ex.buffer_from_slice(&vec![initial; rows * H], "MoE residual")?;
    let src = ex.buffer_from_slice(&down, "independent u4 products")?;
    let zero = ex.buffer_from_slice(&vec![0.0_f32; rows * H], "zero shared")?;
    let reference = guarded(ex, rows * H)?;
    let output = guarded(ex, rows * H)?;
    let op = Decode {
        input: &zero,
        output: &output,
        weights: w,
        hidden: H,
        top_k: 8,
        residual: (rows == 2).then_some(&residual),
    };
    submit(ex, |enc| {
        if rows == 1 {
            assert!(ex.encode_qwen4_dec_combine(
                enc,
                &src,
                &scratch.scores,
                &zero,
                &scratch.scalar,
                &reference,
                8,
                H
            )?);
        } else {
            ex.encode_weighted_sum_add_grouped_topk_shared(
                enc,
                &src,
                &scratch.scores,
                &residual,
                Some((&zero, &scratch.scalar)),
                &reference,
                rows,
                8,
                H,
            )?;
        }
        op.fixture(ex, enc, &scratch, false)
    })?;
    compare(
        &reference,
        &output,
        rows * H,
        "independent u4 down and combine",
    )?;
    let words = read_u32_buffer(&reference, rows * H)?;
    // NOTE: The legacy kernel alone determines contraction in each compiler
    // mode. The candidate must match its exact bits in every column.
    let sum = |col: usize, contract| {
        oracle::combine(initial, cols[col], scores, 0., 0., contract).to_bits()
    };
    let contract = case == 1 && words[1] == sum(1, true);
    if case == 1 {
        assert_ne!(sum(1, true), sum(1, false));
    }
    for (i, word) in words.iter().enumerate() {
        assert_eq!(*word, sum(i % 2, contract), "case {case} word {i}");
    }
    Ok(())
}
