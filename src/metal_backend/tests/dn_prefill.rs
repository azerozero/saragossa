//! Compare the FAST kernels to the actual no-capture row path.

use super::*;

fn spec() -> LinearAttentionStepSpec {
    LinearAttentionStepSpec {
        num_key_heads: 2,
        num_value_heads: 4,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1e-6,
        l2_qk_sigmoid_gate: true,
    }
}

fn production_spec() -> LinearAttentionStepSpec {
    LinearAttentionStepSpec {
        num_key_heads: 16,
        num_value_heads: 32,
        ..spec()
    }
}

#[test]
fn dn_rms_gate_bf16_requires_sigmoid_cpu() -> Result<()> {
    let sigmoid = production_spec();
    let silu = LinearAttentionStepSpec {
        l2_qk_sigmoid_gate: false,
        ..sigmoid
    };
    assert_eq!(sigmoid.rms_gate_batch_dims(65, true)?, [32, 128, 65]);
    for spec in [sigmoid, silu] {
        assert_eq!(spec.rms_gate_batch_dims(65, false)?, [32, 128, 65]);
    }
    assert!(matches!(
        silu.rms_gate_batch_dims(65, true),
        Err(InferError::Config(_))
    ));
    Ok(())
}

#[test]
fn dn_u8_gemm_scope_cpu() {
    use crate::metal_backend::dn_prefill::u8_gemm;
    use crate::runtime_flags::{with_dn_u8_gemm, with_qwen4_prefill_fast, DnU8Gemm};
    let s = production_spec();
    let selected = || u8_gemm(s, 2048, true, false, true);
    for mode in [DnU8Gemm::Simd4x1, DnU8Gemm::Simd2x2] {
        with_dn_u8_gemm(Some(mode), || {
            assert_eq!(selected(), None);
            with_fast_matmuls(true, || {
                with_qwen4_prefill_fast(false, || assert_eq!(selected(), None));
                with_qwen4_prefill_fast(true, || {
                    with_dn_u8_gemm(None, || assert_eq!(selected(), None));
                    assert_eq!(selected(), Some(mode));
                    assert_eq!(u8_gemm(s, 2048, true, false, false), None);
                    assert_eq!(u8_gemm(s, 31, true, false, true), None);
                    assert_eq!(u8_gemm(s, 32, true, false, true), Some(mode));
                    assert_eq!(u8_gemm(s, 2047, true, false, true), Some(mode));
                    assert_eq!(u8_gemm(s, 2048, false, false, true), None);
                    assert_eq!(u8_gemm(s, 2048, true, true, true), None);
                    assert_eq!(u8_gemm(spec(), 2048, true, false, true), None);
                    with_row_exact_matmuls(|| assert_eq!(selected(), None));
                    let _greedy = install_verify_greedy_scope(true);
                    with_verify_strict_override(true, || assert_eq!(selected(), None));
                });
            });
        });
    }
}

#[test]
fn dn_prefill_scope_cpu() {
    use crate::metal_backend::dn_prefill::select;
    let eligible = |s, rows, captures, bf16| {
        crate::runtime_flags::with_qwen4_prefill_fast(true, || {
            select([true; 2], s, rows, captures, bf16, true, true)[0]
        })
    };
    let s = spec();
    assert!(!eligible(s, 12, false, false));
    with_fast_matmuls(true, || {
        assert!(eligible(s, 12, false, false));
        assert!(!eligible(s, 1, false, false));
        assert!(!eligible(s, 12, true, false));
        assert!(!eligible(s, 12, false, true));
        assert!(!eligible(
            LinearAttentionStepSpec {
                l2_qk_sigmoid_gate: false,
                ..s
            },
            12,
            false,
            false
        ));
        assert!(!eligible(
            LinearAttentionStepSpec {
                num_key_heads: 3,
                ..s
            },
            12,
            false,
            false
        ));
        with_row_exact_matmuls(|| assert!(!eligible(s, 12, false, false)));
        let _greedy = install_verify_greedy_scope(true);
        with_verify_strict_override(true, || assert!(!eligible(s, 12, false, false)));
    });
}

#[test]
fn dn_prefill_selection_cpu() {
    use crate::metal_backend::dn_prefill::select;
    with_fast_matmuls(true, || {
        let run =
            |flags, rows, seq, aligned| select(flags, spec(), rows, false, false, seq, aligned);
        crate::runtime_flags::with_qwen4_prefill_fast(false, || {
            assert_eq!(run([true; 2], 3, true, true), [false; 2]);
        });
        crate::runtime_flags::with_qwen4_prefill_fast(true, || {
            assert_eq!(run([false; 2], 3, true, true), [false; 2]);
            assert_eq!(run([true; 2], 1, true, true), [false; 2]);
            assert_eq!(run([true; 2], 2, true, false), [true, false]);
            assert_eq!(run([true; 2], 3, true, true), [true; 2]);
            assert_eq!(run([true; 2], 3, false, true), [false, true]);
            assert_eq!(run([true; 2], 3, true, false), [true, false]);
        });
    });
}

fn samples(len: usize, mut seed: u32, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32 / 2147483648.0) * scale + bias
        })
        .collect()
}

fn compare(label: &str, reference: &[f32], actual: &[f32], tolerance: f64) {
    assert_eq!(reference.len(), actual.len());
    let (mut bits, mut peak, mut sq, mut norm) = (0, 0.0_f64, 0.0, 0.0);
    for (&a, &b) in reference.iter().zip(actual) {
        assert!(a.is_finite() && b.is_finite(), "{label} non-finite {a} {b}");
        bits += usize::from(a.to_bits() != b.to_bits());
        let delta = f64::from(a) - f64::from(b);
        peak = peak.max(delta.abs());
        sq += delta * delta;
        norm += f64::from(a).powi(2);
    }
    let rel = (sq / norm.max(f64::MIN_POSITIVE)).sqrt();
    eprintln!(
        "{label} changed={bits}/{} max_abs={peak:.4e} rel_l2={rel:.4e}",
        reference.len()
    );
    if tolerance == 0.0 {
        assert_eq!(bits, 0, "{label}");
    }
    assert!(peak <= tolerance && rel <= tolerance, "{label}");
}

const TAIL: usize = 16;

fn output_buffer(ex: &MetalExecutor, len: usize) -> Result<Buffer> {
    // NOTE: Equal-sized outputs need distinct storage even when the labels match.
    ex.buffer_from_slice(&vec![f32::NAN; len + TAIL], "dn_output")
}

#[track_caller]
fn read_output(buffer: &BufferRef, len: usize) -> Result<Vec<f32>> {
    let mut out = read_f32_buffer(buffer, len + TAIL)?;
    assert!(
        out[len..].iter().all(|v| v.to_bits() == f32::NAN.to_bits()),
        "overrun after {len} floats"
    );
    out.truncate(len);
    Ok(out)
}

#[test]
#[ignore = "synthetic DeltaNet projections on Metal with optional NAX"]
fn dn_ba_reuses_projection_input() -> Result<()> {
    use crate::runtime_flags::{with_dn_ba_nax, with_qwen4_prefill_fast};
    let ex = MetalExecutor::new()?;
    let (rows, k, n) = (33, 2048, 64);
    let input = ex.buffer_from_slice(&samples(rows * k, 71, 1.0, 0.0), "dn_pair_lhs")?;
    let weight = MetalLinearWeightBuffers::Dense {
        rhs: ex.buffer_from_slice(&samples(n * k, 73, 0.02, 0.0), "dn_pair_rhs")?,
        rhs_bf16: None,
        out_dim: n,
        in_dim: k,
    };
    let reference = output_buffer(&ex, rows * n)?;
    let actual = output_buffer(&ex, rows * n)?;
    let cb = ex.queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    let before = ex.linear_by_quant_shape_lhs_conversions();
    let mut prepared = LinearNaxInput::new(&input, rows, k);
    with_qwen4_prefill_fast(true, || {
        with_fast_matmuls(true, || {
            // NOTE: Project the same matrix twice to compare fresh and reused inputs bitwise.
            ex.encode_dn_projection(guard.encoder(), &mut prepared, &weight, &reference, None)?;
            with_dn_ba_nax(true, || {
                ex.encode_dn_ba_projection(
                    guard.encoder(),
                    &mut prepared,
                    &weight,
                    &actual,
                    production_spec(),
                    false,
                )
            })
        })
    })?;
    guard.end();
    commit_and_wait(cb)?;
    assert_eq!(
        ex.linear_by_quant_shape_lhs_conversions() - before,
        usize::from(ex.na_gemm_bf16_nt.is_some())
    );
    compare(
        "B+A reuse",
        &read_output(&reference, rows * n)?,
        &read_output(&actual, rows * n)?,
        0.0,
    );
    Ok(())
}

#[test]
#[ignore = "synthetic DeltaNet B+A projection on Metal, with NAX on Metal 4"]
fn dn_ba_nax_matches_cpu() -> Result<()> {
    use crate::runtime_flags::{with_dn_ba_nax, with_qwen4_prefill_fast};
    const K: usize = 2048;
    const N: usize = 64;
    const PATTERNS: usize = 17;
    let ex = MetalExecutor::new()?;
    let nax = ex.na_gemm_bf16_nt.is_some();
    assert!(nax || !ex.device.supports_family(metal::MTLGPUFamily::Metal4));

    // Repeat 17 distinct rows across 64-row tile boundaries. The CPU oracle
    // keeps both operands in f32 and covers every output, including the tail.
    let x = Tensor::from_vec(vec![PATTERNS, K], samples(PATTERNS * K, 71, 1.0, 0.0))?;
    let w = Tensor::from_vec(vec![N, K], samples(N * K, 73, 0.02, 0.0))?;
    // NOTE: Keep the hosted f32 control small. Only NAX needs the long tile tails.
    let sizes: &[usize] = if nax {
        &[31, 32, 65, 2047, 2048]
    } else {
        &[31, 32, 65]
    };
    let repeats = sizes[sizes.len() - 1].div_ceil(PATTERNS);
    let cpu = x.matmul_rhs_t(&w)?.data().repeat(repeats);
    let input = ex.buffer_from_slice(&x.data().repeat(repeats), "dn_ba_lhs")?;
    let weight = MetalLinearWeightBuffers::Dense {
        rhs: ex.buffer_from_slice(w.data(), "dn_ba_rhs")?,
        rhs_bf16: None,
        out_dim: N,
        in_dim: K,
    };
    let run = |rows, captures, expect_nax| -> Result<Vec<f32>> {
        let out = output_buffer(&ex, rows * N)?;
        let cb = ex.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let paths = capture_dispatch_paths(|| {
            ex.encode_dn_ba_projection(
                guard.encoder(),
                &mut LinearNaxInput::new(&input, rows, K),
                &weight,
                &out,
                production_spec(),
                captures,
            )
            .map(|_| ())
        })?;
        guard.end();
        commit_and_wait(cb)?;
        // Both bf16 roundings contribute to the error. Bound max absolute
        // and relative L2 error for this fixture, including near-zero dots.
        let (kernel, tolerance) = if expect_nax {
            ("gemm_nax_bf16_nt", 5e-3)
        } else {
            ("dense_qmv_fast_f32", 1e-5)
        };
        let label = format!("{kernel} M={rows} N={N} K={K}");
        assert_eq!(paths.last(), Some(&label), "{paths:?}");
        assert_eq!(paths.len(), if expect_nax { 3 } else { 1 }, "{paths:?}");
        let actual = read_output(&out, rows * N)?;
        compare(&label, &cpu[..rows * N], &actual, tolerance);
        Ok(actual)
    };
    with_qwen4_prefill_fast(true, || {
        with_fast_matmuls(true, || {
            let baseline = with_dn_ba_nax(false, || run(65, false, false))?;
            with_dn_ba_nax(true, || {
                let control = || run(65, false, false);
                for actual in [
                    with_qwen4_prefill_fast(false, control)?,
                    with_row_exact_matmuls(control)?,
                    run(65, true, false)?,
                    {
                        let _greedy = install_verify_greedy_scope(true);
                        with_verify_strict_override(true, control)?
                    },
                ] {
                    compare("B+A fallback", &baseline, &actual, 0.0);
                }
                for &rows in sizes {
                    run(rows, false, nax && rows >= 32)?;
                }
                Ok(())
            })
        })
    })
}

fn scan(
    ex: &MetalExecutor,
    inputs: [&BufferRef; 5],
    seed: &[f32],
    rows: usize,
    s: LinearAttentionStepSpec,
    pipelined: bool,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let state = output_buffer(ex, seed.len())?;
    write_f32_buffer(&state, seed)?;
    let len = rows * s.num_value_heads * 128;
    let y = output_buffer(ex, len)?;
    let cb = ex.queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    if pipelined {
        assert!(ex.try_encode_dn_pipelined(guard.encoder(), inputs, &state, &y, rows, s)?);
    } else {
        let [v, q, k, b, d] = inputs;
        ex.encode_linear_attn_gated_delta_seq_captures_dk128(
            guard.encoder(),
            v,
            q,
            k,
            b,
            d,
            &state,
            &y,
            rows,
            &[],
            false,
            s,
        )?;
    }
    guard.end();
    commit_and_wait(cb)?;
    Ok((read_output(&y, len)?, read_output(&state, seed.len())?))
}

#[test]
#[ignore = "synthetic Metal DeltaNet scan, no weights"]
fn dn_pipelined_matches_current_scan() -> Result<()> {
    let ex = MetalExecutor::new()?;
    // Exercise every remainder, multiple complete tiles and production GQA.
    for rows in (2..=25).chain([127, 2048]) {
        let s = match rows {
            25 => production_spec(),
            13 => LinearAttentionStepSpec {
                num_key_heads: 4,
                ..spec()
            },
            _ => spec(),
        };
        let kd = s.num_key_heads * 128;
        let vd = s.num_value_heads * 128;
        let mut v = samples(rows * (2 * kd + vd), 7, 0.8, 0.0);
        let mut q = samples(rows * kd, 11, 0.013, 0.0);
        let mut k = samples(rows * kd, 13, 0.15, 0.0);
        let mut b = samples(rows * s.num_value_heads, 17, 0.4, 0.5);
        let mut d = samples(rows * s.num_value_heads, 19, 0.01, 0.99);
        let mut seed = samples(vd * 128, 23, 0.1, 0.0);
        if rows == 12 {
            k[..128].fill(0.0);
            k[0] = 1.0 - f32::EPSILON;
            q[..128].fill(0.0);
            q[0] = 1.0;
            seed[0] = -1.0;
            v[2 * kd] = 2.0 * f32::EPSILON;
            b[0] = 1.0;
            d[0] = 1.0;
        }
        let buffers = [
            ex.upload_f32_buffer(&v, "dn_v")?,
            ex.upload_f32_buffer(&q, "dn_q")?,
            ex.upload_f32_buffer(&k, "dn_k")?,
            ex.upload_f32_buffer(&b, "dn_beta")?,
            ex.upload_f32_buffer(&d, "dn_decay")?,
        ];
        let inputs = buffers.each_ref().map(|b| b.as_ref());
        let (y, state) = scan(&ex, inputs, &seed, rows, s, false)?;
        let (actual, next) = scan(&ex, inputs, &seed, rows, s, true)?;
        compare(&format!("scan rows={rows} y"), &y, &actual, 1e-5);
        compare(&format!("scan rows={rows} state"), &state, &next, 1e-5);
        if rows == 12 {
            assert_eq!(y[0], 0.0);
            assert_eq!(actual[0], -f32::EPSILON * f32::EPSILON);
        }
    }
    Ok(())
}

#[test]
fn dn_vector_prework_layout_cpu() {
    use crate::metal_backend::dn_prefill::vector_prework;
    let mut layout = LinearAttnBatchLayout::contiguous(spec());
    for rows in 0..3 {
        assert!(!vector_prework(rows, layout, 0, 512));
    }
    assert!(vector_prework(3, layout, 0, 512));
    assert!(!vector_prework(12, layout, 4, 512));
    assert!(!vector_prework(12, layout, 0, 513));
    layout.gate_stride += 1;
    assert!(!vector_prework(12, layout, 0, 512));
    layout.gate_stride -= 1;
    layout.qkv_stride += 1;
    assert!(!vector_prework(12, layout, 0, 512));
}

#[test]
#[ignore = "synthetic Metal DeltaNet convolution, state and norm-gate, no weights"]
fn dn_prework_matches_current_rows() -> Result<()> {
    let ex = MetalExecutor::new()?;
    let cases = [
        (3, false),
        (4, true),
        (11, false),
        (12, true),
        (25, true),
        (257, false),
    ];
    check_prework(&ex, spec(), &cases)?;
    check_prework(&ex, production_spec(), &[(25, true)])
}

fn check_prework(
    ex: &MetalExecutor,
    s: LinearAttentionStepSpec,
    cases: &[(usize, bool)],
) -> Result<()> {
    let kd = s.num_key_heads * 128;
    let vd = s.num_value_heads * 128;
    let cd = 2 * kd + vd;
    let vh = s.num_value_heads;
    let upload = |len, seed, scale, bias| {
        ex.buffer_from_slice(&samples(len, seed, scale, bias), "dn_prework_test")
    };
    let w = upload(4 * cd, 7, 0.6, 0.0)?;
    let norm = upload(128, 11, 0.3, 1.0)?;
    let log = upload(vh, 13, 0.5, -2.0)?;
    let bias = upload(vh, 17, 0.5, -1.0)?;
    let initial = samples(vd * 128, 19, 0.2, 0.0);
    for &(rows, packed) in cases {
        let layout = LinearAttnBatchLayout {
            qkv_stride: if packed { cd + vd } else { cd },
            beta_offset: 0,
            gate_offset: if packed { vh as u64 * 4 } else { 0 },
            gate_stride: if packed { vh * 2 } else { vh },
        };
        let qkv = upload(rows * layout.qkv_stride, 23, 1.0, 0.0)?;
        let z = if packed {
            qkv.clone()
        } else {
            upload(rows * vd, 29, 4.0, 0.0)?
        };
        let z_offset = if packed { cd as u64 * 4 } else { 0 };
        let z_stride = if packed { cd + vd } else { vd };
        let b = upload(rows * layout.gate_stride, 31, 2.0, 0.0)?;
        let a = if packed {
            b.clone()
        } else {
            upload(rows * vh, 37, 2.0, 0.0)?
        };
        let run = |prework, pipelined| -> Result<_> {
            let blank = |n| output_buffer(ex, n);
            let history = blank(3 * cd)?;
            write_f32_buffer(&history, &samples(3 * cd, 41, 1.0, 0.0))?;
            let v = blank(rows * cd)?;
            let q = blank(rows * kd)?;
            let k = blank(rows * kd)?;
            let beta = blank(rows * vh)?;
            let decay = blank(rows * vh)?;
            let prepared: [&BufferRef; 5] = [&v, &q, &k, &beta, &decay];
            let cb = ex.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            if prework {
                ex.encode_dn_prework(
                    guard.encoder(),
                    [&qkv, &b, &a, &w, &history, &log, &bias],
                    prepared,
                    rows,
                    s,
                    layout,
                )?;
            } else {
                ex.encode_linear_attn_conv_norm_gates_k4_dk128_batch(
                    guard.encoder(),
                    &qkv,
                    &b,
                    &a,
                    &w,
                    &history,
                    &log,
                    &bias,
                    &v,
                    &q,
                    &k,
                    &beta,
                    &decay,
                    rows,
                    s,
                    layout,
                    true,
                    None,
                )?;
            }
            guard.end();
            commit_and_wait(cb)?;
            let (y, state) = scan(ex, prepared, &initial, rows, s, pipelined)?;
            let y_buf = ex.buffer_from_slice(&y, "dn_norm_input")?;
            let out = blank(rows * vd)?;
            let cb = ex.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            if prework {
                ex.encode_dn_norm_gate(
                    guard.encoder(),
                    [&y_buf, &z, &norm, &out],
                    z_offset,
                    z_stride,
                    rows,
                    s,
                )?;
            } else {
                ex.encode_linear_attn_rms_gate_batch(
                    guard.encoder(),
                    &y_buf,
                    &z,
                    z_offset,
                    z_stride,
                    &norm,
                    &out,
                    rows,
                    s,
                )?;
            }
            guard.end();
            commit_and_wait(cb)?;
            let values = read_output(&v, rows * cd)?
                .chunks_exact(cd)
                .flat_map(|row| row[2 * kd..].iter().copied())
                .collect::<Vec<_>>();
            Ok([
                ("history", read_output(&history, 3 * cd)?),
                ("q", read_output(&q, rows * kd)?),
                ("k", read_output(&k, rows * kd)?),
                ("v", values),
                ("beta", read_output(&beta, rows * vh)?),
                ("decay", read_output(&decay, rows * vh)?),
                ("y", y),
                ("state", state),
                ("gated", read_output(&out, rows * vd)?),
            ])
        };
        let reference = run(false, false)?;
        for pipelined in [false, true] {
            for ((label, expected), (_, actual)) in reference.iter().zip(run(true, pipelined)?) {
                let tolerance = match *label {
                    "history" => 0.0,
                    "gated" => 5e-5,
                    _ => 1e-5,
                };
                compare(
                    &format!(
                        "prework hv={vh} rows={rows} packed={packed} pipe={pipelined} {label}"
                    ),
                    expected,
                    &actual,
                    tolerance,
                );
            }
        }
    }
    Ok(())
}

// Compare the QSA input policy on the same guarded packed, scale and bias
// views. A partial batch must leave all inactive output rows untouched.
fn check_projection_views(ex: &MetalExecutor) -> Result<()> {
    use crate::metal_backend::ops::linear::ProjectionRows;
    let (capacity, k, n) = (33, 512, 64);
    let base = test_affine_varied_u8(n, k)?;
    let input = ex.buffer_from_slice(&samples(capacity * k, 13, 0.1, 0.0), "offset lhs")?;
    let reference = ex.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(base.clone()),
        "unshifted projection",
    )?;
    for sentinel in [0x7fc1, 0x3f80] {
        let shifted = offset_weight(ex, &base, [64, 128, 192], sentinel)?;
        let weight = ex.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(shifted),
            "offset projection",
        )?;
        for rows in [2, 8, 31, 32, 33] {
            for (fast, strict) in [(false, false), (true, false), (true, true)] {
                let run = |weight: &MetalLinearWeightBuffers, planned| -> Result<_> {
                    let output = output_buffer(ex, capacity * n)?;
                    let cb = ex.queue.new_command_buffer();
                    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
                    let paths = capture_dispatch_paths(|| {
                        let enc = guard.encoder();
                        let group = std::iter::once((weight, &*output));
                        if planned {
                            ProjectionRows::prefill(rows, capacity, fast)?
                                .encode_group(ex, enc, &input, k, group)?;
                        } else if fast {
                            ex.encode_shared_input_projections(enc, &input, rows, k, group)?;
                        } else {
                            ex.encode_matmul_weight_buffers(
                                enc, &input, rows, k, weight, &output, true,
                            )?;
                        }
                        Ok(())
                    })?;
                    guard.end();
                    commit_and_wait(cb)?;
                    let mut data = read_output(&output, capacity * n)?;
                    assert!(data[rows * n..]
                        .iter()
                        .all(|v| v.to_bits() == f32::NAN.to_bits()));
                    data.truncate(rows * n);
                    assert!(data.iter().all(|v| v.is_finite()));
                    Ok((
                        data.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                        paths,
                    ))
                };
                let _scope = install_verify_greedy_scope(strict);
                with_verify_strict_override(strict, || {
                    with_row_exact_matmuls(|| {
                        with_fast_matmuls(fast, || -> Result<()> {
                            let expected = run(&reference, false)?;
                            assert!(
                                expected
                                    .1
                                    .iter()
                                    .any(|path| path.contains(&format!(" M={rows} N={n} K={k}"))),
                                "{:?}",
                                expected.1
                            );
                            for planned in [false, true] {
                                let actual = run(&weight, planned)?;
                                assert_eq!(expected, actual, "rows={rows} fast={fast} strict={strict} planned={planned} sentinel={sentinel:x}");
                            }
                            Ok(())
                        })
                    })
                })?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal projection offsets and DeltaNet buffer preflight"]
fn prefill_ops_refuse_short_views_before_dispatch() -> Result<()> {
    use crate::metal_backend::ops::{linear::ProjectionRows, scan::DeltaScan};
    let ex = MetalExecutor::new()?;
    let (rows, k, n) = (32, 128, 64);
    let input = ex.buffer_from_slice(&vec![1.0_f32; rows * k], "preflight input")?;
    let weight = MetalLinearWeightBuffers::Dense {
        rhs: ex.buffer_from_slice(&vec![1.0_f32; n * k], "preflight rhs")?,
        rhs_bf16: None,
        out_dim: n,
        in_dim: k,
    };
    let good = output_buffer(&ex, rows * n)?;
    let short = output_buffer(&ex, rows * n - TAIL - 1)?;
    let cb = ex.queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    let paths = capture_dispatch_paths(|| {
        for fast in [false, true] {
            let plan = ProjectionRows::prefill(rows, 64, fast)?;
            let shorter = ProjectionRows::prefill(rows - 1, rows, fast)?;
            let mut prepared = LinearNaxInput::new(&input, rows, k);
            assert!(matches!(
                shorter.encode_delta(
                    &ex,
                    guard.encoder(),
                    &mut prepared,
                    &weight,
                    &good,
                    Some(crate::runtime_flags::DnU8Gemm::Simd2x2),
                ),
                Err(crate::InferError::Shape(_))
            ));
            let group = [(&weight, &*good), (&weight, &*short)];
            assert!(plan
                .encode_group(&ex, guard.encoder(), &input, k, group.into_iter())
                .is_err());
        }
        Ok(())
    })?;
    assert!(paths.is_empty());
    guard.end();
    commit_and_wait(cb)?;
    assert!(read_output(&good, rows * n)?
        .iter()
        .all(|v| v.to_bits() == f32::NAN.to_bits()));

    let state = output_buffer(&ex, 4 * 128 * 128)?;
    let out = output_buffer(&ex, rows * 4 * 128)?;
    let large = output_buffer(&ex, rows * 1024)?;
    let tiny = output_buffer(&ex, 1)?;
    let inputs: [&BufferRef; 5] = [&large; 5];
    assert!(DeltaScan::new(rows, spec(), inputs, &state, &out, false).is_ok());
    assert!(DeltaScan::new(rows, spec(), inputs, &state, &state, false).is_err());
    assert!(DeltaScan::new(rows, spec(), inputs, &tiny, &out, false).is_err());
    assert!(DeltaScan::new(rows, spec(), inputs, &state, &tiny, false).is_err());
    // Each alias has room for the widest input and its destination.
    let wide_out = output_buffer(&ex, rows * 1024)?;
    assert!(DeltaScan::new(rows, spec(), inputs, &state, &wide_out, true).is_ok());
    for slot in 0..5 {
        for alias in [&tiny, &state, &wide_out] {
            let mut invalid = inputs;
            invalid[slot] = alias;
            assert!(DeltaScan::new(rows, spec(), invalid, &state, &wide_out, true).is_err());
        }
    }
    check_projection_views(&ex)
}
