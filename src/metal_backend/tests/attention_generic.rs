// Oracles without sinks: same bf16 inputs and same threshold as the d256 NAX.
fn generic_attention_spec(
    seq: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> PrefillAttentionSpec {
    PrefillAttentionSpec {
        seq,
        hidden_dim: q_heads * head_dim,
        q_heads,
        kv_heads,
        head_dim,
        rope_dims: head_dim,
        rope_frequency_dim: head_dim,
        rope_theta: 10_000.0,
        attn_scalar: head_dim as f32,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    }
}

#[test]
fn causal_attention_generic_shape_scope() {
    for d in [128, 256] {
        for (qh, kvh) in [(32, 8), (32, 4), (64, 8), (15, 5), (7, 1), (3, 3)] {
            assert!(attention::prefill_attn_steel_supported(
                generic_attention_spec(257, qh, kvh, d)
            ));
            assert!(!attention::prefill_attn_steel_supported(
                generic_attention_spec(256, qh, kvh, d)
            ));
        }
        for (qh, kvh) in [(0, 0), (0, 1), (1, 0), (4, 8), (7, 2)] {
            assert!(!attention::prefill_attn_steel_supported(
                generic_attention_spec(257, qh, kvh, d)
            ));
        }
    }
    assert!(!attention::prefill_attn_steel_supported(
        generic_attention_spec(257, 32, 8, 64)
    ));
    assert!(!attention::prefill_attn_steel_supported(
        PrefillAttentionSpec {
            window: Some(128),
            ..generic_attention_spec(257, 32, 8, 128)
        }
    ));
}

#[test]
fn attention_effective_window_includes_prefix() {
    let spec = generic_attention_spec(33, 4, 2, 128);
    for (window, expected) in [
        (0, Some(0)),
        (33, Some(33)),
        (272, Some(272)),
        (273, None),
        (274, None),
        (usize::MAX, None),
    ] {
        assert_eq!(
            PrefillAttentionSpec {
                window: Some(window),
                ..spec
            }
            .with_effective_window(273)
            .window,
            expected,
        );
    }
}

fn assert_attention_close(got: &[f32], want: &[f32], label: &str) -> f32 {
    assert_eq!(got.len(), want.len(), "{label}");
    assert!(
        got.iter().chain(want).all(|x| x.is_finite()),
        "{label}: non-finite"
    );
    let gap = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        gap <= NAX_D256_TOLERANCE,
        "{label}: {gap:e} > {NAX_D256_TOLERANCE:e}"
    );
    gap
}

/// Production chunked call, including a KV capacity larger than the prefix
/// and the bf16 mirror. No sinks buffer is bound.
fn generic_attention_chunk(
    executor: &MetalExecutor,
    tensors: (&Tensor, &Tensor, &Tensor),
    spec: PrefillAttentionSpec,
    mirror: bool,
) -> Result<Vec<f32>> {
    let (q, k, v) = tensors;
    let (kv_rows, kv_dim) = k.as_matrix()?;
    let kv_capacity = kv_rows + 37;
    let q_buf = executor.upload_f32_buffer(q.data(), "oracle_q")?;
    let k_buf = executor.upload_f32_buffer(k.data(), "oracle_k")?;
    let v_buf = executor.upload_f32_buffer(v.data(), "oracle_v")?;
    let out = executor.uncached_f32_buffer(q.len(), "oracle_out")?;
    let k16 = executor.private_bf16_buffer(kv_capacity * kv_dim, "oracle_k16")?;
    let v16 = executor.private_bf16_buffer(kv_capacity * kv_dim, "oracle_v16")?;
    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    if mirror {
        executor.encode_f32_to_bf16(enc, &k_buf, &k16, k.len())?;
        executor.encode_f32_to_bf16(enc, &v_buf, &v16, v.len())?;
    }
    executor.encode_causal_attention_prefill_chunk(
        enc,
        &q_buf,
        &k_buf,
        &v_buf,
        &out,
        spec,
        kv_rows,
        kv_capacity,
        mirror.then_some([k16.as_ref(), v16.as_ref()]),
        true,
    )?;
    guard.end();
    commit_and_wait(cb)?;
    read_f32_buffer(&out, q.len())
}

/// A window with no effect must pick the same kernel, not only the same
/// mask. The prefix of a chunk counts in the window bound.
#[test]
fn windowed_attention_nax_full_window_and_truncated_window() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 273;
    for d in [128, 256] {
        let spec = generic_attention_spec(SEQ, 4, 2, d);
        if executor.causal_attention_prefill_nax(spec).is_none() {
            eprintln!("NAX d{d} missing: windowed oracle skipped");
            continue;
        }
        let (q, k, v) = causal_attention_inputs(SEQ, 4, 2, d)?;
        let qb = executor.upload_f32_buffer(q.data(), "window_q")?;
        let kb = executor.upload_f32_buffer(k.data(), "window_k")?;
        let vb = executor.upload_f32_buffer(v.data(), "window_v")?;
        let out = executor.uncached_f32_buffer(q.len(), "window_out")?;
        let run = |spec: PrefillAttentionSpec, windowed: bool| -> Result<Vec<f32>> {
            let cb = executor.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let guard = EncoderEndGuard::new(enc);
            if windowed {
                executor.encode_windowed_attention_prefill(enc, &qb, &kb, &vb, &out, spec)?;
            } else {
                executor.encode_causal_attention_prefill(enc, &qb, &kb, &vb, &out, spec)?;
            }
            guard.end();
            commit_and_wait(cb)?;
            read_f32_buffer(&out, q.len())
        };
        let causal = run(spec, false)?;
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for window in [SEQ, SEQ + 1] {
            let full = PrefillAttentionSpec {
                window: Some(window),
                ..spec
            };
            assert!(executor.causal_attention_prefill_chunk_supported(full));
            for windowed in [false, true] {
                assert_eq!(bits(&run(full, windowed)?), bits(&causal));
            }
            let tail = tail_rows(&q, 33)?;
            for mirror in [false, true] {
                let chunk = PrefillAttentionSpec { seq: 33, ..spec };
                let expected = generic_attention_chunk(&executor, (&tail, &k, &v), chunk, mirror)?;
                let got = generic_attention_chunk(
                    &executor,
                    (&tail, &k, &v),
                    PrefillAttentionSpec {
                        window: Some(window),
                        ..chunk
                    },
                    mirror,
                )?;
                assert_eq!(bits(&got), bits(&expected));
            }
        }
        for window in [1, SEQ - 1] {
            let truncated = PrefillAttentionSpec {
                window: Some(window),
                ..spec
            };
            assert!(!executor.causal_attention_prefill_chunk_supported(truncated));
            let got = run(truncated, true)?;
            // The last query only sees the last `window` keys.
            let tq = tail_rows(&q, window)?;
            let tk = tail_rows(&k, window)?;
            let tv = tail_rows(&v, window)?;
            let expected =
                cpu_causal_attention_selected_rows_gqa(&tq, &tk, &tv, 4, 2, &[window - 1])?;
            assert_close_eps(&got[(SEQ - 1) * 4 * d..], &expected[0].1, 2.0e-5);
            assert_ne!(bits(&got), bits(&causal));
            // Even with a single query, the window does not cover the KV.
            let tail = tail_rows(&q, 1)?;
            assert!(generic_attention_chunk(
                &executor,
                (&tail, &k, &v),
                PrefillAttentionSpec {
                    seq: 1,
                    ..truncated
                },
                false,
            )
            .is_err());
        }
    }
    Ok(())
}

fn generic_attention_oracle(
    executor: &MetalExecutor,
    seq: usize,
    qh: usize,
    kvh: usize,
    d: usize,
) -> Result<()> {
    let spec = generic_attention_spec(seq, qh, kvh, d);
    assert!(
        executor.causal_attention_prefill_nax(spec).is_some(),
        "NAX d{d} missing: oracle not run"
    );
    assert!(executor.causal_attention_prefill_chunk_supported(spec));
    let round = |t: Tensor| {
        Tensor::from_vec(
            t.shape().to_vec(),
            t.data().iter().copied().map(bf16_round).collect(),
        )
    };
    let (q, k, v) = causal_attention_inputs(seq, qh, kvh, d)?;
    let (q, k, v) = (round(q)?, round(k)?, round(v)?);
    let got = executor.causal_attention_prefill(&q, &k, &v, qh, kvh)?;
    let (pipeline, threads) = if d == 128 && (qh, kvh) == (32, 4) {
        (&executor.causal_attention_prefill_batch_long_d128_f32, 32)
    } else if seq <= 2048 {
        (&executor.causal_attention_prefill_mid_f32, 256)
    } else {
        (&executor.causal_attention_prefill_long_f32, 256)
    };
    let naive =
        causal_attention_prefill_with_pipeline(executor, &q, &k, &v, qh, kvh, pipeline, threads)?;
    let gap = assert_attention_close(got.data(), naive.data(), "NAX/naive");
    let mut rows = vec![
        0,
        1,
        16,
        31,
        32,
        33,
        48,
        63,
        64,
        65,
        seq / 2,
        seq - 2,
        seq - 1,
    ];
    let tile = (seq - 1) / 64 * 64;
    rows.extend(
        [tile, tile + 16, tile + 32, tile + 48]
            .into_iter()
            .filter(|&r| r < seq),
    );
    rows.sort_unstable();
    rows.dedup();
    let expected = cpu_causal_attention_selected_rows_gqa(&q, &k, &v, qh, kvh, &rows)?;
    for (row, want) in expected {
        let start = row * qh * d;
        assert_attention_close(&got.data()[start..start + qh * d], &want, "NAX/CPU");
        assert_attention_close(&naive.data()[start..start + qh * d], &want, "naive/CPU");
    }
    // Unaligned offsets, partial Q tail and each row group.
    for chunk in [1, 31, 32, 33, 63, 64, 65] {
        let tail = tail_rows(&q, chunk)?;
        let chunk_spec = PrefillAttentionSpec { seq: chunk, ..spec };
        let a = generic_attention_chunk(executor, (&tail, &k, &v), chunk_spec, false)?;
        let b = generic_attention_chunk(executor, (&tail, &k, &v), chunk_spec, true)?;
        assert!(
            a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "mirror differs"
        );
        assert_attention_close(
            &a,
            &got.data()[(seq - chunk) * qh * d..],
            "morceau/bloc complet",
        );
    }
    eprintln!("generic NAX d{d} {qh}/{kvh} seq={seq}: naive gap {gap:e}, CPU and chunks OK");
    Ok(())
}

#[test]
fn causal_attention_generic_nax_matches_naive_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if executor.causal_attention_prefill_nax_d128.is_none() {
        eprintln!("NAX d128 missing: short oracle skipped");
        return Ok(());
    }
    for (qh, kvh) in [(32, 8), (32, 4), (64, 8), (15, 5), (7, 1), (3, 3)] {
        generic_attention_oracle(&executor, 257, qh, kvh, 128)?;
    }
    for (qh, kvh) in [(32, 8), (32, 4), (64, 8)] {
        generic_attention_oracle(&executor, 319, qh, kvh, 256)?;
    }
    Ok(())
}

/// Explicit long matrix, with no benchmark repetitions. Fails if the GPU
/// or the NAX is missing: a requested validation must not pass by skipping.
#[test]
#[ignore = "synthetic long attention requires NAX d128 and d256"]
fn causal_attention_generic_nax_long_oracle() -> Result<()> {
    let executor = MetalExecutor::new()?;
    for d in [128, 256] {
        for (qh, kvh) in [(32, 8), (32, 4), (64, 8)] {
            for seq in [273, 1069, 2049, 4097, 8191, 8192] {
                generic_attention_oracle(&executor, seq, qh, kvh, d)?;
            }
        }
    }
    Ok(())
}

#[test]
fn causal_attention_generic_nax_missing_falls_back() -> Result<()> {
    let Some(mut executor) = test_executor()? else {
        return Ok(());
    };
    executor.causal_attention_prefill_nax_d128 = None;
    let spec = generic_attention_spec(257, 32, 8, 128);
    assert!(!executor.causal_attention_prefill_chunk_supported(spec));
    let (q, k, v) = causal_attention_inputs(257, 32, 8, 128)?;
    let got = executor.causal_attention_prefill(&q, &k, &v, 32, 8)?;
    let naive = causal_attention_prefill_with_pipeline(
        &executor,
        &q,
        &k,
        &v,
        32,
        8,
        &executor.causal_attention_prefill_mid_f32,
        256,
    )?;
    assert_eq!(got.data(), naive.data());
    executor.causal_attention_prefill_steel_nax_d256 = None;
    // Without NAX, the new d256 shapes must also take the Steel f32 path.
    if executor.causal_attention_prefill_steel_d256_f32.is_some() {
        for (qh, kvh) in [(32, 8), (32, 4), (64, 8)] {
            let spec = generic_attention_spec(257, qh, kvh, 256);
            assert!(executor.causal_attention_prefill_chunk_supported(spec));
            let (q, k, v) = causal_attention_inputs(257, qh, kvh, 256)?;
            let got = executor.causal_attention_prefill(&q, &k, &v, qh, kvh)?;
            let expected = cpu_causal_attention_selected_rows_gqa(
                &q,
                &k,
                &v,
                qh,
                kvh,
                &[0, 31, 32, 63, 64, 255, 256],
            )?;
            for (row, want) in expected {
                let start = row * qh * 256;
                assert_attention_close(
                    &got.data()[start..start + qh * 256],
                    &want,
                    "repli Steel/CPU",
                );
            }
        }
    }
    executor.causal_attention_prefill_steel_d256_f32 = None;
    assert!(
        !executor.causal_attention_prefill_chunk_supported(generic_attention_spec(257, 32, 8, 256))
    );
    Ok(())
}

/// Resumes the kb_attn_d128 probe: f32 inputs, commit_and_wait median,
/// same naive production kernels and NAX including the Q/K/V conversions.
/// The pipeline is removed for A and restored for B, without changing the global flags.
#[test]
#[ignore = "A/B microbench under the GPU lock, reserved for explicit measurements"]
fn causal_attention_generic_nax_ab() -> Result<()> {
    let mut executor = MetalExecutor::new()?;
    assert!(
        executor
            .causal_attention_prefill_nax(generic_attention_spec(257, 32, 8, 128))
            .is_some(),
        "NAX d128 missing or disabled"
    );
    let reps = crate::runtime_flags::env_var("KB_REPS")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(7)
        .max(1);
    for (qh, kvh) in [(32, 8), (32, 4), (64, 8)] {
        for seq in [2048, 4096, 8192] {
            let spec = generic_attention_spec(seq, qh, kvh, 128);
            let q: Vec<f32> = (0..seq * qh * 128)
                .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.02)
                .collect();
            let k: Vec<f32> = (0..seq * kvh * 128)
                .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.02)
                .collect();
            let v: Vec<f32> = (0..k.len())
                .map(|i| ((i * 3 % 17) as f32 - 8.0) * 0.03)
                .collect();
            let qb = executor.upload_f32_buffer(&q, "ab_q")?;
            let kb = executor.upload_f32_buffer(&k, "ab_k")?;
            let vb = executor.upload_f32_buffer(&v, "ab_v")?;
            let out = executor.uncached_f32_buffer(q.len(), "ab_out")?;
            let nax = executor.causal_attention_prefill_nax_d128.take();
            let mut outputs = Vec::new();
            let mut medians = Vec::new();
            for mode in ["naive", "NAX + Q/K/V bf16"] {
                let mut times = Vec::new();
                for _ in 0..reps {
                    let cb = executor.queue.new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    let guard = EncoderEndGuard::new(enc);
                    executor.encode_causal_attention_prefill(enc, &qb, &kb, &vb, &out, spec)?;
                    guard.end();
                    let now = std::time::Instant::now();
                    commit_and_wait(cb)?;
                    times.push(now.elapsed().as_secs_f64());
                }
                outputs.push(read_f32_buffer(&out, q.len())?);
                times.sort_by(f64::total_cmp);
                medians.push(times[times.len() / 2]);
                eprintln!(
                    "A/B d128 {qh}/{kvh} seq={seq} {mode}: min {:.3} median {:.3} max {:.3} ms",
                    times[0] * 1e3,
                    times[times.len() / 2] * 1e3,
                    times[times.len() - 1] * 1e3
                );
                executor.causal_attention_prefill_nax_d128 =
                    nax.as_ref().map(|p| attention::NaxCausalAttention {
                        pipeline: p.pipeline.clone(),
                        shape: p.shape,
                    });
            }
            let gap = assert_attention_close(&outputs[0], &outputs[1], "A/B f32 naive/NAX");
            eprintln!("A/B gain {:.2}x, gap {gap:e}", medians[0] / medians[1]);
        }
    }
    Ok(())
}

/// To run in two distinct processes: NAX=0 then STEEL_D256=0.
#[test]
#[ignore = "synthetic attention requires NAX hardware and separate kill-switch runs"]
fn causal_attention_generic_kill_switch() -> Result<()> {
    assert!(
        !crate::runtime_flags::prefill_attn_nax_enabled()
            || !crate::runtime_flags::prefill_attn_steel_d256_enabled(),
        "disable NAX or STEEL_D256 for this oracle"
    );
    let executor = MetalExecutor::new()?;
    for (qh, kvh) in [(32, 8), (32, 4), (64, 8)] {
        let spec = generic_attention_spec(257, qh, kvh, 128);
        assert!(executor.causal_attention_prefill_nax(spec).is_none());
        assert!(!executor.causal_attention_prefill_chunk_supported(spec));
        let (q, k, v) = causal_attention_inputs(257, qh, kvh, 128)?;
        let got = executor.causal_attention_prefill(&q, &k, &v, qh, kvh)?;
        let (pipeline, threads) =
            if (qh, kvh) == (32, 4) && crate::runtime_flags::prefill_attn_batch_mid_30b_enabled() {
                (&executor.causal_attention_prefill_batch_long_d128_f32, 32)
            } else {
                (&executor.causal_attention_prefill_mid_f32, 256)
            };
        let naive = causal_attention_prefill_with_pipeline(
            &executor, &q, &k, &v, qh, kvh, pipeline, threads,
        )?;
        assert_eq!(got.data(), naive.data());
    }
    Ok(())
}
