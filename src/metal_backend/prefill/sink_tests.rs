//! Flint prefill: attention with learned sinks (full and windowed, tiled Steel
//! and F3 kernel, in one block and in chunks) and row-wise sigmoid routing
//! against the CPU oracle, and bit-for-bit equivalence of the F3 kernel with a
//! neutral sink against the Qwen d128 kernel without sink.

use super::*;
use crate::decoder::attention_probs_in_place;

/// GQA 8 and d = 128 like flint, with fewer Q heads to keep the CPU oracle
/// fast in debug: the kernel depends on the number of heads only through the grid.
const Q_HEADS: usize = 8;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 128;
const WINDOW: usize = 513;
/// Sink negative enough for a null `exp` and an unchanged max, without `-inf`
/// (the kernels are compiled with fast-math).
const NEUTRAL_SINK: f32 = -1.0e30;

fn test_executor() -> Result<Option<MetalExecutor>> {
    match MetalExecutor::new() {
        Ok(executor) => Ok(Some(executor)),
        Err(InferError::Metal(message)) if message.contains("no Metal device") => Ok(None),
        Err(error) => Err(error),
    }
}

fn pattern(len: usize, modulo: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7919 % modulo) as f32 - modulo as f32 / 2.0) * scale)
        .collect()
}

/// Varied sinks; head 3 dominates the scores to exercise the rescaling when
/// the sink holds the maximum.
fn sinks(heads: usize) -> Vec<f32> {
    (0..heads)
        .map(|head| {
            if head == 3 {
                8.0
            } else {
                head as f32 * 0.5 - 2.0
            }
        })
        .collect()
}

fn spec(
    seq: usize,
    q_heads: usize,
    kv_heads: usize,
    window: Option<usize>,
) -> PrefillAttentionSpec {
    PrefillAttentionSpec {
        seq,
        hidden_dim: q_heads * HEAD_DIM,
        q_heads,
        kv_heads,
        head_dim: HEAD_DIM,
        rope_dims: 0,
        rope_frequency_dim: 0,
        rope_theta: 10_000.0,
        attn_scalar: HEAD_DIM as f32,
        window,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    }
}

/// CPU oracle: `q·k/√d` scores over the causal window, probabilities through
/// `attention_probs_in_place` (the kernel of the flint CPU oracle), weighted sum.
/// The local query `pos` is at absolute position `q_off + pos`; only
/// the `rows` rows are computed, the others stay zero.
fn cpu_sink_attention(
    q: &[f32],
    (keys, values): (&[f32], &[f32]),
    spec: PrefillAttentionSpec,
    sinks: &[f32],
    q_off: usize,
    rows: &[usize],
) -> Vec<f32> {
    let (q_dim, kv_dim) = (spec.q_heads * HEAD_DIM, spec.kv_heads * HEAD_DIM);
    let group = spec.q_heads / spec.kv_heads;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let mut out = vec![0.0_f32; spec.seq * q_dim];
    for &pos in rows {
        let abs = q_off + pos;
        let start = spec
            .window
            .map_or(0, |window| (abs + 1).saturating_sub(window));
        for head in 0..spec.q_heads {
            let kv_head = head / group;
            let query = &q[pos * q_dim + head * HEAD_DIM..][..HEAD_DIM];
            let mut scores = (start..=abs)
                .map(|row| {
                    let key = &keys[row * kv_dim + kv_head * HEAD_DIM..][..HEAD_DIM];
                    query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect::<Vec<_>>();
            attention_probs_in_place(&mut scores, Some(sinks[head]));
            let dst = &mut out[pos * q_dim + head * HEAD_DIM..][..HEAD_DIM];
            for (offset, prob) in scores.iter().enumerate() {
                let value = &values[(start + offset) * kv_dim + kv_head * HEAD_DIM..][..HEAD_DIM];
                for (acc, v) in dst.iter_mut().zip(value) {
                    *acc += prob * v;
                }
            }
        }
    }
    out
}

/// bf16 rounding (RNE) of an f32 K/V, widened back to f32: what a kernel reads on
/// the same K/V stored in bf16.
fn bf16_rounded(data: &[f32]) -> Vec<f32> {
    crate::metal_backend::buffers::f32_slice_to_bf16(data)
        .into_iter()
        .map(|bits| f32::from_bits(u32::from(bits) << 16))
        .collect()
}

/// Test K or V, in f32 or rounded and stored in bf16.
fn upload_kv(
    executor: &MetalExecutor,
    data: &[f32],
    bf16: bool,
    label: &'static str,
) -> Result<metal::Buffer> {
    if !bf16 {
        return executor.upload_f32_buffer(data, label);
    }
    let buffer = executor.uncached_bf16_buffer(data.len(), label)?;
    write_u16_buffer_at(
        &buffer,
        0,
        &crate::metal_backend::buffers::f32_slice_to_bf16(data),
    )?;
    Ok(buffer)
}

/// GPU prefill attention: kernel with sinks if `sinks` (Steel or F3 depending on
/// `executor.prefill_sink_steel`, K/V stored in bf16 if `kv_bf16`), otherwise the
/// d128 without sink. The `spec.seq` queries are the last of the rows of
/// `keys`/`values`.
fn gpu_attention(
    executor: &MetalExecutor,
    (q, keys, values): (&[f32], &[f32], &[f32]),
    spec: PrefillAttentionSpec,
    sinks: Option<&[f32]>,
    kv_bf16: bool,
) -> Result<Vec<f32>> {
    let kv_rows = keys.len() / (spec.kv_heads * HEAD_DIM);
    let q_buffer = executor.upload_f32_buffer(q, "sink_test_q")?;
    let k_buffer = upload_kv(executor, keys, kv_bf16, "sink_test_k")?;
    let v_buffer = upload_kv(executor, values, kv_bf16, "sink_test_v")?;
    let out_buffer = executor.uncached_f32_buffer(q.len(), "sink_test_out")?;
    let sinks_buffer = sinks
        .map(|sinks| executor.upload_f32_buffer(sinks, "sink_test_sinks"))
        .transpose()?;
    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let encoded = match &sinks_buffer {
        Some(sinks_buffer) => executor.encode_attention_prefill_sink(
            encoder,
            &q_buffer,
            &k_buffer,
            &v_buffer,
            &out_buffer,
            sinks_buffer,
            spec,
            kv_rows,
            kv_bf16,
        ),
        None => executor.encode_causal_attention_prefill(
            encoder,
            &q_buffer,
            &k_buffer,
            &v_buffer,
            &out_buffer,
            spec,
        ),
    };
    encoder.end_encoding();
    encoded?;
    commit_and_wait(command_buffer)?;
    read_f32_buffer(&out_buffer, q.len())
}

fn inputs(seq: usize, q_heads: usize, kv_heads: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (
        pattern(seq * q_heads * HEAD_DIM, 97, 0.02),
        pattern(seq * kv_heads * HEAD_DIM, 89, 0.02),
        pattern(seq * kv_heads * HEAD_DIM, 83, 0.01),
    )
}

/// Rows compared to the CPU oracle: all up to 1100, then a
/// regular sample and the end (the CPU oracle is O(n²) in debug).
fn oracle_rows(seq: usize) -> Vec<usize> {
    if seq <= 1100 {
        return (0..seq).collect();
    }
    (0..seq).step_by(37).chain(seq - 3..seq).collect::<Vec<_>>()
}

fn row_gap(got: &[f32], want: &[f32], rows: &[usize], q_dim: usize) -> f32 {
    rows.iter()
        .flat_map(|&row| {
            got[row * q_dim..][..q_dim]
                .iter()
                .zip(&want[row * q_dim..][..q_dim])
        })
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

/// The Steel d128 with sinks (f32 and bf16 K/V) must compile: otherwise the
/// tests below would only measure the F3 kernel.
fn steel_executor() -> Result<Option<MetalExecutor>> {
    let mut executor = test_executor()?;
    if let Some(executor) = executor.as_mut() {
        // NAX (opt-in) would take precedence over the bf16 Steel: these tests
        // measure Steel and F3 whatever the environment.
        executor.attention_prefill_nax_sink_d128 = None;
        executor.attention_prefill_nax_sink_d128_window = None;
        assert!(
            executor.attention_prefill_steel_sink_d128_f32.is_some(),
            "Steel d128 pipeline with sinks missing"
        );
        assert!(
            executor.attention_prefill_steel_sink_d128_kv_bf16.is_some(),
            "Steel d128 pipeline with sinks and bf16 K/V missing"
        );
    }
    Ok(executor)
}

/// Lengths around the flint window (513, current token included), a
/// Steel tile edge (BQ32, BK16) and beyond the 256/2048 thresholds of the
/// kernels without sink, full and windowed, through Steel and through F3: each against
/// the CPU, and Steel against F3 on all rows. Two regimes: the
/// soft scores of `inputs`, then ×10 scores with ±8 sinks, where the
/// maximum alternates between the sink and the scores and forces the rescaling.
/// bf16 K/V (except at 4000, for the oracle duration): against the CPU on the
/// rounded K/V, and bit for bit against the f32 variant fed with the same
/// rounded K/V, since the `float(bfloat)` widening is exact.
#[test]
fn prefill_sink_attention_matches_cpu_oracle() -> Result<()> {
    let Some(mut executor) = steel_executor()? else {
        return Ok(());
    };
    let hard_sinks = (0..Q_HEADS)
        .map(|head| if head % 2 == 0 { 8.0 } else { -8.0 })
        .collect::<Vec<_>>();
    let q_dim = Q_HEADS * HEAD_DIM;
    for (q_scale, sinks) in [(1.0_f32, sinks(Q_HEADS)), (10.0, hard_sinks)] {
        for seq in [1, 300, 513, 514, 1100, 4000] {
            let (q, keys, values) = inputs(seq, Q_HEADS, KV_HEADS);
            let q = q.iter().map(|value| value * q_scale).collect::<Vec<_>>();
            let rows = oracle_rows(seq);
            let (keys_bf16, values_bf16) = (bf16_rounded(&keys), bf16_rounded(&values));
            for (window, kv_bf16) in [None, Some(WINDOW)]
                .into_iter()
                .flat_map(|window| [(window, false), (window, true)])
                .filter(|&(_, kv_bf16)| !kv_bf16 || seq <= 1100)
            {
                let label = format!("q×{q_scale} seq={seq} window={window:?} kv_bf16={kv_bf16}");
                let spec = spec(seq, Q_HEADS, KV_HEADS, window);
                let (keys, values) = if kv_bf16 {
                    (&keys_bf16, &values_bf16)
                } else {
                    (&keys, &values)
                };
                let want = cpu_sink_attention(&q, (keys, values), spec, &sinks, 0, &rows);
                let mut outputs = Vec::new();
                for steel in [false, true] {
                    executor.prefill_sink_steel = steel;
                    let got =
                        gpu_attention(&executor, (&q, keys, values), spec, Some(&sinks), kv_bf16)?;
                    let gap = row_gap(&got, &want, &rows, q_dim);
                    // Outputs of order 1e-2: only the accumulation order
                    // (online softmax, simd_sum or MMA) and `fast::exp`/`exp2`
                    // separate the GPU from the CPU.
                    assert!(gap <= 1.0e-5, "{label} steel={steel}: CPU gap {gap}");
                    println!("{label} steel={steel}: CPU gap {gap:.2e}");
                    if kv_bf16 {
                        let widened = gpu_attention(
                            &executor,
                            (&q, keys, values),
                            spec,
                            Some(&sinks),
                            false,
                        )?;
                        assert!(
                            got.iter()
                                .zip(&widened)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{label} steel={steel}: K/V bf16 != f32 rounded"
                        );
                    }
                    outputs.push(got);
                }
                let all_rows = (0..seq).collect::<Vec<_>>();
                let gap = row_gap(&outputs[0], &outputs[1], &all_rows, q_dim);
                assert!(gap <= 1.0e-5, "{label}: Steel vs F3 {gap}");
                println!("{label}: Steel vs F3 {gap:.2e}");
            }
        }
    }
    Ok(())
}

/// Chunked queries (absolute positions `kv_rows - seq + pos`, K/V of the
/// prefix already written) against the same computation in one block, cuts aligned or
/// not on the Steel tiles and on the window: same bytes, since each
/// row repeats the same operations (the fully masked K tiles
/// only add exact zeros in Steel).
#[test]
fn prefill_sink_attention_chunks_match_single_block() -> Result<()> {
    let Some(mut executor) = steel_executor()? else {
        return Ok(());
    };
    let sinks = sinks(Q_HEADS);
    let (q_dim, kv_dim) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let seq = 1100;
    let (q, keys, values) = inputs(seq, Q_HEADS, KV_HEADS);
    for (steel, kv_bf16) in [(false, false), (true, false), (false, true), (true, true)] {
        executor.prefill_sink_steel = steel;
        for window in [None, Some(WINDOW)] {
            let single = gpu_attention(
                &executor,
                (&q, &keys, &values),
                spec(seq, Q_HEADS, KV_HEADS, window),
                Some(&sinks),
                kv_bf16,
            )?;
            for chunk in [1, 256, 300, 513] {
                let mut chunked = Vec::with_capacity(single.len());
                for start in (0..seq).step_by(chunk) {
                    let end = (start + chunk).min(seq);
                    chunked.extend(gpu_attention(
                        &executor,
                        (
                            &q[start * q_dim..end * q_dim],
                            &keys[..end * kv_dim],
                            &values[..end * kv_dim],
                        ),
                        spec(end - start, Q_HEADS, KV_HEADS, window),
                        Some(&sinks),
                        kv_bf16,
                    )?);
                }
                assert!(
                    single
                        .iter()
                        .zip(&chunked)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "steel={steel} kv_bf16={kv_bf16} window={window:?} chunks of {chunk} != one block"
                );
            }
        }
    }
    Ok(())
}

/// A neutral sink and no window yield, through the F3 kernel, the exact
/// bytes of the Qwen d128 kernel without sink
/// (`causal_attention_prefill_batch_long_d128_f32`, chosen for 32/4/128 between
/// 257 and 2048 positions), which stayed textually unchanged.
#[test]
fn prefill_sink_attention_neutral_is_bit_identical_to_d128() -> Result<()> {
    let Some(mut executor) = test_executor()? else {
        return Ok(());
    };
    if !crate::runtime_flags::prefill_attn_batch_mid_30b_enabled() {
        return Ok(());
    }
    executor.prefill_sink_steel = false;
    // This oracle compares the two naive f32 kernels; NAX converts its
    // inputs to bf16 and has its own oracles against the naive kernel and the CPU.
    executor.causal_attention_prefill_nax_d128 = None;
    let (q_heads, kv_heads, seq) = (32, 4, 300);
    let (q, keys, values) = inputs(seq, q_heads, kv_heads);
    let spec = spec(seq, q_heads, kv_heads, None);
    let neutral = vec![NEUTRAL_SINK; q_heads];
    let with_sink = gpu_attention(&executor, (&q, &keys, &values), spec, Some(&neutral), false)?;
    let without = gpu_attention(&executor, (&q, &keys, &values), spec, None, false)?;
    assert!(
        with_sink
            .iter()
            .zip(&without)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "neutral sink != d128 without sink"
    );
    Ok(())
}

/// Row-wise sigmoid routing (prefill) against `sigmoid_top_weights`: 256
/// experts top-6 like flint, including scores saturated at 1.0 tie-broken by index.
#[test]
fn topk_sigmoid_rows_matches_cpu_routing() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (rows, experts, top_k) = (5, 256, 6);
    let mut logits = (0..rows * experts)
        .map(|i| ((i * 37) % 251) as f32 * 0.05 - 6.0)
        .collect::<Vec<_>>();
    for index in [200, 17, 90, 4] {
        logits[2 * experts + index] = 30.0 + index as f32;
    }
    let logits_buffer = executor.upload_f32_buffer(&logits, "topk_sigmoid_rows_logits")?;
    let indices_buffer = executor.uncached_u32_buffer(rows * top_k, "topk_sigmoid_rows_idx")?;
    let scores_buffer = executor.uncached_f32_buffer(rows * top_k, "topk_sigmoid_rows_w")?;
    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let encoded = executor.encode_topk_sigmoid_rows(
        encoder,
        &logits_buffer,
        &indices_buffer,
        &scores_buffer,
        rows,
        experts,
        top_k,
    );
    encoder.end_encoding();
    encoded?;
    commit_and_wait(command_buffer)?;
    let indices = read_u32_buffer(&indices_buffer, rows * top_k)?;
    let scores = read_f32_buffer(&scores_buffer, rows * top_k)?;
    for row in 0..rows {
        let (want_indices, want_scores) =
            crate::mlp::sigmoid_top_weights(&logits[row * experts..][..experts], top_k);
        let got_indices = indices[row * top_k..][..top_k]
            .iter()
            .map(|&index| index as usize)
            .collect::<Vec<_>>();
        assert_eq!(got_indices, want_indices, "row {row}: selection");
        for (got, want) in scores[row * top_k..][..top_k].iter().zip(&want_scores) {
            assert!((got - want).abs() <= 1.0e-6, "row {row}: {got} != {want}");
        }
    }
    Ok(())
}

/// f64 oracle of full attention with sinks (no window), all rows.
fn f64_sink_attention(
    q: &[f32],
    (keys, values): (&[f32], &[f32]),
    seq: usize,
    sinks: &[f32],
) -> Vec<f64> {
    let (q_dim, kv_dim) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let group = Q_HEADS / KV_HEADS;
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();
    let mut out = vec![0.0_f64; seq * q_dim];
    for pos in 0..seq {
        for head in 0..Q_HEADS {
            let kv_head = head / group;
            let query = &q[pos * q_dim + head * HEAD_DIM..][..HEAD_DIM];
            let scores = (0..=pos)
                .map(|row| {
                    let key = &keys[row * kv_dim + kv_head * HEAD_DIM..][..HEAD_DIM];
                    query
                        .iter()
                        .zip(key)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>()
                        * scale
                })
                .collect::<Vec<_>>();
            let sink = f64::from(sinks[head]);
            let max = scores.iter().copied().fold(sink, f64::max);
            let weights = scores
                .iter()
                .map(|score| (score - max).exp())
                .collect::<Vec<_>>();
            let denom = (sink - max).exp() + weights.iter().sum::<f64>();
            let dst = &mut out[pos * q_dim + head * HEAD_DIM..][..HEAD_DIM];
            for (row, weight) in weights.iter().enumerate() {
                let value = &values[row * kv_dim + kv_head * HEAD_DIM..][..HEAD_DIM];
                for (acc, v) in dst.iter_mut().zip(value) {
                    *acc += weight / denom * f64::from(*v);
                }
            }
        }
    }
    out
}

/// Real scores of large amplitude (up to ~700 nats): Steel and F3
/// against an f64 oracle, in per-row relative gap. Measured on 2026-10-30:
/// F3 ≤ 3.9e-6, Steel ≤ 1.5e-5 (the scale applied after the product, in
/// base 2, loses a bit more on large scores), well below the
/// 5.5e-3 GPU/CPU gap seen at the output of layer 0 of flint-int4.
#[test]
fn prefill_sink_attention_large_scores_match_f64() -> Result<()> {
    let Some(mut executor) = steel_executor()? else {
        return Ok(());
    };
    let seq = 600;
    let (q_dim, kv_dim) = (Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let sinks = sinks(Q_HEADS);
    for amp in [1.0_f32, 6.0, 20.0] {
        let q = pattern(seq * q_dim, 97, 0.04 * amp);
        let keys = pattern(seq * kv_dim, 89, 0.04 * amp);
        let values = pattern(seq * kv_dim, 83, 0.02);
        let want = f64_sink_attention(&q, (&keys, &values), seq, &sinks);
        for steel in [false, true] {
            executor.prefill_sink_steel = steel;
            let got = gpu_attention(
                &executor,
                (&q, &keys, &values),
                spec(seq, Q_HEADS, KV_HEADS, None),
                Some(&sinks),
                false,
            )?;
            let worst = (0..seq)
                .map(|pos| {
                    let got = &got[pos * q_dim..][..q_dim];
                    let want = &want[pos * q_dim..][..q_dim];
                    let num = got
                        .iter()
                        .zip(want)
                        .map(|(a, b)| (f64::from(*a) - b).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    num / want.iter().map(|b| b * b).sum::<f64>().sqrt().max(1e-30)
                })
                .fold(0.0_f64, f64::max);
            println!("amp={amp} steel={steel}: f64 relative gap {worst:.2e}");
            assert!(worst <= 5.0e-5, "amp={amp} steel={steel}: {worst}");
        }
    }
    Ok(())
}

/// NAX d128 pipeline with sinks, windowed if `window`; `None` without
/// accelerator (MPP, macOS 26).
fn nax_sink_pipeline(
    executor: &MetalExecutor,
    window: bool,
) -> Option<super::super::attention::NaxCausalAttention> {
    let nax = super::super::pipelines::compile_nax_sink_d128_attention(
        &executor.device,
        STEEL_ATTENTION_NAX_KERNELS,
        super::super::attention::NAX_SINK_ATTN_D128,
        window,
    );
    // The NAX GEMM compiles as soon as MPP is there (macOS 26 and accelerator):
    // NAX attention must then compile too, otherwise the test fails
    // instead of passing silently.
    assert!(
        nax.is_some() || executor.na_gemm_bf16.is_none(),
        "MPP available but the NAX d128 with sinks (window={window}) does not compile"
    );
    if nax.is_none() {
        eprintln!("NAX d128 with sinks unsupported (no MPP): test skipped");
    }
    nax
}

/// Absolute gap tolerated for the NAX d128 with sinks (outputs of order 1e-2):
/// the bf16 rounding of P before P·V dominates. Measured on 2026-10-30: worst 1.06e-4
/// against the CPU as against bf16 Steel.
const NAX_SINK_TOL: f32 = 5.0e-4;

/// NAX d128 with sinks on identical bf16 inputs (Q rounded the way NAX
/// converts it, K/V stored in bf16) against the CPU oracle and against bf16 Steel
/// d128: a block of 1, 300, 513, 1100 and 4133 queries, then
/// final chunks (1, 300, 1100 queries) behind a 4133-key prefix.
/// GQA 8 (one KV head) on soft scores then ×10 with ±8 sinks (the maximum
/// moves from the sink to the scores), and GQA 2 over four KV heads on ×10 scores for
/// the group transitions (`kv_head_idx`). Only expected differences:
/// P rounded to bf16 before P·V and the MMA order.
#[test]
fn prefill_sink_nax_matches_steel_and_cpu() -> Result<()> {
    const KV_TOTAL: usize = 4133;
    let Some(mut executor) = steel_executor()? else {
        return Ok(());
    };
    let Some(nax) = nax_sink_pipeline(&executor, false) else {
        return Ok(());
    };
    let hard_sinks = (0..Q_HEADS)
        .map(|head| if head % 2 == 0 { 8.0 } else { -8.0 })
        .collect::<Vec<_>>();
    let q_dim = Q_HEADS * HEAD_DIM;
    let mut nax = Some(nax);
    for (kv_heads, q_scale, sinks) in [
        (KV_HEADS, 1.0_f32, sinks(Q_HEADS)),
        (KV_HEADS, 10.0, hard_sinks.clone()),
        (4, 10.0, hard_sinks),
    ] {
        let (q, keys, values) = inputs(KV_TOTAL, Q_HEADS, kv_heads);
        let q = bf16_rounded(&q.iter().map(|value| value * q_scale).collect::<Vec<_>>());
        let (keys, values) = (bf16_rounded(&keys), bf16_rounded(&values));
        // (queries, keys): `kv_rows > seq` puts the queries at the end of the prefix.
        for (seq, kv_rows) in [
            (1, 1),
            (300, 300),
            (513, 513),
            (1100, 1100),
            (KV_TOTAL, KV_TOTAL),
            (1, KV_TOTAL),
            (300, KV_TOTAL),
            (1100, KV_TOTAL),
        ] {
            let label = format!("kv_heads={kv_heads} q×{q_scale} q={seq} kv={kv_rows}");
            let kv_len = kv_rows * kv_heads * HEAD_DIM;
            let q_off = kv_rows - seq;
            let q = &q[q_off * q_dim..kv_rows * q_dim];
            let (keys, values) = (&keys[..kv_len], &values[..kv_len]);
            let spec = spec(seq, Q_HEADS, kv_heads, None);
            let rows = oracle_rows(seq);
            let want = cpu_sink_attention(q, (keys, values), spec, &sinks, q_off, &rows);
            let steel = gpu_attention(&executor, (q, keys, values), spec, Some(&sinks), true)?;
            executor.attention_prefill_nax_sink_d128 = nax.take();
            let got = gpu_attention(&executor, (q, keys, values), spec, Some(&sinks), true);
            nax = executor.attention_prefill_nax_sink_d128.take();
            let got = got?;
            let gap_cpu = row_gap(&got, &want, &rows, q_dim);
            let gap_steel = row_gap(&got, &steel, &(0..seq).collect::<Vec<_>>(), q_dim);
            println!("{label}: CPU gap {gap_cpu:.2e}, NAX vs Steel {gap_steel:.2e}");
            assert!(
                got.iter().all(|value| value.is_finite()),
                "{label}: NaN/inf"
            );
            assert!(gap_cpu <= NAX_SINK_TOL, "{label}: CPU gap {gap_cpu}");
            assert!(
                gap_steel <= NAX_SINK_TOL,
                "{label}: NAX vs Steel {gap_steel}"
            );
        }
    }
    Ok(())
}

/// Windowed NAX d128 with sinks (flint window of 513) on identical
/// bf16 inputs against the CPU oracle and against the bf16 naive kernel
/// (`attention_prefill_sink_bf16`, the path it replaces). A block of 1,
/// 300, 512, 513, 514, 1100 and 4133 queries; then chunks behind a
/// prefix like the bounded K/V of F6: `q_off = 513` (after compaction, not
/// aligned on BK = 32), `q_off = 1100` or `3833` (before compaction), with
/// tails not aligned on BQ = 64. GQA 8 on one KV head with soft scores,
/// then ×10 with ±8 sinks, then GQA 2 over four KV heads with ±30 sinks
/// (a sink alone dominating every other head).
#[test]
fn prefill_sink_nax_window_matches_naive_and_cpu() -> Result<()> {
    const KV_TOTAL: usize = 4133;
    let Some(mut executor) = steel_executor()? else {
        return Ok(());
    };
    let Some(nax) = nax_sink_pipeline(&executor, true) else {
        return Ok(());
    };
    let signed_sinks = |magnitude: f32| {
        (0..Q_HEADS)
            .map(|head| if head % 2 == 0 { magnitude } else { -magnitude })
            .collect::<Vec<_>>()
    };
    let q_dim = Q_HEADS * HEAD_DIM;
    let mut nax = Some(nax);
    for (kv_heads, q_scale, sinks) in [
        (KV_HEADS, 1.0_f32, sinks(Q_HEADS)),
        (KV_HEADS, 10.0, signed_sinks(8.0)),
        (4, 10.0, signed_sinks(30.0)),
    ] {
        let (q, keys, values) = inputs(KV_TOTAL, Q_HEADS, kv_heads);
        let q = bf16_rounded(&q.iter().map(|value| value * q_scale).collect::<Vec<_>>());
        let (keys, values) = (bf16_rounded(&keys), bf16_rounded(&values));
        // (queries, keys): `kv_rows > seq` puts the queries at the end of the buffer.
        for (seq, kv_rows) in [
            (1, 1),
            (300, 300),
            (512, 512),
            (513, 513),
            (514, 514),
            (1100, 1100),
            (KV_TOTAL, KV_TOTAL),
            (1, 514),
            (300, 813),
            (1100, 1613),
            (77, 1177),
            (300, KV_TOTAL),
        ] {
            let label = format!("kv_heads={kv_heads} q×{q_scale} q={seq} kv={kv_rows}");
            let kv_len = kv_rows * kv_heads * HEAD_DIM;
            let q_off = kv_rows - seq;
            let q = &q[q_off * q_dim..kv_rows * q_dim];
            let (keys, values) = (&keys[..kv_len], &values[..kv_len]);
            let spec = spec(seq, Q_HEADS, kv_heads, Some(WINDOW));
            let rows = oracle_rows(seq);
            let want = cpu_sink_attention(q, (keys, values), spec, &sinks, q_off, &rows);
            let naive = gpu_attention(&executor, (q, keys, values), spec, Some(&sinks), true)?;
            executor.attention_prefill_nax_sink_d128_window = nax.take();
            let got = gpu_attention(&executor, (q, keys, values), spec, Some(&sinks), true);
            nax = executor.attention_prefill_nax_sink_d128_window.take();
            let got = got?;
            let gap_cpu = row_gap(&got, &want, &rows, q_dim);
            let gap_naive = row_gap(&got, &naive, &(0..seq).collect::<Vec<_>>(), q_dim);
            println!("{label}: CPU gap {gap_cpu:.2e}, NAX vs naive {gap_naive:.2e}");
            assert!(
                got.iter().all(|value| value.is_finite()),
                "{label}: NaN/inf"
            );
            assert!(gap_cpu <= NAX_SINK_TOL, "{label}: CPU gap {gap_cpu}");
            assert!(
                gap_naive <= NAX_SINK_TOL,
                "{label}: NAX vs naive {gap_naive}"
            );
        }
    }
    Ok(())
}

/// Microbench of the flint full layers (32 Q heads, 4 KV, d128, chunk of
/// 4096 queries behind 16k-64k keys, bf16 K/V): Steel d128 bf16 against
/// NAX, Q conversion included, best time of 4 runs (idle GPU).
#[test]
#[ignore = "microbench of NAX d128 with sinks (idle GPU)"]
fn nax_sink_d128_chunk_microbench() -> Result<()> {
    let Some(mut executor) = steel_executor()? else {
        return Ok(());
    };
    let Some(nax) = nax_sink_pipeline(&executor, false) else {
        return Ok(());
    };
    const SEQ: usize = 4096;
    const FLINT_Q_HEADS: usize = 32;
    const FLINT_KV_HEADS: usize = 4;
    let spec = spec(SEQ, FLINT_Q_HEADS, FLINT_KV_HEADS, None);
    let kv_dim = FLINT_KV_HEADS * HEAD_DIM;
    let sinks = executor.upload_f32_buffer(&sinks(FLINT_Q_HEADS), "mb_sinks")?;
    let q = pattern(SEQ * FLINT_Q_HEADS * HEAD_DIM, 97, 0.02);
    let q_buf = executor.upload_f32_buffer(&q, "mb_q")?;
    let out = executor.uncached_f32_buffer(q.len(), "mb_out")?;
    let mut nax = Some(nax);
    for kv_rows in [16 * 1024, 32 * 1024, 64 * 1024] {
        let kv = pattern(kv_rows * kv_dim, 89, 0.02);
        let k_buf = upload_kv(&executor, &kv, true, "mb_k")?;
        let v_buf = upload_kv(&executor, &kv, true, "mb_v")?;
        let attended = (kv_rows - SEQ / 2) as f64;
        let flops = 4.0 * (FLINT_Q_HEADS * HEAD_DIM * SEQ) as f64 * attended;
        for label in ["steel bf16", "nax"] {
            if label == "nax" {
                executor.attention_prefill_nax_sink_d128 = nax.take();
            }
            let mut best = f64::MAX;
            for _ in 0..4 {
                let cb = executor.queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                let encoded = executor.encode_attention_prefill_sink(
                    enc, &q_buf, &k_buf, &v_buf, &out, &sinks, spec, kv_rows, true,
                );
                enc.end_encoding();
                encoded?;
                let t = std::time::Instant::now();
                commit_and_wait(cb)?;
                best = best.min(t.elapsed().as_secs_f64());
            }
            eprintln!(
                "[sinks d128] kv={kv_rows} q={SEQ} {label} : {:.1} ms, {:.1} TFLOP/s",
                best * 1.0e3,
                flops / best / 1.0e12
            );
        }
        nax = executor.attention_prefill_nax_sink_d128.take();
    }
    Ok(())
}
