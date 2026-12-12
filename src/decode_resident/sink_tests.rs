//! Decode attention with learned sinks (flint) against the CPU oracle, and
//! bit-for-bit equivalence of the neutral-sink and no-sink variants.

use super::*;
use crate::decoder::attention_probs_in_place;
use crate::oracle::max_abs_diff;

/// Flint geometry: 32 Q heads, 4 KV heads (GQA 8), d = 128.
const Q_HEADS: usize = 32;
const KV_HEADS: usize = 4;
const HEAD_DIM: usize = 128;
/// Sink negative enough for a zero `exp` and an unchanged max, without `-inf`
/// (the kernels are compiled with fast-math).
const NEUTRAL_SINK: f32 = -1.0e30;

fn try_state() -> Result<Option<DecodeResidentState>> {
    match Device::system_default() {
        Some(device) => Ok(Some(DecodeResidentState::new(device)?)),
        None => Ok(None),
    }
}

fn pattern(len: usize, modulo: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7919 % modulo) as f32 - modulo as f32 / 2.0) * scale)
        .collect()
}

/// Varied sinks: one dominates the scores (8.0) to exercise the rescaling of the
/// numerator when the sink raises the maximum.
fn sinks() -> Vec<f32> {
    (0..Q_HEADS)
        .map(|head| {
            if head == 3 {
                8.0
            } else {
                head as f32 * 0.25 - 4.0
            }
        })
        .collect()
}

fn bf16_round(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| super::utils::bf16_round_f32(*value))
        .collect()
}

/// CPU oracle: scores `q·k/√d` over the window, probabilities via
/// `attention_probs_in_place` (the flint CPU oracle kernel), weighted sum.
fn cpu_sink_attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    len: usize,
    window_start: usize,
    sinks: &[f32],
) -> Vec<f32> {
    let kv_dim = KV_HEADS * HEAD_DIM;
    let group = Q_HEADS / KV_HEADS;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let mut out = vec![0.0_f32; Q_HEADS * HEAD_DIM];
    for head in 0..Q_HEADS {
        let kv_head = head / group;
        let query = &q[head * HEAD_DIM..(head + 1) * HEAD_DIM];
        let mut scores = (window_start..len)
            .map(|row| {
                let key = &keys[row * kv_dim + kv_head * HEAD_DIM..][..HEAD_DIM];
                query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale
            })
            .collect::<Vec<_>>();
        attention_probs_in_place(&mut scores, Some(sinks[head]));
        for (offset, prob) in scores.iter().enumerate() {
            let row = window_start + offset;
            let value = &values[row * kv_dim + kv_head * HEAD_DIM..][..HEAD_DIM];
            for (dst, v) in out[head * HEAD_DIM..].iter_mut().zip(value) {
                *dst += prob * v;
            }
        }
    }
    out
}

struct Case {
    q: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

fn case(len: usize) -> Case {
    let kv_dim = KV_HEADS * HEAD_DIM;
    Case {
        q: pattern(Q_HEADS * HEAD_DIM, 89, 0.02),
        keys: pattern(len * kv_dim, 101, 0.01),
        values: pattern(len * kv_dim, 97, 0.01),
    }
}

fn kv_state(
    state: &DecodeResidentState,
    case: &Case,
    len: usize,
    format: KvFormat,
    sinks: Option<&[f32]>,
) -> Result<FullAttentionMetalState> {
    let mut kv = state.full_attention_format_for_test(len, Q_HEADS, KV_HEADS, HEAD_DIM, format)?;
    kv.seed(&case.keys, &case.values, len)?;
    if let Some(sinks) = sinks {
        let buffer = state.device.new_buffer_with_data(
            sinks.as_ptr().cast(),
            std::mem::size_of_val(sinks) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        kv.set_sinks(state, buffer)?;
    }
    Ok(kv)
}

/// Covers the d128 2-pass (null window, short and beyond the 2048 threshold) and
/// windowed (flint window of 513 rows), in f32 and bf16.
#[test]
fn sink_attention_matches_cpu_oracle() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let sinks = sinks();
    for (len, window_start) in [(1, 0), (300, 0), (3000, 0), (600, 600 - 513)] {
        let case = case(len);
        for format in [KvFormat::F32, KvFormat::Bf16] {
            let (keys, values, eps) = match format {
                KvFormat::Bf16 => (bf16_round(&case.keys), bf16_round(&case.values), 2.0e-5),
                _ => (case.keys.clone(), case.values.clone(), 2.0e-5),
            };
            let expected = cpu_sink_attention(&case.q, &keys, &values, len, window_start, &sinks);
            let kv = kv_state(&state, &case, len, format, Some(&sinks))?;
            let got = kv.attention_decode_windowed(&case.q, window_start)?;
            let gap = max_abs_diff(&got, &expected);
            assert!(
                gap <= eps,
                "len={len} window={window_start} {format:?}: gap {gap}"
            );
        }
    }
    Ok(())
}

/// Flint window of 513 rows: the 2-pass on the shifted KV view (chosen
/// in production for d128/GQA 8) against the naive with sink and the CPU oracle.
/// The reduction order differs (interleaved partitions): tolerance, not bits.
// NOTE: Measured on 30 Oct 2026 (M5 Max, three identical runs): worst
// gap 1.72e-8 against the naive and 1.68e-8 against the CPU, in f32 and in bf16.
// 1e-6 leaves ~60× of margin while staying tight enough for a wrong
// K/V view shift (rows outside the window) to show; the 2e-5 of the null-window
// test cover 3,000 rows and the dominant sink, not this case.
#[test]
fn windowed_two_pass_sink_matches_naive_and_cpu_oracle() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let sinks = sinks();
    for len in [513_usize, 514, 600, 1100, 4000] {
        let window_start = len.saturating_sub(513);
        let case = case(len);
        for format in [KvFormat::F32, KvFormat::Bf16] {
            let (keys, values) = match format {
                KvFormat::Bf16 => (bf16_round(&case.keys), bf16_round(&case.values)),
                _ => (case.keys.clone(), case.values.clone()),
            };
            let expected = cpu_sink_attention(&case.q, &keys, &values, len, window_start, &sinks);
            let kv = kv_state(&state, &case, len, format, Some(&sinks))?;
            let got = kv.attention_decode_sink_two_pass(&case.q, window_start)?;
            let naive = kv.attention_decode_sink_naive(&case.q, window_start)?;
            let production = kv.attention_decode_windowed(&case.q, window_start)?;
            // Production takes the 2-pass (identical bits), unless a runtime flag
            // brings it back to the naive: then compared with a tolerance.
            assert!(max_abs_diff(&production, &got) <= 1.0e-6);
            let to_naive = max_abs_diff(&got, &naive);
            let to_cpu = max_abs_diff(&got, &expected);
            assert!(
                to_naive <= 1.0e-6 && to_cpu <= 1.0e-6,
                "len={len} window={window_start} {format:?}: naive gap {to_naive}, CPU {to_cpu}"
            );
        }
    }
    Ok(())
}

/// A neutral sink reduces the sink kernels to the historical arithmetic:
/// `max(m, s) = m` and `+ exp(s - m) = + 0`. The two outputs are bit-for-bit
/// equal, and the no-sink kernels (distinct, unchanged source) remain so by
/// construction for Qwen and Gemma.
#[test]
fn neutral_sink_is_bit_identical_to_historical_kernels() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let neutral = vec![NEUTRAL_SINK; Q_HEADS];
    // 3000 ≥ 2-pass threshold (null window); window > 0: the historical is
    // the naive, compared to the naive with sink (the windowed 2-pass only exists with
    // sink and is compared with a tolerance above).
    for (len, window_start) in [(3000, 0), (600, 600 - 513)] {
        let case = case(len);
        for format in [KvFormat::F32, KvFormat::Bf16] {
            let historical = kv_state(&state, &case, len, format, None)?
                .attention_decode_windowed(&case.q, window_start)?;
            let sink_kv = kv_state(&state, &case, len, format, Some(&neutral))?;
            let with_sink = if window_start == 0 {
                sink_kv.attention_decode_windowed(&case.q, window_start)?
            } else {
                sink_kv.attention_decode_sink_naive(&case.q, window_start)?
            };
            assert!(
                historical
                    .iter()
                    .zip(&with_sink)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "len={len} window={window_start} {format:?}: neutral sink ≠ historical"
            );
        }
    }
    Ok(())
}

/// Arena bounded to the 513 window (tail seeded at row 0, base held on the
/// host side) against the full arena: identical bytes in f32 and bf16, on the
/// production choice (windowed 2-pass), the naive and the forced 2-pass, at
/// 512, 513 and 514 rows, then during a decode that crosses the window
/// (`base + 513`, `+ 1`, `+ 513`). Positions below the base refused.
#[test]
fn bounded_arena_matches_full_arena_bit_for_bit() -> Result<()> {
    const WINDOW: usize = 513;
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let sinks = sinks();
    let kv_dim = KV_HEADS * HEAD_DIM;
    let with_sinks = |mut kv: FullAttentionMetalState| -> Result<FullAttentionMetalState> {
        let buffer = state.device.new_buffer_with_data(
            sinks.as_ptr().cast(),
            std::mem::size_of_val(sinks.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        kv.set_sinks(&state, buffer)?;
        Ok(kv)
    };
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for format in [KvFormat::F32, KvFormat::Bf16] {
        for (len, decode) in [(512, 0), (513, 0), (514, 0), (700 + WINDOW, WINDOW)] {
            let total = len + decode;
            let case = case(total);
            let base = len.saturating_sub(WINDOW);
            let mut full =
                state.full_attention_format_for_test(total, Q_HEADS, KV_HEADS, HEAD_DIM, format)?;
            full.seed(
                &case.keys[..len * kv_dim],
                &case.values[..len * kv_dim],
                len,
            )?;
            let mut bounded = state.full_attention_format_for_test(
                total - base,
                Q_HEADS,
                KV_HEADS,
                HEAD_DIM,
                format,
            )?;
            bounded.rebase(base)?;
            bounded.seed_segments(
                &[KvSegment::Cpu(&case.keys[base * kv_dim..len * kv_dim])],
                &[KvSegment::Cpu(&case.values[base * kv_dim..len * kv_dim])],
                len,
            )?;
            let (mut full, mut bounded) = (with_sinks(full)?, with_sinks(bounded)?);
            for step in 0..=decode {
                let rows = len + step;
                if step == 0 || step == 1 || step == decode {
                    let window_start = rows.saturating_sub(WINDOW);
                    let label = format!("{format:?} len={len} decode={step}");
                    assert!(
                        same(
                            &full.attention_decode_windowed(&case.q, window_start)?,
                            &bounded.attention_decode_windowed(&case.q, window_start)?,
                        ),
                        "{label}: production"
                    );
                    assert!(
                        same(
                            &full.attention_decode_sink_naive(&case.q, window_start)?,
                            &bounded.attention_decode_sink_naive(&case.q, window_start)?,
                        ),
                        "{label}: naive"
                    );
                    assert!(
                        same(
                            &full.attention_decode_sink_two_pass(&case.q, window_start)?,
                            &bounded.attention_decode_sink_two_pass(&case.q, window_start)?,
                        ),
                        "{label}: 2-pass"
                    );
                }
                if step < decode {
                    let row = (rows * kv_dim)..((rows + 1) * kv_dim);
                    for kv in [&mut full, &mut bounded] {
                        kv.append_row(&case.keys[row.clone()], &case.values[row.clone()])?;
                    }
                }
            }
            assert_eq!(bounded.len(), total);
            assert_eq!(
                full.read_rows(base, total - base)?,
                bounded.read_rows(base, total - base)?
            );
            if base > 0 {
                assert!(bounded.read_rows(base - 1, 1).is_err());
                assert!(bounded
                    .attention_decode_windowed(&case.q, base - 1)
                    .is_err());
                assert!(bounded.truncate(base - 1).is_err());
                bounded.truncate(base)?;
                assert_eq!(bounded.len(), base);
            }
        }
    }
    Ok(())
}

#[test]
fn sinks_refused_on_quantized_kv() -> Result<()> {
    let Some(state) = try_state()? else {
        return Ok(());
    };
    let case = case(64);
    let sinks = sinks();
    let err = kv_state(&state, &case, 64, KvFormat::Q8, Some(&sinks))
        .expect_err("sinks rejected on quantized KV");
    assert!(err.to_string().contains("sinks"), "{err}");
    Ok(())
}
