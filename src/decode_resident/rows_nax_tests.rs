//! Row-wise full attention of the verification: NAX prefix against the CPU
//! f64 oracle, and measured cost of both paths at long context (Qwen 27B).

use super::rows::{rows_nax_indices_fit, RowsNax};
use super::tests::{bf16_round_to_f32, lease_with, pseudo, read_f32, try_state};
use super::*;
use crate::metal_backend::commit_and_wait;

/// Qwen3.8-27B geometry: 24 Q heads, 4 KV heads (GQA 6), d256.
const Q_HEADS: usize = 24;
const KV_HEADS: usize = 4;
/// Full-attn layers of the 27B: a verification round goes through all of them.
const LAYERS: usize = 16;

fn gpu_state() -> Result<DecodeResidentState> {
    try_state()?.ok_or_else(|| InferError::Metal("no Metal device: GPU test not run".to_string()))
}

fn nax(state: &DecodeResidentState, head_dim: usize) -> Result<RowsNax> {
    RowsNax::compile(state.device(), head_dim, false)?
        .ok_or_else(|| InferError::Metal(format!("NAX d{head_dim} unavailable on this device")))
}

/// f64 oracle of row `row` (queries `q_prefix` over `[0, prefix)`, `q_diag`
/// over `[prefix, prefix + row]`), output `[q_head][d]`. `drop_last` removes
/// the row's diagonal position (the test's wrong variant).
#[allow(
    clippy::too_many_arguments,
    reason = "CPU test oracle: queries, K/V and geometry are explicit"
)]
pub(super) fn cpu_row_f64(
    q_prefix: &[f32],
    q_diag: &[f32],
    keys: &[f32],
    values: &[f32],
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    prefix: usize,
    row: usize,
    drop_last: bool,
) -> Vec<f64> {
    let kv_dim = kv_heads * head_dim;
    let gqa = q_heads / kv_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let len = prefix + row + usize::from(!drop_last);
    let mut out = vec![0.0_f64; q_heads * head_dim];
    for qh in 0..q_heads {
        let qs = qh * head_dim;
        let ks = (qh / gqa) * head_dim;
        let scores: Vec<f64> = (0..len)
            .map(|p| {
                let q = if p < prefix { q_prefix } else { q_diag };
                let k = &keys[p * kv_dim + ks..p * kv_dim + ks + head_dim];
                let dot: f64 = q[qs..qs + head_dim]
                    .iter()
                    .zip(k)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                dot * scale
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f64 = weights.iter().sum();
        for (p, w) in weights.iter().enumerate() {
            let v = &values[p * kv_dim + ks..p * kv_dim + ks + head_dim];
            for (o, &x) in out[qs..qs + head_dim].iter_mut().zip(v) {
                *o += w / sum * f64::from(x);
            }
        }
    }
    out
}

/// One case: `rows` rows after `prefix` positions. Returns the max gap
/// (inputs rounded like the candidate, original f32 Q, current 2-pass) and
/// the gap between the oracle and its variant without the last diagonal
/// position.
fn run_nax_case(
    state: &DecodeResidentState,
    kernel: &RowsNax,
    (q_heads, kv_heads, head_dim): (usize, usize, usize),
    prefix: usize,
    rows: usize,
) -> Result<(f64, f64, f64, f64)> {
    let len = prefix + rows;
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let q: Vec<f32> = (0..rows * q_dim).map(|i| 30.0 * pseudo(5000 + i)).collect();
    let keys: Vec<f32> = (0..len * kv_dim).map(|i| pseudo(i + 3)).collect();
    // Diagonal V ~50 against ~0.1 in the prefix: a diagonal position dropped
    // or counted twice clearly exceeds the tolerance, even at 4k keys.
    let values: Vec<f32> = (0..len * kv_dim)
        .map(|i| {
            let value = pseudo(i + 11);
            if i >= prefix * kv_dim {
                50.0 * (1.0 + value)
            } else {
                value
            }
        })
        .collect();
    let round = |data: &[f32]| {
        data.iter()
            .copied()
            .map(bf16_round_to_f32)
            .collect::<Vec<_>>()
    };
    let (keys_bf16, values_bf16, q_bf16) = (round(&keys), round(&values), round(&q));
    let mut kv =
        state.full_attention_format_for_test(len, q_heads, kv_heads, head_dim, KvFormat::Bf16)?;
    kv.seed(&keys, &values, len)?;
    let q_buf = lease_with(state, &q)?;
    let out_nax = state.scratch().lease(rows * q_dim, GpuElement::F32)?;
    let out_ref = state.scratch().lease(rows * q_dim, GpuElement::F32)?;
    // Scope: non-empty prefix, at least 2 rows, no window.
    assert!(!kv.rows_nax_eligible(len, None), "empty prefix eligible");
    assert!(!kv.rows_nax_eligible(rows, Some(16)), "window eligible");
    // Default 2-pass threshold (2048): long cases are eligible.
    assert_eq!(
        kv.rows_nax_eligible(rows, None),
        rows > 1 && prefix >= 2047 && len >= crate::runtime_flags::verify_rows_nax_min_len()
    );
    let kernels = state.rows_kernels()?;
    let command_buffer = state.queue().new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    kv.encode_attention_rows_nax(
        encoder,
        kernel,
        q_buf.tensor().buffer(),
        out_nax.tensor().buffer(),
        rows,
    )?;
    kv.encode_attention_decode_rows_chunked(
        encoder,
        kernels,
        q_buf.tensor().buffer(),
        out_ref.tensor().buffer(),
        rows,
        None,
        None,
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;
    let (got, current) = (read_f32(out_nax.tensor()), read_f32(out_ref.tensor()));
    let label = format!("d{head_dim} {q_heads}/{kv_heads} prefix={prefix} rows={rows}");
    // `f32::max` ignores NaN: a non-finite output would leave the gap at 0.
    assert!(
        got.iter().chain(&current).all(|value| value.is_finite()),
        "{label}: non-finite output"
    );
    let (mut same_inputs, mut total, mut vs_current) = (0.0_f64, 0.0_f64, 0.0_f64);
    // Gap between the oracle and its variant without the last diagonal position.
    let mut discriminant = 0.0_f64;
    for row in 0..rows {
        let range = row * q_dim..(row + 1) * q_dim;
        let q_row = &q[range.clone()];
        let rounded = cpu_row_f64(
            &q_bf16[range.clone()],
            q_row,
            &keys_bf16,
            &values_bf16,
            q_heads,
            kv_heads,
            head_dim,
            prefix,
            row,
            false,
        );
        let exact = cpu_row_f64(
            q_row,
            q_row,
            &keys_bf16,
            &values_bf16,
            q_heads,
            kv_heads,
            head_dim,
            prefix,
            row,
            false,
        );
        let wrong = cpu_row_f64(
            &q_bf16[range.clone()],
            q_row,
            &keys_bf16,
            &values_bf16,
            q_heads,
            kv_heads,
            head_dim,
            prefix,
            row,
            true,
        );
        discriminant = rounded
            .iter()
            .zip(&wrong)
            .map(|(a, b)| (a - b).abs())
            .fold(discriminant, f64::max);
        for (i, &value) in got[range.clone()].iter().enumerate() {
            let value = f64::from(value);
            same_inputs = same_inputs.max((value - rounded[i]).abs());
            total = total.max((value - exact[i]).abs());
            vs_current = vs_current.max((value - f64::from(current[range.start + i])).abs());
        }
    }
    eprintln!(
        "{label}: vs rounded oracle {same_inputs:e}, vs f32 oracle {total:e}, \
         vs 2-pass {vs_current:e}, diagonal removed {discriminant:e}"
    );
    Ok((same_inputs, total, vs_current, discriminant))
}

/// Row-wise NAX prefix against the CPU f64 oracle: block remainder, prefix
/// that is an exact multiple of the blocks (no remainder), prefix shorter
/// than a block (no full block), rows 1 to 16 (diagonal), d128 (2 Q tiles)
/// and d256.
#[test]
#[ignore = "synthetic NAX verification requires a local M5"]
fn verify_rows_nax_matches_cpu_oracle() -> Result<()> {
    let state = gpu_state()?;
    // Tolerance for equal inputs (K/V from the bf16 KV, prefix Q rounded to
    // bf16 like the candidate, diagonal in f32 Q): what remains is the MMA PV
    // rounding and the reduction order. Observed gap ≤ 2.3e-5 (outputs up to
    // ~50 on the diagonal): margin ×4. The variant without the last diagonal
    // position deviates by at least 1.7e-2, so the test discriminates. The
    // gap to the f32 Q oracle (total drift due to bf16 Q) reaches 1.5e-3 on
    // the 5-position prefix (diagonal V ~50) and ~4e-6 at 4k keys: bound ×3.
    const EPS_SAME_INPUTS: f64 = 1.0e-4;
    const EPS_TOTAL: f64 = 5.0e-3;
    let mut worst = (0.0_f64, 0.0_f64, 0.0_f64);
    for (geometry, cases) in [
        (
            (Q_HEADS, KV_HEADS, 256),
            &[
                (4133, 1),
                (4133, 2),
                (4133, 3),
                (4133, 6),
                (4133, 8),
                (4133, 16),
                (2048, 8),
                (100, 3),
                (5, 2),
            ][..],
        ),
        ((16, 2, 128), &[(4133, 8), (2048, 16), (100, 6), (5, 1)][..]),
    ] {
        let kernel = nax(&state, geometry.2)?;
        for &(prefix, rows) in cases {
            let (same, total, current, discriminant) =
                run_nax_case(&state, &kernel, geometry, prefix, rows)?;
            assert!(
                same <= EPS_SAME_INPUTS,
                "d{} prefix={prefix} rows={rows}: gap {same:e} > {EPS_SAME_INPUTS:e}",
                geometry.2
            );
            assert!(
                total <= EPS_TOTAL,
                "d{} prefix={prefix} rows={rows}: drift {total:e} > {EPS_TOTAL:e}",
                geometry.2
            );
            assert!(
                discriminant > 10.0 * EPS_SAME_INPUTS,
                "d{} prefix={prefix} rows={rows}: non-discriminating test ({discriminant:e})",
                geometry.2
            );
            worst = (worst.0.max(same), worst.1.max(total), worst.2.max(current));
        }
    }
    eprintln!(
        "rows NAX: worst gap vs rounded oracle {:e}, vs f32 oracle {:e}, vs 2-pass {:e}",
        worst.0, worst.1, worst.2
    );
    Ok(())
}

/// Bench (`--ignored --nocapture`): time of one row-wise attention round
/// (16 layers in one command buffer) at `len` positions, dense bf16, current
/// path then NAX prefix.
#[test]
#[ignore = "Metal GPU required: manual bench of row-wise attention"]
fn bench_rows_attention_long_context() -> Result<()> {
    let state = gpu_state()?;
    let kernels = state.rows_kernels()?;
    let head_dim = 256;
    let kernel = nax(&state, head_dim)?;
    let kv_dim = KV_HEADS * head_dim;
    let q_dim = Q_HEADS * head_dim;
    for len in [32_768, 65_536] {
        let keys: Vec<f32> = (0..len * kv_dim).map(|i| pseudo(i + 3)).collect();
        let values: Vec<f32> = (0..len * kv_dim).map(|i| pseudo(i + 11)).collect();
        let mut kv = state.full_attention_format_for_test(
            len,
            Q_HEADS,
            KV_HEADS,
            head_dim,
            KvFormat::Bf16,
        )?;
        kv.seed(&keys, &values, len)?;
        drop((keys, values));
        for rows in [1, 2, 3, 8, 16] {
            let q: Vec<f32> = (0..rows * q_dim).map(|i| pseudo(7 + i)).collect();
            let q_buf = lease_with(&state, &q)?;
            let out = state.scratch().lease(rows * q_dim, GpuElement::F32)?;
            let mut best = [f64::INFINITY; 2];
            for _ in 0..6 {
                for (path, best) in best.iter_mut().enumerate() {
                    let command_buffer = state.queue().new_command_buffer();
                    let encoder = command_buffer.new_compute_command_encoder();
                    for _ in 0..LAYERS {
                        if path == 0 {
                            // Explicit legacy path, whatever the flag.
                            kv.encode_attention_decode_rows_chunked(
                                encoder,
                                kernels,
                                q_buf.tensor().buffer(),
                                out.tensor().buffer(),
                                rows,
                                None,
                                None,
                            )?;
                        } else {
                            kv.encode_attention_rows_nax(
                                encoder,
                                &kernel,
                                q_buf.tensor().buffer(),
                                out.tensor().buffer(),
                                rows,
                            )?;
                        }
                    }
                    encoder.end_encoding();
                    let started = std::time::Instant::now();
                    commit_and_wait(command_buffer)?;
                    *best = best.min(started.elapsed().as_secs_f64() * 1e3);
                }
            }
            eprintln!(
                "rows-attn len={len} N={rows}: current {:.2} ms, NAX {:.2} ms / {LAYERS} layers",
                best[0], best[1]
            );
        }
    }
    Ok(())
}

/// Guard on the `uint` indices of the scalar kernels: rejected as soon as
/// `len·kv_dim` or the partials leave `u32` (no allocation).
#[test]
fn rows_nax_indices_fit_refuse_u32_overflow() {
    // 24/4 d256 : kv_dim = 1024, `len·kv_dim` reaches 2^32 at len = 4 194 304.
    assert!(rows_nax_indices_fit(65_536, 8, Q_HEADS, KV_HEADS, 256, 128));
    assert!(rows_nax_indices_fit(
        4_194_303, 8, Q_HEADS, KV_HEADS, 256, 128
    ));
    assert!(!rows_nax_indices_fit(
        4_194_304 + 8,
        8,
        Q_HEADS,
        KV_HEADS,
        256,
        128
    ));
    // Partials: blocks·rows·q_heads·d > u32 even though the K/V fits.
    assert!(!rows_nax_indices_fit(
        65_536, 4096, Q_HEADS, KV_HEADS, 256, 1024
    ));
    // Negative prefix or a product that overflows `usize`: rejected.
    assert!(!rows_nax_indices_fit(4, 8, Q_HEADS, KV_HEADS, 256, 128));
    assert!(!rows_nax_indices_fit(
        usize::MAX,
        2,
        Q_HEADS,
        KV_HEADS,
        256,
        128
    ));
}
