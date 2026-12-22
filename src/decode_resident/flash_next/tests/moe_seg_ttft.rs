//! Cold-prefix, warm-engine AR timing. Disable all profiling for both arms.
use super::{diag_ids, prefill_diag_session, DiagResult};
use crate::metal_backend::{moe_coop_tiled_trace_for_test, moe_seg_calls};
use crate::runtime_flags;
use std::time::Instant;

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_moe_seg_ttft_abba() -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let rows = runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS")
        .ok_or("set SARAGOSSA_QWEN4_PREFILL_ROWS for both arms")?
        .parse::<usize>()?
        .min(prefix.len());
    assert!(matches!(ids.len(), 4096 | 32768) && rows >= 1024);
    assert!(runtime_flags::qwen4_prefill_fast());
    assert!(!runtime_flags::decode_profile_enabled());
    assert!(!runtime_flags::qwen4_prefill_profile());
    assert!(!runtime_flags::gpu_timestamps_enabled());
    assert!(!runtime_flags::gpu_counters_enabled());
    let mut session =
        runtime_flags::with_qwen4_moe_seg(true, || prefill_diag_session(&dir, ids.len()))?;
    assert!(session.profiler_mut().is_none());
    let expected = 40 * prefix.chunks(rows).filter(|c| c.len() >= 1024).count();
    let tiled = 40 * prefix.chunks(rows).filter(|c| c.len() >= 512).count();
    let mut first = [None; 2];
    let mut ttft = [Vec::new(), Vec::new()];
    // Warm both pipeline sets and scratch layouts before the first block.
    // Reverse the next block to balance order as well as linear drift.
    let blocks = if runtime_flags::env_flag("SARAGOSSA_QWEN4_MOE_ABBA_CONFIRM", false) {
        12
    } else {
        3
    };
    for block in 0..=blocks {
        let order = match block {
            0 => "AB",
            n if n % 2 == 1 => "ABBA",
            _ => "BAAB",
        };
        for arm in order.chars() {
            let seg = arm == 'B';
            let idx = usize::from(seg);
            let before = moe_seg_calls();
            let baseline = moe_coop_tiled_trace_for_test();
            let (elapsed, token) =
                runtime_flags::with_qwen4_moe_seg(seg, || -> crate::Result<_> {
                    let start = Instant::now();
                    session.begin_prompt(false)?;
                    session.prefill(prefix)?;
                    let step = session.step(last, false, false)?;
                    Ok((start.elapsed().as_secs_f64(), step.argmax))
                })?;
            let calls = moe_seg_calls() - before;
            assert_eq!(calls, if seg { expected } else { 0 }, "arm={arm}");
            let bm32 = moe_coop_tiled_trace_for_test() - baseline;
            assert_eq!(bm32 + calls, tiled, "unexpected fallback in arm={arm}");
            assert_eq!(session.reused_prefix_tokens, 0);
            assert_eq!(session.guarded_chunk_rows, rows, "guard changed partition");
            assert_eq!(
                *first[idx].get_or_insert(token),
                token,
                "unstable arm={arm}"
            );
            if block > 0 {
                ttft[idx].push(elapsed);
                println!(
                    "moe_abba n={} rows={rows} block={block} arm={arm} seg_calls={calls} first={token} ttft_s={elapsed:.6} tok_s={:.1}",
                    ids.len(), ids.len() as f64 / elapsed
                );
            }
        }
    }
    let p = block_permutation(&ttft);
    let mut medians = [0.0; 2];
    for (arm, mut times) in ttft.into_iter().enumerate() {
        times.sort_by(f64::total_cmp);
        let mid = times.len() / 2;
        medians[arm] = (times[mid - 1] + times[mid]) / 2.0;
        let n = times.len();
        let mean = times.iter().sum::<f64>() / n as f64;
        let sd = (times.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
        println!(
            "moe_distribution arm={} samples={n} p95_s={:.6} p99_s={:.6} sd_s={sd:.6}",
            ["A", "B"][arm],
            times[(95 * n).div_ceil(100) - 1],
            times[(99 * n).div_ceil(100) - 1]
        );
    }
    println!(
        "moe_abba n={} rows={rows} median_a_s={:.6} median_b_s={:.6} speedup={:.4} first={first:?} blocks={blocks} p_block={p:.5} variant={:?}",
        ids.len(),
        medians[0],
        medians[1],
        medians[0] / medians[1],
        runtime_flags::qwen4_moe_seg_variant()
    );
    Ok(())
}

// Keep both samples from each balanced block together under label swaps.
// The three-block screen cannot reach p < 0.05, even with no ties.
fn block_permutation(ttft: &[Vec<f64>; 2]) -> f64 {
    let differences: Vec<_> = ttft[0]
        .chunks_exact(2)
        .zip(ttft[1].chunks_exact(2))
        .map(|(a, b)| (a[0] + a[1]) - (b[0] + b[1]))
        .collect();
    let observed = differences.iter().sum::<f64>().abs();
    let cases = 1usize << differences.len();
    let extreme = (0..cases)
        .filter(|mask| {
            let sum: f64 = differences
                .iter()
                .enumerate()
                .map(|(i, &delta)| if mask & (1 << i) == 0 { delta } else { -delta })
                .sum();
            sum.abs() >= observed
        })
        .count();
    extreme as f64 / cases as f64
}

#[test]
fn moe_seg_cpu_balanced_block_permutation() {
    assert_eq!(block_permutation(&[vec![1.0; 6], vec![1.0; 6]]), 1.0);
    assert_eq!(block_permutation(&[vec![1.0; 6], vec![2.0; 6]]), 0.25);
    assert_eq!(
        block_permutation(&[vec![1.0; 24], vec![2.0; 24]]),
        2.0 / 4096.0
    );
}
