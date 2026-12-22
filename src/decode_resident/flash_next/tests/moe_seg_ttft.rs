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
    let mut session = prefill_diag_session(&dir, ids.len())?;
    assert!(session.profiler_mut().is_none());
    let expected = 40 * prefix.chunks(rows).filter(|c| c.len() >= 1024).count();
    let tiled = 40 * prefix.chunks(rows).filter(|c| c.len() >= 512).count();
    let mut first = [None; 2];
    let mut ttft = [Vec::new(), Vec::new()];
    // Warm both pipeline sets and scratch layouts before the first block.
    // Reverse the next block to balance order as well as linear drift.
    for (block, order) in ["AB", "ABBA", "BAAB", "ABBA"].iter().enumerate() {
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
    let medians = ttft.map(|mut times| {
        times.sort_by(f64::total_cmp);
        (times[2] + times[3]) / 2.0
    });
    println!(
        "moe_abba n={} rows={rows} median_a_s={:.6} median_b_s={:.6} speedup={:.4} first={first:?}",
        ids.len(),
        medians[0],
        medians[1],
        medians[0] / medians[1]
    );
    Ok(())
}
