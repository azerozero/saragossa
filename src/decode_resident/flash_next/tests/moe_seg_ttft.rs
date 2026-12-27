//! Cold-prefix, warm-engine AR timing. Disable all profiling for both arms.
use super::abba::{run, Observation};
use super::{diag_ids, prefill_diag_session, DiagResult};
use crate::metal_backend::{moe_coop_tiled_trace_for_test, moe_seg_calls};
use crate::runtime_flags;
use crate::test_support::abba::Arm;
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
    let blocks = if runtime_flags::env_flag("SARAGOSSA_QWEN4_MOE_ABBA_CONFIRM", false) {
        12
    } else {
        3
    };
    run(&ids, "ar-moe", blocks, false, |slot| {
        let seg = slot.arm == Arm::B;
        let before = moe_seg_calls();
        let baseline = moe_coop_tiled_trace_for_test();
        let (ttft, first) = runtime_flags::with_qwen4_moe_seg(seg, || -> crate::Result<_> {
            let start = Instant::now();
            session.begin_prompt(false)?;
            session.prefill(prefix)?;
            let step = session.step(last, false, false)?;
            Ok((start.elapsed(), step.argmax))
        })?;
        let calls = moe_seg_calls() - before;
        assert_eq!(calls, if seg { expected } else { 0 });
        let bm32 = moe_coop_tiled_trace_for_test() - baseline;
        assert_eq!(bm32 + calls, tiled, "unexpected fallback in {:?}", slot.arm);
        assert_eq!(session.guarded_chunk_rows, rows, "guard changed partition");
        Ok(Observation {
            elapsed: ttft,
            prefill: None,
            first,
            rows,
            reused: session.reused_prefix_tokens,
            dispatch: serde_json::json!({"seg_calls": calls, "tiled": bm32,
                "variant": format!("{:?}", runtime_flags::qwen4_moe_seg_variant())}),
        })
    })
}
