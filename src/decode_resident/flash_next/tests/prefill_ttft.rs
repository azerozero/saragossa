//! Same-engine AR measurements with a cold prefix on each request.

use super::{diag_ids, prefill_diag_session, DiagResult};
use crate::runtime_flags;
use sha2::{Digest, Sha256};
use std::time::Instant;

/// One observation per process. Warm the actual prompt and session, then
/// time through the first token without allocating oracle readback buffers.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_warm_prefill_ttft() -> DiagResult {
    warm_prefill(false)
}

/// Compare state and logit bits across revisions with the same partition.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_warm_prefill_digest() -> DiagResult {
    warm_prefill(true)
}

fn warm_prefill(oracle: bool) -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let mut session = prefill_diag_session(&dir, ids.len())?;
    assert!(session.profiler_mut().is_none());
    assert!(!runtime_flags::decode_profile_enabled());
    assert!(!runtime_flags::qwen4_prefill_profile());
    let setting = runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS")
        .ok_or("set SARAGOSSA_QWEN4_PREFILL_ROWS for both arms")?;
    let expected = setting.parse::<usize>()?.min(prefix.len()).max(1);
    let mut first = None;
    for warm in [false, true] {
        let started = Instant::now();
        session.begin_prompt(false)?;
        session.prefill(prefix)?;
        let prefill = started.elapsed();
        let digest = if oracle && warm {
            let state = session.state_digest()?;
            let mut hash = Sha256::new();
            hash.update(bytemuck::cast_slice::<u32, u8>(&state.bits));
            hash.update(format!("{:?}", state.context));
            Some(hash)
        } else {
            None
        };
        let step = session.step(last, digest.is_some(), false)?;
        let ttft = started.elapsed();
        assert_eq!(session.reused_prefix_tokens, 0);
        // NOTE: Replay (0 or 1) bypasses the guard and consumes one token at a time.
        let rows = session.guarded_chunk_rows.max(1);
        assert_eq!(rows, expected, "guard changed the requested partition");
        assert_eq!(
            *first.get_or_insert((rows, step.argmax)),
            (rows, step.argmax)
        );
        if warm && !oracle {
            println!(
                "warm_prefill n={} rows={rows} first={} prefill_s={:.9} ttft_s={:.9}",
                ids.len(),
                step.argmax,
                prefill.as_secs_f64(),
                ttft.as_secs_f64()
            );
        }
        if let Some(mut hash) = digest {
            let logits = step.logits.ok_or("missing logits")?;
            hash.update(bytemuck::cast_slice::<f32, u8>(&logits));
            println!(
                "warm_prefill_digest={} n={} rows={rows}",
                crate::hex(hash.finalize()),
                ids.len()
            );
        }
    }
    Ok(())
}
