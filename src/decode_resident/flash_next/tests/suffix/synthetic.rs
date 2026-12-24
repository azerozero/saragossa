//! Small resident trunk with a predictable greedy continuation.

use super::{runtime_flags, DiagResult, FlashNextSession, Qwen4ExpCheckpoint, SpecOptions};
use crate::decode_resident::flash_next::speculative::{generate_ar, generate_speculative};
use crate::qwen_loader::qwen4_exp::fixture::resident_fixture;

#[test]
#[ignore = "Metal suffix verification and rollback on synthetic weights"]
fn qwen4_suffix_matches_ar() -> DiagResult {
    let dst = tempfile::tempdir()?;
    resident_fixture(dst.path(), true, 3)?;
    // Pending zero completes [1, 2, 3, 0]. Accept two zeros, then reject 9.
    let prompt = [1, 2, 3, 0, 0, 0, 9, 10, 1, 2, 3];
    let count = 7;
    let capacity = prompt.len() + count - 1;
    let mut session =
        FlashNextSession::open(Qwen4ExpCheckpoint::open(dst.path())?, capacity, None)?;
    assert_eq!(session.mtp_rows(), None);
    let ar = generate_ar(&mut session, &prompt, count, &[])?;
    assert_eq!(ar.tokens, vec![0; count]);
    let state = session.state_digest()?;
    let options = SpecOptions {
        suffix: Some(runtime_flags::DEFAULT_SUFFIX_PARAMS),
        ..Default::default()
    };
    let run = runtime_flags::with_qwen4_prefill_fast(false, || {
        generate_speculative(&mut session, &prompt, count, 0, &[], &options)
    })?;
    assert_eq!(run.tokens, ar.tokens);
    assert!(run.cycles[0].suffix);
    assert_eq!((run.cycles[0].depth, run.cycles[0].accepted), (4, 2));
    assert_eq!(session.position(), capacity);
    assert!(
        session.state_digest()? == state,
        "suffix trunk differs from AR"
    );
    Ok(())
}

fn counter_failure(block: bool) -> DiagResult {
    let dst = tempfile::tempdir()?;
    resident_fixture(dst.path(), false, 3)?;
    let open = || FlashNextSession::open(Qwen4ExpCheckpoint::open(dst.path())?, 16, None);
    let prompt = [1, 2, 3, 4, 8, 9];
    let (cold_tokens, cold_state) = {
        let mut session = open()?;
        let tokens = generate_ar(&mut session, &prompt, 5, &[])?.tokens;
        (tokens, session.state_digest()?)
    };
    let mut session = open()?;
    session.enable_profiling()?;
    session.step(7, false, false)?;
    session
        .profiler_mut()
        .expect("invariant: profiling enabled")
        .fail_next_readback = true;
    let result = if block {
        session.prefill_with_rows(&prompt, 3)
    } else {
        session.step(prompt[0], false, false).map(|_| ())
    };
    assert!(
        matches!(result, Err(crate::InferError::Metal(ref message)) if message == "injected counter readback failure"),
        "{result:?}"
    );
    assert_eq!(session.position(), 1);
    assert_eq!(session.profiler_mut().map(|p| p.steps()), Some(1));
    for rejected in [
        session.step(2, false, false).map(|_| ()),
        session.checkpoint(None).map(|_| ()),
    ] {
        assert!(rejected
            .unwrap_err()
            .to_string()
            .contains("session invalidated"));
    }
    // generate_ar resets the session before consuming the prompt.
    let recovered = generate_ar(&mut session, &prompt, 5, &[])?;
    assert_eq!(recovered.tokens, cold_tokens);
    assert!(
        session.state_digest()? == cold_state,
        "trunk differs from cold"
    );
    let steps = 1 + session.position() as u64;
    assert_eq!(session.profiler_mut().map(|p| p.steps()), Some(steps));
    Ok(())
}

#[test]
#[ignore = "Metal counter readback on a synthetic Flash-Next token"]
fn qwen4_step_counter_failure_requires_reset() -> DiagResult {
    counter_failure(false)
}

#[test]
#[ignore = "Metal counter readback on a synthetic Flash-Next prefill block"]
fn qwen4_prefill_counter_failure_requires_reset() -> DiagResult {
    counter_failure(true)
}
