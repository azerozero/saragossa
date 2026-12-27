//! Cold-open each arm under its actual switches. Rewinding KV lengths alone
//! would let a missing candidate write inherit the reference's bytes.

use super::super::session::{MtpInput, StateDigest, StepOutput};
use super::super::speculative::{
    generate_speculative, generate_speculative_streaming, SpecOptions,
};
use super::{diag_ids, DiagResult, FlashNextSession};
use crate::metal_backend::row_trace::{self, Capture};
use crate::qwen_loader::qwen4_exp::{fixture, Qwen4ExpCheckpoint};
use crate::runtime_flags::{self, with_qwen4_prefill_fast};
use crate::Result;
use std::path::Path;

// Pin both arms even when the process inherits a different default.
const SERIAL_A: bool = false;
const AHEAD_B: bool = true;

// NOTE: Drain autoreleased command and encoder references before the next
// cold open. Only host observations may outlive the session under test.
fn arm<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    runtime_flags::with_qwen4_encode_ahead(enabled, || {
        assert_eq!(runtime_flags::qwen4_encode_ahead(), enabled);
        eprintln!(
            "identity arm={} SARAGOSSA_QWEN4_ENCODE_AHEAD={}",
            if enabled { "B" } else { "A" },
            u8::from(enabled)
        );
        metal::objc::rc::autoreleasepool(run)
    })
}

fn bits(values: &[f32]) -> Vec<u32> {
    assert!(values.iter().all(|v| v.is_finite()));
    values.iter().map(|v| v.to_bits()).collect()
}

fn open(path: &Path, capacity: usize, mtp: bool) -> Result<FlashNextSession> {
    let mut ckpt = Qwen4ExpCheckpoint::open_full(path)?;
    assert_eq!(ckpt.native_layers, ckpt.config.layer_kinds.len());
    if !mtp {
        ckpt.config.mtp_layers = 0;
    }
    FlashNextSession::open(
        ckpt,
        capacity,
        Some(crate::memory_guard::process_memory_guard()),
    )
}

#[test]
#[ignore = "Metal on synthetic Flash-Next weights, AR outputs and sparse QSA"]
fn qwen4_encode_ahead_ar_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    fixture::resident_fixture(dir.path(), false, 3)?;
    // NOTE: The fixture keeps four blocks of four. Cross into sparse QSA.
    let prompt: Vec<_> = (1..=18).collect();
    with_qwen4_prefill_fast(false, || check_ar(dir.path(), &prompt, true))
}

#[test]
#[ignore = "Metal on synthetic Flash-Next weights, deferred errors and capacity"]
fn qwen4_encode_ahead_errors_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    fixture::resident_fixture(dir.path(), false, 3)?;
    let (one, two, last, full, capacity, vocab) = arm(
        SERIAL_A,
        || -> std::result::Result<_, Box<dyn std::error::Error>> {
            let mut s = open(dir.path(), 3, false)?;
            let vocab = s
                .step(usize::MAX, false, false)
                .err()
                .ok_or("accepted invalid token")?;
            s.step(1, false, false)?;
            let one = s.state_digest()?;
            s.step(2, false, false)?;
            let two = s.state_digest()?;
            let last = s.step(3, false, false)?.argmax;
            let capacity = s
                .step(4, false, false)
                .err()
                .ok_or("accepted excess token")?;
            Ok((
                one,
                two,
                last,
                s.state_digest()?,
                capacity.to_string(),
                vocab.to_string(),
            ))
        },
    )?;
    arm(AHEAD_B, || -> DiagResult {
        let mut s = open(dir.path(), 3, false)?;
        let invalid = s
            .ar_steps(false, false, true)
            .step(usize::MAX, true)
            .err()
            .ok_or("accepted invalid token")?;
        assert_eq!(invalid.to_string(), vocab);
        s.ar_steps(false, false, true).step(1, true)?;
        assert!(s.state_digest()? == one);
        s.fail_next_ngram_read = true;
        assert!(s.ar_steps(false, false, true).step(2, true).is_err());
        s.fail_encode_after_layer = Some(2);
        assert!(s.ar_steps(false, false, true).step(2, true).is_err());
        assert!(s.state_digest()? == one);

        for cancel in [false, true] {
            // NOTE: A reset ignores unused PLE slots without clearing them.
            // Compare partial rings only between cold sessions.
            let mut s = open(dir.path(), 3, false)?;
            let mut steps = s.ar_steps(false, false, true);
            steps.step(1, true)?;
            // Step two is already encoded. Only its successor can fail.
            steps.fail_successor(2);
            steps.step(2, true)?;
            assert!(steps.has_successor());
            if !cancel {
                let error = steps.step(3, true).err().ok_or("lost deferred error")?;
                assert!(error.to_string().contains("encoding failure after layer 2"));
                assert!(!steps.has_successor());
            }
            drop(steps);
            assert!(s.state_digest()? == two);
            let mut steps = s.ar_steps(false, false, true);
            assert_eq!(steps.step(3, true)?.argmax, last);
            assert!(!steps.has_successor());
            let error = steps.step(4, true).err().ok_or("accepted excess token")?;
            assert_eq!(error.to_string(), capacity);
            drop(steps);
            assert!(s.state_digest()? == full);
        }

        s.reset()?;
        let mut steps = s.ar_steps(false, false, true);
        steps.fail_completion = true;
        let error = steps
            .step(1, true)
            .err()
            .ok_or("expected completion failure")?;
        assert!(error.to_string().contains("completion failed (injected)"));
        assert!(!steps.has_successor());
        assert!(steps.step(2, false).is_err());
        drop(steps);
        s.reset()?;
        s.step(1, false, false)?;
        assert!(s.state_digest()? == one);
        Ok(())
    })
}

#[test]
#[ignore = "Metal on synthetic Flash-Next weights, MTP verification and rollback"]
fn qwen4_encode_ahead_mtp_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    fixture::resident_fixture_with_head(dir.path(), false, 3, true)?;
    with_qwen4_prefill_fast(false, || check_mtp(dir.path(), &[1, 2, 3, 4, 5, 6]))
}

#[test]
#[ignore = "Metal on synthetic Flash-Next weights, hybrid seed, stale commands and failure"]
fn qwen4_encode_ahead_hybrid_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    fixture::resident_fixture_with_head(dir.path(), false, 3, true)?;
    let ckpt = Qwen4ExpCheckpoint::open_full(dir.path())?;
    for fast in [false, true] {
        with_qwen4_prefill_fast(fast, || {
            runtime_flags::with_qwen4_mtp_seed_state_only(true, || {
                runtime_flags::with_qwen4_mtp_seed_batched(true, || {
                    for enabled in [SERIAL_A, AHEAD_B] {
                        arm(enabled, || {
                            let plan = super::super::weights::load_plan(&ckpt);
                            let base = 4 + ckpt.config.layer_kinds.len();
                            assert_eq!(plan.len(), base + usize::from(fast));
                            if fast {
                                let table = super::super::weights::embedding_stage(&ckpt);
                                assert_eq!(plan[base].resident, table.resident);
                                assert_eq!(plan[base].transient, table.transient);
                            }
                        });
                    }
                });
            });
        });
    }
    drop(ckpt);
    let prompt = [1, 2, 3, 4, 5, 6];
    with_qwen4_prefill_fast(false, || -> DiagResult {
        let run = |enabled| {
            arm(
                enabled,
                || -> std::result::Result<_, Box<dyn std::error::Error>> {
                    let mut s = open(dir.path(), 20, true)?;
                    let options = SpecOptions {
                        suffix: Some(runtime_flags::DEFAULT_SUFFIX_PARAMS),
                        ..Default::default()
                    };
                    let output = generate_speculative(&mut s, &prompt, 5, 1, &[], &options)?;
                    assert_eq!(s.mtp_seed_batched_rows, 0);
                    let pairs = output
                        .cycles
                        .iter()
                        .filter(|c| !c.suffix && c.depth == 1)
                        .count();
                    assert!(pairs > 0);
                    assert_eq!(s.prepared_steps, [0, if enabled { pairs } else { 0 }]);
                    let hybrid = (output.tokens, output.accepted, state(&s)?);
                    let fail = SpecOptions {
                        fail_verify_cycle: Some(0),
                        ..Default::default()
                    };
                    let error = generate_speculative(&mut s, &prompt, 5, 1, &[], &fail)
                        .err()
                        .ok_or("lost injected verification failure")?
                        .to_string();
                    assert!(
                        error.contains("injected encoding failure at row 1"),
                        "{error}"
                    );
                    assert_eq!(error.contains("prepared verification"), enabled, "{error}");
                    assert_eq!(s.position(), prompt.len());
                    assert_eq!(s.mtp_rows(), Some(prompt.len()));
                    Ok((hybrid, state(&s)?, s.step(7, true, false)?.argmax))
                },
            )
        };
        assert!(run(SERIAL_A)? == run(AHEAD_B)?);
        arm(AHEAD_B, || -> DiagResult {
            for other_session in [false, true] {
                // Both fresh sessions must have the same epoch. Only the
                // owner check can reject the foreign command in that case.
                let mut s = open(dir.path(), 20, true)?;
                let anchor =
                    generate_speculative(&mut s, &prompt, 1, 1, &[], &SpecOptions::default())?;
                let y = anchor.tokens[0];
                let (_, prepared) =
                    s.mtp_draft(MtpInput::Host(&anchor.residuals[0]), y, true, true)?;
                assert!(prepared.is_some());
                if other_session {
                    s = open(dir.path(), 20, true)?;
                }
                generate_speculative(&mut s, &prompt, 1, 1, &[], &SpecOptions::default())?;
                s.verify_after_draft(&[y, 7], true, prepared)?;
                s.accept(0)?;
                assert_eq!(s.prepared_steps, [0, 0], "stale command submitted");
            }
            Ok(())
        })
    })
}

#[test]
#[ignore = "full-depth Metal identity with SARAGOSSA_QWEN4EXP_DIR and MTP weights"]
fn qwen4_encode_ahead_full_depth_bitwise() -> DiagResult {
    let dir =
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing Qwen4 weights")?;
    let ids = if runtime_flags::env_var_os("SARAGOSSA_QWEN4_DIAG_IDS").is_some() {
        diag_ids()?
    } else {
        (1..=32).collect()
    };
    check_ar(&dir, &ids, false)?;
    check_mtp(&dir, &ids)
}

fn check_ar(path: &Path, prompt: &[usize], require_sparse: bool) -> DiagResult {
    let (&last, prefix) = prompt.split_last().ok_or("empty prompt")?;
    for (logits, layers) in [(false, false), (true, false), (false, true), (true, true)] {
        let run = |enabled| {
            arm(enabled, || -> Result<_> {
                let mut s = open(path, prompt.len() + 7, false)?;
                s.reset()?;
                s.prefill(prefix)?;
                let initial = (s.guarded_chunk_rows, s.state_digest()?, s.raw_ring_bits()?);
                let vocab = s.draft_target().config.vocab;
                let mut input = last;
                let mut outputs = Vec::new();
                let mut sparse = false;
                let mut steps = s.ar_steps(logits, layers, !logits);
                for i in 0..8 {
                    let step = steps.step(input, i != 7)?;
                    let captured: Vec<_> = step.layers.iter().flatten().map(|v| bits(v)).collect();
                    let qsa: Vec<_> = step
                        .qsa
                        .into_iter()
                        .flatten()
                        .map(|v| {
                            v.map(|(ids, scores)| {
                                sparse = true;
                                (ids, bits(&scores))
                            })
                        })
                        .collect();
                    outputs.push((
                        step.argmax,
                        step.logits.as_deref().map(bits),
                        captured,
                        step.routing,
                        qsa,
                    ));
                    input = if logits && i == 2 {
                        let chosen = (step.argmax as usize + 1) % vocab;
                        assert_ne!(chosen, step.argmax as usize);
                        chosen
                    } else {
                        step.argmax as usize
                    };
                }
                drop(steps);
                assert!(!require_sparse || !layers || sparse);
                assert_eq!(s.prepared_steps, [if enabled { 7 } else { 0 }, 0]);
                assert_eq!(s.position(), prompt.len() + 7);
                Ok((initial, outputs, s.state_digest()?, s.raw_ring_bits()?))
            })
        };
        assert!(
            run(SERIAL_A)? == run(AHEAD_B)?,
            "AR differs, logits={logits} layers={layers}"
        );
    }
    Ok(())
}

#[derive(PartialEq)]
struct State {
    trunk: StateDigest,
    rings: Vec<u32>,
    history: Vec<u32>,
}

fn state(s: &FlashNextSession) -> Result<State> {
    Ok(State {
        trunk: s.state_digest()?,
        rings: s.raw_ring_bits()?,
        history: s.mtp_state_digest()?,
    })
}

fn residual(step: &StepOutput) -> &[f32] {
    step.layers
        .as_ref()
        .and_then(|v| v.last())
        .expect("invariant: captured trunk residual")
}

type Prediction = (u32, Vec<u32>);

fn draft(s: &mut FlashNextSession, h: &[f32], token: usize) -> Result<Prediction> {
    let output = s.mtp_step(MtpInput::Host(h), token, true, false)?;
    Ok((
        output.argmax,
        bits(&output.logits.expect("invariant: requested draft logits")),
    ))
}

#[derive(PartialEq)]
struct Continuation {
    committed: State,
    draft: Prediction,
    history: Vec<u32>,
    ar: Prediction,
}

fn continuation(s: &mut FlashNextSession, h: &[f32], pending: usize) -> Result<Continuation> {
    let committed = state(s)?;
    let draft = draft(s, h, pending)?;
    let history = s.mtp_state_digest()?;
    let step = s.step(pending, true, false)?;
    Ok(Continuation {
        committed,
        draft,
        history,
        ar: (
            step.argmax,
            bits(&step.logits.expect("invariant: requested AR logits")),
        ),
    })
}

struct Oracle {
    prefix: State,
    proposal: Prediction,
    tokens: Vec<usize>,
    residuals: Vec<Vec<u32>>,
    verify_logits: Vec<u32>,
    next: Continuation,
}

// Use the configured FAST prompt partition, then only scalar trunk and MTP
// steps. No verification, acceptance, history rebuild or rollback in the oracle.
fn scalar(path: &Path, prompt: &[usize], keep: usize) -> Result<Oracle> {
    let mut s = open(path, prompt.len() + 16, true)?;
    s.reset()?;
    if runtime_flags::qwen4_prefill_fast() {
        s.prefill_mtp(prompt)?;
    } else {
        for pair in prompt.windows(2) {
            let step = s.step(pair[0], false, true)?;
            s.mtp_step(MtpInput::Host(residual(&step)), pair[1], false, false)?;
        }
    }
    let anchor = s.step(prompt[prompt.len() - 1], false, true)?;
    let prefix = state(&s)?;
    let y = anchor.argmax as usize;
    let proposal = draft(&mut s, residual(&anchor), y)?;
    let mut tokens = vec![y];
    let mut residuals = vec![bits(residual(&anchor))];
    let mut verify_logits = Vec::new();
    let mut row = s.step(y, true, true)?;
    for index in 0..=keep {
        if index > 0 {
            let token = row.argmax as usize;
            s.mtp_step(MtpInput::Host(residual(&row)), token, false, false)?;
            row = s.step(token, true, true)?;
        }
        tokens.push(row.argmax as usize);
        residuals.push(bits(residual(&row)));
        verify_logits.extend(bits(
            row.logits.as_deref().expect("invariant: scalar logits"),
        ));
    }
    let next = continuation(&mut s, residual(&row), row.argmax as usize)?;
    Ok(Oracle {
        prefix,
        proposal,
        tokens,
        residuals,
        verify_logits,
        next,
    })
}

fn check_mtp(path: &Path, prompt: &[usize]) -> DiagResult {
    let capacity = prompt.len() + 16;
    let natural = |enabled| {
        arm(enabled, || -> Result<_> {
            let mut s = open(path, capacity, true)?;
            let run = generate_speculative(&mut s, prompt, 9, 1, &[], &SpecOptions::default())?;
            let cycles = run.cycles.iter().filter(|cycle| cycle.depth == 1).count();
            assert!(cycles > 0);
            assert_eq!(s.prepared_steps, [0, if enabled { cycles } else { 0 }]);
            let residuals: Vec<_> = run.residuals.iter().map(|v| bits(v)).collect();
            Ok((run.tokens, run.accepted, residuals, state(&s)?))
        })
    };
    assert!(
        natural(SERIAL_A)? == natural(AHEAD_B)?,
        "MTP generation differs"
    );

    for keep in [0, 1] {
        let expected = arm(SERIAL_A, || scalar(path, prompt, keep))?;
        let y = expected.tokens[0];
        let target = expected.tokens[1];
        let forced = if keep == 1 {
            target
        } else {
            usize::from(target == 0)
        };
        let capture = |enabled| {
            arm(enabled, || -> Result<_> {
                let mut s = open(path, capacity, true)?;
                let anchor =
                    generate_speculative(&mut s, prompt, 1, 1, &[], &SpecOptions::default())?;
                assert!(state(&s)? == expected.prefix, "MTP prompt state differs");
                assert_eq!(anchor.tokens, [y]);
                let ((proposal, rows), trace) = row_trace::capture(Capture::Free, || {
                    let (proposal, prepared) =
                        s.mtp_draft(MtpInput::Host(&anchor.residuals[0]), y, true, true)?;
                    s.mtp_snapshot_raw()?;
                    let rows = s.verify_after_draft(&[y, forced], true, prepared)?;
                    Ok((proposal, rows))
                })?;
                assert_eq!(s.prepared_steps, [0, usize::from(enabled)]);
                assert_eq!(proposal.argmax, expected.proposal.0);
                assert!(
                    bits(&proposal.logits.expect("invariant: draft logits")) == expected.proposal.1
                );
                let logits = &trace.last().expect("invariant: full trunk")["verify_logits"];
                assert_eq!(logits.len(), 2 * s.draft_target().config.vocab);
                assert!(logits.iter().all(|&x| f32::from_bits(x).is_finite()));
                assert!(
                    logits.starts_with(&expected.verify_logits),
                    "scalar logits differ"
                );
                let rows: Vec<_> = rows.iter().map(|r| (r.argmax, bits(&r.residual))).collect();
                // Retain every word, including the rejected row, for the other arm.
                Ok((rows, trace))
            })
        };
        assert!(
            capture(SERIAL_A)? == capture(AHEAD_B)?,
            "verify trace differs, keep={keep}"
        );

        for enabled in [SERIAL_A, AHEAD_B] {
            arm(enabled, || -> DiagResult {
                let mut s = open(path, capacity, true)?;
                let override_draft = |_: usize, _: usize, _: usize, _: usize| forced;
                let options = SpecOptions {
                    overrides: Some(&override_draft),
                    ..Default::default()
                };
                // Stop on the next pending token, before a second cycle starts.
                let mut emitted = 0;
                let run =
                    generate_speculative_streaming(&mut s, prompt, 3, 1, &[], &options, |_, _| {
                        emitted += 1;
                        emitted <= 1 + keep
                    })?;
                assert_eq!(run.accepted, [keep]);
                assert_eq!(run.tokens, expected.tokens);
                assert!(run
                    .residuals
                    .iter()
                    .map(|v| bits(v))
                    .eq(expected.residuals.iter().cloned()));
                assert_eq!(s.prepared_steps, [0, usize::from(enabled)]);
                assert_eq!(s.position(), prompt.len() + 1 + keep);
                assert_eq!(s.mtp_rows(), Some(prompt.len() + keep));
                let next = continuation(&mut s, &run.residuals[1 + keep], run.tokens[1 + keep])?;
                assert!(
                    next == expected.next,
                    "rollback or next proposal differs, keep={keep} ahead={enabled}"
                );
                Ok(())
            })?;
        }
    }
    Ok(())
}
