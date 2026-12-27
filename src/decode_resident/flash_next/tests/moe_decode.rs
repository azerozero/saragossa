//! Full-depth identity and decode-only paired timing on a warm executor.

use super::super::session::{MtpInput, StateDigest, StepOutput};
use super::abba::{run, Observation};
use super::hc_decode::assert_step;
use super::shared_u8::capture;
use super::{diag_ids, suffix, DiagResult, FlashNextSession};
use crate::metal_backend::row_trace::{self, Capture};
use crate::qwen4_generation::{accepted_prefix, GenerationMode};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::{self, with_qwen4_moe_decode};
use crate::test_support::abba::Arm;
use crate::Result;

const LAYERS: usize = 40;

fn open(n: usize, mtp: bool) -> std::result::Result<FlashNextSession, Box<dyn std::error::Error>> {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    assert_eq!(
        ckpt.config.layer_kinds.len(),
        LAYERS,
        "full 35B trunk required"
    );
    if !mtp {
        ckpt.config.mtp_layers = 0;
    }
    let guard = crate::memory_guard::process_memory_guard();
    let session = FlashNextSession::open(ckpt, n + 128, Some(guard))?;
    assert_eq!(session.mtp_rows().is_some(), mtp);
    Ok(session)
}

pub(super) fn folded(paths: &[String], rows: usize) -> usize {
    let count = |kernel: &str| {
        let prefix = format!("{kernel} M={rows} ");
        paths.iter().filter(|p| p.starts_with(&prefix)).count()
    };
    let n = count("moe_select_swiglu");
    assert_eq!(
        n,
        count(if rows == 1 {
            "moe_down_combine"
        } else {
            "moe_down_combine_verify"
        })
    );
    n
}

#[derive(PartialEq)]
struct State {
    trunk: StateDigest,
    rings: Vec<u32>,
    mtp: Vec<u32>,
    position: usize,
}

fn state(s: &FlashNextSession) -> Result<State> {
    Ok(State {
        trunk: s.state_digest()?,
        rings: s.raw_ring_bits()?,
        mtp: s.mtp_state_digest()?,
        position: s.position(),
    })
}

struct Cycle {
    pending: usize,
    draft: u32,
    draft_bits: Vec<u32>,
    proposal: usize,
    predictions: Vec<usize>,
    accepted: usize,
    residuals: Vec<u32>,
    trace: Vec<row_trace::Layer>,
    committed: State,
    continuation: StepOutput,
    next_draft: Vec<u32>,
}

fn cycle(
    s: &mut FlashNextSession,
    last: usize,
    proposal: Option<usize>,
    enabled: bool,
) -> Result<Cycle> {
    let first = s.verify(&[last])?;
    s.accept(0)?;
    let pending = first[0].argmax as usize;
    let ((draft, _), paths) = capture(|| {
        s.with_moe_decode(true, |s| {
            s.mtp_draft(MtpInput::Host(&first[0].residual), pending, true, false)
        })
    })?;
    assert_eq!(folded(&paths, 1), usize::from(enabled), "MTP draft");
    let mut draft_bits = draft
        .routing
        .expect("invariant: test captures draft routing");
    if let Some((ids, scores)) = &draft.qsa {
        draft_bits.extend(ids);
        draft_bits.extend(scores.iter().map(|x| x.to_bits()));
    }
    let hidden = crate::metal_backend::read_f32_buffer(
        s.mtp_hidden_buffer().expect("invariant: loaded MTP head"),
        first[0].residual.len(),
    )?;
    for values in [
        first[0].residual.as_slice(),
        &draft.input,
        draft
            .logits
            .as_deref()
            .expect("invariant: requested draft logits"),
        &hidden,
    ] {
        assert!(values.iter().all(|v| v.is_finite()));
        draft_bits.extend(values.iter().map(|v| v.to_bits()));
    }
    let clean = s.mtp_rows().expect("invariant: loaded MTP head");
    s.mtp_snapshot_raw()?;
    let proposal = proposal.unwrap_or(draft.argmax as usize);
    let ((verified, mut trace), paths) = capture(|| {
        row_trace::capture(Capture::Free, || {
            s.with_moe_decode(true, |s| s.verify(&[pending, proposal]))
        })
    })?;
    assert_eq!(folded(&paths, 2), if enabled { LAYERS } else { 0 });
    assert_eq!(trace.len(), LAYERS);
    for layer in &mut trace {
        // NOTE: These two intermediates only exist in the control. Compare
        // every common tensor, including the fused output and each row's IDs.
        layer.remove("down");
        layer.remove("shared_down");
        assert_eq!(layer["ids"].len(), 16);
        assert_eq!(layer["scores"].len(), 16);
    }
    let logits = &trace[LAYERS - 1]["verify_logits"];
    assert_eq!(logits.len(), 2 * draft.logits.as_ref().map_or(0, Vec::len));
    assert!(logits.iter().all(|&x| f32::from_bits(x).is_finite()));
    let predictions: Vec<_> = verified.iter().map(|r| r.argmax as usize).collect();
    let accepted = accepted_prefix(&[proposal], predictions.iter().copied(), &[]);
    s.accept(accepted)?;
    s.mtp_truncate(clean)?;
    if accepted == 1 {
        s.mtp_rebuild(&[(&verified[0].residual, proposal)], None)?;
    }
    let committed = state(s)?;
    let next_draft = next_prediction(
        s,
        &verified[accepted].residual,
        predictions[accepted],
        enabled,
    )?;
    let residuals = verified
        .into_iter()
        .flat_map(|r| r.residual.into_iter().map(f32::to_bits))
        .collect();
    let (continuation, paths) = capture(|| s.greedy_step(predictions[accepted], true, true))?;
    assert_eq!(folded(&paths, 1), if enabled { LAYERS } else { 0 });
    Ok(Cycle {
        pending,
        draft: draft.argmax,
        draft_bits,
        proposal,
        predictions,
        accepted,
        residuals,
        trace,
        committed,
        continuation,
        next_draft,
    })
}

fn next_prediction(
    s: &mut FlashNextSession,
    h: &[f32],
    token: usize,
    enabled: bool,
) -> Result<Vec<u32>> {
    let ((draft, _), paths) = capture(|| {
        s.with_moe_decode(true, |s| s.mtp_draft(MtpInput::Host(h), token, true, false))
    })?;
    assert_eq!(
        folded(&paths, 1),
        usize::from(enabled),
        "subsequent MTP draft"
    );
    let mut bits = vec![draft.argmax];
    bits.extend(
        draft
            .routing
            .expect("invariant: test captures draft routes"),
    );
    bits.extend(
        draft
            .logits
            .expect("invariant: requested draft logits")
            .into_iter()
            .map(f32::to_bits),
    );
    Ok(bits)
}

/// Replay committed tokens one at a time without any speculative writes,
/// acceptance of multiple rows, truncation or batched rebuild.
fn replay_committed(s: &mut FlashNextSession, last: usize, cycle: &Cycle) -> Result<()> {
    let mut row = s.verify(&[last])?.remove(0);
    s.accept(0)?;
    for &token in &[cycle.pending, cycle.proposal][..=cycle.accepted] {
        assert_eq!(row.argmax as usize, token);
        s.mtp_step(MtpInput::Host(&row.residual), token, false, false)?;
        row = s.verify(&[token])?.remove(0);
        s.accept(0)?;
    }
    assert!(state(s)? == cycle.committed, "committed-prefix replay");
    let next = row.argmax as usize;
    assert_eq!(next, cycle.predictions[cycle.accepted]);
    assert!(
        next_prediction(s, &row.residual, next, false)? == cycle.next_draft,
        "replayed MTP prediction"
    );
    assert_step(&s.greedy_step(next, true, true)?, &cycle.continuation);
    Ok(())
}

fn raw_rollback(s: &mut FlashNextSession, ids: &[usize]) -> Result<()> {
    // NOTE: A real depth-one cycle has no chained row to truncate. Append
    // one legacy speculative row separately, off the compression boundary.
    s.prefill_mtp(&ids[..3])?;
    let first = s.verify(&[ids[2]])?.remove(0);
    s.accept(0)?;
    let (draft, _) = s.with_moe_decode(true, |s| {
        s.mtp_draft(
            MtpInput::Host(&first.residual),
            first.argmax as usize,
            true,
            false,
        )
    })?;
    let clean = s.mtp_rows().expect("invariant: MTP history loaded");
    let (compress, raw) = s.mtp_raw_ring()?;
    assert!(!clean.is_multiple_of(compress));
    let before = s.mtp_state_digest()?;
    s.mtp_snapshot_raw()?;
    let previous = s
        .mtp_hidden_buffer()
        .expect("invariant: MTP head loaded")
        .clone();
    let (_, paths) = capture(|| {
        s.mtp_draft(
            MtpInput::Resident(&previous),
            draft.argmax as usize,
            false,
            false,
        )
    })?;
    assert_eq!(folded(&paths, 1), 0, "chained draft");
    assert_eq!(s.mtp_rows(), Some(clean + 1));
    assert_ne!(s.mtp_raw_ring()?.1, raw);
    s.mtp_truncate(clean)?;
    assert_eq!(s.mtp_rows(), Some(clean));
    assert_eq!(s.mtp_raw_ring()?.1, raw);
    assert!(s.mtp_state_digest()? == before, "truncated MTP history");
    Ok(())
}

struct Prefix {
    state: State,
    continuation: StepOutput,
}

/// Start each path from empty state. A six-token prefix ends with a two-row
/// chunk, regardless of the main prompt's partition.
fn prefixes(s: &mut FlashNextSession, ids: &[usize], enabled: bool) -> Result<Vec<Prefix>> {
    let empty = s.checkpoint(Some(crate::memory_guard::process_memory_guard()))?;
    let mut results = Vec::new();
    for (fast, rows) in [(true, 4), (false, 4), (false, 1), (false, 0)] {
        s.restore(&empty)?;
        runtime_flags::with_qwen4_prefill_fast(fast, || -> Result<()> {
            let (_, paths) = capture(|| {
                if rows != 0 {
                    return s.prefill_with_rows(&ids[..6], rows);
                }
                // NOTE: Legacy non-FAST MTP replay predicts on each prompt pair.
                for pair in ids[..7].windows(2) {
                    let row = s.verify(&pair[..1])?.remove(0);
                    s.accept(0)?;
                    s.mtp_step(MtpInput::Host(&row.residual), pair[1], false, false)?;
                }
                Ok(())
            })?;
            assert_eq!(
                folded(&paths, 1) + folded(&paths, 2),
                0,
                "prefill or replay"
            );
            if rows == 4 {
                assert_eq!(s.guarded_chunk_rows, 4);
                let count = |prefix: &str| paths.iter().filter(|p| p.starts_with(prefix)).count();
                let verify = count("moe_shared_verify_rows M=2 ");
                let coop = count("moe_shared_rows_coop M=2 ");
                assert_eq!(verify + coop, LAYERS, "two-row prefill tail FAST={fast}");
                if !fast {
                    assert_eq!(verify, LAYERS, "non-FAST prefill");
                }
            }
            let state = state(s)?;
            let (continuation, paths) = capture(|| s.greedy_step(ids[6], true, true))?;
            assert_eq!(folded(&paths, 1), if enabled { LAYERS } else { 0 });
            results.push(Prefix {
                state,
                continuation,
            });
            Ok(())
        })?;
    }
    s.restore(&empty)?;
    raw_rollback(s, ids)?;
    s.restore(&empty)?;
    Ok(results)
}

fn seed(s: &mut FlashNextSession, ids: &[usize]) -> Result<State> {
    let (_, paths) = capture(|| s.prefill_mtp(ids))?;
    assert_eq!(folded(&paths, 1) + folded(&paths, 2), 0, "MTP prefill");
    assert_eq!(s.mtp_rows(), Some(ids.len() - 1));
    state(s)
}

#[test]
#[ignore = "real weights: implicit greedy MoE decode on the full Flash-Next trunk"]
fn moe_decode_default_greedy_bitwise() -> DiagResult {
    assert_eq!(runtime_flags::qwen4_moe_decode_override(), None);
    let mut session = open(1, false)?;
    let (candidate, paths) = capture(|| session.greedy_step(0, true, true))?;
    assert_eq!(folded(&paths, 1), LAYERS, "implicit greedy decode");
    session.reset()?;
    let (reference, paths) =
        with_qwen4_moe_decode(false, || capture(|| session.greedy_step(0, true, true)))?;
    assert_eq!(folded(&paths, 1), 0, "legacy greedy decode");
    assert_step(&candidate, &reference);
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn moe_decode_trunk_and_rollback_bitwise() -> DiagResult {
    let ids = diag_ids()?;
    let last = *ids.last().ok_or("empty prompt")?;
    assert!(ids.len() >= 7);
    // NOTE: Pin A through construction and dispatch. Drop its executor
    // before loading the candidate weights with B explicitly enabled.
    let (short, seeded, first) = with_qwen4_moe_decode(false, || {
        let mut cold = open(ids.len(), true)?;
        cold.verify_batched = Some(true);
        let short = prefixes(&mut cold, &ids, false)?;
        let seeded = seed(&mut cold, &ids)?;
        let (first, paths) = capture(|| cold.greedy_step(last, true, true))?;
        assert_eq!(folded(&paths, 1), 0);
        Ok::<_, Box<dyn std::error::Error>>((short, seeded, first))
    })?;
    let mut s = with_qwen4_moe_decode(true, || open(ids.len(), true))?;
    s.verify_batched = Some(true);
    with_qwen4_moe_decode(true, || -> Result<()> {
        let fresh = prefixes(&mut s, &ids, true)?;
        assert_eq!(short.len(), fresh.len());
        for (reference, candidate) in short.into_iter().zip(fresh) {
            assert!(reference.state == candidate.state, "cold prefill state");
            assert_step(&candidate.continuation, &reference.continuation);
        }
        assert!(seed(&mut s, &ids)? == seeded, "cold MTP prefill and seed");
        Ok(())
    })?;
    drop(seeded);
    let base = s.checkpoint(Some(crate::memory_guard::process_memory_guard()))?;
    let mut ar = |enabled| -> Result<_> {
        s.restore(&base)?;
        with_qwen4_moe_decode(enabled, || {
            let mut steps = Vec::new();
            let mut token = last;
            for _ in 0..8 {
                let (step, paths) = capture(|| s.greedy_step(token, true, true))?;
                assert_eq!(folded(&paths, 1), if enabled { LAYERS } else { 0 });
                token = step.argmax as usize;
                steps.push(step);
            }
            Ok((steps, state(&s)?))
        })
    };
    {
        let (old, a) = ar(false)?;
        let (new, b) = ar(true)?;
        assert_step(&new[0], &first);
        for (reference, candidate) in old.iter().zip(&new) {
            assert_step(candidate, reference);
        }
        assert!(a == b, "AR state");
    }
    let mut next = None;
    let mut seen = [false; 2];
    for _ in 0..2 {
        s.restore(&base)?;
        let a = with_qwen4_moe_decode(false, || cycle(&mut s, last, next, false))?;
        s.restore(&base)?;
        let b = with_qwen4_moe_decode(true, || cycle(&mut s, last, next, true))?;
        assert_eq!(
            (a.pending, a.draft, a.proposal, a.accepted),
            (b.pending, b.draft, b.proposal, b.accepted)
        );
        assert_eq!(a.predictions, b.predictions);
        assert!(
            a.draft_bits == b.draft_bits,
            "MTP inputs, routes, hidden or logits"
        );
        for (index, (old, new)) in a.trace.iter().zip(&b.trace).enumerate() {
            assert!(old.keys().eq(new.keys()), "verify layer {index} captures");
            for (name, words) in old {
                let candidate = &new[name];
                assert_eq!(words.len(), candidate.len(), "verify layer {index} {name}");
                for (i, (x, y)) in words.iter().zip(candidate).enumerate() {
                    assert_eq!(x, y, "verify layer {index} {name} word {i}");
                }
            }
        }
        assert!(a.residuals == b.residuals, "verify residuals");
        assert!(
            a.committed == b.committed,
            "committed trunk, rings or MTP state"
        );
        assert_step(&b.continuation, &a.continuation);
        assert!(a.next_draft == b.next_draft, "MTP continuation");
        drop(b);
        s.restore(&base)?;
        with_qwen4_moe_decode(false, || replay_committed(&mut s, last, &a))?;
        seen[a.accepted] = true;
        // Exercise the opposite decision from the natural draft.
        next = Some(if a.accepted == 0 {
            a.predictions[0]
        } else {
            usize::from(a.predictions[0] == 0)
        });
    }
    assert_eq!(seen, [true; 2]);
    Ok(())
}

#[test]
#[ignore = "real weights: paired AR decode throughput"]
fn moe_decode_ar_abba() -> DiagResult {
    bench(GenerationMode::Greedy, "decode-ar-moe")
}

#[test]
#[ignore = "real weights: paired depth-one MTP decode throughput"]
fn moe_decode_mtp1_abba() -> DiagResult {
    bench(GenerationMode::Speculative { depth: 1 }, "decode-mtp1-moe")
}

fn bench(mode: GenerationMode, endpoint: &str) -> DiagResult {
    let ids = diag_ids()?;
    let mtp = mode.mtp_depth() == 1;
    let mut session = with_qwen4_moe_decode(true, || open(ids.len(), mtp))?;
    assert!(session.profiler_mut().is_none());
    assert!(!runtime_flags::decode_profile_enabled() && !runtime_flags::qwen4_prefill_profile());
    assert!(runtime_flags::qwen4_prefill_fast());
    let mut expected = None;
    run(&ids, endpoint, 1, false, |slot| {
        let enabled = slot.arm == Arm::B;
        let mut measure =
            || with_qwen4_moe_decode(enabled, || suffix::measure(&mut session, &ids, &mode));
        let obs = if slot.warm {
            let (obs, paths) = capture(measure)?;
            let single = folded(&paths, 1);
            let pair = folded(&paths, 2);
            if enabled && mtp {
                // NOTE: With one output left after the pending token, the
                // final cycle still updates history but verifies no draft.
                let pairs = obs.timings.iter().filter(|c| c.depth == 1).count();
                assert!(pairs > 0);
                assert_eq!(single, obs.cycles);
                assert_eq!(pair, pairs * LAYERS);
            } else {
                assert_eq!(single, if enabled { LAYERS * 128 } else { 0 });
                assert_eq!(pair, 0);
            }
            obs
        } else {
            measure()?
        };
        assert_eq!(obs.tokens.len(), 128);
        assert_eq!(
            &obs.tokens,
            expected.get_or_insert_with(|| obs.tokens.clone())
        );
        let tok_s = obs.tokens.len() as f64 / obs.decode.as_secs_f64();
        println!(
            "{endpoint} n={} arm={:?} warm={} decode_tok_s={tok_s:.3}",
            ids.len(),
            slot.arm,
            slot.warm
        );
        // NOTE: The decode clock covers 128 outputs starting at the last input.
        Ok(Observation {
            elapsed: obs.decode,
            prefill: None,
            first: obs.tokens[0] as u32,
            rows: session.guarded_chunk_rows.max(1),
            reused: session.reused_prefix_tokens,
            dispatch: serde_json::json!({"decode_tok_s": tok_s, "tokens": obs.tokens.len(), "cycles": obs.cycles, "accepted": obs.accepted}),
        })
    })
}
