//! Real-weight prefill oracles. Sessions are opened sequentially so the
//! reference cannot hide missing writes through reused KV or indexer storage.

use super::super::{zeros, MtpInput, MtpOutput, StateDigest, VerifyRow};
use super::{FlashNextSession, LayerState, DEFAULT_PREFILL_ROWS};
use crate::decode_resident::flash_next::speculative::{generate_speculative, SpecOptions};
use crate::metal_backend::{read_f32_buffer, read_u32_buffer, write_f32_buffer, write_u8_buffer};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::{InferError, Result};

fn weights_dir() -> Result<std::path::PathBuf> {
    crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or_else(|| InferError::Config("SARAGOSSA_QWEN4EXP_DIR is required".into()))
}

fn open(dir: &std::path::Path, capacity: usize, sparse: bool) -> Result<FlashNextSession> {
    let mut checkpoint = Qwen4ExpCheckpoint::open(dir)?;
    if sparse {
        checkpoint.config.indexer_budget = checkpoint.config.indexer_compress;
    }
    let mut session = FlashNextSession::open(
        checkpoint,
        capacity,
        Some(crate::memory_guard::process_memory_guard()),
    )?;
    assert_eq!(session.mtp_rows(), Some(0), "MTP weights required");
    session.reset()?;
    Ok(session)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|x| x.to_bits()).collect()
}

#[derive(PartialEq)]
struct Snapshot {
    trunk: StateDigest,
    raw: Vec<u32>,
    mtp: MtpSnapshot,
}

fn snapshot(session: &FlashNextSession) -> Result<Snapshot> {
    Ok(Snapshot {
        trunk: session.state_digest()?,
        raw: session.raw_ring_bits()?,
        mtp: mtp_snapshot(session)?,
    })
}

#[derive(PartialEq)]
struct MtpSnapshot {
    history: Vec<u32>,
    raw: Vec<u32>,
    hidden: Vec<u32>,
    input: Vec<u32>,
}

fn assert_bits_equal(got: &[u32], want: &[u32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label} length");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        assert_eq!(got[i], want[i], "{label} at word {i}");
    }
}

fn assert_seed_chunks(reduced: &[MtpSnapshot], full: &[MtpSnapshot], len: usize, rows: usize) {
    assert_eq!(full.len(), (len - 1).div_ceil(rows));
    assert_eq!(reduced.len(), full.len());
    for (i, (chunk, reference)) in reduced.iter().zip(full).enumerate() {
        for (name, got, want) in [
            ("KV and pooled keys", &chunk.history, &reference.history),
            ("raw ring", &chunk.raw, &reference.raw),
            ("residual", &chunk.hidden, &reference.hidden),
            ("FC input", &chunk.input, &reference.input),
        ] {
            assert_bits_equal(
                got,
                want,
                &format!("{name}, chunk {i}, n={len}, rows={rows}"),
            );
        }
    }
}

fn mtp_snapshot(session: &FlashNextSession) -> Result<MtpSnapshot> {
    let Some(LayerState::Full(full)) = session.states.last() else {
        return Err(InferError::Config("MTP QSA state missing".into()));
    };
    let hidden = session
        .mtp_hidden_buffer()
        .ok_or_else(|| InferError::Config("MTP residual missing".into()))?;
    Ok(MtpSnapshot {
        history: session.mtp_state_digest()?,
        raw: read_u32_buffer(&full.1.raw, (full.1.raw.length() / 4) as usize)?,
        hidden: read_u32_buffer(hidden, session.hc_width())?,
        input: read_u32_buffer(&session.mtp_input_capture, session.hc_width())?,
    })
}

/// The prompt loop before FAST MTP prefill: one verify/accept per token,
/// with the preceding trunk residual paired with this token before its step.
fn legacy_prefill(session: &mut FlashNextSession, prompt: &[usize]) -> Result<VerifyRow> {
    let mut previous: Option<VerifyRow> = None;
    for &token in prompt {
        if let Some(row) = &previous {
            session.mtp_step(MtpInput::Host(&row.residual), token, false, false)?;
        }
        previous = session.verify(&[token])?.into_iter().next();
        session.accept(0)?;
    }
    previous.ok_or_else(|| InferError::Config("empty oracle prompt".into()))
}

fn assert_draft(got: &MtpOutput, want: &MtpOutput) {
    assert_eq!(got.argmax, want.argmax, "first draft");
    assert_eq!(bits(&got.input), bits(&want.input), "MTP fc input");
    let logits = |draft: &MtpOutput| {
        bits(
            draft
                .logits
                .as_deref()
                .expect("invariant: requested draft logits"),
        )
    };
    assert_bits_equal(&logits(got), &logits(want), "first draft logits");
    assert_eq!(
        got.hidden.as_deref().map(bits),
        want.hidden.as_deref().map(bits)
    );
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_mtp_prefill_flag_off_matches_legacy_bitwise() -> Result<()> {
    let dir = weights_dir()?;
    crate::runtime_flags::with_qwen4_prefill_fast(false, || {
        for (len, batched) in [(1, true), (35, true), (35, false)] {
            let prompt: Vec<_> = (1..=len).collect();
            let mut reference = open(&dir, len + 2, false)?;
            reference.verify_batched = Some(batched);
            let want = legacy_prefill(&mut reference, &prompt)?;
            let expected = snapshot(&reference)?;
            let draft = reference.mtp_step(
                MtpInput::Host(&want.residual),
                want.argmax as usize,
                true,
                true,
            )?;
            let after_draft = snapshot(&reference)?;
            drop(reference);

            let mut session = open(&dir, len + 2, false)?;
            session.verify_batched = Some(batched);
            let got =
                generate_speculative(&mut session, &prompt, 1, 1, &[], &SpecOptions::default())?;
            assert_eq!(got.tokens, [want.argmax as usize]);
            assert_eq!(got.residuals.len(), 1);
            assert_eq!(bits(&got.residuals[0]), bits(&want.residual));
            assert_eq!(session.position(), len);
            assert_eq!(session.mtp_rows(), Some(len - 1));
            assert!(
                snapshot(&session)? == expected,
                "flag-off prefill state, n={len}"
            );
            let got_draft =
                session.mtp_step(MtpInput::Host(&got.residuals[0]), got.tokens[0], true, true)?;
            assert_draft(&got_draft, &draft);
            assert!(
                snapshot(&session)? == after_draft,
                "flag-off continuation state"
            );
        }
        Ok(())
    })
}

/// Standalone FAST trunk, capturing directly from its completed output buffer
/// without the production residual visitor or interleaved MTP calls. Single
/// rows use the layer capture, independently of the visitor's ping-pong index.
fn trunk_outputs(
    session: &mut FlashNextSession,
    tokens: &[usize],
    rows: usize,
) -> Result<Vec<Vec<f32>>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let width = session.hc_width();
    let retained = (tokens.len() * width * 4) as u64;
    let rows = rows.clamp(1, tokens.len());
    if rows > 1 {
        assert_eq!(
            session.guarded_prefill_rows(rows, tokens.len(), |_| retained)?,
            rows,
            "memory guard changed the oracle's chunk shape"
        );
    } else {
        crate::memory_guard::process_memory_guard()
            .check_allocation(retained)
            .map_err(InferError::MemoryGuard)?;
    }
    // Same preparation as production: FAST pipelines and PLE row scratch.
    let buffers = session.prefill_row_buffers(rows)?;
    let mut outputs = Vec::new();
    for chunk in tokens.chunks(rows) {
        if chunk.len() == 1 {
            let step = session.step_with(chunk[0], false, true, false, false)?;
            outputs.push(
                step.layers
                    .and_then(|mut layers| layers.pop())
                    .ok_or_else(|| InferError::Metal("trunk layer capture missing".into()))?,
            );
        } else {
            let mut context = session.ple_state.context.clone();
            session.stage_chunk(&buffers, 0, chunk, &mut context, None)?;
            let cur = session.prefill_chunk(&buffers, 0, chunk, &mut context, None)?;
            let all = read_f32_buffer(&buffers.h[cur], chunk.len() * width)?;
            outputs.extend(all.chunks_exact(width).map(<[f32]>::to_vec));
        }
    }
    Ok(outputs)
}

/// Capture each sparse boundary before a subsequent chunk can overwrite
/// the residual or raw ring. Open a fresh session for each switch setting.
fn seed_prompt(
    dir: &std::path::Path,
    prompt: &[usize],
    rows: usize,
    sparse: bool,
    state_only: bool,
    expected_inputs: &[(usize, Vec<u32>)],
) -> Result<(FlashNextSession, Vec<MtpSnapshot>)> {
    let len = prompt.len();
    let mut session = open(dir, len + 2, sparse)?;
    write_u8_buffer(&session.index, &u32::MAX.to_ne_bytes())?;
    let untouched_logits = vec![17.0; session.ckpt.config.vocab];
    write_f32_buffer(&session.logits, &untouched_logits)?;
    let mut seen = 0;
    let mut chunks = Vec::new();
    let mut reduced = 0;
    let mut observe = |s: &FlashNextSession, residuals: &metal::BufferRef, tokens: &[usize]| {
        let width = s.hc_width();
        let h = read_f32_buffer(residuals, tokens.len() * width)?;
        for (row, &token) in h.chunks_exact(width).zip(tokens) {
            let (expected_token, expected_row) = &expected_inputs[seen];
            assert_eq!(token, *expected_token, "MTP token at row {seen}");
            assert_bits_equal(
                &bits(row),
                expected_row,
                &format!("MTP input at row {seen}"),
            );
            seen += 1;
        }
        if state_only {
            reduced += tokens.len() - 1;
        }
        assert_eq!(s.mtp_seed_state_rows, reduced, "reduced rows per chunk");
        assert_eq!(s.mtp_rows(), Some(seen));
        if sparse {
            chunks.push(mtp_snapshot(s)?);
        }
        Ok(())
    };
    crate::runtime_flags::with_qwen4_mtp_seed_state_only(state_only, || {
        session.prefill_mtp_with_rows(prompt, rows, Some(&mut observe))
    })?;
    assert_eq!(read_u32_buffer(&session.index, 1)?, [u32::MAX]);
    assert_eq!(
        bits(&read_f32_buffer(&session.logits, untouched_logits.len())?),
        bits(&untouched_logits),
        "seed must leave prediction outputs untouched"
    );
    if len > 1 && rows > 1 {
        assert_eq!(session.guarded_chunk_rows, rows.min(len - 1));
    }
    assert_eq!(
        seen,
        expected_inputs.len(),
        "MTP seed pairs, n={len}, rows={rows}"
    );
    assert_eq!(session.position(), len - 1);
    assert_eq!(session.mtp_rows(), Some(len - 1));
    Ok((session, chunks))
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_fast_mtp_prefill_matches_trunk_then_seed_bitwise() -> Result<()> {
    let dir = weights_dir()?;
    crate::runtime_flags::with_qwen4_prefill_fast(true, || {
        // Empty prefix, one-row fallback, exact chunks, multiple chunks with a
        // one-row tail, forced replay, sparse QSA pooling and a FAST-size chunk.
        for (len, rows, sparse) in [
            (1, 32, false),
            (2, 32, false),
            (33, 32, false),
            (66, 32, false),
            (66, 1, false),
            (65, 32, true),
            (66, 32, true),
            // A block straddles the boundary and pools on a reduced row.
            (66, 31, true),
            (DEFAULT_PREFILL_ROWS + 2, DEFAULT_PREFILL_ROWS, false),
        ] {
            let prompt: Vec<_> = (1..=127).cycle().take(len).collect();
            let mut reference = open(&dir, len + 2, sparse)?;
            let outputs = trunk_outputs(&mut reference, &prompt[..len - 1], rows)?;
            let expected_inputs: Vec<_> = outputs
                .iter()
                .zip(&prompt[1..])
                .map(|(h, &token)| (token, bits(h)))
                .collect();
            for (h, &token) in outputs.iter().zip(&prompt[1..]) {
                reference.mtp_step(MtpInput::Host(h), token, false, false)?;
            }
            drop(outputs);
            let expected = snapshot(&reference)?;
            let last = reference.verify(&prompt[len - 1..])?.remove(0);
            reference.accept(0)?;
            let after_last = snapshot(&reference)?;
            let draft = reference.mtp_step(
                MtpInput::Host(&last.residual),
                last.argmax as usize,
                true,
                true,
            )?;
            let after_draft = snapshot(&reference)?;
            drop(reference);

            let mut full_chunks = Vec::new();
            let modes: &[bool] = if sparse { &[false, true] } else { &[true] };
            for &state_only in modes {
                let (mut session, chunks) =
                    seed_prompt(&dir, &prompt, rows, sparse, state_only, &expected_inputs)?;
                if !state_only {
                    full_chunks = chunks;
                } else if sparse {
                    assert_seed_chunks(&chunks, &full_chunks, len, rows);
                }
                assert!(
                    snapshot(&session)? == expected,
                    "seed state, n={len}, rows={rows}, state_only={state_only}"
                );
                let got_last = session.verify(&prompt[len - 1..])?.remove(0);
                session.accept(0)?;
                assert_eq!(got_last.argmax, last.argmax);
                assert_eq!(bits(&got_last.residual), bits(&last.residual));
                assert!(snapshot(&session)? == after_last, "last prompt state");
                let got_draft = session.mtp_step(
                    MtpInput::Host(&got_last.residual),
                    got_last.argmax as usize,
                    true,
                    true,
                )?;
                assert_draft(&got_draft, &draft);
                assert_eq!(got_draft.qsa.is_some(), sparse, "MTP continuation regime");
                assert!(snapshot(&session)? == after_draft, "first draft state");
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_mtp_seed_chunk_failures_preserve_or_invalidate_state() -> Result<()> {
    let dir = weights_dir()?;
    let mut session = open(&dir, 4, false)?;
    let width = session.hc_width();
    let residuals = zeros(&session.executor, 2 * width);
    write_f32_buffer(&residuals, &vec![0.25; 2 * width])?;
    session.mtp_seed_chunk(&residuals, &[1])?;
    let before = snapshot(&session)?;

    // Fail after earlier rows were encoded: none may reach the GPU, and host
    // KV lengths must roll back without restoring stale raw-key snapshots.
    let invalid_token = session.ckpt.config.vocab;
    for tokens in [&[2, invalid_token][..], &[2, 3, 4][..]] {
        assert!(session.mtp_seed_chunk(&residuals, tokens).is_err());
        assert_eq!(session.mtp_rows(), Some(1));
        assert!(!session.poisoned);
        assert!(snapshot(&session)? == before, "unsubmitted seed state");
    }

    session.fail_mtp_rebuild_completion = true;
    let error = session
        .mtp_seed_chunk(&residuals, &[2, 3])
        .expect_err("invariant: injected seed completion failure");
    assert!(error.to_string().contains("injected"));
    assert!(session.poisoned);
    assert!(!session.fail_mtp_rebuild_completion);
    assert!(session.mtp_seed_chunk(&residuals, &[1]).is_err());
    session.reset()?;
    session.prefill_mtp_with_rows(&[1, 2], 2, None)?;
    assert_eq!(session.position(), 1);
    assert_eq!(session.mtp_rows(), Some(1));
    Ok(())
}
