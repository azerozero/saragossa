//! MTP prefill oracles. Real sessions are opened sequentially so the
//! reference cannot hide missing writes through reused KV or indexer storage.

use super::super::{zeros, MtpInput, MtpOutput, MtpWork, StateDigest, VerifyRow};
use super::{Brick, FlashNextSession, LayerState, DEFAULT_FAST_PREFILL_ROWS, DEFAULT_PREFILL_ROWS};
use crate::decode_resident::flash_next::speculative::{generate_speculative, SpecOptions};
use crate::metal_backend::observer::StageEncoder;
use crate::metal_backend::{
    read_f32_buffer, read_f32_buffer_at, read_u32_buffer, write_f32_buffer, write_u32_buffer,
    write_u8_buffer,
};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::{
    with_qwen4_mtp_seed_batched, with_qwen4_mtp_seed_state_only, with_qwen4_prefill_fast,
};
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

/// Synthetic u8 gs64 table with exactly representable bf16 metadata. Check
/// reordered and repeated IDs and every stream, including the last row.
#[cfg(target_arch = "aarch64")]
#[test]
fn qwen4_mtp_seed_gather_and_broadcast_bitwise() -> Result<()> {
    use crate::decode_resident::flash_next::hc::{encode_mtp_add_streams, HcDims};
    use crate::decode_resident::flash_next::kernels::FlashNextKernels;
    use crate::metal_backend::{commit_and_wait, post_dispatch_barrier, MetalExecutor};
    use crate::{AffineQuantizedTensor, EmbeddingWeight, Tensor};

    let executor = MetalExecutor::new()?;
    let kernels = FlashNextKernels::new(executor.device())?;
    let queue = executor.device().new_command_queue();
    let dims = HcDims {
        hidden: 128,
        hc: 4,
        lowrank: 64,
        eps: 1.0e-6,
    };
    let vocab = 19;
    let n = vocab * dims.hidden / 4;
    let table = AffineQuantizedTensor::new(
        &[vocab, dims.hidden / 4],
        (0..n)
            .map(|i| (i as u32).wrapping_mul(0x9e37_79b9))
            .collect(),
        Tensor::from_vec(
            vec![vocab, 2],
            (1..=2 * vocab).map(|i| i as f32 / 4096.0).collect(),
        )?,
        Tensor::from_vec(vec![vocab, 2], vec![-0.625; 2 * vocab])?,
        64,
        8,
    )?;
    let cpu = table.dequantize()?;
    let gpu =
        executor.resolve_embedding_weight_buffers(&EmbeddingWeight::AffineQuantized(table))?;
    for rows in [1, 2, 16, 32, 65, 66] {
        let ids: Vec<_> = (0..rows).map(|i| ((i * 13 + 7) % vocab) as u32).collect();
        let indices = zeros(&executor, rows);
        write_u32_buffer(&indices, &ids)?;
        let embeddings = zeros(&executor, rows * dims.hidden);
        let width = dims.width();
        let values: Vec<_> = (0..rows * width).map(|i| (i % 71) as f32 / 32.0).collect();
        let streams = zeros(&executor, values.len());
        write_f32_buffer(&streams, &values)?;
        let output = zeros(&executor, values.len());
        let cb = queue.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();
        executor.encode_embeddings_from_indices_scaled(
            encoder,
            &gpu,
            &indices,
            &embeddings,
            dims.hidden,
            rows,
            1.0,
            false,
        )?;
        post_dispatch_barrier(encoder);
        encode_mtp_add_streams(
            &kernels,
            encoder,
            dims,
            rows,
            &streams,
            &embeddings,
            &output,
        )?;
        encoder.end_encoding();
        commit_and_wait(cb)?;
        let got = read_u32_buffer(&output, values.len())?;
        let gathered = read_u32_buffer(&embeddings, rows * dims.hidden)?;
        for (r, &id) in ids.iter().enumerate() {
            let first = id as usize * dims.hidden;
            let e = &cpu.data()[first..first + dims.hidden];
            assert_bits_equal(
                &gathered[r * dims.hidden..(r + 1) * dims.hidden],
                &bits(e),
                "gather",
            );
            for i in 0..width {
                let want = values[r * width + i] + e[i % dims.hidden];
                assert_eq!(
                    got[r * width + i],
                    want.to_bits(),
                    "broadcast row {r}, word {i}"
                );
            }
        }
    }
    Ok(())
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
    with_qwen4_prefill_fast(false, || {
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
        let (guarded, _) = session.guarded_prefill_rows(rows, tokens.len(), |_| retained)?;
        assert_eq!(
            guarded, rows,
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
            let step = session.step_with(chunk[0], false, true, false, false, &mut ())?;
            outputs.push(
                step.layers
                    .and_then(|mut layers| layers.pop())
                    .ok_or_else(|| InferError::Metal("trunk layer capture missing".into()))?,
            );
        } else {
            let mut context = session.ple_state.context.clone();
            session.stage_chunk::<crate::metal_backend::observer::Active>(
                &buffers,
                0,
                chunk,
                &mut context,
                None,
            )?;
            let cur = session.prefill_chunk(&buffers, 0, chunk, &mut context, None, &mut ())?;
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
    let batched = crate::runtime_flags::qwen4_mtp_seed_batched();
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
        assert_eq!(s.mtp_seed_batched_rows, if batched { reduced } else { 0 });
        assert_eq!(s.mtp_rows(), Some(seen));
        if sparse {
            chunks.push(mtp_snapshot(s)?);
        }
        Ok(())
    };
    session.prefill_mtp_with_rows(prompt, rows, Some(&mut observe))?;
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
    with_qwen4_prefill_fast(true, || {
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
            let modes: &[(bool, bool)] = if sparse {
                &[(false, true), (true, false), (true, true)]
            } else {
                &[(true, true)]
            };
            for &(state_only, batched) in modes {
                let (mut session, chunks) = with_qwen4_mtp_seed_state_only(state_only, || {
                    with_qwen4_mtp_seed_batched(batched, || {
                        seed_prompt(&dir, &prompt, rows, sparse, state_only, &expected_inputs)
                    })
                })?;
                if !state_only {
                    full_chunks = chunks;
                } else if sparse {
                    assert_seed_chunks(&chunks, &full_chunks, len, rows);
                }
                assert!(
                    snapshot(&session)? == expected,
                    "seed state, n={len}, rows={rows}, state_only={state_only}, batched={batched}"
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
    for batched in [false, true] {
        with_seed_mode(batched, seed_chunk_failures)?;
    }
    Ok(())
}

fn with_seed_mode<T>(batched: bool, run: impl FnOnce() -> T) -> T {
    with_qwen4_prefill_fast(true, || {
        with_qwen4_mtp_seed_state_only(true, || with_qwen4_mtp_seed_batched(batched, run))
    })
}

/// Run each arm in a separate session. Include both prompt lengths and
/// pair counts at the FAST boundary: the final prompt token is verified
/// separately, so a 2049-token prompt has exactly one 2048-pair seed.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_mtp_seed_batched_matches_per_row_at_chunk_boundaries() -> Result<()> {
    let dir = weights_dir()?;
    let rows = DEFAULT_FAST_PREFILL_ROWS;
    let lengths = [16, 17, 32, 33, 65, 66, 67, 2048, 2049, 2050, 2052, 2053];
    let run = |batched| -> Result<Vec<_>> {
        let mut session = open(&dir, 2055, false)?;
        assert_eq!(session.weights.embedding.is_some(), batched);
        let mut results = Vec::new();
        for len in lengths {
            session.reset()?;
            let vocab = session.ckpt.config.vocab;
            let prompt: Vec<_> = (0..len).map(|i| (i * 197 + 31) % vocab).collect();
            let mut chunks = Vec::new();
            session.prefill_mtp_with_rows(
                &prompt,
                rows,
                Some(&mut |s, _, _| {
                    chunks.push(mtp_snapshot(s)?);
                    Ok(())
                }),
            )?;
            assert_eq!(session.guarded_chunk_rows, rows.min(len - 1));
            let reduced = len - 1 - (len - 1).div_ceil(rows);
            assert_eq!(session.mtp_seed_state_rows, reduced);
            assert_eq!(
                session.mtp_seed_batched_rows,
                if batched { reduced } else { 0 }
            );
            let last = session.verify(&prompt[len - 1..])?.remove(0);
            session.accept(0)?;
            let draft = session.mtp_step(
                MtpInput::Host(&last.residual),
                last.argmax as usize,
                true,
                true,
            )?;
            results.push((chunks, draft));
        }
        Ok(results)
    };
    let reference = with_seed_mode(false, || run(false))?;
    let candidate = with_seed_mode(true, || run(true))?;
    for ((len, (got, draft)), (want, expected)) in lengths.into_iter().zip(candidate).zip(reference)
    {
        assert_seed_chunks(&got, &want, len, rows);
        assert_draft(&draft, &expected);
    }
    Ok(())
}

/// Split the batch at the scratch reuse boundary to inspect both FC
/// products. Compare every reduced row to the scalar seed before scratch
/// is overwritten, including keys that would disappear from the raw ring.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_mtp_seed_batched_projections_match_per_row_bitwise() -> Result<()> {
    with_seed_mode(true, || {
        let mut session = open(&weights_dir()?, 67, true)?;
        for rows in [16, 32, 65, 66] {
            check_seed_projections(&mut session, rows)?;
        }
        Ok(())
    })
}

fn check_seed_projections(session: &mut FlashNextSession, rows: usize) -> Result<()> {
    session.reset()?;
    let dims = session.hc_dims;
    let width = dims.width();
    let kv = session.qsa_dims.kv_heads * session.qsa_dims.head_dim;
    let buffers = session.row_buffers(rows);
    let [residuals, input] = &buffers.h;
    let h: Vec<_> = (0..rows * width)
        .map(|i| ((i * 137 % 8191) as f32 - 4095.0) / 1024.0)
        .collect();
    write_f32_buffer(residuals, &h)?;
    let vocab = session.ckpt.config.vocab;
    let ids: Vec<_> = (0..rows)
        .map(|i| (vocab - 1 - (i * 271 % vocab)) as u32)
        .collect();
    let indices = zeros(&session.executor, rows);
    write_u32_buffer(&indices, &ids)?;
    let embeddings = zeros(&session.executor, rows * dims.hidden);
    session.submit_mtp_history(0, &mut (), |s, encoders| {
        let encoder = encoders.at(Brick::Hc)?.raw();
        s.gather_seed_embeddings(encoder, &indices, &embeddings, rows)?;
        s.encode_seed_fc(encoder, &buffers, residuals, &embeddings, input, rows)
    })?;
    let fh = read_u32_buffer(&buffers.hc.up, rows * width)?;
    session.submit_mtp_history(0, &mut (), |s, encoders| {
        s.encode_seed_mixer(encoders.at(Brick::Hc)?.raw(), &buffers, input, rows)
    })?;
    let history = session.mtp_state_digest()?;
    session.reset()?;
    for (r, &token) in ids.iter().enumerate() {
        let token = token as usize;
        let e = session.ckpt.affine_rows(
            &Qwen4ExpCheckpoint::trunk("embed_tokens"),
            None,
            token..token + 1,
        )?;
        let m = session.mtp.as_ref().expect("invariant: MTP session");
        write_f32_buffer(&m.embed, e.data())?;
        write_f32_buffer(&m.h[0], &h[r * width..(r + 1) * width])?;
        session.submit_mtp_history(r, &mut (), |s, encoders| {
            s.encode_mtp(encoders, r, MtpWork::SeedState)
        })?;
        let m = session.mtp.as_ref().expect("invariant: MTP session");
        assert_bits_equal(
            &fh[r * width..(r + 1) * width],
            &read_u32_buffer(&m.fh, width)?,
            &format!("fc_hidden row {r}/{rows}"),
        );
        for (name, batch, scalar, cols) in [
            ("embedding", &embeddings, &m.embed, dims.hidden),
            ("fc_embedding", &buffers.branch, &m.fe, dims.hidden),
            ("stream sum", input, &m.h[1], width),
            (
                "HC down/SiLU",
                &buffers.hc.low,
                &session.hc_scratch.low,
                dims.lowrank,
            ),
            ("HC up", &buffers.hc.up, &session.hc_scratch.up, width),
            ("HC mix", &buffers.x, &session.x, dims.hidden),
            ("K", &buffers.qsa[1], &session.qsa_scratch.k_raw, kv),
            ("V", &buffers.qsa[2], &session.qsa_scratch.v, kv),
            (
                "index key",
                &buffers.qsa[3],
                &session.indexer_scratch.qk,
                session.indexer_dims.head_dim,
            ),
        ] {
            assert_bits_equal(
                &bits(&read_f32_buffer_at(batch, r * cols, cols)?),
                &read_u32_buffer(scalar, cols)?,
                &format!("{name} row {r}/{rows}"),
            );
        }
    }
    assert_bits_equal(&history, &session.mtp_state_digest()?, "seed history");
    Ok(())
}

fn seed_chunk_failures() -> Result<()> {
    let dir = weights_dir()?;
    let mut session = open(&dir, 4, false)?;
    let width = session.hc_width();
    let residuals = zeros(&session.executor, 2 * width);
    write_f32_buffer(&residuals, &vec![0.25; 2 * width])?;
    let buffers = session.row_buffers(2);
    let spare = Some((&buffers, &*buffers.h[1]));
    session.mtp_seed_chunk(&residuals, &[1], None, &mut ())?;
    let before = snapshot(&session)?;

    // The per-row path discovers these errors after encoding earlier rows.
    // The batch must reject them before gathering or reading the last row.
    let invalid_token = session.ckpt.config.vocab;
    for tokens in [&[2, invalid_token][..], &[2, 3, 4][..]] {
        assert!(session
            .mtp_seed_chunk(&residuals, tokens, spare, &mut ())
            .is_err());
        assert_eq!(session.mtp_rows(), Some(1));
        assert!(!session.poisoned);
        assert!(snapshot(&session)? == before, "unsubmitted seed state");
    }

    if crate::runtime_flags::qwen4_mtp_seed_batched() {
        // Fail after the batched KV append advanced the host length but
        // before encoding the final full row. No commands may be submitted.
        let error = session.submit_mtp_history(1, &mut (), |s, encoders| {
            s.encode_seed_mixer(encoders.at(Brick::Hc)?.raw(), &buffers, &residuals, 1)?;
            assert_eq!(s.mtp_rows(), Some(2));
            Err(InferError::Metal("injected final-row failure".into()))
        });
        assert!(error.is_err());
        assert_eq!(session.mtp_rows(), Some(1));
        assert!(!session.poisoned);
        assert!(snapshot(&session)? == before, "unsubmitted batch");
    }

    session.fail_mtp_rebuild_completion = true;
    let error = session
        .mtp_seed_chunk(&residuals, &[2, 3], spare, &mut ())
        .expect_err("invariant: injected seed completion failure");
    assert!(error.to_string().contains("injected"));
    assert!(session.poisoned);
    assert!(!session.fail_mtp_rebuild_completion);
    assert!(session
        .mtp_seed_chunk(&residuals, &[1], None, &mut ())
        .is_err());
    session.reset()?;
    session.prefill_mtp_with_rows(&[1, 2], 2, None)?;
    assert_eq!(session.position(), 1);
    assert_eq!(session.mtp_rows(), Some(1));
    Ok(())
}
