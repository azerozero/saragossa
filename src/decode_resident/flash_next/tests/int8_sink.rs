//! Byte identities of the two sink endpoints on the actual prefill state and
//! the following scored decode step. Test overrides never mutate process env.
use super::{diag_ids, DiagResult, FlashNextSession};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::qwen4_int8::{with_mode, with_sink_settings, PrefillInt8, SinkSettings};

/// Dispatch equality needs no copied model or KV buffers between sessions.
/// Teacher-forced tokens give both runs identical shapes/positions. Within
/// the int8 session, checkpoint/restore additionally gives the Off replay
/// identical incoming state, allowing byte equality of logits and final state.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS; GPU/CPU lock required"]
fn qwen4_int8_prefill_restores_decode_dispatch() -> DiagResult {
    prefill_restores_decode_dispatch(false)
}

#[test]
#[ignore = "real weights with MTP: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS; GPU/CPU lock required"]
fn qwen4_int8_prefill_restores_mtp_prefill_and_decode_dispatch() -> DiagResult {
    prefill_restores_decode_dispatch(true)
}

fn prefill_restores_decode_dispatch(mtp: bool) -> DiagResult {
    use super::super::session::MtpInput;
    use crate::metal_backend::capture_dispatch_trace;
    use crate::metal_backend::na_int8_prefill::{dense_enabled, moe_enabled};

    let dir = crate::runtime_flags::env_var("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let ids = diag_ids()?;
    if ids.len() < 35 {
        return Err("decode scope regression needs 32 prefill ids and three decode ids".into());
    }
    let decode = |session: &mut FlashNextSession,
                  residuals: &[Vec<f32>]|
     -> Result<Vec<Vec<u32>>, Box<dyn std::error::Error>> {
        let mut outputs = Vec::new();
        let mut previous = None;
        if mtp {
            assert_eq!(residuals.len(), 32, "missing actual trunk prefill rows");
            assert_eq!(session.mtp_rows(), Some(0));
            // Batched prefill is trunk-only. Seed the head token by token
            // with its actual (h_t, token_{t+1}) pairs after the int8 scope
            // has ended; MTP prefill rows do not go through that scope.
            for (h, &id) in residuals.iter().zip(&ids[1..32]) {
                assert!(
                    !dense_enabled() && !moe_enabled(),
                    "int8 scope reached MTP prefill"
                );
                session.mtp_step(MtpInput::Host(h), id, false, false)?;
            }
            assert_eq!(session.mtp_rows(), Some(31), "MTP prefill did not run");
            outputs.push(session.mtp_state_digest()?);
            previous = residuals.last().cloned();
        }
        for (step, &id) in ids[32..35].iter().enumerate() {
            assert!(
                !dense_enabled() && !moe_enabled(),
                "prefill scope leaked into decode"
            );
            if mtp {
                let h = previous.as_deref().ok_or("missing MTP input residual")?;
                let head = session.mtp_step(MtpInput::Host(h), id, true, true)?;
                assert_eq!(
                    session.mtp_rows(),
                    Some(32 + step),
                    "MTP decode did not run"
                );
                outputs.push(
                    head.logits
                        .ok_or("missing MTP logits")?
                        .into_iter()
                        .map(f32::to_bits)
                        .collect(),
                );
                outputs.push(
                    head.hidden
                        .ok_or("missing MTP hidden")?
                        .into_iter()
                        .map(f32::to_bits)
                        .collect(),
                );
            }
            let output = session.step(id, true, mtp)?;
            if mtp {
                previous = Some(
                    output
                        .layers
                        .ok_or("missing trunk layers")?
                        .pop()
                        .ok_or("missing trunk residual")?,
                );
            }
            outputs.push(
                output
                    .logits
                    .ok_or("missing logits")?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect(),
            );
        }
        Ok(outputs)
    };
    let mut baseline = None;
    for selected in [PrefillInt8::Off, PrefillInt8::AllExactG64DxKeep] {
        with_mode(selected, || -> DiagResult {
            let mut ckpt = Qwen4ExpCheckpoint::open(std::path::Path::new(&dir))?;
            if mtp {
                assert_eq!(
                    ckpt.config.mtp_layers, 1,
                    "checkpoint must have an MTP head"
                );
            } else {
                ckpt.config.mtp_layers = 0;
            }
            let mut session =
                FlashNextSession::open(ckpt, 35, Some(&crate::MemoryGuard::process()))?;
            let (prefill, prefill_trace) = capture_dispatch_trace(|| {
                if mtp {
                    session.prefill_residuals_for_test(&ids[..32], 32)
                } else {
                    session
                        .prefill_with_rows(&ids[..32], 32)
                        .map(|()| Vec::new())
                }
            });
            let residuals = prefill?;
            if selected != PrefillInt8::Off {
                assert!(
                    prefill_trace
                        .iter()
                        .any(|name| name.starts_with("gemm_nax_w8a8_exact_g64_")),
                    "no dense int8 prefill"
                );
                assert!(
                    prefill_trace
                        .iter()
                        .any(|name| name.starts_with("gemm_nax_w4a8_exact_g64_grouped")),
                    "no routed int8 prefill"
                );
            }
            let checkpoint = if selected == PrefillInt8::Off {
                None
            } else {
                Some((
                    session.state_digest()?,
                    mtp.then(|| session.mtp_state_digest()).transpose()?,
                    session.checkpoint(Some(&crate::MemoryGuard::process()))?,
                ))
            };
            // Keep the selected flag enabled across the actual decode calls:
            // only the prefill scope, not the environment mode, may disable int8.
            let (actual, trace) = capture_dispatch_trace(|| decode(&mut session, &residuals));
            let actual = actual?;
            assert!(!trace.is_empty(), "empty decode dispatch trace");
            assert!(trace.iter().all(|name| !name.contains("w4a8")
                && !name.contains("w8a8")
                && !name.contains("int8")));
            if let Some((before, mtp_before, checkpoint)) = checkpoint {
                let expected = baseline.as_ref().ok_or("missing flag-off dispatch trace")?;
                assert_eq!(
                    &trace, expected,
                    "decode dispatch changed after int8 prefill"
                );
                let after = session.state_digest()?;
                let mtp_after = mtp.then(|| session.mtp_state_digest()).transpose()?;
                session.restore(&checkpoint)?;
                assert_eq!(
                    session.state_digest()?,
                    before,
                    "checkpoint restore changed incoming state"
                );
                assert_eq!(
                    mtp.then(|| session.mtp_state_digest()).transpose()?,
                    mtp_before,
                    "checkpoint restore changed incoming MTP state"
                );
                let (off, off_trace) = with_mode(PrefillInt8::Off, || {
                    capture_dispatch_trace(|| decode(&mut session, &residuals))
                });
                assert_eq!(
                    trace, off_trace,
                    "same-state decode dispatch changed with Off"
                );
                assert_eq!(actual, off?, "same-state decode logits changed with Off");
                assert_eq!(
                    session.state_digest()?,
                    after,
                    "same-state decode state changed with Off"
                );
                assert_eq!(
                    mtp.then(|| session.mtp_state_digest()).transpose()?,
                    mtp_after,
                    "same-state MTP prefill/decode state changed with Off"
                );
            } else {
                baseline = Some(trace);
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn compare_endpoint(settings: SinkSettings, reference: PrefillInt8) -> DiagResult {
    let dir = crate::runtime_flags::env_var("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let mut ids = diag_ids()?;
    ids.truncate(70);
    if ids.len() < 4 {
        return Err("sink identity needs at least four real prompt ids".into());
    }
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    // Include a short chunk, a chunk boundary, and a nonzero starting position
    // even for the short court prompt. Longer prompts also reach the NA GEMM.
    let rows = if prefix.len() >= 34 {
        32
    } else {
        prefix.len().div_ceil(2)
    };
    type Bits = std::result::Result<(Vec<u32>, Vec<u32>), Box<dyn std::error::Error>>;
    let execute = |selected| -> Bits {
        with_mode(selected, || {
            with_sink_settings(settings, || {
                let mut ckpt = Qwen4ExpCheckpoint::open(std::path::Path::new(&dir))?;
                ckpt.config.mtp_layers = 0;
                let mut session =
                    FlashNextSession::open(ckpt, ids.len(), Some(&crate::MemoryGuard::process()))?;
                // Separate invocations exercise absolute positions, not chunk-local
                // offsets, and the per-prefill diagnostic reset.
                session.prefill_with_rows(&prefix[..2], rows)?;
                session.prefill_with_rows(&prefix[2..], rows)?;
                let state = session.state_digest()?.bits;
                let logits = session
                    .step(last, true, false)?
                    .logits
                    .ok_or("missing logits")?;
                Ok((state, logits.into_iter().map(f32::to_bits).collect()))
            })
        })
    };
    let expected = execute(reference)?;
    assert_eq!(
        execute(PrefillInt8::AllExactG64DxKeepSink)?,
        expected,
        "sink endpoint differs from {reference:?}"
    );
    Ok(())
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS; GPU/CPU lock required"]
fn qwen4_int8_sink_disabled_byte_equal_keep() -> DiagResult {
    compare_endpoint(SinkSettings::default(), PrefillInt8::AllExactG64DxKeep)
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS; GPU/CPU lock required"]
fn qwen4_int8_sink_all_rows_byte_equal_off() -> DiagResult {
    compare_endpoint(
        SinkSettings {
            n0: usize::MAX,
            theta: f32::INFINITY,
        },
        PrefillInt8::Off,
    )
}

/// Every row with a nonzero input is selected by the ratio test (absmax/rms >= 1),
/// so the per-row mask and select path, not the whole-chunk bypass, must give
/// back the flag-off bytes for dense and routed GEMMs.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR, SARAGOSSA_QWEN4_DIAG_IDS; GPU/CPU lock required"]
fn qwen4_int8_sink_all_ratio_rows_byte_equal_off() -> DiagResult {
    compare_endpoint(
        SinkSettings {
            n0: 0,
            theta: f32::MIN_POSITIVE,
        },
        PrefillInt8::Off,
    )
}

/// Run in a fresh test process with
/// SARAGOSSA_RUST_MOE_VERIFY_SHARED_FUSED_MAX_ROWS=64,
/// SARAGOSSA_RUST_FUSED_SHARED_GATE_UP_U8=1,
/// SARAGOSSA_RUST_FUSED_SHARED_GATE_UP=1,
/// SARAGOSSA_RUST_MOE_VERIFY_TAIL=2 and SARAGOSSA_QWEN4_PREFILL_COOP=0.
/// These dispatch flags are frozen by OnceLock; setting them after startup
/// cannot make this regression exercise the fused flag-off shared expert.
#[test]
#[ignore = "real weights and prompt ids; fused shared env flags above; GPU/CPU lock required"]
fn qwen4_int8_sink_all_ratio_rows_fused_shared_byte_equal_off() -> DiagResult {
    assert!(
        diag_ids()?.len() >= 35,
        "regression needs a full 32-row chunk"
    );
    assert!(crate::runtime_flags::moe_verify_shared_fused_max_rows() >= 32);
    assert_eq!(crate::runtime_flags::moe_verify_tail_level(), 2);
    assert!(!crate::runtime_flags::qwen4_int8::prefill_coop_enabled());
    for flag in [
        "SARAGOSSA_RUST_FUSED_SHARED_GATE_UP_U8",
        "SARAGOSSA_RUST_FUSED_SHARED_GATE_UP",
    ] {
        assert_eq!(crate::runtime_flags::env_var(flag).as_deref(), Some("1"));
    }
    compare_endpoint(
        SinkSettings {
            n0: 0,
            theta: f32::MIN_POSITIVE,
        },
        PrefillInt8::Off,
    )
}
