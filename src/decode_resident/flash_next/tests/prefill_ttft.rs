//! Warm AR and depth-one MTP with a cold prefix on each request.

use super::super::{
    qsa_rows,
    session::FlashNextSession,
    speculative::{generate_speculative_streaming, SpecOptions},
};
use super::abba::{run, Observation};
use super::{diag_ids, prefill_diag_session, DiagResult};
use crate::metal_backend::{capture_dispatch_paths, moe_seg_calls};
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags;
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

/// One observation per process. Warm the actual prompt and session, then
/// time through the first token without allocating oracle readback buffers.
///
/// With tracing enabled, use TTFT for attribution only. Never compare
/// traced TTFT with untraced TTFT.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_warm_prefill_ttft() -> DiagResult {
    warm_prefill(false, false)
}

/// Compare state and logit bits across revisions with the same partition.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_warm_prefill_digest() -> DiagResult {
    warm_prefill(true, false)
}

/// Same cold request policy, timed to the first callback including MTP seeding.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qwen4_warm_mtp_ttft() -> DiagResult {
    warm_prefill(false, true)
}

pub(in crate::decode_resident::flash_next) fn mtp_first(
    session: &mut FlashNextSession,
    ids: &[usize],
) -> crate::Result<(Duration, u32)> {
    let mut observation = None;
    let started = Instant::now();
    generate_speculative_streaming(
        session,
        ids,
        1,
        1,
        &[],
        &SpecOptions::default(),
        |token, reused| {
            observation = Some((started.elapsed(), token as u32));
            assert_eq!(reused, 0);
            true
        },
    )?;
    observation.ok_or_else(|| crate::InferError::Metal("missing first callback".into()))
}

fn warm_prefill(oracle: bool, mtp: bool) -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing SARAGOSSA_QWEN4EXP_DIR")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let mut session = if mtp {
        FlashNextSession::open(
            Qwen4ExpCheckpoint::open(&dir)?,
            ids.len() + 1,
            Some(crate::memory_guard::process_memory_guard()),
        )?
    } else {
        prefill_diag_session(&dir, ids.len())?
    };
    assert!(session.profiler_mut().is_none());
    assert!(!runtime_flags::decode_profile_enabled());
    assert!(!runtime_flags::qwen4_prefill_profile());
    let setting = runtime_flags::env_var("SARAGOSSA_QWEN4_PREFILL_ROWS")
        .ok_or("set SARAGOSSA_QWEN4_PREFILL_ROWS for both arms")?;
    let expected = setting.parse::<usize>()?.min(prefix.len()).max(1);
    if !oracle {
        let endpoint = if mtp { "mtp1" } else { "ar" };
        let campaign = std::env::var_os("XTASK_PLAN").is_some();
        let layers = session.deltanet_and_moe().linear.len();
        return run(&ids, endpoint, 0, false, |slot| {
            let before = moe_seg_calls();
            qsa_rows::take_onepass_rows();
            let mut request = || -> crate::Result<_> {
                if mtp {
                    let (ttft, first) = mtp_first(&mut session, &ids)?;
                    return Ok((ttft, None, first));
                }
                // An active sink selects measured submits, reroutes reset blits
                // and adds per-phase clock reads inside TTFT. This trace is for
                // attribution only and cannot be compared with untraced TTFT.
                let capture = if slot.warm {
                    None
                } else {
                    crate::chrome_trace::warm::Request::start(
                        session.trace,
                        prefix.len().div_ceil(expected),
                        session.draft_target().config.layer_kinds.len(),
                    )
                };
                let started = Instant::now();
                let mut phase = crate::chrome_trace::warm::Phase::new("probe", "begin prompt");
                session.begin_prompt(false)?;
                phase.next("prefill");
                session.prefill(prefix)?;
                let prefill = started.elapsed();
                phase.next("step");
                let step = session.step(last, false, false)?;
                let ttft = started.elapsed();
                drop(phase);
                if let Some(capture) = capture {
                    capture.finish(started, prefill, ttft);
                }
                Ok((ttft, Some(prefill), step.argmax))
            };
            // Capture dispatch paths only on the discarded request.
            let mut dn = [0; 2];
            let mut ba_nax = None;
            let (ttft, prefill, first) = if slot.warm && (campaign || !mtp) {
                let mut result = None;
                let paths = capture_dispatch_paths(|| {
                    result = Some(request()?);
                    Ok(())
                })?;
                ba_nax = Some(super::dn_measure::check_ba_nax(
                    &paths,
                    runtime_flags::qwen4_dn_ba_nax_requested(),
                    layers,
                    prefix,
                    expected,
                ));
                for (i, name) in ["dn_pipelined ", "dn_prework "].iter().enumerate() {
                    dn[i] = paths.iter().filter(|path| path.starts_with(name)).count();
                    if campaign {
                        let eligible = prefix.chunks(expected).filter(|c| c.len() >= 2 + i).count();
                        let requested = runtime_flags::qwen4_dn_requested()[i];
                        assert_eq!(
                            dn[i],
                            if requested { layers * eligible } else { 0 },
                            "{name}"
                        );
                        assert!(!requested || dn[i] > 0, "no eligible {name} dispatch");
                    }
                }
                result.ok_or("missing warmup")?
            } else {
                request()?
            };
            let rows = session.guarded_chunk_rows.max(1);
            let seg = moe_seg_calls() - before;
            let onepass = qsa_rows::take_onepass_rows();
            assert_eq!(rows, expected, "guard changed partition");
            if campaign {
                assert_eq!(
                    seg > 0,
                    runtime_flags::qwen4_moe_seg_requested(),
                    "MoE path"
                );
                assert_eq!(
                    onepass > 0,
                    runtime_flags::qwen4_qsa_onepass_requested(),
                    "QSA path"
                );
            }
            if let Some(prefix_time) = prefill.filter(|_| !slot.warm) {
                println!(
                    "warm_prefill n={} rows={rows} first={first} prefill_s={:.9} ttft_s={:.9}",
                    ids.len(),
                    prefix_time.as_secs_f64(),
                    ttft.as_secs_f64()
                );
            }
            Ok(Observation {
                elapsed: ttft,
                prefill,
                first,
                rows,
                reused: session.reused_prefix_tokens,
                dispatch: serde_json::json!({"seg_calls": seg, "onepass_rows": onepass,
                    "warm_dn": slot.warm.then_some(dn), "warm_dn_ba_nax": ba_nax,
                    "chunks": prefix.len().div_ceil(rows),
                    "tail": prefix.len() % rows, "variant": format!("{:?}", runtime_flags::qwen4_moe_seg_variant())}),
            })
        });
    }
    let mut first = None;
    for warm in [false, true] {
        session.begin_prompt(false)?;
        session.prefill(prefix)?;
        let digest = if warm {
            let state = session.state_digest()?;
            let mut hash = Sha256::new();
            hash.update(bytemuck::cast_slice::<u32, u8>(&state.bits));
            hash.update(format!("{:?}", state.context));
            Some(hash)
        } else {
            None
        };
        let step = session.step(last, digest.is_some(), false)?;
        assert_eq!(session.reused_prefix_tokens, 0);
        // NOTE: Replay (0 or 1) bypasses the guard and consumes one token at a time.
        let rows = session.guarded_chunk_rows.max(1);
        assert_eq!(rows, expected, "guard changed the requested partition");
        assert_eq!(
            *first.get_or_insert((rows, step.argmax)),
            (rows, step.argmax)
        );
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
