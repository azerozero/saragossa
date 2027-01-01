//! Keep the two owners disjoint. Never advance an SSM twice in a submission.

use super::{
    capture, flags, inputs, witness, words, FlashNextSession, Qwen4ExpCheckpoint, Result,
    TARGET_TAPS,
};
use crate::metal_backend::ops::shadow::{self, Capture};
use crate::qwen_loader::qwen4_exp::{Qwen4ExpConfig, Qwen4ExpLayerKind};
use sha2::{Digest, Sha256};
use std::path::Path;

pub(super) fn check_trunk<T>(
    trace: &Capture<T>,
    config: &Qwen4ExpConfig,
    chunks: &[usize],
    real: bool,
) {
    let ops = flags::qwen4_ops();
    let fast = flags::qwen4_prefill_fast();
    let linear = usize::from(ops.linear);
    let scan = usize::from(ops.scan);
    if !ops.linear && !ops.scan {
        assert!(trace.visited.is_empty());
    }
    for &(site, layer, rows) in &trace.rows {
        assert!(
            layer < config.layer_kinds.len() && chunks.contains(&rows),
            "{site} layer={layer} rows={rows}"
        );
        assert!(
            if matches!(site, "delta_sequence" | "delta_pipelined") {
                ops.scan
            } else {
                ops.linear
            },
            "{site}"
        );
    }
    for (layer, kind) in config.layer_kinds.iter().enumerate() {
        for &rows in chunks {
            let count = |site| {
                trace
                    .rows
                    .iter()
                    .filter(|&&(s, l, r)| s == site && l == layer && r == rows)
                    .count()
            };
            let batches = chunks.iter().filter(|&&n| n == rows).count();
            let qsa = usize::from(*kind == Qwen4ExpLayerKind::Full);
            let dn = 1 - qsa;
            let ple = usize::from(fast && layer == config.ple_layer);
            let products = linear * batches;
            assert_eq!(count("qsa_group"), products * qsa);
            assert_eq!(count("qsa_output"), products * qsa);
            assert_eq!(count("ple_group"), products * ple);
            assert_eq!(count("resident_group"), products * (qsa + ple));
            assert_eq!(count("hc_down"), 2 * products);
            assert_eq!(count("hc_up"), 2 * products);
            let injection = fast && config.hc_lowrank >= config.hc_count;
            assert_eq!(count("hc_inject"), 2 * products * usize::from(injection));
            // DeltaNet can pack the inputs, but always has in and out products.
            assert!(count("delta_projection") >= 2 * products * dn);
            assert_eq!(
                count("delta_pipelined") + count("delta_sequence"),
                scan * batches * dn
            );
            if real {
                assert_eq!(
                    count("delta_pipelined"),
                    scan * batches * dn * usize::from(flags::qwen4_dn_requested()[0])
                );
            }
        }
    }
}

type Phase = Capture<Vec<String>>;

fn phase(
    session: &mut FlashNextSession,
    real: bool,
    rows: &[usize],
    run: impl FnOnce(&mut FlashNextSession) -> Result<()>,
) -> Result<Phase> {
    let trace = shadow::capture(|| capture(|| run(session)).map(|(_, paths)| paths))?;
    check_trunk(&trace, &session.draft_target().config, rows, real);
    assert!(!trace.words.is_empty());
    Ok(trace)
}

fn continuation(session: &mut FlashNextSession, hash: &mut Sha256) -> Result<()> {
    let trace = shadow::capture(|| witness(session, &[]))?;
    assert!(trace.visited.is_empty(), "plan entered continuation");
    hash.update(trace.output);
    Ok(())
}

fn arm(dir: &Path, real: bool, ops: flags::Qwen4Ops) -> Result<([u8; 32], Vec<Phase>)> {
    let run = || {
        let checkpoint = Qwen4ExpCheckpoint::open(dir)?;
        if real {
            assert_eq!(checkpoint.config.layer_kinds.len(), 40);
            assert_eq!(checkpoint.native_layers, 40);
        }
        let guard = crate::MemoryGuard::process();
        let mut session = FlashNextSession::open(checkpoint, 70, Some(&guard))?;
        let mut hash = Sha256::new();
        let mut phases = vec![phase(&mut session, real, &[32, 3], |s| {
            s.prefill_with_rows(&inputs(35), 32)
        })?];
        assert_eq!(session.guarded_chunk_rows, 32);
        continuation(&mut session, &mut hash)?;
        session.reset()?;
        let singleton = shadow::capture(|| session.prefill_with_rows(&[17], 1))?;
        assert!(singleton.visited.is_empty());
        if real {
            session.reset()?;
            phases.push(phase(&mut session, real, &[33], |s| {
                s.prefill_mtp(&inputs(34))
            })?);
            assert_eq!(session.guarded_chunk_rows, 33);
            assert_eq!(session.mtp_rows(), Some(33));
            words(&mut hash, &session.mtp_state_digest()?);
            continuation(&mut session, &mut hash)?;
        }
        session.reset()?;
        session.enable_dflash_taps(if real { &TARGET_TAPS } else { &[0, 1] })?;
        phases.push(phase(&mut session, real, &[33], |s| {
            let taps = s.prefill_dflash_taps(&inputs(33))?;
            assert_eq!(taps.data().len(), 33 * s.dflash_tap_width()?);
            words(&mut hash, bytemuck::cast_slice(taps.data()));
            Ok(())
        })?);
        assert_eq!(session.guarded_chunk_rows, 33);
        let base = session.checkpoint(Some(&guard))?;
        session.verify_batched = Some(true);
        let tokens = inputs(8);
        for rows in 1..=8 {
            for keep in 0..rows {
                session.restore(&base)?;
                let verification = shadow::capture(|| session.verify(&tokens[..rows]))?;
                verification.assert_verification(true, rows);
                assert_eq!(verification.output.len(), rows);
                for row in verification.output {
                    let taps = row.dflash_taps.expect("invariant: enabled verify taps");
                    words(&mut hash, bytemuck::cast_slice(taps.data()));
                    words(&mut hash, bytemuck::cast_slice(&row.residual));
                    words(&mut hash, &[row.argmax]);
                }
                for (_, data) in verification.words {
                    words(&mut hash, &data);
                }
                session.accept(keep)?;
                assert_eq!(session.position(), 34 + keep);
                continuation(&mut session, &mut hash)?;
            }
        }
        Ok((hash.finalize().into(), phases))
    };
    if flags::qwen4_ops() == ops {
        run()
    } else {
        flags::with_qwen4_ops(ops, run)
    }
}

pub(super) fn compare(dir: &Path, real: bool, candidate: flags::Qwen4Ops) -> Result<()> {
    assert!(
        !crate::KernelProfile::for_legacy_executor().qmv_u8_dot4,
        "dot4 disables batched verification"
    );
    // OPS_LINEAR needs the separate HC up tensor. Match its snapshots and
    // dispatches in the reference, leaving scan-only comparisons unchanged.
    let reference = || arm(dir, real, flags::Qwen4Ops::default());
    let (a, old) = if candidate.linear {
        flags::with_qwen4_hc_up_mix(false, reference)?
    } else {
        reference()?
    };
    let (b, new) = arm(dir, real, candidate)?;
    assert_eq!(old.len(), new.len());
    let mut snapshots = 0;
    for (before, after) in old.iter().zip(&new) {
        assert_eq!(before.words.len(), after.words.len());
        for ((name, a), (other, b)) in before.words.iter().zip(&after.words) {
            assert_eq!(name, other);
            assert_eq!(a.len(), b.len(), "{name}");
            if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                assert_eq!(a[i], b[i], "{name} at word {i}");
            }
            snapshots += 1;
        }
        assert!(before.output == after.output, "dispatch trace changed");
    }
    assert_eq!(a, b, "prefill, taps, rollback or continuation");
    eprintln!("ops6-shadow-ok {candidate:?} snapshots={snapshots}");
    Ok(())
}
