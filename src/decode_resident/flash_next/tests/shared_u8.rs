//! Check the resident dispatch and rollback against the same prompt checkpoint.

use super::{diag_ids, DiagResult, FlashNextSession};
use crate::metal_backend::capture_dispatch_paths;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::metal_flags::with_moe_shared_u8;
use crate::Result;

struct Step {
    id: u32,
    logits: Vec<u32>,
    routes: Vec<Vec<u32>>,
}

fn step(session: &mut FlashNextSession, token: usize) -> Result<Step> {
    let output = session.step(token, true, true)?;
    Ok(Step {
        id: output.argmax,
        logits: output
            .logits
            .expect("invariant: requested logits")
            .into_iter()
            .map(f32::to_bits)
            .collect(),
        routes: output.routing.expect("invariant: requested layer captures"),
    })
}

#[test]
#[ignore = "real weights, SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn shared_u8_resident_bitwise() -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing Qwen4 checkpoint")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let guard = crate::MemoryGuard::process();
    let ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    let layers = ckpt.config.layer_kinds.len();
    let mut session = with_moe_shared_u8(true, || {
        FlashNextSession::open(ckpt, ids.len() + 132, Some(&guard))
    })?;
    session.verify_batched = Some(true);
    with_moe_shared_u8(false, || session.prefill(prefix))?;
    let base = session.checkpoint(Some(&guard))?;
    let mut reference = Vec::new();
    let mut state = None;
    let mut rollback = None;
    for enabled in [false, true] {
        session.restore(&base)?;
        with_moe_shared_u8(enabled, || -> Result<()> {
            let mut token = last;
            for i in 0..128 {
                let mut out = None;
                let paths = capture_dispatch_paths(|| {
                    out = Some(step(&mut session, token)?);
                    Ok(())
                })?;
                let count = paths
                    .iter()
                    .filter(|p| p.starts_with("shared_u8_swiglu_gs"))
                    .count();
                assert_eq!(count, if enabled { layers } else { 0 }, "decode step {i}");
                let got = out.expect("invariant: captured step");
                token = got.id as usize;
                if enabled {
                    let old: &Step = &reference[i];
                    assert_eq!(old.id, got.id, "token {i}");
                    assert_eq!(old.routes, got.routes, "ordered routes at {i}");
                    assert!(old.logits == got.logits, "logits at {i}");
                } else {
                    reference.push(got);
                }
            }
            let current = session.state_digest()?;
            if enabled {
                assert!(state.take().as_ref() == Some(&current), "AR state");
            } else {
                state = Some(current);
            }
            // Discard the two drafts, then compare committed KV, raw rings,
            // recurrent state, PLE and the first continuation after rollback.
            let verified = session.verify(&[token, 1, 2])?;
            let rows: Vec<_> = verified
                .into_iter()
                .map(|row| {
                    (
                        row.argmax,
                        row.residual
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            session.accept(0)?;
            let after = (rows, session.state_digest()?, session.raw_ring_bits()?);
            let next = step(&mut session, 3)?;
            if enabled {
                let (old, expected): (_, Step) =
                    rollback.take().expect("invariant: baseline rollback");
                assert!(old == after, "verification or rollback");
                assert_eq!(expected.id, next.id);
                assert_eq!(expected.routes, next.routes);
                assert!(expected.logits == next.logits, "continuation logits");
            } else {
                rollback = Some((after, next));
            }
            Ok(())
        })?;
    }
    Ok(())
}
