//! Run both arms from the same resident checkpoint. Capture the actual head
//! output before argmax, including the rows that will later be discarded.

use super::{diag_ids, DiagResult, FlashNextSession};
use crate::decode_resident::flash_next::hc_boundary::DISPATCHES;
use crate::decode_resident::flash_next::session::VERIFY_ROWS;
use crate::metal_backend::row_trace::{self, Capture};
use crate::qwen4_generation::accepted_prefix;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::metal_flags::with_moe_shared_u8;
use crate::runtime_flags::with_qwen4_hc_boundary;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lever {
    Boundary,
    Shared,
}

#[test]
#[ignore = "Metal oQ4e verification with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn hc_boundary_verify_and_rollback_bitwise() -> DiagResult {
    check_verify(Lever::Boundary)
}

#[test]
#[ignore = "Metal oQ4e verification with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn shared_u8_verify_and_rollback_bitwise() -> DiagResult {
    check_verify(Lever::Shared)
}

fn check_verify(lever: Lever) -> DiagResult {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("missing Qwen4 checkpoint")?;
    let ids = diag_ids()?;
    let (&last, prefix) = ids
        .split_last()
        .filter(|(_, p)| !p.is_empty())
        .ok_or("need a prefix and pending token")?;
    let checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
    let c = &checkpoint.config;
    let (layers, vocab) = (c.layer_kinds.len(), c.vocab);
    let cuts = usize::from((1..layers).contains(&c.ple_layer));
    let guard = crate::MemoryGuard::process();
    let mut session = with_qwen4_hc_boundary(true, || {
        with_moe_shared_u8(true, || {
            FlashNextSession::open(checkpoint, ids.len() + VERIFY_ROWS + 1, Some(&guard))
        })
    })?;
    session.verify_batched = Some(true);
    session.prefill(prefix)?;
    let base = session.checkpoint(Some(&guard))?;
    let mut greedy = vec![last];
    for r in 0..VERIFY_ROWS {
        let next = session.step(greedy[r], false, false)?.argmax as usize;
        greedy.push(next);
    }
    for (count, keep) in [(2, 0), (2, 1), (4, 1), (VERIFY_ROWS, VERIFY_ROWS - 1)] {
        let mut tokens = greedy[..count].to_vec();
        if keep + 1 < count {
            tokens[keep + 1] = (tokens[keep + 1] + 1) % vocab;
        }
        let mut run = |enabled| -> Result<_, Box<dyn std::error::Error>> {
            session.restore(&base)?;
            DISPATCHES.take();
            let boundary = enabled && lever == Lever::Boundary;
            let shared = enabled && lever == Lever::Shared;
            let ((rows, trace), paths) = with_qwen4_hc_boundary(boundary, || {
                with_moe_shared_u8(shared, || {
                    super::shared_u8::capture(|| {
                        row_trace::capture(Capture::Free, || session.verify(&tokens))
                    })
                })
            })?;
            super::shared_u8::assert_fused(
                &paths,
                count,
                if shared { layers } else { 0 },
                true,
                "verify",
            );
            let sites = 2 * layers;
            let expected = if boundary {
                (sites - cuts, 1 + cuts, sites + 1)
            } else {
                (0, 0, 0)
            };
            assert_eq!(DISPATCHES.take(), expected, "HC R={count}");
            assert_eq!(trace.len(), layers);
            let logits = &trace[layers - 1]["verify_logits"];
            assert_eq!(logits.len(), count * vocab);
            assert!(logits.iter().all(|&x| f32::from_bits(x).is_finite()));
            let predictions: Vec<_> = rows.iter().map(|r| r.argmax as usize).collect();
            let accepted = accepted_prefix(&tokens[1..], predictions.iter().copied(), &[]);
            assert_eq!(accepted, keep, "R={count}");
            let residuals: Vec<_> = rows
                .into_iter()
                .flat_map(|r| r.residual.into_iter().map(f32::to_bits))
                .collect();
            session.accept(accepted)?;
            assert_eq!(session.position(), prefix.len() + keep + 1);
            let state = (session.state_digest()?, session.raw_ring_bits()?);
            // Continue with the target prediction, overwriting any rejected row.
            let step = session.step(predictions[accepted], true, true)?;
            let next: Vec<_> = step
                .logits
                .ok_or("missing continuation logits")?
                .into_iter()
                .map(f32::to_bits)
                .collect();
            Ok((trace, predictions, residuals, state, (step.argmax, next)))
        };
        let reference = run(false)?;
        let candidate = run(true)?;
        for (r, (old, new)) in reference.0[layers - 1]["verify_logits"]
            .chunks_exact(vocab)
            .zip(candidate.0[layers - 1]["verify_logits"].chunks_exact(vocab))
            .enumerate()
        {
            assert!(old == new, "logits R={count} keep={keep} row={r}");
        }
        assert!(reference.0 == candidate.0, "layer captures R={count}");
        assert_eq!(reference.1, candidate.1, "predictions R={count}");
        assert!(reference.2 == candidate.2, "residuals R={count}");
        assert!(
            reference.3 == candidate.3,
            "committed state R={count} keep={keep}"
        );
        assert!(
            reference.4 == candidate.4,
            "continuation R={count} keep={keep}"
        );
    }
    Ok(())
}
