//! Run both arms from the same resident checkpoint. Capture the actual head
//! output before argmax, including the rows that will later be discarded.

use super::super::dflash::TARGET_TAPS;
use super::super::qsa_rows::qsa_rows_enabled;
use super::super::session::{StateDigest, VerifyMutation, VERIFY_ROWS};
use super::{diag_ids, DiagResult, FlashNextSession};
use crate::decode_resident::flash_next::hc_boundary::DISPATCHES;
use crate::metal_backend::decode_profile_thread_dispatches;
use crate::metal_backend::row_trace::{self, Capture};
use crate::qwen4_generation::accepted_prefix;
use crate::qwen_loader::qwen4_exp::{Qwen4ExpCheckpoint, Qwen4ExpLayerKind};
use crate::runtime_flags::metal_flags::with_moe_shared_u8;
use crate::runtime_flags::{with_qwen4_hc_boundary, with_qwen4_qsa_indexed_ar};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lever {
    Boundary,
    Shared,
    Indexed,
    Combined,
}

struct Snapshot {
    launches: u64,
    trace: Vec<row_trace::Layer>,
    predictions: Vec<usize>,
    residuals: Vec<u32>,
    taps: Vec<u32>,
    state: (StateDigest, Vec<u32>),
    next: (u32, Vec<u32>),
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

#[test]
#[ignore = "Metal oQ4e verification with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn qsa_indexed_verify_and_rollback_bitwise() -> DiagResult {
    check_verify(Lever::Indexed)
}

#[test]
#[ignore = "Metal oQ4e verification with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn combined_verify_and_rollback_bitwise() -> DiagResult {
    check_verify(Lever::Combined)
}

fn check_qsa(paths: &[String], indexed: bool, rows: usize, layers: usize) {
    // All queries are sparse. Sum the row counts even when a split-K change
    // separates two adjacent queries into distinct dispatches.
    let count = |kernel: &str| -> usize {
        paths
            .iter()
            .filter_map(|path| path.strip_prefix(kernel))
            .map(|shape| {
                shape
                    .split_whitespace()
                    .next()
                    .and_then(|m| m.parse::<usize>().ok())
                    .expect("invariant: traced M dimension")
            })
            .sum()
    };
    let total = layers * rows;
    let batched = indexed && qsa_rows_enabled();
    assert_eq!(
        count("qsa_indexed_rows M="),
        if batched { total } else { 0 }
    );
    assert_eq!(
        count("qsa_indexed_single M="),
        if indexed && !batched { total } else { 0 }
    );
    assert_eq!(count("qsa_gather M="), if indexed { 0 } else { total });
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
    let qsa = c
        .layer_kinds
        .iter()
        .filter(|&&kind| kind == Qwen4ExpLayerKind::Full)
        .count();
    let sparse_test = matches!(lever, Lever::Indexed | Lever::Combined);
    if sparse_test {
        assert!(
            qsa > 0
                && prefix.len() >= super::dense_max_visible(c.indexer_budget, c.indexer_compress),
            "supply a sparse prompt, e.g. 4096 tokens"
        );
    }
    let guard = crate::MemoryGuard::process();
    let mut session = with_qwen4_hc_boundary(true, || {
        with_moe_shared_u8(true, || {
            FlashNextSession::open(checkpoint, ids.len() + VERIFY_ROWS + 1, Some(&guard))
        })
    })?;
    session.verify_batched = Some(true);
    if lever == Lever::Combined {
        session.enable_dflash_taps(&TARGET_TAPS)?;
    }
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
        let mut run = |enabled: bool| -> Result<Snapshot, Box<dyn std::error::Error>> {
            session.restore(&base)?;
            DISPATCHES.take();
            // The original F verifier already indexed batched QSA and used
            // narrow shared u8 for R > 2. Preserve both in the combined control.
            let legacy = !enabled && lever == Lever::Combined;
            session.verify_mutation = legacy.then_some(VerifyMutation::LegacySharedGrid);
            let boundary = enabled && matches!(lever, Lever::Boundary | Lever::Combined);
            let shared = lever == Lever::Combined || (enabled && lever == Lever::Shared);
            let indexed = match lever {
                Lever::Indexed => enabled,
                Lever::Combined => enabled || qsa_rows_enabled(),
                _ => true,
            };
            let before = decode_profile_thread_dispatches();
            let ((rows, trace), paths) = with_qwen4_qsa_indexed_ar(indexed, || {
                with_qwen4_hc_boundary(boundary, || {
                    with_moe_shared_u8(shared, || {
                        super::shared_u8::capture(|| {
                            row_trace::capture(Capture::Free, || session.verify(&tokens))
                        })
                    })
                })
            })?;
            let launches = decode_profile_thread_dispatches() - before;
            session.verify_mutation = None;
            if sparse_test {
                check_qsa(&paths, indexed, count, qsa);
            }
            super::shared_u8::assert_fused(
                &paths,
                count,
                if shared && (!legacy || count > 2) {
                    layers
                } else {
                    0
                },
                !legacy,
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
            let mut taps = Vec::new();
            if lever == Lever::Combined {
                for row in &rows {
                    let tensor = row
                        .dflash_taps
                        .as_ref()
                        .ok_or("missing verification taps")?;
                    taps.extend(tensor.data().iter().map(|x| x.to_bits()));
                }
                assert!(!taps.is_empty());
            }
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
            Ok(Snapshot {
                launches,
                trace,
                predictions,
                residuals,
                taps,
                state,
                next: (step.argmax, next),
            })
        };
        let reference = run(false)?;
        let candidate = run(true)?;
        for (r, (old, new)) in reference.trace[layers - 1]["verify_logits"]
            .chunks_exact(vocab)
            .zip(candidate.trace[layers - 1]["verify_logits"].chunks_exact(vocab))
            .enumerate()
        {
            assert!(old == new, "logits R={count} keep={keep} row={r}");
        }
        assert!(
            reference.trace == candidate.trace,
            "layer captures R={count}"
        );
        assert_eq!(
            reference.predictions, candidate.predictions,
            "predictions R={count}"
        );
        assert!(
            reference.residuals == candidate.residuals,
            "residuals R={count}"
        );
        assert!(reference.taps == candidate.taps, "DFlash taps R={count}");
        assert!(
            reference.state == candidate.state,
            "committed state R={count} keep={keep}"
        );
        assert!(
            reference.next == candidate.next,
            "continuation R={count} keep={keep}"
        );
        if lever == Lever::Combined && crate::runtime_flags::decode_profile_enabled() {
            // Trace copies and DFlash taps are identical on both arms. Only
            // their difference is a prediction for the uninstrumented trunk.
            let sites = 2 * layers;
            let hc = (7 * sites + 5) - (2 * (sites + 1) + cuts);
            let shared = layers * if count == 2 { 3 } else { 1 };
            let gathers = if qsa_rows_enabled() { 0 } else { count * qsa };
            let saved = reference
                .launches
                .checked_sub(candidate.launches)
                .ok_or("verification added dispatches")?;
            assert_eq!(saved, (hc + shared + gathers) as u64, "R={count}");
            eprintln!("verification R={count} keep={keep} saved {saved} dispatches");
        }
    }
    Ok(())
}
