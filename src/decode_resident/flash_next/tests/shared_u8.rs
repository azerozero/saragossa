//! Check the resident dispatch and rollback against the same prompt checkpoint.

use super::{diag_ids, DiagResult, FlashNextSession};
use crate::metal_backend::capture_dispatch_paths;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::runtime_flags::metal_flags::with_moe_shared_u8;
use crate::runtime_flags::with_qwen4_prefill_fast;
use crate::Result;

#[derive(PartialEq)]
struct Step {
    id: u32,
    logits: Vec<u32>,
    routes: Vec<Vec<u32>>,
}

pub(super) fn capture<T>(run: impl FnOnce() -> Result<T>) -> Result<(T, Vec<String>)> {
    let mut output = None;
    let paths = capture_dispatch_paths(|| {
        output = Some(run()?);
        Ok(())
    })?;
    Ok((output.expect("invariant: captured output"), paths))
}

pub(super) fn assert_fused(
    paths: &[String],
    rows: usize,
    expected: usize,
    wide: bool,
    phase: &str,
) {
    let shape = format!(" M={rows} ");
    let mut count = 0;
    for path in paths
        .iter()
        .filter(|p| p.starts_with("shared_u8_swiglu_gs"))
    {
        assert!(path.contains(&shape), "{phase}: unexpected batch in {path}");
        let wide = wide && path.ends_with(" N=512 K=2048");
        assert_eq!(path.contains("_wide "), wide, "{phase}: {path}");
        count += 1;
    }
    assert_eq!(count, expected, "{phase}: shared u8 dispatches");
}

fn check_prefill(
    session: &mut FlashNextSession,
    ids: &[usize; 4],
    layers: usize,
    guard: &crate::MemoryGuard,
) -> Result<()> {
    // The digest includes the entire PLE ring. A reset would leave slots
    // beyond this short prompt populated by the previous continuation.
    let empty = session.checkpoint(Some(guard))?;
    // Three rows are eligible for fusion. FAST off uses the verify rows path.
    // FAST on prefers cooperative MoE (separate shared projections), falling
    // back to verify rows on devices without the grouped kernels.
    for fast in [false, true] {
        with_qwen4_prefill_fast(fast, || -> Result<()> {
            let mut run = |enabled| -> Result<_> {
                session.restore(&empty)?;
                let paths = with_moe_shared_u8(enabled, || {
                    capture_dispatch_paths(|| session.prefill_with_rows(&ids[..3], 3))
                })?;
                let count = |prefix: &str| paths.iter().filter(|p| p.starts_with(prefix)).count();
                let rows = count("moe_shared_verify_rows M=3 ");
                let coop = count("moe_shared_rows_coop M=3 ");
                assert_eq!(rows + coop, layers, "prefill FAST={fast}");
                if !fast {
                    assert_eq!(rows, layers, "exact prefill");
                }
                assert_fused(&paths, 3, if enabled { rows } else { 0 }, false, "prefill");
                if enabled {
                    println!(
                        "shared u8 prefill FAST={fast} moe_shared_verify_rows={rows} \
                         moe_shared_rows_coop={coop}"
                    );
                }
                let state = session.state_digest()?;
                // Keep the continuation identical to isolate prefill changes.
                let next = with_moe_shared_u8(false, || step(session, ids[3]))?;
                Ok((rows, coop, state, next))
            };
            let baseline = run(false)?;
            let candidate = run(true)?;
            assert!(baseline == candidate, "prefill or continuation FAST={fast}");
            Ok(())
        })?;
    }
    session.restore(&empty)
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
    let sample = ids.first_chunk().ok_or("need four prompt tokens")?;
    let (&last, prefix) = ids.split_last().ok_or("empty prompt")?;
    let guard = crate::MemoryGuard::process();
    let ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    let layers = ckpt.config.layer_kinds.len();
    let mut session = with_moe_shared_u8(true, || {
        FlashNextSession::open(ckpt, ids.len() + 132, Some(&guard))
    })?;
    session.verify_batched = Some(true);
    check_prefill(&mut session, sample, layers, &guard)?;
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
                let (got, paths) = capture(|| step(&mut session, token))?;
                assert_fused(
                    &paths,
                    1,
                    if enabled { layers } else { 0 },
                    true,
                    &format!("decode step {i}"),
                );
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
            let (verified, paths) = capture(|| session.verify(&[token, 1, 2]))?;
            assert_fused(&paths, 3, if enabled { layers } else { 0 }, true, "verify");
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
