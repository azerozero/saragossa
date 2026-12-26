//! Frozen row-trunk witness. Keep the workload, trace and profile checks
//! independent of the operation switches so an older binary can replay it.

use super::super::dflash::TARGET_TAPS;
use super::super::hc_boundary::DISPATCHES;
use super::{shared_u8::capture, DiagResult, FlashNextSession};
use crate::metal_backend::row_trace::{self, Capture};
use crate::qwen_loader::qwen4_exp::{fixture::resident_fixture, Qwen4ExpCheckpoint};
use crate::runtime_flags::{self as flags, metal_flags};
use crate::sampling::{sample_token_top_k_top_p, DeterministicSampler};
use crate::Result;
use sha2::{Digest, Sha256};

pub(super) fn install_profile() {
    if let Ok(profile) = std::env::var("OPS6_PROFILE") {
        assert!(matches!(profile.as_str(), "exact" | "F"));
        let preset = (profile == "exact").then_some("exact");
        let resolved = flags::Resolved::resolve(preset, &[]).expect("invariant: valid preset");
        assert!(resolved.install());
        assert_eq!(flags::qwen4_prefill_fast(), profile == "F");
        assert_eq!(
            std::env::var("SARAGOSSA_RUST_METAL_FAST_MATH").ok(),
            Some(u8::from(metal_flags::metal_fast_math_enabled()).to_string())
        );
        let switches = [
            flags::qwen4_qsa_onepass_enabled(),
            flags::qwen4_dn_requested()[0],
            flags::qwen4_prefill_moe_seg(),
            flags::qwen4_qsa_indexed_ar(),
            metal_flags::moe_shared_u8_enabled(true),
            flags::qwen4_hc_boundary(),
        ];
        let mask: String = switches
            .map(|on| if on { '1' } else { '0' })
            .into_iter()
            .collect();
        assert_eq!(std::env::var("OPS6_MASK").as_deref(), Ok(mask.as_str()));
        eprintln!(
            "ops6-profile {profile} switches={mask} math={}",
            metal_flags::metal_fast_math_enabled()
        );
    }
}

fn words(hash: &mut Sha256, data: &[u32]) {
    hash.update(data.len().to_le_bytes());
    hash.update(bytemuck::cast_slice::<u32, u8>(data));
}

fn inputs(n: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 197 + 31) % 127).collect()
}

// The same call boundaries and sampling stream are used by both revisions.
// Fingerprint the live state before and after the continuation independently.
fn witness(session: &mut FlashNextSession, extra: &[u32]) -> Result<String> {
    let mut hash = Sha256::new();
    words(&mut hash, extra);
    let mut sampler = DeterministicSampler::new(0x51ad);
    let mut id = 17;
    for _ in 0..2 {
        let state = session.state_digest()?;
        words(&mut hash, &state.bits);
        hash.update(format!("{:?}", state.context));
        words(&mut hash, &session.raw_ring_bits()?);
        let step = session.step(id, true, true)?;
        let logits = step.logits.expect("invariant: requested logits");
        assert!(logits.iter().all(|v| v.is_finite()));
        id = sample_token_top_k_top_p(&logits, 0.8, 0.9, 8, &mut sampler)?;
        words(&mut hash, bytemuck::cast_slice(&logits));
        words(&mut hash, &[step.argmax, id as u32]);
        for layer in step.layers.expect("invariant: requested residuals") {
            words(&mut hash, bytemuck::cast_slice(&layer));
        }
        for route in step.routing.expect("invariant: requested routes") {
            words(&mut hash, &route);
        }
        if let Some(taps) = step.dflash_taps {
            words(&mut hash, bytemuck::cast_slice(taps.data()));
        }
    }
    hash.update(sampler.state().to_le_bytes());
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn replay(session: &mut FlashNextSession, len: usize, rows: usize, real: bool) -> Result<String> {
    let ids = inputs(len);
    let mut hash = Sha256::new();
    let (_, paths) = capture(|| {
        if len == 8 {
            let (_, layers) =
                row_trace::capture(Capture::Free, || session.prefill_with_rows(&ids, rows))?;
            assert_eq!(
                layers.len(),
                session.draft_target().config.layer_kinds.len()
            );
            for layer in layers {
                for (name, tensor) in layer {
                    hash.update(name);
                    words(&mut hash, &tensor);
                }
            }
            Ok(())
        } else {
            session.prefill_with_rows(&ids, rows)
        }
    })?;
    if rows > 1 {
        assert_eq!(session.guarded_chunk_rows, rows.min(len));
    }
    let used = |prefix: &str| paths.iter().any(|p| p.starts_with(prefix));
    if real && len == 4100 {
        assert_eq!(used("qsa_onepass "), flags::qwen4_qsa_onepass_enabled());
        assert_eq!(used("dn_pipelined "), flags::qwen4_dn_requested()[0]);
        assert_eq!(used("moe_seg_offsets "), flags::qwen4_prefill_moe_seg());
    }
    DISPATCHES.take();
    let (bits, next) = capture(|| witness(session, &[]))?;
    let hc = DISPATCHES.take();
    if real && len == 4100 {
        assert_eq!(hc.2 > 0, flags::qwen4_hc_boundary());
        assert_eq!(
            next.iter().any(|p| p.starts_with("qsa_indexed_single ")),
            flags::qwen4_qsa_indexed_ar()
        );
        assert_eq!(
            next.iter().any(|p| p.starts_with("shared_u8_swiglu_gs")),
            metal_flags::moe_shared_u8_enabled(true)
        );
    }
    // Decode-only controls intentionally change the trace. Keep the original
    // path-sensitive witness intact and expose its numerical part separately.
    if real {
        eprintln!("ops6-values trunk {len} {rows} {bits}");
    }
    hash.update(bits);
    hash.update(format!("{paths:?}{next:?}{hc:?}"));
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[test]
#[ignore = "Metal on a synthetic Flash-Next checkpoint"]
fn flash_next_prefill_witness_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    resident_fixture(dir.path(), false, 3)?;
    for fast in [false, true] {
        flags::with_qwen4_prefill_fast(fast, || -> Result<()> {
            let mut session =
                FlashNextSession::open(Qwen4ExpCheckpoint::open(dir.path())?, 68, None)?;
            let empty = session.checkpoint(None)?;
            for (len, rows) in [
                (1, 1),
                (2, 2),
                (8, 8),
                (31, 31),
                (32, 32),
                (33, 33),
                (65, 32),
            ] {
                session.restore(&empty)?;
                let cold = replay(&mut session, len, rows, false)?;
                session.restore(&empty)?;
                assert_eq!(cold, replay(&mut session, len, rows, false)?);
                eprintln!("ops6-witness mini {fast} {len} {rows} {cold}");
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "real weights: full-depth oQ4e plus MTP, SARAGOSSA_QWEN4EXP_DIR"]
fn flash_next_prefill_witness_real() -> DiagResult {
    install_profile();
    let dir =
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing checkpoint")?;
    let checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
    assert_eq!(
        checkpoint.config.layer_kinds.len(),
        checkpoint.native_layers
    );
    assert_eq!(checkpoint.native_layers, 40);
    let mut session =
        FlashNextSession::open(checkpoint, 4102, Some(&crate::MemoryGuard::process()))?;
    assert_eq!(session.mtp_rows(), Some(0));
    let chunk = if flags::qwen4_prefill_fast() {
        2048
    } else {
        1024
    };
    for len in [
        1, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4100,
    ] {
        session.reset()?;
        let rows = len.min(chunk);
        let hash = replay(&mut session, len, rows, true)?;
        eprintln!("ops6-witness trunk {len} {rows} {hash}");
    }
    session.reset()?;
    session.prefill_mtp(&inputs(chunk + 2))?;
    assert_eq!(session.mtp_rows(), Some(chunk + 1));
    let history = session.mtp_state_digest()?;
    eprintln!("ops6-witness mtp {}", witness(&mut session, &history)?);
    session.reset()?;
    session.enable_dflash_taps(&TARGET_TAPS)?;
    let taps = session.prefill_dflash_taps(&inputs(chunk + 1))?;
    assert_eq!(taps.data().len(), (chunk + 1) * session.dflash_tap_width()?);
    eprintln!(
        "ops6-witness dflash {}",
        witness(&mut session, bytemuck::cast_slice(taps.data()))?
    );
    Ok(())
}

// Keep the two owners disjoint. In particular, never advance an SSM twice
// in the same submission, and drop the first session before opening another.
fn shadow_arm(
    dir: &std::path::Path,
    real: bool,
    ops: flags::SharedOps,
) -> Result<crate::metal_backend::ops::shadow::Capture<(String, Vec<String>)>> {
    use crate::metal_backend::ops::shadow;
    flags::with_shared_ops(ops, || {
        let checkpoint = Qwen4ExpCheckpoint::open(dir)?;
        if real {
            assert_eq!(checkpoint.config.layer_kinds.len(), 40);
            assert_eq!(checkpoint.native_layers, 40);
        }
        let guard = crate::MemoryGuard::process();
        let mut session = FlashNextSession::open(checkpoint, 70, Some(&guard))?;
        let mut hash = Sha256::new();
        let trace = shadow::capture(|| {
            capture(|| {
                // A short second batch must read only its three active rows.
                session.prefill_with_rows(&inputs(35), 32)?;
                assert_eq!(session.guarded_chunk_rows, 32);
                hash.update(witness(&mut session, &[])?);
                if real {
                    session.reset()?;
                    session.prefill_mtp(&inputs(34))?;
                    assert_eq!(session.mtp_rows(), Some(33));
                    words(&mut hash, &session.mtp_state_digest()?);
                    hash.update(witness(&mut session, &[])?);
                }
                session.reset()?;
                session.enable_dflash_taps(if real { &TARGET_TAPS } else { &[0, 1] })?;
                let taps = session.prefill_dflash_taps(&inputs(33))?;
                words(&mut hash, bytemuck::cast_slice(taps.data()));
                Ok(())
            })
        })?;
        let base = session.checkpoint(Some(&guard))?;
        session.verify_batched = Some(true);
        let tokens = inputs(8);
        for rows in 1..=8 {
            for keep in 0..rows {
                session.restore(&base)?;
                let verification = shadow::capture(|| session.verify(&tokens[..rows]))?;
                assert!(
                    verification.visited.is_empty(),
                    "prefill plan entered verify"
                );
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
                hash.update(witness(&mut session, &[])?);
            }
        }
        let digest = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        Ok(shadow::Capture {
            output: (digest, trace.output.1),
            words: trace.words,
            visited: trace.visited,
        })
    })
}

fn compare_shadow(dir: &std::path::Path, real: bool, candidate: flags::SharedOps) -> Result<()> {
    let old = shadow_arm(dir, real, flags::SharedOps::default())?;
    let new = shadow_arm(dir, real, candidate)?;
    assert!(old.visited.is_empty());
    for name in [
        "hc_projection",
        "resident_group",
        "resident",
        "delta_projection",
    ] {
        assert_eq!(new.visited.contains(name), candidate.linear, "{name}");
    }
    let pipeline = new.visited.contains("delta_pipelined");
    let sequence = new.visited.contains("delta_sequence");
    assert_eq!(pipeline || sequence, candidate.scan);
    if real {
        assert_eq!(pipeline, candidate.scan && flags::qwen4_dn_requested()[0]);
    }
    assert!(!old.words.is_empty());
    assert_eq!(old.words.len(), new.words.len());
    for ((name, a), (other, b)) in old.words.iter().zip(&new.words) {
        assert_eq!(name, other);
        assert_eq!(a.len(), b.len(), "{name}");
        if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
            assert_eq!(a[i], b[i], "{name} at word {i}");
        }
    }
    assert_eq!(
        old.output.0, new.output.0,
        "prefill, taps, rollback or continuation"
    );
    assert!(old.output.1 == new.output.1, "dispatch trace changed");
    eprintln!("ops6-shadow-ok {candidate:?} snapshots={}", old.words.len());
    Ok(())
}

#[test]
#[ignore = "synthetic Metal Flash-Next prefill, DFlash taps and all acceptance lengths"]
fn flash_next_ops_shadow_synthetic() -> DiagResult {
    let dir = tempfile::tempdir()?;
    resident_fixture(dir.path(), false, 3)?;
    for fast in [false, true] {
        flags::with_qwen4_prefill_fast(fast, || {
            compare_shadow(
                dir.path(),
                false,
                flags::SharedOps {
                    linear: true,
                    scan: true,
                    ..Default::default()
                },
            )
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "real weights: full-depth oQ4e plus MTP, SARAGOSSA_QWEN4EXP_DIR"]
fn flash_next_ops_shadow_real() -> DiagResult {
    install_profile();
    let dir =
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR").ok_or("missing checkpoint")?;
    let expected = std::env::var("OPS6_ROUTE")?;
    assert!(matches!(expected.as_str(), "linear" | "scan" | "both"));
    let candidate = flags::shared_ops();
    assert!(flags::ops_shadow());
    assert_eq!(
        candidate,
        flags::SharedOps {
            linear: expected != "scan",
            scan: expected != "linear",
            ..Default::default()
        }
    );
    compare_shadow(&dir, true, candidate)?;
    Ok(())
}
