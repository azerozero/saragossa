//! Real-weight checks run serially. Only one session owns the weights at a time.

use super::{FlashNextSession, InferError, Result, PREFIX_CHUNK_ROWS as N};
use crate::decode_resident::flash_next::speculative::{generate_speculative, SpecOptions};
use crate::qwen4_generation::FlashNextGenerator;
use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;
use crate::GenerationOptions;
use sha2::{Digest, Sha256};

fn checkpoint(mtp: bool) -> Result<Qwen4ExpCheckpoint> {
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or_else(|| InferError::Config("SARAGOSSA_QWEN4EXP_DIR is required".into()))?;
    let mut ckpt = Qwen4ExpCheckpoint::open(&dir)?;
    if mtp {
        assert_eq!(ckpt.config.mtp_layers, 1, "MTP weights required");
    } else {
        ckpt.config.mtp_layers = 0;
    }
    Ok(ckpt)
}

fn open(mtp: bool, capacity: usize) -> Result<FlashNextSession> {
    FlashNextSession::open(
        checkpoint(mtp)?,
        capacity,
        Some(crate::memory_guard::process_memory_guard()),
    )
}

fn ids(len: usize) -> Vec<usize> {
    (0..len).map(|i| (i * 197 + 31) % 32000).collect()
}

fn prompt(session: &mut FlashNextSession, tokens: &[usize], mtp: bool, hit: usize) -> Result<()> {
    session.begin_prompt(false)?;
    if mtp {
        session.prefill_mtp(tokens)?;
    } else {
        session.prefill(&tokens[..tokens.len() - 1])?;
    }
    assert_eq!(
        session.guarded_chunk_rows, N,
        "expected 2048-row cold shape"
    );
    assert_eq!(session.reused_prefix_tokens, hit);
    assert_eq!(session.position(), tokens.len() - 1);
    Ok(())
}

#[derive(PartialEq)]
struct Continuation {
    logits: Vec<u32>,
    greedy: Vec<u32>,
    history: Option<[u8; 32]>,
}

fn continuation(
    session: &mut FlashNextSession,
    mut input: usize,
    mtp: bool,
) -> Result<Continuation> {
    // MTP can change draft acceptance without changing the verified tokens.
    let history = if mtp {
        assert_eq!(session.mtp_rows(), Some(session.position()));
        Some(Sha256::digest(bytemuck::cast_slice(&session.mtp_state_digest()?)).into())
    } else {
        None
    };
    let mut greedy = Vec::new();
    let mut logits = Vec::new();
    for _ in 0..4 {
        let row = session.step(input, true, false)?;
        greedy.push(row.argmax);
        input = row.argmax as usize;
        logits.extend(
            row.logits
                .expect("invariant: requested logits")
                .into_iter()
                .map(f32::to_bits),
        );
    }
    Ok(Continuation {
        logits,
        greedy,
        history,
    })
}

fn identity(mtp: bool) -> Result<()> {
    let mut session = open(mtp, 16 * N + 8)?;
    for (len, shared) in [
        (2 * N, N),
        (12 * N, 11 * N),
        (16 * N, 12 * N),
        (16 * N + 1, 16 * N),
    ] {
        let tokens = ids(len);
        let last = tokens[len - 1];
        session.configure_prefix_cache([0; 32], 0, 0);
        assert!(session.prefix.is_none());
        prompt(&mut session, &tokens, mtp, 0)?;
        let cold = continuation(&mut session, last, mtp)?;
        let mut other = tokens.clone();
        // Diverge at the very first suffix token, including the MTP lookahead.
        other[shared] += 1;
        session.configure_prefix_cache([1; 32], 20, 4 << 30);
        prompt(&mut session, &other, mtp, 0)?;
        session.step(other[len - 1], false, false)?;
        prompt(&mut session, &tokens, mtp, shared)?;
        let restored = continuation(&mut session, last, mtp)?;
        assert_eq!(cold.greedy, restored.greedy, "len={len}, mtp={mtp}");
        assert_eq!(cold.history, restored.history, "MTP history, len={len}");
        assert!(
            cold.logits == restored.logits,
            "logit bits, len={len}, mtp={mtp}"
        );
        if shared == 16 * N {
            // Evict older entries to isolate the actual additional charge at 32k.
            session.configure_prefix_cache([1; 32], 1, 4 << 30);
            eprintln!(
                "prefix_rows={shared} mtp={mtp} checkpoint_bytes={}",
                session.prefix_bytes()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Metal and SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_prefix_identity_ar_4k_24k_32k() -> Result<()> {
    identity(false)
}

#[test]
#[ignore = "real weights, SARAGOSSA_QWEN4EXP_DIR and Apple family 10"]
fn qwen4_qsa_bf16_kv_prefill_identity() -> Result<()> {
    use crate::metal_backend::capture_dispatch_paths;
    use crate::qwen_loader::qwen4_exp::Qwen4ExpLayerKind;
    use crate::runtime_flags::with_qwen4_qsa_bf16_kv;

    // NOTE: A 2048-row dense chunk, a mixed chunk, then seven sparse rows.
    // Restore after the mixed chunk to force a fresh mirror of a sparse prefix.
    let tokens = ids(2 * N + 8);
    let mut session = open(false, tokens.len() + 4)?;
    let layers = session
        .ckpt
        .config
        .layer_kinds
        .iter()
        .filter(|&&kind| kind == Qwen4ExpLayerKind::Full)
        .count();
    assert!(layers > 0);
    let last = tokens[tokens.len() - 1];
    let control = with_qwen4_qsa_bf16_kv(false, || {
        capture_dispatch_paths(|| prompt(&mut session, &tokens, false, 0))
    })?;
    const READER: &str = "qsa_onepass_bf16_kv ";
    let fast = session.kernels.fast_prefill()?;
    assert!(fast.qsa_onepass.is_some());
    assert!(fast.qsa_onepass_bf16_kv.is_none());
    assert!(!control.iter().any(|p| p.starts_with(READER)));
    let state = session.state_digest()?;
    let next = continuation(&mut session, last, false)?;
    with_qwen4_qsa_bf16_kv(true, || {
        for hit in [0, 2 * N] {
            if hit != 0 {
                let mut other = tokens.clone();
                other[hit] += 1;
                session.configure_prefix_cache([1; 32], 4, 1 << 30);
                prompt(&mut session, &other, false, 0)?;
            }
            let paths = capture_dispatch_paths(|| prompt(&mut session, &tokens, false, hit))?;
            let reads: Vec<_> = paths
                .iter()
                .filter_map(|p| p.strip_prefix(READER))
                .collect();
            let mut expected = Vec::new();
            if hit == 0 {
                expected.extend(std::iter::repeat_n("M=2045 N=4096 K=4096", layers));
            }
            let tail = if hit == 0 {
                "M=7 N=4103 K=7"
            } else {
                "M=7 N=4103 K=4103"
            };
            expected.extend(std::iter::repeat_n(tail, layers));
            assert_eq!(reads, expected, "hit={hit}");
            assert!(session.state_digest()? == state, "trunk state, hit={hit}");
            assert!(
                continuation(&mut session, last, false)? == next,
                "AR logits, hit={hit}"
            );
        }
        Ok(())
    })
}

#[test]
#[ignore = "Metal and SARAGOSSA_QWEN4EXP_DIR with MTP"]
fn qwen4_prefix_identity_mtp_4k_24k_32k() -> Result<()> {
    assert!(
        crate::runtime_flags::qwen4_prefill_fast(),
        "enable FAST MTP prefill"
    );
    identity(true)?;
    let tokens = ids(2 * N + 2);
    let mut session = open(true, tokens.len() + 8)?;
    let run = |s: &mut FlashNextSession| {
        generate_speculative(s, &tokens, 8, 1, &[], &SpecOptions::default())
    };
    let cold = run(&mut session)?;
    session.configure_prefix_cache([1; 32], 4, 1 << 30);
    run(&mut session)?;
    assert!(session.grow_prefix_capacity(4 * N, crate::memory_guard::process_memory_guard())?);
    let hit = run(&mut session)?;
    assert_eq!(session.reused_prefix_tokens, 2 * N);
    assert_eq!(cold.tokens, hit.tokens);
    assert_eq!(cold.accepted, hit.accepted);
    Ok(())
}

#[test]
#[ignore = "Metal and SARAGOSSA_QWEN4EXP_DIR with MTP, FAST=0 and PREFILL_ROWS=2048"]
fn qwen4_hybrid_prefix_without_fast_matches_cold() -> Result<()> {
    assert!(!crate::runtime_flags::qwen4_prefill_fast());
    let mut tokens = ids(N + 1);
    let mut session = open(true, tokens.len() + 4)?;
    let options = SpecOptions {
        suffix: Some(crate::runtime_flags::DEFAULT_SUFFIX_PARAMS),
        ..Default::default()
    };
    let run = |s: &mut FlashNextSession, prompt: &[usize]| {
        generate_speculative(s, prompt, 4, 1, &[], &options)
    };
    let cold = run(&mut session, &tokens)?;
    let trunk = session.state_digest()?;
    let history = session.mtp_state_digest()?;
    session.configure_prefix_cache([1; 32], 1, 1 << 30);
    // The last MTP pair must be reseeded with the new lookahead token.
    tokens[N] += 1;
    run(&mut session, &tokens)?;
    assert_eq!(session.reused_prefix_tokens, 0);
    tokens[N] -= 1;
    let hit = run(&mut session, &tokens)?;
    assert_eq!(session.reused_prefix_tokens, N);
    assert_eq!(hit.tokens, cold.tokens);
    assert_eq!(hit.accepted, cold.accepted);
    assert!(session.state_digest()? == trunk);
    assert!(session.mtp_state_digest()? == history);
    Ok(())
}

#[test]
#[ignore = "Metal and SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_prefix_identity_eviction_and_middle_mismatch() -> Result<()> {
    let mut session = open(false, 4 * N + 8)?;
    let mut tokens = ids(4 * N + 1);
    session.configure_prefix_cache([1; 32], 8, 1 << 30);
    prompt(&mut session, &tokens, false, 0)?;
    tokens[2 * N + 17] += 9;
    prompt(&mut session, &tokens, false, 2 * N)?;
    let restored = continuation(&mut session, tokens[4 * N], false)?;
    // The old third and fourth chunks have been overwritten. Returning to the
    // old branch must start at the common ancestor again.
    tokens[2 * N + 17] -= 9;
    prompt(&mut session, &tokens, false, 2 * N)?;
    tokens[2 * N + 17] += 9;
    session.configure_prefix_cache([2; 32], 1, 1 << 30);
    prompt(&mut session, &tokens, false, 0)?;
    assert!(continuation(&mut session, tokens[4 * N], false)? == restored);
    let bytes = session.prefix_bytes();
    assert!(bytes > 0);
    prompt(&mut session, &tokens[..2 * N + 1], false, 0)?;
    let charge = session.prefix_bytes();
    session.configure_prefix_cache([2; 32], 8, charge - 1);
    assert_eq!(session.prefix_bytes(), 0);
    prompt(&mut session, &tokens[..2 * N + 1], false, 0)?;
    prompt(&mut session, &tokens[..2 * N + 1], false, N)?;
    session.reset()?;
    assert_eq!(session.prefix_bytes(), 0);
    Ok(())
}

#[test]
#[ignore = "Metal TTFT and SARAGOSSA_QWEN4EXP_DIR"]
fn qwen4_prefix_ttft_cold_vs_hit_4k_32k() -> Result<()> {
    let mut generator = FlashNextGenerator::open(checkpoint(false)?, 16 * N + 1)?;
    let options = GenerationOptions::default();
    for (len, shared) in [(2 * N, N), (16 * N, 12 * N)] {
        let tokens = ids(len);
        let mut seed = tokens.clone();
        seed[shared] += 1;
        generator.configure_prefix_cache([0; 32], 0, 0);
        generator.generate(&tokens, 1, &options, 0, |_| true)?;
        for round in 0..3 {
            generator.configure_prefix_cache([1; 32], 20, 4 << 30);
            generator.reset()?;
            generator.generate(&seed, 1, &options, 0, |_| true)?;
            let mut first = None;
            for (arm, expected) in [("hit", shared), ("cold", 0)] {
                if expected == 0 {
                    generator.reset()?;
                }
                let started = std::time::Instant::now();
                let mut ttft = None;
                let output =
                    generator.generate_with_reuse(&tokens, 1, &options, 0, |_, reused| {
                        ttft = Some(started.elapsed());
                        assert_eq!(reused, expected);
                        true
                    })?;
                assert_eq!(generator.reused_prefix_tokens(), expected);
                assert_eq!(first.get_or_insert(output.tokens[0]), &output.tokens[0]);
                eprintln!(
                    "rows={len} round={round} arm={arm} reused={expected} ttft_ms={:.3}",
                    ttft.expect("invariant: first token").as_secs_f64() * 1000.
                );
            }
        }
    }
    Ok(())
}
