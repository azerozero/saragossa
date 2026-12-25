//! Resident Olala session against the CPU reference and the llama.cpp fork.
//!
//! The v1 and v2 results below refer to the defaults on 30 Nov 2026.
//! See `docs/perf/olala-v4.md` for the December switch from E to Xp.
//!
//! Tolerances pre-registered on 30 Nov 2026, before any comparison. The
//! session encodes the same kernels as the all-GPU blocks already validated
//! (`tests.rs`), plus the normalized embedding (sequential sum, correctly
//! rounded `sqrt` and divisions: bit-exact expected), bf16 lm_head
//! (f32 GPU matmul on exact bf16 weights) and, in upstream mode, the cache
//! roundings (bf16 round-to-nearest-even and exact `fmod`, like the reference).
//! Thresholds of the all-GPU pass, unchanged:
//!
//! - logits of each call against the reference in the same state mode
//!   (`OlalaCache::exact` for `Exact`, `OlalaCache::new` for `Upstream`),
//!   inputs forced by the reference: KL < 1e-4, identical argmax, relative
//!   logits error < 5e-2;
//! - synthetic (`olala_mini`, window 8): 300 positions, the 9-row KV ring
//!   wraps more than 30 times, prefills of 5 and 7 tokens then decode, and
//!   the reset is reproduced bit for bit;
//! - real, upstream mode: 32-token greedy identical to the OVH llama.cpp BF16 fork
//!   (`llamacpp_greedy4/greedy.json`) on the 4 prompts, no gap tolerated.
//!
//! Chunked prefill (step 9), tolerances pre-registered on 30 Nov 2026
//! before any comparison. Each row of a chunk redoes the computation of the
//! one-token decode with the same kernels: the f32 matmuls (per-row qmv)
//! reduce each row independently of the number of rows, attention and
//! the Mamba recurrence walk the tokens in order, sums and roundings
//! unchanged. Expected noise between chunked and token by token: zero, no
//! summation gap possible. Thresholds:
//!
//! - against the same session played token by token (`chunk = 1`, oracle):
//!   logits of each call and states (SSM, angle, last `k`/`x`, raw K/V,
//!   visible K/V rows) bit-identical, no gap tolerated; a gap
//!   is a defect, never a threshold to widen. Synthetic: lengths 1, 15,
//!   16, 17 and 300 in one call, then calls of 7, 9, 1, 33 and 250 tokens,
//!   chunks of 4, 16 and 64 (window 8 crossed within and between chunks),
//!   then 3 decode tokens. Real: lengths 1, 15, 16, 17 and 300,
//!   chunks of 16 and 256;
//! - against the CPU reference, calls of 17, 133, 1 and 149 tokens in chunks
//!   of 16: the session thresholds above (KL < 1e-4, argmax, logits
//!   < 5e-2);
//! - real: 32-token greedy identical to the llama.cpp fork on the 4 prompts, chunked
//!   prefill by default (existing test, unchanged).
//!
//! Measurements of 30 Nov 2026, thresholds met: synthetic and real identical
//! bit for bit in all scenarios and chunks, synthetic CPU reference logits
//! <= 7.6e-5 and KL <= 5.2e-11, 32-token greedy identical to the fork on the 4 prompts.
//! Real prefill throughput (loadavg < 2, sector): 512 tokens 22.7 → 281.9 tok/s,
//! 4096 tokens 20.3 → 242.7 tok/s (201.9 → 16.9 s) in chunks of 256 against
//! token by token; 64 and 1024 slightly lower; decode unchanged.
//!
//! v1/v2 history (30 Nov 2026), superseded by the v3 verdict of
//! `corpus_tests.rs`, which pins the historical E baseline. See `docs/perf/olala-v4.md` for Xp.
//!
//! Fast kernels (historical default, `SARAGOSSA_OLALA_EXACT=1` restores the exact kernels
//! above, oracle), tolerances pre-registered on 30 Nov 2026 before any
//! comparison. The fast kernels break bit identity: dense bf16 weights
//! (exact on the real checkpoint, `exact_bf16`) in NAX hi + lo GEMM at
//! prefill and bf16 qmv at decode, online-softmax attention (slices
//! fused at decode), tree sums (geodesics, router, experts). Values
//! stay f32; only the sum order, Metal `exp`/`tanh` and the bf16
//! lo of the activation change, hence a few ulp per operation, which
//! flip bf16 roundings (`q`/`k`/`v`, attention output) and, on a
//! one-ulp margin, a top-k expert. Reference noise already measured:
//! PyTorch f32 against the CPU reference KL 1.15e-5 (milestone 1); exact kernels
//! against the CPU reference, real, max KL 5.2e-5 and logits 3.9e-3
//! (`tests.rs`); PyTorch bf16 against f32 well above (logits up to 1.38,
//! greedy 29/32 on `fr`, `compare_llamacpp.log`). The fast kernels' noise
//! must stay of the order of the first. Thresholds (no widening of the
//! existing thresholds, which all remain in force):
//!
//! - fast against exact (same upstream state mode, real): at each call KL <
//!   1e-4, relative logits error < 5e-2 and identical argmax; a different
//!   argmax is a failure, reported with the top-2 margin of the exact logits
//!   (near-tie), never absorbed. Scenarios: prefill of 17, 300 and 4096
//!   tokens then 16 decode tokens, in chunks of 256 and token by token;
//!   synthetic: lengths 1, 15, 17 and 300 then 3 tokens, chunks of 16;
//! - fast against the CPU reference: existing session thresholds (KL <
//!   1e-4, argmax, logits < 5e-2), existing tests played by default in fast mode;
//! - real: 32-token greedy identical to the llama.cpp fork on the 4 prompts (existing
//!   test, fast by default); a divergence is diagnosed by margin.
//! - noise floor measured separately (no threshold): exact kernels, exact f32
//!   states against bf16-rounded upstream states, same scenarios.
//!
//! Result of 30 Nov 2026: synthetic, CPU references and the fork's 32-token greedy
//! met (fast against exact synthetic KL 9.9e-12; real against CPU KL
//! 3.0e-5; identical greedy on the 4 prompts). **Real v1 threshold not met**:
//! a single call exceeds it, the 300-token prefill (KL 1.75e-3, logits 0.44,
//! identical argmax); 4096 and 17 tokens and all decode calls under
//! 1.5e-5. Attribution (`olala_session_fast_levers_real`): each lever alone
//! gives the same gap at that call (weights 2.8e-4, attention 1.64e-3,
//! reductions 1.65e-3) and the upstream floor (bf16 states of the upstream model,
//! exact kernels) already reaches 4.3e-4 there (logits 6.9e-2): a sensitive point,
//! not a faulty lever. `olala_session_fast_route_flips_real` shows the
//! mechanism: at each decode call, a layer flips a top-k expert
//! on a σ margin of 0 to 3e-4 (one-ulp near-ties), with no notable
//! effect on the token (KL <= 1.4e-5); at the 300 prefill the flip lands
//! on the last row. Any computation not bit-identical flips these
//! near-ties, like the bf16 rounding of the upstream model's states.
//!
//! v2 tolerances, pre-registered on 30 Nov 2026 after this finding and before
//! any comparison on the new scenarios; they add to v1 (unchanged
//! for the synthetic) and touch no existing threshold. Justifying noise:
//! upstream floor 4.3e-4 per call on this scenario, PyTorch
//! bf16 against f32 wider still (greedy 29/32). Fast against exact,
//! real, upstream mode:
//!
//! - at each call KL < 5e-3 (one decade above the measured upstream floor,
//!   expert flips on near-ties included);
//! - mean KL of each scenario < 1e-4 (the drift outside flips stays at
//!   the v1 threshold level);
//! - identical argmax, except near-tie of the exact logits (top-2 margin <
//!   1e-2), reported; no more threshold on the relative logits error (the
//!   upstream floor already exceeds it, 6.9e-2);
//! - scenarios: those of v1 (including the failing 300 prefill) and new
//!   scenarios, same text shifted by 1000 tokens, prefill of 17, 300,
//!   1000 and 4096 then 16 tokens, chunks of 256 and token by token;
//! - unchanged: CPU references and the fork's 32-token greedy, synthetic v1.
//!
//! v2 result of 30 Nov 2026 (all levers): **not met**, at the single
//! v1 scenario of the 300 prefill (mean KL 1.07e-4, carried by the call at
//! 1.75e-3); the other seven scenarios and token by token pass (max
//! KL 2.4e-5, mean <= 8.4e-6, identical argmax). Decision fixed before
//! going on: each lever alone is judged against the unchanged v2 thresholds, same
//! scenarios; only the levers that pass enter the historical baseline,
//! the other levers stayed available for experiments.
//!
//! v2 verdict per lever (30 Nov 2026, seven scenarios, chunks and token by
//! token): bf16 weights **met** (300 prefill: max KL 2.8e-4, mean
//! 2.7e-5); attention (mean 1.006e-4) and reductions (1.027e-4) **not
//! met**, at the 300 prefill only; all other scenarios pass.
//! The v2 default enabled bf16 weights and left attention and reductions off.
//!
//! Reorganizations (`reorg`), tolerance pre-registered on 30 Nov 2026 before
//! any comparison: bit identity, no gap tolerated. Router logits
//! as a sequential sum spread over several threadgroups then top-k
//! selection by `simd_max`/`simd_min` (same choices, same ties at the lowest
//! index, same sums and divisions as thread 0), expert output
//! first by `(t, j, c)` as a sequential sum then a weighted sum in
//! rank order, Mamba preparation in two dispatches (same operations
//! per element). Addition of 30 Nov 2026, same tolerance (bit identity),
//! fixed before comparison: operands of the sequential sums of the
//! geodesics and of the attention softmax first copied into
//! threadgroup memory, attention maximum and `exp` in parallel, `e/Σe` weights
//! computed once; geodesic sums and Mamba `s·q_r` read as
//! float4, still in order. Against the same configuration without
//! reorganization (exact, and bf16 weights): logits of each call and states bit-identical, in
//! chunks and token by token; synthetic lengths 1, 15, 17, 300, real
//! 1, 17, 300 and 1000 then 4 tokens.
//!
//! Measurements of 30 Nov 2026: reorganizations bit-identical (synthetic
//! and real, exact and bf16 weights, chunks and token by token). Throughput,
//! ABBA exact against default, 3 blocks (6 passes per arm), loadavg < 2,
//! sector: prefill 512 from 227-284 to 638-646 tok/s, prefill 4096 from 199-210
//! to 426-516 tok/s, decode at 512 from 21.7-22.0 to 57.8-60.6 tok/s, decode at
//! 4096 from 17.5-17.7 to 38.4-38.5 tok/s.
//!
//! v2 verdict (30 Nov 2026, same test, superseded by v3): default met (300 prefill:
//! max KL 2.8e-4, mean 2.7e-5; token by token bit-identical to the
//! exact), 32-token greedy of the fork identical on the 4 prompts, real CPU reference
//! KL 1.3e-5. With the non-default kernels rewritten since (blocked
//! attention, per-simdgroup Mamba state, grouped experts), reductions and
//! all levers pass this time and attention alone still fails:
//! the boundary hinges on an expert flip on a near-tie, the default
//! is not changed on this draw.

mod witnesses;

use super::v4_tests::Dispatches;
use super::{OlalaFast, OlalaSession, OlalaStateMode};
use crate::olala_ref::tests::{argmax, env_dir, kl, mini};
use crate::olala_ref::{OlalaCache, OlalaReference};
use crate::qwen4_exp::math::relative_error;
use crate::qwen_loader::olala::{OlalaCheckpoint, OlalaLayerKind};
use crate::runtime_flags::TiledPrecision;
use crate::{MemoryGuard, Tensor};

/// KL(reference‖session) of the logits at each call.
const KL_TOL: f64 = 1.0e-4;
/// Relative error of the logits at each call.
const LOGITS_TOL: f64 = 5.0e-2;

/// Prefix reuse, error recovery and throughput follow the serving defaults and overrides.
fn session(reference: &OlalaReference, mode: OlalaStateMode) -> OlalaSession {
    OlalaSession::new(reference, mode, &MemoryGuard::disabled()).expect("invariant: Olala session")
}

/// Keep the partition used for the CPU comparisons and fork goldens.
fn historical_session(reference: &OlalaReference, mode: OlalaStateMode) -> OlalaSession {
    let fast = OlalaFast::from_flags(reference.checkpoint().quant_bits().is_some());
    OlalaSession::with_chunk(reference, mode, &MemoryGuard::disabled(), 256, fast)
        .expect("invariant: Olala session")
}

fn cpu_logits(reference: &OlalaReference, cache: &mut OlalaCache, ids: &[usize]) -> Vec<f32> {
    let hidden = reference
        .forward_cached(cache, ids)
        .expect("invariant: forward CPU");
    let last = hidden.last_row().expect("invariant: row").to_vec();
    reference
        .logits(&Tensor::from_vec(vec![1, last.len()], last).expect("invariant: forme"))
        .expect("invariant: logits")
        .into_data()
}

/// Plays `chunks` in the session and the reference; returns the failures and the
/// session logits (everything printed).
fn compare(
    reference: &OlalaReference,
    gpu: &mut OlalaSession,
    mode: OlalaStateMode,
    chunks: &[Vec<usize>],
) -> (Vec<String>, Vec<Vec<f32>>) {
    let c = &reference.checkpoint().config;
    let mut cache = match mode {
        OlalaStateMode::Exact => OlalaCache::exact(c),
        OlalaStateMode::Upstream => OlalaCache::new(c),
    };
    let (mut worst_rel, mut worst_kl) = (0.0_f64, 0.0_f64);
    let mut flips = Vec::new();
    let mut all = Vec::new();
    for (call, ids) in chunks.iter().enumerate() {
        let want = cpu_logits(reference, &mut cache, ids);
        let got = gpu.logits(ids).expect("invariant: session logits");
        worst_rel = worst_rel.max(relative_error(&got, &want).0);
        worst_kl = worst_kl.max(kl(&want, &got));
        if argmax(&want) != argmax(&got) {
            flips.push(call);
        }
        all.push(got);
    }
    eprintln!(
        "session {mode:?}: {} calls, logits rel={worst_rel:.3e}, max KL={worst_kl:.3e}, \
         argmax ≠ {flips:?}",
        chunks.len()
    );
    let mut failures = Vec::new();
    if worst_rel >= LOGITS_TOL || worst_kl >= KL_TOL || !flips.is_empty() {
        failures.push(format!(
            "{mode:?}: rel {worst_rel:.3e}, KL {worst_kl:.3e}, {flips:?}"
        ));
    }
    (failures, all)
}

/// Prefill of 5, decode, second prefill of 7, then decode up to `len`.
fn synthetic_chunks(len: usize, vocab: usize) -> Vec<Vec<usize>> {
    let ids: Vec<usize> = (0..len).map(|i| (i * 37 + 11) % vocab).collect();
    let mut chunks = vec![ids[..5].to_vec()];
    chunks.extend(ids[5..40].iter().map(|&t| vec![t]));
    chunks.push(ids[40..47].to_vec());
    chunks.extend(ids[47..].iter().map(|&t| vec![t]));
    chunks
}

fn check_synthetic(mode: OlalaStateMode) {
    let (reference, _) = mini();
    let c = reference.checkpoint().config.clone();
    let chunks = synthetic_chunks(300, c.vocab);
    assert!(c.window + 1 < 300 / 30, "KV ring too large for the test");
    let mut gpu = historical_session(&reference, mode);
    let (failures, first) = compare(&reference, &mut gpu, mode, &chunks);
    assert_eq!(gpu.position(), 300);
    gpu.reset().expect("invariant: reset");
    let again: Vec<Vec<f32>> = chunks
        .iter()
        .take(60)
        .map(|ids| gpu.logits(ids).expect("invariant: session logits"))
        .collect();
    assert!(
        again
            .iter()
            .zip(&first)
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())),
        "reset not reproduced bit for bit"
    );
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_exact_matches_cpu_reference_synthetic() {
    check_synthetic(OlalaStateMode::Exact);
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_upstream_matches_cpu_reference_synthetic() {
    check_synthetic(OlalaStateMode::Upstream);
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_generate_reuses_prefix_synthetic() {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let first = gpu
        .generate(&ids[..8], 6, &[], None, |_| true)
        .expect("invariant: generation");
    // Prefill 8 then 5 decode steps; the 6th token is not yet appended.
    assert_eq!(gpu.position(), 13);
    let mut turn = ids[..8].to_vec();
    turn.extend_from_slice(&first[..5]);
    turn.extend_from_slice(&ids[8..12]);
    gpu.generate(&turn, 3, &[], None, |_| true)
        .expect("invariant: generation");
    assert_eq!(gpu.position(), turn.len() + 2, "prefix not reused");
    // Prompt that does not extend the session: reset, like a cold start.
    let other = gpu
        .generate(&ids[3..9], 4, &[], None, |_| true)
        .expect("invariant: generation");
    let cold = session(&reference, OlalaStateMode::Upstream)
        .generate(&ids[3..9], 4, &[], None, |_| true)
        .expect("invariant: generation");
    assert_eq!(other, cold);
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_top_p_without_top_k_samples_full_vocab_synthetic() -> crate::Result<()> {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let prompt = &ids[..8];
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let logits = gpu.logits(prompt)?;
    let sampling = super::OlalaSampling {
        temperature: 10.0,
        top_p: 0.9,
        top_k: 0,
        seed: 1,
    };
    // A broad nucleus and the second draw put the oracle outside the GPU top 32.
    let mut rng = crate::DeterministicSampler::new(sampling.seed);
    rng.advance();
    let expected = crate::sample_token(&logits, sampling.temperature, sampling.top_p, &mut rng)?;
    let higher = logits.iter().filter(|&&x| x > logits[expected]).count();
    assert!(higher >= crate::metal_backend::MAX_SAMPLER_TOP_K);
    gpu.reset()?;
    assert_eq!(gpu.next_token(prompt, Some((sampling, 1)))?, expected);
    assert_eq!(gpu.position(), prompt.len());
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_rejects_before_dispatch_and_resets_after_failure_synthetic() {
    use super::session::OlalaSampling;
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let vocab = reference.checkpoint().config.vocab;
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let mut cold = session(&reference, OlalaStateMode::Upstream);
    gpu.next_token(&ids[..6], None).expect("invariant: prefill");
    cold.next_token(&ids[..6], None)
        .expect("invariant: prefill");
    // Out-of-vocabulary token at the end of the call, then top_k outside the GPU sampler:
    // refusal before any dispatch, state and position intact.
    let mut bad = ids[6..9].to_vec();
    bad.push(vocab);
    assert!(gpu.next_token(&bad, None).is_err());
    let sampling = OlalaSampling {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 64,
        seed: 1,
    };
    assert!(gpu.next_token(&ids[6..9], Some((sampling, 0))).is_err());
    assert_eq!(gpu.position(), 6);
    let got = gpu.logits(&ids[6..9]).expect("invariant: logits");
    let want = cold.logits(&ids[6..9]).expect("invariant: logits");
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "state modified by a refused call"
    );
    // Error during a call: dirty session, next call refused, then
    // `generate` restarts from zero instead of reusing the prefix.
    gpu.poison();
    assert!(gpu.next_token(&ids[9..10], None).is_err());
    let warm = gpu
        .generate(&ids[..12], 4, &[], None, |_| true)
        .expect("invariant: generation");
    let fresh = session(&reference, OlalaStateMode::Upstream)
        .generate(&ids[..12], 4, &[], None, |_| true)
        .expect("invariant: generation");
    assert_eq!(warm, fresh);
}

/// Logits (bits) of each call then the session states.
type Played = (Vec<Vec<u32>>, Vec<(String, Vec<u32>)>);

fn play_bits(gpu: &mut OlalaSession, calls: &[Vec<usize>], chunk: usize) -> Played {
    gpu.reset().expect("invariant: reset");
    gpu.set_chunk(chunk);
    let logits = calls
        .iter()
        .map(|ids| {
            gpu.logits(ids)
                .expect("invariant: session logits")
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect();
    (logits, gpu.snapshot().expect("invariant: states"))
}

/// Bit gaps between `got` and `want`, one per diverging call or state.
fn bit_diffs(label: &str, got: &Played, want: &Played) -> Vec<String> {
    let mut out = Vec::new();
    let mut check = |name: &str, a: &[u32], b: &[u32]| {
        let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
        if n > 0 || a.len() != b.len() {
            out.push(format!(
                "{label} {name}: {n} gaps / {} ({} against {})",
                b.len(),
                a.len(),
                b.len()
            ));
        }
    };
    for (call, (a, b)) in got.0.iter().zip(&want.0).enumerate() {
        check(&format!("logits call {call}"), a, b);
    }
    for ((name, a), (_, b)) in got.1.iter().zip(&want.1) {
        check(name, a, b);
    }
    out
}

/// Each call scenario, played in chunks of `chunks`, against the same
/// scenario token by token; returns the gaps.
fn chunked_vs_token(
    gpu: &mut OlalaSession,
    scenarios: &[Vec<Vec<usize>>],
    chunks: &[usize],
) -> Vec<String> {
    let mut failures = Vec::new();
    for (index, calls) in scenarios.iter().enumerate() {
        let want = play_bits(gpu, calls, 1);
        for &chunk in chunks {
            let got = play_bits(gpu, calls, chunk);
            let diffs = bit_diffs(&format!("scenario {index}, chunks {chunk}"), &got, &want);
            eprintln!(
                "scenario {index} ({} calls), chunks {chunk}: {} gaps",
                calls.len(),
                diffs.len()
            );
            failures.extend(diffs);
        }
    }
    failures
}

/// Prefill of one call per length, then decode of `decode` tokens.
fn length_scenarios(ids: &[usize], lengths: &[usize], decode: usize) -> Vec<Vec<Vec<usize>>> {
    lengths
        .iter()
        .map(|&len| {
            let mut calls = vec![ids[..len].to_vec()];
            calls.extend(ids[len..len + decode].iter().map(|&t| vec![t]));
            calls
        })
        .collect()
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_chunked_prefill_matches_token_by_token_synthetic() {
    check_chunk_boundaries();
}

pub(super) fn check_chunk_boundaries() {
    let (reference, _) = mini();
    let c = reference.checkpoint().config.clone();
    let ids: Vec<usize> = (0..400).map(|i| (i * 37 + 11) % c.vocab).collect();
    let mut scenarios = length_scenarios(&ids, &[1, 15, 16, 17, 300], 3);
    let mut calls = Vec::new();
    let mut start = 0;
    for len in [7, 9, 1, 33, 250, 1, 1, 1] {
        calls.push(ids[start..start + len].to_vec());
        start += len;
    }
    scenarios.push(calls);
    let mut failures = Vec::new();
    for mode in [OlalaStateMode::Exact, OlalaStateMode::Upstream] {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            mode,
            &MemoryGuard::disabled(),
            64,
            OlalaFast::EXACT,
        )
        .expect("invariant: Olala session");
        failures.extend(chunked_vs_token(&mut gpu, &scenarios, &[4, 16, 64]));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_chunked_prefill_matches_cpu_reference_synthetic() {
    let (reference, _) = mini();
    let c = reference.checkpoint().config.clone();
    let ids: Vec<usize> = (0..300).map(|i| (i * 37 + 11) % c.vocab).collect();
    let chunks = vec![
        ids[..17].to_vec(),
        ids[17..150].to_vec(),
        ids[150..151].to_vec(),
        ids[151..].to_vec(),
    ];
    let mut failures = Vec::new();
    for mode in [OlalaStateMode::Exact, OlalaStateMode::Upstream] {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            mode,
            &MemoryGuard::disabled(),
            16,
            OlalaFast::EXACT,
        )
        .expect("invariant: Olala session");
        failures.extend(compare(&reference, &mut gpu, mode, &chunks).0);
    }
    assert!(failures.is_empty(), "{failures:?}");
}

fn real_reference() -> OlalaReference {
    let ckpt = OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: weights");
    // Measurement tests follow SARAGOSSA_OLALA_QUANT like the chat loader.
    OlalaReference::new(match crate::runtime_flags::olala_quant_bits() {
        Some(bits) => ckpt.with_quant_bits(bits).expect("invariant: quant width"),
        None => ckpt,
    })
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GOLDEN"]
fn olala_session_upstream_matches_cpu_reference_real() {
    let reference = real_reference();
    let ids = crate::olala_ref::tests::Golden::open(
        &env_dir("SARAGOSSA_OLALA_GOLDEN").join("code.safetensors"),
    )
    .ids("ids");
    let mut chunks = vec![ids[..16].to_vec(), ids[16..20].to_vec()];
    chunks.extend(ids[20..].iter().map(|&t| vec![t]));
    // CPU parity holds for the E dispatch set; Xp is judged by KL, not by this tolerance.
    let mut gpu = OlalaSession::with_chunk(
        &reference,
        OlalaStateMode::Upstream,
        &MemoryGuard::disabled(),
        256,
        OlalaFast::BASELINE,
    )
    .expect("invariant: Olala session");
    let (failures, _) = compare(&reference, &mut gpu, OlalaStateMode::Upstream, &chunks);
    assert!(failures.is_empty(), "{failures:?}");
}

/// Prompts and 32-token greedy of the OVH BF16 llama.cpp fork.
fn llamacpp_cases() -> Vec<(String, Vec<usize>, Vec<usize>)> {
    let path = env_dir("SARAGOSSA_OLALA_GREEDY");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("invariant: readable greedy.json"))
            .expect("invariant: greedy.json");
    let ids = |v: &serde_json::Value| -> Vec<usize> {
        v.as_array()
            .expect("invariant: list")
            .iter()
            .map(|x| x.as_u64().expect("invariant: id") as usize)
            .collect()
    };
    json["cases"]
        .as_object()
        .expect("invariant: cas")
        .iter()
        .map(|(name, case)| (name.clone(), ids(&case["ids"]), ids(&case["greedy"])))
        .collect()
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_session_greedy_matches_llamacpp_real() {
    let reference = real_reference();
    let mut gpu = historical_session(&reference, OlalaStateMode::Upstream);
    let mut failures = Vec::new();
    for (name, prompt, want) in llamacpp_cases() {
        gpu.reset().expect("invariant: reset");
        let got = gpu
            .generate(&prompt, want.len(), &[], None, |_| true)
            .expect("invariant: generation");
        let first = got.iter().zip(&want).position(|(a, b)| a != b);
        eprintln!("{name}: first gap {first:?}\n  session {got:?}\n  llama.cpp {want:?}");
        if got != want {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Real text: prompts and greedy of the llama.cpp fork laid end to end.
pub(super) fn real_text() -> Vec<usize> {
    llamacpp_cases()
        .into_iter()
        .flat_map(|(_, prompt, greedy)| prompt.into_iter().chain(greedy))
        .collect()
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_session_chunked_prefill_matches_token_by_token_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(310).collect();
    let scenarios = length_scenarios(&text, &[1, 15, 16, 17, 300], 2);
    let mut gpu = OlalaSession::with_chunk(
        &reference,
        OlalaStateMode::Upstream,
        &MemoryGuard::disabled(),
        256,
        OlalaFast::EXACT,
    )
    .expect("invariant: Olala session");
    let failures = chunked_vs_token(&mut gpu, &scenarios, &[16, 256]);
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "bf16 weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_session_chunked_prefill_1024_matches_token_by_token_real() -> crate::Result<()> {
    const PREFIX: usize = 7;
    let text: Vec<_> = real_text()
        .into_iter()
        .cycle()
        .take(PREFIX + 2049 + 2)
        .collect();
    let guard = MemoryGuard::process();
    for fast in [OlalaFast::EXACT, OlalaFast::BASELINE] {
        let mut ckpt = OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR"))?;
        assert!(!ckpt
            .tensor_shapes()
            .any(|(name, _)| ckpt.is_quantized(name)));
        // Offset E's full chunks so the second one crosses the ring end.
        let prefix = if fast == OlalaFast::BASELINE {
            ckpt.config.window = 1024;
            PREFIX
        } else {
            0
        };
        let mut scenarios = length_scenarios(&text[prefix..], &[1025, 2049], 2);
        if prefix > 0 {
            for calls in &mut scenarios {
                calls.insert(0, text[..prefix].to_vec());
            }
        }
        let reference = OlalaReference::new(ckpt);
        let mut gpu =
            OlalaSession::with_chunk(&reference, OlalaStateMode::Upstream, &guard, 1024, fast)?;
        // Even the first full chunk must split the ordered attention pass.
        let v = &gpu.blocks.v;
        assert_eq!(v.rows, 1024);
        assert_attention_route(&gpu, fast);
        assert!(matches!(
            v.kernels.attention,
            super::Attention::Ordered { score_words, .. }
                if v.rows * v.layout.heads * v.rows > score_words
        ));
        eprintln!("bit oracle {fast:?}, window={}, ring={}", v.window, v.ring);
        let failures = if fast == OlalaFast::EXACT {
            chunked_vs_token(&mut gpu, &scenarios, &[1024])
        } else {
            assert_eq!(v.ring, 2048);
            let layers = v.layers.len();
            let failures = chunked_vs_token(&mut gpu, &scenarios, &[256, 1024]);
            assert_eq!(gpu.blocks.v.max_wrapping_rows, 1024);
            let full_passes = |rows: usize| {
                layers
                    * scenarios
                        .iter()
                        .flatten()
                        .map(|ids| ids.len() / rows)
                        .sum::<usize>()
            };
            assert_eq!(gpu.blocks.moe.direct_256.get(), full_passes(256));
            assert_eq!(gpu.blocks.moe.grouped_seq_1024.get(), full_passes(1024));
            failures
        };
        assert!(failures.is_empty(), "{fast:?}: {failures:#?}");
    }
    Ok(())
}

/// Logits of each call of each scenario (session reset before
/// each scenario, chunks of `chunk`).
fn scenario_logits(
    gpu: &mut OlalaSession,
    scenarios: &[Vec<Vec<usize>>],
    chunk: usize,
) -> Vec<Vec<Vec<f32>>> {
    gpu.set_chunk(chunk);
    scenarios
        .iter()
        .map(|calls| {
            gpu.reset().expect("invariant: reset");
            calls
                .iter()
                .map(|ids| gpu.logits(ids).expect("invariant: session logits"))
                .collect()
        })
        .collect()
}

/// Thresholds of the fast-against-exact gap.
#[derive(Clone, Copy, PartialEq)]
enum Tol {
    /// Measurement only.
    None,
    /// Per-prefix target for the isolated precise NAX smokes.
    PreciseSmoke,
    /// v1: at each call KL < 1e-4, logits < 5e-2, identical argmax.
    PerCall,
    /// v2: at each call KL < 5e-3, per-scenario mean < 1e-4, identical argmax
    /// outside near-ties (exact top-2 margin < 1e-2, reported).
    Routing,
}

/// Maximum mean KL per scenario for the precise prefill smokes.
const KL_MEAN_TOL_PRECISE: f64 = 1.0e-3;
/// Maximum KL per call (v2).
const KL_CALL_TOL_V2: f64 = 5.0e-3;
/// Maximum mean KL of a scenario (v2).
const KL_MEAN_TOL_V2: f64 = 1.0e-4;
/// Top-2 margin of the exact logits below which a different argmax is a
/// near-tie (v2).
const NEAR_TIE: f32 = 1.0e-2;

/// Gap of `got` to `want` (logits per scenario and call): prints max and mean KL,
/// max relative error and each different argmax with the top-2 margin
/// of `want`; returns the failures against the thresholds `tol`.
fn drift(label: &str, want: &[Vec<Vec<f32>>], got: &[Vec<Vec<f32>>], tol: Tol) -> Vec<String> {
    let mut failures = Vec::new();
    assert_eq!(want.len(), got.len(), "{label}: scenarios");
    assert!(!want.is_empty(), "{label}: no scenarios");
    for (index, (w, g)) in want.iter().zip(got).enumerate() {
        assert_eq!(w.len(), g.len(), "{label}: scenario {index} calls");
        assert!(!w.is_empty(), "{label}: empty scenario {index}");
        let (mut rel, mut worst, mut sum) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut flips = Vec::new();
        for (call, (a, b)) in w.iter().zip(g).enumerate() {
            assert_eq!(a.len(), b.len(), "{label}: scenario {index} call {call}");
            assert!(
                a.len() >= 2 && a.iter().chain(b).all(|x| x.is_finite()),
                "{label}: invalid logits in scenario {index} call {call}"
            );
            let error = relative_error(b, a).0;
            let k = kl(a, b);
            assert!(
                error.is_finite() && k.is_finite(),
                "{label}: invalid metrics in scenario {index} call {call}"
            );
            rel = rel.max(error);
            worst = worst.max(k);
            sum += k;
            if argmax(a) != argmax(b) {
                let mut sorted = a.clone();
                sorted.sort_by(|x, y| y.total_cmp(x));
                flips.push((call, argmax(a), argmax(b), sorted[0] - sorted[1]));
            }
        }
        let mean = sum / w.len() as f64;
        assert!(
            mean.is_finite(),
            "{label}: invalid mean in scenario {index}"
        );
        eprintln!(
            "  {label}, scenario {index}: logits rel={rel:.3e}, max KL={worst:.3e}, \
             mean={mean:.3e}, argmax ≠ (call, exact, fast, margin) {flips:?}"
        );
        let failed = match tol {
            Tol::None => false,
            Tol::PreciseSmoke => mean > KL_MEAN_TOL_PRECISE,
            Tol::PerCall => rel >= LOGITS_TOL || worst >= KL_TOL || !flips.is_empty(),
            Tol::Routing => {
                worst >= KL_CALL_TOL_V2
                    || mean >= KL_MEAN_TOL_V2
                    || flips.iter().any(|f| f.3 >= NEAR_TIE)
            }
        };
        if failed {
            failures.push(format!(
                "{label}, scenario {index}: rel {rel:.3e}, KL {worst:.3e}, mean \
                 {mean:.3e}, {flips:?}"
            ));
        }
    }
    failures
}

#[test]
#[should_panic(expected = "invalid logits")]
fn drift_rejects_non_finite_logits() {
    drift(
        "probe",
        &[vec![vec![0.0, 1.0]]],
        &[vec![vec![f32::NAN, 1.0]]],
        Tol::PerCall,
    );
}

#[test]
#[should_panic(expected = "scenario 0 calls")]
fn drift_rejects_missing_calls() {
    drift("probe", &[vec![vec![0.0, 1.0]]], &[vec![]], Tol::PerCall);
}

#[test]
fn olala_tiled_smoke_checks_each_scenario_mean() {
    let uniform = vec![1.0, 1.0];
    let want = vec![vec![uniform.clone(), uniform.clone()]; 2];
    // KL(uniform || softmax([1.1, 1])) is about 1.25e-3. One such
    // call in two passes, two such calls fail even if the global mean passes.
    let shifted = vec![1.1, 1.0];
    let got = vec![
        vec![uniform, shifted.clone()],
        vec![shifted.clone(), shifted],
    ];
    let failures = drift("probe", &want, &got, Tol::PreciseSmoke);
    assert_eq!(failures.len(), 1);
    assert!(failures[0].contains("scenario 1"));
}

/// Levers `configs` against exact kernels over `scenarios` (upstream mode),
/// in chunks of `chunk` then token by token, and noise floor of the upstream
/// states; prints the verdict of each configuration and requires
/// [`OlalaFast::BASELINE`] and, for per-call checks, [`OlalaFast::XP`].
fn fast_vs_exact(
    reference: &OlalaReference,
    scenarios: &[Vec<Vec<usize>>],
    chunk: usize,
    tol: Tol,
    configs: &[(&str, OlalaFast)],
) {
    let guard = MemoryGuard::disabled();
    let open = |mode, fast| {
        OlalaSession::with_chunk(reference, mode, &guard, chunk, fast)
            .expect("invariant: Olala session")
    };
    let mut exact = open(OlalaStateMode::Upstream, OlalaFast::EXACT);
    let want = scenario_logits(&mut exact, scenarios, chunk);
    drop(exact);
    let mut floor = open(OlalaStateMode::Exact, OlalaFast::EXACT);
    let exact_states = scenario_logits(&mut floor, scenarios, chunk);
    drop(floor);
    drift(
        "floor: exact states against upstream",
        &want,
        &exact_states,
        Tol::None,
    );
    let mut verdicts = Vec::new();
    for &(name, config) in configs {
        let mut fast = open(OlalaStateMode::Upstream, config);
        let mut failures = drift(
            &format!("{name} against exact, chunks {chunk}"),
            &want,
            &scenario_logits(&mut fast, scenarios, chunk),
            tol,
        );
        failures.extend(drift(
            &format!("{name} token by token against exact"),
            &want,
            &scenario_logits(&mut fast, scenarios, 1),
            tol,
        ));
        eprintln!("verdict {name}: {} failures", failures.len());
        verdicts.push((config, failures));
    }
    assert!(verdicts
        .iter()
        .any(|(config, _)| *config == OlalaFast::BASELINE));
    if tol == Tol::PerCall {
        assert!(
            verdicts.iter().any(|(config, _)| *config == OlalaFast::XP),
            "missing required Xp comparison"
        );
    }
    let failures: Vec<&String> = verdicts
        .iter()
        .filter(|(config, _)| {
            *config == OlalaFast::BASELINE || (tol == Tol::PerCall && *config == OlalaFast::XP)
        })
        .flat_map(|(_, f)| f)
        .collect();
    assert!(failures.is_empty(), "required fast arms: {failures:#?}");
}

#[test]
fn olala_online_attention_session_synthetic() -> crate::Result<()> {
    if crate::test_support::require_metal_device().is_none() {
        return Ok(());
    }
    let (reference, golden) = mini();
    // Five-row chunks over an eight-position lookback. The 17-token
    // prefill wraps the ring before the three single-row calls.
    let scenarios = length_scenarios(&golden.ids("ids"), &[7, 8, 9, 17], 3);
    let run = |fast: OlalaFast| -> crate::Result<_> {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            5,
            fast,
        )?;
        assert_attention_route(&gpu, fast);
        let logits = scenario_logits(&mut gpu, &scenarios, 5);
        assert!(logits.iter().flatten().flatten().all(|v| v.is_finite()));
        Ok(logits)
    };
    let want = run(OlalaFast::EXACT)?;
    let got = run(OlalaFast::BASELINE_ATTENTION)?;
    let failures = drift("online attention", &want, &got, Tol::PerCall);
    assert!(failures.is_empty(), "{failures:?}");
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_attention_tiled_matches_exact_synthetic() -> crate::Result<()> {
    let (reference, _) = mini();
    let c = &reference.checkpoint().config;
    let ids: Vec<_> = (0..70).map(|i| (i * 37 + 11) % c.vocab).collect();
    // W=8, BQ=32. Cross each edge, including a one-row final chunk,
    // and continue decoding after the ring has wrapped several times.
    let lengths = [7, 8, 9, 31, 32, 33, 34, 67];
    let scenarios = length_scenarios(&ids, &lengths, 3);
    for chunk in [5, 33] {
        let run = |fast| -> crate::Result<_> {
            let mut gpu = OlalaSession::with_chunk(
                &reference,
                OlalaStateMode::Upstream,
                &MemoryGuard::disabled(),
                chunk,
                fast,
            )?;
            assert_attention_route(&gpu, fast);
            let logits = scenario_logits(&mut gpu, &scenarios, chunk);
            assert!(logits.iter().flatten().flatten().all(|v| v.is_finite()));
            if let Some(op) = &gpu.blocks.v.kernels.tiled {
                let layers = gpu.blocks.v.layers.iter().flatten().count();
                let chunks: usize = lengths
                    .iter()
                    .map(|n| n / chunk + usize::from(n % chunk > 1))
                    .sum();
                assert!(layers > 0);
                assert_eq!(op.dispatches(), (layers * chunks, 0));
            }
            Ok(logits)
        };
        let want = run(OlalaFast::EXACT)?;
        let got = run(OlalaFast::BASELINE_ATTENTION_TILED)?;
        let failures = drift("tiled attention", &want, &got, Tol::PerCall);
        assert!(failures.is_empty(), "chunk {chunk}: {failures:?}");
    }
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_fast_matches_exact_synthetic() {
    let (reference, _) = mini();
    let c = reference.checkpoint().config.clone();
    let ids: Vec<usize> = (0..310).map(|i| (i * 37 + 11) % c.vocab).collect();
    fast_vs_exact(
        &reference,
        &length_scenarios(&ids, &[1, 15, 17, 300], 3),
        16,
        Tol::PerCall,
        &[
            ("all", OlalaFast::ALL),
            ("E", OlalaFast::BASELINE),
            ("Xp", OlalaFast::XP),
        ],
    );
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_session_fast_matches_exact_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(5200).collect();
    let mut scenarios = length_scenarios(&text, &[17, 300, 4096], 16);
    // New scenarios (v2): same text shifted by 1000 tokens.
    scenarios.extend(length_scenarios(&text[1000..], &[17, 300, 1000, 4096], 16));
    let only = |weights, attention| OlalaFast {
        weights,
        attention,
        ..OlalaFast::EXACT
    };
    fast_vs_exact(
        &reference,
        &scenarios,
        256,
        Tol::Routing,
        &[
            ("weights", only(true, false)),
            ("attention", only(false, true)),
            ("reductions", OlalaFast::REDUCTIONS),
            ("all", OlalaFast::ALL),
            ("E", OlalaFast::BASELINE),
            ("Xp", OlalaFast::XP),
        ],
    );
}

/// Reorganizations (`reorg`) against the same configuration without them, bit for bit:
/// logits of each call and states, each scenario in chunks of `chunk`
/// then token by token.
fn reorg_bits(reference: &OlalaReference, scenarios: &[Vec<Vec<usize>>], chunk: usize) {
    let guard = MemoryGuard::disabled();
    let mut failures = Vec::new();
    for base in [
        OlalaFast::EXACT,
        OlalaFast {
            weights: true,
            ..OlalaFast::EXACT
        },
    ] {
        let open = |fast| {
            OlalaSession::with_chunk(reference, OlalaStateMode::Upstream, &guard, chunk, fast)
                .expect("invariant: Olala session")
        };
        let mut want_gpu = open(base);
        let mut got_gpu = open(OlalaFast {
            reorg: true,
            ..base
        });
        for (index, calls) in scenarios.iter().enumerate() {
            for c in [chunk, 1] {
                let want = play_bits(&mut want_gpu, calls, c);
                let got = play_bits(&mut got_gpu, calls, c);
                let diffs = bit_diffs(
                    &format!("weights {}, scenario {index}, chunks {c}", base.weights),
                    &got,
                    &want,
                );
                eprintln!(
                    "reorganizations, weights {}, scenario {index}, chunks {c}: {} gaps",
                    base.weights,
                    diffs.len()
                );
                failures.extend(diffs);
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "Metal GPU, synthetic weights"]
fn olala_session_reorg_matches_bits_synthetic() {
    let (reference, _) = mini();
    let c = reference.checkpoint().config.clone();
    let ids: Vec<usize> = (0..310).map(|i| (i * 37 + 11) % c.vocab).collect();
    reorg_bits(
        &reference,
        &length_scenarios(&ids, &[1, 15, 17, 300], 3),
        16,
    );
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_session_reorg_matches_bits_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(1400).collect();
    let mut scenarios = length_scenarios(&text, &[1, 17, 300], 4);
    scenarios.extend(length_scenarios(&text[300..], &[1000], 4));
    reorg_bits(&reference, &scenarios, 256);
}

/// One flip per (layer, token) whose sorted expert IDs differ. The last
/// weight word is the biased score gap at the top-k boundary.
#[derive(Debug, PartialEq)]
struct RouteStats {
    flips: usize,
    min_exact: f32,
    min_candidate: f32,
    first_flip: Option<(usize, usize, f32, f32)>,
}

fn decode_route_stats(exact: &[u32], candidate: &[u32], tokens: usize, k: usize) -> RouteStats {
    let layer_words = tokens * (2 * k + 1);
    assert_eq!(exact.len(), candidate.len());
    assert!(!exact.is_empty() && exact.len().is_multiple_of(layer_words));
    let mut stats = RouteStats {
        flips: 0,
        min_exact: f32::INFINITY,
        min_candidate: f32::INFINITY,
        first_flip: None,
    };
    // Visit tokens first so the first flip is in execution order.
    for token in 0..tokens {
        for (layer, (a, b)) in exact
            .chunks_exact(layer_words)
            .zip(candidate.chunks_exact(layer_words))
            .enumerate()
        {
            let (a_ids, a_weights) = a.split_at(tokens * k);
            let (b_ids, b_weights) = b.split_at(tokens * k);
            let margin = token * (k + 1) + k;
            let (ma, mb) = (
                f32::from_bits(a_weights[margin]),
                f32::from_bits(b_weights[margin]),
            );
            assert!(ma.is_finite() && mb.is_finite() && ma >= 0.0 && mb >= 0.0);
            stats.min_exact = stats.min_exact.min(ma);
            stats.min_candidate = stats.min_candidate.min(mb);
            let ids = token * k..(token + 1) * k;
            if a_ids[ids.clone()] != b_ids[ids] {
                stats.flips += 1;
                stats.first_flip.get_or_insert((layer, token, ma, mb));
            }
        }
    }
    stats
}

#[test]
fn olala_decode_route_stats_count_sets_and_read_biased_margins() {
    // Two layers, two tokens, k=2. Weight changes alone are not flips.
    let layer = [
        1,
        3,
        2,
        4,
        0,
        0,
        0.5_f32.to_bits(),
        0,
        0,
        0.25_f32.to_bits(),
    ];
    let exact = [layer, layer].concat();
    let mut candidate = exact.clone();
    candidate[4] = 0.75_f32.to_bits();
    candidate[3] = 5; // layer 0, token 1
    candidate[11] = 5; // layer 1, token 0 comes first
    candidate[16] = 0.0_f32.to_bits();
    assert_eq!(
        decode_route_stats(&exact, &candidate, 2, 2),
        RouteStats {
            flips: 2,
            min_exact: 0.25,
            min_candidate: 0.0,
            first_flip: Some((1, 0, 0.5, 0.0)),
        }
    );
}

/// Compare useful rows with the number of 16-row fragments actually needed.
/// Only inspect a completed diagnostic capture, outside the timed path.
fn report_expert_tiles(routes: &[u32], tokens: usize, k: usize, experts: usize, chunk: usize) {
    use crate::metal_backend::MOE_COOP_TILE_M;
    let mut histogram = [0_usize; 4];
    let mut slots = 0;
    let mut tiles = 0;
    for layer in routes.chunks_exact(tokens * (2 * k + 1)) {
        for ids in layer[..tokens * k].chunks(chunk * k) {
            let mut counts = vec![0_usize; experts];
            for &id in ids {
                counts[id as usize] += 1;
            }
            for n in counts {
                histogram[n.div_ceil(8).min(3)] += 1;
                slots += n;
                tiles += n.div_ceil(MOE_COOP_TILE_M);
            }
        }
    }
    let padded = tiles * MOE_COOP_TILE_M;
    eprintln!(
        "  expert slots per chunk (0, 1-8, 9-16, 17+): {histogram:?}, BM{MOE_COOP_TILE_M} fill {slots}/{padded} ({:.1}%)",
        100.0 * slots as f64 / padded as f64,
    );
}

/// Diagnostic KL(exact || candidate) on three 512-token prefixes,
/// each followed by eight teacher-forced tokens. This is an isolated diagnostic.
fn lever_kl_smoke(candidate: OlalaFast, label: &str) {
    const CHUNK: usize = 256;
    // The development corpus includes several lengths of the same text.
    let mut seen = std::collections::HashSet::new();
    let scenarios: Vec<_> = super::corpus_tests::development_prompts()
        .filter(|ids| ids.len() >= 520 && seen.insert(ids[..512].to_vec()))
        .take(3)
        .flat_map(|ids| length_scenarios(&ids, &[512], 8))
        .collect();
    assert_eq!(scenarios.len(), 3);
    let reference = real_reference();
    let decode_only = candidate.geodesic || candidate.router || candidate.experts;
    let run = |fast| {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            CHUNK,
            fast,
        )
        .expect("invariant: Olala session");
        assert_attention_route(&gpu, fast);
        assert_eq!(gpu.blocks.v.layers.iter().flatten().count(), 7);
        let before = gpu.blocks.v.executor.linear_by_quant_shape_dispatches();
        let split_before = gpu.blocks.v.executor.linear_precise_dispatches();
        let mut routes = Vec::new();
        let mut logits = Vec::new();
        for calls in &scenarios {
            gpu.reset().expect("invariant: reset");
            let before_prefill = gpu.blocks.moe.grouped_products.get();
            let precise_before = gpu.blocks.moe.grouped_precise.get();
            if fast.grouped_experts.is_some() {
                gpu.blocks.moe.capture_routes(calls[0].len());
            }
            let mut steps = vec![gpu.logits(&calls[0]).expect("invariant: prefill")];
            let after_prefill = gpu.blocks.moe.grouped_products.get();
            // Two 256-row chunks, two expert products per layer. A missing
            // MPP pipeline must fail the probe rather than report zero KL.
            let expected = if fast.grouped_experts.is_some() {
                let c = &reference.checkpoint().config;
                let prefill = gpu
                    .blocks
                    .moe
                    .take_routes()
                    .expect("invariant: prefill routes");
                report_expert_tiles(&prefill, calls[0].len(), c.top_k, c.experts, CHUNK);
                2 * calls[0].len().div_ceil(CHUNK) * c.layer_kinds.len()
            } else {
                0
            };
            assert_eq!(after_prefill - before_prefill, expected, "{fast:?}");
            let precise = gpu.blocks.moe.grouped_precise.get() - precise_before;
            assert_eq!(
                precise,
                if fast.grouped_experts == Some(TiledPrecision::Precise) {
                    expected
                } else {
                    0
                }
            );
            // Capture on the ordinary, unsplit command buffer. The prompt
            // must not dilute the single-row flip rate or minimum margin.
            gpu.blocks.moe.capture_routes(calls.len() - 1);
            for ids in &calls[1..] {
                assert_eq!(ids.len(), 1);
                steps.push(gpu.logits(ids).expect("invariant: decode"));
            }
            assert_eq!(gpu.blocks.moe.grouped_products.get(), after_prefill);
            routes.push(gpu.blocks.moe.take_routes().expect("invariant: routes"));
            logits.push(steps);
        }
        let count = gpu.blocks.v.executor.linear_by_quant_shape_dispatches() - before;
        let split = gpu.blocks.v.executor.linear_precise_dispatches() - split_before;
        let expected = scenarios.len() * 2 * reference.checkpoint().config.layer_kinds.len() * 6;
        assert_eq!(
            count,
            if fast.linear.is_some() { expected } else { 0 },
            "{fast:?}"
        );
        assert_eq!(
            split,
            if fast.linear == Some(TiledPrecision::Precise) {
                count
            } else {
                0
            }
        );
        eprintln!(
            "{fast:?}: linear {count} ({split} precise), grouped {} ({} precise)",
            gpu.blocks.moe.grouped_products.get(),
            gpu.blocks.moe.grouped_precise.get()
        );
        if let Some(op) = &gpu.blocks.v.kernels.tiled {
            let (steel, nax) = op.dispatches();
            // Two prefill chunks per prompt, all seven mixers, no decode.
            assert_eq!(steel + nax, scenarios.len() * 2 * 7);
            eprintln!("{label}: {steel} Steel and {nax} NAX attention dispatches");
            if op.precision == TiledPrecision::Precise
                && crate::runtime_flags::prefill_attn_nax_enabled()
            {
                assert_eq!(
                    steel, 0,
                    "the split-P smoke requires NAX, use SARAGOSSA_RUST_PREFILL_ATTN_NAX=0 for the Steel control"
                );
            }
        }
        // Two 256-row chunks per prompt, 29 M layers. A fallback or a
        // single-row dispatch must not pass as a scan measurement.
        let scans = if fast.scan {
            scenarios.len() * 2 * 29
        } else {
            0
        };
        assert_eq!(gpu.blocks.m.tiled_dispatches, scans, "{fast:?}");
        assert!(logits.iter().flatten().flatten().all(|v| v.is_finite()));
        (logits, routes)
    };
    let (mut want, exact_routes) = run(OlalaFast::EXACT);
    let (mut got, candidate_routes) = run(candidate);
    let config = &reference.checkpoint().config;
    for (i, calls) in scenarios.iter().enumerate() {
        let tokens = calls.len() - 1;
        let stats =
            decode_route_stats(&exact_routes[i], &candidate_routes[i], tokens, config.top_k);
        eprintln!(
            "  {label}, scenario {i}: decode route flips={}/{}, min top-k margin \
             exact={:.3e} candidate={:.3e}, first flip (layer, token, exact margin, candidate margin) {:?}",
            stats.flips, tokens * config.layer_kinds.len(), stats.min_exact, stats.min_candidate, stats.first_flip
        );
        if decode_only {
            // Check the unchanged multi-row prefill separately. Only the
            // eight calls that actually use the lever contribute to KL.
            let (a, b) = (want[i].remove(0), got[i].remove(0));
            assert!(
                a.iter()
                    .map(|x| x.to_bits())
                    .eq(b.iter().map(|x| x.to_bits())),
                "{label}: prefill drift in scenario {i}"
            );
        }
    }
    let tol = if [
        candidate.attention_tiled,
        candidate.linear,
        candidate.grouped_experts,
    ]
    .contains(&Some(TiledPrecision::Precise))
    {
        Tol::PreciseSmoke
    } else {
        Tol::None
    };
    let failures = drift(label, &want, &got, tol);
    assert!(failures.is_empty(), "{failures:?}");
}

fn assert_attention_route(gpu: &OlalaSession, fast: OlalaFast) {
    let v = &gpu.blocks.v;
    // Both the mini and real models have a tiled specialization. A silent
    // fallback would invalidate the isolated KL and timing measurements.
    assert_eq!(
        v.kernels.tiled.as_ref().map(|op| op.precision),
        fast.attention_tiled.filter(|_| v.rows > 1),
        "{fast:?}"
    );
    assert_eq!(
        matches!(gpu.blocks.v.kernels.attention, super::Attention::Online(_)),
        fast.attention,
        "{fast:?}"
    );
}

#[test]
#[ignore = "NAX GPU, real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CORPUS"]
fn olala_session_linear_kl_smoke_real() {
    let precision = crate::runtime_flags::olala_fast_linear().unwrap_or(TiledPrecision::DEFAULT);
    lever_kl_smoke(
        OlalaFast {
            linear: Some(precision),
            ..OlalaFast::BASELINE
        },
        &format!("E + linear ({precision:?}) against exact"),
    );
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CORPUS"]
fn olala_session_attention_kl_smoke_real() {
    lever_kl_smoke(OlalaFast::BASELINE_ATTENTION, "E + attention against exact");
}

#[test]
#[ignore = "NAX GPU, real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CORPUS"]
fn olala_session_grouped_experts_kl_smoke_real() {
    let precision =
        crate::runtime_flags::olala_fast_grouped_experts().unwrap_or(TiledPrecision::DEFAULT);
    lever_kl_smoke(
        OlalaFast {
            grouped_experts: Some(precision),
            ..OlalaFast::BASELINE
        },
        &format!("E + grouped experts ({precision:?}) against exact"),
    );
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CORPUS"]
fn olala_session_attention_tiled_kl_smoke_real() {
    // Isolate this lever even when the serving profile also selects linear,
    // online decode or MoE. Only read the tiled precision for the A/B.
    let precision =
        crate::runtime_flags::olala_fast_attention_tiled().unwrap_or(TiledPrecision::DEFAULT);
    lever_kl_smoke(
        OlalaFast {
            attention_tiled: Some(precision),
            ..OlalaFast::BASELINE
        },
        &format!("E + tiled attention ({precision:?}) against exact"),
    );
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CORPUS"]
fn olala_session_scan_kl_smoke_real() {
    lever_kl_smoke(OlalaFast::BASELINE_SCAN, "E + scan against exact");
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CORPUS"]
fn olala_session_geodesic_kl_smoke_real() {
    lever_kl_smoke(
        OlalaFast {
            geodesic: true,
            ..OlalaFast::BASELINE
        },
        "E + geodesic against exact",
    );
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CORPUS"]
fn olala_session_router_kl_smoke_real() {
    lever_kl_smoke(
        OlalaFast {
            router: true,
            ..OlalaFast::BASELINE
        },
        "E + router against exact",
    );
}

#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CORPUS"]
fn olala_session_experts_kl_smoke_real() {
    lever_kl_smoke(
        OlalaFast {
            experts: true,
            ..OlalaFast::BASELINE
        },
        "E + experts against exact",
    );
}

/// Measurement without threshold: gap of each fast lever alone to the exact kernels
/// (upstream mode, prefill of 300 and 4096 tokens then 16 tokens), to
/// attribute the drift.
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY; measurement"]
fn olala_session_fast_levers_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(4112).collect();
    let scenarios = length_scenarios(&text, &[300, 4096], 16);
    let guard = MemoryGuard::disabled();
    let open = |fast| {
        OlalaSession::with_chunk(&reference, OlalaStateMode::Upstream, &guard, 256, fast)
            .expect("invariant: Olala session")
    };
    let want = scenario_logits(&mut open(OlalaFast::EXACT), &scenarios, 256);
    let again = scenario_logits(&mut open(OlalaFast::EXACT), &scenarios, 256);
    drift("exact replayed", &want, &again, Tol::None);
    for (name, fast) in [
        (
            "bf16 weights",
            OlalaFast {
                weights: true,
                ..OlalaFast::EXACT
            },
        ),
        (
            "attention",
            OlalaFast {
                attention: true,
                ..OlalaFast::EXACT
            },
        ),
        ("reductions", OlalaFast::REDUCTIONS),
        ("E + linear", OlalaFast::BASELINE_LINEAR),
        ("all", OlalaFast::ALL),
    ] {
        let got = scenario_logits(&mut open(fast), &scenarios, 256);
        drift(name, &want, &got, Tol::None);
    }
}

/// Measurement without threshold: call most apart between exact and fast kernels
/// (prefill of 300 tokens then 16 of decode), KL of each call and, at
/// decode calls, first layer whose routing differs with the router
/// margins on both sides.
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY; measurement"]
fn olala_session_fast_route_flips_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(316).collect();
    let calls = &length_scenarios(&text, &[300], 16)[0];
    let guard = MemoryGuard::disabled();
    let open = |fast| {
        OlalaSession::with_chunk(&reference, OlalaStateMode::Upstream, &guard, 256, fast)
            .expect("invariant: Olala session")
    };
    let scenarios = vec![calls.clone()];
    let want = scenario_logits(&mut open(OlalaFast::EXACT), &scenarios, 256);
    let got = scenario_logits(&mut open(OlalaFast::ALL), &scenarios, 256);
    for (call, (a, b)) in want[0].iter().zip(&got[0]).enumerate() {
        eprintln!("call {call}: KL {:.3e}", kl(a, b));
    }
    let routes = |fast| {
        let mut gpu = open(fast);
        let mut acc = std::collections::BTreeMap::new();
        calls
            .iter()
            .map(|ids| {
                gpu.blocks.trace_routes = Some(Vec::new());
                gpu.profile(ids, &mut acc).expect("invariant: call");
                gpu.blocks.trace_routes.take().expect("invariant: routes")
            })
            .collect::<Vec<_>>()
    };
    let (exact, fast) = (routes(OlalaFast::EXACT), routes(OlalaFast::ALL));
    for (call, (e, f)) in exact.iter().zip(&fast).enumerate().skip(1) {
        if let Some(layer) = e.iter().zip(f).position(|(x, y)| x.0 != y.0) {
            eprintln!(
                "call {call}: layer {layer}, exact {:?} margin {:.3e}, fast {:?} margin {:.3e}",
                e[layer].0, e[layer].1, f[layer].0, f[layer].1
            );
        }
    }
}

/// Measurement without threshold: GPU budget per stage (embed, V, M, MoE, lm_head), one
/// command buffer per stage, of the prefill then of 32 decode tokens after a
/// context of 512 then 4096 tokens. The grouped control differs from
/// E only in the prefill dispatch of MoE.3 and MoE.4.
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY; measurement"]
fn olala_session_segment_profile_real() {
    segment_profile(
        &real_reference(),
        // Preserve the historical E Direct versus forced grouped comparison.
        256,
        &[
            ("exact", OlalaFast::EXACT, false),
            ("E", OlalaFast::BASELINE, false),
            ("Xp", OlalaFast::XP, false),
            ("E-grouped", OlalaFast::BASELINE, true),
            ("all", OlalaFast::ALL, false),
        ],
    );
}

/// Run a single arm through the same flags as a serving session, so that
/// each SARAGOSSA_OLALA_FAST_* switch can be profiled in isolation.
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY; measurement"]
fn olala_session_configured_profile_real() {
    let reference = real_reference();
    let fast = OlalaFast::from_flags(reference.checkpoint().quant_bits().is_some());
    eprintln!("configured: {fast:?}");
    // The configured profile follows the serving chunk, including overrides.
    segment_profile(
        &reference,
        crate::runtime_flags::olala_prefill_chunk_tokens(),
        &[("configured", fast, false)],
    );
}

fn segment_profile(reference: &OlalaReference, chunk: usize, configs: &[(&str, OlalaFast, bool)]) {
    let text = real_text();
    let decode = 32;
    let show = |what: &str, acc: &std::collections::BTreeMap<&'static str, u64>, per: f64| {
        let total: u64 = acc
            .iter()
            .filter(|(k, _)| !k.contains('.'))
            .map(|(_, v)| v)
            .sum();
        let parts: Vec<String> = acc
            .iter()
            .map(|(k, v)| {
                format!(
                    "{k} {:.3} ms ({:.1} %)",
                    *v as f64 / 1e6 / per,
                    100.0 * *v as f64 / total as f64
                )
            })
            .collect();
        eprintln!(
            "{what}: total {:.3} ms; {}",
            total as f64 / 1e6 / per,
            parts.join(", ")
        );
    };
    for &(name, fast, grouped) in configs {
        let mut gpu = OlalaSession::with_chunk(
            reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            chunk,
            fast,
        )
        .expect("invariant: Olala session");
        assert_attention_route(&gpu, fast);
        gpu.blocks.moe.force_grouped_prefill = grouped;
        for context in [512_usize, 4096] {
            gpu.reset().expect("invariant: reset");
            let prompt: Vec<usize> = text.iter().copied().cycle().take(context).collect();
            let mut acc = std::collections::BTreeMap::new();
            let before = Dispatches::snapshot(&gpu);
            let mut next = gpu.profile(&prompt, &mut acc).expect("invariant: prefill");
            show(&format!("{name}, prefill {context} (total)"), &acc, 1.0);
            let counts = Dispatches::snapshot(&gpu).since(before);
            eprintln!("{name}, prefill {context} including stage replays: {counts:?}");
            let mut acc = std::collections::BTreeMap::new();
            for _ in 0..decode {
                next = gpu.profile(&[next], &mut acc).expect("invariant: decode");
            }
            show(
                &format!("{name}, decode at {context} (per token)"),
                &acc,
                decode as f64,
            );
        }
    }
}

/// Olala-v1.0-mini-7A1B (94836be2) config, llamacpp_greedy4/greedy.json
/// and model.safetensors. Check the two small files before the weights.
const BF16_INPUTS_SHA256: [&str; 3] = [
    "f2668c0a369eeb2285e21edb46dd6307c32d55aaaefa985a1abf0eeb73dbd8e3",
    "0d5f102c5d60756a3c0d9b42a66be1c1c7828d4cfdbdff660422d825d186d30b",
    "99a208e1b45a4677ac1ce2eeaeb45150aa3c28aac173df3d22dc7985e9356442",
];

fn bits_inputs_match(
    dir: &std::path::Path,
    greedy: &std::path::Path,
    expected: [&str; 3],
) -> std::io::Result<bool> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let paths = [
        dir.join("config.json"),
        greedy.to_owned(),
        dir.join("model.safetensors"),
    ];
    let mut buffer = vec![0; 1 << 20];
    for (path, want) in paths.into_iter().zip(expected) {
        let mut file = std::fs::File::open(path)?;
        let mut hash = Sha256::new();
        loop {
            let n = file.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
        }
        if crate::hex(hash.finalize()) != want {
            return Ok(false);
        }
    }
    Ok(true)
}

#[test]
fn olala_bits_fingerprint_requires_reference_inputs() -> std::io::Result<()> {
    use sha2::{Digest, Sha256};

    let dir = tempfile::tempdir()?;
    let config = dir.path().join("config.json");
    let greedy = dir.path().join("greedy.json");
    let weights = dir.path().join("model.safetensors");
    let inputs = [
        (&config, "config"),
        (&greedy, "greedy"),
        (&weights, "weights"),
    ];
    let hashes = inputs.map(|(_, data)| crate::hex(Sha256::digest(data)));
    let matches = || bits_inputs_match(dir.path(), &greedy, hashes.each_ref().map(String::as_str));
    for (path, data) in inputs {
        std::fs::write(path, data)?;
    }
    assert!(matches()?);
    for (path, data) in inputs {
        std::fs::write(path, "changed")?;
        assert!(!matches()?, "{data} changed");
        std::fs::write(path, data)?;
    }
    Ok(())
}

pub(super) fn fingerprint(value: &impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Keep the historical logits and state fingerprint, and check every
/// layer's expert IDs, weights and margins separately. Replay the former
/// grouped default on the same 256 + 256 + 88 rows and eight decode calls.
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY; fingerprint"]
fn olala_session_bits_digest_real() -> std::io::Result<()> {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(700).collect();
    let mut calls = vec![text[..600].to_vec()];
    calls.extend(text[600..608].iter().map(|&t| vec![t]));
    let tokens = calls.iter().map(Vec::len).sum();
    let mut digests = Vec::new();
    for (name, fast) in [
        ("exact", OlalaFast::EXACT),
        ("E", OlalaFast::BASELINE),
        ("Xp", OlalaFast::XP),
        (
            "weights",
            OlalaFast {
                weights: true,
                ..OlalaFast::EXACT
            },
        ),
        ("all", OlalaFast::ALL),
    ] {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            256,
            fast,
        )
        .expect("invariant: Olala session");
        let control = (fast == OlalaFast::BASELINE).then_some(("E-grouped", 256, true));
        for (name, chunk, grouped) in [(name, 256, false), (name, 1, false)]
            .into_iter()
            .chain(control)
        {
            gpu.blocks.moe.force_grouped_prefill = grouped;
            gpu.blocks.moe.capture_routes(tokens);
            let digest = fingerprint(&play_bits(&mut gpu, &calls, chunk));
            let routes = fingerprint(&gpu.blocks.moe.take_routes().expect("invariant: routes"));
            eprintln!("fingerprint {name}, chunks {chunk}: {digest:016x}");
            eprintln!("routes {name}, chunks {chunk}: {routes:016x}");
            if fast == OlalaFast::XP {
                // Xp changes summation order across chunk sizes. Repeat the
                // same shape to catch stale scratch or route capture state.
                gpu.blocks.moe.capture_routes(tokens);
                assert_eq!(
                    fingerprint(&play_bits(&mut gpu, &calls, chunk)),
                    digest,
                    "Xp chunks {chunk}: logits or states"
                );
                assert_eq!(
                    fingerprint(&gpu.blocks.moe.take_routes().expect("invariant: routes")),
                    routes,
                    "Xp chunks {chunk}: routes"
                );
            } else if fast != OlalaFast::ALL {
                digests.push((name, chunk, digest, routes));
            }
        }
    }
    // E and the weights lever must stay bit-identical to exact
    // (chunks of 256 and token by token). NOTE: the bf16 qmv accumulates
    // continuously and the fast f32 qmv by sub-sums of 512 blocks: the source
    // order differs, the observed identity likely comes from the
    // Metal compiler's reassociation. This assertion guards it.
    let (_, _, exact, exact_routes) = digests[0];
    for (name, chunk, digest, routes) in digests {
        assert_eq!(digest, exact, "{name}, chunks {chunk}: logits or states");
        assert_eq!(routes, exact_routes, "{name}, chunks {chunk}: routes");
    }
    // Both paths share the differential gate. Check for common drift only on
    // the reference inputs. Avoid rereading 13 GB when both digests agree.
    const BF16_EXACT: u64 = 0xa69a_ce60_dacc_1a50;
    const BF16_ROUTES: u64 = 0xf125_a04f_196f_bc4f;
    let checkpoint = reference.checkpoint();
    if crate::metal_backend::tests::bitwise_reference_gpu()
        && !checkpoint
            .tensor_shapes()
            .any(|(name, _)| checkpoint.is_quantized(name))
    {
        assert!(
            (exact, exact_routes) == (BF16_EXACT, BF16_ROUTES)
                || !bits_inputs_match(
                    &env_dir("SARAGOSSA_OLALA_DIR"),
                    &env_dir("SARAGOSSA_OLALA_GREEDY"),
                    BF16_INPUTS_SHA256,
                )?,
            "bf16 exact fingerprints (logits/state, routes): ({exact:016x}, {exact_routes:016x}), \
             expected ({BF16_EXACT:016x}, {BF16_ROUTES:016x})"
        );
    }
    Ok(())
}

/// The isolated precise levers can already exceed the target at 256 rows.
/// In that case allow at most 10% more drift than Xp on the same prompt.
fn xp_chunk_kl_ok(mean_256: f64, mean_1024: f64) -> bool {
    mean_256.is_finite()
        && mean_1024.is_finite()
        && (mean_1024 <= KL_MEAN_TOL_PRECISE || mean_1024 <= 1.10 * mean_256)
}

#[test]
fn olala_xp_chunk_kl_checks_absolute_and_relative_limits() {
    assert!(xp_chunk_kl_ok(0.0, 1.0e-3));
    assert!(!xp_chunk_kl_ok(0.0, 1.01e-3));
    assert!(xp_chunk_kl_ok(2.0e-3, 2.2e-3));
    assert!(!xp_chunk_kl_ok(2.0e-3, 2.21e-3));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!xp_chunk_kl_ok(bad, 0.0));
        assert!(!xp_chunk_kl_ok(0.0, bad));
    }
}

/// Replay Xp twice and measure each scenario against exact at the same capacity.
fn xp_chunk_means(
    reference: &OlalaReference,
    scenarios: &[Vec<Vec<usize>>],
    chunk: usize,
    fast: OlalaFast,
) -> crate::Result<Vec<f64>> {
    let guard = MemoryGuard::process();
    let open =
        |fast| OlalaSession::with_chunk(reference, OlalaStateMode::Upstream, &guard, chunk, fast);
    let exact = scenario_logits(&mut open(OlalaFast::EXACT)?, scenarios, chunk);
    let mut gpu = open(fast)?;
    assert_attention_route(&gpu, fast);
    let mut means = Vec::new();
    for (calls, want) in scenarios.iter().zip(exact) {
        let prompt = calls[0].len();
        let linear_before = gpu.blocks.v.executor.linear_precise_dispatches();
        let grouped_before = gpu.blocks.moe.grouped_precise.get();
        let moe_before = gpu.blocks.moe.fused_tails.get();
        let mamba_before = gpu.blocks.m.fused_dispatches;
        let mut replay = || -> crate::Result<_> {
            gpu.blocks
                .moe
                .capture_routes(calls.iter().map(Vec::len).sum());
            let bits = play_bits(&mut gpu, calls, chunk);
            let routes = gpu.blocks.moe.take_routes()?;
            Ok((fingerprint(&bits), fingerprint(&routes), bits.0))
        };
        let (digest, routes, logits) = replay()?;
        let (again, again_routes, _) = replay()?;
        assert_eq!(
            (digest, routes),
            (again, again_routes),
            "prompt={prompt} chunk={chunk}"
        );
        // A fallback to exact-order products would understate Xp drift.
        // Both replays must use the precise products on every eligible chunk.
        let layers = reference.checkpoint().config.layer_kinds.len();
        let steps = 2 * (calls.len() - 1);
        assert_eq!(
            gpu.blocks.moe.fused_tails.get() - moe_before,
            usize::from(fast.moe_decode) * steps * layers
        );
        assert_eq!(
            gpu.blocks.m.fused_dispatches - mamba_before,
            usize::from(fast.mamba_decode) * steps * mamba_layers(reference)
        );
        let products = |min_rows| {
            2 * layers
                * calls[0]
                    .chunks(chunk)
                    .filter(|c| c.len() >= min_rows)
                    .count()
        };
        assert_eq!(
            gpu.blocks.v.executor.linear_precise_dispatches() - linear_before,
            6 * products(32)
        );
        assert_eq!(
            gpu.blocks.moe.grouped_precise.get() - grouped_before,
            2 * products(2)
        );
        let gaps: Vec<_> = want
            .iter()
            .zip(&logits)
            .map(|(a, b)| kl(a, bytemuck::cast_slice(b)))
            .collect();
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        eprintln!(
            "Xp prompt={prompt} chunk={chunk} fingerprint={digest:016x} routes={routes:016x} \
             KL(exact||Xp)={gaps:?} mean={mean:.6e}"
        );
        assert!(mean.is_finite(), "prompt={prompt} chunk={chunk}");
        means.push(mean);
    }
    Ok(means)
}

/// Keep both fingerprint arms strict even when serving allows fallback.
fn xp_chunk_arm(fast: OlalaFast) -> crate::Result<OlalaFast> {
    match fast {
        OlalaFast::DEFAULT | OlalaFast::XP => Ok(OlalaFast::XP),
        OlalaFast::V4_X => Ok(OlalaFast::V4_X),
        _ => Err(crate::InferError::Config(format!(
            "Xp chunk smoke requires fused Xp or explicit v4 X, got {fast:?}"
        ))),
    }
}

#[test]
fn olala_xp_chunk_smoke_keeps_strict_fingerprint_arms() -> crate::Result<()> {
    assert_eq!(xp_chunk_arm(OlalaFast::DEFAULT)?, OlalaFast::XP);
    assert_eq!(xp_chunk_arm(OlalaFast::XP)?, OlalaFast::XP);
    assert_eq!(xp_chunk_arm(OlalaFast::V4_X)?, OlalaFast::V4_X);
    assert!(xp_chunk_arm(OlalaFast::EXACT).is_err());
    assert!(xp_chunk_arm(OlalaFast::BASELINE).is_err());
    Ok(())
}

/// Check the historical prompt and a full chunk with a one-token tail.
/// Score the last prefill row and eight forced decode calls per prompt.
#[test]
#[ignore = "bf16 weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_session_xp_chunk_smoke_real() -> crate::Result<()> {
    let fast = xp_chunk_arm(OlalaFast::from_flags(false))?;
    eprintln!("Xp chunk smoke: {fast:?}");
    let reference = real_reference();
    assert!(reference.checkpoint().quant_bits().is_none());
    let text: Vec<_> = real_text().into_iter().cycle().take(1025 + 8).collect();
    let scenarios = length_scenarios(&text, &[600, 1025], 8);
    let baseline = xp_chunk_means(&reference, &scenarios, 256, fast)?;
    let candidate = xp_chunk_means(&reference, &scenarios, 1024, fast)?;
    for (i, calls) in scenarios.iter().enumerate() {
        let prompt = calls[0].len();
        let (mean_256, mean_1024) = (baseline[i], candidate[i]);
        eprintln!("Xp prompt={prompt} mean KL(exact||Xp) 256={mean_256:.6e} 1024={mean_1024:.6e}");
        assert!(
            xp_chunk_kl_ok(mean_256, mean_1024),
            "prompt={prompt} 256={mean_256} 1024={mean_1024}"
        );
    }
    // Keep optional fingerprint sweeps without letting an override skip the gate.
    let chunk = crate::runtime_flags::olala_prefill_chunk_tokens();
    if !matches!(chunk, 256 | 1024) {
        xp_chunk_means(&reference, &scenarios, chunk, fast)?;
    }
    Ok(())
}

/// Replay the ordinary path twice between two runs with route capture. Compare raw
/// words so even signed zero differences in logits or state fail the test.
fn repeat_fused_decode(
    gpu: &mut OlalaSession,
    calls: &[Vec<usize>],
    chunk: usize,
    layers: usize,
) -> crate::Result<Vec<Vec<u32>>> {
    let tokens = calls.iter().map(Vec::len).sum();
    let mut replay = |capture| -> crate::Result<_> {
        let before = gpu.blocks.moe.fused_tails.get();
        if capture {
            gpu.blocks.moe.capture_routes(tokens);
        }
        let bits = play_bits(gpu, calls, chunk);
        let tails = gpu.blocks.moe.fused_tails.get() - before;
        assert_eq!(tails, (calls.len() - 1) * layers, "unexpected fusion count");
        let routes = if capture {
            gpu.blocks.moe.take_routes()?
        } else {
            Vec::new()
        };
        Ok((bits, routes))
    };
    let (first, routes) = replay(true)?;
    for (i, capture) in [false, false, true].into_iter().enumerate() {
        let (again, trace) = replay(capture)?;
        assert!(
            again == first,
            "repeat {i}: {:?}",
            bit_diffs("fused", &again, &first)
        );
        if capture {
            assert!(trace == routes, "route IDs, weights or margins changed");
        }
    }
    eprintln!(
        "MoE prompt={} chunk={chunk} four identical replays, fingerprint={:016x}",
        calls[0].len(),
        fingerprint(&first)
    );
    Ok(first.0)
}

#[test]
#[ignore = "Metal GPU, repeated synthetic Olala decode"]
fn olala_moe_decode_determinism_synthetic() -> crate::Result<()> {
    let (reference, golden) = mini();
    let ids: Vec<_> = golden.ids("ids").into_iter().cycle().take(17).collect();
    let mut gpu = OlalaSession::with_chunk(
        &reference,
        OlalaStateMode::Upstream,
        &MemoryGuard::disabled(),
        8,
        OlalaFast::XP,
    )?;
    let layers = reference.checkpoint().config.layer_kinds.len();
    let calls = length_scenarios(&ids, &[9], 8);
    repeat_fused_decode(&mut gpu, &calls[0], 8, layers)?;
    Ok(())
}

/// Compare the new serving arm with the registered, unfused X. Exclude
/// the unchanged last prefill logit from KL and check both decode paths.
#[test]
#[ignore = "Metal GPU, bf16 weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_session_moe_decode_determinism_kl_real() -> crate::Result<()> {
    let reference = real_reference();
    assert!(reference.checkpoint().quant_bits().is_none());
    let layers = reference.checkpoint().config.layer_kinds.len();
    let chunk = crate::runtime_flags::olala_prefill_chunk_tokens();
    let guard = MemoryGuard::process();
    let open =
        |fast| OlalaSession::with_chunk(&reference, OlalaStateMode::Upstream, &guard, chunk, fast);
    let text: Vec<_> = real_text().into_iter().cycle().take(4096 + 16).collect();
    let scenarios = length_scenarios(&text, &[512, 4096], 16);
    let control = scenario_logits(&mut open(OlalaFast::V4_X)?, &scenarios, chunk);
    let mut gpu = open(OlalaFast::XP)?;
    for (calls, want) in scenarios.iter().zip(control) {
        let before = gpu.blocks.m.fused_dispatches;
        let got = repeat_fused_decode(&mut gpu, calls, chunk, layers)?;
        assert_eq!(
            gpu.blocks.m.fused_dispatches - before,
            4 * (calls.len() - 1) * mamba_layers(&reference)
        );
        assert_eq!(
            bytemuck::cast_slice::<f32, u32>(&want[0]),
            got[0],
            "prefill changed"
        );
        let gaps: Vec<_> = want[1..]
            .iter()
            .zip(&got[1..])
            .map(|(a, b)| kl(a, bytemuck::cast_slice(b)))
            .collect();
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        assert!(mean.is_finite());
        eprintln!(
            "prompt={} KL(v4 X||Xp)={gaps:?} mean={mean:.6e}",
            calls[0].len()
        );
    }
    Ok(())
}

fn mamba_layers(reference: &OlalaReference) -> usize {
    let count = reference
        .checkpoint()
        .config
        .layer_kinds
        .iter()
        .filter(|&&kind| kind == OlalaLayerKind::Mamba)
        .count();
    assert!(count > 0);
    count
}

/// One full chunk and a one-row prefill tail, then the same forced tokens.
/// Drop each session before opening the next one to bound GPU memory.
#[test]
#[ignore = "Metal GPU, bf16 weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_mamba_decode_identity_real() -> crate::Result<()> {
    const CHUNK: usize = 1024;
    const STEPS: usize = 16;
    let reference = real_reference();
    assert!(reference.checkpoint().quant_bits().is_none());
    let tokens = CHUNK + 1 + STEPS;
    let ids: Vec<_> = real_text().into_iter().cycle().take(tokens).collect();
    let scenarios = length_scenarios(&ids, &[CHUNK + 1], STEPS);
    let run = |mamba_decode| -> crate::Result<_> {
        let fast = OlalaFast {
            mamba_decode,
            ..OlalaFast::XP
        };
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::process(),
            CHUNK,
            fast,
        )?;
        gpu.blocks.moe.capture_routes(tokens);
        let bits = play_bits(&mut gpu, &scenarios[0], CHUNK);
        let routes = gpu.blocks.moe.take_routes()?;
        let count = gpu.blocks.m.fused_dispatches;
        assert_eq!(
            count,
            usize::from(mamba_decode) * STEPS * mamba_layers(&reference)
        );
        eprintln!(
            "mamba_decode={mamba_decode} fused={count} logits={:016x} states={:016x} routes={:016x}",
            fingerprint(&bits.0), fingerprint(&bits.1), fingerprint(&routes)
        );
        Ok((bits, routes))
    };
    let (want, routes) = run(false)?;
    let (got, actual) = run(true)?;
    let gaps = bit_diffs("Xp with and without mamba_decode", &got, &want);
    assert_eq!(got.1.len(), want.1.len());
    assert_eq!(actual.len(), routes.len());
    let first = actual.iter().zip(routes).position(|(&a, b)| a != b);
    assert!(
        gaps.is_empty() && first.is_none(),
        "first route gap {first:?}, {gaps:#?}"
    );
    Ok(())
}

/// Separate diagnostic if identity fails. Exclude the unchanged prefill
/// logits and toggle only Mamba, keeping fused MoE for all 32 positions.
#[test]
#[ignore = "Metal GPU, bf16 weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY"]
fn olala_mamba_decode_kl_real() -> crate::Result<()> {
    const CHUNK: usize = 1024;
    const STEPS: usize = 32;
    let reference = real_reference();
    assert!(reference.checkpoint().quant_bits().is_none());
    let ids: Vec<_> = real_text().into_iter().cycle().take(4096 + STEPS).collect();
    let scenarios = length_scenarios(&ids, &[512, 4096], STEPS);
    let run = |mamba_decode| -> crate::Result<_> {
        let fast = OlalaFast {
            mamba_decode,
            ..OlalaFast::XP
        };
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::process(),
            CHUNK,
            fast,
        )?;
        let mut logits = scenario_logits(&mut gpu, &scenarios, CHUNK);
        assert_eq!(
            gpu.blocks.m.fused_dispatches,
            usize::from(mamba_decode) * scenarios.len() * STEPS * mamba_layers(&reference)
        );
        for rows in &mut logits {
            rows.remove(0);
            assert!(rows.iter().flatten().all(|v| v.is_finite()));
        }
        Ok(logits)
    };
    let failures = drift(
        "Xp with and without fused Mamba (512, 4096)",
        &run(false)?,
        &run(true)?,
        Tol::PerCall,
    );
    assert!(failures.is_empty(), "{failures:#?}");
    Ok(())
}

/// Measurement without threshold: prefill then greedy decode after a context of 512
/// then 4096 tokens (`SARAGOSSA_OLALA_PREFILL_CHUNK`: 1 replays the prefill
/// token by token).
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_GREEDY; measurement"]
fn olala_session_decode_throughput_real() {
    let reference = real_reference();
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let text = real_text();
    let decode = 128;
    for context in [512_usize, 4096] {
        gpu.reset().expect("invariant: reset");
        let prompt: Vec<usize> = text.iter().copied().cycle().take(context).collect();
        let tails_before = gpu.blocks.moe.fused_tails.get();
        let mamba_before = gpu.blocks.m.fused_dispatches;
        let before = Dispatches::snapshot(&gpu);
        let started = std::time::Instant::now();
        let mut next = gpu.next_token(&prompt, None).expect("invariant: prefill");
        let prefill = started.elapsed();
        let counts = Dispatches::snapshot(&gpu).since(before);
        eprintln!("context {context} prefill: {counts:?}");
        assert_eq!(gpu.blocks.moe.fused_tails.get(), tails_before);
        assert_eq!(gpu.blocks.m.fused_dispatches, mamba_before);
        let started = std::time::Instant::now();
        for _ in 0..decode {
            next = gpu.next_token(&[next], None).expect("invariant: decode");
        }
        let elapsed = started.elapsed().as_secs_f64();
        let fast = OlalaFast::from_flags(reference.checkpoint().quant_bits().is_some());
        if fast.mamba_decode {
            let fused = gpu.blocks.m.fused_dispatches - mamba_before;
            let expected = decode * mamba_layers(&reference);
            eprintln!("context {context} decode: {fused}/{expected} fused Mamba layers");
            assert_eq!(
                fused, expected,
                "requested Mamba decode benchmark fell back"
            );
        }
        if fast.moe_decode {
            let tails = gpu.blocks.moe.fused_tails.get() - tails_before;
            let expected = decode * reference.checkpoint().config.layer_kinds.len();
            eprintln!("context {context} decode: {tails}/{expected} fused MoE tails");
            assert_eq!(tails, expected, "requested MoE decode benchmark fell back");
        }
        eprintln!(
            "metal allocated {} bytes, resident estimate {} bytes",
            metal::Device::system_default().map_or(0, |d| d.current_allocated_size()),
            crate::qwen_loader::olala::resident_bytes(reference.checkpoint()),
        );
        eprintln!(
            "context {context}: prefill {:.1} tok/s ({:.2} s), decode {:.2} tok/s \
             ({:.2} ms/token, {decode} tokens)",
            context as f64 / prefill.as_secs_f64(),
            prefill.as_secs_f64(),
            decode as f64 / elapsed,
            1e3 * elapsed / decode as f64,
        );
    }
}
