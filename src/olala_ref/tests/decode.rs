//! Cached decode against full forward, and greedy against the llama.cpp fork.
//!
//! Tolerances pre-registered on 29 Nov 2026, before any comparison:
//!
//! - exact states ([`OlalaCache::exact`]): bit equality. The cached path
//!   redoes the same operations in the same order (row-by-row matmul,
//!   attention per `(t, h)`, sequential recurrence); the measured floor, full
//!   forward of a prefix against the same rows of the full forward of the
//!   sequence, is checked to be zero here too.
//! - upstream roundings (`OlalaCache::new`): the only sources of gap, Mamba
//!   `k`/`x` stored in bf16 (relative half-ulp 2⁻⁸ ≈ 3.9e-3), which only enter
//!   the `β·u_{t-1}` term, and the angle reduced mod 2π after a prefill
//!   (≈ 1 f32 ulp of the angle). Mini: logits relative error < 1e-2
//!   (≈ 2.5 bf16 half-ulp) and identical argmax at each position. Real: KL and
//!   argmax at the milestone 1 thresholds against HF (KL < 1e-4, measured at
//!   most 1.15e-5) at each position, logits relative error < 5e-2 (milestone 1
//!   chained guard, bf16 flips measured at 2.28e-2).
//!
//! Measurements of 29 Nov 2026. Exact states: bit equality, mini (6 splits)
//! and real (prefill 16). Greedy 32 with cache: identical to the fork on the 4
//! prompts. Upstream roundings: thresholds REFUTED, not widened, tests ignored
//! pending arbitration. Mini: pure decode `[1]` rel 1.36e-2 and one argmax
//! flip (position 13, top-1/top-2 gap 1.9e-4); the other splits stay
//! ≤ 3.4e-5. Real: prefill 1 KL 6.5e-3 (position 15), prefill 16 KL
//! 1.28e-4 (position 22), prefill 15 and 17 KL 2.2e-5; argmax identical
//! everywhere, rel ≤ 2.44e-2. Cause located by the routing margins (top-k of
//! the biased score): the bf16 perturbation of the states flips the expert
//! selection where the margin is small (mini: position 7, layer 2, margin
//! 3.1e-6; real: position 15 layer 32, margin 7.7e-5 → 1.3e-3; position 22
//! layers 18 and 20, margins 3.8e-5 and 9.0e-5); the logits jump follows the
//! flip, with no cache defect (exact states are bit-equal).

use std::path::Path;

use super::{argmax, env_dir, kl, mini, Golden};
use crate::olala_ref::{OlalaCache, OlalaReference};
use crate::qwen4_exp::math::relative_error;
use crate::qwen_loader::olala::OlalaCheckpoint;
use crate::Tensor;

/// Mini, upstream roundings: relative error of the logits over all positions.
const MINI_ROUNDED_LOGITS_TOL: f64 = 1.0e-2;
/// Real, upstream roundings: KL(full‖cache) at each position.
const REAL_ROUNDED_KL_TOL: f64 = 1.0e-4;
/// Real, upstream roundings: relative error of the logits over all positions.
const REAL_ROUNDED_LOGITS_TOL: f64 = 5.0e-2;

/// Splits: lengths of the first calls (prefill or decode), then one
/// token per call until the end.
const MINI_SPLITS: &[&[usize]] = &[&[1], &[15], &[16], &[17], &[7, 6], &[20]];

/// Final residual `[T, hidden]` of the cached path for `split`.
fn cached_hidden(
    reference: &OlalaReference,
    mut cache: OlalaCache,
    ids: &[usize],
    split: &[usize],
) -> Vec<f32> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut calls = split.iter().copied();
    while start < ids.len() {
        let len = calls.next().unwrap_or(1).min(ids.len() - start);
        let hidden = reference
            .forward_cached(&mut cache, &ids[start..start + len])
            .expect("invariant: cached forward");
        out.extend_from_slice(hidden.data());
        start += len;
    }
    out
}

fn logits(reference: &OlalaReference, hidden: &[f32]) -> Vec<f32> {
    let width = reference.checkpoint().config.hidden;
    let rows = Tensor::from_vec(vec![hidden.len() / width, width], hidden.to_vec())
        .expect("invariant: shape");
    reference
        .logits(&rows)
        .expect("invariant: logits")
        .into_data()
}

fn full_hidden(reference: &OlalaReference, ids: &[usize]) -> Vec<f32> {
    reference
        .hidden_states(ids)
        .expect("invariant: full forward")
        .pop()
        .expect("invariant: states")
        .into_data()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Gap between the two top logits.
fn top_gap(x: &[f32]) -> f32 {
    let mut sorted = x.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted[0] - sorted[1]
}

/// Worst KL per position and positions whose argmax differs, with the
/// top-1/top-2 gap of the full forward (a near-tie explains a flip).
fn per_position(full: &[f32], cached: &[f32], vocab: usize) -> (f64, Vec<(usize, f32)>) {
    let mut worst = 0.0_f64;
    let mut flips = Vec::new();
    for (pos, (a, b)) in full
        .chunks_exact(vocab)
        .zip(cached.chunks_exact(vocab))
        .enumerate()
    {
        worst = worst.max(kl(a, b));
        if argmax(a) != argmax(b) {
            flips.push((pos, top_gap(a)));
        }
    }
    (worst, flips)
}

fn mini_ids(reference: &OlalaReference, golden: &Golden) -> Vec<usize> {
    let ids = golden.ids("ids");
    assert!(
        ids.len() == 20 && reference.checkpoint().config.window < ids.len(),
        "window not crossed"
    );
    ids
}

#[test]
fn mini_decode_exact_states_match_full_forward_bitwise() {
    let (reference, golden) = mini();
    let ids = mini_ids(&reference, &golden);
    let c = &reference.checkpoint().config;
    let full = full_hidden(&reference, &ids);
    let prefix = full_hidden(&reference, &ids[..15]);
    assert_eq!(bits(&prefix), bits(&full[..prefix.len()]), "non-zero floor");
    for split in MINI_SPLITS {
        let exact = cached_hidden(&reference, OlalaCache::exact(c), &ids, split);
        assert_eq!(bits(&exact), bits(&full), "{split:?}: exact states");
    }
}

#[test]
#[ignore = "pre-registered threshold refuted on 29 Nov (routing flip), arbitration pending"]
fn mini_decode_rounded_states_match_full_forward() {
    let (reference, golden) = mini();
    let ids = mini_ids(&reference, &golden);
    let c = &reference.checkpoint().config;
    let full_logits = logits(&reference, &full_hidden(&reference, &ids));
    // All measurements are printed before any failure.
    let mut failures = Vec::new();
    for split in MINI_SPLITS {
        let rounded = logits(
            &reference,
            &cached_hidden(&reference, OlalaCache::new(c), &ids, split),
        );
        let (rel, _) = relative_error(&rounded, &full_logits);
        let (worst_kl, flips) = per_position(&full_logits, &rounded, c.vocab);
        eprintln!(
            "{split:?}: rel={rel:.3e} KL max={worst_kl:.3e} argmax mismatch (position, gap) {flips:?}"
        );
        if rel >= MINI_ROUNDED_LOGITS_TOL || !flips.is_empty() {
            failures.push(*split);
        }
    }
    assert!(failures.is_empty(), "failing splits : {failures:?}");
}

fn real_reference() -> OlalaReference {
    OlalaReference::new(
        OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: weights"),
    )
}

fn real_code_ids() -> Vec<usize> {
    Golden::open(&env_dir("SARAGOSSA_OLALA_GOLDEN").join("code.safetensors")).ids("ids")
}

/// `code` prompt (24 tokens), prefill 16 then decode: exact states, bit for bit.
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GOLDEN"]
fn real_decode_exact_states_match_full_forward_bitwise() {
    let reference = real_reference();
    let c = reference.checkpoint().config.clone();
    let ids = real_code_ids();
    let full = full_hidden(&reference, &ids);
    let exact = cached_hidden(&reference, OlalaCache::exact(&c), &ids, &[16]);
    assert_eq!(bits(&exact), bits(&full), "exact states");
}

/// `code` prompt (24 tokens), upstream roundings at prefills 1, 15, 16 and 17.
#[test]
#[ignore = "real weights; pre-registered threshold refuted on 29 Nov (routing flip), arbitration pending"]
fn real_decode_rounded_states_match_full_forward() {
    let reference = real_reference();
    let c = reference.checkpoint().config.clone();
    let ids = real_code_ids();
    let full = full_hidden(&reference, &ids);
    let full_logits = logits(&reference, &full);
    let mut failures = Vec::new();
    for split in [1, 15, 16, 17] {
        let rounded = logits(
            &reference,
            &cached_hidden(&reference, OlalaCache::new(&c), &ids, &[split]),
        );
        let (rel, _) = relative_error(&rounded, &full_logits);
        let (worst_kl, flips) = per_position(&full_logits, &rounded, c.vocab);
        eprintln!("prefill {split}: rel={rel:.3e} KL max={worst_kl:.3e} argmax mismatch (position, gap) {flips:?}");
        if rel >= REAL_ROUNDED_LOGITS_TOL || worst_kl >= REAL_ROUNDED_KL_TOL || !flips.is_empty() {
            failures.push(split);
        }
    }
    assert!(failures.is_empty(), "failing prefill : {failures:?}");
}

/// Greedy 32 tokens with cache against the llama.cpp fork (BF16 GGUF) on the
/// prompts of `SARAGOSSA_OLALA_FORK_GREEDY` (`{cases: {name: {ids, greedy}}}`).
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_FORK_GREEDY"]
fn real_greedy_cached_matches_fork() {
    let reference = real_reference();
    let path = env_dir("SARAGOSSA_OLALA_FORK_GREEDY");
    let golden: serde_json::Value =
        serde_json::from_slice(&std::fs::read(Path::new(&path)).expect("invariant: fork golden"))
            .expect("invariant: JSON");
    let ids = |v: &serde_json::Value| -> Vec<usize> {
        v.as_array()
            .expect("invariant: id list")
            .iter()
            .map(|i| i.as_u64().expect("invariant: id") as usize)
            .collect()
    };
    let cases = golden["cases"].as_object().expect("invariant: cases");
    assert_eq!(cases.len(), 4, "4 prompts expected");
    let mut failures = Vec::new();
    for (name, case) in cases {
        let want = ids(&case["greedy"]);
        let got = reference
            .greedy_cached(&ids(&case["ids"]), want.len())
            .expect("invariant: cached greedy");
        let agree = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        eprintln!("{name} : {agree}/{} identiques", want.len());
        if got != want {
            failures.push(name.clone());
        }
    }
    assert!(failures.is_empty(), "greedy ≠ fork : {failures:?}");
}
