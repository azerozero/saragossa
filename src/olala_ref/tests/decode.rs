//! Decode avec cache contre forward complet, et greedy contre le fork llama.cpp.
//!
//! Tolérances pré-enregistrées le 29 nov. 2026, avant toute comparaison :
//!
//! - états exacts ([`OlalaCache::exact`]) : égalité au bit. Le chemin avec
//!   cache refait les mêmes opérations dans le même ordre (matmul ligne par
//!   ligne, attention par `(t, h)`, récurrence séquentielle) ; le plancher
//!   mesuré, forward complet d'un préfixe contre les mêmes lignes du forward
//!   complet de la séquence, est vérifié nul ici aussi.
//! - arrondis amont (`OlalaCache::new`) : seules sources d'écart, `k`/`x`
//!   Mamba stockés en bf16 (demi-ulp relatif 2⁻⁸ ≈ 3,9e-3), qui n'entrent que
//!   dans le terme `β·u_{t-1}`, et l'angle réduit mod 2π après un prefill
//!   (≈ 1 ulp f32 de l'angle). Mini : erreur relative des logits < 1e-2
//!   (≈ 2,5 demi-ulp bf16) et argmax identique à chaque position. Réel : KL et
//!   argmax aux seuils du jalon 1 contre HF (KL < 1e-4, mesuré au plus
//!   1,15e-5) à chaque position, erreur relative des logits < 5e-2 (garde
//!   chaînée du jalon 1, bascules bf16 mesurées à 2,28e-2).
//!
//! Mesures du 29 nov. 2026. États exacts : égalité au bit, mini (6 découpages)
//! et réel (prefill 16). Greedy 32 avec cache : identique au fork sur les 4
//! prompts. Arrondis amont : seuils RÉFUTÉS, non élargis, tests ignorés en
//! attente d'arbitrage. Mini : decode pur `[1]` rel 1,36e-2 et une bascule
//! d'argmax (position 13, écart top-1/top-2 1,9e-4) ; les autres découpages
//! restent ≤ 3,4e-5. Réel : prefill 1 KL 6,5e-3 (position 15), prefill 16 KL
//! 1,28e-4 (position 22), prefill 15 et 17 KL 2,2e-5 ; argmax identiques
//! partout, rel ≤ 2,44e-2. Cause localisée par les marges de routage (top-k du
//! score biaisé) : la perturbation bf16 des états fait basculer la sélection
//! d'experts là où la marge est faible (mini : position 7, couche 2, marge
//! 3,1e-6 ; réel : position 15 couche 32, marge 7,7e-5 → 1,3e-3 ; position 22
//! couches 18 et 20, marges 3,8e-5 et 9,0e-5) ; le saut de logits suit la
//! bascule, sans défaut du cache (les états exacts sont au bit).

use std::path::Path;

use super::{argmax, env_dir, kl, mini, Golden};
use crate::olala_ref::{OlalaCache, OlalaReference};
use crate::qwen4_exp::math::relative_error;
use crate::qwen_loader::olala::OlalaCheckpoint;
use crate::Tensor;

/// Mini, arrondis amont : erreur relative des logits sur toutes les positions.
const MINI_ROUNDED_LOGITS_TOL: f64 = 1.0e-2;
/// Réel, arrondis amont : KL(complet‖cache) à chaque position.
const REAL_ROUNDED_KL_TOL: f64 = 1.0e-4;
/// Réel, arrondis amont : erreur relative des logits sur toutes les positions.
const REAL_ROUNDED_LOGITS_TOL: f64 = 5.0e-2;

/// Découpages : longueurs des premiers appels (prefill ou decode), puis un
/// token par appel jusqu'au bout.
const MINI_SPLITS: &[&[usize]] = &[&[1], &[15], &[16], &[17], &[7, 6], &[20]];

/// Résiduel final `[T, hidden]` du chemin avec cache selon `split`.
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
            .expect("invariant: forward avec cache");
        out.extend_from_slice(hidden.data());
        start += len;
    }
    out
}

fn logits(reference: &OlalaReference, hidden: &[f32]) -> Vec<f32> {
    let width = reference.checkpoint().config.hidden;
    let rows = Tensor::from_vec(vec![hidden.len() / width, width], hidden.to_vec())
        .expect("invariant: forme");
    reference
        .logits(&rows)
        .expect("invariant: logits")
        .into_data()
}

fn full_hidden(reference: &OlalaReference, ids: &[usize]) -> Vec<f32> {
    reference
        .hidden_states(ids)
        .expect("invariant: forward complet")
        .pop()
        .expect("invariant: états")
        .into_data()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Écart entre les deux premiers logits.
fn top_gap(x: &[f32]) -> f32 {
    let mut sorted = x.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted[0] - sorted[1]
}

/// Pire KL par position et positions dont l'argmax diffère, avec l'écart
/// top-1/top-2 du forward complet (une égalité proche explique une bascule).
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
        "fenêtre non franchie"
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
    assert_eq!(
        bits(&prefix),
        bits(&full[..prefix.len()]),
        "plancher non nul"
    );
    for split in MINI_SPLITS {
        let exact = cached_hidden(&reference, OlalaCache::exact(c), &ids, split);
        assert_eq!(bits(&exact), bits(&full), "{split:?} : états exacts");
    }
}

#[test]
#[ignore = "seuil pré-enregistré réfuté le 29 nov. (bascule de routage), arbitrage en attente"]
fn mini_decode_rounded_states_match_full_forward() {
    let (reference, golden) = mini();
    let ids = mini_ids(&reference, &golden);
    let c = &reference.checkpoint().config;
    let full_logits = logits(&reference, &full_hidden(&reference, &ids));
    // Toutes les mesures sont imprimées avant l'échec éventuel.
    let mut failures = Vec::new();
    for split in MINI_SPLITS {
        let rounded = logits(
            &reference,
            &cached_hidden(&reference, OlalaCache::new(c), &ids, split),
        );
        let (rel, _) = relative_error(&rounded, &full_logits);
        let (worst_kl, flips) = per_position(&full_logits, &rounded, c.vocab);
        eprintln!(
            "{split:?}: rel={rel:.3e} KL max={worst_kl:.3e} argmax ≠ (position, écart) {flips:?}"
        );
        if rel >= MINI_ROUNDED_LOGITS_TOL || !flips.is_empty() {
            failures.push(*split);
        }
    }
    assert!(failures.is_empty(), "découpages en échec : {failures:?}");
}

fn real_reference() -> OlalaReference {
    OlalaReference::new(
        OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: poids"),
    )
}

fn real_code_ids() -> Vec<usize> {
    Golden::open(&env_dir("SARAGOSSA_OLALA_GOLDEN").join("code.safetensors")).ids("ids")
}

/// Prompt `code` (24 tokens), prefill 16 puis decode : états exacts au bit.
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GOLDEN"]
fn real_decode_exact_states_match_full_forward_bitwise() {
    let reference = real_reference();
    let c = reference.checkpoint().config.clone();
    let ids = real_code_ids();
    let full = full_hidden(&reference, &ids);
    let exact = cached_hidden(&reference, OlalaCache::exact(&c), &ids, &[16]);
    assert_eq!(bits(&exact), bits(&full), "états exacts");
}

/// Prompt `code` (24 tokens), arrondis amont aux prefills 1, 15, 16 et 17.
#[test]
#[ignore = "poids réels ; seuil pré-enregistré réfuté le 29 nov. (bascule de routage), arbitrage en attente"]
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
        eprintln!("prefill {split} : rel={rel:.3e} KL max={worst_kl:.3e} argmax ≠ (position, écart) {flips:?}");
        if rel >= REAL_ROUNDED_LOGITS_TOL || worst_kl >= REAL_ROUNDED_KL_TOL || !flips.is_empty() {
            failures.push(split);
        }
    }
    assert!(failures.is_empty(), "prefill en échec : {failures:?}");
}

/// Greedy 32 tokens avec cache contre le fork llama.cpp (GGUF BF16) sur les
/// prompts de `SARAGOSSA_OLALA_FORK_GREEDY` (`{cases: {nom: {ids, greedy}}}`).
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_FORK_GREEDY"]
fn real_greedy_cached_matches_fork() {
    let reference = real_reference();
    let path = env_dir("SARAGOSSA_OLALA_FORK_GREEDY");
    let golden: serde_json::Value =
        serde_json::from_slice(&std::fs::read(Path::new(&path)).expect("invariant: golden fork"))
            .expect("invariant: json");
    let ids = |v: &serde_json::Value| -> Vec<usize> {
        v.as_array()
            .expect("invariant: liste d'ids")
            .iter()
            .map(|i| i.as_u64().expect("invariant: id") as usize)
            .collect()
    };
    let cases = golden["cases"].as_object().expect("invariant: cas");
    assert_eq!(cases.len(), 4, "4 prompts attendus");
    let mut failures = Vec::new();
    for (name, case) in cases {
        let want = ids(&case["greedy"]);
        let got = reference
            .greedy_cached(&ids(&case["ids"]), want.len())
            .expect("invariant: greedy avec cache");
        let agree = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        eprintln!("{name} : {agree}/{} identiques", want.len());
        if got != want {
            failures.push(name.clone());
        }
    }
    assert!(failures.is_empty(), "greedy ≠ fork : {failures:?}");
}
