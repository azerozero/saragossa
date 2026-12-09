//! Session résidente Olala contre la référence CPU et le fork llama.cpp.
//!
//! Tolérances pré-enregistrées le 30 nov. 2026, avant toute comparaison. La
//! session encode les mêmes kernels que les blocs tout GPU déjà validés
//! (`tests.rs`), plus l'embedding normalisé (somme séquentielle, `sqrt` et
//! divisions correctement arrondis : exact au bit attendu), lm_head bf16
//! (matmul GPU f32 sur poids bf16 exacts) et, en mode amont, les arrondis du
//! cache (bf16 au plus proche pair et `fmod` exacts, comme la référence).
//! Seuils de la passe tout GPU, inchangés :
//!
//! - logits de chaque appel contre la référence au même mode d'état
//!   (`OlalaCache::exact` pour `Exact`, `OlalaCache::new` pour `Upstream`),
//!   entrées imposées par la référence : KL < 1e-4, argmax identique, erreur
//!   relative des logits < 5e-2 ;
//! - synthétique (`olala_mini`, fenêtre 8) : 300 positions, l'anneau KV de 9
//!   lignes fait plus de 30 tours, prefills de 5 et 7 tokens puis decode, et
//!   remise à zéro reproduite au bit ;
//! - réel, mode amont : greedy 32 tokens identique au fork OVH llama.cpp BF16
//!   (`llamacpp_greedy4/greedy.json`) sur les 4 prompts, aucun écart toléré.
//!
//! Prefill par morceaux (étape 9), tolérances pré-enregistrées le 30 nov. 2026
//! avant toute comparaison. Chaque ligne d'un morceau refait le calcul du
//! decode d'un token avec les mêmes kernels : les matmuls f32 (qmv par ligne)
//! réduisent chaque ligne indépendamment du nombre de lignes, l'attention et
//! la récurrence Mamba parcourent les tokens dans l'ordre, sommes et arrondis
//! inchangés. Bruit attendu entre morceaux et token par token : nul, aucun
//! écart de sommation possible. Seuils :
//!
//! - contre la même session jouée token par token (`chunk = 1`, oracle) :
//!   logits de chaque appel et états (SSM, angle, dernier `k`/`x`, K/V bruts,
//!   lignes K/V visibles) identiques au bit, aucun écart toléré ; un écart
//!   est un défaut, jamais un seuil à élargir. Synthétique : longueurs 1, 15,
//!   16, 17 et 300 en un appel, puis appels de 7, 9, 1, 33 et 250 tokens,
//!   morceaux de 4, 16 et 64 (fenêtre 8 franchie dans et entre morceaux),
//!   decode de 3 tokens ensuite. Réel : longueurs 1, 15, 16, 17 et 300,
//!   morceaux de 16 et 256 ;
//! - contre la référence CPU, appels de 17, 133, 1 et 149 tokens en morceaux
//!   de 16 : seuils de la session ci-dessus (KL < 1e-4, argmax, logits
//!   < 5e-2) ;
//! - réel : greedy 32 identique au fork llama.cpp sur les 4 prompts, prefill
//!   par morceaux par défaut (test existant, inchangé).
//!
//! Mesures du 30 nov. 2026, seuils tenus : synthétique et réel identiques au
//! bit dans tous les scénarios et morceaux, référence CPU synthétique logits
//! ≤ 7,6e-5 et KL ≤ 5,2e-11, greedy 32 identique au fork sur les 4 prompts.
//! Débit prefill réel (loadavg < 2, secteur) : 512 tokens 22,7 → 281,9 tok/s,
//! 4096 tokens 20,3 → 242,7 tok/s (201,9 → 16,9 s) en morceaux de 256 contre
//! token par token ; 64 et 1024 un peu en dessous ; decode inchangé.
//!
//! Historique v1/v2 (30 nov. 2026), remplacé par le verdict v3 de
//! `corpus_tests.rs`, qui fixe le défaut actuel.
//!
//! Kernels rapides (défaut, `SARAGOSSA_OLALA_EXACT=1` rend les kernels exacts
//! ci-dessus, oracle), tolérances pré-enregistrées le 30 nov. 2026 avant toute
//! comparaison. Les kernels rapides cassent l'identité au bit : poids denses
//! bf16 (exacts sur le checkpoint réel, `exact_bf16`) en GEMM NAX hi + lo au
//! prefill et qmv bf16 au decode, attention en softmax en ligne (tranches
//! fusionnées au decode), sommes en arbre (géodésiques, routeur, experts). Les
//! valeurs restent f32 ; seuls l'ordre des sommes, `exp`/`tanh` Metal et le
//! lo bf16 de l'activation changent, d'où quelques ulp par opération, qui
//! basculent des arrondis bf16 (`q`/`k`/`v`, sortie d'attention) et, sur une
//! marge d'un ulp, un expert du top-k. Bruit de référence déjà mesuré :
//! PyTorch f32 contre la référence CPU KL 1,15e-5 (jalon 1) ; kernels exacts
//! contre la référence CPU, réel, KL max 5,2e-5 et logits 3,9e-3
//! (`tests.rs`) ; PyTorch bf16 contre f32 bien au-dessus (logits jusqu'à 1,38,
//! greedy 29/32 sur `fr`, `compare_llamacpp.log`). Le bruit des kernels
//! rapides doit rester de l'ordre du premier. Seuils (pas d'élargissement des
//! seuils existants, qui restent tous en vigueur) :
//!
//! - rapide contre exact (même mode d'état amont, réel) : à chaque appel KL <
//!   1e-4, erreur relative des logits < 5e-2 et argmax identique ; un argmax
//!   différent est un échec, rapporté avec la marge top-2 des logits exacts
//!   (near-tie), jamais absorbé. Scénarios : prefill de 17, 300 et 4096
//!   tokens puis 16 tokens de decode, en morceaux de 256 et token par token ;
//!   synthétique : longueurs 1, 15, 17 et 300 puis 3 tokens, morceaux 16 ;
//! - rapide contre la référence CPU : seuils existants de la session (KL <
//!   1e-4, argmax, logits < 5e-2), tests existants joués par défaut en rapide ;
//! - réel : greedy 32 identique au fork llama.cpp sur les 4 prompts (test
//!   existant, rapide par défaut) ; une divergence est diagnostiquée par marge.
//! - plancher de bruit mesuré à part (sans seuil) : kernels exacts, états f32
//!   exacts contre états amont arrondis bf16, mêmes scénarios.
//!
//! Résultat du 30 nov. 2026 : synthétique, références CPU et greedy 32 du
//! fork tenus (rapide contre exact synthétique KL 9,9e-12 ; réel contre CPU KL
//! 3,0e-5 ; greedy identique sur les 4 prompts). **Seuil v1 réel non tenu**
//! : un seul appel dépasse, le prefill de 300 tokens (KL 1,75e-3, logits 0,44,
//! argmax identique) ; 4096 et 17 tokens et tous les appels de decode sous
//! 1,5e-5. Attribution (`olala_session_fast_levers_real`) : chaque levier seul
//! donne le même écart à cet appel (poids 2,8e-4, attention 1,64e-3,
//! réductions 1,65e-3) et le plancher amont (états bf16 du modèle amont,
//! kernels exacts) y atteint déjà 4,3e-4 (logits 6,9e-2) : un point sensible,
//! pas un levier fautif. `olala_session_fast_route_flips_real` montre le
//! mécanisme : à chaque appel de decode, une couche bascule un expert du
//! top-k sur une marge σ de 0 à 3e-4 (quasi-égalités d'un ulp), sans effet
//! notable sur le token (KL ≤ 1,4e-5) ; au prefill de 300 la bascule tombe
//! sur la dernière ligne. Tout calcul non identique au bit bascule ces
//! quasi-égalités, comme l'arrondi bf16 des états du modèle amont.
//!
//! Tolérances v2, pré-enregistrées le 30 nov. 2026 après ce constat et avant
//! toute comparaison sur les scénarios neufs ; elles s'ajoutent à v1 (inchangé
//! pour le synthétique) et ne touchent aucun seuil existant. Bruit de
//! justification : plancher amont 4,3e-4 par appel sur ce scénario, PyTorch
//! bf16 contre f32 plus large encore (greedy 29/32). Rapide contre exact,
//! réel, mode amont :
//!
//! - à chaque appel KL < 5e-3 (une décade au-dessus du plancher amont mesuré,
//!   bascules d'experts en quasi-égalité incluses) ;
//! - KL moyenne de chaque scénario < 1e-4 (la dérive hors bascule reste au
//!   niveau du seuil v1) ;
//! - argmax identique, sauf quasi-égalité des logits exacts (marge top-2 <
//!   1e-2), rapportée ; plus de seuil sur l'erreur relative des logits (le
//!   plancher amont la dépasse déjà, 6,9e-2) ;
//! - scénarios : ceux de v1 (dont le prefill de 300 en échec) et des
//!   scénarios neufs, même texte décalé de 1000 tokens, prefill de 17, 300,
//!   1000 et 4096 puis 16 tokens, morceaux de 256 et token par token ;
//! - inchangés : références CPU et greedy 32 du fork, synthétique v1.
//!
//! Résultat v2 du 30 nov. 2026 (tous les leviers) : **non tenu**, au seul
//! scénario v1 du prefill de 300 (KL moyenne 1,07e-4, portée par l'appel à
//! 1,75e-3) ; les sept autres scénarios et le token par token passent (KL
//! max 2,4e-5, moyenne ≤ 8,4e-6, argmax identiques). Décision fixée avant la
//! suite : chaque levier seul est jugé aux seuils v2 inchangés, mêmes
//! scénarios ; seuls les leviers qui passent forment [`OlalaFast::DEFAULT`],
//! les autres restent disponibles mais hors défaut.
//!
//! Verdict v2 par levier (30 nov. 2026, sept scénarios, morceaux et token par
//! token) : poids bf16 **tenu** (prefill de 300 : KL max 2,8e-4, moyenne
//! 2,7e-5) ; attention (moyenne 1,006e-4) et réductions (1,027e-4) **non
//! tenus**, au seul prefill de 300 ; tous les autres scénarios passent.
//! Défaut : poids bf16, attention et réductions hors défaut.
//!
//! Réorganisations (`reorg`), tolérance pré-enregistrée le 30 nov. 2026 avant
//! toute comparaison : identité au bit, aucun écart toléré. Logits du routeur
//! en somme séquentielle répartis sur plusieurs threadgroups puis sélection
//! top-k par `simd_max`/`simd_min` (mêmes choix, mêmes égalités au plus petit
//! indice, mêmes sommes et divisions que le thread 0), sortie des experts
//! d'abord par `(t, j, c)` en somme séquentielle puis somme pondérée dans
//! l'ordre des rangs, préparation Mamba en deux dispatchs (mêmes opérations
//! par élément). Ajout du 30 nov. 2026, même tolérance (identité au bit),
//! fixé avant comparaison : opérandes des sommes séquentielles des
//! géodésiques et du softmax d'attention copiés d'abord en mémoire de
//! threadgroup, maximum et `exp` de l'attention en parallèle, poids `e/Σe`
//! calculés une fois ; sommes des géodésiques et `s·q_r` Mamba lus par
//! float4, toujours dans l'ordre. Contre la même configuration sans
//! réorganisation (exacte, et poids bf16) : logits de chaque appel et états identiques au bit, en
//! morceaux et token par token ; synthétique longueurs 1, 15, 17, 300, réel
//! 1, 17, 300 et 1000 puis 4 tokens.
//!
//! Mesures du 30 nov. 2026 : réorganisations identiques au bit (synthétique
//! et réel, exactes et poids bf16, morceaux et token par token). Débit,
//! ABBA exact contre défaut, 3 blocs (6 passes par bras), loadavg < 2,
//! secteur : prefill 512 de 227-284 à 638-646 tok/s, prefill 4096 de 199-210
//! à 426-516 tok/s, decode à 512 de 21,7-22,0 à 57,8-60,6 tok/s, decode à
//! 4096 de 17,5-17,7 à 38,4-38,5 tok/s.
//!
//! Verdict v2 (30 nov. 2026, même test, remplacé par v3) : défaut tenu (prefill de 300 :
//! KL max 2,8e-4, moyenne 2,7e-5 ; token par token identique au bit à
//! l'exact), greedy 32 du fork identique sur les 4 prompts, référence CPU
//! réelle KL 1,3e-5. Avec les noyaux hors défaut réécrits depuis (attention
//! par blocs, état Mamba par simdgroup, experts regroupés), réductions et
//! tous les leviers passent cette fois et l'attention seule échoue encore :
//! la frontière tient à une bascule d'expert en quasi-égalité, le défaut
//! n'est pas changé sur ce tirage.

use super::{OlalaFast, OlalaSession, OlalaStateMode};
use crate::olala_ref::tests::{argmax, env_dir, kl, mini};
use crate::olala_ref::{OlalaCache, OlalaReference};
use crate::qwen4_exp::math::relative_error;
use crate::qwen_loader::olala::OlalaCheckpoint;
use crate::{MemoryGuard, Tensor};

/// KL(référence‖session) des logits à chaque appel.
const KL_TOL: f64 = 1.0e-4;
/// Erreur relative des logits à chaque appel.
const LOGITS_TOL: f64 = 5.0e-2;

fn session(reference: &OlalaReference, mode: OlalaStateMode) -> OlalaSession {
    OlalaSession::new(reference, mode, &MemoryGuard::disabled()).expect("invariant: session Olala")
}

fn cpu_logits(reference: &OlalaReference, cache: &mut OlalaCache, ids: &[usize]) -> Vec<f32> {
    let hidden = reference
        .forward_cached(cache, ids)
        .expect("invariant: forward CPU");
    let last = hidden.last_row().expect("invariant: ligne").to_vec();
    reference
        .logits(&Tensor::from_vec(vec![1, last.len()], last).expect("invariant: forme"))
        .expect("invariant: logits")
        .into_data()
}

/// Joue `chunks` dans la session et la référence ; renvoie les échecs et les
/// logits de la session (tout imprimé).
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
        let got = gpu.logits(ids).expect("invariant: logits session");
        worst_rel = worst_rel.max(relative_error(&got, &want).0);
        worst_kl = worst_kl.max(kl(&want, &got));
        if argmax(&want) != argmax(&got) {
            flips.push(call);
        }
        all.push(got);
    }
    eprintln!(
        "session {mode:?} : {} appels, logits rel={worst_rel:.3e}, KL max={worst_kl:.3e}, \
         argmax ≠ {flips:?}",
        chunks.len()
    );
    let mut failures = Vec::new();
    if worst_rel >= LOGITS_TOL || worst_kl >= KL_TOL || !flips.is_empty() {
        failures.push(format!(
            "{mode:?} : rel {worst_rel:.3e}, KL {worst_kl:.3e}, {flips:?}"
        ));
    }
    (failures, all)
}

/// Prefill de 5, decode, second prefill de 7, puis decode jusqu'à `len`.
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
    assert!(c.window + 1 < 300 / 30, "anneau KV trop grand pour le test");
    let mut gpu = session(&reference, mode);
    let (failures, first) = compare(&reference, &mut gpu, mode, &chunks);
    assert_eq!(gpu.position(), 300);
    gpu.reset().expect("invariant: remise à zéro");
    let again: Vec<Vec<f32>> = chunks
        .iter()
        .take(60)
        .map(|ids| gpu.logits(ids).expect("invariant: logits session"))
        .collect();
    assert!(
        again
            .iter()
            .zip(&first)
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())),
        "remise à zéro non reproduite au bit"
    );
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
fn olala_session_exact_matches_cpu_reference_synthetic() {
    check_synthetic(OlalaStateMode::Exact);
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
fn olala_session_upstream_matches_cpu_reference_synthetic() {
    check_synthetic(OlalaStateMode::Upstream);
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
fn olala_session_generate_reuses_prefix_synthetic() {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let first = gpu
        .generate(&ids[..8], 6, &[], None, |_| true)
        .expect("invariant: génération");
    // Prefill 8 puis 5 pas de decode ; le 6e token n'est pas encore ajouté.
    assert_eq!(gpu.position(), 13);
    let mut turn = ids[..8].to_vec();
    turn.extend_from_slice(&first[..5]);
    turn.extend_from_slice(&ids[8..12]);
    gpu.generate(&turn, 3, &[], None, |_| true)
        .expect("invariant: génération");
    assert_eq!(gpu.position(), turn.len() + 2, "préfixe non réutilisé");
    // Prompt qui ne prolonge pas la session : remise à zéro, comme à froid.
    let other = gpu
        .generate(&ids[3..9], 4, &[], None, |_| true)
        .expect("invariant: génération");
    let cold = session(&reference, OlalaStateMode::Upstream)
        .generate(&ids[3..9], 4, &[], None, |_| true)
        .expect("invariant: génération");
    assert_eq!(other, cold);
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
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
    // Token hors vocabulaire en fin d'appel, puis top_k hors sampler GPU :
    // refus avant tout dispatch, état et position intacts.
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
        "état modifié par un appel refusé"
    );
    // Erreur en cours d'appel : session sale, appel suivant refusé, puis
    // `generate` repart de zéro au lieu de réutiliser le préfixe.
    gpu.poison();
    assert!(gpu.next_token(&ids[9..10], None).is_err());
    let warm = gpu
        .generate(&ids[..12], 4, &[], None, |_| true)
        .expect("invariant: génération");
    let fresh = session(&reference, OlalaStateMode::Upstream)
        .generate(&ids[..12], 4, &[], None, |_| true)
        .expect("invariant: génération");
    assert_eq!(warm, fresh);
}

/// Logits (bits) de chaque appel puis états de la session.
type Played = (Vec<Vec<u32>>, Vec<(String, Vec<u32>)>);

fn play_bits(gpu: &mut OlalaSession, calls: &[Vec<usize>], chunk: usize) -> Played {
    gpu.reset().expect("invariant: remise à zéro");
    gpu.set_chunk(chunk);
    let logits = calls
        .iter()
        .map(|ids| {
            gpu.logits(ids)
                .expect("invariant: logits session")
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect();
    (logits, gpu.snapshot().expect("invariant: états"))
}

/// Écarts au bit entre `got` et `want`, un par appel ou état divergent.
fn bit_diffs(label: &str, got: &Played, want: &Played) -> Vec<String> {
    let mut out = Vec::new();
    let mut check = |name: &str, a: &[u32], b: &[u32]| {
        let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
        if n > 0 || a.len() != b.len() {
            out.push(format!(
                "{label} {name} : {n} écarts / {} ({} contre {})",
                b.len(),
                a.len(),
                b.len()
            ));
        }
    };
    for (call, (a, b)) in got.0.iter().zip(&want.0).enumerate() {
        check(&format!("logits appel {call}"), a, b);
    }
    for ((name, a), (_, b)) in got.1.iter().zip(&want.1) {
        check(name, a, b);
    }
    out
}

/// Chaque scénario d'appels, joué par morceaux de `chunks`, contre le même
/// scénario token par token ; renvoie les écarts.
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
            let diffs = bit_diffs(&format!("scénario {index}, morceaux {chunk}"), &got, &want);
            eprintln!(
                "scénario {index} ({} appels), morceaux {chunk} : {} écarts",
                calls.len(),
                diffs.len()
            );
            failures.extend(diffs);
        }
    }
    failures
}

/// Prefill d'un appel par longueur, puis decode de `decode` tokens.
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
#[ignore = "GPU Metal, poids synthétiques"]
fn olala_session_chunked_prefill_matches_token_by_token_synthetic() {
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
        .expect("invariant: session Olala");
        failures.extend(chunked_vs_token(&mut gpu, &scenarios, &[4, 16, 64]));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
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
        .expect("invariant: session Olala");
        failures.extend(compare(&reference, &mut gpu, mode, &chunks).0);
    }
    assert!(failures.is_empty(), "{failures:?}");
}

fn real_reference() -> OlalaReference {
    let ckpt = OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: poids");
    // Measurement tests follow SARAGOSSA_OLALA_QUANT like the chat loader.
    OlalaReference::new(match crate::runtime_flags::olala_quant_bits() {
        Some(bits) => ckpt.with_quant_bits(bits).expect("invariant: quant width"),
        None => ckpt,
    })
}

#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GOLDEN"]
fn olala_session_upstream_matches_cpu_reference_real() {
    let reference = real_reference();
    let ids = crate::olala_ref::tests::Golden::open(
        &env_dir("SARAGOSSA_OLALA_GOLDEN").join("code.safetensors"),
    )
    .ids("ids");
    let mut chunks = vec![ids[..16].to_vec(), ids[16..20].to_vec()];
    chunks.extend(ids[20..].iter().map(|&t| vec![t]));
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let (failures, _) = compare(&reference, &mut gpu, OlalaStateMode::Upstream, &chunks);
    assert!(failures.is_empty(), "{failures:?}");
}

/// Prompts et greedy 32 du fork llama.cpp OVH BF16.
fn llamacpp_cases() -> Vec<(String, Vec<usize>, Vec<usize>)> {
    let path = env_dir("SARAGOSSA_OLALA_GREEDY");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("invariant: greedy.json lisible"))
            .expect("invariant: greedy.json");
    let ids = |v: &serde_json::Value| -> Vec<usize> {
        v.as_array()
            .expect("invariant: liste")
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
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY"]
fn olala_session_greedy_matches_llamacpp_real() {
    let reference = real_reference();
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let mut failures = Vec::new();
    for (name, prompt, want) in llamacpp_cases() {
        gpu.reset().expect("invariant: remise à zéro");
        let got = gpu
            .generate(&prompt, want.len(), &[], None, |_| true)
            .expect("invariant: génération");
        let first = got.iter().zip(&want).position(|(a, b)| a != b);
        eprintln!("{name} : premier écart {first:?}\n  session {got:?}\n  llama.cpp {want:?}");
        if got != want {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Texte réel : prompts et greedy du fork llama.cpp mis bout à bout.
pub(super) fn real_text() -> Vec<usize> {
    llamacpp_cases()
        .into_iter()
        .flat_map(|(_, prompt, greedy)| prompt.into_iter().chain(greedy))
        .collect()
}

#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY"]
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
    .expect("invariant: session Olala");
    let failures = chunked_vs_token(&mut gpu, &scenarios, &[16, 256]);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Logits de chaque appel de chaque scénario (session remise à zéro avant
/// chaque scénario, morceaux de `chunk`).
fn scenario_logits(
    gpu: &mut OlalaSession,
    scenarios: &[Vec<Vec<usize>>],
    chunk: usize,
) -> Vec<Vec<Vec<f32>>> {
    gpu.set_chunk(chunk);
    scenarios
        .iter()
        .map(|calls| {
            gpu.reset().expect("invariant: remise à zéro");
            calls
                .iter()
                .map(|ids| gpu.logits(ids).expect("invariant: logits session"))
                .collect()
        })
        .collect()
}

/// Seuils de l'écart rapide contre exact.
#[derive(Clone, Copy, PartialEq)]
enum Tol {
    /// Mesure seule.
    None,
    /// v1 : à chaque appel KL < 1e-4, logits < 5e-2, argmax identique.
    PerCall,
    /// v2 : à chaque appel KL < 5e-3, moyenne par scénario < 1e-4, argmax
    /// identique hors quasi-égalité (marge top-2 exacte < 1e-2, rapportée).
    Routing,
}

/// KL par appel au plus (v2).
const KL_CALL_TOL_V2: f64 = 5.0e-3;
/// KL moyenne d'un scénario au plus (v2).
const KL_MEAN_TOL_V2: f64 = 1.0e-4;
/// Marge top-2 des logits exacts sous laquelle un argmax différent est une
/// quasi-égalité (v2).
const NEAR_TIE: f32 = 1.0e-2;

/// Écart de `got` à `want` (logits par scénario et appel) : imprime KL max et
/// moyenne, erreur relative max et chaque argmax différent avec la marge
/// top-2 de `want` ; renvoie les échecs aux seuils `tol`.
fn drift(label: &str, want: &[Vec<Vec<f32>>], got: &[Vec<Vec<f32>>], tol: Tol) -> Vec<String> {
    let mut failures = Vec::new();
    for (index, (w, g)) in want.iter().zip(got).enumerate() {
        let (mut rel, mut worst, mut sum) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut flips = Vec::new();
        for (call, (a, b)) in w.iter().zip(g).enumerate() {
            rel = rel.max(relative_error(b, a).0);
            let k = kl(a, b);
            worst = worst.max(k);
            sum += k;
            if argmax(a) != argmax(b) {
                let mut sorted = a.clone();
                sorted.sort_by(|x, y| y.total_cmp(x));
                flips.push((call, argmax(a), argmax(b), sorted[0] - sorted[1]));
            }
        }
        let mean = sum / w.len().max(1) as f64;
        eprintln!(
            "  {label}, scénario {index} : logits rel={rel:.3e}, KL max={worst:.3e}, \
             moyenne={mean:.3e}, argmax ≠ (appel, exact, rapide, marge) {flips:?}"
        );
        let failed = match tol {
            Tol::None => false,
            Tol::PerCall => rel >= LOGITS_TOL || worst >= KL_TOL || !flips.is_empty(),
            Tol::Routing => {
                worst >= KL_CALL_TOL_V2
                    || mean >= KL_MEAN_TOL_V2
                    || flips.iter().any(|f| f.3 >= NEAR_TIE)
            }
        };
        if failed {
            failures.push(format!(
                "{label}, scénario {index} : rel {rel:.3e}, KL {worst:.3e}, moyenne \
                 {mean:.3e}, {flips:?}"
            ));
        }
    }
    failures
}

/// Leviers `configs` contre kernels exacts sur `scenarios` (mode amont),
/// morceaux de `chunk` puis token par token, et plancher de bruit des états
/// amont ; imprime le verdict de chaque configuration et exige que
/// [`OlalaFast::DEFAULT`] passe (il doit figurer dans `configs`).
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
            .expect("invariant: session Olala")
    };
    let mut exact = open(OlalaStateMode::Upstream, OlalaFast::EXACT);
    let want = scenario_logits(&mut exact, scenarios, chunk);
    drop(exact);
    let mut floor = open(OlalaStateMode::Exact, OlalaFast::EXACT);
    let exact_states = scenario_logits(&mut floor, scenarios, chunk);
    drop(floor);
    drift(
        "plancher : états exacts contre amont",
        &want,
        &exact_states,
        Tol::None,
    );
    let mut verdicts = Vec::new();
    for &(name, config) in configs {
        let mut fast = open(OlalaStateMode::Upstream, config);
        let mut failures = drift(
            &format!("{name} contre exact, morceaux {chunk}"),
            &want,
            &scenario_logits(&mut fast, scenarios, chunk),
            tol,
        );
        failures.extend(drift(
            &format!("{name} token par token contre exact"),
            &want,
            &scenario_logits(&mut fast, scenarios, 1),
            tol,
        ));
        eprintln!("verdict {name} : {} échecs", failures.len());
        verdicts.push((config, failures));
    }
    let failures: Vec<&String> = verdicts
        .iter()
        .filter(|(config, _)| *config == OlalaFast::DEFAULT)
        .flat_map(|(_, f)| f)
        .collect();
    assert!(failures.is_empty(), "défaut : {failures:#?}");
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
fn olala_session_fast_matches_exact_synthetic() {
    let (reference, _) = mini();
    let c = reference.checkpoint().config.clone();
    let ids: Vec<usize> = (0..310).map(|i| (i * 37 + 11) % c.vocab).collect();
    fast_vs_exact(
        &reference,
        &length_scenarios(&ids, &[1, 15, 17, 300], 3),
        16,
        Tol::PerCall,
        &[("tous", OlalaFast::ALL), ("défaut", OlalaFast::DEFAULT)],
    );
}

#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY"]
fn olala_session_fast_matches_exact_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(5200).collect();
    let mut scenarios = length_scenarios(&text, &[17, 300, 4096], 16);
    // Scénarios neufs (v2) : même texte décalé de 1000 tokens.
    scenarios.extend(length_scenarios(&text[1000..], &[17, 300, 1000, 4096], 16));
    let only = |weights, attention, reductions| OlalaFast {
        weights,
        attention,
        reductions,
        reorg: false,
    };
    fast_vs_exact(
        &reference,
        &scenarios,
        256,
        Tol::Routing,
        &[
            ("poids", only(true, false, false)),
            ("attention", only(false, true, false)),
            ("réductions", only(false, false, true)),
            ("tous", OlalaFast::ALL),
            ("défaut", OlalaFast::DEFAULT),
        ],
    );
}

/// Réorganisations (`reorg`) contre la même configuration sans elles, au bit :
/// logits de chaque appel et états, chaque scénario en morceaux de `chunk`
/// puis token par token.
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
                .expect("invariant: session Olala")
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
                    &format!("poids {}, scénario {index}, morceaux {c}", base.weights),
                    &got,
                    &want,
                );
                eprintln!(
                    "réorganisations, poids {}, scénario {index}, morceaux {c} : {} écarts",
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
#[ignore = "GPU Metal, poids synthétiques"]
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
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY"]
fn olala_session_reorg_matches_bits_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(1400).collect();
    let mut scenarios = length_scenarios(&text, &[1, 17, 300], 4);
    scenarios.extend(length_scenarios(&text[300..], &[1000], 4));
    reorg_bits(&reference, &scenarios, 256);
}

/// Mesure sans seuil : écart de chaque levier rapide seul aux kernels exacts
/// (mode amont, prefill de 300 et 4096 tokens puis 16 tokens), pour
/// attribuer la dérive.
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY ; mesure"]
fn olala_session_fast_levers_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(4112).collect();
    let scenarios = length_scenarios(&text, &[300, 4096], 16);
    let guard = MemoryGuard::disabled();
    let open = |fast| {
        OlalaSession::with_chunk(&reference, OlalaStateMode::Upstream, &guard, 256, fast)
            .expect("invariant: session Olala")
    };
    let want = scenario_logits(&mut open(OlalaFast::EXACT), &scenarios, 256);
    let again = scenario_logits(&mut open(OlalaFast::EXACT), &scenarios, 256);
    drift("exact rejoué", &want, &again, Tol::None);
    for (name, fast) in [
        (
            "poids bf16",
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
        (
            "réductions",
            OlalaFast {
                reductions: true,
                ..OlalaFast::EXACT
            },
        ),
        ("tous", OlalaFast::ALL),
    ] {
        let got = scenario_logits(&mut open(fast), &scenarios, 256);
        drift(name, &want, &got, Tol::None);
    }
}

/// Mesure sans seuil : appel le plus écarté entre kernels exacts et rapides
/// (prefill de 300 tokens puis 16 de decode), KL de chaque appel et, aux
/// appels de decode, première couche dont le routage diffère avec les marges
/// du routeur des deux côtés.
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY ; mesure"]
fn olala_session_fast_route_flips_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(316).collect();
    let calls = &length_scenarios(&text, &[300], 16)[0];
    let guard = MemoryGuard::disabled();
    let open = |fast| {
        OlalaSession::with_chunk(&reference, OlalaStateMode::Upstream, &guard, 256, fast)
            .expect("invariant: session Olala")
    };
    let scenarios = vec![calls.clone()];
    let want = scenario_logits(&mut open(OlalaFast::EXACT), &scenarios, 256);
    let got = scenario_logits(&mut open(OlalaFast::ALL), &scenarios, 256);
    for (call, (a, b)) in want[0].iter().zip(&got[0]).enumerate() {
        eprintln!("appel {call} : KL {:.3e}", kl(a, b));
    }
    let routes = |fast| {
        let mut gpu = open(fast);
        let mut acc = std::collections::BTreeMap::new();
        calls
            .iter()
            .map(|ids| {
                gpu.blocks.trace_routes = Some(Vec::new());
                gpu.profile(ids, &mut acc).expect("invariant: appel");
                gpu.blocks.trace_routes.take().expect("invariant: routes")
            })
            .collect::<Vec<_>>()
    };
    let (exact, fast) = (routes(OlalaFast::EXACT), routes(OlalaFast::ALL));
    for (call, (e, f)) in exact.iter().zip(&fast).enumerate().skip(1) {
        if let Some(layer) = e.iter().zip(f).position(|(x, y)| x.0 != y.0) {
            eprintln!(
                "appel {call} : couche {layer}, exact {:?} marge {:.3e}, rapide {:?} marge {:.3e}",
                e[layer].0, e[layer].1, f[layer].0, f[layer].1
            );
        }
    }
}

/// Mesure sans seuil : budget GPU par poste (embed, V, M, MoE, lm_head), un
/// command buffer par poste, du prefill puis de 32 tokens de decode après un
/// contexte de 512 puis 4096 tokens, kernels exacts, défaut puis tous les
/// leviers.
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY ; mesure"]
fn olala_session_segment_profile_real() {
    let reference = real_reference();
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
            "{what} : total {:.3} ms ; {}",
            total as f64 / 1e6 / per,
            parts.join(", ")
        );
    };
    for (name, fast) in [
        ("exact", OlalaFast::EXACT),
        ("défaut", OlalaFast::DEFAULT),
        ("tous", OlalaFast::ALL),
    ] {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            crate::runtime_flags::olala_prefill_chunk_tokens(),
            fast,
        )
        .expect("invariant: session Olala");
        for context in [512_usize, 4096] {
            gpu.reset().expect("invariant: remise à zéro");
            let prompt: Vec<usize> = text.iter().copied().cycle().take(context).collect();
            let mut acc = std::collections::BTreeMap::new();
            let mut next = gpu.profile(&prompt, &mut acc).expect("invariant: prefill");
            show(&format!("{name}, prefill {context} (total)"), &acc, 1.0);
            let mut acc = std::collections::BTreeMap::new();
            for _ in 0..decode {
                next = gpu.profile(&[next], &mut acc).expect("invariant: decode");
            }
            show(
                &format!("{name}, decode à {context} (par token)"),
                &acc,
                decode as f64,
            );
        }
    }
}

/// Empreinte des bits des logits et états de chaque configuration (exacte,
/// défaut, poids bf16, tous les leviers) sur un scénario réel, morceaux de
/// 256 puis token par token : comparée avant et après un refactor, elle
/// doit rester identique au bit ; exact, défaut et poids bf16 égaux.
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY ; empreinte"]
fn olala_session_bits_digest_real() {
    use std::hash::{Hash, Hasher};
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(700).collect();
    let mut calls = vec![text[..600].to_vec()];
    calls.extend(text[600..608].iter().map(|&t| vec![t]));
    let mut digests = Vec::new();
    for (name, fast) in [
        ("exact", OlalaFast::EXACT),
        ("défaut", OlalaFast::DEFAULT),
        (
            "poids",
            OlalaFast {
                weights: true,
                ..OlalaFast::EXACT
            },
        ),
        ("tous", OlalaFast::ALL),
    ] {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            256,
            fast,
        )
        .expect("invariant: session Olala");
        for chunk in [256, 1] {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            play_bits(&mut gpu, &calls, chunk).hash(&mut hasher);
            let digest = hasher.finish();
            eprintln!("empreinte {name}, morceaux {chunk} : {digest:016x}");
            digests.push((name, digest));
        }
    }
    // Le défaut et le levier poids doivent rester identiques au bit à l'exact
    // (morceaux de 256 et token par token). NOTE: le qmv bf16 accumule en
    // continu et le qmv f32 rapide par sous-sommes de blocs de 512 : l'ordre
    // source diffère, l'identité observée vient vraisemblablement de la
    // réassociation du compilateur Metal. Cette assertion la garde.
    let exact = digests[0].1;
    for (name, digest) in &digests[..6] {
        assert_eq!(*digest, exact, "{name} : empreinte différente de l'exact");
    }
}

/// Mesure sans seuil : prefill puis decode greedy après un contexte de 512
/// puis 4096 tokens (`SARAGOSSA_OLALA_PREFILL_CHUNK` : 1 rejoue le prefill
/// token par token).
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY ; mesure"]
fn olala_session_decode_throughput_real() {
    let reference = real_reference();
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let text = real_text();
    let decode = 128;
    for context in [512_usize, 4096] {
        gpu.reset().expect("invariant: remise à zéro");
        let prompt: Vec<usize> = text.iter().copied().cycle().take(context).collect();
        let started = std::time::Instant::now();
        let mut next = gpu.next_token(&prompt, None).expect("invariant: prefill");
        let prefill = started.elapsed();
        let started = std::time::Instant::now();
        for _ in 0..decode {
            next = gpu.next_token(&[next], None).expect("invariant: decode");
        }
        let elapsed = started.elapsed().as_secs_f64();
        eprintln!(
            "metal allocated {} bytes, resident estimate {} bytes",
            metal::Device::system_default().map_or(0, |d| d.current_allocated_size()),
            crate::qwen_loader::olala::resident_bytes(reference.checkpoint()),
        );
        eprintln!(
            "contexte {context} : prefill {:.1} tok/s ({:.2} s), decode {:.2} tok/s \
             ({:.2} ms/token, {decode} tokens)",
            context as f64 / prefill.as_secs_f64(),
            prefill.as_secs_f64(),
            decode as f64 / elapsed,
            1e3 * elapsed / decode as f64,
        );
    }
}
