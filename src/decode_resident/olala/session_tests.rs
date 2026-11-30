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

use super::{OlalaSession, OlalaStateMode};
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
        let mut gpu =
            OlalaSession::with_chunk(&reference, mode, &MemoryGuard::disabled(), 64, true)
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
        let mut gpu =
            OlalaSession::with_chunk(&reference, mode, &MemoryGuard::disabled(), 16, true)
                .expect("invariant: session Olala");
        failures.extend(compare(&reference, &mut gpu, mode, &chunks).0);
    }
    assert!(failures.is_empty(), "{failures:?}");
}

fn real_reference() -> OlalaReference {
    OlalaReference::new(
        OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: poids"),
    )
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
fn real_text() -> Vec<usize> {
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
        true,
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

/// Écart de `got` à `want` (logits par scénario et appel) : imprime KL et
/// erreur relative max et chaque argmax différent avec la marge top-2 de
/// `want` ; renvoie les échecs aux seuils de la session si `check`.
fn drift(label: &str, want: &[Vec<Vec<f32>>], got: &[Vec<Vec<f32>>], check: bool) -> Vec<String> {
    let (mut worst_rel, mut worst_kl) = (0.0_f64, 0.0_f64);
    let mut flips = Vec::new();
    for (index, (w, g)) in want.iter().zip(got).enumerate() {
        for (call, (a, b)) in w.iter().zip(g).enumerate() {
            worst_rel = worst_rel.max(relative_error(b, a).0);
            worst_kl = worst_kl.max(kl(a, b));
            if argmax(a) != argmax(b) {
                let mut sorted = a.clone();
                sorted.sort_by(|x, y| y.total_cmp(x));
                flips.push(format!(
                    "scénario {index} appel {call} : {} → {} (marge top-2 {:.3e})",
                    argmax(a),
                    argmax(b),
                    sorted[0] - sorted[1]
                ));
            }
        }
    }
    eprintln!("{label} : logits rel={worst_rel:.3e}, KL max={worst_kl:.3e}, argmax ≠ {flips:?}");
    if check && (worst_rel >= LOGITS_TOL || worst_kl >= KL_TOL || !flips.is_empty()) {
        vec![format!(
            "{label} : rel {worst_rel:.3e}, KL {worst_kl:.3e}, {flips:?}"
        )]
    } else {
        Vec::new()
    }
}

/// Kernels rapides contre exacts sur `scenarios` (mode amont), morceaux de
/// `chunk` puis token par token, et plancher de bruit des états amont.
fn fast_vs_exact(reference: &OlalaReference, scenarios: &[Vec<Vec<usize>>], chunk: usize) {
    let guard = MemoryGuard::disabled();
    let open = |mode, exact| {
        OlalaSession::with_chunk(reference, mode, &guard, chunk, exact)
            .expect("invariant: session Olala")
    };
    let mut exact = open(OlalaStateMode::Upstream, true);
    let want = scenario_logits(&mut exact, scenarios, chunk);
    drop(exact);
    let mut floor = open(OlalaStateMode::Exact, true);
    let exact_states = scenario_logits(&mut floor, scenarios, chunk);
    drop(floor);
    drift(
        "plancher : états exacts contre amont",
        &want,
        &exact_states,
        false,
    );
    let mut fast = open(OlalaStateMode::Upstream, false);
    let mut failures = drift(
        &format!("rapide contre exact, morceaux {chunk}"),
        &want,
        &scenario_logits(&mut fast, scenarios, chunk),
        true,
    );
    failures.extend(drift(
        "rapide token par token contre exact",
        &want,
        &scenario_logits(&mut fast, scenarios, 1),
        true,
    ));
    assert!(failures.is_empty(), "{failures:#?}");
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
    );
}

#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY"]
fn olala_session_fast_matches_exact_real() {
    let reference = real_reference();
    let text: Vec<usize> = real_text().into_iter().cycle().take(4112).collect();
    fast_vs_exact(
        &reference,
        &length_scenarios(&text, &[17, 300, 4096], 16),
        256,
    );
}

/// Mesure sans seuil : budget GPU par poste (embed, V, M, MoE, lm_head), un
/// command buffer par poste, du prefill puis de 32 tokens de decode après un
/// contexte de 512 puis 4096 tokens.
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY ; mesure"]
fn olala_session_segment_profile_real() {
    let reference = real_reference();
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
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
    for context in [512_usize, 4096] {
        gpu.reset().expect("invariant: remise à zéro");
        let prompt: Vec<usize> = text.iter().copied().cycle().take(context).collect();
        let mut acc = std::collections::BTreeMap::new();
        let mut next = gpu.profile(&prompt, &mut acc).expect("invariant: prefill");
        show(&format!("prefill {context} (total)"), &acc, 1.0);
        let mut acc = std::collections::BTreeMap::new();
        for _ in 0..decode {
            next = gpu.profile(&[next], &mut acc).expect("invariant: decode");
        }
        show(
            &format!("decode à {context} (par token)"),
            &acc,
            decode as f64,
        );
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
            "contexte {context} : prefill {:.1} tok/s ({:.2} s), decode {:.2} tok/s \
             ({:.2} ms/token, {decode} tokens)",
            context as f64 / prefill.as_secs_f64(),
            prefill.as_secs_f64(),
            decode as f64 / elapsed,
            1e3 * elapsed / decode as f64,
        );
    }
}
