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

/// Mesure sans seuil : decode greedy après un contexte de 512 puis 4096
/// tokens (prefill joué token par token).
#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GREEDY ; mesure"]
fn olala_session_decode_throughput_real() {
    let reference = real_reference();
    let mut gpu = session(&reference, OlalaStateMode::Upstream);
    let text: Vec<usize> = llamacpp_cases()
        .into_iter()
        .flat_map(|(_, prompt, greedy)| prompt.into_iter().chain(greedy))
        .collect();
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
