//! Corpus v3 : goldens greedy 128 du fork llama.cpp OVH BF16 sur 113 prompts
//! (`SARAGOSSA_OLALA_CORPUS`, `greedy.json` produit par
//! `olala-ref/scripts/greedy_corpus_v3.py`) ; plancher de bruit, puis
//! leviers rapides jugés aux tolérances v3.
//!
//! Chaque cas est joué en greedy forcé : prefill du prompt, puis les tokens
//! du fork un par un ; à chaque pas, les logits de la session donnent la KL
//! contre les kernels exacts (distribution complète), la KL tronquée contre
//! le fork (ses 20 meilleurs logprobs) et l'argmax. Tant que l'argmax suit le
//! fork, le greedy forcé est le greedy libre : l'accord sur N tokens est
//! « aucun argmax différent avant N ».
//!
//! Plancher mesuré le 30 nov. 2026 (`olala_corpus_floor_real`), avant toute
//! comparaison des leviers, 113 cas, 14 434 tokens forcés :
//!
//! - kernels exacts contre le fork : KL tronquée top-20 moyenne 3,85e-2, p99
//!   8,5e-2 ; accord greedy 76/113 sur 32 tokens, 46/113 sur 128 ; écarts
//!   jusqu'à des marges du fork de 13 nats, sur des tokens d'octets
//!   (émoji, `π`) que le fork donne sûrs et que la référence moins ;
//! - états f32 exacts contre états amont arrondis bf16 (bruit propre du
//!   modèle amont, kernels exacts) : KL par token moyenne 5,38e-4, p50
//!   1,05e-5, p99 6,84e-3, max 1,09 ;
//! - kernels exacts contre la référence CPU f32 (16 cas de ≤ 200 tokens, 16
//!   pas, 256 tokens) : KL moyenne 1,17e-3, p99 4,14e-3, max 0,25 ; 5 cas sur
//!   16 quittent le greedy du fork avant la référence ou après, marges du
//!   fork à ces écarts au plus 0,51 nat.
//!
//! Tolérances v3, pré-enregistrées le 30 nov. 2026 sur ce plancher, avant
//! toute comparaison des leviers (v1/v2 ne servent pas de critère) ; mode
//! amont, contre les kernels exacts, tout le corpus :
//!
//! - KL par token moyenne < 5,4e-4 et p99 < 6,8e-3 : le bruit d'arrondi bf16
//!   des états du modèle amont, plancher le plus large en échantillon et sous
//!   celui des kernels exacts contre la référence CPU (1,17e-3) ;
//! - greedy : un premier écart au fork que les kernels exacts n'ont pas au
//!   même pas n'est admis que si la marge du fork y est < 0,51 nat (marge
//!   maximale des écarts entre kernels exacts et référence CPU) ; taux
//!   d'accord à 32 et 128 tokens rapportés.
//!
//! Le défaut est la configuration la plus rapide qui tient v3.
//!
//! Verdict v3 du 30 nov. 2026 (`olala_corpus_v3_real`, même corpus) :
//!
//! | configuration | KL moy | KL p99 | accord 32 / 128 | v3 |
//! |---|---|---|---|---|
//! | exact | 0 | 0 | 76 / 46 | tenu |
//! | poids bf16 + reorg | 6,56e-4 | 6,21e-3 | 76 / 45 | moyenne ≥ 5,4e-4 |
//! | + attention en ligne | 5,34e-4 | 7,13e-3 | 78 / 43 | p99 ; écart `bash_loop` marge 0,73 |
//! | + sommes en arbre | 5,17e-4 | 6,84e-3 | 78 / 45 | p99 ; écart `chat_pt` marge 1,87 |
//! | tous | 5,96e-4 | 6,89e-3 | 80 / 44 | moyenne, p99, 2 écarts |
//!
//! Aucun levier numérique ne tient v3 : leurs statistiques tombent sur le
//! plancher (états bf16 amont : 5,38e-4 / 6,84e-3) et le franchissent par
//! les mêmes bascules rares (KL max 0,73 à 1,08, médiane ≤ 1,7e-5). Les
//! réorganisations, identiques au bit, tiennent v3 trivialement : défaut.
//!
//! Correctifs du 1er déc. 2026, v3 inchangée, rejugés sur le même corpus :
//!
//! - poids bf16 : cause localisée au seul prefill (au decode le qmv bf16 est
//!   identique au bit à l'exact) : le GEMM NAX hi + lo tronque l'activation à
//!   ~16 bits et change l'ordre des sommes. Correctif : qmv bf16 (lignes de
//!   16) au prefill aussi. Empreinte identique à l'exact, KL 0 sur les 14 434
//!   tokens, accord 76/46 comme l'exact : **tenu** ;
//! - réorganisations, avec experts regroupés exacts au prefill : KL 0,
//!   **tenu** ;
//! - attention en ligne : KL moy 4,69e-4, p99 6,31e-3, mais 3 écarts au
//!   fork hors quasi-égalité (`bash_loop`, `chat_pt`, `multi_quiz`) :
//!   **non tenu** ;
//! - sommes en arbre : KL moy 7,03e-4, p99 8,24e-3, 1 écart : **non tenu** ;
//! - tous : KL moy 6,46e-4, p99 7,52e-3, 3 écarts : **non tenu**.
//!
//! Ni le softmax en ligne (renormalisation `exp(m − m')`) ni les sommes en
//! arbre n'ont de variante identique au bit à l'ordre séquentiel de l'exact ;
//! leurs écarts restent ceux du plancher (bascules d'experts), mais v3, fixée
//! à ce plancher, les refuse. Défaut : poids bf16 (qmv) + réorganisations.

use super::{OlalaFast, OlalaSession, OlalaStateMode};
use crate::olala_ref::tests::env_dir;
use crate::olala_ref::{OlalaCache, OlalaReference};
use crate::qwen_loader::olala::OlalaCheckpoint;
use crate::{MemoryGuard, Tensor};

/// Pas forcés par cas (greedy du fork).
const STEPS: usize = 128;
/// v3 : KL par token moyenne contre les kernels exacts.
const V3_KL_MEAN: f64 = 5.4e-4;
/// v3 : KL par token, 99e centile.
const V3_KL_P99: f64 = 6.8e-3;
/// v3 : marge du fork (nats) sous laquelle un écart greedy propre au levier
/// est une quasi-égalité.
const V3_NEAR_TIE: f64 = 0.51;

/// Un cas du corpus : prompt, greedy du fork et ses 20 meilleurs logprobs.
struct Case {
    name: String,
    ids: Vec<usize>,
    greedy: Vec<usize>,
    top: Vec<Vec<(usize, f64)>>,
}

impl Case {
    /// Marge top-1 − top-2 des logprobs du fork au pas `k`.
    fn fork_margin(&self, k: usize) -> f64 {
        self.top[k][0].1 - self.top[k][1].1
    }
}

fn corpus() -> Vec<Case> {
    let path = env_dir("SARAGOSSA_OLALA_CORPUS");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("invariant: corpus lisible"))
            .expect("invariant: corpus json");
    let ids = |v: &serde_json::Value| -> Vec<usize> {
        v.as_array()
            .expect("invariant: liste")
            .iter()
            .map(|x| x.as_u64().expect("invariant: id") as usize)
            .collect()
    };
    json["cases"]
        .as_array()
        .expect("invariant: cas")
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().expect("invariant: nom").to_string(),
            ids: ids(&c["ids"]),
            greedy: ids(&c["greedy"]),
            top: c["top"]
                .as_array()
                .expect("invariant: top")
                .iter()
                .map(|step| {
                    step.as_array()
                        .expect("invariant: pas")
                        .iter()
                        .map(|pair| {
                            (
                                pair[0].as_u64().expect("invariant: id") as usize,
                                pair[1].as_f64().expect("invariant: logprob"),
                            )
                        })
                        .collect()
                })
                .collect(),
        })
        .collect()
}

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = x.iter().map(|&v| f64::from(v - max).exp()).sum();
    let lse = f64::from(max) + sum.ln();
    x.iter().map(|&v| (f64::from(v) - lse) as f32).collect()
}

fn argmax(x: &[f32]) -> usize {
    crate::olala_ref::tests::argmax(x)
}

/// KL(p‖q) de deux log-distributions complètes.
fn kl(lp: &[f32], lq: &[f32]) -> f64 {
    lp.iter()
        .zip(lq)
        .map(|(&a, &b)| f64::from(a).exp() * (f64::from(a) - f64::from(b)))
        .sum()
}

/// Marge top-1 − top-2 d'une log-distribution.
fn margin(lp: &[f32]) -> f64 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in lp {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    f64::from(a - b)
}

/// Joue `case` en greedy forcé sur `steps` pas ; `each(k, logits)`.
fn forced(gpu: &mut OlalaSession, case: &Case, steps: usize, mut each: impl FnMut(usize, &[f32])) {
    gpu.reset().expect("invariant: remise à zéro");
    each(0, &gpu.logits(&case.ids).expect("invariant: prefill"));
    for k in 1..steps.min(case.greedy.len()) {
        each(
            k,
            &gpu.logits(&case.greedy[k - 1..k]).expect("invariant: pas"),
        );
    }
}

/// Statistiques d'une configuration sur le corpus.
#[derive(Default)]
struct Stats {
    /// KL par token contre la référence de comparaison (exacte), si fournie.
    kl: Vec<f64>,
    /// KL tronquée aux 20 meilleurs logprobs du fork, par token.
    kl_fork: Vec<f64>,
    /// Cas en accord greedy avec le fork sur 32 et 128 tokens.
    agree: [usize; 2],
    cases: usize,
    /// Premier écart au fork : (cas, pas, marge du fork, marge de la config).
    divergences: Vec<(String, usize, f64, f64)>,
}

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return f64::NAN;
    }
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

impl Stats {
    /// Ajoute un pas `k` du cas `case` : log-distribution `lp`, référence
    /// `want` éventuelle.
    fn step(
        &mut self,
        case: &Case,
        k: usize,
        lp: &[f32],
        want: Option<&[f32]>,
        first: &mut Option<usize>,
    ) {
        if let Some(w) = want {
            self.kl.push(kl(w, lp));
        }
        self.kl_fork.push(
            case.top[k]
                .iter()
                .map(|&(id, lf)| lf.exp() * (lf - f64::from(lp[id])))
                .sum(),
        );
        if first.is_none() && argmax(lp) != case.greedy[k] {
            *first = Some(k);
            self.divergences
                .push((case.name.clone(), k, case.fork_margin(k), margin(lp)));
        }
    }

    fn close(&mut self, first: Option<usize>) {
        self.cases += 1;
        let d = first.unwrap_or(usize::MAX);
        self.agree[0] += usize::from(d >= 32);
        self.agree[1] += usize::from(d >= STEPS);
    }

    fn print(&self, label: &str) {
        let fork_margins: Vec<f64> = self.divergences.iter().map(|d| d.2).collect();
        eprintln!(
            "{label} : KL moy {:.3e} p50 {:.3e} p99 {:.3e} max {:.3e} ({} tokens) ; \
             KL fork top-20 moy {:.3e} p99 {:.3e} ; accord greedy 32 {}/{} 128 {}/{} ; \
             marge fork aux écarts max {:.3e}",
            mean(&self.kl),
            quantile(&self.kl, 0.5),
            quantile(&self.kl, 0.99),
            quantile(&self.kl, 1.0),
            self.kl.len(),
            mean(&self.kl_fork),
            quantile(&self.kl_fork, 0.99),
            self.agree[0],
            self.cases,
            self.agree[1],
            self.cases,
            quantile(&fork_margins, 1.0),
        );
        for (name, k, fm, cm) in &self.divergences {
            eprintln!(
                "  {label} écart {name} pas {k} : marge fork {fm:.3e}, marge config {cm:.3e}"
            );
        }
    }
}

fn reference() -> OlalaReference {
    OlalaReference::new(
        OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: poids"),
    )
}

fn open(reference: &OlalaReference, mode: OlalaStateMode, fast: OlalaFast) -> OlalaSession {
    OlalaSession::with_chunk(
        reference,
        mode,
        &MemoryGuard::disabled(),
        crate::runtime_flags::olala_prefill_chunk_tokens(),
        fast,
    )
    .expect("invariant: session Olala")
}

/// Log-distributions des kernels exacts (mode amont) à chaque pas de chaque
/// cas, et leurs statistiques contre le fork.
fn exact_runs(reference: &OlalaReference, corpus: &[Case]) -> (Vec<Vec<Vec<f32>>>, Stats) {
    let mut gpu = open(reference, OlalaStateMode::Upstream, OlalaFast::EXACT);
    let mut stats = Stats::default();
    let runs = corpus
        .iter()
        .map(|case| {
            let mut first = None;
            let mut lps = Vec::with_capacity(STEPS);
            forced(&mut gpu, case, STEPS, |k, logits| {
                let lp = log_softmax(logits);
                stats.step(case, k, &lp, None, &mut first);
                lps.push(lp);
            });
            stats.close(first);
            lps
        })
        .collect();
    (runs, stats)
}

/// Statistiques de `fast` (mode `mode`) contre les kernels exacts et le fork.
fn config_stats(
    reference: &OlalaReference,
    corpus: &[Case],
    want: &[Vec<Vec<f32>>],
    mode: OlalaStateMode,
    fast: OlalaFast,
) -> Stats {
    let mut gpu = open(reference, mode, fast);
    let mut stats = Stats::default();
    for (case, w) in corpus.iter().zip(want) {
        let mut first = None;
        forced(&mut gpu, case, STEPS, |k, logits| {
            stats.step(case, k, &log_softmax(logits), Some(&w[k]), &mut first);
        });
        stats.close(first);
    }
    stats
}

/// Mesure sans seuil, préalable à v3 : kernels exacts contre le fork,
/// contre la référence CPU (sous-corpus court) et contre les états f32
/// exacts (bruit d'arrondi bf16 des états amont).
#[test]
#[ignore = "poids réels et corpus : SARAGOSSA_OLALA_DIR, SARAGOSSA_OLALA_CORPUS ; mesure"]
fn olala_corpus_floor_real() {
    let reference = reference();
    let corpus = corpus();
    let (want, stats) = exact_runs(&reference, &corpus);
    stats.print("plancher exact contre fork");
    config_stats(
        &reference,
        &corpus,
        &want,
        OlalaStateMode::Exact,
        OlalaFast::EXACT,
    )
    .print("plancher états f32 contre amont");
    // Référence CPU : cas d'au plus 200 tokens, un sur trois, 16 pas.
    let short: Vec<usize> = (0..corpus.len())
        .filter(|&i| corpus[i].ids.len() <= 200)
        .step_by(3)
        .collect();
    let mut cpu = Stats::default();
    let c = &reference.checkpoint().config;
    for &i in &short {
        let case = &corpus[i];
        let mut cache = OlalaCache::new(c);
        let mut first = None;
        let mut feed = case.ids.clone();
        for (k, exact) in want[i].iter().enumerate().take(16) {
            let hidden = reference
                .forward_cached(&mut cache, &feed)
                .expect("invariant: forward CPU");
            let last = hidden.last_row().expect("invariant: ligne").to_vec();
            let logits = reference
                .logits(&Tensor::from_vec(vec![1, last.len()], last).expect("invariant: forme"))
                .expect("invariant: logits")
                .into_data();
            let lp_cpu = log_softmax(&logits);
            // KL(CPU‖exact GPU) : la référence CPU est la distribution vraie.
            cpu.kl.push(kl(&lp_cpu, exact));
            if first.is_none() && argmax(&lp_cpu) != case.greedy[k] {
                first = Some(k);
                cpu.divergences
                    .push((case.name.clone(), k, case.fork_margin(k), margin(&lp_cpu)));
            }
            feed = vec![case.greedy[k]];
        }
        cpu.close(first);
    }
    eprintln!("référence CPU : {} cas courts, 16 pas", short.len());
    cpu.print("plancher exact contre référence CPU");
}

/// Échecs de `stats` aux seuils v3, contre les écarts au fork des kernels
/// exacts `exact` (un écart que l'exact partage au même pas n'est pas un
/// écart du levier).
fn v3_failures(label: &str, stats: &Stats, exact: &Stats) -> Vec<String> {
    let mut out = Vec::new();
    let (m, p99) = (mean(&stats.kl), quantile(&stats.kl, 0.99));
    if m >= V3_KL_MEAN {
        out.push(format!("{label} : KL moyenne {m:.3e} ≥ {V3_KL_MEAN:.1e}"));
    }
    if p99 >= V3_KL_P99 {
        out.push(format!("{label} : KL p99 {p99:.3e} ≥ {V3_KL_P99:.1e}"));
    }
    for d in &stats.divergences {
        let shared = exact.divergences.iter().any(|e| e.0 == d.0 && e.1 == d.1);
        if !shared && d.2 >= V3_NEAR_TIE {
            out.push(format!(
                "{label} : écart au fork hors quasi-égalité, {} pas {} (marge fork {:.3e})",
                d.0, d.1, d.2
            ));
        }
    }
    out
}

/// Leviers jugés aux tolérances v3 sur le corpus ; exige que
/// [`OlalaFast::DEFAULT`] passe.
#[test]
#[ignore = "poids réels et corpus : SARAGOSSA_OLALA_DIR, SARAGOSSA_OLALA_CORPUS"]
fn olala_corpus_v3_real() {
    let reference = reference();
    let corpus = corpus();
    let (want, exact) = exact_runs(&reference, &corpus);
    exact.print("exact");
    let base = OlalaFast {
        weights: true,
        reorg: true,
        ..OlalaFast::EXACT
    };
    let configs = [
        (
            "reorg seul",
            OlalaFast {
                reorg: true,
                ..OlalaFast::EXACT
            },
        ),
        ("poids bf16 (qmv) + reorg", base),
        (
            "+ attention en ligne",
            OlalaFast {
                attention: true,
                ..base
            },
        ),
        (
            "+ sommes en arbre",
            OlalaFast {
                reductions: true,
                ..base
            },
        ),
        ("tous", OlalaFast::ALL),
    ];
    let mut default_failures = Vec::new();
    for (label, fast) in configs {
        let stats = config_stats(&reference, &corpus, &want, OlalaStateMode::Upstream, fast);
        stats.print(label);
        let failures = v3_failures(label, &stats, &exact);
        eprintln!(
            "verdict v3 {label} : {} échecs {failures:#?}",
            failures.len()
        );
        if fast == OlalaFast::DEFAULT {
            default_failures.extend(failures);
        }
    }
    assert!(
        default_failures.is_empty(),
        "défaut : {default_failures:#?}"
    );
}

/// Load-time quantization (`quant.rs`), measurement without threshold: u4
/// and u8 defaults against the bf16 default, lockstep on the forced fork
/// greedy of every case (no stored distributions). Full KL(bf16‖quant) per
/// token, top-1 agreement with bf16, fork statistics; per-prompt JSON to
/// `SARAGOSSA_OLALA_QUANT_JSON` for the paired bootstrap.
#[test]
#[ignore = "real weights and corpus: SARAGOSSA_OLALA_DIR, SARAGOSSA_OLALA_CORPUS, SARAGOSSA_OLALA_QUANT_JSON"]
fn olala_corpus_quant_real() {
    let corpus = corpus();
    let bf16 = reference();
    let quantized: Vec<(usize, OlalaReference)> = [4, 8]
        .into_iter()
        .map(|bits| {
            let ckpt = OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR"))
                .and_then(|c| c.with_quant_bits(bits))
                .expect("invariant: weights");
            (bits, OlalaReference::new(ckpt))
        })
        .collect();
    let mut base = open(&bf16, OlalaStateMode::Upstream, OlalaFast::DEFAULT);
    let mut gpus: Vec<OlalaSession> = quantized
        .iter()
        .map(|(_, r)| open(r, OlalaStateMode::Upstream, OlalaFast::DEFAULT))
        .collect();
    let mut base_stats = Stats::default();
    let mut stats: Vec<Stats> = quantized.iter().map(|_| Stats::default()).collect();
    let mut top1 = vec![0_usize; quantized.len()];
    let mut rows = Vec::new();
    for case in &corpus {
        let steps = STEPS.min(case.greedy.len());
        base.reset().expect("invariant: reset");
        for g in &mut gpus {
            g.reset().expect("invariant: reset");
        }
        let mut firsts = vec![None; quantized.len()];
        let mut base_first = None;
        let mut per = vec![(0.0_f64, 0_usize); quantized.len()];
        for k in 0..steps {
            let feed = if k == 0 {
                case.ids.clone()
            } else {
                case.greedy[k - 1..k].to_vec()
            };
            let want = log_softmax(&base.logits(&feed).expect("invariant: bf16 logits"));
            base_stats.step(case, k, &want, None, &mut base_first);
            for (q, g) in gpus.iter_mut().enumerate() {
                let lp = log_softmax(&g.logits(&feed).expect("invariant: quant logits"));
                stats[q].step(case, k, &lp, Some(&want), &mut firsts[q]);
                let same = argmax(&lp) == argmax(&want);
                top1[q] += usize::from(same);
                per[q].0 += *stats[q].kl.last().unwrap_or(&0.0);
                per[q].1 += usize::from(same);
            }
        }
        base_stats.close(base_first);
        for (q, s) in stats.iter_mut().enumerate() {
            s.close(firsts[q]);
        }
        rows.push(serde_json::json!({
            "name": case.name,
            "steps": steps,
            "prompt_tokens": case.ids.len(),
            "u4_kl_mean": per[0].0 / steps as f64,
            "u4_top1": per[0].1,
            "u8_kl_mean": per[1].0 / steps as f64,
            "u8_top1": per[1].1,
        }));
    }
    base_stats.print("bf16 default vs fork");
    for (q, (bits, _)) in quantized.iter().enumerate() {
        stats[q].print(&format!("u{bits} vs bf16"));
        eprintln!(
            "u{bits}: top-1 agreement with bf16 {}/{}",
            top1[q],
            stats[q].kl.len()
        );
    }
    if let Some(path) = std::env::var_os("SARAGOSSA_OLALA_QUANT_JSON") {
        let summary: Vec<_> = quantized
            .iter()
            .enumerate()
            .map(|(q, (bits, _))| {
                serde_json::json!({
                    "bits": bits,
                    "tokens": stats[q].kl.len(),
                    "kl_mean": mean(&stats[q].kl),
                    "kl_p50": quantile(&stats[q].kl, 0.5),
                    "kl_p99": quantile(&stats[q].kl, 0.99),
                    "kl_max": quantile(&stats[q].kl, 1.0),
                    "top1": top1[q],
                    "agree_fork_32": stats[q].agree[0],
                    "agree_fork_128": stats[q].agree[1],
                })
            })
            .collect();
        let out = serde_json::json!({
            "bf16_agree_fork": base_stats.agree,
            "summary": summary,
            "prompts": rows,
        });
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&out).expect("invariant: json"),
        )
        .expect("invariant: json written");
    }
}
