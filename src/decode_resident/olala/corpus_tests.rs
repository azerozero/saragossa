//! Corpus v3: greedy-128 goldens from the llama.cpp OVH BF16 fork on 113 prompts
//! (`SARAGOSSA_OLALA_CORPUS`, `greedy.json` produced by
//! `olala-ref/scripts/greedy_corpus_v3.py`); noise floor, then
//! fast levers judged against the v3 tolerances.
//!
//! Each case is played as forced greedy: prefill of the prompt, then the fork's
//! tokens one by one; at each step, the session logits give the KL
//! against the exact kernels (full distribution), the truncated KL against
//! the fork (its 20 best logprobs) and the argmax. As long as the argmax follows the
//! fork, forced greedy is free greedy: agreement on N tokens is
//! "no differing argmax before N".
//!
//! Floor measured on 30 Nov 2026 (`olala_corpus_floor_real`), before any
//! comparison of the levers, 113 cases, 14,434 forced tokens:
//!
//! - exact kernels against the fork: truncated top-20 KL mean 3.85e-2, p99
//!   8.5e-2; greedy agreement 76/113 on 32 tokens, 46/113 on 128; gaps
//!   up to fork margins of 13 nats, on byte tokens
//!   (emoji, `π`) that the fork finds certain and the reference less so;
//! - exact f32 states against upstream states rounded to bf16 (own noise of the
//!   upstream model, exact kernels): per-token KL mean 5.38e-4, p50
//!   1.05e-5, p99 6.84e-3, max 1.09;
//! - exact kernels against the f32 CPU reference (16 cases of ≤ 200 tokens, 16
//!   steps, 256 tokens): KL mean 1.17e-3, p99 4.14e-3, max 0.25; 5 cases out of
//!   16 leave the fork's greedy before the reference or after, fork margins
//!   at these gaps at most 0.51 nat.
//!
//! v3 tolerances, pre-registered on 30 Nov 2026 on this floor, before
//! any comparison of the levers (v1/v2 are not a criterion); upstream
//! mode, against the exact kernels, whole corpus:
//!
//! - per-token KL mean < 5.4e-4 and p99 < 6.8e-3: the bf16 rounding noise
//!   of the upstream model states, widest floor in the sample and below
//!   that of the exact kernels against the CPU reference (1.17e-3);
//! - greedy: a first gap to the fork that the exact kernels do not have at the
//!   same step is only admitted if the fork's margin there is < 0.51 nat (maximum
//!   margin of the gaps between exact kernels and CPU reference); agreement
//!   rates at 32 and 128 tokens reported.
//!
//! The default is the fastest configuration that meets v3.
//!
//! v3 verdict of 30 Nov 2026 (`olala_corpus_v3_real`, same corpus):
//!
//! | configuration | KL mean | KL p99 | agreement 32 / 128 | v3 |
//! |---|---|---|---|---|
//! | exact | 0 | 0 | 76 / 46 | held |
//! | bf16 weights + reorg | 6.56e-4 | 6.21e-3 | 76 / 45 | mean ≥ 5.4e-4 |
//! | + online attention | 5.34e-4 | 7.13e-3 | 78 / 43 | p99; `bash_loop` gap margin 0.73 |
//! | + tree sums | 5.17e-4 | 6.84e-3 | 78 / 45 | p99; `chat_pt` gap margin 1.87 |
//! | all | 5.96e-4 | 6.89e-3 | 80 / 44 | mean, p99, 2 gaps |
//!
//! No numerical lever meets v3: their statistics land on the
//! floor (upstream bf16 states: 5.38e-4 / 6.84e-3) and cross it through
//! the same rare flips (max KL 0.73 to 1.08, median ≤ 1.7e-5). The
//! reorganizations, bit-identical, meet v3 trivially: default.
//!
//! Fixes of 1 Dec 2026, v3 unchanged, rejudged on the same corpus:
//!
//! - bf16 weights: cause localized to the prefill alone (at decode the bf16 qmv is
//!   bit-identical to the exact one): the NAX hi + lo GEMM truncates the activation to
//!   ~16 bits and changes the sum order. Fix: bf16 qmv (rows of
//!   16) at prefill too. Footprint identical to the exact one, KL 0 on the 14,434
//!   tokens, agreement 76/46 like the exact one: **held**;
//! - reorganizations, with exact grouped experts at prefill: KL 0,
//!   **held**;
//! - online attention: KL mean 4.69e-4, p99 6.31e-3, but 3 gaps to the
//!   fork outside near-ties (`bash_loop`, `chat_pt`, `multi_quiz`):
//!   **not held**;
//! - tree sums: KL mean 7.03e-4, p99 8.24e-3, 1 gap: **not held**;
//! - all: KL mean 6.46e-4, p99 7.52e-3, 3 gaps: **not held**.
//!
//! Neither the online softmax (renormalization `exp(m − m')`) nor the tree
//! sums have a variant bit-identical to the sequential order of the exact one;
//! their gaps stay those of the floor (expert flips), but v3, fixed
//! at this floor, rejects them. Default: bf16 weights (qmv) + reorganizations.
//!
//! The historical tree-sum result covers the whole bundle, including
//! prefill and MIMO. It does not isolate a single MoE operation. The current
//! bundle compensates single-row geodesics and router logits. The per-lever
//! KL smoke tests in `session_tests.rs` are development diagnostics only.

use super::{OlalaFast, OlalaSession, OlalaStateMode};
use crate::olala_ref::tests::env_dir;
use crate::olala_ref::{OlalaCache, OlalaReference};
use crate::qwen_loader::olala::OlalaCheckpoint;
use crate::{MemoryGuard, Tensor};

/// Forced steps per case (fork greedy).
const STEPS: usize = 128;
/// v3: per-token KL mean against the exact kernels.
const V3_KL_MEAN: f64 = 5.4e-4;
/// v3: per-token KL, 99th percentile.
const V3_KL_P99: f64 = 6.8e-3;
/// v3: fork margin (nats) below which a greedy gap specific to the lever
/// is a near-tie.
const V3_NEAR_TIE: f64 = 0.51;

/// A corpus case: prompt, fork greedy and its 20 best logprobs.
struct Case {
    name: String,
    ids: Vec<usize>,
    greedy: Vec<usize>,
    top: Vec<Vec<(usize, f64)>>,
}

impl Case {
    /// Top-1 − top-2 margin of the fork's logprobs at step `k`.
    fn fork_margin(&self, k: usize) -> f64 {
        self.top[k][0].1 - self.top[k][1].1
    }
}

fn corpus() -> Vec<Case> {
    let path = env_dir("SARAGOSSA_OLALA_CORPUS");
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("invariant: readable corpus"))
            .expect("invariant: corpus json");
    let ids = |v: &serde_json::Value| -> Vec<usize> {
        v.as_array()
            .expect("invariant: list")
            .iter()
            .map(|x| x.as_u64().expect("invariant: id") as usize)
            .collect()
    };
    json["cases"]
        .as_array()
        .expect("invariant: case")
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().expect("invariant: name").to_string(),
            ids: ids(&c["ids"]),
            greedy: ids(&c["greedy"]),
            top: c["top"]
                .as_array()
                .expect("invariant: top")
                .iter()
                .map(|step| {
                    step.as_array()
                        .expect("invariant: step")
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

/// Development prompts only. The v4 hold-out is separate.
pub(super) fn development_prompts() -> impl Iterator<Item = Vec<usize>> {
    corpus().into_iter().map(|case| case.ids)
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

/// KL(p‖q) of two full log-distributions.
fn kl(lp: &[f32], lq: &[f32]) -> f64 {
    lp.iter()
        .zip(lq)
        .map(|(&a, &b)| f64::from(a).exp() * (f64::from(a) - f64::from(b)))
        .sum()
}

/// Top-1 − top-2 margin of a log-distribution.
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

/// Plays `case` as forced greedy over `steps` steps; `each(k, logits)`.
fn forced(gpu: &mut OlalaSession, case: &Case, steps: usize, mut each: impl FnMut(usize, &[f32])) {
    gpu.reset().expect("invariant: reset");
    each(0, &gpu.logits(&case.ids).expect("invariant: prefill"));
    for k in 1..steps.min(case.greedy.len()) {
        each(
            k,
            &gpu.logits(&case.greedy[k - 1..k]).expect("invariant: step"),
        );
    }
}

/// Statistics of a configuration over the corpus.
#[derive(Default)]
struct Stats {
    /// Per-token KL against the comparison (exact) reference, if provided.
    kl: Vec<f64>,
    /// KL truncated to the fork's 20 best logprobs, per token.
    kl_fork: Vec<f64>,
    /// Cases in greedy agreement with the fork over 32 and 128 tokens.
    agree: [usize; 2],
    cases: usize,
    /// First gap to the fork: (case, step, fork margin, config margin).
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
    /// Adds a step `k` of case `case`: log-distribution `lp`, possible
    /// reference `want`.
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
            "{label}: KL mean {:.3e} p50 {:.3e} p99 {:.3e} max {:.3e} ({} tokens); \
             fork top-20 KL mean {:.3e} p99 {:.3e}; greedy agreement 32 {}/{} 128 {}/{}; \
             fork margin at gaps max {:.3e}",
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
                "  {label} gap {name} step {k}: fork margin {fm:.3e}, config margin {cm:.3e}"
            );
        }
    }
}

fn reference() -> OlalaReference {
    OlalaReference::new(
        OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: weights"),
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

/// Log-distributions of the exact kernels (upstream mode) at each step of each
/// case, and their statistics against the fork.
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

/// Statistics of `fast` (mode `mode`) against the exact kernels and the fork.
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

/// Measurement with no threshold, prior to v3: exact kernels against the fork,
/// against the CPU reference (short subcorpus) and against the exact f32
/// states (bf16 rounding noise of the upstream states).
#[test]
#[ignore = "real weights and corpus: SARAGOSSA_OLALA_DIR, SARAGOSSA_OLALA_CORPUS; measurement"]
fn olala_corpus_floor_real() {
    let reference = reference();
    let corpus = corpus();
    let (want, stats) = exact_runs(&reference, &corpus);
    stats.print("exact floor against fork");
    config_stats(
        &reference,
        &corpus,
        &want,
        OlalaStateMode::Exact,
        OlalaFast::EXACT,
    )
    .print("f32 states floor against upstream");
    // CPU reference: cases of at most 200 tokens, one in three, 16 steps.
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
            let last = hidden.last_row().expect("invariant: row").to_vec();
            let logits = reference
                .logits(&Tensor::from_vec(vec![1, last.len()], last).expect("invariant: shape"))
                .expect("invariant: logits")
                .into_data();
            let lp_cpu = log_softmax(&logits);
            // KL(CPU‖exact GPU): the CPU reference is the true distribution.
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
    eprintln!("CPU reference: {} short cases, 16 steps", short.len());
    cpu.print("exact floor against CPU reference");
}

/// Failures of `stats` at the v3 thresholds, against the gaps to the fork of the exact
/// kernels `exact` (a gap that the exact one shares at the same step is not a
/// gap of the lever).
fn v3_failures(label: &str, stats: &Stats, exact: &Stats) -> Vec<String> {
    let mut out = Vec::new();
    let (m, p99) = (mean(&stats.kl), quantile(&stats.kl, 0.99));
    if m >= V3_KL_MEAN {
        out.push(format!("{label}: mean KL {m:.3e} ≥ {V3_KL_MEAN:.1e}"));
    }
    if p99 >= V3_KL_P99 {
        out.push(format!("{label}: KL p99 {p99:.3e} ≥ {V3_KL_P99:.1e}"));
    }
    for d in &stats.divergences {
        let shared = exact.divergences.iter().any(|e| e.0 == d.0 && e.1 == d.1);
        if !shared && d.2 >= V3_NEAR_TIE {
            out.push(format!(
                "{label}: gap to fork outside near-tie, {} step {} (fork margin {:.3e})",
                d.0, d.1, d.2
            ));
        }
    }
    out
}

/// Levers judged at the v3 tolerances on the corpus; requires that
/// [`OlalaFast::DEFAULT`] passes.
#[test]
#[ignore = "real weights and corpus: SARAGOSSA_OLALA_DIR, SARAGOSSA_OLALA_CORPUS"]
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
            "reorg only",
            OlalaFast {
                reorg: true,
                ..OlalaFast::EXACT
            },
        ),
        ("bf16 weights (qmv) + reorg", base),
        (
            "+ online attention",
            OlalaFast {
                attention: true,
                ..base
            },
        ),
        (
            "+ reductions",
            OlalaFast {
                weights: base.weights,
                reorg: base.reorg,
                ..OlalaFast::REDUCTIONS
            },
        ),
        ("all", OlalaFast::ALL),
    ];
    let mut default_failures = Vec::new();
    for (label, fast) in configs {
        let stats = config_stats(&reference, &corpus, &want, OlalaStateMode::Upstream, fast);
        stats.print(label);
        let failures = v3_failures(label, &stats, &exact);
        eprintln!(
            "v3 verdict {label}: {} failures {failures:#?}",
            failures.len()
        );
        if fast == OlalaFast::DEFAULT {
            default_failures.extend(failures);
        }
    }
    assert!(
        default_failures.is_empty(),
        "default: {default_failures:#?}"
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
