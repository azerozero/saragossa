//! Tests of the `qwen4_exp` CPU reference.
//!
//! N1: synthetic model (`tests/fixtures/qwen4exp_mini`), converted by
//! `convert-qwen4exp` then compared with the official transformers 5.20.2 outputs
//! (f32, sdpa). The weights are exactly representable in q4e8: the
//! conversion is lossless, the measured gap is that of the forward.
//! Regeneration: `tools/flashnext/make_mini_fixture.py` (see `RECIPE.json`).
//!
//! N2 (ignored): real q4e8 weights against the official layers
//! (`tools/flashnext/oracle_dump.py`).
//!
//! Near-ties: a swap of expert or QSA block is only admitted if it is
//! justified by the scores **of the oracle** (gap to threshold ≤ 1e-5); the Rust
//! indexer scores must also equal those of torch.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::attention::{select_tokens, QsaDims, QsaWeights};
use super::math::relative_error;
use super::{QsaTrace, Qwen4ExpReference};
use crate::qwen_loader::qwen4_exp::{ngram_table_path, Qwen4ExpCheckpoint};
use crate::qwen_loader::read_shard_header;
use crate::Tensor;

/// Frozen fingerprints of the N1 fixture.
const FIXTURE_SHA256: &[(&str, &str)] = &[
    (
        "golden.safetensors",
        "a759014da5315db43e28135f67f187e610e230a77a409dbc469670e060ad3f7c",
    ),
    (
        "source/model-00001-of-00001.safetensors",
        "cce4f5b94dfaf1dc3465fd5f042fd4e141104651bcccc6e178700bd0f2e97d09",
    ),
    (
        "source/config.json",
        "5b7ff4d9ec7c46c5bc6d8c6dfcb417308d308593cb5e9c85c9d66a838a6b56c2",
    ),
    (
        "source/model.safetensors.index.json",
        "69b7b126fbc4362a1b7ea4e1f8b7378187a566282914282e71473535e1bbbb60",
    ),
];

/// Per-layer tolerance (relative norm), on the torch input of the previous layer.
const LAYER_TOL: f64 = 1.0e-4;
/// Guard for the native chained passes (measured drift, not gated).
const CHAINED_GUARD: f64 = 1.0e-2;
/// KL(oracle‖rust) gate on the logits, mean and maximum per token.
const KL_TOL: f64 = 1.0e-3;
/// Gap to the oracle threshold below which a swap is a near-tie.
const TIE_TOL: f32 = 1.0e-5;
/// Agreement of the Rust indexer scores with those of torch.
const SCORE_TOL: f32 = 1.0e-4;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4exp_mini")
}

struct Golden {
    path: PathBuf,
}

impl Golden {
    fn raw(&self, name: &str) -> (Vec<usize>, Vec<u8>) {
        let header = read_shard_header(&self.path).expect("invariant: readable golden");
        let entry = header
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("golden without {name}"));
        // Read only the tensor's range (N2 goldens of several GB).
        let file = std::fs::File::open(&self.path).expect("invariant: golden");
        let mut bytes = vec![0_u8; entry.data_offsets[1] - entry.data_offsets[0]];
        crate::safetensor::pread_exact(
            &file,
            &mut bytes,
            header.data_start + entry.data_offsets[0] as u64,
        )
        .expect("invariant: golden read");
        (entry.shape.clone(), bytes)
    }

    fn has(&self, name: &str) -> bool {
        read_shard_header(&self.path)
            .expect("invariant: readable golden")
            .tensors
            .contains_key(name)
    }

    fn f32(&self, name: &str) -> Tensor {
        let (shape, bytes) = self.raw(name);
        let data = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Tensor::from_vec(shape, data).expect("invariant: golden shape")
    }

    fn i64(&self, name: &str) -> Vec<i64> {
        let (_, bytes) = self.raw(name);
        bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().expect("invariant: 8 bytes")))
            .collect()
    }

    fn mask_selection(&self, name: &str) -> Vec<Vec<usize>> {
        let (shape, mask) = self.raw(name);
        let tokens = shape[0];
        (0..tokens)
            .map(|i| (0..tokens).filter(|&j| mask[i * tokens + j] != 0).collect())
            .collect()
    }

    /// Torch indexer scores per query (flattened + offsets).
    fn qsa_scores(&self, layer: usize) -> Vec<Vec<f32>> {
        let flat = self.f32(&format!("qsa_scores.{layer}"));
        let offsets = self.i64(&format!("qsa_offsets.{layer}"));
        offsets
            .windows(2)
            .map(|w| flat.data()[w[0] as usize..w[1] as usize].to_vec())
            .collect()
    }

    /// Torch router outputs: (sorted selected experts, probabilities) per token.
    fn routing(&self, layer: usize, k: usize) -> (Vec<Vec<usize>>, Vec<Vec<f32>>) {
        let ids = self.i64(&format!("routing.{layer}"));
        let logits = self.f32(&format!("router_logits.{layer}"));
        let experts = logits.as_matrix().expect("invariant: 2D").1;
        let sets = ids
            .chunks_exact(k)
            .map(|row| {
                let mut row: Vec<usize> = row.iter().map(|&e| e as usize).collect();
                row.sort_unstable();
                row
            })
            .collect();
        let probs = logits
            .data()
            .chunks_exact(experts)
            .map(|row| {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum: f64 = row.iter().map(|v| (*v as f64 - max).exp()).sum();
                row.iter()
                    .map(|v| ((*v as f64 - max).exp() / sum) as f32)
                    .collect()
            })
            .collect();
        (sets, probs)
    }
}

#[test]
fn legacy_qwen_comparison_shape_diagnostic() -> crate::Result<()> {
    let rust = Tensor::from_vec(vec![1, 2], vec![f32::NAN, 0.0])?;
    let oracle = Tensor::from_vec(vec![2], vec![0.0, 0.0])?;
    crate::oracle::assert_panics_with(
        "assertion `left == right` failed: qwen: formes\n  left: [1, 2]\n right: [2]",
        || assert_close("qwen", &rust, &oracle, 0.1),
    );
    Ok(())
}

fn assert_close(label: &str, rust: &Tensor, oracle: &Tensor, tol: f64) {
    assert_eq!(rust.shape(), oracle.shape(), "{label}: formes");
    crate::oracle::assert_close_l2(label, rust.data(), oracle.data(), tol);
}

/// KL(oracle‖rust) per token via stable log-softmax: (mean, maximum).
fn kl_per_token(oracle: &Tensor, rust: &Tensor) -> (f64, f64) {
    let (tokens, vocab) = oracle.as_matrix().expect("invariant: logits 2D");
    let log_softmax = |row: &[f32]| -> Vec<f64> {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = row.iter().map(|v| (*v as f64 - max).exp()).sum();
        row.iter().map(|v| *v as f64 - max - sum.ln()).collect()
    };
    let mut total = 0.0;
    let mut worst = 0.0_f64;
    for t in 0..tokens {
        let p = log_softmax(&oracle.data()[t * vocab..(t + 1) * vocab]);
        let q = log_softmax(&rust.data()[t * vocab..(t + 1) * vocab]);
        let kl: f64 = p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum();
        total += kl;
        worst = worst.max(kl);
    }
    (total / tokens as f64, worst)
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// k-th largest value, `None` if there are at most `k` (no threshold).
fn kth_largest(values: &[f32], k: usize) -> Option<f32> {
    if values.len() <= k || k == 0 {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    Some(sorted[k - 1])
}

/// Justifies the Rust QSA selection against the oracle:
/// 1. Rust indexer scores ≈ torch scores (`SCORE_TOL`) for every query;
/// 2. a different selection only swaps blocks whose **torch** score
///    is at the torch top-k threshold (`TIE_TOL`).
///
/// Returns the number of tied queries, or the first violation.
fn justify_qsa(
    rust: &QsaTrace,
    torch_selection: &[Vec<usize>],
    torch_scores: &[Vec<f32>],
    keep: usize,
    compress: usize,
) -> Result<usize, String> {
    let blocks = |sel: &[usize]| -> BTreeSet<usize> { sel.iter().map(|j| j / compress).collect() };
    let lengths = [
        rust.selected.len(),
        rust.scores.len(),
        torch_selection.len(),
        torch_scores.len(),
    ];
    if lengths.iter().any(|&n| n != lengths[0]) {
        return Err(format!("traces of different lengths {lengths:?}"));
    }
    let mut ties = 0;
    for (i, ((ours, theirs), (rs, ts))) in rust
        .selected
        .iter()
        .zip(torch_selection)
        .zip(rust.scores.iter().zip(torch_scores))
        .enumerate()
    {
        if rs.len() != ts.len() {
            return Err(format!(
                "query {i}: {} Rust scores, {} torch",
                rs.len(),
                ts.len()
            ));
        }
        for (b, (r, t)) in rs.iter().zip(ts).enumerate() {
            let within = (r - t).abs() <= SCORE_TOL * (1.0 + t.abs());
            if !within || !r.is_finite() || !t.is_finite() {
                return Err(format!("query {i} block {b}: Rust score {r} ≠ torch {t}"));
            }
        }
        if ours == theirs {
            continue;
        }
        let threshold = kth_largest(ts, keep).ok_or_else(|| {
            format!(
                "query {i}: different selection without top-k ({} blocks)",
                ts.len()
            )
        })?;
        let (a, b) = (blocks(ours), blocks(theirs));
        for block in a.symmetric_difference(&b) {
            let score = ts
                .get(*block)
                .ok_or_else(|| format!("query {i}: block {block} outside complete blocks"))?;
            // Same rule as the resident N2: gap to threshold relative to max(|threshold|, 1).
            if (score - threshold).abs() > TIE_TOL * threshold.abs().max(1.0) {
                return Err(format!(
                    "query {i}: block {block} swapped, torch score {score} ≠ threshold {threshold}"
                ));
            }
        }
        ties += 1;
    }
    Ok(ties)
}

/// Justifies the Rust routing against the oracle: a swapped expert must have a
/// **torch** probability at the torch top-k threshold. Returns the swaps
/// `(token, experts of the symmetric difference)`.
fn justify_routing(
    rust: &[Vec<usize>],
    torch_sets: &[Vec<usize>],
    torch_probs: &[Vec<f32>],
    k: usize,
) -> Result<Vec<(usize, Vec<usize>)>, String> {
    let mut swaps = Vec::new();
    for (t, (ours, theirs)) in rust.iter().zip(torch_sets).enumerate() {
        if ours == theirs {
            continue;
        }
        let probs = &torch_probs[t];
        let threshold = kth_largest(probs, k)
            .ok_or_else(|| format!("token {t}: different routing without threshold"))?;
        let a: BTreeSet<usize> = ours.iter().copied().collect();
        let b: BTreeSet<usize> = theirs.iter().copied().collect();
        let swapped: Vec<usize> = a.symmetric_difference(&b).copied().collect();
        for e in &swapped {
            let near = (probs[*e] - threshold).abs() <= TIE_TOL;
            if !near || !probs[*e].is_finite() {
                return Err(format!(
                    "token {t}: expert {e} swapped, torch probability {} ≠ threshold {threshold}",
                    probs[*e]
                ));
            }
        }
        swaps.push((t, swapped));
    }
    Ok(swaps)
}

#[test]
fn fixture_hashes_are_pinned() {
    for (file, expected) in FIXTURE_SHA256 {
        let bytes = std::fs::read(fixture().join(file)).expect("invariant: fixture file");
        let got: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(&got, expected, "{file}");
    }
}

/// Converts the fixture source and opens the reference.
#[cfg(feature = "devtools")]
fn mini_reference(dst: &Path) -> Qwen4ExpReference {
    use crate::devtools::convert::{convert_qwen4exp, ConvertOptions};
    convert_qwen4exp(&ConvertOptions {
        src: fixture().join("source"),
        dst: dst.to_path_buf(),
        source_revision: "fixture-qwen4exp-mini".to_string(),
        source_repo: None,
        converter_commit: None,
        only: None,
        verify: false,
        plan_only: false,
    })
    .expect("invariant: fixture conversion");
    Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(dst).expect("invariant: checkpoint q4e8"))
}

#[test]
fn dflash_layer_limit_must_retain_the_layer_after_the_last_tap() -> crate::Result<()> {
    let taps = [19, 23, 27, 31, 35];
    assert!(matches!(
        super::forward::dflash_capture_layers(&taps, 36),
        Err(crate::InferError::Config(_))
    ));
    assert_eq!(
        super::forward::dflash_capture_layers(&taps, 37)?,
        [20, 24, 28, 32, 36]
    );
    Ok(())
}

#[cfg(feature = "devtools")]
#[test]
fn n1_dflash_taps_pack_attention_inputs_in_declared_order() {
    let dst = tempfile::tempdir().expect("invariant: temporary directory");
    let reference = mini_reference(dst.path());
    let ids = [1, 2];
    let taps = [1, 0];
    let layers =
        super::forward::dflash_capture_layers(&taps, 3).expect("invariant: valid fixture taps");
    let hidden = reference.checkpoint().config.hidden;
    let packed = reference
        .dflash_taps(&ids, &taps)
        .expect("invariant: CPU taps");
    assert_eq!(packed.shape(), &[2, 2 * hidden]);
    let mut h = reference.embed(&ids).expect("invariant: embeddings");
    for index in 0..3 {
        let output = reference
            .layer(index, &h, &ids)
            .expect("invariant: CPU layer");
        if let Some(slot) = layers.iter().position(|&layer| layer == index) {
            for row in 0..ids.len() {
                assert_eq!(
                    &packed.row_slice(row).expect("invariant: packed row")
                        [slot * hidden..(slot + 1) * hidden],
                    output
                        .attention_input
                        .row_slice(row)
                        .expect("invariant: input row")
                );
            }
        }
        h = output.hidden;
    }
    assert!(reference.dflash_taps(&ids, &[]).is_err());
    assert!(reference.dflash_taps(&ids, &[0, 0]).is_err());
    assert!(reference
        .dflash_taps(&ids, &[3 - super::DFLASH_TAP_LAYER_OFFSET])
        .is_err());
}

#[cfg(feature = "devtools")]
#[test]
fn n1_mini_model_matches_transformers_layer_by_layer() {
    let dst = tempfile::tempdir().expect("invariant: temporary directory");
    let reference = mini_reference(dst.path());
    let golden = Golden {
        path: fixture().join("golden.safetensors"),
    };
    let ids: Vec<usize> = golden
        .i64("input_ids")
        .iter()
        .map(|&t| t as usize)
        .collect();
    let layers = reference.checkpoint().config.layer_kinds.len();
    let k = reference.checkpoint().config.top_k;
    let (keep, compress) = (reference.budget_blocks(), reference.compress());

    // Exact u8 embedding: bit-identical to torch's.
    let embed = reference.embed(&ids).expect("invariant: embedding");
    let mut torch_input = embed.clone();
    let mut forced_chain = embed.clone();
    let mut native_chain = embed;
    for layer in 0..layers {
        let own = reference
            .layer(layer, &torch_input, &ids)
            .expect("invariant: layer");
        let (torch_sets, torch_probs) = golden.routing(layer, k);
        let swaps = justify_routing(&own.routing, &torch_sets, &torch_probs, k)
            .unwrap_or_else(|e| panic!("routing layer {layer}: {e}"));
        assert!(swaps.is_empty(), "N1 without routing near-tie: {swaps:?}");
        let forced = own.qsa.as_ref().map(|trace| {
            let torch = golden.mask_selection(&format!("qsa_mask.{layer}"));
            let ties = justify_qsa(trace, &torch, &golden.qsa_scores(layer), keep, compress)
                .unwrap_or_else(|e| panic!("QSA layer {layer}: {e}"));
            eprintln!("layer {layer}: {ties} tied QSA queries justified by the oracle");
            torch
        });
        // Ablation: outputs compared with the torch selection forced.
        let local = match &forced {
            Some(sel) => reference
                .layer_with_selection(layer, &torch_input, &ids, Some(sel))
                .expect("invariant: forced layer"),
            None => own,
        };
        let oracle = golden.f32(&format!("layer.{layer}"));
        assert_close(
            &format!("layer {layer} (local)"),
            &local.hidden,
            &oracle,
            LAYER_TOL,
        );
        forced_chain = reference
            .layer_with_selection(layer, &forced_chain, &ids, forced.as_deref())
            .expect("invariant: forced chained layer")
            .hidden;
        assert_close(
            &format!("layer {layer} (chained, forced selection)"),
            &forced_chain,
            &oracle,
            LAYER_TOL,
        );
        // Native chained pass: own indexer selection, measured.
        let native = reference
            .layer(layer, &native_chain, &ids)
            .expect("invariant: native chained layer");
        if let (Some(trace), Some(torch)) = (&native.qsa, &forced) {
            let differing = trace
                .selected
                .iter()
                .zip(torch)
                .filter(|(a, b)| a != b)
                .count();
            eprintln!("layer {layer}: native pass, {differing} QSA selections ≠ torch");
        }
        native_chain = native.hidden;
        let (rel, _) = relative_error(native_chain.data(), oracle.data());
        eprintln!("layer {layer} (native chained): rel={rel:.3e}");
        assert!(rel <= CHAINED_GUARD, "native pass layer {layer}: {rel:.3e}");
        torch_input = oracle;
    }
    let final_hidden = reference
        .final_mixer(&forced_chain)
        .expect("invariant: mixer");
    assert_close(
        "final mixer",
        &final_hidden,
        &golden.f32("final_mixer"),
        LAYER_TOL,
    );
    let logits = reference.logits(&final_hidden).expect("invariant: logits");
    let oracle = golden.f32("logits");
    let (mean, worst) = kl_per_token(&oracle, &logits);
    eprintln!("logits: KL moyen {mean:.3e}, max {worst:.3e}");
    assert!(
        mean <= KL_TOL && worst <= KL_TOL,
        "KL {mean:.3e}/{worst:.3e}"
    );
    let vocab = logits.as_matrix().expect("invariant: 2D").1;
    for t in 0..ids.len() {
        assert_eq!(
            argmax(&logits.data()[t * vocab..(t + 1) * vocab]),
            argmax(&oracle.data()[t * vocab..(t + 1) * vocab]),
            "top-1 token {t}"
        );
    }
    let native_logits = reference
        .logits(
            &reference
                .final_mixer(&native_chain)
                .expect("invariant: mixer"),
        )
        .expect("invariant: native logits");
    let (mean, worst) = kl_per_token(&oracle, &native_logits);
    eprintln!("logits (passe native): KL moyen {mean:.3e}, max {worst:.3e}");
}

#[cfg(feature = "devtools")]
#[test]
fn n1_qsa_with_clear_margin_matches_exactly() {
    let dst = tempfile::tempdir().expect("invariant: temporary directory");
    let reference = mini_reference(dst.path());
    let golden = Golden {
        path: fixture().join("golden.safetensors"),
    };
    let last = reference.checkpoint().config.layer_kinds.len() - 1;
    let x = golden.f32("qsa_clear.x");
    let (out, trace) = reference
        .attention_layer(last, &x, None)
        .expect("invariant: attention");
    // Clear margin (> 1e-3) at the threshold: the selection must be identical, without
    // resorting to near-ties.
    assert_eq!(trace.selected, golden.mask_selection("qsa_clear.mask"));
    assert_close(
        "QSA with clear margin",
        &out,
        &golden.f32("qsa_clear.out"),
        LAYER_TOL,
    );
}

#[cfg(feature = "devtools")]
#[test]
fn qsa_justification_rejects_all_zero_rust_scores() {
    let dst = tempfile::tempdir().expect("invariant: temporary directory");
    let reference = mini_reference(dst.path());
    let golden = Golden {
        path: fixture().join("golden.safetensors"),
    };
    let last = reference.checkpoint().config.layer_kinds.len() - 1;
    let torch = golden.mask_selection(&format!("qsa_mask.{last}"));
    let scores = golden.qsa_scores(last);
    let (keep, compress) = (reference.budget_blocks(), reference.compress());
    // Simulated faulty indexer: zero scores, selection "by index".
    let zeros: Vec<Vec<f32>> = scores.iter().map(|row| vec![0.0; row.len()]).collect();
    let selected = super::attention::select_from_scores(&zeros, selection_dims(keep, compress));
    let broken = QsaTrace {
        selected,
        scores: zeros,
    };
    assert!(
        justify_qsa(&broken, &torch, &scores, keep, compress).is_err(),
        "all-zero Rust scores must be rejected"
    );
}

/// Minimal QSA dimensions for `select_from_scores` (only budget and compress are used).
#[cfg(feature = "devtools")]
fn selection_dims(keep: usize, compress: usize) -> QsaDims {
    QsaDims {
        heads: 1,
        kv_heads: 1,
        head_dim: 2,
        rotary_dim: 2,
        rope_theta: 1.0,
        index_heads: 1,
        index_head_dim: 2,
        budget: keep * compress,
        compress,
        eps: 1.0e-6,
    }
}

fn qsa_fixture(tokens: usize, budget: usize) -> (Tensor, QsaWeights, QsaDims) {
    let hidden = 8;
    let ihd = 4;
    let value = |i: usize| ((i as f32) * 0.731).sin();
    let mat = |rows: usize, cols: usize, seed: usize| {
        Tensor::from_vec(
            vec![rows, cols],
            (0..rows * cols).map(|i| value(i + seed)).collect(),
        )
        .expect("invariant: shape")
    };
    let w = QsaWeights {
        q_proj: mat(2 * 2 * 4, hidden, 1),
        k_proj: mat(4, hidden, 2),
        v_proj: mat(4, hidden, 3),
        o_proj: mat(hidden, 8, 4),
        q_norm: vec![0.0; 4],
        k_norm: vec![0.0; 4],
        index_qk: mat(2 * ihd, hidden, 5),
        index_q_norm: vec![0.0; ihd],
        index_k_norm: vec![0.0; ihd],
    };
    let d = QsaDims {
        heads: 2,
        kv_heads: 1,
        head_dim: 4,
        rotary_dim: 2,
        rope_theta: 10_000.0,
        index_heads: 1,
        index_head_dim: ihd,
        budget,
        compress: 4,
        eps: 1.0e-6,
    };
    (mat(tokens, hidden, 9), w, d)
}

#[test]
fn qsa_selection_size_tail_and_excludable_current_block() {
    let budget = 8;
    let tokens = 40;
    let (x, w, d) = qsa_fixture(tokens, budget);
    let freqs = crate::rope::inv_freq(d.rotary_dim, d.rope_theta as f32);
    let selected = select_tokens(&x, &w, d, &freqs).expect("invariant: selection");
    let c = d.compress;
    let mut excluded_current = false;
    for (i, sel) in selected.iter().enumerate() {
        let visible = i + 1;
        let expected = c * (visible / c).min(budget / c) + visible % c;
        assert_eq!(sel.len(), expected, "query size {i}");
        // Incomplete tail always present, causal tokens and no duplicates.
        for j in (visible / c) * c..visible {
            assert!(sel.contains(&j), "tail {j} missing for {i}");
        }
        assert!(sel.iter().all(|&j| j <= i));
        assert_eq!(sel.iter().collect::<BTreeSet<_>>().len(), sel.len());
        if visible % c == 0 && !sel.contains(&i) {
            excluded_current = true;
        }
    }
    assert!(
        excluded_current,
        "the current complete block must be excludable on this fixture"
    );
}

/// N2: paths of the converted weights and the goldens of `oracle_dump.py`.
fn n2_paths() -> Option<(PathBuf, PathBuf)> {
    Some((
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")?,
        crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_GOLDEN")?,
    ))
}

fn sha256_file(path: &Path) -> String {
    use std::io::Read;
    let mut file = std::fs::File::open(path).expect("invariant: file");
    let mut sha = Sha256::new();
    let mut buf = vec![0_u8; 1 << 24];
    loop {
        let n = file.read(&mut buf).expect("invariant: read");
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    sha.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Weight files actually opened: indexed shards, MTP, `ngram/meta.json`
/// and the table it points to (the one the loader opens, not an assumed name).
fn opened_weight_files(dir: &Path) -> Result<Vec<String>, String> {
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("model.safetensors.index.json")).expect("invariant: index"),
    )
    .expect("invariant: json");
    let mut names: BTreeSet<String> = index["weight_map"]
        .as_object()
        .expect("invariant: weight_map")
        .values()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    if dir.join("mtp.safetensors").exists() {
        names.insert("mtp.safetensors".to_string());
    }
    let meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("ngram/meta.json")).expect("invariant: ngram/meta.json"),
    )
    .expect("invariant: json");
    let file = meta["file"]
        .as_str()
        .ok_or_else(|| "ngram/meta.json without file".to_string())?;
    // Same rule as the loader: the hashed table is the one actually opened.
    ngram_table_path(dir, file).map_err(|e| e.to_string())?;
    names.insert("ngram/meta.json".to_string());
    names.insert(format!("ngram/{file}"));
    Ok(names.into_iter().collect())
}

/// N2 provenance checked before inference, **on the real files**:
/// golden fingerprint, fingerprints recomputed from the config and each
/// opened weight file, compared with the golden's own entry; versions
/// and backend.
fn check_provenance(dir: &Path, golden_dir: &Path, file: &str) -> Result<(), String> {
    let provenance: serde_json::Value = serde_json::from_slice(
        &std::fs::read(golden_dir.join("provenance.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let entry = &provenance["goldens"][file];
    if entry.is_null() {
        return Err(format!("provenance without entry for {file}"));
    }
    let golden_sha = sha256_file(&golden_dir.join(file));
    if entry["sha256"].as_str() != Some(golden_sha.as_str()) {
        return Err(format!("{file}: fingerprint {golden_sha} ≠ provenance"));
    }
    let config_sha = sha256_file(&dir.join("config.json"));
    if entry["config_sha256"].as_str() != Some(config_sha.as_str()) {
        return Err(format!("config.json {config_sha} ≠ golden config"));
    }
    let names = opened_weight_files(dir)?;
    let recorded = entry["weights"]
        .as_object()
        .ok_or_else(|| "provenance without weights".to_string())?;
    if recorded.len() != names.len() {
        return Err(format!(
            "{} weight files opened, {} in the provenance",
            names.len(),
            recorded.len()
        ));
    }
    for name in &names {
        let actual = sha256_file(&dir.join(name));
        if recorded.get(name).and_then(|v| v.as_str()) != Some(actual.as_str()) {
            return Err(format!("{name}: {actual} ≠ golden weights"));
        }
    }
    for (key, expected) in [
        ("transformers", "5.20.2"),
        ("attn_implementation", "sdpa"),
        ("dtype", "float32"),
    ] {
        if entry[key] != expected {
            return Err(format!("{key} = {}, expected {expected}", entry[key]));
        }
    }
    Ok(())
}

#[cfg(feature = "devtools")]
#[test]
fn provenance_check_rejects_modified_weights_config_or_golden() {
    let dst = tempfile::tempdir().expect("invariant: temporary directory");
    let _ = mini_reference(dst.path());
    let golden = tempfile::tempdir().expect("invariant: temporary directory");
    std::fs::write(golden.path().join("layers.safetensors"), b"golden").expect("invariant: golden");
    let weights: serde_json::Map<String, serde_json::Value> = opened_weight_files(dst.path())
        .expect("invariant: opened files")
        .into_iter()
        .map(|name| {
            let sha = sha256_file(&dst.path().join(&name));
            (name, sha.into())
        })
        .collect();
    let provenance = serde_json::json!({"goldens": {"layers.safetensors": {
        "sha256": sha256_file(&golden.path().join("layers.safetensors")),
        "weights": weights,
        "config_sha256": sha256_file(&dst.path().join("config.json")),
        "transformers": "5.20.2",
        "attn_implementation": "sdpa",
        "dtype": "float32",
    }}});
    std::fs::write(
        golden.path().join("provenance.json"),
        provenance.to_string(),
    )
    .expect("invariant: provenance");
    check_provenance(dst.path(), golden.path(), "layers.safetensors")
        .expect("invariant: consistent provenance accepted");
    assert!(check_provenance(dst.path(), golden.path(), "full.safetensors").is_err());

    // Deliberate disagreements, one at a time, at equal file size.
    let flip = |path: &Path| {
        let mut bytes = std::fs::read(path).expect("invariant: read");
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        std::fs::write(path, bytes).expect("invariant: write");
    };
    for target in [
        dst.path().join("model-00001-of-00002.safetensors"),
        dst.path().join("ngram/ngram_e4m3.bin"),
        dst.path().join("config.json"),
        golden.path().join("layers.safetensors"),
    ] {
        flip(&target);
        let result = check_provenance(dst.path(), golden.path(), "layers.safetensors");
        assert!(
            result.is_err(),
            "{} modified but accepted",
            target.display()
        );
        flip(&target);
    }
    check_provenance(dst.path(), golden.path(), "layers.safetensors")
        .expect("invariant: restored state accepted");

    // meta.json redirected to another table (altered copy): rejected.
    let other = dst.path().join("ngram/other_e4m3.bin");
    std::fs::copy(dst.path().join("ngram/ngram_e4m3.bin"), &other).expect("invariant: copy");
    flip(&other);
    let meta_path = dst.path().join("ngram/meta.json");
    let mut meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&meta_path).expect("invariant: meta"))
            .expect("invariant: json");
    meta["file"] = "other_e4m3.bin".into();
    std::fs::write(&meta_path, meta.to_string()).expect("invariant: redirected meta");
    assert!(
        check_provenance(dst.path(), golden.path(), "layers.safetensors").is_err(),
        "redirected meta.json accepted"
    );

    // Absolute path to the same table: rejected before any hashing.
    meta["file"] = other.to_str().expect("invariant: utf-8 path").into();
    std::fs::write(&meta_path, meta.to_string()).expect("invariant: absolute meta");
    let error = check_provenance(dst.path(), golden.path(), "layers.safetensors")
        .expect_err("absolute meta.json accepted");
    assert!(error.contains("outside ngram/"), "{error}");
}

/// Relative error over the first `rows` rows (causal prefix), excluding
/// rows `skip` (near-ties justified by the oracle).
fn prefix_error(a: &Tensor, b: &Tensor, rows: usize, skip: &[usize]) -> f64 {
    let width = a.as_matrix().expect("invariant: 2D").1;
    let keep = |data: &[f32]| -> Vec<f32> {
        (0..rows)
            .filter(|t| !skip.contains(t))
            .flat_map(|t| data[t * width..(t + 1) * width].iter().copied())
            .collect()
    };
    relative_error(&keep(a.data()), &keep(b.data())).0
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn n2_layers_0_to_3_match_transformers_on_8k_tokens() {
    let Some((dir, golden_dir)) = n2_paths() else {
        return;
    };
    check_provenance(&dir, &golden_dir, "layers.safetensors")
        .unwrap_or_else(|e| panic!("provenance N2: {e}"));
    let reference =
        Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"));
    let golden = Golden {
        path: golden_dir.join("layers.safetensors"),
    };
    let ids: Vec<usize> = golden
        .i64("input_ids")
        .iter()
        .map(|&t| t as usize)
        .collect();
    let tokens = ids.len();
    let k = reference.checkpoint().config.top_k;
    let (keep, compress) = (reference.budget_blocks(), reference.compress());
    let embed = reference.embed(&ids).expect("invariant: embedding");
    let mut torch_input = embed.clone();
    let mut native_chain = embed;
    let mut prefixes: Vec<usize> = vec![64];
    prefixes.extend(2047..=2052);
    prefixes.extend([3000, tokens]);
    for layer in 0..4 {
        let started = std::time::Instant::now();
        let own = reference
            .layer(layer, &torch_input, &ids)
            .expect("invariant: layer");
        let (torch_sets, torch_probs) = golden.routing(layer, k);
        let swaps = justify_routing(&own.routing, &torch_sets, &torch_probs, k)
            .unwrap_or_else(|e| panic!("routing layer {layer}: {e}"));
        let near_ties: Vec<usize> = swaps.iter().map(|(t, _)| *t).collect();
        eprintln!("layer {layer}: justified routing swaps {swaps:?}");
        let forced = own.qsa.as_ref().map(|trace| {
            let torch = golden.mask_selection(&format!("qsa_mask.{layer}"));
            let ties = justify_qsa(trace, &torch, &golden.qsa_scores(layer), keep, compress)
                .unwrap_or_else(|e| panic!("QSA layer {layer}: {e}"));
            for (i, sel) in trace.selected.iter().enumerate() {
                let visible = i + 1;
                let expected = compress * (visible / compress).min(keep) + visible % compress;
                assert_eq!(sel.len(), expected, "QSA query size {i}");
            }
            for v in 2047..=2052 {
                eprintln!(
                    "boundary V={v}: {} tokens kept, identical to torch: {}",
                    trace.selected[v - 1].len(),
                    trace.selected[v - 1] == torch[v - 1]
                );
            }
            eprintln!("layer {layer}: {ties} tied QSA queries justified by the oracle");
            torch
        });
        // Ablation: forced torch selection (identical to the own selection outside ties).
        let local = match &forced {
            Some(sel) => reference
                .layer_with_selection(layer, &torch_input, &ids, Some(sel))
                .expect("invariant: forced layer"),
            None => own,
        };
        // Native chained pass: own indexer selection, measured.
        let native = reference
            .layer(layer, &native_chain, &ids)
            .expect("invariant: native chained layer");
        let native_flips = native
            .routing
            .iter()
            .zip(&torch_sets)
            .filter(|(a, b)| a != b)
            .count();
        let native_qsa = match (&native.qsa, &forced) {
            (Some(trace), Some(torch)) => trace
                .selected
                .iter()
                .zip(torch)
                .filter(|(a, b)| a != b)
                .count(),
            _ => 0,
        };
        native_chain = native.hidden;
        let oracle = golden.f32(&format!("layer.{layer}"));
        for &rows in &prefixes {
            let local_err = prefix_error(&local.hidden, &oracle, rows, &near_ties);
            eprintln!(
                "layer {layer} prefix {rows}: local {local_err:.3e} (outside near-ties), \
                 raw {:.3e}, native chained {:.3e}",
                prefix_error(&local.hidden, &oracle, rows, &[]),
                prefix_error(&native_chain, &oracle, rows, &[])
            );
            assert!(
                local_err <= LAYER_TOL,
                "layer {layer} prefix {rows}: {local_err:.3e} > {LAYER_TOL:.0e}"
            );
        }
        eprintln!(
            "layer {layer}: native pass, {native_flips} routings and {native_qsa} QSA selections ≠ torch, {:.0} s",
            started.elapsed().as_secs_f64()
        );
        let (rel, _) = relative_error(native_chain.data(), oracle.data());
        assert!(rel <= CHAINED_GUARD, "native pass layer {layer}: {rel:.3e}");
        torch_input = oracle;
    }
}

#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn n2_full_model_logits_match_transformers() {
    let Some((dir, golden_dir)) = n2_paths() else {
        return;
    };
    check_provenance(&dir, &golden_dir, "full.safetensors")
        .unwrap_or_else(|e| panic!("provenance N2: {e}"));
    let reference =
        Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"));
    let golden = Golden {
        path: golden_dir.join("full.safetensors"),
    };
    for prompt in 0..4 {
        let ids: Vec<usize> = golden
            .i64(&format!("prompt.{prompt}.ids"))
            .iter()
            .map(|&t| t as usize)
            .collect();
        let logits = reference.forward_logits(&ids).expect("invariant: forward");
        let oracle = golden.f32(&format!("prompt.{prompt}.logits"));
        let (mean, worst) = kl_per_token(&oracle, &logits);
        let (rel, _) = relative_error(logits.data(), oracle.data());
        eprintln!(
            "prompt {prompt} ({} tokens): KL moyen {mean:.3e}, max {worst:.3e}, rel {rel:.3e}",
            ids.len()
        );
        assert!(
            mean <= KL_TOL && worst <= KL_TOL,
            "prompt {prompt}: KL {mean:.3e}/{worst:.3e}"
        );
        let vocab = logits.as_matrix().expect("invariant: 2D").1;
        for t in 0..ids.len() {
            assert_eq!(
                argmax(&logits.data()[t * vocab..(t + 1) * vocab]),
                argmax(&oracle.data()[t * vocab..(t + 1) * vocab]),
                "prompt {prompt} top-1 token {t}"
            );
        }
    }
}

/// Torch experts forced on the tokens whose torch probability margin at the
/// top-k threshold is ≤ `TIE_TOL`.
fn forced_torch_routing(
    sets: &[Vec<usize>],
    probs: &[Vec<f32>],
    k: usize,
) -> Vec<Option<Vec<usize>>> {
    probs
        .iter()
        .zip(sets)
        .map(|(probs, set)| {
            let margin = kth_largest(probs, k)
                .zip(kth_largest(probs, k + 1))
                .map_or(f32::INFINITY, |(a, b)| a - b);
            (margin <= TIE_TOL).then(|| set.clone())
        })
        .collect()
}

/// Long N2 re-anchored: each Rust QSA layer restarts from the torch input residual
/// (`qsa_input.{layer}`, 4096 tokens), with no accumulated drift. Torch experts
/// forced on the torch near-ties, torch QSA selection forced. Gates per
/// layer: own routing equal to torch or justified (`justify_routing`), indexer
/// scores within `SCORE_TOL` of torch and own selection justified within
/// `TIE_TOL` (`justify_qsa`), output within `LAYER_TOL` at the frozen positions
/// (`qsa_output.{layer}`).
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn n2_long_qsa_layers_anchored_on_transformers() {
    let Some((dir, golden_dir)) = n2_paths() else {
        return;
    };
    check_provenance(&dir, &golden_dir, "long.safetensors")
        .unwrap_or_else(|e| panic!("long N2 provenance: {e}"));
    let reference =
        Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"));
    let golden = Golden {
        path: golden_dir.join("long.safetensors"),
    };
    let ids: Vec<usize> = golden
        .i64("input_ids")
        .iter()
        .map(|&t| t as usize)
        .collect();
    let positions: Vec<usize> = golden
        .i64("logit_positions")
        .iter()
        .map(|&p| p as usize)
        .collect();
    let config = &reference.checkpoint().config;
    let k = config.top_k;
    let (keep, compress) = (reference.budget_blocks(), reference.compress());
    let full_layers: Vec<usize> = (0..config.layer_kinds.len())
        .filter(|&l| golden.has(&format!("qsa_mask.{l}")))
        .collect();
    assert!(!full_layers.is_empty(), "long golden without QSA layer");
    for &layer in &full_layers {
        let input = golden.f32(&format!("qsa_input.{layer}"));
        let (torch_sets, torch_probs) = golden.routing(layer, k);
        let forced_routing = forced_torch_routing(&torch_sets, &torch_probs, k);
        let torch_selection = golden.mask_selection(&format!("qsa_mask.{layer}"));
        let out = reference
            .layer_forced(
                layer,
                &input,
                &ids,
                Some(&torch_selection),
                Some(&forced_routing),
            )
            .expect("invariant: re-anchored layer");
        let swaps = justify_routing(&out.routing, &torch_sets, &torch_probs, k)
            .unwrap_or_else(|e| panic!("routing layer {layer}: {e}"));
        let trace = out.qsa.as_ref().expect("invariant: trace QSA");
        let ties = justify_qsa(
            trace,
            &torch_selection,
            &golden.qsa_scores(layer),
            keep,
            compress,
        )
        .unwrap_or_else(|e| panic!("QSA layer {layer}: {e}"));
        let width = out.hidden.as_matrix().expect("invariant: 2D").1;
        let rows: Vec<f32> = positions
            .iter()
            .flat_map(|&p| {
                out.hidden.data()[p * width..(p + 1) * width]
                    .iter()
                    .copied()
            })
            .collect();
        let picked = Tensor::from_vec(vec![positions.len(), width], rows).expect("invariant: rows");
        eprintln!(
            "layer {layer} re-anchored: {} justified routing swaps, {ties} justified QSA ties",
            swaps.len()
        );
        assert_close(
            &format!("layer {layer} re-anchored"),
            &picked,
            &golden.f32(&format!("qsa_output.{layer}")),
            LAYER_TOL,
        );
    }
}

/// Long N2: CPU reference on 4096 tokens (sparse QSA beyond 2051) against
/// the transformers golden `long.safetensors`, full chain of the 48 layers.
///
/// Drift check: the Rust chain is never re-anchored, the gap accumulates
/// over 48 layers × 4096 tokens. Torch experts forced on the
/// torch near-ties (`TIE_TOL`), torch QSA selection forced (ablation of
/// step 1). Own routing must equal torch or be justified
/// (`justify_routing`). QSA scores and selections are recorded without a gate:
/// the strict gate is the re-anchored oracle
/// ([`n2_long_qsa_layers_anchored_on_transformers`]). Gates: KL ≤ 1e-3 and
/// identical top-1 at the frozen positions.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn n2_long_cpu_chain_matches_transformers_on_4k_tokens() {
    let Some((dir, golden_dir)) = n2_paths() else {
        return;
    };
    check_provenance(&dir, &golden_dir, "long.safetensors")
        .unwrap_or_else(|e| panic!("long N2 provenance: {e}"));
    let reference =
        Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"));
    let golden = Golden {
        path: golden_dir.join("long.safetensors"),
    };
    let ids: Vec<usize> = golden
        .i64("input_ids")
        .iter()
        .map(|&t| t as usize)
        .collect();
    let k = reference.checkpoint().config.top_k;
    let (keep, compress) = (reference.budget_blocks(), reference.compress());
    let started = std::time::Instant::now();
    let mut h = reference.embed(&ids).expect("invariant: embedding");
    let (mut forced_total, mut swaps_total, mut ties_total) = (0, 0, 0);
    // QSA layers out of tolerance by drift (recorded, no gate).
    let mut drifted = Vec::new();
    for layer in 0..reference.checkpoint().config.layer_kinds.len() {
        let (torch_sets, torch_probs) = golden.routing(layer, k);
        let forced_routing = forced_torch_routing(&torch_sets, &torch_probs, k);
        forced_total += forced_routing.iter().filter(|f| f.is_some()).count();
        let torch_selection = golden
            .has(&format!("qsa_mask.{layer}"))
            .then(|| golden.mask_selection(&format!("qsa_mask.{layer}")));
        let out = reference
            .layer_forced(
                layer,
                &h,
                &ids,
                torch_selection.as_deref(),
                Some(&forced_routing),
            )
            .expect("invariant: CPU layer");
        let swaps = justify_routing(&out.routing, &torch_sets, &torch_probs, k)
            .unwrap_or_else(|e| panic!("routing layer {layer}: {e}"));
        swaps_total += swaps.len();
        if let (Some(trace), Some(torch)) = (out.qsa.as_ref(), torch_selection.as_ref()) {
            let torch_scores = golden.qsa_scores(layer);
            // Drift of the Rust/torch scores, relative to 1 + |torch| like SCORE_TOL.
            let drift = trace
                .scores
                .iter()
                .zip(&torch_scores)
                .flat_map(|(rs, ts)| {
                    rs.iter()
                        .zip(ts)
                        .map(|(r, t)| (r - t).abs() / (1.0 + t.abs()))
                })
                .fold(0.0_f32, f32::max);
            let sparse = trace.scores.iter().filter(|row| row.len() > keep).count();
            // All layers are recorded before the failure, to locate the drift.
            match justify_qsa(trace, torch, &torch_scores, keep, compress) {
                Ok(ties) => {
                    ties_total += ties;
                    eprintln!(
                        "layer {layer}: {sparse} queries in sparse regime, {ties} ties \
                         justified, score drift {drift:.2e}"
                    );
                }
                Err(e) => {
                    eprintln!("layer {layer}: score drift {drift:.2e}, {e}");
                    drifted.push(layer);
                }
            }
        }
        h = out.hidden;
    }
    let positions: Vec<usize> = golden
        .i64("logit_positions")
        .iter()
        .map(|&p| p as usize)
        .collect();
    let width = h.as_matrix().expect("invariant: 2D").1;
    let rows: Vec<f32> = positions
        .iter()
        .flat_map(|&p| h.data()[p * width..(p + 1) * width].iter().copied())
        .collect();
    let picked = Tensor::from_vec(vec![positions.len(), width], rows).expect("invariant: rows");
    let logits = reference
        .logits(&reference.final_mixer(&picked).expect("invariant: mixer"))
        .expect("invariant: logits");
    let oracle = golden.f32("logits");
    let (mean, worst) = kl_per_token(&oracle, &logits);
    let vocab = logits.as_matrix().expect("invariant: 2D").1;
    let top1 = (0..positions.len())
        .filter(|&i| {
            argmax(&logits.data()[i * vocab..(i + 1) * vocab])
                != argmax(&oracle.data()[i * vocab..(i + 1) * vocab])
        })
        .count();
    eprintln!(
        "N2 long: {} tokens in {:.0} s; forced experts {forced_total}, justified swaps \
         {swaps_total}, QSA ties {ties_total}; mean KL {mean:.2e}, max {worst:.2e}, \
         top-1 differing {top1} out of {}",
        ids.len(),
        started.elapsed().as_secs_f64(),
        positions.len()
    );
    assert!(
        mean <= KL_TOL && worst <= KL_TOL,
        "KL {mean:.2e} / {worst:.2e}"
    );
    eprintln!("QSA layers out of tolerance by drift: {drifted:?}");
    assert_eq!(top1, 0, "top-1 differs");
}

/// CPU MTP head (transcription of `graph_mtp`) against `mtp_golden.safetensors`
/// (`oracle_dump.py --mtp`): QSA + MoE layer and head mixer official from
/// transformers on the `mtp.*` weights, transcribed fc input; pairs
/// `(h_t, tok_{t+1})` of the 4096 tokens of the long golden, `h_t` shared.
///
/// Gates: fc input and layer output within `LAYER_TOL` at the frozen positions;
/// justified routing and torch experts forced on the torch near-ties;
/// indexer scores within `SCORE_TOL`, selection justified within `TIE_TOL`
/// (torch selection forced for the output); head logits KL ≤ 1e-3 and
/// identical top-1. The draft's agreement with the trunk argmax (long golden)
/// is published: the only independent check of the input and the head, the
/// layer coming from transformers.
#[test]
#[ignore = "real weights: SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4EXP_GOLDEN"]
fn n2_mtp_head_matches_transformers_blocks() {
    let Some((dir, golden_dir)) = n2_paths() else {
        return;
    };
    check_provenance(&dir, &golden_dir, "mtp_golden.safetensors")
        .unwrap_or_else(|e| panic!("MTP provenance: {e}"));
    check_provenance(&dir, &golden_dir, "long.safetensors")
        .unwrap_or_else(|e| panic!("long N2 provenance: {e}"));
    // The MTP golden derives from the long golden: same fingerprint as the one consumed.
    let provenance: serde_json::Value = serde_json::from_slice(
        &std::fs::read(golden_dir.join("provenance.json")).expect("invariant: provenance"),
    )
    .expect("invariant: json");
    assert_eq!(
        provenance["goldens"]["mtp_golden.safetensors"]["run"]["long_sha256"].as_str(),
        Some(sha256_file(&golden_dir.join("long.safetensors")).as_str()),
        "MTP golden computed on a different long golden"
    );
    let reference =
        Qwen4ExpReference::new(Qwen4ExpCheckpoint::open(&dir).expect("invariant: checkpoint"));
    let golden = Golden {
        path: golden_dir.join("mtp_golden.safetensors"),
    };
    let long = Golden {
        path: golden_dir.join("long.safetensors"),
    };
    let h = golden.f32("mtp_h");
    let next: Vec<usize> = golden
        .i64("mtp_next_ids")
        .iter()
        .map(|&t| t as usize)
        .collect();
    let positions: Vec<usize> = golden
        .i64("mtp_positions")
        .iter()
        .map(|&p| p as usize)
        .collect();
    let width = h.as_matrix().expect("invariant: 2D").1;
    let pick = |t: &Tensor| -> Tensor {
        let rows: Vec<f32> = positions
            .iter()
            .flat_map(|&p| t.data()[p * width..(p + 1) * width].iter().copied())
            .collect();
        Tensor::from_vec(vec![positions.len(), width], rows).expect("invariant: rows")
    };
    let started = std::time::Instant::now();
    let x = reference
        .mtp_input(&h, &next)
        .expect("invariant: MTP input");
    assert_close("MTP input", &pick(&x), &golden.f32("mtp_input"), LAYER_TOL);
    // Input mutations: shifted pairs `(h_{t−1}, tok_{t+1})` and permuted
    // streams must fall outside the tolerance.
    let hidden = width / reference.checkpoint().config.hc_count;
    let mut shifted = h.data().to_vec();
    shifted.copy_within(..(next.len() - 1) * width, width);
    let mut permuted = h.data().to_vec();
    for row in permuted.chunks_exact_mut(width) {
        row.rotate_left(hidden);
    }
    for (label, data) in [("shifted pairs", shifted), ("permuted streams", permuted)] {
        let mutated = reference
            .mtp_input(
                &Tensor::from_vec(vec![next.len(), width], data).expect("invariant: shape"),
                &next,
            )
            .expect("invariant: mutated input");
        let (rel, _) = relative_error(pick(&mutated).data(), golden.f32("mtp_input").data());
        eprintln!("mutation {label}: input gap {rel:.2e}");
        assert!(rel > LAYER_TOL, "mutation {label} not detected ({rel:.2e})");
    }
    let k = reference.checkpoint().config.top_k;
    let (keep, compress) = (reference.budget_blocks(), reference.compress());
    let (torch_sets, torch_probs) = golden.routing(0, k);
    let forced_routing = forced_torch_routing(&torch_sets, &torch_probs, k);
    let torch_selection = golden.mask_selection("qsa_mask.0");
    let out = reference
        .mtp_layer(&x, Some(&torch_selection), Some(&forced_routing))
        .expect("invariant: MTP layer");
    let swaps = justify_routing(&out.routing, &torch_sets, &torch_probs, k)
        .unwrap_or_else(|e| panic!("MTP routing: {e}"));
    let trace = out.qsa.as_ref().expect("invariant: trace QSA");
    let ties = justify_qsa(
        trace,
        &torch_selection,
        &golden.qsa_scores(0),
        keep,
        compress,
    )
    .unwrap_or_else(|e| panic!("MTP QSA: {e}"));
    let picked = pick(&out.hidden);
    assert_close("MTP output", &picked, &golden.f32("mtp_output"), LAYER_TOL);
    let logits = reference
        .logits(&reference.mtp_head(&picked).expect("invariant: mixer MTP"))
        .expect("invariant: logits MTP");
    let oracle = golden.f32("logits");
    let (mean, worst) = kl_per_token(&oracle, &logits);
    let vocab = logits.as_matrix().expect("invariant: 2D").1;
    let row = |t: &Tensor, i: usize| argmax(&t.data()[i * vocab..(i + 1) * vocab]);
    let top1 = (0..positions.len())
        .filter(|&i| row(&logits, i) != row(&oracle, i))
        .count();
    // Draft agreement (row t, predicts tok_{t+2}) with the trunk: long
    // golden argmax at position t+1, and real text tok_{t+2}.
    let trunk_positions: Vec<usize> = long
        .i64("logit_positions")
        .iter()
        .map(|&p| p as usize)
        .collect();
    let trunk = long.f32("logits");
    let (mut with_trunk, mut trunk_rows, mut with_text, mut text_rows) = (0, 0, 0, 0);
    for (i, &t) in positions.iter().enumerate() {
        let draft = row(&logits, i);
        if let Some(j) = trunk_positions.iter().position(|&p| p == t + 1) {
            trunk_rows += 1;
            with_trunk += usize::from(draft == row(&trunk, j));
        }
        if t + 1 < next.len() {
            text_rows += 1;
            with_text += usize::from(draft == next[t + 1]);
        }
    }
    eprintln!(
        "MTP: {} pairs in {:.0} s; {} justified routing swaps, {ties} QSA ties; \
         mean KL {mean:.2e}, max {worst:.2e}, top-1 differing {top1} out of {}; draft \
         agreement with the trunk argmax {with_trunk}/{trunk_rows}, with the text \
         {with_text}/{text_rows}",
        next.len(),
        started.elapsed().as_secs_f64(),
        swaps.len(),
        positions.len()
    );
    assert!(
        mean <= KL_TOL && worst <= KL_TOL,
        "KL {mean:.2e} / {worst:.2e}"
    );
    assert_eq!(top1, 0, "MTP top-1 differs from transformers");
    // Only check outside the shared transcription (input, pairing, mixer):
    // a badly assembled draft collapses the agreement with the trunk (measured 49/64).
    assert!(
        2 * with_trunk >= trunk_rows,
        "draft agreement with the trunk {with_trunk}/{trunk_rows} below 1/2"
    );
}
