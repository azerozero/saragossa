//! Qualify the cached f32 reference before using it as a substitute for T.

use std::fs::{self, File};
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{required, Case, Dump, TestResult};
use crate::olala_ref::tests::{mini, REAL_CHAINED_GUARD, REAL_KL_TOL, REVISION};
use crate::olala_ref::{OlalaCache, OlalaCacheMode, OlalaReference};
use crate::qwen4_exp::math::relative_error;
use crate::Tensor;

#[derive(Deserialize)]
struct Truth {
    source: String,
    revision: String,
    compute_dtype: String,
    tf32: bool,
    prefill_tokens: usize,
    torch_prefill: Option<serde_json::Value>,
    tail_chunk: Option<usize>,
    ids_len: usize,
    ids_sha256: String,
    rows: usize,
    vocab: usize,
    sha256: String,
}

impl Truth {
    fn matches_prefill(&self, prompt: usize) -> bool {
        let policy = (prompt > 4096).then(
            || json!({"mode": "full", "plain_through": 4096, "query_block": 512, "decode": 1}),
        );
        prompt >= 2
            && self.ids_len <= 32768
            && self.prefill_tokens == prompt
            && self.torch_prefill == policy
            && self.tail_chunk.is_none()
    }

    fn open(root: &Path, case: &Case) -> TestResult<(Self, BufReader<File>)> {
        let path = root.join("torch-tf-logits.f32");
        let meta = root.join("torch-tf-logits.f32.json");
        if root.is_symlink() || path.is_symlink() || meta.is_symlink() {
            return Err("linked T shard".into());
        }
        let t: Self = serde_json::from_slice(&fs::read(meta)?)?;
        if t.source != "pytorch"
            || t.revision != REVISION
            || t.compute_dtype != "f32"
            || t.tf32
            || !t.matches_prefill(case.prompt_len())
            || t.ids_len != case.ids.len()
            || t.ids_sha256 != case.ids_sha256
            || t.rows != case.rows
            || t.vocab != case.vocab
        {
            return Err("T provenance, prefill, prefixes or dimensions differ".into());
        }
        let mut file = File::open(path)?;
        if file.metadata()?.len() != (case.rows * case.vocab * 4) as u64 {
            return Err("wrong size for T logits".into());
        }
        // Check the whole artifact before spending hours on a reference pass.
        let mut digest = Sha256::new();
        let mut buf = [0; 65536];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            digest.update(&buf[..n]);
        }
        if crate::hex(digest.finalize()) != t.sha256 {
            return Err("T logits hash mismatch".into());
        }
        file.rewind()?;
        Ok((t, BufReader::new(file)))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct Route {
    position: usize,
    layer: usize,
    experts: Vec<usize>,
    margin: f32,
}

/// Keep all decisions for the current call so we can diagnose a changed
/// expert set even when it occurs before the first scored position.
fn call(
    reference: &OlalaReference,
    cache: &mut OlalaCache,
    ids: &[usize],
    offset: usize,
    chunk: usize,
) -> TestResult<(Vec<f32>, Vec<Route>)> {
    let layers = reference.checkpoint().config.layer_kinds.len();
    let mut routes = Vec::with_capacity(ids.len() * layers);
    let mut last = Vec::new();
    for (i, part) in ids.chunks(chunk).enumerate() {
        let start = i * chunk;
        let end = (start + part.len() == ids.len()).then_some(ids.len());
        let hidden = reference.forward_cached_part(
            cache,
            part,
            end,
            &mut |_, _, cpu| cpu(),
            |layer, out| {
                for (j, (&margin, experts)) in out.route_margins.iter().zip(&out.routes).enumerate()
                {
                    routes.push(Route {
                        position: offset + start + j,
                        layer,
                        margin,
                        experts: experts.clone(),
                    });
                }
            },
        )?;
        if end.is_some() {
            last = hidden.last_row()?.to_vec();
        }
    }
    if routes.len() != ids.len() * layers || routes.iter().any(|r| !r.margin.is_finite()) {
        return Err("missing or non-finite route diagnostics".into());
    }
    routes.sort_unstable_by_key(|r| (r.position, r.layer));
    Ok((last, routes))
}

/// Full-vocabulary KL(T || CPU). Promote before subtracting the maximum.
fn kl(t: &[f32], cpu: &[f32]) -> f64 {
    fn log_probs(x: &[f32]) -> Vec<f64> {
        let max = f64::from(x.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let mut logp: Vec<_> = x.iter().map(|&v| f64::from(v) - max).collect();
        let z = logp.iter().map(|v| v.exp()).sum::<f64>().ln();
        logp.iter_mut().for_each(|v| *v -= z);
        logp
    }
    log_probs(t)
        .into_iter()
        .zip(log_probs(cpu))
        .map(|(p, q)| p.exp() * (p - q))
        .sum()
}

fn top_two(x: &[f32]) -> (usize, f64) {
    let (mut best, mut second) = (0, f32::NEG_INFINITY);
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > x[best] {
            second = x[best];
            best = i;
        } else {
            second = second.max(v);
        }
    }
    (best, f64::from(x[best]) - f64::from(second))
}

// On prompts fitting in one 256-row block use a smaller control block so
// the boundary check never compares a prefill with the same partition.
fn control_chunk(n: usize) -> usize {
    match n {
        0..=64 => 1,
        65..=256 => 64,
        _ => n,
    }
}

fn qualify(
    reference: &OlalaReference,
    case: &Case,
    root: &Path,
    out: &Path,
    check_chunks: bool,
) -> TestResult {
    let (t, mut file) = Truth::open(root, case)?;
    let mut dump = Dump::new(case, out, "cpu-tf-logits.f32")?;
    let new_cache =
        || OlalaCache::with_mode(&reference.checkpoint().config, OlalaCacheMode::TorchF32);
    let mut cache = new_cache();
    let mut control = check_chunks.then(new_cache);
    let chunk = if check_chunks { 256 } else { t.prefill_tokens };
    let mut metrics = Vec::new();
    let mut failed = Vec::new();
    let mut raw = vec![0; case.vocab * 4];
    let mut start = 0;
    for (row, ids) in case.calls().enumerate() {
        let end = start + ids.len();
        let (hidden, routes) = call(reference, &mut cache, ids, start, chunk)?;
        if let Some(other) = &mut control {
            let (whole, expected) = call(reference, other, ids, start, control_chunk(ids.len()))?;
            if let Some((a, b)) = routes.iter().zip(&expected).find(|(a, b)| a != b) {
                return Err(format!("chunk routing mismatch: {a:?} vs {b:?}").into());
            }
            if !hidden
                .iter()
                .zip(&whole)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return Err(format!("chunked residual differs after {end} tokens").into());
            }
        }
        start = end;
        let route = routes
            .iter()
            .min_by(|a, b| a.margin.total_cmp(&b.margin))
            .ok_or("no router")?;
        let scored_routes =
            &routes[routes.len() - reference.checkpoint().config.layer_kinds.len()..];
        file.read_exact(&mut raw)?;
        let truth: Vec<_> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if truth.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite T row {row}").into());
        }
        let cpu = reference
            .logits(&Tensor::from_vec(vec![1, hidden.len()], hidden)?)?
            .into_data();
        dump.row(&cpu)?;
        let divergence = kl(&truth, &cpu);
        let (rel, max_abs) = relative_error(&cpu, &truth);
        let (want, gap) = top_two(&truth);
        let got = top_two(&cpu).0;
        eprintln!("row {row} prefix {end} KL={divergence:.4e} rel={rel:.4e} T={want} CPU={got} gap={gap:.4e} min_route={route:?}");
        metrics.push(
            json!({"prefix": end, "kl": divergence, "relative_error": rel,
            "max_abs": max_abs, "t_top1": want, "cpu_top1": got, "t_margin": gap,
            "min_route": route, "routes": scored_routes}),
        );
        // Keep the existing N2 reference guards. The paired v4 judge and
        // independent calibration are separate from this qualification.
        if !divergence.is_finite()
            || divergence >= REAL_KL_TOL
            || rel >= REAL_CHAINED_GUARD
            || got != want
        {
            failed.push(row);
        }
    }
    dump.finish(json!({"source": "saragossa-cpu", "cache": "torch-f32",
        "prefill_tokens": t.prefill_tokens, "chunk": chunk, "checked_chunks": check_chunks,
        "control_chunk": check_chunks.then(|| control_chunk(t.prefill_tokens)),
        "t_sha256": t.sha256, "metrics": metrics, "failed_rows": failed}))?;
    if !failed.is_empty() {
        return Err(format!("CPU reference failed N2 guards on rows {failed:?}").into());
    }
    Ok(())
}

fn run(check_chunks: bool) -> TestResult {
    let (case, reference, out) = Case::load()?;
    let ids = required("SARAGOSSA_OLALA_DIAG_IDS")?;
    let root = Path::new(&ids).parent().ok_or("missing T directory")?;
    qualify(&reference, &case, root, &out, check_chunks)
}

#[test]
#[ignore = "real weights and a pinned PyTorch f32 shard"]
fn olala_v4_qualify_t() -> TestResult {
    run(false)
}

#[test]
#[ignore = "real weights and a pinned PyTorch f32 shard, paired chunk check"]
fn olala_v4_qualify_chunks() -> TestResult {
    run(true)
}

#[test]
fn mini_qualifies_full_prefill_and_cached_scored_rows() -> TestResult {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let vocab = reference.checkpoint().config.vocab;
    let text = ids
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let case = Case::parse(&text, 4, vocab)?;
    let (_, logits) = golden.f32("logits");
    let bytes: Vec<_> = logits[(case.prompt_len() - 1) * vocab..]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let path = root.join("torch-tf-logits.f32");
    let sidecar = root.join("torch-tf-logits.f32.json");
    fs::write(&path, &bytes)?;
    let mut meta = json!({"source": "pytorch", "revision": REVISION, "compute_dtype": "f32",
        "tf32": false, "prefill_tokens": 17, "ids_len": ids.len(), "ids_sha256": case.ids_sha256,
        "rows":case.rows, "vocab":vocab, "sha256":crate::hex(Sha256::digest(&bytes))});
    fs::write(&sidecar, serde_json::to_vec(&meta)?)?;
    qualify(&reference, &case, root, &root.join("cpu"), true)?;
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("cpu/cpu-tf-logits.f32.json"))?)?;
    assert_eq!(report["metrics"][0]["prefix"], 17);
    assert_eq!(report["metrics"][3]["routes"][4]["position"], 19);
    assert_eq!(report["failed_rows"], json!([]));
    for (field, wrong) in [
        ("ids_sha256", json!("changed")),
        ("rows", json!(5)),
        ("tf32", json!(true)),
        ("revision", json!("wrong")),
        ("compute_dtype", json!("bf16")),
        ("prefill_tokens", json!(15)),
        ("prefill_tokens", json!(18)),
    ] {
        let saved = meta[field].take();
        meta[field] = wrong;
        fs::write(&sidecar, serde_json::to_vec(&meta)?)?;
        assert!(Truth::open(root, &case).is_err(), "{field}");
        meta[field] = saved;
    }
    fs::write(&sidecar, serde_json::to_vec(&meta)?)?;
    fs::write(&path, &bytes[4..])?;
    assert!(Truth::open(root, &case).is_err());
    let mut corrupt = bytes;
    corrupt[0] ^= 1;
    fs::write(&path, &corrupt)?;
    assert!(Truth::open(root, &case).is_err());
    corrupt[..4].copy_from_slice(&1000_f32.to_le_bytes());
    meta["sha256"] = json!(crate::hex(Sha256::digest(&corrupt)));
    fs::write(&sidecar, serde_json::to_vec(&meta)?)?;
    fs::write(&path, &corrupt)?;
    assert!(qualify(&reference, &case, root, &root.join("drift"), false).is_err());
    let failed: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("drift/cpu-tf-logits.f32.json"))?)?;
    assert_eq!(failed["failed_rows"], json!([0]));
    corrupt[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    meta["sha256"] = json!(crate::hex(Sha256::digest(&corrupt)));
    fs::write(&sidecar, serde_json::to_vec(&meta)?)?;
    fs::write(&path, &corrupt)?;
    assert!(qualify(&reference, &case, root, &root.join("bad"), false).is_err());
    assert!(!root.join("bad/cpu-tf-logits.f32").exists());
    Ok(())
}

#[test]
fn long_truth_requires_the_registered_full_prefill() -> TestResult {
    let mut t: Truth = serde_json::from_value(json!({
        "source": "pytorch", "revision": REVISION, "compute_dtype": "f32",
        "tf32": false, "ids_len": 32768, "ids_sha256": "", "sha256": "",
        "rows": 1024, "vocab": 3, "prefill_tokens": 31745,
    }))?;
    assert!(!t.matches_prefill(31745));
    t.torch_prefill = Some(json!({
        "mode": "full", "plain_through": 4096, "query_block": 512, "decode": 1
    }));
    assert!(t.matches_prefill(31745));
    t.tail_chunk = Some(256);
    assert!(!t.matches_prefill(31745));
    t.tail_chunk = None;
    t.prefill_tokens = 4096;
    assert!(!t.matches_prefill(31745));
    Ok(())
}

#[test]
fn mini_prefill_boundaries_keep_routes_and_next_state() -> TestResult {
    let (reference, golden) = mini();
    let ids: Vec<_> = golden.ids("ids").into_iter().cycle().take(259).collect();
    let c = &reference.checkpoint().config;
    for n in [255, 256, 257] {
        let mut control = OlalaCache::with_mode(c, OlalaCacheMode::TorchF32);
        let mut parts = OlalaCache::with_mode(c, OlalaCacheMode::TorchF32);
        for (start, end) in [(0, n), (n, n + 1), (n + 1, n + 2)] {
            let a = call(
                &reference,
                &mut control,
                &ids[start..end],
                start,
                control_chunk(n),
            )?;
            let b = call(&reference, &mut parts, &ids[start..end], start, 256)?;
            assert_eq!(a, b, "prefill={n} end={end}");
        }
    }
    Ok(())
}

#[test]
fn kl_uses_full_vocabulary_and_lowest_id_wins_ties() {
    assert_eq!(top_two(&[-0., 0., -1.]), (0, 0.));
    let t = [1., 1., 1.];
    let got = [1., 1., 0.];
    let expected = ((2. + (-1_f64).exp()) / 3.).ln() + 1. / 3.;
    assert!((kl(&t, &got) - expected).abs() < 1e-14);
}
