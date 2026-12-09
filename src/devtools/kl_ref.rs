//! Full-vocabulary KL reference, independent of the llama.cpp format.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{CausalDecoder, InferError, Result};

const VERSION: u32 = 1;
const MAX_JSON: u64 = 1 << 20;
const MAX_TOKENS: usize = 65_536;
const MAX_VALUES: usize = 64 * 1024 * 1024;
const TRANSFORMS: &str = "after_softcapping_before_temperature_top_k_top_p";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    version: u32,
    prompt_ids: Vec<usize>,
    forced_ids: Vec<usize>,
    vocab: usize,
    n: usize,
    config_sha256: String,
    /// Sample: executed embeddings 0/middle/last and the final norm, f32 LE.
    weights_sample_sha256: String,
    transformations: String,
}

/// Measurements over the n distributions, KL in nats and probabilities in [0, 1].
#[derive(Debug, Default, Serialize)]
pub struct Metrics {
    pub n: usize,
    pub vocab: usize,
    pub kl_mean: f64,
    pub kl_max: f64,
    /// 99th percentile of the per-step KL (nearest rank).
    pub kl_p99: f64,
    pub top1_agreement: f64,
    /// Signed mean of p_cur(forced token) - p_ref(forced token).
    pub forced_delta_p_mean: f64,
    /// Absolute maximum of the forced-token difference.
    pub forced_delta_p_max: f64,
    /// Mean of |p_cur - p_ref| for the single forced token at each step.
    pub forced_abs_delta_p_mean: f64,
    /// Mean of |p_cur - p_ref| over the n * vocab entries.
    pub mean_abs_delta_p: f64,
}

fn invalid(message: impl Into<String>) -> InferError {
    InferError::Config(format!("KL reference: {}", message.into()))
}

fn io<T>(path: &Path, result: std::io::Result<T>) -> Result<T> {
    result.map_err(|source| InferError::Io {
        path: path.into(),
        source,
    })
}

fn dimensions(prompt: &[usize], n: usize, vocab: usize) -> Result<usize> {
    if prompt.is_empty()
        || prompt.len() > MAX_TOKENS
        || n == 0
        || n > MAX_TOKENS
        || vocab == 0
        || prompt.iter().any(|&id| id >= vocab)
    {
        return Err(invalid("invalid prompt, step count or vocabulary"));
    }
    n.checked_mul(vocab)
        .filter(|&values| values <= MAX_VALUES)
        .and_then(|values| values.checked_mul(4))
        .ok_or_else(|| invalid("reference larger than 256 MiB"))
}

fn read_metadata(path: &Path, vocab: usize) -> Result<Metadata> {
    let json = path.join("ref.json");
    let file = io(&json, File::open(&json))?;
    let mut bytes = Vec::new();
    io(&json, file.take(MAX_JSON + 1).read_to_end(&mut bytes))?;
    if bytes.len() as u64 > MAX_JSON {
        return Err(invalid("ref.json exceeds 1 MiB"));
    }
    let meta: Metadata =
        serde_json::from_slice(&bytes).map_err(|source| InferError::Json { path: json, source })?;
    if meta.version != VERSION {
        return Err(invalid(format!("unknown version: {}", meta.version)));
    }
    if meta.vocab != vocab {
        return Err(invalid(format!(
            "vocabulary mismatch: {} != {vocab}",
            meta.vocab
        )));
    }
    let expected = dimensions(&meta.prompt_ids, meta.n, meta.vocab)?;
    if meta.forced_ids.len() != meta.n
        || meta.forced_ids.iter().any(|&id| id >= vocab)
        || meta.transformations != TRANSFORMS
        || [&meta.config_sha256, &meta.weights_sample_sha256]
            .iter()
            .any(|hash| hash.len() != 64 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()))
    {
        return Err(invalid("incompatible metadata"));
    }
    let bin = path.join("ref.bin");
    if io(&bin, fs::metadata(&bin))?.len() != expected as u64 {
        return Err(invalid("ref.bin truncated or incompatible size"));
    }
    Ok(meta)
}

/// Records exactly n greedy tokens (EOS included) in PATH/ref.{bin,json}.
/// The distributions predict `forced_ids[i]` after `prompt + forced_ids[..i]`.
/// No sampling and no fallback of the prefill, the projection or the resident decode.
/// No prefill logit is kept except for its last position.
pub fn record(
    model: &CausalDecoder,
    prompt_ids: &[usize],
    n_steps: usize,
    path: &Path,
) -> Result<()> {
    let (vocab, config_sha256, weights_sample_sha256) = model.kl_reference_identity()?;
    dimensions(prompt_ids, n_steps, vocab)?;
    let (forced_ids, rows) = record_rows(model, prompt_ids, n_steps)?;
    let meta = Metadata {
        version: VERSION,
        prompt_ids: prompt_ids.to_vec(),
        forced_ids,
        vocab,
        n: n_steps,
        config_sha256,
        weights_sample_sha256,
        transformations: TRANSFORMS.into(),
    };
    let json = path.join("ref.json");
    let bytes = serde_json::to_vec(&meta).map_err(|source| InferError::Json {
        path: json.clone(),
        source,
    })?;
    if bytes.len() as u64 > MAX_JSON {
        return Err(invalid("ref.json exceeds 1 MiB"));
    }
    // A fresh directory avoids leaving an old JSON that points to a partially
    // rewritten binary. The JSON is published after the binary is closed.
    io(path, fs::create_dir(path))?;
    let bin = path.join("ref.bin");
    let mut writer = BufWriter::new(io(&bin, File::create(&bin))?);
    for row in rows {
        if row.len() != vocab {
            return Err(invalid("logits width differs from the vocabulary"));
        }
        for value in log_softmax(&row)? {
            io(&bin, writer.write_all(&value.to_le_bytes()))?;
        }
    }
    io(&bin, writer.flush())?;
    drop(writer);
    io(&json, fs::write(&json, bytes))
}

/// Replays the reference tokens and writes a single JSON line to stdout.
/// The fingerprints are informative: comparing different weights is expected.
pub fn compare(model: &CausalDecoder, path: &Path) -> Result<Metrics> {
    let (vocab, _, _) = model.kl_reference_identity()?;
    let meta = read_metadata(path, vocab)?;
    // Validate the values before the prefill and the decode.
    let reference = read_rows(path, &meta)?;
    let current = compare_rows(model, &meta)?;
    let mut metrics = Metrics {
        n: meta.n,
        vocab,
        ..Metrics::default()
    };
    let mut kls = Vec::with_capacity(meta.n);
    for ((reference, current), &token) in reference.iter().zip(&current).zip(&meta.forced_ids) {
        kls.push(metrics.add(reference, current, token)?);
    }
    kls.sort_by(f64::total_cmp);
    metrics.kl_p99 = kls[(kls.len() * 99).div_ceil(100) - 1];
    metrics.kl_mean /= meta.n as f64;
    metrics.top1_agreement /= meta.n as f64;
    metrics.forced_delta_p_mean /= meta.n as f64;
    metrics.forced_abs_delta_p_mean /= meta.n as f64;
    metrics.mean_abs_delta_p /= (meta.n * vocab) as f64;
    let json = serde_json::to_string(&metrics).map_err(|source| InferError::Json {
        path: path.into(),
        source,
    })?;
    io(
        Path::new("stdout"),
        writeln!(std::io::stdout().lock(), "{json}"),
    )?;
    Ok(metrics)
}

fn read_rows(path: &Path, meta: &Metadata) -> Result<Vec<Vec<f32>>> {
    let bin = path.join("ref.bin");
    let mut reader = BufReader::new(io(&bin, File::open(&bin))?);
    let mut rows = Vec::with_capacity(meta.n);
    for _ in 0..meta.n {
        let mut row = Vec::with_capacity(meta.vocab);
        for _ in 0..meta.vocab {
            let mut bytes = [0; 4];
            io(&bin, reader.read_exact(&mut bytes))?;
            row.push(f32::from_le_bytes(bytes));
        }
        let sum = row.iter().map(|&x| f64::from(x).exp()).sum::<f64>();
        if row.iter().any(|x| !x.is_finite() || *x > 0.0) || (sum - 1.0).abs() > 1e-5 {
            return Err(invalid("log-probabilities not finite or not normalized"));
        }
        rows.push(row);
    }
    let mut tail = [0];
    if io(&bin, reader.read(&mut tail))? != 0 {
        return Err(invalid("extra data after ref.bin"));
    }
    Ok(rows)
}

// Same f32 rounding for the reference and the candidate; the metrics are then
// computed in f64, renormalizing the slight rounding of the stored log-softmax.
fn log_softmax(logits: &[f32]) -> Result<Vec<f32>> {
    let normalized = normalize(logits)?;
    normalized
        .into_iter()
        .map(|x| {
            let x = x as f32;
            if x.is_finite() {
                Ok(x)
            } else {
                Err(invalid("log-softmax out of f32 range"))
            }
        })
        .collect()
}

pub(super) fn normalize(values: &[f32]) -> Result<Vec<f64>> {
    if values.is_empty() || values.iter().any(|x| !x.is_finite()) {
        return Err(invalid("empty or non-finite distribution"));
    }
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let log_sum = values
        .iter()
        .map(|&x| (f64::from(x) - max).exp())
        .sum::<f64>()
        .ln();
    Ok(values
        .iter()
        .map(|&x| (f64::from(x) - max) - log_sum)
        .collect())
}

pub(super) fn top1(values: &[f32]) -> usize {
    // First index on ties, like the engine's greedy argmax.
    values
        .iter()
        .enumerate()
        .fold(0, |best, (i, x)| if *x > values[best] { i } else { best })
}

impl Metrics {
    fn add(&mut self, reference: &[f32], current: &[f32], token: usize) -> Result<f64> {
        if reference.len() != current.len() || token >= reference.len() {
            return Err(invalid("incompatible distributions"));
        }
        let p = normalize(reference)?;
        // The file keeps the reference greedy token, before any rounding.
        // The candidate argmax must also precede the f32 log-softmax.
        let current_top1 = top1(current);
        let q = normalize(&log_softmax(current)?)?;
        let kl = p
            .iter()
            .zip(&q)
            .map(|(&p, &q)| p.exp() * (p - q))
            .sum::<f64>()
            .max(0.0);
        self.kl_mean += kl;
        self.kl_max = self.kl_max.max(kl);
        self.top1_agreement += f64::from(token == current_top1);
        let delta = q[token].exp() - p[token].exp();
        self.forced_delta_p_mean += delta;
        self.forced_abs_delta_p_mean += delta.abs();
        self.forced_delta_p_max = self.forced_delta_p_max.max(delta.abs());
        self.mean_abs_delta_p += p
            .iter()
            .zip(q)
            .map(|(&p, q)| (q.exp() - p.exp()).abs())
            .sum::<f64>();
        Ok(kl)
    }
}

/// NOTE: `SARAGOSSA_KL_KV_BF16=1` switches the reference arena to bf16, the only
/// dtype where `SARAGOSSA_RUST_KV_QUANT` applies; without it the arena stays f32.
#[cfg(gpu_metal)]
fn kv_bf16() -> bool {
    std::env::var_os("SARAGOSSA_KL_KV_BF16").is_some_and(|value| value == "1")
}

#[cfg(gpu_metal)]
fn record_rows(
    model: &CausalDecoder,
    prompt: &[usize],
    n: usize,
) -> Result<(Vec<usize>, Vec<Vec<f32>>)> {
    let (mut cache, state) = model.resident_reference_start(prompt, n, kv_bf16())?;
    let mut logits = model.resident_reference_initial_logits(&cache, &state)?;
    let mut ids = Vec::with_capacity(n);
    let mut rows = Vec::with_capacity(n);
    for step in 0..n {
        log_softmax(&logits)?;
        let token = top1(&logits);
        ids.push(token);
        rows.push(logits);
        logits = if step + 1 < n {
            let raw = model.resident_reference_step(&mut cache, token)?;
            model
                .finalize_logits(&crate::Tensor::row(raw)?)?
                .data()
                .to_vec()
        } else {
            Vec::new()
        };
    }
    Ok((ids, rows))
}

#[cfg(gpu_metal)]
fn compare_rows(model: &CausalDecoder, meta: &Metadata) -> Result<Vec<Vec<f32>>> {
    let (mut cache, state) = model.resident_reference_start(&meta.prompt_ids, meta.n, kv_bf16())?;
    let mut rows = vec![model.resident_reference_initial_logits(&cache, &state)?];
    for &token in &meta.forced_ids[..meta.n - 1] {
        let raw = model.resident_reference_step(&mut cache, token)?;
        rows.push(
            model
                .finalize_logits(&crate::Tensor::row(raw)?)?
                .data()
                .to_vec(),
        );
    }
    Ok(rows)
}

#[cfg(not(gpu_metal))]
fn record_rows(_: &CausalDecoder, _: &[usize], _: usize) -> Result<(Vec<usize>, Vec<Vec<f32>>)> {
    Err(invalid("resident Metal required"))
}

#[cfg(not(gpu_metal))]
fn compare_rows(_: &CausalDecoder, _: &Metadata) -> Result<Vec<Vec<f32>>> {
    Err(invalid("resident Metal required"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_identity_and_analytic_kl() {
        let p = log_softmax(&[0.75_f32.ln(), 0.25_f32.ln()]).expect("invariant: p");
        let q = log_softmax(&[0.25_f32.ln(), 0.75_f32.ln()]).expect("invariant: q");
        let mut same = Metrics::default();
        same.add(&p, &p, 0).expect("invariant: identity");
        assert_eq!(same.kl_mean, 0.0);
        assert_eq!(same.top1_agreement, 1.0);
        assert_eq!(same.mean_abs_delta_p, 0.0);
        let mut diff = Metrics::default();
        diff.add(&p, &q, 0).expect("invariant: metrics");
        assert!((diff.kl_mean - 0.5 * 3_f64.ln()).abs() < 1e-7);
        assert_eq!(diff.top1_agreement, 0.0);
        assert!((diff.forced_delta_p_mean + 0.5).abs() < 1e-7);
        assert!((diff.forced_delta_p_max - 0.5).abs() < 1e-7);
        assert!((diff.mean_abs_delta_p / 2.0 - 0.5).abs() < 1e-7);
        assert!((diff.forced_abs_delta_p_mean - 0.5).abs() < 1e-7);
        diff.add(&p, &q, 1).expect("invariant: opposite difference");
        assert!(diff.forced_delta_p_mean.abs() < 1e-7);
        assert!((diff.forced_abs_delta_p_mean / 2.0 - 0.5).abs() < 1e-7);
    }

    #[test]
    fn metrics_top1_precedes_log_softmax_rounding() {
        let reference = [0.0, 1e-8];
        let current = [1e-8, 0.0];
        let stored = log_softmax(&reference).expect("invariant: reference");
        assert_eq!(stored, log_softmax(&current).expect("invariant: candidate"));
        let mut different = Metrics::default();
        different
            .add(&stored, &current, top1(&reference))
            .expect("invariant: metrics");
        assert_eq!(different.top1_agreement, 0.0);
        let mut same = Metrics::default();
        same.add(&stored, &reference, top1(&reference))
            .expect("invariant: metrics");
        assert_eq!(same.top1_agreement, 1.0);
    }

    #[test]
    fn metrics_extreme_logits_and_invalid_values() {
        let p = log_softmax(&[10000.0, -10000.0]).expect("invariant: stable");
        assert_eq!(p, [0.0, -20000.0]);
        let mut metrics = Metrics::default();
        metrics
            .add(&p, &[-20000.0, 0.0], 1)
            .expect("invariant: stable KL");
        assert_eq!(metrics.kl_mean, 20000.0);
        assert!(log_softmax(&[f32::NAN]).is_err());
        assert!(log_softmax(&[]).is_err());
        assert!(metrics.add(&p, &[0.0], 0).is_err());
        assert!(metrics.add(&p, &p, 2).is_err());
        assert_eq!(top1(&[1.0, 1.0]), 0);
    }

    #[test]
    fn reference_rejects_truncated_incompatible_and_unbounded_files() {
        let dir = tempfile::tempdir().expect("invariant: temporary directory");
        let path = dir.path();
        let mut meta = Metadata {
            version: VERSION,
            prompt_ids: vec![0],
            forced_ids: vec![1],
            vocab: 2,
            n: 1,
            config_sha256: "0".repeat(64),
            weights_sample_sha256: "1".repeat(64),
            transformations: TRANSFORMS.into(),
        };
        let save = |meta: &Metadata| {
            fs::write(
                path.join("ref.json"),
                serde_json::to_vec(meta).expect("invariant: JSON"),
            )
            .expect("invariant: JSON write");
        };
        save(&meta);
        let row = log_softmax(&[0.0, 1.0]).expect("invariant: distribution");
        let bytes: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(path.join("ref.bin"), &bytes).expect("invariant: binary");
        assert!(read_metadata(path, 2).is_ok());
        assert_eq!(read_rows(path, &meta).expect("invariant: read"), [row]);
        assert!(read_metadata(path, 3).is_err());
        meta.version += 1;
        save(&meta);
        assert!(read_metadata(path, 2).is_err());
        meta.version = VERSION;
        meta.forced_ids[0] = 2;
        save(&meta);
        assert!(read_metadata(path, 2).is_err());
        meta.forced_ids[0] = 1;
        meta.n = usize::MAX;
        save(&meta);
        assert!(read_metadata(path, 2).is_err());
        meta.n = 1;
        save(&meta);
        fs::write(path.join("ref.bin"), &bytes[..7]).expect("invariant: truncation");
        assert!(read_metadata(path, 2).is_err());
        assert!(read_rows(path, &meta).is_err());
        fs::write(path.join("ref.bin"), [0; 8]).expect("invariant: invalid values");
        assert!(read_rows(path, &meta).is_err());
        fs::write(path.join("ref.json"), vec![b' '; MAX_JSON as usize + 1])
            .expect("invariant: JSON bound");
        assert!(read_metadata(path, 2).is_err());
    }
}
