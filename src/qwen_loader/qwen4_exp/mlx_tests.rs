//! Same small trunk in both formats: checks the physical read, the logits
//! and generation beyond the first step.

use super::{read_json, tests::converted_fixture, Qwen4ExpCheckpoint};
use crate::qwen4_exp::Qwen4ExpReference;
use safetensors::tensor::TensorView;
use safetensors::{serialize, Dtype, SafeTensors};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use tempfile::TempDir;

type TestResult<T> = Result<T, Box<dyn std::error::Error>>;
type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

const TABLE: &str = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards";
const PARTS: usize = 11;

fn save(path: &Path, tensors: &Tensors) -> TestResult<()> {
    let views = tensors
        .iter()
        .map(|(name, (dtype, shape, bytes))| {
            Ok((name, TensorView::new(*dtype, shape.clone(), bytes)?))
        })
        .collect::<Result<Vec<_>, safetensors::SafeTensorError>>()?;
    fs::write(path, serialize(views, None)?)?;
    Ok(())
}

fn write_json(path: &Path, data: &Value) -> TestResult<()> {
    Ok(fs::write(path, serde_json::to_vec(data)?)?)
}

// Four values exactly representable in both formats. The row, the column
// and the group change the value, including at the fragment seam.
fn code(row: usize, col: usize) -> usize {
    (row + col + col / 8) % 4
}

pub(super) fn fixture() -> TestResult<(TempDir, TempDir)> {
    fixture_with_shards(&["model.safetensors"])
}

pub(super) fn fixture_with_shards(shard_names: &[&str]) -> TestResult<(TempDir, TempDir)> {
    let old = converted_fixture();
    let dir = old.path();
    let mlx = tempfile::tempdir()?;
    let dst = mlx.path();
    let mut config = read_json(&dir.join("config.json"))?;
    config["model_type"] = json!("qwen4_moe");
    config["text_config"]["model_type"] = json!("qwen4_moe_text");
    config["text_config"]["split_ngram_parts"] = json!(PARTS);
    let meta = read_json(&dir.join("ngram/meta.json"))?;
    let rows = meta["shape"][0].as_u64().ok_or("rows")? as usize;
    let width = meta["shape"][1].as_u64().ok_or("width")? as usize;
    assert_eq!(width, 16);
    let mut raw = Vec::new();
    let mut shards = vec![Tensors::new(); shard_names.len()];
    let mut start = 0;
    for part in 0..PARTS {
        let tensors = &mut shards[part % shard_names.len()];
        let n = rows / PARTS + usize::from(part < rows % PARTS);
        let mut packed = Vec::new();
        for row in start..start + n {
            for group in 0..width / 8 {
                let mut word = 0u32;
                for lane in 0..8 {
                    let k = code(row, group * 8 + lane);
                    // q = k + 1, scale = 1, bias = -1.
                    word |= (k as u32 + 1) << (lane * 4);
                    raw.push([0x00, 0x38, 0x40, 0x44][k]);
                }
                packed.extend(word.to_le_bytes());
            }
        }
        let base = format!("{TABLE}.{part}");
        config["quantization"][&base] = json!({"mode":"affine", "bits":4, "group_size":8});
        let shape = vec![n, width / 8];
        tensors.insert(
            format!("{base}.weight"),
            (Dtype::U32, shape.clone(), packed),
        );
        for (suffix, bits) in [("scales", 0x3f80u16), ("biases", 0xbf80)] {
            tensors.insert(
                format!("{base}.{suffix}"),
                (
                    Dtype::BF16,
                    shape.clone(),
                    bits.to_le_bytes().repeat(n * width / 8),
                ),
            );
        }
        start += n;
    }
    fs::write(
        dir.join("ngram")
            .join(meta["file"].as_str().ok_or("table")?),
        raw,
    )?;
    let index = read_json(&dir.join("model.safetensors.index.json"))?;
    let files: BTreeSet<_> = index["weight_map"]
        .as_object()
        .ok_or("index")?
        .values()
        .filter_map(Value::as_str)
        .collect();
    for file in files {
        let bytes = fs::read(dir.join(file))?;
        for (name, tensor) in SafeTensors::deserialize(&bytes)?.iter() {
            let mut shape = tensor.shape().to_vec();
            if name.ends_with("conv1d.weight") {
                shape.swap(1, 2);
            }
            shards[0].insert(
                name.to_string(),
                (tensor.dtype(), shape, tensor.data().to_vec()),
            );
        }
    }
    let mut index = serde_json::Map::new();
    for (file, tensors) in shard_names.iter().zip(shards) {
        save(&dst.join(file), &tensors)?;
        index.extend(tensors.into_keys().map(|name| (name, json!(file))));
    }
    write_json(
        &dst.join("model.safetensors.index.json"),
        &json!({"weight_map":index}),
    )?;
    write_json(&dst.join("config.json"), &config)?;
    Ok((old, mlx))
}

#[test]
fn sharded_mlx_matches_rows_logits_and_autoregressive_tokens() -> TestResult<()> {
    let (old, mlx) = fixture()?;
    let baseline = Qwen4ExpCheckpoint::open(old.path())?;
    let candidate = Qwen4ExpCheckpoint::open(mlx.path())?;
    let rows = baseline.ngram.rows as usize;
    let ids = (0..rows as u64).rev().chain([0, 7, 0]).collect::<Vec<_>>();
    let expect: Vec<_> = ids
        .iter()
        .flat_map(|&id| (0..16).map(move |col| code(id as usize, col) as f32 * 0.0625))
        .collect();
    assert_eq!(baseline.ngram_rows(&ids)?, expect);
    let actual = candidate.ngram_rows(&ids)?;
    assert_eq!(actual, expect);
    // MLX 0.31.2 CPU, affine u4/BF16 dequantize, then weight_scale applied.
    use sha2::{Digest, Sha256};
    let mut sha = Sha256::new();
    for value in &actual {
        sha.update(value.to_le_bytes());
    }
    assert_eq!(
        sha.finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        "dd1999b14c6f783ccc8342a2c53844ed72e2c26c8baff28caf4578fdaa428371"
    );
    assert!(candidate.ngram_rows(&[rows as u64]).is_err());
    let a = Qwen4ExpReference::new(baseline);
    let b = Qwen4ExpReference::new(candidate);
    let prompt = [7, 5, 23];
    assert_eq!(
        a.forward_logits(&prompt)?.data(),
        b.forward_logits(&prompt)?.data()
    );
    assert_eq!(a.greedy_ids(&prompt, 4)?, b.greedy_ids(&prompt, 4)?);
    Ok(())
}

#[test]
fn prefetch_ranges_cover_exactly_the_ngram_table() -> TestResult<()> {
    let (old, mlx) = fixture()?;
    let baseline = Qwen4ExpCheckpoint::open(old.path())?;
    let table = baseline.ngram_file_ranges()?;
    assert_eq!(table.len(), 1);
    assert_eq!((table[0].1, table[0].2), (0, table[0].0.metadata()?.len()));
    let candidate = Qwen4ExpCheckpoint::open(mlx.path())?;
    let ranges = candidate.ngram_file_ranges()?;
    assert_eq!(ranges.len(), PARTS * 3);
    let expected: u64 = candidate
        .index
        .iter()
        .filter(|(name, _)| name.contains(".ngram_embedding.shards."))
        .map(|(_, (_, e))| (e.data_offsets[1] - e.data_offsets[0]) as u64)
        .sum();
    assert_eq!(ranges.iter().map(|(_, a, b)| b - a).sum::<u64>(), expected);
    // Each range holds exactly the bytes the loader reads for that tensor.
    let names = candidate
        .ngram_fragment_bases()
        .flat_map(|base| ["weight", "scales", "biases"].map(|s| format!("{base}.{s}")));
    for ((file, start, end), name) in ranges.iter().zip(names) {
        let mut bytes = vec![0_u8; (end - start) as usize];
        crate::safetensor::pread_exact(file, &mut bytes, *start)?;
        assert_eq!(bytes, candidate.read(&name, 0, bytes.len())?, "{name}");
    }
    let prefetch = candidate.prefetch_ngrams().ok_or("prefetch not started")?;
    assert_eq!(prefetch.join(), expected);
    assert_eq!(
        candidate.ngram_rows(&[0, 7])?,
        baseline.ngram_rows(&[0, 7])?
    );
    Ok(())
}

#[test]
fn missing_fragment_and_mismatched_quantization_are_rejected() -> TestResult<()> {
    let (_old, mlx) = fixture()?;
    let path = mlx.path().join("config.json");
    let config = read_json(&path)?;
    let mut broken = config.clone();
    broken["text_config"]["split_ngram_parts"] = json!(PARTS + 1);
    write_json(&path, &broken)?;
    assert!(Qwen4ExpCheckpoint::open(mlx.path())
        .err()
        .ok_or("fragment accepted")?
        .to_string()
        .contains("n-gram fragment missing"));
    let mut broken = config;
    broken["quantization"][format!("{TABLE}.0")]["group_size"] = json!(16);
    write_json(&path, &broken)?;
    assert!(Qwen4ExpCheckpoint::open(mlx.path())
        .err()
        .ok_or("group accepted")?
        .to_string()
        .contains("scales"));
    Ok(())
}

#[test]
fn mixed_precision_projections_use_their_own_bits_and_groups() -> TestResult<()> {
    let (_old, mlx) = fixture()?;
    let dir = mlx.path();
    let file = "model.safetensors";
    let bytes = fs::read(dir.join(file))?;
    let mut tensors: Tensors = SafeTensors::deserialize(&bytes)?
        .iter()
        .map(|(name, t)| {
            (
                name.to_owned(),
                (t.dtype(), t.shape().to_vec(), t.data().to_vec()),
            )
        })
        .collect();
    let mut cfg = read_json(&dir.join("config.json"))?;
    let gate = "language_model.model.layers.1.attn_hyper_connection.block_inject_weight";
    let head = Qwen4ExpCheckpoint::lm_head();
    for (name, bits, group, rows, cols, packed) in [
        (gate, 8, 128, 2, 128, vec![1u8, 3, 5, 7]),
        (head, 6, 64, 128, 64, vec![0xef, 0xcd, 0xab]),
    ] {
        cfg["quantization"][name] = json!({"mode":"affine","bits":bits,"group_size":group});
        tensors.insert(
            format!("{name}.weight"),
            (
                Dtype::U32,
                vec![rows, cols * bits / 32],
                packed.repeat(rows * cols / 4),
            ),
        );
        for (suffix, value) in [("scales", 0x3f00u16), ("biases", 0xbf80)] {
            let groups = cols / group;
            tensors.insert(
                format!("{name}.{suffix}"),
                (
                    Dtype::BF16,
                    vec![rows, groups],
                    value.to_le_bytes().repeat(rows * groups),
                ),
            );
        }
    }
    let index = tensors
        .keys()
        .map(|n| (n.clone(), json!(file)))
        .collect::<serde_json::Map<_, _>>();
    save(&dir.join(file), &tensors)?;
    write_json(
        &dir.join("model.safetensors.index.json"),
        &json!({"weight_map":index}),
    )?;
    write_json(&dir.join("config.json"), &cfg)?;
    let ckpt = Qwen4ExpCheckpoint::open(dir)?;
    assert_eq!(
        ckpt.floats(&format!("{gate}.weight"))?,
        [-0.5, 0.5, 1.5, 2.5].repeat(64)
    );
    let expected = [22.5, 26.5, 29.0, 20.0].repeat(16);
    assert_eq!(ckpt.affine_rows(head, None, 127..128)?.data(), expected);
    let gpu_source = ckpt.quantized(head, None)?.dequantize()?;
    assert_eq!(gpu_source.last_row()?, expected);
    Ok(())
}
