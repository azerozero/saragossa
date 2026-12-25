//! A small HF BF16 trunk with one indexed MTP layer. No external weights.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use safetensors::{serialize_to_file, tensor::TensorView, Dtype, SafeTensors};
use serde_json::{json, Value};

use super::{convert_hf, options, tensor_bytes};
use crate::devtools::convert::{plan_hf, read_json, sha256_bytes};
use crate::quantization::bf16_bits;
use crate::qwen4_exp::Qwen4ExpReference;
use crate::qwen_loader::{qwen4_exp::Qwen4ExpCheckpoint, read_shard_header};

type TestResult = Result<(), Box<dyn std::error::Error>>;
const FILE: &str = "model.safetensors";
const TABLE: &str = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding";

#[test]
fn tiktoken_requires_config_and_pins_both_files_on_resume() -> TestResult {
    let src = tempfile::tempdir()?;
    let src = src.path();
    write_qwen4(src)?;
    let dst = src.join("out");
    let opts = options(src, &dst);
    fs::remove_file(src.join("tokenizer_config.json"))?;
    fs::write(src.join("tokenizer.json"), "compatibility only")?;
    let error = convert_hf(&opts).expect_err("missing tokenizer config");
    assert!(error.to_string().contains("tokenizer_config.json"));
    assert!(!dst.exists());

    fs::write(src.join("tokenizer_config.json"), "{}")?;
    fs::write(src.join("encoding_qwen4.py"), "unused")?;
    fs::write(src.join("processor_config.json"), "{}")?;
    fs::write(src.join("LICENSE"), "license\n")?;
    fs::write(src.join("generation_config.json"), "{\"top_k\":5}\n")?;
    convert_hf(&opts)?;
    let manifest = read_json(&dst.join("convert_manifest.json"))?;
    let identity = &manifest["identity"]["tokenizer"];
    assert_eq!(identity["file"], "tiktoken.model");
    for name in ["LICENSE", "generation_config.json"] {
        let data = fs::read(src.join(name))?;
        assert_eq!(fs::read(dst.join(name))?, data);
        assert!(manifest["files"]
            .as_array()
            .ok_or("files")?
            .iter()
            .any(|f| f["name"] == name && f["sha256"] == sha256_bytes(&data)));
    }
    for (name, field) in [
        ("tiktoken.model", "sha256"),
        ("tokenizer_config.json", "config_sha256"),
    ] {
        let data = fs::read(src.join(name))?;
        assert_eq!(fs::read(dst.join(name))?, data);
        assert_eq!(identity[field], sha256_bytes(&data));
        fs::write(src.join(name), "changed")?;
        assert!(convert_hf(&opts)
            .expect_err("changed tokenizer")
            .to_string()
            .contains("identity"));
        fs::write(src.join(name), data)?;
    }
    for name in [
        "tokenizer.json",
        "encoding_qwen4.py",
        "processor_config.json",
    ] {
        assert!(!dst.join(name).exists());
    }
    assert_eq!(convert_hf(&opts)?.units_resumed, [FILE]);
    let path = dst.join(".convert/journal.json");
    let mut journal = read_json(&path)?;
    journal["identity"]
        .as_object_mut()
        .ok_or("identity")?
        .remove("tokenizer");
    fs::write(&path, journal.to_string())?;
    assert!(convert_hf(&opts)
        .expect_err("legacy JSON identity")
        .to_string()
        .contains("identity"));
    Ok(())
}

fn bf16(shape: &[usize], value: f32) -> (Dtype, Vec<usize>, Vec<u8>) {
    (
        Dtype::BF16,
        shape.to_vec(),
        bf16_bits(value)
            .to_le_bytes()
            .repeat(shape.iter().product()),
    )
}

fn write_qwen4(src: &Path) -> TestResult {
    // Reuse the miniature trunk's norms and genuine hash buffers. Expand the
    // n-gram width to 64 and replace its individual FP8 experts with fused BF16.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4exp_mini/source");
    let mut config = read_json(&fixture.join("config.json"))?;
    config["model_type"] = json!("qwen4_moe");
    config["text_config"]["model_type"] = json!("qwen4_moe_text");
    config["text_config"]["ple_embed_dim"] = json!(256);
    config["text_config"]["mtp_num_hidden_layers"] = json!(1);
    config["vision_config"] = json!({});
    fs::write(src.join("config.json"), config.to_string())?;
    fs::write(src.join("tiktoken.model"), "YQ== 0\n")?;
    fs::write(src.join("tokenizer_config.json"), "{}")?;
    let bytes = fs::read(fixture.join("model-00001-of-00001.safetensors"))?;
    let mut tensors = BTreeMap::new();
    for (name, t) in SafeTensors::deserialize(&bytes)?.iter() {
        if name.contains(".mlp.experts.") || name.ends_with(".weight_scale") {
            continue;
        }
        let tensor = if name.contains(".ngram_embedding.shard_") {
            bf16(
                &[t.shape()[0], 64],
                if name.ends_with("_0.weight") {
                    0.25
                } else {
                    0.5
                },
            )
        } else if name.ends_with(".ple.key_proj.weight") || name.ends_with(".ple.value_proj.weight")
        {
            bf16(&[t.shape()[0], 256], 0.125)
        } else {
            (t.dtype(), t.shape().to_vec(), t.data().to_vec())
        };
        if let Some(tail) = name.strip_prefix("model.language_model.layers.2.") {
            tensors.insert(format!("mtp.layers.0.{tail}"), tensor.clone());
        } else if let Some(tail) = name.strip_prefix("model.language_model.hyper_connection_mixer.")
        {
            tensors.insert(format!("mtp.hyper_connection_mixer.{tail}"), tensor.clone());
        }
        tensors.insert(name.to_string(), tensor);
    }
    for layer in [
        "model.language_model.layers.0",
        "model.language_model.layers.1",
        "model.language_model.layers.2",
        "mtp.layers.0",
    ] {
        tensors.insert(
            format!("{layer}.mlp.experts.gate_up_proj"),
            bf16(&[4, 128, 64], 0.25),
        );
        tensors.insert(
            format!("{layer}.mlp.experts.down_proj"),
            bf16(&[4, 64, 64], 0.5),
        );
    }
    for (name, shape) in [
        ("mtp.fc_embedding", vec![64, 64]),
        ("mtp.fc_hidden", vec![64, 64]),
        ("mtp.pre_fc_norm_embedding", vec![64]),
        ("mtp.pre_fc_norm_hidden", vec![128]),
        ("model.visual.patch_embed.proj", vec![64, 64]),
    ] {
        tensors.insert(format!("{name}.weight"), bf16(&shape, 0.25));
    }
    let views = tensors
        .iter()
        .map(|(name, (dtype, shape, data))| {
            TensorView::new(*dtype, shape.clone(), data).map(|view| (name, view))
        })
        .collect::<Result<Vec<_>, _>>()?;
    serialize_to_file(views, None, &src.join(FILE))?;
    Ok(())
}

#[test]
fn convert_verify_ignores_dev_layer_limit() -> TestResult {
    let src = tempfile::tempdir()?;
    let dst = src.path().join("out");
    write_qwen4(src.path())?;
    let mut opts = options(src.path(), &dst);
    opts.verify = true;
    // Only the third layer has QSA, so an ordinary two-layer open must fail.
    crate::runtime_flags::with_dev_layer_limit("2", || -> TestResult {
        convert_hf(&opts)?;
        let full = Qwen4ExpCheckpoint::open_full(&dst)?;
        assert_eq!(full.config.layer_kinds.len(), 3);
        assert!(matches!(
            Qwen4ExpCheckpoint::open(&dst),
            Err(crate::InferError::Config(message)) if message.contains("QSA")
        ));
        Ok(())
    })
}

#[test]
fn plan_matches_u4_checkpoint_and_flash_next_opens_it() -> TestResult {
    let src = tempfile::tempdir()?;
    let dst = src.path().join("out");
    write_qwen4(src.path())?;
    let mut opts = options(src.path(), &dst);
    opts.verify = true;
    let plan = serde_json::to_value(plan_hf(&opts)?)?;
    assert!(!dst.exists());
    assert_eq!(plan["fit"], "LeastSquares");
    assert_eq!(plan["excluded_vision"], 1);
    assert_eq!(plan["affine_by_role"]["expert_stacks"], 12);
    assert!(plan["affine_by_role"]
        .get("router_and_shared_gate")
        .is_none());
    assert_eq!(
        plan["non_affine"]["BF16 MoE routing"]
            .as_array()
            .ok_or("routers")?
            .len(),
        8
    );
    assert_eq!(
        plan["non_affine"]["BF16 QSA indexer"]
            .as_array()
            .ok_or("indexers")?
            .len(),
        2
    );
    assert_eq!(plan["affine_by_role"]["ngram"], 2);
    let report = convert_hf(&opts)?;
    assert_eq!(report.units_written, [FILE]);
    assert!(serde_json::to_value(&report)?.get("skipped_bf16").is_none());
    assert_eq!(plan["shard_bytes"], fs::metadata(dst.join(FILE))?.len());
    let config = read_json(&dst.join("config.json"))?;
    let manifest = read_json(&dst.join("convert_manifest.json"))?;
    assert_eq!(manifest["identity"]["recipe"], "qwen4-moe-bf16-routing-v1");
    assert_eq!(manifest["identity"]["recipe"], plan["recipe"]);
    assert_eq!(manifest["identity"]["keep_bf16"], json!([]));
    let quant = &config["quantization"];
    assert_eq!(quant, &plan["quantization"]);
    assert_eq!(quant["bits"], 4);
    assert_eq!(quant["group_size"], 64);
    assert_eq!(quant["mode"], "affine");
    assert_eq!(quant.as_object().ok_or("quantization")?.len(), 3 + 8 + 2);
    assert_eq!(config["quantization_config"], config["quantization"]);
    assert_eq!(config["language_model_only"], true);
    assert!(config.get("vision_config").is_none());
    let header = read_shard_header(&dst.join(FILE))?;
    let mut matrices = 0;
    for (name, entry) in &header.tensors {
        assert!(!name.contains("visual") && !name.starts_with("model."));
        if name.ends_with(".weight") && entry.shape.len() >= 2 && !name.ends_with(".conv1d.weight")
        {
            let base = name.trim_end_matches(".weight");
            if base.ends_with(".mlp.gate")
                || base.ends_with(".mlp.shared_expert_gate")
                || base.ends_with(".indexer.index_qk_proj")
            {
                assert_eq!(entry.dtype, Dtype::BF16, "{name}");
                assert_eq!(quant[base], false, "{base}");
                assert!(!header.tensors.contains_key(&format!("{base}.scales")));
            } else {
                assert_eq!(entry.dtype, Dtype::U32, "{name}");
                matrices += 1;
            }
        }
    }
    assert_eq!(plan["affine_matrices"], json!({"4": matrices}));
    assert_eq!(plan["output_by_dtype"]["U32"], matrices);
    assert_eq!(plan["output_by_dtype"]["I64"], 3);
    assert_eq!(
        plan["output_by_dtype"]["BF16"],
        header.tensors.len() - matrices - 3
    );
    assert_eq!(
        header.tensors["language_model.model.layers.1.ple.conv1d.weight"].shape,
        [128, 4, 1]
    );
    assert_eq!(
        header.tensors["mtp.layers.0.mlp.switch_mlp.up_proj.weight"].shape,
        [4, 64, 8]
    );
    assert_eq!(
        header.tensors[&format!("{TABLE}.shards.1.scales")].shape,
        [84, 1]
    );
    assert_eq!(
        tensor_bytes(&dst, FILE, &format!("{TABLE}.weight_scale")),
        (Dtype::BF16, vec![1], vec![0x80, 0x3f])
    );
    let checkpoint = Qwen4ExpCheckpoint::open(&dst)?;
    assert_eq!(checkpoint.config.mtp_layers, 1);
    assert_eq!(
        checkpoint.ngram_rows(&[83, 84])?,
        [vec![0.25; 64], vec![0.5; 64]].concat()
    );
    assert_eq!(
        checkpoint.floats("mtp.layers.0.mlp.gate.weight")?.len(),
        4 * 64
    );
    let logits = Qwen4ExpReference::new(checkpoint).forward_logits(&[1, 2])?;
    assert!(logits.data().iter().all(|v| v.is_finite()));
    assert_eq!(convert_hf(&opts)?.units_resumed, [FILE]);
    let path = dst.join(".convert/journal.json");
    let mut journal = read_json(&path)?;
    journal["identity"]
        .as_object_mut()
        .ok_or("identity")?
        .remove("recipe");
    fs::write(&path, journal.to_string())?;
    assert!(convert_hf(&opts)
        .expect_err("old Qwen4 recipe")
        .to_string()
        .contains("identity"));
    Ok(())
}

#[test]
fn keep_bf16_and_u8_overrides_use_mlx_names() -> TestResult {
    let src = tempfile::tempdir()?;
    let dst = src.path().join("out");
    write_qwen4(src.path())?;
    let mut opts = options(src.path(), &dst);
    opts.bits = 8;
    opts.keep_bf16 = vec![
        "model.language_model.layers.0.mlp.gate".into(),
        "layers.0.linear_attn.in_proj_a".into(),
    ];
    opts.bits_for = vec![(
        "model.language_model.layers.1.linear_attn.in_proj_b".into(),
        4,
    )];
    opts.keep_8bit.push("self_attn".into());
    opts.verify = true;
    let plan = serde_json::to_value(plan_hf(&opts)?)?;
    let report = serde_json::to_value(convert_hf(&opts)?)?;
    assert_eq!(report["skipped_bf16"], plan["skipped_bf16"]);
    let config = read_json(&dst.join("config.json"))?;
    let quant = &config["quantization"];
    assert_eq!(config["quantization_config"], *quant);
    assert_eq!(quant["bits"], 8);
    assert!(!quant
        .as_object()
        .ok_or("quantization")?
        .keys()
        .any(|k| k.starts_with("model.")));
    let header = read_shard_header(&dst.join(FILE))?;
    for base in [
        "language_model.model.layers.0.mlp.gate",
        "language_model.model.layers.0.linear_attn.in_proj_a",
        "mtp.layers.0.mlp.shared_expert_gate",
    ] {
        assert_eq!(quant[base], false);
        assert_eq!(header.tensors[&format!("{base}.weight")].dtype, Dtype::BF16);
    }
    let base = "language_model.model.layers.1.linear_attn.in_proj_b";
    assert_eq!(quant[base], json!({"bits":4,"group_size":64}));
    assert_eq!(header.tensors[&format!("{base}.weight")].shape, [4, 8]);
    assert_eq!(
        header.tensors["language_model.model.layers.0.linear_attn.in_proj_b.weight"].shape,
        [4, 16]
    );
    assert_eq!(
        header.tensors["mtp.layers.0.mlp.switch_mlp.up_proj.weight"].shape,
        [4, 64, 16]
    );
    let manifest = read_json(&dst.join("convert_manifest.json"))?;
    assert_eq!(manifest["identity"]["keep_bf16"], json!(opts.keep_bf16));
    assert_eq!(manifest["skipped_bf16"], plan["skipped_bf16"]);
    assert!(manifest["identity"].get("skipped_bf16").is_none());
    Ok(())
}

#[test]
fn plan_applies_broad_widths_across_shards_and_reports_bf16_skips() -> TestResult {
    let src = tempfile::tempdir()?;
    let src = src.path();
    let dst = src.join("out");
    write_qwen4(src)?;
    // The first shard has only protected projections and non-quantizable norms.
    let bytes = fs::read(src.join(FILE))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let mut weight_map = BTreeMap::new();
    for (file, indexer) in [("indexers.safetensors", true), (FILE, false)] {
        let views: Vec<_> = tensors
            .iter()
            .filter(|(name, _)| name.contains(".indexer.") == indexer)
            .collect();
        for (name, _) in &views {
            weight_map.insert(*name, file);
        }
        serialize_to_file(views, None, &src.join(file))?;
    }
    fs::write(
        src.join("model.safetensors.index.json"),
        json!({"weight_map": weight_map}).to_string(),
    )?;

    let mut mixed = options(src, &dst);
    mixed.bits_for = vec![("self_attn".into(), 5), ("mlp".into(), 5)];
    let mut keep = options(src, &dst);
    keep.keep_8bit = vec!["self_attn".into(), "mlp".into()];
    for (opts, bits, attn, mlp) in [
        (mixed, 5, "--bits-for self_attn=5", "--bits-for mlp=5"),
        (keep, 8, "--keep-8bit self_attn", "--keep-8bit mlp"),
    ] {
        let plan = serde_json::to_value(plan_hf(&opts)?)?;
        let quant = &plan["quantization"];
        let skipped = &plan["skipped_bf16"];
        assert_eq!(
            skipped[attn],
            json!([
                "model.language_model.layers.2.self_attn.indexer.index_qk_proj.weight",
                "mtp.layers.0.self_attn.indexer.index_qk_proj.weight"
            ])
        );
        assert_eq!(skipped[mlp].as_array().ok_or("routers")?.len(), 8);
        for (role, count) in [("BF16 QSA indexer", 2), ("BF16 MoE routing", 8)] {
            assert_eq!(
                plan["non_affine"][role].as_array().ok_or(role)?.len(),
                count
            );
        }
        for layer in ["language_model.model.layers.2", "mtp.layers.0"] {
            for name in [
                "self_attn.indexer.index_qk_proj",
                "mlp.gate",
                "mlp.shared_expert_gate",
            ] {
                assert_eq!(quant[format!("{layer}.{name}")], false);
            }
            for name in ["self_attn.k_proj", "mlp.shared_expert.up_proj"] {
                assert_eq!(quant[format!("{layer}.{name}")]["bits"], bits);
            }
            if bits == 8 {
                assert_eq!(quant[format!("{layer}.mlp.switch_mlp.up_proj")]["bits"], 8);
            }
        }
    }
    assert!(!dst.exists());
    Ok(())
}

#[test]
fn plan_omits_explicit_bf16_keeps_from_recipe_skips() -> TestResult {
    let src = tempfile::tempdir()?;
    let dst = src.path().join("out");
    write_qwen4(src.path())?;
    let mut opts = options(src.path(), &dst);
    opts.bits_for.push(("self_attn".into(), 5));
    opts.keep_8bit.push("mlp".into());
    opts.keep_bf16 = vec![
        "mtp.layers.0.self_attn.indexer".into(),
        "mlp.gate".into(),
        "shared_expert_gate".into(),
    ];
    let plan = serde_json::to_value(plan_hf(&opts)?)?;
    assert_eq!(
        plan["skipped_bf16"],
        json!({"--bits-for self_attn=5": [
            "model.language_model.layers.2.self_attn.indexer.index_qk_proj.weight"
        ]})
    );
    opts.keep_bf16.push("indexer".into());
    let plan = serde_json::to_value(plan_hf(&opts)?)?;
    assert!(plan.get("skipped_bf16").is_none());
    assert!(!dst.exists());
    Ok(())
}

#[test]
fn plan_checks_overlapping_width_patterns_independently() -> TestResult {
    let src = tempfile::tempdir()?;
    let dst = src.path().join("out");
    write_qwen4(src.path())?;
    let mut opts = options(src.path(), &dst);
    opts.bits_for = vec![("layers.2".into(), 8), ("mtp".into(), 6)];
    opts.keep_8bit = vec!["self_attn".into(), "unmatched".into()];
    let plan = serde_json::to_value(plan_hf(&opts)?)?;
    let quant = &plan["quantization"];
    assert_eq!(
        quant["language_model.model.layers.2.self_attn.q_proj"]["bits"],
        8
    );
    assert_eq!(quant["mtp.layers.0.self_attn.q_proj"]["bits"], 6);
    let skipped = plan["skipped_bf16"].as_object().ok_or("skipped")?;
    assert_eq!(skipped.len(), 3);
    for (option, count) in [
        ("--bits-for layers.2=8", 3),
        ("--bits-for mtp=6", 3),
        ("--keep-8bit self_attn", 2),
    ] {
        assert_eq!(skipped[option].as_array().ok_or("names")?.len(), count);
    }
    for pattern in ["index_qk_proj", "mlp.gate", "self_attn.indexer"] {
        let mut exact = opts.clone();
        exact.bits_for.push((pattern.into(), 5));
        let error = plan_hf(&exact).expect_err("protected only").to_string();
        assert!(
            error.contains(&format!("--bits-for {pattern}=5")),
            "{error}"
        );
        let mut exact = opts.clone();
        exact.keep_8bit.push(pattern.into());
        let error = plan_hf(&exact).expect_err("protected only").to_string();
        assert!(error.contains(&format!("--keep-8bit {pattern}")), "{error}");
    }
    assert!(!dst.exists());
    Ok(())
}

#[test]
fn plan_rejects_width_overrides_for_builtin_bf16_weights() -> TestResult {
    let src = tempfile::tempdir()?;
    let dst = src.path().join("out");
    write_qwen4(src.path())?;
    for layer in ["model.language_model.layers.2", "mtp.layers.0"] {
        for projection in [
            "mlp.gate",
            "mlp.shared_expert_gate",
            "self_attn.indexer.index_qk_proj",
        ] {
            let pattern = format!("{layer}.{projection}");
            let name = format!("{pattern}.weight");
            let mut bits = options(src.path(), &dst);
            let mut keep = bits.clone();
            bits.bits_for.push((pattern.clone(), 4));
            keep.keep_8bit.push(pattern);
            for (flag, opts) in [("--bits-for", bits), ("--keep-8bit", keep)] {
                let error = plan_hf(&opts)
                    .expect_err("built-in BF16 weight")
                    .to_string();
                assert!(
                    error.contains(flag) && error.contains(&name) && error.contains("BF16"),
                    "{error}"
                );
            }
        }
    }
    let mut opts = options(src.path(), &dst);
    opts.keep_bf16.push("indexer".into());
    opts.keep_8bit.push("self_attn.k_proj".into());
    opts.bits_for.push(("self_attn.v_proj".into(), 8));
    let plan = serde_json::to_value(plan_hf(&opts)?)?;
    assert!(plan.get("skipped_bf16").is_none());
    for projection in ["k_proj", "v_proj"] {
        let base = format!("language_model.model.layers.2.self_attn.{projection}");
        assert_eq!(plan["quantization"][base]["bits"], 8);
    }
    assert!(!dst.exists());
    Ok(())
}

#[test]
fn plan_rejects_an_unloadable_qwen4_layout_before_writing() -> TestResult {
    let src = tempfile::tempdir()?;
    let dst = src.path().join("out");
    write_qwen4(src.path())?;
    let mut opts = options(src.path(), &dst);
    opts.keep_bf16 = vec!["mtp.fc_embedding".into()];
    assert!(plan_hf(&opts)
        .expect_err("dense MTP projection")
        .to_string()
        .contains("mtp.fc_embedding"));
    opts.keep_bf16.clear();
    let path = src.path().join("config.json");
    let mut config: Value = read_json(&path)?;
    config["text_config"]["split_ngram_parts"] = json!(3);
    fs::write(path, config.to_string())?;
    assert!(convert_hf(&opts)
        .expect_err("missing n-gram fragment")
        .to_string()
        .contains("fragment missing"));
    assert!(!dst.exists());
    Ok(())
}
