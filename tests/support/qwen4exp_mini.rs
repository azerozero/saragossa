//! Synthetic Flash-Next trunk shared by the CPU and resident oracles.

use crate::devtools::convert::{convert_qwen4exp, ConvertOptions};
use safetensors::tensor::TensorView;
use safetensors::{serialize, SafeTensors};
use std::{fs, path::Path};

pub(crate) fn resident_fixture(
    dst: &Path,
    tie_head: bool,
    layers: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    resident_fixture_with_head(dst, tie_head, layers, false)
}

pub(crate) fn resident_fixture_with_head(
    dst: &Path,
    tie_head: bool,
    layers: usize,
    mtp: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    assert!(matches!(layers, 3 | 4));
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4exp_mini/source");
    let src = tempfile::tempdir()?;
    for file in ["tokenizer.json", "tokenizer_config.json", "LICENSE"] {
        fs::copy(fixture.join(file), src.path().join(file))?;
    }
    // The mini model uses d16. Tile its synthetic tensors to the resident
    // DeltaNet and indexer geometry, keeping the three layers and PLE intact.
    let mut config: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.join("config.json"))?)?;
    for field in [
        "linear_key_head_dim",
        "linear_value_head_dim",
        "indexer_head_dim",
    ] {
        assert_eq!(config["text_config"][field], 16);
        config["text_config"][field] = 128.into();
    }
    // The mini model's only QSA is last. Append an independent copy of the
    // first DeltaNet so a strict prefix still includes QSA and the original PLE.
    if layers == 4 {
        let text = &mut config["text_config"];
        text["num_hidden_layers"] = layers.into();
        text["layer_types"]
            .as_array_mut()
            .ok_or("missing layer_types")?
            .push("linear_attention".into());
    }
    if mtp {
        config["text_config"]["mtp_num_hidden_layers"] = 1.into();
    }
    fs::write(src.path().join("config.json"), serde_json::to_vec(&config)?)?;
    let shard = "model-00001-of-00001.safetensors";
    let bytes = fs::read(fixture.join(shard))?;
    let mut tensors = Vec::new();
    for (name, tensor) in SafeTensors::deserialize(&bytes)?.iter() {
        let mut shape = tensor.shape().to_vec();
        let data = if tie_head && name == "lm_head.weight" {
            // Tied rows make argmax choose token zero. The trunk still has
            // distinct embeddings and nonzero recurrent, KV and PLE state.
            tensor.data()[..tensor.data().len() / shape[0]].repeat(shape[0])
        } else if name.contains(".self_attn.indexer.")
            || name.ends_with("linear_attn.in_proj_qkv.weight")
            || name.ends_with("linear_attn.in_proj_z.weight")
            || name.ends_with("linear_attn.conv1d.weight")
            || name.ends_with("linear_attn.norm.weight")
            || name.ends_with("linear_attn.out_proj.weight")
        {
            let axis = usize::from(name.ends_with("linear_attn.out_proj.weight"));
            shape[axis] *= 8;
            tensor.data().repeat(8)
        } else {
            tensor.data().to_vec()
        };
        if layers == 4 && name.contains(".layers.0.") {
            tensors.push((
                name.replace(".layers.0.", ".layers.3."),
                tensor.dtype(),
                shape.clone(),
                data.clone(),
            ));
        }
        if mtp {
            // NOTE: Copy the expanded full-attention layer and final mixer
            // under independent keys so the real converter builds the sidecar.
            if let Some(key) = name
                .strip_prefix("model.language_model.layers.2.")
                .map(|tail| format!("mtp.layers.0.{tail}"))
                .or_else(|| {
                    name.strip_prefix("model.language_model.hyper_connection_mixer.")
                        .map(|tail| format!("mtp.hyper_connection_mixer.{tail}"))
                })
            {
                tensors.push((key, tensor.dtype(), shape.clone(), data.clone()));
            }
        }
        tensors.push((name.to_owned(), tensor.dtype(), shape, data));
    }
    if mtp {
        for (key, shape) in [
            ("fc_embedding", vec![64, 64]),
            ("fc_hidden", vec![64, 64]),
            ("pre_fc_norm_embedding", vec![64]),
            ("pre_fc_norm_hidden", vec![128]),
        ] {
            let data = (0..shape.iter().product::<usize>())
                .flat_map(|i| {
                    let bits = if shape.len() == 2 && i % 65 == 0 {
                        0x3f80_u16
                    } else {
                        0
                    };
                    bits.to_le_bytes()
                })
                .collect();
            tensors.push((
                format!("mtp.{key}.weight"),
                safetensors::Dtype::BF16,
                shape,
                data,
            ));
        }
    }
    let weight_map: serde_json::Map<String, serde_json::Value> = tensors
        .iter()
        .map(|(name, ..)| (name.clone(), shard.into()))
        .collect();
    fs::write(
        src.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({"weight_map": weight_map}))?,
    )?;
    let views = tensors
        .iter()
        .map(|(name, dtype, shape, data)| {
            TensorView::new(*dtype, shape.clone(), data).map(|view| (name, view))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    fs::write(src.path().join(shard), serialize(views, None)?)?;
    convert_qwen4exp(&ConvertOptions {
        src: src.path().to_path_buf(),
        dst: dst.to_path_buf(),
        source_revision: "synthetic".into(),
        source_repo: None,
        converter_commit: None,
        only: None,
        verify: false,
        plan_only: false,
    })?;
    Ok(())
}
