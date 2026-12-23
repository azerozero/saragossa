//! Small resident trunk with a predictable greedy continuation.

use super::{runtime_flags, DiagResult, FlashNextSession, Qwen4ExpCheckpoint, SpecOptions};
use crate::decode_resident::flash_next::speculative::{generate_ar, generate_speculative};
use crate::devtools::convert::{convert_qwen4exp, ConvertOptions};
use safetensors::tensor::TensorView;
use safetensors::{serialize, SafeTensors};
use std::{fs, path::Path};

fn resident_fixture(dst: &Path) -> DiagResult {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4exp_mini/source");
    let src = tempfile::tempdir()?;
    for file in [
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "LICENSE",
    ] {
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
    fs::write(src.path().join("config.json"), serde_json::to_vec(&config)?)?;
    let shard = "model-00001-of-00001.safetensors";
    let bytes = fs::read(fixture.join(shard))?;
    let mut tensors = Vec::new();
    for (name, tensor) in SafeTensors::deserialize(&bytes)?.iter() {
        let mut shape = tensor.shape().to_vec();
        let data = if name == "lm_head.weight" {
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
        tensors.push((name.to_owned(), tensor.dtype(), shape, data));
    }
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

#[test]
#[ignore = "Metal suffix verification and rollback on synthetic weights"]
fn qwen4_suffix_matches_ar() -> DiagResult {
    let dst = tempfile::tempdir()?;
    resident_fixture(dst.path())?;
    // Pending zero completes [1, 2, 3, 0]. Accept two zeros, then reject 9.
    let prompt = [1, 2, 3, 0, 0, 0, 9, 10, 1, 2, 3];
    let count = 7;
    let capacity = prompt.len() + count - 1;
    let mut session =
        FlashNextSession::open(Qwen4ExpCheckpoint::open(dst.path())?, capacity, None)?;
    assert_eq!(session.mtp_rows(), None);
    let ar = generate_ar(&mut session, &prompt, count, &[])?;
    assert_eq!(ar.tokens, vec![0; count]);
    let state = session.state_digest()?;
    let options = SpecOptions {
        suffix: Some(runtime_flags::DEFAULT_SUFFIX_PARAMS),
        ..Default::default()
    };
    let run = runtime_flags::with_qwen4_prefill_fast(false, || {
        generate_speculative(&mut session, &prompt, count, 0, &[], &options)
    })?;
    assert_eq!(run.tokens, ar.tokens);
    assert!(run.cycles[0].suffix);
    assert_eq!((run.cycles[0].depth, run.cycles[0].accepted), (4, 2));
    assert_eq!(session.position(), capacity);
    assert!(
        session.state_digest()? == state,
        "suffix trunk differs from AR"
    );
    Ok(())
}
