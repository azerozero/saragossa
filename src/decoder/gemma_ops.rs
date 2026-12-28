//! Frozen replay of the long MLX prompts, including their first forced tokens.
//! Numerical qualification remains in golden::kld, with its own gates.
use super::*;
use crate::golden::external::{json, TestResult};
use crate::metal_backend::ops::shadow::{self, gemma};
use crate::runtime_flags as flags;

#[derive(serde::Deserialize)]
struct Prompt {
    chunks: Vec<Vec<usize>>,
    scored: usize,
}

fn replay_prompt(length: usize) -> TestResult<Vec<usize>> {
    let mut meta: Prompt = json(&format!("kld/gemma4_long_{length}_meta"))?;
    assert_eq!(meta.scored, 128);
    assert_eq!(meta.chunks.len(), 1);
    let chunk = meta.chunks.pop().ok_or("missing long prompt")?;
    assert_eq!(chunk.len(), length + meta.scored);
    Ok(chunk)
}

#[test]
fn gemma_replay_lengths_include_the_envelope() -> TestResult {
    for length in [1024, 2048, 4100] {
        assert_eq!(replay_prompt(length)?.len() - 128, length);
    }
    Ok(())
}

fn state(cache: &CausalDecoderCache) -> Result<()> {
    for (index, layer) in cache.layers.iter().enumerate() {
        let kv = layer
            .full
            .as_ref()
            .ok_or_else(|| InferError::Metal("missing Gemma KV".into()))?;
        assert_eq!(kv.len(), cache.position);
        let (keys, values) = kv.read_rows(0, kv.len())?;
        for (name, data) in [("k", keys), ("v", values)] {
            assert_eq!(data.len(), kv.len() * kv.kv_dim());
            assert!(data.iter().all(|v| v.is_finite()));
            gemma::digest(&format!("{} layer {index} {name}", cache.position), &data);
        }
    }
    Ok(())
}

fn logits(model: &CausalDecoder, raw: &Tensor, position: usize) -> Result<()> {
    assert!(raw.data().iter().all(|v| v.is_finite()));
    let capped = model.finalize_logits(raw)?;
    gemma::digest(&format!("{position} raw"), raw.data());
    gemma::digest(&format!("{position} capped"), capped.data());
    eprintln!(
        "ops8-bit {position} argmax {}",
        crate::argmax(capped.data())?
    );
    Ok(())
}

#[test]
#[ignore = "local Gemma 4 checkpoint and Metal, run under the GPU lock"]
fn gemma_replay_real() -> TestResult {
    gemma::policy()?;
    let length: usize = flags::env_var_exact("OPS8_LENGTH")
        .ok_or("missing replay length")?
        .parse()?;
    let chunk = replay_prompt(length)?;
    let (prompt, forced) = chunk.split_at(length);
    let resident = match flags::env_var_exact("OPS8_PREFILL").as_deref() {
        Some("resident") => true,
        Some("per_op") => false,
        _ => return Err("select resident or per_op for the Gemma witness".into()),
    };
    let dir = flags::env_var("SARAGOSSA_GEMMA4_DIR").ok_or("missing Gemma 4 checkpoint")?;
    let assets = crate::ModelAssets::load_local(dir)?;
    let ex = crate::MetalExecutor::new()?;
    let model = crate::load_causal_decoder_for_metal(&assets, &ex)?.with_metal_executor(ex)?;
    assert!(model.config.is_gemma4 && model.config.parallel_moe);
    assert_eq!(model.config.final_logit_softcapping, Some(30.0));
    assert_eq!(model.layers.len(), 30);
    gemma::digest("prompt", prompt);
    crate::MetalExecutor::take_long_d512_dispatches_for_test();
    let prefill = shadow::capture_routes(|| {
        gemma::dispatches(|| {
            if resident {
                model
                    .prefill_cache_state_metal_resident_for_test(prompt)?
                    .ok_or_else(|| InferError::Config("Gemma resident prefill refused".into()))
            } else {
                let (cache, _, state) = model.prefill_cache_state_batched_per_op(prompt)?;
                Ok((cache, state))
            }
        })
    })?;
    let long = crate::MetalExecutor::take_long_d512_dispatches_for_test();
    assert_eq!(
        long,
        vec![(length, 512); if resident && length > 2048 { 5 } else { 0 }]
    );
    let ((mut cache, hidden), paths) = prefill.output;
    assert_eq!(cache.position, length);
    let ops = flags::GemmaOps::resolve();
    if resident {
        for (site, enabled) in [
            ("gemma_owned", ops.linear),
            ("gemma_resident", ops.linear),
            ("gemma_norm", ops.norm),
            ("gemma_value", ops.norm),
            ("gemma_rotary", ops.norm),
            ("gemma_causal", ops.window),
            ("gemma_window", ops.window && length > 1024),
        ] {
            assert_eq!(prefill.visited.contains(site), enabled, "prefill {site}");
        }
    } else {
        assert!(!prefill.visited.contains("gemma_rotary"));
        assert!(!prefill.visited.contains("gemma_window"));
        assert_eq!(
            prefill.visited.contains("gemma_owned") || prefill.visited.contains("gemma_standalone"),
            ops.linear,
            "per-op projections"
        );
    }
    eprintln!("ops8-path prefill {:?}", prefill.visited);
    eprintln!(
        "ops8-bit resident={resident} length={length} d512={}",
        long.len()
    );
    gemma::digest("prefill dispatches", paths.join("\n").as_bytes());
    gemma::digest("prefill hidden", hidden.data());
    assert_eq!(prefill.words.len(), 2 * model.layers.len());
    for (name, words) in prefill.words {
        gemma::digest(&format!("prefill {name}"), &words);
    }
    let raw = model
        .lm_head
        .forward_with_runtime(&hidden, model.forward_runtime())?;
    logits(&model, &raw, length)?;
    assert!(model.setup_resident_full_decode(&mut cache, 4, 1, false)?);
    state(&cache)?;
    let decode = shadow::capture_routes(|| {
        gemma::dispatches(|| {
            for &token in &forced[..2] {
                let raw = model.resident_reference_step(&mut cache, token)?;
                logits(&model, &Tensor::row(raw)?, cache.position)?;
            }
            let next = model.decode_token_resident(&mut cache, forced[2])?;
            eprintln!("ops8-bit next {next}");
            Ok(())
        })
    })?;
    assert_eq!(cache.position, length + 3);
    state(&cache)?;
    assert_eq!(decode.words.len(), 6 * model.layers.len());
    for (name, words) in decode.words {
        gemma::digest(&format!("decode {name}"), &words);
    }
    gemma::digest("decode dispatches", decode.output.1.join("\n").as_bytes());
    for (site, enabled) in [
        ("gemma_resident", ops.linear),
        ("gemma_norm", ops.norm),
        ("gemma_value", ops.norm),
        ("gemma_decode_window", ops.window),
    ] {
        assert_eq!(decode.visited.contains(site), enabled, "decode {site}");
    }
    eprintln!("ops8-path decode {:?}", decode.visited);
    Ok(())
}
