//! Forced Qwen replay. Run once per checkpoint, profile and math policy in
//! a fresh process. Only active cache rows participate in the witness.

use super::*;
use crate::metal_backend::ops::shadow;
use sha2::{Digest, Sha256};

fn digest<T: bytemuck::Pod>(name: &str, values: &[T]) {
    assert!(!values.is_empty(), "{name}");
    eprintln!(
        "ops7-bit {name} {} {:02x?}",
        values.len(),
        Sha256::digest(bytemuck::cast_slice(values))
    );
}

fn state(cache: &CausalDecoderCache) -> Result<()> {
    let mut scans = 0;
    for (i, layer) in cache.layers.iter().enumerate() {
        let name = format!("{} layer {i}", cache.position);
        if let Some(linear) = layer.linear.metal_state() {
            digest(&format!("{name} conv+ssm"), &linear.state_bits()?);
            scans += 1;
        } else if let Some(kv) = &layer.full {
            assert_eq!(kv.len(), cache.position);
            let (k, v) = kv.read_rows(0, kv.len())?;
            digest(&format!("{name} k"), &k);
            digest(&format!("{name} v"), &v);
        } else if cache.resident.is_none() && layer.kv_dim.is_some() {
            assert_eq!(layer.len(), cache.position);
            assert_eq!(layer.keys.len(), layer.values.len());
            digest(&format!("{name} k"), &layer.keys.to_vec());
            digest(&format!("{name} v"), &layer.values.to_vec());
        } else {
            return Err(InferError::Metal(format!("missing resident state {name}")));
        }
    }
    assert!(scans > 0);
    Ok(())
}

/// Exercise the ordinary exact prefill entry. The strict KL entry requires
/// a resident arena and returns an unnormalized hidden state instead.
#[test]
#[ignore = "requires a local hybrid Qwen target and Metal"]
fn qwen_per_op_witness_real() -> Result<()> {
    shadow::qwen_witness_policy()?;
    assert!(!crate::runtime_flags::prefill_resident_enabled());
    assert!(!crate::runtime_flags::mtp_prefill_resident_enabled());
    assert!(!crate::runtime_flags::prefill_batched_enabled());
    let dir = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL")
        .ok_or_else(|| InferError::Config("missing Qwen target".into()))?;
    let assets = crate::ModelAssets::load_local(std::path::Path::new(&dir))?;
    let model = crate::load_causal_decoder(&assets)?.with_metal_runtime()?;
    let prompt: Vec<_> = (0..33).map(|i| 7 + i * 31).collect();
    // Capture only prefill. The head and continuation must not satisfy its route checks.
    let trace = shadow::capture_routes(|| model.prefill_cache_state_reused(&prompt))?;
    eprintln!("ops7-path {:?}", trace.visited);
    let ops = crate::runtime_flags::QwenOps::resolve();
    for (enabled, route) in [(ops.linear, "qwen_owned"), (ops.scan, "qwen_scan")] {
        assert_eq!(trace.visited.contains(route), enabled, "prefill {route}");
    }
    if ops == Default::default() {
        assert!(!trace.visited.iter().any(|name| name.starts_with("qwen_")));
    }
    let (mut cache, mut hidden, reused) = trace.output;
    assert_eq!(reused, 0);
    assert!(cache.resident.is_none());
    for (offset, name) in ["initial logits", "continuation"].into_iter().enumerate() {
        if offset != 0 {
            hidden = model.next_final_state_cached(&mut cache, 42)?;
        }
        assert_eq!(cache.position, prompt.len() + offset);
        state(&cache)?;
        digest("per-op state", hidden.data());
        let logits = model
            .lm_head
            .forward_with_runtime(&hidden, model.forward_runtime())?;
        assert!(logits.data().iter().all(|v| v.is_finite()));
        digest(name, logits.data());
    }
    Ok(())
}

/// After accepting k rows, the next call consumes a new forced token.
/// Qwen's journal starts at the first accepted position, so k=0 must
/// decline before changing any cursor.
fn rollback_matrix(model: &CausalDecoder, cache: &mut CausalDecoderCache) -> Result<()> {
    for rows in 2..=8 {
        for keep in 1..rows {
            let base = cache.position;
            let ids: Vec<_> = (0..rows).map(|i| 11 + i * 19).collect();
            let output = model
                .next_final_states_resident_verify(
                    cache,
                    &ids,
                    ResidentVerifyHead::Logits,
                    true,
                    None,
                    None,
                )?
                .ok_or_else(|| InferError::Metal("missing row verifier".into()))?;
            assert_eq!(cache.position, base + rows);
            let logits = output
                .logits
                .as_ref()
                .ok_or_else(|| InferError::Metal("missing verifier logits".into()))?;
            assert!(logits.data().iter().all(|v| v.is_finite()));
            digest(&format!("rollback {rows} {keep} logits"), logits.data());
            digest("row states", output.states.data());
            state(cache)?;
            let captures = output
                .captures
                .as_ref()
                .ok_or_else(|| InferError::Metal("missing row captures".into()))?;
            assert!(model
                .restore_mtp_resident_progress(cache, captures, 0)
                .is_err());
            assert_eq!(cache.position, base + rows);
            model.restore_mtp_resident_progress(cache, captures, keep)?;
            assert_eq!(cache.position, base + keep);
            state(cache)?;
            digest(
                "restored continuation",
                &model.resident_reference_step(cache, 42)?,
            );
            state(cache)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a local hybrid Qwen target and Metal"]
fn qwen_resident_witness_real() -> Result<()> {
    shadow::qwen_witness_policy()?;
    let dir = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL")
        .ok_or_else(|| InferError::Config("missing Qwen target".into()))?;
    let assets = crate::ModelAssets::load_local(std::path::Path::new(&dir))?;
    let mut model = crate::load_causal_decoder(&assets)?.with_metal_runtime()?;
    let mtp = crate::runtime_flags::env_var_exact("OPS7_MTP").as_deref() == Some("1");
    if mtp {
        model = model.with_mtp_weights(&assets.mtp)?;
        assert!(model.mtp.is_some());
    }
    let rows = crate::runtime_flags::env_var_exact("OPS7_PROMPT")
        .map_or(Ok(33), |s| s.parse::<usize>())
        .map_err(|e| InferError::Config(e.to_string()))?;
    assert!(shadow::qwen_witness_rows().contains(&rows));
    let prompt: Vec<_> = (0..rows).map(|i| 7 + i * 31).collect();
    let trace = shadow::capture_routes(|| -> Result<()> {
        let blocking = crate::runtime_flags::env_var_exact("OPS7_ROLLBACK").as_deref() == Some("1");
        let (mut cache, hidden) =
            model.resident_reference_start(&prompt, if blocking { 160 } else { 32 }, false)?;
        assert!(model.resident_layer_batch_supported(
            cache
                .resident
                .as_ref()
                .ok_or_else(|| InferError::Metal("missing Qwen arena".into()))?
        ));
        digest("prefill", hidden.data());
        digest(
            "initial logits",
            &model.resident_reference_initial_logits(&cache, &hidden)?,
        );
        state(&cache)?;
        for token in [31, 256, 257] {
            let logits = model.resident_reference_step(&mut cache, token)?;
            assert!(logits.iter().all(|x| x.is_finite()));
            digest("forced logits", &logits);
            state(&cache)?;
        }
        let verify = model
            .next_final_states_resident_verify(
                &mut cache,
                &[8, 9],
                ResidentVerifyHead::Argmax,
                true,
                None,
                None,
            )?
            .ok_or_else(|| InferError::Metal("Qwen verifier declined".into()))?;
        digest("verify states", verify.states.data());
        digest(
            "verify tokens",
            verify
                .tokens
                .as_deref()
                .ok_or_else(|| InferError::Metal("missing argmax".into()))?,
        );
        state(&cache)?;
        let captures = verify
            .captures
            .as_ref()
            .ok_or_else(|| InferError::Metal("missing rollback".into()))?;
        model.restore_mtp_resident_progress(&mut cache, captures, 1)?;
        assert_eq!(cache.position, prompt.len() + 4);
        state(&cache)?;
        digest(
            "continuation",
            &model.resident_reference_step(&mut cache, 42)?,
        );
        state(&cache)?;
        if blocking {
            rollback_matrix(&model, &mut cache)?;
        }
        drop(cache);
        let options = GenerationOptions {
            seed: 7,
            ..Default::default()
        };
        model.clear_prefix_cache();
        let ar = model.generate_greedy_cached_with_options(&prompt, 12, &options)?;
        assert_eq!(ar.len(), 12);
        digest("greedy", &ar);
        if mtp {
            for depth in [1, 2] {
                model.clear_prefix_cache();
                let result = crate::runtime_flags::with_mtp_fixed_depth_override(|| {
                    model.generate_greedy_mtp_batched_with_options(&prompt, 12, &options, depth)
                })?;
                assert_eq!(result.tokens.len(), 12);
                assert!(result.stats.proposed > 0);
                digest("mtp tokens", &result.tokens);
                eprintln!(
                    "ops7-bit depth {depth} proposed {:?} accepted {:?} rejected {}",
                    result.stats.proposed_by_position,
                    result.stats.accepted_by_position,
                    result.stats.rejected
                );
            }
        }
        Ok(())
    })?;
    if model.config.num_experts.is_some() {
        assert!(!trace.words.is_empty(), "no routed experts observed");
    }
    for (name, words) in trace.words {
        digest(&name, &words);
    }
    eprintln!("ops7-path {:?}", trace.visited);
    Ok(())
}
