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
            let (k, v) = kv.read_rows(0, kv.len())?;
            digest(&format!("{name} k"), &k);
            digest(&format!("{name} v"), &v);
        } else {
            return Err(InferError::Metal(format!("missing resident state {name}")));
        }
    }
    assert!(scans > 0);
    Ok(())
}

#[test]
#[ignore = "requires a local hybrid Qwen target and Metal"]
fn qwen_resident_witness_real() -> Result<()> {
    let dir = std::env::var_os("SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL")
        .ok_or_else(|| InferError::Config("missing Qwen target".into()))?;
    let assets = crate::ModelAssets::load_local(std::path::Path::new(&dir))?;
    let mut model = crate::load_causal_decoder(&assets)?.with_metal_runtime()?;
    let mtp = std::env::var("OPS7_MTP").as_deref() == Ok("1");
    if mtp {
        model = model.with_mtp_weights(&assets.mtp)?;
        assert!(model.mtp.is_some());
    }
    let prompt: Vec<_> = (0..33).map(|i| 7 + i * 31).collect();
    let trace = shadow::capture_routes(|| -> Result<()> {
        let (mut cache, hidden) = model.resident_reference_start(&prompt, 32, false)?;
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
        let options = GenerationOptions {
            seed: 7,
            ..Default::default()
        };
        model.clear_prefix_cache();
        let ar = model.generate_greedy_cached_with_options(&prompt, 12, &options)?;
        digest("greedy", &ar);
        if mtp {
            for depth in [1, 2] {
                model.clear_prefix_cache();
                let result = crate::runtime_flags::with_mtp_fixed_depth_override(|| {
                    model.generate_greedy_mtp_batched_with_options(&prompt, 12, &options, depth)
                })?;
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
