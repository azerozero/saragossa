//! Interruption oracles: no throughput measurement, explicit GPU run.
use super::*;

#[test]
#[ignore = "needs a real model and the GPU lock"]
fn thermal_rejection_drains_pipeline_and_next_request_matches() -> Result<()> {
    let model_dir = mtp_verifier_model_dir()
        .ok_or_else(|| InferError::Config("thermal oracle model missing".into()))?;
    crate::runtime_flags::set_power_share(40);
    let assets = crate::ModelAssets::load_local(&model_dir)?;
    let executor = crate::MetalExecutor::new()?;
    let model =
        crate::load_causal_decoder_for_metal(&assets, &executor)?.with_metal_executor(executor)?;
    let prompt = mtp_verifier_prompt_ids(&assets, "Count from one to twenty in French.")?;
    let options = mtp_verifier_options(Vec::new());
    let reference = model.generate_greedy_cached_with_options(&prompt, 12, &options)?;
    assert_eq!(reference.len(), 12, "empty oracle or shortened generation");

    // Rejection during prefill: no complete output may be published.
    let failed = crate::thermal_guard::reject_after_for_test(0, || {
        model.generate_greedy_cached_with_options(&prompt, 12, &options)
    });
    assert!(
        matches!(failed, Err(InferError::Config(ref message)) if message.contains("GPU submission paused"))
    );
    assert_eq!(
        model.generate_greedy_cached_with_options(&prompt, 12, &options)?,
        reference
    );

    // Prepare a separate cache, then reject the second pipeline commit.
    // The first in-flight buffer must be drained before the cache is dropped.
    let mut cache = model.prefill_cache_state(&prompt)?.0;
    let kv_bf16 = CausalDecoder::resident_kv_bf16(false, prompt.len());
    assert!(model.setup_resident_full_decode(&mut cache, 16, 0, kv_bf16)?);
    let mut sampler = DeterministicSampler::new(options.seed);
    let failed = crate::thermal_guard::reject_after_for_test(1, || {
        model.decode_tokens_resident_pipelined(&mut cache, reference[0], 12, &options, &mut sampler)
    });
    assert!(
        matches!(failed, Err(InferError::Config(ref message)) if message.contains("GPU submission paused"))
    );
    drop(cache);
    assert_eq!(
        model.generate_greedy_cached_with_options(&prompt, 12, &options)?,
        reference
    );
    eprintln!(
        "thermal_oracle prefill_rejected=1 pipeline_rejected=1 next_request_equal=1 gpu_share=40"
    );
    Ok(())
}

#[test]
#[ignore = "needs Metal and the GPU lock"]
fn shared_bf16_prefix_survives_rejected_pipeline() -> Result<()> {
    use crate::metal_backend::InPlaceClaim;

    crate::runtime_flags::set_power_share(20);
    let config = CausalDecoderConfig {
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: Some(256),
        rope_theta: Some(10_000_000.0),
        ..CausalDecoderConfig::default()
    };
    let model = CausalDecoder::from_tensors(resident_bf16_qwen_weights(97, 64, false)?, config)?
        .with_metal_runtime()?;
    let tokens: Vec<_> = (0..128).map(|i| (i * 31 + 7) % 97).collect();
    let options = mtp_verifier_options(Vec::new());
    let prefill = || {
        crate::metal_backend::with_prefill_kv_layout_override(64, 0, || {
            with_prefill_kv_reserve(16, || model.prefill_prompt_state_uncached(&tokens))
        })
    };
    let generate = |state| {
        model.generate_greedy_timed_from_prompt_state_with_options(
            state,
            std::time::Duration::ZERO,
            12,
            &options,
        )
    };
    let cold = generate(prefill()?)?.tokens;
    assert_eq!(cold.len(), 12);

    let saved = prefill()?;
    let views = saved.kv_bf16_prefixes_for_test();
    assert_eq!(views.len(), 1, "one shared BF16 attention layer expected");
    let [key, value] = &views[0];
    let published = (key.as_slice().to_vec(), value.as_slice().to_vec());
    let mut request = saved.clone();
    assert!(model.setup_resident_full_decode(&mut request.cache, 12, 0, true)?);
    assert!(
        InPlaceClaim::try_after([key, value]).is_none(),
        "decode must hold the reservation"
    );
    let mut sampler = DeterministicSampler::new(options.seed);
    let failed = crate::thermal_guard::reject_after_for_test(1, || {
        model.decode_tokens_resident_pipelined(
            &mut request.cache,
            cold[0],
            12,
            &options,
            &mut sampler,
        )
    });
    assert!(
        matches!(failed, Err(InferError::Config(ref message)) if message.contains("GPU submission paused"))
    );
    drop(request);

    assert!(
        InPlaceClaim::try_after([key, value]).is_some(),
        "reservation still held"
    );
    assert_eq!(key.as_slice(), published.0);
    assert_eq!(value.as_slice(), published.1);
    assert_eq!(saved.position(), tokens.len());
    assert_eq!(saved.kv_rows_for_test(), [(0, tokens.len())]);
    assert_eq!(generate(saved)?.tokens, cold);
    eprintln!(
        "thermal_shared_prefix rows=128 rejected_after=1 kv_equal=1 reserve_returned=1 ids_equal=12"
    );
    Ok(())
}
