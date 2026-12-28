//! Real Gemma 4 qualification, without prefix cache or silent fallback.
use super::*;
use crate::argmax;

#[test]
fn gemma4_prefill_override_is_thread_local_and_restored() {
    let original = crate::runtime_flags::prefill_resident_gemma4_enabled();
    {
        let _outer = crate::runtime_flags::override_prefill_resident_gemma4_for_test(!original);
        let other = std::thread::spawn(crate::runtime_flags::prefill_resident_gemma4_enabled)
            .join()
            .expect("invariant: flag read does not panic");
        assert_eq!(other, original);
        {
            let _inner = crate::runtime_flags::override_prefill_resident_gemma4_for_test(original);
            assert_eq!(
                crate::runtime_flags::prefill_resident_gemma4_enabled(),
                original
            );
        }
        assert_eq!(
            crate::runtime_flags::prefill_resident_gemma4_enabled(),
            !original
        );
    }
    assert_eq!(
        crate::runtime_flags::prefill_resident_gemma4_enabled(),
        original
    );
}

fn small_gemma4_model() -> Result<CausalDecoder> {
    let mut weights = test_weights();
    for norm in [
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ] {
        weights.insert(
            format!("layers.0.{norm}.weight"),
            Tensor::from_vec(vec![2], vec![1.0; 2])?,
        );
    }
    for projection in ["gate_proj", "up_proj", "down_proj"] {
        weights.insert(format!("layers.0.mlp.{projection}.weight"), identity2()?);
    }
    CausalDecoder::from_tensors(
        weights,
        CausalDecoderConfig {
            is_gemma4: true,
            head_dim: Some(2),
            rope_dims: Some(2),
            rope_theta: Some(10_000.0),
            rope_style: RopeStyle::Halves,
            activation: crate::Activation::GeluTanh,
            ..CausalDecoderConfig::default()
        },
    )?
    .with_metal_runtime()
}

#[test]
fn gemma4_resident_prefill_token_limit_before_embedding() -> Result<()> {
    let model = small_gemma4_model()?;
    let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(true);
    // At the bound, the resident path reaches the embedding (ids deliberately invalid).
    // Beyond it, it refuses before any prompt-dependent allocation.
    let max_tokens = crate::runtime_flags::prefill_resident_gemma4_max_tokens();
    let mut invalid_prompt = vec![usize::MAX; max_tokens];
    assert!(model
        .prefill_cache_state_metal_resident_for_test(&invalid_prompt)
        .is_err());
    invalid_prompt.push(usize::MAX);
    assert!(model
        .prefill_cache_state_metal_resident_for_test(&invalid_prompt)?
        .is_none());
    // The ordinary dispatch does try the per-op path after the ineligibility.
    assert!(model
        .prefill_cache_state_batched_for_test(&invalid_prompt)
        .is_err());
    Ok(())
}

#[test]
fn gemma4_resident_prefill_propagates_execution_error() -> Result<()> {
    let mut model = small_gemma4_model()?;
    let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(true);
    assert!(model
        .prefill_cache_state_metal_resident_for_test(&[0, 1])?
        .is_some());
    // The spec becomes inconsistent with the embedding after loading:
    // the backend must return Dimension, never Ok(None) followed by a fallback.
    model.final_norm = Tensor::from_vec(vec![3], vec![1.0; 3])?;
    let result = model.prefill_cache_state_metal_resident_for_test(&[0, 1]);
    assert!(matches!(result, Err(InferError::Dimension(ref message))
        if message.contains("resident prefill input=")));
    // Also check the dispatch: it must propagate the same error instead
    // of trying the per-op path after the resident failure (including a d512 kernel).
    let result = model.prefill_cache_state_batched_for_test(&[0, 1]);
    assert!(matches!(result, Err(InferError::Dimension(ref message))
        if message.contains("resident prefill input=")));
    Ok(())
}

fn model_and_prompt(tokens: usize) -> Result<(CausalDecoder, Vec<usize>)> {
    let path = crate::runtime_flags::env_var("SARAGOSSA_GEMMA4_DIR").ok_or_else(|| {
        InferError::Config("SARAGOSSA_GEMMA4_DIR required for this oracle".into())
    })?;
    let assets = crate::ModelAssets::load_local(path)?;
    assert!(assets.config.is_gemma4());
    // Fixed corpus, truncated before the chat envelope: both sizes cross
    // the 1024/2048 boundaries and the sliding window during decode.
    let text = include_str!("../../tests/fixtures/goldens/kld/corpus.txt");
    let mut body = assets.encode_prompt(text)?;
    assert!(!body.is_empty());
    while body.len() < tokens {
        body.extend_from_within(..);
    }
    body.truncate(tokens);
    let text = assets.decode_tokens(&body, false)?;
    let chat = crate::render_gemma4_chat(
        &[crate::ChatTemplateMessage::new("user", text)],
        true,
        false,
    );
    let prompt = assets
        .encode_prompt(&chat)?
        .into_iter()
        .map(|id| id as usize)
        .collect();
    let executor = crate::MetalExecutor::new()?;
    let model =
        crate::load_causal_decoder_for_metal(&assets, &executor)?.with_metal_executor(executor)?;
    Ok((model, prompt))
}

/// Capture the next-token distribution through ordinary cold AR dispatch.
/// A successful load or a long d512 trace alone cannot witness sliding attention.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "local Gemma 4 26B-A4B long prefill, run under the GPU lock"]
fn gemma4_long_prefill_logits() -> crate::golden::external::TestResult {
    capture_long_logits(false)
}

/// Same final position as the resident witness. Per-op uses CPU f32
/// attention in all 30 layers, with the checkpoint's usual Metal GEMMs.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "local Gemma 4 per-op reference, run under the GPU lock"]
fn gemma4_long_prefill_reference_logits() -> crate::golden::external::TestResult {
    capture_long_logits(true)
}

#[cfg(feature = "devtools")]
fn capture_long_logits(reference: bool) -> crate::golden::external::TestResult {
    use std::io::Write;

    let dest = crate::runtime_flags::env_var_os_exact("SARAGOSSA_TEST_PREFILL_LOGITS")
        .ok_or("missing logits path")?;
    assert!(crate::runtime_flags::metal_flags::metal_fast_math_enabled());
    let (model, prompt) = model_and_prompt(3000 - 13)?;
    assert_eq!(prompt.len(), 3000, "including the chat envelope");
    let mut logits = Vec::new();
    crate::MetalExecutor::take_long_d512_dispatches_for_test();
    let paths = crate::metal_backend::capture_dispatch_paths(|| {
        let state = if reference {
            model.prefill_cache_state_batched_per_op(&prompt)?.2
        } else {
            let (_, state, reused) = model.prefill_cache_state_reused(&prompt)?;
            assert_eq!(reused, 0);
            state
        };
        logits = model.logits_from_final_state(&state)?.data().to_vec();
        Ok(())
    })?;
    let sliding: Vec<_> = paths
        .iter()
        .map(String::as_str)
        .filter(|s| s.starts_with("windowed_attention_prefill_long_f32 "))
        .collect();
    let global = crate::MetalExecutor::take_long_d512_dispatches_for_test();
    if reference {
        assert!(sliding.is_empty() && global.is_empty());
        eprintln!("prefill reference per-op cpu-f32-attention");
    } else {
        assert_eq!(
            sliding,
            ["windowed_attention_prefill_long_f32 M=3000 N=256 K=1024"; 25]
        );
        assert_eq!(global, [(3000, 512); 5]);
        eprintln!("prefill route {} calls={}", sliding[0], sliding.len());
        eprintln!("prefill route causal_attention_prefill_long_d512_f32 seq=3000 d=512 calls=5");
    }
    assert_eq!(logits.len(), 262_144);
    assert!(logits.iter().all(|x| x.is_finite()));
    let bytes: Vec<_> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::File::create_new(dest)?.write_all(&bytes)?;
    eprintln!(
        "prefill witness fast rows={} reused=0 sliding={} global={} ids={}",
        prompt.len(),
        sliding.len(),
        global.len(),
        crate::test_support::abba::prompt_hash(&prompt)
    );
    Ok(())
}

fn resident_tokens(
    model: &CausalDecoder,
    mut cache: CausalDecoderCache,
    state: &Tensor,
) -> Result<Vec<usize>> {
    let mut token = argmax(model.logits_from_final_state(state)?.data())?;
    let kv_bf16 = CausalDecoder::resident_kv_bf16(false, cache.position);
    assert!(model.setup_resident_full_decode(&mut cache, 200, 1, kv_bf16)?);
    let mut tokens = vec![token];
    for _ in 1..200 {
        token = model.decode_token_resident(&mut cache, token)?;
        tokens.push(token);
    }
    Ok(tokens)
}

fn prefill_comparison(tokens: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    let (model, prompt) = model_and_prompt(tokens)?;
    if tokens < 64 {
        assert!(prompt.len() < 64, "chat envelope included");
    }
    let (cache, state) = {
        let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(false);
        model.prefill_cache_state_batched_for_test(&prompt)?
    };
    let reference = resident_tokens(&model, cache, &state)?;
    let (cache, state) = {
        let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(true);
        model
            .prefill_cache_state_metal_resident_for_test(&prompt)?
            .ok_or_else(|| InferError::Config("oracle: resident prefill refused".into()))?
    };
    let actual = resident_tokens(&model, cache, &state)?;
    let first = reference.iter().zip(&actual).position(|(a, b)| a != b);
    eprintln!(
        "Gemma4 prefill prompt={} greedy=200 first_div={first:?}",
        prompt.len()
    );
    assert_eq!(reference.len(), 200);
    assert_eq!(actual.len(), 200);
    Ok((reference, actual))
}

// The two external oracles below prefill only 88-96 tokens
// (chunks of 216-224 minus 128 scored positions). They cover the short kernel,
// neither mid (>256) nor long d512 (>2048). The 1k/4k A/B runs stay greedy
// diagnostics without a quality threshold. The long oracle records the per-op path (attention
// CPU f32, GEMM per the flags) at ~4100 tokens and compares the resident path, with
// a trace of the long d512 dispatch and the same KL/p99/top-1 thresholds; it is not
// a long MLX reference.
// Strict identity is still required for decode alone and the historical short
// French prompt (32 generated tokens).
#[test]
#[ignore = "local 4bit reference oracle, run under the GPU lock"]
fn gemma4_prefill_reference_kld_per_op() -> crate::golden::external::TestResult {
    crate::golden::kld::compare_gemma4_prefill(false)
}

#[test]
#[ignore = "local 4bit reference oracle, run under the GPU lock"]
fn gemma4_prefill_reference_kld_resident() -> crate::golden::external::TestResult {
    crate::golden::kld::compare_gemma4_prefill(true)
}

#[test]
#[ignore = "known KL/top-1 failure at 4109, explicit bound and real weights, run under the GPU lock"]
fn gemma4_prefill_long_per_op_kld_resident() -> crate::golden::external::TestResult {
    let (model, prompt) = model_and_prompt(4096)?;
    crate::golden::kld::compare_gemma4_long_prefill(&model, &prompt)
}

// Total lengths, chat envelope included: do not move the mid/long
// threshold of 2048 by implicitly adding the 13 envelope tokens.
fn prefill_kld_at_length(total: usize) -> crate::golden::external::TestResult {
    let (model, prompt) = model_and_prompt(total - 13)?;
    assert_eq!(prompt.len(), total, "chat length of the oracle");
    crate::golden::kld::compare_gemma4_prefill_at_length(&model, &prompt)
}

#[test]
#[ignore = "known top-1 failure at 64 tokens, real weights, run under the GPU lock"]
fn gemma4_prefill_per_op_kld_resident_64() -> crate::golden::external::TestResult {
    prefill_kld_at_length(64)
}

#[test]
#[ignore = "known top-1 failure at 128 tokens, real weights, run under the GPU lock"]
fn gemma4_prefill_per_op_kld_resident_128() -> crate::golden::external::TestResult {
    prefill_kld_at_length(128)
}

#[test]
#[ignore = "256-token oracle on real weights, run under the GPU lock"]
fn gemma4_prefill_per_op_kld_resident_256() -> crate::golden::external::TestResult {
    prefill_kld_at_length(256)
}

#[test]
#[ignore = "512-token oracle on real weights, run under the GPU lock"]
fn gemma4_prefill_per_op_kld_resident_512() -> crate::golden::external::TestResult {
    prefill_kld_at_length(512)
}

#[test]
#[ignore = "1024-token oracle on real weights, run under the GPU lock"]
fn gemma4_prefill_per_op_kld_resident_1024() -> crate::golden::external::TestResult {
    prefill_kld_at_length(1024)
}

#[test]
#[ignore = "2048-token oracle on real weights, run under the GPU lock"]
fn gemma4_prefill_per_op_kld_resident_2048() -> crate::golden::external::TestResult {
    prefill_kld_at_length(2048)
}

#[test]
#[ignore = "3000-token oracle on real weights, explicit bound, run under the GPU lock"]
fn gemma4_prefill_per_op_kld_resident_3000() -> crate::golden::external::TestResult {
    prefill_kld_at_length(3000)
}

#[test]
#[ignore = "short q4a8-ls diagnostic diverges; quality required by the two KL tests"]
fn gemma4_prefill_ab_short() -> Result<()> {
    prefill_comparison(32).map(|_| ())
}

#[test]
#[ignore = "local-model A/B diagnostic; quality required by the two KL tests"]
fn gemma4_prefill_ab_1k() -> Result<()> {
    prefill_comparison(1024).map(|_| ())
}

#[test]
#[ignore = "local-model A/B diagnostic; quality required by the two KL tests"]
fn gemma4_prefill_ab_4k() -> Result<()> {
    prefill_comparison(4096).map(|_| ())
}

#[test]
#[ignore = "local-model oracle, run under the GPU lock"]
fn gemma4_decode_identity_200() -> Result<()> {
    let (model, prompt) = model_and_prompt(1024)?;
    let (mut cache, state) = {
        let _flag = crate::runtime_flags::override_prefill_resident_gemma4_for_test(false);
        model.prefill_cache_state_batched_for_test(&prompt)?
    };
    let actual = resident_tokens(&model, cache.clone(), &state)?;
    let mut token = argmax(model.logits_from_final_state(&state)?.data())?;
    let mut reference = vec![token];
    for _ in 1..200 {
        token = argmax(model.next_logits_cached(&mut cache, token)?.data())?;
        reference.push(token);
    }
    let first = reference.iter().zip(&actual).position(|(a, b)| a != b);
    eprintln!("Gemma4 decode greedy=200 first_div={first:?}");
    assert_eq!(
        actual, reference,
        "resident/per-op decode: first divergence {first:?}"
    );
    Ok(())
}
