//! Tests for the flint loader and CPU oracle, on a synthetic model.

use super::*;
use safetensors::{serialize, View};
use std::borrow::Cow;

const HIDDEN: usize = 64;
const HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const KV_DIM: usize = HEAD_DIM;
const VOCAB: usize = 8;
const EXPERTS: usize = 4;
const INTER: usize = 64;

struct Fixture {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for Fixture {
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

/// Deterministic generator of packed bytes (no rand dependency).
struct Lcg(u64);

impl Lcg {
    fn byte(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u8
    }
}

fn bf16(shape: Vec<usize>, values: impl IntoIterator<Item = f32>) -> Fixture {
    Fixture {
        dtype: Dtype::BF16,
        shape,
        data: values
            .into_iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
    }
}

/// Adds an affine weight `[.., rows, HIDDEN]` packed as `U8` (or `U32`).
fn push_affine(
    out: &mut Vec<(String, Fixture)>,
    rng: &mut Lcg,
    name: &str,
    lead: &[usize],
    bits: usize,
    packed_u8: bool,
) {
    let row_bytes = HIDDEN * bits / 8;
    let rows = lead.iter().product::<usize>();
    let data = (0..rows * row_bytes)
        .map(|_| rng.byte())
        .collect::<Vec<_>>();
    let (dtype, last) = if packed_u8 {
        (Dtype::U8, row_bytes)
    } else {
        (Dtype::U32, row_bytes / 4)
    };
    let mut shape = lead.to_vec();
    shape.push(last);
    out.push((format!("{name}.weight"), Fixture { dtype, shape, data }));
    let levels = ((1_u32 << bits) - 1) as f32;
    let mut affine_shape = lead.to_vec();
    affine_shape.push(HIDDEN / 64);
    let groups = rows * (HIDDEN / 64);
    // Weights centered in [-0.3, 0.3] whatever `bits` is.
    out.push((
        format!("{name}.scales"),
        bf16(affine_shape.clone(), vec![0.6 / levels; groups]),
    ));
    out.push((
        format!("{name}.biases"),
        bf16(affine_shape, vec![-0.3; groups]),
    ));
}

fn flint_tensors(packed_u8: bool) -> Vec<(String, Fixture)> {
    let mut rng = Lcg(7);
    let mut out = Vec::new();
    push_affine(
        &mut out,
        &mut rng,
        "model.embed_tokens",
        &[VOCAB],
        8,
        packed_u8,
    );
    push_affine(&mut out, &mut rng, "lm_head", &[VOCAB], 4, packed_u8);
    out.push((
        "model.norm.weight".into(),
        bf16(vec![HIDDEN], vec![1.0; HIDDEN]),
    ));
    for layer in 0..3 {
        let p = format!("model.layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            out.push((
                format!("{p}.{norm}.weight"),
                bf16(vec![HIDDEN], vec![1.0; HIDDEN]),
            ));
        }
        for (proj, rows) in [
            ("q_proj", HEADS * HEAD_DIM),
            ("k_proj", KV_DIM),
            ("v_proj", KV_DIM),
        ] {
            push_affine(
                &mut out,
                &mut rng,
                &format!("{p}.self_attn.{proj}"),
                &[rows],
                4,
                packed_u8,
            );
        }
        push_affine(
            &mut out,
            &mut rng,
            &format!("{p}.self_attn.o_proj"),
            &[HIDDEN],
            4,
            packed_u8,
        );
        for norm in ["q_norm", "k_norm"] {
            out.push((
                format!("{p}.self_attn.{norm}.weight"),
                bf16(vec![HEAD_DIM], vec![1.0; HEAD_DIM]),
            ));
        }
        out.push((
            format!("{p}.self_attn.softmax_offset"),
            bf16(vec![HEADS], [0.5, -1.0]),
        ));
        if layer == 0 {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                push_affine(
                    &mut out,
                    &mut rng,
                    &format!("{p}.mlp.{proj}"),
                    &[INTER],
                    4,
                    packed_u8,
                );
            }
        } else {
            out.push((
                format!("{p}.mlp.gate.weight"),
                bf16(
                    vec![EXPERTS, HIDDEN],
                    (0..EXPERTS * HIDDEN).map(|i| ((i % 13) as f32 - 6.0) * 0.05),
                ),
            ));
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                push_affine(
                    &mut out,
                    &mut rng,
                    &format!("{p}.mlp.switch_mlp.{proj}"),
                    &[EXPERTS, INTER],
                    4,
                    packed_u8,
                );
                push_affine(
                    &mut out,
                    &mut rng,
                    &format!("{p}.mlp.shared_expert.{proj}"),
                    &[INTER],
                    4,
                    packed_u8,
                );
            }
        }
    }
    out
}

pub(crate) fn flint_config() -> ModelConfig {
    let raw = serde_json::json!({
        "model_type": "flint",
        "hidden_size": HIDDEN,
        "num_hidden_layers": 3,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "intermediate_size": INTER,
        "moe_intermediate_size": INTER,
        "shared_expert_intermediate_size": INTER,
        "num_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "mlp_only_layers": [0],
        "no_rope_layer_indices": [0],
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention"],
        "sliding_window": 2,
        "router_score_function": "sigmoid",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "vocab_size": VOCAB,
        "eos_token_id": [7],
        "tie_word_embeddings": false,
        "quantization": {"bits": 4, "group_size": 64},
    });
    serde_json::from_value::<crate::config::RawModelConfig>(raw)
        .expect("invariant: valid flint config JSON")
        .resolve()
        .expect("invariant: flint config resolved")
}

fn write_shard(tensors: Vec<(String, Fixture)>) -> tempfile::NamedTempFile {
    let tmp = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    let buffer = serialize(tensors, None).expect("invariant: safetensors serializable");
    std::fs::write(tmp.path(), buffer).expect("invariant: safetensors write");
    tmp
}

fn load(tensors: Vec<(String, Fixture)>) -> Result<CausalDecoder> {
    let tmp = write_shard(tensors);
    let shards = [tmp.path().to_path_buf()];
    let catalog = WeightCatalog::from_shards(&shards)?;
    let config = flint_config();
    verify_decoder_contract_from_shards(&config, &shards, &catalog)?;
    load_causal_decoder_from_shards(&config, &shards, &catalog)
}

#[test]
fn flint_config_decodes_per_layer_contract() {
    let config = flint_config();
    assert!(config.is_flint());
    assert!(config.is_mlp_only_layer(0) && !config.is_mlp_only_layer(1));
    assert_eq!(
        config.router_score().ok(),
        Some(crate::RouterScore::Sigmoid)
    );
    assert!(!config.shared_expert_gated());
    let decoder = crate::CausalDecoderConfig::from(&config);
    assert_eq!(decoder.no_rope_layers, vec![0]);
    assert!(decoder.metal_unsupported_reason().is_some());
}

#[test]
fn router_defaults_to_sigmoid_for_flint_only() {
    let mut config = flint_config();
    config.router_score_function = None;
    assert_eq!(
        config.router_score().ok(),
        Some(crate::RouterScore::Sigmoid)
    );
    config.model_type = "qwen3_moe".to_string();
    assert_eq!(
        config.router_score().ok(),
        Some(crate::RouterScore::Softmax)
    );
    config.router_score_function = Some("softplus".to_string());
    assert!(config.router_score().is_err());
}

/// Each teacher-forcing row equals the uncached forward of the prefix.
#[cfg(feature = "devtools")]
#[test]
fn synthetic_flint_teacher_forced_logits_match_prefix_forwards() {
    let model = load(flint_tensors(true)).expect("invariant: synthetic flint loadable");
    let prompt = [1, 2, 3, 4];
    let rows = model
        .teacher_forced_logits(&prompt)
        .expect("invariant: teacher forcing CPU");
    assert_eq!(rows.shape(), &[prompt.len(), VOCAB]);
    for end in 0..prompt.len() {
        let row = rows.row_slice(end).expect("invariant: row");
        let oracle = model
            .next_logits(&prompt[..=end])
            .expect("invariant: prefix forward");
        for (got, want) in row.iter().zip(oracle.data()) {
            assert!(
                (got - want).abs() < 1.0e-4,
                "position {end}: {got} != {want}"
            );
        }
    }
    let (kl, agreement) =
        crate::devtools::kl_eval::kl_and_agreement(&rows, &rows).expect("invariant: identity KL");
    assert_eq!((kl, agreement), (0.0, 1.0));
    assert!(model.teacher_forced_logits(&[]).is_err());
}

#[cfg(feature = "devtools")]
#[test]
fn flint_rejects_dev_layer_limit() {
    let result = crate::runtime_flags::with_dev_layer_limit("1", || load(flint_tensors(true)));
    assert!(matches!(result, Err(InferError::Config(message))
        if message.contains(crate::runtime_flags::DEV_LAYER_LIMIT) && message.contains("flint")));
}

#[test]
fn synthetic_flint_loads_and_generates_on_cpu() {
    let model = load(flint_tensors(true)).expect("invariant: synthetic flint loadable");
    let logits = model.next_logits(&[1, 2, 3]).expect("invariant: forward");
    assert_eq!(logits.shape(), &[1, VOCAB]);
    assert!(logits.data().iter().all(|value| value.is_finite()));
    // The cached path (prefill then decode, window 2 exceeded) must return
    // the same logits as the uncached forward.
    let mut cache = model.empty_cache();
    let mut cached = None;
    for token in [1, 2, 3] {
        cached = Some(
            model
                .next_logits_cached(&mut cache, token)
                .expect("invariant: cached decode"),
        );
    }
    let cached = cached.expect("invariant: three steps");
    for (a, b) in logits.data().iter().zip(cached.data()) {
        assert!((a - b).abs() < 1.0e-4, "cache {b} vs no cache {a}");
    }
    let generated = model
        .generate_greedy(&[1, 2, 3], 4)
        .expect("invariant: CPU greedy generation");
    assert_eq!(generated.len(), 4);
    assert!(generated.iter().all(|token| *token < VOCAB));
}

#[test]
fn u8_packing_matches_u32_packing() {
    let u8_model = load(flint_tensors(true)).expect("invariant: flint U8");
    let u32_model = load(flint_tensors(false)).expect("invariant: flint U32");
    let prompt = [4, 0, 5, 6];
    assert_eq!(
        u8_model
            .next_logits(&prompt)
            .expect("invariant: forward U8"),
        u32_model
            .next_logits(&prompt)
            .expect("invariant: forward U32")
    );
}

#[test]
fn flint_rejects_missing_sink_and_orphan_tensors() {
    let mut missing = flint_tensors(true);
    missing.retain(|(name, _)| name != "model.layers.1.self_attn.softmax_offset");
    let err = load(missing).expect_err("missing sink rejected");
    assert!(err.to_string().contains("softmax_offset"), "{err}");

    for orphan in [
        "model.layers.1.mlp.gate.expert_bias",
        "model.layers.1.mlp.shared_expert_gate.weight",
    ] {
        let mut tensors = flint_tensors(true);
        tensors.push((orphan.to_string(), bf16(vec![1], [0.0])));
        let err = load(tensors).expect_err("orphan tensor rejected");
        assert!(err.to_string().contains("not consumed"), "{err}");
    }

    let mut dense_moe = flint_tensors(true);
    dense_moe.retain(|(name, _)| !name.starts_with("model.layers.0.mlp."));
    assert!(load(dense_moe).is_err(), "mlp_only layer without dense MLP");

    // Dense bias loaded (optional spec) but never assembled on a MoE
    // layer: rejected after assembly, not ignored.
    let mut stray_bias = flint_tensors(true);
    stray_bias.push((
        "model.layers.1.mlp.gate_proj.bias".to_string(),
        bf16(vec![INTER], vec![0.0; INTER]),
    ));
    let err = load(stray_bias).expect_err("unassembled bias rejected");
    assert!(err.to_string().contains("not assembled"), "{err}");

    // Affine scales/biases of a dense weight: orphans.
    let mut dense_scales = flint_tensors(true);
    dense_scales.push((
        "model.layers.1.mlp.gate.scales".to_string(),
        bf16(vec![EXPERTS, 1], vec![1.0; EXPERTS]),
    ));
    let err = load(dense_scales).expect_err("scales of a dense weight rejected");
    assert!(err.to_string().contains("not consumed"), "{err}");
}

/// Full resident decode (sinks, NoPE, window exceeded, sigmoid MoE and
/// shared expert without gate) against the CPU oracle, on a common CPU prefill.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_resident_decode_matches_cpu_oracle() {
    let cpu = load(flint_tensors(true)).expect("invariant: synthetic flint");
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached for resident decode");
    assert!(gpu.supports_resident_full_decode(), "flint resident decode");

    let prompt = [1, 2, 3];
    let forced = [4, 0, 5, 6, 3, 2];
    let mut cache = cpu.empty_cache();
    let mut expected = Vec::new();
    for (step, token) in prompt.iter().chain(&forced).enumerate() {
        let logits = cpu
            .next_logits_cached(&mut cache, *token)
            .expect("invariant: CPU oracle");
        if step >= prompt.len() {
            expected.push(logits.data().to_vec());
        }
    }
    // f32 KV: only the accumulation order differs from the CPU (absolute gap).
    // bf16 KV: the 2^-9 relative rounding of K/V, propagated through three layers,
    // bounds the gap to 1% of the largest logit magnitude.
    for (kv_bf16, rel) in [(false, None), (true, Some(1.0e-2_f32))] {
        // qmv MoE prefill: the 1e-4 absolute gap does not tolerate the bf16 rounding
        // of the grouped coop, covered by `synthetic_flint_moe_coop_matches_qmv`.
        let rows = crate::metal_backend::with_flint_moe_coop_override(false, || {
            gpu.resident_forced_logits_for_test(&prompt, &forced, kv_bf16)
        })
        .expect("invariant: flint resident decode");
        for (step, (got, want)) in rows.iter().zip(&expected).enumerate() {
            let gap = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let scale = want.iter().fold(0.0_f32, |acc, value| acc.max(value.abs()));
            let eps = rel.map_or(1.0e-4, |rel| rel * scale);
            assert!(
                gap <= eps,
                "step {step} kv_bf16={kv_bf16}: gap {gap} > {eps}"
            );
        }
    }
    let steps_before = resident_decode_steps();
    assert_eq!(
        gpu.generate_greedy(&prompt, 8)
            .expect("invariant: greedy GPU"),
        cpu.generate_greedy(&prompt, 8)
            .expect("invariant: greedy CPU"),
        "resident greedy tokens != CPU"
    );
    assert!(
        resident_decode_steps() - steps_before >= 7,
        "GPU greedy went through the resident decode"
    );
}

/// Idle unload: the decoder is dropped (weights, arenas, KV)
/// then reloaded; the resident greedy output stays bit-identical.
#[cfg(gpu_metal)]
#[test]
#[ignore = "synthetic GPU: run by gpu-synthetic.yml"]
fn synthetic_flint_greedy_identical_after_unload_and_reload() {
    let load_gpu = || {
        load(flint_tensors(true))
            .expect("invariant: synthetic flint")
            .with_metal_runtime()
            .expect("invariant: Metal runtime attached")
    };
    let prompt = [1, 2, 3];
    let model = load_gpu();
    let before = model.generate_greedy(&prompt, 8).expect("greedy before");
    drop(model);
    let after = load_gpu()
        .generate_greedy(&prompt, 8)
        .expect("greedy after");
    assert_eq!(before, after, "greedy differs after reload");
}

/// Same synthetic oracle, with every runtime compilation without fast-math.
#[cfg(gpu_metal)]
#[test]
#[ignore = "synthetic GPU: run by gpu-synthetic.yml"]
fn synthetic_flint_resident_decode_without_fast_math_matches_cpu_oracle() {
    crate::metal_backend::with_metal_fast_math_override(false, || {
        assert!(!crate::metal_backend::compile_options(true).is_fast_math_enabled());
        synthetic_flint_resident_decode_matches_cpu_oracle();
    });
}

/// Flint light-batch: time-slicing (the duo step does not know flint), two
/// streams, each identical to the stream alone, and each step through the resident decode.
/// The 600-token stream goes well past the synthetic window of 2; it
/// fits in one resident prefill chunk (4096 by default).
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_lightbatch_matches_solo_on_resident_decode() {
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    let options = crate::GenerationOptions::default();
    let short = vec![1, 2, 3];
    let long = (0..600)
        .map(|index| (index * 5 + 1) % VOCAB)
        .collect::<Vec<_>>();
    let max_new = 8;
    let steps = resident_decode_steps();
    let batch = gpu
        .generate_greedy_lightbatch_with_options(&[short.clone(), long.clone()], max_new, &options)
        .expect("invariant: light-batch flint");
    assert_eq!(
        resident_decode_steps() - steps,
        batch
            .iter()
            .map(|output| output.timings.decode_tokens)
            .sum::<usize>(),
        "every light-batch step must go through the resident decode"
    );
    for (output, prompt) in batch.iter().zip([&short, &long]) {
        assert_eq!(output.tokens.len(), max_new);
        let solo = gpu
            .generate_greedy_timed_with_options(prompt, max_new, &options)
            .expect("invariant: solo flint")
            .tokens;
        assert_eq!(
            output.tokens,
            solo,
            "stream of {} tokens != solo",
            prompt.len()
        );
    }
}

/// The dense multi-stream step rejects flint (sinks, window, sigmoid MoE): the
/// profiled light-batch falls back to time-slicing, one step per stream and per
/// token, each stream identical to its solo run.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_lightbatch_multi_falls_back_to_time_slicing() {
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    let options = crate::GenerationOptions::default();
    let prompts = [vec![1, 2, 3], vec![3, 2], vec![4, 1, 2, 5]];
    let budgets = [5, 3, 6];
    let (outputs, profile) = gpu
        .generate_greedy_lightbatch_profiled(&prompts, &budgets, &options)
        .expect("invariant: profiled flint light-batch");
    assert_eq!(
        profile.multi_steps, 0,
        "flint does not go through the multi step"
    );
    assert!(profile.steps.iter().all(|(width, _)| *width == 1));
    assert_eq!(
        profile.steps.len(),
        outputs
            .iter()
            .map(|output| output.timings.decode_tokens)
            .sum::<usize>()
    );
    for ((output, prompt), budget) in outputs.iter().zip(&prompts).zip(budgets) {
        let solo = gpu
            .generate_greedy_timed_with_options(prompt, budget, &options)
            .expect("invariant: solo flint")
            .tokens;
        assert_eq!(output.tokens, solo);
    }
}

/// Metal resident prefill (sinks, NoPE, window 2 exceeded, dense MLP then sigmoid MoE
/// with shared expert without gate) against the CPU per-op prefill on
/// all positions, then greedy (Metal prefill + resident decode) against
/// the CPU.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_resident_prefill_matches_cpu_oracle() {
    let cpu = load(flint_tensors(true)).expect("invariant: synthetic flint");
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    let prompt = [1, 2, 3, 4, 0, 5, 6, 7, 3];
    let per_op = gpu
        .prefill_hidden_for_test(&prompt, None)
        .expect("invariant: flint per-op prefill")
        .expect("invariant: hidden per-op");
    // qmv MoE: exact f32 oracle; the grouped coop (bf16) has its own test.
    let resident = crate::metal_backend::with_flint_moe_coop_override(false, || {
        gpu.prefill_hidden_for_test(
            &prompt,
            Some(crate::runtime_flags::prefill_resident_chunk_tokens()),
        )
    })
    .expect("invariant: flint resident prefill")
    .expect("invariant: flint resident prefill expected");
    assert_eq!(per_op.shape(), resident.shape());
    let gap = per_op
        .data()
        .iter()
        .zip(resident.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    // Order-1 hidden: only the f32 accumulation order separates GPU and CPU.
    assert!(gap <= 1.0e-4, "resident hidden vs per-op: gap {gap}");
    assert_eq!(
        gpu.generate_greedy(&prompt, 6)
            .expect("invariant: greedy GPU"),
        cpu.generate_greedy(&prompt, 6)
            .expect("invariant: greedy CPU"),
        "greedy tokens (Metal prefill) != CPU"
    );
}

/// Grouped routed MoE (coop, tensor-core) against the per-pair qmv, on the
/// flint u4 gs64 resident prefill (sigmoid router, shared expert without
/// gate). The coop rounds the input activations and the intermediate
/// SwiGLU to bf16; the qmv keeps f32: the expected relative gap is on the order of
/// a few 2^-9 per MoE layer.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_moe_coop_matches_qmv() {
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    // Support detected outside the counter: the NA library (MPP) contains the
    // grouped coop pipelines; if it compiles, the coop must run.
    let supported = executor.na_library_available_for_test();
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let (qmv, qmv_trace) = traced_coop_prefill(&gpu, false);
    let (coop, coop_trace) = traced_coop_prefill(&gpu, true);
    // Flint kill-switch off: no eligible layer.
    assert_eq!(qmv_trace, (0, 0), "qmv: unexpected coop layers");
    if !supported {
        // u4 gs64 fixture: its two MoE layers stay eligible and
        // fall back to the qmv for lack of pipelines.
        assert_eq!(
            coop_trace,
            (0, 2),
            "qmv fallback expected without NA library"
        );
        eprintln!("skip: NA library unavailable (macOS < 26?)");
        return;
    }
    assert_eq!(coop_trace, (2, 0), "coop not run on the two MoE layers");
    let gap = max_gap(qmv.data(), coop.data());
    let scale = qmv.data().iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
    eprintln!("flint coop vs qmv: gap {gap} scale {scale}");
    // Measured: 0.038 for a scale of 16.7 (2.3e-3 relative).
    assert!(
        gap <= 1.0e-2 * scale,
        "coop vs qmv: gap {gap} scale {scale}"
    );
    let greedy = |coop| {
        crate::metal_backend::with_flint_moe_coop_override(coop, || {
            gpu.generate_greedy(&SYNTHETIC_COOP_PROMPT, 6)
                .expect("invariant: greedy GPU")
        })
    };
    assert_eq!(greedy(true), greedy(false), "greedy coop != qmv");
}

/// Tiled coop kernels against 16 × 32 on the flint synthetic resident
/// prefill (two MoE layers): hidden bit-identical, then identical
/// greedy. The counter proves the tiled variant serves both layers.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_moe_coop_tiled_matches_16x32() {
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    if !executor.na_library_available_for_test() {
        eprintln!("skip: NA library unavailable (macOS < 26?)");
        return;
    }
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let run = |tiled| {
        crate::metal_backend::with_flint_moe_coop_tiled_override(tiled, || {
            let before = crate::metal_backend::moe_coop_tiled_trace_for_test();
            let (hidden, trace) = traced_coop_prefill(&gpu, true);
            let calls = crate::metal_backend::moe_coop_tiled_trace_for_test() - before;
            assert_eq!(trace, (2, 0), "coop expected on both MoE layers");
            let greedy = crate::metal_backend::with_flint_moe_coop_override(true, || {
                gpu.generate_greedy(&SYNTHETIC_COOP_PROMPT, 6)
                    .expect("invariant: greedy GPU")
            });
            (hidden, calls, greedy)
        })
    };
    let (base, base_calls, base_greedy) = run(false);
    let (tiled, tiled_calls, tiled_greedy) = run(true);
    assert_eq!(base_calls, 0, "16×32: unexpected tiled calls");
    assert!(tiled_calls >= 2, "tiled: {tiled_calls} calls over 2 layers");
    // Exact bits: `==` on f32 would conflate +0.0 and -0.0.
    assert_eq!(base.data().len(), tiled.data().len(), "hidden lengths");
    assert!(
        base.data()
            .iter()
            .zip(tiled.data())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "tiled hidden != 16×32"
    );
    assert_eq!(base_greedy, tiled_greedy, "tiled greedy != 16×32");
}

/// Executed fallback: without the grouped coop u4 scatter pipeline, the flint
/// resident prefill must go through the qmv on its two MoE layers and return
/// exactly the qmv hidden.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_moe_coop_falls_back_without_pipelines() {
    let mut executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    executor.drop_routed_coop_scatter_u4_for_test();
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let (fallback, fallback_trace) = traced_coop_prefill(&gpu, true);
    let (qmv, qmv_trace) = traced_coop_prefill(&gpu, false);
    assert_eq!(
        fallback_trace,
        (0, 2),
        "qmv fallback expected on both MoE layers"
    );
    assert_eq!(qmv_trace, (0, 0), "qmv: unexpected coop layers");
    assert_eq!(fallback.data(), qmv.data(), "fallback != qmv");
}

#[cfg(gpu_metal)]
const SYNTHETIC_COOP_PROMPT: [usize; 17] = [1, 2, 3, 4, 0, 5, 6, 7, 3, 2, 6, 1, 0, 4, 5, 7, 6];

/// Resident prefill of the synthetic prompt, flint coop switch forced, and
/// routed MoE layers counted (coop run, qmv fallback for lack of pipelines).
#[cfg(gpu_metal)]
fn traced_coop_prefill(gpu: &CausalDecoder, coop: bool) -> (Tensor, (usize, usize)) {
    crate::metal_backend::with_flint_moe_coop_override(coop, || {
        let (ran, fallback) = crate::metal_backend::routed_coop_trace_for_test();
        let hidden = gpu
            .prefill_hidden_for_test(
                &SYNTHETIC_COOP_PROMPT,
                Some(crate::runtime_flags::prefill_resident_chunk_tokens()),
            )
            .expect("invariant: flint resident prefill")
            .expect("invariant: flint resident prefill expected");
        let (ran_after, fallback_after) = crate::metal_backend::routed_coop_trace_for_test();
        (hidden, (ran_after - ran, fallback_after - fallback))
    })
}

#[cfg(gpu_metal)]
fn max_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// Chunked resident prefill (sinks with offset: local queries,
/// absolute K/V, causality and window) against the same single-chunk prefill,
/// on cuts that fall inside the window of 2 and around it.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_chunked_prefill_matches_single_chunk() {
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    let prompt = [1, 2, 3, 4, 0, 5, 6, 7, 3, 2, 6];
    let hidden = |chunk_tokens| {
        gpu.prefill_hidden_for_test(&prompt, Some(chunk_tokens))
            .expect("invariant: flint resident prefill")
            .expect("invariant: flint resident prefill expected")
    };
    let single = hidden(0);
    for chunk_tokens in [1, 2, 3, 5] {
        let chunked = hidden(chunk_tokens);
        let gap = max_gap(single.data(), chunked.data());
        // Same per-row arithmetic; only the GEMMs, whose tile depends
        // on the row count, can reorder a sum.
        assert!(gap <= 1.0e-5, "chunks of {chunk_tokens}: gap {gap}");
    }
}

/// Resident extension of a prefix (remainder under the 32-token threshold
/// of the other models) against the full prefill, then greedy from the extended
/// state against the CPU.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_prefix_extension_matches_full_prefill() {
    let cpu = load(flint_tensors(true)).expect("invariant: synthetic flint");
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    let prompt = [1, 2, 3, 4, 0, 5, 6, 7, 3, 2, 6];
    assert!(
        gpu.prefix_extend_as_cheap_as_cold(prompt.len()),
        "resident extension expected for flint"
    );
    let full = gpu
        .prefill_prompt_state_uncached(&prompt)
        .expect("invariant: full prefill");
    for split in [1, 4, 9, 10] {
        let mut state = gpu
            .prefill_prompt_state_uncached(&prompt[..split])
            .expect("invariant: prefix prefill");
        gpu.extend_prompt_state(&mut state, &prompt[split..])
            .expect("invariant: resident extension");
        assert_eq!(state.position(), prompt.len());
        let gap = max_gap(full.final_state().data(), state.final_state().data());
        assert!(gap <= 1.0e-5, "prefix of {split}: gap {gap}");
        let tokens = gpu
            .generate_greedy_timed_from_prompt_state_with_options(
                state,
                std::time::Duration::ZERO,
                4,
                &crate::GenerationOptions::default(),
            )
            .expect("invariant: greedy from the extended state")
            .tokens;
        assert_eq!(
            tokens,
            cpu.generate_greedy(&prompt, 4)
                .expect("invariant: greedy CPU"),
            "greedy after prefix of {split} != CPU"
        );
    }
}

/// bf16 storage of the prefill K/V (threshold forced to 0, flint flag forced)
/// against f32 storage: chunked prefill, whose chunks reread the
/// K/V rounded by the bf16 twins of the sink kernels (full and
/// windowed), then prefix extension and greedy. The hidden drift
/// is quantified; the greedy tokens must stay those of the CPU. Without the flint flag,
/// the threshold alone changes no byte.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_prefill_kv_bf16_store_drift() {
    let cpu = load(flint_tensors(true)).expect("invariant: synthetic flint");
    let gpu = |min_rows, sinks| {
        let mut executor = crate::MetalExecutor::new().expect("invariant: Metal executor");
        executor.set_prefill_kv_bf16_store_min_rows_for_test(min_rows);
        executor.set_prefill_kv_bf16_store_sinks_for_test(sinks);
        load(flint_tensors(true))
            .expect("invariant: synthetic flint")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached")
    };
    let (f32_store, bf16_store) = (gpu(None, false), gpu(Some(0), true));
    let opted_out = gpu(Some(0), false);
    let prompt = [1, 2, 3, 4, 0, 5, 6, 7, 3, 2, 6];
    for chunk_tokens in [1, 3, 5] {
        let hidden = |gpu: &CausalDecoder| {
            gpu.prefill_hidden_for_test(&prompt, Some(chunk_tokens))
                .expect("invariant: flint resident prefill")
                .expect("invariant: flint resident prefill expected")
        };
        let reference = hidden(&f32_store);
        assert_eq!(
            max_gap(reference.data(), hidden(&opted_out).data()),
            0.0,
            "chunks of {chunk_tokens}: bf16 storage used without the flint flag"
        );
        let gap = max_gap(reference.data(), hidden(&bf16_store).data());
        let scale = reference
            .data()
            .iter()
            .fold(0.0_f32, |acc, value| acc.max(value.abs()));
        println!(
            "chunks of {chunk_tokens}: bf16 K/V drift {gap:.2e} (max |hidden| {scale:.2e}, relative {:.2e})",
            gap / scale
        );
        // Zero gap: bf16 storage was not used (all chunks, the
        // first included, reread the K/V from the cache). Measured on
        // 2026-10-30: 5.8e-3 relative at every cut, the order of the bf16
        // rounding (2⁻⁸) of the K/V.
        assert!(
            gap > 0.0 && gap / scale <= 1.0e-2,
            "chunks of {chunk_tokens}: drift {gap}"
        );
    }
    let want = cpu
        .generate_greedy(&prompt, 4)
        .expect("invariant: greedy CPU");
    for split in [1, 4, 10] {
        let mut state = bf16_store
            .prefill_prompt_state_uncached(&prompt[..split])
            .expect("invariant: prefix prefill");
        bf16_store
            .extend_prompt_state(&mut state, &prompt[split..])
            .expect("invariant: resident extension");
        let tokens = bf16_store
            .generate_greedy_timed_from_prompt_state_with_options(
                state,
                std::time::Duration::ZERO,
                4,
                &crate::GenerationOptions::default(),
            )
            .expect("invariant: greedy from the extended state")
            .tokens;
        assert_eq!(
            tokens, want,
            "greedy bf16 K/V after prefix of {split} != CPU"
        );
    }
}

/// Adoption by the decode arena of the flint bf16 K/V (flint flag forced, threshold
/// 0): full sink layer and windowed layers (window 2, exceeded by
/// the prompt and the decode). The arena holds the prefill reserve of each
/// layer during decode, and the sampled tokens (bf16 arena) are
/// those of the copy seeding. Without the flint flag, the K/V stays f32: nothing is
/// adoptable.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_arena_adopts_prefill_kv_bf16() {
    let gpu = |sinks| {
        let mut executor = crate::MetalExecutor::new().expect("invariant: Metal executor");
        executor.set_prefill_kv_bf16_store_min_rows_for_test(Some(0));
        executor.set_prefill_kv_bf16_store_sinks_for_test(sinks);
        executor.set_prefill_window_kv_for_test(false);
        load(flint_tensors(true))
            .expect("invariant: synthetic flint")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached")
    };
    let prompt = [1, 2, 3, 4, 0, 5, 6, 7, 3, 2, 6];
    let opted_out = crate::metal_backend::with_prefill_kv_layout_override(3, 0, || {
        gpu(false).prefill_prompt_state_uncached(&prompt)
    })
    .expect("invariant: flint resident prefill");
    assert!(
        opted_out.kv_bf16_prefixes_for_test().is_empty(),
        "bf16 K/V without the flint flag"
    );
    if !crate::decode_resident::kv_bf16_dense_by_default() {
        return;
    }
    // Sampled: the arena is bf16 whatever the prompt length.
    let options = crate::GenerationOptions {
        temperature: 0.8,
        seed: 7,
        ..crate::GenerationOptions::default()
    };
    let bf16 = gpu(true);
    let (copied, tokens, adopted) =
        bf16.decode_with_and_without_adoption_for_test(&prompt, 3, 6, &options);
    assert!(
        adopted.iter().all(|&adopted| adopted),
        "arena without adoption of the flint bf16 K/V: {adopted:?}"
    );
    assert_eq!(tokens.len(), 6);
    assert_eq!(tokens, copied, "adoption != copy seeding");
    // Bounded K/V (default): the sliding layers seed their tail by
    // copy, only the full layer is adopted; same tokens.
    let mut executor = crate::MetalExecutor::new().expect("invariant: Metal executor");
    executor.set_prefill_kv_bf16_store_min_rows_for_test(Some(0));
    executor.set_prefill_kv_bf16_store_sinks_for_test(true);
    let window = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let (window_copied, window_tokens, window_adopted) =
        window.decode_with_and_without_adoption_for_test(&prompt, 3, 6, &options);
    // Layer 0 full and adopted, layers 1 and 2 sliding, bounded and seeded
    // by copying their tail.
    assert_eq!(
        window_adopted,
        vec![true, false, false],
        "adoption per layer (full, sliding, sliding)"
    );
    assert_eq!(
        window_tokens, window_copied,
        "bounded K/V: adoption != copy"
    );
    assert_eq!(window_tokens, tokens, "bounded K/V != full K/V");
}

/// K/V of the sliding layers bounded to the window (2 rows here) against the
/// full K/V of the kill-switch, in f32 then in bf16: hidden of all
/// positions and tokens (greedy, f32 arena; sampled, bf16 arena)
/// bit-identical, on chunks of 1 (one compaction per chunk), 2
/// (last chunk shorter than the window), 3 and 5 rows, then on a
/// turn 2 whose prefix is shorter or longer than the window. The
/// sliding layers keep only their window, the full layer keeps everything.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_window_kv_matches_full_kv_bit_for_bit() {
    let gpu = |window, bf16| {
        let mut executor = crate::MetalExecutor::new().expect("invariant: Metal executor");
        executor.set_prefill_window_kv_for_test(window);
        executor.set_prefill_kv_bf16_store_min_rows_for_test(Some(0));
        executor.set_prefill_kv_bf16_store_sinks_for_test(bf16);
        load(flint_tensors(true))
            .expect("invariant: synthetic flint")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached")
    };
    let bits = |tensor: &crate::Tensor| -> Vec<u32> {
        tensor.data().iter().map(|value| value.to_bits()).collect()
    };
    let decode = |gpu: &CausalDecoder, state, options: &crate::GenerationOptions| {
        gpu.generate_greedy_timed_from_prompt_state_with_options(
            state,
            std::time::Duration::ZERO,
            6,
            options,
        )
        .expect("invariant: resident decode")
        .tokens
    };
    let sampled = crate::GenerationOptions {
        temperature: 0.8,
        seed: 7,
        ..crate::GenerationOptions::default()
    };
    let prompt = [1, 2, 3, 4, 0, 5, 6, 7, 3, 2, 6];
    let len = prompt.len();
    for bf16 in [false, true] {
        let (bounded, full) = (gpu(true, bf16), gpu(false, bf16));
        let state = |gpu: &CausalDecoder, chunk, split: usize| {
            crate::metal_backend::with_prefill_kv_layout_override(chunk, 0, || {
                let mut state = gpu.prefill_prompt_state_uncached(&prompt[..split])?;
                gpu.extend_prompt_state(&mut state, &prompt[split..])?;
                Ok::<_, crate::InferError>(state)
            })
            .expect("invariant: flint resident prefill")
        };
        for chunk in [1, 2, 3, 5] {
            let hidden = |gpu: &CausalDecoder| {
                gpu.prefill_hidden_for_test(&prompt, Some(chunk))
                    .expect("invariant: flint resident prefill")
                    .expect("invariant: flint resident prefill expected")
            };
            assert_eq!(
                bits(&hidden(&bounded)),
                bits(&hidden(&full)),
                "bf16={bf16} chunks of {chunk}: hidden"
            );
        }
        // Full prefix (turn 1), then shorter (1) or longer (4, 9)
        // than the window.
        for (chunk, split) in [
            (1, len),
            (2, len),
            (3, len),
            (5, len),
            (3, 1),
            (3, 4),
            (2, 9),
        ] {
            let label = format!("bf16={bf16} chunks of {chunk}, prefix {split}");
            let (kept, all) = (state(&bounded, chunk, split), state(&full, chunk, split));
            assert_eq!(
                kept.kv_rows_for_test(),
                vec![(0, len), (len - 2, 2), (len - 2, 2)],
                "{label}: bounded K/V"
            );
            assert_eq!(all.kv_rows_for_test(), vec![(0, len); 3], "{label}");
            assert_eq!(
                bits(kept.final_state()),
                bits(all.final_state()),
                "{label}: hidden final"
            );
            for options in [&crate::GenerationOptions::default(), &sampled] {
                assert_eq!(
                    decode(&bounded, kept.clone(), options),
                    decode(&full, all.clone(), options),
                    "{label}: tokens (temperature {})",
                    options.temperature
                );
            }
        }
    }
}

/// Fingerprint of the flint resident decode to compare two paths bit by bit:
/// bits of the forced logits (f32 then bf16 K/V, the last row fills the
/// arena capacity), then sampled tokens with the arena adopted and
/// seeded by copy, with full then bounded K/V (nonzero base of the
/// sliding layers).
#[cfg(gpu_metal)]
fn flint_decode_fingerprint() -> Vec<Vec<u32>> {
    let prompt = [1, 2, 3, 4, 0, 5, 6, 7, 3, 2, 6];
    let forced = [4, 0, 5, 6, 3, 2];
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    let mut fingerprint = Vec::new();
    for kv_bf16 in [false, true] {
        let rows = crate::metal_backend::with_flint_moe_coop_override(false, || {
            gpu.resident_forced_logits_for_test(&prompt, &forced, kv_bf16)
        })
        .expect("invariant: flint resident decode");
        fingerprint.extend(
            rows.iter()
                .map(|row| row.iter().map(|value| value.to_bits()).collect()),
        );
    }
    if !crate::decode_resident::kv_bf16_dense_by_default() {
        return fingerprint;
    }
    let options = crate::GenerationOptions {
        temperature: 0.8,
        seed: 7,
        ..crate::GenerationOptions::default()
    };
    for window in [false, true] {
        let mut executor = crate::MetalExecutor::new().expect("invariant: Metal executor");
        executor.set_prefill_kv_bf16_store_min_rows_for_test(Some(0));
        executor.set_prefill_kv_bf16_store_sinks_for_test(true);
        executor.set_prefill_window_kv_for_test(window);
        let gpu = load(flint_tensors(true))
            .expect("invariant: synthetic flint")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached");
        let (copied, adopted, flags) =
            gpu.decode_with_and_without_adoption_for_test(&prompt, 3, 6, &options);
        assert!(flags[0], "full layer adopted (window={window})");
        for tokens in [copied, adopted] {
            fingerprint.push(tokens.iter().map(|&token| token as u32).collect());
        }
    }
    fingerprint
}

/// Concatenated flint QKV: one qmv instead of three per layer, each output row
/// computed identically. Decode fingerprint bit-identical to the
/// three-projection path, and the path actually taken.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_qkv_concat_is_bit_identical() {
    let hits = || crate::decode_resident::QKV_CONCAT_NO_GATE_HITS.with(std::cell::Cell::get);
    let start = hits();
    let split = crate::runtime_flags::with_qkv_concat_override(false, flint_decode_fingerprint);
    assert_eq!(
        hits(),
        start,
        "concatenated QKV used despite the kill-switch"
    );
    let fused = crate::runtime_flags::with_qkv_concat_override(true, flint_decode_fingerprint);
    // Three layers per step, six forced steps, f32 then bf16 K/V at least.
    assert!(hits() - start >= 2 * 3 * 6, "concatenated QKV not taken");
    assert_eq!(fused, split, "concatenated QKV != three projections");
}

/// Under a constrained VRAM budget, the concatenated flint QKV is not copied:
/// fall back to the three projections, identical logits. The guard also holds
/// after preparation when the CPU weights are released (caches preserved), where
/// the old policy ignored the budget.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_qkv_concat_falls_back_over_vram_budget() {
    let prompt = [1, 2, 3];
    let forced = [4, 0, 5];
    let logits = |preserve: bool| {
        let executor = crate::MetalExecutor::new().expect("invariant: Metal executor");
        if preserve {
            executor.prepare_cpu_weight_release();
        }
        let gpu = load(flint_tensors(true))
            .expect("invariant: synthetic flint")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached");
        crate::metal_backend::with_flint_moe_coop_override(false, || {
            gpu.resident_forced_logits_for_test(&prompt, &forced, false)
        })
        .expect("invariant: flint resident decode")
        .iter()
        .map(|row| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>())
        .collect::<Vec<_>>()
    };
    let hits = || crate::decode_resident::QKV_CONCAT_NO_GATE_HITS.with(std::cell::Cell::get);
    let split = crate::runtime_flags::with_qkv_concat_override(false, || logits(false));
    for preserve in [false, true] {
        let start = hits();
        let constrained = crate::runtime_flags::with_qkv_concat_override(true, || {
            crate::metal_backend::with_concat_vram_fraction_override(1.0e-9, || logits(preserve))
        });
        assert_eq!(
            hits(),
            start,
            "concat copied outside budget (preserve={preserve})"
        );
        assert_eq!(constrained, split, "fallback != three projections");
        let roomy = crate::runtime_flags::with_qkv_concat_override(true, || logits(preserve));
        assert!(
            hits() > start,
            "concat absent with budget (preserve={preserve})"
        );
        assert_eq!(roomy, split, "concat != three projections");
    }
}

/// Synthetic dense Qwen with an output gate (`attn_output_gate`): two
/// full-attn layers, doubled q_proj (queries and gate), dense MLP.
fn qwen_dense_gated_tensors() -> Vec<(String, Fixture)> {
    let mut rng = Lcg(11);
    let mut out = Vec::new();
    push_affine(&mut out, &mut rng, "model.embed_tokens", &[VOCAB], 8, true);
    push_affine(&mut out, &mut rng, "lm_head", &[VOCAB], 4, true);
    out.push((
        "model.norm.weight".into(),
        bf16(vec![HIDDEN], vec![1.0; HIDDEN]),
    ));
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            out.push((
                format!("{p}.{norm}.weight"),
                bf16(vec![HIDDEN], vec![1.0; HIDDEN]),
            ));
        }
        for (proj, rows) in [
            ("q_proj", 2 * HEADS * HEAD_DIM),
            ("k_proj", KV_DIM),
            ("v_proj", KV_DIM),
            ("o_proj", HIDDEN),
        ] {
            push_affine(
                &mut out,
                &mut rng,
                &format!("{p}.self_attn.{proj}"),
                &[rows],
                4,
                true,
            );
        }
        for norm in ["q_norm", "k_norm"] {
            out.push((
                format!("{p}.self_attn.{norm}.weight"),
                bf16(vec![HEAD_DIM], vec![1.0; HEAD_DIM]),
            ));
        }
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            push_affine(
                &mut out,
                &mut rng,
                &format!("{p}.mlp.{proj}"),
                &[INTER],
                4,
                true,
            );
        }
    }
    out
}

/// The fused append is reserved for flint (sinks): a dense Qwen with an output
/// gate keeps the historical rotation then append (no pass counted),
/// with bit-identical logits (f32 and bf16 K/V), flag on or off.
#[cfg(gpu_metal)]
#[test]
fn synthetic_qwen_dense_gated_keeps_historical_kv_append() {
    let raw = serde_json::json!({
        "model_type": "qwen3",
        "hidden_size": HIDDEN,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "intermediate_size": INTER,
        "attn_output_gate": true,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "vocab_size": VOCAB,
        "eos_token_id": [7],
        "tie_word_embeddings": false,
        "quantization": {"bits": 4, "group_size": 64},
    });
    let config = serde_json::from_value::<crate::config::RawModelConfig>(raw)
        .expect("invariant: valid Qwen config JSON")
        .resolve()
        .expect("invariant: Qwen config resolved");
    assert_eq!(config.attn_output_gate, Some(true));
    let tmp = write_shard(qwen_dense_gated_tensors());
    let shards = [tmp.path().to_path_buf()];
    let catalog = WeightCatalog::from_shards(&shards).expect("invariant: catalog");
    verify_decoder_contract_from_shards(&config, &shards, &catalog)
        .expect("invariant: dense Qwen contract");
    let gpu = load_causal_decoder_from_shards(&config, &shards, &catalog)
        .expect("invariant: synthetic dense Qwen")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    assert!(
        gpu.supports_resident_full_decode(),
        "dense Qwen resident decode"
    );
    let fingerprint = || {
        [false, true]
            .into_iter()
            .flat_map(|kv_bf16| {
                gpu.resident_forced_logits_for_test(&[1, 2, 3], &[4, 0, 5, 6], kv_bf16)
                    .expect("invariant: dense Qwen resident decode")
            })
            .map(|row| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let hits = || crate::decode_resident::ROPE_APPEND_KV_HITS.with(std::cell::Cell::get);
    let start = hits();
    let split = crate::runtime_flags::with_rope_append_kv_override(false, fingerprint);
    assert_eq!(hits(), start, "fused append used despite the kill-switch");
    let enabled = crate::runtime_flags::with_rope_append_kv_override(true, fingerprint);
    assert_eq!(hits(), start, "dense Qwen outside the historical path");
    assert_eq!(enabled, split, "dense Qwen: decode changed by the flag");
}

/// Fused K rotation and K/V append in the flint decode: one
/// dispatch instead of three per layer. Decode fingerprint bit-identical
/// to the historical path, and the path actually taken.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_rope_append_kv_is_bit_identical() {
    let hits = || crate::decode_resident::ROPE_APPEND_KV_HITS.with(std::cell::Cell::get);
    let start = hits();
    let split = crate::runtime_flags::with_rope_append_kv_override(false, flint_decode_fingerprint);
    assert_eq!(hits(), start, "fused append used despite the kill-switch");
    let fused = crate::runtime_flags::with_rope_append_kv_override(true, flint_decode_fingerprint);
    assert!(hits() - start >= 2 * 3 * 6, "fused append not taken");
    assert_eq!(fused, split, "fused append != rotation then append");
}

/// The flint resident prefill scratch goes through the purge scope (volatile
/// marking, LRU eviction beyond `SARAGOSSA_RUST_SCRATCH_CAP_GB`) after
/// each prefill, whatever its size, and stays under this cap.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_resident_prefill_scratch_is_released() {
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    let mut releases = gpu
        .scratch_stats_for_test()
        .expect("invariant: stats scratch")
        .2;
    for len in [3, 9, 17, 40] {
        let prompt = (0..len).map(|i| i % VOCAB).collect::<Vec<_>>();
        gpu.generate_greedy(&prompt, 1)
            .expect("invariant: flint Metal prefill");
        let releases_before = releases;
        let (entries, bytes, after) = gpu
            .scratch_stats_for_test()
            .expect("invariant: stats scratch");
        releases = after;
        assert!(entries > 0, "resident prefill without scratch (len={len})");
        assert!(
            releases > releases_before,
            "scratch never purged (len={len})"
        );
        assert!(
            bytes <= crate::runtime_flags::scratch_cap_bytes(),
            "scratch beyond the cap (len={len}): {bytes}"
        );
    }
}

/// Beyond the flint prefill cap, explicit refusal before any computation
/// rather than a memory failure followed by a CPU fallback: same rule for the
/// serve pre-check, the cold prefill and the extension.
#[cfg(gpu_metal)]
#[test]
fn synthetic_flint_refuses_prompt_beyond_prefill_cap() {
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal runtime attached");
    let cap = gpu
        .flint_prefill_max_tokens()
        .expect("invariant: flint cap under Metal");
    assert!((4096..=262_144).contains(&cap), "cap {cap}");
    gpu.ensure_prompt_within_prefill_cap(cap)
        .expect("invariant: prompt at the cap accepted");
    let prompt = vec![1; cap + 1];
    let refused = |err: crate::InferError| {
        assert!(
            err.to_string()
                .contains("SARAGOSSA_RUST_FLINT_PREFILL_MAX_TOKENS"),
            "{err}"
        );
    };
    refused(
        gpu.ensure_prompt_within_prefill_cap(prompt.len())
            .expect_err("pre-check refused"),
    );
    refused(
        gpu.generate_greedy(&prompt, 1)
            .expect_err("cold prefill refused"),
    );
    let mut state = gpu
        .prefill_prompt_state_uncached(&prompt[..4])
        .expect("invariant: prefix prefill");
    refused(
        gpu.extend_prompt_state(&mut state, &prompt[4..])
            .expect_err("extension refused"),
    );
}

/// Reads a little-endian f32 `.npy` v1 (header then raw data).
fn read_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).expect("invariant: .npy readable");
    assert_eq!(&bytes[..6], b"\x93NUMPY", "npy magic");
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + header_len]).expect("invariant: ascii header");
    assert!(header.contains("'<f4'"), "dtype expected <f4: {header}");
    assert!(header.contains("'fortran_order': False"), "{header}");
    let shape_start = header.find("'shape': (").expect("invariant: shape") + 10;
    let shape_end = shape_start
        + header[shape_start..]
            .find(')')
            .expect("invariant: closed shape");
    let shape = header[shape_start..shape_end]
        .split(',')
        .filter(|dim| !dim.trim().is_empty())
        .map(|dim| dim.trim().parse::<usize>().expect("invariant: dimension"))
        .collect::<Vec<_>>();
    let data = bytes[10 + header_len..]
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect::<Vec<_>>();
    assert_eq!(data.len(), shape.iter().product::<usize>());
    (shape, data)
}

/// Gaps of one logits row: absolute max and mean, after removing the
/// constant offset (no effect on the softmax), and identical argmax.
struct RowGap {
    max: f32,
    mean: f32,
    same_argmax: bool,
}

pub(super) fn argmax(row: &[f32]) -> Option<usize> {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
}

fn compare_rows(label: &str, ours: &[f32], reference: &[f32]) -> RowGap {
    assert_eq!(ours.len(), reference.len());
    assert!(
        ours.iter().all(|value| value.is_finite()),
        "{label}: non-finite logits"
    );
    let len = ours.len() as f32;
    let shift = ours.iter().zip(reference).map(|(a, b)| a - b).sum::<f32>() / len;
    let centered = ours
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b - shift).abs());
    let max = centered.clone().fold(0.0_f32, f32::max);
    let mean = centered.sum::<f32>() / len;
    let same_argmax = argmax(ours) == argmax(reference);
    println!(
        "{label}: max={max:.4} mean={mean:.5} shift={shift:.4} argmax ours={:?} ref={:?}",
        argmax(ours),
        argmax(reference)
    );
    RowGap {
        max,
        mean,
        same_argmax,
    }
}

fn oracle_ids(oracle: &serde_json::Value, key: &str) -> Vec<usize> {
    oracle[key]
        .as_array()
        .unwrap_or_else(|| panic!("invariant: oracle without {key}"))
        .iter()
        .map(|id| id.as_u64().expect("invariant: integer id") as usize)
        .collect()
}

/// Compares each row of `ours` (prompt positions then greedy steps) to the
/// logits of an oracle; returns the worst gap `(max, mean)` and the argmax agreement.
fn compare_oracle(
    name: &str,
    dir: &Path,
    ours: &[Vec<f32>],
    prompt_len: usize,
) -> (f32, f32, bool) {
    let (_, prompt) = read_npy_f32(&dir.join("oracle_prompt_logits.npy"));
    let (_, greedy) = read_npy_f32(&dir.join("oracle_greedy_logits.npy"));
    let vocab = ours[0].len();
    let (mut max, mut mean, mut argmax_ok) = (0.0_f32, 0.0_f32, true);
    for (index, row) in ours.iter().enumerate() {
        let (label, reference) = if index < prompt_len {
            (
                format!("{name} prompt[{index}]"),
                &prompt[index * vocab..(index + 1) * vocab],
            )
        } else {
            let step = index + 1 - prompt_len;
            (
                format!("{name} greedy[{step}]"),
                &greedy[step * vocab..(step + 1) * vocab],
            )
        };
        let gap = compare_rows(&label, row, reference);
        max = max.max(gap.max);
        mean = mean.max(gap.mean);
        argmax_ok &= gap.same_argmax;
    }
    println!("{name}: worst max={max:.4}, worst mean={mean:.5}");
    (max, mean, argmax_ok)
}

/// Real flint-int4 weights against the logits of pinned mlx-lm (4cfc6478).
///
/// Requires `SARAGOSSA_FLINT_MODEL_DIR` (MLX int4 weights) and
/// `SARAGOSSA_FLINT_ORACLE_DIR` (mlx oracle in float32: `oracle.json`,
/// `oracle_prompt_logits.npy`, `oracle_greedy_logits.npy`);
/// `SARAGOSSA_FLINT_ORACLE_BF16_DIR`, optional, adds the bf16 oracle for
/// information. Without the first two, the test stops with a message.
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) and mlx-lm oracle required"]
fn flint_int4_real_weights_match_mlx_oracle() {
    let (Some(model_dir), Some(oracle_dir)) = (
        std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from),
        std::env::var_os("SARAGOSSA_FLINT_ORACLE_DIR").map(PathBuf::from),
    ) else {
        eprintln!(
            "real flint test skipped: set SARAGOSSA_FLINT_MODEL_DIR and \
             SARAGOSSA_FLINT_ORACLE_DIR"
        );
        return;
    };
    let oracle: serde_json::Value = serde_json::from_slice(
        &std::fs::read(oracle_dir.join("oracle.json")).expect("invariant: oracle.json"),
    )
    .expect("invariant: oracle JSON");
    let prompt_ids = oracle_ids(&oracle, "ids");
    let greedy_ids = oracle_ids(&oracle, "greedy");
    let prompt = oracle["prompt"].as_str().expect("invariant: text prompt");

    let started = std::time::Instant::now();
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let ours_ids = assets
        .tokenizer
        .encode(prompt)
        .expect("invariant: tokenization")
        .into_iter()
        .map(|id| id as usize)
        .collect::<Vec<_>>();
    println!("tokens ours={ours_ids:?} mlx={prompt_ids:?}");
    assert_eq!(ours_ids, prompt_ids, "tokenizer diverges from mlx");
    let model = load_causal_decoder(&assets).expect("invariant: flint-int4 loadable");
    println!("load: {:.1?}", started.elapsed());

    // Prompt position by position then the whole reference continuation,
    // forcing its tokens to measure drift without divergence. The row
    // `prompt_len - 1` also carries the first greedy step.
    let started = std::time::Instant::now();
    let mut cache = model.empty_cache();
    let mut rows = Vec::new();
    for token in prompt_ids.iter().chain(&greedy_ids[..greedy_ids.len() - 1]) {
        rows.push(
            model
                .next_logits_cached(&mut cache, *token)
                .expect("invariant: cached step")
                .data()
                .to_vec(),
        );
    }
    println!("prompt + greedy: {:.1?}", started.elapsed());
    let ours_greedy = rows[prompt_ids.len() - 1..]
        .iter()
        .map(|row| argmax(row).expect("invariant: non-empty vocab"))
        .collect::<Vec<_>>();
    let text = assets
        .tokenizer
        .decode(
            &ours_greedy.iter().map(|id| *id as u32).collect::<Vec<_>>(),
            false,
        )
        .expect("invariant: decoding");
    println!("text: {prompt}{text:?}");

    if let Some(bf16_dir) = std::env::var_os("SARAGOSSA_FLINT_ORACLE_BF16_DIR") {
        compare_oracle("mlx-bf16", Path::new(&bf16_dir), &rows, prompt_ids.len());
    }
    let (max, mean, argmax_ok) = compare_oracle("mlx-f32", &oracle_dir, &rows, prompt_ids.len());
    assert_eq!(ours_greedy, greedy_ids, "greedy tokens diverge");
    assert!(argmax_ok, "argmax diverges on at least one position");
    assert!(max < MAX_GAP_F32, "max gap {max} ≥ {MAX_GAP_F32}");
    assert!(mean < MEAN_GAP_F32, "mean gap {mean} ≥ {MEAN_GAP_F32}");
}

// Thresholds against mlx float32, centered gaps (constant offset removed), over
// the 5 prompt positions and the 16 greedy steps.
// NOTE: Measured on 29 Oct 2026 (CPU f32, mlx-lm 4cfc6478 in float32): worst
// max 4.16 and worst mean 0.70 (greedy[15]); position 0 is within 0.004.
// The gap grows in non-monotonic jumps, probably experts ranked
// differently on near-ties of scores (f32 accumulation order),
// not a formula error. The thresholds leave ~1.5× margin and stay
// 3 to 4× under the own gap of mlx bf16 against mlx f32 (17.0 and 2.6).
const MAX_GAP_F32: f32 = 6.0;
const MEAN_GAP_F32: f32 = 1.0;
// Oracle prompt position where mlx bf16 itself departs from mlx f32
// (16.94 / 2.62 against at most 1.30 / 0.23 elsewhere): routing near-tie
// sensitive to bf16 rounding, which the grouped coop MoE also hits.
#[cfg(gpu_metal)]
const NEAR_TIE_POSITION: usize = 3;

/// Metal path of flint-int4 (Metal loading of the CLI) against the mlx-lm oracle
/// float32 and against the CPU F1 oracle:
/// - resident prefill: logits of the 5 prompt positions against mlx;
/// - 16 identical greedy tokens through the production path (Metal prefill,
///   resident decode), with CPU and Metal prefill times and decode throughput;
/// - GPU logits on the forced reference continuation;
/// - synthetic prompt of 1,000 tokens (window of 513 exceeded): logits of the
///   resident prefill against the CPU per-op prefill at five positions.
///
/// Same environment variables as [`flint_int4_real_weights_match_mlx_oracle`].
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) and mlx-lm oracle required"]
fn flint_int4_metal_matches_mlx_oracle() {
    let (Some(model_dir), Some(oracle_dir)) = (
        std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from),
        std::env::var_os("SARAGOSSA_FLINT_ORACLE_DIR").map(PathBuf::from),
    ) else {
        eprintln!(
            "flint Metal test skipped: set SARAGOSSA_FLINT_MODEL_DIR and \
             SARAGOSSA_FLINT_ORACLE_DIR"
        );
        return;
    };
    let oracle: serde_json::Value = serde_json::from_slice(
        &std::fs::read(oracle_dir.join("oracle.json")).expect("invariant: oracle.json"),
    )
    .expect("invariant: oracle JSON");
    let prompt_ids = oracle_ids(&oracle, "ids");
    let greedy_ids = oracle_ids(&oracle, "greedy");

    let started = std::time::Instant::now();
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    // Same sequence as `saragossa run` (main.rs, `load_decoder_metal`).
    let model = crate::load_causal_decoder_for_metal(&assets, &executor)
        .expect("invariant: flint-int4 loadable on Metal")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    println!("Metal load: {:.1?}", started.elapsed());
    assert!(
        model.supports_resident_full_decode(),
        "full resident decode expected for flint"
    );

    // 1. Prompt logits: resident prefill (and CPU per-op, for the time
    //    "before") against mlx f32. The first Metal prefill also pays the
    //    GPU weight resolution; the retained time is the greedy one.
    //    qmv MoE (f32) here; the grouped coop (bf16), the default, is measured after.
    let (cpu_hidden, metal_hidden, cpu_time, metal_time) =
        crate::metal_backend::with_flint_moe_coop_override(false, || {
            timed_prefills(&model, &prompt_ids)
        });
    println!(
        "prompt {} tokens: CPU per-op prefill {cpu_time:.1?}, cold Metal prefill {metal_time:.1?}",
        prompt_ids.len()
    );
    let all_rows = (0..prompt_ids.len()).collect::<Vec<_>>();
    let metal_rows = model
        .logits_of_hidden_rows_for_test(&metal_hidden, &all_rows)
        .expect("invariant: Metal prefill logits");
    let cpu_rows = model
        .logits_of_hidden_rows_for_test(&cpu_hidden, &all_rows)
        .expect("invariant: CPU prefill logits");
    for (index, (metal, cpu)) in metal_rows.iter().zip(&cpu_rows).enumerate() {
        compare_rows(&format!("Metal vs CPU prompt[{index}]"), metal, cpu);
    }
    let (max, mean, argmax_ok) = compare_oracle(
        "prefill Metal mlx-f32",
        &oracle_dir,
        &metal_rows,
        prompt_ids.len(),
    );
    // The qmv resident prefill computes the CPU oracle formula in f32; only
    // the accumulation order and the kernels differ: CPU thresholds against mlx.
    assert!(argmax_ok, "Metal prefill argmax diverges");
    assert!(max < MAX_GAP_F32, "prefill: max gap {max} ≥ {MAX_GAP_F32}");
    assert!(
        mean < MEAN_GAP_F32,
        "prefill: mean gap {mean} ≥ {MEAN_GAP_F32}"
    );
    // Grouped coop MoE (default): activations and SwiGLU intermediate rounded
    // to bf16. Same f32 thresholds as the qmv at all positions, except
    // position 3, qualified by the trace of the chosen experts.
    let resident_with_router = |coop: bool| {
        crate::metal_backend::with_flint_moe_coop_override(coop, || {
            crate::metal_backend::with_router_capture(|| {
                model.prefill_hidden_for_test(
                    &prompt_ids,
                    Some(crate::runtime_flags::prefill_resident_chunk_tokens()),
                )
            })
        })
        .expect("invariant: router capture")
    };
    let (coop_hidden, coop_router) = resident_with_router(true);
    let (_, qmv_router) = resident_with_router(false);
    let coop_hidden = coop_hidden
        .expect("invariant: coop resident prefill")
        .expect("invariant: Metal resident prefill expected for flint");
    let coop_rows = model
        .logits_of_hidden_rows_for_test(&coop_hidden, &all_rows)
        .expect("invariant: coop prefill logits");
    let (_, mlx_prompt) = read_npy_f32(&oracle_dir.join("oracle_prompt_logits.npy"));
    let vocab = coop_rows[0].len();
    let mut near_tie_gap = (0.0_f32, 0.0_f32);
    for (index, row) in coop_rows.iter().enumerate() {
        let gap = compare_rows(
            &format!("prefill Metal coop mlx-f32 prompt[{index}]"),
            row,
            &mlx_prompt[index * vocab..(index + 1) * vocab],
        );
        assert!(gap.same_argmax, "coop prefill argmax diverges [{index}]");
        if index == NEAR_TIE_POSITION {
            near_tie_gap = (gap.max, gap.mean);
        } else {
            assert!(
                gap.max < MAX_GAP_F32 && gap.mean < MEAN_GAP_F32,
                "coop prefill [{index}]: gap {}/{} ≥ {MAX_GAP_F32}/{MEAN_GAP_F32}",
                gap.max,
                gap.mean
            );
        }
    }
    // Routing trace: each (layer, position) pair whose top-k
    // differs between coop and qmv must be a near-tie, that is a
    // gap between the k-th and (k+1)-th qmv logit below the
    // coop perturbation of the router logits of that row.
    // NOTE: Measured on 30 Oct 2026 on the kernel indices: 21 gaps over 47 layers × 5 positions,
    // all near-ties. First gap at MoE layer 10, position 4 (margin
    // 0.00056, perturbation 0.011); position 3 from layer 24 (0.0015 for
    // 0.021), then perturbation of 8 to 22 at layers 44-46, hence the gap of
    // 14.4 / 2.1 at this position.
    assert_eq!(coop_router.len(), qmv_router.len(), "captured MoE layers");
    let top_k = qmv_router[0].indices.len() / prompt_ids.len();
    let experts = qmv_router[0].logits.len() / prompt_ids.len();
    let ranked = |logits: &[f32]| {
        let mut order = (0..logits.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        order
    };
    let mut flipped_positions = vec![false; prompt_ids.len()];
    for (layer, (coop, qmv)) in coop_router.iter().zip(&qmv_router).enumerate() {
        for (position, flipped) in flipped_positions.iter_mut().enumerate() {
            // Gap qualified on the indices chosen by the kernel; the
            // logits only serve to measure margin and perturbation.
            let chosen = |capture: &crate::metal_backend::RouterCapture| {
                let mut set = capture.indices[position * top_k..(position + 1) * top_k].to_vec();
                set.sort_unstable();
                set
            };
            let (coop_set, qmv_set) = (chosen(coop), chosen(qmv));
            if coop_set == qmv_set {
                continue;
            }
            let span = position * experts..(position + 1) * experts;
            let (coop_logits, qmv_logits) = (&coop.logits[span.clone()], &qmv.logits[span]);
            let qmv_order = ranked(qmv_logits);
            let margin = qmv_logits[qmv_order[top_k - 1]] - qmv_logits[qmv_order[top_k]];
            let perturbation = coop_logits
                .iter()
                .zip(qmv_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!(
                "coop≠qmv routing: MoE layer {layer}, position {position}, \
                 qmv margin {margin:.5}, perturbation {perturbation:.5}, \
                 coop {coop_set:?}, qmv {qmv_set:?}"
            );
            assert!(
                margin <= perturbation,
                "routing layer {layer} position {position} without near-tie: \
                 margin {margin} > perturbation {perturbation}"
            );
            *flipped = true;
        }
    }
    // Position 3: without a routing gap, f32 thresholds; with one, the gap stays
    // under that of mlx bf16 against mlx f32 at this same position.
    let (max, mean) = near_tie_gap;
    if flipped_positions[NEAR_TIE_POSITION] {
        assert!(
            max < MAX_GAP_MLX_BF16 && mean < MEAN_GAP_MLX_BF16,
            "coop prefill [3]: gap {max}/{mean} ≥ {MAX_GAP_MLX_BF16}/{MEAN_GAP_MLX_BF16}"
        );
    } else {
        assert!(
            max < MAX_GAP_F32 && mean < MEAN_GAP_F32,
            "coop prefill [3]: gap {max}/{mean} without routing gap"
        );
    }

    // 2. Production greedy: Metal prefill (warm) then resident decode.
    let steps_before = resident_decode_steps();
    let output = model
        .generate_greedy_timed_with_options(
            &prompt_ids,
            greedy_ids.len(),
            &crate::GenerationOptions::default(),
        )
        .expect("invariant: resident generation");
    assert_eq!(
        resident_decode_steps() - steps_before,
        output.timings.decode_tokens,
        "every decode step must go through the Metal resident decode"
    );
    let timings = &output.timings;
    let decode_secs = timings.decode.as_secs_f64();
    println!(
        "Metal prefill {} tokens: {:.1?}; resident decode {} tokens: {:.1?} → {:.1} tok/s",
        prompt_ids.len(),
        timings.prefill,
        timings.decode_tokens,
        timings.decode,
        timings.decode_tokens as f64 / decode_secs.max(f64::EPSILON)
    );
    println!("resident tokens={:?}", output.tokens);
    assert_eq!(output.tokens, greedy_ids, "resident greedy tokens diverge");

    // 3. GPU logits of steps 1..16: forced reference continuation, compared
    //    row by row to the mlx logits (row 0 comes from the prefill).
    //    qmv MoE prefill, to keep the f32 thresholds.
    let rows = crate::metal_backend::with_flint_moe_coop_override(false, || {
        model.resident_forced_logits_for_test(
            &prompt_ids,
            &greedy_ids[..greedy_ids.len() - 1],
            false,
        )
    })
    .expect("invariant: resident logits");
    let (_, reference) = read_npy_f32(&oracle_dir.join("oracle_greedy_logits.npy"));
    let vocab = rows[0].len();
    let (mut max, mut mean, mut argmax_ok) = (0.0_f32, 0.0_f32, true);
    for (index, row) in rows.iter().enumerate() {
        let step = index + 1;
        let gap = compare_rows(
            &format!("resident greedy[{step}]"),
            row,
            &reference[step * vocab..(step + 1) * vocab],
        );
        max = max.max(gap.max);
        mean = mean.max(gap.mean);
        argmax_ok &= gap.same_argmax;
    }
    println!("resident against mlx-f32: worst max={max:.4}, worst mean={mean:.5}");
    assert!(argmax_ok, "resident argmax diverges on at least one step");
    assert!(max < MAX_GAP_F32, "max gap {max} ≥ {MAX_GAP_F32}");
    assert!(mean < MEAN_GAP_F32, "mean gap {mean} ≥ {MEAN_GAP_F32}");

    // 4. Long synthetic prompt against the CPU per-op prefill (oracle F1):
    //    positions on both sides of the 513-token window.
    //    qmv MoE (f32); the coop is measured at 16k by `flint_int4_moe_coop_matches_qmv`.
    let long_ids = synthetic_long_prompt(&assets, 1000);
    let (cpu_hidden, metal_hidden, cpu_time, metal_time) =
        crate::metal_backend::with_flint_moe_coop_override(false, || {
            timed_prefills(&model, &long_ids)
        });
    println!(
        "long prompt {} tokens: CPU per-op prefill {cpu_time:.1?}, Metal prefill {metal_time:.1?} → {:.0} tok/s",
        long_ids.len(),
        long_ids.len() as f64 / metal_time.as_secs_f64().max(f64::EPSILON)
    );
    let positions = [0, 511, 512, 513, long_ids.len() - 1];
    let metal_rows = model
        .logits_of_hidden_rows_for_test(&metal_hidden, &positions)
        .expect("invariant: long Metal prefill logits");
    let cpu_rows = model
        .logits_of_hidden_rows_for_test(&cpu_hidden, &positions)
        .expect("invariant: long CPU prefill logits");
    let (mut max, mut mean, mut same_argmax) = (0.0_f32, 0.0_f32, 0);
    for ((position, metal), cpu) in positions.iter().zip(&metal_rows).zip(&cpu_rows) {
        let gap = compare_rows(&format!("long Metal vs CPU [{position}]"), metal, cpu);
        max = max.max(gap.max);
        mean = mean.max(gap.mean);
        same_argmax += usize::from(gap.same_argmax);
    }
    println!(
        "long Metal vs CPU: worst max={max:.4}, worst mean={mean:.5}, identical argmax {same_argmax}/{}",
        positions.len()
    );
    // NOTE: Same f32 formula on both sides; only the accumulation order and
    // possibly experts ranked differently on near-ties
    // separate them, like CPU against mlx f32: same thresholds, argmax only
    // displayed (a near-tie can swap them without error).
    assert!(max < MAX_GAP_F32, "long: max gap {max} ≥ {MAX_GAP_F32}");
    assert!(
        mean < MEAN_GAP_F32,
        "long: mean gap {mean} ≥ {MEAN_GAP_F32}"
    );
}

/// Drift diagnostic: writes to `SARAGOSSA_FLINT_DUMP` (f32 LE) the
/// residual stream captures at the output of layers 0 (full, dense MLP),
/// 1 (full, dense MLP), 5 (full, after MoE routing) and 48 of the
/// synthetic 1000-token prompt, then the logits of its last row. Two
/// runs under different flags (`SARAGOSSA_RUST_FLINT_PREFILL_STEEL`,
/// chunks `SARAGOSSA_FLINT_DUMP_CHUNK`) can then be compared across processes.
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required; diagnostic, not a gate"]
fn flint_int4_prefill_capture_dump() {
    let (Some(model_dir), Some(dump)) = (
        std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from),
        std::env::var_os("SARAGOSSA_FLINT_DUMP").map(PathBuf::from),
    ) else {
        eprintln!("flint dump skipped: set SARAGOSSA_FLINT_MODEL_DIR and SARAGOSSA_FLINT_DUMP");
        return;
    };
    let chunk_tokens = std::env::var("SARAGOSSA_FLINT_DUMP_CHUNK")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    let model = crate::load_causal_decoder_for_metal(&assets, &executor)
        .expect("invariant: flint-int4 loadable on Metal")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let prompt = synthetic_long_prompt(&assets, 1000);
    let captures = model
        .prefill_captures_for_test(&prompt, &[0, 1, 5, 48], chunk_tokens)
        .expect("invariant: flint resident prefill")
        .expect("invariant: captures expected");
    let hidden = model
        .prefill_hidden_for_test(&prompt, Some(chunk_tokens))
        .expect("invariant: flint resident prefill")
        .expect("invariant: hidden expected");
    let logits = model
        .logits_of_hidden_rows_for_test(&hidden, &[prompt.len() - 1])
        .expect("invariant: logits");
    let bytes = captures
        .data()
        .iter()
        .chain(&logits[0])
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    std::fs::write(&dump, bytes).expect("invariant: dump write");
    // CPU per-op oracle of layers 0 and 1 (full attention, dense MLP),
    // on demand: ~20 s.
    if let Some(cpu_dump) = std::env::var_os("SARAGOSSA_FLINT_DUMP_CPU") {
        let outputs = model
            .per_op_layer_outputs_for_test(&prompt, 2)
            .expect("invariant: forward per-op");
        let bytes = outputs
            .iter()
            .flat_map(|output| output.data().iter())
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(cpu_dump, bytes).expect("invariant: CPU dump write");
    }
}

/// Measures the flint resident prefill (AR path, last row only) at
/// 1k, 4k and 16k tokens, one run per length after a warm-up.
/// The "before" state is measured with the same binary:
/// `SARAGOSSA_RUST_FLINT_PREFILL_STEEL=0 SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0`
/// (F3 kernel only, a single chunk). `SARAGOSSA_FLINT_BENCH_LENS` replaces the
/// lengths (comma-separated list).
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required; measurement, not a gate"]
fn flint_int4_prefill_ttft_bench() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("flint bench skipped: set SARAGOSSA_FLINT_MODEL_DIR");
        return;
    };
    let lens = std::env::var("SARAGOSSA_FLINT_BENCH_LENS")
        .ok()
        .map(|raw| {
            raw.split(',')
                .filter_map(|len| len.trim().parse::<usize>().ok())
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec![1024, 4096, 16384]);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    let model = crate::load_causal_decoder_for_metal(&assets, &executor)
        .expect("invariant: flint-int4 loadable on Metal")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let warmup = synthetic_long_prompt(&assets, 64);
    model
        .prefill_cache_state_metal_resident_for_test(&warmup)
        .expect("invariant: warm-up");
    println!(
        "flint prefill cap: {:?} tokens",
        model.flint_prefill_max_tokens()
    );
    for len in lens {
        let prompt = synthetic_long_prompt(&assets, len);
        let started = std::time::Instant::now();
        let state = model
            .prefill_cache_state_metal_resident_for_test(&prompt)
            .expect("invariant: flint resident prefill");
        let elapsed = started.elapsed();
        assert!(state.is_some(), "flint resident prefill expected");
        drop(state);
        println!(
            "flint prefill {len} tokens: {:.2} s, {:.0} tok/s",
            elapsed.as_secs_f64(),
            len as f64 / elapsed.as_secs_f64().max(f64::EPSILON)
        );
    }
}

/// bf16 storage of the prefill K/V on real flint-int4: synthetic prompt
/// of `SARAGOSSA_FLINT_BF16_LEN` tokens (16,400 by default, beyond the
/// 16,384 threshold), resident chunked prefill with f32 then bf16 K/V (threshold and
/// flint flag forced by override), cache format checked (all bf16 or
/// all f32), logits compared at the real chunk boundaries (centered
/// gaps, argmax) and 16 identical production greedy tokens. Only one
/// copy of the weights in memory at a time.
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required; drift measurement, not a gate"]
fn flint_int4_prefill_kv_bf16_store_drift() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("flint bf16 test skipped: set SARAGOSSA_FLINT_MODEL_DIR");
        return;
    };
    let len = std::env::var("SARAGOSSA_FLINT_BF16_LEN")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(16_400);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let prompt = synthetic_long_prompt(&assets, len);
    let target = crate::runtime_flags::prefill_resident_chunk_tokens();
    // Chunks rebalanced like the resident prefill: 16,400 tokens at a
    // target of 4096 make five chunks of 3280.
    let chunk = len.div_ceil(len.div_ceil(target.max(1)));
    // Last row of the previous chunk, first and middle of each
    // chunk, then the last rows.
    let mut rows = (0..len)
        .step_by(chunk)
        .flat_map(|start| [start.saturating_sub(1), start, start + chunk / 2])
        .chain(len.saturating_sub(4)..len)
        .filter(|&row| row < len)
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows.dedup();
    println!("{len} tokens: chunks of {chunk}, rows {rows:?}");
    let run = |bf16: bool| {
        let mut executor = crate::MetalExecutor::new().expect("invariant: Metal device");
        executor.set_prefill_kv_bf16_store_min_rows_for_test(bf16.then_some(0));
        executor.set_prefill_kv_bf16_store_sinks_for_test(bf16);
        let model = crate::load_causal_decoder_for_metal(&assets, &executor)
            .expect("invariant: flint-int4 loadable on Metal")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached");
        let label = if bf16 { "bf16" } else { "f32" };
        // Path executed: the returned cache must be all bf16 or all f32,
        // otherwise the comparison would be f32 against f32 without saying so.
        let (cache, _) = model
            .prefill_cache_state_metal_resident_for_test(&prompt)
            .expect("invariant: resident prefill")
            .expect("invariant: Metal resident prefill expected for flint");
        let (bf16_layers, layers) = cache.bf16_kv_layers_for_test();
        drop(cache);
        println!("K/V {label}: {bf16_layers}/{layers} layers stored in bf16");
        assert!(layers > 0, "no full-attention layer");
        assert_eq!(
            bf16_layers,
            if bf16 { layers } else { 0 },
            "K/V {label}: unexpected cache format"
        );
        let started = std::time::Instant::now();
        let hidden = model
            .prefill_hidden_for_test(&prompt, Some(target))
            .expect("invariant: resident prefill")
            .expect("invariant: Metal resident prefill expected for flint");
        println!(
            "K/V {label}: prefill {len} tokens in {:.1?}",
            started.elapsed()
        );
        let logits = model
            .logits_of_hidden_rows_for_test(&hidden, &rows)
            .expect("invariant: prefill logits");
        drop(hidden);
        let tokens = model
            .generate_greedy_timed_with_options(&prompt, 16, &crate::GenerationOptions::default())
            .expect("invariant: resident generation")
            .tokens;
        (logits, tokens)
    };
    let (f32_logits, f32_tokens) = run(false);
    let (bf16_logits, bf16_tokens) = run(true);
    let (mut max, mut mean, mut argmax_ok) = (0.0_f32, 0.0_f32, 0_usize);
    for (row, (bf16, f32)) in rows.iter().zip(bf16_logits.iter().zip(&f32_logits)) {
        let gap = compare_rows(&format!("row {row}"), bf16, f32);
        max = max.max(gap.max);
        mean = mean.max(gap.mean);
        argmax_ok += usize::from(gap.same_argmax);
    }
    println!(
        "bf16 vs f32 K/V drift over {} rows: max {max:.4}, worst mean {mean:.5}, argmax {argmax_ok}/{}",
        rows.len(),
        rows.len()
    );
    println!("greedy f32={f32_tokens:?} bf16={bf16_tokens:?}");
    assert_eq!(bf16_tokens, f32_tokens, "greedy K/V bf16 != f32");
    assert_eq!(argmax_ok, rows.len(), "bf16 K/V argmax diverges");
    // NOTE: Measured on 30 Oct 2026 (16,400 tokens, five chunks of 3280,
    // 49/49 layers in bf16): at the boundaries (last and first row
    // of each chunk) and at the middles, max 0.64 to 2.02 and mean 0.11 to
    // 0.34 (worst: row 3280, start of the 2nd chunk); argmax 18/18, greedy
    // identical. Away from the boundaries, an earlier measurement found 4.06/0.77
    // (row 2048) and 7.32/1.34 (row 16,384): the drift depends on the
    // position, not on the chunking.
    // Wide bounds of a measurement guard, not a quality budget: quality
    // is validated in serve (integrity 4/4 on 7 contexts from 32k to
    // 115k, cf. `flint_prefill_kv_bf16_store_enabled`).
    assert!(max < MAX_GAP_MLX_BF16, "max gap {max} ≥ {MAX_GAP_MLX_BF16}");
    assert!(
        mean < MEAN_GAP_MLX_BF16,
        "mean gap {mean} ≥ {MEAN_GAP_MLX_BF16}"
    );
}

/// Windowed NAX with sinks (35 sliding layers) against the bf16 naive on
/// real flint-int4: synthetic prompt of `SARAGOSSA_FLINT_BF16_LEN` tokens
/// (16,400 by default), K/V stored in bf16 in both runs (the only
/// case where the windowed NAX applies), logits at the chunk boundaries and middles,
/// argmax and 16 greedy tokens. The path taken is logged and
/// checked (pipeline present or removed); bit-for-bit equal logits
/// would signal a NAX that never ran.
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required; drift measurement, not a gate"]
fn flint_int4_prefill_nax_window_drift() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("flint windowed NAX test skipped: set SARAGOSSA_FLINT_MODEL_DIR");
        return;
    };
    let len = std::env::var("SARAGOSSA_FLINT_BF16_LEN")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(16_400);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let prompt = synthetic_long_prompt(&assets, len);
    let target = crate::runtime_flags::prefill_resident_chunk_tokens();
    let chunk = len.div_ceil(len.div_ceil(target.max(1)));
    let mut rows = (0..len)
        .step_by(chunk)
        .flat_map(|start| [start.saturating_sub(1), start, start + chunk / 2])
        .chain(len.saturating_sub(4)..len)
        .filter(|&row| row < len)
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows.dedup();
    println!("{len} tokens: chunks of {chunk}, rows {rows:?}");
    let run = |nax: bool| {
        let mut executor = crate::MetalExecutor::new().expect("invariant: Metal device");
        executor.set_prefill_kv_bf16_store_min_rows_for_test(Some(0));
        executor.set_prefill_kv_bf16_store_sinks_for_test(true);
        let present = executor.keep_prefill_attn_nax_window_for_test(nax);
        println!("windowed NAX requested={nax}, pipeline present={present}");
        assert_eq!(present, nax, "windowed NAX missing (MPP? flag?)");
        let model = crate::load_causal_decoder_for_metal(&assets, &executor)
            .expect("invariant: flint-int4 loadable on Metal")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached");
        let started = std::time::Instant::now();
        let hidden = model
            .prefill_hidden_for_test(&prompt, Some(target))
            .expect("invariant: resident prefill")
            .expect("invariant: Metal resident prefill expected for flint");
        println!(
            "windowed NAX={nax}: prefill {len} tokens in {:.1?}",
            started.elapsed()
        );
        let logits = model
            .logits_of_hidden_rows_for_test(&hidden, &rows)
            .expect("invariant: prefill logits");
        drop(hidden);
        let tokens = model
            .generate_greedy_timed_with_options(&prompt, 16, &crate::GenerationOptions::default())
            .expect("invariant: resident generation")
            .tokens;
        (logits, tokens)
    };
    let (naive_logits, naive_tokens) = run(false);
    let (nax_logits, nax_tokens) = run(true);
    let (mut max, mut mean, mut argmax_ok) = (0.0_f32, 0.0_f32, 0_usize);
    for (row, (nax, naive)) in rows.iter().zip(nax_logits.iter().zip(&naive_logits)) {
        let gap = compare_rows(&format!("row {row}"), nax, naive);
        max = max.max(gap.max);
        mean = mean.max(gap.mean);
        argmax_ok += usize::from(gap.same_argmax);
    }
    println!(
        "windowed NAX vs naive drift over {} rows: max {max:.4}, worst mean {mean:.5}, argmax {argmax_ok}/{}",
        rows.len(),
        rows.len()
    );
    println!("greedy naive={naive_tokens:?} nax={nax_tokens:?}");
    assert!(max > 0.0, "identical logits: windowed NAX not run?");
    assert_eq!(nax_tokens, naive_tokens, "windowed NAX greedy != naive");
    assert_eq!(argmax_ok, rows.len(), "windowed NAX argmax diverges");
    // NOTE: Measured on 31 Oct 2026 (16,400 tokens, five chunks of 3280):
    // max 3.57 (row 9840), worst mean 0.34, argmax 18/18, greedy
    // identical. Bounds specific to this drift (bf16 against bf16), taken
    // from the f32 thresholds of the mlx oracle and not from the mlx bf16 bounds (17/2.6),
    // too wide to detect a regression of the window mask.
    assert!(max < MAX_GAP_F32, "max gap {max} ≥ {MAX_GAP_F32}");
    assert!(mean < MEAN_GAP_F32, "mean gap {mean} ≥ {MEAN_GAP_F32}");
}

// Own gap of mlx bf16 against mlx f32 on the flint oracle (see the f32
// thresholds above): wide guard on the drift of a prefill K/V stored in
// bf16, not a transferable budget.
#[cfg(gpu_metal)]
pub(super) const MAX_GAP_MLX_BF16: f32 = 17.0;
#[cfg(gpu_metal)]
pub(super) const MEAN_GAP_MLX_BF16: f32 = 2.6;

/// Grouped routed MoE (coop) against qmv on real flint-int4: synthetic
/// prompt of `SARAGOSSA_FLINT_COOP_LEN` tokens (16,384 by default),
/// logits at the chunk boundaries and middles, argmax and 16 greedy tokens.
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required; drift measurement, not a gate"]
fn flint_int4_moe_coop_matches_qmv() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("flint coop test skipped: set SARAGOSSA_FLINT_MODEL_DIR");
        return;
    };
    let len = std::env::var("SARAGOSSA_FLINT_COOP_LEN")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(16_384);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let prompt = synthetic_long_prompt(&assets, len);
    let target = crate::runtime_flags::prefill_resident_chunk_tokens();
    let chunk = len.div_ceil(len.div_ceil(target.max(1)));
    let mut rows = (0..len)
        .step_by(chunk)
        .flat_map(|start| [start.saturating_sub(1), start, start + chunk / 2])
        .chain(len.saturating_sub(4)..len)
        .filter(|&row| row < len)
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows.dedup();
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    let model = crate::load_causal_decoder_for_metal(&assets, &executor)
        .expect("invariant: flint-int4 loadable on Metal")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let run = |coop: bool| {
        crate::metal_backend::with_flint_moe_coop_override(coop, || {
            let started = std::time::Instant::now();
            let hidden = model
                .prefill_hidden_for_test(&prompt, Some(target))
                .expect("invariant: resident prefill")
                .expect("invariant: Metal resident prefill expected for flint");
            println!(
                "MoE coop={coop}: prefill {len} tokens in {:.1?}",
                started.elapsed()
            );
            let logits = model
                .logits_of_hidden_rows_for_test(&hidden, &rows)
                .expect("invariant: prefill logits");
            drop(hidden);
            let tokens = model
                .generate_greedy_timed_with_options(
                    &prompt,
                    16,
                    &crate::GenerationOptions::default(),
                )
                .expect("invariant: resident generation")
                .tokens;
            (logits, tokens)
        })
    };
    let (qmv_logits, qmv_tokens) = run(false);
    let (coop_logits, coop_tokens) = run(true);
    let (mut max, mut mean, mut argmax_ok) = (0.0_f32, 0.0_f32, 0_usize);
    for (row, (coop, qmv)) in rows.iter().zip(coop_logits.iter().zip(&qmv_logits)) {
        let gap = compare_rows(&format!("row {row}"), coop, qmv);
        max = max.max(gap.max);
        mean = mean.max(gap.mean);
        argmax_ok += usize::from(gap.same_argmax);
    }
    println!(
        "coop vs qmv MoE drift over {} rows: max {max:.4}, worst mean {mean:.5}, argmax {argmax_ok}/{}",
        rows.len(),
        rows.len()
    );
    println!("greedy qmv={qmv_tokens:?} coop={coop_tokens:?}");
    assert_eq!(coop_tokens, qmv_tokens, "greedy MoE coop != qmv");
    assert_eq!(argmax_ok, rows.len(), "coop MoE argmax diverges");
    // Measurement guard, not a quality budget (see MAX_GAP_MLX_BF16).
    assert!(max < MAX_GAP_MLX_BF16, "max gap {max} ≥ {MAX_GAP_MLX_BF16}");
    assert!(
        mean < MEAN_GAP_MLX_BF16,
        "mean gap {mean} ≥ {MEAN_GAP_MLX_BF16}"
    );
}

/// Tiled coop kernels against 16 × 32 on real flint-int4: synthetic
/// prompt of `SARAGOSSA_FLINT_COOP_LEN` tokens (16,384 by default),
/// bit-identical resident prefill hidden and 16 identical
/// greedy tokens. The counter proves the tiled variant serves every MoE layer.
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required"]
fn flint_int4_moe_coop_tiled_matches_16x32() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("flint tiled coop test skipped: set SARAGOSSA_FLINT_MODEL_DIR");
        return;
    };
    let len = std::env::var("SARAGOSSA_FLINT_COOP_LEN")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(16_384);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let prompt = synthetic_long_prompt(&assets, len);
    let target = crate::runtime_flags::prefill_resident_chunk_tokens();
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    let model = crate::load_causal_decoder_for_metal(&assets, &executor)
        .expect("invariant: flint-int4 loadable on Metal")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let run = |tiled: bool| {
        crate::metal_backend::with_flint_moe_coop_tiled_override(tiled, || {
            let before = crate::metal_backend::moe_coop_tiled_trace_for_test();
            let started = std::time::Instant::now();
            let hidden = model
                .prefill_hidden_for_test(&prompt, Some(target))
                .expect("invariant: resident prefill")
                .expect("invariant: Metal resident prefill expected for flint");
            let calls = crate::metal_backend::moe_coop_tiled_trace_for_test() - before;
            println!(
                "tiled MoE coop={tiled}: prefill {len} tokens in {:.1?}, {calls} tiled calls",
                started.elapsed()
            );
            let tokens = model
                .generate_greedy_timed_with_options(
                    &prompt,
                    16,
                    &crate::GenerationOptions::default(),
                )
                .expect("invariant: resident generation")
                .tokens;
            (hidden, calls, tokens)
        })
    };
    let (base, base_calls, base_tokens) = run(false);
    let (tiled, tiled_calls, tiled_tokens) = run(true);
    println!("greedy 16×32={base_tokens:?} tiled={tiled_tokens:?}");
    assert_eq!(base_calls, 0, "16×32: unexpected tiled calls");
    // 47 routed MoE layers, at least once each.
    assert!(tiled_calls >= 47, "tiled: only {tiled_calls} calls");
    assert_eq!(base.data().len(), tiled.data().len(), "hidden lengths");
    let same_bits = base
        .data()
        .iter()
        .zip(tiled.data())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(
        same_bits,
        "tiled hidden != 16×32: gap {}",
        max_gap(base.data(), tiled.data())
    );
    assert_eq!(tiled_tokens, base_tokens, "tiled greedy != 16×32");
}

/// NA u4 GEMM of the small flint projections (k/v, shared expert) against the
/// f32 qmv of the 2048 floor, on real flint-int4: prompt of
/// `SARAGOSSA_FLINT_SMALL_NAX_LEN` tokens (16,384 by default), text from
/// `SARAGOSSA_FLINT_SMALL_NAX_PROMPT` or synthetic, then
/// `SARAGOSSA_FLINT_SMALL_NAX_STEPS` greedy tokens (256 by default). The NA k/v
/// enter the cache: the logits drift is tracked at every step along
/// the qmv continuation. A greedy divergence is reported with
/// its margin and the noise of the qmv against itself; only the drift guard
/// (mlx bf16 against f32 bounds) fails the test.
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required; drift measurement, not a gate"]
fn flint_int4_small_nax_gemm_greedy_matches_qmv() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("flint small NAX test skipped: set SARAGOSSA_FLINT_MODEL_DIR");
        return;
    };
    // The prefix cache would hand the second run the state of the first: both
    // greedy runs would share the qmv K/V and be identical by construction.
    assert!(
        !crate::runtime_flags::prefix_cache_enabled(),
        "run with SARAGOSSA_RUST_PREFIX_CACHE=0"
    );
    let env_usize = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(default)
    };
    let len = env_usize("SARAGOSSA_FLINT_SMALL_NAX_LEN", 16_384);
    let steps = env_usize("SARAGOSSA_FLINT_SMALL_NAX_STEPS", 256);
    // 1024 isolates the shared expert (the 2048→512 k/v stay on the qmv).
    let nax_min_dim = env_usize("SARAGOSSA_FLINT_SMALL_NAX_MIN_DIM", 512);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let prompt = match std::env::var_os("SARAGOSSA_FLINT_SMALL_NAX_PROMPT") {
        Some(path) => {
            let text = std::fs::read_to_string(path).expect("invariant: prompt readable");
            let ids = assets
                .tokenizer
                .encode(&text)
                .expect("invariant: tokenization");
            assert!(ids.len() >= len, "prompt of {} tokens < {len}", ids.len());
            ids[..len].iter().map(|&id| id as usize).collect::<Vec<_>>()
        }
        None => synthetic_long_prompt(&assets, len),
    };
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    let model = crate::load_causal_decoder_for_metal(&assets, &executor)
        .expect("invariant: flint-int4 loadable on Metal")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let target = crate::runtime_flags::prefill_resident_chunk_tokens();
    let greedy = |min_dim: usize| {
        crate::metal_backend::with_qmm_na_u4_min_dim_override(min_dim, || {
            let output = model
                .generate_greedy_timed_with_options(
                    &prompt,
                    steps,
                    &crate::GenerationOptions::default(),
                )
                .expect("invariant: resident generation");
            println!(
                "floor {min_dim}: prefill {len} tokens in {:.1?}, {} tokens, start {:?}",
                output.timings.prefill,
                output.tokens.len(),
                &output.tokens[..output.tokens.len().min(8)]
            );
            output.tokens
        })
    };
    // Logits of the last prompt rank then of each forced step: row `i`
    // predicts token `i` of the continuation.
    let forced_rows = |min_dim: usize, forced: &[usize]| {
        crate::metal_backend::with_qmm_na_u4_min_dim_override(min_dim, || {
            let hidden = model
                .prefill_hidden_for_test(&prompt, Some(target))
                .expect("invariant: resident prefill")
                .expect("invariant: Metal resident prefill expected for flint");
            let mut rows = model
                .logits_of_hidden_rows_for_test(&hidden, &[len - 1])
                .expect("invariant: prefill logits");
            drop(hidden);
            rows.extend(
                model
                    .resident_forced_logits_for_test(&prompt, forced, false)
                    .expect("invariant: resident logits"),
            );
            rows
        })
    };
    let qmv_tokens = greedy(2048);
    let nax_tokens = greedy(nax_min_dim);
    let forced = &qmv_tokens[..qmv_tokens.len().saturating_sub(1)];
    let qmv_rows = forced_rows(2048, forced);
    let nax_rows = forced_rows(nax_min_dim, forced);
    let (mut max, mut mean, mut argmax_ok) = (0.0_f32, 0.0_f32, 0_usize);
    let mut step_gaps = Vec::with_capacity(qmv_rows.len());
    for (step, (nax, qmv)) in nax_rows.iter().zip(&qmv_rows).enumerate() {
        // `f32::max` ignores NaN: an invalid row would pass for a
        // zero gap in the reductions below.
        assert!(
            nax.iter().chain(qmv).all(|value| value.is_finite()),
            "non-finite logits at step {step}"
        );
        let len = qmv.len() as f32;
        let shift = nax.iter().zip(qmv).map(|(a, b)| a - b).sum::<f32>() / len;
        let centered = nax.iter().zip(qmv).map(|(a, b)| (a - b - shift).abs());
        let row_max = centered.clone().fold(0.0_f32, f32::max);
        max = max.max(row_max);
        mean = mean.max(centered.sum::<f32>() / len);
        argmax_ok += usize::from(argmax(nax) == argmax(qmv));
        step_gaps.push(row_max);
    }
    println!(
        "NA vs qmv drift over {} forced steps: max {max:.4}, worst mean {mean:.5}, argmax {argmax_ok}/{}",
        qmv_rows.len(),
        qmv_rows.len()
    );
    // Diagnostic, not an activation criterion: on a long prompt, the first
    // token can be a near-tie that any change of f32 reduction
    // order settles differently. The noise of the qmv against itself, with
    // prefill chunks half the size, locates the divergence.
    assert_eq!(qmv_tokens.len(), steps, "qmv greedy cut short");
    assert_eq!(nax_tokens.len(), steps, "NA greedy cut short");
    let qmv_half = crate::metal_backend::with_qmm_na_u4_min_dim_override(2048, || {
        let hidden = model
            .prefill_hidden_for_test(&prompt, Some((target / 2).max(512)))
            .expect("invariant: resident prefill")
            .expect("invariant: Metal resident prefill expected for flint");
        model
            .logits_of_hidden_rows_for_test(&hidden, &[len - 1])
            .expect("invariant: prefill logits")
            .remove(0)
    });
    let noise = centered_max_gap(&qmv_half, &qmv_rows[0]);
    println!(
        "qmv noise at step 0 (chunks {target} against {}): max {noise:.5}, argmax {:?} / {:?}",
        (target / 2).max(512),
        argmax(&qmv_rows[0]),
        argmax(&qmv_half)
    );
    match qmv_tokens.iter().zip(&nax_tokens).position(|(a, b)| a != b) {
        None => println!("greedy {steps} tokens compared, identical NA/qmv"),
        Some(step) => {
            let row = &qmv_rows[step];
            println!(
                "first divergence at step {step}: qmv {} / NA {}, qmv margin {:.5}, step drift {:.5}",
                qmv_tokens[step],
                nax_tokens[step],
                row[qmv_tokens[step]] - row[nax_tokens[step]],
                step_gaps[step]
            );
        }
    }
    // Measurement guard, not a quality budget (see MAX_GAP_MLX_BF16).
    assert!(max < MAX_GAP_MLX_BF16, "max gap {max} ≥ {MAX_GAP_MLX_BF16}");
    assert!(
        mean < MEAN_GAP_MLX_BF16,
        "mean gap {mean} ≥ {MEAN_GAP_MLX_BF16}"
    );
}

/// Max gap between two logits rows, after removing the mean offset.
#[cfg(gpu_metal)]
pub(super) fn centered_max_gap(a: &[f32], b: &[f32]) -> f32 {
    let shift = a.iter().zip(b).map(|(x, y)| x - y).sum::<f32>() / b.len() as f32;
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y - shift).abs())
        .fold(0.0_f32, f32::max)
}

/// Unnormalized hidden of the CPU per-op prefill then of the Metal resident prefill, and
/// their durations.
#[cfg(gpu_metal)]
fn timed_prefills(
    model: &CausalDecoder,
    prompt: &[usize],
) -> (Tensor, Tensor, std::time::Duration, std::time::Duration) {
    let started = std::time::Instant::now();
    let cpu = model
        .prefill_hidden_for_test(prompt, None)
        .expect("invariant: prefill per-op");
    let cpu_time = started.elapsed();
    let started = std::time::Instant::now();
    let metal = model
        .prefill_hidden_for_test(
            prompt,
            Some(crate::runtime_flags::prefill_resident_chunk_tokens()),
        )
        .expect("invariant: resident prefill");
    let metal_time = started.elapsed();
    let metal = metal.expect("invariant: Metal resident prefill expected for flint");
    (
        cpu.expect("invariant: hidden per-op"),
        metal,
        cpu_time,
        metal_time,
    )
}

/// Deterministic synthetic text, tokenized and truncated to `len` tokens.
#[cfg(gpu_metal)]
pub(super) fn synthetic_long_prompt(assets: &ModelAssets, len: usize) -> Vec<usize> {
    const SUBJECTS: [&str; 5] = [
        "The engineer",
        "A small robot",
        "The archive",
        "Our team",
        "The river",
    ];
    const VERBS: [&str; 5] = ["records", "inspects", "rewrites", "measures", "follows"];
    const OBJECTS: [&str; 5] = [
        "the cache layout",
        "a sliding window",
        "every expert route",
        "the attention sink",
        "an old ledger",
    ];
    let mut text = String::new();
    let mut index = 0_usize;
    loop {
        text.push_str(&format!(
            "{} {} {} on day {}, then writes note {} about it.\n",
            SUBJECTS[index % 5],
            VERBS[(index / 5) % 5],
            OBJECTS[(index / 25) % 5],
            index % 31,
            index * 7 % 101
        ));
        index += 1;
        let ids = assets
            .tokenizer
            .encode(&text)
            .expect("invariant: tokenization");
        if ids.len() >= len {
            return ids[..len].iter().map(|&id| id as usize).collect();
        }
    }
}

#[cfg(gpu_metal)]
fn resident_decode_steps() -> usize {
    crate::decoder::resident_decode_steps_for_test()
}

/// K/V of the sliding layers bounded to the window on real flint-int4 against
/// the full K/V of the kill-switch, in f32 then in bf16 (forced storage): prompt
/// of `SARAGOSSA_FLINT_BF16_LEN` tokens (16,400 by default, five chunks),
/// hidden of all positions and 16 bit-identical greedy tokens, sliding
/// layers reduced to their window. Only one copy of the weights at a time.
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required"]
fn flint_int4_window_kv_matches_full_kv() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("flint window test skipped: set SARAGOSSA_FLINT_MODEL_DIR");
        return;
    };
    let len = std::env::var("SARAGOSSA_FLINT_BF16_LEN")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(16_400);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let prompt = synthetic_long_prompt(&assets, len);
    let chunk = crate::runtime_flags::prefill_resident_chunk_tokens();
    let run = |window: bool, bf16: bool| {
        let mut executor = crate::MetalExecutor::new().expect("invariant: Metal device");
        executor.set_prefill_window_kv_for_test(window);
        executor.set_prefill_kv_bf16_store_min_rows_for_test(bf16.then_some(0));
        executor.set_prefill_kv_bf16_store_sinks_for_test(bf16);
        let model = crate::load_causal_decoder_for_metal(&assets, &executor)
            .expect("invariant: flint-int4 loadable on Metal")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached");
        let started = std::time::Instant::now();
        let hidden = model
            .prefill_hidden_for_test(&prompt, Some(chunk))
            .expect("invariant: resident prefill")
            .expect("invariant: Metal resident prefill expected for flint");
        let hidden = hidden
            .data()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        let state = model
            .prefill_prompt_state_uncached(&prompt)
            .expect("invariant: resident prefill");
        let rows = state.kv_rows_for_test();
        let tokens = model
            .generate_greedy_timed_from_prompt_state_with_options(
                state,
                std::time::Duration::ZERO,
                16,
                &crate::GenerationOptions::default(),
            )
            .expect("invariant: resident generation")
            .tokens;
        println!(
            "window={window} bf16={bf16}: {:.1?}, greedy {tokens:?}",
            started.elapsed()
        );
        (hidden, rows, tokens)
    };
    for bf16 in [false, true] {
        let (window_hidden, window_rows, window_tokens) = run(true, bf16);
        let (full_hidden, full_rows, full_tokens) = run(false, bf16);
        let bounded = window_rows
            .iter()
            .filter(|(_, stored)| *stored == 513)
            .count();
        println!(
            "bf16={bf16}: {bounded}/{} layers reduced to 513 rows",
            window_rows.len()
        );
        assert!(
            bounded > 0
                && full_rows
                    .iter()
                    .all(|&(base, stored)| (base, stored) == (0, len))
        );
        assert!(window_rows
            .iter()
            .all(|&(base, stored)| base + stored == len && (base == 0 || stored == 513)));
        assert!(
            window_hidden == full_hidden,
            "bf16={bf16}: bounded K/V hidden != full K/V"
        );
        assert_eq!(window_tokens, full_tokens, "bf16={bf16}: greedy");
    }
}

/// Adoption of the real flint-int4 bf16 K/V by the decode arena: prompt of
/// `SARAGOSSA_FLINT_BF16_LEN` tokens (16,400 by default, beyond the bf16
/// storage and arena thresholds), flint flag forced, 16 greedy tokens identical
/// to the copy seeding and reserve held by the arena for all layers.
#[cfg(gpu_metal)]
#[test]
#[ignore = "real flint-int4 weights (22.6 GB) required"]
fn flint_int4_arena_adopts_prefill_kv_bf16() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_FLINT_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("flint adoption test skipped: set SARAGOSSA_FLINT_MODEL_DIR");
        return;
    };
    let len = std::env::var("SARAGOSSA_FLINT_BF16_LEN")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(16_400);
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets flint");
    let prompt = synthetic_long_prompt(&assets, len);
    let mut executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    executor.set_prefill_kv_bf16_store_min_rows_for_test(Some(0));
    executor.set_prefill_kv_bf16_store_sinks_for_test(true);
    // Sliding layers bounded to their window: tail copied, adoption
    // of all layers exists only under the kill-switch.
    executor.set_prefill_window_kv_for_test(false);
    let model = crate::load_causal_decoder_for_metal(&assets, &executor)
        .expect("invariant: flint-int4 loadable on Metal")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let chunk = crate::runtime_flags::prefill_resident_chunk_tokens();
    let started = std::time::Instant::now();
    let (copied, tokens, adopted) = model.decode_with_and_without_adoption_for_test(
        &prompt,
        chunk,
        16,
        &crate::GenerationOptions::default(),
    );
    println!(
        "{len} tokens in {:.1?}: copy {copied:?}, adoption {tokens:?}",
        started.elapsed()
    );
    assert!(
        adopted.iter().all(|&adopted| adopted),
        "arena without adoption of the real flint-int4 bf16 K/V: {adopted:?}"
    );
    assert_eq!(tokens, copied, "adopted greedy != copy seeding");
}

/// Full-vocabulary reference without external weights, through the real resident decode.
#[cfg(all(gpu_metal, feature = "devtools"))]
#[test]
#[ignore = "requires a Metal device; run by gpu-synthetic.yml"]
fn synthetic_flint_kl_reference_roundtrip() {
    let cpu = load(flint_tensors(true)).expect("invariant: synthetic flint");
    let dir = tempfile::tempdir().expect("invariant: temporary directory");
    assert!(crate::devtools::kl_ref::record(&cpu, &[1, 2, 3], 4, &dir.path().join("cpu")).is_err());
    assert!(!dir.path().join("cpu").exists());
    let gpu = load(flint_tensors(true))
        .expect("invariant: synthetic flint")
        .with_metal_runtime()
        .expect("invariant: Metal required");
    // Oracle independent of the first projection: same resident hidden,
    // but norm and lm_head computed on CPU with the synthetic weights.
    let (cache, hidden) = gpu
        .resident_reference_start(&[1], 1, false)
        .expect("invariant: resident prefill");
    let projected = gpu
        .resident_reference_initial_logits(&cache, &hidden)
        .expect("invariant: resident projection");
    let norm = crate::Tensor::row(vec![1.0; HIDDEN]).expect("invariant: synthetic norm");
    let state =
        crate::rms_norm(&hidden, &norm, flint_config().rms_norm_eps).expect("invariant: CPU norm");
    let oracle = cpu
        .logits_from_final_state(&state)
        .expect("invariant: CPU projection");
    assert_eq!(projected.len(), VOCAB);
    for (&got, &want) in projected.iter().zip(oracle.data()) {
        assert!(
            (got - want).abs() < 1e-4,
            "initial projection: {got} != {want}"
        );
    }
    let err = gpu
        .resident_reference_initial_logits(&gpu.empty_cache(), &hidden)
        .expect_err("invariant: resident arena required");
    assert!(
        err.to_string().contains("without a resident arena"),
        "{err}"
    );
    drop(cache);
    for (i, (prompt, n)) in [(&[1][..], 1), (&[1][..], 4), (&[1, 2, 3][..], 4)]
        .iter()
        .enumerate()
    {
        let path = dir.path().join(format!("reference-{i}"));
        let steps = resident_decode_steps();
        let counts = gpu.resident_reference_counts_for_test();
        crate::devtools::kl_ref::record(&gpu, prompt, *n, &path)
            .expect("invariant: resident record");
        assert_eq!(resident_decode_steps() - steps, n - 1);
        assert_eq!(
            gpu.resident_reference_counts_for_test(),
            (counts.0 + 1, counts.1 + 1)
        );
        let result =
            crate::devtools::kl_ref::compare(&gpu, &path).expect("invariant: resident compare");
        assert_eq!(resident_decode_steps() - steps, 2 * (n - 1));
        assert_eq!(
            gpu.resident_reference_counts_for_test(),
            (counts.0 + 2, counts.1 + 2)
        );
        assert_eq!(result.n, *n);
        assert_eq!(result.vocab, VOCAB);
        assert_eq!(result.kl_mean, 0.0);
        assert_eq!(result.kl_max, 0.0);
        assert_eq!(result.top1_agreement, 1.0);
        assert_eq!(result.forced_delta_p_mean, 0.0);
        assert_eq!(result.forced_abs_delta_p_mean, 0.0);
        assert_eq!(result.mean_abs_delta_p, 0.0);
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(path.join("ref.json")).expect("invariant: metadata written"),
        )
        .expect("invariant: reference JSON");
        let greedy = gpu
            .generate_greedy(prompt, *n)
            .expect("invariant: engine greedy");
        assert_eq!(meta["forced_ids"], serde_json::json!(greedy));

        // Even after the greedy (which can fill the prefix cache), both
        // KL modes refuse the non-resident prefill, n=1 included.
        let before = gpu.resident_reference_counts_for_test();
        let refused = dir.path().join(format!("refused-{i}"));
        crate::runtime_flags::with_prefill_resident_override(false, || {
            let err = crate::devtools::kl_ref::record(&gpu, prompt, *n, &refused)
                .expect_err("invariant: resident prefill required at record time");
            assert!(
                err.to_string()
                    .contains("resident prefill unavailable for KL"),
                "{err}"
            );
            let err = crate::devtools::kl_ref::compare(&gpu, &path)
                .expect_err("invariant: resident prefill required at compare time");
            assert!(
                err.to_string()
                    .contains("resident prefill unavailable for KL"),
                "{err}"
            );
        });
        assert!(!refused.exists());
        assert_eq!(gpu.resident_reference_counts_for_test(), before);
    }
}
