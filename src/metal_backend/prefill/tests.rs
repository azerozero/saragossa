use super::*;

#[test]
fn prefill_kv_reserve_bounds_growth_without_trimming_hint() {
    for (seq, hint, ctx, expected) in [
        (261_200, 512, Some(262_144), 944),
        (262_144, 512, Some(262_144), 512),
        (270_000, 512, Some(262_144), 512),
        (1024, 1000, Some(262_144), 1128),
        (261_200, 4096, Some(262_144), 4096),
        (262_144, 0, Some(262_144), 256),
        (261_200, 512, None, 33_162),
        (1024, 0, None, 384),
        (usize::MAX, 512, Some(262_144), 512),
        (1024, usize::MAX, None, usize::MAX),
    ] {
        assert_eq!(
            resident::prefill_kv_fresh_reserve(seq, hint, ctx),
            expected,
            "seq={seq}, hint={hint}, ctx={ctx:?}"
        );
    }
}

pub(super) fn test_executor() -> Result<Option<MetalExecutor>> {
    match MetalExecutor::new() {
        Ok(executor) => Ok(Some(executor)),
        Err(InferError::Metal(message)) if message.contains("no Metal device") => Ok(None),
        Err(error) => Err(error),
    }
}

fn deterministic_value(seed: usize, index: usize, scale: f32) -> f32 {
    let mixed = seed
        .wrapping_mul(97)
        .wrapping_add(index.wrapping_mul(37))
        .wrapping_add(index.wrapping_mul(index).wrapping_mul(11));
    let centered = (mixed % 257) as f32 - 128.0;
    centered * scale / 128.0
}

pub(super) fn deterministic_tensor(
    rows: usize,
    cols: usize,
    seed: usize,
    scale: f32,
) -> Result<Tensor> {
    Tensor::from_vec(
        vec![rows, cols],
        (0..rows * cols)
            .map(|index| deterministic_value(seed, index, scale))
            .collect(),
    )
}

pub(super) fn deterministic_norm(dim: usize, seed: usize) -> Result<Tensor> {
    Tensor::from_vec(
        vec![dim],
        (0..dim)
            .map(|index| 0.9 + deterministic_value(seed, index, 0.12))
            .collect(),
    )
}

fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    f32::from_bits(((bits + rounding) >> 16) << 16)
}

fn deterministic_affine_weight(
    rows: usize,
    cols: usize,
    seed: usize,
    scale: f32,
) -> Result<AffineQuantizedTensor> {
    const BITS: usize = 8;
    const VALUES_PER_WORD: usize = 32 / BITS;
    if !cols.is_multiple_of(VALUES_PER_WORD) {
        return Err(InferError::Dimension(format!(
            "affine fixture cols={cols} not a multiple of {VALUES_PER_WORD}"
        )));
    }
    let packed_cols = cols / VALUES_PER_WORD;
    let mut packed = Vec::with_capacity(rows * packed_cols);
    for row in 0..rows {
        for word in 0..packed_cols {
            let mut value = 0_u32;
            for lane in 0..VALUES_PER_WORD {
                let column = word * VALUES_PER_WORD + lane;
                let quant = ((seed + row * 17 + column * 31 + lane * 7) % 23 + 3) as u32;
                value |= quant << (lane * BITS);
            }
            packed.push(value);
        }
    }
    let scales = Tensor::from_vec(
        vec![rows, 1],
        (0..rows)
            .map(|index| bf16_round(scale * (0.7 + ((seed + index) % 5) as f32 * 0.05)))
            .collect(),
    )?;
    let biases = Tensor::from_vec(
        vec![rows, 1],
        (0..rows)
            .map(|index| bf16_round(deterministic_value(seed + 97, index, scale * 3.0)))
            .collect(),
    )?;
    AffineQuantizedTensor::new(&[rows, packed_cols], packed, scales, biases, cols, BITS)
}

fn deterministic_gemma_experts(
    count: usize,
    hidden: usize,
    inter: usize,
    seed: usize,
) -> Result<Vec<GatedMlp>> {
    let mut experts = Vec::with_capacity(count);
    for expert in 0..count {
        let gate = deterministic_affine_weight(inter, hidden, seed + expert * 101 + 1, 0.0035)?;
        let up = deterministic_affine_weight(inter, hidden, seed + expert * 101 + 17, 0.003)?;
        let down = deterministic_affine_weight(hidden, inter, seed + expert * 101 + 41, 0.0025)?;
        experts.push(
            GatedMlp::new(
                Linear::new_quantized(gate, None)?,
                Linear::new_quantized(up, None)?,
                Linear::new_quantized(down, None)?,
            )
            .with_activation(crate::Activation::GeluTanh),
        );
    }
    Ok(experts)
}

fn deterministic_qwen_experts(
    count: usize,
    hidden: usize,
    inter: usize,
    seed: usize,
) -> Result<Vec<GatedMlp>> {
    let mut experts = Vec::with_capacity(count);
    for expert in 0..count {
        let gate = deterministic_affine_weight(inter, hidden, seed + expert * 101 + 1, 0.0035)?;
        let up = deterministic_affine_weight(inter, hidden, seed + expert * 101 + 17, 0.003)?;
        let down = deterministic_affine_weight(hidden, inter, seed + expert * 101 + 41, 0.0025)?;
        experts.push(GatedMlp::new(
            Linear::new_quantized(gate, None)?,
            Linear::new_quantized(up, None)?,
            Linear::new_quantized(down, None)?,
        ));
    }
    Ok(experts)
}

fn zero_linear(rows: usize, cols: usize) -> Result<Linear> {
    Linear::new(Tensor::zeros(vec![rows, cols])?, None)
}

/// K or V of a prefill cache as a `[rows, kv_dim]` tensor, shared view or
/// re-read copy.
fn kv_tensor(rows: &PrefillKvRows, kv_dim: usize) -> Result<Tensor> {
    // K/V stored in bf16: widened, values exact to the rounding.
    let data = rows.segment().as_f32().into_owned();
    Tensor::from_vec(vec![data.len() / kv_dim.max(1), kv_dim], data)
}

/// Prefill caches with K/V as tensors, for the oracle comparisons.
enum TestCache<'a> {
    Full {
        key: Tensor,
        value: Tensor,
    },
    Linear {
        state: &'a LinearAttentionMetalState,
    },
}

fn test_caches(caches: &[PrefillResidentLayerCache]) -> Result<Vec<TestCache<'_>>> {
    caches
        .iter()
        .map(|cache| match cache {
            PrefillResidentLayerCache::Full {
                key, value, kv_dim, ..
            } => Ok(TestCache::Full {
                key: kv_tensor(key, *kv_dim)?,
                value: kv_tensor(value, *kv_dim)?,
            }),
            PrefillResidentLayerCache::Linear { state } => Ok(TestCache::Linear { state }),
        })
        .collect()
}

fn full_cache(caches: &[PrefillResidentLayerCache]) -> Result<(Tensor, Tensor)> {
    match caches {
        [PrefillResidentLayerCache::Full {
            key, value, kv_dim, ..
        }] => Ok((kv_tensor(key, *kv_dim)?, kv_tensor(value, *kv_dim)?)),
        _ => Err(InferError::Dimension(format!(
            "prefill oracle expects a single full cache, got {}",
            caches.len()
        ))),
    }
}

pub(super) fn assert_bit_exact(actual: &Tensor, expected: &Tensor, label: &str) {
    assert_eq!(
        actual.shape(),
        expected.shape(),
        "{label}: different shapes"
    );
    for (index, (&actual, &expected)) in actual.data().iter().zip(expected.data()).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{label}[{index}] actual={actual} expected={expected}"
        );
    }
}

#[test]
fn legacy_prefill_comparison_diagnostics() -> Result<()> {
    use crate::oracle::assert_panics_with;
    let expected = Tensor::from_vec(vec![2], vec![0.0, 0.0])?;
    for value in [2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let actual = Tensor::from_vec(vec![2], vec![0.0, value])?;
        assert_panics_with(
            &format!("prefill[1] actual={value} expected=0 tolerance=0.1"),
            || {
                assert_close(&actual, &expected, 0.1, "prefill");
            },
        );
        assert_panics_with(
            &format!("prefill[1] actual=0 expected={value} tolerance=0.1"),
            || {
                assert_close(&expected, &actual, 0.1, "prefill");
            },
        );
    }
    let actual = Tensor::from_vec(vec![1, 2], vec![f32::NAN, 0.0])?;
    assert_panics_with(
        "assertion `left == right` failed: prefill: different shapes\n  left: [1, 2]\n right: [2]",
        || assert_close(&actual, &expected, 0.1, "prefill"),
    );
    let actual = Tensor::from_vec(vec![2], vec![0.0, f32::INFINITY])?;
    assert_close(&actual, &expected, f32::INFINITY, "prefill");
    Ok(())
}

fn assert_close(actual: &Tensor, expected: &Tensor, tolerance: f32, label: &str) {
    assert_eq!(
        actual.shape(),
        expected.shape(),
        "{label}: different shapes"
    );
    for (index, (&actual, &expected)) in actual.data().iter().zip(expected.data()).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label}[{index}] actual={actual} expected={expected} tolerance={tolerance}"
        );
    }
}

/// The resident batched Gemma dense tail reproduces its CPU reference row by row.
#[test]
fn gemma_dense_tail_prefill_resident_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 264;
    const HIDDEN: usize = 16;
    const INTER: usize = 24;
    const EPS: f32 = 1.0e-6;
    const LAYER_SCALE: f32 = 0.95;

    let hidden = deterministic_tensor(SEQ, HIDDEN, 7, 1.7)?;
    let pre_norm = deterministic_norm(HIDDEN, 19)?;
    let post_norm = deterministic_norm(HIDDEN, 31)?;
    let gate_proj = Linear::new(deterministic_tensor(INTER, HIDDEN, 43, 0.09)?, None)?;
    let up_proj = Linear::new(deterministic_tensor(INTER, HIDDEN, 59, 0.08)?, None)?;
    let down_proj = Linear::new(deterministic_tensor(HIDDEN, INTER, 71, 0.07)?, None)?;
    let layer_scalar = Tensor::from_vec(vec![1], vec![LAYER_SCALE])?;

    let ffn_input = crate::rms_norm(&hidden, &pre_norm, EPS)?;
    let gate = gate_proj.forward(&ffn_input)?;
    let up = up_proj.forward(&ffn_input)?;
    let geglu = crate::gelu_tanh(&gate).mul_elementwise(&up)?;
    let down = down_proj.forward(&geglu)?;
    let ffn_normed = crate::rms_norm(&down, &post_norm, EPS)?;
    let oracle = hidden.add(&ffn_normed)?.map(|value| value * LAYER_SCALE);

    let gpu = executor.gemma_dense_tail_prefill_resident(
        &hidden,
        PrefillMoeTail::GemmaDense {
            gate_proj: &gate_proj,
            up_proj: &up_proj,
            down_proj: &down_proj,
            pre_feedforward_norm: &pre_norm,
            post_feedforward_norm: &post_norm,
            layer_scalar: Some(&layer_scalar),
            inter_dim: INTER,
        },
        EPS,
    )?;

    // Documented near-tie: the per-op oracle keeps RMSNorm and gelu_tanh on the CPU,
    // while this resident brick evaluates them in Metal (per-threadgroup reductions
    // + fast-math `tanh`). The expected gaps stay at the ULP level.
    let tolerance = 2.0e-5;
    for row in 0..SEQ {
        let actual = gpu.row_slice(row)?;
        let expected = oracle.row_slice(row)?;
        for (column, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "row={row} column={column} GPU={actual} CPU={expected} tolerance={tolerance}"
            );
        }
    }
    Ok(())
}

/// The batched Gemma parallel tail reproduces the five norms and the CPU residual.
#[test]
fn gemma_parallel_tail_prefill_resident_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 264;
    const HIDDEN: usize = 16;
    const DENSE_INTER: usize = 24;
    const MOE_INTER: usize = 16;
    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const EPS: f32 = 1.0e-6;
    const LAYER_SCALE: f32 = 0.95;

    let hidden = deterministic_tensor(SEQ, HIDDEN, 103, 1.3)?;
    let pre_ffn = deterministic_norm(HIDDEN, 109)?;
    let post_ffn_1 = deterministic_norm(HIDDEN, 127)?;
    let pre_ffn_2 = deterministic_norm(HIDDEN, 149)?;
    let post_ffn_2 = deterministic_norm(HIDDEN, 163)?;
    let post_ffn = deterministic_norm(HIDDEN, 181)?;
    let router_norm = deterministic_norm(HIDDEN, 191)?;
    let per_expert_scale = Tensor::from_vec(vec![EXPERTS], vec![0.85, 1.1, 0.7, 1.25])?;
    let dense_gate = Linear::new(deterministic_tensor(DENSE_INTER, HIDDEN, 197, 0.08)?, None)?;
    let dense_up = Linear::new(deterministic_tensor(DENSE_INTER, HIDDEN, 211, 0.07)?, None)?;
    let dense_down = Linear::new(deterministic_tensor(HIDDEN, DENSE_INTER, 223, 0.06)?, None)?;
    let router = Linear::new(deterministic_tensor(EXPERTS, HIDDEN, 239, 0.19)?, None)?;
    let experts = deterministic_gemma_experts(EXPERTS, HIDDEN, MOE_INTER, 251)?;
    let layer_scalar = Tensor::from_vec(vec![1], vec![LAYER_SCALE])?;

    let dense_input = crate::rms_norm(&hidden, &pre_ffn, EPS)?;
    let dense_gate_out = dense_gate.forward(&dense_input)?;
    let dense_up_out = dense_up.forward(&dense_input)?;
    let dense_geglu = crate::gelu_tanh(&dense_gate_out).mul_elementwise(&dense_up_out)?;
    let dense_raw = dense_down.forward(&dense_geglu)?;
    let dense_out = crate::rms_norm(&dense_raw, &post_ffn_1, EPS)?;
    let moe_input = crate::rms_norm(&hidden, &pre_ffn_2, EPS)?;
    let moe = crate::MoeMlp::new(router.clone(), experts.clone(), None, None, TOP_K)?
        .with_router_norm(router_norm.clone(), EPS)
        .with_per_expert_scale(per_expert_scale.clone());
    let moe_raw =
        moe.forward_with_router_source(&moe_input, &hidden, crate::ForwardRuntime::cpu())?;
    let moe_out = crate::rms_norm(&moe_raw, &post_ffn_2, EPS)?;
    let ffn_out = dense_out.add(&moe_out)?;
    let ffn_normed = crate::rms_norm(&ffn_out, &post_ffn, EPS)?;
    let oracle = hidden.add(&ffn_normed)?.map(|value| value * LAYER_SCALE);

    let gpu = executor.gemma_parallel_tail_prefill_resident(
        &hidden,
        PrefillMoeTail::GemmaParallel {
            dense_gate_proj: &dense_gate,
            dense_up_proj: &dense_up,
            dense_down_proj: &dense_down,
            pre_feedforward_norm: &pre_ffn,
            post_feedforward_norm_1: &post_ffn_1,
            router: &router,
            experts: &experts,
            top_k: TOP_K,
            router_norm: Some((&router_norm, EPS)),
            per_expert_scale: Some(&per_expert_scale),
            pre_feedforward_norm_2: &pre_ffn_2,
            post_feedforward_norm_2: &post_ffn_2,
            post_feedforward_norm: &post_ffn,
            layer_scalar: Some(&layer_scalar),
            dense_inter_dim: DENSE_INTER,
        },
        EPS,
    )?;

    let tolerance = 2.0e-5;
    for row in 0..SEQ {
        let actual = gpu.row_slice(row)?;
        let expected = oracle.row_slice(row)?;
        for (column, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "row={row} column={column} GPU={actual} CPU={expected} tolerance={tolerance}"
            );
        }
    }
    Ok(())
}

/// The batched Gemma 4 global attention reproduces the full CPU path.
#[test]
fn gemma_global_attention_prefill_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 264;
    const HIDDEN: usize = 64;
    const HEAD_DIM: usize = 512;
    const ROPE_DIMS: usize = HEAD_DIM / 4;
    const EPS: f32 = 1.0e-6;

    let input = deterministic_tensor(SEQ, HIDDEN, 307, 0.18)?;
    let input_norm = deterministic_norm(HIDDEN, 311)?;
    let post_norm = deterministic_norm(HIDDEN, 313)?;
    let q_norm = deterministic_norm(HEAD_DIM, 317)?;
    let k_norm = deterministic_norm(HEAD_DIM, 331)?;
    let q_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 337, 0.025)?, None)?;
    let k_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 347, 0.023)?, None)?;
    let o_proj = Linear::new(deterministic_tensor(HIDDEN, HEAD_DIM, 349, 0.018)?, None)?;
    let dense_gate = zero_linear(8, HIDDEN)?;
    let dense_up = zero_linear(8, HIDDEN)?;
    let dense_down = zero_linear(HIDDEN, 8)?;
    let spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 1,
        kv_heads: 1,
        head_dim: HEAD_DIM,
        rope_dims: ROPE_DIMS,
        rope_frequency_dim: HEAD_DIM,
        rope_theta: 1_000_000.0,
        attn_scalar: 256.0,
        window: None,
        k_eq_v: true,
        value_norm: true,
        eps: EPS,
    };
    let layer = PrefillMoeLayer {
        input_norm: &input_norm,
        attention: PrefillAttentionLayer::Full {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &k_proj,
            o_proj: &o_proj,
            q_norm: &q_norm,
            k_norm: &k_norm,
            gated: false,
            sinks: None,
        },
        attention_spec: spec,
        post_norm: &post_norm,
        post_norm_before_residual: true,
        tail: PrefillMoeTail::Dense {
            gate_proj: &dense_gate,
            up_proj: &dense_up,
            down_proj: &dense_down,
        },
    };

    let normed = crate::rms_norm(&input, &input_norm, EPS)?;
    let q_raw = q_proj.forward(&normed)?;
    let k_raw = k_proj.forward(&normed)?;
    let (_, expected_key, expected_value, context) =
        crate::decoder::gemma_global_attention_prefill_oracle(
            &q_raw,
            &k_raw,
            &k_raw,
            &q_norm,
            &k_norm,
            crate::decoder::GemmaGlobalAttentionOracleSpec {
                q_heads: spec.q_heads,
                kv_heads: spec.kv_heads,
                head_dim: spec.head_dim,
                rope_dims: spec.rope_dims,
                rope_theta: spec.rope_theta,
                attn_scalar: spec.attn_scalar,
                eps: spec.eps,
                value_norm: spec.value_norm,
                window: None,
            },
        )?;
    let attention_output = o_proj.forward(&context)?;
    let expected = input.add(&crate::rms_norm(&attention_output, &post_norm, EPS)?)?;

    let (actual, caches) = executor.qwen_moe_prefill_resident(&input, &[layer], spec)?;
    let (ref actual_key, ref actual_value) = full_cache(&caches)?;
    // f32 RoPE near-tie: the Metal reduction can shift K by a few ULP
    // (measured gap 1.035e-4), without changing V or the attention output.
    let key_tolerance = 2.0e-4;
    let tolerance = 1.0e-4;
    assert_close(actual_key, &expected_key, key_tolerance, "gemma global key");
    assert_close(
        actual_value,
        &expected_value,
        tolerance,
        "gemma global value",
    );
    assert_close(&actual, &expected, tolerance, "gemma global output");
    Ok(())
}

/// The Gemma 4 local attention applies a window specific to each query.
#[test]
fn gemma_windowed_attention_prefill_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 544;
    const WINDOW: usize = 512;
    const HIDDEN: usize = 16;
    const HEAD_DIM: usize = 256;
    const EPS: f32 = 1.0e-6;

    let input = deterministic_tensor(SEQ, HIDDEN, 601, 0.2)?;
    let input_norm = deterministic_norm(HIDDEN, 607)?;
    let post_norm = deterministic_norm(HIDDEN, 613)?;
    let q_norm = deterministic_norm(HEAD_DIM, 617)?;
    let k_norm = deterministic_norm(HEAD_DIM, 619)?;
    let q_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 631, 0.03)?, None)?;
    let k_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 641, 0.028)?, None)?;
    let v_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 643, 0.026)?, None)?;
    let o_proj = Linear::new(deterministic_tensor(HIDDEN, HEAD_DIM, 647, 0.02)?, None)?;
    let dense_gate = zero_linear(8, HIDDEN)?;
    let dense_up = zero_linear(8, HIDDEN)?;
    let dense_down = zero_linear(HIDDEN, 8)?;
    let spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 1,
        kv_heads: 1,
        head_dim: HEAD_DIM,
        rope_dims: HEAD_DIM,
        rope_frequency_dim: HEAD_DIM,
        rope_theta: 10_000.0,
        attn_scalar: 256.0,
        window: Some(WINDOW),
        k_eq_v: false,
        value_norm: true,
        eps: EPS,
    };
    let layer = PrefillMoeLayer {
        input_norm: &input_norm,
        attention: PrefillAttentionLayer::Full {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &v_proj,
            o_proj: &o_proj,
            q_norm: &q_norm,
            k_norm: &k_norm,
            gated: false,
            sinks: None,
        },
        attention_spec: spec,
        post_norm: &post_norm,
        post_norm_before_residual: true,
        tail: PrefillMoeTail::Dense {
            gate_proj: &dense_gate,
            up_proj: &dense_up,
            down_proj: &dense_down,
        },
    };

    let normed = crate::rms_norm(&input, &input_norm, EPS)?;
    let q_raw = q_proj.forward(&normed)?;
    let k_raw = k_proj.forward(&normed)?;
    let v_raw = v_proj.forward(&normed)?;
    let oracle_spec = crate::decoder::GemmaGlobalAttentionOracleSpec {
        q_heads: spec.q_heads,
        kv_heads: spec.kv_heads,
        head_dim: spec.head_dim,
        rope_dims: spec.rope_dims,
        rope_theta: spec.rope_theta,
        attn_scalar: spec.attn_scalar,
        eps: spec.eps,
        value_norm: spec.value_norm,
        window: spec.window,
    };
    let (_, expected_key, expected_value, context) =
        crate::decoder::gemma_global_attention_prefill_oracle(
            &q_raw,
            &k_raw,
            &v_raw,
            &q_norm,
            &k_norm,
            oracle_spec,
        )?;
    let (_, _, _, causal_context) = crate::decoder::gemma_global_attention_prefill_oracle(
        &q_raw,
        &k_raw,
        &v_raw,
        &q_norm,
        &k_norm,
        crate::decoder::GemmaGlobalAttentionOracleSpec {
            window: None,
            ..oracle_spec
        },
    )?;
    let pos = SEQ - 1;
    let row_start = pos + 1 - WINDOW;
    let masked_delta = context
        .row_slice(pos)?
        .iter()
        .zip(causal_context.row_slice(pos)?)
        .map(|(windowed, causal)| (windowed - causal).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        masked_delta > 1.0e-5,
        "row pos={pos}: the window [{row_start}, {pos}] must exclude [0, {row_start})"
    );
    let attention_output = o_proj.forward(&context)?;
    let expected = input.add(&crate::rms_norm(&attention_output, &post_norm, EPS)?)?;
    let causal_attention_output = o_proj.forward(&causal_context)?;
    let causal_expected =
        input.add(&crate::rms_norm(&causal_attention_output, &post_norm, EPS)?)?;
    let observable_delta = expected
        .row_slice(pos)?
        .iter()
        .zip(causal_expected.row_slice(pos)?)
        .map(|(windowed, causal)| (windowed - causal).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        observable_delta > 1.0e-4,
        "row pos={pos}: the masked prefix must stay observable against the causal oracle"
    );

    let (actual, caches) = executor.qwen_moe_prefill_resident(&input, &[layer], spec)?;
    let (ref actual_key, ref actual_value) = full_cache(&caches)?;
    let tolerance = 1.0e-4;
    // NOTE: near-tie on the key. The RoPE of the sliding layers applies a local
    // base (theta=1e4) whose rotation accumulates a bit more f32 error than
    // the global layers (theta=1e6). Measured: 3/139264 elements at <=1.21e-4,
    // value and output staying under 1e-4. Key tolerance widened accordingly.
    let key_tolerance = 2.0e-4;
    assert_close(
        actual_key,
        &expected_key,
        key_tolerance,
        "gemma windowed key",
    );
    assert_close(
        actual_value,
        &expected_value,
        tolerance,
        "gemma windowed value",
    );
    assert_close(&actual, &expected, tolerance, "gemma windowed output");
    Ok(())
}

/// A window covering the sequence reproduces the historical causal exactly.
#[test]
fn gemma_windowed_attention_prefill_full_window_is_causal_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 264;
    const WINDOW: usize = 512;
    const HIDDEN: usize = 8;
    const HEAD_DIM: usize = 256;

    let input = deterministic_tensor(SEQ, HIDDEN, 653, 0.25)?;
    let input_norm = deterministic_norm(HIDDEN, 659)?;
    let post_norm = deterministic_norm(HIDDEN, 661)?;
    let q_norm = deterministic_norm(HEAD_DIM, 673)?;
    let k_norm = deterministic_norm(HEAD_DIM, 677)?;
    let q_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 683, 0.035)?, None)?;
    let k_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 691, 0.032)?, None)?;
    let v_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 701, 0.03)?, None)?;
    let o_proj = Linear::new(deterministic_tensor(HIDDEN, HEAD_DIM, 709, 0.02)?, None)?;
    let dense_gate = zero_linear(4, HIDDEN)?;
    let dense_up = zero_linear(4, HIDDEN)?;
    let dense_down = zero_linear(HIDDEN, 4)?;
    let causal_spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 1,
        kv_heads: 1,
        head_dim: HEAD_DIM,
        rope_dims: HEAD_DIM,
        rope_frequency_dim: HEAD_DIM,
        rope_theta: 10_000.0,
        attn_scalar: 256.0,
        window: None,
        k_eq_v: false,
        value_norm: true,
        eps: 1.0e-6,
    };
    let run = |attention_spec: PrefillAttentionSpec| {
        executor.qwen_moe_prefill_resident(
            &input,
            &[PrefillMoeLayer {
                input_norm: &input_norm,
                attention: PrefillAttentionLayer::Full {
                    q_proj: &q_proj,
                    k_proj: &k_proj,
                    v_proj: &v_proj,
                    o_proj: &o_proj,
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    gated: false,
                    sinks: None,
                },
                attention_spec,
                post_norm: &post_norm,
                post_norm_before_residual: true,
                tail: PrefillMoeTail::Dense {
                    gate_proj: &dense_gate,
                    up_proj: &dense_up,
                    down_proj: &dense_down,
                },
            }],
            attention_spec,
        )
    };

    let (causal, causal_caches) = run(causal_spec)?;
    let (windowed, windowed_caches) = run(PrefillAttentionSpec {
        window: Some(WINDOW),
        ..causal_spec
    })?;
    let (ref causal_key, ref causal_value) = full_cache(&causal_caches)?;
    let (ref windowed_key, ref windowed_value) = full_cache(&windowed_caches)?;
    assert_bit_exact(&windowed, &causal, "gemma full-window output");
    assert_bit_exact(windowed_key, causal_key, "gemma full-window key");
    assert_bit_exact(windowed_value, causal_value, "gemma full-window value");
    Ok(())
}

/// Routing and KV format stay identical with a window that has no effect,
/// in one block or in chunks; a shorter window keeps its fallback.
#[test]
fn gemma_windowed_attention_prefill_nax_chunked_routing() -> Result<()> {
    let Some(mut executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 546;
    const HIDDEN: usize = 8;
    const HEAD_DIM: usize = 128;

    let input = deterministic_tensor(SEQ, HIDDEN, 653, 0.25)?;
    let input_norm = deterministic_norm(HIDDEN, 659)?;
    let post_norm = deterministic_norm(HIDDEN, 661)?;
    let q_norm = deterministic_norm(HEAD_DIM, 673)?;
    let k_norm = deterministic_norm(HEAD_DIM, 677)?;
    let q_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 683, 0.035)?, None)?;
    let k_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 691, 0.032)?, None)?;
    let v_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 701, 0.03)?, None)?;
    let o_proj = Linear::new(deterministic_tensor(HIDDEN, HEAD_DIM, 709, 0.02)?, None)?;
    let dense_gate = zero_linear(4, HIDDEN)?;
    let dense_up = zero_linear(4, HIDDEN)?;
    let dense_down = zero_linear(HIDDEN, 4)?;
    let causal_spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 1,
        kv_heads: 1,
        head_dim: HEAD_DIM,
        rope_dims: HEAD_DIM,
        rope_frequency_dim: HEAD_DIM,
        rope_theta: 10_000.0,
        attn_scalar: 256.0,
        window: None,
        k_eq_v: false,
        value_norm: true,
        eps: 1.0e-6,
    };
    if executor.causal_attention_prefill_nax(causal_spec).is_none() {
        eprintln!("NAX d128 absent: windowed resident oracle skipped");
        return Ok(());
    }
    let run = |executor: &MetalExecutor, attention_spec: PrefillAttentionSpec, chunk, min_rows| {
        with_prefill_kv_layout_override(chunk, min_rows, || {
            executor.qwen_moe_prefill_resident(
                &input,
                &[PrefillMoeLayer {
                    input_norm: &input_norm,
                    attention: PrefillAttentionLayer::Full {
                        q_proj: &q_proj,
                        k_proj: &k_proj,
                        v_proj: &v_proj,
                        o_proj: &o_proj,
                        q_norm: &q_norm,
                        k_norm: &k_norm,
                        gated: false,
                        sinks: None,
                    },
                    attention_spec,
                    post_norm: &post_norm,
                    post_norm_before_residual: true,
                    tail: PrefillMoeTail::Dense {
                        gate_proj: &dense_gate,
                        up_proj: &dense_up,
                        down_proj: &dense_down,
                    },
                }],
                attention_spec,
            )
        })
    };

    for (chunk, mirror, min_rows) in [
        (0, false, usize::MAX),
        (273, false, usize::MAX),
        (273, true, usize::MAX),
        (273, false, 0),
    ] {
        executor.prefill_kv_bf16_mirror = mirror;
        let (causal, causal_caches) = run(&executor, causal_spec, chunk, min_rows)?;
        let (causal_key, causal_value) = full_cache(&causal_caches)?;
        for window in [SEQ, SEQ + 1] {
            let (actual, caches) = run(
                &executor,
                PrefillAttentionSpec {
                    window: Some(window),
                    ..causal_spec
                },
                chunk,
                min_rows,
            )?;
            let (key, value) = full_cache(&caches)?;
            assert_bit_exact(&actual, &causal, "full-window resident output");
            assert_bit_exact(&key, &causal_key, "full-window resident key");
            assert_bit_exact(&value, &causal_value, "full-window resident value");
        }
        let truncated = PrefillAttentionSpec {
            window: Some(SEQ - 1),
            ..causal_spec
        };
        let (actual, caches) = run(&executor, truncated, chunk, min_rows)?;
        // A real window stays single-block, even if chunking is requested.
        let (expected, expected_caches) = run(&executor, truncated, 0, usize::MAX)?;
        let (key, value) = full_cache(&caches)?;
        let (expected_key, expected_value) = full_cache(&expected_caches)?;
        assert_bit_exact(&actual, &expected, "truncated resident output");
        assert_bit_exact(&key, &expected_key, "truncated resident key");
        assert_bit_exact(&value, &expected_value, "truncated resident value");
        assert!(actual
            .data()
            .iter()
            .zip(causal.data())
            .any(|(a, b)| a.to_bits() != b.to_bits()));
    }
    Ok(())
}

/// The Gemma K=V alias ignores any distinct V projection before the cache.
#[test]
fn gemma_global_attention_aliases_raw_k_as_v() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 4;
    const HIDDEN: usize = 8;
    const HEAD_DIM: usize = 8;

    let input = deterministic_tensor(SEQ, HIDDEN, 359, 0.4)?;
    let input_norm = deterministic_norm(HIDDEN, 367)?;
    let post_norm = deterministic_norm(HIDDEN, 373)?;
    let q_norm = deterministic_norm(HEAD_DIM, 379)?;
    let k_norm = deterministic_norm(HEAD_DIM, 383)?;
    let q_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 389, 0.08)?, None)?;
    let k_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 397, 0.07)?, None)?;
    let poison_v = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 401, 0.7)?, None)?;
    let o_proj = Linear::new(deterministic_tensor(HIDDEN, HEAD_DIM, 409, 0.06)?, None)?;
    let dense_gate = zero_linear(4, HIDDEN)?;
    let dense_up = zero_linear(4, HIDDEN)?;
    let dense_down = zero_linear(HIDDEN, 4)?;
    let base = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 1,
        kv_heads: 1,
        head_dim: HEAD_DIM,
        rope_dims: HEAD_DIM,
        rope_frequency_dim: HEAD_DIM,
        rope_theta: 1_000_000.0,
        attn_scalar: HEAD_DIM as f32,
        window: None,
        k_eq_v: true,
        value_norm: false,
        eps: 1.0e-6,
    };
    let run = |spec: PrefillAttentionSpec, v_proj: &Linear| {
        executor.qwen_moe_prefill_resident(
            &input,
            &[PrefillMoeLayer {
                input_norm: &input_norm,
                attention: PrefillAttentionLayer::Full {
                    q_proj: &q_proj,
                    k_proj: &k_proj,
                    v_proj,
                    o_proj: &o_proj,
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    gated: false,
                    sinks: None,
                },
                attention_spec: spec,
                post_norm: &post_norm,
                post_norm_before_residual: false,
                tail: PrefillMoeTail::Dense {
                    gate_proj: &dense_gate,
                    up_proj: &dense_up,
                    down_proj: &dense_down,
                },
            }],
            base,
        )
    };

    let (_, alias_caches) = run(base, &poison_v)?;
    let (_, projected_k_caches) = run(
        PrefillAttentionSpec {
            k_eq_v: false,
            ..base
        },
        &k_proj,
    )?;
    let (_, ref alias_value) = full_cache(&alias_caches)?;
    let (_, ref projected_k_value) = full_cache(&projected_k_caches)?;
    assert_bit_exact(alias_value, projected_k_value, "gemma raw K alias V");
    Ok(())
}

/// The scratch and the readback follow the effective dimensions of each layer.
#[test]
fn prefill_resident_uses_layer_specific_attention_dimensions() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 3;
    const HIDDEN: usize = 8;

    let input = deterministic_tensor(SEQ, HIDDEN, 479, 0.3)?;
    let input_norm = deterministic_norm(HIDDEN, 487)?;
    let post_norm = deterministic_norm(HIDDEN, 491)?;
    let dense_gate = zero_linear(4, HIDDEN)?;
    let dense_up = zero_linear(4, HIDDEN)?;
    let dense_down = zero_linear(HIDDEN, 4)?;
    let q_norm_1 = deterministic_norm(4, 499)?;
    let k_norm_1 = deterministic_norm(4, 503)?;
    let q_proj_1 = Linear::new(deterministic_tensor(8, HIDDEN, 509, 0.07)?, None)?;
    let k_proj_1 = Linear::new(deterministic_tensor(4, HIDDEN, 521, 0.06)?, None)?;
    let v_proj_1 = Linear::new(deterministic_tensor(4, HIDDEN, 523, 0.05)?, None)?;
    let o_proj_1 = Linear::new(deterministic_tensor(HIDDEN, 8, 541, 0.04)?, None)?;
    let q_norm_2 = deterministic_norm(2, 547)?;
    let k_norm_2 = deterministic_norm(2, 557)?;
    let q_proj_2 = Linear::new(deterministic_tensor(4, HIDDEN, 563, 0.07)?, None)?;
    let k_proj_2 = Linear::new(deterministic_tensor(2, HIDDEN, 569, 0.06)?, None)?;
    let v_proj_2 = Linear::new(deterministic_tensor(2, HIDDEN, 571, 0.05)?, None)?;
    let o_proj_2 = Linear::new(deterministic_tensor(HIDDEN, 4, 577, 0.04)?, None)?;
    let base = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 4,
        rope_dims: 4,
        rope_frequency_dim: 4,
        rope_theta: 1_000_000.0,
        attn_scalar: 4.0,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };
    let second = PrefillAttentionSpec {
        head_dim: 2,
        rope_dims: 2,
        rope_frequency_dim: 2,
        attn_scalar: 2.0,
        ..base
    };
    let layers = [
        PrefillMoeLayer {
            input_norm: &input_norm,
            attention: PrefillAttentionLayer::Full {
                q_proj: &q_proj_1,
                k_proj: &k_proj_1,
                v_proj: &v_proj_1,
                o_proj: &o_proj_1,
                q_norm: &q_norm_1,
                k_norm: &k_norm_1,
                gated: false,
                sinks: None,
            },
            attention_spec: base,
            post_norm: &post_norm,
            post_norm_before_residual: false,
            tail: PrefillMoeTail::Dense {
                gate_proj: &dense_gate,
                up_proj: &dense_up,
                down_proj: &dense_down,
            },
        },
        PrefillMoeLayer {
            input_norm: &input_norm,
            attention: PrefillAttentionLayer::Full {
                q_proj: &q_proj_2,
                k_proj: &k_proj_2,
                v_proj: &v_proj_2,
                o_proj: &o_proj_2,
                q_norm: &q_norm_2,
                k_norm: &k_norm_2,
                gated: false,
                sinks: None,
            },
            attention_spec: second,
            post_norm: &post_norm,
            post_norm_before_residual: false,
            tail: PrefillMoeTail::Dense {
                gate_proj: &dense_gate,
                up_proj: &dense_up,
                down_proj: &dense_down,
            },
        },
    ];

    let (first_output, first_cache) =
        executor.qwen_moe_prefill_resident(&input, &layers[..1], base)?;
    let (sequential_output, second_cache) =
        executor.qwen_moe_prefill_resident(&first_output, &layers[1..], second)?;
    let (resident_output, caches) = executor.qwen_moe_prefill_resident(&input, &layers, base)?;
    assert_bit_exact(
        &resident_output,
        &sequential_output,
        "prefill multi-layout final output",
    );
    // Captures: the output of layer 0 is the input of layer 1 (= output
    // of the one-layer run), that of layer 1 is the final output.
    let (_, _, captures) = executor.qwen_moe_prefill_resident_with_captures(
        PrefillInput::Hidden(&input),
        &layers,
        base,
        None,
        &[0, 1],
        usize::MAX,
        0,
        false,
    )?;
    let PrefillCaptures {
        from,
        hidden: captures,
    } = captures.ok_or_else(|| InferError::Config("captures absentes".to_string()))?;
    assert_eq!(from, 0);
    assert_eq!(captures.shape(), &[SEQ, 2 * HIDDEN]);
    for row in 0..SEQ {
        let line = captures.row_slice(row)?;
        assert_eq!(
            &line[..HIDDEN],
            first_output.row_slice(row)?,
            "layer 0 capture row {row}"
        );
        assert_eq!(
            &line[HIDDEN..],
            resident_output.row_slice(row)?,
            "layer 1 capture row {row}"
        );
    }
    match test_caches(&caches)?.as_slice() {
        [TestCache::Full {
            key: first,
            value: first_value,
        }, TestCache::Full {
            key: second,
            value: second_value,
        }] => {
            assert_eq!(first.shape(), &[SEQ, 4]);
            assert_eq!(second.shape(), &[SEQ, 2]);
            let (ref expected_first, ref expected_first_value) = full_cache(&first_cache)?;
            let (ref expected_second, ref expected_second_value) = full_cache(&second_cache)?;
            assert_bit_exact(first, expected_first, "prefill multi-layout K layer 0");
            assert_bit_exact(
                first_value,
                expected_first_value,
                "prefill multi-layout V layer 0",
            );
            assert_bit_exact(second, expected_second, "prefill multi-layout K layer 1");
            assert_bit_exact(
                second_value,
                expected_second_value,
                "prefill multi-layout V layer 1",
            );
        }
        _ => {
            return Err(InferError::Dimension(
                "per-layer caches missing".to_string(),
            ))
        }
    }
    Ok(())
}

/// The per-layer spine keeps the historical Qwen prefill bit for bit.
#[test]
fn qwen3_moe_prefill_resident_matches_legacy_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 8;
    const HIDDEN: usize = 16;
    const HEAD_DIM: usize = 8;
    const Q_HEADS: usize = 2;
    const KV_HEADS: usize = 1;
    const EXPERTS: usize = 2;
    const TOP_K: usize = 1;

    let input = deterministic_tensor(SEQ, HIDDEN, 419, 0.5)?;
    let input_norm = deterministic_norm(HIDDEN, 421)?;
    let post_norm = deterministic_norm(HIDDEN, 431)?;
    let q_norm = deterministic_norm(HEAD_DIM, 433)?;
    let k_norm = deterministic_norm(HEAD_DIM, 439)?;
    let q_proj = Linear::new(deterministic_tensor(HIDDEN, HIDDEN, 443, 0.08)?, None)?;
    let k_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 449, 0.07)?, None)?;
    let v_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 457, 0.06)?, None)?;
    let o_proj = Linear::new(deterministic_tensor(HIDDEN, HIDDEN, 461, 0.05)?, None)?;
    let router = Linear::new(deterministic_tensor(EXPERTS, HIDDEN, 463, 0.1)?, None)?;
    let experts = deterministic_qwen_experts(EXPERTS, HIDDEN, 8, 467)?;
    let spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rope_dims: HEAD_DIM,
        rope_frequency_dim: HEAD_DIM,
        rope_theta: 1_000_000.0,
        attn_scalar: HEAD_DIM as f32,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };

    let (legacy, legacy_key, legacy_value) = executor.full_attention_prefill_tail_moe(
        &input,
        &input_norm,
        &q_proj,
        &k_proj,
        &v_proj,
        &o_proj,
        &q_norm,
        &k_norm,
        &post_norm,
        &router,
        &experts,
        TOP_K,
        spec,
    )?;
    let (resident, caches) = executor.qwen_moe_prefill_resident(
        &input,
        &[PrefillMoeLayer {
            input_norm: &input_norm,
            attention: PrefillAttentionLayer::Full {
                q_proj: &q_proj,
                k_proj: &k_proj,
                v_proj: &v_proj,
                o_proj: &o_proj,
                q_norm: &q_norm,
                k_norm: &k_norm,
                gated: false,
                sinks: None,
            },
            attention_spec: spec,
            post_norm: &post_norm,
            post_norm_before_residual: false,
            tail: PrefillMoeTail::Routed {
                router: &router,
                experts: &experts,
                top_k: TOP_K,
                sigmoid_shared: None,
            },
        }],
        spec,
    )?;
    let (ref resident_key, ref resident_value) = full_cache(&caches)?;
    assert_bit_exact(&resident, &legacy, "qwen prefill output");
    assert_bit_exact(resident_key, &legacy_key, "qwen prefill key");
    assert_bit_exact(resident_value, &legacy_value, "qwen prefill value");
    Ok(())
}

/// Full-attention K/V byte-identical between two prefills.
fn assert_full_kv_bit_exact(
    actual: &[PrefillResidentLayerCache],
    expected: &[PrefillResidentLayerCache],
    label: &str,
) -> Result<()> {
    for (a, b) in test_caches(actual)?.iter().zip(&test_caches(expected)?) {
        if let (
            TestCache::Full { key, value },
            TestCache::Full {
                key: key_ref,
                value: value_ref,
            },
        ) = (a, b)
        {
            assert_bit_exact(key, key_ref, label);
            assert_bit_exact(value, value_ref, label);
        }
    }
    Ok(())
}

/// The bf16-stored K/V of `stored` equals, bit for bit, the round to nearest
/// even of the f32 K/V of `expected`, and does arrive as bf16 bits.
fn assert_full_kv_bf16_of(
    stored: &[PrefillResidentLayerCache],
    expected: &[PrefillResidentLayerCache],
    label: &str,
) -> Result<()> {
    let round = |tensor: &Tensor| -> Result<Tensor> {
        Tensor::from_vec(
            tensor.shape().to_vec(),
            tensor
                .data()
                .iter()
                .map(|&value| {
                    let bits = value.to_bits();
                    f32::from_bits((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) & 0xffff_0000)
                })
                .collect(),
        )
    };
    let mut checked = 0;
    for (cache, (a, b)) in stored
        .iter()
        .zip(test_caches(stored)?.iter().zip(&test_caches(expected)?))
    {
        if let (
            PrefillResidentLayerCache::Full { key: rows, .. },
            TestCache::Full { key, value },
            TestCache::Full {
                key: key_ref,
                value: value_ref,
            },
        ) = (cache, a, b)
        {
            assert!(
                matches!(
                    rows,
                    PrefillKvRows::SharedBf16(_) | PrefillKvRows::OwnedBf16(_)
                ),
                "{label}: K/V not stored in bf16"
            );
            // Copied prefix returned in full: compare the new rows.
            let tail = |tensor: &Tensor, rows: usize| -> Result<Tensor> {
                let cols = tensor.shape()[1];
                let data = tensor.data();
                Tensor::from_vec(vec![rows, cols], data[data.len() - rows * cols..].to_vec())
            };
            let rows_ref = key_ref.shape()[0];
            assert_bit_exact(&tail(key, rows_ref)?, &round(key_ref)?, label);
            assert_bit_exact(&tail(value, rows_ref)?, &round(value_ref)?, label);
            checked += 1;
        }
    }
    assert!(checked > 0, "{label}: no full-attention layer");
    Ok(())
}

/// The chunked prefill (copied KV, carried linear state, shifted RoPE and
/// attention) reproduces the single-chunk prefill. The bf16 mirror of the K/V
/// (`SARAGOSSA_RUST_PREFILL_KV_BF16_MIRROR`) is bit-identical to the
/// full reconversion: chunks of 367 rows (unaligned), last row alone (K/V of
/// the `kv_only` chunks caught up) and extensions. The bf16-stored K/V
/// (`SARAGOSSA_RUST_PREFILL_KV_BF16_STORE`) leaves the outputs bit-identical
/// and equals the rounding of the f32 K/V.
#[test]
fn prefill_resident_chunked_matches_single_chunk() -> Result<()> {
    check_prefill_resident_chunks::<16, 2, 256>()
}

#[test]
fn prefill_resident_d128_chunked_matches_single_chunk() -> Result<()> {
    check_prefill_resident_chunks::<32, 4, 128>()
}

fn check_prefill_resident_chunks<
    const Q_HEADS: usize,
    const KV_HEADS: usize,
    const HEAD_DIM: usize,
>() -> Result<()> {
    let Some(mut executor) = test_executor()? else {
        return Ok(());
    };
    executor.prefill_kv_bf16_mirror = false;
    // The mirror is only allocated with the NAX: it is forced from the start,
    // whatever `SARAGOSSA_RUST_PREFILL_ATTN_NAX`, so that the mirror
    // assertions really compare the incremental path to the current path,
    // both in NAX. Without an accelerator, they are skipped.
    if executor.causal_attention_prefill_steel_nax_d256.is_none() {
        executor.causal_attention_prefill_steel_nax_d256 =
            super::super::pipelines::compile_steel_causal_nax_attention(
                &executor.device,
                STEEL_ATTENTION_NAX_KERNELS,
                super::super::attention::NAX_CAUSAL_ATTN_BQ64,
            );
    }
    if HEAD_DIM == 128 && executor.causal_attention_prefill_nax_d128.is_none() {
        executor.causal_attention_prefill_nax_d128 =
            super::super::pipelines::compile_steel_causal_nax_attention(
                &executor.device,
                STEEL_ATTENTION_NAX_KERNELS,
                super::super::attention::NAX_CAUSAL_ATTN_D128,
            );
        if executor.causal_attention_prefill_nax_d128.is_none() {
            eprintln!("resident d128 oracle skipped: NAX unavailable");
            return Ok(());
        }
    }
    let nax = if HEAD_DIM == 128 {
        executor.causal_attention_prefill_nax_d128.is_some()
    } else {
        executor.causal_attention_prefill_steel_nax_d256.is_some()
    };
    if !nax {
        eprintln!("bf16 mirror assertions skipped: NAX unavailable on this GPU");
    }
    const SEQ: usize = 1100;
    const HIDDEN: usize = 64;
    const INTER: usize = 32;
    // 27B production path: dk128/dv128, conv kernel 4.
    let linear_spec = LinearAttentionStepSpec {
        num_key_heads: 1,
        num_value_heads: 2,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1.0e-6,
        l2_qk_sigmoid_gate: false,
    };
    let dims = LinearAttnResidentDims {
        in_dim: HIDDEN,
        conv_dim: 512,
        value_dim: 256,
        key_dim: 128,
    };

    let input = deterministic_tensor(SEQ, HIDDEN, 601, 0.5)?;
    let input_norm = deterministic_norm(HIDDEN, 607)?;
    let post_norm = deterministic_norm(HIDDEN, 613)?;
    let gate = Linear::new(deterministic_tensor(INTER, HIDDEN, 617, 0.1)?, None)?;
    let up = Linear::new(deterministic_tensor(INTER, HIDDEN, 619, 0.1)?, None)?;
    let down = Linear::new(deterministic_tensor(HIDDEN, INTER, 631, 0.1)?, None)?;
    let in_proj_qkv = Linear::new(deterministic_tensor(512, HIDDEN, 641, 0.08)?, None)?;
    let in_proj_z = Linear::new(deterministic_tensor(256, HIDDEN, 643, 0.08)?, None)?;
    let in_proj_b = Linear::new(deterministic_tensor(2, HIDDEN, 647, 0.08)?, None)?;
    let in_proj_a = Linear::new(deterministic_tensor(2, HIDDEN, 653, 0.08)?, None)?;
    let out_proj = Linear::new(deterministic_tensor(HIDDEN, 256, 659, 0.05)?, None)?;
    let conv_weight = Tensor::from_vec(
        vec![512, 4, 1],
        deterministic_tensor(512, 4, 661, 0.3)?.data().to_vec(),
    )?;
    let a_log = [0.1_f32, -0.2];
    let dt_bias = [0.05_f32, 0.15];
    let norm_weight = deterministic_norm(128, 673)?;
    let q_norm = deterministic_norm(HEAD_DIM, 677)?;
    let k_norm = deterministic_norm(HEAD_DIM, 683)?;
    let q_proj = Linear::new(
        deterministic_tensor(2 * Q_HEADS * HEAD_DIM, HIDDEN, 691, 0.06)?,
        None,
    )?;
    let k_proj = Linear::new(
        deterministic_tensor(KV_HEADS * HEAD_DIM, HIDDEN, 701, 0.06)?,
        None,
    )?;
    let v_proj = Linear::new(
        deterministic_tensor(KV_HEADS * HEAD_DIM, HIDDEN, 709, 0.06)?,
        None,
    )?;
    let o_proj = Linear::new(
        deterministic_tensor(HIDDEN, Q_HEADS * HEAD_DIM, 719, 0.02)?,
        None,
    )?;
    let spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rope_dims: 64,
        rope_frequency_dim: 64,
        rope_theta: 10_000_000.0,
        attn_scalar: HEAD_DIM as f32,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };
    let tail = PrefillMoeTail::Dense {
        gate_proj: &gate,
        up_proj: &up,
        down_proj: &down,
    };
    let make_layers = |spec: PrefillAttentionSpec| {
        [
            PrefillMoeLayer {
                input_norm: &input_norm,
                attention: PrefillAttentionLayer::Linear {
                    weights: LinearAttnResidentWeights {
                        in_proj_qkv: &in_proj_qkv,
                        in_proj_z: &in_proj_z,
                        in_proj_b: &in_proj_b,
                        in_proj_a: &in_proj_a,
                        out_proj: &out_proj,
                        conv_weight: &conv_weight,
                        a_log: &a_log,
                        dt_bias: &dt_bias,
                        norm_weight: norm_weight.data(),
                    },
                    spec: linear_spec,
                    dims,
                },
                attention_spec: spec,
                post_norm: &post_norm,
                post_norm_before_residual: false,
                tail,
            },
            PrefillMoeLayer {
                input_norm: &input_norm,
                attention: PrefillAttentionLayer::Full {
                    q_proj: &q_proj,
                    k_proj: &k_proj,
                    v_proj: &v_proj,
                    o_proj: &o_proj,
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    gated: true,
                    sinks: None,
                },
                attention_spec: spec,
                post_norm: &post_norm,
                post_norm_before_residual: false,
                tail,
            },
        ]
    };
    let layers = make_layers(spec);

    // Token input (GPU gather chunk by chunk, shifted after a
    // prefix): byte for byte the input embedded in advance by the same gather over
    // the whole sequence, dense or quantized table. The equality of this gather
    // with the CPU is checked at warmup before releasing the table
    // (`warmup_and_release_cpu_weights`).
    let ids: Vec<usize> = (0..SEQ).map(|index| (index * 31 + 7) % 97).collect();
    for table in [
        EmbeddingWeight::Dense(deterministic_tensor(97, HIDDEN, 727, 0.5)?),
        EmbeddingWeight::AffineQuantized(deterministic_affine_weight(97, HIDDEN, 733, 0.05)?),
    ] {
        let embedded = executor.embed_weight_tokens(&table, &ids, 1.5, true)?;
        let tokens = |ids| PrefillInput::Tokens {
            ids,
            embedding: &table,
            scale: 1.5,
            recast_bf16: true,
        };
        for (chunk_tokens, last_row_only) in [(0, false), (512, false), (512, true)] {
            let (expected, expected_caches, expected_captures) = executor
                .qwen_moe_prefill_resident_with_captures(
                    PrefillInput::Hidden(&embedded),
                    &layers,
                    spec,
                    None,
                    &[0],
                    usize::MAX,
                    chunk_tokens,
                    last_row_only,
                )?;
            let (actual, actual_caches, actual_captures) = executor
                .qwen_moe_prefill_resident_with_captures(
                    tokens(&ids),
                    &layers,
                    spec,
                    None,
                    &[0],
                    usize::MAX,
                    chunk_tokens,
                    last_row_only,
                )?;
            assert_bit_exact(
                &actual.into_tensor(HIDDEN)?,
                &expected.into_tensor(HIDDEN)?,
                "token input",
            );
            assert_full_kv_bit_exact(&actual_caches, &expected_caches, "token input K/V")?;
            let (Some(actual), Some(expected)) = (actual_captures, expected_captures) else {
                panic!("captures missing in token input");
            };
            assert_eq!(actual.from, expected.from);
            assert_bit_exact(&actual.hidden, &expected.hidden, "token input captures");
        }
        const PREFIX_ROWS: usize = 700;
        let prefix_spec = PrefillAttentionSpec {
            seq: PREFIX_ROWS,
            ..spec
        };
        let suffix = Tensor::from_vec(
            vec![SEQ - PREFIX_ROWS, HIDDEN],
            embedded.data()[PREFIX_ROWS * HIDDEN..].to_vec(),
        )?;
        let mut extended = Vec::with_capacity(2);
        for input in [PrefillInput::Hidden(&suffix), tokens(&ids[PREFIX_ROWS..])] {
            // The prefix linear state advances in place: a fresh prefix per run.
            let (_, prefix_caches) = executor.qwen_moe_prefill_resident(
                &Tensor::from_vec(
                    vec![PREFIX_ROWS, HIDDEN],
                    embedded.data()[..PREFIX_ROWS * HIDDEN].to_vec(),
                )?,
                &make_layers(prefix_spec),
                prefix_spec,
            )?;
            let prefix = PrefillResidentPrefix {
                copy_guard: None,
                rows: PREFIX_ROWS,
                layers: prefix_caches
                    .iter()
                    .map(|cache| match cache {
                        PrefillResidentLayerCache::Full { key, value, .. } => {
                            PrefillResidentPrefixLayer::Full {
                                key: vec![key.segment()],
                                value: vec![value.segment()],
                                base: 0,
                                in_place: None,
                            }
                        }
                        PrefillResidentLayerCache::Linear { state } => {
                            PrefillResidentPrefixLayer::Linear { state }
                        }
                    })
                    .collect(),
            };
            let (output, caches, _) = executor.qwen_moe_prefill_resident_from(
                input,
                &layers,
                spec,
                None,
                &[],
                usize::MAX,
                // 400-row suffix in four shifted chunks.
                128,
                Some(&prefix),
                false,
            )?;
            extended.push((output.into_tensor(HIDDEN)?, caches));
        }
        let (actual, actual_caches) = extended.pop().expect("invariant: two runs");
        let (expected, expected_caches) = extended.pop().expect("invariant: two runs");
        assert_bit_exact(&actual, &expected, "token input extended");
        assert_full_kv_bit_exact(&actual_caches, &expected_caches, "token input extended K/V")?;
    }

    let (single, single_caches, single_captures) = executor
        .qwen_moe_prefill_resident_with_captures(
            PrefillInput::Hidden(&input),
            &layers,
            spec,
            None,
            &[0],
            usize::MAX,
            0,
            false,
        )?;
    // 512 -> three chunks of 367/367/366 rows.
    let (chunked, chunked_caches, chunked_captures) = executor
        .qwen_moe_prefill_resident_with_captures(
            PrefillInput::Hidden(&input),
            &layers,
            spec,
            None,
            &[0],
            usize::MAX,
            512,
            false,
        )?;
    // Last row alone: the final layer (full attention) only computes
    // its K/V on the non-final chunks; row and KV stay identical.
    let (last, last_caches, _) = executor.qwen_moe_prefill_resident_with_captures(
        PrefillInput::Hidden(&input),
        &layers,
        spec,
        None,
        &[0],
        usize::MAX,
        512,
        true,
    )?;
    let (single, chunked, last) = (
        single.into_tensor(spec.hidden_dim)?,
        chunked.into_tensor(spec.hidden_dim)?,
        last.into_tensor(spec.hidden_dim)?,
    );
    if nax {
        executor.prefill_kv_bf16_mirror = true;
        let (mirrored, mirrored_caches, mirrored_captures) = executor
            .qwen_moe_prefill_resident_with_captures(
                PrefillInput::Hidden(&input),
                &layers,
                spec,
                None,
                &[0],
                usize::MAX,
                512,
                false,
            )?;
        let (mirrored_last, mirrored_last_caches, _) = executor
            .qwen_moe_prefill_resident_with_captures(
                PrefillInput::Hidden(&input),
                &layers,
                spec,
                None,
                &[0],
                usize::MAX,
                512,
                true,
            )?;
        executor.prefill_kv_bf16_mirror = false;
        assert_bit_exact(
            &mirrored.into_tensor(spec.hidden_dim)?,
            &chunked,
            "bf16 mirror output",
        );
        assert_bit_exact(
            &mirrored_last.into_tensor(spec.hidden_dim)?,
            &last,
            "bf16 mirror last row",
        );
        if let (Some(a), Some(b)) = (mirrored_captures.as_ref(), chunked_captures.as_ref()) {
            assert_eq!(a.from, b.from);
            assert_bit_exact(&a.hidden, &b.hidden, "bf16 mirror capture");
        }
        assert_full_kv_bit_exact(&mirrored_caches, &chunked_caches, "bf16 mirror K/V")?;
        assert_full_kv_bit_exact(
            &mirrored_last_caches,
            &last_caches,
            "bf16 mirror last row K/V",
        )?;
        executor.prefill_kv_bf16_store_min_rows = Some(0);
        for (last_row_only, expected, expected_caches) in [
            (false, &chunked, &chunked_caches),
            (true, &last, &last_caches),
        ] {
            let (stored, stored_caches, stored_captures) = executor
                .qwen_moe_prefill_resident_with_captures(
                    PrefillInput::Hidden(&input),
                    &layers,
                    spec,
                    None,
                    &[0],
                    usize::MAX,
                    512,
                    last_row_only,
                )?;
            assert_bit_exact(
                &stored.into_tensor(spec.hidden_dim)?,
                expected,
                "stored bf16 K/V output",
            );
            if let (Some(a), Some(b)) = (stored_captures.as_ref(), chunked_captures.as_ref()) {
                assert_eq!(a.from, b.from);
                assert_bit_exact(&a.hidden, &b.hidden, "stored bf16 K/V capture");
            }
            assert_full_kv_bf16_of(&stored_caches, expected_caches, "stored bf16 K/V")?;
        }
        // Requested reserve (upcoming decode): only a bf16 K/V takes it, a
        // smaller nested scope does not reduce it.
        let reserve_len = |caches: &[PrefillResidentLayerCache]| {
            caches.iter().find_map(|cache| match cache {
                PrefillResidentLayerCache::Full {
                    key: PrefillKvRows::SharedBf16(rows),
                    ..
                } => Some((rows.buffer().length() / 2) as usize),
                PrefillResidentLayerCache::Full {
                    key: PrefillKvRows::Shared(rows),
                    ..
                } => Some((rows.buffer().length() / 4) as usize),
                _ => None,
            })
        };
        let kv_dim = KV_HEADS * HEAD_DIM;
        let prefill = |executor: &MetalExecutor| {
            super::super::with_prefill_kv_reserve(1000, || {
                super::super::with_prefill_kv_reserve(10, || {
                    executor.qwen_moe_prefill_resident_with_captures(
                        PrefillInput::Hidden(&input),
                        &layers,
                        spec,
                        None,
                        &[],
                        usize::MAX,
                        512,
                        false,
                    )
                })
            })
        };
        let (_, reserved, _) = prefill(&executor)?;
        if crate::runtime_flags::prefill_kv_shared_enabled() {
            // Caller's reserve plus one eighth of the prompt.
            assert_eq!(
                reserve_len(&reserved),
                Some((SEQ + 1000 + SEQ / 8) * kv_dim)
            );
        }
        // Prompt under the threshold: f32 K/V unchanged.
        executor.prefill_kv_bf16_store_min_rows = Some(SEQ + 1);
        let (_, short_caches, _) = executor.qwen_moe_prefill_resident_with_captures(
            PrefillInput::Hidden(&input),
            &layers,
            spec,
            None,
            &[0],
            usize::MAX,
            512,
            false,
        )?;
        assert_full_kv_bit_exact(
            &short_caches,
            &chunked_caches,
            "f32 K/V under the threshold",
        )?;
        let (_, reserved, _) = prefill(&executor)?;
        if crate::runtime_flags::prefill_kv_shared_enabled() {
            assert_eq!(reserve_len(&reserved), Some((SEQ + 256) * kv_dim));
        }
        executor.prefill_kv_bf16_store_min_rows = None;
    }
    let hidden = last.data().len();
    assert_eq!(last.shape(), &[1, hidden]);
    assert_eq!(
        last.data(),
        &chunked.data()[chunked.data().len() - hidden..]
    );
    for (a, b) in test_caches(&last_caches)?
        .iter()
        .zip(&test_caches(&chunked_caches)?)
    {
        if let (
            TestCache::Full { key, value },
            TestCache::Full {
                key: key_ref,
                value: value_ref,
            },
        ) = (a, b)
        {
            assert_eq!(key.data(), key_ref.data());
            assert_eq!(value.data(), value_ref.data());
        }
    }
    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    };
    let output_diff = max_diff(chunked.data(), single.data());
    eprintln!("chunked prefill: output gap {output_diff:e}");
    assert_close(&chunked, &single, 1.0e-4, "chunked prefill output");
    let (Some(single_captures), Some(chunked_captures)) = (single_captures, chunked_captures)
    else {
        return Err(InferError::Config("captures absentes".to_string()));
    };
    assert_close(
        &chunked_captures.hidden,
        &single_captures.hidden,
        1.0e-4,
        "chunked prefill capture",
    );
    match (
        test_caches(&single_caches)?.as_slice(),
        test_caches(&chunked_caches)?.as_slice(),
    ) {
        (
            [TestCache::Linear {
                state: single_state,
            }, TestCache::Full {
                key: single_key,
                value: single_value,
            }],
            [TestCache::Linear {
                state: chunked_state,
            }, TestCache::Full {
                key: chunked_key,
                value: chunked_value,
            }],
        ) => {
            assert_close(chunked_key, single_key, 1.0e-4, "chunked prefill K");
            assert_close(chunked_value, single_value, 1.0e-4, "chunked prefill V");
            let conv_single = read_f32_buffer(&single_state.conv, single_state.conv_len)?;
            let conv_chunked = read_f32_buffer(&chunked_state.conv, chunked_state.conv_len)?;
            assert!(
                max_diff(&conv_chunked, &conv_single) <= 1.0e-4,
                "conv state"
            );
            if !single_state.ssm_bf16 {
                let ssm_single = read_f32_buffer(&single_state.ssm, single_state.ssm_len)?;
                let ssm_chunked = read_f32_buffer(&chunked_state.ssm, chunked_state.ssm_len)?;
                let ssm_diff = max_diff(&ssm_chunked, &ssm_single);
                eprintln!("chunked prefill: SSM gap {ssm_diff:e}");
                assert!(ssm_diff <= 1.0e-4, "SSM state gap {ssm_diff}");
            }
        }
        _ => {
            return Err(InferError::Dimension(
                "linear + full caches expected".to_string(),
            ))
        }
    }

    // Extension of a cold-computed prefix (copied KV, linear state advanced
    // in place): 400-row suffix, then 5 rows, shorter than a Steel block.
    for prefix_rows in [700, SEQ - 5] {
        let rows_of = |tensor: &Tensor, from: usize, to: usize, dim: usize| {
            Tensor::from_vec(
                vec![to - from, dim],
                tensor.data()[from * dim..to * dim].to_vec(),
            )
        };
        let prefix_spec = PrefillAttentionSpec {
            seq: prefix_rows,
            ..spec
        };
        // The prefix linear state advances in place: a fresh prefix per run.
        // Third run: extension into the prefix buffers (reserve of
        // 256 rows), 5-row suffix only; 400 rows fall back
        // to the copy. Last three: bf16-stored K/V, f32 prefix
        // (threshold crossed at the extension, rounded copy on the CPU), then
        // bf16 prefix included (512 chunks), copied and extended in place.
        let mut runs = Vec::with_capacity(6);
        for (mirror, in_place, store_prefix, store) in [
            (false, false, false, false),
            (true, false, false, false),
            (false, true, false, false),
            (false, false, false, true),
            (false, false, true, true),
            (false, true, true, true),
        ] {
            if store && !nax {
                continue;
            }
            executor.prefill_kv_bf16_mirror = mirror;
            executor.prefill_kv_bf16_store_min_rows = store_prefix.then_some(0);
            // 512 chunks: the 700-row prefix goes through the chunked
            // path, the only one that stores in bf16.
            let (_, prefix_caches, _) = executor.qwen_moe_prefill_resident_from(
                PrefillInput::Hidden(&rows_of(&input, 0, prefix_rows, HIDDEN)?),
                &make_layers(prefix_spec),
                prefix_spec,
                None,
                &[],
                usize::MAX,
                512,
                None,
                false,
            )?;
            let prefix = PrefillResidentPrefix {
                copy_guard: None,
                rows: prefix_rows,
                layers: prefix_caches
                    .iter()
                    .map(|cache| match cache {
                        PrefillResidentLayerCache::Full { key, value, .. } => {
                            PrefillResidentPrefixLayer::Full {
                                key: vec![key.segment()],
                                value: vec![value.segment()],
                                base: 0,
                                in_place: match (in_place, key, value) {
                                    (
                                        true,
                                        PrefillKvRows::Shared(key),
                                        PrefillKvRows::Shared(value),
                                    ) => Some([key.buffer().to_owned(), value.buffer().to_owned()]),
                                    (
                                        true,
                                        PrefillKvRows::SharedBf16(key),
                                        PrefillKvRows::SharedBf16(value),
                                    ) => Some([key.buffer().to_owned(), value.buffer().to_owned()]),
                                    _ => None,
                                },
                            }
                        }
                        PrefillResidentLayerCache::Linear { state } => {
                            PrefillResidentPrefixLayer::Linear { state }
                        }
                    })
                    .collect(),
            };
            executor.prefill_kv_bf16_store_min_rows = store.then_some(0);
            let prefix_key_before = prefix_caches
                .iter()
                .find_map(|cache| match cache {
                    PrefillResidentLayerCache::Full { key, .. } => {
                        Some(key.segment().as_f32().into_owned())
                    }
                    PrefillResidentLayerCache::Linear { .. } => None,
                })
                .unwrap_or_default();
            let (extended, extended_caches, _) = executor.qwen_moe_prefill_resident_from(
                PrefillInput::Hidden(&rows_of(&input, prefix_rows, SEQ, HIDDEN)?),
                &layers,
                spec,
                None,
                &[],
                usize::MAX,
                512,
                Some(&prefix),
                false,
            )?;
            // Copied prefix returned in full: exact length, K and V prefix
            // identical to the original snapshot.
            for (prefix_cache, extended_cache) in prefix_caches.iter().zip(&extended_caches) {
                if let (
                    PrefillResidentLayerCache::Full {
                        key: prefix_key,
                        value: prefix_value,
                        kv_dim,
                        ..
                    },
                    PrefillResidentLayerCache::Full {
                        key,
                        value,
                        placement: PrefillKvPlacement::CopiedPrefix,
                        ..
                    },
                ) = (prefix_cache, extended_cache)
                {
                    for (rows, prefix) in [(key, prefix_key), (value, prefix_value)] {
                        let rows = rows.segment().as_f32().into_owned();
                        let prefix = prefix.segment().as_f32().into_owned();
                        assert_eq!(rows.len(), SEQ * kv_dim, "copied prefix: length");
                        assert!(
                            rows[..prefix.len()]
                                .iter()
                                .zip(&prefix)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "copied prefix: content"
                        );
                    }
                }
            }
            if in_place
                && prefix_rows + 256 >= SEQ
                && crate::runtime_flags::prefill_kv_shared_enabled()
            {
                // The new rows are indeed written after the prefix.
                let mut checked = 0;
                for (prefix_cache, extended_cache) in prefix_caches.iter().zip(&extended_caches) {
                    if let (
                        PrefillResidentLayerCache::Full {
                            key:
                                prefix_key @ (PrefillKvRows::Shared(_) | PrefillKvRows::SharedBf16(_)),
                            kv_dim,
                            ..
                        },
                        PrefillResidentLayerCache::Full {
                            key: extended_key,
                            placement,
                            ..
                        },
                    ) = (prefix_cache, extended_cache)
                    {
                        // f32: owned new rows. bf16: full view
                        // derived from the prefix's, in the same allocation,
                        // which then forbids any in-place extension of the
                        // prefix (longer view alive).
                        let extended_rows = extended_key.segment().as_f32().into_owned();
                        let new_rows = match (prefix_key, extended_key) {
                            (
                                PrefillKvRows::SharedBf16(prefix),
                                PrefillKvRows::SharedBf16(rows),
                            ) => {
                                assert_eq!(*placement, PrefillKvPlacement::ExtendedInPlace);
                                assert_eq!(rows.allocation_id(), prefix.allocation_id());
                                assert_eq!(rows.len(), SEQ * kv_dim);
                                assert!(rows.is_whole() && !prefix.is_whole());
                                &extended_rows[prefix_rows * kv_dim..]
                            }
                            (PrefillKvRows::Shared(_), PrefillKvRows::Owned(_)) => {
                                assert_eq!(*placement, PrefillKvPlacement::Appended);
                                &extended_rows[..]
                            }
                            _ => panic!("in-place extension: unexpected K/V returned"),
                        };
                        let written: Vec<f32> = match prefix_key {
                            PrefillKvRows::SharedBf16(key) => {
                                crate::metal_backend::read_u16_buffer(key.buffer(), SEQ * kv_dim)?
                                    .into_iter()
                                    .map(|bits| f32::from_bits(u32::from(bits) << 16))
                                    .collect()
                            }
                            PrefillKvRows::Shared(key) => {
                                crate::metal_backend::read_f32_buffer(key.buffer(), SEQ * kv_dim)?
                            }
                            _ => unreachable!("shared view filtered by the pattern"),
                        };
                        assert_eq!(
                            &written[prefix_rows * kv_dim..],
                            new_rows,
                            "in-place extension"
                        );
                        assert_eq!(
                            &written[..prefix_rows * kv_dim],
                            prefix_key_before.as_slice(),
                            "prefix intact after in-place extension"
                        );
                        checked += 1;
                    }
                }
                assert_eq!(checked, 1, "in-place extension not taken");
            }
            runs.push((extended.into_tensor(HIDDEN)?, extended_caches));
        }
        executor.prefill_kv_bf16_mirror = false;
        executor.prefill_kv_bf16_store_min_rows = None;
        if nax {
            let (stored_in_place, stored_in_place_caches) =
                runs.pop().expect("invariant: six runs");
            let (stored, stored_caches) = runs.pop().expect("invariant: six runs");
            // Copied bf16 prefix: full view of a new buffer that replaces the
            // prefix, with the reserve of a cold prefill.
            if crate::runtime_flags::prefill_kv_shared_enabled() {
                assert!(stored_caches.iter().any(|cache| matches!(
                    cache,
                    PrefillResidentLayerCache::Full {
                        key: PrefillKvRows::SharedBf16(_),
                        placement: PrefillKvPlacement::CopiedPrefix,
                        ..
                    }
                )));
            }
            let (crossed, crossed_caches) = runs.pop().expect("invariant: six runs");
            let reference = &runs[0];
            for (output, caches, label) in [
                (
                    &crossed,
                    &crossed_caches,
                    "bf16 K/V extension of an f32 prefix",
                ),
                (&stored, &stored_caches, "bf16 K/V extension"),
                (
                    &stored_in_place,
                    &stored_in_place_caches,
                    "bf16 K/V in-place extension",
                ),
            ] {
                assert_bit_exact(output, &reference.0, label);
                assert_full_kv_bf16_of(caches, &reference.1, label)?;
            }
        }
        let (in_place, in_place_caches) = runs.pop().expect("invariant: three runs");
        let (mirrored, mirrored_caches) = runs.pop().expect("invariant: three runs");
        let (extended, extended_caches) = runs.pop().expect("invariant: three runs");
        assert_bit_exact(&in_place, &extended, "in-place extension");
        assert_full_kv_bit_exact(&in_place_caches, &extended_caches, "in-place extension K/V")?;
        assert_bit_exact(&mirrored, &extended, "bf16 mirror extension");
        assert_full_kv_bit_exact(
            &mirrored_caches,
            &extended_caches,
            "bf16 mirror K/V extension",
        )?;
        assert_close(
            &extended,
            &rows_of(&single, prefix_rows, SEQ, HIDDEN)?,
            1.0e-4,
            "extension output",
        );
        match (
            test_caches(&single_caches)?.as_slice(),
            test_caches(&extended_caches)?.as_slice(),
        ) {
            (
                [TestCache::Linear {
                    state: single_state,
                }, TestCache::Full {
                    key: single_key,
                    value: single_value,
                }],
                [TestCache::Linear {
                    state: extended_state,
                }, TestCache::Full {
                    key: extended_key,
                    value: extended_value,
                }],
            ) => {
                let kv_dim = KV_HEADS * HEAD_DIM;
                assert_close(
                    extended_key,
                    &rows_of(single_key, prefix_rows, SEQ, kv_dim)?,
                    1.0e-4,
                    "extension K",
                );
                assert_close(
                    extended_value,
                    &rows_of(single_value, prefix_rows, SEQ, kv_dim)?,
                    1.0e-4,
                    "extension V",
                );
                let conv_single = read_f32_buffer(&single_state.conv, single_state.conv_len)?;
                let conv_extended = read_f32_buffer(&extended_state.conv, extended_state.conv_len)?;
                assert!(
                    max_diff(&conv_extended, &conv_single) <= 1.0e-4,
                    "extension conv"
                );
                // The SSM state after the last row is the one decode resumes from.
                let ssm_single = read_f32_buffer(&single_state.ssm, single_state.ssm_len)?;
                let ssm_extended = read_f32_buffer(&extended_state.ssm, extended_state.ssm_len)?;
                assert!(
                    max_diff(&ssm_extended, &ssm_single) <= 1.0e-4,
                    "extension ssm"
                );
            }
            _ => {
                return Err(InferError::Dimension(
                    "extended linear + full caches expected".to_string(),
                ))
            }
        }
    }
    Ok(())
}

/// K and V `[rows, kv_dim]` of a simulated cache state (one full layer).
type KvPair = (PrefillKvRows, PrefillKvRows);

/// Multi-turn serve flow on a single full-attention layer (K/V
/// independent of the chunking, so byte-comparable to the
/// cold prefill): memorized boundary then tail extended in place,
/// turn state released, next turn from the block. The extensions
/// stay in the cold prefill allocation as long as no longer
/// view lives; otherwise (live view, exhausted reserve, f32 prefix) they
/// copy, without touching the published rows.
#[test]
fn prefill_kv_extends_in_place_across_serve_turns() -> Result<()> {
    let Some(mut executor) = test_executor()? else {
        return Ok(());
    };
    if executor.causal_attention_prefill_steel_nax_d256.is_none() {
        executor.causal_attention_prefill_steel_nax_d256 =
            super::super::pipelines::compile_steel_causal_nax_attention(
                &executor.device,
                STEEL_ATTENTION_NAX_KERNELS,
                super::super::attention::NAX_CAUSAL_ATTN_BQ64,
            );
    }
    // bf16 storage requires the NAX; the views, the shared K/V.
    if executor.causal_attention_prefill_steel_nax_d256.is_none()
        || !crate::runtime_flags::prefill_kv_shared_enabled()
    {
        eprintln!("multi-turn in-place extension skipped: NAX or shared K/V absent");
        return Ok(());
    }
    executor.prefill_kv_bf16_mirror = false;
    const HIDDEN: usize = 64;
    const Q_HEADS: usize = 16;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const INTER: usize = 32;
    const KV_DIM: usize = KV_HEADS * HEAD_DIM;
    // Blocks of 256 rows: boundary 1024 (turn 1), 1280 (turn 2); reserve
    // of 1000 rows behind the cold prefill, exhausted beyond 2024.
    const BLOCK_1: usize = 1024;
    const TURN_1: usize = 1100;
    const BLOCK_2: usize = 1280;
    const TURN_2: usize = 1350;
    const RESERVE: usize = 1000;
    // Beyond the turn 1 reserve: the caller's plus one eighth
    // of the prompt (`PREFILL_KV_RESERVE_GROWTH_DIVISOR`).
    const TOTAL: usize = BLOCK_1 + RESERVE + BLOCK_1 / 8 + 30;

    let input = deterministic_tensor(TOTAL, HIDDEN, 811, 0.5)?;
    // Another conversation on the same block: its new rows differ,
    // a rewrite of the published rows would show.
    let branch = deterministic_tensor(TOTAL, HIDDEN, 911, 0.5)?;
    let input_norm = deterministic_norm(HIDDEN, 821)?;
    let post_norm = deterministic_norm(HIDDEN, 823)?;
    let gate = Linear::new(deterministic_tensor(INTER, HIDDEN, 827, 0.1)?, None)?;
    let up = Linear::new(deterministic_tensor(INTER, HIDDEN, 829, 0.1)?, None)?;
    let down = Linear::new(deterministic_tensor(HIDDEN, INTER, 839, 0.1)?, None)?;
    let q_norm = deterministic_norm(HEAD_DIM, 853)?;
    let k_norm = deterministic_norm(HEAD_DIM, 857)?;
    let q_proj = Linear::new(
        deterministic_tensor(2 * Q_HEADS * HEAD_DIM, HIDDEN, 859, 0.06)?,
        None,
    )?;
    let k_proj = Linear::new(deterministic_tensor(KV_DIM, HIDDEN, 863, 0.06)?, None)?;
    let v_proj = Linear::new(deterministic_tensor(KV_DIM, HIDDEN, 877, 0.06)?, None)?;
    let o_proj = Linear::new(
        deterministic_tensor(HIDDEN, Q_HEADS * HEAD_DIM, 881, 0.02)?,
        None,
    )?;
    let spec_of = |seq| PrefillAttentionSpec {
        seq,
        hidden_dim: HIDDEN,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rope_dims: 64,
        rope_frequency_dim: 64,
        rope_theta: 10_000_000.0,
        attn_scalar: HEAD_DIM as f32,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };
    let layers_of = |seq| {
        [PrefillMoeLayer {
            input_norm: &input_norm,
            attention: PrefillAttentionLayer::Full {
                q_proj: &q_proj,
                k_proj: &k_proj,
                v_proj: &v_proj,
                o_proj: &o_proj,
                q_norm: &q_norm,
                k_norm: &k_norm,
                gated: true,
                sinks: None,
            },
            attention_spec: spec_of(seq),
            post_norm: &post_norm,
            post_norm_before_residual: false,
            tail: PrefillMoeTail::Dense {
                gate_proj: &gate,
                up_proj: &up,
                down_proj: &down,
            },
        }]
    };
    let rows = |source: &Tensor, from: usize, to: usize| {
        Tensor::from_vec(
            vec![to - from, HIDDEN],
            source.data()[from * HIDDEN..to * HIDDEN].to_vec(),
        )
    };
    let only_full =
        |caches: Vec<PrefillResidentLayerCache>| -> Result<(KvPair, PrefillKvPlacement)> {
            match caches.into_iter().next() {
                Some(PrefillResidentLayerCache::Full {
                    key,
                    value,
                    placement,
                    ..
                }) => Ok(((key, value), placement)),
                _ => Err(InferError::Dimension("full cache expected".to_string())),
            }
        };
    // Cold prefill of `[0, seq)` in chunks of 512 (bf16 storage).
    let cold = |executor: &MetalExecutor, seq: usize| -> Result<KvPair> {
        let (_, caches, _) = super::super::with_prefill_kv_reserve(RESERVE, || {
            executor.qwen_moe_prefill_resident_from(
                PrefillInput::Hidden(&rows(&input, 0, seq)?),
                &layers_of(seq),
                spec_of(seq),
                None,
                &[],
                usize::MAX,
                512,
                None,
                false,
            )
        })?;
        Ok(only_full(caches)?.0)
    };
    // Extension of `state` (`from` rows) up to `to`, like
    // `prefill_extend_resident`: in-place buffers if the state has a single view.
    let extend = |executor: &MetalExecutor,
                  source: &Tensor,
                  state: &KvPair,
                  from: usize,
                  to: usize|
     -> Result<(KvPair, PrefillKvPlacement)> {
        let in_place = match state {
            (PrefillKvRows::SharedBf16(key), PrefillKvRows::SharedBf16(value)) => {
                Some([key.buffer().to_owned(), value.buffer().to_owned()])
            }
            (PrefillKvRows::Shared(key), PrefillKvRows::Shared(value)) => {
                Some([key.buffer().to_owned(), value.buffer().to_owned()])
            }
            _ => None,
        };
        let prefix = PrefillResidentPrefix {
            copy_guard: None,
            rows: from,
            layers: vec![PrefillResidentPrefixLayer::Full {
                key: vec![state.0.segment()],
                value: vec![state.1.segment()],
                in_place,
                base: 0,
            }],
        };
        let (_, caches, _) = executor.qwen_moe_prefill_resident_from(
            PrefillInput::Hidden(&rows(source, from, to)?),
            &layers_of(to),
            spec_of(to),
            None,
            &[],
            usize::MAX,
            512,
            Some(&prefix),
            false,
        )?;
        only_full(caches)
    };
    let allocation = |rows: &PrefillKvRows| match rows {
        PrefillKvRows::SharedBf16(rows) => Some(rows.allocation_id()),
        _ => None,
    };
    let bits = |rows: &PrefillKvRows| -> Vec<u16> {
        match rows {
            PrefillKvRows::SharedBf16(rows) => rows.as_slice().to_vec(),
            PrefillKvRows::OwnedBf16(data) => data.clone(),
            _ => Vec::new(),
        }
    };
    let assert_whole_of = |state: &KvPair, seq: usize, label: &str| {
        for rows in [&state.0, &state.1] {
            assert!(
                matches!(rows, PrefillKvRows::SharedBf16(_)),
                "{label}: bf16 view expected"
            );
            assert_eq!(rows.len(), seq * KV_DIM, "{label}: length");
        }
    };

    executor.prefill_kv_bf16_store_min_rows = Some(0);
    // Turn 1: memorized cold block (clone of the state), tail in place.
    let mut live = cold(&executor, BLOCK_1)?;
    let home = allocation(&live.0).expect("invariant: shared bf16 cold prefill");
    let block_1 = live.clone();
    let (tail, placement) = extend(&executor, &input, &live, BLOCK_1, TURN_1)?;
    assert_eq!(
        placement,
        PrefillKvPlacement::ExtendedInPlace,
        "tour 1 : queue"
    );
    assert_eq!(allocation(&tail.0), Some(home), "turn 1: same allocation");
    assert_whole_of(&tail, TURN_1, "tour 1");
    // The cache replaces its segments: the turn's old view dies.
    live = tail;

    // Race: the block was whole when the live state extended it; a
    // longer view now lives, its extension copies, and the rows
    // that the live state exposes do not move.
    let published: &[u16] = match &live.0 {
        PrefillKvRows::SharedBf16(rows) => rows.as_slice(),
        _ => unreachable!("invariant: view checked above"),
    };
    let published_before = published.to_vec();
    let (copied, placement) = extend(&executor, &branch, &block_1, BLOCK_1, BLOCK_2)?;
    assert_eq!(
        published,
        published_before.as_slice(),
        "published slices intact"
    );
    assert_eq!(
        placement,
        PrefillKvPlacement::CopiedPrefix,
        "block under a live view"
    );
    assert_ne!(allocation(&copied.0), Some(home), "copy into a new buffer");
    drop(copied);

    // End of turn 1: the live state is released, the block stays.
    drop(live);
    // Turn 2 from the block: next boundary, then tail, in place.
    let (mut live, placement) = extend(&executor, &input, &block_1, BLOCK_1, BLOCK_2)?;
    assert_eq!(
        placement,
        PrefillKvPlacement::ExtendedInPlace,
        "tour 2 : bloc"
    );
    assert_eq!(allocation(&live.0), Some(home), "turn 2: same allocation");
    let block_2 = live.clone();
    let (tail, placement) = extend(&executor, &input, &live, BLOCK_2, TURN_2)?;
    assert_eq!(
        placement,
        PrefillKvPlacement::ExtendedInPlace,
        "tour 2 : queue"
    );
    assert_eq!(
        allocation(&tail.0),
        Some(home),
        "turn 2: tail same allocation"
    );
    live = tail;
    assert_whole_of(&live, TURN_2, "tour 2");
    // Same bytes as a cold prefill of the whole prompt.
    let reference = cold(&executor, TURN_2)?;
    assert_eq!(bits(&live.0), bits(&reference.0), "turn 2: K vs cold");
    assert_eq!(bits(&live.1), bits(&reference.1), "turn 2: V vs cold");
    drop(reference);
    // The memorized blocks keep their rows.
    assert_eq!(
        bits(&block_1.0),
        bits(&live.0)[..BLOCK_1 * KV_DIM],
        "bloc 1 intact"
    );
    assert_eq!(
        bits(&block_2.0),
        bits(&live.0)[..BLOCK_2 * KV_DIM],
        "bloc 2 intact"
    );

    // Decoder cache: an older entry extended again copies
    // as long as a longer view lives.
    let (copied, placement) = extend(&executor, &input, &block_2, BLOCK_2, TURN_2)?;
    assert_eq!(placement, PrefillKvPlacement::CopiedPrefix, "old entry");
    assert_eq!(bits(&copied.0), bits(&live.0), "identical copy");
    drop(copied);

    // Reserve exhausted: copy, correct.
    let (beyond, placement) = extend(&executor, &input, &live, TURN_2, TOTAL)?;
    assert_eq!(
        placement,
        PrefillKvPlacement::CopiedPrefix,
        "reserve exhausted"
    );
    assert_ne!(allocation(&beyond.0), Some(home));
    assert_eq!(
        bits(&beyond.0)[..TURN_2 * KV_DIM],
        bits(&live.0),
        "copied prefix"
    );
    drop((beyond, live, block_1, block_2));

    // f32 prefix (under the bf16 threshold): never extended in place in bf16,
    // only the new rows start over, owned.
    executor.prefill_kv_bf16_store_min_rows = Some(TURN_1);
    let f32_block = cold(&executor, BLOCK_1)?;
    assert!(matches!(f32_block.0, PrefillKvRows::Shared(_)));
    executor.prefill_kv_bf16_store_min_rows = Some(0);
    let (crossed, placement) = extend(&executor, &input, &f32_block, BLOCK_1, TURN_1)?;
    assert_eq!(placement, PrefillKvPlacement::Appended, "f32 prefix");
    assert!(matches!(crossed.0, PrefillKvRows::OwnedBf16(_)));
    executor.prefill_kv_bf16_store_min_rows = None;
    Ok(())
}

/// Same GPU trajectory and same chunks: only the range of the copies changes.
#[test]
#[ignore = "Metal GPU required"]
fn prefill_resident_capture_tail_matches_full() -> Result<()> {
    // The timestamps force a single chunk, which would invalidate this oracle.
    if crate::runtime_flags::gpu_timestamps_enabled() {
        eprintln!("prefill_resident_capture_tail_matches_full skipped: GPU timestamps active");
        return Ok(());
    }
    let executor = MetalExecutor::new()?;
    const SEQ: usize = 19;
    const HIDDEN: usize = 32;
    const HEAD: usize = 128;
    const KEEP: usize = 8;
    const CHUNK: usize = 8;
    let input = deterministic_tensor(SEQ, HIDDEN, 601, 0.5)?;
    let input_norm = deterministic_norm(HIDDEN, 607)?;
    let post_norm = deterministic_norm(HIDDEN, 613)?;
    let q_norm = deterministic_norm(HEAD, 617)?;
    let k_norm = deterministic_norm(HEAD, 619)?;
    let q = Linear::new(deterministic_tensor(2 * HEAD, HIDDEN, 631, 0.08)?, None)?;
    let k = Linear::new(deterministic_tensor(HEAD, HIDDEN, 641, 0.07)?, None)?;
    let v = Linear::new(deterministic_tensor(HEAD, HIDDEN, 643, 0.06)?, None)?;
    let o = Linear::new(deterministic_tensor(HIDDEN, 2 * HEAD, 647, 0.05)?, None)?;
    let gate = Linear::new(deterministic_tensor(16, HIDDEN, 653, 0.1)?, None)?;
    let up = Linear::new(deterministic_tensor(16, HIDDEN, 659, 0.1)?, None)?;
    let down = Linear::new(deterministic_tensor(HIDDEN, 16, 661, 0.1)?, None)?;
    let spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 2,
        kv_heads: 1,
        head_dim: HEAD,
        rope_dims: HEAD,
        rope_frequency_dim: HEAD,
        rope_theta: 10_000.0,
        attn_scalar: HEAD as f32,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };
    // The sinks guarantee a shifted attention even without Steel/NAX.
    let sinks = Tensor::from_vec(vec![2], vec![0.0_f32, 0.5])?;
    let make_layers = |spec| {
        std::array::from_fn::<_, 2, _>(|_| PrefillMoeLayer {
            input_norm: &input_norm,
            attention: PrefillAttentionLayer::Full {
                q_proj: &q,
                k_proj: &k,
                v_proj: &v,
                o_proj: &o,
                q_norm: &q_norm,
                k_norm: &k_norm,
                gated: false,
                sinks: Some(&sinks),
            },
            attention_spec: spec,
            post_norm: &post_norm,
            post_norm_before_residual: false,
            tail: PrefillMoeTail::Dense {
                gate_proj: &gate,
                up_proj: &up,
                down_proj: &down,
            },
        })
    };
    let layers = make_layers(spec);
    assert!(executor.prefill_resident_extend_supported(&layers));
    // Cold: 7/7/5 rows, tail [11, 19), first chunk outside the range.
    // After a prefix of 3: 8/8 rows, tail [11, 19); KEEP=9 straddles both.
    for start in [0, 3] {
        let prefix_input =
            Tensor::from_vec(vec![start, HIDDEN], input.data()[..start * HIDDEN].to_vec())?;
        let prefix_spec = PrefillAttentionSpec { seq: start, ..spec };
        let prefix_caches = if start == 0 {
            Vec::new()
        } else {
            executor
                .qwen_moe_prefill_resident_with_captures(
                    PrefillInput::Hidden(&prefix_input),
                    &make_layers(prefix_spec),
                    prefix_spec,
                    None,
                    &[],
                    usize::MAX,
                    CHUNK,
                    false,
                )?
                .1
        };
        let prefix = PrefillResidentPrefix {
            copy_guard: None,
            rows: start,
            layers: prefix_caches
                .iter()
                .map(|cache| match cache {
                    PrefillResidentLayerCache::Full {
                        key, value, base, ..
                    } => PrefillResidentPrefixLayer::Full {
                        key: vec![key.segment()],
                        value: vec![value.segment()],
                        base: *base,
                        in_place: None,
                    },
                    PrefillResidentLayerCache::Linear { state } => {
                        PrefillResidentPrefixLayer::Linear { state }
                    }
                })
                .collect(),
        };
        let suffix = Tensor::from_vec(
            vec![SEQ - start, HIDDEN],
            input.data()[start * HIDDEN..].to_vec(),
        )?;
        let run = |keep| -> Result<PrefillCaptures> {
            let (_, _, captures) = executor.qwen_moe_prefill_resident_from(
                PrefillInput::Hidden(&suffix),
                &layers,
                spec,
                None,
                &[1, 0],
                keep,
                CHUNK,
                (start > 0).then_some(&prefix),
                false,
            )?;
            captures.ok_or_else(|| InferError::Config("captures absentes".to_string()))
        };
        let PrefillCaptures {
            from: full_from,
            hidden: full,
        } = run(usize::MAX)?;
        assert_eq!(full_from, start);
        for keep in [KEEP, KEEP + 1, 1, SEQ, usize::MAX] {
            let PrefillCaptures {
                from,
                hidden: bounded,
            } = run(keep)?;
            let kept = keep.min(SEQ - start);
            assert_eq!(from, SEQ - kept);
            assert_eq!(bounded.shape(), &[kept, 2 * HIDDEN]);
            let expected = Tensor::from_vec(
                vec![kept, 2 * HIDDEN],
                full.data()[(from - full_from) * 2 * HIDDEN..].to_vec(),
            )?;
            assert_bit_exact(&bounded, &expected, "tail of the resident captures");
        }
    }
    Ok(())
}

/// The full hidden of the old path is the oracle; the integrated seed must
/// keep its bits, the trunk states and the snapshot allocations.
fn check_mtp_seed_streamed(
    executor: &MetalExecutor,
    seq: usize,
    chunk_rows: usize,
    bf16: bool,
) -> Result<()> {
    if private_scratch_enabled() {
        assert_eq!(
            executor
                .private_f32_buffer(1, "mtp_seed_scratch_probe")?
                .storage_mode(),
            metal::MTLStorageMode::Private,
        );
    }
    const HIDDEN: usize = 64;
    // 27B global attention: d256, GQA 6, output gate without sinks.
    const Q_HEADS: usize = 24;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 256;
    const INTER: usize = 32;
    // 27B production path: dk128/dv128, conv kernel 4.
    let linear_spec = LinearAttentionStepSpec {
        num_key_heads: 1,
        num_value_heads: 2,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1.0e-6,
        l2_qk_sigmoid_gate: false,
    };
    let dims = LinearAttnResidentDims {
        in_dim: HIDDEN,
        conv_dim: 512,
        value_dim: 256,
        key_dim: 128,
    };

    let input = deterministic_tensor(seq, HIDDEN, 601, 0.5)?;
    let input_norm = deterministic_norm(HIDDEN, 607)?;
    let post_norm = deterministic_norm(HIDDEN, 613)?;
    let gate = Linear::new(deterministic_tensor(INTER, HIDDEN, 617, 0.1)?, None)?;
    let up = Linear::new(deterministic_tensor(INTER, HIDDEN, 619, 0.1)?, None)?;
    let down = Linear::new(deterministic_tensor(HIDDEN, INTER, 631, 0.1)?, None)?;
    let in_proj_qkv = Linear::new(deterministic_tensor(512, HIDDEN, 641, 0.08)?, None)?;
    let in_proj_z = Linear::new(deterministic_tensor(256, HIDDEN, 643, 0.08)?, None)?;
    let in_proj_b = Linear::new(deterministic_tensor(2, HIDDEN, 647, 0.08)?, None)?;
    let in_proj_a = Linear::new(deterministic_tensor(2, HIDDEN, 653, 0.08)?, None)?;
    let out_proj = Linear::new(deterministic_tensor(HIDDEN, 256, 659, 0.05)?, None)?;
    let conv_weight = Tensor::from_vec(
        vec![512, 4, 1],
        deterministic_tensor(512, 4, 661, 0.3)?.data().to_vec(),
    )?;
    let a_log = [0.1_f32, -0.2];
    let dt_bias = [0.05_f32, 0.15];
    let norm_weight = deterministic_norm(128, 673)?;
    let q_norm = deterministic_norm(HEAD_DIM, 677)?;
    let k_norm = deterministic_norm(HEAD_DIM, 683)?;
    let q_proj = Linear::new(
        deterministic_tensor(2 * Q_HEADS * HEAD_DIM, HIDDEN, 691, 0.06)?,
        None,
    )?;
    let k_proj = Linear::new(
        deterministic_tensor(KV_HEADS * HEAD_DIM, HIDDEN, 701, 0.06)?,
        None,
    )?;
    let v_proj = Linear::new(
        deterministic_tensor(KV_HEADS * HEAD_DIM, HIDDEN, 709, 0.06)?,
        None,
    )?;
    let o_proj = Linear::new(
        deterministic_tensor(HIDDEN, Q_HEADS * HEAD_DIM, 719, 0.02)?,
        None,
    )?;
    let spec = PrefillAttentionSpec {
        seq,
        hidden_dim: HIDDEN,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rope_dims: 64,
        rope_frequency_dim: 64,
        rope_theta: 10_000_000.0,
        attn_scalar: HEAD_DIM as f32,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };
    let tail = PrefillMoeTail::Dense {
        gate_proj: &gate,
        up_proj: &up,
        down_proj: &down,
    };
    let make_layers = |spec: PrefillAttentionSpec| {
        [
            PrefillMoeLayer {
                input_norm: &input_norm,
                attention: PrefillAttentionLayer::Linear {
                    weights: LinearAttnResidentWeights {
                        in_proj_qkv: &in_proj_qkv,
                        in_proj_z: &in_proj_z,
                        in_proj_b: &in_proj_b,
                        in_proj_a: &in_proj_a,
                        out_proj: &out_proj,
                        conv_weight: &conv_weight,
                        a_log: &a_log,
                        dt_bias: &dt_bias,
                        norm_weight: norm_weight.data(),
                    },
                    spec: linear_spec,
                    dims,
                },
                attention_spec: spec,
                post_norm: &post_norm,
                post_norm_before_residual: false,
                tail,
            },
            PrefillMoeLayer {
                input_norm: &input_norm,
                attention: PrefillAttentionLayer::Full {
                    q_proj: &q_proj,
                    k_proj: &k_proj,
                    v_proj: &v_proj,
                    o_proj: &o_proj,
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    gated: true,
                    sinks: None,
                },
                attention_spec: spec,
                post_norm: &post_norm,
                post_norm_before_residual: false,
                tail,
            },
        ]
    };
    let layers = make_layers(spec);
    assert!(executor.prefill_resident_extend_supported(&layers));
    let embedding = EmbeddingWeight::Dense(deterministic_tensor(97, HIDDEN, 727, 0.5)?);
    let tokens: Vec<usize> = (0..seq).map(|i| (i * 31 + 7) % 97).collect();
    let final_norm = deterministic_norm(HIDDEN, 731)?;
    let fc = Linear::new(deterministic_tensor(HIDDEN, 2 * HIDDEN, 739, 0.1)?, None)?;
    let weights = MtpSeedWeights {
        embed_tokens: &embedding,
        embed_scale: 1.0,
        embed_recast_bf16: false,
        pre_fc_norm_embedding: &input_norm,
        pre_fc_norm_hidden: &post_norm,
        fc: &fc,
        input_norm: &input_norm,
        k_proj: &k_proj,
        v_proj: &v_proj,
        k_norm: &k_norm,
    };
    let seed_spec = PrefillAttentionSpec {
        window: None,
        ..spec
    };
    let (expected, expected_caches, _) = executor.qwen_moe_prefill_resident_with_captures(
        PrefillInput::Hidden(&input),
        &layers,
        spec,
        None,
        &[],
        usize::MAX,
        chunk_rows,
        false,
    )?;
    let expected = expected.into_tensor(HIDDEN)?;
    let raw = executor.shared_f32_rows_for_test(expected.data())?;
    let mut expected_k = Vec::new();
    let mut expected_v = Vec::new();
    {
        // The old path allocates the exact shape of the last block. Isolate
        // its scratch so as not to mask an allocation of the integrated path.
        let _reference_namespace = install_scratch_namespace(u64::MAX);
        for (index, tokens) in tokens[1..].chunks(1024).enumerate() {
            let (k, v) = executor.mtp_seed_kv_rows(
                tokens,
                MtpSeedStates::Raw {
                    rows: &raw,
                    first_row: index * 1024,
                    final_norm: &final_norm,
                },
                weights,
                PrefillAttentionSpec {
                    seq: tokens.len(),
                    ..seed_spec
                },
                index * 1024,
            )?;
            if bf16 {
                let (compact_k, compact_v) = executor.mtp_seed_bf16_rows(
                    tokens,
                    MtpSeedStates::Raw {
                        rows: &raw,
                        first_row: index * 1024,
                        final_norm: &final_norm,
                    },
                    weights,
                    PrefillAttentionSpec {
                        seq: tokens.len(),
                        ..seed_spec
                    },
                    index * 1024,
                )?;
                for (compact, reference) in [(compact_k, &k), (compact_v, &v)] {
                    let PrefillKvRows::SharedBf16(compact) = compact else {
                        return Err(InferError::Config("shared bf16 suffix expected".into()));
                    };
                    assert!(reference.data().iter().all(|value| value.is_finite()));
                    let rounded: Vec<u16> = reference
                        .data()
                        .iter()
                        .map(|value| {
                            let bits = value.to_bits();
                            (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
                        })
                        .collect();
                    assert_eq!(
                        compact.as_slice(),
                        rounded,
                        "bf16 suffix identical to the f32 seed"
                    );
                }
            }
            expected_k.extend_from_slice(k.data());
            expected_v.extend_from_slice(v.data());
        }
    }
    let mut seed = MtpPrefillSeed::new(
        executor,
        weights,
        seed_spec,
        &final_norm,
        &tokens[1..],
        1024,
        bf16.then_some(seq + 16),
    )?;
    let (actual, actual_caches, _) = executor.qwen_moe_prefill_resident_with_mtp(
        PrefillInput::Hidden(&input),
        &layers,
        spec,
        None,
        &[],
        usize::MAX,
        chunk_rows,
        None,
        true,
        Some(&mut seed),
    )?;
    if seq - 1 > 1024 {
        let scratch = executor.scratch_buffers.lock().expect("test scratch");
        for (label, width) in [
            ("mtp_seed_states_normed", HIDDEN),
            ("mtp_seed_concat", 2 * HIDDEN),
            ("mtp_seed_fc", HIDDEN),
            ("mtp_seed_normed", HIDDEN),
            ("mtp_seed_embedding", HIDDEN),
            ("mtp_seed_k", KV_HEADS * HEAD_DIM),
            ("mtp_seed_k_rope", KV_HEADS * HEAD_DIM),
            ("mtp_seed_v", KV_HEADS * HEAD_DIM),
        ] {
            let lengths: Vec<_> = scratch
                .entries
                .keys()
                .filter(|key| key.namespace == 0 && key.label == label)
                .map(|key| key.len)
                .collect();
            assert_eq!(lengths, [1024 * width], "reused capacity: {label}");
        }
    }
    // Even with a private scratch, only one output row can be allocated.
    let output_floats = super::resident::FINAL_OUTPUT_FLOATS.with(Cell::get);
    if private_scratch_enabled() {
        assert_eq!(output_floats, HIDDEN);
    } else {
        assert!(output_floats <= HIDDEN);
    }
    assert_eq!(actual.len(), HIDDEN);
    assert_bit_exact(
        &actual.into_tensor(HIDDEN)?,
        &Tensor::row(expected.last_row()?.to_vec())?,
        "last MTP hidden",
    );
    assert_full_kv_bit_exact(&actual_caches, &expected_caches, "MTP trunk K/V")?;
    for (actual, expected) in actual_caches.iter().zip(&expected_caches) {
        if let (
            PrefillResidentLayerCache::Linear { state: a },
            PrefillResidentLayerCache::Linear { state: b },
        ) = (actual, expected)
        {
            assert_eq!(a.ssm_bf16, b.ssm_bf16);
            for (a, b, len, bf16) in [
                (&a.conv, &b.conv, a.conv_len, false),
                (&a.ssm, &b.ssm, a.ssm_len, a.ssm_bf16),
            ] {
                if bf16 {
                    assert_eq!(read_u16_buffer(a, len)?, read_u16_buffer(b, len)?);
                } else {
                    assert_eq!(
                        read_f32_buffer(a, len)?
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        read_f32_buffer(b, len)?
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                    );
                }
            }
        }
    }
    let (k, v) = seed.into_rows()?;
    if bf16 {
        return check_mtp_bf16_adoption(
            executor,
            [k, v],
            [&expected_k, &expected_v],
            (seq - 1, seq + 16),
            (Q_HEADS, KV_HEADS, HEAD_DIM),
        );
    }
    let (PrefillKvRows::Shared(k), PrefillKvRows::Shared(v)) = (k, v) else {
        return Err(InferError::Dimension("MTP history not shared".to_string()));
    };
    for (rows, expected) in [(&k, &expected_k), (&v, &expected_v)] {
        assert_eq!(rows.len(), (seq - 1) * KV_HEADS * HEAD_DIM);
        assert_eq!(
            rows.as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        let snapshot = rows.clone();
        assert_eq!(snapshot.allocation_id(), rows.allocation_id());
        assert_eq!(snapshot.as_slice().as_ptr(), rows.as_slice().as_ptr());
    }
    // The arena receives the GPU segments through its existing path, with no CPU Vec.
    let state = crate::decode_resident::DecodeResidentState::new(executor.device().to_owned())?;
    for create in [
        crate::decode_resident::DecodeResidentState::full_attention_f32_for_test,
        crate::decode_resident::DecodeResidentState::full_attention_bf16_for_test,
    ] {
        let mut actual = create(&state, seq, Q_HEADS, KV_HEADS, HEAD_DIM)?;
        let mut expected = create(&state, seq, Q_HEADS, KV_HEADS, HEAD_DIM)?;
        use crate::decode_resident::KvSegment;
        actual.seed_segments(&[KvSegment::Shared(&k)], &[KvSegment::Shared(&v)], seq - 1)?;
        expected.seed_segments(
            &[KvSegment::Cpu(&expected_k)],
            &[KvSegment::Cpu(&expected_v)],
            seq - 1,
        )?;
        if actual.format() == crate::decode_resident::KvFormat::Bf16 {
            // Compare the stored bytes, not just widened floats.
            for (a, b) in [
                (actual.keys(), expected.keys()),
                (actual.values(), expected.values()),
            ] {
                assert_eq!(
                    read_u16_buffer(a.buffer(), (seq - 1) * KV_HEADS * HEAD_DIM)?,
                    read_u16_buffer(b.buffer(), (seq - 1) * KV_HEADS * HEAD_DIM)?,
                    "seed bf16 KV with reused capacities",
                );
            }
        }
        let (ak, av) = actual.read_rows(0, seq - 1)?;
        let (ek, ev) = expected.read_rows(0, seq - 1)?;
        for (a, b) in [(ak, ek), (av, ev)] {
            assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn mtp_seed_partial_903_reuses_capacity_and_preserves_bf16_bytes() -> Result<()> {
    // Same tail as T=261000: 261000 - 1 = 254 * 1024 + 903.
    // Small synthetic matrices, no weight file.
    let Some(executor) = test_executor()? else {
        eprintln!("synthetic MTP seed not run: no Metal device");
        return Ok(());
    };
    check_mtp_seed_streamed(&executor, 1024 + 903 + 1, 1500, false)
}

#[test]
#[ignore = "Metal device required, synthetic data"]
fn mtp_seed_streamed_4097_bit_exact() -> Result<()> {
    check_mtp_seed_streamed(&MetalExecutor::new()?, 4097, 4096, false)
}

#[test]
#[ignore = "Metal device required, synthetic data"]
fn mtp_seed_streamed_8297_bit_exact() -> Result<()> {
    // Split not aligned to the seed blocks, with a 104-row tail.
    check_mtp_seed_streamed(&MetalExecutor::new()?, 8297, 1500, false)
}

#[test]
#[ignore = "Metal device required, synthetic data"]
fn mtp_seed_streamed_32768_bit_exact() -> Result<()> {
    check_mtp_seed_streamed(&MetalExecutor::new()?, 32768, 4096, false)
}

#[test]
#[ignore = "Metal device required, synthetic data"]
fn mtp_seed_streamed_private_scratch_bit_exact() -> Result<()> {
    crate::metal_backend::flags::with_private_scratch_override(true, || {
        assert!(private_scratch_enabled());
        // The final blit must stay bounded, with and without a chunk boundary.
        check_mtp_seed_streamed(&MetalExecutor::new()?, 129, 4096, false)?;
        check_mtp_seed_streamed(&MetalExecutor::new()?, 4097, 4096, false)
    })
}

/// The same resident phases, with or without alias, must keep the bits
/// through GDN -> gated attention -> MLP, including the short chunk.
#[test]
fn prefill_mixed_phase_aliases_match_distinct_storage_bit_exact() -> Result<()> {
    for private in [false, true] {
        with_private_scratch_override(private, check_mixed_phase_aliases)?;
    }
    Ok(())
}

fn check_mixed_phase_aliases() -> Result<()> {
    use super::scratch_phases::test_support::with_phase_allocations;

    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    // Aligned chunks (`runtime_flags::prefix_align`): 320 then 319.
    const SEQ: usize = 639;
    const CHUNK: usize = 320;
    const HIDDEN: usize = 64;
    const Q_HEADS: usize = 16;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const INTER: usize = 32;
    const VALUE_DIM: usize = Q_HEADS * HEAD_DIM;
    const VALUE_HEADS: usize = VALUE_DIM / 128;
    const CONV_DIM: usize = 2 * 128 + VALUE_DIM;
    // The Steel/NAX shapes allow chunking from 257 rows.
    // 27B production path: dk128/dv128, conv kernel 4.
    let linear_spec = LinearAttentionStepSpec {
        num_key_heads: 1,
        num_value_heads: VALUE_HEADS,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1.0e-6,
        l2_qk_sigmoid_gate: false,
    };
    let dims = LinearAttnResidentDims {
        in_dim: HIDDEN,
        conv_dim: CONV_DIM,
        value_dim: VALUE_DIM,
        key_dim: 128,
    };

    let input = deterministic_tensor(SEQ, HIDDEN, 601, 0.5)?;
    let input_norm = deterministic_norm(HIDDEN, 607)?;
    let post_norm = deterministic_norm(HIDDEN, 613)?;
    let gate = Linear::new(deterministic_tensor(INTER, HIDDEN, 617, 0.1)?, None)?;
    let up = Linear::new(deterministic_tensor(INTER, HIDDEN, 619, 0.1)?, None)?;
    let down = Linear::new(deterministic_tensor(HIDDEN, INTER, 631, 0.1)?, None)?;
    let in_proj_qkv = Linear::new(deterministic_tensor(CONV_DIM, HIDDEN, 641, 0.08)?, None)?;
    let in_proj_z = Linear::new(deterministic_tensor(VALUE_DIM, HIDDEN, 643, 0.08)?, None)?;
    let in_proj_b = Linear::new(deterministic_tensor(VALUE_HEADS, HIDDEN, 647, 0.08)?, None)?;
    let in_proj_a = Linear::new(deterministic_tensor(VALUE_HEADS, HIDDEN, 653, 0.08)?, None)?;
    let out_proj = Linear::new(deterministic_tensor(HIDDEN, VALUE_DIM, 659, 0.05)?, None)?;
    let conv_weight = Tensor::from_vec(
        vec![CONV_DIM, 4, 1],
        deterministic_tensor(CONV_DIM, 4, 661, 0.3)?.data().to_vec(),
    )?;
    let a_log = (0..VALUE_HEADS)
        .map(|i| deterministic_value(665, i, 0.2))
        .collect::<Vec<_>>();
    let dt_bias = (0..VALUE_HEADS)
        .map(|i| deterministic_value(667, i, 0.15))
        .collect::<Vec<_>>();
    let norm_weight = deterministic_norm(128, 673)?;
    let q_norm = deterministic_norm(HEAD_DIM, 677)?;
    let k_norm = deterministic_norm(HEAD_DIM, 683)?;
    let q_proj = Linear::new(
        deterministic_tensor(2 * Q_HEADS * HEAD_DIM, HIDDEN, 691, 0.06)?,
        None,
    )?;
    let k_proj = Linear::new(
        deterministic_tensor(KV_HEADS * HEAD_DIM, HIDDEN, 701, 0.06)?,
        None,
    )?;
    let v_proj = Linear::new(
        deterministic_tensor(KV_HEADS * HEAD_DIM, HIDDEN, 709, 0.06)?,
        None,
    )?;
    let o_proj = Linear::new(
        deterministic_tensor(HIDDEN, Q_HEADS * HEAD_DIM, 719, 0.02)?,
        None,
    )?;
    let spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rope_dims: 64,
        rope_frequency_dim: 64,
        rope_theta: 10_000_000.0,
        attn_scalar: HEAD_DIM as f32,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };
    let tail = PrefillMoeTail::Dense {
        gate_proj: &gate,
        up_proj: &up,
        down_proj: &down,
    };
    let layers = [
        PrefillMoeLayer {
            input_norm: &input_norm,
            attention: PrefillAttentionLayer::Linear {
                weights: LinearAttnResidentWeights {
                    in_proj_qkv: &in_proj_qkv,
                    in_proj_z: &in_proj_z,
                    in_proj_b: &in_proj_b,
                    in_proj_a: &in_proj_a,
                    out_proj: &out_proj,
                    conv_weight: &conv_weight,
                    a_log: &a_log,
                    dt_bias: &dt_bias,
                    norm_weight: norm_weight.data(),
                },
                spec: linear_spec,
                dims,
            },
            attention_spec: spec,
            post_norm: &post_norm,
            post_norm_before_residual: false,
            tail,
        },
        PrefillMoeLayer {
            input_norm: &input_norm,
            attention: PrefillAttentionLayer::Full {
                q_proj: &q_proj,
                k_proj: &k_proj,
                v_proj: &v_proj,
                o_proj: &o_proj,
                q_norm: &q_norm,
                k_norm: &k_norm,
                gated: true,
                sinks: None,
            },
            attention_spec: spec,
            post_norm: &post_norm,
            post_norm_before_residual: false,
            tail,
        },
    ];
    assert_eq!(dims.value_dim, Q_HEADS * HEAD_DIM);
    assert!(executor.prefill_resident_extend_supported(&layers));
    let run = || {
        executor.qwen_moe_prefill_resident_with_captures(
            PrefillInput::Hidden(&input),
            &layers,
            spec,
            None,
            &[0, 1],
            usize::MAX,
            CHUNK,
            false,
        )
    };
    let (expected, distinct) = with_phase_allocations(true, run);
    let (expected, expected_caches, expected_captures) = expected?;
    // Materialize before the second run: no result serving as an oracle
    // may remain a view on a scratch that this run could overwrite.
    let expected = expected.into_tensor(HIDDEN)?;
    let (actual, shared) = with_phase_allocations(false, run);
    let (actual, actual_caches, actual_captures) = actual?;
    let actual = actual.into_tensor(HIDDEN)?;
    assert!(actual.data().iter().all(|x| x.is_finite()));
    assert!(actual.data().iter().any(|&x| x != 0.0));
    assert_bit_exact(&actual, &expected, "mixed phases output");
    let (Some(actual_captures), Some(expected_captures)) = (actual_captures, expected_captures)
    else {
        return Err(InferError::Config("captures of both layers missing".into()));
    };
    assert_eq!(actual_captures.from, 0);
    assert_eq!(expected_captures.from, 0);
    assert_eq!(actual_captures.hidden.shape(), &[SEQ, 2 * HIDDEN]);
    assert_bit_exact(
        &actual_captures.hidden,
        &expected_captures.hidden,
        "mixed phases captures",
    );
    match (actual_caches.as_slice(), expected_caches.as_slice()) {
        (
            [PrefillResidentLayerCache::Linear { state: a }, PrefillResidentLayerCache::Full { .. }],
            [PrefillResidentLayerCache::Linear { state: b }, PrefillResidentLayerCache::Full { .. }],
        ) => {
            assert_full_kv_bit_exact(&actual_caches, &expected_caches, "mixed phases K/V")?;
            assert_eq!(a.conv_len, b.conv_len);
            assert_eq!(a.ssm_len, b.ssm_len);
            assert_eq!(a.ssm_bf16, b.ssm_bf16);
            for (a, b, len, bf16) in [
                (&a.conv, &b.conv, a.conv_len, false),
                (&a.ssm, &b.ssm, a.ssm_len, a.ssm_bf16),
            ] {
                if bf16 {
                    assert_eq!(read_u16_buffer(a, len)?, read_u16_buffer(b, len)?);
                } else {
                    let bits = |buffer: &BufferRef| -> Result<Vec<u32>> {
                        Ok(read_f32_buffer(buffer, len)?
                            .into_iter()
                            .map(f32::to_bits)
                            .collect())
                    };
                    assert_eq!(bits(a)?, bits(b)?, "mixed phases GDN state");
                }
            }
        }
        _ => return Err(InferError::Config("GDN + full caches expected".into())),
    }
    let mode = if private_scratch_enabled() {
        metal::MTLStorageMode::Private
    } else {
        metal::MTLStorageMode::Shared
    };
    assert_eq!(shared.len(), distinct.len());
    let mut distinct_addresses = std::collections::HashSet::new();
    for (a, b) in shared.iter().zip(&distinct) {
        assert_eq!((a.label, a.requested), (b.label, b.requested));
        assert_eq!(a.buffer.storage_mode(), mode);
        assert_eq!(b.buffer.storage_mode(), mode);
        assert!(
            distinct_addresses.insert(b.buffer.as_ptr() as usize),
            "oracle without alias"
        );
    }
    // Each chunk allocates the two real layers: Q/context/Z, RoPE/
    // gated, gate/Y, O/down, input/postnorm. The last GDN asks for 319 rows
    // and takes over the 320-row storage of the full attention.
    let mut shared_addresses = std::collections::HashSet::new();
    for (label, width, per_chunk) in [
        (PHASE_Q_CONTEXT, dims.value_dim, 3),
        (PHASE_ROPE_GATED, dims.value_dim, 3),
        (PHASE_GATE, dims.value_dim, 2),
        (PHASE_OUTPUT, HIDDEN, 4),
        (PHASE_NORM, HIDDEN, 4),
    ] {
        let allocations = shared
            .iter()
            .filter(|a| a.label == label)
            .collect::<Vec<_>>();
        assert_eq!(
            allocations.len(),
            2 * per_chunk,
            "{label}: two chunks and two layers"
        );
        let address = allocations[0].buffer.as_ptr();
        assert!(
            shared_addresses.insert(address as usize),
            "independent phases"
        );
        for a in &allocations {
            assert_eq!(a.buffer.as_ptr(), address, "{label}: sharing effective");
            assert_eq!(a.buffer.length(), (CHUNK * width * 4) as u64);
        }
        if width == dims.value_dim {
            assert_eq!(
                allocations
                    .iter()
                    .filter(|a| a.requested == (CHUNK - 1) * width)
                    .count(),
                1,
                "{label}: short last GDN really executed"
            );
        }
    }
    eprintln!(
        "mixed phases {mode:?}: 257+256 rows, {} requests, {} shared buffers, {} distinct; identical bits",
        shared.len(), shared_addresses.len(), distinct_addresses.len(),
    );
    Ok(())
}

#[test]
fn mtp_seed_quantized_nax_partial_903_bit_exact() -> Result<()> {
    use super::super::matmul_select::{AffineMatmulKernel, OFFSET_TEST_KERNEL};
    use super::super::profiling::OFFSET_TEST_DISPATCHES;

    let Some(executor) = test_executor()? else {
        eprintln!("MTP NAX seed not run: no Metal device");
        return Ok(());
    };
    if executor.na_gemm_coop_qb_tiled.is_none() || executor.na_gemm_coop_qb_tiled_gs128.is_none() {
        eprintln!("MTP NAX seed not run: NAX pipelines unavailable");
        return Ok(());
    }
    // Forcing only the test selector makes it possible to cover the NAX
    // conversion scratches with tiny matrices. The encoders and
    // kernels are the production ones, identical for both runs.
    struct RestoreDispatch;
    impl Drop for RestoreDispatch {
        fn drop(&mut self) {
            OFFSET_TEST_KERNEL.with(|slot| slot.set(None));
            OFFSET_TEST_DISPATCHES.with(|slot| *slot.borrow_mut() = None);
        }
    }
    let _restore = RestoreDispatch;
    OFFSET_TEST_KERNEL.with(|slot| slot.set(Some(AffineMatmulKernel::QmmNaFusedTiledU8)));
    const HIDDEN: usize = 64;
    const KV_DIM: usize = 128;
    const ROWS: usize = 1024 + 903;
    let input = deterministic_tensor(ROWS, HIDDEN, 743, 0.5)?;
    let hidden = executor.upload_f32_buffer(input.data(), "mtp_nax_test_hidden")?;
    let embedding = EmbeddingWeight::Dense(deterministic_tensor(97, HIDDEN, 751, 0.5)?);
    let norm = deterministic_norm(HIDDEN, 757)?;
    let fc = Linear::new_quantized(
        deterministic_affine_weight(HIDDEN, 2 * HIDDEN, 761, 0.003)?,
        None,
    )?;
    let k = Linear::new_quantized(
        deterministic_affine_weight(KV_DIM, HIDDEN, 769, 0.004)?,
        None,
    )?;
    let v = Linear::new_quantized(
        deterministic_affine_weight(KV_DIM, HIDDEN, 773, 0.005)?,
        None,
    )?;
    let weights = MtpSeedWeights {
        embed_tokens: &embedding,
        embed_scale: 1.0,
        embed_recast_bf16: false,
        pre_fc_norm_embedding: &norm,
        pre_fc_norm_hidden: &norm,
        fc: &fc,
        input_norm: &norm,
        k_proj: &k,
        v_proj: &v,
        k_norm: &norm,
    };
    let spec = PrefillAttentionSpec {
        seq: ROWS,
        hidden_dim: HIDDEN,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 64,
        rope_dims: 64,
        rope_frequency_dim: 64,
        rope_theta: 10_000.0,
        attn_scalar: 64.0,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };
    let tokens: Vec<_> = (0..ROWS).map(|i| (i * 31 + 7) % 97).collect();
    for private in [false, true] {
        crate::metal_backend::flags::with_private_scratch_override(private, || -> Result<()> {
            let run = |reuse, namespace| -> Result<(Vec<Vec<u32>>, Vec<String>)> {
                let _namespace = install_scratch_namespace(namespace);
                let mut seed =
                    MtpPrefillSeed::new(&executor, weights, spec, &norm, &tokens, 1024, None)?;
                // Replay the previous integrated seed: only the capacity
                // guard is neutralized, no kernel or chunking changed.
                seed.reuse_scratch_capacity = reuse;
                OFFSET_TEST_DISPATCHES.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
                let cb = executor.queue.new_command_buffer();
                let encoder = cb.new_compute_command_encoder();
                let guard = EncoderEndGuard::new(encoder);
                seed.encode_chunk(&executor, encoder, &hidden, 0, ROWS)?;
                guard.end();
                commit_and_wait(cb)?;
                seed.complete();
                let trace = OFFSET_TEST_DISPATCHES
                    .with(|slot| slot.borrow_mut().take())
                    .expect("invariant: dispatch capture active");
                let nax: Vec<_> = trace
                    .into_iter()
                    .filter(|line| line.starts_with("gemm_nax_"))
                    .collect();
                // FC (gs128), then K|V concatenated (gs64), for each block.
                assert_eq!(
                    nax,
                    [
                        "gemm_nax_coop_qb_tiled_gs128 M=1024 N=64 K=128",
                        "gemm_nax_coop_qb_tiled M=1024 N=256 K=64",
                        "gemm_nax_coop_qb_tiled_gs128 M=903 N=64 K=128",
                        "gemm_nax_coop_qb_tiled M=903 N=256 K=64",
                    ]
                );
                let scratch = executor
                    .scratch_buffers
                    .lock()
                    .expect("invariant: test scratch");
                let mut lengths: Vec<_> = scratch
                    .entries
                    .keys()
                    .filter(|key| {
                        key.namespace == namespace && key.label == "qmm_na_fused_tiled_lhs_bf16"
                    })
                    .map(|key| key.len)
                    .collect();
                lengths.sort_unstable();
                let mut expected = vec![1024 * HIDDEN, 1024 * 2 * HIDDEN];
                if !reuse {
                    expected.extend([903 * HIDDEN, 903 * 2 * HIDDEN]);
                }
                expected.sort_unstable();
                assert_eq!(lengths, expected, "NAX scratch, reuse={reuse}");
                drop(scratch);
                let (k, v) = seed.into_rows()?;
                let bits = [k, v]
                    .iter()
                    .map(|rows| {
                        let values = rows.segment().as_f32().into_owned();
                        assert_eq!(values.len(), ROWS * KV_DIM);
                        assert!(values.iter().all(|x| x.is_finite()));
                        assert!(values.iter().any(|x| *x != 0.0));
                        values.iter().map(|x| x.to_bits()).collect()
                    })
                    .collect();
                Ok((bits, nax))
            };
            // Distinct namespaces: the new path cannot borrow
            // any buffer, full or partial, from the old one.
            let base = if private { 104 } else { 102 };
            let old = run(false, base)?;
            let new = run(true, base + 1)?;
            assert_eq!(old, new, "integrated NAX seed, private scratch={private}");
            Ok(())
        })?;
    }
    Ok(())
}

/// Old f32 seed -> bf16 KV oracle, raw identity and buffer ownership.
fn check_mtp_bf16_adoption(
    executor: &MetalExecutor,
    rows: [PrefillKvRows; 2],
    expected: [&[f32]; 2],
    (len, capacity): (usize, usize),
    (q_heads, kv_heads, head_dim): (usize, usize, usize),
) -> Result<()> {
    use crate::decode_resident::{DecodeResidentState, KvSegment};
    let [PrefillKvRows::SharedBf16(k), PrefillKvRows::SharedBf16(v)] = rows else {
        return Err(InferError::Config("shared bf16 MTP seed expected".into()));
    };
    let state = DecodeResidentState::new(executor.device().to_owned())?;
    let cells = len * kv_heads * head_dim;
    let reference = expected.map(|values| executor.shared_f32_rows_for_test(values));
    let [rk, rv] = reference;
    let (rk, rv) = (rk?, rv?);
    let mut old = state.full_attention_bf16_for_test(capacity, q_heads, kv_heads, head_dim)?;
    old.seed_segments(&[KvSegment::Shared(&rk)], &[KvSegment::Shared(&rv)], len)?;
    let snapshots = [k.clone(), v.clone()];
    for (view, old) in [(&k, old.keys()), (&v, old.values())] {
        assert_eq!(view.as_slice(), read_u16_buffer(old.buffer(), cells)?);
        assert_eq!(view.allocation_bytes(), capacity * kv_heads * head_dim * 2);
    }
    crate::decode_resident::with_kv_format_override(
        crate::decode_resident::KvFormat::Bf16,
        || -> Result<()> {
            let adopt = |capacity| {
                state.full_attention_adopting(capacity, q_heads, kv_heads, head_dim, true, [&k, &v])
            };
            let mut adopted = adopt(capacity)?.expect("invariant: reserve sufficient and free");
            assert_eq!(adopted.keys().buffer().contents(), k.buffer().contents());
            assert_eq!(adopted.values().buffer().contents(), v.buffer().contents());
            assert!(adopt(capacity)?.is_none(), "concurrent writer refused");
            // The fallback copies the bits, with no second conversion and without touching the prefix.
            let mut copied =
                state.full_attention_bf16_for_test(capacity, q_heads, kv_heads, head_dim)?;
            copied.seed_segments(
                &[KvSegment::SharedBf16(&k)],
                &[KvSegment::SharedBf16(&v)],
                len,
            )?;
            for (copy, reference) in [(copied.keys(), old.keys()), (copied.values(), old.values())]
            {
                assert_eq!(
                    read_u16_buffer(copy.buffer(), cells)?,
                    read_u16_buffer(reference.buffer(), cells)?
                );
            }
            assert!(adopted.truncate(len - 1).is_err());
            assert_eq!(snapshots[0].as_slice(), k.as_slice());
            drop(adopted);
            assert!(adopt(capacity + 1)?.is_none(), "copy if reserve too short");
            assert!(adopt(capacity)?.is_some(), "claim released on drop");
            Ok(())
        },
    )
}

#[test]
#[ignore = "Metal device required, synthetic data"]
fn mtp_seed_bf16_streamed_bit_exact_and_adopted() -> Result<()> {
    for private in [false, true] {
        crate::metal_backend::flags::with_private_scratch_override(private, || -> Result<()> {
            let executor = MetalExecutor::new()?;
            // With a shared scratch, the integrated seed requires several chunks.
            // 1025/512 gives three chunks (342, 342, 341), all > 256
            // to open Steel/NAX from the first, and a single MTP block.
            for (seq, chunk) in [(1025, 512), (1928, 1500), (4097, 4096), (8297, 1500)] {
                check_mtp_seed_streamed(&executor, seq, chunk, true)?;
            }
            // The single block only has a GPU final norm with a private scratch.
            if private {
                check_mtp_seed_streamed(&executor, 129, 4096, true)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "Metal device required, synthetic data, long context"]
fn mtp_seed_bf16_streamed_32768_bit_exact() -> Result<()> {
    check_mtp_seed_streamed(&MetalExecutor::new()?, 32768, 4096, true)
}

/// Resume of a prefix by the resident prefill with the NAX gated delta of the
/// 27B (16/32 heads, dk = dv = 128, blocks of 16 from the start of the call):
/// an aligned prefix ([`crate::runtime_flags::prefix_align`]) reproduces
/// the cold prefill bit for bit, outputs and K/V; an unaligned prefix does not. The
/// aligned chunks of a long cold prefill also give the bits of a single
/// chunk.
#[test]
fn prefill_resident_aligned_prefix_matches_cold_nax_linear() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if executor.gated_delta_nax_hk16_hv32.is_none()
        || crate::runtime_flags::prefix_align().is_none()
    {
        eprintln!("NAX gated delta or alignment unavailable: test skipped");
        return Ok(());
    }
    const SEQ: usize = 1100;
    const HIDDEN: usize = 64;
    const INTER: usize = 32;
    let linear_spec = LinearAttentionStepSpec {
        num_key_heads: 16,
        num_value_heads: 32,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1.0e-6,
        l2_qk_sigmoid_gate: false,
    };
    let dims = LinearAttnResidentDims {
        in_dim: HIDDEN,
        conv_dim: 8192,
        value_dim: 4096,
        key_dim: 2048,
    };
    let input = deterministic_tensor(SEQ, HIDDEN, 811, 0.5)?;
    let input_norm = deterministic_norm(HIDDEN, 821)?;
    let post_norm = deterministic_norm(HIDDEN, 823)?;
    let gate = Linear::new(deterministic_tensor(INTER, HIDDEN, 827, 0.1)?, None)?;
    let up = Linear::new(deterministic_tensor(INTER, HIDDEN, 829, 0.1)?, None)?;
    let down = Linear::new(deterministic_tensor(HIDDEN, INTER, 839, 0.1)?, None)?;
    let in_proj_qkv = Linear::new(deterministic_tensor(8192, HIDDEN, 853, 0.08)?, None)?;
    let in_proj_z = Linear::new(deterministic_tensor(4096, HIDDEN, 857, 0.08)?, None)?;
    let in_proj_b = Linear::new(deterministic_tensor(32, HIDDEN, 859, 0.08)?, None)?;
    let in_proj_a = Linear::new(deterministic_tensor(32, HIDDEN, 863, 0.08)?, None)?;
    let out_proj = Linear::new(deterministic_tensor(HIDDEN, 4096, 877, 0.02)?, None)?;
    let conv_weight = Tensor::from_vec(
        vec![8192, 4, 1],
        deterministic_tensor(8192, 4, 881, 0.3)?.data().to_vec(),
    )?;
    let a_log: Vec<f32> = (0..32).map(|i| deterministic_value(883, i, 0.3)).collect();
    let dt_bias: Vec<f32> = (0..32).map(|i| deterministic_value(887, i, 0.2)).collect();
    let norm_weight = deterministic_norm(128, 907)?;
    let spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        rope_dims: 64,
        rope_frequency_dim: 64,
        rope_theta: 10_000_000.0,
        attn_scalar: 256.0,
        window: None,
        k_eq_v: false,
        value_norm: false,
        eps: 1.0e-6,
    };
    let tail = PrefillMoeTail::Dense {
        gate_proj: &gate,
        up_proj: &up,
        down_proj: &down,
    };
    let make_layers = |spec: PrefillAttentionSpec| {
        [PrefillMoeLayer {
            input_norm: &input_norm,
            attention: PrefillAttentionLayer::Linear {
                weights: LinearAttnResidentWeights {
                    in_proj_qkv: &in_proj_qkv,
                    in_proj_z: &in_proj_z,
                    in_proj_b: &in_proj_b,
                    in_proj_a: &in_proj_a,
                    out_proj: &out_proj,
                    conv_weight: &conv_weight,
                    a_log: &a_log,
                    dt_bias: &dt_bias,
                    norm_weight: norm_weight.data(),
                },
                spec: linear_spec,
                dims,
            },
            attention_spec: spec,
            post_norm: &post_norm,
            post_norm_before_residual: false,
            tail,
        }]
    };
    let layers = make_layers(spec);
    let calls_before = super::super::linear_attention_encode::linear_nax_hv32_calls();
    let (cold, _, _) = executor.qwen_moe_prefill_resident_with_captures(
        PrefillInput::Hidden(&input),
        &layers,
        spec,
        None,
        &[],
        usize::MAX,
        0,
        false,
    )?;
    assert!(
        super::super::linear_attention_encode::linear_nax_hv32_calls() > calls_before,
        "the prefill must go through the NAX gated delta hv32"
    );
    let cold = cold.into_tensor(HIDDEN)?;
    let rows = |tensor: &Tensor, from: usize| -> Result<Tensor> {
        Tensor::from_vec(
            vec![SEQ - from, HIDDEN],
            tensor.data()[from * HIDDEN..].to_vec(),
        )
    };
    // 512 -> aligned chunks (384, 384, 332) instead of 367/367/366.
    let (chunked, _, _) = executor.qwen_moe_prefill_resident_with_captures(
        PrefillInput::Hidden(&input),
        &layers,
        spec,
        None,
        &[],
        usize::MAX,
        512,
        false,
    )?;
    assert_bit_exact(&chunked.into_tensor(HIDDEN)?, &cold, "aligned chunks");
    let mut unaligned_gap = 0.0_f32;
    for prefix_rows in [640, 1024, 1000] {
        let prefix_spec = PrefillAttentionSpec {
            seq: prefix_rows,
            ..spec
        };
        let (_, prefix_caches) = executor.qwen_moe_prefill_resident(
            &Tensor::from_vec(
                vec![prefix_rows, HIDDEN],
                input.data()[..prefix_rows * HIDDEN].to_vec(),
            )?,
            &make_layers(prefix_spec),
            prefix_spec,
        )?;
        let prefix = PrefillResidentPrefix {
            copy_guard: None,
            rows: prefix_rows,
            layers: prefix_caches
                .iter()
                .map(|cache| match cache {
                    PrefillResidentLayerCache::Linear { state } => {
                        PrefillResidentPrefixLayer::Linear { state }
                    }
                    PrefillResidentLayerCache::Full { .. } => {
                        unreachable!("invariant: linear layer alone")
                    }
                })
                .collect(),
        };
        let suffix = rows(&input, prefix_rows)?;
        let (extended, _, _) = executor.qwen_moe_prefill_resident_from(
            PrefillInput::Hidden(&suffix),
            &layers,
            spec,
            None,
            &[],
            usize::MAX,
            0,
            Some(&prefix),
            false,
        )?;
        let extended = extended.into_tensor(HIDDEN)?;
        let expected = rows(&cold, prefix_rows)?;
        if crate::runtime_flags::prefix_align().is_some_and(|(align, _)| prefix_rows % align == 0) {
            assert_bit_exact(
                &extended,
                &expected,
                &format!("aligned prefix {prefix_rows}"),
            );
        } else {
            unaligned_gap = extended
                .data()
                .iter()
                .zip(expected.data())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
        }
    }
    // Control: the shifted 16-block changes the bits, the alignment is required.
    assert!(
        unaligned_gap > 0.0,
        "unaligned prefix expected to differ from the cold prefill"
    );
    Ok(())
}

/// Under `--gpu-share` < 100 the resident prefill commits one command buffer
/// per chunk; the output and the K/V stay bit-identical to the single-buffer path.
#[test]
#[ignore = "Metal device required, changes the process-wide GPU share"]
fn resident_prefill_chunk_split_under_share_is_bit_exact() -> Result<()> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::set_gpu_duty_share(100);
        }
    }
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    const SEQ: usize = 546;
    const CHUNK: usize = 182;
    const HIDDEN: usize = 8;
    const HEAD_DIM: usize = 128;

    let input = deterministic_tensor(SEQ, HIDDEN, 653, 0.25)?;
    let input_norm = deterministic_norm(HIDDEN, 659)?;
    let post_norm = deterministic_norm(HIDDEN, 661)?;
    let q_norm = deterministic_norm(HEAD_DIM, 673)?;
    let k_norm = deterministic_norm(HEAD_DIM, 677)?;
    let q_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 683, 0.035)?, None)?;
    let k_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 691, 0.032)?, None)?;
    let v_proj = Linear::new(deterministic_tensor(HEAD_DIM, HIDDEN, 701, 0.03)?, None)?;
    let o_proj = Linear::new(deterministic_tensor(HIDDEN, HEAD_DIM, 709, 0.02)?, None)?;
    let dense_gate = Linear::new(deterministic_tensor(4, HIDDEN, 719, 0.05)?, None)?;
    let dense_up = Linear::new(deterministic_tensor(4, HIDDEN, 727, 0.05)?, None)?;
    let dense_down = Linear::new(deterministic_tensor(HIDDEN, 4, 733, 0.05)?, None)?;
    let spec = PrefillAttentionSpec {
        seq: SEQ,
        hidden_dim: HIDDEN,
        q_heads: 1,
        kv_heads: 1,
        head_dim: HEAD_DIM,
        rope_dims: HEAD_DIM,
        rope_frequency_dim: HEAD_DIM,
        rope_theta: 10_000.0,
        attn_scalar: 256.0,
        window: None,
        k_eq_v: false,
        value_norm: true,
        eps: 1.0e-6,
    };
    if executor.causal_attention_prefill_nax(spec).is_none() {
        eprintln!("NAX d128 absent: chunk split oracle skipped");
        return Ok(());
    }
    let layer = PrefillMoeLayer {
        input_norm: &input_norm,
        attention: PrefillAttentionLayer::Full {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &v_proj,
            o_proj: &o_proj,
            q_norm: &q_norm,
            k_norm: &k_norm,
            gated: false,
            sinks: None,
        },
        attention_spec: spec,
        post_norm: &post_norm,
        post_norm_before_residual: true,
        tail: PrefillMoeTail::Dense {
            gate_proj: &dense_gate,
            up_proj: &dense_up,
            down_proj: &dense_down,
        },
    };
    let run = |share: u8| -> Result<(Tensor, Tensor, Tensor, usize)> {
        let _reset = Reset;
        crate::set_gpu_duty_share(share);
        let before = resident::PREFILL_CHUNK_SPLITS.with(std::cell::Cell::get);
        let (output, caches) = with_prefill_kv_layout_override(CHUNK, usize::MAX, || {
            executor.qwen_moe_prefill_resident(&input, std::slice::from_ref(&layer), spec)
        })?;
        let splits = resident::PREFILL_CHUNK_SPLITS.with(std::cell::Cell::get) - before;
        let (key, value) = full_cache(&caches)?;
        Ok((output, key, value, splits))
    };
    let (output, key, value, splits) = run(100)?;
    assert_eq!(splits, 0, "share 100 keeps a single command buffer");
    let (split_output, split_key, split_value, splits) = run(25)?;
    assert_eq!(splits, SEQ / CHUNK - 1, "one commit per chunk boundary");
    assert_bit_exact(&split_output, &output, "split prefill output");
    assert_bit_exact(&split_key, &key, "split prefill key");
    assert_bit_exact(&split_value, &value, "split prefill value");
    Ok(())
}
