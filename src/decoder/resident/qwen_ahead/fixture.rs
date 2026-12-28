//! Two layers exercise both kinds of mutable resident state. Build every
//! tensor in memory, including the affine stack required by the MoE driver.
use super::*;
use crate::metal_backend::tests::{rows_exact_router_u8, test_affine_random_u4};

// The u4 experts qualify for cooperative prefill even on runners without
// Metal tensor kernels. Keep the strict resident start with per-row QMV.
pub(super) fn with_resident_prefill<R>(run: impl FnOnce() -> R) -> R {
    crate::runtime_flags::with_prefill_resident_override(true, || {
        crate::metal_backend::with_moe_coop_override(false, run)
    })
}

#[test]
fn synthetic_prefill_is_scoped_without_device() {
    use crate::runtime_flags::{metal_flags::moe_coop_enabled, prefill_resident_enabled};

    crate::runtime_flags::with_prefill_resident_override(false, || {
        crate::metal_backend::with_moe_coop_override(true, || {
            with_resident_prefill(|| {
                assert!(prefill_resident_enabled());
                assert!(!moe_coop_enabled());
            });
            assert!(!prefill_resident_enabled());
            assert!(moe_coop_enabled());
        });
    });
}

pub(super) fn hybrid_moe() -> Result<CausalDecoder> {
    const H: usize = 512;
    const EXPERTS: usize = 8;
    let config = CausalDecoderConfig {
        is_qwen: true,
        num_hidden_layers: 2,
        full_attention_interval: Some(2),
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: Some(256),
        attn_output_gate: true,
        rope_theta: Some(10_000_000.0),
        linear_num_key_heads: Some(1),
        linear_num_value_heads: Some(1),
        linear_key_head_dim: Some(128),
        linear_value_head_dim: Some(128),
        linear_conv_kernel_dim: Some(4),
        num_experts: Some(EXPERTS),
        num_experts_per_tok: 2,
        ..Default::default()
    };
    let mut weights = std::collections::HashMap::new();
    for (name, tensor) in crate::decoder::tests::resident_bf16_qwen_weights(97, H, true)? {
        if !name.contains(".mlp.") {
            weights.insert(
                name.replace("layers.0.", "layers.1."),
                DecoderTensor::Dense(tensor),
            );
        }
    }
    // A nonconstant argmax in {0, 1} can never stop at the input token 31.
    let mut head = vec![0.0; 97 * H];
    head[0] = 1.0;
    head[H] = -1.0;
    weights.insert(
        "lm_head.weight".into(),
        Tensor::from_vec(vec![97, H], head)?.into(),
    );
    for norm in ["input_layernorm", "post_attention_layernorm"] {
        weights.insert(
            format!("layers.0.{norm}.weight"),
            Tensor::from_vec(vec![H], vec![1.0; H])?.into(),
        );
    }
    let mut seed = 41;
    let mut affine = |n, k| -> Result<_> {
        seed += 1;
        Ok(LinearWeight::AffineQuantized(test_affine_random_u4(
            n, k, seed,
        )?))
    };
    for (name, n, k) in [
        ("in_proj_qkv", 384, H),
        ("in_proj_z", 128, H),
        ("in_proj_b", 1, H),
        ("in_proj_a", 1, H),
        ("out_proj", H, 128),
    ] {
        weights.insert(
            format!("layers.0.linear_attn.{name}.weight"),
            DecoderTensor::LinearWeight(affine(n, k)?),
        );
    }
    for (name, shape, val) in [
        ("conv1d.weight", vec![384, 4, 1], 0.25),
        ("A_log", vec![1], 0.1),
        ("dt_bias", vec![1], -0.3),
        ("norm.weight", vec![128], 1.0),
    ] {
        let data = vec![val; shape.iter().product()];
        weights.insert(
            format!("layers.0.linear_attn.{name}"),
            Tensor::from_vec(shape, data)?.into(),
        );
    }
    for layer in 0..2 {
        let prefix = format!("layers.{layer}.mlp");
        for (gate, n) in [("gate", EXPERTS), ("shared_expert_gate", 1)] {
            weights.insert(
                format!("{prefix}.{gate}.weight"),
                DecoderTensor::LinearWeight(LinearWeight::AffineQuantized(rows_exact_router_u8(
                    n, H,
                )?)),
            );
        }
        for (proj, n, k) in [
            ("gate_proj", 128, H),
            ("up_proj", 128, H),
            ("down_proj", H, 128),
        ] {
            weights.insert(
                format!("{prefix}.shared_expert.{proj}.weight"),
                DecoderTensor::LinearWeight(affine(n, k)?),
            );
            weights.insert(
                format!("{prefix}.switch_mlp.{proj}.weight"),
                DecoderTensor::ExpertLinearWeights {
                    shape: vec![EXPERTS, n, k],
                    weights: (0..EXPERTS).map(|_| affine(n, k)).collect::<Result<_>>()?,
                },
            );
        }
    }
    CausalDecoder::from_decoder_tensors(weights, config)
}

#[test]
fn hybrid_moe_contract_without_device() -> Result<()> {
    let model = hybrid_moe()?;
    assert!(model.config.is_qwen);
    assert!(model.has_resident_linear_attention_layer());
    assert_eq!(model.full_attentions().count(), 1);
    for layer in &model.layers {
        assert!(layer.supports_resident_full());
        assert!(
            matches!(&layer.mlp, Some(FeedForward::Moe(moe)) if moe.shared_metal_parts().is_some())
        );
    }
    Ok(())
}
