use super::{Result, Tensor};
use std::collections::HashMap;

/// Weights of a synthetic dense Qwen with one d256 full-attention layer
/// (16 Q heads, 2 K/V, QK-norm, SwiGLU MLP): the shape taken by the
/// chunked resident prefill with K/V stored in bf16 (NAX d256).
pub(super) fn resident_bf16_qwen_weights(
    vocab: usize,
    hidden: usize,
    attn_output_gate: bool,
) -> Result<HashMap<String, Tensor>> {
    let (q_heads, kv_heads, head_dim, inter) = (16, 2, 256, 32);
    let q_proj_dim = q_heads * head_dim * if attn_output_gate { 2 } else { 1 };
    let tensor = |rows: usize, cols: usize, seed: usize, scale: f32| {
        let data = (0..rows * cols)
            .map(|i| ((i * 7919 + seed * 104_729) as f32 * 0.000_37).sin() * scale)
            .collect();
        if cols == 1 {
            Tensor::from_vec(vec![rows], data)
        } else {
            Tensor::from_vec(vec![rows, cols], data)
        }
    };
    let norm = |dim: usize, seed: usize| {
        Tensor::from_vec(
            vec![dim],
            (0..dim)
                .map(|i| 1.0 + ((i + seed) as f32 * 0.37).sin() * 0.1)
                .collect(),
        )
    };
    let mut weights = HashMap::new();
    for (name, value) in [
        ("embed_tokens.weight", tensor(vocab, hidden, 1, 0.5)?),
        ("layers.0.input_layernorm.weight", norm(hidden, 2)?),
        (
            "layers.0.self_attn.q_proj.weight",
            tensor(q_proj_dim, hidden, 3, 0.06)?,
        ),
        (
            "layers.0.self_attn.k_proj.weight",
            tensor(kv_heads * head_dim, hidden, 4, 0.06)?,
        ),
        (
            "layers.0.self_attn.v_proj.weight",
            tensor(kv_heads * head_dim, hidden, 5, 0.06)?,
        ),
        (
            "layers.0.self_attn.o_proj.weight",
            tensor(hidden, q_heads * head_dim, 6, 0.02)?,
        ),
        ("layers.0.self_attn.q_norm.weight", norm(head_dim, 7)?),
        ("layers.0.self_attn.k_norm.weight", norm(head_dim, 8)?),
        ("layers.0.post_attention_layernorm.weight", norm(hidden, 9)?),
        (
            "layers.0.mlp.gate_proj.weight",
            tensor(inter, hidden, 10, 0.1)?,
        ),
        (
            "layers.0.mlp.up_proj.weight",
            tensor(inter, hidden, 11, 0.1)?,
        ),
        (
            "layers.0.mlp.down_proj.weight",
            tensor(hidden, inter, 12, 0.1)?,
        ),
        ("norm.weight", norm(hidden, 13)?),
        ("lm_head.weight", tensor(vocab, hidden, 14, 0.1)?),
    ] {
        weights.insert(name.to_string(), value);
    }
    Ok(weights)
}
