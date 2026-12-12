//! Analytic cases of the flint CPU oracle: sinks, window 513 and NoPE.

use super::attention_ops::{
    cached_attention_one, causal_attention, full_attention_context_prefill,
    full_attention_from_tensors, AttentionLayout,
};
use super::*;

fn layout(heads: usize, window: Option<usize>) -> AttentionLayout {
    AttentionLayout {
        num_attention_heads: heads,
        num_key_value_heads: 1,
        head_dim: 2,
        rope_dims: 2,
        attn_scalar: 1.0,
        sliding_window: window,
    }
}

fn rows(n: usize, row: impl Fn(usize) -> [f32; 2]) -> Tensor {
    Tensor::from_vec(vec![n, 2], (0..n).flat_map(row).collect()).expect("invariant: rows")
}

fn close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= tol, "{actual:?} vs {expected:?}");
    }
}

#[test]
fn sink_enters_max_and_denominator_once_per_head() {
    let layout = layout(2, None);
    let keys = [[1.0_f32, 0.0], [0.0, 1.0]];
    let values = keys;
    // Head 0: scores [2, 0], sink 3 (the sink raises the max).
    // Head 1: scores [0, 0], sink -1.
    let q = Tensor::from_vec(vec![1, 4], vec![2.0, 0.0, 0.0, 0.0]).expect("invariant: q");
    let sinks = [3.0_f32, -1.0];
    let d0 = 1.0 + (-1.0_f32).exp() + (-3.0_f32).exp();
    let p0 = [(-1.0_f32).exp() / d0, (-3.0_f32).exp() / d0];
    let d1 = (-1.0_f32).exp() + 2.0;
    let expected = [p0[0], p0[1], 1.0 / d1, 1.0 / d1];

    let mut cache = LayerKvCache::default();
    for (k, v) in keys.iter().zip(values.iter()) {
        cache
            .append(&rows(1, |_| *k), &rows(1, |_| *v), &layout)
            .expect("invariant: append");
    }
    let cached = cached_attention_one(&q, &mut cache, &layout, Some(&sinks))
        .expect("invariant: attention cache");
    close(cached.data(), &expected, 1.0e-6);

    // Same formula on the prefill path (last causal row).
    let q_rows = Tensor::from_vec(vec![2, 4], vec![0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
        .expect("invariant: q prefill");
    let prefill = causal_attention(
        &q_rows,
        &rows(2, |i| keys[i]),
        &rows(2, |i| values[i]),
        &layout,
        Some(&sinks),
    )
    .expect("invariant: attention prefill");
    close(
        prefill.row_slice(1).expect("invariant: row"),
        &expected,
        1.0e-6,
    );
    // A sink absorbs mass: the sum of the weights stays < 1.
    assert!(expected[0] + expected[1] < 1.0);
}

#[test]
fn sliding_window_513_includes_current_token() {
    // Zero q: uniform weights, the output is the mean of the visible values.
    let layout = layout(1, Some(513));
    let mean =
        |start: usize, end: usize| (start..=end).sum::<usize>() as f32 / (end - start + 1) as f32;
    let seq = 514;
    let q = rows(seq, |_| [0.0, 0.0]);
    let k = rows(seq, |i| [i as f32 * 1e-3, 1.0]);
    let v = rows(seq, |i| [i as f32, 1.0]);
    let out = causal_attention(&q, &k, &v, &layout, None).expect("invariant: prefill");
    let probe = |pos: usize| out.row_slice(pos).expect("invariant: row")[0];
    // 512 visible tokens (0..=511), 513 (0..=512), then 513 (1..=513).
    assert!((probe(511) - mean(0, 511)).abs() < 1e-3);
    assert!((probe(512) - mean(0, 512)).abs() < 1e-3);
    assert!((probe(513) - mean(1, 513)).abs() < 1e-3);

    // Decode path with cache: 512, 513 then 514 rows in cache.
    let mut cache = LayerKvCache::default();
    let zero_q = rows(1, |_| [0.0, 0.0]);
    for (len, expected) in [
        (512, mean(0, 511)),
        (513, mean(0, 512)),
        (514, mean(1, 513)),
    ] {
        while cache.len() < len {
            let i = cache.len();
            cache
                .append(
                    &rows(1, |_| [0.0, 1.0]),
                    &rows(1, |_| [i as f32, 1.0]),
                    &layout,
                )
                .expect("invariant: append");
        }
        let out = cached_attention_one(&zero_q, &mut cache, &layout, None)
            .expect("invariant: windowed decode");
        assert!((out.data()[0] - expected).abs() < 1e-3, "len={len}");
    }
}

fn flint_config() -> CausalDecoderConfig {
    let config: ModelConfig =
        serde_json::from_value::<crate::config::RawModelConfig>(serde_json::json!({
            "model_type": "flint",
            "hidden_size": 4,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "layer_types": ["full_attention", "sliding_attention"],
            "no_rope_layer_indices": [0],
            "sliding_window": 513,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "vocab_size": 4,
        }))
        .expect("invariant: flint JSON")
        .resolve()
        .expect("invariant: config flint");
    CausalDecoderConfig::from(&config)
}

#[test]
fn flint_layer_types_drive_window_and_nope() {
    let config = flint_config();
    assert_eq!(LayerPlan::build(&config, 0).resident.sliding_window, None);
    assert_eq!(
        LayerPlan::build(&config, 1).resident.sliding_window,
        Some(513)
    );
    assert!(
        LayerPlan::build(&config, 0).resident.no_rope
            && !LayerPlan::build(&config, 1).resident.no_rope
    );
    // Gemma 3 keeps its historical pattern even with `layer_types`.
    let gemma3 = CausalDecoderConfig {
        sliding_from_layer_types: false,
        ..config.clone()
    };
    assert_eq!(LayerPlan::build(&gemma3, 1).resident.sliding_window, None);
}

#[test]
fn nope_layer_normalizes_qk_without_rotation() {
    let config = flint_config();
    let dense = |rows: usize, cols: usize, seed: f32| {
        DecoderTensor::Dense(
            Tensor::from_vec(
                vec![rows, cols],
                (0..rows * cols)
                    .map(|i| (i as f32 * 0.37 + seed).sin())
                    .collect(),
            )
            .expect("invariant: weights"),
        )
    };
    let attention_at = |layer: usize| {
        let mut tensors = HashMap::new();
        let p = format!("layers.{layer}.self_attn");
        tensors.insert(format!("{p}.q_proj.weight"), dense(4, 4, 0.1));
        tensors.insert(format!("{p}.k_proj.weight"), dense(2, 4, 0.2));
        tensors.insert(format!("{p}.v_proj.weight"), dense(2, 4, 0.3));
        tensors.insert(format!("{p}.o_proj.weight"), dense(4, 4, 0.4));
        tensors.insert(format!("{p}.q_norm.weight"), dense(1, 2, 0.5));
        tensors.insert(format!("{p}.k_norm.weight"), dense(1, 2, 0.6));
        tensors.insert(
            format!("{p}.softmax_offset"),
            DecoderTensor::Dense(
                Tensor::from_vec(vec![2], vec![0.0, 0.0]).expect("invariant: sinks"),
            ),
        );
        let AttentionBlock::Full(mut attention) = full_attention_from_tensors(
            &config,
            &mut tensors,
            &format!("layers.{layer}"),
            &LayerPlan::build(&config, layer).resident,
        )
        .expect("invariant: attention flint") else {
            panic!("invariant: full attention expected");
        };
        attention.no_rope = LayerPlan::build(&config, layer).resident.no_rope;
        attention
    };
    let normed =
        Tensor::from_vec(vec![1, 4], vec![0.3, -0.7, 0.2, 0.9]).expect("invariant: normed");
    let keys_at = |layer: usize, offset: usize| {
        let attention = attention_at(layer);
        let mut cache = LayerKvCache::default();
        full_attention_context_prefill(
            &config,
            &normed,
            &mut cache,
            offset,
            &attention,
            ForwardRuntime::cpu(),
        )
        .expect("invariant: prefill");
        cache.keys.to_vec()
    };
    // NoPE: K is identical whatever the position, but normalized.
    let nope = keys_at(0, 0);
    assert_eq!(nope, keys_at(0, 37));
    let rms = (nope.iter().map(|x| x * x).sum::<f32>() / 2.0).sqrt();
    assert!(rms > 0.0 && rms.is_finite());
    // RoPE layer: the position changes K.
    assert_ne!(keys_at(1, 0), keys_at(1, 37));
}

/// K/V bounded to the 513 window (base + tail) against the full K/V, on the
/// CPU oracle with sinks: bit-identical outputs at `base + 513`, `+ 1` and
/// `+ 513` rows, truncation down to the base only, read below the base
/// refused, and a snapshot left intact after its clone is extended.
#[cfg(gpu_metal)]
#[test]
fn bounded_window_kv_matches_full_kv_on_cpu_oracle() {
    use crate::metal_backend::PrefillKvRows;
    let layout = layout(2, Some(513));
    let sinks = [0.5_f32, -2.0];
    let row = |i: usize| [((i * 37 % 101) as f32 - 50.0) * 0.01, (i % 7) as f32 * 0.1];
    let (base, tail) = (700, 513);
    let mut full = LayerKvCache::default();
    for i in 0..base + tail {
        full.append(&rows(1, |_| row(i)), &rows(1, |_| row(i + 3)), &layout)
            .expect("invariant: append");
    }
    let stored =
        |offset: usize| -> Vec<f32> { (base..base + tail).flat_map(|i| row(i + offset)).collect() };
    let mut bounded = LayerKvCache::default();
    bounded
        .append_prefill(
            PrefillKvRows::Owned(stored(0)),
            PrefillKvRows::Owned(stored(3)),
            2,
            base,
            &layout,
        )
        .expect("invariant: bounded K/V");
    assert_eq!((bounded.len(), bounded.base_rows()), (base + tail, base));
    let q = Tensor::from_vec(vec![1, 4], vec![0.3, -0.2, 0.1, 0.4]).expect("invariant: q");
    let attend = |cache: &mut LayerKvCache| {
        cached_attention_one(&q, cache, &layout, Some(&sinks))
            .expect("invariant: attention")
            .data()
            .to_vec()
    };
    let snapshot = bounded.clone();
    let at_window = attend(&mut bounded);
    for step in 0..=513 {
        if [0, 1, 513].contains(&step) {
            assert_eq!(
                attend(&mut full),
                attend(&mut bounded),
                "base + 513 + {step}"
            );
        }
        let i = base + tail + step;
        for cache in [&mut full, &mut bounded] {
            cache
                .append(&rows(1, |_| row(i)), &rows(1, |_| row(i + 3)), &layout)
                .expect("invariant: append");
        }
    }
    // The snapshot keeps its own window, at its position.
    let mut restored = snapshot.clone();
    assert_eq!(restored.len(), base + tail);
    assert_eq!(attend(&mut restored), at_window);
    // Truncation: down to the base, never below; a read whose window goes
    // below the base is refused, not wrong.
    assert!(restored.truncate(base - 1).is_err());
    assert_eq!(restored.len(), base + tail);
    restored
        .truncate(base + 100)
        .expect("invariant: truncation above the base");
    assert!(matches!(
        cached_attention_one(&q, &mut restored, &layout, Some(&sinks)),
        Err(InferError::Dimension(_))
    ));
    restored
        .truncate(base)
        .expect("invariant: truncation to the base");
    assert_eq!(restored.len(), base);
    assert!(snapshot.len() == base + tail && snapshot.keys.to_vec() == stored(0));
}
