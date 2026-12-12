//! One-layer synthetic BERT: two orthogonal directions, no real weights.
use std::collections::BTreeMap;
use std::path::Path;

pub fn write_model(path: &Path) {
    const H: usize = 384;
    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut add = |name: &str, shape: Vec<usize>, values: Vec<f32>| {
        tensors.insert(
            name.into(),
            (shape, values.iter().flat_map(|v| v.to_le_bytes()).collect()),
        );
    };
    let direction = |kind: usize| -> Vec<f32> {
        (0..H)
            .map(|d| {
                if (d >> kind).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect()
    };
    let a = direction(0);
    let b = direction(1);
    let words = [vec![0.0; H], a.clone(), b.clone(), a, b].concat();
    add("embeddings.word_embeddings.weight", vec![5, H], words);
    add(
        "embeddings.position_embeddings.weight",
        vec![16, H],
        vec![0.0; 16 * H],
    );
    add(
        "embeddings.token_type_embeddings.weight",
        vec![1, H],
        vec![0.0; H],
    );
    for prefix in [
        "embeddings.LayerNorm",
        "encoder.layer.0.attention.output.LayerNorm",
        "encoder.layer.0.output.LayerNorm",
    ] {
        add(&format!("{prefix}.weight"), vec![H], vec![1.0; H]);
        add(&format!("{prefix}.bias"), vec![H], vec![0.0; H]);
    }
    for (name, identity) in [
        ("attention.self.query", false),
        ("attention.self.key", false),
        ("attention.self.value", true),
        ("attention.output.dense", true),
    ] {
        let mut w = vec![0.0; H * H];
        if identity {
            for d in 0..H {
                w[d * H + d] = 1.0;
            }
        }
        let prefix = format!("encoder.layer.0.{name}");
        add(&format!("{prefix}.weight"), vec![H, H], w);
        add(&format!("{prefix}.bias"), vec![H], vec![0.0; H]);
    }
    add(
        "encoder.layer.0.intermediate.dense.weight",
        vec![1, H],
        vec![0.0; H],
    );
    add(
        "encoder.layer.0.intermediate.dense.bias",
        vec![1],
        vec![0.0],
    );
    add(
        "encoder.layer.0.output.dense.weight",
        vec![H, 1],
        vec![0.0; H],
    );
    add("encoder.layer.0.output.dense.bias", vec![H], vec![0.0; H]);
    let views: BTreeMap<_, _> = tensors
        .iter()
        .map(|(name, (shape, bytes))| {
            (
                name,
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                    .expect("invariant: synthetic tensor"),
            )
        })
        .collect();
    let bytes =
        safetensors::tensor::serialize(views, None).expect("invariant: synthetic safetensors");
    std::fs::write(path.join("model.safetensors"), bytes).expect("invariant: temporary directory");
    std::fs::write(path.join("config.json"), r#"{"hidden_size":384,"num_hidden_layers":1,"num_attention_heads":1,"layer_norm_eps":1e-12}"#)
        .expect("invariant: temporary directory");
    // WhitespaceSplit keeps the prefix with its colon as one token.
    let tokenizer = serde_json::json!({
        "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
        "normalizer":null, "pre_tokenizer":{"type":"WhitespaceSplit"},
        "post_processor":null, "decoder":null,
        "model":{"type":"WordLevel", "vocab":{"[UNK]":0,"query:":1,"passage:":2,"rouge":3,"bleu":4},"unk_token":"[UNK]"}
    });
    std::fs::write(path.join("tokenizer.json"), tokenizer.to_string())
        .expect("invariant: temporary directory");
}

pub fn assert_golden(vector: &[f32], mixed: bool, passage: bool) {
    assert_eq!(vector.len(), 384);
    // Analytic oracle: LN keeps the directions, uniform attention;
    // mean of two orthogonal directions = (a+b)/sqrt(2*384).
    for (d, &actual) in vector.iter().enumerate() {
        let a = if d % 2 == 0 { 1.0 } else { -1.0 };
        let b = if (d / 2) % 2 == 0 { 1.0 } else { -1.0 };
        let expected = if mixed {
            (a + b) / 768.0_f32.sqrt()
        } else {
            (if passage { b } else { a }) / 384.0_f32.sqrt()
        };
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 1e-6,
            "dimension {d}: {actual} != {expected}"
        );
    }
    let norm: f32 = vector.iter().map(|x| x * x).sum();
    assert!((norm - 1.0).abs() <= 1e-5, "squared norm {norm}");
}

/// Three tokens: one direction A then two B. Normalizing each
/// row after attention makes this oracle sensitive to a skipped layer.
pub fn assert_uneven_golden(vector: &[f32]) {
    assert_eq!(vector.len(), 384);
    // After uniform attention + residual + LN:
    // row A = (4A+2B)/sqrt(20), rows B = (A+5B)/sqrt(26).
    let a = 4.0_f64 / 20.0_f64.sqrt() + 2.0 / 26.0_f64.sqrt();
    let b = 2.0_f64 / 20.0_f64.sqrt() + 10.0 / 26.0_f64.sqrt();
    let norm = (384.0 * (a * a + b * b)).sqrt();
    for (d, &actual) in vector.iter().enumerate() {
        let sign_a = if d % 2 == 0 { 1.0 } else { -1.0 };
        let sign_b = if (d / 2) % 2 == 0 { 1.0 } else { -1.0 };
        let expected = ((sign_a * a + sign_b * b) / norm) as f32;
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 1e-6,
            "asymmetric dimension {d}: {actual} != {expected}"
        );
    }
}
