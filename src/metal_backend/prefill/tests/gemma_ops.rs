//! Both tails see the same full and sliding attention inputs. The deliberately
//! different V projection must be ignored when a global layer shares raw K.
use super::*;
use crate::metal_backend::ops::shadow::{self, gemma};

fn witness(parallel: bool) -> Result<()> {
    gemma::policy()?;
    let ex = MetalExecutor::new()?;
    const H: usize = 16;
    const EPS: f32 = 1e-6;
    let input_norm = deterministic_norm(H, 11)?;
    let post_norm = deterministic_norm(H, 19)?;
    let q_norm = deterministic_norm(H, 23)?;
    let k_norm = deterministic_norm(H, 31)?;
    let linear = |seed| Linear::new(deterministic_tensor(H, H, seed, 0.09)?, None);
    let (q, k, v, o) = (linear(41)?, linear(43)?, linear(47)?, linear(53)?);
    let (gate, up, down) = (linear(59)?, linear(61)?, linear(67)?);
    let pre = deterministic_norm(H, 71)?;
    let post = deterministic_norm(H, 73)?;
    let post1 = deterministic_norm(H, 79)?;
    let pre2 = deterministic_norm(H, 83)?;
    let post2 = deterministic_norm(H, 89)?;
    let scale = Tensor::from_vec(vec![1], vec![0.95])?;
    let router = Linear::new(deterministic_tensor(4, H, 97, 0.19)?, None)?;
    let router_norm = deterministic_norm(H, 101)?;
    let experts = deterministic_gemma_experts(4, H, H, 103)?;
    let scales = Tensor::from_vec(vec![4], vec![0.85, 1.1, 0.7, 1.25])?;
    let tail = if parallel {
        PrefillMoeTail::GemmaParallel {
            dense_gate_proj: &gate,
            dense_up_proj: &up,
            dense_down_proj: &down,
            pre_feedforward_norm: &pre,
            post_feedforward_norm_1: &post1,
            router: &router,
            experts: &experts,
            top_k: 2,
            router_norm: Some((&router_norm, EPS)),
            per_expert_scale: Some(&scales),
            pre_feedforward_norm_2: &pre2,
            post_feedforward_norm_2: &post2,
            post_feedforward_norm: &post,
            layer_scalar: Some(&scale),
            dense_inter_dim: H,
        }
    } else {
        PrefillMoeTail::GemmaDense {
            gate_proj: &gate,
            up_proj: &up,
            down_proj: &down,
            pre_feedforward_norm: &pre,
            post_feedforward_norm: &post,
            layer_scalar: Some(&scale),
            inter_dim: H,
        }
    };
    let rows: &[usize] =
        if crate::runtime_flags::env_var_exact("OPS8_EDGES").as_deref() == Some("1") {
            &[
                1, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4100,
            ]
        } else {
            &[1, 2, 8, 31, 32, 33]
        };
    for &seq in rows {
        let input = deterministic_tensor(seq, H, 7, 1.3)?;
        for window in [None, Some(32)] {
            let spec = PrefillAttentionSpec {
                seq,
                hidden_dim: H,
                q_heads: 1,
                kv_heads: 1,
                head_dim: H,
                rope_dims: if window.is_some() { H } else { H / 2 },
                rope_frequency_dim: H,
                rope_theta: 10_000.0,
                attn_scalar: 256.0,
                window,
                k_eq_v: window.is_none(),
                value_norm: true,
                eps: EPS,
            };
            let layer = PrefillMoeLayer {
                input_norm: &input_norm,
                attention: PrefillAttentionLayer::Full {
                    q_proj: &q,
                    k_proj: &k,
                    v_proj: &v,
                    o_proj: &o,
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    gated: false,
                    sinks: None,
                },
                attention_spec: spec,
                post_norm: &post_norm,
                post_norm_before_residual: true,
                tail,
            };
            let run = |ex: &MetalExecutor| {
                shadow::capture(|| {
                    let ((output, caches), paths) =
                        gemma::dispatches(|| ex.qwen_moe_prefill_resident(&input, &[layer], spec))?;
                    let (keys, values) = full_cache(&caches)?;
                    for (name, tensor) in [("keys", keys), ("values", values), ("output", output)] {
                        assert_eq!(tensor.shape(), [seq, H]);
                        assert!(tensor.data().iter().all(|v| v.is_finite()));
                        shadow::terminal(name, tensor.data().iter().map(|v| v.to_bits()).collect());
                    }
                    Ok(paths)
                })
            };
            let trace = run(&ex)?;
            let label = format!("parallel={parallel} rows={seq} window={window:?}");
            let expected = if parallel { 11 } else { 7 };
            assert_eq!(trace.words.len(), expected, "{label}");
            gemma::digest(
                &format!("{label} paths"),
                trace.output.join("\n").as_bytes(),
            );
            for (name, words) in &trace.words {
                gemma::digest(&format!("{label} {name}"), words);
            }
            eprintln!("ops8-path {label} {:?}", trace.visited);
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal Gemma dense branch, active KV and output"]
fn gemma_dense_witness_synthetic() -> Result<()> {
    witness(false)
}

#[test]
#[ignore = "synthetic Metal Gemma parallel branches and scaled routes"]
fn gemma_parallel_witness_synthetic() -> Result<()> {
    witness(true)
}
