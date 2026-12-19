//! Tests of the CPU and Metal linear attention, including the naive reference GDN oracle
//! (`naive_gdn_reference`) shared with `metal_backend/tests.rs`.

use super::*;
use crate::test_support::{assert_scan_composes, SCAN_CHUNKS};
use crate::LinearWeight;
use proptest::prelude::*;

/// NAIVE CPU oracle of the Gated DeltaNet recurrence (equations of the module doc).
///
/// Sequential token-by-token loop, f32, ZERO chunking, ZERO rayon,
/// formulation independent of the prod path (`gated_delta`): the decayed state
/// `g_t·S_{t−1}` is materialized before reading, then `S_t = g_t·S_{t−1} + Δ·k_tᵀ`
/// and `y_t = S_t·q_t` are recomputed term by term. Serves as a direct reference
/// for the Metal scan and the CPU path, including the old chunk boundaries.
///
/// Flat layouts: `q`/`k` `[seq, H_k·d_k]`, `v` `[seq, H_v·d_v]`, `g`/`beta`
/// `[seq, H_v]`; `state` `[H_v·d_v·d_k]` (identical to `cache.ssm`), updated
/// in place. Returns `y` `[seq, H_v·d_v]`.
#[expect(
    clippy::too_many_arguments,
    reason = "reference oracle: the five q/k/v/g/β streams stay explicit"
)]
pub(crate) fn naive_gdn_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    seq: usize,
    config: LinearAttentionConfig,
    state: &mut [f32],
) -> Vec<f32> {
    let dk = config.key_head_dim;
    let dv = config.value_head_dim;
    let heads_v = config.num_value_heads;
    let repeat = heads_v / config.num_key_heads;
    let key_dim = config.num_key_heads * dk;
    let value_dim = heads_v * dv;
    assert_eq!(q.len(), seq * key_dim, "oracle: q");
    assert_eq!(k.len(), seq * key_dim, "oracle: k");
    assert_eq!(v.len(), seq * value_dim, "oracle: v");
    assert_eq!(g.len(), seq * heads_v, "oracle: g");
    assert_eq!(beta.len(), seq * heads_v, "oracle: beta");
    assert_eq!(state.len(), heads_v * dv * dk, "oracle: state");

    let mut out = vec![0.0_f32; seq * value_dim];
    for t in 0..seq {
        for value_head in 0..heads_v {
            // GQA: q/k from key head κ = ⌊h/repeat⌋, v/gates specific to h.
            let key_head = value_head / repeat;
            let q_t = &q[t * key_dim + key_head * dk..t * key_dim + (key_head + 1) * dk];
            let k_t = &k[t * key_dim + key_head * dk..t * key_dim + (key_head + 1) * dk];
            let g_t = g[t * heads_v + value_head];
            let beta_t = beta[t * heads_v + value_head];
            for value_col in 0..dv {
                let row = (value_head * dv + value_col) * dk;
                let state_row = &mut state[row..row + dk];
                // g_t·S_{t−1} materialized, then kv = (g_t·S_{t−1})·k_t.
                let mut kv = 0.0_f32;
                for (state_value, key_value) in state_row.iter_mut().zip(k_t.iter()) {
                    *state_value *= g_t;
                    kv += *state_value * *key_value;
                }
                // Δ = β_t·(v_t − kv), then S_t = g_t·S_{t−1} + Δ·k_tᵀ and y_t = S_t·q_t.
                let delta = beta_t * (v[t * value_dim + value_head * dv + value_col] - kv);
                let mut y = 0.0_f32;
                for ((state_value, key_value), query_value) in
                    state_row.iter_mut().zip(k_t.iter()).zip(q_t.iter())
                {
                    *state_value += delta * *key_value;
                    y += *state_value * *query_value;
                }
                out[t * value_dim + value_head * dv + value_col] = y;
            }
        }
    }
    out
}

/// Deterministic generator (64-bit Knuth LCG, fixed seed) → f32 in `[lo, hi)`.
/// No ambient entropy source: the synthetic inputs of the oracles are
/// reproducible to the byte from one run to the next.
pub(crate) struct DeterministicF32 {
    state: u64,
}

impl DeterministicF32 {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_in(&mut self, lo: f32, hi: f32) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Top 24 bits → a fraction exactly representable in f32.
        let unit = ((self.state >> 40) & 0x00ff_ffff) as f32 / 16_777_216.0;
        lo + (hi - lo) * unit
    }

    pub(crate) fn fill(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_in(lo, hi)).collect()
    }
}

/// Synthetic GDN inputs of realistic scale (post-norm) for a pair
/// `(config, seq)`: q ~ RMSNormUnit·d_k⁻¹, k ~ RMSNormUnit·d_k^(−1/2), v O(1),
/// decay ∈ [0.9, 0.999) (bounded intra-chunk γ → ratios γ_i/γ_j ≤ 0.9⁻¹⁶ ≈ 5.4),
/// β ∈ [0.1, 0.9).
pub(crate) struct GdnInputs {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
}

pub(crate) fn synthetic_gdn_inputs(
    config: LinearAttentionConfig,
    seq: usize,
    seed: u64,
) -> GdnInputs {
    let mut rng = DeterministicF32::new(seed);
    let key_dim = config.num_key_heads * config.key_head_dim;
    let value_dim = config.num_value_heads * config.value_head_dim;
    let q_amp = (config.key_head_dim as f32).powf(-1.0);
    let k_amp = (config.key_head_dim as f32).powf(-0.5);
    GdnInputs {
        q: rng.fill(seq * key_dim, -q_amp, q_amp),
        k: rng.fill(seq * key_dim, -k_amp, k_amp),
        v: rng.fill(seq * value_dim, -1.0, 1.0),
        g: rng.fill(seq * config.num_value_heads, 0.9, 0.999),
        beta: rng.fill(seq * config.num_value_heads, 0.1, 0.9),
    }
}

/// Lengths targeting the boundaries of the Metal chunk C=16:
/// 1, C−1, C, C+1 and 3×C+7 (three full chunks + one partial).
pub(crate) const CHUNK_BOUNDARY_LENGTHS: [usize; 5] = [1, 15, 16, 17, 55];

#[test]
fn linear_attention_cached_matches_full_prefix_for_multiple_layer_counts() {
    for layer_count in [1_usize, 2, 3, 4, 5, 6] {
        let config = test_config();
        let layers = (0..layer_count)
            .map(|_| test_linear_attention())
            .collect::<Vec<_>>();
        let mut caches = vec![LinearAttentionCache::default(); layer_count];
        let input = Tensor::from_vec(vec![3, 2], vec![1.0, 0.0, 0.25, 0.75, -0.5, 0.5])
            .expect("invariant: valid input");

        let mut full = input.clone();
        for layer in &layers {
            full = layer
                .forward(config, &full)
                .expect("invariant: valid forward complet");
        }

        let mut cached_rows = Vec::new();
        for token in 0..3 {
            let mut hidden = Tensor::from_vec(
                vec![1, 2],
                input
                    .row_slice(token)
                    .expect("invariant: valid row")
                    .to_vec(),
            )
            .expect("invariant: valid token");
            for (layer, cache) in layers.iter().zip(caches.iter_mut()) {
                hidden = layer
                    .forward_cached(config, &hidden, cache)
                    .expect("invariant: valid forward cache");
            }
            cached_rows.extend_from_slice(hidden.as_row().expect("invariant: row output"));
        }
        let cached = Tensor::from_vec(vec![3, 2], cached_rows).expect("invariant: output cached");

        assert_close(cached.data(), full.data(), 1.0e-5);
    }
}

#[test]
fn linear_attention_rejects_incompatible_heads() {
    let config = LinearAttentionConfig {
        num_key_heads: 2,
        num_value_heads: 3,
        ..test_config()
    };
    let err = test_linear_attention()
        .forward(
            config,
            &Tensor::row(vec![1.0, 0.0]).expect("invariant: row"),
        )
        .expect_err("invariant: incompatible heads rejected");
    assert!(matches!(err, InferError::Dimension(_)));
}

#[cfg(gpu_metal)]
#[test]
fn linear_attention_resident_metal_matches_cpu_cached_sequence() -> Result<()> {
    let executor = match crate::MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let config = test_config();
    let layers = [
        test_linear_attention(),
        test_linear_attention(),
        test_linear_attention(),
    ];
    let mut cpu_caches = vec![LinearAttentionCache::default(); layers.len()];
    let mut resident_caches = vec![LinearAttentionCache::default(); layers.len()];
    let input = [
        vec![1.0, 0.0],
        vec![0.25, 0.75],
        vec![-0.5, 0.5],
        vec![0.1, -0.3],
    ];

    for row in input {
        let mut cpu = Tensor::row(row.clone()).expect("invariant: valid token CPU");
        let mut metal = Tensor::row(row).expect("invariant: valid token Metal");
        for ((layer, cpu_cache), resident_cache) in layers
            .iter()
            .zip(cpu_caches.iter_mut())
            .zip(resident_caches.iter_mut())
        {
            cpu = layer
                .forward_cached(config, &cpu, cpu_cache)
                .expect("invariant: valid CPU cached");
            metal = layer
                .forward_resident_metal_step(config, &metal, resident_cache, &executor)
                .expect("invariant: valid resident Metal cached");
        }
        assert_close(cpu.data(), metal.data(), 2.0e-5);
    }
    Ok(())
}

#[cfg(gpu_metal)]
#[test]
fn linear_attention_batch_resident_dk128_matches_cpu_cached_sequence() -> Result<()> {
    let executor = match crate::MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let config = test_config_dk128();
    let attn = test_linear_attention_dk128()?;
    let input = Tensor::from_vec(vec![4, 2], vec![1.0, 0.0, 0.25, 0.75, -0.5, 0.5, 0.1, -0.3])?;

    let mut cpu_cache = LinearAttentionCache::default();
    let mut cpu_rows = Vec::new();
    for row in 0..4 {
        let token = Tensor::from_vec(vec![1, 2], input.row_slice(row)?.to_vec())?;
        let output = attn.forward_cached(config, &token, &mut cpu_cache)?;
        cpu_rows.extend_from_slice(output.as_row()?);
    }
    let cpu = Tensor::from_vec(vec![4, 2], cpu_rows)?;

    let key_dim = config.key_dim()?;
    let value_dim = config.value_dim()?;
    let conv_dim = key_dim
        .checked_mul(2)
        .and_then(|twice| twice.checked_add(value_dim))
        .ok_or_else(|| InferError::Shape("test linear-attn conv_dim overflows".to_string()))?;
    let conv_state = vec![0.0; (config.conv_kernel_dim - 1) * conv_dim];
    let ssm_state = vec![0.0; config.num_value_heads * config.value_head_dim * config.key_head_dim];
    let mut metal_state = None;
    let metal = executor.linear_attention_cached_batch_resident(
        &input,
        &attn.in_proj_qkv,
        &attn.in_proj_z,
        &attn.in_proj_b,
        &attn.in_proj_a,
        &attn.out_proj,
        &attn.conv1d_weight,
        &attn.a_log,
        &attn.dt_bias,
        &attn.norm_weight,
        &conv_state,
        &ssm_state,
        &mut metal_state,
        crate::metal_backend::LinearAttentionStepSpec {
            num_key_heads: config.num_key_heads,
            num_value_heads: config.num_value_heads,
            key_head_dim: config.key_head_dim,
            value_head_dim: config.value_head_dim,
            conv_kernel_dim: config.conv_kernel_dim,
            rms_eps: config.rms_eps,
            l2_qk_sigmoid_gate: false,
        },
    )?;
    assert_close(cpu.data(), metal.data(), 5.0e-4);
    Ok(())
}

/// The prod CPU path (`gated_delta`, rayon+GQA) reproduces EXACTLY the
/// naive oracle: same sequential order of f32 operations per head (rayon only
/// parallelizes disjoint states), so bit-for-bit equality is expected,
/// tolerance 0.0 by design (any gap = algorithm divergence, not noise).
#[test]
fn gated_delta_matches_naive_oracle_across_lengths_and_gqa_heads() -> Result<()> {
    let configs = [
        // GQA repeat=2, arbitrary dims (generic path).
        LinearAttentionConfig {
            num_key_heads: 2,
            num_value_heads: 4,
            key_head_dim: 8,
            value_head_dim: 6,
            conv_kernel_dim: 4,
            rms_eps: 1.0e-6,
        },
        // GQA repeat=4 single key head, dk128 = the 35B-A3B shape (chunked kernel).
        LinearAttentionConfig {
            num_key_heads: 1,
            num_value_heads: 4,
            key_head_dim: 128,
            value_head_dim: 128,
            conv_kernel_dim: 4,
            rms_eps: 1.0e-6,
        },
    ];
    for (config_index, config) in configs.into_iter().enumerate() {
        let key_dim = config.key_dim()?;
        let value_dim = config.value_dim()?;
        for (length_index, &seq) in CHUNK_BOUNDARY_LENGTHS.iter().enumerate() {
            let seed = 0x5eed_0000 + (config_index * 16 + length_index) as u64;
            let inputs = synthetic_gdn_inputs(config, seq, seed);

            let mut oracle_state =
                vec![0.0_f32; config.num_value_heads * config.value_head_dim * config.key_head_dim];
            let oracle_y = naive_gdn_reference(
                &inputs.q,
                &inputs.k,
                &inputs.v,
                &inputs.g,
                &inputs.beta,
                seq,
                config,
                &mut oracle_state,
            );

            let mut cache = LinearAttentionCache::default();
            let y = gated_delta(
                &Tensor::from_vec(vec![seq, key_dim], inputs.q.clone())?,
                &Tensor::from_vec(vec![seq, key_dim], inputs.k.clone())?,
                &Tensor::from_vec(vec![seq, value_dim], inputs.v.clone())?,
                &Tensor::from_vec(vec![seq, config.num_value_heads], inputs.g.clone())?,
                &Tensor::from_vec(vec![seq, config.num_value_heads], inputs.beta.clone())?,
                config,
                &mut cache,
            )?;

            assert_eq!(
                y.data(),
                oracle_y.as_slice(),
                "y: config {config_index}, seq {seq}"
            );
            assert_eq!(
                cache.ssm, oracle_state,
                "final SSM state: config {config_index}, seq {seq}"
            );
        }
    }
    Ok(())
}

#[test]
fn gated_delta_scan_initial_and_final_state() -> Result<()> {
    // k selects the decayed first column [2, -4]. Half the residual
    // [6, 0] - [2, -4] adds 2 to both rows, leaving column two decayed.
    let mut cache = LinearAttentionCache {
        ssm_shape: Some((1, 2, 2)),
        ssm: vec![4., 6., -8., 2.],
        ..Default::default()
    };
    let half = Tensor::from_vec([1, 1], vec![0.5])?;
    let y = gated_delta(
        &Tensor::from_vec([1, 2], vec![1., 2.])?,
        &Tensor::from_vec([1, 2], vec![1., 0.])?,
        &Tensor::from_vec([1, 2], vec![6., 0.])?,
        &half,
        &half,
        test_config(),
        &mut cache,
    )?;
    assert_eq!(cache.ssm, [4., 3., -2., 1.]);
    assert_eq!(y.data(), [10., 0.]);
    Ok(())
}

// CPU oracle only. `gated_delta_nax_matches_naive_oracle` checks the Metal
// bindings against independent outputs and final state on a supported GPU.
#[test]
fn gated_delta_scan_composes_from_nonzero_state() -> Result<()> {
    let config = LinearAttentionConfig {
        num_value_heads: 2,
        key_head_dim: 3,
        ..test_config()
    };
    let inputs = synthetic_gdn_inputs(config, SCAN_CHUNKS.iter().sum(), 0x5ca1);
    let mut initial = LinearAttentionCache::default();
    ensure_ssm_cache(config, &mut initial)?;
    initial.ssm = DeterministicF32::new(0x5ca2).fill(initial.ssm.len(), -1., 1.);
    assert_scan_composes(
        initial,
        config.value_dim()?,
        |range, state| {
            let rows = |data: &[f32], width: usize| {
                let part = &data[range.start * width..range.end * width];
                Tensor::from_vec([range.len(), width], part.to_vec())
            };
            gated_delta(
                &rows(&inputs.q, config.key_dim()?)?,
                &rows(&inputs.k, config.key_dim()?)?,
                &rows(&inputs.v, config.value_dim()?)?,
                &rows(&inputs.g, config.num_value_heads)?,
                &rows(&inputs.beta, config.num_value_heads)?,
                config,
                state,
            )
        },
        |state| state.ssm.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Structural property: the GDN recurrence commutes with splitting into
    /// ARBITRARY chunks: processing the sequence in one block or in any
    /// sub-blocks (state carried by the cache) gives a bit-identical output,
    /// since `gated_delta` stays sequential per position whatever the batch.
    /// This is the invariant behind the chunked C=16 form of the Metal kernel.
    #[test]
    fn gated_delta_invariant_par_decoupage_en_chunks(
        seq in 1_usize..40,
        seed in proptest::num::u64::ANY,
        splits in proptest::collection::vec(1_usize..8, 0..12),
    ) {
        let config = LinearAttentionConfig {
            num_key_heads: 2,
            num_value_heads: 4,
            key_head_dim: 4,
            value_head_dim: 4,
            conv_kernel_dim: 4,
            rms_eps: 1.0e-6,
        };
        let key_dim = config.key_dim().expect("invariant: key_dim");
        let value_dim = config.value_dim().expect("invariant: value_dim");
        let heads = config.num_value_heads;
        let inputs = synthetic_gdn_inputs(config, seq, seed);
        let rows = |data: &[f32], cols: usize, start: usize, len: usize| -> Tensor {
            Tensor::from_vec(vec![len, cols], data[start * cols..(start + len) * cols].to_vec())
                .expect("invariant: tensor chunk")
        };

        // Reference: the whole sequence in a single call.
        let mut full_cache = LinearAttentionCache::default();
        let full = gated_delta(
            &rows(&inputs.q, key_dim, 0, seq),
            &rows(&inputs.k, key_dim, 0, seq),
            &rows(&inputs.v, value_dim, 0, seq),
            &rows(&inputs.g, heads, 0, seq),
            &rows(&inputs.beta, heads, 0, seq),
            config,
            &mut full_cache,
        ).expect("invariant: gated_delta plein");

        // Same sequence split at arbitrary points proposed by proptest.
        let mut chunked_cache = LinearAttentionCache::default();
        let mut chunked = Vec::with_capacity(seq * value_dim);
        let mut start = 0_usize;
        let mut split_iter = splits.into_iter();
        while start < seq {
            let len = split_iter.next().unwrap_or(seq - start).min(seq - start);
            let out = gated_delta(
                &rows(&inputs.q, key_dim, start, len),
                &rows(&inputs.k, key_dim, start, len),
                &rows(&inputs.v, value_dim, start, len),
                &rows(&inputs.g, heads, start, len),
                &rows(&inputs.beta, heads, start, len),
                config,
                &mut chunked_cache,
            ).expect("invariant: gated_delta chunk");
            chunked.extend_from_slice(out.data());
            start += len;
        }

        prop_assert_eq!(full.data(), chunked.as_slice());
        prop_assert_eq!(&full_cache.ssm, &chunked_cache.ssm);

        // And both match the naive oracle bit for bit (same f32 order).
        let mut oracle_state = vec![0.0_f32; heads * config.value_head_dim * config.key_head_dim];
        let oracle_y = naive_gdn_reference(
            &inputs.q, &inputs.k, &inputs.v, &inputs.g, &inputs.beta,
            seq, config, &mut oracle_state,
        );
        prop_assert_eq!(full.data(), oracle_y.as_slice());
        prop_assert_eq!(&full_cache.ssm, &oracle_state);
    }
}

fn test_config() -> LinearAttentionConfig {
    LinearAttentionConfig {
        num_key_heads: 1,
        num_value_heads: 1,
        key_head_dim: 2,
        value_head_dim: 2,
        conv_kernel_dim: 2,
        rms_eps: 1.0e-6,
    }
}

fn test_config_dk128() -> LinearAttentionConfig {
    LinearAttentionConfig {
        num_key_heads: 1,
        num_value_heads: 1,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1.0e-6,
    }
}

fn test_linear_attention() -> LinearAttention {
    LinearAttention::new(LinearAttentionWeights {
        in_proj_qkv: linear(Tensor::from_vec(
            vec![6, 2],
            vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 1.0],
        )),
        in_proj_z: linear(identity2()),
        in_proj_b: linear(Tensor::from_vec(vec![1, 2], vec![1.0, 0.0])),
        in_proj_a: linear(Tensor::from_vec(vec![1, 2], vec![0.0, 1.0])),
        out_proj: linear(identity2()),
        conv1d_weight: Tensor::from_vec(
            vec![6, 2, 1],
            vec![
                0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0,
            ],
        )
        .expect("invariant: valid conv"),
        a_log: Tensor::from_vec(vec![1], vec![0.0]).expect("invariant: valid A_log"),
        dt_bias: Tensor::from_vec(vec![1], vec![0.0]).expect("invariant: valid dt_bias"),
        norm_weight: Tensor::from_vec(vec![2], vec![1.0, 1.0]).expect("invariant: valid norm"),
    })
}

fn test_linear_attention_dk128() -> Result<LinearAttention> {
    let config = test_config_dk128();
    let key_dim = config.key_dim()?;
    let value_dim = config.value_dim()?;
    let conv_dim = key_dim
        .checked_mul(2)
        .and_then(|twice| twice.checked_add(value_dim))
        .ok_or_else(|| InferError::Shape("test linear-attn conv_dim overflows".to_string()))?;
    Ok(LinearAttention::new(LinearAttentionWeights {
        in_proj_qkv: linear(patterned_tensor(
            vec![conv_dim, 2],
            conv_dim * 2,
            0.045,
            0.1,
        )),
        in_proj_z: linear(patterned_tensor(
            vec![value_dim, 2],
            value_dim * 2,
            0.035,
            0.3,
        )),
        in_proj_b: linear(Tensor::from_vec(vec![1, 2], vec![0.05, -0.03])),
        in_proj_a: linear(Tensor::from_vec(vec![1, 2], vec![-0.02, 0.04])),
        out_proj: linear(patterned_tensor(
            vec![2, value_dim],
            2 * value_dim,
            0.04,
            0.7,
        )),
        conv1d_weight: patterned_tensor(
            vec![conv_dim, config.conv_kernel_dim, 1],
            conv_dim * config.conv_kernel_dim,
            0.025,
            1.1,
        )?,
        a_log: Tensor::from_vec(vec![1], vec![0.01])?,
        dt_bias: Tensor::from_vec(vec![1], vec![-0.2])?,
        norm_weight: Tensor::from_vec(vec![value_dim], vec![1.0; value_dim])?,
    }))
}

fn patterned_tensor(shape: Vec<usize>, len: usize, scale: f32, phase: f32) -> Result<Tensor> {
    let data = (0..len)
        .map(|idx| (((idx as f32) + phase) * 0.017).sin() * scale)
        .collect();
    Tensor::from_vec(shape, data)
}

fn linear(weight: Result<Tensor>) -> Linear {
    Linear::from_weight(
        LinearWeight::Dense(weight.expect("invariant: valid weights")),
        None,
    )
    .expect("invariant: valid linear")
}

fn identity2() -> Result<Tensor> {
    Tensor::from_vec(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])
}

#[test]
fn legacy_linear_comparison_diagnostics() {
    use crate::oracle::assert_panics_with;
    assert_close(&[], &[], f32::NAN);
    assert_close(&[f32::INFINITY], &[1.0], f32::INFINITY);
    for value in [2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_panics_with(
            &format!("idx=1, left={value}, right=0, tolerance=0.1"),
            || {
                assert_close(&[0.0, value], &[0.0, 0.0], 0.1);
            },
        );
        assert_panics_with(
            &format!("idx=1, left=0, right={value}, tolerance=0.1"),
            || {
                assert_close(&[0.0, 0.0], &[0.0, value], 0.1);
            },
        );
    }
    assert_panics_with(
        "assertion `left == right` failed\n  left: 1\n right: 0",
        || assert_close(&[f32::NAN], &[], 0.1),
    );
}

fn assert_close(left: &[f32], right: &[f32], tolerance: f32) {
    assert_eq!(left.len(), right.len());
    for (idx, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        assert!(
            (l - r).abs() <= tolerance,
            "idx={idx}, left={l}, right={r}, tolerance={tolerance}"
        );
    }
}

#[test]
fn flash_next_l2_norm_keeps_epsilon_unscaled_on_low_norm_heads() {
    // Head of very small norm: the transformers ε (1e-6) is not multiplied
    // by d (≠ the RMS unit of the other families, x128 at d=128).
    let d = 128;
    let x = Tensor::from_vec(vec![1, d], vec![1.0e-4; d]).expect("invariant: shape");
    let l2 = super::l2_norm_heads(&x, 1, d, 1.0e-6).expect("invariant: norme");
    let sum: f32 = 1.0e-8 * d as f32;
    let expected = 1.0e-4 / (sum + 1.0e-6).sqrt();
    assert!((l2.data()[0] - expected).abs() <= expected * 1.0e-6);
    let rms = super::rms_norm_heads_unit(&x, 1, d, 1.0e-6).expect("invariant: norme");
    let rms_as_l2 = rms.data()[0] / (d as f32).sqrt();
    assert!(
        (rms_as_l2 - expected).abs() > expected * 0.1,
        "the two ε must differ"
    );
}

/// Naive reference of the Flash-Next forward (`forward_flash_next_cpu`), written
/// independently: dense projections, zero-padded causal conv, SiLU,
/// l2 norm `x/√(Σx²+ε)` per head (q·d_k^(−1/2)), β = σ(b),
/// g = exp(−exp(A_log)·softplus(a + dt_bias)), naive recurrence, per-head RMSNorm
/// with gain w, `σ(z)` or `SiLU(z)` gate, output projection.
#[expect(
    clippy::too_many_arguments,
    reason = "reference oracle: weights and dimensions stay explicit"
)]
pub(crate) fn naive_flash_next(
    x: &[f32],
    seq: usize,
    hidden: usize,
    w: &[Vec<f32>; 5],
    conv: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm: &[f32],
    config: LinearAttentionConfig,
    sigmoid_gate: bool,
) -> (Vec<f32>, Vec<f32>) {
    let matmul = |w: &[f32], rows: usize| -> Vec<f32> {
        let mut out = vec![0.0_f32; seq * rows];
        for t in 0..seq {
            for r in 0..rows {
                out[t * rows + r] = (0..hidden)
                    .map(|c| w[r * hidden + c] * x[t * hidden + c])
                    .sum();
            }
        }
        out
    };
    let (hk, hv, dk, dv, kk) = (
        config.num_key_heads,
        config.num_value_heads,
        config.key_head_dim,
        config.value_head_dim,
        config.conv_kernel_dim,
    );
    let (key_dim, value_dim) = (hk * dk, hv * dv);
    let conv_dim = 2 * key_dim + value_dim;
    let qkv = matmul(&w[0], conv_dim);
    let z = matmul(&w[1], value_dim);
    let b = matmul(&w[2], hv);
    let a = matmul(&w[3], hv);
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let mut conv_out = vec![0.0_f32; seq * conv_dim];
    for t in 0..seq {
        for c in 0..conv_dim {
            let mut acc = 0.0_f32;
            for j in 0..kk {
                // Input at t − (K−1) + j, zero before the start.
                if let Some(src) = (t + j).checked_sub(kk - 1) {
                    acc += conv[c * kk + j] * qkv[src * conv_dim + c];
                }
            }
            conv_out[t * conv_dim + c] = acc * sig(acc);
        }
    }
    let l2 = |part: &mut [f32], scale: f32| {
        for head in part.chunks_exact_mut(dk) {
            let inv = 1.0 / (head.iter().map(|v| v * v).sum::<f32>() + 1.0e-6).sqrt();
            head.iter_mut().for_each(|v| *v *= inv * scale);
        }
    };
    let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..seq {
        let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
        let mut qt = row[..key_dim].to_vec();
        let mut kt = row[key_dim..2 * key_dim].to_vec();
        l2(&mut qt, (dk as f32).powf(-0.5));
        l2(&mut kt, 1.0);
        q.extend(qt);
        k.extend(kt);
        v.extend_from_slice(&row[2 * key_dim..]);
    }
    let beta: Vec<f32> = b.iter().map(|&v| sig(v)).collect();
    let g: Vec<f32> = (0..seq * hv)
        .map(|i| {
            let h = i % hv;
            let softplus = (1.0 + (a[i] + dt_bias[h]).exp()).ln();
            (-(a_log[h].exp()) * softplus).exp()
        })
        .collect();
    let mut state = vec![0.0_f32; hv * dv * dk];
    let y = naive_gdn_reference(&q, &k, &v, &g, &beta, seq, config, &mut state);
    let mut gated = vec![0.0_f32; seq * value_dim];
    for t in 0..seq {
        for h in 0..hv {
            let start = t * value_dim + h * dv;
            let head = &y[start..start + dv];
            let inv =
                1.0 / (head.iter().map(|v| v * v).sum::<f32>() / dv as f32 + config.rms_eps).sqrt();
            for d in 0..dv {
                let zt = z[start + d];
                let gate = if sigmoid_gate { sig(zt) } else { zt * sig(zt) };
                gated[start + d] = head[d] * inv * norm[d] * gate;
            }
        }
    }
    let mut out = vec![0.0_f32; seq * hidden];
    for t in 0..seq {
        for r in 0..hidden {
            out[t * hidden + r] = (0..value_dim)
                .map(|c| w[4][r * value_dim + c] * gated[t * value_dim + c])
                .sum();
        }
    }
    (out, state)
}

#[test]
fn flash_next_forward_matches_naive_reference_for_both_gates() {
    let config = LinearAttentionConfig {
        num_key_heads: 1,
        num_value_heads: 2,
        key_head_dim: 4,
        value_head_dim: 4,
        conv_kernel_dim: 3,
        rms_eps: 1.0e-6,
    };
    let (hidden, seq) = (3, 7);
    let (key_dim, value_dim) = (4, 8);
    let conv_dim = 2 * key_dim + value_dim;
    let mut rng = DeterministicF32::new(0x5157_454e);
    // Low-amplitude q/k projections: Σx² ~ 1e-7, comparable to ε, which
    // distinguishes x/√(Σx²+ε) from the RMS unit x/√(Σx²+d·ε).
    let mut w_qkv = rng.fill(conv_dim * hidden, -0.5, 0.5);
    for value in &mut w_qkv[..2 * key_dim * hidden] {
        *value *= 2.0e-3;
    }
    let w = [
        w_qkv,
        rng.fill(value_dim * hidden, -1.5, 1.5),
        rng.fill(2 * hidden, -0.8, 0.8),
        rng.fill(2 * hidden, -0.8, 0.8),
        rng.fill(hidden * value_dim, -0.6, 0.6),
    ];
    let conv = rng.fill(conv_dim * 3, -0.7, 0.7);
    let a_log = rng.fill(2, -0.5, 0.5);
    let dt_bias = rng.fill(2, -0.3, 0.3);
    let norm = rng.fill(4, 0.8, 1.2);
    let x = rng.fill(seq * hidden, -1.0, 1.0);
    let dense = |data: &[f32], rows: usize, cols: usize| {
        linear(Tensor::from_vec(vec![rows, cols], data.to_vec()))
    };
    let layer = LinearAttention::new(LinearAttentionWeights {
        in_proj_qkv: dense(&w[0], conv_dim, hidden),
        in_proj_z: dense(&w[1], value_dim, hidden),
        in_proj_b: dense(&w[2], 2, hidden),
        in_proj_a: dense(&w[3], 2, hidden),
        out_proj: dense(&w[4], hidden, value_dim),
        conv1d_weight: Tensor::from_vec(vec![conv_dim, 1, 3], conv.clone())
            .expect("invariant: conv"),
        a_log: Tensor::from_vec(vec![2], a_log.clone()).expect("invariant: A_log"),
        dt_bias: Tensor::from_vec(vec![2], dt_bias.clone()).expect("invariant: dt_bias"),
        norm_weight: Tensor::from_vec(vec![4], norm.clone()).expect("invariant: norm"),
    });
    let input = Tensor::from_vec(vec![seq, hidden], x.clone()).expect("invariant: input");
    let mut outputs = Vec::new();
    for sigmoid_gate in [true, false] {
        let got = layer
            .forward_flash_next_cpu(config, &input, sigmoid_gate)
            .expect("invariant: forward Flash-Next");
        let (expected, _) = naive_flash_next(
            &x,
            seq,
            hidden,
            &w,
            &conv,
            &a_log,
            &dt_bias,
            &norm,
            config,
            sigmoid_gate,
        );
        assert_close(got.data(), &expected, 1.0e-5);
        outputs.push(got.data().to_vec());
    }
    // The gate is not ignored: σ(z) and SiLU(z) give distinct outputs.
    let diff: f32 = outputs[0]
        .iter()
        .zip(&outputs[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(diff > 1.0e-2, "σ and SiLU gates indistinguishable ({diff})");
    // The Flash-Next l2 norm differs from the RMS unit of the other families here.
    let legacy = layer
        .forward(config, &input)
        .expect("invariant: forward legacy");
    let legacy_diff: f32 = legacy
        .data()
        .iter()
        .zip(&outputs[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        legacy_diff > 1.0e-3,
        "l2 norm indistinguishable from the RMS unit ({legacy_diff})"
    );
}
