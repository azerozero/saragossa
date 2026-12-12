//! **Gated DeltaNet** recurrent linear attention (the linear-attn layers of the
//! `qwen3_5_moe` hybrid models, e.g. 35B-A3B): CPU reference path and
//! dispatch to the Metal kernels (resident / batched-chunked).
//!
//! # Gated DeltaNet rule (sequential form)
//!
//! Each value head `h` carries a recurrent state `S ∈ ℝ^{d_v×d_k}` (zero at
//! the start). At token `t`, with `q_t, k_t ∈ ℝ^{d_k}`, `v_t ∈ ℝ^{d_v}` and the
//! scalar gates `g_t, β_t ∈ (0,1)`:
//!
//! ```text
//! S_t = g_t·S_{t−1} + β_t·(v_t − g_t·S_{t−1}·k_t)·k_tᵀ     (gated delta update)
//! y_t = S_t·q_t                                            (read)
//! ```
//!
//! or, as an isolated operator: `S_t = (I − β_t·k_t·k_tᵀ)·(g_t·S_{t−1}) + β_t·v_t·k_tᵀ`.
//! `g_t` (gate *a*) erases memory, `β_t` (gate *b*) doses the write; the
//! term `−β_t·(g_t·S_{t−1}·k_t)·k_tᵀ` is the **delta rule**: the association
//! carried by `k_t` is *replaced* (delta toward `v_t`) instead of accumulated.
//! This is exactly the `gated_delta` loop, flat state
//! `[num_value_heads][d_v][d_k]` (one row of `S` per value column).
//!
//! # Gates and normalizations (as implemented by `forward_inner`)
//!
//! Input `x` (hidden, `[seq, d_model]`), biasless projections:
//!
//! ```text
//! [q̃ ‖ k̃ ‖ ṽ] = SiLU(CausalConv1D_depthwise(W_qkv·x))    (kernel K, memory K−1 tokens)
//! q_t = RMSNormUnit_head(q̃_t, ε=1e-6) · d_k⁻¹              ("squared" scale, see key_scale)
//! k_t = RMSNormUnit_head(k̃_t, ε=1e-6) · d_k^(−1/2)
//! β_t = σ(W_b·x_t)                                          (scalar per value head)
//! g_t = exp(−exp(A_log)·softplus(W_a·x_t + dt_bias))        (decay ∈ (0,1), per value head)
//! y'_t = RMSNorm_head(y_t, learned weight, ε=rms_eps)
//! out_t = W_out·(y'_t ⊙ SiLU(W_z·x_t))                      (output gate z)
//! ```
//!
//! `RMSNormUnit` normalizes each head without a learned weight (fixed ε 1e-6); the
//! output RMSNorm applies a learned weight shared across heads (`norm_weight`,
//! length `d_v`). The depthwise causal conv keeps `K−1` tokens of history per
//! channel in `LinearAttentionCache::conv` (token-by-token decoding without recomputation).
//!
//! # GQA (grouped-query)
//!
//! `num_value_heads = repeat × num_key_heads`: the `repeat` value heads
//! `h ∈ [κ·repeat, (κ+1)·repeat)` **share** `q_t`/`k_t` of the key head
//! `κ = ⌊h/repeat⌋`, but each keeps its own state `S`, its gates
//! `g_t, β_t` and its slice `v_t`.
//!
//! # Old chunked path
//!
//! The `chunk_delta_seq_layout` and `_tc` kernels were removed. Their ratios
//! of cumulative decay products could divide by zero; the TC variant
//! read past the 16-token tails and synchronized the device state badly.
//! `SARAGOSSA_RUST_LINEAR_CHUNKED=1` is now explicitly rejected.
//! Removing this flag keeps the default paths: NAX for the shapes it
//! already supports, sequential scan otherwise. NAX is not widened.
//! The CPU GQA oracles, at the 16-token boundaries and beyond 256 tokens,
//! stay applied to the sequential scan with their tolerances unchanged.

#[cfg(gpu_metal)]
use crate::runtime_flags::{env_flag, trace_linear_attn_enabled};
use crate::{silu, ForwardRuntime, InferError, Linear, Result, Tensor};
use rayon::prelude::*;
#[cfg(gpu_metal)]
use std::sync::OnceLock;

/// Dimensions of a Gated DeltaNet layer (GQA heads, causal conv, RMSNorm ε).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearAttentionConfig {
    /// Number of key/query heads `H_k` (shared by `repeat` value heads).
    pub num_key_heads: usize,
    /// Number of value heads `H_v = repeat × H_k` (one state `S` each).
    pub num_value_heads: usize,
    /// Dimension `d_k` of a key/query head.
    pub key_head_dim: usize,
    /// Dimension `d_v` of a value head.
    pub value_head_dim: usize,
    /// Kernel size `K` of the depthwise causal conv (memory `K−1` tokens).
    pub conv_kernel_dim: usize,
    /// ε of the output RMSNorm (learned weight `norm_weight`).
    pub rms_eps: f32,
}

/// Conv K-1/K and SSM lengths, checked before any snapshot allocation.
pub(crate) fn snapshot_geometry(
    conv_dim: usize,
    kernel: usize,
    ssm_shape: (usize, usize, usize),
) -> Result<(usize, usize, usize)> {
    let lengths = || {
        Some((
            kernel.checked_sub(1)?.checked_mul(conv_dim)?,
            kernel.checked_mul(conv_dim)?,
            ssm_shape
                .0
                .checked_mul(ssm_shape.1)?
                .checked_mul(ssm_shape.2)?,
        ))
    };
    lengths().ok_or_else(|| InferError::Dimension("invalid conv/SSM geometry".into()))
}

impl LinearAttentionConfig {
    /// Returns the total key/query width `H_k × d_k`.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Shape`] if the product overflows `usize`.
    pub(crate) fn key_dim(self) -> Result<usize> {
        checked_mul(self.num_key_heads, self.key_head_dim, "linear key_dim")
    }

    /// Returns the total value width `H_v × d_v`.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::Shape`] if the product overflows `usize`.
    pub(crate) fn value_dim(self) -> Result<usize> {
        checked_mul(
            self.num_value_heads,
            self.value_head_dim,
            "linear value_dim",
        )
    }

    /// Returns the causal conv width: `2×key_dim + value_dim` (q̃‖k̃‖ṽ).
    pub(crate) fn conv_dim(self) -> Result<usize> {
        let key_dim = self.key_dim()?;
        let value_dim = self.value_dim()?;
        key_dim
            .checked_mul(2)
            .and_then(|twice| twice.checked_add(value_dim))
            .ok_or_else(|| InferError::Shape("linear conv_dim too large".to_string()))
    }

    /// Rejects zero dimensions and an `H_v` that is not a multiple of `H_k` (GQA).
    fn validate(self) -> Result<()> {
        if self.num_key_heads == 0
            || self.num_value_heads == 0
            || self.key_head_dim == 0
            || self.value_head_dim == 0
            || self.conv_kernel_dim == 0
        {
            return Err(InferError::Dimension(format!(
                "linear-attn dims invalides: key_heads={}, value_heads={}, key_dim={}, value_dim={}, kernel={}",
                self.num_key_heads,
                self.num_value_heads,
                self.key_head_dim,
                self.value_head_dim,
                self.conv_kernel_dim
            )));
        }
        if !self.num_value_heads.is_multiple_of(self.num_key_heads) {
            return Err(InferError::Dimension(format!(
                "linear-attn value_heads {} not divisible by key_heads {}",
                self.num_value_heads, self.num_key_heads
            )));
        }
        Ok(())
    }
}

/// Gated DeltaNet layer: frozen weights + CPU/Metal dispatch (see the module doc).
#[derive(Clone, Debug)]
pub(crate) struct LinearAttention {
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    out_proj: Linear,
    conv1d_weight: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm_weight: Tensor,
}

/// Weights of a Gated DeltaNet layer, as loaded from the safetensors.
#[derive(Clone, Debug)]
pub(crate) struct LinearAttentionWeights {
    /// Fused projection `W_qkv` to `[q̃‖k̃‖ṽ]` (`conv_dim` outputs).
    pub in_proj_qkv: Linear,
    /// Projection `W_z` of the output gate (`value_dim` outputs).
    pub in_proj_z: Linear,
    /// Projection `W_b` of the write gate `β_t = σ(·)` (`H_v` outputs).
    pub in_proj_b: Linear,
    /// Projection `W_a` of the decay `g_t` (`H_v` outputs, see `compute_decay`).
    pub in_proj_a: Linear,
    /// Output projection `W_out` applied to `y' ⊙ SiLU(z)`.
    pub out_proj: Linear,
    /// Depthwise causal conv kernel, `[conv_dim, K, 1]` or `[conv_dim, 1, K]`.
    pub conv1d_weight: Tensor,
    /// `A_log` (`[H_v]`): log amplitude of the decay, `g_t = exp(−exp(A_log)·dt)`.
    pub a_log: Tensor,
    /// `dt_bias` (`[H_v]`): bias of the step `dt = softplus(W_a·x + dt_bias)`.
    pub dt_bias: Tensor,
    /// Learned weight (`[d_v]`) of the per-head output RMSNorm.
    pub norm_weight: Tensor,
}

/// Recurrent state of a layer: conv history (`K−1` tokens) + SSM state `S`.
///
/// `ssm` is the flat `[H_v][d_v][d_k]` (one row of `S` per value column);
/// `metal` is the GPU-resident mirror (not cloned: each stream rebuilds its own).
#[derive(Debug, Default)]
pub(crate) struct LinearAttentionCache {
    pub(crate) conv: Vec<f32>,
    pub(crate) conv_dim: Option<usize>,
    pub(crate) ssm: Vec<f32>,
    pub(crate) ssm_shape: Option<(usize, usize, usize)>,
    #[cfg(gpu_metal)]
    metal: Option<crate::metal_backend::LinearAttentionMetalState>,
}

/// Captures the numerical boundaries of a Gated DeltaNet layer.
#[cfg(all(test, feature = "devtools"))]
pub(crate) struct LinearAttentionPrecisionCapture {
    pub q_proj: Tensor,
    pub k_proj: Tensor,
    pub v_proj: Tensor,
    pub attention: Tensor,
    pub o_proj: Tensor,
}

impl Clone for LinearAttentionCache {
    // NOTE: CPU clone only; the resident Metal state is deliberately
    // dropped (GPU buffers cannot be shared across streams; it will be regenerated).
    fn clone(&self) -> Self {
        Self {
            conv: self.conv.clone(),
            conv_dim: self.conv_dim,
            ssm: self.ssm.clone(),
            ssm_shape: self.ssm_shape,
            #[cfg(gpu_metal)]
            metal: None,
        }
    }
}

impl LinearAttention {
    /// Builds the layer from the loaded weights (no validation here).
    pub(crate) fn new(weights: LinearAttentionWeights) -> Self {
        Self {
            in_proj_qkv: weights.in_proj_qkv,
            in_proj_z: weights.in_proj_z,
            in_proj_b: weights.in_proj_b,
            in_proj_a: weights.in_proj_a,
            out_proj: weights.out_proj,
            conv1d_weight: weights.conv1d_weight,
            a_log: weights.a_log,
            dt_bias: weights.dt_bias,
            norm_weight: weights.norm_weight,
        }
    }

    #[cfg(gpu_metal)]
    pub(crate) fn materialize_metal_weight_buffers(
        &mut self,
        metal: &crate::MetalExecutor,
    ) -> Result<()> {
        let weights = self.resident_weights();
        for (weight, label) in [
            (weights.in_proj_qkv.weight(), "cpu_release_linear_qkv"),
            (weights.in_proj_z.weight(), "cpu_release_linear_z"),
            (weights.in_proj_b.weight(), "cpu_release_linear_b"),
            (weights.in_proj_a.weight(), "cpu_release_linear_a"),
            (weights.out_proj.weight(), "cpu_release_linear_out"),
        ] {
            let _ = metal.resolve_linear_weight_buffers(weight, label)?;
        }
        let resolved = metal.resolve_linear_attn_resident_dense_weights(weights)?;
        let alias = if resolved.full.is_some() {
            metal.retained_linear_attn_qkv_z_aliases(weights)?
        } else {
            None
        };
        // The split pairs still own clones of the old QKV and z.
        // Resident sessions will be resolved from the new views.
        drop(resolved);
        if let (Some((qkv_alias, z_alias)), Some(qkv), Some(z)) = (
            alias,
            self.in_proj_qkv.affine_quantized_mut(),
            self.in_proj_z.affine_quantized_mut(),
        ) {
            *qkv = qkv_alias;
            *z = z_alias;
        }
        Ok(())
    }

    #[cfg(gpu_metal)]
    pub(crate) fn release_affine_cpu_data(&mut self, released: &mut Vec<(u64, usize)>) {
        self.in_proj_qkv.release_affine_cpu_data(released);
        self.in_proj_z.release_affine_cpu_data(released);
        self.in_proj_b.release_affine_cpu_data(released);
        self.in_proj_a.release_affine_cpu_data(released);
        self.out_proj.release_affine_cpu_data(released);
    }

    #[cfg(gpu_metal)]
    pub(crate) fn move_packed_to_metal_shared(
        &mut self,
        metal: &crate::MetalExecutor,
    ) -> Result<()> {
        self.in_proj_qkv.move_packed_to_metal_shared(metal)?;
        self.in_proj_z.move_packed_to_metal_shared(metal)?;
        self.in_proj_b.move_packed_to_metal_shared(metal)?;
        self.in_proj_a.move_packed_to_metal_shared(metal)?;
        self.out_proj.move_packed_to_metal_shared(metal)
    }

    /// Applies the layer on CPU without a persistent cache (tests only).
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes of `x`, the weights or `config` diverge.
    #[cfg(test)]
    pub(crate) fn forward(&self, config: LinearAttentionConfig, x: &Tensor) -> Result<Tensor> {
        self.forward_with_runtime(config, x, ForwardRuntime::cpu())
    }

    /// Applies the layer on `[seq, d_model]` with a throwaway cache (stateless prefill).
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes of `x`, the weights or `config` diverge.
    pub(crate) fn forward_with_runtime(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let mut cache = LinearAttentionCache::default();
        self.forward_inner(config, x, Some(&mut cache), runtime)
    }

    /// Advances the recurrence by ONE token on CPU with a cache (tests only).
    ///
    /// # Errors
    ///
    /// Returns an error if `x` is not `[1, d_model]` or if a shape diverges.
    #[cfg(test)]
    pub(crate) fn forward_cached(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        cache: &mut LinearAttentionCache,
    ) -> Result<Tensor> {
        let (seq, _) = x.as_matrix()?;
        if seq != 1 {
            return Err(InferError::Dimension(format!(
                "linear-attn cached expects a single token, got {:?}",
                x.shape()
            )));
        }
        self.forward_inner(config, x, Some(cache), ForwardRuntime::cpu())
    }

    /// Captures the CPU sub-steps without changing the production path.
    #[cfg(all(test, feature = "devtools"))]
    pub(crate) fn precision_capture_cached(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        cache: &mut LinearAttentionCache,
    ) -> Result<LinearAttentionPrecisionCapture> {
        config.validate()?;
        validate_weights(self, config)?;
        let (qkv, z, beta_input, gate_input) = self.input_projections(x, ForwardRuntime::cpu())?;
        let key_dim = config.key_dim()?;
        let value_dim = config.value_dim()?;
        let q_proj = slice_columns(&qkv, 0, key_dim)?;
        let k_proj = slice_columns(&qkv, key_dim, key_dim)?;
        let v_proj = slice_columns(&qkv, key_dim * 2, value_dim)?;

        let conv_out = silu(&depthwise_causal_conv(
            &qkv,
            &self.conv1d_weight,
            config,
            cache,
        )?);
        let q = rms_norm_heads_unit(
            &slice_columns(&conv_out, 0, key_dim)?,
            config.num_key_heads,
            config.key_head_dim,
            1.0e-6,
        )?
        .map(|value| value * key_scale(config.key_head_dim, true));
        let k = rms_norm_heads_unit(
            &slice_columns(&conv_out, key_dim, key_dim)?,
            config.num_key_heads,
            config.key_head_dim,
            1.0e-6,
        )?
        .map(|value| value * key_scale(config.key_head_dim, false));
        let v = slice_columns(&conv_out, key_dim * 2, value_dim)?;
        let beta = beta_input.map(sigmoid);
        let g = compute_decay(
            &gate_input,
            &self.a_log,
            &self.dt_bias,
            config.num_value_heads,
        )?;
        let attention = gated_delta(&q, &k, &v, &g, &beta, config, cache)?;
        let attention = rms_norm_heads(
            &attention,
            config.num_value_heads,
            config.value_head_dim,
            &self.norm_weight,
            config.rms_eps,
        )?
        .mul_elementwise(&silu(&z))?;
        let o_proj = self
            .out_proj
            .forward_with_runtime(&attention, ForwardRuntime::cpu())?;
        Ok(LinearAttentionPrecisionCapture {
            q_proj,
            k_proj,
            v_proj,
            attention,
            o_proj,
        })
    }

    /// Advances the recurrence by ONE token (decode path: conv + gated delta + gates).
    ///
    /// # Errors
    ///
    /// Returns an error if `x` is not `[1, d_model]` or if a shape diverges.
    pub(crate) fn forward_cached_with_runtime(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        cache: &mut LinearAttentionCache,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let (seq, _) = x.as_matrix()?;
        if seq != 1 {
            return Err(InferError::Dimension(format!(
                "linear-attn cached expects a single token, got {:?}",
                x.shape()
            )));
        }
        self.forward_inner(config, x, Some(cache), runtime)
    }

    /// Advances the recurrence by `seq` tokens with a cache (batched prefill path).
    ///
    /// On Metal, dispatches the GPU-resident batch (chunked form or sequential
    /// dk128 scan depending on the flags); otherwise falls back to sequential CPU.
    ///
    /// # Errors
    ///
    /// Returns an error if `x` is empty or if a shape diverges.
    pub(crate) fn forward_cached_batch_with_runtime(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        cache: &mut LinearAttentionCache,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        let (seq, _) = x.as_matrix()?;
        if seq == 0 {
            return Err(InferError::Dimension(
                "linear-attn cached batch empty".to_string(),
            ));
        }
        #[cfg(gpu_metal)]
        if runtime.metal_executor().is_some() && seq > 1 {
            return self.forward_cached_rows_with_runtime(config, x, cache, runtime);
        }
        self.forward_inner(config, x, Some(cache), runtime)
    }

    /// GPU-resident batch if possible, otherwise token-by-token replay of the batch.
    #[cfg(gpu_metal)]
    fn forward_cached_rows_with_runtime(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        cache: &mut LinearAttentionCache,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        if let Some(metal) = runtime.metal_executor() {
            ensure_conv_cache(config, cache)?;
            ensure_ssm_cache(config, cache)?;
            match metal.linear_attention_cached_batch_resident(
                x,
                &self.in_proj_qkv,
                &self.in_proj_z,
                &self.in_proj_b,
                &self.in_proj_a,
                &self.out_proj,
                &self.conv1d_weight,
                &self.a_log,
                &self.dt_bias,
                &self.norm_weight,
                cache.conv.as_slice(),
                cache.ssm.as_slice(),
                &mut cache.metal,
                crate::metal_backend::LinearAttentionStepSpec {
                    num_key_heads: config.num_key_heads,
                    num_value_heads: config.num_value_heads,
                    key_head_dim: config.key_head_dim,
                    value_head_dim: config.value_head_dim,
                    conv_kernel_dim: config.conv_kernel_dim,
                    rms_eps: config.rms_eps,
                    l2_qk_sigmoid_gate: false,
                },
            ) {
                Ok(output) => return Ok(output),
                Err(error) => {
                    if trace_linear_attn_enabled() {
                        eprintln!("linear-attn resident batch gpu fallback: {error}");
                    }
                }
            }
        }
        let (seq, _) = x.as_matrix()?;
        let mut data = Vec::new();
        let mut out_cols = None;
        for row in 0..seq {
            let input = Tensor::row(x.row_slice(row)?.to_vec())?;
            let output = self.forward_cached_with_runtime(config, &input, cache, runtime)?;
            let (_, cols) = output.as_matrix()?;
            match out_cols {
                Some(expected) if expected != cols => {
                    return Err(InferError::Dimension(format!(
                        "linear-attn batch out_dim={cols}, expected {expected}"
                    )));
                }
                Some(_) => {}
                None => {
                    out_cols = Some(cols);
                    data.reserve(seq * cols);
                }
            }
            data.extend_from_slice(output.as_row()?);
        }
        let cols = out_cols
            .ok_or_else(|| InferError::Dimension("linear-attn cached batch empty".to_string()))?;
        Tensor::from_vec(vec![seq, cols], data)
    }

    /// Full pipeline of one pass (see the equations in the module doc):
    /// projections → conv causale+SiLU → normalisations/gates → delta gated → sortie.
    fn forward_inner(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        cache: Option<&mut LinearAttentionCache>,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        config.validate()?;
        validate_weights(self, config)?;
        let (seq, _) = x.as_matrix()?;
        let mut local_cache;
        let cache = match cache {
            Some(cache) => cache,
            None => {
                local_cache = LinearAttentionCache::default();
                &mut local_cache
            }
        };

        #[cfg(gpu_metal)]
        if let Some(metal) = runtime.metal_executor() {
            if seq == 1 && linear_attn_resident_step_enabled() {
                let had_resident_state = cache.metal.is_some();
                match self.forward_resident_metal_step(config, x, cache, metal) {
                    Ok(output) => return Ok(output),
                    Err(error) if had_resident_state => return Err(error),
                    Err(error) => {
                        cache.metal = None;
                        if trace_linear_attn_enabled() {
                            eprintln!("linear-attn resident gpu fallback: {error}");
                        }
                    }
                }
            }
        }

        let (qkv, z, beta_input, gate_input) = self.input_projections(x, runtime)?;
        // Equation: [q̃‖k̃‖ṽ] = SiLU(CausalConv1D(W_qkv·x)); the conv mixes the
        // current token with the K−1 previous ones (cache.conv), SiLU adds the nonlinearity.
        let conv_out = depthwise_causal_conv(&qkv, &self.conv1d_weight, config, cache)?;
        let conv_out = silu(&conv_out);

        let key_dim = config.key_dim()?;
        let value_dim = config.value_dim()?;
        let q = slice_columns(&conv_out, 0, key_dim)?;
        let k = slice_columns(&conv_out, key_dim, key_dim)?;
        let v = slice_columns(&conv_out, key_dim * 2, value_dim)?;
        // Equations: q = RMSNormUnit(q̃)·d_k⁻¹ and k = RMSNormUnit(k̃)·d_k^(−1/2).
        // The asymmetry ("squared" on q) reproduces the upstream scaling: the
        // read product q·S·… thus carries the 1/√d_k of attention AND the contraction over d_k.
        let q = rms_norm_heads_unit(&q, config.num_key_heads, config.key_head_dim, 1.0e-6)?
            .map(|value| value * key_scale(config.key_head_dim, true));
        let k = rms_norm_heads_unit(&k, config.num_key_heads, config.key_head_dim, 1.0e-6)?
            .map(|value| value * key_scale(config.key_head_dim, false));
        // Equation: β_t = σ(W_b·x_t), the write gate of the delta rule.
        let beta = beta_input.map(sigmoid);
        // Equation: g_t = exp(−exp(A_log)·softplus(W_a·x_t + dt_bias)), decay ∈ (0,1).
        let g = compute_decay(
            &gate_input,
            &self.a_log,
            &self.dt_bias,
            config.num_value_heads,
        )?;
        // Core: S_t = g_t·S_{t−1} + β_t·(v_t − g_t·S_{t−1}·k_t)·k_tᵀ ; y_t = S_t·q_t.
        let y = gated_delta(&q, &k, &v, &g, &beta, config, cache)?;
        // Equation: y'_t = RMSNorm_head(y_t, norm_weight, rms_eps).
        let y = rms_norm_heads(
            &y,
            config.num_value_heads,
            config.value_head_dim,
            &self.norm_weight,
            config.rms_eps,
        )?;
        // Equation: out_t = W_out·(y'_t ⊙ SiLU(z_t)), z is the output gate.
        let gated = y.mul_elementwise(&silu(&z))?;
        self.out_proj.forward_with_runtime(&gated, runtime)
    }

    /// Flash-Next variant (`qwen4_exp`), CPU only, no cache: l2 normalization
    /// of the q/k heads `x/√(Σx²+ε)` (ε = 1e-6, q then multiplied by `d_k^(−1/2)`)
    /// instead of the RMS unit `x/√(Σx²+d·ε)` of the other families, and output
    /// gate `σ(z)` if `sigmoid_gate` (`output_gate_type = sigmoid`), `SiLU(z)` otherwise.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes of `x`, the weights or `config` diverge.
    pub(crate) fn forward_flash_next_cpu(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        sigmoid_gate: bool,
    ) -> Result<Tensor> {
        config.validate()?;
        validate_weights(self, config)?;
        let mut cache = LinearAttentionCache::default();
        let (qkv, z, beta_input, gate_input) = self.input_projections(x, ForwardRuntime::cpu())?;
        let conv_out = silu(&depthwise_causal_conv(
            &qkv,
            &self.conv1d_weight,
            config,
            &mut cache,
        )?);
        let key_dim = config.key_dim()?;
        let value_dim = config.value_dim()?;
        // Equations (transformers `l2norm`): q = q̃/√(Σq̃²+ε)·d_k^(−1/2), k = k̃/√(Σk̃²+ε).
        let q = l2_norm_heads(
            &slice_columns(&conv_out, 0, key_dim)?,
            config.num_key_heads,
            config.key_head_dim,
            1.0e-6,
        )?
        .map(|value| value * key_scale(config.key_head_dim, false));
        let k = l2_norm_heads(
            &slice_columns(&conv_out, key_dim, key_dim)?,
            config.num_key_heads,
            config.key_head_dim,
            1.0e-6,
        )?;
        let v = slice_columns(&conv_out, key_dim * 2, value_dim)?;
        let beta = beta_input.map(sigmoid);
        let g = compute_decay(
            &gate_input,
            &self.a_log,
            &self.dt_bias,
            config.num_value_heads,
        )?;
        let y = gated_delta(&q, &k, &v, &g, &beta, config, &mut cache)?;
        let y = rms_norm_heads(
            &y,
            config.num_value_heads,
            config.value_head_dim,
            &self.norm_weight,
            config.rms_eps,
        )?;
        // Equation: out_t = W_out·(y'_t ⊙ σ(z_t)), or SiLU(z_t) (`output_gate_type`).
        let gate = if sigmoid_gate {
            z.map(sigmoid)
        } else {
            silu(&z)
        };
        let gated = y.mul_elementwise(&gate)?;
        self.out_proj
            .forward_with_runtime(&gated, ForwardRuntime::cpu())
    }

    /// Computes the four biasless projections `(W_qkv·x, W_z·x, W_b·x, W_a·x)`.
    fn input_projections(
        &self,
        x: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        #[cfg(gpu_metal)]
        if let Some(metal) = runtime.metal_executor() {
            match metal.project_biasless(
                x,
                [
                    &self.in_proj_qkv,
                    &self.in_proj_z,
                    &self.in_proj_b,
                    &self.in_proj_a,
                ],
            ) {
                Ok([qkv, z, b, a]) => return Ok((qkv, z, b, a)),
                Err(error) => {
                    if trace_linear_attn_enabled() {
                        eprintln!("linear-attn project4 gpu fallback: {error}");
                    }
                }
            }
        }
        Ok((
            self.in_proj_qkv.forward_with_runtime(x, runtime)?,
            self.in_proj_z.forward_with_runtime(x, runtime)?,
            self.in_proj_b.forward_with_runtime(x, runtime)?,
            self.in_proj_a.forward_with_runtime(x, runtime)?,
        ))
    }

    /// Seq=1 step on the resident Metal kernel (conv/ssm states kept on GPU).
    #[cfg(gpu_metal)]
    fn forward_resident_metal_step(
        &self,
        config: LinearAttentionConfig,
        x: &Tensor,
        cache: &mut LinearAttentionCache,
        metal: &crate::MetalExecutor,
    ) -> Result<Tensor> {
        let (seq, _) = x.as_matrix()?;
        if seq != 1 {
            return Err(InferError::Dimension(format!(
                "linear-attn resident Metal expects seq=1, got {seq}"
            )));
        }
        ensure_conv_cache(config, cache)?;
        ensure_ssm_cache(config, cache)?;
        metal.linear_attention_cached_step_resident(
            x,
            &self.in_proj_qkv,
            &self.in_proj_z,
            &self.in_proj_b,
            &self.in_proj_a,
            &self.out_proj,
            &self.conv1d_weight,
            &self.a_log,
            &self.dt_bias,
            &self.norm_weight,
            cache.conv.as_slice(),
            cache.ssm.as_slice(),
            &mut cache.metal,
            crate::metal_backend::LinearAttentionStepSpec {
                num_key_heads: config.num_key_heads,
                num_value_heads: config.num_value_heads,
                key_head_dim: config.key_head_dim,
                value_head_dim: config.value_head_dim,
                conv_kernel_dim: config.conv_kernel_dim,
                rms_eps: config.rms_eps,
                l2_qk_sigmoid_gate: false,
            },
        )
    }

    /// Returns the weights of the resident linear-attn step (references shared with the
    /// per-op path), for chaining ONE layer of the full resident decode (1c).
    #[cfg(gpu_metal)]
    pub(crate) fn resident_weights(&self) -> crate::metal_backend::LinearAttnResidentWeights<'_> {
        crate::metal_backend::LinearAttnResidentWeights {
            in_proj_qkv: &self.in_proj_qkv,
            in_proj_z: &self.in_proj_z,
            in_proj_b: &self.in_proj_b,
            in_proj_a: &self.in_proj_a,
            out_proj: &self.out_proj,
            conv_weight: &self.conv1d_weight,
            a_log: self.a_log.data(),
            dt_bias: self.dt_bias.data(),
            norm_weight: self.norm_weight.data(),
        }
    }
}

#[cfg(gpu_metal)]
impl LinearAttentionCache {
    /// Returns the GPU-resident conv/ssm state if it was created (by the resident
    /// per-op path during prefill). The full resident decode (1c) reuses it
    /// directly (the prompt's recurrent state is already consumed there).
    pub(crate) fn metal_state(&self) -> Option<&crate::metal_backend::LinearAttentionMetalState> {
        self.metal.as_ref()
    }

    /// Restores the GPU-resident state from a snapshot (speculative rollback).
    ///
    /// # Errors
    ///
    /// Returns an error if copying the Metal buffers fails.
    pub(crate) fn restore_metal_state_snapshot(
        &mut self,
        metal: &crate::MetalExecutor,
        snapshot: Option<crate::metal_backend::LinearAttentionMetalState>,
    ) -> Result<()> {
        match (self.metal.as_ref(), snapshot) {
            (Some(current), Some(snapshot)) => metal.restore_linear_attn_state(current, &snapshot),
            (None, Some(snapshot)) => {
                self.metal = Some(snapshot);
                Ok(())
            }
            (_, None) => {
                self.metal = None;
                Ok(())
            }
        }
    }
}

impl LinearAttentionCache {
    /// Restores the CPU conv/ssm states from a snapshot (speculative rollback).
    pub(crate) fn restore_cpu_state_from(&mut self, snapshot: &Self) {
        self.conv = snapshot.conv.clone();
        self.conv_dim = snapshot.conv_dim;
        self.ssm = snapshot.ssm.clone();
        self.ssm_shape = snapshot.ssm_shape;
    }

    /// Estimates the CPU footprint of the recurrent snapshot.
    pub(crate) fn estimated_cpu_bytes(&self) -> usize {
        self.conv
            .len()
            .saturating_add(self.ssm.len())
            .saturating_mul(std::mem::size_of::<f32>())
    }
}

/// Checks the shape consistency of all the weights with `config`.
fn validate_weights(attn: &LinearAttention, config: LinearAttentionConfig) -> Result<()> {
    let conv_dim = config.conv_dim()?;
    let value_dim = config.value_dim()?;
    expect_linear_out(&attn.in_proj_qkv, conv_dim, "linear_attn.in_proj_qkv")?;
    expect_linear_out(&attn.in_proj_z, value_dim, "linear_attn.in_proj_z")?;
    expect_linear_out(
        &attn.in_proj_b,
        config.num_value_heads,
        "linear_attn.in_proj_b",
    )?;
    expect_linear_out(
        &attn.in_proj_a,
        config.num_value_heads,
        "linear_attn.in_proj_a",
    )?;
    expect_linear_out(&attn.out_proj, 0, "linear_attn.out_proj")?;
    match attn.a_log.shape() {
        [n] if *n == config.num_value_heads => {}
        shape => {
            return Err(InferError::Dimension(format!(
                "linear_attn.A_log expected [{}], got {shape:?}",
                config.num_value_heads
            )));
        }
    }
    match attn.dt_bias.shape() {
        [n] if *n == config.num_value_heads => {}
        shape => {
            return Err(InferError::Dimension(format!(
                "linear_attn.dt_bias expected [{}], got {shape:?}",
                config.num_value_heads
            )));
        }
    }
    match attn.norm_weight.shape() {
        [n] if *n == config.value_head_dim => {}
        [1, n] if *n == config.value_head_dim => {}
        shape => {
            return Err(InferError::Dimension(format!(
                "linear_attn.norm.weight expected [{}], got {shape:?}",
                config.value_head_dim
            )));
        }
    }
    let conv_weight = conv_weight_shape(&attn.conv1d_weight, conv_dim, config.conv_kernel_dim)?;
    if conv_weight != (conv_dim, config.conv_kernel_dim) {
        return Err(InferError::Dimension(
            "linear_attn.conv1d.weight inconsistent shape".to_string(),
        ));
    }
    if value_dim == 0 {
        return Err(InferError::Dimension(
            "linear-attn value_dim is zero".to_string(),
        ));
    }
    Ok(())
}

/// Checks that a linear weight has rank 2 and outputs `expected` (0 = free).
fn expect_linear_out(linear: &Linear, expected: usize, name: &str) -> Result<()> {
    let shape = linear.weight().shape();
    let [out, _] = shape else {
        return Err(InferError::Dimension(format!(
            "{name}.weight expected rank 2, got {shape:?}"
        )));
    };
    if expected != 0 && *out != expected {
        return Err(InferError::Dimension(format!(
            "{name}.weight outputs {out}, expected {expected}"
        )));
    }
    Ok(())
}

/// Applies the depthwise causal conv (one K filter per channel) with a sliding cache.
///
/// Equation term: `CausalConv1D(W_qkv·x)`. Each channel `c` produces
/// `Σ_{κ<K} w[c,κ]·in[t−(K−1)+κ, c]`, l'historique `K−1` venant de `cache.conv`
/// (zeros on the first call). The cache is then advanced to the last `K−1` tokens.
fn depthwise_causal_conv(
    qkv: &Tensor,
    weight: &Tensor,
    config: LinearAttentionConfig,
    cache: &mut LinearAttentionCache,
) -> Result<Tensor> {
    let (seq, conv_dim) = qkv.as_matrix()?;
    let expected_conv_dim = config.conv_dim()?;
    if conv_dim != expected_conv_dim {
        return Err(InferError::Dimension(format!(
            "linear qkv conv_dim got {conv_dim}, expected {expected_conv_dim}"
        )));
    }
    conv_weight_shape(weight, conv_dim, config.conv_kernel_dim)?;
    ensure_conv_cache(config, cache)?;
    let mut history = cache.conv.clone();
    let keep = config.conv_kernel_dim - 1;
    if history.len() != keep * expected_conv_dim {
        return Err(InferError::Dimension(format!(
            "linear-attn conv cache len {}, expected {}",
            history.len(),
            keep * expected_conv_dim
        )));
    }
    let mut conv_input = Vec::with_capacity((keep + seq) * conv_dim);
    conv_input.extend_from_slice(&history);
    conv_input.extend_from_slice(qkv.data());

    let mut out = vec![0.0_f32; seq * conv_dim];
    for pos in 0..seq {
        for channel in 0..conv_dim {
            let mut acc = 0.0_f32;
            for kernel_index in 0..config.conv_kernel_dim {
                let input_row = pos + kernel_index;
                let input = conv_input[input_row * conv_dim + channel];
                acc += input
                    * conv_weight_value(weight, channel, kernel_index, config.conv_kernel_dim)?;
            }
            out[pos * conv_dim + channel] = acc;
        }
    }
    let start = seq * conv_dim;
    let end = start + keep * conv_dim;
    history.clear();
    history.extend_from_slice(conv_input.get(start..end).ok_or_else(|| {
        InferError::Shape("new linear-attn conv state out of bounds".to_string())
    })?);
    cache.conv = history;
    cache.conv_dim = Some(conv_dim);
    Tensor::from_vec(vec![seq, conv_dim], out)
}

/// Initializes (zeros) or validates the conv history `[K−1, conv_dim]` of the cache.
fn ensure_conv_cache(
    config: LinearAttentionConfig,
    cache: &mut LinearAttentionCache,
) -> Result<()> {
    let conv_dim = config.conv_dim()?;
    let keep = config.conv_kernel_dim - 1;
    let state_len = keep
        .checked_mul(conv_dim)
        .ok_or_else(|| InferError::Shape("linear-attn conv cache too large".to_string()))?;
    match cache.conv_dim {
        Some(dim) if dim == conv_dim => {}
        Some(dim) => {
            return Err(InferError::Dimension(format!(
                "linear-attn conv cache dim {dim} incompatible with {conv_dim}"
            )));
        }
        None => {
            cache.conv = vec![0.0; state_len];
            cache.conv_dim = Some(conv_dim);
        }
    }
    if cache.conv.len() != state_len {
        return Err(InferError::Dimension(format!(
            "linear-attn conv cache len {}, expected {state_len}",
            cache.conv.len()
        )));
    }
    Ok(())
}

/// Unrolls the sequential Gated DeltaNet recurrence over `cache.ssm` (CPU reference).
///
/// Implements token by token `S_t = g_t·S_{t−1} + β_t·(v_t − g_t·S_{t−1}·k_t)·k_tᵀ`
/// then `y_t = S_t·q_t` (module doc), GQA included: value head `h` reads
/// q/k of key head `⌊h/repeat⌋`. Parallelized with rayon per value head (disjoint
/// states); the float order per head stays strictly sequential, so
/// the output is deterministic and invariant to the batch chunking.
///
/// # Errors
///
/// Returns an error if the q/k/v/g/β shapes or the SSM cache diverge from `config`.
fn gated_delta(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    config: LinearAttentionConfig,
    cache: &mut LinearAttentionCache,
) -> Result<Tensor> {
    let (seq, key_dim) = q.as_matrix()?;
    let (_, k_dim) = k.as_matrix()?;
    let (_, value_dim) = v.as_matrix()?;
    if key_dim != config.key_dim()? || k_dim != key_dim || value_dim != config.value_dim()? {
        return Err(InferError::Dimension(format!(
            "gated-delta shapes q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    let (g_rows, g_cols) = g.as_matrix()?;
    let (beta_rows, beta_cols) = beta.as_matrix()?;
    if g_rows != seq
        || beta_rows != seq
        || g_cols != config.num_value_heads
        || beta_cols != config.num_value_heads
    {
        return Err(InferError::Dimension(format!(
            "gated-delta gates g={:?}, beta={:?}, expected [{seq},{}]",
            g.shape(),
            beta.shape(),
            config.num_value_heads
        )));
    }

    ensure_ssm_cache(config, cache)?;

    let repeat = config.num_value_heads / config.num_key_heads;
    let mut out = vec![0.0_f32; seq * value_dim];
    for pos in 0..seq {
        let q_row = q.row_slice(pos)?;
        let k_row = k.row_slice(pos)?;
        let v_row = v.row_slice(pos)?;
        let g_row = g.row_slice(pos)?;
        let beta_row = beta.row_slice(pos)?;
        let state_head_len = config.value_head_dim * config.key_head_dim;
        let out_row = &mut out[pos * value_dim..(pos + 1) * value_dim];
        cache
            .ssm
            .par_chunks_mut(state_head_len)
            .zip(out_row.par_chunks_mut(config.value_head_dim))
            .enumerate()
            .for_each(|(value_head, (state_head, out_head))| {
                // GQA: q/k come from key head κ = ⌊h/repeat⌋, v/gates from h.
                let key_head = value_head / repeat;
                let q_head =
                    &q_row[key_head * config.key_head_dim..(key_head + 1) * config.key_head_dim];
                let k_head =
                    &k_row[key_head * config.key_head_dim..(key_head + 1) * config.key_head_dim];
                let v_head = &v_row
                    [value_head * config.value_head_dim..(value_head + 1) * config.value_head_dim];
                let decay = g_row[value_head];
                let beta_value = beta_row[value_head];

                // Each `value_col` handles ONE row of S (length d_k): the
                // the matrix recurrence decomposes row by row since k_t, q_t
                // and the gates are shared across rows.
                for value_col in 0..config.value_head_dim {
                    let row_start = value_col * config.key_head_dim;
                    let state_row = &mut state_head[row_start..row_start + config.key_head_dim];
                    let mut kv_mem = 0.0_f32;
                    // Term g_t·S_{t−1} (decay in place) and, at the same time,
                    // kv_mem = (g_t·S_{t−1}·k_t)[value_col]: reading
                    // the old association BEFORE the write (delta rule).
                    for (state_value, key_value) in state_row.iter_mut().zip(k_head.iter()) {
                        *state_value *= decay;
                        kv_mem += *state_value * *key_value;
                    }
                    // Term Δ = β_t·(v_t − g_t·S_{t−1}·k_t): prediction error
                    // dosed by the write gate.
                    let delta = (v_head[value_col] - kv_mem) * beta_value;
                    let mut y = 0.0_f32;
                    // Terms S_t = g_t·S_{t−1} + Δ·k_tᵀ (outer product, row
                    // by row) and y_t = S_t·q_t, fused in a single pass.
                    for ((state_value, key_value), query_value) in
                        state_row.iter_mut().zip(k_head.iter()).zip(q_head.iter())
                    {
                        *state_value += delta * *key_value;
                        y += *state_value * *query_value;
                    }
                    out_head[value_col] = y;
                }
            });
    }
    Tensor::from_vec(vec![seq, value_dim], out)
}

/// Initializes (S=0) or validates the SSM state `[H_v][d_v][d_k]` of the cache.
fn ensure_ssm_cache(config: LinearAttentionConfig, cache: &mut LinearAttentionCache) -> Result<()> {
    let state_len = config
        .num_value_heads
        .checked_mul(config.value_head_dim)
        .and_then(|len| len.checked_mul(config.key_head_dim))
        .ok_or_else(|| InferError::Shape("linear-attn ssm cache too large".to_string()))?;
    let expected_shape = (
        config.num_value_heads,
        config.value_head_dim,
        config.key_head_dim,
    );
    match cache.ssm_shape {
        Some(shape) if shape == expected_shape => {}
        Some(shape) => {
            return Err(InferError::Dimension(format!(
                "cache ssm linear-attn shape {shape:?} incompatible"
            )));
        }
        None => {
            cache.ssm = vec![0.0; state_len];
            cache.ssm_shape = Some(expected_shape);
        }
    }
    if cache.ssm.len() != state_len {
        return Err(InferError::Dimension(format!(
            "linear-attn ssm cache len {}, expected {state_len}",
            cache.ssm.len()
        )));
    }
    Ok(())
}

/// Normalizes each head by its l2 norm: `x/√(Σx²+ε)` (transformers `l2norm`).
fn l2_norm_heads(x: &Tensor, heads: usize, head_dim: usize, eps: f32) -> Result<Tensor> {
    let (seq, dim) = x.as_matrix()?;
    if heads == 0 || head_dim == 0 || dim != heads * head_dim {
        return Err(InferError::Dimension(format!(
            "l2 norm heads invalide: x={:?}, heads={heads}, head_dim={head_dim}",
            x.shape()
        )));
    }
    let mut out = x.data().to_vec();
    for row in out.chunks_exact_mut(head_dim).take(seq * heads) {
        let inv = 1.0 / (row.iter().map(|value| value * value).sum::<f32>() + eps).sqrt();
        row.iter_mut().for_each(|value| *value *= inv);
    }
    Tensor::from_vec(vec![seq, dim], out)
}

/// Normalizes each head to unit RMS (no learned weight): `x/√(E[x²]+ε)`.
///
/// Equation term: `RMSNormUnit_head` applied to q̃ and k̃ (fixed ε 1e-6, modeled
/// on the upstream reference, independent of the output `rms_eps`).
fn rms_norm_heads_unit(x: &Tensor, heads: usize, head_dim: usize, eps: f32) -> Result<Tensor> {
    let (seq, dim) = x.as_matrix()?;
    if heads == 0 || head_dim == 0 || dim != heads * head_dim {
        return Err(InferError::Dimension(format!(
            "RMSNorm unit heads invalide: x={:?}, heads={heads}, head_dim={head_dim}",
            x.shape()
        )));
    }
    let mut out = x.data().to_vec();
    for pos in 0..seq {
        let row_start = pos * dim;
        for head in 0..heads {
            let head_start = row_start + head * head_dim;
            let xs = &x.data()[head_start..head_start + head_dim];
            let mean_square = xs.iter().map(|value| value * value).sum::<f32>() / head_dim as f32;
            let inv_rms = 1.0 / (mean_square + eps).sqrt();
            for col in 0..head_dim {
                out[head_start + col] = xs[col] * inv_rms;
            }
        }
    }
    Tensor::from_vec(vec![seq, dim], out)
}

/// Normalizes each head by RMS then applies the learned per-column weight.
///
/// Equation term: `y'_t = RMSNorm_head(y_t, norm_weight, rms_eps)`. The same
/// weight vector (`[d_v]`) is shared by all the value heads.
fn rms_norm_heads(
    x: &Tensor,
    heads: usize,
    head_dim: usize,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (seq, dim) = x.as_matrix()?;
    if heads == 0 || head_dim == 0 || dim != heads * head_dim {
        return Err(InferError::Dimension(format!(
            "RMSNorm heads invalide: x={:?}, heads={heads}, head_dim={head_dim}",
            x.shape()
        )));
    }
    let weight_data = match weight.shape() {
        [n] if *n == head_dim => weight.data(),
        [1, n] if *n == head_dim => weight.data(),
        _ => {
            return Err(InferError::Dimension(format!(
                "RMSNorm head weight expected [{head_dim}] or [1,{head_dim}], got {:?}",
                weight.shape()
            )));
        }
    };
    let mut out = x.data().to_vec();
    for pos in 0..seq {
        let row_start = pos * dim;
        for head in 0..heads {
            let head_start = row_start + head * head_dim;
            let xs = &x.data()[head_start..head_start + head_dim];
            let mean_square = xs.iter().map(|value| value * value).sum::<f32>() / head_dim as f32;
            let inv_rms = 1.0 / (mean_square + eps).sqrt();
            for col in 0..head_dim {
                out[head_start + col] = xs[col] * inv_rms * weight_data[col];
            }
        }
    }
    Tensor::from_vec(vec![seq, dim], out)
}

/// Extracts `len` contiguous columns from `start` (q̃‖k̃‖ṽ split).
fn slice_columns(x: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    let (rows, cols) = x.as_matrix()?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| InferError::Shape("column slice too wide".to_string()))?;
    if end > cols {
        return Err(InferError::Dimension(format!(
            "column slice [{start},{end}) out of bounds for {:?}",
            x.shape()
        )));
    }
    let mut out = Vec::with_capacity(rows * len);
    for row in 0..rows {
        let row_start = row * cols;
        out.extend_from_slice(&x.data()[row_start + start..row_start + end]);
    }
    Tensor::from_vec(vec![rows, len], out)
}

/// Computes the decay `g_t = exp(−exp(A_log)·softplus(a_t + dt_bias))` per head.
///
/// SSM parametrization (Mamba-like): `dt = softplus(·) > 0` is the learned
/// time step, `exp(A_log) > 0` the forgetting amplitude; the product guarantees `g_t ∈ (0,1)`.
fn compute_decay(
    a: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    num_value_heads: usize,
) -> Result<Tensor> {
    let (seq, cols) = a.as_matrix()?;
    if cols != num_value_heads {
        return Err(InferError::Dimension(format!(
            "linear_attn.in_proj_a outputs {cols}, expected {num_value_heads}"
        )));
    }
    let a_log_data = vector_data(a_log, num_value_heads, "A_log")?;
    let dt_bias_data = vector_data(dt_bias, num_value_heads, "dt_bias")?;
    let mut out = vec![0.0_f32; seq * num_value_heads];
    for pos in 0..seq {
        let row = a.row_slice(pos)?;
        for head in 0..num_value_heads {
            let dt = softplus(row[head] + dt_bias_data[head]);
            out[pos * num_value_heads + head] = (-(a_log_data[head].exp()) * dt).exp();
        }
    }
    Tensor::from_vec(vec![seq, num_value_heads], out)
}

/// Returns the data of a `[len]` (or `[1, len]`) vector after a shape check.
fn vector_data<'a>(tensor: &'a Tensor, len: usize, name: &str) -> Result<&'a [f32]> {
    match tensor.shape() {
        [n] if *n == len => Ok(tensor.data()),
        [1, n] if *n == len => Ok(tensor.data()),
        shape => Err(InferError::Dimension(format!(
            "linear_attn.{name} expected [{len}], got {shape:?}"
        ))),
    }
}

/// Validates the conv1d kernel `[conv_dim, K, 1]` or `[conv_dim, 1, K]` (both
/// safetensors layouts are in use) and returns `(channels, K)`.
fn conv_weight_shape(weight: &Tensor, conv_dim: usize, kernel: usize) -> Result<(usize, usize)> {
    match weight.shape() {
        [channels, k, one] if *channels == conv_dim && *k == kernel && *one == 1 => {
            Ok((*channels, *k))
        }
        [channels, one, k] if *channels == conv_dim && *one == 1 && *k == kernel => {
            Ok((*channels, *k))
        }
        shape => Err(InferError::Dimension(format!(
            "linear-attn conv1d expected [{conv_dim},{kernel},1] or [{conv_dim},1,{kernel}], got {shape:?}"
        ))),
    }
}

/// Reads `w[channel, kernel_index]` of the conv1d kernel, whatever its layout.
fn conv_weight_value(
    weight: &Tensor,
    channel: usize,
    kernel_index: usize,
    kernel: usize,
) -> Result<f32> {
    match weight.shape() {
        [_, _, one] if *one == 1 => {
            let index = channel
                .checked_mul(kernel)
                .and_then(|base| base.checked_add(kernel_index))
                .ok_or_else(|| InferError::Shape("conv1d index too large".to_string()))?;
            Ok(weight.data()[index])
        }
        [_, one, _] if *one == 1 => {
            let index = channel
                .checked_mul(kernel)
                .and_then(|base| base.checked_add(kernel_index))
                .ok_or_else(|| InferError::Shape("conv1d index too large".to_string()))?;
            Ok(weight.data()[index])
        }
        shape => Err(InferError::Dimension(format!(
            "conv1d linear-attn shape invalide: {shape:?}"
        ))),
    }
}

/// Returns the post-norm scale: `d_k^(−1/2)` for k, `d_k⁻¹` ("squared") for q.
fn key_scale(head_dim: usize, squared: bool) -> f32 {
    let inv = (head_dim as f32).powf(-0.5);
    if squared {
        inv * inv
    } else {
        inv
    }
}

/// Computes `σ(x) = 1/(1+e⁻ˣ)` (write gate β).
fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// Computes `softplus(x) = ln(1+eˣ)`, linearized beyond 20 (avoids overflow).
fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        (1.0 + value.exp()).ln()
    }
}

/// Tells whether the resident Metal step (states kept on GPU) is enabled (default yes).
#[cfg(gpu_metal)]
pub(crate) fn linear_attn_resident_step_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        // Default **ON** (phase 1a full-rust: +43 % decode measured, bit-identical
        // greedy output). Kill-switch: `SARAGOSSA_RUST_LINEAR_ATTN_RESIDENT=0`
        // (or `false`/`off`) to go back to the per-op path (e.g. regression /
        // diagnostics). Any other value, or an unset variable, means resident.
        env_flag("SARAGOSSA_RUST_LINEAR_ATTN_RESIDENT", true)
    })
}

/// Multiplies two `usize` with overflow detection (shape error otherwise).
fn checked_mul(left: usize, right: usize, label: &str) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| InferError::Shape(format!("{label} too large")))
}

// NOTE: pub(crate) to share the naive GDN oracle with `metal_backend/tests.rs`
// (direct test of the chunked-GQA kernel); code compiled only under cfg(test).
#[cfg(test)]
pub(crate) mod tests;
