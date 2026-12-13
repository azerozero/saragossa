//! GPU loading of the Flash-Next weights from a q4e8 checkpoint.
//!
//! Affine triplets are read raw (no dequantization) and copied into Metal
//! buffers. One layer at a time: its temporary CPU copies are freed before the
//! next. Small dense tensors (router, injections, DeltaNet `a`/`b`
//! projections, norms) stay alive on the CPU: the executor cache indexes these
//! buffers by address, and an address recycled by another layer would
//! otherwise return a stale buffer.

use metal::{Buffer, MTLResourceOptions};

mod int8;

use super::attention::{IndexerWeights, QsaLayerWeights};
use super::hc::HcWeights;
use super::ple::PleWeights;
use crate::metal_backend::{
    LinearAttnResidentWeights, MetalExecutor, MetalLinearAttnResidentDenseWeights,
    MetalLinearWeightBuffers, MetalMoeSharedWeights,
};
use crate::qwen_loader::qwen4_exp::{Qwen4ExpCheckpoint, Qwen4ExpLayerKind};
use crate::{GatedMlp, InferError, Linear, LinearWeight, MemoryGuard, Result, Tensor};

/// Sequence mixer of a layer.
pub(crate) enum MixerWeights {
    Linear(Box<MetalLinearAttnResidentDenseWeights>),
    Full(Box<QsaLayerWeights>),
}

/// GPU weights of a trunk layer.
pub(crate) struct LayerWeights {
    pub(crate) attn_hc: HcWeights,
    pub(crate) mlp_hc: HcWeights,
    pub(crate) mixer: MixerWeights,
    pub(crate) moe: MetalMoeSharedWeights,
}

/// GPU weights of the MTP head: per-stream fc input, one QSA + MoE layer with
/// hyper-connections (same loader as the trunk, prefix `mtp.layers.0.`) and a
/// head mixer toward the shared lm_head.
pub(crate) struct MtpWeights {
    pub(crate) fc_embedding: MetalLinearWeightBuffers,
    pub(crate) fc_hidden: MetalLinearWeightBuffers,
    /// **Raw** gains `w`: the grouped norm applies `1 + w` (kernels.rs).
    pub(crate) norm_embedding: Buffer,
    pub(crate) norm_hidden: Buffer,
    pub(crate) layer: LayerWeights,
    pub(crate) mixer: HcWeights,
}

/// GPU trunk weights, optional MTP head, and CPU sources kept alive.
pub(crate) struct FlashNextWeights {
    pub(crate) layers: Vec<LayerWeights>,
    /// Present if the checkpoint declares an MTP layer (validated sidecar).
    pub(crate) mtp: Option<MtpWeights>,
    pub(crate) mixer: HcWeights,
    pub(crate) lm_head: MetalLinearWeightBuffers,
    pub(crate) ple: PleWeights,
    /// Sources of the buffers cached by address (see the header).
    keepalive: Vec<Linear>,
    keepalive_tensors: Vec<Tensor>,
    keepalive_vectors: Vec<Vec<f32>>,
}

fn f32_buffer(executor: &MetalExecutor, data: &[f32]) -> Buffer {
    executor.device().new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn quantized(ckpt: &Qwen4ExpCheckpoint, base: &str, stack: Option<usize>) -> Result<Linear> {
    Linear::from_weight(
        LinearWeight::AffineQuantized(ckpt.quantized(base, stack)?),
        None,
    )
}

fn dense(ckpt: &Qwen4ExpCheckpoint, name: &str, rows: usize, cols: usize) -> Result<Linear> {
    Linear::new(
        Tensor::from_vec(vec![rows, cols], ckpt.floats(name)?)?,
        None,
    )
}

fn one_plus(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(|w| 1.0 + w).collect()
}

/// Loading step and its memory budget.
#[derive(Clone, Debug)]
pub(crate) struct LoadStage {
    /// Bytes still allocated after the step (GPU, and CPU sources kept).
    pub(crate) resident: u64,
    /// Bytes alive only during the step.
    pub(crate) transient: u64,
}

impl LoadStage {
    /// Budget of a step read from the checkpoint under `prefix`.
    ///
    /// During the step these coexist:
    /// - the CPU copies of the affine triplets (packed, scales and biases
    ///   widened to f32, i.e. 2x their bf16 bytes), experts included;
    /// - the expert stacking buffer, bounded by the same amount;
    /// - the GPU buffers (packed, bf16 scales and biases) and the floats
    ///   copied and converted to f32, whose CPU sources stay alive.
    fn from_checkpoint(ckpt: &Qwen4ExpCheckpoint, prefix: &str) -> Self {
        let (packed, affine_meta, floats) = ckpt.resident_bytes_by_kind(prefix);
        let cpu_affine = packed + 2 * affine_meta;
        let (moe, dense) = ckpt.prefill_int8_bytes(prefix);
        let (removed, replacement, expanded) = ckpt.dense_replacement_bytes(prefix);
        let extra = if crate::runtime_flags::qwen4_int8::mode().replaces_dense() {
            replacement
        } else {
            moe.saturating_add(dense)
        };
        Self {
            // GPU (packed + bf16 meta + f32 floats) + CPU sources in f32.
            resident: (packed + affine_meta + 2 * floats + 2 * floats)
                .saturating_sub(removed + expanded)
                .saturating_add(extra),
            transient: (2 * cpu_affine).saturating_add(extra.saturating_mul(2)),
        }
    }

    /// Rejects the step if its peak (resident + transient) would exceed the cap.
    ///
    /// # Errors
    ///
    /// Returns [`InferError::MemoryGuard`] if the cap would be exceeded.
    pub(crate) fn check(&self, guard: Option<&MemoryGuard>) -> Result<()> {
        match guard {
            Some(guard) => guard
                .check_allocation(self.resident + self.transient)
                .map_err(InferError::MemoryGuard),
            None => Ok(()),
        }
    }
}

/// Loading steps, in the order of [`FlashNextWeights::load`]: final mixer,
/// lm_head, PLE, one step per layer, then the MTP head (`mtp.`) if the
/// checkpoint declares one.
pub(crate) fn load_plan(ckpt: &Qwen4ExpCheckpoint) -> Vec<LoadStage> {
    let c = &ckpt.config;
    let mut stages = vec![
        LoadStage::from_checkpoint(ckpt, &Qwen4ExpCheckpoint::trunk("hyper_connection_mixer.")),
        LoadStage::from_checkpoint(ckpt, &format!("{}.", Qwen4ExpCheckpoint::lm_head())),
        LoadStage::from_checkpoint(
            ckpt,
            &format!("{}ple.", Qwen4ExpCheckpoint::layer_prefix(c.ple_layer)),
        ),
    ];
    for index in 0..c.layer_kinds.len() {
        stages.push(LoadStage::from_checkpoint(
            ckpt,
            &Qwen4ExpCheckpoint::layer_prefix(index),
        ));
    }
    if c.mtp_layers == 1 {
        stages.push(LoadStage::from_checkpoint(ckpt, "mtp."));
    }
    stages
}

impl FlashNextWeights {
    /// Loads the trunk onto the GPU, layer by layer, under the memory guard.
    ///
    /// # Errors
    ///
    /// Returns a read, shape or Metal upload error, or
    /// [`InferError::MemoryGuard`] if a layer would exceed the cap.
    pub(crate) fn load(
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        guard: Option<&MemoryGuard>,
    ) -> Result<Self> {
        if crate::runtime_flags::qwen4_int8::mode().sink() {
            crate::runtime_flags::qwen4_int8::sink_settings()?;
        }
        let c = &ckpt.config;
        super::session::validate_resident_config(c)?;
        let replacement_start = if crate::runtime_flags::qwen4_int8::mode().replaces_dense() {
            Some(executor.qwen4_int8_replacement_bytes()?)
        } else {
            None
        };
        let plan = load_plan(ckpt);
        let mut stages = plan.iter();
        let next = |stages: &mut std::slice::Iter<'_, LoadStage>| -> Result<()> {
            stages
                .next()
                .ok_or_else(|| InferError::Config("incomplete loading plan".to_string()))?
                .check(guard)
        };
        next(&mut stages)?;
        let mixer = Self::hc(
            executor,
            ckpt,
            &Qwen4ExpCheckpoint::trunk("hyper_connection_mixer."),
            false,
        )?;
        next(&mut stages)?;
        let lm_head = executor.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(ckpt.quantized(Qwen4ExpCheckpoint::lm_head(), None)?),
            "flash_next_lm_head",
        )?;
        next(&mut stages)?;
        let ple = Self::ple(executor, ckpt)?;
        let mut weights = Self {
            layers: Vec::with_capacity(c.layer_kinds.len()),
            mtp: None,
            mixer,
            lm_head,
            ple,
            keepalive: Vec::new(),
            keepalive_tensors: Vec::new(),
            keepalive_vectors: Vec::new(),
        };
        for (index, kind) in c.layer_kinds.iter().enumerate() {
            next(&mut stages)?;
            let layer = weights.layer(
                executor,
                ckpt,
                &Qwen4ExpCheckpoint::layer_prefix(index),
                *kind,
            )?;
            weights.layers.push(layer);
        }
        if c.mtp_layers == 1 {
            next(&mut stages)?;
            let resolve = |base: &str| -> Result<MetalLinearWeightBuffers> {
                executor.resolve_linear_weight_buffers(
                    &LinearWeight::AffineQuantized(ckpt.quantized(base, None)?),
                    "flash_next_mtp",
                )
            };
            let layer = weights.layer(executor, ckpt, "mtp.layers.0.", Qwen4ExpLayerKind::Full)?;
            weights.mtp = Some(MtpWeights {
                fc_embedding: resolve("mtp.fc_embedding")?,
                fc_hidden: resolve("mtp.fc_hidden")?,
                norm_embedding: f32_buffer(
                    executor,
                    &ckpt.floats("mtp.pre_fc_norm_embedding.weight")?,
                ),
                norm_hidden: f32_buffer(executor, &ckpt.floats("mtp.pre_fc_norm_hidden.weight")?),
                layer,
                mixer: Self::hc(executor, ckpt, "mtp.hyper_connection_mixer.", false)?,
            });
        }
        if stages.next().is_some() {
            return Err(InferError::Config("loading plan not exhausted".to_string()));
        }
        if crate::runtime_flags::qwen4_int8::mode()
            != crate::runtime_flags::qwen4_int8::PrefillInt8::Off
        {
            let (moe, dense) = executor.qwen4_int8_extra_bytes()?;
            eprintln!("PREFILL_INT8_MEMORY,moe,{moe}");
            eprintln!("PREFILL_INT8_MEMORY,dense,{dense}");
            if let Some((old_removed, old_added)) = replacement_start {
                let (total_removed, total_added) = executor.qwen4_int8_replacement_bytes()?;
                let (removed, added) = (total_removed - old_removed, total_added - old_added);
                let (expected_removed, expected_added, _) =
                    ckpt.dense_replacement_bytes("language_model.model.layers.");
                // A missing/fused-only load site must fail closed instead of
                // reporting dense-replace while retaining its u8 storage.
                if (removed as u64, added as u64) != (expected_removed, expected_added) {
                    return Err(InferError::Config(format!(
                        "incomplete dense-replace: dropped/added={removed}/{added}, expected={expected_removed}/{expected_added}"
                    )));
                }
                eprintln!("DENSE_REPLACE_MEMORY,u8_payload_dropped,{removed}");
                eprintln!("DENSE_REPLACE_MEMORY,int8_payload_added,{added}");
                eprintln!(
                    "DENSE_REPLACE_MEMORY,payload_saved,{}",
                    removed.saturating_sub(added)
                );
            }
        }
        Ok(weights)
    }

    fn hc(
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        prefix: &str,
        inject: bool,
    ) -> Result<HcWeights> {
        let c = &ckpt.config;
        let resolve = |base: String| -> Result<MetalLinearWeightBuffers> {
            Self::resolve_dense(executor, ckpt, &base, "flash_next_hc")
        };
        let inject = if inject {
            // Dedicated buffer (bf16 → f32), read by the dedicated injection kernel.
            let data = ckpt.floats(&format!("{prefix}block_inject_weight.weight"))?;
            if data.len() != c.hc_count * c.hc_width() {
                return Err(InferError::Shape(format!(
                    "{prefix}block_inject_weight: {} values",
                    data.len()
                )));
            }
            Some(f32_buffer(executor, &data))
        } else {
            None
        };
        Ok(HcWeights {
            norm: f32_buffer(executor, &ckpt.floats(&format!("{prefix}hc_norm.weight"))?),
            down: resolve(format!("{prefix}input_mix_weight_down"))?,
            up: resolve(format!("{prefix}input_mix_weight_up"))?,
            inject,
        })
    }

    fn ple(executor: &MetalExecutor, ckpt: &Qwen4ExpCheckpoint) -> Result<PleWeights> {
        let c = &ckpt.config;
        let e = format!("{}ple.", Qwen4ExpCheckpoint::layer_prefix(c.ple_layer));
        let resolve = |base: String| -> Result<MetalLinearWeightBuffers> {
            executor.resolve_linear_weight_buffers(
                &LinearWeight::AffineQuantized(ckpt.quantized(&base, None)?),
                "flash_next_ple",
            )
        };
        let floats = |name: &str| -> Result<Buffer> {
            Ok(f32_buffer(executor, &ckpt.floats(&format!("{e}{name}"))?))
        };
        Ok(PleWeights {
            key_proj: resolve(format!("{e}key_proj"))?,
            value_proj: resolve(format!("{e}value_proj"))?,
            norm_key: floats("norm_key.weight")?,
            norm_query: floats("norm_query.weight")?,
            norm_conv: floats("norm_conv.weight")?,
            conv: floats("conv1d.weight")?,
            lut: (!ckpt.has_affine_ngrams()).then(|| f32_buffer(executor, &ckpt.ngram_lut())),
            kernel: c.ple_conv_kernel,
            dilation: c.ngram_size,
            ple_dim: c.ple_dim,
        })
    }

    fn layer(
        &mut self,
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        prefix: &str,
        kind: Qwen4ExpLayerKind,
    ) -> Result<LayerWeights> {
        let c = &ckpt.config;
        let attn_hc = Self::hc(
            executor,
            ckpt,
            &format!("{prefix}attn_hyper_connection."),
            true,
        )?;
        let mlp_hc = Self::hc(
            executor,
            ckpt,
            &format!("{prefix}mlp_hyper_connection."),
            true,
        )?;
        let mixer = match kind {
            Qwen4ExpLayerKind::Linear => {
                MixerWeights::Linear(Box::new(self.deltanet(executor, ckpt, prefix)?))
            }
            Qwen4ExpLayerKind::Full => {
                let a = format!("{prefix}self_attn.");
                let resolve = |name: &str| -> Result<MetalLinearWeightBuffers> {
                    Self::resolve_dense(executor, ckpt, &format!("{a}{name}"), "flash_next_attn")
                };
                MixerWeights::Full(Box::new(QsaLayerWeights {
                    q_proj: resolve("q_proj")?,
                    k_proj: resolve("k_proj")?,
                    v_proj: resolve("v_proj")?,
                    o_proj: resolve("o_proj")?,
                    q_norm: f32_buffer(
                        executor,
                        &one_plus(ckpt.floats(&format!("{a}q_norm.weight"))?),
                    ),
                    k_norm: f32_buffer(
                        executor,
                        &one_plus(ckpt.floats(&format!("{a}k_norm.weight"))?),
                    ),
                    // Same frequencies as the CPU reference (`inv_freq` in f32).
                    freqs: f32_buffer(
                        executor,
                        &crate::rope::inv_freq(c.rotary_dim, c.rope_theta as f32),
                    ),
                    indexer: Some(IndexerWeights {
                        qk_proj: resolve("indexer.index_qk_proj")?,
                        q_norm: f32_buffer(
                            executor,
                            &one_plus(ckpt.floats(&format!("{a}indexer.q_layernorm.weight"))?),
                        ),
                        k_norm: f32_buffer(
                            executor,
                            &one_plus(ckpt.floats(&format!("{a}indexer.k_layernorm.weight"))?),
                        ),
                    }),
                }))
            }
        };
        let m = format!("{prefix}mlp.");
        let experts: Vec<GatedMlp> = (0..c.experts)
            .map(|e| {
                Ok(GatedMlp::new(
                    quantized(ckpt, &format!("{m}switch_mlp.gate_proj"), Some(e))?,
                    quantized(ckpt, &format!("{m}switch_mlp.up_proj"), Some(e))?,
                    quantized(ckpt, &format!("{m}switch_mlp.down_proj"), Some(e))?,
                ))
            })
            .collect::<Result<_>>()?;
        let moe = if crate::runtime_flags::qwen4_int8::mode().replaces_dense()
            && prefix.starts_with("language_model.model.layers.")
        {
            self.moe_replaced(executor, ckpt, &m, &experts)?
        } else {
            let shared = GatedMlp::new(
                quantized(ckpt, &format!("{m}shared_expert.gate_proj"), None)?,
                quantized(ckpt, &format!("{m}shared_expert.up_proj"), None)?,
                quantized(ckpt, &format!("{m}shared_expert.down_proj"), None)?,
            );
            let router = dense(ckpt, &format!("{m}gate.weight"), c.experts, c.hidden)?;
            let shared_gate = dense(ckpt, &format!("{m}shared_expert_gate.weight"), 1, c.hidden)?;
            let moe =
                executor.resolve_moe_shared_weights(&router, &experts, &shared, &shared_gate)?;
            self.keepalive.extend([router, shared_gate]);
            moe
        };
        let layer = LayerWeights {
            attn_hc,
            mlp_hc,
            mixer,
            moe,
        };
        if prefix.starts_with("language_model.model.layers.") {
            Self::prepare_int8(executor, ckpt, prefix, &layer)?;
        }
        Ok(layer)
    }

    fn deltanet(
        &mut self,
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        prefix: &str,
    ) -> Result<MetalLinearAttnResidentDenseWeights> {
        if crate::runtime_flags::qwen4_int8::mode().replaces_dense()
            && prefix.starts_with("language_model.model.layers.")
        {
            return Self::deltanet_replaced(executor, ckpt, prefix);
        }
        let c = &ckpt.config;
        let l = format!("{prefix}linear_attn.");
        let conv_dim =
            2 * c.linear_key_heads * c.linear_key_dim + c.linear_value_heads * c.linear_value_dim;
        let in_qkv = quantized(ckpt, &format!("{l}in_proj_qkv"), None)?;
        let in_z = quantized(ckpt, &format!("{l}in_proj_z"), None)?;
        let in_b = dense(
            ckpt,
            &format!("{l}in_proj_b.weight"),
            c.linear_value_heads,
            c.hidden,
        )?;
        let in_a = dense(
            ckpt,
            &format!("{l}in_proj_a.weight"),
            c.linear_value_heads,
            c.hidden,
        )?;
        let out = quantized(ckpt, &format!("{l}out_proj"), None)?;
        let conv = Tensor::from_vec(
            vec![conv_dim, 1, c.conv_kernel],
            ckpt.floats(&format!("{l}conv1d.weight"))?,
        )?;
        let a_log = ckpt.floats(&format!("{l}A_log"))?;
        let dt_bias = ckpt.floats(&format!("{l}dt_bias"))?;
        // Direct gain `w` (Qwen4ExpTextRMSNormGated), without adding 1.
        let norm = ckpt.floats(&format!("{l}norm.weight"))?;
        let resolved =
            executor.resolve_linear_attn_resident_dense_weights(LinearAttnResidentWeights {
                in_proj_qkv: &in_qkv,
                in_proj_z: &in_z,
                in_proj_b: &in_b,
                in_proj_a: &in_a,
                out_proj: &out,
                conv_weight: &conv,
                a_log: &a_log,
                dt_bias: &dt_bias,
                norm_weight: &norm,
            })?;
        self.keepalive.extend([in_b, in_a]);
        self.keepalive_tensors.push(conv);
        self.keepalive_vectors.extend([a_log, dt_bias, norm]);
        Ok(resolved)
    }
}
