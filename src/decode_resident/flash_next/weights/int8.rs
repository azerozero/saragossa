//! Optional prefill copies and owning replacements for the trunk dense scope.
use super::*;
use crate::metal_backend::MetalLinearAttnResidentPairWeights;
use crate::runtime_flags::qwen4_int8::{mode, PrefillInt8};
use crate::AffineQuantizedTensor;

impl PrefillInt8 {
    /// DeltaNet's full and z/b/a aliases cannot mix activation formats in one
    /// GEMM. Keep all four input projections until a split dispatch is added.
    pub(crate) fn keeps_dense_projection(self, projection: &str) -> bool {
        self.keep_sensitive()
            && matches!(
                projection,
                "mlp.shared_expert_gate"
                    | "linear_attn.in_proj_qkv"
                    | "linear_attn.in_proj_z"
                    | "linear_attn.in_proj_a"
                    | "linear_attn.in_proj_b"
                    | "attn_hyper_connection.input_mix_weight_up"
                    | "attn_hyper_connection.input_mix_weight_down"
                    | "mlp_hyper_connection.input_mix_weight_up"
                    | "mlp_hyper_connection.input_mix_weight_down"
                    | "self_attn.indexer.index_qk_proj"
            )
    }
}

impl MetalExecutor {
    /// Scope every alias together, before allocating a converted weight copy.
    pub(crate) fn prepare_qwen4_int8_dense_projection(
        &self,
        projection: &str,
        sources: &[AffineQuantizedTensor],
        aliases: &[(&MetalLinearWeightBuffers, usize)],
    ) -> Result<()> {
        if mode().keeps_dense_projection(projection) {
            return Ok(());
        }
        self.prepare_qwen4_int8_dense(sources, aliases)?;
        if mode().sink() {
            self.register_qwen4_sink_dense(projection, aliases)?;
        }
        Ok(())
    }
}

fn dense_copy(
    executor: &MetalExecutor,
    ckpt: &Qwen4ExpCheckpoint,
    base: &str,
    target: &MetalLinearWeightBuffers,
) -> Result<()> {
    let projection = base
        .strip_prefix("language_model.model.layers.")
        .and_then(|tail| tail.split_once('.').map(|(_, p)| p))
        .ok_or_else(|| InferError::Config("int8 dense copy requires a trunk projection".into()))?;
    if mode().keeps_dense_projection(projection) {
        return Ok(());
    }
    if let Some(source) = ckpt.prefill_int8_dense_source(base)? {
        #[cfg(test)]
        let rows = source.shape()[0];
        executor.prepare_qwen4_int8_dense_projection(projection, &[source], &[(target, 0)])?;
        #[cfg(test)]
        crate::metal_backend::na_int8_prefill::wiring::register_dense(
            &[(base, rows)],
            &[(target, 0)],
        )?;
    }
    Ok(())
}

fn pair_aliases<'a>(
    pair: &'a MetalLinearAttnResidentPairWeights,
    first: usize,
    second: usize,
    aliases: &mut Vec<(&'a MetalLinearWeightBuffers, usize)>,
) {
    match pair {
        MetalLinearAttnResidentPairWeights::Concat(w) => aliases.push((w, first)),
        MetalLinearAttnResidentPairWeights::Split {
            first: a,
            second: b,
        } => {
            aliases.push((a, first));
            aliases.push((b, second));
        }
    }
}

impl FlashNextWeights {
    /// Only the established dense scope in trunk layers is replaced. Final
    /// mixer, PLE, dedicated HC-down and MTP-only matrices keep their formats.
    pub(super) fn resolve_dense(
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        base: &str,
        label: &'static str,
    ) -> Result<MetalLinearWeightBuffers> {
        let source = ckpt.quantized(base, None)?;
        let [_, words] = source.packed_shape() else {
            return Err(InferError::Dimension(
                "Flash-Next dense weight must be a matrix".into(),
            ));
        };
        let projection = base
            .strip_prefix("language_model.model.layers.")
            .and_then(|tail| tail.split_once('.').map(|(_, p)| p));
        if mode().replaces_dense()
            && source.bits() == 8
            && projection.is_some_and(|p| {
                crate::qwen_loader::qwen4_exp::prefill_int8_dense_projection(
                    p,
                    source.group_size(),
                    *words,
                )
            })
        {
            return executor.replace_qwen4_dense_u8(&source);
        }
        executor.resolve_linear_weight_buffers(&LinearWeight::AffineQuantized(source), label)
    }

    /// No affine/concat upload occurs on this branch. Split projections use
    /// the existing generic DeltaNet dispatch, including drafting/verify.
    pub(super) fn deltanet_replaced(
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        prefix: &str,
    ) -> Result<MetalLinearAttnResidentDenseWeights> {
        let resolve = |name: &str| -> Result<MetalLinearWeightBuffers> {
            let base = format!("{prefix}linear_attn.{name}");
            let source = ckpt.prefill_int8_dense_source(&base)?.ok_or_else(|| {
                InferError::Config(format!(
                    "dense-replace requires u8 DeltaNet projection: {name}"
                ))
            })?;
            executor.replace_qwen4_dense_u8(&source)
        };
        let floats = |name: &str| -> Result<Buffer> {
            Ok(f32_buffer(
                executor,
                &ckpt.floats(&format!("{prefix}linear_attn.{name}"))?,
            ))
        };
        Ok(MetalLinearAttnResidentDenseWeights {
            full: None,
            qkv_z: MetalLinearAttnResidentPairWeights::Split {
                first: resolve("in_proj_qkv")?,
                second: resolve("in_proj_z")?,
            },
            beta_gate: MetalLinearAttnResidentPairWeights::Split {
                first: resolve("in_proj_b")?,
                second: resolve("in_proj_a")?,
            },
            z_beta_gate: None,
            out_proj: resolve("out_proj")?,
            conv_weight: floats("conv1d.weight")?,
            a_log: floats("A_log")?,
            dt_bias: floats("dt_bias")?,
            norm_weight: floats("norm.weight")?,
        })
    }

    pub(super) fn moe_replaced(
        &mut self,
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        prefix: &str,
        experts: &[GatedMlp],
    ) -> Result<MetalMoeSharedWeights> {
        let mut resolve =
            |name: &str, expanded_rows: Option<usize>| -> Result<MetalLinearWeightBuffers> {
                let base = format!("{prefix}{name}");
                if let Some(source) = ckpt.prefill_int8_dense_source(&base)? {
                    return executor.replace_qwen4_dense_u8(&source);
                }
                let linear = if let Some(rows) = expanded_rows {
                    dense(ckpt, &format!("{base}.weight"), rows, ckpt.config.hidden)?
                } else {
                    quantized(ckpt, &base, None)?
                };
                let weight = executor
                    .resolve_linear_weight_buffers(linear.weight(), "flash_next_dense_original")?;
                self.keepalive.push(linear);
                Ok(weight)
            };
        executor.resolve_qwen4_replaced_moe(
            experts,
            [
                resolve("gate", Some(ckpt.config.experts))?,
                resolve("shared_expert_gate", Some(1))?,
                resolve("shared_expert.gate_proj", None)?,
                resolve("shared_expert.up_proj", None)?,
                resolve("shared_expert.down_proj", None)?,
            ],
        )
    }

    pub(super) fn prepare_int8(
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        prefix: &str,
        layer: &LayerWeights,
    ) -> Result<()> {
        let mode = mode();
        if mode.moe() {
            executor.prepare_qwen4_int8_moe(&layer.moe)?;
            #[cfg(test)]
            crate::metal_backend::na_int8_prefill::wiring::register_moe(prefix, &layer.moe)?;
        }
        if !mode.dense() || mode.replaces_dense() {
            return Ok(());
        }
        for (name, target) in [
            (
                "attn_hyper_connection.input_mix_weight_up",
                &layer.attn_hc.up,
            ),
            ("mlp_hyper_connection.input_mix_weight_up", &layer.mlp_hc.up),
        ] {
            dense_copy(executor, ckpt, &format!("{prefix}{name}"), target)?;
        }
        // HC-down normally uses a dedicated split-K QMV. Only register a
        // copy when hc.rs will fall back to the row GEMM.
        for (name, target) in [
            (
                "attn_hyper_connection.input_mix_weight_down",
                &layer.attn_hc.down,
            ),
            (
                "mlp_hyper_connection.input_mix_weight_down",
                &layer.mlp_hc.down,
            ),
        ] {
            if !matches!(target, MetalLinearWeightBuffers::AffineQuantized { group_size: 64, bits: 8, packed_cols, .. } if packed_cols.is_multiple_of(8))
            {
                dense_copy(executor, ckpt, &format!("{prefix}{name}"), target)?;
            }
        }
        match &layer.mixer {
            MixerWeights::Full(w) => {
                for (name, target) in [
                    ("q_proj", &w.q_proj),
                    ("k_proj", &w.k_proj),
                    ("v_proj", &w.v_proj),
                    ("o_proj", &w.o_proj),
                ] {
                    dense_copy(executor, ckpt, &format!("{prefix}self_attn.{name}"), target)?;
                }
                if let Some(indexer) = &w.indexer {
                    dense_copy(
                        executor,
                        ckpt,
                        &format!("{prefix}self_attn.indexer.index_qk_proj"),
                        &indexer.qk_proj,
                    )?;
                }
            }
            MixerWeights::Linear(w) => {
                let mut sources = Vec::new();
                for name in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"] {
                    if mode.keeps_dense_projection(&format!("linear_attn.{name}")) {
                        continue;
                    }
                    if let Some(source) =
                        ckpt.prefill_int8_dense_source(&format!("{prefix}linear_attn.{name}"))?
                    {
                        sources.push(source);
                    }
                }
                if !sources.is_empty() {
                    if sources.len() != 4 {
                        return Err(InferError::Config(
                            "int8 DeltaNet requires all four input projections in u8".into(),
                        ));
                    }
                    let qkv = sources[0].shape()[0];
                    let z = sources[1].shape()[0];
                    let b = sources[2].shape()[0];
                    let mut aliases = Vec::new();
                    pair_aliases(&w.qkv_z, 0, qkv, &mut aliases);
                    pair_aliases(&w.beta_gate, qkv + z, qkv + z + b, &mut aliases);
                    if let Some(full) = &w.full {
                        aliases.push((&full.in_proj, 0));
                    }
                    if let Some(zbg) = &w.z_beta_gate {
                        aliases.push((zbg, qkv));
                    }
                    executor.prepare_qwen4_int8_dense_projection(
                        "linear_attn.in_proj_qkv",
                        &sources,
                        &aliases,
                    )?;
                    #[cfg(test)]
                    {
                        let names = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
                            .map(|name| format!("{prefix}linear_attn.{name}"));
                        let named: Vec<_> = names
                            .iter()
                            .zip(&sources)
                            .map(|(name, source)| (name.as_str(), source.shape()[0]))
                            .collect();
                        crate::metal_backend::na_int8_prefill::wiring::register_dense(
                            &named, &aliases,
                        )?;
                    }
                }
                dense_copy(
                    executor,
                    ckpt,
                    &format!("{prefix}linear_attn.out_proj"),
                    &w.out_proj,
                )?;
            }
        }
        for (name, target) in [
            "gate",
            "shared_expert_gate",
            "shared_expert.gate_proj",
            "shared_expert.up_proj",
            "shared_expert.down_proj",
        ]
        .into_iter()
        .zip(layer.moe.int8_dense_targets())
        {
            dense_copy(executor, ckpt, &format!("{prefix}mlp.{name}"), target)?;
        }
        Ok(())
    }
}
