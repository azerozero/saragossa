//! Optional prefill copies, prepared after the ordinary trunk layer load.
use super::*;
use crate::metal_backend::MetalLinearAttnResidentPairWeights;
use crate::runtime_flags::qwen4_int8::mode;

fn dense_copy(
    executor: &MetalExecutor,
    ckpt: &Qwen4ExpCheckpoint,
    base: &str,
    target: &MetalLinearWeightBuffers,
) -> Result<()> {
    if let Some(source) = ckpt.prefill_int8_dense_source(base)? {
        executor.prepare_qwen4_int8_dense(&[source], &[(target, 0)])?;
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
    pub(super) fn prepare_int8(
        executor: &MetalExecutor,
        ckpt: &Qwen4ExpCheckpoint,
        prefix: &str,
        layer: &LayerWeights,
    ) -> Result<()> {
        let mode = mode();
        if mode.moe() {
            executor.prepare_qwen4_int8_moe(&layer.moe)?;
        }
        if !mode.dense() {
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
                    executor.prepare_qwen4_int8_dense(&sources, &aliases)?;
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
