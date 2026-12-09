#[cfg(gpu_metal)]
use super::super::*;

#[cfg(gpu_metal)]
impl FullPlan {
    pub(in crate::decoder) fn resident_windowed_full_attn_layer_dims(
        &self,
        hidden: usize,
        position: usize,
        eps: f32,
        theta: f32,
    ) -> Result<FullAttnLayerDims> {
        let mut dims = self.resident_full_attn_layer_dims(hidden, position, eps, theta)?;
        dims.window_start = self
            .sliding_window
            .map_or(0, |window| (position + 1).saturating_sub(window));
        Ok(dims)
    }
}

#[cfg(gpu_metal)]
pub(super) const RESIDENT_PIPELINE_WINDOW: usize = 4;

#[cfg(gpu_metal)]
pub(super) enum ResidentDecodeInput<'a> {
    CpuToken(usize),
    GpuIndex(&'a metal::BufferRef),
}

#[cfg(gpu_metal)]
pub(super) struct ResidentDecodeInflight {
    pub(super) command_buffer: metal::CommandBuffer,
    pub(super) index: metal::Buffer,
    pub(super) logits_readback: Option<ResidentLogitsReadback>,
    pub(super) _owned: Vec<metal::Buffer>,
}

#[cfg(gpu_metal)]
impl Drop for ResidentDecodeInflight {
    fn drop(&mut self) {
        // An admission error on the next step or an interrupted callback can
        // skip the explicit pipeline drain. Each value only holds an already
        // committed buffer: wait for it before returning the scratch leases,
        // without going through the thermal admission gate again.
        self.command_buffer.wait_until_completed();
    }
}

#[cfg(all(test, gpu_metal))]
mod thermal_tests {
    use super::*;

    #[test]
    #[ignore = "needs a Metal device and the GPU lock"]
    fn inflight_drop_drains_under_rejection_and_unwind() -> Result<()> {
        let device = metal::Device::system_default()
            .ok_or_else(|| InferError::Metal("Metal device missing".into()))?;
        let queue = device.new_command_queue();
        for unwind in [false, true] {
            let output = device.new_buffer(4, metal::MTLResourceOptions::StorageModeShared);
            let command = queue.new_command_buffer();
            let encoder = command.new_blit_command_encoder();
            encoder.fill_buffer(&output, metal::NSRange::new(0, 4), 0x7f);
            encoder.end_encoding();
            crate::thermal_guard::commit(command)?;
            let inflight = ResidentDecodeInflight {
                command_buffer: command.to_owned(),
                index: output.clone(),
                logits_readback: None,
                _owned: vec![output.clone()],
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::thermal_guard::reject_after_for_test(0, || {
                    let _pending = inflight;
                    if unwind {
                        panic!("pipeline callback interruption");
                    }
                });
            }));
            assert_eq!(result.is_err(), unwind);
            assert_eq!(command.status(), metal::MTLCommandBufferStatus::Completed);
            assert_eq!(
                crate::metal_backend::read_u32_buffer(&output, 1)?,
                [0x7f7f_7f7f]
            );
        }
        Ok(())
    }
}

#[cfg(gpu_metal)]
pub(super) struct ResidentLogitsReadback {
    pub(super) lease: crate::decode_resident::ScratchLease,
    pub(super) len: usize,
}

#[cfg(gpu_metal)]
pub(super) fn resident_capture_slot(layer_ids: &[usize], layer_index: usize) -> Option<usize> {
    layer_ids
        .iter()
        .position(|candidate| *candidate == layer_index)
}

#[cfg(gpu_metal)]
#[derive(Clone, Copy)]
pub(in crate::decoder) struct ResidentSampleSpec {
    pub(in crate::decoder) temperature: f32,
    pub(in crate::decoder) top_p: f32,
    pub(in crate::decoder) top_k: usize,
    pub(in crate::decoder) rng_state: u64,
    pub(super) mode: ResidentSampleMode,
}

#[cfg(gpu_metal)]
#[derive(Clone, Copy)]
pub(super) enum ResidentSampleMode {
    OnDevice,
    Readback,
}

#[cfg(gpu_metal)]
pub(in crate::decoder) struct ResidentPipelineOutput {
    pub(in crate::decoder) tokens: Vec<usize>,
    pub(in crate::decoder) decode: Duration,
    pub(in crate::decoder) decode_tokens: usize,
    /// Arrêt demandé par le prédicat de
    /// `decode_tokens_resident_pipelined_until`, ni token d'arrêt ni budget
    /// atteint : le dernier token n'est pas encore injecté.
    pub(in crate::decoder) drained: bool,
}

/// Sortie d'un pas résident piloté par embedding : état, token glouton ou
/// logits échantillonnables. Le talker a aussi besoin de l'état pour le cp.
#[cfg(gpu_metal)]
pub(in crate::decoder) enum ResidentEmbeddingOut {
    State(Tensor),
    Token(usize),
    Logits(Tensor),
    StateLogits(Tensor, Tensor),
}

/// Projection terminale encodée avec le pas, avant toute synchronisation CPU.
#[cfg(gpu_metal)]
pub(in crate::decoder) enum ResidentEmbeddingHead<'a> {
    Greedy(&'a crate::metal_backend::MetalLinearWeightBuffers),
    Logits(&'a crate::metal_backend::MetalLinearWeightBuffers),
    StateLogits(&'a crate::metal_backend::MetalLinearWeightBuffers),
}

#[cfg(gpu_metal)]
pub(super) fn resident_full_layer_unsupported_reason(layer: &DecoderLayer) -> Option<String> {
    if layer.pre_feedforward_norm.is_some() != layer.post_feedforward_norm.is_some() {
        return Some("normes feed-forward Gemma partielles".to_string());
    }
    let Some(mlp) = layer.mlp.as_ref() else {
        return Some("MLP absent".to_string());
    };
    if layer.post_attention_norm.is_none() {
        return Some("post_attention_norm absent".to_string());
    }
    if let Some(bits) = layer.resident_quantization_unsupported_bits() {
        return Some(format!(
            "quant u{bits} non supportée en résident (fallback per-op)"
        ));
    }
    match mlp {
        FeedForward::Moe(mlp) => {
            if layer.pre_feedforward_norm.is_some() && mlp.shared_metal_parts().is_some() {
                return Some("MoE Gemma shared non supporté".to_string());
            }
            if mlp.shared_metal_parts().is_none()
                && mlp.metal_parts().is_none()
                && mlp.sigmoid_metal_parts().is_none()
            {
                return Some("MoE non encodable Metal".to_string());
            }
        }
        FeedForward::Dense(mlp) => {
            let (gate_proj, up_proj, down_proj) = mlp.projections();
            if gate_proj.bias().is_some() || up_proj.bias().is_some() || down_proj.bias().is_some()
            {
                return Some("MLP dense biaisé".to_string());
            }
            if !layer.resident_dense_activation_ok(mlp) {
                return Some("activation MLP incompatible avec le tail résident".to_string());
            }
        }
    }
    match &layer.attention {
        AttentionBlock::Full(attention) => {
            if attention.q_proj.bias().is_some()
                || attention.k_proj.bias().is_some()
                || attention.resident_v_proj().bias().is_some()
                || attention.o_proj.bias().is_some()
            {
                return Some("full-attn projection biaisée".to_string());
            }
            // Sans QK-norm (Llama, Mistral), la RoPE seule n'est câblée qu'au tail dense.
            if attention.q_norm.is_some() != attention.k_norm.is_some() {
                return Some("full-attn q_norm/k_norm dépareillés".to_string());
            }
            if attention.q_norm.is_none() && !matches!(mlp, FeedForward::Dense(_)) {
                return Some("full-attn sans QK-norm hors MLP dense".to_string());
            }
        }
        AttentionBlock::Linear(_) => {}
    }
    None
}
