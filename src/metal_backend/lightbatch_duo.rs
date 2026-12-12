//! Duo encoding (light-batch M=2, E2.2): dense projections batched in qmm2
//! (weights read ONCE for the 2 streams), conv/SSM core and argmax PER STREAM on
//! the state of each stream.
//!
//! Byte identity: each unfused composition used here is proven
//! BIT-exact against the fused solo path (oracles `qmm2_bitwise_*`,
//! `rms_simd_*`, `attn_gate_*`, commit E2.2a). The qmm2 routing is GATED
//! upstream ([`MetalExecutor::qmm2_eligible_weight`]): never a silent fallback
//! to the generic matmul (not bit-identical to qmv).

use super::*;
use std::cell::RefCell;

/// One collection entry: `([stream_a_indices, stream_b_indices], top_k)` for
/// ONE duo MoE layer.
type ExpertIndicesPair = ([Buffer; 2], usize);

thread_local! {
    // Diagnostic collection of the expert indices of the duo step
    // (SARAGOSSA_RUST_LIGHTBATCH_EXPERT_STATS): a pair of u32 [top_k] buffers
    // per duo MoE layer, in layer order. None = collection inactive.
    static EXPERT_INDICES_COLLECTOR: RefCell<Option<Vec<ExpertIndicesPair>>> =
        const { RefCell::new(None) };
}

/// Arms the collection of expert indices for the NEXT duo step encoded on
/// this thread (M=2 disjointness diagnostic). Drain it with
/// [`take_expert_indices_collection`] after the command buffer wait.
pub(crate) fn begin_expert_indices_collection() {
    EXPERT_INDICES_COLLECTOR.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
}

/// Drains the collection armed by [`begin_expert_indices_collection`]: one
/// entry `([stream_a_indices, stream_b_indices], top_k)` per duo MoE layer.
pub(crate) fn take_expert_indices_collection() -> Option<Vec<([Buffer; 2], usize)>> {
    EXPERT_INDICES_COLLECTOR.with(|slot| slot.borrow_mut().take())
}

fn expert_indices_collection_active() -> bool {
    EXPERT_INDICES_COLLECTOR.with(|slot| slot.borrow().is_some())
}

fn push_expert_indices_pair(pair: [Buffer; 2], top_k: usize) {
    EXPERT_INDICES_COLLECTOR.with(|slot| {
        if let Some(collector) = slot.borrow_mut().as_mut() {
            collector.push((pair, top_k));
        }
    });
}

/// Sampling parameters of ONE stream of the duo step (E2.4): Metal-side mirror of
/// `ResidentSampleSpec` (decoder), `rng_state` PER STREAM.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DuoSampleParams {
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: usize,
    pub(crate) rng_state: u64,
}

impl MetalExecutor {
    /// Returns `true` if `weight` routes to a qmm2 kernel at batch=2 (4-bit OR
    /// 8-bit gs64, `in_dim % 512 == 0`, `out_dim % 8 == 0`), a precondition of the
    /// duo (never a silent fallback to the generic matmul).
    pub(crate) fn qmm2_eligible_weight(&self, weight: &MetalLinearWeightBuffers) -> bool {
        match weight {
            MetalLinearWeightBuffers::Int8 { .. }
            | MetalLinearWeightBuffers::MicroScaled(_)
            | MetalLinearWeightBuffers::Dense { .. }
            | MetalLinearWeightBuffers::DenseBf16 { .. } => false,
            MetalLinearWeightBuffers::AffineQuantized {
                out_dim,
                in_dim,
                group_size,
                bits,
                ..
            } => {
                can_use_fast_affine_qmm2_buffers(2, *in_dim, *out_dim, *group_size, *bits)
                    || can_use_fast_affine_qmm2_u3_buffers(2, *in_dim, *out_dim, *group_size, *bits)
                    || can_use_fast_affine_qmm2_u8_buffers(2, *in_dim, *out_dim, *group_size, *bits)
            }
        }
    }

    fn qmm2_eligible_weight_report(&self, name: &str, weight: &MetalLinearWeightBuffers) -> String {
        match weight {
            MetalLinearWeightBuffers::Int8 {
                out_dim, in_dim, ..
            } => format!("{name}=int8[{out_dim},{in_dim}] qmm2=false"),
            MetalLinearWeightBuffers::MicroScaled(w) => {
                format!("{name}={} qmm2=false", w.mode.name())
            }
            MetalLinearWeightBuffers::DenseBf16 {
                out_dim, in_dim, ..
            }
            | MetalLinearWeightBuffers::Dense {
                out_dim, in_dim, ..
            } => format!(
                "{name}=dense[{out_dim},{in_dim}] batch2={}",
                self.moe_router_duo_eligible(weight)
            ),
            MetalLinearWeightBuffers::AffineQuantized {
                out_dim,
                in_dim,
                group_size,
                bits,
                ..
            } => {
                let eligible = self.qmm2_eligible_weight(weight);
                format!("{name}=aq[{out_dim},{in_dim}] bits={bits} gs={group_size} qmm2={eligible}")
            }
        }
    }

    fn moe_router_duo_eligible(&self, weight: &MetalLinearWeightBuffers) -> bool {
        match weight {
            MetalLinearWeightBuffers::Int8 { .. } | MetalLinearWeightBuffers::MicroScaled(_) => {
                false
            }
            MetalLinearWeightBuffers::Dense { .. } | MetalLinearWeightBuffers::DenseBf16 { .. } => {
                true
            }
            MetalLinearWeightBuffers::AffineQuantized { .. } => self.qmm2_eligible_weight(weight),
        }
    }

    /// Returns `true` if the SOLO path fuses the rms prologue with this weight
    /// (kernels `affine_qmv_rms_fast`/`affine_qkv_split_rms_qmv_fast`, 4-bit
    /// gs64 only). The duo must then normalize via `rms_norm_simd`
    /// (reduction bit-identical to the fused prologue); otherwise the solo goes through
    /// `rms_norm_rows` and the duo does the same (rows=2, bit-identical per row).
    /// `epilogue`: `true` for the qkv site (extra gate
    /// `fused_attn_epilogue`), `false` for the linear-attn in_proj site.
    pub(crate) fn solo_rms_fusion_applies(
        &self,
        weight: &MetalLinearWeightBuffers,
        in_dim: usize,
        epilogue: bool,
    ) -> bool {
        if !fused_rms_prologue_enabled() || (epilogue && !fused_attn_epilogue_enabled()) {
            return false;
        }
        match weight {
            MetalLinearWeightBuffers::Int8 { .. }
            | MetalLinearWeightBuffers::MicroScaled(_)
            | MetalLinearWeightBuffers::Dense { .. }
            | MetalLinearWeightBuffers::DenseBf16 { .. } => false,
            MetalLinearWeightBuffers::AffineQuantized {
                out_dim,
                in_dim: weight_in_dim,
                group_size,
                bits,
                ..
            } => {
                *weight_in_dim == in_dim
                    && ((fast_affine_qmv_enabled(*out_dim)
                        && *bits == FAST_QMV_BITS
                        && *group_size == FAST_QMV_GROUP_SIZE
                        && in_dim.is_multiple_of(512))
                        || (epilogue
                            && can_use_fast_affine_qmv_u3_buffers(
                                1,
                                in_dim,
                                *out_dim,
                                *group_size,
                                *bits,
                            ))
                        || can_use_fast_affine_qmv_u8_buffers(
                            1,
                            in_dim,
                            *out_dim,
                            *group_size,
                            *bits,
                        ))
            }
        }
    }

    /// Encodes the input norm of `rows` streams MIRRORING the solo path:
    /// `rms_norm_simd` if the solo fuses the rms prologue with `weight`, otherwise
    /// `rms_norm_rows` (same kernel as the unfused solo, row by row).
    #[expect(
        clippy::too_many_arguments,
        reason = "encoding wrapper: buffers + dims + weight driving the choice"
    )]
    pub(crate) fn encode_rms_norm_rows_matching_solo(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
        proj_weight: &MetalLinearWeightBuffers,
        epilogue: bool,
    ) -> Result<()> {
        let u3_fused = epilogue
            && matches!(
                proj_weight,
                MetalLinearWeightBuffers::AffineQuantized {
                    out_dim,
                    in_dim: weight_in_dim,
                    group_size,
                    bits,
                    ..
                } if *weight_in_dim == dim
                    && can_use_fast_affine_qmv_u3_buffers(
                        1,
                        dim,
                        *out_dim,
                        *group_size,
                        *bits,
                    )
            );
        if u3_fused {
            return self.encode_rms_norm_simd_u3_rows(
                encoder,
                input_buffer,
                weight_buffer,
                output_buffer,
                rows,
                dim,
                eps,
            );
        }
        if self.solo_rms_fusion_applies(proj_weight, dim, epilogue) {
            self.encode_rms_norm_simd_rows(
                encoder,
                input_buffer,
                weight_buffer,
                output_buffer,
                rows,
                dim,
                eps,
            )
        } else {
            self.encode_rms_norm_rows(
                encoder,
                input_buffer,
                weight_buffer,
                output_buffer,
                rows,
                dim,
                eps,
            )
        }
    }

    /// Returns `true` if the in/out projections of the resident linear-attn
    /// route to qmm2 at batch=2 (precondition of the duo).
    pub(crate) fn qmm2_eligible_linear_attn(
        &self,
        weights: &MetalLinearAttnResidentDenseWeights,
    ) -> bool {
        let Some(full) = weights.full.as_ref() else {
            return false;
        };
        self.qmm2_eligible_weight(&full.in_proj) && self.qmm2_eligible_weight(&full.out_proj)
    }

    /// Encodes ONE duo linear-attn layer: `rms_simd` rows=2 → in_proj qmm2 →
    /// conv/gates/delta/rms_gate PER STREAM (state of each stream, scratch
    /// namespaced per slot) → out_proj qmm2. `input_buffer`/`output_buffer` =
    /// `[2, in_dim]`/`[2, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is inconsistent or if a Metal encoding
    /// fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "duo data flow: 2 states + weights + dims + ping-pong"
    )]
    pub(crate) fn encode_linear_attn_resident_duo_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        input_norm: (&BufferRef, f32),
        output_buffer: &BufferRef,
        weights: &MetalLinearAttnResidentWeights,
        states: [&LinearAttentionMetalState; 2],
        slots: [u64; 2],
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
    ) -> Result<()> {
        let LinearAttnResidentDims {
            in_dim,
            conv_dim,
            value_dim,
            key_dim,
        } = dims;
        let in_proj_dim = conv_dim
            .checked_add(value_dim)
            .and_then(|value| value.checked_add(spec.num_value_heads))
            .and_then(|value| value.checked_add(spec.num_value_heads))
            .ok_or_else(|| InferError::Dimension("duo in_proj concat overflows".to_string()))?;
        let normed2 = self.private_f32_buffer(2 * in_dim, "lightbatch_la_normed2")?;
        let in_proj2 = self.private_f32_buffer(2 * in_proj_dim, "lightbatch_la_in_proj2")?;
        let gated2 = self.private_f32_buffer(2 * value_dim, "lightbatch_la_gated2")?;

        let (norm_weight, eps) = input_norm;
        self.encode_rms_norm_rows_matching_solo(
            encoder,
            input_buffer,
            norm_weight,
            &normed2,
            2,
            in_dim,
            eps,
            &weights.in_proj,
            false,
        )?;
        let projected = self.encode_matmul_weight_buffers(
            encoder,
            &normed2,
            2,
            in_dim,
            &weights.in_proj,
            &in_proj2,
            false,
        )?;
        if projected != in_proj_dim {
            return Err(InferError::Dimension(format!(
                "duo in_proj outputs {projected}, expected {in_proj_dim}"
            )));
        }

        for (stream, state) in states.into_iter().enumerate() {
            let _namespace = install_scratch_namespace(slots[stream]);
            let row_base = stream
                .checked_mul(in_proj_dim)
                .ok_or_else(|| InferError::Dimension("duo in_proj row overflows".to_string()))?;
            let row_offset = byte_offset_f32(row_base, "duo in_proj row offset")?;
            let z_offset = byte_offset_f32(
                row_base
                    .checked_add(conv_dim)
                    .ok_or_else(|| InferError::Dimension("duo z offset overflows".to_string()))?,
                "duo z offset",
            )?;
            let beta_offset = byte_offset_f32(
                row_base
                    .checked_add(conv_dim)
                    .and_then(|value| value.checked_add(value_dim))
                    .ok_or_else(|| {
                        InferError::Dimension("duo beta offset overflows".to_string())
                    })?,
                "duo beta offset",
            )?;
            let gate_offset = byte_offset_f32(
                row_base
                    .checked_add(conv_dim)
                    .and_then(|value| value.checked_add(value_dim))
                    .and_then(|value| value.checked_add(spec.num_value_heads))
                    .ok_or_else(|| {
                        InferError::Dimension("duo gate offset overflows".to_string())
                    })?,
                "duo gate offset",
            )?;

            // Same labels as the solo path: the per-slot namespace makes the
            // buffers DISJOINT between streams (slot 0 reuses those of the solo).
            let conv_out = self.private_f32_buffer(conv_dim, "linear_attn_conv_out")?;
            let q_norm = self.private_f32_buffer(key_dim, "linear_attn_q_norm")?;
            let k_norm = self.private_f32_buffer(key_dim, "linear_attn_k_norm")?;
            let beta = self.private_f32_buffer(spec.num_value_heads, "linear_attn_beta")?;
            let decay = self.private_f32_buffer(spec.num_value_heads, "linear_attn_decay")?;
            let y = self.private_f32_buffer(value_dim, "linear_attn_y")?;
            let gated = self.private_f32_buffer(value_dim, "linear_attn_gated")?;

            self.encode_linear_attn_conv_with_offset(
                encoder,
                &in_proj2,
                row_offset,
                &weights.conv_weight,
                &state.conv,
                &conv_out,
                conv_dim,
                spec.conv_kernel_dim,
            )?;
            self.encode_linear_attn_norm_gates_with_offsets(
                encoder,
                &conv_out,
                &in_proj2,
                beta_offset,
                &in_proj2,
                gate_offset,
                &weights.a_log,
                &weights.dt_bias,
                &q_norm,
                &k_norm,
                &beta,
                &decay,
                spec,
            )?;
            self.encode_linear_attn_gated_delta(
                encoder,
                &conv_out,
                &q_norm,
                &k_norm,
                &beta,
                &decay,
                &state.ssm,
                state.ssm_bf16,
                &y,
                spec,
            )?;
            self.encode_linear_attn_rms_gate_with_offset(
                encoder,
                &y,
                &in_proj2,
                z_offset,
                &weights.norm_weight,
                &gated,
                spec,
            )?;
            let gated_offset = byte_offset_f32(
                stream
                    .checked_mul(value_dim)
                    .ok_or_else(|| InferError::Dimension("duo gated row overflows".to_string()))?,
                "duo gated row offset",
            )?;
            self.encode_copy_with_offsets(encoder, &gated, 0, &gated2, gated_offset, value_dim)?;
        }

        let out_dim = self.encode_matmul_weight_buffers(
            encoder,
            &gated2,
            2,
            value_dim,
            &weights.out_proj,
            output_buffer,
            false,
        )?;
        if out_dim != in_dim {
            return Err(InferError::Dimension(format!(
                "duo out_proj outputs {out_dim}, expected {in_dim}"
            )));
        }
        Ok(())
    }

    /// Encodes the duo lm_head + argmax: logits `[2, vocab]` through ONE qmm2 (lm_head
    /// weights read once) then argmax PER STREAM (same kernels as the solo)
    /// into `index_buffer[0..2]` (one u32 per stream).
    ///
    /// # Errors
    ///
    /// Returns an error if the projection outputs an unexpected dimension or if
    /// a Metal encoding fails.
    pub(crate) fn encode_lm_head_argmax_duo_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        in_dim: usize,
        slots: [u64; 2],
    ) -> Result<()> {
        let out_dim = self.linear_weight_out_dim(lm_head);
        let logits2 = self.private_f32_buffer(2 * out_dim, "lightbatch_argmax_logits2")?;
        let projected = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            2,
            in_dim,
            lm_head,
            &logits2,
            true,
        )?;
        if projected != out_dim {
            return Err(InferError::Dimension(format!(
                "duo lm_head outputs {projected}, expected {out_dim}"
            )));
        }
        let partial_count = out_dim.div_ceil(256);
        for (stream, slot) in slots.into_iter().enumerate() {
            let _namespace = install_scratch_namespace(slot);
            let partial_values = self.private_f32_buffer(partial_count, "argmax_partial_values")?;
            let partial_indices =
                self.private_u32_buffer(partial_count, "argmax_partial_indices")?;
            let logits_offset = byte_offset_f32(
                stream
                    .checked_mul(out_dim)
                    .ok_or_else(|| InferError::Dimension("duo logits row overflows".to_string()))?,
                "duo logits row offset",
            )?;
            let index_offset = u64::try_from(stream * std::mem::size_of::<u32>())
                .map_err(|_| InferError::Metal("duo index offset hors u64".to_string()))?;
            self.encode_argmax_blocks_with_offset(
                encoder,
                &logits2,
                logits_offset,
                &partial_values,
                &partial_indices,
                out_dim,
            )?;
            self.encode_argmax_finalize_with_offset(
                encoder,
                &partial_values,
                &partial_indices,
                index_buffer,
                index_offset,
                partial_count,
            )?;
        }
        Ok(())
    }

    /// Encodes the duo lm_head + sampler (E2.4): logits `[2, vocab]` through ONE qmm2
    /// (lm_head weights read once) then on-device sampler PER STREAM (`top_k<=32`
    /// or Gumbel `top_k=0/top_p=1`) into `index_buffer[0..2]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the projection outputs an unexpected dimension, if a
    /// `top_k` is invalid or if a Metal encoding fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "duo sampler encoding: buffers + per-stream params + slots"
    )]
    pub(crate) fn encode_lm_head_sample_duo_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        lm_head: &MetalLinearWeightBuffers,
        index_buffer: &BufferRef,
        in_dim: usize,
        samples: [DuoSampleParams; 2],
        slots: [u64; 2],
        softcap: Option<f32>,
    ) -> Result<()> {
        let out_dim = self.linear_weight_out_dim(lm_head);
        let logits2 = self.private_f32_buffer(2 * out_dim, "lightbatch_sample_logits2")?;
        let projected = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            2,
            in_dim,
            lm_head,
            &logits2,
            false,
        )?;
        if projected != out_dim {
            return Err(InferError::Dimension(format!(
                "duo lm_head sample outputs {projected}, expected {out_dim}"
            )));
        }
        for (stream, slot) in slots.into_iter().enumerate() {
            let _namespace = install_scratch_namespace(slot);
            let sample = samples[stream];
            let logits_offset = byte_offset_f32(
                stream
                    .checked_mul(out_dim)
                    .ok_or_else(|| InferError::Dimension("duo logits row overflows".to_string()))?,
                "duo sample logits offset",
            )?;
            let index_offset = u64::try_from(stream * std::mem::size_of::<u32>())
                .map_err(|_| InferError::Metal("duo sample index offset hors u64".to_string()))?;
            self.encode_sample_topk_topp_with_offsets(
                encoder,
                &logits2,
                logits_offset,
                index_buffer,
                index_offset,
                out_dim,
                sample.top_k,
                sample.temperature,
                sample.top_p,
                sample.rng_state,
                softcap,
            )?;
        }
        Ok(())
    }

    /// Returns `true` if the duo MoE tail applies: batchable router
    /// (dense or quantized qmm2) and shared expert (gate/up/down) routable to qmm2
    /// (E2.3). The routed gathers stay per stream regardless (disjoint
    /// experts → incompressible traffic).
    pub(crate) fn moe_shared_duo_eligible(&self, weights: &MetalMoeSharedWeights) -> bool {
        let eligible = self.moe_router_duo_eligible(&weights.router)
            && self.qmm2_eligible_weight(&weights.shared_gate_proj)
            && self.qmm2_eligible_weight(&weights.shared_up_proj)
            && self.qmm2_eligible_weight(&weights.shared_down_proj);
        if !eligible && crate::runtime_flags::env_flag("SARAGOSSA_RUST_TRACE_MOE", false) {
            eprintln!(
                "MoE shared duo qmm2 eligibility: {}; {}; {}; {}",
                self.qmm2_eligible_weight_report("router", &weights.router),
                self.qmm2_eligible_weight_report("shared_gate_proj", &weights.shared_gate_proj),
                self.qmm2_eligible_weight_report("shared_up_proj", &weights.shared_up_proj),
                self.qmm2_eligible_weight_report("shared_down_proj", &weights.shared_down_proj)
            );
        }
        eligible
    }

    /// Encodes the duo MoE shared tail (E2.3): router + shared expert batched in
    /// qmm2 (weights read ONCE for the 2 streams), topk/routed gathers/sums PER
    /// STREAM (solo kernels, scratch namespaced per slot). `input2`/`residual2`/
    /// `output2` = `[2, in_dim]`.
    ///
    /// Byte identity: router/shared via qmm2 ≡ qmv per row (oracles E2.2a);
    /// the unfused shared (qmm2 gate + qmm2 up + elementwise swiglu) ≡ the
    /// solo's fused `gate_up_swiglu_fast` (oracle E2.3); topk, gathers,
    /// weighted_sum and add_sigmoid are the solo kernels on bit-exact
    /// copies of the stream's row.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension is inconsistent or if a Metal encoding
    /// fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "tail MoE duo : duo buffers + poids + top_k + slots"
    )]
    pub(crate) fn encode_moe_shared_duo_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input2: &BufferRef,
        residual2: &BufferRef,
        output2: &BufferRef,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
        slots: [u64; 2],
    ) -> Result<()> {
        let shape = self.check_moe_shared_buffer_shapes(in_dim, weights, top_k)?;
        let expert_count = shape.expert_count;
        let inter_dim = shape.inter_dim;
        let out_dim = shape.out_dim;
        let shared_inter_dim = shape.shared_inter_dim;
        if out_dim != in_dim {
            return Err(InferError::Dimension(format!(
                "MoE duo expects out_dim == in_dim, got {out_dim} != {in_dim}"
            )));
        }

        // Batched parts: router + shared expert, weights read ONCE.
        let router2 = self.private_f32_buffer(2 * expert_count, "lightbatch_moe_router2")?;
        let sgate2 = self.private_f32_buffer(2 * shared_inter_dim, "lightbatch_moe_sgate2")?;
        let sup2 = self.private_f32_buffer(2 * shared_inter_dim, "lightbatch_moe_sup2")?;
        let shidden2 = self.private_f32_buffer(2 * shared_inter_dim, "lightbatch_moe_shidden2")?;
        let sdown2 = self.private_f32_buffer(2 * out_dim, "lightbatch_moe_sdown2")?;
        let router_out = self.encode_matmul_weight_buffers(
            encoder,
            input2,
            2,
            in_dim,
            &weights.router,
            &router2,
            false,
        )?;
        if router_out != expert_count {
            return Err(InferError::Dimension(format!(
                "MoE duo router outputs {router_out}, expected {expert_count}"
            )));
        }
        let sgate_out = self.encode_matmul_weight_buffers(
            encoder,
            input2,
            2,
            in_dim,
            &weights.shared_gate_proj,
            &sgate2,
            false,
        )?;
        let sup_out = self.encode_matmul_weight_buffers(
            encoder,
            input2,
            2,
            in_dim,
            &weights.shared_up_proj,
            &sup2,
            false,
        )?;
        if sgate_out != shared_inter_dim || sup_out != shared_inter_dim {
            return Err(InferError::Dimension(format!(
                "MoE duo shared gate={sgate_out} up={sup_out}, expected {shared_inter_dim}"
            )));
        }
        self.encode_swiglu(
            encoder,
            owned_buffers,
            &sgate2,
            &sup2,
            &shidden2,
            2 * shared_inter_dim,
        )?;
        let sdown_out = self.encode_matmul_weight_buffers(
            encoder,
            &shidden2,
            2,
            shared_inter_dim,
            &weights.shared_down_proj,
            &sdown2,
            false,
        )?;
        if sdown_out != out_dim {
            return Err(InferError::Dimension(format!(
                "MoE duo shared down outputs {sdown_out}, expected {out_dim}"
            )));
        }

        // Per-stream parts: topk + scalar shared gate + routed gathers +
        // sums, the solo composition on copies of the stream's row.
        // Disjointness stats (diagnostic): the label-keyed indices are REUSED
        // across layers → a DEDICATED buffer per layer/stream when the collection is
        // armed, same use in topk/gathers (identical values).
        let stats_active = expert_indices_collection_active();
        let mut collected: [Option<Buffer>; 2] = [None, None];
        for (stream, slot) in slots.into_iter().enumerate() {
            let _namespace = install_scratch_namespace(slot);
            let scratch = self.allocate_moe_shared_scratch(
                top_k,
                expert_count,
                inter_dim,
                out_dim,
                shared_inter_dim,
            )?;
            let indices_buffer = if stats_active {
                let dedicated = self.uncached_u32_buffer(top_k, "lightbatch_expert_indices")?;
                collected[stream] = Some(dedicated.clone());
                dedicated
            } else {
                scratch.indices.clone()
            };
            let in_row = self.private_f32_buffer(in_dim, "lightbatch_moe_in")?;
            let res_row = self.private_f32_buffer(out_dim, "lightbatch_moe_res")?;
            let out_row = self.private_f32_buffer(out_dim, "lightbatch_moe_out")?;
            let sdown_row = self.private_f32_buffer(out_dim, "lightbatch_moe_sdown_row")?;
            let in_offset = byte_offset_f32(
                stream
                    .checked_mul(in_dim)
                    .ok_or_else(|| InferError::Dimension("MoE duo row overflows".to_string()))?,
                "MoE duo in offset",
            )?;
            let router_offset = byte_offset_f32(
                stream.checked_mul(expert_count).ok_or_else(|| {
                    InferError::Dimension("MoE duo router row overflows".to_string())
                })?,
                "MoE duo router offset",
            )?;
            self.encode_copy_with_offsets(
                encoder,
                &router2,
                router_offset,
                &scratch.router,
                0,
                expert_count,
            )?;
            self.encode_copy_with_offsets(encoder, input2, in_offset, &in_row, 0, in_dim)?;
            self.encode_copy_with_offsets(encoder, residual2, in_offset, &res_row, 0, out_dim)?;
            self.encode_copy_with_offsets(encoder, &sdown2, in_offset, &sdown_row, 0, out_dim)?;
            self.encode_topk_softmax(
                encoder,
                owned_buffers,
                &scratch.router,
                &indices_buffer,
                &scratch.scores,
                expert_count,
                top_k,
            )?;
            let shared_gate_out = self.encode_matmul_weight_buffers(
                encoder,
                &in_row,
                1,
                in_dim,
                &weights.shared_gate,
                &scratch.shared_gate,
                false,
            )?;
            if shared_gate_out != 1 {
                return Err(InferError::Dimension(format!(
                    "MoE duo scalar shared gate outputs {shared_gate_out}, expected 1"
                )));
            }
            if !self.encode_gather_gate_up_swiglu(
                encoder,
                owned_buffers,
                &in_row,
                1,
                &weights.stacked.gate,
                &weights.stacked.up,
                &indices_buffer,
                top_k,
                &scratch.hidden,
            )? {
                self.encode_gather_matmul(
                    encoder,
                    owned_buffers,
                    &in_row,
                    1,
                    &weights.stacked.gate,
                    &indices_buffer,
                    top_k,
                    &scratch.gate,
                )?;
                self.encode_gather_matmul(
                    encoder,
                    owned_buffers,
                    &in_row,
                    1,
                    &weights.stacked.up,
                    &indices_buffer,
                    top_k,
                    &scratch.up,
                )?;
                self.encode_swiglu(
                    encoder,
                    owned_buffers,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.hidden,
                    checked_len(top_k, inter_dim, "MoE duo swiglu")?,
                )?;
            }
            self.encode_gather_matmul(
                encoder,
                owned_buffers,
                &scratch.hidden,
                top_k,
                &weights.stacked.down,
                &indices_buffer,
                top_k,
                &scratch.down,
            )?;
            self.encode_weighted_sum_add_topk(
                encoder,
                owned_buffers,
                &scratch.down,
                &scratch.scores,
                &res_row,
                &out_row,
                top_k,
                out_dim,
            )?;
            self.encode_add_sigmoid_scaled(
                encoder,
                &sdown_row,
                &scratch.shared_gate,
                &out_row,
                out_dim,
            )?;
            self.encode_copy_with_offsets(encoder, &out_row, 0, output2, in_offset, out_dim)?;
        }
        if let [Some(first), Some(second)] = collected {
            push_expert_indices_pair([first, second], top_k);
        }
        Ok(())
    }
}
