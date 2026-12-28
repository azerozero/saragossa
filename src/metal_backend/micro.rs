//! Dispatch of micro-scaled weights, without dense materialization of the weights.

use super::ops::linear::projection;
use super::*;
use crate::{MicroMode, MicroQuantizedTensor};

#[derive(Clone, Debug)]
pub(crate) struct MicroWeightBuffers {
    pub packed: Buffer,
    pub scales: Buffer,
    pub out_dim: usize,
    pub in_dim: usize,
    pub mode: MicroMode,
}

impl MetalExecutor {
    pub(super) fn micro_pipeline(&self, name: &str) -> Result<ComputePipelineState> {
        let mut cache = self
            .qmvt_pipelines
            .lock()
            .map_err(|_| InferError::Metal("micro cache poisoned".into()))?;
        if let Some(pipeline) = cache.get(name) {
            return Ok(pipeline.clone());
        }
        // The fused MLP computes SwiGLU like `swiglu_f32`: same source text, same
        // fast-math mode as the main library. The rest keeps the precise mode
        // required by extreme scales.
        let fast = name.starts_with("micro_gemm_gate_up_swiglu_");
        let slot = if fast {
            &self.micro_fast_library
        } else {
            &self.micro_library
        };
        let mut library = slot
            .lock()
            .map_err(|_| InferError::Metal("micro library poisoned".into()))?;
        if library.is_none() {
            let source = format!(
                "{}{}\n{}",
                super::flags::nax_source_prelude(),
                include_str!("na_gemm.metal"),
                include_str!("micro.metal")
            );
            *library = Some(super::pipelines::compile_library(
                &self.device,
                &source,
                fast,
                "micro",
            )?);
        }
        let library = library
            .as_ref()
            .ok_or_else(|| InferError::Metal("micro library missing".into()))?;
        let pipeline = super::pipelines::pipeline(library, &self.device, name)?;
        cache.insert(name.to_owned(), pipeline.clone());
        Ok(pipeline)
    }

    pub(super) fn resolve_micro(
        &self,
        weight: &MicroQuantizedTensor,
    ) -> Result<MicroWeightBuffers> {
        if let Some((packed, scales)) = weight.metal_views() {
            // Weights backed by unified memory: the kernels read the same
            // buffers as the CPU view, with no copy and no cache entry.
            return Ok(MicroWeightBuffers {
                packed: packed.clone(),
                scales: scales.clone(),
                out_dim: weight.shape()[0],
                in_dim: weight.shape()[1],
                mode: weight.mode(),
            });
        }
        // U8 scales stay compact; the cache reuses the immutable weight
        // storage across tokens.
        let scales = self.cached_buffer(
            MetalBufferSource::Micro {
                weight_id: weight.weight_id(),
                scales: true,
            },
            weight.scales().len(),
            MetalBufferElement::U8,
            "micro_scales",
            || self.buffer_from_slice(weight.scales(), "micro_scales"),
        )?;
        Ok(MicroWeightBuffers {
            packed: self.cached_buffer(
                MetalBufferSource::Micro {
                    weight_id: weight.weight_id(),
                    scales: false,
                },
                weight.packed().len(),
                MetalBufferElement::U32,
                "micro_packed",
                || self.buffer_from_u32(weight.packed(), "micro_packed"),
            )?,
            scales,
            out_dim: weight.shape()[0],
            in_dim: weight.shape()[1],
            mode: weight.mode(),
        })
    }

    /// Metal product with micro-scale codes kept compact.
    ///
    /// # Errors
    /// Rejects incompatible dimensions or an unavailable Metal/NAX.
    pub fn matmul_rhs_t_micro(
        &self,
        input: &Tensor,
        weight: &MicroQuantizedTensor,
    ) -> Result<Tensor> {
        let (batch, in_dim) = input.as_matrix()?;
        let buffers = self.resolve_micro(weight)?;
        let lhs = self.upload_f32_buffer(input.data(), "micro_input")?;
        let len = checked_len(batch, buffers.out_dim, "micro output")?;
        let output = self.new_f32_buffer(len, "micro_output")?;
        let cb = self.queue.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        self.encode_micro(encoder, &lhs, &output, batch, in_dim, &buffers)?;
        guard.end();
        commit_and_wait(cb)?;
        Tensor::from_vec(vec![batch, buffers.out_dim], read_f32_buffer(&output, len)?)
    }

    pub(super) fn encode_micro(
        &self,
        encoder: impl DispatchEncoder,
        lhs: &BufferRef,
        output: &BufferRef,
        batch: usize,
        in_dim: usize,
        weight: &MicroWeightBuffers,
    ) -> Result<usize> {
        if in_dim != weight.in_dim || batch == 0 {
            return Err(InferError::Dimension("matmul micro incompatible".into()));
        }
        let use_gemm = if self.shared_linear() {
            projection::micro_gemm(batch, in_dim)
        } else {
            batch >= 16 && in_dim.is_multiple_of(64)
        };
        if use_gemm {
            let bf16 =
                self.new_bf16_buffer(checked_len(batch, in_dim, "micro lhs")?, "micro_lhs_bf16")?;
            self.encode_f32_to_bf16(encoder, lhs, &bf16, batch * in_dim)?;
            return self.encode_micro_gemm_bf16(encoder, &bf16, output, batch, in_dim, weight);
        }
        self.encode_micro_dispatch(encoder, lhs, output, batch, in_dim, weight, false)
    }

    /// Micro GEMM on an lhs already in bf16 (`batch >= 16`, `in_dim % 64 == 0`).
    pub(super) fn encode_micro_gemm_bf16(
        &self,
        encoder: impl DispatchEncoder,
        lhs_bf16: &BufferRef,
        output: &BufferRef,
        batch: usize,
        in_dim: usize,
        weight: &MicroWeightBuffers,
    ) -> Result<usize> {
        if in_dim != weight.in_dim || batch < 16 || !in_dim.is_multiple_of(64) {
            return Err(InferError::Dimension("GEMM micro bf16 incompatible".into()));
        }
        self.encode_micro_dispatch(encoder, lhs_bf16, output, batch, in_dim, weight, true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "micro dispatch: buffers, shapes and GEMM choices are explicit"
    )]
    fn encode_micro_dispatch(
        &self,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        output: &BufferRef,
        batch: usize,
        in_dim: usize,
        weight: &MicroWeightBuffers,
        use_gemm: bool,
    ) -> Result<usize> {
        // QMV with four rows per simdgroup: x is read once for four rows,
        // per-row sums unchanged (bit-equal).
        let rows4 = !use_gemm && super::flags::micro_qmv_rows4_enabled();
        let kind = match (use_gemm, rows4) {
            (true, _) => "gemm",
            (false, true) => "qmv4",
            (false, false) => "qmv",
        };
        let name = format!("micro_{kind}_{}", weight.mode.name());
        let pipeline = self.micro_pipeline(&name)?;
        encoder.bind_pipeline(&pipeline)?;
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(&weight.packed), 0);
        encoder.set_buffer(2, Some(&weight.scales), 0);
        encoder.set_buffer(4, Some(output), 0);
        set_u32_bytes(
            &encoder,
            5,
            &[
                checked_u32(batch, "micro M")?,
                checked_u32(weight.out_dim, "micro N")?,
                checked_u32(in_dim, "micro K")?,
            ],
            "micro_dims",
        )?;
        encoder.profile_dispatch();
        if use_gemm {
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    batch.div_ceil(64) as u64,
                    weight.out_dim.div_ceil(64) as u64,
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
        } else {
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    weight.out_dim.div_ceil(if rows4 { 16 } else { 4 }) as u64,
                    batch as u64,
                    1,
                ),
                MTLSize::new(128, 1, 1),
            );
        }
        post_dispatch_barrier(&encoder);
        Ok(weight.out_dim)
    }

    /// True if gate, up and down are micro weights of the same mode eligible for the
    /// fused MLP. The kernel `fast::exp` only reproduces `swiglu_f32` if
    /// the main library is compiled with fast-math.
    pub(super) fn fused_micro_mlp_supported(
        batch: usize,
        in_dim: usize,
        inter_dim: usize,
        [gate, up, down]: [&MicroWeightBuffers; 3],
    ) -> bool {
        super::flags::prefill_fused_mlp_enabled()
            && super::flags::prefill_fused_mlp_micro_enabled()
            && super::flags::metal_fast_math_enabled()
            && batch >= 16
            && in_dim.is_multiple_of(64)
            && inter_dim.is_multiple_of(64)
            && gate.mode == up.mode
            && gate.mode == down.mode
            && [gate, up]
                .iter()
                .all(|w| w.out_dim == inter_dim && w.in_dim == in_dim)
            && down.out_dim == in_dim
            && down.in_dim == inter_dim
    }

    /// `hidden = bf16(silu(lhs·gateᵀ) ⊙ lhs·upᵀ)`, lhs bf16 `[batch, in_dim]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "fused micro MLP: buffers and shapes are explicit"
    )]
    pub(super) fn encode_micro_gate_up_swiglu(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_bf16: &BufferRef,
        gate: &MicroWeightBuffers,
        up: &MicroWeightBuffers,
        hidden_bf16: &BufferRef,
        batch: usize,
        in_dim: usize,
    ) -> Result<()> {
        let pipeline =
            self.micro_pipeline(&format!("micro_gemm_gate_up_swiglu_{}", gate.mode.name()))?;
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(lhs_bf16), 0);
        encoder.set_buffer(1, Some(&gate.packed), 0);
        encoder.set_buffer(2, Some(&gate.scales), 0);
        encoder.set_buffer(3, Some(&up.packed), 0);
        encoder.set_buffer(4, Some(&up.scales), 0);
        encoder.set_buffer(5, Some(hidden_bf16), 0);
        set_u32_bytes(
            encoder,
            6,
            &[
                checked_u32(batch, "micro MLP M")?,
                checked_u32(gate.out_dim, "micro MLP N")?,
                checked_u32(in_dim, "micro MLP K")?,
            ],
            "micro_mlp_dims",
        )?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                batch.div_ceil(64) as u64,
                gate.out_dim.div_ceil(64) as u64,
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, hidden_bf16);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "resident gather with explicit offsets, shapes and scale"
    )]
    pub(super) fn encode_micro_embedding(
        &self,
        encoder: impl DispatchEncoder,
        weight: &MicroWeightBuffers,
        indices: &BufferRef,
        offset: u64,
        output: &BufferRef,
        dim: usize,
        tokens: usize,
        scale: f32,
        recast: bool,
    ) -> Result<()> {
        if dim != weight.in_dim {
            return Err(InferError::Dimension("embedding micro incompatible".into()));
        }
        let pipeline = self.micro_pipeline(&format!("micro_embed_{}", weight.mode.name()))?;
        encoder.bind_pipeline(&pipeline)?;
        encoder.set_buffer(0, Some(&weight.packed), 0);
        encoder.set_buffer(1, Some(&weight.scales), 0);
        encoder.set_buffer(2, Some(indices), offset);
        encoder.set_buffer(3, Some(output), 0);
        set_u32_bytes(
            &encoder,
            4,
            &[
                checked_u32(dim, "micro embedding dim")?,
                checked_u32(weight.out_dim, "micro vocab")?,
            ],
            "micro_embed_dims",
        )?;
        set_f32_bytes(&encoder, 5, &[scale], "micro_embed_scale")?;
        set_u32_bytes(&encoder, 6, &[u32::from(recast)], "micro_embed_recast")?;
        encoder.profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(dim as u64, tokens as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output);
        Ok(())
    }
}
