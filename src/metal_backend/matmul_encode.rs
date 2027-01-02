//! Low-level encoding of the Metal matmuls.

use super::matmul_select::AffineMatmulKernel;
use super::*;

const MATMUL_ROW_TG_WIDTH: u64 = 256;
pub(super) const TILED_U8_LHS: &str = "qmm_na_fused_tiled_lhs_bf16";
const TILED_LOW_BIT_LHS: &str = "qmm_na_fused_tiled_u4_lhs_bf16";
const QB_U8_LHS: &str = "qmm_na_qb_lhs_bf16";

#[cfg(test)]
thread_local! {
    // Skinny dispatches encoded on this thread: the precision tests check
    // that they compare the skinny kernel and not two identical qmv fallbacks.
    pub(super) static SKINNY_DISPATCHES: Cell<usize> = const { Cell::new(0) };
    // qmv-T dispatches encoded on this thread: the strict oracle checks that it
    // compares the qmv-T and not the replicated qmv.
    pub(crate) static QMVT_DISPATCHES: Cell<usize> = const { Cell::new(0) };
}

#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding wrappers: buffers, dimensions and offsets stay explicit"
)]
impl MetalExecutor {
    fn affine_projection_kernel(
        &self,
        weight: &MetalLinearWeightBuffers,
        rows: usize,
        prefer_fast_affine: bool,
    ) -> Option<AffineMatmulKernel> {
        let MetalLinearWeightBuffers::AffineQuantized {
            in_dim,
            out_dim,
            bits,
            group_size,
            packed_offset,
            scales_offset,
            biases_offset,
            ..
        } = *weight
        else {
            return None;
        };
        Some(
            self.select_resident_affine_matmul_kernel(
                rows,
                in_dim,
                out_dim,
                group_size,
                bits,
                prefer_fast_affine,
            )
            .with_offsets(packed_offset, scales_offset, biases_offset),
        )
    }

    /// Cache key of the bf16 conversion a resident affine
    /// projection would allocate under the current matmul selection.
    pub(crate) fn affine_lhs_scratch_key(
        &self,
        weight: &MetalLinearWeightBuffers,
        rows: usize,
        prefer_fast_affine: bool,
    ) -> Option<ScratchBufferKey> {
        let in_dim = self.linear_weight_in_dim(weight);
        let label = match self.affine_projection_kernel(weight, rows, prefer_fast_affine)? {
            AffineMatmulKernel::QmmNaFusedTiledU8 => TILED_U8_LHS,
            AffineMatmulKernel::QmmNaFusedTiledU4
                if in_dim.min(self.linear_weight_out_dim(weight)) >= QMM_NA_U4_DEFAULT_MIN_DIM =>
            {
                TILED_LOW_BIT_LHS
            }
            AffineMatmulKernel::QmmNaFusedTiledU4Align64
            | AffineMatmulKernel::QmmNaFusedTiledUb => TILED_LOW_BIT_LHS,
            AffineMatmulKernel::QmmNaU8Gs128 => QB_U8_LHS,
            _ => return None,
        };
        Some(ScratchBufferKey::current(
            label,
            rows.saturating_mul(in_dim),
            MetalBufferElement::Bf16,
        ))
    }

    /// All projections read the same unchanged f32 rows. The tiled u8 gs64
    /// kernel accepts the prepared bf16 input with the common tiled bindings.
    pub(crate) fn encode_shared_input_projections<'a>(
        &self,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        rows: usize,
        in_dim: usize,
        projections: impl Iterator<Item = (&'a MetalLinearWeightBuffers, &'a BufferRef)>,
    ) -> Result<()> {
        self.encode_shared_projections_with_mirror(encoder, input, rows, in_dim, None, projections)
    }

    pub(crate) fn encode_shared_projections_with_mirror<'a>(
        &self,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        rows: usize,
        in_dim: usize,
        mirror: Option<&Buffer>,
        projections: impl Iterator<Item = (&'a MetalLinearWeightBuffers, &'a BufferRef)>,
    ) -> Result<()> {
        let mut prepared = LinearNaxInput::with_mirror(input, rows, in_dim, mirror);
        for (weight, output) in projections {
            match (weight, self.na_gemm_coop_qb_tiled.as_ref()) {
                (
                    MetalLinearWeightBuffers::AffineQuantized {
                        packed,
                        packed_offset,
                        scales,
                        scales_offset,
                        biases,
                        biases_offset,
                        in_dim: weight_in,
                        out_dim,
                        group_size: FAST_QMV_GROUP_SIZE,
                        ..
                    },
                    Some(pso),
                ) if *weight_in == in_dim
                    && self.affine_projection_kernel(weight, rows, true)
                        == Some(AffineMatmulKernel::QmmNaFusedTiledU8) =>
                {
                    let lhs = prepared.bf16_input(self, encoder)?;
                    self.dispatch_affine_qmm_na_tiled_gs64(
                        encoder,
                        pso,
                        lhs,
                        packed,
                        *packed_offset,
                        scales,
                        *scales_offset,
                        biases,
                        *biases_offset,
                        output,
                        rows,
                        in_dim,
                        *out_dim,
                        "gemm_nax_coop_qb_tiled",
                        "qmm_na_fused_tiled_u8_gs64",
                        8,
                    )?;
                }
                _ => {
                    self.encode_matmul_weight_buffers(
                        encoder, input, rows, in_dim, weight, output, true,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn qmm_na_fused_tiled_available(&self, group_size: usize) -> bool {
        match group_size {
            FAST_QMV_GROUP_SIZE => self.na_gemm_coop_qb_tiled.is_some(),
            QMM_NA_GS128_GROUP_SIZE => self.na_gemm_coop_qb_tiled_gs128.is_some(),
            _ => false,
        }
    }

    pub(super) fn qmm_na_fused_tiled_u4_available(&self, group_size: usize) -> bool {
        group_size == FAST_QMV_GROUP_SIZE && self.na_gemm_coop_qb_tiled_u4.is_some()
    }

    pub(super) fn qmm_na_fused_tiled_u4_align64_available(&self, group_size: usize) -> bool {
        group_size == FAST_QMV_GROUP_SIZE && self.na_gemm_coop_qb_tiled_u4_align64.is_some()
    }

    pub(super) fn qmm_skinny_available(&self, bits: usize) -> bool {
        self.qmm_skinny_pipeline(bits).is_some()
    }

    /// u2 and u3 only have the x2 variant (q exact in bf16, A hi+lo): the
    /// bf16 scope of the DFlash drafter and the x3 choice only concern u4.
    fn qmm_skinny_pipeline(&self, bits: usize) -> Option<&ComputePipelineState> {
        match (bits, qmm_skinny_kernel()) {
            (2, _) => self.na_gemm_skinny_u2_x2.as_ref(),
            (3, _) => self.na_gemm_skinny_u3_x2.as_ref(),
            (4, SkinnyKernel::Bf16) => self.na_gemm_skinny_u4.as_ref(),
            (4, SkinnyKernel::X3) => self.na_gemm_skinny_u4_x3.as_ref(),
            (4, SkinnyKernel::X2) => self.na_gemm_skinny_u4_x2.as_ref(),
            _ => None,
        }
    }

    /// qmv-T pipeline `name`, created on first request: only the strict mode
    /// uses them, so startup pays for none.
    pub(super) fn qmvt_pipeline(&self, name: &str) -> Result<ComputePipelineState> {
        let mut cache = self
            .qmvt_pipelines
            .lock()
            .map_err(|_| InferError::Metal(format!("qmv-T pipeline cache poisoned: {name}")))?;
        if let Some(pipeline) = cache.get(name) {
            return Ok(pipeline.clone());
        }
        let pipeline = super::pipelines::pipeline(&self.library, &self.device, name)?;
        cache.insert(name.to_string(), pipeline.clone());
        Ok(pipeline)
    }

    /// Exact qmv-T u4 gs64 of the strict mode (see [`can_use_qmvt_buffers`]).
    /// Short `in_dim` (gate, up, qkv at 5120): `xt`/`sum` prepared once in
    /// device memory then read by all tiles (fastest variant at
    /// 5120, 0.251 ms against 0.279 in threadgroup on gate R = 9). Long `in_dim`
    /// (down at 17408): per-threadgroup preparation, S = 8 (0.284 ms against
    /// 0.386 in device). Outputs of at least 65536 (lm_head 248320×5120):
    /// threadgroup S = 16 (3.9 ms against 4.2 in device). R = 16: device only.
    pub(super) fn encode_affine_qmvt_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed: &BufferRef,
        packed_offset: NSUInteger,
        scales: &BufferRef,
        scales_offset: NSUInteger,
        biases: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        /// Beyond this, `xt` overflows the cache and per-threadgroup preparation wins.
        const QMVT_DEVICE_MAX_IN_DIM: usize = 8192;
        /// From this output width (lm_head), S = 16 and threadgroup.
        const QMVT_WIDE_OUT_DIM: usize = 65536;
        /// Beyond this, `xt` in threadgroup memory (R × 2176 bytes) exceeds 32 KB:
        /// device-only variant.
        const QMVT_TG_MAX_BATCH: usize = 15;
        let dims = [
            checked_u32(out_dim, "qmvt out_dim")?,
            checked_u32(in_dim, "qmvt in_dim")?,
            checked_u32(packed_cols, "qmvt packed_cols")?,
            checked_u32(groups, "qmvt groups")?,
        ];
        let set_weights = |encoder: &ComputeCommandEncoderRef| -> Result<()> {
            encoder.set_buffer(1, Some(packed), packed_offset);
            encoder.set_buffer(2, Some(scales), scales_offset);
            encoder.set_buffer(3, Some(biases), biases_offset);
            encoder.set_buffer(4, Some(output_buffer), 0);
            set_u32_bytes(encoder, 5, &dims, "qmvt_dims")
        };
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path("qmvt_u4_gs64_f32", batch, out_dim, in_dim));
        #[cfg(test)]
        QMVT_DISPATCHES.with(|count| count.set(count.get() + 1));
        if batch > QMVT_TG_MAX_BATCH
            || (in_dim <= QMVT_DEVICE_MAX_IN_DIM && out_dim < QMVT_WIDE_OUT_DIM)
        {
            let lanes = batch * in_dim / 16;
            let xt = self.scratch_buffer_with_options(
                batch * in_dim,
                MetalBufferElement::F32,
                "qmvt_xt",
                scratch_resource_options(),
            )?;
            let sums = self.scratch_buffer_with_options(
                lanes,
                MetalBufferElement::F32,
                "qmvt_sums",
                scratch_resource_options(),
            )?;
            let prep = self.qmvt_pipeline("affine_qmvt_prep_u4_gs64_f32")?;
            // NOTE: `SARAGOSSA_RUST_QMVT_PREP_REPEAT` (measurement only) replays the
            // idempotent preparation: its overhead gives the cost of prep + barrier.
            for _ in 0..super::flags::qmvt_prep_repeat() {
                encoder.bind_pipeline(&prep)?;
                encoder.set_buffer(0, Some(lhs_buffer), 0);
                encoder.set_buffer(1, Some(&xt), 0);
                encoder.set_buffer(2, Some(&sums), 0);
                set_u32_bytes(
                    &encoder,
                    3,
                    &[
                        checked_u32(in_dim, "qmvt in_dim")?,
                        checked_u32(batch, "qmvt batch")?,
                    ],
                    "qmvt_prep_shape",
                )?;
                encoder.profile_dispatch();
                encoder.dispatch_thread_groups(
                    MTLSize::new(
                        checked_nsuint(lanes.div_ceil(256), "qmvt prep groups")?,
                        1,
                        1,
                    ),
                    MTLSize::new(256, 1, 1),
                );
                post_dispatch_barrier(&encoder);
            }
            let main = self.qmvt_pipeline(&format!("affine_qmvt_dev_u4_gs64_f32_r{batch}"))?;
            encoder.bind_pipeline(&main)?;
            encoder.set_buffer(0, Some(&xt), 0);
            set_weights(&encoder)?;
            encoder.set_buffer(6, Some(&sums), 0);
            encoder.profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(1, checked_nsuint(out_dim / 4, "qmvt out tiles")?, 1),
                MTLSize::new(64, 1, 1),
            );
            // Full barrier: the prep of the next matmul rewrites `xt`.
            post_dispatch_barrier(&encoder);
            return Ok(());
        }
        let simdgroups = if out_dim >= QMVT_WIDE_OUT_DIM { 16 } else { 8 };
        let main = self.qmvt_pipeline(&format!(
            "affine_qmvt_tg_u4_gs64_f32_r{batch}_s{simdgroups}"
        ))?;
        encoder.bind_pipeline(&main)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        set_weights(&encoder)?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim / (2 * simdgroups), "qmvt out tiles")?,
                1,
            ),
            MTLSize::new(checked_nsuint(32 * simdgroups, "qmvt threads")?, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmm_skinny_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed: &BufferRef,
        packed_offset: NSUInteger,
        scales: &BufferRef,
        scales_offset: NSUInteger,
        biases: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmm skinny out_dim")?,
            checked_u32(in_dim, "qmm skinny in_dim")?,
            checked_u32(packed_cols, "qmm skinny packed_cols")?,
            checked_u32(groups, "qmm skinny groups")?,
        ];
        let batch_u32 = [checked_u32(batch, "qmm skinny batch")?];
        // The selector guarantees K % 512 == 0: packed_cols = K·bits/32 is exact.
        let bits = packed_cols * 32 / in_dim.max(1);
        let pso = self
            .qmm_skinny_pipeline(bits)
            .ok_or_else(|| InferError::Config("qmm skinny NA indisponible".into()))?;
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), packed_offset);
        encoder.set_buffer(2, Some(scales), scales_offset);
        encoder.set_buffer(3, Some(biases), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &dims, "qmm_skinny_dims")?;
        set_u32_bytes(&encoder, 6, &batch_u32, "qmm_skinny_batch")?;
        let (profile_name, kernel_name) = match bits {
            2 => ("qmm_skinny_u2_gs64", "qmm_skinny_u2_gs64_f32"),
            3 => ("qmm_skinny_u3_gs64", "qmm_skinny_u3_gs64_f32"),
            _ => ("qmm_skinny_u4_gs64", "qmm_skinny_u4_gs64_f32"),
        };
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                profile_name,
                batch,
                in_dim,
                out_dim,
                FAST_QMV_GROUP_SIZE,
                bits,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Nax);
        encoder.observe(|| trace_dispatch_path(kernel_name, batch, out_dim, in_dim));
        #[cfg(test)]
        SKINNY_DISPATCHES.with(|count| count.set(count.get() + 1));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim / 32, "qmm skinny out tiles")?,
                checked_nsuint(batch.div_ceil(16), "qmm skinny row tiles")?,
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused-tiled NA kernel: buffers, dimensions and group_size explicit"
    )]
    pub(super) fn encode_affine_qmm_na_fused_tiled_u8_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        group_size: usize,
    ) -> Result<()> {
        if !out_dim.is_multiple_of(64) {
            return Err(InferError::Dimension(format!(
                "qmm na fused-tiled expects out_dim%64=0, got batch={batch} out_dim={out_dim}"
            )));
        }
        let (pso, label, profile_label) = match group_size {
            FAST_QMV_GROUP_SIZE => (
                self.na_gemm_coop_qb_tiled.as_ref(),
                "gemm_nax_coop_qb_tiled",
                "qmm_na_fused_tiled_u8_gs64",
            ),
            QMM_NA_GS128_GROUP_SIZE => (
                self.na_gemm_coop_qb_tiled_gs128.as_ref(),
                "gemm_nax_coop_qb_tiled_gs128",
                "qmm_na_fused_tiled_u8_gs128",
            ),
            other => {
                return Err(InferError::Dimension(format!(
                    "qmm na fused-tiled group_size not supported {other}"
                )));
            }
        };
        let pso = pso.ok_or_else(|| InferError::Config(format!("{label}: NA indisponible")))?;
        let lhs_len = checked_len(batch, in_dim, "qmm na fused-tiled lhs")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, TILED_U8_LHS)?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        if self.try_dispatch_u8_loader(
            encoder,
            &lhs_bf16,
            &super::matmul_u8::U8TiledWeight {
                packed: packed_buffer,
                scales: scales_buffer,
                biases: biases_buffer,
                offsets: [packed_offset, scales_offset, biases_offset],
                n: out_dim,
                k: in_dim,
                gs: group_size,
            },
            output_buffer,
            batch,
        )? {
            return Ok(());
        }
        // `uint3` takes 16 bytes in MSL: Metal validation rejects 12.
        let mnk = [
            checked_u32(batch, "qmm na fused-tiled batch")?,
            checked_u32(out_dim, "qmm na fused-tiled out_dim")?,
            checked_u32(in_dim, "qmm na fused-tiled in_dim")?,
            0,
        ];
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(&lhs_bf16), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        encoder.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                profile_label,
                batch,
                in_dim,
                out_dim,
                group_size,
                8,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Nax);
        encoder.observe(|| trace_dispatch_path(label, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        let width = pso.thread_execution_width().max(1);
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(64), "qmm na fused-tiled batch tiles")?,
                checked_nsuint(out_dim / 64, "qmm na fused-tiled out tiles")?,
                1,
            ),
            MTLSize::new(width * 4, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmm_na_fused_tiled_u4_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        // Below the default floor (shapes that only flint, the Qwen MoE and
        // the k/v weights of a dense Qwen open), bf16×3/×4 reads the f32 lhs directly: no
        // prior bf16 conversion.
        if in_dim.min(out_dim) < QMM_NA_U4_DEFAULT_MIN_DIM {
            if !out_dim.is_multiple_of(64) {
                return Err(InferError::Dimension(format!(
                    "qmm na tiled u4 x3 expects out_dim%64=0, got out_dim={out_dim}"
                )));
            }
            let (pso, name) = if self.qmm_na_u4_x4 {
                (
                    self.na_gemm_coop_qb_tiled_u4_x4.as_ref(),
                    "gemm_nax_coop_qb_tiled_u4_x4",
                )
            } else {
                (
                    self.na_gemm_coop_qb_tiled_u4_x3.as_ref(),
                    "gemm_nax_coop_qb_tiled_u4_x3",
                )
            };
            let pso = pso.ok_or_else(|| InferError::Config(format!("{name}: NA indisponible")))?;
            #[cfg(test)]
            super::flags::count_qmm_na_u4_x3_dispatch();
            return self.dispatch_affine_qmm_na_tiled_gs64(
                encoder,
                pso,
                lhs_buffer,
                packed_buffer,
                packed_offset,
                scales_buffer,
                scales_offset,
                biases_buffer,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                "gemm_nax_coop_qb_tiled_u4_x3",
                "qmm_na_fused_tiled_u4_x3_gs64",
                4,
            );
        }
        self.encode_affine_qmm_na_fused_tiled_u4_pipeline(
            encoder,
            lhs_buffer,
            packed_buffer,
            packed_offset,
            scales_buffer,
            scales_offset,
            biases_buffer,
            biases_offset,
            output_buffer,
            batch,
            in_dim,
            out_dim,
            self.na_gemm_coop_qb_tiled_u4.as_ref(),
            "gemm_nax_coop_qb_tiled_u4",
            "qmm_na_fused_tiled_u4_gs64",
            4,
        )
    }

    /// Pipeline of the tiled u3/u5/u6 GEMM, `None` outside these widths or without NA.
    pub(super) fn qmm_na_fused_tiled_ub_pipeline(
        &self,
        bits: usize,
    ) -> Option<(&ComputePipelineState, &'static str, &'static str)> {
        let (pso, label, profile_label) = match bits {
            3 => (
                &self.na_gemm_coop_qb_tiled_u3,
                "gemm_nax_coop_qb_tiled_u3",
                "qmm_na_fused_tiled_u3_gs64",
            ),
            5 => (
                &self.na_gemm_coop_qb_tiled_u5,
                "gemm_nax_coop_qb_tiled_u5",
                "qmm_na_fused_tiled_u5_gs64",
            ),
            6 => (
                &self.na_gemm_coop_qb_tiled_u6,
                "gemm_nax_coop_qb_tiled_u6",
                "qmm_na_fused_tiled_u6_gs64",
            ),
            _ => return None,
        };
        pso.as_ref().map(|pso| (pso, label, profile_label))
    }

    pub(super) fn encode_affine_qmm_na_fused_tiled_ub_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        bits: usize,
    ) -> Result<()> {
        let (pso, label, profile_label) = self
            .qmm_na_fused_tiled_ub_pipeline(bits)
            .ok_or_else(|| InferError::Config(format!("tiled GEMM u{bits}: NA unavailable")))?;
        self.encode_affine_qmm_na_fused_tiled_u4_pipeline(
            encoder,
            lhs_buffer,
            packed_buffer,
            packed_offset,
            scales_buffer,
            scales_offset,
            biases_buffer,
            biases_offset,
            output_buffer,
            batch,
            in_dim,
            out_dim,
            Some(pso),
            label,
            profile_label,
            bits,
        )
    }

    pub(super) fn encode_affine_qmm_na_fused_tiled_u4_align64_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        self.encode_affine_qmm_na_fused_tiled_u4_pipeline(
            encoder,
            lhs_buffer,
            packed_buffer,
            packed_offset,
            scales_buffer,
            scales_offset,
            biases_buffer,
            biases_offset,
            output_buffer,
            batch,
            in_dim,
            out_dim,
            self.na_gemm_coop_qb_tiled_u4_align64.as_ref(),
            "gemm_nax_coop_qb_tiled_u4_align64",
            "qmm_na_fused_tiled_u4_align64_gs64",
            4,
        )
    }

    /// True when gate, up and down are u4 gs64 weights eligible for the NA
    /// tiled GEMM (same predicate as the resident selection) and the
    /// fused gate+up+SwiGLU kernel is available and enabled. Shapes below the
    /// default floor are excluded: the fused kernel rounds A and H
    /// to bf16, and those shapes go through the unfused bf16×3.
    pub(crate) fn fused_dense_mlp_supported(
        &self,
        batch: usize,
        in_dim: usize,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        down: &MetalLinearWeightBuffers,
        inter_dim: usize,
    ) -> bool {
        if let (
            MetalLinearWeightBuffers::MicroScaled(g),
            MetalLinearWeightBuffers::MicroScaled(u),
            MetalLinearWeightBuffers::MicroScaled(d),
        ) = (gate, up, down)
        {
            return Self::fused_micro_mlp_supported(batch, in_dim, inter_dim, [g, u, d]);
        }
        if let (
            MetalLinearWeightBuffers::DenseBf16 {
                out_dim: gate_out,
                in_dim: gate_in,
                ..
            },
            MetalLinearWeightBuffers::DenseBf16 {
                out_dim: up_out,
                in_dim: up_in,
                ..
            },
            MetalLinearWeightBuffers::DenseBf16 {
                out_dim: down_out,
                in_dim: down_in,
                ..
            },
        ) = (gate, up, down)
        {
            // Same X1 GEMMs as the separate passes: bit equality depends on it.
            return crate::runtime_flags::dense_bf16_fused_mlp_enabled()
                && self.na_gemm_bf16_nt_gate_up_swiglu.is_some()
                && self.na_gemm_bf16_nt_bn128.is_some()
                && (*gate_out, *gate_in) == (inter_dim, in_dim)
                && (*up_out, *up_in) == (inter_dim, in_dim)
                && (*down_out, *down_in) == (in_dim, inter_dim)
                && super::matmul::uses_dense_bf16_gemm_x1(batch, in_dim, inter_dim)
                && super::matmul::uses_dense_bf16_gemm_x1(batch, inter_dim, in_dim);
        }
        // Offset views (mmap weights, sub-views) pass if their offsets
        // respect the alignment of the tiled kernels; the three dispatches
        // each bind their own offsets.
        let u4_gs64 = |weight: &MetalLinearWeightBuffers, expect_in: usize, expect_out: usize| {
            matches!(
                weight,
                MetalLinearWeightBuffers::AffineQuantized {
                    out_dim,
                    in_dim: weight_in,
                    group_size,
                    bits,
                    packed_offset,
                    scales_offset,
                    biases_offset,
                    ..
                } if *out_dim == expect_out
                    && *weight_in == expect_in
                    && *group_size == FAST_QMV_GROUP_SIZE
                    && *bits == FAST_QMV_BITS
                    && AffineMatmulKernel::QmmNaFusedTiledU4.supports_offsets(
                        *packed_offset,
                        *scales_offset,
                        *biases_offset,
                    )
            )
        };
        super::flags::prefill_fused_mlp_enabled()
            && in_dim.min(inter_dim) >= QMM_NA_U4_DEFAULT_MIN_DIM
            && self.na_gemm_coop_qb_tiled_u4_gate_up_swiglu.is_some()
            && self.qmm_na_fused_tiled_u4_available(FAST_QMV_GROUP_SIZE)
            && u4_gs64(gate, in_dim, inter_dim)
            && u4_gs64(up, in_dim, inter_dim)
            && u4_gs64(down, inter_dim, in_dim)
            && can_use_qmm_na_fused_tiled_u4_buffers(
                batch,
                in_dim,
                inter_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_BITS,
                self.qmm_na_u4_min_dim(),
            )
            && can_use_qmm_na_fused_tiled_u4_buffers(
                batch,
                inter_dim,
                in_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_BITS,
                self.qmm_na_u4_min_dim(),
            )
    }

    /// Fused dense MLP: `out = down(swiglu(gate(x), up(x)))` in two
    /// NA dispatches, H in private bf16 without an intermediate f32 output. The caller
    /// decides via [`Self::fused_dense_mlp_supported`]; the resident prefill does so
    /// at scratch allocation, which then has no gate/up/hidden buffers.
    pub(crate) fn encode_fused_dense_mlp(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        down: &MetalLinearWeightBuffers,
        inter_dim: usize,
        output_buffer: &BufferRef,
    ) -> Result<()> {
        type Quant<'a> = (&'a Buffer, u64, &'a Buffer, u64, &'a Buffer, u64);
        fn quant<'a>(weight: &'a MetalLinearWeightBuffers, name: &str) -> Result<Quant<'a>> {
            match weight {
                MetalLinearWeightBuffers::AffineQuantized {
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    ..
                } => Ok((
                    packed,
                    *packed_offset,
                    scales,
                    *scales_offset,
                    biases,
                    *biases_offset,
                )),
                MetalLinearWeightBuffers::MicroScaled(_)
                | MetalLinearWeightBuffers::Dense { .. }
                | MetalLinearWeightBuffers::DenseBf16 { .. } => Err(InferError::Config(format!(
                    "fused MLP: {name} is not quantized"
                ))),
            }
        }
        if let (
            MetalLinearWeightBuffers::MicroScaled(g),
            MetalLinearWeightBuffers::MicroScaled(u),
            MetalLinearWeightBuffers::MicroScaled(d),
        ) = (gate, up, down)
        {
            if !Self::fused_micro_mlp_supported(batch, in_dim, inter_dim, [g, u, d]) {
                return Err(InferError::Config(
                    "fused micro MLP: weights or dimensions outside the predicate".into(),
                ));
            }
            let lhs_bf16 = self.private_bf16_buffer(
                checked_len(batch, in_dim, "MLP micro lhs")?,
                "fused_mlp_lhs_bf16",
            )?;
            let hidden_bf16 = self.private_bf16_buffer(
                checked_len(batch, inter_dim, "MLP micro hidden")?,
                "fused_mlp_hidden_bf16",
            )?;
            self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, batch * in_dim)?;
            self.encode_micro_gate_up_swiglu(
                encoder,
                &lhs_bf16,
                g,
                u,
                &hidden_bf16,
                batch,
                in_dim,
            )?;
            self.encode_micro_gemm_bf16(encoder, &hidden_bf16, output_buffer, batch, inter_dim, d)?;
            return Ok(());
        }
        if let (
            MetalLinearWeightBuffers::DenseBf16 { rhs: g, .. },
            MetalLinearWeightBuffers::DenseBf16 { rhs: u, .. },
            MetalLinearWeightBuffers::DenseBf16 { rhs: d, .. },
        ) = (gate, up, down)
        {
            return self.encode_fused_dense_bf16_mlp(
                encoder,
                lhs_buffer,
                batch,
                in_dim,
                [gate, up, down],
                [g, u, d],
                inter_dim,
                output_buffer,
            );
        }
        let (gp, gpo, gs, gso, gb, gbo) = quant(gate, "gate_proj")?;
        let (up_p, upo, us, uso, ub, ubo) = quant(up, "up_proj")?;
        let (dp, dpo, ds, dso, db, dbo) = quant(down, "down_proj")?;
        // The decision predicate is re-evaluated by the encoder itself, before any
        // dispatch: a truncated grid (dimension not a multiple of 64), a pooled
        // weight (non-zero offset) or a u8/gs32 read as u4 gs64 would give a
        // wrong result without an error. Same arguments as at scratch allocation.
        if !self.fused_dense_mlp_supported(batch, in_dim, gate, up, down, inter_dim) {
            return Err(InferError::Config(
                "fused MLP: weights or dimensions outside the fused_dense_mlp_supported predicate"
                    .into(),
            ));
        }
        let pso = self
            .na_gemm_coop_qb_tiled_u4_gate_up_swiglu
            .as_ref()
            .ok_or_else(|| InferError::Config("fused MLP: NA kernel unavailable".into()))?;
        let down_pso = self
            .na_gemm_coop_qb_tiled_u4
            .as_ref()
            .ok_or_else(|| InferError::Config("fused MLP: NA GEMM unavailable".into()))?;
        let lhs_len = checked_len(batch, in_dim, "fused MLP lhs")?;
        let hidden_len = checked_len(batch, inter_dim, "fused MLP hidden")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, "fused_mlp_lhs_bf16")?;
        let hidden_bf16 = self.private_bf16_buffer(hidden_len, "fused_mlp_hidden_bf16")?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        let mnk = [
            checked_u32(batch, "fused MLP batch")?,
            checked_u32(inter_dim, "fused MLP inter_dim")?,
            checked_u32(in_dim, "fused MLP in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(&lhs_bf16), 0);
        encoder.set_buffer(1, Some(gp), gpo);
        encoder.set_buffer(2, Some(gs), gso);
        encoder.set_buffer(3, Some(gb), gbo);
        encoder.set_buffer(4, Some(up_p), upo);
        encoder.set_buffer(5, Some(us), uso);
        encoder.set_buffer(6, Some(ub), ubo);
        encoder.set_buffer(7, Some(&hidden_bf16), 0);
        encoder.set_bytes(8, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        profile_dispatch_shape(DispatchProfileShape::matmul(
            "qmm_na_fused_tiled_u4_gate_up_swiglu_gs64",
            batch,
            in_dim,
            inter_dim,
            FAST_QMV_GROUP_SIZE,
            4,
        ));
        crate::chrome_trace::paths::Choice::Nax.record();
        trace_dispatch_path(
            "gemm_nax_coop_qb_tiled_u4_gate_up_swiglu",
            batch,
            inter_dim,
            in_dim,
        );
        profile_dispatch();
        let width = pso.thread_execution_width().max(1);
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(64), "fused MLP batch tiles")?,
                checked_nsuint(inter_dim / 64, "fused MLP inter tiles")?,
                1,
            ),
            MTLSize::new(width * 4, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, &hidden_bf16);
        self.dispatch_affine_qmm_na_tiled_gs64(
            encoder,
            down_pso,
            &hidden_bf16,
            dp,
            dpo,
            ds,
            dso,
            db,
            dbo,
            output_buffer,
            batch,
            inter_dim,
            in_dim,
            "gemm_nax_coop_qb_tiled_u4",
            "qmm_na_fused_tiled_u4_gs64",
            4,
        )
    }

    /// Fused dense bf16 MLP: x rounded once to bf16, gate+up+SwiGLU in
    /// one dispatch into bf16 H, then the X1 down on H. Same rounding as the
    /// separate X1 passes, up to `f32_to_bf16(swiglu_f32(g, u))`, bit-equal.
    fn encode_fused_dense_bf16_mlp(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        [gate, up, down]: [&MetalLinearWeightBuffers; 3],
        [g, u, d]: [&Buffer; 3],
        inter_dim: usize,
        output_buffer: &BufferRef,
    ) -> Result<()> {
        if !self.fused_dense_mlp_supported(batch, in_dim, gate, up, down, inter_dim) {
            return Err(InferError::Config(
                "fused bf16 MLP: weights or dimensions outside the predicate".into(),
            ));
        }
        let (Some(pso), Some(down_pso)) = (
            self.na_gemm_bf16_nt_gate_up_swiglu.as_ref(),
            self.na_gemm_bf16_nt_bn128.as_ref(),
        ) else {
            return Err(InferError::Config(
                "fused bf16 MLP: NA kernel unavailable".into(),
            ));
        };
        let lhs_len = checked_len(batch, in_dim, "fused bf16 MLP lhs")?;
        let hidden_len = checked_len(batch, inter_dim, "fused bf16 MLP hidden")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, "fused_mlp_lhs_bf16")?;
        let hidden_bf16 = self.private_bf16_buffer(hidden_len, "fused_mlp_hidden_bf16")?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        let mnk = [
            checked_u32(batch, "fused bf16 MLP batch")?,
            checked_u32(inter_dim, "fused bf16 MLP inter_dim")?,
            checked_u32(in_dim, "fused bf16 MLP in_dim")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(&lhs_bf16), 0);
        encoder.set_buffer(1, Some(g), 0);
        encoder.set_buffer(2, Some(u), 0);
        encoder.set_buffer(3, Some(&hidden_bf16), 0);
        encoder.set_bytes(4, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        crate::chrome_trace::paths::Choice::Nax.record();
        trace_dispatch_path("gemm_nax_bf16_nt_gate_up_swiglu", batch, inter_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(inter_dim / 128, "fused bf16 MLP inter tiles")?,
                checked_nsuint(batch.div_ceil(64), "fused bf16 MLP batch tiles")?,
                1,
            ),
            MTLSize::new(pso.thread_execution_width().max(1) * 8, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, &hidden_bf16);
        self.dispatch_dense_bf16_gemm_x1(
            encoder,
            down_pso,
            &hidden_bf16,
            d,
            output_buffer,
            batch,
            in_dim,
            inter_dim,
        )
    }

    fn encode_affine_qmm_na_fused_tiled_u4_pipeline(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        pipeline: Option<&ComputePipelineState>,
        label: &'static str,
        profile_label: &'static str,
        bits: usize,
    ) -> Result<()> {
        if !out_dim.is_multiple_of(64) {
            return Err(InferError::Dimension(format!(
                "qmm na fused-tiled u4 expects out_dim%64=0, got batch={batch} out_dim={out_dim}"
            )));
        }
        let pso =
            pipeline.ok_or_else(|| InferError::Config(format!("{label}: NA indisponible")))?;
        let lhs_len = checked_len(batch, in_dim, "qmm na fused-tiled u4 lhs")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, TILED_LOW_BIT_LHS)?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        self.dispatch_affine_qmm_na_tiled_gs64(
            encoder,
            pso,
            &lhs_bf16,
            packed_buffer,
            packed_offset,
            scales_buffer,
            scales_offset,
            biases_buffer,
            biases_offset,
            output_buffer,
            batch,
            in_dim,
            out_dim,
            label,
            profile_label,
            bits,
        )
    }

    /// Tiled gs64 GEMM with its prepared input (f32 for the u4 x3/x4 variants).
    pub(super) fn dispatch_affine_qmm_na_tiled_gs64(
        &self,
        encoder: impl DispatchEncoder,
        pso: &ComputePipelineState,
        lhs_bf16: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        label: &'static str,
        profile_label: &'static str,
        bits: usize,
    ) -> Result<()> {
        if bits == 8
            && self.try_dispatch_u8_loader(
                encoder,
                lhs_bf16,
                &super::matmul_u8::U8TiledWeight {
                    packed: packed_buffer,
                    scales: scales_buffer,
                    biases: biases_buffer,
                    offsets: [packed_offset, scales_offset, biases_offset],
                    n: out_dim,
                    k: in_dim,
                    gs: FAST_QMV_GROUP_SIZE,
                },
                output_buffer,
                batch,
            )?
        {
            return Ok(());
        }
        let mnk = [
            checked_u32(batch, "qmm na fused-tiled u4 batch")?,
            checked_u32(out_dim, "qmm na fused-tiled u4 out_dim")?,
            checked_u32(in_dim, "qmm na fused-tiled u4 in_dim")?,
            0,
        ];
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(lhs_bf16), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        encoder.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                profile_label,
                batch,
                in_dim,
                out_dim,
                FAST_QMV_GROUP_SIZE,
                bits,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Nax);
        encoder.observe(|| trace_dispatch_path(label, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        let width = pso.thread_execution_width().max(1);
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(64), "qmm na fused-tiled u4 batch tiles")?,
                checked_nsuint(out_dim / 64, "qmm na fused-tiled u4 out tiles")?,
                1,
            ),
            MTLSize::new(width * 4, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantized NA kernel: buffers, dimensions and group_size explicit"
    )]
    pub(super) fn encode_affine_qmm_na_qb_u8_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        group_size: usize,
    ) -> Result<()> {
        if !out_dim.is_multiple_of(32) {
            return Err(InferError::Dimension(format!(
                "qmm na qb expects out_dim%32=0, got batch={batch} out_dim={out_dim}"
            )));
        }
        let (pso, label) = match group_size {
            FAST_QMV_GROUP_SIZE => (self.na_gemm_coop_qb.as_ref(), "gemm_nax_coop_qb"),
            QMM_NA_GS128_GROUP_SIZE => (
                self.na_gemm_coop_qb_gs128.as_ref(),
                "gemm_nax_coop_qb_gs128",
            ),
            other => {
                return Err(InferError::Dimension(format!(
                    "qmm na qb group_size not supported {other}"
                )));
            }
        };
        let pso = pso.ok_or_else(|| InferError::Config(format!("{label}: NA indisponible")))?;
        let lhs_len = checked_len(batch, in_dim, "qmm na qb lhs")?;
        let lhs_bf16 = self.private_bf16_buffer(lhs_len, QB_U8_LHS)?;
        self.encode_f32_to_bf16(encoder, lhs_buffer, &lhs_bf16, lhs_len)?;
        let mnk = [
            checked_u32(batch, "qmm na qb batch")?,
            checked_u32(out_dim, "qmm na qb out_dim")?,
            checked_u32(in_dim, "qmm na qb in_dim")?,
            0,
        ];
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(&lhs_bf16), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        encoder.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                if group_size == QMM_NA_GS128_GROUP_SIZE {
                    "qmm_na_qb_u8_gs128"
                } else {
                    "qmm_na_qb_u8_gs64"
                },
                batch,
                in_dim,
                out_dim,
                group_size,
                8,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Nax);
        encoder.observe(|| trace_dispatch_path(label, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(16), "qmm na qb batch tiles")?,
                checked_nsuint(out_dim / 32, "qmm na qb out tiles")?,
                1,
            ),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_one_u8_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            1,
            checked_u32(in_dim, "qmv one u8 in_dim")?,
            checked_u32(packed_cols, "qmv one u8 packed_cols")?,
            checked_u32(groups, "qmv one u8 groups")?,
        ];
        encoder.bind_pipeline(&self.affine_qmv_one_fast_u8_gs64_f32)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &dims, "qmv_one_u8_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                "affine_qmv_one_u8_gs64",
                batch,
                in_dim,
                1,
                FAST_QMV_GROUP_SIZE,
                8,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder
            .observe(|| trace_dispatch_path("affine_qmv_one_fast_u8_gs64_f32", batch, 1, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(batch, "qmv one u8 batch")?, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_u2_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmv u2 out_dim")?,
            checked_u32(in_dim, "qmv u2 in_dim")?,
            checked_u32(packed_cols, "qmv u2 packed_cols")?,
            checked_u32(groups, "qmv u2 groups")?,
        ];
        encoder.bind_pipeline(&self.affine_qmv_fast_aligned_u2_gs64_f32)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &dims, "qmv_u2_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                "affine_qmv_u2_aligned_gs64",
                batch,
                in_dim,
                out_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_U2_BITS,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| {
            trace_dispatch_path(
                "affine_qmv_fast_aligned_u2_gs64_f32",
                batch,
                out_dim,
                in_dim,
            )
        });
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "qmv u2 batch")?,
                checked_nsuint(out_dim / 8, "qmv u2 out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    /// Aligned qmv u3/u5/u6 gs64 over R rows (`affine_qmv_fast_rows_u*_gs64_f32_r*`):
    /// the weights of a step are read once for R rows instead of once per
    /// row (replicated qmv), each row keeping the bits of the single-row qmv. Serves
    /// the speculative verification at small M and the qmv fallbacks at any M.
    pub(super) fn encode_affine_qmv_rows_buffers(
        &self,
        encoder: impl DispatchEncoder,
        bits: usize,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        dims: &[u32; 4],
    ) -> Result<()> {
        let rows = if batch <= 4 { 4 } else { 8 };
        let name = match (bits, rows) {
            (3, 4) => "affine_qmv_fast_rows_u3_gs64_f32_r4",
            (3, _) => "affine_qmv_fast_rows_u3_gs64_f32_r8",
            (5, 4) => "affine_qmv_fast_rows_u5_gs64_f32_r4",
            (5, _) => "affine_qmv_fast_rows_u5_gs64_f32_r8",
            (6, 4) => "affine_qmv_fast_rows_u6_gs64_f32_r4",
            (6, _) => "affine_qmv_fast_rows_u6_gs64_f32_r8",
            _ => {
                return Err(InferError::Config(format!(
                    "rows qmv: bits={bits} not supported"
                )))
            }
        };
        let pso = self.qmvt_pipeline(name)?;
        encoder.bind_pipeline(&pso)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, dims, "qmv_rows_dims")?;
        set_u32_bytes(
            &encoder,
            6,
            &[checked_u32(batch, "qmv rows batch")?],
            "qmv_rows_batch",
        )?;
        let (out_dim, in_dim) = (dims[0] as usize, dims[1] as usize);
        // Same profile label as the single-row qmv of this width.
        let profile_label = match bits {
            3 => "affine_qmv_u3_aligned_gs64",
            5 => "affine_qmv_u5_aligned_gs64",
            _ => "affine_qmv_u6_aligned_gs64",
        };
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                profile_label,
                batch,
                in_dim,
                out_dim,
                FAST_QMV_GROUP_SIZE,
                bits,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(name, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(rows), "qmv rows tiles")?,
                checked_nsuint(out_dim / 8, "qmv rows out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_u3_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmv u3 out_dim")?,
            checked_u32(in_dim, "qmv u3 in_dim")?,
            checked_u32(packed_cols, "qmv u3 packed_cols")?,
            checked_u32(groups, "qmv u3 groups")?,
        ];
        if qmv_rows_enabled() && batch >= 3 {
            return self.encode_affine_qmv_rows_buffers(
                encoder,
                FAST_QMV_U3_BITS,
                lhs_buffer,
                packed_buffer,
                packed_offset,
                scales_buffer,
                scales_offset,
                biases_buffer,
                biases_offset,
                output_buffer,
                batch,
                &dims,
            );
        }
        encoder.bind_pipeline(&self.affine_qmv_fast_aligned_u3_gs64_f32)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &dims, "qmv_u3_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                "affine_qmv_u3_aligned_gs64",
                batch,
                in_dim,
                out_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_U3_BITS,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| {
            trace_dispatch_path(
                "affine_qmv_fast_aligned_u3_gs64_f32",
                batch,
                out_dim,
                in_dim,
            )
        });
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "qmv u3 batch")?,
                checked_nsuint(out_dim / 8, "qmv u3 out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    /// Batched variant of the u6 qmv: a single dispatch handles up to
    /// `U6_QMM_BATCH_TILE` input rows, dequantizing each weight once
    /// for all of them. Reserved for prefill (batch > 1); the qmv remains better
    /// for decode, where there is only one row.
    /// Byte offsets: packed is read as uint (alignment 4), scales and
    /// biases as scalar bfloat (alignment 2), without vector loads.
    pub(super) fn encode_affine_qmm_batched_u6_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmm u6 out_dim")?,
            checked_u32(in_dim, "qmm u6 in_dim")?,
            checked_u32(packed_cols, "qmm u6 packed_cols")?,
            checked_u32(groups, "qmm u6 groups")?,
        ];
        let batch_u32 = [checked_u32(batch, "qmm u6 batch")?];
        encoder.bind_pipeline(&self.affine_qmm_batched_u6_gs64_f32)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &dims, "qmm_u6_dims")?;
        set_u32_bytes(&encoder, 6, &batch_u32, "qmm_u6_batch")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                "affine_qmm_batched_u6_gs64",
                batch,
                in_dim,
                out_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_U6_BITS,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Simd);
        encoder.observe(|| {
            trace_dispatch_path("affine_qmm_batched_u6_gs64_f32", batch, out_dim, in_dim)
        });
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(U6_QMM_BATCH_TILE), "qmm u6 batch tiles")?,
                checked_nsuint(out_dim.div_ceil(2), "qmm u6 out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_u5_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmv u5 out_dim")?,
            checked_u32(in_dim, "qmv u5 in_dim")?,
            checked_u32(packed_cols, "qmv u5 packed_cols")?,
            checked_u32(groups, "qmv u5 groups")?,
        ];
        let aligned = out_dim.is_multiple_of(8) && in_dim.is_multiple_of(512);
        if aligned && qmv_rows_enabled() && batch >= 3 {
            return self.encode_affine_qmv_rows_buffers(
                encoder,
                FAST_QMV_U5_BITS,
                lhs_buffer,
                packed_buffer,
                packed_offset,
                scales_buffer,
                scales_offset,
                biases_buffer,
                biases_offset,
                output_buffer,
                batch,
                &dims,
            );
        }
        let (pipeline, profile_label, kernel_name) = if aligned {
            (
                &self.affine_qmv_fast_aligned_u5_gs64_f32,
                "affine_qmv_u5_aligned_gs64",
                "affine_qmv_fast_aligned_u5_gs64_f32",
            )
        } else {
            (
                &self.affine_qmv_fast_u5_gs64_f32,
                "affine_qmv_u5_tail_gs64",
                "affine_qmv_fast_u5_gs64_f32",
            )
        };
        encoder.bind_pipeline(pipeline)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &dims, "qmv_u5_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                profile_label,
                batch,
                in_dim,
                out_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_U5_BITS,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "qmv u5 batch")?,
                checked_nsuint(
                    out_dim.div_ceil(if aligned { 8 } else { 2 }),
                    "qmv u5 out groups",
                )?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    pub(super) fn encode_affine_qmv_u6_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        packed_buffer: &BufferRef,
        packed_offset: NSUInteger,
        scales_buffer: &BufferRef,
        scales_offset: NSUInteger,
        biases_buffer: &BufferRef,
        biases_offset: NSUInteger,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        packed_cols: usize,
        groups: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(out_dim, "qmv u6 out_dim")?,
            checked_u32(in_dim, "qmv u6 in_dim")?,
            checked_u32(packed_cols, "qmv u6 packed_cols")?,
            checked_u32(groups, "qmv u6 groups")?,
        ];
        let aligned = out_dim.is_multiple_of(8) && in_dim.is_multiple_of(512);
        if aligned && qmv_rows_enabled() && batch >= 3 {
            return self.encode_affine_qmv_rows_buffers(
                encoder,
                FAST_QMV_U6_BITS,
                lhs_buffer,
                packed_buffer,
                packed_offset,
                scales_buffer,
                scales_offset,
                biases_buffer,
                biases_offset,
                output_buffer,
                batch,
                &dims,
            );
        }
        let (pipeline, profile_label, kernel_name) = if aligned {
            (
                &self.affine_qmv_fast_aligned_u6_gs64_f32,
                "affine_qmv_u6_aligned_gs64",
                "affine_qmv_fast_aligned_u6_gs64_f32",
            )
        } else {
            (
                &self.affine_qmv_fast_u6_gs64_f32,
                "affine_qmv_u6_tail_gs64",
                "affine_qmv_fast_u6_gs64_f32",
            )
        };
        encoder.bind_pipeline(pipeline)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed_buffer), packed_offset);
        encoder.set_buffer(2, Some(scales_buffer), scales_offset);
        encoder.set_buffer(3, Some(biases_buffer), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &dims, "qmv_u6_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                profile_label,
                batch,
                in_dim,
                out_dim,
                FAST_QMV_GROUP_SIZE,
                FAST_QMV_U6_BITS,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "qmv u6 batch")?,
                checked_nsuint(
                    out_dim.div_ceil(if aligned { 8 } else { 2 }),
                    "qmv u6 out groups",
                )?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    /// Encodes the gather of one embedding row from a GPU-produced `u32` token.
    pub(crate) fn encode_embedding_from_index_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &MetalEmbeddingWeightBuffers,
        index_buffer: &BufferRef,
        output_buffer: &BufferRef,
        expected_dim: usize,
    ) -> Result<()> {
        self.encode_embedding_from_index_buffers_scaled(
            encoder,
            embedding,
            index_buffer,
            output_buffer,
            expected_dim,
            1.0,
            false,
        )
    }

    pub(crate) fn encode_embedding_from_index_buffers_scaled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &MetalEmbeddingWeightBuffers,
        index_buffer: &BufferRef,
        output_buffer: &BufferRef,
        expected_dim: usize,
        embedding_scale: f32,
        recast_bf16: bool,
    ) -> Result<()> {
        self.encode_embedding_from_index_buffers_with_offset_scaled(
            encoder,
            embedding,
            index_buffer,
            0,
            output_buffer,
            expected_dim,
            1,
            embedding_scale,
            recast_bf16,
        )
    }

    pub(crate) fn encode_embedding_from_index_buffers_with_offset(
        &self,
        encoder: &ComputeCommandEncoderRef,
        embedding: &MetalEmbeddingWeightBuffers,
        index_buffer: &BufferRef,
        index_offset: u64,
        output_buffer: &BufferRef,
        expected_dim: usize,
    ) -> Result<()> {
        self.encode_embedding_from_index_buffers_with_offset_scaled(
            encoder,
            embedding,
            index_buffer,
            index_offset,
            output_buffer,
            expected_dim,
            1,
            1.0,
            false,
        )
    }

    pub(crate) fn encode_embeddings_from_indices_scaled(
        &self,
        encoder: impl DispatchEncoder,
        embedding: &MetalEmbeddingWeightBuffers,
        indices: &BufferRef,
        output: &BufferRef,
        expected_dim: usize,
        token_count: usize,
        embedding_scale: f32,
        recast_bf16: bool,
    ) -> Result<()> {
        self.encode_embedding_from_index_buffers_with_offset_scaled(
            encoder,
            embedding,
            indices,
            0,
            output,
            expected_dim,
            token_count,
            embedding_scale,
            recast_bf16,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantized gather: buffers, offset, dimension and scale explicit"
    )]
    pub(crate) fn encode_embedding_from_index_buffers_with_offset_scaled(
        &self,
        encoder: impl DispatchEncoder,
        embedding: &MetalEmbeddingWeightBuffers,
        index_buffer: &BufferRef,
        index_offset: u64,
        output_buffer: &BufferRef,
        expected_dim: usize,
        token_count: usize,
        embedding_scale: f32,
        recast_bf16: bool,
    ) -> Result<()> {
        if token_count == 0 {
            return Err(InferError::Dimension(
                "embedding gather without a token".to_string(),
            ));
        }
        match embedding {
            MetalEmbeddingWeightBuffers::MicroScaled(weight) => {
                return self.encode_micro_embedding(
                    encoder,
                    weight,
                    index_buffer,
                    index_offset,
                    output_buffer,
                    expected_dim,
                    token_count,
                    embedding_scale,
                    recast_bf16,
                );
            }
            MetalEmbeddingWeightBuffers::Dense { table, vocab, dim }
            | MetalEmbeddingWeightBuffers::DenseBf16 { table, vocab, dim } => {
                if *dim != expected_dim {
                    return Err(InferError::Dimension(format!(
                        "dense embedding dim={dim}, expected {expected_dim}"
                    )));
                }
                let dims = [
                    checked_u32(*vocab, "embedding vocab")?,
                    checked_u32(*dim, "embedding dim")?,
                ];
                let pipeline = if matches!(embedding, MetalEmbeddingWeightBuffers::DenseBf16 { .. })
                {
                    &self.embed_gather_bf16_from_u32_f32
                } else {
                    &self.embed_gather_dense_from_u32_f32
                };
                encoder.bind_pipeline(pipeline)?;
                encoder.set_buffer(0, Some(table), 0);
                encoder.set_buffer(1, Some(index_buffer), index_offset);
                encoder.set_buffer(2, Some(output_buffer), 0);
                set_u32_bytes(&encoder, 3, &dims, "embedding_dense_dims")?;
                set_f32_bytes(&encoder, 4, &[embedding_scale], "embedding_dense_scale")?;
                set_u32_bytes(
                    &encoder,
                    5,
                    &[u32::from(recast_bf16)],
                    "embedding_dense_recast_bf16",
                )?;
            }
            MetalEmbeddingWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                vocab,
                dim,
                packed_cols,
                group_size,
                bits,
                groups,
            } => {
                if *dim != expected_dim {
                    return Err(InferError::Dimension(format!(
                        "quantized embedding dim={dim}, expected {expected_dim}"
                    )));
                }
                let dims = [
                    checked_u32(*vocab, "embedding vocab")?,
                    checked_u32(*dim, "embedding dim")?,
                    checked_u32(*packed_cols, "embedding packed_cols")?,
                    checked_u32(*groups, "embedding groups")?,
                ];
                let quant = [
                    checked_u32(*group_size, "embedding group_size")?,
                    checked_u32(*bits, "embedding bits")?,
                    0,
                    0,
                ];
                encoder.bind_pipeline(&self.embed_gather_affine_from_u32_f32)?;
                encoder.set_buffer(0, Some(packed), *packed_offset);
                encoder.set_buffer(1, Some(scales), *scales_offset);
                encoder.set_buffer(2, Some(biases), *biases_offset);
                encoder.set_buffer(3, Some(index_buffer), index_offset);
                encoder.set_buffer(4, Some(output_buffer), 0);
                set_u32_bytes(&encoder, 5, &dims, "embedding_affine_dims")?;
                set_u32_bytes(&encoder, 6, &quant, "embedding_affine_quant")?;
                set_f32_bytes(&encoder, 7, &[embedding_scale], "embedding_affine_scale")?;
                set_u32_bytes(
                    &encoder,
                    8,
                    &[u32::from(recast_bf16)],
                    "embedding_affine_recast_bf16",
                )?;
            }
        }
        encoder.profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(
                checked_nsuint(expected_dim, "embedding dim")?,
                checked_nsuint(token_count, "embedding tokens")?,
                1,
            ),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "specialized kernel: rms_norm prologue + QMV fast"
    )]
    pub(crate) fn encode_matmul_weight_buffers_rms_prologue(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        rms_weight_buffer: &BufferRef,
        rms_eps: f32,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
    ) -> Result<Option<usize>> {
        if !fused_rms_prologue_enabled() {
            return Ok(None);
        }
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            out_dim,
            in_dim: weight_in_dim,
            packed_cols,
            group_size,
            bits,
            groups,
        } = weight
        else {
            return Ok(None);
        };
        if in_dim != *weight_in_dim {
            return Err(InferError::Dimension(format!(
                "matmul rms prologue x=[1,{in_dim}] rhs=[{out_dim},{weight_in_dim}]"
            )));
        }
        let can_use_u4 = fast_affine_qmv_enabled(*out_dim)
            && *bits == FAST_QMV_BITS
            && *group_size == FAST_QMV_GROUP_SIZE
            && in_dim.is_multiple_of(512);
        let can_use_u8 =
            can_use_fast_affine_qmv_u8_buffers(1, in_dim, *out_dim, *group_size, *bits);
        if !can_use_u4 && !can_use_u8 {
            return Ok(None);
        }
        let fast_dims = [
            checked_u32(*out_dim, "rms qmv out_dim")?,
            checked_u32(in_dim, "rms qmv in_dim")?,
            checked_u32(*packed_cols, "rms qmv packed_cols")?,
            checked_u32(*groups, "rms qmv groups")?,
        ];
        let (pipeline, kernel_name) = if can_use_u4 {
            (
                &self.affine_qmv_rms_fast_u4_gs64_f32,
                "affine_qmv_rms_fast_u4_gs64_f32",
            )
        } else if *group_size == FAST_QMV_GROUP_SIZE {
            (
                &self.affine_qmv_rms_fast_u8_gs64_f32,
                "affine_qmv_rms_fast_u8_gs64_f32",
            )
        } else {
            (
                &self.affine_qmv_rms_fast_u8_gs128_f32,
                "affine_qmv_rms_fast_u8_gs128_f32",
            )
        };
        encoder.bind_pipeline(pipeline)?;
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(rms_weight_buffer), 0);
        encoder.set_buffer(2, Some(packed), *packed_offset);
        encoder.set_buffer(3, Some(scales), *scales_offset);
        encoder.set_buffer(4, Some(biases), *biases_offset);
        encoder.set_buffer(5, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 6, &fast_dims, "rms_qmv_dims")?;
        set_f32_bytes(&encoder, 7, &[rms_eps], "rms_qmv_eps")?;
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, 1, *out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim.div_ceil(8), "rms qmv out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(Some(*out_dim))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper shared by two Metal encoding variants"
    )]
    /// Dequantizes a u5/u6/u8 gs64 weight `[out_dim,in_dim]` into TRANSPOSED dense bf16
    /// `[in_dim,out_dim]` (= `W^T`, `[K,N]` layout of the NA GEMM), in the shared
    /// encoder. For the prefill matmul2d path.
    pub(super) fn encode_dequant_qweight_to_bf16_t(
        &self,
        encoder: &ComputeCommandEncoderRef,
        packed: &BufferRef,
        packed_offset: NSUInteger,
        scales: &BufferRef,
        scales_offset: NSUInteger,
        biases: &BufferRef,
        biases_offset: NSUInteger,
        wt: &BufferRef,
        out_dim: usize,
        in_dim: usize,
        packed_cols: usize,
        bits: usize,
    ) -> Result<()> {
        let (pipeline, name) = match bits {
            5 => (&self.dequant_u5_to_bf16_t_gs64, "dequant_u5_to_bf16_t_gs64"),
            6 => (&self.dequant_u6_to_bf16_t_gs64, "dequant_u6_to_bf16_t_gs64"),
            8 => (&self.dequant_u8_to_bf16_t_gs64, "dequant_u8_to_bf16_t_gs64"),
            _ => {
                return Err(InferError::Config(format!(
                    "NA dequant: bits={bits} not supported"
                )))
            }
        };
        let total = checked_len(out_dim, in_dim, "dequant na total")?;
        let dims = [
            checked_u32(out_dim, "dequant na out_dim")?,
            checked_u32(in_dim, "dequant na in_dim")?,
            checked_u32(packed_cols, "dequant na packed_cols")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(packed), packed_offset);
        encoder.set_buffer(1, Some(scales), scales_offset);
        encoder.set_buffer(2, Some(biases), biases_offset);
        encoder.set_buffer(3, Some(wt), 0);
        set_u32_bytes(encoder, 4, &dims, "dequant_na_dims")?;
        trace_dispatch_path(name, out_dim, in_dim, packed_cols);
        self.dispatch_1d(encoder, pipeline, total)?;
        Ok(())
    }

    pub(crate) fn encode_copy(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        self.encode_copy_with_offsets(encoder, input_buffer, 0, output_buffer, 0, len)
    }

    pub(crate) fn encode_copy_with_offsets(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        input_offset: u64,
        output_buffer: &BufferRef,
        output_offset: u64,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "copy len")?;
        encoder.bind_pipeline(&self.copy_f32)?;
        encoder.set_buffer(0, Some(input_buffer), input_offset);
        encoder.set_buffer(1, Some(output_buffer), output_offset);
        set_u32_bytes(&encoder, 2, &[len_u32], "copy_len")?;
        self.dispatch_1d(encoder, &self.copy_f32, len)
    }

    pub(crate) fn encode_copy_u16(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        self.encode_copy_u16_with_offsets(encoder, input_buffer, 0, output_buffer, 0, len)
    }

    pub(crate) fn encode_copy_u16_with_offsets(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        input_offset: u64,
        output_buffer: &BufferRef,
        output_offset: u64,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "copy u16 len")?;
        encoder.bind_pipeline(&self.copy_u16)?;
        encoder.set_buffer(0, Some(input_buffer), input_offset);
        encoder.set_buffer(1, Some(output_buffer), output_offset);
        set_u32_bytes(&encoder, 2, &[len_u32], "copy_u16_len")?;
        self.dispatch_1d(encoder, &self.copy_u16, len)
    }

    /// Encodes `rms_norm` per row (`rows × dim`) into the resident `output_buffer`.
    /// Exposed as `pub(crate)` for the input/final norm of the resident decode (1c).
    pub(crate) fn encode_rms_norm_rows(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.encode_rms_norm_rows_strided(
            encoder,
            input_buffer,
            0,
            weight_buffer,
            output_buffer,
            0,
            rows,
            dim,
            dim,
            eps,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "per-row norm with an output stride: buffers, offset and dimensions explicit"
    )]
    pub(super) fn encode_rms_norm_rows_strided(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        input_offset: u64,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        output_offset: u64,
        rows: usize,
        dim: usize,
        out_stride: usize,
        eps: f32,
    ) -> Result<()> {
        if self.shared_rms() {
            return ops::norm::rms::Rms::Rows {
                offsets: [input_offset, output_offset],
                stride: out_stride,
            }
            .encode(
                self,
                encoder,
                [input_buffer, weight_buffer, output_buffer],
                [rows, dim],
                eps,
            );
        }
        encoder.bind_pipeline(&self.rms_norm_rows_f32)?;
        encoder.set_buffer(0, Some(input_buffer), input_offset);
        encoder.set_buffer(1, Some(weight_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), output_offset);
        set_u32_bytes(
            &encoder,
            3,
            &[checked_u32(dim, "rms strided dim")?],
            "rms_strided_dim",
        )?;
        set_f32_bytes(&encoder, 4, &[eps], "rms_strided_eps")?;
        set_u32_bytes(
            &encoder,
            5,
            &[checked_u32(out_stride, "rms strided stride")?],
            "rms_strided_stride",
        )?;
        encoder.observe(|| trace_dispatch_path("rms_norm_rows_f32", rows, dim, 0));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "rms strided rows")?, 1, 1),
            MTLSize::new(MATMUL_ROW_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    /// Encodes `rms_norm` per row, reproducing BIT-FOR-BIT the rms prologue of the
    /// fused kernels (`affine_qmv_rms_fast`, `affine_qkv_split_rms_qmv_fast`):
    /// 1 simdgroup per row, sequential accumulation of 16 values/thread.
    /// Duo light-batch path (E2.2): rms_simd → qmm2 == fused(rms+qmv) in bits.
    ///
    /// # Errors
    ///
    /// Returns an error if `dim % 512 != 0` (precondition of the fused kernels).
    pub(crate) fn encode_rms_norm_simd_rows(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if !dim.is_multiple_of(512) {
            return Err(InferError::Dimension(format!(
                "rms_norm_simd requires dim % 512 == 0, got {dim}"
            )));
        }
        if self.shared_rms() {
            return ops::norm::rms::Rms::Simd { u3: false }.encode(
                self,
                encoder,
                [input_buffer, weight_buffer, output_buffer],
                [rows, dim],
                eps,
            );
        }
        encoder.bind_pipeline(&self.rms_norm_simd_rows_f32)?;
        encoder.set_buffer(0, Some(input_buffer), 0);
        encoder.set_buffer(1, Some(weight_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(
            &encoder,
            3,
            &[checked_u32(dim, "rms simd rows dim")?],
            "rms_simd_rows_dim",
        )?;
        set_f32_bytes(&encoder, 4, &[eps], "rms_simd_rows_eps")?;
        encoder.observe(|| trace_dispatch_path("rms_norm_simd_rows_f32", rows, dim, 0));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "rms simd rows")?, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    /// Encodes `rms_norm` with the 8 values/thread partition of the u3 qmv.
    ///
    /// # Errors
    ///
    /// Returns an error if `dim % 256 != 0`.
    pub(crate) fn encode_rms_norm_simd_u3_rows(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if !dim.is_multiple_of(256) {
            return Err(InferError::Dimension(format!(
                "rms_norm_simd_u3 requires dim % 256 == 0, got {dim}"
            )));
        }
        if self.shared_rms() {
            return ops::norm::rms::Rms::Simd { u3: true }.encode(
                self,
                encoder,
                [input_buffer, weight_buffer, output_buffer],
                [rows, dim],
                eps,
            );
        }
        encoder.bind_pipeline(&self.rms_norm_simd_u3_rows_f32)?;
        encoder.set_buffer(0, Some(input_buffer), 0);
        encoder.set_buffer(1, Some(weight_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(
            &encoder,
            3,
            &[checked_u32(dim, "rms simd u3 rows dim")?],
            "rms_simd_u3_rows_dim",
        )?;
        set_f32_bytes(&encoder, 4, &[eps], "rms_simd_u3_rows_eps")?;
        encoder.observe(|| trace_dispatch_path("rms_norm_simd_u3_rows_f32", rows, dim, 0));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "rms simd u3 rows")?, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    /// Encodes `summed = left + right` then `normed = rms_norm(summed)` per row
    /// (fused residual + post-norm), into resident buffers. Exposed as
    /// `pub(crate)` for the tail of the resident decode (1c).
    pub(crate) fn encode_add_rms_norm_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        left_buffer: &BufferRef,
        right_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        summed_buffer: &BufferRef,
        normed_buffer: &BufferRef,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if self.shared_rms() {
            return ops::norm::rms::Rms::Add {
                right: right_buffer,
                sum: summed_buffer,
            }
            .encode(
                self,
                encoder,
                [left_buffer, weight_buffer, normed_buffer],
                [rows, dim],
                eps,
            );
        }
        encoder.set_compute_pipeline_state(&self.add_rms_norm_rows_f32);
        encoder.set_buffer(0, Some(left_buffer), 0);
        encoder.set_buffer(1, Some(right_buffer), 0);
        encoder.set_buffer(2, Some(weight_buffer), 0);
        encoder.set_buffer(3, Some(summed_buffer), 0);
        encoder.set_buffer(4, Some(normed_buffer), 0);
        set_u32_bytes(
            encoder,
            5,
            &[checked_u32(dim, "add rms rows dim")?],
            "add_rms_rows_dim",
        )?;
        set_f32_bytes(encoder, 6, &[eps], "add_rms_rows_eps")?;
        trace_dispatch_path("add_rms_norm_rows_f32", rows, dim, 0);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(rows, "add rms rows")?, 1, 1),
            MTLSize::new(MATMUL_ROW_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    pub(crate) fn encode_swiglu(
        &self,
        encoder: impl DispatchEncoder,
        _owned_buffers: &mut Vec<metal::Buffer>,
        gate_buffer: &BufferRef,
        up_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        self.encode_swiglu_rows(encoder, gate_buffer, up_buffer, output_buffer, len, false)
    }

    pub(super) fn encode_swiglu_rows(
        &self,
        encoder: impl DispatchEncoder,
        gate_buffer: &BufferRef,
        up_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
        bf16: bool,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "swiglu len")?;
        let (pso, name) = if bf16 {
            let name = "swiglu_bf16";
            (
                cached_pipeline(&self.swiglu_bf16, || {
                    pipelines::pipeline(&self.library, &self.device, name)
                })?,
                name,
            )
        } else {
            (&self.swiglu_f32, "swiglu_f32")
        };
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(gate_buffer), 0);
        encoder.set_buffer(1, Some(up_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 3, &[len_u32], "swiglu_len")?;
        encoder.observe(|| trace_dispatch_path(name, len, 1, 0));
        self.dispatch_1d(encoder, pso, len)
    }

    /// Encodes `out = gelu_tanh(gate) * up` element by element.
    pub(crate) fn encode_geglu_tanh(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        gate_buffer: &BufferRef,
        up_buffer: &BufferRef,
        output_buffer: &BufferRef,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "geglu tanh len")?;
        encoder.set_compute_pipeline_state(&self.geglu_tanh_f32);
        encoder.set_buffer(0, Some(gate_buffer), 0);
        encoder.set_buffer(1, Some(up_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(encoder, 3, &[len_u32], "geglu_tanh_len")?;
        trace_dispatch_path("geglu_tanh_f32", len, 1, 0);
        self.dispatch_1d(encoder, &self.geglu_tanh_f32, len)
    }

    pub(crate) fn encode_accumulate_scaled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        src_buffer: &BufferRef,
        dst_buffer: &BufferRef,
        scale: f32,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "acc len")?;
        encoder.set_compute_pipeline_state(&self.accumulate_scaled_f32);
        encoder.set_buffer(0, Some(src_buffer), 0);
        encoder.set_buffer(1, Some(dst_buffer), 0);
        set_f32_bytes(encoder, 2, &[scale], "acc_scale")?;
        set_u32_bytes(encoder, 3, &[len_u32], "acc_len")?;
        trace_dispatch_path("accumulate_scaled_f32", 1, len, 0);
        self.dispatch_1d(encoder, &self.accumulate_scaled_f32, len)
    }

    pub(crate) fn encode_add_scaled(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned_buffers: &mut Vec<metal::Buffer>,
        left_buffer: &BufferRef,
        right_buffer: &BufferRef,
        output_buffer: &BufferRef,
        scale: f32,
        len: usize,
    ) -> Result<()> {
        let len_u32 = checked_u32(len, "add scaled len")?;
        encoder.set_compute_pipeline_state(&self.add_scaled_f32);
        encoder.set_buffer(0, Some(left_buffer), 0);
        encoder.set_buffer(1, Some(right_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_f32_bytes(encoder, 3, &[scale], "add_scaled_scale")?;
        set_u32_bytes(encoder, 4, &[len_u32], "add_scaled_len")?;
        trace_dispatch_path("add_scaled_f32", 1, len, 0);
        self.dispatch_1d(encoder, &self.add_scaled_f32, len)
    }

    #[track_caller]
    pub(super) fn dispatch_qmv(
        &self,
        encoder: impl DispatchEncoder,
        pipeline: &ComputePipelineState,
        out_dim: usize,
        batch: usize,
    ) -> Result<()> {
        let threads_per_group = self.qmv_thread_group_size(pipeline);
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(out_dim, "out_dim")?,
                checked_nsuint(batch, "batch")?,
                1,
            ),
            MTLSize::new(threads_per_group, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    #[track_caller]
    pub(super) fn dispatch_1d(
        &self,
        encoder: impl DispatchEncoder,
        pipeline: &ComputePipelineState,
        len: usize,
    ) -> Result<()> {
        let width = pipeline.thread_execution_width().max(1);
        let threads = checked_nsuint(len, "threads")?;
        encoder.profile_dispatch();
        encoder.dispatch_threads(MTLSize::new(threads, 1, 1), MTLSize::new(width, 1, 1));
        post_dispatch_barrier(&encoder);
        Ok(())
    }
}
