//! Dispatch of the matmuls whose weights are already resident on the GPU.

use super::matmul_select::AffineMatmulKernel;
use super::*;

#[expect(
    clippy::too_many_arguments,
    reason = "Metal dispatch: buffers, dimensions and quantized parameters stay explicit"
)]
impl MetalExecutor {
    /// Single-row router only; a false return leaves the encoder untouched.
    pub(super) fn encode_qwen4_dec_router(
        &self,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        in_dim: usize,
    ) -> Result<bool> {
        let MetalLinearWeightBuffers::Dense {
            rhs,
            out_dim: 256,
            in_dim: 2048,
            ..
        } = weight
        else {
            return Ok(false);
        };
        if in_dim != 2048
            || !crate::runtime_flags::qwen4_dec_router_wide()
            || !can_use_dense_qmv_fast(1, in_dim, 256)
        {
            return Ok(false);
        }
        encoder.set_compute_pipeline_state(&self.qwen4_dec_router_wide_f32);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(rhs), 0);
        encoder.set_buffer(2, Some(output), 0);
        set_u32_bytes(&encoder, 3, &[1, 256, 2048], "decode router dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                "qwen4_dec_router_wide_f32",
                1,
                2048,
                256,
                0,
                32,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path("qwen4_dec_router_wide_f32", 1, 256, 2048));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(256, 1, 1), MTLSize::new(32, 1, 1));
        post_dispatch_barrier_buffer(&encoder, output);
        Ok(true)
    }

    /// The fused HC up projection mirrors only the align64 tail on each row.
    /// Respect the same selector, including overrides that disable fast QMV.
    pub(crate) fn uses_u8_align64_qmv(&self, rows: usize, in_dim: usize, out_dim: usize) -> bool {
        self.select_resident_affine_matmul_kernel(rows, in_dim, out_dim, 64, 8, true)
            == AffineMatmulKernel::FastQmvU8Align64
    }

    /// Encodes a resident matmul with pre-resolved weight buffers.
    #[inline]
    pub(crate) fn encode_matmul_weight_buffers(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
        prefer_fast_affine: bool,
    ) -> Result<usize> {
        match weight {
            MetalLinearWeightBuffers::MicroScaled(weight) => {
                self.encode_micro(encoder, lhs_buffer, output_buffer, batch, in_dim, weight)
            }
            MetalLinearWeightBuffers::DenseBf16 {
                rhs,
                out_dim,
                in_dim: rhs_in_dim,
            } => self.encode_dense_bf16_weight(
                encoder,
                lhs_buffer,
                rhs,
                output_buffer,
                batch,
                in_dim,
                *out_dim,
                *rhs_in_dim,
            ),
            MetalLinearWeightBuffers::Dense {
                rhs,
                out_dim,
                in_dim: rhs_in_dim,
                ..
            } => self.encode_resident_dense_matmul(
                encoder,
                lhs_buffer,
                rhs,
                output_buffer,
                batch,
                in_dim,
                *out_dim,
                *rhs_in_dim,
            ),
            MetalLinearWeightBuffers::AffineQuantized { .. } => self.encode_resident_affine_matmul(
                encoder,
                lhs_buffer,
                batch,
                in_dim,
                weight,
                output_buffer,
                prefer_fast_affine,
                None,
            ),
        }
    }

    #[inline]
    fn encode_resident_dense_matmul(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        rhs: &BufferRef,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        rhs_in_dim: usize,
    ) -> Result<usize> {
        if in_dim != rhs_in_dim {
            return Err(InferError::Dimension(format!(
                "resolved Metal matmul x=[{batch},{in_dim}] rhs=[{out_dim},{rhs_in_dim}]"
            )));
        }
        if can_use_dense_qmv_fast(batch, in_dim, out_dim) {
            self.encode_resident_dense_qmv_fast(
                encoder,
                lhs_buffer,
                rhs,
                output_buffer,
                batch,
                in_dim,
                out_dim,
            )?;
        } else {
            self.encode_resident_dense_fallback(
                encoder,
                lhs_buffer,
                rhs,
                output_buffer,
                batch,
                in_dim,
                out_dim,
            )?;
        }
        Ok(out_dim)
    }

    #[inline]
    fn encode_resident_dense_qmv_fast(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        rhs: &BufferRef,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(batch, "dense fast batch")?,
            checked_u32(out_dim, "dense fast out_dim")?,
            checked_u32(in_dim, "dense fast in_dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.dense_qmv_fast_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(rhs), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 3, &dims, "dense_fast_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                "dense_qmv_f32",
                batch,
                in_dim,
                out_dim,
                0,
                32,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path("dense_qmv_fast_f32", batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "dense fast batch")?,
                checked_nsuint(out_dim.div_ceil(8), "dense fast out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    /// One running f32 sum per lane, including across 512-column boundaries.
    /// The caller checks that the weight width matches `in_dim`.
    #[inline]
    pub(crate) fn encode_resident_dense_fallback(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        rhs: &BufferRef,
        output_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(batch, "batch")?,
            checked_u32(out_dim, "out_dim")?,
            checked_u32(in_dim, "in_dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.dense_matmul_rhs_t_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(rhs), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 3, &dims, "dims")?;
        encoder.choice(crate::chrome_trace::paths::Choice::Simd);
        encoder.observe(|| trace_dispatch_path("dense_matmul_rhs_t_f32", batch, out_dim, in_dim));
        self.dispatch_qmv(encoder, &self.dense_matmul_rhs_t_f32, out_dim, batch)
    }

    /// Can the reference projection (e.g. four streams of one token) be
    /// replicated using the one-row kernel? A forced low NA threshold or a
    /// different quantization can change the reference's reduction.
    pub(crate) fn uses_replicated_qmv(
        &self,
        weight: &MetalLinearWeightBuffers,
        reference_rows: usize,
    ) -> bool {
        let MetalLinearWeightBuffers::AffineQuantized {
            in_dim,
            out_dim,
            group_size,
            bits,
            ..
        } = weight
        else {
            return false;
        };
        let select = |rows| {
            self.select_resident_affine_matmul_kernel(
                rows,
                *in_dim,
                *out_dim,
                *group_size,
                *bits,
                true,
            )
        };
        select(reference_rows) == select(1)
    }

    /// Replicate decode QMV over independent rows. The dispatch spans the
    /// full batch, but even a two-row tail uses the one-row reduction. The
    /// row-prefill selector can otherwise choose an approximate NA product.
    /// Each output row contains only the suffix starting at `first_output`.
    pub(crate) fn encode_affine_qmv_rows(
        &self,
        encoder: impl DispatchEncoder,
        lhs: &BufferRef,
        rows: usize,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        first_output: usize,
    ) -> Result<usize> {
        self.encode_resident_affine_matmul(
            encoder,
            lhs,
            rows,
            in_dim,
            weight,
            output,
            true,
            Some(first_output),
        )
    }

    /// Keep the original width for kernel selection, including width-sensitive
    /// QMV flags. Only replicated QMV can request a packed output suffix.
    #[inline]
    fn encode_resident_affine_matmul(
        &self,
        encoder: impl DispatchEncoder,
        lhs_buffer: &BufferRef,
        batch: usize,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
        prefer_fast_affine: bool,
        qmv_suffix: Option<usize>,
    ) -> Result<usize> {
        let MetalLinearWeightBuffers::AffineQuantized {
            ref packed,
            mut packed_offset,
            ref scales,
            mut scales_offset,
            ref biases,
            mut biases_offset,
            out_dim,
            in_dim: weight_in_dim,
            packed_cols,
            group_size,
            bits,
            groups,
        } = *weight
        else {
            return Err(InferError::Dimension("expected an affine weight".into()));
        };
        if in_dim != weight_in_dim {
            return Err(InferError::Dimension(format!(
                "resolved quantized Metal matmul x=[{batch},{in_dim}] rhs=[{out_dim},{weight_in_dim}]"
            )));
        }
        let full_out_dim = out_dim;
        let first_output = qmv_suffix.unwrap_or(0);
        if first_output != 0 {
            // Whole output tiles preserve lane assignment even for the
            // 32-output QMV. Packed words are u32, scales and biases bf16.
            if first_output >= out_dim
                || !first_output.is_multiple_of(32)
                || !out_dim.is_multiple_of(32)
            {
                return Err(InferError::Dimension(format!(
                    "invalid affine suffix {first_output}..{out_dim} for batch {batch}"
                )));
            }
            let advance = |base: u64, stride: usize, bytes: usize| {
                first_output
                    .checked_mul(stride)
                    .and_then(|n| n.checked_mul(bytes))
                    .and_then(|n| base.checked_add(n as u64))
                    .ok_or_else(|| InferError::Dimension("affine suffix offset overflow".into()))
            };
            packed_offset = advance(packed_offset, packed_cols, std::mem::size_of::<u32>())?;
            scales_offset = advance(scales_offset, groups, std::mem::size_of::<u16>())?;
            biases_offset = advance(biases_offset, groups, std::mem::size_of::<u16>())?;
        }
        let out_dim = full_out_dim - first_output;
        let selection_batch = if qmv_suffix.is_some() { 1 } else { batch };
        let dims = [
            checked_u32(batch, "batch")?,
            checked_u32(out_dim, "out_dim")?,
            checked_u32(in_dim, "in_dim")?,
            checked_u32(packed_cols, "packed_cols")?,
        ];
        let quant = [
            checked_u32(group_size, "group_size")?,
            checked_u32(bits, "bits")?,
            checked_u32(groups, "groups")?,
            0,
        ];
        match self
            .select_affine_kernel(
                LinearLayout::rhs_t(selection_batch, in_dim, full_out_dim),
                AffinePrecision { bits, group_size },
                LinearPolicy::affine(),
                prefer_fast_affine,
                None,
            )
            .with_offsets(packed_offset, scales_offset, biases_offset)
        {
            AffineMatmulKernel::Qmm2 => self.encode_resident_affine_qmm2(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                group_size,
                bits,
                groups,
            )?,
            AffineMatmulKernel::QmvT => self.encode_affine_qmvt_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
            )?,
            AffineMatmulKernel::Skinny => self.encode_affine_qmm_skinny_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
            )?,
            AffineMatmulKernel::Qmm8 => self.encode_affine_qmm8(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                group_size,
                bits,
                groups,
            )?,
            AffineMatmulKernel::QmmNaFusedTiledU4 => {
                self.encode_affine_qmm_na_fused_tiled_u4_buffers(
                    encoder,
                    lhs_buffer,
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    output_buffer,
                    batch,
                    in_dim,
                    out_dim,
                )?;
            }
            AffineMatmulKernel::QmmNaFusedTiledUb => {
                self.encode_affine_qmm_na_fused_tiled_ub_buffers(
                    encoder,
                    lhs_buffer,
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    output_buffer,
                    batch,
                    in_dim,
                    out_dim,
                    bits,
                )?;
            }
            AffineMatmulKernel::QmmNaFusedTiledU4Align64 => {
                self.encode_affine_qmm_na_fused_tiled_u4_align64_buffers(
                    encoder,
                    lhs_buffer,
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    output_buffer,
                    batch,
                    in_dim,
                    out_dim,
                )?;
            }
            AffineMatmulKernel::FastQmvU4 => self.encode_resident_affine_qmv_u4(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                group_size,
                bits,
                groups,
            )?,
            AffineMatmulKernel::FastQmvU4Align64 => self.encode_affine_qmv_align64_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
                FAST_QMV_BITS,
            )?,
            AffineMatmulKernel::FastQmvU2 => self.encode_affine_qmv_u2_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
            )?,
            AffineMatmulKernel::FastQmvU3 => self.encode_affine_qmv_u3_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
            )?,
            AffineMatmulKernel::QmmBatchedU6 => self.encode_affine_qmm_batched_u6_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
            )?,
            AffineMatmulKernel::FastQmvU5 => self.encode_affine_qmv_u5_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
            )?,
            AffineMatmulKernel::FastQmvU6 => self.encode_affine_qmv_u6_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
            )?,
            AffineMatmulKernel::FastQmvOneU8 => self.encode_affine_qmv_one_u8_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                packed_cols,
                groups,
            )?,
            AffineMatmulKernel::QmmNaFusedTiledU8 => {
                self.encode_affine_qmm_na_fused_tiled_u8_buffers(
                    encoder,
                    lhs_buffer,
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    output_buffer,
                    batch,
                    in_dim,
                    out_dim,
                    group_size,
                )?;
            }
            AffineMatmulKernel::QmmNaExact => self.encode_affine_qmm_na_exact_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                group_size,
                bits,
            )?,
            AffineMatmulKernel::QmmNaU8Gs128 => self.encode_affine_qmm_na_qb_u8_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                group_size,
            )?,
            AffineMatmulKernel::FastQmvU8 => self.encode_resident_affine_qmv_u8(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                group_size,
                bits,
                groups,
            )?,
            AffineMatmulKernel::FastQmvU8Align64 => self.encode_affine_qmv_align64_buffers(
                encoder,
                lhs_buffer,
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                output_buffer,
                batch,
                in_dim,
                out_dim,
                packed_cols,
                groups,
                8,
            )?,
            AffineMatmulKernel::Fallback | AffineMatmulKernel::QmmNaDequant => self
                .encode_resident_affine_fallback(
                    encoder,
                    lhs_buffer,
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    biases,
                    biases_offset,
                    output_buffer,
                    batch,
                    in_dim,
                    out_dim,
                    &dims,
                    &quant,
                )?,
        }
        Ok(out_dim)
    }

    #[inline]
    pub(super) fn encode_affine_qmm8(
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
        group_size: usize,
        bits: usize,
        groups: usize,
    ) -> Result<()> {
        let fast_dims = [
            checked_u32(out_dim, "qmm8 out_dim")?,
            checked_u32(in_dim, "qmm8 in_dim")?,
            checked_u32(packed_cols, "qmm8 packed_cols")?,
            checked_u32(groups, "qmm8 groups")?,
        ];
        let batch_u32 = [checked_u32(batch, "qmm8 batch")?];
        encoder.set_compute_pipeline_state(&self.affine_qmm8_fast_aligned_u4_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), packed_offset);
        encoder.set_buffer(2, Some(scales), scales_offset);
        encoder.set_buffer(3, Some(biases), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &fast_dims, "qmm8_dims")?;
        set_u32_bytes(&encoder, 6, &batch_u32, "qmm8_batch")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                "affine_qmm8_u4_gs64",
                batch,
                in_dim,
                out_dim,
                group_size,
                bits,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Simd);
        encoder.observe(|| {
            trace_dispatch_path(
                "affine_qmm8_fast_aligned_u4_gs64_f32",
                batch,
                out_dim,
                in_dim,
            )
        });
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch.div_ceil(8), "qmm8 row groups")?,
                checked_nsuint(out_dim.div_ceil(8), "qmm8 out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    #[inline]
    fn encode_resident_affine_qmm2(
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
        group_size: usize,
        bits: usize,
        groups: usize,
    ) -> Result<()> {
        let fast_dims = [
            checked_u32(out_dim, "qmm2 out_dim")?,
            checked_u32(in_dim, "qmm2 in_dim")?,
            checked_u32(packed_cols, "qmm2 packed_cols")?,
            checked_u32(groups, "qmm2 groups")?,
        ];
        let (pipeline, kernel_name) = if bits == FAST_QMV_BITS {
            (
                &self.affine_qmm2_fast_aligned_u4_gs64_f32,
                "affine_qmm2_fast_aligned_u4_gs64_f32",
            )
        } else if bits == FAST_QMV_U3_BITS {
            (
                &self.affine_qmm2_fast_aligned_u3_gs64_f32,
                "affine_qmm2_fast_aligned_u3_gs64_f32",
            )
        } else if group_size == FAST_QMV_GROUP_SIZE {
            (
                &self.affine_qmm2_fast_aligned_u8_gs64_f32,
                "affine_qmm2_fast_aligned_u8_gs64_f32",
            )
        } else {
            (
                &self.affine_qmm2_fast_aligned_u8_gs128_f32,
                "affine_qmm2_fast_aligned_u8_gs128_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), packed_offset);
        encoder.set_buffer(2, Some(scales), scales_offset);
        encoder.set_buffer(3, Some(biases), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &fast_dims, "qmm2_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                if bits == FAST_QMV_BITS {
                    "affine_qmm2_u4_gs64"
                } else if bits == FAST_QMV_U3_BITS {
                    "affine_qmm2_u3_gs64"
                } else if group_size == FAST_QMV_GROUP_SIZE {
                    "affine_qmm2_u8_gs64"
                } else {
                    "affine_qmm2_u8_gs128"
                },
                batch,
                in_dim,
                out_dim,
                group_size,
                bits,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Simd);
        encoder.observe(|| trace_dispatch_path(kernel_name, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim.div_ceil(8), "qmm2 out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    /// Encodes `out = residual + W·x` (batch 1, u4/gs64, `in_dim % 512 == 0`,
    /// `out_dim % 8 == 0`, aligned offsets) through the residual aligned u4 qmv (pairwise p2).
    /// `Ok(false)` with nothing encoded if disabled or not eligible: the caller keeps
    /// qmv + `weighted_sum_add_topk`. Exact equality only with a score of 1.0.
    pub(crate) fn encode_qmv_u4_residual_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        weight: &MetalLinearWeightBuffers,
        residual_buffer: &BufferRef,
        output_buffer: &BufferRef,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<bool> {
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            out_dim: weight_out,
            in_dim: weight_in,
            packed_cols,
            group_size,
            bits,
            groups,
        } = weight
        else {
            return Ok(false);
        };
        let f32_bytes = |n: usize| (n as u64).checked_mul(4);
        let fits = |buffer: &BufferRef, n: usize| {
            f32_bytes(n).is_some_and(|bytes| buffer.length() >= bytes)
        };
        let eligible = super::flags::qmv_u4_residual_enabled()
            && fast_affine_qmv_enabled(out_dim)
            && *bits == FAST_QMV_BITS
            && *group_size == FAST_QMV_GROUP_SIZE
            && *weight_in == in_dim
            && *weight_out == out_dim
            && in_dim > 0
            && in_dim.is_multiple_of(512)
            && out_dim > 0
            && out_dim.is_multiple_of(8)
            && AffineMatmulKernel::FastQmvU4.supports_offsets(
                *packed_offset,
                *scales_offset,
                *biases_offset,
            )
            && fits(lhs_buffer, in_dim)
            && fits(residual_buffer, out_dim)
            && fits(output_buffer, out_dim);
        if !eligible {
            return Ok(false);
        }
        let dims = [
            checked_u32(out_dim, "residual out_dim")?,
            checked_u32(in_dim, "residual in_dim")?,
            checked_u32(*packed_cols, "residual packed_cols")?,
            checked_u32(*groups, "residual groups")?,
        ];
        let out_groups = checked_nsuint(out_dim.div_ceil(8), "residual out groups")?;
        encoder.set_compute_pipeline_state(&self.affine_qmv_fast_aligned_u4_gs64_residual_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), *packed_offset);
        encoder.set_buffer(2, Some(scales), *scales_offset);
        encoder.set_buffer(3, Some(biases), *biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(encoder, 5, &dims, "residual_dims")?;
        encoder.set_buffer(6, Some(residual_buffer), 0);
        #[cfg(feature = "devtools")]
        crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::P2);
        profile_dispatch_shape(DispatchProfileShape::matmul(
            "affine_qmv_u4_aligned_residual_gs64",
            1,
            in_dim,
            out_dim,
            *group_size,
            *bits,
        ));
        crate::chrome_trace::paths::Choice::Qmv.record();
        trace_dispatch_path(
            "affine_qmv_fast_aligned_u4_gs64_residual_f32",
            1,
            out_dim,
            in_dim,
        );
        profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(1, out_groups, 1), MTLSize::new(64, 1, 1));
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(true)
    }

    #[inline]
    fn encode_resident_affine_qmv_u4(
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
        group_size: usize,
        bits: usize,
        groups: usize,
    ) -> Result<()> {
        let fast_dims = [
            checked_u32(out_dim, "fast out_dim")?,
            checked_u32(in_dim, "fast in_dim")?,
            checked_u32(packed_cols, "fast packed_cols")?,
            checked_u32(groups, "fast groups")?,
        ];
        let (pipeline, kernel_name) = if out_dim.is_multiple_of(8) {
            (
                &self.affine_qmv_fast_aligned_u4_gs64_f32,
                "affine_qmv_fast_aligned_u4_gs64_f32",
            )
        } else {
            (
                &self.affine_qmv_fast_u4_gs64_f32,
                "affine_qmv_fast_u4_gs64_f32",
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), packed_offset);
        encoder.set_buffer(2, Some(scales), scales_offset);
        encoder.set_buffer(3, Some(biases), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &fast_dims, "fast_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                if out_dim.is_multiple_of(8) {
                    "affine_qmv_u4_aligned_gs64"
                } else {
                    "affine_qmv_u4_tail_gs64"
                },
                batch,
                in_dim,
                out_dim,
                group_size,
                bits,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "batch")?,
                checked_nsuint(out_dim.div_ceil(8), "fast out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    #[inline]
    fn encode_resident_affine_qmv_u8(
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
        group_size: usize,
        bits: usize,
        groups: usize,
    ) -> Result<()> {
        let fast_dims = [
            checked_u32(out_dim, "fast u8 out_dim")?,
            checked_u32(in_dim, "fast u8 in_dim")?,
            checked_u32(packed_cols, "fast u8 packed_cols")?,
            checked_u32(groups, "fast u8 groups")?,
        ];
        let use_dot4 = self.kernel_profile.qmv_u8_dot4;
        let use_tg256 = !use_dot4 && self.kernel_profile.qmv_u8_tg256;
        let use_tg128 = !use_dot4 && !use_tg256 && self.kernel_profile.qmv_u8_tg128;
        let rows_per_threadgroup = if use_tg256 {
            32
        } else if use_tg128 {
            16
        } else {
            8
        };
        let threads_per_threadgroup = if use_tg256 {
            256
        } else if use_tg128 {
            128
        } else {
            64
        };
        let (pipeline, profile_label, kernel_name) = match (
            group_size == FAST_QMV_GROUP_SIZE,
            use_dot4,
            use_tg256,
            use_tg128,
        ) {
            (true, true, _, _) => (
                &self.affine_qmv_fast_aligned_u8_gs64_dot4_f32,
                "affine_qmv_u8_gs64_dot4",
                "affine_qmv_fast_aligned_u8_gs64_dot4_f32",
            ),
            (false, true, _, _) => (
                &self.affine_qmv_fast_aligned_u8_gs128_dot4_f32,
                "affine_qmv_u8_gs128_dot4",
                "affine_qmv_fast_aligned_u8_gs128_dot4_f32",
            ),
            (true, false, true, _) => (
                &self.affine_qmv_fast_aligned_u8_gs64_tg256_f32,
                "affine_qmv_u8_gs64_tg256",
                "affine_qmv_fast_aligned_u8_gs64_tg256_f32",
            ),
            (false, false, true, _) => (
                &self.affine_qmv_fast_aligned_u8_gs128_tg256_f32,
                "affine_qmv_u8_gs128_tg256",
                "affine_qmv_fast_aligned_u8_gs128_tg256_f32",
            ),
            (true, false, false, true) => (
                &self.affine_qmv_fast_aligned_u8_gs64_tg128_f32,
                "affine_qmv_u8_gs64_tg128",
                "affine_qmv_fast_aligned_u8_gs64_tg128_f32",
            ),
            (false, false, false, true) => (
                &self.affine_qmv_fast_aligned_u8_gs128_tg128_f32,
                "affine_qmv_u8_gs128_tg128",
                "affine_qmv_fast_aligned_u8_gs128_tg128_f32",
            ),
            (true, false, false, false) => (
                &self.affine_qmv_fast_aligned_u8_gs64_f32,
                "affine_qmv_u8_gs64",
                "affine_qmv_fast_aligned_u8_gs64_f32",
            ),
            (false, false, false, false) => (
                &self.affine_qmv_fast_aligned_u8_gs128_f32,
                "affine_qmv_u8_gs128",
                "affine_qmv_fast_aligned_u8_gs128_f32",
            ),
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), packed_offset);
        encoder.set_buffer(2, Some(scales), scales_offset);
        encoder.set_buffer(3, Some(biases), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, &fast_dims, "fast_u8_dims")?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                profile_label,
                batch,
                in_dim,
                out_dim,
                group_size,
                bits,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.observe(|| trace_dispatch_path(kernel_name, batch, out_dim, in_dim));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(batch, "batch")?,
                checked_nsuint(out_dim.div_ceil(rows_per_threadgroup), "fast u8 out groups")?,
                1,
            ),
            MTLSize::new(threads_per_threadgroup, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, output_buffer);
        Ok(())
    }

    #[inline]
    fn encode_resident_affine_fallback(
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
        dims: &[u32; 4],
        quant: &[u32; 4],
    ) -> Result<()> {
        encoder.set_compute_pipeline_state(&self.affine_matmul_rhs_t_u32_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), packed_offset);
        encoder.set_buffer(2, Some(scales), scales_offset);
        encoder.set_buffer(3, Some(biases), biases_offset);
        encoder.set_buffer(4, Some(output_buffer), 0);
        set_u32_bytes(&encoder, 5, dims, "dims")?;
        set_u32_bytes(&encoder, 6, quant, "quant")?;
        encoder.choice(crate::chrome_trace::paths::Choice::Simd);
        encoder
            .observe(|| trace_dispatch_path("affine_matmul_rhs_t_u32_f32", batch, out_dim, in_dim));
        self.dispatch_qmv(encoder, &self.affine_matmul_rhs_t_u32_f32, out_dim, batch)
    }
}

/// Tells whether `buffer` holds at least `n` f32.
#[cfg(feature = "tts")]
fn f32_buffer_fits(buffer: &BufferRef, n: usize) -> bool {
    (n as u64)
        .checked_mul(4)
        .is_some_and(|bytes| buffer.length() >= bytes)
}

/// Aligned u6 gs64 view of a weight: `(packed, scales, biases, offsets, dims)`
/// if the aligned u6 qmv would handle it, `None` otherwise.
#[allow(
    clippy::type_complexity,
    reason = "local view of the aligned u6 qmv bindings"
)]
#[cfg(feature = "tts")]
fn aligned_u6_view(
    weight: &MetalLinearWeightBuffers,
    in_dim: usize,
) -> Result<Option<([(&BufferRef, NSUInteger); 3], [u32; 4], usize)>> {
    let MetalLinearWeightBuffers::AffineQuantized {
        packed,
        packed_offset,
        scales,
        scales_offset,
        biases,
        biases_offset,
        out_dim,
        in_dim: weight_in,
        packed_cols,
        group_size,
        bits,
        groups,
    } = weight
    else {
        return Ok(None);
    };
    if *bits != FAST_QMV_U6_BITS
        || *group_size != FAST_QMV_GROUP_SIZE
        || *weight_in != in_dim
        || !in_dim.is_multiple_of(512)
        || *out_dim % 8 != 0
        || *out_dim == 0
        || !AffineMatmulKernel::FastQmvU6.supports_offsets(
            *packed_offset,
            *scales_offset,
            *biases_offset,
        )
    {
        return Ok(None);
    }
    let dims = [
        checked_u32(*out_dim, "fused qmv u6 out_dim")?,
        checked_u32(in_dim, "fused qmv u6 in_dim")?,
        checked_u32(*packed_cols, "fused qmv u6 packed_cols")?,
        checked_u32(*groups, "fused qmv u6 groups")?,
    ];
    Ok(Some((
        [
            (packed.as_ref(), *packed_offset),
            (scales.as_ref(), *scales_offset),
            (biases.as_ref(), *biases_offset),
        ],
        dims,
        *out_dim,
    )))
}

impl MetalExecutor {
    /// Tells whether `weight` is aligned u6 gs64 on input `in_dim`, the condition of the
    /// fused u6 qmv below.
    #[cfg(feature = "tts")]
    pub(crate) fn is_aligned_u6_weight(weight: &MetalLinearWeightBuffers, in_dim: usize) -> bool {
        matches!(aligned_u6_view(weight, in_dim), Ok(Some(_)))
    }

    /// Aligned u6 gs64 qmv written at `output_offset` bytes of `output_buffer`
    /// (one `[1, out_dim]` f32 row). Returns `false` with nothing encoded if the
    /// weight is out of scope. Each row is computed as in the
    /// projection alone: three calls on q, k, v replace the concatenated QKV
    /// without copying the weights.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows `u32`.
    #[cfg(feature = "tts")]
    pub(crate) fn encode_qmv_u6_at(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        weight: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
        output_offset: NSUInteger,
        in_dim: usize,
    ) -> Result<bool> {
        let Some((bind, dims, out_dim)) = aligned_u6_view(weight, in_dim)? else {
            return Ok(false);
        };
        encoder.set_compute_pipeline_state(&self.affine_qmv_fast_aligned_u6_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        for (slot, (buffer, offset)) in (1..).zip(bind) {
            encoder.set_buffer(slot, Some(buffer), offset);
        }
        encoder.set_buffer(4, Some(output_buffer), output_offset);
        set_u32_bytes(encoder, 5, &dims, "qmv_u6_at_dims")?;
        crate::chrome_trace::paths::Choice::Qmv.record();
        trace_dispatch_path("affine_qmv_fast_aligned_u6_gs64_f32", 1, out_dim, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(1, checked_nsuint(out_dim / 8, "qmv u6 at groups")?, 1),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(true)
    }

    /// gate + up + SwiGLU u6 in one dispatch (TTS frame of the code predictor).
    ///
    /// Each output equals, bit for bit, `swiglu(qmv(gate), qmv(up))` of the
    /// separate kernels. Returns `false` with nothing encoded if a weight is not aligned
    /// u6 gs64, if the gate and up shapes differ or do not output
    /// `out_dim`, or if a buffer is too short.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows `u32`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoder: bound buffers and checked dimensions"
    )]
    #[cfg(feature = "tts")]
    pub(crate) fn encode_gate_up_swiglu_u6_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        gate: &MetalLinearWeightBuffers,
        up: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<bool> {
        let (Some((gate_bind, gate_dims, weight_out)), Some((up_bind, up_dims, _))) =
            (aligned_u6_view(gate, in_dim)?, aligned_u6_view(up, in_dim)?)
        else {
            return Ok(false);
        };
        if gate_dims != up_dims
            || weight_out != out_dim
            || !f32_buffer_fits(lhs_buffer, in_dim)
            || !f32_buffer_fits(output_buffer, out_dim)
        {
            return Ok(false);
        }
        encoder.set_compute_pipeline_state(&self.affine_gate_up_swiglu_aligned_u6_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        for (slot, (buffer, offset)) in (1..).zip(gate_bind.into_iter().chain(up_bind)) {
            encoder.set_buffer(slot, Some(buffer), offset);
        }
        encoder.set_buffer(7, Some(output_buffer), 0);
        set_u32_bytes(encoder, 8, &gate_dims, "gate_up_u6_dims")?;
        crate::chrome_trace::paths::Choice::Qmv.record();
        trace_dispatch_path(
            "affine_gate_up_swiglu_aligned_u6_gs64_f32",
            1,
            out_dim,
            in_dim,
        );
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(1, checked_nsuint(out_dim / 8, "gate_up u6 groups")?, 1),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(true)
    }

    /// u6 qmv followed by `output = residual + qmv` in one dispatch, bit for bit
    /// the aligned qmv then `weighted_sum_add_topk` at score 1. Returns `false`
    /// with nothing encoded if the weight is not aligned u6 gs64, does not output
    /// `out_dim`, or if a buffer is too short.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows `u32`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoder: bound buffers and checked dimensions"
    )]
    #[cfg(feature = "tts")]
    pub(crate) fn encode_qmv_u6_residual_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        weight: &MetalLinearWeightBuffers,
        residual_buffer: &BufferRef,
        output_buffer: &BufferRef,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<bool> {
        let Some((bind, dims, weight_out)) = aligned_u6_view(weight, in_dim)? else {
            return Ok(false);
        };
        if weight_out != out_dim
            || !f32_buffer_fits(lhs_buffer, in_dim)
            || !f32_buffer_fits(residual_buffer, out_dim)
            || !f32_buffer_fits(output_buffer, out_dim)
        {
            return Ok(false);
        }
        encoder.set_compute_pipeline_state(&self.affine_qmv_residual_aligned_u6_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        for (slot, (buffer, offset)) in (1..).zip(bind) {
            encoder.set_buffer(slot, Some(buffer), offset);
        }
        encoder.set_buffer(4, Some(residual_buffer), 0);
        encoder.set_buffer(5, Some(output_buffer), 0);
        set_u32_bytes(encoder, 6, &dims, "qmv_u6_residual_dims")?;
        crate::chrome_trace::paths::Choice::Qmv.record();
        trace_dispatch_path(
            "affine_qmv_residual_aligned_u6_gs64_f32",
            1,
            out_dim,
            in_dim,
        );
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(1, checked_nsuint(out_dim / 8, "qmv u6 residual groups")?, 1),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(true)
    }

    /// Aligned u6 gs64 q, k and v (three non-concatenated views) in one dispatch,
    /// rows written back to back in `output_buffer`. Each row equals, bit for bit,
    /// that of [`Self::encode_qmv_u6_at`]. Returns `None` with nothing
    /// encoded if a weight is out of scope, if the three differ in input
    /// or if the output buffer is too short; otherwise the number of rows.
    ///
    /// # Errors
    ///
    /// Returns an error if a dimension overflows `u32`.
    #[cfg(feature = "tts")]
    pub(crate) fn encode_qkv3_u6_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        parts: [&MetalLinearWeightBuffers; 3],
        output_buffer: &BufferRef,
        in_dim: usize,
    ) -> Result<Option<usize>> {
        let mut binds = Vec::with_capacity(9);
        let mut rows = [0_usize; 3];
        let mut shared: Option<[u32; 4]> = None;
        for (part, rows) in parts.iter().zip(&mut rows) {
            let Some((bind, dims, out_dim)) = aligned_u6_view(part, in_dim)? else {
                return Ok(None);
            };
            // Same input, packed columns and groups: only dims.x differs.
            if shared.is_some_and(|seen| seen[1..] != dims[1..]) {
                return Ok(None);
            }
            shared = Some(dims);
            binds.extend(bind);
            *rows = out_dim;
        }
        let Some(mut dims) = shared else {
            return Ok(None);
        };
        let total = rows.iter().sum::<usize>();
        if !f32_buffer_fits(lhs_buffer, in_dim) || !f32_buffer_fits(output_buffer, total) {
            return Ok(None);
        }
        dims[0] = checked_u32(total, "qkv3 u6 rows")?;
        let split = [
            checked_u32(rows[0], "qkv3 u6 fin q")?,
            checked_u32(rows[0] + rows[1], "qkv3 u6 fin k")?,
        ];
        encoder.set_compute_pipeline_state(&self.affine_qkv3_aligned_u6_gs64_f32);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        for (slot, (buffer, offset)) in (1..).zip(binds) {
            encoder.set_buffer(slot, Some(buffer), offset);
        }
        encoder.set_buffer(10, Some(output_buffer), 0);
        set_u32_bytes(encoder, 11, &dims, "qkv3_u6_dims")?;
        set_u32_bytes(encoder, 12, &split, "qkv3_u6_split")?;
        crate::chrome_trace::paths::Choice::Qmv.record();
        trace_dispatch_path("affine_qkv3_aligned_u6_gs64_f32", 1, total, in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(1, checked_nsuint(total / 8, "qkv3 u6 groups")?, 1),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier_buffer(encoder, output_buffer);
        Ok(Some(total))
    }
}
