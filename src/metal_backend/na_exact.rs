//! Exact-weight NA GEMM (`SARAGOSSA_RUST_NA_EXACT`, default `b` in the row-exact
//! scope of the Flash-Next row prefill, off elsewhere), see
//! `na_exact.metal`. The integer codes go through the MMA, the affine factor
//! is applied per group in f32, and the activations are split into residual
//! pieces (f32-level error against an f64 reference). Not bit-equal to the
//! one-row kernels: gated by the frozen K criterion, not by identity.

use super::*;

/// Below one 64-row M tile the row kernels stay cheaper.
pub(crate) const NA_EXACT_MIN_BATCH: usize = 32;

/// Shapes the exact kernel covers, when the flag is on.
pub(super) fn can_use_na_exact_buffers(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    group_size: usize,
    bits: usize,
) -> bool {
    super::flags::na_exact_variant().is_some()
        && batch >= NA_EXACT_MIN_BATCH
        && matches!(bits, 3 | 4 | 5 | 6 | 8)
        && matches!(group_size, 32 | 64 | 128)
        && in_dim.is_multiple_of(64)
        && in_dim.is_multiple_of(group_size)
        && out_dim.is_multiple_of(64)
}

/// [`can_use_na_exact_buffers`] for an owned affine weight.
pub(super) fn can_use_na_exact(
    batch: usize,
    in_dim: usize,
    weight: &AffineQuantizedTensor,
) -> bool {
    let Some(out_dim) = fast_affine_qmv_out_dim(weight) else {
        return false;
    };
    matches!(weight.shape(), [_, weight_in_dim] if *weight_in_dim == in_dim)
        && can_use_na_exact_buffers(batch, in_dim, out_dim, weight.group_size(), weight.bits())
}

impl MetalExecutor {
    /// Pipelines of `na_exact.metal`, compiled on first use (precise mode: the
    /// residual split must not be reassociated).
    pub(super) fn na_exact_pipeline(&self, name: &str) -> Result<ComputePipelineState> {
        let mut cache = self
            .qmvt_pipelines
            .lock()
            .map_err(|_| InferError::Metal("na_exact pipeline cache poisoned".into()))?;
        if let Some(pipeline) = cache.get(name) {
            return Ok(pipeline.clone());
        }
        let mut library = self
            .na_exact_library
            .lock()
            .map_err(|_| InferError::Metal("na_exact library poisoned".into()))?;
        if library.is_none() {
            let source = format!(
                "{}{}\n{}",
                super::flags::nax_source_prelude(),
                include_str!("na_gemm.metal"),
                include_str!("na_exact.metal")
            );
            *library = Some(super::pipelines::compile_library(
                &self.device,
                &source,
                false,
                "na_exact",
            )?);
        }
        let library = library
            .as_ref()
            .ok_or_else(|| InferError::Metal("na_exact library missing".into()))?;
        let pipeline = super::pipelines::pipeline(library, &self.device, name)?;
        cache.insert(name.to_owned(), pipeline.clone());
        Ok(pipeline)
    }

    /// `output[batch, out_dim] = lhs[batch, in_dim] · W^T`, W affine
    /// (`bits`, `group_size`), through the split pre-pass then the GEMM.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: buffers, offsets and dimensions are explicit"
    )]
    pub(super) fn encode_affine_qmm_na_exact_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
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
        bits: usize,
    ) -> Result<()> {
        let variant = super::flags::na_exact_variant()
            .ok_or_else(|| InferError::Config("na_exact: exact NA is off on this path".into()))?;
        if !can_use_na_exact_buffers(batch, in_dim, out_dim, group_size, bits) {
            return Err(InferError::Dimension(format!(
                "na_exact: unsupported shape batch={batch} in={in_dim} out={out_dim} gs={group_size} bits={bits}"
            )));
        }
        let pieces_per_row = if variant == 'a' { 3 } else { 2 };
        let split = self.na_exact_pipeline(&format!("na_exact_split_{variant}_gs{group_size}"))?;
        let gemm = self.na_exact_pipeline(&format!(
            "gemm_nax_qb_exact_{variant}_u{bits}_gs{group_size}"
        ))?;
        let lhs_len = checked_len(batch, in_dim, "na_exact lhs")?;
        // bf16 and f16 pieces are both 2 bytes wide.
        let pieces = self.private_bf16_buffer(
            checked_len(pieces_per_row, lhs_len, "na_exact pieces")?,
            "na_exact_pieces",
        )?;
        let sums = self.private_f32_buffer(
            checked_len(batch, in_dim / group_size, "na_exact sums")?,
            "na_exact_sums",
        )?;
        let rscale = self.private_f32_buffer(batch, "na_exact_rscale")?;
        let mk = [
            checked_u32(batch, "na_exact batch")?,
            checked_u32(in_dim, "na_exact in_dim")?,
        ];
        encoder.set_compute_pipeline_state(&split);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(&pieces), 0);
        encoder.set_buffer(2, Some(&sums), 0);
        encoder.set_buffer(3, Some(&rscale), 0);
        encoder.set_bytes(4, 8, mk.as_ptr().cast::<std::ffi::c_void>());
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(batch, "na_exact split rows")?, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier_buffers(encoder, &[&pieces, &sums, &rscale]);
        encode_na_exact_gemm(
            encoder,
            &gemm,
            [
                (&pieces, 0),
                (packed_buffer, packed_offset),
                (scales_buffer, scales_offset),
                (biases_buffer, biases_offset),
                (output_buffer, 0),
                (&sums, 0),
                (&rscale, 0),
            ],
            [
                checked_u32(batch, "na_exact batch")?,
                checked_u32(out_dim, "na_exact out_dim")?,
                checked_u32(in_dim, "na_exact in_dim")?,
            ],
        );
        Ok(())
    }
}

/// Shared by production and the S1 control, including its GEMM-only cell.
/// Shapes have already passed the exact kernel's dimension checks.
pub(super) fn encode_na_exact_gemm(
    encoder: &ComputeCommandEncoderRef,
    gemm: &ComputePipelineState,
    buffers: [(&BufferRef, NSUInteger); 7],
    shape: [u32; 3],
) {
    let [batch, out_dim, in_dim] = shape;
    // `uint3` takes 16 bytes in MSL. Sums/rscale follow the shape at slot 5.
    let mnk = [batch, out_dim, in_dim, 0];
    encoder.set_compute_pipeline_state(gemm);
    for (slot, (buffer, offset)) in [0, 1, 2, 3, 4, 6, 7].into_iter().zip(buffers) {
        encoder.set_buffer(slot, Some(buffer), offset);
    }
    encoder.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
    trace_dispatch_path(
        "gemm_nax_qb_exact",
        batch as usize,
        out_dim as usize,
        in_dim as usize,
    );
    profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(u64::from(batch).div_ceil(64), u64::from(out_dim) / 64, 1),
        MTLSize::new(256, 1, 1),
    );
    // The pooled pieces/sums/rscale are rewritten by the next exact matmul.
    post_dispatch_barrier_buffers(
        encoder,
        &[buffers[4].0, buffers[0].0, buffers[5].0, buffers[6].0],
    );
}
