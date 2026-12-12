//! Dense-replace GEMV: int8 weights and the decode arena's existing f32 inputs.
use super::*;

impl MetalExecutor {
    /// Verification and other small row batches deliberately loop over GEMV.
    /// Row prefill intercepts these weights with W8A8 before reaching here.
    #[expect(
        clippy::too_many_arguments,
        reason = "Resident GEMV buffers and dimensions"
    )]
    pub(super) fn encode_w8a16_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        rows: usize,
        k: usize,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
    ) -> Result<usize> {
        let MetalLinearWeightBuffers::Int8 {
            values,
            scales,
            out_dim: n,
            in_dim,
        } = weight
        else {
            return Err(InferError::Config("W8A16 requires int8 weights".into()));
        };
        let cells = checked_len(*n, k, "W8A16 weights")?;
        let input_bytes =
            checked_len(checked_len(rows, k, "W8A16 input")?, 4, "W8A16 input bytes")?;
        let output_bytes = checked_len(
            checked_len(rows, *n, "W8A16 output")?,
            4,
            "W8A16 output bytes",
        )?;
        let scale_bytes = checked_len(*n, 4, "W8A16 scales")?;
        if rows == 0
            || *n == 0
            || k == 0
            || k != *in_dim
            || values.length() < cells as u64
            || scales.length() < scale_bytes as u64
            || input.length() < input_bytes as u64
            || output.length() < output_bytes as u64
        {
            return Err(InferError::Dimension(
                "invalid W8A16 dimensions or buffer ranges".into(),
            ));
        }
        let dims = [checked_u32(*n, "W8A16 N")?, checked_u32(k, "W8A16 K")?];
        let pipeline = self.qmvt_pipeline("qmv_w8a16_f32")?;
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(1, Some(values), 0);
        encoder.set_buffer(2, Some(scales), 0);
        set_u32_bytes(encoder, 4, &dims, "W8A16 dimensions")?;
        for row in 0..rows {
            encoder.set_buffer(0, Some(input), (row * k * 4) as u64);
            encoder.set_buffer(3, Some(output), (row * *n * 4) as u64);
            trace_dispatch_path("qmv_w8a16_f32", 1, *n, k);
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(1, n.div_ceil(8) as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        post_dispatch_barrier_buffer(encoder, output);
        Ok(*n)
    }
}
