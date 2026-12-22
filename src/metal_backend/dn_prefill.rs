//! Optional Flash-Next prefill kernels. Keep their compiler cost and errors
//! local to the requested experiment, including on machines without NAX.

use super::*;

pub(super) type LazyPipeline = OnceLock<std::result::Result<ComputePipelineState, String>>;

pub(super) fn eligible(
    spec: LinearAttentionStepSpec,
    rows: usize,
    captures: bool,
    bf16_state: bool,
) -> bool {
    rows > 1
        && !captures
        && !bf16_state
        && spec.l2_qk_sigmoid_gate
        && spec.conv_kernel_dim == 4
        && spec.key_head_dim == 128
        && spec.value_head_dim == 128
        && spec.num_key_heads > 0
        && spec.num_value_heads > 0
        && spec.num_value_heads.is_multiple_of(spec.num_key_heads)
        && eligibility::fast_prefill_matmuls_active()
        && !verify_strict_active()
}

impl MetalExecutor {
    fn dn_pipeline<'a>(
        &self,
        slot: &'a LazyPipeline,
        source: &str,
        name: &str,
        threads: u64,
    ) -> Result<&'a ComputePipelineState> {
        slot.get_or_init(|| {
            let library =
                compile_library(&self.device, source, true, name).map_err(|e| e.to_string())?;
            let pso = pipeline(&library, &self.device, name).map_err(|e| e.to_string())?;
            if pso.thread_execution_width() != 32
                || pso.max_total_threads_per_threadgroup() < threads
            {
                return Err(format!("{name} needs {threads} threads with SIMD width 32"));
            }
            Ok(pso)
        })
        .as_ref()
        .map_err(|error| InferError::Metal(error.clone()))
    }

    pub(super) fn encode_dn_pipelined(
        &self,
        encoder: &ComputeCommandEncoderRef,
        inputs: [&BufferRef; 5],
        state: &BufferRef,
        output: &BufferRef,
        rows: usize,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let scan = StatefulScan::new(rows, [spec.num_value_heads, 128, 128], state, output)?;
        let dims = [
            scan.steps,
            checked_u32(spec.num_key_heads, "DeltaNet key heads")?,
            checked_u32(spec.num_value_heads, "DeltaNet value heads")?,
            0,
        ];
        encoder.set_compute_pipeline_state(self.dn_pipeline(
            &self.dn_pipelined,
            include_str!("dn_pipelined.metal"),
            "dn_pipelined",
            128,
        )?);
        for (index, input) in inputs.into_iter().enumerate() {
            encoder.set_buffer(index as u64, Some(input), 0);
        }
        scan.bind_in_place(encoder, [5, 5], 6);
        set_u32_bytes(encoder, 7, &dims, "dn_pipelined_dims")?;
        trace_dispatch_path("dn_pipelined", rows, spec.num_value_heads, 128);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(128 / 16, u64::from(dims[2]), 1),
            MTLSize::new(128, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }
}
