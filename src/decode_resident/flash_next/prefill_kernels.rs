//! Pipelines used only by multi-row FAST prefill.

use metal::{ComputePipelineState, Device};

use super::super::kernels::compile_kernels;
use crate::{InferError, Result};

/// PLE batching and HC fusion pipelines, separate from decode and verification.
pub(crate) struct FastPrefillKernels {
    pub(super) hc_mix_rows_local: ComputePipelineState,
    pub(super) hc_combine_norm_rows: ComputePipelineState,
    pub(super) hc_norm_mirror_rows: ComputePipelineState,
    pub(super) hc_inject_n4: ComputePipelineState,
    pub(super) ple_gate_rows: ComputePipelineState,
    pub(super) ple_conv_add_rows: ComputePipelineState,
}

impl FastPrefillKernels {
    pub(super) fn new(device: &Device) -> Result<Self> {
        let mut pipelines = compile_kernels(
            device,
            include_str!("prefill_kernels.metal"),
            &[
                "flash_next_hc_mix_rows_local_f32",
                "flash_next_hc_combine_norm_rows_f32",
                "flash_next_hc_norm_mirror_rows_f32",
                "flash_next_hc_inject_n4_bf16",
                "flash_next_ple_gate_rows_f32",
                "flash_next_ple_conv_add_rows_f32",
            ],
            false,
        )?
        .into_iter();
        let mut next = || {
            pipelines
                .next()
                .ok_or_else(|| InferError::Metal("FAST prefill pipeline missing".into()))
        };
        let kernels = Self {
            hc_mix_rows_local: next()?,
            hc_combine_norm_rows: next()?,
            hc_norm_mirror_rows: next()?,
            hc_inject_n4: next()?,
            ple_gate_rows: next()?,
            ple_conv_add_rows: next()?,
        };
        if kernels
            .hc_combine_norm_rows
            .max_total_threads_per_threadgroup()
            < 1024
            || kernels.hc_combine_norm_rows.thread_execution_width() != 32
        {
            return Err(InferError::Metal(
                "Flash-Next fused HC norm requires 1024 threads and 32 lanes".into(),
            ));
        }
        Ok(kernels)
    }
}
