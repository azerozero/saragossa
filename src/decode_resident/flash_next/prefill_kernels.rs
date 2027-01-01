//! Pipelines used only by multi-row FAST prefill.

use metal::{ComputePipelineState, Device};

use super::super::kernels::{compile_kernel, compile_kernels};
use crate::{InferError, Result};

/// Exact fallbacks when FAST down or injection declines the bf16 mirror.
pub(super) struct HcInvKernels {
    pub(super) down: ComputePipelineState,
    pub(super) inject: ComputePipelineState,
}

/// FAST pipelines, separate from decode and verification.
pub(crate) struct FastPrefillKernels {
    pub(super) qsa_onepass: Option<ComputePipelineState>,
    pub(super) qsa_onepass_bf16_kv: Option<ComputePipelineState>,
    /// The implicit default declined a failed build; keep the f32 reader.
    qsa_bf16_kv_declined: bool,
    pub(super) hc_mix_rows_local: ComputePipelineState,
    pub(super) hc_combine_norm_rows: ComputePipelineState,
    pub(super) hc_norm_mirror_rows: ComputePipelineState,
    pub(super) hc_inv: Option<HcInvKernels>,
    pub(super) ple_gate_rows: ComputePipelineState,
    pub(super) ple_conv_add_rows: ComputePipelineState,
}

impl FastPrefillKernels {
    pub(super) fn new(device: &Device) -> Result<Self> {
        let inverse = crate::runtime_flags::qwen4_hc_inv_norm();
        let mut names = vec![
            "flash_next_hc_mix_rows_local_f32",
            "flash_next_hc_combine_norm_rows_f32",
            "flash_next_hc_norm_mirror_rows_f32",
            "flash_next_ple_gate_rows_f32",
            "flash_next_ple_conv_add_rows_f32",
        ];
        if inverse {
            names.extend([
                "flash_next_hc_down_inv_rows",
                "flash_next_hc_inject_inv_rows",
            ]);
        }
        let mut pipelines = compile_kernels(
            device,
            concat!(
                include_str!("hc_partials.metal"),
                include_str!("hc_down_rows.metal"),
                include_str!("../../metal_backend/hc_inv_norm.metal"),
                include_str!("prefill_kernels.metal"),
                include_str!("hc_combine_norm.metal")
            ),
            &names,
            false,
        )?
        .into_iter();
        let mut next = || {
            pipelines
                .next()
                .ok_or_else(|| InferError::Metal("FAST prefill pipeline missing".into()))
        };
        let kernels = Self {
            qsa_onepass: if crate::runtime_flags::qwen4_qsa_onepass_enabled()
                && crate::metal_backend::supports_native_nax(device)
            {
                static WARNED: std::sync::Once = std::sync::Once::new();
                crate::runtime_flags::build_default_kernel(
                    "SARAGOSSA_QWEN4_QSA_ONEPASS",
                    crate::runtime_flags::qwen4_qsa_onepass_override(),
                    &WARNED,
                    || {
                        compile_qsa_onepass(
                            device,
                            include_str!("qsa_onepass.metal"),
                            "flash_next_qsa_onepass_d256_gqa8",
                        )
                    },
                )?
            } else {
                None
            },
            qsa_onepass_bf16_kv: None,
            qsa_bf16_kv_declined: false,
            hc_mix_rows_local: next()?,
            hc_combine_norm_rows: next()?,
            hc_norm_mirror_rows: next()?,
            ple_gate_rows: next()?,
            ple_conv_add_rows: next()?,
            hc_inv: if inverse {
                Some(HcInvKernels {
                    down: next()?,
                    inject: next()?,
                })
            } else {
                None
            },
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

    /// Build the separate reader only when a sparse request needs it.
    pub(super) fn prepare_qsa_bf16_kv(&mut self, device: &Device) -> Result<bool> {
        if self.qsa_onepass.is_none() || !crate::runtime_flags::qwen4_qsa_bf16_kv_enabled() {
            return Ok(false);
        }
        if self.qsa_onepass_bf16_kv.is_none() && !self.qsa_bf16_kv_declined {
            static WARNED: std::sync::Once = std::sync::Once::new();
            self.qsa_onepass_bf16_kv = crate::runtime_flags::build_default_kernel(
                "SARAGOSSA_QWEN4_QSA_BF16_KV",
                crate::runtime_flags::qwen4_qsa_bf16_kv_override(),
                &WARNED,
                || {
                    compile_qsa_onepass(
                        device,
                        include_str!("qsa_onepass_bf16_kv.metal"),
                        "flash_next_qsa_onepass_bf16_kv_d256_gqa8",
                    )
                },
            )?;
            self.qsa_bf16_kv_declined = self.qsa_onepass_bf16_kv.is_none();
        }
        Ok(self.qsa_onepass_bf16_kv.is_some())
    }
}

fn compile_qsa_onepass(device: &Device, source: &str, name: &str) -> Result<ComputePipelineState> {
    let pso = compile_kernel(device, source, name)?;
    if pso.thread_execution_width() != 32 || pso.max_total_threads_per_threadgroup() < 64 {
        return Err(InferError::Metal(
            "one-pass QSA requires two 32-lane SIMD groups".into(),
        ));
    }
    Ok(pso)
}
