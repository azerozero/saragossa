//! Flash-Next prefill kernels. Compile only on the first eligible dispatch.

use super::*;
use crate::runtime_flags::DnU8Gemm;
use std::sync::Once;

fn bf16_warning_target(
    scan: bool,
    prework: bool,
    scan_override: Option<bool>,
) -> Option<&'static str> {
    // Prework is opt-in, while FAST can enable the scan implicitly.
    match (scan && scan_override == Some(true), prework) {
        (true, true) => Some("DN_PIPELINED and DN_PREWORK"),
        (true, false) => Some("DN_PIPELINED"),
        (false, true) => Some("DN_PREWORK"),
        (false, false) => None,
    }
}

#[test]
fn bf16_warning_names_only_explicit_requests() {
    assert_eq!(bf16_warning_target(true, false, None), None);
    assert_eq!(bf16_warning_target(true, true, None), Some("DN_PREWORK"));
    assert_eq!(
        bf16_warning_target(false, true, Some(false)),
        Some("DN_PREWORK")
    );
    assert_eq!(
        bf16_warning_target(true, false, Some(true)),
        Some("DN_PIPELINED")
    );
    assert_eq!(
        bf16_warning_target(true, true, Some(true)),
        Some("DN_PIPELINED and DN_PREWORK")
    );
}

pub(super) fn select(
    [scan, prework]: [bool; 2],
    spec: LinearAttentionStepSpec,
    rows: usize,
    captures: bool,
    bf16_state: bool,
    fused_seq: bool,
    aligned: bool,
) -> [bool; 2] {
    let scan = scan && rows >= 2;
    let prework = prework && rows >= 3;
    if (!scan && !prework)
        || captures
        || !spec.l2_qk_sigmoid_gate
        || spec.conv_kernel_dim != 4
        || spec.key_head_dim != 128
        || spec.value_head_dim != 128
        || spec.num_key_heads == 0
        || spec.num_value_heads == 0
        || !spec.num_value_heads.is_multiple_of(spec.num_key_heads)
        || verify_strict_active()
    {
        return [false; 2];
    }

    static FAST: Once = Once::new();
    static BF16: Once = Once::new();
    static SEQ: Once = Once::new();
    static LAYOUT: Once = Once::new();
    if !crate::runtime_flags::qwen4_prefill_fast() {
        FAST.call_once(|| {
            stderrln!("saragossa: DeltaNet prefill options ignored because FAST is off");
        });
        return [false; 2];
    }
    // Other models also call the batched linear-attention dispatcher.
    if !eligibility::fast_prefill_matmuls_active() {
        return [false; 2];
    }
    if bf16_state {
        let scan_override = crate::runtime_flags::qwen4_dn_pipelined_override();
        if let Some(target) = bf16_warning_target(scan, prework, scan_override) {
            BF16.call_once(|| {
                stderrln!("saragossa: {target} ignored with bf16 SSM state");
            });
        }
        return [false; 2];
    }
    if scan && !fused_seq && crate::runtime_flags::qwen4_dn_pipelined_override() == Some(true) {
        SEQ.call_once(|| {
            stderrln!(
                "saragossa: DN_PIPELINED ignored because SARAGOSSA_RUST_LINEAR_ROWS_SEQ_DELTA=0"
            );
        });
    }
    if prework && !aligned {
        LAYOUT.call_once(|| {
            stderrln!("saragossa: DN_PREWORK ignored because the projection layout is misaligned");
        });
    }
    [scan && fused_seq, prework && aligned]
}

impl LinearAttentionStepSpec {
    pub(super) fn batched_rows(self) -> bool {
        self.conv_kernel_dim == 4
            && self.key_head_dim == 128
            && self.value_head_dim == 128
            && linear_delta_dk128_enabled()
            && linear_rows_batched_enabled()
    }
}

fn fast_projection(
    spec: LinearAttentionStepSpec,
    rows: usize,
    batched: bool,
    captures: bool,
) -> bool {
    batched
        && rows >= 32
        && !captures
        && spec.l2_qk_sigmoid_gate
        && spec.num_key_heads == 16
        && spec.num_value_heads == 32
        && eligibility::fast_prefill_matmuls_active()
        && !verify_strict_active()
}

/// NOTE: QSA has the same output projection dimensions. Only the batched
/// Flash-Next DeltaNet caller selects a schedule. NaxFrag assumes native
/// cooperative tensor lanes even if an older device compiles the NA library.
pub(super) fn u8_gemm(
    spec: LinearAttentionStepSpec,
    rows: usize,
    batched: bool,
    captures: bool,
    native_nax: bool,
) -> Option<DnU8Gemm> {
    let mode = crate::runtime_flags::qwen4_dn_u8_gemm()?;
    if !native_nax {
        if crate::runtime_flags::qwen4_dn_u8_gemm_override() == Some(true) {
            static WARNED: Once = Once::new();
            WARNED.call_once(|| {
                stderrln!("saragossa: DN_U8_GEMM ignored because native NAX is unavailable");
            });
        }
        return None;
    }
    fast_projection(spec, rows, batched, captures).then_some(mode)
}

impl MetalLinearWeightBuffers {
    /// Keep the scratch estimate and dispatch limited to the measured f32 pair.
    pub(crate) fn dn_ba_nax(
        &self,
        spec: LinearAttentionStepSpec,
        rows: usize,
        captures: bool,
    ) -> bool {
        crate::runtime_flags::qwen4_dn_ba_nax()
            && matches!(
                self,
                Self::Dense {
                    in_dim: 2048,
                    out_dim: 64,
                    ..
                }
            )
            && fast_projection(spec, rows, spec.batched_rows(), captures)
    }
}

impl MetalExecutor {
    pub(super) fn encode_dn_ba_projection(
        &self,
        encoder: impl DispatchEncoder,
        prepared: &mut LinearNaxInput<'_>,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        spec: LinearAttentionStepSpec,
        captures: bool,
    ) -> Result<usize> {
        let (input, [rows, k]) = prepared.source();
        if weight.dn_ba_nax(spec, rows, captures) {
            self.encode_linear_prepared_or_fallback(encoder, prepared, weight, output, true)
        } else {
            self.encode_matmul_weight_buffers(encoder, input, rows, k, weight, output, false)
        }
    }

    pub(super) fn dn_u8_pipeline(
        &self,
        mode: DnU8Gemm,
    ) -> Result<Option<(&'static str, &ComputePipelineState)>> {
        let (index, name) = match mode {
            DnU8Gemm::Simd4x1 => (0, "dn_u8_gemm_4x1"),
            DnU8Gemm::Simd2x2 => (1, "dn_u8_gemm_2x2"),
        };
        // NOTE: Keep the shared NA library byte-for-byte unchanged, even
        // when comparing these schedules against the current FAST pipeline.
        let pso = cached_pipeline(&self.dn_u8_gemm[index], || {
            static WARNED: Once = Once::new();
            crate::runtime_flags::build_default_kernel(
                crate::runtime_flags::DN_U8_GEMM,
                crate::runtime_flags::qwen4_dn_u8_gemm_override(),
                &WARNED,
                || {
                    let library = cached_pipeline(&self.dn_u8_library, || {
                        let source = format!(
                            "{}{}\n{}",
                            flags::nax_source_prelude(),
                            self.na_source,
                            include_str!("dn_u8.metal")
                        );
                        compile_library(&self.device, &source, true, "DeltaNet u8")
                    })?;
                    self.checked_dn_pipeline(library, name, 128)
                },
            )
        })?;
        Ok(pso.as_ref().map(|pso| (name, pso)))
    }

    fn compile_dn_pipeline(
        &self,
        source: &str,
        name: &str,
        threads: u64,
    ) -> Result<ComputePipelineState> {
        let library = compile_library(&self.device, source, true, name)?;
        self.checked_dn_pipeline(&library, name, threads)
    }

    fn checked_dn_pipeline(
        &self,
        library: &metal::Library,
        name: &str,
        threads: u64,
    ) -> Result<ComputePipelineState> {
        let pso = pipeline(library, &self.device, name)?;
        if pso.thread_execution_width() != 32 || pso.max_total_threads_per_threadgroup() < threads {
            return Err(InferError::Metal(format!(
                "{name} needs {threads} threads with SIMD width 32"
            )));
        }
        Ok(pso)
    }

    /// A declined scan leaves the encoder and recurrent state untouched.
    pub(super) fn try_encode_dn_pipelined(
        &self,
        encoder: impl DispatchEncoder,
        inputs: [&BufferRef; 5],
        state: &BufferRef,
        output: &BufferRef,
        rows: usize,
        spec: LinearAttentionStepSpec,
    ) -> Result<bool> {
        let Some(pipeline) = cached_pipeline(&self.dn_pipelined, || {
            static WARNED: Once = Once::new();
            let source = include_str!("dn_pipelined.metal");
            crate::runtime_flags::build_default_kernel(
                "SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED",
                crate::runtime_flags::qwen4_dn_pipelined_override(),
                &WARNED,
                || self.compile_dn_pipeline(source, "dn_pipelined", 128),
            )
        })?
        else {
            return Ok(false);
        };
        let scan = StatefulScan::new(rows, [spec.num_value_heads, 128, 128], state, output)?;
        let dims = [
            scan.steps,
            checked_u32(spec.num_key_heads, "DeltaNet key heads")?,
            checked_u32(spec.num_value_heads, "DeltaNet value heads")?,
            0,
        ];
        encoder.bind_pipeline(pipeline)?;
        for (index, input) in inputs.into_iter().enumerate() {
            encoder.set_buffer(index as u64, Some(input), 0);
        }
        scan.bind_in_place(&encoder, [5, 5], 6);
        set_u32_bytes(&encoder, 7, &dims, "dn_pipelined_dims")?;
        encoder.observe(|| trace_dispatch_path("dn_pipelined", rows, spec.num_value_heads, 128));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(128 / 16, u64::from(dims[2]), 1),
            MTLSize::new(128, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(true)
    }
}

// NOTE: Shorter chunks retain some old history and use the original state shift.
fn prework_supported(rows: usize, layout: LinearAttnBatchLayout) -> bool {
    rows >= 3 && layout.qkv_stride.is_multiple_of(4) && layout.gate_stride.is_multiple_of(4)
}

pub(super) fn vector_prework(
    rows: usize,
    layout: LinearAttnBatchLayout,
    z_offset: u64,
    z_stride: usize,
) -> bool {
    prework_supported(rows, layout) && z_offset.is_multiple_of(16) && z_stride.is_multiple_of(4)
}

impl MetalExecutor {
    pub(super) fn encode_dn_prework(
        &self,
        encoder: impl DispatchEncoder,
        inputs: [&BufferRef; 7],
        outputs: [&BufferRef; 5],
        rows: usize,
        spec: LinearAttentionStepSpec,
        layout: LinearAttnBatchLayout,
    ) -> Result<()> {
        if !prework_supported(rows, layout) {
            return Err(InferError::Dimension(format!(
                "DeltaNet prework needs at least 3 rows and strides divisible by 4, got {rows} rows, QKV {}, gate {}",
                layout.qkv_stride, layout.gate_stride
            )));
        }
        let dims = [
            checked_u32(spec.num_key_heads, "DeltaNet key heads")?,
            checked_u32(spec.num_value_heads, "DeltaNet value heads")?,
            checked_u32(rows, "DeltaNet rows")?,
            0,
        ];
        let strides = [
            checked_u32(layout.qkv_stride / 4, "DeltaNet QKV stride")?,
            checked_u32(layout.gate_stride, "DeltaNet gate stride")?,
        ];
        encoder.bind_pipeline(cached_pipeline(&self.dn_prework, || {
            self.compile_dn_pipeline(include_str!("dn_prework.metal"), "dn_prework", 32)
        })?)?;
        for (i, input) in inputs.into_iter().chain(outputs).enumerate() {
            let offset = match i {
                1 => layout.beta_offset,
                2 => layout.gate_offset,
                _ => 0,
            };
            encoder.set_buffer(i as u64, Some(input), offset);
        }
        set_u32_bytes(&encoder, 12, &dims, "dn_prework_dims")?;
        set_u32_bytes(&encoder, 13, &strides, "dn_prework_strides")?;
        encoder.observe(|| trace_dispatch_path("dn_prework", rows, spec.num_value_heads, 128));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                2 * u64::from(dims[0]) + u64::from(dims[1]),
                u64::from(dims[2]) - 2,
                1,
            ),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    pub(super) fn encode_dn_norm_gate(
        &self,
        encoder: impl DispatchEncoder,
        buffers: [&BufferRef; 4],
        z_offset: u64,
        z_stride: usize,
        rows: usize,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let strides = [
            checked_u32(spec.num_value_heads * 32, "DeltaNet Y stride")?,
            checked_u32(z_stride / 4, "DeltaNet Z stride")?,
        ];
        encoder.bind_pipeline(cached_pipeline(&self.dn_norm_gate, || {
            self.compile_dn_pipeline(include_str!("dn_prework.metal"), "dn_norm_gate", 32)
        })?)?;
        for (i, buffer) in buffers.into_iter().enumerate() {
            encoder.set_buffer(i as u64, Some(buffer), if i == 1 { z_offset } else { 0 });
        }
        set_u32_bytes(&encoder, 4, &strides, "dn_norm_gate_strides")?;
        set_f32_bytes(&encoder, 5, &[spec.rms_eps], "dn_norm_gate_eps")?;
        encoder.observe(|| trace_dispatch_path("dn_norm_gate", rows, spec.num_value_heads, 128));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(spec.num_value_heads as u64, rows as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }
}
