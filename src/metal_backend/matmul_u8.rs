//! FAST u8 tile geometry, checked views and deterministic split-K encoding.

use super::*;
use crate::runtime_flags::DnU8Gemm;

pub(super) const U8_PARTIALS: &str = "qwen4_u8_split_partials";
pub(super) const U8_UNROLL_BASE: usize = 12;
const U8_HC_DOWN_BASE: usize = U8_UNROLL_BASE + 2;
pub(super) const U8_MIN_ROWS: usize = 32;
pub(super) const U8_PIPELINES: [&str; U8_HC_DOWN_BASE + 2] = [
    "gemm_nax_u8_gs64_m32n32",
    "gemm_nax_u8_gs64_m32n32_vec",
    "gemm_nax_u8_gs64_m32n64",
    "gemm_nax_u8_gs64_m32n64_vec",
    "gemm_nax_u8_gs64_m64n64",
    "gemm_nax_u8_gs64_m64n64_vec",
    "gemm_nax_u8_gs128_m32n32",
    "gemm_nax_u8_gs128_m32n32_vec",
    "gemm_nax_u8_gs128_m32n64",
    "gemm_nax_u8_gs128_m32n64_vec",
    "gemm_nax_u8_gs128_m64n64",
    "gemm_nax_u8_gs128_m64n64_vec",
    "gemm_nax_u8_gs64_m64n64_vec_unroll",
    "gemm_nax_u8_gs128_m64n64_vec_unroll",
    "gemm_nax_u8_gs64_m64n32",
    "gemm_nax_u8_gs64_m64n32_vec",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct U8TiledPlan {
    pub(super) bm: usize,
    pub(super) bn: usize,
    pub(super) split_k: usize,
    pub(super) pipeline: usize,
}

/// Pin the consumer before its producer repurposes an f32 scratch slot as
/// packed bf16. Once produced, this input must never reach an f32 fallback.
pub(super) struct Bf16Projection<'a> {
    view: U8TiledWeight<'a>,
    plan: U8TiledPlan,
    rows: usize,
    kernel: Option<(&'static str, &'a ComputePipelineState)>,
}

impl Bf16Projection<'_> {
    pub(super) fn encode(
        self,
        executor: &MetalExecutor,
        encoder: impl DispatchEncoder,
        input: &BufferRef,
        output: &BufferRef,
    ) -> Result<()> {
        executor.dispatch_u8_kernel(
            encoder,
            input,
            &self.view,
            output,
            self.rows.into(),
            self.plan,
            self.kernel,
        )
    }
}

/// A checked affine buffer view, shared by the linear and prepared QSA paths.
pub(super) struct U8TiledWeight<'a> {
    pub(super) packed: &'a BufferRef,
    pub(super) scales: &'a BufferRef,
    pub(super) biases: &'a BufferRef,
    pub(super) offsets: [u64; 3],
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) gs: usize,
}

impl<'a> U8TiledWeight<'a> {
    pub(super) fn from_weight(weight: &'a MetalLinearWeightBuffers) -> Option<Self> {
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            scales,
            biases,
            packed_offset,
            scales_offset,
            biases_offset,
            out_dim,
            in_dim,
            group_size,
            packed_cols,
            groups,
            bits: 8,
        } = weight
        else {
            return None;
        };
        if !matches!(*group_size, 64 | 128)
            || *packed_cols != *in_dim / 4
            || *groups != *in_dim / *group_size
        {
            return None;
        }
        Some(Self {
            packed,
            scales,
            biases,
            offsets: [*packed_offset, *scales_offset, *biases_offset],
            n: *out_dim,
            k: *in_dim,
            gs: *group_size,
        })
    }

    fn valid(&self, rows: usize) -> bool {
        self.n.is_multiple_of(32) && self.valid_view(rows)
    }

    /// Bounds and scalar alignments common to tiled GEMM and resident QMV.
    pub(super) fn valid_view(&self, rows: usize) -> bool {
        let Self { n, k, gs, .. } = *self;
        if rows == 0
            || n == 0
            || k == 0
            || !matches!(gs, 64 | 128)
            || !k.is_multiple_of(gs)
            || [rows, n, k].into_iter().any(|v| v > i32::MAX as usize)
            || [(rows, k), (rows, n), (n, k)]
                .into_iter()
                .any(|(a, b)| a.checked_mul(b).is_none_or(|v| v > u32::MAX as usize))
        {
            return false;
        }
        [
            (self.packed, self.offsets[0], n * (k / 4), 4),
            (self.scales, self.offsets[1], n * (k / gs), 2),
            (self.biases, self.offsets[2], n * (k / gs), 2),
        ]
        .into_iter()
        .all(|(buffer, offset, len, bytes)| {
            offset.is_multiple_of(bytes)
                && (len as u64)
                    .checked_mul(bytes)
                    .and_then(|len| offset.checked_add(len))
                    .is_some_and(|end| end <= buffer.length())
        })
    }
}

impl MetalExecutor {
    fn supports_u8_tile(&self, index: usize, threads: u64) -> bool {
        self.qwen4_u8_tiled[index].as_ref().is_some_and(|pso| {
            pso.thread_execution_width() == 32 && pso.max_total_threads_per_threadgroup() >= threads
        })
    }

    #[cfg(test)]
    pub(crate) fn clear_hc_down_wide_pipelines(&mut self) {
        self.qwen4_u8_tiled[U8_HC_DOWN_BASE] = None;
        self.qwen4_u8_tiled[U8_HC_DOWN_BASE + 1] = None;
    }

    /// Widen only the checked gs64 32x32 scalar/vector pair. Keep the
    /// original split-K partitions, reduction order and scratch allocation.
    pub(super) fn hc_down_plan(&self, plan: U8TiledPlan) -> U8TiledPlan {
        if !matches!(plan.pipeline, 0 | 1) || crate::runtime_flags::qwen4_hc_down_tile() != 64 {
            return plan;
        }
        let pipeline = U8_HC_DOWN_BASE + plan.pipeline;
        if !self.supports_u8_tile(pipeline, 64) {
            return plan;
        }
        U8TiledPlan {
            bm: 64,
            pipeline,
            ..plan
        }
    }

    /// No allocations or encoding on decline. Policy is supplied by the FAST
    /// caller so this same selector also describes the memory-budget requests.
    pub(super) fn u8_tiled_plan(
        &self,
        weight: &U8TiledWeight<'_>,
        rows: usize,
        narrow: bool,
        vector: bool,
        split: bool,
    ) -> Option<U8TiledPlan> {
        if !weight.valid(rows) {
            return None;
        }
        let (bm, bn, geometry) = if narrow && weight.n <= 256 {
            (32, 32, 0)
        } else if narrow && weight.n <= 1024 && weight.n.is_multiple_of(64) {
            (32, 64, 1)
        } else if weight.n.is_multiple_of(64) {
            (64, 64, 2)
        } else {
            return None;
        };
        // The scalar member remains legal for four-byte-aligned views. C alone
        // falls back to T for such views; A/B can still use their scalar member.
        let vector = vector && weight.offsets[0].is_multiple_of(16);
        let pipeline = usize::from(weight.gs == 128) * 6 + geometry * 2 + usize::from(vector);
        let threads = ((bm / 32) * (bn / 32) * 32) as u64;
        // Card 39 keeps the 128-thread, 2x2-simdgroup vector geometry. Missing
        // or unsupported unrolled pipelines fall back to the same vec member.
        let unrolled = U8_UNROLL_BASE + usize::from(weight.gs == 128);
        let pipeline = if vector
            && bm == 64
            && bn == 64
            && crate::runtime_flags::qwen4_u8_unroll()
            && self.supports_u8_tile(unrolled, threads)
        {
            unrolled
        } else {
            pipeline
        };
        if !self.supports_u8_tile(pipeline, threads) {
            return None;
        }
        let split_k = if split && bm == 32 && rows <= 1024 && weight.k >= 128 {
            2
        } else {
            1
        };
        if split_k > 1 && self.qwen4_u8_reduce.is_none() {
            return None;
        }
        Some(U8TiledPlan {
            bm,
            bn,
            split_k,
            pipeline,
        })
    }

    pub(super) fn fast_u8_linear_plan(
        &self,
        weight: &MetalLinearWeightBuffers,
        rows: usize,
    ) -> Option<U8TiledPlan> {
        use crate::runtime_flags::{
            qwen4_shared_tiled, qwen4_u8_loader, qwen4_u8_narrow, qwen4_u8_split_k,
        };
        let view = U8TiledWeight::from_weight(weight)?;
        // Keep small-row production fallbacks; the G0 harness calls the family
        // directly at M=1/31 to exercise masked fragments.
        if rows < U8_MIN_ROWS || !qmm_na_fused_tiled_enabled() {
            return None;
        }
        let shared = view.gs == 128 && qwen4_shared_tiled();
        let narrow = qwen4_u8_narrow() && view.n <= 1024;
        let vector = qwen4_u8_loader() && view.offsets[0].is_multiple_of(16);
        if (view.gs == 128 && !shared) || (!shared && !narrow && !vector) {
            return None;
        }
        self.u8_tiled_plan(&view, rows, narrow, vector, qwen4_u8_split_k())
    }

    /// Reuse the same FAST plan and, for DeltaNet, the same optional
    /// schedule as the ordinary f32-input dispatcher.
    pub(super) fn bf16_projection<'a>(
        &'a self,
        weight: &'a MetalLinearWeightBuffers,
        rows: usize,
        k: usize,
        mode: Option<DnU8Gemm>,
    ) -> Result<Option<Bf16Projection<'a>>> {
        if verify_strict_active() || !crate::runtime_flags::qwen4_prefill_no_cast() {
            return Ok(None);
        }
        let Some(plan) = self.fast_u8_linear_plan(weight, rows) else {
            return Ok(None);
        };
        let Some(view) = U8TiledWeight::from_weight(weight).filter(|v| v.k == k) else {
            return Ok(None);
        };
        let kernel = self.dn_kernel(mode, plan, &view)?;
        Ok(Some(Bf16Projection {
            view,
            plan,
            rows,
            kernel,
        }))
    }

    /// NOTE: Only substitute the aligned, unsplit gs64 vector kernel. This
    /// keeps the existing loader and unroll switches, view checks and scratch
    /// budget authoritative for both joined and separate QKV and Z weights.
    fn dn_kernel(
        &self,
        mode: Option<DnU8Gemm>,
        plan: U8TiledPlan,
        view: &U8TiledWeight<'_>,
    ) -> Result<Option<(&'static str, &ComputePipelineState)>> {
        match mode {
            Some(mode)
                if plan.pipeline == U8_UNROLL_BASE
                    && plan.split_k == 1
                    && matches!((view.n, view.k), (12288 | 8192 | 4096, 2048) | (2048, 4096)) =>
            {
                self.dn_u8_pipeline(mode)
            }
            _ => Ok(None),
        }
    }

    pub(super) fn encode_dn_projection(
        &self,
        encoder: impl DispatchEncoder,
        prepared: &mut LinearNaxInput<'_>,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        mode: Option<DnU8Gemm>,
    ) -> Result<()> {
        let (input, [rows, k]) = prepared.source();
        if let Some((plan, view)) = mode.and_then(|_| {
            Some((
                self.fast_u8_linear_plan(weight, rows)?,
                U8TiledWeight::from_weight(weight)?,
            ))
        }) {
            if let Some(kernel) = self.dn_kernel(mode, plan, &view)? {
                self.validate_linear_fallback_buffers(input, rows, k, weight, output)?;
                let lhs = prepared.bf16_input(self, encoder)?;
                return self.dispatch_u8_kernel(
                    encoder,
                    lhs,
                    &view,
                    output,
                    rows.into(),
                    plan,
                    Some(kernel),
                );
            }
        }
        self.encode_linear_prepared_or_fallback(
            encoder,
            prepared,
            weight,
            output,
            eligibility::fast_prefill_matmuls_active(),
        )
        .map(|_| ())
    }

    pub(super) fn u8_tiled_scratch_key(
        &self,
        plan: U8TiledPlan,
        rows: usize,
        n: usize,
    ) -> Option<ScratchBufferKey> {
        (plan.split_k > 1).then(|| {
            ScratchBufferKey::current(
                U8_PARTIALS,
                rows * n * plan.split_k,
                MetalBufferElement::F32,
            )
        })
    }

    /// The caller has already converted the unchanged input once. Split-K
    /// partials share the existing scratch cache and are fully overwritten.
    pub(super) fn dispatch_u8_tiled(
        &self,
        encoder: impl DispatchEncoder,
        lhs: &BufferRef,
        weight: &U8TiledWeight<'_>,
        output: &BufferRef,
        batch: super::matmul_linear::LinearNaxRows,
        plan: U8TiledPlan,
    ) -> Result<()> {
        self.dispatch_u8_kernel(encoder, lhs, weight, output, batch, plan, None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "checked tile, buffers and selected pipeline"
    )]
    fn dispatch_u8_kernel(
        &self,
        encoder: impl DispatchEncoder,
        lhs: &BufferRef,
        weight: &U8TiledWeight<'_>,
        output: &BufferRef,
        batch: super::matmul_linear::LinearNaxRows,
        plan: U8TiledPlan,
        dn_kernel: Option<(&'static str, &ComputePipelineState)>,
    ) -> Result<()> {
        let rows = batch.active;
        if !weight.valid(rows)
            || lhs.length() < byte_len::<u16>(checked_len(rows, weight.k, "u8 lhs")?)?
            || output.length() < byte_len::<f32>(checked_len(rows, weight.n, "u8 out")?)?
            || !matches!(plan.split_k, 1 | 2)
        {
            return Err(InferError::Dimension("FAST u8 buffer span mismatch".into()));
        }
        let (label, pso) = if let Some(kernel) = dn_kernel {
            // NOTE: DeltaNet kernels ignore the split index and write the full tile.
            if plan.split_k != 1 {
                return Err(InferError::Config(
                    "DeltaNet u8 does not support split-K".into(),
                ));
            }
            kernel
        } else {
            let pso = self
                .qwen4_u8_tiled
                .get(plan.pipeline)
                .and_then(Option::as_ref)
                .ok_or_else(|| InferError::Config("FAST u8 pipeline unavailable".into()))?;
            (U8_PIPELINES[plan.pipeline], pso)
        };
        let count = checked_len(rows, weight.n, "u8 output")?;
        let partials = if plan.split_k > 1 {
            Some(self.private_f32_buffer(batch.partials_len(weight.n, plan.split_k)?, U8_PARTIALS)?)
        } else {
            None
        };
        let target = partials.as_deref().unwrap_or(output);
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(lhs), 0);
        encoder.set_buffer(1, Some(weight.packed), weight.offsets[0]);
        encoder.set_buffer(2, Some(weight.scales), weight.offsets[1]);
        encoder.set_buffer(3, Some(weight.biases), weight.offsets[2]);
        encoder.set_buffer(4, Some(target), 0);
        set_u32_bytes(
            &encoder,
            5,
            &[
                checked_u32(rows, "u8 rows")?,
                checked_u32(weight.n, "u8 N")?,
                checked_u32(weight.k, "u8 K")?,
                plan.split_k as u32,
            ],
            "u8 tiled dimensions",
        )?;
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(
                label, rows, weight.k, weight.n, weight.gs, 8,
            ))
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Nax);
        encoder.observe(|| trace_dispatch_path(label, rows, weight.n, weight.k));
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                (weight.n / plan.bn) as u64,
                rows.div_ceil(plan.bm) as u64,
                plan.split_k as u64,
            ),
            MTLSize::new(((plan.bm / 32) * (plan.bn / 32) * 32) as u64, 1, 1),
        );
        post_dispatch_barrier_buffer(&encoder, target);
        if let Some(partials) = partials {
            let reduce = self
                .qwen4_u8_reduce
                .as_ref()
                .ok_or_else(|| InferError::Config("FAST u8 split reduction unavailable".into()))?;
            encoder.bind_pipeline(reduce)?;
            encoder.set_buffer(0, Some(&partials), 0);
            encoder.set_buffer(1, Some(output), 0);
            set_u32_bytes(
                &encoder,
                2,
                &[
                    checked_u32(count, "u8 reduction count")?,
                    plan.split_k as u32,
                ],
                "u8 reduction dimensions",
            )?;
            encoder.observe(|| {
                trace_dispatch_path("gemm_nax_u8_reduce", rows, weight.n, plan.split_k)
            });
            self.dispatch_1d(encoder, reduce, count)?;
            post_dispatch_barrier_buffer(&encoder, output);
        }
        Ok(())
    }

    /// C also reaches QSA's prepared-input and ordinary tiled dispatches.
    /// This route preserves T's 64x64 geometry and allocates no new scratch.
    pub(super) fn try_dispatch_u8_loader(
        &self,
        encoder: impl DispatchEncoder,
        lhs: &BufferRef,
        weight: &U8TiledWeight<'_>,
        output: &BufferRef,
        rows: usize,
    ) -> Result<bool> {
        if !crate::runtime_flags::qwen4_u8_loader()
            || !super::eligibility::fast_prefill_matmuls_active()
            || verify_strict_active()
            || !weight.offsets[0].is_multiple_of(16)
        {
            return Ok(false);
        }
        let Some(plan) = self.u8_tiled_plan(weight, rows, false, true, false) else {
            return Ok(false);
        };
        self.dispatch_u8_tiled(encoder, lhs, weight, output, rows.into(), plan)?;
        Ok(true)
    }
}
