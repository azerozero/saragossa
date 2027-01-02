//! Grouped MoE prefill on NAX. Quantized SwiGLU reads packed weights directly.
//! Qwen4 FAST can use compact segments instead of padding each expert's rows.
//! The bf16 ReLU² pair consumes compact tiles from the Olala GPU prefix scan.
//! Each projection takes one dispatch and shares the same slot permutation.

use super::*;
use crate::runtime_flags::TiledPrecision;

impl MetalMoeSharedWeights {
    /// The checkpoint router is immutable. Keep its f32 buffer for decode
    /// and exact fallback, and round once for all FAST chunks.
    pub(crate) fn prepare_router_bf16(
        &mut self,
        executor: &MetalExecutor,
        router: &Linear,
    ) -> Result<()> {
        if let (
            MetalLinearWeightBuffers::Dense {
                rhs_bf16,
                in_dim,
                out_dim,
                ..
            },
            LinearWeight::Dense(source),
        ) = (&mut self.router, router.weight())
        {
            let data = source.data();
            // The CPU RNE upload agrees with bfloat(float) for finite,
            // normal checkpoint values. Leave exceptional inputs to Metal.
            if source.shape() == [*out_dim, *in_dim]
                && data.iter().all(|&x| x == 0.0 || x.is_normal())
            {
                *rhs_bf16 = Some(executor.weight_buffer_from_f32_as_bf16(data)?);
            }
        }
        Ok(())
    }
}

/// N columns (and K step) of a tile of the tiled grouped kernels.
const COOP_TILED_BN: usize = 64;

#[cfg(test)]
thread_local! {
    /// Routed coop MoE calls served by the tiled kernels on this thread.
    static MOE_COOP_TILED_TRACE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Counter of routed coop MoE calls served by the tiled kernels on this
/// thread: proves the path taken.
#[cfg(test)]
pub(crate) fn moe_coop_tiled_trace_for_test() -> usize {
    MOE_COOP_TILED_TRACE.with(std::cell::Cell::get)
}

/// Below this density, uniform routing doubles the padding at BM32.
/// The 256/top-8 and 512/top-10 probes then measure a regression.
/// At 16 slots/expert, the gain depends on routing: keep BM32, already measured
/// faster on 256 experts at 512 tokens with the kbench routing.
fn softmax_coop_tiled_dense_enough(rows: usize, top_k: usize, experts: usize) -> bool {
    rows.saturating_mul(top_k) >= experts.saturating_mul(MOE_COOP_TILE_M)
}

fn coop_tiled_route_enabled(
    rows: usize,
    top_k: usize,
    experts: usize,
    score: crate::RouterScore,
) -> bool {
    #[cfg(test)]
    if let Some(forced) = flags::flint_moe_coop_tiled_override() {
        return forced;
    }
    flint_moe_coop_tiled_enabled()
        && (matches!(score, crate::RouterScore::Sigmoid)
            || softmax_coop_tiled_dense_enough(rows, top_k, experts))
}

#[cfg(test)]
#[test]
fn softmax_coop_tiled_padding_boundary() {
    for (experts, top_k, last_sparse) in [(256, 8, 511), (512, 10, 819)] {
        assert!(!softmax_coop_tiled_dense_enough(64, top_k, experts));
        assert!(!softmax_coop_tiled_dense_enough(
            last_sparse,
            top_k,
            experts
        ));
        assert!(softmax_coop_tiled_dense_enough(
            last_sparse + 1,
            top_k,
            experts
        ));
        assert!(softmax_coop_tiled_dense_enough(4096, top_k, experts));
    }
}

/// Grid of the grouped kernels: (M tiles, N tiles).
fn coop_grid(max_m: usize, n: usize, tiled: bool) -> MTLSize {
    if tiled {
        MTLSize::new(
            (max_m / MOE_COOP_TILED_BM) as u64,
            n.div_ceil(COOP_TILED_BN) as u64,
            1,
        )
    } else {
        MTLSize::new((max_m / MOE_COOP_TILE_M) as u64, n.div_ceil(32) as u64, 1)
    }
}

/// Threads per threadgroup: one simdgroup (16 × 32) or four (tiled, 2 × 2).
fn coop_threads(tiled: bool) -> MTLSize {
    MTLSize::new(if tiled { 128 } else { 32 }, 1, 1)
}

/// Preconditions of the tiled kernels, without a mask: u4, M in whole tiles
/// of [`MOE_COOP_TILED_BM`], N and K multiples of 64.
fn check_coop_tiled_shape(bits: usize, max_m: usize, n: usize, k: usize) -> Result<()> {
    if bits != FAST_QMV_BITS
        || !max_m.is_multiple_of(MOE_COOP_TILED_BM)
        || !n.is_multiple_of(COOP_TILED_BN)
        || !k.is_multiple_of(COOP_TILED_BN)
    {
        return Err(InferError::Dimension(format!(
            "tiled coop requires u4, M%{MOE_COOP_TILED_BM}, N%64 and K%64: u{bits} M={max_m} N={n} K={k}"
        )));
    }
    Ok(())
}

impl MetalExecutor {
    #[cfg(test)]
    pub(crate) fn grouped_relu2_cached_for_test(&self) -> [bool; 2] {
        [
            self.na_grouped_relu2.get().is_some(),
            self.na_grouped_relu2_precise.get().is_some(),
        ]
    }

    /// Both halves must be available before the caller can switch from
    /// slot-major to expert-major hidden rows of the selected width.
    pub(crate) fn grouped_relu2_pipelines(
        &self,
        precision: TiledPrecision,
    ) -> Option<&[ComputePipelineState; 2]> {
        let (cache, gather, scatter) = match precision {
            TiledPrecision::Fast => (
                &self.na_grouped_relu2,
                "gemm_nax_grouped_bf16_relu2",
                "gemm_nax_grouped_bf16_scatter",
            ),
            TiledPrecision::Precise => (
                &self.na_grouped_relu2_precise,
                "gemm_nax_grouped_bf16_relu2_precise",
                "gemm_nax_grouped_bf16_scatter_precise",
            ),
        };
        cache
            .get_or_init(|| {
                let compile =
                    |name| pipelines::na_pipeline(&self.device, self.na_library.as_ref(), name);
                Some([compile(gather)?, compile(scatter)?])
            })
            .as_ref()
    }

    /// Grouped GEMM + fused GATHER (gate/up): reads f32 `input[token]` via `perm`, no a_padded.
    #[expect(
        clippy::too_many_arguments,
        reason = "fused grouped GEMM: buffers + dims"
    )]
    fn encode_coop_qb_grouped_gather(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        weight: &StackedAffineBuffers,
        out: &BufferRef,
        tile_expert: &BufferRef,
        perm: &BufferRef,
        max_m: usize,
        n: usize,
        k: usize,
        top_k: usize,
    ) -> Result<()> {
        if weight.bits != 8 || weight.group_size != 64 {
            return Err(InferError::Config("coop gather exige u8 gs64".into()));
        }
        let pso = self
            .na_gemm_coop_qb_grouped_gather
            .as_ref()
            .ok_or_else(|| InferError::Config("coop_qb_grouped_gather: NA indispo".into()))?;
        let mnkt = [
            checked_u32(max_m, "g m")?,
            checked_u32(n, "g n")?,
            checked_u32(k, "g k")?,
            checked_u32(top_k, "g tk")?,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(&weight.packed), weight.packed_offset);
        encoder.set_buffer(2, Some(&weight.scales), weight.scales_offset);
        encoder.set_buffer(3, Some(&weight.biases), weight.biases_offset);
        encoder.set_buffer(4, Some(out), 0);
        encoder.set_buffer(5, Some(tile_expert), 0);
        encoder.set_buffer(6, Some(perm), 0);
        encoder.set_bytes(7, 16, mnkt.as_ptr().cast::<c_void>());
        crate::chrome_trace::paths::Choice::Nax.record();
        trace_dispatch_path("gemm_nax_coop_qb_grouped_gather", max_m, n, k);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new((max_m / 16) as u64, n.div_ceil(32) as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Grouped gate+up GEMM + fused SwiGLU: writes bf16 hidden directly.
    /// `tiled` selects the tiled u4 kernel ([`MOE_COOP_TILED_BM`] × 64), whose
    /// `tile_expert` tiles are [`MOE_COOP_TILED_BM`] rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "fused grouped GEMM: buffers + dims"
    )]
    fn encode_coop_qb_grouped_gate_up_swiglu(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        gate: &StackedAffineBuffers,
        up: &StackedAffineBuffers,
        hidden_bf16: &BufferRef,
        tile_expert: &BufferRef,
        perm: &BufferRef,
        max_m: usize,
        n: usize,
        k: usize,
        top_k: usize,
        tiled: bool,
    ) -> Result<()> {
        if gate.bits != up.bits || gate.group_size != 64 || up.group_size != 64 {
            return Err(InferError::Config(format!(
                "fused coop swiglu requires identical bits and gs64, got gate=u{} gs{} up=u{} gs{}",
                gate.bits, gate.group_size, up.bits, up.group_size
            )));
        }
        if gate.experts != up.experts
            || gate.out_dim != up.out_dim
            || gate.in_dim != up.in_dim
            || gate.packed_cols != up.packed_cols
            || gate.groups != up.groups
            || gate.out_dim != n
            || gate.in_dim != k
        {
            return Err(InferError::Dimension(format!(
                "fused coop swiglu dims gate=[e{} n{} k{}] up=[e{} n{} k{}] expected n={n} k={k}",
                gate.experts, gate.out_dim, gate.in_dim, up.experts, up.out_dim, up.in_dim
            )));
        }
        let (pso, kernel_name) = if tiled {
            check_coop_tiled_shape(gate.bits, max_m, n, k)?;
            (
                self.na_gemm_coop_qb_grouped_gate_up_swiglu_u4_tiled
                    .as_ref(),
                "gemm_nax_coop_qb_grouped_gate_up_swiglu_u4_tiled",
            )
        } else if gate.bits == FAST_QMV_BITS {
            (
                self.na_gemm_coop_qb_grouped_gate_up_swiglu_u4.as_ref(),
                "gemm_nax_coop_qb_grouped_gate_up_swiglu_u4",
            )
        } else if gate.bits == 8 {
            (
                self.na_gemm_coop_qb_grouped_gate_up_swiglu.as_ref(),
                "gemm_nax_coop_qb_grouped_gate_up_swiglu",
            )
        } else {
            return Err(InferError::Config(format!(
                "fused coop swiglu bits not supported u{}",
                gate.bits
            )));
        };
        let pso = pso.ok_or_else(|| InferError::Config(format!("{kernel_name}: NA indispo")))?;
        let mnkt = [
            checked_u32(max_m, "gu m")?,
            checked_u32(n, "gu n")?,
            checked_u32(k, "gu k")?,
            checked_u32(top_k, "gu tk")?,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(&gate.packed), gate.packed_offset);
        encoder.set_buffer(2, Some(&gate.scales), gate.scales_offset);
        encoder.set_buffer(3, Some(&gate.biases), gate.biases_offset);
        encoder.set_buffer(4, Some(&up.packed), up.packed_offset);
        encoder.set_buffer(5, Some(&up.scales), up.scales_offset);
        encoder.set_buffer(6, Some(&up.biases), up.biases_offset);
        encoder.set_buffer(7, Some(hidden_bf16), 0);
        encoder.set_buffer(8, Some(tile_expert), 0);
        encoder.set_buffer(9, Some(perm), 0);
        encoder.set_bytes(10, 16, mnkt.as_ptr().cast::<c_void>());
        #[cfg(all(test, feature = "devtools"))]
        row_trace::trace_swiglu(self, encoder, kernel_name, n)?;
        crate::chrome_trace::paths::Choice::Nax.record();
        trace_dispatch_path(kernel_name, max_m, n, k);
        profile_dispatch();
        encoder.dispatch_thread_groups(coop_grid(max_m, n, tiled), coop_threads(tiled));
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Grouped GEMM + fused SCATTER (down): writes `C[slot]` via `perm`, no down_res/scatter.
    #[expect(
        clippy::too_many_arguments,
        reason = "fused grouped GEMM: buffers + dims"
    )]
    fn encode_coop_qb_grouped_scatter(
        &self,
        encoder: &ComputeCommandEncoderRef,
        a_bf16: &BufferRef,
        weight: &StackedAffineBuffers,
        scratch_down: &BufferRef,
        tile_expert: &BufferRef,
        perm: &BufferRef,
        max_m: usize,
        n: usize,
        k: usize,
        tiled: bool,
    ) -> Result<()> {
        if weight.group_size != 64 {
            return Err(InferError::Config(format!(
                "coop scatter requires gs64, got bits={} gs={}",
                weight.bits, weight.group_size
            )));
        }
        let (pso, kernel_name) = if tiled {
            check_coop_tiled_shape(weight.bits, max_m, n, k)?;
            (
                self.na_gemm_coop_qb_grouped_scatter_u4_tiled.as_ref(),
                "gemm_nax_coop_qb_grouped_scatter_u4_tiled",
            )
        } else if weight.bits == FAST_QMV_BITS {
            (
                self.na_gemm_coop_qb_grouped_scatter_u4.as_ref(),
                "gemm_nax_coop_qb_grouped_scatter_u4",
            )
        } else if weight.bits == 8 {
            (
                self.na_gemm_coop_qb_grouped_scatter.as_ref(),
                "gemm_nax_coop_qb_grouped_scatter",
            )
        } else {
            return Err(InferError::Config(format!(
                "coop scatter bits not supported u{}",
                weight.bits
            )));
        };
        let pso = pso.ok_or_else(|| InferError::Config(format!("{kernel_name}: NA indispo")))?;
        let mnk = [
            checked_u32(max_m, "s m")?,
            checked_u32(n, "s n")?,
            checked_u32(k, "s k")?,
            0,
        ];
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(a_bf16), 0);
        encoder.set_buffer(1, Some(&weight.packed), weight.packed_offset);
        encoder.set_buffer(2, Some(&weight.scales), weight.scales_offset);
        encoder.set_buffer(3, Some(&weight.biases), weight.biases_offset);
        encoder.set_buffer(4, Some(scratch_down), 0);
        encoder.set_buffer(5, Some(tile_expert), 0);
        encoder.set_buffer(6, Some(perm), 0);
        encoder.set_bytes(7, 16, mnk.as_ptr().cast::<c_void>());
        crate::chrome_trace::paths::Choice::Nax.record();
        trace_dispatch_path(kernel_name, max_m, n, k);
        profile_dispatch();
        encoder.dispatch_thread_groups(coop_grid(max_m, n, tiled), coop_threads(tiled));
        post_dispatch_barrier(encoder);
        Ok(())
    }

    pub(super) fn encode_moe_g_fill(
        &self,
        encoder: impl DispatchEncoder,
        buf: &BufferRef,
        n: usize,
        value: u32,
    ) -> Result<()> {
        let pso = self
            .moe_g_fill_u32
            .as_ref()
            .ok_or_else(|| InferError::Config("moe_g_fill: indisponible".into()))?;
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(buf), 0);
        set_u32_bytes(
            &encoder,
            1,
            &[checked_u32(n, "fill n")?, value],
            "moe_g_fill_nv",
        )?;
        encoder.observe(|| trace_dispatch_path("moe_g_fill_u32", n, 1, 0));
        self.dispatch_1d(encoder, pso, n)
    }

    pub(super) fn encode_moe_g_histogram(
        &self,
        encoder: impl DispatchEncoder,
        indices: &BufferRef,
        counts: &BufferRef,
        total: usize,
    ) -> Result<()> {
        let pso = self
            .moe_g_histogram
            .as_ref()
            .ok_or_else(|| InferError::Config("moe_g_histogram: indisponible".into()))?;
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(indices), 0);
        encoder.set_buffer(1, Some(counts), 0);
        set_u32_bytes(
            &encoder,
            2,
            &[checked_u32(total, "hist total")?],
            "moe_g_hist_total",
        )?;
        encoder.observe(|| trace_dispatch_path("moe_g_histogram", total, 1, 0));
        self.dispatch_1d(encoder, pso, total)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "grouping kernel: buffers + dimensions"
    )]
    pub(super) fn encode_moe_g_offsets(
        &self,
        encoder: impl DispatchEncoder,
        counts: &BufferRef,
        padded_offset: &BufferRef,
        tile_expert: &BufferRef,
        cursor: &BufferRef,
        experts: usize,
        tile_m: usize,
    ) -> Result<()> {
        let pso = self
            .moe_g_offsets
            .as_ref()
            .ok_or_else(|| InferError::Config("moe_g_offsets: indisponible".into()))?;
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(counts), 0);
        encoder.set_buffer(1, Some(padded_offset), 0);
        encoder.set_buffer(2, Some(tile_expert), 0);
        encoder.set_buffer(3, Some(cursor), 0);
        set_u32_bytes(
            &encoder,
            4,
            &[
                checked_u32(experts, "offsets experts")?,
                checked_u32(tile_m, "offsets tile_m")?,
            ],
            "moe_g_off_e",
        )?;
        encoder.observe(|| trace_dispatch_path("moe_g_offsets", 1, experts, 0));
        self.dispatch_1d(encoder, pso, 1)
    }

    pub(super) fn encode_moe_g_perm(
        &self,
        encoder: impl DispatchEncoder,
        indices: &BufferRef,
        cursor: &BufferRef,
        perm: &BufferRef,
        total: usize,
    ) -> Result<()> {
        let pso = self
            .moe_g_perm
            .as_ref()
            .ok_or_else(|| InferError::Config("moe_g_perm: indisponible".into()))?;
        encoder.bind_pipeline(pso)?;
        encoder.set_buffer(0, Some(indices), 0);
        encoder.set_buffer(1, Some(cursor), 0);
        encoder.set_buffer(2, Some(perm), 0);
        set_u32_bytes(
            &encoder,
            3,
            &[checked_u32(total, "perm total")?],
            "moe_g_perm_total",
        )?;
        encoder.observe(|| trace_dispatch_path("moe_g_perm", total, 1, 0));
        self.dispatch_1d(encoder, pso, total)
    }

    /// Whether [`Self::encode_moe_shared_rows_coop`] can run on `weights`:
    /// coop-compatible experts and every grouped pipeline compiled (they need
    /// MPP). False sends the caller to the row-exact gather.
    pub(crate) fn shared_rows_coop_ready(&self, weights: &MetalMoeSharedWeights) -> bool {
        weights.coop_compatible() && self.routed_coop_pipelines_ready(&weights.stacked)
    }

    fn shared_rows_coop_tile_m(
        &self,
        weights: &MetalMoeSharedWeights,
        rows: usize,
        top_k: usize,
        skip_gemm: bool,
    ) -> usize {
        let experts = weights.stacked.gate.experts;
        if !skip_gemm
            && coop_tiled_route_enabled(rows, top_k, experts, crate::RouterScore::Softmax)
            && self.routed_coop_tiled_ready(&weights.stacked)
        {
            MOE_COOP_TILED_BM
        } else {
            MOE_COOP_TILE_M
        }
    }

    /// Cache keys beyond the regular shared MoE row buffers.
    pub(crate) fn shared_rows_coop_scratch_keys(
        &self,
        weights: &MetalMoeSharedWeights,
        rows: usize,
        top_k: usize,
        fast_router: bool,
        residual: Option<&BufferRef>,
        keys: &mut std::collections::HashSet<ScratchBufferKey>,
    ) {
        if !self.shared_rows_coop_ready(weights) {
            return;
        }
        let skip_gemm = crate::runtime_flags::moe_coop_skip_gemm();
        let tile = self.shared_rows_coop_tile_m(weights, rows, top_k, skip_gemm);
        let experts = weights.stacked.gate.experts;
        let slots = rows.saturating_mul(top_k);
        let segments = self.moe_segments(&weights.stacked, rows, top_k, fast_router, residual);
        let (tiles, padded) = if let Some(seg) = segments {
            (seg.descriptor_words(), slots)
        } else {
            let tiles = slots.div_ceil(tile).saturating_add(experts);
            (tiles, tiles.saturating_mul(tile))
        };
        let activations = padded.saturating_mul(weights.stacked.gate.out_dim);
        let mut insert = |label, len, element| {
            keys.insert(ScratchBufferKey::current(label, len, element));
        };
        insert("moe_coop_counts", experts, MetalBufferElement::U32);
        insert("moe_coop_cursor", experts, MetalBufferElement::U32);
        if segments.is_some() {
            insert("moe_seg_inverse", slots, MetalBufferElement::U32);
            insert(
                super::matmul_encode::TILED_U8_LHS,
                rows * weights.stacked.gate.in_dim,
                MetalBufferElement::Bf16,
            );
        } else {
            insert("moe_coop_padded_offset", experts, MetalBufferElement::U32);
        }
        insert("moe_coop_tile_expert", tiles, MetalBufferElement::U32);
        insert("moe_coop_perm", padded, MetalBufferElement::U32);
        insert("moe_coop_h2b", activations, MetalBufferElement::Bf16);
        if skip_gemm || !moe_coop_fused_swiglu_enabled() {
            for label in ["moe_coop_go", "moe_coop_uo", "moe_coop_h2"] {
                insert(label, activations, MetalBufferElement::F32);
            }
        }
        self.linear_by_quant_shape_scratch_keys(&weights.router, rows, fast_router, keys);
        if fast_router
            && crate::runtime_flags::qwen4_shared_tiled()
            && !crate::runtime_flags::moe_coop_skip_shared()
        {
            for weight in [
                &weights.shared_gate_proj,
                &weights.shared_up_proj,
                &weights.shared_down_proj,
            ] {
                if matches!(
                    weight,
                    MetalLinearWeightBuffers::AffineQuantized {
                        bits: 8,
                        group_size: 128,
                        ..
                    }
                ) {
                    self.linear_by_quant_shape_scratch_keys(weight, rows, true, keys);
                }
            }
        }
    }

    /// Returns true if all the pipelines of the routed coop path exist for
    /// this quantization. The grouped kernels require MPP (macOS 26): without
    /// them, the caller keeps the gather qmv path instead of failing.
    pub(crate) fn routed_coop_pipelines_ready(&self, stacked: &StackedMoeBuffers) -> bool {
        let u4 = stacked.gate.bits == FAST_QMV_BITS;
        let gate_up = if moe_coop_fused_swiglu_enabled() {
            if u4 {
                &self.na_gemm_coop_qb_grouped_gate_up_swiglu_u4
            } else {
                &self.na_gemm_coop_qb_grouped_gate_up_swiglu
            }
        } else {
            // The unfused gather only exists in u8.
            &self.na_gemm_coop_qb_grouped_gather
        };
        let scatter = if u4 {
            &self.na_gemm_coop_qb_grouped_scatter_u4
        } else {
            &self.na_gemm_coop_qb_grouped_scatter
        };
        [
            gate_up,
            scatter,
            &self.moe_g_fill_u32,
            &self.moe_g_histogram,
            &self.moe_g_offsets,
            &self.moe_g_perm,
        ]
        .iter()
        .all(|pso| pso.is_some())
    }

    /// True if the tiled kernels serve these weights: u4 gs64, fused
    /// gate+up, compiled pipelines and dimensions that are multiples of 64 (N tile and
    /// K step of the kernels, without a mask).
    fn routed_coop_tiled_ready(&self, stacked: &StackedMoeBuffers) -> bool {
        let aligned = |b: &StackedAffineBuffers| {
            b.out_dim.is_multiple_of(COOP_TILED_BN) && b.in_dim.is_multiple_of(COOP_TILED_BN)
        };
        stacked.gate.bits == FAST_QMV_BITS
            && moe_coop_fused_swiglu_enabled()
            && aligned(&stacked.gate)
            && aligned(&stacked.up)
            && aligned(&stacked.down)
            && self
                .na_gemm_coop_qb_grouped_gate_up_swiglu_u4_tiled
                .is_some()
            && self.na_gemm_coop_qb_grouped_scatter_u4_tiled.is_some()
    }

    /// True if the NA library (MPP, macOS 26) compiles on this machine:
    /// the grouped coop pipelines are part of it and must then exist.
    #[cfg(test)]
    pub(crate) fn na_library_available_for_test(&self) -> bool {
        self.na_gemm_bf16.is_some()
    }

    /// Removes the u4 scatter pipeline of the grouped coop to exercise the qmv fallback.
    #[cfg(test)]
    pub(crate) fn drop_routed_coop_scatter_u4_for_test(&mut self) {
        self.na_gemm_coop_qb_grouped_scatter_u4 = None;
    }

    /// Encodes routed-only MoE prefill, routed experts on tensor cores, into
    /// the caller's encoder. Reuses the rows buffers already allocated by the resident path.
    ///
    /// `router_score` selects the top-k (Qwen softmax or renormalized sigmoid
    /// flint). The grouped kernels never read the scores: only the final
    /// weighted sum consumes them, in the original `[rows, top_k]` layout.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes diverge, NA is unavailable, the quantization is not
    /// supported, or Metal fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "routed rows coop MoE path: scratch buffers + weights"
    )]
    pub(crate) fn encode_moe_routed_rows_coop(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        router_buffer: &BufferRef,
        indices_buffer: &BufferRef,
        scores_buffer: &BufferRef,
        down_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
        weights: &MetalMoeRoutedWeights,
        top_k: usize,
        router_score: crate::RouterScore,
    ) -> Result<()> {
        let shape = self.check_moe_routed_buffer_shapes(in_dim, weights, top_k)?;
        let experts = shape.expert_count;
        let inter = shape.inter_dim;
        let out_dim = shape.out_dim;
        trace_dispatch_path("moe_routed_rows_coop", rows, out_dim, in_dim);
        let total = checked_len(rows, top_k, "moe routed coop total")?;

        // Grouping and the GEMMs do not depend on the router function.
        let tiled = coop_tiled_route_enabled(rows, top_k, experts, router_score)
            && self.routed_coop_tiled_ready(&weights.stacked);
        #[cfg(test)]
        if tiled {
            MOE_COOP_TILED_TRACE.with(|trace| trace.set(trace.get() + 1));
        }
        let tile_m = if tiled {
            MOE_COOP_TILED_BM
        } else {
            MOE_COOP_TILE_M
        };
        // Worst case without readback: each expert padded to a multiple of `tile_m`
        // rounded up, i.e. at most one partial tile per expert.
        let max_tiles = total.div_ceil(tile_m) + experts;
        let max_m = checked_len(max_tiles, tile_m, "moe routed coop max_m")?;
        const SENTINEL: u32 = 0xFFFF_FFFF;
        let counts = self.private_u32_buffer(experts, "moe_routed_coop_counts")?;
        let padded_offset = self.private_u32_buffer(experts, "moe_routed_coop_padded_offset")?;
        let cursor = self.private_u32_buffer(experts, "moe_routed_coop_cursor")?;
        let tile_expert = self.private_u32_buffer(max_tiles, "moe_routed_coop_tile_expert")?;
        let perm = self.private_u32_buffer(max_m, "moe_routed_coop_perm")?;
        let hidden2_bf16 = self.private_bf16_buffer(
            checked_len(max_m, inter, "moe routed coop h2b")?,
            "moe_routed_coop_h2b",
        )?;

        let router_out = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            &weights.router,
            router_buffer,
            false,
        )?;
        if router_out != experts {
            return Err(InferError::Dimension(format!(
                "routed coop MoE router outputs {router_out}, expected {experts}"
            )));
        }
        match router_score {
            crate::RouterScore::Softmax => self.encode_topk_softmax_rows(
                encoder,
                router_buffer,
                indices_buffer,
                scores_buffer,
                rows,
                experts,
                top_k,
            )?,
            crate::RouterScore::Sigmoid => self.encode_topk_sigmoid_rows(
                encoder,
                router_buffer,
                indices_buffer,
                scores_buffer,
                rows,
                experts,
                top_k,
            )?,
        }
        self.encode_moe_g_fill(encoder, &counts, experts, 0)?;
        self.encode_moe_g_fill(encoder, &tile_expert, max_tiles, SENTINEL)?;
        self.encode_moe_g_fill(encoder, &perm, max_m, SENTINEL)?;
        self.encode_moe_g_histogram(encoder, indices_buffer, &counts, total)?;
        self.encode_moe_g_offsets(
            encoder,
            &counts,
            &padded_offset,
            &tile_expert,
            &cursor,
            experts,
            tile_m,
        )?;
        self.encode_moe_g_perm(encoder, indices_buffer, &cursor, &perm, total)?;

        if moe_coop_fused_swiglu_enabled() {
            self.encode_coop_qb_grouped_gate_up_swiglu(
                encoder,
                input_buffer,
                &weights.stacked.gate,
                &weights.stacked.up,
                &hidden2_bf16,
                &tile_expert,
                &perm,
                max_m,
                inter,
                in_dim,
                top_k,
                tiled,
            )?;
        } else {
            let gate_out = self.private_f32_buffer(
                checked_len(max_m, inter, "moe routed coop gate")?,
                "moe_routed_coop_gate",
            )?;
            let up_out = self.private_f32_buffer(
                checked_len(max_m, inter, "moe routed coop up")?,
                "moe_routed_coop_up",
            )?;
            let hidden2 = self.private_f32_buffer(
                checked_len(max_m, inter, "moe routed coop h2")?,
                "moe_routed_coop_h2",
            )?;
            self.encode_coop_qb_grouped_gather(
                encoder,
                input_buffer,
                &weights.stacked.gate,
                &gate_out,
                &tile_expert,
                &perm,
                max_m,
                inter,
                in_dim,
                top_k,
            )?;
            self.encode_coop_qb_grouped_gather(
                encoder,
                input_buffer,
                &weights.stacked.up,
                &up_out,
                &tile_expert,
                &perm,
                max_m,
                inter,
                in_dim,
                top_k,
            )?;
            let swn = checked_len(max_m, inter, "moe routed coop swiglu")?;
            encoder.set_compute_pipeline_state(&self.swiglu_f32);
            encoder.set_buffer(0, Some(&gate_out), 0);
            encoder.set_buffer(1, Some(&up_out), 0);
            encoder.set_buffer(2, Some(&hidden2), 0);
            set_u32_bytes(
                encoder,
                3,
                &[checked_u32(swn, "swn")?],
                "moe_routed_coop_swn",
            )?;
            trace_dispatch_path("swiglu_f32", swn, 1, 0);
            self.dispatch_1d(encoder, &self.swiglu_f32, swn)?;
            self.encode_f32_to_bf16(encoder, &hidden2, &hidden2_bf16, swn)?;
        }
        self.encode_coop_qb_grouped_scatter(
            encoder,
            &hidden2_bf16,
            &weights.stacked.down,
            down_buffer,
            &tile_expert,
            &perm,
            max_m,
            out_dim,
            inter,
            tiled,
        )?;
        match residual {
            Some(r) => self.encode_weighted_sum_add_grouped_topk(
                encoder,
                owned_buffers,
                down_buffer,
                scores_buffer,
                r,
                output_buffer,
                rows,
                top_k,
                out_dim,
            )?,
            None => self.encode_weighted_sum_grouped_topk(
                encoder,
                owned_buffers,
                down_buffer,
                scores_buffer,
                output_buffer,
                rows,
                top_k,
                out_dim,
            )?,
        }
        Ok(())
    }

    /// Encodes shared-expert MoE prefill, routed experts on tensor cores (port of
    /// `gather_qmm`), into the caller's encoder.
    /// With a devtools stage hook, split only at complete dispatch groups;
    /// without it, retain the caller's encoder and command stream.
    /// `fast_router` identifies Flash-Next FAST row prefill. The shared gs128
    /// projections have their own switch and preserve exact fallbacks.
    ///
    /// # Errors
    ///
    /// Returns an error on incompatible shapes or quantization, missing NA or a Metal failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot MoE encoder: buffers, dimensions and weights stay aligned with the Metal bindings"
    )]
    pub(crate) fn encode_moe_shared_rows_coop<'encoder>(
        &self,
        encoder: &'encoder ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
        use_verify_row_topk: bool,
        fast_router: bool,
        input_bf16: Option<&Buffer>,
        pool: Option<&mut ScratchPool>,
        mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        let shape = self.check_moe_shared_buffer_shapes(in_dim, weights, top_k)?;
        let experts = shape.expert_count;
        let inter = shape.inter_dim;
        let out_dim = shape.out_dim;
        let shared_inter = shape.shared_inter_dim;
        let hidden = in_dim;
        crate::chrome_trace::paths::Choice::Coop.record();
        trace_dispatch_path("moe_shared_rows_coop", rows, out_dim, in_dim);
        let total = checked_len(rows, top_k, "moe coop total")?;
        let scratch = self.allocate_moe_shared_rows_scratch(rows, top_k, &shape, pool)?;

        let skip_gemm = crate::runtime_flags::moe_coop_skip_gemm();
        let tile_m = self.shared_rows_coop_tile_m(weights, rows, top_k, skip_gemm);
        let segments = self.moe_segments(&weights.stacked, rows, top_k, fast_router, residual);
        if segments.is_none() {
            Self::note_moe_seg_declined(rows, "using grouped MoE");
        }
        let tiled = segments.is_none() && tile_m == MOE_COOP_TILED_BM;
        #[cfg(test)]
        if tiled {
            MOE_COOP_TILED_TRACE.with(|trace| trace.set(trace.get() + 1));
        }
        // The compact route only pads its descriptor capacity. The original
        // route reserves a full partial activation tile per expert.
        let (max_tiles, max_m, offsets) = if let Some(seg) = segments {
            (
                seg.descriptor_words(),
                total,
                self.private_u32_buffer(total, "moe_seg_inverse")?,
            )
        } else {
            let tiles = total.div_ceil(tile_m) + experts;
            (
                tiles,
                checked_len(tiles, tile_m, "moe coop max_m")?,
                self.private_u32_buffer(experts, "moe_coop_padded_offset")?,
            )
        };
        const SENTINEL: u32 = 0xFFFF_FFFF;
        // GPU grouping buffers.
        let counts = self.private_u32_buffer(experts, "moe_coop_counts")?;
        let cursor = self.private_u32_buffer(experts, "moe_coop_cursor")?;
        let tile_expert = self.private_u32_buffer(max_tiles, "moe_coop_tile_expert")?;
        let perm = self.private_u32_buffer(max_m, "moe_coop_perm")?;
        let swn = checked_len(max_m, inter, "moe coop swiglu")?;
        let hidden2_bf16 = self.private_bf16_buffer(swn, "moe_coop_h2b")?;

        // Router and row-major top-k.
        let encoder = at_encoder_stage(encoder, &mut stages, "router/top-k")?;
        // Keep the router's bf16 token mirror live through both gate/up sites.
        let mut prepared = LinearNaxInput::with_mirror(input_buffer, rows, in_dim, input_bf16);
        let router_out = self.encode_linear_prepared_or_fallback(
            encoder,
            &mut prepared,
            &weights.router,
            &scratch.router,
            fast_router,
        )?;
        if router_out != experts {
            return Err(InferError::Dimension(format!(
                "coop MoE router outputs {router_out}, expected {experts}"
            )));
        }
        let select = if use_verify_row_topk {
            Self::encode_topk_softmax_verify_rows
        } else {
            Self::encode_topk_softmax_rows
        };
        select(
            self,
            encoder,
            &scratch.router,
            &scratch.indices,
            &scratch.scores,
            rows,
            experts,
            top_k,
        )?;
        #[cfg(all(test, feature = "devtools"))]
        ops::shadow::routes(self, encoder, &scratch.indices, &scratch.scores, total)?;
        #[cfg(all(test, feature = "devtools"))]
        row_trace::before_grouping(self, encoder, &scratch, total, experts)?;
        // Only the padded kernels need sentinels. Compact descriptors carry live row counts.
        let encoder = at_encoder_stage(encoder, &mut stages, "grouping/offsets")?;
        self.encode_moe_g_fill(encoder, &counts, experts, 0)?;
        if segments.is_none() {
            self.encode_moe_g_fill(encoder, &tile_expert, max_tiles, SENTINEL)?;
            self.encode_moe_g_fill(encoder, &perm, max_m, SENTINEL)?;
        }
        self.encode_moe_g_histogram(encoder, &scratch.indices, &counts, total)?;
        if let Some(seg) = segments {
            seg.group(
                encoder,
                &scratch.indices,
                &counts,
                &cursor,
                &tile_expert,
                &perm,
                &offsets,
            )?;
        } else {
            self.encode_moe_g_offsets(
                encoder,
                &counts,
                &offsets,
                &tile_expert,
                &cursor,
                experts,
                tile_m,
            )?;
            self.encode_moe_g_perm(encoder, &scratch.indices, &cursor, &perm, total)?;
        }
        // DIAGNOSTIC perf: SARAGOSSA_RUST_MOE_COOP_SKIP_GEMM skips the 3 grouped GEMMs
        // (WRONG output) → the delta vs the full version = the cost of the routed GEMM.
        let encoder = at_encoder_stage(encoder, &mut stages, "gate/up")?;
        let fused_swiglu = !skip_gemm && moe_coop_fused_swiglu_enabled();
        if let Some(seg) = segments {
            seg.gate_up(
                encoder,
                &weights.stacked,
                prepared.bf16_input(self, encoder)?,
                &tile_expert,
                &perm,
                &hidden2_bf16,
            );
        } else if fused_swiglu {
            self.encode_coop_qb_grouped_gate_up_swiglu(
                encoder,
                input_buffer,
                &weights.stacked.gate,
                &weights.stacked.up,
                &hidden2_bf16,
                &tile_expert,
                &perm,
                max_m,
                inter,
                hidden,
                top_k,
                tiled,
            )?;
        } else {
            let gate_out = self.private_f32_buffer(swn, "moe_coop_go")?;
            let up_out = self.private_f32_buffer(swn, "moe_coop_uo")?;
            let hidden2 = self.private_f32_buffer(swn, "moe_coop_h2")?;
            if skip_gemm {
                self.encode_moe_g_fill(encoder, &gate_out, swn, 0)?;
                self.encode_moe_g_fill(encoder, &up_out, swn, 0)?;
            } else {
                for (weight, out) in [
                    (&weights.stacked.gate, &gate_out),
                    (&weights.stacked.up, &up_out),
                ] {
                    self.encode_coop_qb_grouped_gather(
                        encoder,
                        input_buffer,
                        weight,
                        out,
                        &tile_expert,
                        &perm,
                        max_m,
                        inter,
                        hidden,
                        top_k,
                    )?;
                }
            }
            encoder.set_compute_pipeline_state(&self.swiglu_f32);
            encoder.set_buffer(0, Some(&gate_out), 0);
            encoder.set_buffer(1, Some(&up_out), 0);
            encoder.set_buffer(2, Some(&hidden2), 0);
            set_u32_bytes(encoder, 3, &[checked_u32(swn, "swn")?], "moe_coop_swn")?;
            trace_dispatch_path("swiglu_f32", swn, 1, 0);
            self.dispatch_1d(encoder, &self.swiglu_f32, swn)?;
            self.encode_f32_to_bf16(encoder, &hidden2, &hidden2_bf16, swn)?;
        }
        if !skip_gemm {
            let encoder = at_encoder_stage(encoder, &mut stages, "down")?;
            if let Some(seg) = segments {
                seg.down(
                    encoder,
                    &weights.stacked.down,
                    &hidden2_bf16,
                    &tile_expert,
                    &scratch.down,
                );
            } else {
                self.encode_coop_qb_grouped_scatter(
                    encoder,
                    &hidden2_bf16,
                    &weights.stacked.down,
                    &scratch.down,
                    &tile_expert,
                    &perm,
                    max_m,
                    hidden,
                    inter,
                    tiled,
                )?;
            }
        }
        // Shared expert. DIAGNOSTIC: SKIP_SHARED skips
        // the 3 shared projections (per-token, qmv) → the delta = their cost.
        let encoder = at_encoder_stage(encoder, &mut stages, "shared expert")?;
        let skip_shared = crate::runtime_flags::moe_coop_skip_shared();
        let gate_dim = self.encode_matmul_weight_buffers(
            encoder,
            input_buffer,
            rows,
            in_dim,
            &weights.shared_gate,
            &scratch.shared_gate,
            false,
        )?;
        if gate_dim != 1 {
            return Err(InferError::Dimension(format!(
                "shared gate coop sort {gate_dim}"
            )));
        }
        if !skip_shared {
            #[cfg(all(test, feature = "devtools"))]
            let before = (
                self.linear_by_quant_shape_dispatches(),
                self.linear_by_quant_shape_lhs_conversions(),
            );
            let fast_shared = |weight: &MetalLinearWeightBuffers| {
                fast_router
                    && crate::runtime_flags::qwen4_shared_tiled()
                    && matches!(
                        weight,
                        MetalLinearWeightBuffers::AffineQuantized {
                            bits: 8,
                            group_size: 128,
                            ..
                        }
                    )
            };
            // Separate allocations/views cannot be treated as a concatenated
            // N dimension without copying weights. Share only the input here.
            let sg = self.encode_linear_prepared_or_fallback(
                encoder,
                &mut prepared,
                &weights.shared_gate_proj,
                &scratch.shared_proj_gate,
                fast_shared(&weights.shared_gate_proj),
            )?;
            let su = self.encode_linear_prepared_or_fallback(
                encoder,
                &mut prepared,
                &weights.shared_up_proj,
                &scratch.shared_up,
                fast_shared(&weights.shared_up_proj),
            )?;
            if sg != shared_inter || su != shared_inter {
                return Err(InferError::Dimension(format!(
                    "shared proj coop gate={sg} up={su}"
                )));
            }
            let down = &weights.shared_down_proj;
            let fast_down = fast_shared(down);
            // NOTE: Shared down may read bf16 only when SwiGLU wrote bf16.
            // A fused SwiGLU that writes f32 must decline the direct bf16 path.
            let direct = if fast_down {
                self.bf16_projection(down, rows, shared_inter, None)?
            } else {
                None
            };
            // Only down reads shared_hidden. Its f32 allocation also fits
            // the packed output, including on a shorter final chunk.
            self.encode_swiglu_rows(
                encoder,
                &scratch.shared_proj_gate,
                &scratch.shared_up,
                &scratch.shared_hidden,
                checked_len(rows, shared_inter, "moe coop shared swiglu")?,
                direct.is_some(),
            )?;
            let sd = if let Some(direct) = direct {
                direct.encode(self, encoder, &scratch.shared_hidden, &scratch.shared_down)?;
                self.linear_weight_out_dim(down)
            } else {
                self.encode_linear_prepared_or_fallback(
                    encoder,
                    &mut LinearNaxInput::new(&scratch.shared_hidden, rows, shared_inter),
                    down,
                    &scratch.shared_down,
                    fast_down,
                )?
            };
            if sd != out_dim {
                return Err(InferError::Dimension(format!("shared down coop sort {sd}")));
            }
            #[cfg(all(test, feature = "devtools"))]
            if stages.is_some() && fast_router && rows >= 1024 {
                // NOTE: Validate the shared selector without inserting any
                // dispatch or timestamp between the routed and shared work.
                static REPORTED: std::sync::Once = std::sync::Once::new();
                REPORTED.call_once(|| {
                    eprintln!(
                        "moe_shared rows={rows} fast_projections={} lhs_conversions={}",
                        self.linear_by_quant_shape_dispatches() - before.0,
                        self.linear_by_quant_shape_lhs_conversions() - before.1,
                    );
                });
            }
        }
        let encoder = at_encoder_stage(encoder, &mut stages, "combine")?;
        #[cfg(all(test, feature = "devtools"))]
        row_trace::experts(self, encoder, &scratch, (rows, experts, top_k, out_dim))?;
        #[cfg(all(test, feature = "devtools"))]
        row_trace::save(
            self,
            encoder,
            &[("perm", &perm, max_m), ("tiles", &tile_expert, max_tiles)],
        )?;
        let shared_fused = if let Some(seg) = segments {
            seg.combine(
                encoder,
                &scratch.down,
                &offsets,
                &scratch.scores,
                output_buffer,
                (!skip_shared).then_some((&scratch.shared_down, &scratch.shared_gate)),
            )
        } else {
            match residual {
                Some(r) => self.encode_weighted_sum_add_grouped_topk(
                    encoder,
                    owned_buffers,
                    &scratch.down,
                    &scratch.scores,
                    r,
                    output_buffer,
                    rows,
                    top_k,
                    out_dim,
                )?,
                None => self.encode_weighted_sum_grouped_topk(
                    encoder,
                    owned_buffers,
                    &scratch.down,
                    &scratch.scores,
                    output_buffer,
                    rows,
                    top_k,
                    out_dim,
                )?,
            }
            false
        };
        if !skip_shared && !shared_fused {
            self.encode_add_sigmoid_scaled_rows(
                encoder,
                &scratch.shared_down,
                &scratch.shared_gate,
                output_buffer,
                rows,
                out_dim,
            )?;
        }
        Ok(())
    }

    /// Shared-expert MoE prefill, routed experts on tensor cores (port of `gather_qmm`).
    /// `input`/`residual` are COMMITTED. Creates and commits its own command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error on incompatible shapes or quantization, missing NA or a Metal failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot MoE wrapper: grouping buffers and dimensions would add an intermediate object to the prefill"
    )]
    pub(crate) fn moe_shared_rows_coop(
        &self,
        input_buffer: &BufferRef,
        residual: Option<&BufferRef>,
        output_buffer: &BufferRef,
        rows: usize,
        in_dim: usize,
        weights: &MetalMoeSharedWeights,
        top_k: usize,
    ) -> Result<()> {
        let cb = self.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(enc);
        let mut owned: Vec<Buffer> = Vec::new();
        self.encode_moe_shared_rows_coop(
            enc,
            &mut owned,
            input_buffer,
            residual,
            output_buffer,
            rows,
            in_dim,
            weights,
            top_k,
            false,
            false,
            None,
            None,
            None,
        )?;
        guard.end();
        set_commit_label("moe_coop");
        commit_and_wait(cb)
    }
}
