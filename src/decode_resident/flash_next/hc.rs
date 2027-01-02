//! Resident hyper-connections of Flash-Next (gated residual), one token.
//!
//! `n = grouped_RMSNorm(H)·(1+w)`, `a = σ(W_up·SiLU(W_down·n/hc))`,
//! `x = mean_s(a ⊙ n)`, injection `2σ(W_inject·n/hc)` on the unnormalized
//! residual: `H′_s = H_s + inj_s·F(x)`. The final mixer has no injection.

use crate::metal_backend::observer::{DispatchEncoder, StageEncoder};
use crate::metal_backend::ops::linear::ProjectionRows;
#[cfg(feature = "devtools")]
use crate::metal_backend::{at_encoder_stage, EncoderStageHook};

use metal::{Buffer, BufferRef, ComputeCommandEncoderRef, ComputePipelineStateRef, MTLSize};

use super::hc_boundary;
use super::kernels::{FlashNextKernels, HcDecodeKernels};
use super::ple::encode_rms_norm_1p;
use super::{dispatch_1d, set_value};
use crate::metal_backend::{
    post_dispatch_barrier, HcMixInput, HcUpMix, LinearNaxInput, MetalExecutor,
    MetalLinearWeightBuffers,
};
use crate::runtime_flags::TiledPrecision;
use crate::Result;

/// GPU weights of a hyper-connection.
pub(crate) struct HcWeights {
    /// Gains `w` of the grouped norm, width `hc·hidden` (f32).
    pub(crate) norm: Buffer,
    pub(crate) down: MetalLinearWeightBuffers,
    pub(crate) up: MetalLinearWeightBuffers,
    /// Stream-aligned copy for FAST trunk prefill only.
    pub(super) up_mix: Option<HcUpMix>,
    /// `[hc, hc·hidden]` in f32; `None` for the final mixer.
    pub(crate) inject: Option<Buffer>,
    /// Load-time bf16 copy for FAST prefill, retained with the session weights.
    pub(crate) inject_bf16: Option<Buffer>,
}

impl HcWeights {
    /// Reuse the load-time bf16 copy without changing the f32 injection ABI.
    pub(super) fn inject_linear(&self, dims: HcDims) -> Option<MetalLinearWeightBuffers> {
        self.inject_bf16
            .as_ref()
            .map(|rhs| MetalLinearWeightBuffers::DenseBf16 {
                rhs: rhs.clone(),
                out_dim: dims.hc,
                in_dim: dims.width(),
            })
    }
}

/// A single row uses the same partial-sum layout, without a bf16 mirror.
pub(crate) type HcScratch = HcRowsScratch;

/// Down slices in split-K (8 × 1280 columns at width 10240).
pub(crate) const DOWN_CHUNKS: usize = 8;

/// Kill switch: `SARAGOSSA_QWEN4_HC_DOWN_OB=0` restores the rows8 kernel.
pub(super) fn hc_down_ob_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::runtime_flags::env_flag("SARAGOSSA_QWEN4_HC_DOWN_OB", true))
}

/// Slices of the injection reduction (16 × 640 at width 10240).
pub(crate) const INJECT_CHUNKS: usize = 16;
const _: () = assert!(INJECT_CHUNKS.is_multiple_of(DOWN_CHUNKS));

/// One token owns the normalized row until the very next mix consumes it.
/// A fresh token, replay, and the MTP head always start without a pending norm.
#[derive(Default)]
pub(super) struct HcDecode<'a> {
    fused: Option<&'a HcDecodeKernels>,
    boundary: Option<&'a hc_boundary::Kernels>,
    pending_down: Option<hc_boundary::Site<'a>>,
    /// Weights already applied to the row in `HcScratch::normed`.
    pending_norm: Option<&'a BufferRef>,
}

#[cfg(test)]
thread_local! {
    /// Counts actual fused dispatches on the encoding thread, in (combine, down) order.
    pub(super) static HC_DECODE_DISPATCHES: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

impl<'a> HcDecode<'a> {
    pub(super) fn new(kernels: &'a FlashNextKernels, resident: bool) -> Self {
        Self {
            fused: kernels
                .hc_decode
                .as_ref()
                .filter(|_| resident && crate::runtime_flags::qwen4_hc_decode_fusion()),
            boundary: kernels
                .hc_boundary
                .as_ref()
                .filter(|_| resident && crate::runtime_flags::qwen4_hc_boundary()),
            pending_down: None,
            pending_norm: None,
        }
    }

    #[cfg(feature = "devtools")]
    pub(super) fn mix_stage(&self) -> &'static str {
        if self.pending_down.is_some() {
            "silu/up/mix/inject"
        } else if self.pending_norm.is_some() {
            "down/inject"
        } else {
            "norm"
        }
    }

    /// Always materialize the residual. Only prepare the next site's norm
    /// or down partials when PLE will not change that residual first.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit Metal buffers and next HC site"
    )]
    pub(super) fn combine(
        &mut self,
        kernels: &FlashNextKernels,
        executor: &MetalExecutor,
        encoder: impl DispatchEncoder,
        scratch: &HcScratch,
        dims: HcDims,
        h: &BufferRef,
        f: &BufferRef,
        out: &BufferRef,
        next: Option<&'a HcWeights>,
    ) -> crate::Result<()> {
        debug_assert!(self.pending_norm.is_none() && self.pending_down.is_none());
        if let Some(site) = self.boundary.zip(next).and_then(|(kernels, weights)| {
            hc_boundary::Site::new(kernels, executor, dims, weights, 1)
        }) {
            site.down(encoder, scratch, h, Some((f, out)))?;
            self.pending_down = Some(site);
            return Ok(());
        }
        let next_norm = next.map(|weights| &*weights.norm);
        if let Some((fusion, norm)) = self
            .fused
            .zip(next_norm)
            .filter(|_| hc_combine_norm_supported(dims))
        {
            encoder.choice(crate::chrome_trace::paths::Choice::CombineNorm);
            encode_combine_norm(
                &fusion.combine_norm,
                encoder,
                &scratch.inject,
                &scratch.normed,
                dims,
                1,
                h,
                f,
                out,
                Some((norm, HcNorm::Full)),
                None,
            )?;
            self.pending_norm = Some(norm);
            #[cfg(test)]
            HC_DECODE_DISPATCHES.with(|counts| {
                let (combine, down) = counts.get();
                counts.set((combine + 1, down));
            });
        } else {
            encoder.choice(crate::chrome_trace::paths::Choice::Combine);
            encode_hc_combine(kernels, encoder, scratch, dims, h, f, out)?;
        }
        Ok(())
    }
}

/// Dimensions of a hyper-connection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HcDims {
    pub(crate) hidden: usize,
    pub(crate) hc: usize,
    pub(crate) lowrank: usize,
    pub(crate) eps: f32,
}

impl HcDims {
    pub(crate) fn width(self) -> usize {
        self.hidden * self.hc
    }
}

/// Broadcast the projected embedding of each MTP pair over its own streams.
pub(super) fn encode_mtp_add_streams(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    dims: HcDims,
    rows: usize,
    fh: &BufferRef,
    fe: &BufferRef,
    out: &BufferRef,
) -> crate::Result<()> {
    let width = dims.width();
    encoder.bind_pipeline(&kernels.mtp_add_streams)?;
    encoder.set_buffer(0, Some(fh), 0);
    encoder.set_buffer(1, Some(fe), 0);
    encoder.set_buffer(2, Some(out), 0);
    set_value(&encoder, 3, &[width as u32, dims.hidden as u32]);
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(width.div_ceil(256) as u64, rows as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// Mixes the streams `h` (`[hc·hidden]`) into the branch input `x`
/// (`[hidden]`); writes the raw injection `W_inject·n` into `scratch.inject`.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit pipelines, weights, scratch and buffers"
)]
#[allow(clippy::needless_lifetimes)]
pub(super) fn encode_hc_mix<'encoder>(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl StageEncoder<'encoder>,
    weights: &HcWeights,
    scratch: &HcScratch,
    dims: HcDims,
    h: &BufferRef,
    x: &BufferRef,
    decode: &mut HcDecode<'_>,
    #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
) -> Result<()> {
    if let Some(kernels) = decode.boundary {
        let site = if let Some(site) = decode.pending_down.take() {
            debug_assert!(std::ptr::eq(site.weights, weights));
            Some(site)
        } else if decode.pending_norm.is_none() {
            let site = hc_boundary::Site::new(kernels, executor, dims, weights, 1);
            if let Some(site) = &site {
                site.down(encoder, scratch, h, None)?;
            }
            site
        } else {
            None
        };
        if let Some(site) = site {
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, &mut stages, "silu/up/mix/inject")?;
            site.mix(encoder, scratch, x)?;
            return Ok(());
        }
    }
    encode_hc_mix_rows(
        kernels,
        executor,
        encoder,
        weights,
        weights.inject.as_deref(),
        std::slice::from_ref(scratch),
        dims,
        &[h],
        x,
        None,
        decode,
        #[cfg(feature = "devtools")]
        stages,
    )
}

/// Contiguous low-rank and up-projection rows (`[rows, lowrank]`,
/// `[rows, width]`): the up projection then reads its weights once for all
/// rows instead of once per row.
pub(crate) struct UpRows<'a> {
    pub(crate) low: &'a BufferRef,
    pub(crate) up: &'a BufferRef,
}

/// [`encode_hc_mix`] on independent rows. Each row reads `h[r]`, uses
/// `scratches[r]` and writes row `r` of `x` with the single-row kernels.
/// Pass the injection weights only when a subsequent combine consumes them.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit pipelines, weights, scratch and buffers"
)]
#[allow(clippy::needless_lifetimes)]
pub(super) fn encode_hc_mix_rows<'encoder>(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl StageEncoder<'encoder>,
    weights: &HcWeights,
    inject: Option<&BufferRef>,
    scratches: &[HcScratch],
    dims: HcDims,
    h: &[&BufferRef],
    x: &BufferRef,
    up_rows: Option<UpRows<'_>>,
    decode: &mut HcDecode<'_>,
    #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
) -> Result<()> {
    if scratches.len() != h.len() {
        return Err(crate::InferError::Shape(format!(
            "hc rows: {} scratches for {} rows",
            scratches.len(),
            h.len()
        )));
    }
    let width = dims.width();
    let single = scratches.len() == 1;
    if let Some(norm) = decode.pending_norm.take().filter(|_| single) {
        debug_assert!(
            std::ptr::eq(norm, &*weights.norm),
            "fused HC norm used different weights from the consuming mix"
        );
    } else {
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "norm")?;
        for (scratch, h) in scratches.iter().zip(h) {
            encode_rms_norm_1p(kernels, encoder, h, &weights.norm, &scratch.normed, dims)?;
        }
        post_dispatch_barrier(&encoder);
    }

    // Down: split-K if u8 gs64 aligned (320 rows, 10240 columns: the standard
    // qmv only occupies 40 threadgroups), otherwise standard qmv.
    let mut down_chunks = 1;
    let mut separate_inject = inject;
    #[cfg(feature = "devtools")]
    let encoder = at_encoder_stage(encoder, &mut stages, "down/inject")?;
    for scratch in scratches {
        down_chunks = match &weights.down {
            MetalLinearWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                out_dim,
                in_dim,
                packed_cols,
                group_size: 64,
                bits: 8,
                groups,
            } if *in_dim == width
                && *packed_cols % DOWN_CHUNKS == 0
                && *packed_cols * 4 == *in_dim =>
            {
                let mut tiles = out_dim.div_ceil(8);
                let fused = decode.fused.zip(inject).filter(|_| single);
                if let Some((fusion, weight)) = fused {
                    encoder.choice(crate::chrome_trace::paths::Choice::Inject);
                    encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
                    encoder.bind_pipeline(&fusion.down_inject)?;
                    encoder.set_buffer(7, Some(weight), 0);
                    encoder.set_buffer(8, Some(&scratch.inject), 0);
                    set_value(&encoder, 9, &(INJECT_CHUNKS as u32));
                    tiles += dims.hc * (INJECT_CHUNKS / DOWN_CHUNKS);
                    separate_inject = None;
                } else {
                    encoder.choice(crate::chrome_trace::paths::Choice::SplitK);
                    encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
                    encoder.bind_pipeline(&kernels.qmv_u8_splitk)?;
                }
                encoder.set_buffer(0, Some(&scratch.normed), 0);
                encoder.set_buffer(1, Some(packed), *packed_offset);
                encoder.set_buffer(2, Some(scales), *scales_offset);
                encoder.set_buffer(3, Some(biases), *biases_offset);
                encoder.set_buffer(4, Some(&scratch.down_partial), 0);
                set_value(
                    &encoder,
                    5,
                    &[
                        *out_dim as u32,
                        *in_dim as u32,
                        *packed_cols as u32,
                        *groups as u32,
                    ],
                );
                set_value(&encoder, 6, &(DOWN_CHUNKS as u32));
                encoder.profile_dispatch();
                encoder.dispatch_thread_groups(
                    MTLSize::new(DOWN_CHUNKS as u64, tiles as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                #[cfg(test)]
                if fused.is_some() {
                    HC_DECODE_DISPATCHES.with(|counts| {
                        let (combine, down) = counts.get();
                        counts.set((combine, down + 1));
                    });
                }
                DOWN_CHUNKS
            }
            _ => {
                executor.encode_matmul_weight_buffers(
                    encoder,
                    &scratch.normed,
                    1,
                    width,
                    &weights.down,
                    &scratch.low,
                    true,
                )?;
                1
            }
        };
    }
    post_dispatch_barrier(&encoder);
    let low_bytes = (dims.lowrank * std::mem::size_of::<f32>()) as u64;
    for (r, scratch) in scratches.iter().enumerate() {
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "down/inject")?;
        if let Some(inject) = separate_inject {
            // Injection: 4 rows too short for a GEMV; slices in parallel,
            // partial sums reduced in `encode_hc_combine`.
            encoder.bind_pipeline(&kernels.hc_inject_partial)?;
            encoder.set_buffer(0, Some(&scratch.normed), 0);
            encoder.set_buffer(1, Some(inject), 0);
            encoder.set_buffer(2, Some(&scratch.inject), 0);
            set_value(&encoder, 3, &[width as u32, INJECT_CHUNKS as u32]);
            encoder.profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(INJECT_CHUNKS as u64, dims.hc as u64, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "silu/scale")?;
        encoder.bind_pipeline(&kernels.hc_silu_scale)?;
        let partial = if down_chunks == 1 {
            &scratch.low
        } else {
            &scratch.down_partial
        };
        encoder.set_buffer(0, Some(partial), 0);
        match &up_rows {
            Some(rows) => encoder.set_buffer(1, Some(rows.low), r as u64 * low_bytes),
            None => encoder.set_buffer(1, Some(&scratch.low), 0),
        }
        set_value(&encoder, 2, &(dims.lowrank as u32));
        set_value(&encoder, 3, &(dims.hc as f32));
        set_value(&encoder, 4, &(down_chunks as u32));
        dispatch_1d(encoder, dims.lowrank);
    }
    #[cfg(feature = "devtools")]
    let encoder = at_encoder_stage(encoder, &mut stages, "up")?;
    post_dispatch_barrier(&encoder);

    match &up_rows {
        // One weight pass for all rows.
        Some(rows) => {
            executor.encode_matmul_weight_buffers(
                encoder,
                rows.low,
                scratches.len(),
                dims.lowrank,
                &weights.up,
                rows.up,
                true,
            )?;
        }
        None => {
            for scratch in scratches {
                executor.encode_matmul_weight_buffers(
                    encoder,
                    &scratch.low,
                    1,
                    dims.lowrank,
                    &weights.up,
                    &scratch.up,
                    true,
                )?;
            }
        }
    }
    post_dispatch_barrier(&encoder);

    #[cfg(feature = "devtools")]
    let encoder = at_encoder_stage(encoder, &mut stages, "mix")?;
    let row_bytes = (dims.hidden * std::mem::size_of::<f32>()) as u64;
    let width_bytes = (width * std::mem::size_of::<f32>()) as u64;
    for (r, scratch) in scratches.iter().enumerate() {
        encoder.bind_pipeline(&kernels.hc_mix)?;
        encoder.set_buffer(0, Some(&scratch.normed), 0);
        match &up_rows {
            Some(rows) => encoder.set_buffer(1, Some(rows.up), r as u64 * width_bytes),
            None => encoder.set_buffer(1, Some(&scratch.up), 0),
        }
        encoder.set_buffer(2, Some(x), r as u64 * row_bytes);
        set_value(&encoder, 3, &[dims.hidden as u32, dims.hc as u32]);
        dispatch_1d(encoder, dims.hidden);
    }
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// `out = h + 2σ(inject/hc)·f` over the `hc` streams; `inject` is the raw
/// product left by [`encode_hc_mix`] in `scratch.inject`.
pub(crate) fn encode_hc_combine(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    scratch: &HcScratch,
    dims: HcDims,
    h: &BufferRef,
    f: &BufferRef,
    out: &BufferRef,
) -> crate::Result<()> {
    encode_hc_combine_rows(
        kernels,
        encoder,
        std::slice::from_ref(scratch),
        dims,
        &[(h, out)],
        f,
    )?;
    Ok(())
}

/// [`encode_hc_combine`] on several rows: row `r` combines `rows[r].0` with
/// `f` at row `r` (`[rows, hidden]`) into `rows[r].1`, one barrier in all.
pub(crate) fn encode_hc_combine_rows(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    scratches: &[HcScratch],
    dims: HcDims,
    rows: &[(&BufferRef, &BufferRef)],
    f: &BufferRef,
) -> crate::Result<()> {
    let row_bytes = (dims.hidden * std::mem::size_of::<f32>()) as u64;
    for (r, (scratch, (h, out))) in scratches.iter().zip(rows).enumerate() {
        encoder.bind_pipeline(&kernels.hc_combine)?;
        encoder.set_buffer(0, Some(*h), 0);
        encoder.set_buffer(1, Some(&scratch.inject), 0);
        encoder.set_buffer(2, Some(f), r as u64 * row_bytes);
        encoder.set_buffer(3, Some(*out), 0);
        set_value(
            &encoder,
            4,
            &[dims.hidden as u32, dims.hc as u32, INJECT_CHUNKS as u32, 0],
        );
        dispatch_1d(encoder, dims.width());
    }
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// Hyper-connection scratch of contiguous rows (`[rows, ...]`), for
/// [`encode_hc_mix_rows_contig`] and [`encode_hc_combine_rows_contig`].
pub(crate) struct HcRowsScratch {
    /// `[rows, width]` or its `[rows, hc]` prefix for a compact FAST boundary.
    pub(crate) normed: Buffer,
    /// Optional bf16 mirror, owned by the row batch through down and injection.
    pub(crate) normed_bf16: Option<Buffer>,
    /// `[rows, lowrank]` (SiLU output, input of the up projection).
    pub(crate) low: Buffer,
    /// `[rows, width]`, or just the small fallback tails for fused AR prefill.
    pub(crate) up: Buffer,
    /// `[rows, hc·INJECT_CHUNKS]`.
    pub(crate) inject: Buffer,
    /// `[rows, lowrank·DOWN_CHUNKS]` (`[rows, lowrank]` without split-K).
    pub(crate) down_partial: Buffer,
}

/// Extra row storage for the Qwen4-35B FAST norm epilogues. The same predicate
/// drives the memory guard and allocation; exact/verify row buffers omit it.
pub(crate) fn hc_bf16_mirror_bytes(dims: HcDims, rows: usize) -> u64 {
    if dims.hidden != 2048 || dims.hc != 4 || !crate::runtime_flags::qwen4_hc_bf16_mirror() {
        return 0;
    }
    rows.checked_mul(8192)
        .filter(|&n| n <= u32::MAX as usize)
        .map_or(0, |n| n as u64 * 2)
}

impl HcRowsScratch {
    fn bf16_mirror(
        &self,
        kernels: &FlashNextKernels,
        dims: HcDims,
        rows: usize,
    ) -> Option<&Buffer> {
        if crate::metal_backend::verify_strict_active() {
            return None;
        }
        let bytes = hc_bf16_mirror_bytes(dims, rows);
        let pipeline = &kernels.fast_prefill().ok()?.hc_norm_mirror_rows;
        self.normed_bf16.as_ref().filter(|buffer| {
            bytes > 0
                && buffer.length() >= bytes
                && pipeline.thread_execution_width() == 32
                && pipeline.max_total_threads_per_threadgroup() >= 1024
        })
    }
}

/// Standalone row norm, optionally producing the shared bf16 input with the
/// same reduction as the exact kernel. The mirror must span `[rows,width]`.
#[expect(clippy::too_many_arguments, reason = "explicit norm buffers and shape")]
pub(crate) fn encode_hc_norm_rows(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    norm: &BufferRef,
    scratch: &HcRowsScratch,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    mirror: Option<&BufferRef>,
) -> Result<()> {
    let pipeline = if mirror.is_some() {
        &kernels.fast_prefill()?.hc_norm_mirror_rows
    } else {
        &kernels.rms_norm_1p_groups_rows
    };
    encoder.bind_pipeline(pipeline)?;
    encoder.set_buffer(0, Some(h), 0);
    encoder.set_buffer(1, Some(norm), 0);
    encoder.set_buffer(2, Some(&scratch.normed), 0);
    set_value(&encoder, 3, &(dims.hidden as u32));
    set_value(&encoder, 4, &dims.eps);
    set_value(&encoder, 5, &(dims.width() as u32));
    if let Some(mirror) = mirror {
        encoder.set_buffer(6, Some(mirror), 0);
    }
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(dims.hc as u64, rows as u64, 1),
        MTLSize::new(1024, 1, 1),
    );
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// [`encode_hc_mix_rows`] on contiguous rows: `h` is `[rows, width]`, `x`
/// `[rows, hidden]`. One dispatch per phase for all rows with the row twins of
/// the single-row kernels (same inline bodies). By default, the u8 Down shares
/// each weight word across 4 input rows and their activations across 4 output
/// rows: each row keeps the single-row bits.
/// `fast` is granted only by target row prefill; eligible projections then use
/// bf16 NAX products while every declined projection retains this exact path.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit pipelines, weights, scratch and buffers"
)]
// NOTE: The named lifetime binds the devtools stage hook. Without devtools
// clippy calls it needless, and only under some feature sets, so `expect`
// would be unfulfilled elsewhere.
#[allow(clippy::needless_lifetimes)]
pub(crate) fn encode_hc_mix_rows_contig<'encoder>(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl StageEncoder<'encoder>,
    weights: &HcWeights,
    scratch: &HcRowsScratch,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    x: &BufferRef,
    fast: bool,
    projection: Option<ProjectionRows>,
    #[cfg(feature = "devtools")] stages: Option<&mut EncoderStageHook<'encoder, '_>>,
) -> Result<()> {
    encode_hc_mix_rows_contig_impl(
        kernels,
        executor,
        encoder,
        weights,
        scratch,
        dims,
        rows,
        h,
        x,
        HcRowMode::Standard { fast },
        projection,
        #[cfg(feature = "devtools")]
        stages,
    )
}

/// Layout written by combine for the next site. Standalone norms always
/// materialize the full row, including the first mix after PLE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HcNorm {
    Full = 1,
    Inverse = 2,
}

/// FAST prefill consumes the preceding combine's norm when available.
/// Down/injection/Up retain the shared FAST GEMM routing and exact fallbacks.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit row buffers"
)]
#[allow(clippy::needless_lifetimes)]
pub(super) fn encode_hc_mix_rows_contig_fast<'encoder>(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: &'encoder ComputeCommandEncoderRef,
    weights: &HcWeights,
    scratch: &HcRowsScratch,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    x: &BufferRef,
    norm: Option<HcNorm>,
    projection: Option<ProjectionRows>,
    #[cfg(feature = "devtools")] stages: Option<&mut EncoderStageHook<'encoder, '_>>,
) -> Result<()> {
    encode_hc_mix_rows_contig_impl(
        kernels,
        executor,
        encoder,
        weights,
        scratch,
        dims,
        rows,
        h,
        x,
        HcRowMode::Fused { norm },
        projection,
        #[cfg(feature = "devtools")]
        stages,
    )
}

/// The seed has no combine. Keep the decode split-K layout and replicate
/// the scalar QMV for Up and for any non-split Down.
#[expect(clippy::too_many_arguments, reason = "explicit row buffers")]
pub(super) fn encode_hc_seed_rows(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    weights: &HcWeights,
    scratch: &HcRowsScratch,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    x: &BufferRef,
) -> Result<()> {
    encode_hc_mix_rows_contig_impl(
        kernels,
        executor,
        encoder,
        weights,
        scratch,
        dims,
        rows,
        h,
        x,
        HcRowMode::Seed,
        None,
        #[cfg(feature = "devtools")]
        None,
    )
}

enum HcRowMode {
    Standard { fast: bool },
    Fused { norm: Option<HcNorm> },
    Seed,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit row buffers"
)]
#[allow(clippy::needless_lifetimes)]
fn encode_hc_mix_rows_contig_impl<'encoder>(
    kernels: &FlashNextKernels,
    executor: &MetalExecutor,
    encoder: impl StageEncoder<'encoder>,
    weights: &HcWeights,
    scratch: &HcRowsScratch,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    x: &BufferRef,
    mode: HcRowMode,
    projection: Option<ProjectionRows>,
    #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
) -> Result<()> {
    let (fast, fused, norm, seed) = match mode {
        HcRowMode::Standard { fast } => (fast, false, None, false),
        HcRowMode::Fused { norm } => (true, true, norm, false),
        HcRowMode::Seed => (false, false, None, true),
    };
    let mix = if fused {
        &kernels.fast_prefill()?.hc_mix_rows_local
    } else {
        &kernels.hc_mix_rows
    };
    let width = dims.width();
    let grid = |x: usize, y: usize, z: usize| MTLSize::new(x as u64, y as u64, z as u64);
    let mirror = if fused {
        scratch.bf16_mirror(kernels, dims, rows)
    } else {
        None
    };
    let inv_kernels = if norm == Some(HcNorm::Inverse) {
        Some(
            kernels
                .fast_prefill()?
                .hc_inv
                .as_ref()
                .filter(|_| mirror.is_some())
                .ok_or_else(|| {
                    crate::InferError::Config(
                        "missing HC inverse norm pipelines or bf16 mirror".into(),
                    )
                })?,
        )
    } else {
        None
    };
    let inverse = inv_kernels.is_some();
    let values = if inverse { h } else { &scratch.normed };
    let encoder = if norm.is_none() {
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "norm")?;
        encode_hc_norm_rows(
            kernels,
            encoder,
            &weights.norm,
            scratch,
            dims,
            rows,
            h,
            mirror.map(|buffer| &**buffer),
        )?;
        encoder
    } else {
        encoder
    };

    // Down and injection read the same normalized input and already share
    // one barrier; keep that dispatch group intact when profiling.
    #[cfg(feature = "devtools")]
    let encoder = at_encoder_stage(encoder, &mut stages, "down/inject")?;
    // With inverses the checked mirror is the only GEMM operand. The f32
    // readers below take the residual and reconstruct each value locally.
    let mut normed = LinearNaxInput::for_hc(values, rows, width, mirror);
    let mut project_normed = |weight: &MetalLinearWeightBuffers, output: &BufferRef| {
        if let Some(plan) = projection {
            #[cfg(test)]
            crate::metal_backend::ops::shadow::visit_rows(
                if std::ptr::eq(weight, &weights.down) {
                    "hc_down"
                } else {
                    "hc_inject"
                },
                rows,
            );
            plan.try_prepared(executor, encoder, &mut normed, weight, output)
        } else {
            executor.encode_linear_by_quant_shape_with_precision(
                encoder,
                &mut normed,
                weight,
                output,
                fast.then_some(TiledPrecision::Fast),
            )
        }
    };
    let down_chunks = if project_normed(&weights.down, &scratch.down_partial)? {
        1
    } else {
        if fast {
            executor.validate_linear_fallback_buffers(
                values,
                rows,
                width,
                &weights.down,
                &scratch.down_partial,
            )?;
        }
        match &weights.down {
            MetalLinearWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                out_dim,
                in_dim,
                packed_cols,
                group_size: 64,
                bits: 8,
                groups,
            } if *in_dim == width
                && *packed_cols % DOWN_CHUNKS == 0
                && *packed_cols * 4 == *in_dim =>
            {
                let ob = hc_down_ob_enabled();
                let (pipeline, down_grid) = if ob {
                    (
                        &kernels.qmv_u8_splitk_rows_ob,
                        grid(DOWN_CHUNKS, out_dim.div_ceil(32), rows.div_ceil(4)),
                    )
                } else {
                    (
                        &kernels.qmv_u8_splitk_rows8,
                        grid(DOWN_CHUNKS, out_dim.div_ceil(8), rows.div_ceil(8)),
                    )
                };
                encoder.bind_pipeline(inv_kernels.map_or(pipeline, |k| &k.down))?;
                encoder.set_buffer(0, Some(values), 0);
                encoder.set_buffer(1, Some(packed), *packed_offset);
                encoder.set_buffer(2, Some(scales), *scales_offset);
                encoder.set_buffer(3, Some(biases), *biases_offset);
                encoder.set_buffer(4, Some(&scratch.down_partial), 0);
                set_value(
                    &encoder,
                    5,
                    &[
                        *out_dim as u32,
                        *in_dim as u32,
                        *packed_cols as u32,
                        *groups as u32,
                    ],
                );
                set_value(&encoder, 6, &(DOWN_CHUNKS as u32));
                if inverse {
                    set_value(&encoder, 7, &[rows as u32, u32::from(ob)]);
                    encoder.set_buffer(8, Some(&scratch.normed), 0);
                    encoder.set_buffer(9, Some(&weights.norm), 0);
                } else {
                    set_value(&encoder, 7, &(rows as u32));
                }
                encoder.profile_dispatch();
                encoder.dispatch_thread_groups(down_grid, MTLSize::new(256, 1, 1));
                DOWN_CHUNKS
            }
            _ if seed => {
                executor.encode_affine_qmv_rows(
                    encoder,
                    &scratch.normed,
                    rows,
                    width,
                    &weights.down,
                    &scratch.down_partial,
                    0,
                )?;
                1
            }
            _ => {
                executor.encode_matmul_weight_buffers(
                    encoder,
                    &scratch.normed,
                    rows,
                    width,
                    &weights.down,
                    &scratch.down_partial,
                    true,
                )?;
                1
            }
        }
    };
    if let Some(inject) = weights.inject.as_ref().filter(|_| !seed) {
        // NOTE: Low is not live until SiLU below. Reuse it for [rows,hc]
        // injection outputs, then restore the partial-sum ABI for combine.
        let projected = if fast && dims.lowrank >= dims.hc {
            match weights.inject_linear(dims) {
                Some(weight) => project_normed(&weight, &scratch.low)?,
                None => false,
            }
        } else {
            false
        };
        if projected {
            encoder.bind_pipeline(&kernels.hc_inject_gemm_partials)?;
            encoder.set_buffer(0, Some(&scratch.low), 0);
            encoder.set_buffer(1, Some(&scratch.inject), 0);
            set_value(
                &encoder,
                2,
                &[(rows * dims.hc) as u32, INJECT_CHUNKS as u32],
            );
            dispatch_1d(encoder, rows * dims.hc * INJECT_CHUNKS);
        } else {
            encoder.bind_pipeline(
                inv_kernels.map_or(&kernels.hc_inject_partial_rows, |k| &k.inject),
            )?;
            encoder.set_buffer(0, Some(values), 0);
            encoder.set_buffer(1, Some(inject), 0);
            encoder.set_buffer(2, Some(&scratch.inject), 0);
            set_value(&encoder, 3, &[width as u32, INJECT_CHUNKS as u32]);
            set_value(&encoder, 4, &(dims.hc as u32));
            if inverse {
                encoder.set_buffer(5, Some(&scratch.normed), 0);
                encoder.set_buffer(6, Some(&weights.norm), 0);
            }
            encoder.profile_dispatch();
            encoder.dispatch_thread_groups(
                grid(INJECT_CHUNKS, dims.hc, rows),
                MTLSize::new(256, 1, 1),
            );
        }
    }
    #[cfg(test)]
    if !seed && weights.inject.is_some() {
        crate::metal_backend::ops::shadow::save(
            executor,
            &encoder,
            &[
                (
                    "HC down",
                    &scratch.down_partial,
                    rows * dims.lowrank * down_chunks,
                ),
                ("HC inject", &scratch.inject, rows * dims.hc * INJECT_CHUNKS),
            ],
        )?;
    }
    post_dispatch_barrier(&encoder);
    #[cfg(feature = "devtools")]
    let encoder = at_encoder_stage(encoder, &mut stages, "silu/scale")?;
    encoder.bind_pipeline(&kernels.hc_silu_scale_rows)?;
    encoder.set_buffer(0, Some(&scratch.down_partial), 0);
    encoder.set_buffer(1, Some(&scratch.low), 0);
    set_value(&encoder, 2, &(dims.lowrank as u32));
    set_value(&encoder, 3, &(dims.hc as f32));
    set_value(&encoder, 4, &(down_chunks as u32));
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        grid(dims.lowrank.div_ceil(256), rows, 1),
        MTLSize::new(256, 1, 1),
    );
    post_dispatch_barrier(&encoder);
    // Only the ordinary FAST row site may bypass the canonical up buffer.
    // Seed, strict verification and the shared projection oracle retain it.
    if let Some(up_mix) = weights.up_mix.as_ref().filter(|_| {
        fused
            && projection.is_none()
            && rows >= HcUpMix::MIN_ROWS
            && HcUpMix::requested(dims.hc, dims.hidden, dims.lowrank)
    }) {
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "up/mix")?;
        // NOTE: Fusion writes only f32 x. Any future consumer of mix side
        // outputs (such as a bf16 copy of x) must disable fusion here or
        // have the fused kernel emit those outputs too.
        let input = if inverse {
            HcMixInput::Inverse {
                residual: h,
                inv: &scratch.normed,
                gain: &weights.norm,
            }
        } else {
            HcMixInput::Normalized(&scratch.normed)
        };
        return up_mix.encode(executor, encoder, &scratch.low, input, x, rows);
    }
    #[cfg(feature = "devtools")]
    let encoder = at_encoder_stage(encoder, &mut stages, "up")?;
    if seed {
        executor.encode_affine_qmv_rows(
            encoder,
            &scratch.low,
            rows,
            dims.lowrank,
            &weights.up,
            &scratch.up,
            0,
        )?;
    } else if !match projection {
        Some(plan) => {
            #[cfg(test)]
            crate::metal_backend::ops::shadow::visit_rows("hc_up", rows);
            plan.try_prepared(
                executor,
                encoder,
                &mut LinearNaxInput::new(&scratch.low, rows, dims.lowrank),
                &weights.up,
                &scratch.up,
            )?
        }
        None => executor.encode_linear_by_quant_shape(
            encoder,
            &scratch.low,
            rows,
            dims.lowrank,
            &weights.up,
            &scratch.up,
            fast,
        )?,
    } {
        if fast {
            executor.validate_linear_fallback_buffers(
                &scratch.low,
                rows,
                dims.lowrank,
                &weights.up,
                &scratch.up,
            )?;
        }
        executor.encode_matmul_weight_buffers(
            encoder,
            &scratch.low,
            rows,
            dims.lowrank,
            &weights.up,
            &scratch.up,
            true,
        )?;
    }
    #[cfg(test)]
    if !seed {
        crate::metal_backend::ops::shadow::save(
            executor,
            &encoder,
            &[("HC up", &scratch.up, rows * width)],
        )?;
    }
    post_dispatch_barrier(&encoder);
    #[cfg(feature = "devtools")]
    let encoder = at_encoder_stage(encoder, &mut stages, "mix")?;
    encoder.bind_pipeline(mix)?;
    encoder.set_buffer(0, Some(values), 0);
    encoder.set_buffer(1, Some(&scratch.up), 0);
    encoder.set_buffer(2, Some(x), 0);
    if fused {
        set_value(
            &encoder,
            3,
            &[dims.hidden as u32, dims.hc as u32, u32::from(inverse), 0],
        );
        encoder.set_buffer(4, Some(&scratch.normed), 0);
        encoder.set_buffer(5, Some(&weights.norm), 0);
    } else {
        set_value(&encoder, 3, &[dims.hidden as u32, dims.hc as u32]);
    }
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        grid(dims.hidden.div_ceil(256), rows, 1),
        MTLSize::new(256, 1, 1),
    );
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// [`encode_hc_combine_rows`] on contiguous rows: `out = combine(h, f)` with
/// `h`/`out` `[rows, width]` and `f` `[rows, hidden]`, one dispatch.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit pipelines, scratch and buffers"
)]
pub(crate) fn encode_hc_combine_rows_contig(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    scratch: &HcRowsScratch,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    f: &BufferRef,
    out: &BufferRef,
) -> crate::Result<()> {
    encoder.bind_pipeline(&kernels.hc_combine_rows)?;
    encoder.set_buffer(0, Some(h), 0);
    encoder.set_buffer(1, Some(&scratch.inject), 0);
    encoder.set_buffer(2, Some(f), 0);
    encoder.set_buffer(3, Some(out), 0);
    set_value(
        &encoder,
        4,
        &[dims.hidden as u32, dims.hc as u32, INJECT_CHUNKS as u32, 0],
    );
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(dims.width().div_ceil(256) as u64, rows as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    post_dispatch_barrier(&encoder);
    Ok(())
}

/// Register storage in the fused kernel holds four columns per thread.
/// Larger groups retain the old combine followed by the standalone norm.
pub(crate) fn hc_combine_norm_supported(dims: HcDims) -> bool {
    (1..=4096).contains(&dims.hidden)
}

/// FAST combine with an optional next-site norm. The caller must only supply
/// a norm when no PLE or other residual transformation intervenes.
#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding: explicit row buffers"
)]
pub(super) fn encode_hc_combine_norm_rows(
    kernels: &FlashNextKernels,
    encoder: impl DispatchEncoder,
    scratch: &HcRowsScratch,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    f: &BufferRef,
    out: &BufferRef,
    next: Option<&HcWeights>,
) -> Result<Option<HcNorm>> {
    let fast = kernels.fast_prefill()?;
    let mirror = next.and_then(|_| scratch.bf16_mirror(kernels, dims, rows));
    let next_norm = next.map(|weights| {
        // The mirror guarantees four 2048-wide streams. Only compact a site
        // whose exact down fallback also knows how to read that layout.
        let inverse = mirror.is_some()
            && fast.hc_inv.is_some()
            && crate::runtime_flags::qwen4_hc_inv_norm()
            && matches!(
                &weights.down,
                MetalLinearWeightBuffers::AffineQuantized {
                    bits: 8,
                    group_size: 64,
                    in_dim: 8192,
                    packed_cols: 2048,
                    ..
                }
            );
        (
            &*weights.norm,
            if inverse {
                HcNorm::Inverse
            } else {
                HcNorm::Full
            },
        )
    });
    encode_combine_norm(
        &fast.hc_combine_norm_rows,
        encoder,
        &scratch.inject,
        &scratch.normed,
        dims,
        rows,
        h,
        f,
        out,
        next_norm,
        mirror.map(|buffer| &**buffer),
    )?;
    Ok(next_norm.map(|(_, layout)| layout))
}

/// Shared binding layout. Decode never requests the optional bf16 copy.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit Metal buffers for both row layouts"
)]
fn encode_combine_norm(
    pipeline: &ComputePipelineStateRef,
    encoder: impl DispatchEncoder,
    inject: &BufferRef,
    normed: &BufferRef,
    dims: HcDims,
    rows: usize,
    h: &BufferRef,
    f: &BufferRef,
    out: &BufferRef,
    next_norm: Option<(&BufferRef, HcNorm)>,
    mirror: Option<&BufferRef>,
) -> crate::Result<()> {
    debug_assert!(hc_combine_norm_supported(dims));
    encoder.bind_pipeline(pipeline)?;
    encoder.set_buffer(0, Some(h), 0);
    encoder.set_buffer(1, Some(inject), 0);
    encoder.set_buffer(2, Some(f), 0);
    encoder.set_buffer(3, Some(out), 0);
    set_value(
        &encoder,
        4,
        &[
            dims.hidden as u32,
            dims.hc as u32,
            INJECT_CHUNKS as u32,
            next_norm.map_or(0, |(_, layout)| layout as u32),
        ],
    );
    encoder.set_buffer(5, Some(next_norm.map_or(h, |(norm, _)| norm)), 0);
    encoder.set_buffer(6, Some(normed), 0);
    set_value(&encoder, 7, &dims.eps);
    encoder.set_buffer(8, Some(mirror.unwrap_or(normed)), 0);
    set_value(&encoder, 9, &u32::from(mirror.is_some()));
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(dims.hc as u64, rows as u64, 1),
        MTLSize::new(1024, 1, 1),
    );
    post_dispatch_barrier(&encoder);
    Ok(())
}
