//! Resident and verification HC. Split at the only cross-stream dependency: the eight
//! down partials must all be visible before any group starts the up QMV.

use crate::metal_backend::observer::DispatchEncoder;
use metal::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLSize};

use super::super::kernels::compile_kernels;
use super::hc::{HcDims, HcRowsScratch, HcWeights, DOWN_CHUNKS, INJECT_CHUNKS};
use super::set_value;
use crate::metal_backend::{post_dispatch_barrier, MetalExecutor, MetalLinearWeightBuffers};
use crate::{InferError, Result};

const _: () = assert!(DOWN_CHUNKS == 8 && INJECT_CHUNKS == 16);

const DOWN_ROWS: usize = 32;
const MIX_COLUMNS: usize = 16;
const INJECTIONS_PER_GROUP: usize = 2;

fn supported(dims: HcDims) -> bool {
    matches!(
        (dims.hc, dims.hidden, dims.lowrank),
        (4, 2048, 256) | (4, 2560, 320)
    )
}

fn mix_tiles(dims: HcDims, inject: bool) -> usize {
    dims.hidden / MIX_COLUMNS + usize::from(inject) * dims.hc * INJECT_CHUNKS / INJECTIONS_PER_GROUP
}

pub(super) struct Kernels {
    down: ComputePipelineState,
    mix: ComputePipelineState,
}

impl Kernels {
    pub(super) fn new(device: &Device) -> Result<Self> {
        // Keep HC precise. The up dot product alone follows the executor's
        // matmul compilation mode, including the fast-math kill switch.
        let source = concat!(
            include_str!("hc_partials.metal"),
            include_str!("hc_boundary.metal"),
        );
        let fast = crate::runtime_flags::metal_flags::metal_fast_math_enabled()
            .then(|| format!("#define HC_FAST_UP 1\n{source}"));
        let source = fast.as_deref().unwrap_or(source);
        let [down, mix]: [ComputePipelineState; 2] = compile_kernels(
            device,
            source,
            &["flash_next_hc_boundary_down", "flash_next_hc_boundary_mix"],
            false,
        )?
        .try_into()
        .map_err(|_| InferError::Metal("missing HC boundary pipelines".into()))?;
        for (pipeline, threads) in [(&down, 1024), (&mix, 512)] {
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < threads
            {
                return Err(InferError::Metal(format!(
                    "HC boundary requires 32 lanes and {threads} threads per group"
                )));
            }
        }
        Ok(Self { down, mix })
    }
}

/// Packed words, scales and biases may be views into larger allocations.
struct Affine<'a>([(&'a BufferRef, u64); 3]);

impl<'a> Affine<'a> {
    fn new(weight: &'a MetalLinearWeightBuffers, rows: usize, cols: usize) -> Option<Self> {
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            out_dim,
            in_dim,
            packed_cols,
            groups,
            bits: 8,
            group_size: 64,
        } = weight
        else {
            return None;
        };
        if (*out_dim, *in_dim, *packed_cols, *groups) != (rows, cols, cols / 4, cols / 64)
            || !packed_offset.is_multiple_of(4)
            || !scales_offset.is_multiple_of(2)
            || !biases_offset.is_multiple_of(2)
        {
            return None;
        }
        Some(Self([
            (packed, *packed_offset),
            (scales, *scales_offset),
            (biases, *biases_offset),
        ]))
    }

    fn bind(&self, encoder: &ComputeCommandEncoderRef) {
        for (i, (buffer, offset)) in self.0.iter().enumerate() {
            encoder.set_buffer(i as u64 + 1, Some(buffer), *offset);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// (combined down, standalone down, mix), local to the encoding thread.
    pub(super) static DISPATCHES: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// Validate both projections before writing anything. A pending site belongs
/// to the next mix of this batch only, including across layer captures.
pub(super) struct Site<'a> {
    kernels: &'a Kernels,
    pub(super) weights: &'a HcWeights,
    dims: HcDims,
    rows: usize,
    down: Affine<'a>,
    up: Affine<'a>,
}

impl<'a> Site<'a> {
    pub(super) fn new(
        kernels: &'a Kernels,
        executor: &MetalExecutor,
        dims: HcDims,
        weights: &'a HcWeights,
        rows: usize,
    ) -> Option<Self> {
        if !supported(dims) || !executor.uses_u8_align64_qmv(rows, dims.lowrank, dims.width()) {
            return None;
        }
        Some(Self {
            kernels,
            weights,
            dims,
            rows,
            down: Affine::new(&weights.down, dims.lowrank, dims.width())?,
            up: Affine::new(&weights.up, dims.width(), dims.lowrank)?,
        })
    }

    /// The first mix and the one after PLE read an already materialized row.
    pub(super) fn down(
        &self,
        encoder: impl DispatchEncoder,
        scratch: &HcRowsScratch,
        h: &BufferRef,
        combine: Option<(&BufferRef, &BufferRef)>,
    ) -> crate::Result<()> {
        let dims = self.dims;
        encoder.choice(crate::chrome_trace::paths::Choice::Boundary);
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.bind_pipeline(&self.kernels.down)?;
        encoder.set_buffer(0, Some(h), 0);
        self.down.bind(&encoder);
        encoder.set_buffer(4, Some(&scratch.down_partial), 0);
        set_value(
            &encoder,
            5,
            &[
                dims.hidden as u32,
                dims.lowrank as u32,
                u32::from(combine.is_some()),
                0,
            ],
        );
        // Unused bindings must still be valid when combine is disabled.
        let (f, out) = combine.unwrap_or((h, &scratch.up));
        encoder.set_buffer(6, Some(&scratch.inject), 0);
        encoder.set_buffer(7, Some(f), 0);
        encoder.set_buffer(8, Some(out), 0);
        encoder.set_buffer(9, Some(&self.weights.norm), 0);
        encoder.set_buffer(10, Some(&scratch.normed), 0);
        set_value(&encoder, 11, &dims.eps);
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                DOWN_CHUNKS as u64,
                (dims.lowrank / DOWN_ROWS) as u64,
                self.rows as u64,
            ),
            MTLSize::new(1024, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        #[cfg(test)]
        DISPATCHES.with(|counts| {
            let (combined, standalone, mix) = counts.get();
            counts.set((
                combined + usize::from(combine.is_some()),
                standalone + usize::from(combine.is_none()),
                mix,
            ));
        });
        Ok(())
    }

    pub(super) fn mix(
        &self,
        encoder: impl DispatchEncoder,
        scratch: &HcRowsScratch,
        x: &BufferRef,
    ) -> crate::Result<()> {
        let dims = self.dims;
        let inject = self.weights.inject.as_deref();
        encoder.choice(crate::chrome_trace::paths::Choice::Boundary);
        encoder.choice(crate::chrome_trace::paths::Choice::Qmv);
        encoder.bind_pipeline(&self.kernels.mix)?;
        encoder.set_buffer(0, Some(&scratch.down_partial), 0);
        self.up.bind(&encoder);
        encoder.set_buffer(4, Some(x), 0);
        set_value(&encoder, 5, &[dims.hidden as u32, dims.lowrank as u32]);
        encoder.set_buffer(6, Some(&scratch.normed), 0);
        encoder.set_buffer(7, Some(inject.unwrap_or(&self.weights.norm)), 0);
        encoder.set_buffer(8, Some(&scratch.inject), 0);
        encoder.set_buffer(9, Some(&scratch.low), 0);
        encoder.set_buffer(10, Some(&scratch.up), 0);
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                mix_tiles(dims, inject.is_some()) as u64,
                self.rows as u64,
                1,
            ),
            MTLSize::new(512, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        #[cfg(test)]
        DISPATCHES.with(|counts| {
            let (combined, standalone, mix) = counts.get();
            counts.set((combined, standalone, mix + 1));
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_boundary_grid_covers_each_output_once() {
        for (hidden, lowrank) in [(2048, 256), (2560, 320)] {
            let dims = HcDims {
                hidden,
                lowrank,
                hc: 4,
                eps: 1e-6,
            };
            assert!(supported(dims));
            assert!(!supported(HcDims { hc: 2, ..dims }));
            assert!(!supported(HcDims {
                lowrank: 512,
                ..dims
            }));

            // In each 1024-thread group the two halves independently
            // reproduce the stream norm. Only tile.y == 0 writes the row.
            let mut owners = vec![0; dims.width()];
            let length = dims.width() / DOWN_CHUNKS;
            for chunk in 0..DOWN_CHUNKS {
                let stream = chunk / 2;
                let start = chunk % 2 * length;
                for tid in 0..1024 {
                    for col in (tid..hidden).step_by(1024) {
                        if (start..start + length).contains(&col) {
                            owners[stream * hidden + col] += 1;
                        }
                    }
                }
            }
            assert!(owners.iter().all(|&n| n == 1));
            assert_eq!(lowrank / DOWN_ROWS * (1024 / 32), lowrank);
            assert_eq!(mix_tiles(dims, false) * (512 / 32), hidden);
            let extra = mix_tiles(dims, true) - mix_tiles(dims, false);
            assert_eq!(extra * (512 / 256), dims.hc * INJECT_CHUNKS);
        }
    }
}
