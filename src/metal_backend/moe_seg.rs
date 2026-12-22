//! Compact, expert-sorted Qwen4 FAST prefill. Both projections share the
//! unpadded rows, so each can choose its own tile height without a repack.

use super::*;

const EXPERTS: usize = 256;
const TOP_K: usize = 8;
const HIDDEN: usize = 2048;
const INTER: usize = 512;
const GX: usize = 32;

#[cfg(test)]
thread_local! {
    static CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn moe_seg_calls() -> usize {
    CALLS.get()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tile {
    Db64,
    Db64X,
    Db96X,
    Seg96X,
    Seg128X,
}

impl Tile {
    fn bm(self) -> usize {
        match self {
            Self::Db64 | Self::Db64X => 64,
            Self::Db96X | Self::Seg96X => 96,
            Self::Seg128X => 128,
        }
    }

    fn capacity(self, slots: usize) -> usize {
        slots.div_ceil(self.bm()) + EXPERTS
    }

    fn grid(self, slots: usize, columns: usize) -> MTLSize {
        let tiles = self.capacity(slots);
        let cols = columns / 64;
        if self == Self::Db64 {
            MTLSize::new(cols as u64, tiles as u64, 1)
        } else {
            MTLSize::new(GX as u64, (tiles.div_ceil(GX) * cols) as u64, 1)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    slots: usize,
    gate: Tile,
    down: Tile,
}

impl Plan {
    fn new(rows: usize, experts: usize, top_k: usize, hidden: usize, inter: usize) -> Option<Self> {
        if rows < 1024 || (experts, top_k, hidden, inter) != (EXPERTS, TOP_K, HIDDEN, INTER) {
            return None;
        }
        let slots = rows.checked_mul(top_k)?;
        if slots.checked_mul(hidden)? > u32::MAX as usize {
            return None;
        }
        // oMLX _plan uses the actual chunk, including a short final chunk.
        // K=512 stays on the streaming schedule longer than K=2048.
        let mean = slots / experts;
        let gate = match mean {
            0..36 => Tile::Db64,
            36..48 => Tile::Db64X,
            48..96 => Tile::Db96X,
            _ => Tile::Seg128X,
        };
        let down = if mean < 120 { Tile::Db64 } else { Tile::Seg96X };
        Some(Self { slots, gate, down })
    }

    fn descriptor_words(self) -> usize {
        // One uint4 header, then the two independent lists of uint4 tiles.
        4 * (1 + self.gate.capacity(self.slots) + self.down.capacity(self.slots))
    }
}

#[derive(Debug)]
pub(super) struct Pipelines {
    offsets: ComputePipelineState,
    perm: ComputePipelineState,
    gate64: ComputePipelineState,
    gate64_x: ComputePipelineState,
    gate96: ComputePipelineState,
    gate128: ComputePipelineState,
    down64: ComputePipelineState,
    down96: ComputePipelineState,
    combine: ComputePipelineState,
}

impl Pipelines {
    fn new(device: &Device) -> Result<Self> {
        // Reuse NaxFrag without introducing an experimental kernel into the
        // default library. A compiler failure leaves the existing PSOs intact.
        let source = concat!(
            include_str!("na_gemm.metal"),
            "\n",
            include_str!("moe_seg.metal")
        );
        let lib = pipelines::compile_library(device, source, true, "Qwen4 MoE segments")?;
        let load = |name: &str, threads| {
            let pipeline = pipelines::pipeline(&lib, device, name)?;
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < threads
            {
                return Err(InferError::Metal(format!(
                    "unsupported threadgroup for {name}"
                )));
            }
            Ok(pipeline)
        };
        Ok(Self {
            offsets: load("moe_seg_offsets", 256)?,
            perm: load("moe_seg_perm", 256)?,
            gate64: load("moe_seg_gate_db64", 128)?,
            gate64_x: load("moe_seg_gate_db64_x", 128)?,
            gate96: load("moe_seg_gate_db96_x", 192)?,
            gate128: load("moe_seg_gate_128_x", 256)?,
            down64: load("moe_seg_down_db64", 128)?,
            down96: load("moe_seg_down_96_x", 192)?,
            combine: load("moe_seg_weighted_sum", 256)?,
        })
    }
}

fn valid_weight(w: &StackedAffineBuffers, n: usize, k: usize) -> bool {
    let fits = |buf: &BufferRef, offset: u64, bytes: usize| {
        offset
            .checked_add(bytes as u64)
            .is_some_and(|end| end <= buf.length())
    };
    (w.experts, w.out_dim, w.in_dim, w.bits, w.group_size) == (EXPERTS, n, k, 4, 64)
        && w.packed_cols == k / 8
        && w.groups == k / 64
        && w.packed_offset.is_multiple_of(16)
        && w.scales_offset.is_multiple_of(2)
        && w.biases_offset.is_multiple_of(2)
        && fits(&w.packed, w.packed_offset, EXPERTS * n * k / 2)
        && fits(&w.scales, w.scales_offset, EXPERTS * n * k / 32)
        && fits(&w.biases, w.biases_offset, EXPERTS * n * k / 32)
}

#[derive(Clone, Copy)]
pub(super) struct Segments<'a> {
    plan: Plan,
    pso: &'a Pipelines,
}

impl MetalExecutor {
    pub(super) fn moe_segments(
        &self,
        weights: &StackedMoeBuffers,
        rows: usize,
        top_k: usize,
        fast: bool,
    ) -> Option<Segments<'_>> {
        if !fast
            || !crate::runtime_flags::qwen4_prefill_moe_seg()
            || verify_strict_active()
            || !moe_coop_fused_swiglu_enabled()
            || !flint_moe_coop_tiled_enabled()
        {
            return None;
        }
        // The row diagnostic captures the padded permutation and f32 down slots.
        #[cfg(all(test, feature = "devtools"))]
        if row_trace::active() {
            return None;
        }
        let gate = &weights.gate;
        let plan = Plan::new(rows, gate.experts, top_k, gate.in_dim, gate.out_dim)?;
        if !valid_weight(gate, INTER, HIDDEN)
            || !valid_weight(&weights.up, INTER, HIDDEN)
            || !valid_weight(&weights.down, HIDDEN, INTER)
        {
            return None;
        }
        let pso = self
            .moe_seg
            .get_or_init(|| match Pipelines::new(&self.device) {
                Ok(pso) => Some(pso),
                Err(error) => {
                    stderrln!(
                        "saragossa: Qwen4 MoE segments unavailable, using grouped MoE: {error}"
                    );
                    None
                }
            })
            .as_ref()?;
        Some(Segments { plan, pso })
    }
}

fn dispatch(encoder: &ComputeCommandEncoderRef, grid: MTLSize, threads: usize) {
    profile_dispatch();
    encoder.dispatch_thread_groups(grid, MTLSize::new(threads as u64, 1, 1));
    post_dispatch_barrier(encoder);
}

fn bind(encoder: &ComputeCommandEncoderRef, index: u64, w: &StackedAffineBuffers) {
    encoder.set_buffer(index, Some(&w.packed), w.packed_offset);
    encoder.set_buffer(index + 1, Some(&w.scales), w.scales_offset);
    encoder.set_buffer(index + 2, Some(&w.biases), w.biases_offset);
}

impl Segments<'_> {
    pub(super) fn descriptor_words(self) -> usize {
        self.plan.descriptor_words()
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "GPU prefix scan and paired route maps"
    )]
    pub(super) fn group(
        self,
        encoder: &ComputeCommandEncoderRef,
        indices: &BufferRef,
        counts: &BufferRef,
        cursor: &BufferRef,
        tiles: &BufferRef,
        map: &BufferRef,
        inverse: &BufferRef,
    ) -> Result<()> {
        let p = self.plan;
        encoder.set_compute_pipeline_state(&self.pso.offsets);
        encoder.set_buffer(0, Some(counts), 0);
        encoder.set_buffer(1, Some(cursor), 0);
        encoder.set_buffer(2, Some(tiles), 0);
        set_u32_bytes(
            encoder,
            3,
            &[p.gate.bm() as u32, p.down.bm() as u32],
            "segment heights",
        )?;
        trace_dispatch_path("moe_seg_offsets", EXPERTS, 1, 0);
        dispatch(encoder, MTLSize::new(1, 1, 1), EXPERTS);

        encoder.set_compute_pipeline_state(&self.pso.perm);
        encoder.set_buffer(0, Some(indices), 0);
        encoder.set_buffer(1, Some(cursor), 0);
        encoder.set_buffer(2, Some(map), 0);
        encoder.set_buffer(3, Some(inverse), 0);
        trace_dispatch_path("moe_seg_perm", p.slots, 1, 0);
        // Every supported route has exactly eight ranks. Dispatch exact threads.
        profile_dispatch();
        encoder.dispatch_threads(MTLSize::new(p.slots as u64, 1, 1), MTLSize::new(256, 1, 1));
        post_dispatch_barrier(encoder);
        Ok(())
    }

    pub(super) fn gate_up(
        self,
        encoder: &ComputeCommandEncoderRef,
        weights: &StackedMoeBuffers,
        input: &BufferRef,
        tiles: &BufferRef,
        map: &BufferRef,
        hidden: &BufferRef,
    ) {
        let tile = self.plan.gate;
        let (pso, name) = match tile {
            Tile::Db64 => (&self.pso.gate64, "moe_seg_gate_db64"),
            Tile::Db64X => (&self.pso.gate64_x, "moe_seg_gate_db64_x"),
            Tile::Db96X => (&self.pso.gate96, "moe_seg_gate_db96_x"),
            Tile::Seg128X | Tile::Seg96X => (&self.pso.gate128, "moe_seg_gate_128_x"),
        };
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(input), 0);
        bind(encoder, 1, &weights.gate);
        bind(encoder, 4, &weights.up);
        encoder.set_buffer(7, Some(hidden), 0);
        encoder.set_buffer(8, Some(tiles), 0);
        encoder.set_buffer(9, Some(map), 0);
        trace_dispatch_path(name, self.plan.slots, 2 * INTER, HIDDEN);
        dispatch(
            encoder,
            tile.grid(self.plan.slots, 2 * INTER),
            tile.bm() * 2,
        );
    }

    pub(super) fn down(
        self,
        encoder: &ComputeCommandEncoderRef,
        weight: &StackedAffineBuffers,
        hidden: &BufferRef,
        tiles: &BufferRef,
        sorted: &BufferRef,
    ) {
        let tile = self.plan.down;
        let (pso, name) = if tile == Tile::Db64 {
            (&self.pso.down64, "moe_seg_down_db64")
        } else {
            (&self.pso.down96, "moe_seg_down_96_x")
        };
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(hidden), 0);
        bind(encoder, 1, weight);
        // The usual f32 down lease has ample space for sorted bf16 rows.
        encoder.set_buffer(4, Some(sorted), 0);
        encoder.set_buffer(5, Some(tiles), 0);
        trace_dispatch_path(name, self.plan.slots, HIDDEN, INTER);
        dispatch(encoder, tile.grid(self.plan.slots, HIDDEN), tile.bm() * 2);
    }

    pub(super) fn combine(
        self,
        encoder: &ComputeCommandEncoderRef,
        sorted: &BufferRef,
        inverse: &BufferRef,
        scores: &BufferRef,
        output: &BufferRef,
    ) {
        let rows = self.plan.slots / TOP_K;
        encoder.set_compute_pipeline_state(&self.pso.combine);
        encoder.set_buffer(0, Some(sorted), 0);
        encoder.set_buffer(1, Some(inverse), 0);
        encoder.set_buffer(2, Some(scores), 0);
        encoder.set_buffer(3, Some(output), 0);
        trace_dispatch_path("moe_seg_weighted_sum", rows, HIDDEN, TOP_K);
        dispatch(encoder, MTLSize::new(rows as u64, 1, 1), 256);
        #[cfg(test)]
        CALLS.set(CALLS.get() + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_flags::{
        qwen4_prefill_moe_seg, with_qwen4_moe_seg, with_qwen4_prefill_fast,
    };

    #[test]
    fn moe_seg_cpu_policy_requires_fast_and_opt_in() {
        for fast in [false, true] {
            for seg in [false, true] {
                with_qwen4_prefill_fast(fast, || {
                    with_qwen4_moe_seg(seg, || assert_eq!(qwen4_prefill_moe_seg(), fast && seg));
                });
            }
        }
    }

    #[test]
    fn moe_seg_cpu_chunk_boundaries_and_grid() {
        use Tile::*;
        let plan = |rows| Plan::new(rows, 256, 8, 2048, 512);
        for rows in [0, 1, 1023, 262144, usize::MAX] {
            assert_eq!(plan(rows), None);
        }
        for other in [
            (512, 10, 2048, 512),
            (256, 8, 4096, 512),
            (256, 8, 2048, 768),
        ] {
            assert!(Plan::new(4096, other.0, other.1, other.2, other.3).is_none());
        }
        for (rows, gate, down) in [
            (1024, Db64, Db64),
            (1151, Db64, Db64),
            (1152, Db64X, Db64),
            (1535, Db64X, Db64),
            (1536, Db96X, Db64),
            (2048, Db96X, Db64),
            (3071, Db96X, Db64),
            (3072, Seg128X, Db64),
            (3839, Seg128X, Db64),
            (3840, Seg128X, Seg96X),
            (4095, Seg128X, Seg96X),
            (8192, Seg128X, Seg96X),
        ] {
            let p = plan(rows).expect("invariant: Qwen4 prefill shape");
            assert_eq!((p.gate, p.down), (gate, down), "rows={rows}");
            for (tile, cols) in [(gate, 16), (down, 32)] {
                let grid = tile.grid(p.slots, cols * 64);
                let mut hits = vec![0; tile.capacity(p.slots) * cols];
                for y in 0..grid.height as usize {
                    for x in 0..grid.width as usize {
                        let (t, col) = if tile == Db64 {
                            (y, x)
                        } else {
                            (y / cols * 32 + x, y % cols)
                        };
                        if t < tile.capacity(p.slots) {
                            hits[t * cols + col] += 1;
                        }
                    }
                }
                assert!(hits.iter().all(|&count| count == 1));
            }
        }
    }
}
