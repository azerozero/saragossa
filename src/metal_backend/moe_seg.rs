//! Compact, expert-sorted Qwen4 FAST prefill. Both projections share the
//! unpadded rows, so each can choose its own tile height without a repack.

use super::*;
use crate::runtime_flags::{qwen4_moe_seg_variant, MoeSegVariant};

pub(super) fn source(na: &str) -> String {
    // Specialize only the requested schedule. A bad experimental entry point
    // must not prevent use of the control or the other schedules.
    let define = match qwen4_moe_seg_variant() {
        MoeSegVariant::Base => "SEG_BASE",
        MoeSegVariant::Single => "SEG_SINGLE",
        MoeSegVariant::Bm32 => "SEG_BM32",
        MoeSegVariant::Staged => "SEG_STAGED",
    };
    format!(
        "{na}\n#define {define} 1\n{}",
        include_str!("moe_seg.metal")
    )
}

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
    Plain32,
    X32,
    Plain64,
    X64,
    X96,
    X128,
}

impl Tile {
    fn bm(self) -> usize {
        match self {
            Self::Plain32 | Self::X32 => 32,
            Self::Plain64 | Self::X64 => 64,
            Self::X96 => 96,
            Self::X128 => 128,
        }
    }

    fn threads(self) -> usize {
        // Four simdgroups at BM32 each own 16 rows. Larger tiles use 32.
        (self.bm() * 2).max(128)
    }

    fn plain(self) -> bool {
        matches!(self, Self::Plain32 | Self::Plain64)
    }

    fn capacity(self, slots: usize) -> usize {
        slots.div_ceil(self.bm()) + EXPERTS
    }

    fn grid(self, slots: usize, columns: usize) -> MTLSize {
        let tiles = self.capacity(slots);
        let cols = columns / 64;
        if self.plain() {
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
    gate_columns: usize,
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
            0..36 => Tile::Plain64,
            36..48 => Tile::X64,
            48..96 => Tile::X96,
            _ => Tile::X128,
        };
        let down = if mean < 120 { Tile::Plain64 } else { Tile::X96 };
        Some(Self {
            slots,
            gate,
            down,
            gate_columns: 2 * INTER,
        })
    }

    fn schedule(mut self, variant: MoeSegVariant) -> Self {
        if matches!(variant, MoeSegVariant::Bm32 | MoeSegVariant::Staged) {
            let narrow = |tile: Tile| {
                if tile.plain() {
                    Tile::Plain32
                } else {
                    Tile::X32
                }
            };
            self.gate = narrow(self.gate);
            self.down = narrow(self.down);
        }
        // Staging computes 64 gate and 64 up columns in the same group.
        if variant == MoeSegVariant::Staged {
            self.gate_columns = INTER;
        }
        self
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
    gate_plain: ComputePipelineState,
    gate_x: ComputePipelineState,
    gate128: Option<ComputePipelineState>,
    down_plain: ComputePipelineState,
    down_x: ComputePipelineState,
    combine: ComputePipelineState,
    combine_shared: Option<ComputePipelineState>,
}

impl Pipelines {
    fn new(device: &Device, lib: &metal::Library) -> Result<Self> {
        let load = |name: &str, threads| {
            let pipeline = pipelines::pipeline(lib, device, name)?;
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < threads
            {
                return Err(InferError::Metal(format!(
                    "unsupported threadgroup for {name}"
                )));
            }
            Ok(pipeline)
        };
        let variant = qwen4_moe_seg_variant();
        let (gate_threads, down_threads) = match variant {
            MoeSegVariant::Base => (192, 192),
            MoeSegVariant::Single => (256, 192),
            MoeSegVariant::Bm32 | MoeSegVariant::Staged => (128, 128),
        };
        Ok(Self {
            offsets: load("moe_seg_offsets", 256)?,
            perm: load("moe_seg_perm", 256)?,
            gate_plain: load("moe_seg_gate_plain", 128)?,
            gate_x: load("moe_seg_gate_x", gate_threads)?,
            gate128: (variant == MoeSegVariant::Base)
                .then(|| load("moe_seg_gate_128_x", 256))
                .transpose()?,
            down_plain: load("moe_seg_down_plain", 128)?,
            down_x: load("moe_seg_down_x", down_threads)?,
            combine: load("moe_seg_weighted_sum", 256)?,
            combine_shared: (variant == MoeSegVariant::Bm32)
                .then(|| load("moe_seg_weighted_sum_shared", 256))
                .transpose()?,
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

fn eligible(fast: bool, has_residual: bool, skip_gemm: bool) -> bool {
    fast && !has_residual && !skip_gemm && crate::runtime_flags::qwen4_prefill_moe_seg()
}

impl MetalExecutor {
    pub(crate) fn note_moe_seg_declined(rows: usize, reason: impl std::fmt::Display) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        if rows >= 1024 && crate::runtime_flags::qwen4_moe_seg_override() == Some(true) {
            WARNED.call_once(|| {
                stderrln!("saragossa: Qwen4 MoE segments declined for {rows} rows, {reason}");
            });
        }
    }

    pub(super) fn moe_segments(
        &self,
        weights: &StackedMoeBuffers,
        rows: usize,
        top_k: usize,
        fast: bool,
        residual: Option<&BufferRef>,
    ) -> Option<Segments<'_>> {
        if !eligible(
            fast,
            residual.is_some(),
            crate::runtime_flags::moe_coop_skip_gemm(),
        ) || verify_strict_active()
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
        let library = self.na_library.as_ref()?;
        let pso = self
            .moe_seg
            .get_or_init(|| match Pipelines::new(&self.device, library) {
                Ok(pso) => Some(pso),
                Err(error) => {
                    crate::chrome_trace::declined("SARAGOSSA_QWEN4_PREFILL_MOE_SEG");
                    Self::note_moe_seg_declined(rows, error);
                    None
                }
            })
            .as_ref()?;
        Some(Segments {
            plan: plan.schedule(qwen4_moe_seg_variant()),
            pso,
        })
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
        let (pso, name) = if tile.plain() {
            (&self.pso.gate_plain, "moe_seg_gate_plain")
        } else if let (Tile::X128, Some(wide)) = (tile, &self.pso.gate128) {
            (wide, "moe_seg_gate_128_x")
        } else {
            (&self.pso.gate_x, "moe_seg_gate_x")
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
            tile.grid(self.plan.slots, self.plan.gate_columns),
            tile.threads(),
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
        let (pso, name) = if tile.plain() {
            (&self.pso.down_plain, "moe_seg_down_plain")
        } else {
            (&self.pso.down_x, "moe_seg_down_x")
        };
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(hidden), 0);
        bind(encoder, 1, weight);
        // The usual f32 down lease has ample space for sorted bf16 rows.
        encoder.set_buffer(4, Some(sorted), 0);
        encoder.set_buffer(5, Some(tiles), 0);
        trace_dispatch_path(name, self.plan.slots, HIDDEN, INTER);
        dispatch(encoder, tile.grid(self.plan.slots, HIDDEN), tile.threads());
    }

    /// Return whether this dispatch also added the shared expert. The
    /// skip-shared diagnostic must never read the unwritten down buffer.
    #[must_use]
    pub(super) fn combine(
        self,
        encoder: &ComputeCommandEncoderRef,
        sorted: &BufferRef,
        inverse: &BufferRef,
        scores: &BufferRef,
        output: &BufferRef,
        shared: Option<(&BufferRef, &BufferRef)>,
    ) -> bool {
        let rows = self.plan.slots / TOP_K;
        let fused = self.pso.combine_shared.as_ref().zip(shared);
        let name = if let Some((pipeline, (down, gate))) = fused {
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(4, Some(down), 0);
            encoder.set_buffer(5, Some(gate), 0);
            "moe_seg_weighted_sum_shared"
        } else {
            encoder.set_compute_pipeline_state(&self.pso.combine);
            "moe_seg_weighted_sum"
        };
        encoder.set_buffer(0, Some(sorted), 0);
        encoder.set_buffer(1, Some(inverse), 0);
        encoder.set_buffer(2, Some(scores), 0);
        encoder.set_buffer(3, Some(output), 0);
        trace_dispatch_path(name, rows, HIDDEN, TOP_K);
        dispatch(encoder, MTLSize::new(rows as u64, 1, 1), 256);
        #[cfg(test)]
        CALLS.set(CALLS.get() + 1);
        fused.is_some()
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
                    with_qwen4_moe_seg(seg, || {
                        assert_eq!(qwen4_prefill_moe_seg(), fast && seg);
                        assert_eq!(eligible(true, false, false), fast && seg);
                        assert!(!eligible(false, false, false));
                        assert!(!eligible(true, true, false));
                        assert!(!eligible(true, false, true));
                    });
                });
            }
        }
    }

    #[test]
    fn moe_seg_cpu_compact_tail_uses_only_live_descriptors() {
        // One hot expert, one singleton, empty experts and ragged tiles.
        // The inverse map and hidden lease need exactly rows * TOP_K slots.
        for rows in [8192, 1153] {
            let mut counts = [0usize; EXPERTS];
            counts[0] = rows;
            counts[255] = 1;
            for slot in 1..rows * (TOP_K - 1) {
                counts[1 + slot % 247] += 1;
            }
            let base = Plan::new(rows, EXPERTS, TOP_K, HIDDEN, INTER)
                .expect("invariant: Qwen4 prefill shape");
            for variant in [
                MoeSegVariant::Base,
                MoeSegVariant::Single,
                MoeSegVariant::Bm32,
                MoeSegVariant::Staged,
            ] {
                let plan = base.schedule(variant);
                let mut words = 4;
                for tile in [plan.gate, plan.down] {
                    let mut live = 0;
                    let mut descriptors = 0;
                    for count in counts {
                        for start in (0..count).step_by(tile.bm()) {
                            let len = tile.bm().min(count - start);
                            assert!((1..=tile.bm()).contains(&len));
                            live += len;
                            descriptors += 1;
                        }
                    }
                    assert_eq!(live, plan.slots);
                    assert!(descriptors <= tile.capacity(plan.slots));
                    words += descriptors * 4;
                }
                assert!(words <= plan.descriptor_words());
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
            (1024, Plain64, Plain64),
            (1151, Plain64, Plain64),
            (1152, X64, Plain64),
            (1535, X64, Plain64),
            (1536, X96, Plain64),
            (2048, X96, Plain64),
            (3071, X96, Plain64),
            (3072, X128, Plain64),
            (3839, X128, Plain64),
            (3840, X128, X96),
            (4095, X128, X96),
            (8192, X128, X96),
        ] {
            let p = plan(rows).expect("invariant: Qwen4 prefill shape");
            assert_eq!((p.gate, p.down), (gate, down), "rows={rows}");
            for variant in [
                MoeSegVariant::Base,
                MoeSegVariant::Single,
                MoeSegVariant::Bm32,
                MoeSegVariant::Staged,
            ] {
                let actual = p.schedule(variant);
                let small = matches!(variant, MoeSegVariant::Bm32 | MoeSegVariant::Staged);
                let gate_cols = if variant == MoeSegVariant::Staged {
                    8
                } else {
                    16
                };
                assert_eq!(actual.gate_columns / 64, gate_cols);
                assert_eq!(actual.gate.bm(), if small { 32 } else { gate.bm() });
                assert_eq!(actual.down.bm(), if small { 32 } else { down.bm() });
                assert_eq!(actual.gate.plain(), gate.plain());
                assert_eq!(actual.down.plain(), down.plain());
                assert_eq!(
                    actual.descriptor_words(),
                    4 * (1 + actual.gate.capacity(p.slots) + actual.down.capacity(p.slots))
                );
                for (tile, cols) in [(actual.gate, gate_cols), (actual.down, 32)] {
                    let grid = tile.grid(actual.slots, cols * 64);
                    let fm = if small { 1 } else { 2 };
                    assert_eq!(tile.threads() / 64 * fm * 16, tile.bm());
                    assert!(matches!(tile.threads(), 128 | 192 | 256));
                    let mut hits = vec![0; tile.capacity(p.slots) * cols];
                    for y in 0..grid.height as usize {
                        for x in 0..grid.width as usize {
                            let (t, col) = if tile.plain() {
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
}
