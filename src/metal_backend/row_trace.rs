//! Test-only row prefill snapshots. The executor reuses its private scratch
//! across layers. Copy raw words on the same encoder, then read after commit.

use super::moe_shared::MoeSharedRowsScratch;
use super::*;
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Keep the precise f32 bits (including signed zero) across child processes.
pub(crate) type Layer = BTreeMap<String, Vec<u32>>;

pub(crate) enum Capture<'a> {
    Free,
    Forced(&'a [Layer]),
    FreeWithSwiGlu,
}

#[derive(Default)]
struct Trace {
    layers: Vec<BTreeMap<&'static str, Buffer>>,
    routes: Vec<[Vec<u32>; 2]>,
    uploads: Vec<Buffer>,
    capture_swiglu: bool,
    slots: usize,
    swiglu: Option<ComputePipelineState>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    // Also count uninstrumented calls so a missing MPP pipeline cannot silently
    // turn the FAST reproducer into another run of the gather control.
    static GROUPED: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn grouped_calls() -> usize {
    GROUPED.get()
}

pub(crate) fn capture<T>(
    mode: Capture<'_>,
    run: impl FnOnce() -> Result<T>,
) -> Result<(T, Vec<Layer>)> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRACE.take();
        }
    }
    assert!(!active());
    let _reset = Reset;
    let forced = match mode {
        Capture::Forced(layers) => layers,
        _ => &[][..],
    };
    TRACE.set(Some(Trace {
        capture_swiglu: matches!(mode, Capture::FreeWithSwiGlu),
        routes: forced
            .iter()
            .map(|l| [l["ids"].clone(), l["scores"].clone()])
            .collect(),
        ..Trace::default()
    }));
    let output = run()?;
    let trace = TRACE.take().expect("invariant: active row trace");
    let mut layers = Vec::new();
    for buffers in trace.layers {
        let mut layer = Layer::new();
        for (name, buffer) in buffers {
            layer.insert(
                name.into(),
                read_u32_buffer(&buffer, buffer.length() as usize / 4)?,
            );
        }
        layers.push(layer);
    }
    Ok((output, layers))
}

pub(crate) fn active() -> bool {
    TRACE.with_borrow(Option::is_some)
}

pub(crate) fn begin_layer(index: usize) -> bool {
    TRACE.with_borrow_mut(|trace| {
        let Some(trace) = trace else { return false };
        assert_eq!(trace.layers.len(), index, "expected one prefill chunk");
        trace.layers.push(BTreeMap::new());
        true
    })
}

pub(crate) fn save(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    tensors: &[(&'static str, &BufferRef, usize)],
) -> Result<()> {
    TRACE.with_borrow_mut(|trace| {
        let Some(trace) = trace else { return Ok(()) };
        let layer = trace
            .layers
            .last_mut()
            .expect("invariant: capturing a layer");
        post_dispatch_barrier(encoder);
        for &(name, source, words) in tensors {
            assert!(words * 4 <= source.length() as usize, "{name}");
            let copy = executor.uncached_u32_buffer(words, name)?;
            // Integer copies also preserve small IDs and u32::MAX padding.
            executor.encode_copy_u16(encoder, source, &copy, words * 2)?;
            assert!(layer.insert(name, copy).is_none(), "duplicate {name}");
        }
        post_dispatch_barrier(encoder);
        Ok(())
    })
}

pub(super) fn experts(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    scratch: &MoeSharedRowsScratch,
    (rows, experts, k, hidden): (usize, usize, usize, usize),
) -> Result<()> {
    save(
        executor,
        encoder,
        &[
            ("logits", &scratch.router, rows * experts),
            ("ids", &scratch.indices, rows * k),
            ("scores", &scratch.scores, rows * k),
            ("down", &scratch.down, rows * k * hidden),
            ("shared_down", &scratch.shared_down, rows * hidden),
            ("shared_gate", &scratch.shared_gate, rows),
        ],
    )
}

/// Instrument only the free-routing grouped dispatch. Its fused epilogue
/// writes one float4 per live (slot, hidden coordinate) alongside the BF16
/// input to down. The forced and restored runs keep the ordinary pipeline.
pub(super) fn trace_swiglu(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    kernel: &str,
    inter: usize,
) -> Result<()> {
    TRACE.with_borrow_mut(|trace| {
        let Some(trace) = trace.as_mut().filter(|t| t.capture_swiglu) else {
            return Ok(());
        };
        assert_eq!(kernel, "gemm_nax_coop_qb_grouped_gate_up_swiglu_u4");
        if trace.swiglu.is_none() {
            let source = format!(
                "#define SARAGOSSA_TEST_SWIGLU 1\n{}{NA_GEMM_SRC}",
                flags::nax_source_prelude()
            );
            let device = executor.device();
            let lib = pipelines::compile_library(device, &source, true, "grouped SwiGLU trace")?;
            trace.swiglu = Some(pipelines::pipeline(&lib, device, kernel)?);
        }
        let pso = trace.swiglu.as_ref().expect("invariant: compiled trace");
        let layer = trace
            .layers
            .last_mut()
            .expect("invariant: capturing a layer");
        // Poison unwritten lanes so an incomplete scatter cannot pass as zero.
        let output =
            executor.buffer_from_slice(&vec![f32::NAN; trace.slots * inter * 4], "swiglu")?;
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(11, Some(&output), 0);
        assert!(layer.insert("swiglu", output).is_none());
        Ok(())
    })
}

/// Replace both outputs of top-k before the histogram sees any slots. Keep
/// the actual logits for diagnosis and read back the consumed routes at combine.
pub(super) fn before_grouping(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    scratch: &MoeSharedRowsScratch,
    slots: usize,
    experts: usize,
) -> Result<()> {
    GROUPED.set(GROUPED.get() + 1);
    TRACE.with_borrow_mut(|trace| {
        let Some(trace) = trace else { return Ok(()) };
        trace.slots = slots;
        if trace.routes.is_empty() {
            return Ok(());
        }
        let [ids, scores] = &trace.routes[trace.layers.len() - 1];
        assert!(ids.iter().all(|&id| (id as usize) < experts));
        assert!(scores.iter().all(|&bits| f32::from_bits(bits).is_finite()));
        post_dispatch_barrier(encoder);
        for (values, target) in [(ids, &scratch.indices), (scores, &scratch.scores)] {
            assert_eq!(values.len(), slots);
            let upload = executor.buffer_from_slice(values, "forced row routing")?;
            executor.encode_copy_u16(encoder, &upload, target, 2 * slots)?;
            trace.uploads.push(upload);
        }
        post_dispatch_barrier(encoder);
        Ok(())
    })
}
