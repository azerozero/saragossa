//! Per-GEMM sink selection; all GPU readbacks are deferred until prefill ends.
use super::*;
use crate::runtime_flags::qwen4_int8::{sink_diag_enabled, sink_settings};
use std::cell::RefCell;
use std::collections::BTreeMap;

thread_local! {
    static POSITION: Cell<usize> = const { Cell::new(0) };
    static ALL_ORIGINAL: Cell<bool> = const { Cell::new(false) };
    static DIAGNOSTICS: RefCell<Option<Vec<Count>>> = const { RefCell::new(None) };
}

struct Count {
    kind: String,
    rows: usize,
    mask: Option<Buffer>,
    all: bool,
}

pub(crate) fn all_original() -> bool {
    ALL_ORIGINAL.with(Cell::get)
}

fn range_is_original(base: usize, rows: usize) -> Result<bool> {
    if !mode().sink() {
        return Ok(false);
    }
    let settings = sink_settings()?;
    Ok(base.checked_add(rows).is_some_and(|end| end <= settings.n0))
}

/// Reserve routed scratch only if a batched chunk can execute int8. A final
/// singleton uses decode replay, even when it lies beyond the positional sink.
pub(crate) fn needs_routed_scratch(base: usize, tokens: usize, chunk_rows: usize) -> Result<bool> {
    if !mode().moe() || chunk_rows <= 1 || tokens <= 1 {
        return Ok(false);
    }
    let batched_tokens = tokens - usize::from(tokens % chunk_rows == 1);
    Ok(!range_is_original(base, batched_tokens)?)
}

pub(crate) fn active() -> Result<bool> {
    if !PREFILL.with(|value| value.get().sink()) {
        return Ok(false);
    }
    let settings = sink_settings()?;
    Ok(!settings.disabled()
        && (settings.theta.is_finite() || POSITION.with(Cell::get) < settings.n0))
}

pub(crate) fn without_int8<R>(run: impl FnOnce() -> R) -> R {
    struct Restore(PrefillInt8);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFILL.with(|value| value.set(self.0));
        }
    }
    let _restore = Restore(PREFILL.with(|value| value.replace(PrefillInt8::Off)));
    run()
}

/// A fully positional chunk uses every flag-off dispatch choice, including
/// MoE routing, shared fusions and the optional cooperative prefill path.
pub(crate) fn with_chunk<R>(
    base: usize,
    rows: usize,
    run: impl FnOnce() -> Result<R>,
) -> Result<R> {
    let all = range_is_original(base, rows)?;
    struct Restore(usize, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            POSITION.with(|value| value.set(self.0));
            ALL_ORIGINAL.with(|value| value.set(self.1));
        }
    }
    let _restore = Restore(
        POSITION.with(|value| value.replace(base)),
        ALL_ORIGINAL.with(|value| value.replace(all)),
    );
    with_prefill(|| if all { without_int8(run) } else { run() })
}

pub(crate) fn with_diagnostics<R>(
    base: usize,
    tokens: usize,
    run: impl FnOnce() -> Result<R>,
) -> Result<R> {
    if !mode().sink() || !sink_diag_enabled() {
        return run();
    }
    struct Restore(Option<Vec<Count>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DIAGNOSTICS.with(|value| *value.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(DIAGNOSTICS.with(|value| value.replace(Some(Vec::new()))));
    let result = run()?;
    let counts = DIAGNOSTICS.with(|value| value.take()).unwrap_or_default();
    let mut totals = BTreeMap::<String, (usize, usize)>::new();
    for count in counts {
        let sinks = match count.mask {
            Some(mask) => read_shared::<u32>(&mask, 0, count.rows)?
                .into_iter()
                .filter(|&v| v != 0)
                .count(),
            None => {
                if count.all {
                    count.rows
                } else {
                    0
                }
            }
        };
        let entry = totals.entry(count.kind).or_default();
        entry.0 += sinks;
        entry.1 += count.rows;
    }
    for (kind, (sinks, total)) in totals {
        eprintln!("QWEN4_INT8_SINK,{kind},base={base},tokens={tokens},sink_rows={sinks},total_rows={total}");
    }
    Ok(result)
}

fn record(kind: &str, rows: usize, mask: Option<&BufferRef>, all: bool) {
    DIAGNOSTICS.with(|state| {
        if let Some(counts) = state.borrow_mut().as_mut() {
            counts.push(Count {
                kind: kind.into(),
                rows,
                mask: mask.map(ToOwned::to_owned),
                all,
            });
        }
    });
}

pub(crate) fn record_routed(rows: usize, mask: Option<&BufferRef>, all: bool) {
    // Count tokens for each routed GEMM kind, rather than padded expert slots.
    for kind in [
        "mlp.switch_mlp.gate_proj",
        "mlp.switch_mlp.up_proj",
        "mlp.switch_mlp.down_proj",
    ] {
        record(kind, rows, mask, all);
    }
}

impl MetalExecutor {
    pub(crate) fn register_qwen4_sink_dense(
        &self,
        kind: &str,
        aliases: &[(&MetalLinearWeightBuffers, usize)],
    ) -> Result<()> {
        let mut cache = self
            .na_int8_weights
            .lock()
            .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?;
        for &(weight, _) in aliases {
            cache.sink_names.insert(linear_key(weight)?.0, kind.into());
        }
        Ok(())
    }

    pub(super) fn record_qwen4_sink_dense(
        &self,
        weight: &MetalLinearWeightBuffers,
        rows: usize,
        mask: Option<&BufferRef>,
    ) -> Result<()> {
        self.record_sink_dense(weight, rows, mask, false)
    }

    pub(crate) fn record_qwen4_sink_original_dense(
        &self,
        weight: &MetalLinearWeightBuffers,
        rows: usize,
    ) -> Result<()> {
        self.record_sink_dense(weight, rows, None, true)
    }

    fn record_sink_dense(
        &self,
        weight: &MetalLinearWeightBuffers,
        rows: usize,
        mask: Option<&BufferRef>,
        all: bool,
    ) -> Result<()> {
        if !DIAGNOSTICS.with(|state| state.borrow().is_some()) {
            return Ok(());
        }
        if !matches!(
            weight,
            MetalLinearWeightBuffers::Dense { .. }
                | MetalLinearWeightBuffers::AffineQuantized { .. }
        ) {
            return Ok(());
        }
        let cache = self
            .na_int8_weights
            .lock()
            .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?;
        if let Some(kind) = cache.sink_names.get(&linear_key(weight)?.0) {
            record(kind, rows, mask, all);
        }
        Ok(())
    }

    pub(crate) fn qwen4_sink_mask(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        rows: usize,
        k: usize,
        label: &'static str,
    ) -> Result<Option<Buffer>> {
        if !active()? {
            return Ok(None);
        }
        let settings = sink_settings()?;
        let first = settings
            .n0
            .saturating_sub(POSITION.with(Cell::get))
            .min(rows);
        self.encode_qwen4_sink_mask(encoder, input, rows, k, first, settings.theta, label)
            .map(Some)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Sink GPU input, dimensions, selection settings and allocation label"
    )]
    fn encode_qwen4_sink_mask(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        rows: usize,
        k: usize,
        first: usize,
        theta: f32,
        label: &'static str,
    ) -> Result<Buffer> {
        if rows == 0 || k == 0 || first > rows || theta.is_nan() || theta <= 0.0 {
            return Err(InferError::Dimension(
                "invalid sink mask dimensions or threshold".into(),
            ));
        }
        let cells = checked_len(rows, k, "sink input")?;
        if input.length() < checked_len(cells, 4, "sink input bytes")? as u64 {
            return Err(InferError::Dimension("short sink input".into()));
        }
        // Fresh allocation: diagnostics and wiring retain each occurrence until
        // GPU completion. Reusing the scratch label would alias different GEMMs.
        let mask = self.uncached_u32_buffer(rows, label)?;
        let pipeline = self.na_int8_pipeline("na_int8_sink_mask")?;
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(&mask), 0);
        set_u32_bytes(
            encoder,
            2,
            &[
                checked_u32(rows, "sink rows")?,
                checked_u32(k, "sink K")?,
                checked_u32(first, "sink first rows")?,
                theta.to_bits(),
            ],
            "sink dimensions",
        )?;
        memory_barrier_buffers(encoder);
        profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(256, 1, 1));
        memory_barrier_buffers(encoder);
        Ok(mask)
    }

    pub(crate) fn encode_qwen4_sink_select(
        &self,
        encoder: &ComputeCommandEncoderRef,
        mask: &BufferRef,
        original: &BufferRef,
        output: &BufferRef,
        rows: usize,
        n: usize,
    ) -> Result<()> {
        let cells = checked_len(rows, n, "sink select cells")?;
        let bytes = checked_len(cells, 4, "sink select bytes")? as u64;
        if rows == 0
            || n == 0
            || mask.length() < checked_len(rows, 4, "sink mask bytes")? as u64
            || original.length() < bytes
            || output.length() < bytes
        {
            return Err(InferError::Dimension(
                "invalid sink select buffer range".into(),
            ));
        }
        let pipeline = self.na_int8_pipeline("na_int8_sink_select")?;
        encoder.set_compute_pipeline_state(&pipeline);
        for (slot, buffer) in [mask, original, output].into_iter().enumerate() {
            encoder.set_buffer(slot as u64, Some(buffer), 0);
        }
        set_u32_bytes(
            encoder,
            3,
            &[
                checked_u32(rows, "sink select rows")?,
                checked_u32(n, "sink select N")?,
            ],
            "sink select dimensions",
        )?;
        memory_barrier_buffers(encoder);
        profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(256, 1, 1));
        memory_barrier_buffers(encoder);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
