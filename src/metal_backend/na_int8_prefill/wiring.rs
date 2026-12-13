//! Test-only snapshots of real prefill dispatches, before scratch is reused.
//! The thread-local scope is disabled by default and owns at most 64 rows per
//! call. No production weight, activation, routing or dispatch is substituted.
use super::*;
use std::cell::RefCell;

#[derive(Clone, Debug)]
pub(crate) struct Segment {
    pub name: String,
    /// First output column of this tensor in the dispatched alias.
    pub column: usize,
    /// First output channel in the original checkpoint tensor.
    pub tensor_row: usize,
    pub columns: usize,
    /// First output channel of the tensor in the concatenated int8 allocation.
    pub concat_row: usize,
}

#[derive(Clone)]
struct Alias {
    row: usize,
    segments: Vec<Segment>,
}

pub(crate) struct Call {
    pub segments: Vec<Segment>,
    pub alias_row: usize,
    pub k: usize,
    pub n: usize,
    pub rows: Vec<usize>,
    pub sink_excluded: usize,
    pub experts: Option<Vec<usize>>,
    /// Interleaved [input K, output N], one record per sampled row.
    pub values: Vec<f32>,
}

struct Pending {
    segments: Vec<Segment>,
    alias_row: usize,
    k: usize,
    n: usize,
    total: usize,
    samples: usize,
    sink: Option<Buffer>,
    top_k: usize,
    routed: bool,
    values: Buffer,
    routes: Buffer,
}

#[derive(Default)]
struct Capture {
    dense: HashMap<DenseKey, Alias>,
    moe: HashMap<Key, String>,
    pipeline: Option<ComputePipelineState>,
    pending: Vec<Pending>,
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

/// The closure must finish its GPU work before returning successfully. The
/// prefill entry point already waits and checks the command-buffer status.
pub(crate) fn capture(run: impl FnOnce() -> Result<()>) -> Result<Vec<Call>> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            CAPTURE.with(|state| *state.borrow_mut() = None);
        }
    }
    CAPTURE.with(|state| {
        let mut state = state.borrow_mut();
        if state.is_some() {
            return Err(InferError::Config("nested int8 wiring capture".into()));
        }
        *state = Some(Capture::default());
        Ok(())
    })?;
    let _reset = Reset;
    run()?;
    let state = CAPTURE
        .with(|state| state.borrow_mut().take())
        .ok_or_else(|| InferError::Config("int8 wiring capture disappeared".into()))?;
    state.pending.into_iter().map(Pending::read).collect()
}

impl Pending {
    fn read(self) -> Result<Call> {
        let routes = read_shared::<u32>(&self.routes, 0, self.samples * 4)?;
        let sink = self
            .sink
            .as_ref()
            .map(|mask| read_shared::<u32>(mask, 0, self.total / self.top_k))
            .transpose()?;
        let eligible: Vec<_> = (0..self.total)
            .filter(|&row| sink.as_ref().is_none_or(|mask| mask[row / self.top_k] == 0))
            .collect();
        let samples = self.samples.min(eligible.len());
        let mut rows = Vec::with_capacity(samples);
        let mut experts = self.routed.then(|| Vec::with_capacity(self.samples));
        for (i, route) in routes.chunks_exact(4).enumerate() {
            if i >= samples {
                if route != [u32::MAX; 4] {
                    return Err(InferError::Metal(
                        "int8 wiring: invalid excluded sink sample".into(),
                    ));
                }
                continue;
            }
            let expected = eligible[sample_row(i, samples, eligible.len())];
            if route[0] as usize != expected
                || (self.routed && (route[1] == u32::MAX || route[2] != route[3]))
            {
                return Err(InferError::Metal(format!(
                    "int8 wiring {:?}: slot {expected} missing, duplicated or misrouted: {route:?}",
                    self.segments
                )));
            }
            rows.push(expected);
            if let Some(experts) = &mut experts {
                experts.push(route[2] as usize);
            }
        }
        Ok(Call {
            segments: self.segments,
            alias_row: self.alias_row,
            k: self.k,
            n: self.n,
            rows,
            sink_excluded: self.total - eligible.len(),
            experts,
            values: read_shared::<f32>(&self.values, 0, samples * (self.k + self.n))?,
        })
    }
}

fn sample_row(i: usize, samples: usize, total: usize) -> usize {
    if samples == 1 {
        0
    } else {
        i * (total - 1) / (samples - 1)
    }
}

/// Called at the loader's copy/alias creation site, using the same key as the
/// production cache and the original checkpoint names, before dispatch exists.
pub(crate) fn register_dense(
    sources: &[(&str, usize)],
    aliases: &[(&MetalLinearWeightBuffers, usize)],
) -> Result<()> {
    CAPTURE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        for &(target, row) in aliases {
            let (id, _, n, _) = linear_key(target)?;
            let mut start = 0_usize;
            let mut segments = Vec::new();
            for &(name, count) in sources {
                let begin = start.max(row);
                let end = (start + count).min(row + n);
                if begin < end {
                    segments.push(Segment {
                        name: name.into(),
                        column: begin - row,
                        tensor_row: begin - start,
                        columns: end - begin,
                        concat_row: start,
                    });
                }
                start += count;
            }
            if segments.iter().map(|s| s.columns).sum::<usize>() != n {
                return Err(InferError::Dimension(format!(
                    "int8 wiring alias at {row} does not cover {n} columns"
                )));
            }
            state.dense.insert(id, Alias { row, segments });
        }
        Ok(())
    })
}

pub(crate) fn register_moe(prefix: &str, weights: &MetalMoeSharedWeights) -> Result<()> {
    CAPTURE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        for (name, w) in [
            ("gate_proj", &weights.stacked.gate),
            ("up_proj", &weights.stacked.up),
            ("down_proj", &weights.stacked.down),
        ] {
            state.moe.insert(
                key(&w.packed, w.packed_offset),
                format!("{prefix}mlp.switch_mlp.{name}"),
            );
        }
        Ok(())
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Dense capture with optional sink mask"
)]
pub(super) fn dense(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    input: &BufferRef,
    output: &BufferRef,
    weight: &MetalLinearWeightBuffers,
    rows: usize,
    view: (usize, usize, usize),
    sink: Option<&BufferRef>,
) -> Result<()> {
    CAPTURE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        let (id, _, n, k) = linear_key(weight)?;
        let alias = state.dense.get(&id).cloned().ok_or_else(|| {
            InferError::Config(format!("unnamed int8 dense dispatch: key={id:?}"))
        })?;
        if (alias.row, n, k) != view {
            return Err(InferError::Dimension(format!(
                "int8 wiring {:?}: cache row/shape ({},{},{}) != alias ({},{n},{k})",
                alias.segments, view.0, view.1, view.2, alias.row
            )));
        }
        state.snapshot(
            executor, encoder, input, output, alias, rows, k, n, None, sink,
        )
    })
}

pub(super) struct Routing<'a> {
    pub indices: &'a BufferRef,
    pub sink: Option<&'a BufferRef>,
    pub perm: &'a BufferRef,
    pub tile_expert: &'a BufferRef,
    pub total: usize,
    pub padded: usize,
    pub top_k: usize,
    pub scatter: bool,
}

pub(super) fn routed(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    input: &BufferRef,
    output: &BufferRef,
    weight: &StackedAffineBuffers,
    routing: Routing<'_>,
) -> Result<()> {
    CAPTURE.with(|state| {
        let mut state = state.borrow_mut();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        let name = state
            .moe
            .get(&key(&weight.packed, weight.packed_offset))
            .cloned()
            .ok_or_else(|| InferError::Config("unnamed int8 routed dispatch".into()))?;
        let alias = Alias {
            row: 0,
            segments: vec![Segment {
                name,
                column: 0,
                tensor_row: 0,
                columns: weight.out_dim,
                concat_row: 0,
            }],
        };
        let sink = routing.sink;
        state.snapshot(
            executor,
            encoder,
            input,
            output,
            alias,
            routing.total,
            weight.in_dim,
            weight.out_dim,
            Some(routing),
            sink,
        )
    })
}

impl Capture {
    #[expect(
        clippy::too_many_arguments,
        reason = "Capture dimensions and optional GPU routing"
    )]
    fn snapshot(
        &mut self,
        executor: &MetalExecutor,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        output: &BufferRef,
        alias: Alias,
        total: usize,
        k: usize,
        n: usize,
        routing: Option<Routing<'_>>,
        sink: Option<&BufferRef>,
    ) -> Result<()> {
        if total == 0 || k == 0 || n == 0 {
            return Err(InferError::Dimension("empty int8 wiring dispatch".into()));
        }
        let samples = total.min(64);
        let width = k
            .checked_add(n)
            .ok_or_else(|| InferError::Dimension("int8 wiring width overflow".into()))?;
        let bytes = checked_len(
            checked_len(samples, width, "wiring cells")?,
            4,
            "wiring bytes",
        )?;
        let values = checked_buffer(
            &executor.device,
            bytes as u64,
            MTLResourceOptions::StorageModeShared,
        )?;
        let routes = checked_buffer(
            &executor.device,
            (samples * 16) as u64,
            MTLResourceOptions::StorageModeShared,
        )?;
        if self.pipeline.is_none() {
            let library = pipelines::compile_library(
                &executor.device,
                include_str!("wiring.metal"),
                false,
                "int8_wiring",
            )?;
            self.pipeline = Some(pipelines::pipeline(
                &library,
                &executor.device,
                "int8_wiring_snapshot",
            )?);
        }
        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| InferError::Metal("int8 wiring pipeline missing".into()))?;
        let (indices, perm, tiles, padded, top_k, kind) = match &routing {
            Some(r) => (
                r.indices,
                r.perm,
                r.tile_expert,
                r.padded,
                r.top_k,
                if r.scatter { 2 } else { 1 },
            ),
            None => (&*routes, &*routes, &*routes, total, 1, 0),
        };
        if top_k == 0 || !total.is_multiple_of(top_k) {
            return Err(InferError::Dimension("invalid int8 wiring top-k".into()));
        }
        let input_rows = if kind == 2 { padded } else { total / top_k };
        let output_rows = if kind == 1 { padded } else { total };
        for (buffer, rows, cols) in [(input, input_rows, k), (output, output_rows, n)] {
            let required = checked_len(
                checked_len(rows, cols, "wiring source")?,
                4,
                "wiring source bytes",
            )?;
            if buffer.length() < required as u64 {
                return Err(InferError::Dimension(
                    "short int8 wiring source buffer".into(),
                ));
            }
        }
        if routing.is_some()
            && (indices.length() < (total * 4) as u64
                || perm.length() < (padded * 4) as u64
                || tiles.length() < (padded.div_ceil(64) * 4) as u64)
        {
            return Err(InferError::Dimension(
                "short int8 wiring routing buffer".into(),
            ));
        }
        encoder.set_compute_pipeline_state(pipeline);
        for (slot, buffer) in [input, output, indices, perm, tiles, &values, &routes]
            .into_iter()
            .enumerate()
        {
            encoder.set_buffer(slot as u64, Some(buffer), 0);
        }
        if sink.is_some_and(|mask| mask.length() < (total / top_k * 4) as u64) {
            return Err(InferError::Dimension("short wiring sink mask".into()));
        }
        encoder.set_buffer(8, Some(sink.unwrap_or(&routes)), 0);
        let dims = [
            total,
            padded,
            k,
            n,
            samples,
            top_k,
            kind,
            usize::from(sink.is_some()),
        ]
        .into_iter()
        .map(|v| checked_u32(v, "int8 wiring dimension"))
        .collect::<Result<Vec<_>>>()?;
        set_u32_bytes(encoder, 7, &dims, "int8 wiring dimensions")?;
        memory_barrier_buffers(encoder);
        encoder.dispatch_thread_groups(MTLSize::new(samples as u64, 1, 1), MTLSize::new(256, 1, 1));
        memory_barrier_buffers(encoder);
        self.pending.push(Pending {
            segments: alias.segments,
            alias_row: alias.row,
            k,
            n,
            total,
            samples,
            sink: sink.map(ToOwned::to_owned),
            top_k,
            routed: routing.is_some(),
            values,
            routes,
        });
        Ok(())
    }
}
