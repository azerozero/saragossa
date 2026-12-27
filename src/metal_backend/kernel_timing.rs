//! Opt-in GPU timestamps for the resident prefill and Flash-Next decode.

use std::collections::HashMap;
use std::time::Instant;

use metal::{
    Buffer, CommandBufferRef, ComputeCommandEncoderRef, CounterSampleBuffer,
    CounterSampleBufferDescriptor, Device, MTLCounterSamplingPoint, MTLResourceOptions,
    MTLStorageMode, NSRange,
};

use crate::{InferError, Result};

use super::{byte_len, decode_profile_thread_dispatches, EncoderEndGuard};
use crate::chrome_trace::{paths, GpuSection};

const COUNTER_ERROR_VALUE: u64 = u64::MAX;

#[derive(Clone, Copy, Debug)]
enum SamplingMode {
    DispatchBoundary,
    StageBoundary,
}

#[derive(Clone, Copy, Debug)]
struct SamplePair {
    label: &'static str,
    start: usize,
    end: usize,
    layer: Option<usize>,
    launches: u64,
    paths: paths::Paths,
}

fn tag_moe(
    pairs: &mut [SamplePair],
    layer: Option<usize>,
    current: u64,
    rows: bool,
) -> &'static str {
    let count = pairs
        .iter()
        .rev()
        .take_while(|p| p.layer == layer && matches!(p.label, "MoE" | "shared expert"))
        .count();
    let start = pairs.len() - count;
    let group = &mut pairs[start..];
    let launches = current + group.iter().map(|p| p.launches).sum::<u64>();
    let path = if rows {
        "rows"
    } else if launches == 7 {
        "legacy7"
    } else {
        "legacy"
    };
    for pair in group {
        pair.paths.moe = Some(path);
    }
    path
}

#[test]
fn moe_paths_cover_only_the_current_routed_and_shared_groups() {
    let pair = |label, layer, launches| SamplePair {
        label,
        layer: Some(layer),
        launches,
        start: 0,
        end: 1,
        paths: paths::Paths::default(),
    };
    let mut pairs = [
        pair("MoE", 0, 3),
        pair("MoE", 1, 2),
        pair("shared expert", 1, 3),
    ];
    assert_eq!(tag_moe(&mut pairs, Some(1), 2, false), "legacy7");
    assert_eq!(pairs[0].paths.moe, None);
    assert!(pairs[1..].iter().all(|p| p.paths.moe == Some("legacy7")));
    assert_eq!(tag_moe(&mut pairs, Some(1), 1, false), "legacy");
    assert_eq!(tag_moe(&mut pairs, Some(1), 2, true), "rows");
}

#[derive(Clone, Copy, Debug, Default)]
struct TimingAccum {
    total_ns: u128,
    calls: u64,
}

/// Timestamp pairs for one command buffer. Decode reuses the storage across steps.
pub(crate) struct KernelTiming {
    sample_buffer: CounterSampleBuffer,
    resolved_buffer: Buffer,
    sample_count: usize,
    next_sample: usize,
    mode: SamplingMode,
    pairs: Vec<SamplePair>,
    open: Option<SamplePair>,
    encoding: paths::Encoding,
    dispatch_clock: Option<(Instant, u64)>,
    /// Sections encoded without timestamps once the buffer is full.
    dropped: usize,
}

impl KernelTiming {
    /// Builds the timestamp counter if the device exposes it.
    pub(super) fn try_new(device: &Device, layers: usize) -> Option<Self> {
        if !crate::runtime_flags::gpu_timestamps_enabled() {
            return None;
        }
        match Self::new(device, layers) {
            Ok(timing) => Some(timing),
            Err(error) => {
                stderrln!("gpu_timestamps unavailable: {error}");
                None
            }
        }
    }

    pub(crate) fn new(device: &Device, layers: usize) -> Result<Self> {
        let (counter_set, available) = select_timestamp_counter_set(device);
        let counter_set = counter_set.ok_or_else(|| {
            InferError::Metal(format!(
                "no timestamp MTLCounterSet available (sets: {})",
                if available.is_empty() {
                    "<none>".to_string()
                } else {
                    available.join(",")
                }
            ))
        })?;
        let mode = if device.supports_counter_sampling(MTLCounterSamplingPoint::AtDispatchBoundary)
        {
            SamplingMode::DispatchBoundary
        } else if device.supports_counter_sampling(MTLCounterSamplingPoint::AtStageBoundary) {
            stderrln!(
                "gpu_timestamps dispatch_boundary=unsupported; fallback=stage_boundary \
                 overhead=high attribution=not_representative"
            );
            SamplingMode::StageBoundary
        } else {
            return Err(InferError::Metal(
                "counter sampling unavailable at dispatch/stage boundaries".to_string(),
            ));
        };
        let sample_count = layers
            .checked_mul(96)
            .and_then(|count| count.checked_add(128))
            .ok_or_else(|| InferError::Metal("sample_count GPU timing overflows".to_string()))?;
        // NOTE: Metal refuses an MTLCounterSampleBuffer larger than 32 KiB, i.e.
        // 4096 u64 timestamps; 8192 made the 64-layer models fail.
        let sample_count = sample_count.clamp(256, 4096);
        let descriptor = CounterSampleBufferDescriptor::new();
        descriptor.set_counter_set(&counter_set);
        descriptor.set_sample_count(u64::try_from(sample_count).map_err(|_| {
            InferError::Metal(format!(
                "sample_count GPU timing out of range: {sample_count}"
            ))
        })?);
        descriptor.set_storage_mode(MTLStorageMode::Shared);
        descriptor.set_label("GPU timestamp counters");
        let sample_buffer = device
            .new_counter_sample_buffer_with_descriptor(&descriptor)
            .map_err(|error| InferError::Metal(format!("MTLCounterSampleBuffer: {error}")))?;
        let resolved_buffer = device.new_buffer(
            byte_len::<u64>(sample_count)?,
            MTLResourceOptions::StorageModeShared,
        );
        stderrln!(
            "gpu_timestamps active: counter_set={} mode={mode:?} samples={sample_count}",
            counter_set.name()
        );
        Ok(Self {
            sample_buffer,
            resolved_buffer,
            sample_count,
            next_sample: 0,
            mode,
            pairs: Vec::new(),
            open: None,
            encoding: paths::Encoding::Serial,
            dispatch_clock: None,
            dropped: 0,
        })
    }

    pub(crate) fn uses_dispatch_boundary(&self) -> bool {
        matches!(self.mode, SamplingMode::DispatchBoundary)
    }

    /// Reserves two samples; `None` once the buffer is full (the profile is then
    /// truncated and the following sections are not timed).
    fn reserve_pair(&mut self, label: &'static str) -> Option<SamplePair> {
        let end = self.next_sample.checked_add(1)?;
        if end >= self.sample_count {
            self.dropped += 1;
            return None;
        }
        let pair = SamplePair {
            label,
            start: self.next_sample,
            end,
            layer: None,
            launches: 0,
            paths: paths::Paths::default(),
        };
        self.next_sample = end + 1;
        Some(pair)
    }

    fn stage_encoder<'a>(
        &self,
        command: &'a CommandBufferRef,
        pair: SamplePair,
    ) -> &'a ComputeCommandEncoderRef {
        let attachment = metal::ComputePassSampleBufferAttachmentDescriptor::new();
        attachment.set_sample_buffer(&self.sample_buffer);
        attachment.set_start_of_encoder_sample_index(pair.start as u64);
        attachment.set_end_of_encoder_sample_index(pair.end as u64);
        let descriptor = metal::ComputePassDescriptor::new();
        descriptor
            .sample_buffer_attachments()
            .set_object_at(0, Some(&attachment));
        command.compute_command_encoder_with_descriptor(descriptor)
    }

    fn begin_dispatch_sample(&self, encoder: &ComputeCommandEncoderRef, pair: SamplePair) {
        encoder.sample_counters_in_buffer(&self.sample_buffer, pair.start as u64, true);
    }

    fn end_dispatch_sample(&self, encoder: &ComputeCommandEncoderRef, pair: SamplePair) {
        encoder.sample_counters_in_buffer(&self.sample_buffer, pair.end as u64, true);
    }

    fn push_pair(&mut self, pair: SamplePair) {
        self.pairs.push(pair);
    }

    pub(crate) fn reset(&mut self, encoding: paths::Encoding) {
        self.encoding = encoding;
        self.pairs.clear();
        self.open = None;
        self.next_sample = 0;
        self.dropped = 0;
        self.dispatch_clock = self.uses_dispatch_boundary().then(|| self.clock());
    }

    // Immediate-mode devices can return GPU ticks. Measure their rate over
    // this step against monotonic time, without assuming a CPU tick unit.
    fn clock(&self) -> (Instant, u64) {
        let (mut cpu, mut gpu) = (0, 0);
        self.resolved_buffer
            .device()
            .sample_timestamps(&mut cpu, &mut gpu);
        (Instant::now(), gpu)
    }

    /// Consecutive groups of the same kind in one layer share a sample pair.
    pub(crate) fn section<'a>(
        &mut self,
        command: &'a CommandBufferRef,
        guard: &mut Option<EncoderEndGuard<'a>>,
        label: &'static str,
        layer: Option<usize>,
    ) {
        if self
            .open
            .is_some_and(|p| (p.label, p.layer) == (label, layer))
            || self.dropped != 0
        {
            return;
        }
        self.close_section(guard);
        let Some(mut pair) = self.reserve_pair(label) else {
            // After the cap, encode the entire remaining tail on one encoder.
            guard
                .get_or_insert_with(|| EncoderEndGuard::new(command.new_compute_command_encoder()));
            return;
        };
        pair.layer = layer;
        pair.launches = decode_profile_thread_dispatches();
        if self.uses_dispatch_boundary() {
            let live = guard
                .get_or_insert_with(|| EncoderEndGuard::new(command.new_compute_command_encoder()));
            self.begin_dispatch_sample(live.encoder(), pair);
        } else {
            *guard = Some(EncoderEndGuard::new(self.stage_encoder(command, pair)));
        }
        paths::begin(self.encoding);
        self.open = Some(pair);
    }

    pub(crate) fn close_section(&mut self, guard: &mut Option<EncoderEndGuard<'_>>) {
        let Some(mut pair) = self.open.take() else {
            return;
        };
        if self.uses_dispatch_boundary() {
            if let Some(live) = guard {
                self.end_dispatch_sample(live.encoder(), pair);
            }
        } else if let Some(live) = guard.take() {
            live.end();
        }
        pair.paths = paths::finish();
        pair.launches = decode_profile_thread_dispatches().wrapping_sub(pair.launches);
        self.push_pair(pair);
    }

    /// One resident MoE call spans alternating routed and shared sections.
    /// Only call the legacy path seven launches when all seven were emitted.
    pub(crate) fn finish_moe(&mut self, rows: bool) {
        let Some(open) = self.open else { return };
        let launches = decode_profile_thread_dispatches().wrapping_sub(open.launches);
        let path = tag_moe(&mut self.pairs, open.layer, launches, rows);
        paths::record(|p| p.moe = Some(path));
    }

    pub(crate) fn truncated(&self) -> bool {
        self.dropped != 0
    }

    /// Encodes the resolution of the timestamps into a CPU-readable buffer.
    pub(crate) fn encode_resolve(&self, command_buffer: &CommandBufferRef) {
        if self.next_sample == 0 {
            return;
        }
        let blit = command_buffer.new_blit_command_encoder();
        blit.resolve_counters(
            &self.sample_buffer,
            NSRange::new(0, self.next_sample as u64),
            &self.resolved_buffer,
            0,
        );
        blit.end_encoding();
    }

    /// Only read after the resolving command buffer completes.
    #[allow(
        unsafe_code,
        reason = "reads a Shared MTLBuffer of counter results after the GPU wait"
    )]
    fn samples(&self) -> Result<&[u64]> {
        let ptr = self.resolved_buffer.contents().cast::<u64>();
        if ptr.is_null() {
            return Err(InferError::Metal(
                "GPU timing results MTLBuffer has no CPU pointer".to_string(),
            ));
        }
        // SAFETY: `resolved_buffer` is StorageModeShared and sized for
        // at least `next_sample` aligned u64 values, and the command buffer that called
        // `resolveCounters` has completed before this read.
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.next_sample) })
    }

    pub(crate) fn sections(&self) -> Result<impl Iterator<Item = GpuSection> + '_> {
        let samples = self.samples()?;
        let (base, scale) = if let Some((before, first)) = self.dispatch_clock {
            let (after, last) = self.clock();
            if last <= first {
                return Err(InferError::Metal("invalid GPU clock calibration".into()));
            }
            (
                first,
                (after - before).as_secs_f64() * 1e9 / (last - first) as f64,
            )
        } else {
            (0, 1.0)
        };
        Ok(self.pairs.iter().filter_map(move |pair| {
            let (&start, &end) = samples.get(pair.start).zip(samples.get(pair.end))?;
            if start == 0 || start < base || end == COUNTER_ERROR_VALUE || end <= start {
                return None;
            }
            let ns = |time| {
                if base == 0 {
                    time
                } else {
                    ((time - base) as f64 * scale).round() as u64
                }
            };
            let (start, end) = (ns(start), ns(end));
            (end > start).then_some(GpuSection {
                name: pair.label,
                layer: pair.layer,
                launches: pair.launches,
                paths: pair.paths,
                start,
                end,
            })
        }))
    }

    /// Prints the per-label table after `wait_until_completed`.
    pub(super) fn dump_report(&self) -> Result<()> {
        let mut rows: HashMap<&'static str, TimingAccum> = HashMap::new();
        for GpuSection {
            name, start, end, ..
        } in self.sections()?
        {
            let entry = rows.entry(name).or_default();
            entry.total_ns += u128::from(end - start);
            entry.calls += 1;
        }
        let denominator = rows.values().map(|row| row.total_ns).sum::<u128>();
        if denominator == 0 {
            stderrln!("gpu_timestamps no_valid_samples=1");
            return Ok(());
        }
        let mut sorted = rows.into_iter().collect::<Vec<_>>();
        sorted.sort_by_key(|(_, row)| std::cmp::Reverse(row.total_ns));
        stderrln!(
            "gpu_timestamps summary mode={:?} samples={} used_pairs={} dropped_sections={} total_ms={:.3}",
            self.mode,
            self.next_sample,
            self.pairs.len(),
            self.dropped,
            denominator as f64 / 1.0e6
        );
        for (label, accum) in sorted {
            let total_ms = accum.total_ns as f64 / 1.0e6;
            let pct = accum.total_ns as f64 * 100.0 / denominator as f64;
            stderrln!(
                "gpu_timestamps label={label} calls={} total_ms={total_ms:.3} pct={pct:.2}",
                accum.calls
            );
        }
        Ok(())
    }
}

/// Runs `encode` between two GPU samples if the timer is active.
pub(super) fn time_prefill_pass<F>(
    timing: Option<&mut KernelTiming>,
    command_buffer: &CommandBufferRef,
    fallback_encoder: Option<&ComputeCommandEncoderRef>,
    label: &'static str,
    encode: F,
) -> Result<()>
where
    F: FnOnce(&ComputeCommandEncoderRef) -> Result<()>,
{
    time_prefill_value(timing, command_buffer, fallback_encoder, label, encode)
}

/// Runs `encode` between two GPU samples and returns its value.
pub(super) fn time_prefill_value<T, F>(
    timing: Option<&mut KernelTiming>,
    command_buffer: &CommandBufferRef,
    fallback_encoder: Option<&ComputeCommandEncoderRef>,
    label: &'static str,
    encode: F,
) -> Result<T>
where
    F: FnOnce(&ComputeCommandEncoderRef) -> Result<T>,
{
    let Some(timer) = timing else {
        let encoder = fallback_encoder.ok_or_else(|| {
            InferError::Metal("prefill encoder missing outside timing".to_string())
        })?;
        return encode(encoder);
    };

    let Some(pair) = timer.reserve_pair(label) else {
        // Buffer full: encode without timestamps instead of failing.
        if let Some(encoder) = fallback_encoder {
            return encode(encoder);
        }
        let encoder = command_buffer.new_compute_command_encoder();
        let result = encode(encoder);
        encoder.end_encoding();
        return result;
    };
    match timer.mode {
        SamplingMode::DispatchBoundary => {
            let encoder = fallback_encoder.ok_or_else(|| {
                InferError::Metal("prefill encoder missing for dispatch timestamps".to_string())
            })?;
            timer.begin_dispatch_sample(encoder, pair);
            let result = encode(encoder);
            timer.end_dispatch_sample(encoder, pair);
            timer.push_pair(pair);
            result
        }
        SamplingMode::StageBoundary => {
            let encoder = timer.stage_encoder(command_buffer, pair);
            let result = encode(encoder);
            encoder.end_encoding();
            timer.push_pair(pair);
            result
        }
    }
}

/// Lists the device counter sets, or none when Metal returns `nil`.
///
/// `metal::Device::counter_sets` dereferences the array without a null check,
/// and paravirtual GPUs (hosted CI runners) return `nil`.
#[expect(
    unexpected_cfgs,
    reason = "objc 0.2's msg_send! expands to a legacy cfg(feature = \"cargo-clippy\")"
)]
pub(crate) fn device_counter_sets(device: &metal::DeviceRef) -> Vec<metal::CounterSet> {
    use objc::{msg_send, sel, sel_impl};
    // SAFETY: `counterSets` is a read-only property of a live MTLDevice; the
    // returned pointer is only compared with null here.
    #[expect(
        unsafe_code,
        reason = "nil check before metal-rs dereferences counterSets"
    )]
    let sets: *mut objc::runtime::Object = unsafe { msg_send![device, counterSets] };
    if sets.is_null() {
        return Vec::new();
    }
    device.counter_sets()
}

fn select_timestamp_counter_set(device: &Device) -> (Option<metal::CounterSet>, Vec<String>) {
    let mut selected = None;
    let mut available = Vec::new();
    for counter_set in device_counter_sets(device) {
        let name = counter_set.name().to_string();
        if selected.is_none() && name.to_ascii_lowercase().contains("timestamp") {
            selected = Some(counter_set);
        }
        available.push(name);
    }
    (selected, available)
}
