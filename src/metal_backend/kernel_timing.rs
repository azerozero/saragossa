//! Opt-in GPU timestamps for the resident prefill and Flash-Next decode.

use std::collections::HashMap;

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

/// Metal reports CPU samples in nanoseconds. Subtract the independent
/// epochs before scaling GPU ticks, preserving precision on long uptimes.
#[derive(Clone, Copy)]
struct Calibration {
    first: u64,
    last: u64,
    elapsed_ns: u64,
}

impl Calibration {
    fn new((cpu, first): (u64, u64), (end, last): (u64, u64)) -> Option<Self> {
        (cpu != 0
            && first != 0
            && end > cpu
            && last > first
            && end != COUNTER_ERROR_VALUE
            && last != COUNTER_ERROR_VALUE)
            .then(|| Self {
                first,
                last,
                elapsed_ns: end - cpu,
            })
    }

    fn pair(self, start: u64, end: u64) -> Option<(u64, u64)> {
        if start < self.first || end <= start || end > self.last {
            return None;
        }
        let ticks = u128::from(self.last - self.first);
        let ns = |time| {
            let offset = u128::from(time - self.first) * u128::from(self.elapsed_ns);
            ((offset + ticks / 2) / ticks) as u64
        };
        let pair = (ns(start), ns(end));
        (pair.1 > pair.0).then_some(pair)
    }
}

fn reserve(next: &mut usize, capacity: usize) -> Option<(usize, usize)> {
    let start = *next;
    let end = start.checked_add(1)?;
    if end >= capacity {
        return None;
    }
    *next = end + 1;
    Some((start, end))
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
    clock_start: (u64, u64),
    /// Sections encoded without timestamps once the buffer is full.
    dropped: usize,
    last_dropped: Option<(&'static str, Option<usize>)>,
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
            clock_start: sample_clock(device),
            dropped: 0,
            last_dropped: None,
        })
    }

    pub(crate) fn uses_dispatch_boundary(&self) -> bool {
        matches!(self.mode, SamplingMode::DispatchBoundary)
    }

    /// Reserves two samples; `None` once the buffer is full (the profile is then
    /// truncated and the following sections are not timed).
    fn reserve_pair(&mut self, label: &'static str) -> Option<SamplePair> {
        let Some((start, end)) = reserve(&mut self.next_sample, self.sample_count) else {
            self.dropped += 1;
            return None;
        };
        let pair = SamplePair {
            label,
            start,
            end,
            layer: None,
            launches: 0,
            paths: paths::Paths::default(),
        };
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
        self.last_dropped = None;
        self.clock_start = sample_clock(self.resolved_buffer.device());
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
            || self.last_dropped == Some((label, layer))
        {
            return;
        }
        self.close_section(guard);
        let Some(mut pair) = self.reserve_pair(label) else {
            self.last_dropped = Some((label, layer));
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
        let previous = self.pairs.last().filter(|prev| {
            matches!(label, "MoE" | "shared expert")
                && prev.layer == layer
                && matches!(prev.label, "MoE" | "shared expert")
        });
        paths::begin(self.encoding, previous.map(|p| p.paths));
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

    pub(crate) fn dropped(&self) -> usize {
        self.dropped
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

    pub(crate) fn sections(&self) -> Result<impl Iterator<Item = Option<GpuSection>> + '_> {
        let clock = Calibration::new(
            self.clock_start,
            sample_clock(self.resolved_buffer.device()),
        );
        let samples = self.samples()?;
        Ok(self.pairs.iter().map(move |pair| {
            let (start, end) = clock?.pair(*samples.get(pair.start)?, *samples.get(pair.end)?)?;
            Some(GpuSection {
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
        } in self.sections()?.flatten()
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

fn sample_clock(device: &metal::DeviceRef) -> (u64, u64) {
    let (mut cpu, mut gpu) = (0, 0);
    device.sample_timestamps(&mut cpu, &mut gpu);
    (cpu, gpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_sample_pairs_never_wrap() {
        let mut next = 0;
        for i in 0..2048 {
            assert_eq!(reserve(&mut next, 4096), Some((2 * i, 2 * i + 1)));
        }
        assert_eq!(reserve(&mut next, 4096), None);
        assert_eq!(next, 4096);
    }

    #[test]
    fn paired_clocks_scale_ticks_and_reject_invalid_samples() {
        let base = (9_000_000_000_000_000, 320);
        let clock = Calibration::new(base, (base.0 + 300, 440)).unwrap();
        assert_eq!(clock.pair(330, 350), Some((25, 75)));
        for pair in [
            (0, 321),
            (319, 360),
            (320, 320),
            (340, 330),
            (350, 441),
            (400, u64::MAX),
        ] {
            assert!(clock.pair(pair.0, pair.1).is_none());
        }
        for end in [(base.0, 330), (base.0 + 1, 320), (base.0 + 1, u64::MAX)] {
            assert!(Calibration::new(base, end).is_none());
        }
    }
}
