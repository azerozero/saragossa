//! Opt-in GPU timestamps for the resident prefill and Flash-Next decode.

use metal::{
    CommandBufferRef, ComputeCommandEncoderRef, CounterSampleBuffer, CounterSampleBufferDescriptor,
    Device, MTLCommandBufferStatus, MTLCounterSamplingPoint, MTLStorageMode, NSRange,
};

use crate::{InferError, Result};

use super::byte_helpers::{byte_len, ensure_completed};
use super::ops::encode_ahead::checked_encoder;
use super::{decode_profile_thread_dispatches, EncoderEndGuard};
use crate::chrome_trace::{paths, GpuSection};

mod dispatch;
pub(crate) use dispatch::{DispatchPass, DispatchSlot, Passes};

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

impl SamplePair {
    fn kernel(self, names: &[String]) -> Result<String> {
        let index = self.start / 2;
        names.get(index).cloned().ok_or_else(|| {
            InferError::Metal(format!(
                "dispatch timing: missing label for dispatch {index} ({} bindings)",
                names.len()
            ))
        })
    }

    fn raw(self, samples: &[u64]) -> Result<(u64, u64)> {
        let tick = |slot: usize| {
            samples.get(slot).copied().ok_or_else(|| {
                InferError::Metal(format!(
                    "GPU timing: slot {slot} outside {} resolved samples",
                    samples.len()
                ))
            })
        };
        Ok((tick(self.start)?, tick(self.end)?))
    }

    // The legacy driver knows its final variant only after the combine.
    // Label earlier routed and shared phases of this same invocation.
    fn finish_legacy_phases(self, previous: &mut [Self]) {
        if let Some(driver) = self.paths.legacy_driver() {
            for prev in previous.iter_mut().rev().take_while(|prev| {
                prev.layer == self.layer && matches!(prev.label, "MoE" | "shared expert")
            }) {
                prev.paths.set_driver(driver);
            }
        }
    }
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

    fn overrun_ns(self, base: u64, raw_end: u64, parent_ns: f64) -> Option<f64> {
        // The writer anchors the first reserved sample to the command start.
        // Calibration can start much earlier, especially for ahead recordings.
        let (start, end) = self.pair(base, raw_end)?;
        Some((end - start) as f64 - parent_ns)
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

// A blit in the sampled command can overlap the last compute pass. Resolve
// the shared samples on the CPU only once every encoder has finished.
pub(crate) fn resolve_range(
    status: MTLCommandBufferStatus,
    next: usize,
    closed: usize,
) -> Result<NSRange> {
    ensure_completed(status)?;
    if closed.checked_mul(2) != Some(next) {
        return Err(InferError::Metal(format!(
            "GPU timing: {next} reserved samples for {closed} closed pairs"
        )));
    }
    Ok(NSRange::new(0, next as u64))
}

// metal-rs 0.33 calculates the copy size from the length of an empty Vec
// in resolve_counter_range. Check the NSData length and copy it directly.
#[expect(unsafe_code, reason = "checked Metal timestamp readback from NSData")]
pub(crate) fn resolve_timestamps(
    buffer: &metal::CounterSampleBufferRef,
    range: NSRange,
) -> Result<Vec<u64>> {
    use objc::runtime::{Object, Sel};
    use objc::Message;

    if range.length == 0 {
        return Ok(Vec::new());
    }
    let bytes = byte_len::<u64>(range.length as usize)?;
    let error = |e| InferError::Metal(format!("resolveCounterRange: {e}"));
    objc::rc::autoreleasepool(|| {
        // SAFETY: The completed shared timestamp buffer owns the reserved
        // range. The nullable NSData stays live throughout this pool.
        let data = unsafe {
            buffer
                .send_message::<_, *const Object>(Sel::register("resolveCounterRange:"), (range,))
                .map_err(error)?
                .as_ref()
        }
        .ok_or_else(|| InferError::Metal("resolveCounterRange returned nil".into()))?;
        // SAFETY: NSData.length returns its byte count as NSUInteger.
        let length: u64 =
            unsafe { data.send_message(Sel::register("length"), ()) }.map_err(error)?;
        if length != bytes {
            return Err(InferError::Metal(format!(
                "GPU timing: resolved {length} bytes, expected {bytes}"
            )));
        }
        let mut samples = vec![0_u64; range.length as usize];
        // SAFETY: Both NSData and the aligned u64 destination contain exactly
        // `bytes` bytes. getBytes:length: copies synchronously inside the pool.
        unsafe {
            data.send_message::<_, ()>(
                Sel::register("getBytes:length:"),
                (samples.as_mut_ptr(), bytes),
            )
        }
        .map_err(error)?;
        Ok(samples)
    })
}

/// Timestamp pairs for one command buffer. Decode reuses the storage across steps.
pub(crate) struct KernelTiming {
    // Absent only for the test-only encoder plan on counterless runners.
    sample_buffer: Option<CounterSampleBuffer>,
    device: Device,
    sample_count: usize,
    next_sample: usize,
    mode: SamplingMode,
    pairs: Vec<SamplePair>,
    dispatches: Option<Vec<String>>,
    open: Option<SamplePair>,
    encoding: paths::Encoding,
    clock_start: (u64, u64),
    /// Sections encoded without timestamps once the buffer is full.
    dropped: usize,
    last_dropped: Option<(&'static str, Option<usize>)>,
}

fn stage_encoder<'a>(
    command: &'a CommandBufferRef,
    buffer: Option<&CounterSampleBuffer>,
    start: usize,
    end: usize,
) -> Result<&'a ComputeCommandEncoderRef> {
    let Some(buffer) = buffer else {
        return checked_encoder(command, None);
    };
    let attachment = metal::ComputePassSampleBufferAttachmentDescriptor::new();
    attachment.set_sample_buffer(buffer);
    attachment.set_start_of_encoder_sample_index(start as u64);
    attachment.set_end_of_encoder_sample_index(end as u64);
    let descriptor = metal::ComputePassDescriptor::new();
    descriptor
        .sample_buffer_attachments()
        .set_object_at(0, Some(&attachment));
    checked_encoder(command, Some(descriptor))
}

impl KernelTiming {
    pub(crate) fn per_dispatch(&self) -> bool {
        self.dispatches.is_some()
    }

    /// Builds the timestamp counter if the device exposes it.
    pub(super) fn try_new(device: &Device, layers: usize) -> Option<Self> {
        if !crate::runtime_flags::gpu_timestamps_enabled() {
            return None;
        }
        match Self::allocate(device, layers, true, false) {
            Ok(timing) => Some(timing),
            Err(error) => {
                stderrln!("gpu_timestamps unavailable: {error}");
                None
            }
        }
    }

    pub(crate) fn new(device: &Device, layers: usize) -> Result<Self> {
        Self::allocate(
            device,
            layers,
            true,
            crate::runtime_flags::trace_gpu_dispatch(),
        )
    }

    pub(crate) fn new_spare(device: &Device, layers: usize) -> Result<Self> {
        Self::allocate(
            device,
            layers,
            false,
            crate::runtime_flags::trace_gpu_dispatch(),
        )
    }

    fn allocate(device: &Device, layers: usize, announce: bool, dispatch: bool) -> Result<Self> {
        let sample_count = layers
            .checked_mul(96)
            .and_then(|count| count.checked_add(128))
            .ok_or_else(|| InferError::Metal("sample_count GPU timing overflows".to_string()))?;
        // NOTE: Metal refuses an MTLCounterSampleBuffer larger than 32 KiB, i.e.
        // 4096 u64 timestamps; 8192 made the 64-layer models fail.
        let sample_count = if dispatch {
            4096
        } else {
            sample_count.clamp(256, 4096)
        };
        let (counter_set, available) = select_timestamp_counter_set(device);
        // Hosted Metal devices can lack timestamp counters. Exercise real
        // encoder splits and launch accounting without fabricating samples.
        // Never downgrade an advertised counter set or an allocation error.
        #[cfg(test)]
        if counter_set.is_none()
            && crate::runtime_flags::env_var("SARAGOSSA_TEST_GPU_SECTIONS").is_some()
            && crate::runtime_flags::env_var("SARAGOSSA_TEST_ALLOW_NO_COUNTERS").is_some()
        {
            return Ok(Self::with_buffer(
                device,
                sample_count,
                SamplingMode::StageBoundary,
                None,
                dispatch,
            ));
        }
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
        let mode = if !dispatch
            && device.supports_counter_sampling(MTLCounterSamplingPoint::AtDispatchBoundary)
        {
            SamplingMode::DispatchBoundary
        } else if device.supports_counter_sampling(MTLCounterSamplingPoint::AtStageBoundary) {
            if announce && !dispatch {
                stderrln!(
                    "gpu_timestamps dispatch_boundary=unsupported; fallback=stage_boundary \
                 overhead=high attribution=not_representative"
                );
            }
            SamplingMode::StageBoundary
        } else {
            let reason = if dispatch {
                "dispatch timing requires stage-boundary counter sampling"
            } else {
                "counter sampling unavailable at dispatch/stage boundaries"
            };
            return Err(InferError::Metal(reason.into()));
        };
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
        if announce {
            stderrln!(
                "gpu_timestamps active: counter_set={} mode={mode:?} samples={sample_count}",
                counter_set.name()
            );
        }
        Ok(Self::with_buffer(
            device,
            sample_count,
            mode,
            Some(sample_buffer),
            dispatch,
        ))
    }

    fn with_buffer(
        device: &Device,
        sample_count: usize,
        mode: SamplingMode,
        sample_buffer: Option<CounterSampleBuffer>,
        dispatch: bool,
    ) -> Self {
        Self {
            clock_start: sample_buffer
                .as_ref()
                .map(|_| sample_clock(device))
                .unwrap_or_default(),
            sample_buffer,
            device: device.clone(),
            sample_count,
            next_sample: 0,
            mode,
            pairs: Vec::new(),
            dispatches: dispatch.then(Vec::new),
            open: None,
            encoding: paths::Encoding::Serial,
            dropped: 0,
            last_dropped: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn untimed_plan(&self) -> Option<serde_json::Value> {
        self.sample_buffer.is_none().then(|| {
            assert!(self.open.is_none());
            assert_eq!(self.next_sample, 2 * self.pairs.len());
            let mut sections = Vec::new();
            let mut dispatches = Vec::new();
            let mut index = 0;
            for group in self.pairs.chunk_by(|a, b| self.per_dispatch() &&
                (a.label, a.layer) == (b.label, b.layer)) {
                let pair = group[0];
                let launches = group.iter().map(|p| p.launches).sum();
                let mut args = pair.paths.args(pair.layer, launches, "untimed");
                if let Some(names) = &self.dispatches {
                    args["section_index"] = serde_json::json!(sections.len());
                    for _ in group {
                        dispatches.push(serde_json::json!({"name":names[index],
                            "args":{"dispatch_index":index, "section":pair.label, "layer":pair.layer,
                                    "section_index":sections.len(), "launches":1}}));
                        index += 1;
                    }
                }
                sections.push(serde_json::json!({"name":pair.label, "args":args}));
            }
            serde_json::json!({"sections":sections, "expected":self.next_sample/2 + self.dropped,
                               "dropped":self.dropped, "dispatches":dispatches})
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

    fn begin_dispatch_sample(&self, encoder: &ComputeCommandEncoderRef, pair: SamplePair) {
        if let Some(buffer) = &self.sample_buffer {
            encoder.sample_counters_in_buffer(buffer, pair.start as u64, true);
        }
    }

    fn end_dispatch_sample(&self, encoder: &ComputeCommandEncoderRef, pair: SamplePair) {
        if let Some(buffer) = &self.sample_buffer {
            encoder.sample_counters_in_buffer(buffer, pair.end as u64, true);
        }
    }

    fn push_pair(&mut self, pair: SamplePair) {
        self.pairs.push(pair);
    }

    pub(crate) fn reset(&mut self, encoding: paths::Encoding) {
        self.encoding = encoding;
        self.pairs.clear();
        if let Some(labels) = &mut self.dispatches {
            labels.clear();
        }
        self.open = None;
        self.next_sample = 0;
        self.dropped = 0;
        self.last_dropped = None;
        if self.sample_buffer.is_some() {
            self.clock_start = sample_clock(&self.device);
        }
    }

    /// Consecutive groups of the same kind in one layer share a sample pair.
    pub(crate) fn section<'a>(
        &mut self,
        command: &'a CommandBufferRef,
        guard: &mut Option<EncoderEndGuard<'a>>,
        label: &'static str,
        layer: Option<usize>,
    ) -> Result<()> {
        if self
            .open
            .is_some_and(|p| (p.label, p.layer) == (label, layer))
            || self.last_dropped == Some((label, layer))
        {
            return Ok(());
        }
        self.close_section(guard);
        // A logical section in dispatch mode owns no extra counter pair.
        // Expand it into one pair per observed launch when its paths are final.
        let mut pair = if self.per_dispatch() {
            SamplePair {
                label,
                start: 0,
                end: 0,
                layer,
                launches: 0,
                paths: paths::Paths::default(),
            }
        } else {
            let Some(pair) = self.reserve_pair(label) else {
                self.last_dropped = Some((label, layer));
                // After the cap, encode the entire remaining tail on one encoder.
                if guard.is_none() {
                    *guard = Some(EncoderEndGuard::new(checked_encoder(command, None)?));
                }
                return Ok(());
            };
            if self.uses_dispatch_boundary() {
                let live = match guard {
                    Some(live) => live,
                    None => guard.insert(EncoderEndGuard::new(checked_encoder(command, None)?)),
                };
                self.begin_dispatch_sample(live.encoder(), pair);
            } else {
                *guard = Some(EncoderEndGuard::new(stage_encoder(
                    command,
                    self.sample_buffer.as_ref(),
                    pair.start,
                    pair.end,
                )?));
            }
            pair
        };
        pair.layer = layer;
        pair.launches = decode_profile_thread_dispatches();
        let previous = self.pairs.last().filter(|prev| {
            matches!(label, "MoE" | "shared expert")
                && prev.layer == layer
                && matches!(prev.label, "MoE" | "shared expert")
        });
        paths::begin(self.encoding, previous.map(|p| p.paths));
        self.open = Some(pair);
        Ok(())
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
        pair.finish_legacy_phases(&mut self.pairs);
        if self.per_dispatch() {
            let launches = pair.launches;
            pair.launches = 1;
            for _ in 0..launches {
                pair.start = self.next_sample;
                pair.end = self.next_sample + 1;
                self.next_sample += 2;
                self.push_pair(pair);
            }
        } else {
            self.push_pair(pair);
        }
    }

    pub(crate) fn dropped(&self) -> usize {
        self.dropped
    }

    pub(crate) fn reserved_pairs(&self) -> usize {
        self.next_sample / 2
    }

    pub(crate) fn sections(
        &self,
        command: &CommandBufferRef,
    ) -> Result<impl Iterator<Item = Option<GpuSection>> + '_> {
        let range = resolve_range(command.status(), self.next_sample, self.pairs.len())?;
        let buffer = self
            .sample_buffer
            .as_ref()
            .ok_or_else(|| InferError::Metal("cannot resolve an untimed encoder plan".into()))?;
        let samples = resolve_timestamps(buffer, range)?;
        let clock_end = sample_clock(&self.device);
        let clock = Calibration::new(self.clock_start, clock_end);
        if let Some(&base) = samples
            .first()
            .filter(|_| crate::runtime_flags::trace_gpu_sections_debug())
        {
            let (start, end) = super::command_buffer_gpu_times(command);
            let parent_ns = (end - start) * 1e9;
            for pair in self.pairs.iter().skip(self.pairs.len().saturating_sub(2)) {
                let raw = pair.raw(&samples)?;
                let overrun = clock
                    .and_then(|c| c.overrun_ns(base, raw.1, parent_ns))
                    .map_or_else(|| "unavailable".to_owned(), |ns| format!("{ns:.3}"));
                stderrln!(
                    "gpu_sections_debug buffer_start={start:.12} mode={:?} encode={:?} \
                     label={:?} slots={}/{} raw_start={} raw_end={} raw_base={base} \
                     cpu_ns={}..{} gpu_ticks={}..{} parent_ns={parent_ns:.3} \
                     overrun_ns={overrun}",
                    self.mode,
                    self.encoding,
                    pair.label,
                    pair.start,
                    pair.end,
                    raw.0,
                    raw.1,
                    self.clock_start.0,
                    clock_end.0,
                    self.clock_start.1,
                    clock_end.1,
                );
            }
        }
        let clock =
            clock.ok_or_else(|| InferError::Metal("invalid GPU clock calibration".into()))?;
        let mut warned = false;
        let mut sections = Vec::with_capacity(self.pairs.len());
        for pair in &self.pairs {
            let kernel = self
                .dispatches
                .as_deref()
                .map(|names| pair.kernel(names))
                .transpose()?;
            let raw = pair.raw(&samples)?;
            let Some((start, end)) = clock.pair(raw.0, raw.1) else {
                if !warned {
                    stderrln!(
                        "gpu_timestamps invalid label={} slots={}/{} ticks={}/{} clock={}..{}",
                        pair.label,
                        pair.start,
                        pair.end,
                        raw.0,
                        raw.1,
                        clock.first,
                        clock.last
                    );
                    warned = true;
                }
                sections.push(None);
                continue;
            };
            sections.push(Some(GpuSection {
                kernel,
                name: pair.label,
                layer: pair.layer,
                launches: pair.launches,
                paths: pair.paths,
                start,
                end,
            }));
        }
        Ok(sections.into_iter())
    }

    /// Prints the per-label table after `wait_until_completed`.
    pub(super) fn dump_report(&self, command: &CommandBufferRef) -> Result<()> {
        let sections: Vec<_> = self.sections(command)?.flatten().collect();
        let coverage = crate::chrome_trace::intervals::measure(&sections);
        let denominator = coverage.all.union_ns;
        if denominator == 0 {
            stderrln!("gpu_timestamps no_valid_samples=1");
            return Ok(());
        }
        let mut sorted = coverage.kinds.into_iter().collect::<Vec<_>>();
        sorted.sort_by_key(|(_, row)| std::cmp::Reverse(row.union_ns));
        stderrln!(
            "gpu_timestamps summary mode={:?} samples={} used_pairs={} dropped_sections={} union_ms={:.3} exclusive_ms={:.3} sum_ms={:.3}",
            self.mode,
            self.next_sample,
            self.pairs.len(),
            self.dropped,
            denominator as f64 / 1e6,
            coverage.all.exclusive_ns as f64 / 1e6,
            coverage.all.sum_ns as f64 / 1e6,
        );
        for (label, row) in sorted {
            stderrln!(
                "gpu_timestamps label={label} calls={} union_ms={:.3} exclusive_ms={:.3} sum_ms={:.3}",
                row.calls,
                row.union_ns as f64 / 1e6,
                row.exclusive_ns as f64 / 1e6,
                row.sum_ns as f64 / 1e6,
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
        let encoder = checked_encoder(command_buffer, None)?;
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
            let encoder = stage_encoder(
                command_buffer,
                timer.sample_buffer.as_ref(),
                pair.start,
                pair.end,
            )?;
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
    fn legacy_driver_covers_only_its_own_routed_and_shared_phases() {
        use paths::Choice;

        let pair = |label, layer, launches| SamplePair {
            label,
            layer: Some(layer),
            launches,
            paths: paths::Paths::default(),
            start: 0,
            end: 1,
        };
        let mut phases = [
            pair("MoE", 0, 3),
            pair("HC", 1, 2),
            pair("MoE", 1, 3),
            pair("shared expert", 1, 1),
            pair("MoE", 1, 1),
            pair("shared expert", 1, 1),
        ];
        let mut combine = pair("MoE", 1, 1);
        for driver in [Choice::Legacy7, Choice::Legacy, Choice::VerifyRows] {
            combine.paths.set_driver(driver);
            let mut previous = phases;
            combine.finish_legacy_phases(&mut previous);
            assert!(previous[..2]
                .iter()
                .all(|p| p.paths.legacy_driver().is_none()));
            let expected = (driver != Choice::VerifyRows).then_some(driver);
            assert!(previous[2..]
                .iter()
                .all(|p| p.paths.legacy_driver() == expected));
        }
        phases[1].label = "shared expert";
        combine.paths.set_driver(Choice::Legacy7);
        combine.finish_legacy_phases(&mut phases);
        assert_eq!(phases[1].paths.legacy_driver(), Some(Choice::Legacy7));
        assert_eq!(phases[0].paths.legacy_driver(), None);
    }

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
    fn resolve_includes_the_head_only_after_the_last_encoder_completes() -> Result<()> {
        use MTLCommandBufferStatus::{Completed, Scheduled};

        // Synthetic AR, folded AR, legacy AR, and an exactly full buffer.
        // Both sampling modes address the same zero-based timestamp slots.
        for (pairs, capacity) in [(30, 416), (203, 3968), (363, 3968), (2048, 4096)] {
            let mut next = 0;
            let mut counters = vec![COUNTER_ERROR_VALUE; capacity];
            let slots: Vec<_> = (0..pairs)
                .map(|i| {
                    let (start, end) = reserve(&mut next, capacity).unwrap();
                    counters[start] = 100 + 2 * i as u64;
                    if i + 1 < pairs {
                        counters[end] = counters[start] + 1;
                    }
                    (start, end)
                })
                .collect();
            let (start, end) = slots[pairs - 1];
            assert_eq!((start, end), (pairs * 2 - 2, pairs * 2 - 1));
            let clock = Calibration::new((1, 100), (5001, 5100)).unwrap();
            assert_eq!(clock.pair(counters[start], counters[end]), None);
            assert!(resolve_range(Scheduled, next, pairs).is_err());
            assert!(resolve_range(Completed, next, pairs - 1).is_err());

            counters[end] = counters[start] + 1;
            let range = resolve_range(Completed, next, pairs)?;
            assert_eq!((range.location, range.length), (0, (end + 1) as u64));
            let samples = &counters[..range.length as usize];
            for (i, (a, b)) in slots.into_iter().enumerate() {
                let offset = 2 * i as u64;
                assert_eq!(
                    clock.pair(samples[a], samples[b]),
                    Some((offset, offset + 1))
                );
            }
        }
        Ok(())
    }

    #[test]
    fn signed_overrun_excludes_the_calibration_lead_in() {
        let clock = Calibration::new((1, 100), (20_001, 10_100)).unwrap();
        // At two ns/tick the first reserved slot is 12,000 ns into calibration.
        assert_eq!(clock.overrun_ns(6100, 6621, 1000.5), Some(41.5));
        assert_eq!(clock.overrun_ns(6100, 6600, 1000.0), Some(0.0));
        assert_eq!(clock.overrun_ns(6100, 6200, 1000.0), Some(-800.0));
        assert_eq!(clock.overrun_ns(6100, COUNTER_ERROR_VALUE, 1000.0), None);
    }

    #[test]
    fn missing_timestamp_slots_and_dispatch_labels_return_metal_errors() -> Result<()> {
        let pair = SamplePair {
            label: "HC",
            layer: None,
            launches: 1,
            paths: paths::Paths::default(),
            start: 2,
            end: 3,
        };
        assert_eq!(pair.raw(&[10, 20, 30, 40])?, (30, 40));
        assert!(matches!(pair.raw(&[10, 20]), Err(InferError::Metal(_))));
        assert!(matches!(pair.raw(&[10, 20, 30]), Err(InferError::Metal(_))));
        assert_eq!(pair.kernel(&["a".into(), "b".into()])?, "b");
        assert!(matches!(
            pair.kernel(&["a".into()]),
            Err(InferError::Metal(_))
        ));
        Ok(())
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
