//! GPU profile of Flash-Next (`devtools`, `SARAGOSSA_FLASH_NEXT_PROFILE=1|2`).
//!
//! Each brick (mode 1) or sub-step (mode 2) has its own encoder, sampled at
//! its start and end. Independent encoders can overlap. Keep their summed
//! durations alongside per-brick occupancy and the span of each sampled step.
//! Encoder boundaries themselves add profiling overhead.
//!
//! Mode 2 names stages for row prefill, resident decode and verification.
//! One verification call counts as one step, regardless of its row count.

use metal::{
    CommandBufferRef, ComputePassDescriptor, CounterSampleBuffer, CounterSampleBufferDescriptor,
    Device, MTLCommandBufferStatus, MTLStorageMode, NSRange,
};

use super::encoders::Brick;
use crate::metal_backend::{resolve_timestamp_range, resolve_timestamps};
use crate::{InferError, Result};

mod intervals;
use intervals::{exceeds_overlap_tolerance, Occupancy, StepIntervals};

/// Samples per step: 2 per encoder, ~8 encoders per layer.
const SAMPLES: usize = 2048;

/// Two samples per sub-step encoder, including repeated sparse attention
/// passes. This leaves room for 16,384 encoders per chunk; larger diagnostic
/// chunks still fail explicitly rather than dropping samples.
const STAGE_SAMPLES: usize = 32768;

/// Metal limits each counter sample buffer to 32 KiB: 4096 u64 timestamps.
/// Pool these buffers so stage profiling keeps its per-chunk capacity.
const COUNTER_BUFFER_SAMPLES: usize = 4096;

// A resolve blit can overlap the last compute encoder (HC combine in row
// prefill). Read shared counters only after completion, preserving global
// pair indices across the zero-based ranges of the individual buffers.
fn step_timestamps(
    status: MTLCommandBufferStatus,
    next: usize,
    pairs: usize,
    mut read: impl FnMut(usize, NSRange) -> Result<Vec<u64>>,
) -> Result<Vec<u64>> {
    let range = resolve_timestamp_range(status, next, pairs)?;
    if next <= COUNTER_BUFFER_SAMPLES {
        return read(0, range);
    }
    let mut timestamps = Vec::with_capacity(next);
    for (index, start) in (0..next).step_by(COUNTER_BUFFER_SAMPLES).enumerate() {
        let count = (next - start).min(COUNTER_BUFFER_SAMPLES);
        timestamps.extend(read(index, NSRange::new(0, count as u64))?);
    }
    Ok(timestamps)
}

/// True if brick or sub-step profiling is requested.
pub(crate) fn profile_requested() -> bool {
    matches!(
        crate::runtime_flags::env_var("SARAGOSSA_FLASH_NEXT_PROFILE").as_deref(),
        Some("1" | "2")
    )
}

/// Accumulated GPU time per brick.
pub(crate) struct StepProfiler {
    samples: Vec<CounterSampleBuffer>,
    capacity: usize,
    stages: bool,
    next: usize,
    pairs: Vec<SamplePair>,
    totals: ProfileTotals,
    step_dispatch_start: u64,
    /// Pair index and dispatch counter at the last encoder boundary.
    open_pair: Option<(usize, u64)>,
    #[cfg(test)]
    pub(super) fail_next_readback: bool,
}

/// One encoder's timestamps and dispatch count, committed only at `end_step`.
struct SamplePair {
    brick: Brick,
    stage: &'static str,
    start: usize,
    dispatches: u64,
}

impl SamplePair {
    fn window(&self, timestamps: &[u64]) -> (u64, u64) {
        (timestamps[self.start], timestamps[self.start + 1])
    }
}

/// CPU-only accumulation shared by the GPU readback and the report test.
#[derive(Default)]
struct ProfileTotals {
    total_ns: [u128; Brick::ALL.len()],
    occupancy: [Occupancy; Brick::ALL.len()],
    wall_ns: u128,
    intervals: StepIntervals,
    encoders: [u64; Brick::ALL.len()],
    steps: u64,
    dispatches: u64,
    invalid_pairs: u64,
    invalid_by_brick: [u64; Brick::ALL.len()],
    brick_dispatches: [u64; Brick::ALL.len()],
    stages: Vec<StageTotal>,
    #[cfg(test)]
    moe: MoeWindows,
}

#[cfg(test)]
fn valid_window(begin: u64, end: u64) -> bool {
    begin != 0 && end != u64::MAX && end > begin
}

/// Mode 2 measures encoder intervals. Independent encoders can overlap, so
/// their summed durations need not fit inside the command buffer's wall time.
#[cfg(test)]
#[derive(Default)]
struct MoeWindows {
    valid: usize,
    skipped: usize,
    gate_shared: u128,
    down_shared: u128,
    shared_outside: u128,
    union: u128,
}

#[cfg(test)]
impl MoeWindows {
    fn record(&mut self, gate: (u64, u64), down: (u64, u64), shared: (u64, u64)) {
        let intervals = [gate, down, shared];
        if !intervals.iter().all(|&(a, b)| valid_window(a, b)) {
            self.skipped += 1;
            return;
        }
        let overlap =
            |(a, b): (u64, u64), (c, d): (u64, u64)| u128::from(b.min(d).saturating_sub(a.max(c)));
        let gs = overlap(gate, shared);
        let ds = overlap(down, shared);
        let triple = overlap((gate.0.max(down.0), gate.1.min(down.1)), shared);
        let outside = u128::from(shared.1 - shared.0) + triple - gs - ds;
        self.valid += 1;
        self.gate_shared += gs;
        self.down_shared += ds;
        self.shared_outside += outside;
        self.union += u128::from(gate.1 - gate.0) + u128::from(down.1 - down.0)
            - overlap(gate, down)
            + outside;
    }
}

/// Totals for a `(brick, stage)` label, in first-encounter order.
struct StageTotal {
    brick: Brick,
    label: &'static str,
    ns: u128,
    overlaps: bool,
    invalid_pairs: u64,
    encoders: u64,
    dispatches: u64,
}

/// One snapshot of the completed steps. Only mode 2 displays occupancy.
#[cfg_attr(not(test), expect(dead_code, reason = "read by the profile tests"))]
pub(super) struct ProfileReport {
    pub(super) rows: Vec<ProfileRow>,
    pub(super) dispatches_per_step: f64,
    pub(super) sum_ms_per_step: f64,
    /// The sampled GPU span includes idle time within a step and excludes
    /// gaps between steps.
    pub(super) wall_ms_per_step: Option<f64>,
    warnings: Vec<String>,
}

#[cfg(test)]
impl ProfileReport {
    pub(super) fn sum_suffix(&self) -> &'static str {
        if self.wall_ms_per_step.is_some() {
            " (sum)"
        } else {
            ""
        }
    }

    /// Compare whole steps in mode 2, keeping the original sum in mode 1.
    pub(super) fn comparison_ms_per_step(&self) -> f64 {
        self.wall_ms_per_step.unwrap_or(self.sum_ms_per_step)
    }

    /// Keep mode 1's invalid-pair diagnostic on stderr before the header.
    /// Mode 2 prints warnings below the header on the same stream as the rows.
    pub(super) fn print_header(&self, header: String, mut emit: impl FnMut(&str)) {
        if self.wall_ms_per_step.is_none() {
            for warning in &self.warnings {
                eprintln!("{warning}");
            }
            emit(&header);
        } else {
            emit(&header);
            for warning in &self.warnings {
                emit(warning);
            }
        }
    }
}

/// Report row: brick, ms per step, encoders per step.
#[cfg_attr(
    not(all(test, feature = "devtools")),
    expect(dead_code, reason = "read by the profile test (devtools)")
)]
pub(crate) struct ProfileRow {
    pub(crate) brick: Brick,
    pub(crate) ms_per_step: f64,
    union_ms_per_step: f64,
    overlap_ms_per_step: f64,
    pub(crate) invalid_pairs: u64,
    pub(crate) encoders_per_step: f64,
    pub(crate) dispatches_per_step: f64,
    pub(crate) stages: Vec<StageRow>,
}

#[cfg(test)]
impl ProfileRow {
    /// The percentage is a share of the encoder sum, even when bricks overlap.
    pub(super) fn step_line(&self, stages: bool, percent: f64) -> String {
        if self.invalid_pairs != 0 {
            return format!(
                "  {:24} {}  {:5.1} encoders/step  {:6.0} dispatches/step",
                self.brick.label(),
                timing(self.ms_per_step, self.invalid_pairs, "step"),
                self.encoders_per_step,
                self.dispatches_per_step
            );
        }
        format!(
            "  {:24} {:7.3} ms/step{}  {:5.1} %{}  {:5.1} encoders/step  {:6.0} dispatches/step",
            self.brick.label(),
            self.ms_per_step,
            self.occupancy_suffix(stages, 1.0, "step"),
            percent,
            if stages { " of sum" } else { "" },
            self.encoders_per_step,
            self.dispatches_per_step,
        )
    }

    /// Append to the original summed duration, retaining the old line prefix.
    pub(crate) fn occupancy_suffix(&self, stages: bool, steps_per_unit: f64, unit: &str) -> String {
        if !stages || self.invalid_pairs != 0 {
            return String::new();
        }
        format!(
            " (sum), union {:.6} ms/{unit}, overlap with other bricks {:.6} ms/{unit}",
            self.union_ms_per_step * steps_per_unit,
            self.overlap_ms_per_step * steps_per_unit,
        )
    }
}

/// Sub-step report, normalized over all completed steps (including those
/// that did not execute this stage). Dispatch counts need the decode counter.
#[cfg_attr(
    not(all(test, feature = "devtools")),
    expect(dead_code, reason = "read by the profile test (devtools)")
)]
pub(crate) struct StageRow {
    pub(crate) label: &'static str,
    pub(crate) ms_per_step: f64,
    overlaps: bool,
    pub(crate) invalid_pairs: u64,
    pub(crate) encoders_per_step: f64,
    pub(crate) dispatches_per_step: f64,
}

#[cfg(test)]
pub(crate) fn timing(ms: f64, invalid: u64, unit: &str) -> String {
    if invalid == 0 {
        format!("{ms:.3} ms/{unit}")
    } else {
        format!("unavailable (invalid_pairs={invalid})")
    }
}

#[cfg(test)]
impl StageRow {
    /// Formats a stage underneath its brick, using the actual completed-step
    /// to token ratio so a short final chunk is weighted correctly.
    pub(crate) fn per_token_line(&self, steps_per_token: f64) -> String {
        self.line(steps_per_token, "token")
    }

    pub(crate) fn line(&self, steps_per_unit: f64, unit: &str) -> String {
        format!(
            "    {:<32} {}, {:.2} encoders/step, {:.2} dispatches/step{}",
            self.label,
            timing(self.ms_per_step * steps_per_unit, self.invalid_pairs, unit),
            self.encoders_per_step,
            self.dispatches_per_step,
            if self.overlaps {
                " [overlaps another stage]"
            } else {
                ""
            },
        )
    }
}

impl ProfileTotals {
    /// Counts every completed encoder for its brick and stage. Invalid
    /// timestamps skip timing only, retaining encoder and dispatch counts.
    fn accumulate(&mut self, pair: &SamplePair, begin: u64, end: u64, stages: bool) {
        let slot = Brick::ALL
            .iter()
            .position(|b| *b == pair.brick)
            .unwrap_or(0);
        let stage = stages.then(|| {
            self.stages
                .iter()
                .position(|s| s.brick == pair.brick && s.label == pair.stage)
                .unwrap_or_else(|| {
                    self.stages.push(StageTotal {
                        brick: pair.brick,
                        label: pair.stage,
                        ns: 0,
                        overlaps: false,
                        invalid_pairs: 0,
                        encoders: 0,
                        dispatches: 0,
                    });
                    self.stages.len() - 1
                })
        });
        let ns = self.intervals.record(slot, stage, begin, end);
        self.invalid_pairs += u64::from(ns == 0);
        self.invalid_by_brick[slot] += u64::from(ns == 0);
        self.total_ns[slot] += ns;
        self.encoders[slot] += 1;
        self.brick_dispatches[slot] += pair.dispatches;
        if let Some(index) = stage {
            let stage = &mut self.stages[index];
            stage.ns += ns;
            stage.invalid_pairs += u64::from(ns == 0);
            stage.encoders += 1;
            stage.dispatches += pair.dispatches;
        }
    }

    fn finish_step(&mut self, dispatches: u64) {
        self.wall_ns += self.intervals.finish(&mut self.occupancy, |index| {
            self.stages[index].overlaps = true;
        });
        self.steps += 1;
        self.dispatches += dispatches;
    }

    fn wall_ms_per_step(&self) -> f64 {
        self.wall_ns as f64 / 1e6 / self.steps.max(1) as f64
    }

    /// Compare the sum of unions to the wall so overlap within a single
    /// brick cannot also trigger the step warning.
    fn overlap_warnings(&self) -> Vec<String> {
        let ms = |ns: u128| ns as f64 / 1e6 / self.steps.max(1) as f64;
        let mut warnings = Vec::new();
        let mut union_sum_ns = 0;
        for (i, brick) in Brick::ALL.iter().enumerate() {
            let sum_ns = self.total_ns[i];
            let union_ns = self.occupancy[i].union_ns;
            union_sum_ns += union_ns;
            if exceeds_overlap_tolerance(sum_ns, union_ns, self.steps) {
                warnings.push(format!(
                    "warning: {} summed > union: encoders overlap, use union ({:.6} ms/step > {:.6} ms/step)",
                    brick.label(),
                    ms(sum_ns),
                    ms(union_ns),
                ));
            }
        }
        if exceeds_overlap_tolerance(union_sum_ns, self.wall_ns, self.steps) {
            warnings.push(format!(
                "warning: sum of brick unions > step wall: bricks overlap, use step wall ({:.6} ms/step > {:.6} ms/step)",
                ms(union_sum_ns),
                ms(self.wall_ns),
            ));
        }
        warnings
    }

    /// Normalizes brick and stage totals with the same denominator.
    fn report(&self, stages: bool) -> ProfileReport {
        let steps = self.steps.max(1) as f64;
        let rows: Vec<_> = Brick::ALL
            .iter()
            .enumerate()
            .map(|(i, &brick)| ProfileRow {
                brick,
                invalid_pairs: self.invalid_by_brick[i],
                ms_per_step: self.total_ns[i] as f64 / 1e6 / steps,
                union_ms_per_step: self.occupancy[i].union_ns as f64 / 1e6 / steps,
                overlap_ms_per_step: self.occupancy[i].overlap_ns as f64 / 1e6 / steps,
                encoders_per_step: self.encoders[i] as f64 / steps,
                dispatches_per_step: self.brick_dispatches[i] as f64 / steps,
                stages: self
                    .stages
                    .iter()
                    .filter(|s| s.brick == brick)
                    .map(|s| StageRow {
                        label: s.label,
                        invalid_pairs: s.invalid_pairs,
                        ms_per_step: s.ns as f64 / 1e6 / steps,
                        overlaps: s.overlaps,
                        encoders_per_step: s.encoders as f64 / steps,
                        dispatches_per_step: s.dispatches as f64 / steps,
                    })
                    .collect(),
            })
            .collect();
        let mut warnings = Vec::new();
        if self.invalid_pairs > 0 {
            warnings.push(format!(
                "Flash-Next profile: {} invalid timestamp pairs skipped",
                self.invalid_pairs
            ));
        }
        if stages {
            warnings.extend(self.overlap_warnings());
        }
        ProfileReport {
            sum_ms_per_step: rows.iter().map(|row| row.ms_per_step).sum(),
            rows,
            dispatches_per_step: self.dispatches as f64 / steps,
            wall_ms_per_step: stages.then(|| self.wall_ms_per_step()),
            warnings,
        }
    }
}

impl StepProfiler {
    /// Allocates the timestamp counter buffers.
    ///
    /// # Errors
    ///
    /// Returns an error if the device exposes no timestamp counters.
    pub(crate) fn new(device: &Device) -> Result<Self> {
        let stages =
            crate::runtime_flags::env_var("SARAGOSSA_FLASH_NEXT_PROFILE").as_deref() == Some("2");
        let capacity = if stages { STAGE_SAMPLES } else { SAMPLES };
        let set = crate::metal_backend::device_counter_sets(device)
            .into_iter()
            .find(|set| set.name().to_ascii_lowercase().contains("timestamp"))
            .ok_or_else(|| InferError::Metal("no GPU timestamp counter".to_string()))?;
        let descriptor = CounterSampleBufferDescriptor::new();
        descriptor.set_counter_set(&set);
        descriptor.set_sample_count(capacity.min(COUNTER_BUFFER_SAMPLES) as u64);
        descriptor.set_storage_mode(MTLStorageMode::Shared);
        // NOTE: Mode 1 keeps its single 2048-sample buffer; mode 2 needs eight
        // buffers because its full capacity exceeds Metal's per-buffer limit.
        let mut samples = Vec::new();
        for _ in (0..capacity).step_by(COUNTER_BUFFER_SAMPLES) {
            samples.push(
                device
                    .new_counter_sample_buffer_with_descriptor(&descriptor)
                    .map_err(|e| InferError::Metal(format!("MTLCounterSampleBuffer : {e}")))?,
            );
        }
        Ok(Self {
            samples,
            capacity,
            stages,
            next: 0,
            pairs: Vec::new(),
            totals: ProfileTotals::default(),
            step_dispatch_start: 0,
            open_pair: None,
            #[cfg(test)]
            fail_next_readback: false,
        })
    }

    /// Whether this profiler splits bricks into labelled sub-steps.
    pub(crate) fn stages_enabled(&self) -> bool {
        self.stages
    }

    /// Number of completed steps, including single-token tail replays.
    #[cfg_attr(
        not(all(test, feature = "devtools")),
        expect(dead_code, reason = "read by the profile test (devtools)")
    )]
    pub(crate) fn steps(&self) -> u64 {
        self.totals.steps
    }

    #[cfg(all(test, feature = "devtools"))]
    pub(crate) fn valid_pairs(&self) -> u64 {
        self.totals.encoders.iter().sum::<u64>() - self.totals.invalid_pairs
    }

    /// Diagnostics must not compare ratios from incomplete GPU timings.
    #[cfg(test)]
    pub(crate) fn invalid_pairs(&self) -> u64 {
        self.totals.invalid_pairs
    }

    /// Descriptor of an encoder of `brick`, sampled at start and end.
    ///
    /// # Errors
    ///
    /// Returns an error if the step sample buffer is full.
    pub(crate) fn pass_descriptor(
        &mut self,
        brick: Brick,
        stage: &'static str,
    ) -> Result<ComputePassDescriptor> {
        if self.next + 2 > self.capacity {
            return Err(InferError::Metal(
                "Flash-Next profile: buffer full".to_string(),
            ));
        }
        // NOTE: Both the cursor and buffer size are even, so an encoder's
        // timestamp pair always fits in the same counter sample buffer.
        let buffer_index = self.next / COUNTER_BUFFER_SAMPLES;
        let sample_index = self.next % COUNTER_BUFFER_SAMPLES;
        let attachment = metal::ComputePassSampleBufferAttachmentDescriptor::new();
        attachment.set_sample_buffer(&self.samples[buffer_index]);
        attachment.set_start_of_encoder_sample_index(sample_index as u64);
        attachment.set_end_of_encoder_sample_index(sample_index as u64 + 1);
        let descriptor = ComputePassDescriptor::new().to_owned();
        descriptor
            .sample_buffer_attachments()
            .set_object_at(0, Some(&attachment));
        self.close_pair();
        self.open_pair = Some((
            self.pairs.len(),
            crate::metal_backend::decode_profile_thread_dispatches(),
        ));
        self.pairs.push(SamplePair {
            brick,
            stage,
            start: self.next,
            dispatches: 0,
        });
        self.next += 2;
        Ok(descriptor)
    }

    /// Attributes dispatches to the same pair that supplies the GPU time.
    fn close_pair(&mut self) {
        if let Some((index, since)) = self.open_pair.take() {
            self.pairs[index].dispatches +=
                crate::metal_backend::decode_profile_thread_dispatches().saturating_sub(since);
        }
    }

    /// Start of a step: reads the dispatch counter.
    pub(crate) fn begin_step(&mut self) {
        debug_assert!(self.next == 0 && self.pairs.is_empty() && self.open_pair.is_none());
        self.step_dispatch_start = crate::metal_backend::decode_profile_thread_dispatches();
    }

    /// Discards an incomplete step without losing earlier measurements.
    pub(crate) fn abort_step(&mut self) {
        self.open_pair = None;
        self.pairs.clear();
        self.next = 0;
    }

    /// Accumulates the finished step (after waiting for the command buffer).
    ///
    /// # Errors
    ///
    /// Returns an error if the command is incomplete or counter resolution fails.
    pub(crate) fn end_step(&mut self, command: &CommandBufferRef) -> Result<()> {
        self.close_pair();
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_readback) {
            return Err(InferError::Metal(
                "injected counter readback failure".into(),
            ));
        }
        let timestamps =
            step_timestamps(command.status(), self.next, self.pairs.len(), |i, range| {
                resolve_timestamps(&self.samples[i], range)
            })?;
        #[cfg(test)]
        if self.stages {
            // Only match adjacent stages in this chunk and layer. Keep the
            // original additive report and all encoder boundaries intact.
            for group in self.pairs.windows(3) {
                if group.iter().all(|p| p.brick == Brick::Moe)
                    && group[0].stage == "gate/up"
                    && group[1].stage == "down"
                    && group[2].stage == "shared expert"
                {
                    self.totals.moe.record(
                        group[0].window(&timestamps),
                        group[1].window(&timestamps),
                        group[2].window(&timestamps),
                    );
                }
            }
        }
        for pair in &self.pairs {
            let (begin, end) = pair.window(&timestamps);
            self.totals.accumulate(pair, begin, end, self.stages);
        }
        self.totals.finish_step(
            crate::metal_backend::decode_profile_thread_dispatches()
                .saturating_sub(self.step_dispatch_start),
        );
        self.pairs.clear();
        self.next = 0;
        Ok(())
    }

    /// Return per-brick timings, dispatches per step (0 without
    /// `SARAGOSSA_RUST_DECODE_PROFILE=1`) and diagnostics without printing.
    /// The caller prints warnings once per displayed measurement.
    #[cfg_attr(
        not(all(test, feature = "devtools")),
        expect(dead_code, reason = "read by the profile test (devtools)")
    )]
    pub(super) fn report(&self) -> ProfileReport {
        self.totals.report(self.stages)
    }

    #[cfg(test)]
    pub(crate) fn report_moe_windows(&self, tokens: usize) {
        let m = &self.totals.moe;
        if m.valid + m.skipped > 0 {
            let ms = |ns: u128| ns as f64 / 1e6 / tokens.max(1) as f64;
            println!(
                "moe_windows valid={} skipped={} ms/token gate_shared={:.5} down_shared={:.5} shared_outside={:.5} union={:.5}",
                m.valid, m.skipped, ms(m.gate_shared), ms(m.down_shared), ms(m.shared_outside), ms(m.union)
            );
        }
    }

    /// Resets the accumulators (e.g. after the context).
    #[cfg_attr(
        not(all(test, feature = "devtools")),
        expect(dead_code, reason = "read by the profile test (devtools)")
    )]
    pub(crate) fn clear(&mut self) {
        self.totals = ProfileTotals::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_hc_combine_waits_for_completion_across_counter_buffers() -> Result<()> {
        use MTLCommandBufferStatus::{Completed, Scheduled};

        // Brick and stage counts from a 2048-row chunk, then a full buffer,
        // the first pair in the next buffer and the full stage pool.
        for pairs in [163, 844, 924, 2048, 2049, STAGE_SAMPLES / 2] {
            let next = pairs * 2;
            let hc = SamplePair {
                brick: Brick::Hc,
                stage: "combine",
                start: next - 2,
                dispatches: 1,
            };
            let premature = |_, _| unreachable!("read counters before the last pair closed");
            assert!(step_timestamps(Scheduled, next, pairs, premature).is_err());
            assert!(step_timestamps(Completed, next, pairs - 1, premature).is_err());

            let timestamps = step_timestamps(Completed, next, pairs, |i, range| {
                assert_eq!(range.location, 0);
                let base = (i * COUNTER_BUFFER_SAMPLES) as u64;
                Ok((1..=range.length).map(|t| base + t).collect())
            })?;
            assert_eq!(timestamps.len(), next);
            let (begin, end) = hc.window(&timestamps);
            assert_eq!((begin, end), (next as u64 - 1, next as u64));
            let mut totals = ProfileTotals::default();
            totals.accumulate(&hc, begin, end, true);
            assert_eq!(totals.invalid_pairs, 0);
            assert_eq!(totals.stages[0].ns, 1);
        }
        Ok(())
    }

    #[test]
    fn moe_seg_cpu_overlapping_encoder_windows() {
        let mut m = MoeWindows::default();
        m.record((10, 50), (40, 70), (30, 80));
        assert_eq!((m.gate_shared, m.down_shared), (20, 30));
        assert_eq!((m.shared_outside, m.union), (10, 70));
        m.record((100, 110), (120, 130), (80, 90));
        assert_eq!((m.shared_outside, m.union), (20, 100));
        m.record((5, 6), (0, 7), (8, 9));
        assert_eq!((m.valid, m.skipped, m.union), (2, 1, 100));
    }

    #[test]
    fn step_reports_keep_legacy_sums_and_compare_sampled_spans_in_mode_two() {
        let pair = SamplePair {
            brick: Brick::Moe,
            stage: "combine",
            start: 0,
            dispatches: 1,
        };
        for stages in [false, true] {
            let mut totals = ProfileTotals::default();
            totals.accumulate(&pair, 1_000_000, 3_000_000, stages);
            totals.accumulate(&pair, 2_000_000, 4_000_000, stages);
            totals.finish_step(2);
            let report = totals.report(stages);
            assert_eq!(report.sum_ms_per_step, 4.0);
            let mut lines = Vec::new();
            report.print_header(
                format!(
                    "GPU {:.3} ms/step{}",
                    report.sum_ms_per_step,
                    report.sum_suffix()
                ),
                |line| lines.push(line.to_owned()),
            );
            let moe = report
                .rows
                .iter()
                .find(|row| row.brick == Brick::Moe)
                .expect("invariant: all bricks reported");
            let line = moe.step_line(stages, 100.0);
            if stages {
                assert_eq!(report.comparison_ms_per_step(), 3.0);
                assert_eq!(lines, [
                    "GPU 4.000 ms/step (sum)",
                    "warning: MoE (router included) summed > union: encoders overlap, use union (4.000000 ms/step > 3.000000 ms/step)",
                ]);
                assert!(line.contains("4.000 ms/step (sum), union 3.000000 ms/step"));
                assert!(line.contains("100.0 % of sum"));
            } else {
                assert_eq!(report.comparison_ms_per_step(), 4.0);
                assert_eq!(lines, ["GPU 4.000 ms/step"]);
                assert_eq!(
                    line,
                    "  MoE (router included)      4.000 ms/step  100.0 %    2.0 encoders/step       2 dispatches/step"
                );
            }
        }
    }

    #[test]
    fn overlap_warnings_distinguish_encoder_sums_from_brick_unions() {
        let mut totals = ProfileTotals::default();
        let pair = |brick, stage| SamplePair {
            brick,
            stage,
            start: 0,
            dispatches: 1,
        };
        let moe = pair(Brick::Moe, "gate/up");
        let shared = pair(Brick::Moe, "shared expert");
        let hc = pair(Brick::Hc, "mix");
        for _ in 0..2 {
            totals.accumulate(&moe, 1_000, 101_000, true);
            totals.accumulate(&shared, 81_000, 121_000, true);
            totals.finish_step(2);
        }
        let brick = "warning: MoE (router included) summed > union: encoders overlap, use union (0.140000 ms/step > 0.120000 ms/step)";
        assert_eq!(totals.overlap_warnings(), [brick]);

        totals.accumulate(&moe, 1_000, 101_000, true);
        totals.accumulate(&shared, 81_000, 121_000, true);
        totals.accumulate(&hc, 91_000, 151_000, true);
        totals.finish_step(3);
        assert_eq!(
            totals.overlap_warnings(),
            [
                brick,
                "warning: sum of brick unions > step wall: bricks overlap, use step wall (0.140000 ms/step > 0.130000 ms/step)",
            ]
        );
    }

    #[test]
    fn invalid_timestamps_skip_time_but_keep_encoders_and_dispatches() {
        for stages in [false, true] {
            let mut totals = ProfileTotals::default();
            let pair = SamplePair {
                brick: Brick::Moe,
                stage: "combine",
                start: 0,
                dispatches: 2,
            };
            for (begin, end) in [
                (0, 100),
                (100, 0),
                (0, 0),
                (u64::MAX, 100),
                (100, u64::MAX),
                (u64::MAX, u64::MAX),
                (100, 100),
                (100, 99),
            ] {
                totals.accumulate(&pair, begin, end, stages);
                assert_eq!(totals.total_ns.iter().sum::<u128>(), 0);
            }
            assert_eq!(totals.invalid_pairs, 8);
            assert_eq!(totals.encoders.iter().sum::<u64>(), 8);
            assert_eq!(totals.brick_dispatches.iter().sum::<u64>(), 16);
            totals.finish_step(16);
            assert_eq!(totals.wall_ms_per_step(), 0.0);
            assert!(totals.overlap_warnings().is_empty());
            totals.accumulate(&pair, 10, 2_000_010, stages);
            totals.finish_step(2);
            assert_eq!(totals.wall_ms_per_step(), 1.0);
            assert_eq!(totals.invalid_pairs, 8);
            let report = totals.report(stages);
            assert_eq!(
                report.warnings,
                ["Flash-Next profile: 8 invalid timestamp pairs skipped"]
            );
            let moe = report
                .rows
                .iter()
                .find(|row| row.brick == Brick::Moe)
                .expect("invariant: all bricks reported");
            assert_eq!(moe.invalid_pairs, 8);
            assert_eq!(moe.ms_per_step, 1.0);
            assert_eq!(moe.union_ms_per_step, 1.0);
            assert_eq!(moe.overlap_ms_per_step, 0.0);
            assert_eq!(moe.encoders_per_step, 4.5);
            assert_eq!(moe.dispatches_per_step, 9.0);
            if stages {
                assert_eq!(moe.stages.len(), 1);
                assert!(moe.stages[0]
                    .per_token_line(1.0)
                    .contains("unavailable (invalid_pairs=8)"));
                assert_eq!(moe.stages[0].ms_per_step, 1.0);
                assert!(!moe.stages[0].overlaps);
                assert_eq!(moe.stages[0].encoders_per_step, 4.5);
                assert_eq!(moe.stages[0].dispatches_per_step, 9.0);
            } else {
                assert!(moe.stages.is_empty());
            }
        }
    }

    /// Repeated labels, invalid timestamps and distinct bricks must use the
    /// same samples and denominator in the nested report, without a GPU.
    #[test]
    fn stages_sum_to_bricks_and_format_per_token() {
        let mut totals = ProfileTotals::default();
        let mut bricks_only = ProfileTotals::default();
        for (brick, stage, begin, end, dispatches) in [
            (Brick::Moe, "router/top-k", 10, 2_000_010, 2),
            (Brick::Moe, "grouping/offsets", 10, 1_000_010, 6),
            (Brick::Moe, "gate/up", 10, 2_000_010, 1),
            (Brick::Moe, "down", 10, 1_000_010, 1),
            (Brick::Moe, "shared expert", 10, 2_000_010, 5),
            (Brick::Moe, "combine", 20, 1_000_020, 2),
            (Brick::Moe, "router/top-k", 30, 4_000_030, 2),
            (Brick::Moe, "combine", u64::MAX, u64::MAX, 2),
            (Brick::Hc, "combine", 40, 2_000_040, 3),
        ] {
            let pair = SamplePair {
                brick,
                stage,
                start: 0,
                dispatches,
            };
            totals.accumulate(&pair, begin, end, true);
            bricks_only.accumulate(&pair, begin, end, false);
        }
        totals.finish_step(24);
        totals.finish_step(0);
        bricks_only.finish_step(24);
        bricks_only.finish_step(0);
        let report = totals.report(true);
        assert_eq!(report.dispatches_per_step, 12.0);
        for (row, old) in report.rows.iter().zip(bricks_only.report(false).rows) {
            assert_eq!(row.ms_per_step, old.ms_per_step);
            assert_eq!(row.union_ms_per_step, old.union_ms_per_step);
            assert_eq!(row.overlap_ms_per_step, old.overlap_ms_per_step);
            assert_eq!(row.encoders_per_step, old.encoders_per_step);
            assert_eq!(row.dispatches_per_step, old.dispatches_per_step);
            assert!(old.stages.is_empty());
            assert_eq!(
                row.ms_per_step,
                row.stages.iter().map(|s| s.ms_per_step).sum::<f64>()
            );
            assert_eq!(
                row.encoders_per_step,
                row.stages.iter().map(|s| s.encoders_per_step).sum::<f64>()
            );
            assert_eq!(
                row.dispatches_per_step,
                row.stages
                    .iter()
                    .map(|s| s.dispatches_per_step)
                    .sum::<f64>()
            );
        }
        let moe = report
            .rows
            .iter()
            .find(|r| r.brick == Brick::Moe)
            .expect("invariant: all bricks reported");
        assert_eq!(
            moe.stages
                .iter()
                .map(|stage| stage.label)
                .collect::<Vec<_>>(),
            [
                "router/top-k",
                "grouping/offsets",
                "gate/up",
                "down",
                "shared expert",
                "combine",
            ]
        );
        assert_eq!(moe.stages[0].ms_per_step, 3.0);
        assert_eq!(moe.union_ms_per_step, 2.00001);
        assert_eq!(moe.overlap_ms_per_step, 1.0);
        assert_eq!(
            moe.stages[0].per_token_line(0.25),
            format!(
                "    {:<32} 0.750 ms/token, 1.00 encoders/step, 2.00 dispatches/step [overlaps another stage]",
                "router/top-k"
            )
        );
    }

    #[test]
    fn report_weights_each_completed_step_and_disambiguates_stage_labels() {
        let mut totals = ProfileTotals::default();
        let moe = SamplePair {
            brick: Brick::Moe,
            stage: "combine",
            start: 0,
            dispatches: 1,
        };
        let hc = SamplePair {
            brick: Brick::Hc,
            ..moe
        };
        let down = SamplePair {
            stage: "down",
            ..moe
        };
        totals.accumulate(&moe, 3_000_000, 6_000_000, true);
        totals.accumulate(&hc, 5_000_000, 7_000_000, true);
        totals.accumulate(&down, 1_000_000, 3_000_000, true);
        totals.finish_step(3);
        // A short final step must not charge the gap since the previous step.
        totals.accumulate(&moe, 20_000_000, 22_000_000, true);
        totals.finish_step(1);
        assert_eq!(totals.wall_ms_per_step(), 4.0);
        let report = totals.report(true);
        let row = |brick| {
            report
                .rows
                .iter()
                .find(|r| r.brick == brick)
                .expect("invariant: all bricks reported")
        };
        let moe = row(Brick::Moe);
        assert_eq!(moe.ms_per_step, 3.5);
        assert_eq!(
            moe.occupancy_suffix(true, 0.25, "token"),
            " (sum), union 0.875000 ms/token, overlap with other bricks 0.125000 ms/token"
        );
        assert!(moe.occupancy_suffix(false, 0.25, "token").is_empty());
        assert!(moe.stages[0].overlaps);
        assert!(row(Brick::Hc).stages[0].overlaps);
        assert_eq!(
            moe.stages[1].per_token_line(0.25),
            format!(
                "    {:<32} 0.250 ms/token, 0.50 encoders/step, 0.50 dispatches/step",
                "down"
            )
        );
    }
}
