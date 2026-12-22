//! GPU profile of Flash-Next (`devtools`, `SARAGOSSA_FLASH_NEXT_PROFILE=1|2`).
//!
//! Each brick (mode 1) or sub-step (mode 2) has its own encoder, sampled at
//! its start and end: GPU time accumulated over the steps. Encoder boundaries
//! add overhead: the profiled total exceeds the time of a normal step, and
//! the split between bricks stays the useful information.
//!
//! Mode 2 names stages for row prefill, resident decode and verification.
//! One verification call counts as one step, regardless of its row count.

use metal::{
    Buffer, CommandBufferRef, ComputePassDescriptor, CounterSampleBuffer,
    CounterSampleBufferDescriptor, Device, MTLResourceOptions, MTLStorageMode, NSRange,
};

use super::encoders::Brick;
use crate::metal_backend::read_u32_buffer;
use crate::{InferError, Result};

/// Samples per step: 2 per encoder, ~8 encoders per layer.
const SAMPLES: usize = 2048;

/// Two samples per sub-step encoder, including repeated sparse attention
/// passes. This leaves room for 16,384 encoders per chunk; larger diagnostic
/// chunks still fail explicitly rather than dropping samples.
const STAGE_SAMPLES: usize = 32768;

/// Metal limits each counter sample buffer to 32 KiB: 4096 u64 timestamps.
/// Pool these buffers so stage profiling keeps its per-chunk capacity.
const COUNTER_BUFFER_SAMPLES: usize = 4096;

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
    resolved: Buffer,
    capacity: usize,
    stages: bool,
    next: usize,
    pairs: Vec<SamplePair>,
    totals: ProfileTotals,
    step_dispatch_start: u64,
    /// Pair index and dispatch counter at the last encoder boundary.
    open_pair: Option<(usize, u64)>,
}

/// One encoder's timestamps and dispatch count, committed only at `end_step`.
struct SamplePair {
    brick: Brick,
    stage: &'static str,
    start: usize,
    dispatches: u64,
}

/// CPU-only accumulation shared by the GPU readback and the report test.
#[derive(Default)]
struct ProfileTotals {
    total_ns: [u128; Brick::ALL.len()],
    encoders: [u64; Brick::ALL.len()],
    steps: u64,
    dispatches: u64,
    invalid_pairs: u64,
    brick_dispatches: [u64; Brick::ALL.len()],
    stages: Vec<StageTotal>,
    #[cfg(test)]
    moe: MoeWindows,
}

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
    encoders: u64,
    dispatches: u64,
}

/// Report row: brick, ms per step, encoders per step.
#[cfg_attr(
    not(all(test, feature = "devtools")),
    expect(dead_code, reason = "read by the profile test (devtools)")
)]
pub(crate) struct ProfileRow {
    pub(crate) brick: Brick,
    pub(crate) ms_per_step: f64,
    pub(crate) encoders_per_step: f64,
    pub(crate) dispatches_per_step: f64,
    pub(crate) stages: Vec<StageRow>,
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
    pub(crate) encoders_per_step: f64,
    pub(crate) dispatches_per_step: f64,
}

impl StageRow {
    /// Formats a stage underneath its brick, using the actual completed-step
    /// to token ratio so a short final chunk is weighted correctly.
    #[cfg_attr(
        not(all(test, feature = "devtools")),
        expect(dead_code, reason = "read by the profile test (devtools)")
    )]
    pub(crate) fn per_token_line(&self, steps_per_token: f64) -> String {
        format!(
            "    {:<32} {:.3} ms/token, {:.2} encoders/step, {:.2} dispatches/step",
            self.label,
            self.ms_per_step * steps_per_token,
            self.encoders_per_step,
            self.dispatches_per_step,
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
        let valid = valid_window(begin, end);
        let ns = if valid { u128::from(end - begin) } else { 0 };
        self.invalid_pairs += u64::from(!valid);
        self.total_ns[slot] += ns;
        self.encoders[slot] += 1;
        self.brick_dispatches[slot] += pair.dispatches;
        if stages {
            let index = self
                .stages
                .iter()
                .position(|s| s.brick == pair.brick && s.label == pair.stage)
                .unwrap_or_else(|| {
                    self.stages.push(StageTotal {
                        brick: pair.brick,
                        label: pair.stage,
                        ns: 0,
                        encoders: 0,
                        dispatches: 0,
                    });
                    self.stages.len() - 1
                });
            let stage = &mut self.stages[index];
            stage.ns += ns;
            stage.encoders += 1;
            stage.dispatches += pair.dispatches;
        }
    }

    /// Normalizes brick and stage totals with the same denominator.
    fn report(&self) -> (Vec<ProfileRow>, f64) {
        let steps = self.steps.max(1) as f64;
        let rows = Brick::ALL
            .iter()
            .enumerate()
            .map(|(i, &brick)| ProfileRow {
                brick,
                ms_per_step: self.total_ns[i] as f64 / 1e6 / steps,
                encoders_per_step: self.encoders[i] as f64 / steps,
                dispatches_per_step: self.brick_dispatches[i] as f64 / steps,
                stages: self
                    .stages
                    .iter()
                    .filter(|s| s.brick == brick)
                    .map(|s| StageRow {
                        label: s.label,
                        ms_per_step: s.ns as f64 / 1e6 / steps,
                        encoders_per_step: s.encoders as f64 / steps,
                        dispatches_per_step: s.dispatches as f64 / steps,
                    })
                    .collect(),
            })
            .collect();
        (rows, self.dispatches as f64 / steps)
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
        let set = device
            .counter_sets()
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
        let resolved = device.new_buffer(
            (capacity * std::mem::size_of::<u64>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self {
            samples,
            resolved,
            capacity,
            stages,
            next: 0,
            pairs: Vec::new(),
            totals: ProfileTotals::default(),
            step_dispatch_start: 0,
            open_pair: None,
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
        self.step_dispatch_start = crate::metal_backend::decode_profile_thread_dispatches();
    }

    /// Abandons an unsubmitted step.
    pub(crate) fn abort_step(&mut self) {
        self.open_pair = None;
        self.pairs.clear();
        self.next = 0;
    }

    /// Encodes the counter resolution after the compute encoders.
    pub(crate) fn encode_resolve(&self, command_buffer: &CommandBufferRef) {
        let blit = command_buffer.new_blit_command_encoder();
        // NOTE: Resolve into contiguous global sample slots so readback and
        // timestamp pairs retain their order across counter buffer boundaries.
        let mut start = 0;
        for samples in &self.samples {
            let count = (self.next - start).min(COUNTER_BUFFER_SAMPLES);
            blit.resolve_counters(
                samples,
                NSRange::new(0, count as u64),
                &self.resolved,
                (start * std::mem::size_of::<u64>()) as u64,
            );
            start += count;
            if start == self.next {
                break;
            }
        }
        blit.end_encoding();
    }

    /// Accumulates the finished step (after waiting for the command buffer).
    ///
    /// # Errors
    ///
    /// Returns an error if reading back the resolved buffer fails.
    pub(crate) fn end_step(&mut self) -> Result<()> {
        self.close_pair();
        let words = read_u32_buffer(&self.resolved, 2 * self.next)?;
        let at = |i: usize| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32);
        #[cfg(test)]
        if self.stages {
            // Only match adjacent stages in this chunk and layer. Keep the
            // original additive report and all encoder boundaries intact.
            let window = |p: &SamplePair| (at(p.start), at(p.start + 1));
            for group in self.pairs.windows(3) {
                if group.iter().all(|p| p.brick == Brick::Moe)
                    && group[0].stage == "gate/up"
                    && group[1].stage == "down"
                    && group[2].stage == "shared expert"
                {
                    self.totals
                        .moe
                        .record(window(&group[0]), window(&group[1]), window(&group[2]));
                }
            }
        }
        for pair in &self.pairs {
            self.totals
                .accumulate(pair, at(pair.start), at(pair.start + 1), self.stages);
        }
        self.totals.dispatches += crate::metal_backend::decode_profile_thread_dispatches()
            .saturating_sub(self.step_dispatch_start);
        self.pairs.clear();
        self.next = 0;
        self.totals.steps += 1;
        Ok(())
    }

    /// Report per brick (ms per step) and dispatches per step (0 without
    /// `SARAGOSSA_RUST_DECODE_PROFILE=1`).
    #[cfg_attr(
        not(all(test, feature = "devtools")),
        expect(dead_code, reason = "read by the profile test (devtools)")
    )]
    pub(crate) fn report(&self) -> (Vec<ProfileRow>, f64) {
        if self.totals.invalid_pairs > 0 {
            eprintln!(
                "Flash-Next profile: {} invalid timestamp pairs skipped",
                self.totals.invalid_pairs
            );
        }
        self.totals.report()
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
            totals.accumulate(&pair, 10, 2_000_010, stages);
            totals.steps = 2;
            assert_eq!(totals.invalid_pairs, 8);
            let (rows, _) = totals.report();
            let moe = rows
                .iter()
                .find(|row| row.brick == Brick::Moe)
                .expect("invariant: all bricks reported");
            assert_eq!(moe.ms_per_step, 1.0);
            assert_eq!(moe.encoders_per_step, 4.5);
            assert_eq!(moe.dispatches_per_step, 9.0);
            if stages {
                assert_eq!(moe.stages.len(), 1);
                assert_eq!(moe.stages[0].ms_per_step, 1.0);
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
        totals.steps = 2;
        totals.dispatches = 24;
        bricks_only.steps = 2;
        let (rows, dispatches) = totals.report();
        assert_eq!(dispatches, 12.0);
        for (row, old) in rows.iter().zip(bricks_only.report().0) {
            assert_eq!(row.ms_per_step, old.ms_per_step);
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
        let moe = rows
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
        assert_eq!(
            moe.stages[0].per_token_line(0.25),
            format!(
                "    {:<32} 0.750 ms/token, 1.00 encoders/step, 2.00 dispatches/step",
                "router/top-k"
            )
        );
    }
}
