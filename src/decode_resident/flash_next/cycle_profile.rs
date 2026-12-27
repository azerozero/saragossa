//! DFlash wall-clock scopes, separate from the target's GPU brick profiler.
//!
//! The ordinary path monomorphizes with `()`: no clocks, allocations, counter
//! reads or additional synchronization. Only the generation entry point checks
//! the profiling switch. Sync/readback scopes are subsets of the four phases.

use metal::CommandBufferRef;

use crate::{chrome_trace::flash::Stage, Result};

pub(super) trait CycleProfile: Sized {
    #[inline]
    fn begin_verify(&mut self, _recorded: Option<std::time::Duration>) {}

    #[inline]
    fn span<T>(&mut self, _label: &'static str, run: impl FnOnce(&mut Self) -> T) -> T {
        run(self)
    }

    #[inline]
    fn submit<O: crate::metal_backend::observer::Observer>(
        &mut self,
        _label: &'static str,
        command: &CommandBufferRef,
        trace: Stage,
    ) -> Result<()> {
        O::submit(command, trace)
    }

    #[inline]
    fn cycle<T>(&mut self, run: impl FnOnce(&mut Self) -> T) -> T {
        run(self)
    }

    #[inline]
    fn verify_rows(&mut self, _rows: usize) {}

    #[inline]
    fn report(&self) {}
}

impl CycleProfile for () {}

#[cfg(feature = "devtools")]
mod enabled {
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    use super::*;

    #[derive(Clone, Copy, Default)]
    struct Measurement {
        wall: Duration,
        gpu_ns: u64,
        calls: usize,
    }

    #[derive(Default)]
    struct Cycle {
        rows: usize,
        wall: Duration,
        spans: BTreeMap<&'static str, Measurement>,
        sync: BTreeMap<&'static str, Measurement>,
    }

    /// Retains samples until generation ends, so printing never stalls a cycle.
    #[derive(Default)]
    pub(in crate::decode_resident::flash_next) struct DFlashProfiler {
        current: Cycle,
        cycles: Vec<Cycle>,
    }

    #[cfg(test)]
    impl DFlashProfiler {
        pub(in crate::decode_resident::flash_next) fn proposal_gpu_ms(&self) -> f64 {
            let mut ns = 0;
            for cycle in &self.cycles {
                // A terminal anchor without any mask rows needs no proposal.
                if let Some(sample) = cycle.sync.get("propose") {
                    assert!(sample.gpu_ns > 0, "missing proposal GPU timestamps");
                    ns += sample.gpu_ns;
                }
            }
            ns as f64 / 1e6 / self.cycles.len() as f64
        }
    }

    impl Measurement {
        fn add(&mut self, other: Self) {
            self.wall += other.wall;
            self.gpu_ns += other.gpu_ns;
            self.calls += other.calls;
        }
    }

    impl Cycle {
        fn phase_ms(&self, label: &str) -> f64 {
            self.spans.get(label).map_or(0.0, |v| ms(v.wall))
        }

        fn readback(&self) -> Duration {
            self.spans
                .iter()
                .filter(|(label, _)| label.ends_with("_readback"))
                .map(|(_, v)| v.wall)
                .sum()
        }

        fn sync_total(&self) -> Measurement {
            let mut total = Measurement::default();
            for value in self.sync.values() {
                total.add(*value);
            }
            total
        }

        fn add(&mut self, other: &Self) {
            self.rows += other.rows;
            self.wall += other.wall;
            for (label, value) in &other.spans {
                self.spans.entry(label).or_default().add(*value);
            }
            for (label, value) in &other.sync {
                self.sync.entry(label).or_default().add(*value);
            }
        }

        fn fields(&self, divisor: f64) -> String {
            let sync = self.sync_total();
            let propose_gpu_ns = self.sync.get("propose").map_or(0, |v| v.gpu_ns);
            format!(
                "wall_ms={:.3} propose_ms={:.3} verify_ms={:.3} accept_rollback_ms={:.3} \
                 context_append_ms={:.3} sync_ms={:.3} readback_ms={:.3} \
                 command_buffers={:.2} waits={:.2} propose_gpu_ms={:.3}",
                ms(self.wall) / divisor,
                self.phase_ms("propose") / divisor,
                self.phase_ms("verify") / divisor,
                self.phase_ms("accept_rollback") / divisor,
                self.phase_ms("context_append") / divisor,
                ms(sync.wall) / divisor,
                ms(self.readback()) / divisor,
                sync.calls as f64 / divisor,
                sync.calls as f64 / divisor,
                propose_gpu_ns as f64 / 1e6 / divisor,
            )
        }
    }

    fn ms(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1e3
    }

    impl CycleProfile for DFlashProfiler {
        fn span<T>(&mut self, label: &'static str, run: impl FnOnce(&mut Self) -> T) -> T {
            let started = Instant::now();
            let result = run(self);
            let wall = started.elapsed();
            self.current
                .spans
                .entry(label)
                .or_default()
                .add(Measurement {
                    wall,
                    calls: 1,
                    ..Measurement::default()
                });
            result
        }

        fn submit<O: crate::metal_backend::observer::Observer>(
            &mut self,
            label: &'static str,
            command: &CommandBufferRef,
            trace: Stage,
        ) -> Result<()> {
            let started = Instant::now();
            let result = trace.submit(command, None);
            let wall = started.elapsed();
            // Each successful call submits one command buffer and waits once.
            // Read the completed buffer's timestamps without adding a wait.
            if result.is_ok() {
                self.current
                    .sync
                    .entry(label)
                    .or_default()
                    .add(Measurement {
                        wall,
                        gpu_ns: crate::metal_backend::command_buffer_gpu_ns(command),
                        calls: 1,
                    });
            }
            result
        }

        fn cycle<T>(&mut self, run: impl FnOnce(&mut Self) -> T) -> T {
            let started = Instant::now();
            let result = run(self);
            self.current.wall = started.elapsed();
            self.cycles.push(std::mem::take(&mut self.current));
            result
        }

        fn verify_rows(&mut self, rows: usize) {
            self.current.rows = rows;
        }

        fn report(&self) {
            stderrln!(
                "dflash_profile mode=resident cycles={} \
                 (prefill/first step excluded; sync/readback included in phases; \
                 sync includes commit, wait and any thermal/duty pacing)",
                self.cycles.len(),
            );
            let mut total = Cycle::default();
            for (index, cycle) in self.cycles.iter().enumerate() {
                stderrln!(
                    "dflash_cycle cycle={} rows={} {}",
                    index + 1,
                    cycle.rows,
                    cycle.fields(1.0),
                );
                total.add(cycle);
            }
            let count = self.cycles.len().max(1) as f64;
            stderrln!(
                "dflash_profile mean_per_cycle rows={:.2} {}",
                total.rows as f64 / count,
                total.fields(count),
            );
            for (label, value) in &total.sync {
                stderrln!(
                    "dflash_profile point={label}_sync calls_per_cycle={:.2} \
                     wall_ms_per_cycle={:.3} gpu_ms_per_cycle={:.3}",
                    value.calls as f64 / count,
                    ms(value.wall) / count,
                    value.gpu_ns as f64 / 1e6 / count,
                );
            }
            for (label, value) in &total.spans {
                if label.ends_with("_readback") {
                    stderrln!(
                        "dflash_profile point={label} calls_per_cycle={:.2} wall_ms_per_cycle={:.3}",
                        value.calls as f64 / count,
                        ms(value.wall) / count,
                    );
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn cycle_records_width_after_proposal() {
            let mut profile = DFlashProfiler::default();
            for rows in [8, 4, 1] {
                profile.cycle(|p| {
                    p.span("propose", |_| ());
                    p.verify_rows(rows);
                });
            }
            assert_eq!(
                profile.cycles.iter().map(|c| c.rows).collect::<Vec<_>>(),
                [8, 4, 1]
            );
        }

        #[test]
        fn aggregates_short_cycles_and_nested_points_without_double_counting() {
            let mut total = Cycle::default();
            for rows in [8, 1] {
                let mut cycle = Cycle {
                    rows,
                    wall: Duration::from_millis(10),
                    ..Cycle::default()
                };
                cycle.spans.insert(
                    "verify",
                    Measurement {
                        wall: Duration::from_millis(6),
                        calls: 1,
                        ..Measurement::default()
                    },
                );
                cycle.spans.insert(
                    "target_readback",
                    Measurement {
                        wall: Duration::from_millis(1),
                        calls: 1,
                        ..Measurement::default()
                    },
                );
                cycle.sync.insert(
                    "verify",
                    Measurement {
                        wall: Duration::from_millis(4),
                        gpu_ns: 3_000_000,
                        calls: 1,
                    },
                );
                total.add(&cycle);
            }
            assert_eq!(total.rows, 9);
            assert_eq!(total.wall, Duration::from_millis(20));
            assert_eq!(total.phase_ms("verify"), 12.0);
            assert_eq!(total.readback(), Duration::from_millis(2));
            assert_eq!(total.sync_total().calls, 2);
            assert_eq!(total.sync_total().gpu_ns, 6_000_000);
            assert!(total.fields(2.0).contains("verify_ms=6.000"));
            assert!(total
                .fields(2.0)
                .contains("command_buffers=1.00 waits=1.00"));
        }

        #[test]
        fn disabled_scopes_execute_once_and_return_errors_unchanged() {
            let mut calls = 0;
            let result: std::result::Result<(), &str> = ().cycle(|p| {
                p.span("propose", |_| {
                    calls += 1;
                    Err("encoding failed")
                })
            });
            assert_eq!(calls, 1);
            assert_eq!(result, Err("encoding failed"));
        }
    }
}

#[cfg(feature = "devtools")]
pub(super) use enabled::DFlashProfiler;
