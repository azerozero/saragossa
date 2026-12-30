//! Streaming Chrome Trace events. Host and Metal clocks have independent
//! origins. Never infer a CPU/GPU gap from the two timelines.

use serde_json::json;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub(crate) mod intervals;
mod metadata;
#[cfg(gpu_metal)]
pub(crate) use metadata::declined;
pub(crate) mod paths;
#[cfg(test)]
pub(crate) mod warm;

const HOST: &str = "host Instant";
const GPU: &str = "Metal GPUStartTime";

// The command clock and calibrated counters differed by one 41.67 ns tick
// on M5 Max. Allow two ticks plus integer rounding, without extending
// the parent or admitting a wholly outside span.
const EDGE_TOLERANCE_NS: f64 = 85.0;

pub(crate) struct GpuSection {
    pub(crate) kernel: Option<String>,
    pub(crate) name: &'static str,
    pub(crate) layer: Option<usize>,
    pub(crate) launches: u64,
    pub(crate) paths: paths::Paths,
    pub(crate) start: u64,
    pub(crate) end: u64,
}

// A thread owns only its current writer's lanes. Exiting drops all of them.
// Track IDs, unlike thread-local lane indices, are unique throughout a file.
#[derive(Default)]
struct ThreadTracks {
    writer_id: usize,
    gpu_origin: Option<f64>,
    lanes: HashMap<(&'static str, &'static str), usize>,
}

thread_local! {
    static TRACKS: RefCell<ThreadTracks> = RefCell::default();
}

struct Writer {
    file: File,
    has_events: bool,
    host_origin: Instant,
    id: usize,
    next_tid: usize,
    snapshot: Option<metadata::Snapshot>,
}

impl Writer {
    fn create(path: &Path) -> io::Result<Self> {
        static NEXT_WRITER: AtomicUsize = AtomicUsize::new(1);
        let mut file = File::create(path)?;
        file.write_all(br#"{"traceEvents":[]}"#)?;
        Ok(Self {
            file,
            has_events: false,
            host_origin: Instant::now(),
            id: NEXT_WRITER.fetch_add(1, Ordering::Relaxed),
            next_tid: 1,
            snapshot: None,
        })
    }

    fn host(
        &mut self,
        stage: &str,
        lane: &'static str,
        start: Instant,
        elapsed: Duration,
    ) -> io::Result<()> {
        let Some(offset) = start.checked_duration_since(self.host_origin) else {
            return Ok(());
        };
        self.event(
            stage,
            HOST,
            lane,
            offset.as_secs_f64(),
            elapsed.as_secs_f64(),
            false,
        )
    }

    #[cfg(test)]
    fn gpu(&mut self, stage: &'static str, start: f64, end: f64) -> io::Result<()> {
        self.command(stage, start, end, false)
    }

    fn command(
        &mut self,
        stage: &'static str,
        start: f64,
        end: f64,
        sections: bool,
    ) -> io::Result<()> {
        if !start.is_finite() || !end.is_finite() || start <= 0.0 || end <= start {
            if sections {
                let bytes = serde_json::to_vec(&json!({"ph":"i", "s":"p", "pid":2, "tid":0,
                    "ts":0, "name":"GPU section error", "cat":stage}))?;
                return self.append(bytes);
            }
            return Ok(());
        }
        self.event(stage, GPU, stage, start, end - start, sections)
    }

    fn event(
        &mut self,
        stage: &str,
        clock: &'static str,
        lane: &'static str,
        start: f64,
        dur: f64,
        sections: bool,
    ) -> io::Result<()> {
        let dur = dur * 1e6;
        if dur <= 0.0 || !dur.is_finite() {
            return Ok(());
        }
        let thread = std::thread::current().id();
        let pid = if clock == HOST { 1 } else { 2 };
        let label = if clock == HOST {
            HOST.to_owned()
        } else {
            format!("{GPU} {thread:?}")
        };
        let next = self.next_tid;
        let Some((ts, tid)) = TRACKS.with_borrow_mut(|tracks| {
            if tracks.writer_id != self.id {
                *tracks = ThreadTracks {
                    writer_id: self.id,
                    ..Default::default()
                };
            }
            // Completions are ordered only within a submitting thread.
            let ts = if clock == GPU {
                (start - *tracks.gpu_origin.get_or_insert(start)) * 1e6
            } else {
                start * 1e6
            };
            if ts < 0.0 || !ts.is_finite() {
                return None;
            }
            let tid = *tracks.lanes.entry((clock, lane)).or_insert(next);
            Some((ts, tid))
        }) else {
            return Ok(());
        };
        let mut bytes = Vec::new();
        if tid == next {
            self.next_tid += 1;
            serde_json::to_writer(
                &mut bytes,
                &json!({
                    "ph":"M", "pid":pid, "tid":tid, "name":"thread_name",
                    "args":{"name":format!("{lane} [{label}] {thread:?}")}
                }),
            )?;
            bytes.push(b',');
        }
        serde_json::to_writer(
            &mut bytes,
            &json!({
                "ph":"X", "pid":pid, "tid":tid, "name":stage, "cat":lane,
                "ts":ts, "dur":dur, "args":{"clock":label, "sections_requested":sections}
            }),
        )?;
        self.append(bytes)
    }

    fn gpu_sections(
        &mut self,
        stage: &'static str,
        (start, end): (f64, f64),
        mode: &str,
        reserved: usize,
        dropped: usize,
        mut sections: impl Iterator<Item = Option<GpuSection>>,
    ) -> io::Result<()> {
        // Use the completed parent on this thread. Counter nanoseconds and
        // GPUStartTime do not necessarily share an epoch.
        let parent = TRACKS.with_borrow(|tracks| {
            (tracks.writer_id == self.id).then_some(())?;
            Some((tracks.gpu_origin?, *tracks.lanes.get(&(GPU, stage))?))
        });
        let (origin, tid) = parent.unwrap_or_default();
        let mut ts = (start - origin) * 1e6;
        let duration = (end - start) * 1e6;
        let cause = if parent.is_none() {
            Some("missing parent lane")
        } else if !ts.is_finite() || ts < 0.0 || !duration.is_finite() || duration <= 0.0 {
            Some("invalid parent time")
        } else {
            None
        };
        if cause.is_some() {
            ts = 0.0;
        }
        let mut bytes = Vec::new();
        let mut first = None;
        let mut measured: Vec<GpuSection> = Vec::new();
        let mut dispatches = Vec::new();
        // Reservations are independent of the number of results returned by
        // Metal. An empty readback must still produce a failed summary.
        let expected = reserved.checked_add(dropped).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "GPU section count overflow")
        })?;
        let (mut invalid, mut clipped, mut unresolved) = (0, 0, 0);
        let duration_ns = duration * 1e3;
        for index in 0..reserved {
            let Some(sample) = sections.next() else {
                unresolved = reserved - index;
                break;
            };
            let Some(mut section) = sample else {
                invalid += 1;
                continue;
            };
            if cause.is_some() || section.end <= section.start {
                invalid += 1;
                continue;
            }
            // A missing first sample cannot be replaced by a later one.
            if index == 0 {
                first = Some(section.start);
            }
            let Some(base) = first else {
                clipped += 1;
                continue;
            };
            let Some(offset) = section.start.checked_sub(base) else {
                clipped += 1;
                continue;
            };
            let extent = section.end - base;
            let mut args = section.paths.args(section.layer, section.launches, mode);
            if extent as f64 > duration_ns {
                let limit = duration_ns.floor() as u64;
                if extent as f64 - duration_ns > EDGE_TOLERANCE_NS || offset >= limit {
                    clipped += 1;
                    continue;
                }
                // Use the same adjusted end for the slice, union and gaps.
                args["end_adjustment_ns"] = json!(extent - limit);
                section.end = base + limit;
            }
            let ns = section.end - section.start;
            if let Some(kernel) = section.kernel.take() {
                let name = section.name;
                let layer = section.layer;
                // A section is the envelope of its launches. Only the children
                // consume samples, including when a section contains one kernel.
                if let Some(group) = measured
                    .last_mut()
                    .filter(|previous| (previous.name, previous.layer) == (name, layer))
                {
                    group.start = group.start.min(section.start);
                    group.end = group.end.max(section.end);
                    group.launches += 1;
                } else {
                    measured.push(section);
                }
                args["section"] = json!(name);
                args["section_index"] = json!(measured.len() - 1);
                args["dispatch_index"] = json!(index);
                dispatches.push(json!({
                    "ph":"X", "pid":2, "tid":tid, "name":kernel, "cat":"GPU dispatch",
                    "ts":ts + offset as f64 / 1e3, "dur":ns as f64 / 1e3, "args":args
                }));
                continue;
            }
            if !bytes.is_empty() {
                bytes.push(b',');
            }
            serde_json::to_writer(
                &mut bytes,
                &json!({
                    "ph":"X", "pid":2, "tid":tid, "name":section.name, "cat":"GPU section",
                    "ts":ts + offset as f64 / 1e3, "dur":ns as f64 / 1e3,
                    "args":args
                }),
            )?;
            measured.push(section);
        }
        let split = mode == "dispatch";
        let emitted = if split {
            dispatches.len()
        } else {
            measured.len()
        };
        if split {
            let mut children = dispatches.into_iter();
            for (index, group) in measured.iter().enumerate() {
                if !bytes.is_empty() {
                    bytes.push(b',');
                }
                let mut args = group.paths.args(group.layer, group.launches, mode);
                args["section_index"] = json!(index);
                let base = first.ok_or_else(|| io::Error::other("missing dispatch origin"))?;
                serde_json::to_writer(
                    &mut bytes,
                    &json!({
                        "ph":"X", "pid":2, "tid":tid, "name":group.name, "cat":"GPU section",
                        "ts":ts + (group.start - base) as f64 / 1e3,
                        "dur":(group.end - group.start) as f64 / 1e3, "args":args
                    }),
                )?;
                for child in children.by_ref().take(group.launches as usize) {
                    bytes.push(b',');
                    serde_json::to_writer(&mut bytes, &child)?;
                }
            }
        }
        let accounted = emitted + invalid + clipped + dropped + unresolved;
        if expected != accounted || sections.next().is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GPU section reservation count mismatch",
            ));
        }
        let coverage = intervals::measure(&measured);
        let totals: serde_json::Map<_, _> = coverage
            .kinds
            .iter()
            .map(|(name, times)| (name.to_string(), times.json()))
            .collect();
        // Missing samples can hide real work. Only label gaps in a complete
        // buffer, and never turn the inferred complement into sample pairs.
        let complete = !split && emitted == expected && emitted > 0;
        let untracked = complete.then(|| (duration - coverage.all.union_ns as f64 / 1e3).max(0.0));
        if complete {
            let base = first.ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "missing GPU section origin")
            })?;
            for &(left, right) in &coverage.gaps {
                let (a, b) = measured.get(left).zip(measured.get(right)).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid GPU gap indices")
                })?;
                let cause = if mode == "stage_boundary" {
                    "between sampled compute encoders"
                } else {
                    "between dispatch samples"
                };
                bytes.push(b',');
                serde_json::to_writer(
                    &mut bytes,
                    &json!({
                        "ph":"X","pid":2,"tid":tid,"cat":"GPU untracked","name":"untracked",
                        "ts":ts + (a.end - base) as f64 / 1e3, "dur":(b.start - a.end) as f64 / 1e3,
                        "args":{"cause":cause,"after":a.name,"after_layer":a.layer,
                                "before":b.name,"before_layer":b.layer,"section_index":right}
                    }),
                )?;
            }
            let last = measured.iter().map(|s| s.end).max().unwrap_or(base);
            let extent = (last - base) as f64 / 1e3;
            if duration > extent {
                bytes.push(b',');
                serde_json::to_writer(
                    &mut bytes,
                    &json!({
                        "ph":"X","pid":2,"tid":tid,"cat":"GPU untracked","name":"untracked",
                        "ts":ts + extent, "dur":duration - extent,
                        "args":{"cause":"buffer edges outside the first-to-last sample range"}
                    }),
                )?;
            }
        }
        if !bytes.is_empty() {
            bytes.push(b',');
        }
        let mut args = json!({
            "totals":totals, "all":coverage.all.json(),
            "untracked_ms":untracked.map(|us| us / 1e3), "sampling_mode":mode,
            "truncated":dropped != 0, "expected":expected, "emitted":emitted,
            "invalid":invalid, "clipped":clipped, "outside_buffer":clipped,
            "dropped":dropped, "unresolved":unresolved
        });
        if split {
            args["sections"] = json!(measured.len());
            args.as_object_mut().map(|map| map.remove("untracked_ms"));
        }
        if let Some(cause) = cause {
            args["cause"] = json!(cause);
        }
        serde_json::to_writer(
            &mut bytes,
            &json!({
                "ph":"i", "s":"t", "pid":2, "tid":tid, "ts":ts,
                "name":"GPU section totals", "cat":stage, "args":args
            }),
        )?;
        self.append(bytes)
    }

    fn append(&mut self, mut bytes: Vec<u8>) -> io::Result<()> {
        // Keep a complete document after every append, even for long-lived
        // servers without an explicit profiling shutdown. No growing RAM log.
        bytes.extend_from_slice(b"]}");
        self.file.seek(SeekFrom::End(-2))?;
        if self.has_events {
            self.file.write_all(b",")?;
        }
        self.has_events = true;
        self.file.write_all(&bytes)
    }
}

pub(crate) mod flash {
    use super::*;
    use crate::runtime_flags;
    #[cfg(gpu_metal)]
    use crate::{metal_backend, Result};
    #[cfg(gpu_metal)]
    use metal::CommandBufferRef;
    use std::sync::{Mutex, OnceLock};

    pub(super) struct Sink {
        writer: Mutex<Option<Writer>>,
        pub(super) failed: AtomicBool,
        pub(super) nax_seen: AtomicBool,
    }

    impl Sink {
        pub(super) fn new(writer: Writer) -> Self {
            Self {
                writer: Mutex::new(Some(writer)),
                failed: AtomicBool::new(false),
                nax_seen: AtomicBool::new(false),
            }
        }

        #[cold]
        pub(super) fn write(&self, emit: impl FnOnce(&mut Writer) -> io::Result<()>) {
            let Ok(mut writer) = self.writer.lock() else {
                if !self.failed.swap(true, Ordering::Relaxed) {
                    stderrln!("warning: disabling Chrome trace: writer lock poisoned");
                }
                return;
            };
            if let Some(Err(error)) = writer.as_mut().map(emit) {
                self.failed.store(true, Ordering::Relaxed);
                *writer = None;
                stderrln!("warning: disabling Chrome trace: {error}");
            }
        }
    }

    #[derive(Clone, Copy, Default)]
    pub(crate) struct Tracing {
        pub(super) header: Option<&'static Sink>,
        prefill: Option<&'static Sink>,
        decode: Option<&'static Sink>,
        sections: bool,
    }

    impl Tracing {
        pub(crate) fn configured(
            path: Option<&Path>,
            counters: bool,
            snapshot: impl FnOnce() -> serde_json::Value,
        ) -> Self {
            static OUTPUT: OnceLock<Option<Sink>> = OnceLock::new();
            let Some(path) = path else {
                return Self::default();
            };
            let sections = !counters && runtime_flags::trace_gpu_sections();
            let decode = sections || counters || runtime_flags::decode_profile_enabled();
            let prefill = decode || runtime_flags::qwen4_prefill_profile();
            let mut first = false;
            let sink = OUTPUT
                .get_or_init(|| {
                    match Writer::create(path).and_then(|mut writer| {
                        first = true;
                        writer.start_snapshot(snapshot())?;
                        Ok(writer)
                    }) {
                        Ok(writer) => Some(Sink::new(writer)),
                        Err(error) => {
                            stderrln!("warning: cannot create Chrome trace: {error}");
                            None
                        }
                    }
                })
                .as_ref()
                .filter(|s| !s.failed.load(Ordering::Relaxed));
            if first && sink.is_some() {
                metadata::enable();
            }
            if sink.is_some() && sections {
                paths::enable_sections();
            }
            Self {
                header: sink.filter(|_| first),
                prefill: sink.filter(|_| prefill),
                decode: sink.filter(|_| decode),
                sections: sink.is_some() && sections,
            }
        }

        #[cfg(test)]
        pub(super) fn with_sink(sink: &'static Sink) -> Self {
            Self {
                header: Some(sink),
                prefill: Some(sink),
                decode: Some(sink),
                sections: false,
            }
        }

        #[inline]
        pub(crate) fn prefill(self, stage: &'static str) -> Stage {
            Stage {
                sink: self.prefill,
                stage,
                sections: false,
            }
        }

        #[inline]
        pub(crate) fn decode(self, stage: &'static str) -> Stage {
            Stage {
                sink: self.decode,
                stage,
                sections: self.sections
                    && matches!(
                        stage,
                        "AR step" | "MTP draft" | "MTP verify" | "target verify"
                    ),
            }
        }
    }

    #[derive(Clone, Copy, Default)]
    pub(crate) struct Stage {
        sink: Option<&'static Sink>,
        stage: &'static str,
        sections: bool,
    }

    impl Stage {
        #[inline]
        pub(crate) fn sections_enabled(self) -> bool {
            self.sections && self.active().is_some()
        }

        #[cfg(gpu_metal)]
        pub(crate) fn emit_sections(
            self,
            command: &CommandBufferRef,
            timing: Option<&metal_backend::KernelTiming>,
        ) {
            let Some(timing) = timing.filter(|_| self.sections) else {
                return;
            };
            let Some(sink) = self.active() else { return };
            #[cfg(test)]
            if let Some(plan) = timing.untimed_plan() {
                sink.write(|writer| {
                    let (origin, tid) = TRACKS.with_borrow(|tracks| {
                        assert_eq!(tracks.writer_id, writer.id);
                        (tracks.gpu_origin.unwrap(), tracks.lanes[&(GPU, self.stage)])
                    });
                    let (start, _) = metal_backend::command_buffer_gpu_times(command);
                    writer.append(serde_json::to_vec(&json!({
                        "ph":"i", "s":"t", "pid":2, "tid":tid, "ts":(start-origin)*1e6,
                        "name":"GPU section plan", "cat":self.stage, "args":plan
                    }))?)
                });
                return;
            }
            let mode = if timing.per_dispatch() {
                "dispatch"
            } else if timing.uses_dispatch_boundary() {
                "dispatch_boundary"
            } else {
                "stage_boundary"
            };
            let sections = timing.sections(command).inspect_err(|error| {
                stderrln!("warning: GPU section readback failed: {error}");
            });
            sink.write(|writer| {
                writer.gpu_sections(
                    self.stage,
                    metal_backend::command_buffer_gpu_times(command),
                    mode,
                    timing.reserved_pairs(),
                    timing.dropped(),
                    sections.into_iter().flatten(),
                )
            });
        }

        #[inline]
        fn active(self) -> Option<&'static Sink> {
            self.sink.filter(|s| !s.failed.load(Ordering::Relaxed))
        }

        #[inline]
        pub(crate) fn start(self) -> Option<Instant> {
            self.active().map(|_| Instant::now())
        }

        #[inline]
        pub(crate) fn finish(self, lane: &'static str, started: Option<Instant>) {
            if let Some(start) = started {
                self.host(lane, start, start.elapsed());
            }
        }

        #[inline]
        pub(crate) fn host(self, lane: &'static str, start: Instant, elapsed: Duration) {
            if let Some(sink) = self.active() {
                sink.write(|writer| writer.host(self.stage, lane, start, elapsed));
            }
        }

        /// A separate profiler may need the wait even without trace output.
        /// Only a live sink can request submission clocks from the backend.
        #[inline]
        pub(super) fn submit_with<T>(self, send: impl FnOnce(bool) -> T) -> T {
            let active = self.active().is_some();
            #[cfg(test)]
            let active = active || warm::enabled();
            send(active)
        }

        #[cfg(gpu_metal)]
        #[inline]
        pub(crate) fn submit(
            self,
            command: &CommandBufferRef,
            work: Option<&mut dyn FnMut() -> bool>,
        ) -> Result<()> {
            self.submit_with(|trace_submit| {
                if trace_submit {
                    return self.measured(command, work).map(|_| ());
                }
                match work {
                    Some(work) => metal_backend::commit_and_wait_with(command, work).map(|_| ()),
                    None => metal_backend::commit_and_wait(command),
                }
            })
        }

        /// Decode diagnostics need only the blocking tail. Read GPU timestamps
        /// only when a Chrome trace also needs the completed command.
        #[cfg(gpu_metal)]
        pub(crate) fn blocking_wait(self, command: &CommandBufferRef) -> Result<Duration> {
            self.blocking_wait_with(command, None)
        }

        #[cfg(gpu_metal)]
        pub(crate) fn blocking_wait_with(
            self,
            command: &CommandBufferRef,
            work: Option<&mut dyn FnMut() -> bool>,
        ) -> Result<Duration> {
            if self.active().is_some() {
                return self.measured(command, work).map(|(wait, _)| wait);
            }
            Ok(match work {
                Some(work) => {
                    metal_backend::commit_and_wait_with_measured::<true>(command, work, false)?
                        .1
                        .elapsed
                }
                None => metal_backend::commit_and_wait_measured::<true>(command, false)?.elapsed,
            })
        }

        #[cfg(gpu_metal)]
        pub(crate) fn measured(
            self,
            command: &CommandBufferRef,
            work: Option<&mut dyn FnMut() -> bool>,
        ) -> Result<(Duration, u64)> {
            let wait = self.submit_with(|submit| -> Result<_> {
                Ok(match work {
                    Some(work) => {
                        metal_backend::commit_and_wait_with_measured::<true>(command, work, submit)?
                            .1
                    }
                    None => metal_backend::commit_and_wait_measured::<true>(command, submit)?,
                })
            })?;
            let (start, end) = wait
                .gpu
                .unwrap_or_else(|| metal_backend::command_buffer_gpu_times(command));
            #[cfg(test)]
            if warm::enabled() {
                warm::completed(
                    self.stage,
                    wait.submission,
                    wait.started,
                    wait.elapsed,
                    (start, end),
                );
            }
            if let Some(sink) = self.active() {
                sink.write(|writer| {
                    if let Some((since, elapsed)) = wait.submission {
                        writer.host(self.stage, "submit", since, elapsed)?;
                    }
                    if let Some(since) = wait.started {
                        writer.host(self.stage, "wait", since, wait.elapsed)?;
                    }
                    writer.command(self.stage, start, end, self.sections)
                });
            }
            Ok((wait.elapsed, ((end - start).max(0.0) * 1e9) as u64))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_dispatches_nest_and_account_for_failed_pairs() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        let pair = |name, layer, kernel: &str, start| {
            Some(GpuSection {
                name,
                layer: Some(layer),
                launches: 1,
                kernel: Some(kernel.into()),
                start,
                end: start + 500,
                paths: paths::Paths::default(),
            })
        };
        writer.command("AR step", 1.0, 1.001, true)?;
        writer.gpu_sections(
            "AR step",
            (1.0, 1.001),
            "dispatch",
            5,
            0,
            [
                pair("HC", 0, "down", 100),
                pair("HC", 0, "mix", 1100),
                None,
                pair("HC", 1, "combine", 2100),
            ]
            .into_iter(),
        )?;
        let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = trace["traceEvents"].as_array().unwrap();
        let slices: Vec<_> = events.iter().filter(|e| e["ph"] == "X").collect();
        assert_eq!(slices.len(), 6);
        assert!(slices.iter().all(|e| e["tid"] == slices[0]["tid"]));
        assert_eq!(slices[1]["args"]["launches"], 2);
        assert_eq!(slices[1]["dur"], 1.5);
        assert_eq!(slices[2]["name"], "down");
        assert_eq!(slices[3]["args"]["section"], "HC");
        assert_eq!(slices[4]["args"]["layer"], 1);
        assert_eq!(slices[5]["args"]["dispatch_index"], 3);
        assert_eq!(slices[5]["args"]["section_index"], 1);
        let args = &events.last().unwrap()["args"];
        assert_eq!(args["sections"], 2);
        assert_eq!(args["emitted"], 3);
        assert_eq!(args["invalid"], 1);
        assert_eq!(args["unresolved"], 1);
        assert!(args.get("untracked_ms").is_none());
        Ok(())
    }

    #[test]
    fn sections_nest_on_the_parent_lane_and_sum_by_kind() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        writer.gpu("prefill chunk", 9.0, 9.5)?;
        writer.gpu("AR step", 10.0, 10.001)?;
        let pair = |name, layer, launches, start, end| GpuSection {
            kernel: None,
            name,
            layer,
            launches,
            paths: paths::Paths::default(),
            start,
            end,
        };
        writer.gpu_sections(
            "AR step",
            (10.0, 10.001),
            "stage_boundary",
            5,
            1,
            [
                pair("HC", Some(0), 2, 50_000, 51_000),
                pair("QSA", Some(0), 7, 52_500, 60_000),
                pair("HC", Some(1), 3, 60_000, 62_000),
                pair("lm_head/argmax", None, 2, 63_000, 1_100_000),
            ]
            .into_iter()
            .map(Some)
            .chain([None]),
        )?;
        let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = trace["traceEvents"].as_array().unwrap();
        let parent = events.iter().find(|e| e["name"] == "AR step").unwrap();
        let sections: Vec<_> = events
            .iter()
            .filter(|e| e["cat"] == "GPU section")
            .collect();
        assert_eq!(sections.len(), 3);
        for section in &sections {
            assert_eq!(section["tid"], parent["tid"]);
            assert_eq!(section["pid"], parent["pid"]);
            assert_eq!(section["args"]["sampling_mode"], "stage_boundary");
        }
        assert_eq!(sections[0]["ts"], parent["ts"]);
        assert_eq!(sections[1]["ts"], 1_000_002.5);
        assert_eq!(sections[1]["dur"], 7.5);
        assert_eq!(sections[2]["args"]["layer"], 1);
        let summary = events.last().unwrap();
        assert_eq!(summary["ph"], "i");
        assert_eq!(
            summary["args"]["totals"]["HC"],
            json!({"union_ms":0.003,"exclusive_ms":0.003,"sum_ms":0.003,"launches":5})
        );
        assert_eq!(summary["args"]["outside_buffer"], 1);
        assert_eq!(summary["args"]["truncated"], true);
        assert_eq!(summary["args"]["expected"], 6);
        assert_eq!(summary["args"]["invalid"], 1);
        assert_eq!(summary["args"]["clipped"], 1);
        assert_eq!(summary["args"]["emitted"], 3);
        Ok(())
    }

    #[test]
    fn every_reserved_or_dropped_pair_has_one_outcome() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        let pair = |start, end| {
            Some(GpuSection {
                kernel: None,
                name: "HC",
                layer: None,
                launches: 1,
                paths: paths::Paths::default(),
                start,
                end,
            })
        };
        for mode in ["stage_boundary", "dispatch_boundary"] {
            writer.command("AR step", 1.0, 1.001, true)?;
            // One good, two invalid, two outside (including a wholly
            // outside pair within one tick), one missing and one dropped.
            writer.gpu_sections(
                "AR step",
                (1.0, 1.001),
                mode,
                6,
                1,
                [
                    pair(100, 200),
                    None,
                    pair(300, 299),
                    pair(500, 1_000_200),
                    pair(1_000_101, 1_000_110),
                ]
                .into_iter(),
            )?;
            writer.command("AR step", 2.0, 2.001, true)?;
            // An error resolving the whole buffer yields no iterator items.
            writer.gpu_sections("AR step", (2.0, 2.001), mode, 363, 0, std::iter::empty())?;
            // An unreserved result cannot be attributed to this buffer.
            let extra = writer
                .gpu_sections(
                    "AR step",
                    (2.0, 2.001),
                    mode,
                    0,
                    0,
                    [pair(10, 20)].into_iter(),
                )
                .unwrap_err();
            assert_eq!(extra.kind(), io::ErrorKind::InvalidData);
            let overflow = writer
                .gpu_sections(
                    "AR step",
                    (2.0, 2.001),
                    mode,
                    usize::MAX,
                    1,
                    std::iter::empty(),
                )
                .unwrap_err();
            assert_eq!(overflow.kind(), io::ErrorKind::InvalidData);
        }
        let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let summaries: Vec<_> = trace["traceEvents"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["name"] == "GPU section totals")
            .collect();
        assert_eq!(summaries.len(), 4);
        for (index, event) in summaries.iter().enumerate() {
            let args = &event["args"];
            let counts = ["emitted", "invalid", "clipped", "dropped", "unresolved"]
                .map(|key| args[key].as_u64().unwrap());
            assert_eq!(args["expected"], counts.iter().sum::<u64>());
            assert!(args["untracked_ms"].is_null());
            if index % 2 == 0 {
                assert_eq!(counts, [1, 2, 2, 1, 1]);
            } else {
                assert_eq!(counts, [0, 0, 0, 0, 363]);
            }
        }
        Ok(())
    }

    #[test]
    fn quantized_end_keeps_the_head_inside_the_unmodified_parent() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        let pair = |name, start, end| {
            Some(GpuSection {
                kernel: None,
                name,
                layer: None,
                launches: 1,
                paths: paths::Paths::default(),
                start,
                end,
            })
        };
        // The parent ends a quarter of a nanosecond past an integer.
        let end = 1.001_000_000_25;
        writer.command("AR step", 1.0, end, true)?;
        writer.gpu_sections(
            "AR step",
            (1.0, end),
            "stage_boundary",
            2,
            0,
            [
                pair("final norm/mixer", 500, 300_500),
                pair("lm_head/argmax", 300_500, 1_000_542),
            ]
            .into_iter(),
        )?;
        let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = trace["traceEvents"].as_array().unwrap();
        let parent = events.iter().find(|e| e["name"] == "AR step").unwrap();
        let head = events
            .iter()
            .find(|e| e["name"] == "lm_head/argmax")
            .unwrap();
        assert_eq!(head["args"]["end_adjustment_ns"], 42);
        assert_eq!(head["ts"], 300.0);
        assert_eq!(head["dur"], 700.0);
        let duration = parent["dur"].as_f64().unwrap();
        assert!((duration - 1000.00025).abs() < 1e-6);
        let args = &events.last().unwrap()["args"];
        assert_eq!(args["expected"], 2);
        assert_eq!(args["emitted"], 2);
        assert_eq!(args["clipped"], 0);
        assert_eq!(args["unresolved"], 0);
        assert_eq!(args["all"]["union_ms"], 1.0);
        assert_eq!(args["totals"]["lm_head/argmax"]["sum_ms"], 0.7);
        assert!((args["untracked_ms"].as_f64().unwrap() - (duration - 1000.) / 1e3).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn concurrent_experts_and_inter_encoder_gaps_are_disjoint() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        writer.command("AR step", 1.0, 1.001, true)?;
        let pair = |name, start, end| {
            Some(GpuSection {
                kernel: None,
                name,
                layer: Some(15),
                launches: 1,
                paths: paths::Paths::default(),
                start,
                end,
            })
        };
        writer.gpu_sections(
            "AR step",
            (1.0, 1.001),
            "stage_boundary",
            4,
            0,
            [
                pair("MoE", 129_460, 169_460),
                pair("shared expert", 129_920, 166_920),
                pair("MoE", 160_000, 170_000),
                pair("HC", 697_000, 707_000),
            ]
            .into_iter(),
        )?;
        let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = trace["traceEvents"].as_array().unwrap();
        let summary = &events.last().unwrap()["args"];
        assert_eq!(summary["expected"], 4);
        assert_eq!(summary["emitted"], 4);
        assert_eq!(
            summary["totals"]["MoE"],
            json!({
                "sum_ms":0.05, "union_ms":0.04054, "exclusive_ms":0.00354, "launches":2
            })
        );
        assert_eq!(summary["totals"]["shared expert"]["exclusive_ms"], 0.0);
        assert_eq!(
            summary["all"],
            json!({
                "sum_ms":0.097, "union_ms":0.05054, "exclusive_ms":0.01354, "launches":4
            })
        );
        let gaps: Vec<_> = events.iter().filter(|e| e["name"] == "untracked").collect();
        assert_eq!(gaps.len(), 2);
        assert_eq!(gaps[0]["ts"], 40.54);
        assert_eq!(gaps[0]["dur"], 527.0);
        assert_eq!(gaps[0]["args"]["before_layer"], 15);
        assert_eq!(gaps[0]["args"]["cause"], "between sampled compute encoders");
        assert!((summary["untracked_ms"].as_f64().unwrap() - 0.94946).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn missing_or_invalid_parent_keeps_a_failed_summary() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        writer.gpu_sections(
            "AR step",
            (1.0, 2.0),
            "stage_boundary",
            1,
            0,
            [None].into_iter(),
        )?;
        writer.command("AR step", 1.0, 2.0, true)?;
        writer.gpu_sections(
            "AR step",
            (2.0, f64::NAN),
            "stage_boundary",
            1,
            0,
            [None].into_iter(),
        )?;
        let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = trace["traceEvents"].as_array().unwrap();
        let summaries: Vec<_> = events
            .iter()
            .filter(|e| e["name"] == "GPU section totals")
            .collect();
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0]["args"]["cause"], "missing parent lane");
        assert_eq!(summaries[1]["args"]["cause"], "invalid parent time");
        for e in summaries {
            assert_eq!(e["args"]["expected"], 1);
            assert_eq!(e["args"]["invalid"], 1);
            assert_eq!(e["args"]["emitted"], 0);
        }
        Ok(())
    }

    #[test]
    fn missing_first_pair_never_moves_later_sections_to_the_origin() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        writer.command("AR step", 1.0, 1.01, true)?;
        let second = GpuSection {
            kernel: None,
            name: "HC",
            layer: None,
            paths: paths::Paths::default(),
            start: 200,
            end: 300,
            launches: 1,
        };
        writer.gpu_sections(
            "AR step",
            (1.0, 1.01),
            "dispatch_boundary",
            2,
            0,
            [None, Some(second)].into_iter(),
        )?;
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = doc["traceEvents"].as_array().unwrap();
        assert!(!events.iter().any(|e| e["cat"] == "GPU section"));
        let args = &events.last().unwrap()["args"];
        assert_eq!(args["expected"], 2);
        assert_eq!(args["emitted"], 0);
        assert_eq!(args["invalid"], 1);
        assert_eq!(args["clipped"], 1);
        Ok(())
    }

    #[test]
    fn trace_schema_tracks_and_clock_origins() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        let initial: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        assert_eq!(initial, json!({"traceEvents": []}));
        let host = writer.host_origin + Duration::from_micros(20);
        writer.host("AR step", "encode", host, Duration::from_nanos(1500))?;
        writer.gpu("AR step", 9000.0, 9000.000002)?;
        writer.gpu("AR step", 9000.000005, 9000.000008)?;
        writer.gpu("MTP verify", 9000.000010, 9000.000012)?;
        for (start, end) in [(0.0, 1.0), (3.0, 3.0), (4.0, 1.0), (1.0, f64::NAN)] {
            writer.gpu("bad", start, end)?;
        }
        let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = trace["traceEvents"].as_array().unwrap();
        let spans: Vec<_> = events.iter().filter(|e| e["ph"] == "X").collect();
        assert_eq!(spans.len(), 4);
        for span in &spans {
            assert!(span["dur"].as_f64().unwrap() > 0.0);
            assert!(span["ts"].as_f64().unwrap() >= 0.0);
            assert!(events.iter().any(|e| e["ph"] == "M"
                && e["name"] == "thread_name"
                && e["tid"] == span["tid"]
                && e["pid"] == span["pid"]
                && e["args"]["name"]
                    .as_str()
                    .unwrap()
                    .contains(span["args"]["clock"].as_str().unwrap())));
        }
        assert_eq!(spans[0]["ts"], 20.0);
        assert_eq!(spans[0]["dur"], 1.5);
        assert_eq!(spans[1]["ts"], 0.0);
        assert_eq!(spans[1]["tid"], spans[2]["tid"]);
        let end = spans[1]["ts"].as_f64().unwrap() + spans[1]["dur"].as_f64().unwrap();
        assert!(end <= spans[2]["ts"].as_f64().unwrap());
        assert_ne!(spans[2]["tid"], spans[3]["tid"]);
        assert!((spans[2]["ts"].as_f64().unwrap() - 5.0).abs() < 0.001);
        Ok(())
    }

    #[test]
    fn section_switch_requires_a_decode_sink() -> io::Result<()> {
        const CHILD: &str = "SARAGOSSA_TEST_SECTION_SWITCH";
        if let Some(value) = std::env::var_os(CHILD) {
            let enabled = value == "1" || value == "dispatch";
            assert_eq!(
                crate::runtime_flags::trace_gpu_dispatch(),
                value == "dispatch"
            );
            let trace = flash::Tracing::configured(
                crate::runtime_flags::chrome_trace_path(),
                false,
                || json!({}),
            );
            assert!(!trace.prefill("prefill chunk").sections_enabled());
            assert_eq!(trace.decode("AR step").sections_enabled(), enabled);
            assert_eq!(crate::runtime_flags::trace_gpu_sections_debug(), enabled);
            assert!(trace.decode("AR step").start().is_some());
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        for value in ["0", "1", "dispatch", "unknown"] {
            let path = dir.path().join(value);
            let status = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "chrome_trace::tests::section_switch_requires_a_decode_sink",
                ])
                .env(CHILD, value)
                .env("SARAGOSSA_TRACE_CHROME", &path)
                .env("SARAGOSSA_TRACE_GPU_SECTIONS", value)
                .env("SARAGOSSA_TRACE_GPU_SECTIONS_DEBUG", "1")
                .env(
                    "SARAGOSSA_RUST_DECODE_PROFILE",
                    if matches!(value, "1" | "dispatch") {
                        "0"
                    } else {
                        "1"
                    },
                )
                .status()?;
            assert!(status.success());
            let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
            assert_eq!(doc["traceEvents"][0]["name"], "accelerations");
        }
        Ok(())
    }

    #[test]
    fn path_alone_does_not_activate_profiling() -> io::Result<()> {
        const CHILD: &str = "SARAGOSSA_TEST_CHROME_PATH_ONLY";
        if std::env::var_os(CHILD).is_some() {
            let tracing = flash::Tracing::configured(
                crate::runtime_flags::chrome_trace_path(),
                false,
                || json!({}),
            );
            assert!(tracing.header.is_some());
            let second = flash::Tracing::configured(
                crate::runtime_flags::chrome_trace_path(),
                false,
                || unreachable!(),
            );
            assert!(second.header.is_none());
            assert!(tracing.prefill("prefill chunk").start().is_none());
            assert!(tracing.decode("AR step").start().is_none());
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("unused.json");
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "chrome_trace::tests::path_alone_does_not_activate_profiling",
            ])
            .env(CHILD, "1")
            .env("SARAGOSSA_TRACE_CHROME", &path)
            .env("SARAGOSSA_TRACE_GPU_SECTIONS", "0")
            .env("SARAGOSSA_RUST_DECODE_PROFILE", "0")
            .env("SARAGOSSA_QWEN4_PREFILL_PROFILE", "0")
            .status()?;
        assert!(status.success());
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        assert_eq!(doc["traceEvents"].as_array().unwrap().len(), 1);
        assert_eq!(doc["traceEvents"][0]["name"], "accelerations");
        Ok(())
    }

    #[test]
    fn disabled_trace_has_no_clock_or_output() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        const CHILD: &str = "SARAGOSSA_TEST_CHROME_DISABLED";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "chrome_trace::tests::disabled_trace_has_no_clock_or_output",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env_remove("SARAGOSSA_TRACE_CHROME")
                .env("SARAGOSSA_TRACE_GPU_SECTIONS", "1")
                .env("SARAGOSSA_TRACE_GPU_SECTIONS_DEBUG", "1")
                .env("SARAGOSSA_RUST_DECODE_PROFILE", "1")
                .env("SARAGOSSA_QWEN4_PREFILL_PROFILE", "1")
                .output()?;
            assert!(output.status.success(), "{output:?}");
            assert!(output.stderr.is_empty(), "{output:?}");
            return Ok(());
        }
        #[cfg(feature = "devtools")]
        let path = {
            use crate::qwen_loader::qwen4_exp::{fixture::resident_fixture, Qwen4ExpCheckpoint};
            let dir = tempfile::tempdir()?;
            resident_fixture(dir.path(), false, 3)?;
            Qwen4ExpCheckpoint::open(dir.path())?.trace_path
        };
        #[cfg(not(feature = "devtools"))]
        let path = crate::runtime_flags::chrome_trace_path();
        assert!(path.is_none());
        assert!(!crate::runtime_flags::trace_gpu_sections());
        assert!(!crate::runtime_flags::trace_gpu_sections_debug());
        for counters in [false, true] {
            let tracing = flash::Tracing::configured(path, counters, || unreachable!());
            for stage in [tracing.prefill("prefill chunk"), tracing.decode("AR step")] {
                assert!(!stage.sections_enabled());
                let start = stage.start();
                assert!(start.is_none());
                stage.finish("encode", start);
                let submission = stage.submit_with(|measure| measure.then(Instant::now));
                assert!(submission.is_none());
            }
            assert!(tracing.observe().is_none());
            assert!(!paths::enabled());
            // A sentinel would capture either dispatch if a selector consulted
            // the open section despite the absent sink.
            paths::begin(paths::Encoding::Serial, None);
            paths::Choice::Legacy.record();
            paths::Choice::Nax.record();
            let args = paths::finish().args(None, 2, "dispatch_boundary");
            assert!(args.get("moe").is_none() && args.get("matmul").is_none());
        }
        Ok(())
    }

    #[test]
    fn failed_append_stops_subsequent_clocks() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        writer.file = File::open(&path)?; // Read-only, so appending fails.
        let sink = Box::leak(Box::new(flash::Sink::new(writer)));
        let tracing = flash::Tracing::with_sink(sink);
        let stage = tracing.decode("AR step");
        let start = stage.start().unwrap();
        stage.host("encode", start, Duration::from_micros(1));
        assert!(tracing.prefill("prefill chunk").start().is_none());
        assert!(stage.start().is_none());
        Ok(())
    }

    #[test]
    fn short_lived_threads_have_distinct_tracks_and_origins() -> io::Result<()> {
        use std::collections::HashSet;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        for index in 0..64 {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        TRACKS.with_borrow(|t| assert!(t.lanes.is_empty()));
                        writer.gpu("AR step", 100.0 + index as f64, 101.0 + index as f64)?;
                        TRACKS.with_borrow(|t| assert_eq!(t.lanes.len(), 1));
                        Ok::<_, io::Error>(())
                    })
                    .join()
                    .unwrap()
            })?;
        }
        let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = trace["traceEvents"].as_array().unwrap();
        let mut tracks = HashSet::new();
        let mut clocks = HashSet::new();
        for span in events.iter().filter(|e| e["ph"] == "X") {
            assert_eq!(span["ts"], 0.0);
            assert!(tracks.insert(span["tid"].as_u64().unwrap()));
            assert!(clocks.insert(span["args"]["clock"].as_str().unwrap()));
        }
        assert_eq!(tracks.len(), 64);
        Ok(())
    }
}
