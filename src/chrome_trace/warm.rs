//! Test-only timing for the measured warm AR request. Keep the writer and
//! JSON work outside TTFT. The discarded pass and other threads stay quiet.
//!
//! An active trace sink switches submissions to the measured path, routes
//! reset blits through it and adds per-phase clock reads. Traces are for
//! attribution only. Never compare traced TTFT with untraced TTFT.

use super::{flash, Duration, Instant, RefCell};

enum Event {
    Host(&'static str, &'static str, Instant, Duration),
    Command(&'static str, f64, f64),
}

#[derive(Default)]
struct Buffer {
    events: Vec<Event>,
    missed: usize,
}

thread_local! {
    static EVENTS: RefCell<Option<Buffer>> = const { RefCell::new(None) };
}

pub(crate) fn enabled() -> bool {
    EVENTS.with_borrow(Option::is_some)
}

fn record(event: Event) {
    EVENTS.with_borrow_mut(|events| {
        if let Some(buffer) = events {
            // Report a shortfall after TTFT instead of growing during capture.
            if buffer.events.len() < buffer.events.capacity() {
                buffer.events.push(event);
            } else {
                buffer.missed += 1;
            }
        }
    });
}

pub(crate) struct Request(&'static flash::Sink);

impl Request {
    pub(crate) fn start(trace: flash::Tracing, chunks: usize, layers: usize) -> Option<Self> {
        // The probe opens exactly one session per process. Only it can opt
        // into timings when a path alone would just write the snapshot.
        let sink = trace.header?;
        // Budget scratch leases, pipeline lookups and encode spans per layer.
        // Add one block per chunk for staging and submission, and one pass
        // for the reset blits and final token. Reserve before the probe clock.
        const EVENTS_PER_LAYER: usize = 64;
        let capacity = (chunks + 1) * (layers + 1) * EVENTS_PER_LAYER;
        EVENTS.set(Some(Buffer {
            events: Vec::with_capacity(capacity),
            missed: 0,
        }));
        Some(Self(sink))
    }

    pub(crate) fn finish(self, start: Instant, prefill: Duration, ttft: Duration) {
        let Buffer { events, missed } = EVENTS.take().unwrap_or_default();
        assert_eq!(
            missed,
            0,
            "warm trace needs {} events, reserved {}",
            events.len() + missed,
            events.capacity()
        );
        self.0.write(|writer| {
            writer.host("warm prefill", "request", start, prefill)?;
            writer.host("last token", "request", start + prefill, ttft - prefill)?;
            for event in events {
                match event {
                    Event::Host(name, lane, start, elapsed) => {
                        writer.host(name, lane, start, elapsed)?
                    }
                    Event::Command(name, start, end) => writer.command(name, start, end, false)?,
                }
            }
            Ok(())
        });
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        // Also clear partial data on an error or unwind.
        EVENTS.take();
    }
}

/// Adjacent spans share one boundary. No clock reads outside a capture.
pub(crate) struct Phase {
    lane: &'static str,
    name: &'static str,
    since: Option<Instant>,
}

impl Phase {
    pub(crate) fn new(lane: &'static str, name: &'static str) -> Self {
        Self {
            lane,
            name,
            since: enabled().then(Instant::now),
        }
    }

    pub(crate) fn next(&mut self, name: &'static str) {
        if let Some(start) = self.since {
            let now = Instant::now();
            record(Event::Host(self.name, self.lane, start, now - start));
            self.since = Some(now);
            self.name = name;
        }
    }
}

impl Drop for Phase {
    fn drop(&mut self) {
        if let Some(start) = self.since {
            record(Event::Host(self.name, self.lane, start, start.elapsed()));
        }
    }
}

pub(super) fn completed(
    name: &'static str,
    submission: Option<(Instant, Duration)>,
    wait: Option<Instant>,
    elapsed: Duration,
    gpu: (f64, f64),
) {
    if let Some((start, duration)) = submission {
        record(Event::Host(name, "submit", start, duration));
    }
    if let Some(start) = wait {
        record(Event::Host(name, "wait", start, elapsed));
    }
    // Keep an envelope even when the wait rounds to zero or the GPU
    // timestamps are unavailable. A valid GPU event immediately follows it.
    if let (Some((since, _)), Some(start)) = (submission, wait) {
        record(Event::Host(
            name,
            "commit to wake",
            since,
            start + elapsed - since,
        ));
    }
    record(Event::Command(name, gpu.0, gpu.1));
}

#[test]
fn long_requests_reserve_before_capture_and_never_grow() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let writer = super::Writer::create(&dir.path().join("long.json"))?;
    let trace = flash::Tracing::with_sink(Box::leak(Box::new(flash::Sink::new(writer))));
    let capacity = || EVENTS.with_borrow(|slot| slot.as_ref().unwrap().events.capacity());
    let short = Request::start(trace, 2, 40).unwrap();
    let small = capacity();
    drop(short);

    let long = Request::start(trace, 32, 40).unwrap();
    let reserved = capacity();
    assert!(reserved > small);
    assert!(reserved > 32_768);
    for _ in 0..=reserved {
        record(Event::Command("prefill chunk", 1.0, 2.0));
    }
    EVENTS.with_borrow(|slot| {
        let buffer = slot.as_ref().unwrap();
        assert_eq!(buffer.events.capacity(), reserved);
        assert_eq!(buffer.events.len(), reserved);
        assert_eq!(buffer.missed, 1);
    });
    drop(long);
    assert!(!enabled());
    Ok(())
}

#[test]
fn only_measured_requests_collect_commands_and_exact_timer_boundaries() -> std::io::Result<()> {
    use super::Writer;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("warm.json");
    let sink = Box::leak(Box::new(flash::Sink::new(Writer::create(&path)?)));
    let trace = flash::Tracing::with_sink(sink);
    assert!(Request::start(flash::Tracing::default(), 2, 40).is_none());
    assert!(Phase::new("host", "disabled").since.is_none());
    drop(Request::start(trace, 2, 40));
    assert!(!enabled());
    let request = Request::start(trace, 2, 40).unwrap();
    let start = Instant::now();
    let mut phase = Phase::new("host", "setup");
    phase.next("encode");
    drop(phase);
    let ms = Duration::from_millis;
    completed(
        "prefill chunk",
        Some((start, ms(1))),
        Some(start + ms(1)),
        ms(5),
        (10.0, 10.004),
    );
    completed(
        "prefill chunk",
        Some((start + ms(6), ms(1))),
        Some(start + ms(7)),
        ms(3),
        (10.007, 10.009),
    );
    completed(
        "AR step",
        Some((start + ms(10), ms(1))),
        Some(start + ms(11)),
        ms(1),
        (0.0, 0.0),
    );
    request.finish(start, ms(10), ms(12));
    assert!(!enabled());
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let spans: Vec<_> = doc["traceEvents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["ph"] == "X")
        .collect();
    assert_eq!(spans[0]["dur"], 10000.0);
    assert_eq!(spans[1]["dur"], 2000.0);
    assert_eq!(spans.iter().filter(|e| e["cat"] == "wait").count(), 3);
    let envelopes: Vec<_> = spans
        .iter()
        .filter(|e| e["cat"] == "commit to wake")
        .collect();
    assert_eq!(envelopes.len(), 3);
    assert_eq!(envelopes[0]["dur"], 6000.0);
    let gpu: Vec<_> = spans.iter().filter(|e| e["pid"] == 2).collect();
    assert_eq!(gpu.len(), 2);
    assert_eq!(gpu[0]["ts"], 0.0);
    assert!((gpu[1]["ts"].as_f64().unwrap() - 7000.0).abs() < 0.001);
    Ok(())
}
