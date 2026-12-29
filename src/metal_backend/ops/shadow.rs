//! Test-only ordered snapshots. Scratch is overwritten within a single
//! submission, so retain raw copies until the caller has waited for it.

#[cfg(any(feature = "stt", feature = "tts"))]
pub(crate) mod audio;
pub(crate) mod gemma;

use crate::metal_backend::{post_dispatch_barrier, read_u32_buffer, MetalExecutor};
use crate::Result;
use metal::{Buffer, BufferRef, ComputeCommandEncoderRef};
use std::cell::RefCell;
use std::collections::BTreeSet;

/// Test processes install the same preset as the CLI before the first
/// executor is built. No profile is installed during ordinary test runs.
pub(crate) fn qwen_witness_policy() -> Result<()> {
    let Some(name) = crate::runtime_flags::env_var_exact("OPS7_PROFILE") else {
        return Ok(());
    };
    let preset = match name.as_str() {
        "default" => None,
        "exact" => Some("exact"),
        _ => {
            return Err(crate::InferError::Config(
                "unsupported Qwen witness profile".into(),
            ))
        }
    };
    let resolved = crate::runtime_flags::Resolved::resolve(preset, &[])
        .map_err(|e| crate::InferError::Config(e.to_string()))?;
    if !resolved.install() {
        return Err(crate::InferError::Config(
            "Qwen witness profile already installed".into(),
        ));
    }
    let math = crate::runtime_flags::metal_flags::metal_fast_math_enabled();
    eprintln!("ops7-policy {name} math={}", u8::from(math));
    eprintln!("{}", resolved.report());
    Ok(())
}

pub(crate) fn qwen_witness_rows() -> &'static [usize] {
    if crate::runtime_flags::env_var_exact("OPS7_EDGES").as_deref() == Some("1") {
        &[
            1, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049,
        ]
    } else {
        &[1, 2, 8, 31, 32, 33]
    }
}

#[test]
fn qwen_resident_witness_profiles_without_device() -> std::io::Result<()> {
    use crate::runtime_flags as flags;
    const CHILD: &str = "OPS7_PROFILE_PROBE";
    if let Some(expected) = flags::env_var_exact(CHILD) {
        qwen_witness_policy().expect("invariant: isolated witness profile");
        assert_eq!(flags::prefill_resident_enabled(), expected == "1");
        assert_eq!(flags::mtp_prefill_resident_enabled(), expected == "1");
        assert!(flags::prefill_dense_resident_enabled());
        return Ok(());
    }

    // Installation and the resolved flags are process-wide OnceLocks.
    for (profile, enable) in [("exact", false), ("exact", true), ("default", true)] {
        let mut child = std::process::Command::new(std::env::current_exe()?);
        child
            .args([
                "--exact",
                "metal_backend::ops::shadow::qwen_resident_witness_profiles_without_device",
                "--nocapture",
            ])
            .env(CHILD, if enable { "1" } else { "0" })
            .env("OPS7_PROFILE", profile)
            .env("SARAGOSSA_RUST_PREFILL_DENSE_RESIDENT", "1");
        for key in ["RUST_PREFILL_RESIDENT", "RUST_MTP_PREFILL_RESIDENT"] {
            child.env_remove(format!("RETI_{key}"));
            let key = format!("SARAGOSSA_{key}");
            if enable {
                child.env(key, "1");
            } else {
                child.env_remove(key);
            }
        }
        let output = child.output()?;
        let report = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{report}");
        for key in ["prefill_resident", "mtp_prefill_resident"] {
            assert!(
                report.contains(&format!("acceleration.{key} = {enable}")),
                "{report}"
            );
        }
    }
    Ok(())
}

#[derive(Default)]
struct Trace {
    layer: usize,
    routes_only: bool,
    rows: Vec<(&'static str, usize, usize)>,
    verification: Vec<(bool, usize)>,
    entries: Vec<(String, Buffer)>,
    terminal: Vec<(String, Vec<u32>)>,
    visited: BTreeSet<&'static str>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) struct Capture<T> {
    pub(crate) output: T,
    pub(crate) words: Vec<(String, Vec<u32>)>,
    pub(crate) visited: BTreeSet<&'static str>,
    pub(crate) rows: Vec<(&'static str, usize, usize)>,
    pub(crate) verification: Vec<(bool, usize)>,
}

pub(crate) fn capture<T>(run: impl FnOnce() -> Result<T>) -> Result<Capture<T>> {
    capture_mode(false, run)
}

/// Only top-k outputs. Long chunks must keep the production segmented MoE
/// selector and must not allocate a full set of per-layer snapshots.
#[cfg(feature = "devtools")]
pub(crate) fn capture_routes<T>(run: impl FnOnce() -> Result<T>) -> Result<Capture<T>> {
    capture_mode(true, run)
}

fn capture_mode<T>(routes_only: bool, run: impl FnOnce() -> Result<T>) -> Result<Capture<T>> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRACE.take();
        }
    }
    assert!(TRACE.with_borrow(Option::is_none));
    let _reset = Reset;
    TRACE.set(Some(Trace {
        routes_only,
        ..Trace::default()
    }));
    let output = run()?;
    let trace = TRACE.take().expect("invariant: active shadow trace");
    let mut words = Vec::with_capacity(trace.entries.len());
    for (name, buffer) in trace.entries {
        words.push((
            name,
            read_u32_buffer(&buffer, buffer.length() as usize / 4)?,
        ));
    }
    words.extend(trace.terminal);
    Ok(Capture {
        output,
        words,
        visited: trace.visited,
        rows: trace.rows,
        verification: trace.verification,
    })
}

/// Append already synchronized host snapshots after the encoded copies.
pub(crate) fn terminal(name: &str, values: Vec<u32>) {
    TRACE.with_borrow_mut(|slot| {
        let trace = slot.as_mut().expect("invariant: active shadow trace");
        trace.terminal.push((name.to_owned(), values));
    });
}

pub(crate) fn active() -> bool {
    TRACE.with_borrow(|slot| slot.as_ref().is_some_and(|t| !t.routes_only))
}

impl<T> Capture<T> {
    pub(crate) fn assert_verification(&self, batched: bool, rows: usize) {
        let expected = if batched {
            vec![(true, rows)]
        } else {
            vec![(false, 1); rows]
        };
        assert_eq!(self.verification, expected, "actual verification encoder");
        assert!(self.visited.is_empty(), "prefill plan entered verification");
    }
}

pub(crate) fn verify(batched: bool, rows: usize) {
    TRACE.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            trace.verification.push((batched, rows));
        }
    });
}

pub(crate) fn visit_rows(site: &'static str, rows: usize) {
    TRACE.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            trace.visited.insert(site);
            trace.rows.push((site, trace.layer, rows));
        }
    });
}

pub(crate) fn plan_count() -> usize {
    TRACE.with_borrow(|slot| slot.as_ref().map_or(0, |t| t.rows.len()))
}

pub(crate) fn layer(layer: usize) {
    TRACE.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            trace.layer = layer;
        }
    });
}

pub(crate) fn visit(op: &'static str) {
    TRACE.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            trace.visited.insert(op);
        }
    });
}

pub(crate) fn save(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    tensors: &[(&'static str, &BufferRef, usize)],
) -> Result<()> {
    save_mode(executor, encoder, tensors, false)
}

#[cfg(feature = "devtools")]
pub(crate) fn routes(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    ids: &BufferRef,
    scores: &BufferRef,
    slots: usize,
) -> Result<()> {
    save_mode(
        executor,
        encoder,
        &[("ids", ids, slots), ("scores", scores, slots)],
        true,
    )
}

fn save_mode(
    executor: &MetalExecutor,
    encoder: &ComputeCommandEncoderRef,
    tensors: &[(&'static str, &BufferRef, usize)],
    routes_only: bool,
) -> Result<()> {
    TRACE.with_borrow_mut(|slot| {
        let Some(trace) = slot.as_mut().filter(|t| t.routes_only == routes_only) else {
            return Ok(());
        };
        post_dispatch_barrier(encoder);
        for &(name, source, len) in tensors {
            assert!(len <= source.length() as usize / 4, "{name}");
            let copy = executor.uncached_u32_buffer(len, name)?;
            executor.encode_copy_u16(encoder, source, &copy, 2 * len)?;
            let index = trace.entries.len();
            trace
                .entries
                .push((format!("op {index} layer {} {name}", trace.layer), copy));
        }
        post_dispatch_barrier(encoder);
        Ok(())
    })
}

#[test]
fn shadow_capture_is_scoped_on_error() -> Result<()> {
    let result = capture::<()>(|| {
        visit("failed");
        Err(crate::InferError::Shape("refused".into()))
    });
    assert!(result.is_err());
    let fresh = capture(|| {
        assert!(active());
        layer(7);
        visit_rows("fresh", 3);
        assert_eq!(plan_count(), 1);
        Ok(())
    })?;
    assert_eq!(fresh.visited, BTreeSet::from(["fresh"]));
    assert_eq!(fresh.rows, [("fresh", 7, 3)]);
    let verification = capture_mode(true, || {
        assert!(!active());
        verify(true, 2);
        Ok(())
    })?;
    verification.assert_verification(true, 2);
    assert!(!active());
    assert_eq!(plan_count(), 0);
    Ok(())
}
