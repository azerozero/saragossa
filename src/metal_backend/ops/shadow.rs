//! Test-only ordered snapshots. Scratch is overwritten within a single
//! submission, so retain raw copies until the caller has waited for it.

use crate::metal_backend::{post_dispatch_barrier, read_u32_buffer, MetalExecutor};
use crate::Result;
use metal::{Buffer, BufferRef, ComputeCommandEncoderRef};
use std::cell::RefCell;
use std::collections::BTreeSet;

#[derive(Default)]
struct Trace {
    layer: usize,
    entries: Vec<(String, Buffer)>,
    visited: BTreeSet<&'static str>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) struct Capture<T> {
    pub(crate) output: T,
    pub(crate) words: Vec<(String, Vec<u32>)>,
    pub(crate) visited: BTreeSet<&'static str>,
}

pub(crate) fn capture<T>(run: impl FnOnce() -> Result<T>) -> Result<Capture<T>> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRACE.take();
        }
    }
    assert!(TRACE.with_borrow(Option::is_none));
    let _reset = Reset;
    TRACE.set(Some(Trace::default()));
    let output = run()?;
    let trace = TRACE.take().expect("invariant: active shadow trace");
    let mut words = Vec::with_capacity(trace.entries.len());
    for (name, buffer) in trace.entries {
        words.push((
            name,
            read_u32_buffer(&buffer, buffer.length() as usize / 4)?,
        ));
    }
    Ok(Capture {
        output,
        words,
        visited: trace.visited,
    })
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
    TRACE.with_borrow_mut(|slot| {
        let Some(trace) = slot else { return Ok(()) };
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
        visit("fresh");
        Ok(())
    })?;
    assert_eq!(fresh.visited, BTreeSet::from(["fresh"]));
    Ok(())
}
