//! Include Olala decisions in session witnesses only. Projection goldens
//! and the v4 collector consume the original backend trace verbatim.

use crate::metal_backend::{capture_dispatch_paths, trace_dispatch_path};
use crate::Result;
use std::cell::Cell;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn record(name: &str, rows: usize, n: usize, k: usize) {
    if ACTIVE.get() {
        trace_dispatch_path(name, rows, n, k);
    }
}

pub(super) fn capture(run: impl FnOnce() -> Result<()>) -> Result<Vec<String>> {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.0);
        }
    }
    let _restore = Restore(ACTIVE.replace(true));
    capture_dispatch_paths(run)
}

#[test]
fn session_decisions_leave_projection_goldens_alone() -> Result<()> {
    let dispatch = || {
        record("scan.split", 1, 16, 64);
        trace_dispatch_path("projection", 1, 32, 64);
        Ok(())
    };
    let expected = ["projection M=1 N=32 K=64"];
    assert_eq!(capture_dispatch_paths(dispatch)?, expected);
    assert_eq!(
        capture(dispatch)?,
        ["scan.split M=1 N=16 K=64", expected[0]]
    );
    assert_eq!(capture_dispatch_paths(dispatch)?, expected);
    Ok(())
}
