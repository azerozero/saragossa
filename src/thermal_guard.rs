//! Admission of new Metal submissions while the GPU cools down.
//!
//! The mode stays opt-in. Already submitted commands are not cancelled.
//! A reading older than 3 s closes the gate; after 120 s without permission,
//! admission fails with `InferError::ThermalPaused` (HTTP 503 with Retry-After
//! in serve), instead of taking the GPU back or waiting forever.

use crate::{InferError, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Maximum admission wait at a single Metal submission point.
pub(crate) const ADMISSION_TIMEOUT: Duration = Duration::from_secs(120);

struct State {
    paused: bool,
    sampled: Option<Instant>,
    /// Callers blocked in `wait_timeout`, so tests can publish only once a
    /// waiter has released the mutex.
    #[cfg(test)]
    waiting: usize,
}

struct Gate {
    enabled: AtomicBool,
    state: Mutex<State>,
    changed: Condvar,
}

impl Gate {
    const fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            state: Mutex::new(State {
                paused: true,
                sampled: None,
                #[cfg(test)]
                waiting: 0,
            }),
            changed: Condvar::new(),
        }
    }

    fn arm(&self) {
        // Closed until the first reading, even if the sensor thread fails.
        self.enabled.store(true, Ordering::Release);
    }

    fn publish(&self, paused: bool, sampled: Instant) {
        if let Ok(mut state) = self.state.lock() {
            state.paused = paused;
            // Acquisition time, not publication time: a stalled sensor loop must
            // not make an old temperature look fresh.
            state.sampled = Some(sampled);
            self.changed.notify_all();
        }
        // A poisoned mutex never reopens admission.
    }

    #[cfg_attr(not(gpu_metal), allow(dead_code))]
    fn submit<T>(
        &self,
        timeout: Duration,
        max_age: Duration,
        submit: impl FnOnce() -> T,
    ) -> Result<T> {
        if !self.enabled.load(Ordering::Acquire) {
            return Ok(submit());
        }
        let started = Instant::now();
        let mut state = self.state.lock().map_err(|_| paused_error())?;
        loop {
            let fresh = state.sampled.is_some_and(|at| at.elapsed() <= max_age);
            // The deadline also applies to a waiter woken late or delayed on the
            // mutex: past it, never submit, even if the gate is open again.
            if started.elapsed() >= timeout {
                return Err(paused_error());
            }
            if !state.paused && fresh {
                // The lock only covers commit (non-blocking), never a wait for
                // GPU completion. A concurrent close cannot overtake this commit.
                return Ok(submit());
            }
            let remaining = timeout.saturating_sub(started.elapsed());
            #[cfg(test)]
            {
                state.waiting += 1;
            }
            let (next, _) = self
                .changed
                .wait_timeout(state, remaining)
                .map_err(|_| paused_error())?;
            state = next;
            #[cfg(test)]
            {
                state.waiting -= 1;
            }
        }
    }
}

#[cfg_attr(not(gpu_metal), allow(dead_code))]
fn paused_error() -> InferError {
    InferError::ThermalPaused
}

static GATE: Gate = Gate::new();

/// Closes admission until the regulator publishes its first valid reading.
/// Call before loading a model or starting the engines.
pub fn arm() {
    GATE.arm();
}

/// Publishes a regulator reading. `true` pauses new submissions.
/// When the sensor is missing, the caller must publish `true`. `sampled` is
/// when the temperature was read; readings older than 3 s close the gate.
pub fn publish(paused: bool, sampled: Instant) {
    GATE.publish(paused, sampled);
}

/// Commits a buffer without waiting for completion, once thermally admitted.
#[cfg(gpu_metal)]
pub(crate) fn commit(buffer: &metal::CommandBufferRef) -> Result<()> {
    #[cfg(test)]
    test_admission()?;
    GATE.submit(ADMISSION_TIMEOUT, Duration::from_secs(3), || {
        buffer.commit()
    })
}

/// A thermal pause must end the request before a fallback can wait again.
#[cfg(any(gpu_metal, test))]
pub(crate) fn check_fallback(error: &InferError) -> Result<()> {
    match error {
        InferError::ThermalPaused => Err(InferError::ThermalPaused),
        _ => Ok(()),
    }
}

#[cfg(test)]
thread_local! {
    static TEST_REMAINING: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Thread-local injection for tests, leaving the production gate untouched.
#[cfg(test)]
pub(crate) fn reject_after_for_test<T>(accepted: usize, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_REMAINING.set(self.0);
        }
    }
    let _restore = Restore(TEST_REMAINING.replace(Some(accepted)));
    work()
}

#[cfg(test)]
fn test_admission() -> Result<()> {
    match TEST_REMAINING.get() {
        Some(0) => Err(paused_error()),
        Some(left) => {
            TEST_REMAINING.set(Some(left - 1));
            Ok(())
        }
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    const WAIT: Duration = Duration::from_millis(100);
    const AGE: Duration = Duration::from_secs(3);

    #[test]
    fn disabled_does_not_require_a_sensor() {
        assert_eq!(
            Gate::new()
                .submit(WAIT, AGE, || 7)
                .expect("invariant: gate disabled"),
            7
        );
    }

    #[test]
    fn no_work_before_first_sample_or_when_paused() {
        let gate = Gate::new();
        gate.arm();
        let calls = AtomicUsize::new(0);
        assert!(gate
            .submit(WAIT, AGE, || calls.fetch_add(1, Ordering::Relaxed))
            .is_err());
        gate.publish(true, Instant::now());
        assert!(gate
            .submit(WAIT, AGE, || calls.fetch_add(1, Ordering::Relaxed))
            .is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn stale_permission_never_submits() {
        let gate = Gate::new();
        gate.arm();
        let old = Instant::now()
            .checked_sub(Duration::from_secs(4))
            .expect("invariant: monotonic clock past 4 s");
        // Published now, but acquired 4 s ago: still stale.
        gate.publish(false, old);
        assert!(gate.submit(WAIT, AGE, || unreachable!()).is_err());
    }

    #[test]
    fn cooling_wakes_waiters_without_changing_their_work() {
        let gate = Gate::new();
        gate.arm();
        gate.publish(true, Instant::now());
        std::thread::scope(|scope| {
            let started = Instant::now();
            let work = scope.spawn(|| gate.submit(Duration::from_secs(5), AGE, || 42));
            // Publish only once the waiter is inside `wait_timeout` (it counted
            // itself under the mutex, which the wait then released): only the
            // notification can wake it before its 5 s budget.
            while gate.state.lock().expect("invariant: test mutex").waiting == 0 {
                std::thread::yield_now();
            }
            gate.publish(false, Instant::now());
            assert_eq!(
                work.join()
                    .expect("invariant: test thread")
                    .expect("invariant: fresh reading"),
                42
            );
            assert!(started.elapsed() < Duration::from_secs(2));
        });
    }

    #[test]
    fn reopening_after_deadline_never_submits() {
        let gate = Gate::new();
        gate.arm();
        gate.publish(false, Instant::now());
        // Open and fresh, but the caller's budget is already spent.
        assert!(gate.submit(Duration::ZERO, AGE, || unreachable!()).is_err());
    }

    #[test]
    fn pause_wait_is_bounded() {
        let gate = Gate::new();
        gate.arm();
        gate.publish(true, Instant::now());
        let started = Instant::now();
        assert!(matches!(
            gate.submit(Duration::from_millis(5), AGE, || unreachable!()),
            Err(InferError::ThermalPaused)
        ));
        assert!(started.elapsed() >= Duration::from_millis(5));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn thermal_pause_bypasses_generic_fallback() {
        let calls = std::cell::Cell::new(0);
        let fallback = |error| {
            check_fallback(&error)?;
            calls.set(calls.get() + 1);
            Ok(())
        };
        let result = reject_after_for_test(0, || test_admission().or_else(fallback));
        assert!(matches!(result, Err(InferError::ThermalPaused)));
        assert_eq!(calls.get(), 0);
        assert!(Err(InferError::Metal("unavailable".into()))
            .or_else(fallback)
            .is_ok());
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn injection_rejects_exactly_after_budget_and_restores_on_unwind() {
        let result = std::panic::catch_unwind(|| {
            reject_after_for_test(1, || {
                assert!(test_admission().is_ok());
                assert!(test_admission().is_err());
                assert!(test_admission().is_err());
                panic!("test interruption");
            });
        });
        assert!(result.is_err());
        assert!(test_admission().is_ok());
    }

    #[test]
    fn refused_submission_does_not_poison_next_request() {
        let gate = Gate::new();
        gate.arm();
        assert!(gate.submit(WAIT, AGE, || unreachable!()).is_err());
        gate.publish(false, Instant::now());
        assert_eq!(
            gate.submit(WAIT, AGE, || 23).expect("invariant: gate open"),
            23
        );
        gate.publish(true, Instant::now());
        assert!(gate.submit(WAIT, AGE, || unreachable!()).is_err());
    }
}
