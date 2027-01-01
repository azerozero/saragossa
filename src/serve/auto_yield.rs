//! Automatic GPU yielding (`--auto-yield`, `serve.auto_yield`, opt-in).
//!
//! A thread reads once per second the time elapsed since the last hardware
//! keyboard or mouse input (`CGEventSourceSecondsSinceLastEventType` on the
//! HID source, the one behind `HIDIdleTime`: synthetic events do not count).
//! Input newer than [`ACTIVE`] drops the GPU share to
//! `serve.auto_yield_share`; after `serve.auto_yield_idle_secs` without
//! input, the configured share comes back. Between the two thresholds the
//! state does not change (hysteresis). Only the duty cycle changes (a sleep
//! after each command buffer), never the computation: tokens are identical.
//! The rayon pool is left alone, since it would stay stuck at the low share.
//!
//! In dynamic mode (the default, `serve.auto_yield_dynamic`), the low share
//! follows the GPU activity of other processes: `100 - theirs - 10`, clamped
//! to 10..=50 (see [`dynamic_share`]), averaged over [`WINDOW`] seconds because
//! the signal is spiky. The measure is the `accumulatedGPUTime` of each
//! `AGXDeviceUserClient` client, per pid, with our own pid excluded, read
//! in process through IOKit ([`gpu_time`]; the former `ioreg` child cost
//! about 10 ms of CPU per sample). Rejected after measurement: IOAccelerator's
//! `Device Utilization %` minus the `GPUStartTime..GPUEndTime` time of our
//! command buffers. That time includes the slices where the GPU serves
//! others, so the subtraction is wrong under contention and the share
//! oscillated between 14 and 80 % external for a constant load. Without a
//! measure, the starting share `serve.auto_yield_share` stays in place.
//!
//! Adaptive mode (`serve.auto_yield_adaptive`, opt-in) is work-conserving: it
//! ignores keyboard and mouse input and samples the other processes' GPU
//! time every second, all the time. One sample at or above [`BUSY`] lowers
//! the share at once to the dynamic share (10..=50); the configured share
//! comes back only after [`WINDOW`] samples below [`BUSY`]. A missing
//! measure falls back to `serve.auto_yield_share`, as in dynamic mode.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::Duration;

/// Yielding settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AutoYield {
    /// GPU share while yielding (10 to 100).
    pub(super) share: u8,
    /// Idle time before giving the configured share back.
    pub(super) idle: Duration,
    /// Share adjusted to the GPU activity of other processes.
    pub(super) dynamic: bool,
    /// Yield only while another process uses the GPU, whatever the input.
    pub(super) adaptive: bool,
}

/// Within this delay since the last input, the user is active.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const ACTIVE: Duration = Duration::from_secs(5);
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const POLL: Duration = Duration::from_secs(1);
/// Bounds and margin of the dynamic share, in percentage points.
const DYNAMIC_MIN: u8 = 10;
const DYNAMIC_MAX: u8 = 50;
const MARGIN: f64 = 10.0;
/// Minimum gap before changing the share (hysteresis), in points.
const HYSTERESIS: u8 = 5;
/// Averaged samples, one per [`POLL`].
const WINDOW: usize = 5;
/// External GPU use (%) from which another process counts as busy in
/// adaptive mode. Measured on an M5 Max: the idle desktop reads 7.3 to
/// 8.6 % (WindowServer alone, about 7.5 %), a light Metal window 19 to 22 %.
// NOTE: one fixed threshold between those two; a per-display baseline
// learned at idle would follow other refresh rates and resolutions.
const BUSY: f64 = 15.0;

struct State {
    /// Share from launch, SIGHUP or the most recent admin request.
    configured: u8,
    /// Low share, 100 while yielding is off.
    low: u8,
    yielding: bool,
}

static STATE: Mutex<State> = Mutex::new(State {
    configured: 100,
    low: 100,
    yielding: false,
});

fn lock() -> std::sync::MutexGuard<'static, State> {
    STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Read both values under the same lock as the yield controller.
pub(super) fn shares() -> (u8, u8) {
    let state = lock();
    // NOTE: gpu_share already includes the power cap. Guarded thermal pauses
    // are independent of duty cycle and cannot be cleared by a menu edit.
    (state.configured, saragossa::gpu_share())
}

/// Only launch and profile reload may initialize the global Rayon pool.
pub(super) fn set_configured(share: u8) {
    let mut state = lock();
    if state.yielding {
        state.set_duty(share);
    } else {
        state.configured = share;
        saragossa::set_gpu_share(share);
    }
}

/// A transient menu selection must never size the process-wide CPU pool.
pub(super) fn set_live_share(share: u8) {
    lock().set_duty(share);
}

impl State {
    fn set_duty(&mut self, share: u8) {
        self.configured = share;
        saragossa::set_gpu_duty_share(if self.yielding {
            share.min(self.low)
        } else {
            share
        });
    }
}

/// Yields on recent input, gives the share back after `idle` without input, otherwise keeps the state.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn next_state(config: AutoYield, yielding: bool, since_input: Duration) -> bool {
    if since_input < ACTIVE {
        true
    } else if since_input >= config.idle {
        false
    } else {
        yielding
    }
}

/// One thread iteration with an injected clock, `low` being the current low share:
/// `Some(state)` if the state flipped.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn step(config: AutoYield, low: u8, since_input: Duration) -> Option<bool> {
    let mut state = lock();
    let next = next_state(config, state.yielding, since_input);
    let flipped = next != state.yielding;
    if flipped || (next && low != state.low) {
        saragossa::set_gpu_duty_share(if next {
            state.configured.min(low)
        } else {
            state.configured
        });
    }
    state.low = low;
    state.yielding = next;
    flipped.then_some(next)
}

/// Control law, `external` being the average GPU use of other processes
/// (%): what they leave minus the margin, clamped to 10..=50. The `current` share
/// only changes by at least [`HYSTERESIS`] points, except to reach a bound.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn dynamic_share(external: f64, current: u8) -> u8 {
    // A fallback share outside the bounds must not survive by hysteresis.
    let current = current.clamp(DYNAMIC_MIN, DYNAMIC_MAX);
    let target = (100.0 - external - MARGIN)
        .round()
        .clamp(f64::from(DYNAMIC_MIN), f64::from(DYNAMIC_MAX)) as u8;
    if target.abs_diff(current) >= HYSTERESIS || matches!(target, DYNAMIC_MIN | DYNAMIC_MAX) {
        target
    } else {
        current
    }
}

/// Dynamic share: sliding average of external use.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
struct Controller {
    window: VecDeque<f64>,
    share: u8,
    /// Starting share, restored as soon as a measure is missing.
    fallback: u8,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl Controller {
    fn new(share: u8) -> Self {
        Self {
            window: VecDeque::with_capacity(WINDOW),
            share,
            fallback: share,
        }
    }

    /// Adds a sample; the share only moves once the window is full.
    /// Without a measure (`None`), the window empties and the starting share returns:
    /// an adapted share is never kept on a stale measure.
    fn push(&mut self, external: Option<f64>) -> u8 {
        let Some(external) = external else {
            self.window.clear();
            self.share = self.fallback;
            return self.share;
        };
        if self.window.len() == WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(external);
        if self.window.len() == WINDOW {
            let mean = self.window.iter().sum::<f64>() / WINDOW as f64;
            self.share = dynamic_share(mean, self.share);
        }
        self.share
    }
}

/// Adaptive mode: the share only drops while another process uses the GPU.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
struct Adaptive {
    window: VecDeque<f64>,
    /// Low share while yielding, `None` at the configured share.
    share: Option<u8>,
    /// Share used when the measure is missing.
    fallback: u8,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
impl Adaptive {
    fn new(fallback: u8) -> Self {
        Self {
            window: VecDeque::with_capacity(WINDOW),
            share: None,
            fallback,
        }
    }

    /// Adds a sample. A busy sample yields at once (rising edge); the
    /// configured share returns after a full window of idle samples
    /// (falling edge); in between, the low share follows the mean. Without a
    /// measure, the window empties and the fallback share applies: never
    /// 100 % on a stale measure.
    fn push(&mut self, external: Option<f64>) -> Option<u8> {
        let Some(external) = external else {
            self.window.clear();
            self.share = Some(self.fallback);
            return self.share;
        };
        if self.window.len() == WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(external);
        let mean = self.window.iter().sum::<f64>() / self.window.len() as f64;
        let peak = self.window.iter().copied().fold(0.0, f64::max);
        self.share = if external >= BUSY {
            Some(dynamic_share(
                external.max(mean),
                self.share.unwrap_or(DYNAMIC_MAX),
            ))
        } else if self.window.len() == WINDOW && peak < BUSY {
            None
        } else {
            self.share.map(|current| dynamic_share(mean, current))
        };
        self.share
    }
}

/// Publishes the adaptive low share (`None`: configured share); `true` if
/// the effective state changed.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn apply_adaptive(low: Option<u8>) -> bool {
    let mut state = lock();
    let yielding = low.is_some();
    let low = low.unwrap_or(100);
    let changed = yielding != state.yielding || (yielding && low != state.low);
    if changed {
        saragossa::set_gpu_duty_share(if yielding {
            state.configured.min(low)
        } else {
            state.configured
        });
    }
    state.low = low;
    state.yielding = yielding;
    changed
}

/// One thread iteration: `measure` (a GPU time reading) is only called while
/// yielding dynamically, then the state flips or not. Returns `Some(state)` on a flip;
/// the window then restarts from the starting share.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn tick(
    config: AutoYield,
    controller: &mut Controller,
    since_input: Duration,
    measure: impl FnOnce() -> Option<f64>,
) -> Option<bool> {
    if config.dynamic && lock().yielding {
        let external = measure();
        let before = controller.share;
        let share = controller.push(external);
        if share != before {
            match external {
                Some(external) => serve_log!(
                    "saragossa serve auto-yield: share {share} % (external GPU {external:.0} %)"
                ),
                None => serve_log!(
                    "saragossa serve auto-yield: share {share} % (GPU measurement unavailable)"
                ),
            }
        }
    }
    let flipped = step(config, controller.share, since_input);
    if let Some(yielding) = flipped {
        *controller = Controller::new(config.share);
        serve_log!(
            "saragossa serve auto-yield: {}",
            if yielding {
                "yielding the GPU"
            } else {
                "configured share restored"
            }
        );
    }
    flipped
}

/// Starts the yielding thread (macOS only).
pub(super) fn spawn(config: AutoYield) {
    #[cfg(target_os = "macos")]
    if config.adaptive {
        serve_log!(
            "saragossa serve auto-yield: adaptive, 10 to 50 % while another process uses \
             the GPU (>= {BUSY} %), configured share otherwise"
        );
        let spawned = std::thread::Builder::new()
            .name("auto-yield".into())
            .spawn(move || {
                let mut adaptive = Adaptive::new(config.share);
                let mut sampler = Sampler::new();
                // Reference reading: the first comparison is one POLL later.
                let _ = sampler.external();
                loop {
                    std::thread::sleep(POLL);
                    let external = sampler.external();
                    let share = adaptive.push(external);
                    if apply_adaptive(share) {
                        match (share, external) {
                            (None, _) => serve_log!(
                                "saragossa serve auto-yield: configured share restored \
                                 (GPU idle)"
                            ),
                            (Some(share), Some(external)) => serve_log!(
                                "saragossa serve auto-yield: share {share} % \
                                 (external GPU {external:.0} %)"
                            ),
                            (Some(share), None) => serve_log!(
                                "saragossa serve auto-yield: share {share} % \
                                 (GPU measurement unavailable)"
                            ),
                        }
                    }
                }
            });
        if let Err(error) = spawned {
            serve_log!("saragossa serve auto-yield: thread not started: {error}");
        }
        return;
    }
    #[cfg(target_os = "macos")]
    {
        serve_log!(
            "saragossa serve auto-yield: share {} % {}on user input, back after {} s idle",
            config.share,
            if config.dynamic {
                "then 10 to 50 % depending on other processes' GPU use "
            } else {
                ""
            },
            config.idle.as_secs()
        );
        let spawned = std::thread::Builder::new()
            .name("auto-yield".into())
            .spawn(move || {
                let mut controller = Controller::new(config.share);
                let mut sampler: Option<Sampler> = None;
                loop {
                    let flipped = tick(config, &mut controller, since_input(), || {
                        sampler.get_or_insert_with(Sampler::new).external()
                    });
                    if flipped.is_some() {
                        sampler = None;
                    }
                    std::thread::sleep(POLL);
                }
            });
        if let Err(error) = spawned {
            serve_log!("saragossa serve auto-yield: thread not started: {error}");
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = config;
        serve_log!("saragossa serve auto-yield: ignored outside macOS");
    }
}

/// Time elapsed since the last hardware keyboard or mouse input.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn since_input() -> Duration {
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventSourceSecondsSinceLastEventType(state: i32, event_type: u32) -> f64;
    }
    // kCGEventSourceStateHIDSystemState = 1, kCGAnyInputEventType = !0.
    // SAFETY: C function with no pointer and no shared state on the caller side.
    let secs = unsafe { CGEventSourceSecondsSinceLastEventType(1, u32::MAX) };
    // NOTE: without a graphical session the value is absurd, so it is treated as idle.
    Duration::try_from_secs_f64(secs).unwrap_or(Duration::MAX)
}

/// Cumulative GPU time (ns) per `AGXDeviceUserClient` client: (pid, registry id).
type ClientTimes = HashMap<(u32, u64), u64>;

#[cfg(target_os = "macos")]
#[allow(unsafe_code, reason = "FFI IOKit: reads the per-client GPU time")]
mod gpu_time;

/// Minimum interval between two compared readings: below it, dividing by
/// a near-zero time would amplify noise up to 100 %.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const MIN_SAMPLE_INTERVAL: Duration = Duration::from_millis(500);

/// GPU use of other processes between two readings.
#[cfg(target_os = "macos")]
struct Sampler {
    last: Option<(ClientTimes, std::time::Instant)>,
}

#[cfg(target_os = "macos")]
impl Sampler {
    fn new() -> Self {
        Self { last: None }
    }

    /// `None` if the reading fails, there is no reference reading, or the
    /// reference is less than [`MIN_SAMPLE_INTERVAL`] old (it is then kept).
    fn external(&mut self) -> Option<f64> {
        let Some(current) = gpu_time::snapshot() else {
            self.last = None;
            return None;
        };
        let now = std::time::Instant::now();
        let Some((previous, at)) = &self.last else {
            self.last = Some((current, now));
            return None;
        };
        let external = external_percent(
            previous,
            &current,
            std::process::id(),
            now.duration_since(*at),
        );
        if external.is_some() {
            self.last = Some((current, now));
        }
        external
    }
}

/// Share of the elapsed time (`elapsed`) spent on the GPU by processes
/// other than `own_pid`, clamped to 0..=100; `None` under
/// [`MIN_SAMPLE_INTERVAL`]. Deltas are taken client by
/// client present in both readings: a client that disappeared or appeared in between
/// (cumulative value with an unknown past) does not skew the others.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn external_percent(
    previous: &ClientTimes,
    current: &ClientTimes,
    own_pid: u32,
    elapsed: Duration,
) -> Option<f64> {
    if elapsed < MIN_SAMPLE_INTERVAL {
        return None;
    }
    let busy: u64 = current
        .iter()
        .filter(|((pid, _), _)| *pid != own_pid)
        .filter_map(|(client, now)| {
            previous
                .get(client)
                .map(|before| now.saturating_sub(*before))
        })
        .sum();
    Some((busy as f64 * 100.0 / elapsed.as_nanos() as f64).clamp(0.0, 100.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hysteresis_yields_on_input_and_restores_after_idle() {
        let _serial = super::super::reload::TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                *lock() = State {
                    configured: 100,
                    low: 100,
                    yielding: false,
                };
                saragossa::set_gpu_duty_share(100);
            }
        }
        let _reset = Reset;
        let config = AutoYield {
            share: 25,
            idle: Duration::from_secs(60),
            dynamic: false,
            adaptive: false,
        };
        let secs = Duration::from_secs;
        set_configured(80);
        assert_eq!(saragossa::gpu_share(), 80);
        // Idle at the start: nothing moves, even inside the band.
        assert_eq!(step(config, 25, secs(30)), None);
        assert_eq!(step(config, 25, secs(1)), Some(true));
        assert_eq!(saragossa::gpu_share(), 25);
        // Hysteresis band: neither aging input nor 59 s gives the share back.
        for since in [2, 10, 59] {
            assert_eq!(step(config, 25, secs(since)), None, "{since} s");
            assert_eq!(saragossa::gpu_share(), 25);
        }
        // SIGHUP while yielding: the new share is recorded, the low share stays.
        set_configured(90);
        assert_eq!(saragossa::gpu_share(), 25);
        set_live_share(20);
        assert_eq!(
            saragossa::gpu_share(),
            20,
            "never above the configured share"
        );
        set_live_share(90);
        assert_eq!(shares(), (90, 25));
        assert_eq!(step(config, 25, secs(60)), Some(false));
        assert_eq!(saragossa::gpu_share(), 90);
        assert_eq!(step(config, 25, secs(4)), Some(true), "new input");
        assert_eq!(step(config, 25, Duration::MAX), Some(false));
        // Dynamic share: applied while yielding, ignored otherwise.
        assert_eq!(step(config, 25, secs(1)), Some(true));
        assert_eq!(step(config, 40, secs(1)), None);
        assert_eq!(saragossa::gpu_share(), 40);
        assert_eq!(step(config, 15, Duration::MAX), Some(false));
        assert_eq!(saragossa::gpu_share(), 90);
        assert_eq!(step(config, 45, Duration::MAX), None);
        assert_eq!(saragossa::gpu_share(), 90);
    }

    #[test]
    fn dynamic_share_leaves_others_their_gpu_minus_margin() {
        // Bounds: free GPU -> 50, saturated GPU -> 10.
        assert_eq!(dynamic_share(0.0, 25), 50);
        assert_eq!(dynamic_share(100.0, 25), 10);
        assert_eq!(dynamic_share(85.0, 25), 10);
        // Linear range: 100 - external - 10.
        assert_eq!(dynamic_share(60.0, 25), 30);
        assert_eq!(dynamic_share(70.0, 50), 20);
        // Hysteresis: less than 5 points apart, the share stays.
        assert_eq!(dynamic_share(63.0, 30), 30);
        assert_eq!(dynamic_share(56.0, 30), 30);
        assert_eq!(dynamic_share(55.0, 30), 35);
        // A bound is reached even within 5 points.
        assert_eq!(dynamic_share(38.0, 48), 50);
        assert_eq!(dynamic_share(81.0, 12), 10);
        // A fallback above the cap is clamped even within the hysteresis
        // (48 is within 5 points of the clamped 50, so 50 stays).
        assert_eq!(dynamic_share(42.0, 51), 50);
        assert_eq!(dynamic_share(0.0, 80), 50);

        // Sliding average: nothing before the window is full, a spike is diluted.
        let mut controller = Controller::new(25);
        for _ in 0..WINDOW - 1 {
            assert_eq!(controller.push(Some(0.0)), 25, "incomplete window");
        }
        assert_eq!(controller.push(Some(100.0)), 50, "moyenne 20 %, pas 100 %");
        for _ in 0..WINDOW {
            controller.push(Some(80.0));
        }
        assert_eq!(controller.share, 10);
    }

    #[test]
    fn missing_measure_falls_back_to_the_starting_share() {
        let mut controller = Controller::new(25);
        for _ in 0..WINDOW {
            controller.push(Some(0.0));
        }
        assert_eq!(controller.share, 50);
        assert_eq!(controller.push(None), 25, "immediate fallback");
        // The window restarts from zero: a single measure is not enough to move again.
        assert_eq!(controller.push(Some(0.0)), 25);
    }

    #[test]
    fn external_gpu_time_excludes_the_engine_and_new_processes() {
        // Pid 7 (two clients), the engine (pid 9).
        let before = HashMap::from([((7, 0x1a), 120), ((7, 0x1b), 30), ((9, 0x2c), 500)]);
        let mut after = before.clone();
        after.insert((7, 0x1a), 120 + 600_000_000);
        after.insert((9, 0x2c), 500 + 900_000_000);
        after.insert((11, 0x4e), 5_000_000_000);
        // 0.6 s of GPU for the game in 1 s; the engine (pid 9) and the new
        // client do not count.
        let second = Duration::from_secs(1);
        let pct = external_percent(&before, &after, 9, second).expect("interval");
        assert!((pct - 60.0).abs() < 1e-9, "{pct}");
        after.insert((7, 0x1a), 120 + 3_000_000_000);
        assert_eq!(
            external_percent(&before, &after, 9, second),
            Some(100.0),
            "clamped"
        );
        assert_eq!(
            external_percent(&after, &before, 9, second),
            Some(0.0),
            "counter reset"
        );
        // First interval almost zero: no measure rather than 100 %.
        assert_eq!(
            external_percent(&before, &after, 9, Duration::from_millis(1)),
            None
        );
        assert!(external_percent(&before, &after, 9, MIN_SAMPLE_INTERVAL).is_some());
    }

    #[test]
    fn departed_client_does_not_hide_the_remaining_one() {
        // A = 10 s and B = 1 s for the same pid, then A leaves and B goes to 1.8 s:
        // 0.8 s in 1 s, not 1.8 - 11 saturated to 0.
        let s = 1_000_000_000_u64;
        let before = HashMap::from([((7, 1), 10 * s), ((7, 2), s)]);
        let after = HashMap::from([((7, 2), s * 18 / 10)]);
        let pct = external_percent(&before, &after, 9, Duration::from_secs(1)).expect("interval");
        assert!((pct - 80.0).abs() < 1e-9, "{pct}");
    }

    #[test]
    fn fixed_mode_never_measures() {
        let _serial = super::super::reload::TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                *lock() = State {
                    configured: 100,
                    low: 100,
                    yielding: false,
                };
                saragossa::set_gpu_duty_share(100);
            }
        }
        let _reset = Reset;
        let fixed = AutoYield {
            share: 25,
            idle: Duration::from_secs(60),
            dynamic: false,
            adaptive: false,
        };
        let calls = std::cell::Cell::new(0);
        let measure = || {
            calls.set(calls.get() + 1);
            Some(0.0)
        };
        let mut controller = Controller::new(25);
        let active = Duration::ZERO;
        assert_eq!(tick(fixed, &mut controller, active, measure), Some(true));
        for _ in 0..WINDOW + 2 {
            assert_eq!(tick(fixed, &mut controller, active, measure), None);
        }
        assert_eq!(calls.get(), 0, "GPU measured in fixed mode");
        assert_eq!(saragossa::gpu_share(), 25);
        // In dynamic mode, the same loop measures on every yielding iteration.
        let dynamic = AutoYield {
            dynamic: true,
            ..fixed
        };
        for _ in 0..WINDOW {
            tick(dynamic, &mut controller, active, measure);
        }
        assert_eq!(calls.get(), WINDOW);
        assert_eq!(saragossa::gpu_share(), 50, "GPU libre");
    }

    #[test]
    fn adaptive_yields_at_once_and_restores_after_an_idle_window() {
        let mut adaptive = Adaptive::new(25);
        // Idle GPU (WindowServer baseline, about 8 %): never yields.
        for _ in 0..2 * WINDOW {
            assert_eq!(adaptive.push(Some(8.6)), None);
        }
        // Rising edge: one busy sample is enough, capped like dynamic mode.
        assert_eq!(adaptive.push(Some(60.0)), Some(30), "100 - 60 - 10");
        assert_eq!(adaptive.push(Some(95.0)), Some(10), "floor");
        // Falling edge: only after a full window of idle samples.
        for left in (1..WINDOW).rev() {
            assert!(adaptive.push(Some(0.0)).is_some(), "{left} to go");
        }
        assert_eq!(adaptive.push(Some(0.0)), None, "configured share");
        // A light but busy client (at the threshold) still caps the share at 50.
        assert_eq!(adaptive.push(Some(BUSY)), Some(50));
        // While yielding, idle samples do not raise the share above the cap.
        assert_eq!(adaptive.push(Some(1.0)), Some(50));
    }

    #[test]
    fn adaptive_falls_back_without_a_measure() {
        let mut adaptive = Adaptive::new(25);
        assert_eq!(adaptive.push(Some(0.0)), None);
        assert_eq!(adaptive.push(None), Some(25), "never 100 % unmeasured");
        // The window restarts: one idle sample does not restore the share.
        assert_eq!(adaptive.push(Some(0.0)), Some(50), "cap, not 100");
        for _ in 1..WINDOW {
            adaptive.push(Some(0.0));
        }
        assert_eq!(adaptive.share, None);
    }

    #[test]
    fn adaptive_share_never_exceeds_the_configured_one() {
        let _serial = super::super::reload::TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                *lock() = State {
                    configured: 100,
                    low: 100,
                    yielding: false,
                };
                saragossa::set_gpu_duty_share(100);
            }
        }
        let _reset = Reset;
        set_configured(80);
        assert!(!apply_adaptive(None), "idle at the start: no change");
        assert_eq!(saragossa::gpu_share(), 80);
        assert!(apply_adaptive(Some(30)));
        assert_eq!(saragossa::gpu_share(), 30);
        assert!(!apply_adaptive(Some(30)));
        set_configured(20);
        assert_eq!(saragossa::gpu_share(), 20, "SIGHUP below the low share");
        set_configured(90);
        assert!(apply_adaptive(None));
        assert_eq!(saragossa::gpu_share(), 90);
    }

    /// In-process read of the per-client GPU time: same clients as `ioreg`,
    /// and its CPU cost (printed). Needs a GPU session (not a headless runner).
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "reads the live IORegistry"]
    fn in_process_gpu_time_matches_ioreg_and_is_cheap() {
        let before = gpu_time::snapshot().expect("AGX clients");
        let ioreg = std::process::Command::new("/usr/sbin/ioreg")
            .args(["-r", "-c", "AGXDeviceUserClient", "-d", "1", "-w0"])
            .output()
            .expect("ioreg");
        let after = gpu_time::snapshot().expect("AGX clients");
        assert!(after.values().any(|&time| time > 0), "{after:?}");
        // (pid, registry id) of each ioreg block, and whether it has a counter.
        let text = String::from_utf8_lossy(&ioreg.stdout);
        let mut listed = std::collections::HashSet::new();
        let mut counted = std::collections::HashSet::new();
        for block in text.split("+-o ").skip(1) {
            let header = block.lines().next().unwrap_or_default();
            let id = header
                .split(", id 0x")
                .nth(1)
                .and_then(|rest| rest.split(',').next())
                .and_then(|hex| u64::from_str_radix(hex, 16).ok());
            let pid = block
                .split("\"IOUserClientCreator\" = \"pid ")
                .nth(1)
                .and_then(|rest| rest.split(',').next())
                .and_then(|pid| pid.parse::<u32>().ok());
            if let (Some(pid), Some(id)) = (pid, id) {
                listed.insert((pid, id));
                if block.contains("\"accumulatedGPUTime\"=") {
                    counted.insert((pid, id));
                }
            }
        }
        // Clients may come and go between the three reads: a client seen by
        // both snapshots is listed by ioreg, and a counted ioreg client is in
        // one of the snapshots.
        for client in before.keys().filter(|client| after.contains_key(client)) {
            assert!(listed.contains(client), "{client:?} not listed by ioreg");
        }
        for client in &counted {
            assert!(
                before.contains_key(client) || after.contains_key(client),
                "{client:?} missed by the in-process read"
            );
        }
        let snapshot = after;
        let cpu = || {
            let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
            // SAFETY: valid out pointer for getrusage on this thread.
            #[allow(unsafe_code)]
            let usage = unsafe {
                libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
                usage.assume_init()
            };
            let micros = |t: libc::timeval| t.tv_sec as f64 * 1e6 + f64::from(t.tv_usec);
            micros(usage.ru_utime) + micros(usage.ru_stime)
        };
        const SAMPLES: u32 = 200;
        let (wall, before) = (std::time::Instant::now(), cpu());
        for _ in 0..SAMPLES {
            assert!(gpu_time::snapshot().is_some());
        }
        let per_sample = (cpu() - before) / f64::from(SAMPLES);
        eprintln!(
            "in-process sample: {per_sample:.0} us CPU, {:.0} us wall ({} clients)",
            wall.elapsed().as_micros() as f64 / f64::from(SAMPLES),
            snapshot.len()
        );
        assert!(per_sample < 2_000.0, "{per_sample} us per sample");
    }
}
