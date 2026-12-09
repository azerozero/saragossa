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
//! the signal is spiky. The measure comes from `ioreg`: the
//! `accumulatedGPUTime` of each `AGXDeviceUserClient` client, per pid, with
//! our own pid excluded. Rejected after measurement: IOAccelerator's
//! `Device Utilization %` minus the `GPUStartTime..GPUEndTime` time of our
//! command buffers. That time includes the slices where the GPU serves
//! others, so the subtraction is wrong under contention and the share
//! oscillated between 14 and 80 % external for a constant load. Without a
//! measure (no ioreg), the starting share `serve.auto_yield_share` stays in
//! place.
//! `serve.auto_yield_share` reste en place.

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

struct State {
    /// Share from launch or the last SIGHUP.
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

/// Publishes the configured share (launch, SIGHUP); while yielding, the low share stays.
pub(super) fn set_configured(share: u8) {
    let mut state = lock();
    state.configured = share;
    if state.yielding {
        saragossa::set_gpu_duty_share(share.min(state.low));
    } else {
        saragossa::set_gpu_share(share);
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

/// One thread iteration: `measure` (an `ioreg` reading) is only called while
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
                Some(external) => eprintln!(
                    "saragossa serve auto-yield: share {share} % (external GPU {external:.0} %)"
                ),
                None => eprintln!(
                    "saragossa serve auto-yield: share {share} % (GPU measurement unavailable)"
                ),
            }
        }
    }
    let flipped = step(config, controller.share, since_input);
    if let Some(yielding) = flipped {
        *controller = Controller::new(config.share);
        eprintln!(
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
    {
        eprintln!(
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
            eprintln!("saragossa serve auto-yield: thread not started: {error}");
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = config;
        eprintln!("saragossa serve auto-yield: ignored outside macOS");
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

/// Maximum delay of an `ioreg` reading (about twenty ms normally).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const IOREG_TIMEOUT: Duration = Duration::from_millis(500);

/// Minimum interval between two compared readings: below it, dividing by
/// a near-zero time would amplify noise up to 100 %.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const MIN_SAMPLE_INTERVAL: Duration = Duration::from_millis(500);

/// GPU use of other processes between two `ioreg` readings.
#[cfg(target_os = "macos")]
struct Sampler {
    last: Option<(ClientTimes, std::time::Instant)>,
}

#[cfg(target_os = "macos")]
impl Sampler {
    fn new() -> Self {
        Self { last: None }
    }

    /// `None` if `ioreg` fails, there is no reference reading, or the reference
    /// is less than [`MIN_SAMPLE_INTERVAL`] old (it is then kept). Both
    /// readings are dated at the same point, after `ioreg`.
    fn external(&mut self) -> Option<f64> {
        let Some(current) = gpu_time_snapshot() else {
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

#[cfg(target_os = "macos")]
fn gpu_time_snapshot() -> Option<ClientTimes> {
    let mut command = std::process::Command::new("/usr/sbin/ioreg");
    command.args(["-r", "-c", "AGXDeviceUserClient", "-d", "1", "-w0"]);
    let stdout = output_within(command, IOREG_TIMEOUT)?;
    gpu_time_by_client(&String::from_utf8_lossy(&stdout))
}

/// Standard output of a command that succeeded in time, otherwise `None`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn output_within(mut command: std::process::Command, timeout: Duration) -> Option<Vec<u8>> {
    use std::process::Stdio;
    let child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    collect_within(child, timeout)
}

/// Waits for `child` at most `timeout`; beyond that, or if the reader thread
/// does not start, the child is killed then reaped. The thread reads the output so
/// that a full pipe does not block the child.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn collect_within(mut child: std::process::Child, timeout: Duration) -> Option<Vec<u8>> {
    use std::io::Read;
    let abort = |child: &mut std::process::Child| {
        let _ = child.kill();
        let _ = child.wait();
        None
    };
    let Some(mut stdout) = child.stdout.take() else {
        return abort(&mut child);
    };
    let reader = std::thread::Builder::new()
        .name("auto-yield-ioreg".into())
        .spawn(move || {
            let mut buffer = Vec::new();
            stdout.read_to_end(&mut buffer).map(|_| buffer)
        });
    let Ok(reader) = reader else {
        return abort(&mut child);
    };
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let output = reader.join().ok()?.ok()?;
                return status.success().then_some(output);
            }
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            // NOTE: the reader thread ends when the pipe closes.
            _ => return abort(&mut child),
        }
    }
}

/// Cumulative GPU time (`accumulatedGPUTime`, ns) of each client: a block
/// `+-o AGXDeviceUserClient <class …, id 0x…>` carries its `IOUserClientCreator`.
/// `None` if no client is recognized: measure unavailable, not an idle GPU
/// (WindowServer always has a client).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn gpu_time_by_client(ioreg: &str) -> Option<ClientTimes> {
    const PID: &str = "\"IOUserClientCreator\" = \"pid ";
    const TIME: &str = "\"accumulatedGPUTime\"=";
    const ID: &str = ", id 0x";
    let digits = |text: &str, radix: u32| -> Option<u64> {
        let end = text
            .find(|c: char| !c.is_digit(radix))
            .unwrap_or(text.len());
        u64::from_str_radix(&text[..end], radix).ok()
    };
    let mut times = HashMap::new();
    for client in ioreg.split("+-o ").skip(1) {
        let header = client.lines().next().unwrap_or_default();
        let id = header
            .find(ID)
            .and_then(|at| digits(&header[at + ID.len()..], 16));
        let pid = client
            .find(PID)
            .and_then(|at| digits(&client[at + PID.len()..], 10))
            .and_then(|pid| u32::try_from(pid).ok());
        let (Some(id), Some(pid)) = (id, pid) else {
            continue;
        };
        let counters: Vec<u64> = client
            .match_indices(TIME)
            .filter_map(|(at, _)| digits(&client[at + TIME.len()..], 10))
            .collect();
        if !counters.is_empty() {
            times.insert((pid, id), counters.iter().sum());
        }
    }
    (!times.is_empty()).then_some(times)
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
        set_configured(20);
        assert_eq!(
            saragossa::gpu_share(),
            20,
            "never above the configured share"
        );
        set_configured(90);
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
        // ioreg key order is arbitrary: AppUsage before or after the pid.
        let ioreg = r#"+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x1a, !registered>
    {
      "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=100},{"API"="Metal","accumulatedGPUTime"=20})
      "IOUserClientCreator" = "pid 7, game"
    }
+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x1b, !registered>
    {
      "IOUserClientCreator" = "pid 7, game"
      "AppUsage" = ({"API"="Metal","lastSubmittedTime"=5,"accumulatedGPUTime"=30})
    }
+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x2c, !registered>
    {
      "IOUserClientCreator" = "pid 9, saragossa"
      "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=500})
    }
+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x3d, !registered>
    {
      "AppUsage" = ()
    }"#;
        let before = gpu_time_by_client(ioreg).expect("clients");
        assert_eq!(
            before,
            HashMap::from([((7, 0x1a), 120), ((7, 0x1b), 30), ((9, 0x2c), 500)])
        );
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
    fn unrecognised_ioreg_output_is_unavailable_not_idle() {
        assert_eq!(gpu_time_by_client(""), None);
        assert_eq!(gpu_time_by_client("+-o IOService  <class IOService>"), None);
        let no_counter = "+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x1a>\n  \"IOUserClientCreator\" = \"pid 7, game\"\n  \"AppUsage\" = ()";
        assert_eq!(gpu_time_by_client(no_counter), None);
    }

    // Utilise /bin/sleep, /bin/ps et /bin/echo : absents sous Windows.
    #[cfg(unix)]
    #[test]
    fn slow_collector_is_killed_and_reaped_at_the_deadline() {
        use std::process::{Command, Stdio};
        let child = Command::new("/bin/sleep")
            .arg("5")
            .stdout(Stdio::piped())
            .spawn()
            .expect("sleep");
        let pid = child.id().to_string();
        let started = std::time::Instant::now();
        assert_eq!(collect_within(child, Duration::from_millis(100)), None);
        let elapsed = started.elapsed();
        assert!(
            (Duration::from_millis(100)..Duration::from_millis(400)).contains(&elapsed),
            "{elapsed:?}"
        );
        // Reaped: neither alive nor zombie, `ps` no longer finds it.
        let ps = Command::new("/bin/ps")
            .args(["-o", "stat=", "-p", &pid])
            .output()
            .expect("ps");
        assert!(
            !ps.status.success(),
            "{}",
            String::from_utf8_lossy(&ps.stdout)
        );
        assert!(ps.stdout.is_empty());

        let mut echo = Command::new("/bin/echo");
        echo.arg("ok");
        assert_eq!(
            output_within(echo, Duration::from_secs(5)).as_deref(),
            Some(&b"ok\n"[..])
        );
        assert_eq!(
            output_within(Command::new("/usr/bin/false"), Duration::from_secs(5)),
            None
        );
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
        assert_eq!(calls.get(), 0, "ioreg launched in fixed mode");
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
}
