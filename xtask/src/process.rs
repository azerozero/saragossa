//! Keep the launcher separate from the process group owned by gpulock.
use anyhow::{bail, ensure, Context, Result};
use std::{
    io::{self, Read, Write},
    os::unix::process::CommandExt,
    process::{Command, ExitStatus, Output, Stdio},
    sync::{
        atomic::{AtomicI32, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

static INTERRUPT: AtomicI32 = AtomicI32::new(0);

extern "C" fn interrupted(signal: libc::c_int) {
    INTERRUPT.store(signal, Ordering::Relaxed);
}

pub fn install() -> Result<()> {
    for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: The C handler has static lifetime and only stores an atomic integer.
        if unsafe { libc::signal(signal, interrupted as *const () as libc::sighandler_t) }
            == libc::SIG_ERR
        {
            return Err(io::Error::last_os_error().into());
        }
    }
    Ok(())
}

pub fn check() -> Result<()> {
    match INTERRUPT.load(Ordering::Relaxed) {
        0 => Ok(()),
        libc::SIGINT => bail!("campaign interrupted by SIGINT"),
        libc::SIGHUP => bail!("campaign interrupted by SIGHUP"),
        _ => bail!("campaign interrupted by SIGTERM"),
    }
}

#[derive(Clone, Copy)]
pub enum Group {
    Build,
    GpuLock,
}

pub fn run(cmd: &mut Command, group: Group) -> Result<ExitStatus> {
    check()?;
    let mut child = cmd.process_group(0).spawn()?;
    let mut sent: Option<Instant> = None;
    loop {
        if let Some(status) = child.try_wait()? {
            // A successful worker has written a complete record. Validate and
            // checkpoint it before the campaign observes a late interrupt.
            if !status.success() || matches!(group, Group::Build) {
                check()?;
            }
            return Ok(status);
        }
        let signal = INTERRUPT.load(Ordering::Relaxed);
        if signal != 0 && sent.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
            // gpulock escalates on a second signal and must stay alive to
            // reap its worker session and release the lock. Cargo has no relay.
            let signal = match (group, sent) {
                (Group::Build, Some(_)) => libc::SIGKILL,
                _ => signal,
            };
            // SAFETY: The unreaped child leads the dedicated group we created.
            unsafe { libc::killpg(child.id() as libc::pid_t, signal) };
            sent = Some(Instant::now());
        }
        thread::sleep(Duration::from_millis(50));
    }
}

enum Gate {
    Wait,
    Done,
}

// Forward even an unterminated diagnostic before a timeout can kill the
// worker. Keep the two streams separate for result and skip validation.
fn capture(
    mut pipe: impl Read,
    mut log: impl Write,
    clock: Option<(&mpsc::Sender<Gate>, &[u8])>,
) -> io::Result<Vec<u8>> {
    let mut output = Vec::new();
    let mut chunk = [0; 8192];
    let mut line = 0;
    loop {
        let n = pipe.read(&mut chunk)?;
        if n == 0 {
            return Ok(output);
        }
        log.write_all(&chunk[..n])?;
        log.flush()?;
        let start = output.len();
        output.extend_from_slice(&chunk[..n]);
        if let Some((clock, prefix)) = clock {
            for i in start..output.len() {
                if output[i] == b'\n' {
                    let event = match output[line..i].strip_prefix(prefix) {
                        Some(b"XTASK_GATE_WAIT") => Some(Gate::Wait),
                        Some(b"XTASK_GATE_DONE") => Some(Gate::Done),
                        _ => None,
                    };
                    line = i + 1;
                    if let Some(event) = event {
                        let _ = clock.send(event);
                    }
                }
            }
        }
    }
}

struct TestClock {
    running_since: Instant,
    remaining: Duration,
    gate_deadline: Option<Instant>,
}

impl TestClock {
    fn new(seconds: u64) -> Self {
        Self {
            running_since: Instant::now(),
            remaining: Duration::from_secs(seconds),
            gate_deadline: None,
        }
    }

    fn budget(&self, now: Instant) -> Duration {
        match self.gate_deadline {
            Some(deadline) => deadline.saturating_duration_since(now),
            None => self.remaining.saturating_sub(now - self.running_since),
        }
    }

    fn observe(&mut self, event: Gate, now: Instant) {
        match (event, self.gate_deadline) {
            (Gate::Wait, None) => {
                self.remaining = self.budget(now);
                // Allow one final sensor sweep beyond the admission timeout.
                self.gate_deadline = Some(now + Duration::from_secs(1830));
            }
            (Gate::Done, Some(_)) => {
                self.running_since = now;
                self.gate_deadline = None;
            }
            _ => {}
        }
    }
}

fn watchdog(clock: mpsc::Receiver<Gate>, seconds: u64, test: &str, group: libc::pid_t) {
    let mut timer = TestClock::new(seconds);
    loop {
        let budget = timer.budget(Instant::now());
        if budget.is_zero() {
            break;
        }
        match clock.recv_timeout(budget) {
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
            Err(mpsc::RecvTimeoutError::Timeout) => break,
            Ok(event) => {
                let now = Instant::now();
                if timer.budget(now).is_zero() {
                    break;
                }
                timer.observe(event, now);
            }
        }
    }
    if timer.gate_deadline.is_some() {
        eprintln!("\nError: {test} admission gate stalled");
    } else {
        eprintln!("\nError: {test} timed out after {seconds}s");
    }
    // SAFETY: Only our own verified worker group is terminated.
    // gpulock and the parent recording failure.json live outside it.
    unsafe { libc::killpg(group, libc::SIGKILL) };
}

/// The worker leads the session created by gpulock. Keep the time wrapper,
/// libtest and its gate in that group, including on a parent interruption.
pub fn timed_output(cmd: &mut Command, test: &str, seconds: u64) -> Result<Output> {
    let group = std::process::id() as libc::pid_t;
    // SAFETY: getpgrp takes no arguments and retains no references.
    ensure!(
        unsafe { libc::getpgrp() } == group,
        "worker requires a dedicated process group"
    );
    // libtest relays the gate on stdout alongside arbitrary test output.
    let prefix = format!("[gate-{:016x}] ", getrandom::u64()?);
    let mut child = cmd
        .env("XTASK_GATE_PREFIX", &prefix)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout = child.stdout.take().context("missing libtest stdout")?;
    let stderr = child.stderr.take().context("missing libtest stderr")?;
    thread::scope(|scope| {
        let (clock, events) = mpsc::channel();
        scope.spawn(move || watchdog(events, seconds, test, group));
        let stderr = scope.spawn(move || capture(stderr, io::stderr(), None));
        let stdout = capture(stdout, io::stdout(), Some((&clock, prefix.as_bytes())));
        let status = child.wait();
        let stderr = stderr
            .join()
            .map_err(|_| anyhow::anyhow!("libtest stderr reader failed"))?;
        drop(clock);
        Ok(Output {
            status: status?,
            stdout: stdout?,
            stderr: stderr?,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_lines_can_span_pipe_reads_without_changing_the_log() {
        let mut input = vec![b'x'; 8190];
        input.extend_from_slice(b"\n[gate-1] XTASK_GATE_WAIT\nXTASK_GATE_WAIT\n");
        input.extend_from_slice(b"[gate-2] XTASK_GATE_DONE\n[gate-1] XTASK_GATE_DONE\ntail");
        let (clock, events) = mpsc::channel();
        let mut log = vec![];
        let captured = capture(input.as_slice(), &mut log, Some((&clock, b"[gate-1] "))).unwrap();
        assert_eq!(log, input);
        assert_eq!(captured, input);
        assert!(matches!(events.try_recv(), Ok(Gate::Wait)));
        assert!(matches!(events.try_recv(), Ok(Gate::Done)));
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn repeated_markers_cannot_extend_either_deadline() {
        let mut timer = TestClock::new(10);
        let start = timer.running_since;
        let at = |seconds| start + Duration::from_secs(seconds);
        timer.observe(Gate::Wait, at(3));
        timer.observe(Gate::Wait, at(1800));
        assert_eq!(timer.budget(at(1832)), Duration::from_secs(1));
        timer.observe(Gate::Done, at(1832));
        timer.observe(Gate::Done, at(1834));
        assert_eq!(timer.budget(at(1834)), Duration::from_secs(5));
        timer.observe(Gate::Wait, at(1835));
        assert_eq!(timer.budget(at(1835)), Duration::from_secs(1830));
        timer.observe(Gate::Wait, at(3664));
        assert_eq!(timer.budget(at(3665)), Duration::ZERO);
    }
}
