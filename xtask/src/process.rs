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
    clock: Option<&mpsc::Sender<Gate>>,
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
        if let Some(clock) = clock {
            for i in start..output.len() {
                if output[i] == b'\n' {
                    let event = match &output[line..i] {
                        b"XTASK_GATE_WAIT" => Some(Gate::Wait),
                        b"XTASK_GATE_DONE" => Some(Gate::Done),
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

fn watchdog(clock: mpsc::Receiver<Gate>, seconds: u64, test: &str, group: libc::pid_t) {
    let mut remaining = Duration::from_secs(seconds);
    let mut waiting = false;
    loop {
        // Bound a lost gate as well: 30 minutes plus one sensor sweep.
        let budget = if waiting {
            Duration::from_secs(1830)
        } else {
            remaining
        };
        let start = Instant::now();
        match clock.recv_timeout(budget) {
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if waiting {
                    eprintln!("\nError: {test} admission gate stalled");
                } else {
                    eprintln!("\nError: {test} timed out after {seconds}s");
                }
                // SAFETY: Only our own verified worker group is terminated.
                // gpulock and the parent recording failure.json live outside it.
                unsafe { libc::killpg(group, libc::SIGKILL) };
                return;
            }
            Ok(event) => {
                if !waiting {
                    remaining = remaining.saturating_sub(start.elapsed());
                }
                waiting = matches!(event, Gate::Wait);
            }
        }
    }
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
    let mut child = cmd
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
        let stdout = capture(stdout, io::stdout(), Some(&clock));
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
        input.extend_from_slice(b"\nXTASK_GATE_WAIT\nnot XTASK_GATE_DONE\nXTASK_GATE_DONE\ntail");
        let (clock, events) = mpsc::channel();
        let mut log = vec![];
        let captured = capture(input.as_slice(), &mut log, Some(&clock)).unwrap();
        assert_eq!(log, input);
        assert_eq!(captured, input);
        assert!(matches!(events.try_recv(), Ok(Gate::Wait)));
        assert!(matches!(events.try_recv(), Ok(Gate::Done)));
        assert!(events.try_recv().is_err());
    }
}
