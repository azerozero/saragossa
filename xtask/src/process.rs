//! Keep the launcher separate from the process group owned by gpulock.
use anyhow::{bail, ensure, Result};
use std::{
    io,
    os::unix::process::CommandExt,
    process::{Child, Command, ExitStatus, Output},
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
    for signal in [libc::SIGTERM, libc::SIGINT] {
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
        _ => bail!("campaign interrupted by SIGTERM"),
    }
}

pub fn launch(cmd: &mut Command) -> Result<Child> {
    check()?;
    Ok(cmd.process_group(0).spawn()?)
}

pub fn wait(child: &mut Child) -> Result<ExitStatus> {
    let mut sent: Option<Instant> = None;
    loop {
        if let Some(status) = child.try_wait()? {
            check()?;
            return Ok(status);
        }
        let signal = INTERRUPT.load(Ordering::Relaxed);
        if signal != 0 && sent.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
            // gpulock forwards to its separate worker session and escalates
            // on a second signal. Let it reap survivors and release the lock.
            // SAFETY: launch created a dedicated group led by this unreaped child.
            unsafe { libc::killpg(child.id() as libc::pid_t, signal) };
            sent = Some(Instant::now());
        }
        thread::sleep(Duration::from_millis(50));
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
    let (done, timer) = mpsc::channel::<()>();
    thread::scope(|scope| {
        scope.spawn(move || {
            if matches!(
                timer.recv_timeout(Duration::from_secs(seconds)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ) {
                eprintln!("Error: {test} timed out after {seconds}s");
                // SAFETY: Only our own verified worker group is terminated.
                // gpulock and the parent recording failure.json live outside it.
                unsafe { libc::killpg(group, libc::SIGKILL) };
            }
        });
        let result = cmd.output();
        drop(done);
        Ok(result?)
    })
}
