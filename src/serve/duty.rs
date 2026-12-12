//! Wake long GPU duty sleeps without waiting for the next engine callback.

use saragossa::runtime_flags::DutyInterruptGuard;

use super::dispatch::ServeStream;

/// A persistent cancellation or drain must also interrupt sleeps started after
/// its wake epoch, for example when it arrived during a running command buffer.
pub(super) fn watch(check: impl Fn() -> bool + 'static) -> DutyInterruptGuard {
    DutyInterruptGuard::new(move || {
        #[cfg(unix)]
        if super::relay::draining() {
            return true;
        }
        check()
    })
}

/// Keep owned socket handles so the engine can probe disconnects during sleep.
/// EOF only wakes once: a write-half-closed HTTP client may still want its reply.
pub(super) fn watch_http<'a, S: ServeStream>(
    streams: impl Iterator<Item = &'a S>,
) -> DutyInterruptGuard {
    let streams: Vec<_> = streams
        .filter_map(|stream| match stream.try_clone_stream() {
            Ok(stream) => Some((stream, std::cell::Cell::new(false))),
            Err(error) => {
                eprintln!("saragossa serve: cannot watch duty disconnect: {error}");
                None
            }
        })
        .collect();
    watch(move || {
        streams.iter().any(|(stream, seen)| {
            if !seen.get() && stream.duty_disconnected() {
                seen.set(true);
                saragossa::runtime_flags::duty_wake();
                true
            } else {
                false
            }
        })
    })
}

/// Peek without consuming request bytes or changing the socket's blocking mode.
#[cfg(unix)]
#[allow(unsafe_code)]
pub(super) fn disconnected(fd: std::os::fd::RawFd) -> bool {
    let mut byte = 0_u8;
    // SAFETY: the caller holds the socket open; `byte` is a writable one-byte
    // buffer alive through recv. MSG_PEEK leaves the stream's data untouched.
    let read = unsafe {
        libc::recv(
            fd,
            (&mut byte as *mut u8).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    read == 0
        || (read < 0
            && matches!(
                std::io::Error::last_os_error().kind(),
                std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::NotConnected
            ))
}

#[cfg(all(test, unix))]
pub(super) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(super) fn assert_wakes(trigger: impl FnOnce()) {
    use saragossa::runtime_flags::{duty_request_interrupted, duty_sleep_with, duty_wake_epoch};
    use std::cell::Cell;
    use std::time::Duration;

    let epoch = Cell::new(duty_wake_epoch());
    let fired = Cell::new(false);
    let slept = Cell::new(Duration::ZERO);
    let mut trigger = Some(trigger);
    let interrupted = duty_sleep_with(
        12_000_000_000,
        |slice| {
            slept.set(slept.get() + slice);
            if let Some(trigger) = trigger.take() {
                epoch.set(duty_wake_epoch());
                trigger();
                fired.set(true);
            }
        },
        || fired.get() && (duty_request_interrupted() || duty_wake_epoch() != epoch.get()),
    );
    assert!(interrupted, "serve event did not wake the duty sleep");
    assert_ne!(
        duty_wake_epoch(),
        epoch.get(),
        "serve event did not bump the epoch"
    );
    assert!(slept.get() <= Duration::from_millis(100));
    assert_eq!(slept.get(), Duration::from_millis(20));
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use saragossa::runtime_flags::duty_request_interrupted;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    #[test]
    fn http_disconnect_wakes_the_sleep() -> std::io::Result<()> {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let (client, server) = UnixStream::pair()?;
        let _watch = watch_http(std::iter::once(&server));
        assert!(!duty_request_interrupted());
        assert_wakes(|| drop(client));
        assert!(!duty_request_interrupted(), "EOF only wakes once");
        Ok(())
    }

    #[test]
    fn http_half_close_wakes_without_losing_the_reply() -> std::io::Result<()> {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let (mut client, mut server) = UnixStream::pair()?;
        let _watch = watch_http(std::iter::once(&server));
        assert_wakes(|| {
            client
                .shutdown(std::net::Shutdown::Write)
                .expect("invariant: connected socket")
        });
        server.write_all(b"ok")?;
        let mut reply = [0; 2];
        client.read_exact(&mut reply)?;
        assert_eq!(&reply, b"ok");
        assert!(!duty_request_interrupted());
        Ok(())
    }

    #[test]
    fn disconnect_probe_does_not_consume_data() -> std::io::Result<()> {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let (mut client, mut server) = UnixStream::pair()?;
        let _watch = watch_http(std::iter::once(&server));
        client.write_all(b"x")?;
        assert!(!duty_request_interrupted());
        let mut byte = [0];
        server.read_exact(&mut byte)?;
        assert_eq!(&byte, b"x");
        Ok(())
    }
}
