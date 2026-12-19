//! Wake long GPU duty sleeps without waiting for the next engine callback.

use saragossa::runtime_flags::DutyInterruptGuard;

use super::dispatch::ServeStream;

/// A persistent cancellation or drain must also interrupt sleeps started after
/// the event, for example when it arrived during a running command buffer.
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
/// Interrupt only when every watched stream confirms a disconnect; an empty
/// watch never interrupts on disconnect.
/// EOF is not abandonment: a write-half-closed HTTP client may still want its reply.
pub(super) fn watch_http<'a, S: ServeStream>(
    streams: impl Iterator<Item = &'a S>,
) -> DutyInterruptGuard {
    let streams: Vec<_> = streams
        .filter_map(|stream| match stream.try_clone_stream() {
            Ok(stream) => Some(stream),
            Err(error) => {
                serve_log!("saragossa serve: cannot watch duty disconnect: {error}");
                None
            }
        })
        .collect();
    watch(move || !streams.is_empty() && streams.iter().all(|stream| stream.duty_disconnected()))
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
    read < 0
        && matches!(
            std::io::Error::last_os_error().kind(),
            std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::BrokenPipe
                | std::io::ErrorKind::NotConnected
        )
}

#[cfg(test)]
pub(super) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(super) fn assert_wakes(trigger: impl FnOnce(), check: impl FnMut() -> bool) {
    use saragossa::runtime_flags::duty_sleep_with;
    use std::time::Duration;

    let mut slept = Duration::ZERO;
    let mut trigger = Some(trigger);
    let interrupted = duty_sleep_with(
        12_000_000_000,
        |slice| {
            slept += slice;
            if let Some(trigger) = trigger.take() {
                trigger();
            }
        },
        check,
    );
    assert!(interrupted, "serve event did not wake the duty sleep");
    assert!(slept <= Duration::from_millis(100));
    assert_eq!(slept, Duration::from_millis(20));
}

#[cfg(test)]
pub(super) fn assert_pays_debt(trigger: impl FnOnce()) {
    use saragossa::runtime_flags::{duty_request_interrupted, duty_sleep_with, duty_wake_epoch};
    use std::time::Duration;

    let epoch = duty_wake_epoch();
    let mut slept = Duration::ZERO;
    let mut trigger = Some(trigger);
    let interrupted = duty_sleep_with(
        12_000_000_000,
        |slice| {
            slept += slice;
            if let Some(trigger) = trigger.take() {
                trigger();
            }
        },
        || duty_request_interrupted() || duty_wake_epoch() != epoch,
    );
    assert!(!interrupted, "serve event forgave the remaining duty debt");
    assert_eq!(slept, Duration::from_secs(12));
    assert_eq!(duty_wake_epoch(), epoch);
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use saragossa::runtime_flags::{duty_request_interrupted, duty_wake_epoch};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;

    #[test]
    #[allow(unsafe_code)]
    fn http_reset_interrupts_its_own_sleep() -> std::io::Result<()> {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let client = TcpStream::connect(listener.local_addr()?)?;
        let (server, _) = listener.accept()?;
        let linger = libc::linger {
            l_onoff: 1,
            l_linger: 0,
        };
        // SAFETY: the connected socket stays open and `linger` has the size,
        // alignment and lifetime required by SO_LINGER for this call.
        let result = unsafe {
            libc::setsockopt(
                client.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_LINGER,
                (&linger as *const libc::linger).cast(),
                std::mem::size_of_val(&linger) as libc::socklen_t,
            )
        };
        if result != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let _watch = watch_http(std::iter::once(&server));
        let epoch = duty_wake_epoch();
        assert_wakes(
            || {
                drop(client);
                let mut socket = libc::pollfd {
                    fd: server.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                // SAFETY: `socket` is a live, aligned pollfd and the server
                // stays open. Poll waits for the reset without consuming it.
                assert_eq!(unsafe { libc::poll(&mut socket, 1, 1000) }, 1);
            },
            duty_request_interrupted,
        );
        assert_eq!(duty_wake_epoch(), epoch);
        Ok(())
    }

    #[test]
    #[allow(unsafe_code)]
    fn http_batch_reset_interrupts_only_when_all_clients_reset() -> std::io::Result<()> {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        for reset_count in [1, 2] {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let mut clients = Vec::new();
            let mut servers = Vec::new();
            for _ in 0..2 {
                let client = TcpStream::connect(listener.local_addr()?)?;
                let (server, _) = listener.accept()?;
                let linger = libc::linger {
                    l_onoff: 1,
                    l_linger: 0,
                };
                // SAFETY: the connected socket stays open and `linger` has the
                // size, alignment and lifetime required by SO_LINGER for this call.
                let result = unsafe {
                    libc::setsockopt(
                        client.as_raw_fd(),
                        libc::SOL_SOCKET,
                        libc::SO_LINGER,
                        (&linger as *const libc::linger).cast(),
                        std::mem::size_of_val(&linger) as libc::socklen_t,
                    )
                };
                if result != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                clients.push(client);
                servers.push(server);
            }
            let _watch = watch_http(servers.iter());
            let epoch = duty_wake_epoch();
            let reset = || {
                for (client, server) in clients.drain(..reset_count).zip(&servers) {
                    drop(client);
                    let mut socket = libc::pollfd {
                        fd: server.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: `socket` is a live, aligned pollfd and the server
                    // stays open. Poll waits for the reset without consuming it.
                    assert_eq!(unsafe { libc::poll(&mut socket, 1, 1000) }, 1);
                }
            };
            if reset_count == 1 {
                assert_pays_debt(reset);
            } else {
                assert_wakes(reset, duty_request_interrupted);
            }
            assert_eq!(duty_wake_epoch(), epoch);
        }
        Ok(())
    }

    #[test]
    fn http_empty_watch_pays_the_full_debt() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let _watch = watch_http(std::iter::empty::<&TcpStream>());
        assert_pays_debt(|| {});
    }

    #[test]
    fn http_quiet_close_pays_the_full_debt() -> std::io::Result<()> {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let (client, server) = UnixStream::pair()?;
        let _watch = watch_http(std::iter::once(&server));
        assert!(!duty_request_interrupted());
        assert_pays_debt(|| drop(client));
        assert!(!duty_request_interrupted());
        Ok(())
    }

    #[test]
    fn http_half_close_pays_the_full_debt_and_delivers_the_reply() -> std::io::Result<()> {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let (mut client, mut server) = UnixStream::pair()?;
        let _watch = watch_http(std::iter::once(&server));
        assert_pays_debt(|| {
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
