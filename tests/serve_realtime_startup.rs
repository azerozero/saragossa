//! Startup of the realtime test server, without weights or a Metal device.
#![cfg(unix)]

#[path = "support/realtime_startup.rs"]
mod startup;

use startup::Serve;
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::Command;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

fn assert_reaped(pid: u32) -> io::Result<()> {
    let status = Command::new("kill")
        .args(["-0", &pid.to_string()])
        .output()?;
    assert!(!status.status.success(), "child {pid} still exists");
    Ok(())
}

#[test]
fn silent_health_socket_cannot_outlive_startup_budget() -> io::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let (release, closed) = mpsc::channel::<()>();
    let server = thread::spawn(move || {
        // Bound the old, uninterruptible probe too, so a regression fails promptly.
        let _ = closed.recv_timeout(Duration::from_secs(3));
        drop(listener);
    });
    let child = Command::new("sleep").arg("30").spawn()?;
    let pid = child.id();
    let start = Instant::now();
    let result = Serve(child, port).wait_ready(Duration::from_millis(150), "k");
    let elapsed = start.elapsed();
    drop(release);
    server.join().expect("invariant: listener thread finished");
    assert!(matches!(result, Err(error) if error.kind() == io::ErrorKind::TimedOut));
    assert_reaped(pid)?;
    assert!(elapsed < Duration::from_secs(2), "{elapsed:?}");
    Ok(())
}

#[test]
fn exited_child_cannot_turn_into_a_startup_timeout() -> io::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    drop(listener);
    let mut child = Command::new("false").spawn()?;
    let pid = child.id();
    child.wait()?;
    let result = Serve(child, port).wait_ready(Duration::from_millis(500), "k");
    assert!(matches!(result, Err(error) if error.to_string().contains("exited")));
    assert_reaped(pid)
}

#[test]
fn live_child_with_healthy_socket_is_kept_until_drop() -> io::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let server = thread::spawn(move || -> io::Result<()> {
        let (mut client, _) = listener.accept()?;
        client.set_read_timeout(Some(Duration::from_secs(2)))?;
        let headers = BufReader::new(&client)
            .lines()
            .take_while(|line| !matches!(line, Ok(text) if text.is_empty()))
            .collect::<io::Result<Vec<_>>>()?;
        assert_eq!(headers[0], "GET /health HTTP/1.1");
        assert!(headers.iter().any(|line| line == "Authorization: Bearer k"));
        client.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
    });
    let child = Command::new("sleep").arg("30").spawn()?;
    let pid = child.id();
    let mut ready = Serve(child, port).wait_ready(Duration::from_secs(2), "k")?;
    assert!(ready.0.try_wait()?.is_none());
    drop(ready);
    server
        .join()
        .expect("invariant: health responder finished")?;
    assert_reaped(pid)
}
