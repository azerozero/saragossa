use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::process::Child;
use std::thread;
use std::time::{Duration, Instant};

pub struct Serve(pub Child, pub u16);

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Serve {
    pub fn wait_ready(mut self, timeout: Duration, key: &str) -> io::Result<Self> {
        let deadline = Instant::now() + timeout;
        let request = format!(
            "GET /health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n"
        );
        loop {
            if let Some(status) = self.0.try_wait()? {
                return Err(io::Error::other(format!(
                    "serve exited at startup: {status}"
                )));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            // Recheck the child between probes, even if a listener accepts
            // connections but never responds.
            let probe = deadline.min(now + Duration::from_secs(1));
            if healthy(self.1, request.as_bytes(), probe).unwrap_or(false)
                && Instant::now() < deadline
            {
                return Ok(self);
            }
            thread::sleep(
                deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(200)),
            );
        }
    }
}

fn healthy(port: u16, request: &[u8], deadline: Instant) -> io::Result<bool> {
    let remaining = || deadline.saturating_duration_since(Instant::now());
    let mut stream = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), remaining())?;
    stream.set_write_timeout(Some(remaining()))?;
    stream.write_all(request)?;
    // A trickle of bytes must not renew the timeout on each read.
    let mut headers = [0; 4096];
    let mut used = 0;
    while used < headers.len() {
        stream.set_read_timeout(Some(remaining()))?;
        let count = stream.read(&mut headers[used..])?;
        if count == 0 {
            break;
        }
        used += count;
        if headers[..used].windows(4).any(|w| w == b"\r\n\r\n") {
            return Ok(headers[..used].starts_with(b"HTTP/1.1 200 "));
        }
    }
    Ok(false)
}
