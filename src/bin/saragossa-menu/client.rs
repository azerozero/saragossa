//! One bounded HTTP exchange per connection. Only a missing listener means stopped.

use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::admin_protocol::{SetShare, Status};

const TIMEOUT: Duration = Duration::from_millis(750);
const MAX_REPLY: usize = 16 * 1024;

fn connect(socket: &Path) -> io::Result<Option<UnixStream>> {
    match UnixStream::connect(socket) {
        Ok(stream) => Ok(Some(stream)),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ) =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

pub fn status(socket: &Path) -> io::Result<Option<Status>> {
    connect(socket)?
        .map(|stream| exchange(stream, "GET /admin/status", ""))
        .transpose()
}

pub fn set_share(socket: &Path, value: u8) -> io::Result<Status> {
    let stream = connect(socket)?.ok_or_else(|| io::Error::other("serve is not running"))?;
    let body = serde_json::to_string(&SetShare { value })?;
    exchange(stream, "POST /admin/gpu_share", &body)
}

#[expect(unsafe_code, reason = "check the response PID against LOCAL_PEERPID")]
fn peer_pid(stream: &UnixStream) -> io::Result<u32> {
    use std::os::fd::AsRawFd;
    let mut pid: libc::pid_t = 0;
    let size = size_of_val(&pid) as libc::socklen_t;
    let mut len = size;
    // SAFETY: stream owns the fd throughout. pid is aligned and has exactly size writable bytes.
    let result = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_LOCAL,
            libc::LOCAL_PEERPID,
            std::ptr::from_mut(&mut pid).cast(),
            &mut len,
        )
    };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    if len != size || pid <= 0 {
        return Err(io::Error::other("unknown socket peer"));
    }
    Ok(pid as u32)
}

fn exchange(mut stream: UnixStream, route: &str, body: &str) -> io::Result<Status> {
    // The listener may have changed since the last poll. Check before writing any bytes.
    crate::admin_peer::require_same_user(&stream)?;
    let peer = peer_pid(&stream)?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    // Darwin can reject socket options once the peer has sent its reply and closed.
    stream.set_read_timeout(Some(TIMEOUT))?;
    write!(stream, "{route} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
    read_reply(stream, peer)
}

fn read_reply(mut stream: impl Read, peer: u32) -> io::Result<Status> {
    let deadline = Instant::now() + TIMEOUT;
    let mut bytes = Vec::new();
    let mut buffer = [0; 1024];
    loop {
        if Instant::now() >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let n = stream.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        if bytes.len() + n > MAX_REPLY {
            return Err(io::Error::other("oversized admin response"));
        }
        bytes.extend_from_slice(&buffer[..n]);
    }
    let invalid = || io::Error::other("invalid admin response");
    let (head, json) = std::str::from_utf8(&bytes)
        .map_err(|_| invalid())?
        .split_once("\r\n\r\n")
        .ok_or_else(invalid)?;
    let code = head
        .strip_prefix("HTTP/1.1 ")
        .and_then(|line| line.split_once(' '))
        .and_then(|(code, _)| code.parse::<u16>().ok())
        .ok_or_else(invalid)?;
    if code != 200 {
        return Err(io::Error::other(format!(
            "admin unavailable (HTTP {code}), check serve --admin"
        )));
    }
    let mut lengths = head
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(name, _)| name.eq_ignore_ascii_case("content-length"));
    if lengths
        .next()
        .and_then(|(_, n)| n.trim().parse::<usize>().ok())
        != Some(json.len())
        || lengths.next().is_some()
    {
        return Err(invalid());
    }
    let status: Status = serde_json::from_str(json)?;
    if status.pid != peer {
        return Err(io::Error::other("server PID does not match socket peer"));
    }
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn padded_reply(size: usize) -> String {
        let body = r#"{"pid":42,"profile":"exact","active":false,"gpu_share":{"requested":25,"effective":25}}"#;
        // Pad the headers so both sides of the limit are otherwise valid replies.
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Pad: ",
            body.len()
        );
        let padding = " ".repeat(size - head.len() - 4 - body.len());
        format!("{head}{padding}\r\n\r\n{body}")
    }

    #[test]
    fn reply_limit_includes_headers_and_body() -> io::Result<()> {
        assert_eq!(MAX_REPLY, 16 * 1024);
        assert_eq!(read_reply(padded_reply(MAX_REPLY).as_bytes(), 42)?.pid, 42);
        let error =
            read_reply(padded_reply(MAX_REPLY + 1).as_bytes(), 42).expect_err("oversized reply");
        assert_eq!(error.to_string(), "oversized admin response");
        Ok(())
    }

    #[test]
    fn reports_refusal_truncation_and_mismatched_pid() {
        for (raw, expected) in [
            (
                "HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\n\r\n{}",
                "HTTP 404",
            ),
            (
                "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n{}",
                "invalid admin response",
            ),
            (&padded_reply(512), "PID does not match socket peer"),
        ] {
            let error = read_reply(raw.as_bytes(), 43).expect_err("invalid reply");
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}
