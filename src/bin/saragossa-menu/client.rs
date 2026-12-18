//! One bounded HTTP exchange per connection. Only a missing listener means stopped.

use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::admin_protocol::{SetShare, Status};

const TIMEOUT: Duration = Duration::from_millis(750);
const MAX_REPLY: usize = 16 * 1024;

pub fn status(socket: &Path) -> io::Result<Option<Status>> {
    match UnixStream::connect(socket) {
        Ok(stream) => exchange(stream, "GET /admin/status", "").map(Some),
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

pub fn set_share(socket: &Path, child: u32, value: u8) -> io::Result<Status> {
    let stream = UnixStream::connect(socket)?;
    // Check this connection, not a PID from a previous poll. The socket may have changed.
    if peer_pid(&stream)? != child {
        return Err(io::Error::other("external server is read-only"));
    }
    let body = serde_json::to_string(&SetShare { value })?;
    exchange(stream, "POST /admin/gpu_share", &body)
}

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
    let peer = peer_pid(&stream)?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    // Darwin can reject socket options once the peer has sent its reply and closed.
    stream.set_read_timeout(Some(TIMEOUT))?;
    write!(stream, "{route} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
    read_reply(stream, peer)
}

fn read_reply(mut stream: UnixStream, peer: u32) -> io::Result<Status> {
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
    if !head.starts_with("HTTP/1.1 200 ") {
        return Err(io::Error::other("admin unavailable, check serve --admin"));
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
    use std::os::unix::net::UnixListener;

    #[test]
    fn fake_server_checks_probe_and_live_share() -> io::Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("menu.sock");
        assert!(status(&path)?.is_none());
        let listener = UnixListener::bind(&path)?;
        let pid = std::process::id();
        let server = std::thread::spawn(move || -> io::Result<()> {
            for (route, expected) in [
                ("GET /admin/status", ""),
                ("POST /admin/gpu_share", r#"{"value":25}"#),
            ] {
                let (mut socket, _) = listener.accept()?;
                socket.set_read_timeout(Some(Duration::from_secs(2)))?;
                let mut raw = Vec::new();
                while !raw.ends_with(b"\r\n\r\n") {
                    let mut byte = [0];
                    socket.read_exact(&mut byte)?;
                    raw.push(byte[0]);
                }
                let head = String::from_utf8_lossy(&raw);
                assert!(head.starts_with(&format!("{route} HTTP/1.1\r\n")));
                assert!(head.contains(&format!("Content-Length: {}\r\n", expected.len())));
                let mut body = vec![0; expected.len()];
                socket.read_exact(&mut body)?;
                assert_eq!(body, expected.as_bytes());
                let json = serde_json::json!({
                    "pid":pid,"profile":"exact","active":true,"loaded_model":"chat",
                    "gpu_share":{"requested":25,"effective":20},
                    "last_generation":{"model":"chat","tok_s":42.5,"badge":"MTP"}
                })
                .to_string();
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{json}",
                    json.len()
                )?;
            }
            Ok(())
        });
        let snapshot = status(&path)?.expect("invariant: fake server is listening");
        assert_eq!(snapshot.loaded_model.as_deref(), Some("chat"));
        assert_eq!(set_share(&path, pid, 25)?.gpu_share.effective, 20);
        server.join().expect("invariant: fake server finished")?;
        Ok(())
    }

    #[test]
    fn replaced_peer_gets_no_write() -> io::Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("menu.sock");
        let listener = UnixListener::bind(&path)?;
        assert!(set_share(&path, 0, 100).is_err());
        let (mut peer, _) = listener.accept()?;
        assert_eq!(peer.read(&mut [0])?, 0);
        Ok(())
    }

    #[test]
    fn rejects_refusal_truncation_and_oversized_responses() -> io::Result<()> {
        for raw in [
            "HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\n\r\n{}".to_string(),
            "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n{}".to_string(),
            "x".repeat(MAX_REPLY + 1),
        ] {
            let (client, mut server) = UnixStream::pair()?;
            // A payload above the limit also exceeds the macOS socket buffer.
            client.set_read_timeout(Some(TIMEOUT))?;
            server.set_write_timeout(Some(TIMEOUT))?;
            let writer = std::thread::spawn(move || server.write_all(raw.as_bytes()));
            let error = read_reply(client, std::process::id()).expect_err("invalid reply");
            writer.join().expect("invariant: fake writer finished")?;
            assert_eq!(error.kind(), io::ErrorKind::Other);
        }
        Ok(())
    }
}
