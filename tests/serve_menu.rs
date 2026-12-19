//! Exercise both listeners, SIGHUP and SIGUSR2 without loading a model.

#![cfg(all(feature = "serve", any(target_os = "linux", target_os = "macos")))]

use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

// Exercise the menu's kernel peer checks across a real handover on macOS.
#[cfg(target_os = "macos")]
#[path = "../src/serve/admin_peer.rs"]
mod admin_peer;
#[cfg(target_os = "macos")]
#[path = "../src/serve/admin_protocol.rs"]
mod admin_protocol;
#[cfg(target_os = "macos")]
#[path = "../src/bin/saragossa-menu/client.rs"]
mod client;

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        // SAFETY: start() creates a dedicated group led by this child. Its
        // relay successor stays in the group after the original process exits.
        unsafe { libc::killpg(self.0.id() as libc::pid_t, libc::SIGKILL) };
        let _ = self.0.wait();
    }
}

fn start(socket: &Path, file: &Path) -> io::Result<Server> {
    Command::new(env!("CARGO_BIN_EXE_saragossa"))
        .env_clear()
        .env("SARAGOSSA_API_KEY", "local-test")
        .args([
            "serve",
            "--backend",
            "cpu",
            "--profile",
            "exact",
            "--port",
            "0",
        ])
        .arg("--admin-socket")
        .arg(socket)
        .arg("--models-file")
        .arg(file)
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .spawn()
        .map(Server)
}

fn address(status: &Value) -> SocketAddr {
    let addr: SocketAddr = status["listen"]
        .as_str()
        .expect("invariant: listen string")
        .parse()
        .expect("invariant: TCP address");
    assert!(addr.ip().is_loopback());
    assert_ne!(addr.port(), 0);
    addr
}

fn get(mut stream: impl Read + Write, path: &str) -> io::Result<String> {
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    )?;
    let mut reply = String::new();
    stream.read_to_string(&mut reply)?;
    Ok(reply)
}

fn unix(socket: &Path, path: &str) -> io::Result<String> {
    let stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    get(stream, path)
}

fn tcp(addr: SocketAddr, path: &str) -> io::Result<String> {
    let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))?;
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    get(stream, path)
}

fn wait_for(
    server: &mut Server,
    socket: &Path,
    ready: impl Fn(&Value) -> bool,
) -> io::Result<Value> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        assert!(
            server.0.try_wait()?.is_none(),
            "serve exited before the expected status"
        );
        if let Ok(reply) = unix(socket, "/admin/status") {
            let (_, body) = reply
                .split_once("\r\n\r\n")
                .expect("invariant: HTTP response");
            let status = serde_json::from_str(body)?;
            if ready(&status) {
                return Ok(status);
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for admin status"
        );
        std::thread::sleep(Duration::from_millis(30));
    }
}

fn reload(server: &Server) -> io::Result<()> {
    let status = Command::new("/bin/kill")
        .arg("-HUP")
        .arg(server.0.id().to_string())
        .status()?;
    assert!(status.success());
    Ok(())
}

#[test]
fn admin_socket_stays_private_and_registry_reloads_without_restart() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let socket = dir.path().join("control.sock");
    let file = dir.path().join("menu.toml");
    // A readable metadata stub is the entire live reload prerequisite.
    fs::write(dir.path().join("config.json"), "{}")?;
    let entry = |id: &str| {
        format!(
            "[[models]]\nid = '{id}'\npath = '{}'\n",
            dir.path().display()
        )
    };
    fs::write(&file, entry("a"))?;
    let mut server = start(&socket, &file)?;
    let status = wait_for(&mut server, &socket, |s| s["models"][0]["name"] == "a")?;
    let addr = address(&status);
    assert_eq!(status["models"][0]["loaded"], false);
    assert_eq!(fs::metadata(&socket)?.permissions().mode() & 0o777, 0o600);
    for route in ["/metrics", "/admin/status"] {
        assert!(tcp(addr, route)?.starts_with("HTTP/1.1 404"));
    }
    assert!(tcp(addr, "/v1/models")?.starts_with("HTTP/1.1 401"));
    assert!(unix(&socket, "/v1/models")?.starts_with("HTTP/1.1 404"));
    let pid = server.0.id();
    fs::write(&file, entry("a") + &entry("b"))?;
    reload(&server)?;
    let status = wait_for(&mut server, &socket, |s| s["models"][1]["name"] == "b")?;
    assert_eq!(status["pid"], pid);
    let text = unix(&socket, "/metrics")?;
    assert!(text.contains(&format!("X-Saragossa-Pid: {pid}\r\n")));
    assert!(text.contains("saragossa_model_loaded{model=\"b\"} 0\n"));
    assert!(!text.contains("local-test") && !text.contains(&dir.path().display().to_string()));
    fs::write(&file, entry("b") + &entry("b"))?;
    reload(&server)?;
    let refused = wait_for(&mut server, &socket, |s| s["reload_failed"] == true)?;
    assert_eq!(refused["models"], status["models"]);
    fs::write(&file, entry("b"))?;
    reload(&server)?;
    let after = wait_for(&mut server, &socket, |s| s["models"][0]["name"] == "b")?;
    assert_eq!(after["pid"], pid);
    assert_eq!(after["reload_failed"], false);
    Ok(())
}

#[test]
fn relay_keeps_the_same_tcp_and_admin_listeners() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let socket = dir.path().join("relay.sock");
    let file = dir.path().join("menu.toml");
    fs::write(&file, "[[models]]\nid = 'chat'\npath = '/nonexistent'\n")?;
    let mut server = start(&socket, &file)?;
    let before = wait_for(&mut server, &socket, |_| true)?;
    let addr = address(&before);
    let inode = fs::metadata(&socket)?.ino();
    // The TCP accept loop starts after the signal handler is installed.
    assert!(tcp(addr, "/health")?.starts_with("HTTP/1.1 200"));
    assert!(Command::new("/bin/kill")
        .arg("-USR2")
        .arg(server.0.id().to_string())
        .status()?
        .success());
    let deadline = Instant::now() + Duration::from_secs(10);
    while server.0.try_wait()?.is_none() {
        assert!(Instant::now() < deadline, "relay parent did not exit");
        std::thread::sleep(Duration::from_millis(30));
    }
    assert!(server.0.wait()?.success());
    let reply = unix(&socket, "/admin/status")?;
    let (_, body) = reply
        .split_once("\r\n\r\n")
        .expect("invariant: HTTP response");
    let after: Value = serde_json::from_str(body)?;
    assert_ne!(after["pid"], before["pid"]);
    assert_eq!(address(&after), addr);
    assert_eq!(fs::metadata(&socket)?.ino(), inode);
    assert!(unix(&socket, "/metrics")?.contains(&format!("X-Saragossa-Pid: {}\r\n", after["pid"])));
    #[cfg(target_os = "macos")]
    {
        let status = client::status(&socket)?.expect("invariant: relay child is ready");
        assert_eq!(after["pid"], status.pid);
        assert!(admin_protocol::PROFILES.contains(&status.profile.as_str()));
        assert_eq!(client::set_share(&socket, 25)?.gpu_share.requested, 25);
        assert!(client::metrics(&socket)?.contains("saragossa_gpu_share_requested_percent 25\n"));
    }
    assert!(tcp(addr, "/admin/status")?.starts_with("HTTP/1.1 404"));
    Ok(())
}
