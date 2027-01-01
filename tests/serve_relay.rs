//! Signal handling in `saragossa serve` without weights: SIGHUP reloads a
//! profile or model registry, or drains and exits if neither is configured.
//! SIGUSR2 hands over without refusing connections,
//! and the old process exits only after a successful relay.
//! Tests synchronize on log lines, process exit and completed requests. Short
//! observation windows check that an ignored signal or queued request stays quiet.
#![cfg(all(unix, feature = "serve"))]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

/// Starts `serve` over TCP; returns the process, the port and its stderr lines.
fn serve(extra: &[&str]) -> (Server, u16, mpsc::Receiver<String>) {
    let (server, port, _, rx) = spawn_serve(extra, false, Vec::new());
    (server, port, rx)
}

fn server_command(sighup: libc::sighandler_t) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_saragossa"));
    command
        .env_remove("SARAGOSSA_CONFIG")
        .env_remove("SARAGOSSA_API_KEY")
        .env_remove("SARAGOSSA_LISTEN_FDS")
        .env_remove("SARAGOSSA_RELAY_READY_FD")
        .env_remove("SARAGOSSA_RELAY_SEQUENTIAL")
        // A relay child must never hold cargo's output open.
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // SAFETY: only the forked child changes its disposition before exec.
    // signal is async-signal-safe and the disposition is SIG_DFL or SIG_IGN.
    unsafe {
        command.pre_exec(move || {
            if libc::signal(libc::SIGHUP, sighup) == libc::SIG_ERR {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command
}

/// Starts `serve` on sockets bound by the test and passed as a relay would
/// (`SARAGOSSA_LISTEN_FDS`): no port is released and then taken again in between.
/// With `enhance`, adds the h2 listener (and the WebTransport socket if
/// compiled in); also returns the h2 port. `stray` additionally passes
/// inherited fds without declaring them, like a connection accepted during the `fork`.
fn spawn_serve(
    extra: &[&str],
    enhance: bool,
    stray: Vec<std::os::fd::OwnedFd>,
) -> (Server, u16, Option<u16>, mpsc::Receiver<String>) {
    let bind = || std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
    let main = bind();
    let port = main.local_addr().expect("address").port();
    let mut listen = main.as_raw_fd().to_string();
    let mut owned: Vec<OwnedFd> = vec![main.into()];
    let mut command = server_command(libc::SIG_DFL);
    let mut h2_port = None;
    if enhance {
        let h2 = bind();
        let addr = h2.local_addr().expect("h2 address");
        h2_port = Some(addr.port());
        command.env("SARAGOSSA_ENHANCE_H2_ADDR", addr.to_string());
        listen.push_str(&format!(",h2={}", h2.as_raw_fd()));
        owned.push(h2.into());
        #[cfg(feature = "webtransport")]
        {
            let wt = std::net::UdpSocket::bind("127.0.0.1:0").expect("socket wt");
            let addr = wt.local_addr().expect("WebTransport address");
            command.env("SARAGOSSA_ENHANCE_WEBTRANSPORT_ADDR", addr.to_string());
            listen.push_str(&format!(",wt={}", wt.as_raw_fd()));
            owned.push(wt.into());
        }
    }
    owned.extend(stray);
    command
        // The upgrade wrapper can wait for the test on inherited stdin.
        .stdin(Stdio::piped())
        .args(["serve", "--port", &port.to_string(), "--api-key", "k"])
        .args(["--model", "t=/nonexistent", "--backend", "cpu"])
        .args(["--set", "serve.drain_timeout_secs=60"])
        .args(extra);
    let mut server = spawn_inherited(command, listen, owned);
    let (lines, rx) = mpsc::channel();
    let stderr = server.0.stderr.take().expect("stderr");
    thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            eprintln!("[serve] {line}");
            let _ = lines.send(line);
        }
    });
    let deadline = Instant::now() + Duration::from_secs(20);
    while !health(port) {
        assert!(Instant::now() < deadline, "serve is not answering");
        assert!(
            server.0.try_wait().expect("try_wait").is_none(),
            "serve exited at startup"
        );
        thread::sleep(Duration::from_millis(50));
    }
    (server, port, h2_port, rx)
}

fn spawn_inherited(mut command: Command, listen: String, owned: Vec<OwnedFd>) -> Server {
    let fds: Vec<i32> = owned.iter().map(AsRawFd::as_raw_fd).collect();
    command.env("SARAGOSSA_LISTEN_FDS", listen);
    // SAFETY: between fork and exec only `fcntl` (async-signal-safe) clears
    // FD_CLOEXEC on the passed sockets, on an already allocated vector.
    unsafe {
        command.pre_exec(move || {
            for &fd in &fds {
                if libc::fcntl(fd, libc::F_SETFD, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    // The test drops its copies after spawn. Only serve keeps the sockets.
    Server(command.spawn().expect("spawn"))
}

fn health(port: u16) -> bool {
    let Ok(stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    get_status(stream, "/health") == Some(200)
}

fn wait_unix_status(socket: &std::path::Path, route: &str, expected: u16) {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "expected HTTP {expected} for {route}");
        if let Ok(stream) = UnixStream::connect(socket) {
            stream
                .set_read_timeout(Some(remaining.min(Duration::from_secs(5))))
                .expect("read timeout");
            if get_status(stream, route) == Some(expected) {
                return;
            }
        }
        thread::sleep(Duration::from_millis(25));
    }
}

fn get_status(mut stream: impl Read + Write, route: &str) -> Option<u16> {
    let mut reply = String::new();
    write!(stream, "GET {route} HTTP/1.1\r\nHost: x\r\n\r\n").ok()?;
    stream.read_to_string(&mut reply).ok()?;
    reply
        .strip_prefix("HTTP/1.1 ")?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn wait_refused(port: u16) {
    let addr = ([127, 0, 0, 1], port).into();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
            Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => return,
            Err(error) => panic!("unexpected connect error: {error}"),
            Ok(_) => assert!(Instant::now() < deadline, "listener still open after drain"),
        }
        thread::sleep(Duration::from_millis(25));
    }
}

fn signal(name: &str, pid: u32) {
    let status = Command::new("kill")
        .args([name, &pid.to_string()])
        .status()
        .expect("kill");
    assert!(status.success());
}

fn wait_line(rx: &mpsc::Receiver<String>, needle: &str) -> String {
    loop {
        let line = rx
            .recv_timeout(Duration::from_secs(30))
            .unwrap_or_else(|_| panic!("line \"{needle}\" missing"));
        if line.contains(needle) {
            return line;
        }
    }
}

/// Relay successors are grandchildren, so we have no Child handle to wait on.
/// Stop them even if a later assertion unwinds the test.
struct RelayChild(libc::pid_t);

impl RelayChild {
    fn from_line(line: &str) -> Option<Self> {
        let pid = libc::pid_t::try_from(parse_child_pid(line)?).ok()?;
        (pid > 1).then_some(Self(pid))
    }

    fn ready(rx: &mpsc::Receiver<String>) -> Self {
        Self::from_line(&wait_line(rx, "ready, draining")).expect("child pid")
    }
}

impl Drop for RelayChild {
    fn drop(&mut self) {
        // SAFETY: the positive PID from the test server targets only its child.
        unsafe { libc::kill(self.0, libc::SIGKILL) };
    }
}

fn parse_child_pid(line: &str) -> Option<u32> {
    line.split("child pid ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|pid| pid.parse().ok())
}

/// Waits until `counter` exceeds `beyond`: requests have completed since.
fn wait_served(counter: &AtomicUsize, beyond: usize, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while counter.load(Ordering::Relaxed) <= beyond {
        assert!(Instant::now() < deadline, "{what}");
        thread::sleep(Duration::from_millis(10));
    }
}

/// `/health` clients in a loop until `stop`; returns (succeeded, failed).
fn health_clients(
    port: u16,
    stop: &Arc<AtomicBool>,
) -> (
    Vec<thread::JoinHandle<()>>,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
) {
    let (ok, failed) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let clients = (0..4)
        .map(|_| {
            let (stop, ok, failed) = (stop.clone(), ok.clone(), failed.clone());
            thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let counter = if health(port) { &ok } else { &failed };
                    counter.fetch_add(1, Ordering::Relaxed);
                }
            })
        })
        .collect();
    (clients, ok, failed)
}

struct Server(Child);

impl Server {
    fn wait_stopped(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            assert!(Instant::now() < deadline, "parent did not stop");
            assert!(self.0.try_wait().expect("parent status").is_none());
            // SAFETY: siginfo_t is a plain C record. Zero it for WNOHANG and
            // pass it only for this call. WSTOPPED leaves exit status to Child.
            let (result, code) = unsafe {
                let mut info: libc::siginfo_t = std::mem::zeroed();
                let result = libc::waitid(
                    libc::P_PID,
                    self.0.id() as libc::id_t,
                    &mut info,
                    libc::WSTOPPED | libc::WNOHANG,
                );
                (result, info.si_code)
            };
            if result == -1 {
                let error = std::io::Error::last_os_error();
                assert_eq!(error.kind(), std::io::ErrorKind::Interrupted, "{error}");
            } else if code == libc::CLD_STOPPED {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn wait_exit(&mut self) -> ExitStatus {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = self.0.try_wait().expect("server exit status") {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "server did not exit within 10 seconds"
            );
            thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn sighup_without_profile_drains_then_exits() {
    let (mut server, port, rx) = serve(&[]);
    let mut pending = TcpStream::connect(("127.0.0.1", port)).expect("connection");
    pending
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("timeout");
    pending
        .write_all(b"GET /health HTTP/1.1\r\nHost: x\r\n")
        .expect("partial request");
    // A later connection has been accepted, so the first one is in flight.
    assert!(health(port));
    signal("-HUP", server.0.id());
    wait_line(&rx, "accept stopped");
    // The listener must close while the accepted request is still in flight.
    wait_refused(port);
    pending.write_all(b"\r\n").expect("complete request");
    let mut reply = String::new();
    pending
        .read_to_string(&mut reply)
        .expect("drained response");
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(server.wait_exit().success());
}

#[test]
fn sighup_closes_the_admin_listener_while_tcp_drains() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let socket = dir.path().join("admin.sock");
    let (mut server, port, rx) = serve(&["--admin-socket", socket.to_str().expect("path")]);
    wait_unix_status(&socket, "/admin/status", 200);
    let idle = TcpStream::connect(("127.0.0.1", port)).expect("idle connection");
    assert!(health(port));
    signal("-HUP", server.0.id());
    wait_line(&rx, "SIGHUP without a reloadable source, draining");
    wait_refused(port);
    // Both listeners must close before the last TCP request finishes.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match UnixStream::connect(&socket) {
            Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => break,
            Err(error) => panic!("unexpected admin connect error: {error}"),
            Ok(_) => assert!(Instant::now() < deadline, "admin listener still open"),
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(server.0.try_wait().expect("parent status").is_none());
    drop(idle);
    assert!(server.wait_exit().success());
}

#[test]
fn sighup_during_relay_drain_leaves_admin_to_the_ready_child() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let socket = dir.path().join("admin.sock");
    let (mut old, port, rx) = serve(&["--admin-socket", socket.to_str().expect("path")]);
    let idle = TcpStream::connect(("127.0.0.1", port)).expect("idle connection");
    assert!(health(port));
    signal("-USR2", old.0.id());
    let child = RelayChild::ready(&rx);
    signal("-HUP", old.0.id());
    // Let several 250 ms signal polls pass while the parent is still draining.
    thread::sleep(Duration::from_millis(750));
    for line in rx.try_iter() {
        assert!(!line.contains(", draining ("), "second drain: {line}");
    }
    let check_admin = || {
        let mut stream = UnixStream::connect(&socket).expect("admin connection");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        stream
            .write_all(b"GET /admin/status HTTP/1.1\r\nHost: x\r\n\r\n")
            .expect("status request");
        let mut reply = String::new();
        stream.read_to_string(&mut reply).expect("status reply");
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        assert!(reply.contains(&format!("X-Saragossa-Pid: {}\r\n", child.0)));
    };
    check_admin();
    assert!(old.0.try_wait().expect("parent status").is_none());
    drop(idle);
    assert!(old.wait_exit().success());
    check_admin();
    assert!(health(port));
}

#[test]
fn sigusr2_during_sighup_drain_keeps_the_listener_closed() {
    let (mut server, port, rx) = serve(&[]);
    let idle = TcpStream::connect(("127.0.0.1", port)).expect("idle connection");
    assert!(health(port));
    signal("-HUP", server.0.id());
    wait_line(&rx, "accept stopped");
    wait_refused(port);
    signal("-USR2", server.0.id());
    wait_line(&rx, "relay ignored: already draining");
    wait_refused(port);
    drop(idle);
    assert!(server.wait_exit().success());
}

#[test]
fn sighup_without_profile_bounds_the_drain() {
    let (mut server, port, rx) = serve(&["--set", "serve.drain_timeout_secs=1"]);
    let _idle = TcpStream::connect(("127.0.0.1", port)).expect("idle connection");
    assert!(health(port));
    signal("-HUP", server.0.id());
    assert!(server.wait_exit().success());
    wait_line(&rx, "drain timeout reached");
}

#[test]
fn sighup_ignored_at_exec_keeps_serving_without_a_profile() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let socket = dir.path().join("serve.sock");
    let mut server = Server(
        server_command(libc::SIG_IGN)
            .args([
                "serve",
                "--backend",
                "cpu",
                "--model",
                "t=/nonexistent",
                "--socket",
            ])
            .arg(&socket)
            .spawn()
            .expect("spawn with SIGHUP ignored"),
    );
    wait_unix_status(&socket, "/health", 200);
    signal("-HUP", server.0.id());
    // Keep checking health across several 250 ms signal polling intervals.
    let deadline = Instant::now() + Duration::from_secs(1);
    while Instant::now() < deadline {
        assert!(server.0.try_wait().expect("exit status").is_none());
        let stream = UnixStream::connect(&socket).expect("still accepting after SIGHUP");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("read timeout");
        assert_eq!(get_status(stream, "/health"), Some(200));
        thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn sighup_cancels_a_relay_before_the_child_is_ready() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let binary = dir.path().join("pending");
    // Keep the inherited listener open without sending the ready byte.
    std::fs::write(
        &binary,
        "#!/bin/sh\necho \"pending child pid $$\" >&2\nexec sleep 20\n",
    )
    .expect("write upgrade binary");
    std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700))
        .expect("make upgrade binary executable");
    let (mut server, port, rx) =
        serve(&["--upgrade-binary", binary.to_str().expect("binary path")]);
    signal("-USR2", server.0.id());
    let child = RelayChild::from_line(&wait_line(&rx, "pending child pid")).expect("pending pid");
    signal("-HUP", server.0.id());
    assert!(server.wait_exit().success());
    // SAFETY: signal zero checks existence without sending a signal.
    assert_eq!(unsafe { libc::kill(child.0, 0) }, -1);
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    );
    // The parent reaped the child. Its PID can now be reused.
    std::mem::forget(child);
    wait_refused(port);
}

#[test]
fn sighup_keeps_a_ready_child_before_the_parent_finishes_handover() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let binary = dir.path().join("upgrade");
    let target = dir.path().join("upgrade.server");
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_saragossa"), target)
        .expect("link server binary");
    // Sending SIGSTOP does not mean every parent thread has stopped. Gate
    // exec so the parent cannot consume the ready byte or take the probe.
    std::fs::write(
        &binary,
        r#"#!/bin/sh
kill -STOP "$PPID" || exit 1
echo "starting child pid $$" >&2
read -r go || exit 1
exec "$0.server" "$@"
"#,
    )
    .expect("write upgrade binary");
    std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700))
        .expect("make upgrade binary executable");
    let (mut old, port, rx) = serve(&[
        "--upgrade-binary",
        binary.to_str().expect("binary path"),
        "--set",
        "serve.relay_mode=parallel",
    ]);
    let idle = TcpStream::connect(("127.0.0.1", port)).expect("idle connection");
    assert!(health(port));
    signal("-USR2", old.0.id());
    let _child = RelayChild::from_line(&wait_line(&rx, "starting child pid")).expect("child pid");
    old.wait_stopped();
    old.0
        .stdin
        .take()
        .expect("upgrade pipe")
        .write_all(b"go\n")
        .expect("release successor");
    // The listener is already bound. Only the successor can take this queued
    // request, and it writes its ready byte before accepting.
    assert!(health(port), "successor did not start accepting");
    // Both the hangup and the ready byte await the parent when it resumes.
    signal("-HUP", old.0.id());
    signal("-CONT", old.0.id());
    wait_line(&rx, "accept stopped");
    assert!(old.0.try_wait().expect("parent status").is_none());
    idle.set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    assert_eq!(
        get_status(idle, "/health"),
        Some(200),
        "parent lost its request"
    );
    assert!(old.wait_exit().success());
    assert!(health(port), "hangup killed the ready successor");
}

#[test]
fn sighup_with_profile_keeps_reloading_after_stderr_closes() {
    check_model_reload("--config", libc::SIG_DFL);
}

#[test]
fn sighup_ignored_at_exec_still_reloads_a_profile() {
    check_model_reload("--config", libc::SIG_IGN);
}

#[test]
fn sighup_reloads_models_file_without_a_profile() {
    check_model_reload("--models-file", libc::SIG_DFL);
}

#[test]
fn sighup_ignored_at_exec_still_reloads_models_file_without_a_profile() {
    check_model_reload("--models-file", libc::SIG_IGN);
}

fn check_model_reload(source_flag: &str, sighup: libc::sighandler_t) {
    let dir = tempfile::tempdir().expect("temporary directory");
    let socket = dir.path().join("serve.sock");
    let file = dir.path().join("serve.toml");
    // Model discovery only needs readable metadata. No weights are loaded.
    std::fs::write(dir.path().join("config.json"), "{}").expect("metadata");
    let write_models = |id: &str| {
        let text = format!("[[models]]\nid = \"{id}\"\npath = {:?}\n", dir.path());
        std::fs::write(&file, text).expect("write model list");
    };
    write_models("initial");
    let mut server = Server(
        server_command(sighup)
            .args(["serve", "--backend", "cpu", "--socket"])
            .arg(&socket)
            .arg(source_flag)
            .arg(&file)
            .spawn()
            .expect("spawn"),
    );
    wait_unix_status(&socket, "/v1/models/initial", 200);
    assert_eq!(
        std::fs::metadata(&socket)
            .expect("socket")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    drop(server.0.stderr.take());
    // An invalid body exercises error logging on the engine thread without
    // opening any weights. The engine must still apply both reloads below.
    let mut stream = UnixStream::connect(&socket).expect("chat connection");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    stream
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\n{")
        .expect("malformed chat request");
    let mut reply = String::new();
    stream.read_to_string(&mut reply).expect("error response");
    assert!(reply.starts_with("HTTP/1.1 400 "), "{reply}");

    for (old, id) in [("initial", "second"), ("second", "third")] {
        write_models(id);
        signal("-HUP", server.0.id());
        wait_unix_status(&socket, &format!("/v1/models/{id}"), 200);
        wait_unix_status(&socket, &format!("/v1/models/{old}"), 404);
        assert!(server.0.try_wait().expect("server status").is_none());
    }
}

#[test]
fn inherited_unix_socket_must_be_private() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("serve.sock");
    let listener = UnixListener::bind(&path).expect("bind");
    let launch = |mode| {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).expect("chmod");
        let mut command = server_command(libc::SIG_DFL);
        command
            .args(["serve", "--backend", "cpu", "--model", "t=/nonexistent"])
            .arg("--socket")
            .arg(&path);
        let inherited = listener.try_clone().expect("copy listener");
        let listen = inherited.as_raw_fd().to_string();
        spawn_inherited(command, listen, vec![inherited.into()])
    };
    let mut server = launch(0o660);
    assert!(!server.wait_exit().success());
    let mut log = String::new();
    server
        .0
        .stderr
        .take()
        .expect("stderr")
        .read_to_string(&mut log)
        .expect("log");
    assert!(log.contains("mode 0660"), "{log}");
    assert!(!log.contains("listening on"), "{log}");

    let mut server = launch(0o600);
    wait_unix_status(&path, "/health", 200);
    drop(server.0.stderr.take());
    signal("-HUP", server.0.id());
    assert!(server.wait_exit().success());
}

#[test]
fn inherited_admin_socket_must_be_private() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("admin.sock");
    let admin = UnixListener::bind(&path).expect("bind admin");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o660)).expect("chmod");
    let tcp = std::net::TcpListener::bind("127.0.0.1:0").expect("bind TCP");
    let mut command = server_command(libc::SIG_DFL);
    command
        .args(["serve", "--backend", "cpu", "--model", "t=/nonexistent"])
        .args(["--port", "0", "--api-key", "k", "--admin-socket"])
        .arg(&path);
    let listen = format!("{},admin={}", tcp.as_raw_fd(), admin.as_raw_fd());
    let mut server = spawn_inherited(command, listen, vec![tcp.into(), admin.into()]);
    assert!(!server.wait_exit().success());
    let mut log = String::new();
    server
        .0
        .stderr
        .take()
        .expect("stderr")
        .read_to_string(&mut log)
        .expect("log");
    assert!(log.contains("admin.sock has mode 0660"), "{log}");
}

#[test]
fn relay_hands_over_without_refusing_connections() {
    let (mut old, port, rx) = serve(&[]);
    let stop = Arc::new(AtomicBool::new(false));
    let (clients, ok, failed) = health_clients(port, &stop);
    wait_served(&ok, 0, "clients idle before the relay");
    signal("-USR2", old.0.id());
    let child = RelayChild::ready(&rx);
    // NOTE: drain at 60 s: exiting before 10 s proves the parent was not
    // stuck in an accept taken by the child.
    assert!(old.wait_exit().success());
    let served_before = ok.load(Ordering::Relaxed);
    wait_served(&ok, served_before, "the new process does not serve");
    stop.store(true, Ordering::Relaxed);
    for client in clients {
        client.join().expect("client");
    }
    assert_eq!(failed.load(Ordering::Relaxed), 0, "connections refused");
    assert!(
        ok.load(Ordering::Relaxed) > served_before,
        "the new process does not serve"
    );
    assert!(health(port));
    assert_ne!(child.0 as u32, old.0.id());
}

/// A connection accepted by the parent during the relay `fork` reaches the
/// child without FD_CLOEXEC (non-atomic accept outside Linux): the child
/// closes it, otherwise the parent's client would never see the end of its response.
#[test]
fn undeclared_inherited_socket_is_closed() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
    let mut client =
        TcpStream::connect(listener.local_addr().expect("address")).expect("connection");
    let (accepted, _) = listener.accept().expect("accept");
    let (_server, _, _, rx) = spawn_serve(&[], false, vec![accepted.into()]);
    wait_line(&rx, "undeclared");
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("timeout");
    let read = client.read(&mut [0u8; 1]);
    assert_eq!(read.expect("end of stream expected"), 0);
}

#[test]
fn sigusr2_with_ssd_keeps_parent_serving() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let cache = dir.path().join("cache");
    for shared in [false, true] {
        let mut args = vec![
            "--prefix-cache-ssd-dir",
            cache.to_str().expect("cache path"),
        ];
        if shared {
            args.extend([
                "--prefix-cache-ssd-share",
                "team",
                "--set",
                "serve.relay_mode=sequential",
            ]);
        }
        let (mut server, port, rx) = serve(&args);
        signal("-USR2", server.0.id());
        assert_eq!(
            wait_line(&rx, "upgrade refused"),
            "saragossa serve SIGUSR2 upgrade refused: SSD cache locked (cache.lock), service kept, restart required"
        );
        assert!(server.0.try_wait().expect("try_wait").is_none());
        assert!(health(port));
        let lock = std::fs::File::open(cache.join("cache.lock")).expect("cache lock");
        assert_eq!(
            fs2::FileExt::try_lock_exclusive(&lock).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        drop(server);
        fs2::FileExt::try_lock_exclusive(&lock).expect("lock released on exit");
    }
}

#[test]
fn failed_child_keeps_parent_serving() {
    let (mut server, port, rx) = serve(&["--upgrade-binary", "/usr/bin/false"]);
    signal("-USR2", server.0.id());
    wait_line(&rx, "relay failed, service kept");
    let still_running = server.0.try_wait().expect("try_wait").is_none();
    let alive = health(port);
    assert!(still_running && alive);
}

/// Forced sequential mode: the child's engine waits for the parent to exit,
/// and a request received in the meantime waits in the queue instead of being refused.
///
/// NOTE: the test itself keeps the parent alive through an idle connection and
/// releases it by closing it. Comparing the arrival of the reply with
/// `try_wait` would be a race: the child sees its parent change (end of
/// `exit`, after memory is released) slightly before the zombie is visible to
/// `waitpid`.
#[test]
fn sequential_relay_queues_until_parent_exits() {
    let (mut old, port, rx) = serve(&["--set", "serve.relay_mode=sequential"]);
    // Idle connection: the parent serves it until the test closes it
    // (read timeout 30 s, drain 60 s).
    let idle = TcpStream::connect(("127.0.0.1", port)).expect("idle connection");
    // The accept queue is FIFO and only the parent still accepts: a reply on a
    // connection opened afterwards proves the idle one is with the parent
    // (under load, a fixed wait left it with the child).
    assert!(health(port), "idle parent");
    let stop = Arc::new(AtomicBool::new(false));
    let (clients, _ok, failed) = health_clients(port, &stop);
    signal("-USR2", old.0.id());
    wait_line(&rx, "sequential relay: the child will wait");
    // After "accept stopped" the parent accepts no more: the next request is
    // necessarily with the child (otherwise the parent would serve it itself).
    // The two lines come from two threads, in any order.
    let (mut child, mut stopped) = (None, false);
    while child.is_none() || !stopped {
        let line = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("relay or accept stop missing");
        stopped |= line.contains("relay: accept stopped");
        if line.contains("ready, draining") {
            child = RelayChild::from_line(&line);
        }
    }
    let _child = child.expect("child pid");
    let mut chat = TcpStream::connect(("127.0.0.1", port)).expect("chat connection");
    let body = r#"{"model":"t","messages":[{"role":"user","content":"x"}]}"#;
    write!(
        chat,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("chat request");
    // While the parent lives, the request stays queued: nothing to read.
    chat.set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut early = [0u8; 1];
    let early = chat.read(&mut early);
    let parent_alive = old.0.try_wait().expect("try_wait").is_none();
    // The parent exits once its last connection is closed; the queued request
    // is then served by the child.
    drop(idle);
    wait_line(&rx, "exited, engine active");
    assert!(old.wait_exit().success());
    chat.set_read_timeout(Some(Duration::from_secs(30)))
        .expect("timeout");
    let mut reply = String::new();
    let _ = chat.read_to_string(&mut reply);
    stop.store(true, Ordering::Relaxed);
    for client in clients {
        client.join().expect("client");
    }
    assert!(parent_alive, "parent exited before the test released it");
    assert!(
        early.is_err(),
        "the child engine answered before the parent exited: {early:?}"
    );
    assert!(reply.starts_with("HTTP/1.1 "), "reply: {reply:?}");
    assert!(!reply.contains("inference queue full"), "{reply}");
    assert_eq!(failed.load(Ordering::Relaxed), 0, "connections refused");
}

/// Relay with the h2 listener (and WebTransport if compiled in): no h2 request
/// lost, and the h2 connection held by the parent receives GOAWAY.
#[cfg(feature = "h2")]
#[test]
fn relay_with_h2_refuses_nothing() {
    let (mut old, port, h2_port, rx) = spawn_serve(&[], true, Vec::new());
    let h2_port = h2_port.expect("h2 port");
    // h2 connection held by the parent, driven on its own thread to answer the
    // GOAWAY PING in two steps.
    let (connected, connected_rx) = mpsc::channel();
    let (check, check_rx) = tokio::sync::oneshot::channel::<()>();
    let held = thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async move {
            let tcp = tokio::net::TcpStream::connect(("127.0.0.1", h2_port))
                .await
                .expect("h2 connection");
            let (mut client, conn) = h2::client::handshake(tcp).await.expect("h2 handshake");
            let conn = tokio::spawn(conn);
            connected.send(()).expect("signal");
            let _ = check_rx.await;
            let ended = tokio::time::timeout(Duration::from_secs(5), conn).await;
            let request = http::Request::post("http://x/v1/audio/enhance/h2")
                .body(())
                .expect("request");
            let refused = client.send_request(request, true).err();
            (ended.is_ok(), refused.is_some_and(|e| e.is_go_away()))
        })
    });
    connected_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("held h2 connection");
    let stop = Arc::new(AtomicBool::new(false));
    let (mut clients, _ok, failed) = health_clients(port, &stop);
    let (h2_ok, h2_failed) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    for _ in 0..2 {
        let (stop, ok, failed) = (stop.clone(), h2_ok.clone(), h2_failed.clone());
        clients.push(thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            while !stop.load(Ordering::Relaxed) {
                let counter = if runtime.block_on(h2_request(h2_port)) {
                    &ok
                } else {
                    &failed
                };
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    wait_served(&h2_ok, 0, "h2 clients idle before the relay");
    signal("-USR2", old.0.id());
    #[cfg(feature = "webtransport")]
    wait_line(&rx, "inherited wt socket");
    let _child = RelayChild::ready(&rx);
    assert!(old.wait_exit().success());
    let served_before = h2_ok.load(Ordering::Relaxed);
    wait_served(&h2_ok, served_before, "the child does not serve h2");
    stop.store(true, Ordering::Relaxed);
    for client in clients {
        client.join().expect("client");
    }
    let _ = check.send(());
    let goaway = held.join().expect("held connection");
    assert_eq!(
        failed.load(Ordering::Relaxed),
        0,
        "HTTP/1 connections refused"
    );
    assert_eq!(h2_failed.load(Ordering::Relaxed), 0, "h2 requests lost");
    assert!(
        h2_ok.load(Ordering::Relaxed) > served_before,
        "the child does not serve h2"
    );
    assert_eq!(goaway, (true, true), "parent h2 connection without GOAWAY");
}

/// One h2 request on a fresh connection; a GOAWAY received before opening the
/// stream is replayed on another connection, as an HTTP/2 client does.
#[cfg(feature = "h2")]
async fn h2_request(port: u16) -> bool {
    for _ in 0..3 {
        match h2_once(port).await {
            Ok(()) => return true,
            Err(e) if e.is_go_away() || e.reason() == Some(h2::Reason::REFUSED_STREAM) => {}
            Err(e) => {
                eprintln!("h2 request failed: {e}");
                return false;
            }
        }
    }
    false
}

#[cfg(feature = "h2")]
async fn h2_once(port: u16) -> Result<(), h2::Error> {
    let Ok(tcp) = tokio::net::TcpStream::connect(("127.0.0.1", port)).await else {
        return Err(h2::Error::from(h2::Reason::CONNECT_ERROR));
    };
    let (client, conn) = h2::client::handshake(tcp).await?;
    let driver = tokio::spawn(conn);
    let mut client = client.ready().await?;
    let request = http::Request::post("http://x/v1/audio/enhance/h2")
        .header("authorization", "Bearer k")
        .body(())
        .expect("request");
    let (response, _) = client.send_request(request, true)?;
    let _status = response.await?.status();
    drop(client);
    let _ = driver.await;
    Ok(())
}
