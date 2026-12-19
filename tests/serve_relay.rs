//! Signal handling in `saragossa serve` without weights: SIGHUP reloads a
//! profile or drains and exits. SIGUSR2 hands over without refusing connections,
//! and the old process exits only after a successful relay.
//! Tests synchronize on events (log lines, process exit, completed requests),
//! never on a fixed wait.
#![cfg(all(unix, feature = "serve"))]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

/// Starts `serve` over TCP; returns the process, the port and its stderr lines.
fn serve(extra: &[&str]) -> (Child, u16, mpsc::Receiver<String>) {
    let (child, port, _, rx) = spawn_serve(extra, false, Vec::new());
    (child, port, rx)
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
) -> (Child, u16, Option<u16>, mpsc::Receiver<String>) {
    let bind = || std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
    let main = bind();
    let port = main.local_addr().expect("address").port();
    let mut listen = main.as_raw_fd().to_string();
    let mut owned: Vec<OwnedFd> = vec![main.into()];
    let mut command = Command::new(env!("CARGO_BIN_EXE_saragossa"));
    let mut h2_port = None;
    if enhance {
        let h2 = bind();
        let addr = h2.local_addr().expect("adresse h2");
        h2_port = Some(addr.port());
        command.env("SARAGOSSA_ENHANCE_H2_ADDR", addr.to_string());
        listen.push_str(&format!(",h2={}", h2.as_raw_fd()));
        owned.push(h2.into());
        #[cfg(feature = "webtransport")]
        {
            let wt = std::net::UdpSocket::bind("127.0.0.1:0").expect("socket wt");
            let addr = wt.local_addr().expect("adresse wt");
            command.env("SARAGOSSA_ENHANCE_WEBTRANSPORT_ADDR", addr.to_string());
            listen.push_str(&format!(",wt={}", wt.as_raw_fd()));
            owned.push(wt.into());
        }
    }
    owned.extend(stray);
    command
        .args(["serve", "--port", &port.to_string(), "--api-key", "k"])
        .args(["--model", "t=/nonexistent", "--backend", "cpu"])
        .args(["--set", "serve.drain_timeout_secs=60"])
        .args(extra)
        .env_remove("SARAGOSSA_CONFIG")
        // NOTE: otherwise a relay child orphaned after a failure would keep
        // cargo's output open, and the test would never finish.
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = spawn_inherited(command, listen, owned);
    let (lines, rx) = mpsc::channel();
    let stderr = child.stderr.take().expect("stderr");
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
            child.try_wait().expect("try_wait").is_none(),
            "serve exited at startup"
        );
        thread::sleep(Duration::from_millis(50));
    }
    (child, port, h2_port, rx)
}

fn spawn_inherited(mut command: Command, listen: String, owned: Vec<OwnedFd>) -> Child {
    use std::os::unix::process::CommandExt;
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
    command.spawn().expect("spawn")
}

fn health(port: u16) -> bool {
    let Ok(stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    get_ok(stream, "/health")
}

fn unix_get_ok(socket: &std::path::Path, route: &str) -> bool {
    let Ok(stream) = UnixStream::connect(socket) else {
        return false;
    };
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("timeout");
    get_ok(stream, route)
}

fn get_ok(mut stream: impl Read + Write, route: &str) -> bool {
    let mut reply = String::new();
    write!(stream, "GET {route} HTTP/1.1\r\nHost: x\r\n\r\n")
        .and_then(|()| stream.read_to_string(&mut reply))
        .is_ok()
        && reply.starts_with("HTTP/1.1 200")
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

fn child_pid(rx: &mpsc::Receiver<String>) -> u32 {
    parse_child_pid(&wait_line(rx, "ready, draining")).expect("child pid")
}

fn parse_child_pid(line: &str) -> Option<u32> {
    line.split("child pid ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|pid| pid.parse().ok())
}

fn wait_exit(child: &mut Child, within: Duration) {
    let deadline = Instant::now() + within;
    while child.try_wait().expect("try_wait").is_none() {
        assert!(Instant::now() < deadline, "the old process does not exit");
        thread::sleep(Duration::from_millis(50));
    }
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
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn sighup_without_profile_drains_then_exits() {
    let (child, port, rx) = serve(&[]);
    let mut server = Server(child);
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
    pending.write_all(b"\r\n").expect("complete request");
    let mut reply = String::new();
    pending
        .read_to_string(&mut reply)
        .expect("drained response");
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    wait_exit(&mut server.0, Duration::from_secs(10));
    assert!(server.0.wait().expect("exit status").success());
}

#[test]
fn sighup_without_profile_bounds_the_drain() {
    let (child, port, rx) = serve(&["--set", "serve.drain_timeout_secs=1"]);
    let mut server = Server(child);
    let _idle = TcpStream::connect(("127.0.0.1", port)).expect("idle connection");
    assert!(health(port));
    signal("-HUP", server.0.id());
    wait_exit(&mut server.0, Duration::from_secs(10));
    wait_line(&rx, "drain timeout reached");
    assert!(server.0.wait().expect("exit status").success());
}

#[test]
fn sighup_with_profile_keeps_reloading_after_stderr_closes() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let socket = dir.path().join("serve.sock");
    let profile = dir.path().join("serve.toml");
    // Model discovery only needs readable metadata. No weights are loaded.
    std::fs::write(dir.path().join("config.json"), "{}").expect("metadata");
    let write_profile = |id: &str| {
        let text = format!("[[models]]\nid = \"{id}\"\npath = {:?}\n", dir.path());
        std::fs::write(&profile, text).expect("profile");
    };
    write_profile("initial");
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_saragossa"))
            .args(["serve", "--backend", "cpu", "--socket"])
            .arg(&socket)
            .arg("--config")
            .arg(&profile)
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn"),
    );
    let wait_model = |id: &str| {
        let deadline = Instant::now() + Duration::from_secs(10);
        let route = format!("/v1/models/{id}");
        while !unix_get_ok(&socket, &route) {
            assert!(Instant::now() < deadline, "missing model {id}");
            thread::sleep(Duration::from_millis(25));
        }
    };
    wait_model("initial");
    assert_eq!(
        std::fs::metadata(&socket)
            .expect("socket")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    drop(server.0.stderr.take());
    for id in ["second", "third"] {
        write_profile(id);
        signal("-HUP", server.0.id());
        wait_model(id);
    }
}

#[test]
fn inherited_unix_socket_must_be_private() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("serve.sock");
    let listener = UnixListener::bind(&path).expect("bind");
    let launch = |mode| {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).expect("chmod");
        let mut command = Command::new(env!("CARGO_BIN_EXE_saragossa"));
        command
            .args(["serve", "--backend", "cpu", "--model", "t=/nonexistent"])
            .arg("--socket")
            .arg(&path)
            .env_remove("SARAGOSSA_CONFIG")
            .stderr(Stdio::piped());
        let inherited = listener.try_clone().expect("copy listener");
        let listen = inherited.as_raw_fd().to_string();
        Server(spawn_inherited(command, listen, vec![inherited.into()]))
    };
    let mut server = launch(0o660);
    wait_exit(&mut server.0, Duration::from_secs(10));
    assert!(!server.0.wait().expect("exit status").success());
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
    assert!(unix_get_ok(&path, "/health"));
    drop(server.0.stderr.take());
    signal("-HUP", server.0.id());
    wait_exit(&mut server.0, Duration::from_secs(10));
    assert!(server.0.wait().expect("exit status").success());
}

#[test]
fn relay_hands_over_without_refusing_connections() {
    let (mut old, port, rx) = serve(&[]);
    let stop = Arc::new(AtomicBool::new(false));
    let (clients, ok, failed) = health_clients(port, &stop);
    wait_served(&ok, 0, "clients idle before the relay");
    signal("-USR2", old.id());
    let new_pid = child_pid(&rx);
    // NOTE: drain at 60 s: exiting before 10 s proves the parent was not
    // stuck in an accept taken by the child.
    wait_exit(&mut old, Duration::from_secs(10));
    let served_before = ok.load(Ordering::Relaxed);
    wait_served(&ok, served_before, "the new process does not serve");
    stop.store(true, Ordering::Relaxed);
    for client in clients {
        client.join().expect("client");
    }
    let alive = health(port);
    signal("-TERM", new_pid);
    assert_eq!(failed.load(Ordering::Relaxed), 0, "connections refused");
    assert!(
        ok.load(Ordering::Relaxed) > served_before,
        "the new process does not serve"
    );
    assert!(alive);
    assert_ne!(new_pid, old.id());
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
    let (mut server, _, _, rx) = spawn_serve(&[], false, vec![accepted.into()]);
    wait_line(&rx, "undeclared");
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("timeout");
    let read = client.read(&mut [0u8; 1]);
    let _ = server.kill();
    let _ = server.wait();
    assert_eq!(read.expect("end of stream expected"), 0);
}

#[test]
fn failed_child_keeps_parent_serving() {
    let (mut server, port, rx) = serve(&["--upgrade-binary", "/usr/bin/false"]);
    signal("-USR2", server.id());
    wait_line(&rx, "service kept");
    let still_running = server.try_wait().expect("try_wait").is_none();
    let alive = health(port);
    let _ = server.kill();
    let _ = server.wait();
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
    signal("-USR2", old.id());
    wait_line(&rx, "sequential relay: the child will wait");
    // After "accept stopped" the parent accepts no more: the next request is
    // necessarily with the child (otherwise the parent would serve it itself).
    // The two lines come from two threads, in any order.
    let (mut new_pid, mut stopped) = (None, false);
    while new_pid.is_none() || !stopped {
        let line = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("relay or accept stop missing");
        stopped |= line.contains("relay: accept stopped");
        if line.contains("ready, draining") {
            new_pid = parse_child_pid(&line);
        }
    }
    let new_pid = new_pid.expect("child pid");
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
    let parent_alive = old.try_wait().expect("try_wait").is_none();
    // The parent exits once its last connection is closed; the queued request
    // is then served by the child.
    drop(idle);
    wait_line(&rx, "exited, engine active");
    wait_exit(&mut old, Duration::from_secs(10));
    chat.set_read_timeout(Some(Duration::from_secs(30)))
        .expect("timeout");
    let mut reply = String::new();
    let _ = chat.read_to_string(&mut reply);
    stop.store(true, Ordering::Relaxed);
    for client in clients {
        client.join().expect("client");
    }
    signal("-TERM", new_pid);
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
    let h2_port = h2_port.expect("port h2");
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
                .expect("connexion h2");
            let (mut client, conn) = h2::client::handshake(tcp).await.expect("handshake h2");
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
        .expect("connexion h2 tenue");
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
    signal("-USR2", old.id());
    #[cfg(feature = "webtransport")]
    wait_line(&rx, "inherited wt socket");
    let new_pid = child_pid(&rx);
    wait_exit(&mut old, Duration::from_secs(10));
    let served_before = h2_ok.load(Ordering::Relaxed);
    wait_served(&h2_ok, served_before, "the child does not serve h2");
    stop.store(true, Ordering::Relaxed);
    for client in clients {
        client.join().expect("client");
    }
    let _ = check.send(());
    let goaway = held.join().expect("connexion tenue");
    signal("-TERM", new_pid);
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
