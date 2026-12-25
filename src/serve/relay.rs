//! Zero-downtime relay: SIGUSR2 replaces the served binary without closing the listener.
//!
//! An active SSD prefix cache prevents relay because its exclusive lock lasts
//! until exit. Otherwise SIGUSR2 relaunches the binary at the same path (or
//! `--upgrade-binary PATH`) with the same arguments. The child inherits the
//! listening socket (`SARAGOSSA_LISTEN_FDS`; only the passed fds lose
//! FD_CLOEXEC, together with one end of a socket pair
//! `SARAGOSSA_RELAY_READY_FD`), checks that it is really a listening socket at
//! the same address, adopts it instead of binding, then writes one byte on the
//! pair just before accepting. The parent then stops accepting, lets its
//! in-flight connections finish (one request per connection) and exits, at the
//! latest after `serve.drain_timeout_secs` (30 s, like `read_timeout_secs`):
//! a longer stream is cut. A child that does not report ready within 10 min is
//! stopped. If the child exits before being ready, the parent carries on and
//! logs it. A shutdown hangup cancels a child that has yet to report ready.
//!
//! The admin and enhance listeners follow in the same variable (`7,admin=8,h2=9,wt=10`).
//! HTTP/2: the parent stops accepting, sends GOAWAY on its connections and
//! waits for them to finish. QUIC: parent and child share the UDP socket; the
//! child reads it only after its "ready" announcement, and from that
//! announcement the parent no longer reads it and closes its sessions
//! (CONNECTION_CLOSE, H3_NO_ERROR) so clients reconnect to the child. An open
//! QUIC session does not migrate, and the child presents a new self-signed
//! certificate (fingerprint to be read again).
//!
//! `serve.relay_mode`: `parallel` keeps both processes resident during the
//! drain; `sequential` starts the child without preloading, its engine waits
//! for the parent to exit (requests queue, capped by `serve.queue`) and then
//! preloads; `auto` (default) picks `sequential` only if the `serve` memory
//! guard refuses twice the current footprint.

use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use saragossa::memory_guard::{process_footprint_bytes, MemoryGuard};
use saragossa::runtime_flags::ServeSection;

use super::error::{ServeError, ServeResult};

const LISTEN_FDS_ENV: &str = "SARAGOSSA_LISTEN_FDS";
const READY_FD_ENV: &str = "SARAGOSSA_RELAY_READY_FD";
/// Pid of the parent whose exit the sequential child waits for.
const SEQUENTIAL_ENV: &str = "SARAGOSSA_RELAY_SEQUENTIAL";
const DEFAULT_DRAIN_SECS: u64 = 30;
/// Maximum wait for the "ready" signal; covers a `--preload` of large models.
const READY_TIMEOUT: Duration = Duration::from_secs(600);

static DRAINING: AtomicBool = AtomicBool::new(false);
/// Serializes spawn and the ready decision with shutdown. Never hold this
/// lock while waiting for the child's ready byte.
static PENDING_CHILD: Mutex<Option<PendingChild>> = Mutex::new(None);
static CONFIG: OnceLock<Config> = OnceLock::new();
/// Named listeners to pass on in addition to the main listener.
static SHARED: Mutex<Vec<(&'static str, RawFd)>> = Mutex::new(Vec::new());
/// Inherited named listeners, not yet adopted.
static INHERITED: Mutex<Vec<(String, RawFd)>> = Mutex::new(Vec::new());
/// Parent to wait for in a sequential relay, 0 otherwise.
static PREDECESSOR: AtomicU32 = AtomicU32::new(0);
static DEFERRED_PRELOAD: AtomicBool = AtomicBool::new(false);
/// Released by `ready` once the shared listeners may start serving requests.
static ANNOUNCED: OnceLock<()> = OnceLock::new();
/// Listeners that can be passed on, and their socket type.
const NAMED: [(&str, libc::c_int); 3] = [
    ("admin", libc::SOCK_STREAM),
    ("h2", libc::SOCK_STREAM),
    ("wt", libc::SOCK_DGRAM),
];

struct Config {
    binary: PathBuf,
    drain: Duration,
    /// `None` : auto.
    sequential: Option<bool>,
}

struct PendingChild {
    child: Child,
    ready: Arc<UnixStream>,
}

impl PendingChild {
    /// Only the thread that takes the pending child reads the byte. The read
    /// must never block a shutdown, even if the child is still starting up.
    fn read_ready(&self) -> io::Result<()> {
        self.ready.as_ref().read_exact(&mut [0])
    }

    fn cancel_if_unready(&mut self) {
        if self.read_ready().is_ok() {
            return;
        }
        if let Err(error) = self.child.kill().and_then(|()| self.child.wait()) {
            serve_log!(
                "saragossa serve: could not stop relay child {}: {error}",
                self.child.id()
            );
        }
    }
}

/// Wait outside the lock without consuming the byte. A concurrent hangup can
/// claim the child first and make the same decision from the same socket.
#[allow(unsafe_code, reason = "wait for readiness without reading the socket")]
fn wait_ready(stream: &UnixStream) -> io::Result<()> {
    let mut poll = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let start = Instant::now();
    loop {
        let remaining = READY_TIMEOUT.saturating_sub(start.elapsed());
        // SAFETY: stream owns the fd and poll is one live, writable pollfd
        // throughout the call. The ten-minute limit fits in a c_int in ms.
        let result = unsafe { libc::poll(&mut poll, 1, remaining.as_millis() as libc::c_int) };
        if result > 0 {
            return Ok(());
        }
        if result == 0 {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Removes `--upgrade-binary PATH` from `args` and freezes the relay binary,
/// the drain timeout and the mode; call at startup, before any replacement.
pub(super) fn configure(args: &mut Vec<String>, serve: &ServeSection) -> ServeResult<()> {
    let mut binary = None;
    if let Some(at) = args.iter().position(|arg| arg == "--upgrade-binary") {
        if at + 1 >= args.len() {
            return Err(ServeError::args("--upgrade-binary expects a value"));
        }
        binary = Some(PathBuf::from(args.remove(at + 1)));
        args.remove(at);
    }
    // NOTE: read now, because on Linux the link to a replaced binary ends
    // in "(deleted)".
    let binary = match binary {
        Some(path) => path,
        None => std::env::current_exe().map_err(|e| ServeError::io("current binary", e))?,
    };
    let drain = Duration::from_secs(serve.drain_timeout_secs.unwrap_or(DEFAULT_DRAIN_SECS));
    let sequential = match serve.relay_mode.as_deref() {
        None | Some("auto") => None,
        Some("parallel") => Some(false),
        Some("sequential") => Some(true),
        Some(other) => {
            return Err(ServeError::args(format!(
                "serve.relay_mode={other} invalide (auto, parallel, sequential)"
            )))
        }
    };
    let relayed =
        std::env::var_os(LISTEN_FDS_ENV).is_some() || std::env::var_os(READY_FD_ENV).is_some();
    if relayed {
        close_undeclared_sockets();
    }
    if let Ok(pid) = std::env::var(SEQUENTIAL_ENV) {
        std::env::remove_var(SEQUENTIAL_ENV);
        // NOTE: outside a relay, a stray variable would block the engine.
        if relayed {
            let pid = pid
                .parse()
                .map_err(|_| ServeError::args(format!("{SEQUENTIAL_ENV}={pid} invalide")))?;
            PREDECESSOR.store(pid, Ordering::Relaxed);
        } else {
            serve_log!("saragossa serve relay: {SEQUENTIAL_ENV} ignored outside a relay");
        }
    }
    let _ = CONFIG.set(Config {
        binary,
        drain,
        sequential,
    });
    Ok(())
}

/// Closes the inherited sockets without FD_CLOEXEC that the parent did not
/// declare (`SARAGOSSA_LISTEN_FDS`, "ready" fd).
///
/// NOTE: outside Linux, `accept` followed by `FD_CLOEXEC` is not atomic in
/// std or in mio: a connection accepted by the parent during the relay `fork`
/// leaks into the child. The parent answers it and closes it, but the child's
/// copy holds back the FIN and the client waits for the end of the response
/// until its timeout. Every fd opened by this process has FD_CLOEXEC; only
/// inherited sockets that lack the flag and are undeclared get closed.
#[allow(unsafe_code)]
fn close_undeclared_sockets() {
    let ready = std::env::var(READY_FD_ENV).ok().and_then(|v| parse_fd(&v));
    let mut declared: Vec<RawFd> = ready.into_iter().collect();
    if let Ok(value) = std::env::var(LISTEN_FDS_ENV) {
        // NOTE: an invalid list is rejected later by `inherited`; without a
        // reliable list, nothing is closed.
        let Some((main, named)) = parse_listen(&value, ready) else {
            return;
        };
        declared.push(main);
        declared.extend(named.iter().map(|(_, fd, _)| *fd));
    }
    let Ok(entries) = std::fs::read_dir("/dev/fd") else {
        return;
    };
    let fds: Vec<RawFd> = entries
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    for fd in fds {
        if fd <= 2 || declared.contains(&fd) || option(fd, libc::SO_TYPE).is_none() {
            continue;
        }
        // SAFETY: reads the flags of an fd; a closed fd just makes the call fail.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags < 0 || flags & libc::FD_CLOEXEC != 0 {
            continue;
        }
        serve_log!("saragossa serve relay: undeclared inherited socket (fd {fd}), closed");
        // SAFETY: inherited socket without FD_CLOEXEC or declaration: no code
        // in this process owns it, and it is closed only once.
        unsafe { libc::close(fd) };
    }
}

/// True if preloading waits for the parent to exit (sequential relay).
pub(super) fn defer_preload(preload: bool) -> bool {
    let deferred = preload && PREDECESSOR.load(Ordering::Relaxed) != 0;
    DEFERRED_PRELOAD.store(deferred, Ordering::Relaxed);
    deferred
}

/// On the engine thread, before the first request: in a sequential relay,
/// waits for the parent to exit (requests stay queued); true if the deferred
/// preload is to be done now.
pub(super) fn await_predecessor() -> bool {
    let parent = PREDECESSOR.swap(0, Ordering::Relaxed);
    if parent == 0 {
        return false;
    }
    serve_log!("saragossa serve sequential relay: engine waiting for parent {parent} to exit");
    // NOTE: the parent exits after its drain timeout at the latest; the child
    // is then reparented.
    while std::os::unix::process::parent_id() == parent {
        std::thread::sleep(Duration::from_millis(50));
    }
    serve_log!("saragossa serve sequential relay: parent {parent} exited, engine active");
    DEFERRED_PRELOAD.load(Ordering::Relaxed)
}

/// A hangup or a successful handover stops all listeners.
pub(super) fn draining() -> bool {
    DRAINING.load(Ordering::Relaxed)
}

/// A hangup can win the race with the relay thread for the ready byte.
/// Only the winner starts a drain timer.
fn begin_drain() -> bool {
    let mut pending = lock(&PENDING_CHILD);
    if draining() {
        return false;
    }
    if let Some(successor) = pending.as_mut() {
        // The last connection can let main exit as soon as DRAINING is set.
        // Reap only an unready child. A ready one owns the listener already.
        successor.cancel_if_unready();
    }
    publish_drain();
    if let Some(successor) = pending.take() {
        // The relay thread may still hold the socket in poll. Acknowledge
        // the handover now so a ready admin listener need not time out.
        let _ = successor.ready.shutdown(std::net::Shutdown::Write);
    }
    true
}

/// Publish while holding PENDING_CHILD, before the child can observe EOF.
fn publish_drain() {
    DRAINING.store(true, Ordering::Relaxed);
    saragossa::runtime_flags::duty_wake();
}

pub(super) fn hangup_and_exit() {
    if begin_drain() {
        exit_after_drain("SIGHUP without a reloadable source")
    }
}

/// The main thread returns when the last connection finishes. The signal
/// thread enforces the same upper bound for a hangup and a relay.
fn exit_after_drain(reason: &str) -> ! {
    let timeout = CONFIG
        .get()
        .expect("invariant: relay configured before signal handlers")
        .drain;
    serve_log!(
        "saragossa serve {reason}, draining (max {}s)",
        timeout.as_secs()
    );
    std::thread::sleep(timeout);
    serve_log!("saragossa serve: drain timeout reached, exiting");
    std::process::exit(0);
}

/// Registers a named listener to pass on to the next relay.
pub(super) fn share(name: &'static str, fd: RawFd) {
    lock(&SHARED).push((name, fd));
}

/// Listening socket inherited from a relaying parent; `None` outside a relay.
/// The caller checks that it listens on the expected address. Named
/// listeners are set aside for [`inherited_named`].
pub(super) fn inherited() -> ServeResult<Option<OwnedFd>> {
    let Ok(value) = std::env::var(LISTEN_FDS_ENV) else {
        return Ok(None);
    };
    // NOTE: subprocesses must not believe they inherit these fds; std
    // serializes its own accesses to the environment.
    std::env::remove_var(LISTEN_FDS_ENV);
    let (main, named) = parse_listen(&value, env_fd(READY_FD_ENV)?)
        .ok_or_else(|| ServeError::args(format!("{LISTEN_FDS_ENV}={value} invalide")))?;
    for (name, fd, kind) in &named {
        if option(*fd, libc::SO_TYPE) != Some(*kind) {
            return Err(ServeError::args(format!(
                "inherited {name} socket (fd {fd}) has an unexpected type"
            )));
        }
    }
    let named = named
        .into_iter()
        .map(|(name, fd, _)| (name.to_string(), fd))
        .collect();
    *lock(&INHERITED) = named;
    adopt(main, libc::SOCK_STREAM, "listening").map(Some)
}

/// Inherited listener: name, fd and socket type.
type Named = (&'static str, RawFd, libc::c_int);

/// Splits `main[,name=fd]...`: known and unique names, unique fds, distinct
/// from the "ready" fd; `None` otherwise.
fn parse_listen(value: &str, ready: Option<RawFd>) -> Option<(RawFd, Vec<Named>)> {
    let mut parts = value.split(',');
    let main = parse_fd(parts.next()?)?;
    // NOTE: a duplicate fd would be owned twice (double close).
    let mut seen: Vec<RawFd> = ready.into_iter().collect();
    if seen.contains(&main) {
        return None;
    }
    seen.push(main);
    let mut named = Vec::new();
    for part in parts {
        let (name, fd) = part.split_once('=')?;
        let &(name, kind) = NAMED.iter().find(|(known, _)| *known == name)?;
        let fd = parse_fd(fd)?;
        if seen.contains(&fd) || named.iter().any(|(known, _, _)| *known == name) {
            return None;
        }
        seen.push(fd);
        named.push((name, fd, kind));
    }
    Some((main, named))
}

/// True once this process has announced itself ready: it can read the shared
/// sockets without stealing the parent's datagrams.
#[cfg(feature = "webtransport")]
pub(super) fn announced() -> bool {
    ANNOUNCED.get().is_some()
}

/// Block a dedicated listener thread without polling during startup.
pub(super) fn wait_for_ready() {
    ANNOUNCED.wait();
}

/// Inherited listener `name`, of type `kind` (`SOCK_STREAM` or
/// `SOCK_DGRAM`); `None` if it was not passed on.
pub(super) fn inherited_named(name: &str, kind: libc::c_int) -> ServeResult<Option<OwnedFd>> {
    let mut named = lock(&INHERITED);
    let Some(at) = named.iter().position(|(n, _)| n == name) else {
        return Ok(None);
    };
    let (_, fd) = named.remove(at);
    drop(named);
    adopt(fd, kind, name).map(Some)
}

/// Checks the type of the inherited socket `fd`, takes ownership and restores FD_CLOEXEC.
#[allow(unsafe_code)]
fn adopt(fd: RawFd, kind: libc::c_int, label: &str) -> ServeResult<OwnedFd> {
    // NOTE: the caller checks the local address; SO_ACCEPTCONN is checked
    // where the system exposes it (not macOS, which answers ENOPROTOOPT).
    if option(fd, libc::SO_TYPE) != Some(kind) {
        return Err(ServeError::args(format!(
            "inherited {label} socket (fd {fd}) has an unexpected type"
        )));
    }
    if kind == libc::SOCK_STREAM && option(fd, libc::SO_ACCEPTCONN) == Some(0) {
        return Err(ServeError::args(format!(
            "inherited {label} socket (fd {fd}) is not listening"
        )));
    }
    // SAFETY: socket checked above, passed to this process only by the parent
    // and removed from the inheritance lists; nobody else closes it.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: owned, valid fd; restores FD_CLOEXEC for subprocesses.
    if unsafe { libc::fcntl(owned.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
        return Err(ServeError::io(
            "FD_CLOEXEC of the inherited socket",
            io::Error::last_os_error(),
        ));
    }
    serve_log!("saragossa serve relay: inherited {label} socket (fd {fd})");
    Ok(owned)
}

/// Tells the parent that the child accepts; no effect outside a relay.
/// First closes the inherited listeners this binary did not adopt: an orphan
/// listener would accept connections that are never served. Only the fds of
/// `INHERITED`, validated by [`inherited`] (unique, known name and type), are
/// closed.
#[allow(unsafe_code)]
pub(super) fn ready() -> ServeResult<()> {
    for (name, fd) in lock(&INHERITED).drain(..) {
        serve_log!("saragossa serve relay: unused inherited {name} socket, closed");
        // SAFETY: fd validated and passed by the parent, never adopted here;
        // removed from the list, it is closed only once.
        drop(unsafe { OwnedFd::from_raw_fd(fd) });
    }
    let Some(fd) = env_fd(READY_FD_ENV)? else {
        let _ = ANNOUNCED.set(());
        return Ok(());
    };
    // SAFETY: end of the pair passed by the parent for this sole use; it is
    // closed on drop, after the byte.
    let mut stream = unsafe { UnixStream::from_raw_fd(fd) };
    std::env::remove_var(READY_FD_ENV);
    stream
        .write_all(b"1")
        .map_err(|e| ServeError::io("relay ready signal", e))?;
    if lock(&SHARED).iter().any(|(name, _)| *name == "admin") {
        // The parent closes its end after disabling accept. Wait for that
        // transition so consecutive status polls cannot switch back to it.
        // Once announced, keep serving even if a foreign launcher holds the fd.
        if let Err(error) = stream
            .set_read_timeout(Some(Duration::from_secs(1)))
            .and_then(|()| stream.read(&mut [0]))
        {
            serve_log!("saragossa serve relay: waiting for parent drain: {error}");
        }
    }
    let _ = ANNOUNCED.set(());
    Ok(())
}

/// Integer socket option of `fd`, `None` if the call fails.
#[allow(unsafe_code)]
fn option(fd: RawFd, name: libc::c_int) -> Option<libc::c_int> {
    let mut value: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: buffer and length valid for a `c_int`; an invalid fd or one
    // that is not a socket only makes the call fail.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            name,
            (&mut value as *mut libc::c_int).cast(),
            &mut len,
        )
    };
    (rc == 0).then_some(value)
}

fn parse_fd(value: &str) -> Option<RawFd> {
    value.parse::<RawFd>().ok().filter(|fd| *fd > 2)
}

fn env_fd(name: &str) -> ServeResult<Option<RawFd>> {
    match std::env::var(name) {
        Ok(value) => parse_fd(&value)
            .map(Some)
            .ok_or_else(|| ServeError::args(format!("{name}={value} invalide"))),
        Err(_) => Ok(None),
    }
}

/// Incoming connections up to the relay: waits for `fd` to become readable in
/// 250 ms slices so `DRAINING` is seen without depending on a blocked accept.
///
/// `fd` must be non-blocking: parent and child share the accept queue, and one
/// can take the connection the other saw through `poll`; `WouldBlock` then
/// goes back to `poll` instead of blocking in `accept`. O_NONBLOCK is shared
/// by both processes, which both pass through here.
pub(super) fn incoming<S>(
    fd: RawFd,
    mut accept: impl FnMut() -> io::Result<S>,
) -> impl Iterator<Item = io::Result<S>> {
    std::iter::from_fn(move || loop {
        if DRAINING.load(Ordering::Relaxed) {
            serve_log!("saragossa serve relay: accept stopped");
            return None;
        }
        let mut poll = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        #[allow(unsafe_code)]
        // SAFETY: a single valid `pollfd`, alive for the duration of the call.
        let ready = unsafe { libc::poll(&mut poll, 1, 250) };
        // NOTE: re-read after `poll`: a connection that arrived during the wait
        // goes to the successor.
        if ready > 0 && !DRAINING.load(Ordering::Relaxed) {
            match accept() {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => continue,
                accepted => return Some(accepted),
            }
        }
        if ready < 0 {
            let error = io::Error::last_os_error();
            if error.kind() != io::ErrorKind::Interrupted {
                return Some(Err(error));
            }
        }
    })
}

/// Installs SIGUSR2 and the thread that drives the relay of the `listener` socket.
pub(super) fn watch(listener: RawFd) {
    super::reload::trap(libc::SIGUSR2);
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(250));
        if !super::reload::take(libc::SIGUSR2) {
            continue;
        }
        if draining() {
            serve_log!("saragossa serve relay ignored: already draining");
            continue;
        }
        let Some(config) = CONFIG.get() else {
            serve_log!("saragossa serve relay refused: not configured");
            continue;
        };
        match try_relay(config, listener) {
            Ok(Some(pid)) => exit_after_drain(&format!("relay: child pid {pid} ready")),
            Ok(None) => return,
            Err(error) => {
                let _ = writeln!(io::stderr(), "saragossa serve {error}");
            }
        }
    });
}

#[derive(Debug, thiserror::Error)]
enum RelayError {
    #[error(
        "SIGUSR2 upgrade refused: SSD cache locked (cache.lock), service kept, restart required"
    )]
    SsdCacheLocked,
    #[error("relay failed, service kept: {0}")]
    Handover(#[from] ServeError),
}

fn try_relay(config: &Config, listener: RawFd) -> Result<Option<u32>, RelayError> {
    // NOTE: even a sequential child opens the store before announcing readiness.
    // The parent cannot release its lock until after that announcement.
    if saragossa::decoder::persistent_prefix_enabled() {
        return Err(RelayError::SsdCacheLocked);
    }
    let sequential = config.sequential.unwrap_or_else(over_budget);
    if sequential {
        let _ = writeln!(
            io::stderr(),
            "saragossa serve sequential relay: the child will wait for this process to exit"
        );
    }
    Ok(hand_over(&config.binary, listener, sequential)?)
}

/// True if the `serve` memory guard refuses a second process of the same
/// footprint; false if it is disabled or the measurement is unavailable.
fn over_budget() -> bool {
    process_footprint_bytes()
        .and_then(|footprint| MemoryGuard::serve().projection_over_limit(footprint))
        .is_some()
}

/// Removes `--api-key VALUE` from the child's command line: the token reaches
/// it through `SARAGOSSA_API_KEY`, set at startup, and stays out of `ps`.
fn without_api_key(args: impl Iterator<Item = std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    let mut kept = Vec::new();
    let mut args = args;
    while let Some(arg) = args.next() {
        if arg == "--api-key" || arg == "--bearer-token" {
            args.next();
        } else {
            kept.push(arg);
        }
    }
    kept
}

/// Returns the ready child's pid, or None if a hangup cancelled the relay.
#[allow(unsafe_code)]
fn hand_over(binary: &PathBuf, listener: RawFd, sequential: bool) -> ServeResult<Option<u32>> {
    let io_error = |context: &'static str| move |e| ServeError::io(context, e);
    let (parent_end, child_end) = UnixStream::pair().map_err(io_error("relay pair"))?;
    let parent_end = Arc::new(parent_end);
    let ready = child_end.as_raw_fd();
    let mut fds = vec![listener, ready];
    let mut listen = listener.to_string();
    for (name, fd) in lock(&SHARED).iter() {
        listen.push_str(&format!(",{name}={fd}"));
        fds.push(*fd);
    }
    let mut command = Command::new(binary);
    #[cfg(all(feature = "mcp", target_os = "macos"))]
    if std::env::var_os("SARAGOSSA_MENU_PARENT").is_some() {
        command
            .env_remove("SARAGOSSA_MENU_PARENT")
            .stdin(std::process::Stdio::null());
    }
    command
        .args(without_api_key(std::env::args_os().skip(1)))
        .env(LISTEN_FDS_ENV, listen)
        .env(READY_FD_ENV, ready.to_string());
    if sequential {
        command.env(SEQUENTIAL_ENV, std::process::id().to_string());
    }
    // SAFETY: between fork and exec only `fcntl` is called, which is
    // async-signal-safe, on an already allocated vector; it clears FD_CLOEXEC
    // only on the passed fds.
    unsafe {
        command.pre_exec(move || {
            for &fd in &fds {
                if libc::fcntl(fd, libc::F_SETFD, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    parent_end
        .set_nonblocking(true)
        .map_err(io_error("non-blocking relay socket"))?;
    {
        let mut pending = lock(&PENDING_CHILD);
        if draining() || super::reload::hangup_pending() {
            return Ok(None);
        }
        *pending = Some(PendingChild {
            child: command.spawn().map_err(io_error("relay binary launch"))?,
            ready: Arc::clone(&parent_end),
        });
    }
    // Without the parent's copy, the child's exit reads as an end of stream.
    drop(child_end);
    let waited = wait_ready(&parent_end);
    let mut pending = lock(&PENDING_CHILD);
    let Some(successor) = pending.take() else {
        // The hangup thread has already decided whether to keep the child.
        return Ok(None);
    };
    // A byte queued even at the timeout boundary completes the handover.
    if let Err(error) = successor.read_ready() {
        let mut child = successor.child;
        let _ = child.kill();
        let status = child.wait().map_err(io_error("waiting for the child"))?;
        return Err(ServeError::args(format!(
            "child {} exited before being ready ({status}, {})",
            child.id(),
            waited.err().unwrap_or(error)
        )));
    }
    // Dropping parent_end releases the child's admin listener.
    publish_drain();
    Ok(Some(successor.child.id()))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ResetDrain;

    impl Drop for ResetDrain {
        fn drop(&mut self) {
            DRAINING.store(false, Ordering::Relaxed);
            *lock(&PENDING_CHILD) = None;
        }
    }

    fn assert_drain_wakes() {
        let _serial = lock(&super::super::duty::TEST_LOCK);
        let _reset = ResetDrain;
        let epoch = saragossa::runtime_flags::duty_wake_epoch();
        super::super::duty::assert_wakes(
            || assert!(begin_drain()),
            || saragossa::runtime_flags::duty_wake_epoch() != epoch,
        );
        assert!(draining());
        assert!(!begin_drain(), "a second hangup must not restart the timer");
        // A drain that began during a GPU buffer must also skip its later pause.
        let _duty = super::super::duty::watch(|| false);
        assert!(saragossa::runtime_flags::duty_request_interrupted());
    }

    #[test]
    fn relay_ready_drain_wakes_duty_sleep() {
        assert_drain_wakes();
    }

    #[test]
    #[allow(
        unsafe_code,
        reason = "wait for the child after begin_drain takes its handle"
    )]
    fn hangup_first_reaps_only_an_unready_relay_child() {
        let _serial = lock(&super::super::duty::TEST_LOCK);
        for ready in [false, true] {
            let _reset = ResetDrain;
            let (parent, mut peer) = UnixStream::pair().expect("relay pair");
            let parent = Arc::new(parent);
            parent.set_nonblocking(true).expect("non-blocking socket");
            if ready {
                peer.write_all(b"1").expect("ready byte");
                wait_ready(&parent).expect("relay thread woke");
            }
            // Hold stdin separately so dropping the Child cannot make cat exit.
            let mut child = Command::new("cat")
                .stdin(std::process::Stdio::piped())
                .spawn()
                .expect("start child");
            let pid = child.id() as libc::pid_t;
            let stdin = child.stdin.take().expect("piped stdin");
            *lock(&PENDING_CHILD) = Some(PendingChild {
                child,
                ready: Arc::clone(&parent),
            });
            // The hangup takes the slot before hand_over can read the byte.
            assert!(begin_drain());

            drop(stdin);
            let mut status = 0;
            // SAFETY: pid identifies our child and status is a live, writable
            // c_int. An unready child was already reaped by begin_drain.
            let waited = unsafe { libc::waitpid(pid, &mut status, 0) };
            if ready {
                assert_eq!(waited, pid, "drain reaped the ready child");
                assert_eq!(status, 0, "ready child did not exit cleanly on EOF");
                // The polling thread still owns parent, but the admin
                // listener must already be free to take over.
                peer.set_nonblocking(true).expect("non-blocking peer");
                assert_eq!(peer.read(&mut [0]).expect("handover acknowledged"), 0);
            } else {
                assert_eq!(waited, -1, "drain did not reap the unready child");
                assert_eq!(
                    io::Error::last_os_error().raw_os_error(),
                    Some(libc::ECHILD)
                );
            }
            assert!(draining());
            assert!(lock(&PENDING_CHILD).is_none());
        }
    }

    #[test]
    fn child_argv_drops_the_api_key() {
        let args =
            ["--port", "1", "--api-key", "s3cret", "--model", "a"].map(std::ffi::OsString::from);
        let kept = without_api_key(args.into_iter());
        assert_eq!(
            kept,
            ["--port", "1", "--model", "a"].map(std::ffi::OsString::from)
        );
    }

    #[test]
    fn listen_fds_rejects_duplicates_and_unknown_names() {
        let (main, named) = parse_listen("3,admin=7,h2=8,wt=9", Some(14)).expect("valide");
        assert_eq!(main, 3);
        assert_eq!(
            named,
            vec![
                ("admin", 7, libc::SOCK_STREAM),
                ("h2", 8, libc::SOCK_STREAM),
                ("wt", 9, libc::SOCK_DGRAM),
            ]
        );
        for bad in [
            "3,admin=3",
            "3,admin=7,admin=8",
            "3,admin=7,h2=7",
            "3,h2=3",
            "3,h2=8,wt=8",
            "3,h2=8,h2=9",
            "3,ws=8",
            "3,h2=14",
            "14",
            "3,h2",
            "2",
            "",
        ] {
            assert!(parse_listen(bad, Some(14)).is_none(), "{bad}");
        }
    }
}
