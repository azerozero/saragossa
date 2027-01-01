use super::*;

use std::io::Read;
use std::net::TcpListener;
use std::os::unix::net::UnixListener;

fn reply(
    listener: &UnixListener,
    route: &str,
    expected: &str,
    active: bool,
    listen: &str,
) -> io::Result<()> {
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
        "pid":std::process::id(),"profile":"exact","active":active,"loaded_model":"chat",
        "gpu_share":{"requested":25,"effective":20},
        "last_generation":{"model":"chat","tok_s":42.5,"badge":"MTP"},
        "listen":listen,
        "models":[
            {"name":"chat","loaded":true,"tok_s":42.5,"badge":"MTP","memory_bytes":3145728,"kv_bytes":1048576,"active_requests":2},
            {"name":"other","loaded":false,"memory_bytes":0,"kv_bytes":0,"active_requests":0}
        ]
    })
    .to_string();
    write!(
        socket,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{json}",
        json.len()
    )
}

#[test]
fn external_server_accepts_shares_but_never_grants_process_control() -> io::Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("menu.sock");
    let mut menu = Supervisor::new(
        std::env::current_exe()?,
        path.clone(),
        directory.path().join("menu.toml"),
    );
    let stopped = menu.update(Action::Refresh);
    assert!(stopped.can_start && stopped.status.is_none());
    assert!(menu.update(Action::Stop).message.is_some());
    let controls = [
        Action::Start,
        Action::Stop,
        Action::Restart,
        Action::Profile("fast"),
    ];
    let listener = UnixListener::bind(&path)?;
    let server = std::thread::spawn(move || -> io::Result<()> {
        let probes = std::iter::repeat_n(("GET /admin/status", ""), 3 + controls.len());
        let requests = probes.chain([
            ("POST /admin/gpu_share", r#"{"value":25}"#),
            ("GET /admin/status", ""),
        ]);
        for (index, (route, expected)) in requests.enumerate() {
            reply(&listener, route, expected, index != 0, "127.0.0.1:8081")?;
        }
        Ok(())
    });
    let idle = menu.update(Action::Refresh);
    assert_eq!(idle.title(), "Saragossa · Idle");
    assert_eq!(idle.listen, "127.0.0.1:8081");
    assert!(idle.enabled(Action::Monitoring) && idle.enabled(Action::CopyListen));
    assert!(!idle.enabled(Action::EditListen) && !idle.enabled(Action::EditModel(Some(0))));
    let rows = idle.model_rows();
    assert_eq!(rows.len(), 2);
    assert!(rows[0].1 && !rows[1].1);
    assert!(rows[0].0.contains("42.5 tok/s · MTP") && rows[0].0.contains("2 active"));
    assert_eq!(idle.interval(false), IDLE_POLL_SECONDS);
    // The status fetched during a failed action must leave the new error visible.
    let failed = menu.update(Action::Profile("invalid"));
    assert!(failed.status.is_some());
    assert_eq!(failed.message.as_deref(), Some("unknown profile"));
    let view = menu.update(Action::Refresh);
    assert_eq!(view.message, failed.message);
    assert!(!view.owned && view.enabled(Action::Share(25)));
    assert_eq!(view.title(), "Saragossa · Error");
    let snapshot = view
        .status
        .as_ref()
        .expect("invariant: fake server is listening");
    assert_eq!(snapshot.loaded_model.as_deref(), Some("chat"));
    assert_eq!(snapshot.gpu_share.effective, 20);
    for action in controls {
        assert!(!view.enabled(action));
        let error = menu.apply(action).expect_err("no child handle");
        assert!(error.to_string().contains("outside this menu"));
    }
    let changed = menu.update(Action::Share(25));
    assert!(changed.message.is_none());
    assert_eq!(changed.title(), "Saragossa · Active");
    assert_eq!(menu.share, Some(25));
    assert!(menu.profile.is_none() && menu.child.is_none());
    server.join().expect("invariant: fake server finished")?;
    Ok(())
}

const VALID: &str = "[[models]]\nid = 'chat'\npath = '/no weights'\n";

fn supervisor(dir: &tempfile::TempDir) -> io::Result<Supervisor> {
    Ok(Supervisor::new(
        std::env::current_exe()?,
        dir.path().join("socket"),
        dir.path().join("menu.toml"),
    ))
}

fn waiting_child() -> io::Result<Child> {
    // The pipe stays open until the test stops the child or drops its handle.
    Command::new("/bin/cat").stdin(Stdio::piped()).spawn()
}

#[test]
fn stopped_error_survives_menu_open_until_a_new_action() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    for action in [Action::Stop, Action::Restart, Action::Share(25)] {
        let view = menu.update(action);
        assert_eq!(view.message.as_deref(), Some("serve is not running"));
        assert_eq!(view.title(), "Saragossa · Error");
    }
    let view = menu.update(Action::Refresh);
    assert_eq!(view.message.as_deref(), Some("serve is not running"));
    assert!(view.enabled(Action::Profile("fast")));
    assert!(!view.enabled(Action::Share(25)));
    assert_eq!(view.title(), "Saragossa · Error");
    let view = menu.update(Action::Profile("fast"));
    assert!(view.message.is_none());
    assert_eq!(view.title(), "Saragossa · Stopped");
    assert_eq!(view.selected_profile, Some("fast"));
    assert!(view.can_start && menu.child.is_none());
    fs::write(&menu.config, VALID)?;
    let (command, _) = menu.command(menu.profile)?;
    assert_eq!(
        command.get_args().nth(3),
        Some(std::ffi::OsStr::new("fast"))
    );
    Ok(())
}

#[test]
fn unexpected_exit_takes_priority_over_a_failed_action() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    for action in [Action::Refresh, Action::Share(25)] {
        let mut child = Command::new("/bin/sh").args(["-c", "exit 42"]).spawn()?;
        assert_eq!(child.wait()?.code(), Some(42));
        menu.child = Some(child);
        let view = menu.update(action);
        assert!(view.can_start && !view.owned && menu.child.is_none());
        let message = view.message.expect("invariant: unexpected exit");
        assert!(
            message.contains("Serve exited (exit status: 42)"),
            "{message}"
        );
        assert!(message.contains("menu.toml.log"));
        assert_eq!(menu.update(Action::Refresh).message, Some(message));
    }
    Ok(())
}

fn child_with_term_trap(handler: &str) -> io::Result<Child> {
    // Signal readiness only once the trap is installed. A shell builtin keeps
    // the child waiting on our pipe without leaving a subprocess behind.
    let mut child = Command::new("/bin/sh")
        .args([
            "-c",
            r#"trap "$1" TERM; printf x; read -r line"#,
            "serve",
            handler,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut ready = [0];
    child
        .stdout
        .take()
        .expect("invariant: piped stdout")
        .read_exact(&mut ready)?;
    assert_eq!(ready, [b'x']);
    Ok(child)
}

fn wait_for_forced_exit(child: &mut Child, timeout: Duration) -> io::Result<Option<ExitStatus>> {
    if timeout == STOP_TIMEOUT {
        let exit = Supervisor::wait_for_exit(child, STOP_POLL)?;
        assert!(exit.is_none(), "expected the child to ignore SIGTERM");
        return Ok(None);
    }
    assert_eq!(timeout, KILL_TIMEOUT);
    let exit = Supervisor::wait_for_exit(child, timeout)?;
    assert_eq!(exit.and_then(|status| status.signal()), Some(libc::SIGKILL));
    Ok(exit)
}

#[test]
fn timeout_forces_exit_and_still_launches_the_replacement() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    menu.binary = "/usr/bin/true".into();
    menu.wait_for_exit = wait_for_forced_exit;
    for action in [Action::Restart, Action::Profile("fast")] {
        menu.child = Some(child_with_term_trap("")?);
        menu.apply(action)?;
        let mut replacement = menu.child.take().expect("invariant: replacement launched");
        assert!(replacement.wait()?.success());
    }
    assert_eq!(menu.profile, Some("fast"));
    Ok(())
}

#[test]
fn stop_timeout_returns_a_stopped_view_after_sigkill() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    menu.wait_for_exit = wait_for_forced_exit;
    menu.child = Some(child_with_term_trap("")?);
    let view = menu.update(Action::Stop);
    assert_eq!(view.title(), "Saragossa · Stopped");
    assert!(view.can_start && !view.owned && menu.child.is_none());
    assert!(view.message.is_none());
    Ok(())
}

#[test]
fn unconfirmed_sigkill_keeps_the_child_and_blocks_replacement() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    menu.binary = "/usr/bin/true".into();
    menu.child = Some(child_with_term_trap("")?);
    let pid = menu.child.as_ref().map(Child::id);
    // Deliver both signals, but simulate the kernel withholding the exit status.
    menu.wait_for_exit = |_, _| Ok(None);
    let error = menu.apply(Action::Restart).expect_err("unconfirmed exit");
    assert_eq!(error.to_string(), "serve did not exit after SIGKILL");
    assert_eq!(menu.child.as_ref().map(Child::id), pid);
    let mut child = menu
        .child
        .take()
        .expect("invariant: original child retained");
    assert_eq!(child.wait()?.signal(), Some(libc::SIGKILL));
    Ok(())
}

#[test]
fn stop_reports_a_signal_the_supervisor_did_not_send() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    menu.child = Some(child_with_term_trap("kill -KILL $$")?);
    menu.wait_for_exit = |child, timeout| {
        // TERM can arrive as sh enters `read`, leaving the trap pending until
        // the builtin returns. Now that stop sent TERM, give `read` EOF.
        drop(child.stdin.take());
        let exit = Supervisor::wait_for_exit(child, timeout)?;
        assert_eq!(timeout, STOP_TIMEOUT, "stop escalated to SIGKILL");
        Ok(exit)
    };
    let view = menu.update(Action::Stop);
    assert!(view.can_start && !view.owned && menu.child.is_none());
    let error = view.message.expect("invariant: unexpected SIGKILL");
    assert!(error.contains("signal: 9"), "{error}");
    assert_eq!(menu.update(Action::Refresh).message, Some(error));
    Ok(())
}

#[test]
fn command_validates_configuration_and_preserves_arguments() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    assert!(menu.command(None).is_err());
    for text in [
        "models = []".to_owned(),
        format!("extends = 'other'\n{VALID}"),
        format!("listen = 'invalid'\n{VALID}"),
        VALID.replace("chat", " "),
        VALID.replace("chat", "a=b"),
        VALID.replace("/no weights", ""),
        VALID.replace("/no weights", "relative/model"),
    ] {
        fs::write(&menu.config, &text)?;
        assert!(menu.command(None).is_err(), "{text}");
    }
    assert!(!menu.log_path().exists());
    fs::write(&menu.config, format!("extends = 'low-mem'\n{VALID}"))?;
    assert!(menu.command(Some("invalid")).is_err());
    let (command, _) = menu.command(None)?;
    assert_eq!(
        command.get_args().nth(3),
        Some(std::ffi::OsStr::new("low-mem"))
    );
    assert!(!command.get_args().any(|arg| arg == "--gpu-share"));
    assert!(command.get_args().any(|arg| arg == "--models-file"));
    assert!(!command.get_args().any(|arg| arg == "--model"));
    let (command, _) = menu.command(Some("throughput"))?;
    assert_eq!(
        command.get_args().take(5).collect::<Vec<_>>(),
        ["serve", "--admin", "--profile", "throughput", "--socket"]
    );
    assert_eq!(
        command.get_args().last(),
        Some(menu.config.canonicalize()?.as_os_str())
    );
    for (remembered, expected) in [(0, "10"), (75, "75"), (255, "100")] {
        menu.share = Some(remembered);
        let (launch, _) = menu.command(None)?;
        let mut args = launch.get_args();
        assert!(args.any(|arg| arg == "--gpu-share"));
        assert_eq!(args.next(), Some(std::ffi::OsStr::new(expected)));
    }
    menu.binary = dir.path().join("missing");
    assert!(menu.command(None).is_err());
    Ok(())
}

#[test]
fn start_follows_a_config_symlink_but_the_editor_refuses_to_replace_it() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    let original = dir.path().join("original.toml");
    fs::write(&original, VALID)?;
    std::os::unix::fs::symlink(&original, &menu.config)?;
    menu.binary = dir.path().join("fake-serve");
    fs::write(
        &menu.binary,
        "#!/bin/sh\nfor arg do last=$arg; done\ncat \"$last\" >&2\n",
    )?;
    fs::set_permissions(&menu.binary, fs::Permissions::from_mode(0o700))?;
    menu.apply(Action::Start)?;
    let mut child = menu.child.take().expect("invariant: fake serve started");
    assert!(child.wait()?.success());
    assert_eq!(fs::read_to_string(menu.log_path())?, VALID);
    let view = menu.edit(Change {
        document: Document::open(&menu.config)?,
        edit: Edit::Listen("/tmp/other.sock".into()),
        pid: None,
    });
    assert!(view
        .message
        .is_some_and(|s| s.contains("symbolic or hard links")));
    assert!(menu.config.is_symlink());
    assert_eq!(fs::read_to_string(original)?, VALID);
    Ok(())
}

#[test]
fn launch_rotates_one_private_log_only_at_the_limit() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    let path = menu.log_path();
    let backup = dir.path().join("menu.toml.log.1");
    let mut log = menu.log()?;
    log.set_len(LOG_LIMIT - 1)?;
    menu.command(None)?;
    assert_eq!(fs::metadata(&path)?.len(), LOG_LIMIT - 1);
    assert!(!backup.exists());
    log.write_all(b"!")?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644))?;
    menu.command(None)?;
    assert_eq!(fs::metadata(&path)?.len(), 0);
    assert_eq!(fs::metadata(&path)?.mode() & 0o777, PRIVATE_MODE);
    assert_eq!(fs::metadata(&backup)?.mode() & 0o777, PRIVATE_MODE);
    // Restart prepares the replacement before stopping the old writer.
    log.write_all(b"crash trace")?;
    assert!(fs::read(&backup)?.ends_with(b"!crash trace"));
    let mut next = menu.log()?;
    next.set_len(LOG_LIMIT)?;
    next.write_all(b"second trace")?;
    menu.command(None)?;
    assert!(fs::read(&backup)?.ends_with(b"second trace"));
    assert_eq!(fs::metadata(&path)?.len(), 0);
    Ok(())
}

#[test]
fn restart_reports_the_rotated_log_for_a_crashed_child() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    menu.binary = "/usr/bin/true".into();
    fs::write(&menu.config, VALID)?;
    let log = menu.log()?;
    log.set_len(LOG_LIMIT)?;
    let mut child = Command::new("/bin/sh")
        .args(["-c", "echo 'crash trace' >&2; exit 42"])
        .stderr(log)
        .spawn()?;
    assert_eq!(child.wait()?.code(), Some(42));
    menu.child = Some(child);
    let view = menu.update(Action::Restart);
    let backup = dir.path().join("menu.toml.log.1");
    let message = view.message.expect("invariant: unexpected exit");
    assert!(
        message.ends_with(&format!("see {}", backup.display())),
        "{message}"
    );
    assert!(fs::read(backup)?.ends_with(b"crash trace\n"));
    assert!(view.can_start && menu.child.is_none());
    Ok(())
}

#[test]
fn replacement_crash_reports_the_current_log_after_rotation() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    menu.binary = dir.path().join("fake-serve");
    fs::write(&menu.binary, "#!/bin/sh\necho replacement >&2\nexit 42\n")?;
    fs::set_permissions(&menu.binary, fs::Permissions::from_mode(0o700))?;
    menu.log()?.set_len(LOG_LIMIT)?;
    menu.child = Some(waiting_child()?);
    menu.apply(Action::Restart)?;
    assert_eq!(fs::metadata(menu.rotated_log_path())?.len(), LOG_LIMIT);
    let child = menu
        .child
        .as_mut()
        .expect("invariant: replacement launched");
    assert_eq!(child.wait()?.code(), Some(42));
    let view = menu.update(Action::Refresh);
    let error = view.message.expect("invariant: replacement exited");
    assert!(error.ends_with(&format!("see {}", menu.log_path().display())));
    assert_eq!(fs::read_to_string(menu.log_path())?, "replacement\n");
    Ok(())
}

#[test]
fn restart_and_profile_pass_the_share_and_append_private_stderr() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    menu.binary = dir.path().join("fake-serve");
    fs::write(&menu.binary, "#!/bin/sh\necho \"$@\" >&2\n")?;
    fs::set_permissions(&menu.binary, fs::Permissions::from_mode(0o700))?;
    menu.share = Some(75);
    let log = menu.log_path();
    assert_eq!(log, dir.path().join("menu.toml.log"));
    for (action, preset) in [
        (Action::Restart, "exact"),
        (Action::Profile("fast"), "fast"),
    ] {
        menu.child = Some(waiting_child()?);
        menu.apply(action)?;
        let mut child = menu.child.take().expect("invariant: fake serve started");
        assert!(child.wait()?.success());
        assert_eq!(fs::metadata(&log)?.mode() & 0o777, 0o600);
        let output = fs::read_to_string(&log)?;
        let line = output.lines().last().expect("invariant: stderr captured");
        assert!(line.contains(&format!("--profile {preset} ")), "{line}");
        assert!(line.contains("--gpu-share 75 "), "{line}");
        fs::set_permissions(&log, fs::Permissions::from_mode(0o644))?;
    }
    assert_eq!(fs::read_to_string(&log)?.lines().count(), 2);
    Ok(())
}

#[test]
fn log_does_not_follow_links() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    std::os::unix::fs::symlink(&menu.config, menu.log_path())?;
    assert!(menu.command(None).is_err());
    assert_eq!(fs::read_to_string(&menu.config)?, VALID);
    Ok(())
}

const SOCKET: &str = "SARAGOSSA_MENU_TEST_SOCKET";

#[test]
#[expect(unsafe_code, reason = "trap SIGHUP in the isolated fake server")]
fn live_child_keeps_restart_error_across_refreshes() -> io::Result<()> {
    if let Some(path) = std::env::var_os(SOCKET) {
        use std::sync::atomic::{AtomicBool, Ordering};
        static RELOADED: AtomicBool = AtomicBool::new(false);
        extern "C" fn on_hup(_: libc::c_int) {
            RELOADED.store(true, Ordering::Relaxed);
        }
        // SAFETY: this test child owns the handler for its lifetime. Only a
        // lock-free atomic store runs in the signal context.
        unsafe {
            libc::signal(
                libc::SIGHUP,
                on_hup as extern "C" fn(libc::c_int) as libc::sighandler_t,
            );
        }
        let receipt = PathBuf::from(&path).with_extension("hup");
        // The socket peer must have the child's PID. Exit on EOF if the parent test fails.
        let listener = UnixListener::bind(path)?;
        let tcp = TcpListener::bind("127.0.0.1:0")?;
        let listen = tcp.local_addr()?.to_string();
        std::thread::spawn(move || -> io::Result<()> {
            loop {
                reply(&listener, "GET /admin/status", "", false, &listen)?;
                if RELOADED.swap(false, Ordering::Relaxed) {
                    fs::write(&receipt, b"reloaded")?;
                }
            }
        });
        io::copy(&mut io::stdin(), &mut io::sink())?;
        return Ok(());
    }

    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, "[[models]]\nid = \n")?;
    let pid = start_fake_server(&mut menu)?;
    let failed = menu.update(Action::Restart);
    let error = failed.message.expect("invariant: malformed TOML");
    assert!(error.contains("line 2, column 6"), "{error}");
    for _ in 0..2 {
        let view = menu.update(Action::Refresh);
        assert!(view.owned);
        assert_eq!(view.status.as_ref().map(|s| s.pid), Some(pid));
        assert_eq!(view.message.as_deref(), Some(error.as_str()));
        assert_eq!(view.title(), "Saragossa · Error");
    }
    // Simulate one poll without a listener, then restore the same endpoint.
    let socket = std::mem::replace(&mut menu.socket, dir.path().join("missing"));
    let unavailable = menu.update(Action::Refresh);
    assert!(unavailable.status.is_none());
    assert_eq!(unavailable.message, Some(error));
    menu.socket = socket;
    let recovered = menu.update(Action::Refresh);
    assert!(recovered.owned && recovered.message.is_none());
    assert_eq!(recovered.title(), "Saragossa · Idle");
    let stopped = menu.update(Action::Stop);
    assert!(stopped.can_start && stopped.message.is_none());
    Ok(())
}

fn start_fake_server(menu: &mut Supervisor) -> io::Result<u32> {
    let child = Command::new(&menu.binary)
        .args([
            "--exact",
            "supervisor::tests::live_child_keeps_restart_error_across_refreshes",
        ])
        .env(SOCKET, &menu.socket)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let pid = child.id();
    menu.child = Some(child);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let view = menu.update(Action::Refresh);
        if view.status.is_some() {
            assert!(view.owned);
            assert_eq!(view.title(), "Saragossa · Idle");
            break;
        }
        assert!(
            view.owned && Instant::now() < deadline,
            "{:?}",
            view.message
        );
        std::thread::sleep(STOP_POLL);
    }
    Ok(pid)
}

#[test]
fn registry_edits_signal_the_owned_child_and_listen_edits_replace_it() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    let pid = start_fake_server(&mut menu)?;
    fs::write(dir.path().join("config.json"), "{}")?;
    let model = crate::config::Model {
        id: "another".into(),
        path: dir.path().display().to_string(),
    };
    menu.save(&Change {
        document: Document::open(&menu.config)?,
        edit: Edit::Model(None, model),
        pid: Some(pid),
    })?;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !menu.socket.with_extension("hup").exists() {
        let view = menu.update(Action::Refresh);
        assert_eq!(view.status.as_ref().map(|s| s.pid), Some(pid));
        assert!(Instant::now() < deadline, "missing SIGHUP");
        std::thread::sleep(STOP_POLL);
    }
    let next = dir.path().join("other.sock");
    menu.binary = "/usr/bin/true".into();
    menu.save(&Change {
        document: Document::open(&menu.config)?,
        edit: Edit::Listen(next.display().to_string()),
        pid: Some(pid),
    })?;
    assert_eq!(menu.socket, next);
    let mut replacement = menu.child.take().expect("invariant: replacement launched");
    assert_ne!(replacement.id(), pid);
    assert!(replacement.wait()?.success());
    Ok(())
}

#[test]
fn malformed_restart_preserves_child_until_explicit_stop() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    let invalid = "[[models]]\nid = \n";
    fs::write(&menu.config, invalid)?;
    let diagnostic = toml::from_str::<toml::Table>(invalid).expect_err("missing value");
    menu.child = Some(waiting_child()?);
    assert_eq!(menu.update(Action::Refresh).title(), "Saragossa · Starting");
    let view = menu.update(Action::Restart);
    let error = view.message.expect("invariant: malformed TOML");
    assert!(
        error.contains("line 2, column 6") && error.contains(diagnostic.message()),
        "{error}"
    );
    let view = menu.update(Action::Refresh);
    assert!(view.owned && !view.can_start);
    assert_eq!(view.message.as_deref(), Some(error.as_str()));
    assert_eq!(view.interval(false), 2.0);
    let view = menu.update(Action::Stop);
    assert!(view.can_start && !view.owned && view.message.is_none());
    assert_eq!(view.interval(false), 20.0);
    assert_eq!(view.interval(true), 2.0);
    Ok(())
}

#[test]
fn edits_while_stopped_choose_the_next_socket_and_never_start_serve() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    let socket = dir.path().join("new.sock");
    fs::write(dir.path().join("config.json"), "{}")?;
    let model = crate::config::Model {
        id: "demo".into(),
        path: dir.path().display().to_string(),
    };
    let change = Change {
        document: Document::open(&menu.config)?,
        edit: Edit::Model(None, model),
        pid: None,
    };
    let view = menu.edit(change);
    assert!(view.can_start && view.message.is_none());
    assert_eq!(view.model_rows(), vec![("demo · Unloaded".into(), false)]);
    let change = Change {
        document: Document::open(&menu.config)?,
        edit: Edit::Listen(socket.display().to_string()),
        pid: None,
    };
    let view = menu.edit(change);
    assert!(view.can_start && !view.owned);
    assert_eq!(view.listen, socket.display().to_string());
    let (command, path) = menu.command(None)?;
    assert_eq!(path, socket);
    assert!(command.get_args().any(|s| s == socket.as_os_str()));
    let change = Change {
        document: Document::open(&menu.config)?,
        edit: Edit::Listen("/tmp/not-applied.sock".into()),
        pid: Some(1),
    };
    assert!(menu.save(&change).is_err());
    assert_eq!(menu.socket, socket);
    Ok(())
}

#[test]
fn first_listen_edit_explains_the_missing_model_without_creating_a_file() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    let change = menu
        .update(Action::Refresh)
        .begin_edit(Action::EditListen)
        .expect("invariant: new document");
    let view = menu.edit(change);
    assert_eq!(view.message.as_deref(), Some("Add a model first"));
    assert!(view.can_start && view.retry.is_none());
    assert!(!menu.config.exists());
    Ok(())
}

#[test]
fn validation_returns_the_unsaved_input_with_its_original_revision() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    let mut change = menu
        .update(Action::Refresh)
        .begin_edit(Action::EditModel(Some(0)))
        .expect("invariant: first model");
    let path = dir.path().display().to_string();
    change.edit = Edit::Model(
        Some(0),
        crate::config::Model {
            id: " my model ".into(),
            path: path.clone(),
        },
    );
    let view = menu.edit(change);
    assert!(view.message.is_some_and(|s| s.contains("config.json")));
    let retry = view.retry.expect("invariant: retry with original draft");
    assert!(
        matches!(&retry.edit, Edit::Model(Some(0), m) if m.id == " my model " && m.path == path)
    );
    assert_eq!(fs::read_to_string(&menu.config)?, VALID);
    fs::write(dir.path().join("config.json"), "{}")?;
    let newer = format!("# newer\n{VALID}");
    fs::write(&menu.config, &newer)?;
    let view = menu.edit(retry);
    assert!(view
        .message
        .is_some_and(|s| s.contains("Configuration changed")));
    assert!(view.retry.is_none());
    assert_eq!(fs::read_to_string(&menu.config)?, newer);
    Ok(())
}

#[test]
fn tcp_edits_check_credentials_and_bind_before_replacing_a_live_child() -> io::Result<()> {
    // Isolate each environment from other tests and from the developer's key.
    const CASE: &str = "SARAGOSSA_MENU_TEST_TCP_EDIT";
    let Ok(case) = std::env::var(CASE) else {
        for case in [
            "missing-key",
            "busy-port",
            "same-address",
            "free-port",
            "lan",
        ] {
            let mut test = Command::new(std::env::current_exe()?);
            test.args([
                "--exact",
                "supervisor::tests::tcp_edits_check_credentials_and_bind_before_replacing_a_live_child",
            ])
            .env(CASE, case)
            .env_remove("SARAGOSSA_API_KEY");
            if case != "missing-key" {
                test.env("SARAGOSSA_API_KEY", "local-test");
            }
            let output = test.output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{case}: {stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    if case == "lan" {
        let address = "192.168.1.25:8081";
        menu.save(&Change {
            document: Document::open(&menu.config)?,
            edit: Edit::Listen(address.into()),
            pid: None,
        })?;
        assert_eq!(
            Document::open(&menu.config)?.config.listen.as_deref(),
            Some(address)
        );
        return Ok(());
    }
    let pid = start_fake_server(&mut menu)?;
    if matches!(case.as_str(), "same-address" | "free-port") {
        return check_tcp_restart(&mut menu, pid, case == "same-address");
    }
    let occupied = TcpListener::bind("127.0.0.1:0")?;
    let address = occupied.local_addr()?.to_string();
    let view = menu.edit(Change {
        document: Document::open(&menu.config)?,
        edit: Edit::Listen(address.clone()),
        pid: Some(pid),
    });
    let error = view.message.expect("invariant: edit refused");
    if case == "missing-key" {
        assert!(error.contains("SARAGOSSA_API_KEY"), "{error}");
    } else {
        assert!(
            error.contains(&format!("Cannot listen on {address}")),
            "{error}"
        );
    }
    assert!(matches!(view.retry.map(|c| c.edit), Some(Edit::Listen(s)) if s == address));
    assert_eq!(fs::read_to_string(&menu.config)?, VALID);
    assert!(view.owned);
    assert_eq!(view.status.map(|s| s.pid), Some(pid));
    menu.stop()
}

fn check_tcp_restart(menu: &mut Supervisor, pid: u32, same_address: bool) -> io::Result<()> {
    let live = client::status(&menu.socket)?
        .expect("invariant: fake server is listening")
        .listen;
    // A probe of the child's own address would fail while it is running.
    assert_eq!(
        TcpListener::bind(&live).expect_err("live port").kind(),
        io::ErrorKind::AddrInUse
    );
    menu.binary = menu.config.with_file_name("fake-serve");
    fs::write(&menu.binary, "#!/bin/sh\necho \"$@\" >&2\n")?;
    fs::set_permissions(&menu.binary, fs::Permissions::from_mode(0o700))?;
    let document = Document::open(&menu.config)?;
    let mut attempts = 0;
    let address = loop {
        let address = if same_address {
            live.clone()
        } else {
            TcpListener::bind("127.0.0.1:0")?.local_addr()?.to_string()
        };
        let result = menu.save(&Change {
            document: document.clone(),
            edit: Edit::Listen(address.clone()),
            pid: Some(pid),
        });
        // Another process may have claimed this ephemeral port before the probe.
        attempts += 1;
        if !same_address
            && attempts < 3
            && result
                .as_ref()
                .is_err_and(|e| e.to_string().starts_with("Cannot listen on"))
        {
            continue;
        }
        result?;
        break address;
    };
    let mut replacement = menu.child.take().expect("invariant: replacement launched");
    assert_ne!(replacement.id(), pid);
    assert!(replacement.wait()?.success());
    assert_eq!(
        Document::open(&menu.config)?.config.listen.as_ref(),
        Some(&address)
    );
    let port = address
        .parse::<SocketAddr>()
        .expect("invariant: TCP address")
        .port();
    let args = fs::read_to_string(menu.log_path())?;
    assert!(
        args.contains(&format!("--host 127.0.0.1 --port {port} ")),
        "{args}"
    );
    Ok(())
}
