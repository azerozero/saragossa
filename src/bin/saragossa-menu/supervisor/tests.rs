use super::*;

use std::io::Read;
use std::os::unix::net::UnixListener;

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
    let controls = [
        Action::Start,
        Action::Stop,
        Action::Restart,
        Action::Profile("fast"),
    ];
    let listener = UnixListener::bind(&path)?;
    let pid = std::process::id();
    let server = std::thread::spawn(move || -> io::Result<()> {
        let probes = std::iter::repeat_n(("GET /admin/status", ""), 1 + controls.len());
        for (route, expected) in probes.chain([("POST /admin/gpu_share", r#"{"value":25}"#)]) {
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
    let view = menu.update(Action::Refresh);
    assert!(!view.owned && view.enabled(Action::Share(25)));
    assert_eq!(view.title(), "Saragossa · Active");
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
    menu.apply(Action::Share(25))?;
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
fn stopped_profile_is_selected_without_launching_and_errors_clear() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut menu = supervisor(&dir)?;
    for action in [Action::Stop, Action::Restart, Action::Share(25)] {
        let view = menu.update(action);
        assert_eq!(view.message.as_deref(), Some("serve is not running"));
        assert_eq!(view.title(), "Saragossa · Error");
    }
    let view = menu.update(Action::Refresh);
    assert!(view.message.is_none() && view.enabled(Action::Profile("fast")));
    assert!(!view.enabled(Action::Share(25)));
    assert_eq!(view.title(), "Saragossa · Stopped");
    let view = menu.update(Action::Profile("fast"));
    assert_eq!(view.selected_profile, Some("fast"));
    assert!(view.can_start && menu.child.is_none());
    fs::write(&menu.config, VALID)?;
    let command = menu.command(menu.profile)?;
    assert_eq!(
        command.get_args().nth(3),
        Some(std::ffi::OsStr::new("fast"))
    );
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
        format!("unexpected = 1\n{VALID}"),
        VALID.replace("chat", " "),
        VALID.replace("chat", "a=b"),
        VALID.replace("/no weights", ""),
    ] {
        fs::write(&menu.config, &text)?;
        assert!(menu.command(None).is_err(), "{text}");
    }
    assert!(!menu.log_path().exists());
    fs::write(&menu.config, format!("extends = 'low-mem'\n{VALID}"))?;
    assert!(menu.command(Some("invalid")).is_err());
    let command = menu.command(None)?;
    assert_eq!(
        command.get_args().nth(3),
        Some(std::ffi::OsStr::new("low-mem"))
    );
    assert!(!command.get_args().any(|arg| arg == "--gpu-share"));
    let command = menu.command(Some("throughput"))?;
    assert_eq!(
        command.get_args().take(5).collect::<Vec<_>>(),
        ["serve", "--admin", "--profile", "throughput", "--socket"]
    );
    assert_eq!(
        command.get_args().last(),
        Some(std::ffi::OsStr::new("chat=/no weights"))
    );
    menu.binary = dir.path().join("missing");
    assert!(menu.command(None).is_err());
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
    let menu = supervisor(&dir)?;
    fs::write(&menu.config, VALID)?;
    std::os::unix::fs::symlink(&menu.config, menu.log_path())?;
    assert!(menu.command(None).is_err());
    assert_eq!(fs::read_to_string(&menu.config)?, VALID);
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
    let view = menu.update(Action::Restart);
    let error = view.message.expect("invariant: malformed TOML");
    assert!(
        error.contains("line 2, column 6") && error.contains(diagnostic.message()),
        "{error}"
    );
    let view = menu.update(Action::Refresh);
    assert!(view.owned && !view.can_start && view.message.is_none());
    assert_eq!(view.interval(false), 2.0);
    let view = menu.update(Action::Stop);
    assert!(view.can_start && !view.owned && view.message.is_none());
    assert_eq!(view.interval(false), 20.0);
    assert_eq!(view.interval(true), 2.0);
    Ok(())
}
