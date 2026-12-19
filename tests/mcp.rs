//! Exercise the real stdio binary with a disposable configuration and fake Unix peer.
#![cfg(all(target_os = "macos", feature = "mcp"))]

#[path = "../src/serve/admin_peer.rs"]
mod admin_peer;
#[path = "../src/serve/admin_protocol.rs"]
mod admin_protocol;
#[path = "../src/bin/saragossa-menu/client.rs"]
mod client;
#[path = "../src/bin/saragossa-menu/config.rs"]
mod config;
#[path = "../src/bin/saragossa-menu/supervisor.rs"]
pub mod supervisor;
use saragossa::runtime_flags as exact;
use serde_json::{json, Value};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use supervisor::{Action, Supervisor};

const INIT: &str = r#"{"jsonrpc":"2.0","id":"init","method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#;
const READY: &str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
const PING: &str = r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#;
const LIST: &str = r#"{"jsonrpc":"2.0","id":7,"method":"tools/list"}"#;

fn run(dir: &Path, input: &str) -> io::Result<Vec<Value>> {
    run_with_env(dir, input, &[])
}

fn run_with_env(dir: &Path, input: &str, env: &[(&str, &str)]) -> io::Result<Vec<Value>> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_saragossa"))
        .env_clear()
        .envs(env.iter().copied())
        .current_dir(dir)
        .args(["mcp", "--socket"])
        .arg(dir.join("admin.sock"))
        .arg("--config")
        .arg(dir.join("menu.toml"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .expect("invariant: piped stdin")
        .write_all(input.as_bytes())?;
    let output = child.wait_with_output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("invariant: JSON UTF-8")
        .lines()
        .map(|s| serde_json::from_str(s).map_err(Into::into))
        .collect()
}

fn calls(dir: &Path, tools: &[(&str, Value)]) -> io::Result<Vec<Value>> {
    let mut input = format!("{INIT}\n{READY}\n");
    for (id, (name, args)) in tools.iter().enumerate() {
        let request = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}});
        input.push_str(&format!("{request}\n"));
    }
    let mut replies = run(dir, &input)?;
    assert_eq!(replies.len(), tools.len() + 1, "{replies:?}");
    replies.remove(0);
    for (id, reply) in replies.iter().enumerate() {
        assert_eq!(reply["id"], id);
        assert_eq!(reply["result"]["content"][0]["type"], "text", "{reply}");
    }
    Ok(replies)
}

fn success(reply: &Value) -> Value {
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    serde_json::from_str(
        reply["result"]["content"][0]["text"]
            .as_str()
            .expect("invariant: text"),
    )
    .expect("invariant: JSON tool output")
}

fn refused(reply: &Value) {
    assert_eq!(reply["result"]["isError"], true, "{reply}");
}

#[test]
fn negotiate_supported_versions_and_recover_from_invalid_initialize() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    for (requested, expected) in [
        ("2025-06-18", "2025-06-18"),
        ("2025-11-25", "2025-11-25"),
        ("2025-03-26", "2025-11-25"),
    ] {
        let init = INIT.replace("2025-11-25", requested);
        let invalid = init.replace(r#""capabilities":{}"#, r#""capabilities":[]"#);
        let unknown = r#"{"jsonrpc":"2.0","id":27,"method":"unknown"}"#;
        let r = run(
            dir.path(),
            &format!("{invalid}\n{init}\n{init}\n{READY}\n{unknown}\n"),
        )?;
        assert_eq!(r.len(), 4);
        assert_eq!(r[0]["error"]["code"], -32602);
        assert_eq!(r[1]["result"]["protocolVersion"], expected);
        assert_eq!(r[2]["error"]["code"], -32600);
        assert_eq!(r[3]["error"]["code"], -32601);
        assert_eq!(r[3]["id"], 27);
    }
    Ok(())
}

#[test]
fn invalid_requests_echo_only_usable_ids_and_ignore_client_responses() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let frames = r#"{"jsonrpc":"2.0","id":1,"result":{}}
{"jsonrpc":"2.0","id":2,"error":{"code":-32601,"message":"unknown"}}
{"jsonrpc":"1.0","id":"old","method":"ping"}
{"jsonrpc":"2.0","id":42,"method":false}
{"jsonrpc":"2.0","id":3,"method":"ping","result":{}}
{"jsonrpc":"2.0","id":null,"method":"ping"}
{"jsonrpc":"2.0","id":false,"method":"ping"}
{"jsonrpc":"2.0","id":1.5,"method":"ping"}"#;
    let replies = run(dir.path(), &format!("\n \t\r\n{frames}\n{PING}\n"))?;
    assert_eq!(replies.len(), 7, "{replies:?}");
    for (reply, id) in replies.iter().zip([
        json!("old"),
        json!(42),
        json!(3),
        Value::Null,
        Value::Null,
        Value::Null,
    ]) {
        assert_eq!(reply["error"]["code"], -32600, "{reply}");
        assert_eq!(reply.get("id"), Some(&id));
    }
    assert_eq!(replies[6], json!({"jsonrpc":"2.0","id":9,"result":{}}));
    Ok(())
}

#[test]
fn line_limit_excludes_the_newline_and_drains_only_the_oversized_frame() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let exact = format!("{PING}{}", " ".repeat(65_536 - PING.len()));
    assert_eq!(exact.len(), 65_536);
    let replies = run(dir.path(), &format!("{exact}\n{exact} \n{PING}\n"))?;
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[0], json!({"jsonrpc":"2.0","id":9,"result":{}}));
    assert_eq!(replies[1]["error"]["code"], -32600);
    assert_eq!(replies[2], replies[0]);
    Ok(())
}

#[test]
fn handshake_catalog_and_recovery_after_invalid_frames() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let oversized = " ".repeat(200_000);
    let unknown = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"shutdown"}}"#;
    let input = format!("{LIST}\n{INIT}\n{LIST}\n{READY}\n{LIST}\n{{bad\n{oversized}{PING}\n[]\n{unknown}\n{PING}\n");
    let r = run(dir.path(), &input)?;
    assert_eq!(r.len(), 9);
    assert_eq!(r[0]["error"]["code"], -32002);
    assert_eq!(r[1]["id"], "init");
    assert_eq!(r[1]["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(r[1]["result"]["capabilities"], json!({"tools":{}}));
    assert_eq!(r[2]["error"]["code"], -32002);
    let tools = r[3]["result"]["tools"]
        .as_array()
        .expect("invariant: tools");
    assert_eq!(tools.len(), 7);
    for name in [
        "status",
        "list_models",
        "metrics",
        "set_gpu_share",
        "set_models",
        "set_listen",
        "restart_with_profile",
    ] {
        let tool = tools
            .iter()
            .find(|t| t["name"] == name)
            .expect("invariant: registered");
        let read = matches!(name, "status" | "list_models" | "metrics");
        assert_eq!(tool["annotations"]["readOnlyHint"], read);
        assert_eq!(tool["annotations"]["destructiveHint"], !read);
        assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    }
    for (i, code) in [(4, -32700), (5, -32600), (6, -32600), (7, -32602)] {
        assert_eq!(r[i]["error"]["code"], code);
    }
    assert_eq!(r[8], json!({"jsonrpc":"2.0","id":9,"result":{}}));
    Ok(())
}

#[test]
fn each_tool_uses_the_authenticated_socket_and_rejects_bad_replies() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let listener = UnixListener::bind(dir.path().join("admin.sock"))?;
    listener.set_nonblocking(true)?;
    let server = std::thread::spawn(move || -> io::Result<()> {
        let pid = std::process::id();
        let status = json!({"pid":pid,"profile":"exact","active":false,"listen":"127.0.0.1:8888",
            "models":[{"name":"one","loaded":true,"memory_bytes":100,"kv_bytes":5,"tok_s":42.0,"active_requests":0}],
            "gpu_share":{"requested":10,"effective":10}});
        let metrics = "# TYPE saragossa_active_requests gauge\nsaragossa_active_requests 2\nsaragossa_ttft_seconds{model=\"a b\",quantile=\"0.95\"} 0.1\n";
        let routes = [
            ("GET /admin/status", "", status.to_string()),
            ("GET /admin/status", "", status.to_string()),
            ("GET /metrics", "", metrics.to_owned()),
            (
                "POST /admin/gpu_share",
                r#"{"value":10}"#,
                status.to_string(),
            ),
            (
                "POST /admin/menu",
                r#"{"restart_with_profile":{"profile":"fast"}}"#,
                json!({"action":"launched","pid":77}).to_string(),
            ),
            (
                "POST /admin/menu",
                r#"{"set_models":{"models":[{"id":"a","path":"/a"}]}}"#,
                json!({"action":"reload_requested","pid":pid}).to_string(),
            ),
            (
                "POST /admin/menu",
                r#"{"set_listen":{"listen":"/tmp/test.sock"}}"#,
                json!({"action":"launched","pid":78}).to_string(),
            ),
        ];
        for refuse in [false, true] {
            for (route, body, text) in &routes {
                let deadline = Instant::now() + Duration::from_secs(5);
                let mut socket = loop {
                    match listener.accept() {
                        Ok((socket, _)) => break socket,
                        Err(e)
                            if e.kind() == io::ErrorKind::WouldBlock
                                && Instant::now() < deadline =>
                        {
                            std::thread::sleep(Duration::from_millis(5))
                        }
                        Err(e) => return Err(e),
                    }
                };
                socket.set_nonblocking(false)?;
                socket.set_read_timeout(Some(Duration::from_secs(2)))?;
                let mut reader = BufReader::new(&socket);
                let mut head = String::new();
                while !head.ends_with("\r\n\r\n") {
                    assert_ne!(reader.read_line(&mut head)?, 0);
                }
                assert!(head.starts_with(&format!("{route} HTTP/1.1\r\n")), "{head}");
                assert!(head.contains(&format!("Content-Length: {}\r\n", body.len())));
                let mut bytes = vec![0; body.len()];
                reader.read_exact(&mut bytes)?;
                assert_eq!(bytes, body.as_bytes());
                let mut reply = text.clone();
                let mut code = "200 OK";
                let mut peer = pid;
                if refuse {
                    if route.ends_with("menu") {
                        code = "403 Forbidden";
                    } else {
                        peer = 0;
                        let mut wrong = status.clone();
                        wrong["pid"] = json!(0);
                        reply = wrong.to_string();
                    }
                }
                write!(socket,"HTTP/1.1 {code}\r\nX-Saragossa-Pid: {peer}\r\nContent-Length: {}\r\n\r\n{reply}",reply.len())?;
            }
        }
        Ok(())
    });
    let tools = [
        ("status", json!({})),
        ("list_models", json!({})),
        ("metrics", json!({})),
        ("set_gpu_share", json!({"value":10})),
        ("restart_with_profile", json!({"profile":"fast"})),
        ("set_models", json!({"models":[{"id":"a","path":"/a"}]})),
        ("set_listen", json!({"listen":"/tmp/test.sock"})),
    ];
    let r = calls(dir.path(), &[tools.as_slice(), tools.as_slice()].concat())?;
    server.join().expect("invariant: fake admin finished")?;
    assert_eq!(success(&r[0])["listen"], "127.0.0.1:8888");
    assert_eq!(success(&r[1])[0]["memory_bytes"], 100);
    assert_eq!(success(&r[2])["active_requests"], 2);
    assert_eq!(
        success(&r[2])[r#"ttft_seconds{model="a b",quantile="0.95"}"#],
        0.1
    );
    assert_eq!(success(&r[3])["gpu_share"]["requested"], 10);
    assert_eq!(success(&r[4])["pid"], 77);
    assert_eq!(success(&r[5])["action"], "reload_requested");
    assert_eq!(success(&r[6])["pid"], 78);
    r[7..].iter().for_each(refused);
    assert!(!dir.path().join("menu.toml").exists());
    Ok(())
}

#[test]
fn set_listen_only_saves_loopback_tcp_even_with_a_key() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("menu.toml");
    fs::write(&file, "[[models]]\nid='one'\npath='/one'\n")?;
    for (listen, allowed) in [
        ("127.0.0.1:8081", true),
        ("0.0.0.0:8081", false),
        (" 192.168.1.25:8081 ", false),
        ("[::]:8081", false),
        ("[::1]:8081", true),
        // IPv4-mapped addresses are not IPv6 loopback, even for 127.0.0.1.
        ("[::ffff:127.0.0.1]:8081", false),
        ("[::ffff:192.168.1.25]:8081", false),
    ] {
        let before = fs::read(&file)?;
        let request = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":"set_listen","arguments":{"listen":listen}}});
        let replies = run_with_env(
            dir.path(),
            &format!("{INIT}\n{READY}\n{request}\n"),
            &[("SARAGOSSA_API_KEY", "local-test")],
        )?;
        assert_eq!(replies.len(), 2);
        let reply = &replies[1];
        if allowed {
            assert_eq!(success(reply)["action"], "saved_for_next_start");
            assert_eq!(
                config::Document::open(&file)?.config.listen.as_deref(),
                Some(listen)
            );
        } else {
            refused(reply);
            assert!(reply["result"]["content"][0]["text"]
                .as_str()
                .is_some_and(|s| s.contains("loopback")));
            assert_eq!(fs::read(&file)?, before);
        }
    }
    Ok(())
}

#[test]
fn stopped_edits_are_atomic_restricted_and_never_launch() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("menu.toml");
    let path = dir.path();
    fs::write(&file, "# keep\nextends = 'exact'\n[serve]\nqueue = 7 # keep\n[[models]]\nid='old' # alias\npath='/old'\n")?;
    fs::write(path.join("config.json"), "{}")?;
    let next = path.join("next.sock");
    let model = json!({"id":"one","path":path});
    let valid = calls(
        path,
        &[
            (
                "set_models",
                json!({"models":[model,{"id":"two","path":path}]}),
            ),
            ("set_listen", json!({"listen":next})),
            ("set_models", json!({"models":[model]})),
        ],
    )?;
    for reply in &valid {
        assert_eq!(success(reply)["action"], "saved_for_next_start");
    }
    let saved = fs::read_to_string(&file)?;
    for part in [
        "# keep",
        "extends = 'exact'",
        "queue = 7 # keep",
        "# alias",
        "next.sock",
        "one",
    ] {
        assert!(saved.contains(part), "{saved}");
    }
    assert!(!saved.contains("two") && !next.exists());
    assert_eq!(fs::metadata(&file)?.permissions().mode() & 0o777, 0o600);
    let invalid = calls(
        path,
        &[
            ("set_models", json!({"models":[model,model]})),
            ("set_models", json!({"models":[]})),
            // The subprocess works in this directory, where config.json exists.
            (
                "set_models",
                json!({"models":[{"id":"relative","path":"."}]}),
            ),
            (
                "set_models",
                json!({"models":[{"id":"x","path":path,"extra":1}]}),
            ),
            (
                "set_models",
                json!({"models":[model,{"id":"bad","path":path.join("missing")}]}),
            ),
            ("set_listen", json!({"listen":"127.0.0.1:0"})),
            ("set_listen", json!({"listen":"127.0.0.1:9876"})),
            ("set_listen", json!({"listen":next,"extends":"fast"})),
            ("restart_with_profile", json!({"profile":"fast"})),
            ("restart_with_profile", json!({"profile":"custom"})),
            ("set_gpu_share", json!({"value":9})),
            ("set_gpu_share", json!({"value":101})),
            ("status", json!({"pid":42})),
            ("list_models", json!({})),
            ("metrics", json!({})),
        ],
    )?;
    invalid.iter().for_each(refused);
    let notification = json!({"jsonrpc":"2.0","method":"tools/call","params":{"name":"set_listen","arguments":{"listen":"/tmp/ignored.sock"}}});
    let replies = run(path, &format!("{INIT}\n{READY}\n{notification}\n{PING}\n"))?;
    assert_eq!(replies.len(), 2);
    assert_eq!(fs::read_to_string(file)?, saved);
    Ok(())
}

// Keep the real supervisor and child lifetime, without opening AppKit.
struct Owner(Arc<Mutex<Supervisor>>);

impl Drop for Owner {
    fn drop(&mut self) {
        if let Ok(mut menu) = self.0.lock() {
            menu.update(Action::Stop);
        }
    }
}

#[test]
fn live_menu_mcp() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let socket = root.join("admin.sock");
    let file = root.join("menu.toml");
    let wrapper = root.join("cpu");
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_saragossa"), root.join("cli"))?;
    fs::write(
        &wrapper,
        r#"#!/bin/sh
exec "${0%/*}/cli" "$@" --backend cpu
"#,
    )?;
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o700))?;
    fs::write(root.join("config.json"), "{}")?;
    fs::write(
        &file,
        format!(
            "extends='exact'\n[[models]]\nid='a'\npath='{}'\n",
            root.display()
        ),
    )?;
    let owner = Owner(Supervisor::new(wrapper, socket.clone(), file.clone()).shared());
    assert!(
        owner
            .0
            .lock()
            .expect("invariant: worker")
            .update(Action::Start)
            .owned
    );
    let status = |path: &Path, model: &str| {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok(Some(s)) = client::status(path) {
                if s.models.first().is_some_and(|m| m.name == model) {
                    return s;
                }
            }
            assert!(
                Instant::now() < until,
                "serve did not start or reload: {:?}",
                fs::read_to_string(file.with_extension("toml.log"))
            );
            std::thread::sleep(Duration::from_millis(30));
        }
    };
    let first = status(&socket, "a");
    let call = |name, args| -> io::Result<Value> { Ok(success(&calls(root, &[(name, args)])?[0])) };
    assert_eq!(
        call("set_gpu_share", json!({"value":35}))?["gpu_share"]["requested"],
        35
    );
    call("set_models", json!({"models":[{"id":"b","path":root}]}))?;
    assert_eq!(first.pid, status(&socket, "b").pid);
    let before = fs::read_to_string(&file)?;
    for reply in calls(
        root,
        &[
            ("set_models", json!({"models":[]})),
            ("set_listen", json!({"listen":"invalid"})),
        ],
    )? {
        refused(&reply);
    }
    assert_eq!(before, fs::read_to_string(&file)?);
    let restart = call("restart_with_profile", json!({"profile":"fast"}))?;
    let second = status(&socket, "b");
    assert_eq!(second.profile, "fast");
    assert_eq!(restart["pid"], second.pid);
    assert_ne!(first.pid, second.pid);
    assert_eq!(second.gpu_share.requested, 35);
    let next = root.join("next.sock");
    call("set_listen", json!({"listen":next}))?;
    assert_ne!(second.pid, status(&next, "b").pid);
    Ok(())
}
