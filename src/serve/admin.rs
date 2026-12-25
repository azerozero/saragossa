//! Same-user control. Handle requests on the connection thread, even with a full queue.

use std::time::Instant;

use super::admin_protocol::{SetShare, MAX_METRICS, MAX_REPLY, PROFILES};
use super::dispatch::{Front, ServeStream};
use super::error::{ServeError, ServeResult};
use super::http::{read_body, read_or_reject, send_error, write_headers, HttpRequest};

const MAX_ADMIN_BODY: usize = 128;

/// Never expose the local path of a custom profile.
pub(super) fn profile_name(source: Option<&str>) -> &'static str {
    let Some(source) = source else {
        return "default";
    };
    PROFILES
        .into_iter()
        .find(|&name| name == source)
        .unwrap_or("custom")
}

/// Separate socket for a TCP inference server. There is deliberately no
/// inference dispatcher or bearer credential on this listener.
#[cfg(unix)]
pub(super) fn listen(listener: std::os::unix::net::UnixListener, front: Front) -> ServeResult<()> {
    use std::os::fd::AsRawFd;

    listener
        .set_nonblocking(true)
        .map_err(|e| ServeError::io("nonblocking admin listener", e))?;
    let fd = listener.as_raw_fd();
    super::relay::share("admin", fd);
    std::thread::Builder::new()
        .name("serve-local-admin".into())
        .spawn(move || {
            // Register the fd before relay::watch, but leave queued polls to the
            // parent until the TCP listener is ready to take over.
            super::relay::wait_for_ready();
            let incoming = super::relay::incoming(fd, || {
                let (stream, _) = listener.accept()?;
                // Darwin inherits the listener's nonblocking flag on accept.
                stream.set_nonblocking(false)?;
                Ok(stream)
            });
            serve_local(incoming, &front);
        })
        .map_err(|e| ServeError::io("admin listener", e))?;
    Ok(())
}

#[cfg(unix)]
fn serve_local(
    incoming: impl Iterator<Item = std::io::Result<std::os::unix::net::UnixStream>>,
    front: &Front,
) {
    for accepted in incoming {
        let mut stream = match accepted {
            Ok(stream) => stream,
            Err(error) => {
                serve_log!("saragossa serve: admin accept: {error}");
                // Avoid a tight loop if the process has run out of descriptors.
                std::thread::sleep(std::time::Duration::from_millis(100));
                continue;
            }
        };
        if let Err(error) = local_request(&mut stream, front) {
            serve_log!("saragossa serve: local admin: {error}");
        }
    }
}

#[cfg(unix)]
fn local_request(stream: &mut std::os::unix::net::UnixStream, front: &Front) -> ServeResult<()> {
    let timeout = std::time::Duration::from_millis(750);
    stream.configure(timeout)?;
    let deadline = Instant::now() + timeout;
    if let Some((mut request, length)) =
        read_or_reject(stream, |s| super::http::read_head(s, deadline))?
    {
        handle(stream, front, &mut request, length, deadline)?;
    }
    Ok(())
}

pub(super) fn handle<S: ServeStream>(
    stream: &mut S,
    front: &Front,
    request: &mut HttpRequest,
    length: usize,
    deadline: Instant,
) -> ServeResult<()> {
    let Some(profile) = front.admin_profile else {
        return send_error(stream, 404, "unknown endpoint");
    };
    if !stream.admin_peer() {
        return send_error(stream, 403, "same-user Unix socket required");
    }
    #[cfg(all(feature = "mcp", target_os = "macos"))]
    if request.method == "POST" && request.route() == "/admin/menu" {
        if length > super::admin_protocol::MAX_MENU {
            stream.discard_admin_body();
            return send_error(stream, 413, "menu request too large");
        }
        read_or_reject(stream, |s| read_body(s, request, length, deadline))?;
        if let Some(socket) = stream.menu_stream() {
            if forward_to_menu(socket, &request.body).is_ok() {
                // The menu now owns a duplicate of this connection. It can reply
                // even after stopping us to launch a replacement.
                return Ok(());
            }
        }
        return send_error(stream, 403, "the launching menu is unavailable");
    }
    if length > MAX_ADMIN_BODY {
        stream.discard_admin_body();
        return send_error(stream, 413, "admin request too large");
    }
    match (request.method.as_str(), request.route()) {
        ("GET", "/metrics") => {
            let text = front
                .status
                .prometheus(front.waiting.load(std::sync::atomic::Ordering::Acquire));
            return respond(
                stream,
                "text/plain; version=0.0.4; charset=utf-8",
                text.as_bytes(),
                MAX_METRICS,
            );
        }
        ("GET", "/admin/status") => {}
        ("POST", "/admin/gpu_share") => {
            read_or_reject(stream, |s| read_body(s, request, length, deadline))?;
            let Ok(SetShare {
                value: value @ 10..=100,
            }) = serde_json::from_slice(&request.body)
            else {
                return send_error(stream, 400, "expected an integer value from 10 to 100");
            };
            super::auto_yield::set_live_share(value);
        }
        _ => return send_error(stream, 404, "unknown endpoint"),
    }
    let body = serde_json::to_vec(&front.status.admin_snapshot(profile))
        .map_err(|e| ServeError::Http(e.to_string()))?;
    respond(stream, "application/json; charset=utf-8", &body, MAX_REPLY)
}

#[cfg(all(feature = "mcp", target_os = "macos"))]
fn forward_to_menu(socket: &std::os::unix::net::UnixStream, body: &[u8]) -> std::io::Result<()> {
    use rustix::net::{sendmsg, SendAncillaryBuffer, SendAncillaryMessage, SendFlags};
    use std::io::{self, IoSlice, Write};
    use std::os::fd::AsFd;
    use std::os::unix::net::UnixStream;
    use std::sync::Mutex;

    // Only the original child inherits this private socket pair on stdin.
    // Serialize the length + descriptor and body across connection threads.
    static BUSY: Mutex<()> = Mutex::new(());
    let refused = || io::Error::other("no launching menu");
    let parent = rustix::process::getppid().ok_or_else(refused)?;
    if saragossa::runtime_flags::env_var_exact("SARAGOSSA_MENU_PARENT")
        .and_then(|v| v.parse().ok())
        != Some(parent.as_raw_pid())
    {
        return Err(refused());
    }
    let _guard = BUSY.try_lock().map_err(|_| refused())?;
    let mut pipe = UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?);
    pipe.set_write_timeout(Some(std::time::Duration::from_millis(750)))?;
    let mut space = [std::mem::MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    let fds = [socket.as_fd()];
    if !control.push(SendAncillaryMessage::ScmRights(&fds)) {
        return Err(refused());
    }
    let size = (body.len() as u32).to_be_bytes();
    let sent = sendmsg(
        &pipe,
        &[IoSlice::new(&size)],
        &mut control,
        SendFlags::empty(),
    )?;
    if sent == 0 {
        return Err(refused());
    }
    pipe.write_all(&size[sent..])
        .and_then(|()| pipe.write_all(body))
        .inspect_err(|_| {
            // A partial frame must never consume the next command as its tail.
            let _ = pipe.shutdown(std::net::Shutdown::Both);
        })
}

fn respond(
    stream: &mut impl ServeStream,
    content_type: &str,
    body: &[u8],
    limit: usize,
) -> ServeResult<()> {
    // Leave room for the headers in the client's bounded exchange.
    if body.len() > limit - 512 {
        return send_error(stream, 503, "admin snapshot too large");
    }
    write_headers(
        stream,
        200,
        "OK",
        content_type,
        Some(body.len()),
        vec![
            ("Cache-Control", "no-store".into()),
            ("X-Saragossa-Pid", std::process::id().to_string()),
        ],
    )?;
    stream
        .write_all(body)
        .and_then(|()| stream.flush())
        .map_err(|e| ServeError::io("writing admin response", e))
}

#[cfg(test)]
mod tests {
    use super::super::{
        args::ServeArgs,
        status::{ModelLoad, Status},
    };
    use super::*;

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn admin_accept_recovers_after_a_transient_error() -> std::io::Result<()> {
        use std::io::{Read, Write};
        let (mut client, server) = std::os::unix::net::UnixStream::pair()?;
        client.write_all(b"GET /admin/status HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
        let error = std::io::Error::from_raw_os_error(libc::EMFILE);
        let mut front = Front::new(None, Vec::new());
        front.admin_profile = Some("exact");
        serve_local([Err(error), Ok(server)].into_iter(), &front);
        let mut reply = String::new();
        client.read_to_string(&mut reply)?;
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        Ok(())
    }

    #[test]
    fn menu_profiles_match_engine_presets() {
        assert_eq!(
            PROFILES,
            saragossa::runtime_flags::PRESETS.map(|(name, _)| name)
        );
    }

    #[test]
    fn admin_status_serializes_only_published_data() {
        assert_eq!(profile_name(Some("/private/config.toml")), "custom");
        let args =
            ServeArgs::parse(["--admin", "--model", "chat=/nonexistent/chat"].map(String::from))
                .expect("invariant: local registration");
        let status = Status::default();
        status.configure_launch(&args);
        let mut load = ModelLoad::new(status.metrics(&args.models[0]));
        let initial = status.admin_snapshot("fast");
        assert!(initial.loaded_model.is_none() && initial.last_generation.is_none());
        load.set_loaded(true);
        use saragossa::qwen4_generation::GenerationMode;
        for (path, badge) in [
            ("ar", "AR"),
            ("mtp", "MTP"),
            ("dflash", "DFlash"),
            (GenerationMode::Suffix.decode_path(), "Suffix"),
            (GenerationMode::Hybrid { depth: 2 }.decode_path(), "Hybrid"),
        ] {
            load.metrics.record(
                3,
                5,
                Some(path),
                None,
                super::super::status::Observation {
                    timings: saragossa::GenerationTimings {
                        decode: std::time::Duration::from_millis(250),
                        decode_tokens: 4,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            let value = serde_json::to_value(status.admin_snapshot("fast"))
                .expect("invariant: status JSON");
            assert_eq!(value["pid"], std::process::id());
            assert_eq!(value["profile"], "fast");
            assert_eq!(value["loaded_model"], "chat");
            assert_eq!(value["last_generation"]["tok_s"], 16.0);
            assert_eq!(value["last_generation"]["badge"], badge);
            assert_eq!(value["models"][0]["badge"], badge);
            assert!(!value.to_string().contains("/nonexistent"));
        }
        drop(load);
        let idle = status.admin_snapshot("fast");
        assert!(idle.loaded_model.is_none() && idle.last_generation.is_some());
    }
}
