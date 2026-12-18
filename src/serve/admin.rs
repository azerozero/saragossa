//! Same-user control. Handle requests on the connection thread, even with a full queue.

use std::time::Instant;

use super::admin_protocol::SetShare;
use super::dispatch::{Front, ServeStream};
use super::error::ServeResult;
use super::http::{read_body, read_or_reject, send_error, send_json, HttpRequest};

/// Never expose the local path of a custom profile.
pub(super) fn profile_name(source: Option<&str>) -> &'static str {
    let Some(source) = source else {
        return "default";
    };
    saragossa::runtime_flags::PRESETS
        .iter()
        .find_map(|&(name, _)| (name == source).then_some(name))
        .unwrap_or("custom")
}

#[cfg(unix)]
#[allow(unsafe_code)]
pub(super) fn same_user(stream: &std::os::unix::net::UnixStream) -> bool {
    use std::os::fd::AsRawFd;

    // SAFETY: geteuid takes no arguments and returns a value, never a borrowed pointer.
    let uid = unsafe { libc::geteuid() };
    authorized(peer_uid(stream.as_raw_fd()), uid)
}

#[cfg(unix)]
fn authorized(peer: Option<libc::uid_t>, uid: libc::uid_t) -> bool {
    peer == Some(uid)
}

#[cfg(any(
    target_vendor = "apple",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
#[allow(unsafe_code)]
fn peer_uid(fd: libc::c_int) -> Option<libc::uid_t> {
    let (mut uid, mut gid) = (0, 0);
    // SAFETY: the caller holds the stream open and both aligned outputs live through the call.
    let result = unsafe { libc::getpeereid(fd, &mut uid, &mut gid) };
    (result == 0).then_some(uid)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[allow(unsafe_code)]
fn peer_uid(fd: libc::c_int) -> Option<libc::uid_t> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let size = size_of::<libc::ucred>() as libc::socklen_t;
    let mut len = size;
    // SAFETY: fd is borrowed from a live stream. The buffer is aligned and holds len bytes.
    let result = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            std::ptr::from_mut(&mut cred).cast(),
            &mut len,
        )
    };
    (result == 0 && len == size).then_some(cred.uid)
}

#[cfg(all(
    unix,
    not(any(
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "linux",
        target_os = "android"
    ))
))]
fn peer_uid(_: libc::c_int) -> Option<libc::uid_t> {
    None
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
    match (request.method.as_str(), request.route()) {
        ("GET", "/admin/status") => {}
        ("POST", "/admin/gpu_share") => {
            if length > 128 {
                return send_error(stream, 400, "GPU share request too large");
            }
            read_or_reject(stream, |s| read_body(s, request, length, deadline))?;
            let Ok(SetShare {
                value: value @ 10..=100,
            }) = serde_json::from_slice(&request.body)
            else {
                return send_error(stream, 400, "expected an integer value from 10 to 100");
            };
            super::auto_yield::set_configured(value);
        }
        _ => return send_error(stream, 404, "unknown endpoint"),
    }
    send_json(
        stream,
        200,
        &front.status.admin_snapshot(profile),
        vec![("Cache-Control", "no-store".into())],
    )
}

#[cfg(test)]
mod tests {
    use super::super::{
        args::ServeArgs,
        status::{ModelLoad, Status},
    };
    use super::*;

    #[cfg(unix)]
    #[test]
    fn foreign_and_unavailable_credentials_are_refused() {
        assert!(authorized(Some(501), 501));
        assert!(!authorized(Some(502), 501));
        assert!(!authorized(None, 0));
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
        for (path, badge) in [("ar", "AR"), ("mtp", "MTP"), ("dflash", "DFlash")] {
            load.metrics.record(
                3,
                5,
                Some(path),
                None,
                saragossa::GenerationTimings {
                    decode: std::time::Duration::from_millis(250),
                    decode_tokens: 4,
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
            assert!(!value.to_string().contains("/nonexistent"));
        }
        drop(load);
        let idle = status.admin_snapshot("fast");
        assert!(idle.loaded_model.is_none() && idle.last_generation.is_some());
    }
}
