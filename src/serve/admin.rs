//! Same-user control. Handle requests on the connection thread, even with a full queue.

use std::time::Instant;

use super::admin_protocol::{SetShare, PROFILES};
use super::dispatch::{Front, ServeStream};
use super::error::ServeResult;
use super::http::{read_body, read_or_reject, send_error, send_json, HttpRequest};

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
    if length > MAX_ADMIN_BODY {
        stream.discard_admin_body();
        return send_error(stream, 413, "admin request too large");
    }
    match (request.method.as_str(), request.route()) {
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
