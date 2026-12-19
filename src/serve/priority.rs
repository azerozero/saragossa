//! Priority classes between engines (`--background-model`, opt-in).
//!
//! A chat request to a model marked "background" marks its engine thread;
//! any other GPU request (audio routes, chat to another model) is
//! "realtime" and counted while it runs. As long as that count is
//! non-zero, the background class sleeps after each command buffer, as under
//! `--gpu-share`, at `--background-share` (the minimum with the global share,
//! automatic yielding included), and takes its share back as soon as the count
//! returns to zero. Without a background model, no guard is taken: behavior
//! as before. Only the duty cycle changes, never the tokens.

use std::sync::OnceLock;

use saragossa::runtime_flags::{BackgroundGuard, RealtimeGuard};

use super::http::{HttpRequest, Route};

static BACKGROUND_MODELS: OnceLock<Vec<String>> = OnceLock::new();

/// Publishes the background models and their share; once, at launch.
pub(super) fn configure(models: Vec<String>, share: u8) {
    if models.is_empty() {
        return;
    }
    saragossa::runtime_flags::set_background_share(share);
    serve_log!(
        "saragossa serve priorities: background={} share {share} % during realtime",
        models.join(",")
    );
    let _ = BACKGROUND_MODELS.set(models);
}

/// Class guard held while a request runs.
#[derive(Debug)]
pub(super) enum Hold {
    Realtime(#[allow(dead_code, reason = "garde RAII")] RealtimeGuard),
    Background(#[allow(dead_code, reason = "garde RAII")] BackgroundGuard),
}

#[derive(Debug, PartialEq, Eq)]
enum Class {
    Realtime,
    Background,
}

impl Route {
    /// Class of the route (`None`: off GPU or without a class, nothing is held).
    fn class(self, body: &[u8], background: &[String]) -> Option<Class> {
        if background.is_empty() {
            return None;
        }
        if self.is_audio() {
            return Some(Class::Realtime);
        }
        if !self.names_model() {
            return None;
        }
        #[derive(serde::Deserialize)]
        struct Model {
            model: Option<String>,
        }
        // NOTE: an unreadable body or one without a model counts as realtime; the request will fail
        // or go to the default model without ever being throttled wrongly.
        let model = serde_json::from_slice::<Model>(body)
            .ok()
            .and_then(|m| m.model);
        Some(match model {
            Some(model) if background.contains(&model) => Class::Background,
            _ => Class::Realtime,
        })
    }
}

/// Takes the class guard of `request`, released when it is dropped.
pub(super) fn hold(request: &HttpRequest) -> Option<Hold> {
    take(request.endpoint().class(&request.body, background())?)
}

/// Realtime guard of an internal job (`/v1/realtime` session), with no
/// HTTP request; `None` without a background model, as for a request.
pub(super) fn hold_realtime() -> Option<Hold> {
    realtime_class(background()).and_then(take)
}

fn background() -> &'static [String] {
    BACKGROUND_MODELS.get().map_or(&[][..], Vec::as_slice)
}

fn realtime_class(background: &[String]) -> Option<Class> {
    (!background.is_empty()).then_some(Class::Realtime)
}

fn take(class: Class) -> Option<Hold> {
    match class {
        Class::Realtime => RealtimeGuard::begin().map(Hold::Realtime),
        Class::Background => BackgroundGuard::begin().map(Hold::Background),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_jobs_are_realtime_only_with_a_background_model() {
        assert_eq!(realtime_class(&[]), None, "default unchanged");
        assert_eq!(
            realtime_class(&["qwen-27b".to_string()]),
            Some(Class::Realtime)
        );
        // Guard taken then released: the thread is never marked background.
        let hold = take(Class::Realtime);
        assert!(matches!(hold, Some(Hold::Realtime(_))));
    }

    #[test]
    fn a_batch_takes_its_leader_class() {
        // Streamed greedy batch of a single model: the leader classes the whole batch.
        let bg = ["qwen-27b".to_string()];
        let leader = br#"{"model":"qwen-27b","stream":true,"messages":[]}"#;
        assert_eq!(Route::Chat.class(leader, &bg), Some(Class::Background));
        let hold = take(Class::Background);
        assert!(matches!(hold, Some(Hold::Background(_))));
        drop(hold);
        assert!(matches!(take(Class::Realtime), Some(Hold::Realtime(_))));
    }

    #[test]
    fn classes_follow_route_and_model() {
        let bg = ["qwen-27b".to_string()];
        let chat = br#"{"model":"qwen-27b","messages":[]}"#;
        let voice = br#"{"model":"qwen-35b","messages":[]}"#;
        assert_eq!(Route::Chat.class(chat, &[]), None, "default unchanged");
        let decide = br#"{"model":"thx"}"#;
        assert_eq!(Route::Decide.class(decide, &bg), Some(Class::Realtime));
        assert_eq!(Route::SystemOne.class(chat, &bg), Some(Class::Background));
        assert_eq!(Route::Chat.class(chat, &bg), Some(Class::Background));
        assert_eq!(Route::Messages.class(chat, &bg), Some(Class::Background));
        assert_eq!(Route::Chat.class(voice, &bg), Some(Class::Realtime));
        assert_eq!(Route::Speech.class(b"{}", &bg), Some(Class::Realtime));
        assert_eq!(
            Route::Transcriptions.class(b"--multipart", &bg),
            Some(Class::Realtime)
        );
        assert_eq!(Route::Embeddings.class(chat, &bg), None, "CPU");
        assert_eq!(
            Route::Chat.class(b"not json", &bg),
            Some(Class::Realtime),
            "never throttled wrongly"
        );
    }
}
