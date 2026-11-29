//! Classes de priorité entre moteurs (`--background-model`, opt-in).
//!
//! Une requête chat vers un modèle marqué « fond » marque son thread moteur ;
//! toute autre requête GPU (routes audio, chat vers un autre modèle) est
//! « temps réel » et comptée pendant son exécution. Tant que ce compte est
//! non nul, le fond dort après chaque command buffer comme sous
//! `--gpu-share` à `--background-share` (le minimum avec la part globale,
//! cédage automatique compris), et reprend sa part dès le retour à zéro.
//! Sans modèle de fond, aucune garde n'est prise : comportement d'avant.
//! Seul le rapport cyclique change, jamais les tokens.

use std::sync::OnceLock;

use saragossa::runtime_flags::{BackgroundGuard, RealtimeGuard};

use super::http::HttpRequest;

static BACKGROUND_MODELS: OnceLock<Vec<String>> = OnceLock::new();

/// Publie les modèles de fond et leur part ; une fois, au lancement.
pub(super) fn configure(models: Vec<String>, share: u8) {
    if models.is_empty() {
        return;
    }
    saragossa::runtime_flags::set_background_share(share);
    eprintln!(
        "saragossa serve priorités: fond={} part {share} % pendant le temps réel",
        models.join(",")
    );
    let _ = BACKGROUND_MODELS.set(models);
}

/// Garde de classe tenue pendant l'exécution d'une requête.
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

/// Routes chat dont le corps nomme le modèle.
const CHAT_ROUTES: [&str; 4] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
];

/// Classe de `route` (`None` : hors GPU ou sans classe, rien n'est tenu).
fn class_of(route: &str, body: &[u8], background: &[String]) -> Option<Class> {
    if background.is_empty() {
        return None;
    }
    if route.starts_with("/v1/audio/") {
        return Some(Class::Realtime);
    }
    if !CHAT_ROUTES.contains(&route) {
        return None;
    }
    #[derive(serde::Deserialize)]
    struct Model {
        model: Option<String>,
    }
    // NOTE: corps illisible ou sans modèle : temps réel, la requête échouera
    // ou ira au modèle par défaut sans jamais être bridée à tort.
    let model = serde_json::from_slice::<Model>(body)
        .ok()
        .and_then(|m| m.model);
    Some(match model {
        Some(model) if background.contains(&model) => Class::Background,
        _ => Class::Realtime,
    })
}

/// Prend la garde de la classe de `request`, rendue à sa libération.
pub(super) fn hold(request: &HttpRequest) -> Option<Hold> {
    if request.method != "POST" {
        return None;
    }
    take(class_of(request.route(), &request.body, background())?)
}

/// Garde temps réel d'un job interne (session `/v1/realtime`), sans requête
/// HTTP ; `None` sans modèle de fond, comme pour une requête.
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
        assert_eq!(realtime_class(&[]), None, "défaut inchangé");
        assert_eq!(
            realtime_class(&["qwen-27b".to_string()]),
            Some(Class::Realtime)
        );
        // Garde prise puis rendue : le thread n'est jamais marqué fond.
        let hold = take(Class::Realtime);
        assert!(matches!(hold, Some(Hold::Realtime(_))));
    }

    #[test]
    fn a_batch_takes_its_leader_class() {
        // Lot greedy streamé d'un seul modèle : le leader classe le lot entier.
        let bg = ["qwen-27b".to_string()];
        let leader = br#"{"model":"qwen-27b","stream":true,"messages":[]}"#;
        assert_eq!(
            class_of("/v1/chat/completions", leader, &bg),
            Some(Class::Background)
        );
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
        assert_eq!(
            class_of("/v1/chat/completions", chat, &[]),
            None,
            "défaut inchangé"
        );
        assert_eq!(
            class_of("/v1/chat/completions", chat, &bg),
            Some(Class::Background)
        );
        assert_eq!(class_of("/v1/messages", chat, &bg), Some(Class::Background));
        assert_eq!(
            class_of("/v1/chat/completions", voice, &bg),
            Some(Class::Realtime)
        );
        assert_eq!(
            class_of("/v1/audio/speech", b"{}", &bg),
            Some(Class::Realtime)
        );
        assert_eq!(
            class_of("/v1/audio/transcriptions", b"--multipart", &bg),
            Some(Class::Realtime)
        );
        assert_eq!(class_of("/v1/embeddings", chat, &bg), None, "CPU");
        assert_eq!(
            class_of("/v1/chat/completions", b"pas du json", &bg),
            Some(Class::Realtime),
            "jamais bridé à tort"
        );
    }
}
