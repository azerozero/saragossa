//! Endpoints de décision de `saragossa serve`.
//!
//! - `POST /v1/decide` : corps `Decider.decide` (`{state, questions}`, plus
//!   `tta` et `joint`), modèle `--decide-model` (pplx-decider, THX-02, d3).
//! - `POST /v1/systemone` : corps Jev/SystemOne (`{model, state, questions}`),
//!   modèle Clef `--systemone-model`.
//!
//! Modèles chargés au premier appel, comme les embeddings.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use saragossa::decision::clef::ClefModel;
use saragossa::decision::DecisionModel;

use super::args::ServeArgs;
use super::error::{ServeError, ServeResult};
use super::http::send_json;
use super::shared::SharedWeights;
use crate::RuntimeKind;

pub(super) struct DecisionState {
    shared: SharedWeights,
    metal: bool,
    decide_path: Option<PathBuf>,
    systemone_path: Option<PathBuf>,
    decide: Option<Arc<DecisionModel>>,
    systemone: Option<Arc<ClefModel>>,
}

fn load<T: Send + Sync + 'static>(
    shared: &SharedWeights,
    kind: &'static str,
    flag: &str,
    path: Option<&PathBuf>,
    load: impl FnOnce(&std::path::Path) -> saragossa::Result<T>,
) -> ServeResult<Arc<T>> {
    let path = path.ok_or_else(|| {
        ServeError::args(format!(
            "endpoint {kind} non configuré: relancez saragossa serve avec {flag} <dir>"
        ))
    })?;
    shared.get_or_load(kind, path, || {
        eprintln!(
            "saragossa serve loading {kind} model path={}",
            path.display()
        );
        load(path).map_err(|e| ServeError::args(format!("{kind}: {e}")))
    })
}

impl DecisionState {
    pub(super) fn new(args: &ServeArgs, shared: SharedWeights) -> Self {
        Self {
            shared,
            metal: args.backend == RuntimeKind::Metal,
            decide_path: args.decide_model.clone(),
            systemone_path: args.systemone_model.clone(),
            decide: None,
            systemone: None,
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.decide = None;
        self.systemone = None;
    }

    pub(super) fn unload(&mut self) -> bool {
        let any = self.decide.is_some() || self.systemone.is_some();
        self.invalidate();
        any
    }
}

/// Sert `POST /v1/decide`.
pub(super) fn handle_decide<S: Write>(
    stream: &mut S,
    state: &mut DecisionState,
    body: &[u8],
) -> ServeResult<()> {
    let mut request: serde_json::Value =
        serde_json::from_slice(body).map_err(|e| ServeError::json("désérialisation decide", e))?;
    // `model` (convention des endpoints du serveur) n'entre pas dans le prompt ;
    // il est renvoyé tel quel.
    let name = request.as_object_mut().and_then(|o| o.remove("model"));
    if state.decide.is_none() {
        let metal = state.metal;
        state.decide = Some(load(
            &state.shared,
            "decide",
            "--decide-model",
            state.decide_path.as_ref(),
            |p| DecisionModel::load(p, metal),
        )?);
    }
    let model = state
        .decide
        .as_ref()
        .ok_or_else(|| ServeError::args("modèle decide absent après chargement"))?;
    let mut response = model
        .decide(&request)
        .map_err(|e| decision_error("decide", e))?;
    if let Some(name) = name {
        response["model"] = name;
    }
    send_json(stream, 200, &response, Vec::new())
}

/// Requête invalide (`Config`) → 400 ; garde mémoire → 503 ; le reste → 500.
fn decision_error(context: &str, error: saragossa::InferError) -> ServeError {
    match error {
        saragossa::InferError::Config(message) => ServeError::Http(format!("{context}: {message}")),
        saragossa::InferError::MemoryGuard(refusal) => {
            ServeError::memory(format!("{context}: {refusal}"))
        }
        error => ServeError::Inference(error),
    }
}

/// Sert `POST /v1/systemone`.
pub(super) fn handle_systemone<S: Write>(
    stream: &mut S,
    state: &mut DecisionState,
    body: &[u8],
) -> ServeResult<()> {
    let request: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| ServeError::json("désérialisation systemone", e))?;
    if state.systemone.is_none() {
        let metal = state.metal;
        state.systemone = Some(load(
            &state.shared,
            "systemone",
            "--systemone-model",
            state.systemone_path.as_ref(),
            |p| ClefModel::load(p, metal),
        )?);
    }
    let model = state
        .systemone
        .as_ref()
        .ok_or_else(|| ServeError::args("modèle systemone absent après chargement"))?;
    let response = model
        .systemone(&request)
        .map_err(|e| decision_error("systemone", e))?;
    send_json(stream, 200, &response, Vec::new())
}

#[cfg(test)]
mod tests {
    use super::super::http::error_status;
    use super::*;

    #[test]
    fn decision_errors_map_to_400_503_500() {
        let config = saragossa::InferError::Config("question invalide".into());
        assert_eq!(error_status(&decision_error("decide", config)), 400);
        let refusal = saragossa::MemoryGuardError {
            current: 0,
            reserved: 0,
            requested: 2,
            projected: 2,
            limit: 1,
            available: 1,
        };
        let guard = saragossa::InferError::MemoryGuard(refusal);
        assert_eq!(error_status(&decision_error("systemone", guard)), 503);
        let other = saragossa::InferError::MissingWeight("w".into());
        assert_eq!(error_status(&decision_error("decide", other)), 500);
    }
}
