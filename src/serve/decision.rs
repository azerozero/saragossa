//! Decision endpoints of `saragossa serve`.
//!
//! - `POST /v1/decide` : `Decider.decide` body (`{state, questions}`, plus
//!   `tta` and `joint`), model `--decide-model` (pplx-decider, THX-02, d3).
//! - `POST /v1/systemone` : Jev/SystemOne body (`{model, state, questions}`),
//!   Clef model `--systemone-model`.
//!
//! Models are loaded on the first call, like embeddings.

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
            "endpoint {kind} not configured: restart saragossa serve with {flag} <dir>"
        ))
    })?;
    shared.get_or_load(kind, path, || {
        serve_log!(
            "saragossa serve loading {kind} model path={}",
            path.display()
        );
        load(path).map_err(|e| match e {
            saragossa::InferError::ThermalPaused => ServeError::Inference(e),
            e => ServeError::args(format!("{kind}: {e}")),
        })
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
        serde_json::from_slice(body).map_err(|e| ServeError::json("deserializing decide", e))?;
    // `model` (a convention of the server endpoints) does not go into the prompt;
    // it is returned as is.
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
        .ok_or_else(|| ServeError::args("decide model missing after loading"))?;
    let mut response = model
        .decide(&request)
        .map_err(|e| decision_error("decide", e))?;
    if let Some(name) = name {
        response["model"] = name;
    }
    send_json(stream, 200, &response, Vec::new())
}

/// Invalid request (`Config`) -> 400; memory/thermal guards -> 503; otherwise 500.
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
    let request: serde_json::Value =
        serde_json::from_slice(body).map_err(|e| ServeError::json("deserializing systemone", e))?;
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
        .ok_or_else(|| ServeError::args("systemone model missing after loading"))?;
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
        let thermal = saragossa::InferError::ThermalPaused;
        assert_eq!(error_status(&decision_error("decide", thermal)), 503);
        let other = saragossa::InferError::MissingWeight("w".into());
        assert_eq!(error_status(&decision_error("decide", other)), 500);
    }
}
