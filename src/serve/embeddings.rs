//! OpenAI-compatible embeddings endpoint of `saragossa serve`.
//!
//! `POST /v1/embeddings` : semantic embedder e5-small (BERT 384-dim, pure Rust
//! f32 CPU). JSON request `{"model", "input"}` where `input` is a string OR an
//! array of strings. Response:
//! `{"object":"list","data":[{"object":"embedding","index":i,"embedding":[…]}],"model":…}`.
//!
//! The model is opt-in (`--embed-model <dir>`) and loaded lazily on the
//! first call, the same pattern as the audio endpoints; without configuration,
//! the route returns a clear JSON 400 error.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use saragossa::{TextEmbedError, TextEmbedder, DEFAULT_TEXT_EMBED_REPO};

use super::args::ServeArgs;
use super::error::{ServeError, ServeResult};
use super::http::send_json;
use super::shared::SharedWeights;

const EMBED_NOT_CONFIGURED: &str =
    "endpoint embeddings not configured: restart saragossa serve with --embed-model <dir>";

/// Server embeddings state: e5-small model loaded on demand.
pub(super) struct EmbeddingsState {
    shared: SharedWeights,
    path: Option<PathBuf>,
    model: Option<Arc<TextEmbedder>>,
}

impl EmbeddingsState {
    /// Drops the loaded model (after an engine panic).
    pub(super) fn invalidate(&mut self) {
        self.model = None;
    }

    /// Frees the model; true if it was loaded.
    pub(super) fn unload(&mut self) -> bool {
        self.model.take().is_some()
    }

    /// Builds the embeddings state from the CLI path, without loading the weights.
    pub(super) fn new(args: &ServeArgs, shared: SharedWeights) -> Self {
        Self {
            shared,
            path: args.embed_model.clone(),
            model: None,
        }
    }

    /// Embeds a passage and returns the L2-normalized vector.
    ///
    /// # Errors
    ///
    /// Returns an error if the model is not configured or if encoding fails.
    pub(super) fn embed(&mut self, text: &str) -> ServeResult<Vec<f32>> {
        self.ensure_loaded()?;
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ServeError::args("embeddings model missing after loading"))?;
        let vector = model.embed_passage(text).map_err(embed_error)?;
        Ok(vector.to_vec())
    }

    fn ensure_loaded(&mut self) -> ServeResult<()> {
        if self.model.is_some() {
            return Ok(());
        }
        let path = self
            .path
            .clone()
            .ok_or_else(|| ServeError::args(EMBED_NOT_CONFIGURED))?;
        if !path.is_dir() {
            return Err(ServeError::args(format!(
                "embeddings model directory not found: {}",
                path.display()
            )));
        }
        let model = self.shared.get_or_load("embed", &path, || {
            serve_log!(
                "saragossa serve loading embeddings model path={}",
                path.display()
            );
            TextEmbedder::load_local(&path).map_err(embed_error)
        })?;
        self.model = Some(model);
        Ok(())
    }
}

/// Maps a [`TextEmbedError`] to a [`ServeError`] (server misconfiguration → 400).
fn embed_error(error: TextEmbedError) -> ServeError {
    ServeError::args(format!("embeddings: {error}"))
}

/// Sert `POST /v1/embeddings`.
pub(super) fn handle_embeddings<S: Write>(
    stream: &mut S,
    state: &mut EmbeddingsState,
    body: &[u8],
) -> ServeResult<()> {
    let request: EmbeddingsRequest = serde_json::from_slice(body)
        .map_err(|e| ServeError::json("embeddings deserialization", e))?;
    let model = request
        .model
        .clone()
        .unwrap_or_else(|| DEFAULT_TEXT_EMBED_REPO.to_string());
    let texts = request.input.into_texts();
    if texts.is_empty() {
        return Err(ServeError::Http(
            "empty 'input' field for embeddings".to_string(),
        ));
    }
    let mut data = Vec::with_capacity(texts.len());
    for (index, text) in texts.iter().enumerate() {
        let embedding = state.embed(text)?;
        data.push(EmbeddingData {
            object: "embedding",
            index,
            embedding,
        });
    }
    let response = EmbeddingsResponse {
        object: "list",
        data,
        model,
    };
    send_json(stream, 200, &response, Vec::new())
}

/// `/v1/embeddings` request.
#[derive(Debug, Deserialize)]
struct EmbeddingsRequest {
    /// Model identifier returned as is (the server exposes only one).
    #[serde(default)]
    model: Option<String>,
    /// Text(s) to embed: a string or an array of strings.
    input: EmbeddingInput,
}

/// OpenAI `input` field: a single string or an array of strings.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EmbeddingInput {
    /// A single string.
    One(String),
    /// Several strings.
    Many(Vec<String>),
}

impl EmbeddingInput {
    fn into_texts(self) -> Vec<String> {
        match self {
            EmbeddingInput::One(text) => vec![text],
            EmbeddingInput::Many(texts) => texts,
        }
    }
}

/// `/v1/embeddings` response.
#[derive(Debug, Serialize)]
struct EmbeddingsResponse {
    object: &'static str,
    data: Vec<EmbeddingData>,
    model: String,
}

/// One embedding vector in the response.
#[derive(Debug, Serialize)]
struct EmbeddingData {
    object: &'static str,
    index: usize,
    embedding: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::super::args::ServeArgs;
    use super::*;

    #[test]
    fn input_accepts_string_or_array() {
        let one: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":"e5","input":"bonjour"}"#).expect("invariant: string");
        assert_eq!(one.input.into_texts(), vec!["bonjour".to_string()]);

        let many: EmbeddingsRequest =
            serde_json::from_str(r#"{"input":["a","b"]}"#).expect("invariant: array");
        assert_eq!(
            many.input.into_texts(),
            vec!["a".to_string(), "b".to_string()]
        );
    }

    #[test]
    fn response_serializes_openai_shape() {
        let response = EmbeddingsResponse {
            object: "list",
            data: vec![EmbeddingData {
                object: "embedding",
                index: 0,
                embedding: vec![0.1, 0.2],
            }],
            model: "e5".to_string(),
        };
        let value: serde_json::Value =
            serde_json::to_value(&response).expect("invariant: serializable");
        assert_eq!(value["object"], "list");
        assert_eq!(value["data"][0]["object"], "embedding");
        assert_eq!(value["data"][0]["index"], 0);
        let second = value["data"][0]["embedding"][1]
            .as_f64()
            .expect("invariant: numeric component");
        assert!((second - 0.2).abs() < 1e-6, "composante {second}");
        assert_eq!(value["model"], "e5");
    }

    #[test]
    fn embeddings_without_model_returns_clear_error() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = EmbeddingsState::new(&args, SharedWeights::default());
        let mut stream = Cursor::new(Vec::new());
        let body = br#"{"model":"e5","input":"bonjour"}"#;

        let error = handle_embeddings(&mut stream, &mut state, body)
            .expect_err("invariant: unconfigured embeddings are rejected");

        assert!(error.to_string().contains("embeddings not configured"));
    }

    #[test]
    fn embeddings_rejects_empty_array() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = EmbeddingsState::new(&args, SharedWeights::default());
        let mut stream = Cursor::new(Vec::new());
        let body = br#"{"input":[]}"#;

        let error = handle_embeddings(&mut stream, &mut state, body)
            .expect_err("invariant: empty input is rejected");

        assert!(error.to_string().contains("empty 'input' field"));
    }
}
