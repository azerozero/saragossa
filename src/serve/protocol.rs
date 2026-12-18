//! JSON types compatible with OpenAI for `/v1`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use saragossa::{chat_template::canonical_json, ChatTemplateMessage};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::value::RawValue;
use serde_json::Value;

use super::error::{ServeError, ServeResult};

/// `/v1/chat/completions` request.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct ChatCompletionRequest {
    /// Identifier of the requested model.
    pub(super) model: String,
    /// Historique role-tagged.
    pub(super) messages: Vec<WireMessage>,
    /// Enables the SSE stream.
    #[serde(default)]
    pub(super) stream: bool,
    /// Number of responses requested; only one response is supported.
    #[serde(default)]
    pub(super) n: Option<usize>,
    /// Generation budget.
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    /// Recent OpenAI alias of the budget.
    #[serde(default)]
    pub(super) max_completion_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    /// Nucleus sampling.
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    /// Local extension for top-k.
    #[serde(default)]
    pub(super) top_k: Option<usize>,
    /// Stop textuel OpenAI.
    #[serde(default)]
    pub(super) stop: Option<StopSpec>,
    /// OpenAI response format.
    #[serde(default)]
    pub(super) response_format: Option<ResponseFormat>,
    /// OpenAI user identifier, used as the fallback session.
    #[serde(default)]
    pub(super) user: Option<String>,
    /// OpenAI tools (`{"type":"function","function":{...}}`), rendered and
    /// parsed for flint only; other families ignore them.
    #[serde(default)]
    pub(super) tools: Option<Vec<DeclaredTool>>,
    /// OpenAI tool choice (`none`, `auto`, `required`, named tool).
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    /// Multiple tool calls allowed (defaults to true).
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<bool>,
    /// OpenAI signed seed; when absent or null, the historical seed 0.
    #[serde(default)]
    pub(super) seed: Option<i64>,
    /// Chat template arguments. Only explicit reasoning disablement is supported.
    #[serde(default)]
    pub(super) chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    /// SSE stream options (OpenAI `stream_options`).
    #[serde(default)]
    pub(super) stream_options: Option<Value>,
    /// Min-p filter: not implemented, only the neutral value 0 is accepted.
    #[serde(default)]
    pub(super) min_p: Option<f32>,
    /// Logit bias not implemented: only an empty object or null is accepted.
    #[serde(default)]
    pub(super) logit_bias: Option<Value>,
    /// OpenAI presence penalty: not implemented, only the neutral 0.
    #[serde(default)]
    pub(super) presence_penalty: Option<f32>,
    /// OpenAI frequency penalty: not implemented, only the neutral 0.
    #[serde(default)]
    pub(super) frequency_penalty: Option<f32>,
    /// Repetition penalty (vLLM, llama.cpp): not implemented, only the neutral 1.
    #[serde(default)]
    pub(super) repetition_penalty: Option<f32>,
    /// Log-probabilities of the generated tokens (OpenAI): the model's own,
    /// before temperature, top-k, top-p or grammar.
    #[serde(default)]
    pub(super) logprobs: Option<bool>,
    /// Alternatives returned per token, from 0 to [`MAX_TOP_LOGPROBS`]; requires
    /// `logprobs: true`, as in OpenAI.
    #[serde(default)]
    pub(super) top_logprobs: Option<usize>,
    /// Extensions retained for model-specific capability validation.
    #[serde(flatten)]
    pub(super) extensions: serde_json::Map<String, Value>,
}

/// Plafond OpenAI de `top_logprobs`.
pub(super) const MAX_TOP_LOGPROBS: usize = 20;

/// Tool declared by the request, read only once.
#[derive(Clone, Debug)]
pub(super) struct DeclaredTool {
    /// Raw JSON text, which templates render in the client's order
    /// (`Value` would sort the keys).
    pub(super) json: String,
    /// Same tool as a `Value`, to read its schema.
    pub(super) value: Value,
}

impl<'de> Deserialize<'de> for DeclaredTool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        let value = serde_json::from_str(raw.get()).map_err(serde::de::Error::custom)?;
        Ok(Self {
            json: raw.get().to_string(),
            value,
        })
    }
}

/// Cap on the number of stop sequences (OpenAI accepts 4; Anthropic may
/// declare more).
const MAX_STOP_SEQUENCES: usize = 16;
/// Cap on the size of a stop sequence.
const MAX_STOP_BYTES: usize = 1024;

impl ChatCompletionRequest {
    /// Does speculative routing let DFlash serve the request? Reads the whole
    /// conversation and the tools (`saragossa::spec_route::allows_dflash`),
    /// nothing when routing is off.
    pub(super) fn allows_dflash(&self) -> bool {
        saragossa::spec_route::allows_dflash(
            self.messages
                .iter()
                .map(|message| (message.role.as_str(), message.content_text())),
            self.tools.as_ref().is_some_and(|tools| !tools.is_empty()),
        )
    }

    /// Deserializes without exposing the serde diagnostic, which may quote a value.
    /// The raw JSON is still used on the valid path (tool order).
    pub(super) fn parse(body: &[u8]) -> ServeResult<Self> {
        serde_json::from_slice(body).map_err(|_| {
            let fields = match serde_json::from_slice::<Value>(body) {
                Ok(Value::Object(fields)) => fields,
                Ok(value) => return invalid_field("request", &value),
                Err(_) => return ServeError::Http("request: invalid JSON syntax".into()),
            };
            for required in ["model", "messages"] {
                if !fields.contains_key(required) {
                    return ServeError::Http(format!("{required}: champ absent"));
                }
            }
            // Isolates the faulty field without keeping or showing its value.
            for (name, value) in fields {
                let mut probe = serde_json::json!({"model":"", "messages":[]});
                probe[&name] = value.clone();
                if serde_json::from_value::<Self>(probe).is_err() {
                    return invalid_field(&name, &value);
                }
            }
            ServeError::Http("request: invalid JSON structure".into())
        })
    }

    /// Reinterprets the signed seed as u64 in two's complement: -1 becomes
    /// u64::MAX. The modulo 2^64 conversion is deterministic.
    pub(super) fn sampler_seed(&self) -> u64 {
        self.seed.unwrap_or(0) as u64
    }

    /// Returns the effective budget.
    pub(super) fn max_tokens(&self) -> usize {
        self.max_tokens
            .or(self.max_completion_tokens)
            .unwrap_or(crate::DEFAULT_MAX_TOKENS)
    }

    /// Returns the effective budget after the server cap.
    pub(super) fn max_tokens_capped(&self, cap: usize) -> ServeResult<usize> {
        let requested = self.max_tokens();
        if requested > cap {
            return Err(ServeError::Http(format!(
                "max_tokens: type JSON number, exceeds the server cap {cap}"
            )));
        }
        Ok(requested)
    }

    /// Validation shared before any model load, solo or batch:
    /// capped budget, output format and bounded stop sequences. Returns the
    /// effective budget.
    pub(super) fn validate(&self, max_tokens_cap: usize) -> ServeResult<usize> {
        for message in &self.messages {
            if message.content.as_ref().is_some_and(contains_vision_media) {
                #[cfg(not(feature = "vision"))]
                return Err(ServeError::NotImplementedParameter {
                    param: "messages.content".to_string(),
                    message: "vision modality missing: rebuild with --features vision",
                });
                #[cfg(feature = "vision")]
                return Err(ServeError::InvalidParameter {
                    param: "messages.content",
                    message: "vision not implemented: images and videos are rejected",
                });
            }
        }
        if self
            .logit_bias
            .as_ref()
            .is_some_and(|bias| !bias.as_object().is_some_and(|object| object.is_empty()))
        {
            return Err(ServeError::InvalidParameter {
                param: "logit_bias",
                message: "logit bias is not implemented",
            });
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(ServeError::InvalidParameter {
                param: "n",
                message: "only the value 1 is supported",
            });
        }
        let max_tokens = self.max_tokens_capped(max_tokens_cap)?;
        if let Some(top) = self.top_logprobs {
            if top > MAX_TOP_LOGPROBS {
                return Err(ServeError::InvalidParameter {
                    param: "top_logprobs",
                    message: "integer expected between 0 and 20",
                });
            }
            if self.logprobs != Some(true) {
                return Err(ServeError::InvalidParameter {
                    param: "top_logprobs",
                    message: "exige logprobs: true",
                });
            }
        }
        self.response_format_mode()?;
        if !self.olala_effort_none() && self.enable_thinking()? == Some(true) {
            return Err(ServeError::Http(
                "chat_template_kwargs.enable_thinking: type JSON boolean not supported (thinking disabled)".into(),
            ));
        }
        self.reject_unsupported_sampling()?;
        if self.stream {
            if let Some(options) = &self.stream_options {
                if !options.is_object() {
                    return Err(invalid_field("stream_options", options));
                }
                if let Some(value) = options
                    .get("include_usage")
                    .filter(|v| !v.is_null() && !v.is_boolean())
                {
                    return Err(invalid_field("stream_options.include_usage", value));
                }
            }
        }
        // An array of empty strings weighs ~12x its JSON once deserialized:
        // once bounded, the stops can no longer amplify request memory.
        let stops = self.stop_texts();
        if stops.len() > MAX_STOP_SEQUENCES {
            return Err(ServeError::Http(format!(
                "stop: {} sequences, at most {MAX_STOP_SEQUENCES}",
                stops.len()
            )));
        }
        if stops.iter().any(|stop| stop.len() > MAX_STOP_BYTES) {
            return Err(ServeError::Http(format!(
                "stop: sequence longer than {MAX_STOP_BYTES} bytes"
            )));
        }
        Ok(max_tokens)
    }

    /// Converts wire messages into template messages.
    pub(super) fn template_messages(&self) -> Vec<ChatTemplateMessage> {
        self.messages
            .iter()
            .map(|message| ChatTemplateMessage {
                role: message.role.clone(),
                content: Some(message.content_text()),
                reasoning_content: message.reasoning_content.clone(),
                tool_calls: raw_texts(message.tool_calls.as_deref()),
                name: message.name.clone(),
                tool_call_id: message.tool_call_id.clone(),
                assistant_blocks: message.assistant_blocks.clone(),
            })
            .collect()
    }

    /// Tools to render and parse according to `tool_choice`: none for `none`,
    /// all for `auto` or when no choice is given. `required` and a named tool
    /// need constrained generation, which serve lacks: they are rejected.
    pub(super) fn active_tools(&self) -> ServeResult<&[DeclaredTool]> {
        let tools = self.tools.as_deref().unwrap_or_default();
        match &self.tool_choice {
            None | Some(Value::Null) => Ok(tools),
            Some(Value::String(choice)) if choice == "auto" => Ok(tools),
            Some(Value::String(choice)) if choice == "none" => Ok(&[]),
            Some(Value::String(choice)) if choice == "required" => Err(ServeError::Http(
                "tool_choice \"required\" is not supported (unconstrained generation); use \"auto\""
                    .to_string(),
            )),
            Some(Value::Object(_)) => Err(ServeError::Http(
                "named tool_choice is not supported (unconstrained generation); use \"auto\""
                    .to_string(),
            )),
            Some(other) => Err(invalid_field("tool_choice", other)),
        }
    }

    /// Only Olala renders this key. Other renderers still validate their own
    /// options through `enable_thinking` and reject unknown keys.
    fn olala_effort_none(&self) -> bool {
        self.chat_template_kwargs.as_ref().is_some_and(|kwargs| {
            kwargs.len() == 1
                && kwargs.get("reasoning_effort").and_then(Value::as_str) == Some("none")
        })
    }

    /// Requested `chat_template_kwargs.enable_thinking`, `None` if absent.
    pub(super) fn enable_thinking(&self) -> ServeResult<Option<bool>> {
        let Some(kwargs) = &self.chat_template_kwargs else {
            return Ok(None);
        };
        let mut thinking = None;
        for (key, value) in kwargs {
            match (key.as_str(), value) {
                ("enable_thinking", Value::Bool(flag)) => thinking = Some(*flag),
                ("enable_thinking", other) => {
                    return Err(invalid_field("chat_template_kwargs.enable_thinking", other))
                }
                (other, value) => {
                    return Err(invalid_field(
                        &format!("chat_template_kwargs.{other}"),
                        value,
                    ))
                }
            }
        }
        Ok(thinking)
    }

    #[cfg(any(gpu_metal, test))]
    pub(super) fn olala_reasoning_effort(&self) -> ServeResult<Option<&'static str>> {
        Ok((self.olala_effort_none() || self.enable_thinking()? == Some(false)).then_some("none"))
    }

    /// Rejects a filter or penalty the sampler does not apply: a non-neutral
    /// value silently accepted would change the distribution advertised to
    /// the client. The neutral value, or its absence, is still accepted.
    fn reject_unsupported_sampling(&self) -> ServeResult<()> {
        let fields = [
            ("min_p", self.min_p, 0.0),
            ("presence_penalty", self.presence_penalty, 0.0),
            ("frequency_penalty", self.frequency_penalty, 0.0),
            ("repetition_penalty", self.repetition_penalty, 1.0),
        ];
        for (name, value, neutral) in fields {
            // NaN is rejected too: `!=` is true for it.
            if value.is_some_and(|value| value != neutral) {
                return Err(ServeError::Http(format!(
                    "{name}: type JSON number, unsupported value"
                )));
            }
        }
        Ok(())
    }

    /// Does the SSE stream end with a usage chunk?
    pub(super) fn include_usage(&self) -> bool {
        self.stream
            && self
                .stream_options
                .as_ref()
                .and_then(|options| options.get("include_usage"))
                .and_then(Value::as_bool)
                == Some(true)
    }

    /// Multiple tool calls allowed?
    pub(super) fn parallel_tool_calls(&self) -> bool {
        self.parallel_tool_calls.unwrap_or(true)
    }

    /// Returns the requested stop strings.
    pub(super) fn stop_texts(&self) -> Vec<String> {
        match &self.stop {
            Some(StopSpec::One(value)) => vec![value.clone()],
            Some(StopSpec::Many(values)) => values.clone(),
            None => Vec::new(),
        }
    }

    /// Returns the requested structured output mode.
    pub(super) fn response_format_mode(&self) -> ServeResult<ResponseFormatMode> {
        let Some(format) = &self.response_format else {
            return Ok(ResponseFormatMode::Text);
        };
        match format.kind.as_str() {
            "text" => Ok(ResponseFormatMode::Text),
            "json_object" => Ok(ResponseFormatMode::JsonObject),
            "json_lines" => Ok(ResponseFormatMode::JsonLines),
            "json_schema" => {
                format.compiled_schema()?;
                Ok(ResponseFormatMode::JsonSchema)
            }
            _ => Err(ServeError::Http(
                "response_format.type: type JSON string invalide".into(),
            )),
        }
    }

    /// Request that a multi-stream batch can serve: valid (otherwise solo returns
    /// its error without loading a model), greedy, free text, non-zero budget
    /// and accepted tools. Streaming is checked separately, as the `stream`
    /// field is not carried by the Anthropic conversion.
    /// Number of alternatives requested per token, `None` without `logprobs`.
    pub(super) fn logprobs_top(&self) -> Option<usize> {
        (self.logprobs == Some(true)).then(|| self.top_logprobs.unwrap_or(0))
    }

    pub(super) fn batchable(&self, max_tokens_cap: usize) -> bool {
        self.validate(max_tokens_cap)
            .is_ok_and(|max_tokens| max_tokens > 0)
            && self.logprobs_top().is_none()
            && self.temperature.unwrap_or(0.0) <= f32::EPSILON
            && matches!(self.response_format_mode(), Ok(ResponseFormatMode::Text))
            && self.active_tools().is_ok()
    }

    /// Derives the effective session key.
    pub(super) fn session_key(&self, header: Option<&str>) -> Option<String> {
        header
            .and_then(normalize_session_key)
            .or_else(|| self.user.as_deref().and_then(normalize_session_key))
            .map(ToString::to_string)
    }
}

/// The name is bounded then escaped to prevent injection into the log.
fn invalid_field(name: &str, value: &Value) -> ServeError {
    let mut field: String = name
        .chars()
        .take(80)
        .flat_map(char::escape_default)
        .collect();
    if name.chars().count() > 80 {
        field.push_str("...");
    }
    let kind = match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    };
    ServeError::Http(format!(
        "{field}: type JSON {kind} invalid or not supported"
    ))
}

fn raw_texts(values: Option<&[Box<RawValue>]>) -> Vec<String> {
    values
        .unwrap_or_default()
        .iter()
        .map(|value| value.get().to_string())
        .collect()
}

pub(super) fn normalize_session_key(value: &str) -> Option<&str> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Structured output mode supported by `serve`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResponseFormatMode {
    /// Comportement texte existant.
    Text,
    /// Root JSON object constrained by the sampler.
    JsonObject,
    /// Root object constrained by a JSON schema.
    JsonSchema,
    /// saragossa NDJSON sequence, one complete root JSON object per line.
    JsonLines,
}

/// Objet `response_format` OpenAI minimal.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct ResponseFormat {
    /// Requested type (`text`, `json_object`, `json_lines`, `json_schema`).
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    json_schema: Option<SchemaFormat>,
    #[serde(skip)]
    compiled: std::sync::OnceLock<std::sync::Arc<saragossa::guided::JsonSchema>>,
}

#[derive(Clone, Debug, Deserialize)]
struct SchemaFormat {
    name: String,
    schema: Value,
    #[serde(default)]
    strict: Option<bool>,
}

impl ResponseFormat {
    pub(super) fn compiled_schema(
        &self,
    ) -> ServeResult<std::sync::Arc<saragossa::guided::JsonSchema>> {
        if let Some(schema) = self.compiled.get() {
            return Ok(std::sync::Arc::clone(schema));
        }
        let format = self
            .json_schema
            .as_ref()
            .ok_or_else(|| ServeError::Http("response_format.json_schema requis".into()))?;
        if format.name.is_empty()
            || format.name.len() > 64
            || !format
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(ServeError::Http(
                "json_schema.name: 1 to 64 alphanumeric characters, _ or - required".into(),
            ));
        }
        // false/absent retain the same guarantee; unsupported schemas never degrade to text.
        let _strict = format.strict;
        let schema = std::sync::Arc::new(
            saragossa::guided::JsonSchema::compile(&format.schema)
                .map_err(|error| ServeError::Http(error.to_string()))?,
        );
        let _ = self.compiled.set(std::sync::Arc::clone(&schema));
        Ok(self.compiled.get().map_or(schema, std::sync::Arc::clone))
    }

    pub(super) fn from_anthropic(config: &Value) -> ServeResult<Self> {
        let object = config
            .as_object()
            .ok_or_else(|| ServeError::Http("output_config: objet requis".into()))?;
        let format = &config["format"];
        if object.keys().any(|key| key != "format")
            || format["type"] != "json_schema"
            || format
                .as_object()
                .is_none_or(|o| o.keys().any(|key| key != "type" && key != "schema"))
        {
            return Err(ServeError::Http(
                "output_config.format: only type=json_schema and schema are supported".into(),
            ));
        }
        let response = Self {
            kind: "json_schema".into(),
            json_schema: Some(SchemaFormat {
                name: "response".into(),
                schema: format["schema"].clone(),
                strict: Some(true),
            }),
            compiled: std::sync::OnceLock::new(),
        };
        response.compiled_schema()?;
        Ok(response)
    }
}

/// Message OpenAI minimal.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct WireMessage {
    /// Anthropic/Responses native order, filled in by the internal conversion.
    #[serde(skip)]
    pub(super) assistant_blocks: Option<Vec<saragossa::chat_template::AssistantBlock>>,
    /// Name of the tool that produced this result.
    #[serde(default)]
    pub(super) name: Option<String>,
    /// Stable identifier of the associated call.
    #[serde(default)]
    pub(super) tool_call_id: Option<String>,
    /// Role of the message.
    pub(super) role: String,
    /// OpenAI content: string or segments.
    #[serde(default)]
    pub(super) content: Option<Value>,
    /// Reasoning of a past assistant turn.
    #[serde(default)]
    pub(super) reasoning_content: Option<String>,
    /// Tool calls of a past assistant turn.
    #[serde(default)]
    pub(super) tool_calls: Option<Vec<Box<RawValue>>>,
    /// Legacy OpenAI function call, retained for capability rejection.
    #[serde(default)]
    pub(super) function_call: Option<Value>,
}

impl WireMessage {
    pub(super) fn content_text(&self) -> String {
        match &self.content {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(text_part)
                .collect::<Vec<_>>()
                .join(""),
            Some(Value::Null) | None => String::new(),
            Some(other) => canonical_json::to_string(other),
        }
    }
}

fn text_part(value: &Value) -> Option<String> {
    if let Some(text) = value.as_str() {
        return Some(text.to_string());
    }
    let object = value.as_object()?;
    match object.get("type").and_then(Value::as_str) {
        Some("text") | Some("input_text") => object
            .get("text")
            .and_then(Value::as_str)
            .map(ToString::to_string),
        _ => None,
    }
}

fn contains_vision_media(value: &Value) -> bool {
    match value {
        Value::Array(parts) => parts.iter().any(contains_vision_media),
        Value::Object(part) => {
            matches!(
                part.get("type").and_then(Value::as_str),
                Some("image" | "image_url" | "input_image" | "video" | "video_url" | "input_video")
            ) || ["image_url", "video_url"]
                .iter()
                .any(|key| part.contains_key(*key))
                || part.get("text").is_some_and(contains_vision_media)
        }
        Value::String(text) => text.contains("<|image_pad|>") || text.contains("<|video_pad|>"),
        _ => false,
    }
}

/// Champ `stop` OpenAI.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum StopSpec {
    /// A single stop string.
    One(String),
    /// Several stop strings.
    Many(Vec<String>),
}

/// `/v1/models` response.
#[derive(Debug, Serialize)]
pub(super) struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelInfo>,
}

impl ModelsResponse {
    /// Builds the models response from the exposed identifiers.
    pub(super) fn from_ids(ids: &[String]) -> Self {
        Self {
            object: "list",
            data: ids.iter().map(ModelInfo::new).collect(),
        }
    }
}

/// `/health` response.
///
/// Status only, on purpose: the model list lives behind the bearer
/// (`/v1/models`), so the health-check auth exemption must leak nothing.
#[derive(Debug, Serialize)]
pub(super) struct HealthResponse {
    status: &'static str,
}

impl HealthResponse {
    /// Builds the nominal health response.
    pub(super) fn ok() -> Self {
        Self { status: "ok" }
    }
}

/// OpenAI model entry.
#[derive(Clone, Debug, Serialize)]
pub(super) struct ModelInfo {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

impl ModelInfo {
    /// Builds a model entry.
    pub(super) fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            object: "model",
            created: created_now(),
            owned_by: "reti",
        }
    }
}

/// Usage OpenAI.
#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

impl Usage {
    /// Construit un usage token.
    pub(super) fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }

    /// Returns the input tokens.
    pub(super) fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// Returns the output tokens.
    pub(super) fn completion_tokens(&self) -> usize {
        self.completion_tokens
    }
}

/// Non-streaming response.
#[derive(Debug, Serialize)]
pub(super) struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
}

impl ChatCompletionResponse {
    /// Builds a complete response.
    pub(super) fn new(
        model: &str,
        message: AssistantMessage,
        finish_reason: &str,
        usage: Usage,
    ) -> Self {
        Self {
            id: response_id("chatcmpl"),
            object: "chat.completion",
            created: created_now(),
            model: model.to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: Some(message),
                delta: None,
                logprobs: None,
                finish_reason: Some(finish_reason.to_string()),
            }],
            usage,
        }
    }

    /// Adds `choices[0].logprobs` when the request asked for them.
    pub(super) fn with_logprobs(mut self, logprobs: Option<Vec<LogprobEntry>>) -> Self {
        if let (Some(content), Some(choice)) = (logprobs, self.choices.first_mut()) {
            choice.logprobs = Some(ChoiceLogprobs {
                content,
                refusal: None,
            });
        }
        self
    }
}

/// OpenAI `logprobs.content[]` entry (chat and Responses).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct LogprobEntry {
    /// Token text; non-UTF-8 bytes escaped as `\\xNN`.
    pub(crate) token: String,
    /// Log-probability of the token under the model.
    pub(crate) logprob: f32,
    /// Raw UTF-8 bytes of the token.
    pub(crate) bytes: Vec<u8>,
    /// Most probable alternatives, sorted.
    pub(crate) top_logprobs: Vec<TopLogprob>,
}

/// Alternative `top_logprobs[]` d'OpenAI.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct TopLogprob {
    /// Token text.
    pub(crate) token: String,
    /// Log-probability of the token under the model.
    pub(crate) logprob: f32,
    /// Raw UTF-8 bytes of the token.
    pub(crate) bytes: Vec<u8>,
}

#[derive(Debug, Serialize)]
struct ChoiceLogprobs {
    content: Vec<LogprobEntry>,
    refusal: Option<Vec<LogprobEntry>>,
}

/// Assistant message of a non-streaming response.
#[derive(Debug, Serialize)]
pub(super) struct AssistantMessage {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ToolCall>,
}

impl AssistantMessage {
    /// Text-only message.
    pub(super) fn text(content: String) -> Self {
        Self::new(Some(content), None, Vec::new())
    }

    /// Full message: `content` is `null` when only tool calls
    /// were produced, as in the OpenAI API.
    pub(super) fn new(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: "assistant",
            content,
            reasoning_content,
            tool_calls,
        }
    }
}

/// Appel d'outil OpenAI (`tool_calls[]`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct ToolCall {
    /// Position of the call, present in streamed deltas only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) index: Option<usize>,
    /// Identifier of the call, reused by the reply `tool` message.
    pub(super) id: String,
    /// Toujours `function`.
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    /// Function called.
    pub(super) function: ToolCallFunction,
}

/// Fonction d'un appel d'outil OpenAI.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct ToolCallFunction {
    /// Name of the function.
    pub(super) name: String,
    /// Arguments serialized as JSON (object).
    pub(super) arguments: String,
}

#[derive(Debug, Serialize)]
struct ChatChoice {
    index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<AssistantMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    delta: Option<DeltaMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChoiceLogprobs>,
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Serialize)]
struct DeltaMessage {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
}

/// Chunk SSE OpenAI.
#[derive(Debug, Serialize)]
pub(super) struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Option<Usage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<serde_json::Value>,
}

impl ChatCompletionChunk {
    /// Distinct identifier per stream within this process (atomic counter),
    /// shared by all its chunks, even for streams opened concurrently.
    pub(super) fn stream_id() -> String {
        response_id("chatcmpl")
    }

    /// Applies the stream's common metadata to the chunk.
    pub(super) fn with_identity(mut self, id: &str, created: u64) -> Self {
        id.clone_into(&mut self.id);
        self.created = created;
        self
    }

    /// Final diagnostics are available only after decoding ends.
    pub(super) fn with_timings(mut self, timings: serde_json::Value) -> Self {
        self.timings = Some(timings);
        self
    }

    /// Includes `usage: null` on intermediate chunks when requested.
    pub(super) fn with_usage_option(mut self, include_usage: bool) -> Self {
        if include_usage && self.usage.is_none() {
            self.usage = Some(None);
        }
        self
    }

    /// Builds the final usage chunk (`stream_options.include_usage`).
    pub(super) fn usage(model: &str, usage: Usage) -> Self {
        Self {
            id: response_id("chatcmpl"),
            object: "chat.completion.chunk",
            created: created_now(),
            model: model.to_string(),
            choices: Vec::new(),
            usage: Some(Some(usage)),
            timings: None,
        }
    }

    /// Carries the logprobs of this delta's tokens (`choices[0].logprobs`);
    /// without entries, the chunk is left unchanged.
    pub(super) fn with_logprobs(mut self, content: Vec<LogprobEntry>) -> Self {
        if let Some(choice) = self.choices.first_mut().filter(|_| !content.is_empty()) {
            choice.logprobs = Some(ChoiceLogprobs {
                content,
                refusal: None,
            });
        }
        self
    }

    /// Builds the initial role chunk.
    pub(super) fn role(model: &str) -> Self {
        Self::chunk(
            model,
            DeltaMessage {
                role: Some("assistant"),
                ..DeltaMessage::default()
            },
            None,
        )
    }

    /// Construit un chunk de contenu.
    pub(super) fn content(model: &str, content: String) -> Self {
        Self::chunk(
            model,
            DeltaMessage {
                content: Some(content),
                ..DeltaMessage::default()
            },
            None,
        )
    }

    /// Construit un chunk de raisonnement.
    pub(super) fn reasoning(model: &str, reasoning: String) -> Self {
        Self::chunk(
            model,
            DeltaMessage {
                reasoning_content: Some(reasoning),
                ..DeltaMessage::default()
            },
            None,
        )
    }

    /// Construit un chunk portant un appel d'outil complet.
    pub(super) fn tool_call(model: &str, call: ToolCall) -> Self {
        Self::chunk(
            model,
            DeltaMessage {
                tool_calls: Some(vec![call]),
                ..DeltaMessage::default()
            },
            None,
        )
    }

    /// Builds the final chunk.
    pub(super) fn done(model: &str, finish_reason: &str) -> Self {
        Self {
            id: response_id("chatcmpl"),
            object: "chat.completion.chunk",
            created: created_now(),
            model: model.to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: None,
                delta: Some(DeltaMessage::default()),
                logprobs: None,
                finish_reason: Some(finish_reason.to_string()),
            }],
            usage: None,
            timings: None,
        }
    }

    fn chunk(model: &str, delta: DeltaMessage, finish_reason: Option<String>) -> Self {
        Self {
            id: response_id("chatcmpl"),
            object: "chat.completion.chunk",
            created: created_now(),
            model: model.to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: None,
                delta: Some(delta),
                logprobs: None,
                finish_reason,
            }],
            usage: None,
            timings: None,
        }
    }
}

/// Terminal error event for OpenAI streaming.
#[derive(Debug, Serialize)]
pub(super) struct StreamErrorEvent<'a> {
    error: StreamErrorPayload<'a>,
}

impl<'a> StreamErrorEvent<'a> {
    /// Builds a terminal SSE error.
    pub(super) fn new(message: &'a str, error_type: &'a str) -> Self {
        Self {
            error: StreamErrorPayload {
                message,
                kind: error_type,
            },
        }
    }
}

#[derive(Debug, Serialize)]
struct StreamErrorPayload<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    kind: &'a str,
}

/// Serializes to JSON bytes.
pub(super) fn json_bytes<T: Serialize>(value: &T) -> ServeResult<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| ServeError::json("response serialization", e))
}

/// Serializes an SSE chunk.
pub(super) fn sse_event<T: Serialize>(value: &T) -> ServeResult<Vec<u8>> {
    let mut bytes = b"data: ".to_vec();
    bytes.extend(json_bytes(value)?);
    bytes.extend_from_slice(b"\n\n");
    Ok(bytes)
}

/// Returns the final SSE event.
pub(super) fn sse_done() -> Vec<u8> {
    b"data: [DONE]\n\n".to_vec()
}

pub(super) fn created_now() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_secs(),
        Err(_) => 0,
    }
}

pub(super) fn response_id(prefix: &str) -> String {
    static EPOCH: OnceLock<u128> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // A single clock read for the process prefix; the counter
    // guarantees uniqueness even if the clock goes backwards between two requests.
    let epoch = EPOCH.get_or_init(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    });
    let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{epoch}-{sequence}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_media_before_loading_or_flattening_content() {
        for kind in [
            "image",
            "image_url",
            "input_image",
            "video",
            "video_url",
            "input_video",
        ] {
            let value = serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "describe"}, {"type": kind}
                ]}]
            });
            let request: ChatCompletionRequest =
                serde_json::from_value(value).expect("invariant: valid synthetic request");
            let error = request.validate(512).expect_err("unsupported media");
            #[cfg(feature = "vision")]
            assert!(matches!(error, ServeError::InvalidParameter { .. }));
            #[cfg(not(feature = "vision"))]
            assert!(matches!(error, ServeError::NotImplementedParameter { .. }));
        }
    }

    #[test]
    fn omitted_max_tokens_uses_shared_generation_default() {
        let request: ChatCompletionRequest = serde_json::from_str(r#"{"model":"m","messages":[]}"#)
            .expect("invariant: valid request");
        assert_eq!(request.max_tokens(), crate::DEFAULT_MAX_TOKENS);
        assert_eq!(request.max_tokens(), 512);
    }

    #[test]
    fn refuses_media_markers_in_text_content() {
        for content in [
            serde_json::json!("<|image_pad|>"),
            serde_json::json!([
                {"type": "text", "text": "<|video_pad|>"}
            ]),
        ] {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": content}]
            }))
            .expect("invariant: valid synthetic request");
            assert!(request.validate(512).is_err());
        }
    }

    #[test]
    fn stream_ids_are_unique_across_threads() {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    (0..128)
                        .map(|_| ChatCompletionChunk::stream_id())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let ids: std::collections::HashSet<_> = handles
            .into_iter()
            .flat_map(|h| h.join().expect("invariant: generation does not fail"))
            .collect();
        assert_eq!(ids.len(), 1024);
    }

    #[test]
    fn validation_errors_hide_values_and_escape_keys() {
        for field in ["seed", "temperature", "model", "messages"] {
            let mut input = serde_json::json!({"model":"m", "messages":[]});
            input[field] = serde_json::json!({"private":"SECRET"});
            let err = ChatCompletionRequest::parse(input.to_string().as_bytes())
                .expect_err("invariant: type invalide")
                .to_string();
            assert!(err.contains(field) && err.contains("object"));
            assert!(!err.contains("SECRET") && !err.contains("private"));
        }
        for field in [
            "enable_thinking".to_string(),
            format!("bad\n{}", "x".repeat(200)),
        ] {
            let input = serde_json::json!({"model":"m", "messages":[],
                "chat_template_kwargs": {field: "SECRET"}});
            let err = ChatCompletionRequest::parse(input.to_string().as_bytes())
                .expect("invariant: valid JSON")
                .validate(1024)
                .expect_err("invariant: argument rejected")
                .to_string();
            assert!(!err.contains("SECRET") && !err.contains('\n'));
            assert!(err.len() < 200 && err.contains("string"));
        }
    }

    #[test]
    fn logprobs_bounds_and_wire_shape() {
        let parse = |body: serde_json::Value| -> ChatCompletionRequest {
            serde_json::from_value(body).expect("invariant: test request")
        };
        let base = serde_json::json!({"model":"m","messages":[]});
        let with = |fields: serde_json::Value| {
            let mut body = base.clone();
            for (key, value) in fields.as_object().expect("objet") {
                body[key] = value.clone();
            }
            parse(body)
        };
        assert_eq!(with(serde_json::json!({})).logprobs_top(), None);
        let ok = with(serde_json::json!({"logprobs":true,"top_logprobs":20}));
        assert!(ok.validate(1024).is_ok());
        assert_eq!(ok.logprobs_top(), Some(20));
        assert!(!ok.batchable(1024), "logprobs hors lot");
        assert_eq!(
            with(serde_json::json!({"logprobs":true})).logprobs_top(),
            Some(0)
        );
        for bad in [
            serde_json::json!({"logprobs":true,"top_logprobs":21}),
            serde_json::json!({"top_logprobs":2}),
            serde_json::json!({"logprobs":false,"top_logprobs":2}),
        ] {
            let error = with(bad).validate(1024).expect_err("invariant: refus");
            assert!(matches!(
                error,
                ServeError::InvalidParameter {
                    param: "top_logprobs",
                    ..
                }
            ));
        }
        assert!(
            serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
                "model":"m","messages":[],"logprobs":true,"top_logprobs":-1
            }))
            .is_err()
        );
        let entry = LogprobEntry {
            token: "a".into(),
            logprob: -1.0,
            bytes: vec![97],
            top_logprobs: vec![TopLogprob {
                token: "a".into(),
                logprob: -1.0,
                bytes: vec![97],
            }],
        };
        let response = serde_json::to_value(
            ChatCompletionResponse::new(
                "m",
                AssistantMessage::text("a".into()),
                "stop",
                Usage::new(1, 1),
            )
            .with_logprobs(Some(vec![entry])),
        )
        .expect("invariant: JSON");
        assert_eq!(
            response["choices"][0]["logprobs"],
            serde_json::json!({"content":[{"token":"a","logprob":-1.0,"bytes":[97],
                "top_logprobs":[{"token":"a","logprob":-1.0,"bytes":[97]}]}],"refusal":null})
        );
        let plain = serde_json::to_value(ChatCompletionResponse::new(
            "m",
            AssistantMessage::text("a".into()),
            "stop",
            Usage::new(1, 1),
        ))
        .expect("invariant: JSON");
        assert!(
            plain["choices"][0].get("logprobs").is_none(),
            "output unchanged"
        );
    }

    #[test]
    fn validate_bounds_stop_sequences() {
        let request = |stop: serde_json::Value| -> ChatCompletionRequest {
            serde_json::from_value(serde_json::json!({
                "model": "m", "messages": [], "stop": stop
            }))
            .expect("invariant: valid test request")
        };

        assert!(request(serde_json::json!(["a", "b"]))
            .validate(1024)
            .is_ok());
        let many = request(serde_json::json!(vec![""; 17])).validate(1024);
        assert!(matches!(many, Err(ServeError::Http(message)) if message.contains("at most 16")));
        let long = request(serde_json::json!("x".repeat(1025))).validate(1024);
        assert!(matches!(long, Err(ServeError::Http(_))));
    }

    #[test]
    fn request_accepts_string_stop() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"reti-35b","messages":[],"stop":"\n\n","max_tokens":4}"#,
        )
        .expect("invariant: valid JSON");

        assert_eq!(req.stop_texts(), vec!["\n\n".to_string()]);
        assert_eq!(req.max_tokens(), 4);
        assert_eq!(
            req.max_tokens_capped(4)
                .expect("invariant: max_tokens sous plafond"),
            4
        );
    }

    #[test]
    fn request_reads_seed() {
        let parse = |json: &str| -> ChatCompletionRequest {
            serde_json::from_str(json).expect("invariant: valid JSON")
        };

        assert_eq!(
            parse(r#"{"model":"m","messages":[],"seed":42}"#).seed,
            Some(42)
        );
        assert_eq!(parse(r#"{"model":"m","messages":[]}"#).seed, None);
        for (seed, expected) in [
            ("-1", u64::MAX),
            ("0", 0),
            ("9223372036854775807", i64::MAX as u64),
            ("null", 0),
        ] {
            let req = parse(&format!(r#"{{"model":"m","messages":[],"seed":{seed}}}"#));
            assert_eq!(req.sampler_seed(), expected);
        }
        assert_eq!(parse(r#"{"model":"m","messages":[]}"#).sampler_seed(), 0);
        assert!(serde_json::from_str::<ChatCompletionRequest>(
            r#"{"model":"m","messages":[],"seed":1.5}"#
        )
        .is_err());
    }

    #[test]
    fn olala_default_effort_opens_analysis_on_the_wire() {
        let wire = br#"{"model":"olala","messages":[{"role":"user","content":"42"}],"temperature":0,"seed":0,"stream":false,"max_tokens":1024}"#;
        let request = ChatCompletionRequest::parse(wire).expect("valid v4 request");
        request.validate(1024).expect("default reasoning");
        let rendered = saragossa::chat_template::render_olala_chat(
            &request.template_messages(),
            &[],
            true,
            request.olala_reasoning_effort().expect("effort"),
        );
        assert!(rendered.contains("Reasoning effort: medium\n"));
        assert!(rendered.ends_with("<|im_start|>assistant<|channel_start|>analysis<|content|>"));
    }

    #[test]
    fn olala_disabled_effort_closes_analysis_on_the_wire() {
        for kwargs in [
            r#"{"reasoning_effort":"none"}"#,
            r#"{"enable_thinking":false}"#,
        ] {
            let wire = format!(
                r#"{{"model":"olala","messages":[{{"role":"user","content":"42"}}],"chat_template_kwargs":{kwargs}}}"#
            );
            let request = ChatCompletionRequest::parse(wire.as_bytes()).expect("valid request");
            request.validate(1024).expect("disabled reasoning");
            assert_eq!(
                request.enable_thinking().is_err(),
                kwargs.contains("reasoning_effort")
            );
            let rendered = saragossa::chat_template::render_olala_chat(
                &request.template_messages(),
                &[],
                true,
                request.olala_reasoning_effort().expect("effort"),
            );
            assert!(rendered.contains("Reasoning effort: none\n"));
            assert!(rendered.ends_with(
                "<|im_start|>assistant<|channel_start|>analysis<|content|><|channel_end|>"
            ));
        }
    }

    #[test]
    fn chat_template_kwargs_validates_only_disabled_thinking() {
        let parse = |kwargs: &str| -> ChatCompletionRequest {
            serde_json::from_str(&format!(
                r#"{{"model":"m","messages":[],"chat_template_kwargs":{kwargs}}}"#
            ))
            .expect("invariant: valid JSON")
        };

        assert_eq!(
            parse(r#"{"enable_thinking":false}"#).enable_thinking().ok(),
            Some(Some(false))
        );
        assert_eq!(
            parse(r#"{"enable_thinking":true}"#).enable_thinking().ok(),
            Some(Some(true))
        );
        assert!(parse(r#"{"enable_thinking":false}"#).validate(1024).is_ok());
        assert!(matches!(
            parse(r#"{"enable_thinking":true}"#).validate(1024),
            Err(ServeError::Http(_))
        ));
        assert_eq!(parse("{}").enable_thinking().ok(), Some(None));
        for refused in [
            r#"{"enable_thinking":"no"}"#,
            r#"{"reasoning_effort":"low"}"#,
            r#"{"reasoning_effort":false}"#,
            r#"{"reasoning_effort":"none","enable_thinking":true}"#,
            r#"{"reasoning_effort":"none","extra":0}"#,
        ] {
            assert!(parse(refused).validate(1024).is_err(), "{refused}");
        }
    }

    #[test]
    fn unsupported_sampling_accepts_only_neutral_values() {
        let validate = |fields: &str| {
            serde_json::from_str::<ChatCompletionRequest>(&format!(
                r#"{{"model":"m","messages":[]{fields}}}"#
            ))
            .expect("invariant: valid JSON")
            .validate(1024)
        };

        assert!(validate("").is_ok());
        assert!(validate(
            r#","min_p":0,"presence_penalty":0.0,"frequency_penalty":0,"repetition_penalty":1"#
        )
        .is_ok());
        for refused in [
            r#","min_p":0.05"#,
            r#","presence_penalty":0.5"#,
            r#","frequency_penalty":-1"#,
            r#","repetition_penalty":1.1"#,
            r#","repetition_penalty":0"#,
        ] {
            assert!(
                matches!(validate(refused), Err(ServeError::Http(_))),
                "{refused}"
            );
        }
    }

    #[test]
    fn request_rejects_tokens_above_cap() {
        let req: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"reti-35b","messages":[],"max_tokens":4097}"#)
                .expect("invariant: valid JSON");

        let error = req
            .max_tokens_capped(4096)
            .expect_err("invariant: cap exceeded");
        assert!(error.to_string().contains("server cap 4096"));
    }

    #[test]
    fn json_content_fallback_keeps_main_sorted_bytes() {
        for content in [
            r#"{"z":[{"z":2,"a":1}],"a":0}"#,
            r#"{"a":0,"z":[{"a":1,"z":2}]}"#,
        ] {
            let body =
                format!(r#"{{"model":"m","messages":[{{"role":"user","content":{content}}}]}}"#);
            let request =
                ChatCompletionRequest::parse(body.as_bytes()).expect("invariant: valid request");
            assert_eq!(
                request.template_messages()[0].content.as_deref(),
                Some(r#"{"a":0,"z":[{"a":1,"z":2}]}"#)
            );
        }
    }

    #[test]
    fn request_extracts_segmented_text() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"reti-35b","messages":[{"role":"user","content":[{"type":"text","text":"bon"},{"type":"text","text":"jour"}]}]}"#,
        )
        .expect("invariant: valid JSON");

        let messages = req.template_messages();
        assert_eq!(messages[0].content.as_deref(), Some("bonjour"));
    }

    #[test]
    fn request_accepts_json_lines_response_format() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"reti-35b","messages":[],"response_format":{"type":"json_lines"}}"#,
        )
        .expect("invariant: valid JSON");

        assert_eq!(
            req.response_format_mode()
                .expect("invariant: json_lines supported"),
            ResponseFormatMode::JsonLines
        );
    }

    #[test]
    fn request_accepts_user_as_session_fallback() {
        let req: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"reti-35b","messages":[],"user":" agent-a "}"#)
                .expect("invariant: valid JSON");

        assert_eq!(req.session_key(None).as_deref(), Some("agent-a"));
    }

    #[test]
    fn request_session_header_overrides_user() {
        let req: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"reti-35b","messages":[],"user":"agent-a"}"#)
                .expect("invariant: valid JSON");

        assert_eq!(req.session_key(Some("agent-b")).as_deref(), Some("agent-b"));
    }

    #[test]
    fn request_carries_tools_reasoning_and_tool_calls_to_template() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"flint","tools":[{"type":"function","function":{"name":"heure"}}],
                "messages":[{"role":"assistant","content":null,"reasoning_content":"r",
                "tool_calls":[{"id":"c0","type":"function","function":{"name":"heure","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c0","content":"12:00"}]}"#,
        )
        .expect("invariant: valid JSON");

        let messages = req.template_messages();
        let tools = req.active_tools().expect("invariant: tool_choice absent");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].value["function"]["name"], "heure");
        assert!(tools[0].json.starts_with(r#"{"type":"function""#));
        assert_eq!(messages[0].reasoning_content.as_deref(), Some("r"));
        assert!(messages[0].tool_calls[0].starts_with(r#"{"id":"c0""#));
    }

    #[test]
    fn tool_choice_selects_or_refuses_tools() {
        let request = |choice: &str| -> ChatCompletionRequest {
            serde_json::from_str(&format!(
                r#"{{"model":"flint","messages":[],"tools":[{{"name":"heure"}}],"tool_choice":{choice}}}"#
            ))
            .expect("invariant: valid JSON")
        };

        assert_eq!(
            request(r#""auto""#).active_tools().map(<[_]>::len).ok(),
            Some(1)
        );
        assert_eq!(request("null").active_tools().map(<[_]>::len).ok(), Some(1));
        assert_eq!(
            request(r#""none""#).active_tools().map(<[_]>::len).ok(),
            Some(0)
        );
        for refused in [
            r#""required""#,
            r#"{"type":"function","function":{"name":"heure"}}"#,
            r#""autre""#,
        ] {
            assert!(request(refused).active_tools().is_err(), "{refused}");
        }
        assert!(request(r#""auto""#).parallel_tool_calls());
    }

    #[test]
    fn tool_call_message_serializes_null_content() {
        let call = ToolCall {
            index: None,
            id: "c0".to_string(),
            kind: "function",
            function: ToolCallFunction {
                name: "heure".to_string(),
                arguments: "{}".to_string(),
            },
        };
        let message = AssistantMessage::new(None, Some("r".to_string()), vec![call]);
        let value: Value =
            serde_json::from_slice(&json_bytes(&message).expect("invariant: message serializable"))
                .expect("invariant: JSON");

        assert_eq!(value["content"], Value::Null);
        assert_eq!(value["reasoning_content"], "r");
        assert_eq!(value["tool_calls"][0]["type"], "function");
        assert_eq!(value["tool_calls"][0]["function"]["arguments"], "{}");
        assert!(value["tool_calls"][0].get("index").is_none());
    }

    #[test]
    fn chunk_serializes_openai_shape() {
        let bytes = json_bytes(&ChatCompletionChunk::content(
            "reti-35b",
            "salut".to_string(),
        ))
        .expect("invariant: chunk serializable");
        let value: Value =
            serde_json::from_slice(&bytes).expect("invariant: serialized chunk JSON");

        assert_eq!(value["object"], "chat.completion.chunk");
        assert_eq!(value["choices"][0]["delta"]["content"], "salut");
    }

    #[test]
    fn stream_error_event_serializes_openai_error_shape() {
        let bytes = sse_event(&StreamErrorEvent::new(
            "json incomplet (max_tokens)",
            "incomplete_json",
        ))
        .expect("invariant: SSE error serializable");
        let text = String::from_utf8(bytes).expect("invariant: SSE UTF-8");
        let data = text
            .strip_prefix("data: ")
            .and_then(|value| value.strip_suffix("\n\n"))
            .expect("invariant: frame SSE data");
        let value: Value = serde_json::from_str(data).expect("invariant: data JSON");

        assert_eq!(value["error"]["type"], "incomplete_json");
        assert!(value["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("max_tokens")));
    }
}

#[cfg(test)]
mod logit_bias_tests {
    use super::*;

    #[test]
    fn neutral_logit_bias_preserves_validation() {
        for suffix in ["", ", \"logit_bias\":null", ", \"logit_bias\":{}"] {
            let body = format!(r#"{{"model":"m", "messages":[], "max_tokens":1{suffix}}}"#);
            let request =
                ChatCompletionRequest::parse(body.as_bytes()).expect("invariant: valid JSON");
            assert_eq!(request.validate(1).expect("invariant: no bias"), 1);
        }
    }

    #[test]
    fn nonempty_or_invalid_logit_bias_is_rejected() {
        for bias in [r#"{"42":-100}"#, r#"{"42":0}"#, "false", "[]", "0", r#""""#] {
            let body =
                format!(r#"{{"model":"m", "messages":[], "max_tokens":1, "logit_bias":{bias}}}"#);
            let request =
                ChatCompletionRequest::parse(body.as_bytes()).expect("invariant: valid JSON");
            assert!(matches!(
                request.validate(1),
                Err(ServeError::InvalidParameter {
                    param: "logit_bias",
                    ..
                })
            ));
        }
    }
}

#[cfg(test)]
mod schema_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn schema_cache_and_strict_modes() {
        for strict in [Value::Null, json!(true), json!(false)] {
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "model":"test", "messages":[], "response_format":{"type":"json_schema", "json_schema":{
                    "name":"weather", "strict":strict, "schema":{"type":"object"}
                }}
            })).expect("request");
            assert_eq!(
                request.response_format_mode().expect("mode"),
                ResponseFormatMode::JsonSchema
            );
            let format = request.response_format.as_ref().expect("format");
            assert!(std::sync::Arc::ptr_eq(
                &format.compiled_schema().expect("schema"),
                &format.compiled_schema().expect("cached")
            ));
            assert!(!request.batchable(256));
        }
    }

    #[test]
    fn anthropic_schema_conversion_and_invalid_config() {
        let format = ResponseFormat::from_anthropic(
            &json!({"format":{"type":"json_schema", "schema":{"type":"object"}}}),
        )
        .expect("format");
        assert!(format.compiled_schema().is_ok());
        for config in [
            json!({}),
            json!({"format":{"type":"text"}}),
            json!({"format":{"type":"json_schema", "schema":{"type":"object", "pattern":".*"}}}),
            json!({"format":{"type":"json_schema", "schema":{"type":"object"}}, "effort":"high"}),
        ] {
            assert!(ResponseFormat::from_anthropic(&config).is_err());
        }
    }
}
