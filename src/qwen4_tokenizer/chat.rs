use super::{Qwen4Error, Qwen4Tokenizer, Result, UnsupportedFeature};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Reasoning effort values accepted by the Python Qwen4 encoder.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Xhigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    fn instruction(self) -> &'static str {
        match self {
            Self::Xhigh => "Reasoning effort is set to xhigh.",
            Self::High => "Reasoning effort is set to high.",
            Self::Low => "Reasoning effort is set to low.",
            Self::Off => "Reasoning effort is set to off.",
        }
    }
}

/// Defaults match `Qwen4ChatEncoder.encode`, including no generation prefix.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
        }
    }
}

impl ChatOptions {
    fn effective_effort(&self) -> Result<ReasoningEffort> {
        let effort = self
            .reasoning_effort
            .unwrap_or(if self.enable_thinking == Some(false) {
                ReasoningEffort::Off
            } else {
                ReasoningEffort::High
            });
        if self
            .enable_thinking
            .is_some_and(|enabled| enabled == (effort == ReasoningEffort::Off))
        {
            return Err(Qwen4Error::InvalidData(
                "conflicting thinking controls".into(),
            ));
        }
        Ok(effort)
    }
}

/// An independent tokenization boundary; data never enables special splitting.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

/// Text-only subset of the checkpoint's Python chat encoder.
///
/// Accepts OpenAI JSON messages with string/null content or lists of strings and
/// text parts. `developer` is a system turn. Tools, calls, tool results and media
/// return typed unsupported errors. Reasoning accepts the same text forms.
pub struct Qwen4ChatEncoder<'a> {
    tokenizer: &'a Qwen4Tokenizer,
}

impl<'a> Qwen4ChatEncoder<'a> {
    #[must_use]
    pub fn new(tokenizer: &'a Qwen4Tokenizer) -> Self {
        Self { tokenizer }
    }

    /// Builds the exact segment boundaries used by the Python text protocol.
    ///
    /// # Errors
    /// Rejects unsupported capabilities, malformed text parts and conflicting controls.
    pub fn encode(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: &ChatOptions,
    ) -> Result<Vec<EncodeSegment>> {
        if tools.is_some_and(|tools| !tools.is_empty()) {
            return Err(Qwen4Error::Unsupported(UnsupportedFeature::Tools));
        }
        let effort = options.effective_effort()?;
        let last_user = messages
            .iter()
            .rposition(|message| message["role"] == "user");
        let mut segments = Vec::new();
        push(&mut segments, "<|im_start|>system\n", true);
        push(&mut segments, effort.instruction(), false);
        push(&mut segments, "<|im_end|>\n", true);
        for (index, message) in messages.iter().enumerate() {
            if has_calls(message) {
                return Err(Qwen4Error::Unsupported(UnsupportedFeature::ToolCalls));
            }
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .ok_or_else(|| Qwen4Error::InvalidData("message needs a string role".into()))?;
            let role = if role == "developer" { "system" } else { role };
            match role {
                "system" | "user" | "assistant" => {}
                "tool" => return Err(Qwen4Error::Unsupported(UnsupportedFeature::ToolMessages)),
                other => {
                    return Err(Qwen4Error::Unsupported(UnsupportedFeature::Role(
                        other.into(),
                    )))
                }
            }
            push(&mut segments, &format!("<|im_start|>{role}\n"), true);
            let mut content = content_segments(message.get("content"))?;
            if role == "assistant" {
                trim_content(&mut content);
                // Explicit reasoning_content (even null) takes precedence over reasoning.
                let reasoning = message
                    .get("reasoning_content")
                    .or_else(|| message.get("reasoning"));
                let reasoning =
                    if !options.preserve_thinking && last_user.is_some_and(|last| index < last) {
                        String::new()
                    } else {
                        reasoning_text(reasoning)?
                    };
                push(&mut segments, "<think>", true);
                push(
                    &mut segments,
                    reasoning.trim_matches(python_whitespace),
                    false,
                );
                push(&mut segments, "</think>", true);
                segments.extend(content);
                // The Python encoder keeps these as two separate segments.
                push(&mut segments, "<|im_end|>", true);
                push(&mut segments, "\n", true);
            } else {
                segments.extend(content);
                push(&mut segments, "<|im_end|>\n", true);
            }
        }
        if options.add_generation_prompt {
            push(&mut segments, "<|im_start|>assistant\n", true);
            push(&mut segments, "<think>", true);
            if effort == ReasoningEffort::Off {
                push(&mut segments, "</think>", true);
            }
        }
        Ok(segments)
    }

    /// Tokenizes segments independently, preserving data/control boundaries.
    ///
    /// # Errors
    /// Propagates tokenization errors.
    pub fn to_tokens(&self, segments: &[EncodeSegment]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for segment in segments {
            ids.extend(
                self.tokenizer
                    .tokenize_segment(&segment.text, segment.allow_special)?,
            );
        }
        Ok(ids)
    }

    /// Renders and encodes a conversation, with optional generation prefix.
    ///
    /// # Errors
    /// Propagates chat validation and tokenization errors.
    pub fn render_tokens(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: &ChatOptions,
    ) -> Result<Vec<u32>> {
        self.to_tokens(&self.encode(messages, tools, options)?)
    }

    /// Debug rendering only: do not flatten segments for inference tokenization.
    ///
    /// # Errors
    /// Propagates chat validation errors.
    pub fn render_string(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: &ChatOptions,
    ) -> Result<String> {
        Ok(self
            .encode(messages, tools, options)?
            .into_iter()
            .map(|segment| segment.text)
            .collect())
    }
}

fn has_calls(message: &Value) -> bool {
    message
        .get("tool_calls")
        .is_some_and(|value| !value.is_null() && !value.as_array().is_some_and(Vec::is_empty))
        || message
            .get("function_call")
            .is_some_and(|value| !value.is_null())
}

fn push(segments: &mut Vec<EncodeSegment>, text: &str, allow_special: bool) {
    if !text.is_empty() {
        segments.push(EncodeSegment {
            text: text.into(),
            allow_special,
        });
    }
}

fn content_segments(content: Option<&Value>) -> Result<Vec<EncodeSegment>> {
    let mut segments = Vec::new();
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => push(&mut segments, text, false),
        Some(Value::Array(parts)) => {
            for part in parts {
                let text = if let Some(text) = part.as_str() {
                    text
                } else if part["type"] == "text" {
                    part.get("text").map_or(Ok(""), |text| {
                        text.as_str().ok_or_else(|| {
                            Qwen4Error::InvalidData("text part needs a string".into())
                        })
                    })?
                } else {
                    return Err(Qwen4Error::Unsupported(UnsupportedFeature::Content(
                        "only text parts are supported".into(),
                    )));
                };
                push(&mut segments, text, false);
            }
        }
        Some(_) => {
            return Err(Qwen4Error::Unsupported(UnsupportedFeature::Content(
                "content must be text, text parts or null".into(),
            )))
        }
    }
    Ok(segments)
}

fn reasoning_text(reasoning: Option<&Value>) -> Result<String> {
    // Reasoning parts are concatenated before stripping/tokenization, unlike
    // content parts. The Python encoder also accepts a text part without type.
    if let Some(Value::Array(parts)) = reasoning {
        let mut text = String::new();
        for part in parts {
            if let Some(value) = part.as_str() {
                text.push_str(value);
            } else if part.is_object() && (part["type"].is_null() || part["type"] == "text") {
                if let Some(value) = part.get("text") {
                    text.push_str(value.as_str().ok_or_else(|| {
                        Qwen4Error::InvalidData("reasoning part needs a string".into())
                    })?);
                }
            } else {
                return Err(Qwen4Error::Unsupported(UnsupportedFeature::Content(
                    "only text reasoning parts are supported".into(),
                )));
            }
        }
        Ok(text)
    } else {
        Ok(content_segments(reasoning)?
            .into_iter()
            .map(|segment| segment.text)
            .collect())
    }
}

fn python_whitespace(character: char) -> bool {
    character.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&character)
}

fn trim_content(content: &mut [EncodeSegment]) {
    for segment in content.iter_mut() {
        segment.text = segment.text.trim_start_matches(python_whitespace).into();
        if !segment.text.is_empty() {
            break;
        }
    }
    for segment in content.iter_mut().rev() {
        segment.text = segment.text.trim_end_matches(python_whitespace).into();
        if !segment.text.is_empty() {
            break;
        }
    }
}
