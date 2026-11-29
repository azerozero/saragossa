//! Événements de l'API Realtime OpenAI (GA) : lecture des événements client,
//! configuration de session et construction des événements serveur.
//!
//! Les noms et champs suivent l'API GA (`session.audio.input.format`, …) ; les
//! champs plats de la bêta (`voice`, `input_audio_format`, `turn_detection`)
//! sont aussi lus, sans être renvoyés.

use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};

/// Fréquence de sortie : PCM 16 bits mono du TTS Qwen3 (24 kHz).
pub(super) const OUTPUT_RATE: u32 = 24_000;

/// Détection de tour `server_vad`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TurnDetection {
    pub(super) threshold: f32,
    pub(super) prefix_padding_ms: u32,
    pub(super) silence_duration_ms: u32,
    pub(super) create_response: bool,
    pub(super) interrupt_response: bool,
}

impl Default for TurnDetection {
    /// Défauts OpenAI.
    fn default() -> Self {
        Self {
            threshold: 0.5,
            prefix_padding_ms: 300,
            silence_duration_ms: 500,
            create_response: true,
            interrupt_response: true,
        }
    }
}

/// Configuration courante d'une session.
#[derive(Clone, Debug)]
pub(super) struct SessionConfig {
    pub(super) model: Option<String>,
    pub(super) instructions: String,
    pub(super) voice: Option<String>,
    pub(super) input_rate: u32,
    pub(super) turn_detection: Option<TurnDetection>,
    /// Langue Whisper (`auto` : détection).
    pub(super) language: String,
    /// Extension locale : température LLM (absente, défaut du modèle).
    pub(super) temperature: Option<f32>,
    pub(super) max_output_tokens: Option<usize>,
}

impl SessionConfig {
    pub(super) fn new(model: Option<String>) -> Self {
        Self {
            model,
            instructions: String::new(),
            voice: None,
            input_rate: OUTPUT_RATE,
            turn_detection: Some(TurnDetection::default()),
            language: "auto".to_string(),
            temperature: None,
            max_output_tokens: None,
        }
    }

    /// Applique `session.update` en bloc : un champ refusé laisse tout intact.
    pub(super) fn apply(&mut self, patch: SessionPatch) -> Result<(), String> {
        let mut next = self.clone();
        let audio = patch.audio.unwrap_or_default();
        let input = audio.input.unwrap_or_default();
        let output = audio.output.unwrap_or_default();
        if let Some(model) = patch.model {
            next.model = Some(model);
        }
        if let Some(instructions) = patch.instructions {
            next.instructions = instructions;
        }
        if let Some(voice) = output.voice.or(patch.voice) {
            next.voice = Some(voice);
        }
        if let Some(format) = input.format {
            next.input_rate = format.input_rate()?;
        } else if let Some(format) = patch.input_audio_format {
            if format != "pcm16" {
                return Err(format!("input_audio_format non pris en charge: {format}"));
            }
            next.input_rate = OUTPUT_RATE;
        }
        if let Some(format) = output.format {
            if format.input_rate()? != OUTPUT_RATE {
                return Err(format!("sortie audio/pcm à {OUTPUT_RATE} Hz seulement"));
            }
        }
        if let Some(detection) = input.turn_detection.or(patch.turn_detection) {
            next.turn_detection = detection.map(TurnDetectionPatch::resolve).transpose()?;
        }
        if let Some(Some(transcription)) = input.transcription.or(patch.input_audio_transcription) {
            if let Some(language) = transcription.language {
                next.language = language;
            }
        }
        if patch.temperature.is_some() {
            next.temperature = patch.temperature;
        }
        if let Some(limit) = patch.max_output_tokens.or(patch.max_response_output_tokens) {
            next.max_output_tokens = match limit {
                Value::String(inf) if inf == "inf" => None,
                Value::Number(n) => Some(
                    n.as_u64()
                        .filter(|n| *n > 0)
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or("max_output_tokens entier positif ou \"inf\"")?,
                ),
                _ => return Err("max_output_tokens entier positif ou \"inf\"".to_string()),
            };
        }
        *self = next;
        Ok(())
    }

    /// Objet `session` de `session.created` et `session.updated`.
    pub(super) fn to_json(&self, id: &str) -> Value {
        let detection = self.turn_detection.map(|d| {
            json!({
                "type": "server_vad",
                "threshold": d.threshold,
                "prefix_padding_ms": d.prefix_padding_ms,
                "silence_duration_ms": d.silence_duration_ms,
                "create_response": d.create_response,
                "interrupt_response": d.interrupt_response,
            })
        });
        json!({
            "type": "realtime",
            "object": "realtime.session",
            "id": id,
            "model": self.model,
            "output_modalities": ["audio"],
            "instructions": self.instructions,
            "max_output_tokens": self.max_output_tokens.map_or(json!("inf"), |n| json!(n)),
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self.input_rate},
                    "transcription": {"model": "whisper", "language": self.language},
                    "turn_detection": detection,
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": OUTPUT_RATE},
                    "voice": self.voice,
                },
            },
        })
    }
}

/// Champ présent à `null` (désactivation) distinct d'un champ absent.
fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// Corps `session` de `session.update`.
#[derive(Debug, Default, Deserialize)]
pub(super) struct SessionPatch {
    model: Option<String>,
    instructions: Option<String>,
    audio: Option<AudioPatch>,
    temperature: Option<f32>,
    max_output_tokens: Option<Value>,
    // Champs plats de la bêta.
    voice: Option<String>,
    input_audio_format: Option<String>,
    #[serde(default, deserialize_with = "present")]
    turn_detection: Option<Option<TurnDetectionPatch>>,
    #[serde(default, deserialize_with = "present")]
    input_audio_transcription: Option<Option<TranscriptionPatch>>,
    max_response_output_tokens: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
struct AudioPatch {
    input: Option<InputPatch>,
    output: Option<OutputPatch>,
}

#[derive(Debug, Default, Deserialize)]
struct InputPatch {
    format: Option<FormatPatch>,
    #[serde(default, deserialize_with = "present")]
    turn_detection: Option<Option<TurnDetectionPatch>>,
    #[serde(default, deserialize_with = "present")]
    transcription: Option<Option<TranscriptionPatch>>,
}

#[derive(Debug, Default, Deserialize)]
struct OutputPatch {
    format: Option<FormatPatch>,
    voice: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FormatPatch {
    #[serde(rename = "type")]
    kind: String,
    rate: Option<u32>,
}

impl FormatPatch {
    fn input_rate(&self) -> Result<u32, String> {
        match (self.kind.as_str(), self.rate) {
            ("audio/pcm", None) => Ok(OUTPUT_RATE),
            ("audio/pcm", Some(rate @ (16_000 | 24_000))) => Ok(rate),
            (kind, rate) => Err(format!(
                "format audio non pris en charge: {kind} {rate:?} (audio/pcm 16000 ou 24000)"
            )),
        }
    }
}

#[derive(Debug, Deserialize)]
struct TurnDetectionPatch {
    #[serde(rename = "type")]
    kind: String,
    threshold: Option<f32>,
    prefix_padding_ms: Option<u32>,
    silence_duration_ms: Option<u32>,
    create_response: Option<bool>,
    interrupt_response: Option<bool>,
}

impl TurnDetectionPatch {
    fn resolve(self) -> Result<TurnDetection, String> {
        if self.kind != "server_vad" {
            return Err(format!(
                "turn_detection.type non pris en charge: {} (server_vad)",
                self.kind
            ));
        }
        let base = TurnDetection::default();
        let detection = TurnDetection {
            threshold: self.threshold.unwrap_or(base.threshold),
            prefix_padding_ms: self.prefix_padding_ms.unwrap_or(base.prefix_padding_ms),
            silence_duration_ms: self.silence_duration_ms.unwrap_or(base.silence_duration_ms),
            create_response: self.create_response.unwrap_or(base.create_response),
            interrupt_response: self.interrupt_response.unwrap_or(base.interrupt_response),
        };
        if !(0.0..=1.0).contains(&detection.threshold)
            || detection.prefix_padding_ms > 10_000
            || !(100..=10_000).contains(&detection.silence_duration_ms)
        {
            return Err("turn_detection hors bornes (threshold 0..1, silence 100..10000 ms, padding ≤ 10000 ms)".to_string());
        }
        Ok(detection)
    }
}

#[derive(Debug, Deserialize)]
struct TranscriptionPatch {
    language: Option<String>,
}

/// Événement client reconnu.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(super) enum ClientEvent {
    #[serde(rename = "session.update")]
    SessionUpdate { session: Box<SessionPatch> },
    #[serde(rename = "input_audio_buffer.append")]
    Append { audio: String },
    #[serde(rename = "input_audio_buffer.commit")]
    Commit {},
    #[serde(rename = "input_audio_buffer.clear")]
    Clear {},
    #[serde(rename = "conversation.item.create")]
    ItemCreate { item: Item },
    #[serde(rename = "conversation.item.truncate")]
    ItemTruncate {
        item_id: String,
        #[serde(default)]
        content_index: u32,
        audio_end_ms: u64,
    },
    #[serde(rename = "response.create")]
    ResponseCreate {},
    #[serde(rename = "response.cancel")]
    ResponseCancel {},
}

/// Message texte de `conversation.item.create`.
#[derive(Debug, Deserialize)]
pub(super) struct Item {
    #[serde(default)]
    pub(super) id: Option<String>,
    #[serde(rename = "type")]
    kind: String,
    pub(super) role: String,
    #[serde(default)]
    content: Vec<ContentPart>,
}

#[derive(Debug, Deserialize)]
struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

impl Item {
    /// Texte du message, ou l'erreur à rendre au client.
    pub(super) fn text(&self) -> Result<String, String> {
        if self.kind != "message" || !matches!(self.role.as_str(), "user" | "assistant" | "system")
        {
            return Err(
                "seuls les items message user, assistant ou system sont pris en charge".into(),
            );
        }
        let mut text = String::new();
        for part in &self.content {
            match (part.kind.as_str(), &part.text) {
                ("input_text" | "output_text" | "text", Some(part)) => text.push_str(part),
                (kind, _) => return Err(format!("contenu d'item non pris en charge: {kind}")),
            }
        }
        Ok(text)
    }
}

/// Erreur de lecture d'un événement client, avec l'`event_id` fautif.
pub(super) struct ClientError {
    pub(super) event_id: Option<String>,
    pub(super) message: String,
}

/// Lit un événement client depuis un message texte.
pub(super) fn parse_client(text: &[u8]) -> Result<ClientEvent, ClientError> {
    let value: Value = serde_json::from_slice(text).map_err(|e| ClientError {
        event_id: None,
        message: format!("JSON invalide: {e}"),
    })?;
    let event_id = value
        .get("event_id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    serde_json::from_value(value).map_err(|e| ClientError {
        event_id,
        message: format!("événement client invalide ou non pris en charge: {e}"),
    })
}

/// Événement `error` (sans `event_id` serveur, ajouté à l'envoi).
pub(super) fn error(code: &str, message: &str, event_id: Option<&str>) -> Value {
    json!({
        "type": "error",
        "error": {
            "type": if matches!(code, "server_error" | "queue_full") {
                "server_error"
            } else {
                "invalid_request_error"
            },
            "code": code,
            "message": message,
            "param": null,
            "event_id": event_id,
        },
    })
}

/// Item assistant d'une réponse de statut `status` ; sans `transcript`, pas
/// encore de contenu (`response.output_item.added`).
pub(super) fn assistant_item(item_id: &str, status: &str, transcript: Option<&str>) -> Value {
    let content = match transcript {
        Some(transcript) => json!([{"type": "output_audio", "transcript": transcript}]),
        None => json!([]),
    };
    json!({
        "id": item_id,
        "object": "realtime.item",
        "type": "message",
        "role": "assistant",
        "status": match status {
            "in_progress" => "in_progress",
            "completed" => "completed",
            _ => "incomplete",
        },
        "content": content,
    })
}

/// Objet `response` de `response.created` et `response.done` ; `reason`
/// précise une annulation (`turn_detected`, `client_cancelled`).
pub(super) fn response(
    id: &str,
    status: &str,
    reason: Option<&str>,
    item_id: &str,
    transcript: Option<&str>,
) -> Value {
    let output = match transcript {
        Some(transcript) => json!([assistant_item(item_id, status, Some(transcript))]),
        None => json!([]),
    };
    let details = match status {
        "cancelled" => json!({"type": "cancelled", "reason": reason}),
        "failed" => json!({"type": "failed"}),
        _ => Value::Null,
    };
    json!({
        "object": "realtime.response",
        "id": id,
        "status": status,
        "status_details": details,
        "output": output,
        "output_modalities": ["audio"],
        "usage": null,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patch(value: Value) -> SessionPatch {
        serde_json::from_value(value).expect("invariant: patch test valide")
    }

    #[test]
    fn ga_session_update_sets_audio_fields_and_null_disables_vad() {
        let mut config = SessionConfig::new(Some("m".into()));
        config
            .apply(patch(json!({
                "type": "realtime",
                "instructions": "Sois bref.",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 16000},
                        "transcription": {"model": "whisper-1", "language": "fr"},
                        "turn_detection": {"type": "server_vad", "threshold": 0.6,
                            "silence_duration_ms": 400, "prefix_padding_ms": 200}
                    },
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "serena"}
                }
            })))
            .expect("invariant: patch GA accepté");
        assert_eq!(config.input_rate, 16_000);
        assert_eq!(config.language, "fr");
        assert_eq!(config.voice.as_deref(), Some("serena"));
        let detection = config.turn_detection.expect("invariant: VAD active");
        assert_eq!(
            (
                detection.threshold,
                detection.silence_duration_ms,
                detection.prefix_padding_ms
            ),
            (0.6, 400, 200)
        );
        let json = config.to_json("sess_1");
        assert_eq!(json["audio"]["input"]["format"]["rate"], 16_000);
        assert_eq!(json["audio"]["output"]["voice"], "serena");
        assert_eq!(
            json["audio"]["input"]["turn_detection"]["type"],
            "server_vad"
        );

        config
            .apply(patch(json!({"audio": {"input": {"turn_detection": null}}})))
            .expect("invariant: null accepté");
        assert!(config.turn_detection.is_none());
        assert!(config.to_json("s")["audio"]["input"]["turn_detection"].is_null());
        // Absent : inchangé.
        config
            .apply(patch(json!({"instructions": "x"})))
            .expect("patch");
        assert!(config.turn_detection.is_none());
    }

    #[test]
    fn beta_fields_and_rejections_leave_config_intact() {
        let mut config = SessionConfig::new(None);
        config
            .apply(patch(
                json!({"voice": "alloy", "input_audio_format": "pcm16",
                "turn_detection": {"type": "server_vad"}, "max_response_output_tokens": 64}),
            ))
            .expect("invariant: champs bêta acceptés");
        assert_eq!(config.voice.as_deref(), Some("alloy"));
        assert_eq!(config.max_output_tokens, Some(64));
        for bad in [
            json!({"instructions": "y", "audio": {"input": {"format": {"type": "audio/pcmu"}}}}),
            json!({"instructions": "y", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 8000}}}}),
            json!({"instructions": "y", "audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}}}),
            json!({"instructions": "y", "turn_detection": {"type": "semantic_vad"}}),
            json!({"instructions": "y", "max_output_tokens": 0}),
        ] {
            assert!(config.apply(patch(bad)).is_err());
        }
        assert_eq!(config.instructions, "");
        config
            .apply(patch(json!({"max_output_tokens": "inf"})))
            .expect("inf");
        assert_eq!(config.max_output_tokens, None);
    }

    #[test]
    fn client_events_parse_with_exact_names() {
        let parse = |value: Value| parse_client(value.to_string().as_bytes());
        assert!(matches!(
            parse(json!({"type": "input_audio_buffer.append", "event_id": "e1", "audio": "AAA="})),
            Ok(ClientEvent::Append { .. })
        ));
        assert!(matches!(
            parse(json!({"type": "input_audio_buffer.commit", "event_id": "e2"})),
            Ok(ClientEvent::Commit {})
        ));
        assert!(matches!(
            parse(json!({"type": "response.create", "response": {}})),
            Ok(ClientEvent::ResponseCreate {})
        ));
        assert!(matches!(
            parse(json!({"type": "response.cancel"})),
            Ok(ClientEvent::ResponseCancel {})
        ));
        assert!(matches!(
            parse(
                json!({"type": "conversation.item.truncate", "item_id": "i", "content_index": 0, "audio_end_ms": 1500})
            ),
            Ok(ClientEvent::ItemTruncate {
                audio_end_ms: 1500,
                ..
            })
        ));
        let Ok(ClientEvent::ItemCreate { item }) = parse(json!({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user",
                "content": [{"type": "input_text", "text": "Bonjour"}]}
        })) else {
            panic!("invariant: item texte");
        };
        assert_eq!(item.text().as_deref(), Ok("Bonjour"));
        let unknown = parse(json!({"type": "foo.bar", "event_id": "e9"}))
            .expect_err("invariant: type inconnu refusé");
        assert_eq!(unknown.event_id.as_deref(), Some("e9"));
        assert!(parse_client(b"{").is_err());
    }

    #[test]
    fn server_objects_carry_ga_fields() {
        let done = response(
            "resp_1",
            "cancelled",
            Some("turn_detected"),
            "item_2",
            Some("Bonjour."),
        );
        assert_eq!(done["object"], "realtime.response");
        assert_eq!(done["status_details"]["type"], "cancelled");
        assert_eq!(done["status_details"]["reason"], "turn_detected");
        assert_eq!(done["output"][0]["status"], "incomplete");
        assert!(done["usage"].is_null());
        assert_eq!(done["output"][0]["content"][0]["type"], "output_audio");
        assert_eq!(done["output"][0]["content"][0]["transcript"], "Bonjour.");
        let error = error("invalid_event", "JSON invalide", Some("e1"));
        assert_eq!(error["error"]["event_id"], "e1");
        assert_eq!(error["error"]["type"], "invalid_request_error");
        assert_eq!(
            super::error("queue_full", "", None)["error"]["type"],
            "server_error"
        );
    }
}
