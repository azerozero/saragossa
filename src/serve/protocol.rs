//! Types JSON OpenAI compatibles pour `/v1`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use saragossa::{chat_template::canonical_json, ChatTemplateMessage};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::value::RawValue;
use serde_json::Value;

use super::error::{ServeError, ServeResult};

/// Requête `/v1/chat/completions`.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct ChatCompletionRequest {
    /// Identifiant du modèle demandé.
    pub(super) model: String,
    /// Historique role-tagged.
    pub(super) messages: Vec<WireMessage>,
    /// Active le flux SSE.
    #[serde(default)]
    pub(super) stream: bool,
    /// Nombre de réponses demandé ; seule une réponse est prise en charge.
    #[serde(default)]
    pub(super) n: Option<usize>,
    /// Budget de génération.
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    /// Alias OpenAI récent du budget.
    #[serde(default)]
    pub(super) max_completion_tokens: Option<usize>,
    /// Température de sampling.
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    /// Nucleus sampling.
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    /// Extension locale pour le top-k.
    #[serde(default)]
    pub(super) top_k: Option<usize>,
    /// Stop textuel OpenAI.
    #[serde(default)]
    pub(super) stop: Option<StopSpec>,
    /// Format de réponse OpenAI.
    #[serde(default)]
    pub(super) response_format: Option<ResponseFormat>,
    /// Identifiant utilisateur OpenAI, utilisé comme session de repli.
    #[serde(default)]
    pub(super) user: Option<String>,
    /// Outils OpenAI (`{"type":"function","function":{...}}`), rendus et
    /// parsés pour flint seulement ; les autres familles les ignorent.
    #[serde(default)]
    pub(super) tools: Option<Vec<DeclaredTool>>,
    /// Choix d'outil OpenAI (`none`, `auto`, `required`, outil nommé).
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    /// Appels d'outils multiples autorisés (défaut vrai).
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<bool>,
    /// Graine signée OpenAI ; absente ou null, la graine historique 0.
    #[serde(default)]
    pub(super) seed: Option<i64>,
    /// Arguments du template de chat (extension vLLM / llama.cpp) : seul
    /// `enable_thinking` est reconnu (et seulement à `false`, cf. `validate`),
    /// toute autre clé est refusée.
    #[serde(default)]
    pub(super) chat_template_kwargs: Option<serde_json::Map<String, Value>>,
    /// Options du flux SSE (`stream_options` OpenAI).
    #[serde(default)]
    pub(super) stream_options: Option<Value>,
    /// Filtre min-p : non implémenté, seule la valeur neutre 0 est admise.
    #[serde(default)]
    pub(super) min_p: Option<f32>,
    /// Biais de logits non implémenté : seul un objet vide ou null est admis.
    #[serde(default)]
    pub(super) logit_bias: Option<Value>,
    /// Pénalité de présence OpenAI : non implémentée, neutre 0 seulement.
    #[serde(default)]
    pub(super) presence_penalty: Option<f32>,
    /// Pénalité de fréquence OpenAI : non implémentée, neutre 0 seulement.
    #[serde(default)]
    pub(super) frequency_penalty: Option<f32>,
    /// Pénalité de répétition (vLLM, llama.cpp) : non implémentée, neutre 1
    /// seulement.
    #[serde(default)]
    pub(super) repetition_penalty: Option<f32>,
    /// Log-probabilités des tokens générés (OpenAI) : celles du modèle,
    /// avant température, top-k, top-p ou grammaire.
    #[serde(default)]
    pub(super) logprobs: Option<bool>,
    /// Alternatives rendues par token, de 0 à [`MAX_TOP_LOGPROBS`] ; exige
    /// `logprobs: true` comme OpenAI.
    #[serde(default)]
    pub(super) top_logprobs: Option<usize>,
}

/// Plafond OpenAI de `top_logprobs`.
pub(super) const MAX_TOP_LOGPROBS: usize = 20;

/// Outil déclaré par la requête, lu une seule fois.
#[derive(Clone, Debug)]
pub(super) struct DeclaredTool {
    /// Texte JSON brut, que les templates rendent dans l'ordre du client
    /// (`Value` trierait les clés).
    pub(super) json: String,
    /// Même outil en `Value`, pour lire son schéma.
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

/// Plafond du nombre de stop sequences (OpenAI en accepte 4 ; Anthropic peut
/// en déclarer davantage).
const MAX_STOP_SEQUENCES: usize = 16;
/// Plafond de taille d'une stop sequence.
const MAX_STOP_BYTES: usize = 1024;

impl ChatCompletionRequest {
    /// Le routage spéculatif laisse-t-il DFlash servir la requête ? Lit toute
    /// la conversation et les outils (`saragossa::spec_route::allows_dflash`),
    /// rien quand le routage est coupé.
    pub(super) fn allows_dflash(&self) -> bool {
        saragossa::spec_route::allows_dflash(
            self.messages
                .iter()
                .map(|message| (message.role.as_str(), message.content_text())),
            self.tools.as_ref().is_some_and(|tools| !tools.is_empty()),
        )
    }

    /// Désérialise sans exposer le diagnostic serde, qui peut citer une valeur.
    /// Le JSON brut reste utilisé sur le chemin valide (ordre des outils).
    pub(super) fn parse(body: &[u8]) -> ServeResult<Self> {
        serde_json::from_slice(body).map_err(|_| {
            let fields = match serde_json::from_slice::<Value>(body) {
                Ok(Value::Object(fields)) => fields,
                Ok(value) => return invalid_field("requête", &value),
                Err(_) => return ServeError::Http("requête: syntaxe JSON invalide".into()),
            };
            for required in ["model", "messages"] {
                if !fields.contains_key(required) {
                    return ServeError::Http(format!("{required}: champ absent"));
                }
            }
            // Isole le champ fautif sans conserver ni afficher sa valeur.
            for (name, value) in fields {
                let mut probe = serde_json::json!({"model":"", "messages":[]});
                probe[&name] = value.clone();
                if serde_json::from_value::<Self>(probe).is_err() {
                    return invalid_field(&name, &value);
                }
            }
            ServeError::Http("requête: structure JSON invalide".into())
        })
    }

    /// Réinterprète la graine signée en u64 en complément à deux : -1 devient
    /// u64::MAX. La conversion modulo 2^64 est déterministe.
    pub(super) fn sampler_seed(&self) -> u64 {
        self.seed.unwrap_or(0) as u64
    }

    /// Renvoie le budget effectif.
    pub(super) fn max_tokens(&self) -> usize {
        self.max_tokens
            .or(self.max_completion_tokens)
            .unwrap_or(512)
    }

    /// Renvoie le budget effectif après plafond serveur.
    pub(super) fn max_tokens_capped(&self, cap: usize) -> ServeResult<usize> {
        let requested = self.max_tokens();
        if requested > cap {
            return Err(ServeError::Http(format!(
                "max_tokens: type JSON number, dépasse le plafond serveur {cap}"
            )));
        }
        Ok(requested)
    }

    /// Validation commune avant tout chargement de modèle, solo comme lot :
    /// budget plafonné, format de sortie et stop sequences bornées. Rend le
    /// budget effectif.
    pub(super) fn validate(&self, max_tokens_cap: usize) -> ServeResult<usize> {
        for message in &self.messages {
            if message.content.as_ref().is_some_and(contains_vision_media) {
                #[cfg(not(feature = "vision"))]
                return Err(ServeError::NotImplementedParameter {
                    param: "messages.content".to_string(),
                    message: "modalité vision absente : recompiler avec --features vision",
                });
                #[cfg(feature = "vision")]
                return Err(ServeError::InvalidParameter {
                    param: "messages.content",
                    message: "vision non implémentée : les images et vidéos sont refusées",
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
                message: "le biais de logits n'est pas implémenté",
            });
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(ServeError::InvalidParameter {
                param: "n",
                message: "seule la valeur 1 est prise en charge",
            });
        }
        let max_tokens = self.max_tokens_capped(max_tokens_cap)?;
        if let Some(top) = self.top_logprobs {
            if top > MAX_TOP_LOGPROBS {
                return Err(ServeError::InvalidParameter {
                    param: "top_logprobs",
                    message: "entier attendu entre 0 et 20",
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
        if self.enable_thinking()? == Some(true) {
            return Err(ServeError::Http(
                "chat_template_kwargs.enable_thinking: type JSON boolean non supporté (thinking désactivé)".into(),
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
        // Un tableau de chaînes vides pèse ~12× son JSON une fois désérialisé :
        // bornées, les stops ne peuvent plus amplifier la mémoire des requêtes.
        let stops = self.stop_texts();
        if stops.len() > MAX_STOP_SEQUENCES {
            return Err(ServeError::Http(format!(
                "stop: {} séquences, au plus {MAX_STOP_SEQUENCES}",
                stops.len()
            )));
        }
        if stops.iter().any(|stop| stop.len() > MAX_STOP_BYTES) {
            return Err(ServeError::Http(format!(
                "stop: séquence de plus de {MAX_STOP_BYTES} octets"
            )));
        }
        Ok(max_tokens)
    }

    /// Convertit les messages wire en messages de template.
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

    /// Outils à rendre et à parser selon `tool_choice` : aucun pour `none`,
    /// tous pour `auto` ou en l'absence de choix. `required` et un outil nommé
    /// demandent une génération contrainte que serve n'a pas : refusés.
    pub(super) fn active_tools(&self) -> ServeResult<&[DeclaredTool]> {
        let tools = self.tools.as_deref().unwrap_or_default();
        match &self.tool_choice {
            None | Some(Value::Null) => Ok(tools),
            Some(Value::String(choice)) if choice == "auto" => Ok(tools),
            Some(Value::String(choice)) if choice == "none" => Ok(&[]),
            Some(Value::String(choice)) if choice == "required" => Err(ServeError::Http(
                "tool_choice \"required\" n'est pas supporté (génération non contrainte) ; utiliser \"auto\""
                    .to_string(),
            )),
            Some(Value::Object(_)) => Err(ServeError::Http(
                "tool_choice nommé n'est pas supporté (génération non contrainte) ; utiliser \"auto\""
                    .to_string(),
            )),
            Some(other) => Err(invalid_field("tool_choice", other)),
        }
    }

    /// `chat_template_kwargs.enable_thinking` demandé, `None` s'il est absent.
    /// Une autre clé ou une valeur non booléenne est refusée : un argument de
    /// template ignoré en silence changerait le prompt sans le dire.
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

    /// Refuse un filtre ou une pénalité que le sampler n'applique pas : une
    /// valeur non neutre acceptée en silence changerait la distribution
    /// annoncée au client. La valeur neutre, ou l'absence, reste admise.
    fn reject_unsupported_sampling(&self) -> ServeResult<()> {
        let fields = [
            ("min_p", self.min_p, 0.0),
            ("presence_penalty", self.presence_penalty, 0.0),
            ("frequency_penalty", self.frequency_penalty, 0.0),
            ("repetition_penalty", self.repetition_penalty, 1.0),
        ];
        for (name, value, neutral) in fields {
            // NaN est refusé aussi : `!=` est vrai pour lui.
            if value.is_some_and(|value| value != neutral) {
                return Err(ServeError::Http(format!(
                    "{name}: type JSON number, valeur non supportée"
                )));
            }
        }
        Ok(())
    }

    /// Le flux SSE se termine-t-il par un chunk d'usage ?
    pub(super) fn include_usage(&self) -> bool {
        self.stream
            && self
                .stream_options
                .as_ref()
                .and_then(|options| options.get("include_usage"))
                .and_then(Value::as_bool)
                == Some(true)
    }

    /// Appels d'outils multiples autorisés ?
    pub(super) fn parallel_tool_calls(&self) -> bool {
        self.parallel_tool_calls.unwrap_or(true)
    }

    /// Renvoie les chaînes stop demandées.
    pub(super) fn stop_texts(&self) -> Vec<String> {
        match &self.stop {
            Some(StopSpec::One(value)) => vec![value.clone()],
            Some(StopSpec::Many(values)) => values.clone(),
            None => Vec::new(),
        }
    }

    /// Renvoie le mode de sortie structuré demandé.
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

    /// Requête servable par un lot multi-flux : valide (sinon le solo rend
    /// son erreur sans charger de modèle), greedy, texte libre, budget non nul
    /// et outils acceptés. Le streaming se vérifie à part, le champ
    /// `stream` n'étant pas porté par la conversion Anthropic.
    /// Nombre d'alternatives demandées par token, `None` sans `logprobs`.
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

    /// Dérive la clé de session effective.
    pub(super) fn session_key(&self, header: Option<&str>) -> Option<String> {
        header
            .and_then(normalize_session_key)
            .or_else(|| self.user.as_deref().and_then(normalize_session_key))
            .map(ToString::to_string)
    }
}

/// Le nom est borné puis échappé pour empêcher l'injection dans le journal.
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
        "{field}: type JSON {kind} invalide ou non supporté"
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

/// Mode de sortie structuré supporté par `serve`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResponseFormatMode {
    /// Comportement texte existant.
    Text,
    /// Objet JSON racine contraint par le sampler.
    JsonObject,
    /// Objet racine contraint par un schéma JSON.
    JsonSchema,
    /// Suite NDJSON saragossa, un objet JSON racine complet par ligne.
    JsonLines,
}

/// Objet `response_format` OpenAI minimal.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct ResponseFormat {
    /// Type demandé (`text`, `json_object`, `json_lines`, `json_schema`).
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
                "json_schema.name: 1 à 64 caractères alphanumériques, _ ou - requis".into(),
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
                "output_config.format: seuls type=json_schema et schema sont supportés".into(),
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
    /// Ordre natif Anthropic/Responses, renseigné par la conversion interne.
    #[serde(skip)]
    pub(super) assistant_blocks: Option<Vec<saragossa::chat_template::AssistantBlock>>,
    /// Nom de l'outil qui a produit ce résultat.
    #[serde(default)]
    pub(super) name: Option<String>,
    /// Identifiant stable de l'appel associé.
    #[serde(default)]
    pub(super) tool_call_id: Option<String>,
    /// Rôle du message.
    pub(super) role: String,
    /// Contenu OpenAI: string ou segments.
    #[serde(default)]
    pub(super) content: Option<Value>,
    /// Raisonnement d'un tour assistant passé.
    #[serde(default)]
    pub(super) reasoning_content: Option<String>,
    /// Appels d'outils d'un tour assistant passé.
    #[serde(default)]
    pub(super) tool_calls: Option<Vec<Box<RawValue>>>,
}

impl WireMessage {
    fn content_text(&self) -> String {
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
    /// Une seule chaîne stop.
    One(String),
    /// Plusieurs chaînes stop.
    Many(Vec<String>),
}

/// Réponse `/v1/models`.
#[derive(Debug, Serialize)]
pub(super) struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelInfo>,
}

impl ModelsResponse {
    /// Construit la réponse models depuis les identifiants exposés.
    pub(super) fn from_ids(ids: &[String]) -> Self {
        Self {
            object: "list",
            data: ids.iter().map(ModelInfo::new).collect(),
        }
    }
}

/// Réponse `/health`.
///
/// Statut seul, volontairement : la liste des modèles vit derrière le bearer
/// (`/v1/models`) — l'exemption d'auth du health-check ne doit rien fuiter.
#[derive(Debug, Serialize)]
pub(super) struct HealthResponse {
    status: &'static str,
}

impl HealthResponse {
    /// Construit la réponse de santé nominale.
    pub(super) fn ok() -> Self {
        Self { status: "ok" }
    }
}

/// Entrée de modèle OpenAI.
#[derive(Clone, Debug, Serialize)]
pub(super) struct ModelInfo {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

impl ModelInfo {
    /// Construit une entrée de modèle.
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

    /// Renvoie les tokens d'entrée.
    pub(super) fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// Renvoie les tokens de sortie.
    pub(super) fn completion_tokens(&self) -> usize {
        self.completion_tokens
    }
}

/// Réponse non-streaming.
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
    /// Construit une réponse complète.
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

    /// Ajoute `choices[0].logprobs` quand la requête les demandait.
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

/// Entrée `logprobs.content[]` d'OpenAI (chat et Responses).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct LogprobEntry {
    /// Texte du token ; octets hors UTF-8 échappés en `\\xNN`.
    pub(crate) token: String,
    /// Log-probabilité du token sous le modèle.
    pub(crate) logprob: f32,
    /// Octets UTF-8 bruts du token.
    pub(crate) bytes: Vec<u8>,
    /// Alternatives les plus probables, triées.
    pub(crate) top_logprobs: Vec<TopLogprob>,
}

/// Alternative `top_logprobs[]` d'OpenAI.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct TopLogprob {
    /// Texte du token.
    pub(crate) token: String,
    /// Log-probabilité du token sous le modèle.
    pub(crate) logprob: f32,
    /// Octets UTF-8 bruts du token.
    pub(crate) bytes: Vec<u8>,
}

#[derive(Debug, Serialize)]
struct ChoiceLogprobs {
    content: Vec<LogprobEntry>,
    refusal: Option<Vec<LogprobEntry>>,
}

/// Message assistant d'une réponse non-streaming.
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
    /// Message texte seul.
    pub(super) fn text(content: String) -> Self {
        Self::new(Some(content), None, Vec::new())
    }

    /// Message complet : `content` vaut `null` quand seuls des appels d'outils
    /// ont été produits, comme l'API OpenAI.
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
    /// Position de l'appel, présente dans les deltas streamés seulement.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) index: Option<usize>,
    /// Identifiant de l'appel, repris par le message `tool` de réponse.
    pub(super) id: String,
    /// Toujours `function`.
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    /// Fonction appelée.
    pub(super) function: ToolCallFunction,
}

/// Fonction d'un appel d'outil OpenAI.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct ToolCallFunction {
    /// Nom de la fonction.
    pub(super) name: String,
    /// Arguments sérialisés en JSON (objet).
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
}

impl ChatCompletionChunk {
    /// Identifiant distinct par flux dans ce processus (compteur atomique),
    /// partagé par tous ses chunks, même pour des flux ouverts simultanément.
    pub(super) fn stream_id() -> String {
        response_id("chatcmpl")
    }

    /// Applique les métadonnées communes du flux au chunk.
    pub(super) fn with_identity(mut self, id: &str, created: u64) -> Self {
        id.clone_into(&mut self.id);
        self.created = created;
        self
    }

    /// Inclut `usage: null` sur les chunks intermédiaires lorsque demandé.
    pub(super) fn with_usage_option(mut self, include_usage: bool) -> Self {
        if include_usage && self.usage.is_none() {
            self.usage = Some(None);
        }
        self
    }

    /// Construit le chunk d'usage final (`stream_options.include_usage`).
    pub(super) fn usage(model: &str, usage: Usage) -> Self {
        Self {
            id: response_id("chatcmpl"),
            object: "chat.completion.chunk",
            created: created_now(),
            model: model.to_string(),
            choices: Vec::new(),
            usage: Some(Some(usage)),
        }
    }

    /// Porte les logprobs des tokens de ce delta (`choices[0].logprobs`) ;
    /// sans entrée, le chunk reste inchangé.
    pub(super) fn with_logprobs(mut self, content: Vec<LogprobEntry>) -> Self {
        if let Some(choice) = self.choices.first_mut().filter(|_| !content.is_empty()) {
            choice.logprobs = Some(ChoiceLogprobs {
                content,
                refusal: None,
            });
        }
        self
    }

    /// Construit le chunk de rôle initial.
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

    /// Construit le chunk final.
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
        }
    }
}

/// Evénement d'erreur terminale pour le streaming OpenAI.
#[derive(Debug, Serialize)]
pub(super) struct StreamErrorEvent<'a> {
    error: StreamErrorPayload<'a>,
}

impl<'a> StreamErrorEvent<'a> {
    /// Construit une erreur terminale SSE.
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

/// Sérialise en JSON bytes.
pub(super) fn json_bytes<T: Serialize>(value: &T) -> ServeResult<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| ServeError::json("sérialisation réponse", e))
}

/// Sérialise un chunk SSE.
pub(super) fn sse_event<T: Serialize>(value: &T) -> ServeResult<Vec<u8>> {
    let mut bytes = b"data: ".to_vec();
    bytes.extend(json_bytes(value)?);
    bytes.extend_from_slice(b"\n\n");
    Ok(bytes)
}

/// Renvoie l'événement SSE final.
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
    // Une seule lecture d'horloge pour le préfixe du processus ; le compteur
    // garantit l'unicité même si l'horloge recule entre deux requêtes.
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
                    {"type": "text", "text": "décris"}, {"type": kind}
                ]}]
            });
            let request: ChatCompletionRequest =
                serde_json::from_value(value).expect("invariant: requête synthétique valide");
            let error = request.validate(512).expect_err("média non pris en charge");
            #[cfg(feature = "vision")]
            assert!(matches!(error, ServeError::InvalidParameter { .. }));
            #[cfg(not(feature = "vision"))]
            assert!(matches!(error, ServeError::NotImplementedParameter { .. }));
        }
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
            .expect("invariant: requête synthétique valide");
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
            .flat_map(|h| h.join().expect("invariant: génération sans échec"))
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
                .expect("invariant: JSON valide")
                .validate(1024)
                .expect_err("invariant: argument refusé")
                .to_string();
            assert!(!err.contains("SECRET") && !err.contains('\n'));
            assert!(err.len() < 200 && err.contains("string"));
        }
    }

    #[test]
    fn logprobs_bounds_and_wire_shape() {
        let parse = |body: serde_json::Value| -> ChatCompletionRequest {
            serde_json::from_value(body).expect("invariant: requête test")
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
            "sortie inchangée"
        );
    }

    #[test]
    fn validate_bounds_stop_sequences() {
        let request = |stop: serde_json::Value| -> ChatCompletionRequest {
            serde_json::from_value(serde_json::json!({
                "model": "m", "messages": [], "stop": stop
            }))
            .expect("invariant: requête test valide")
        };

        assert!(request(serde_json::json!(["a", "b"]))
            .validate(1024)
            .is_ok());
        let many = request(serde_json::json!(vec![""; 17])).validate(1024);
        assert!(matches!(many, Err(ServeError::Http(message)) if message.contains("au plus 16")));
        let long = request(serde_json::json!("x".repeat(1025))).validate(1024);
        assert!(matches!(long, Err(ServeError::Http(_))));
    }

    #[test]
    fn request_accepts_string_stop() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"reti-35b","messages":[],"stop":"\n\n","max_tokens":4}"#,
        )
        .expect("invariant: JSON valide");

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
            serde_json::from_str(json).expect("invariant: JSON valide")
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
    fn chat_template_kwargs_validates_only_disabled_thinking() {
        let parse = |kwargs: &str| -> ChatCompletionRequest {
            serde_json::from_str(&format!(
                r#"{{"model":"m","messages":[],"chat_template_kwargs":{kwargs}}}"#
            ))
            .expect("invariant: JSON valide")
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
            .expect("invariant: JSON valide")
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
                .expect("invariant: JSON valide");

        let error = req
            .max_tokens_capped(4096)
            .expect_err("invariant: cap dépassé");
        assert!(error.to_string().contains("plafond serveur 4096"));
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
                ChatCompletionRequest::parse(body.as_bytes()).expect("invariant: requête valide");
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
        .expect("invariant: JSON valide");

        let messages = req.template_messages();
        assert_eq!(messages[0].content.as_deref(), Some("bonjour"));
    }

    #[test]
    fn request_accepts_json_lines_response_format() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"reti-35b","messages":[],"response_format":{"type":"json_lines"}}"#,
        )
        .expect("invariant: JSON valide");

        assert_eq!(
            req.response_format_mode()
                .expect("invariant: json_lines supporté"),
            ResponseFormatMode::JsonLines
        );
    }

    #[test]
    fn request_accepts_user_as_session_fallback() {
        let req: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"reti-35b","messages":[],"user":" agent-a "}"#)
                .expect("invariant: JSON valide");

        assert_eq!(req.session_key(None).as_deref(), Some("agent-a"));
    }

    #[test]
    fn request_session_header_overrides_user() {
        let req: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"reti-35b","messages":[],"user":"agent-a"}"#)
                .expect("invariant: JSON valide");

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
        .expect("invariant: JSON valide");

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
            .expect("invariant: JSON valide")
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
            serde_json::from_slice(&json_bytes(&message).expect("invariant: message sérialisable"))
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
        .expect("invariant: chunk sérialisable");
        let value: Value = serde_json::from_slice(&bytes).expect("invariant: JSON chunk sérialisé");

        assert_eq!(value["object"], "chat.completion.chunk");
        assert_eq!(value["choices"][0]["delta"]["content"], "salut");
    }

    #[test]
    fn stream_error_event_serializes_openai_error_shape() {
        let bytes = sse_event(&StreamErrorEvent::new(
            "json incomplet (max_tokens)",
            "incomplete_json",
        ))
        .expect("invariant: erreur SSE sérialisable");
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
                ChatCompletionRequest::parse(body.as_bytes()).expect("invariant: JSON valide");
            assert_eq!(request.validate(1).expect("invariant: sans biais"), 1);
        }
    }

    #[test]
    fn nonempty_or_invalid_logit_bias_is_rejected() {
        for bias in [r#"{"42":-100}"#, r#"{"42":0}"#, "false", "[]", "0", r#""""#] {
            let body =
                format!(r#"{{"model":"m", "messages":[], "max_tokens":1, "logit_bias":{bias}}}"#);
            let request =
                ChatCompletionRequest::parse(body.as_bytes()).expect("invariant: JSON valide");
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
