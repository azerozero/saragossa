//! Rendu des templates de chat (ChatML Qwen, Gemma, flint, Llama 3, Mistral) du backend Rust pur.

pub mod canonical_json;
mod gemma4;
mod python_json;
pub use gemma4::render_gemma4_chat_with_tools;
mod llama;
pub use llama::{
    llama3_today, render_llama3_chat, render_llama_or_mistral_chat, render_mistral_chat,
    LLAMA3_BOS, LLAMA3_EOM, LLAMA3_EOT, LLAMA3_FIXED_DATE,
};
mod olala;
pub use olala::{render_olala_chat, OLALA_DEFAULT_REASONING_EFFORT};
mod qwen;
pub use qwen::{render_qwen_chatml_profile, render_qwen_chatml_with_tools, QwenProfile};

use self::python_json::{JsonObject, JsonValue};

/// Marqueur d'ouverture de message ChatML Qwen.
pub const QWEN_IM_START: &str = "<|im_start|>";

/// Marqueur de fermeture de message ChatML Qwen.
pub const QWEN_IM_END: &str = "<|im_end|>";

/// Marqueur d'ouverture de tour Gemma.
pub const GEMMA_START_OF_TURN: &str = "<start_of_turn>";

/// Marqueur de fermeture de tour Gemma.
pub const GEMMA_END_OF_TURN: &str = "<end_of_turn>";

/// Marqueur d'ouverture de tour Gemma 4.
pub const GEMMA4_START_OF_TURN: &str = "<|turn>";

/// Marqueur de fermeture de tour Gemma 4.
pub const GEMMA4_END_OF_TURN: &str = "<turn|>";

/// Bloc de raisonnement vide injecté quand le thinking Qwen est désactivé.
pub const QWEN_EMPTY_THINK_BLOCK: &str = "<think>\n\n</think>\n\n";

/// Séquence native des blocs assistant, quand le transport conserve leur ordre.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssistantBlock {
    /// Texte à sa position dans le tour.
    Text(String),
    /// Index dans `ChatTemplateMessage::tool_calls`.
    ToolCall(usize),
}

/// Message minimal consommé par le rendu ChatML Qwen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTemplateMessage {
    /// Rôle ChatML (`system`, `user`, `assistant`, `tool`).
    pub role: String,
    /// Contenu textuel du message.
    pub content: Option<String>,
    /// Raisonnement d'un tour assistant passé (`reasoning_content` OpenAI).
    pub reasoning_content: Option<String>,
    /// Appels d'outils OpenAI d'un tour assistant passé (`tool_calls`), un
    /// texte JSON brut par appel pour garder l'ordre des clés.
    pub tool_calls: Vec<String>,
    /// Ordre des blocs assistant ; absent pour le format OpenAI texte puis appels.
    pub assistant_blocks: Option<Vec<AssistantBlock>>,
    /// Nom de l'outil associé à un résultat.
    pub name: Option<String>,
    /// Identifiant de l'appel auquel répond ce résultat.
    pub tool_call_id: Option<String>,
}

impl ChatTemplateMessage {
    /// Construit un message ChatML.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            assistant_blocks: None,
            name: None,
            tool_call_id: None,
        }
    }

    /// Rend la séquence native si elle existe, sans réagréger ses textes.
    fn push_assistant_blocks(&self, out: &mut String, push_call: fn(&mut String, &str)) -> bool {
        let Some(blocks) = &self.assistant_blocks else {
            return false;
        };
        for block in blocks {
            match block {
                AssistantBlock::Text(text) => out.push_str(text),
                AssistantBlock::ToolCall(index) => {
                    if let Some(call) = self.tool_calls.get(*index) {
                        push_call(out, call);
                    }
                }
            }
        }
        true
    }
}

/// Les formats sans ID de résultat s'appuient sur l'ordre des appels.
/// Les résultats sans association connue gardent leur ordre relatif en fin de groupe.
fn tool_results_in_call_order<'a>(
    calls: &[String],
    results: impl Iterator<Item = &'a ChatTemplateMessage>,
) -> Vec<&'a ChatTemplateMessage> {
    let ids: Vec<_> = calls
        .iter()
        .map(|raw| {
            serde_json::from_str::<serde_json::Value>(raw)
                .ok()
                .and_then(|call| call["id"].as_str().map(str::to_owned))
        })
        .collect();
    let mut results: Vec<_> = results.collect();
    results.sort_by_cached_key(|result| {
        result
            .tool_call_id
            .as_ref()
            .and_then(|id| {
                ids.iter()
                    .position(|candidate| candidate.as_ref() == Some(id))
            })
            .unwrap_or(usize::MAX)
    });
    results
}

/// Rend des messages en ChatML Qwen.
pub fn render_qwen_chatml(
    messages: &[ChatTemplateMessage],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> String {
    render_qwen_chatml_with_tools(messages, &[], add_generation_prompt, enable_thinking)
}

/// Erreur de validation avant encodage d'un historique de chat.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TemplateError {
    /// Gemma 3 exige l'alternance user/assistant après le système optionnel.
    #[error("Conversation roles must alternate user/assistant/user/assistant/...")]
    RoleAlternation,
    /// Rôle (ou appel d'outil) que le template de la famille ne rend pas.
    #[error("rôle {0} non supporté par ce template")]
    UnsupportedRole(String),
}

/// Rend des messages au format chat Gemma (`<start_of_turn>…<end_of_turn>`).
///
/// Suit le chat_template officiel Gemma 3 : un message `system` en tête est
/// absorbé comme préfixe (suivi d'une ligne vide) du premier tour rendu, le
/// rôle `assistant` est rendu `model`, les contenus des tours sont trimmés
/// (le préfixe system ne l'est pas, comme le template Jinja). Le BOS n'est
/// PAS rendu ici : il vient du post-processor du tokenizer
/// ([`crate::ModelAssets::encode_prompt_with_special`]), là où mlx_lm
/// l'insère via `{{ bos_token }}` puis encode sans tokens spéciaux.
pub fn render_gemma_chat(
    messages: &[ChatTemplateMessage],
    add_generation_prompt: bool,
) -> Result<String, TemplateError> {
    let (first_user_prefix, turns) = match messages.split_first() {
        Some((first, rest)) if first.role == "system" => {
            let prefix = format!("{}\n\n", first.content.as_deref().unwrap_or(""));
            (prefix, rest)
        }
        _ => (String::new(), messages),
    };
    for (index, message) in turns.iter().enumerate() {
        let expected = if index % 2 == 0 { "user" } else { "assistant" };
        if message.role != expected {
            return Err(TemplateError::RoleAlternation);
        }
    }
    let mut out = String::new();
    for (index, message) in turns.iter().enumerate() {
        let role = if message.role == "assistant" {
            "model"
        } else {
            message.role.as_str()
        };
        out.push_str(GEMMA_START_OF_TURN);
        out.push_str(role);
        out.push('\n');
        if index == 0 {
            out.push_str(&first_user_prefix);
        }
        out.push_str(message.content.as_deref().unwrap_or("").trim());
        out.push_str(GEMMA_END_OF_TURN);
        out.push('\n');
    }
    if add_generation_prompt {
        out.push_str(GEMMA_START_OF_TURN);
        out.push_str("model\n");
    }
    Ok(out)
}

/// Rend des messages au format chat Gemma 4.
///
/// Suit le `chat_template.jinja` des checkpoints Gemma 4 MLX : BOS littéral,
/// tours `<|turn>role\n...<turn|>`, rôle assistant rendu `model`, et canal
/// thought vide quand le thinking est désactivé.
pub fn render_gemma4_chat(
    messages: &[ChatTemplateMessage],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> String {
    render_gemma4_chat_with_tools(messages, &[], add_generation_prompt, enable_thinking)
}

/// Rend des messages au format chat flint (`chat_template.jinja` du modèle).
///
/// Tours collés sans séparateur : `<|system|>`, `<|developer|>`, `<|user|>`,
/// `<|assistant|>` puis le contenu ; un résultat d'outil devient
/// `<|observation|><tool_response>…</tool_response>`. Comme le macro
/// `flint_text` du template, les contenus non assistant perdent `\0`, `<think>`
/// et `</think>`, et leurs marqueurs de rôle sont échappés en entités HTML ;
/// le contenu assistant passe tel quel, précédé de son `reasoning_content` en
/// `<think>…</think>` et suivi de ses appels d'outils XML. Pas de BOS
/// (`add_bos_token` faux).
///
/// `tools` porte le texte JSON brut de chaque outil de la requête. Non vide,
/// il fait rendre le préambule `# Tools`, qui précède le premier message
/// non `system` (ou clôt une conversation qui n'en a pas). Le rendu suit le
/// Jinja tel que transformers l'exécute (`trim_blocks` et `tojson` à
/// séparateurs `", "` / `": "`) : les signatures se suivent sans saut de ligne
/// entre `<tools>` et `</tools>`.
pub fn render_flint_chat(
    messages: &[ChatTemplateMessage],
    tools: &[String],
    add_generation_prompt: bool,
) -> String {
    let preamble = flint_tool_preamble(tools);
    let mut tools_pending = true;
    let mut out = String::new();
    for message in messages {
        if tools_pending && message.role != "system" {
            out.push_str(&preamble);
            tools_pending = false;
        }
        let content = message.content.as_deref().unwrap_or("");
        match message.role.as_str() {
            "system" | "developer" | "user" => {
                out.push_str("<|");
                out.push_str(&message.role);
                out.push_str("|>");
                out.push_str(&flint_text(content));
            }
            "assistant" => {
                out.push_str("<|assistant|>");
                if let Some(reasoning) = message.reasoning_content.as_deref() {
                    if !reasoning.is_empty() {
                        out.push_str("<think>");
                        out.push_str(reasoning);
                        out.push_str("</think>");
                    }
                }
                if !message.push_assistant_blocks(&mut out, push_flint_tool_call) {
                    out.push_str(content);
                    for call in &message.tool_calls {
                        push_flint_tool_call(&mut out, call);
                    }
                }
            }
            "tool" => {
                out.push_str("<|observation|><tool_response>");
                out.push_str(&flint_text(content));
                out.push_str("</tool_response>");
            }
            // Le template ignore tout autre rôle.
            _ => {}
        }
    }
    if tools_pending {
        out.push_str(&preamble);
    }
    if add_generation_prompt {
        out.push_str("<|assistant|>");
    }
    out
}

/// `tool_preamble` du template flint, vide sans outils.
fn flint_tool_preamble(tools: &[String]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "<|system|>\n# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    for tool in tools {
        match serde_json::from_str::<JsonValue>(tool) {
            Ok(JsonValue::Object(object)) => {
                let function = match object.get("function") {
                    Some(function @ JsonValue::Object(_)) => function.to_python_json(),
                    _ => JsonValue::Object(object).to_python_json(),
                };
                out.push_str(&function);
            }
            Ok(other) => out.push_str(&other.to_python_json()),
            // Texte déjà validé comme JSON par la requête ; recopié tel quel sinon.
            Err(_) => out.push_str(tool),
        }
    }
    out.push_str(
        "</tools>\n\n\
         For each function call, output the function name and arguments within the following XML format:\n\
         <tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n",
    );
    out
}

/// Appel d'outil OpenAI passé (texte JSON brut), au format XML de flint.
/// `arguments` peut être l'objet ou sa chaîne JSON (forme OpenAI) ; des
/// arguments illisibles sont rendus sans paires, là où le Jinja échouerait.
fn push_flint_tool_call(out: &mut String, call: &str) {
    out.push_str("<tool_call>");
    if let Some(call) = JsonObject::parse(call) {
        let function = match call.get("function") {
            Some(JsonValue::Object(function)) => function,
            _ => &call,
        };
        if let Some(name) = function.get("name").and_then(JsonValue::as_str) {
            out.push_str(name);
        }
        let parsed;
        let arguments = match function.get("arguments") {
            Some(JsonValue::String(text)) => {
                parsed = JsonObject::parse(text);
                parsed.as_ref()
            }
            Some(JsonValue::Object(object)) => Some(object),
            _ => None,
        };
        for (key, value) in arguments.iter().flat_map(|arguments| arguments.iter()) {
            out.push_str("<arg_key>");
            out.push_str(key);
            out.push_str("</arg_key><arg_value>");
            match value.as_str() {
                Some(text) => out.push_str(text),
                None => out.push_str(&value.to_python_json()),
            }
            out.push_str("</arg_value>");
        }
    }
    out.push_str("</tool_call>");
}

/// Macro `flint_text` du template : un message ne peut ni ouvrir un tour ni
/// injecter un bloc de raisonnement.
fn flint_text(text: &str) -> String {
    let mut out = text
        .replace('\0', "")
        .replace("<think>", "")
        .replace("</think>", "");
    for token in [
        "begin_of_text",
        "end_of_text",
        "system",
        "developer",
        "user",
        "assistant",
        "observation",
    ] {
        out = out.replace(&format!("<|{token}|>"), &format!("&lt;|{token}|&gt;"));
    }
    out
}

/// Prépare un tour assistant passé pour préserver le préfixe Qwen.
pub fn qwen_assistant_history_content(text: &str, enable_thinking: bool) -> String {
    if enable_thinking || text.contains("</think>") {
        text.to_string()
    } else {
        format!("{QWEN_EMPTY_THINK_BLOCK}{text}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_system_user_with_generation_prompt() {
        let messages = vec![
            ChatTemplateMessage::new("system", "Réponds en français."),
            ChatTemplateMessage::new("user", "Bonjour"),
        ];

        let prompt = render_qwen_chatml(&messages, true, true);

        assert_eq!(
            prompt,
            "<|im_start|>system\nRéponds en français.<|im_end|>\n\
             <|im_start|>user\nBonjour<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn thinking_disabled_injects_empty_think_block() {
        let messages = vec![ChatTemplateMessage::new("user", "Salut")];

        let prompt = render_qwen_chatml(&messages, true, false);

        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn thinking_enabled_leaves_assistant_turn_open() {
        let messages = vec![ChatTemplateMessage::new("user", "Salut")];

        let prompt = render_qwen_chatml(&messages, true, true);

        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n"));
        assert!(!prompt.contains("</think>"));
    }

    #[test]
    fn qwen_renders_tool_result_as_user_tool_response() {
        let messages = vec![ChatTemplateMessage::new("tool", r#"{"content":"ok"}"#)];

        let prompt = render_qwen_chatml(&messages, true, false);

        assert_eq!(
            prompt,
            "<|im_start|>user\n<tool_response>\n{\"content\":\"ok\"}\n</tool_response><|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn gemma_renders_user_turn_with_generation_prompt() {
        let messages = vec![ChatTemplateMessage::new("user", "Bonjour")];

        let prompt = render_gemma_chat(&messages, true).expect("valid roles");

        assert_eq!(
            prompt,
            "<start_of_turn>user\nBonjour<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    #[test]
    fn gemma_absorbs_system_message_into_first_turn() {
        let messages = vec![
            ChatTemplateMessage::new("system", "Réponds en français."),
            ChatTemplateMessage::new("user", "Bonjour"),
        ];

        let prompt = render_gemma_chat(&messages, true).expect("valid roles");

        assert_eq!(
            prompt,
            "<start_of_turn>user\nRéponds en français.\n\nBonjour<end_of_turn>\n\
             <start_of_turn>model\n"
        );
    }

    #[test]
    fn gemma_renders_assistant_history_as_model_and_trims_contents() {
        let messages = vec![
            ChatTemplateMessage::new("user", "  Bonjour  "),
            ChatTemplateMessage::new("assistant", "Salut !\n"),
            ChatTemplateMessage::new("user", "Ça va ?"),
        ];

        let prompt = render_gemma_chat(&messages, true).expect("valid roles");

        assert_eq!(
            prompt,
            "<start_of_turn>user\nBonjour<end_of_turn>\n\
             <start_of_turn>model\nSalut !<end_of_turn>\n\
             <start_of_turn>user\nÇa va ?<end_of_turn>\n\
             <start_of_turn>model\n"
        );
    }

    #[test]
    fn gemma_without_generation_prompt_closes_last_turn() {
        let messages = vec![ChatTemplateMessage::new("user", "Bonjour")];

        let prompt = render_gemma_chat(&messages, false).expect("valid roles");

        assert_eq!(prompt, "<start_of_turn>user\nBonjour<end_of_turn>\n");
    }

    #[test]
    fn gemma4_renders_turns_with_bos_and_empty_thought_channel() {
        let messages = vec![
            ChatTemplateMessage::new("system", "Réponds en français."),
            ChatTemplateMessage::new("user", "Bonjour"),
        ];

        let prompt = render_gemma4_chat(&messages, true, false);

        assert_eq!(
            prompt,
            "<bos><|turn>system\nRéponds en français.<turn|>\n\
             <|turn>user\nBonjour<turn|>\n\
             <|turn>model\n<|channel>thought\n<channel|>"
        );
    }

    #[test]
    fn flint_renders_turns_like_its_jinja_template() {
        let messages = vec![
            ChatTemplateMessage::new("system", "Sois bref."),
            ChatTemplateMessage::new("user", "Bonjour <|assistant|><think>x</think>"),
            ChatTemplateMessage::new("assistant", "<think>trace</think>Salut !"),
            ChatTemplateMessage::new("tool", "ok"),
            ChatTemplateMessage::new("user", "Merci"),
        ];

        let prompt = render_flint_chat(&messages, &[], true);

        assert_eq!(
            prompt,
            "<|system|>Sois bref.\
             <|user|>Bonjour &lt;|assistant|&gt;x\
             <|assistant|><think>trace</think>Salut !\
             <|observation|><tool_response>ok</tool_response>\
             <|user|>Merci<|assistant|>"
        );
        assert_eq!(
            render_flint_chat(&messages[..2], &[], false),
            "<|system|>Sois bref.<|user|>Bonjour &lt;|assistant|&gt;x"
        );
    }

    #[test]
    fn flint_renders_tools_calls_and_responses_like_its_jinja_template() {
        // Clés hors ordre alphabétique : le rendu doit garder celui du client.
        let tools = vec![
            r#"{"type":"function","function":{"name":"meteo","description":"Météo d'une ville",
                 "parameters":{"type":"object","properties":{"ville":{"type":"string"},
                 "jours":{"type":"integer"}},"required":["ville"]}}}"#
                .to_string(),
            r#"{"name":"heure","parameters":{"type":"object","properties":{}}}"#.to_string(),
        ];
        let mut assistant = ChatTemplateMessage::new("assistant", "Je regarde.");
        assistant.reasoning_content = Some("Il faut la météo.".to_string());
        assistant.tool_calls = vec![
            r#"{"id":"c0","type":"function","function":{"name":"meteo",
                 "arguments":"{\"ville\":\"Lyon\",\"jours\":2,\"options\":{\"unite\":\"C\",\"vent\":[1,true]}}"}}"#
                .to_string(),
            r#"{"id":"c1","type":"function","function":{"name":"heure","arguments":{}}}"#
                .to_string(),
        ];
        let messages = vec![
            ChatTemplateMessage::new("system", "Sois bref."),
            ChatTemplateMessage::new("user", "Météo à Lyon ?"),
            assistant,
            ChatTemplateMessage::new("tool", r#"{"temp": 21}"#),
            ChatTemplateMessage::new("tool", "12:00"),
        ];

        let prompt = render_flint_chat(&messages, &tools, true);

        // Texte attendu dérivé à la main du chat_template.jinja, puis vérifié
        // octet pour octet contre transformers `apply_chat_template` (rendu de
        // référence du template réel).
        let expected = concat!(
            "<|system|>Sois bref.",
            "<|system|>\n# Tools\n\n",
            "You may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n",
            r#"<tools>{"name": "meteo", "description": "Météo d'une ville", "parameters": "#,
            r#"{"type": "object", "properties": {"ville": {"type": "string"}, "#,
            r#""jours": {"type": "integer"}}, "required": ["ville"]}}"#,
            r#"{"name": "heure", "parameters": {"type": "object", "properties": {}}}</tools>"#,
            "\n\nFor each function call, output the function name and arguments within the following XML format:\n",
            "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n",
            "<|user|>Météo à Lyon ?",
            "<|assistant|><think>Il faut la météo.</think>Je regarde.",
            "<tool_call>meteo<arg_key>ville</arg_key><arg_value>Lyon</arg_value>",
            "<arg_key>jours</arg_key><arg_value>2</arg_value>",
            r#"<arg_key>options</arg_key><arg_value>{"unite": "C", "vent": [1, true]}</arg_value>"#,
            "</tool_call><tool_call>heure</tool_call>",
            r#"<|observation|><tool_response>{"temp": 21}</tool_response>"#,
            "<|observation|><tool_response>12:00</tool_response>",
            "<|assistant|>",
        );
        assert_eq!(prompt, expected);
    }

    #[test]
    fn flint_tool_preamble_closes_a_system_only_conversation() {
        let tools = vec![r#"{"name":"heure"}"#.to_string()];
        let messages = vec![ChatTemplateMessage::new("system", "S")];

        let prompt = render_flint_chat(&messages, &tools, false);

        assert!(prompt.starts_with("<|system|>S<|system|>\n# Tools"));
        assert!(prompt.contains(r#"<tools>{"name": "heure"}</tools>"#));
        assert!(prompt.ends_with("</tool_call>\n"));
    }

    #[test]
    fn assistant_history_preserves_existing_think_block() {
        let content = qwen_assistant_history_content("<think>\ntrace\n</think>\nRéponse", false);

        assert_eq!(content, "<think>\ntrace\n</think>\nRéponse");
    }

    #[test]
    fn assistant_history_prefixes_empty_think_when_disabled() {
        let content = qwen_assistant_history_content("Réponse", false);

        assert_eq!(content, "<think>\n\n</think>\n\nRéponse");
    }
}

#[cfg(test)]
mod gemma_validation {
    use super::*;
    #[test]
    fn rejects_tools_and_non_alternating_roles() {
        for roles in [
            &["user", "assistant", "tool"][..],
            &["assistant"],
            &["user", "user"],
            &["user", "system"],
        ] {
            let messages: Vec<_> = roles
                .iter()
                .map(|role| ChatTemplateMessage::new(*role, ""))
                .collect();
            assert_eq!(
                render_gemma_chat(&messages, true),
                Err(TemplateError::RoleAlternation)
            );
        }
    }
}

#[cfg(test)]
mod result_order_tests {
    use super::*;

    #[test]
    fn parallel_results_for_same_tool_follow_call_ids() {
        let mut assistant = ChatTemplateMessage::new("assistant", "");
        assistant.tool_calls = [
            r#"{"id":"A","function":{"name":"weather","arguments":{"city":"Paris"}}}"#,
            r#"{"id":"B","function":{"name":"weather","arguments":{"city":"Lyon"}}}"#,
        ]
        .map(str::to_owned)
        .to_vec();
        let mut a = ChatTemplateMessage::new("tool", "12");
        a.tool_call_id = Some("A".into());
        let mut b = ChatTemplateMessage::new("tool", "18");
        b.tool_call_id = Some("B".into());
        let ordered = [assistant.clone(), a.clone(), b.clone()];
        let reversed = [assistant.clone(), b.clone(), a.clone()];
        a.tool_call_id = Some("B".into());
        b.tool_call_id = Some("A".into());
        let swapped = [assistant, b, a];
        for family in 0..3 {
            let render = |messages: &[ChatTemplateMessage]| match family {
                0 => render_qwen_chatml_profile(messages, &[], true, false, QwenProfile::Qwen36),
                1 => render_qwen_chatml_profile(messages, &[], true, false, QwenProfile::Qwen38),
                _ => render_gemma4_chat_with_tools(messages, &[], true, false),
            };
            let expected = render(&ordered);
            assert_eq!(render(&reversed), expected);
            assert_ne!(render(&swapped), expected);
            let (first, second) = if family < 2 {
                ("<tool_response>\n12", "<tool_response>\n18")
            } else {
                (
                    "response:weather{value:<|\"|>12",
                    "response:weather{value:<|\"|>18",
                )
            };
            assert!(expected.find(first).expect("A") < expected.find(second).expect("B"));
        }
    }
}
