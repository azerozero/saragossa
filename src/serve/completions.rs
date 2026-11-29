//! `/v1/completions` (API Completions historique d'OpenAI), réduite au score
//! d'un texte : `echo: true`, `max_tokens: 0`, `logprobs: N`.
//!
//! La réponse suit le format historique
//! (`choices[].logprobs.{tokens, token_logprobs, top_logprobs, text_offset}`) ;
//! le premier token n'a pas de contexte et porte `null`. L'extension
//! `choices[].perplexity` vaut `exp(-moyenne(token_logprobs[1..]))`, `null`
//! pour un texte d'un seul token. Les valeurs sont celles du modèle
//! (`log_softmax` des logits bruts), tokenisées comme l'outil `kl-eval`
//! (tokens spéciaux du tokenizer, BOS compris).

use std::io::Write;

use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::error::{ServeError, ServeResult};
use super::http::send_json;
use super::protocol::{created_now, response_id, MAX_TOP_LOGPROBS};
use super::state::{ScoredPrompt, ServeState};

/// Champs admis ; tout autre champ est refusé plutôt qu'ignoré.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompletionRequest {
    model: String,
    prompt: Value,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    logprobs: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    n: Option<usize>,
    /// Sans effet sur un score : la distribution notée est celle du modèle.
    #[serde(default)]
    #[allow(dead_code, reason = "admis pour la compatibilité des clients")]
    temperature: Option<f32>,
    #[serde(default)]
    #[allow(dead_code, reason = "admis pour la compatibilité des clients")]
    top_p: Option<f32>,
    #[serde(default)]
    #[allow(dead_code, reason = "admis pour la compatibilité des clients")]
    user: Option<String>,
}

impl CompletionRequest {
    fn parse(body: &[u8]) -> ServeResult<Self> {
        let request: Self = serde_json::from_slice(body)
            .map_err(|error| ServeError::Http(format!("/v1/completions: {error}")))?;
        if request.max_tokens != Some(0) || !request.echo {
            return Err(ServeError::not_implemented(
                "/v1/completions: seul le score d'un texte est servi (echo: true, max_tokens: 0) ; générer via /v1/chat/completions",
            ));
        }
        if request.stream {
            return Err(ServeError::InvalidParameter {
                param: "stream",
                message: "le score n'est pas streamé",
            });
        }
        if request.n.is_some_and(|n| n != 1) {
            return Err(ServeError::InvalidParameter {
                param: "n",
                message: "seule la valeur 1 est prise en charge",
            });
        }
        if request.logprobs.is_some_and(|n| n > MAX_TOP_LOGPROBS) {
            return Err(ServeError::InvalidParameter {
                param: "logprobs",
                message: "entier attendu entre 0 et 20",
            });
        }
        Ok(request)
    }

    fn prompt(&self) -> ServeResult<&str> {
        match &self.prompt {
            Value::String(text) => Ok(text),
            Value::Array(items) if items.len() == 1 => {
                items[0].as_str().ok_or(ServeError::InvalidParameter {
                    param: "prompt",
                    message: "chaîne attendue",
                })
            }
            _ => Err(ServeError::InvalidParameter {
                param: "prompt",
                message: "une seule chaîne attendue",
            }),
        }
    }
}

pub(super) fn handle<S: Write>(
    stream: &mut S,
    state: &mut ServeState,
    body: &[u8],
) -> ServeResult<()> {
    let request = CompletionRequest::parse(body)?;
    let prompt = request.prompt()?;
    let scored = state.score(&request.model, prompt, request.logprobs.unwrap_or(0))?;
    send_json(
        stream,
        200,
        &response(&request.model, prompt, &scored),
        Vec::new(),
    )
}

fn response(model: &str, prompt: &str, scored: &ScoredPrompt) -> Value {
    let count = scored.tokens.len();
    let mut token_logprobs = vec![Value::Null];
    let mut top_logprobs = vec![Value::Null];
    for entry in &scored.logprobs {
        token_logprobs.push(json!(entry.logprob));
        let top: Map<String, Value> = entry
            .top_logprobs
            .iter()
            .map(|top| (top.token.clone(), json!(top.logprob)))
            .collect();
        top_logprobs.push(Value::Object(top));
    }
    // Décalages en caractères dans `text` ; un token spécial (BOS) n'y
    // figure pas et ne l'avance pas.
    let mut offset = 0;
    let mut text_offset = Vec::with_capacity(count);
    for token in &scored.tokens {
        text_offset.push(offset);
        if !token.special {
            offset += token.text.chars().count();
        }
    }
    json!({
        "id": response_id("cmpl"),
        "object": "text_completion",
        "created": created_now(),
        "model": model,
        "choices": [{
            "index": 0,
            "text": prompt,
            "finish_reason": "length",
            "logprobs": {
                "tokens": scored.tokens.iter().map(|t| t.text.as_str()).collect::<Vec<_>>(),
                "token_logprobs": token_logprobs,
                "top_logprobs": top_logprobs,
                "text_offset": text_offset,
            },
            "perplexity": perplexity(scored),
        }],
        "usage": {"prompt_tokens": count, "completion_tokens": 0, "total_tokens": count},
    })
}

/// `exp(-moyenne)` des log-probabilités notées, `None` sans token noté.
fn perplexity(scored: &ScoredPrompt) -> Option<f64> {
    let scored = &scored.logprobs;
    (!scored.is_empty()).then(|| {
        let sum: f64 = scored.iter().map(|entry| f64::from(entry.logprob)).sum();
        (-sum / scored.len() as f64).exp()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::protocol::{LogprobEntry, TopLogprob};
    use crate::serve::state::TokenText;

    fn entry(token: &str, logprob: f32) -> LogprobEntry {
        LogprobEntry {
            token: token.into(),
            logprob,
            bytes: token.as_bytes().to_vec(),
            top_logprobs: vec![TopLogprob {
                token: token.into(),
                logprob,
                bytes: token.as_bytes().to_vec(),
            }],
        }
    }

    fn text(text: &str, special: bool) -> TokenText {
        TokenText {
            text: text.into(),
            special,
        }
    }

    #[test]
    fn legacy_format_with_perplexity_extension() {
        let scored = ScoredPrompt {
            tokens: vec![text("<bos>", true), text("Bon", false), text("jour", false)],
            logprobs: vec![entry("Bon", -2.0), entry("jour", -1.0)],
        };
        let value = response("m", "Bonjour", &scored);
        let choice = &value["choices"][0];
        assert_eq!(value["object"], "text_completion");
        assert_eq!(choice["text"], "Bonjour");
        assert_eq!(
            choice["logprobs"]["tokens"],
            json!(["<bos>", "Bon", "jour"])
        );
        assert_eq!(
            choice["logprobs"]["token_logprobs"],
            json!([null, -2.0, -1.0])
        );
        assert_eq!(choice["logprobs"]["top_logprobs"][0], Value::Null);
        assert_eq!(choice["logprobs"]["top_logprobs"][2], json!({"jour": -1.0}));
        assert_eq!(choice["logprobs"]["text_offset"], json!([0, 0, 3]));
        let ppl = choice["perplexity"].as_f64().expect("perplexité");
        assert!((ppl - 1.5_f64.exp()).abs() < 1e-9);
        assert_eq!(value["usage"]["completion_tokens"], 0);
        let single = ScoredPrompt {
            tokens: vec![text("x", false)],
            logprobs: Vec::new(),
        };
        assert_eq!(
            response("m", "x", &single)["choices"][0]["perplexity"],
            Value::Null
        );
    }

    #[test]
    fn rejects_generation_and_bad_bounds() {
        let parse = |body: Value| CompletionRequest::parse(body.to_string().as_bytes());
        let ok = json!({"model":"m","prompt":"x","echo":true,"max_tokens":0,"logprobs":5});
        assert!(parse(ok.clone()).is_ok());
        for (field, value) in [
            ("max_tokens", json!(16)),
            ("echo", json!(false)),
            ("logprobs", json!(21)),
            ("logprobs", json!(-1)),
            ("stream", json!(true)),
            ("n", json!(2)),
            ("suffix", json!("y")),
        ] {
            let mut body = ok.clone();
            body[field] = value;
            assert!(parse(body).is_err(), "{field}");
        }
        let request = parse(json!({"model":"m","prompt":["a","b"],"echo":true,"max_tokens":0}))
            .expect("requête");
        assert!(request.prompt().is_err());
    }
}
