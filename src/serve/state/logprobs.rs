//! Conversion of the decoder's log-probabilities to the OpenAI format and scoring
//! of a text (`/v1/completions` with `echo`).

use saragossa::TokenLogprob;

use super::super::protocol::{LogprobEntry, TopLogprob};
use super::{LoadedModel, ServeError, ServeResult, ServeState};

/// Generous upper bound of bytes per token for the rejection before tokenization.
const MAX_BYTES_PER_TOKEN: usize = 32;

/// Text scored by `/v1/completions`: tokens and their log-probabilities.
pub(in crate::serve) struct ScoredPrompt {
    /// Tokens of the text, BOS included when the tokenizer adds one.
    pub(in crate::serve) tokens: Vec<TokenText>,
    /// `log p(token_i | tokens_<i)` for `i >= 1`, with the alternatives.
    pub(in crate::serve) logprobs: Vec<LogprobEntry>,
}

/// Token rendered as text, and whether it is special (absent from the original text).
pub(in crate::serve) struct TokenText {
    pub(in crate::serve) text: String,
    pub(in crate::serve) special: bool,
}

impl ServeState {
    /// Scores `prompt` with the model `model` without generating anything.
    pub(in crate::serve) fn score(
        &mut self,
        model: &str,
        prompt: &str,
        top_n: usize,
    ) -> ServeResult<ScoredPrompt> {
        let index = self
            .models
            .iter()
            .position(|slot| slot.id == model)
            .ok_or_else(|| ServeError::UnknownModel(model.to_string()))?;
        self.ensure_loaded_index(index)?;
        self.clock = self.clock.saturating_add(1);
        self.models[index].last_used = self.clock;
        let scored = self.models[index]
            .loaded
            .as_ref()
            .ok_or_else(|| ServeError::args(format!("model {model} missing after loading")))?
            .score(prompt, top_n)?;
        self.enforce_memory_budget(0, Some(index))?;
        Ok(scored)
    }
}

impl LoadedModel {
    /// Tokenizes like `kl-eval` (including the tokenizer's special tokens) then
    /// scores each token by teacher forcing.
    pub(super) fn score(&self, prompt: &str, top_n: usize) -> ServeResult<ScoredPrompt> {
        let cap = self.llm.decoder.score_max_tokens();
        let too_long = |tokens: String| {
            ServeError::Http(format!("prompt: {tokens} tokens, score cap {cap} tokens"))
        };
        // Rejection before tokenization: no token exceeds MAX_BYTES_PER_TOKEN bytes
        // on average, so a 16 MiB body costs nothing.
        if prompt.len() > cap.saturating_mul(MAX_BYTES_PER_TOKEN) {
            return Err(too_long(format!("more than {cap}")));
        }
        let ids: Vec<usize> = self
            .llm
            .assets
            .encode_prompt_with_special(prompt)?
            .into_iter()
            .map(|id| id as usize)
            .collect();
        if ids.len() > cap {
            return Err(too_long(ids.len().to_string()));
        }
        if ids.is_empty() {
            return Err(ServeError::InvalidParameter {
                param: "prompt",
                message: "empty text after tokenization",
            });
        }
        let raw = self.llm.decoder.prompt_logprobs(&ids, top_n)?;
        let tokenizer = &self.llm.assets.tokenizer;
        let mut tokens = Vec::with_capacity(ids.len());
        for &id in &ids {
            let id32 = token_u32(id)?;
            let special = tokenizer.is_special_token(id32);
            tokens.push(TokenText {
                text: token_text(&tokenizer.raw_token_bytes(id32)?),
                special,
            });
        }
        Ok(ScoredPrompt {
            tokens,
            logprobs: self.logprob_entries(&raw)?,
        })
    }

    /// OpenAI entry of a token: text, raw bytes and alternatives.
    pub(super) fn logprob_entry(&self, raw: &TokenLogprob) -> ServeResult<LogprobEntry> {
        let (token, bytes) = self.token_surface(raw.token)?;
        let top_logprobs = raw
            .top
            .iter()
            .map(|&(id, logprob)| {
                let (token, bytes) = self.token_surface(id)?;
                Ok(TopLogprob {
                    token,
                    logprob,
                    bytes,
                })
            })
            .collect::<ServeResult<_>>()?;
        Ok(LogprobEntry {
            token,
            logprob: raw.logprob,
            bytes,
            top_logprobs,
        })
    }

    pub(super) fn logprob_entries(&self, raw: &[TokenLogprob]) -> ServeResult<Vec<LogprobEntry>> {
        raw.iter().map(|entry| self.logprob_entry(entry)).collect()
    }

    fn token_surface(&self, id: usize) -> ServeResult<(String, Vec<u8>)> {
        let bytes = self.llm.assets.tokenizer.raw_token_bytes(token_u32(id)?)?;
        Ok((token_text(&bytes), bytes))
    }
}

fn token_u32(id: usize) -> ServeResult<u32> {
    u32::try_from(id).map_err(|_| ServeError::args(format!("token id hors u32: {id}")))
}

/// Text of a token; an incomplete UTF-8 fragment is written `\xNN` per byte,
/// like OpenAI's partial tokens.
pub(in crate::serve) fn token_text(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => bytes.iter().map(|byte| format!("\\x{byte:02x}")).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::protocol::ChatCompletionRequest;
    use crate::serve::streaming::CompletionStreamEvent;
    use saragossa::MemoryGuard;

    #[test]
    fn token_text_escapes_partial_utf8() {
        assert_eq!(token_text("é".as_bytes()), "é");
        assert_eq!(token_text(&[0xe2, 0x80]), "\\xe2\\x80");
    }

    fn request(stream: bool, top: usize) -> ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model":"tiny", "messages":[{"role":"user","content":"x"}],
            "logprobs":true, "top_logprobs":top, "stream":stream
        }))
        .expect("invariant: valid test request")
    }

    #[test]
    fn chat_logprobs_cover_each_token_in_both_modes() {
        let mut loaded = super::super::json_tests::tiny_loaded_model();
        let plain = loaded
            .complete(request(false, 2), 4, None, &MemoryGuard::serve())
            .expect("completion");
        let entries = plain.logprobs.clone().expect("logprobs requested");
        assert_eq!(entries.len(), plain.usage.completion_tokens());
        for entry in &entries {
            assert_eq!(entry.top_logprobs.len(), 2);
            let mass: f32 = entry.top_logprobs.iter().map(|t| t.logprob.exp()).sum();
            assert!(mass <= 1.0 + 1e-5, "{mass}");
            assert_eq!(entry.bytes, entry.token.as_bytes());
        }
        let mut streamed = Vec::new();
        let completion = loaded
            .complete_streaming(
                request(true, 2),
                4,
                None,
                &MemoryGuard::serve(),
                &mut |event| {
                    if let CompletionStreamEvent::Logprob(entry) = event {
                        streamed.push(entry.clone());
                    }
                    Ok(())
                },
            )
            .expect("flux");
        assert_eq!(completion.logprobs.as_ref(), Some(&streamed));
        assert_eq!(streamed, entries);
        // Without logprobs, nothing is computed or emitted.
        let none: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"tiny", "messages":[{"role":"user","content":"x"}]
        }))
        .expect("invariant: valid test request");
        let completion = loaded
            .complete(none, 4, None, &MemoryGuard::serve())
            .expect("completion");
        assert!(completion.logprobs.is_none());
    }

    #[test]
    fn score_refuses_too_long_prompts_with_a_400() {
        let loaded = super::super::json_tests::tiny_loaded_model();
        let cap = loaded.llm.decoder.score_max_tokens();
        for prompt in [
            "{} ".repeat(cap + 1),
            "x".repeat(cap * MAX_BYTES_PER_TOKEN + 1),
        ] {
            let error = loaded.score(&prompt, 0).err().expect("refus");
            assert!(matches!(error, ServeError::Http(_)), "{error}");
            assert!(error.to_string().contains("score cap"), "{error}");
        }
    }

    #[test]
    fn score_returns_one_entry_per_token_after_the_first() {
        let loaded = super::super::json_tests::tiny_loaded_model();
        let scored = loaded.score("{} {} {}", 1).expect("score");
        assert_eq!(scored.tokens.len(), 3);
        assert_eq!(scored.logprobs.len(), 2);
        assert_eq!(scored.logprobs[0].token, "{}");
        assert!(scored.logprobs.iter().all(|e| e.top_logprobs.len() == 1));
    }

    /// Thresholds fixed before any measurement (see the PR report):
    /// - tokens: strict equality between the logprobs path, default AR and MTP;
    /// - logprob of the emitted token against the batched teacher-forcing row
    ///   (decode kernels against prefill): |delta| <= 0.1 nat;
    /// - perplexity of the score against that of the `kl-eval` logits: relative
    ///   gap <= 1e-4.
    #[cfg(all(gpu_metal, feature = "devtools"))]
    #[test]
    #[ignore = "local weights required (SARAGOSSA_TEST_LOGPROBS_MODEL), run under the GPU lock"]
    fn local_model_logprobs_match_default_paths_and_kl_eval() {
        use saragossa::GenerationOptions;
        use std::time::Duration;
        let Some(path) = std::env::var_os("SARAGOSSA_TEST_LOGPROBS_MODEL") else {
            eprintln!("SARAGOSSA_TEST_LOGPROBS_MODEL missing: test skipped");
            return;
        };
        let llm = super::super::load_shared_llm(
            "local",
            std::path::Path::new(&path),
            crate::RuntimeKind::Metal,
            &MemoryGuard::serve(),
        )
        .expect("chargement");
        let loaded = LoadedModel {
            id: "local".into(),
            metrics: std::sync::Arc::default(),
            llm: std::sync::Arc::new(llm),
            json_token_catalog: std::sync::OnceLock::new(),
            schema_token_catalog: std::sync::OnceLock::new(),
            prefix_cache: super::super::BlockAwarePrefixCache::from_runtime_flags().unwrap(),
        };
        let decoder = &loaded.llm.decoder;
        let options = GenerationOptions {
            stop_token_ids: loaded.llm.assets.stop_token_ids(),
            ..GenerationOptions::default()
        };
        let mut worst = 0.0_f32;
        for prompt in [
            "Écris une fonction Rust qui inverse une chaîne.",
            "Explique en trois phrases pourquoi le ciel est bleu.",
        ] {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model":"local", "messages":[{"role":"user","content":prompt}]
            }))
            .expect("request");
            let ids = loaded.prepare(&request, 48).expect("prompt").tokens;
            // One prefill per path: a clone shares the Metal states mutated in place.
            let prefill = || {
                decoder
                    .prefill_prompt_state_uncached(&ids)
                    .expect("prefill")
            };
            let ar = decoder
                .generate_greedy_timed_from_prompt_state_with_options(
                    prefill(),
                    Duration::ZERO,
                    48,
                    &options,
                )
                .expect("ar")
                .tokens;
            let (output, entries) = decoder
                .generate_with_logprobs_from_prompt_state(
                    prefill(),
                    Duration::ZERO,
                    48,
                    &options,
                    5,
                    |_| true,
                )
                .expect("logprobs");
            let text = |tokens: &[usize]| {
                let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
                loaded.llm.assets.decode_tokens(&ids, false).expect("texte")
            };
            eprintln!(
                "AR : {:?}\nlogprobs : {:?}",
                text(&ar),
                text(&output.tokens)
            );
            assert_eq!(output.tokens, ar, "logprobs contre AR");
            if loaded.llm.mtp_active {
                let mtp = decoder
                    .generate_greedy_mtp_routed(
                        &ids,
                        48,
                        &options,
                        crate::serve::mtp::max_draft_tokens(),
                        false,
                        |_| true,
                    )
                    .expect("mtp")
                    .tokens;
                assert_eq!(mtp, ar, "MTP contre AR");
            }
            let mut text = ids.clone();
            text.extend(&output.tokens);
            let forced = decoder.prompt_logprobs(&text, 5).expect("score");
            for (entry, row) in entries.iter().zip(&forced[ids.len() - 1..]) {
                assert_eq!(entry.token, row.token);
                let mass: f32 = entry.top.iter().map(|(_, lp)| lp.exp()).sum();
                assert!(mass <= 1.0 + 1e-5, "masse top-5 {mass}");
                worst = worst.max((entry.logprob - row.logprob).abs());
            }
        }
        eprintln!("logprobs: |Δ| max decode contre teacher forcing = {worst:e}");
        // Overhead: median decode throughput over 3 passes of 128 tokens, without stop.
        let ids = loaded
            .prepare(
                &serde_json::from_value(serde_json::json!({
                    "model":"local",
                    "messages":[{"role":"user","content":"Raconte une longue histoire de pirates."}]
                }))
                .expect("request"),
                128,
            )
            .expect("prompt")
            .tokens;
        let free = GenerationOptions::default();
        let rate = |output: &saragossa::GenerationOutput| {
            output.timings.decode_tokens as f64 / output.timings.decode.as_secs_f64()
        };
        let median = |mut values: Vec<f64>| {
            values.sort_by(f64::total_cmp);
            values[values.len() / 2]
        };
        let (mut plain, mut with) = (Vec::new(), Vec::new());
        let prefill = || {
            decoder
                .prefill_prompt_state_uncached(&ids)
                .expect("prefill")
        };
        for _ in 0..3 {
            plain.push(rate(
                &decoder
                    .generate_greedy_timed_from_prompt_state_with_options(
                        prefill(),
                        Duration::ZERO,
                        128,
                        &free,
                    )
                    .expect("ar"),
            ));
            for top in [0, 20] {
                let (output, _) = decoder
                    .generate_with_logprobs_from_prompt_state(
                        prefill(),
                        Duration::ZERO,
                        128,
                        &free,
                        top,
                        |_| true,
                    )
                    .expect("logprobs");
                with.push((top, rate(&output)));
            }
        }
        let by_top = |top| {
            median(
                with.iter()
                    .filter(|(t, _)| *t == top)
                    .map(|(_, r)| *r)
                    .collect(),
            )
        };
        eprintln!(
            "decode throughput tok/s: AR {:.2}, logprobs top0 {:.2}, top20 {:.2}",
            median(plain),
            by_top(0),
            by_top(20)
        );
        assert!(worst <= 0.1, "{worst}");
        let text = "Le petit chat dort au soleil sur le rebord de la fenêtre, \
                    pendant que la pluie tombe doucement sur la ville.";
        let scored = loaded.score(text, 0).expect("score");
        let n = scored.logprobs.len() as f64;
        let ppl = (-scored
            .logprobs
            .iter()
            .map(|e| f64::from(e.logprob))
            .sum::<f64>()
            / n)
            .exp();
        let ids: Vec<usize> = loaded
            .llm
            .assets
            .encode_prompt_with_special(text)
            .expect("tokens")
            .into_iter()
            .map(|id| id as usize)
            .collect();
        let logits = decoder.teacher_forced_logits(&ids).expect("kl-eval");
        let (_, vocab) = logits.as_matrix().expect("matrice");
        let nll: f64 = logits
            .data()
            .chunks_exact(vocab)
            .zip(&ids[1..])
            .map(|(row, &target)| {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let z: f64 = row.iter().map(|v| f64::from(v - max).exp()).sum();
                f64::from(max) + z.ln() - f64::from(row[target])
            })
            .sum();
        let reference = (nll / n).exp();
        let relative = (ppl - reference).abs() / reference;
        eprintln!("perplexity score={ppl:.6} kl-eval={reference:.6} relative gap={relative:e}");
        assert!(relative <= 1e-4, "{relative}");
    }
}
