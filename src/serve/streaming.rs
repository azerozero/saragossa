//! Deltas texte sûrs pour les réponses SSE.

// Ces types sont aussi utilisés par le REPL sans transport HTTP.
#![cfg_attr(not(feature = "serve"), allow(dead_code))]

use std::time::Duration;

use saragossa::ModelAssets;

use super::error::{ServeError, ServeResult};
#[cfg(feature = "serve")]
use super::state::ServedCompletion;

#[cfg(test)]
pub(super) mod incremental_tests;

/// Métadonnées connues avant le premier token streamé.
#[derive(Debug)]
pub(crate) struct StreamingCompletionStart {
    /// Identifiant OpenAI du modèle.
    pub(super) model: String,
    /// Nombre de tokens prompt.
    pub(super) prompt_tokens: usize,
    /// Nombre de tokens repris d'un prompt déjà vu.
    pub(super) reused_prefix_tokens: usize,
    /// Durée du préfill déjà exécuté.
    pub(super) prefill: Duration,
}

impl StreamingCompletionStart {
    /// Renvoie les headers de diagnostic disponibles au démarrage du flux.
    pub(super) fn metric_headers(&self) -> Vec<(&'static str, String)> {
        vec![
            (
                "x-saragossa-prefill-ms",
                self.prefill.as_millis().to_string(),
            ),
            ("x-saragossa-decode-ms", "0".to_string()),
            ("x-saragossa-decode-tokens", "0".to_string()),
            ("x-saragossa-prompt-tokens", self.prompt_tokens.to_string()),
            (
                "x-saragossa-reused-prefix-tokens",
                self.reused_prefix_tokens.to_string(),
            ),
            ("x-saragossa-total-ms", self.prefill.as_millis().to_string()),
        ]
    }
}

/// Evénement produit par une complétion streamée.
pub(crate) enum CompletionStreamEvent<'a> {
    /// Signale que le préfill est terminé et que les headers peuvent partir.
    Start(&'a StreamingCompletionStart),
    /// Porte un delta texte prêt à écrire au client.
    Delta(&'a str),
    /// Signale une erreur terminale après démarrage du flux.
    TerminalError(&'a StreamTerminalError<'a>),
    /// Porte la log-probabilité du token suivant, émise avant son texte
    /// (requêtes `logprobs` seulement).
    #[cfg(feature = "serve")]
    Logprob(&'a super::protocol::LogprobEntry),
}

/// Erreur terminale sérialisable par chaque dialecte SSE.
pub(crate) struct StreamTerminalError<'a> {
    /// Message lisible par le client.
    pub(crate) message: &'a str,
    /// Type stable côté client.
    pub(crate) error_type: &'static str,
}

impl<'a> StreamTerminalError<'a> {
    /// Construit l'erreur terminale d'objet JSON tronqué.
    pub(crate) fn incomplete_json(message: &'a str) -> Self {
        Self {
            message,
            error_type: "incomplete_json",
        }
    }
}

/// Réponse streamée d'un client : reçoit les événements d'une complétion,
/// puis son issue. Le chemin solo et le lot partagent ainsi le même format
/// SSE par dialecte (OpenAI, Anthropic).
#[cfg(feature = "serve")]
pub(super) trait CompletionSink {
    /// Ecrit un événement ; une erreur arrête la génération de ce client.
    fn event(&mut self, event: CompletionStreamEvent<'_>) -> ServeResult<()>;

    /// Termine la réponse. Une erreur rendue n'a pas encore été écrite : la
    /// réponse n'a pas démarré, l'appelant envoie l'erreur HTTP.
    fn finish(&mut self, result: ServeResult<ServedCompletion>) -> ServeResult<()>;
}

/// Arrêt du decode non streamé sur stop texte, même règle que le streaming :
/// un stop dont les ids ne ferment aucune séquence coupe aussi le decode, d'où
/// contenu et usage identiques entre les deux modes.
pub(crate) struct TextStop<'a> {
    detokenizer: Option<StreamingTextDetokenizer<'a>>,
    error: Option<ServeError>,
}

impl<'a> TextStop<'a> {
    pub(crate) fn new(
        assets: &'a ModelAssets,
        stop_texts: &'a [String],
        max_tokens: usize,
    ) -> Self {
        Self {
            detokenizer: (!stop_texts.is_empty())
                .then(|| StreamingTextDetokenizer::new(assets, stop_texts, max_tokens)),
            error: None,
        }
    }

    /// `true` tant que la génération continue.
    pub(crate) fn push(&mut self, token: usize) -> bool {
        let Some(detokenizer) = self.detokenizer.as_mut() else {
            return true;
        };
        match detokenizer.push_token(token, &mut |_| Ok(())) {
            Ok(()) => !detokenizer.stopped(),
            Err(error) => {
                self.error = Some(error);
                false
            }
        }
    }

    /// Rend l'erreur de détokenisation qui a arrêté le decode, s'il y en a une.
    pub(crate) fn finish(self) -> ServeResult<()> {
        self.error.map_or(Ok(()), Err)
    }
}

pub(crate) struct StreamingTextDetokenizer<'a> {
    assets: &'a ModelAssets,
    stop_texts: &'a [String],
    generated: Vec<u32>,
    stream: Option<saragossa::tokenizer::ByteLevelDecodeStream<'a>>,
    decoded: String,
    stable_len: usize,
    max_stop_len: usize,
    fallback_decodes: usize,
    degraded: bool,
    controls: Vec<(u32, &'static str)>,
    emitter: StreamingTextEmitter,
    stopped: bool,
}

impl<'a> StreamingTextDetokenizer<'a> {
    pub(crate) fn new(
        assets: &'a ModelAssets,
        stop_texts: &'a [String],
        max_tokens: usize,
    ) -> Self {
        Self {
            assets,
            stop_texts,
            generated: Vec::with_capacity(max_tokens),
            stream: (!assets.config.is_gemma4())
                .then(|| assets.tokenizer.byte_level_decode_stream(true))
                .flatten(),
            decoded: String::new(),
            stable_len: 0,
            max_stop_len: stop_texts.iter().map(String::len).max().unwrap_or(0),
            fallback_decodes: 0,
            degraded: false,
            controls: completion_controls(assets),
            emitter: StreamingTextEmitter::default(),
            stopped: false,
        }
    }

    pub(crate) fn push_token(
        &mut self,
        token: usize,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        if self.stopped {
            return Ok(());
        }
        let token = u32::try_from(token)
            .map_err(|_| ServeError::args(format!("token généré hors plage: {token}")))?;
        self.generated.push(token);
        let previous_len = strip_empty_think_streaming(&self.decoded).len();
        if let Some(stream) = &mut self.stream {
            match stream.step(token) {
                Ok(delta) if stream.pending_tokens() <= 64 => {
                    self.decoded.truncate(self.stable_len);
                    if let Some(delta) = delta {
                        self.decoded.push_str(&delta);
                        self.stable_len = self.decoded.len();
                    } else {
                        self.decoded.push_str(&stream.pending_text()?);
                    }
                }
                // Une fenêtre pathologique (U+FFFD répété) ou une divergence
                // ne doit ni croître sans borne ni compromettre l'oracle.
                _ => {
                    self.degraded = true;
                    self.stream = None;
                }
            }
        }
        let incremental = self.stream.is_some();
        if !incremental {
            self.fallback_decodes += 1;
            let decoded = decode_with_controls(self.assets, &self.generated, &self.controls)?;
            self.emitter.check_prefix(
                strip_empty_think_streaming(&self.decoded),
                strip_empty_think_streaming(&decoded),
            )?;
            self.decoded = decoded;
            // Le décodage complet ferme une frontière ByteLevel dès qu'il ne
            // finit plus par U+FFFD. Repartir sans historique est alors exact :
            // aucun octet incomplet ne peut modifier ce préfixe par la suite.
            if self.degraded && !self.decoded.ends_with('\u{FFFD}') {
                self.stream = self.assets.tokenizer.byte_level_decode_stream(true);
                self.stable_len = self.decoded.len();
            }
        }
        let text = strip_empty_think_streaming(&self.decoded);
        // Un nouvel appariement commence au plus L-1 octets avant le delta.
        // Trois octets supplémentaires couvrent U+FFFD remplacé par un UTF-8
        // complété ; reculer à une frontière char coûte au plus trois octets.
        let mut start = if incremental {
            previous_len.saturating_sub(self.max_stop_len.saturating_add(3))
        } else {
            0 // Scanner tout le snapshot de repli, même au pas de reprise.
        };
        start = start.min(text.len());
        while !text.is_char_boundary(start) {
            start -= 1;
        }
        let stop = first_stop(&text[start..], self.stop_texts).map(|index| start + index);
        self.stopped = stop.is_some();
        let visible = &text[..stop.unwrap_or(text.len())];
        let hold = longest_stop_prefix_suffix_len(visible, self.stop_texts);
        let visible = &visible[..visible.len() - hold];
        self.emitter.emit_streaming(visible, on_event)
    }

    /// Une stop sequence texte est-elle apparue ? Le lot n'a pas l'arrêt sur
    /// séquence de tokens du solo : il arrête le flux sur ce signal.
    pub(crate) fn stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn finish(
        &mut self,
        content: &str,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        self.emitter
            .check_prefix(strip_empty_think_streaming(&self.decoded), content)?;
        self.emitter.emit_final(content, on_event)
    }
}

impl Drop for StreamingTextDetokenizer<'_> {
    fn drop(&mut self) {
        if self.degraded {
            eprintln!(
                "saragossa serve detokenizer fallback_decodes={} generated_tokens={}",
                self.fallback_decodes,
                self.generated.len()
            );
        }
    }
}

#[derive(Default)]
struct StreamingTextEmitter {
    emitted: usize,
    // Le préfixe de contrôle n'existe qu'en debug ; aucune copie en release.
    #[cfg(debug_assertions)]
    emitted_prefix: String,
}

impl StreamingTextEmitter {
    fn check_prefix(&self, previous: &str, next: &str) -> ServeResult<()> {
        if previous.get(..self.emitted) != next.get(..self.emitted) {
            return Err(ServeError::args(
                "désynchronisation du detokenizer streaming",
            ));
        }
        Ok(())
    }

    fn emit_streaming(
        &mut self,
        visible: &str,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        self.emit_until(visible, false, on_event)
    }

    fn emit_final(
        &mut self,
        visible: &str,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        self.emit_until(visible, true, on_event)
    }

    fn emit_until(
        &mut self,
        visible: &str,
        final_snapshot: bool,
        on_event: &mut impl FnMut(CompletionStreamEvent<'_>) -> ServeResult<()>,
    ) -> ServeResult<()> {
        #[cfg(debug_assertions)]
        debug_assert!(
            visible.starts_with(&self.emitted_prefix),
            "le texte doit prolonger le préfixe déjà émis"
        );
        let Some(delta) = visible.get(self.emitted..) else {
            return Err(ServeError::args(
                "désynchronisation du detokenizer streaming",
            ));
        };
        if delta.is_empty() {
            return Ok(());
        }
        if !final_snapshot && visible.ends_with('\u{FFFD}') {
            return Ok(());
        }
        on_event(CompletionStreamEvent::Delta(delta))?;
        #[cfg(debug_assertions)]
        self.emitted_prefix.push_str(delta);
        self.emitted = visible.len();
        Ok(())
    }
}

#[cfg(test)]
fn streaming_visible_text<'a>(decoded: &'a str, stop_texts: &[String]) -> &'a str {
    let text = strip_empty_think_streaming(decoded);
    let text = strip_after_first_stop(text, stop_texts);
    let hold = longest_stop_prefix_suffix_len(text, stop_texts);
    &text[..text.len().saturating_sub(hold)]
}

fn strip_empty_think_streaming(text: &str) -> &str {
    let prefix = saragossa::QWEN_EMPTY_THINK_BLOCK;
    if let Some(stripped) = text.strip_prefix(prefix) {
        return stripped;
    }
    if prefix.starts_with(text) {
        return "";
    }
    text
}

#[cfg(test)]
fn contains_stop(text: &str, stop_texts: &[String]) -> bool {
    stop_texts
        .iter()
        .any(|stop| !stop.is_empty() && text.contains(stop.as_str()))
}

fn first_stop(text: &str, stop_texts: &[String]) -> Option<usize> {
    stop_texts
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
}

#[cfg(test)]
fn strip_after_first_stop<'a>(text: &'a str, stop_texts: &[String]) -> &'a str {
    &text[..first_stop(text, stop_texts).unwrap_or(text.len())]
}

fn longest_stop_prefix_suffix_len(text: &str, stop_texts: &[String]) -> usize {
    let mut hold = 0;
    for stop in stop_texts.iter().filter(|stop| !stop.is_empty()) {
        for (index, _) in stop.char_indices().skip(1) {
            if text.ends_with(&stop[..index]) {
                hold = hold.max(index);
            }
        }
        if text.ends_with(stop) {
            hold = hold.max(stop.len());
        }
    }
    hold
}

/// Conserve les seuls tokens de contrôle nécessaires au parseur Gemma 4.
/// Les EOS et autres tokens spéciaux restent invisibles comme auparavant.
pub(super) fn decode_completion_tokens(assets: &ModelAssets, ids: &[u32]) -> ServeResult<String> {
    decode_with_controls(assets, ids, &completion_controls(assets))
}

fn completion_controls(assets: &ModelAssets) -> Vec<(u32, &'static str)> {
    if !assets.config.is_gemma4() {
        return Vec::new();
    }
    [
        "<|tool_call>",
        "<tool_call|>",
        "<|\"|>",
        "<|channel>",
        "<channel|>",
    ]
    .into_iter()
    .filter_map(|marker| assets.tokenizer.token_to_id(marker).map(|id| (id, marker)))
    .collect()
}

fn decode_with_controls(
    assets: &ModelAssets,
    ids: &[u32],
    controls: &[(u32, &'static str)],
) -> ServeResult<String> {
    if controls.is_empty() {
        return Ok(assets.decode_tokens(ids, true)?);
    }
    let mut out = String::new();
    let mut start = 0;
    for (index, id) in ids.iter().enumerate() {
        if let Some((_, marker)) = controls.iter().find(|(control, _)| control == id) {
            out.push_str(&assets.decode_tokens(&ids[start..index], true)?);
            out.push_str(marker);
            start = index + 1;
        }
    }
    out.push_str(&assets.decode_tokens(&ids[start..], true)?);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Le bloc think vide du template n'arrête pas un flux dont le stop est
    /// `\n\n` ; seul le texte visible compte.
    #[test]
    fn contains_stop_ignores_empty_think_block() {
        let stops = vec!["\n\n".to_string(), String::new()];
        let think = saragossa::QWEN_EMPTY_THINK_BLOCK;

        assert!(!contains_stop(strip_empty_think_streaming(think), &stops));
        assert!(!contains_stop(
            strip_empty_think_streaming(&format!("{think}Bonjour")),
            &stops
        ));
        assert!(contains_stop(
            strip_empty_think_streaming(&format!("{think}Bonjour\n\nSuite")),
            &stops
        ));
    }

    #[test]
    fn streamed_deltas_match_non_stream_oracle_without_model() {
        let stop_texts = vec![" STOP".to_string()];
        let final_decoded = format!("{}Bonjour STOP ignoré", saragossa::QWEN_EMPTY_THINK_BLOCK);
        let final_content = strip_text_stops(strip_empty_think(final_decoded.clone()), &stop_texts);
        let snapshots = [
            "<think>".to_string(),
            format!("{}Bon", saragossa::QWEN_EMPTY_THINK_BLOCK),
            format!("{}Bonjour S", saragossa::QWEN_EMPTY_THINK_BLOCK),
            format!("{}Bonjour ST", saragossa::QWEN_EMPTY_THINK_BLOCK),
            final_decoded,
        ];

        let streamed = collect_visible_deltas(&snapshots, &final_content, &stop_texts);

        assert_eq!(streamed, final_content);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "le texte doit prolonger le préfixe déjà émis")]
    fn emitter_rejects_rewritten_prefix_even_at_the_same_length() {
        let mut emitter = StreamingTextEmitter::default();
        emit_streaming_snapshot(&mut emitter, "abc", &mut Vec::new());
        emit_streaming_snapshot(&mut emitter, "abd", &mut Vec::new());
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "le texte doit prolonger le préfixe déjà émis")]
    fn emitter_rejects_rewritten_final_prefix() {
        let mut emitter = StreamingTextEmitter::default();
        emit_streaming_snapshot(&mut emitter, "abc", &mut Vec::new());
        emit_final_snapshot(&mut emitter, "abd suite", &mut Vec::new());
    }

    #[test]
    fn emitter_does_not_record_a_failed_delta() {
        let mut emitter = StreamingTextEmitter::default();
        assert!(emitter
            .emit_streaming("abc", &mut |_| Err(ServeError::args("échec du sink")))
            .is_err());
        let mut deltas = Vec::new();
        emit_streaming_snapshot(&mut emitter, "xyz", &mut deltas);
        assert_eq!(deltas, ["xyz"]);
    }

    #[test]
    fn emitter_holds_incomplete_utf8_replacement_until_snapshot_is_stable() {
        let mut emitter = StreamingTextEmitter::default();
        let mut deltas = Vec::new();

        emit_streaming_snapshot(&mut emitter, "…", &mut deltas);
        deltas.clear();
        emit_streaming_snapshot(&mut emitter, "…\u{FFFD}", &mut deltas);
        emit_streaming_snapshot(&mut emitter, "…é", &mut deltas);

        assert_eq!(deltas, vec!["é".to_string()]);
    }

    #[test]
    fn emitter_releases_legitimate_replacement_character_at_finish() {
        let mut emitter = StreamingTextEmitter::default();
        let mut deltas = Vec::new();

        emit_streaming_snapshot(&mut emitter, "abc", &mut deltas);
        emit_streaming_snapshot(&mut emitter, "abc\u{FFFD}", &mut deltas);
        emit_final_snapshot(&mut emitter, "abc\u{FFFD}", &mut deltas);

        assert_eq!(deltas.concat(), "abc\u{FFFD}");
        assert_eq!(deltas, vec!["abc".to_string(), "\u{FFFD}".to_string()]);
    }

    fn collect_visible_deltas(
        snapshots: &[String],
        final_content: &str,
        stop_texts: &[String],
    ) -> String {
        let mut emitter = StreamingTextEmitter::default();
        let mut streamed = String::new();
        for snapshot in snapshots {
            let visible = streaming_visible_text(snapshot, stop_texts);
            emitter
                .emit_streaming(visible, &mut |event| {
                    if let CompletionStreamEvent::Delta(delta) = event {
                        streamed.push_str(delta);
                    }
                    Ok(())
                })
                .expect("invariant: snapshot streaming valide");
        }
        emitter
            .emit_final(final_content, &mut |event| {
                if let CompletionStreamEvent::Delta(delta) = event {
                    streamed.push_str(delta);
                }
                Ok(())
            })
            .expect("invariant: final non-stream prolonge le flux");
        streamed
    }

    fn emit_streaming_snapshot(
        emitter: &mut StreamingTextEmitter,
        snapshot: &str,
        deltas: &mut Vec<String>,
    ) {
        emitter
            .emit_streaming(snapshot, &mut |event| {
                if let CompletionStreamEvent::Delta(delta) = event {
                    deltas.push(delta.to_string());
                }
                Ok(())
            })
            .expect("invariant: snapshot streaming valide");
    }

    fn emit_final_snapshot(
        emitter: &mut StreamingTextEmitter,
        snapshot: &str,
        deltas: &mut Vec<String>,
    ) {
        emitter
            .emit_final(snapshot, &mut |event| {
                if let CompletionStreamEvent::Delta(delta) = event {
                    deltas.push(delta.to_string());
                }
                Ok(())
            })
            .expect("invariant: snapshot final valide");
    }

    fn strip_empty_think(text: String) -> String {
        text.strip_prefix(saragossa::QWEN_EMPTY_THINK_BLOCK)
            .map_or(text.clone(), ToString::to_string)
    }

    fn strip_text_stops(text: String, stop_texts: &[String]) -> String {
        let Some(index) = stop_texts
            .iter()
            .filter(|stop| !stop.is_empty())
            .filter_map(|stop| text.find(stop))
            .min()
        else {
            return text;
        };
        text[..index].to_string()
    }
}
