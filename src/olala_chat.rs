//! Chat Olala (OVH Olala-v1.0) pour `saragossa run` et `saragossa serve`.
//!
//! [`OlalaChat`] tient la session résidente Metal (état amont arrondi), le
//! tokenizer et les tokens d'arrêt (`<|im_end|>`, `<|endoftext|>`, EOS de la
//! config). Le texte généré garde ses marqueurs de canal ; [`OlalaChannels`]
//! le découpe en flux `analysis` (raisonnement), `final` (réponse) et `tools`
//! (appels XML `<toolcalls>`), le prompt de génération ouvrant `analysis`.

use std::path::Path;

/// Vrai si `dir/config.json` déclare `model_type = "olala"`.
pub fn is_olala_model_dir(dir: &Path) -> bool {
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .is_some_and(|c| c.get("model_type").and_then(serde_json::Value::as_str) == Some("olala"))
}

/// Octets résidents estimés d'un checkpoint Olala chargé sur Metal : poids f32
/// sauf experts, embeddings et lm_head gardés en bf16, anneau KV bf16 des
/// couches V (`W + morceau` lignes), intermédiaires f32 d'un morceau de
/// prefill et transitoire de conversion du plus gros tenseur en f32. Le
/// morceau est compté à son maximum (1024 tokens).
pub fn resident_bytes(ckpt: &crate::qwen_loader::olala::OlalaCheckpoint) -> u64 {
    use crate::qwen_loader::olala::OlalaLayerKind;
    let c = &ckpt.config;
    let mut total = 0_u64;
    let mut largest = 0_u64;
    for (name, shape) in ckpt.tensor_shapes() {
        let elems = shape.iter().product::<usize>() as u64;
        let bf16 = name.contains(".experts.")
            || name == "model.embedding.weight"
            || name == "lm_head.weight";
        total += elems * if bf16 { 2 } else { 4 };
        largest = largest.max(elems * 4);
    }
    let attention = c
        .layer_kinds
        .iter()
        .filter(|k| **k == OlalaLayerKind::Attention)
        .count() as u64;
    const CHUNK: u64 = 1024;
    let kv = 2 * (c.window as u64 + CHUNK) * (c.noise_heads() * c.head_dim) as u64 * 2;
    // Par token d'un morceau : projection, q, ctx et gate V (au plus
    // 5·heads·head_dim), projection et q/k/x Mamba, fin de bloc.
    let mamba_rows = (c.in_proj_width() + c.in_proj_dyn_width()) as u64
        + 2 * (c.mamba_heads() * c.mimo * c.mamba_state) as u64
        + 2 * (c.mamba_heads() * c.mamba_headdim) as u64;
    let moe_rows = (6 * c.hidden + 2 * c.routed_dim + c.top_k * (c.routed_inter + 1)) as u64
        + c.shared_inter as u64;
    let per_token = 4 * (mamba_rows + moe_rows + (5 * c.heads * c.head_dim) as u64);
    let scores = 4 * (16_u64 << 20).max((c.heads * (c.window + 1)) as u64);
    total + attention * kv + CHUNK * per_token + scores + largest
}

/// [`resident_bytes`] du checkpoint de `dir`.
///
/// # Errors
///
/// Renvoie une erreur si le checkpoint est illisible ou refusé.
pub fn resident_bytes_of_dir(dir: &Path) -> crate::Result<u64> {
    crate::qwen_loader::olala::OlalaCheckpoint::open(dir).map(|ckpt| resident_bytes(&ckpt))
}

const CHANNEL_START: &str = "<|channel_start|>";
const CONTENT: &str = "<|content|>";
const CHANNEL_END: &str = "<|channel_end|>";

/// Canal de sortie d'Olala.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OlalaChannel {
    /// Raisonnement privé (`analysis`).
    Analysis,
    /// Réponse visible (`final`, et tout texte hors canal).
    Final,
    /// Appels d'outils XML (`tools`).
    Tools,
}

impl OlalaChannel {
    fn from_name(name: &str) -> Self {
        match name.trim() {
            "analysis" => Self::Analysis,
            "tools" => Self::Tools,
            _ => Self::Final,
        }
    }
}

enum Cursor {
    In(OlalaChannel),
    /// Après `<|channel_end|>`, avant le canal suivant.
    Between,
    /// Nom de canal en cours, entre `<|channel_start|>` et `<|content|>`.
    Header,
}

/// Découpe en flux le texte généré par canal.
pub struct OlalaChannels {
    cursor: Cursor,
    pending: String,
    name: String,
}

impl Default for OlalaChannels {
    fn default() -> Self {
        Self {
            cursor: Cursor::In(OlalaChannel::Analysis),
            pending: String::new(),
            name: String::new(),
        }
    }
}

/// Longueur du plus long suffixe de `text` qui commence `marker`.
fn partial_marker(text: &str, marker: &str) -> usize {
    (1..marker.len().min(text.len() + 1))
        .rev()
        .find(|&n| {
            text.is_char_boundary(text.len() - n) && marker.starts_with(&text[text.len() - n..])
        })
        .unwrap_or(0)
}

impl OlalaChannels {
    /// Ajoute `delta` et renvoie les morceaux de texte complets par canal.
    pub fn push(&mut self, delta: &str) -> Vec<(OlalaChannel, String)> {
        self.pending.push_str(delta);
        let mut out = Vec::new();
        loop {
            // Dans un canal, `<|channel_start|>` vaut fin implicite : c'est le
            // cas après une invite qui ferme déjà `analysis` (effort `none`).
            let markers: &[&str] = match self.cursor {
                Cursor::In(_) => &[CHANNEL_END, CHANNEL_START],
                Cursor::Between => &[CHANNEL_START],
                Cursor::Header => &[CONTENT],
            };
            let found = markers
                .iter()
                .filter_map(|m| self.pending.find(m).map(|at| (at, *m)))
                .min_by_key(|(at, _)| *at);
            let Some((at, marker)) = found else {
                let keep = markers
                    .iter()
                    .map(|m| partial_marker(&self.pending, m))
                    .max()
                    .unwrap_or(0);
                let ready = self.pending.len() - keep;
                let text: String = self.pending.drain(..ready).collect();
                self.emit(text, &mut out);
                return out;
            };
            let text: String = self.pending.drain(..at).collect();
            self.pending.drain(..marker.len());
            self.emit(text, &mut out);
            self.cursor = match self.cursor {
                Cursor::In(_) if marker == CHANNEL_START => Cursor::Header,
                Cursor::In(_) => Cursor::Between,
                Cursor::Between => Cursor::Header,
                Cursor::Header => {
                    Cursor::In(OlalaChannel::from_name(&std::mem::take(&mut self.name)))
                }
            };
        }
    }

    /// Vide le reste (marqueur partiel compris) dans le canal courant ; un nom
    /// de canal resté ouvert est rendu comme réponse.
    pub fn finish(&mut self) -> Vec<(OlalaChannel, String)> {
        let mut out = Vec::new();
        let text = std::mem::take(&mut self.pending);
        self.emit(text, &mut out);
        if matches!(self.cursor, Cursor::Header) && !self.name.is_empty() {
            out.push((OlalaChannel::Final, std::mem::take(&mut self.name)));
        }
        out
    }

    fn emit(&mut self, text: String, out: &mut Vec<(OlalaChannel, String)>) {
        if text.is_empty() {
            return;
        }
        match self.cursor {
            Cursor::In(channel) => out.push((channel, text)),
            // Texte hors canal : gardé comme réponse plutôt que perdu.
            Cursor::Between if !text.trim().is_empty() => out.push((OlalaChannel::Final, text)),
            Cursor::Between => {}
            Cursor::Header => self.name.push_str(&text),
        }
    }

    /// Découpe un texte complet : `(raisonnement, réponse, outils)`.
    pub fn split(text: &str) -> (String, String, String) {
        let mut parser = Self::default();
        let mut parts = parser.push(text);
        parts.extend(parser.finish());
        let mut out = (String::new(), String::new(), String::new());
        for (channel, text) in parts {
            match channel {
                OlalaChannel::Analysis => out.0.push_str(&text),
                OlalaChannel::Final => out.1.push_str(&text),
                OlalaChannel::Tools => out.2.push_str(&text),
            }
        }
        out
    }
}

/// Appel d'outil lu dans le canal `tools`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OlalaToolCall {
    pub id: String,
    pub name: String,
    /// Arguments JSON bruts.
    pub arguments: String,
}

fn between<'a>(text: &'a str, open: &str, close: &str) -> Option<(&'a str, &'a str)> {
    let start = text.find(open)? + open.len();
    let end = start + text[start..].find(close)?;
    Some((&text[start..end], &text[end + close.len()..]))
}

/// Lit les `<call id="…"><name>…</name><arguments>…</arguments></call>` du
/// canal `tools` (forme de la consigne système) ; un appel incomplet est ignoré.
pub fn parse_olala_tool_calls(text: &str) -> Vec<OlalaToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((call, after)) = between(rest, "<call", "</call>") {
        rest = after;
        let id = between(call, "id=\"", "\"").map(|(id, _)| id.to_owned());
        let name = between(call, "<name>", "</name>").map(|(n, _)| n.trim().to_owned());
        let arguments =
            between(call, "<arguments>", "</arguments>").map(|(a, _)| a.trim().to_owned());
        if let (Some(name), Some(arguments)) = (name, arguments) {
            let id = id.unwrap_or_else(|| format!("call_{}", calls.len()));
            calls.push(OlalaToolCall {
                id,
                name,
                arguments,
            });
        }
    }
    calls
}

#[cfg(gpu_metal)]
pub use engine::{OlalaChat, OlalaCompletion};

#[cfg(gpu_metal)]
mod engine {
    use std::path::Path;
    use std::time::{Duration, Instant};

    use crate::decode_resident::{OlalaSampling, OlalaSession, OlalaStateMode};
    use crate::olala_ref::OlalaReference;
    use crate::qwen_loader::olala::OlalaCheckpoint;
    use crate::{
        ChatTemplateMessage, GenerationOptions, InferError, MemoryGuard, Result, RustTokenizer,
    };

    /// Résultat d'une génération : texte avec marqueurs de canal.
    #[derive(Debug)]
    pub struct OlalaCompletion {
        pub text: String,
        pub tokens: Vec<usize>,
        /// Arrêt sur un token de fin (`stop`) plutôt que sur `max_tokens`.
        pub stopped: bool,
        pub prefill: Duration,
        pub decode: Duration,
    }

    /// Modèle Olala chargé : session résidente et tokenizer.
    pub struct OlalaChat {
        session: OlalaSession,
        tokenizer: RustTokenizer,
        stop: Vec<usize>,
        max_context: usize,
    }

    fn sampling(options: &GenerationOptions) -> Option<OlalaSampling> {
        (options.temperature > f32::EPSILON).then_some(OlalaSampling {
            temperature: options.temperature,
            top_p: options.top_p,
            top_k: options.top_k,
            seed: options.seed,
        })
    }

    impl OlalaChat {
        /// Charge `dir` (config, `model.safetensors`, `tokenizer.json`) sur
        /// Metal après admission mémoire par `guard`.
        ///
        /// # Errors
        ///
        /// Renvoie une erreur de config, de garde mémoire, de lecture ou Metal.
        pub fn load(dir: &Path, guard: &MemoryGuard) -> Result<Self> {
            let ckpt = OlalaCheckpoint::open(dir)?;
            let max_context = ckpt.config.max_positions;
            let eos = usize::try_from(ckpt.config.eos)
                .map_err(|_| InferError::Config("olala : eos_token_id hors plage".into()))?;
            let reference = OlalaReference::new(ckpt);
            let session = OlalaSession::new(&reference, OlalaStateMode::Upstream, guard)?;
            let tokenizer = RustTokenizer::from_file(dir.join("tokenizer.json"))?;
            let mut stop = vec![eos];
            for marker in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(id) = tokenizer.token_to_id(marker) {
                    stop.push(id as usize);
                }
            }
            Ok(Self {
                session,
                tokenizer,
                stop,
                max_context,
            })
        }

        /// Contexte maximal prompt + génération (`max_position_embeddings`
        /// de la config, 100 000 pour Olala-v1.0-mini).
        pub fn max_context(&self) -> usize {
            self.max_context
        }

        /// Vérifie les options de sampling sans rien exécuter.
        ///
        /// # Errors
        ///
        /// Renvoie une erreur de config hors domaine du sampler GPU.
        pub fn check_options(&self, options: &GenerationOptions) -> Result<()> {
            sampling(options).map_or(Ok(()), |s| s.check())
        }

        /// Rend et tokenise `messages` avec l'invite de génération.
        ///
        /// # Errors
        ///
        /// Renvoie une erreur si le tokenizer rejette le texte.
        pub fn encode_chat(
            &self,
            messages: &[ChatTemplateMessage],
            tools: &[String],
            reasoning_effort: Option<&str>,
        ) -> Result<Vec<usize>> {
            let text =
                crate::chat_template::render_olala_chat(messages, tools, true, reasoning_effort);
            Ok(self
                .tokenizer
                .encode(&text)?
                .into_iter()
                .map(|id| id as usize)
                .collect())
        }

        /// Génère au plus `max_tokens` après `prompt` (greedy si température
        /// nulle) ; `on_text` reçoit chaque delta de texte (marqueurs gardés)
        /// et renvoie faux pour arrêter.
        ///
        /// # Errors
        ///
        /// Renvoie une erreur sur prompt vide, sampler invalide ou échec Metal.
        pub fn generate(
            &mut self,
            prompt: &[usize],
            max_tokens: usize,
            options: &GenerationOptions,
            mut on_text: impl FnMut(&str) -> bool,
        ) -> Result<OlalaCompletion> {
            let sampling = sampling(options);
            let started = Instant::now();
            let mut first = None;
            let mut text = String::new();
            let mut ids: Vec<u32> = Vec::new();
            let mut failure = None;
            let stop = self.stop.clone();
            let tokenizer = &self.tokenizer;
            let tokens = self
                .session
                .generate(prompt, max_tokens, &stop, sampling, |token| {
                    first.get_or_insert_with(Instant::now);
                    ids.push(token as u32);
                    // ponytail: décodage complet à chaque token (O(n²)) ;
                    // détokeniseur incrémental si les réponses s'allongent.
                    match tokenizer.decode(&ids, false) {
                        Ok(all) if !all.ends_with('\u{fffd}') => {
                            let delta = all.get(text.len()..).unwrap_or("").to_owned();
                            text = all;
                            delta.is_empty() || on_text(&delta)
                        }
                        Ok(_) => true,
                        Err(error) => {
                            failure = Some(error);
                            false
                        }
                    }
                })?;
            if let Some(error) = failure {
                return Err(error);
            }
            let stopped = tokens.last().is_some_and(|t| stop.contains(t));
            let first = first.unwrap_or_else(Instant::now);
            Ok(OlalaCompletion {
                text,
                tokens,
                stopped,
                prefill: first.duration_since(started),
                decode: first.elapsed(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_split_across_deltas() {
        let text = "pense<|channel_end|><|channel_start|>final<|content|>Rome.<|channel_end|>";
        for cut in 0..=text.len() {
            if !text.is_char_boundary(cut) {
                continue;
            }
            let mut parser = OlalaChannels::default();
            let mut parts = parser.push(&text[..cut]);
            parts.extend(parser.push(&text[cut..]));
            parts.extend(parser.finish());
            let (mut reasoning, mut answer) = (String::new(), String::new());
            for (channel, t) in parts {
                match channel {
                    OlalaChannel::Analysis => reasoning.push_str(&t),
                    OlalaChannel::Final => answer.push_str(&t),
                    OlalaChannel::Tools => panic!("canal tools inattendu"),
                }
            }
            assert_eq!(
                (reasoning.as_str(), answer.as_str()),
                ("pense", "Rome."),
                "coupe {cut}"
            );
        }
    }

    #[test]
    fn channel_start_closes_the_current_channel() {
        // Invite à effort `none` : `analysis` déjà fermé, le modèle ouvre `final`.
        let text = "<|channel_start|>final<|content|>Rome.<|channel_end|>";
        for cut in 0..=text.len() {
            let mut parser = OlalaChannels::default();
            let mut parts = parser.push(&text[..cut]);
            parts.extend(parser.push(&text[cut..]));
            parts.extend(parser.finish());
            assert_eq!(
                by_channel(&parts),
                (String::new(), "Rome.".to_string()),
                "coupe {cut}"
            );
        }
        assert_eq!(
            OlalaChannels::split("a<|channel_start|>final<|content|>b"),
            ("a".into(), "b".into(), String::new())
        );
    }

    #[test]
    fn unfinished_header_is_kept_as_answer() {
        let (reasoning, answer, _) = OlalaChannels::split("r<|channel_end|><|channel_start|>fin");
        assert_eq!((reasoning.as_str(), answer.as_str()), ("r", "fin"));
    }

    fn by_channel(parts: &[(OlalaChannel, String)]) -> (String, String) {
        let pick = |c: OlalaChannel| -> String {
            parts
                .iter()
                .filter(|(ch, _)| *ch == c)
                .map(|(_, t)| t.as_str())
                .collect()
        };
        (pick(OlalaChannel::Analysis), pick(OlalaChannel::Final))
    }

    #[test]
    fn tool_calls_are_parsed_from_tools_channel() {
        let text = "<|channel_end|><|channel_start|>tools<|content|><toolcalls><call id=\"call_1\"><name>meteo</name><arguments>{\"ville\": \"Lyon\"}</arguments></call><call><name>x</name></call></toolcalls><|channel_end|>";
        let (reasoning, answer, tools) = OlalaChannels::split(text);
        assert!(reasoning.is_empty() && answer.is_empty());
        assert_eq!(
            parse_olala_tool_calls(&tools),
            vec![OlalaToolCall {
                id: "call_1".into(),
                name: "meteo".into(),
                arguments: "{\"ville\": \"Lyon\"}".into(),
            }]
        );
    }
}
