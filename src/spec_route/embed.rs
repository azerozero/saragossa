//! Code/prose classifier on `multilingual-e5-small` embeddings (opt-in
//! `SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR=<local snapshot>`), to route
//! non-Latin prose to MTP as well. No download: without a valid directory,
//! the "Latin script" rule stays in place.
//!
//! Reference examples per class and per language (`refs.json`), score =
//! mean of the `K` best cosines on the code side minus the prose side. MTP only
//! if the score falls below `-MARGIN`: the ambiguous case stays on DFlash.

use std::sync::OnceLock;

use crate::text_embedder::{TextEmbedError, TextEmbedder, TEXT_EMBED_DIM};

const REFS: &str = include_str!("refs.json");
const K: usize = 5;
/// Mean cosine gap below which the instruction is considered ambiguous.
const MARGIN: f32 = 0.01;
/// Only the end of the message is encoded: the instruction is there, and the cost of the
/// forward grows with length (at most 512 tokens for E5).
const TAIL_CHARS: usize = 600;

type Embedding = [f32; TEXT_EMBED_DIM];

/// Embedder and references, encoded once at load.
pub struct EmbedRouter {
    embedder: TextEmbedder,
    code: Vec<Embedding>,
    prose: Vec<Embedding>,
}

impl EmbedRouter {
    /// Loads the local embedder and encodes the references.
    ///
    /// # Errors
    ///
    /// Embedder loading error, encoding error or malformed references.
    pub fn load(model_dir: &std::path::Path) -> Result<Self, TextEmbedError> {
        let embedder = TextEmbedder::load_local(model_dir)?;
        let refs: serde_json::Value = serde_json::from_str(REFS)
            .map_err(|error| TextEmbedError::Config(format!("refs.json : {error}")))?;
        let encode = |class: &str| -> Result<Vec<Embedding>, TextEmbedError> {
            let languages = refs
                .get(class)
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| {
                    TextEmbedError::Config(format!("refs.json : classe {class} absente"))
                })?;
            languages
                .values()
                .filter_map(serde_json::Value::as_array)
                .flatten()
                .filter_map(serde_json::Value::as_str)
                .map(|text| embedder.embed_query(text))
                .collect()
        };
        let code = encode("code")?;
        let prose = encode("prose")?;
        Ok(Self {
            embedder,
            code,
            prose,
        })
    }

    /// Code score minus prose score, positive when the instruction looks like code.
    ///
    /// # Errors
    ///
    /// Text encoding error.
    pub fn score(&self, text: &str) -> Result<f32, TextEmbedError> {
        let start = text
            .char_indices()
            .rev()
            .nth(TAIL_CHARS - 1)
            .map_or(0, |(index, _)| index);
        let query = self.embedder.embed_query(&text[start..])?;
        Ok(top_k_mean(&query, &self.code) - top_k_mean(&query, &self.prose))
    }

    /// True only if the instruction is clearly prose; an encoding
    /// error counts as ambiguous.
    pub fn is_prose(&self, text: &str) -> bool {
        self.score(text).is_ok_and(|score| score < -MARGIN)
    }
}

fn top_k_mean(query: &Embedding, refs: &[Embedding]) -> f32 {
    let mut scores: Vec<f32> = refs
        .iter()
        .map(|reference| query.iter().zip(reference).map(|(a, b)| a * b).sum())
        .collect();
    scores.sort_unstable_by(|a, b| b.total_cmp(a));
    let top = &scores[..K.min(scores.len())];
    top.iter().sum::<f32>() / top.len().max(1) as f32
}

/// Router loaded on first use from `SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR`,
/// `None` without the variable or if loading fails (message on stderr).
pub fn router() -> Option<&'static EmbedRouter> {
    static ROUTER: OnceLock<Option<EmbedRouter>> = OnceLock::new();
    ROUTER
        .get_or_init(|| {
            let dir = crate::runtime_flags::spec_route_embed_dir()?;
            EmbedRouter::load(&dir)
                .map_err(|error| {
                    eprintln!("embedding routing disabled ({}): {error}", dir.display());
                })
                .ok()
        })
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::EmbedRouter;

    /// Accuracy and latency on the held-out multilingual set
    /// (`tools/fixtures/spec_route_embed_test.json`, distinct from `refs.json`).
    /// Requires `SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR` (local e5-small snapshot).
    #[test]
    #[ignore = "local multilingual-e5-small weights required"]
    fn embed_router_accuracy_and_latency() -> Result<(), Box<dyn std::error::Error>> {
        let Some(dir) = crate::runtime_flags::spec_route_embed_dir() else {
            eprintln!("skip : SARAGOSSA_RUST_SPEC_ROUTE_EMBED_DIR absent");
            return Ok(());
        };
        let router = EmbedRouter::load(&dir)?;
        let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../tools/fixtures/spec_route_embed_test.json"
        ))?;
        assert!(cases.len() >= 60);
        let (mut right, mut prose_to_dflash, mut code_to_mtp) = (0, 0, 0);
        let mut latencies = Vec::new();
        for case in &cases {
            let text = case["text"].as_str().ok_or("text")?;
            let is_code = case["class"] == "code";
            let started = std::time::Instant::now();
            let prose = router.is_prose(text);
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
            match (is_code, prose) {
                (true, false) | (false, true) => right += 1,
                (false, false) => prose_to_dflash += 1,
                (true, true) => {
                    code_to_mtp += 1;
                    eprintln!("code classified as prose: {text}");
                }
            }
        }
        latencies.sort_by(f64::total_cmp);
        eprintln!(
            "embed_router n={} correct={right} prose→DFlash={prose_to_dflash} code→MTP={code_to_mtp} \
             median latency={:.2} ms p95={:.2} ms",
            cases.len(),
            latencies[latencies.len() / 2],
            latencies[latencies.len() * 95 / 100]
        );
        assert_eq!(code_to_mtp, 0, "code sent to MTP loses the DFlash gain");
        Ok(())
    }
}
