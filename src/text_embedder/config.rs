//! Subset of the HF `config.json` (`BertModel`) that the forward pass needs.

use serde::Deserialize;
use std::path::Path;

use super::{TextEmbedError, TEXT_EMBED_DIM};

/// Minimal BERT config (the rest of `config.json` is ignored). The defaults
/// cover `multilingual-e5-small` if a key is missing (eps, pad).
#[derive(Debug, Clone, Deserialize)]
pub(super) struct BertConfig {
    /// Hidden size (= output dimension of the embedding). E5-small = 384.
    pub hidden_size: i32,
    /// Number of transformer layers. E5-small = 12.
    pub num_hidden_layers: i32,
    /// Number of attention heads. E5-small = 12.
    pub num_attention_heads: i32,
    /// LayerNorm epsilon. BERT/E5 = 1e-12.
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f32,
    /// Padding token id (E5 = 0). Used as the fallback for an empty input.
    #[serde(default)]
    pub pad_token_id: u32,
}

impl BertConfig {
    pub(super) fn from_file(path: &Path) -> Result<Self, TextEmbedError> {
        let config: Self = serde_json::from_reader(std::fs::File::open(path).map_err(|error| {
            TextEmbedError::Config(format!("opening {}: {error}", path.display()))
        })?)
        .map_err(|error| TextEmbedError::Config(format!("parsing config.json: {error}")))?;
        if config.hidden_size as usize != TEXT_EMBED_DIM {
            return Err(TextEmbedError::Config(format!(
                "hidden_size={} expected {TEXT_EMBED_DIM} (port is fixed to e5-small)",
                config.hidden_size
            )));
        }
        if config.num_hidden_layers <= 0
            || config.num_attention_heads <= 0
            || config.hidden_size % config.num_attention_heads != 0
            || !config.layer_norm_eps.is_finite()
            || config.layer_norm_eps <= 0.0
        {
            return Err(TextEmbedError::Config(
                "invalid BERT layers, attention heads or layer_norm_eps".to_string(),
            ));
        }
        Ok(config)
    }
}

fn default_eps() -> f32 {
    1e-12
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_e5_small_config_subset() {
        // Real excerpt of the e5-small config.json: unknown keys are ignored,
        // missing keys (eps is given here) take their documented default.
        let cfg: BertConfig = serde_json::from_str(
            r#"{
                "architectures": ["BertModel"],
                "hidden_size": 384,
                "num_hidden_layers": 12,
                "num_attention_heads": 12,
                "layer_norm_eps": 1e-12,
                "pad_token_id": 0,
                "vocab_size": 250037
            }"#,
        )
        .expect("invariant: valid subset");
        assert_eq!(cfg.hidden_size, 384);
        assert_eq!(cfg.num_hidden_layers, 12);
        assert_eq!(cfg.num_attention_heads, 12);
        assert_eq!(cfg.pad_token_id, 0);
        assert!(cfg.layer_norm_eps > 0.0);
    }

    #[test]
    fn missing_optional_keys_take_defaults() {
        let cfg: BertConfig = serde_json::from_str(
            r#"{"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2}"#,
        )
        .expect("invariant: optional keys missing");
        assert_eq!(cfg.layer_norm_eps, 1e-12);
        assert_eq!(cfg.pad_token_id, 0);
    }
}
