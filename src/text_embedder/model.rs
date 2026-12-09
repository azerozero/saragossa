//! Semantic embedder: **multilingual BERT** (`intfloat/multilingual-e5-small`)
//! in **pure Rust f32 CPU**, masked mean-pooling + L2-normalize.
//!
//! ## Forward pipeline
//!
//!   ids `[L]` + mask `[L]`
//!     └─ embeddings : `word[ids] + position[0..L] + token_type[0]` → LayerNorm
//!     └─ N=12 BertLayer : (non-causal self-attn + add&LN) ; (FFN gelu + add&LN)
//!     └─ MASKED mean-pooling: Σ(h · mask) / Σmask  (E5 = mean of tokens, NOT CLS)
//!     └─ L2-normalize → unit vector `[384]`
//!
//! ## Parity
//!
//! Same f32 weights, same ops, same pipeline order as the original mlx-rs
//! port; only the reduction order (CPU vs GPU) and the erf approximation
//! differ (~1e-6 relative). Parity is MEASURED on the reti side (golden test
//! `embed_parity_rust_vs_golden` in `src/memory/embed_rust.rs`): cosine per
//! sentence and top-5 rank, never assumed.

use std::path::Path;

use super::config::BertConfig;
use super::error::TextEmbedError;
use super::math::{dot, gelu_inplace, layer_norm_inplace, linear, softmax_inplace};
use super::weights::{BertLayerW, BertWeights};
use rayon::prelude::*;
use tokenizers::Tokenizer;

/// HF repo of the default embedding model. `multilingual-e5-small` (MIT,
/// 384-dim, multilingual). First use downloads ~470 MB into the HF cache.
pub const DEFAULT_TEXT_EMBED_REPO: &str = "intfloat/multilingual-e5-small";

/// Output dimensionality of the model (`hidden_size`). Must stay consistent
/// with `EMBED_DIM_SEMANTIC` in `src/memory`. E5-small = 384.
pub const TEXT_EMBED_DIM: usize = 384;

/// Length cap in tokens. E5 tops out at 512 (`max_position_embeddings`); a
/// short conversation turn fits well below it. We truncate as a safeguard.
const MAX_TOKENS: usize = 512;

/// Semantic text embedder loaded in memory (f32 CPU weights + tokenizer).
///
/// **Concurrency**: everything is CPU and `&self` (the forward pass mutates
/// nothing), so it is `Send + Sync` and needs no lock. Internal parallelism
/// goes through the global rayon pool (shared with the rest of `saragossa`).
pub struct TextEmbedder {
    w: BertWeights,
    cfg: BertConfig,
    tokenizer: Tokenizer,
}

impl TextEmbedder {
    /// Loads the embedder from a local directory containing `config.json`,
    /// `tokenizer.json` and `model.safetensors` (an HF snapshot already
    /// resolved by the caller; same idiom as `WhisperModel::from_model_dir` /
    /// `TtsModel::load_local`).
    ///
    /// # Errors
    ///
    /// - [`TextEmbedError::Config`] / [`TextEmbedError::Tokenizer`] /
    ///   [`TextEmbedError::Weights`] if an artifact is unreadable, a weight
    ///   key is missing or a shape is inconsistent.
    pub fn load_local(model_dir: impl AsRef<Path>) -> Result<Self, TextEmbedError> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        let tokenizer_path = model_dir.join("tokenizer.json");
        let weights_path = model_dir.join("model.safetensors");

        let cfg: BertConfig =
            serde_json::from_reader(std::fs::File::open(&config_path).map_err(|e| {
                TextEmbedError::Config(format!("opening {}: {e}", config_path.display()))
            })?)
            .map_err(|e| TextEmbedError::Config(format!("parsing config.json: {e}")))?;

        // Guard: only the 384-dim BERT body is ported; any other hidden_size
        // would surface inconsistent shapes in the forward pass, so we fail
        // early with a clear error.
        if cfg.hidden_size as usize != TEXT_EMBED_DIM {
            return Err(TextEmbedError::Config(format!(
                "hidden_size={} expected {TEXT_EMBED_DIM} (port is fixed to e5-small)",
                cfg.hidden_size
            )));
        }

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| TextEmbedError::Tokenizer(format!("{e}")))?;

        let buf = std::fs::read(&weights_path)
            .map_err(|e| TextEmbedError::Weights(format!("reading model.safetensors: {e}")))?;
        // NOTE: transient RAM peak is ~2x the weight size (raw buffer + typed f32
        // copies) during loading; ~470 MB stay resident afterwards.
        let w = BertWeights::from_safetensors_bytes(
            &buf,
            cfg.hidden_size as usize,
            cfg.num_hidden_layers.max(0) as usize,
            cfg.num_attention_heads.max(0) as usize,
        )?;

        Ok(Self { w, cfg, tokenizer })
    }

    /// Embeds an E5 **query** (prefix `"query: "`). Use it on the recall side.
    ///
    /// # Errors
    ///
    /// [`TextEmbedError::Tokenizer`] if encoding fails (the CPU forward pass
    /// cannot fail, shapes are validated at load time).
    pub fn embed_query(&self, text: &str) -> Result<[f32; TEXT_EMBED_DIM], TextEmbedError> {
        self.embed_prefixed("query: ", text)
    }

    /// Embeds an E5 **passage** (prefix `"passage: "`). Use it on the storage
    /// side (conversation turns, indexed code chunks).
    ///
    /// # Errors
    ///
    /// See [`TextEmbedder::embed_query`].
    pub fn embed_passage(&self, text: &str) -> Result<[f32; TEXT_EMBED_DIM], TextEmbedError> {
        self.embed_prefixed("passage: ", text)
    }

    /// Tokenizes `prefix + text`, runs the BERT forward pass, masked mean-pool, L2-norm.
    fn embed_prefixed(
        &self,
        prefix: &str,
        text: &str,
    ) -> Result<[f32; TEXT_EMBED_DIM], TextEmbedError> {
        let full = format!("{prefix}{text}");
        // `encode(_, true)` adds the special tokens (<s> … </s>) that E5 expects.
        let enc = self
            .tokenizer
            .encode(full, true)
            .map_err(|e| TextEmbedError::Tokenizer(format!("encode: {e}")))?;

        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        let mut mask: Vec<f32> = enc.get_attention_mask().iter().map(|&m| m as f32).collect();
        // Empty text or a tokenizer returning 0 tokens: run the forward pass on a
        // sequence of at least 1 token (special tokens should prevent this, but
        // we make sure).
        if ids.is_empty() {
            ids.push(self.cfg.pad_token_id);
            mask.push(0.0);
        }
        let cap = MAX_TOKENS.min(self.w.max_pos);
        if ids.len() > cap {
            ids.truncate(cap);
            mask.truncate(cap);
        }
        // An out-of-vocab id cannot come from the tokenizer of the same repo; we
        // still report it as a clear error rather than an indexing panic.
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.w.vocab) {
            return Err(TextEmbedError::Tokenizer(format!(
                "id {bad} outside vocab ({}): tokenizer and weights are inconsistent",
                self.w.vocab
            )));
        }

        let pooled = self.forward(&ids, &mask);
        Ok(l2_normalize(&pooled))
    }

    /// Full forward pass: ids + mask → mean-pooled `[hidden]` vector.
    /// Infallible: ids are bounded to the vocab and shapes are validated at
    /// load time.
    fn forward(&self, ids: &[u32], mask: &[f32]) -> Vec<f32> {
        let l = ids.len();
        let h = self.w.h;
        let eps = self.cfg.layer_norm_eps;

        // ----- embeddings: word + position + token_type, then LayerNorm. -----
        let mut hs = vec![0.0f32; l * h];
        for (i, &id) in ids.iter().enumerate() {
            let word = &self.w.word[id as usize * h..(id as usize + 1) * h];
            let pos = &self.w.pos[i * h..(i + 1) * h];
            let dst = &mut hs[i * h..(i + 1) * h];
            for d in 0..h {
                dst[d] = word[d] + pos[d] + self.w.tok_type0[d];
            }
        }
        layer_norm_inplace(&mut hs, h, &self.w.ln_emb, eps);

        // ----- N BertLayers (post-LayerNorm). -----
        for layer in &self.w.layers {
            self.bert_layer(&mut hs, l, layer, eps);
        }

        // ----- masked mean-pooling: Σ(h · mask) / Σmask. -----
        let mut pooled = vec![0.0f32; h];
        for (row, &m) in hs.chunks_exact(h).zip(mask.iter()) {
            for (p, &v) in pooled.iter_mut().zip(row.iter()) {
                *p += v * m;
            }
        }
        // clamp >= 1e-9: an all-zero mask (degenerate input) must not divide by 0.
        let denom = mask.iter().sum::<f32>().max(1e-9);
        for p in pooled.iter_mut() {
            *p /= denom;
        }
        pooled
    }

    /// One BertLayer (post-LN): self-attn → add&LN → FFN(gelu) → add&LN.
    fn bert_layer(&self, hs: &mut [f32], l: usize, lw: &BertLayerW, eps: f32) {
        // Non-causal self-attention, then the output projection.
        let q = linear(hs, l, &lw.q);
        let k = linear(hs, l, &lw.k);
        let v = linear(hs, l, &lw.v);
        let ctx = self.attention(&q, &k, &v, l);
        let attn = linear(&ctx, l, &lw.o);
        add_inplace(hs, &attn);
        layer_norm_inplace(hs, self.w.h, &lw.ln_attn, eps);

        // FFN: intermediate.dense → gelu → output.dense.
        let mut ff = linear(hs, l, &lw.ff_in);
        gelu_inplace(&mut ff);
        let ff2 = linear(&ff, l, &lw.ff_out);
        add_inplace(hs, &ff2);
        layer_norm_inplace(hs, self.w.h, &lw.ln_ffn, eps);
    }

    /// BERT multi-head self-attention (non-causal): for each row i and each
    /// head, softmax(q·kᵀ·scale)·v over the head's columns (row-major `[L, h]`
    /// layout, head t = columns `t·hd..(t+1)·hd`). Parallelized per output row
    /// (deterministic). Returns the `[L, h]` context BEFORE
    /// `attention.output.dense` (applied by the caller).
    ///
    /// The padding mask is ignored, as in the mlx-rs port: one text per call
    /// and an exact-length sequence (no padding), so every token is valid and
    /// the masked mean-pool already handles the aggregation.
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], l: usize) -> Vec<f32> {
        let h = self.w.h;
        let nh = self.w.heads;
        let hd = h / nh;
        let scale = (hd as f32).powf(-0.5);

        let mut out = vec![0.0f32; l * h];
        out.par_chunks_mut(h).enumerate().for_each(|(i, orow)| {
            let mut scores = vec![0.0f32; l];
            for t in 0..nh {
                let off = t * hd;
                let qi = &q[i * h + off..i * h + off + hd];
                for (j, s) in scores.iter_mut().enumerate() {
                    *s = dot(qi, &k[j * h + off..j * h + off + hd]) * scale;
                }
                softmax_inplace(&mut scores);
                let ctx = &mut orow[off..off + hd];
                for (j, &p) in scores.iter().enumerate() {
                    let vj = &v[j * h + off..j * h + off + hd];
                    for (c, &x) in ctx.iter_mut().zip(vj.iter()) {
                        *c += p * x;
                    }
                }
            }
        });
        out
    }
}

/// Element-wise in-place addition (residual).
fn add_inplace(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len(), "residual: shapes differ");
    for (a, b) in x.iter_mut().zip(y.iter()) {
        *a += b;
    }
}

/// L2-normalizes the pooled vector into `[f32; TEXT_EMBED_DIM]` (cosine is then
/// a plain dot product). Floor of 1e-9: a zero vector stays zero, no NaN.
fn l2_normalize(v: &[f32]) -> [f32; TEXT_EMBED_DIM] {
    debug_assert_eq!(
        v.len(),
        TEXT_EMBED_DIM,
        "the forward pass must produce TEXT_EMBED_DIM"
    );
    let mut out = [0.0f32; TEXT_EMBED_DIM];
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    for (o, &x) in out.iter_mut().zip(v.iter()) {
        *o = x / norm;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::weights::BertWeights;
    use super::*;
    use safetensors::tensor::TensorView;
    use safetensors::Dtype;

    /// Builds a synthetic mini-BERT (h=8, 1 layer, 2 heads, vocab=16, max_pos=8,
    /// ffn=16) serialized as in-memory safetensors: exercises the WHOLE
    /// load + forward path with no network and no real checkpoint.
    fn tiny_bert() -> BertWeights {
        const H: usize = 8;
        const FFN: usize = 16;
        const VOCAB: usize = 16;
        const POS: usize = 8;

        // Small deterministic pseudo-random values (stable network).
        let gen = |n: usize, seed: u32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
                    ((x % 1000) as f32 / 1000.0 - 0.5) * 0.2
                })
                .collect()
        };

        let mut tensors: Vec<(String, Vec<f32>, Vec<usize>)> = vec![
            (
                "embeddings.word_embeddings.weight".into(),
                gen(VOCAB * H, 1),
                vec![VOCAB, H],
            ),
            (
                "embeddings.position_embeddings.weight".into(),
                gen(POS * H, 2),
                vec![POS, H],
            ),
            (
                "embeddings.token_type_embeddings.weight".into(),
                gen(2 * H, 3),
                vec![2, H],
            ),
            ("embeddings.LayerNorm.weight".into(), vec![1.0; H], vec![H]),
            ("embeddings.LayerNorm.bias".into(), vec![0.0; H], vec![H]),
        ];
        let layer0 = [
            ("attention.self.query", H, H),
            ("attention.self.key", H, H),
            ("attention.self.value", H, H),
            ("attention.output.dense", H, H),
            ("intermediate.dense", FFN, H),
            ("output.dense", H, FFN),
        ];
        for (idx, (name, out, inp)) in layer0.into_iter().enumerate() {
            let seed = 10 + idx as u32;
            tensors.push((
                format!("encoder.layer.0.{name}.weight"),
                gen(out * inp, seed),
                vec![out, inp],
            ));
            tensors.push((
                format!("encoder.layer.0.{name}.bias"),
                gen(out, 100 + seed),
                vec![out],
            ));
        }
        for ln in ["attention.output.LayerNorm", "output.LayerNorm"] {
            tensors.push((
                format!("encoder.layer.0.{ln}.weight"),
                vec![1.0; H],
                vec![H],
            ));
            tensors.push((format!("encoder.layer.0.{ln}.bias"), vec![0.0; H], vec![H]));
        }

        let bytes: Vec<(String, Vec<u8>, Vec<usize>)> = tensors
            .into_iter()
            .map(|(n, d, s)| (n, d.iter().flat_map(|x| x.to_le_bytes()).collect(), s))
            .collect();
        let views: Vec<(&str, TensorView<'_>)> = bytes
            .iter()
            .map(|(n, d, s)| {
                (
                    n.as_str(),
                    TensorView::new(Dtype::F32, s.clone(), d)
                        .expect("invariant: valid synthetic view"),
                )
            })
            .collect();
        let buf = safetensors::serialize(views, None).expect("invariant: serialize mini-BERT");
        BertWeights::from_safetensors_bytes(&buf, H, 1, 2).expect("invariant: mini-BERT loads")
    }

    fn tiny_embedder() -> TextEmbedder {
        // Minimal tokenizer never used by `forward` (called directly); an empty
        // WordLevel is enough to build the struct.
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .build()
            .expect("invariant: empty wordlevel");
        TextEmbedder {
            w: tiny_bert(),
            cfg: BertConfig {
                hidden_size: 8,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                layer_norm_eps: 1e-12,
                pad_token_id: 0,
            },
            tokenizer: Tokenizer::new(model),
        }
    }

    #[test]
    fn forward_is_deterministic_and_finite() {
        let emb = tiny_embedder();
        let ids = [1u32, 5, 9, 3];
        let mask = [1.0f32; 4];
        let a = emb.forward(&ids, &mask);
        let b = emb.forward(&ids, &mask);
        assert_eq!(a, b, "same input gives same output (bit-exact, CPU)");
        assert_eq!(a.len(), 8);
        assert!(a.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn masked_tokens_do_not_change_pooling_weighting() {
        // The masked mean-pool ignores positions with mask=0: the pooled vector of
        // a sequence [a, b] with mask [1, 0] is the row of a alone (attention
        // sees b, as in the mlx-rs port which ignores the attention mask, but
        // the aggregation only weights a).
        let emb = tiny_embedder();
        let full = emb.forward(&[2, 7], &[1.0, 1.0]);
        let half = emb.forward(&[2, 7], &[1.0, 0.0]);
        assert_ne!(full, half, "the mask must change the aggregation");
        assert!(half.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn zero_mask_yields_zero_vector_not_nan() {
        let emb = tiny_embedder();
        let pooled = emb.forward(&[1], &[0.0]);
        assert!(
            pooled.iter().all(|&v| v == 0.0),
            "Σmask=0 gives a zero vector"
        );
        let out = l2_normalize(&vec![0.0; TEXT_EMBED_DIM]);
        assert!(out.iter().all(|&v| v == 0.0), "zero norm gives no NaN");
    }

    #[test]
    fn l2_normalize_produces_unit_vector() {
        let mut v = vec![0.0f32; TEXT_EMBED_DIM];
        for (i, x) in v.iter_mut().enumerate() {
            *x = (i as f32 * 0.13).sin();
        }
        let out = l2_normalize(&v);
        let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm {norm}");
    }
}
