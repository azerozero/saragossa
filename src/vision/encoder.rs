//! Encodeur ViT Qwen sur CPU, f32 par opération : oracle de référence du
//! futur chemin Metal. Contrat numérique : `docs/vision-spec.md`.
//!
//! Toutes les réductions ont un ordre fixe et chaque valeur est calculée par
//! un seul thread : la sortie ne dépend pas du nombre de threads rayon.

use super::preprocess::PreprocessedImage;
use crate::{InferError, ModelAssets, ModelConfig, Result, Tensor};
use rayon::prelude::*;
use std::collections::HashMap;

/// Côté de la table de positions apprise (2 304 = 48 × 48).
const GRID: usize = 48;
const PATCH_VALUES: usize = 3 * 2 * 16 * 16;
const EPS: f64 = 1e-6;

struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    out: usize,
    inp: usize,
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

/// Tour vision Qwen3.x (patch embed, 2 304 positions, blocs, merger 2 × 2).
pub struct VisionEncoder {
    hidden: usize,
    heads: usize,
    patch: Linear,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    merge_norm: Norm,
    merge_fc1: Linear,
    merge_fc2: Linear,
}

fn invalid(message: impl Into<String>) -> InferError {
    InferError::Config(format!("encodeur vision: {}", message.into()))
}

impl VisionEncoder {
    /// Charge la tour vision d'un checkpoint local (≈ 4 octets par paramètre).
    ///
    /// # Errors
    /// Refuse un checkpoint sans tour vision ou hors contrat.
    pub fn load(assets: &ModelAssets) -> Result<Self> {
        let weights = crate::qwen_loader::vision::load_f32_weights(&assets.config, &assets.shards)?;
        Self::from_weights(&assets.config, weights)
    }

    /// Construit l'encodeur depuis des poids f32 canoniques (`blocks.0.attn.qkv.weight`…).
    ///
    /// # Errors
    /// Refuse une configuration absente ou un tenseur manquant ou mal dimensionné.
    pub(crate) fn from_weights(
        config: &ModelConfig,
        mut weights: HashMap<String, Vec<f32>>,
    ) -> Result<Self> {
        let raw = config
            .vision_config
            .as_ref()
            .ok_or_else(|| invalid("vision_config absente"))?;
        let dim = |key: &str| {
            raw[key]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| invalid(format!("dimension invalide : {key}")))
        };
        let (depth, hidden, mid, out, heads) = (
            dim("depth")?,
            dim("hidden_size")?,
            dim("intermediate_size")?,
            dim("out_hidden_size")?,
            dim("num_heads")?,
        );
        if hidden % heads != 0 || (hidden / heads) % 4 != 0 {
            return Err(invalid("largeur de tête incompatible avec la RoPE 2D"));
        }
        let mut take = |name: &str, len: usize| -> Result<Vec<f32>> {
            let values = weights
                .remove(name)
                .ok_or_else(|| invalid(format!("tenseur manquant : {name}")))?;
            if values.len() != len {
                return Err(invalid(format!("taille de {name}")));
            }
            Ok(values)
        };
        let mut linear = |stem: &str, out: usize, inp: usize| -> Result<Linear> {
            Ok(Linear {
                w: take(&format!("{stem}.weight"), out * inp)?,
                b: take(&format!("{stem}.bias"), out)?,
                out,
                inp,
            })
        };
        let patch = linear("patch_embed.proj", hidden, PATCH_VALUES)?;
        let merge_fc1 = linear("merger.linear_fc1", 4 * hidden, 4 * hidden)?;
        let merge_fc2 = linear("merger.linear_fc2", out, 4 * hidden)?;
        let mut blocks = Vec::with_capacity(depth);
        for layer in 0..depth {
            let p = format!("blocks.{layer}");
            blocks.push((
                linear(&format!("{p}.attn.qkv"), 3 * hidden, hidden)?,
                linear(&format!("{p}.attn.proj"), hidden, hidden)?,
                linear(&format!("{p}.mlp.linear_fc1"), mid, hidden)?,
                linear(&format!("{p}.mlp.linear_fc2"), hidden, mid)?,
            ));
        }
        let mut norm = |stem: &str| -> Result<Norm> {
            Ok(Norm {
                w: take(&format!("{stem}.weight"), hidden)?,
                b: take(&format!("{stem}.bias"), hidden)?,
            })
        };
        let merge_norm = norm("merger.norm")?;
        let blocks = blocks
            .into_iter()
            .enumerate()
            .map(|(layer, (qkv, proj, fc1, fc2))| {
                Ok(Block {
                    norm1: norm(&format!("blocks.{layer}.norm1"))?,
                    norm2: norm(&format!("blocks.{layer}.norm2"))?,
                    qkv,
                    proj,
                    fc1,
                    fc2,
                })
            })
            .collect::<Result<_>>()?;
        let pos = take("pos_embed.weight", GRID * GRID * hidden)?;
        if let Some(name) = weights.keys().next() {
            return Err(invalid(format!("tenseur inattendu : {name}")));
        }
        Ok(Self {
            hidden,
            heads,
            patch,
            pos,
            blocks,
            merge_norm,
            merge_fc1,
            merge_fc2,
        })
    }

    /// Largeur des embeddings produits (largeur du LLM).
    #[must_use]
    pub fn output_width(&self) -> usize {
        self.merge_fc2.out
    }

    /// Encode une image prétraitée en embeddings LLM après merger,
    /// `[grid_h × grid_w / 4, output_width]`, dans l'ordre des placeholders.
    ///
    /// L'attention est pleine et non causale : coût en O(patchs²) par couche.
    ///
    /// # Errors
    /// Refuse une vidéo (T ≠ 1), une grille impaire ou des patchs mal dimensionnés.
    pub fn encode(&self, image: &PreprocessedImage) -> Result<Tensor> {
        let [t, gh, gw] = image.grid_thw;
        let n = gh * gw;
        if t != 1 || n == 0 || gh % 2 != 0 || gw % 2 != 0 {
            return Err(invalid("grille [1, H/16, W/16] paire attendue"));
        }
        if image.pixel_values.len() != n * PATCH_VALUES {
            return Err(invalid("pixel_values incohérent avec la grille"));
        }
        let h = self.hidden;
        let mut x = linear(&image.pixel_values, n, &self.patch);
        let pos = self.position_embeddings(gh, gw);
        for (v, p) in x.iter_mut().zip(&pos) {
            *v += p;
        }
        let (cos, sin) = rope_tables(gh, gw, h / self.heads);
        for block in &self.blocks {
            let mut y = x.clone();
            layer_norm(&mut y, h, &block.norm1);
            let y = self.attention(&y, n, block, &cos, &sin);
            add(&mut x, &y);
            let mut y = x.clone();
            layer_norm(&mut y, h, &block.norm2);
            let mut y = linear(&y, n, &block.fc1);
            y.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
            add(&mut x, &linear(&y, n, &block.fc2));
        }
        layer_norm(&mut x, h, &self.merge_norm);
        // Quatre lignes consécutives forment un groupe 2 × 2 : simple vue 4 × hidden.
        let mut y = linear(&x, n / 4, &self.merge_fc1);
        y.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
        let y = linear(&y, n / 4, &self.merge_fc2);
        Tensor::from_vec(vec![n / 4, self.merge_fc2.out], y)
    }

    /// Table apprise interpolée, sommée dans l'ordre Python puis permutée 2 × 2.
    fn position_embeddings(&self, gh: usize, gw: usize) -> Vec<f32> {
        let h = self.hidden;
        let (indices, weights) = interpolation_tables(gh, gw);
        let mut out = vec![0.0f32; gh * gw * h];
        for (row, (bh, bw, ih, iw)) in merge_order(gh, gw).enumerate() {
            let source = (bh * 2 + ih) * gw + bw * 2 + iw;
            let dst = &mut out[row * h..(row + 1) * h];
            for (k, (idx, wt)) in indices.iter().zip(&weights).enumerate() {
                let table = &self.pos[idx[source] * h..(idx[source] + 1) * h];
                for (d, &p) in dst.iter_mut().zip(table) {
                    let term = p * wt[source];
                    *d = if k == 0 { term } else { *d + term };
                }
            }
        }
        out
    }

    fn attention(&self, x: &[f32], n: usize, block: &Block, cos: &[f32], sin: &[f32]) -> Vec<f32> {
        let h = self.hidden;
        let hd = h / self.heads;
        let mut qkv = linear(x, n, &block.qkv);
        qkv.par_chunks_mut(3 * h).enumerate().for_each(|(i, row)| {
            for head in 0..2 * self.heads {
                rotate(
                    &mut row[head * hd..(head + 1) * hd],
                    &cos[i * hd..],
                    &sin[i * hd..],
                );
            }
        });
        let scale = (hd as f32).powf(-0.5);
        let mut out = vec![0.0f32; n * h];
        out.par_chunks_mut(h).enumerate().for_each(|(i, row)| {
            let mut scores = vec![0.0f32; n];
            for head in 0..self.heads {
                let q = &qkv[i * 3 * h + head * hd..][..hd];
                for (j, s) in scores.iter_mut().enumerate() {
                    *s = dot(q, &qkv[j * 3 * h + h + head * hd..][..hd]) * scale;
                }
                softmax(&mut scores);
                let o = &mut row[head * hd..(head + 1) * hd];
                for (j, &p) in scores.iter().enumerate() {
                    let v = &qkv[j * 3 * h + 2 * h + head * hd..][..hd];
                    for (a, &b) in o.iter_mut().zip(v) {
                        *a += p * b;
                    }
                }
            }
        });
        linear(&out, n, &block.proj)
    }
}

/// Ordre des patchs Qwen : `(bloc_h, bloc_w, intra_h, intra_w)`.
fn merge_order(gh: usize, gw: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    (0..gh / 2).flat_map(move |bh| {
        (0..gw / 2)
            .flat_map(move |bw| (0..2).flat_map(move |ih| (0..2).map(move |iw| (bh, bw, ih, iw))))
    })
}

/// `torch.linspace(0, 47, n)` f32 de PyTorch 2.12 sur CPU arm64 : moitié basse
/// `step × i`, moitié haute `47 − step × (n − 1 − i)` **fusionnée** (FMA, un seul
/// arrondi). Vérifié bit à bit contre torch pour n = 2..1024 (empreinte en test).
pub(crate) fn torch_linspace(n: usize) -> Vec<f32> {
    let end = (GRID - 1) as f32;
    if n == 1 {
        return vec![0.0];
    }
    let step = end / (n - 1) as f32;
    (0..n)
        .map(|i| {
            if i < n / 2 {
                step * i as f32
            } else {
                (-step).mul_add((n - i - 1) as f32, end)
            }
        })
        .collect()
}

/// Indices et poids de `fast_pos_embed_interpolate`, `[4, gh × gw]` en ordre
/// ligne avant permutation 2 × 2 ; voisins (h,w), (h,w+1), (h+1,w), (h+1,w+1).
pub(crate) fn interpolation_tables(gh: usize, gw: usize) -> ([Vec<usize>; 4], [Vec<f32>; 4]) {
    let axis = |n: usize| {
        torch_linspace(n)
            .into_iter()
            .map(|v| {
                let floor = v as usize;
                (floor, (floor + 1).min(GRID - 1), v - floor as f32)
            })
            .collect::<Vec<_>>()
    };
    let (hs, ws) = (axis(gh), axis(gw));
    let mut indices: [Vec<usize>; 4] = Default::default();
    let mut weights: [Vec<f32>; 4] = Default::default();
    for &(h0, h1, dh) in &hs {
        for &(w0, w1, dw) in &ws {
            for (k, (index, weight)) in [
                (h0 * GRID + w0, (1.0 - dh) * (1.0 - dw)),
                (h0 * GRID + w1, (1.0 - dh) * dw),
                (h1 * GRID + w0, dh * (1.0 - dw)),
                (h1 * GRID + w1, dh * dw),
            ]
            .into_iter()
            .enumerate()
            {
                indices[k].push(index);
                weights[k].push(weight);
            }
        }
    }
    (indices, weights)
}

/// cos/sin `[patchs, head_dim]` : fréquences h puis w (θ = 10 000), dupliquées.
fn rope_tables(gh: usize, gw: usize, hd: usize) -> (Vec<f32>, Vec<f32>) {
    let dim = hd / 2;
    let inv: Vec<f32> = (0..dim / 2)
        .map(|k| 1.0 / 10_000f32.powf((2 * k) as f32 / dim as f32))
        .collect();
    let mut cos = Vec::with_capacity(gh * gw * hd);
    let mut sin = Vec::with_capacity(gh * gw * hd);
    for (bh, bw, ih, iw) in merge_order(gh, gw) {
        let (row, col) = ((bh * 2 + ih) as f32, (bw * 2 + iw) as f32);
        let emb: Vec<f32> = inv
            .iter()
            .map(|f| row * f)
            .chain(inv.iter().map(|f| col * f))
            .collect();
        for _ in 0..2 {
            cos.extend(emb.iter().map(|v| v.cos()));
            sin.extend(emb.iter().map(|v| v.sin()));
        }
    }
    (cos, sin)
}

/// `x·cos + rotate_half(x)·sin`, `rotate_half([a,b]) = [-b,a]`.
fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    let original = x.to_vec();
    for (d, v) in x.iter_mut().enumerate() {
        let rotated = if d < half {
            -original[d + half]
        } else {
            original[d - half]
        };
        *v = original[d] * cos[d] + rotated * sin[d];
    }
}

/// `y = x Wᵀ + b`, parallélisé par colonne de sortie : chaque ligne de poids
/// est lue une fois pendant que `x` reste en cache.
// ponytail: dot naïf par colonne (~quelques s/image), GEMM tuilée si le CPU devient un chemin servi.
fn linear(x: &[f32], rows: usize, l: &Linear) -> Vec<f32> {
    let mut transposed = vec![0.0f32; rows * l.out];
    transposed
        .par_chunks_mut(rows)
        .zip(l.w.par_chunks(l.inp))
        .zip(l.b.par_iter())
        .for_each(|((column, w), &b)| {
            for (y, xrow) in column.iter_mut().zip(x.chunks_exact(l.inp)) {
                *y = dot(xrow, w) + b;
            }
        });
    let mut y = vec![0.0f32; rows * l.out];
    y.par_chunks_mut(l.out).enumerate().for_each(|(i, row)| {
        for (j, v) in row.iter_mut().enumerate() {
            *v = transposed[j * rows + i];
        }
    });
    y
}

/// Produit scalaire à 8 accumulateurs, ordre de réduction fixe.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (xa, xb) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += xa[k] * xb[k];
        }
    }
    ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7])) + tail
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// LayerNorm biaisé (ε = 1e-6), moyenne et variance accumulées en f64.
fn layer_norm(x: &mut [f32], hidden: usize, norm: &Norm) {
    x.par_chunks_mut(hidden).for_each(|row| {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / hidden as f64;
        let var = row
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / hidden as f64;
        let inv = 1.0 / (var + EPS).sqrt();
        for (v, (g, b)) in row.iter_mut().zip(norm.w.iter().zip(&norm.b)) {
            *v = ((f64::from(*v) - mean) * inv) as f32 * g + b;
        }
    });
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// GELU tanh (`gelu_pytorch_tanh`) des blocs.
fn gelu_tanh(x: f32) -> f32 {
    let x = f64::from(x);
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
    (0.5 * x * (1.0 + inner.tanh())) as f32
}

/// GELU exacte du merger, `x·(1 + erf(x/√2))/2`.
fn gelu_erf(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// erf via l'approximation de Chebyshev d'`erfc` de Numerical Recipes
/// (erreur relative < 1,2e-7), sous le seuil f32 de l'encodeur.
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let erfc = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 {
        1.0 - erfc
    } else {
        erfc - 1.0
    }
}

#[cfg(test)]
mod tests;
