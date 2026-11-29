//! Attention TPA différentielle `olala`, sans cache (modeling l. 575-745).
//!
//! K et V de rang `R` (`A·B/R`), token shift sur K et V avant `k_norm`,
//! normes q/k à gain `1+w`, NoPE, softmax scalable `s_h·ln(min(pos+1, W))`,
//! `q/k/v` arrondis en bf16 avant le produit (l. 720-723), softcap avant le
//! masque à fenêtre `[i−W, i]`, sortie arrondie en bf16, puis combinaison
//! différentielle par groupe : `signal − σ(λ)·bruit`.

use rayon::prelude::*;

use crate::qwen4_exp::math::{linear, rms_norm_1p, sigmoid};
use crate::qwen_loader::olala::OlalaConfig;
use crate::{Result, Tensor};

/// Poids d'une couche d'attention (hors gate et `mixer_proj`).
pub(super) struct AttnWeights {
    pub(super) c_q: Tensor,
    pub(super) a_k: Tensor,
    pub(super) a_v: Tensor,
    pub(super) b_k: Tensor,
    pub(super) b_v: Tensor,
    pub(super) shift_k: Tensor,
    pub(super) shift_v: Tensor,
    pub(super) lambda: Tensor,
    pub(super) q_norm: Vec<f32>,
    pub(super) k_norm: Vec<f32>,
    pub(super) scaler: Vec<f32>,
}

/// Trace de l'attention (vide hors tests).
#[derive(Default)]
pub(super) struct AttnTrace {
    #[cfg(test)]
    pub(super) flips: FlipStats,
}

/// Arrondi au plus proche pair vers bf16 (valeurs finies).
pub(super) fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// `[T, kv·d]` : `(A[t] @ B[t]) / R` puis token shift `α·K_{t-1} + (1-α)·K_t`.
fn tpa_shifted(
    c: &OlalaConfig,
    x: &Tensor,
    a: &Tensor,
    b: &Tensor,
    shift: &Tensor,
) -> Result<Vec<f32>> {
    let (kv, rank, d) = (c.noise_heads(), c.tpa_rank, c.head_dim);
    let (a, b, alpha) = (linear(x, a)?, linear(x, b)?, linear(x, shift)?);
    let tokens = x.as_matrix()?.0;
    let mut raw = vec![0.0_f32; tokens * kv * d];
    for t in 0..tokens {
        for j in 0..kv {
            let out = &mut raw[(t * kv + j) * d..(t * kv + j + 1) * d];
            for ri in 0..rank {
                let coef = a.data()[t * kv * rank + j * rank + ri];
                let row = &b.data()[t * rank * d + ri * d..t * rank * d + (ri + 1) * d];
                out.iter_mut().zip(row).for_each(|(o, v)| *o += coef * v);
            }
            out.iter_mut().for_each(|o| *o /= rank as f32);
        }
    }
    let mut shifted = raw.clone();
    // Position 0 : α et K_{-1} sont nuls, K reste inchangé.
    for t in 1..tokens {
        for j in 0..kv {
            let al = sigmoid(alpha.data()[t * kv + j]);
            let cur = (t * kv + j) * d;
            let prev = ((t - 1) * kv + j) * d;
            for i in 0..d {
                shifted[cur + i] = al * raw[prev + i] + (1.0 - al) * raw[cur + i];
            }
        }
    }
    Ok(shifted)
}

/// `q/k/v` bf16 imposés (oracle), à plat `[T, têtes, d]`.
#[cfg(test)]
pub(super) struct ForcedQkv {
    pub(super) q: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
}

/// Arrondis bf16 qui diffèrent de l'oracle, par tenseur `q`, `k`, `v`.
#[cfg(test)]
#[derive(Default, Debug)]
pub(super) struct FlipStats {
    /// Éléments dont l'arrondi diffère d'exactement un pas bf16.
    pub(super) adjacent: [usize; 3],
    /// Éléments dont l'écart dépasse un pas bf16 (défaut, pas un arrondi).
    pub(super) distant: [usize; 3],
    /// Distance maximale de la valeur f32 Rust au milieu des deux arrondis,
    /// en pas bf16 (une bascule d'arrondi implique une valeur proche du milieu).
    pub(super) max_mid_distance: f32,
}

/// Remplace `rounded` par l'oracle et compte les bascules d'arrondi.
#[cfg(test)]
fn force(raw: &[f32], rounded: &mut [f32], oracle: &[f32], slot: usize, stats: &mut FlipStats) {
    for ((r, own), want) in raw.iter().zip(rounded.iter_mut()).zip(oracle) {
        if own.to_bits() != want.to_bits() {
            let steps = (own.to_bits() as i64 - want.to_bits() as i64).unsigned_abs() >> 16;
            if steps == 1 && own.is_sign_positive() == want.is_sign_positive() {
                stats.adjacent[slot] += 1;
                let ulp = (*own - *want).abs();
                let mid = (*own + *want) / 2.0;
                stats.max_mid_distance = stats.max_mid_distance.max((r - mid).abs() / ulp);
            } else {
                stats.distant[slot] += 1;
            }
        }
        *own = *want;
    }
}

/// Attention différentielle sur `x` `[T, hidden]` → `[T, signal·d]` (avant gate).
pub(super) fn attention(c: &OlalaConfig, w: &AttnWeights, x: &Tensor) -> Result<Tensor> {
    #[cfg(test)]
    let out = attention_with(c, w, x, None);
    #[cfg(not(test))]
    let out = attention_with(c, w, x);
    out.map(|(out, _)| out)
}

/// [`attention`] avec, en test, `q/k/v` bf16 imposés et statistiques de bascule.
pub(super) fn attention_with(
    c: &OlalaConfig,
    w: &AttnWeights,
    x: &Tensor,
    #[cfg(test)] forced: Option<&ForcedQkv>,
) -> Result<(Tensor, AttnTrace)> {
    let tokens = x.as_matrix()?.0;
    let (heads, kv, d) = (c.heads, c.noise_heads(), c.head_dim);
    let group = heads / kv;
    let snr = group - 1;
    let q = linear(x, &w.c_q)?;
    let mut q_raw = rms_norm_1p(q.data(), d, d, &w.q_norm, c.norm_eps);
    for t in 0..tokens {
        let log_pos = ((t + 1).min(c.window) as f32).ln();
        for h in 0..heads {
            let s = w.scaler[h] * log_pos;
            q_raw[(t * heads + h) * d..(t * heads + h + 1) * d]
                .iter_mut()
                .for_each(|v| *v *= s);
        }
    }
    let k_raw = rms_norm_1p(
        &tpa_shifted(c, x, &w.a_k, &w.b_k, &w.shift_k)?,
        d,
        d,
        &w.k_norm,
        c.norm_eps,
    );
    let v_raw = tpa_shifted(c, x, &w.a_v, &w.b_v, &w.shift_v)?;
    let round = |raw: &[f32]| -> Vec<f32> { raw.iter().copied().map(bf16_round).collect() };
    #[cfg_attr(not(test), allow(unused_mut))]
    let (mut q, mut k, mut v) = (round(&q_raw), round(&k_raw), round(&v_raw));
    #[cfg_attr(not(test), allow(unused_mut))]
    let mut trace = AttnTrace::default();
    #[cfg(test)]
    if let Some(f) = forced {
        if f.q.len() != q.len() || f.k.len() != k.len() || f.v.len() != v.len() {
            return Err(crate::InferError::Shape("q/k/v imposés : formes".into()));
        }
        force(&q_raw, &mut q, &f.q, 0, &mut trace.flips);
        force(&k_raw, &mut k, &f.k, 1, &mut trace.flips);
        force(&v_raw, &mut v, &f.v, 2, &mut trace.flips);
    }
    // Sortie bf16 par (t, h), têtes q dans l'ordre amont.
    let attn: Vec<Vec<f32>> = (0..tokens * heads)
        .into_par_iter()
        .map(|idx| {
            let (t, h) = (idx / heads, idx % heads);
            let j = h / group;
            let qh = &q[idx * d..(idx + 1) * d];
            let first = t.saturating_sub(c.window);
            let scores: Vec<f32> = (first..=t)
                .map(|s| {
                    let kh = &k[(s * kv + j) * d..(s * kv + j + 1) * d];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    (dot * c.softmax_scale / c.softcap).tanh() * c.softcap
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exp.iter().sum();
            let mut out = vec![0.0_f32; d];
            for (e, s) in exp.iter().zip(first..=t) {
                let vh = &v[(s * kv + j) * d..(s * kv + j + 1) * d];
                out.iter_mut().zip(vh).for_each(|(o, v)| *o += e / sum * v);
            }
            out.into_iter().map(bf16_round).collect()
        })
        .collect();
    let lambda = linear(x, &w.lambda)?;
    let mut out = Vec::with_capacity(tokens * kv * snr * d);
    for t in 0..tokens {
        for g in 0..kv {
            let lam = sigmoid(lambda.data()[t * kv + g]);
            let noise = &attn[t * heads + g * group + snr];
            for i in 0..snr {
                let sig = &attn[t * heads + g * group + i];
                out.extend(sig.iter().zip(noise).map(|(s, n)| s - lam * n));
            }
        }
    }
    Ok((Tensor::from_vec(vec![tokens, kv * snr * d], out)?, trace))
}
