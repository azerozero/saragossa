//! `olala` differential TPA attention (modeling l. 575-745).
//!
//! Rank-`R` K and V (`A·B/R`), token shift on K and V before `k_norm`,
//! q/k norms with gain `1+w`, NoPE, scalable softmax `s_h·ln(min(pos+1, W))`,
//! `q/k/v` rounded to bf16 before the product (l. 720-723), softcap before the
//! `[i−W, i]` window mask, output rounded to bf16, then differential
//! combination per group: `signal − σ(λ)·noise`.
//!
//! The cache keeps the post-shift bf16 K/V (K post-`k_norm`) of the last `W`
//! positions, plus the raw f32 K/V of the last token for the token shift
//! (`set_last_kv`, l. 619); the absolute position feeds the `ln` scale.

use std::collections::VecDeque;

use rayon::prelude::*;

use crate::qwen4_exp::math::{linear, rms_norm_1p, sigmoid};
use crate::qwen_loader::olala::OlalaConfig;
use crate::{Result, Tensor};

/// Weights of an attention layer (excluding gate and `mixer_proj`).
pub(crate) struct AttnWeights {
    pub(crate) c_q: Tensor,
    pub(crate) a_k: Tensor,
    pub(crate) a_v: Tensor,
    pub(crate) b_k: Tensor,
    pub(crate) b_v: Tensor,
    pub(crate) shift_k: Tensor,
    pub(crate) shift_v: Tensor,
    pub(crate) lambda: Tensor,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) scaler: Vec<f32>,
}

/// Cache of an attention layer, empty before the first token.
#[derive(Default)]
pub(super) struct AttnState {
    /// Tokens already seen (absolute position of the next one).
    pos: usize,
    /// bf16 rows `[kv·d]` of the positions `pos − keys.len() .. pos`.
    keys: VecDeque<Vec<f32>>,
    values: VecDeque<Vec<f32>>,
    /// Raw K/V (before shift) of the last token.
    last: Option<(Vec<f32>, Vec<f32>)>,
}

/// Attention trace (empty outside tests).
#[derive(Default)]
pub(super) struct AttnTrace {
    #[cfg(test)]
    pub(super) flips: FlipStats,
}

/// Round-to-nearest-even to bf16 (finite values).
pub(super) fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// `[T, kv·d]` : `(A[t] @ B[t]) / R` then token shift `α·K_{t-1} + (1-α)·K_t`,
/// with `K_{-1}` equal to `prev` (last raw K of the cache). Also returns the last
/// raw K.
fn tpa_shifted(
    c: &OlalaConfig,
    x: &Tensor,
    a: &Tensor,
    b: &Tensor,
    shift: &Tensor,
    prev: Option<&[f32]>,
) -> Result<(Vec<f32>, Vec<f32>)> {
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
    // Absolute position 0 (no `prev`): α and K_{-1} are zero, K unchanged.
    let first = usize::from(prev.is_none());
    for t in first..tokens {
        for j in 0..kv {
            let al = sigmoid(alpha.data()[t * kv + j]);
            let cur = (t * kv + j) * d;
            let before = match (t, prev) {
                (0, Some(p)) => &p[j * d..(j + 1) * d],
                _ => &raw[((t - 1) * kv + j) * d..((t - 1) * kv + j + 1) * d],
            };
            for i in 0..d {
                shifted[cur + i] = al * before[i] + (1.0 - al) * raw[cur + i];
            }
        }
    }
    let last = raw[(tokens - 1) * kv * d..].to_vec();
    Ok((shifted, last))
}

/// Forced bf16 `q/k/v` (oracle), flattened `[T, heads, d]`.
#[cfg(test)]
pub(super) struct ForcedQkv {
    pub(super) q: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
}

/// bf16 roundings that differ from the oracle, per tensor `q`, `k`, `v`.
#[cfg(test)]
#[derive(Default, Debug)]
pub(super) struct FlipStats {
    /// Elements whose rounding differs by exactly one bf16 step.
    pub(super) adjacent: [usize; 3],
    /// Elements whose gap exceeds one bf16 step (a defect, not a rounding).
    pub(super) distant: [usize; 3],
    /// Maximum distance of the Rust f32 value from the midpoint of the two roundings,
    /// in bf16 steps (a rounding flip implies a value close to the midpoint).
    pub(super) max_mid_distance: f32,
}

/// Replaces `rounded` with the oracle and counts the rounding flips.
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

/// Differential attention on `x` `[T, hidden]` → `[T, signal·d]` (before
/// gate), starting from the cache `state` updated in place.
pub(super) fn attention_cached(
    c: &OlalaConfig,
    w: &AttnWeights,
    x: &Tensor,
    state: &mut AttnState,
) -> Result<Tensor> {
    #[cfg(test)]
    let out = attention_with(c, w, x, state, None);
    #[cfg(not(test))]
    let out = attention_with(c, w, x, state);
    out.map(|(out, _)| out)
}

/// [`attention_cached`] with, in tests, forced bf16 `q/k/v` and flip statistics.
pub(super) fn attention_with(
    c: &OlalaConfig,
    w: &AttnWeights,
    x: &Tensor,
    state: &mut AttnState,
    #[cfg(test)] forced: Option<&ForcedQkv>,
) -> Result<(Tensor, AttnTrace)> {
    let tokens = x.as_matrix()?.0;
    if tokens == 0 {
        return Err(crate::InferError::Shape("attention: empty sequence".into()));
    }
    let pos0 = state.pos;
    let (heads, kv, d) = (c.heads, c.noise_heads(), c.head_dim);
    let group = heads / kv;
    let snr = group - 1;
    let q = linear(x, &w.c_q)?;
    let mut q_raw = rms_norm_1p(q.data(), d, d, &w.q_norm, c.norm_eps);
    for t in 0..tokens {
        let log_pos = ((pos0 + t + 1).min(c.window) as f32).ln();
        for h in 0..heads {
            let s = w.scaler[h] * log_pos;
            q_raw[(t * heads + h) * d..(t * heads + h + 1) * d]
                .iter_mut()
                .for_each(|v| *v *= s);
        }
    }
    let (prev_k, prev_v) = match &state.last {
        Some((k, v)) => (Some(k.as_slice()), Some(v.as_slice())),
        None => (None, None),
    };
    let (k_shifted, last_k) = tpa_shifted(c, x, &w.a_k, &w.b_k, &w.shift_k, prev_k)?;
    let k_raw = rms_norm_1p(&k_shifted, d, d, &w.k_norm, c.norm_eps);
    let (v_raw, last_v) = tpa_shifted(c, x, &w.a_v, &w.b_v, &w.shift_v, prev_v)?;
    let round = |raw: &[f32]| -> Vec<f32> { raw.iter().copied().map(bf16_round).collect() };
    #[cfg_attr(not(test), allow(unused_mut))]
    let (mut q, mut k, mut v) = (round(&q_raw), round(&k_raw), round(&v_raw));
    #[cfg_attr(not(test), allow(unused_mut))]
    let mut trace = AttnTrace::default();
    #[cfg(test)]
    if let Some(f) = forced {
        if f.q.len() != q.len() || f.k.len() != k.len() || f.v.len() != v.len() {
            return Err(crate::InferError::Shape("forced q/k/v: shapes".into()));
        }
        force(&q_raw, &mut q, &f.q, 0, &mut trace.flips);
        force(&k_raw, &mut k, &f.k, 1, &mut trace.flips);
        force(&v_raw, &mut v, &f.v, 2, &mut trace.flips);
    }
    let row = kv * d;
    state.keys.extend(k.chunks_exact(row).map(<[f32]>::to_vec));
    state
        .values
        .extend(v.chunks_exact(row).map(<[f32]>::to_vec));
    // Absolute position of row 0 of the cache.
    let base = pos0 + tokens - state.keys.len();
    let (keys, values) = (&state.keys, &state.values);
    // bf16 output per (t, h), q heads in upstream order.
    let attn: Vec<Vec<f32>> = (0..tokens * heads)
        .into_par_iter()
        .map(|idx| {
            let (t, h) = (idx / heads, idx % heads);
            let j = h / group;
            let qh = &q[idx * d..(idx + 1) * d];
            let t = pos0 + t;
            let first = t.saturating_sub(c.window);
            let scores: Vec<f32> = (first..=t)
                .map(|s| {
                    let kh = &keys[s - base][j * d..(j + 1) * d];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    (dot * c.softmax_scale / c.softcap).tanh() * c.softcap
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exp.iter().sum();
            let mut out = vec![0.0_f32; d];
            for (e, s) in exp.iter().zip(first..=t) {
                let vh = &values[s - base][j * d..(j + 1) * d];
                out.iter_mut().zip(vh).for_each(|(o, v)| *o += e / sum * v);
            }
            out.into_iter().map(bf16_round).collect()
        })
        .collect();
    // Only the last `W` positions stay visible to the next token.
    let keep = state.keys.len().min(c.window);
    state.keys.drain(..state.keys.len() - keep);
    state.values.drain(..state.values.len() - keep);
    state.pos = pos0 + tokens;
    state.last = Some((last_k, last_v));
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
