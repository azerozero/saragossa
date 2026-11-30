//! Mamba-3 MIMO `olala`, récurrence séquentielle f32 à état explicite.
//!
//! Transcription de `OlalaMamba3MimoFast.forward` et de `_mamba3_mimo_torch`
//! (modeling l. 764-829, 1103-1238). Par tête `h` et token `t` :
//! `h_t = a_t·(h_{t-1} + (1-trap_t)·dt_t·u_{t-1}) + trap_t·dt_t·u_t`, avec
//! `a_t = e^{A_t dt_t}` et `u_t = Σ_r v_{t,r} k_{t,r}ᵀ`. Le scan amont par blocs
//! de 64 est la même récurrence réassociée ; la forme pas à pas sert d'oracle
//! indépendant du découpage.
//!
//! L'état porté d'un appel à l'autre reproduit le cache amont
//! (`allocate_inference_cache`, l. 1376-1410) : angle et SSM f32, dernier `k`
//! (biaisé, tourné) et dernier `x` brut. En mode arrondi, `k`/`x` sont stockés
//! en bf16 (dtype du modèle, l. 864 et 1370) et l'angle est réduit mod 2π après
//! un prefill (`T > 1`, l. 864) mais pas après un pas de decode (l. 864, 870).

use rayon::prelude::*;

use super::attention::bf16_round;
use crate::qwen4_exp::math::{linear, rms_norm_1p, sigmoid, silu};
use crate::qwen_loader::olala::OlalaConfig;
use crate::{Result, Tensor};

/// État d'une tête : angle cumulé, état SSM `[P, N]`, facteurs `(k [R·N],
/// x [P])` du dernier token (absents avant le premier).
#[derive(Clone)]
struct HeadState {
    angle: Vec<f32>,
    ssm: Vec<f32>,
    prev: Option<(Vec<f32>, Vec<f32>)>,
}

/// État récurrent d'une couche Mamba-3, vide avant le premier token.
#[derive(Clone)]
pub(super) struct MambaState {
    heads: Vec<HeadState>,
}

impl MambaState {
    pub(super) fn new(c: &OlalaConfig) -> Self {
        let head = HeadState {
            angle: vec![0.0; c.mamba_angles()],
            ssm: vec![0.0; c.mamba_headdim * c.mamba_state],
            prev: None,
        };
        Self {
            heads: vec![head; c.mamba_heads()],
        }
    }
}

/// Poids d'une couche Mamba-3 (hors `mixer_proj`).
pub(crate) struct MambaWeights {
    pub(crate) in_proj: Tensor,
    pub(crate) in_proj_dyn: Tensor,
    /// `[H, R, N]`.
    pub(crate) b_bias: Vec<f32>,
    pub(crate) c_bias: Vec<f32>,
    pub(crate) b_norm: Vec<f32>,
    pub(crate) c_norm: Vec<f32>,
    pub(crate) d: Vec<f32>,
    pub(crate) dt_bias: Vec<f32>,
    /// `[H, R, P]`.
    pub(crate) mimo_x: Vec<f32>,
    pub(crate) mimo_z: Vec<f32>,
    pub(crate) mimo_out: Vec<f32>,
}

fn softplus(x: f32) -> f32 {
    // Seuil 20 de `F.softplus` : au-delà, l'identité.
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Rotation des paires `(i, i + N/2)`, `i < cos.len()` (`_mamba3_rotate`).
fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    for (i, (&c, &s)) in cos.iter().zip(sin).enumerate() {
        let (a, b) = (x[i], x[half + i]);
        x[i] = a * c - b * s;
        x[half + i] = a * s + b * c;
    }
}

/// Mélangeur Mamba-3 sur `x` `[T, hidden]` → `[T, H·P]`, à partir de `state`
/// mis à jour en place ; `round` applique les arrondis du cache amont.
pub(super) fn mamba(
    c: &OlalaConfig,
    w: &MambaWeights,
    x: &Tensor,
    state: &mut MambaState,
    round: bool,
) -> Result<Tensor> {
    let tokens = x.as_matrix()?.0;
    let (heads, p, n, r, angles) = (
        c.mamba_heads(),
        c.mamba_headdim,
        c.mamba_state,
        c.mimo,
        c.mamba_angles(),
    );
    let proj = linear(x, &w.in_proj)?;
    let dynp = linear(x, &w.in_proj_dyn)?;
    let (proj, dynp) = (proj.data(), dynp.data());
    let (pw, dw) = (c.in_proj_width(), c.in_proj_dyn_width());
    let per_head = 2 * p + 3;
    let rn = r * n;
    // B et C normalisés par groupe N (gain 1+w), partagés entre les têtes.
    let mut b_all = Vec::with_capacity(tokens * rn);
    let mut c_all = Vec::with_capacity(tokens * rn);
    for t in 0..tokens {
        let row = &dynp[t * dw..(t + 1) * dw];
        b_all.extend_from_slice(&row[..rn]);
        c_all.extend_from_slice(&row[rn..2 * rn]);
    }
    let b_all = rms_norm_1p(&b_all, n, n, &w.b_norm, c.norm_eps);
    let c_all = rms_norm_1p(&c_all, n, n, &w.c_norm, c.norm_eps);

    let outputs: Vec<Vec<f32>> = state
        .heads
        .par_iter_mut()
        .enumerate()
        .map(|(h, hs)| {
            let HeadState {
                angle,
                ssm: state,
                prev,
            } = hs;
            debug_assert_eq!(angle.len(), angles);
            let mut y = vec![0.0_f32; tokens * p];
            for t in 0..tokens {
                let head = &proj[t * pw + h * per_head..t * pw + (h + 1) * per_head];
                let (z, xs) = (&head[..p], &head[p..2 * p]);
                let dt = softplus(head[2 * p] + w.dt_bias[h]);
                let a_coef = (-softplus(head[2 * p + 1])).min(-1.0e-4);
                let trap = sigmoid(head[2 * p + 2]);
                let raw = &dynp[t * dw + 2 * rn..(t + 1) * dw];
                for (a, &v) in angle.iter_mut().zip(raw) {
                    *a += v.tanh() * dt * std::f32::consts::PI;
                }
                let cos: Vec<f32> = angle.iter().map(|a| a.cos()).collect();
                let sin: Vec<f32> = angle.iter().map(|a| a.sin()).collect();
                let mut q = vec![0.0_f32; rn];
                let mut k = vec![0.0_f32; rn];
                let mut v = vec![0.0_f32; r * p];
                for ri in 0..r {
                    let bias = (h * r + ri) * n;
                    let src = t * rn + ri * n;
                    for j in 0..n {
                        q[ri * n + j] = c_all[src + j] + w.c_bias[bias + j];
                        k[ri * n + j] = b_all[src + j] + w.b_bias[bias + j];
                    }
                    rotate(&mut q[ri * n..(ri + 1) * n], &cos, &sin);
                    rotate(&mut k[ri * n..(ri + 1) * n], &cos, &sin);
                    let mx = &w.mimo_x[(h * r + ri) * p..(h * r + ri + 1) * p];
                    for ((o, a), b) in v[ri * p..(ri + 1) * p].iter_mut().zip(xs).zip(mx) {
                        *o = a * b;
                    }
                }
                let decay = (a_coef * dt).exp();
                let gamma = trap * dt;
                let beta = (1.0 - trap) * dt * decay;
                state.iter_mut().for_each(|s| *s *= decay);
                let mut add = |kk: &[f32], xx: &[f32], scale: f32| {
                    for ri in 0..r {
                        let mx = &w.mimo_x[(h * r + ri) * p..(h * r + ri + 1) * p];
                        for pi in 0..p {
                            let vs = xx[pi] * mx[pi] * scale;
                            let row = &mut state[pi * n..(pi + 1) * n];
                            for (s, &kv) in row.iter_mut().zip(&kk[ri * n..(ri + 1) * n]) {
                                *s += vs * kv;
                            }
                        }
                    }
                };
                if let Some((pk, px)) = prev.as_ref() {
                    add(pk, px, beta);
                }
                add(&k, xs, gamma);
                for pi in 0..p {
                    let row = &state[pi * n..(pi + 1) * n];
                    let mut acc = 0.0_f32;
                    for ri in 0..r {
                        let hq: f32 = row
                            .iter()
                            .zip(&q[ri * n..(ri + 1) * n])
                            .map(|(a, b)| a * b)
                            .sum();
                        let o = hq + w.d[h] * v[ri * p + pi];
                        let base = (h * r + ri) * p + pi;
                        acc += w.mimo_out[base] * o * silu(z[pi] * w.mimo_z[base]);
                    }
                    y[t * p + pi] = acc;
                }
                *prev = Some((k, xs.to_vec()));
            }
            if round {
                if let Some((k, x)) = prev.as_mut() {
                    k.iter_mut()
                        .chain(x.iter_mut())
                        .for_each(|v| *v = bf16_round(*v));
                }
                if tokens > 1 {
                    angle
                        .iter_mut()
                        .for_each(|a| *a = a.rem_euclid(std::f32::consts::TAU));
                }
            }
            y
        })
        .collect();
    let mut out = vec![0.0_f32; tokens * heads * p];
    for (h, y) in outputs.iter().enumerate() {
        for t in 0..tokens {
            out[t * heads * p + h * p..t * heads * p + (h + 1) * p]
                .copy_from_slice(&y[t * p..(t + 1) * p]);
        }
    }
    Tensor::from_vec(vec![tokens, heads * p], out)
}
