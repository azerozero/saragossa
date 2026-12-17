//! `olala` MoE (modeling l. 1512-1552): f32 σ router, expert bias used for
//! selection only, top-k, renormalization of the unbiased σ, then
//! `× moe_routed_scaling_factor`; relu² experts without gate in a latent
//! space (`down_proj` → experts → `up_proj`), relu² shared expert, plain sum.

use std::collections::BTreeMap;

use crate::qwen4_exp::math::{linear, sigmoid};
use crate::{Result, Tensor};

/// MoE weights excluding the routed experts.
pub(super) struct MoeWeights {
    pub(super) gate: Tensor,
    pub(super) expert_bias: Vec<f32>,
    pub(super) down: Tensor,
    pub(super) up: Tensor,
    pub(super) fc_1: Tensor,
    pub(super) fc_2: Tensor,
    pub(super) top_k: usize,
    pub(super) scale: f32,
}

/// Output and minimal gap to the top-k threshold (biased score), over the tokens.
pub(super) struct MoeOutput {
    pub(super) output: Tensor,
    pub(super) min_margin: f32,
    #[cfg(test)]
    pub(super) margins: Vec<f32>,
    /// Experts chosen per token, ascending indices.
    pub(super) routes: Vec<Vec<usize>>,
}

fn relu2(t: Tensor) -> Result<Tensor> {
    let shape = t.shape().to_vec();
    Tensor::from_vec(
        shape,
        t.into_data()
            .into_iter()
            .map(|v| v.max(0.0).powi(2))
            .collect(),
    )
}

/// MoE on `x` `[T, hidden]`; `expert(e)` returns `(W_in [I, L], W_out [L, I])`.
pub(super) fn moe(
    x: &Tensor,
    w: &MoeWeights,
    mut expert: impl FnMut(usize) -> Result<(Tensor, Tensor)>,
) -> Result<MoeOutput> {
    let tokens = x.as_matrix()?.0;
    let logits = linear(x, &w.gate)?;
    let experts = w.expert_bias.len();
    let latent = linear(x, &w.down)?;
    let width = latent.as_matrix()?.1;
    let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
    let mut min_margin = f32::INFINITY;
    #[cfg(test)]
    let mut margins = Vec::with_capacity(tokens);
    let mut routes = Vec::with_capacity(tokens);
    for (t, row) in logits.data().chunks_exact(experts).enumerate() {
        let scores: Vec<f32> = row.iter().map(|v| sigmoid(*v)).collect();
        let mut order: Vec<(usize, f32)> = scores
            .iter()
            .zip(&w.expert_bias)
            .map(|(s, b)| s + b)
            .enumerate()
            .collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let margin = order
            .get(w.top_k)
            .map_or(f32::INFINITY, |next| order[w.top_k - 1].1 - next.1);
        min_margin = min_margin.min(margin);
        #[cfg(test)]
        margins.push(margin);
        let chosen = &order[..w.top_k];
        let mut route: Vec<usize> = chosen.iter().map(|(e, _)| *e).collect();
        route.sort_unstable();
        routes.push(route);
        let sum: f32 = chosen.iter().map(|(e, _)| scores[*e]).sum::<f32>() + 1e-20;
        for &(e, _) in chosen {
            by_expert
                .entry(e)
                .or_default()
                .push((t, scores[e] / sum * w.scale));
        }
    }
    let mut routed = vec![0.0_f32; tokens * width];
    for (e, assigned) in by_expert {
        let (w_in, w_out) = expert(e)?;
        let rows: Vec<f32> = assigned
            .iter()
            .flat_map(|(t, _)| latent.data()[t * width..(t + 1) * width].iter().copied())
            .collect();
        let h = relu2(linear(
            &Tensor::from_vec(vec![assigned.len(), width], rows)?,
            &w_in,
        )?)?;
        let y = linear(&h, &w_out)?;
        for ((t, p), row) in assigned.iter().zip(y.data().chunks_exact(width)) {
            routed[t * width..(t + 1) * width]
                .iter_mut()
                .zip(row)
                .for_each(|(o, v)| *o += v * p);
        }
    }
    let routed = linear(&Tensor::from_vec(vec![tokens, width], routed)?, &w.up)?;
    let shared = linear(&relu2(linear(x, &w.fc_1)?)?, &w.fc_2)?;
    Ok(MoeOutput {
        output: shared.add(&routed)?,
        min_margin,
        #[cfg(test)]
        margins,
        routes,
    })
}
