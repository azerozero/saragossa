//! `qwen4_exp` MoE: f32 softmax over all experts, top-k, renormalization
//! (`norm_topk_prob`), shared expert weighted by `σ(shared_expert_gate)`
//! outside the renormalization (modeling l. 912-992). Experts are dequantized
//! one by one, only when routed.

use super::math::{linear, sigmoid, silu};
use crate::{Result, Tensor};

/// MoE weights excluding the routed experts.
pub(crate) struct MoeWeights {
    pub(crate) router: Tensor,
    pub(crate) shared_gate: Tensor,
    pub(crate) shared_up: Tensor,
    pub(crate) shared_down: Tensor,
    pub(crate) shared_expert_gate: Tensor,
    pub(crate) top_k: usize,
    pub(crate) norm_topk_prob: bool,
}

/// MoE output and routed experts per token (sorted sets).
pub(crate) struct MoeOutput {
    pub(crate) output: Tensor,
    pub(crate) routing: Vec<Vec<usize>>,
    /// Probability gap between the k-th and (k+1)-th expert, per token.
    pub(crate) margins: Vec<f32>,
    /// Logit gap between the k-th and (k+1)-th expert, per token, in the
    /// space the Metal top-k ranks.
    pub(crate) logit_margins: Vec<f32>,
    /// `(k-th, (k+1)-th)` experts at the top-k cutoff, per token.
    pub(crate) boundary: Vec<(usize, usize)>,
}

fn gated_mlp(x: &Tensor, gate: &Tensor, up: &Tensor, down: &Tensor) -> Result<Tensor> {
    let g = linear(x, gate)?;
    let u = linear(x, up)?;
    let hidden = g
        .data()
        .iter()
        .zip(u.data())
        .map(|(a, b)| silu(*a) * b)
        .collect();
    let hidden = Tensor::from_vec(g.shape().to_vec(), hidden)?;
    linear(&hidden, down)
}

/// Expert indices by router logit, descending, ties by ascending index: the
/// order of the Metal top-k (`topk_better`).
// NOTE: ranking logits, not probabilities: rounding in exp and the division
// is monotone but not strict, so two distinct logits can share a probability
// and would then be ordered by index. `+ 0.0` folds -0.0 into +0.0, which
// Metal's `==` already treats as equal. Metal never selects a NaN while
// `total_cmp` would rank it, so non-finite logits are rejected.
fn rank_logits(row: &[f32]) -> Result<Vec<usize>> {
    if let Some(bad) = row.iter().find(|v| !v.is_finite()) {
        return Err(crate::InferError::Shape(format!(
            "non-finite router logit {bad}"
        )));
    }
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| (row[b] + 0.0).total_cmp(&(row[a] + 0.0)).then(a.cmp(&b)));
    Ok(order)
}

/// Natural top-k and the first excluded expert on the captured GPU logits.
#[cfg(all(test, gpu_metal, feature = "devtools"))]
pub(crate) fn topk_boundary(row: &[f32], k: usize) -> Result<(Vec<u32>, usize, f32)> {
    let order = rank_logits(row)?;
    assert!(k > 0 && k < order.len());
    let ids = order[..k].iter().map(|&id| id as u32).collect();
    Ok((ids, order[k], row[order[k - 1]] - row[order[k]]))
}

/// MoE over `x` `[T, hidden]`; `expert(e)` returns the dequantized `(gate, up, down)`.
pub(crate) fn moe(
    x: &Tensor,
    w: &MoeWeights,
    forced: Option<&[Option<Vec<usize>>]>,
    mut expert: impl FnMut(usize) -> Result<(Tensor, Tensor, Tensor)>,
) -> Result<MoeOutput> {
    let (tokens, hidden) = x.as_matrix()?;
    let logits = linear(x, &w.router)?;
    let experts = logits.as_matrix()?.1;
    let mut chosen: Vec<Vec<(usize, f32)>> = Vec::with_capacity(tokens);
    let mut margins = Vec::with_capacity(tokens);
    let mut logit_margins = Vec::with_capacity(tokens);
    let mut boundary = Vec::with_capacity(tokens);
    // The router's own selection, kept even when a selection is forced.
    let mut natural: Vec<Vec<usize>> = Vec::with_capacity(tokens);
    for row in logits.data().chunks_exact(experts) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        let all: Vec<f32> = exp.iter().map(|e| e / sum).collect();
        let mut order = rank_logits(row)?;
        let pair = order.get(w.top_k - 1).zip(order.get(w.top_k));
        boundary.push(pair.map_or((usize::MAX, usize::MAX), |(&k, &n)| (k, n)));
        margins.push(pair.map_or(f32::INFINITY, |(&k, &n)| all[k] - all[n]));
        logit_margins.push(pair.map_or(f32::INFINITY, |(&k, &n)| row[k] - row[n]));
        order.truncate(w.top_k);
        let mut probs: Vec<(usize, f32)> = order.iter().map(|&e| (e, all[e])).collect();
        let mut own: Vec<usize> = probs.iter().map(|p| p.0).collect();
        own.sort_unstable();
        natural.push(own);
        // Oracles: forced experts (near-tie in the oracle), weights from the
        // router's own probabilities renormalized over the forced set.
        if let Some(set) = forced
            .and_then(|f| f.get(chosen.len()))
            .and_then(Option::as_ref)
        {
            probs = set
                .iter()
                .map(|&e| {
                    all.get(e).map(|&p| (e, p)).ok_or_else(|| {
                        crate::InferError::Shape(format!("forced expert {e} outside {experts}"))
                    })
                })
                .collect::<Result<_>>()?;
        }
        if w.norm_topk_prob {
            let total: f32 = probs.iter().map(|p| p.1).sum();
            probs.iter_mut().for_each(|p| p.1 /= total);
        }
        chosen.push(probs);
    }
    let mut out = vec![0.0_f32; tokens * hidden];
    for e in 0..experts {
        let rows: Vec<(usize, f32)> = chosen
            .iter()
            .enumerate()
            .filter_map(|(t, picks)| picks.iter().find(|p| p.0 == e).map(|p| (t, p.1)))
            .collect();
        if rows.is_empty() {
            continue;
        }
        let (gate, up, down) = expert(e)?;
        let mut input = Vec::with_capacity(rows.len() * hidden);
        for (t, _) in &rows {
            input.extend_from_slice(&x.data()[t * hidden..(t + 1) * hidden]);
        }
        let y = gated_mlp(
            &Tensor::from_vec(vec![rows.len(), hidden], input)?,
            &gate,
            &up,
            &down,
        )?;
        for (r, (t, weight)) in rows.iter().enumerate() {
            for (o, v) in out[t * hidden..(t + 1) * hidden]
                .iter_mut()
                .zip(&y.data()[r * hidden..(r + 1) * hidden])
            {
                *o += v * weight;
            }
        }
    }
    let shared = gated_mlp(x, &w.shared_gate, &w.shared_up, &w.shared_down)?;
    let shared_gate = linear(x, &w.shared_expert_gate)?;
    for t in 0..tokens {
        let g = sigmoid(shared_gate.data()[t]);
        for (o, s) in out[t * hidden..(t + 1) * hidden]
            .iter_mut()
            .zip(&shared.data()[t * hidden..(t + 1) * hidden])
        {
            *o += g * s;
        }
    }
    // Own routing (before forcing): oracles compare the router's choice,
    // not the forced set.
    let routing = natural;
    Ok(MoeOutput {
        output: Tensor::from_vec(vec![tokens, hidden], out)?,
        routing,
        margins,
        logit_margins,
        boundary,
    })
}

#[cfg(test)]
mod tests {
    use super::rank_logits;

    #[test]
    fn rank_logits_follows_the_metal_order() -> crate::Result<()> {
        // Signed zeros tie and fall back to the index, like Metal's `==`.
        assert_eq!(rank_logits(&[0.0, -0.0, 1.0])?, vec![2, 0, 1]);
        assert_eq!(rank_logits(&[-0.0, 0.0])?, vec![0, 1]);
        // Logits one ulp apart keep their order even where their
        // probabilities round to the same value.
        let hi = 20.0_f32;
        let lo = f32::from_bits(hi.to_bits() - 1);
        assert_eq!(rank_logits(&[lo, hi])?, vec![1, 0]);
        assert!(rank_logits(&[0.0, f32::NAN]).is_err());
        assert!(rank_logits(&[f32::INFINITY]).is_err());
        Ok(())
    }
}
