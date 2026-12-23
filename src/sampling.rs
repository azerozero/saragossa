//! Deterministic sampling and logits filtering.

use std::collections::HashMap;

use crate::{InferError, Result};

/// Filtered discrete distribution as `(token, normalized probability)`.
pub type TokenDistribution = Vec<(usize, f32)>;

#[derive(Clone, Debug)]
/// Generates a deterministic pseudo-random stream for sampling.
pub struct DeterministicSampler {
    state: u64,
}

/// SplitMix64 state increment per draw (`next_u64`, GPU kernels).
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// State of `DeterministicSampler::new(seed)` BEFORE its draw `index` (0 = the
/// first): the state advances by a constant per draw, so the state of draw `i`
/// is computed without replaying the previous ones. Sampled DFlash thus draws
/// each verification row at the index of the token it would produce.
pub(crate) fn rng_state_for_draw(seed: u64, index: usize) -> u64 {
    seed.wrapping_add((index as u64).wrapping_mul(SPLITMIX_GAMMA))
}

impl DeterministicSampler {
    /// Creates a deterministic sampler from a seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Draws a uniform in [0, 1) on 24 bits (same computation as `splitmix_unit_f32`
    /// in the kernels).
    pub(crate) fn next_unit_f32(&mut self) -> f32 {
        let mantissa = (self.next_u64() >> 40) as u32;
        mantissa as f32 / (1_u32 << 24) as f32
    }

    /// Returns the current internal state.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// Advances the stream by one draw.
    pub fn advance(&mut self) {
        let _ = self.next_u64();
    }
}

/// Returns the index of the maximum, breaking ties toward the first maximum.
///
/// # Errors
///
/// Returns an error if the list is empty.
pub fn argmax(xs: &[f32]) -> Result<usize> {
    if xs.is_empty() {
        return Err(InferError::Dimension("argmax on empty logits".to_string()));
    }
    let mut best = 0_usize;
    let mut best_value = f32::NEG_INFINITY;
    for (idx, value) in xs.iter().copied().enumerate() {
        if value > best_value {
            best = idx;
            best_value = value;
        }
    }
    Ok(best)
}

/// Samples a token with temperature and nucleus sampling.
///
/// # Errors
///
/// Returns an error if the logits or parameters are invalid.
pub fn sample_token(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    sampler: &mut DeterministicSampler,
) -> Result<usize> {
    if temperature <= f32::EPSILON {
        return argmax(logits);
    }
    if logits.is_empty() {
        return Err(InferError::Dimension(
            "sampling on empty logits".to_string(),
        ));
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(InferError::Config(
            "invalid sampling temperature".to_string(),
        ));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(InferError::Config("invalid sampling top_p".to_string()));
    }

    let distribution = token_distribution_top_k_top_p(logits, temperature, top_p, 0)?;
    sample_from_token_distribution(&distribution, sampler)
}

/// Samples with temperature, top-k then top-p.
///
/// # Errors
///
/// Returns an error if the logits or parameters are invalid.
pub fn sample_token_top_k_top_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    sampler: &mut DeterministicSampler,
) -> Result<usize> {
    if top_k == 0 || top_k >= logits.len() {
        return sample_token(logits, temperature, top_p, sampler);
    }
    if temperature <= f32::EPSILON {
        return argmax(logits);
    }
    if logits.is_empty() {
        return Err(InferError::Dimension(
            "sampling on empty logits".to_string(),
        ));
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(InferError::Config(
            "invalid sampling temperature".to_string(),
        ));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(InferError::Config("invalid sampling top_p".to_string()));
    }

    let distribution = token_distribution_top_k_top_p(logits, temperature, top_p, top_k)?;
    sample_from_token_distribution(&distribution, sampler)
}

/// Computes a stable softmax distribution.
pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let temperature = temperature.max(0.000_1);
    let max = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| a.max(b));
    let mut sum = 0.0_f32;
    let mut out = Vec::with_capacity(logits.len());
    for logit in logits {
        let value = ((*logit - max) / temperature).exp();
        sum += value;
        out.push(value);
    }
    if sum <= f32::EPSILON {
        return vec![1.0 / logits.len() as f32; logits.len()];
    }
    for value in &mut out {
        *value /= sum;
    }
    out
}

/// Materializes the top-k/top-p distribution used by the sampler.
///
/// # Errors
///
/// Returns an error if the logits or parameters are invalid.
pub fn token_distribution_top_k_top_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
) -> Result<TokenDistribution> {
    if logits.is_empty() {
        return Err(InferError::Dimension(
            "distribution on empty logits".to_string(),
        ));
    }
    if temperature <= f32::EPSILON {
        return Ok(vec![(argmax(logits)?, 1.0)]);
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(InferError::Config(
            "invalid sampling temperature".to_string(),
        ));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(InferError::Config("invalid sampling top_p".to_string()));
    }

    let probs = softmax(logits, temperature);
    // On a small vocabulary (TTS cb0: k = 50 out of 3072), the sweep's insertions
    // cost more than `select_nth`: measured 8.3 vs 11.8 µs.
    let indexed_probs = if top_k > 0
        && top_k.saturating_mul(256) <= logits.len()
        && crate::runtime_flags::sampling_topk_scan_enabled()
    {
        top_k_by_rank(&probs, top_k)
    } else {
        let mut indexed_probs: TokenDistribution = probs.into_iter().enumerate().collect();
        if top_k == 0 || top_k >= logits.len() {
            if top_p >= 1.0 {
                // Full distribution: sorting the whole vocabulary (248k on
                // Qwen3.5) is only needed for the nucleus truncation. Natural order of
                // tokens, without the zero probabilities (exp underflow).
                indexed_probs.retain(|(_, prob)| *prob > 0.0);
                return normalize_distribution(indexed_probs, logits);
            }
            return normalize_distribution(nucleus_prefix(indexed_probs, top_p), logits);
        }
        indexed_probs.select_nth_unstable_by(top_k - 1, by_rank);
        indexed_probs.truncate(top_k);
        indexed_probs.sort_by(by_rank);
        indexed_probs
    };

    let top_sum = indexed_probs.iter().map(|(_, prob)| *prob).sum::<f32>();
    if top_sum <= f32::EPSILON {
        return Ok(vec![(argmax(logits)?, 1.0)]);
    }

    let mut nucleus = Vec::new();
    let mut cumulative = 0.0_f32;
    for (rank, item) in indexed_probs.into_iter().enumerate() {
        cumulative += item.1 / top_sum;
        nucleus.push(item);
        if rank == 0 || cumulative < top_p {
            continue;
        }
        break;
    }
    normalize_distribution(nucleus, logits)
}

/// Samples an already filtered distribution.
///
/// # Errors
///
/// Returns an error if the distribution is empty or degenerate.
pub fn sample_from_token_distribution(
    distribution: &[(usize, f32)],
    sampler: &mut DeterministicSampler,
) -> Result<usize> {
    if distribution.is_empty() {
        return Err(InferError::Dimension(
            "sampling on empty distribution".to_string(),
        ));
    }
    let sum = distribution.iter().map(|(_, prob)| *prob).sum::<f32>();
    if sum <= f32::EPSILON {
        return Err(InferError::Config(
            "degenerate sampling distribution".to_string(),
        ));
    }
    let roll = sampler.next_unit_f32() * sum;
    let mut acc = 0.0_f32;
    for (token, prob) in distribution {
        if *prob <= 0.0 {
            continue;
        }
        acc += *prob;
        if roll <= acc {
            return Ok(*token);
        }
    }
    distribution
        .last()
        .map(|(token, _)| *token)
        .ok_or_else(|| InferError::Dimension("empty distribution".to_string()))
}

/// Result of one exact speculative sampling step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LosslessSpeculativeSample {
    /// Tells whether the draft token is accepted.
    pub accepted: bool,
    /// Token to emit or replay on the target side.
    pub token: usize,
    /// Acceptance probability `min(1, p(t)/q(t))`.
    pub accept_probability: f32,
}

/// Applique l'accept/reject lossless de speculative sampling.
///
/// # Errors
///
/// Returns an error if the distributions are invalid.
pub fn lossless_speculative_sample(
    target: &[(usize, f32)],
    draft: &[(usize, f32)],
    draft_token: usize,
    sampler: &mut DeterministicSampler,
) -> Result<LosslessSpeculativeSample> {
    validate_distribution(target, "target")?;
    validate_distribution(draft, "draft")?;
    let p = distribution_probability(target, draft_token);
    let q = distribution_probability(draft, draft_token);
    let accept_probability = if q <= f32::EPSILON {
        if p > 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        (p / q).min(1.0)
    };
    let accepted = sampler.next_unit_f32() <= accept_probability;
    if accepted {
        return Ok(LosslessSpeculativeSample {
            accepted: true,
            token: draft_token,
            accept_probability,
        });
    }

    let residual = residual_distribution(target, draft)?;
    let token = sample_from_token_distribution(&residual, sampler)?;
    Ok(LosslessSpeculativeSample {
        accepted: false,
        token,
        accept_probability,
    })
}

/// Samples a dense distribution `probs[token]` (not necessarily
/// normalized): full path (top_k = 0, top_p = 1) of resident speculative decoding,
/// without materializing 248k (token, probability) pairs.
///
/// # Errors
///
/// Returns an error if the distribution is empty or degenerate.
pub fn sample_from_dense_distribution(
    probs: &[f32],
    sampler: &mut DeterministicSampler,
) -> Result<usize> {
    if probs.is_empty() {
        return Err(InferError::Dimension(
            "sampling on empty dense distribution".to_string(),
        ));
    }
    let sum = probs.iter().sum::<f32>();
    if !sum.is_finite() || sum <= f32::EPSILON {
        return Err(InferError::Config(
            "degenerate dense distribution".to_string(),
        ));
    }
    let roll = sampler.next_unit_f32() * sum;
    let mut acc = 0.0_f32;
    let mut last = None;
    for (token, prob) in probs.iter().enumerate() {
        if *prob <= 0.0 {
            continue;
        }
        acc += *prob;
        last = Some(token);
        if roll <= acc {
            return Ok(token);
        }
    }
    last.ok_or_else(|| InferError::Config("dense distribution without mass".to_string()))
}

/// Lossless accept/reject on full dense distributions (`p[token]`,
/// `q[token]`): same decision as [`lossless_speculative_sample`], residual
/// `max(p - q, 0)` built in one pass.
///
/// # Errors
///
/// Returns an error if the distributions are empty, of different sizes
/// or if `draft_token` is outside the vocabulary.
pub fn lossless_speculative_sample_dense(
    target: &[f32],
    draft: &[f32],
    draft_token: usize,
    sampler: &mut DeterministicSampler,
) -> Result<LosslessSpeculativeSample> {
    if target.is_empty() || target.len() != draft.len() {
        return Err(InferError::Dimension(format!(
            "distributions denses target={} draft={}",
            target.len(),
            draft.len()
        )));
    }
    let (Some(p), Some(q)) = (target.get(draft_token), draft.get(draft_token)) else {
        return Err(InferError::Dimension(format!(
            "draft token {draft_token} outside vocabulary {}",
            target.len()
        )));
    };
    let accept_probability = if *q <= f32::EPSILON {
        if *p > 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        (*p / *q).min(1.0)
    };
    let accepted = sampler.next_unit_f32() <= accept_probability;
    if accepted {
        return Ok(LosslessSpeculativeSample {
            accepted: true,
            token: draft_token,
            accept_probability,
        });
    }
    // Same threshold as `residual_distribution` (pairs): a residual <= EPSILON
    // carries no mass.
    let mut residual_sum = 0.0_f32;
    let residual: Vec<f32> = target
        .iter()
        .zip(draft)
        .map(|(p, q)| {
            let value = (*p - *q).max(0.0);
            if value <= f32::EPSILON {
                return 0.0;
            }
            residual_sum += value;
            value
        })
        .collect();
    let token = if residual_sum <= f32::EPSILON {
        sample_from_dense_distribution(target, sampler)?
    } else {
        sample_from_dense_distribution(&residual, sampler)?
    };
    Ok(LosslessSpeculativeSample {
        accepted: false,
        token,
        accept_probability,
    })
}

/// Total order (descending probability, then index): identical to the stable
/// sort by descending probability of the enumerated distribution, and with
/// no ties, so a partial selection returns exactly its prefix.
/// Increasing integer key of `f32::total_cmp`: same order on all
/// values, including NaN and signed zeros.
fn total_cmp_key(value: f32) -> i32 {
    let bits = value.to_bits() as i32;
    bits ^ (((bits >> 31) as u32) >> 1) as i32
}

/// The first `k` ranks of [`by_rank`] (descending probability, ascending
/// index), sorted, in one sweep: a candidate enters only if it beats the
/// k-th; on an equal key, its larger index ranks it after. Since `by_rank`
/// is a strict total order, the result equals `select_nth` then sort.
fn top_k_by_rank(probs: &[f32], k: usize) -> TokenDistribution {
    let mut top: TokenDistribution = Vec::with_capacity(k + 1);
    let mut threshold = i32::MIN;
    for (idx, &prob) in probs.iter().enumerate() {
        if top.len() == k && total_cmp_key(prob) <= threshold {
            continue;
        }
        let item = (idx, prob);
        let pos = top.partition_point(|other| by_rank(other, &item).is_lt());
        top.insert(pos, item);
        if top.len() > k {
            top.pop();
        }
        if top.len() == k {
            threshold = top
                .last()
                .map_or(i32::MIN, |(_, prob)| total_cmp_key(*prob));
        }
    }
    top
}

fn by_rank(
    (left_idx, left): &(usize, f32),
    (right_idx, right): &(usize, f32),
) -> std::cmp::Ordering {
    right.total_cmp(left).then_with(|| left_idx.cmp(right_idx))
}

/// Nucleus prefix of the full sort by [`by_rank`], cumulative sum included: same
/// result bit for bit as sorting the whole vocabulary then truncating, but only the
/// first `k` are sorted, with `k` quadrupling until their mass
/// reaches `top_p`. On 248k tokens, the nucleus almost always fits
/// in the first 256: O(V) instead of O(V log V) per token.
fn nucleus_prefix(mut indexed_probs: TokenDistribution, top_p: f32) -> TokenDistribution {
    let len = indexed_probs.len();
    let mut k = len.min(256);
    loop {
        if k < len {
            indexed_probs.select_nth_unstable_by(k - 1, by_rank);
        }
        let head = &mut indexed_probs[..k];
        head.sort_by(by_rank);
        let mut cumulative = 0.0_f32;
        for (rank, (_, prob)) in head.iter().enumerate() {
            cumulative += prob;
            if cumulative >= top_p {
                indexed_probs.truncate(rank + 1);
                return indexed_probs;
            }
        }
        if k == len {
            return indexed_probs;
        }
        k = len.min(k.saturating_mul(4));
    }
}

fn normalize_distribution(
    mut distribution: TokenDistribution,
    fallback_logits: &[f32],
) -> Result<TokenDistribution> {
    let sum = distribution.iter().map(|(_, prob)| *prob).sum::<f32>();
    if sum <= f32::EPSILON {
        return Ok(vec![(argmax(fallback_logits)?, 1.0)]);
    }
    for (_, prob) in &mut distribution {
        *prob /= sum;
    }
    Ok(distribution)
}

fn validate_distribution(distribution: &[(usize, f32)], name: &str) -> Result<()> {
    if distribution.is_empty() {
        return Err(InferError::Dimension(format!("empty distribution {name}")));
    }
    let mut sum = 0.0_f32;
    for (_, prob) in distribution {
        if !prob.is_finite() || *prob < 0.0 {
            return Err(InferError::Config(format!(
                "distribution {name} contains an invalid probability"
            )));
        }
        sum += *prob;
    }
    if sum <= f32::EPSILON {
        return Err(InferError::Config(format!(
            "degenerate distribution {name}"
        )));
    }
    Ok(())
}

fn distribution_probability(distribution: &[(usize, f32)], token: usize) -> f32 {
    distribution
        .iter()
        .find_map(|(candidate, prob)| (*candidate == token).then_some(*prob))
        .unwrap_or(0.0)
}

fn residual_distribution(
    target: &[(usize, f32)],
    draft: &[(usize, f32)],
) -> Result<TokenDistribution> {
    // Token-indexed table: a linear scan of the draft per target token
    // cost vocab² (248k² on Qwen3.5) at each rejection. First match kept,
    // like `distribution_probability`.
    let mut draft_probs: HashMap<usize, f32> = HashMap::with_capacity(draft.len());
    for (token, q) in draft {
        draft_probs.entry(*token).or_insert(*q);
    }
    let mut residual = Vec::new();
    for (token, p) in target {
        let q = draft_probs.get(token).copied().unwrap_or(0.0);
        let prob = (*p - q).max(0.0);
        if prob > f32::EPSILON {
            residual.push((*token, prob));
        }
    }
    let sum = residual.iter().map(|(_, prob)| *prob).sum::<f32>();
    if sum <= f32::EPSILON {
        return Ok(target.to_vec());
    }
    for (_, prob) in &mut residual {
        *prob /= sum;
    }
    Ok(residual)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nucleus_prefix_stops_at_exact_top_p() {
        // Exact binary fractions: no softmax rounding hides the equality.
        let ranked = [(3, 0.5_f32), (1, 0.25), (0, 0.125), (2, 0.125)];
        // Exercise the direct sort and the partial selection (beyond 256).
        for len in [4, 300] {
            let mut probs = vec![0.0_f32; len];
            probs[..4].copy_from_slice(&[0.125, 0.25, 0.125, 0.5]);
            for (top_p, kept) in [(0.5_f32, 1), (0.75, 2), (0.875, 3)] {
                let expected = &ranked[..kept];
                assert_eq!(expected.iter().map(|(_, prob)| *prob).sum::<f32>(), top_p);
                let got = nucleus_prefix(probs.iter().copied().enumerate().collect(), top_p);
                // Includes the token that reaches the threshold and excludes its successor.
                assert_eq!(got, expected, "len={len} top_p={top_p}");
            }
        }
    }

    #[test]
    fn nucleus_prefix_matches_full_sort() {
        // Oracle: the old path, full stable sort then cumulative sum.
        fn reference(probs: &[f32], top_p: f32) -> TokenDistribution {
            let mut indexed: TokenDistribution = probs.iter().copied().enumerate().collect();
            indexed.sort_by(|(_, left), (_, right)| right.total_cmp(left));
            let mut nucleus = Vec::new();
            let mut cumulative = 0.0_f32;
            for item in indexed {
                cumulative += item.1;
                nucleus.push(item);
                if cumulative >= top_p {
                    break;
                }
            }
            nucleus
        }
        let mut state = 0x9e37_79b9_u32;
        for &len in &[1_usize, 7, 256, 257, 1024, 5000, 70_000] {
            for &temperature in &[0.05_f32, 0.7, 5.0, 1000.0] {
                // Quantized logits: many ties, short and long nuclei.
                let logits: Vec<f32> = (0..len)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        f32::from((state >> 24) as u8) / 16.0
                    })
                    .collect();
                let probs = softmax(&logits, temperature);
                for &top_p in &[0.01_f32, 0.5, 0.9, 0.999, 1.0 - f32::EPSILON] {
                    let got = nucleus_prefix(probs.iter().copied().enumerate().collect(), top_p);
                    let want = reference(&probs, top_p);
                    assert_eq!(got.len(), want.len(), "len={len} t={temperature} p={top_p}");
                    for (g, w) in got.iter().zip(&want) {
                        assert_eq!(g.0, w.0);
                        assert_eq!(g.1.to_bits(), w.1.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn top_k_partial_selection_matches_full_sort() {
        // Reference: full sort then truncation, the old path.
        fn reference(
            logits: &[f32],
            temperature: f32,
            top_p: f32,
            top_k: usize,
        ) -> TokenDistribution {
            let mut indexed: TokenDistribution = softmax(logits, temperature)
                .into_iter()
                .enumerate()
                .collect();
            indexed.sort_by(|(left_idx, left), (right_idx, right)| {
                right.total_cmp(left).then_with(|| left_idx.cmp(right_idx))
            });
            indexed.truncate(top_k);
            let top_sum = indexed.iter().map(|(_, prob)| *prob).sum::<f32>();
            if top_sum <= f32::EPSILON {
                return vec![(argmax(logits).expect("invariant: non-empty logits"), 1.0)];
            }
            let mut nucleus = Vec::new();
            let mut cumulative = 0.0_f32;
            for (rank, item) in indexed.into_iter().enumerate() {
                cumulative += item.1 / top_sum;
                nucleus.push(item);
                if rank == 0 || cumulative < top_p {
                    continue;
                }
                break;
            }
            normalize_distribution(nucleus, logits).expect("invariant: non-empty nucleus")
        }
        let mut sampler = DeterministicSampler::new(11);
        let mut cases: Vec<Vec<f32>> = (0..40)
            .map(|case| {
                let len = [3, 20, 21, 257, 4096][case % 5];
                // Frequent ties (quantized logits) to exercise the index tie-break.
                (0..len)
                    .map(|_| (sampler.next_unit_f32() * 16.0).floor() - 8.0)
                    .collect()
            })
            .collect();
        // Total equality, partial `-inf` and mass concentrated on one token. The
        // `top_sum <= EPSILON` fallback stays unreachable (top_sum ≥ 1/V); the
        // reference copies it to stay faithful to the old path.
        cases.push(vec![0.0; 21]);
        cases.push(vec![1.0, f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 0.5]);
        let mut crushed = vec![0.0_f32; 300];
        crushed[299] = 200.0;
        cases.push(crushed);
        for logits in &cases {
            let len = logits.len();
            // All k on small vocabularies, a grid otherwise; top_k ≥ V
            // takes the path without truncation, outside this test's scope.
            let ks: Vec<usize> = if len <= 21 {
                (1..len).collect()
            } else {
                vec![1, 20, len.min(64), len - 1]
            };
            for (top_k, top_p) in ks.into_iter().flat_map(|k| [(k, 1.0), (k, 0.8), (k, 0.5)]) {
                let fast = token_distribution_top_k_top_p(logits, 0.7, top_p, top_k)
                    .expect("invariant: valid logits");
                let full = reference(logits, 0.7, top_p, top_k);
                assert_eq!(fast.len(), full.len());
                for (a, b) in fast.iter().zip(&full) {
                    assert_eq!(a.0, b.0);
                    assert_eq!(a.1.to_bits(), b.1.to_bits());
                }
            }
        }
    }

    #[test]
    fn sampling_skips_zero_probability_entries() {
        let distribution = vec![(0, 0.0), (1, 0.0), (2, 1.0)];
        let mut sampler = DeterministicSampler::new(7);
        for _ in 0..64 {
            let token = sample_from_token_distribution(&distribution, &mut sampler)
                .expect("invariant: valid distribution");
            assert_eq!(token, 2);
        }
        let full = token_distribution_top_k_top_p(&[0.0, -200.0, 1.0], 1.0, 1.0, 0)
            .expect("invariant: valid logits");
        assert!(full.iter().all(|(_, prob)| *prob > 0.0));
        assert_eq!(full.len(), 2);
    }

    #[test]
    fn dense_speculative_sample_matches_sparse() {
        let target = [0.5_f32, 0.0, 0.25, 0.25];
        let draft = [0.25_f32, 0.25, 0.5, 0.0];
        let sparse = |probs: &[f32]| -> Vec<(usize, f32)> {
            probs
                .iter()
                .enumerate()
                .filter(|(_, prob)| **prob > 0.0)
                .map(|(token, prob)| (token, *prob))
                .collect()
        };
        for draft_token in 0..4 {
            for seed in 0..32_u64 {
                let mut left = DeterministicSampler::new(seed);
                let mut right = DeterministicSampler::new(seed);
                let a = lossless_speculative_sample(
                    &sparse(&target),
                    &sparse(&draft),
                    draft_token,
                    &mut left,
                )
                .expect("invariant: valid distributions");
                let b = lossless_speculative_sample_dense(&target, &draft, draft_token, &mut right)
                    .expect("invariant: valid distributions");
                assert_eq!((a.accepted, a.token), (b.accepted, b.token));
                assert!((a.accept_probability - b.accept_probability).abs() < 1e-6);
            }
        }
        let mut sampler = DeterministicSampler::new(3);
        for _ in 0..16 {
            let token = sample_from_dense_distribution(&[0.0, 0.0, 1.0, 0.0], &mut sampler)
                .expect("invariant: valid distribution");
            assert_eq!(token, 2);
        }
        // Empty residual (draft == target): fall back to the target, same draw.
        for seed in 0..8_u64 {
            let mut left = DeterministicSampler::new(seed);
            let mut right = DeterministicSampler::new(seed);
            let a = lossless_speculative_sample(&sparse(&target), &sparse(&target), 1, &mut left)
                .expect("invariant: valid distributions");
            let b = lossless_speculative_sample_dense(&target, &target, 1, &mut right)
                .expect("invariant: valid distributions");
            assert_eq!((a.accepted, a.token), (b.accepted, b.token));
        }
        assert!(lossless_speculative_sample_dense(&target, &draft[..3], 0, &mut sampler).is_err());
        assert!(lossless_speculative_sample_dense(&target, &draft, 9, &mut sampler).is_err());
    }

    #[test]
    fn residual_distribution_matches_linear_scan() {
        let target = vec![(0, 0.5), (3, 0.3), (7, 0.2)];
        let draft = vec![(7, 0.6), (0, 0.1), (5, 0.3)];
        let residual =
            residual_distribution(&target, &draft).expect("invariant: valid distributions");
        let expected: Vec<(usize, f32)> = target
            .iter()
            .map(|(token, p)| {
                (
                    *token,
                    (p - distribution_probability(&draft, *token)).max(0.0),
                )
            })
            .filter(|(_, prob)| *prob > f32::EPSILON)
            .collect();
        let sum: f32 = expected.iter().map(|(_, prob)| prob).sum();
        let expected: Vec<(usize, f32)> = expected
            .into_iter()
            .map(|(token, prob)| (token, prob / sum))
            .collect();
        assert_eq!(residual, expected);
        assert_eq!(residual.len(), 2);
        assert!(residual.iter().all(|(token, _)| *token != 7));

        // Arbitrary identifiers (public API): neither overflow nor allocation.
        let huge = vec![(usize::MAX, 0.5), (1, 0.5)];
        let residual = residual_distribution(&huge, &[(usize::MAX, 1.0)])
            .expect("invariant: valid distributions");
        assert_eq!(residual, vec![(1, 1.0)]);
    }

    #[test]
    fn argmax_returns_first_max() {
        assert_eq!(
            argmax(&[1.0, 3.0, 3.0, 2.0]).expect("invariant: non-empty logits"),
            1
        );
    }

    #[test]
    fn argmax_ignores_nan_and_masked_logits() -> Result<()> {
        let mask = f32::NEG_INFINITY;
        assert_eq!(argmax(&[mask, f32::MIN])?, 1);
        assert_eq!(argmax(&[f32::NAN, -0.0, 0.0, f32::NAN])?, 1);
        assert_eq!(argmax(&[mask, f32::NAN, f32::INFINITY, f32::INFINITY])?, 2);
        assert_eq!(argmax(&[f32::NAN, mask])?, 0);
        Ok(())
    }

    #[test]
    fn argmax_rejects_empty_logits() {
        let err = argmax(&[]).expect_err("invariant: empty logits rejected");
        assert!(matches!(err, InferError::Dimension(_)));
    }

    #[test]
    fn sampling_is_seed_deterministic() {
        let logits = [0.0, 1.0, 2.0, 3.0];
        let mut left = DeterministicSampler::new(42);
        let mut right = DeterministicSampler::new(42);

        let left_tokens = (0..8)
            .map(|_| sample_token(&logits, 0.8, 1.0, &mut left))
            .collect::<Result<Vec<_>>>()
            .expect("invariant: valid sampling");
        let right_tokens = (0..8)
            .map(|_| sample_token(&logits, 0.8, 1.0, &mut right))
            .collect::<Result<Vec<_>>>()
            .expect("invariant: valid sampling");

        assert_eq!(left_tokens, right_tokens);
    }

    #[test]
    fn sampling_top_p_keeps_best_token_when_nucleus_is_tight() {
        let mut sampler = DeterministicSampler::new(7);
        let token = sample_token(&[0.0, 1.0, 8.0], 1.0, 0.1, &mut sampler)
            .expect("invariant: valid sampling");

        assert_eq!(token, 2);
    }

    #[test]
    fn softmax_sums_to_one() {
        let probs = softmax(&[0.0, 1.0, 2.0], 1.0);
        let sum = probs.iter().sum::<f32>();
        assert!((sum - 1.0).abs() < 1.0e-6);
        assert!(probs[2] > probs[1]);
    }

    #[test]
    fn sampling_top_k_limits_candidates() {
        let mut sampler = DeterministicSampler::new(7);
        let token = sample_token_top_k_top_p(&[8.0, 7.0, 6.0, 5.0], 1.0, 1.0, 2, &mut sampler)
            .expect("invariant: valid sampling");

        assert!(token <= 1, "token={token}");
    }

    #[test]
    fn rng_state_for_draw_is_state_before_draw() {
        for seed in [0_u64, 7, u64::MAX - 3] {
            let mut sampler = DeterministicSampler::new(seed);
            for index in 0..64 {
                assert_eq!(rng_state_for_draw(seed, index), sampler.state());
                sampler.advance();
            }
        }
    }

    #[test]
    fn sampler_advance_matches_one_draw() {
        let mut left = DeterministicSampler::new(42);
        let mut right = DeterministicSampler::new(42);

        left.advance();
        let _ = right.next_unit_f32();

        assert_eq!(left.state(), right.state());
    }

    #[test]
    fn lossless_speculative_sampling_matches_target_distribution() {
        let target = vec![(0, 0.10), (1, 0.35), (2, 0.55)];
        let draft = vec![(0, 0.60), (1, 0.20), (2, 0.20)];
        let samples = 20_000usize;
        let mut counts = [0usize; 3];

        for seed in 0..samples {
            let mut sampler = DeterministicSampler::new(seed as u64);
            let draft_token = sample_from_token_distribution(&draft, &mut sampler)
                .expect("invariant: valid draft distribution");
            let sample = lossless_speculative_sample(&target, &draft, draft_token, &mut sampler)
                .expect("invariant: valid distributions");
            counts[sample.token] += 1;
        }

        for (token, expected) in target {
            let observed = counts[token] as f32 / samples as f32;
            assert!(
                (observed - expected).abs() < 0.015,
                "token={token} observed={observed} expected={expected}"
            );
        }
    }

    #[test]
    fn lossless_speculative_sampling_rejects_from_residual() {
        let target = vec![(0, 0.0), (1, 0.25), (2, 0.75)];
        let draft = vec![(0, 1.0)];
        let mut sampler = DeterministicSampler::new(1);

        let sample = lossless_speculative_sample(&target, &draft, 0, &mut sampler)
            .expect("invariant: valid distributions");

        assert!(!sample.accepted);
        assert_ne!(sample.token, 0);
    }

    /// Bit-level oracle: top-k sweep against `select_nth` then sort, on
    /// logits with ties, -inf, NaN, signed zeros and k outside the vocabulary.
    #[test]
    fn topk_scan_matches_select_nth_bitwise() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bits = |dist: &Result<TokenDistribution>| match dist {
            Ok(dist) => Ok(dist
                .iter()
                .map(|(i, p)| (*i, p.to_bits()))
                .collect::<Vec<_>>()),
            Err(error) => Err(error.to_string()),
        };
        for case in 0..600_usize {
            let vocab = [1, 2, 7, 300, 4099, 13_000][case % 6];
            let mut logits: Vec<f32> = (0..vocab)
                .map(|_| {
                    let raw = next();
                    match case % 5 {
                        // Ex aequo massifs.
                        0 => (raw % 4) as f32,
                        1 => (raw % 20_000) as f32 / 1000.0 - 10.0,
                        // Ascending: each element enters the top-k.
                        2 => (raw % 3) as f32 * 1e-3,
                        _ => (raw % 200) as f32 * 0.25 - 25.0,
                    }
                })
                .collect();
            if case % 5 == 2 {
                for (i, value) in logits.iter_mut().enumerate() {
                    *value += i as f32 * 1e-3;
                }
            }
            for value in logits.iter_mut() {
                match next() % 23 {
                    0 => *value = f32::NEG_INFINITY,
                    1 if case % 7 == 0 => *value = f32::NAN,
                    2 => *value = -0.0,
                    3 => *value = 0.0,
                    _ => {}
                }
            }
            if case % 11 == 0 {
                logits
                    .iter_mut()
                    .for_each(|value| *value = f32::NEG_INFINITY);
            }
            let top_k = [1, 2, 20, 32, 50, vocab, vocab + 3][case / 6 % 7];
            let temperature = [0.7, 1.0, 0.05, 2.5][case % 4];
            let top_p = [0.95, 1.0, 0.5, 0.0001][case / 4 % 4];
            let run = |scan: bool| {
                crate::runtime_flags::with_sampling_topk_scan(scan, || {
                    token_distribution_top_k_top_p(&logits, temperature, top_p, top_k)
                })
            };
            let (scan, reference) = (run(true), run(false));
            assert_eq!(bits(&scan), bits(&reference), "cas {case}");
            for draw in 0..4_u64 {
                let token = |scan: bool| {
                    crate::runtime_flags::with_sampling_topk_scan(scan, || {
                        let mut sampler = DeterministicSampler::new(draw ^ case as u64);
                        sample_token_top_k_top_p(&logits, temperature, top_p, top_k, &mut sampler)
                            .map_err(|error| error.to_string())
                    })
                };
                assert_eq!(token(true), token(false), "cas {case} tirage {draw}");
            }
        }
    }
}

#[cfg(test)]
mod mutation_tests;
