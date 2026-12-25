//! SuffixDecoding (arXiv 2411.04975): a CPU suffix tree over the prompt and the
//! output, with no model and no training. The node of the longest context
//! suffix that was already followed by a continuation gives the start. The
//! draft follows the most frequent child while the cumulative empirical
//! probability stays above `min_prob`, for at most `match depth` tokens
//! (factor α = 1 of the paper). The output is a chain: the existing row
//! verification accepts exactly the prefix that greedy AR would have emitted.
//!
//! With `min_prob = 1`, the draft stops where past occurrences diverge. This
//! is the "by proof" guard of the kimi-k3-in-c lookup (`spec_draft`),
//! generalized to all occurrences instead of the last two.

use std::collections::HashMap;

/// Maximum tree depth: match plus continuation.
// NOTE: O(N·MAX_DEPTH) nodes (≈ 400 MB at 256k prompt tokens); a real
// compressed suffix tree (Ukkonen) if the opt-in is used on long prompts.
const MAX_DEPTH: usize = 24;
/// Longest match considered: leaves at least 8 continuation tokens
/// under `MAX_DEPTH`.
const MAX_MATCH: usize = 16;
/// Root, never a child: also serves as "no child" in `Node::best`.
const ROOT: usize = 0;

/// Settings of the suffix source (`runtime_flags::suffix_draft`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SuffixParams {
    /// Minimum match (tokens) before proposing.
    pub min_match: usize,
    /// Cumulative empirical probability below which the draft stops.
    pub min_prob: f32,
}

#[derive(Clone, Copy)]
struct Node {
    token: usize,
    /// Occurrences of the root → node chain.
    count: usize,
    /// Most frequent child (the most recent on ties), `ROOT` if none.
    best: usize,
}

pub(crate) struct SuffixTree {
    params: SuffixParams,
    nodes: Vec<Node>,
    children: HashMap<(usize, usize), usize>,
    /// `active[k]` : node of the last `k` tokens, `k < MAX_DEPTH`.
    active: Vec<usize>,
    scratch: Vec<usize>,
}

impl SuffixTree {
    /// Conservative admission estimate for a session of at most `tokens`
    /// indexed positions. Each push adds at most MAX_DEPTH nodes and edges.
    /// Allow doubled node capacity and four buckets per edge during rehash.
    #[cfg(any(test, gpu_metal))]
    pub(crate) fn estimated_peak_bytes(tokens: usize) -> u64 {
        let bucket = size_of::<((usize, usize), usize)>() + 1;
        let per_node = 2 * size_of::<Node>() + 4 * bucket;
        (tokens as u64).saturating_mul((MAX_DEPTH * per_node) as u64)
    }

    pub(crate) fn new(params: SuffixParams) -> Self {
        Self {
            params,
            nodes: vec![Node {
                token: 0,
                count: 0,
                best: ROOT,
            }],
            children: HashMap::new(),
            active: vec![ROOT],
            scratch: Vec::with_capacity(MAX_DEPTH),
        }
    }

    /// Adds a token: extends every active suffix (`MAX_DEPTH` insertions).
    pub(crate) fn push(&mut self, token: usize) {
        let mut next = std::mem::take(&mut self.scratch);
        next.clear();
        next.push(ROOT);
        for (depth, &parent) in self.active.iter().enumerate() {
            let nodes = &mut self.nodes;
            let child = *self.children.entry((parent, token)).or_insert_with(|| {
                nodes.push(Node {
                    token,
                    count: 0,
                    best: ROOT,
                });
                nodes.len() - 1
            });
            nodes[child].count += 1;
            let best = nodes[parent].best;
            if best == ROOT || nodes[child].count >= nodes[best].count {
                nodes[parent].best = child;
            }
            if depth + 1 < MAX_DEPTH {
                next.push(child);
            }
        }
        self.scratch = std::mem::replace(&mut self.active, next);
    }

    /// Draft of at most `max_draft` tokens, `None` without a long enough
    /// match or if the first token does not reach `min_prob`.
    pub(crate) fn propose(&self, max_draft: usize) -> Option<Vec<usize>> {
        let (depth, &start) = self
            .active
            .iter()
            .enumerate()
            .take(MAX_MATCH + 1)
            .skip(self.params.min_match.max(1))
            .rev()
            .find(|(_, &node)| self.nodes[node].best != ROOT)?;
        let budget = max_draft.min(depth);
        let mut draft = Vec::with_capacity(budget);
        // The occurrence that ends the context has no continuation yet.
        let mut total = self.nodes[start].count.saturating_sub(1).max(1);
        let mut node = start;
        let mut prob = 1.0_f64;
        while draft.len() < budget {
            let best = self.nodes[node].best;
            if best == ROOT {
                break;
            }
            #[expect(clippy::cast_precision_loss, reason = "counters ≪ 2^52")]
            let step = self.nodes[best].count as f64 / total as f64;
            prob *= step.min(1.0);
            if prob < f64::from(self.params.min_prob) {
                break;
            }
            draft.push(self.nodes[best].token);
            total = self.nodes[best].count;
            node = best;
        }
        (!draft.is_empty()).then_some(draft)
    }
}

#[cfg(test)]
mod tests {
    use super::{SuffixParams, SuffixTree};

    fn tree(tokens: &[usize], min_match: usize, min_prob: f32) -> SuffixTree {
        let mut tree = SuffixTree::new(SuffixParams {
            min_match,
            min_prob,
        });
        tokens.iter().for_each(|&token| tree.push(token));
        tree
    }

    #[test]
    fn proposes_frequent_continuation_with_adaptive_length() {
        // [1,2,3] seen twice followed by [4,5,6,7]: full chain, bounded by
        // the match depth (3) and then by `max_draft`.
        let seq = [1, 2, 3, 4, 5, 6, 7, 9, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3];
        assert_eq!(tree(&seq, 3, 0.1).propose(8), Some(vec![4, 5, 6]));
        assert_eq!(tree(&seq, 3, 0.1).propose(2), Some(vec![4, 5]));
        assert_eq!(tree(&seq, 4, 0.1).propose(8), None, "match of 3");
        assert_eq!(tree(&seq, 3, 0.1).propose(0), None);
        assert_eq!(tree(&[1, 2], 1, 0.1).propose(4), None, "never followed");

        // [5,6] followed by 7 twice then by 0 once: the most frequent wins.
        let freq = [5, 6, 7, 1, 5, 6, 7, 2, 5, 6, 0, 3, 5, 6];
        assert_eq!(tree(&freq, 2, 0.1).propose(1), Some(vec![7]));
        // Guard by proof: 2/3 < 1, nothing.
        assert_eq!(tree(&freq, 2, 1.0).propose(1), None);

        // Divergence after agreement: the guard cuts at the first disagreement.
        let fork = [5, 1, 2, 3, 4, 8, 0, 6, 1, 2, 3, 4, 9, 0, 7, 1, 2, 3];
        assert_eq!(tree(&fork, 3, 1.0).propose(8), Some(vec![4]));
        assert_eq!(tree(&fork, 3, 0.1).propose(8), Some(vec![4, 9, 0]));

        // Frequency tie: the most recent continuation.
        let tie = [7, 8, 1, 0, 7, 8, 2, 0, 7, 8];
        assert_eq!(tree(&tie, 2, 0.1).propose(1), Some(vec![2]));
    }

    #[test]
    fn incremental_push_equals_batch_and_respects_depth() {
        let seq: Vec<usize> = (0..200).map(|i| (i * 7 + i / 13) % 11).collect();
        let whole = tree(&seq, 2, 0.1);
        let mut split = tree(&seq[..37], 2, 0.1);
        seq[37..].iter().for_each(|&token| split.push(token));
        assert_eq!(whole.nodes.len(), split.nodes.len());
        assert_eq!(whole.propose(8), split.propose(8));
        assert!(whole.active.len() <= super::MAX_DEPTH);
        assert!(whole.nodes.len() <= 1 + seq.len() * super::MAX_DEPTH);
        // Each depth-1 node counts the occurrences of its token.
        let ones = seq.iter().filter(|&&token| token == 1).count();
        let node = whole.children[&(super::ROOT, 1)];
        assert_eq!(whole.nodes[node].count, ones);
    }
}
