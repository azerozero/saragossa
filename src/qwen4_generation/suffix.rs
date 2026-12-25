//! Per-generation suffix proposals. Only the trunk can extend the history.

use crate::decoder::suffix::{SuffixParams, SuffixTree};

// NOTE: A prefix-cache hit restores the trunk and any MTP history.
// Each request rebuilds its own tree from the original token IDs.
// Bound work before the first token even on a 256k prompt. Earlier matches
// are unavailable to the drafter but remain visible to the verifier.
const PROMPT_LIMIT: usize = 32 * 1024;

pub(crate) struct SuffixDraft {
    tree: SuffixTree,
    min_chain: usize,
}

impl SuffixDraft {
    pub(crate) fn indexed_prompt(prompt: &[usize]) -> &[usize] {
        &prompt[prompt.len().saturating_sub(PROMPT_LIMIT)..]
    }

    /// With a competing MTP head, require a long match and at least 75%
    /// cumulative support. A stricter user threshold still wins.
    pub(crate) fn new(prompt: &[usize], mut params: SuffixParams, mtp_depth: usize) -> Self {
        let min_chain = if mtp_depth == 0 {
            1
        } else {
            params.min_match = params.min_match.max(6);
            params.min_prob = params.min_prob.max(0.75);
            mtp_depth.max(3)
        };
        let mut draft = Self {
            tree: SuffixTree::new(params),
            min_chain,
        };
        draft.extend(prompt);
        draft
    }

    pub(crate) fn extend(&mut self, committed: &[usize]) {
        for &token in committed {
            self.tree.push(token);
        }
    }

    /// Index the pending AR token exactly once, even when MTP wins. A miss
    /// means one trunk step in suffix-only mode, or the usual MTP chain.
    pub(crate) fn propose(&mut self, pending: usize, limit: usize) -> Option<Vec<usize>> {
        self.tree.push(pending);
        if limit < self.min_chain {
            return None;
        }
        self.tree
            .propose(limit)
            .filter(|ids| ids.len() >= self.min_chain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_flags::DEFAULT_SUFFIX_PARAMS;

    const PROMPT: &[usize] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5];

    #[test]
    fn prompt_window_keeps_the_latest_tokens() {
        let prompt: Vec<_> = (0..PROMPT_LIMIT + 1).collect();
        for len in [0, 1, PROMPT_LIMIT] {
            assert_eq!(SuffixDraft::indexed_prompt(&prompt[..len]), &prompt[..len]);
        }
        assert_eq!(SuffixDraft::indexed_prompt(&prompt), &prompt[1..]);
    }

    #[test]
    fn hybrid_can_outdraft_mtp_but_respects_the_row_budget() {
        let select =
            |depth, limit| SuffixDraft::new(PROMPT, DEFAULT_SUFFIX_PARAMS, depth).propose(6, limit);
        assert_eq!(select(1, 7), Some(vec![7, 8, 9, 10, 11, 12]));
        assert_eq!(select(2, 3), Some(vec![7, 8, 9]));
        assert_eq!(select(1, 2), None);
        assert_eq!(select(4, 3), None);
        assert_eq!(select(0, 1), Some(vec![7]));
        assert_eq!(select(0, 0), None);
    }

    #[test]
    fn hybrid_declines_short_and_ambiguous_matches() {
        let short = &[1, 2, 3, 4, 7, 8, 9, 0, 1, 2, 3];
        let select = |prompt: &[usize], depth, pending| {
            SuffixDraft::new(prompt, DEFAULT_SUFFIX_PARAMS, depth).propose(pending, 7)
        };
        assert_eq!(select(short, 0, 4), Some(vec![7, 8, 9, 0]));
        assert_eq!(select(short, 1, 4), None);
        assert_eq!(select(short, 0, 99), None);
        let fork = [
            1, 2, 3, 4, 5, 6, 7, 8, 90, 0, 1, 2, 3, 4, 5, 6, 7, 8, 91, 99, 1, 2, 3, 4, 5,
        ];
        assert!(select(&fork, 0, 6).is_some());
        assert_eq!(select(&fork, 1, 6), None);
        let strict = SuffixParams {
            min_match: 7,
            min_prob: 1.0,
        };
        assert_eq!(SuffixDraft::new(PROMPT, strict, 1).propose(6, 7), None);
    }

    #[test]
    fn only_verified_tokens_enter_the_next_match() {
        let mut draft = SuffixDraft::new(PROMPT, DEFAULT_SUFFIX_PARAMS, 1);
        let proposal = draft.propose(6, 7).unwrap();
        draft.extend(&proposal[..2]);
        // Correction, then a short MTP cycle. The next match spans the
        // accepted suffix and the correction, with no rejected token 9.
        assert_eq!(draft.propose(90, 7), None);
        draft.extend(&[91, 92, 93, 0, 4, 5, 6, 7, 8]);
        assert_eq!(draft.propose(90, 3), Some(vec![91, 92, 93]));
    }
}
