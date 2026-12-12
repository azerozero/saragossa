//! N-gram speculation without a drafter: when the last three tokens already
//! appeared in the prompt or the output, the most recent observed continuation
//! is proposed in place of the MTP head drafts. Lossless: the trunk verifies
//! each token. Pays off on outputs that copy text (code editing, quotes),
//! useless on free text, hence the acceptance gate.
//! Active by default on long prompts only (`runtime_flags::mtp_lookup_draft_tokens`).
//! `runtime_flags::suffix_draft` replaces the n-gram index with the suffix
//! tree (`decoder::suffix`); rest and synchronization stay shared.

use std::collections::HashMap;

use super::suffix::{SuffixParams, SuffixTree};

const N: usize = 3;
/// Minimum match length (common suffix): 3-grams alone
/// hit too often on free text (T1 and T2 lost 5 to 20 %).
const MIN_MATCH: usize = 6;

pub(super) struct NgramLookup {
    tokens: Vec<usize>,
    /// n-gram -> index of the token that followed its last occurrence.
    next_after: HashMap<[usize; N], usize>,
    /// Suffix source used in place of `next_after` when requested.
    suffix: Option<SuffixTree>,
    /// Next n-gram end index to index (the current end is indexed
    /// when proposing, after the lookup).
    indexed_end: usize,
    consumed_generated: usize,
    cooldown: usize,
    /// Rest to apply at the next failure, doubled on each failure, reset to 8 on success.
    next_cooldown: usize,
    /// Verifications, proposed and accepted drafts (`SARAGOSSA_RUST_LOOKUP_STATS=1`).
    stats: [usize; 3],
}

impl NgramLookup {
    pub(super) fn new(prompt: &[usize]) -> Self {
        Self::with_source(prompt, crate::runtime_flags::suffix_draft())
    }

    pub(super) fn with_source(prompt: &[usize], suffix: Option<SuffixParams>) -> Self {
        let mut lookup = Self {
            tokens: Vec::with_capacity(prompt.len() + 256),
            next_after: HashMap::new(),
            suffix: suffix.map(SuffixTree::new),
            indexed_end: N - 1,
            consumed_generated: 0,
            cooldown: 0,
            next_cooldown: 8,
            stats: [0; 3],
        };
        lookup.push(prompt);
        lookup
    }

    /// Adds the generated tokens not yet seen (`generated` is the full output).
    pub(super) fn sync(&mut self, generated: &[usize]) {
        self.sync_from(0, generated);
    }

    /// [`Self::sync`] for an output of which only the end `tail` (from
    /// `offset`) is passed: tokens before `offset` are already indexed.
    pub(super) fn sync_from(&mut self, offset: usize, tail: &[usize]) {
        let start = self
            .consumed_generated
            .saturating_sub(offset)
            .min(tail.len());
        self.consumed_generated = offset + tail.len();
        self.push(&tail[start..]);
    }

    fn push(&mut self, tokens: &[usize]) {
        self.tokens.extend_from_slice(tokens);
        if let Some(tree) = self.suffix.as_mut() {
            tokens.iter().for_each(|&token| tree.push(token));
            return;
        }
        // Indexes all n-gram ends except the last one, which is looked up first.
        while self.indexed_end + 1 < self.tokens.len() {
            self.index_ending_at(self.indexed_end);
            self.indexed_end += 1;
        }
    }

    fn index_ending_at(&mut self, end: usize) {
        if end + 1 >= N {
            let key = key_at(&self.tokens, end);
            self.next_after.insert(key, end + 1);
        }
    }

    /// Continuation observed after the last earlier occurrence of the suffix,
    /// at most `max_draft` tokens; `None` without an occurrence or during a rest period.
    pub(super) fn propose(&mut self, max_draft: usize) -> Option<Vec<usize>> {
        if let Some(tree) = self.suffix.as_ref() {
            if max_draft == 0 {
                return None;
            }
            if self.cooldown > 0 {
                self.cooldown -= 1;
                return None;
            }
            return tree.propose(max_draft);
        }
        let len = self.tokens.len();
        if max_draft == 0 || len < N {
            return None;
        }
        let end = len - 1;
        let key = key_at(&self.tokens, end);
        let found = self.next_after.get(&key).copied();
        if self.indexed_end == end {
            self.next_after.insert(key, len);
            self.indexed_end += 1;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let start = found?;
        if self.match_len(start, end) < MIN_MATCH {
            return None;
        }
        let stop = start.saturating_add(max_draft).min(len);
        (start < stop).then(|| self.tokens[start..stop].to_vec())
    }

    /// Length of the common suffix between the occurrence ending at `start - 1` and
    /// the one ending at `end`.
    fn match_len(&self, start: usize, end: usize) -> usize {
        let mut len = 0;
        while len < start && self.tokens[start - 1 - len] == self.tokens[end - len] {
            len += 1;
        }
        len
    }

    /// Verification feedback: an attempt accepted below 75 % puts the
    /// lookup to rest, for longer after each failure (8, 16, ... 64
    /// steps). A wide verification only pays when almost fully accepted.
    pub(super) fn observe(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        self.stats[0] += 1;
        self.stats[1] += proposed;
        self.stats[2] += accepted;
        if accepted * 4 < proposed * 3 {
            self.cooldown = self.next_cooldown;
            self.next_cooldown = (self.next_cooldown * 2).min(64);
        } else {
            self.next_cooldown = 8;
        }
    }
}

/// Summary on stderr at the end of generation, opt-in diagnostic for benches.
impl Drop for NgramLookup {
    fn drop(&mut self) {
        if crate::runtime_flags::env_flag("SARAGOSSA_RUST_LOOKUP_STATS", false) {
            let [verifies, proposed, accepted] = self.stats;
            let source = if self.suffix.is_some() {
                "suffix"
            } else {
                "ngram"
            };
            eprintln!(
                "lookup_stats source={source} verifies={verifies} proposed={proposed} accepted={accepted}"
            );
        }
    }
}

fn key_at(tokens: &[usize], end: usize) -> [usize; N] {
    let mut key = [0; N];
    key.copy_from_slice(&tokens[end + 1 - N..=end]);
    key
}

#[cfg(test)]
mod tests {
    use super::NgramLookup;

    #[test]
    fn proposes_long_matches_and_rests_longer_after_each_miss() {
        // Suffix [1..=6] already seen (6 tokens), continuation [9, 1, 2].
        let mut lookup = NgramLookup::new(&[1, 2, 3, 4, 5, 6, 9, 1, 2, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(lookup.propose(4), Some(vec![9, 1, 2, 0]));
        lookup.sync(&[9, 7]);
        assert_eq!(lookup.propose(4), None, "[2,9,7] never seen");
        // [4,5,6] seen, but only a 3-token match: rejected.
        let mut short = NgramLookup::new(&[4, 5, 6, 8, 0, 4, 5, 6]);
        assert_eq!(short.propose(4), None);
        assert_eq!(NgramLookup::new(&[1, 2]).propose(4), None);
        assert_eq!(lookup.propose(0), None);

        let (mut whole, mut split) = (
            NgramLookup::new(&[1, 2, 3, 4, 5, 6, 7]),
            NgramLookup::new(&[1, 2, 3, 4, 5, 6, 7]),
        );
        whole.sync(&[1, 2, 3, 4, 5, 6]);
        split.sync(&[1, 2]);
        split.sync_from(1, &[2, 3, 4]);
        split.sync_from(3, &[4, 5, 6]);
        assert_eq!(whole.tokens, split.tokens, "chunked sync = full sync");
        assert_eq!(whole.propose(4), split.propose(4));

        let mut cold = NgramLookup::new(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6]);
        assert_eq!(cold.propose(4), Some(vec![7, 1, 2, 3]));
        cold.observe(4, 3);
        assert_eq!(cold.cooldown, 0, "75 % accepted: no rest");
        cold.observe(4, 2);
        assert_eq!(cold.cooldown, 8);
        cold.sync(&[7]);
        assert_eq!(
            cold.propose(4),
            None,
            "resting despite [..,6,7] already seen"
        );
        assert_eq!(cold.cooldown, 7);
        cold.observe(4, 0);
        assert_eq!(cold.cooldown, 16, "rest doubled");
        cold.observe(4, 4);
        assert_eq!(cold.next_cooldown, 8, "success: rest reset to 8");
    }

    #[test]
    fn suffix_source_syncs_and_rests_like_ngrams() {
        let params = Some(super::SuffixParams {
            min_match: 3,
            min_prob: 0.1,
        });
        let mut lookup = NgramLookup::with_source(&[1, 2, 3, 4, 5, 6, 9, 1, 2], params);
        assert_eq!(lookup.propose(4), None, "match of 2");
        lookup.sync(&[3]);
        lookup.sync_from(0, &[3, 4]);
        assert_eq!(lookup.propose(8), Some(vec![5, 6, 9, 1]));
        lookup.observe(4, 0);
        assert_eq!(lookup.propose(8), None, "resting");
    }
}
