//! Block prefix cache of `serve`.

use saragossa::runtime_flags::{
    serve_prefix_block_tokens, serve_prefix_blocks_per_session, serve_prefix_cache_blocks,
    serve_prefix_cache_bytes,
};
use saragossa::{CausalDecoderPromptMetalSnapshot, CausalDecoderPromptState};
use sha2::{Digest, Sha256};

/// Chained block hash.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct BlockHash([u8; 32]);

/// Identity already computed over the content and parameters, absolute span.
pub(super) struct BlockMedia {
    pub start: usize,
    pub end: usize,
    pub hash: [u8; 32],
}

impl BlockHash {
    #[cfg(any(test, gpu_metal))]
    pub(super) fn bytes(self) -> [u8; 32] {
        self.0
    }

    /// Returns the root of the chain.
    #[must_use]
    pub(super) fn root() -> Self {
        Self([0; 32])
    }

    /// Returns the isolated root for a session.
    #[must_use]
    pub(super) fn for_session(session_key: Option<&str>) -> Self {
        let Some(key) = session_key.filter(|key| !key.is_empty()) else {
            return Self::root();
        };
        let mut hasher = Sha256::new();
        hasher.update(key.as_bytes());
        let digest = hasher.finalize();
        let mut hash = [0_u8; 32];
        hash.copy_from_slice(&digest);
        Self(hash)
    }

    /// Computes the chained hash of the next block.
    #[must_use]
    pub(super) fn chain(self, tokens: &[usize], media: &[(usize, [u8; 32])]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(self.0);
        for token in tokens {
            hasher.update((*token as u64).to_le_bytes());
        }
        if !media.is_empty() {
            hasher.update(b"saragossa-media-block-v1\0");
            hasher.update((tokens.len() as u64).to_le_bytes());
            hasher.update((media.len() as u64).to_le_bytes());
            for (offset, hash) in media {
                hasher.update((*offset as u64).to_le_bytes());
                hasher.update(hash);
            }
        }
        let digest = hasher.finalize();
        let mut hash = [0_u8; 32];
        hash.copy_from_slice(&digest);
        Self(hash)
    }
}

/// Prefix found in the block cache.
#[derive(Clone, Debug)]
pub(super) struct PrefixBlockHit {
    /// Number of reusable tokens.
    pub(super) tokens: usize,
    /// Exact snapshot at the boundary of the last block.
    pub(super) state: CausalDecoderPromptState,
    /// Metal snapshot tied to this boundary.
    pub(super) metal: CausalDecoderPromptMetalSnapshot,
}

#[derive(Clone, Debug)]
struct PrefixBlockEntry {
    session: BlockHash,
    hash: BlockHash,
    tokens: usize,
    state: CausalDecoderPromptState,
    metal: CausalDecoderPromptMetalSnapshot,
    bytes: usize,
}

/// LRU cache of snapshots at block boundaries.
///
/// The memorized boundaries are sparse (one per served prompt): the
/// search follows the hash chain down to the deepest boundary present,
/// without requiring the intermediate blocks.
#[derive(Clone, Debug)]
pub(super) struct BlockAwarePrefixCache {
    block_tokens: usize,
    capacity: usize,
    blocks_per_session: usize,
    max_bytes: usize,
    entries: Vec<PrefixBlockEntry>,
}

impl BlockAwarePrefixCache {
    /// Builds the cache from the runtime flags.
    pub(super) fn from_runtime_flags() -> saragossa::Result<Self> {
        let max_bytes = serve_prefix_cache_bytes()?;
        let mut cache = Self::with_blocks_per_session(
            serve_prefix_block_tokens(),
            serve_prefix_cache_blocks(),
            serve_prefix_blocks_per_session(),
        );
        cache.max_bytes = max_bytes;
        Ok(cache)
    }

    /// Builds a fixed-capacity cache.
    #[must_use]
    #[cfg(test)]
    pub(super) fn new(block_tokens: usize, capacity: usize) -> Self {
        Self::with_blocks_per_session(block_tokens, capacity, capacity)
    }

    /// Builds a cache with a per-session block cap.
    #[must_use]
    pub(super) fn with_blocks_per_session(
        block_tokens: usize,
        capacity: usize,
        blocks_per_session: usize,
    ) -> Self {
        Self {
            block_tokens: block_tokens.max(1),
            capacity,
            blocks_per_session,
            max_bytes: usize::MAX,
            entries: Vec::new(),
        }
    }

    /// Returns the effective block size.
    #[must_use]
    pub(super) fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// Looks up the deepest memorized boundary of the prefix.
    pub(super) fn match_prefix(
        &mut self,
        root: BlockHash,
        tokens: &[usize],
    ) -> Option<PrefixBlockHit> {
        self.match_prefix_with_media(root, tokens, &[])
    }

    pub(super) fn match_prefix_with_media(
        &mut self,
        root: BlockHash,
        tokens: &[usize],
        media: &[BlockMedia],
    ) -> Option<PrefixBlockHit> {
        if self.capacity == 0 {
            return None;
        }
        let mut end = 0;
        for item in media {
            if item.start < end || item.end <= item.start || item.end > tokens.len() {
                return None;
            }
            end = item.end;
        }
        let mut previous = root;
        let mut best = None;
        for (index, block) in tokens.chunks_exact(self.block_tokens).enumerate() {
            let start = index * self.block_tokens;
            let identities: Vec<_> = media
                .iter()
                .filter(|m| start <= m.start && m.start < start + block.len())
                .map(|m| (m.start - start, m.hash))
                .collect();
            let hash = previous.chain(block, &identities);
            previous = hash;
            let expected_tokens = (index + 1).saturating_mul(self.block_tokens);
            if media
                .iter()
                .any(|m| m.start < expected_tokens && expected_tokens < m.end)
            {
                continue;
            }
            if let Some(entry_index) = self.entries.iter().position(|entry| {
                entry.session == root && entry.hash == hash && entry.tokens == expected_tokens
            }) {
                best = Some(entry_index);
            }
        }
        let entry = self.entries.remove(best?);
        let hit = PrefixBlockHit {
            tokens: entry.tokens,
            state: entry.state.clone(),
            metal: entry.metal.clone(),
        };
        self.entries.insert(0, entry);
        Some(hit)
    }

    /// Inserts or refreshes a block-boundary snapshot.
    pub(super) fn insert(
        &mut self,
        session: BlockHash,
        hash: BlockHash,
        tokens: usize,
        state: CausalDecoderPromptState,
        metal: CausalDecoderPromptMetalSnapshot,
    ) -> usize {
        if self.capacity == 0 {
            return 0;
        }
        if let Some(index) = self.entries.iter().position(|entry| {
            entry.session == session && entry.hash == hash && entry.tokens == tokens
        }) {
            self.entries.remove(index);
        }
        let bytes = state
            .estimated_cpu_bytes()
            .saturating_add(metal.estimated_bytes());
        if bytes > self.max_bytes {
            return 0;
        }
        self.entries.insert(
            0,
            PrefixBlockEntry {
                session,
                hash,
                tokens,
                state,
                metal,
                bytes,
            },
        );
        while self.session_block_count(session) > self.blocks_per_session {
            if self.evict_lru_session_block(session).is_none() {
                break;
            }
        }
        while self.entries.len() > self.capacity || self.estimated_bytes() > self.max_bytes {
            self.entries.pop();
        }
        bytes
    }

    /// Removes the `session` blocks that hold a K/V allocation of
    /// `superseded` without sharing any with `live`: an extension copied
    /// all their K/V into the live state, so keeping them would retain a
    /// second full copy of the conversation (all the blocks that
    /// shared the old buffer, not only the deepest one).
    pub(super) fn remove_superseded(
        &mut self,
        session: BlockHash,
        superseded: &std::collections::HashSet<usize>,
        live: &std::collections::HashSet<usize>,
    ) -> usize {
        let before = self.entries.len();
        self.entries.retain(|entry| {
            if entry.session != session {
                return true;
            }
            let mut allocations = std::collections::HashSet::new();
            entry.state.estimated_cpu_bytes_unseen(&mut allocations);
            allocations.is_disjoint(superseded) || !allocations.is_disjoint(live)
        });
        before - self.entries.len()
    }

    /// Evicts the least recently used block.
    pub(super) fn evict_lru_block(&mut self) -> Option<usize> {
        self.entries.pop().map(|entry| entry.bytes)
    }

    /// Returns the estimated footprint of the snapshots.
    #[must_use]
    pub(super) fn estimated_bytes(&self) -> usize {
        // The blocks of one conversation share the KV segments of their
        // prefix: each segment is counted only once.
        let mut seen = std::collections::HashSet::new();
        self.entries
            .iter()
            .map(|entry| {
                entry
                    .state
                    .estimated_cpu_bytes_unseen(&mut seen)
                    .saturating_add(entry.metal.estimated_bytes())
            })
            .sum()
    }

    fn session_block_count(&self, session: BlockHash) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.session == session)
            .count()
    }

    fn evict_lru_session_block(&mut self, session: BlockHash) -> Option<usize> {
        let index = self
            .entries
            .iter()
            .rposition(|entry| entry.session == session)?;
        Some(self.entries.remove(index).bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn test_state(position: usize) -> CausalDecoderPromptState {
        let model = test_model();
        let prompt = (0..position).map(|index| index % 3).collect::<Vec<_>>();
        model
            .prefill_prompt_state_uncached(&prompt)
            .expect("invariant: valid test prefill")
    }

    fn test_model() -> saragossa::CausalDecoder {
        saragossa::CausalDecoder::from_tensors(
            test_weights(),
            saragossa::CausalDecoderConfig::default(),
        )
        .expect("invariant: valid test model")
    }

    fn test_weights() -> HashMap<String, saragossa::Tensor> {
        let mut tensors = HashMap::new();
        tensors.insert(
            "embed_tokens.weight".to_string(),
            saragossa::Tensor::from_vec(vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
                .expect("invariant: valid embedding"),
        );
        tensors.insert(
            "layers.0.input_layernorm.weight".to_string(),
            saragossa::Tensor::from_vec(vec![2], vec![1.0, 1.0]).expect("invariant: valid norm"),
        );
        tensors.insert(
            "norm.weight".to_string(),
            saragossa::Tensor::from_vec(vec![2], vec![1.0, 1.0]).expect("invariant: valid norm"),
        );
        for prefix in [
            "layers.0.self_attn.q_proj",
            "layers.0.self_attn.k_proj",
            "layers.0.self_attn.v_proj",
            "layers.0.self_attn.o_proj",
        ] {
            tensors.insert(
                format!("{prefix}.weight"),
                identity2().expect("invariant: valid identity"),
            );
        }
        tensors.insert(
            "lm_head.weight".to_string(),
            saragossa::Tensor::from_vec(vec![3, 2], vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0])
                .expect("invariant: valid lm_head"),
        );
        tensors
    }

    fn identity2() -> saragossa::Result<saragossa::Tensor> {
        saragossa::Tensor::from_vec(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])
    }

    #[test]
    fn media_content_and_parameters_invalidate_only_from_the_image_block() {
        let root = BlockHash::root();
        let before = root.chain(&[1, 2], &[]);
        let image = before.chain(&[9, 9], &[(0, [1; 32])]);
        let other = before.chain(&[9, 9], &[(0, [2; 32])]);
        assert_eq!(image, before.chain(&[9, 9], &[(0, [1; 32])]));
        assert_ne!(image, other);
        assert_ne!(image, before.chain(&[9, 9], &[(1, [1; 32])]));
        assert_ne!(image.chain(&[3, 4], &[]), other.chain(&[3, 4], &[]));
        assert_ne!(image, before.chain(&[9, 9], &[]));
    }

    #[test]
    fn chained_hash_depends_on_previous_block() {
        let first = BlockHash::root().chain(&[1, 2], &[]);
        let left = first.chain(&[3, 4], &[]);
        let right = BlockHash::root().chain(&[3, 4], &[]);

        assert_ne!(left, right);
    }

    #[test]
    fn session_roots_are_deterministic_and_disjoint() {
        let alpha = BlockHash::for_session(Some("alpha"));
        let alpha_again = BlockHash::for_session(Some("alpha"));
        let beta = BlockHash::for_session(Some("beta"));

        assert_eq!(alpha, alpha_again);
        assert_ne!(alpha, beta);
    }

    #[test]
    fn absent_session_keeps_global_root_byte_identity() {
        let tokens = [1, 2, 3];

        assert_eq!(BlockHash::for_session(None), BlockHash::root());
        assert_eq!(
            BlockHash::for_session(None).chain(&tokens, &[]),
            BlockHash::root().chain(&tokens, &[])
        );
    }

    #[test]
    fn media_cache_hits_only_at_safe_boundaries_with_identical_content() {
        let mut cache = BlockAwarePrefixCache::new(2, 8);
        let root = BlockHash::root();
        let tokens = [0, 1, 2, 2, 2, 2];
        let before = root.chain(&tokens[..2], &[]);
        let inside = before.chain(&tokens[2..4], &[(0, [1; 32])]);
        let after = inside.chain(&tokens[4..], &[]);
        for (hash, count) in [(before, 2), (inside, 4), (after, 6)] {
            cache.insert(
                root,
                hash,
                count,
                test_state(count),
                CausalDecoderPromptMetalSnapshot::default(),
            );
        }
        let same = [BlockMedia {
            start: 2,
            end: 6,
            hash: [1; 32],
        }];
        let changed = [BlockMedia {
            start: 2,
            end: 6,
            hash: [2; 32],
        }];
        assert_eq!(
            cache
                .match_prefix_with_media(root, &tokens, &same)
                .unwrap()
                .tokens,
            6
        );
        assert_eq!(
            cache
                .match_prefix_with_media(root, &tokens, &changed)
                .unwrap()
                .tokens,
            2
        );
        // Remove the final boundary: the hit inside the image is rejected.
        cache.entries.retain(|entry| entry.tokens != 6);
        assert_eq!(
            cache
                .match_prefix_with_media(root, &tokens, &same)
                .unwrap()
                .tokens,
            2
        );
    }

    #[test]
    fn prefix_cache_matches_longest_chain() {
        let mut cache = BlockAwarePrefixCache::new(2, 8);
        let root = BlockHash::root();
        let first = root.chain(&[1, 2], &[]);
        let second = first.chain(&[3, 4], &[]);
        cache.insert(
            root,
            first,
            2,
            test_state(2),
            CausalDecoderPromptMetalSnapshot::default(),
        );
        cache.insert(
            root,
            second,
            4,
            test_state(4),
            CausalDecoderPromptMetalSnapshot::default(),
        );

        let hit = cache
            .match_prefix(root, &[1, 2, 3, 4, 5])
            .expect("invariant: prefix present");

        assert_eq!(hit.tokens, 4);
        assert_eq!(hit.state.position(), 4);
    }

    #[test]
    fn prefix_cache_removes_superseded_block() {
        let root = BlockHash::root();
        let first = root.chain(&[1, 2], &[]);
        let second = first.chain(&[3, 4], &[]);
        // Removal of superseded blocks: only those of the session that hold
        // the old K/V without sharing anything with the live state go.
        let mut other = BlockAwarePrefixCache::new(2, 8);
        let other_root = BlockHash::for_session(Some("autre"));
        let (old, live) = (test_state(2), test_state(4));
        for (session, hash, tokens, state) in [
            (root, first, 2, old.clone()),
            (other_root, other_root.chain(&[1, 2], &[]), 2, old.clone()),
            (root, second, 4, live.clone()),
        ] {
            other.insert(
                session,
                hash,
                tokens,
                state,
                CausalDecoderPromptMetalSnapshot::default(),
            );
        }
        let allocations = |state: &CausalDecoderPromptState| {
            let mut seen = std::collections::HashSet::new();
            state.estimated_cpu_bytes_unseen(&mut seen);
            seen
        };
        let (old_kv, live_kv) = (allocations(&old), allocations(&live));
        // An empty set supersedes nothing; with a real copied K/V, only the
        // session block that holds it goes.
        assert_eq!(
            other.remove_superseded(root, &std::collections::HashSet::new(), &live_kv),
            0
        );
        if !old_kv.is_empty() && old_kv.is_disjoint(&live_kv) {
            assert_eq!(other.remove_superseded(root, &old_kv, &live_kv), 1);
        }
        assert!(other.match_prefix(other_root, &[1, 2]).is_some());
        assert!(other.match_prefix(root, &[1, 2, 3, 4]).is_some());
    }

    #[test]
    fn prefix_cache_evicts_lru_block() {
        let mut cache = BlockAwarePrefixCache::new(1, 2);
        let root = BlockHash::root();
        let first = root.chain(&[1], &[]);
        let second = first.chain(&[2], &[]);
        let third = second.chain(&[3], &[]);
        cache.insert(
            root,
            first,
            1,
            test_state(1),
            CausalDecoderPromptMetalSnapshot::default(),
        );
        cache.insert(
            root,
            second,
            2,
            test_state(2),
            CausalDecoderPromptMetalSnapshot::default(),
        );
        cache.insert(
            root,
            third,
            3,
            test_state(3),
            CausalDecoderPromptMetalSnapshot::default(),
        );

        assert!(cache.match_prefix(root, &[1]).is_none());
        // Evicted block 1 no longer orphans the deeper boundaries.
        assert_eq!(
            cache.match_prefix(root, &[1, 2, 3]).map(|hit| hit.tokens),
            Some(3)
        );
    }

    #[test]
    fn default_session_cap_keeps_global_lru_eviction_order() {
        let mut cache = BlockAwarePrefixCache::new(1, 2);
        let alpha = BlockHash::for_session(Some("agent-a"));
        let beta = BlockHash::for_session(Some("agent-b"));
        let beta_first = beta.chain(&[9], &[]);
        let alpha_first = alpha.chain(&[1], &[]);
        let alpha_second = alpha_first.chain(&[2], &[]);
        cache.insert(
            beta,
            beta_first,
            1,
            test_state(1),
            CausalDecoderPromptMetalSnapshot::default(),
        );
        cache.insert(
            alpha,
            alpha_first,
            1,
            test_state(1),
            CausalDecoderPromptMetalSnapshot::default(),
        );
        cache.insert(
            alpha,
            alpha_second,
            2,
            test_state(2),
            CausalDecoderPromptMetalSnapshot::default(),
        );

        assert_eq!(
            cache
                .entries
                .iter()
                .map(|entry| entry.hash)
                .collect::<Vec<_>>(),
            vec![alpha_second, alpha_first]
        );
        assert!(cache.match_prefix(beta, &[9]).is_none());
    }

    #[test]
    fn reduced_session_cap_evicts_only_that_session_first() {
        let mut cache = BlockAwarePrefixCache::with_blocks_per_session(1, 2, 1);
        let alpha = BlockHash::for_session(Some("agent-a"));
        let beta = BlockHash::for_session(Some("agent-b"));
        let beta_first = beta.chain(&[9], &[]);
        let alpha_first = alpha.chain(&[1], &[]);
        let alpha_second = alpha_first.chain(&[2], &[]);
        cache.insert(
            beta,
            beta_first,
            1,
            test_state(1),
            CausalDecoderPromptMetalSnapshot::default(),
        );
        cache.insert(
            alpha,
            alpha_first,
            1,
            test_state(1),
            CausalDecoderPromptMetalSnapshot::default(),
        );
        cache.insert(
            alpha,
            alpha_second,
            2,
            test_state(2),
            CausalDecoderPromptMetalSnapshot::default(),
        );

        assert_eq!(
            cache
                .entries
                .iter()
                .map(|entry| entry.hash)
                .collect::<Vec<_>>(),
            vec![alpha_second, beta_first]
        );
        assert_eq!(
            cache.match_prefix(beta, &[9]).map(|hit| hit.tokens),
            Some(1)
        );
        assert_eq!(cache.session_block_count(alpha), 1);
    }

    #[test]
    fn prefix_cache_does_not_match_across_sessions() {
        let mut cache = BlockAwarePrefixCache::new(2, 8);
        let alpha = BlockHash::for_session(Some("agent-a"));
        let beta = BlockHash::for_session(Some("agent-b"));
        let first = alpha.chain(&[1, 2], &[]);
        let second = first.chain(&[3, 4], &[]);
        cache.insert(
            alpha,
            first,
            2,
            test_state(2),
            CausalDecoderPromptMetalSnapshot::default(),
        );
        cache.insert(
            alpha,
            second,
            4,
            test_state(4),
            CausalDecoderPromptMetalSnapshot::default(),
        );

        assert_ne!(first, beta.chain(&[1, 2], &[]));
        assert!(cache.match_prefix(beta, &[1, 2, 3, 4]).is_none());
        assert_eq!(
            cache
                .match_prefix(alpha, &[1, 2, 3, 4])
                .map(|hit| hit.tokens),
            Some(4)
        );
    }

    #[test]
    fn prefix_cache_matches_deepest_sparse_boundary() {
        let mut cache = BlockAwarePrefixCache::new(2, 8);
        let root = BlockHash::root();
        let second = root.chain(&[1, 2], &[]).chain(&[3, 4], &[]);
        cache.insert(
            root,
            second,
            4,
            test_state(4),
            CausalDecoderPromptMetalSnapshot::default(),
        );

        assert_eq!(
            cache
                .match_prefix(root, &[1, 2, 3, 4, 5, 6, 7])
                .map(|hit| hit.tokens),
            Some(4)
        );
        assert!(cache.match_prefix(root, &[1, 2, 3, 9]).is_none());
    }

    #[test]
    fn prefix_cache_respects_byte_cap() {
        let mut cache = BlockAwarePrefixCache::new(1, 8);
        let one = test_state(1).estimated_cpu_bytes();
        cache.max_bytes = one * 2;
        let root = BlockHash::root();
        let mut hash = root;
        for tokens in 1..=4 {
            hash = hash.chain(&[tokens], &[]);
            cache.insert(
                root,
                hash,
                tokens,
                test_state(tokens),
                CausalDecoderPromptMetalSnapshot::default(),
            );
            assert!(cache.estimated_bytes() <= cache.max_bytes);
        }
        assert!(!cache.entries.is_empty());
    }
}
