//! LRU of checkpoints into one append-only resident sequence. A rewind
//! invalidates every descendant before any of its rows can be overwritten.

use super::PREFIX_CHUNK_ROWS;
use crate::decoder::longest_prefix_index;
use sha2::{Digest, Sha256};

struct Entry<T> {
    tokens: Box<[usize]>,
    point: T,
    bytes: usize,
}

pub(crate) struct History<T> {
    fingerprint: [u8; 32],
    entries: Vec<Entry<T>>,
    limit: usize,
    budget: usize,
}

/// Release idle scratch before sacrificing a reusable checkpoint. Scratch
/// can outlive a reset even when checkpoint caching is disabled.
pub(crate) fn evict_for_pressure<W, T>(
    workspace: &mut Option<W>,
    prefix: &mut Option<History<T>>,
    bytes: impl FnOnce(&W) -> usize,
) -> Option<usize> {
    workspace
        .take()
        .map(|w| bytes(&w))
        .or_else(|| prefix.as_mut()?.evict())
}

/// Drop the entire branch on opt-out. Only active sessions need a fingerprint.
pub(crate) fn configure_prefix_cache<T>(
    prefix: &mut Option<History<T>>,
    scope: [u8; 32],
    limit: usize,
    budget: usize,
    dflash: bool,
    hash_policy: impl FnOnce(&mut Sha256),
) {
    if limit == 0 || budget == 0 || dflash {
        *prefix = None;
        return;
    }
    let mut key = Sha256::new();
    key.update(scope);
    hash_policy(&mut key);
    let key = key.finalize().into();
    match prefix {
        Some(history) => history.configure(key, limit, budget),
        None => *prefix = Some(History::new(key, limit, budget)),
    }
}

impl<T> History<T> {
    fn new(fingerprint: [u8; 32], limit: usize, budget: usize) -> Self {
        Self {
            fingerprint,
            entries: Vec::new(),
            limit,
            budget,
        }
    }

    fn configure(&mut self, fingerprint: [u8; 32], limit: usize, budget: usize) {
        if self.fingerprint != fingerprint {
            self.entries.clear();
            self.fingerprint = fingerprint;
        }
        self.limit = limit;
        self.budget = budget;
        while self.entries.len() > limit || self.bytes() > budget {
            self.entries.pop();
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        self.entries.iter().map(|entry| entry.bytes).sum()
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn evict(&mut self) -> Option<usize> {
        self.entries.pop().map(|entry| entry.bytes)
    }

    /// The caller has sole ownership of the live KV and pooled keys.
    pub(crate) fn rewind(&mut self, prefix: &[usize]) -> Option<&T> {
        let Some(index) =
            longest_prefix_index(&self.entries, prefix, |entry| &entry.tokens, |_| true)
        else {
            self.entries.clear();
            return None;
        };
        let hit = self.entries.remove(index);
        self.entries
            .retain(|entry| entry.tokens.len() < hit.tokens.len());
        self.entries.insert(0, hit);
        Some(&self.entries[0].point)
    }

    pub(crate) fn points_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.entries.iter_mut().map(|entry| &mut entry.point)
    }

    /// Reserve before copying state. Even the newest entry must fit the cap.
    pub(crate) fn capture<E>(
        &mut self,
        tokens: &[usize],
        payload: usize,
        admit: impl Fn(usize) -> bool,
        snapshot: impl FnOnce() -> Result<T, E>,
    ) -> Result<(), E> {
        let bytes = payload
            .saturating_add(size_of::<Entry<T>>())
            .saturating_add(size_of_val(tokens));
        if self.limit == 0
            || bytes > self.budget
            || tokens.is_empty()
            || !tokens.len().is_multiple_of(PREFIX_CHUNK_ROWS)
            || !admit(bytes)
        {
            return Ok(());
        }
        while self.entries.len() >= self.limit || self.bytes() > self.budget - bytes {
            self.entries.pop();
        }
        self.entries.insert(
            0,
            Entry {
                point: snapshot()?,
                tokens: tokens.into(),
                bytes,
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const N: usize = PREFIX_CHUNK_ROWS;

    fn save(cache: &mut History<usize>, ids: &[usize]) {
        cache
            .capture(ids, 1024, |_| true, || Ok::<_, ()>(ids.len()))
            .unwrap();
    }

    #[test]
    fn pressure_releases_workspace_with_or_without_checkpoints() {
        let evict = |w: &mut _, p: &mut _| evict_for_pressure(w, p, Vec::len);
        let mut prefix = None;
        let mut workspace = Some(vec![0_u8; 64]);
        assert_eq!(evict(&mut workspace, &mut prefix), Some(64));
        assert!(workspace.is_none());
        assert_eq!(evict(&mut workspace, &mut prefix), None);

        let mut history = History::new([1; 32], 1, usize::MAX);
        save(&mut history, &vec![1; N]);
        let charge = history.bytes();
        prefix = Some(history);
        workspace = Some(vec![0; 32]);
        assert_eq!(evict(&mut workspace, &mut prefix), Some(32));
        assert_eq!(evict(&mut workspace, &mut prefix), Some(charge));
    }

    #[test]
    fn denied_capture_keeps_the_last_checkpoint() {
        let ids = vec![1; 2 * N];
        let mut cache = History::new([1; 32], 1, usize::MAX);
        save(&mut cache, &ids[..N]);
        cache.capture(&ids, 1024, |_| false, || Err(())).unwrap();
        assert_eq!(cache.rewind(&ids), Some(&N));
    }

    #[test]
    fn configure_prefix_cache_scopes_history_and_drops_it_for_anonymous_requests() {
        let ids = vec![1; N];
        let a = Sha256::digest(b"alpha").into();
        let b = Sha256::digest(b"beta").into();
        let mut prefix = None;
        let named = |prefix: &mut Option<History<usize>>, scope, policy| {
            configure_prefix_cache(prefix, scope, 2, usize::MAX, false, |key| {
                key.update([policy]);
            });
        };
        named(&mut prefix, a, 1);
        let expected: [u8; 32] = Sha256::new()
            .chain_update(a)
            .chain_update([1])
            .finalize()
            .into();
        assert_eq!(prefix.as_ref().unwrap().fingerprint, expected);
        save(prefix.as_mut().unwrap(), &ids);
        named(&mut prefix, a, 1);
        assert_eq!(prefix.as_mut().unwrap().rewind(&ids), Some(&N));
        for (scope, policy) in [(b, 1), (a, 1), (a, 2)] {
            named(&mut prefix, scope, policy);
            let history = prefix.as_mut().unwrap();
            assert_eq!(history.rewind(&ids), None);
            save(history, &ids);
        }

        configure_prefix_cache(&mut prefix, [0; 32], 0, 0, false, |_| unreachable!());
        assert!(prefix.is_none());
        named(&mut prefix, a, 2);
        assert_eq!(prefix.as_mut().unwrap().rewind(&ids), None);
    }

    #[test]
    fn exact_match_rewind_drops_overwritten_descendants() {
        let mut cache = History::new([1; 32], 8, usize::MAX);
        let mut prompt = vec![3; 4 * N];
        for i in 1..=4 {
            save(&mut cache, &prompt[..i * N]);
        }
        prompt[2 * N + 7] = 4;
        assert_eq!(cache.rewind(&prompt), Some(&(2 * N)));
        prompt[2 * N + 7] = 3;
        assert_eq!(cache.rewind(&prompt), Some(&(2 * N)));
        assert_eq!(cache.rewind(&prompt[..N]), Some(&N));
        prompt[0] = 0;
        assert_eq!(cache.rewind(&prompt), None);
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn lru_caps_admission_alignment_and_scope() {
        let ids = vec![1; 3 * N];
        let mut cache = History::new([1; 32], 2, usize::MAX);
        save(&mut cache, &ids[..N - 1]);
        assert_eq!(cache.bytes(), 0);
        save(&mut cache, &ids[..N]);
        let one = cache.bytes();
        save(&mut cache, &ids[..2 * N]);
        save(&mut cache, &ids);
        assert_eq!(
            cache.points_mut().map(|point| *point).collect::<Vec<_>>(),
            vec![3 * N, 2 * N]
        );
        assert_eq!(cache.evict(), Some(one + N * size_of::<usize>()));
        cache.configure([1; 32], 2, one);
        assert_eq!(cache.bytes(), 0);
        save(&mut cache, &ids[..N]);
        save(&mut cache, &ids);
        assert_eq!(cache.bytes(), one);
        cache.configure([2; 32], 2, one);
        assert_eq!(cache.rewind(&ids), None);
        cache
            .capture(&ids[..N], 1024, |_| false, || Err(()))
            .unwrap();
        assert_eq!(cache.bytes(), 0);
        cache.configure([2; 32], 0, usize::MAX);
        save(&mut cache, &ids[..N]);
        assert_eq!(cache.bytes(), 0);
        cache.configure([2; 32], 2, one);
        save(&mut cache, &ids[..N]);
        assert_eq!(cache.bytes(), one);
        cache.clear();
        assert_eq!(cache.rewind(&ids), None);
    }
}
