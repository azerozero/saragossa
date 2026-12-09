//! In-memory storage of `/v1/responses` responses (`store`, default `true`).
//!
//! Bounded by count, bytes (`--responses-store-mib`) and age; never
//! written to disk. The lock only covers reading or inserting an
//! entry: generation runs outside the lock, on `Arc` copies.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::Value;

/// Bytes stored by default.
pub(in crate::serve) const DEFAULT_STORE_MIB: usize = 64;
/// Maximum number of responses kept, whatever their size.
const MAX_ENTRIES: usize = 1024;
/// Maximum age of a response: beyond it, it can no longer be read or chained.
const TTL: Duration = Duration::from_secs(24 * 3600);

/// Stored response: the final `response` object and the full input context
/// (chained history, then the turn's input), with identified items.
#[derive(Clone)]
pub(in crate::serve) struct Stored {
    pub response: Arc<Value>,
    pub input_items: Arc<Vec<Value>>,
}

impl Stored {
    /// History to replay for a following turn: inputs, then outputs.
    pub fn history(&self) -> Vec<Value> {
        let mut items = self.input_items.as_ref().clone();
        if let Some(output) = self.response["output"].as_array() {
            items.extend(output.iter().cloned());
        }
        items
    }
}

struct Entry {
    stored: Stored,
    bytes: usize,
    created: Instant,
    used: u64,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, Entry>,
    bytes: usize,
    clock: u64,
}

/// Store shared by the engines and the connection thread.
pub(in crate::serve) struct ResponseStore {
    inner: Mutex<Inner>,
    max_bytes: usize,
}

impl Default for ResponseStore {
    fn default() -> Self {
        Self::new(DEFAULT_STORE_MIB << 20)
    }
}

impl ResponseStore {
    /// `max_bytes == 0` disables storage: `store` is then ignored.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            max_bytes,
        }
    }

    pub fn enabled(&self) -> bool {
        self.max_bytes > 0
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic under the lock leaves at worst an orphan entry: the map stays consistent.
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Stores a response; a response larger than the cap is not
    /// kept. Evicts expired entries, then the least recently used.
    /// `false`: response rejected (no id or larger than the cap).
    #[must_use]
    pub fn insert(&self, response: Value, input_items: Vec<Value>) -> bool {
        self.insert_at(response, input_items, Instant::now())
    }

    fn insert_at(&self, response: Value, input_items: Vec<Value>, now: Instant) -> bool {
        let Some(id) = response["id"].as_str().map(str::to_owned) else {
            return false;
        };
        let bytes = serde_json::to_vec(&response)
            .map_or(usize::MAX, |v| v.len())
            .saturating_add(serde_json::to_vec(&input_items).map_or(usize::MAX, |v| v.len()));
        if bytes > self.max_bytes {
            return false;
        }
        let mut inner = self.lock();
        inner.expire(now);
        if let Some(old) = inner.entries.remove(&id) {
            inner.bytes -= old.bytes;
        }
        // ponytail: linear LRU search, O(n) with n <= 1024; switch to an
        // ordered list if the entry cap grows.
        while inner.entries.len() >= MAX_ENTRIES || inner.bytes + bytes > self.max_bytes {
            let Some(oldest) = inner
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.used)
                .map(|(id, _)| id.clone())
            else {
                break;
            };
            inner.remove(&oldest);
        }
        inner.clock += 1;
        let used = inner.clock;
        inner.bytes += bytes;
        inner.entries.insert(
            id,
            Entry {
                stored: Stored {
                    response: Arc::new(response),
                    input_items: Arc::new(input_items),
                },
                bytes,
                created: now,
                used,
            },
        );
        true
    }

    /// Reads a non-expired response and marks it as recent.
    pub fn get(&self, id: &str) -> Option<Stored> {
        self.get_at(id, Instant::now())
    }

    fn get_at(&self, id: &str, now: Instant) -> Option<Stored> {
        let mut inner = self.lock();
        if inner
            .entries
            .get(id)
            .is_some_and(|entry| now.duration_since(entry.created) >= TTL)
        {
            inner.remove(id);
            return None;
        }
        inner.clock += 1;
        let clock = inner.clock;
        let entry = inner.entries.get_mut(id)?;
        entry.used = clock;
        Some(entry.stored.clone())
    }

    /// Deletes a response; `false` if it was absent.
    pub fn delete(&self, id: &str) -> bool {
        self.lock().remove(id)
    }
}

impl Inner {
    fn remove(&mut self, id: &str) -> bool {
        match self.entries.remove(id) {
            Some(entry) => {
                self.bytes -= entry.bytes;
                true
            }
            None => false,
        }
    }

    fn expire(&mut self, now: Instant) {
        let before = self.entries.len();
        self.entries
            .retain(|_, entry| now.duration_since(entry.created) < TTL);
        if self.entries.len() != before {
            self.bytes = self.entries.values().map(|entry| entry.bytes).sum();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn response(id: &str, text: &str) -> Value {
        json!({"id":id,"object":"response","output":[{"type":"message","role":"assistant",
            "content":[{"type":"output_text","text":text}]}]})
    }

    #[test]
    fn evicts_least_recently_used_under_byte_cap() {
        let one = serde_json::to_vec(&response("r0", "x")).map_or(0, |v| v.len()) + 2;
        let store = ResponseStore::new(one * 2);
        assert!(store.insert(response("r0", "x"), Vec::new()));
        assert!(store.insert(response("r1", "x"), Vec::new()));
        assert!(store.get("r0").is_some(), "r0 becomes the most recent");
        assert!(store.insert(response("r2", "x"), Vec::new()));
        assert!(store.get("r1").is_none(), "r1 evicted (LRU)");
        assert!(store.get("r0").is_some() && store.get("r2").is_some());
        assert!(!store.insert(response("big", &"x".repeat(one * 2)), Vec::new()));
        assert!(store.get("big").is_none(), "larger than the cap");
        assert!(store.get("r0").is_some(), "the rejection evicts nothing");
    }

    #[test]
    fn expires_deletes_and_replays_inputs_then_outputs() {
        let store = ResponseStore::default();
        let now = Instant::now();
        let input = vec![json!({"type":"message","role":"user","content":"a"})];
        store.insert_at(response("r", "b"), input, now);
        let history = store.get_at("r", now).map(|s| s.history());
        assert_eq!(
            history
                .as_ref()
                .map(|h| (h[0]["role"].clone(), h[1]["role"].clone())),
            Some((json!("user"), json!("assistant")))
        );
        assert!(store.get_at("r", now + TTL).is_none(), "expired");
        store.insert_at(response("r", "b"), Vec::new(), now);
        assert!(store.delete("r"));
        assert!(!store.delete("r"));
        assert_eq!(store.lock().bytes, 0);
    }

    #[test]
    fn caps_entry_count() {
        let store = ResponseStore::default();
        for index in 0..MAX_ENTRIES + 3 {
            assert!(store.insert(response(&format!("r{index}"), "x"), Vec::new()));
        }
        assert_eq!(store.lock().entries.len(), MAX_ENTRIES);
        assert!(store.get("r0").is_none());
    }
}
