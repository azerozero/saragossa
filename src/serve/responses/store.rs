//! Stockage en mémoire des réponses `/v1/responses` (`store`, défaut `true`).
//!
//! Borné en nombre, en octets (`--responses-store-mib`) et en âge ; jamais
//! écrit sur disque. Le verrou ne couvre que la lecture ou l'insertion d'une
//! entrée : la génération se fait hors verrou, sur des copies `Arc`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::Value;

/// Octets stockés par défaut.
pub(in crate::serve) const DEFAULT_STORE_MIB: usize = 64;
/// Réponses gardées au plus, quelle que soit leur taille.
const MAX_ENTRIES: usize = 1024;
/// Âge maximal d'une réponse : au-delà, elle n'est plus lisible ni chaînable.
const TTL: Duration = Duration::from_secs(24 * 3600);

/// Réponse stockée : l'objet `response` final et le contexte d'entrée complet
/// (historique chaîné puis entrée du tour), items identifiés.
#[derive(Clone)]
pub(in crate::serve) struct Stored {
    pub response: Arc<Value>,
    pub input_items: Arc<Vec<Value>>,
}

impl Stored {
    /// Historique à rejouer pour un tour suivant : entrées puis sorties.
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

/// Magasin partagé par les moteurs et le thread de connexion.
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
    /// `max_bytes == 0` désactive le stockage : `store` est alors ignoré.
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
        // Un panic sous verrou laisse au pire une entrée orpheline : la carte reste cohérente.
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Stocke une réponse ; une réponse plus grosse que le plafond n'est pas
    /// gardée. Évince les entrées expirées puis les moins récemment utilisées.
    /// `false` : réponse refusée (sans id ou plus grosse que le plafond).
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
        // ponytail: recherche linéaire du LRU, O(n) avec n <= 1024 ; passer
        // à une liste ordonnée si le plafond d'entrées grandit.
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

    /// Lit une réponse non expirée et la marque comme récente.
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

    /// Supprime une réponse ; `false` si elle était absente.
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
        assert!(store.get("r0").is_some(), "r0 devient le plus récent");
        assert!(store.insert(response("r2", "x"), Vec::new()));
        assert!(store.get("r1").is_none(), "r1 évincé (LRU)");
        assert!(store.get("r0").is_some() && store.get("r2").is_some());
        assert!(!store.insert(response("big", &"x".repeat(one * 2)), Vec::new()));
        assert!(store.get("big").is_none(), "plus gros que le plafond");
        assert!(store.get("r0").is_some(), "le refus n'évince rien");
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
        assert!(store.get_at("r", now + TTL).is_none(), "expirée");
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
