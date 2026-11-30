//! Poids partagés entre les moteurs de `serve --engines N`.
//!
//! Chaque moteur garde son `ServeState` (KV, scratch, caches de préfixe) mais
//! obtient ses modèles par ce registre : le premier chargement d'un chemin est
//! servi aux autres moteurs par le même `Arc`. Le registre ne retient qu'un
//! `Weak` : les poids tombent quand plus aucun moteur ne les tient (idle
//! unload, LRU, SIGHUP, panique restent des décisions par moteur).

use std::any::Any;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, ThreadId};
use std::time::Duration;

use super::error::{ServeError, ServeResult};

type Slot = Weak<dyn Any + Send + Sync>;
/// (famille, chemin, alias).
type SlotKey = (&'static str, PathBuf, String);

/// Registre clonable (un `Arc` interne) : un par process serve.
#[derive(Clone)]
pub(super) struct SharedWeights {
    slots: Arc<Mutex<HashMap<SlotKey, Slot>>>,
    /// Évictions demandées au moteur principal par une voie audio refusée.
    pub(super) evictions: Arc<Evictions>,
    /// Garde unique du process : moteurs, décodeurs et voies audio voient les
    /// mêmes réservations (K/V d'un prefill compris).
    pub(super) memory_guard: saragossa::MemoryGuard,
}

impl Default for SharedWeights {
    fn default() -> Self {
        Self::with_guard(saragossa::MemoryGuard::serve())
    }
}

/// Attente maximale d'une voie audio refusée par la garde mémoire : le moteur
/// principal inactif sert la demande en moins de 250 ms (`next_job`).
const EVICTION_WAIT: Duration = Duration::from_secs(2);

/// Demandes d'éviction d'un LLM inactif, émises par une voie audio dont la
/// garde mémoire refuse les poids. Seul le moteur principal, propriétaire de
/// ses LLM, les sert, entre deux jobs : aucun autre thread ne touche son état.
#[derive(Default)]
pub(super) struct Evictions {
    /// (thread serveur, demandes émises, demandes servies).
    state: Mutex<(Option<ThreadId>, u64, u64)>,
    served: Condvar,
}

impl Evictions {
    fn lock(&self) -> std::sync::MutexGuard<'_, (Option<ThreadId>, u64, u64)> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Le thread appelant (moteur principal, voies ouvertes) sert les demandes.
    pub(super) fn serve_from_current_thread(&self) {
        self.lock().0 = Some(thread::current().id());
    }

    /// Demande une éviction et attend qu'elle soit servie, au plus `timeout`.
    /// `false` sans serveur, depuis le serveur lui-même ou au timeout.
    pub(super) fn request_and_wait(&self, timeout: Duration) -> bool {
        let mut state = self.lock();
        if state
            .0
            .is_none_or(|server| server == thread::current().id())
        {
            return false;
        }
        state.1 += 1;
        let ticket = state.1;
        let (state, _) = self
            .served
            .wait_timeout_while(state, timeout, |state| state.2 < ticket)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.2 >= ticket
    }

    /// Côté serveur : dernière demande en attente, à acquitter après éviction.
    pub(super) fn pending(&self) -> Option<u64> {
        let state = self.lock();
        (state.2 < state.1).then_some(state.1)
    }

    /// Côté serveur : les demandes jusqu'à `upto` sont servies.
    pub(super) fn acknowledge(&self, upto: u64) {
        let mut state = self.lock();
        state.2 = state.2.max(upto);
        drop(state);
        self.served.notify_all();
    }
}

impl SharedWeights {
    pub(super) fn with_guard(memory_guard: saragossa::MemoryGuard) -> Self {
        Self {
            slots: Arc::default(),
            evictions: Arc::default(),
            memory_guard,
        }
    }

    /// Renvoie les poids `kind` de `path`, chargés par `load` s'ils ne sont plus
    /// tenus par aucun moteur. `load` s'exécute sous le verrou du registre :
    /// l'admission mémoire qu'il fait avant de charger ne peut pas croiser
    /// celle d'un autre moteur.
    ///
    /// La clé est le chemin tel que donné : preset et profil de kernels se
    /// déduisent du chemin, deux chemins vers un même dossier restent
    /// distincts.
    ///
    /// ponytail: verrou global tenu pendant le chargement (un moteur qui veut
    /// un autre modèle attend) ; verrou par clé si les chargements concurrents
    /// de modèles différents comptent.
    ///
    /// # Errors
    ///
    /// Renvoie l'erreur de `load`.
    pub(super) fn get_or_load<T: Send + Sync + 'static>(
        &self,
        kind: &'static str,
        path: &Path,
        load: impl FnOnce() -> ServeResult<T>,
    ) -> ServeResult<Arc<T>> {
        // Poids audio (STT, TTS, diarisation) admis avant chargement :
        // un refus rend un 503 explicite au lieu de faire swapper le serveur.
        let admit = || {
            self.memory_guard
                .check_allocation(saragossa::memory_guard::estimate_safetensor_tree_bytes(
                    path,
                ))
                .map_err(|error| ServeError::memory(error.to_string()))
        };
        self.get_or_load_admitted(kind, path, admit, load)
    }

    /// Admission puis chargement ; refusée, une voie audio demande l'éviction
    /// d'un LLM inactif au moteur principal et retente une fois, hors du
    /// verrou du registre. Le moteur principal ne sert la demande qu'entre
    /// deux jobs : occupé par une génération, il la laisse expirer et la voie
    /// rend son refus (503) après [`EVICTION_WAIT`], 2 s. ponytail: un LLM tenu par un autre moteur
    /// (`--engines N`) n'est pas libéré par cette seule éviction.
    fn get_or_load_admitted<T: Send + Sync + 'static>(
        &self,
        kind: &'static str,
        path: &Path,
        mut admit: impl FnMut() -> ServeResult<()>,
        load: impl FnOnce() -> ServeResult<T>,
    ) -> ServeResult<Arc<T>> {
        let mut load = Some(load);
        for retry in [false, true] {
            let result = self.get_or_load_alias(kind, path, "", || {
                admit()?;
                match load.take() {
                    Some(load) => load(),
                    None => Err(ServeError::memory("chargement des poids déjà tenté")),
                }
            });
            match result {
                Err(ServeError::Memory(_))
                    if !retry
                        && load.is_some()
                        && self.evictions.request_and_wait(EVICTION_WAIT) => {}
                other => return other,
            }
        }
        Err(ServeError::memory("poids refusés par la garde mémoire"))
    }

    /// Comme [`Self::get_or_load`], une instance par `alias` : deux modèles
    /// servis sous deux noms gardent chacun leur décodeur et ses caches
    /// internes, comme avant le partage ; seuls les moteurs se la partagent.
    ///
    /// # Errors
    ///
    /// Renvoie l'erreur de `load`.
    pub(super) fn get_or_load_alias<T: Send + Sync + 'static>(
        &self,
        kind: &'static str,
        path: &Path,
        alias: &str,
        load: impl FnOnce() -> ServeResult<T>,
    ) -> ServeResult<Arc<T>> {
        // Une panique pendant `load` n'a rien inséré : la table reste cohérente.
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = (kind, path.to_path_buf(), alias.to_string());
        if let Some(shared) = slots.get(&key).and_then(Weak::upgrade) {
            if let Ok(shared) = shared.downcast::<T>() {
                return Ok(shared);
            }
        }
        let loaded = Arc::new(load()?);
        let erased: Arc<dyn Any + Send + Sync> = loaded.clone();
        slots.insert(key, Arc::downgrade(&erased));
        // Les entrées mortes d'autres chemins ne coûtent qu'une clé ; on les
        // retire au passage pour borner la table aux modèles vivants.
        slots.retain(|_, slot| slot.strong_count() > 0);
        Ok(loaded)
    }
}

/// Ce que les moteurs d'un process ont en commun : poids et garde mémoire
/// (une seule réservation pour tous les moteurs, dans `weights`), sessions STT.
#[derive(Clone, Default)]
pub(super) struct EngineShared {
    pub(super) weights: SharedWeights,
    #[cfg(feature = "stt")]
    pub(super) stt_sessions: Arc<Mutex<super::stt::SttSessions>>,
    pub(super) stt_order: Arc<SttOrder>,
    /// Jobs en cours dans les voies audio : la purge d'inactivité du moteur
    /// principal attend qu'il retombe à zéro.
    pub(super) lanes_busy: Arc<AtomicUsize>,
    /// Réponses `/v1/responses` stockées, lisibles par tous les moteurs.
    pub(super) responses: Arc<super::responses::store::ResponseStore>,
}

/// Job en cours d'une voie audio, compté dans [`EngineShared::lanes_busy`]
/// jusqu'au drop (panique comprise).
pub(super) struct LaneBusy(Arc<AtomicUsize>);

impl LaneBusy {
    pub(super) fn enter(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for LaneBusy {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Ordre FIFO des morceaux STT streamés entre moteurs : un ticket est émis
/// sous le verrou de la file commune (ordre d'arrivée), le morceau attend son
/// tour avant de toucher aux sessions. À un seul moteur, aucun ticket.
#[derive(Default)]
pub(super) struct SttOrder {
    /// (prochain ticket émis, ticket servi, tickets finis en avance).
    state: Mutex<(u64, u64, BTreeSet<u64>)>,
    turn: Condvar,
}

/// Place d'un morceau STT dans [`SttOrder`] ; son drop passe la main, même
/// si le job échoue avant d'atteindre les sessions.
pub(super) struct SttTicket {
    order: Arc<SttOrder>,
    id: u64,
}

impl SttOrder {
    pub(super) fn issue(self: &Arc<Self>) -> SttTicket {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = state.0;
        state.0 += 1;
        SttTicket {
            order: Arc::clone(self),
            id,
        }
    }
}

impl SttTicket {
    /// Attend que tous les morceaux arrivés avant celui-ci soient finis.
    pub(super) fn wait_turn(&self) {
        let mut state = self
            .order
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while state.1 != self.id {
            state = self
                .order
                .turn
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

impl Drop for SttTicket {
    fn drop(&mut self) {
        let mut state = self
            .order
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.2.insert(self.id);
        loop {
            let serving = state.1;
            if !state.2.remove(&serving) {
                break;
            }
            state.1 += 1;
        }
        drop(state);
        self.order.turn.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_once_while_held_and_reloads_after_release() -> ServeResult<()> {
        let shared = SharedWeights::default();
        let path = Path::new("/modele");
        let mut loads = 0;
        let first = shared.get_or_load("llm", path, || {
            loads += 1;
            Ok(7_u32)
        })?;
        let second = shared.get_or_load("llm", path, || {
            loads += 1;
            Ok(8_u32)
        })?;
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(loads, 1);
        // Autre famille sur le même chemin : chargement distinct.
        let other = shared.get_or_load("tts", path, || Ok(9_u32))?;
        assert_eq!(*other, 9);
        // Deux alias d'un même dossier : deux instances.
        let alias = shared.get_or_load_alias("llm", path, "b", || Ok(11_u32))?;
        assert_eq!(*alias, 11);
        drop((first, second));
        let reloaded = shared.get_or_load("llm", path, || {
            loads += 1;
            Ok(10_u32)
        })?;
        assert_eq!((*reloaded, loads), (10, 2));
        Ok(())
    }

    #[test]
    fn load_error_leaves_no_entry() {
        let shared = SharedWeights::default();
        let path = Path::new("/absent");
        let failed = shared.get_or_load::<u32>("stt", path, || {
            Err(super::super::error::ServeError::args("absent"))
        });
        assert!(failed.is_err());
        assert_eq!(
            shared
                .get_or_load("stt", path, || Ok(3_u32))
                .ok()
                .as_deref(),
            Some(&3)
        );
    }

    #[test]
    fn panic_while_loading_keeps_the_registry_usable() {
        let shared = SharedWeights::default();
        let path = Path::new("/panique");
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = shared.get_or_load::<u32>("llm", path, || panic!("chargement"));
        }));
        assert!(caught.is_err());
        let reloaded = shared.get_or_load("llm", path, || Ok(5_u32));
        assert_eq!(reloaded.ok().as_deref(), Some(&5));
    }

    /// Une voie refusée par la garde attend que le moteur principal évince un
    /// LLM inactif, puis charge ; sans serveur, le refus reste immédiat.
    #[test]
    fn refused_lane_load_retries_after_main_engine_eviction() {
        let shared = SharedWeights::default();
        let refused = || Err(ServeError::memory("garde"));
        let alone = shared.get_or_load_admitted("tts", Path::new("/t"), refused, || Ok(1_u32));
        assert!(matches!(alone, Err(ServeError::Memory(_))));

        let evicted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let server = {
            let (shared, evicted) = (shared.clone(), Arc::clone(&evicted));
            std::thread::spawn(move || {
                shared.evictions.serve_from_current_thread();
                ready_tx.send(()).expect("invariant: test vivant");
                // Le serveur lui-même n'attend jamais sa propre éviction.
                assert!(!shared.evictions.request_and_wait(Duration::from_millis(1)));
                loop {
                    if let Some(upto) = shared.evictions.pending() {
                        evicted.store(true, std::sync::atomic::Ordering::Release);
                        shared.evictions.acknowledge(upto);
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            })
        };
        ready_rx.recv().expect("invariant: serveur prêt");
        let admit = || {
            if evicted.load(std::sync::atomic::Ordering::Acquire) {
                Ok(())
            } else {
                Err(ServeError::memory("garde"))
            }
        };
        let mut loads = 0;
        let loaded = shared.get_or_load_admitted("tts", Path::new("/t"), admit, || {
            loads += 1;
            Ok(7_u32)
        });
        assert_eq!((loaded.ok().as_deref(), loads), (Some(&7), 1));
        server.join().expect("invariant: serveur fini");
    }

    /// Une réservation tenue sur la garde partagée (K/V d'un prefill) refuse
    /// l'admission d'une voie audio ; relâchée, la même admission passe.
    #[test]
    fn lane_admission_sees_reservations_of_the_shared_guard() -> ServeResult<()> {
        let limits = saragossa::memory_guard::MemoryLimits {
            static_cap: Some(100),
            host_memory: None,
            headroom_bytes: 0,
            metal_cap: None,
        };
        let guard = saragossa::MemoryGuard::from_limits(true, limits, Arc::new(|| Some(0)));
        let shared = SharedWeights::with_guard(guard.clone());
        let dir = tempfile::tempdir().map_err(|error| ServeError::args(error.to_string()))?;
        std::fs::write(dir.path().join("w.safetensors"), [0_u8; 20])
            .map_err(|error| ServeError::args(error.to_string()))?;

        let prefill = guard
            .reserve_allocation(90)
            .map_err(|error| ServeError::memory(error.to_string()))?;
        let refused = shared.get_or_load("tts", dir.path(), || Ok(1_u32));
        assert!(matches!(refused, Err(ServeError::Memory(_))));
        drop(prefill);
        let admitted = shared.get_or_load("tts", dir.path(), || Ok(2_u32))?;
        assert_eq!(*admitted, 2);
        Ok(())
    }

    /// Moteur principal occupé (il ne sert pas les évictions pendant un
    /// job) : la voie refusée rend son 503 après `EVICTION_WAIT`, sans
    /// charger.
    #[test]
    fn refused_lane_load_gives_up_after_eviction_wait_when_main_is_busy() {
        let shared = SharedWeights::default();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let busy = {
            let shared = shared.clone();
            std::thread::spawn(move || {
                shared.evictions.serve_from_current_thread();
                ready_tx.send(()).expect("invariant: test vivant");
                // Génération en cours : aucune demande servie jusqu'à la fin.
                let _ = done_rx.recv();
            })
        };
        ready_rx.recv().expect("invariant: moteur prêt");
        let started = std::time::Instant::now();
        let refused = || Err(ServeError::memory("garde"));
        let loaded = shared.get_or_load_admitted("tts", Path::new("/t"), refused, || Ok(1_u32));
        assert!(matches!(loaded, Err(ServeError::Memory(_))));
        assert!(started.elapsed() >= EVICTION_WAIT);
        assert!(shared.evictions.pending().is_some(), "demande non servie");
        drop(done_tx);
        busy.join().expect("invariant: moteur fini");
    }

    #[test]
    fn stt_tickets_take_turns_in_issue_order() {
        let order = Arc::new(SttOrder::default());
        let (first, second, third) = (order.issue(), order.issue(), order.issue());
        let log = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for ticket in [third, second] {
                let log = &log;
                scope.spawn(move || {
                    ticket.wait_turn();
                    log.lock().expect("invariant: journal sain").push(ticket.id);
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(log.lock().expect("invariant: journal sain").is_empty());
            // Fini sans avoir servi (job en erreur) : la main passe quand même.
            drop(first);
        });
        assert_eq!(*log.lock().expect("invariant: journal sain"), [1, 2]);
    }
}
