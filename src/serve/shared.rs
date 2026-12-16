//! Weights shared between the engines of `serve --engines N`.
//!
//! Each engine keeps its own `ServeState` (KV, scratch, prefix caches) but
//! gets its models from this registry: the first load of a path is handed to
//! the other engines through the same `Arc`. The registry only holds a `Weak`:
//! the weights drop when no engine holds them any more (idle unload, LRU,
//! SIGHUP and panics remain per-engine decisions).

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
    /// Evictions requested from the main engine by a refused audio lane.
    pub(super) evictions: Arc<Evictions>,
    /// Single guard for the process: engines, decoders and audio lanes see the
    /// same reservations (including a prefill's K/V).
    pub(super) memory_guard: saragossa::MemoryGuard,
}

impl Default for SharedWeights {
    fn default() -> Self {
        Self::with_guard(saragossa::MemoryGuard::serve())
    }
}

/// Maximum wait of an audio lane refused by the memory guard: the idle main
/// engine serves the request in under 250 ms (`next_job`).
const EVICTION_WAIT: Duration = Duration::from_secs(2);

/// Requests to evict an idle LLM, issued by an audio lane whose weights the
/// memory guard refuses. Only the main engine, which owns its LLMs, serves
/// them, between two jobs: no other thread touches its state.
#[derive(Default)]
pub(super) struct Evictions {
    /// (server thread, requests issued, requests served).
    state: Mutex<(Option<ThreadId>, u64, u64)>,
    served: Condvar,
}

impl Evictions {
    fn lock(&self) -> std::sync::MutexGuard<'_, (Option<ThreadId>, u64, u64)> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The calling thread (main engine, open lanes) serves the requests.
    pub(super) fn serve_from_current_thread(&self) {
        self.lock().0 = Some(thread::current().id());
    }

    /// Requests an eviction and waits for it to be served, for at most `timeout`.
    /// `false` without a server, from the server itself, or on timeout.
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

    /// Server side: latest pending request, to acknowledge after the eviction.
    pub(super) fn pending(&self) -> Option<u64> {
        let state = self.lock();
        (state.2 < state.1).then_some(state.1)
    }

    /// Server side: requests up to `upto` are served.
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

    /// Returns the `kind` weights of `path`, loaded by `load` if no engine
    /// holds them any more. `load` runs under the registry lock: the memory
    /// admission it performs before loading cannot interleave with another
    /// engine's.
    ///
    /// The key is the path as given: the preset and the kernel profile are
    /// derived from the path, so two paths to the same directory stay distinct.
    ///
    /// ponytail: global lock held during the load (an engine that wants another
    /// model waits); use a per-key lock if concurrent loads of different models
    /// matter.
    ///
    /// # Errors
    ///
    /// Returns the error of `load`.
    pub(super) fn get_or_load<T: Send + Sync + 'static>(
        &self,
        kind: &'static str,
        path: &Path,
        load: impl FnOnce() -> ServeResult<T>,
    ) -> ServeResult<Arc<T>> {
        // Audio weights (STT, TTS, diarization) are admitted before loading:
        // a refusal returns an explicit 503 instead of making the server swap.
        let admit = || {
            self.memory_guard
                .check_allocation(saragossa::memory_guard::estimate_safetensor_tree_bytes(
                    path,
                ))
                .map_err(|error| ServeError::memory(error.to_string()))
        };
        self.get_or_load_admitted(kind, path, admit, load)
    }

    /// Admission, then load; when refused, an audio lane asks the main engine
    /// to evict an idle LLM and retries once, outside the registry lock. The
    /// main engine only serves the request between two jobs: busy with a
    /// generation, it lets the request expire and the lane returns its refusal
    /// (503) after [`EVICTION_WAIT`], 2 s. ponytail: an LLM held by another
    /// engine (`--engines N`) is not freed by this eviction alone.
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
                    None => Err(ServeError::memory("weights load already attempted")),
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
        Err(ServeError::memory("weights refused by the memory guard"))
    }

    /// Like [`Self::get_or_load`], with one instance per `alias`: two models
    /// served under two names each keep their own decoder and internal caches,
    /// as before sharing; only the engines share it.
    ///
    /// # Errors
    ///
    /// Returns the error of `load`.
    pub(super) fn get_or_load_alias<T: Send + Sync + 'static>(
        &self,
        kind: &'static str,
        path: &Path,
        alias: &str,
        load: impl FnOnce() -> ServeResult<T>,
    ) -> ServeResult<Arc<T>> {
        // A panic during `load` inserted nothing: the table stays consistent.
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
        // Dead entries of other paths only cost a key; they are removed on the
        // way to bound the table to live models.
        slots.retain(|_, slot| slot.strong_count() > 0);
        Ok(loaded)
    }
}

/// What the engines of a process have in common: weights and memory guard
/// (one reservation for all engines, in `weights`), STT sessions.
#[derive(Clone, Default)]
pub(super) struct EngineShared {
    pub(super) weights: SharedWeights,
    pub(super) status: Arc<super::status::Status>,
    #[cfg(feature = "stt")]
    pub(super) stt_sessions: Arc<Mutex<super::stt::SttSessions>>,
    pub(super) stt_order: Arc<SttOrder>,
    /// Jobs running in the audio lanes: the main engine's idle purge waits for
    /// it to drop back to zero.
    pub(super) lanes_busy: Arc<AtomicUsize>,
    /// Stored `/v1/responses` responses, readable by all engines.
    pub(super) responses: Arc<super::responses::store::ResponseStore>,
}

/// Job running in an audio lane, counted in [`EngineShared::lanes_busy`]
/// until drop (panic included).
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

/// FIFO order of streamed STT chunks across engines: a ticket is issued under
/// the lock of the common queue (arrival order), and the chunk waits for its
/// turn before touching the sessions. With a single engine, there is no ticket.
#[derive(Default)]
pub(super) struct SttOrder {
    /// (next ticket to issue, ticket being served, tickets finished early).
    state: Mutex<(u64, u64, BTreeSet<u64>)>,
    turn: Condvar,
}

/// Slot of an STT chunk in [`SttOrder`]; its drop hands over, even if the job
/// fails before reaching the sessions.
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
    /// Waits until every chunk that arrived before this one has finished.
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
        let path = Path::new("/model");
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
        // Another family on the same path: separate load.
        let other = shared.get_or_load("tts", path, || Ok(9_u32))?;
        assert_eq!(*other, 9);
        // Two aliases of the same directory: two instances.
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
        let path = Path::new("/panic");
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = shared.get_or_load::<u32>("llm", path, || panic!("load"));
        }));
        assert!(caught.is_err());
        let reloaded = shared.get_or_load("llm", path, || Ok(5_u32));
        assert_eq!(reloaded.ok().as_deref(), Some(&5));
    }

    /// A lane refused by the guard waits for the main engine to evict an idle
    /// LLM, then loads; without a server, the refusal is immediate.
    #[test]
    fn refused_lane_load_retries_after_main_engine_eviction() {
        let shared = SharedWeights::default();
        let refused = || Err(ServeError::memory("guard"));
        let alone = shared.get_or_load_admitted("tts", Path::new("/t"), refused, || Ok(1_u32));
        assert!(matches!(alone, Err(ServeError::Memory(_))));

        let evicted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let server = {
            let (shared, evicted) = (shared.clone(), Arc::clone(&evicted));
            std::thread::spawn(move || {
                shared.evictions.serve_from_current_thread();
                ready_tx.send(()).expect("invariant: test alive");
                // The server itself never waits for its own eviction.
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
        ready_rx.recv().expect("invariant: server ready");
        let admit = || {
            if evicted.load(std::sync::atomic::Ordering::Acquire) {
                Ok(())
            } else {
                Err(ServeError::memory("guard"))
            }
        };
        let mut loads = 0;
        let loaded = shared.get_or_load_admitted("tts", Path::new("/t"), admit, || {
            loads += 1;
            Ok(7_u32)
        });
        assert_eq!((loaded.ok().as_deref(), loads), (Some(&7), 1));
        server.join().expect("invariant: server finished");
    }

    /// A reservation held on the shared guard (a prefill's K/V) refuses the
    /// admission of an audio lane; once released, the same admission passes.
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

    /// Busy main engine (it does not serve evictions during a job): the
    /// refused lane returns its 503 after `EVICTION_WAIT`, without
    /// loading.
    #[test]
    fn refused_lane_load_gives_up_after_eviction_wait_when_main_is_busy() {
        let shared = SharedWeights::default();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let busy = {
            let shared = shared.clone();
            std::thread::spawn(move || {
                shared.evictions.serve_from_current_thread();
                ready_tx.send(()).expect("invariant: test alive");
                // Generation in progress: no request is served until it ends.
                let _ = done_rx.recv();
            })
        };
        ready_rx.recv().expect("invariant: engine ready");
        let started = std::time::Instant::now();
        let refused = || Err(ServeError::memory("guard"));
        let loaded = shared.get_or_load_admitted("tts", Path::new("/t"), refused, || Ok(1_u32));
        assert!(matches!(loaded, Err(ServeError::Memory(_))));
        assert!(started.elapsed() >= EVICTION_WAIT);
        assert!(shared.evictions.pending().is_some(), "request not served");
        drop(done_tx);
        busy.join().expect("invariant: engine finished");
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
                    log.lock().expect("invariant: log intact").push(ticket.id);
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(log.lock().expect("invariant: log intact").is_empty());
            // Finished without serving (failed job): the turn is still handed over.
            drop(first);
        });
        assert_eq!(*log.lock().expect("invariant: log intact"), [1, 2]);
    }
}
