//! I/O concurrency of `saragossa serve`.
//!
//! One accept thread hands each connection to a connection thread that reads
//! the request and serves probes, status and model discovery without the engine. The rest
//! goes through a bounded queue to the engine thread, sole owner of
//! [`ServeState`]: inference stays serial, only the I/O is parallel,
//! except for the opt-in batches (`SARAGOSSA_SERVE_BATCH=1`, see [`run_engine`]) that
//! decode several streamed greedy chat requests together, and the engines
//! opt-in (`--engines N`) that each take the next job of the same queue.
//!
//! Audio lanes: with `--stt-model`/`--diar-model` or `--tts-model`, STT
//! (transcriptions, diarization) and TTS each get their own engine thread and their own
//! queue; a long synthesis delays neither a transcription nor chat.
//! Each lane stays serial for its modality (FIFO) and is the only one to touch its
//! weights: the caches carried by the weights stay safe.
//! `SARAGOSSA_SERVE_AUDIO_LANES=0` restores the single serial engine.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::TcpStream;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use saragossa::runtime_flags::{
    serve_batch_enabled, serve_max_connections, serve_max_inflight_bytes, serve_max_streams,
    serve_queue_depth,
};

use super::cancel::TurnToken;
use super::error::{ServeError, ServeResult};
#[cfg(unix)]
use super::http::configure_unix_stream;
use super::http::{
    batch_chat, configure_tcp_stream, handle_batch, handle_job, read_body, read_head,
    read_or_reject, reply_on_error, route_front, send_error, send_route_error, HttpRequest, Route,
};
use super::shared::{SttOrder, SttTicket};
use super::state::ServeState;

/// Connection-thread context; shared snapshots never borrow the engine state.
pub(super) struct Front {
    pub(super) admin_profile: Option<&'static str>,
    pub(super) api_key: Option<String>,
    pub(super) model_ids: Vec<String>,
    pub(super) status: Arc<super::status::Status>,
    pub(super) connections: Arc<AtomicUsize>,
    pub(super) waiting: Arc<AtomicUsize>,
    /// `/v1/responses` store, shared with the engines.
    pub(super) responses: Arc<super::responses::store::ResponseStore>,
    #[cfg(feature = "denoise")]
    pub(super) enhance: super::enhance::EnhanceService,
}

impl Front {
    pub(super) fn new(api_key: Option<String>, model_ids: Vec<String>) -> Self {
        Self {
            admin_profile: None,
            api_key,
            model_ids,
            status: Arc::default(),
            connections: Arc::default(),
            waiting: Arc::default(),
            responses: Arc::default(),
            #[cfg(feature = "denoise")]
            enhance: super::enhance::EnhanceService::new(None),
        }
    }
}

/// Served socket: TCP or Unix.
pub(super) trait ServeStream: Read + Write + Send + 'static {
    #[cfg(all(feature = "mcp", target_os = "macos"))]
    fn menu_stream(&self) -> Option<&UnixStream> {
        None
    }

    /// Only a Unix socket with verified kernel credentials can opt in.
    fn admin_peer(&self) -> bool {
        false
    }

    /// Stop accepting a rejected admin body while keeping the reply half open.
    fn discard_admin_body(&mut self) {}

    /// Applies the read and write timeouts.
    fn configure(&self, read_timeout: Duration) -> ServeResult<()>;

    /// Second handle on the same socket, for the reader of a
    /// long session (`/v1/realtime`).
    fn try_clone_stream(&self) -> io::Result<Self>
    where
        Self: Sized;

    /// Closes the socket in both directions, which wakes a blocked reader.
    fn shutdown_stream(&self);

    /// Nonblocking disconnect hint for duty sleep; never cancels an HTTP job.
    fn duty_disconnected(&self) -> bool {
        false
    }
}

impl ServeStream for TcpStream {
    fn configure(&self, read_timeout: Duration) -> ServeResult<()> {
        configure_tcp_stream(self, read_timeout)
    }

    fn try_clone_stream(&self) -> io::Result<Self> {
        self.try_clone()
    }

    fn shutdown_stream(&self) {
        let _ = self.shutdown(std::net::Shutdown::Both);
    }

    #[cfg(unix)]
    fn duty_disconnected(&self) -> bool {
        super::duty::disconnected(std::os::fd::AsRawFd::as_raw_fd(self))
    }
}

#[cfg(unix)]
impl ServeStream for UnixStream {
    #[cfg(all(feature = "mcp", target_os = "macos"))]
    fn menu_stream(&self) -> Option<&UnixStream> {
        Some(self)
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    fn admin_peer(&self) -> bool {
        super::admin_peer::require_same_user(self).is_ok()
    }

    fn discard_admin_body(&mut self) {
        // Some kernels keep queued bytes after SHUT_RD. Leaving them unread can
        // reset the connection on close and hide the 413 from the client.
        if self.shutdown(std::net::Shutdown::Read).is_ok() {
            let _ = io::copy(self, &mut io::sink());
        }
    }

    fn configure(&self, read_timeout: Duration) -> ServeResult<()> {
        configure_unix_stream(self, read_timeout)
    }

    fn try_clone_stream(&self) -> io::Result<Self> {
        self.try_clone()
    }

    fn shutdown_stream(&self) {
        let _ = self.shutdown(std::net::Shutdown::Both);
    }

    fn duty_disconnected(&self) -> bool {
        super::duty::disconnected(std::os::fd::AsRawFd::as_raw_fd(self))
    }
}

/// Work waiting for the engine thread: an HTTP request with its socket, or
/// an internal job of a long session (realtime WebSocket), without a socket.
enum Job<S> {
    Http(HttpJob<S>),
    Internal(InternalJob),
}

/// Request that has been read, waiting for the engine thread with the socket of its reply. The
/// byte reservation follows the body until processing ends; the waiting slot
/// is released when the engine takes the job.
struct HttpJob<S> {
    request: HttpRequest,
    stream: S,
    _bytes: Reservation,
    waiting: Reservation,
    /// Turn of a streamed STT chunk, issued on pickup into a shared queue.
    turn: Option<SttTicket>,
}

impl<S> HttpJob<S> {
    /// Taken by the engine: releases the waiting slot; the byte reservation
    /// and the next STT turn follow the processing.
    fn into_parts(self) -> (HttpRequest, S, Reservation, Option<SttTicket>) {
        let Self {
            request,
            stream,
            _bytes,
            waiting,
            turn,
        } = self;
        drop(waiting);
        (request, stream, _bytes, turn)
    }
}

/// Work handed to the engine by a session: it receives `ServeState` and returns
/// its results through its own channels.
pub(super) type EngineWork = Box<dyn FnOnce(&mut ServeState) + Send>;

/// Internal job: skipped on pickup if its turn is stale.
pub(super) struct InternalJob {
    token: TurnToken,
    work: EngineWork,
    waiting: Reservation,
}

/// Caps of the I/O front.
struct Limits {
    max_connections: usize,
    max_inflight_bytes: usize,
    /// Jobs waiting for the engine, channel and local batch queue combined.
    queue_depth: usize,
    read_timeout: Duration,
}

/// Distributes accepted connections to capped connection threads.
pub(super) struct Dispatcher<S> {
    front: Arc<Front>,
    jobs: SyncSender<Job<S>>,
    lanes: Lanes<S>,
    connections: Arc<AtomicUsize>,
    inflight_bytes: Arc<AtomicUsize>,
    waiting: Arc<AtomicUsize>,
    limits: Arc<Limits>,
}

impl<S: ServeStream> Dispatcher<S> {
    /// Accepts until the listener fails, fatal as before.
    pub(super) fn accept_all(
        self,
        incoming: impl Iterator<Item = io::Result<S>>,
        context: &'static str,
    ) -> ServeResult<()> {
        for stream in incoming {
            self.dispatch(stream.map_err(|e| ServeError::io(context, e))?);
        }
        Ok(())
    }

    /// Never blocks the accept: beyond the cap, an immediate 503.
    fn dispatch(&self, mut stream: S) {
        if let Err(error) = stream.configure(super::reload::read_timeout(self.limits.read_timeout))
        {
            serve_log!("saragossa serve request error: {error}");
            return;
        }
        let Some(slot) = Reservation::acquire(&self.connections, 1, self.limits.max_connections)
        else {
            // NOTE: the request is not read, its route is unknown: error in the
            // OpenAI format. A TCP client that has already written may receive an
            // RST instead of the 503, acceptable under overload.
            let _ = send_error(&mut stream, 503, "too many simultaneous connections");
            return;
        };
        let connection = Connection {
            front: Arc::clone(&self.front),
            jobs: self.jobs.clone(),
            lanes: self.lanes.clone(),
            inflight_bytes: Arc::clone(&self.inflight_bytes),
            waiting: Arc::clone(&self.waiting),
            limits: Arc::clone(&self.limits),
        };
        let spawned = thread::Builder::new()
            .name("saragossa-serve-conn".to_string())
            .spawn(move || {
                // NOTE: released on drop, including if this thread panics; the
                // panic costs only this connection.
                let _slot = slot;
                if let Err(error) = connection.handle(stream) {
                    serve_log!("saragossa serve request error: {error}");
                }
            });
        // NOTE: a spawn failure drops the closure, hence the slot and the socket.
        if let Err(error) = spawned {
            serve_log!("saragossa serve request error: connection thread: {error}");
        }
    }
}

/// Serves connections: accept in a dedicated thread, inference on the calling
/// thread, which must be the one that built `state`.
pub(super) fn serve<S, A>(
    state: &mut ServeState,
    front: Front,
    read_timeout: Duration,
    accept: A,
) -> ServeResult<()>
where
    S: ServeStream,
    A: FnOnce(Dispatcher<S>) -> ServeResult<()> + Send + 'static,
{
    let front = Arc::new(Front {
        responses: state.responses(),
        status: state.status(),
        #[cfg(feature = "denoise")]
        enhance: super::enhance::EnhanceService::new(state.audio_mut().enhance_path()),
        ..front
    });
    let queue_depth = serve_queue_depth();
    let (jobs, queue) = sync_channel(queue_depth);
    let (lanes, lane_workers) = spawn_lanes(state, queue_depth)?;
    if !lane_workers.is_empty() {
        state.serve_evictions_here();
    }
    let dispatcher = Dispatcher {
        front: Arc::clone(&front),
        jobs,
        lanes,
        connections: Arc::clone(&front.connections),
        inflight_bytes: Arc::new(AtomicUsize::new(0)),
        waiting: Arc::clone(&front.waiting),
        limits: Arc::new(Limits {
            max_connections: serve_max_connections(),
            max_inflight_bytes: serve_max_inflight_bytes(),
            queue_depth,
            read_timeout,
        }),
    };
    #[cfg(any(feature = "h2", feature = "webtransport"))]
    let _transports = super::enhance::async_io::start(
        Arc::clone(&dispatcher.front),
        Arc::clone(&dispatcher.connections),
    )?;
    #[cfg(feature = "denoise")]
    let _reaper = spawn_enhance_reaper(Arc::downgrade(&dispatcher.front))?;
    // NOTE: detached thread rather than scope: an engine panic must kill the
    // process as before, not wait for an accept that never ends.
    let acceptor = thread::Builder::new()
        .name("saragossa-serve-accept".to_string())
        .spawn(move || accept(dispatcher))
        .map_err(|e| ServeError::io("accept thread", e))?;
    // The loop stops when the accept and all connections have dropped
    // their sender.
    let engines = state.engines();
    // NOTE: batches are cut when there are several engines (an engine's `drain_queue`
    // would empty the common queue into its local queue); drain at most its share
    // if batches and engines are to be combined.
    let max_streams = if serve_batch_enabled() && engines == 1 {
        serve_max_streams()
    } else {
        1
    };
    #[cfg(unix)]
    if super::relay::await_predecessor() {
        if let Err(error) = state.preload() {
            // NOTE: the parent is gone; refusing to serve would cut the
            // service, requests then reload on demand.
            serve_log!("saragossa serve relay: deferred preload failed: {error}");
        }
    }
    if engines == 1 {
        run_engine(&queue, state, max_streams);
    } else {
        let queue = Arc::new(SharedJobs::new(queue, state.stt_order()));
        let workers = (1..engines)
            .map(|engine| {
                spawn_engine(
                    format!("saragossa-serve-engine-{engine}"),
                    state.engine_seed(engine),
                    Arc::clone(&queue),
                )
            })
            .collect::<ServeResult<Vec<_>>>()?;
        serve_log!("saragossa serve engines={engines} (shared weights)");
        run_engine(&*queue, state, max_streams);
        // Queue closed: the other engines finish their current job.
        for worker in workers {
            let _ = worker.join();
        }
    }
    // The audio lanes finish their queue, closed along with the engine's.
    for worker in lane_workers {
        let _ = worker.join();
    }
    acceptor
        .join()
        .map_err(|_| ServeError::io("accept thread", io::Error::other("panique")))?
}

/// Lane of a job: main engine (LLM, embeddings...) or dedicated audio lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lane {
    Main,
    Stt,
    Tts,
}

impl Route {
    /// Lane of the route.
    fn lane(self) -> Lane {
        match self {
            Self::Transcriptions
            | Self::Translations
            | Self::TranscriptionStream
            | Self::Diarization => Lane::Stt,
            Self::Speech => Lane::Tts,
            _ => Lane::Main,
        }
    }
}

/// Audio lane queues; `None`: the modality goes to the main engine.
struct Lanes<S> {
    stt: Option<SyncSender<Job<S>>>,
    tts: Option<SyncSender<Job<S>>>,
}

impl<S> Clone for Lanes<S> {
    fn clone(&self) -> Self {
        Self {
            stt: self.stt.clone(),
            tts: self.tts.clone(),
        }
    }
}

impl<S> Lanes<S> {
    #[cfg(test)]
    fn none() -> Self {
        Self {
            stt: None,
            tts: None,
        }
    }

    /// Queue of `request`: its audio lane if it exists, otherwise `main`.
    fn pick<'a>(
        &'a self,
        request: &HttpRequest,
        main: &'a SyncSender<Job<S>>,
    ) -> &'a SyncSender<Job<S>> {
        self.pick_lane(request.endpoint().lane(), main)
    }

    /// Queue of `lane` if it exists (kill-switch: none), otherwise `main`.
    fn pick_lane<'a>(&'a self, lane: Lane, main: &'a SyncSender<Job<S>>) -> &'a SyncSender<Job<S>> {
        let lane = match lane {
            Lane::Stt => self.stt.as_ref(),
            Lane::Tts => self.tts.as_ref(),
            Lane::Main => None,
        };
        lane.unwrap_or(main)
    }
}

/// Starts an STT lane and a TTS lane for the configured modalities, each
/// with its bounded queue and its `ServeState` (distinct Metal scratch).
fn spawn_lanes<S: ServeStream>(
    state: &ServeState,
    queue_depth: usize,
) -> ServeResult<(Lanes<S>, Vec<thread::JoinHandle<()>>)> {
    spawn_lanes_with(
        state,
        queue_depth,
        saragossa::runtime_flags::serve_audio_lanes_enabled(),
    )
}

/// `enabled = false` (kill-switch): no lane, everything goes to the main engine.
fn spawn_lanes_with<S: ServeStream>(
    state: &ServeState,
    queue_depth: usize,
    enabled: bool,
) -> ServeResult<(Lanes<S>, Vec<thread::JoinHandle<()>>)> {
    let (stt, tts) = state.audio_lanes_with(enabled);
    let mut lanes = Lanes {
        stt: None,
        tts: None,
    };
    let mut workers = Vec::new();
    let mut engine = state.engines();
    for (wanted, slot, name) in [(stt, &mut lanes.stt, "stt"), (tts, &mut lanes.tts, "tts")] {
        if !wanted {
            continue;
        }
        let (tx, rx) = sync_channel(queue_depth);
        workers.push(spawn_engine(
            format!("saragossa-serve-{name}"),
            state.lane_seed(engine),
            rx,
        )?);
        *slot = Some(tx);
        engine += 1;
        serve_log!("saragossa serve dedicated {name} lane");
    }
    Ok((lanes, workers))
}

/// Starts a secondary engine (or an audio lane) on its thread: its
/// `ServeState` is built there (arenas and scratch pools are per thread), its
/// weights come from the common registry.
fn spawn_engine<S: ServeStream>(
    name: String,
    seed: super::state::EngineSeed,
    queue: impl JobQueue<Job<S>> + Send + 'static,
) -> ServeResult<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name(name.clone())
        .spawn(move || {
            // A panic outside `guarded` (loop, construction) brings down the process,
            // like on the main engine.
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut state = seed.build();
                run_engine(&queue, &mut state, 1);
            }));
            if outcome.is_err() {
                serve_log!("saragossa serve {name} panic outside a request, stopping");
                std::process::exit(101);
            }
        })
        .map_err(|e| ServeError::io("engine thread", e))
}

/// Job queue as seen by an engine: the receiver alone (one engine) or shared
/// behind a lock (several engines, each takes the next job).
trait JobQueue<J> {
    fn recv_timeout(&self, timeout: Duration) -> Result<J, RecvTimeoutError>;
    fn try_recv(&self) -> Option<J>;
}

impl<J, Q: JobQueue<J>> JobQueue<J> for Arc<Q> {
    fn recv_timeout(&self, timeout: Duration) -> Result<J, RecvTimeoutError> {
        Q::recv_timeout(self, timeout)
    }

    fn try_recv(&self) -> Option<J> {
        Q::try_recv(self)
    }
}

impl<J> JobQueue<J> for Receiver<J> {
    fn recv_timeout(&self, timeout: Duration) -> Result<J, RecvTimeoutError> {
        Receiver::recv_timeout(self, timeout)
    }

    fn try_recv(&self) -> Option<J> {
        Receiver::try_recv(self).ok()
    }
}

/// Queue shared by several engines: each takes the next job under a lock;
/// a streamed STT chunk gets its turn there in arrival order.
///
/// NOTE: only one engine waits on the channel, the others on the lock,
/// their maintenance (SIGHUP, idle) being delayed accordingly; an
/// MPMC channel if this wait shows up in latency.
struct SharedJobs<S> {
    rx: Mutex<Receiver<Job<S>>>,
    stt_order: Arc<SttOrder>,
}

impl<S> SharedJobs<S> {
    fn new(rx: Receiver<Job<S>>, stt_order: Arc<SttOrder>) -> Self {
        Self {
            rx: Mutex::new(rx),
            stt_order,
        }
    }

    fn take(&self, recv: impl FnOnce(&Receiver<Job<S>>) -> Option<Job<S>>) -> Option<Job<S>> {
        let rx = self
            .rx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut job = recv(&rx)?;
        if let Job::Http(http) = &mut job {
            if http.request.endpoint() == Route::TranscriptionStream {
                http.turn = Some(self.stt_order.issue());
            }
        }
        Some(job)
    }
}

impl<S> JobQueue<Job<S>> for SharedJobs<S> {
    fn recv_timeout(&self, timeout: Duration) -> Result<Job<S>, RecvTimeoutError> {
        let mut failure = RecvTimeoutError::Timeout;
        self.take(|rx| {
            rx.recv_timeout(timeout)
                .map_err(|error| failure = error)
                .ok()
        })
        .ok_or(failure)
    }

    fn try_recv(&self) -> Option<Job<S>> {
        self.take(|rx| rx.try_recv().ok())
    }
}

/// Unloads DFN3 after `serve.idle_unload_secs` without an enhance stream. It is
/// served off the engine thread (h2, webtransport): `next_job` does not see it.
/// The thread stops when `Front` is released.
#[cfg(feature = "denoise")]
fn spawn_enhance_reaper(front: std::sync::Weak<Front>) -> ServeResult<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("saragossa-serve-enhance-idle".to_string())
        .spawn(move || {
            while let Some(front) = front.upgrade() {
                let secs = super::reload::idle_unload_secs();
                if front.enhance.unload_idle(secs, Instant::now) {
                    serve_log!("saragossa serve unloaded enhance idle_secs={secs}");
                }
                drop(front);
                thread::sleep(Duration::from_millis(250));
            }
        })
        .map_err(|e| ServeError::io("enhance idle thread", e))
}

/// Job waiting for the engine, with its target model if it is eligible for a
/// batch (`None`: solo path).
///
/// NOTE: only the model identifier is kept, not the decoded request: the
/// local queue holds only the raw body, already counted in the byte
/// budget. The batch re-parses the body when it serves.
enum Queued<S> {
    /// Request eligible for a batch of `model`.
    Batch {
        job: HttpJob<S>,
        model: String,
    },
    Solo(Job<S>),
}

impl<S> Queued<S> {
    fn new(job: Job<S>, batching: Option<usize>, state: &ServeState) -> Self {
        match (job, batching) {
            (Job::Http(job), Some(cap)) => {
                match batch_chat(&job.request, cap, |model| state.model_routes_mtp(model))
                    .filter(|chat| !state.is_olala_model(chat.model()))
                {
                    Some(chat) => Self::Batch {
                        model: chat.model().to_string(),
                        job,
                    },
                    None => Self::Solo(Job::Http(job)),
                }
            }
            (job, _) => Self::Solo(job),
        }
    }

    fn into_job(self) -> Job<S> {
        match self {
            Self::Batch { job, .. } => Job::Http(job),
            Self::Solo(job) => job,
        }
    }
}

/// Engine thread loop. With `max_streams > 1` (B2), an eligible chat job
/// gathers the eligible jobs of the same model already queued, without waiting; the
/// others stay in `pending`, in their order, for the next turns.
///
/// NOTE: admission only happens between two generations; a job that arrives
/// during a batch waits for the end of the whole batch.
#[allow(
    clippy::result_large_err,
    reason = "the Err of take_batch gives back the job moved to the local queue, nothing extra is copied"
)]
fn run_engine<S: ServeStream>(
    queue: &impl JobQueue<Job<S>>,
    state: &mut ServeState,
    max_streams: usize,
) {
    // `max_tokens` cap for admission validation, `None` without batches.
    // NOTE: re-read at each admission: a SIGHUP reload of the cap also affects
    // eligibility; a job already queued is validated against the current cap.
    let batching = |state: &ServeState| (max_streams > 1).then(|| state.max_tokens_cap());
    // NOTE: the jobs in `pending` keep their waiting slot: channel and
    // local queue stay together under `SARAGOSSA_SERVE_QUEUE`.
    let pending_cap = serve_queue_depth();
    let mut pending: VecDeque<Queued<S>> = VecDeque::new();
    loop {
        apply_pending_models(state);
        let leader = match pending.pop_front() {
            Some(queued) => queued,
            None => match next_job(queue, state) {
                Some(job) => {
                    // A SIGHUP applied by another engine during the wait
                    // applies before the routing of this job.
                    apply_pending_models(state);
                    Queued::new(job, batching(state), state)
                }
                None => break,
            },
        };
        let (leader, model) = match leader {
            Queued::Batch { job, model } if state.batch_ready(&model) => (job, model),
            other => {
                run_job(other.into_job(), state);
                continue;
            }
        };
        drain_queue(queue, &mut pending, pending_cap, |job| {
            Queued::new(job, batching(state), state)
        });
        let others = take_batch(
            &mut pending,
            max_streams.saturating_sub(1),
            |queued| match queued {
                Queued::Batch { job, model: other } if other == model => Ok(job),
                other => Err(other),
            },
        );
        if others.is_empty() {
            run_job(Job::Http(leader), state);
            continue;
        }
        let mut batch = vec![leader];
        batch.extend(others);
        run_batch(batch, state);
    }
}

/// Applies the SIGHUP model list; between two jobs only.
///
/// The first free engine takes the pending list; the others apply
/// the list it published, at the latest before routing their next job.
fn apply_pending_models(state: &mut ServeState) {
    let mut seen = state.models_generation();
    if let Some(models) = super::reload::sync_models(&mut seen) {
        state.set_models(&models);
    }
    state.set_models_generation(seen);
}

/// Waits for the next job, checking every 250 ms whether a SIGHUP changed
/// the models; `None` when all senders have dropped.
///
/// Called only with an empty queue and a free engine: after
/// `serve.idle_unload_secs` without a job, the models are unloaded (once), and
/// the next job waits for their reload on this same thread.
fn next_job<T>(queue: &impl JobQueue<T>, state: &mut ServeState) -> Option<T> {
    let idle_since = Instant::now();
    let mut unloaded = false;
    loop {
        match queue.recv_timeout(Duration::from_millis(250)) {
            Ok(job) => return Some(job),
            Err(RecvTimeoutError::Timeout) => {
                apply_pending_models(state);
                state.serve_evictions();
                let secs = super::reload::idle_unload_secs();
                if !unloaded && idle_expired(idle_since, Instant::now(), secs) {
                    // A job that arrived since the timeout goes before any unloading.
                    if let Some(job) = queue.try_recv() {
                        return Some(job);
                    }
                    state.unload_idle(secs);
                    unloaded = true;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// Has the idle delay `secs` (0: disabled) elapsed between `since` and `now`?
pub(super) fn idle_expired(since: Instant, now: Instant, secs: u64) -> bool {
    secs > 0 && now.saturating_duration_since(since) >= Duration::from_secs(secs)
}

/// Moves jobs already queued to `pending` without blocking, up to `cap`.
fn drain_queue<J, T>(
    queue: &impl JobQueue<J>,
    pending: &mut VecDeque<T>,
    cap: usize,
    wrap: impl Fn(J) -> T,
) {
    while pending.len() < cap {
        match queue.try_recv() {
            Some(job) => pending.push_back(wrap(job)),
            None => break,
        }
    }
}

/// Removes from `pending` at most `max` items that `take` accepts (`Ok`),
/// in order; the others (`Err`) stay there in their order.
fn take_batch<T, U>(
    pending: &mut VecDeque<T>,
    max: usize,
    take: impl Fn(T) -> Result<U, T>,
) -> Vec<U> {
    let mut taken = Vec::new();
    let mut kept = VecDeque::with_capacity(pending.len());
    for item in pending.drain(..) {
        if taken.len() >= max {
            kept.push_back(item);
            continue;
        }
        match take(item) {
            Ok(item) => taken.push(item),
            Err(item) => kept.push_back(item),
        }
    }
    *pending = kept;
    taken
}

/// Runs a batch of eligible jobs of the same model.
fn run_batch<S: ServeStream>(batch: Vec<HttpJob<S>>, state: &mut ServeState) {
    // guarded() counts the first request. The rest are also in flight.
    let _additional = Reservation::acquire(
        &state.status().active,
        batch.len().saturating_sub(1),
        usize::MAX,
    );
    let mut jobs: Vec<(S, HttpRequest, Reservation)> = batch
        .into_iter()
        .map(|job| {
            let (request, stream, bytes, _turn) = job.into_parts();
            (stream, request, bytes)
        })
        .collect();
    // A batch gathers only one model: the class of the first one applies to all.
    let _class = jobs
        .first()
        .and_then(|(_, request, _)| super::priority::hold(request));
    let _duty = super::duty::watch_http(jobs.iter().map(|(stream, _, _)| stream));
    let mut tracked: Vec<(Sent<'_, S>, &HttpRequest)> = jobs
        .iter_mut()
        .map(|(stream, request, _)| (Sent::new(stream), &*request))
        .collect();
    let mut wrapped: Vec<(&mut Sent<'_, S>, &HttpRequest)> = tracked
        .iter_mut()
        .map(|(sent, request)| (sent, *request))
        .collect();
    if !guarded(state, |state| handle_batch(state, &mut wrapped)) {
        drop(wrapped);
        for (sent, _) in &mut tracked {
            sent.reply_500();
        }
    }
}

/// Socket that records whether response bytes have already gone out: after a
/// panic, a 500 can no longer be appended to a response already started (SSE included).
struct Sent<'a, S> {
    inner: &'a mut S,
    started: bool,
}

impl<'a, S: Write> Sent<'a, S> {
    fn new(inner: &'a mut S) -> Self {
        Self {
            inner,
            started: false,
        }
    }

    /// Replies 500 if nothing has gone out; otherwise lets the connection close when
    /// the socket is dropped, the client seeing an interrupted stream.
    fn reply_500(&mut self) {
        if !self.started {
            let _ = send_error(self.inner, 500, PANIC_MESSAGE);
        }
    }
}

impl<S: Write> Write for Sent<'_, S> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.started |= !buf.is_empty();
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

const PANIC_MESSAGE: &str = "internal engine error, models reloaded on the next request";

/// Runs `work` on the engine thread, containing a panic: `false` if
/// it happened. The loaded weights are then dropped (lazy reload)
/// because the GPU and decoder state is uncertain; the server stays alive.
fn guarded(state: &mut ServeState, work: impl FnOnce(&mut ServeState)) -> bool {
    let _active = Reservation::acquire(&state.status().active, 1, usize::MAX);
    // NOTE: AssertUnwindSafe is sound here because the possibly
    // inconsistent state is invalidated before any reuse.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mut *state)));
    if outcome.is_ok() {
        return true;
    }
    // With several engines, shared weights, executors and caches stay alive
    // on the others, with locks possibly poisoned; we do not reuse them,
    // the process stops (the supervisor restarts it).
    if state.engines() > 1 {
        serve_log!("saragossa serve panic of a shared-weights engine, stopping");
        std::process::exit(101);
    }
    serve_log!("saragossa serve engine panic contained, models invalidated");
    // A Drop that itself panics must not kill the engine.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| state.invalidate_models()));
    false
}

/// Runs a job on the engine thread.
///
/// NOTE: a client that left while waiting in the queue is not detected before
/// execution: a read probe confuses a full close and a
/// half-close (`shutdown(Write)` after the request, client still
/// listening), both seen as EOF. When streaming, the first
/// SSE writes fail fast (EPIPE) and cut the generation. During duty sleep,
/// only a confirmed socket error interrupts the pause; EOF does not shorten it.
fn run_job<S: ServeStream>(job: Job<S>, state: &mut ServeState) {
    let job = match job {
        Job::Http(job) => job,
        Job::Internal(job) => return run_internal(job, state),
    };
    let (request, mut stream, _bytes, turn) = job.into_parts();
    let _duty = super::duty::watch_http(std::iter::once(&stream));
    let _busy = state.lane_busy();
    state.set_stt_turn(turn);
    // Class held until the end of the job, contained panic included.
    let _class = super::priority::hold(&request);
    let mut sent = Sent::new(&mut stream);
    let ok = guarded(state, |state| {
        if let Err(error) = handle_job(&mut sent, state, &request) {
            serve_log!("saragossa serve request error: {error}");
        }
    });
    // The STT turn moves on to the next chunk, served or not.
    state.set_stt_turn(None);
    if !ok {
        sent.reply_500();
    }
}

/// Runs an internal job, unless its turn is stale on pickup. A
/// panic is contained as for a request; the job itself reports its
/// failure to its session (guard on drop).
fn run_internal(job: InternalJob, state: &mut ServeState) {
    let InternalJob {
        token,
        work,
        waiting,
    } = job;
    drop(waiting);
    if token.is_stale() {
        return;
    }
    let _duty = super::duty::watch(move || token.is_stale());
    // Realtime session: background work is throttled during the job, panic included.
    let _class = super::priority::hold_realtime();
    let _ = guarded(state, work);
}

/// Context of a connection thread.
struct Connection<S> {
    front: Arc<Front>,
    jobs: SyncSender<Job<S>>,
    lanes: Lanes<S>,
    inflight_bytes: Arc<AtomicUsize>,
    waiting: Arc<AtomicUsize>,
    limits: Arc<Limits>,
}

impl<S: ServeStream> Connection<S> {
    /// Reads the headers, serves the static routes and the bearer refusal before
    /// reading the body, then queues without blocking.
    fn handle(&self, mut stream: S) -> ServeResult<()> {
        let deadline = Instant::now() + super::reload::read_timeout(self.limits.read_timeout);
        let Some((mut request, content_length)) =
            read_or_reject(&mut stream, |s| read_head(s, deadline))?
        else {
            return Ok(());
        };
        if request.is_admin() {
            return super::admin::handle(
                &mut stream,
                &self.front,
                &mut request,
                content_length,
                deadline,
            );
        }
        if let Some(result) = route_front(&mut stream, &self.front, &request) {
            return reply_on_error(&mut stream, result);
        }
        #[cfg(all(feature = "ws", feature = "stt", feature = "tts"))]
        if request.route() == "/v1/realtime" {
            let models = super::reload::model_ids(&self.front.model_ids);
            return super::realtime::handle(stream, &mut request, &models, &|token, lane, work| {
                self.submit(token, lane, work)
            });
        }
        #[cfg(feature = "ws")]
        if request.route() == "/v1/audio/enhance/ws" {
            return self.front.enhance.handle_ws(&mut stream, &mut request);
        }
        if request.is_enhance() {
            #[cfg(not(feature = "denoise"))]
            return send_error(
                &mut stream,
                501,
                "denoise modality missing: rebuild with --features denoise",
            );
            #[cfg(feature = "denoise")]
            return self
                .front
                .enhance
                .handle(&mut stream, &mut request, content_length);
        }
        let Some(bytes) = Reservation::acquire(
            &self.inflight_bytes,
            content_length,
            self.limits.max_inflight_bytes,
        ) else {
            return send_route_error(
                &mut stream,
                &request,
                503,
                "in-flight request memory budget exhausted, retry",
            );
        };
        read_or_reject(&mut stream, |s| {
            read_body(s, &mut request, content_length, deadline)
        })?;
        let Some(waiting) = Reservation::acquire(&self.waiting, 1, self.limits.queue_depth) else {
            return send_route_error(&mut stream, &request, 503, "inference queue full, retry");
        };
        let job = HttpJob {
            request,
            stream,
            _bytes: bytes,
            waiting,
            turn: None,
        };
        let lane = self.lanes.pick(&job.request, &self.jobs);
        let (mut job, message) = match lane.try_send(Job::Http(job)) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Full(job)) => (job, "inference queue full, retry"),
            Err(TrySendError::Disconnected(job)) => (job, "inference engine stopped"),
        };
        match &mut job {
            Job::Http(job) => send_route_error(&mut job.stream, &job.request, 503, message),
            Job::Internal(_) => Ok(()),
        }
    }

    /// Queues an internal job, counted in `SARAGOSSA_SERVE_QUEUE`.
    #[cfg_attr(
        not(all(feature = "ws", feature = "stt", feature = "tts")),
        allow(dead_code)
    )]
    fn submit(&self, token: TurnToken, lane: Lane, work: EngineWork) -> bool {
        let Some(waiting) = Reservation::acquire(&self.waiting, 1, self.limits.queue_depth) else {
            return false;
        };
        let job = InternalJob {
            token,
            work,
            waiting,
        };
        self.lanes
            .pick_lane(lane, &self.jobs)
            .try_send(Job::Internal(job))
            .is_ok()
    }
}

/// Reserved share of a capped counter (connections, bytes), released on drop.
pub(super) struct Reservation {
    counter: Arc<AtomicUsize>,
    amount: usize,
    // Timestamp pushed back on release, before returning the share.
    released_at: Option<Arc<std::sync::Mutex<Instant>>>,
}

impl Reservation {
    pub(super) fn acquire(counter: &Arc<AtomicUsize>, amount: usize, max: usize) -> Option<Self> {
        // NOTE: compare-exchange loop rather than `fetch_update`, deprecated in
        // favor of `try_update`, which is absent from MSRV 1.85.
        let mut count = counter.load(Ordering::Acquire);
        loop {
            let total = count.checked_add(amount).filter(|total| *total <= max)?;
            match counter.compare_exchange_weak(count, total, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return Some(Self {
                        counter: Arc::clone(counter),
                        amount,
                        released_at: None,
                    })
                }
                Err(current) => count = current,
            }
        }
    }
}

impl Reservation {
    /// Dates the release in `at` (latest of the dates seen).
    #[cfg(feature = "denoise")]
    pub(super) fn stamped(mut self, at: &Arc<std::sync::Mutex<Instant>>) -> Self {
        self.released_at = Some(Arc::clone(at));
        self
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if let Some(at) = &self.released_at {
            if let Ok(mut at) = at.lock() {
                *at = at.max(Instant::now());
            }
        }
        self.counter.fetch_sub(self.amount, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::super::args::ServeArgs;
    use super::*;

    const CHAT: &[u8] = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}";
    const HEALTH: &[u8] = b"GET /health HTTP/1.1\r\n\r\n";

    /// Route of an HTTP job (empty for an internal job).
    fn http_route<S>(job: Job<S>) -> String {
        match job {
            Job::Http(job) => job.request.route().to_string(),
            Job::Internal(_) => String::new(),
        }
    }

    /// Synthetic local loopback: same TCP scenarios on every platform.
    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("invariant: local TCP listener");
        let client = TcpStream::connect(listener.local_addr().expect("invariant: local address"))
            .expect("invariant: local TCP connection");
        let (server, _) = listener.accept().expect("invariant: connection accepted");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("invariant: client timeout");
        client
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("invariant: client timeout");
        server
            .configure(Duration::from_secs(5))
            .expect("invariant: server timeout");
        (client, server)
    }

    /// Test dispatcher; the queue is never drained, like an engine
    /// busy with a long generation.
    fn dispatcher(
        max_connections: usize,
        queue: usize,
    ) -> (Dispatcher<TcpStream>, Receiver<Job<TcpStream>>) {
        dispatcher_with(None, max_connections, usize::MAX, queue)
    }

    fn dispatcher_with(
        api_key: Option<&str>,
        max_connections: usize,
        max_inflight_bytes: usize,
        queue: usize,
    ) -> (Dispatcher<TcpStream>, Receiver<Job<TcpStream>>) {
        let (jobs, rx) = sync_channel(queue);
        let dispatcher = Dispatcher {
            front: Arc::new(Front::new(
                api_key.map(str::to_string),
                vec!["alpha".to_string()],
            )),
            jobs,
            lanes: Lanes::none(),
            connections: Arc::new(AtomicUsize::new(0)),
            inflight_bytes: Arc::new(AtomicUsize::new(0)),
            waiting: Arc::new(AtomicUsize::new(0)),
            limits: Arc::new(Limits {
                max_connections,
                max_inflight_bytes,
                queue_depth: queue,
                read_timeout: Duration::from_secs(5),
            }),
        };
        (dispatcher, rx)
    }

    /// Waits until all connection threads have returned.
    fn settle<S>(dispatcher: &Dispatcher<S>) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while dispatcher.connections.load(Ordering::Acquire) > 0 {
            assert!(Instant::now() < deadline, "connection threads blocked");
            thread::yield_now();
        }
    }

    fn json_body(response: &str) -> serde_json::Value {
        let (_, body) = response
            .split_once("\r\n\r\n")
            .expect("invariant: HTTP body present");
        serde_json::from_str(body).expect("invariant: JSON body")
    }

    /// Opens a connection served by `dispatcher`, sends `raw` if there is any.
    fn connect(dispatcher: &Dispatcher<TcpStream>, raw: &[u8]) -> TcpStream {
        let (mut client, server) = tcp_pair();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("invariant: client timeout");
        client.write_all(raw).expect("invariant: client write");
        dispatcher.dispatch(server);
        client
    }

    fn response(mut client: TcpStream) -> String {
        let mut response = String::new();
        client
            .read_to_string(&mut response)
            .expect("invariant: reply readable before the timeout");
        response
    }

    /// A busy TTS lane (queue never drained) holds back neither chat nor
    /// transcription: each job goes into the queue of its modality.
    #[test]
    fn audio_lanes_route_each_modality_to_its_own_queue() {
        let (mut dispatcher, main) = dispatcher(8, 4);
        let (stt_tx, stt) = sync_channel(4);
        let (tts_tx, tts) = sync_channel(4);
        dispatcher.lanes = Lanes {
            stt: Some(stt_tx),
            tts: Some(tts_tx),
        };
        let post = |route: &str| format!("POST {route} HTTP/1.1\r\nContent-Length: 2\r\n\r\n{{}}");
        let wait = Duration::from_secs(5);
        let _speech = connect(&dispatcher, post("/v1/audio/speech").as_bytes());
        assert_eq!(
            tts.recv_timeout(wait).map(http_route).ok().as_deref(),
            Some("/v1/audio/speech")
        );
        let _chat = connect(&dispatcher, CHAT);
        assert!(main.recv_timeout(wait).is_ok());
        for route in [
            "/v1/audio/transcriptions",
            "/v1/audio/transcriptions/stream",
            "/v1/audio/diarization",
        ] {
            let _client = connect(&dispatcher, post(route).as_bytes());
            assert_eq!(
                stt.recv_timeout(wait).map(http_route).ok().as_deref(),
                Some(route)
            );
        }
        // Without a lane, the modality falls back on the main engine.
        dispatcher.lanes.tts = None;
        let _fallback = connect(&dispatcher, post("/v1/audio/speech").as_bytes());
        assert!(main.recv_timeout(wait).is_ok());
        assert!(tts.try_recv().is_err() && stt.try_recv().is_err());
    }

    /// A running lane job suspends the idle purge of the main
    /// engine; the end of the job (or its panic) restores it.
    #[test]
    fn open_lane_job_blocks_main_idle_purge() {
        let args = ServeArgs::parse(["--model", "alpha=/nonexistent/a"].map(String::from))
            .expect("invariant: valid args");
        let main = ServeState::new(&args);
        assert!(main.lane_busy().is_none() && main.lanes_idle());
        let lane = main.lane_seed(1).build();
        let busy = lane.lane_busy();
        assert!(busy.is_some() && !main.lanes_idle());
        drop(busy);
        assert!(main.lanes_idle());
    }

    #[test]
    fn audio_lanes_kill_switch_restores_the_serial_engine() {
        #[cfg(all(feature = "stt", feature = "tts"))]
        {
            let args = ServeArgs::parse(
                [
                    "--stt-model",
                    "/nonexistent/w",
                    "--tts-model",
                    "/nonexistent/t",
                ]
                .map(String::from),
            )
            .expect("invariant: valid args");
            let state = ServeState::new(&args);
            assert_eq!(state.audio_lanes_with(false), (false, false));
            let (lanes, workers) = spawn_lanes_with::<TcpStream>(&state, 1, false)
                .expect("invariant: no lane to start");
            assert!(lanes.stt.is_none() && lanes.tts.is_none() && workers.is_empty());
        }
    }

    #[test]
    fn audio_lanes_follow_configured_modalities() {
        let args = ServeArgs::parse(["--model", "alpha=/nonexistent/a"].map(String::from))
            .expect("invariant: valid args");
        assert_eq!(
            ServeState::new(&args).audio_lanes_with(true),
            (false, false)
        );
        #[cfg(all(feature = "stt", feature = "tts"))]
        {
            let args = ServeArgs::parse(
                [
                    "--stt-model",
                    "/nonexistent/w",
                    "--tts-model",
                    "/nonexistent/t",
                ]
                .map(String::from),
            )
            .expect("invariant: valid args");
            assert_eq!(ServeState::new(&args).audio_lanes_with(true), (true, true));
        }
    }

    #[cfg(feature = "denoise")]
    #[test]
    fn enhance_reaper_stops_when_front_is_dropped() {
        let front = Arc::new(Front::new(None, Vec::new()));
        let reaper = spawn_enhance_reaper(Arc::downgrade(&front)).expect("thread");
        drop(front);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !reaper.is_finished() {
            assert!(Instant::now() < deadline, "the thread survives Front");
            thread::sleep(Duration::from_millis(20));
        }
    }

    // Real loop: a job that arrives after the idle delay is served, the
    // loop is not left blocked by the unloading.
    #[test]
    fn next_job_serves_a_job_sent_after_the_idle_delay() {
        let _serial = super::super::reload::TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let args = super::super::args::ServeArgs::parse(
            ["--model", "a=/x/a", "--backend", "cpu"].map(String::from),
        )
        .expect("args");
        let mut state = ServeState::new(&args);
        super::super::reload::set_idle_unload_secs(1);
        let (tx, rx) = std::sync::mpsc::channel::<u8>();
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1500));
            tx.send(7).expect("invariant: receiver alive");
        });
        assert_eq!(next_job(&rx, &mut state), Some(7));
        super::super::reload::set_idle_unload_secs(0);
        sender.join().expect("invariant: sender");
    }

    #[test]
    fn idle_expiry_follows_the_injected_clock() {
        let t0 = Instant::now();
        let at = |secs| t0 + Duration::from_secs(secs);
        assert!(!idle_expired(t0, at(1000), 0), "0 = disabled");
        assert!(!idle_expired(t0, at(59), 60));
        assert!(idle_expired(t0, at(60), 60));
        assert!(!idle_expired(at(10), t0, 5), "clock going backwards");
    }

    #[test]
    fn engine_panic_is_contained_and_engine_stays_usable() {
        let args = ServeArgs::parse(["--model", "a=/x/a", "--backend", "cpu"].map(String::from))
            .expect("invariant: valid arguments");
        let mut state = ServeState::new(&args);
        assert!(!guarded(&mut state, |_| panic!("injected panic")));
        let status = state.status();
        assert!(!status.admin_snapshot("exact").active);
        assert!(guarded(&mut state, |_| {
            assert!(status.admin_snapshot("exact").active);
        }));
        assert!(!status.admin_snapshot("exact").active);
    }

    #[test]
    fn no_second_response_after_a_started_one() {
        let mut out = Vec::new();
        let mut sent = Sent::new(&mut out);
        sent.reply_500();
        assert!(String::from_utf8_lossy(&out).starts_with("HTTP/1.1 500"));
        let mut out = Vec::new();
        let mut sent = Sent::new(&mut out);
        sent.write_all(b"HTTP/1.1 200 OK\r\n")
            .expect("invariant: Vec");
        sent.reply_500();
        assert_eq!(out, b"HTTP/1.1 200 OK\r\n");
    }

    #[test]
    #[cfg(not(feature = "denoise"))]
    fn enhance_without_feature_rejects_before_upload_or_queueing() {
        let (dispatcher, queue) = dispatcher_with(Some("secret"), 2, 0, 0);
        for framing in ["Content-Length: 99999999999", "Transfer-Encoding: chunked"] {
            for (authorization, status) in [("", 401), ("Authorization: Bearer secret\r\n", 501)] {
                let raw = format!(
                    "POST /v1/audio/enhance?stream=true HTTP/1.1\r\n{authorization}{framing}\r\n\r\n"
                );
                let reply = response(connect(&dispatcher, raw.as_bytes()));
                assert!(reply.starts_with(&format!("HTTP/1.1 {status}")), "{reply}");
                if status == 501 {
                    assert!(reply.contains("--features denoise"), "{reply}");
                }
                settle(&dispatcher);
                assert!(queue.try_recv().is_err());
                assert_eq!(dispatcher.inflight_bytes.load(Ordering::Acquire), 0);
            }
        }
    }

    /// The batch takes the items of the same model in order, under the
    /// cap; the others stay in the local queue in their order.
    #[test]
    fn take_batch_keeps_set_aside_jobs_in_order() {
        let mut pending: VecDeque<(u32, Option<&str>)> = [
            (1, Some("a")),
            (2, Some("b")),
            (3, None),
            (4, Some("a")),
            (5, Some("a")),
            (6, Some("b")),
        ]
        .into_iter()
        .collect();

        let model_a = |item: (u32, Option<&'static str>)| {
            if item.1 == Some("a") {
                Ok(item)
            } else {
                Err(item)
            }
        };
        let taken = take_batch(&mut pending, 2, model_a);

        assert_eq!(taken.iter().map(|item| item.0).collect::<Vec<_>>(), [1, 4]);
        assert_eq!(
            pending.iter().map(|item| item.0).collect::<Vec<_>>(),
            [2, 3, 5, 6]
        );
        assert!(take_batch(&mut pending, 0, model_a).is_empty());
        assert_eq!(pending.len(), 4);
    }

    #[test]
    fn drain_queue_stops_at_cap_without_blocking() {
        let (tx, rx) = sync_channel(8);
        for job in 0..5 {
            tx.send(job).expect("invariant: queue open");
        }
        let mut pending = VecDeque::from([100]);

        drain_queue(&rx, &mut pending, 3, |job| job);

        assert_eq!(pending, [100, 0, 1]);
        // Queue empty but open: yields instead of waiting.
        drain_queue(&rx, &mut pending, 10, |job| job);
        assert_eq!(pending, [100, 0, 1, 2, 3, 4]);
    }

    /// Batches enabled on a model that cannot be loaded: each eligible job falls
    /// back to the solo path and gets its reply, none is lost.
    #[test]
    fn batching_engine_answers_every_job_when_model_not_batchable() {
        let args = ServeArgs::parse(["--model".to_string(), "alpha=/nonexistent/a".to_string()])
            .expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let (tx, rx) = sync_channel(4);
        let body = br#"{"model":"alpha","messages":[],"stream":true}"#;
        let raw = [
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .as_bytes(),
            body,
        ]
        .concat();
        let mut clients = Vec::new();
        for _ in 0..3 {
            let (client, server) = tcp_pair();
            let mut cursor = std::io::Cursor::new(raw.clone());
            let request = super::super::http::read_request(
                &mut cursor,
                Instant::now() + Duration::from_secs(5),
            )
            .expect("invariant: request readable")
            .expect("invariant: request present");
            let counter = Arc::new(AtomicUsize::new(0));
            tx.send(Job::Http(HttpJob {
                request,
                stream: server,
                _bytes: Reservation::acquire(&counter, 0, 1).expect("invariant: empty reservation"),
                waiting: Reservation::acquire(&counter, 0, 1)
                    .expect("invariant: empty reservation"),
                turn: None,
            }))
            .expect("invariant: queue open");
            clients.push(client);
        }
        drop(tx);

        run_engine(&rx, &mut state, 8);

        for client in clients {
            let answer = response(client);
            assert!(answer.starts_with("HTTP/1.1 "), "reply missing: {answer}");
            assert!(!answer.starts_with("HTTP/1.1 200"));
        }
    }

    /// `--engines 3`: the secondary engines and the main one drain the same
    /// queue, each job gets its reply.
    #[test]
    fn engines_share_the_queue_and_answer_every_job() {
        let args = ServeArgs::parse(
            ["--model", "alpha=/nonexistent/a", "--engines", "3"].map(String::from),
        )
        .expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        assert_eq!(state.engines(), 3);
        let (tx, rx) = sync_channel(8);
        let body = br#"{"model":"alpha","messages":[]}"#;
        let raw = [
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .as_bytes(),
            body,
        ]
        .concat();
        let mut clients = Vec::new();
        for _ in 0..6 {
            let (client, server) = tcp_pair();
            let mut cursor = std::io::Cursor::new(raw.clone());
            let request = super::super::http::read_request(
                &mut cursor,
                Instant::now() + Duration::from_secs(5),
            )
            .expect("invariant: request readable")
            .expect("invariant: request present");
            let counter = Arc::new(AtomicUsize::new(0));
            tx.send(Job::Http(HttpJob {
                request,
                stream: server,
                _bytes: Reservation::acquire(&counter, 0, 1).expect("invariant: empty reservation"),
                waiting: Reservation::acquire(&counter, 0, 1)
                    .expect("invariant: empty reservation"),
                turn: None,
            }))
            .expect("invariant: queue open");
            clients.push(client);
        }
        drop(tx);
        let queue = Arc::new(SharedJobs::new(rx, state.stt_order()));
        for engine in 1..state.engines() {
            spawn_engine(
                format!("engine-{engine}"),
                state.engine_seed(engine),
                Arc::clone(&queue),
            )
            .expect("invariant: engine thread started");
        }
        run_engine(&*queue, &mut state, 1);

        for client in clients {
            let answer = response(client);
            assert!(answer.starts_with("HTTP/1.1 "), "reply missing: {answer}");
            assert!(!answer.starts_with("HTTP/1.1 200"));
        }
    }

    #[test]
    fn health_answers_while_engine_busy_and_client_slow() {
        let (dispatcher, rx) = dispatcher(4, 1);
        let _queued = connect(&dispatcher, CHAT);
        let _slow = connect(&dispatcher, b"GET /hea");

        let health = response(connect(&dispatcher, HEALTH));

        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains(r#""status":"ok""#));
        let Ok(Job::Http(job)) = rx.recv_timeout(Duration::from_secs(5)) else {
            panic!("invariant: chat in engine queue");
        };
        assert_eq!(job.request.route(), "/v1/chat/completions");
    }

    #[test]
    fn oversized_body_is_rejected_before_reading_with_route_envelope() {
        let (dispatcher, rx) = dispatcher(2, 1);
        for route in [
            "/v1/messages",
            "/v1/messages?test=1",
            "/v1/chat/completions",
        ] {
            let raw = format!("POST {route} HTTP/1.1\r\nContent-Length: 16777217\r\n\r\n");
            let reply = response(connect(&dispatcher, raw.as_bytes()));
            settle(&dispatcher);
            assert!(reply.starts_with("HTTP/1.1 400 Bad Request"));
            let body = json_body(&reply);
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert!(body["error"]["message"]
                .as_str()
                .is_some_and(|s| s.contains("body too large")));
            assert_eq!(
                body.get("type").is_some(),
                route.starts_with("/v1/messages")
            );
            if route.starts_with("/v1/messages") {
                assert_eq!(body["type"], "error");
            }
        }
        settle(&dispatcher);
        assert!(rx.try_recv().is_err());
        assert_eq!(dispatcher.inflight_bytes.load(Ordering::Acquire), 0);
    }

    #[test]
    fn model_lookup_uses_registry_and_auth_without_engine() {
        let _serial = super::super::reload::TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (dispatcher, rx) = dispatcher_with(Some("test-key"), 2, usize::MAX, 1);
        for (path, authorized, status) in [
            ("/v1/models/alpha", false, 401),
            ("/v1/models/missing", false, 401),
            ("/v1/models/alpha", true, 200),
            ("/v1/models/alpha?detail=1", true, 200),
            ("/v1/models/missing", true, 404),
            ("/v1/models/alpha/suffix", true, 404),
            ("/v1/models/", true, 404),
        ] {
            let auth = if authorized {
                "Authorization: Bearer test-key\r\n"
            } else {
                ""
            };
            let raw = format!("GET {path} HTTP/1.1\r\n{auth}\r\n");
            let reply = response(connect(&dispatcher, raw.as_bytes()));
            // The socket closes before the thread releases its slot: without
            // waiting, the next request can exceed max_connections.
            settle(&dispatcher);
            assert!(reply.starts_with(&format!("HTTP/1.1 {status} ")), "{reply}");
            let body = json_body(&reply);
            if status == 200 {
                assert_eq!(body["id"], "alpha");
                assert_eq!(body["object"], "model");
                assert!(body["created"].is_u64());
                assert!(body["owned_by"].as_str().is_some_and(|s| !s.is_empty()));
            } else if status == 404 {
                assert_eq!(body["error"]["code"], "model_not_found");
                assert_eq!(body["error"]["type"], "invalid_request_error");
                assert_eq!(body["error"]["param"], "model");
                assert!(body.get("type").is_none());
            }
        }
        settle(&dispatcher);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn models_served_by_connection_thread() {
        let (dispatcher, _rx) = dispatcher(4, 1);

        let models = response(connect(&dispatcher, b"GET /v1/models HTTP/1.1\r\n\r\n"));

        assert!(models.starts_with("HTTP/1.1 200 OK"));
        assert!(models.contains(r#""id":"alpha""#));
    }

    #[test]
    fn full_queue_returns_503() {
        let (dispatcher, _rx) = dispatcher(4, 1);
        let first = connect(&dispatcher, CHAT);
        // The queue is full once the first job is queued.
        settle(&dispatcher);

        let second = response(connect(&dispatcher, CHAT));

        assert!(second.starts_with("HTTP/1.1 503 Service Unavailable"));
        assert!(second.contains("inference queue full"));
        drop(first);
    }

    #[test]
    fn full_queue_on_messages_uses_anthropic_shape() {
        let (dispatcher, _rx) = dispatcher(4, 1);
        let messages = b"POST /v1/messages HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}";
        let _first = connect(&dispatcher, messages);
        settle(&dispatcher);

        let second = response(connect(&dispatcher, messages));

        assert!(second.starts_with("HTTP/1.1 503 Service Unavailable"));
        let value = json_body(&second);
        assert_eq!(value["type"], "error");
        assert_eq!(value["error"]["type"], "api_error");
        assert!(value["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("inference queue full")));
    }

    #[test]
    fn admin_refuses_tcp_even_with_a_valid_bearer() {
        let (mut dispatcher, rx) = dispatcher_with(Some("test"), 4, usize::MAX, 1);
        let requests = [
            "GET /admin/status HTTP/1.1\r\nAuthorization: Bearer test\r\n\r\n",
            "GET /metrics HTTP/1.1\r\nAuthorization: Bearer test\r\n\r\n",
            "POST /admin/menu HTTP/1.1\r\nAuthorization: Bearer test\r\nContent-Length: 0\r\n\r\n",
            "POST /admin/gpu_share HTTP/1.1\r\nAuthorization: Bearer test\r\nContent-Length: 12\r\n\r\n{\"value\":25}",
        ];
        for request in requests {
            assert!(response(connect(&dispatcher, request.as_bytes())).starts_with("HTTP/1.1 404"));
        }
        settle(&dispatcher);
        // Even a misconfigured TCP front cannot grant the Unix capability.
        let mut front = Front::new(Some("test".into()), Vec::new());
        front.admin_profile = Some("exact");
        dispatcher.front = Arc::new(front);
        for request in requests {
            assert!(response(connect(&dispatcher, request.as_bytes())).starts_with("HTTP/1.1 403"));
        }
        assert!(rx.try_recv().is_err());
    }

    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    #[test]
    fn admin_unix_validates_share_and_bypasses_the_engine() {
        use std::os::unix::net::UnixListener;
        // A preinitialized global pool would hide an accidental build_global on POST.
        const CHILD: &str = "SARAGOSSA_TEST_ADMIN_COLD_RAYON";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(
                std::env::current_exe().expect("invariant: test binary"),
            )
            .args([
                "--exact",
                "serve::dispatch::tests::admin_unix_validates_share_and_bypasses_the_engine",
            ])
            .env(CHILD, "1")
            .output()
            .expect("invariant: isolated admin test");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let (template, _) = dispatcher(8, 1);
        let (jobs, rx) = sync_channel(1);
        let mut dispatcher = Dispatcher {
            front: template.front,
            jobs,
            lanes: Lanes::none(),
            connections: template.connections,
            inflight_bytes: template.inflight_bytes,
            waiting: template.waiting,
            limits: template.limits,
        };
        let directory = tempfile::tempdir().expect("invariant: temp directory");
        let path = directory.path().join("admin.sock");
        let listener = UnixListener::bind(&path).expect("invariant: test socket");
        let exchange = |dispatcher: &Dispatcher<UnixStream>, raw: &str| {
            let mut client = UnixStream::connect(&path).expect("invariant: local connection");
            client
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("invariant: timeout");
            let (server, _) = listener.accept().expect("invariant: connected");
            client
                .write_all(raw.as_bytes())
                .expect("invariant: write request");
            dispatcher.dispatch(server);
            let mut reply = String::new();
            client
                .read_to_string(&mut reply)
                .expect("invariant: local reply");
            reply
        };
        let probe = |dispatcher: &Dispatcher<UnixStream>| {
            exchange(dispatcher, "GET /admin/status HTTP/1.1\r\n\r\n")
        };
        let scrape = |dispatcher: &Dispatcher<UnixStream>| {
            exchange(dispatcher, "GET /metrics HTTP/1.1\r\n\r\n")
        };
        assert!(probe(&dispatcher).starts_with("HTTP/1.1 404"));
        assert!(scrape(&dispatcher).starts_with("HTTP/1.1 404"));
        let args = ServeArgs::parse(["--model", "a=/x/a", "--backend", "cpu"].map(String::from))
            .expect("invariant: valid arguments");
        let mut state = ServeState::new(&args);
        let mut front = Front::new(None, Vec::new());
        front.admin_profile = Some("low-mem");
        front.waiting = dispatcher.waiting.clone();
        front.status = state.status();
        dispatcher.front = Arc::new(front);
        let original = super::super::auto_yield::shares().0;
        let post = |body: &str, length: usize| {
            exchange(
                &dispatcher,
                &format!(
                    "POST /admin/gpu_share HTTP/1.1\r\nContent-Length: {length}\r\n\r\n{body}"
                ),
            )
        };
        let reply = probe(&dispatcher);
        assert_eq!(json_body(&reply)["profile"], "low-mem", "{reply}");
        assert!(exchange(
            &dispatcher,
            "GET /metrics HTTP/1.1\r\nContent-Length: 129\r\n\r\n"
        )
        .starts_with("HTTP/1.1 413"));
        for body in [
            r#"{"value":9}"#,
            r#"{"value":101}"#,
            r#"{"value":50.5}"#,
            r#"{"value":50,"extra":1}"#,
        ] {
            assert!(post(body, body.len()).starts_with("HTTP/1.1 400"));
        }
        for length in [129, 16 * 1024 * 1024 + 1] {
            assert!(post("", length).starts_with("HTTP/1.1 413 Payload Too Large"));
        }
        // Leave bytes queued beyond the header reader's first chunk.
        let oversized = " ".repeat(4096);
        assert!(post(&oversized, oversized.len()).starts_with("HTTP/1.1 413 Payload Too Large"));
        assert_eq!(super::super::auto_yield::shares().0, original);

        let (mut client, server) = UnixStream::pair().expect("invariant: local socket pair");
        client.write_all(CHAT).expect("invariant: queue a chat job");
        dispatcher.dispatch(server);
        settle(&dispatcher);
        assert_eq!(dispatcher.waiting.load(Ordering::Acquire), 1);
        let set_share = |share| {
            let body = format!(r#"{{"value":{share}}}"#);
            let reply = post(&body, body.len());
            assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
            assert_eq!(json_body(&reply)["gpu_share"]["requested"], share);
        };
        assert!(guarded(&mut state, |_| {
            let reply = probe(&dispatcher);
            assert_eq!(json_body(&reply)["active"], true, "{reply}");
            set_share(25);
            let metrics = scrape(&dispatcher);
            assert!(metrics.contains("Content-Type: text/plain; version=0.0.4"));
            for line in [
                "saragossa_active_requests 1",
                "saragossa_queued_requests 1",
                "saragossa_gpu_share_requested_percent 25",
            ] {
                assert!(metrics.lines().any(|l| l == line), "{metrics}");
            }
            // Simulate the power regulator without a device or a sensor thread.
            saragossa::runtime_flags::set_power_share(20);
            set_share(100);
            let status = json_body(&probe(&dispatcher));
            assert_eq!(status["gpu_share"]["effective"], 20);
            assert!(scrape(&dispatcher).contains("saragossa_gpu_share_effective_percent 20\n"));
            saragossa::runtime_flags::set_power_share(100);
            assert_eq!(
                json_body(&probe(&dispatcher))["gpu_share"]["effective"],
                100
            );
        }));
        assert_eq!(json_body(&probe(&dispatcher))["active"], false);
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build_global()
            .expect("invariant: the admin route left Rayon uninitialized");
        let threads = rayon::current_num_threads();
        for share in [25, 100, 10, 50, original] {
            set_share(share);
            assert_eq!(rayon::current_num_threads(), threads);
        }
        assert_eq!(
            http_route(rx.try_recv().expect("invariant: chat job")),
            "/v1/chat/completions"
        );
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn bearer_rejected_before_reading_body() {
        let (dispatcher, rx) = dispatcher_with(Some("secret"), 4, usize::MAX, 1);
        // Body announced but never sent: reading before auth would wait for the
        // deadline (5 s) instead of answering 401.
        let head = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 16000000\r\n\r\n";
        let started = Instant::now();

        let openai = response(connect(&dispatcher, head));
        let anthropic = response(connect(
            &dispatcher,
            b"POST /v1/messages HTTP/1.1\r\nContent-Length: 16000000\r\n\r\n",
        ));

        assert!(started.elapsed() < Duration::from_secs(4));
        assert!(openai.starts_with("HTTP/1.1 401 Unauthorized"));
        assert!(openai.contains("bearer authentication required"));
        assert_eq!(json_body(&anthropic)["type"], "error");
        assert_eq!(
            json_body(&anthropic)["error"]["type"],
            "authentication_error"
        );
        assert_eq!(dispatcher.inflight_bytes.load(Ordering::Acquire), 0);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn bearer_authorized_request_reaches_engine() {
        let (dispatcher, rx) = dispatcher_with(Some("secret"), 4, usize::MAX, 1);
        let client = connect(&dispatcher, b"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer secret\r\nContent-Length: 2\r\n\r\n{}");
        let Ok(Job::Http(mut job)) = rx.recv_timeout(Duration::from_secs(5)) else {
            panic!("invariant: authenticated request queued");
        };
        assert_eq!(job.request.route(), "/v1/chat/completions");
        send_error(&mut job.stream, 503, "synthetic engine busy")
            .expect("invariant: synthetic reply");
        drop(job);
        assert!(response(client).starts_with("HTTP/1.1 503"));
    }

    #[cfg(unix)]
    #[test]
    fn unix_transport_still_dispatches_health() {
        let (template, _) = dispatcher(4, 1);
        let (jobs, _rx) = sync_channel(1);
        let dispatcher = Dispatcher {
            front: template.front,
            jobs,
            lanes: Lanes::none(),
            connections: template.connections,
            inflight_bytes: template.inflight_bytes,
            waiting: template.waiting,
            limits: template.limits,
        };
        let (mut client, server) = UnixStream::pair().expect("invariant: local Unix pair");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("invariant: client timeout");
        client.write_all(HEALTH).expect("invariant: health request");
        dispatcher.dispatch(server);
        let mut answer = String::new();
        client
            .read_to_string(&mut answer)
            .expect("invariant: Unix reply");
        assert!(answer.starts_with("HTTP/1.1 200 OK"));
    }

    #[test]
    fn inflight_bytes_budget_returns_503() {
        let (dispatcher, rx) = dispatcher_with(None, 4, 3, 4);
        let _first = connect(&dispatcher, CHAT);
        settle(&dispatcher);

        let second = response(connect(&dispatcher, CHAT));

        assert!(second.starts_with("HTTP/1.1 503 Service Unavailable"));
        assert!(second.contains("budget"));
        assert_eq!(dispatcher.inflight_bytes.load(Ordering::Acquire), 2);
        drop(rx.recv().expect("invariant: first job queued"));
        assert_eq!(dispatcher.inflight_bytes.load(Ordering::Acquire), 0);
    }

    /// An internal job goes through the common queue; stale on pickup, it is
    /// ignored; the full queue refuses without blocking; the waiting slot is released.
    #[test]
    fn internal_jobs_skip_stale_turns_and_respect_the_queue() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let (dispatcher, rx) = dispatcher(4, 2);
        // TTS lane only: a TTS job goes there, an STT job falls back on the engine.
        let (tts, tts_rx) = sync_channel(2);
        let connection = Connection {
            front: Arc::clone(&dispatcher.front),
            jobs: dispatcher.jobs.clone(),
            inflight_bytes: Arc::clone(&dispatcher.inflight_bytes),
            waiting: Arc::clone(&dispatcher.waiting),
            limits: Arc::clone(&dispatcher.limits),
            lanes: Lanes {
                stt: None,
                tts: Some(tts),
            },
        };
        let turns = super::super::cancel::Turns::default();
        let ran = Arc::new(AtomicUsize::new(0));
        let work = |tag: usize| -> EngineWork {
            let ran = Arc::clone(&ran);
            Box::new(move |_state: &mut ServeState| {
                ran.fetch_add(tag, Ordering::AcqRel);
            })
        };
        assert!(connection.submit(turns.token(), Lane::Tts, work(1000)));
        drop(tts_rx.try_recv().expect("invariant: TTS job on its lane"));
        assert!(connection.submit(turns.token(), Lane::Stt, work(1)));
        turns.cancel();
        assert!(connection.submit(turns.token(), Lane::Main, work(10)));
        assert!(
            !connection.submit(turns.token(), Lane::Main, work(100)),
            "queue full"
        );
        run_job(rx.recv().expect("invariant: stale job"), &mut state);
        run_job(rx.recv().expect("invariant: current job"), &mut state);
        assert_eq!(ran.load(Ordering::Acquire), 10);
        assert_eq!(dispatcher.waiting.load(Ordering::Acquire), 0);
    }

    #[test]
    fn engine_serves_half_closed_client() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let (dispatcher, rx) = dispatcher(4, 2);
        let client = connect(&dispatcher, CHAT);
        settle(&dispatcher);
        // Half-close: the request is sent, the client is still listening.
        client
            .shutdown(std::net::Shutdown::Write)
            .expect("invariant: local half-close");

        run_job(rx.recv().expect("invariant: job queued"), &mut state);

        assert!(response(client).starts_with("HTTP/1.1 400"));
    }

    #[test]
    fn connection_cap_returns_503_without_reading() {
        let (dispatcher, _rx) = dispatcher(1, 1);
        let _slow = connect(&dispatcher, b"");

        let rejected = response(connect(&dispatcher, b""));

        assert!(rejected.starts_with("HTTP/1.1 503 Service Unavailable"));
        assert!(rejected.contains("too many simultaneous connections"));
    }

    #[test]
    fn engine_runs_jobs_on_calling_thread() {
        let args = ServeArgs::parse(["--model".to_string(), "alpha=/nonexistent/a".to_string()])
            .expect("invariant: valid args");
        let mut state = ServeState::new(&args);
        let (mut client, server) = tcp_pair();
        // Model loading fails, but goes through the guard first.
        let body = br#"{"model":"alpha","messages":[]}"#;
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        client
            .write_all(&[raw.as_bytes(), body].concat())
            .expect("invariant: client write");
        let front = Front::new(None, state.model_ids());

        // The accept returns after one connection: the engine loop handles
        // the job on this thread (the debug guard of ServeState checks it) then
        // stops when no sender is alive anymore.
        serve(
            &mut state,
            front,
            Duration::from_secs(5),
            move |dispatcher| dispatcher.accept_all(std::iter::once(Ok(server)), "test"),
        )
        .expect("invariant: clean stop when the accept ends");

        let mut response = String::new();
        client
            .read_to_string(&mut response)
            .expect("invariant: engine reply");
        assert!(response.starts_with("HTTP/1.1 "));
        assert!(!response.starts_with("HTTP/1.1 200"));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "engine thread")]
    fn decoder_call_off_engine_thread_is_caught() {
        let args = ServeArgs::parse(["--model".to_string(), "alpha=/nonexistent/a".to_string()])
            .expect("invariant: valid args");
        let state = ServeState::new(&args);

        let outcome = thread::spawn(move || {
            let mut state = state;
            let _ = state.preload();
        })
        .join();

        if let Err(panic) = outcome {
            std::panic::resume_unwind(panic);
        }
    }
}
