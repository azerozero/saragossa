//! Concurrence d'E/S de `saragossa serve`.
//!
//! Un thread d'accept confie chaque connexion à un thread de connexion qui lit
//! la requête et sert les routes statiques (`/health`, `/v1/models`). Le reste
//! part dans une file bornée vers le thread moteur, seul propriétaire de
//! [`ServeState`] : l'inférence reste sérielle, seules les E/S sont parallèles,
//! sauf les lots opt-in (`SARAGOSSA_SERVE_BATCH=1`, voir [`run_engine`]) qui
//! décodent ensemble plusieurs requêtes chat streamées greedy, et les moteurs
//! opt-in (`--engines N`) qui prennent chacun le job suivant de la même file.
//!
//! Voies audio : avec `--stt-model`/`--diar-model` ou `--tts-model`, STT
//! (transcriptions, diarisation) et TTS ont chacune leur thread moteur et leur
//! file ; une synthèse longue ne retarde ni une transcription ni le chat.
//! Chaque voie reste sérielle pour sa modalité (FIFO), seule à toucher ses
//! poids : les caches portés par les poids restent sûrs.
//! `SARAGOSSA_SERVE_AUDIO_LANES=0` rétablit le moteur sériel unique.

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

/// Contexte figé au démarrage, lu par les threads de connexion sans toucher à
/// l'état moteur.
pub(super) struct Front {
    pub(super) api_key: Option<String>,
    pub(super) model_ids: Vec<String>,
    /// Magasin `/v1/responses`, commun avec les moteurs.
    pub(super) responses: Arc<super::responses::store::ResponseStore>,
    #[cfg(feature = "denoise")]
    pub(super) enhance: super::enhance::EnhanceService,
}

impl Front {
    pub(super) fn new(api_key: Option<String>, model_ids: Vec<String>) -> Self {
        Self {
            api_key,
            model_ids,
            responses: Arc::default(),
            #[cfg(feature = "denoise")]
            enhance: super::enhance::EnhanceService::new(None),
        }
    }
}

/// Socket servie : TCP ou Unix.
pub(super) trait ServeStream: Read + Write + Send + 'static {
    /// Applique les timeouts de lecture et d'écriture.
    fn configure(&self, read_timeout: Duration) -> ServeResult<()>;

    /// Second descripteur de la même socket, pour le lecteur d'une session
    /// longue (`/v1/realtime`).
    fn try_clone_stream(&self) -> io::Result<Self>
    where
        Self: Sized;

    /// Ferme la socket dans les deux sens, ce qui réveille un lecteur bloqué.
    fn shutdown_stream(&self);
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
}

#[cfg(unix)]
impl ServeStream for UnixStream {
    fn configure(&self, read_timeout: Duration) -> ServeResult<()> {
        configure_unix_stream(self, read_timeout)
    }

    fn try_clone_stream(&self) -> io::Result<Self> {
        self.try_clone()
    }

    fn shutdown_stream(&self) {
        let _ = self.shutdown(std::net::Shutdown::Both);
    }
}

/// Travail en attente du thread moteur : une requête HTTP avec sa socket, ou
/// un job interne d'une session longue (WebSocket realtime), sans socket.
enum Job<S> {
    Http(HttpJob<S>),
    Internal(InternalJob),
}

/// Requête lue, en attente du thread moteur avec la socket de sa réponse. La
/// réservation d'octets suit le corps jusqu'à la fin du traitement ; la place
/// d'attente est rendue quand le moteur prend le job.
struct HttpJob<S> {
    request: HttpRequest,
    stream: S,
    _bytes: Reservation,
    waiting: Reservation,
    /// Tour d'un morceau STT streamé, émis à la prise dans une file commune.
    turn: Option<SttTicket>,
}

impl<S> HttpJob<S> {
    /// Prise par le moteur : rend la place d'attente ; la réservation
    /// d'octets et le tour STT suivent le traitement.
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

/// Travail confié au moteur par une session : il reçoit `ServeState` et rend
/// ses résultats par ses propres canaux.
pub(super) type EngineWork = Box<dyn FnOnce(&mut ServeState) + Send>;

/// Job interne : ignoré à la prise si son tour est périmé.
pub(super) struct InternalJob {
    token: TurnToken,
    work: EngineWork,
    waiting: Reservation,
}

/// Plafonds de la façade d'E/S.
struct Limits {
    max_connections: usize,
    max_inflight_bytes: usize,
    /// Jobs en attente du moteur, canal et file locale des lots confondus.
    queue_depth: usize,
    read_timeout: Duration,
}

/// Distribue les connexions acceptées vers des threads de connexion plafonnés.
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
    /// Accepte jusqu'à l'erreur du listener, fatale comme avant.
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

    /// Ne bloque jamais l'accept : au-delà du plafond, 503 immédiat.
    fn dispatch(&self, mut stream: S) {
        if let Err(error) = stream.configure(super::reload::read_timeout(self.limits.read_timeout))
        {
            eprintln!("saragossa serve request error: {error}");
            return;
        }
        let Some(slot) = Reservation::acquire(&self.connections, 1, self.limits.max_connections)
        else {
            // NOTE: la requête n'est pas lue, sa route est inconnue : erreur au
            // format OpenAI. Un client TCP qui a déjà écrit peut recevoir un
            // RST au lieu du 503, acceptable en surcharge.
            let _ = send_error(&mut stream, 503, "trop de connexions simultanées");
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
                // NOTE: rendu au drop, y compris si ce thread panique ; la
                // panique ne coûte que cette connexion.
                let _slot = slot;
                if let Err(error) = connection.handle(stream) {
                    eprintln!("saragossa serve request error: {error}");
                }
            });
        // NOTE: un échec de spawn rend la fermeture, donc le slot et la socket.
        if let Err(error) = spawned {
            eprintln!("saragossa serve request error: thread de connexion: {error}");
        }
    }
}

/// Sert les connexions : accept dans un thread dédié, inférence sur le thread
/// appelant, qui doit être celui qui a construit `state`.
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
    let front = Front {
        responses: state.responses(),
        #[cfg(feature = "denoise")]
        enhance: super::enhance::EnhanceService::new(state.audio_mut().enhance_path()),
        ..front
    };
    let queue_depth = serve_queue_depth();
    let (jobs, queue) = sync_channel(queue_depth);
    let (lanes, lane_workers) = spawn_lanes(state, queue_depth)?;
    if !lane_workers.is_empty() {
        state.serve_evictions_here();
    }
    let dispatcher = Dispatcher {
        front: Arc::new(front),
        jobs,
        lanes,
        connections: Arc::new(AtomicUsize::new(0)),
        inflight_bytes: Arc::new(AtomicUsize::new(0)),
        waiting: Arc::new(AtomicUsize::new(0)),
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
    // NOTE: thread détaché plutôt que scope : une panique moteur doit tuer le
    // process comme avant, pas attendre un accept qui ne finit jamais.
    let acceptor = thread::Builder::new()
        .name("saragossa-serve-accept".to_string())
        .spawn(move || accept(dispatcher))
        .map_err(|e| ServeError::io("thread d'accept", e))?;
    // La boucle s'arrête quand l'accept et toutes les connexions ont lâché
    // leur émetteur.
    let engines = state.engines();
    // ponytail: lots coupés à plusieurs moteurs (`drain_queue` d'un moteur
    // viderait la file commune dans sa file locale) ; drainer au plus sa part
    // si lots et moteurs doivent se combiner.
    let max_streams = if serve_batch_enabled() && engines == 1 {
        serve_max_streams()
    } else {
        1
    };
    #[cfg(unix)]
    if super::relay::await_predecessor() {
        if let Err(error) = state.preload() {
            // NOTE: le parent est parti ; refuser de servir couperait le
            // service, les requêtes rechargent alors à la demande.
            eprintln!("saragossa serve relais: préchargement différé échoué: {error}");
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
        eprintln!("saragossa serve engines={engines} (poids partagés)");
        run_engine(&*queue, state, max_streams);
        // File fermée : les autres moteurs finissent leur job en cours.
        for worker in workers {
            let _ = worker.join();
        }
    }
    // Les voies audio finissent leur file, fermée avec celle du moteur.
    for worker in lane_workers {
        let _ = worker.join();
    }
    acceptor
        .join()
        .map_err(|_| ServeError::io("thread d'accept", io::Error::other("panique")))?
}

/// Voie d'un job : moteur principal (LLM, embeddings…) ou voie audio dédiée.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lane {
    Main,
    Stt,
    Tts,
}

impl Route {
    /// Voie de la route.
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

/// Files des voies audio ; `None` : la modalité part au moteur principal.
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

    /// File de `request` : sa voie audio si elle existe, sinon `main`.
    fn pick<'a>(
        &'a self,
        request: &HttpRequest,
        main: &'a SyncSender<Job<S>>,
    ) -> &'a SyncSender<Job<S>> {
        self.pick_lane(request.endpoint().lane(), main)
    }

    /// File de `lane` si elle existe (kill-switch : aucune), sinon `main`.
    fn pick_lane<'a>(&'a self, lane: Lane, main: &'a SyncSender<Job<S>>) -> &'a SyncSender<Job<S>> {
        let lane = match lane {
            Lane::Stt => self.stt.as_ref(),
            Lane::Tts => self.tts.as_ref(),
            Lane::Main => None,
        };
        lane.unwrap_or(main)
    }
}

/// Lance une voie STT et une voie TTS pour les modalités configurées, chacune
/// avec sa file bornée et son `ServeState` (scratch Metal distinct).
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

/// `enabled = false` (kill-switch) : aucune voie, tout part au moteur principal.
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
        eprintln!("saragossa serve voie {name} dédiée");
    }
    Ok((lanes, workers))
}

/// Lance un moteur secondaire (ou une voie audio) sur son thread : son
/// `ServeState` y est construit (arènes et pools scratch sont par thread), ses
/// poids viennent du registre commun.
fn spawn_engine<S: ServeStream>(
    name: String,
    seed: super::state::EngineSeed,
    queue: impl JobQueue<Job<S>> + Send + 'static,
) -> ServeResult<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name(name.clone())
        .spawn(move || {
            // Une panique hors `guarded` (boucle, construction) abat le process,
            // comme sur le moteur principal.
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut state = seed.build();
                run_engine(&queue, &mut state, 1);
            }));
            if outcome.is_err() {
                eprintln!("saragossa serve panique de {name} hors requête, arrêt");
                std::process::exit(101);
            }
        })
        .map_err(|e| ServeError::io("thread moteur", e))
}

/// File de jobs vue d'un moteur : le récepteur seul (un moteur) ou partagé
/// sous verrou (plusieurs moteurs, chacun prend le job suivant).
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

/// File commune à plusieurs moteurs : chacun prend le job suivant sous verrou ;
/// un morceau STT streamé y reçoit son tour dans l'ordre d'arrivée.
///
/// ponytail: un seul moteur attend sur le canal, les autres sur le verrou,
/// leur maintenance (SIGHUP, inactivité) étant retardée d'autant ; un canal
/// MPMC si cette attente se voit en latence.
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

/// Décharge DFN3 après `serve.idle_unload_secs` sans flux enhance. Il est
/// servi hors du thread moteur (h2, webtransport) : `next_job` ne le voit pas.
/// Le thread s'arrête quand `Front` est libéré.
#[cfg(feature = "denoise")]
fn spawn_enhance_reaper(front: std::sync::Weak<Front>) -> ServeResult<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name("saragossa-serve-enhance-idle".to_string())
        .spawn(move || {
            while let Some(front) = front.upgrade() {
                let secs = super::reload::idle_unload_secs();
                if front.enhance.unload_idle(secs, Instant::now) {
                    eprintln!("saragossa serve unloaded enhance idle_secs={secs}");
                }
                drop(front);
                thread::sleep(Duration::from_millis(250));
            }
        })
        .map_err(|e| ServeError::io("thread d'inactivité enhance", e))
}

/// Job en attente du moteur, avec le modèle visé s'il est admissible à un
/// lot (`None` : chemin solo).
///
/// NOTE: seul l'identifiant du modèle est gardé, pas la requête décodée : la
/// file locale ne retient que le corps brut déjà compté dans le budget
/// d'octets. Le lot ré-analyse le corps au moment de servir.
enum Queued<S> {
    /// Requête admissible à un lot de `model`.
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

/// Boucle du thread moteur. Avec `max_streams > 1` (B2), un job chat éligible
/// réunit les jobs éligibles du même modèle déjà en file, sans attendre ; les
/// autres restent dans `pending`, dans leur ordre, pour les tours suivants.
///
/// NOTE: l'admission n'a lieu qu'entre deux générations ; un job arrivé
/// pendant un lot attend la fin de tout le lot.
#[allow(
    clippy::result_large_err,
    reason = "l'Err de take_batch rend le job déplacé à la file locale, rien n'est copié en plus"
)]
fn run_engine<S: ServeStream>(
    queue: &impl JobQueue<Job<S>>,
    state: &mut ServeState,
    max_streams: usize,
) {
    // Plafond `max_tokens` pour la validation d'admission, `None` sans lots.
    // NOTE: relu à chaque admission : un rechargement SIGHUP du plafond joue
    // aussi sur l'éligibilité ; un job déjà en file est validé au plafond courant.
    let batching = |state: &ServeState| (max_streams > 1).then(|| state.max_tokens_cap());
    // NOTE: les jobs de `pending` gardent leur place d'attente : canal et
    // file locale restent ensemble sous `SARAGOSSA_SERVE_QUEUE`.
    let pending_cap = serve_queue_depth();
    let mut pending: VecDeque<Queued<S>> = VecDeque::new();
    loop {
        apply_pending_models(state);
        let leader = match pending.pop_front() {
            Some(queued) => queued,
            None => match next_job(queue, state) {
                Some(job) => {
                    // Un SIGHUP appliqué par un autre moteur pendant l'attente
                    // vaut avant le routage de ce job.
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

/// Applique la liste de modèles d'un SIGHUP ; entre deux jobs seulement.
///
/// Le premier moteur libre prend la liste en attente ; les autres appliquent
/// la liste qu'il a publiée, au plus tard avant de router leur job suivant.
fn apply_pending_models(state: &mut ServeState) {
    let mut seen = state.models_generation();
    if let Some(models) = super::reload::sync_models(&mut seen) {
        state.set_models(&models);
    }
    state.set_models_generation(seen);
}

/// Attend le prochain job en regardant toutes les 250 ms si un SIGHUP a changé
/// les modèles ; `None` quand tous les émetteurs ont lâché.
///
/// Appelé seulement file vide et moteur libre : au bout de
/// `serve.idle_unload_secs` sans job, les modèles sont déchargés (une fois), et
/// le job suivant attend leur rechargement sur ce même thread.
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
                    // Un job arrivé depuis le timeout passe avant tout déchargement.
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

/// Le délai d'inactivité `secs` (0 : désactivé) est-il écoulé entre `since` et `now` ?
pub(super) fn idle_expired(since: Instant, now: Instant, secs: u64) -> bool {
    secs > 0 && now.saturating_duration_since(since) >= Duration::from_secs(secs)
}

/// Déplace sans bloquer les jobs déjà en file vers `pending`, jusqu'à `cap`.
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

/// Retire de `pending` au plus `max` éléments que `take` accepte (`Ok`),
/// dans l'ordre ; les autres (`Err`) y restent dans leur ordre.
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

/// Exécute un lot de jobs éligibles du même modèle.
fn run_batch<S: ServeStream>(batch: Vec<HttpJob<S>>, state: &mut ServeState) {
    let mut jobs: Vec<(S, HttpRequest, Reservation)> = batch
        .into_iter()
        .map(|job| {
            let (request, stream, bytes, _turn) = job.into_parts();
            (stream, request, bytes)
        })
        .collect();
    // Un lot ne réunit qu'un modèle : la classe du premier vaut pour tous.
    let _class = jobs
        .first()
        .and_then(|(_, request, _)| super::priority::hold(request));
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

/// Socket qui note si des octets de réponse sont déjà partis : après une
/// panique, un 500 ne peut plus s'ajouter à une réponse commencée (SSE comprise).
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

    /// Répond 500 si rien n'est parti ; sinon laisse la connexion se fermer au
    /// drop de la socket, le client voyant un flux interrompu.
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

const PANIC_MESSAGE: &str = "erreur interne du moteur, modèles rechargés à la prochaine requête";

/// Exécute `work` sur le thread moteur en contenant une panique : `false` si
/// elle a eu lieu. Les poids chargés sont alors abandonnés (rechargement
/// paresseux) car l'état GPU et décodeur est incertain ; le serveur reste vivant.
fn guarded(state: &mut ServeState, work: impl FnOnce(&mut ServeState)) -> bool {
    // NOTE: AssertUnwindSafe est sûr ici car l'état possiblement
    // incohérent est invalidé avant toute réutilisation.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mut *state)));
    if outcome.is_ok() {
        return true;
    }
    // Plusieurs moteurs : poids, executors et caches partagés restent vivants
    // chez les autres, verrous possiblement empoisonnés ; on ne les réutilise
    // pas, le process s'arrête (le superviseur relance).
    if state.engines() > 1 {
        eprintln!("saragossa serve panique d'un moteur à poids partagés, arrêt");
        std::process::exit(101);
    }
    eprintln!("saragossa serve panique du moteur contenue, modèles invalidés");
    // Un Drop qui paniquerait à son tour ne doit pas tuer le moteur.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| state.invalidate_models()));
    false
}

/// Exécute un job sur le thread moteur.
///
/// NOTE: un client parti pendant l'attente en file n'est pas détecté avant
/// l'exécution : une sonde de lecture confond fermeture complète et
/// demi-fermeture (`shutdown(Write)` après la requête, client toujours à
/// l'écoute), toutes deux vues comme EOF. En streaming, les premières
/// écritures SSE échouent vite (EPIPE) et coupent la génération.
fn run_job<S: ServeStream>(job: Job<S>, state: &mut ServeState) {
    let job = match job {
        Job::Http(job) => job,
        Job::Internal(job) => return run_internal(job, state),
    };
    let (request, mut stream, _bytes, turn) = job.into_parts();
    let _busy = state.lane_busy();
    state.set_stt_turn(turn);
    // Classe tenue jusqu'à la fin du job, panique contenue comprise.
    let _class = super::priority::hold(&request);
    let mut sent = Sent::new(&mut stream);
    let ok = guarded(state, |state| {
        if let Err(error) = handle_job(&mut sent, state, &request) {
            eprintln!("saragossa serve request error: {error}");
        }
    });
    // Le tour STT passe au morceau suivant, servi ou non.
    state.set_stt_turn(None);
    if !ok {
        sent.reply_500();
    }
}

/// Exécute un job interne, sauf si son tour est périmé à la prise. Une
/// panique est contenue comme pour une requête ; le job rend lui-même son
/// échec à sa session (garde au drop).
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
    // Session temps réel : le fond est bridé pendant le job, panique comprise.
    let _class = super::priority::hold_realtime();
    let _ = guarded(state, work);
}

/// Contexte d'un thread de connexion.
struct Connection<S> {
    front: Arc<Front>,
    jobs: SyncSender<Job<S>>,
    lanes: Lanes<S>,
    inflight_bytes: Arc<AtomicUsize>,
    waiting: Arc<AtomicUsize>,
    limits: Arc<Limits>,
}

impl<S: ServeStream> Connection<S> {
    /// Lit les headers, sert les routes statiques et le refus bearer avant de
    /// lire le corps, puis met en file sans bloquer.
    fn handle(&self, mut stream: S) -> ServeResult<()> {
        let deadline = Instant::now() + super::reload::read_timeout(self.limits.read_timeout);
        let Some((mut request, content_length)) =
            read_or_reject(&mut stream, |s| read_head(s, deadline))?
        else {
            return Ok(());
        };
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
                "modalité débruitage absente : recompiler avec --features denoise",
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
                "budget mémoire des requêtes en cours épuisé, réessayer",
            );
        };
        read_or_reject(&mut stream, |s| {
            read_body(s, &mut request, content_length, deadline)
        })?;
        let Some(waiting) = Reservation::acquire(&self.waiting, 1, self.limits.queue_depth) else {
            return send_route_error(
                &mut stream,
                &request,
                503,
                "file d'inférence pleine, réessayer",
            );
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
            Err(TrySendError::Full(job)) => (job, "file d'inférence pleine, réessayer"),
            Err(TrySendError::Disconnected(job)) => (job, "moteur d'inférence arrêté"),
        };
        match &mut job {
            Job::Http(job) => send_route_error(&mut job.stream, &job.request, 503, message),
            Job::Internal(_) => Ok(()),
        }
    }

    /// Met en file un job interne, compté dans `SARAGOSSA_SERVE_QUEUE`.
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

/// Part réservée d'un compteur plafonné (connexions, octets), rendue au drop.
pub(super) struct Reservation {
    counter: Arc<AtomicUsize>,
    amount: usize,
    // Horodatage repoussé à la libération, avant de rendre la part.
    released_at: Option<Arc<std::sync::Mutex<Instant>>>,
}

impl Reservation {
    pub(super) fn acquire(counter: &Arc<AtomicUsize>, amount: usize, max: usize) -> Option<Self> {
        // NOTE: boucle compare-exchange plutôt que `fetch_update`, déprécié au
        // profit de `try_update` absent de la MSRV 1.85.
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
    /// Date la libération dans `at` (au plus tard des dates vues).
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

    /// Route d'un job HTTP (vide pour un job interne).
    fn http_route<S>(job: Job<S>) -> String {
        match job {
            Job::Http(job) => job.request.route().to_string(),
            Job::Internal(_) => String::new(),
        }
    }

    /// Boucle locale synthétique : mêmes scénarios TCP sur chaque plateforme.
    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("invariant: listener TCP local");
        let client = TcpStream::connect(listener.local_addr().expect("invariant: adresse locale"))
            .expect("invariant: connexion TCP locale");
        let (server, _) = listener.accept().expect("invariant: connexion acceptée");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("invariant: timeout client");
        client
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("invariant: timeout client");
        server
            .configure(Duration::from_secs(5))
            .expect("invariant: timeout serveur");
        (client, server)
    }

    /// Dispatcher de test ; la file n'est jamais vidée, comme un moteur
    /// occupé par une génération longue.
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

    /// Attend que tous les threads de connexion aient rendu la main.
    fn settle(dispatcher: &Dispatcher<TcpStream>) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while dispatcher.connections.load(Ordering::Acquire) > 0 {
            assert!(Instant::now() < deadline, "threads de connexion bloqués");
            thread::yield_now();
        }
    }

    fn json_body(response: &str) -> serde_json::Value {
        let (_, body) = response
            .split_once("\r\n\r\n")
            .expect("invariant: body HTTP présent");
        serde_json::from_str(body).expect("invariant: body JSON")
    }

    /// Ouvre une connexion servie par `dispatcher`, envoie `raw` s'il y en a.
    fn connect(dispatcher: &Dispatcher<TcpStream>, raw: &[u8]) -> TcpStream {
        let (mut client, server) = tcp_pair();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("invariant: timeout client");
        client.write_all(raw).expect("invariant: écriture client");
        dispatcher.dispatch(server);
        client
    }

    fn response(mut client: TcpStream) -> String {
        let mut response = String::new();
        client
            .read_to_string(&mut response)
            .expect("invariant: réponse lisible avant le timeout");
        response
    }

    /// Une voie TTS occupée (file jamais vidée) ne retient ni le chat ni la
    /// transcription : chaque job part dans la file de sa modalité.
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
        // Sans voie, la modalité retombe sur le moteur principal.
        dispatcher.lanes.tts = None;
        let _fallback = connect(&dispatcher, post("/v1/audio/speech").as_bytes());
        assert!(main.recv_timeout(wait).is_ok());
        assert!(tts.try_recv().is_err() && stt.try_recv().is_err());
    }

    /// Un job de voie en cours suspend la purge d'inactivité du moteur
    /// principal ; la fin du job (ou sa panique) la rend.
    #[test]
    fn open_lane_job_blocks_main_idle_purge() {
        let args = ServeArgs::parse(["--model", "alpha=/nonexistent/a"].map(String::from))
            .expect("invariant: args valides");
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
            .expect("invariant: args valides");
            let state = ServeState::new(&args);
            assert_eq!(state.audio_lanes_with(false), (false, false));
            let (lanes, workers) = spawn_lanes_with::<TcpStream>(&state, 1, false)
                .expect("invariant: aucune voie à lancer");
            assert!(lanes.stt.is_none() && lanes.tts.is_none() && workers.is_empty());
        }
    }

    #[test]
    fn audio_lanes_follow_configured_modalities() {
        let args = ServeArgs::parse(["--model", "alpha=/nonexistent/a"].map(String::from))
            .expect("invariant: args valides");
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
            .expect("invariant: args valides");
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
            assert!(Instant::now() < deadline, "le thread survit à Front");
            thread::sleep(Duration::from_millis(20));
        }
    }

    // Boucle réelle : un job arrivé après le délai d'inactivité est servi, la
    // boucle ne reste pas bloquée par le déchargement.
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
            tx.send(7).expect("invariant: récepteur vivant");
        });
        assert_eq!(next_job(&rx, &mut state), Some(7));
        super::super::reload::set_idle_unload_secs(0);
        sender.join().expect("invariant: émetteur");
    }

    #[test]
    fn idle_expiry_follows_the_injected_clock() {
        let t0 = Instant::now();
        let at = |secs| t0 + Duration::from_secs(secs);
        assert!(!idle_expired(t0, at(1000), 0), "0 = désactivé");
        assert!(!idle_expired(t0, at(59), 60));
        assert!(idle_expired(t0, at(60), 60));
        assert!(!idle_expired(at(10), t0, 5), "horloge à rebours");
    }

    #[test]
    fn engine_panic_is_contained_and_engine_stays_usable() {
        let args = ServeArgs::parse(["--model", "a=/x/a", "--backend", "cpu"].map(String::from))
            .expect("invariant: arguments valides");
        let mut state = ServeState::new(&args);
        assert!(!guarded(&mut state, |_| panic!("panique injectée")));
        assert!(guarded(&mut state, |_| {}));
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

    /// Le lot prend les éléments du même modèle dans l'ordre, sous le
    /// plafond ; les autres restent en file locale dans leur ordre.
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
            tx.send(job).expect("invariant: file ouverte");
        }
        let mut pending = VecDeque::from([100]);

        drain_queue(&rx, &mut pending, 3, |job| job);

        assert_eq!(pending, [100, 0, 1]);
        // File vide mais ouverte : rend la main au lieu d'attendre.
        drain_queue(&rx, &mut pending, 10, |job| job);
        assert_eq!(pending, [100, 0, 1, 2, 3, 4]);
    }

    /// Lots actifs sur un modèle non chargeable : chaque job éligible retombe
    /// sur le chemin solo et reçoit sa réponse, aucun n'est perdu.
    #[test]
    fn batching_engine_answers_every_job_when_model_not_batchable() {
        let args = ServeArgs::parse(["--model".to_string(), "alpha=/nonexistent/a".to_string()])
            .expect("invariant: args valides");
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
            .expect("invariant: requête lisible")
            .expect("invariant: requête présente");
            let counter = Arc::new(AtomicUsize::new(0));
            tx.send(Job::Http(HttpJob {
                request,
                stream: server,
                _bytes: Reservation::acquire(&counter, 0, 1).expect("invariant: réservation vide"),
                waiting: Reservation::acquire(&counter, 0, 1).expect("invariant: réservation vide"),
                turn: None,
            }))
            .expect("invariant: file ouverte");
            clients.push(client);
        }
        drop(tx);

        run_engine(&rx, &mut state, 8);

        for client in clients {
            let answer = response(client);
            assert!(answer.starts_with("HTTP/1.1 "), "réponse absente: {answer}");
            assert!(!answer.starts_with("HTTP/1.1 200"));
        }
    }

    /// `--engines 3` : les moteurs secondaires et le principal vident la même
    /// file, chaque job reçoit sa réponse.
    #[test]
    fn engines_share_the_queue_and_answer_every_job() {
        let args = ServeArgs::parse(
            ["--model", "alpha=/nonexistent/a", "--engines", "3"].map(String::from),
        )
        .expect("invariant: args valides");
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
            .expect("invariant: requête lisible")
            .expect("invariant: requête présente");
            let counter = Arc::new(AtomicUsize::new(0));
            tx.send(Job::Http(HttpJob {
                request,
                stream: server,
                _bytes: Reservation::acquire(&counter, 0, 1).expect("invariant: réservation vide"),
                waiting: Reservation::acquire(&counter, 0, 1).expect("invariant: réservation vide"),
                turn: None,
            }))
            .expect("invariant: file ouverte");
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
            .expect("invariant: thread moteur lancé");
        }
        run_engine(&*queue, &mut state, 1);

        for client in clients {
            let answer = response(client);
            assert!(answer.starts_with("HTTP/1.1 "), "réponse absente: {answer}");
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
            panic!("invariant: chat en file moteur");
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
                .is_some_and(|s| s.contains("body trop grand")));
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
            // La socket se ferme avant que le thread rende son slot : sans
            // attente, la requête suivante peut dépasser max_connections.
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
        // La file est pleine une fois le premier job déposé.
        settle(&dispatcher);

        let second = response(connect(&dispatcher, CHAT));

        assert!(second.starts_with("HTTP/1.1 503 Service Unavailable"));
        assert!(second.contains("file d'inférence pleine"));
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
            .is_some_and(|message| message.contains("file d'inférence pleine")));
    }

    #[test]
    fn bearer_rejected_before_reading_body() {
        let (dispatcher, rx) = dispatcher_with(Some("secret"), 4, usize::MAX, 1);
        // Corps annoncé mais jamais envoyé : lire avant l'auth attendrait la
        // deadline (5 s) au lieu de répondre 401.
        let head = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 16000000\r\n\r\n";
        let started = Instant::now();

        let openai = response(connect(&dispatcher, head));
        let anthropic = response(connect(
            &dispatcher,
            b"POST /v1/messages HTTP/1.1\r\nContent-Length: 16000000\r\n\r\n",
        ));

        assert!(started.elapsed() < Duration::from_secs(4));
        assert!(openai.starts_with("HTTP/1.1 401 Unauthorized"));
        assert!(openai.contains("authentification bearer requise"));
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
            panic!("invariant: requête authentifiée en file");
        };
        assert_eq!(job.request.route(), "/v1/chat/completions");
        send_error(&mut job.stream, 503, "moteur synthétique occupé")
            .expect("invariant: réponse synthétique");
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
        let (mut client, server) = UnixStream::pair().expect("invariant: paire Unix locale");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("invariant: timeout client");
        client.write_all(HEALTH).expect("invariant: requête santé");
        dispatcher.dispatch(server);
        let mut answer = String::new();
        client
            .read_to_string(&mut answer)
            .expect("invariant: réponse Unix");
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
        drop(rx.recv().expect("invariant: premier job en file"));
        assert_eq!(dispatcher.inflight_bytes.load(Ordering::Acquire), 0);
    }

    /// Un job interne passe par la file commune ; périmé à la prise, il est
    /// ignoré ; la file pleine refuse sans bloquer ; la place d'attente est rendue.
    #[test]
    fn internal_jobs_skip_stale_turns_and_respect_the_queue() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: args valides");
        let mut state = ServeState::new(&args);
        let (dispatcher, rx) = dispatcher(4, 2);
        // Voie TTS seule : un job TTS y va, un job STT retombe sur le moteur.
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
        drop(tts_rx.try_recv().expect("invariant: job TTS sur sa voie"));
        assert!(connection.submit(turns.token(), Lane::Stt, work(1)));
        turns.cancel();
        assert!(connection.submit(turns.token(), Lane::Main, work(10)));
        assert!(
            !connection.submit(turns.token(), Lane::Main, work(100)),
            "file pleine"
        );
        run_job(rx.recv().expect("invariant: job périmé"), &mut state);
        run_job(rx.recv().expect("invariant: job courant"), &mut state);
        assert_eq!(ran.load(Ordering::Acquire), 10);
        assert_eq!(dispatcher.waiting.load(Ordering::Acquire), 0);
    }

    #[test]
    fn engine_serves_half_closed_client() {
        let args = ServeArgs::parse(Vec::<String>::new()).expect("invariant: args valides");
        let mut state = ServeState::new(&args);
        let (dispatcher, rx) = dispatcher(4, 2);
        let client = connect(&dispatcher, CHAT);
        settle(&dispatcher);
        // Demi-fermeture : la requête est envoyée, le client écoute encore.
        client
            .shutdown(std::net::Shutdown::Write)
            .expect("invariant: demi-fermeture locale");

        run_job(rx.recv().expect("invariant: job en file"), &mut state);

        assert!(response(client).starts_with("HTTP/1.1 400"));
    }

    #[test]
    fn connection_cap_returns_503_without_reading() {
        let (dispatcher, _rx) = dispatcher(1, 1);
        let _slow = connect(&dispatcher, b"");

        let rejected = response(connect(&dispatcher, b""));

        assert!(rejected.starts_with("HTTP/1.1 503 Service Unavailable"));
        assert!(rejected.contains("trop de connexions"));
    }

    #[test]
    fn engine_runs_jobs_on_calling_thread() {
        let args = ServeArgs::parse(["--model".to_string(), "alpha=/nonexistent/a".to_string()])
            .expect("invariant: args valides");
        let mut state = ServeState::new(&args);
        let (mut client, server) = tcp_pair();
        // Le chargement du modèle échoue, mais passe d'abord par la garde.
        let body = br#"{"model":"alpha","messages":[]}"#;
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        client
            .write_all(&[raw.as_bytes(), body].concat())
            .expect("invariant: écriture client");
        let front = Front::new(None, state.model_ids());

        // L'accept rend la main après une connexion : la boucle moteur traite
        // le job sur ce thread (la garde debug de ServeState le vérifie) puis
        // s'arrête quand plus aucun émetteur ne vit.
        serve(
            &mut state,
            front,
            Duration::from_secs(5),
            move |dispatcher| dispatcher.accept_all(std::iter::once(Ok(server)), "test"),
        )
        .expect("invariant: arrêt propre quand l'accept se termine");

        let mut response = String::new();
        client
            .read_to_string(&mut response)
            .expect("invariant: réponse moteur");
        assert!(response.starts_with("HTTP/1.1 "));
        assert!(!response.starts_with("HTTP/1.1 200"));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "thread moteur")]
    fn decoder_call_off_engine_thread_is_caught() {
        let args = ServeArgs::parse(["--model".to_string(), "alpha=/nonexistent/a".to_string()])
            .expect("invariant: args valides");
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
