//! The worker owns the only Child handle. A status response never grants control.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::net::{SocketAddr, TcpListener};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crate::config::{Change, Config, Document, Edit};

use crate::admin_protocol::{Status, PROFILES};
use crate::client;

const ACTIVE_POLL_SECONDS: f64 = 2.0;
const IDLE_POLL_SECONDS: f64 = 20.0;
const STOP_TIMEOUT: Duration = Duration::from_secs(10);
const KILL_TIMEOUT: Duration = Duration::from_secs(2);
const STOP_POLL: Duration = Duration::from_millis(25);
const LOG_LIMIT: u64 = 1024 * 1024;
const PRIVATE_MODE: u32 = 0o600;
pub const SHARES: [u8; 4] = [25, 50, 75, 100];

#[derive(Clone, Copy, PartialEq)]
pub enum Action {
    Refresh,
    Start,
    Stop,
    Restart,
    Profile(&'static str),
    Share(u8),
    OpenConfig,
    CopyListen,
    EditListen,
    EditModel(Option<usize>),
    Monitoring,
}

#[derive(Default)]
pub struct View {
    pub status: Option<Status>,
    pub listen: String,
    pub document: Option<Document>,
    pub retry: Option<Change>,
    pub owned: bool,
    pub can_start: bool,
    pub message: Option<String>,
    pub selected_profile: Option<&'static str>,
}

impl View {
    pub fn begin_edit(&self, action: Action) -> Option<Change> {
        let document = self.document.as_ref()?;
        let edit = match action {
            Action::EditListen => Edit::Listen(
                document
                    .config
                    .listen
                    .as_ref()
                    .unwrap_or(&self.listen)
                    .clone(),
            ),
            Action::EditModel(index) => Edit::Model(
                index,
                match index {
                    Some(i) => document.config.models.get(i)?.clone(),
                    None => Default::default(),
                },
            ),
            _ => return None,
        };
        Some(Change {
            document: document.clone(),
            pid: self.status.as_ref().map(|s| s.pid),
            edit,
        })
    }

    pub fn title(&self) -> &'static str {
        if self.message.is_some() {
            "Saragossa · Error"
        } else if let Some(status) = &self.status {
            if status.active {
                "Saragossa · Active"
            } else {
                "Saragossa · Idle"
            }
        } else if self.owned {
            "Saragossa · Starting"
        } else if self.can_start {
            "Saragossa · Stopped"
        } else {
            "Saragossa…"
        }
    }

    pub fn model_rows(&self) -> Vec<(String, bool)> {
        if let Some(status) = &self.status {
            return status.models.iter().map(|model| {
                let active = model.active_requests;
                if !model.loaded {
                    return (format!("{} · Unloaded · {active} active", model.name), false);
                }
                let rate = model.tok_s.map_or_else(|| "—".into(), |n| format!("{n:.1}"));
                let badge = model.badge.as_deref().unwrap_or("—");
                let mib = model.memory_bytes as f64 / 1048576.0;
                let kv = model.kv_bytes as f64 / 1048576.0;
                (format!("{} · {rate} tok/s · {badge} · ≈{mib:.0} MiB ({kv:.0} KV) · {active} active", model.name), true)
            }).collect();
        }
        self.document
            .iter()
            .flat_map(|doc| &doc.config.models)
            .map(|model| (format!("{} · Unloaded", model.id), false))
            .collect()
    }

    pub fn can_select_profile(&self) -> bool {
        self.can_start || (self.owned && self.status.is_some())
    }

    pub fn enabled(&self, action: Action) -> bool {
        match action {
            Action::Share(_) | Action::Monitoring => self.status.is_some(),
            Action::CopyListen => !self.listen.is_empty(),
            Action::EditListen | Action::EditModel(_) => {
                self.document.is_some() && self.can_select_profile()
            }
            Action::Profile(_) => self.can_select_profile(),
            Action::Start => self.can_start,
            Action::Stop | Action::Restart => self.owned,
            Action::OpenConfig | Action::Refresh => true,
        }
    }

    pub fn interval(&self, menu_open: bool) -> f64 {
        if menu_open || self.status.as_ref().map_or(self.owned, |s| s.active) {
            ACTIVE_POLL_SECONDS
        } else {
            IDLE_POLL_SECONDS
        }
    }
}

pub struct Supervisor {
    binary: PathBuf,
    socket: PathBuf,
    default_socket: PathBuf,
    config: PathBuf,
    child: Option<Child>,
    child_log_rotated: bool,
    wait_for_exit: fn(&mut Child, Duration) -> io::Result<Option<ExitStatus>>,
    profile: Option<&'static str>,
    share: Option<u8>,
    message: Option<String>,
    had_status: bool,
}

fn require_bearer() -> io::Result<()> {
    if crate::exact::env_var_exact("SARAGOSSA_API_KEY").is_some_and(|s| !s.is_empty()) {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "TCP requires SARAGOSSA_API_KEY in the menu environment",
        ))
    }
}

fn control_path(config: &Config, default: &std::path::Path) -> PathBuf {
    config
        .listen
        .as_deref()
        .map(std::path::Path::new)
        .filter(|p| p.is_absolute())
        .unwrap_or(default)
        .to_owned()
}

impl Supervisor {
    pub fn new(binary: PathBuf, socket: PathBuf, config: PathBuf) -> Self {
        let default_socket = socket;
        let socket = Document::open(&config)
            .ok()
            .map(|doc| control_path(&doc.config, &default_socket))
            .unwrap_or_else(|| default_socket.clone());
        Self {
            default_socket,
            binary,
            socket,
            config,
            child: None,
            child_log_rotated: false,
            wait_for_exit: Self::wait_for_exit,
            profile: None,
            share: None,
            message: None,
            had_status: false,
        }
    }

    pub fn update(&mut self, action: Action) -> View {
        let applied = self.apply(action);
        self.report(action, applied)
    }

    pub fn edit(&mut self, change: Change) -> View {
        let saved = self.save(&change);
        let retry = saved
            .as_ref()
            .is_err_and(|e| e.kind() == io::ErrorKind::InvalidInput);
        let mut view = self.report(Action::OpenConfig, saved);
        if retry && !matches!(change.edit, Edit::Remove(_)) {
            view.retry = Some(change);
        }
        view
    }

    fn report(&mut self, action: Action, applied: io::Result<()>) -> View {
        // A failed command can be a symptom of a child crash. Report the exit first.
        let result = self.reap().and(applied);
        let status = client::status(&self.socket);
        // A failed restart can leave the old server answering every menu refresh.
        let has_status = matches!(status, Ok(Some(_)));
        if action != Action::Refresh || (has_status && !self.had_status) {
            self.message = None;
        }
        self.had_status = has_status;
        if let Err(error) = result {
            self.message = Some(error.to_string());
        }
        let mut view = View {
            listen: self.socket.display().to_string(),
            document: Document::open(&self.config).ok(),
            owned: self.child.is_some(),
            selected_profile: self.profile,
            ..View::default()
        };
        match status {
            Ok(Some(status)) => {
                view.owned = self
                    .child
                    .as_ref()
                    .is_some_and(|child| child.id() == status.pid);
                if !status.listen.is_empty() {
                    view.listen.clone_from(&status.listen);
                }
                if status.reload_failed && self.message.is_none() {
                    view.message = Some("Reload refused · check the serve log".into());
                }
                view.status = Some(status);
            }
            Ok(None) => {
                view.can_start = !view.owned;
                if view.can_start {
                    if let Some(listen) = view
                        .document
                        .as_ref()
                        .and_then(|d| d.config.listen.as_ref())
                    {
                        view.listen.clone_from(listen);
                    }
                }
            }
            Err(error) => {
                self.message.get_or_insert_with(|| error.to_string());
            }
        }
        if self.message.is_some() {
            view.message.clone_from(&self.message);
        }
        view
    }

    fn apply(&mut self, action: Action) -> io::Result<()> {
        match action {
            Action::Refresh | Action::CopyListen | Action::EditListen | Action::EditModel(_) => {
                return Ok(())
            }
            Action::Monitoring => {
                let text = client::metrics(&self.socket)?;
                let mut open = Command::new("/usr/bin/open")
                    .arg("-f")
                    .stdin(Stdio::piped())
                    .spawn()?;
                let result = open
                    .stdin
                    .take()
                    .ok_or_else(|| io::Error::other("Missing input pipe"))?
                    .write_all(text.as_bytes());
                let exit = open.wait()?;
                result?;
                return if exit.success() {
                    Ok(())
                } else {
                    Err(io::Error::other("Could not open monitoring"))
                };
            }
            Action::OpenConfig => return self.open_config(),
            Action::Share(value) => {
                let status = client::set_share(&self.socket, value)?;
                self.share = Some(status.gpu_share.requested);
                return Ok(());
            }
            Action::Start if self.child.is_some() => {
                return Err(io::Error::other("serve is already running"))
            }
            Action::Profile(preset) if !PROFILES.contains(&preset) => {
                return Err(io::Error::other("unknown profile"))
            }
            _ => {}
        }

        if self.child.is_none() {
            if client::status(&self.socket)?.is_some() {
                return Err(io::Error::other("serve was started outside this menu"));
            }
            match action {
                Action::Profile(preset) => {
                    self.profile = Some(preset);
                    return Ok(());
                }
                Action::Stop | Action::Restart => {
                    return Err(io::Error::other("serve is not running"))
                }
                _ => {}
            }
        }
        if action == Action::Stop {
            return self.stop();
        }
        let profile = match action {
            Action::Profile(preset) => Some(preset),
            _ => self.profile,
        };
        // Validate configuration and open the log before interrupting the child.
        let (mut launch, socket) = self.command(profile)?;
        if socket != self.socket && client::status(&socket)?.is_some() {
            return Err(io::Error::other("Another server owns the requested socket"));
        }
        if self.child.is_some() {
            self.stop()?;
            if client::status(&socket)?.is_some() {
                return Err(io::Error::other("serve is already running"));
            }
        }
        self.child = Some(launch.spawn()?);
        self.socket = socket;
        self.child_log_rotated = false;
        self.profile = profile;
        Ok(())
    }

    fn reap(&mut self) -> io::Result<()> {
        let Some(child) = &mut self.child else {
            return Ok(());
        };
        let Some(exit) = child.try_wait()? else {
            return Ok(());
        };
        self.child = None;
        Err(self.exit_error(exit))
    }

    fn exit_error(&self, exit: ExitStatus) -> io::Error {
        let path = if self.child_log_rotated {
            self.rotated_log_path()
        } else {
            self.log_path()
        };
        io::Error::other(format!("Serve exited ({exit}), see {}", path.display()))
    }

    #[expect(unsafe_code, reason = "send SIGTERM to the unreaped child")]
    fn stop(&mut self) -> io::Result<()> {
        self.reap()?;
        let child = self
            .child
            .as_mut()
            .ok_or_else(|| io::Error::other("serve is not running"))?;
        // SAFETY: this worker alone reaps the child. Its positive PID cannot be reused until then.
        if unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let (exit, forced) = match (self.wait_for_exit)(child, STOP_TIMEOUT)? {
            Some(exit) => (exit, false),
            None => {
                child.kill()?;
                let exit = (self.wait_for_exit)(child, KILL_TIMEOUT)?
                    .ok_or_else(|| io::Error::other("serve did not exit after SIGKILL"))?;
                (exit, true)
            }
        };
        self.child = None;
        if exit.success()
            || exit.signal() == Some(libc::SIGTERM)
            || (forced && exit.signal() == Some(libc::SIGKILL))
        {
            Ok(())
        } else {
            Err(self.exit_error(exit))
        }
    }

    fn wait_for_exit(child: &mut Child, timeout: Duration) -> io::Result<Option<ExitStatus>> {
        let deadline = Instant::now() + timeout;
        loop {
            let exit = child.try_wait()?;
            if exit.is_some() || Instant::now() >= deadline {
                return Ok(exit);
            }
            std::thread::sleep(STOP_POLL);
        }
    }

    fn log_path(&self) -> PathBuf {
        let mut path = self.config.as_os_str().to_owned();
        path.push(".log");
        path.into()
    }

    fn rotated_log_path(&self) -> PathBuf {
        self.log_path().with_extension("log.1")
    }

    fn log(&mut self) -> io::Result<fs::File> {
        let path = self.log_path();
        let mut options = OpenOptions::new();
        options
            .create(true)
            .append(true)
            .mode(PRIVATE_MODE)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        let file = options.open(&path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.nlink() != 1 {
            return Err(io::Error::other(
                "serve log must be a regular file with a single link",
            ));
        }
        // mode() only applies on creation. Tighten preexisting logs through the same fd.
        file.set_permissions(fs::Permissions::from_mode(PRIVATE_MODE))?;
        if metadata.len() < LOG_LIMIT {
            return Ok(file);
        }
        // Restart prepares the log before stop() can report the old child's exit.
        fs::rename(&path, self.rotated_log_path())?;
        self.child_log_rotated = self.child.is_some();
        options.create_new(true).open(path)
    }

    #[expect(unsafe_code, reason = "signal only the child owned by this worker")]
    fn save(&mut self, change: &Change) -> io::Result<()> {
        self.reap()?;
        let status = client::status(&self.socket)?;
        let running = status.as_ref().map(|s| s.pid);
        if running != change.pid || running != self.child.as_ref().map(Child::id) {
            return Err(io::Error::other(
                "Server changed or external. Reopen the menu.",
            ));
        }
        let restart = matches!(change.edit, Edit::Listen(_));
        if let Edit::Listen(value) = &change.edit {
            if change.document.config.models.is_empty() {
                return Err(io::Error::other("Add a model first"));
            }
            if let Ok(addr) = value.trim().parse::<SocketAddr>() {
                require_bearer()?;
                // The current child already owns its own address. Probe a new
                // one before changing the file or sending the child SIGTERM.
                if status
                    .as_ref()
                    .is_some_and(|s| s.listen.parse() != Ok(addr))
                {
                    TcpListener::bind(addr).map_err(|error| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("Cannot listen on {addr}: {error}"),
                        )
                    })?;
                }
            }
        }
        let config = change.document.save(&self.config, &change.edit)?;
        let Some(child) = &self.child else {
            self.socket = control_path(&config, &self.default_socket);
            return Ok(());
        };
        if restart {
            return self.apply(Action::Restart);
        }
        // SAFETY: this worker owns the unreaped child. Its positive PID cannot be reused.
        if unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGHUP) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn command(&mut self, selected: Option<&str>) -> io::Result<(Command, PathBuf)> {
        let config = Document::open(&self.config)?.config;
        config.validate()?;
        let socket = control_path(&config, &self.default_socket);
        let profile = selected.or(config.extends.as_deref()).unwrap_or("exact");
        if !PROFILES.contains(&profile) {
            return Err(io::Error::other("check profile and model entries"));
        }
        if !self.binary.is_file() {
            return Err(io::Error::other("install saragossa next to saragossa-menu"));
        }
        let mut launch = Command::new(&self.binary);
        if let Some(addr) = config
            .listen
            .as_deref()
            .and_then(|v| v.parse::<SocketAddr>().ok())
        {
            require_bearer()?;
            launch
                .args(["serve", "--profile", profile, "--admin-socket"])
                .arg(&socket)
                .arg("--host")
                .arg(addr.ip().to_string())
                .arg("--port")
                .arg(addr.port().to_string());
        } else {
            launch
                .args(["serve", "--admin", "--profile", profile, "--socket"])
                .arg(&socket);
        }
        if let Some(share) = self.share {
            launch
                .arg("--gpu-share")
                .arg(share.clamp(10, 100).to_string());
        }
        launch.arg("--models-file").arg(self.config.canonicalize()?);
        // Keep serve independent of the menu's terminal and lifetime.
        launch
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(self.log()?);
        Ok((launch, socket))
    }

    fn open_config(&self) -> io::Result<()> {
        if let Some(dir) = self.config.parent() {
            fs::create_dir_all(dir)?;
        }
        match OpenOptions::new().create_new(true).write(true).mode(PRIVATE_MODE).open(&self.config) {
            Ok(mut file) => file.write_all(b"extends = \"exact\"\n\n[[models]]\nid = \"chat\"\npath = \"\" # Enter the model directory, then save and start serve.\n")?,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
        if !Command::new("/usr/bin/open")
            .arg("-t")
            .arg(self.config.canonicalize()?)
            .status()?
            .success()
        {
            return Err(io::Error::other("could not open configuration"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
