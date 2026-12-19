//! The worker owns the only Child handle. A status response never grants control.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::admin_protocol::{Status, PROFILES};
use crate::client;

const ACTIVE_POLL_SECONDS: f64 = 2.0;
const IDLE_POLL_SECONDS: f64 = 20.0;
const STOP_TIMEOUT: Duration = Duration::from_secs(3);
const STOP_POLL: Duration = Duration::from_millis(25);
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
}

#[derive(Default)]
pub struct View {
    pub status: Option<Status>,
    pub owned: bool,
    pub can_start: bool,
    pub message: Option<String>,
    pub selected_profile: Option<&'static str>,
}

impl View {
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

    pub fn can_select_profile(&self) -> bool {
        self.can_start || (self.owned && self.status.is_some())
    }

    pub fn enabled(&self, action: Action) -> bool {
        match action {
            Action::Share(_) => self.status.is_some(),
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    extends: Option<String>,
    models: Vec<Model>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    id: String,
    path: String,
}

pub struct Supervisor {
    binary: PathBuf,
    socket: PathBuf,
    config: PathBuf,
    child: Option<Child>,
    profile: Option<&'static str>,
    share: Option<u8>,
    stop_requested: bool,
}

impl Supervisor {
    pub fn new(binary: PathBuf, socket: PathBuf, config: PathBuf) -> Self {
        Self {
            binary,
            socket,
            config,
            child: None,
            profile: None,
            share: None,
            stop_requested: false,
        }
    }

    pub fn update(&mut self, action: Action) -> View {
        // Errors belong to this update only. A successful poll restores the normal view.
        let result = self.apply(action).and(self.reap());
        let mut view = View {
            owned: self.child.is_some(),
            message: result.err().map(|error| error.to_string()),
            selected_profile: self.profile,
            ..View::default()
        };
        match client::status(&self.socket) {
            Ok(Some(status)) => {
                view.owned = self
                    .child
                    .as_ref()
                    .is_some_and(|child| child.id() == status.pid);
                view.status = Some(status);
            }
            Ok(None) => view.can_start = !view.owned,
            Err(error) if view.message.is_none() => view.message = Some(error.to_string()),
            Err(_) => {}
        }
        view
    }

    fn apply(&mut self, action: Action) -> io::Result<()> {
        match action {
            Action::Refresh => return Ok(()),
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
        let mut launch = self.command(profile)?;
        if self.child.is_some() {
            self.stop()?;
            if client::status(&self.socket)?.is_some() {
                return Err(io::Error::other("serve is already running"));
            }
        }
        self.child = Some(launch.spawn()?);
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
        if std::mem::take(&mut self.stop_requested)
            && (exit.success() || exit.signal() == Some(libc::SIGTERM))
        {
            return Ok(());
        }
        Err(io::Error::other(format!(
            "Serve exited ({exit}), see {}",
            self.log_path().display()
        )))
    }

    #[expect(unsafe_code, reason = "send SIGTERM to the unreaped child")]
    fn stop(&mut self) -> io::Result<()> {
        let child = self
            .child
            .as_mut()
            .ok_or_else(|| io::Error::other("serve is not running"))?;
        if child.try_wait()?.is_some() {
            return Err(io::Error::other("serve is not running"));
        }
        // SAFETY: this worker alone reaps the child. Its positive PID cannot be reused until then.
        if unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) } != 0 {
            return Err(io::Error::last_os_error());
        }
        self.stop_requested = true;
        let deadline = Instant::now() + STOP_TIMEOUT;
        loop {
            self.reap()?;
            if self.child.is_none() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(io::Error::other("still waiting for serve to stop"));
            }
            std::thread::sleep(STOP_POLL);
        }
    }

    fn log_path(&self) -> PathBuf {
        let mut path = self.config.as_os_str().to_owned();
        path.push(".log");
        path.into()
    }

    fn log(&self) -> io::Result<fs::File> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(PRIVATE_MODE)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(self.log_path())?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.nlink() != 1 {
            return Err(io::Error::other(
                "serve log must be a regular file with a single link",
            ));
        }
        // mode() only applies on creation. Tighten preexisting logs through the same fd.
        file.set_permissions(fs::Permissions::from_mode(PRIVATE_MODE))?;
        Ok(file)
    }

    fn command(&self, selected: Option<&str>) -> io::Result<Command> {
        let text = fs::read_to_string(&self.config).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                io::Error::other("Open Configuration to add a model")
            } else {
                error
            }
        })?;
        let config: Config = toml::from_str(&text).map_err(|error: toml::de::Error| {
            // Keep the location and diagnostic on one menu line, without echoing the file.
            let rendered = error.to_string();
            let location = rendered.lines().next().unwrap_or("TOML parse error");
            io::Error::other(format!(
                "{location} · {}",
                error.message().replace('\n', " ")
            ))
        })?;
        let profile = selected.or(config.extends.as_deref()).unwrap_or("exact");
        if !PROFILES.contains(&profile) || config.models.is_empty() {
            return Err(io::Error::other("check profile and model entries"));
        }
        if !self.binary.is_file() {
            return Err(io::Error::other("install saragossa next to saragossa-menu"));
        }
        let mut launch = Command::new(&self.binary);
        launch
            .args(["serve", "--admin", "--profile", profile, "--socket"])
            .arg(&self.socket);
        if let Some(share) = self.share {
            launch.arg("--gpu-share").arg(share.to_string());
        }
        for model in config.models {
            if model.id.trim().is_empty() || model.id.contains('=') || model.path.trim().is_empty()
            {
                return Err(io::Error::other("check model id and path"));
            }
            launch
                .arg("--model")
                .arg(format!("{}={}", model.id, model.path));
        }
        // Keep serve independent of the menu's terminal and lifetime.
        launch
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(self.log()?);
        Ok(launch)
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
