//! The worker owns the only Child handle. A status response never grants control.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::{admin_protocol::Status, client};

pub const PROFILES: [&str; 4] = ["exact", "fast", "low-mem", "throughput"];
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
}

impl View {
    pub fn interval(&self, menu_open: bool) -> f64 {
        if menu_open || self.status.as_ref().map_or(self.owned, |s| s.active) {
            2.0
        } else {
            20.0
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
    message: Option<String>,
}

impl Supervisor {
    pub fn new(binary: PathBuf, socket: PathBuf, config: PathBuf) -> Self {
        Self {
            binary,
            socket,
            config,
            child: None,
            profile: None,
            message: None,
        }
    }

    pub fn update(&mut self, action: Action) -> View {
        if action != Action::Refresh {
            self.message = self.apply(action).err().map(|error| error.to_string());
        }
        let mut view = View::default();
        if let Some(child) = &mut self.child {
            match child.try_wait() {
                Ok(Some(exit)) => {
                    self.message = Some(format!("Serve exited ({exit})"));
                    self.child = None;
                }
                Ok(None) => view.owned = true,
                Err(error) => {
                    view.message = Some(error.to_string());
                    return view;
                }
            }
        }
        match client::status(&self.socket) {
            Ok(Some(status)) => {
                view.owned = self
                    .child
                    .as_ref()
                    .is_some_and(|child| child.id() == status.pid);
                view.status = Some(status);
            }
            Ok(None) => view.can_start = !view.owned,
            Err(error) => view.message = Some(error.to_string()),
        }
        if self.message.is_some() {
            view.message.clone_from(&self.message);
        }
        view
    }

    fn apply(&mut self, action: Action) -> io::Result<()> {
        match action {
            Action::Refresh => Ok(()),
            Action::OpenConfig => self.open_config(),
            Action::Share(value) => {
                let pid = self.running_child()?.id();
                client::set_share(&self.socket, pid, value)?;
                Ok(())
            }
            Action::Stop => self.stop(),
            Action::Start | Action::Restart | Action::Profile(_) => {
                let profile = match action {
                    Action::Profile(preset) => Some(preset),
                    _ => self.profile,
                };
                // Reject a bad configuration before interrupting the current process.
                let mut launch = self.command(profile)?;
                if action != Action::Start {
                    self.stop()?;
                }
                if self.child.is_some() || client::status(&self.socket)?.is_some() {
                    return Err(io::Error::other("server already running"));
                }
                self.child = Some(launch.spawn()?);
                self.profile = profile;
                Ok(())
            }
        }
    }

    fn running_child(&mut self) -> io::Result<&mut Child> {
        if let Some(child) = &mut self.child {
            if child.try_wait()?.is_none() {
                return Ok(child);
            }
        }
        Err(io::Error::other("external server is read-only"))
    }

    fn stop(&mut self) -> io::Result<()> {
        let child = self.running_child()?;
        // SAFETY: this worker alone reaps the child. Its positive PID cannot be reused until then.
        if unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while child.try_wait()?.is_none() {
            if Instant::now() >= deadline {
                return Err(io::Error::other("still waiting for serve to stop"));
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        self.child = None;
        Ok(())
    }

    fn command(&self, selected: Option<&str>) -> io::Result<Command> {
        let text = fs::read_to_string(&self.config).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                io::Error::other("Open Configuration to add a model")
            } else {
                error
            }
        })?;
        let config: Config = toml::from_str(&text)
            .map_err(|_| io::Error::other("check menu TOML and [[models]]"))?;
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
            .stderr(Stdio::null());
        Ok(launch)
    }

    fn open_config(&self) -> io::Result<()> {
        if let Some(dir) = self.config.parent() {
            fs::create_dir_all(dir)?;
        }
        match OpenOptions::new().create_new(true).write(true).mode(0o600).open(&self.config) {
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
mod tests {
    use super::*;

    #[test]
    fn external_instance_cannot_be_controlled() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let config = dir.path().join("menu.toml");
        fs::write(&config, "[[models]]\nid = 'chat'\npath = '/no weights'\n")?;
        let mut server =
            Supervisor::new(std::env::current_exe()?, dir.path().join("socket"), config);
        for action in [
            Action::Stop,
            Action::Restart,
            Action::Profile("fast"),
            Action::Share(25),
        ] {
            let error = server.apply(action).expect_err("no child handle");
            assert!(error.to_string().contains("read-only"));
        }
        let command = server.command(Some("throughput"))?;
        assert_eq!(
            command.get_args().take(5).collect::<Vec<_>>(),
            ["serve", "--admin", "--profile", "throughput", "--socket"]
        );
        assert_eq!(
            command.get_args().last(),
            Some(std::ffi::OsStr::new("chat=/no weights"))
        );
        Ok(())
    }

    #[test]
    fn malformed_restart_preserves_child_until_explicit_stop() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let config = dir.path().join("menu.toml");
        fs::write(&config, "invalid")?;
        let mut server =
            Supervisor::new(std::env::current_exe()?, dir.path().join("socket"), config);
        server.child = Some(Command::new("/bin/sleep").arg("3").spawn()?);
        assert!(server.apply(Action::Restart).is_err());
        let view = server.update(Action::Refresh);
        assert!(view.owned && !view.can_start);
        assert_eq!(view.interval(false), 2.0);
        server.apply(Action::Stop)?;
        let view = server.update(Action::Refresh);
        assert!(view.can_start && !view.owned);
        assert_eq!(view.interval(false), 20.0);
        assert_eq!(view.interval(true), 2.0);
        Ok(())
    }
}
