//! Serve forwards the verified client connection over an unnamed socket pair.
//! Keep all process and configuration changes serialized with the AppKit worker.

use super::handoff::receive;
use super::*;
use crate::config::Control;
use serde_json::{json, Value};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;

impl Supervisor {
    pub fn shared(mut self) -> Arc<Mutex<Self>> {
        Arc::new_cyclic(|weak| {
            self.owner = weak.clone();
            Mutex::new(self)
        })
    }

    pub(super) fn attach_menu(&self, launch: &mut Command) -> io::Result<Arc<()>> {
        let session = Arc::new(());
        let owner = self.owner.clone();
        if owner.strong_count() == 0 {
            return Ok(session);
        }
        let tag = session.clone();
        let (mut pipe, child) = UnixStream::pair()?;
        launch
            .stdin(Stdio::from(OwnedFd::from(child)))
            .env("SARAGOSSA_MENU_PARENT", std::process::id().to_string());
        std::thread::Builder::new()
            .name("menu-admin".into())
            .spawn(move || {
                while let Ok((mut peer, body)) = receive(&mut pipe) {
                    let Some(owner) = owner.upgrade() else { break };
                    let (pid, result) = {
                        let Ok(mut menu) = owner.lock() else { break };
                        // Queued commands must not affect a replacement, even after PID reuse.
                        if !Arc::ptr_eq(&tag, &menu.session) { break; }
                        let Some(pid) = menu.child.as_ref().map(Child::id) else { break };
                        (pid, menu.control(pid, &body))
                    };
                    let reply = result.unwrap_or_else(|e| json!({"error":e.to_string()})).to_string();
                    let _ = write!(peer,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Saragossa-Pid: {pid}\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len());
                }
            })?;
        Ok(session)
    }

    fn control(&mut self, pid: u32, body: &[u8]) -> io::Result<Value> {
        let command: Control = serde_json::from_slice(body)?;
        self.reap()?;
        if self.child.as_ref().map(Child::id) != Some(pid) {
            return Err(io::Error::other("No matching menu child"));
        }
        let reload = matches!(command, Control::SetModels { .. });
        match command {
            Control::RestartWithProfile { profile } => {
                let preset = PROFILES
                    .into_iter()
                    .find(|p| *p == profile)
                    .ok_or_else(|| io::Error::other("Unknown profile"))?;
                let status = client::status(&self.socket)?
                    .filter(|s| s.pid == pid)
                    .ok_or_else(|| io::Error::other("Server changed or external"))?;
                self.share = Some(status.gpu_share.requested);
                self.apply(Action::Profile(preset))?;
            }
            edit => self.save(&edit.change(Document::open(&self.config)?, Some(pid))?)?,
        }
        self.message = None;
        Ok(
            json!({"action": if reload {"reload_requested"} else {"launched"},
                  "pid": self.child.as_ref().map(Child::id)}),
        )
    }
}
