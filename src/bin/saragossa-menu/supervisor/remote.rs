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

    pub(super) fn attach_menu(&self, launch: &mut Command) -> io::Result<Arc<OnceLock<u32>>> {
        let session = Arc::new(OnceLock::new());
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
                while let Ok((peer, body)) = receive(&mut pipe) {
                    reply(&owner, &tag, peer, &body);
                }
            })?;
        Ok(session)
    }

    fn control(&mut self, pid: u32, body: &[u8]) -> io::Result<Value> {
        self.reap()?;
        if self.child.as_ref().map(Child::id) != Some(pid) {
            return Err(io::Error::other("No matching menu child"));
        }
        let command: Control = serde_json::from_slice(body)?;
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

fn reply(
    owner: &Weak<Mutex<Supervisor>>,
    session: &Arc<OnceLock<u32>>,
    mut peer: UnixStream,
    body: &[u8],
) {
    // The client checks the original socket peer's PID, even after a stop or restart.
    let pid = *session.wait();
    let result = owner
        .upgrade()
        .ok_or_else(|| io::Error::other("Menu closed"))
        .and_then(|owner| {
            let mut menu = owner
                .lock()
                .map_err(|_| io::Error::other("Menu unavailable"))?;
            // A queued command must not affect a replacement, even after PID reuse.
            if !Arc::ptr_eq(session, &menu.session) {
                return Err(io::Error::other("Menu child replaced"));
            }
            menu.control(pid, body)
        });
    let reply = result
        .unwrap_or_else(|e| json!({"error":e.to_string()}))
        .to_string();
    let _ = write!(
        peer,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Saragossa-Pid: {pid}\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{reply}",
        reply.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin_protocol::MAX_REPLY;

    #[test]
    fn queued_requests_get_json_errors_with_the_original_peer_pid() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let menu = Supervisor::new(
            std::env::current_exe()?,
            dir.path().join("admin.sock"),
            dir.path().join("menu.toml"),
        )
        .shared();
        let session = Arc::new(OnceLock::from(42));
        let owner = Arc::downgrade(&menu);
        for (current, error) in [
            (session.clone(), "No matching menu child"),
            (Arc::new(OnceLock::from(43)), "Menu child replaced"),
            (Arc::new(OnceLock::from(42)), "Menu child replaced"),
        ] {
            menu.lock().expect("invariant: test supervisor").session = current;
            let (client, peer) = UnixStream::pair()?;
            reply(
                &owner,
                &session,
                peer,
                br#"{"restart_with_profile":{"profile":"fast"}}"#,
            );
            let body = client::read_bounded(client, MAX_REPLY, Some(42), Duration::from_secs(1))?;
            assert_eq!(
                serde_json::from_str::<Value>(&body)?,
                json!({"error":error})
            );
        }
        Ok(())
    }
}
