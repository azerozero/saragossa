use std::io;
use std::path::PathBuf;
use std::time::Duration;

use super::admin_protocol::{SetShare, MAX_REPLY, PROFILES};
use super::client;
use super::config::{control_path, Control, Document};
use serde_json::{json, Value};

pub(super) fn catalog() -> Vec<Value> {
    let tool = |name: &str, description: &str, properties: Value| {
        let required = properties
            .as_object()
            .into_iter()
            .flat_map(|p| p.keys())
            .collect::<Vec<_>>();
        let read = matches!(name, "status" | "list_models" | "metrics");
        json!({"name":name,"description":description,
               "inputSchema":{"type":"object","properties":properties,"required":required,"additionalProperties":false},
               "annotations":{"readOnlyHint":read,"destructiveHint":!read,"openWorldHint":false}})
    };
    vec![
        tool("status", "Read the endpoint, profile, GPU share, models, memory and generation rates.", json!({})),
        tool("list_models", "List loaded and unloaded models with per-model statistics.", json!({})),
        tool("metrics", "Summarize local Prometheus samples, including TTFT and queue depth.", json!({})),
        tool("set_gpu_share", "Change live GPU duty cycle in percent.", json!({"value":{"type":"integer","minimum":10,"maximum":100}})),
        tool("restart_with_profile", "Interrupt and restart only a running menu child with a preset.", json!({"profile":{"type":"string","enum":PROFILES}})),
        tool("set_listen", "Save an absolute Unix path or IP:port. Restarts a menu child. Non-loopback TCP exposes inference.", json!({"listen":{"type":"string"}})),
        tool("set_models", "Replace the full registry and request a reload. Omitted aliases are removed. Use local model directories.", json!({"models":{"type":"array","minItems":1,
            "items":{"type":"object","properties":{"id":{"type":"string"},"path":{"type":"string"}},"required":["id","path"],"additionalProperties":false}}})),
    ]
}

pub(super) struct Backend {
    default_socket: PathBuf,
    socket: PathBuf,
    config: PathBuf,
}

impl Backend {
    pub fn new(default_socket: PathBuf, config: PathBuf) -> Self {
        Self {
            socket: default_socket.clone(),
            config,
            default_socket,
        }
    }

    pub fn call(&mut self, name: &str, args: Value) -> io::Result<Value> {
        // A menu edit can move the socket during a long-lived stdio session.
        // Only follow our own configuration, never a path from a peer's reply.
        let document = Document::open(&self.config);
        if let Ok(doc) = &document {
            self.socket = control_path(&doc.config, &self.default_socket);
        }
        match name {
            "status" | "list_models" | "metrics" if args != json!({}) => {
                Err(io::Error::other("Expected no arguments"))
            }
            "status" | "list_models" => {
                let status = client::status(&self.socket)?
                    .ok_or_else(|| io::Error::other("serve is not running"))?;
                Ok(if name == "status" {
                    json!(status)
                } else {
                    json!(status.models)
                })
            }
            "metrics" => summary(&client::metrics(&self.socket)?),
            "set_gpu_share" => {
                let SetShare {
                    value: value @ 10..=100,
                } = serde_json::from_value(args)
                    .map_err(|_| io::Error::other("Expected an integer value from 10 to 100"))?
                else {
                    return Err(io::Error::other("GPU share must be 10 to 100"));
                };
                Ok(json!(client::set_share(&self.socket, value)?))
            }
            _ => {
                let control: Control = serde_json::from_value(json!({(name):args}))?;
                if let Control::RestartWithProfile { profile } = &control {
                    if !PROFILES.contains(&profile.as_str()) {
                        return Err(io::Error::other("Unknown profile"));
                    }
                }
                self.control(control, document?)
            }
        }
    }

    fn control(&self, command: Control, document: Document) -> io::Result<Value> {
        let Some(stream) = client::connect(&self.socket)? else {
            command.change(document, None)?.save(&self.config, None)?;
            return Ok(json!({"action":"saved_for_next_start"}));
        };
        let body = serde_json::to_string(&command)?;
        // Stop may take 10 seconds plus 2 for a forced exit.
        let timeout = Duration::from_secs(16);
        let (stream, peer) = client::request(stream, "POST /admin/menu", &body, timeout)?;
        let reply = client::read_bounded(stream, MAX_REPLY, Some(peer), timeout)?;
        let value: Value = serde_json::from_str(&reply)?;
        if let Some(message) = value["error"].as_str() {
            return Err(io::Error::other(message.to_owned()));
        }
        let pid = value["pid"].as_u64();
        let valid = match command {
            Control::SetModels { .. } => {
                value["action"] == "reload_requested" && pid == Some(peer.into())
            }
            _ => {
                value["action"] == "launched" && pid.is_some_and(|p| p > 0 && p != u64::from(peer))
            }
        };
        if !valid {
            return Err(io::Error::other("Invalid menu acknowledgement"));
        }
        Ok(value)
    }
}

fn summary(text: &str) -> io::Result<Value> {
    let mut samples = serde_json::Map::new();
    for line in text
        .lines()
        .filter_map(|line| line.strip_prefix("saragossa_"))
    {
        // Split from the right because a quoted model label can contain spaces.
        let Some((key, raw)) = line.rsplit_once(' ') else {
            continue;
        };
        if let Ok(value @ Value::Number(_)) = serde_json::from_str(raw) {
            samples.insert(key.to_owned(), value);
        }
    }
    if samples.is_empty() {
        return Err(io::Error::other("No saragossa samples"));
    }
    Ok(Value::Object(samples))
}
