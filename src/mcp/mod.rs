//! Synchronous MCP tools over newline-delimited JSON-RPC. No engine initialization.

use serde_json::{json, Value};
use std::io::{self, BufRead, Read, Write};

use crate::serve::{admin_peer, admin_protocol};
use saragossa::runtime_flags as exact;
#[path = "../bin/saragossa-menu/client.rs"]
mod client;
#[path = "../bin/saragossa-menu/config.rs"]
mod config;
#[path = "../bin/saragossa-menu/options.rs"]
mod options;
mod tools;

pub(super) fn run(args: impl Iterator<Item = String>) -> crate::CliResult<()> {
    let Some((socket, config)) = options::paths("saragossa mcp", args.map(Into::into))? else {
        return Ok(());
    };
    let mut backend = tools::Backend::new(socket, config);
    serve(&mut backend, io::stdin().lock(), io::stdout().lock())?;
    Ok(())
}

#[derive(PartialEq)]
enum Phase {
    New,
    Negotiated,
    Ready,
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

fn serve(
    backend: &mut tools::Backend,
    mut input: impl BufRead,
    mut output: impl Write,
) -> io::Result<()> {
    let mut phase = Phase::New;
    let mut line = Vec::new();
    loop {
        line.clear();
        // Leave space for the delimiter. Drain in bounded chunks after a refusal.
        let mut reader = (&mut input).take(admin_protocol::MAX_MENU as u64 + 1);
        if reader.read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        let reply = if line.last() != Some(&b'\n') && line.len() > admin_protocol::MAX_MENU {
            input.skip_until(b'\n')?;
            error(&Value::Null, -32600, "Request exceeds 64 KiB")
        } else if line.trim_ascii().is_empty() {
            continue;
        } else {
            match serde_json::from_slice(&line) {
                Ok(message) => {
                    let Some(response) = dispatch(backend, &mut phase, message) else {
                        continue;
                    };
                    response
                }
                Err(_) => error(&Value::Null, -32700, "Parse error"),
            }
        };
        writeln!(output, "{reply}")?;
        output.flush()?;
    }
}

fn dispatch(backend: &mut tools::Backend, phase: &mut Phase, message: Value) -> Option<Value> {
    let response = message.get("result").is_some() || message.get("error").is_some();
    if response && message.get("method").is_none() {
        return None;
    }
    let id = message
        .get("id")
        .filter(|id| id.is_string() || id.is_i64() || id.is_u64());
    let invalid = || Some(error(id.unwrap_or(&Value::Null), -32600, "Invalid request"));
    let Some(method) = message["method"].as_str() else {
        return invalid();
    };
    if message["jsonrpc"] != "2.0" || response || (message.get("id").is_some() && id.is_none()) {
        return invalid();
    }
    let params = message.get("params");
    let Some(id) = id else {
        // Never execute a tool sent as a notification.
        if method == "notifications/initialized"
            && *phase == Phase::Negotiated
            && params.is_none_or(Value::is_object)
        {
            *phase = Phase::Ready;
        }
        return None;
    };
    let bad_params = || Some(error(id, -32602, "Invalid params"));
    if params.is_some_and(|p| !p.is_object()) {
        return bad_params();
    }
    let p = &message["params"];
    let result = match method {
        "ping" => json!({}),
        "initialize" if *phase == Phase::New => {
            let Some(version) = p["protocolVersion"].as_str() else {
                return bad_params();
            };
            if !p["capabilities"].is_object()
                || !p["clientInfo"]["name"].is_string()
                || !p["clientInfo"]["version"].is_string()
            {
                return bad_params();
            }
            let negotiated = match version {
                "2025-06-18" | "2025-11-25" => version,
                _ => "2025-11-25",
            };
            *phase = Phase::Negotiated;
            json!({"protocolVersion":negotiated,"capabilities":{"tools":{}},
                   "serverInfo":{"name":"saragossa","version":env!("CARGO_PKG_VERSION")}})
        }
        "initialize" => return Some(error(id, -32600, "Already initialized")),
        _ if *phase != Phase::Ready => return Some(error(id, -32002, "Not initialized")),
        "tools/list" => json!({"tools":tools::catalog()}),
        "tools/call" => {
            let Some(name) = p["name"].as_str() else {
                return bad_params();
            };
            if !tools::catalog().iter().any(|t| t["name"] == name) {
                return Some(error(id, -32602, "Unknown tool"));
            }
            let args = p.get("arguments").cloned().unwrap_or_else(|| json!({}));
            if !args.is_object() {
                return bad_params();
            }
            let (failed, text) = match backend.call(name, args) {
                Ok(value) => (false, value.to_string()),
                Err(e) => (true, e.to_string()),
            };
            json!({"isError":failed,"content":[{"type":"text","text":text}]})
        }
        _ => return Some(error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}
