//! The first Flash-Next session owns the snapshot. Request depth, lazy
//! pipeline failures and actual NAX use only become known after opening it.

use super::{
    flash::{Sink, Tracing},
    *,
};
use crate::qwen4_generation::GenerationMode;
use serde_json::Value;
use std::cell::Cell;

// Only the first session can amend the snapshot. NAX observations stop
// as soon as the first successful selector has been recorded.
static HEADER: AtomicBool = AtomicBool::new(false);

pub(super) fn enable() {
    HEADER.store(true, Ordering::Relaxed);
    paths::watch_nax();
}

const PREFIX: &[u8] = br#"{"traceEvents":["#;

pub(super) struct Snapshot {
    event: Value,
    reserved: usize,
}

impl Writer {
    pub(super) fn start_snapshot(&mut self, args: Value) -> io::Result<()> {
        let event = json!({"ph":"i", "s":"p", "pid":1, "tid":0, "ts":0,
                           "name":"accelerations", "args":args});
        let mut bytes = serde_json::to_vec(&event)?;
        // Leave space for a prompt digest and longer fallback source names.
        // Never buffer, copy or truncate the rest of the growing trace.
        let reserved = bytes.len() + 512;
        bytes.resize(reserved, b' ');
        self.append(bytes)?;
        self.snapshot = Some(Snapshot { event, reserved });
        Ok(())
    }

    fn amend(&mut self, edit: impl FnOnce(&mut Value) -> bool) -> io::Result<()> {
        let Some(snapshot) = self.snapshot.as_mut() else {
            return Ok(());
        };
        let mut event = snapshot.event.clone();
        if !edit(&mut event["args"]) {
            return Ok(());
        }
        let mut bytes = serde_json::to_vec(&event)?;
        if bytes.len() > snapshot.reserved {
            stderrln!("warning: skipping oversized Chrome trace metadata update");
            return Ok(());
        }
        snapshot.event = event;
        bytes.resize(snapshot.reserved, b' ');
        self.file.seek(SeekFrom::Start(PREFIX.len() as u64))?;
        self.file.write_all(&bytes)
    }
}

thread_local! {
    static SESSION: Cell<Option<&'static Sink>> = const { Cell::new(None) };
}

pub(crate) struct Observation(Option<&'static Sink>);

impl Drop for Observation {
    fn drop(&mut self) {
        SESSION.set(self.0);
    }
}

impl Tracing {
    pub(crate) fn observe(self) -> Option<Observation> {
        self.header
            .filter(|sink| !sink.failed.load(Ordering::Relaxed))
            .map(|sink| Observation(SESSION.replace(Some(sink))))
    }

    pub(crate) fn request(self, prompt: &[usize], mode: &GenerationMode) {
        let path = if matches!(mode, GenerationMode::Sampled) {
            "sampled"
        } else {
            mode.decode_path()
        };
        self.request_mode(prompt, mode.mtp_depth(), path);
    }

    pub(crate) fn request_mode(self, prompt: &[usize], depth: usize, path: &str) {
        let Some(sink) = self.header else { return };
        sink.write(|writer| {
            writer.amend(|args| {
                if args.get("prompt_sha256").is_some() {
                    return false;
                }
                use sha2::{Digest, Sha256};
                let mut digest = Sha256::new();
                for &id in prompt {
                    digest.update((id as u64).to_le_bytes());
                }
                args["prompt_sha256"] = json!(crate::hex(digest.finalize()));
                args["mtp_depth"] = json!({"value":depth, "source":"request"});
                args["generation_mode"] = json!({"value":path, "source":"request"});
                args["SARAGOSSA_RUST_MTP_DECODE"] = json!({"value":depth > 0, "source":"request"});
                let suffix = match path {
                    "suffix" => "only",
                    "hybrid" => "hybrid",
                    _ => "off",
                };
                args["SARAGOSSA_QWEN4_SUFFIX"] = json!({"value":suffix, "source":"request"});
                true
            })
        });
    }
}

#[inline]
pub(super) fn selected_nax() {
    if let Some(sink) = SESSION.get() {
        if !sink.nax_seen.load(Ordering::Relaxed) && !sink.nax_seen.swap(true, Ordering::Relaxed) {
            paths::nax_seen();
            sink.write(|writer| {
                writer.amend(|args| {
                    args["nax_selected"] = json!(true);
                    true
                })
            });
        }
    }
}

pub(crate) fn declined(switch: &str) {
    if !HEADER.load(Ordering::Relaxed) {
        return;
    }
    if let Some(sink) = SESSION.get() {
        sink.write(|writer| {
            writer.amend(|args| {
                if args.get(switch).is_none() {
                    return false;
                }
                // Schedule selectors report "off", boolean switches report false.
                let off = if args[switch]["value"].is_string() {
                    json!("off")
                } else {
                    json!(false)
                };
                args[switch] = json!({"value":off,"source":"declined build"});
                if switch == "SARAGOSSA_QWEN4_QSA_ONEPASS" {
                    args["SARAGOSSA_QWEN4_QSA_BF16_KV"] = args[switch].clone();
                }
                if matches!(
                    switch,
                    "SARAGOSSA_QWEN4_QSA_ONEPASS" | "SARAGOSSA_QWEN4_QSA_BF16_KV"
                ) && args["SARAGOSSA_QWEN4_QSA_Q_HOIST"]["value"] == true
                {
                    args["SARAGOSSA_QWEN4_QSA_Q_HOIST"] = args[switch].clone();
                }
                true
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_amendment_preserves_writer_and_header() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        writer.start_snapshot(json!({}))?;
        writer.amend(|args| {
            args["oversized"] = json!("x".repeat(1024));
            true
        })?;
        let sink = Box::leak(Box::new(Sink::new(writer)));
        Tracing::with_sink(sink).request(&[3], &GenerationMode::Greedy);
        sink.write(|w| w.gpu("AR step", 1.0, 1.01));
        let doc: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let args = &doc["traceEvents"][0]["args"];
        assert!(args.get("oversized").is_none());
        assert_eq!(args["SARAGOSSA_QWEN4_SUFFIX"]["value"], "off");
        assert_eq!(args["SARAGOSSA_RUST_MTP_DECODE"]["value"], false);
        assert_eq!(doc["traceEvents"][2]["name"], "AR step");
        Ok(())
    }

    #[test]
    fn first_request_and_lazy_choices_preserve_existing_events() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trace.json");
        let mut writer = Writer::create(&path)?;
        writer.start_snapshot(json!({
            "nax_selected": false,
            "SARAGOSSA_QWEN4_QSA_ONEPASS": {"value":true,"source":"default"},
            "SARAGOSSA_QWEN4_QSA_Q_HOIST": {"value":true,"source":"env"},
            "SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM": {"value":"2x2","source":"default"}
        }))?;
        writer.gpu("AR step", 1.0, 1.001)?;
        let sink = Box::leak(Box::new(Sink::new(writer)));
        let tracing = Tracing::with_sink(sink);
        enable();
        tracing.request(&[1, 2, 3], &GenerationMode::Speculative { depth: 3 });
        tracing.request(&[4], &GenerationMode::Greedy);
        {
            let _scope = tracing.observe();
            super::super::paths::Choice::Nax.record();
            declined("SARAGOSSA_QWEN4_QSA_ONEPASS");
            declined("SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM");
        }
        declined("SARAGOSSA_QWEN4_QSA_BF16_KV");
        sink.write(|w| w.gpu("AR step", 1.1, 1.101));
        let doc: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let events = doc["traceEvents"].as_array().unwrap();
        assert_eq!(events.len(), 4);
        assert_eq!(events[0]["name"], "accelerations");
        let args = &events[0]["args"];
        assert_eq!(args["mtp_depth"]["value"], 3);
        assert_eq!(args["prompt_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(args["nax_selected"], true);
        assert_eq!(args["SARAGOSSA_QWEN4_QSA_ONEPASS"]["value"], false);
        assert_eq!(
            args["SARAGOSSA_QWEN4_QSA_Q_HOIST"],
            json!({"value":false,"source":"declined build"})
        );
        assert_eq!(
            args["SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM"],
            json!({"value":"off","source":"declined build"})
        );
        assert_eq!(
            args["SARAGOSSA_QWEN4_QSA_BF16_KV"]["source"],
            "declined build"
        );
        assert_eq!(events[2]["name"], "AR step");
        assert_eq!(events[3]["name"], "AR step");
        Ok(())
    }
}
