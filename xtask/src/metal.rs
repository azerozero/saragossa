//! Single-request Metal recording with a registered Instruments target.
//! Only recording holds the GPU ticket. Export can be retried from partial.json.
use crate::{
    cli::{Flags, Options, IDS, MODEL},
    process,
    runner::{root, Job},
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metal {
    counters: Option<String>,
    shader_timeline: bool,
    tokens: usize,
    top: usize,
    untraced_ms: Option<f64>,
    abba: Option<PathBuf>,
    abba_arm: Option<String>,
}

impl Default for Metal {
    fn default() -> Self {
        Self {
            counters: None,
            shader_timeline: false,
            tokens: 64,
            top: 20,
            untraced_ms: None,
            abba: None,
            abba_arm: None,
        }
    }
}

impl Metal {
    pub fn switch(&mut self, key: &str) -> Result<bool> {
        match key {
            "--metal" => (),
            "--sections" | "--dispatch" => {
                ensure!(self.counters.is_none(), "choose --sections or --dispatch");
                self.counters = Some(key[2..].to_owned());
            }
            "--shader-timeline" => self.shader_timeline = true,
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn value(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "--tokens" => self.tokens = value.parse()?,
            "--top" => self.top = value.parse()?,
            "--untraced-ms" => self.untraced_ms = Some(value.parse()?),
            "--abba" => self.abba = Some(Path::new(value).canonicalize()?),
            "--abba-arm" => self.abba_arm = Some(value.to_owned()),
            _ => bail!("unknown Metal option {key}"),
        }
        Ok(())
    }

    pub fn validate(&self, o: &Options, mode: bool) -> Result<()> {
        let bin = o
            .binary
            .as_ref()
            .context("--metal requires --bin PATH/TO/saragossa")?;
        ensure!(
            bin.is_file() && bin.file_name().is_some_and(|n| n == "saragossa"),
            "expected the saragossa executable"
        );
        ensure!(
            o.tests.is_empty() && !mode && o.lengths.len() <= 1,
            "--metal records one length without --test or --mode"
        );
        ensure!(
            self.tokens > 0 && self.top > 0,
            "expected positive --tokens and --top"
        );
        if self.counters.as_deref() == Some("dispatch") {
            // Match the converter's per-process decode budget. Allow two
            // intervals per encoder, including the 2,000 prefill encoders,
            // and keep a further 2x margin: the converter's distinct-id and
            // byte budgets are sized from estimates, not measured rows.
            const MAX_TOKENS: usize = (768_000 / 4 - 2_000) / 745;
            ensure!(
                self.tokens <= MAX_TOKENS,
                "--dispatch supports at most {MAX_TOKENS} --tokens per capture (encoder row limit)"
            );
        }
        if self.abba.is_some() || self.abba_arm.is_some() {
            ensure!(
                self.abba.as_ref().is_some_and(|p| p.is_file())
                    && matches!(self.abba_arm.as_deref(), Some("A" | "B"))
                    && self.counters.as_deref() == Some("dispatch")
                    && self.untraced_ms.is_none(),
                "use --dispatch --abba FILE --abba-arm A|B without --untraced-ms"
            );
        }
        if let Some(ms) = self.untraced_ms {
            ensure!(
                ms.is_finite() && ms > 0. && self.counters.as_deref() == Some("dispatch"),
                "--untraced-ms needs --dispatch and a positive finite duration"
            );
        }
        Ok(())
    }

    pub fn configure(&self, flags: &mut Flags) {
        // Serial AR with GPU command-buffer timestamps, including prefill.
        flags.insert("SARAGOSSA_RUST_DECODE_PROFILE".into(), "1".into());
        if let Some(mode) = &self.counters {
            let value = if mode == "sections" { "1" } else { mode };
            flags.insert("SARAGOSSA_TRACE_GPU_SECTIONS".into(), value.into());
        }
    }

    pub fn record(&self, job: &Job, binary: &Path) -> Result<()> {
        let record = PathBuf::from(env::var_os("XTASK_RECORD").context("missing job path")?);
        let base = env::current_dir()?.join(record);
        let template = if self.shader_timeline {
            let path = base.with_extension("tracetemplate");
            let status = tool("metal_trace_record.py")
                .arg("--shader-template")
                .arg(&path)
                .status()?;
            ensure!(
                status.success(),
                "Shader Timeline template generation failed"
            );
            path
        } else {
            PathBuf::from("Metal System Trace")
        };
        let model = Path::new(job.flags.get(MODEL).context("missing model")?).canonicalize()?;
        let ids = Path::new(job.flags.get(IDS).context("missing prompt")?).canonicalize()?;
        let mut flags = job.flags.clone();
        flags.remove(IDS);
        flags.remove(MODEL);
        // --record forwards the engine flags and GPU_LOCK_HELD, sets the
        // Instruments time limit and registers the target group before exec.
        let mut cmd = tool("metal_trace_record.py");
        cmd.envs(flags)
            .env("SARAGOSSA_TRACE_CHROME", base.with_extension("chrome.json"))
            .arg("--record")
            .arg(template)
            .arg(recording_limit(job.timeout_secs))
            .arg(base.with_extension("trace"))
            .arg(binary)
            .arg("qwen4-greedy")
            .arg(model)
            .args(["--backend", "metal", "--timings", "--input-ids"])
            .arg(format!("@{}", ids.to_str().context("invalid prompt path")?))
            .arg("--max-tokens")
            .arg(self.tokens.to_string())
            .args(["--mtp-depth", "0"]);
        record_slot(&mut cmd, job.timeout_secs)?;
        ensure!(
            base.with_extension("trace").is_dir() && base.with_extension("chrome.json").is_file(),
            "missing Instruments or Chrome capture"
        );
        Ok(())
    }

    pub fn convert(&self, dir: &Path, stem: &str, length: usize) -> Result<String> {
        let mut cmd = tool("xctrace_to_perfetto.py");
        cmd.arg(dir.join(format!("{stem}.trace")))
            .args(["--process", "saragossa", "--window", "decode"])
            .arg(if self.shader_timeline {
                "--shader-timeline"
            } else {
                "--encoders"
            })
            .arg("--merge")
            .arg(dir.join(format!("{stem}.chrome.json")))
            .arg("--expect-steps")
            .arg(self.tokens.to_string())
            .arg("--top")
            .arg(self.top.to_string())
            .arg("-o")
            .arg(dir.join("decode.json"));
        if let Some(mode) = &self.counters {
            cmd.arg("--require-mode").arg(mode);
        }
        if let Some(ms) = self.untraced_ms {
            cmd.arg("--untraced-ms").arg(ms.to_string());
        }
        if let (Some(file), Some(arm)) = (&self.abba, &self.abba_arm) {
            cmd.arg("--abba")
                .arg(file)
                .arg("--abba-arm")
                .arg(arm)
                .arg("--abba-len")
                .arg(length.to_string());
        }
        let output = cmd.stderr(Stdio::inherit()).output()?;
        ensure!(
            output.status.success(),
            "Metal export or conversion failed ({})",
            output.status
        );
        let table = String::from_utf8(output.stdout)?;
        fs::write(dir.join("top.txt"), &table)?;
        Ok(table)
    }
}

// Leave xctrace up to a minute to save the trace before the watchdog
// kills the worker group. Short timeouts reserve half for saving.
fn recording_limit(timeout_secs: u64) -> String {
    if timeout_secs < 120 {
        format!("{}ms", timeout_secs * 500)
    } else {
        format!("{}s", timeout_secs - 60)
    }
}

fn tool(name: &str) -> Command {
    let mut cmd = Command::new("python3");
    cmd.args(["-I", "-B"]).arg(root().join("tools").join(name));
    cmd
}

// Keep the ordinary start gate and peak-competitor sampling alongside xctrace.
// Forward the gate protocol to the worker log for veto classification and retries.
fn record_slot(cmd: &mut Command, seconds: u64) -> Result<()> {
    let mut gate = tool("bench_gate.py")
        .arg("slot")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut lines = BufReader::new(gate.stdout.take().context("missing gate output")?).lines();
    let result = (|| {
        loop {
            let line = lines.next().context("Metal start gate failed")??;
            println!("{line}");
            if line == "XTASK_READY" {
                break;
            }
        }
        let output = process::timed_output(cmd, "xctrace", seconds)?;
        ensure!(
            output.status.success(),
            "xctrace record failed ({})",
            output.status
        );
        gate.stdin
            .as_mut()
            .context("missing gate input")?
            .write_all(b"end\n")?;
        Ok(())
    })();
    drop(gate.stdin.take());
    for line in lines {
        println!("{}", line?);
    }
    let status = gate.wait()?;
    result?;
    ensure!(status.success(), "Metal slot gate failed");
    Ok(())
}

#[test]
fn recording_limit_reserves_time_to_save_even_for_short_timeouts() {
    assert_eq!(recording_limit(1), "500ms");
    assert_eq!(recording_limit(119), "59500ms");
    assert_eq!(recording_limit(120), "60s");
    assert_eq!(recording_limit(3600), "3540s");
}
