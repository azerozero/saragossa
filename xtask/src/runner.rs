//! One gpulock child owns the complete block, including all warmups.
use crate::{
    abba::{hex, prompt_hash, Arm, Plan, ResultLine, Take, PREFIX},
    cli::{decode_probe, Flags, Options, AHEAD, IDS, MODEL, PROFILE, ROWS},
    process,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    env,
    fs::{self, File},
    io::{self, Read, Seek, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub(crate) fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("invariant: xtask is a workspace member")
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Baseline {
    pub path: PathBuf,
    pub sha256: String,
    pub revision: String,
    build: LibtestBuild,
}

// Older revisions cannot report their build settings from inside the probe.
// Keep Cargo's artifact metadata with the copied file and pin it on resume.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct LibtestBuild {
    profile_dir: String,
    profile: serde_json::Value,
    features: BTreeSet<String>,
}

impl LibtestBuild {
    fn read(binary: &Path, digest: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct Record {
            sha256: String,
            #[serde(flatten)]
            build: LibtestBuild,
        }

        let mut path = binary.as_os_str().to_owned();
        path.push(".build.json");
        let record: Record = serde_json::from_reader(
            File::open(&path).with_context(|| format!("open libtest build metadata {path:?}"))?,
        )
        .with_context(|| format!("invalid libtest build metadata {path:?}"))?;
        ensure!(
            record.sha256 == digest,
            "stale libtest build metadata {path:?}"
        );
        let build = record.build;
        let profile = &build.profile;
        ensure!(
            !build.profile_dir.is_empty()
                && profile["test"] == true
                && profile["opt_level"].is_string()
                && profile["debug_assertions"].is_boolean()
                && profile["overflow_checks"].is_boolean()
                && profile.get("debuginfo").is_some(),
            "incomplete Cargo libtest profile in {path:?}"
        );
        Ok(build)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Artifact {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<Box<Baseline>>,
    pub path: PathBuf,
    pub sha256: String,
    pub revision: String,
    pub model_sha256: Option<String>,
    pub model_files: Vec<(PathBuf, u64, u128)>,
    pub device: String,
}

#[derive(Serialize, Deserialize)]
pub struct Job {
    pub test: String,
    pub flags: Flags,
    pub arms: [Flags; 2],
    pub plan: Option<Plan>,
    pub endpoint: String,
    pub n: usize,
    pub prompt: Option<String>,
    pub mode: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metal: Option<crate::metal::Metal>,
    pub artifact: Option<Artifact>,
    pub timeout_secs: u64,
    pub expected_first: Option<u32>,
}

#[derive(Serialize, Deserialize)]
pub struct Completed {
    pub artifact: Artifact,
    pub takes: Vec<Take>,
    pub sensors: Vec<serde_json::Value>,
}

fn sha(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    let mut input = File::open(path)?;
    let mut buf = vec![0; 1024 * 1024];
    loop {
        process::check()?;
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hex(hash.finalize()))
}

fn model_files(flags: &Flags) -> Result<Vec<(PathBuf, u64, u128)>> {
    let mut files = vec![];
    if let Some(dir) = flags.get(MODEL) {
        for entry in fs::read_dir(dir).context("checkpoint directory")? {
            let path = entry?.path();
            if matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("safetensors" | "json" | "bin")
            ) {
                let info = path.metadata()?;
                files.push((
                    path,
                    info.len(),
                    info.modified()?
                        .duration_since(std::time::UNIX_EPOCH)?
                        .as_nanos(),
                ));
            }
        }
        files.sort();
        ensure!(!files.is_empty(), "no checkpoint files");
    }
    Ok(files)
}

fn output(cmd: &mut Command) -> Result<String> {
    let out = cmd.current_dir(root()).output()?;
    ensure!(
        out.status.success(),
        "{cmd:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(String::from_utf8(out.stdout)?.trim().to_owned())
}

fn build() -> Result<PathBuf> {
    let mut stdout = tempfile::tempfile()?;
    // The build runs in a background process group. Keep all three file
    // descriptors off the terminal, including when TOSTOP is set.
    let mut stderr = tempfile::tempfile()?;
    let status = process::run(
        Command::new("nice")
            .current_dir(root())
            .args([
                "-n",
                "10",
                "env",
                "CARGO_BUILD_JOBS=2",
                "cargo",
                "test",
                "--locked",
                "--release",
                "--lib",
                "-p",
                "saragossa",
                "--features",
                "metal,devtools",
                "--no-run",
                "--message-format=json-render-diagnostics",
            ])
            .stdin(Stdio::null())
            .stdout(stdout.try_clone()?)
            .stderr(stderr.try_clone()?),
        process::Group::Build,
    );
    stderr.rewind()?;
    let _ = io::copy(&mut stderr, &mut io::stderr());
    let status = status?;
    ensure!(status.success(), "release build failed");
    stdout.rewind()?;
    let mut text = String::new();
    stdout.read_to_string(&mut text)?;
    let mut paths = vec![];
    for line in text.lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        if row["reason"] == "compiler-artifact"
            && row["profile"]["test"] == true
            && row["target"]["name"] == "saragossa"
        {
            if let Some(path) = row["executable"].as_str() {
                paths.push(PathBuf::from(path));
            }
        }
    }
    ensure!(paths.len() == 1, "expected one library test executable");
    Ok(paths.remove(0))
}

pub fn prepare(o: &Options) -> Result<Artifact> {
    let path = match &o.binary {
        Some(path) => path.clone(),
        None => build()?,
    };
    let mut revision = output(Command::new("git").args(["rev-parse", "HEAD"]))?;
    if !output(Command::new("git").args(["status", "--porcelain", "--untracked-files=no"]))?
        .is_empty()
    {
        revision.push_str("-dirty");
    }
    let sha256 = sha(&path)?;
    let baseline = if let Some((rev, file)) = &o.baseline {
        let digest = sha(file)?;
        ensure!(
            digest != sha256 && rev != &revision,
            "expected two different revisions and binaries"
        );
        let build = LibtestBuild::read(file, &digest)?;
        let candidate = LibtestBuild::read(&path, &sha256)?;
        ensure!(
            build.profile_dir == candidate.profile_dir && build.profile == candidate.profile,
            "libtest build profiles differ"
        );
        ensure!(
            build.features == candidate.features,
            "libtest features differ"
        );
        Some(Box::new(Baseline {
            path: file.clone(),
            sha256: digest,
            revision: rev.clone(),
            build,
        }))
    } else {
        None
    };
    let files = model_files(&o.flags)?;
    let model_sha256 = if files.is_empty() {
        None
    } else {
        let mut hash = Sha256::new();
        for (file, _, _) in &files {
            hash.update(
                file.file_name()
                    .context("missing filename")?
                    .as_encoded_bytes(),
            );
            hash.update(sha(file)?);
        }
        Some(hex(hash.finalize()))
    };
    let device = output(Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]))?;
    Ok(Artifact {
        baseline,
        sha256,
        path,
        revision,
        model_sha256,
        model_files: files,
        device,
    })
}

pub fn prompt(path: &str, n: usize) -> Result<String> {
    let text = fs::read_to_string(path).with_context(|| format!("read IDs at {path}"))?;
    let ids = text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    ensure!(
        !ids.is_empty() && (n == 0 || ids.len() == n),
        "wrong prompt length for {n}"
    );
    Ok(prompt_hash(&ids))
}

fn gate(phase: &str) -> Result<()> {
    ensure!(
        Command::new("python3")
            .args(["-I", "-B"])
            .arg(root().join("tools/bench_gate.py"))
            .arg(phase)
            .status()?
            .success(),
        "gate failed at {phase}"
    );
    Ok(())
}

fn libtest(binary: &Path, job: &Job, flags: &Flags, plan: Option<Plan>) -> Result<String> {
    let test = &job.test;
    #[cfg(target_os = "macos")]
    let mut cmd = {
        // Keep peak footprint and RSS in the log, outside the test's clock.
        let mut time = Command::new("/usr/bin/time");
        time.arg("-l").arg(binary);
        time
    };
    #[cfg(not(target_os = "macos"))]
    let mut cmd = Command::new(binary);
    cmd.args([
        "--ignored",
        "--exact",
        test,
        "--nocapture",
        "--test-threads=1",
        "--color=never",
    ]);
    cmd.envs(flags);
    if let Some(p) = plan {
        cmd.env("XTASK_PLAN", serde_json::to_string(&p)?);
        if p.single.is_none() && decode_probe(test) {
            cmd.env(
                "XTASK_ENCODE_AHEAD_ARMS",
                serde_json::to_string(&decode_arms(&job.flags, &job.arms)?)?,
            );
        }
    }
    let out =
        process::timed_output(&mut cmd, test, job.timeout_secs).context("execute library test")?;
    ensure!(out.status.success(), "{test} failed ({})", out.status);
    let stdout = String::from_utf8(out.stdout)?;
    let stderr = String::from_utf8(out.stderr)?;
    let summaries: Vec<_> = stdout
        .lines()
        .filter(|l| l.starts_with("test result:"))
        .collect();
    ensure!(
        summaries.len() == 1
            && summaries[0].starts_with("test result: ok. 1 passed; 0 failed; 0 ignored;")
            && stdout.contains(&format!("test {test} ...")),
        "expected exactly one passing ignored test: {test}"
    );
    ensure!(
        !stdout
            .lines()
            .chain(stderr.lines())
            .any(|l| l.contains("skip:")),
        "skipped oracle in {test}"
    );
    ensure!(!stderr.contains(PREFIX), "unexpected result on stderr");
    Ok(stdout)
}

fn prefill_rows(flags: &Flags, n: usize) -> Result<usize> {
    let prefix = n
        .checked_sub(1)
        .filter(|n| *n > 0)
        .context("empty prefill prefix")?;
    let rows = flags
        .get(ROWS)
        .context("missing prefill rows")?
        .parse::<usize>()?;
    Ok(rows.max(1).min(prefix))
}

// With --nocapture the first print can share a line with libtest's banner.
// Keep records anchored so a marker in a diagnostic or payload is inert.
fn output_lines<'a>(text: &'a str, test: &str) -> impl Iterator<Item = &'a str> {
    let banner = format!("test {test} ... ");
    text.lines()
        .map(move |line| line.strip_prefix(&banner).unwrap_or(line))
}

fn parse(text: &str, job: &Job, plan: Plan, revision: &str, flags: &Flags) -> Result<Vec<Take>> {
    let mut lines = output_lines(text, &job.test).filter_map(|line| line.strip_prefix(PREFIX));
    let line: ResultLine = serde_json::from_str(lines.next().context("missing ABBA result")?)?;
    ensure!(lines.next().is_none(), "multiple ABBA results");
    ensure!(
        line.revision == revision
            && line.endpoint == job.endpoint
            && line.n == job.n
            && Some(&line.prompt_sha256) == job.prompt.as_ref(),
        "revision, endpoint or prompt identity mismatch"
    );
    line.validate(plan).map_err(anyhow::Error::msg)?;
    let rows = prefill_rows(flags, job.n)?;
    ensure!(
        line.takes.iter().all(|t| t.rows == rows),
        "memory guard changed partition"
    );
    Ok(line.takes)
}

fn validate_profile(text: &str, test: &str, n: usize, flags: &Flags) -> Result<()> {
    if test != PROFILE {
        let counts = text
            .split_whitespace()
            .filter_map(|s| s.strip_prefix("valid_pairs="))
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()?;
        if counts.is_empty() {
            ensure!(
                text.contains("ms/token") || text.contains("ms/step"),
                "missing profile measurements"
            );
        } else {
            ensure!(
                counts.iter().any(|&count| count > 0),
                "no valid profile timestamps"
            );
        }
        return Ok(());
    }
    let partition = output_lines(text, test)
        .find_map(|line| line.strip_prefix("prefill_partition "))
        .context("missing profile partition")?
        .split_whitespace();
    let count = |key: &str| -> Result<u64> {
        Ok(partition
            .clone()
            .find_map(|s| s.strip_prefix(key))
            .context("missing pair count")?
            .parse()?)
    };
    ensure!(count("valid_pairs=")? > 0, "no valid profile timestamps");
    ensure!(
        count("invalid_pairs=")? == 0 || text.contains("unavailable"),
        "incomplete profile reported as valid"
    );
    ensure!(
        text.contains(&format!("prefill {n} tokens,")),
        "profile length mismatch"
    );
    let dispatch = output_lines(text, test)
        .find_map(|line| line.strip_prefix("prefill_dispatch "))
        .context("missing profile dispatch evidence")?
        .split_whitespace();
    for (flag, label) in [
        ("SARAGOSSA_QWEN4_PREFILL_FAST", "fast"),
        ("SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED", "dn_scan"),
        ("SARAGOSSA_QWEN4_PREFILL_DN_PREWORK", "dn_prework"),
    ] {
        if let Some(value) = flags.get(flag) {
            let expected = format!("{label}={}", value == "1");
            ensure!(
                dispatch.clone().any(|token| token == expected),
                "profile dispatch mismatch for {flag}"
            );
        }
    }
    for (flag, label) in [
        ("SARAGOSSA_QWEN4_PREFILL_MOE_SEG", "seg_calls="),
        ("SARAGOSSA_QWEN4_QSA_ONEPASS", "onepass_rows="),
    ] {
        if let Some(value) = flags.get(flag) {
            let calls = dispatch
                .clone()
                .find_map(|s| s.strip_prefix(label))
                .context("missing dispatch count")?
                .parse::<usize>()?;
            ensure!(
                (calls > 0) == (value == "1"),
                "profile dispatch mismatch for {flag}"
            );
        }
    }
    Ok(())
}

fn decode_arms(flags: &Flags, arms: &[Flags; 2]) -> Result<[bool; 2]> {
    let setting = |arm: &Flags| match arm
        .get(AHEAD)
        .or_else(|| flags.get(AHEAD))
        .map(String::as_str)
    {
        Some("0") => Ok(false),
        None | Some("1") => Ok(true),
        _ => bail!("use 0 or 1 for {AHEAD}"),
    };
    Ok([setting(&arms[0])?, setting(&arms[1])?])
}

/// Check warm and scored slots before accepting a block. Replay this check
/// against the first take of the cell when reconstructing a resumed campaign.
pub fn validate_decode(
    test: &str,
    flags: &Flags,
    arms: &[Flags; 2],
    previous: Option<&Take>,
    takes: &[Take],
) -> Result<()> {
    if !decode_probe(test) {
        return Ok(());
    }
    let settings = decode_arms(flags, arms)?;
    let first = previous
        .or_else(|| takes.first())
        .context("missing decode take")?;
    let hash = first.dispatch["ids_sha256"]
        .as_str()
        .context("missing decode token hash")?;
    ensure!(
        hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "malformed decode token hash"
    );
    for take in takes {
        let d = &take.dispatch;
        let enabled = settings[usize::from(take.position.arm == Arm::B)];
        ensure!(
            d["encode_ahead"].as_bool() == Some(enabled),
            "decode arm mismatch"
        );
        ensure!(
            d["decode_tokens"] == 128 && d["decode_ns"].as_u64() == Some(take.elapsed_ns()),
            "invalid decode interval"
        );
        ensure!(
            take.first == first.first && d["ids_sha256"].as_str() == Some(hash),
            "decode token stream mismatch"
        );
    }
    Ok(())
}

impl Artifact {
    fn binaries_match(&self) -> Result<bool> {
        if let Some(a) = &self.baseline {
            if sha(&a.path)? != a.sha256 {
                return Ok(false);
            }
        }
        Ok(sha(&self.path)? == self.sha256)
    }

    fn executable(&self, arm: usize) -> (&Path, &str) {
        if let (0, Some(a)) = (arm, &self.baseline) {
            return (&a.path, &a.revision);
        }
        (&self.path, &self.revision)
    }
}

fn run_tests(job: &Job, artifact: &Artifact) -> Result<Vec<Take>> {
    let mut flags = job.flags.clone();
    if job.mode != 0 {
        flags.insert("SARAGOSSA_FLASH_NEXT_PROFILE".into(), job.mode.to_string());
        flags.insert("SARAGOSSA_RUST_DECODE_PROFILE".into(), "1".into());
    }
    let Some(plan) = job.plan else {
        let text = libtest(&artifact.path, job, &flags, None)?;
        if job.mode != 0 {
            validate_profile(&text, &job.test, job.n, &flags)?;
        }
        return Ok(vec![]);
    };
    let mut takes = vec![];
    let mut first = job.expected_first;
    for index in 0..if plan.single.is_some() { 4 } else { 1 } {
        let current = Plan {
            single: plan.single.map(|_| index),
            ..plan
        };
        // Single-session probes apply the A override in the test. Open
        // their session with B so opt-in pipelines are available.
        let arm = current
            .single
            .map_or(1, |i| usize::from(current.order().as_bytes()[i] == b'B'));
        flags.extend(job.arms[arm].clone());
        let (binary, revision) = artifact.executable(arm);
        let text = libtest(binary, job, &flags, Some(current))?;
        for t in parse(&text, job, current, revision, &flags)? {
            ensure!(
                *first.get_or_insert(t.first) == t.first,
                "first token identity mismatch"
            );
            takes.push(t);
        }
    }
    validate_decode(&job.test, &job.flags, &job.arms, None, &takes)?;
    Ok(takes)
}

pub fn worker() -> Result<()> {
    ensure!(
        env::var_os("GPU_LOCK_HELD").is_some(),
        "worker requires gpulock"
    );
    let job: Job = serde_json::from_reader(io::stdin().lock())?;
    let artifact = job.artifact.as_ref().context("missing prepared artifact")?;
    ensure!(
        artifact.binaries_match()? && model_files(&job.flags)? == artifact.model_files,
        "binary or checkpoint changed between blocks"
    );
    if let Some(path) = job.flags.get(IDS) {
        ensure!(Some(prompt(path, job.n)?) == job.prompt, "prompt changed");
    }
    gate("rest")?;
    let takes = if let Some(metal) = &job.metal {
        metal.record(&job, &artifact.path)?;
        Vec::new()
    } else {
        run_tests(&job, artifact)?
    };
    gate("end")?;
    ensure!(
        model_files(&job.flags)? == artifact.model_files && artifact.binaries_match()?,
        "checkpoint or executable changed during block"
    );
    let file = File::create_new(env::var_os("XTASK_RECORD").context("missing block path")?)?;
    serde_json::to_writer_pretty(
        file,
        &Completed {
            artifact: artifact.clone(),
            takes,
            sensors: vec![],
        },
    )?;
    Ok(())
}

#[derive(Serialize, Deserialize)]
pub struct Exclusion {
    pub job: usize,
    pub log: String,
    pub reason: String,
    pub phase: String,
    pub slot: Option<crate::abba::Slot>,
    pub sensors: Vec<serde_json::Value>,
    pub gate_faults: Vec<serde_json::Value>,
}

impl Exclusion {
    pub fn is_admission(&self) -> bool {
        self.phase == "rest"
            || (self.phase == "start" && self.slot.is_some_and(|s| s.slot == 0 && s.warm))
    }
}

#[derive(Deserialize)]
struct Veto {
    reason: String,
    phase: String,
    slot: Option<crate::abba::Slot>,
}

pub enum Attempt {
    Passed(Completed),
    Excluded(Exclusion),
}

pub fn locked(o: &Options, job: &Job, index: usize, stem: &str) -> Result<Attempt> {
    let record = o.out.join(format!("{stem}.json"));
    let log_path = o.out.join(format!("{stem}.log"));
    let log = File::create_new(&log_path)?;
    // A large job can fill a pipe while gpulock waits for its ticket.
    // Keep the parent free to forward interruptions during that wait.
    let mut input = tempfile::tempfile()?;
    serde_json::to_writer(&mut input, job)?;
    input.rewind()?;
    // The Metal lock holder registers an after_child hook. It outlives both
    // the worker watchdog and the Instruments launcher on interruption.
    let lock = if job.metal.is_some() {
        "tools/metal_trace_record.py"
    } else {
        "tools/gpulock.py"
    };
    let mut cmd = Command::new("python3");
    cmd.args(["-I", "-B"])
        .arg(root().join(lock))
        .args([
            "run",
            "--owner",
            &o.owner,
            "--prio",
            &o.prio.to_string(),
            "--",
        ])
        .env_remove("CARGO_BUILD_JOBS")
        .arg(env::current_exe()?)
        .arg("__locked")
        .stdin(input)
        .stdout(log.try_clone()?)
        .stderr(log);
    for (name, _) in env::vars_os() {
        if name.to_str().is_some_and(|k| {
            k.starts_with("SARAGOSSA_") || k.starts_with("RETI_") || k.starts_with("XTASK_")
        }) {
            cmd.env_remove(name);
        }
    }
    cmd.env("XTASK_RECORD", &record)
        .env("XTASK_OUT", &o.out)
        // Bound the gate's exclusion at this controller, before gpulock
        // starts the worker. Its own launcher can be a real competitor.
        .env("XTASK_HARNESS_PID", std::process::id().to_string())
        .env(
            "XTASK_ALLOW_DAEMONS",
            serde_json::to_string(&o.allow_daemons)?,
        );
    let status = process::run(&mut cmd, process::Group::GpuLock)?;
    let text = fs::read_to_string(&log_path)?;
    if job.mode != 0 || !status.success() {
        // The job log remains authoritative if SIGHUP closed the terminal.
        let _ = io::stderr().write_all(text.as_bytes());
    }
    let records = |prefix: &str| {
        output_lines(&text, &job.test)
            .filter_map(|line| line.strip_prefix(prefix))
            .map(serde_json::from_str)
            .collect::<serde_json::Result<Vec<_>>>()
    };
    let sensors = records("XTASK_SENSOR ")?;
    if !status.success() {
        if let Some(line) =
            output_lines(&text, &job.test).find_map(|line| line.strip_prefix("XTASK_VETO "))
        {
            let veto: Veto = serde_json::from_str(line)?;
            ensure!(
                matches!(veto.phase.as_str(), "rest" | "start" | "slot" | "end"),
                "unknown veto phase: {}",
                veto.phase
            );
            return Ok(Attempt::Excluded(Exclusion {
                job: index,
                log: format!("{stem}.log"),
                reason: veto.reason,
                phase: veto.phase,
                slot: veto.slot,
                sensors,
                gate_faults: records("XTASK_GATE_FAULT ")?,
            }));
        }
        let cause = text
            .lines()
            .rev()
            .find(|line| line.starts_with("Error:"))
            .unwrap_or("worker failed");
        bail!(
            "{} ({status}): {cause}, see {}",
            job.test,
            log_path.display()
        );
    }
    let mut completed: Completed = serde_json::from_reader(File::open(record)?)?;
    completed.sensors = sensors;
    Ok(Attempt::Passed(completed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_pins_both_binaries_and_selects_the_matching_revision() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let a = dir.path().join("a");
        let b = dir.path().join("b");
        fs::write(&a, "A")?;
        fs::write(&b, "B")?;
        let artifact = Artifact {
            baseline: Some(Box::new(Baseline {
                path: a.clone(),
                revision: "main".into(),
                sha256: sha(&a)?,
                build: LibtestBuild {
                    profile_dir: "release".into(),
                    profile: serde_json::json!({"test": true}),
                    features: BTreeSet::new(),
                },
            })),
            path: b.clone(),
            revision: "candidate".into(),
            sha256: sha(&b)?,
            model_sha256: None,
            model_files: vec![],
            device: String::new(),
        };
        assert_eq!(artifact.executable(0), (a.as_path(), "main"));
        assert_eq!(artifact.executable(1), (b.as_path(), "candidate"));
        assert!(artifact.binaries_match()?);
        fs::write(&a, "changed")?;
        assert!(!artifact.binaries_match()?);
        fs::write(&a, "A")?;
        fs::write(&b, "changed")?;
        assert!(!artifact.binaries_match()?);
        Ok(())
    }

    #[test]
    fn decode_arms_inherit_the_engine_default_unless_overridden() -> Result<()> {
        let serial = Flags::from([(AHEAD.into(), "0".into())]);
        let ahead = Flags::from([(AHEAD.into(), "1".into())]);
        let arms = [Flags::new(), ahead];
        assert_eq!(decode_arms(&Flags::new(), &arms)?, [true, true]);
        assert_eq!(decode_arms(&serial, &arms)?, [false, true]);
        Ok(())
    }

    #[test]
    fn decode_rejects_matching_first_token_with_a_different_continuation() -> Result<()> {
        let test = "tests::decode_abba::qwen4_decode_ar_abba";
        let arms = ["0", "1"].map(|v| Flags::from([(AHEAD.into(), v.into())]));
        let plan = Plan {
            block: 1,
            reverse: false,
            warm_b_first: false,
            single: None,
        };
        let mut takes: Vec<_> = plan.slots().into_iter().map(|position| Take {
            position, first: 7, start_unix_ms: 10, ttft_ns: Some(123), decode_ns: None, prefill_ns: None, rows: 1, reused: 0,
            dispatch: serde_json::json!({"ids_sha256": prompt_hash(&[7,8]), "encode_ahead": position.arm == Arm::B,
                "decode_tokens": 128, "decode_ns": 123}),
        }).collect();
        let check = |previous: Option<&Take>, current: &[Take]| {
            validate_decode(test, &Flags::new(), &arms, previous, current)
        };
        check(None, &takes)?;
        let previous = takes[0].clone();
        for index in 0..takes.len() {
            let mut changed = takes.clone();
            changed[index].dispatch["ids_sha256"] = prompt_hash(&[7, 9]).into();
            assert!(check(None, &changed).is_err());
        }
        for take in &mut takes {
            take.position.block = 2;
            take.dispatch["ids_sha256"] = prompt_hash(&[7, 9]).into();
        }
        check(None, &takes)?;
        assert!(check(Some(&previous), &takes).is_err());
        takes[1].dispatch["encode_ahead"] = false.into();
        assert!(check(None, &takes).is_err());
        takes[1].dispatch["encode_ahead"] = true.into();
        takes[0].dispatch["ids_sha256"] = serde_json::Value::Null;
        assert!(check(None, &takes).is_err());
        Ok(())
    }

    #[test]
    fn prefill_partition_rejects_missing_rows_and_empty_prefixes() {
        let mut flags = Flags::new();
        assert!(prefill_rows(&flags, 4).is_err());
        flags.insert(ROWS.into(), "3".into());
        assert!(prefill_rows(&flags, 0).is_err());
        assert!(prefill_rows(&flags, 1).is_err());
        assert_eq!(prefill_rows(&flags, 3).unwrap(), 2);
        for rows in ["0", "1"] {
            flags.insert(ROWS.into(), rows.into());
            assert_eq!(prefill_rows(&flags, 3).ok(), Some(1));
        }
    }

    #[test]
    fn profile_accepts_libtest_banner_and_partial_gpu_timings() {
        let text = "test decode_resident::flash_next::tests::profile_qwen4_row_prefill ... prefill_dispatch fast=true seg_calls=0 onepass_rows=0 dn_scan=false dn_prework=false
prefill_partition requested=2048 actual=2048 steps=2 tail=0 invalid_pairs=1 valid_pairs=325
prefill 4096 tokens, rows 2048: 1.456557 s wall, GPU unavailable (invalid_pairs=1)
  PLE                      0.003 ms/token
Flash-Next profile: 1 invalid timestamp pairs skipped
  hyper-connections        unavailable (invalid_pairs=1)
  DeltaNet                 0.098 ms/token";
        let flags = Flags::from([
            ("SARAGOSSA_QWEN4_PREFILL_FAST".into(), "1".into()),
            ("SARAGOSSA_QWEN4_PREFILL_MOE_SEG".into(), "0".into()),
            ("SARAGOSSA_QWEN4_QSA_ONEPASS".into(), "0".into()),
            ("SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED".into(), "0".into()),
        ]);
        validate_profile(text, PROFILE, 4096, &flags).unwrap();
        let prefixed = text.replace(
            "prefill_partition",
            &format!("test {PROFILE} ... prefill_partition"),
        );
        validate_profile(&prefixed, PROFILE, 4096, &flags).unwrap();
        for bad in [
            text.replace("prefill_dispatch", "other_prefill_dispatch"),
            text.replace("prefill_partition", "other_prefill_partition"),
            text.replace("prefill_dispatch fast=true", "fast=true prefill_dispatch"),
            text.replace("valid_pairs=325", "valid_pairs=0"),
        ] {
            assert!(validate_profile(&bad, PROFILE, 4096, &flags).is_err());
        }
    }

    #[test]
    fn profile_ignores_labels_in_diagnostics() {
        let text = "prefill_dispatch fast=true
prefill_partition invalid_pairs=0 valid_pairs=10
prefill 4 tokens, rows 2: 1.0 ms/token";
        let flags = Flags::from([("SARAGOSSA_QWEN4_PREFILL_FAST".into(), "1".into())]);
        for label in ["prefill_dispatch", "prefill_partition"] {
            let prefixed = text.replace(label, &format!("diagnostic: {label}"));
            assert!(validate_profile(&prefixed, PROFILE, 4, &flags).is_err());

            let mentioned = format!("waiting for {label} output\n{text}");
            validate_profile(&mentioned, PROFILE, 4, &flags).unwrap();
        }
    }

    #[test]
    fn profile_cannot_silently_substitute_a_fallback() {
        let text = "prefill_dispatch fast=true seg_calls=0 onepass_rows=0 dn_scan=false dn_prework=false\nprefill_partition invalid_pairs=0 valid_pairs=10\nprefill 4 tokens, rows 2: 1.0 ms/token";
        for key in [
            "SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED",
            "SARAGOSSA_QWEN4_PREFILL_MOE_SEG",
            "SARAGOSSA_QWEN4_QSA_ONEPASS",
        ] {
            let mut flags = Flags::new();
            flags.insert(key.into(), "1".into());
            assert!(validate_profile(text, PROFILE, 4, &flags).is_err());
            flags.insert(key.into(), "0".into());
            assert!(validate_profile(text, PROFILE, 4, &flags).is_ok());
        }
    }
}
