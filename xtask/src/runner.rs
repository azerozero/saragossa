//! One gpulock child owns the complete block, including all warmups.
use crate::{
    abba::{hex, prompt_hash, Plan, ResultLine, Take, PREFIX},
    cli::{Flags, Options, IDS, MODEL, PROFILE, ROWS},
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Artifact {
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
    pub artifact: Option<Artifact>,
    pub binary: Option<PathBuf>,
    pub expected_first: Option<u32>,
}

#[derive(Serialize, Deserialize)]
pub struct Completed {
    pub artifact: Artifact,
    pub takes: Vec<Take>,
    #[serde(skip)]
    pub sensors: Vec<serde_json::Value>,
}

fn sha(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    let mut input = File::open(path)?;
    let mut buf = vec![0; 1024 * 1024];
    loop {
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
    let out = cmd.output()?;
    ensure!(
        out.status.success(),
        "{cmd:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(String::from_utf8(out.stdout)?.trim().to_owned())
}

fn build() -> Result<PathBuf> {
    // Already inside the first ticket. Never acquire gpulock recursively.
    let text = output(
        Command::new("cargo")
            .args([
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
            .stderr(Stdio::inherit()),
    )?;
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

fn prepare(job: &Job) -> Result<Artifact> {
    if let Some(artifact) = &job.artifact {
        ensure!(
            sha(&artifact.path)? == artifact.sha256
                && model_files(&job.flags)? == artifact.model_files,
            "binary or checkpoint changed between blocks"
        );
        return Ok(artifact.clone());
    }
    let path = match &job.binary {
        Some(path) => path.clone(),
        None => build()?,
    };
    let mut revision = output(Command::new("git").args(["rev-parse", "HEAD"]))?;
    if !output(Command::new("git").args(["status", "--porcelain", "--untracked-files=no"]))?
        .is_empty()
    {
        revision.push_str("-dirty");
    }
    let files = model_files(&job.flags)?;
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
        sha256: sha(&path)?,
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
            .args(["-I", "-B", "tools/bench_gate.py", phase])
            .status()?
            .success(),
        "gate failed at {phase}"
    );
    Ok(())
}

fn libtest(binary: &Path, test: &str, flags: &Flags, plan: Option<Plan>) -> Result<String> {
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
    }
    let out = cmd.output().context("execute library test")?;
    io::stdout().write_all(&out.stdout)?;
    io::stderr().write_all(&out.stderr)?;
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
            .any(|l| l.contains("skip:")
                || l.contains("invalid timestamp pairs skipped")
                || l.contains("invalid GPU timestamp pairs skipped")),
        "skipped oracle or invalid profile in {test}"
    );
    ensure!(!stderr.contains(PREFIX), "unexpected result on stderr");
    Ok(stdout)
}

fn parse(text: &str, job: &Job, plan: Plan, revision: &str, flags: &Flags) -> Result<Vec<Take>> {
    let mut lines = text.lines().filter_map(|line| line.strip_prefix(PREFIX));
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
    let rows = flags[ROWS].parse::<usize>()?.max(1).min(job.n - 1);
    ensure!(
        line.takes.iter().all(|t| t.rows == rows),
        "memory guard changed partition"
    );
    Ok(line.takes)
}

fn run_tests(job: &Job, artifact: &Artifact) -> Result<Vec<Take>> {
    let mut flags = job.flags.clone();
    if job.mode != 0 {
        flags.insert("SARAGOSSA_FLASH_NEXT_PROFILE".into(), job.mode.to_string());
        flags.insert("SARAGOSSA_RUST_DECODE_PROFILE".into(), "1".into());
    }
    let Some(plan) = job.plan else {
        let text = libtest(&artifact.path, &job.test, &flags, None)?;
        if job.mode != 0 {
            ensure!(
                text.contains("ms/token") || text.contains("ms/step"),
                "missing profile measurements"
            );
            if job.test == PROFILE {
                ensure!(
                    text.contains(&format!("prefill {} tokens,", job.n))
                        && text.contains("invalid_pairs=0"),
                    "missing partition or profile length mismatch"
                );
            }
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
        let text = libtest(&artifact.path, &job.test, &flags, Some(current))?;
        for t in parse(&text, job, current, &artifact.revision, &flags)? {
            ensure!(
                *first.get_or_insert(t.first) == t.first,
                "first token identity mismatch"
            );
            takes.push(t);
        }
    }
    Ok(takes)
}

pub fn worker() -> Result<()> {
    ensure!(
        env::var_os("GPU_LOCK_HELD").is_some(),
        "worker requires gpulock"
    );
    let job: Job = serde_json::from_reader(io::stdin().lock())?;
    let artifact = prepare(&job)?;
    if let Some(path) = job.flags.get(IDS) {
        ensure!(Some(prompt(path, job.n)?) == job.prompt, "prompt changed");
    }
    gate("rest")?;
    let result = run_tests(&job, &artifact);
    gate("end")?;
    let takes = result?;
    ensure!(
        model_files(&job.flags)? == artifact.model_files && sha(&artifact.path)? == artifact.sha256,
        "checkpoint or executable changed during block"
    );
    let file = File::create_new(env::var_os("XTASK_RECORD").context("missing block path")?)?;
    serde_json::to_writer_pretty(
        file,
        &Completed {
            artifact,
            takes,
            sensors: vec![],
        },
    )?;
    Ok(())
}

pub fn locked(o: &Options, job: &Job, index: usize) -> Result<Completed> {
    let record = o.out.join(format!("job-{index}.json"));
    let log_path = o.out.join(format!("job-{index}.log"));
    let log = File::create_new(&log_path)?;
    let mut cmd = Command::new("python3");
    cmd.args([
        "-I",
        "-B",
        "tools/gpulock.py",
        "run",
        "--owner",
        &o.owner,
        "--prio",
        &o.prio.to_string(),
        "--",
        "nice",
        "-n",
        "10",
        "env",
        "CARGO_BUILD_JOBS=2",
    ])
    .arg(env::current_exe()?)
    .arg("__locked")
    .stdin(Stdio::piped())
    .stdout(log.try_clone()?)
    .stderr(log);
    for (name, _) in env::vars_os() {
        if name.to_str().is_some_and(|k| {
            k.starts_with("SARAGOSSA_") || k.starts_with("RETI_") || k.starts_with("XTASK_")
        }) {
            cmd.env_remove(name);
        }
    }
    cmd.env("XTASK_RECORD", &record).env("XTASK_OUT", &o.out);
    let mut child = cmd.spawn()?;
    let sent = serde_json::to_writer(child.stdin.take().context("missing worker stdin")?, job);
    let status = child.wait()?;
    let text = fs::read_to_string(&log_path)?;
    if job.mode != 0 || !status.success() {
        eprint!("{text}");
    }
    if !status.success() {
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
    sent?;
    let mut completed: Completed = serde_json::from_reader(File::open(record)?)?;
    completed.sensors = text
        .lines()
        .filter_map(|line| line.strip_prefix("XTASK_SENSOR "))
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    Ok(completed)
}
