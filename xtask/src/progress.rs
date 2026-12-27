//! Durable campaign state. Only complete, validated jobs advance the schedule.
use crate::{
    abba::Take,
    cli::Options,
    process,
    runner::{self, Artifact, Attempt, Completed, Exclusion, Job},
    save,
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    os::fd::AsRawFd,
    path::Path,
};

const PARTIAL: &str = "partial.json";
const CHECKPOINT_VERSION: u64 = 2;
const RETRIES: usize = 2;

#[derive(Serialize, Deserialize)]
pub struct Progress {
    version: u64,
    options: serde_json::Value,
    pub artifact: Artifact,
    pub valid_jobs: usize,
    pub excluded_jobs: usize,
    pub exclusions: Vec<Exclusion>,
    retry_counts: BTreeMap<usize, usize>,
    pub accepted: Vec<Accepted>,
}

#[derive(Serialize, Deserialize)]
pub struct Accepted {
    pub stem: String,
    pub takes: Vec<Take>,
    pub sensors: Vec<serde_json::Value>,
}

pub fn replace(dir: &Path, name: &str, value: &impl Serialize) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.as_file().sync_all()?;
    file.persist(dir.join(name))?;
    Ok(())
}

pub fn options(path: &Path) -> Result<Options> {
    // Reject old campaigns before decoding their options or rotating failure.json.
    #[derive(Deserialize)]
    struct Header {
        version: Option<u64>,
    }
    let header: Header = serde_json::from_slice(&fs::read(path)?)?;
    let version = header.version.unwrap_or_default();
    ensure!(
        version >= CHECKPOINT_VERSION,
        "checkpoint from an older xtask, start a new campaign"
    );
    ensure!(
        version == CHECKPOINT_VERSION,
        "unsupported checkpoint version {version}"
    );
    let dir = path.parent().context("missing campaign directory")?;
    let o: Options = serde_json::from_reader(File::open(dir.join("options.json"))?)?;
    ensure!(
        path.canonicalize()? == o.out.join(PARTIAL).canonicalize()?,
        "resume from the original working directory with DIR/partial.json"
    );
    ensure!(
        !o.tests.is_empty() && matches!(o.blocks, 3 | 12) && o.timeout_secs > 0,
        "invalid saved options"
    );
    Ok(o)
}

pub fn open_log(o: &Options, resume: bool) -> Result<File> {
    let mut log = File::options()
        .create_new(!resume)
        .append(true)
        .open(o.out.join("campaign.log"))?;
    // SAFETY: log owns this open descriptor for the whole campaign.
    if unsafe { libc::flock(log.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(std::io::Error::last_os_error()).context("cannot lock campaign log");
    }
    ensure!(
        !o.out.join("results.json").exists(),
        "campaign already finished"
    );
    if resume {
        let failure = o.out.join("failure.json");
        if failure.exists() {
            let backup = o
                .out
                .join(format!("failure-{}.json", log.metadata()?.len()));
            fs::rename(failure, backup)?;
        }
        writeln!(log, "resuming from {PARTIAL}")?;
    }
    Ok(log)
}

pub fn check_pause(o: &Options) -> Result<()> {
    for dir in [o.out.clone(), o.out.join("..")] {
        ensure!(!dir.join("PAUSE").try_exists()?, "campaign paused");
        for entry in fs::read_dir(dir)? {
            ensure!(
                !entry?
                    .file_name()
                    .as_encoded_bytes()
                    .starts_with(b"PAUSE.quiet."),
                "campaign paused"
            );
        }
    }
    Ok(())
}

// Only reserved measurement retries may leave a job-N-retry-K.log. An
// interrupted original attempt can also leave a log without a job record.
fn attempt_stem(dir: &Path, job: usize, retry: bool) -> Result<String> {
    let kind = if retry { "retry" } else { "resume" };
    let mut number = usize::from(retry);
    loop {
        let stem = if number == 0 {
            format!("job-{job}")
        } else {
            format!("job-{job}-{kind}-{number}")
        };
        if !dir.join(format!("{stem}.log")).try_exists()?
            && !dir.join(format!("{stem}.json")).try_exists()?
        {
            return Ok(stem);
        }
        number += 1;
    }
}

impl Progress {
    fn check_retry_logs(&self, dir: &Path) -> Result<()> {
        let mut counts = BTreeMap::<usize, usize>::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(job) = name
                .strip_prefix("job-")
                .and_then(|s| s.strip_suffix(".log"))
                .and_then(|s| s.split_once("-retry-"))
                .and_then(|(job, _)| job.parse::<usize>().ok())
            else {
                continue;
            };
            if entry.file_type()?.is_file() {
                *counts.entry(job).or_default() += 1;
            }
        }
        for (job, logs) in counts {
            ensure!(
                self.retry_counts.get(&job).copied().unwrap_or_default() >= logs,
                "inconsistent retry count for job-{job}: found {logs} retry logs"
            );
        }
        Ok(())
    }

    pub fn open(o: &Options, jobs: &[Job], resume: bool) -> Result<Self> {
        if resume {
            // Read the current state under the campaign lock.
            let partial: Self = serde_json::from_reader(File::open(o.out.join(PARTIAL))?)?;
            ensure!(
                partial.version == CHECKPOINT_VERSION,
                "checkpoint version changed"
            );
            ensure!(
                partial.options == serde_json::to_value(o)?,
                "campaign options changed"
            );
            let saved = fs::read(o.out.join("schedule.json"))?;
            ensure!(
                saved == serde_json::to_vec_pretty(jobs)?,
                "schedule or prompt changed"
            );
            ensure!(
                partial.valid_jobs == partial.accepted.len()
                    && partial.valid_jobs <= jobs.len()
                    && partial.excluded_jobs == partial.exclusions.len(),
                "inconsistent partial counts"
            );
            // An interrupted retry can leave a log without a veto or result.
            partial.check_retry_logs(&o.out)?;
            ensure!(
                partial.artifact == runner::prepare(o)?,
                "campaign artifact changed"
            );
            for (index, accepted) in partial.accepted.iter().enumerate() {
                let stem = &accepted.stem;
                ensure!(
                    stem.split_once("-retry-")
                        .or_else(|| stem.split_once("-resume-"))
                        .map_or(stem.as_str(), |(name, _)| name)
                        == format!("job-{}", index + 1)
                        && !stem.contains('/'),
                    "unexpected partial job"
                );
                let record: Completed =
                    serde_json::from_reader(File::open(o.out.join(format!("{stem}.json")))?)?;
                ensure!(
                    record.artifact == partial.artifact && record.takes == accepted.takes,
                    "partial job differs from record"
                );
            }
            return Ok(partial);
        }
        save(&o.out, "schedule.json", &jobs)?;
        let artifact = runner::prepare(o)?;
        save(&o.out, "artifact.json", &artifact)?;
        let partial = Self {
            version: CHECKPOINT_VERSION,
            options: serde_json::to_value(o)?,
            artifact,
            valid_jobs: 0,
            excluded_jobs: 0,
            exclusions: vec![],
            retry_counts: BTreeMap::new(),
            accepted: vec![],
        };
        partial.checkpoint(o)?;
        Ok(partial)
    }

    pub fn checkpoint(&self, o: &Options) -> Result<()> {
        replace(&o.out, PARTIAL, self)
    }

    pub fn run(&mut self, o: &Options, job: &Job, index: usize, log: &mut File) -> Result<()> {
        loop {
            process::check()?;
            check_pause(o)?;
            if let Some(used) = self.retry_counts.get_mut(&index) {
                ensure!(*used < RETRIES, "job-{index} retry limit reached");
                // Reserve the retry durably before requesting another ticket.
                *used += 1;
                self.checkpoint(o)?;
            }
            let mut stem = attempt_stem(&o.out, index, self.retry_counts.contains_key(&index))?;
            match runner::locked(o, job, index, &stem)? {
                Attempt::Passed(completed) => {
                    ensure!(
                        completed.artifact == self.artifact,
                        "mixed executable identity"
                    );
                    self.accepted.push(Accepted {
                        stem,
                        takes: completed.takes,
                        sensors: completed.sensors,
                    });
                    self.valid_jobs += 1;
                    return Ok(());
                }
                Attempt::Excluded(mut exclusion) => {
                    let admission = exclusion.is_admission()
                        || (job.metal.is_some() && exclusion.phase == "start");
                    if admission {
                        if let Some(used) = self.retry_counts.get_mut(&index) {
                            // Move the evidence out of the retry namespace
                            // before returning this ticket's reservation.
                            stem = attempt_stem(&o.out, index, false)?;
                            let name = format!("{stem}.log");
                            fs::rename(o.out.join(&exclusion.log), o.out.join(&name))?;
                            exclusion.log = name;
                            *used -= 1;
                        }
                    } else {
                        self.retry_counts.entry(index).or_default();
                    }
                    let reason = format!(
                        "{stem} excluded at {}: {}",
                        exclusion.phase, exclusion.reason
                    );
                    self.exclusions.push(exclusion);
                    self.excluded_jobs += 1;
                    self.checkpoint(o)?;
                    writeln!(log, "{reason}")?;
                    ensure!(!admission, "{reason} (fix admission and resume)");
                }
            }
        }
    }
}
