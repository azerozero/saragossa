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
const RETRIES: usize = 2;

#[derive(Serialize, Deserialize)]
pub struct Progress {
    options: serde_json::Value,
    pub artifact: Artifact,
    pub valid_jobs: usize,
    pub excluded_jobs: usize,
    pub exclusions: Vec<Exclusion>,
    #[serde(default)]
    retry_counts: BTreeMap<usize, usize>,
    pub accepted: Vec<Accepted>,
}

#[derive(Serialize, Deserialize)]
pub struct Accepted {
    stem: String,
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
    ensure!(
        !o.out.join("PAUSE").exists() && !o.out.join("../PAUSE").exists(),
        "campaign paused"
    );
    Ok(())
}

impl Progress {
    pub fn open(o: &Options, jobs: &[Job], resume: bool) -> Result<Self> {
        if resume {
            let mut partial: Self = serde_json::from_reader(File::open(o.out.join(PARTIAL))?)?;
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
            // Older checkpoints only have the veto log. The first veto
            // belongs to the original attempt, subsequent ones cost a retry.
            let next = partial.valid_jobs + 1;
            let vetoes = partial.exclusions.iter().filter(|e| e.job == next).count();
            if vetoes > 0 {
                let used = partial.retry_counts.entry(next).or_insert(vetoes - 1);
                ensure!(*used >= vetoes - 1, "inconsistent retry count");
            }
            ensure!(
                partial.artifact == runner::prepare(o)?,
                "campaign artifact changed"
            );
            for (index, accepted) in partial.accepted.iter().enumerate() {
                let stem = &accepted.stem;
                ensure!(
                    stem.split_once("-retry-")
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
        let mut attempt = 0;
        let mut stem = format!("job-{index}");
        loop {
            process::check()?;
            check_pause(o)?;
            if let Some(used) = self.retry_counts.get_mut(&index) {
                ensure!(*used < RETRIES, "job-{index} retry limit reached");
                // Reserve the retry durably before requesting another ticket.
                *used += 1;
                self.checkpoint(o)?;
            }
            while o.out.join(format!("{stem}.log")).exists() {
                attempt += 1;
                stem = format!("job-{index}-retry-{attempt}");
            }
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
                Attempt::Excluded(exclusion) => {
                    let reason = format!(
                        "{stem} excluded at {}: {}",
                        exclusion.phase, exclusion.reason
                    );
                    self.exclusions.push(exclusion);
                    self.excluded_jobs += 1;
                    self.retry_counts.entry(index).or_default();
                    self.checkpoint(o)?;
                    writeln!(log, "{reason}")?;
                }
            }
        }
    }
}
