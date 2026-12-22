//! Developer-only GPU campaigns. No link to the engine or Metal.
#[path = "../../src/test_support/abba.rs"]
mod abba;
mod cli;
mod process;
mod progress;
mod runner;
mod stats;

use abba::{score, Plan};
use anyhow::{ensure, Context, Result};
use cli::{Options, HELP, IDS};
use progress::{replace, Progress};
use runner::{prompt, Job};
use serde::Serialize;
use sha2::{Digest, Sha256};
use stats::Cell;
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File},
    io::Write,
    path::Path,
};

fn save(dir: &Path, name: &str, value: &impl Serialize) -> Result<()> {
    let file = File::create_new(dir.join(name))?;
    serde_json::to_writer_pretty(file, value)?;
    Ok(())
}

fn schedule(o: &Options) -> Result<Vec<Job>> {
    let timed = o.command == "abba";
    let mut jobs = vec![];
    let modes = if o.command == "profile" {
        o.modes.as_slice()
    } else {
        &[0]
    };
    let mut prompts = BTreeMap::new();
    for &n in &o.lengths {
        if let Some(template) = &o.ids {
            let path = template.replace("{len}", &n.to_string());
            let hash = prompt(&path, n)?;
            prompts.insert(n, (path, hash));
        } else {
            ensure!(n == 0, "provide --ids or {IDS}");
        }
    }
    for i in 0..if timed { o.blocks } else { 1 } {
        let mut lengths = o.lengths.clone();
        if i % 2 == 1 {
            lengths.reverse();
        }
        for n in lengths {
            for test in &o.tests {
                let mut flags = o.flags.clone();
                let hash = prompts.get(&n).map(|(path, hash)| {
                    flags.insert(IDS.into(), path.clone());
                    hash
                });
                if o.command == "oracle" && test.ends_with("::qwen4_moe_seg_matches_grouped") {
                    // This probe can skip unsupported MPP unless explicitly requested.
                    flags.insert("SARAGOSSA_QWEN4_PREFILL_MOE_SEG".into(), "1".into());
                    flags.insert("SARAGOSSA_QWEN4_PREFILL_FAST".into(), "1".into());
                }
                for &mode in modes {
                    let plan = timed.then(|| {
                        let digest = Sha256::digest(format!("{}:{n}:{i}", o.seed));
                        Plan {
                            block: i + 1,
                            reverse: digest[0] & 1 == 1,
                            warm_b_first: o.endpoint() == "mtp1-qsa",
                            single: o.single().then_some(0),
                        }
                    });
                    jobs.push(Job {
                        test: test.clone(),
                        flags: flags.clone(),
                        arms: o.arms.clone(),
                        plan,
                        endpoint: o.endpoint().to_owned(),
                        n,
                        prompt: hash.cloned(),
                        mode,
                        artifact: None,
                        timeout_secs: o.timeout_secs,
                        expected_first: None,
                    });
                }
            }
        }
    }
    Ok(jobs)
}

fn campaign(o: &Options, log: &mut File, resume: bool) -> Result<()> {
    process::check()?;
    progress::check_pause(o)?;
    let jobs = schedule(o)?;
    let mut progress = Progress::open(o, &jobs, resume)?;
    let mut cells = BTreeMap::<usize, Cell>::new();
    let mut sensors = BTreeMap::new();
    for (index, mut job) in jobs.into_iter().enumerate() {
        let i = index + 1;
        job.expected_first = cells
            .get(&job.n)
            .and_then(|c| c.takes.first())
            .map(|t| t.first);
        job.artifact = Some(progress.artifact.clone());
        let previous = i <= progress.valid_jobs;
        if !previous {
            let label = format!(
                "job-{i} {} n={} mode={} {}",
                job.test,
                job.n,
                job.mode,
                job.plan.map_or(String::new(), |p| format!(
                    "block={} {}",
                    p.block,
                    p.order()
                ))
            );
            println!("{label}");
            writeln!(log, "{label}")?;
            progress.run(o, &job, i, log)?;
        }
        let completed = &progress.accepted[index];
        sensors.insert(i, completed.sensors.clone());
        if let Some(plan) = job.plan {
            let block = score(plan, &completed.takes).map_err(anyhow::Error::msg)?;
            let cell = cells.entry(job.n).or_default();
            ensure!(
                cell.blocks.len() + 1 == block.block,
                "duplicate or missing block"
            );
            let first = job
                .expected_first
                .or_else(|| completed.takes.first().map(|t| t.first))
                .context("missing first token")?;
            ensure!(
                completed.takes.iter().all(|t| t.first == first),
                "first token identity mismatch"
            );
            let line = format!(
                "  mean(A)-mean(B)={:.3} ms  paired={:.5}x",
                block.mean_a_minus_b_ns / 1e6,
                block.speedup
            );
            println!("{line}");
            writeln!(log, "{line}")?;
            cell.blocks.push(block);
            cell.takes.extend_from_slice(&completed.takes);
        }
        if !previous {
            progress.checkpoint(o)?;
            writeln!(log, "job-{i} passed")?;
        }
    }
    process::check()?;
    let mut summaries = BTreeMap::new();
    for (&n, cell) in &cells {
        ensure!(cell.blocks.len() == o.blocks, "incomplete cell");
        let s = cell.summarize(o.margin)?;
        let interval = s.exact_95.map_or_else(
            || "unbounded".to_owned(),
            |[lo, hi]| format!("[{lo:.5}, {hi:.5}]"),
        );
        let result = format!("n={n} blocks={} speedup={:.5}x p_log={:.6} p_raw={:.6} p_margin({})={:.6} 95%={interval}",
            cell.blocks.len(), s.speedup, s.p_log, s.p_raw, o.margin, s.p_margin);
        println!("{result}");
        writeln!(log, "{result}")?;
        for (arm, dist) in [("A", &s.a), ("B", &s.b)] {
            let line = format!(
                "  {arm} samples={} median={:.3} ms p95={:.3} ms SD={:.3} ms",
                dist.samples,
                dist.median_ns / 1e6,
                dist.p95_ns / 1e6,
                dist.sd_ns / 1e6
            );
            println!("{line}");
            writeln!(log, "{line}")?;
        }
        summaries.insert(n, s);
    }
    replace(
        &o.out,
        "results.json",
        &serde_json::json!({
            "status":"passed", "artifact":progress.artifact, "cells":cells, "summary":summaries,
            "options":o, "valid_jobs":progress.valid_jobs,
            "excluded_jobs":progress.excluded_jobs, "exclusions":progress.exclusions, "sensors_by_job":sensors
        }),
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["__locked"] {
        return runner::worker();
    }
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    ensure!(
        env::var_os("GPU_LOCK_HELD").is_none(),
        "start xtask outside gpulock to avoid a nested lock"
    );
    let resume = args[0] == "resume";
    let o = if resume {
        ensure!(args.len() == 2, "resume requires DIR/partial.json");
        progress::options(Path::new(&args[1]))?
    } else {
        let options = Options::parse(args.into_iter())?;
        fs::create_dir_all(options.out.parent().context("missing output parent")?)?;
        fs::create_dir(&options.out)
            .with_context(|| format!("use a new campaign directory: {}", options.out.display()))?;
        save(&options.out, "options.json", &options)?;
        options
    };
    println!("campaign {}", o.out.display());
    let mut log = progress::open_log(&o, resume)?;
    process::install()?;
    if o.command == "profile" {
        // TODO: Read per-brick unions and overlap guards once fix/qwen4-profile-union lands.
        let warning = "Profile reports encoder sums. Per-brick unions unavailable on this revision. Overlapping sums can exceed wall time.";
        eprintln!("{warning}");
        writeln!(log, "{warning}")?;
    }
    if let Err(e) = campaign(&o, &mut log, resume) {
        writeln!(log, "failed: {e:#}")?;
        replace(
            &o.out,
            "failure.json",
            &serde_json::json!({"status":"failed", "reason":format!("{e:#}")}),
        )?;
        return Err(e);
    }
    Ok(())
}
