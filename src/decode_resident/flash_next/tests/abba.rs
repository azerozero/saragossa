//! Keep setup, admission, readback and serialization outside each probe's clock.
use super::DiagResult;
use crate::test_support::abba::{
    distribution, prompt_hash, score, sign_p, Arm, Plan, ResultLine, Slot, Take, PREFIX,
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(in crate::decode_resident::flash_next) struct Observation {
    pub ttft: Duration,
    pub prefill: Option<Duration>,
    pub first: u32,
    pub rows: usize,
    pub reused: usize,
    pub dispatch: serde_json::Value,
}

pub(in crate::decode_resident::flash_next) type Measured =
    Result<Observation, Box<dyn std::error::Error>>;

fn gate(phase: &str) -> DiagResult {
    let status = std::process::Command::new("python3")
        .args(["-I", "-B", "tools/bench_gate.py", phase])
        .status()?;
    if !status.success() {
        return Err(format!("measurement gate {phase} failed ({status})").into());
    }
    Ok(())
}

/// Direct libtest runs retain their original warm-up and block counts.
/// xtask supplies one frozen block, or one warm/measure pair per process.
pub(in crate::decode_resident::flash_next) fn run(
    ids: &[usize],
    endpoint: &str,
    blocks: usize,
    warm_b_first: bool,
    mut measure: impl FnMut(Slot) -> Measured,
) -> DiagResult {
    let external = std::env::var("XTASK_PLAN")
        .ok()
        .map(|s| serde_json::from_str::<Plan>(&s))
        .transpose()?;
    let single = blocks == 0;
    let profiled = super::super::profile::profile_requested();
    if profiled && external.is_some() {
        return Err("cannot score a profiled TTFT".into());
    }
    let mut first = [None; 2];
    let mut times = [Vec::new(), Vec::new()];
    let mut deltas = Vec::new();
    for index in 0..if external.is_some() { 1 } else { blocks.max(1) } {
        let plan = external.unwrap_or(Plan {
            block: index + 1,
            reverse: index % 2 == 1,
            warm_b_first,
            single: single.then_some(0),
        });
        if plan.single.is_some() != single || plan.warm_b_first != warm_b_first {
            return Err("wrong process or warm-up policy for this probe".into());
        }
        let mut line = ResultLine {
            revision: env!("SARAGOSSA_GIT_SHA").to_owned(),
            endpoint: endpoint.to_owned(),
            n: ids.len(),
            prompt_sha256: prompt_hash(ids),
            takes: Vec::new(),
        };
        for position in plan.slots() {
            if index != 0 && position.warm {
                continue;
            }
            if external.is_some() {
                gate("start")?;
            }
            let start_unix_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)?
                .as_millis()
                .try_into()?;
            let result = measure(position);
            if external.is_some() {
                gate("end")?;
            }
            let obs = result?;
            let arm = usize::from(position.arm == Arm::B);
            assert_eq!(
                *first[arm].get_or_insert(obs.first),
                obs.first,
                "unstable first token"
            );
            assert_eq!(obs.reused, 0, "expected a cold prefix");
            let ttft_ns = obs.ttft.as_nanos().try_into()?;
            if !position.warm {
                times[arm].push(ttft_ns as f64);
            }
            line.takes.push(Take {
                position,
                start_unix_ms,
                ttft_ns,
                prefill_ns: obs.prefill.map(|d| d.as_nanos().try_into()).transpose()?,
                first: obs.first,
                rows: obs.rows,
                reused: obs.reused,
                dispatch: obs.dispatch,
            });
        }
        if profiled {
            continue;
        }
        if external.is_some() {
            line.validate(plan)?;
            if first[0].is_some() && first[1].is_some() && first[0] != first[1] {
                return Err("first token identity mismatch between arms".into());
            }
        }
        if !single {
            deltas.push(score(plan, &line.takes)?.log_delta);
        }
        // libtest can leave its test name on the current stdout line.
        println!("\n{PREFIX}{}", serde_json::to_string(&line)?);
    }
    if !profiled && !single && external.is_none() {
        let [a, b] = times.map(distribution);
        println!(
            "{endpoint} A={a:?} B={b:?} paired_speedup={:.5} p_block={:.6}",
            (deltas.iter().sum::<f64>() / deltas.len() as f64).exp(),
            sign_p(&deltas)
        );
    }
    Ok(())
}
