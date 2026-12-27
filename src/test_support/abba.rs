//! Test-only wire format and paired statistics, also compiled by xtask.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const PREFIX: &str = "SARAGOSSA_ABBA_V1 ";

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Arm {
    A,
    B,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Slot {
    pub block: usize,
    pub slot: usize,
    pub arm: Arm,
    pub warm: bool,
}

/// A single-session probe warms both arms. A process per scored slot
/// instead warms that process on its own arm and exact prompt.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub block: usize,
    pub reverse: bool,
    pub warm_b_first: bool,
    pub single: Option<usize>,
}

impl Plan {
    pub fn order(self) -> &'static str {
        if self.reverse {
            "BAAB"
        } else {
            "ABBA"
        }
    }

    pub fn slots(self) -> Vec<Slot> {
        let slot = |slot, arm, warm| Slot {
            block: self.block,
            slot,
            arm,
            warm,
        };
        let mut slots = Vec::new();
        if self.single.is_none() {
            let (a, b) = if self.warm_b_first {
                (Arm::B, Arm::A)
            } else {
                (Arm::A, Arm::B)
            };
            slots.extend([slot(0, a, true), slot(1, b, true)]);
        }
        for (i, label) in self.order().bytes().enumerate() {
            let arm = if label == b'A' { Arm::A } else { Arm::B };
            if let Some(selected) = self.single {
                if selected != i {
                    continue;
                }
                slots.push(slot(i, arm, true));
            }
            slots.push(slot(i, arm, false));
        }
        slots
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Take {
    pub position: Slot,
    pub start_unix_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ns: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_ns: Option<u64>,
    pub prefill_ns: Option<u64>,
    pub first: u32,
    pub rows: usize,
    pub reused: usize,
    pub dispatch: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ResultLine {
    pub revision: String,
    pub endpoint: String,
    pub n: usize,
    pub prompt_sha256: String,
    pub takes: Vec<Take>,
}

pub fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn prompt_hash(ids: &[usize]) -> String {
    let mut hash = Sha256::new();
    for &id in ids {
        hash.update((id as u64).to_le_bytes());
    }
    hex(hash.finalize())
}

pub fn decode_endpoint(endpoint: &str) -> bool {
    matches!(endpoint, "decode-ar-moe" | "decode-mtp1-moe")
}

impl Take {
    /// Exactly one duration is required before scoring.
    pub fn elapsed_ns(&self) -> u64 {
        match (self.ttft_ns, self.decode_ns) {
            (Some(ns), None) | (None, Some(ns)) => ns,
            _ => 0,
        }
    }
}

impl ResultLine {
    pub fn validate(&self, plan: Plan) -> Result<(), &'static str> {
        let expected = plan.slots();
        if expected.is_empty() || self.takes.len() != expected.len() {
            return Err("missing or duplicate slots");
        }
        for (take, slot) in self.takes.iter().zip(expected) {
            if take.position != slot {
                return Err("incorrect order, block, warmup or slot");
            }
            if take.elapsed_ns() == 0
                || take.decode_ns.is_some() != decode_endpoint(&self.endpoint)
                || (take.decode_ns.is_some() && take.prefill_ns.is_some())
                || take
                    .prefill_ns
                    .is_some_and(|t| t == 0 || t > take.elapsed_ns())
                || take.rows == 0
                || take.rows >= self.n
                || take.reused != 0
            {
                return Err("invalid timing, partition or prefix reuse");
            }
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct Distribution {
    pub samples: usize,
    pub mean_ns: f64,
    pub median_ns: f64,
    pub p95_ns: f64,
    pub sd_ns: f64,
}

#[derive(Debug)]
pub struct InsufficientSamples(pub usize);

impl std::fmt::Display for InsufficientSamples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "sample standard deviation requires at least two observations, got {}",
            self.0
        )
    }
}

impl std::error::Error for InsufficientSamples {}

pub fn distribution(mut times: Vec<f64>) -> Result<Distribution, InsufficientSamples> {
    if times.len() < 2 {
        return Err(InsufficientSamples(times.len()));
    }
    times.sort_by(f64::total_cmp);
    let n = times.len();
    let mean_ns = times.iter().sum::<f64>() / n as f64;
    let variance = times.iter().map(|t| (t - mean_ns).powi(2)).sum::<f64>() / (n - 1) as f64;
    Ok(Distribution {
        samples: n,
        mean_ns,
        median_ns: (times[(n - 1) / 2] + times[n / 2]) / 2.0,
        p95_ns: times[(95 * n).div_ceil(100) - 1],
        sd_ns: variance.sqrt(),
    })
}

/// Exactly one sign per independent block, including ties. Callers limit
/// the frozen design to at most twelve blocks.
pub fn sign_p(deltas: &[f64]) -> f64 {
    let observed = deltas.iter().sum::<f64>().abs();
    let cases = 1usize << deltas.len();
    let extreme = (0..cases)
        .filter(|mask| {
            let sum: f64 = deltas
                .iter()
                .enumerate()
                .map(|(i, &d)| if mask & (1 << i) == 0 { d } else { -d })
                .sum();
            sum.abs() >= observed
        })
        .count();
    extreme as f64 / cases as f64
}

#[derive(Debug, Serialize)]
pub struct Block {
    pub block: usize,
    pub order: &'static str,
    pub mean_a_minus_b_ns: f64,
    pub log_delta: f64,
    pub speedup: f64,
}

pub fn score(plan: Plan, takes: &[Take]) -> Result<Block, &'static str> {
    let mut measured = takes.iter().filter(|t| !t.position.warm);
    let mut times = [0.0; 4];
    for (time, slot) in times.iter_mut().zip(
        (Plan {
            single: None,
            ..plan
        })
        .slots()
        .into_iter()
        .skip(2),
    ) {
        let t = measured.next().ok_or("missing scored slot")?;
        if t.position != slot || t.elapsed_ns() == 0 {
            return Err("invalid scored slot");
        }
        *time = t.elapsed_ns() as f64;
    }
    if measured.next().is_some() {
        return Err("duplicate scored slot");
    }
    let [a, b, c, d] = times;
    let (a1, a2, b1, b2) = if plan.reverse {
        (b, c, a, d)
    } else {
        (a, d, b, c)
    };
    let log_delta = ((a1 / b1).ln() + (a2 / b2).ln()) / 2.0;
    Ok(Block {
        block: plan.block,
        order: plan.order(),
        mean_a_minus_b_ns: ((a1 + a2) - (b1 + b2)) / 2.0,
        log_delta,
        speedup: log_delta.exp(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_seg_cpu_balanced_block_permutation() {
        assert_eq!(sign_p(&[0.0; 3]), 1.0);
        assert_eq!(sign_p(&[1.0; 3]), 0.25);
        assert_eq!(sign_p(&[-1.0; 12]), 2.0 / 4096.0);
        assert_eq!(sign_p(&[1.0, -1.0, 1.0]), 1.0);
        assert_eq!(sign_p(&[0.0, 1.0, 1.0]), 0.5);
    }

    #[test]
    fn reversed_order_preserves_the_contrast() {
        for reverse in [false, true] {
            let plan = Plan {
                block: 1,
                reverse,
                warm_b_first: true,
                single: None,
            };
            let mut line = ResultLine {
                revision: String::new(),
                endpoint: String::new(),
                n: 16,
                prompt_sha256: prompt_hash(&[1; 16]),
                takes: plan
                    .slots()
                    .into_iter()
                    .map(|position| Take {
                        position,
                        start_unix_ms: 1,
                        ttft_ns: Some(if position.arm == Arm::A { 10 } else { 5 }),
                        decode_ns: None,
                        prefill_ns: None,
                        first: 1,
                        rows: 4,
                        reused: 0,
                        dispatch: serde_json::Value::Null,
                    })
                    .collect(),
            };
            assert!(line.validate(plan).is_ok());
            let b = score(plan, &line.takes).expect("invariant: complete fixture");
            assert_eq!(b.mean_a_minus_b_ns, 5.0);
            assert!((b.speedup - 2.0).abs() < 1e-12);
            line.endpoint = "decode-ar-moe".into();
            assert!(line.validate(plan).is_err());
            for take in &mut line.takes {
                take.decode_ns = take.ttft_ns.take();
            }
            assert!(line.validate(plan).is_ok());
            let json = serde_json::to_string(&line).expect("invariant: serializable probe");
            assert!(json.contains("decode_ns") && !json.contains("ttft_ns"));
            let block = score(plan, &line.takes).expect("invariant: complete decode fixture");
            assert_eq!(block.speedup, b.speedup);
            line.takes[0].ttft_ns = Some(1);
            assert!(line.validate(plan).is_err());
            line.takes[0].ttft_ns = None;
            line.takes.swap(2, 5);
            assert!(line.validate(plan).is_err());
            line.takes.pop();
            assert!(line.validate(plan).is_err());
            assert!(score(plan, &line.takes).is_err());
        }
    }
}
