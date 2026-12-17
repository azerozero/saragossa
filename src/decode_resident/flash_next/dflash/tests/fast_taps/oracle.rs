//! Local grouped-u4 oracle and evidence for slots outside the frozen bound.

use super::*;
use crate::quantization::bf16_round;

const PRE_RELATIVE: f64 = 1e-3;
const REPLAY_L2: f64 = 1e-6;

// Match metal_backend/tests/coop_moe.rs: BF16 operands and f32 accumulation.
fn project(weight: &Tensor, input: &[f32]) -> Vec<f32> {
    assert_eq!(weight.shape()[1], input.len());
    weight
        .data()
        .chunks_exact(input.len())
        .map(|weights| {
            weights
                .iter()
                .zip(input)
                .map(|(&w, &a)| bf16_round(w) * a)
                .sum()
        })
        .collect()
}

#[derive(Clone, Copy, serde::Serialize)]
struct SwiGlu {
    gate: f32,
    up: f32,
    pre: f32,
    post: f32,
}

impl SwiGlu {
    fn cpu(gate: f32, up: f32) -> Self {
        let pre = (gate / (1.0 + (-gate).exp())) * up;
        Self {
            gate,
            up,
            pre,
            post: bf16_round(pre),
        }
    }

    fn gpu([gate, up, pre, post]: [f32; 4]) -> Self {
        Self {
            gate,
            up,
            pre,
            post,
        }
    }
}

pub(super) struct Expert {
    hidden: Vec<SwiGlu>,
    down: Tensor,
    pub output: Vec<f32>,
}

impl Expert {
    pub fn new(ckpt: &Qwen4ExpCheckpoint, index: usize, id: u32, x: &[f32]) -> Result<Self> {
        let prefix = Qwen4ExpCheckpoint::layer_prefix(index);
        let weight =
            |name: &str| ckpt.expert(&format!("{prefix}mlp.switch_mlp.{name}_proj"), id as usize);
        let x: Vec<_> = x.iter().copied().map(bf16_round).collect();
        let gate = project(&weight("gate")?, &x);
        let up = project(&weight("up")?, &x);
        assert_eq!(gate.len(), up.len());
        let hidden: Vec<_> = gate
            .into_iter()
            .zip(up)
            .map(|(g, u)| SwiGlu::cpu(g, u))
            .collect();
        let down = weight("down")?;
        let output = project(&down, &hidden.iter().map(|h| h.post).collect::<Vec<_>>());
        Ok(Self {
            hidden,
            down,
            output,
        })
    }

    pub fn diagnose(&self, capture: &[[f32; 4]], actual: &[f32]) -> Diagnosis {
        assert_eq!(capture.len(), self.hidden.len());
        let mut coordinates = Vec::new();
        let mut rounded = Vec::with_capacity(capture.len());
        for (index, (&cpu, &sample)) in self.hidden.iter().zip(capture).enumerate() {
            let gpu = SwiGlu::gpu(sample);
            rounded.push(gpu.post);
            if gpu.post != cpu.post {
                coordinates.push(Coordinate::compare(index, cpu, gpu));
            }
        }
        // Replay the entire observed vector, including coordinates that agreed.
        // Keep the weights and the accumulation order of the original oracle.
        let down_replay = delta(actual, &project(&self.down, &rounded));
        let explained = !coordinates.is_empty()
            && coordinates
                .iter()
                .all(|c| c.crossing && c.pre_relative <= PRE_RELATIVE)
            && down_replay.relative_l2 <= REPLAY_L2;
        Diagnosis {
            coordinates,
            down_replay,
            explained,
        }
    }
}

#[derive(serde::Serialize)]
pub(super) struct Diagnosis {
    coordinates: Vec<Coordinate>,
    down_replay: Delta,
    pub explained: bool,
}

#[derive(serde::Serialize)]
struct Coordinate {
    index: usize,
    cpu: SwiGlu,
    gpu: SwiGlu,
    midpoint: f64,
    pre_relative: f64,
    adjacent: bool,
    crossing: bool,
}

impl Coordinate {
    fn compare(index: usize, cpu: SwiGlu, gpu: SwiGlu) -> Self {
        let (lo, hi) = if cpu.post < gpu.post {
            (cpu, gpu)
        } else {
            (gpu, cpu)
        };
        let midpoint = (f64::from(lo.post) + f64::from(hi.post)) / 2.0;
        let reference = f64::from(cpu.pre);
        let pre_relative =
            (reference - f64::from(gpu.pre)).abs() / reference.abs().max(f64::MIN_POSITIVE);
        // Widened BF16 neighbors differ by 2^16 in their f32 encodings, also
        // for negatives and across binades. An exact tie must round to even.
        let adjacent = lo.post.to_bits().abs_diff(hi.post.to_bits()) == 1 << 16;
        let crossing = adjacent
            && bf16_round(lo.pre).to_bits() == lo.post.to_bits()
            && bf16_round(hi.pre).to_bits() == hi.post.to_bits()
            && f64::from(lo.pre) <= midpoint
            && midpoint <= f64::from(hi.pre);
        Self {
            index,
            cpu,
            gpu,
            midpoint,
            pre_relative,
            adjacent,
            crossing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(pre: f32) -> [f32; 4] {
        // In f32, 1 + exp(-32) is exactly 1. Scaling by 32 preserves the tie.
        [32.0, pre / 32.0, pre, bf16_round(pre)]
    }

    #[test]
    fn cpu_midpoint_requires_adjacent_correctly_rounded_values() {
        // The lower endpoint is even. A tie can only explain that endpoint.
        let mid = 1.0 + 1.0 / 256.0;
        let tie = SwiGlu::cpu(32., mid / 32.);
        let above = SwiGlu::gpu(sample(mid + f32::EPSILON));
        assert!(Coordinate::compare(0, tie, above).crossing);
        assert!(!Coordinate::compare(0, tie, SwiGlu::gpu(sample(1.02))).adjacent);
        let wrong_side = SwiGlu {
            pre: mid - f32::EPSILON,
            ..above
        };
        assert!(!Coordinate::compare(0, tie, wrong_side).crossing);
        let wrong_tie = SwiGlu { pre: mid, ..above };
        assert!(!Coordinate::compare(0, tie, wrong_tie).crossing);
    }

    #[test]
    fn cpu_replay_requires_every_crossing_and_the_full_down_vector() -> Result<()> {
        let mid = (2.703125 + 2.71875) / 2.0;
        let (lo, hi) = (mid - 1e-5, mid + 1e-5);
        let inputs = [sample(lo), sample(0.5), sample(-hi)];
        let expert = Expert {
            hidden: inputs
                .into_iter()
                .map(|[g, u, ..]| SwiGlu::cpu(g, u))
                .collect(),
            down: Tensor::from_vec(vec![2, 3], vec![1., 2., 0., 0., -1., 1.])?,
            output: vec![3.703125, -3.21875],
        };
        let mut gpu = [sample(hi), sample(0.5), sample(-lo)];
        let actual = [3.71875, -3.203125];
        let evidence = expert.diagnose(&gpu, &actual);
        assert!(evidence.explained);
        assert_eq!(evidence.coordinates.len(), 2);
        assert_eq!(evidence.coordinates[1].index, 2);
        assert_eq!(evidence.down_replay.relative_l2, 0.0);
        assert!(!expert.diagnose(&inputs, &expert.output).explained);
        assert!(
            !expert
                .diagnose(&gpu, &[actual[0], actual[1] + 1e-4])
                .explained
        );
        // Adjacent outputs still straddle the midpoint, but one pre is too far.
        gpu[2] = sample(-2.703125);
        assert!(!expert.diagnose(&gpu, &actual).explained);
        Ok(())
    }
}
