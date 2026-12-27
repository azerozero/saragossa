use crate::abba::{distribution, sign_p, Arm, Block, Distribution, Take};
use serde::Serialize;

#[derive(Default, Serialize)]
pub struct Cell {
    pub blocks: Vec<Block>,
    pub takes: Vec<Take>,
}

#[derive(Serialize)]
pub struct Summary {
    pub a: Distribution,
    pub b: Distribution,
    pub speedup: f64,
    pub ratio_min_q1_median_q3_max: [f64; 5],
    pub p_raw: f64,
    pub p_log: f64,
    pub p_margin: f64,
    pub exact_95: Option<[f64; 2]>,
}

// For a null below the observed mean, an extreme permutation flips a
// subset whose centered sum is <= 0, or its complement. Include the empty
// subset. Invert that count for both tails of the constant log effect.
fn interval(d: &[f64]) -> Option<[f64; 2]> {
    let cases = 1usize << d.len();
    let rank = cases / 40;
    if rank == 0 {
        return None;
    }
    let mut means = (1..cases)
        .map(|mask| {
            d.iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, x)| x)
                .sum::<f64>()
                / f64::from(mask.count_ones())
        })
        .collect::<Vec<_>>();
    means.sort_by(f64::total_cmp);
    Some([means[rank - 1].exp(), means[means.len() - rank].exp()])
}

impl Cell {
    pub fn summarize(&self, margin: f64) -> anyhow::Result<Summary> {
        anyhow::ensure!(!self.blocks.is_empty(), "no completed blocks");
        let arm = |arm| {
            distribution(
                self.takes
                    .iter()
                    .filter(|t| !t.position.warm && t.position.arm == arm)
                    .map(|t| t.elapsed_ns() as f64)
                    .collect(),
            )
        };
        let d: Vec<_> = self.blocks.iter().map(|b| b.log_delta).collect();
        let raw: Vec<_> = self.blocks.iter().map(|b| b.mean_a_minus_b_ns).collect();
        let mut ratios: Vec<_> = self.blocks.iter().map(|b| b.speedup).collect();
        ratios.sort_by(f64::total_cmp);
        let quantile = |q: f64| {
            let at = (ratios.len() - 1) as f64 * q;
            let (lo, hi) = (ratios[at.floor() as usize], ratios[at.ceil() as usize]);
            lo + (hi - lo) * at.fract()
        };
        Ok(Summary {
            a: arm(Arm::A)?,
            b: arm(Arm::B)?,
            speedup: (d.iter().sum::<f64>() / d.len() as f64).exp(),
            ratio_min_q1_median_q3_max: [0., 0.25, 0.5, 0.75, 1.].map(quantile),
            p_raw: sign_p(&raw),
            p_log: sign_p(&d),
            p_margin: sign_p(&d.iter().map(|x| x - margin.ln()).collect::<Vec<_>>()),
            exact_95: interval(&d),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interval_inverts_the_complete_sign_space() {
        assert_eq!(interval(&[0.0; 3]), None);
        assert_eq!(interval(&[0.0; 12]), Some([1.0; 2]));
        let d = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32];
        let [lo, hi] = interval(&d).expect("invariant: six blocks");
        assert_eq!([lo, hi], [0.01_f64.exp(), 0.32_f64.exp()]);
    }

    #[test]
    fn tails_and_sample_standard_deviation() {
        assert_eq!(distribution(vec![]).unwrap_err().0, 0);
        assert_eq!(distribution(vec![1.]).unwrap_err().0, 1);
        assert!(Cell::default().summarize(1.).is_err());
        let stats = distribution(vec![1., 3., 2., 4.]).unwrap();
        assert_eq!((stats.median_ns, stats.p95_ns), (2.5, 4.0));
        assert!((stats.sd_ns - (5_f64 / 3.).sqrt()).abs() < 1e-12);
    }
}
