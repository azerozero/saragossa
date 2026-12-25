//! Verification rows include the anchor. Selector gaps cover only masked rows.

pub(super) const FULL_ROWS: usize = 8;
const SHORT_ROWS: usize = 4;

// tools/flashnext/fit_dflash_width.py on DF04 calib.jsonl, 18 requests and
// 849 full eight-row cycles. Only proposals through the first mismatch
// contribute to the conditional target agreement fit.
const GAP_INTERCEPT: f32 = -1.160_555_8;
const GAP_SLOPE: f32 = 0.784_122_3;
const VERIFY_BASE_MS: f32 = 11.3;
const VERIFY_ROW_MS: f32 = 2.26;
// Full proposal, rollback and append (35.05 ms wall minus 29.29 ms verify).
const NON_VERIFY_MS: f32 = 5.76;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Width {
    Eight,
    Four,
    LegacyAdaptive,
    #[default]
    Adaptive,
}

impl Width {
    pub(super) fn parse(value: Option<&str>) -> Option<Self> {
        match value.map(str::trim) {
            Some("8") => Some(Self::Eight),
            Some("4") => Some(Self::Four),
            None | Some("adaptive") => Some(if crate::runtime_flags::qwen4_dflash_calibrated() {
                Self::Adaptive
            } else {
                Self::LegacyAdaptive
            }),
            _ => None,
        }
    }

    /// Reserve one output for the replacement or bonus. Adaptive pays for all
    /// available proposals before choosing a verification prefix.
    pub(super) fn draft_count(self, remaining: usize) -> usize {
        let rows = if self == Self::Four {
            SHORT_ROWS
        } else {
            FULL_ROWS
        };
        remaining.min(rows).saturating_sub(1)
    }

    pub(super) fn prefix<'a>(self, tokens: &'a [usize], gaps: &[f32]) -> &'a [usize] {
        let short = tokens.len().min(SHORT_ROWS - 1);
        match self {
            Self::Eight => tokens,
            Self::Four => &tokens[..short],
            Self::Adaptive | Self::LegacyAdaptive => {
                if gaps.len() != tokens.len() {
                    return &tokens[..short];
                }
                debug_assert!(tokens.len() < FULL_ROWS);
                &tokens[..best_count(gaps, self == Self::LegacyAdaptive)]
            }
        }
    }
}

fn cycle_ms(rows: usize) -> f32 {
    NON_VERIFY_MS + VERIFY_BASE_MS + VERIFY_ROW_MS * rows as f32
}

// P(a >= j) is the product of the first j conditional match probabilities.
// Charge every prefix the same draft. The anchor always commits, even
// when the remaining budget leaves no room for a proposal.
fn best_count(gaps: &[f32], legacy: bool) -> usize {
    let mut prefix_probability = 1.0;
    let mut expected = 1.0;
    let mut best_rate = 0.0;
    let mut best = 0;
    for (index, &gap) in gaps.iter().enumerate() {
        if !gap.is_finite() || gap < 0.0 {
            return gaps.len().min(SHORT_ROWS - 1);
        }
        let logit = if legacy {
            gap / 2.0
        } else {
            GAP_INTERCEPT + GAP_SLOPE * gap
        };
        prefix_probability /= 1.0 + (-logit).exp();
        expected += prefix_probability;
        let count = index + 1;
        let rows = count + 1;
        if legacy && rows != SHORT_ROWS && count != gaps.len() {
            continue;
        }
        let rate = expected / cycle_ms(rows);
        if rate > best_rate {
            best_rate = rate;
            best = count;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    const SWITCH: &str = "SARAGOSSA_QWEN4_DFLASH_CALIBRATED";
    const TOKENS: [usize; 7] = [10, 11, 12, 13, 14, 15, 16];

    #[test]
    fn dflash_width_defaults_to_adaptive_and_rejects_unknown_policies() {
        let mut env = crate::test_support::env_guard();
        env.remove(SWITCH);
        env.remove("RETI_QWEN4_DFLASH_CALIBRATED");
        assert_eq!(Width::parse(None), Some(Width::Adaptive));
        assert_eq!(Width::parse(Some("8")), Some(Width::Eight));
        assert_eq!(Width::parse(Some("4")), Some(Width::Four));
        assert_eq!(Width::parse(Some("adaptive")), Some(Width::Adaptive));
        assert_eq!(Width::parse(Some("6")), None);
        assert_eq!(Width::parse(Some("auto")), None);
    }

    #[test]
    fn dflash_width_kill_switch_restores_df04_only_for_adaptive() {
        let mut env = crate::test_support::env_guard();
        env.set(SWITCH, "0");
        assert_eq!(Width::parse(None), Some(Width::LegacyAdaptive));
        assert_eq!(Width::parse(Some("adaptive")), Some(Width::LegacyAdaptive));
        assert_eq!(Width::parse(Some("4")), Some(Width::Four));
        assert_eq!(Width::parse(Some("8")), Some(Width::Eight));
        let legacy = |gaps: &[f32]| Width::LegacyAdaptive.prefix(&TOKENS, gaps).len() + 1;
        assert_eq!(legacy(&[0., 0., 0., 4., 4., 4., 4.]), 4);
        assert_eq!(legacy(&[5., 5., 5., 5., 0., 0., 0.]), 8);
        assert_eq!(legacy(&[1.; 7]), 4);
        assert_eq!(legacy(&[4.; 7]), 8);
        env.set(SWITCH, "1");
        assert_eq!(Width::parse(None), Some(Width::Adaptive));
    }

    #[test]
    fn dflash_width_reserves_replacement_even_on_short_tails() {
        for remaining in 0_usize..=12 {
            let available = remaining.saturating_sub(1);
            for policy in [
                Width::Eight,
                Width::Four,
                Width::Adaptive,
                Width::LegacyAdaptive,
            ] {
                let count = policy.draft_count(remaining);
                let cap = if policy == Width::Four { 3 } else { 7 };
                assert_eq!(count, available.min(cap));
                let drafted = &TOKENS[..count];
                for gap in [0.0, 20.0] {
                    let prefix = policy.prefix(drafted, &[gap; 7][..count]);
                    let expected = match policy {
                        Width::Adaptive if gap == 0.0 => count.min(1),
                        Width::LegacyAdaptive if gap == 0.0 => count.min(3),
                        _ => count,
                    };
                    assert_eq!(prefix, &TOKENS[..expected]);
                }
            }
        }
    }

    #[test]
    fn dflash_width_increases_monotonically_through_every_width() {
        let mut seen = [false; FULL_ROWS + 1];
        let mut previous = 2;
        for step in 0..=80 {
            let gaps = [step as f32 / 10.0; 7];
            let prefix = Width::Adaptive.prefix(&TOKENS, &gaps);
            let width = prefix.len() + 1;
            assert!((previous..=FULL_ROWS).contains(&width));
            assert_eq!(prefix, &TOKENS[..width - 1]);
            seen[width] = true;
            previous = width;
        }
        assert!(seen[2..].iter().all(|&hit| hit));
    }

    #[test]
    fn dflash_width_weights_early_gaps_and_falls_back_on_invalid_scores() {
        let width = |gaps: &[f32]| Width::Adaptive.prefix(&TOKENS, gaps).len() + 1;
        assert_eq!(width(&[0., 0., 0., 4., 4., 4., 4.]), 2);
        assert_eq!(width(&[5., 5., 5., 5., 0., 0., 0.]), 5);
        assert_eq!(width(&[1.; 7]), 3);
        assert_eq!(width(&[2.; 7]), 4);
        assert_eq!(width(&[4.; 7]), 8);
        assert_eq!(width(&[]), 4);
        for invalid in [f32::NAN, f32::INFINITY, -1.0] {
            let mut gaps = [10.; 7];
            gaps[3] = invalid;
            assert_eq!(width(&gaps), 4);
        }
    }
}
