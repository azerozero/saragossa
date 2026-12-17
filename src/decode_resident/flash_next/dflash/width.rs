//! Verification rows include the anchor. Selector gaps cover only masked rows.

pub(super) const FULL_ROWS: usize = 8;
const SHORT_ROWS: usize = 4;

// Frozen for DF04: temperature 2.0 fitted on the calibration split (849
// fixed-eight cycles, modelled 90.2 vs 73.5 tok/s for fixed eight). Refit only
// from fixed-eight calibration traces. The top-two logistic is a proxy for conditional agreement
// with the target. No target score or acceptance from this cycle is available yet.
const GAP_TEMPERATURE: f32 = 2.0;
const VERIFY_BASE_MS: f32 = 11.3;
const VERIFY_ROW_MS: f32 = 2.26;
// Full proposal, rollback and append (35.05 ms wall minus 29.29 ms verify).
const NON_VERIFY_MS: f32 = 5.76;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Width {
    Eight,
    Four,
    #[default]
    Adaptive,
}

impl Width {
    pub(super) fn parse(value: Option<&str>) -> Option<Self> {
        match value.map(str::trim) {
            Some("8") => Some(Self::Eight),
            Some("4") => Some(Self::Four),
            None | Some("adaptive") => Some(Self::Adaptive),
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
            Self::Adaptive if tokens.len() <= short => tokens,
            Self::Adaptive if gaps.len() == tokens.len() && prefer_long(gaps) => tokens,
            Self::Adaptive => &tokens[..short],
        }
    }
}

fn cycle_ms(rows: usize) -> f32 {
    NON_VERIFY_MS + VERIFY_BASE_MS + VERIFY_ROW_MS * rows as f32
}

// P(a >= j) is the product of the first j conditional match probabilities.
// Compare expected committed inputs per ms, charging both arms the same draft.
fn prefer_long(gaps: &[f32]) -> bool {
    let mut prefix_probability = 1.0;
    let mut short = 1.0;
    let mut long = 1.0;
    for (index, &gap) in gaps.iter().enumerate() {
        if !gap.is_finite() || gap < 0.0 {
            return false;
        }
        prefix_probability /= 1.0 + (-gap / GAP_TEMPERATURE).exp();
        long += prefix_probability;
        if index < SHORT_ROWS - 1 {
            short += prefix_probability;
        }
    }
    long / cycle_ms(gaps.len() + 1) > short / cycle_ms(SHORT_ROWS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn width_defaults_to_adaptive_and_rejects_unknown_policies() {
        assert_eq!(Width::parse(None), Some(Width::Adaptive));
        assert_eq!(Width::parse(Some("8")), Some(Width::Eight));
        assert_eq!(Width::parse(Some("4")), Some(Width::Four));
        assert_eq!(Width::parse(Some("adaptive")), Some(Width::Adaptive));
        assert_eq!(Width::parse(Some("6")), None);
        assert_eq!(Width::parse(Some("auto")), None);
    }

    #[test]
    fn width_reserves_replacement_even_on_short_tails() {
        let tokens = [10, 11, 12, 13, 14, 15, 16];
        for remaining in 0_usize..=12 {
            let available = remaining.saturating_sub(1);
            for policy in [Width::Eight, Width::Four, Width::Adaptive] {
                let count = policy.draft_count(remaining);
                let cap = if policy == Width::Four { 3 } else { 7 };
                assert_eq!(count, available.min(cap));
                let drafted = &tokens[..count];
                for gap in [0.0, 20.0] {
                    let prefix = policy.prefix(drafted, &[gap; 7][..count]);
                    let shorten = policy == Width::Adaptive && gap == 0.0;
                    let expected = if shorten { count.min(3) } else { count };
                    assert_eq!(prefix, &tokens[..expected]);
                }
            }
        }
    }

    #[test]
    fn width_weights_early_gaps_and_falls_back_on_invalid_scores() {
        let tokens = [1, 2, 3, 4, 5, 6, 7];
        let width = |gaps: &[f32]| Width::Adaptive.prefix(&tokens, gaps).len() + 1;
        assert_eq!(width(&[0., 0., 0., 4., 4., 4., 4.]), 4);
        assert_eq!(width(&[5., 5., 5., 5., 0., 0., 0.]), 8);
        assert_eq!(width(&[1.; 7]), 4);
        assert_eq!(width(&[4.; 7]), 8);
        assert_eq!(width(&[]), 4);
        for invalid in [f32::NAN, f32::INFINITY, -1.0] {
            let mut gaps = [10.; 7];
            gaps[3] = invalid;
            assert_eq!(width(&gaps), 4);
        }
    }
}
