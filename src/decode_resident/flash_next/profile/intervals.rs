//! CPU accounting for one step's half-open GPU encoder intervals.

use std::collections::BTreeMap;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Occupancy {
    pub(super) union_ns: u128,
    pub(super) overlap_ns: u128,
}

/// Compare totals before rounding, allowing 2% or 1 µs per step, whichever is larger.
pub(super) fn exceeds_overlap_tolerance(sum_ns: u128, reference_ns: u128, steps: u64) -> bool {
    let tolerance_ns = (reference_ns / 50).max(1_000 * u128::from(steps));
    sum_ns.saturating_sub(reference_ns) > tolerance_ns
}

struct Event {
    time: u64,
    brick: usize,
    stage: Option<usize>,
    start: bool,
}

#[derive(Default)]
pub(super) struct StepIntervals {
    events: Vec<Event>,
}

impl StepIntervals {
    /// Return the legacy duration, or zero for an invalid counter pair.
    pub(super) fn record(
        &mut self,
        brick: usize,
        stage: Option<usize>,
        begin: u64,
        end: u64,
    ) -> u128 {
        if begin == 0 || end == u64::MAX || end <= begin {
            return 0;
        }
        for (time, start) in [(begin, true), (end, false)] {
            self.events.push(Event {
                time,
                brick,
                stage,
                start,
            });
        }
        u128::from(end - begin)
    }

    /// Accumulate the slices between successive endpoints and return the
    /// first-to-last span, including gaps. No interval crosses a step boundary.
    pub(super) fn finish<const N: usize>(
        &mut self,
        bricks: &mut [Occupancy; N],
        mut mark_overlap: impl FnMut(usize),
    ) -> u128 {
        self.events.sort_unstable_by_key(|event| event.time);
        let Some(first) = self.events.first().map(|event| event.time) else {
            return 0;
        };
        let mut previous = first;
        let mut depth = [0_usize; N];
        let mut stages = BTreeMap::<usize, usize>::new();
        for event in self.events.drain(..) {
            if event.time > previous {
                let ns = u128::from(event.time - previous);
                let shared = depth.iter().filter(|&&n| n > 0).count() > 1;
                for (brick, &n) in bricks.iter_mut().zip(&depth) {
                    if n > 0 {
                        brick.union_ns += ns;
                        if shared {
                            brick.overlap_ns += ns;
                        }
                    }
                }
                if stages.len() > 1 {
                    for &stage in stages.keys() {
                        mark_overlap(stage);
                    }
                }
                previous = event.time;
            }
            // Multiple encoders can carry the same brick or stage. Keep it
            // active until the last such encoder ends, even for nested spans.
            if event.start {
                depth[event.brick] += 1;
                if let Some(stage) = event.stage {
                    *stages.entry(stage).or_default() += 1;
                }
            } else {
                depth[event.brick] -= 1;
                if let Some(stage) = event.stage {
                    let count = stages
                        .get_mut(&stage)
                        .expect("invariant: stage began before end");
                    *count -= 1;
                    if *count == 0 {
                        stages.remove(&stage);
                    }
                }
            }
        }
        u128::from(previous - first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_must_exceed_both_tolerances_across_completed_steps() {
        // Two short steps allow 2 µs in total, even above 2%.
        assert!(!exceeds_overlap_tolerance(12_000, 10_000, 2));
        assert!(exceeds_overlap_tolerance(12_001, 10_000, 2));
        // Over longer spans, exactly 2% is still within tolerance.
        assert!(!exceeds_overlap_tolerance(204_000, 200_000, 2));
        assert!(exceeds_overlap_tolerance(204_001, 200_000, 2));
        // Idle gaps can make the wall longer than the sum of brick unions.
        assert!(!exceeds_overlap_tolerance(90_000, 100_000, 1));
        assert!(!exceeds_overlap_tolerance(0, 0, 0));
    }

    #[test]
    fn overlapping_stages_share_one_brick_without_cross_brick_overlap() {
        let mut step = StepIntervals::default();
        let sum = step.record(0, Some(0), 30, 60)
            + step.record(0, Some(1), 20, 45)
            + step.record(0, Some(2), 10, 30);
        let mut bricks = [Occupancy::default()];
        let mut flags = [false; 3];
        assert_eq!(step.finish(&mut bricks, |i| flags[i] = true), 50);
        assert_eq!(sum, 75);
        assert_eq!(bricks[0].union_ns, 50);
        assert_eq!(bricks[0].overlap_ns, 0);
        assert_eq!(flags, [true; 3]);
    }

    #[test]
    fn nested_and_triple_overlaps_count_each_slice_once_per_brick() {
        let mut step = StepIntervals::default();
        step.record(0, Some(0), 10, 100);
        step.record(0, Some(0), 15, 20);
        step.record(1, Some(1), 30, 60);
        step.record(2, Some(2), 40, 70);
        let mut bricks = [Occupancy::default(); 3];
        let mut flags = [false; 3];
        assert_eq!(step.finish(&mut bricks, |i| flags[i] = true), 90);
        assert_eq!(bricks.map(|b| b.union_ns), [90, 30, 30]);
        assert_eq!(bricks.map(|b| b.overlap_ns), [40, 30, 30]);
        assert_eq!(flags, [true; 3]);
    }

    #[test]
    fn touching_repeated_and_disjoint_windows_do_not_flag_other_stages() {
        let mut step = StepIntervals::default();
        step.record(0, Some(0), 10, 30);
        step.record(0, Some(0), 15, 30);
        step.record(1, Some(1), 30, 40);
        step.record(0, Some(2), 60, 70);
        let mut bricks = [Occupancy::default(); 2];
        let mut flags = [false; 3];
        assert_eq!(step.finish(&mut bricks, |i| flags[i] = true), 60);
        assert_eq!(bricks.map(|b| b.union_ns), [30, 10]);
        assert_eq!(bricks.map(|b| b.overlap_ns), [0, 0]);
        assert_eq!(flags, [false; 3]);
        // A subsequent step with the same timestamps contributes independently.
        step.record(1, None, 10, 30);
        assert_eq!(step.finish(&mut bricks, |_| unreachable!()), 20);
        assert_eq!(bricks.map(|b| b.union_ns), [30, 30]);
        assert_eq!(bricks.map(|b| b.overlap_ns), [0, 0]);
    }

    #[test]
    fn invalid_pairs_cannot_extend_the_wall_or_mark_overlap() {
        let mut step = StepIntervals::default();
        let mut bricks = [Occupancy::default(); 2];
        for (begin, end) in [
            (0, 50),
            (25, 0),
            (u64::MAX, 1),
            (12, u64::MAX),
            (8, 8),
            (9, 8),
        ] {
            assert_eq!(step.record(0, Some(0), begin, end), 0);
        }
        assert_eq!(step.finish(&mut bricks, |_| unreachable!()), 0);
        step.record(0, Some(0), 10, u64::MAX);
        step.record(1, Some(1), 20, 30);
        assert_eq!(step.finish(&mut bricks, |_| unreachable!()), 10);
        assert_eq!(bricks.map(|b| b.union_ns), [0, 10]);
        assert_eq!(bricks.map(|b| b.overlap_ns), [0, 0]);
    }
}
