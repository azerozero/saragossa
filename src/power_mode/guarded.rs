//! Pure anticipatory controller: makes no numerical inference decision.
use super::{PowerConfig, Reading, Regulator, MIN_SHARE};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Decision {
    pub share: u8,
    pub paused: bool,
}

pub(super) struct Guarded {
    duty: Regulator,
    previous: Option<(Duration, f64)>,
    cool_since: Option<Duration>,
    paused: bool,
    /// The thermal history is unknown (start, sensor gap, stale publication or
    /// invalid reading): the next resume restarts at the minimum share. After
    /// an ordinary thermal pause the regulator, which kept running through the
    /// pause, keeps its share instead.
    restart_low: bool,
}

impl Guarded {
    pub fn new() -> Self {
        Self {
            duty: Regulator::new(),
            previous: None,
            cool_since: None,
            paused: true,
            restart_low: true,
        }
    }

    /// The previous sample expired before this one could be published, so the
    /// admission gate was closed meanwhile: require the normal cooling interval
    /// and a low-share restart, as for an acquisition gap.
    pub fn reset_after_stale_publication(&mut self) {
        self.paused = true;
        self.cool_since = None;
        self.restart_low = true;
    }

    pub fn push(
        &mut self,
        config: PowerConfig,
        now: Duration,
        max_temp: Option<f64>,
        watts: Option<f64>,
        state: ThermalState,
    ) -> Decision {
        let Some(temp) = max_temp.filter(|t| t.is_finite() && *t > 0.0 && *t < 150.0) else {
            self.previous = None;
            self.cool_since = None;
            self.paused = true;
            self.restart_low = true;
            return Decision {
                share: MIN_SHARE,
                paused: true,
            };
        };
        // A sampling gap (> 3 s) closed the admission gate downstream: treat it
        // as a pause, so reopening needs the normal cooling interval and restarts
        // at a low share instead of the share held before the gap.
        let gap = self.previous.is_some_and(|(at, _)| {
            now.checked_sub(at)
                .is_none_or(|dt| dt > Duration::from_secs(3))
        });
        if gap {
            self.paused = true;
            self.cool_since = None;
            self.restart_low = true;
        }
        let slope = self
            .previous
            .and_then(|(at, old)| {
                let dt = now.checked_sub(at)?.as_secs_f64();
                (dt > 0.0 && dt <= 3.0).then(|| ((temp - old) / dt).clamp(0.0, 5.0))
            })
            .unwrap_or(0.0);
        self.previous = Some((now, temp));
        // Two seconds of look-ahead, 1 °C margin below the target.
        let predicted = temp + slope * 2.0;
        if predicted >= config.temp_c - 1.0 || state == ThermalState::Critical {
            self.paused = true;
            self.cool_since = None;
        } else if self.paused {
            if temp <= config.temp_c - 5.0
                && matches!(state, ThermalState::Nominal | ThermalState::Fair)
            {
                let since = self.cool_since.get_or_insert(now);
                if now.saturating_sub(*since) >= Duration::from_secs(2) {
                    self.paused = false;
                    self.cool_since = None;
                    // NOTE: a thermal pause keeps the regulator's share, which
                    // already stepped down while the reading was hot. Forcing 10 %
                    // here held decode at 10-20 % for whole requests (C3 v4).
                    if std::mem::take(&mut self.restart_low) {
                        self.duty.share = MIN_SHARE;
                    }
                }
            } else {
                self.cool_since = None;
            }
        }
        let anticipatory = PowerConfig {
            temp_c: config.temp_c - 3.0,
            ..config
        };
        let held = self.duty.share;
        let mut share = self.duty.push(
            anticipatory,
            Reading {
                temp_c: Some(predicted),
                watts: watts.filter(|w| w.is_finite() && *w >= 0.0),
            },
        );
        if self.paused {
            // While admission is closed the regulator may step down but never
            // up: a long pause (e.g. `Critical` at a cool reading) must not
            // bank share for the resume.
            share = share.min(held);
            self.duty.share = share;
        }
        if state == ThermalState::Serious {
            share = share.min(25);
            self.duty.share = share;
        }
        Decision {
            share: if self.paused { MIN_SHARE } else { share },
            paused: self.paused,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> PowerConfig {
        PowerConfig {
            mode: super::super::Power::Guarded,
            temp_c: 60.0,
            watts: None,
        }
    }
    fn step(g: &mut Guarded, sec: u64, temp: f64, state: ThermalState) -> Decision {
        g.push(
            config(),
            Duration::from_secs(sec),
            Some(temp),
            Some(20.0),
            state,
        )
    }
    #[test]
    fn anticipates_rise_and_requires_sustained_cooling() {
        let mut g = Guarded::new();
        assert!(step(&mut g, 0, 50.0, ThermalState::Nominal).paused);
        assert!(!step(&mut g, 2, 50.0, ThermalState::Nominal).paused);
        assert!(step(&mut g, 3, 54.0, ThermalState::Nominal).paused);
        assert!(step(&mut g, 4, 54.0, ThermalState::Nominal).paused);
        assert!(step(&mut g, 5, 56.0, ThermalState::Nominal).paused);
        assert!(step(&mut g, 6, 54.0, ThermalState::Nominal).paused);
        assert!(!step(&mut g, 8, 54.0, ThermalState::Nominal).paused);
    }
    #[test]
    fn critical_and_invalid_readings_close_the_gate() {
        let mut g = Guarded::new();
        step(&mut g, 0, 40.0, ThermalState::Nominal);
        assert!(!step(&mut g, 2, 40.0, ThermalState::Nominal).paused);
        assert!(step(&mut g, 3, 40.0, ThermalState::Critical).paused);
        for temp in [None, Some(f64::NAN), Some(f64::INFINITY), Some(-1.0)] {
            assert!(
                g.push(
                    config(),
                    Duration::from_secs(4),
                    temp,
                    Some(1.0),
                    ThermalState::Nominal
                )
                .paused
            );
        }
    }
    #[test]
    fn recovery_from_serious_does_not_jump_to_accumulated_share() {
        let mut g = Guarded::new();
        for sec in 0..100 {
            step(&mut g, sec, 40.0, ThermalState::Nominal);
        }
        assert_eq!(step(&mut g, 100, 40.0, ThermalState::Serious).share, 25);
        assert_eq!(step(&mut g, 101, 40.0, ThermalState::Nominal).share, 26);
    }

    #[test]
    fn sampling_gap_requires_cooling_interval_and_low_share() {
        let mut g = Guarded::new();
        for sec in 0..100 {
            step(&mut g, sec, 40.0, ThermalState::Nominal);
        }
        let before = step(&mut g, 100, 40.0, ThermalState::Nominal);
        assert!(!before.paused && before.share > MIN_SHARE);
        // 5 s gap, then a reading just under target: stays paused.
        assert!(step(&mut g, 105, 58.0, ThermalState::Nominal).paused);
        assert!(step(&mut g, 106, 50.0, ThermalState::Nominal).paused);
        let resumed = step(&mut g, 108, 50.0, ThermalState::Nominal);
        assert!(!resumed.paused);
        assert!(resumed.share <= MIN_SHARE + 1);
    }

    #[test]
    fn stale_publication_requires_cooling_interval() {
        let mut g = Guarded::new();
        for sec in 0..100 {
            step(&mut g, sec, 40.0, ThermalState::Nominal);
        }
        // Acquired 1 s after the previous sample but published after it expired.
        g.reset_after_stale_publication();
        assert!(step(&mut g, 100, 40.0, ThermalState::Nominal).paused);
        assert!(step(&mut g, 101, 40.0, ThermalState::Nominal).paused);
        let resumed = step(&mut g, 102, 40.0, ThermalState::Nominal);
        assert!(!resumed.paused);
        assert!(resumed.share <= MIN_SHARE + 1);
    }

    #[test]
    fn thermal_pause_resumes_at_regulated_share_not_minimum() {
        let mut g = Guarded::new();
        for sec in 0..60 {
            step(&mut g, sec, 40.0, ThermalState::Nominal);
        }
        let before = step(&mut g, 60, 40.0, ThermalState::Nominal).share;
        assert!(before > 40);
        // Prefill-like spike: three hot seconds, then cooling.
        assert!(step(&mut g, 61, 61.0, ThermalState::Nominal).paused);
        step(&mut g, 62, 61.0, ThermalState::Nominal);
        step(&mut g, 63, 58.0, ThermalState::Nominal);
        assert!(step(&mut g, 64, 54.0, ThermalState::Nominal).paused);
        let resumed = step(&mut g, 66, 54.0, ThermalState::Nominal);
        assert!(!resumed.paused);
        // Stepped down while hot, but not reset to the 10 % floor.
        assert!(resumed.share > MIN_SHARE + 5 && resumed.share < before);
    }

    #[test]
    fn paused_regulator_never_climbs() {
        let mut g = Guarded::new();
        for sec in 0..60 {
            step(&mut g, sec, 40.0, ThermalState::Nominal);
        }
        let before = step(&mut g, 60, 40.0, ThermalState::Nominal).share;
        for sec in 61..68 {
            assert!(step(&mut g, sec, 40.0, ThermalState::Critical).paused);
        }
        step(&mut g, 68, 40.0, ThermalState::Nominal);
        step(&mut g, 69, 40.0, ThermalState::Nominal);
        let resumed = step(&mut g, 70, 40.0, ThermalState::Nominal);
        assert!(!resumed.paused);
        // Only the resume step itself may add one point.
        assert!(resumed.share <= before + 1);
    }

    #[test]
    fn startup_resumes_at_minimum_share() {
        let mut g = Guarded::new();
        step(&mut g, 0, 40.0, ThermalState::Nominal);
        assert!(step(&mut g, 2, 40.0, ThermalState::Nominal).share <= MIN_SHARE + 1);
    }

    fn ramp(cap: Option<f64>, watts: f64) -> u8 {
        let mut g = Guarded::new();
        let config = PowerConfig {
            watts: cap,
            ..config()
        };
        let mut share = 0;
        for sec in 0..60 {
            share = g
                .push(
                    config,
                    Duration::from_secs(sec),
                    Some(45.0),
                    Some(watts),
                    ThermalState::Nominal,
                )
                .share;
        }
        share
    }

    #[test]
    fn system_power_is_ignored_without_an_explicit_cap() {
        // 120 W is a normal inference draw on an M5 Max: no default cap applies.
        assert!(ramp(None, 120.0) > 50);
        // An explicit cap is honoured, and an unreachable one pins the floor.
        assert_eq!(ramp(Some(30.0), 120.0), MIN_SHARE);
        assert!(ramp(Some(150.0), 120.0) > 50);
    }

    #[test]
    fn threshold_is_not_a_temperature_average() {
        let mut g = Guarded::new();
        assert!(step(&mut g, 0, 59.0, ThermalState::Nominal).paused);
    }
}
