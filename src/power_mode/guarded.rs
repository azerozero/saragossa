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
}

impl Guarded {
    pub fn new() -> Self {
        Self {
            duty: Regulator::new(),
            previous: None,
            cool_since: None,
            paused: true,
        }
    }

    /// The previous sample expired before this one could be published, so the
    /// admission gate was closed meanwhile: require the normal cooling interval
    /// and a low-share restart, as for an acquisition gap.
    pub fn reset_after_stale_publication(&mut self) {
        self.paused = true;
        self.cool_since = None;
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
                    // Resume at a low share; the regulator ramps up gradually.
                    self.duty.share = MIN_SHARE;
                }
            } else {
                self.cool_since = None;
            }
        }
        let anticipatory = PowerConfig {
            temp_c: config.temp_c - 3.0,
            ..config
        };
        let mut share = self.duty.push(
            anticipatory,
            Reading {
                temp_c: Some(predicted),
                watts: watts.filter(|w| w.is_finite() && *w >= 0.0),
            },
        );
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
            watts: 30.0,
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
    fn threshold_is_not_a_temperature_average() {
        let mut g = Guarded::new();
        assert!(step(&mut g, 0, 59.0, ThermalState::Nominal).paused);
    }
}
