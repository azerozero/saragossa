//! Exclusive wall times for the row trunk, residual handoff and MTP seed.
//! The ordinary path specializes to `()` once per prefill. Both paths use
//! the same submissions, including next-chunk staging before the trunk wait.

use std::time::{Duration, Instant};

#[cfg(gpu_metal)]
use crate::{metal_backend, Result};

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Trunk,
    Residual,
    Seed,
}

pub(super) trait PrefillProfile: Sized {
    #[inline]
    fn rows(&mut self, _rows: usize) {}

    #[inline]
    fn span<T>(&mut self, _phase: Phase, run: impl FnOnce(&mut Self) -> T) -> T {
        run(self)
    }

    #[cfg(gpu_metal)]
    #[inline]
    fn submit(
        &mut self,
        command: &metal::CommandBufferRef,
        stage: Option<&mut dyn FnMut() -> bool>,
    ) -> Result<()> {
        match stage {
            Some(work) => metal_backend::commit_and_wait_with(command, work).map(|_| ()),
            None => metal_backend::commit_and_wait(command),
        }
    }
}

impl PrefillProfile for () {}

#[derive(Default)]
struct Measurements {
    wall: Duration,
    wait: Duration,
    gpu: Duration,
    calls: usize,
}

pub(super) struct PrefillTimings {
    since: Instant,
    phase: Phase,
    rows: usize,
    trunk: Measurements,
    residual: Duration,
    seed: Measurements,
}

impl PrefillTimings {
    fn new(since: Instant) -> Self {
        Self {
            since,
            phase: Phase::Trunk,
            rows: 0,
            trunk: Measurements::default(),
            residual: Duration::ZERO,
            seed: Measurements::default(),
        }
    }

    #[cfg(gpu_metal)]
    pub(super) fn run(
        mode: &str,
        tokens: usize,
        run: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let mut profile = Self::new(Instant::now());
        run(&mut profile)?;
        profile.switch(Phase::Trunk, Instant::now());
        stderrln!("{}", profile.report(mode, tokens));
        Ok(())
    }

    // Close the previous interval before opening the next. In particular
    // the residual visitor cannot charge the nested seed to both phases.
    fn switch(&mut self, next: Phase, now: Instant) {
        let elapsed = now.duration_since(self.since);
        match self.phase {
            Phase::Trunk => self.trunk.wall += elapsed,
            Phase::Residual => self.residual += elapsed,
            Phase::Seed => self.seed.wall += elapsed,
        }
        self.phase = next;
        self.since = now;
    }

    fn add_submission(&mut self, wait: Duration, gpu_ns: u64) {
        let stats = match self.phase {
            Phase::Seed => &mut self.seed,
            Phase::Trunk | Phase::Residual => &mut self.trunk,
        };
        stats.wait += wait;
        stats.gpu += Duration::from_nanos(gpu_ns);
        stats.calls += 1;
    }

    fn report(&self, mode: &str, tokens: usize) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let (trunk, seed) = (&self.trunk, &self.seed);
        format!(
            "qwen4_prefill_profile mode={mode} tokens={tokens} rows={} chunks={} seeds={} \
             wall_ms={:.3} trunk_ms={:.3} residual_ms={:.6} seed_ms={:.3} \
             waits={} host_wait_ms={:.3} trunk_wait_ms={:.3} seed_wait_ms={:.3} \
             trunk_gpu_ms={:.3} seed_gpu_ms={:.3}",
            self.rows,
            trunk.calls,
            seed.calls,
            ms(trunk.wall + self.residual + seed.wall),
            ms(trunk.wall),
            ms(self.residual),
            ms(seed.wall),
            trunk.calls + seed.calls,
            ms(trunk.wait + seed.wait),
            ms(trunk.wait),
            ms(seed.wait),
            ms(trunk.gpu),
            ms(seed.gpu),
        )
    }
}

impl PrefillProfile for PrefillTimings {
    fn rows(&mut self, rows: usize) {
        self.rows = rows;
    }

    fn span<T>(&mut self, phase: Phase, run: impl FnOnce(&mut Self) -> T) -> T {
        let previous = self.phase;
        self.switch(phase, Instant::now());
        let result = run(self);
        self.switch(previous, Instant::now());
        result
    }

    #[cfg(gpu_metal)]
    fn submit(
        &mut self,
        command: &metal::CommandBufferRef,
        stage: Option<&mut dyn FnMut() -> bool>,
    ) -> Result<()> {
        let wait = match stage {
            Some(work) => metal_backend::commit_and_wait_with_measured::<true>(command, work)?.1,
            None => metal_backend::commit_and_wait_measured::<true>(command)?,
        };
        self.add_submission(wait, metal_backend::command_buffer_gpu_ns(command));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ar_reports_only_trunk_and_its_wait() {
        let start = Instant::now();
        let mut profile = PrefillTimings::new(start);
        profile.rows(16);
        profile.add_submission(Duration::from_micros(750), 850_000);
        profile.switch(Phase::Trunk, start + Duration::from_millis(1));
        assert_eq!(
            profile.report("ar", 16),
            "qwen4_prefill_profile mode=ar tokens=16 rows=16 chunks=1 seeds=0 \
             wall_ms=1.000 trunk_ms=1.000 residual_ms=0.000000 seed_ms=0.000 \
             waits=1 host_wait_ms=0.750 trunk_wait_ms=0.750 seed_wait_ms=0.000 \
             trunk_gpu_ms=0.850 seed_gpu_ms=0.000"
        );
    }

    #[test]
    fn sums_chunks_without_counting_seed_as_residual_or_wait_as_extra_wall() {
        let start = Instant::now();
        let mut profile = PrefillTimings::new(start);
        profile.rows(2048);
        for offset in [0_u64, 10_000] {
            let at = |us: u64| start + Duration::from_micros(offset + us);
            profile.add_submission(Duration::from_millis(5), 6_000_000);
            profile.switch(Phase::Residual, at(7_000));
            profile.switch(Phase::Seed, at(7_001));
            profile.add_submission(Duration::from_millis(1), 1_500_000);
            profile.switch(Phase::Residual, at(9_001));
            profile.switch(Phase::Trunk, at(9_002));
        }
        profile.switch(Phase::Trunk, start + Duration::from_millis(20));
        assert_eq!(
            profile.report("mtp", 4095),
            "qwen4_prefill_profile mode=mtp tokens=4095 rows=2048 chunks=2 seeds=2 \
             wall_ms=20.000 trunk_ms=15.996 residual_ms=0.004000 seed_ms=4.000 \
             waits=4 host_wait_ms=12.000 trunk_wait_ms=10.000 seed_wait_ms=2.000 \
             trunk_gpu_ms=12.000 seed_gpu_ms=3.000"
        );
    }

    #[test]
    fn nested_scopes_restore_the_parent_on_error() {
        let mut profile = PrefillTimings::new(Instant::now());
        let result: std::result::Result<(), &str> = profile.span(Phase::Residual, |profile| {
            let result = profile.span(Phase::Seed, |profile| {
                profile.add_submission(Duration::from_micros(1), 500);
                Err("seed failed")
            });
            assert!(matches!(profile.phase, Phase::Residual));
            result
        });
        assert_eq!(result, Err("seed failed"));
        assert!(matches!(profile.phase, Phase::Trunk));
        assert_eq!(profile.seed.calls, 1);
        assert_eq!(profile.trunk.calls, 0);
    }

    #[test]
    fn disabled_scopes_run_once_and_propagate_errors() {
        let mut calls = 0;
        let result: std::result::Result<(), &str> = ().span(Phase::Residual, |profile| {
            profile.span(Phase::Seed, |_| {
                calls += 1;
                Err("seed failed")
            })
        });
        assert_eq!(calls, 1);
        assert_eq!(result, Err("seed failed"));
    }
}
