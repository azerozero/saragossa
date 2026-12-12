//! **Adaptive** MTP draft depth controller (GammaTune-style).
//!
//! Fixed-depth D2 MTP decode (`max_draft=2`) ≈ D1: the acceptance of the 2nd
//! draft token (pos-2) is NOT uniform. On some steps the deep draft
//! is accepted (one token gained), on others rejected (the draft+verify overhead of the
//! 2nd token is paid for nothing). The lever: choose the depth PER STEP. We
//! draft deep when pos-2 is *probably* accepted (easy regime,
//! repetitive/code), short otherwise.
//!
//! Policy (the simplest that captures the autocorrelation of acceptance):
//! an EMA of the "deep-acceptance" (was the 2nd draft accepted?) drives the
//! decision, with a **periodic probe** that forces a deep step even in the
//! supposedly short regime, to keep the EMA fresh (without a probe, once in
//! short mode pos-2 is never observed again, so the estimator freezes).
//!
//! **Byte-identity**: this controller decides ONLY *how many* tokens are
//! proposed. The exact trunk verifier decides *which* are accepted. The generated
//! sequence is therefore independent of the chosen depth (guaranteed by the oracle
//! `oracle_ids` OFF ≡ fixed depth ≡ adaptive). No added CPU readback: the
//! only signal consumed (acceptance) is already computed by the fused path.

/// Dynamically decides the MTP draft depth per decode step.
///
/// The state fits in a few scalars (no allocation, no GPU access):
/// the per-step call is negligible next to an MTP head forward.
#[derive(Clone, Debug)]
pub(super) struct AdaptiveDepthController {
    /// Depth cap (= `max_draft` of the run). The chosen depth is
    /// in `1..=cap`, bounded again by the number of remaining tokens.
    cap: usize,
    /// EMA smoothing (`alpha` ∈ ]0,1]): larger = more reactive, noisier.
    alpha: f32,
    /// Deep-acceptance threshold above which drafting deep "pays".
    threshold: f32,
    /// Forces a deep step every `probe_period` short steps (refreshes the EMA).
    probe_period: u32,
    /// EMA of the recent deep-acceptance (init 1.0 = optimistic, starts deep).
    ema_deep: f32,
    /// Number of consecutive short steps since the last deep step.
    steps_since_deep: u32,
    /// Total of the planned depths (for the effective average depth).
    total_depth: u64,
    /// Number of planned steps.
    steps: u64,
    /// Number of steps where a deep draft (≥ 2) was actually observed.
    deep_steps: u64,
}

impl AdaptiveDepthController {
    /// Builds a controller for a cap `cap` and hyperparameters.
    ///
    /// `alpha` is clamped to `]0,1]`, `probe_period` to `>= 1`, so that
    /// a degenerate environment configuration cannot freeze the policy.
    pub(super) fn new(cap: usize, alpha: f32, threshold: f32, probe_period: u32) -> Self {
        Self {
            cap: cap.max(1),
            alpha: alpha.clamp(f32::MIN_POSITIVE, 1.0),
            threshold,
            probe_period: probe_period.max(1),
            ema_deep: 1.0,
            steps_since_deep: 0,
            total_depth: 0,
            steps: 0,
            deep_steps: 0,
        }
    }

    /// Returns the draft depth to use at this step (`1..=cap`).
    ///
    /// `remaining` = tokens still to generate: the depth never exceeds this
    /// budget (a deep draft only makes sense if there is room to accept it).
    /// Records the choice for the feedback [`Self::observe`] and the
    /// average depth.
    pub(super) fn plan(&mut self, remaining: usize) -> usize {
        self.steps = self.steps.saturating_add(1);
        let ceiling = self.cap.min(remaining.max(1));
        if ceiling <= 1 {
            // No room for a deep draft: stays short, but counts the step
            // as "short" for the probe cadence.
            self.steps_since_deep = self.steps_since_deep.saturating_add(1);
            self.total_depth = self.total_depth.saturating_add(1);
            return 1;
        }
        // WHY the probe: in the short regime pos-2 is no longer observed; without a
        // deep step forced from time to time, the EMA freezes and we miss the return of an
        // easy (bursty) regime. `+1` because we decide BEFORE incrementing the counter.
        let force_probe = self.steps_since_deep.saturating_add(1) >= self.probe_period;
        let go_deep = self.ema_deep >= self.threshold || force_probe;
        let depth = if go_deep { ceiling } else { 1 };
        if depth >= 2 {
            self.steps_since_deep = 0;
        } else {
            self.steps_since_deep = self.steps_since_deep.saturating_add(1);
        }
        self.total_depth = self.total_depth.saturating_add(depth as u64);
        depth
    }

    /// Integrates the result of a step: the depth actually proposed and the number of
    /// accepted draft tokens (`0..=depth_used`).
    ///
    /// Updates the EMA only on a deep step (`depth_used >= 2`), the only case where
    /// pos-2 is observable: `deep_paid = 1` if the 2nd draft was accepted,
    /// otherwise `0` (including pos-1 rejected = deep draft paid for nothing).
    pub(super) fn observe(&mut self, depth_used: usize, accepted_drafts: usize) {
        if depth_used < 2 {
            return;
        }
        self.deep_steps = self.deep_steps.saturating_add(1);
        let deep_paid = if accepted_drafts >= 2 { 1.0 } else { 0.0 };
        self.ema_deep = (1.0 - self.alpha) * self.ema_deep + self.alpha * deep_paid;
    }

    /// Returns the run summary: (steps, deep steps, average depth, EMA).
    pub(super) fn summary(&self) -> AdaptiveDepthSummary {
        let avg_depth = if self.steps > 0 {
            self.total_depth as f32 / self.steps as f32
        } else {
            0.0
        };
        AdaptiveDepthSummary {
            steps: self.steps,
            deep_steps: self.deep_steps,
            avg_depth,
            ema_deep: self.ema_deep,
        }
    }
}

/// Summary of an adaptive run, for the effective average depth trace.
#[derive(Clone, Copy, Debug)]
pub(super) struct AdaptiveDepthSummary {
    /// Total number of planned decode steps.
    pub(super) steps: u64,
    /// Number of steps where a deep draft was proposed (pos-2 observed).
    pub(super) deep_steps: u64,
    /// Effective average depth (sum of depths / steps).
    pub(super) avg_depth: f32,
    /// Valeur finale de l'EMA de deep-acceptance.
    pub(super) ema_deep: f32,
}

#[cfg(test)]
mod tests {
    use super::AdaptiveDepthController;

    fn ctl(cap: usize) -> AdaptiveDepthController {
        // Sharp alpha, threshold 0.5, rare probe to isolate the EMA logic.
        AdaptiveDepthController::new(cap, 0.5, 0.5, 1_000)
    }

    #[test]
    fn plan_stays_shallow_when_no_budget() {
        let mut c = ctl(2);
        assert_eq!(c.plan(1), 1, "a single remaining token → never deep");
    }

    #[test]
    fn plan_starts_deep_optimistic() {
        // Initial EMA 1.0 ≥ threshold → first step deep when the budget allows.
        let mut c = ctl(2);
        assert_eq!(c.plan(8), 2);
    }

    #[test]
    fn ema_collapses_to_shallow_after_repeated_deep_rejections() {
        let mut c = ctl(2);
        // Hard regime: pos-2 is systematically rejected.
        for _ in 0..10 {
            let d = c.plan(8);
            // Pos-1 accepted but pos-2 rejected → accepted_drafts = 1.
            c.observe(d, 1);
        }
        // The EMA dropped below the threshold → the policy switches to short.
        assert_eq!(c.plan(8), 1, "after repeated pos-2 rejections, stays short");
    }

    #[test]
    fn ema_recovers_to_deep_in_easy_regime() {
        let mut c = ctl(2);
        // On force l'EMA bas d'abord.
        for _ in 0..10 {
            let d = c.plan(8);
            c.observe(d, 1);
        }
        assert_eq!(c.plan(8), 1);
        // Manual probe: a pos-2 is observed accepted several times in a row.
        for _ in 0..10 {
            c.observe(2, 2);
        }
        assert_eq!(c.plan(8), 2, "easy regime found again → deep again");
    }

    #[test]
    fn probe_forces_deep_after_period() {
        // Impossible threshold → never deep via the EMA; only the probe triggers.
        let mut c = AdaptiveDepthController::new(2, 0.5, 2.0, 3);
        // ema_deep=1.0 but threshold 2.0 → go_deep only through the probe.
        // Pas 1 : steps_since_deep=0, +1=1 <3 → court.
        assert_eq!(c.plan(8), 1);
        // Pas 2 : 1+1=2 <3 → court.
        assert_eq!(c.plan(8), 1);
        // Pas 3 : 2+1=3 >=3 → deep probe.
        assert_eq!(c.plan(8), 2);
        // After a deep step, the counter restarts.
        assert_eq!(c.plan(8), 1);
    }

    #[test]
    fn observe_ignores_shallow_steps() {
        let mut c = ctl(2);
        let before = c.summary().ema_deep;
        c.observe(1, 1); // short step → no pos-2 observation
        assert_eq!(c.summary().ema_deep, before);
        assert_eq!(c.summary().deep_steps, 0);
    }

    #[test]
    fn summary_tracks_average_depth() {
        let mut c = ctl(2);
        c.plan(8); // deep (2)
        c.plan(8); // deep (2)
        let s = c.summary();
        assert_eq!(s.steps, 2);
        assert!((s.avg_depth - 2.0).abs() < 1e-6);
    }

    #[test]
    fn cap_one_is_always_shallow() {
        let mut c = ctl(1);
        for _ in 0..5 {
            assert_eq!(c.plan(8), 1);
        }
    }
}
