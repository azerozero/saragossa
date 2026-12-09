//! Per-frame profile of TTS generation (`SARAGOSSA_TTS_INTERNAL_PROFILE=1`).
//!
//! Each phase accumulates its CPU wall time; with `SARAGOSSA_RUST_DECODE_PROFILE=1`
//! it also accumulates synchronized command buffers, CPU wait blocked
//! on the GPU, encoded dispatches and the GPU time timestamped by Metal.
//! These counters are global: with the overlapped codec
//! (`SARAGOSSA_TTS_CODEC_OVERLAP`), its command buffers mix with the phases
//! of the generation thread. When disabled: a single boolean test per phase.

use crate::Result;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) enum Phase {
    /// CPU draw of cb0 from the talker logits (penalty, top-k, top-p).
    Cb0Sample,
    /// CPU `small_to_mtp` projection of the code predictor inputs.
    CpProjection,
    /// Resident code predictor steps (encode, commit, wait, readback).
    CpSteps,
    /// CPU draw of the 15 codebooks.
    CpSample,
    /// CPU sum of the codec and text embeddings of the next talker input.
    InputEmbed,
    /// Resident talker step (28 layers and head in one command buffer).
    Talker,
    /// Frame callback: streaming codec and PCM emission.
    Codec,
}

const PHASES: [(&str, Phase); 7] = [
    ("cb0_sample", Phase::Cb0Sample),
    ("cp_projection", Phase::CpProjection),
    ("cp_steps", Phase::CpSteps),
    ("cp_sample", Phase::CpSample),
    ("input_embed", Phase::InputEmbed),
    ("talker", Phase::Talker),
    ("codec", Phase::Codec),
];

#[derive(Clone, Copy, Default)]
struct Totals {
    wall: Duration,
    command_buffers: u64,
    dispatches: u64,
    wait_ns: u64,
    gpu_ns: u64,
}

pub(super) struct FrameProfile {
    enabled: bool,
    totals: [Totals; PHASES.len()],
    started: Option<Instant>,
    /// Dispatches per source site and per phase, under
    /// `SARAGOSSA_RUST_DECODE_PROFILE_SITES=1`.
    sites: Option<Vec<SiteCounts>>,
}

#[cfg(gpu_metal)]
type SiteCounts = std::collections::HashMap<crate::metal_backend::DispatchProfileSite, u64>;
#[cfg(not(gpu_metal))]
type SiteCounts = ();

#[cfg(gpu_metal)]
fn sites_snapshot(enabled: bool) -> Option<SiteCounts> {
    enabled.then(crate::metal_backend::decode_profile_dispatch_sites_snapshot)
}

#[cfg(not(gpu_metal))]
fn sites_snapshot(_enabled: bool) -> Option<SiteCounts> {
    None
}

#[cfg(gpu_metal)]
fn gpu_counters() -> [u64; 4] {
    let (command_buffers, wait_ns, _, dispatches) = crate::metal_backend::decode_profile_snapshot();
    [
        command_buffers,
        dispatches,
        wait_ns,
        crate::metal_backend::decode_profile_gpu_ns(),
    ]
}

#[cfg(not(gpu_metal))]
fn gpu_counters() -> [u64; 4] {
    [0; 4]
}

impl FrameProfile {
    pub(super) fn new() -> Self {
        let enabled = super::tts_internal_profile_enabled();
        let sites =
            enabled && crate::runtime_flags::env_flag("SARAGOSSA_RUST_DECODE_PROFILE_SITES", false);
        Self {
            enabled,
            totals: [Totals::default(); PHASES.len()],
            started: enabled.then(Instant::now),
            sites: sites.then(|| vec![SiteCounts::default(); PHASES.len()]),
        }
    }

    /// Runs `work`, charging its cost to `phase`.
    pub(super) fn time<T>(&mut self, phase: Phase, work: impl FnOnce() -> Result<T>) -> Result<T> {
        if !self.enabled {
            return work();
        }
        let sites_before = sites_snapshot(self.sites.is_some());
        let before = gpu_counters();
        let started = Instant::now();
        let out = work();
        let wall = started.elapsed();
        let after = gpu_counters();
        #[cfg(gpu_metal)]
        if let (Some(before), Some(sites)) = (sites_before, self.sites.as_mut()) {
            let counts = &mut sites[phase as usize];
            for (site, count) in crate::metal_backend::decode_profile_dispatch_sites_snapshot() {
                let delta = count.saturating_sub(before.get(&site).copied().unwrap_or(0));
                if delta > 0 {
                    *counts.entry(site).or_insert(0) += delta;
                }
            }
        }
        #[cfg(not(gpu_metal))]
        let _ = sites_before;
        let delta = |index: usize| after[index].saturating_sub(before[index]);
        let totals = &mut self.totals[phase as usize];
        totals.wall += wall;
        totals.command_buffers += delta(0);
        totals.dispatches += delta(1);
        totals.wait_ns += delta(2);
        totals.gpu_ns += delta(3);
        out
    }

    /// Prints the average per-frame cost of each phase to stderr.
    pub(super) fn report(&self, mode: &str, frames: usize) {
        let Some(started) = self.started else {
            return;
        };
        let per = |value: f64| value / frames.max(1) as f64;
        let mut line = format!(
            "perf tts.frame mode={mode} frames={frames} total_ms_per_frame={:.3}",
            per(started.elapsed().as_secs_f64() * 1e3)
        );
        for (name, phase) in PHASES {
            let totals = self.totals[phase as usize];
            line.push_str(&format!(
                " {name}=wall:{:.3},cb:{:.2},disp:{:.0},wait:{:.3},gpu:{:.3}",
                per(totals.wall.as_secs_f64() * 1e3),
                per(totals.command_buffers as f64),
                per(totals.dispatches as f64),
                per(totals.wait_ns as f64 / 1e6),
                per(totals.gpu_ns as f64 / 1e6),
            ));
        }
        eprintln!("{line}");
        #[cfg(gpu_metal)]
        if let Some(sites) = &self.sites {
            for ((name, _), counts) in PHASES.iter().zip(sites) {
                let mut rows = counts.iter().collect::<Vec<_>>();
                rows.sort_by(|left, right| right.1.cmp(left.1));
                for (site, count) in rows {
                    eprintln!(
                        "perf tts.frame.site phase={name} per_frame={:.1} at {}:{}",
                        per(*count as f64),
                        site.file,
                        site.line
                    );
                }
            }
        }
    }
}
