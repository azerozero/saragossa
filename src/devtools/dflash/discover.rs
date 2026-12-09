//! DFlash drafter discovery without an environment variable.
//!
//! Order: `SARAGOSSA_RUST_DFLASH_DRAFT_DIR` (empty or `0` = disabled), then the
//! model's `dflash/` subfolder, then the Hugging Face cache. A discovered
//! drafter must pass [`load_dflash_draft_for_target`] and declare the same
//! vocabulary as the trunk, otherwise it is ignored with a warning.

use super::load_dflash_draft_for_target;
use crate::ModelConfig;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Variable that selects, or disables, the drafter.
pub const DFLASH_DRAFT_DIR_ENV: &str = "SARAGOSSA_RUST_DFLASH_DRAFT_DIR";
/// Conventional model subfolder that holds the drafter.
pub const DFLASH_SIBLING_DIR: &str = "dflash";

/// Selected drafter and a log sentence explaining the choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftResolution {
    /// Drafter directory, `None` to decode without it.
    pub dir: Option<PathBuf>,
    /// Explanation ready to be logged.
    pub note: String,
    /// Other compatible drafters, to try if loading `dir` fails.
    pub fallbacks: Vec<PathBuf>,
    /// True if the variable selects the drafter: DFlash is then forced.
    pub forced: bool,
}

/// A discovered (non-forced) drafter is enabled only on a dense BF16 target:
/// in the Nov. 21 measurements, DFlash beats MTP there (24.7 vs 21-22 tok/s) but
/// ties at 4 bits and loses on MoE.
pub fn dflash_beats_mtp(forced: bool, dense_bf16: bool) -> bool {
    forced || dense_bf16
}

/// Log line when a discovered drafter is skipped in favor of MTP.
pub const DFLASH_SKIPPED_NOTE: &str = "DFlash drafter available but MTP is faster on this target \
     (force with SARAGOSSA_RUST_DFLASH_DRAFT_DIR)";

/// Resolves the drafter of model `model_dir` (target `target`).
///
/// `env` is the value of [`DFLASH_DRAFT_DIR_ENV`]; `hf_cache` is the Hugging Face
/// hub folder, ignored when `None`.
pub fn resolve_dflash_draft(
    model_dir: &Path,
    target: &ModelConfig,
    env: Option<&OsStr>,
    hf_cache: Option<&Path>,
) -> DraftResolution {
    if let Some(value) = env {
        if value.is_empty() || value == "0" {
            return DraftResolution {
                dir: None,
                note: format!("DFlash: disabled by {DFLASH_DRAFT_DIR_ENV}"),
                forced: true,
                fallbacks: Vec::new(),
            };
        }
        let dir = PathBuf::from(value);
        return DraftResolution {
            note: format!("DFlash: drafter {} ({DFLASH_DRAFT_DIR_ENV})", dir.display()),
            dir: Some(dir),
            forced: true,
            fallbacks: Vec::new(),
        };
    }
    let mut warnings = Vec::new();
    let mut hf = hf_cache.map_or_else(Vec::new, |cache| find_in_hf_cache(cache, model_dir, target));
    let sibling = model_dir.join(DFLASH_SIBLING_DIR);
    if sibling.is_dir() {
        match check_compatible(target, &sibling) {
            Ok(()) => {
                return DraftResolution {
                    note: format!("DFlash: drafter {} (model subfolder)", sibling.display()),
                    dir: Some(sibling),
                    forced: false,
                    fallbacks: hf,
                }
            }
            Err(why) => warnings.push(format!("{} ignored ({why})", sibling.display())),
        }
    }
    if !hf.is_empty() {
        let hit = hf.remove(0);
        return DraftResolution {
            note: format!("DFlash: drafter {} (Hugging Face cache)", hit.display()),
            dir: Some(hit),
            forced: false,
            fallbacks: hf,
        };
    }
    let mut note = format!(
        "no DFlash drafter: MTP/AR decoding, possible gain with a DFlash 2 drafter in {} \
         or via {DFLASH_DRAFT_DIR_ENV}",
        sibling.display()
    );
    for warning in warnings {
        note.push_str(&format!("; warning: drafter {warning}"));
    }
    DraftResolution {
        dir: None,
        note,
        forced: false,
        fallbacks: Vec::new(),
    }
}

impl DraftResolution {
    /// Drafters to try in order: `dir`, then the fallbacks.
    pub fn candidates(&self) -> impl Iterator<Item = &Path> {
        self.dir.iter().chain(&self.fallbacks).map(PathBuf::as_path)
    }
}

/// First candidate that `load` accepts; each failure is logged.
pub fn first_loadable<'a, T, E: std::fmt::Display>(
    candidates: impl IntoIterator<Item = &'a Path>,
    mut load: impl FnMut(&Path) -> Result<T, E>,
) -> Option<(&'a Path, T)> {
    candidates.into_iter().find_map(|dir| match load(dir) {
        Ok(value) => Some((dir, value)),
        Err(err) => {
            eprintln!(
                "saragossa DFlash: drafter {} unusable ({err})",
                dir.display()
            );
            None
        }
    })
}

/// Hidden size, layers, vocabulary: can the drafter serve `target`?
fn check_compatible(target: &ModelConfig, dir: &Path) -> Result<(), String> {
    let info = load_dflash_draft_for_target(target, dir).map_err(|err| err.to_string())?;
    if info.vocab_size != 0 && info.vocab_size != target.vocab_size {
        return Err(format!(
            "vocab_size={} incompatible with the trunk ({})",
            info.vocab_size, target.vocab_size
        ));
    }
    // The loader requires these tensors: without them loading would fail later.
    let keys =
        crate::catalog::read_safetensors_keys(&info.weight_path).map_err(|err| err.to_string())?;
    for key in super::dflash_required_keys(&info) {
        if !keys.contains(&key) {
            return Err(format!("tensor {key} missing from the checkpoint"));
        }
    }
    Ok(())
}

/// Is the model name `base` alone, or `base` followed by recognized
/// quantization suffixes (`-4bit`, `-bf16`, `-mlx`...)? Rules out `-instruct`
/// and other derivatives.
fn is_same_model(name: &str, base: &str) -> bool {
    let Some(rest) = name.strip_prefix(base) else {
        return false;
    };
    rest.is_empty()
        || rest.strip_prefix('-').is_some_and(|rest| {
            rest.split('-').all(|part| {
                matches!(
                    part,
                    "mlx" | "bf16" | "fp16" | "fp8" | "nvfp4" | "mxfp4" | "mxfp8"
                ) || part
                    .strip_suffix("bit")
                    .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            })
        })
}

/// Lowercase model name: last segment of an HF snapshot
/// (`models--org--name/snapshots/rev`) or the folder name.
fn model_name(model_dir: &Path) -> String {
    let parts: Vec<_> = model_dir.iter().filter_map(OsStr::to_str).collect();
    let cached = parts
        .iter()
        .rposition(|part| part.starts_with("models--"))
        .and_then(|idx| parts[idx].rsplit("--").next());
    cached
        .or_else(|| parts.last().copied())
        .unwrap_or_default()
        .to_lowercase()
}

/// `base_model` declared by a drafter's README, lowercase, without organization.
fn base_model_name(snapshot: &Path) -> Option<String> {
    let readme = std::fs::read_to_string(snapshot.join("README.md")).ok()?;
    let mut lines = readme
        .lines()
        .skip_while(|line| line.trim_end() != "base_model:");
    lines.next()?;
    let entry = lines.next()?.trim().strip_prefix("- ")?;
    Some(entry.rsplit('/').next()?.trim().to_lowercase())
}

/// Compatible HF snapshots (lexicographic order) whose README declares a base
/// that identifies the model (`Qwen3.8-27B` for `Qwen3.8-27B-4bit`, not `-Instruct`).
fn find_in_hf_cache(cache: &Path, model_dir: &Path, target: &ModelConfig) -> Vec<PathBuf> {
    let name = model_name(model_dir);
    let mut snapshots = Vec::new();
    for repo in std::fs::read_dir(cache).into_iter().flatten().flatten() {
        if !repo.file_name().to_string_lossy().starts_with("models--") {
            continue;
        }
        for snap in std::fs::read_dir(repo.path().join("snapshots"))
            .into_iter()
            .flatten()
            .flatten()
        {
            snapshots.push(snap.path());
        }
    }
    snapshots.sort();
    snapshots.retain(|snap| {
        base_model_name(snap).is_some_and(|base| !base.is_empty() && is_same_model(&name, &base))
            && check_compatible(target, snap).is_ok()
    });
    snapshots
}
