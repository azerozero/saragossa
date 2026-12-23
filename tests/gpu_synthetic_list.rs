//! Guard the Metal requirement and the closed list in `gpu-synthetic.yml`.
//! Every ignored synthetic test must be listed or explicitly exempted.

use std::collections::BTreeSet;
use std::path::Path;

#[test]
fn synthetic_workflow_sets_required_metal_globally() {
    let workflow = include_str!("../.github/workflows/gpu-synthetic.yml");
    let (settings, _) = workflow
        .split_once("jobs:")
        .expect("invariant: GPU workflow jobs");
    assert!(settings
        .lines()
        .any(|line| line == "  SARAGOSSA_REQUIRE_METAL: '1'"));
}

// Check local skips, including those in helpers shared by several tests.
// Direct calls that already propagate setup failures are fine.
fn raw_metal_skip(source: &str) -> bool {
    if !source.contains("system_default")
        && !source.contains("MetalExecutor")
        && !source.contains("no Metal device")
    {
        return false;
    }
    let compact: String = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .flat_map(str::split_whitespace)
        .collect();
    [
        "Device::system_default()else",
        "Device::system_default()?",
        "Device::system_default().is_none()",
        "matchDevice::system_default()",
        "matchmetal::Device::system_default()",
        "MetalExecutor::new()else",
        "MetalExecutor::new(){",
        "MetalExecutor::new().ok()",
        "MetalExecutor::new().is_err()",
        "contains(\"noMetaldevice\")",
    ]
    .iter()
    .any(|pattern| compact.contains(pattern))
}

#[test]
fn raw_skip_check_allows_propagated_errors() {
    assert!(raw_metal_skip(
        "let Some(device) = metal::Device::system_default()\nelse { return Ok(()) };"
    ));
    assert!(raw_metal_skip("match Device::system_default() {"));
    assert!(raw_metal_skip(
        r#"Err(e) if e.contains("no Metal device") => Ok(None)"#
    ));
    assert!(!raw_metal_skip("let executor = MetalExecutor::new()?;"));
    assert!(!raw_metal_skip("Device::system_default().ok_or(error)?"));
}

#[test]
fn metal_tests_delegate_optional_setup_to_test_support() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(&root.join("src"), &mut files);
    rust_files(&root.join("tests"), &mut files);
    for path in files {
        if path.ends_with("src/test_support.rs") || path.ends_with("tests/gpu_synthetic_list.rs") {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("invariant: source UTF-8");
        // Include inline unit tests and helper files in test directories.
        let relative = path.strip_prefix(root).expect("invariant: project source");
        if source.contains("#[test]") || relative.to_string_lossy().contains("test") {
            assert!(
                !raw_metal_skip(&source),
                "{} skips missing Metal locally. Use crate::test_support or propagate the error",
                relative.display()
            );
        }
    }
}

/// Synthetic tests deliberately kept out of GPU CI.
/// NOTE: `na` requires GEMM/NAX, absent from the macos-15 runner; `bench` measures
/// speed; `a-trier` still has to be qualified (candidates for the list).
const EXEMPT: &[(&str, &str)] = &[
    ("dense_bf16_prefill_gemm_matches_f32", "na"),
    ("decision_dense_bf16_gemm_rounds_activation_once", "na"),
    ("dense_bf16_prefill_kill_switch_selects_qmv", "na"),
    ("dense_bf16_pair_gemm_matches_f32", "na"),
    ("dense_bf16_fused_mlp_matches_x1", "na"),
    ("dense_bf16_prefill_x1_scope_rounds_activation_once", "na"),
    ("dense_bf16_prefill_x1_kill_switch_selects_hi_lo", "na"),
    ("dense_bf16_prefill_x1_forced_outside_scope", "na"),
    ("tts_qmm_na_dequant_scope_controls_selection", "na"),
    ("qmm_u56_prefill_matches_bf16_cpu_and_routes", "na"),
    ("qmm_ub_tiled_prefill_matches_bf16_cpu_and_routes", "na"),
    ("affine_offsets_fast_kernels_bit_exact", "na"),
    ("affine_offsets_natural_selection_and_standalone", "na"),
    ("qwen4_qsa_onepass_oracle", "na"),
    (
        "dflash_decoder_entry_point_preserves_shared_storage",
        "a-trier",
    ),
    ("golden_clone_e2e_audio_matches_fixture", "a-trier"),
    ("golden_voicedesign_e2e_audio_matches_fixture", "a-trier"),
    ("kernel_profiles_per_model_metal_parity", "a-trier"),
    ("moe_gather_overlap_cost_bench", "bench"),
    ("na_exact_error_and_cost", "bench"),
    ("qwen4_qsa_onepass_32k_microbench", "bench"),
    ("tts_u6_rows_cost_bench", "bench"),
    ("mtp_bf16_busy_claim_memory_guard_cleans_setup", "a-trier"),
    (
        "mtp_bf16_history_generation_adoption_and_f32_fallback",
        "a-trier",
    ),
    (
        "mtp_bf16_post_seed_refusal_rebuilds_f32_and_streams_once",
        "a-trier",
    ),
    ("mtp_generation_publishes_shared_seed_history", "a-trier"),
    ("mtp_seed_bf16_streamed_32768_bit_exact", "a-trier"),
    ("mtp_seed_bf16_streamed_bit_exact_and_adopted", "a-trier"),
    ("mtp_seed_shared_prefix_keeps_allocations", "a-trier"),
    ("mtp_seed_streamed_32768_bit_exact", "a-trier"),
    ("mtp_seed_streamed_4097_bit_exact", "a-trier"),
    ("mtp_seed_streamed_8297_bit_exact", "a-trier"),
    ("mtp_seed_streamed_private_scratch_bit_exact", "a-trier"),
    ("streamed_metal_weights_match_legacy_upload", "a-trier"),
    ("synthetic_metal_bf16_greedy_survives_restart", "a-trier"),
];

fn rust_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("invariant: readable src") {
        let path = entry.expect("invariant: readable entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Names of `#[ignore]` functions whose reason contains "synth".
fn synthetic_ignored() -> BTreeSet<String> {
    let mut files = Vec::new();
    rust_files(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    let mut names = BTreeSet::new();
    for file in files {
        let text = std::fs::read_to_string(&file).expect("invariant: source UTF-8");
        let mut pending = false;
        let mut attr = String::new();
        let mut in_attr = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with("#[ignore") {
                in_attr = true;
                attr.clear();
            }
            if in_attr {
                attr.push_str(t);
                if t.ends_with(']') {
                    in_attr = false;
                    pending = attr.to_lowercase().contains("synth");
                }
                continue;
            }
            if pending {
                if let Some(rest) = t.strip_prefix("fn ").or_else(|| t.strip_prefix("pub fn ")) {
                    let name: String = rest
                        .chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect();
                    names.insert(name);
                    pending = false;
                } else if !t.starts_with('#') && !t.starts_with("//") && !t.is_empty() {
                    pending = false;
                }
            }
        }
    }
    names
}

/// Names from the workflow's `tests=( ... )` list, last path segment.
fn workflow_names() -> BTreeSet<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows/gpu-synthetic.yml");
    let text = std::fs::read_to_string(path).expect("invariant: workflow present");
    let mut paths = BTreeSet::new();
    let mut names = BTreeSet::new();
    let mut inside = false;
    for line in text.lines() {
        let t = line.trim();
        if t == "tests=(" {
            inside = true;
        } else if t == ")" {
            inside = false;
        } else if inside && t.contains("::") {
            assert!(paths.insert(t), "duplicate synthetic test in workflow: {t}");
            names.insert(t.rsplit("::").next().unwrap_or(t).to_string());
        }
    }
    names
}

#[test]
fn every_synthetic_ignored_test_is_listed_or_exempt() {
    let listed = workflow_names();
    assert!(listed.len() > 40, "workflow list unreadable");
    let exempt: BTreeSet<&str> = EXEMPT.iter().map(|(name, _)| *name).collect();
    let missing: Vec<String> = synthetic_ignored()
        .into_iter()
        .filter(|name| !listed.contains(name) && !exempt.contains(name.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "ignored synthetic tests missing from gpu-synthetic.yml (add them, or exempt them here):\n{}",
        missing.join("\n")
    );
}
