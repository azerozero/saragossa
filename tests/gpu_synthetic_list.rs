//! Guard the Metal requirement and the closed list in GPU CI.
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

#[test]
fn ordinary_metal_test_jobs_require_a_device() {
    let rust = include_str!("../.github/workflows/rust.yml");
    let nightly = include_str!("../.github/workflows/nightly.yml");
    for (file, workflow, job) in [
        ("rust.yml", rust, "rust"),
        ("rust.yml", rust, "feature-check"),
        ("nightly.yml", nightly, "check"),
    ] {
        let (_, body) = workflow
            .split_once(&format!("\n  {job}:\n"))
            .unwrap_or_else(|| panic!("{file}: missing {job} job"));
        let settings = body
            .lines()
            .take_while(|line| line.starts_with("    ") && *line != "    steps:");
        let env = settings.skip_while(|line| *line != "    env:").skip(1);
        assert!(
            env.take_while(|line| line.starts_with("      "))
                .any(|line| line == "      SARAGOSSA_REQUIRE_METAL: '1'"),
            "{file}: {job} must fail if Metal is unavailable"
        );
    }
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
/// The macos-15 runner lacks NA GEMM, Apple family 10 and GPU counter sets.
/// The BF16 kill switches need a working GEMM to prove that the switch caused
/// the fallback.
/// Benchmarks measure speed under an exclusive lock on reference hardware.
const EXEMPT: &[(&str, &str)] = &[
    // The hosted runner's paravirtual GPU exposes no timestamp counter set.
    ("qwen4_step_counter_failure_requires_reset", "counters"),
    ("qwen4_prefill_counter_failure_requires_reset", "counters"),
    // Even micro QMV and dequant compile na_gemm.metal with the micro source.
    ("micro_dequant_and_matmul_bit_exact", "na"),
    ("micro_fused_mlp_bit_exact_vs_unfused", "na"),
    ("micro_all_scale_bytes_bit_exact", "na"),
    ("micro_fused_mlp_all_scale_bytes_bit_exact", "na"),
    ("micro_qmv_rows4_bit_exact_vs_rows1", "na"),
    // The u8 and HC cases need tiled pipelines. Attention needs a working
    // NAX reader, including the control for testing its kill switches.
    ("dn_u8_gemm_matches_fast_and_cpu", "na"),
    ("qwen4_u8_g0_cpu_shapes", "na"),
    ("qwen4_u8_g0_split_k_bound", "na"),
    ("qwen4_u8_g0_loader_matches_t", "na"),
    ("qwen4_u8_g0_unroll_matches_vec", "na"),
    ("qwen4_u8_g0_flags_and_scratch", "na"),
    ("hc_bf16_mirror_g0", "na"),
    ("hc_down_flags_g0", "na"),
    ("causal_attention_generic_nax_long_oracle", "na"),
    ("causal_attention_generic_kill_switch", "na"),
    (
        "resident_prefill_chunk_split_under_share_is_bit_exact",
        "na",
    ),
    ("shared_bf16_prefix_survives_rejected_pipeline", "na"),
    ("verify_rows_nax_matches_cpu_oracle", "na"),
    ("full_attn_rows_tree_nax_matches_cpu", "na"),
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
    ("qwen4_qsa_onepass_oracle", "family10"),
    ("long_prefill_abba", "bench"),
    ("moe_gather_overlap_cost_bench", "bench"),
    ("na_exact_error_and_cost", "bench"),
    ("qwen4_qsa_onepass_32k_microbench", "bench"),
    ("tts_u6_rows_cost_bench", "bench"),
    // 32K-token streamed seeds fault the paravirtual GPU command buffer on the
    // hosted runner. They pass bit-exact on Apple silicon and stay local.
    ("mtp_seed_bf16_streamed_32768_bit_exact", "runner"),
    ("mtp_seed_streamed_32768_bit_exact", "runner"),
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

/// Match synthetic fixtures, excluding "synthesis" in real-weight TTS goldens.
fn synthetic_ignored(sources: impl IntoIterator<Item = String>) -> BTreeSet<String> {
    let mut ignored = BTreeSet::new();
    let mut names = BTreeSet::new();
    for text in sources {
        let mut pending = None;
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
                    pending = Some(
                        attr.to_lowercase()
                            .split(|c: char| !c.is_alphabetic())
                            .any(|word| matches!(word, "synth" | "synthetic")),
                    );
                }
                continue;
            }
            if let Some(synthetic) = pending {
                if let Some(rest) = t.strip_prefix("fn ").or_else(|| t.strip_prefix("pub fn ")) {
                    pending = None;
                    // Real-weight golden macros declare `fn $test()`, not a literal name.
                    if rest.starts_with('$') {
                        assert!(!synthetic, "synthetic tests need literal names: {rest}");
                        continue;
                    }
                    let name: String = rest
                        .chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect();
                    assert!(
                        ignored.insert(name.clone()),
                        "ambiguous ignored test: {name}"
                    );
                    if synthetic {
                        names.insert(name);
                    }
                } else if !t.starts_with('#') && !t.starts_with("//") && !t.is_empty() {
                    pending = None;
                }
            }
        }
    }
    names
}

const GPU_WORKFLOW: &str = include_str!("../.github/workflows/gpu-synthetic.yml");

// Keep the non-ignored and schedule-only inventories independent. Moving
// a PR oracle to the heavy step would otherwise pass the union check.
const DIRECT: &[&str] = &[
    "metal_backend::weight_file_tests::direct_file_buffers_match_copies_and_reject_short_reads",
    "metal_backend::weight_file_tests::direct_file_shared_f32_preserves_dense_dispatch_bits",
    "qwen_loader::direct_file_tests::direct_file_dense_and_moe_match_old_buffers",
    "decoder::mtp::tests::moe_head::metal::direct_file_mtp_and_draft_match_old_buffers",
    "decoder::mtp::tests::moe_head::metal::direct_file_mtp_dense_and_quantized_linears_match_old_storage",
];

const HEAVY: &[&str] = &[
    "decode_resident::flash_next::tests::qsa_stage::qwen4_qsa_stage_pass1_g0_bitwise",
    "decode_resident::tests::dflash_resident::dflash_fixed_base_rows_matches_full_bits",
    "decode_resident::tests::full_attn_rows_windowed_matches_naive_and_cpu",
    "metal_backend::prefill::tests::mtp_seed_bf16_streamed_bit_exact_and_adopted",
    "metal_backend::prefill::tests::mtp_seed_streamed_4097_bit_exact",
    "decode_resident::tests::dflash_resident::dflash_fixed_base_fallback_matches_full_bits",
    "metal_backend::tests::affine_qmm_u6_matches_qmv_bitwise_and_routes",
    "decode_resident::rows_tree_tests::full_attn_rows_tree_matches_cpu",
    "metal_backend::prefill::tests::mtp_seed_streamed_private_scratch_bit_exact",
    "metal_backend::prefill::tests::mtp_seed_streamed_8297_bit_exact",
];

fn check_routing(text: &str) {
    for (shard, steps) in [(1, "&gpu-steps"), (2, "*gpu-steps")] {
        let job = text
            .split_once(&format!("\n  gpu-{shard}:\n"))
            .expect("invariant: both shard jobs")
            .1
            .split_once("\n    steps: ")
            .expect("invariant: shared steps");
        assert!(job.0.contains(&format!("      SHARD: '{shard}'\n")));
        assert!(job.1.starts_with(steps));
    }
    let (_, direct) = text
        .split_once("- name: Check direct loading on Metal")
        .expect("invariant: direct loading step");
    let (direct, heavy) = direct
        .split_once("- name: Check and time the heavy GPU tests")
        .expect("invariant: heavy step");
    assert!(direct.contains("if: env.SHARD == '1'"));
    assert!(heavy.contains(
        "if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    ));
    let paths = |step: &str| {
        step.lines()
            .map(str::trim)
            .filter(|s| {
                s.contains("::")
                    && s.bytes()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b':'))
            })
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    for (step, inventory) in [(direct, DIRECT), (heavy, HEAVY)] {
        let mut actual = paths(step);
        actual.sort();
        let mut expected = inventory.to_vec();
        expected.sort();
        assert_eq!(actual, expected);
    }
    let dispatch = r#"if [[ "$SHARD" == 1 ]]; then
            tests=("${tests_1[@]}")
          else
            tests=("${tests_2[@]}")
          fi"#;
    assert_eq!(text.matches(dispatch).count(), 2);
}

#[test]
fn both_shards_route_the_expected_batches() {
    check_routing(GPU_WORKFLOW);
}

#[test]
fn qwen_decoder_oracles_have_isolated_ops_flags() {
    for (test, required) in [
        (
            "mtp_fixed_depths_match_ar_synthetic",
            &["SARAGOSSA_OPS_SHADOW=1", "SARAGOSSA_RUST_QWEN_EMBED_BF16=0"][..],
        ),
        (
            "qwen_ahead_wrap_stop_and_rejection_synthetic",
            &[
                "SARAGOSSA_OPS_QWEN_ENCODE_AHEAD=1",
                "SARAGOSSA_OPS_QWEN_SCAN=1",
                "SARAGOSSA_OPS_QWEN_MOE=1",
            ],
        ),
    ] {
        let arm = GPU_WORKFLOW
            .split_once(&format!("*::{test})"))
            .and_then(|(_, tail)| tail.split_once(";;"))
            .expect("invariant: isolated Qwen test arm")
            .0;
        for flag in required
            .iter()
            .copied()
            .chain(["SARAGOSSA_OPS_QWEN_LINEAR=1", "SARAGOSSA_OPS_QWEN_NORM=1"])
        {
            assert!(
                arm.split_whitespace().any(|word| word == flag),
                "{test} missing {flag}"
            );
        }
        if test == "mtp_fixed_depths_match_ar_synthetic" {
            assert!(arm.lines().any(|line| line.trim() == r#"suite+=("$test")"#));
        }
        assert!(arm.trim_end().ends_with(r#"run_oracles "$test""#), "{test}");
    }
}

#[test]
fn routing_rejects_missing_misdirected_or_reclassified_tests() {
    let ordinary = "decoder::tests::mtp_bf16_busy_claim_memory_guard_cleans_setup";
    for changed in [
        GPU_WORKFLOW.replace("  gpu-2:\n", "  missing:\n"),
        GPU_WORKFLOW.replace("SHARD: '2'", "SHARD: '1'"),
        GPU_WORKFLOW.replacen("${tests_2[@]}", "${tests_1[@]}", 1),
        GPU_WORKFLOW.replace(DIRECT[0], ""),
        GPU_WORKFLOW.replace(HEAVY[0], ordinary),
    ] {
        assert!(std::panic::catch_unwind(|| check_routing(&changed)).is_err());
    }
}

/// Collect both shards of the ordinary and heavy ignored suites. The
/// direct-loading step uses a separate, non-ignored `tests` array.
fn workflow_names(text: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut batches = [0, 0];
    let mut active = None;
    for line in text.lines() {
        let t = line.trim();
        if let Some(shard) = ["tests_1=(", "tests_2=("].iter().position(|&s| s == t) {
            assert!(active.is_none(), "unterminated test array");
            active = Some((shard, names.len()));
        } else if let Some((shard, start)) = active {
            if t == ")" {
                assert!(names.len() > start, "empty test array");
                batches[shard] += 1;
                active = None;
                continue;
            }
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            assert!(t.contains("::"), "expected a test path: {t}");
            let name = t.rsplit("::").next().unwrap_or(t);
            assert!(
                names.insert(name.to_owned()),
                "ambiguous workflow test: {t}"
            );
        }
    }
    assert!(active.is_none(), "unterminated test array");
    assert_eq!(batches, [2, 2], "expected two batches on each shard");
    names
}

fn check_selection(
    mut ignored: BTreeSet<String>,
    listed: &BTreeSet<String>,
    exemptions: &[(&str, &str)],
) {
    for &(name, reason) in exemptions {
        assert!(
            matches!(reason, "na" | "family10" | "bench" | "counters" | "runner"),
            "{name}: {reason}"
        );
        assert!(!listed.contains(name), "listed test still exempt: {name}");
        assert!(
            ignored.remove(name),
            "orphan or duplicate exemption: {name}"
        );
    }
    let missing: Vec<_> = ignored.difference(listed).cloned().collect();
    assert!(
        missing.is_empty(),
        "ignored synthetic tests missing from gpu-synthetic.yml (add them, or exempt them here):\n{}",
        missing.join("\n")
    );
}

#[test]
#[should_panic(expected = "ambiguous ignored test: same")]
fn source_rejects_homonyms() {
    let source = "#[test]\n#[ignore = \"synthetic\"]\nfn same() {}".to_owned();
    synthetic_ignored([source.clone(), source]);
}

#[test]
#[should_panic(expected = "ambiguous workflow test")]
fn workflow_rejects_homonyms() {
    workflow_names("tests_1=(\na::same\n)\ntests_2=(\nb::same\n)");
}

#[test]
#[should_panic(expected = "expected two batches on each shard")]
fn workflow_rejects_missing_shard() {
    workflow_names("tests_1=(\na::one\n)\ntests_1=(\na::two\n)");
}

#[test]
#[should_panic(expected = "orphan or duplicate exemption")]
fn selection_rejects_orphan_exemptions() {
    check_selection(BTreeSet::new(), &BTreeSet::new(), &[("gone", "na")]);
}

#[test]
fn every_synthetic_ignored_test_is_listed_or_exempt() {
    let listed = workflow_names(GPU_WORKFLOW);
    assert!(
        listed.len() >= 172 + HEAVY.len(),
        "lost an ignored GPU test"
    );
    let mut files = Vec::new();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    rust_files(&root.join("src"), &mut files);
    rust_files(&root.join("tests"), &mut files);
    let sources = files
        .into_iter()
        .map(|file| std::fs::read_to_string(file).expect("invariant: source UTF-8"));
    check_selection(synthetic_ignored(sources), &listed, EXEMPT);
}
