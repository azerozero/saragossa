//! Profile resolution tests without a model, device or network.

use super::*;

#[test]
fn encode_ahead_is_implicit_outside_exact_and_accepts_overrides() {
    let key = "SARAGOSSA_QWEN4_ENCODE_AHEAD";
    for preset in [None, Some("fast"), Some("throughput"), Some("low-mem")] {
        let config = Resolved::resolve(preset, &[]).expect("invariant: built-in preset");
        assert!(!config.profile.env_entries().contains_key(key));
        assert!(config
            .report_with(&|_| None)
            .contains("acceleration.qwen4_encode_ahead = true  # default"));
    }
    for enabled in [true, false] {
        let config = Resolved::resolve(
            Some("exact"),
            &[format!("acceleration.qwen4_encode_ahead={enabled}")],
        )
        .expect("invariant: boolean override");
        let value = config
            .profile
            .env_entries()
            .remove(key)
            .expect("invariant: explicit choice");
        assert_eq!(value, enabled.to_string());
        assert_eq!(super::super::env_flag_value(&value), Some(enabled));
    }
    assert!(Resolved::resolve(None, &["acceleration.qwen4_encode_ahead=2".into()]).is_err());
}

#[test]
fn speculation_parses_and_validates() {
    for mode in ["off", "auto", "mtp", "dflash"] {
        let profile = Profile::parse(&format!(
            "[speculation]\nmode = {mode:?}\ndraft_model = 'draft model'\nmtp_sidecar = 'head.safetensors'"
        ))
        .expect("invariant: valid speculation section");
        assert_eq!(profile.speculation.mode.as_deref(), Some(mode));
        assert_eq!(
            profile.speculation.draft_model.as_deref(),
            Some("draft model")
        );
        assert_eq!(
            profile.speculation.mtp_sidecar.as_deref(),
            Some("head.safetensors")
        );
    }
    for text in [
        "[speculation]\nmode = 'unknown'",
        "[speculation]\nmode = 'MTP'",
        "[speculation]\nmode = true",
        "[speculation]\ndraft_model = 0",
        "[speculation]\nmtp_sidecar = false",
        "[speculation]\ndraft_modle = 'draft'",
    ] {
        assert!(Profile::parse(text).is_err(), "{text}");
    }
    let error = Profile::parse("[speculation]\nmode = 'unknown'")
        .expect_err("invariant: invalid mode")
        .to_string();
    assert!(error.contains("speculation.mode"), "{error}");
    assert!(
        error.contains("expected off, auto, mtp or dflash"),
        "{error}"
    );
    assert!(Resolved::resolve(None, &["speculation.mode=bad".into()]).is_err());
}

#[test]
fn speculation_maps_existing_switches_without_changing_auto_defaults() {
    for (mode, mtp, draft) in [
        ("off", Some("0"), Some("0")),
        ("mtp", None, Some("0")),
        ("auto", None, None),
        ("dflash", None, None),
    ] {
        let profile = Profile::parse(&format!("[speculation]\nmode = {mode:?}"))
            .expect("invariant: valid mode");
        let entries = profile.env_entries();
        assert_eq!(
            entries.get("SARAGOSSA_RUST_MTP_DECODE").map(String::as_str),
            mtp
        );
        assert_eq!(
            entries
                .get("SARAGOSSA_RUST_DFLASH_DRAFT_DIR")
                .map(String::as_str),
            draft
        );
        assert_eq!(
            entries.get("speculation.mode").map(String::as_str),
            Some(mode)
        );
    }
    for path in ["", "0", "draft model"] {
        let profile = Profile::parse(&format!(
            "[speculation]\ndraft_model = {path:?}\nmtp_sidecar = 'head.safetensors'"
        ))
        .expect("invariant: valid paths");
        let entries = profile.env_entries();
        assert_eq!(entries["SARAGOSSA_RUST_DFLASH_DRAFT_DIR"], path);
        assert_eq!(entries["SARAGOSSA_RUST_MTP_SIDECAR"], "head.safetensors");
    }
}

#[test]
fn speculation_keeps_set_environment_profile_priority() {
    let text =
        "[speculation]\nmode = 'off'\ndraft_model = 'profile-draft'\nmtp_sidecar = 'profile-head'";
    let env = |name: &str| match name {
        "SARAGOSSA_RUST_MTP_DECODE" => Some("1".into()),
        "SARAGOSSA_RUST_DFLASH_DRAFT_DIR" => Some("env-draft".into()),
        "SARAGOSSA_RUST_MTP_SIDECAR" => Some("env-head".into()),
        _ => None,
    };
    let profile = Resolved::from_text(text, "test", &[]).expect("invariant: valid profile");
    assert_eq!(
        profile
            .env_var_with("SARAGOSSA_RUST_MTP_DECODE", &env)
            .as_deref(),
        Some("1")
    );
    assert_eq!(
        profile
            .env_var_with("SARAGOSSA_RUST_DFLASH_DRAFT_DIR", &env)
            .as_deref(),
        Some("env-draft")
    );
    assert_eq!(
        profile
            .env_var_with("SARAGOSSA_RUST_MTP_SIDECAR", &env)
            .as_deref(),
        Some("env-head")
    );
    let forced = Resolved::from_text(text, "test", &["speculation.mode=off".into()])
        .expect("invariant: valid override");
    assert_eq!(
        forced
            .env_var_with("SARAGOSSA_RUST_MTP_DECODE", &env)
            .as_deref(),
        Some("0")
    );
    assert_eq!(
        forced
            .env_var_with("SARAGOSSA_RUST_DFLASH_DRAFT_DIR", &env)
            .as_deref(),
        Some("0")
    );
    assert!(forced
        .report_with(&env)
        .contains("speculation.draft_model = 0  # --set"));
    let forced = Resolved::from_text(
        text,
        "test",
        &[
            "speculation.mode=auto".into(),
            "speculation.draft_model=cli-draft".into(),
            "speculation.mtp_sidecar=cli-head".into(),
        ],
    )
    .expect("invariant: valid path overrides");
    assert_eq!(
        forced
            .env_var_with("SARAGOSSA_RUST_DFLASH_DRAFT_DIR", &env)
            .as_deref(),
        Some("cli-draft")
    );
    assert_eq!(
        forced
            .env_var_with("SARAGOSSA_RUST_MTP_SIDECAR", &env)
            .as_deref(),
        Some("cli-head")
    );
    assert!(forced
        .report_with(&env)
        .contains("speculation.draft_model = cli-draft  # --set"));
    // Legacy aliases, including an explicit empty disable switch, still win over TOML.
    let legacy = |name: &str| (name == "RETI_RUST_DFLASH_DRAFT_DIR").then(String::new);
    assert_eq!(
        profile
            .env_var_with("SARAGOSSA_RUST_DFLASH_DRAFT_DIR", &legacy)
            .as_deref(),
        Some("")
    );
}

#[test]
fn speculation_os_paths_use_forced_values_before_reading_environment() {
    use std::cell::Cell;
    use std::ffi::OsString;

    for (setting, name, environment, expected) in [
        (
            "speculation.mode=mtp",
            "SARAGOSSA_RUST_DFLASH_DRAFT_DIR",
            "env-draft",
            "0",
        ),
        (
            "speculation.mode=off",
            "SARAGOSSA_RUST_DFLASH_DRAFT_DIR",
            "env-draft",
            "0",
        ),
        (
            "speculation.draft_model='cli draft'",
            "SARAGOSSA_RUST_DFLASH_DRAFT_DIR",
            "0",
            "cli draft",
        ),
        (
            "speculation.draft_model=''",
            "SARAGOSSA_RUST_DFLASH_DRAFT_DIR",
            "env-draft",
            "",
        ),
        (
            "speculation.mtp_sidecar='cli head'",
            "SARAGOSSA_RUST_MTP_SIDECAR",
            "env-head",
            "cli head",
        ),
    ] {
        let resolved = Resolved::resolve(None, &[setting.into()])
            .expect("invariant: valid speculation override");
        let legacy = super::super::legacy_alias(name).expect("invariant: engine variable");
        for env_name in [name, legacy.as_str()] {
            let reads = Cell::new(0);
            let actual = super::super::env_var_os_with(
                name,
                resolved.forced.env_entries().remove(name),
                |key| {
                    reads.set(reads.get() + 1);
                    (key == env_name).then(|| OsString::from(environment))
                },
                |key| resolved.profile.env_entries().remove(key),
            );
            assert_eq!(actual, Some(OsString::from(expected)), "{setting}");
            assert_eq!(
                reads.get(),
                0,
                "{setting} must win before reading {env_name}"
            );
        }
    }
}

#[test]
fn speculation_os_paths_preserve_environment_alias_and_profile_fallbacks() {
    use std::ffi::OsString;

    let name = "SARAGOSSA_RUST_DFLASH_DRAFT_DIR";
    let legacy = "RETI_RUST_DFLASH_DRAFT_DIR";
    for (canonical, alias, expected) in [
        (Some("env-draft"), Some("legacy-draft"), "env-draft"),
        (Some(""), Some("legacy-draft"), ""),
        (Some("0"), Some("legacy-draft"), "0"),
        (None, Some("legacy-draft"), "legacy-draft"),
        (None, None, "profile-draft"),
    ] {
        let actual = super::super::env_var_os_with(
            name,
            None,
            |key| match key {
                key if key == name => canonical.map(OsString::from),
                key if key == legacy => alias.map(OsString::from),
                _ => None,
            },
            |_| Some("profile-draft".into()),
        );
        assert_eq!(actual, Some(OsString::from(expected)));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;

        let path = OsString::from_vec(b"draft-\xff".to_vec());
        let actual = super::super::env_var_os_with(
            name,
            None,
            |key| (key == name).then(|| path.clone()),
            |_| None,
        );
        assert_eq!(actual, Some(path));
    }
}

const FULL: &str = "[engine]\nbackend = \"cpu\"\npreload = true\n\
    [serve]\nmax_connections = 7\nqueue = 3\nread_timeout_secs = 9\n\
    [enhance]\nmax_streams = 4\nidle_timeout_secs = 12\n\
    [memory]\ncap_bytes = 100\nheadroom_bytes = 0\n";

#[test]
fn parses_short_keys() {
    let p = Profile::parse(FULL).expect("profil valide");
    assert_eq!(p.engine.backend.as_deref(), Some("cpu"));
    assert_eq!(p.engine.preload, Some(true));
    assert_eq!(p.serve.read_timeout_secs, Some(9));
    let env = p.env_entries();
    assert_eq!(env["SARAGOSSA_ENHANCE_MAX_STREAMS"], "4");
    assert_eq!(env["SARAGOSSA_SERVE_QUEUE"], "3");
    assert_eq!(env["SARAGOSSA_SERVE_MEMORY_HEADROOM_BYTES"], "0");
    assert!(!env.contains_key("SARAGOSSA_SERVE_MODEL_POOL"));
}

#[test]
fn guarded_profile_preserves_explicit_temperature() {
    let p = Profile::parse("[serve]\npower = \"guarded\"\npower_temp_c = 60\n")
        .expect("invariant: valid guarded profile");
    assert_eq!(p.serve.power.as_deref(), Some("guarded"));
    assert_eq!(p.serve.power_temp_c, Some(60.0));
}

#[test]
fn empty_profile_changes_nothing() {
    let p = Profile::parse("").expect("vide");
    assert_eq!(p, Profile::default());
    assert!(p.env_entries().is_empty());
}

#[test]
fn rejects_unknown_keys_and_bad_values() {
    for bad in [
        "[enhance]\nmax_stream = 2\n",
        "[inconnu]\nx = 1\n",
        "[enhance]\nmax_streams = 0\n",
        "[enhance]\nmax_streams = \"2\"\n",
        "[engine]\nbackend = \"cuda\"\n",
        "[serve]\nread_timeout_secs = 0\n",
    ] {
        assert!(Profile::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn presets_parse_and_file_overrides_them() {
    for (name, _) in PRESETS {
        let r = Resolved::resolve(Some(name), &[]).expect(name);
        assert!(!r.profile.env_entries().is_empty(), "{name}");
    }
    let p = Profile::parse("extends = \"low-mem\"\n[serve]\nqueue = 99\n").expect("extends");
    assert_eq!(p.serve.queue, Some(99));
    assert_eq!(p.serve.model_pool, Some(1), "preset value kept");
    assert!(Profile::parse("extends = \"inconnu\"\n").is_err());
}

#[test]
fn set_layer_wins_and_is_validated() {
    let sets = [
        "serve.queue=5".to_string(),
        "engine.backend=cpu".to_string(),
    ];
    let r = Resolved::from_text(
        "extends = \"low-mem\"\n[serve]\nqueue = 99\n",
        "f.toml",
        &sets,
    )
    .expect("set");
    assert_eq!(r.profile.serve.queue, Some(5));
    assert_eq!(r.profile.engine.backend.as_deref(), Some("cpu"));
    assert_eq!(r.forced.env_entries()["SARAGOSSA_SERVE_QUEUE"], "5");
    for bad in [
        "serve.queue=0",
        "serve.nope=1",
        "queue=1",
        "serve.queue",
        "serve.queue=\"x\"",
    ] {
        assert!(
            Resolved::from_text("", "f", &[bad.to_string()]).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn report_shows_origin_and_syntax_errors_have_line_column() {
    let sets = ["serve.max_tokens_cap=7".to_string()];
    let r = Resolved::from_text(
        "extends = \"low-mem\"\n[serve]\nread_timeout_secs = 9\n",
        "f.toml",
        &sets,
    )
    .expect("profil");
    let report = r.report_with(&|_| None);
    assert!(
        report.contains("serve.max_tokens_cap = 7  # --set"),
        "{report}"
    );
    assert!(
        report.contains("serve.read_timeout_secs = 9  # profile f.toml"),
        "{report}"
    );
    assert!(
        report.contains("serve.model_pool = 1  # preset low-mem"),
        "{report}"
    );
    assert!(
        report.contains("serve.max_streams = 2  # preset low-mem"),
        "{report}"
    );
    assert!(
        report.contains("enhance.idle_timeout_secs = 30  # default"),
        "{report}"
    );
    let e = Profile::parse("[serve]\nqueue = 1\nnope = 2\n")
        .expect_err("schema")
        .to_string();
    assert!(e.contains("line 3, column 1"), "{e}");
}

#[test]
fn load_reports_missing_file() {
    let e = Profile::load(Path::new("/nonexistent/saragossa.toml")).expect_err("absent");
    assert!(e.to_string().contains("/nonexistent/saragossa.toml"));
}

#[test]
fn moe_decode_keeps_the_implicit_default_outside_exact() {
    let name = "SARAGOSSA_QWEN4_MOE_DECODE";
    for preset in [None, Some("fast"), Some("low-mem"), Some("throughput")] {
        let resolved = Resolved::resolve(preset, &[]).expect("invariant: built-in profile");
        assert!(!resolved.profile.env_entries().contains_key(name));
        assert!(resolved
            .report_with(&|_| None)
            .contains("acceleration.qwen4_moe_decode = true  # default"));
    }
    for value in ["true", "false"] {
        let resolved = Resolved::resolve(None, &[format!("acceleration.qwen4_moe_decode={value}")])
            .expect("invariant: supported MoE override");
        assert_eq!(resolved.profile.env_entries()[name], value);
    }
}

#[test]
fn moe_decode_invalid_env_warns_once_and_preserves_the_profile() -> std::io::Result<()> {
    const CHILD: &str = "SARAGOSSA_TEST_MOE_DECODE_PROFILE";
    const NAME: &str = "SARAGOSSA_QWEN4_MOE_DECODE";
    if let Ok(arm) = std::env::var(CHILD) {
        let preset = (arm != "default").then_some("exact");
        let resolved = Resolved::resolve(preset, &[]).expect("invariant: built-in preset");
        assert!(resolved.install());
        let (expected, line) = match arm.as_str() {
            "default" => (None, "true  # default"),
            "exact" => (Some(false), "false  # preset exact"),
            _ => (Some(true), "true  # env SARAGOSSA_QWEN4_MOE_DECODE"),
        };
        for _ in 0..2 {
            assert_eq!(super::super::qwen4_moe_decode_override(), expected);
            assert_eq!(super::super::qwen4_encode_ahead(), expected.unwrap_or(true));
            assert!(resolved
                .report()
                .contains(&format!("acceleration.qwen4_moe_decode = {line}\n")));
        }
        return Ok(());
    }

    // Each child installs a fresh profile and reads the process cache.
    for (arm, value, warnings) in [("default", "yes", 1), ("exact", "2", 1), ("on", " On ", 0)] {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "runtime_flags::profile::tests::moe_decode_invalid_env_warns_once_and_preserves_the_profile",
                "--nocapture",
            ])
            .env(CHILD, arm)
            .env(NAME, value)
            .env("RETI_QWEN4_MOE_DECODE", "1")
            .env("SARAGOSSA_QWEN4_ENCODE_AHEAD", value)
            .env("RETI_QWEN4_ENCODE_AHEAD", "1")
            .output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{arm}: {stderr}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        assert_eq!(
            stderr.matches("invalid SARAGOSSA_QWEN4_MOE_DECODE").count(),
            warnings,
            "{stderr}"
        );
    }
    Ok(())
}

#[test]
fn exact_and_fast_select_existing_kernels_without_changing_defaults() {
    let exact = Resolved::resolve(Some("exact"), &[]).expect("invariant: exact preset");
    let flags = exact.profile.env_entries();
    for name in [
        "SARAGOSSA_QWEN4_PREFILL_FAST",
        "SARAGOSSA_QWEN4_PREFILL_COOP",
        "SARAGOSSA_QWEN4_QSA_DENSE_STEEL",
        "SARAGOSSA_QWEN4_QSA_ONEPASS",
        "SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED",
        "SARAGOSSA_QWEN4_PREFILL_MOE_SEG",
        "SARAGOSSA_QWEN4_QSA_INDEXED_AR",
        "SARAGOSSA_QWEN4_MOE_DECODE",
        "SARAGOSSA_QWEN4_ENCODE_AHEAD",
        "SARAGOSSA_RUST_MOE_SHARED_U8",
        "SARAGOSSA_QWEN4_HC_BOUNDARY",
        "SARAGOSSA_RUST_DENSE_BF16_GEMM_X1",
        "SARAGOSSA_RUST_DENSE_BF16_LA_BA_GEMM",
        "SARAGOSSA_RUST_VERIFY_ROWS_NAX",
        "SARAGOSSA_RUST_LINEAR_SSM_BF16",
        "SARAGOSSA_RUST_QMM_SKINNY",
    ] {
        assert_eq!(flags[name], "false", "{name}");
    }
    assert_eq!(flags["SARAGOSSA_RUST_NA_EXACT"], "off");
    assert_eq!(flags["SARAGOSSA_RUST_OPT_PROFILE"], "default");
    assert_eq!(flags["SARAGOSSA_RUST_VERIFY_STRICT"], "true");
    assert_eq!(flags["SARAGOSSA_OLALA_EXACT"], "true");
    let fast = Resolved::resolve(Some("fast"), &[]).expect("invariant: fast preset");
    let flags = fast.profile.env_entries();
    // The global override would also enable X1 for Gemma, drafters and
    // bf16 tensors in quantized models, outside the validated prefill scopes.
    assert!(!flags.contains_key("SARAGOSSA_RUST_DENSE_BF16_GEMM_X1"));
    assert!(!flags.contains_key("SARAGOSSA_RUST_MOE_SHARED_U8"));
    for name in [
        "SARAGOSSA_QWEN4_PREFILL_FAST",
        "SARAGOSSA_QWEN4_PREFILL_COOP",
        "SARAGOSSA_QWEN4_QSA_DENSE_STEEL",
        "SARAGOSSA_RUST_DENSE_BF16_LA_BA_GEMM",
    ] {
        assert_eq!(flags[name], "true", "{name}");
    }
    assert!(Resolved::resolve(None, &[])
        .expect("invariant: default profile")
        .profile
        .env_entries()
        .is_empty());
    for bad in [
        "[acceleration]\nqwen4_prefill_fast = 1",
        "[acceleration]\nqwen4_prefill_fats = true",
        "[acceleration]\nqwen4_prefill_moe_seg_variant = \"unknown\"",
        "[acceleration]\nna_exact = \"unknown\"",
        "[acceleration]\nsmall_nax_gemm = \"x2\"",
    ] {
        assert!(Profile::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn unknown_bare_profiles_list_presets_in_english() {
    let error = Resolved::resolve(Some("nope"), &[])
        .err()
        .expect("invariant: unknown preset")
        .to_string();
    assert_eq!(
        error,
        "profile --profile: unknown preset \"nope\"; expected exact, fast, low-mem, \
         throughput or a profile path (e.g. ./custom.toml)"
    );
    let error = Profile::parse("extends = \"nope\"")
        .expect_err("invariant: unknown parent preset")
        .to_string();
    assert!(error.starts_with("profile extends: unknown preset \"nope\""));
    for (name, _) in PRESETS {
        assert!(error.contains(name), "{error}");
    }
}

#[test]
fn explicit_preset_paths_are_files_and_missing_paths_fail() {
    let dir = std::env::temp_dir().join(format!("saragossa-profile-unit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("invariant: temporary directory");
    let file = dir.join("fast");
    std::fs::write(&file, "extends = \"exact\"\n[serve]\nqueue = 9\n")
        .expect("invariant: temporary profile");
    let from_file = Resolved::resolve(file.to_str(), &[]).expect("invariant: explicit path");
    assert_eq!(from_file.profile.serve.queue, Some(9));
    assert_eq!(
        from_file.profile.acceleration.qwen4_prefill_fast,
        Some(false)
    );
    assert_eq!(
        Resolved::resolve(Some("fast"), &[])
            .expect("invariant: built-in")
            .profile
            .acceleration
            .qwen4_prefill_fast,
        Some(true)
    );
    std::fs::remove_dir_all(&dir).expect("invariant: remove fixture");
    for path in [
        file.to_str().expect("invariant: UTF-8 path"),
        "./nope",
        "nope.toml",
    ] {
        let error = Resolved::resolve(Some(path), &[])
            .err()
            .expect("invariant: missing profile file")
            .to_string();
        assert!(error.starts_with(&format!("profile {path}:")), "{error}");
        assert!(!error.contains("unknown preset"), "{error}");
    }
}

#[test]
fn olala_fast_report_resolves_one_row_without_installing_flags() {
    let defaults = Resolved::resolve(None, &[]).expect("invariant: default profile");
    let exact = Resolved::resolve(Some("exact"), &[]).expect("invariant: exact preset");
    let forced = Resolved::resolve(None, &["acceleration.olala_exact=true".into()])
        .expect("invariant: exact override");
    let check = |profile: &Resolved, vars: &[(&str, &str)], expected: &str| {
        let report = profile.report_with(&|name| {
            vars.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        });
        let mut rows = report
            .lines()
            .filter_map(|s| s.strip_prefix("acceleration.olala_fast = "));
        assert_eq!(rows.next(), Some(expected));
        assert_eq!(rows.next(), None);
    };
    const FAST: &str = "SARAGOSSA_OLALA_FAST";
    const EXACT: &str = "SARAGOSSA_OLALA_EXACT";
    const QUANT: &str = "SARAGOSSA_OLALA_QUANT";
    let unknown = concat!(
        "unset (checkpoint quantization unknown, bf16 [moe_decode=true, mamba_decode=true], ",
        "packed [moe_decode=false, mamba_decode=false])  # default"
    );
    check(&defaults, &[], unknown);
    check(&defaults, &[(QUANT, "0")], unknown);
    for bits in ["4", "8"] {
        check(
            &defaults,
            &[(QUANT, bits)],
            &format!(
                "unset (checkpoint quantization unknown, u{bits} requested, moe_decode=false, mamba_decode=false)  # default"
            ),
        );
    }
    check(
        &defaults,
        &[(QUANT, "16")],
        "unset (checkpoint quantization unknown, invalid SARAGOSSA_OLALA_QUANT)  # default",
    );
    check(
        &defaults,
        &[(FAST, "")],
        "\"\" (checkpoint quantization unknown, moe_decode=false, mamba_decode=false)  # env SARAGOSSA_OLALA_FAST",
    );
    check(
        &defaults,
        &[(FAST, "-moe_decode")],
        concat!(
            "\"-moe_decode\" (checkpoint quantization unknown, bf16 [moe_decode=false, mamba_decode=true], ",
            "packed [moe_decode=false, mamba_decode=false])  # env SARAGOSSA_OLALA_FAST"
        ),
    );
    check(
        &exact,
        &[(FAST, "moe_decode")],
        "\"moe_decode\" (checkpoint quantization unknown, moe_decode=false, mamba_decode=false)  # env SARAGOSSA_OLALA_FAST",
    );
    check(
        &exact,
        &[(FAST, "moe_decode"), (EXACT, "0")],
        "\"moe_decode\" (checkpoint quantization unknown, moe_decode=true, mamba_decode=false)  # env SARAGOSSA_OLALA_FAST",
    );
    check(
        &forced,
        &[(FAST, "moe_decode"), (EXACT, "0")],
        "\"moe_decode\" (checkpoint quantization unknown, moe_decode=false, mamba_decode=false)  # env SARAGOSSA_OLALA_FAST",
    );
}

#[test]
fn olala_fast_report_is_silent() -> std::io::Result<()> {
    const CHILD: &str = "SARAGOSSA_TEST_OLALA_REPORT";
    if std::env::var_os(CHILD).is_some() {
        let profile = Resolved::resolve(None, &[]).expect("invariant: default profile");
        let report = profile.report_with(&|name| {
            (name == "SARAGOSSA_OLALA_FAST").then(|| "typo,-scan,moe_decode".into())
        });
        assert!(report.contains("moe_decode=true, mamba_decode=false"));
        return Ok(());
    }

    let output = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "runtime_flags::profile::tests::olala_fast_report_is_silent",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    // Other runtime noise may reach stderr; only lever warnings are checked.
    assert!(!stderr.contains("SARAGOSSA_OLALA_FAST"), "{stderr}");
    Ok(())
}

#[test]
fn na_exact_report_preserves_runtime_case_sensitivity() {
    let resolved = Resolved::resolve(Some("exact"), &[]).expect("invariant: exact preset");
    for (raw, expected) in [
        ("off", Some("off")),
        (" 0 ", Some("off")),
        ("1", Some("b")),
        (" a ", Some("a")),
        ("b", Some("b")),
        ("c", Some("c")),
        ("OFF", None),
        (" Off ", None),
        ("A", None),
        ("B", None),
        ("C", None),
        ("", None),
    ] {
        #[cfg(gpu_metal)]
        assert_eq!(
            super::super::metal_flags::parse_na_exact(Some(raw))
                .map(|variant| variant.map_or_else(|| "off".into(), |v| v.to_string())),
            expected.map(String::from)
        );
        let report =
            resolved.report_with(&|name| (name == "SARAGOSSA_RUST_NA_EXACT").then(|| raw.into()));
        let (value, origin) = expected.map_or(
            ("b in Qwen4 row prefill, off elsewhere", "default"),
            |value| (value, "env SARAGOSSA_RUST_NA_EXACT"),
        );
        assert!(
            report.contains(&format!("acceleration.na_exact = {value}  # {origin}\n")),
            "{raw:?}: {report}"
        );
    }
}

#[test]
fn setting_precedence_is_set_environment_file_preset_default() {
    for (text, set, env, value, origin) in [
        ("", None, None, "32", "default"),
        ("extends = \"low-mem\"", None, None, "8", "preset low-mem"),
        (
            "extends = \"low-mem\"\n[serve]\nqueue = 9",
            None,
            None,
            "9",
            "profile file.toml",
        ),
        (
            "extends = \"low-mem\"\n[serve]\nqueue = 9",
            None,
            Some("10"),
            "10",
            "env SARAGOSSA_SERVE_QUEUE",
        ),
        (
            "extends = \"low-mem\"\n[serve]\nqueue = 9",
            Some("serve.queue=11"),
            Some("10"),
            "11",
            "--set",
        ),
    ] {
        let sets: Vec<_> = set.into_iter().map(String::from).collect();
        let r = Resolved::from_text(text, "file.toml", &sets).expect("invariant: valid layers");
        let read = |name: &str| {
            (name == "SARAGOSSA_SERVE_QUEUE")
                .then_some(env)
                .flatten()
                .map(String::from)
        };
        let report = r.report_with(&read);
        assert!(
            report.contains(&format!("serve.queue = {value}  # {origin}\n")),
            "{report}"
        );
        if origin != "default" {
            assert_eq!(
                r.env_var_with("SARAGOSSA_SERVE_QUEUE", &read).as_deref(),
                Some(value)
            );
        }
    }
    let r = Resolved::from_text(
        "extends = \"fast\"\n[acceleration]\nqwen4_prefill_fast = false",
        "file.toml",
        &["acceleration.qwen4_prefill_fast=true".into()],
    )
    .expect("invariant: per-kernel override");
    assert_eq!(
        r.env_var_with("SARAGOSSA_QWEN4_PREFILL_FAST", &|_| Some("0".into())),
        Some("true".into())
    );
}

#[test]
fn report_parses_fractional_rates_zero_values_and_textual_booleans() {
    let r = Resolved::resolve(None, &[]).expect("invariant: empty profile");
    let values = [
        (
            "SARAGOSSA_RUST_MAX_TOK_S",
            " 2.5 ",
            "serve.max_tok_s",
            "2.5",
        ),
        (
            "SARAGOSSA_SERVE_PREFIX_CACHE_BYTES",
            "0",
            "serve.prefix_cache_bytes",
            "0",
        ),
        (
            "SARAGOSSA_SERVE_MAX_INFLIGHT_BYTES",
            "0",
            "serve.max_inflight_bytes",
            "0",
        ),
        (
            "SARAGOSSA_RUST_IDLE_UNLOAD_SECS",
            "0",
            "serve.idle_unload_secs",
            "0",
        ),
        (
            "SARAGOSSA_SERVE_MEMORY_HEADROOM_BYTES",
            "0",
            "memory.headroom_bytes",
            "0",
        ),
        (
            "SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC",
            " OFF ",
            "serve.auto_yield_dynamic",
            "false",
        ),
        (
            "SARAGOSSA_SERVE_AUTO_YIELD",
            "On",
            "serve.auto_yield",
            "true",
        ),
        (
            "SARAGOSSA_SERVE_AUTO_YIELD_ADAPTIVE",
            "TRUE",
            "serve.auto_yield_adaptive",
            "true",
        ),
        (
            "SARAGOSSA_QWEN4_QSA_DENSE_STEEL",
            "false",
            "acceleration.qwen4_qsa_dense_steel",
            "false",
        ),
    ];
    let report = r.report_with(&|name| {
        values
            .iter()
            .find(|(n, ..)| *n == name)
            .map(|(_, v, ..)| v.to_string())
    });
    for (env, _, key, value) in values {
        assert!(
            report.contains(&format!("{key} = {value}  # env {env}\n")),
            "{report}"
        );
    }
}

#[test]
fn invalid_canonical_environment_masks_alias_before_reader_fallback() {
    let r = Resolved::from_text(
        "extends = \"low-mem\"\n[serve]\nqueue = 9\nmax_tok_s = 2.5\nauto_yield_dynamic = false",
        "file.toml",
        &[],
    )
    .expect("invariant: valid profile");
    for invalid in ["", "invalid", "0"] {
        let report = r.report_with(&|name| match name {
            "SARAGOSSA_SERVE_QUEUE" => Some(invalid.into()),
            "RETI_SERVE_QUEUE" => Some("99".into()),
            "SARAGOSSA_RUST_MAX_TOK_S" => Some(invalid.into()),
            "RETI_RUST_MAX_TOK_S" => Some("99".into()),
            "SARAGOSSA_SERVE_AUTO_YIELD_DYNAMIC" => Some("invalid".into()),
            _ => None,
        });
        assert!(report.contains("serve.queue = 32  # default"), "{report}");
        assert!(
            report.contains("serve.max_tok_s = 2.5  # profile file.toml"),
            "{report}"
        );
        assert!(
            report.contains("serve.auto_yield_dynamic = false  # profile file.toml"),
            "{report}"
        );
    }
    let report = r.report_with(&|name| (name == "RETI_SERVE_QUEUE").then(|| "7".into()));
    assert!(report.contains("serve.queue = 7  # env RETI_SERVE_QUEUE"));
    let report = r.report_with(&|name| match name {
        "SARAGOSSA_SERVE_QUEUE" => Some("6".into()),
        "RETI_SERVE_QUEUE" => Some("7".into()),
        _ => None,
    });
    assert!(report.contains("serve.queue = 6  # env SARAGOSSA_SERVE_QUEUE"));
}

#[test]
fn installed_layers_reach_readers_before_kernel_capture() {
    const CHILD: &str = "SARAGOSSA_PROFILE_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let resolved = Resolved::resolve(
            Some("exact"),
            &[
                "serve.queue=5".into(),
                "acceleration.linear_ssm_bf16=false".into(),
            ],
        )
        .expect("invariant: valid profile");
        assert!(resolved.install());
        crate::initialize_kernel_environment();
        assert_eq!(super::super::serve_queue_depth(), 5);
        assert!(!super::super::env_flag(
            "SARAGOSSA_QWEN4_PREFILL_FAST",
            true
        ));
        assert!(super::super::env_flag(
            "SARAGOSSA_QWEN4_PREFILL_COOP",
            false
        ));
        let kernels = super::super::kernel_profile::KernelProfile::for_model_dir(Path::new(
            "models/Qwen3.6-35B-A3B-oQ8",
        ));
        assert!(!kernels.linear_ssm_bf16);
        assert!(!kernels.fused_moe_down_weighted_u8);
        return;
    }
    // Isolate OnceLock and environment changes; this child only resolves
    // settings and a model-name policy, never opens a model or a device.
    let mut command = std::process::Command::new(
        std::env::current_exe().expect("invariant: current test executable"),
    );
    command.args([
        "--exact",
        "runtime_flags::profile::tests::installed_layers_reach_readers_before_kernel_capture",
        "--nocapture",
        "--test-threads=1",
    ]);
    for (name, _) in std::env::vars_os() {
        if name
            .to_str()
            .is_some_and(|n| n.starts_with("SARAGOSSA_") || n.starts_with("RETI_"))
        {
            command.env_remove(name);
        }
    }
    let output = command
        .env(CHILD, "1")
        .env("SARAGOSSA_SERVE_QUEUE", "7")
        .env("SARAGOSSA_RUST_LINEAR_SSM_BF16", "true")
        .env("SARAGOSSA_QWEN4_PREFILL_COOP", "true")
        .output()
        .expect("invariant: child test executable");
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
}
