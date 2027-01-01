use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, env, path::PathBuf, time::SystemTime};

pub type Flags = BTreeMap<String, String>;

pub const HELP: &str = "cargo xtask abba --test PATH --arm A=KEY=VALUE,... --arm B=KEY=VALUE,... --len 4096,32768 --blocks 3|12 [--seed N] [--margin 1.05]
cargo xtask abba --test DECODE_PATH --baseline SHA=LIBTEST_A --bin LIBTEST_B --len 4096,32768 --blocks 12
cargo xtask profile [--test PATH] [--mode 1|2|both] [--len 4096,32768]
cargo xtask profile --metal --bin PATH/TO/saragossa --ids FILE [--len 4096] [--tokens 64]
    [--sections | --dispatch [--untraced-ms MS | --abba FILE --abba-arm A|B]] [--shader-timeline] [--top 20]
cargo xtask oracle --test PATH [--test PATH ...] [--len 4096,32768]
cargo xtask resume DIR/partial.json
With --baseline, both libtests require matching LIBTEST.build.json files (docs/perf/tracing.md).
Common options: --timeout-secs 3600 --owner NAME --prio 15 --out NEW_DIR --bin LIBTEST --ids 'p{len}.ids' --env KEY=VALUE --allow-daemon NAME
Use exact ignored library paths, SARAGOSSA_QWEN4EXP_DIR and --ids or SARAGOSSA_QWEN4_DIAG_IDS.
Run outside gpulock. See docs/perf/methodology.md.";

pub const PROFILE: &str = "decode_resident::flash_next::tests::profile_qwen4_row_prefill";
pub const ROWS: &str = "SARAGOSSA_QWEN4_PREFILL_ROWS";
pub const MODEL: &str = "SARAGOSSA_QWEN4EXP_DIR";
pub const IDS: &str = "SARAGOSSA_QWEN4_DIAG_IDS";
pub const AHEAD: &str = "SARAGOSSA_QWEN4_ENCODE_AHEAD";

pub fn decode_probe(test: &str) -> bool {
    matches!(
        test.rsplit("::").next(),
        Some("qwen4_decode_ar_abba" | "qwen4_decode_mtp1_abba")
    )
}

const MOE_DECODE: &str = "SARAGOSSA_QWEN4_MOE_DECODE";
const MOE: &str = "SARAGOSSA_QWEN4_PREFILL_MOE_SEG";
const QSA: &str = "SARAGOSSA_QWEN4_QSA_ONEPASS";
const SCAN: &str = "SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED";
const PREWORK: &str = "SARAGOSSA_QWEN4_PREFILL_DN_PREWORK";
const GEMM: &str = "SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM";
const BA_NAX: &str = "SARAGOSSA_QWEN4_PREFILL_DN_BA_NAX";
const CLEAN: &[&str] = &[
    "SARAGOSSA_FLASH_NEXT_PROFILE",
    "SARAGOSSA_RUST_DECODE_PROFILE",
    "SARAGOSSA_QWEN4_PREFILL_PROFILE",
    "SARAGOSSA_QWEN4_DECODE_TRACE",
    "SARAGOSSA_RUST_GPU_TIMESTAMPS",
    "SARAGOSSA_RUST_GPU_COUNTERS",
    "SARAGOSSA_RUST_TRACE_DISPATCH_PATH",
    "SARAGOSSA_RUST_DECODE_PROFILE_SITES",
    "SARAGOSSA_RUST_TRACE_COMPONENTS",
];

#[derive(Debug, Serialize, Deserialize)]
pub struct Options {
    pub command: String,
    pub tests: Vec<String>,
    pub arms: [Flags; 2],
    pub flags: Flags,
    pub lengths: Vec<usize>,
    pub blocks: usize,
    pub owner: String,
    pub prio: u8,
    pub out: PathBuf,
    pub binary: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<(String, PathBuf)>,
    pub ids: Option<String>,
    pub modes: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metal: Option<crate::metal::Metal>,
    pub seed: u64,
    pub margin: f64,
    pub timeout_secs: u64,
    pub allow_daemons: Vec<String>,
}

fn flag(s: &str) -> Result<(String, String)> {
    let (key, value) = s.split_once('=').context("expected KEY=VALUE")?;
    ensure!(
        [
            "SARAGOSSA_QWEN4_",
            "SARAGOSSA_RUST_",
            "SARAGOSSA_FLASH_NEXT_",
            "SARAGOSSA_OLALA_"
        ]
        .iter()
        .any(|prefix| key.starts_with(prefix))
            && key != IDS
            && !CLEAN.contains(&key)
            && key
                .bytes()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
            && !value.is_empty()
            && !value.contains(['\n', '\r']),
        "invalid or reserved engine setting: {key}"
    );
    // Keep the off/on arm checks numeric. For DN u8, "on" still means 4x1.
    let value = match key {
        GEMM if value.eq_ignore_ascii_case("off") => "0",
        GEMM if value.eq_ignore_ascii_case("on") => "1",
        _ => value,
    };
    Ok((key.into(), value.into()))
}

impl Options {
    pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let command = args.next().context(HELP)?;
        ensure!(
            matches!(command.as_str(), "abba" | "oracle" | "profile"),
            "{HELP}"
        );
        let mut options = Self {
            command,
            tests: vec![],
            arms: Default::default(),
            flags: Flags::new(),
            lengths: vec![],
            blocks: 3,
            owner: "xtask".into(),
            prio: 15,
            out: PathBuf::from(format!(
                ".tmp/bench-{}",
                SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)?
                    .as_nanos()
            )),
            binary: None,
            baseline: None,
            ids: env::var(IDS).ok(),
            modes: vec![1, 2],
            metal: None,
            seed: getrandom::u64()?,
            margin: 1.0,
            timeout_secs: 3600,
            allow_daemons: vec![],
        };
        let mut explicit = Flags::new();
        let mut seen = std::collections::BTreeSet::new();
        let args: Vec<_> = args.collect();
        if options.command == "profile" && args.iter().any(|a| a == "--metal") {
            options.metal = Some(crate::metal::Metal::default());
        }
        let mut args = args.into_iter();
        while let Some(key) = args.next() {
            if let Some(metal) = &mut options.metal {
                if metal.switch(&key)? {
                    ensure!(seen.insert(key.clone()), "duplicate {key}");
                    continue;
                }
            }
            let val = args
                .next()
                .with_context(|| format!("missing value for {key}"))?;
            ensure!(
                !val.is_empty() && !val.starts_with("--"),
                "missing value for {key}"
            );
            ensure!(
                matches!(
                    key.as_str(),
                    "--arm" | "--env" | "--test" | "--allow-daemon"
                ) || seen.insert(key.clone()),
                "duplicate {key}"
            );
            match key.as_str() {
                "--test" => {
                    ensure!(
                        val.split("::").all(|part| !part.is_empty()
                            && part.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'))
                            && !options.tests.contains(&val),
                        "invalid or duplicate exact path {val}"
                    );
                    options.tests.push(val);
                }
                "--timeout-secs" => options.timeout_secs = val.parse()?,
                "--allow-daemon" => {
                    ensure!(
                        !val.contains(['/', '\n', '\r']) && !options.allow_daemons.contains(&val),
                        "expected a unique daemon basename"
                    );
                    options.allow_daemons.push(val);
                }
                "--out" => options.out = val.into(),
                "--bin" => options.binary = Some(PathBuf::from(val).canonicalize()?),
                "--baseline" if options.command == "abba" => {
                    let (revision, path) = val.split_once('=').context("expected SHA=LIBTEST_A")?;
                    ensure!(
                        revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()),
                        "use a full baseline commit SHA"
                    );
                    options.baseline = Some((
                        revision.to_ascii_lowercase(),
                        PathBuf::from(path).canonicalize()?,
                    ));
                }
                "--owner" => options.owner = val,
                "--prio" => options.prio = val.parse()?,
                "--ids" => options.ids = Some(val),
                "--len" => {
                    for s in val.split(',') {
                        let n = s.parse()?;
                        ensure!(
                            n > 1 && !options.lengths.contains(&n),
                            "invalid or duplicate length {n}"
                        );
                        options.lengths.push(n);
                    }
                }
                "--env" => {
                    let (k, v) = flag(&val)?;
                    ensure!(explicit.insert(k, v).is_none(), "duplicate --env setting");
                }
                "--arm" if options.command == "abba" => {
                    let (label, settings) =
                        val.split_once('=').context("expected A=... or B=...")?;
                    let arm = match label {
                        "A" => &mut options.arms[0],
                        "B" => &mut options.arms[1],
                        _ => bail!("expected arm A or B"),
                    };
                    ensure!(arm.is_empty(), "duplicate arm {label}");
                    for s in settings.split(',') {
                        let (k, v) = flag(s)?;
                        ensure!(arm.insert(k, v).is_none(), "duplicate arm setting");
                    }
                }
                "--blocks" if options.command == "abba" => options.blocks = val.parse()?,
                "--seed" if options.command == "abba" => options.seed = val.parse()?,
                "--margin" if options.command == "abba" => options.margin = val.parse()?,
                "--mode" if options.command == "profile" => {
                    options.modes = match val.as_str() {
                        "1" => vec![1],
                        "2" => vec![2],
                        "both" => vec![1, 2],
                        _ => bail!("expected 1, 2 or both"),
                    }
                }
                _ if options.metal.is_some() => {
                    options
                        .metal
                        .as_mut()
                        .context("missing Metal options")?
                        .value(&key, &val)?;
                }
                _ => bail!("unknown option {key} for {}", options.command),
            }
        }
        let o = &mut options;
        ensure!(
            o.timeout_secs > 0
                && o.prio < 100
                && matches!(o.blocks, 3 | 12)
                && o.margin.is_finite()
                && o.margin > 0.0,
            "invalid timeout, priority, block count or margin"
        );
        if let Some(metal) = &o.metal {
            metal.validate(o, seen.contains("--mode"))?;
            o.tests.push("qwen4-greedy".into());
            o.modes = vec![0];
            if o.lengths.is_empty() {
                o.lengths.push(4096);
            }
        }
        if o.command == "profile" && o.tests.is_empty() {
            o.tests.push(PROFILE.into());
        }
        ensure!(
            !o.tests.is_empty() && (o.command != "abba" || o.tests.len() == 1),
            "provide exact --test path(s)"
        );
        if o.lengths.is_empty() {
            ensure!(o.command != "abba", "abba requires --len");
            o.lengths.push(
                if o.command == "profile" && o.tests.iter().any(|t| t == PROFILE) {
                    4096
                } else {
                    0
                },
            );
        }
        if o.lengths.len() > 1 {
            ensure!(
                o.ids.as_deref().is_some_and(|p| p.contains("{len}")),
                "use --ids 'p{{len}}.ids' for multiple lengths"
            );
        }
        for key in [
            MODEL,
            ROWS,
            "SARAGOSSA_QWEN4_PREFILL_FAST",
            "SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT",
        ] {
            if let Ok(v) = env::var(key) {
                o.flags.insert(key.into(), v);
            }
        }
        o.flags.entry(ROWS.into()).or_insert_with(|| "2048".into());
        o.flags.extend(explicit);
        for key in CLEAN {
            o.flags.insert((*key).into(), "0".into());
        }
        if let Some(metal) = &o.metal {
            ensure!(o.flags.contains_key(MODEL), "set {MODEL} for --metal");
            metal.configure(&mut o.flags);
        }
        for key in ["SARAGOSSA_REQUIRE_METAL", "SARAGOSSA_REQUIRE_REAL_MODELS"] {
            o.flags.insert(key.into(), "1".into());
        }
        for flags in std::iter::once(&o.flags).chain(o.arms.iter()) {
            if let Some(rows) = flags.get(ROWS) {
                rows.parse::<usize>().context("invalid prefill rows")?;
            }
            if let Some(variant) = flags.get("SARAGOSSA_QWEN4_PREFILL_MOE_SEG_VARIANT") {
                ensure!(
                    matches!(variant.as_str(), "base" | "single" | "bm32" | "staged"),
                    "unavailable segmented MoE schedule: {variant}"
                );
            }
            if let Some(value) = flags.get(GEMM) {
                ensure!(
                    matches!(
                        value.to_ascii_lowercase().as_str(),
                        "0" | "1" | "4x1" | "2x2"
                    ),
                    "use 0/off, 1/on, 4x1 or 2x2 for {GEMM}"
                );
            }
            for key in [
                MOE,
                AHEAD,
                MOE_DECODE,
                QSA,
                SCAN,
                PREWORK,
                BA_NAX,
                "SARAGOSSA_QWEN4_PREFILL_FAST",
            ] {
                if let Some(value) = flags.get(key) {
                    ensure!(matches!(value.as_str(), "0" | "1"), "use 0 or 1 for {key}");
                }
            }
        }
        if o.command == "abba" {
            let [a, b] = &o.arms;
            if let Some((_, baseline)) = &o.baseline {
                ensure!(
                    decode_probe(o.endpoint()) && a.is_empty() && b.is_empty(),
                    "--baseline requires a decode probe and common --env settings only"
                );
                let candidate = o
                    .binary
                    .as_ref()
                    .context("supply the candidate with --bin")?;
                ensure!(
                    baseline != candidate && baseline.is_file() && candidate.is_file(),
                    "expected two distinct libtest files"
                );
            } else {
                ensure!(
                    !a.is_empty() && a.keys().eq(b.keys()),
                    "A and B must explicitly set the same keys"
                );
            }
            let switches: &[&str] = match o.endpoint() {
                "ar-moe" => &[MOE],
                "decode-ar-moe" | "decode-mtp1-moe" => &[MOE_DECODE],
                "mtp1-qsa" => &[QSA],
                "ar-dn" => {
                    // NOTE: A suppresses both paths. FAST would implicitly enable scan in B.
                    ensure!(a.contains_key(SCAN), "set {SCAN} explicitly in both arms");
                    ensure!(
                        [&o.flags, a, b]
                            .iter()
                            .all(|flags| flags.get(GEMM).is_none_or(|v| v == "0")),
                        "use qwen4_dn_u8_abba to compare {GEMM}"
                    );
                    // Record the probe's fixed reference in the run manifest too.
                    o.flags.insert(GEMM.into(), "0".into());
                    &[SCAN, PREWORK]
                }
                "ar-dn-u8" => &[GEMM],
                _ => &[],
            };
            if !switches.is_empty() {
                ensure!(a != b, "the in-process probe needs an off/on contrast");
                for (key, value) in a {
                    if switches.contains(&key.as_str()) {
                        ensure!(value == "0", "in-process probes require A=off, B=on");
                    } else {
                        ensure!(value == &b[key], "in-process probe cannot vary {key}");
                    }
                }
                for &key in switches {
                    ensure!(!o.flags.contains_key(key), "pass {key} through --arm");
                }
            }
        }
        Ok(options)
    }

    pub fn endpoint(&self) -> &str {
        match self.tests[0].rsplit("::").next() {
            Some("moe_decode_ar_abba") => "decode-ar-moe",
            Some("moe_decode_mtp1_abba") => "decode-mtp1-moe",
            Some("qwen4_moe_seg_ttft_abba") => "ar-moe",
            Some("qwen4_dn_abba") => "ar-dn",
            Some("qwen4_dn_u8_abba") => "ar-dn-u8",
            Some("qwen4_qsa_onepass_ttft_abba") => "mtp1-qsa",
            Some("qwen4_warm_prefill_ttft") => "ar",
            Some("qwen4_warm_mtp_ttft") => "mtp1",
            _ => &self.tests[0],
        }
    }

    pub fn single(&self) -> bool {
        if self.baseline.is_some() {
            return true;
        }
        // NOTE: Only this switch has a thread-local decode override. Keep
        // process isolation when comparing any other setting.
        if decode_probe(self.endpoint())
            && self
                .arms
                .iter()
                .all(|a| a.len() == 1 && a.contains_key(AHEAD))
        {
            return false;
        }
        !matches!(
            self.endpoint(),
            "ar-moe" | "ar-dn" | "ar-dn-u8" | "mtp1-qsa" | "decode-ar-moe" | "decode-mtp1-moe"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_uses_separate_decode_processes_and_common_settings() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let a = dir.path().join("a");
        let b = dir.path().join("b");
        std::fs::write(&a, "A")?;
        std::fs::write(&b, "B")?;
        let base = format!(
            "abba --test qwen4_decode_ar_abba --len 4096,32768 --blocks 12 --ids p{{len}}.ids --baseline {}={}",
            "a".repeat(40),
            a.display()
        );
        let args = format!("{base} --bin {} --env {AHEAD}=1", b.display());
        let parse = |s: &str| Options::parse(s.split_whitespace().map(str::to_owned));
        let options = parse(&args)?;
        assert!(options.single());
        assert_eq!(options.baseline.unwrap().1, a.canonicalize()?);
        assert!(parse(&base).is_err());
        assert!(parse(&args.replace("qwen4_decode_ar_abba", "qwen4_warm_prefill_ttft")).is_err());
        assert!(parse(&args.replace(&"a".repeat(40), "main")).is_err());
        assert!(parse(&format!("{args} --arm A={AHEAD}=0 --arm B={AHEAD}=1")).is_err());
        assert!(parse(&format!("{base} --bin {}", a.display())).is_err());
        Ok(())
    }

    #[test]
    fn decode_arms_validate_explicit_values_and_allow_controls() -> Result<()> {
        for task in ["ar", "mtp1"] {
            let parse = |a, b| {
                let cmd = format!("abba --test tests::qwen4_decode_{task}_abba --arm A={AHEAD}={a} --arm B={AHEAD}={b} --len 4096");
                Options::parse(cmd.split_whitespace().map(str::to_owned))
            };
            for (a, b) in [("0", "1"), ("1", "0"), ("0", "0"), ("1", "1")] {
                assert!(!parse(a, b)?.single());
            }
            assert!(parse("invalid", "0").is_err());
            assert!(parse("0", "2").is_err());
        }
        Ok(())
    }

    #[test]
    fn decode_moe_arms_require_an_isolated_switch() -> Result<()> {
        for mode in ["ar", "mtp1"] {
            let args = format!(
                "abba --test decode_resident::flash_next::tests::moe_decode::moe_decode_{mode}_abba --len 4096,32768 --ids p{{len}}.ids --arm A={MOE_DECODE}=0 --arm B={MOE_DECODE}=1"
            );
            let parse = |s: &str| Options::parse(s.split_whitespace().map(str::to_owned));
            let opts = parse(&args)?;
            assert!(!opts.single());
            assert_eq!(opts.endpoint(), format!("decode-{mode}-moe"));
            assert!(parse(&args.replace("=1", "=0")).is_err());
            assert!(parse(&args.replace(MOE_DECODE, MOE)).is_err());
            assert!(parse(&args.replace("=1", "=2")).is_err());
        }
        Ok(())
    }

    #[test]
    fn dn_arms_select_one_comparison() -> Result<()> {
        let parse = |s: &str| Options::parse(s.split_whitespace().map(str::to_owned));
        let scan =
            format!("abba --test qwen4_dn_abba --arm A={SCAN}=0 --arm B={SCAN}=1 --len 4096");
        let gemm =
            format!("abba --test qwen4_dn_u8_abba --arm A={GEMM}=0 --arm B={GEMM}=4x1 --len 4096");
        for layout in ["1", "4x1", "2X2"] {
            let options = parse(&format!(
                "{} --env {SCAN}=1 --env {PREWORK}=0",
                gemm.replace("4x1", layout)
            ))?;
            assert_eq!(options.endpoint(), "ar-dn-u8");
            assert!(!options.single());
        }
        assert_eq!(parse(&scan)?.flags[GEMM], "0");
        assert_eq!(parse(&format!("{scan} --env {GEMM}=off"))?.flags[GEMM], "0");
        let aliases = parse(&gemm.replace("=0 ", "=off ").replace("4x1", "on"))?;
        assert_eq!(aliases.arms[0][GEMM], "0");
        assert_eq!(aliases.arms[1][GEMM], "1");
        assert!(parse(&scan.replace(SCAN, &format!("{SCAN}=0,{PREWORK}"))).is_ok());
        for invalid in [
            format!("{scan} --env {GEMM}=4x1"),
            scan.replace(SCAN, &format!("{GEMM}=2x2,{SCAN}")),
            scan.replace(SCAN, PREWORK),
            scan.replace("dn_abba", "dn_u8_abba"),
            gemm.replace("4x1", "4x2"),
            gemm.replace("4x1", "0"),
            gemm.replace("dn_u8_abba", "dn_abba"),
            gemm.replace("=0 ", &format!("=0,{SCAN}=0 "))
                .replace("=4x1 ", &format!("=4x1,{SCAN}=1 ")),
            format!("{gemm} --env {GEMM}=1"),
        ] {
            assert!(parse(&invalid).is_err(), "{invalid}");
        }
        Ok(())
    }

    #[test]
    fn reject_confounded_or_malformed_designs_before_locking() {
        let valid = format!(
            "abba --test qwen4_dn_abba --arm A={SCAN}=0 --arm B={SCAN}=1 --len 4096 --blocks 3"
        );
        let parse = |s: &str| Options::parse(s.split_whitespace().map(str::to_owned));
        assert!(parse(&valid).is_ok());
        for key in ["SARAGOSSA_OLALA_EXACT", "SARAGOSSA_FLASH_NEXT_STEPS"] {
            assert!(parse(
                &valid
                    .replace("qwen4_dn_abba", "external")
                    .replace(SCAN, key)
            )
            .is_ok());
        }
        for command in [
            valid.replace("--blocks 3", "--blocks 4"),
            valid.replace("4096", "4096,4096"),
            valid.replace(SCAN, QSA),
            valid.replace(SCAN, CLEAN[1]),
            valid.replace("A=", "B="),
            valid.replace("=1 ", "=invalid "),
            format!("{valid} --prio 100"),
            format!("{valid} --timeout-secs 0"),
            format!("{valid} --allow-daemon /opt/daemon"),
            format!("{valid} --allow-daemon helper --allow-daemon helper"),
            format!("{valid} --margin NaN"),
            format!("{valid} --env {SCAN}=1"),
        ] {
            assert!(parse(&command).is_err(), "{command}");
        }
    }
}
