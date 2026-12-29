//! Every env flag is read under `src/runtime_flags/`. Raw `env::var`,
//! `env::var_os`, `env::vars` and `env::vars_os` reads elsewhere bypass the
//! shared helpers (legacy `RETI_` alias, `--set`, profile, snapshot
//! fingerprint), so this test fails on any new one under `src/`.
//!
//! Scope: test files (any path containing `test`) and everything after a
//! `mod tests {` line are skipped.

use std::path::Path;

// Exercise the private resolver even for switches compiled out of a CPU build.
#[path = "../src/runtime_flags/ops.rs"]
mod ops;

/// Files allowed to read the environment directly: `runtime_flags`,
/// the relay handshake (inherited fds) and the Hugging Face cache lookup
/// (`HF_HOME` and friends, not engine settings). `golden/external.rs` is test
/// code that the binary also includes by `#[path]`, where `crate::` differs.
fn allowed(rel: &str) -> bool {
    rel.starts_with("runtime_flags")
        || rel == "serve/relay.rs"
        || rel == "golden/external.rs"
        || rel
            .rsplit('/')
            .next()
            .is_some_and(|name| name.starts_with("hf_"))
        || rel.contains("test")
}

fn scan(dir: &Path, root: &Path, hits: &mut Vec<String>) {
    let entries = std::fs::read_dir(dir).expect("invariant: src/ is readable");
    for entry in entries {
        let path = entry.expect("invariant: readable entry").path();
        if path.is_dir() {
            scan(&path, root, hits);
            continue;
        }
        if path.extension().is_none_or(|ext| ext != "rs") {
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .expect("invariant: under src/")
            .to_string_lossy()
            .replace('\\', "/");
        if allowed(&rel) {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("invariant: UTF-8 source");
        for (index, line) in text.lines().enumerate() {
            if line.trim_start().starts_with("mod tests {") {
                break;
            }
            if ["env::var(", "env::var_os(", "env::vars(", "env::vars_os("]
                .iter()
                .any(|read| line.contains(read))
            {
                hits.push(format!("src/{rel}:{}: {}", index + 1, line.trim()));
            }
        }
    }
}

#[test]
fn no_raw_env_var_reads_outside_runtime_flags() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut hits = Vec::new();
    scan(&root, &root, &mut hits);
    assert!(
        hits.is_empty(),
        "read env flags through saragossa::runtime_flags instead:\n{}",
        hits.join("\n")
    );
}

#[test]
fn each_ops_switch_has_a_default_plan_and_fallback() {
    use std::collections::BTreeSet;

    let is_ops =
        |key: &str| key.starts_with("SARAGOSSA_OPS_") || key.starts_with("SARAGOSSA_QWEN4_OPS_");
    // Exclude the prefixes and format strings used to exercise families
    // of switches in the runtime flag tests.
    let switches: BTreeSet<_> = include_str!("../src/runtime_flags.rs")
        .split('"')
        .filter(|key| is_ops(key) && !key.ends_with('_') && !key.contains('{'))
        .collect();
    assert!(!switches.is_empty());
    let mut documented = BTreeSet::new();
    for row in include_str!("../docs/perf/ops-layer.md").lines() {
        let Some(row) = row.strip_prefix("| `") else {
            continue;
        };
        let Some((key, cells)) = row.split_once("` |") else {
            continue;
        };
        if is_ops(key) {
            assert!(documented.insert(key), "duplicate row for {key}");
            let cells: Vec<_> = cells.split_terminator('|').map(str::trim).collect();
            assert!(
                matches!(cells.as_slice(), ["On" | "Off", plan, fallback]
                    if !plan.is_empty() && !fallback.is_empty()),
                "missing default, plan or fallback for {key}"
            );
            let enabled = ops::enabled(key, |_| None);
            assert_eq!(
                cells[0],
                if enabled { "On" } else { "Off" },
                "wrong default for {key} in docs/perf/ops-layer.md"
            );
        }
    }
    assert_eq!(documented, switches, "update docs/perf/ops-layer.md");
}
