//! Every env flag is read under `src/runtime_flags/`. Raw `env::var`,
//! `env::var_os`, `env::vars` and `env::vars_os` reads elsewhere bypass the
//! shared helpers (legacy `RETI_` alias, `--set`, profile, snapshot
//! fingerprint), so this test fails on any new one under `src/`.
//!
//! Scope: test files (any path containing `test`) and everything after a
//! `mod tests {` line are skipped.

use std::path::Path;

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
