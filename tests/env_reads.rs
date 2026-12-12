//! Raw `env::var(` reads bypass the shared helpers in `runtime_flags`
//! (legacy `RETI_` alias, `--set`, profile, snapshot fingerprint). This test
//! fails on any new one in production code under `src/`.
//!
//! Scope: test files (any path containing `test`) and everything after a
//! `mod tests {` line are skipped. `env::var_os(` is not checked: test helpers
//! use it to save and restore values.

use std::path::Path;

/// Files allowed to read the environment directly: the helpers themselves,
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
            if line.contains("env::var(") {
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
        "use saragossa::runtime_flags::{{env_var, env_flag, env_var_exact}} instead:\n{}",
        hits.join("\n")
    );
}
