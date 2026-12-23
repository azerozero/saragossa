//! Exercise the workflow's exit handling without installing cargo-mutants.
#![cfg(unix)]

#[test]
fn only_survivors_and_mutant_timeouts_are_nonfatal() {
    let workflow = include_str!("../.github/workflows/mutants.yml");
    let command = workflow
        .lines()
        .skip_while(|line| !line.trim_start().starts_with("cargo ") || !line.contains(" mutants "))
        .take_while(|line| line.starts_with("          "))
        .collect::<Vec<_>>()
        .join("\n")
        .replace("${{ matrix.file }}", "module.rs")
        .replace("${{ matrix.shard }}", "0/1");
    assert!(!command.is_empty(), "missing cargo-mutants step");
    // cargo-mutants 24.11.2, src/exit_code.rs: 4 is a failed baseline, 70 an internal error.
    for (code, expected) in [(0, 0), (1, 1), (2, 0), (3, 0), (4, 4), (70, 70), (127, 127)] {
        let status = std::process::Command::new("bash")
            .args(["-ec", &format!("cargo() {{ return {code}; }}\n{command}")])
            .status()
            .expect("invariant: bash for workflow test");
        assert_eq!(status.code(), Some(expected), "cargo-mutants exited {code}");
    }
    assert!(!workflow.contains("continue-on-error: true"));
    assert!(workflow.contains("if: always()\n        run: tail -n +1 mutants.out/*.txt"));
}
