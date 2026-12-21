//! Output of the information commands, available without model weights.

use std::process::Command;

#[test]
fn verbose_version_includes_the_embedded_revision() {
    let output = Command::new(env!("CARGO_BIN_EXE_saragossa"))
        .args(["--version", "--verbose"])
        .output()
        .expect("invariant: test binary available");
    assert!(output.status.success());
    assert!(output
        .stdout
        .ends_with(concat!("SARAGOSSA_GIT_SHA=", env!("SARAGOSSA_GIT_SHA"), "\n").as_bytes()));
}

#[test]
fn version_matches_package_and_is_listed_in_help() {
    for flag in ["--version", "-V", "--help"] {
        let output = Command::new(env!("CARGO_BIN_EXE_saragossa"))
            .arg(flag)
            .output()
            .expect("invariant: binaire de test disponible");
        assert!(output.status.success());
        assert!(output.stderr.is_empty());
        let stdout = String::from_utf8(output.stdout).expect("invariant: output UTF-8");
        if flag == "--help" {
            assert!(stdout.contains("--version --verbose"));
            assert!(stdout.contains("-V"));
        } else {
            assert_eq!(
                stdout,
                concat!("saragossa ", env!("CARGO_PKG_VERSION"), "\n")
            );
        }
    }
}
