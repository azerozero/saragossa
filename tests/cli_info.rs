//! Sortie des commandes d’information, accessibles sans poids de modèle.

use std::process::Command;

#[test]
fn version_matches_package_and_is_listed_in_help() {
    for flag in ["--version", "-V", "--help"] {
        let output = Command::new(env!("CARGO_BIN_EXE_saragossa"))
            .arg(flag)
            .output()
            .expect("invariant: binaire de test disponible");
        assert!(output.status.success());
        assert!(output.stderr.is_empty());
        let stdout = String::from_utf8(output.stdout).expect("invariant: sortie UTF-8");
        if flag == "--help" {
            assert!(stdout.contains("--version"));
            assert!(stdout.contains("-V"));
        } else {
            assert_eq!(
                stdout,
                concat!("saragossa ", env!("CARGO_PKG_VERSION"), "\n")
            );
        }
    }
}
