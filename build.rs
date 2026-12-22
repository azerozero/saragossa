use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

// Keep the binary identifiable without running it. Source archives have no
// checkout, and a linked worktree has its own HEAD but shares branch refs.
fn git_revision() -> Option<String> {
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .env("GIT_OPTIONAL_LOCKS", "0")
            .args(args)
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    if !PathBuf::from(".git").exists() {
        return None;
    }
    // The index covers staging, including newly tracked files. Watch the
    // tracked paths themselves for unstaged edits and restores.
    for path in git(&["ls-files", "-z"])?.split_terminator('\0') {
        if path.contains(['\n', '\r']) {
            return None;
        }
        println!("cargo:rerun-if-changed={path}");
    }
    for name in ["HEAD", "index", "packed-refs"] {
        let path = git(&["rev-parse", "--git-path", name])?;
        // A missing Cargo input would force a rebuild on every invocation.
        // Packing a loose ref also removes the watched loose file.
        if name != "packed-refs" || Path::new(&path).exists() {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
        let path = git(&["rev-parse", "--git-path", &branch])?;
        // A commit on a packed branch creates a new loose ref.
        let watch = Path::new(&path).ancestors().find(|p| p.exists())?;
        println!("cargo:rerun-if-changed={}", watch.display());
    }
    let mut revision = git(&["rev-parse", "--verify", "HEAD"])?;
    if !git(&["status", "--porcelain", "--untracked-files=no"])?.is_empty() {
        revision.push_str("-dirty");
    }
    Some(revision)
}

// FROZEN Metal **steel-attention** preamble (Whisper large-v3-turbo encoder).
//
// Historically generated at build time by `vendor/mlx/.../make_compiled_preamble.sh`
// (preprocessor over the MLX headers). Since mlx-rs / vendor/mlx were removed,
// the output generated once and for all is EMBEDDED in
// `assets/steel_attention.metal` (deterministic, byte-identical, validated by the
// STT goldens). `build.rs` copies it into `OUT_DIR`, from where
// `metal_backend/mod.rs` pulls it in with `include_str!`. Regenerating (never
// needed in practice) means rerunning the upstream MLX script on `utils.h` +
// `steel_attention.h`.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let revision = git_revision();
    if revision.is_none() {
        println!("cargo:warning=Git revision unavailable, embedding unknown");
    }
    println!(
        "cargo:rustc-env=SARAGOSSA_GIT_SHA={}",
        revision.as_deref().unwrap_or("unknown")
    );
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_METAL");
    println!("cargo:rerun-if-changed=assets/steel_attention.metal");
    // Alias for the Metal path: `cfg(gpu_metal)` <=> `all(target_os = "macos", feature = "metal")`.
    println!("cargo:rustc-check-cfg=cfg(gpu_metal)");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && env::var_os("CARGO_FEATURE_METAL").is_some()
    {
        println!("cargo:rustc-cfg=gpu_metal");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let output = out_dir.join("steel_attention.metal");
    let target = env::var("TARGET")?;
    // Without the `metal` feature (or off Apple Silicon) the kernel is never
    // compiled: an empty file is enough to satisfy `include_str!`.
    if env::var_os("CARGO_FEATURE_METAL").is_none() || !target.contains("apple-darwin") {
        fs::write(output, "")?;
        return Ok(());
    }

    let frozen =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR")?).join("assets/steel_attention.metal");
    fs::copy(&frozen, &output).map_err(|e| {
        format!(
            "copy of the frozen Metal preamble {} → {}: {e}",
            frozen.display(),
            output.display()
        )
    })?;
    Ok(())
}
