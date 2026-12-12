#![cfg(gpu_metal)]

use saragossa::{InferError, KernelProfile, MetalExecutor};

#[test]
fn removed_chunked_flag_propagates_through_public_constructors(
) -> Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "SARAGOSSA_TEST_CHUNKED_REFUSAL_CHILD";
    if std::env::var_os(CHILD).is_some() {
        // Both entries feed the per-op and resident runtimes. The refusal
        // must precede device access, even if no GPU is available.
        for result in [
            MetalExecutor::new(),
            MetalExecutor::new_with_kernel_profile(KernelProfile::for_model_dir(
                std::path::Path::new("models/test"),
            )),
        ] {
            assert!(
                matches!(result, Err(InferError::Config(ref message))
                    if message.contains("SARAGOSSA_RUST_LINEAR_CHUNKED")
                        && message.contains("retired path")
                        && message.contains("remove the flag")),
                "the constructor must propagate the typed refusal of the removed flag"
            );
        }
        return Ok(());
    }

    // One process per value: no global environment change and no
    // sharing OnceLocks with the other tests run in parallel.
    for flag in ["SARAGOSSA_RUST_LINEAR_CHUNKED", "RETI_RUST_LINEAR_CHUNKED"] {
        for value in ["1", "true", "on"] {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "removed_chunked_flag_propagates_through_public_constructors",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env_remove("SARAGOSSA_RUST_LINEAR_CHUNKED")
                .env_remove("RETI_RUST_LINEAR_CHUNKED")
                .env_remove("SARAGOSSA_RUST_TRACE_LINEAR_ATTN")
                .env_remove("RETI_RUST_TRACE_LINEAR_ATTN")
                .env(flag, value)
                .output()?;
            assert!(
                output.status.success(),
                "{flag}={value}:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
    Ok(())
}
