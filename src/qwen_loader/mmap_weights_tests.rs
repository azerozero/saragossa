//! End-to-end oracle for zero-copy mmap weights against the copy path.

use super::*;

const CHILD_OUT: &str = "SARAGOSSA_MMAP_TEST_OUT";
const TEST: &str = "qwen_loader::mmap_weights_tests::mmap_weights_logits_match_copy_bitwise";

/// Bit-identical logits between `SARAGOSSA_RUST_MMAP_WEIGHTS=0` and `=1`
/// on the real model `SARAGOSSA_MMAP_TEST_MODEL_DIR` (dense, MoE with a
/// shared expert, realigned shards or not). The flag is frozen by OnceLock, so each
/// variant runs in a fresh process, which also reports the number of mmap
/// views created (0 expected without the flag, and 0 on an MLX shard whose
/// header misaligns every tensor).
#[test]
#[ignore = "real weights (SARAGOSSA_MMAP_TEST_MODEL_DIR) and Metal device required"]
fn mmap_weights_logits_match_copy_bitwise() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_MMAP_TEST_MODEL_DIR").map(PathBuf::from)
    else {
        eprintln!("mmap test skipped: set SARAGOSSA_MMAP_TEST_MODEL_DIR");
        return;
    };
    if let Some(out) = std::env::var_os(CHILD_OUT).map(PathBuf::from) {
        let assets = ModelAssets::load_local(&model_dir).expect("invariant: model assets");
        let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
        let model = crate::load_causal_decoder_for_metal(&assets, &executor)
            .expect("invariant: model loadable on Metal")
            .with_metal_executor(executor)
            .expect("invariant: Metal runtime attached");
        let mut tokens: Vec<usize> = assets
            .tokenizer
            .encode("Le cache LRU évince l'entrée la moins récemment utilisée, car")
            .expect("invariant: tokenization")
            .into_iter()
            .map(|id| id as usize)
            .collect();
        let mut bytes = Vec::new();
        // Prefill then a few greedy steps: each pass rereads all the weights.
        for _ in 0..4 {
            let logits = model.next_logits(&tokens).expect("invariant: forward");
            let data = logits.data();
            bytes.extend(data.iter().flat_map(|value| value.to_bits().to_le_bytes()));
            let argmax = data
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(index, _)| index)
                .expect("invariant: non-empty logits");
            tokens.push(argmax);
        }
        std::fs::write(&out, bytes).expect("invariant: logits written");
        let views =
            crate::metal_backend::MMAP_WEIGHT_VIEWS.load(std::sync::atomic::Ordering::Relaxed);
        std::fs::write(out.with_extension("views"), views.to_string())
            .expect("invariant: counter written");
        return;
    }
    let dir = tempfile::tempdir().expect("invariant: temporary directory");
    let mut runs = Vec::new();
    for flag in ["0", "1"] {
        let out = dir.path().join(format!("logits-{flag}.bin"));
        let status = std::process::Command::new(std::env::current_exe().expect("invariant: exe"))
            .args(["--exact", TEST, "--ignored", "--nocapture"])
            .env(CHILD_OUT, &out)
            .env("SARAGOSSA_RUST_MMAP_WEIGHTS", flag)
            .status()
            .expect("invariant: child process launched");
        assert!(status.success(), "flag={flag}: {status}");
        let views: usize = std::fs::read_to_string(out.with_extension("views"))
            .expect("invariant: counter read")
            .parse()
            .expect("invariant: integer counter");
        eprintln!("mmap flag={flag} vues={views}");
        runs.push((std::fs::read(&out).expect("invariant: logits read"), views));
    }
    assert_eq!(runs[0].1, 0, "mmap views without the flag");
    assert!(!runs[0].0.is_empty());
    assert!(
        runs[0].0 == runs[1].0,
        "logits differ between copy and mmap"
    );
}
