//! Audio witnesses keep only valid rows and preserve call boundaries.
use super::*;
use crate::runtime_flags::{self as flags, with_audio_ops, AudioOps};
use sha2::{Digest, Sha256};

pub(crate) fn floats(name: &str, data: &[f32]) {
    assert!(
        !data.is_empty() && data.iter().all(|x| x.is_finite()),
        "{name}"
    );
    terminal(name, data.iter().map(|x| x.to_bits()).collect());
}

pub(crate) fn replay(family: &str, run: impl Fn() -> Result<()>) -> Result<()> {
    let math = crate::runtime_flags::metal_flags::metal_fast_math_enabled();
    eprintln!("ops9-policy {family} math={}", u8::from(math));
    let observe = |ops| {
        with_audio_ops(ops, || {
            capture(|| {
                let paths = crate::metal_backend::capture_dispatch_paths(&run)?;
                if !paths.is_empty() {
                    let hash = Sha256::digest(paths.join("\n").as_bytes());
                    terminal(
                        "dispatches",
                        hash.chunks_exact(4)
                            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                            .collect(),
                    );
                }
                Ok(())
            })
        })
    };
    let selected = AudioOps::resolve();
    let trace = observe(selected)?;
    let check = |trace: &Capture<()>, ops: AudioOps| {
        if family.starts_with("whisper") {
            assert_eq!(trace.visited.contains("shared_whisper"), ops.whisper);
        } else if family.starts_with("tts") {
            let qkv = ["shared_merged", "shared_separate", "shared_concat"];
            let count = qkv
                .iter()
                .filter(|&&name| trace.visited.contains(name))
                .count();
            assert_eq!(
                count,
                usize::from(ops.predictor && !trace.visited.contains("cp_general"))
            );
            if family == "tts" {
                assert_eq!(trace.visited.contains("shared_input"), ops.predictor);
            }
        }
    };
    check(&trace, selected);
    let synthetic = family.ends_with("-synthetic") && flags::env_var_exact("OPS9_DRIVER").is_none();
    if synthetic || flags::ops_shadow() {
        // NOTE: Fresh executors and caches prevent a second append or draw
        // on live state. CI exercises both paths without process settings.
        let other_ops = if synthetic {
            AudioOps {
                whisper: !selected.whisper,
                predictor: !selected.predictor,
                ..selected
            }
        } else {
            AudioOps::default()
        };
        let other = observe(other_ops)?;
        check(&other, other_ops);
        assert_eq!(trace.words.len(), other.words.len());
        for ((a, x), (b, y)) in trace.words.iter().zip(&other.words) {
            assert_eq!(a, b);
            assert_eq!(x.len(), y.len(), "{a}");
            assert_eq!(
                x.iter().zip(y).position(|(u, v)| u != v),
                None,
                "first word in {a}"
            );
        }
        eprintln!("ops9-shadow {family} ok");
    }
    assert!(!trace.words.is_empty());
    for (index, (name, words)) in trace.words.iter().enumerate() {
        assert!(!words.is_empty(), "{name}");
        let hash = crate::hex(Sha256::digest(bytemuck::cast_slice(words)));
        eprintln!("ops9-bit {index} {name} {} {hash}", words.len());
    }
    eprintln!("ops9-path {family} {:?}", trace.visited);
    Ok(())
}
