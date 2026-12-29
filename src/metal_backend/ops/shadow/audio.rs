//! Audio witnesses keep only valid rows and preserve call boundaries.
use super::*;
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
    let trace = capture(|| {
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
    })?;
    assert!(!trace.words.is_empty());
    for (index, (name, words)) in trace.words.iter().enumerate() {
        assert!(!words.is_empty(), "{name}");
        let hash = crate::hex(Sha256::digest(bytemuck::cast_slice(words)));
        eprintln!("ops9-bit {index} {name} {} {hash}", words.len());
    }
    eprintln!("ops9-path {family} {:?}", trace.visited);
    Ok(())
}
