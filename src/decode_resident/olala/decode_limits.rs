//! Fused MoE and Mamba decode index eight SIMD groups per threadgroup.

use crate::{InferError, Result};

pub(super) const THREADS: usize = 256;

pub(super) fn check_pipeline(name: &str, width: u64, limit: u64) -> Result<()> {
    if width != 32 || limit < THREADS as u64 {
        return Err(InferError::Metal(format!(
            "Olala {name} requires SIMD width 32 and {THREADS} threads, got {width} and {limit}"
        )));
    }
    Ok(())
}

#[test]
fn olala_decode_pipeline_limits_preserve_strict_requests() -> Result<()> {
    use crate::runtime_flags::olala::{KernelLever, OlalaFast};

    let name = "olala_decode_experts";
    check_pipeline(name, 32, 256)?;
    check_pipeline(name, 32, 1024)?;
    for (width, limit) in [(16, 256), (64, 512), (32, 255)] {
        let init = || check_pipeline(name, width, limit);
        assert_eq!(
            OlalaFast::DEFAULT.optional_kernel(KernelLever::MoeDecode, init())?,
            None
        );
        assert!(matches!(
            OlalaFast::XP.optional_kernel(KernelLever::MoeDecode, init()),
            Err(InferError::Metal(message)) if message.contains(name)
        ));
    }
    Ok(())
}
