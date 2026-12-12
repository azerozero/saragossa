//! Metal backend flags. The env reads live in `runtime_flags::metal_flags`; this
//! module re-exports them and keeps the two helpers that need backend internals.

pub(crate) use crate::runtime_flags::metal_flags::*;

use super::{MetalExecutor, StackedAffineBuffers};

impl MetalExecutor {
    pub(super) fn linear_conv_norm_fused_enabled(&self) -> bool {
        #[cfg(feature = "devtools")]
        if let Some(case) = crate::runtime_flags::pairwise::current() {
            return case.p3;
        }
        self.kernel_profile.linear_conv_norm_fused
    }
}

pub(super) fn fast_gather_qmv_enabled(weight: &StackedAffineBuffers) -> bool {
    match crate::runtime_flags::gather_fast_mode() {
        Some("0") | Some("false") | Some("off") => false,
        Some("gateup") => weight.out_dim <= weight.in_dim,
        Some("down") => weight.out_dim > weight.in_dim,
        _ => true,
    }
}
