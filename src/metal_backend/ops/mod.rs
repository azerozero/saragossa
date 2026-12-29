//! Checked operation plans for resident graphs. Models own weights, state,
//! encoders and submission boundaries.

pub(crate) mod encode_ahead;
pub(crate) mod linear;
pub(crate) mod moe;
pub(crate) mod mtp;
pub(crate) mod norm;
pub(crate) mod scan;
#[cfg(test)]
pub(crate) mod shadow;
pub(crate) mod window;

impl super::MetalExecutor {
    pub(super) fn shared_linear(&self) -> bool {
        self.qwen_ops.linear || self.gemma_ops.linear
    }

    pub(super) fn shared_rms(&self) -> bool {
        self.qwen_ops.norm || self.gemma_ops.norm
    }
}
