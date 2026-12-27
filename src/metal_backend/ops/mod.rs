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
