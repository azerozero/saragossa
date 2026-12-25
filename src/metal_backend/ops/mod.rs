//! Checked operation plans for resident graphs. Models own weights, state,
//! encoders and submission boundaries.

pub(crate) mod linear;
#[cfg(test)]
pub(crate) mod shadow;
