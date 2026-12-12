//! Guided-generation constraints applied on the CPU side.

mod json;
mod schema;

pub use schema::{JsonSchema, SchemaTokenCatalog, SchemaTokenConstraint};

pub use json::{JsonTokenCatalog, JsonTokenConstraint};

use crate::Result;

/// Opt-in filter applied to the logits before CPU sampling.
pub trait TokenConstraint: Send + Sync {
    /// Masks the logits that are not allowed in the current state.
    ///
    /// # Errors
    ///
    /// Returns an error if no token can extend the constraint.
    fn mask_logits(&self, logits: &mut [f32]) -> Result<()>;

    /// Records the token chosen by the sampler.
    ///
    /// # Errors
    ///
    /// Returns an error if the chosen token violates the constraint.
    fn accept_token(&self, token: usize) -> Result<()>;

    /// Tells whether the current state allows the generation to end.
    fn is_finished(&self) -> bool;
}
