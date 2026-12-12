//! Forward runtime selection for the experimental decoder.

#[cfg(not(gpu_metal))]
use std::marker::PhantomData;

/// Runtime used by layer operations.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForwardRuntime<'a> {
    rope_positions: Option<&'a [[usize; 3]]>,
    #[cfg(gpu_metal)]
    metal: Option<&'a crate::MetalExecutor>,
    #[cfg(not(gpu_metal))]
    _marker: PhantomData<&'a ()>,
}

impl<'a> ForwardRuntime<'a> {
    /// Returns the pure CPU runtime.
    #[must_use]
    pub fn cpu() -> Self {
        Self {
            rope_positions: None,
            #[cfg(gpu_metal)]
            metal: None,
            #[cfg(not(gpu_metal))]
            _marker: PhantomData,
        }
    }

    /// Returns the Metal runtime.
    #[cfg(gpu_metal)]
    #[must_use]
    pub fn metal(executor: &'a crate::MetalExecutor) -> Self {
        Self {
            metal: Some(executor),
            rope_positions: None,
        }
    }

    #[cfg(feature = "vision")]
    pub(crate) fn with_rope_positions(mut self, positions: &'a [[usize; 3]]) -> Self {
        self.rope_positions = Some(positions);
        self
    }

    pub(crate) fn rope_positions(self) -> Option<&'a [[usize; 3]]> {
        self.rope_positions
    }

    #[cfg(gpu_metal)]
    pub(crate) fn metal_executor(self) -> Option<&'a crate::MetalExecutor> {
        self.metal
    }
}
