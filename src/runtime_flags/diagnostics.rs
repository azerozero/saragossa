//! Read-only snapshots of the same settings consumed by the engine.

/// Effective settings for diagnostics; capturing them performs no GPU work.
#[derive(Clone, Copy, Debug)]
pub struct DiagnosticSettings {
    /// Metal settings, absent when the backend is not compiled in.
    pub metal: Option<MetalSettings>,
    /// Whether the decoder prefix cache is enabled.
    pub prefix_cache: bool,
    /// Maximum number of decoder prefix cache entries.
    pub prefix_cache_capacity: usize,
}

/// Engine switches, subject to device and model eligibility at runtime.
#[derive(Clone, Copy, Debug)]
pub struct MetalSettings {
    /// Native-acceleration matrix multiplication switch.
    pub qmm_na: bool,
    /// Full resident decode switch.
    pub resident_full: bool,
    /// Linear-attention resident decode switch.
    pub resident_linear: bool,
    /// Resident prefill switch.
    pub resident_prefill: bool,
    /// GPU sampling switch.
    pub gpu_sampler: bool,
    /// Dense two-stream batching switch.
    pub lightbatch_qmm2: bool,
    /// MoE two-stream batching switch.
    pub lightbatch_moe2: bool,
}

impl MetalSettings {
    /// Read the Metal switches independently of prefix cache configuration.
    pub fn current() -> Option<Self> {
        #[cfg(gpu_metal)]
        {
            Some(Self {
                qmm_na: super::metal_flags::qmm_na_enabled(),
                resident_full: super::decode_resident_full_enabled(),
                resident_linear: super::decode_resident_full_linear_enabled(),
                resident_prefill: super::prefill_resident_enabled(),
                gpu_sampler: super::gpu_sampler_enabled(),
                lightbatch_qmm2: super::lightbatch_qmm2_enabled(),
                lightbatch_moe2: super::lightbatch_moe2_enabled(),
            })
        }
        #[cfg(not(gpu_metal))]
        {
            None
        }
    }
}

/// Reads the runtime accessors, including their defaults and effective overrides.
///
/// # Errors
/// Returns a configuration error for an invalid prefix cache limit.
pub fn diagnostic_settings() -> crate::Result<DiagnosticSettings> {
    super::validate_prefix_cache_limits()?;
    Ok(DiagnosticSettings {
        metal: MetalSettings::current(),
        prefix_cache: super::prefix_cache_enabled(),
        prefix_cache_capacity: super::prefix_cache_capacity()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostics_use_runtime_accessors_without_loading_a_backend() -> crate::Result<()> {
        let settings = diagnostic_settings()?;
        assert_eq!(settings.prefix_cache, super::super::prefix_cache_enabled());
        assert_eq!(
            settings.prefix_cache_capacity,
            super::super::prefix_cache_capacity()?
        );
        #[cfg(gpu_metal)]
        {
            let metal = settings.metal.expect("invariant: Metal build settings");
            assert_eq!(metal.qmm_na, super::super::metal_flags::qmm_na_enabled());
            assert_eq!(
                metal.resident_full,
                super::super::decode_resident_full_enabled()
            );
            assert_eq!(
                metal.resident_linear,
                super::super::decode_resident_full_linear_enabled()
            );
            assert_eq!(
                metal.resident_prefill,
                super::super::prefill_resident_enabled()
            );
            assert_eq!(metal.gpu_sampler, super::super::gpu_sampler_enabled());
            assert_eq!(
                metal.lightbatch_qmm2,
                super::super::lightbatch_qmm2_enabled()
            );
            assert_eq!(
                metal.lightbatch_moe2,
                super::super::lightbatch_moe2_enabled()
            );
        }
        #[cfg(not(gpu_metal))]
        assert!(settings.metal.is_none());
        Ok(())
    }
}
