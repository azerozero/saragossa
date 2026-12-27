//! Olala kernel selection shared by session creation and profile diagnostics.

use super::TiledPrecision;
#[cfg(any(test, gpu_metal))]
use crate::Result;

/// Fast-kernel levers, each with its exact oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(any(gpu_metal, test), derive(serde::Serialize))]
pub(crate) struct OlalaFast {
    /// Store lossless bf16 weights or the checkpoint's affine buffers.
    pub(crate) weights: bool,
    /// Prefill projection activations use one bf16 plane or a split pair.
    pub(crate) linear: Option<TiledPrecision>,
    /// Online softmax changes the dot and normalization order. Split-K
    /// decode also reduces partial sums across SIMD lanes.
    pub(crate) attention: bool,
    /// Reuse K/V across rows of a query tile. Single rows still follow `attention`.
    pub(crate) attention_tiled: Option<TiledPrecision>,
    /// Tiled rank-4 Mamba prefill with SIMD output dots.
    pub(crate) scan: bool,
    /// Only inherited Xp levers may fall back. Keep origin out of v4 manifests.
    #[cfg_attr(any(gpu_metal, test), serde(skip))]
    pub(crate) default_scan: bool,
    #[cfg_attr(any(gpu_metal, test), serde(skip))]
    pub(crate) default_attention_tiled: bool,
    /// Both fusions share an origin. Only a positive list can request either.
    #[cfg_attr(any(gpu_metal, test), serde(skip))]
    pub(crate) default_decode: bool,
    /// Multi-row MoE tree sums and grouped experts, plus MIMO output.
    /// The `reductions` list entry also enables all three single-row levers.
    pub(crate) reductions: bool,
    /// Single-row geodesic norms and projection.
    pub(crate) geodesic: bool,
    /// Single-row sigmoid gate logits.
    pub(crate) router: bool,
    /// Single-row routed expert products and weighted output.
    pub(crate) experts: bool,
    /// Fixed-order single-token expert reduction. Inactive fusions stay
    /// absent from the registered v4 manifests.
    #[cfg_attr(
        any(gpu_metal, test),
        serde(skip_serializing_if = "std::ops::Not::not")
    )]
    pub(crate) moe_decode: bool,
    /// Single-token rank-4 mixer with sequential Xp dots and cache stores.
    #[cfg_attr(
        any(gpu_metal, test),
        serde(skip_serializing_if = "std::ops::Not::not")
    )]
    pub(crate) mamba_decode: bool,
    /// Multi-row bf16 routed experts on NAX.
    pub(crate) grouped_experts: Option<TiledPrecision>,
    /// Reorganizations bit-identical to the exact kernels: router logits
    /// spread over several threadgroups (sequential sum) and
    /// top-k by `simd_max`, single-row expert output with one thread per
    /// `(t, j, c)`, grouped prefill except for bf16 chunks averaging
    /// fewer than eight routed slots per expert,
    /// Mamba preparation in two dispatches, operands of the sequential sums
    /// of the geodesics and of the attention softmax first copied to
    /// threadgroup memory, Mamba `s·q_r` and geodesics read as float4, attention
    /// maximum and `exp` in parallel.
    pub(crate) reorg: bool,
}

impl OlalaFast {
    /// Serving defaults may fall back independently if a kernel fails.
    pub(crate) const DEFAULT: Self = Self {
        default_decode: true,
        default_scan: true,
        default_attention_tiled: true,
        ..Self::XP
    };
    /// Strict bf16 serving arm. A missing kernel must fail the run.
    pub(crate) const XP: Self = Self {
        linear: Some(TiledPrecision::Precise),
        attention: true,
        geodesic: true,
        router: true,
        experts: true,
        moe_decode: true,
        mamba_decode: true,
        scan: true,
        grouped_experts: Some(TiledPrecision::Precise),
        attention_tiled: Some(TiledPrecision::Precise),
        ..Self::BASELINE
    };
    /// Registered v4 E arm and the default for packed affine checkpoints.
    pub(crate) const BASELINE: Self = Self {
        weights: true,
        reorg: true,
        ..Self::EXACT
    };
    /// Exact kernels, oracle.
    pub(crate) const EXACT: Self = Self {
        weights: false,
        linear: None,
        attention: false,
        attention_tiled: None,
        scan: false,
        default_decode: false,
        default_scan: false,
        default_attention_tiled: false,
        reductions: false,
        geodesic: false,
        router: false,
        experts: false,
        moe_decode: false,
        mamba_decode: false,
        grouped_experts: None,
        reorg: false,
    };

    /// `SARAGOSSA_OLALA_EXACT=1` overrides the forced list and all opt-ins.
    /// Packed experts cannot use Xp's single-row SIMD products. Preserve
    /// their exact-order path unless the caller supplies an explicit list.
    #[cfg(gpu_metal)]
    pub(crate) fn from_flags(quantized: bool) -> Self {
        use crate::runtime_flags as flags;
        let switches = flags::olala_fast_switches();
        Self::for_checkpoint(
            quantized,
            flags::olala_exact_kernels(),
            flags::olala_fast_levers(),
            Self {
                linear: flags::olala_fast_linear(),
                attention: switches.attention,
                attention_tiled: flags::olala_fast_attention_tiled(),
                scan: switches.scan,
                geodesic: switches.geodesic,
                router: switches.router,
                experts: switches.experts,
                grouped_experts: flags::olala_fast_grouped_experts(),
                ..Self::EXACT
            },
            warn_unknown_lever,
        )
    }

    pub(super) fn for_checkpoint(
        quantized: bool,
        exact: bool,
        levers: Option<&str>,
        opt: Self,
        on_unknown: impl Fn(&str),
    ) -> Self {
        let default = if quantized {
            Self::BASELINE
        } else {
            Self::DEFAULT
        };
        let mut fast = default.resolve_with(exact, levers, opt, on_unknown);
        // Split NAX is bf16-only. Packed projections use the original fast
        // selector, which can dispatch tiled u8 or decline the projection.
        if quantized && fast.linear == Some(TiledPrecision::Precise) {
            fast.linear = Some(TiledPrecision::Fast);
        }
        fast
    }

    #[cfg(test)]
    pub(crate) fn resolve(self, exact: bool, levers: Option<&str>, opt: Self) -> Self {
        self.resolve_with(exact, levers, opt, warn_unknown_lever)
    }

    fn resolve_with(
        self,
        exact: bool,
        levers: Option<&str>,
        opt: Self,
        on_unknown: impl Fn(&str),
    ) -> Self {
        if exact {
            return Self::EXACT;
        }
        let base = if let Some(list) = levers {
            let mut base = Self::EXACT;
            let mut disable_moe = false;
            let mut disable_mamba = false;
            for name in list.split(',').map(str::trim) {
                match name {
                    "" => {}
                    "weights" => base.weights = true,
                    "reorg" => base.reorg = true,
                    "linear" => base.linear = Some(TiledPrecision::DEFAULT),
                    "attention" => base.attention = true,
                    "attention_tiled" => base.attention_tiled = Some(TiledPrecision::DEFAULT),
                    "scan" => base.scan = true,
                    "reductions" => {
                        base.reductions = true;
                        base.geodesic = true;
                        base.router = true;
                        base.experts = true;
                    }
                    "geodesic" => base.geodesic = true,
                    "router" => base.router = true,
                    "experts" => base.experts = true,
                    "moe_decode" => base.moe_decode = true,
                    "mamba_decode" => base.mamba_decode = true,
                    "-moe_decode" => disable_moe = true,
                    "-mamba_decode" => disable_mamba = true,
                    "grouped_experts" => base.grouped_experts = Some(TiledPrecision::DEFAULT),
                    _ => on_unknown(name),
                }
            }
            // Only opt-outs inherit the checkpoint defaults and their fallback
            // policy. Any positive lever still starts a full replacement.
            if (disable_moe || disable_mamba) && base == Self::EXACT {
                base = self;
            }
            base.moe_decode &= !disable_moe;
            base.mamba_decode &= !disable_mamba;
            base
        } else {
            self
        };
        Self {
            linear: opt.linear.or(base.linear),
            attention: opt.attention || base.attention,
            attention_tiled: opt.attention_tiled.or(base.attention_tiled),
            scan: opt.scan || base.scan,
            default_scan: base.default_scan && !opt.scan,
            default_attention_tiled: base.default_attention_tiled && opt.attention_tiled.is_none(),
            geodesic: opt.geodesic || base.geodesic,
            router: opt.router || base.router,
            experts: opt.experts || base.experts,
            grouped_experts: opt.grouped_experts.or(base.grouped_experts),
            ..base
        }
    }

    #[cfg(any(test, gpu_metal))]
    pub(crate) fn optional_kernel<T>(
        self,
        lever: KernelLever,
        result: Result<T>,
    ) -> Result<Option<T>> {
        use std::sync::Once;

        static SCAN: Once = Once::new();
        static ATTENTION: Once = Once::new();
        static MOE: Once = Once::new();
        static MAMBA: Once = Once::new();
        let (inherited, name, replacement, warned) = match lever {
            KernelLever::Scan => (self.default_scan, "scan", "E scan", &SCAN),
            KernelLever::Attention => (
                self.default_attention_tiled,
                "attention_tiled",
                "online attention",
                &ATTENTION,
            ),
            KernelLever::MoeDecode => (self.default_decode, "moe_decode", "staged MoE", &MOE),
            KernelLever::MambaDecode => {
                (self.default_decode, "mamba_decode", "staged Mamba", &MAMBA)
            }
        };
        match result {
            Ok(kernel) => Ok(Some(kernel)),
            Err(error) if inherited => {
                warned.call_once(|| {
                    stderrln!("saragossa: Olala {name} unavailable ({error}), using {replacement}");
                });
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

#[cfg(any(test, gpu_metal))]
fn warn_unknown_lever(name: &str) {
    if name.starts_with('-') {
        stderrln!(
            "saragossa: ignoring SARAGOSSA_OLALA_FAST entry {name:?}, \
             only moe_decode and mamba_decode accept a '-' prefix"
        );
    } else {
        stderrln!("saragossa: ignoring unknown SARAGOSSA_OLALA_FAST lever {name:?}");
    }
}

#[cfg(any(test, gpu_metal))]
#[derive(Clone, Copy)]
pub(crate) enum KernelLever {
    Scan,
    Attention,
    MoeDecode,
    MambaDecode,
}

#[test]
fn olala_decode_fallback_only_for_inherited_levers() -> Result<()> {
    use crate::InferError;
    use KernelLever::{Attention, MambaDecode, MoeDecode, Scan};
    use OlalaFast as Fast;

    let failed = || Err::<(), _>(InferError::Metal("unavailable".into()));
    for (lever, request, opt_out) in [
        (MoeDecode, "moe_decode", "-mamba_decode"),
        (MambaDecode, "mamba_decode", "-moe_decode"),
    ] {
        for list in [None, Some(opt_out)] {
            let fast = Fast::DEFAULT.resolve(false, list, Fast::EXACT);
            assert_eq!(fast.optional_kernel(lever, Ok(42))?, Some(42));
            assert_eq!(fast.optional_kernel(lever, failed())?, None);
        }
        for fast in [
            Fast::XP,
            Fast::DEFAULT.resolve(false, Some(request), Fast::EXACT),
            Fast::DEFAULT.resolve(false, Some("moe_decode,mamba_decode"), Fast::EXACT),
        ] {
            assert!(matches!(
                fast.optional_kernel(lever, failed()),
                Err(InferError::Metal(message)) if message == "unavailable"
            ));
        }
    }
    // Explicit prefill switches leave the default decode policy intact.
    let switches = Fast {
        scan: true,
        attention_tiled: Some(TiledPrecision::Precise),
        ..Fast::EXACT
    };
    let fast = Fast::DEFAULT.resolve(false, None, switches);
    for lever in [Scan, Attention] {
        assert!(fast.optional_kernel(lever, failed()).is_err());
    }
    for lever in [MoeDecode, MambaDecode] {
        assert_eq!(fast.optional_kernel(lever, failed())?, None);
    }
    Ok(())
}

#[test]
fn olala_decode_opt_out_wins_without_restoring_defaults() {
    for list in ["moe_decode,-moe_decode", "-moe_decode,moe_decode"] {
        // The positive entry replaces all defaults before the opt-out applies.
        assert_eq!(
            OlalaFast::DEFAULT.resolve(false, Some(list), OlalaFast::EXACT),
            OlalaFast::EXACT
        );
    }
}

#[test]
fn olala_decode_warnings_identify_bad_entries_and_warn_once_per_fusion() -> std::io::Result<()> {
    const CHILD: &str = "SARAGOSSA_TEST_OLALA_DECODE_WARNINGS";
    if std::env::var_os(CHILD).is_some() {
        let fast = OlalaFast::DEFAULT;
        OlalaFast::for_checkpoint(
            false,
            false,
            Some("typo,-moe_decod,-scan"),
            OlalaFast::EXACT,
            warn_unknown_lever,
        );
        for _ in 0..2 {
            for lever in [KernelLever::MoeDecode, KernelLever::MambaDecode] {
                let failed = Err::<(), _>(crate::InferError::Metal("unavailable".into()));
                assert!(matches!(fast.optional_kernel(lever, failed), Ok(None)));
            }
        }
        return Ok(());
    }

    // Isolate the per-process warnings from the other fallback tests.
    let output = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", "runtime_flags::olala::olala_decode_warnings_identify_bad_entries_and_warn_once_per_fusion"])
        .env(CHILD, "1")
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("unknown SARAGOSSA_OLALA_FAST lever \"typo\""),
        "{stderr}"
    );
    for bad in ["-moe_decod", "-scan"] {
        assert!(
            stderr.lines().any(|line| line.contains(bad)
                && line.contains("only moe_decode and mamba_decode accept a '-' prefix")),
            "{stderr}"
        );
    }
    for name in ["moe_decode", "mamba_decode"] {
        assert_eq!(
            stderr.matches(&format!("Olala {name} unavailable")).count(),
            1,
            "{stderr}"
        );
    }
    Ok(())
}
