//! FAST Qwen4 HC. Preserve the canonical weight for decode and short tails.

use super::matmul_u8::{U8_MIN_ROWS, U8_UNROLL_BASE};
use super::observer::DispatchEncoder;
use super::*;
use crate::MemoryGuard;
use std::sync::Once;

const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const WIDTH: usize = STREAMS * HIDDEN;
const RANK: usize = 256;
const SLICE: usize = 16;
const THREADS: u64 = 128;
const KERNEL: &str = "flash_next_hc_up_mix";
const KERNEL_BF16: &str = "flash_next_hc_up_mix_bf16";

#[derive(Clone, Debug)]
pub(super) struct Pipelines {
    f32: ComputePipelineState,
    bf16: Option<ComputePipelineState>,
}

/// The three planes have the same output permutation and unchanged K order.
pub(crate) struct HcUpMix {
    pipelines: Pipelines,
    packed: Buffer,
    scales: Buffer,
    biases: Buffer,
}

fn supports_threadgroup(simd_width: u64, max_threads: u64) -> bool {
    simd_width == 32 && max_threads >= THREADS
}

impl Pipelines {
    fn new(executor: &MetalExecutor) -> Result<Self> {
        let mut source = format!(
            "{}{}\n{}",
            flags::nax_source_prelude(),
            executor.na_source,
            include_str!("hc_up_mix.metal")
        );
        let no_cast = crate::runtime_flags::qwen4_prefill_no_cast();
        if no_cast {
            source.push_str(include_str!("hc_up_mix_bf16.metal"));
        }
        let library = compile_library(&executor.device, &source, false, KERNEL)?;
        let build = |name| {
            let pso = pipeline(&library, &executor.device, name)?;
            if !supports_threadgroup(
                pso.thread_execution_width(),
                pso.max_total_threads_per_threadgroup(),
            ) {
                return Err(InferError::Metal(format!("unsupported {name} threadgroup")));
            }
            Ok(pso)
        };
        Ok(Self {
            f32: build(KERNEL)?,
            bf16: if no_cast {
                build(KERNEL_BF16).ok()
            } else {
                None
            },
        })
    }
}

/// `[stream, tile, column, K] -> [tile, stream, column, K]`. Copy whole
/// 16-column slices, including all groups belonging to each output.
fn interleave<T: Copy>(source: &[T], stride: usize) -> Result<Vec<T>> {
    if source.len() != WIDTH * stride {
        return Err(InferError::Shape("HC up plane size".into()));
    }
    let mut output = Vec::with_capacity(source.len());
    for d in (0..HIDDEN).step_by(SLICE) {
        for stream in 0..STREAMS {
            let start = (stream * HIDDEN + d) * stride;
            output.extend_from_slice(&source[start..start + SLICE * stride]);
        }
    }
    Ok(output)
}

impl HcUpMix {
    pub(crate) const MIN_ROWS: usize = U8_MIN_ROWS;
    const RESIDENT_BYTES: u64 = (WIDTH * (RANK + 4 * (RANK / 64))) as u64;
    // Both smaller metadata uploads finish before the packed permutation.
    const TRANSIENT_BYTES: u64 = (WIDTH * RANK) as u64;

    pub(crate) fn enabled() -> bool {
        crate::runtime_flags::qwen4_hc_up_mix()
            && !crate::runtime_flags::qwen4_ops().linear
            && !verify_strict_active()
    }

    pub(crate) fn requested(streams: usize, hidden: usize, rank: usize) -> bool {
        (streams, hidden, rank) == (STREAMS, HIDDEN, RANK) && Self::enabled()
    }

    /// Decide before SiLU writes its low-rank output into the shared scratch.
    pub(crate) fn can_mirror(&self) -> bool {
        self.pipelines.bf16.is_some() && crate::runtime_flags::qwen4_prefill_no_cast()
    }

    fn admit_permutation(
        scales: &[f32],
        biases: &[f32],
        guard: Option<&MemoryGuard>,
    ) -> Result<bool> {
        // The precise loader may contract q * scale + bias. An 8-bit code
        // times a normal bf16 scale is exact in f32 (at most 16 bits).
        // Leave headroom for bf16 rounding and a factor of 255. Keep the
        // original path for exceptional metadata outside that proof.
        if scales
            .iter()
            .chain(biases)
            .any(|&v| v != 0.0 && !(f32::MIN_POSITIVE..=f32::MAX / 512.0).contains(&v.abs()))
        {
            return Ok(false);
        }
        // The live footprint already includes copies admitted at earlier sites.
        let Some(guard) = guard else {
            return Ok(true);
        };
        if let Err(error) = guard.check_allocation(Self::RESIDENT_BYTES + Self::TRANSIENT_BYTES) {
            if crate::runtime_flags::qwen4_hc_up_mix_override() == Some(true) {
                return Err(InferError::MemoryGuard(error));
            }
            static WARNED: Once = Once::new();
            WARNED.call_once(|| {
                stderrln!(
                    "saragossa: MemoryGuard declined extra HC_UP_MIX weights. \
                     Using separate up and mix at affected sites"
                );
            });
            return Ok(false);
        }
        Ok(true)
    }

    /// Check the original FAST selector before allocating a second copy.
    /// For N=8192 the plan is independent of M above the small-row cutoff.
    pub(crate) fn prepare(
        executor: &MetalExecutor,
        source: &LinearWeight,
        original: &MetalLinearWeightBuffers,
        guard: Option<&MemoryGuard>,
    ) -> Result<Option<Self>> {
        let LinearWeight::AffineQuantized(source) = source else {
            return Ok(None);
        };
        if source.shape() != [WIDTH, RANK]
            || source.bits() != 8
            || source.group_size() != 64
            || !executor
                .fast_u8_linear_plan(original, U8_MIN_ROWS)
                .is_some_and(|p| p.pipeline == U8_UNROLL_BASE && p.split_k == 1)
        {
            return Ok(None);
        }
        // A prepared site lets prefill shrink the up scratch. Resolve the
        // pipeline now, while the unfused path is still available.
        let Ok(pipelines) = cached_pipeline(&executor.hc_up_mix, || Pipelines::new(executor))
        else {
            return Ok(None);
        };
        let (scales, biases) = {
            let scales = source.scales_f32();
            let biases = source.biases_f32();
            if !Self::admit_permutation(&scales, &biases, guard)? {
                return Ok(None);
            }
            let meta = |values: &[f32]| {
                executor.weight_buffer_from_f32_as_bf16(&interleave(values, RANK / 64)?)
            };
            (meta(&scales)?, meta(&biases)?)
        };
        let packed =
            executor.weight_buffer_from_u32(&interleave(source.packed_data(), RANK / 4)?)?;
        Ok(Some(Self {
            pipelines: pipelines.clone(),
            packed,
            scales,
            biases,
        }))
    }

    pub(crate) fn encode(
        &self,
        executor: &MetalExecutor,
        encoder: impl DispatchEncoder,
        low: &BufferRef,
        [normed, x]: [&BufferRef; 2],
        rows: usize,
        mirror: Option<&BufferRef>,
    ) -> Result<()> {
        if rows == 0
            || rows > u32::MAX as usize / WIDTH
            || low.length() < (rows * RANK * 4) as u64
            || normed.length() < (rows * WIDTH * 4) as u64
            || x.length() < (rows * HIDDEN * 4) as u64
            || mirror.is_some_and(|b| b.length() < (rows * HIDDEN * 2) as u64)
        {
            return Err(InferError::Dimension("HC up/mix row span".into()));
        }
        let mut input = LinearNaxInput::new(low, rows, RANK);
        // The paired SiLU kernel has already packed low when emitting a
        // branch mirror. Otherwise retain the original f32 scratch ABI.
        let (lhs, pso, name) = if mirror.is_some() {
            let pso = self.pipelines.bf16.as_ref().ok_or_else(|| {
                InferError::Metal("HC up/mix bf16 mirror pipeline unavailable".into())
            })?;
            (low, pso, KERNEL_BF16)
        } else {
            let lhs = input.bf16_input(executor, encoder)?;
            (&**lhs, &self.pipelines.f32, KERNEL)
        };
        encoder.bind_pipeline(pso)?;
        for (index, buffer) in [lhs, &self.packed, &self.scales, &self.biases, normed, x]
            .into_iter()
            .enumerate()
        {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        byte_helpers::set_u32_bytes(&encoder, 6, &[rows as u32], "HC up/mix rows")?;
        if let Some(mirror) = mirror {
            encoder.set_buffer(7, Some(mirror), 0);
        }
        encoder.observe(|| {
            profile_dispatch_shape(DispatchProfileShape::matmul(name, rows, RANK, WIDTH, 64, 8));
            trace_dispatch_path(name, rows, WIDTH, RANK);
        });
        encoder.choice(crate::chrome_trace::paths::Choice::Nax);
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new((HIDDEN / SLICE) as u64, rows.div_ceil(64) as u64, 1),
            MTLSize::new(THREADS, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }
}

#[cfg(test)]
fn check_up_mix_budget(forced: bool) -> Result<()> {
    let guard = |cap| {
        MemoryGuard::from_limits(
            true,
            crate::MemoryLimits {
                static_cap: Some(cap),
                host_memory: None,
                headroom_bytes: 0,
                metal_cap: None,
            },
            std::sync::Arc::new(|| Some(0)),
        )
    };
    // One 2 MiB packed plane, 128 KiB of bf16 metadata and 2 MiB of scratch.
    let peak = (4096 + 128) * 1024;
    let admit = |scale, bias, cap| HcUpMix::admit_permutation(&[scale], &[bias], Some(&guard(cap)));
    for (scale, bias) in [(f32::NAN, 0.0), (1.0, f32::INFINITY)] {
        assert!(!admit(scale, bias, peak - 1)?);
    }
    // Two sites share the cached setting and the one-time warning.
    for _ in 0..2 {
        assert!(crate::runtime_flags::qwen4_hc_up_mix());
        let refused = admit(1.0, 0.0, peak - 1);
        if forced {
            assert!(matches!(refused, Err(InferError::MemoryGuard(_))));
        } else {
            assert!(!refused?);
        }
        assert!(admit(1.0, 0.0, peak)?);
    }
    Ok(())
}

#[test]
fn hc_up_mix_budget_cpu() -> std::result::Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "SARAGOSSA_TEST_HC_UP_MIX_BUDGET";
    const FLAG: &str = "SARAGOSSA_QWEN4_HC_UP_MIX";
    if let Some(mode) = crate::runtime_flags::env_var(CHILD) {
        check_up_mix_budget(mode == "forced")?;
        return Ok(());
    }

    // Isolate the flag cache and capture stderr for each load policy.
    for (mode, value, invalid, declines) in [
        ("default", None, 0, 1),
        ("empty", Some(""), 1, 1),
        ("invalid", Some("yes"), 1, 1),
        ("forced", Some("1"), 0, 0),
    ] {
        let mut child = std::process::Command::new(std::env::current_exe()?);
        child
            .args(["--exact", "metal_backend::hc_up_mix::hc_up_mix_budget_cpu"])
            .env(CHILD, mode)
            .env("SARAGOSSA_QWEN4_PREFILL_FAST", "1")
            .env_remove("RETI_QWEN4_HC_UP_MIX")
            .env_remove(FLAG);
        if let Some(value) = value {
            child.env(FLAG, value);
        }
        let output = child.output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{mode}: {stdout}\n{stderr}"
        );
        assert_eq!(
            stderr.matches("invalid HC_UP_MIX").count(),
            invalid,
            "{mode}: {stderr}"
        );
        assert_eq!(
            stderr.matches("MemoryGuard declined").count(),
            declines,
            "{mode}: {stderr}"
        );
    }
    Ok(())
}

#[test]
fn hc_up_mix_threadgroup_cpu() {
    assert!(supports_threadgroup(32, 128));
    assert!(supports_threadgroup(32, 256));
    assert!(!supports_threadgroup(32, 127));
    assert!(!supports_threadgroup(16, 128));
    assert!(!supports_threadgroup(64, 128));
}

#[test]
fn hc_up_mix_layout_cpu() -> Result<()> {
    for stride in [RANK / 4, RANK / 64] {
        let input: Vec<_> = (0..WIDTH * stride).collect();
        let packed = interleave(&input, stride)?;
        assert_eq!(packed.len(), input.len());
        for (row, group) in packed.chunks_exact(stride).enumerate() {
            let stream = (row / 16) % 4;
            let col = (row / 64) * 16 + row % 16;
            let first = (stream * HIDDEN + col) * stride;
            assert_eq!(group, &input[first..first + stride]);
        }
        assert!(interleave(&input[1..], stride).is_err());
    }
    Ok(())
}

#[test]
fn hc_up_mix_scope_cpu() {
    use crate::runtime_flags::{
        with_qwen4_hc_up_mix, with_qwen4_ops, with_qwen4_prefill_fast, Qwen4Ops,
    };
    let allowed = || HcUpMix::requested(4, 2048, 256);
    with_qwen4_ops(Qwen4Ops::default(), || {
        with_qwen4_hc_up_mix(true, || {
            with_qwen4_prefill_fast(false, || assert!(!allowed()));
            with_qwen4_prefill_fast(true, || {
                assert!(allowed());
                assert!(!HcUpMix::requested(4, 2560, 320));
                assert!(!HcUpMix::requested(2, 2048, 256));
                with_qwen4_hc_up_mix(false, || assert!(!allowed()));
                with_verify_strict_override(true, || {
                    let _verify = install_verify_greedy_scope(true);
                    assert!(!allowed());
                });
                with_qwen4_ops(
                    Qwen4Ops {
                        linear: true,
                        scan: false,
                    },
                    || assert!(!allowed()),
                );
            });
        });
    });
}
