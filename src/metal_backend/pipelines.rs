//! Construction of the Metal pipelines.

use super::*;
use metal::{
    CompileOptions, ComputePipelineState, Device, FunctionConstantValues, Library, MTLDataType,
    NSUInteger,
};
use std::borrow::Cow;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

pub(super) type LazyPipeline<T = ComputePipelineState> = OnceLock<std::result::Result<T, String>>;

pub(super) fn cached_pipeline<T>(
    slot: &LazyPipeline<T>,
    build: impl FnOnce() -> Result<T>,
) -> Result<&T> {
    #[cfg(test)]
    let _lookup = crate::chrome_trace::warm::Phase::new("pipeline", "lazy lookup");
    slot.get_or_init(|| {
        #[cfg(test)]
        let _build = crate::chrome_trace::warm::Phase::new("pipeline build", "cache miss");
        build().map_err(|error| match error {
            InferError::Metal(message) => message,
            other => other.to_string(),
        })
    })
    .as_ref()
    .map_err(|error| InferError::Metal(error.clone()))
}

/// Metal permits a nil label on pipelines built directly from a function.
/// Give dispatch captures an explicit, stable kernel name at creation.
pub(crate) fn named_pipeline(
    device: &Device,
    function: &metal::FunctionRef,
    name: &str,
) -> std::result::Result<ComputePipelineState, String> {
    if !crate::runtime_flags::trace_gpu_dispatch() {
        return device.new_compute_pipeline_state_with_function(function);
    }
    let descriptor = metal::ComputePipelineDescriptor::new();
    descriptor.set_compute_function(Some(function));
    descriptor.set_label(name);
    device.new_compute_pipeline_state(&descriptor)
}

/// Options shared by runtime compilations and Metal kernel probes.
/// `allow_fast_math = false` preserves the kernels that need precise mode;
/// otherwise `SARAGOSSA_RUST_METAL_FAST_MATH` decides (default `1`). Explicit
/// `fast::` calls in the sources stay unchanged, even with the flag at `0`.
pub fn compile_options(allow_fast_math: bool) -> CompileOptions {
    let options = CompileOptions::new();
    options.set_fast_math_enabled(allow_fast_math && flags::metal_fast_math_enabled());
    options
}

/// Resolve related entry points in declaration order. The closure captures
/// one device, effective source and math policy. No library or failure can
/// escape to another group, session or runtime override.
pub(crate) fn compile_batches<T, const N: usize>(
    names: [&str; N],
    legacy: &[usize],
    grouped: bool,
    mut load: impl FnMut(&[&str]) -> Result<Vec<T>>,
) -> Result<[T; N]> {
    let mut remaining = names.as_slice();
    let mut pipelines = Vec::with_capacity(N);
    for &count in if grouped { &[N][..] } else { legacy } {
        let Some((batch, rest)) = remaining.split_at_checked(count) else {
            return Err(InferError::Metal("invalid pipeline batch".into()));
        };
        let loaded = load(batch)?;
        if loaded.len() != count {
            return Err(InferError::Metal(format!(
                "incomplete pipelines for {batch:?}"
            )));
        }
        pipelines.extend(loaded);
        remaining = rest;
    }
    pipelines
        .try_into()
        .map_err(|_| InferError::Metal("incomplete pipeline group".into()))
}

#[test]
fn pipeline_batches_preserve_order_counts_and_errors() -> Result<()> {
    fn batches<const N: usize>(legacy: &[usize], grouped: bool) -> Result<Vec<usize>> {
        let mut calls = Vec::new();
        let mut next = 0;
        let result = compile_batches(["entry"; N], legacy, grouped, |batch| {
            calls.push(batch.len());
            Ok(batch
                .iter()
                .map(|_| {
                    next += 1;
                    next
                })
                .collect())
        })?;
        assert_eq!(result, std::array::from_fn(|i| i + 1));
        Ok(calls)
    }
    for grouped in [false, true] {
        let mut arena = batches::<12>(&[1; 12], grouped)?;
        arena.extend(batches::<2>(&[1; 2], grouped)?);
        arena.extend(batches::<9>(&[1, 1, 1, 1, 1, 4], grouped)?);
        assert_eq!(arena.len(), if grouped { 3 } else { 20 });
        assert_eq!(arena.iter().sum::<usize>(), 23);
        let packed = batches::<8>(&[4, 4], grouped)?;
        assert_eq!(packed.len(), if grouped { 1 } else { 2 });
        assert_eq!(packed.iter().sum::<usize>(), 8);
    }
    let missing = compile_batches(["x"], &[1], true, |_| Ok(Vec::<()>::new()));
    assert!(missing.is_err());
    let mut calls = 0;
    let failed = compile_batches::<(), 2>(["x", "y"], &[1, 1], false, |_| {
        calls += 1;
        Err(InferError::Metal("compile failed".into()))
    });
    assert!(failed.is_err());
    assert_eq!(calls, 1);
    Ok(())
}

/// Compiles a standalone MSL source (micro kernels, denoising, TTS codec)
/// with the shared options of [`compile_options`].
///
/// # Errors
///
/// Returns an error if the Metal compiler rejects the source.
pub(crate) fn compile_library(
    device: &Device,
    source: &str,
    allow_fast_math: bool,
    label: &str,
) -> Result<Library> {
    device
        .new_library_with_source(source, &compile_options(allow_fast_math))
        .map_err(|message| InferError::Metal(format!("compilation {label}: {message}")))
}

/// Compute pipeline of function `name` in `library`.
///
/// # Errors
///
/// Returns an error if the function is missing or the pipeline is refused.
pub(crate) fn pipeline(
    library: &metal::Library,
    device: &Device,
    name: &str,
) -> Result<ComputePipelineState> {
    let function = library
        .get_function(name, None)
        .map_err(|message| InferError::Metal(format!("kernel {name}: {message}")))?;
    named_pipeline(device, &function, name)
        .map_err(|message| InferError::Metal(format!("pipeline {name}: {message}")))
}

#[derive(Debug)]
pub(super) struct KernelSources {
    pub(super) matmul: Cow<'static, str>,
    pub(super) na_gemm: Cow<'static, str>,
    pub(super) steel_attention: Cow<'static, str>,
    pub(super) steel_attention_nax: Cow<'static, str>,
}

impl KernelSources {
    fn load() -> Result<Self> {
        Self::from_runtime_path(
            crate::runtime_flags::env_var_os("SARAGOSSA_RUST_KERNELS_PATH").map(PathBuf::from),
        )
    }

    pub(super) fn from_runtime_path(path: Option<PathBuf>) -> Result<Self> {
        let Some(root) = path else {
            return Ok(Self {
                matmul: Cow::Borrowed(MATMUL_KERNELS),
                na_gemm: Cow::Borrowed(NA_GEMM_SRC),
                steel_attention: Cow::Borrowed(STEEL_ATTENTION_KERNELS),
                steel_attention_nax: Cow::Borrowed(STEEL_ATTENTION_NAX_KERNELS),
            });
        };
        Ok(Self {
            matmul: Cow::Owned(read_runtime_kernel(&root, &["kernels.metal"])?),
            na_gemm: Cow::Owned(read_runtime_kernel(&root, &["na_gemm", "na_gemm.metal"])?),
            steel_attention: Cow::Owned(read_runtime_kernel(
                &root,
                &["steel_attention", "steel_attention.metal"],
            )?),
            steel_attention_nax: steel_attention_nax_at(&root),
        })
    }
}

/// NAX source under `root`, optional: a directory prepared before the NAX
/// stays valid (falls back to the embedded source).
fn steel_attention_nax_at(root: &Path) -> Cow<'static, str> {
    match read_runtime_kernel(root, &["steel_attention_nax", "steel_attention_nax.metal"]) {
        Ok(source) => Cow::Owned(source),
        Err(_) => Cow::Borrowed(STEEL_ATTENTION_NAX_KERNELS),
    }
}

/// NAX source compiled by the prefill: the `SARAGOSSA_RUST_KERNELS_PATH` override
/// if it provides one, the embedded source otherwise.
pub(super) fn steel_attention_nax_source() -> Cow<'static, str> {
    match crate::runtime_flags::env_var_os("SARAGOSSA_RUST_KERNELS_PATH") {
        Some(root) => steel_attention_nax_at(Path::new(&root)),
        None => Cow::Borrowed(STEEL_ATTENTION_NAX_KERNELS),
    }
}

fn read_runtime_kernel(root: &Path, names: &[&str]) -> Result<String> {
    for name in names {
        let path = root.join(name);
        if path.is_file() {
            let bytes = std::fs::read(&path).map_err(|source| InferError::Io {
                path: path.clone(),
                source,
            })?;
            stderrln!(
                "source runtime : {} (md5 {:x})",
                path.display(),
                md5::compute(&bytes)
            );
            return String::from_utf8(bytes).map_err(|source| {
                InferError::Config(format!(
                    "source runtime {} non UTF-8: {source}",
                    path.display()
                ))
            });
        }
    }
    Err(InferError::Config(format!(
        "SARAGOSSA_RUST_KERNELS_PATH={} contains none of: {}",
        root.display(),
        names.join(", ")
    )))
}

/// The cooperative tensor lane layout requires Apple family 10. Metal 4
/// alone also admits older GPUs that emulate the matrix operations.
#[expect(unsafe_code, reason = "metal-rs 0.33 lacks MTLGPUFamilyApple10")]
pub(crate) fn supports_native_nax(device: &Device) -> bool {
    use metal::objc::runtime::{Sel, BOOL, YES};
    use metal::objc::Message;

    if !device.supports_family(metal::MTLGPUFamily::Metal4) {
        return false;
    }
    // SAFETY: The borrowed MTLDevice lives through this synchronous call.
    // supportsFamily: takes an NSInteger (Apple10 = 1010) and returns BOOL.
    unsafe { device.send_message::<_, BOOL>(Sel::register("supportsFamily:"), (1010_isize,)) }
        .is_ok_and(|supported| supported == YES)
}

/// Compiles the SEPARATE NA library (MPP `#include`), once for all
/// its pipelines. `None` if MetalPerformancePrimitives is absent (macOS < 26)
/// or if the source does not compile → f32 fallback, reported once on stderr:
/// otherwise one faulty kernel would silently disable all NA GEMMs.
fn compile_na_library(device: &Device, source: &str, flash_next: bool) -> Option<Library> {
    if flash_next && crate::runtime_flags::qwen4_prefill_moe_seg() {
        // NOTE: Keep the runtime NA override and prelude. If the optional
        // extension fails, retry the unmodified library for grouped MoE.
        let extended = moe_seg::source(source);
        match compile_library(device, &extended, true, "NA with Qwen4 MoE segments") {
            Ok(library) => return Some(library),
            Err(error) => stderrln!("saragossa: {error}, retrying without segments"),
        }
    }
    device
        .new_library_with_source(source, &compile_options(true))
        .map_err(|error| warn_na_once(&format!("NA library not compiled: {error}")))
        .ok()
}

/// Pipeline `name` of the NA library, `None` (reported once) if missing.
pub(super) fn na_pipeline(
    device: &Device,
    library: Option<&Library>,
    name: &str,
) -> Option<ComputePipelineState> {
    let library = library?;
    library
        .get_function(name, None)
        .and_then(|function| named_pipeline(device, &function, name))
        .map_err(|error| warn_na_once(&format!("NA pipeline {name} unavailable: {error}")))
        .ok()
}

fn warn_na_once(message: &str) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        stderrln!("saragossa: {message}; affected NA GEMMs disabled (f32 fallback)");
    });
}

/// Keep the profile's existing kernels available even if the optional library fails.
fn optional_shared_u8<T>(
    profile: crate::KernelProfile,
    flash_next: bool,
    fused_gate_up: bool,
    compile: impl FnOnce() -> Result<T>,
) -> Option<T> {
    if !flags::moe_shared_u8_enabled(flash_next) {
        return None;
    }
    if !fused_gate_up {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            stderrln!(
                "saragossa: shared u8 fusion disabled because \
                 SARAGOSSA_RUST_FUSED_SHARED_GATE_UP=0"
            );
        });
        return None;
    }
    if !profile.separate_shared_u8_qmv() {
        if flags::moe_shared_u8_override() == Some(true) {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                stderrln!(
                    "saragossa: SARAGOSSA_RUST_MOE_SHARED_U8 ignored because the kernel profile \
                     overrides the separate u8 shared projections"
                );
            });
        }
        return None;
    }
    compile()
        .inspect_err(|error| {
            stderrln!("saragossa: {error}. Falling back to separate u8 shared projections");
        })
        .ok()
}

#[cfg(gpu_metal)]
fn compile_steel_attention(device: &Device, source: &str) -> Option<ComputePipelineState> {
    if matches!(
        crate::runtime_flags::env_var("SARAGOSSA_STT_STEEL_ATTN").as_deref(),
        Some("0" | "false" | "off" | "no")
    ) {
        return None;
    }
    let options = compile_options(true);
    let library = device.new_library_with_source(source, &options).ok()?;
    let constants = FunctionConstantValues::new();
    set_metal_bool_constant(&constants, 200, false);
    set_metal_bool_constant(&constants, 201, false);
    set_metal_bool_constant(&constants, 300, false);
    set_metal_bool_constant(&constants, 301, false);
    set_metal_bool_constant(&constants, 302, false);
    let function = library
        .get_function(STEEL_ATTN_F32_BQ32_BK32_BD64, Some(constants))
        .ok()?;
    named_pipeline(device, &function, STEEL_ATTN_F32_BQ32_BK32_BD64).ok()
}

/// Causal Steel pipelines taken from a single compilation of the library:
/// the d256 of the Qwen prefill and the d128 with sinks of the flint prefill (f32 K/V,
/// then bf16 K/V). `None` for a pipeline that does not compile (traced under
/// `SARAGOSSA_RUST_TRACE_PREFILL`).
#[cfg(gpu_metal)]
fn compile_steel_causal_attentions(device: &Device, source: &str) -> SteelCausalAttentions {
    let options = compile_options(true);
    let library = match device.new_library_with_source(source, &options) {
        Ok(library) => library,
        Err(message) => {
            trace_steel_compile_error("steel causal", "compile", &message);
            return (None, None, None);
        }
    };
    let d256 = steel_causal_function(
        device,
        &library,
        STEEL_CAUSAL_ATTN_D256_F32_BQ32_BK64_BD64X4,
        false,
    );
    let sink_d128 = steel_causal_function(device, &library, STEEL_SINK_ATTN_D128_F32, true);
    let sink_d128_kv_bf16 =
        steel_causal_function(device, &library, STEEL_SINK_ATTN_D128_KV_BF16, true);
    (d256, sink_d128, sink_d128_kv_bf16)
}

/// Qwen d256, d128 with sinks on f32 K/V, then on bf16 K/V.
type SteelCausalAttentions = (
    Option<ComputePipelineState>,
    Option<ComputePipelineState>,
    Option<ComputePipelineState>,
);

#[cfg(gpu_metal)]
pub(super) fn steel_causal_function(
    device: &Device,
    library: &metal::Library,
    name: &str,
    sinks: bool,
) -> Option<ComputePipelineState> {
    let constants = FunctionConstantValues::new();
    set_metal_bool_constant(&constants, 200, false);
    set_metal_bool_constant(&constants, 201, false);
    set_metal_bool_constant(&constants, 300, false);
    set_metal_bool_constant(&constants, 301, true);
    set_metal_bool_constant(&constants, 302, sinks);
    let function = match library.get_function(name, Some(constants)) {
        Ok(function) => function,
        Err(message) => {
            trace_steel_compile_error(name, "function", &message);
            return None;
        }
    };
    match named_pipeline(device, &function, name) {
        Ok(pipeline) => Some(pipeline),
        Err(message) => {
            trace_steel_compile_error(name, "pipeline", &message);
            None
        }
    }
}

/// Compiles the causal NAX d128/d256 attention without sinks (constant 302=false). `None`
/// if MetalPerformancePrimitives is missing (macOS < 26) or without an accelerator.
#[cfg(gpu_metal)]
pub(super) fn compile_steel_causal_nax_attention(
    device: &Device,
    source: &str,
    shape: attention::NaxCausalAttnShape,
) -> Option<attention::NaxCausalAttention> {
    compile_nax_causal_attention(device, source, shape, false, false)
}

/// Compiles the causal NAX d128 attention with f32 sinks: full
/// flint layers, or sliding ones if `window` (constant 305, length in `buffer(9)`).
/// The pipeline without a window eliminates this code at compile time: it stays the one
/// from before the window. `None` in the same cases as the d256.
///
/// NOTE: `compile_nax_function` recompiles the whole NAX source: with the d256
/// active, the source is compiled twice at startup. Cost accepted rather
/// than a shared `Library`: flint-int4 `load_ms` is unchanged with and without
/// this pipeline (4.5 s, the Metal compiler cache absorbs the second one).
#[cfg(gpu_metal)]
pub(super) fn compile_nax_sink_d128_attention(
    device: &Device,
    source: &str,
    shape: attention::NaxCausalAttnShape,
    window: bool,
) -> Option<attention::NaxCausalAttention> {
    compile_nax_causal_attention(device, source, shape, true, window)
}

#[cfg(gpu_metal)]
pub(super) fn compile_nax_causal_attention(
    device: &Device,
    source: &str,
    shape: attention::NaxCausalAttnShape,
    sinks: bool,
    window: bool,
) -> Option<attention::NaxCausalAttention> {
    let pipeline = compile_nax_function(
        device,
        source,
        shape.host_name,
        &[
            (200, false),
            (201, false),
            (300, false),
            (301, true),
            (302, sinks),
            (303, false),
            (304, shape.head_major),
            (305, window),
        ],
    )?;
    Some(attention::NaxCausalAttention { pipeline, shape })
}

/// Compiles the frozen NAX gated delta, without a state cache (constant 200).
pub(super) fn compile_gated_delta_nax(
    device: &Device,
    source: &str,
    name: &str,
) -> Option<ComputePipelineState> {
    compile_nax_function(device, source, name, &[(200, false)])
}

pub(super) fn compile_nax_function(
    device: &Device,
    source: &str,
    name: &str,
    bool_constants: &[(u64, bool)],
) -> Option<ComputePipelineState> {
    let options = compile_options(true);
    let library = match device.new_library_with_source(source, &options) {
        Ok(library) => library,
        Err(message) => {
            trace_steel_compile_error(name, "nax compile", &message);
            return None;
        }
    };
    let constants = FunctionConstantValues::new();
    for &(index, value) in bool_constants {
        set_metal_bool_constant(&constants, index, value);
    }
    let function = match library.get_function(name, Some(constants)) {
        Ok(function) => function,
        Err(message) => {
            trace_steel_compile_error(name, "nax function", &message);
            return None;
        }
    };
    match named_pipeline(device, &function, name) {
        Ok(pipeline) => Some(pipeline),
        Err(message) => {
            trace_steel_compile_error(name, "nax pipeline", &message);
            None
        }
    }
}

#[cfg(gpu_metal)]
fn trace_steel_compile_error(kernel: &str, stage: &str, message: &str) {
    if crate::runtime_flags::trace_prefill_enabled() {
        stderrln!("{kernel} {stage}: {message}");
    }
}

#[cfg(not(gpu_metal))]
fn compile_steel_attention(_device: &Device, _source: &str) -> Option<ComputePipelineState> {
    None
}

#[cfg(not(gpu_metal))]
fn compile_steel_causal_attentions(_device: &Device, _source: &str) -> SteelCausalAttentions {
    (None, None, None)
}

#[cfg(gpu_metal)]
fn set_metal_bool_constant(
    constants: &metal::FunctionConstantValuesRef,
    index: NSUInteger,
    value: bool,
) {
    let raw = u8::from(value);
    constants.set_constant_value_at_index(
        (&raw as *const u8).cast::<c_void>(),
        MTLDataType::Bool,
        index,
    );
}

impl MetalExecutor {
    /// Creates the Metal device and compiles the embedded kernels.
    /// Uses the compatibility preset, with startup overrides taking priority.
    ///
    /// # Errors
    ///
    /// Returns an error if a removed flag is enabled, if Metal is unavailable
    /// or if compilation fails.
    pub fn new() -> Result<Self> {
        Self::new_with_kernel_profile(crate::KernelProfile::for_legacy_executor())
    }

    /// Builds an executor whose kernel choices stay specific to the model.
    ///
    /// # Errors
    /// Returns an error if a removed flag is enabled or if the device or the
    /// Metal pipelines are unavailable.
    pub fn new_with_kernel_profile(kernel_profile: crate::KernelProfile) -> Result<Self> {
        Self::new_for_model(kernel_profile, false)
    }

    /// Keep Flash-Next pipeline defaults local to its resident executor.
    pub(crate) fn new_for_flash_next() -> Result<Self> {
        Self::new_for_model(crate::KernelProfile::for_legacy_executor(), true)
    }

    fn new_for_model(kernel_profile: crate::KernelProfile, flash_next: bool) -> Result<Self> {
        super::flags::validate_linear_chunked_flag()?;
        let device = Device::system_default()
            .ok_or_else(|| InferError::Metal("no Metal device available".to_string()))?;
        let queue = device.new_command_queue();
        let sources = KernelSources::load()?;
        let options = compile_options(true);
        let library = device
            .new_library_with_source(sources.matmul.as_ref(), &options)
            .map_err(|message| InferError::Metal(format!("compile kernels: {message}")))?;
        let dense_matmul_rhs_t_f32 = pipeline(&library, &device, "dense_matmul_rhs_t_f32")?;
        let dense_qmv_rhs_bf16_f32 = pipeline(&library, &device, "dense_qmv_rhs_bf16_f32")?;
        let dense_qmv_rhs_bf16_stage_f32 =
            pipeline(&library, &device, "dense_qmv_rhs_bf16_stage_f32")?;
        let dense_qmv_fast_f32 = pipeline(&library, &device, "dense_qmv_fast_f32")?;
        let qwen4_dec_router_wide_f32 = pipeline(&library, &device, "qwen4_dec_router_wide_f32")?;
        let qwen4_dec_topk8_par_f32 = pipeline(&library, &device, "qwen4_dec_topk8_par_f32")?;
        let qwen4_dec_combine_f32 = pipeline(&library, &device, "qwen4_dec_combine_f32")?;
        let shared_u8 = optional_shared_u8(
            kernel_profile,
            flash_next,
            flags::fused_shared_gate_up_enabled(),
            || moe_shared::shared_u8::pipelines(&device),
        );
        let moe_decode = if flash_next && shared_u8.is_some() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            crate::runtime_flags::build_default_kernel(
                "SARAGOSSA_QWEN4_MOE_DECODE",
                crate::runtime_flags::qwen4_moe_decode_override(),
                &WARNED,
                || ops::moe::decode::Pipelines::new(&device, &dense_matmul_rhs_t_f32),
            )?
        } else {
            None
        };
        let dense_gemm_rhs_t_f32 = pipeline(&library, &device, "dense_gemm_rhs_t_f32")?;
        let affine_matmul_rhs_t_u32_f32 =
            pipeline(&library, &device, "affine_matmul_rhs_t_u32_f32")?;
        let affine_qmv_fast_u4_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_u4_gs64_f32")?;
        let affine_qmv_fast_aligned_u2_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_aligned_u2_gs64_f32")?;
        let affine_qmv_fast_aligned_u4_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_aligned_u4_gs64_f32")?;
        let affine_qmv_fast_aligned_u4_gs64_residual_f32 = pipeline(
            &library,
            &device,
            "affine_qmv_fast_aligned_u4_gs64_residual_f32",
        )?;
        let affine_qmv_fast_aligned_u3_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_aligned_u3_gs64_f32")?;
        let affine_qmv_fast_u4_gs64_align64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_u4_gs64_align64_f32")?;
        let affine_qmv_fast_u5_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_u5_gs64_f32")?;
        let affine_qmv_fast_aligned_u5_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_aligned_u5_gs64_f32")?;
        let affine_qmv_fast_u6_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_u6_gs64_f32")?;
        let affine_qmv_fast_aligned_u6_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_aligned_u6_gs64_f32")?;
        let affine_gate_up_swiglu_aligned_u6_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_gate_up_swiglu_aligned_u6_gs64_f32",
        )?;
        let affine_qmv_residual_aligned_u6_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_residual_aligned_u6_gs64_f32")?;
        let affine_qkv3_aligned_u6_gs64_f32 =
            pipeline(&library, &device, "affine_qkv3_aligned_u6_gs64_f32")?;
        let affine_qmm_batched_u6_gs64_f32 =
            pipeline(&library, &device, "affine_qmm_batched_u6_gs64_f32")?;
        let affine_qmm2_fast_aligned_u4_gs64_f32 =
            pipeline(&library, &device, "affine_qmm2_fast_aligned_u4_gs64_f32")?;
        let affine_qmm8_fast_aligned_u4_gs64_f32 =
            pipeline(&library, &device, "affine_qmm8_fast_aligned_u4_gs64_f32")?;
        let affine_qmm2_fast_aligned_u3_gs64_f32 =
            pipeline(&library, &device, "affine_qmm2_fast_aligned_u3_gs64_f32")?;
        let affine_qmm2_fast_aligned_u8_gs64_f32 =
            pipeline(&library, &device, "affine_qmm2_fast_aligned_u8_gs64_f32")?;
        let affine_qmm2_fast_aligned_u8_gs128_f32 =
            pipeline(&library, &device, "affine_qmm2_fast_aligned_u8_gs128_f32")?;
        let affine_qmv_fast_aligned_u8_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_aligned_u8_gs64_f32")?;
        let affine_qmv_fast_u8_gs64_align64_f32 =
            pipeline(&library, &device, "affine_qmv_fast_u8_gs64_align64_f32")?;
        let affine_qmv_fast_aligned_u8_gs128_f32 =
            pipeline(&library, &device, "affine_qmv_fast_aligned_u8_gs128_f32")?;
        let affine_qmv_fast_aligned_u8_gs64_dot4_f32 = pipeline(
            &library,
            &device,
            "affine_qmv_fast_aligned_u8_gs64_dot4_f32",
        )?;
        let affine_qmv_fast_aligned_u8_gs128_dot4_f32 = pipeline(
            &library,
            &device,
            "affine_qmv_fast_aligned_u8_gs128_dot4_f32",
        )?;
        let affine_qmv_fast_aligned_u8_gs64_tg128_f32 = pipeline(
            &library,
            &device,
            "affine_qmv_fast_aligned_u8_gs64_tg128_f32",
        )?;
        let affine_qmv_fast_aligned_u8_gs128_tg128_f32 = pipeline(
            &library,
            &device,
            "affine_qmv_fast_aligned_u8_gs128_tg128_f32",
        )?;
        let affine_qmv_fast_aligned_u8_gs64_tg256_f32 = pipeline(
            &library,
            &device,
            "affine_qmv_fast_aligned_u8_gs64_tg256_f32",
        )?;
        let affine_qmv_fast_aligned_u8_gs128_tg256_f32 = pipeline(
            &library,
            &device,
            "affine_qmv_fast_aligned_u8_gs128_tg256_f32",
        )?;
        let affine_qmv_plus_one_fast_aligned_u8_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_qmv_plus_one_fast_aligned_u8_gs64_f32",
        )?;
        let affine_qmv_one_fast_u8_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_one_fast_u8_gs64_f32")?;
        let affine_qkv_split_qmv_fast_u4_gs64_f32 =
            pipeline(&library, &device, "affine_qkv_split_qmv_fast_u4_gs64_f32")?;
        let affine_qkv_split_qmv_fast_u3_gs64_f32 =
            pipeline(&library, &device, "affine_qkv_split_qmv_fast_u3_gs64_f32")?;
        let affine_qmv_rms_fast_u4_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_rms_fast_u4_gs64_f32")?;
        let affine_qmv_rms_fast_u8_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_rms_fast_u8_gs64_f32")?;
        let affine_qmv_rms_fast_u8_gs128_f32 =
            pipeline(&library, &device, "affine_qmv_rms_fast_u8_gs128_f32")?;
        let affine_qkv_split_rms_qmv_fast_u4_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_qkv_split_rms_qmv_fast_u4_gs64_f32",
        )?;
        let affine_qkv_split_rms_qmv_fast_u3_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_qkv_split_rms_qmv_fast_u3_gs64_f32",
        )?;
        let affine_qkv_split_rms_qmv_fast_u8_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_qkv_split_rms_qmv_fast_u8_gs64_f32",
        )?;
        let affine_qmv_gated_input_fast_u4_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_gated_input_fast_u4_gs64_f32")?;
        let affine_qmv_gated_input_fast_u8_gs64_f32 =
            pipeline(&library, &device, "affine_qmv_gated_input_fast_u8_gs64_f32")?;
        let embed_gather_bf16_from_u32_f32 =
            pipeline(&library, &device, "embed_gather_bf16_from_u32_f32")?;
        let embed_gather_dense_from_u32_f32 =
            pipeline(&library, &device, "embed_gather_dense_from_u32_f32")?;
        let embed_gather_affine_from_u32_f32 =
            pipeline(&library, &device, "embed_gather_affine_from_u32_f32")?;
        let swiglu_f32 = pipeline(&library, &device, "swiglu_f32")?;
        let geglu_tanh_f32 = pipeline(&library, &device, "geglu_tanh_f32")?;
        let split_q_gate_rows_f32 = pipeline(&library, &device, "split_q_gate_rows_f32")?;
        let attn_gate_rows_f32 = pipeline(&library, &device, "attn_gate_rows_f32")?;
        let accumulate_scaled_f32 = pipeline(&library, &device, "accumulate_scaled_f32")?;
        let add_scaled_f32 = pipeline(&library, &device, "add_scaled_f32")?;
        let linear_attn_conv_silu_f32 = pipeline(&library, &device, "linear_attn_conv_silu_f32")?;
        let linear_attn_conv_silu_k4_f32 =
            pipeline(&library, &device, "linear_attn_conv_silu_k4_f32")?;
        let linear_attn_norm_gates_f32 = pipeline(&library, &device, "linear_attn_norm_gates_f32")?;
        let linear_attn_norm_gates_dk128_f32 =
            pipeline(&library, &device, "linear_attn_norm_gates_dk128_f32")?;
        let linear_attn_norm_gates_inv_dk128_f32 =
            pipeline(&library, &device, "linear_attn_norm_gates_inv_dk128_f32")?;
        let linear_attn_norm_gates_l2_dk128_f32 =
            pipeline(&library, &device, "linear_attn_norm_gates_l2_dk128_f32")?;
        let linear_attn_conv_norm_gates_k4_dk128_f32 = pipeline(
            &library,
            &device,
            "linear_attn_conv_norm_gates_k4_dk128_f32",
        )?;
        let linear_attn_conv_norm_gates_k4_dk128_batch_f32 = pipeline(
            &library,
            &device,
            "linear_attn_conv_norm_gates_k4_dk128_batch_f32",
        )?;
        let linear_attn_conv_norm_gates_k4_dk128_l2_batch_f32 = pipeline(
            &library,
            &device,
            "linear_attn_conv_norm_gates_k4_dk128_l2_batch_f32",
        )?;
        let linear_attn_conv_state_shift_f32 =
            pipeline(&library, &device, "linear_attn_conv_state_shift_f32")?;
        let linear_attn_conv_norm_gates_k4_dk128_tree_f32 = pipeline(
            &library,
            &device,
            "linear_attn_conv_norm_gates_k4_dk128_tree_f32",
        )?;
        let linear_attn_conv_state_tree_f32 =
            pipeline(&library, &device, "linear_attn_conv_state_tree_f32")?;
        let linear_attn_gated_delta_tree_journal_dk128_tg4_f32 = pipeline(
            &library,
            &device,
            "linear_attn_gated_delta_tree_journal_dk128_tg4_f32",
        )?;
        let linear_attn_gated_delta_f32 =
            pipeline(&library, &device, "linear_attn_gated_delta_f32")?;
        let linear_attn_gated_delta_dk128_tg4_f32 =
            pipeline(&library, &device, "linear_attn_gated_delta_dk128_tg4_f32")?;
        let linear_attn_gated_delta_seq_dk128_tg4_f32 = pipeline(
            &library,
            &device,
            "linear_attn_gated_delta_seq_dk128_tg4_f32",
        )?;
        let linear_attn_gated_delta_seq_capture_dk128_tg4_f32 = pipeline(
            &library,
            &device,
            "linear_attn_gated_delta_seq_capture_dk128_tg4_f32",
        )?;
        let linear_attn_gated_delta_replay_dk128_tg4_f32 = pipeline(
            &library,
            &device,
            "linear_attn_gated_delta_replay_dk128_tg4_f32",
        )?;
        let linear_attn_gated_delta_seq_dk128_bf16_tg4_f32 = pipeline(
            &library,
            &device,
            "linear_attn_gated_delta_seq_dk128_bf16_tg4_f32",
        )?;
        let linear_attn_gated_delta_dk128_bf16_tg4_f32 = pipeline(
            &library,
            &device,
            "linear_attn_gated_delta_dk128_bf16_tg4_f32",
        )?;
        let linear_attn_gated_delta_inv_dk128_tg4_f32 = pipeline(
            &library,
            &device,
            "linear_attn_gated_delta_inv_dk128_tg4_f32",
        )?;
        let linear_attn_rms_gate_f32 = pipeline(&library, &device, "linear_attn_rms_gate_f32")?;
        let linear_attn_rms_gate_dv128_f32 =
            pipeline(&library, &device, "linear_attn_rms_gate_dv128_f32")?;
        let linear_attn_rms_gate_sigmoid_dv128_f32 =
            pipeline(&library, &device, "linear_attn_rms_gate_sigmoid_dv128_f32")?;
        let linear_attn_rms_gate_batch_dv128_f32 =
            pipeline(&library, &device, "linear_attn_rms_gate_batch_dv128_f32")?;
        let linear_attn_rms_gate_sigmoid_batch_dv128_f32 = pipeline(
            &library,
            &device,
            "linear_attn_rms_gate_sigmoid_batch_dv128_f32",
        )?;
        let affine_gather_matmul_rhs_t_u32_f32 =
            pipeline(&library, &device, "affine_gather_matmul_rhs_t_u32_f32")?;
        let affine_gather_qmv_fast_u3_gs64_f32 =
            pipeline(&library, &device, "affine_gather_qmv_fast_u3_gs64_f32")?;
        let affine_gather_qmv_fast_u4_gs64_f32 =
            pipeline(&library, &device, "affine_gather_qmv_fast_u4_gs64_f32")?;
        let affine_gather_qmv_fast_u4_gs64_ordered_f32 = pipeline(
            &library,
            &device,
            "affine_gather_qmv_fast_u4_gs64_ordered_f32",
        )?;
        let affine_gather_qmv_fast_u4_gs64_multi2_f32 = pipeline(
            &library,
            &device,
            "affine_gather_qmv_fast_u4_gs64_multi2_f32",
        )?;
        let affine_gather_gate_up_swiglu_fast_u4_gs64_multi2_f32 = pipeline(
            &library,
            &device,
            "affine_gather_gate_up_swiglu_fast_u4_gs64_multi2_f32",
        )?;
        let affine_gather_qmv_fast_u8_gs64_f32 =
            pipeline(&library, &device, "affine_gather_qmv_fast_u8_gs64_f32")?;
        let affine_gather_qmv_fast_u8_gs128_f32 =
            pipeline(&library, &device, "affine_gather_qmv_fast_u8_gs128_f32")?;
        let affine_gather_qmv_fast_u8_gs64_tg128_f32 = pipeline(
            &library,
            &device,
            "affine_gather_qmv_fast_u8_gs64_tg128_f32",
        )?;
        let affine_gather_qmv_fast_u8_gs128_tg128_f32 = pipeline(
            &library,
            &device,
            "affine_gather_qmv_fast_u8_gs128_tg128_f32",
        )?;
        let affine_gather_qmv_fast_u8_gs64_tg256_f32 = pipeline(
            &library,
            &device,
            "affine_gather_qmv_fast_u8_gs64_tg256_f32",
        )?;
        let affine_gather_qmv_fast_u8_gs128_tg256_f32 = pipeline(
            &library,
            &device,
            "affine_gather_qmv_fast_u8_gs128_tg256_f32",
        )?;
        let affine_gather_qmv_tail_u3_gs64_f32 =
            pipeline(&library, &device, "affine_gather_qmv_tail_u3_gs64_f32")?;
        let affine_gather_qmv_tail_u4_gs64_f32 =
            pipeline(&library, &device, "affine_gather_qmv_tail_u4_gs64_f32")?;
        let affine_gather_gate_up_swiglu_fast_u3_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_gather_gate_up_swiglu_fast_u3_gs64_f32",
        )?;
        let affine_gather_gate_up_swiglu_fast_u4_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_gather_gate_up_swiglu_fast_u4_gs64_f32",
        )?;
        let affine_gather_gate_up_swiglu_fast_u4_gs64_ordered_f32 = pipeline(
            &library,
            &device,
            "affine_gather_gate_up_swiglu_fast_u4_gs64_ordered_f32",
        )?;
        let affine_gather_gate_up_swiglu_fast_u8_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_gather_gate_up_swiglu_fast_u8_gs64_f32",
        )?;
        let affine_gather_gate_up_swiglu_fast_u8_gs128_f32 = pipeline(
            &library,
            &device,
            "affine_gather_gate_up_swiglu_fast_u8_gs128_f32",
        )?;
        let affine_gate_up_swiglu_fast_u4_gs64_f32 =
            pipeline(&library, &device, "affine_gate_up_swiglu_fast_u4_gs64_f32")?;
        let affine_gate_up_swiglu_fast_u8_gs64_f32 =
            pipeline(&library, &device, "affine_gate_up_swiglu_fast_u8_gs64_f32")?;
        let affine_gate_up_swiglu_gate_fast_u8_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_gate_up_swiglu_gate_fast_u8_gs64_f32",
        )?;
        let affine_gate_up_swiglu_gate_fast_u8_gs128_f32 = pipeline(
            &library,
            &device,
            "affine_gate_up_swiglu_gate_fast_u8_gs128_f32",
        )?;
        let affine_gate_up_swiglu_fast_u8_gs128_f32 =
            pipeline(&library, &device, "affine_gate_up_swiglu_fast_u8_gs128_f32")?;
        let affine_argmax_qmv_fast_u4_gs64_f32 =
            pipeline(&library, &device, "affine_argmax_qmv_fast_u4_gs64_f32")?;
        let weighted_sum_topk_f32 = pipeline(&library, &device, "weighted_sum_topk_f32")?;
        let scale_topk_scores_f32 = pipeline(&library, &device, "scale_topk_scores_f32")?;
        let weighted_sum_grouped_topk_f32 =
            pipeline(&library, &device, "weighted_sum_grouped_topk_f32")?;
        let weighted_sum_add_grouped_topk_f32 =
            pipeline(&library, &device, "weighted_sum_add_grouped_topk_f32")?;
        let weighted_sum_add_topk_f32 = pipeline(&library, &device, "weighted_sum_add_topk_f32")?;
        let weighted_sum_add_shared_topk_f32 =
            pipeline(&library, &device, "weighted_sum_add_shared_topk_f32")?;
        let affine_gather_down_weighted_shared_fast_u8_gs64_f32 = pipeline(
            &library,
            &device,
            "affine_gather_down_weighted_shared_fast_u8_gs64_f32",
        )?;
        let add_sigmoid_scaled_f32 = pipeline(&library, &device, "add_sigmoid_scaled_f32")?;
        let add_sigmoid_scaled_rows_f32 =
            pipeline(&library, &device, "add_sigmoid_scaled_rows_f32")?;
        let copy_f32 = pipeline(&library, &device, "copy_f32")?;
        let copy_cols_f32 = pipeline(&library, &device, "copy_cols_f32")?;
        let copy_u16 = pipeline(&library, &device, "copy_u16")?;
        let rms_norm_rows_f32 = pipeline(&library, &device, "rms_norm_rows_f32")?;
        let rms_norm_simd_rows_f32 = pipeline(&library, &device, "rms_norm_simd_rows_f32")?;
        let rms_norm_simd_u3_rows_f32 = pipeline(&library, &device, "rms_norm_simd_u3_rows_f32")?;
        let add_rms_norm_rows_f32 = pipeline(&library, &device, "add_rms_norm_rows_f32")?;
        let layer_norm_rows_f32 = pipeline(&library, &device, "layer_norm_rows_f32")?;
        let add_layer_norm_rows_f32 = pipeline(&library, &device, "add_layer_norm_rows_f32")?;
        let gelu_f32 = pipeline(&library, &device, "gelu_f32")?;
        let layer_norm_rows_f32_bf16out =
            pipeline(&library, &device, "layer_norm_rows_f32_bf16out")?;
        let add_layer_norm_rows_f32_bf16out =
            pipeline(&library, &device, "add_layer_norm_rows_f32_bf16out")?;
        let gelu_f32_bf16out = pipeline(&library, &device, "gelu_f32_bf16out")?;
        let add_row_bias_f32 = pipeline(&library, &device, "add_row_bias_f32")?;
        let whisper_attn_decode_f32 = pipeline(&library, &device, "whisper_attn_decode_f32")?;
        let whisper_attn_decode_vec64_f32 =
            pipeline(&library, &device, "whisper_attn_decode_vec64_f32")?;
        let im2col_f32 = pipeline(&library, &device, "im2col_f32")?;
        let rms_norm_mrope_heads_f32 = pipeline(&library, &device, "rms_norm_mrope_heads_f32")?;
        let rms_norm_rope_heads_f32 = pipeline(&library, &device, "rms_norm_rope_heads_f32")?;
        #[cfg(feature = "diar")]
        let rope_heads_inplace_f32 = pipeline(&library, &device, "rope_heads_inplace_f32")?;
        #[cfg(feature = "diar")]
        let split_qkv_rows_f32 = pipeline(&library, &device, "split_qkv_rows_f32")?;
        let rms_norm_heads_no_scale_f32 =
            pipeline(&library, &device, "rms_norm_heads_no_scale_f32")?;
        let causal_attention_prefill_f32 =
            pipeline(&library, &device, "causal_attention_prefill_f32")?;
        let causal_attention_prefill_mid_f32 =
            pipeline(&library, &device, "causal_attention_prefill_mid_f32")?;
        let causal_attention_prefill_long_f32 =
            pipeline(&library, &device, "causal_attention_prefill_long_f32")?;
        let causal_attention_prefill_long_d512_f32 =
            pipeline(&library, &device, "causal_attention_prefill_long_d512_f32")?;
        let windowed_attention_prefill_f32 =
            pipeline(&library, &device, "windowed_attention_prefill_f32")?;
        let windowed_attention_prefill_mid_f32 =
            pipeline(&library, &device, "windowed_attention_prefill_mid_f32")?;
        let windowed_attention_prefill_long_f32 =
            pipeline(&library, &device, "windowed_attention_prefill_long_f32")?;
        let attention_prefill_sink_f32 = pipeline(&library, &device, "attention_prefill_sink_f32")?;
        let attention_prefill_sink_bf16 =
            pipeline(&library, &device, "attention_prefill_sink_bf16")?;
        let causal_attention_prefill_batch_long_d128_f32 = pipeline(
            &library,
            &device,
            "causal_attention_prefill_batch_long_d128_f32",
        )?;
        let causal_attention_prefill_batch_long_d256_f32 = pipeline(
            &library,
            &device,
            "causal_attention_prefill_batch_long_d256_f32",
        )?;
        let causal_attention_prefill_batch_gqa8x4_d256_f32 = pipeline(
            &library,
            &device,
            "causal_attention_prefill_batch_gqa8x4_d256_f32",
        )?;
        let (
            causal_attention_prefill_steel_d256_f32,
            attention_prefill_steel_sink_d128_f32,
            attention_prefill_steel_sink_d128_kv_bf16,
        ) = compile_steel_causal_attentions(&device, sources.steel_attention.as_ref());
        let causal_attention_prefill_nax_d128 = if crate::runtime_flags::prefill_attn_nax_enabled()
        {
            let pipeline = compile_steel_causal_nax_attention(
                &device,
                sources.steel_attention_nax.as_ref(),
                // The d128 reads (NQ, H); 304 only permutes the d256 dsplit.
                attention::NAX_CAUSAL_ATTN_D128,
            );
            if pipeline.is_none() {
                stderrln!("NAX d128 prefill attention unavailable: falling back to naive");
            }
            pipeline
        } else {
            None
        };
        let causal_attention_prefill_steel_nax_d256 =
            if crate::runtime_flags::prefill_attn_nax_enabled() {
                let pipeline = compile_steel_causal_nax_attention(
                    &device,
                    sources.steel_attention_nax.as_ref(),
                    attention::NaxCausalAttnShape::from_flags(),
                );
                if pipeline.is_none() {
                    stderrln!("NAX prefill attention unavailable: falling back to Steel f32");
                }
                pipeline
            } else {
                None
            };
        let attention_prefill_nax_sink_d128 =
            if crate::runtime_flags::prefill_attn_nax_sinks_enabled() {
                let pipeline = compile_nax_sink_d128_attention(
                    &device,
                    sources.steel_attention_nax.as_ref(),
                    attention::NAX_SINK_ATTN_D128,
                    false,
                );
                if pipeline.is_none() {
                    stderrln!(
                        "NAX prefill attention with sinks unavailable: falling back to Steel d128"
                    );
                }
                pipeline
            } else {
                None
            };
        let attention_prefill_nax_sink_d128_window =
            if crate::runtime_flags::prefill_attn_nax_window_enabled() {
                let pipeline = compile_nax_sink_d128_attention(
                    &device,
                    sources.steel_attention_nax.as_ref(),
                    attention::NAX_SINK_ATTN_D128,
                    true,
                );
                if pipeline.is_none() {
                    stderrln!(
                        "windowed NAX prefill attention unavailable: falling back to naive bf16"
                    );
                }
                pipeline
            } else {
                None
            };
        let noncausal_attention_prefill_f32 =
            pipeline(&library, &device, "noncausal_attention_prefill_f32")?;
        let decision_attention_nax = if crate::runtime_flags::decision_noncausal()
            && crate::runtime_flags::decision_nax_enabled()
        {
            let shape = attention::NaxCausalAttnShape::from_flags();
            compile_nax_function(
                &device,
                sources.steel_attention_nax.as_ref(),
                shape.host_name,
                &[
                    (200, false),
                    (201, false),
                    (300, false),
                    (301, false),
                    (302, false),
                    (303, false),
                    (304, shape.head_major),
                    (305, false),
                ],
            )
            .map(|pipeline| attention::NaxCausalAttention { pipeline, shape })
        } else {
            None
        };
        let steel_attention_f32_bq32_bk32_bd64 =
            compile_steel_attention(&device, sources.steel_attention.as_ref());
        let add_rms_norm_row_f32 = pipeline(&library, &device, "add_rms_norm_row_f32")?;
        let topk_softmax_f32 = pipeline(&library, &device, "topk_softmax_f32")?;
        let topk_softmax_wide_f32 = pipeline(&library, &device, "topk_softmax_wide_f32")?;
        #[cfg(test)]
        let topk_softmax_forced_f32 = {
            let options = compile_options(true);
            let forced = device
                .new_library_with_source(super::moe_encode::TOPK_FORCED_SOURCE, &options)
                .map_err(|message| InferError::Metal(format!("forced top-k kernel: {message}")))?;
            pipeline(&forced, &device, "topk_softmax_forced_f32")?
        };
        let topk_sigmoid_f32 = pipeline(&library, &device, "topk_sigmoid_f32")?;
        let topk_sigmoid_rows_f32 = pipeline(&library, &device, "topk_sigmoid_rows_f32")?;
        let topk_softmax_serial_f32 = pipeline(&library, &device, "topk_softmax_serial_f32")?;
        let topk8_softmax_256_f32 = pipeline(&library, &device, "topk8_softmax_256_f32")?;
        let topk8_softmax_256_rows_f32 = pipeline(&library, &device, "topk8_softmax_256_rows_f32")?;
        let topk_softmax_rows_f32 = pipeline(&library, &device, "topk_softmax_rows_f32")?;
        let sample_gumbel_blocks_f32 = pipeline(&library, &device, "sample_gumbel_blocks_f32")?;
        let sample_topk_blocks_f32 = pipeline(&library, &device, "sample_topk_blocks_f32")?;
        let sample_topk_finalize_f32 = pipeline(&library, &device, "sample_topk_finalize_f32")?;
        let sample_topk_scan_blocks_f32 =
            pipeline(&library, &device, "sample_topk_scan_blocks_f32")?;
        let sample_topk_scan_finalize_f32 =
            pipeline(&library, &device, "sample_topk_scan_finalize_f32")?;
        let argmax_blocks_f32 = pipeline(&library, &device, "argmax_blocks_f32")?;
        let argmax_finalize_f32 = pipeline(&library, &device, "argmax_finalize_f32")?;
        let talker_greedy_argmax_f32 = pipeline(&library, &device, "talker_greedy_argmax_f32")?;
        let f32_to_bf16 = pipeline(&library, &device, "f32_to_bf16")?;
        let dequant_u5_to_bf16_t_gs64 = pipeline(&library, &device, "dequant_u5_to_bf16_t_gs64")?;
        let dequant_u6_to_bf16_t_gs64 = pipeline(&library, &device, "dequant_u6_to_bf16_t_gs64")?;
        let dequant_u8_to_bf16_t_gs64 = pipeline(&library, &device, "dequant_u8_to_bf16_t_gs64")?;
        let na_source = format!(
            "{}{}",
            super::flags::nax_source_prelude(),
            sources.na_gemm.as_ref()
        );
        let na_source = na_source.as_str();
        let na_library = compile_na_library(&device, na_source, flash_next);
        let compile_na = |name: &str| na_pipeline(&device, na_library.as_ref(), name);
        let na_gemm_bf16 = compile_na("gemm_nax");
        let na_gemm_bf16_nt = compile_na("gemm_nax_bf16_nt");
        let na_gemm_bf16_bn128 = compile_na("gemm_nax_bf16_bn128");
        let gated_delta_nax_hk16_hv48 = if crate::runtime_flags::prefill_linear_nax_enabled() {
            let pipeline = compile_gated_delta_nax(
                &device,
                GATED_DELTA_NAX_KERNELS,
                GATED_DELTA_NAX_HK16_HV48,
            );
            if pipeline.is_none() {
                stderrln!("NAX gated delta unavailable: falling back to chunk-delta");
            }
            pipeline
        } else {
            None
        };
        let gated_delta_nax_hk16_hv32 = if crate::runtime_flags::gated_delta_nax_hv32_enabled() {
            let pipeline = compile_gated_delta_nax(
                &device,
                GATED_DELTA_NAX_KERNELS,
                GATED_DELTA_NAX_HK16_HV32,
            );
            if pipeline.is_none() {
                stderrln!("NAX hv32 gated delta unavailable: falling back to sequential");
            }
            pipeline
        } else {
            None
        };
        let na_gemm_coop_qb = compile_na("gemm_nax_coop_qb");
        let na_gemm_coop_qb_gs128 = compile_na("gemm_nax_coop_qb_gs128");
        let na_gemm_coop_qb_tiled = compile_na("gemm_nax_coop_qb_tiled");
        let na_gemm_coop_qb_tiled_gs128 = compile_na("gemm_nax_coop_qb_tiled_gs128");
        let qwen4_u8_tiled = super::matmul_u8::U8_PIPELINES.map(compile_na);
        let qwen4_u8_reduce = compile_na("gemm_nax_u8_reduce");
        let na_gemm_coop_qb_tiled_u4 = compile_na("gemm_nax_coop_qb_tiled_u4");
        let na_gemm_coop_qb_tiled_u3 = compile_na("gemm_nax_coop_qb_tiled_u3");
        let na_gemm_coop_qb_tiled_u5 = compile_na("gemm_nax_coop_qb_tiled_u5");
        let na_gemm_coop_qb_tiled_u6 = compile_na("gemm_nax_coop_qb_tiled_u6");
        let na_gemm_coop_qb_tiled_u4_x3 = compile_na("gemm_nax_coop_qb_tiled_u4_x3");
        let na_gemm_coop_qb_tiled_u4_x4 = compile_na("gemm_nax_coop_qb_tiled_u4_x4");
        let na_gemm_bf16_nt_tiled_x2 = compile_na("gemm_nax_bf16_nt_tiled_x2");
        let na_gemm_bf16_nt_tiled_x2_maskn = compile_na("gemm_nax_bf16_nt_tiled_x2_maskn");
        let na_gemm_bf16_nt_bn128 = compile_na("gemm_nax_bf16_nt_bn128");
        let na_gemm_bf16_nt_gate_up_swiglu = compile_na("gemm_nax_bf16_nt_gate_up_swiglu");
        let na_gemm_coop_qb_tiled_u4_align64 = compile_na("gemm_nax_coop_qb_tiled_u4_align64");
        let na_gemm_coop_qb_tiled_u4_gate_up_swiglu =
            compile_na("gemm_nax_coop_qb_tiled_u4_gate_up_swiglu");
        let na_gemm_skinny_u4 = compile_na("gemm_nax_skinny_u4");
        let na_gemm_skinny_u4_x3 = compile_na("gemm_nax_skinny_u4_x3");
        let na_gemm_skinny_u4_x2 = compile_na("gemm_nax_skinny_u4_x2");
        let na_gemm_skinny_u3_x2 = compile_na("gemm_nax_skinny_u3_x2");
        let na_gemm_skinny_u2_x2 = compile_na("gemm_nax_skinny_u2_x2");
        #[cfg(test)]
        let na_gemm_coop_qb_grouped = compile_na("gemm_nax_coop_qb_grouped");
        let na_gemm_coop_qb_grouped_gather = compile_na("gemm_nax_coop_qb_grouped_gather");
        let na_gemm_coop_qb_grouped_gate_up_swiglu =
            compile_na("gemm_nax_coop_qb_grouped_gate_up_swiglu");
        let na_gemm_coop_qb_grouped_gate_up_swiglu_u4 =
            compile_na("gemm_nax_coop_qb_grouped_gate_up_swiglu_u4");
        let na_gemm_coop_qb_grouped_scatter = compile_na("gemm_nax_coop_qb_grouped_scatter");
        let na_gemm_coop_qb_grouped_scatter_u4 = compile_na("gemm_nax_coop_qb_grouped_scatter_u4");
        let na_gemm_coop_qb_grouped_gate_up_swiglu_u4_tiled = compile_na(
            format!("gemm_nax_coop_qb_grouped_gate_up_swiglu_u4_bm{MOE_COOP_TILED_BM}").as_str(),
        );
        let na_gemm_coop_qb_grouped_scatter_u4_tiled = compile_na(
            format!("gemm_nax_coop_qb_grouped_scatter_u4_bm{MOE_COOP_TILED_BM}").as_str(),
        );
        let moe_g_fill_u32 = compile_na("moe_g_fill_u32");
        let moe_g_histogram = compile_na("moe_g_histogram");
        let moe_g_offsets = compile_na("moe_g_offsets");
        let moe_g_perm = compile_na("moe_g_perm");

        Ok(Self {
            qwen_ops: Default::default(),
            gemma_ops: Default::default(),
            #[cfg(feature = "tts")]
            tts_predictor_ops: false,
            kernel_profile,
            rope_frequencies: super::rope::RopeFrequencyCache::default(),
            native_nax: supports_native_nax(&device),
            device,
            queue,
            dense_matmul_rhs_t_f32,
            dense_qmv_rhs_bf16_f32,
            dense_qmv_rhs_bf16_stage_f32,
            dense_qmv_fast_f32,
            qwen4_dec_router_wide_f32,
            qwen4_dec_topk8_par_f32,
            qwen4_dec_combine_f32,
            shared_u8,
            moe_decode,
            dense_gemm_rhs_t_f32,
            affine_matmul_rhs_t_u32_f32,
            affine_qmv_fast_u4_gs64_f32,
            affine_qmv_fast_aligned_u2_gs64_f32,
            affine_qmv_fast_aligned_u4_gs64_f32,
            affine_qmv_fast_aligned_u4_gs64_residual_f32,
            affine_qmv_fast_aligned_u3_gs64_f32,
            affine_qmv_fast_u4_gs64_align64_f32,
            affine_qmv_fast_u5_gs64_f32,
            affine_qmv_fast_aligned_u5_gs64_f32,
            affine_qmv_fast_u6_gs64_f32,
            affine_qmv_fast_aligned_u6_gs64_f32,
            affine_gate_up_swiglu_aligned_u6_gs64_f32,
            affine_qmv_residual_aligned_u6_gs64_f32,
            affine_qkv3_aligned_u6_gs64_f32,
            affine_qmm_batched_u6_gs64_f32,
            affine_qmm2_fast_aligned_u4_gs64_f32,
            affine_qmm8_fast_aligned_u4_gs64_f32,
            affine_qmm2_fast_aligned_u3_gs64_f32,
            affine_qmm2_fast_aligned_u8_gs64_f32,
            affine_qmm2_fast_aligned_u8_gs128_f32,
            affine_qmv_fast_aligned_u8_gs64_f32,
            affine_qmv_fast_u8_gs64_align64_f32,
            affine_qmv_fast_aligned_u8_gs128_f32,
            affine_qmv_fast_aligned_u8_gs64_dot4_f32,
            affine_qmv_fast_aligned_u8_gs128_dot4_f32,
            affine_qmv_fast_aligned_u8_gs64_tg128_f32,
            affine_qmv_fast_aligned_u8_gs128_tg128_f32,
            affine_qmv_fast_aligned_u8_gs64_tg256_f32,
            affine_qmv_fast_aligned_u8_gs128_tg256_f32,
            affine_qmv_plus_one_fast_aligned_u8_gs64_f32,
            affine_qmv_one_fast_u8_gs64_f32,
            affine_qkv_split_qmv_fast_u4_gs64_f32,
            affine_qkv_split_qmv_fast_u3_gs64_f32,
            affine_qmv_rms_fast_u4_gs64_f32,
            affine_qmv_rms_fast_u8_gs64_f32,
            affine_qmv_rms_fast_u8_gs128_f32,
            affine_qkv_split_rms_qmv_fast_u4_gs64_f32,
            affine_qkv_split_rms_qmv_fast_u3_gs64_f32,
            affine_qkv_split_rms_qmv_fast_u8_gs64_f32,
            affine_qmv_gated_input_fast_u4_gs64_f32,
            affine_qmv_gated_input_fast_u8_gs64_f32,
            embed_gather_dense_from_u32_f32,
            embed_gather_bf16_from_u32_f32,
            embed_gather_affine_from_u32_f32,
            swiglu_f32,
            swiglu_bf16: OnceLock::new(),
            dn_rms_gate_bf16: OnceLock::new(),
            geglu_tanh_f32,
            split_q_gate_rows_f32,
            attn_gate_rows_f32,
            accumulate_scaled_f32,
            add_scaled_f32,
            linear_attn_conv_silu_f32,
            linear_attn_conv_silu_k4_f32,
            linear_attn_norm_gates_f32,
            linear_attn_norm_gates_dk128_f32,
            linear_attn_norm_gates_inv_dk128_f32,
            linear_attn_norm_gates_l2_dk128_f32,
            linear_attn_conv_norm_gates_k4_dk128_f32,
            linear_attn_conv_norm_gates_k4_dk128_batch_f32,
            linear_attn_conv_norm_gates_k4_dk128_l2_batch_f32,
            linear_attn_conv_state_shift_f32,
            linear_attn_conv_norm_gates_k4_dk128_tree_f32,
            linear_attn_conv_state_tree_f32,
            linear_attn_gated_delta_tree_journal_dk128_tg4_f32,
            linear_attn_gated_delta_f32,
            linear_attn_gated_delta_dk128_tg4_f32,
            dn_pipelined: OnceLock::new(),
            hc_up_mix: OnceLock::new(),
            na_source: sources.na_gemm,
            dn_u8_library: OnceLock::new(),
            dn_u8_gemm: std::array::from_fn(|_| OnceLock::new()),
            dn_prework: OnceLock::new(),
            dn_norm_gate: OnceLock::new(),
            linear_attn_gated_delta_seq_dk128_tg4_f32,
            linear_attn_gated_delta_seq_capture_dk128_tg4_f32,
            linear_attn_gated_delta_replay_dk128_tg4_f32,
            linear_attn_gated_delta_seq_dk128_bf16_tg4_f32,
            linear_attn_gated_delta_dk128_bf16_tg4_f32,
            linear_attn_gated_delta_inv_dk128_tg4_f32,
            linear_attn_rms_gate_f32,
            linear_attn_rms_gate_dv128_f32,
            linear_attn_rms_gate_sigmoid_dv128_f32,
            linear_attn_rms_gate_batch_dv128_f32,
            linear_attn_rms_gate_sigmoid_batch_dv128_f32,
            affine_gather_matmul_rhs_t_u32_f32,
            affine_gather_qmv_fast_u3_gs64_f32,
            affine_gather_qmv_fast_u4_gs64_f32,
            affine_gather_qmv_fast_u4_gs64_ordered_f32,
            affine_gather_qmv_fast_u4_gs64_multi2_f32,
            affine_gather_qmv_fast_u8_gs64_f32,
            affine_gather_qmv_fast_u8_gs128_f32,
            affine_gather_qmv_fast_u8_gs64_tg128_f32,
            affine_gather_qmv_fast_u8_gs128_tg128_f32,
            affine_gather_qmv_fast_u8_gs64_tg256_f32,
            affine_gather_qmv_fast_u8_gs128_tg256_f32,
            affine_gather_qmv_tail_u3_gs64_f32,
            affine_gather_qmv_tail_u4_gs64_f32,
            affine_gather_gate_up_swiglu_fast_u3_gs64_f32,
            affine_gather_gate_up_swiglu_fast_u4_gs64_f32,
            affine_gather_gate_up_swiglu_fast_u4_gs64_ordered_f32,
            affine_gather_gate_up_swiglu_fast_u4_gs64_multi2_f32,
            affine_gather_gate_up_swiglu_fast_u8_gs64_f32,
            affine_gather_gate_up_swiglu_fast_u8_gs128_f32,
            affine_gate_up_swiglu_fast_u4_gs64_f32,
            affine_gate_up_swiglu_fast_u8_gs64_f32,
            affine_gate_up_swiglu_gate_fast_u8_gs64_f32,
            affine_gate_up_swiglu_gate_fast_u8_gs128_f32,
            affine_gate_up_swiglu_fast_u8_gs128_f32,
            affine_argmax_qmv_fast_u4_gs64_f32,
            weighted_sum_topk_f32,
            scale_topk_scores_f32,
            weighted_sum_grouped_topk_f32,
            weighted_sum_add_grouped_topk_f32,
            weighted_sum_add_topk_f32,
            weighted_sum_add_shared_topk_f32,
            affine_gather_down_weighted_shared_fast_u8_gs64_f32,
            add_sigmoid_scaled_f32,
            add_sigmoid_scaled_rows_f32,
            copy_f32,
            copy_cols_f32,
            copy_u16,
            rms_norm_rows_f32,
            rms_norm_simd_rows_f32,
            rms_norm_simd_u3_rows_f32,
            add_rms_norm_rows_f32,
            layer_norm_rows_f32,
            add_layer_norm_rows_f32,
            gelu_f32,
            layer_norm_rows_f32_bf16out,
            add_layer_norm_rows_f32_bf16out,
            gelu_f32_bf16out,
            add_row_bias_f32,
            whisper_attn_decode_f32,
            whisper_attn_decode_vec64_f32,
            im2col_f32,
            rms_norm_rope_heads_f32,
            #[cfg(feature = "diar")]
            rope_heads_inplace_f32,
            #[cfg(feature = "diar")]
            split_qkv_rows_f32,
            rms_norm_mrope_heads_f32,
            rms_norm_heads_no_scale_f32,
            causal_attention_prefill_f32,
            causal_attention_prefill_mid_f32,
            causal_attention_prefill_long_f32,
            causal_attention_prefill_long_d512_f32,
            windowed_attention_prefill_f32,
            windowed_attention_prefill_mid_f32,
            windowed_attention_prefill_long_f32,
            attention_prefill_sink_f32,
            attention_prefill_sink_bf16,
            causal_attention_prefill_batch_long_d128_f32,
            causal_attention_prefill_batch_long_d256_f32,
            causal_attention_prefill_batch_gqa8x4_d256_f32,
            causal_attention_prefill_steel_d256_f32,
            attention_prefill_steel_sink_d128_f32,
            attention_prefill_steel_sink_d128_kv_bf16,
            prefill_kv_bf16_store_sinks: crate::runtime_flags::flint_prefill_kv_bf16_store_enabled(
            ),
            prefill_sink_steel: crate::runtime_flags::flint_prefill_steel_enabled(),
            qmm_na_u4_min_dim: QMM_NA_U4_DEFAULT_MIN_DIM,
            qmm_na_u4_x4: false,
            qmm_na_u4_x3_weights: Vec::new(),
            prefill_window_kv: crate::runtime_flags::flint_window_kv_enabled(),
            causal_attention_prefill_nax_d128,
            causal_attention_prefill_steel_nax_d256,
            attention_prefill_nax_sink_d128,
            attention_prefill_nax_sink_d128_window,
            prefill_kv_bf16_mirror: crate::runtime_flags::prefill_kv_bf16_mirror_enabled(),
            prefill_kv_bf16_store_min_rows: (crate::runtime_flags::prefill_kv_bf16_store_enabled()
                && crate::runtime_flags::kv_bf16_dense_by_default())
            .then(crate::runtime_flags::kv_bf16_greedy_min_tokens),
            noncausal_attention_prefill_f32,
            decision_attention_nax,
            steel_attention_f32_bq32_bk32_bd64,
            add_rms_norm_row_f32,
            topk_softmax_f32,
            topk_softmax_wide_f32,
            #[cfg(test)]
            topk_softmax_forced_f32,
            topk_sigmoid_f32,
            topk_sigmoid_rows_f32,
            topk_softmax_serial_f32,
            topk8_softmax_256_f32,
            topk8_softmax_256_rows_f32,
            topk_softmax_rows_f32,
            sample_gumbel_blocks_f32,
            sample_topk_blocks_f32,
            sample_topk_finalize_f32,
            sample_topk_scan_blocks_f32,
            sample_topk_scan_finalize_f32,
            argmax_blocks_f32,
            argmax_finalize_f32,
            talker_greedy_argmax_f32,
            f32_to_bf16,
            dequant_u5_to_bf16_t_gs64,
            dequant_u6_to_bf16_t_gs64,
            dequant_u8_to_bf16_t_gs64,
            na_gemm_bf16,
            na_gemm_bf16_nt,
            na_gemm_bf16_bn128,
            gated_delta_nax_hk16_hv32,
            gated_delta_nax_hk16_hv48,
            na_gemm_coop_qb,
            na_gemm_coop_qb_gs128,
            na_gemm_coop_qb_tiled,
            na_gemm_coop_qb_tiled_gs128,
            qwen4_u8_tiled,
            qwen4_u8_reduce,
            na_gemm_coop_qb_tiled_u4,
            na_gemm_coop_qb_tiled_u3,
            na_gemm_coop_qb_tiled_u5,
            na_gemm_coop_qb_tiled_u6,
            na_gemm_coop_qb_tiled_u4_x3,
            na_gemm_coop_qb_tiled_u4_x4,
            na_gemm_bf16_nt_tiled_x2,
            na_gemm_bf16_nt_tiled_x2_maskn,
            na_gemm_bf16_nt_bn128,
            na_gemm_bf16_nt_gate_up_swiglu,
            na_gemm_skinny_u4,
            na_gemm_skinny_u4_x3,
            na_gemm_skinny_u4_x2,
            na_gemm_skinny_u3_x2,
            na_gemm_skinny_u2_x2,
            na_gemm_coop_qb_tiled_u4_align64,
            na_gemm_coop_qb_tiled_u4_gate_up_swiglu,
            #[cfg(test)]
            na_gemm_coop_qb_grouped,
            na_gemm_coop_qb_grouped_gather,
            na_library,
            moe_seg: OnceLock::new(),
            na_grouped_relu2: OnceLock::new(),
            na_grouped_relu2_precise: OnceLock::new(),
            na_gemm_coop_qb_grouped_gate_up_swiglu,
            na_gemm_coop_qb_grouped_gate_up_swiglu_u4,
            na_gemm_coop_qb_grouped_scatter,
            na_gemm_coop_qb_grouped_scatter_u4,
            na_gemm_coop_qb_grouped_gate_up_swiglu_u4_tiled,
            na_gemm_coop_qb_grouped_scatter_u4_tiled,
            moe_g_fill_u32,
            moe_g_histogram,
            moe_g_offsets,
            moe_g_perm,
            weight_buffers: Mutex::new(HashMap::new()),
            bf16_rhs_t_cache: Mutex::new(HashMap::new()),
            scratch_buffers: Mutex::new(ScratchBufferCache::default()),
            moe_stacks: Mutex::new(HashMap::new()),
            concat_buffers: Mutex::new(HashMap::new()),
            library: library.clone(),
            micro_library: Mutex::new(None),
            micro_fast_library: Mutex::new(None),
            na_exact_library: Mutex::new(None),
            qmvt_pipelines: Mutex::new(HashMap::new()),
            preserve_weight_caches: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            scratch_releases: std::sync::atomic::AtomicUsize::new(0),
        })
    }
}

#[cfg(test)]
mod compile_options_tests {
    use super::compile_options;
    use crate::metal_backend::with_metal_fast_math_override;

    #[test]
    fn shared_u8_compilation_is_optional() {
        use super::optional_shared_u8;
        use crate::runtime_flags::metal_flags::with_moe_shared_u8;

        let standard = crate::KernelProfile::without_overrides(std::path::Path::new("default"));
        let mut alternate = standard;
        alternate.qmv_u8_tg128 = true;
        let mut attempts = 0;
        let mut fail = || {
            attempts += 1;
            Err::<(), _>(crate::InferError::Metal("shared u8 test failure".into()))
        };
        with_moe_shared_u8(false, || {
            assert!(optional_shared_u8(standard, true, true, &mut fail).is_none());
        });
        with_moe_shared_u8(true, || {
            for flash_next in [false, true] {
                assert!(optional_shared_u8(standard, flash_next, false, &mut fail).is_none());
                assert!(optional_shared_u8(alternate, flash_next, true, &mut fail).is_none());
            }
            assert!(optional_shared_u8(standard, true, true, &mut fail).is_none());
            let compiled = optional_shared_u8(standard, false, true, || Ok(42));
            assert_eq!(compiled, Some(42));
        });
        assert_eq!(attempts, 1);
    }

    #[test]
    fn fast_math_override_preserves_precise_kernels_and_restores() {
        with_metal_fast_math_override(true, || {
            assert!(compile_options(true).is_fast_math_enabled());
            assert!(!compile_options(false).is_fast_math_enabled());
            with_metal_fast_math_override(false, || {
                assert!(!compile_options(true).is_fast_math_enabled());
                assert!(!compile_options(false).is_fast_math_enabled());
            });
            assert!(compile_options(true).is_fast_math_enabled());
            let failed = std::panic::catch_unwind(|| {
                with_metal_fast_math_override(false, || {
                    panic!("restore-after-panic test");
                });
            });
            assert!(failed.is_err());
            assert!(compile_options(true).is_fast_math_enabled());
            // The parent checks while the child's override is active:
            // global storage, not thread-local, would make this test fail.
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let child_barrier = std::sync::Arc::clone(&barrier);
            let child = std::thread::spawn(move || {
                with_metal_fast_math_override(false, || {
                    let child_fast = compile_options(true).is_fast_math_enabled();
                    child_barrier.wait();
                    child_barrier.wait();
                    assert!(!child_fast);
                });
            });
            barrier.wait();
            let parent_fast = compile_options(true).is_fast_math_enabled();
            barrier.wait();
            child.join().expect("invariant: test thread finished");
            assert!(parent_fast);
            assert!(compile_options(true).is_fast_math_enabled());
        });
    }
}
