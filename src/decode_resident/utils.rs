//! CPU helpers for the shared resident buffers.

use super::*;
use crate::metal_backend::SharedRows;
use crate::runtime_flags::{env_flag, env_flag_value};
use rayon::prelude::*;

/// Size of the blocks converted in parallel into a shared bf16 buffer.
const PARALLEL_COPY_CHUNK: usize = 1 << 16;

/// Writes `data` into the f32 buffer `tensor` starting at element `offset`.
///
/// Used for the resident KV append (reserve R3: in decode, a CPU write into a
/// `StorageModeShared` buffer BEFORE `commit` is visible to the GPU, no
/// hazard). Bounded by `tensor.len()`.
///
/// # Errors
///
/// Returns an error if `tensor` is not f32 or if `offset + data.len()`
/// exceeds the logical length of the buffer.
#[allow(
    unsafe_code,
    reason = "write to a StorageModeShared MTLBuffer at an offset before commit"
)]
pub(super) fn write_f32_at(tensor: &GpuTensor, offset: usize, data: &[f32]) -> Result<()> {
    if tensor.element() != GpuElement::F32 {
        return Err(InferError::Metal(
            "write_f32_at on a non-f32 buffer".to_string(),
        ));
    }
    let end = offset
        .checked_add(data.len())
        .ok_or_else(|| InferError::Metal("write_f32_at: offset overflows".to_string()))?;
    if end > tensor.len() {
        return Err(InferError::Metal(format!(
            "write_f32_at out of capacity: offset({offset})+len({}) > {}",
            data.len(),
            tensor.len()
        )));
    }
    if data.is_empty() {
        return Ok(());
    }
    // SAFETY: the shared range is initialized, exclusive before commit and
    // distinct from `data`. SharedRows checks the size and alignment of the Pod
    // elements.
    unsafe {
        SharedRows::<f32>::with_mut_slice(tensor.buffer(), offset, data.len(), |out| {
            out.copy_from_slice(data);
        })?;
    }
    #[cfg(feature = "devtools")]
    crate::runtime_flags::pairwise::record_io(true, std::mem::size_of_val(data));
    Ok(())
}

/// Reads back `count` elements of buffer `tensor` starting at element `offset`,
/// as f32 (bf16 widened without rounding), after the command buffer that wrote
/// it has finished. Used to bring the K/V rows appended by a row kernel back
/// to the CPU cache.
///
/// # Errors
///
/// Returns an error if `tensor` is u32 or if `offset + count` exceeds its
/// logical length.
#[allow(
    unsafe_code,
    reason = "read of a StorageModeShared MTLBuffer at an offset after wait_until_completed"
)]
pub(super) fn read_f32_at(tensor: &GpuTensor, offset: usize, count: usize) -> Result<Vec<f32>> {
    let end = offset
        .checked_add(count)
        .ok_or_else(|| InferError::Metal("read_f32_at: offset overflows".to_string()))?;
    if end > tensor.len() {
        return Err(InferError::Metal(format!(
            "read_f32_at out of capacity: offset({offset})+count({count}) > {}",
            tensor.len()
        )));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0_f32; count];
    match tensor.element() {
        GpuElement::F32 => {
            // SAFETY: GPU writes have finished, the range is initialized and frozen
            // during the copy. SharedRows checks bounds and Pod alignment.
            let source = unsafe { SharedRows::<f32>::borrow(tensor.buffer(), offset, count)? };
            out.copy_from_slice(source);
        }
        GpuElement::Bf16 => {
            // SAFETY: same lifetime guarantees as the f32 case, with Pod bf16
            // bits whose size and alignment SharedRows checks.
            let source = unsafe { SharedRows::<u16>::borrow(tensor.buffer(), offset, count)? };
            for (value, &bits) in out.iter_mut().zip(source) {
                *value = f32::from_bits(u32::from(bits) << 16);
            }
        }
        GpuElement::U32 | GpuElement::U8 => {
            return Err(InferError::Metal(format!(
                "read_f32_at on an invalid {:?} buffer",
                tensor.element()
            )));
        }
    }
    #[cfg(feature = "devtools")]
    crate::runtime_flags::pairwise::record_io(false, std::mem::size_of_val(out.as_slice()));
    Ok(out)
}

fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Writes `data` into the bf16 buffer `tensor` starting at element `offset`.
///
/// The input stays f32 (roped K/V from the prefill or decode path), but the
/// resident storage is rounded to bf16 round-to-nearest-even like the Metal
/// bf16 uploads.
///
/// # Errors
///
/// Returns an error if `tensor` is not bf16 or if `offset + data.len()`
/// exceeds the logical length of the buffer.
#[allow(
    unsafe_code,
    reason = "write to a StorageModeShared MTLBuffer at an offset before commit"
)]
pub(super) fn write_f32_as_bf16_at(tensor: &GpuTensor, offset: usize, data: &[f32]) -> Result<()> {
    if tensor.element() != GpuElement::Bf16 {
        return Err(InferError::Metal(
            "write_f32_as_bf16_at on a non-bf16 buffer".to_string(),
        ));
    }
    let end = offset
        .checked_add(data.len())
        .ok_or_else(|| InferError::Metal("write_f32_as_bf16_at: offset overflows".to_string()))?;
    if end > tensor.len() {
        return Err(InferError::Metal(format!(
            "write_f32_as_bf16_at out of capacity: offset({offset})+len({}) > {}",
            data.len(),
            tensor.len()
        )));
    }
    if data.is_empty() {
        return Ok(());
    }
    // SAFETY: the shared bf16 range is initialized and exclusive before commit.
    // SharedRows checks size and alignment, and the callback finishes before
    // the GPU.
    unsafe {
        SharedRows::<u16>::with_mut_slice(tensor.buffer(), offset, data.len(), |out| {
            write_bf16_bits(out, data);
        })?;
    }
    #[cfg(feature = "devtools")]
    crate::runtime_flags::pairwise::record_io(true, data.len() * 2);
    Ok(())
}

// Per-element independent conversion: the parallel blocks keep the KV
// seeding throughput without allocating an intermediate copy.
fn write_bf16_bits(out: &mut [u16], data: &[f32]) {
    out.par_chunks_mut(PARALLEL_COPY_CHUNK)
        .zip(data.par_chunks(PARALLEL_COPY_CHUNK))
        .for_each(|(out, data)| {
            for (out, value) in out.iter_mut().zip(data) {
                *out = f32_to_bf16_bits(*value);
            }
        });
}

/// Writes `data` into the u32 buffer `tensor` starting at element `offset`.
///
/// # Errors
///
/// Returns an error if `tensor` is not u32 or if `offset + data.len()`
/// exceeds the logical length of the buffer.
#[allow(
    unsafe_code,
    reason = "write to a StorageModeShared MTLBuffer at an offset before commit"
)]
pub(super) fn write_u32_at(tensor: &GpuTensor, offset: usize, data: &[u32]) -> Result<()> {
    if tensor.element() != GpuElement::U32 {
        return Err(InferError::Metal(
            "write_u32_at on a non-u32 buffer".to_string(),
        ));
    }
    let end = offset
        .checked_add(data.len())
        .ok_or_else(|| InferError::Metal("write_u32_at: offset overflows".to_string()))?;
    if end > tensor.len() {
        return Err(InferError::Metal(format!(
            "write_u32_at out of capacity: offset({offset})+len({}) > {}",
            data.len(),
            tensor.len()
        )));
    }
    if data.is_empty() {
        return Ok(());
    }
    // SAFETY: the shared range is initialized, exclusive before commit and
    // distinct from `data`. SharedRows checks the size and alignment of the Pod
    // elements.
    unsafe {
        SharedRows::<u32>::with_mut_slice(tensor.buffer(), offset, data.len(), |out| {
            out.copy_from_slice(data);
        })?;
    }
    #[cfg(feature = "devtools")]
    crate::runtime_flags::pairwise::record_io(true, std::mem::size_of_val(data));
    Ok(())
}

/// **GPU-resident** full-attn KV cache of ONE layer (10 layers on Qwen3.6).
///
/// Behind the resident decode flag, replaces the append-only CPU `Vec<f32>`
/// (`decoder.rs` `LayerKvCache.keys/values`) and the CPU attention
/// (`cached_attention_one`). The `keys`/`values` buffers are **persistent**
/// (allocated once via [`DecodeResidentState::persistent`], capacity bounded by
/// `prefill_len + max_new_tokens`) and stay GPU-resident between tokens.
///
/// **Not cloneable** (Codex reserve D): a GPU-resident state is tied to a
/// session. The `Clone` of the enclosing cache must reset it to `None` (drop of the
pub(super) fn byte_offset_f32(elements: usize, label: &'static str) -> Result<u64> {
    let bytes = elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| InferError::Dimension(format!("{label} overflows")))?;
    u64::try_from(bytes).map_err(|_| InferError::Dimension(format!("{label} out of u64 range")))
}

pub(super) fn byte_offset(
    elements: usize,
    element: GpuElement,
    label: &'static str,
) -> Result<u64> {
    let bytes = elements
        .checked_mul(element.byte_size())
        .ok_or_else(|| InferError::Dimension(format!("{label} overflows")))?;
    u64::try_from(bytes).map_err(|_| InferError::Dimension(format!("{label} out of u64 range")))
}

pub(super) fn flash_sdpa_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FLASH_SDPA", true))
}

/// Resolves the dtype of the resident full-attn KV according to the C1B product policy.
///
/// An explicit `SARAGOSSA_RUST_KV_BF16` (0/1) always wins. Otherwise
/// `default_bf16`, chosen by the caller (`resident_kv_bf16`: sampled generation
/// or long prompt; `false` for arenas whose rows are read back to the CPU).
///
/// Rationale: bf16 halves the KV bandwidth (long-context decode
/// +12 % @32k → 89.8 tok/s) for a
// NOTE: the "beats mlx 88.1" comparison was removed on 2026-07-22. The margin
// (+1.9 %) is far below the machine's measurement noise (7-16 % range on a
// single run), and the mlx reference itself varied by 12 % between readings.
// The +12 % from bf16 is still supported (monotonic dose-response +
// independent replication). It is the ranking against mlx that was not.
/// **near-tie** perturbation (0.03 median logit ≪ the model's 4.5-6.0 margin;
/// byte-identical at 30k), drowned by the sampling noise at T > 0.
fn kv_bf16_for(default_bf16: bool) -> bool {
    resolve_kv_bf16(kv_bf16_env_override(), default_bf16)
}

/// Resolves the format of the resident full-attn KV: the single decision point.
/// f32/bf16 according to [`kv_bf16_for`] (`SARAGOSSA_RUST_KV_BF16=0` keeps f32),
/// then, if bf16, the format of `SARAGOSSA_RUST_KV_QUANT` (bf16 by default).
/// The layer's capabilities are checked afterwards ([`kv_quant_refusal`]).
pub(super) fn kv_format_for(default_bf16: bool) -> KvFormat {
    #[cfg(test)]
    if let Some(format) = KV_FORMAT_OVERRIDE.with(Cell::get) {
        return format;
    }
    resolve_kv_format(
        kv_bf16_for(default_bf16),
        crate::runtime_flags::kv_quant_format(),
    )
}

#[cfg(test)]
thread_local! {
    static KV_FORMAT_OVERRIDE: Cell<Option<KvFormat>> = const { Cell::new(None) };
}

/// Test: forces the format returned by [`kv_format_for`] during `run`, on this
/// thread. The flags are frozen by `OnceLock`: without this lever, one process
/// cannot compare two formats. The capability fallbacks (`kv_quant_refusal`,
/// sliding windows) still apply.
#[cfg(test)]
pub(crate) fn with_kv_format_override<R>(format: KvFormat, run: impl FnOnce() -> R) -> R {
    let previous = KV_FORMAT_OVERRIDE.with(|cell| cell.replace(Some(format)));
    let result = run();
    KV_FORMAT_OVERRIDE.with(|cell| cell.set(previous));
    result
}

/// Combines the resolved dtype and the requested quantized format: only a bf16
/// KV is quantized, so exact f32 arenas stay f32.
fn resolve_kv_format(bf16: bool, quant: KvFormat) -> KvFormat {
    match (bf16, quant) {
        (false, _) => KvFormat::F32,
        (true, KvFormat::F32 | KvFormat::Bf16) => KvFormat::Bf16,
        (true, quant @ (KvFormat::Q8 | KvFormat::K8V4 | KvFormat::Q4)) => quant,
    }
}

/// Reason a layer cannot carry a quantized KV, `None` if it can. Only the
/// d128/d256 split-K 2-pass reads the quantized KV. It assumes a real GQA (like
/// its dense trigger), and the flash/2-pass kill-switches request the dense
/// reference kernels.
pub(super) fn kv_quant_refusal(
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    flash: bool,
    two_pass: bool,
) -> Option<&'static str> {
    if !matches!(head_dim, 128 | 256) {
        Some("head_dim not 128/256")
    } else if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) || q_heads / kv_heads < 2 {
        Some("GQA 1 or invalid")
    } else if q_heads / kv_heads > 32 {
        // The 2-pass launches 32 threads per Q head of the group: beyond 32 heads
        // per KV head, the threadgroup would exceed 1024 threads.
        Some("GQA > 32")
    } else if !flash {
        Some("SARAGOSSA_RUST_FLASH_SDPA=0")
    } else if !two_pass {
        Some("SARAGOSSA_RUST_SDPA_2PASS=0")
    } else {
        None
    }
}

/// Combines the explicit override and the default: the override always wins.
fn resolve_kv_bf16(env_override: Option<bool>, default_bf16: bool) -> bool {
    env_override.unwrap_or(default_bf16)
}

/// Does an arena whose default is bf16 (long prompt) stay dense bf16, neither
/// forced to f32 nor quantized? Condition for the prefill K/V stored as bf16.
pub(crate) fn kv_bf16_dense_by_default() -> bool {
    kv_bf16_dense(true)
}

/// Will the arena of a KV with default `default_bf16` be dense bf16, the only
/// format that adopts a prefill's buffers?
pub(crate) fn kv_bf16_dense(default_bf16: bool) -> bool {
    kv_format_for(default_bf16) == KvFormat::Bf16
}

/// K/V format a full-attn arena allocates: `full_attention` (`dense` false,
/// bf16 fallback if quantized attention rejects the geometry) or
/// `full_attention_dense` (`dense` true, never quantized).
pub(crate) fn resident_kv_format(
    default_bf16: bool,
    dense: bool,
    (q_heads, kv_heads, head_dim): (usize, usize, usize),
) -> KvFormat {
    match kv_format_for(default_bf16) {
        KvFormat::F32 => KvFormat::F32,
        format if format.is_quantized() && dense => KvFormat::Bf16,
        format
            if format.is_quantized()
                && kv_quant_refusal(
                    q_heads,
                    kv_heads,
                    head_dim,
                    flash_sdpa_enabled(),
                    sdpa_2pass_enabled(),
                )
                .is_some() =>
        {
            KvFormat::Bf16
        }
        format => format,
    }
}

/// K/V bytes actually allocated by an arena of `rows` rows in the
/// [`resident_kv_format`] format (codes, scales and biases included for a
/// quantized KV); `None` if the size overflows or does not fill whole groups.
pub(crate) fn resident_kv_bytes(
    default_bf16: bool,
    dense: bool,
    heads: (usize, usize, usize),
    rows: usize,
) -> Option<u64> {
    let cells = rows.checked_mul(heads.1.checked_mul(heads.2)?)?;
    let bytes = resident_kv_format(default_bf16, dense, heads).pair_bytes(cells)?;
    u64::try_from(bytes).ok()
}

/// Bytes per value of the resident KV with default `default_bf16`, resolved
/// format (overrides included). A quantized format is counted as bf16, an
/// upper bound on its codes and scales.
pub(crate) fn kv_element_bytes(default_bf16: bool) -> usize {
    match kv_format_for(default_bf16) {
        KvFormat::F32 => std::mem::size_of::<f32>(),
        KvFormat::Bf16 | KvFormat::Q8 | KvFormat::K8V4 | KvFormat::Q4 => std::mem::size_of::<u16>(),
    }
}

/// Explicit override of `SARAGOSSA_RUST_KV_BF16` (read once), see [`kv_bf16_for`].
fn kv_bf16_env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_KV_BF16")
            .as_deref()
            .and_then(parse_kv_bf16_override)
    })
}

/// Parses an env value into a tri-state override: `Some(true)` for 1/true/on,
/// `Some(false)` for 0/false/off (case-insensitive, whitespace ignored),
/// `None` otherwise (→ default driven by the temperature).
fn parse_kv_bf16_override(value: &str) -> Option<bool> {
    env_flag_value(value)
}

/// Rounds `value` to bf16 precision while staying represented as f32.
///
/// C1B diagnostic (not for production): simulates "K only" or "V only" in
/// bf16 without a bf16 buffer or kernel. The bf16-rounded value is written
/// into the existing f32 buffer (the f32 kernel reads it back unchanged).
/// Numerically equal to real bf16 storage (the kernel upcasts `bfloat`→`float`).
pub(super) fn bf16_round_f32(value: f32) -> f32 {
    f32::from_bits(u32::from(f32_to_bf16_bits(value)) << 16)
}

pub(super) use crate::runtime_flags::{kv_bf16_sim_konly, kv_bf16_sim_vonly};

/// Enables the decode SDPA **2-pass split-K** (GQA dedup + L1 tiles) beyond
/// `sdpa_2pass_min_len()` KV rows. Default ON; kill-switch `SARAGOSSA_RUST_SDPA_2PASS=0`.
/// Fused row-wise full-attn path (RoPE, KV append and attention of the `rows`
/// rows of a verification, one dispatch each, see `rows.rs`). Default ON;
/// `SARAGOSSA_RUST_FULL_ROWS_FUSED=0` replays the per-row loop.
pub(super) fn full_rows_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_FULL_ROWS_FUSED", true))
}

pub(super) fn sdpa_2pass_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("SARAGOSSA_RUST_SDPA_2PASS", true))
}

/// Minimum KV length to switch to the 2-pass.
///
/// Default 2048 (tuning decision 2026-07-03, D-30B): below this threshold the
/// single-pass flash is faster, with fewer dispatches and no partials
/// scratch. Override: `SARAGOSSA_RUST_SDPA_2PASS_MIN_LEN`.
pub(super) fn sdpa_2pass_min_len() -> usize {
    static LEN: OnceLock<usize> = OnceLock::new();
    *LEN.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_SDPA_2PASS_MIN_LEN")
            .and_then(|value| value.parse().ok())
            .unwrap_or(2048)
    })
}

/// KV keys per split-K block (pass 1). Override: `SARAGOSSA_RUST_SDPA_2PASS_KEYS_PER_BLOCK`.
fn sdpa_2pass_keys_per_block() -> usize {
    static KEYS: OnceLock<usize> = OnceLock::new();
    *KEYS.get_or_init(|| {
        crate::runtime_flags::env_var("SARAGOSSA_RUST_SDPA_2PASS_KEYS_PER_BLOCK")
            .and_then(|value| value.parse().ok())
            .filter(|keys| *keys > 0)
            .unwrap_or(128)
    })
}

/// Number of split-K blocks for the 2-pass SDPA: a multiple of 32 (required by
/// the pass-2 reduction `blocks/32`), ≈ `len/128`, bounded to `[32, 1024]`.
pub(super) fn sdpa_2pass_blocks(len: usize) -> usize {
    let raw = (len / sdpa_2pass_keys_per_block()).max(1);
    let rounded = raw.div_ceil(32) * 32;
    rounded.clamp(32, 1024)
}

#[cfg(test)]
mod kv_bf16_resolution_tests {
    use super::{kv_quant_refusal, parse_kv_bf16_override, resolve_kv_bf16, resolve_kv_format};
    use crate::decode_resident::KvFormat;
    use crate::runtime_flags::parse_kv_quant;

    #[test]
    fn parse_reconnait_les_formes_explicites() {
        for on in ["1", "true", "TRUE", "on", "On", " 1 "] {
            assert_eq!(parse_kv_bf16_override(on), Some(true), "{on:?} -> true");
        }
        for off in ["0", "false", "FALSE", "off", "Off", " 0 "] {
            assert_eq!(parse_kv_bf16_override(off), Some(false), "{off:?} -> false");
        }
        for none in ["", "2", "bf16", "yes", "no"] {
            assert_eq!(parse_kv_bf16_override(none), None, "{none:?} -> None");
        }
    }

    #[test]
    fn precedence_env_explicite_puis_defaut() {
        // An explicit override always wins, whatever the default.
        assert!(
            resolve_kv_bf16(Some(true), false),
            "env=1 + default f32 -> bf16"
        );
        assert!(
            !resolve_kv_bf16(Some(false), true),
            "env=0 + default bf16 -> f32"
        );
        assert!(resolve_kv_bf16(None, true), "default bf16");
        assert!(!resolve_kv_bf16(None, false), "default f32");
    }

    #[test]
    fn table_de_verite_du_format_kv() {
        // (SARAGOSSA_RUST_KV_BF16, caller default, SARAGOSSA_RUST_KV_QUANT) → format.
        let cases = [
            // Exact f32 arenas (short greedy, extension, TTS, CPU DFlash loop):
            // never quantized.
            (None, false, KvFormat::Q8, KvFormat::F32),
            (None, false, KvFormat::Bf16, KvFormat::F32),
            // KV_QUANT default: bf16 unchanged.
            (None, true, KvFormat::Bf16, KvFormat::Bf16),
            (None, true, KvFormat::Q8, KvFormat::Q8),
            (None, true, KvFormat::K8V4, KvFormat::K8V4),
            (None, true, KvFormat::Q4, KvFormat::Q4),
            // KV_BF16=0 keeps f32 first; KV_BF16=1 extends quantization.
            (Some(false), true, KvFormat::Q4, KvFormat::F32),
            (Some(true), false, KvFormat::Q8, KvFormat::Q8),
            (Some(true), false, KvFormat::Bf16, KvFormat::Bf16),
        ];
        for (bf16_override, default_bf16, quant, expected) in cases {
            assert_eq!(
                resolve_kv_format(resolve_kv_bf16(bf16_override, default_bf16), quant),
                expected,
                "KV_BF16={bf16_override:?} default={default_bf16} KV_QUANT={quant:?}"
            );
        }
        for (value, expected) in [
            ("bf16", Some(KvFormat::Bf16)),
            ("8", Some(KvFormat::Q8)),
            (" Q8 ", Some(KvFormat::Q8)),
            ("k8v4", Some(KvFormat::K8V4)),
            ("K8V4", Some(KvFormat::K8V4)),
            ("4", Some(KvFormat::Q4)),
            ("q4", Some(KvFormat::Q4)),
            ("", None),
            ("f32", None),
            ("16", None),
        ] {
            assert_eq!(parse_kv_quant(value), expected, "{value:?}");
        }
        // Layer capabilities: bf16 fallback outside the d128/d256 2-pass with real GQA.
        assert_eq!(kv_quant_refusal(16, 2, 256, true, true), None);
        assert_eq!(kv_quant_refusal(16, 4, 128, true, true), None);
        assert!(kv_quant_refusal(16, 2, 512, true, true).is_some());
        assert!(kv_quant_refusal(16, 16, 128, true, true).is_some());
        assert!(
            kv_quant_refusal(64, 1, 128, true, true).is_some(),
            "GQA > 32"
        );
        assert_eq!(kv_quant_refusal(32, 1, 128, true, true), None);
        assert!(kv_quant_refusal(16, 0, 128, true, true).is_some());
        assert!(kv_quant_refusal(16, 2, 256, false, true).is_some());
        assert!(kv_quant_refusal(16, 2, 256, true, false).is_some());
    }
}

#[cfg(test)]
mod shared_rows_tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal device"]
    fn resident_accesses_preserve_values_and_logical_bounds() -> Result<()> {
        let device = Device::system_default()
            .ok_or_else(|| InferError::Metal("Metal device missing".to_string()))?;
        let tensor = |element| {
            GpuTensor::adopt(
                device.new_buffer(64, MTLResourceOptions::StorageModeShared),
                8,
                element,
            )
        };
        let f32_tensor = tensor(GpuElement::F32)?;
        let bits = [0x8000_0000, 0x7fc0_0123, 0x3f81_8000];
        write_f32_at(&f32_tensor, 2, &bits.map(f32::from_bits))?;
        assert_eq!(
            read_f32_at(&f32_tensor, 2, 3)?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            bits
        );
        let bf16_tensor = tensor(GpuElement::Bf16)?;
        write_f32_as_bf16_at(&bf16_tensor, 1, &bits.map(f32::from_bits))?;
        assert_eq!(
            read_f32_at(&bf16_tensor, 1, 3)?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            [0x8000_0000, 0x7fc0_0000, 0x3f82_0000]
        );
        let u32_tensor = tensor(GpuElement::U32)?;
        write_u32_at(&u32_tensor, 2, &bits)?;
        assert_eq!(
            crate::metal_backend::read_u32_buffer(u32_tensor.buffer(), 5)?[2..],
            bits
        );
        assert!(write_f32_at(&bf16_tensor, 0, &[1.0]).is_err());
        assert!(write_f32_as_bf16_at(&f32_tensor, 0, &[1.0]).is_err());
        assert!(write_u32_at(&f32_tensor, 0, &[1]).is_err());
        assert!(read_f32_at(&u32_tensor, 0, 1).is_err());
        assert!(read_f32_at(&tensor(GpuElement::U8)?, 0, 1).is_err());
        assert!(write_f32_at(&f32_tensor, 8, &[1.0]).is_err());
        assert!(write_f32_as_bf16_at(&bf16_tensor, 8, &[1.0]).is_err());
        assert!(write_u32_at(&u32_tensor, 8, &[1]).is_err());
        assert!(read_f32_at(&f32_tensor, 8, 1).is_err());
        assert!(read_f32_at(&f32_tensor, usize::MAX, 1).is_err());
        write_f32_at(&f32_tensor, 8, &[])?;
        assert!(read_f32_at(&f32_tensor, 8, 0)?.is_empty());
        Ok(())
    }

    #[test]
    fn bf16_conversion_preserves_exact_bits_across_chunks() {
        // Signed zeros, RNE even/odd ties, infinities and NaN payload.
        let inputs = [
            0,
            0x8000_0000,
            0x3f80_8000,
            0x3f81_8000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_1234,
        ];
        let expected = [0, 0x8000, 0x3f80, 0x3f82, 0x7f80, 0xff80, 0x7fc0];
        let data: Vec<f32> = (0..PARALLEL_COPY_CHUNK + 17)
            .map(|i| f32::from_bits(inputs[i % inputs.len()]))
            .collect();
        let mut out = vec![0xffff; data.len()];
        write_bf16_bits(&mut out, &data);
        for (i, bits) in out.into_iter().enumerate() {
            assert_eq!(bits, expected[i % expected.len()], "element {i}");
        }
    }
}
