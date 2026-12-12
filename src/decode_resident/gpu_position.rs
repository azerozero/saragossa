//! GPU-read positions for RoPE, KV append and SDPA decode.
//!
//! Contract: `ctrl[slot]` (u32) holds the position `P` of row 0 at the moment
//! the GPU runs the layer. Row `row` is rotated at `P + row + rope_delta`,
//! written into the KV at `P + row` and attends over `P + row + 1` rows. The
//! host `len` of the KV is neither read nor modified: the caller resyncs it
//! once after the block (`FullAttentionMetalState::truncate(final_position)`).
//!
//! `max_position` is a host bound on `ctrl[slot]` over the whole block. It
//! sizes the capacity (`max_position + rows <= capacity`, checked before any
//! dispatch) and the 2-pass grid; the GPU also clamps `ctrl[slot]` to
//! `max_position` (no write beyond capacity if the contract is violated).
//!
//! The existing SDPA/RoPE kernels are reused as is: their `constant uint4`
//! `dims` are bound to a GPU-written buffer (`gpu_position_params`) instead
//! of `set_bytes`. Only the append needs a dedicated kernel
//! (`copy_at_position_f32`), its binding offset being fixed by the CPU.
//!
//! Explicit restrictions (otherwise fall back to the parent path): f32 KV, no
//! sliding window (`window_start == 0`), `rows <= GPU_POSITION_MAX_ROWS`.

use super::kernels::compile_kernel;
use super::utils::sdpa_2pass_blocks;
use super::*;

/// Maximum rows per layer (templates passed by `set_bytes` are <= 4 KB).
pub(crate) const GPU_POSITION_MAX_ROWS: usize = 16;
/// Parameter entries per row: RoPE q, RoPE k, SDPA, SDPA 2-pass.
const ENTRIES_PER_ROW: usize = 4;
/// Stride of one entry in u32 (256 bytes: alignment of `constant` offsets).
const PARAM_STRIDE_U32: usize = 64;
const PARAM_STRIDE_BYTES: u64 = (PARAM_STRIDE_U32 * 4) as u64;
/// `lane` value that leaves the template unchanged.
const NO_LANE: u32 = 4;

const GPU_POSITION_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct GpuPositionTemplate {
    uint4 base;
    uint4 meta; // x = replaced component, y = addend, z = max value
};

kernel void gpu_position_params(
    device const uint* ctrl [[buffer(0)]],
    constant GpuPositionTemplate* templates [[buffer(1)]],
    device uint* params [[buffer(2)]],
    constant uint2& cfg [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= cfg.y) { return; }
    const GpuPositionTemplate t = templates[i];
    uint4 v = t.base;
    if (t.meta.x < 4u) {
        const uint token_position = min(ctrl[cfg.x], t.meta.z - t.meta.y) + t.meta.y;
        // w is a signed delta, zero for SDPA; only RoPE carries it.
        v[t.meta.x] = uint(max(0L, long(token_position) + long(as_type<int>(t.meta.w))));
    }
    device uint4* dst = (device uint4*)(params + i * 64u);
    *dst = v;
}

kernel void copy_at_position_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint4& p [[buffer(2)]], // n, slot, row, max_position
    device const uint* ctrl [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.x) { return; }
    const uint position = min(ctrl[p.y], p.w) + p.z;
    output[position * p.x + i] = input[i];
}
"#;

/// GPU position of a block: `ctrl[slot]` is the position of row 0.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuPosition<'a> {
    pub ctrl: &'a BufferRef,
    pub slot: usize,
    pub max_position: usize,
    pub rope_delta: i32,
}

/// `constant uint4` parameter: host bytes or GPU buffer.
#[derive(Clone, Copy)]
pub(super) enum U32x4Param<'a> {
    Bytes([u32; 4]),
    Buffer(&'a BufferRef, u64),
}

impl U32x4Param<'_> {
    pub(super) fn bind(&self, encoder: &ComputeCommandEncoderRef, index: u64) {
        match self {
            Self::Bytes(values) => encoder.set_bytes(
                index,
                std::mem::size_of::<[u32; 4]>() as u64,
                values.as_ptr().cast::<c_void>(),
            ),
            Self::Buffer(buffer, offset) => encoder.set_buffer(index, Some(buffer), *offset),
        }
    }
}

pub(super) fn to_u32(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| InferError::Dimension(format!("{label} outside u32")))
}

/// Host RoPE `dims` `[heads, head_dim, rope_dims, position]` (legacy path).
///
/// # Errors
///
/// Returns an error if a value overflows `u32`.
pub(super) fn rope_dims_param(
    num_heads: usize,
    head_dim: usize,
    rope_dims: usize,
    position: usize,
) -> Result<U32x4Param<'static>> {
    Ok(U32x4Param::Bytes([
        to_u32(num_heads, "rope num_heads")?,
        to_u32(head_dim, "rope head_dim")?,
        to_u32(rope_dims, "rope rope_dims")?,
        to_u32(position, "rope position")?,
    ]))
}

/// Host preconditions checked before any dispatch of a GPU position path.
///
/// # Errors
///
/// Returns a `Config` error for an unsupported configuration (fall back to
/// the parent path) and `Dimension` for insufficient capacity or an overflow.
pub(crate) fn check_gpu_position_rows(
    capacity: usize,
    kv_dim: usize,
    kv_format: KvFormat,
    window_start: usize,
    max_position: usize,
    rows: usize,
) -> Result<()> {
    if rows == 0 || rows > GPU_POSITION_MAX_ROWS {
        return Err(InferError::Config(format!(
            "GPU position: rows={rows} outside [1, {GPU_POSITION_MAX_ROWS}]"
        )));
    }
    // The GPU position kernels copy and read raw f32: bf16 and quantized
    // formats fall back to the parent path (host position).
    if kv_format != KvFormat::F32 {
        return Err(InferError::Config(format!(
            "GPU position: KV {kv_format:?} not supported (f32 only)"
        )));
    }
    if window_start != 0 {
        return Err(InferError::Config(
            "GPU position: sliding window not supported".to_string(),
        ));
    }
    let end = max_position
        .checked_add(rows)
        .ok_or_else(|| InferError::Dimension("GPU position: bound overflows".to_string()))?;
    if end > capacity {
        return Err(InferError::Dimension(format!(
            "GPU position: max_position {max_position} + rows {rows} > capacity {capacity}"
        )));
    }
    let cells = capacity
        .checked_mul(kv_dim)
        .ok_or_else(|| InferError::Dimension("GPU position: KV cells overflow".to_string()))?;
    to_u32(cells, "GPU position: KV cells")?;
    Ok(())
}

/// Templates `[base(4), lane, add, max, signed_delta]` for `rows` rows, in the order
/// RoPE q, RoPE k, SDPA `[q, kv, hd, len]`, SDPA 2-passes `[q, kv, len, blocks]`.
///
/// # Errors
///
/// Returns an error if a dimension overflows `u32`.
pub(crate) fn gpu_position_templates(
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dims: usize,
    max_position: usize,
    rows: usize,
    rope_delta: i32,
) -> Result<Vec<[u32; 8]>> {
    if rows == 0 || rows > GPU_POSITION_MAX_ROWS || max_position > u32::MAX as usize - rows {
        return Err(InferError::Dimension(
            "GPU position geometry out of bounds".into(),
        ));
    }
    let max_rope = i64::from(rope_delta) + max_position as i64;
    if max_rope < 0 || max_rope + rows as i64 > i64::from(u32::MAX) {
        return Err(InferError::Dimension(
            "GPU position + RoPE delta outside u32".into(),
        ));
    }
    let q = to_u32(q_heads, "position GPU q_heads")?;
    let kv = to_u32(kv_heads, "position GPU kv_heads")?;
    let hd = to_u32(head_dim, "position GPU head_dim")?;
    let rd = to_u32(rope_dims, "position GPU rope_dims")?;
    let mut templates = Vec::with_capacity(rows * ENTRIES_PER_ROW);
    for row in 0..rows {
        let r = to_u32(row, "position GPU row")?;
        let pos_max = to_u32(max_position + row, "position GPU position max")?;
        let len_max = to_u32(max_position + row + 1, "position GPU len max")?;
        let blocks = to_u32(
            sdpa_2pass_blocks(max_position + row + 1),
            "position GPU blocks",
        )?;
        templates.push([q, hd, rd, 0, 3, r, pos_max, rope_delta as u32]);
        templates.push([kv, hd, rd, 0, 3, r, pos_max, rope_delta as u32]);
        templates.push([q, kv, hd, 0, 3, r + 1, len_max, 0]);
        templates.push([q, kv, 0, blocks, 2, r + 1, len_max, 0]);
    }
    debug_assert!(templates.iter().all(|t| t[4] < NO_LANE && t[6] >= t[5]));
    Ok(templates)
}

/// CPU oracle of the `gpu_position_params` kernel.
#[cfg(test)]
pub(crate) fn gpu_position_params_cpu(templates: &[[u32; 8]], ctrl_value: u32) -> Vec<[u32; 4]> {
    templates
        .iter()
        .map(|t| {
            let mut v = [t[0], t[1], t[2], t[3]];
            if let Some(slot) = v.get_mut(t[4] as usize) {
                *slot = (i64::from(ctrl_value.min(t[6] - t[5]) + t[5]) + i64::from(t[7] as i32))
                    .max(0) as u32;
            }
            v
        })
        .collect()
}

/// GPU parameters of a layer (`rows` rows), alive until its encoding ends.
pub(crate) struct GpuPositionRows<'a> {
    position: GpuPosition<'a>,
    params: ScratchLease,
    copy_at_position: ComputePipelineState,
}

/// GPU position pipelines, compiled lazily: no cost outside an MTP block.
#[derive(Debug)]
pub(super) struct GpuPositionKernels {
    params: ComputePipelineState,
    copy_at_position: ComputePipelineState,
}

impl<'a> GpuPositionRows<'a> {
    pub(crate) fn position(&self) -> GpuPosition<'a> {
        self.position
    }

    pub(super) fn copy_at_position(&self) -> &ComputePipelineState {
        &self.copy_at_position
    }

    fn entry(&self, row: usize, kind: usize) -> U32x4Param<'_> {
        let index = (row * ENTRIES_PER_ROW + kind) as u64;
        U32x4Param::Buffer(self.params.tensor().buffer(), index * PARAM_STRIDE_BYTES)
    }

    pub(super) fn rope_q(&self, row: usize) -> U32x4Param<'_> {
        self.entry(row, 0)
    }

    pub(super) fn rope_k(&self, row: usize) -> U32x4Param<'_> {
        self.entry(row, 1)
    }

    pub(super) fn sdpa(&self, row: usize) -> U32x4Param<'_> {
        self.entry(row, 2)
    }

    pub(super) fn sdpa_2pass(&self, row: usize) -> U32x4Param<'_> {
        self.entry(row, 3)
    }

    /// Raw parameter buffer (tests: comparison with the CPU oracle).
    #[cfg(test)]
    pub(super) fn params(&self) -> &GpuTensor {
        self.params.tensor()
    }
}

impl DecodeResidentState {
    fn gpu_position_kernels(&self) -> Result<&GpuPositionKernels> {
        if let Some(kernels) = self.gpu_position_kernels.get() {
            return Ok(kernels);
        }
        let kernels = GpuPositionKernels {
            params: compile_kernel(&self.device, GPU_POSITION_KERNELS, "gpu_position_params")?,
            copy_at_position: compile_kernel(
                &self.device,
                GPU_POSITION_KERNELS,
                "copy_at_position_f32",
            )?,
        };
        Ok(self.gpu_position_kernels.get_or_init(|| kernels))
    }

    /// Checks the preconditions, then encodes the generation of the GPU
    /// position parameters for the `rows` rows of a full-attn layer. No commit,
    /// no wait.
    ///
    /// # Errors
    ///
    /// Returns an error if a precondition fails (see [`check_gpu_position_rows`]),
    /// if `slot` is outside `ctrl`, or if the heads differ from the KV's.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding: encoder + KV + position + RoPE dims"
    )]
    pub(crate) fn encode_gpu_position_rows<'a>(
        &self,
        encoder: &ComputeCommandEncoderRef,
        kv: &FullAttentionMetalState,
        position: GpuPosition<'a>,
        q_heads: usize,
        kv_heads: usize,
        rope_dims: usize,
        window_start: usize,
        rows: usize,
    ) -> Result<GpuPositionRows<'a>> {
        check_gpu_position_rows(
            kv.capacity(),
            kv.kv_dim(),
            kv.format(),
            window_start,
            position.max_position,
            rows,
        )?;
        if q_heads != kv.q_heads() || kv_heads != kv.kv_heads() {
            return Err(InferError::Config(
                "GPU position: layer heads differ from KV heads".to_string(),
            ));
        }
        let ctrl_end = position
            .slot
            .checked_add(1)
            .and_then(|end| end.checked_mul(4))
            .ok_or_else(|| InferError::Dimension("GPU position slot overflows".to_string()))?;
        if ctrl_end as u64 > position.ctrl.length() {
            return Err(InferError::Dimension(format!(
                "GPU position: slot {} outside ctrl ({} bytes)",
                position.slot,
                position.ctrl.length()
            )));
        }
        let templates = gpu_position_templates(
            q_heads,
            kv_heads,
            kv.head_dim(),
            rope_dims,
            position.max_position,
            rows,
            position.rope_delta,
        )?;
        let params = self
            .scratch()
            .lease(templates.len() * PARAM_STRIDE_U32, GpuElement::U32)?;
        let cfg = [
            to_u32(position.slot, "position GPU slot")?,
            to_u32(templates.len(), "position GPU templates")?,
        ];
        let kernels = self.gpu_position_kernels()?;
        encoder.set_compute_pipeline_state(&kernels.params);
        encoder.set_buffer(0, Some(position.ctrl), 0);
        encoder.set_bytes(
            1,
            std::mem::size_of_val(templates.as_slice()) as u64,
            templates.as_ptr().cast::<c_void>(),
        );
        encoder.set_buffer(2, Some(params.tensor().buffer()), 0);
        encoder.set_bytes(
            3,
            std::mem::size_of::<[u32; 2]>() as u64,
            cfg.as_ptr().cast::<c_void>(),
        );
        crate::metal_backend::profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(templates.len() as u64, 1, 1),
            MTLSize::new(templates.len() as u64, 1, 1),
        );
        crate::metal_backend::post_dispatch_barrier(encoder);
        Ok(GpuPositionRows {
            position,
            params,
            copy_at_position: kernels.copy_at_position.clone(),
        })
    }
}

#[cfg(test)]
#[test]
fn vision_gpu_position_delta_changes_only_rope_parameters() -> Result<()> {
    let templates = gpu_position_templates(4, 2, 256, 64, 90, 2, -56)?;
    let actual = gpu_position_params_cpu(&templates, 80);
    assert_eq!(actual[0], [4, 256, 64, 24]);
    assert_eq!(actual[1], [2, 256, 64, 24]);
    assert_eq!(actual[2], [4, 2, 256, 81]);
    assert_eq!(actual[4], [4, 256, 64, 25]);
    assert_eq!(actual[6], [4, 2, 256, 82]);
    assert!(gpu_position_templates(4, 2, 256, 64, 20, 2, -56).is_err());
    Ok(())
}
