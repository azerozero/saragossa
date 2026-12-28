//! Metal encoding of the full-attention layers in decode.

use super::attention_checks::TailMoeSharedShape;
use super::*;

mod online;
pub(crate) use online::{DifferentialOutput, OnlineAttention, OnlineAttentionSpec, TiledAttention};

pub(super) fn require_rows<T>(
    buffer: &BufferRef,
    rows: usize,
    width: usize,
    label: &'static str,
) -> Result<()> {
    let bytes = byte_len::<T>(checked_len(rows, width, label)?)?;
    if buffer.length() < bytes {
        return Err(InferError::Shape(format!(
            "{label} needs {bytes} bytes, got {}",
            buffer.length()
        )));
    }
    Ok(())
}

/// One barrier per dispatch, including the angle pass before a parallel rotation.
pub(crate) fn dispatch_row_groups(
    encoder: impl DispatchEncoder,
    groups: (usize, usize),
    threads: usize,
) {
    encoder.profile_dispatch();
    encoder.dispatch_thread_groups(
        MTLSize::new(groups.0 as u64, groups.1 as u64, 1),
        MTLSize::new(threads as u64, 1, 1),
    );
    post_dispatch_barrier(&encoder);
}

/// Check a bf16 KV ring `[ring, heads, D]` and return its checked row dimensions.
pub(crate) fn check_kv_ring(
    [heads, dim]: [usize; 2],
    [rows, slot, ring, stride]: [usize; 4],
    [gain, keys, values]: [&BufferRef; 3],
) -> Result<[u32; 4]> {
    let width = checked_len(heads, dim, "KV row")?;
    if rows == 0 || rows > ring || slot >= ring || stride == 0 || width == 0 || dim > 1024 {
        return Err(InferError::Shape("invalid KV norm rows".into()));
    }
    // The kernel adds the row before taking the ring modulus, and
    // indexes the adjacent raw K and V rows with a uint.
    checked_u32(slot.saturating_add(rows - 1), "last KV slot")?;
    checked_u32(checked_len(2, width, "raw KV")?, "raw KV")?;
    checked_u32(checked_len(2, rows, "KV groups")?, "KV groups")?;
    require_rows::<f32>(gain, 1, dim, "K gain")?;
    require_rows::<u16>(keys, ring, width, "K ring")?;
    require_rows::<u16>(values, ring, width, "V ring")?;
    Ok([
        checked_u32(rows, "KV rows")?,
        checked_u32(slot, "KV slot")?,
        checked_u32(ring, "KV ring")?,
        checked_u32(stride, "KV stride")?,
    ])
}

/// Sequential RMSNorm with gain `1 + w` and packed f32 output.
#[derive(Clone, Copy)]
pub(crate) enum RowRmsNorm<'a> {
    /// Leading `[heads, D]`, rounded to bf16 in f32 *after* head and row scaling.
    ScaledBf16 { heads: usize, row_scale: &'a [f32] },
    /// Two adjacent `[rank, D]` banks at a column offset, each with its own
    /// gain. Keep both in f32 through bias addition and rotation.
    Paired { rank: usize, offset: usize },
}

struct RowNormPlan<'a> {
    row_scale: Option<&'a [f32]>,
    groups: usize,
    aux_len: usize,
    dims: [u32; 4],
    width: usize,
}

impl RowNormPlan<'_> {
    fn dimensions(&self) -> &[u32] {
        // The scaled kernel takes a uint3, the paired kernel a uint4.
        if self.row_scale.is_some() {
            &self.dims[..3]
        } else {
            &self.dims
        }
    }
}

impl<'a> RowRmsNorm<'a> {
    /// Input `[rows, stride]` → output `[rows, groups, D]`. The row stride
    /// includes any columns following the normalized slice.
    fn plan(self, [rows, stride, d]: [usize; 3]) -> Result<RowNormPlan<'a>> {
        let dim = checked_u32(d, "row norm dimension")?;
        let pitch = checked_u32(stride, "row norm stride")?;
        checked_u32(rows, "row norm rows")?;
        let (groups, offset, aux_len, dims, row_scale) = match self {
            Self::ScaledBf16 { heads, row_scale } => {
                // Metal inline constants are limited to 4 KiB per binding.
                if row_scale.len() != rows || std::mem::size_of_val(row_scale) > 4096 {
                    return Err(InferError::Shape("invalid inline row scales".into()));
                }
                let h = checked_u32(heads, "row norm heads")?;
                (heads, 0, heads, [dim, pitch, h, 0], Some(row_scale))
            }
            Self::Paired { rank, offset } => {
                let r = checked_u32(rank, "row norm rank")?;
                let start = checked_u32(offset, "row norm offset")?;
                (
                    checked_len(2, rank, "paired groups")?,
                    offset,
                    d,
                    [dim, r, start, pitch],
                    None,
                )
            }
        };
        let width = checked_len(groups, d, "row norm width")?;
        if rows == 0 || width == 0 || d > 1024 || width > stride.saturating_sub(offset) {
            return Err(InferError::Shape(format!(
                "invalid row norm [{rows}, {groups}, {d}] at {offset} in stride {stride}"
            )));
        }
        Ok(RowNormPlan {
            groups,
            aux_len,
            dims,
            width,
            row_scale,
        })
    }

    /// Bind input `[rows, stride]` at slot 0, gain at 1, per-head scale
    /// (scaled) or second gain (paired) at 2, and packed f32 output at 3.
    /// Slot 4 holds `[D, stride, heads]` or `[D, rank, offset, stride]`,
    /// slot 5 holds epsilon and only scaled rows bind row scales at 6.
    /// Keep the caller's pipeline because a SIMD reduction would change
    /// the bits before the next projection.
    pub(crate) fn encode(
        self,
        encoder: impl DispatchEncoder,
        pipeline: &ComputePipelineState,
        [rows, stride, d]: [usize; 3],
        [input, gain, aux, output]: [&BufferRef; 4],
        eps: f32,
    ) -> Result<()> {
        let plan = self.plan([rows, stride, d])?;
        require_rows::<f32>(input, rows, stride, "row norm input")?;
        require_rows::<f32>(gain, 1, d, "row norm gain")?;
        require_rows::<f32>(aux, 1, plan.aux_len, "row norm auxiliary")?;
        require_rows::<f32>(output, rows, plan.width, "row norm output")?;
        encoder.bind_pipeline(pipeline)?;
        for (index, buffer) in [input, gain, aux, output].into_iter().enumerate() {
            encoder.set_buffer(index as u64, Some(buffer), 0);
        }
        set_u32_bytes(&encoder, 4, plan.dimensions(), "row norm dims")?;
        set_f32_bytes(&encoder, 5, &[eps], "row norm epsilon")?;
        if let Some(row_scale) = plan.row_scale {
            set_f32_bytes(&encoder, 6, row_scale, "row norm scales")?;
        }
        dispatch_row_groups(encoder, (plan.groups, rows), d);
        Ok(())
    }
}

// Local to the encoding thread: no false positive from a parallel oracle.
#[cfg(test)]
thread_local! {
    static LONG_D512_DISPATCHES: std::cell::RefCell<Vec<(usize, usize)>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

#[cfg(test)]
impl MetalExecutor {
    pub(crate) fn take_long_d512_dispatches_for_test() -> Vec<(usize, usize)> {
        LONG_D512_DISPATCHES.with(|trace| std::mem::take(&mut *trace.borrow_mut()))
    }
}

const FULL_ATTN_PREFILL_TG_WIDTH: u64 = 256;
const FULL_ATTN_PREFILL_BATCH_LONG_TG_WIDTH: u64 = 32;
const STEEL_ATTN_BQ: usize = 32;
const STEEL_ATTN_BK: usize = 32;
const STEEL_ATTN_BD: usize = 64;
const STEEL_CAUSAL_ATTN_D256_BQ: usize = 32;
const STEEL_CAUSAL_ATTN_D256_BK: usize = 64;
const STEEL_ONLINE_BQ: usize = 32;
const STEEL_ONLINE_BK: usize = 16;
const STEEL_SINK_ATTN_D128_BD: usize = 128;

/// Instantiation of the causal NAX: Metal name, Q/K tiles, simdgroups
/// (WM rows x WN = 2 slices of D) and grid order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NaxCausalAttnShape {
    pub(super) host_name: &'static str,
    pub(super) block_q: usize,
    pub(super) block_k: usize,
    pub(super) simdgroups: NSUInteger,
    /// Grid `(H, NQ)` rather than `(NQ, H)` (function constant 304).
    pub(super) head_major: bool,
}

/// Legacy (MLX) instantiation: BQ=64, BK=32, WM=4.
pub(super) const NAX_CAUSAL_ATTN_BQ64: NaxCausalAttnShape = NaxCausalAttnShape {
    host_name: "steel_attention_nax_dsplit_bf16_f32out_bq64_bk32_bd256_wm4_wn2",
    block_q: 64,
    block_k: 32,
    simdgroups: 8,
    head_major: false,
};

/// BK=64 variant: half as many KV rounds and barriers.
pub(super) const NAX_CAUSAL_ATTN_BK64: NaxCausalAttnShape = NaxCausalAttnShape {
    host_name: "steel_attention_nax_dsplit_bf16_f32out_bq64_bk64_bd256_wm4_wn2",
    block_q: 64,
    block_k: 64,
    simdgroups: 8,
    head_major: false,
};

/// BQ=128 variant (WM=8): each K/V tile serves twice as many queries.
pub(super) const NAX_CAUSAL_ATTN_BQ128: NaxCausalAttnShape = NaxCausalAttnShape {
    host_name: "steel_attention_nax_dsplit_bf16_f32out_bq128_bk32_bd256_wm8_wn2",
    block_q: 128,
    block_k: 32,
    simdgroups: 16,
    head_major: false,
};

/// NAX d128 (BQ=64, BK=32, WM=4), specialized with or without sinks.
pub(super) const NAX_CAUSAL_ATTN_D128: NaxCausalAttnShape = NaxCausalAttnShape {
    host_name: "steel_attention_nax_bf16_f32out_bq64_bk32_bd128_wm4_wn1",
    block_q: 64,
    block_k: 32,
    simdgroups: 4,
    head_major: false,
};

pub(super) const NAX_SINK_ATTN_D128: NaxCausalAttnShape = NAX_CAUSAL_ATTN_D128;

impl NaxCausalAttnShape {
    /// Instantiation selected by the `SARAGOSSA_RUST_PREFILL_ATTN_NAX_*` flags.
    pub(super) fn from_flags() -> Self {
        let base = match crate::runtime_flags::prefill_attn_nax_variant() {
            Some("bk64") => NAX_CAUSAL_ATTN_BK64,
            Some("bq128") => NAX_CAUSAL_ATTN_BQ128,
            _ => NAX_CAUSAL_ATTN_BQ64,
        };
        Self {
            head_major: crate::runtime_flags::prefill_attn_nax_head_major(),
            ..base
        }
    }
}

/// Causal NAX pipeline and the geometry it must be dispatched with.
#[derive(Debug)]
pub(super) struct NaxCausalAttention {
    pub(super) pipeline: ComputePipelineState,
    pub(super) shape: NaxCausalAttnShape,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SteelAttnParams {
    pub(super) b: i32,
    pub(super) h: i32,
    pub(super) d: i32,
    pub(super) q_l: i32,
    pub(super) k_l: i32,
    pub(super) gqa_factor: i32,
    pub(super) scale: f32,
    pub(super) n_q: i32,
    pub(super) n_k: i32,
    pub(super) n_q_aligned: i32,
    pub(super) n_k_aligned: i32,
    pub(super) q_l_rem: i32,
    pub(super) k_l_rem: i32,
    pub(super) q_l_off: i32,
    pub(super) q_strides: [i64; 3],
    pub(super) k_strides: [i64; 3],
    pub(super) v_strides: [i64; 3],
    pub(super) o_strides: [i64; 3],
}

struct TailMoeSharedScratch {
    residual: Buffer,
    context: Buffer,
    norm: Buffer,
    o: Buffer,
    attention_state: Buffer,
    normed: Buffer,
    router: Buffer,
    indices: Buffer,
    scores: Buffer,
    gate: Buffer,
    up: Buffer,
    hidden: Buffer,
    down: Buffer,
    shared_gate: Buffer,
    shared_proj_gate: Buffer,
    shared_up: Buffer,
    shared_hidden: Buffer,
    shared_down: Buffer,
    output: Buffer,
}

impl PrefillAttentionSpec {
    /// Drops only a mask that hides no key. `kv_rows` is the max position + 1,
    /// prefix included, never just the chunk size.
    pub(super) fn with_effective_window(mut self, kv_rows: usize) -> Self {
        self.window = self
            .window
            .filter(|&window| window == 0 || window < kv_rows);
        self
    }
}

pub(super) fn prefill_attn_batch_long_supported(spec: PrefillAttentionSpec) -> bool {
    spec.seq > 2048
        && matches!(
            (spec.q_heads, spec.kv_heads, spec.head_dim),
            (24, 4, 256) | (32, 4, 128) | (16, 2, 256)
        )
}

pub(super) fn prefill_attn_batch_mid_30b_supported(spec: PrefillAttentionSpec) -> bool {
    (257..=2048).contains(&spec.seq)
        && matches!((spec.q_heads, spec.kv_heads, spec.head_dim), (32, 4, 128))
}

pub(super) fn prefill_attn_batch_mid_35b_supported(spec: PrefillAttentionSpec) -> bool {
    (257..=2048).contains(&spec.seq)
        && matches!((spec.q_heads, spec.kv_heads, spec.head_dim), (16, 2, 256))
}

fn prefill_attn_batch_gqa8_d256_supported(spec: PrefillAttentionSpec) -> bool {
    matches!((spec.q_heads, spec.kv_heads, spec.head_dim), (16, 2, 256))
}

pub(super) fn prefill_attn_steel_supported(spec: PrefillAttentionSpec) -> bool {
    spec.seq > 256 && prefill_attn_steel_shape_supported(spec)
}

/// Causal shapes without a window covered by the Steel/NAX, whatever `seq`.
fn prefill_attn_steel_shape_supported(spec: PrefillAttentionSpec) -> bool {
    spec.window.is_none()
        && matches!(spec.head_dim, 128 | 256)
        && spec.q_heads > 0
        && spec.kv_heads > 0
        && spec.q_heads.is_multiple_of(spec.kv_heads)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding wrappers: buffers, dimensions and offsets stay explicit"
)]
impl MetalExecutor {
    /// Computes a non-causal prefill attention `softmax(QK^T)V`.
    ///
    /// The tensors use the row-flattened format:
    /// `q=[seq, q_heads*head_dim]`, `k/v=[seq, kv_heads*head_dim]`.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes are incompatible or if Metal fails.
    pub fn noncausal_attention_prefill(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_heads: usize,
        kv_heads: usize,
    ) -> Result<Tensor> {
        let (seq, q_dim) = q.as_matrix()?;
        let (k_seq, k_dim) = k.as_matrix()?;
        let (v_seq, v_dim) = v.as_matrix()?;
        if seq == 0 || seq > 2048 {
            return Err(InferError::Dimension(format!(
                "non-causal Metal attention seq={seq}, expected 1..=2048"
            )));
        }
        if k_seq != seq || v_seq != seq || k_dim != v_dim {
            return Err(InferError::Dimension(format!(
                "non-causal attention q={:?}, k={:?}, v={:?}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(InferError::Dimension(format!(
                "non-causal attention invalid heads q_heads={q_heads}, kv_heads={kv_heads}"
            )));
        }
        if q_dim % q_heads != 0 || k_dim % kv_heads != 0 {
            return Err(InferError::Dimension(format!(
                "non-causal attention incompatible dims q_dim={q_dim}, k_dim={k_dim}, q_heads={q_heads}, kv_heads={kv_heads}"
            )));
        }
        let head_dim = q_dim / q_heads;
        if k_dim / kv_heads != head_dim {
            return Err(InferError::Dimension(format!(
                "non-causal attention head_dim q={}, kv={}",
                head_dim,
                k_dim / kv_heads
            )));
        }

        let q_buffer = self.upload_f32_buffer(q.data(), "noncausal_q")?;
        let k_buffer = self.upload_f32_buffer(k.data(), "noncausal_k")?;
        let v_buffer = self.upload_f32_buffer(v.data(), "noncausal_v")?;
        let output_len = checked_len(seq, q_dim, "non-causal attention output")?;
        let output_buffer = self.device.new_buffer(
            byte_len::<f32>(output_len)?,
            MTLResourceOptions::StorageModeShared,
        );
        let spec = PrefillAttentionSpec {
            seq,
            hidden_dim: q_dim,
            q_heads,
            kv_heads,
            head_dim,
            rope_dims: head_dim,
            rope_frequency_dim: head_dim,
            rope_theta: 10_000.0,
            attn_scalar: head_dim as f32,
            window: None,
            k_eq_v: false,
            value_norm: false,
            eps: 0.0,
        };

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_noncausal_attention_prefill(
            encoder,
            &q_buffer,
            &k_buffer,
            &v_buffer,
            &output_buffer,
            spec,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, output_len)?;
        Tensor::from_vec(vec![seq, q_dim], output)
    }

    /// Computes a causal prefill attention `softmax(QK^T + mask)V` (tests).
    ///
    /// Used to lock the byte-identity of BOTH causal kernels (short seq <= 256,
    /// long seq > 256) against a CPU reference. Row-flattened format like
    /// [`Self::noncausal_attention_prefill`]. Kept as a symmetric API,
    /// exercised by `tests/attention.rs`.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes are incompatible or if Metal fails.
    #[cfg(test)]
    pub(crate) fn causal_attention_prefill(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_heads: usize,
        kv_heads: usize,
    ) -> Result<Tensor> {
        let (seq, q_dim) = q.as_matrix()?;
        let (k_seq, k_dim) = k.as_matrix()?;
        let (v_seq, v_dim) = v.as_matrix()?;
        if seq == 0 || seq > 8192 {
            return Err(InferError::Dimension(format!(
                "causal Metal attention seq={seq}, expected 1..=8192"
            )));
        }
        if k_seq != seq || v_seq != seq || k_dim != v_dim {
            return Err(InferError::Dimension(format!(
                "causal attention q={:?}, k={:?}, v={:?}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(InferError::Dimension(format!(
                "causal attention invalid heads q_heads={q_heads}, kv_heads={kv_heads}"
            )));
        }
        if q_dim % q_heads != 0 || k_dim % kv_heads != 0 {
            return Err(InferError::Dimension(format!(
                "causal attention incompatible dims q_dim={q_dim}, k_dim={k_dim}, q_heads={q_heads}, kv_heads={kv_heads}"
            )));
        }
        let head_dim = q_dim / q_heads;
        if k_dim / kv_heads != head_dim {
            return Err(InferError::Dimension(format!(
                "causal attention head_dim q={}, kv={}",
                head_dim,
                k_dim / kv_heads
            )));
        }

        let q_buffer = self.upload_f32_buffer(q.data(), "causal_q")?;
        let k_buffer = self.upload_f32_buffer(k.data(), "causal_k")?;
        let v_buffer = self.upload_f32_buffer(v.data(), "causal_v")?;
        let output_len = checked_len(seq, q_dim, "causal attention output")?;
        let output_buffer = self.device.new_buffer(
            byte_len::<f32>(output_len)?,
            MTLResourceOptions::StorageModeShared,
        );
        let spec = PrefillAttentionSpec {
            seq,
            hidden_dim: q_dim,
            q_heads,
            kv_heads,
            head_dim,
            rope_dims: head_dim,
            rope_frequency_dim: head_dim,
            rope_theta: 10_000.0,
            attn_scalar: head_dim as f32,
            window: None,
            k_eq_v: false,
            value_norm: false,
            eps: 0.0,
        };

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_causal_attention_prefill(
            encoder,
            &q_buffer,
            &k_buffer,
            &v_buffer,
            &output_buffer,
            spec,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, output_len)?;
        Tensor::from_vec(vec![seq, q_dim], output)
    }

    fn allocate_tail_moe_shared_scratch(
        &self,
        residual: &Tensor,
        context: &Tensor,
        shape: &TailMoeSharedShape<'_>,
        top_k: usize,
    ) -> Result<TailMoeSharedScratch> {
        let hidden_dim = shape.hidden_dim;
        let inter_dim = shape.inter_dim;
        let shared_inter_dim = shape.shared_inter_dim;
        Ok(TailMoeSharedScratch {
            residual: self.upload_f32_buffer(residual.data(), "tail_shared_residual")?,
            context: self.upload_f32_buffer(context.data(), "tail_shared_context")?,
            norm: self.cached_buffer_from_f32(shape.norm_weight.data(), "tail_shared_norm")?,
            o: self.private_f32_buffer(hidden_dim, "tail_shared_o")?,
            attention_state: self.private_f32_buffer(hidden_dim, "tail_shared_attention_state")?,
            normed: self.private_f32_buffer(hidden_dim, "tail_shared_normed")?,
            router: self.private_f32_buffer(shape.expert_count, "tail_shared_router_logits")?,
            indices: self.private_u32_buffer(top_k, "tail_shared_indices")?,
            scores: self.private_f32_buffer(top_k, "tail_shared_scores")?,
            gate: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "tail shared gate")?,
                "tail_shared_gate",
            )?,
            up: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "tail shared up")?,
                "tail_shared_up",
            )?,
            hidden: self.private_f32_buffer(
                checked_len(top_k, inter_dim, "tail shared hidden")?,
                "tail_shared_hidden",
            )?,
            down: self.private_f32_buffer(
                checked_len(top_k, hidden_dim, "tail shared down")?,
                "tail_shared_down",
            )?,
            shared_gate: self.private_f32_buffer(1, "tail_shared_gate_scalar")?,
            shared_proj_gate: self.private_f32_buffer(shared_inter_dim, "tail_shared_proj_gate")?,
            shared_up: self.private_f32_buffer(shared_inter_dim, "tail_shared_proj_up")?,
            shared_hidden: self.private_f32_buffer(shared_inter_dim, "tail_shared_proj_hidden")?,
            shared_down: self.private_f32_buffer(hidden_dim, "tail_shared_proj_down")?,
            output: self.new_f32_buffer(hidden_dim, "tail_shared_output")?,
        })
    }

    /// Fuses the end of a Qwen MoE layer after the attention context.
    ///
    /// # Errors
    ///
    /// Returns an error if the projections are not biasless or if the
    /// shapes do not match the stacked MoE path.
    pub(crate) fn full_attention_tail_moe(
        &self,
        residual: &Tensor,
        context: &Tensor,
        o_proj: &Linear,
        post_norm: &Tensor,
        router: &Linear,
        experts: &[GatedMlp],
        top_k: usize,
        eps: f32,
    ) -> Result<Tensor> {
        let shape = self
            .check_tail_moe_shapes(residual, context, o_proj, post_norm, router, experts, top_k)?;
        let batch = shape.batch;
        let hidden_dim = shape.hidden_dim;
        let context_dim = shape.context_dim;
        let norm_weight = shape.norm_weight;
        let expert_count = shape.expert_count;
        let inter_dim = shape.inter_dim;
        let stacked = shape.stacked;
        let residual_buffer = self.upload_f32_buffer(residual.data(), "tail_residual")?;
        let context_buffer = self.upload_f32_buffer(context.data(), "tail_context")?;
        let norm_weight_buffer = self.cached_buffer_from_f32(norm_weight.data(), "tail_norm")?;
        let o_buffer = self.private_f32_buffer(hidden_dim, "tail_o")?;
        let attention_state_buffer = self.private_f32_buffer(hidden_dim, "tail_attention_state")?;
        let normed_buffer = self.private_f32_buffer(hidden_dim, "tail_normed")?;
        let router_buffer = self.private_f32_buffer(expert_count, "tail_router_logits")?;
        let indices_buffer = self.private_u32_buffer(top_k, "tail_indices")?;
        let scores_buffer = self.private_f32_buffer(top_k, "tail_scores")?;
        let gate_buffer =
            self.private_f32_buffer(checked_len(top_k, inter_dim, "tail gate")?, "tail_gate")?;
        let up_buffer =
            self.private_f32_buffer(checked_len(top_k, inter_dim, "tail up")?, "tail_up")?;
        let hidden_buffer =
            self.private_f32_buffer(checked_len(top_k, inter_dim, "tail hidden")?, "tail_hidden")?;
        let down_buffer =
            self.private_f32_buffer(checked_len(top_k, hidden_dim, "tail down")?, "tail_down")?;
        let output_buffer = self.new_f32_buffer(hidden_dim, "tail_output")?;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        let projected_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &context_buffer,
            batch,
            context_dim,
            o_proj.weight(),
            &o_buffer,
        )?;
        if projected_dim != hidden_dim {
            return Err(InferError::Dimension(format!(
                "MoE tail o_proj outputs {projected_dim}, expected {hidden_dim}"
            )));
        }
        self.encode_add_rms_norm(
            encoder,
            &mut owned_buffers,
            &residual_buffer,
            &o_buffer,
            &norm_weight_buffer,
            &attention_state_buffer,
            &normed_buffer,
            hidden_dim,
            eps,
        )?;
        let router_out_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &normed_buffer,
            batch,
            hidden_dim,
            router.weight(),
            &router_buffer,
        )?;
        if router_out_dim != expert_count {
            return Err(InferError::Dimension(format!(
                "MoE tail router outputs {router_out_dim}, expected {expert_count}"
            )));
        }
        self.encode_topk_softmax(
            encoder,
            &mut owned_buffers,
            &router_buffer,
            &indices_buffer,
            &scores_buffer,
            expert_count,
            top_k,
            false,
        )?;
        if !self.encode_gather_gate_up_swiglu(
            encoder,
            &mut owned_buffers,
            &normed_buffer,
            1,
            &stacked.gate,
            &stacked.up,
            &indices_buffer,
            top_k,
            &hidden_buffer,
        )? {
            self.encode_gather_matmul(
                encoder,
                &mut owned_buffers,
                &normed_buffer,
                1,
                &stacked.gate,
                &indices_buffer,
                top_k,
                &gate_buffer,
            )?;
            self.encode_gather_matmul(
                encoder,
                &mut owned_buffers,
                &normed_buffer,
                1,
                &stacked.up,
                &indices_buffer,
                top_k,
                &up_buffer,
            )?;
            self.encode_swiglu(
                encoder,
                &mut owned_buffers,
                &gate_buffer,
                &up_buffer,
                &hidden_buffer,
                checked_len(top_k, inter_dim, "tail swiglu")?,
            )?;
        }
        self.encode_gather_matmul(
            encoder,
            &mut owned_buffers,
            &hidden_buffer,
            top_k,
            &stacked.down,
            &indices_buffer,
            top_k,
            &down_buffer,
        )?;
        self.encode_weighted_sum_add_topk(
            encoder,
            &mut owned_buffers,
            &down_buffer,
            &scores_buffer,
            &attention_state_buffer,
            &output_buffer,
            top_k,
            hidden_dim,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, hidden_dim)?;
        Tensor::from_vec(vec![1, hidden_dim], output)
    }

    /// Fuses the end of a Qwen MoE layer with a shared expert.
    ///
    /// # Errors
    ///
    /// Returns an error if the shared or MoE weights do not match the shapes
    /// the Metal path expects.
    pub(crate) fn full_attention_tail_moe_shared(
        &self,
        residual: &Tensor,
        context: &Tensor,
        o_proj: &Linear,
        post_norm: &Tensor,
        router: &Linear,
        experts: &[GatedMlp],
        top_k: usize,
        shared_expert: &GatedMlp,
        shared_gate: &Linear,
        eps: f32,
    ) -> Result<Tensor> {
        let shape = self.check_tail_moe_shared_shapes(
            residual,
            context,
            o_proj,
            post_norm,
            router,
            experts,
            top_k,
            shared_expert,
            shared_gate,
        )?;
        let batch = shape.batch;
        let hidden_dim = shape.hidden_dim;
        let context_dim = shape.context_dim;
        let expert_count = shape.expert_count;
        let inter_dim = shape.inter_dim;
        let shared_gate_proj = shape.shared_gate_proj;
        let shared_up_proj = shape.shared_up_proj;
        let shared_down_proj = shape.shared_down_proj;
        let shared_inter_dim = shape.shared_inter_dim;
        let scratch = self.allocate_tail_moe_shared_scratch(residual, context, &shape, top_k)?;
        let stacked = shape.stacked;
        let TailMoeSharedScratch {
            residual: residual_buffer,
            context: context_buffer,
            norm: norm_weight_buffer,
            o: o_buffer,
            attention_state: attention_state_buffer,
            normed: normed_buffer,
            router: router_buffer,
            indices: indices_buffer,
            scores: scores_buffer,
            gate: gate_buffer,
            up: up_buffer,
            hidden: hidden_buffer,
            down: down_buffer,
            shared_gate: shared_gate_buffer,
            shared_proj_gate: shared_proj_gate_buffer,
            shared_up: shared_up_buffer,
            shared_hidden: shared_hidden_buffer,
            shared_down: shared_down_buffer,
            output: output_buffer,
        } = scratch;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        let projected_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &context_buffer,
            batch,
            context_dim,
            o_proj.weight(),
            &o_buffer,
        )?;
        if projected_dim != hidden_dim {
            return Err(InferError::Dimension(format!(
                "MoE shared tail o_proj outputs {projected_dim}, expected {hidden_dim}"
            )));
        }
        self.encode_add_rms_norm(
            encoder,
            &mut owned_buffers,
            &residual_buffer,
            &o_buffer,
            &norm_weight_buffer,
            &attention_state_buffer,
            &normed_buffer,
            hidden_dim,
            eps,
        )?;
        let router_out_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &normed_buffer,
            batch,
            hidden_dim,
            router.weight(),
            &router_buffer,
        )?;
        if router_out_dim != expert_count {
            return Err(InferError::Dimension(format!(
                "MoE shared tail router outputs {router_out_dim}, expected {expert_count}"
            )));
        }
        self.encode_topk_softmax(
            encoder,
            &mut owned_buffers,
            &router_buffer,
            &indices_buffer,
            &scores_buffer,
            expert_count,
            top_k,
            false,
        )?;
        if !self.encode_gather_gate_up_swiglu(
            encoder,
            &mut owned_buffers,
            &normed_buffer,
            1,
            &stacked.gate,
            &stacked.up,
            &indices_buffer,
            top_k,
            &hidden_buffer,
        )? {
            self.encode_gather_matmul(
                encoder,
                &mut owned_buffers,
                &normed_buffer,
                1,
                &stacked.gate,
                &indices_buffer,
                top_k,
                &gate_buffer,
            )?;
            self.encode_gather_matmul(
                encoder,
                &mut owned_buffers,
                &normed_buffer,
                1,
                &stacked.up,
                &indices_buffer,
                top_k,
                &up_buffer,
            )?;
            self.encode_swiglu(
                encoder,
                &mut owned_buffers,
                &gate_buffer,
                &up_buffer,
                &hidden_buffer,
                checked_len(top_k, inter_dim, "tail shared swiglu")?,
            )?;
        }
        self.encode_gather_matmul(
            encoder,
            &mut owned_buffers,
            &hidden_buffer,
            top_k,
            &stacked.down,
            &indices_buffer,
            top_k,
            &down_buffer,
        )?;
        self.encode_weighted_sum_add_topk(
            encoder,
            &mut owned_buffers,
            &down_buffer,
            &scores_buffer,
            &attention_state_buffer,
            &output_buffer,
            top_k,
            hidden_dim,
        )?;
        let projected_gate_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &normed_buffer,
            batch,
            hidden_dim,
            shared_gate.weight(),
            &shared_gate_buffer,
        )?;
        if projected_gate_dim != 1 {
            return Err(InferError::Dimension(format!(
                "shared tail gate Metal outputs {projected_gate_dim}, expected 1"
            )));
        }
        let projected_shared_gate_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &normed_buffer,
            batch,
            hidden_dim,
            shared_gate_proj.weight(),
            &shared_proj_gate_buffer,
        )?;
        let projected_shared_up_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &normed_buffer,
            batch,
            hidden_dim,
            shared_up_proj.weight(),
            &shared_up_buffer,
        )?;
        if projected_shared_gate_dim != shared_inter_dim
            || projected_shared_up_dim != shared_inter_dim
        {
            return Err(InferError::Dimension(format!(
                "shared expert tail Metal proj gate={projected_shared_gate_dim}, up={projected_shared_up_dim}, expected {shared_inter_dim}"
            )));
        }
        self.encode_swiglu(
            encoder,
            &mut owned_buffers,
            &shared_proj_gate_buffer,
            &shared_up_buffer,
            &shared_hidden_buffer,
            shared_inter_dim,
        )?;
        let projected_shared_down_dim = self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &shared_hidden_buffer,
            batch,
            shared_inter_dim,
            shared_down_proj.weight(),
            &shared_down_buffer,
        )?;
        if projected_shared_down_dim != hidden_dim {
            return Err(InferError::Dimension(format!(
                "shared expert tail Metal down outputs {projected_shared_down_dim}, expected {hidden_dim}"
            )));
        }
        self.encode_add_sigmoid_scaled(
            encoder,
            &shared_down_buffer,
            &shared_gate_buffer,
            &output_buffer,
            hidden_dim,
        )?;
        encoder_guard.end();
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, hidden_dim)?;
        Tensor::from_vec(vec![1, hidden_dim], output)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "specialized full-attn kernel: QKV concat + q/gate split"
    )]
    pub(crate) fn encode_full_attn_qkv_split_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        qkv_output_buffer: &BufferRef,
        q_output_buffer: &BufferRef,
        gate_output_buffer: &BufferRef,
        q_heads: usize,
        head_dim: usize,
    ) -> Result<Option<usize>> {
        if !fused_attn_epilogue_enabled() {
            return Ok(None);
        }
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            out_dim,
            in_dim: weight_in_dim,
            packed_cols,
            group_size,
            bits,
            groups,
        } = weight
        else {
            return Ok(None);
        };
        if in_dim != *weight_in_dim {
            return Err(InferError::Dimension(format!(
                "full-attn qkv split x=[1,{in_dim}] rhs=[{out_dim},{weight_in_dim}]"
            )));
        }
        let can_use_u4 = fast_affine_qmv_enabled(*out_dim)
            && *bits == FAST_QMV_BITS
            && *group_size == FAST_QMV_GROUP_SIZE
            && in_dim.is_multiple_of(512);
        let can_use_u3 =
            can_use_fast_affine_qmv_u3_buffers(1, in_dim, *out_dim, *group_size, *bits);
        let can_use_u8 = self.kernel_profile.full_qkv_split_rms_u8
            && can_use_fast_affine_qmv_u8_buffers(1, in_dim, *out_dim, *group_size, *bits)
            && *group_size == FAST_QMV_GROUP_SIZE;
        if !can_use_u4 && !can_use_u3 && !can_use_u8 {
            return Ok(None);
        }
        let q_dim = q_heads
            .checked_mul(head_dim)
            .ok_or_else(|| InferError::Dimension("full-attn q_dim overflows".to_string()))?;
        let q_gate_dim = q_dim
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("full-attn q_gate_dim overflows".to_string()))?;
        if *out_dim < q_gate_dim {
            return Err(InferError::Dimension(format!(
                "full-attn qkv split out_dim={out_dim}, q_gate_dim={q_gate_dim}"
            )));
        }
        let fast_dims = [
            checked_u32(*out_dim, "full qkv split out_dim")?,
            checked_u32(in_dim, "full qkv split in_dim")?,
            checked_u32(*packed_cols, "full qkv split packed_cols")?,
            checked_u32(*groups, "full qkv split groups")?,
        ];
        let q_dims = [
            checked_u32(q_heads, "full qkv split q_heads")?,
            checked_u32(head_dim, "full qkv split head_dim")?,
        ];
        let pipeline = if can_use_u3 {
            &self.affine_qkv_split_qmv_fast_u3_gs64_f32
        } else {
            &self.affine_qkv_split_qmv_fast_u4_gs64_f32
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(packed), *packed_offset);
        encoder.set_buffer(2, Some(scales), *scales_offset);
        encoder.set_buffer(3, Some(biases), *biases_offset);
        encoder.set_buffer(4, Some(qkv_output_buffer), 0);
        encoder.set_buffer(5, Some(q_output_buffer), 0);
        encoder.set_buffer(6, Some(gate_output_buffer), 0);
        set_u32_bytes(encoder, 7, &fast_dims, "full_qkv_split_dims")?;
        set_u32_bytes(encoder, 8, &q_dims, "full_qkv_split_q_dims")?;
        #[cfg(feature = "devtools")]
        crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::P1);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim.div_ceil(8), "full qkv split out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(Some(*out_dim))
    }

    /// Variant of the QKV kernel fused with the input norm
    /// (`affine_qkv_split_rms_qmv_*`) for this weight, `None` if the single-row
    /// path does not fuse. Single predicate: the encoder and the row-wise
    /// verification (which must normalize like the single-row path to keep its
    /// bits) share it.
    fn qkv_split_rms_bits(
        &self,
        weight: &MetalLinearWeightBuffers,
        in_dim: usize,
    ) -> Option<usize> {
        if !fused_rms_prologue_enabled() || !fused_attn_epilogue_enabled() {
            return None;
        }
        let MetalLinearWeightBuffers::AffineQuantized {
            out_dim,
            in_dim: weight_in_dim,
            group_size,
            bits,
            ..
        } = weight
        else {
            return None;
        };
        if in_dim != *weight_in_dim {
            return None;
        }
        if fast_affine_qmv_enabled(*out_dim)
            && *bits == FAST_QMV_BITS
            && *group_size == FAST_QMV_GROUP_SIZE
            && in_dim.is_multiple_of(512)
        {
            Some(4)
        } else if can_use_fast_affine_qmv_u3_buffers(1, in_dim, *out_dim, *group_size, *bits) {
            Some(3)
        } else if self.kernel_profile.full_qkv_split_rms_u8
            && can_use_fast_affine_qmv_u8_buffers(1, in_dim, *out_dim, *group_size, *bits)
            && *group_size == FAST_QMV_GROUP_SIZE
        {
            Some(8)
        } else {
            None
        }
    }

    /// True if [`Self::encode_full_attn_qkv_split_rms_buffers`] fuses the input
    /// norm for this weight.
    pub(crate) fn full_attn_qkv_split_rms_applies(
        &self,
        weight: &MetalLinearWeightBuffers,
        in_dim: usize,
    ) -> bool {
        self.qkv_split_rms_bits(weight, in_dim).is_some()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "specialized full-attn kernel: rms_norm prologue + QKV concat + q/gate split"
    )]
    pub(crate) fn encode_full_attn_qkv_split_rms_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        lhs_buffer: &BufferRef,
        rms_weight_buffer: &BufferRef,
        rms_eps: f32,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        qkv_output_buffer: &BufferRef,
        q_output_buffer: &BufferRef,
        gate_output_buffer: &BufferRef,
        q_heads: usize,
        head_dim: usize,
    ) -> Result<Option<usize>> {
        if !fused_rms_prologue_enabled() || !fused_attn_epilogue_enabled() {
            return Ok(None);
        }
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            out_dim,
            in_dim: weight_in_dim,
            packed_cols,
            groups,
            ..
        } = weight
        else {
            return Ok(None);
        };
        if in_dim != *weight_in_dim {
            return Err(InferError::Dimension(format!(
                "full-attn qkv split rms x=[1,{in_dim}] rhs=[{out_dim},{weight_in_dim}]"
            )));
        }
        let Some(kernel_bits) = self.qkv_split_rms_bits(weight, in_dim) else {
            return Ok(None);
        };
        let q_dim = q_heads
            .checked_mul(head_dim)
            .ok_or_else(|| InferError::Dimension("full-attn q_dim overflows".to_string()))?;
        let q_gate_dim = q_dim
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("full-attn q_gate_dim overflows".to_string()))?;
        if *out_dim < q_gate_dim {
            return Err(InferError::Dimension(format!(
                "full-attn qkv split rms out_dim={out_dim}, q_gate_dim={q_gate_dim}"
            )));
        }
        let fast_dims = [
            checked_u32(*out_dim, "full qkv split rms out_dim")?,
            checked_u32(in_dim, "full qkv split rms in_dim")?,
            checked_u32(*packed_cols, "full qkv split rms packed_cols")?,
            checked_u32(*groups, "full qkv split rms groups")?,
        ];
        let q_dims = [
            checked_u32(q_heads, "full qkv split rms q_heads")?,
            checked_u32(head_dim, "full qkv split rms head_dim")?,
        ];
        let pipeline = match kernel_bits {
            4 => &self.affine_qkv_split_rms_qmv_fast_u4_gs64_f32,
            3 => &self.affine_qkv_split_rms_qmv_fast_u3_gs64_f32,
            _ => &self.affine_qkv_split_rms_qmv_fast_u8_gs64_f32,
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(lhs_buffer), 0);
        encoder.set_buffer(1, Some(rms_weight_buffer), 0);
        encoder.set_buffer(2, Some(packed), *packed_offset);
        encoder.set_buffer(3, Some(scales), *scales_offset);
        encoder.set_buffer(4, Some(biases), *biases_offset);
        encoder.set_buffer(5, Some(qkv_output_buffer), 0);
        encoder.set_buffer(6, Some(q_output_buffer), 0);
        encoder.set_buffer(7, Some(gate_output_buffer), 0);
        set_u32_bytes(encoder, 8, &fast_dims, "full_qkv_split_rms_dims")?;
        set_u32_bytes(encoder, 9, &q_dims, "full_qkv_split_rms_q_dims")?;
        set_f32_bytes(encoder, 10, &[rms_eps], "full_qkv_split_rms_eps")?;
        #[cfg(feature = "devtools")]
        crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::P1);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim.div_ceil(8), "full qkv split rms out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(Some(*out_dim))
    }

    pub(crate) fn encode_full_attn_o_proj_gated_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        ctx_buffer: &BufferRef,
        gate_buffer: &BufferRef,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        output_buffer: &BufferRef,
    ) -> Result<Option<usize>> {
        if !fused_attn_epilogue_enabled() {
            return Ok(None);
        }
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            out_dim,
            in_dim: weight_in_dim,
            packed_cols,
            group_size,
            bits,
            groups,
        } = weight
        else {
            return Ok(None);
        };
        if in_dim != *weight_in_dim {
            return Err(InferError::Dimension(format!(
                "full-attn o_proj gated x=[1,{in_dim}] rhs=[{out_dim},{weight_in_dim}]"
            )));
        }
        let can_use_u4 = fast_affine_qmv_enabled(*out_dim)
            && *bits == FAST_QMV_BITS
            && *group_size == FAST_QMV_GROUP_SIZE
            && in_dim.is_multiple_of(512);
        let can_use_u8 = self.kernel_profile.full_o_proj_gated_u8
            && can_use_fast_affine_qmv_u8_buffers(1, in_dim, *out_dim, *group_size, *bits)
            && *group_size == FAST_QMV_GROUP_SIZE;
        if !can_use_u4 && !can_use_u8 {
            return Ok(None);
        }
        let fast_dims = [
            checked_u32(*out_dim, "full o gated out_dim")?,
            checked_u32(in_dim, "full o gated in_dim")?,
            checked_u32(*packed_cols, "full o gated packed_cols")?,
            checked_u32(*groups, "full o gated groups")?,
        ];
        let pipeline = if can_use_u4 {
            &self.affine_qmv_gated_input_fast_u4_gs64_f32
        } else {
            &self.affine_qmv_gated_input_fast_u8_gs64_f32
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(ctx_buffer), 0);
        encoder.set_buffer(1, Some(gate_buffer), 0);
        encoder.set_buffer(2, Some(packed), *packed_offset);
        encoder.set_buffer(3, Some(scales), *scales_offset);
        encoder.set_buffer(4, Some(biases), *biases_offset);
        encoder.set_buffer(5, Some(output_buffer), 0);
        set_u32_bytes(encoder, 6, &fast_dims, "full_o_gated_dims")?;
        #[cfg(feature = "devtools")]
        crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::P1);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(out_dim.div_ceil(8), "full o gated out groups")?,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(Some(*out_dim))
    }

    pub(crate) fn encode_rms_norm_rope_heads(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        heads: usize,
        position_offset: usize,
    ) -> Result<()> {
        let dims = if self.gemma_ops.norm {
            ops::norm::Heads::new(spec.seq, heads, spec.head_dim)?
                .rotary_dims([input_buffer, weight_buffer, output_buffer], spec.rope_dims)?
        } else {
            [
                checked_u32(spec.seq, "rope seq")?,
                checked_u32(heads, "rope heads")?,
                checked_u32(spec.head_dim, "rope head_dim")?,
                checked_u32(spec.rope_dims, "rope dims")?,
            ]
        };
        let frequencies = self.rope_frequencies(spec.rope_theta, spec.rope_frequency_dim)?;
        encoder.set_compute_pipeline_state(&self.rms_norm_rope_heads_f32);
        encoder.set_buffer(0, Some(input_buffer), 0);
        encoder.set_buffer(1, Some(weight_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(encoder, 3, &dims, "rms_rope_dims")?;
        set_f32_bytes(
            encoder,
            4,
            &[
                spec.eps,
                spec.rope_theta,
                spec.rope_frequency_dim as f32,
                position_offset as f32,
            ],
            "rms_rope_params",
        )?;
        rope::RowRotation::frequencies(
            &frequencies,
            heads,
            spec.seq,
            FULL_ATTN_PREFILL_TG_WIDTH as usize,
        )
        .apply(encoder, 5);
        Ok(())
    }

    pub(crate) fn encode_rms_norm_mrope_heads(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        weight_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        heads: usize,
        position_offset: usize,
        positions: Option<&BufferRef>,
    ) -> Result<()> {
        let Some(positions) = positions else {
            return self.encode_rms_norm_rope_heads(
                encoder,
                input_buffer,
                weight_buffer,
                output_buffer,
                spec,
                heads,
                position_offset,
            );
        };
        if spec.head_dim != 256
            || spec.rope_dims != 64
            || spec.rope_frequency_dim != 64
            || spec.rope_theta != 10_000_000.0
        {
            return Err(InferError::Config(
                "prefill M-RoPE outside the Qwen contract".into(),
            ));
        }
        encoder.set_buffer(6, Some(positions), (position_offset * 3 * 4) as u64);
        let dims = [
            checked_u32(spec.seq, "rope seq")?,
            checked_u32(heads, "rope heads")?,
            checked_u32(spec.head_dim, "rope head_dim")?,
            checked_u32(spec.rope_dims, "rope dims")?,
        ];
        let frequencies = self.rope_frequencies(spec.rope_theta, spec.rope_frequency_dim)?;
        encoder.set_compute_pipeline_state(&self.rms_norm_mrope_heads_f32);
        encoder.set_buffer(0, Some(input_buffer), 0);
        encoder.set_buffer(1, Some(weight_buffer), 0);
        encoder.set_buffer(2, Some(output_buffer), 0);
        set_u32_bytes(encoder, 3, &dims, "rms_rope_dims")?;
        set_f32_bytes(
            encoder,
            4,
            &[
                spec.eps,
                spec.rope_theta,
                spec.rope_frequency_dim as f32,
                position_offset as f32,
            ],
            "rms_rope_params",
        )?;
        rope::RowRotation::frequencies(
            &frequencies,
            heads,
            spec.seq,
            FULL_ATTN_PREFILL_TG_WIDTH as usize,
        )
        .apply(encoder, 5);
        Ok(())
    }

    pub(super) fn encode_causal_attention_prefill(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buffer: &BufferRef,
        k_buffer: &BufferRef,
        v_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
    ) -> Result<()> {
        if crate::runtime_flags::decision_noncausal() {
            if spec.seq > 2048 || spec.window.is_some() {
                return Err(InferError::Config(
                    "prefill decision outside the non-causal contract".into(),
                ));
            }
            return self.encode_noncausal_attention_prefill(
                encoder,
                q_buffer,
                k_buffer,
                v_buffer,
                output_buffer,
                spec,
            );
        }
        let spec = spec.with_effective_window(spec.seq);
        if spec.window.is_some() {
            return Err(InferError::Config(
                "resident windowed prefill reserved for phase 4".to_string(),
            ));
        }
        let dims = [
            checked_u32(spec.seq, "attention seq")?,
            checked_u32(spec.q_heads, "attention q_heads")?,
            checked_u32(spec.kv_heads, "attention kv_heads")?,
            checked_u32(spec.head_dim, "attention head_dim")?,
        ];
        if self.encode_steel_causal_attention_prefill(
            encoder,
            q_buffer,
            k_buffer,
            v_buffer,
            output_buffer,
            spec,
            spec.seq,
            spec.seq,
            None,
            true,
        )? {
            return Ok(());
        }
        // The short kernel `causal_attention_prefill_f32` stays frozen for seq <=
        // 256. The mid variant keeps the scores in threadgroup memory up to 2048 to
        // avoid the three recompute passes of the long one on usual prompts.
        // Beyond that, the long kernel stays the unbounded fallback; it accepts
        // head_dim <= 512 (two independent columns per thread).
        let (pipeline, tg_width, grid_heads, grid_rows) = if spec.seq <= 256 {
            (
                &self.causal_attention_prefill_f32,
                FULL_ATTN_PREFILL_TG_WIDTH,
                spec.q_heads,
                spec.seq,
            )
        } else if crate::runtime_flags::prefill_attn_batch_mid_30b_enabled()
            && prefill_attn_batch_mid_30b_supported(spec)
        {
            (
                &self.causal_attention_prefill_batch_long_d128_f32,
                FULL_ATTN_PREFILL_BATCH_LONG_TG_WIDTH,
                spec.q_heads,
                spec.seq,
            )
        } else if crate::runtime_flags::prefill_attn_batch_mid_30b_enabled()
            && prefill_attn_batch_mid_35b_supported(spec)
        {
            (
                &self.causal_attention_prefill_batch_gqa8x4_d256_f32,
                FULL_ATTN_PREFILL_TG_WIDTH,
                spec.kv_heads,
                spec.seq.div_ceil(4),
            )
        } else if spec.seq <= 2048 {
            (
                &self.causal_attention_prefill_mid_f32,
                FULL_ATTN_PREFILL_TG_WIDTH,
                spec.q_heads,
                spec.seq,
            )
        } else if spec.head_dim > 256 && spec.head_dim <= 512 {
            (
                &self.causal_attention_prefill_long_d512_f32,
                FULL_ATTN_PREFILL_TG_WIDTH,
                spec.q_heads,
                spec.seq,
            )
        } else if crate::runtime_flags::prefill_attn_batch_long_enabled()
            && prefill_attn_batch_long_supported(spec)
        {
            match spec.head_dim {
                128 => (
                    &self.causal_attention_prefill_batch_long_d128_f32,
                    FULL_ATTN_PREFILL_BATCH_LONG_TG_WIDTH,
                    spec.q_heads,
                    spec.seq,
                ),
                256 if prefill_attn_batch_gqa8_d256_supported(spec) => (
                    &self.causal_attention_prefill_batch_gqa8x4_d256_f32,
                    FULL_ATTN_PREFILL_TG_WIDTH,
                    spec.kv_heads,
                    spec.seq.div_ceil(4),
                ),
                256 => (
                    &self.causal_attention_prefill_batch_long_d256_f32,
                    FULL_ATTN_PREFILL_BATCH_LONG_TG_WIDTH,
                    spec.q_heads,
                    spec.seq,
                ),
                _ => {
                    if spec.head_dim > 512 {
                        return Err(InferError::Dimension(format!(
                            "resident causal prefill seq={} head_dim={} unsupported (head_dim > 512)",
                            spec.seq, spec.head_dim
                        )));
                    }
                    (
                        &self.causal_attention_prefill_long_f32,
                        FULL_ATTN_PREFILL_TG_WIDTH,
                        spec.q_heads,
                        spec.seq,
                    )
                }
            }
        } else {
            if spec.head_dim > 512 {
                return Err(InferError::Dimension(format!(
                    "resident causal prefill seq={} head_dim={} unsupported (head_dim > 512)",
                    spec.seq, spec.head_dim
                )));
            }
            (
                &self.causal_attention_prefill_long_f32,
                FULL_ATTN_PREFILL_TG_WIDTH,
                spec.q_heads,
                spec.seq,
            )
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(q_buffer), 0);
        encoder.set_buffer(1, Some(k_buffer), 0);
        encoder.set_buffer(2, Some(v_buffer), 0);
        encoder.set_buffer(3, Some(output_buffer), 0);
        set_u32_bytes(encoder, 4, &dims, "causal_prefill_dims")?;
        set_f32_bytes(
            encoder,
            5,
            &causal_prefill_scale_params(spec)?,
            "causal_prefill_scale_params",
        )?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(grid_heads, "attention grid_heads")?,
                checked_nsuint(grid_rows, "attention grid_rows")?,
                1,
            ),
            MTLSize::new(tg_width, 1, 1),
        );
        #[cfg(test)]
        if spec.value_norm {
            let kernel = [
                (
                    &self.causal_attention_prefill_f32,
                    "causal_attention_prefill_f32",
                ),
                (
                    &self.causal_attention_prefill_mid_f32,
                    "causal_attention_prefill_mid_f32",
                ),
                (
                    &self.causal_attention_prefill_long_f32,
                    "causal_attention_prefill_long_f32",
                ),
                (
                    &self.causal_attention_prefill_long_d512_f32,
                    "causal_attention_prefill_long_d512_f32",
                ),
            ]
            .into_iter()
            .find(|(p, _)| std::ptr::eq(*p, pipeline))
            .map_or("batched attention", |(_, name)| name);
            trace_dispatch_path(kernel, spec.seq, spec.q_heads, spec.head_dim);
        }
        let long_d512 = std::ptr::eq(pipeline, &self.causal_attention_prefill_long_d512_f32);
        if long_d512 && crate::runtime_flags::trace_prefill_enabled() {
            stderrln!(
                "prefill dispatch causal_attention_prefill_long_d512_f32 seq={} head_dim={}",
                spec.seq,
                spec.head_dim
            );
        }
        #[cfg(test)]
        if long_d512 {
            LONG_D512_DISPATCHES.with(|trace| {
                trace.borrow_mut().push((spec.seq, spec.head_dim));
            });
        }
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes the causal prefill attention bounded by a sliding window.
    ///
    /// # Errors
    ///
    /// Returns an error if the window or the dimensions exceed the kernels.
    pub(super) fn encode_windowed_attention_prefill(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buffer: &BufferRef,
        k_buffer: &BufferRef,
        v_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
    ) -> Result<()> {
        let window = spec.window.ok_or_else(|| {
            InferError::Config("windowed prefill without a window size".to_string())
        })?;
        if window == 0 {
            return Err(InferError::Dimension(
                "windowed prefill with an empty window".to_string(),
            ));
        }
        let spec = spec.with_effective_window(spec.seq);
        if spec.window.is_none() {
            return self.encode_causal_attention_prefill(
                encoder,
                q_buffer,
                k_buffer,
                v_buffer,
                output_buffer,
                spec,
            );
        }
        let dims = [
            checked_u32(spec.seq, "windowed attention seq")?,
            checked_u32(spec.q_heads, "windowed attention q_heads")?,
            checked_u32(spec.kv_heads, "windowed attention kv_heads")?,
            checked_u32(spec.head_dim, "windowed attention head_dim")?,
            checked_u32(window, "windowed attention window")?,
        ];
        let pipeline = if spec.seq <= 256 {
            &self.windowed_attention_prefill_f32
        } else if spec.seq <= 2048 {
            &self.windowed_attention_prefill_mid_f32
        } else {
            if spec.head_dim > 256 {
                return Err(InferError::Dimension(format!(
                    "resident windowed prefill seq={} head_dim={} unsupported (head_dim > 256)",
                    spec.seq, spec.head_dim
                )));
            }
            &self.windowed_attention_prefill_long_f32
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(q_buffer), 0);
        encoder.set_buffer(1, Some(k_buffer), 0);
        encoder.set_buffer(2, Some(v_buffer), 0);
        encoder.set_buffer(3, Some(output_buffer), 0);
        set_u32_bytes(encoder, 4, &dims, "windowed_prefill_dims")?;
        set_f32_bytes(
            encoder,
            5,
            &causal_prefill_scale_params(spec)?,
            "windowed_prefill_scale_params",
        )?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(spec.q_heads, "windowed attention grid_heads")?,
                checked_nsuint(spec.seq, "windowed attention grid_rows")?,
                1,
            ),
            MTLSize::new(FULL_ATTN_PREFILL_TG_WIDTH, 1, 1),
        );
        #[cfg(test)]
        // The long-prefill oracle counts one (sequence, head width, window)
        // trace per sliding layer. The Gemma replay hashes that same trace.
        if std::ptr::eq(pipeline, &self.windowed_attention_prefill_long_f32) {
            trace_dispatch_path(
                "windowed_attention_prefill_long_f32",
                spec.seq,
                spec.head_dim,
                window,
            );
        } else if spec.value_norm {
            let kernel = if std::ptr::eq(pipeline, &self.windowed_attention_prefill_f32) {
                "windowed_attention_prefill_f32"
            } else {
                "windowed_attention_prefill_mid_f32"
            };
            trace_dispatch_path(kernel, spec.seq, spec.q_heads, spec.head_dim);
        }
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Encodes the causal prefill attention with learned sinks `[q_heads]` (flint),
    /// windowed if `spec.window`. The `spec.seq` queries are the last of the
    /// `kv_rows` keys already written into `k_buffer`/`v_buffer` (chunk or
    /// extended prefix; `kv_rows == spec.seq` in a single chunk): Q and the
    /// output are local, K/V, causality and window are absolute.
    ///
    /// In d128 on bf16 K/V, the NAX with sinks if compiled (Q converted to
    /// bf16): without a window `SARAGOSSA_RUST_PREFILL_ATTN_NAX_SINKS`, with a
    /// window `SARAGOSSA_RUST_PREFILL_ATTN_NAX_WINDOW`.
    /// Otherwise, without a window in d128, the tiled Steel with sinks
    /// (`SARAGOSSA_RUST_FLINT_PREFILL_STEEL`); otherwise
    /// `attention_prefill_sink_f32`, one simdgroup per (Q head, position).
    /// `kv_bf16`: K/V stored in bf16, read by the bf16 twins of these two
    /// kernels (Q, output and sinks stay f32); the bf16 naive kernel replaces the
    /// bf16 Steel if it did not compile.
    ///
    /// # Errors
    ///
    /// Returns an error if `head_dim` is outside the kernel (32, 64, 128 or 256),
    /// if the GQA is invalid, if `kv_rows < spec.seq` or if a dimension
    /// overflows.
    pub(super) fn encode_attention_prefill_sink(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buffer: &BufferRef,
        k_buffer: &BufferRef,
        v_buffer: &BufferRef,
        output_buffer: &BufferRef,
        sinks_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        kv_rows: usize,
        kv_bf16: bool,
    ) -> Result<()> {
        if !matches!(spec.head_dim, 32 | 64 | 128 | 256)
            || spec.kv_heads == 0
            || !spec.q_heads.is_multiple_of(spec.kv_heads)
            || kv_rows < spec.seq
        {
            return Err(InferError::Dimension(format!(
                "prefill with sinks: head_dim={} q_heads={} kv_heads={} q={} kv={kv_rows} outside the kernel",
                spec.head_dim, spec.q_heads, spec.kv_heads, spec.seq
            )));
        }
        let nax = if spec.window.is_some() {
            self.attention_prefill_nax_sink_d128_window.as_ref()
        } else {
            self.attention_prefill_nax_sink_d128.as_ref()
        };
        if let Some(nax) = nax.filter(|_| kv_bf16 && spec.head_dim == STEEL_SINK_ATTN_D128_BD) {
            // The NAX reads Q, K and V in the same type: Q is converted to bf16
            // as for d256; an f32 K/V keeps the Steel (no TF32).
            let q_len = checked_len(spec.seq, spec.q_heads * spec.head_dim, "nax sinks q")?;
            let q_bf16 = self.private_bf16_buffer(q_len, "prefill_attn_nax_q_bf16")?;
            self.encode_f32_to_bf16(encoder, q_buffer, &q_bf16, q_len)?;
            let params = steel_attn_params(
                spec,
                nax.shape.block_q,
                nax.shape.block_k,
                kv_rows,
                "nax sinks d128 attention",
            )?;
            let grid_rows = checked_nsuint(spec.seq.div_ceil(nax.shape.block_q), "nax sinks NQ")?;
            let grid_heads = checked_nsuint(spec.q_heads, "nax sinks heads")?;
            encoder.set_compute_pipeline_state(&nax.pipeline);
            encoder.set_buffer(0, Some(&q_bf16), 0);
            encoder.set_buffer(1, Some(k_buffer), 0);
            encoder.set_buffer(2, Some(v_buffer), 0);
            encoder.set_buffer(3, Some(output_buffer), 0);
            encoder.set_bytes(
                4,
                std::mem::size_of::<SteelAttnParams>() as NSUInteger,
                (&params as *const SteelAttnParams).cast::<c_void>(),
            );
            encoder.set_buffer(7, Some(sinks_buffer), 0);
            if let Some(window) = spec.window {
                // The windowed pipeline is compiled with constant 305:
                // window relative to the K/V buffer, like `qL_off` (F6).
                let window = checked_i32(window, "nax sinks window")?;
                encoder.set_bytes(
                    9,
                    std::mem::size_of::<i32>() as NSUInteger,
                    (&window as *const i32).cast::<c_void>(),
                );
            }
            profile_dispatch();
            // `(NQ, H)` grid only: `attention_nax` ignores constant 304,
            // `NAX_SINK_ATTN_D128.head_major` stays false.
            encoder.dispatch_thread_groups(
                MTLSize::new(grid_rows, grid_heads, 1),
                MTLSize::new(32, nax.shape.simdgroups, 1),
            );
            post_dispatch_barrier(encoder);
            return Ok(());
        }
        let steel = if kv_bf16 {
            &self.attention_prefill_steel_sink_d128_kv_bf16
        } else {
            &self.attention_prefill_steel_sink_d128_f32
        };
        if let Some(pipeline) = steel.as_ref().filter(|_| {
            self.prefill_sink_steel
                && spec.window.is_none()
                && spec.head_dim == STEEL_SINK_ATTN_D128_BD
        }) {
            let params = steel_attn_params(
                spec,
                STEEL_ONLINE_BQ,
                STEEL_ONLINE_BK,
                kv_rows,
                "steel sinks d128 attention",
            )?;
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(q_buffer), 0);
            encoder.set_buffer(1, Some(k_buffer), 0);
            encoder.set_buffer(2, Some(v_buffer), 0);
            encoder.set_buffer(3, Some(output_buffer), 0);
            encoder.set_bytes(
                4,
                std::mem::size_of::<SteelAttnParams>() as NSUInteger,
                (&params as *const SteelAttnParams).cast::<c_void>(),
            );
            // The template seeds each row at `max = log2(e)*sink`, `sum = 1`
            // (base-2 softmax): the sink counts once, with no value.
            encoder.set_buffer(7, Some(sinks_buffer), 0);
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    checked_nsuint(spec.seq.div_ceil(STEEL_ONLINE_BQ), "steel sinks d128 NQ")?,
                    checked_nsuint(spec.q_heads, "steel sinks d128 heads")?,
                    1,
                ),
                MTLSize::new(32, 4, 1),
            );
            post_dispatch_barrier(encoder);
            return Ok(());
        }
        let dims = [
            checked_u32(spec.seq, "attention sinks seq")?,
            checked_u32(spec.q_heads, "attention sinks q_heads")?,
            checked_u32(spec.kv_heads, "attention sinks kv_heads")?,
            checked_u32(spec.head_dim, "attention sinks head_dim")?,
            checked_u32(spec.window.unwrap_or(0), "attention sinks window")?,
            checked_u32(kv_rows - spec.seq, "attention sinks q_off")?,
        ];
        encoder.set_compute_pipeline_state(if kv_bf16 {
            &self.attention_prefill_sink_bf16
        } else {
            &self.attention_prefill_sink_f32
        });
        encoder.set_buffer(0, Some(q_buffer), 0);
        encoder.set_buffer(1, Some(k_buffer), 0);
        encoder.set_buffer(2, Some(v_buffer), 0);
        encoder.set_buffer(3, Some(output_buffer), 0);
        set_u32_bytes(encoder, 4, &dims, "sink_prefill_dims")?;
        set_f32_bytes(
            encoder,
            5,
            &causal_prefill_scale_params(spec)?,
            "sink_prefill_scale_params",
        )?;
        encoder.set_buffer(6, Some(sinks_buffer), 0);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(spec.q_heads, "attention sinks grid_heads")?,
                checked_nsuint(spec.seq, "attention sinks grid_rows")?,
                1,
            ),
            MTLSize::new(FULL_ATTN_PREFILL_BATCH_LONG_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Causal attention of a prefill chunk: the `spec.seq` queries are the last of
    /// the `kv_rows` keys already written into `k_buffer`/`v_buffer`.
    /// The NAX bf16 scratch is sized on `kv_capacity` to stay a single entry of
    /// the scratch cache from one chunk to the next. Without `bf16_kv`, the whole
    /// prefix is reconverted there at each chunk (O(chunks^2) bytes); with it,
    /// the NAX reads this bf16 mirror, which the caller keeps up to date over
    /// `kv_rows` rows (`SARAGOSSA_RUST_PREFILL_KV_BF16_MIRROR`).
    ///
    /// # Errors
    ///
    /// Returns an error if the shape is outside the Steel/NAX d128/d256 scope.
    pub(super) fn encode_causal_attention_prefill_chunk(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buffer: &BufferRef,
        k_buffer: &BufferRef,
        v_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        kv_rows: usize,
        kv_capacity: usize,
        bf16_kv: Option<[&BufferRef; 2]>,
        allow_nax: bool,
    ) -> Result<()> {
        let spec = spec.with_effective_window(kv_rows);
        if kv_rows > kv_capacity
            || !self.encode_steel_causal_attention_prefill(
                encoder,
                q_buffer,
                k_buffer,
                v_buffer,
                output_buffer,
                spec,
                kv_rows,
                kv_capacity,
                bf16_kv,
                allow_nax,
            )?
        {
            return Err(InferError::Config(format!(
                "chunked prefill outside the Steel/NAX d128/d256 scope (q={} kv={kv_rows}/{kv_capacity})",
                spec.seq
            )));
        }
        Ok(())
    }

    /// Tells whether chunked attention is available for this shape.
    pub(super) fn causal_attention_prefill_chunk_supported(
        &self,
        spec: PrefillAttentionSpec,
    ) -> bool {
        let spec = spec.with_effective_window(spec.seq);
        crate::runtime_flags::prefill_attn_steel_d256_enabled()
            && spec.window.is_none()
            && prefill_attn_steel_shape_supported(spec)
            && (self.causal_attention_prefill_nax(spec).is_some()
                || (spec.head_dim == 256 && self.causal_attention_prefill_steel_d256_f32.is_some()))
    }

    /// The bf16 reader must match the layer dimension.
    pub(super) fn causal_attention_prefill_nax(
        &self,
        spec: PrefillAttentionSpec,
    ) -> Option<&NaxCausalAttention> {
        if crate::runtime_flags::decision_noncausal() {
            return (spec.head_dim == 256 && spec.window.is_none())
                .then_some(self.decision_attention_nax.as_ref())
                .flatten();
        }
        if !crate::runtime_flags::prefill_attn_steel_d256_enabled()
            || !prefill_attn_steel_shape_supported(spec)
        {
            return None;
        }
        match spec.head_dim {
            128 => self.causal_attention_prefill_nax_d128.as_ref(),
            256 => self.causal_attention_prefill_steel_nax_d256.as_ref(),
            _ => None,
        }
    }

    /// Encodes the Steel/NAX causal prefill attention when the shape, the
    /// flags and the pipelines allow it; `Ok(false)` encodes nothing, so the
    /// caller can fall back.
    pub(crate) fn encode_steel_causal_attention_prefill(
        &self,
        encoder: impl DispatchEncoder,
        q_buffer: &BufferRef,
        k_buffer: &BufferRef,
        v_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        kv_rows: usize,
        kv_capacity: usize,
        bf16_kv: Option<[&BufferRef; 2]>,
        allow_nax: bool,
    ) -> Result<bool> {
        // NOTE: the seq > 256 threshold is a perf choice of the single-block
        // prefill; a chunk always goes through the Steel/NAX, including the first
        // (kv_rows == seq): its capacity also covers the following chunks.
        let in_scope = if kv_rows > spec.seq || kv_capacity > spec.seq {
            prefill_attn_steel_shape_supported(spec)
        } else {
            prefill_attn_steel_supported(spec)
        };
        if !crate::runtime_flags::prefill_attn_steel_d256_enabled() || !in_scope {
            return Ok(false);
        }
        // NAX (neural accelerators) first: Q/K/V converted to bf16 as in
        // MLX; reading f32 (TF32) is slower than the f32 Steel.
        let nax_q;
        let nax_kv;
        let (pipeline, block_q, block_k, threads_y, q_in, k_in, v_in, head_major) = match self
            .causal_attention_prefill_nax(spec)
            .filter(|_| allow_nax)
        {
            Some(nax) => {
                let q_len = checked_len(spec.seq, spec.q_heads * spec.head_dim, "nax q")?;
                let q_bf16 = self.private_bf16_buffer(q_len, "prefill_attn_nax_q_bf16")?;
                self.encode_f32_to_bf16(encoder, q_buffer, &q_bf16, q_len)?;
                // bf16 mirror kept up to date by the caller: only Q is converted.
                let [k_bf16, v_bf16] = match bf16_kv {
                    Some(mirror) => mirror,
                    None => {
                        let kv_dim = checked_len(spec.kv_heads, spec.head_dim, "nax kv_dim")?;
                        let kv_len = checked_len(kv_rows, kv_dim, "nax kv")?;
                        let kv_capacity_len = checked_len(kv_capacity, kv_dim, "nax kv capacity")?;
                        nax_kv = [
                            self.private_bf16_buffer(kv_capacity_len, "prefill_attn_nax_k_bf16")?,
                            self.private_bf16_buffer(kv_capacity_len, "prefill_attn_nax_v_bf16")?,
                        ];
                        self.encode_f32_to_bf16(encoder, k_buffer, &nax_kv[0], kv_len)?;
                        self.encode_f32_to_bf16(encoder, v_buffer, &nax_kv[1], kv_len)?;
                        [nax_kv[0].as_ref(), nax_kv[1].as_ref()]
                    }
                };
                nax_q = q_bf16;
                (
                    &nax.pipeline,
                    nax.shape.block_q,
                    nax.shape.block_k,
                    nax.shape.simdgroups,
                    nax_q.as_ref(),
                    k_bf16,
                    v_bf16,
                    nax.shape.head_major,
                )
            }
            None => {
                // The existing f32 Steel is specialized for d256; d128 falls back to the naive kernel.
                if crate::runtime_flags::decision_noncausal() {
                    return Ok(false);
                }
                if spec.head_dim != 256 {
                    return Ok(false);
                }
                let Some(pipeline) = self.causal_attention_prefill_steel_d256_f32.as_ref() else {
                    return Ok(false);
                };
                (
                    pipeline,
                    STEEL_CAUSAL_ATTN_D256_BQ,
                    STEEL_CAUSAL_ATTN_D256_BK,
                    4,
                    q_buffer,
                    k_buffer,
                    v_buffer,
                    false,
                )
            }
        };
        let params = steel_attn_params(spec, block_q, block_k, kv_rows, "steel causal attention")?;
        let grid_rows = checked_nsuint(spec.seq.div_ceil(block_q), "steel causal NQ")?;
        let grid_heads = checked_nsuint(spec.q_heads, "steel causal heads")?;
        let grid = if head_major {
            MTLSize::new(grid_heads, grid_rows, 1)
        } else {
            MTLSize::new(grid_rows, grid_heads, 1)
        };
        encoder.bind_pipeline(pipeline)?;
        encoder.set_buffer(0, Some(q_in), 0);
        encoder.set_buffer(1, Some(k_in), 0);
        encoder.set_buffer(2, Some(v_in), 0);
        encoder.set_buffer(3, Some(output_buffer), 0);
        encoder.set_bytes(
            4,
            std::mem::size_of::<SteelAttnParams>() as NSUInteger,
            (&params as *const SteelAttnParams).cast::<c_void>(),
        );
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(grid, MTLSize::new(32, threads_y, 1));
        #[cfg(test)]
        if spec.value_norm {
            let kernel = if std::ptr::eq(q_in, q_buffer) {
                "causal_attention_prefill_steel"
            } else {
                "causal_attention_prefill_nax"
            };
            trace_dispatch_path(kernel, spec.seq, spec.q_heads, spec.head_dim);
        }
        post_dispatch_barrier(&encoder);
        Ok(true)
    }

    pub(super) fn encode_noncausal_attention_prefill(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buffer: &BufferRef,
        k_buffer: &BufferRef,
        v_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
    ) -> Result<()> {
        if crate::runtime_flags::decision_noncausal()
            && self.encode_steel_causal_attention_prefill(
                encoder,
                q_buffer,
                k_buffer,
                v_buffer,
                output_buffer,
                spec,
                spec.seq,
                spec.seq,
                None,
                true,
            )?
        {
            return Ok(());
        }
        if self.encode_steel_noncausal_attention_prefill(
            encoder,
            q_buffer,
            k_buffer,
            v_buffer,
            output_buffer,
            spec,
            spec.seq,
        )? {
            return Ok(());
        }
        // Limits of the f32 fallback only: the d64 Steel also accepts the long
        // sequences of the other users of the non-causal attention.
        if spec.seq == 0 || spec.seq > 2048 || spec.head_dim == 0 || spec.head_dim > 256 {
            return Err(InferError::Dimension(
                "non-causal f32 attention: seq 1..=2048 and head_dim 1..=256 required".into(),
            ));
        }
        let dims = [
            checked_u32(spec.seq, "attention seq")?,
            checked_u32(spec.q_heads, "attention q_heads")?,
            checked_u32(spec.kv_heads, "attention kv_heads")?,
            checked_u32(spec.head_dim, "attention head_dim")?,
        ];
        encoder.set_compute_pipeline_state(&self.noncausal_attention_prefill_f32);
        encoder.set_buffer(0, Some(q_buffer), 0);
        encoder.set_buffer(1, Some(k_buffer), 0);
        encoder.set_buffer(2, Some(v_buffer), 0);
        encoder.set_buffer(3, Some(output_buffer), 0);
        set_u32_bytes(encoder, 4, &dims, "noncausal_prefill_dims")?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(spec.q_heads, "attention q_heads")?,
                checked_nsuint(spec.seq, "attention seq")?,
                1,
            ),
            MTLSize::new(FULL_ATTN_PREFILL_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Non-causal attention where only the first `key_rows` keys count: the
    /// trailing keys are masked, all queries are still computed (final padding
    /// frame of the diarization). Requires the d64 Steel.
    #[cfg(any(feature = "stt", feature = "diar"))]
    #[expect(clippy::too_many_arguments, reason = "buffers d'attention + spec")]
    pub(super) fn encode_noncausal_attention_prefill_keys(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buffer: &BufferRef,
        k_buffer: &BufferRef,
        v_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        key_rows: usize,
    ) -> Result<()> {
        if key_rows == spec.seq {
            return self.encode_noncausal_attention_prefill(
                encoder,
                q_buffer,
                k_buffer,
                v_buffer,
                output_buffer,
                spec,
            );
        }
        if key_rows == 0
            || key_rows > spec.seq
            || !self.encode_steel_noncausal_attention_prefill(
                encoder,
                q_buffer,
                k_buffer,
                v_buffer,
                output_buffer,
                spec,
                key_rows,
            )?
        {
            return Err(InferError::Config(format!(
                "masked-key attention: Steel d64 and 1..={} keys required, got {key_rows}",
                spec.seq
            )));
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "buffers d'attention + spec")]
    fn encode_steel_noncausal_attention_prefill(
        &self,
        encoder: &ComputeCommandEncoderRef,
        q_buffer: &BufferRef,
        k_buffer: &BufferRef,
        v_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        key_rows: usize,
    ) -> Result<bool> {
        let Some(pipeline) = self.steel_attention_f32_bq32_bk32_bd64.as_ref() else {
            return Ok(false);
        };
        if spec.head_dim != STEEL_ATTN_BD {
            return Ok(false);
        }
        let n_q = spec.seq.div_ceil(STEEL_ATTN_BQ);
        let mut params = steel_attn_params(
            spec,
            STEEL_ATTN_BQ,
            STEEL_ATTN_BK,
            spec.seq,
            "steel attention",
        )?;
        if key_rows < spec.seq {
            // Without a causal mask, `qL_off` is ignored: reducing kL bounds the
            // key loop and masks the rest of the last block (`kL_rem`).
            params.k_l = checked_i32(key_rows, "steel attention kL")?;
            params.n_k = checked_i32(key_rows.div_ceil(STEEL_ATTN_BK), "steel attention")?;
            params.n_k_aligned = checked_i32(key_rows / STEEL_ATTN_BK, "steel attention")?;
            params.k_l_rem = checked_i32(key_rows % STEEL_ATTN_BK, "steel attention")?;
        }
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(q_buffer), 0);
        encoder.set_buffer(1, Some(k_buffer), 0);
        encoder.set_buffer(2, Some(v_buffer), 0);
        encoder.set_buffer(3, Some(output_buffer), 0);
        encoder.set_bytes(
            4,
            std::mem::size_of::<SteelAttnParams>() as NSUInteger,
            (&params as *const SteelAttnParams).cast::<c_void>(),
        );
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(n_q, "steel attention NQ")?,
                checked_nsuint(spec.q_heads, "steel attention heads")?,
                1,
            ),
            MTLSize::new(32, 4, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(true)
    }
}

pub(super) fn checked_i32(value: usize, label: &'static str) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| InferError::Dimension(format!("{label}={value} exceeds the i32 capacity")))
}

pub(super) fn checked_i64(value: usize) -> Result<i64> {
    i64::try_from(value)
        .map_err(|_| InferError::Dimension(format!("{value} exceeds the i64 capacity")))
}

pub(super) fn steel_attn_params(
    spec: PrefillAttentionSpec,
    block_q: usize,
    block_k: usize,
    kv_rows: usize,
    label: &'static str,
) -> Result<SteelAttnParams> {
    steel_attn_layout(
        [spec.seq, kv_rows],
        [spec.q_heads, spec.kv_heads, spec.head_dim],
        [block_q, block_k],
        causal_prefill_scale_params(spec)?[0],
        label,
    )
}

// Online attention supplies its own scale (including completed-P) and has
// no RoPE or projection parameters. Share the chunk offsets and strides.
fn steel_attn_layout(
    [seq, kv_rows]: [usize; 2],
    [q_heads, kv_heads, head_dim]: [usize; 3],
    [block_q, block_k]: [usize; 2],
    scale: f32,
    label: &'static str,
) -> Result<SteelAttnParams> {
    if kv_rows < seq {
        return Err(InferError::Dimension(format!(
            "{label} kv_rows={kv_rows} < q_rows={seq}"
        )));
    }
    if kv_heads == 0 || q_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(InferError::Dimension(format!(
            "{label} invalid heads q_heads={q_heads} kv_heads={kv_heads}"
        )));
    }
    let q_dim = checked_len(q_heads, head_dim, "steel attention q_dim")?;
    let kv_dim = checked_len(kv_heads, head_dim, "steel attention kv_dim")?;
    let n_q = seq.div_ceil(block_q);
    let n_k = kv_rows.div_ceil(block_k);
    let n_q_aligned = seq / block_q;
    let n_k_aligned = kv_rows / block_k;
    Ok(SteelAttnParams {
        b: 1,
        h: checked_i32(q_heads, "steel attention heads")?,
        d: checked_i32(head_dim, "steel attention head_dim")?,
        q_l: checked_i32(seq, "steel attention qL")?,
        k_l: checked_i32(kv_rows, "steel attention kL")?,
        gqa_factor: checked_i32(q_heads / kv_heads, "steel attention gqa")?,
        scale,
        n_q: checked_i32(n_q, label)?,
        n_k: checked_i32(n_k, label)?,
        n_q_aligned: checked_i32(n_q_aligned, label)?,
        n_k_aligned: checked_i32(n_k_aligned, label)?,
        q_l_rem: checked_i32(seq - n_q_aligned * block_q, label)?,
        k_l_rem: checked_i32(kv_rows - n_k_aligned * block_k, label)?,
        // MLX convention: the queries are aligned to the end of the keys.
        q_l_off: checked_i32(kv_rows - seq, label)?,
        q_strides: [
            checked_i64(checked_len(seq, q_dim, "steel attention Q batch stride")?)?,
            checked_i64(head_dim)?,
            checked_i64(q_dim)?,
        ],
        k_strides: [
            checked_i64(checked_len(
                kv_rows,
                kv_dim,
                "steel attention K batch stride",
            )?)?,
            checked_i64(head_dim)?,
            checked_i64(kv_dim)?,
        ],
        v_strides: [
            checked_i64(checked_len(
                kv_rows,
                kv_dim,
                "steel attention V batch stride",
            )?)?,
            checked_i64(head_dim)?,
            checked_i64(kv_dim)?,
        ],
        o_strides: [
            checked_i64(checked_len(seq, q_dim, "steel attention O batch stride")?)?,
            checked_i64(head_dim)?,
            checked_i64(q_dim)?,
        ],
    })
}

pub(super) fn causal_prefill_scale_params(spec: PrefillAttentionSpec) -> Result<[f32; 2]> {
    if !spec.attn_scalar.is_finite() || spec.attn_scalar <= 0.0 {
        return Err(InferError::Dimension(format!(
            "attention attn_scalar={} invalid",
            spec.attn_scalar
        )));
    }
    let custom = f32::from(spec.attn_scalar != spec.head_dim as f32);
    Ok([spec.attn_scalar.sqrt().recip(), custom])
}

#[test]
fn row_norm_projection_layout_golden() -> Result<()> {
    let scales = [0.0, 0.75, 1.5];
    let q = RowRmsNorm::ScaledBf16 {
        heads: 48,
        row_scale: &scales,
    };
    let plan = q.plan([3, 11908, 128])?;
    assert_eq!(plan.dimensions(), [128, 11908, 48]);
    assert_eq!((plan.groups, plan.aux_len, plan.width), (48, 48, 6144));
    assert_eq!(plan.row_scale, Some(scales.as_slice()));
    assert!(q.plan([2, 11908, 128]).is_err());
    assert!(q.plan([3, 6143, 128]).is_err());

    // Distinct B and C gains, with a suffix of unnormalized angles.
    let bc = RowRmsNorm::Paired {
        rank: 4,
        offset: 6288,
    };
    let plan = bc.plan([3, 7344, 128])?;
    assert_eq!(plan.dimensions(), [128, 4, 6288, 7344]);
    assert_eq!((plan.groups, plan.aux_len, plan.width), (8, 128, 1024));
    assert_eq!(plan.row_scale, None);
    assert!(bc.plan([3, 7311, 128]).is_err());
    assert!(bc.plan([0, 7344, 128]).is_err());
    assert!(bc.plan([1, usize::MAX, 128]).is_err());
    Ok(())
}
