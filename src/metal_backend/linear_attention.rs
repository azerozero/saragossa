//! Metal orchestration of the linear-attention steps.

#[cfg(feature = "devtools")]
use crate::metal_backend::{at_encoder_stage, EncoderStageHook};

use super::resident_buffers::GpuElement;
use super::*;

/// Rows reserved in the SSM journal (`LINEAR_ATTN_JOURNAL_ROWS` in
/// `kernels.metal`): 8 captures plus the final row of the chain scan, up to
/// 16 rows of a DFlash verification tree (B ≤ 15).
/// NOTE: fixed layout shared by the chain journal (MTP/DFlash, opt-in) and
/// the tree journal: the chain fills only its first 9 rows, with scan and
/// replay computing the same offsets from this single constant.
pub(super) const LINEAR_ATTN_JOURNAL_ROWS: usize = 16;

/// A series of `rows` captures switches to journal mode when the fused f32 scan
/// will write it (same eligibility as the row path) and the journal fits in
/// the `ssm` of capture 1. Decided once at allocation and stored in
/// `ssm_journal`: encoding and restore read this marker.
fn linear_capture_journal(state: &LinearAttentionMetalState, rows: usize) -> bool {
    let journal_len = state
        .num_value_heads
        .checked_mul(state.value_head_dim + state.key_head_dim + 1)
        .and_then(|per_row| per_row.checked_mul(LINEAR_ATTN_JOURNAL_ROWS));
    linear_capture_journal_enabled()
        && !state.ssm_bf16
        && state.conv_kernel_dim == 4
        && state.key_head_dim == 128
        && state.value_head_dim == 128
        && linear_delta_dk128_enabled()
        && linear_rows_batched_enabled()
        && linear_rows_seq_delta_enabled()
        && (2..=MetalExecutor::LINEAR_ATTN_SEQ_MAX_CAPTURES).contains(&rows)
        && journal_len.is_some_and(|len| len <= state.ssm_len)
}

/// Shape of a linear state as seen by the tree-journal eligibility check.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearTreeShape {
    pub(crate) ssm_bf16: bool,
    pub(crate) conv_kernel_dim: usize,
    pub(crate) key_head_dim: usize,
    pub(crate) value_head_dim: usize,
    pub(crate) num_value_heads: usize,
    pub(crate) ssm_len: usize,
}

/// Reason a tree of `rows` rows is refused on a state of shape `shape`
/// (`None`: supported). f32 dk128 tree scan and batched k4 conv (`kernels`),
/// journal of `rows ≤ LINEAR_ATTN_JOURNAL_ROWS` rows fitting in the `ssm`
/// of capture 0. Independent of the chain journal flag.
pub(crate) fn linear_tree_refusal(
    shape: LinearTreeShape,
    rows: usize,
    kernels: bool,
) -> Option<String> {
    let journal_len = shape
        .num_value_heads
        .checked_mul(shape.value_head_dim + shape.key_head_dim + 1)
        .and_then(|per_row| per_row.checked_mul(LINEAR_ATTN_JOURNAL_ROWS));
    if !(2..=LINEAR_ATTN_JOURNAL_ROWS).contains(&rows) {
        return Some(format!(
            "{rows} rows exceed the {LINEAR_ATTN_JOURNAL_ROWS}-row tree journal (B ≤ {})",
            LINEAR_ATTN_JOURNAL_ROWS - 1
        ));
    }
    if shape.ssm_bf16 {
        return Some("bf16 SSM state".to_string());
    }
    if shape.conv_kernel_dim != 4 || shape.key_head_dim != 128 || shape.value_head_dim != 128 {
        return Some(format!(
            "conv k{} dk{}/dv{} (expected k4 dk128/dv128)",
            shape.conv_kernel_dim, shape.key_head_dim, shape.value_head_dim
        ));
    }
    if !kernels {
        return Some("delta dk128 or batched linear path disabled".to_string());
    }
    if journal_len.is_none_or(|len| len > shape.ssm_len) {
        return Some("tree journal larger than the SSM state".to_string());
    }
    None
}

/// Refusal of a tree of `rows` rows for this state (see [`linear_tree_refusal`]).
pub(crate) fn linear_tree_journal_refusal(
    state: &LinearAttentionMetalState,
    rows: usize,
) -> Option<String> {
    linear_tree_refusal(
        LinearTreeShape {
            ssm_bf16: state.ssm_bf16,
            conv_kernel_dim: state.conv_kernel_dim,
            key_head_dim: state.key_head_dim,
            value_head_dim: state.value_head_dim,
            num_value_heads: state.num_value_heads,
            ssm_len: state.ssm_len,
        },
        rows,
        linear_delta_dk128_enabled() && linear_rows_batched_enabled(),
    )
}

/// True if the state supports a tree of `rows` rows.
pub(crate) fn linear_tree_journal_supported(
    state: &LinearAttentionMetalState,
    rows: usize,
) -> bool {
    linear_tree_journal_refusal(state, rows).is_none()
}

type LinearAttentionStateCaptures = (
    Vec<Option<Vec<LinearAttentionMetalState>>>,
    Vec<resident_buffers::ScratchLease>,
);

/// Sources `(buffer, byte offset)` of ONE row of the linear-attn step: qkv (conv
/// input), z (rms-gate), beta and gate (norms/gates). The solo concat,
/// pair and z+beta+gate variants, like the rows of a multi-stream step,
/// differ only by these views.
pub(super) struct LinearAttnRowSources<'a> {
    pub(super) qkv: (&'a BufferRef, u64),
    pub(super) z: (&'a BufferRef, u64),
    pub(super) beta: (&'a BufferRef, u64),
    pub(super) gate: (&'a BufferRef, u64),
}

impl<'a> LinearAttnRowSources<'a> {
    /// Views of one row of the concatenated projection `[qkv | z | beta | gate]`
    /// starting at element `row_base`.
    pub(super) fn concat(
        buffer: &'a BufferRef,
        row_base: usize,
        conv_dim: usize,
        value_dim: usize,
        spec: LinearAttentionStepSpec,
    ) -> Result<Self> {
        let at = |elements: Option<usize>, label: &'static str| {
            elements
                .ok_or_else(|| InferError::Dimension(format!("{label} overflows")))
                .and_then(|elements| byte_offset_f32(elements, label))
        };
        let z = row_base.checked_add(conv_dim);
        let beta = z.and_then(|value| value.checked_add(value_dim));
        let gate = beta.and_then(|value| value.checked_add(spec.num_value_heads));
        Ok(Self {
            qkv: (buffer, at(Some(row_base), "linear-attn qkv offset")?),
            z: (buffer, at(z, "linear-attn z offset")?),
            beta: (buffer, at(beta, "linear-attn beta offset")?),
            gate: (buffer, at(gate, "linear-attn gate offset")?),
        })
    }
}

/// Per-row weights of the linear-attn core, shared by the concat and dense variants.
#[derive(Clone, Copy)]
pub(super) struct LinearAttnCoreWeights<'a> {
    conv_weight: &'a BufferRef,
    a_log: &'a BufferRef,
    dt_bias: &'a BufferRef,
    norm_weight: &'a BufferRef,
}

impl<'a> LinearAttnCoreWeights<'a> {
    pub(super) fn from_full(weights: &'a MetalLinearAttnResidentWeights) -> Self {
        Self {
            conv_weight: &weights.conv_weight,
            a_log: &weights.a_log,
            dt_bias: &weights.dt_bias,
            norm_weight: &weights.norm_weight,
        }
    }

    pub(super) fn from_dense(weights: &'a MetalLinearAttnResidentDenseWeights) -> Self {
        Self {
            conv_weight: &weights.conv_weight,
            a_log: &weights.a_log,
            dt_bias: &weights.dt_bias,
            norm_weight: &weights.norm_weight,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding wrappers: buffers, dimensions and offsets stay explicit"
)]
impl MetalExecutor {
    fn buffer_from_linear_ssm_seed(
        &self,
        seed: &[f32],
        bf16: bool,
        label: &'static str,
    ) -> Result<metal::Buffer> {
        if bf16 {
            return self.buffer_from_f32_as_bf16(seed, label);
        }
        self.buffer_from_f32(seed, label)
    }

    /// Captures of `rows` rows per linear layer. `tree`: series of a verification
    /// tree (tree journal, one conv window per row, see the field
    /// `tree` of [`LinearAttentionMetalState`]), refused if a layer does not
    /// support it ([`linear_tree_journal_supported`]).
    pub(crate) fn lease_linear_attn_state_captures(
        &self,
        scratch: &resident_buffers::ScratchPool,
        states: &[Option<&LinearAttentionMetalState>],
        rows: usize,
        tree: bool,
    ) -> Result<LinearAttentionStateCaptures> {
        let _ = self;
        if rows == 0 {
            return Err(InferError::Dimension(
                "empty linear-attn rows captures".to_string(),
            ));
        }
        let mut leases = Vec::new();
        let mut captures = Vec::with_capacity(states.len());
        for state in states {
            let Some(state) = state else {
                captures.push(None);
                continue;
            };
            if tree && !linear_tree_journal_supported(state, rows) {
                return Err(InferError::Config(format!(
                    "unsupported linear-attn tree captures ({rows} rows, ssm bf16={}, conv k{}, dk{}/dv{})",
                    state.ssm_bf16, state.conv_kernel_dim, state.key_head_dim, state.value_head_dim
                )));
            }
            let journal = !tree && linear_capture_journal(state, rows);
            let mut rows_out: Vec<LinearAttentionMetalState> = Vec::with_capacity(rows);
            for row in 0..rows {
                let conv = scratch.lease(state.conv_len, GpuElement::F32)?;
                let ssm_element = if state.ssm_bf16 {
                    GpuElement::Bf16
                } else {
                    GpuElement::F32
                };
                // Tree: only the `ssm` of capture 0 (journal) is used; the others
                // share it without ever touching it (no extra lease or memory).
                let (ssm, ssm_lease) = match rows_out.first() {
                    Some(first) if tree => (first.ssm.clone(), None),
                    _ => {
                        let lease = scratch.lease(state.ssm_len, ssm_element)?;
                        (lease.tensor().buffer().clone(), Some(lease))
                    }
                };
                rows_out.push(LinearAttentionMetalState {
                    conv: conv.tensor().buffer().clone(),
                    ssm,
                    conv_len: state.conv_len,
                    ssm_len: state.ssm_len,
                    conv_dim: state.conv_dim,
                    conv_kernel_dim: state.conv_kernel_dim,
                    num_value_heads: state.num_value_heads,
                    value_head_dim: state.value_head_dim,
                    key_head_dim: state.key_head_dim,
                    ssm_bf16: state.ssm_bf16,
                    ssm_journal: journal && row == 0,
                    tree,
                });
                leases.push(conv);
                leases.extend(ssm_lease);
            }
            captures.push(Some(rows_out));
        }
        Ok((captures, leases))
    }

    fn encode_capture_linear_attn_state(
        &self,
        encoder: impl DispatchEncoder,
        state: &LinearAttentionMetalState,
        capture: &LinearAttentionMetalState,
    ) -> Result<()> {
        // Copy of a full state: a journal series expects it only from the scan.
        if capture.ssm_journal || capture.tree {
            return Err(InferError::Config(
                "journaled linear-attn capture outside the fused scan".to_string(),
            ));
        }
        self.encode_capture_linear_attn_conv_state(encoder, state, capture)?;
        self.encode_capture_linear_attn_ssm_state(encoder, state, capture)
    }

    fn encode_capture_linear_attn_ssm_state(
        &self,
        encoder: impl DispatchEncoder,
        state: &LinearAttentionMetalState,
        capture: &LinearAttentionMetalState,
    ) -> Result<()> {
        if state.ssm_bf16 {
            return self.encode_copy_u16(encoder, &state.ssm, &capture.ssm, state.ssm_len);
        }
        self.encode_copy_with_offsets(encoder, &state.ssm, 0, &capture.ssm, 0, state.ssm_len)
    }

    /// Encodes (without commit) the capture of each `(state, capture)`: pre-cycle
    /// capture of the GPU MTP block, conditionally restored on GPU.
    pub(crate) fn encode_capture_linear_attn_states(
        &self,
        encoder: impl DispatchEncoder,
        pairs: &[(&LinearAttentionMetalState, &LinearAttentionMetalState)],
    ) -> Result<()> {
        for (state, capture) in pairs {
            self.encode_capture_linear_attn_state(encoder, state, capture)?;
        }
        Ok(())
    }

    fn encode_capture_linear_attn_conv_state(
        &self,
        encoder: impl DispatchEncoder,
        state: &LinearAttentionMetalState,
        capture: &LinearAttentionMetalState,
    ) -> Result<()> {
        if state.conv_len != capture.conv_len
            || state.ssm_len != capture.ssm_len
            || state.ssm_bf16 != capture.ssm_bf16
        {
            return Err(InferError::Shape(format!(
                "linear-attn capture: capture conv={}/ssm={}/bf16={} ≠ state conv={}/ssm={}/bf16={}",
                capture.conv_len,
                capture.ssm_len,
                capture.ssm_bf16,
                state.conv_len,
                state.ssm_len,
                state.ssm_bf16
            )));
        }
        self.encode_copy_with_offsets(encoder, &state.conv, 0, &capture.conv, 0, state.conv_len)
    }

    /// Runs the cached linear attention step with a GPU-resident SSM state.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions diverge or if Metal fails.
    pub(crate) fn linear_attention_cached_step_resident(
        &self,
        input: &Tensor,
        in_proj_qkv: &Linear,
        in_proj_z: &Linear,
        in_proj_b: &Linear,
        in_proj_a: &Linear,
        out_proj: &Linear,
        conv_weight: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        norm_weight: &Tensor,
        conv_state_seed: &[f32],
        ssm_state_seed: &[f32],
        state: &mut Option<LinearAttentionMetalState>,
        spec: LinearAttentionStepSpec,
    ) -> Result<Tensor> {
        ensure_biasless(in_proj_qkv, "linear_attn.in_proj_qkv")?;
        ensure_biasless(in_proj_z, "linear_attn.in_proj_z")?;
        ensure_biasless(in_proj_b, "linear_attn.in_proj_b")?;
        ensure_biasless(in_proj_a, "linear_attn.in_proj_a")?;
        ensure_biasless(out_proj, "linear_attn.out_proj")?;
        let (batch, in_dim) = input.as_matrix()?;
        if batch != 1 {
            return Err(InferError::Dimension(format!(
                "resident linear-attn Metal expects batch=1, got {batch}"
            )));
        }
        let (key_dim, value_dim, conv_dim) = spec.dimensions()?;
        let keep = spec.conv_kernel_dim - 1;
        let conv_len = checked_len(keep, conv_dim, "linear-attn conv state")?;
        let ssm_len = checked_len(
            checked_len(
                spec.num_value_heads,
                spec.value_head_dim,
                "linear-attn state heads",
            )?,
            spec.key_head_dim,
            "linear-attn state",
        )?;
        if conv_state_seed.len() != conv_len || ssm_state_seed.len() != ssm_len {
            return Err(InferError::Dimension(format!(
                "resident linear-attn seed conv={}, ssm={}, expected conv={conv_len}, ssm={ssm_len}",
                conv_state_seed.len(),
                ssm_state_seed.len()
            )));
        }
        expect_linear_shape(
            in_proj_qkv.weight(),
            conv_dim,
            in_dim,
            "linear_attn.in_proj_qkv",
        )?;
        expect_linear_shape(
            in_proj_z.weight(),
            value_dim,
            in_dim,
            "linear_attn.in_proj_z",
        )?;
        expect_linear_shape(
            in_proj_b.weight(),
            spec.num_value_heads,
            in_dim,
            "linear_attn.in_proj_b",
        )?;
        expect_linear_shape(
            in_proj_a.weight(),
            spec.num_value_heads,
            in_dim,
            "linear_attn.in_proj_a",
        )?;
        expect_linear_in(out_proj.weight(), value_dim, "linear_attn.out_proj")?;
        match conv_weight.shape() {
            [channels, kernel, one]
                if *channels == conv_dim && *kernel == spec.conv_kernel_dim && *one == 1 => {}
            [channels, one, kernel]
                if *channels == conv_dim && *one == 1 && *kernel == spec.conv_kernel_dim => {}
            shape => {
                return Err(InferError::Dimension(format!(
                    "resident linear_attn.conv1d.weight expected [{conv_dim},{},1] or [{conv_dim},1,{}], got {shape:?}",
                    spec.conv_kernel_dim, spec.conv_kernel_dim
                )))
            }
        }
        let a_log = dense_vector(a_log, spec.num_value_heads, "linear_attn.A_log")?;
        let dt_bias = dense_vector(dt_bias, spec.num_value_heads, "linear_attn.dt_bias")?;
        let norm_weight =
            dense_vector(norm_weight, spec.value_head_dim, "linear_attn.norm.weight")?;
        let out_dim = linear_out_dim(out_proj.weight())?;
        self.ensure_linear_attention_metal_state(
            state,
            conv_state_seed,
            ssm_state_seed,
            conv_dim,
            conv_len,
            ssm_len,
            spec,
        )?;
        let Some(state) = state.as_ref() else {
            return Err(InferError::Metal(
                "resident linear-attn state not initialized".to_string(),
            ));
        };

        let input_buffer = self.upload_f32_buffer(input.data(), "linear_attn_input")?;
        let output_buffer = self.new_f32_buffer(out_dim, "linear_attn_output")?;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_linear_attn_resident(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            &output_buffer,
            LinearAttnResidentWeights {
                in_proj_qkv,
                in_proj_z,
                in_proj_b,
                in_proj_a,
                out_proj,
                conv_weight,
                a_log,
                dt_bias,
                norm_weight,
            },
            state,
            spec,
            LinearAttnResidentDims {
                in_dim,
                conv_dim,
                value_dim,
                key_dim,
            },
        )?;
        encoder_guard.end();
        set_commit_label("lin_step_res");
        commit_and_wait(command_buffer)?;

        let output = read_f32_buffer(&output_buffer, out_dim)?;
        Tensor::from_vec(vec![1, out_dim], output)
    }

    /// Runs several linear-attn positions as a batch: the projections and the
    /// output are encoded as a batch, while the conv/SSM scan stays ordered.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions diverge or if Metal fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the resident single-step wrapper"
    )]
    pub(crate) fn linear_attention_cached_batch_resident(
        &self,
        input: &Tensor,
        in_proj_qkv: &Linear,
        in_proj_z: &Linear,
        in_proj_b: &Linear,
        in_proj_a: &Linear,
        out_proj: &Linear,
        conv_weight: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        norm_weight: &Tensor,
        conv_state_seed: &[f32],
        ssm_state_seed: &[f32],
        state: &mut Option<LinearAttentionMetalState>,
        spec: LinearAttentionStepSpec,
    ) -> Result<Tensor> {
        ensure_biasless(in_proj_qkv, "linear_attn.in_proj_qkv")?;
        ensure_biasless(in_proj_z, "linear_attn.in_proj_z")?;
        ensure_biasless(in_proj_b, "linear_attn.in_proj_b")?;
        ensure_biasless(in_proj_a, "linear_attn.in_proj_a")?;
        ensure_biasless(out_proj, "linear_attn.out_proj")?;
        let (batch, in_dim) = input.as_matrix()?;
        if batch == 0 {
            return Err(InferError::Dimension(
                "empty resident linear-attn batch".to_string(),
            ));
        }
        let (key_dim, value_dim, conv_dim) = spec.dimensions()?;
        let keep = spec.conv_kernel_dim - 1;
        let conv_len = checked_len(keep, conv_dim, "linear-attn conv state")?;
        let ssm_len = checked_len(
            checked_len(
                spec.num_value_heads,
                spec.value_head_dim,
                "linear-attn state heads",
            )?,
            spec.key_head_dim,
            "linear-attn state",
        )?;
        if conv_state_seed.len() != conv_len || ssm_state_seed.len() != ssm_len {
            return Err(InferError::Dimension(format!(
                "resident linear-attn seed conv={}, ssm={}, expected conv={conv_len}, ssm={ssm_len}",
                conv_state_seed.len(),
                ssm_state_seed.len()
            )));
        }
        expect_linear_shape(
            in_proj_qkv.weight(),
            conv_dim,
            in_dim,
            "linear_attn.in_proj_qkv",
        )?;
        expect_linear_shape(
            in_proj_z.weight(),
            value_dim,
            in_dim,
            "linear_attn.in_proj_z",
        )?;
        expect_linear_shape(
            in_proj_b.weight(),
            spec.num_value_heads,
            in_dim,
            "linear_attn.in_proj_b",
        )?;
        expect_linear_shape(
            in_proj_a.weight(),
            spec.num_value_heads,
            in_dim,
            "linear_attn.in_proj_a",
        )?;
        expect_linear_in(out_proj.weight(), value_dim, "linear_attn.out_proj")?;
        match conv_weight.shape() {
            [channels, kernel, one]
                if *channels == conv_dim && *kernel == spec.conv_kernel_dim && *one == 1 => {}
            [channels, one, kernel]
                if *channels == conv_dim && *one == 1 && *kernel == spec.conv_kernel_dim => {}
            shape => {
                return Err(InferError::Dimension(format!(
                    "resident linear_attn.conv1d.weight expected [{conv_dim},{},1] or [{conv_dim},1,{}], got {shape:?}",
                    spec.conv_kernel_dim, spec.conv_kernel_dim
                )))
            }
        }
        let a_log = dense_vector(a_log, spec.num_value_heads, "linear_attn.A_log")?;
        let dt_bias = dense_vector(dt_bias, spec.num_value_heads, "linear_attn.dt_bias")?;
        let norm_weight =
            dense_vector(norm_weight, spec.value_head_dim, "linear_attn.norm.weight")?;
        let out_dim = linear_out_dim(out_proj.weight())?;
        self.ensure_linear_attention_metal_state(
            state,
            conv_state_seed,
            ssm_state_seed,
            conv_dim,
            conv_len,
            ssm_len,
            spec,
        )?;
        let Some(state) = state.as_ref() else {
            return Err(InferError::Metal(
                "resident linear-attn state not initialized".to_string(),
            ));
        };
        let input_buffer = self.upload_f32_buffer(input.data(), "linear_attn_batch_input")?;
        let qkv_buffer = self.private_f32_buffer(
            checked_len(batch, conv_dim, "linear-attn batch qkv")?,
            "linear_attn_batch_qkv",
        )?;
        let z_buffer = self.private_f32_buffer(
            checked_len(batch, value_dim, "linear-attn batch z")?,
            "linear_attn_batch_z",
        )?;
        let beta_input_buffer = self.private_f32_buffer(
            checked_len(batch, spec.num_value_heads, "linear-attn batch beta input")?,
            "linear_attn_batch_beta_input",
        )?;
        let gate_input_buffer = self.private_f32_buffer(
            checked_len(batch, spec.num_value_heads, "linear-attn batch gate input")?,
            "linear_attn_batch_gate_input",
        )?;
        let conv_weight_buffer =
            self.cached_buffer_from_f32(conv_weight.data(), "linear_attn_conv_weight")?;
        let a_log_buffer = self.cached_buffer_from_f32(a_log, "linear_attn_a_log")?;
        let dt_bias_buffer = self.cached_buffer_from_f32(dt_bias, "linear_attn_dt_bias")?;
        let norm_weight_buffer =
            self.cached_buffer_from_f32(norm_weight, "linear_attn_norm_weight")?;
        let gated_batch_buffer = self.private_f32_buffer(
            checked_len(batch, value_dim, "linear-attn batch gated")?,
            "linear_attn_batch_gated",
        )?;
        let output_buffer = self.new_f32_buffer(
            checked_len(batch, out_dim, "linear-attn batch output")?,
            "linear_attn_batch_output",
        )?;
        let use_seq_delta_batch = linear_delta_dk128_enabled() && spec.key_head_dim == 128;
        let mut owned_buffers = Vec::new();

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            batch,
            in_dim,
            in_proj_qkv.weight(),
            &qkv_buffer,
        )?;
        self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            batch,
            in_dim,
            in_proj_z.weight(),
            &z_buffer,
        )?;
        self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            batch,
            in_dim,
            in_proj_b.weight(),
            &beta_input_buffer,
        )?;
        self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &input_buffer,
            batch,
            in_dim,
            in_proj_a.weight(),
            &gate_input_buffer,
        )?;
        if use_seq_delta_batch {
            let conv_out_buffer = self.private_f32_buffer(
                checked_len(batch, conv_dim, "linear-attn batch conv_out")?,
                "linear_attn_batch_conv_out_seq",
            )?;
            let q_norm_buffer = self.private_f32_buffer(
                checked_len(batch, key_dim, "linear-attn batch q_norm")?,
                "linear_attn_batch_q_norm_seq",
            )?;
            let k_norm_buffer = self.private_f32_buffer(
                checked_len(batch, key_dim, "linear-attn batch k_norm")?,
                "linear_attn_batch_k_norm_seq",
            )?;
            let beta_buffer = self.private_f32_buffer(
                checked_len(batch, spec.num_value_heads, "linear-attn batch beta")?,
                "linear_attn_batch_beta_seq",
            )?;
            let decay_buffer = self.private_f32_buffer(
                checked_len(batch, spec.num_value_heads, "linear-attn batch decay")?,
                "linear_attn_batch_decay_seq",
            )?;
            let y_buffer = self.private_f32_buffer(
                checked_len(batch, value_dim, "linear-attn batch y")?,
                "linear_attn_batch_y_seq",
            )?;
            if spec.conv_kernel_dim == 4 && spec.value_head_dim == 128 && spec.key_head_dim == 128 {
                // Brick #8/#9: BATCHED conv+norm+gates (1 dispatch + finalize conv_state) instead
                // of the per-token loop (~16384 dispatches/layer → 2). Does the
                // fused conv+norm+gates math → correct whatever SARAGOSSA_RUST_LINEAR_CONV_NORM_FUSED is.
                self.encode_linear_attn_conv_norm_gates_k4_dk128_batch(
                    encoder,
                    &qkv_buffer,
                    &beta_input_buffer,
                    &gate_input_buffer,
                    &conv_weight_buffer,
                    &state.conv,
                    &a_log_buffer,
                    &dt_bias_buffer,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    batch,
                    spec,
                    LinearAttnBatchLayout::contiguous(spec),
                    true,
                    None,
                )?;
            } else {
                for pos in 0..batch {
                    let qkv_offset =
                        byte_offset_f32(pos * conv_dim, "linear-attn qkv batch offset")?;
                    let conv_out_offset =
                        byte_offset_f32(pos * conv_dim, "linear-attn conv_out batch offset")?;
                    let gate_offset = byte_offset_f32(
                        pos * spec.num_value_heads,
                        "linear-attn gate batch offset",
                    )?;
                    let q_norm_offset =
                        byte_offset_f32(pos * key_dim, "linear-attn q_norm batch offset")?;
                    let k_norm_offset =
                        byte_offset_f32(pos * key_dim, "linear-attn k_norm batch offset")?;
                    let beta_offset = byte_offset_f32(
                        pos * spec.num_value_heads,
                        "linear-attn beta batch offset",
                    )?;
                    let decay_offset = byte_offset_f32(
                        pos * spec.num_value_heads,
                        "linear-attn decay batch offset",
                    )?;
                    if self.linear_conv_norm_fused_enabled()
                        && spec.conv_kernel_dim == 4
                        && spec.value_head_dim == 128
                    {
                        self.encode_linear_attn_conv_norm_gates_k4_dk128_with_all_offsets(
                            encoder,
                            &qkv_buffer,
                            qkv_offset,
                            &beta_input_buffer,
                            gate_offset,
                            &gate_input_buffer,
                            gate_offset,
                            &conv_weight_buffer,
                            &state.conv,
                            &a_log_buffer,
                            &dt_bias_buffer,
                            &conv_out_buffer,
                            conv_out_offset,
                            &q_norm_buffer,
                            q_norm_offset,
                            &k_norm_buffer,
                            k_norm_offset,
                            &beta_buffer,
                            beta_offset,
                            &decay_buffer,
                            decay_offset,
                            spec,
                        )?;
                    } else {
                        self.encode_linear_attn_conv_with_offsets(
                            encoder,
                            &qkv_buffer,
                            qkv_offset,
                            &conv_weight_buffer,
                            &state.conv,
                            &conv_out_buffer,
                            conv_out_offset,
                            conv_dim,
                            spec.conv_kernel_dim,
                        )?;
                        memory_barrier_buffers(encoder);
                        self.encode_linear_attn_norm_gates_with_all_offsets(
                            encoder,
                            &conv_out_buffer,
                            conv_out_offset,
                            &beta_input_buffer,
                            gate_offset,
                            &gate_input_buffer,
                            gate_offset,
                            &a_log_buffer,
                            &dt_bias_buffer,
                            &q_norm_buffer,
                            q_norm_offset,
                            &k_norm_buffer,
                            k_norm_offset,
                            &beta_buffer,
                            beta_offset,
                            &decay_buffer,
                            decay_offset,
                            spec,
                        )?;
                    }
                }
            }
            if linear_chunked_enabled() {
                // Explicit refusal of the legacy flag before any GPU submission.
                self.encode_chunk_delta_seq_layout(
                    encoder,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    &state.ssm,
                    &y_buffer,
                    batch,
                    spec,
                )?;
            } else {
                self.encode_linear_attn_gated_delta_seq_dk128(
                    encoder,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    &state.ssm,
                    state.ssm_bf16,
                    &y_buffer,
                    batch,
                    spec,
                )?;
            }
            if spec.value_head_dim == 128 {
                // Brick #8: batched rms-gate (1 dispatch) instead of the per-token loop.
                self.encode_linear_attn_rms_gate_batch(
                    encoder,
                    &y_buffer,
                    &z_buffer,
                    0,
                    value_dim,
                    &norm_weight_buffer,
                    &gated_batch_buffer,
                    batch,
                    spec,
                )?;
            } else {
                for pos in 0..batch {
                    let y_offset = byte_offset_f32(pos * value_dim, "linear-attn y batch offset")?;
                    let z_offset = byte_offset_f32(pos * value_dim, "linear-attn z batch offset")?;
                    let gated_offset =
                        byte_offset_f32(pos * value_dim, "linear-attn gated batch offset")?;
                    self.encode_linear_attn_rms_gate_with_offsets(
                        encoder,
                        &y_buffer,
                        y_offset,
                        &z_buffer,
                        z_offset,
                        &norm_weight_buffer,
                        &gated_batch_buffer,
                        gated_offset,
                        spec,
                    )?;
                }
            }
        } else {
            let conv_out_buffer =
                self.private_f32_buffer(conv_dim, "linear_attn_batch_conv_out")?;
            let q_norm_buffer = self.private_f32_buffer(key_dim, "linear_attn_batch_q_norm")?;
            let k_norm_buffer = self.private_f32_buffer(key_dim, "linear_attn_batch_k_norm")?;
            let beta_buffer =
                self.private_f32_buffer(spec.num_value_heads, "linear_attn_batch_beta")?;
            let decay_buffer =
                self.private_f32_buffer(spec.num_value_heads, "linear_attn_batch_decay")?;
            let y_buffer = self.private_f32_buffer(value_dim, "linear_attn_batch_y")?;
            let gated_row_buffer =
                self.private_f32_buffer(value_dim, "linear_attn_batch_gated_row")?;
            for pos in 0..batch {
                let qkv_offset = byte_offset_f32(pos * conv_dim, "linear-attn qkv batch offset")?;
                let z_offset = byte_offset_f32(pos * value_dim, "linear-attn z batch offset")?;
                let gate_offset =
                    byte_offset_f32(pos * spec.num_value_heads, "linear-attn gate batch offset")?;
                self.encode_linear_attn_conv_with_offset(
                    encoder,
                    &qkv_buffer,
                    qkv_offset,
                    &conv_weight_buffer,
                    &state.conv,
                    &conv_out_buffer,
                    conv_dim,
                    spec.conv_kernel_dim,
                )?;
                memory_barrier_buffers(encoder);
                self.encode_linear_attn_norm_gates_with_offsets(
                    encoder,
                    &conv_out_buffer,
                    &beta_input_buffer,
                    gate_offset,
                    &gate_input_buffer,
                    gate_offset,
                    &a_log_buffer,
                    &dt_bias_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    spec,
                )?;
                self.encode_linear_attn_gated_delta(
                    encoder,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    &state.ssm,
                    state.ssm_bf16,
                    &y_buffer,
                    spec,
                )?;
                self.encode_linear_attn_rms_gate_with_offset(
                    encoder,
                    &y_buffer,
                    &z_buffer,
                    z_offset,
                    &norm_weight_buffer,
                    &gated_row_buffer,
                    spec,
                )?;
                let gated_offset =
                    byte_offset_f32(pos * value_dim, "linear-attn gated batch offset")?;
                self.encode_copy_with_offsets(
                    encoder,
                    &gated_row_buffer,
                    0,
                    &gated_batch_buffer,
                    gated_offset,
                    value_dim,
                )?;
            }
        }
        self.encode_matmul_weight(
            encoder,
            &mut owned_buffers,
            &gated_batch_buffer,
            batch,
            value_dim,
            out_proj.weight(),
            &output_buffer,
        )?;
        encoder_guard.end();
        set_commit_label("lin_batch");
        commit_and_wait(command_buffer)?;
        set_commit_label("post_linear");

        let output = read_f32_buffer(&output_buffer, batch * out_dim)?;
        Tensor::from_vec(vec![batch, out_dim], output)
    }

    /// Encodes a linear-attn batch from already resident buffers.
    ///
    /// Unlike [`Self::linear_attention_cached_batch_resident`], this
    /// helper does no input upload, commit or readback. It keeps the
    /// batched kernels of the linear prefill path so it can chain into
    /// the global prefill command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions diverge or if Metal fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the resident batch wrapper without upload/readback"
    )]
    pub(crate) fn encode_linear_attn_batch_resident(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        output_buffer: &BufferRef,
        rows: usize,
        weights: LinearAttnResidentWeights<'_>,
        state: &LinearAttentionMetalState,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
        allow_nax: bool,
    ) -> Result<()> {
        ensure_biasless(weights.in_proj_qkv, "linear_attn.in_proj_qkv")?;
        ensure_biasless(weights.in_proj_z, "linear_attn.in_proj_z")?;
        ensure_biasless(weights.in_proj_b, "linear_attn.in_proj_b")?;
        ensure_biasless(weights.in_proj_a, "linear_attn.in_proj_a")?;
        ensure_biasless(weights.out_proj, "linear_attn.out_proj")?;
        if rows == 0 {
            return Err(InferError::Dimension(
                "empty resident linear-attn batch".to_string(),
            ));
        }
        let LinearAttnResidentDims {
            in_dim,
            conv_dim,
            value_dim,
            key_dim,
        } = dims;
        let (expected_key_dim, expected_value_dim, expected_conv_dim) = spec.dimensions()?;
        if key_dim != expected_key_dim
            || value_dim != expected_value_dim
            || conv_dim != expected_conv_dim
        {
            return Err(InferError::Dimension(format!(
                "resident linear-attn inconsistent dims: key_dim={key_dim}/{expected_key_dim}, value_dim={value_dim}/{expected_value_dim}, conv_dim={conv_dim}/{expected_conv_dim}"
            )));
        }
        expect_linear_shape(
            weights.in_proj_qkv.weight(),
            conv_dim,
            in_dim,
            "linear_attn.in_proj_qkv",
        )?;
        expect_linear_shape(
            weights.in_proj_z.weight(),
            value_dim,
            in_dim,
            "linear_attn.in_proj_z",
        )?;
        expect_linear_shape(
            weights.in_proj_b.weight(),
            spec.num_value_heads,
            in_dim,
            "linear_attn.in_proj_b",
        )?;
        expect_linear_shape(
            weights.in_proj_a.weight(),
            spec.num_value_heads,
            in_dim,
            "linear_attn.in_proj_a",
        )?;
        expect_linear_in(weights.out_proj.weight(), value_dim, "linear_attn.out_proj")?;
        match weights.conv_weight.shape() {
            [channels, kernel, one]
                if *channels == conv_dim && *kernel == spec.conv_kernel_dim && *one == 1 => {}
            [channels, one, kernel]
                if *channels == conv_dim && *one == 1 && *kernel == spec.conv_kernel_dim => {}
            shape => {
                return Err(InferError::Dimension(format!(
                    "resident linear_attn.conv1d.weight expected [{conv_dim},{},1] or [{conv_dim},1,{}], got {shape:?}",
                    spec.conv_kernel_dim, spec.conv_kernel_dim
                )))
            }
        }
        if weights.a_log.len() != spec.num_value_heads {
            return Err(InferError::Dimension(format!(
                "linear_attn.A_log len={} expected {}",
                weights.a_log.len(),
                spec.num_value_heads
            )));
        }
        if weights.dt_bias.len() != spec.num_value_heads {
            return Err(InferError::Dimension(format!(
                "linear_attn.dt_bias len={} expected {}",
                weights.dt_bias.len(),
                spec.num_value_heads
            )));
        }
        if weights.norm_weight.len() != spec.value_head_dim {
            return Err(InferError::Dimension(format!(
                "linear_attn.norm.weight len={} expected {}",
                weights.norm_weight.len(),
                spec.value_head_dim
            )));
        }
        let qkv_buffer = self.private_f32_buffer(
            checked_len(rows, conv_dim, "linear-attn batch qkv")?,
            "linear_attn_batch_resident_qkv",
        )?;
        let z_buffer = self.private_f32_buffer(
            checked_len(rows, value_dim, "linear-attn batch z")?,
            super::prefill::PHASE_Q_CONTEXT,
        )?;
        let beta_input_buffer = self.private_f32_buffer(
            checked_len(rows, spec.num_value_heads, "linear-attn batch beta input")?,
            "linear_attn_batch_resident_beta_input",
        )?;
        let gate_input_buffer = self.private_f32_buffer(
            checked_len(rows, spec.num_value_heads, "linear-attn batch gate input")?,
            "linear_attn_batch_resident_gate_input",
        )?;
        let conv_weight_buffer =
            self.cached_buffer_from_f32(weights.conv_weight.data(), "linear_attn_conv_weight")?;
        let a_log_buffer = self.cached_buffer_from_f32(weights.a_log, "linear_attn_a_log")?;
        let dt_bias_buffer = self.cached_buffer_from_f32(weights.dt_bias, "linear_attn_dt_bias")?;
        let norm_weight_buffer =
            self.cached_buffer_from_f32(weights.norm_weight, "linear_attn_norm_weight")?;
        let gated_batch_buffer = self.private_f32_buffer(
            checked_len(rows, value_dim, "linear-attn batch gated")?,
            super::prefill::PHASE_ROPE_GATED,
        )?;
        let use_seq_delta_batch = linear_delta_dk128_enabled() && spec.key_head_dim == 128;
        self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            rows,
            in_dim,
            weights.in_proj_qkv.weight(),
            &qkv_buffer,
        )?;
        self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            rows,
            in_dim,
            weights.in_proj_z.weight(),
            &z_buffer,
        )?;
        let k4_dk128 = use_seq_delta_batch
            && spec.conv_kernel_dim == 4
            && spec.value_head_dim == 128
            && spec.key_head_dim == 128;
        // b/a bf16 in one `[rows, 2·heads]` GEMM, read only by the k4 dk128 kernel
        // via `LinearAttnBatchLayout` (beta at 0, gate at `heads`).
        let beta_gate = if k4_dk128 {
            self.encode_dense_bf16_pair_gemm(
                encoder,
                input_buffer,
                rows,
                in_dim,
                [weights.in_proj_b.weight(), weights.in_proj_a.weight()],
                "linear_attn_batch_resident_beta_gate",
            )?
        } else {
            None
        };
        if beta_gate.is_none() {
            self.encode_matmul_weight(
                encoder,
                owned_buffers,
                input_buffer,
                rows,
                in_dim,
                weights.in_proj_b.weight(),
                &beta_input_buffer,
            )?;
            self.encode_matmul_weight(
                encoder,
                owned_buffers,
                input_buffer,
                rows,
                in_dim,
                weights.in_proj_a.weight(),
                &gate_input_buffer,
            )?;
        }
        if use_seq_delta_batch {
            let conv_out_buffer = self.private_f32_buffer(
                checked_len(rows, conv_dim, "linear-attn batch conv_out")?,
                "linear_attn_batch_resident_conv_out_seq",
            )?;
            let q_norm_buffer = self.private_f32_buffer(
                checked_len(rows, key_dim, "linear-attn batch q_norm")?,
                "linear_attn_batch_resident_q_norm_seq",
            )?;
            let k_norm_buffer = self.private_f32_buffer(
                checked_len(rows, key_dim, "linear-attn batch k_norm")?,
                "linear_attn_batch_resident_k_norm_seq",
            )?;
            let beta_buffer = self.private_f32_buffer(
                checked_len(rows, spec.num_value_heads, "linear-attn batch beta")?,
                "linear_attn_batch_resident_beta_seq",
            )?;
            let decay_buffer = self.private_f32_buffer(
                checked_len(rows, spec.num_value_heads, "linear-attn batch decay")?,
                "linear_attn_batch_resident_decay_seq",
            )?;
            let y_buffer = self.private_f32_buffer(
                checked_len(rows, value_dim, "linear-attn batch y")?,
                super::prefill::PHASE_GATE,
            )?;
            if k4_dk128 {
                let (beta_input, gate_input, layout) = match &beta_gate {
                    Some(fused) => (
                        fused,
                        fused,
                        LinearAttnBatchLayout {
                            beta_offset: 0,
                            gate_offset: byte_offset_f32(
                                spec.num_value_heads,
                                "linear-attn beta_gate offset",
                            )?,
                            gate_stride: 2 * spec.num_value_heads,
                            ..LinearAttnBatchLayout::contiguous(spec)
                        },
                    ),
                    None => (
                        &beta_input_buffer,
                        &gate_input_buffer,
                        LinearAttnBatchLayout::contiguous(spec),
                    ),
                };
                self.encode_linear_attn_conv_norm_gates_k4_dk128_batch(
                    encoder,
                    &qkv_buffer,
                    beta_input,
                    gate_input,
                    &conv_weight_buffer,
                    &state.conv,
                    &a_log_buffer,
                    &dt_bias_buffer,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    rows,
                    spec,
                    layout,
                    true,
                    None,
                )?;
            } else {
                for pos in 0..rows {
                    let qkv_offset =
                        byte_offset_f32(pos * conv_dim, "linear-attn qkv batch offset")?;
                    let conv_out_offset =
                        byte_offset_f32(pos * conv_dim, "linear-attn conv_out batch offset")?;
                    let gate_offset = byte_offset_f32(
                        pos * spec.num_value_heads,
                        "linear-attn gate batch offset",
                    )?;
                    let q_norm_offset =
                        byte_offset_f32(pos * key_dim, "linear-attn q_norm batch offset")?;
                    let k_norm_offset =
                        byte_offset_f32(pos * key_dim, "linear-attn k_norm batch offset")?;
                    let beta_offset = byte_offset_f32(
                        pos * spec.num_value_heads,
                        "linear-attn beta batch offset",
                    )?;
                    let decay_offset = byte_offset_f32(
                        pos * spec.num_value_heads,
                        "linear-attn decay batch offset",
                    )?;
                    if self.linear_conv_norm_fused_enabled()
                        && spec.conv_kernel_dim == 4
                        && spec.value_head_dim == 128
                    {
                        self.encode_linear_attn_conv_norm_gates_k4_dk128_with_all_offsets(
                            encoder,
                            &qkv_buffer,
                            qkv_offset,
                            &beta_input_buffer,
                            gate_offset,
                            &gate_input_buffer,
                            gate_offset,
                            &conv_weight_buffer,
                            &state.conv,
                            &a_log_buffer,
                            &dt_bias_buffer,
                            &conv_out_buffer,
                            conv_out_offset,
                            &q_norm_buffer,
                            q_norm_offset,
                            &k_norm_buffer,
                            k_norm_offset,
                            &beta_buffer,
                            beta_offset,
                            &decay_buffer,
                            decay_offset,
                            spec,
                        )?;
                    } else {
                        self.encode_linear_attn_conv_with_offsets(
                            encoder,
                            &qkv_buffer,
                            qkv_offset,
                            &conv_weight_buffer,
                            &state.conv,
                            &conv_out_buffer,
                            conv_out_offset,
                            conv_dim,
                            spec.conv_kernel_dim,
                        )?;
                        memory_barrier_buffers(encoder);
                        self.encode_linear_attn_norm_gates_with_all_offsets(
                            encoder,
                            &conv_out_buffer,
                            conv_out_offset,
                            &beta_input_buffer,
                            gate_offset,
                            &gate_input_buffer,
                            gate_offset,
                            &a_log_buffer,
                            &dt_bias_buffer,
                            &q_norm_buffer,
                            q_norm_offset,
                            &k_norm_buffer,
                            k_norm_offset,
                            &beta_buffer,
                            beta_offset,
                            &decay_buffer,
                            decay_offset,
                            spec,
                        )?;
                    }
                }
            }
            if linear_chunked_enabled() {
                self.encode_chunk_delta_seq_layout(
                    encoder,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    &state.ssm,
                    &y_buffer,
                    rows,
                    spec,
                )?;
            } else if allow_nax
                && !state.ssm_bf16
                && self.encode_gated_delta_nax(
                    encoder,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    &state.ssm,
                    &y_buffer,
                    rows,
                    spec,
                )?
            {
                // Recurrence done by the NAX kernel.
            } else {
                self.encode_linear_attn_gated_delta_seq_dk128(
                    encoder,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    &state.ssm,
                    state.ssm_bf16,
                    &y_buffer,
                    rows,
                    spec,
                )?;
            }
            if spec.value_head_dim == 128 {
                self.encode_linear_attn_rms_gate_batch(
                    encoder,
                    &y_buffer,
                    &z_buffer,
                    0,
                    value_dim,
                    &norm_weight_buffer,
                    &gated_batch_buffer,
                    rows,
                    spec,
                )?;
            } else {
                for pos in 0..rows {
                    let y_offset = byte_offset_f32(pos * value_dim, "linear-attn y batch offset")?;
                    let z_offset = byte_offset_f32(pos * value_dim, "linear-attn z batch offset")?;
                    let gated_offset =
                        byte_offset_f32(pos * value_dim, "linear-attn gated batch offset")?;
                    self.encode_linear_attn_rms_gate_with_offsets(
                        encoder,
                        &y_buffer,
                        y_offset,
                        &z_buffer,
                        z_offset,
                        &norm_weight_buffer,
                        &gated_batch_buffer,
                        gated_offset,
                        spec,
                    )?;
                }
            }
        } else {
            let conv_out_buffer =
                self.private_f32_buffer(conv_dim, "linear_attn_batch_resident_conv_out")?;
            let q_norm_buffer =
                self.private_f32_buffer(key_dim, "linear_attn_batch_resident_q_norm")?;
            let k_norm_buffer =
                self.private_f32_buffer(key_dim, "linear_attn_batch_resident_k_norm")?;
            let beta_buffer =
                self.private_f32_buffer(spec.num_value_heads, "linear_attn_batch_resident_beta")?;
            let decay_buffer =
                self.private_f32_buffer(spec.num_value_heads, "linear_attn_batch_resident_decay")?;
            let y_buffer = self.private_f32_buffer(value_dim, "linear_attn_batch_resident_y")?;
            let gated_row_buffer =
                self.private_f32_buffer(value_dim, "linear_attn_batch_resident_gated_row")?;
            for pos in 0..rows {
                let qkv_offset = byte_offset_f32(pos * conv_dim, "linear-attn qkv batch offset")?;
                let z_offset = byte_offset_f32(pos * value_dim, "linear-attn z batch offset")?;
                let gate_offset =
                    byte_offset_f32(pos * spec.num_value_heads, "linear-attn gate batch offset")?;
                self.encode_linear_attn_conv_with_offset(
                    encoder,
                    &qkv_buffer,
                    qkv_offset,
                    &conv_weight_buffer,
                    &state.conv,
                    &conv_out_buffer,
                    conv_dim,
                    spec.conv_kernel_dim,
                )?;
                memory_barrier_buffers(encoder);
                self.encode_linear_attn_norm_gates_with_offsets(
                    encoder,
                    &conv_out_buffer,
                    &beta_input_buffer,
                    gate_offset,
                    &gate_input_buffer,
                    gate_offset,
                    &a_log_buffer,
                    &dt_bias_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    spec,
                )?;
                self.encode_linear_attn_gated_delta(
                    encoder,
                    &conv_out_buffer,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    &state.ssm,
                    state.ssm_bf16,
                    &y_buffer,
                    spec,
                )?;
                self.encode_linear_attn_rms_gate_with_offset(
                    encoder,
                    &y_buffer,
                    &z_buffer,
                    z_offset,
                    &norm_weight_buffer,
                    &gated_row_buffer,
                    spec,
                )?;
                let gated_offset =
                    byte_offset_f32(pos * value_dim, "linear-attn gated batch offset")?;
                self.encode_copy_with_offsets(
                    encoder,
                    &gated_row_buffer,
                    0,
                    &gated_batch_buffer,
                    gated_offset,
                    value_dim,
                )?;
            }
        }
        self.encode_matmul_weight(
            encoder,
            owned_buffers,
            &gated_batch_buffer,
            rows,
            value_dim,
            weights.out_proj.weight(),
            output_buffer,
        )?;
        Ok(())
    }

    /// Encodes the resident linear-attn step (9 chained kernels) into a SHARED
    /// encoder, writing the output into `output_buffer` (RESIDENT, no readback).
    ///
    /// Core extracted from [`Self::linear_attention_cached_step_resident`] (whose
    /// public method is now a wrapper: upload + encoder + this encode +
    /// commit + readback). Reused by the resident 1c orchestration to chain
    /// the layer without an intermediate commit. The (resident) `conv`/`ssm` states
    /// are read then updated in place by the conv/gated_delta kernels.
    ///
    /// # Errors
    ///
    /// Returns an error if a dispatch or a buffer allocation fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the linear-attn step parameters (weights + dims)"
    )]
    pub(crate) fn encode_linear_attn_resident(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned_buffers: &mut Vec<Buffer>,
        input_buffer: &BufferRef,
        output_buffer: &BufferRef,
        weights: LinearAttnResidentWeights<'_>,
        state: &LinearAttentionMetalState,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
    ) -> Result<()> {
        let LinearAttnResidentDims {
            in_dim,
            conv_dim,
            value_dim,
            key_dim,
        } = dims;
        let qkv_buffer = self.private_f32_buffer(conv_dim, "linear_attn_qkv")?;
        let z_buffer = self.private_f32_buffer(value_dim, "linear_attn_z")?;
        let beta_input_buffer =
            self.private_f32_buffer(spec.num_value_heads, "linear_attn_beta_input")?;
        let gate_input_buffer =
            self.private_f32_buffer(spec.num_value_heads, "linear_attn_gate_input")?;
        let conv_weight_buffer =
            self.cached_buffer_from_f32(weights.conv_weight.data(), "linear_attn_conv_weight")?;
        let a_log_buffer = self.cached_buffer_from_f32(weights.a_log, "linear_attn_a_log")?;
        let dt_bias_buffer = self.cached_buffer_from_f32(weights.dt_bias, "linear_attn_dt_bias")?;
        let norm_weight_buffer =
            self.cached_buffer_from_f32(weights.norm_weight, "linear_attn_norm_weight")?;
        let conv_out_buffer = self.private_f32_buffer(conv_dim, "linear_attn_conv_out")?;
        let q_norm_buffer = self.private_f32_buffer(key_dim, "linear_attn_q_norm")?;
        let k_norm_buffer = self.private_f32_buffer(key_dim, "linear_attn_k_norm")?;
        let beta_buffer = self.private_f32_buffer(spec.num_value_heads, "linear_attn_beta")?;
        let decay_buffer = self.private_f32_buffer(spec.num_value_heads, "linear_attn_decay")?;
        let y_buffer = self.private_f32_buffer(value_dim, "linear_attn_y")?;
        let gated_buffer = self.private_f32_buffer(value_dim, "linear_attn_gated")?;
        self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            1,
            in_dim,
            weights.in_proj_qkv.weight(),
            &qkv_buffer,
        )?;
        self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            1,
            in_dim,
            weights.in_proj_z.weight(),
            &z_buffer,
        )?;
        self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            1,
            in_dim,
            weights.in_proj_b.weight(),
            &beta_input_buffer,
        )?;
        self.encode_matmul_weight(
            encoder,
            owned_buffers,
            input_buffer,
            1,
            in_dim,
            weights.in_proj_a.weight(),
            &gate_input_buffer,
        )?;
        self.encode_linear_attn_conv(
            encoder,
            &qkv_buffer,
            &conv_weight_buffer,
            &state.conv,
            &conv_out_buffer,
            conv_dim,
            spec.conv_kernel_dim,
        )?;
        self.encode_linear_attn_norm_gates(
            encoder,
            &conv_out_buffer,
            &beta_input_buffer,
            &gate_input_buffer,
            &a_log_buffer,
            &dt_bias_buffer,
            &q_norm_buffer,
            &k_norm_buffer,
            &beta_buffer,
            &decay_buffer,
            spec,
        )?;
        self.encode_linear_attn_gated_delta(
            encoder,
            &conv_out_buffer,
            &q_norm_buffer,
            &k_norm_buffer,
            &beta_buffer,
            &decay_buffer,
            &state.ssm,
            state.ssm_bf16,
            &y_buffer,
            spec,
        )?;
        self.encode_linear_attn_rms_gate(
            encoder,
            &y_buffer,
            &z_buffer,
            &norm_weight_buffer,
            &gated_buffer,
            spec,
        )?;
        self.encode_matmul_weight(
            encoder,
            owned_buffers,
            &gated_buffer,
            1,
            value_dim,
            weights.out_proj.weight(),
            output_buffer,
        )?;
        Ok(())
    }

    /// Core of ONE row of the linear-attn step on state `state`: conv → norms and
    /// gates → delta → rms-gate written to `gated`. `full_kernels` takes the kernel
    /// choice of the concatenated path (fused conv+norms, delta `inv`), otherwise
    /// that of the dense pairs path. The solo and the multi-stream step go through
    /// here: a stream row runs exactly the solo dispatches.
    pub(super) fn encode_linear_attn_row_core(
        &self,
        encoder: impl DispatchEncoder,
        sources: LinearAttnRowSources<'_>,
        weights: LinearAttnCoreWeights<'_>,
        state: &LinearAttentionMetalState,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
        gated: (&BufferRef, u64),
        full_kernels: bool,
    ) -> Result<()> {
        let LinearAttnResidentDims {
            conv_dim,
            value_dim,
            key_dim,
            ..
        } = dims;
        let conv_out_buffer = self.private_f32_buffer(conv_dim, "linear_attn_conv_out")?;
        let q_norm_buffer = self.private_f32_buffer(key_dim, "linear_attn_q_norm")?;
        let k_norm_buffer = self.private_f32_buffer(key_dim, "linear_attn_k_norm")?;
        let beta_buffer = self.private_f32_buffer(spec.num_value_heads, "linear_attn_beta")?;
        let decay_buffer = self.private_f32_buffer(spec.num_value_heads, "linear_attn_decay")?;
        let y_buffer = self.private_f32_buffer(value_dim, "linear_attn_y")?;
        let use_inv_delta = full_kernels
            && !spec.l2_qk_sigmoid_gate
            && self.kernel_profile.linear_inv_delta
            && spec.key_head_dim == 128
            && spec.value_head_dim == 128
            && linear_delta_dk128_enabled();
        if full_kernels
            && !spec.l2_qk_sigmoid_gate
            && self.linear_conv_norm_fused_enabled()
            && !use_inv_delta
            && spec.conv_kernel_dim == 4
            && spec.key_head_dim == 128
            && spec.value_head_dim == 128
        {
            self.encode_linear_attn_conv_norm_gates_k4_dk128_with_offsets(
                encoder,
                sources.qkv.0,
                sources.qkv.1,
                sources.beta.0,
                sources.beta.1,
                sources.gate.0,
                sources.gate.1,
                weights.conv_weight,
                &state.conv,
                weights.a_log,
                weights.dt_bias,
                &conv_out_buffer,
                &q_norm_buffer,
                &k_norm_buffer,
                &beta_buffer,
                &decay_buffer,
                spec,
            )?;
        } else {
            self.encode_linear_attn_conv_with_offset(
                encoder,
                sources.qkv.0,
                sources.qkv.1,
                weights.conv_weight,
                &state.conv,
                &conv_out_buffer,
                conv_dim,
                spec.conv_kernel_dim,
            )?;
            if use_inv_delta {
                let q_inv_buffer =
                    self.private_f32_buffer(spec.num_key_heads, "linear_attn_q_inv")?;
                let k_inv_buffer =
                    self.private_f32_buffer(spec.num_key_heads, "linear_attn_k_inv")?;
                self.encode_linear_attn_norm_gates_inv_dk128_with_offsets(
                    encoder,
                    &conv_out_buffer,
                    sources.beta.0,
                    sources.beta.1,
                    sources.gate.0,
                    sources.gate.1,
                    weights.a_log,
                    weights.dt_bias,
                    &q_inv_buffer,
                    &k_inv_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    spec,
                )?;
                self.encode_linear_attn_gated_delta_inv_dk128(
                    encoder,
                    &conv_out_buffer,
                    &q_inv_buffer,
                    &k_inv_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    &state.ssm,
                    state.ssm_bf16,
                    &y_buffer,
                    spec,
                )?;
            } else {
                self.encode_linear_attn_norm_gates_with_offsets(
                    encoder,
                    &conv_out_buffer,
                    sources.beta.0,
                    sources.beta.1,
                    sources.gate.0,
                    sources.gate.1,
                    weights.a_log,
                    weights.dt_bias,
                    &q_norm_buffer,
                    &k_norm_buffer,
                    &beta_buffer,
                    &decay_buffer,
                    spec,
                )?;
            }
        }
        if !use_inv_delta {
            self.encode_linear_attn_gated_delta(
                encoder,
                &conv_out_buffer,
                &q_norm_buffer,
                &k_norm_buffer,
                &beta_buffer,
                &decay_buffer,
                &state.ssm,
                state.ssm_bf16,
                &y_buffer,
                spec,
            )?;
        }
        self.encode_linear_attn_rms_gate_with_offsets(
            encoder,
            &y_buffer,
            0,
            sources.z.0,
            sources.z.1,
            weights.norm_weight,
            gated.0,
            gated.1,
            spec,
        )
    }

    /// Resident variant of the linear-attn step using weight buffers already
    /// resolved at generation setup.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the linear-attn step parameters (weights + dims)"
    )]
    pub(crate) fn encode_linear_attn_resident_buffers(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        input_norm: Option<(&BufferRef, f32)>,
        output_buffer: &BufferRef,
        weights: &MetalLinearAttnResidentWeights,
        state: &LinearAttentionMetalState,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
    ) -> Result<()> {
        let LinearAttnResidentDims {
            in_dim,
            conv_dim,
            value_dim,
            key_dim: _,
        } = dims;
        let in_proj_dim = conv_dim
            .checked_add(value_dim)
            .and_then(|value| value.checked_add(spec.num_value_heads))
            .and_then(|value| value.checked_add(spec.num_value_heads))
            .ok_or_else(|| {
                InferError::Dimension("linear-attn in_proj concat overflows".to_string())
            })?;
        let in_proj_buffer = self.private_f32_buffer(in_proj_dim, "linear_attn_in_proj")?;
        let gated_buffer = self.private_f32_buffer(value_dim, "linear_attn_gated")?;
        let in_proj_fused = match input_norm {
            Some((norm_weight, eps)) => self
                .encode_matmul_weight_buffers_rms_prologue(
                    encoder,
                    input_buffer,
                    norm_weight,
                    eps,
                    in_dim,
                    &weights.in_proj,
                    &in_proj_buffer,
                )?
                .is_some(),
            None => false,
        };
        if !in_proj_fused {
            let normed_buffer = match input_norm {
                Some((norm_weight, eps)) => {
                    let normed_buffer = self.private_f32_buffer(in_dim, "linear_attn_normed")?;
                    self.encode_rms_norm_rows(
                        encoder,
                        input_buffer,
                        norm_weight,
                        &normed_buffer,
                        1,
                        in_dim,
                        eps,
                    )?;
                    Some(normed_buffer)
                }
                None => None,
            };
            let matmul_input = normed_buffer.as_ref().map_or(input_buffer, |buffer| buffer);
            self.encode_matmul_weight_buffers(
                encoder,
                matmul_input,
                1,
                in_dim,
                &weights.in_proj,
                &in_proj_buffer,
                false,
            )?;
        }
        self.encode_linear_attn_row_core(
            encoder,
            LinearAttnRowSources::concat(&in_proj_buffer, 0, conv_dim, value_dim, spec)?,
            LinearAttnCoreWeights::from_full(weights),
            state,
            spec,
            dims,
            (&gated_buffer, 0),
            true,
        )?;
        self.encode_matmul_weight_buffers(
            encoder,
            &gated_buffer,
            1,
            value_dim,
            &weights.out_proj,
            output_buffer,
            false,
        )?;
        Ok(())
    }

    /// Resident dense variant using pairs of concatenated projections when the
    /// OptiQ weights share the same quantized format.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirror of the dense linear-attn step parameters (weights + dims)"
    )]
    pub(crate) fn encode_linear_attn_resident_dense_buffers(
        &self,
        encoder: impl DispatchEncoder,
        input_buffer: &BufferRef,
        input_norm: Option<(&BufferRef, f32)>,
        output_buffer: &BufferRef,
        weights: &MetalLinearAttnResidentDenseWeights,
        state: &LinearAttentionMetalState,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
    ) -> Result<()> {
        if linear_full_concat_enabled() {
            if let Some(full) = weights.full.as_ref() {
                return self.encode_linear_attn_resident_buffers(
                    encoder,
                    input_buffer,
                    input_norm,
                    output_buffer,
                    full,
                    state,
                    spec,
                    dims,
                );
            }
        }
        let LinearAttnResidentDims {
            in_dim,
            conv_dim,
            value_dim,
            key_dim: _,
        } = dims;
        enum PairOutput {
            Concat(Buffer),
            Split { first: Buffer, second: Buffer },
        }

        let gated_buffer = self.private_f32_buffer(value_dim, "linear_attn_gated")?;

        let qkv_z_concat_len = conv_dim
            .checked_add(value_dim)
            .ok_or_else(|| InferError::Dimension("linear-attn qkv+z overflows".to_string()))?;
        let beta_gate_concat_len = spec
            .num_value_heads
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("linear-attn beta+gate overflows".to_string()))?;
        let z_beta_gate_concat_len =
            value_dim.checked_add(beta_gate_concat_len).ok_or_else(|| {
                InferError::Dimension("linear-attn z+beta+gate overflows".to_string())
            })?;

        let normed_buffer = match input_norm {
            Some((norm_weight, eps)) => {
                let normed = self.private_f32_buffer(in_dim, "linear_attn_normed")?;
                self.encode_rms_norm_rows(
                    encoder,
                    input_buffer,
                    norm_weight,
                    &normed,
                    1,
                    in_dim,
                    eps,
                )?;
                Some(normed)
            }
            None => None,
        };
        let matmul_input = normed_buffer.as_ref().map_or(input_buffer, |buffer| buffer);

        if let (
            true,
            MetalLinearAttnResidentPairWeights::Split {
                first: qkv_weight, ..
            },
            Some(z_beta_gate_weight),
        ) = (
            linear_z_beta_gate_enabled(),
            &weights.qkv_z,
            weights.z_beta_gate.as_ref(),
        ) {
            let qkv_buffer = self.private_f32_buffer(conv_dim, "linear_attn_qkv")?;
            let z_beta_gate_buffer =
                self.private_f32_buffer(z_beta_gate_concat_len, "linear_attn_z_beta_gate")?;
            let (qkv_dim, z_beta_gate_dim) = if self.kernel_profile.linear_pair_barrier_coalesce {
                let barrier_guard = suspend_dispatch_barrier_scope();
                let qkv_dim = self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    qkv_weight,
                    &qkv_buffer,
                    false,
                )?;
                let z_beta_gate_dim = self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    z_beta_gate_weight,
                    &z_beta_gate_buffer,
                    false,
                )?;
                drop(barrier_guard);
                memory_barrier_buffers(&encoder);
                (qkv_dim, z_beta_gate_dim)
            } else {
                let qkv_dim = self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    qkv_weight,
                    &qkv_buffer,
                    false,
                )?;
                let z_beta_gate_dim = self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    z_beta_gate_weight,
                    &z_beta_gate_buffer,
                    false,
                )?;
                (qkv_dim, z_beta_gate_dim)
            };
            if qkv_dim != conv_dim {
                return Err(InferError::Dimension(format!(
                    "linear-attn qkv concat expected {conv_dim}, got {qkv_dim}"
                )));
            }
            if z_beta_gate_dim != z_beta_gate_concat_len {
                return Err(InferError::Dimension(format!(
                    "linear-attn z+beta+gate expected {z_beta_gate_concat_len}, got {z_beta_gate_dim}"
                )));
            }
            let beta_offset = byte_offset_f32(value_dim, "linear-attn zbg beta offset")?;
            let gate_offset = byte_offset_f32(
                value_dim.checked_add(spec.num_value_heads).ok_or_else(|| {
                    InferError::Dimension("linear-attn zbg gate offset overflows".to_string())
                })?,
                "linear-attn zbg gate offset",
            )?;
            self.encode_linear_attn_row_core(
                encoder,
                LinearAttnRowSources {
                    qkv: (&qkv_buffer, 0),
                    z: (&z_beta_gate_buffer, 0),
                    beta: (&z_beta_gate_buffer, beta_offset),
                    gate: (&z_beta_gate_buffer, gate_offset),
                },
                LinearAttnCoreWeights::from_dense(weights),
                state,
                spec,
                dims,
                (&gated_buffer, 0),
                false,
            )?;
            self.encode_matmul_weight_buffers(
                encoder,
                &gated_buffer,
                1,
                value_dim,
                &weights.out_proj,
                output_buffer,
                false,
            )?;
            return Ok(());
        }

        let coalesce_pair_barriers = self.kernel_profile.linear_pair_barrier_coalesce;
        let barrier_guard = if coalesce_pair_barriers {
            Some(suspend_dispatch_barrier_scope())
        } else {
            None
        };

        let qkv_z = match &weights.qkv_z {
            MetalLinearAttnResidentPairWeights::Concat(weight) => {
                let buffer = self.private_f32_buffer(qkv_z_concat_len, "linear_attn_qkv_z")?;
                self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    weight,
                    &buffer,
                    false,
                )?;
                PairOutput::Concat(buffer)
            }
            MetalLinearAttnResidentPairWeights::Split { first, second } => {
                let qkv_buffer = self.private_f32_buffer(conv_dim, "linear_attn_qkv")?;
                let z_buffer = self.private_f32_buffer(value_dim, "linear_attn_z")?;
                self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    first,
                    &qkv_buffer,
                    false,
                )?;
                self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    second,
                    &z_buffer,
                    false,
                )?;
                PairOutput::Split {
                    first: qkv_buffer,
                    second: z_buffer,
                }
            }
        };

        let beta_gate = match &weights.beta_gate {
            MetalLinearAttnResidentPairWeights::Concat(weight) => {
                let buffer =
                    self.private_f32_buffer(beta_gate_concat_len, "linear_attn_beta_gate_input")?;
                self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    weight,
                    &buffer,
                    false,
                )?;
                PairOutput::Concat(buffer)
            }
            MetalLinearAttnResidentPairWeights::Split { first, second } => {
                let beta_input_buffer =
                    self.private_f32_buffer(spec.num_value_heads, "linear_attn_beta_input")?;
                let gate_input_buffer =
                    self.private_f32_buffer(spec.num_value_heads, "linear_attn_gate_input")?;
                self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    first,
                    &beta_input_buffer,
                    false,
                )?;
                self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    in_dim,
                    second,
                    &gate_input_buffer,
                    false,
                )?;
                PairOutput::Split {
                    first: beta_input_buffer,
                    second: gate_input_buffer,
                }
            }
        };
        drop(barrier_guard);
        if coalesce_pair_barriers {
            memory_barrier_buffers(&encoder);
        }

        let (qkv, z) = match &qkv_z {
            PairOutput::Concat(buffer) => (
                (buffer, 0),
                (buffer, byte_offset_f32(conv_dim, "linear-attn z offset")?),
            ),
            PairOutput::Split { first, second } => ((first, 0), (second, 0)),
        };
        let (beta, gate) = match &beta_gate {
            PairOutput::Concat(buffer) => (
                (buffer, 0),
                (
                    buffer,
                    byte_offset_f32(spec.num_value_heads, "linear-attn gate offset")?,
                ),
            ),
            PairOutput::Split { first, second } => ((first, 0), (second, 0)),
        };
        self.encode_linear_attn_row_core(
            encoder,
            LinearAttnRowSources {
                qkv: (qkv.0, qkv.1),
                z: (z.0, z.1),
                beta: (beta.0, beta.1),
                gate: (gate.0, gate.1),
            },
            LinearAttnCoreWeights::from_dense(weights),
            state,
            spec,
            dims,
            (&gated_buffer, 0),
            false,
        )?;
        self.encode_matmul_weight_buffers(
            encoder,
            &gated_buffer,
            1,
            value_dim,
            &weights.out_proj,
            output_buffer,
            false,
        )?;
        Ok(())
    }

    fn profile_linear_attn_full_segments(
        &self,
        input: &Tensor,
        input_norm: Option<(&Tensor, f32)>,
        weights: &MetalLinearAttnResidentWeights,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
        overhead_ms: f64,
    ) -> Result<String> {
        let (batch, in_dim) = input.as_matrix()?;
        if batch != 1 || in_dim != dims.in_dim {
            return Err(InferError::Dimension(format!(
                "split linear-attn full expects [1,{}], got {:?}",
                dims.in_dim,
                input.shape()
            )));
        }
        let in_proj_dim = dims
            .conv_dim
            .checked_add(dims.value_dim)
            .and_then(|value| value.checked_add(spec.num_value_heads))
            .and_then(|value| value.checked_add(spec.num_value_heads))
            .ok_or_else(|| {
                InferError::Dimension("split linear-attn full in_proj overflows".to_string())
            })?;
        let conv_len = checked_len(
            dims.conv_dim,
            spec.conv_kernel_dim,
            "split linear-attn full conv state",
        )?;
        let ssm_head_len = checked_len(
            spec.value_head_dim,
            spec.key_head_dim,
            "split linear-attn full ssm head",
        )?;
        let ssm_len = checked_len(
            spec.num_value_heads,
            ssm_head_len,
            "split linear-attn full ssm state",
        )?;
        let conv_seed = vec![0.0_f32; conv_len];
        let ssm_seed = vec![0.0_f32; ssm_len];
        let mut state = None;
        self.ensure_linear_attention_metal_state(
            &mut state,
            &conv_seed,
            &ssm_seed,
            dims.conv_dim,
            conv_len,
            ssm_len,
            spec,
        )?;
        let state = state.as_ref().ok_or_else(|| {
            InferError::Metal("linear-attn full split state not initialized".to_string())
        })?;

        let input_buffer = self.upload_f32_buffer(input.data(), "linear_split_full_input")?;
        let input_norm_buffer = input_norm
            .map(|(norm, eps)| {
                Ok((
                    self.cached_buffer_from_f32(norm.data(), "linear_split_full_input_norm")?,
                    eps,
                ))
            })
            .transpose()?;
        let normed_buffer = if input_norm_buffer.is_some() {
            Some(self.private_f32_buffer(dims.in_dim, "linear_split_full_normed")?)
        } else {
            None
        };
        let in_proj_buffer = self.private_f32_buffer(in_proj_dim, "linear_split_full_in_proj")?;
        let conv_out_buffer =
            self.private_f32_buffer(dims.conv_dim, "linear_split_full_conv_out")?;
        let q_norm_buffer = self.private_f32_buffer(dims.key_dim, "linear_split_full_q_norm")?;
        let k_norm_buffer = self.private_f32_buffer(dims.key_dim, "linear_split_full_k_norm")?;
        let beta_buffer =
            self.private_f32_buffer(spec.num_value_heads, "linear_split_full_beta")?;
        let decay_buffer =
            self.private_f32_buffer(spec.num_value_heads, "linear_split_full_decay")?;
        let y_buffer = self.private_f32_buffer(dims.value_dim, "linear_split_full_y")?;
        let gated_buffer = self.private_f32_buffer(dims.value_dim, "linear_split_full_gated")?;
        let output_buffer = self.private_f32_buffer(dims.in_dim, "linear_split_full_output")?;
        let z_offset = byte_offset_f32(dims.conv_dim, "split linear-attn full z offset")?;
        let beta_start = dims.conv_dim.checked_add(dims.value_dim).ok_or_else(|| {
            InferError::Dimension("split linear-attn full beta offset overflows".to_string())
        })?;
        let beta_offset = byte_offset_f32(beta_start, "split linear-attn full beta offset")?;
        let gate_start = beta_start
            .checked_add(spec.num_value_heads)
            .ok_or_else(|| {
                InferError::Dimension("split linear-attn full gate offset overflows".to_string())
            })?;
        let gate_offset = byte_offset_f32(gate_start, "split linear-attn full gate offset")?;
        let iters = 64_u32;
        let warmup = 8_u32;

        let full_in_proj_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            let fused = match &input_norm_buffer {
                Some((norm_weight, eps)) => self
                    .encode_matmul_weight_buffers_rms_prologue(
                        encoder,
                        &input_buffer,
                        norm_weight,
                        *eps,
                        dims.in_dim,
                        &weights.in_proj,
                        &in_proj_buffer,
                    )?
                    .is_some(),
                None => false,
            };
            if !fused {
                let matmul_input = if let (Some((norm_weight, eps)), Some(normed)) =
                    (&input_norm_buffer, &normed_buffer)
                {
                    self.encode_rms_norm_rows(
                        encoder,
                        &input_buffer,
                        norm_weight,
                        normed,
                        1,
                        dims.in_dim,
                        *eps,
                    )?;
                    normed
                } else {
                    &input_buffer
                };
                let out = self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    1,
                    dims.in_dim,
                    &weights.in_proj,
                    &in_proj_buffer,
                    false,
                )?;
                if out != in_proj_dim {
                    return Err(InferError::Dimension(format!(
                        "split linear-attn full in_proj outputs {out}, expected {in_proj_dim}"
                    )));
                }
            }
            Ok(())
        })?;
        let conv_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            self.encode_linear_attn_conv_with_offset(
                encoder,
                &in_proj_buffer,
                0,
                &weights.conv_weight,
                &state.conv,
                &conv_out_buffer,
                dims.conv_dim,
                spec.conv_kernel_dim,
            )
        })?;
        let norm_gates_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            self.encode_linear_attn_norm_gates_with_offsets(
                encoder,
                &conv_out_buffer,
                &in_proj_buffer,
                beta_offset,
                &in_proj_buffer,
                gate_offset,
                &weights.a_log,
                &weights.dt_bias,
                &q_norm_buffer,
                &k_norm_buffer,
                &beta_buffer,
                &decay_buffer,
                spec,
            )
        })?;
        let delta_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            self.encode_linear_attn_gated_delta(
                encoder,
                &conv_out_buffer,
                &q_norm_buffer,
                &k_norm_buffer,
                &beta_buffer,
                &decay_buffer,
                &state.ssm,
                state.ssm_bf16,
                &y_buffer,
                spec,
            )
        })?;
        let rms_gate_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            self.encode_linear_attn_rms_gate_with_offset(
                encoder,
                &y_buffer,
                &in_proj_buffer,
                z_offset,
                &weights.norm_weight,
                &gated_buffer,
                spec,
            )
        })?;
        let out_proj_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            let out = self.encode_matmul_weight_buffers(
                encoder,
                &gated_buffer,
                1,
                dims.value_dim,
                &weights.out_proj,
                &output_buffer,
                false,
            )?;
            if out != dims.in_dim {
                return Err(InferError::Dimension(format!(
                    "split linear-attn full out_proj outputs {out}, expected {}",
                    dims.in_dim
                )));
            }
            Ok(())
        })?;

        let pure = |segment_ms: f64| (segment_ms - overhead_ms).max(0.0);
        Ok(format!(
            "split linear-attn full ({iters} iters, ms+CB/pure): \
             full_in_proj {full_in_proj_ms:.3}/{in_pure:.3}, \
             conv {conv_ms:.3}/{conv_pure:.3}, norm_gates {norm_gates_ms:.3}/{norm_pure:.3}, \
             delta {delta_ms:.3}/{delta_pure:.3}, rms_gate {rms_gate_ms:.3}/{rms_pure:.3}, \
             out_proj {out_proj_ms:.3}/{out_pure:.3}",
            in_pure = pure(full_in_proj_ms),
            conv_pure = pure(conv_ms),
            norm_pure = pure(norm_gates_ms),
            delta_pure = pure(delta_ms),
            rms_pure = pure(rms_gate_ms),
            out_pure = pure(out_proj_ms),
        ))
    }

    /// Segmented profile of a resident dense linear-attn step.
    ///
    /// Diagnostic only: each segment is replayed in its own command
    /// buffer to rank the costs. The times must not be summed
    /// as a real layer time, but they show the kernels to fuse or
    /// specialize.
    pub(crate) fn profile_linear_attn_dense_segments(
        &self,
        input: &Tensor,
        input_norm: Option<(&Tensor, f32)>,
        weights: LinearAttnResidentWeights<'_>,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
        overhead_ms: f64,
    ) -> Result<String> {
        let (batch, in_dim) = input.as_matrix()?;
        if batch != 1 || in_dim != dims.in_dim {
            return Err(InferError::Dimension(format!(
                "split linear-attn expects [1,{}], got {:?}",
                dims.in_dim,
                input.shape()
            )));
        }
        let weights = self.resolve_linear_attn_resident_dense_weights(weights)?;
        if let Some(full) = weights.full.as_ref() {
            return self.profile_linear_attn_full_segments(
                input,
                input_norm,
                full,
                spec,
                dims,
                overhead_ms,
            );
        }
        let (qkv_weight, z_beta_gate_weight) = match (&weights.qkv_z, weights.z_beta_gate.as_ref())
        {
            (
                MetalLinearAttnResidentPairWeights::Split {
                    first: qkv_weight, ..
                },
                Some(z_beta_gate_weight),
            ) if linear_z_beta_gate_enabled() => (qkv_weight, z_beta_gate_weight),
            _ => {
                return Err(InferError::Config(
                    "split linear-attn implemented for qkv split + z_beta_gate".to_string(),
                ))
            }
        };

        let conv_len = checked_len(
            dims.conv_dim,
            spec.conv_kernel_dim,
            "split linear-attn conv state",
        )?;
        let ssm_head_len = checked_len(
            spec.value_head_dim,
            spec.key_head_dim,
            "split linear-attn ssm head",
        )?;
        let ssm_len = checked_len(
            spec.num_value_heads,
            ssm_head_len,
            "split linear-attn ssm state",
        )?;
        let conv_seed = vec![0.0_f32; conv_len];
        let ssm_seed = vec![0.0_f32; ssm_len];
        let mut state = None;
        self.ensure_linear_attention_metal_state(
            &mut state,
            &conv_seed,
            &ssm_seed,
            dims.conv_dim,
            conv_len,
            ssm_len,
            spec,
        )?;
        let state = state.as_ref().ok_or_else(|| {
            InferError::Metal("linear-attn split state not initialized".to_string())
        })?;

        let input_buffer = self.upload_f32_buffer(input.data(), "linear_split_input")?;
        let input_norm_buffer = input_norm
            .map(|(norm, eps)| {
                Ok((
                    self.cached_buffer_from_f32(norm.data(), "linear_split_input_norm")?,
                    eps,
                ))
            })
            .transpose()?;
        let normed_buffer = if input_norm_buffer.is_some() {
            Some(self.private_f32_buffer(dims.in_dim, "linear_split_normed")?)
        } else {
            None
        };
        let matmul_input = match normed_buffer.as_ref() {
            Some(buffer) => buffer,
            None => &input_buffer,
        };

        let qkv_buffer = self.private_f32_buffer(dims.conv_dim, "linear_split_qkv")?;
        let beta_gate_len =
            checked_len(spec.num_value_heads, 2, "split linear-attn beta_gate len")?;
        let z_beta_gate_len = dims.value_dim.checked_add(beta_gate_len).ok_or_else(|| {
            InferError::Dimension("split linear-attn z_beta_gate overflows".to_string())
        })?;
        let z_beta_gate_buffer =
            self.private_f32_buffer(z_beta_gate_len, "linear_split_z_beta_gate")?;
        let conv_out_buffer = self.private_f32_buffer(dims.conv_dim, "linear_split_conv_out")?;
        let q_norm_buffer = self.private_f32_buffer(dims.key_dim, "linear_split_q_norm")?;
        let k_norm_buffer = self.private_f32_buffer(dims.key_dim, "linear_split_k_norm")?;
        let beta_buffer = self.private_f32_buffer(spec.num_value_heads, "linear_split_beta")?;
        let decay_buffer = self.private_f32_buffer(spec.num_value_heads, "linear_split_decay")?;
        let y_buffer = self.private_f32_buffer(dims.value_dim, "linear_split_y")?;
        let gated_buffer = self.private_f32_buffer(dims.value_dim, "linear_split_gated")?;
        let output_buffer = self.private_f32_buffer(dims.in_dim, "linear_split_output")?;
        let iters = 64_u32;
        let warmup = 8_u32;

        let input_norm_ms = if let (Some((norm_weight, eps)), Some(normed)) =
            (&input_norm_buffer, &normed_buffer)
        {
            profile_linear_segment(self, warmup, iters, |encoder, _owned| {
                self.encode_rms_norm_rows(
                    encoder,
                    &input_buffer,
                    norm_weight,
                    normed,
                    1,
                    dims.in_dim,
                    *eps,
                )
            })?
        } else {
            0.0
        };
        let qkv_ms = profile_linear_segment(self, warmup, iters, |encoder, owned| {
            let out = self.encode_matmul_weight_buffers(
                encoder,
                matmul_input,
                1,
                dims.in_dim,
                qkv_weight,
                &qkv_buffer,
                false,
            )?;
            if out != dims.conv_dim {
                return Err(InferError::Dimension(format!(
                    "split linear-attn qkv outputs {out}, expected {}",
                    dims.conv_dim
                )));
            }
            let _ = owned;
            Ok(())
        })?;
        let z_beta_gate_ms = profile_linear_segment(self, warmup, iters, |encoder, owned| {
            let out = self.encode_matmul_weight_buffers(
                encoder,
                matmul_input,
                1,
                dims.in_dim,
                z_beta_gate_weight,
                &z_beta_gate_buffer,
                false,
            )?;
            if out != z_beta_gate_len {
                return Err(InferError::Dimension(format!(
                    "split linear-attn zbg outputs {out}, expected {z_beta_gate_len}"
                )));
            }
            let _ = owned;
            Ok(())
        })?;
        let conv_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            self.encode_linear_attn_conv(
                encoder,
                &qkv_buffer,
                &weights.conv_weight,
                &state.conv,
                &conv_out_buffer,
                dims.conv_dim,
                spec.conv_kernel_dim,
            )
        })?;
        let beta_offset = byte_offset_f32(dims.value_dim, "split linear-attn beta offset")?;
        let gate_start = dims
            .value_dim
            .checked_add(spec.num_value_heads)
            .ok_or_else(|| {
                InferError::Dimension("split linear-attn gate offset overflows".to_string())
            })?;
        let gate_offset = byte_offset_f32(gate_start, "split linear-attn gate offset")?;
        let norm_gates_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            self.encode_linear_attn_norm_gates_with_offsets(
                encoder,
                &conv_out_buffer,
                &z_beta_gate_buffer,
                beta_offset,
                &z_beta_gate_buffer,
                gate_offset,
                &weights.a_log,
                &weights.dt_bias,
                &q_norm_buffer,
                &k_norm_buffer,
                &beta_buffer,
                &decay_buffer,
                spec,
            )
        })?;
        let delta_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            self.encode_linear_attn_gated_delta(
                encoder,
                &conv_out_buffer,
                &q_norm_buffer,
                &k_norm_buffer,
                &beta_buffer,
                &decay_buffer,
                &state.ssm,
                state.ssm_bf16,
                &y_buffer,
                spec,
            )
        })?;
        let rms_gate_ms = profile_linear_segment(self, warmup, iters, |encoder, _owned| {
            self.encode_linear_attn_rms_gate_with_offset(
                encoder,
                &y_buffer,
                &z_beta_gate_buffer,
                0,
                &weights.norm_weight,
                &gated_buffer,
                spec,
            )
        })?;
        let out_proj_ms = profile_linear_segment(self, warmup, iters, |encoder, owned| {
            let out = self.encode_matmul_weight_buffers(
                encoder,
                &gated_buffer,
                1,
                dims.value_dim,
                &weights.out_proj,
                &output_buffer,
                false,
            )?;
            if out != dims.in_dim {
                return Err(InferError::Dimension(format!(
                    "split linear-attn out_proj outputs {out}, expected {}",
                    dims.in_dim
                )));
            }
            let _ = owned;
            Ok(())
        })?;

        let pure = |segment_ms: f64| (segment_ms - overhead_ms).max(0.0);
        Ok(format!(
            "split linear-attn fixed-input ({iters} iters, ms+CB/pure): \
             input_norm {input_norm_ms:.3}/{input_norm_pure:.3}, \
             qkv {qkv_ms:.3}/{qkv_pure:.3}, zbg {z_beta_gate_ms:.3}/{zbg_pure:.3}, \
             conv {conv_ms:.3}/{conv_pure:.3}, norm_gates {norm_gates_ms:.3}/{norm_pure:.3}, \
             delta {delta_ms:.3}/{delta_pure:.3}, rms_gate {rms_gate_ms:.3}/{rms_pure:.3}, \
             out_proj {out_proj_ms:.3}/{out_pure:.3}",
            input_norm_pure = pure(input_norm_ms),
            qkv_pure = pure(qkv_ms),
            zbg_pure = pure(z_beta_gate_ms),
            conv_pure = pure(conv_ms),
            norm_pure = pure(norm_gates_ms),
            delta_pure = pure(delta_ms),
            rms_pure = pure(rms_gate_ms),
            out_pure = pure(out_proj_ms),
        ))
    }

    /// Resident dense variant over several contiguous positions. The matmuls
    /// read the weights once for `rows`, then the conv/SSM scan stays
    /// strictly ordered position by position.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched mirror of the resident dense linear-attn step"
    )]
    // NOTE: The named lifetime binds the devtools stage hook. Without devtools
    // clippy calls it needless, and only under some feature sets, so `expect`
    // would be unfulfilled elsewhere.
    #[allow(clippy::needless_lifetimes)]
    pub(crate) fn encode_linear_attn_resident_dense_buffers_rows<'encoder>(
        &self,
        encoder: impl StageEncoder<'encoder>,
        input_buffer: &BufferRef,
        input_norm: Option<(&BufferRef, f32)>,
        output_buffer: &BufferRef,
        rows: usize,
        weights: &MetalLinearAttnResidentDenseWeights,
        state: &LinearAttentionMetalState,
        captures: Option<&[LinearAttentionMetalState]>,
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
        prefill: Option<LinearAttnRowPrefill<'_>>,
        #[cfg(feature = "devtools")] mut stages: Option<&mut EncoderStageHook<'encoder, '_>>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(InferError::Dimension(
                "empty resident linear-attn rows".to_string(),
            ));
        }
        // Verification tree: batched path only (conv, tree scan and
        // one conv window per row), with a complete tree capture series.
        let tree = super::verify_tree();
        let tree_captures = match &tree {
            Some(tree) => {
                tree.check_rows(rows, "linear-attn rows")?;
                let captures = captures
                    .filter(|captures| {
                        captures.len() == rows && captures.iter().all(|capture| capture.tree)
                    })
                    .ok_or_else(|| {
                        InferError::Config(
                            "linear-attn tree without a complete tree capture series".to_string(),
                        )
                    })?;
                if !linear_tree_journal_supported(state, rows) {
                    return Err(InferError::Config(
                        "linear-attn tree unsupported for this state".to_string(),
                    ));
                }
                let mut data = tree.parents().to_vec();
                data.extend_from_slice(tree.depths());
                Some((captures, data))
            }
            None => None,
        };
        if rows == 1 {
            self.encode_linear_attn_resident_dense_buffers(
                encoder,
                input_buffer,
                input_norm,
                output_buffer,
                weights,
                state,
                spec,
                dims,
            )?;
            if let Some(captures) = captures {
                let capture = captures.first().ok_or_else(|| {
                    InferError::Dimension("capture linear-attn row 0 absente".to_string())
                })?;
                self.encode_capture_linear_attn_state(encoder, state, capture)?;
            }
            return Ok(());
        }
        if let Some(captures) = captures {
            let capture_rows = rows.saturating_sub(1);
            if captures.len() < capture_rows {
                return Err(InferError::Dimension(format!(
                    "captures linear-attn rows={} < rows utiles={capture_rows}",
                    captures.len(),
                )));
            }
        }
        let LinearAttnResidentDims {
            in_dim,
            conv_dim,
            value_dim,
            key_dim,
        } = dims;
        let projection = prefill.as_ref().and_then(|p| p.projection);
        let input_bf16 = prefill.as_ref().and_then(|p| p.input_bf16);
        let shared_scan = prefill.as_ref().is_some_and(|p| p.shared_scan);
        let capture_taps = prefill.as_ref().is_some_and(|p| p.capture_taps);
        let mut scratch = RowScratch {
            executor: self,
            pool: prefill.map(|p| p.pool),
        };
        enum PairOutput {
            // `offset`: byte offset of the pair within the row (non-zero
            // only for beta/gate read from the full projection).
            Concat {
                buffer: RowBuffer,
                stride: usize,
                offset: u64,
            },
            Split {
                first: RowBuffer,
                first_stride: usize,
                second: RowBuffer,
                second_stride: usize,
            },
        }

        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "in_proj")?;
        let normed_buffer = match input_norm {
            Some((norm_weight, eps)) => {
                let normed_len = checked_len(rows, in_dim, "linear-attn rows normed")?;
                let normed = self.private_f32_buffer(normed_len, "linear_attn_rows_normed")?;
                // The single-row concat-projection path fuses the norm into the matmul
                // prologue (`rms_norm_simd` reduction, a different tree than
                // `rms_norm_rows`): we normalize like it to keep its bits.
                match weights
                    .full
                    .as_ref()
                    .filter(|_| linear_full_concat_enabled())
                {
                    Some(full) => self.encode_rms_norm_rows_matching_solo(
                        encoder,
                        input_buffer,
                        norm_weight,
                        &normed,
                        rows,
                        in_dim,
                        eps,
                        &full.in_proj,
                        false,
                    )?,
                    None => self.encode_rms_norm_rows(
                        encoder,
                        input_buffer,
                        norm_weight,
                        &normed,
                        rows,
                        in_dim,
                        eps,
                    )?,
                }
                Some(normed)
            }
            None => None,
        };
        let matmul_input = normed_buffer.as_ref().map_or(input_buffer, |buffer| buffer);
        let conv_out_buffer = self.private_f32_buffer(conv_dim, "linear_attn_rows_conv_out")?;
        let q_norm_buffer = self.private_f32_buffer(key_dim, "linear_attn_rows_q_norm")?;
        let k_norm_buffer = self.private_f32_buffer(key_dim, "linear_attn_rows_k_norm")?;
        let beta_buffer = self.private_f32_buffer(spec.num_value_heads, "linear_attn_rows_beta")?;
        let decay_buffer =
            self.private_f32_buffer(spec.num_value_heads, "linear_attn_rows_decay")?;
        let y_buffer = self.private_f32_buffer(value_dim, "linear_attn_rows_y")?;
        let gated_row_buffer = self.private_f32_buffer(value_dim, "linear_attn_rows_gated_row")?;
        let gated_batch_buffer = scratch.f32([rows, value_dim], "linear_attn_rows_gated")?;

        let qkv_z_concat_len = conv_dim
            .checked_add(value_dim)
            .ok_or_else(|| InferError::Dimension("linear-attn qkv+z overflows".to_string()))?;
        let beta_gate_concat_len = spec
            .num_value_heads
            .checked_mul(2)
            .ok_or_else(|| InferError::Dimension("linear-attn beta+gate overflows".to_string()))?;

        // Workstream 3': conv/norms/gates and rms-gate batched over the rows (kernels
        // of the prefill), delta and captures per row. The conv reads the initial state and the
        // captures slide it themselves; the state only advances after the captures.
        // Flash-Next (l2/σ) has its own batched conv/norm and rms-gate kernels,
        // with the bits of the single-row sequence.
        let batched = spec.batched_rows();
        let capturing = captures.is_some() || capture_taps;
        let dn_u8 = dn_prefill::u8_gemm(spec, rows, batched, capturing, self.native_nax);
        let project = |encoder,
                       input: &mut LinearNaxInput<'_>,
                       weight: &MetalLinearWeightBuffers,
                       output: &BufferRef| {
            if let Some(plan) = projection {
                plan.encode_delta(self, encoder, input, weight, output, dn_u8)
            } else {
                self.encode_dn_projection(encoder, input, weight, output, dn_u8)
            }
        };
        // Full qkv|z|beta|gate projection in ONE row-wise matmul, like the
        // single-row path (`weights.full`, `SARAGOSSA_RUST_LINEAR_FULL_CONCAT`): four
        // dispatches (two of them 32-output qmm, pure latency) in one. The
        // batched path reads the four parts by offset and row stride.
        let full_in_proj = if batched && linear_full_concat_enabled() {
            weights.full.as_ref().map(|full| &full.in_proj)
        } else {
            None
        };
        let full_projection = match full_in_proj {
            Some(in_proj) => {
                let stride = qkv_z_concat_len
                    .checked_add(beta_gate_concat_len)
                    .ok_or_else(|| {
                        InferError::Dimension("linear-attn full in_proj overflows".to_string())
                    })?;
                let buffer = scratch.f32([rows, stride], "linear_attn_rows_in_proj_full")?;
                let projected = if let Some(plan) = projection {
                    plan.encode_delta(
                        self,
                        encoder,
                        &mut LinearNaxInput::new(matmul_input, rows, in_dim),
                        in_proj,
                        &buffer,
                        None,
                    )?;
                    self.linear_weight_out_dim(in_proj)
                } else {
                    self.encode_prefill_projection_buffers(
                        encoder,
                        matmul_input,
                        rows,
                        in_dim,
                        in_proj,
                        &buffer,
                        false,
                    )?
                };
                if projected != stride {
                    return Err(InferError::Dimension(format!(
                        "linear-attn rows full in_proj outputs {projected}, expected {stride}"
                    )));
                }
                Some((buffer, stride))
            }
            None => None,
        };
        // A normalized input no longer matches the mirror from HC. The
        // ordinary split path keeps independent scratch across fallbacks.
        let mirror = input_bf16.filter(|_| input_norm.is_none());
        let mut prepared = LinearNaxInput::with_mirror(matmul_input, rows, in_dim, mirror);
        // Both views of a full projection borrow its capacity for the entire
        // scan. Only the Metal handles are cloned, the lease stays here.
        let qkv_z = if let Some((buffer, stride)) = &full_projection {
            PairOutput::Concat {
                buffer: RowBuffer::Handle(Buffer::clone(buffer)),
                stride: *stride,
                offset: 0,
            }
        } else {
            match &weights.qkv_z {
                MetalLinearAttnResidentPairWeights::Concat(weight) => {
                    let buffer = scratch.f32([rows, qkv_z_concat_len], "linear_attn_rows_qkv_z")?;
                    project(encoder, &mut prepared, weight, &buffer)?;
                    PairOutput::Concat {
                        buffer,
                        stride: qkv_z_concat_len,
                        offset: 0,
                    }
                }
                MetalLinearAttnResidentPairWeights::Split { first, second } => {
                    let qkv_buffer = scratch.f32([rows, conv_dim], "linear_attn_rows_qkv")?;
                    let z_buffer = scratch.f32([rows, value_dim], "linear_attn_rows_z")?;
                    project(
                        encoder,
                        &mut LinearNaxInput::with_mirror(matmul_input, rows, in_dim, mirror),
                        first,
                        &qkv_buffer,
                    )?;
                    project(encoder, &mut prepared, second, &z_buffer)?;
                    PairOutput::Split {
                        first: qkv_buffer,
                        first_stride: conv_dim,
                        second: z_buffer,
                        second_stride: value_dim,
                    }
                }
            }
        };

        let project_gate = |weight: &MetalLinearWeightBuffers, output: &BufferRef| -> Result<()> {
            if let Some(plan) = projection {
                plan.encode_resident(self, encoder, matmul_input, weight, output, in_dim, false)
            } else {
                self.encode_matmul_weight_buffers(
                    encoder,
                    matmul_input,
                    rows,
                    in_dim,
                    weight,
                    output,
                    false,
                )
                .map(|_| ())
            }
        };
        let beta_gate = if let Some((buffer, stride)) = &full_projection {
            PairOutput::Concat {
                buffer: RowBuffer::Handle(Buffer::clone(buffer)),
                stride: *stride,
                offset: byte_offset_f32(qkv_z_concat_len, "linear-attn rows beta offset")?,
            }
        } else {
            match &weights.beta_gate {
                MetalLinearAttnResidentPairWeights::Concat(weight) => {
                    let buffer = scratch.f32(
                        [rows, beta_gate_concat_len],
                        "linear_attn_rows_beta_gate_input",
                    )?;
                    if let Some(plan) = projection {
                        if weight.dn_ba_nax(spec, rows, capturing) {
                            plan.encode_delta(self, encoder, &mut prepared, weight, &buffer, None)?;
                        } else {
                            project_gate(weight, &buffer)?;
                        }
                    } else {
                        self.encode_dn_ba_projection(
                            encoder,
                            &mut prepared,
                            weight,
                            &buffer,
                            spec,
                            capturing,
                        )?;
                    }
                    PairOutput::Concat {
                        buffer,
                        stride: beta_gate_concat_len,
                        offset: 0,
                    }
                }
                MetalLinearAttnResidentPairWeights::Split { first, second } => {
                    let beta_input_buffer =
                        scratch.f32([rows, spec.num_value_heads], "linear_attn_rows_beta_input")?;
                    let gate_input_buffer =
                        scratch.f32([rows, spec.num_value_heads], "linear_attn_rows_gate_input")?;
                    project_gate(first, &beta_input_buffer)?;
                    project_gate(second, &gate_input_buffer)?;
                    PairOutput::Split {
                        first: beta_input_buffer,
                        first_stride: spec.num_value_heads,
                        second: gate_input_buffer,
                        second_stride: spec.num_value_heads,
                    }
                }
            }
        };

        #[cfg(test)]
        if scratch.pool.is_some() {
            for pair in [&qkv_z, &beta_gate] {
                match pair {
                    PairOutput::Concat {
                        buffer,
                        stride,
                        offset,
                    } if *offset == 0 => {
                        ops::shadow::save(
                            self,
                            &encoder,
                            &[("DeltaNet joined", buffer, rows * stride)],
                        )?;
                    }
                    PairOutput::Concat { .. } => {} // Already captured in the full projection.
                    PairOutput::Split {
                        first,
                        first_stride,
                        second,
                        second_stride,
                    } => {
                        ops::shadow::save(
                            self,
                            &encoder,
                            &[
                                ("DeltaNet first", first, rows * first_stride),
                                ("DeltaNet second", second, rows * second_stride),
                            ],
                        )?;
                    }
                }
            }
        }

        if tree_captures.is_some() && !batched {
            return Err(InferError::Config(
                "linear-attn tree outside the batched path".to_string(),
            ));
        }
        if batched {
            let (qkv_buffer, layout_qkv_stride, z_buffer, z_offset, z_stride) = match &qkv_z {
                PairOutput::Concat { buffer, stride, .. } => (
                    buffer,
                    *stride,
                    buffer,
                    byte_offset_f32(conv_dim, "linear-attn rows z offset")?,
                    *stride,
                ),
                PairOutput::Split {
                    first,
                    first_stride,
                    second,
                    second_stride,
                } => (first, *first_stride, second, 0, *second_stride),
            };
            let (beta_input, gate_input, layout) = match &beta_gate {
                PairOutput::Concat {
                    buffer,
                    stride,
                    offset,
                } => (
                    buffer,
                    buffer,
                    LinearAttnBatchLayout {
                        qkv_stride: layout_qkv_stride,
                        beta_offset: *offset,
                        gate_offset: offset
                            .checked_add(byte_offset_f32(
                                spec.num_value_heads,
                                "linear-attn rows gate offset",
                            )?)
                            .ok_or_else(|| {
                                InferError::Dimension(
                                    "linear-attn rows gate offset overflows".into(),
                                )
                            })?,
                        gate_stride: *stride,
                    },
                ),
                PairOutput::Split {
                    first,
                    first_stride,
                    second,
                    ..
                } => (
                    first,
                    second,
                    LinearAttnBatchLayout {
                        qkv_stride: layout_qkv_stride,
                        beta_offset: 0,
                        gate_offset: 0,
                        gate_stride: *first_stride,
                    },
                ),
            };
            let conv_out_rows = scratch.f32([rows, conv_dim], "linear_attn_rows_conv_out_batch")?;
            let q_norm_rows = scratch.f32([rows, key_dim], "linear_attn_rows_q_norm_batch")?;
            let k_norm_rows = scratch.f32([rows, key_dim], "linear_attn_rows_k_norm_batch")?;
            let beta_rows =
                scratch.f32([rows, spec.num_value_heads], "linear_attn_rows_beta_batch")?;
            let decay_rows =
                scratch.f32([rows, spec.num_value_heads], "linear_attn_rows_decay_batch")?;
            let y_rows = scratch.f32([rows, value_dim], "linear_attn_rows_y_batch")?;
            if let (Some((captures, data)), Some(tree)) = (&tree_captures, &tree) {
                #[cfg(feature = "devtools")]
                let encoder =
                    at_encoder_stage(encoder, &mut stages, "tree core/out_proj (merged)")?;
                // Tree: conv by ancestors, scan by parent (journal in the `ssm`
                // of capture 0), conv window of each row; the input state
                // (conv and SSM) stays intact, the rollback advances it along
                // the accepted path.
                self.encode_linear_attn_conv_norm_gates_k4_dk128_batch(
                    encoder,
                    qkv_buffer,
                    beta_input,
                    gate_input,
                    &weights.conv_weight,
                    &state.conv,
                    &weights.a_log,
                    &weights.dt_bias,
                    &conv_out_rows,
                    &q_norm_rows,
                    &k_norm_rows,
                    &beta_rows,
                    &decay_rows,
                    rows,
                    spec,
                    layout,
                    false,
                    Some(data),
                )?;
                self.encode_linear_attn_gated_delta_tree_journal_dk128(
                    encoder,
                    &conv_out_rows,
                    &q_norm_rows,
                    &k_norm_rows,
                    &beta_rows,
                    &decay_rows,
                    &state.ssm,
                    &y_rows,
                    &captures[0].ssm,
                    tree.parents(),
                    spec,
                )?;
                for (row, capture) in captures.iter().enumerate() {
                    self.encode_linear_attn_conv_state_tree(
                        encoder,
                        qkv_buffer,
                        layout.qkv_stride,
                        &state.conv,
                        &capture.conv,
                        conv_dim,
                        row,
                        data,
                    )?;
                }
                self.encode_linear_attn_rms_gate_batch(
                    encoder,
                    &y_rows,
                    z_buffer,
                    z_offset,
                    z_stride,
                    &weights.norm_weight,
                    &gated_batch_buffer,
                    rows,
                    spec,
                )?;
                return self
                    .encode_prefill_projection_buffers(
                        encoder,
                        &gated_batch_buffer,
                        rows,
                        value_dim,
                        &weights.out_proj,
                        output_buffer,
                        false,
                    )
                    .map(|_| ());
            }
            // The batched helper fuses the convolution with the input norms
            // and gates; an encoder boundary cannot separate that arithmetic.
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, &mut stages, "conv/norm/gates")?;
            let capture_rows = captures.map_or(0, |c| c.len().min(rows.saturating_sub(1)));
            let fused_seq = !state.ssm_bf16
                && capture_rows <= Self::LINEAR_ATTN_SEQ_MAX_CAPTURES
                && linear_rows_seq_delta_enabled();
            let [pipelined, prework] = dn_prefill::select(
                crate::runtime_flags::qwen4_dn_requested(),
                spec,
                rows,
                captures.is_some(),
                state.ssm_bf16,
                fused_seq,
                dn_prefill::vector_prework(rows, layout, z_offset, z_stride),
            );
            // NOTE: Validate every span before prework can mutate the conv
            // window. DFlash taps read HC, while rollback owns SSM captures.
            let scan_inputs: [&BufferRef; 5] = [
                &conv_out_rows,
                &q_norm_rows,
                &k_norm_rows,
                &beta_rows,
                &decay_rows,
            ];
            let scan = if ops::scan::use_sequence(shared_scan, fused_seq, captures.is_some()) {
                Some(ops::scan::DeltaScan::new(
                    rows,
                    spec,
                    scan_inputs,
                    &state.ssm,
                    &y_rows,
                    pipelined,
                )?)
            } else {
                None
            };
            if prework {
                self.encode_dn_prework(
                    encoder,
                    [
                        qkv_buffer,
                        beta_input,
                        gate_input,
                        &weights.conv_weight,
                        &state.conv,
                        &weights.a_log,
                        &weights.dt_bias,
                    ],
                    [
                        &conv_out_rows,
                        &q_norm_rows,
                        &k_norm_rows,
                        &beta_rows,
                        &decay_rows,
                    ],
                    rows,
                    spec,
                    layout,
                )?;
            } else {
                self.encode_linear_attn_conv_norm_gates_k4_dk128_batch(
                    encoder,
                    qkv_buffer,
                    beta_input,
                    gate_input,
                    &weights.conv_weight,
                    &state.conv,
                    &weights.a_log,
                    &weights.dt_bias,
                    &conv_out_rows,
                    &q_norm_rows,
                    &k_norm_rows,
                    &beta_rows,
                    &decay_rows,
                    rows,
                    spec,
                    layout,
                    false,
                    None,
                )?;
            }
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, &mut stages, "scan/captures")?;
            // Delta: one dispatch per sequence that also writes the SSM captures
            // (f32, at most 8 captures), otherwise the per-row loop with copies.
            // Journal mode (decided at allocation): capture 0 = input state, capture 1
            // = journal; only the fused scan can write it, over at most
            // `LINEAR_ATTN_JOURNAL_ROWS` rows.
            let journal = captures
                .and_then(|c| c.first())
                .is_some_and(|first| first.ssm_journal);
            if journal && (!fused_seq || capture_rows < 2 || rows > LINEAR_ATTN_JOURNAL_ROWS) {
                return Err(InferError::Config(format!(
                    "journaled linear-attn captures outside the fused scan ({capture_rows} captures, {rows} rows)"
                )));
            }
            let scanned = if let Some(scan) = scan {
                scan.encode(self, encoder)?;
                true
            } else {
                pipelined
                    && self.try_encode_dn_pipelined(
                        encoder,
                        scan_inputs,
                        &state.ssm,
                        &y_rows,
                        rows,
                        spec,
                    )?
            };
            if fused_seq && !scanned {
                let ssm_captures: Vec<&BufferRef> = captures
                    .map(|c| {
                        let used = if journal { 2 } else { capture_rows };
                        c[..used].iter().map(|cap| cap.ssm.as_ref()).collect()
                    })
                    .unwrap_or_default();
                self.encode_linear_attn_gated_delta_seq_captures_dk128(
                    encoder,
                    &conv_out_rows,
                    &q_norm_rows,
                    &k_norm_rows,
                    &beta_rows,
                    &decay_rows,
                    &state.ssm,
                    &y_rows,
                    rows,
                    &ssm_captures,
                    journal,
                    spec,
                )?;
            }
            for row in 0..rows {
                if !fused_seq {
                    self.encode_linear_attn_gated_delta_row(
                        encoder,
                        &conv_out_rows,
                        &q_norm_rows,
                        &k_norm_rows,
                        &beta_rows,
                        &decay_rows,
                        &state.ssm,
                        state.ssm_bf16,
                        &y_rows,
                        spec,
                        row,
                    )?;
                }
                if let Some(capture) = captures.filter(|_| row + 1 < rows).map(|c| &c[row]) {
                    self.encode_linear_attn_conv_state_shift(
                        encoder,
                        qkv_buffer,
                        layout.qkv_stride,
                        &state.conv,
                        &capture.conv,
                        conv_dim,
                        row + 1,
                    )?;
                    if !fused_seq {
                        self.encode_capture_linear_attn_ssm_state(encoder, state, capture)?;
                    }
                }
            }
            if !prework {
                #[cfg(feature = "devtools")]
                let encoder = at_encoder_stage(encoder, &mut stages, "state update")?;
                self.encode_linear_attn_conv_state_shift(
                    encoder,
                    qkv_buffer,
                    layout.qkv_stride,
                    &state.conv,
                    &state.conv,
                    conv_dim,
                    rows,
                )?;
            }
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, &mut stages, "norm/gate")?;
            #[cfg(test)]
            if scratch.pool.is_some() && fused_seq {
                ops::shadow::save(
                    self,
                    &encoder,
                    &[
                        ("DeltaNet scan", &y_rows, rows * value_dim),
                        ("DeltaNet state", &state.ssm, state.ssm_len),
                        ("DeltaNet convolution", &state.conv, state.conv_len),
                    ],
                )?;
            }
            // The ordinary sigmoid gate has one reader. Only reuse its
            // storage for packed bf16 after pinning the exact output tile.
            let direct =
                if !prework && projection.is_none() && dn_u8.is_some() && scratch.pool.is_some() {
                    self.bf16_projection(&weights.out_proj, rows, value_dim, dn_u8)?
                } else {
                    None
                };
            if prework {
                self.encode_dn_norm_gate(
                    encoder,
                    [&y_rows, z_buffer, &weights.norm_weight, &gated_batch_buffer],
                    z_offset,
                    z_stride,
                    rows,
                    spec,
                )?;
            } else {
                self.encode_rms_gate_rows(
                    encoder,
                    [&y_rows, z_buffer, &weights.norm_weight, &gated_batch_buffer],
                    (z_offset, z_stride),
                    rows,
                    spec,
                    direct.is_some(),
                )?;
            }
            #[cfg(feature = "devtools")]
            let encoder = at_encoder_stage(encoder, &mut stages, "out_proj")?;
            if let Some(direct) = direct {
                return direct.encode(self, encoder, &gated_batch_buffer, output_buffer);
            }
            return project(
                encoder,
                &mut LinearNaxInput::new(&gated_batch_buffer, rows, value_dim),
                &weights.out_proj,
                output_buffer,
            );
        }
        // Keep the scalar fallback together: per-row boundaries would make
        // the sample count grow with tokens times layers.
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "recurrent rows (merged)")?;
        for row in 0..rows {
            match &qkv_z {
                PairOutput::Concat { buffer, stride, .. } => {
                    let qkv_offset = byte_offset_f32(row * *stride, "linear-attn rows qkv offset")?;
                    self.encode_linear_attn_conv_with_offset(
                        encoder,
                        buffer,
                        qkv_offset,
                        &weights.conv_weight,
                        &state.conv,
                        &conv_out_buffer,
                        conv_dim,
                        spec.conv_kernel_dim,
                    )?;
                }
                PairOutput::Split {
                    first,
                    first_stride,
                    ..
                } => {
                    let qkv_offset =
                        byte_offset_f32(row * *first_stride, "linear-attn rows qkv offset")?;
                    self.encode_linear_attn_conv_with_offset(
                        encoder,
                        first,
                        qkv_offset,
                        &weights.conv_weight,
                        &state.conv,
                        &conv_out_buffer,
                        conv_dim,
                        spec.conv_kernel_dim,
                    )?;
                }
            }
            memory_barrier_buffers(&encoder);
            match &beta_gate {
                PairOutput::Concat { buffer, stride, .. } => {
                    let beta_offset =
                        byte_offset_f32(row * *stride, "linear-attn rows beta offset")?;
                    let gate_offset = byte_offset_f32(
                        row * *stride + spec.num_value_heads,
                        "linear-attn rows gate offset",
                    )?;
                    self.encode_linear_attn_norm_gates_with_offsets(
                        encoder,
                        &conv_out_buffer,
                        buffer,
                        beta_offset,
                        buffer,
                        gate_offset,
                        &weights.a_log,
                        &weights.dt_bias,
                        &q_norm_buffer,
                        &k_norm_buffer,
                        &beta_buffer,
                        &decay_buffer,
                        spec,
                    )?;
                }
                PairOutput::Split {
                    first,
                    first_stride,
                    second,
                    second_stride,
                } => {
                    let beta_offset =
                        byte_offset_f32(row * *first_stride, "linear-attn rows beta offset")?;
                    let gate_offset =
                        byte_offset_f32(row * *second_stride, "linear-attn rows gate offset")?;
                    self.encode_linear_attn_norm_gates_with_offsets(
                        encoder,
                        &conv_out_buffer,
                        first,
                        beta_offset,
                        second,
                        gate_offset,
                        &weights.a_log,
                        &weights.dt_bias,
                        &q_norm_buffer,
                        &k_norm_buffer,
                        &beta_buffer,
                        &decay_buffer,
                        spec,
                    )?;
                }
            }
            self.encode_linear_attn_gated_delta(
                encoder,
                &conv_out_buffer,
                &q_norm_buffer,
                &k_norm_buffer,
                &beta_buffer,
                &decay_buffer,
                &state.ssm,
                state.ssm_bf16,
                &y_buffer,
                spec,
            )?;
            if let Some(captures) = captures.filter(|_| row + 1 < rows) {
                self.encode_capture_linear_attn_state(encoder, state, &captures[row])?;
            }
            match &qkv_z {
                PairOutput::Concat { buffer, stride, .. } => {
                    let z_offset =
                        byte_offset_f32(row * *stride + conv_dim, "linear-attn rows z offset")?;
                    self.encode_linear_attn_rms_gate_with_offset(
                        encoder,
                        &y_buffer,
                        buffer,
                        z_offset,
                        &weights.norm_weight,
                        &gated_row_buffer,
                        spec,
                    )?;
                }
                PairOutput::Split {
                    second,
                    second_stride,
                    ..
                } => {
                    let z_offset =
                        byte_offset_f32(row * *second_stride, "linear-attn rows z offset")?;
                    self.encode_linear_attn_rms_gate_with_offset(
                        encoder,
                        &y_buffer,
                        second,
                        z_offset,
                        &weights.norm_weight,
                        &gated_row_buffer,
                        spec,
                    )?;
                }
            }
            let gated_offset = byte_offset_f32(row * value_dim, "linear-attn rows gated offset")?;
            self.encode_copy_with_offsets(
                encoder,
                &gated_row_buffer,
                0,
                &gated_batch_buffer,
                gated_offset,
                value_dim,
            )?;
        }
        #[cfg(feature = "devtools")]
        let encoder = at_encoder_stage(encoder, &mut stages, "out_proj")?;
        if projection.is_some() {
            return project(
                encoder,
                &mut LinearNaxInput::new(&gated_batch_buffer, rows, value_dim),
                &weights.out_proj,
                output_buffer,
            );
        }
        self.encode_prefill_projection_buffers(
            encoder,
            &gated_batch_buffer,
            rows,
            value_dim,
            &weights.out_proj,
            output_buffer,
            false,
        )?;
        Ok(())
    }

    /// Bytes allocated by a resident DeltaNet state (conv + SSM).
    pub(crate) fn linear_attn_state_bytes(state: &LinearAttentionMetalState) -> u64 {
        state.conv.length() + state.ssm.length()
    }

    pub(crate) fn ensure_linear_attention_metal_state(
        &self,
        state: &mut Option<LinearAttentionMetalState>,
        conv_seed: &[f32],
        ssm_seed: &[f32],
        conv_dim: usize,
        conv_len: usize,
        ssm_len: usize,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let ssm_bf16 = self.kernel_profile.linear_ssm_bf16
            && linear_delta_dk128_enabled()
            && !self.kernel_profile.linear_inv_delta
            && spec.key_head_dim == 128
            && spec.value_head_dim.is_multiple_of(4);
        let valid = state.as_ref().is_some_and(|state| {
            state.conv_len == conv_len
                && state.ssm_len == ssm_len
                && state.conv_dim == conv_dim
                && state.conv_kernel_dim == spec.conv_kernel_dim
                && state.num_value_heads == spec.num_value_heads
                && state.value_head_dim == spec.value_head_dim
                && state.key_head_dim == spec.key_head_dim
                && state.ssm_bf16 == ssm_bf16
        });
        if valid {
            return Ok(());
        }
        *state = Some(LinearAttentionMetalState {
            conv: self.buffer_from_f32(conv_seed, "linear_attn_resident_conv")?,
            ssm: self.buffer_from_linear_ssm_seed(
                ssm_seed,
                ssm_bf16,
                "linear_attn_resident_ssm",
            )?,
            conv_len,
            ssm_len,
            conv_dim,
            conv_kernel_dim: spec.conv_kernel_dim,
            num_value_heads: spec.num_value_heads,
            value_head_dim: spec.value_head_dim,
            key_head_dim: spec.key_head_dim,
            ssm_bf16,
            ssm_journal: false,
            tree: false,
        });
        Ok(())
    }

    fn allocate_linear_attn_snapshot(
        &self,
        state: &LinearAttentionMetalState,
    ) -> Result<LinearAttentionMetalState> {
        let conv = self.uncached_f32_buffer(state.conv_len, "linear_attn_snapshot_conv")?;
        let ssm = if state.ssm_bf16 {
            self.uncached_bf16_buffer(state.ssm_len, "linear_attn_snapshot_ssm")?
        } else {
            self.uncached_f32_buffer(state.ssm_len, "linear_attn_snapshot_ssm")?
        };
        Ok(LinearAttentionMetalState {
            conv,
            ssm,
            conv_len: state.conv_len,
            ssm_len: state.ssm_len,
            conv_dim: state.conv_dim,
            conv_kernel_dim: state.conv_kernel_dim,
            num_value_heads: state.num_value_heads,
            value_head_dim: state.value_head_dim,
            key_head_dim: state.key_head_dim,
            ssm_bf16: state.ssm_bf16,
            ssm_journal: false,
            tree: false,
        })
    }

    /// Only open the encoder once every allocation and byte count has succeeded.
    fn blit_linear_attn_buffers(&self, copies: &[(&Buffer, &Buffer, u64)]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        #[cfg(test)]
        let encoding = crate::chrome_trace::warm::Phase::new("reset", "encode blit");
        let command_buffer = self.queue.new_command_buffer();
        encode_linear_attn_copies(command_buffer, copies);
        #[cfg(test)]
        if crate::chrome_trace::warm::enabled() {
            drop(encoding);
            return crate::chrome_trace::flash::Tracing::default()
                .prefill("reset blit")
                .submit(command_buffer, None);
        }
        commit_and_wait(command_buffer)
    }

    /// Snapshot (deep copy, blit) of the resident GDN/linear-attn state.
    ///
    /// MTP: before a speculative verify batched over M positions, the state is captured
    /// (`conv` + `ssm`, about 3.27 MB/layer) so it can be replayed J steps after
    /// partial acceptance (rollback without re-matmul). The blit takes about 0.4 ms for the
    /// 48 layers (157 MB @ ~400 GB/s) → < 1% overhead.
    ///
    /// # Errors
    ///
    /// Returns a Metal allocation or submission error.
    pub(crate) fn snapshot_linear_attn_state(
        &self,
        state: &LinearAttentionMetalState,
    ) -> Result<LinearAttentionMetalState> {
        let snapshot = self.allocate_linear_attn_snapshot(state)?;
        self.blit_linear_attn_buffers(&linear_state_copies(state, &snapshot)?)?;
        Ok(snapshot)
    }

    pub(crate) fn snapshot_linear_attn_states(
        &self,
        states: &[Option<&LinearAttentionMetalState>],
    ) -> Result<Vec<Option<LinearAttentionMetalState>>> {
        let snapshots = states
            .iter()
            .map(|state| {
                state
                    .map(|s| self.allocate_linear_attn_snapshot(s))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut copies = Vec::with_capacity(2 * states.len());
        for (state, snapshot) in states.iter().zip(&snapshots) {
            if let (Some(state), Some(snapshot)) = (state, snapshot) {
                copies.extend(linear_state_copies(state, snapshot)?);
            }
        }
        self.blit_linear_attn_buffers(&copies)?;
        Ok(snapshots)
    }

    /// Compares two linear-attn states already synchronized on the GPU side.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes diverge or if a readback fails.
    #[cfg(feature = "devtools")]
    pub(crate) fn diff_linear_attn_states(
        &self,
        left: &LinearAttentionMetalState,
        right: &LinearAttentionMetalState,
    ) -> Result<LinearAttentionStateDiff> {
        if left.conv_len != right.conv_len
            || left.ssm_len != right.ssm_len
            || left.ssm_bf16 != right.ssm_bf16
        {
            return Err(InferError::Shape(format!(
                "diff linear-attn: gauche conv={}/ssm={}/bf16={} != droite conv={}/ssm={}/bf16={}",
                left.conv_len,
                left.ssm_len,
                left.ssm_bf16,
                right.conv_len,
                right.ssm_len,
                right.ssm_bf16
            )));
        }
        let left_conv = read_f32_buffer(&left.conv, left.conv_len)?;
        let right_conv = read_f32_buffer(&right.conv, right.conv_len)?;
        let (conv_max_abs, conv_mean_abs) = diff_f32_slices(&left_conv, &right_conv)?;
        let (ssm_max_abs, ssm_mean_abs) = if left.ssm_bf16 {
            let left_words = read_u16_buffer(&left.ssm, left.ssm_len)?;
            let right_words = read_u16_buffer(&right.ssm, right.ssm_len)?;
            let left_ssm = left_words
                .into_iter()
                .map(|word| f32::from_bits(u32::from(word) << 16))
                .collect::<Vec<_>>();
            let right_ssm = right_words
                .into_iter()
                .map(|word| f32::from_bits(u32::from(word) << 16))
                .collect::<Vec<_>>();
            diff_f32_slices(&left_ssm, &right_ssm)?
        } else {
            let left_ssm = read_f32_buffer(&left.ssm, left.ssm_len)?;
            let right_ssm = read_f32_buffer(&right.ssm, right.ssm_len)?;
            diff_f32_slices(&left_ssm, &right_ssm)?
        };
        Ok(LinearAttentionStateDiff {
            conv_max_abs,
            conv_mean_abs,
            ssm_max_abs,
            ssm_mean_abs,
        })
    }

    /// Restores the resident GDN/linear-attn state from a snapshot (reverse blit,
    /// in place). Used on rejection or partial acceptance of the speculative verify.
    ///
    /// # Errors
    ///
    /// Returns an error if the lengths differ or if the blit fails.
    pub(crate) fn restore_linear_attn_state(
        &self,
        state: &LinearAttentionMetalState,
        snapshot: &LinearAttentionMetalState,
    ) -> Result<()> {
        self.blit_linear_attn_buffers(&linear_state_copies(snapshot, state)?)
    }

    /// Restores each linear state to its capture `row` (state after row `row` of
    /// the verification): copy of the capture, or journal replay for a series in
    /// journal mode (`ssm_journal`), in one command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if `row` is outside the captures, if the shapes diverge or if
    /// encoding fails.
    pub(crate) fn restore_linear_attn_captures(
        &self,
        layers: &[(&LinearAttentionMetalState, &[LinearAttentionMetalState])],
        row: usize,
    ) -> Result<()> {
        if layers.is_empty() {
            return Ok(());
        }
        let mut copies = Vec::with_capacity(2 * layers.len());
        let mut replays = Vec::new();
        for (state, captures) in layers {
            let capture = captures.get(row).ok_or_else(|| {
                InferError::Dimension(format!(
                    "restore linear-attn: capture {row} absente ({} captures)",
                    captures.len()
                ))
            })?;
            if state.conv_len != capture.conv_len
                || state.ssm_len != capture.ssm_len
                || state.ssm_bf16 != capture.ssm_bf16
            {
                return Err(InferError::Shape(
                    "restore linear-attn: capture and state have different shapes".to_string(),
                ));
            }
            if captures.iter().any(|capture| capture.tree) {
                return Err(InferError::Config(
                    "restore linear-attn: tree captures outside restore_linear_attn_tree"
                        .to_string(),
                ));
            }
            let journal = captures.first().is_some_and(|first| first.ssm_journal);
            copies.push((&capture.conv, &state.conv, byte_len::<f32>(state.conv_len)?));
            if journal {
                if captures.len() < 2 || state.ssm_len != captures[0].ssm_len {
                    return Err(InferError::Shape(
                        "restore linear-attn: journal incomplet".to_string(),
                    ));
                }
                replays.push((*state, &captures[0], &captures[1]));
            } else {
                copies.push((&capture.ssm, &state.ssm, linear_ssm_byte_len(state)?));
            }
        }
        // Chain: journal steps `0..=row`, in order.
        let chain_rows = (0..=row)
            .map(|step| checked_u32(step, "restore linear-attn row"))
            .collect::<Result<Vec<_>>>()?;
        let command_buffer = self.queue.new_command_buffer();
        if !replays.is_empty() {
            let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
            for (state, initial, journal) in &replays {
                self.encode_linear_attn_gated_delta_replay_dk128(
                    guard.encoder(),
                    &initial.ssm,
                    &journal.ssm,
                    &state.ssm,
                    state.num_value_heads,
                    state.value_head_dim,
                    &chain_rows,
                )?;
            }
            guard.end();
        }
        encode_linear_attn_copies(command_buffer, &copies);
        commit_and_wait(command_buffer)
    }

    /// Advances each linear state along the accepted path `path` (rows of
    /// the tree, root included, topological order) of a tree verification:
    /// replays the journal of these rows from the input state, left intact in
    /// the state, and copies the conv window of the last row. In one command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if a series is not a complete tree series, if the
    /// path is empty or leaves the captures, or if encoding fails.
    #[cfg(feature = "devtools")]
    pub(crate) fn restore_linear_attn_tree(
        &self,
        layers: &[(&LinearAttentionMetalState, &[LinearAttentionMetalState])],
        path: &[usize],
    ) -> Result<()> {
        let Some(&leaf) = path.last() else {
            return Err(InferError::Dimension(
                "restore linear-attn tree: empty path".to_string(),
            ));
        };
        if layers.is_empty() {
            return Ok(());
        }
        let rows = path
            .iter()
            .map(|&row| checked_u32(row, "restore linear-attn tree row"))
            .collect::<Result<Vec<_>>>()?;
        let mut copies = Vec::with_capacity(layers.len());
        for (state, captures) in layers {
            if leaf >= captures.len()
                || !captures.iter().all(|capture| capture.tree)
                || state.conv_len != captures[leaf].conv_len
                || state.ssm_len != captures[0].ssm_len
            {
                return Err(InferError::Shape(format!(
                    "restore linear-attn tree: row {leaf} of {} tree captures",
                    captures.len()
                )));
            }
            copies.push((
                &captures[leaf].conv,
                &state.conv,
                byte_len::<f32>(state.conv_len)?,
            ));
        }
        let command_buffer = self.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(command_buffer.new_compute_command_encoder());
        for (state, captures) in layers {
            self.encode_linear_attn_gated_delta_replay_dk128(
                guard.encoder(),
                &state.ssm,
                &captures[0].ssm,
                &state.ssm,
                state.num_value_heads,
                state.value_head_dim,
                &rows,
            )?;
        }
        guard.end();
        encode_linear_attn_copies(command_buffer, &copies);
        commit_and_wait(command_buffer)
    }

    pub(crate) fn restore_linear_attn_states(
        &self,
        pairs: &[(&LinearAttentionMetalState, &LinearAttentionMetalState)],
    ) -> Result<()> {
        let mut copies = Vec::with_capacity(2 * pairs.len());
        for (state, snapshot) in pairs {
            copies.extend(linear_state_copies(snapshot, state)?);
        }
        self.blit_linear_attn_buffers(&copies)
    }
}

fn encode_linear_attn_copies(
    command_buffer: &metal::CommandBufferRef,
    copies: &[(&Buffer, &Buffer, u64)],
) {
    let blit = command_buffer.new_blit_command_encoder();
    for &(src, dst, bytes) in copies {
        blit.copy_from_buffer(src, 0, dst, 0, bytes);
    }
    blit.end_encoding();
}

fn linear_state_copies<'a>(
    src: &'a LinearAttentionMetalState,
    dst: &'a LinearAttentionMetalState,
) -> Result<[(&'a Buffer, &'a Buffer, u64); 2]> {
    if src.conv_len != dst.conv_len || src.ssm_len != dst.ssm_len || src.ssm_bf16 != dst.ssm_bf16 {
        return Err(InferError::Shape(format!(
            "copy linear-attn: source conv={}/ssm={}/bf16={} ≠ destination conv={}/ssm={}/bf16={}",
            src.conv_len, src.ssm_len, src.ssm_bf16, dst.conv_len, dst.ssm_len, dst.ssm_bf16
        )));
    }
    Ok([
        (&src.conv, &dst.conv, byte_len::<f32>(src.conv_len)?),
        (&src.ssm, &dst.ssm, linear_ssm_byte_len(src)?),
    ])
}

#[cfg(feature = "devtools")]
fn diff_f32_slices(left: &[f32], right: &[f32]) -> Result<(f32, f32)> {
    if left.len() != right.len() {
        return Err(InferError::Dimension(format!(
            "diff f32: gauche={} droite={}",
            left.len(),
            right.len()
        )));
    }
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    for (left, right) in left.iter().zip(right.iter()) {
        let delta = (*left - *right).abs();
        max_abs = max_abs.max(delta);
        sum_abs += f64::from(delta);
    }
    let mean_abs = if left.is_empty() {
        0.0
    } else {
        (sum_abs / left.len() as f64) as f32
    };
    Ok((max_abs, mean_abs))
}

fn linear_ssm_byte_len(state: &LinearAttentionMetalState) -> Result<u64> {
    if state.ssm_bf16 {
        return byte_len::<u16>(state.ssm_len);
    }
    byte_len::<f32>(state.ssm_len)
}

fn profile_linear_segment<F>(
    metal: &MetalExecutor,
    warmup: u32,
    iters: u32,
    mut encode: F,
) -> Result<f64>
where
    F: FnMut(&ComputeCommandEncoderRef, &mut Vec<Buffer>) -> Result<()>,
{
    if iters == 0 {
        return Err(InferError::Dimension(
            "linear-attn split iters nul".to_string(),
        ));
    }
    for _ in 0..warmup {
        let command_buffer = metal.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        let mut owned = Vec::new();
        encode(encoder, &mut owned)?;
        encoder_guard.end();
        set_commit_label("linear_attn");
        commit_and_wait(command_buffer)?;
    }
    let started = std::time::Instant::now();
    for _ in 0..iters {
        let command_buffer = metal.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoder_guard = EncoderEndGuard::new(encoder);
        let mut owned = Vec::new();
        encode(encoder, &mut owned)?;
        encoder_guard.end();
        set_commit_label("linear_attn");
        commit_and_wait(command_buffer)?;
    }
    Ok(started.elapsed().as_secs_f64() * 1000.0 / f64::from(iters))
}
