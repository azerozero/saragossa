//! Elementary Metal kernels of linear-attention.

use super::*;

#[cfg(test)]
thread_local! {
    static NAX_TEST_DISABLED: Cell<bool> = const { Cell::new(false) };
    static NAX_HV32_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn with_linear_nax_disabled<R>(disabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NAX_TEST_DISABLED.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(NAX_TEST_DISABLED.with(|v| v.replace(disabled)));
    run()
}

#[cfg(test)]
pub(crate) fn linear_nax_hv32_calls() -> usize {
    NAX_HV32_CALLS.with(Cell::get)
}

const LINEAR_ATTN_TG_WIDTH: u64 = 32;

impl LinearAttentionStepSpec {
    pub(super) fn rms_gate_batch_dims(self, batch: usize, bf16: bool) -> Result<[u32; 3]> {
        // A direct projection is already expecting packed input. Writing f32
        // here would leave it reading the wrong layout.
        if bf16 && !self.l2_qk_sigmoid_gate {
            return Err(InferError::Config(
                "bf16 linear-attention RMS output requires the sigmoid gate".into(),
            ));
        }
        Ok([
            checked_u32(self.num_value_heads, "linear-attn value heads")?,
            checked_u32(self.value_head_dim, "linear-attn value head dim")?,
            checked_u32(batch, "linear-attn rms batch")?,
        ])
    }
}

/// One nonempty chunk of a stateful f32 scan. The caller supplies the initial
/// SSM `[heads, values, keys]` and receives the final SSM in the same buffer.
/// Each workgroup owns disjoint state rows until writeback. Only the valid
/// `[steps, heads, values]` outputs are written, including a partial tile.
///
/// For adjacent row ranges A and B, feed the final state of A into B.
/// Concatenating the outputs must reproduce a scan of A+B, including its
/// final state. Exact scans preserve every bit. Reassociated kernels such
/// as gated-delta NAX retain their own numerical tolerances.
///
/// Gated delta needs only the SSM after input preparation. Mamba must also
/// carry its unreduced angle and previous k/x across the same boundary.
/// Rounding that history is a cache policy outside the scan.
pub(crate) struct StatefulScan<'a> {
    state: &'a BufferRef,
    output: &'a BufferRef,
    pub(crate) steps: u32,
}

impl<'a> StatefulScan<'a> {
    pub(crate) fn new(
        steps: usize,
        [heads, values, keys]: [usize; 3],
        state: &'a BufferRef,
        output: &'a BufferRef,
    ) -> Result<Self> {
        let width = checked_len(heads, values, "scan width")?;
        let state_len = checked_len(width, keys, "scan state")?;
        let output_len = checked_len(steps, width, "scan output")?;
        if state_len == 0
            || output_len == 0
            || state.length() < byte_len::<f32>(state_len)?
            || output.length() < byte_len::<f32>(output_len)?
            || std::ptr::eq(state, output)
        {
            return Err(InferError::Dimension(format!(
                "invalid scan buffers for {steps} steps, state [{heads}, {values}, {keys}]"
            )));
        }
        Ok(Self {
            state,
            output,
            steps: checked_u32(steps, "scan steps")?,
        })
    }

    /// Both DeltaNet encoders take the same checked in-place state and output.
    pub(super) fn buffers(&self) -> (&'a BufferRef, &'a BufferRef) {
        (self.state, self.output)
    }

    /// NAX has separate initial/final slots, while Mamba uses one read/write
    /// slot. Both must leave the next chunk's input in the original storage.
    pub(crate) fn bind_in_place(
        &self,
        encoder: &ComputeCommandEncoderRef,
        [state_in, state_out]: [u64; 2],
        y: u64,
    ) {
        encoder.set_buffer(state_in, Some(self.state), 0);
        if state_out != state_in {
            encoder.set_buffer(state_out, Some(self.state), 0);
        }
        encoder.set_buffer(y, Some(self.output), 0);
    }
}

/// Layout of the inputs of the batched conv/norms/gates kernel: stride (in
/// elements) of the qkv rows and of the beta/gate rows, byte offsets of the
/// beta and gate columns. Contiguous in prefill; in MTP verification the rows
/// are the concatenated qkv+z and beta+gate outputs.
#[derive(Clone, Copy)]
pub(crate) struct LinearAttnBatchLayout {
    pub qkv_stride: usize,
    pub beta_offset: u64,
    pub gate_offset: u64,
    pub gate_stride: usize,
}

impl LinearAttnBatchLayout {
    pub(crate) fn contiguous(spec: LinearAttentionStepSpec) -> Self {
        Self {
            qkv_stride: 2 * spec.num_key_heads * spec.key_head_dim
                + spec.num_value_heads * spec.value_head_dim,
            beta_offset: 0,
            gate_offset: 0,
            gate_stride: spec.num_value_heads,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Metal encoding wrappers: buffers, dimensions and offsets stay explicit"
)]
impl MetalExecutor {
    pub(super) fn encode_linear_attn_conv(
        &self,
        encoder: &ComputeCommandEncoderRef,
        qkv_buffer: &BufferRef,
        conv_weight_buffer: &BufferRef,
        conv_state_buffer: &BufferRef,
        conv_out_buffer: &BufferRef,
        conv_dim: usize,
        kernel: usize,
    ) -> Result<()> {
        self.encode_linear_attn_conv_with_offset(
            encoder,
            qkv_buffer,
            0,
            conv_weight_buffer,
            conv_state_buffer,
            conv_out_buffer,
            conv_dim,
            kernel,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + offset + dimensions"
    )]
    pub(super) fn encode_linear_attn_conv_with_offset(
        &self,
        encoder: impl DispatchEncoder,
        qkv_buffer: &BufferRef,
        qkv_offset: u64,
        conv_weight_buffer: &BufferRef,
        conv_state_buffer: &BufferRef,
        conv_out_buffer: &BufferRef,
        conv_dim: usize,
        kernel: usize,
    ) -> Result<()> {
        self.encode_linear_attn_conv_with_offsets(
            encoder,
            qkv_buffer,
            qkv_offset,
            conv_weight_buffer,
            conv_state_buffer,
            conv_out_buffer,
            0,
            conv_dim,
            kernel,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + offsets + dimensions"
    )]
    pub(super) fn encode_linear_attn_conv_with_offsets(
        &self,
        encoder: impl DispatchEncoder,
        qkv_buffer: &BufferRef,
        qkv_offset: u64,
        conv_weight_buffer: &BufferRef,
        conv_state_buffer: &BufferRef,
        conv_out_buffer: &BufferRef,
        conv_out_offset: u64,
        conv_dim: usize,
        kernel: usize,
    ) -> Result<()> {
        let dims = [
            checked_u32(conv_dim, "linear-attn conv_dim")?,
            checked_u32(kernel, "linear-attn conv kernel")?,
        ];
        let use_k4 = linear_conv_k4_enabled() && kernel == 4;
        let pipeline = if use_k4 {
            &self.linear_attn_conv_silu_k4_f32
        } else {
            &self.linear_attn_conv_silu_f32
        };
        encoder.bind_pipeline(pipeline)?;
        encoder.set_buffer(0, Some(qkv_buffer), qkv_offset);
        encoder.set_buffer(1, Some(conv_weight_buffer), 0);
        encoder.set_buffer(2, Some(conv_state_buffer), 0);
        encoder.set_buffer(3, Some(conv_out_buffer), conv_out_offset);
        set_u32_bytes(&encoder, 4, &dims, "linear_attn_conv_dims")?;
        self.dispatch_1d(encoder, pipeline, conv_dim)
    }

    pub(super) fn encode_linear_attn_norm_gates(
        &self,
        encoder: &ComputeCommandEncoderRef,
        conv_out_buffer: &BufferRef,
        beta_input_buffer: &BufferRef,
        gate_input_buffer: &BufferRef,
        a_log_buffer: &BufferRef,
        dt_bias_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        self.encode_linear_attn_norm_gates_with_offsets(
            encoder,
            conv_out_buffer,
            beta_input_buffer,
            0,
            gate_input_buffer,
            0,
            a_log_buffer,
            dt_bias_buffer,
            q_norm_buffer,
            k_norm_buffer,
            beta_buffer,
            decay_buffer,
            spec,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + offsets + dimensions"
    )]
    pub(super) fn encode_linear_attn_norm_gates_with_offsets(
        &self,
        encoder: impl DispatchEncoder,
        conv_out_buffer: &BufferRef,
        beta_input_buffer: &BufferRef,
        beta_input_offset: u64,
        gate_input_buffer: &BufferRef,
        gate_input_offset: u64,
        a_log_buffer: &BufferRef,
        dt_bias_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        self.encode_linear_attn_norm_gates_with_all_offsets(
            encoder,
            conv_out_buffer,
            0,
            beta_input_buffer,
            beta_input_offset,
            gate_input_buffer,
            gate_input_offset,
            a_log_buffer,
            dt_bias_buffer,
            q_norm_buffer,
            0,
            k_norm_buffer,
            0,
            beta_buffer,
            0,
            decay_buffer,
            0,
            spec,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + offsets + dimensions"
    )]
    pub(super) fn encode_linear_attn_norm_gates_with_all_offsets(
        &self,
        encoder: impl DispatchEncoder,
        conv_out_buffer: &BufferRef,
        conv_out_offset: u64,
        beta_input_buffer: &BufferRef,
        beta_input_offset: u64,
        gate_input_buffer: &BufferRef,
        gate_input_offset: u64,
        a_log_buffer: &BufferRef,
        dt_bias_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        q_norm_offset: u64,
        k_norm_buffer: &BufferRef,
        k_norm_offset: u64,
        beta_buffer: &BufferRef,
        beta_offset: u64,
        decay_buffer: &BufferRef,
        decay_offset: u64,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let dims = [
            checked_u32(spec.num_key_heads, "linear-attn key heads")?,
            checked_u32(spec.num_value_heads, "linear-attn value heads")?,
            checked_u32(spec.key_head_dim, "linear-attn key head dim")?,
            checked_u32(spec.value_head_dim, "linear-attn value head dim")?,
        ];
        let inv = (spec.key_head_dim as f32).powf(-0.5);
        let groups = spec.num_key_heads.max(spec.num_value_heads);
        let use_dk128 = linear_norm_dk128_enabled() && spec.key_head_dim == 128;
        let (pipeline, scales) = if spec.l2_qk_sigmoid_gate {
            // Flash-Next : q = l2(q)·d^-½, k = l2(k) (`key_scale(…, false)`).
            if spec.key_head_dim != 128 {
                return Err(InferError::Metal(format!(
                    "linear-attn l2: key_head_dim {} not supported (128 required)",
                    spec.key_head_dim
                )));
            }
            (&self.linear_attn_norm_gates_l2_dk128_f32, [inv, 1.0])
        } else if use_dk128 {
            (&self.linear_attn_norm_gates_dk128_f32, [inv * inv, inv])
        } else {
            (&self.linear_attn_norm_gates_f32, [inv * inv, inv])
        };
        encoder.bind_pipeline(pipeline)?;
        encoder.set_buffer(0, Some(conv_out_buffer), conv_out_offset);
        encoder.set_buffer(1, Some(beta_input_buffer), beta_input_offset);
        encoder.set_buffer(2, Some(gate_input_buffer), gate_input_offset);
        encoder.set_buffer(3, Some(a_log_buffer), 0);
        encoder.set_buffer(4, Some(dt_bias_buffer), 0);
        encoder.set_buffer(5, Some(q_norm_buffer), q_norm_offset);
        encoder.set_buffer(6, Some(k_norm_buffer), k_norm_offset);
        encoder.set_buffer(7, Some(beta_buffer), beta_offset);
        encoder.set_buffer(8, Some(decay_buffer), decay_offset);
        set_u32_bytes(&encoder, 9, &dims, "linear_attn_norm_dims")?;
        set_f32_bytes(&encoder, 10, &scales, "linear_attn_norm_scales")?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(groups, "linear-attn norm groups")?, 1, 1),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Per-step SSM state captures that the `seq_capture` kernel can write (8 slots).
    pub(super) const LINEAR_ATTN_SEQ_MAX_CAPTURES: usize = 8;

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: sequence scan + explicit buffers"
    )]
    pub(super) fn encode_linear_attn_gated_delta_seq_dk128(
        &self,
        encoder: &ComputeCommandEncoderRef,
        conv_out_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        ssm_state_buffer: &BufferRef,
        ssm_bf16: bool,
        y_buffer: &BufferRef,
        steps: usize,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        if steps == 0 {
            return Err(InferError::Dimension(
                "linear-attn seq steps empty".to_string(),
            ));
        }
        if spec.key_head_dim != 128 {
            return Err(InferError::Dimension(format!(
                "linear-attn seq expects key_head_dim=128, got {}",
                spec.key_head_dim
            )));
        }
        let repeat = spec
            .num_value_heads
            .checked_div(spec.num_key_heads)
            .ok_or_else(|| InferError::Metal("linear-attn seq repeat nul".to_string()))?;
        let dims = [
            checked_u32(spec.num_value_heads, "linear-attn seq value heads")?,
            checked_u32(spec.value_head_dim, "linear-attn seq value dim")?,
            checked_u32(spec.key_head_dim, "linear-attn seq key dim")?,
            checked_u32(repeat, "linear-attn seq repeat")?,
        ];
        let pipeline = if ssm_bf16 {
            &self.linear_attn_gated_delta_seq_dk128_bf16_tg4_f32
        } else {
            &self.linear_attn_gated_delta_seq_dk128_tg4_f32
        };
        encoder.set_compute_pipeline_state(pipeline);
        ops::scan::qwen::bind_sequence(
            self.qwen_ops.scan,
            encoder,
            spec,
            steps,
            ssm_bf16,
            [
                conv_out_buffer,
                q_norm_buffer,
                k_norm_buffer,
                beta_buffer,
                decay_buffer,
                ssm_state_buffer,
                y_buffer,
            ],
        )?;
        set_u32_bytes(encoder, 7, &dims, "linear_attn_seq_delta_dims")?;
        set_u32_bytes(
            encoder,
            8,
            &[checked_u32(steps, "linear-attn seq steps")?],
            "linear_attn_seq_delta_steps",
        )?;
        profile_dispatch();
        let value_head_dim = checked_nsuint(spec.value_head_dim, "linear-attn seq value dim")?;
        let tg_rows = self
            .kernel_profile
            .linear_delta_tg_rows(false)
            .min(value_head_dim);
        encoder.dispatch_threads(
            MTLSize::new(
                LINEAR_ATTN_TG_WIDTH,
                value_head_dim,
                checked_nsuint(spec.num_value_heads, "linear-attn seq value heads")?,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, tg_rows, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    /// Per-sequence delta over `steps` rows (f32, dk128) with a capture of the SSM
    /// state after each row `t < captures.len()` (at most 8), in one dispatch:
    /// replaces `steps` `delta_row` dispatches and `captures.len()` state copies.
    #[expect(
        clippy::too_many_arguments,
        reason = "buffers of a linear-attn step + captures: interface of the delta encoders"
    )]
    pub(super) fn encode_linear_attn_gated_delta_seq_captures_dk128(
        &self,
        encoder: impl DispatchEncoder,
        conv_out_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        ssm_state_buffer: &BufferRef,
        y_buffer: &BufferRef,
        steps: usize,
        captures: &[&BufferRef],
        journal: bool,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        // Journal: `captures` = [input state, journal], no per-step capture.
        if steps == 0
            || captures.len() > Self::LINEAR_ATTN_SEQ_MAX_CAPTURES
            || captures.len() >= steps
            || (journal
                && (captures.len() != 2
                    || steps > super::linear_attention::LINEAR_ATTN_JOURNAL_ROWS))
        {
            return Err(InferError::Dimension(format!(
                "linear-attn seq captures: {} captures for {steps} steps (max {})",
                captures.len(),
                Self::LINEAR_ATTN_SEQ_MAX_CAPTURES
            )));
        }
        if spec.key_head_dim != 128 {
            return Err(InferError::Dimension(format!(
                "linear-attn seq expects key_head_dim=128, got {}",
                spec.key_head_dim
            )));
        }
        let repeat = spec
            .num_value_heads
            .checked_div(spec.num_key_heads)
            .ok_or_else(|| InferError::Metal("linear-attn seq repeat nul".to_string()))?;
        let dims = [
            checked_u32(spec.num_value_heads, "linear-attn seq value heads")?,
            checked_u32(spec.value_head_dim, "linear-attn seq value dim")?,
            checked_u32(spec.key_head_dim, "linear-attn seq key dim")?,
            checked_u32(repeat, "linear-attn seq repeat")?,
        ];
        encoder.choice(crate::chrome_trace::paths::Choice::Sequential);
        encoder.bind_pipeline(&self.linear_attn_gated_delta_seq_capture_dk128_tg4_f32)?;
        if journal && self.qwen_ops.scan && !spec.l2_qk_sigmoid_gate {
            let [initial, log, ..] = captures else {
                return Err(InferError::Dimension("incomplete DeltaNet journal".into()));
            };
            ops::scan::qwen::check_journal(
                spec.num_value_heads,
                spec.value_head_dim,
                initial,
                log,
                ssm_state_buffer,
            )?;
        }
        ops::scan::qwen::bind_sequence(
            self.qwen_ops.scan,
            encoder,
            spec,
            steps,
            false,
            [
                conv_out_buffer,
                q_norm_buffer,
                k_norm_buffer,
                beta_buffer,
                decay_buffer,
                ssm_state_buffer,
                y_buffer,
            ],
        )?;
        set_u32_bytes(&encoder, 7, &dims, "linear_attn_seq_delta_dims")?;
        set_u32_bytes(
            &encoder,
            8,
            &[checked_u32(steps, "linear-attn seq steps")?],
            "linear_attn_seq_delta_steps",
        )?;
        set_u32_bytes(
            &encoder,
            9,
            &[checked_u32(
                if journal { 0 } else { captures.len() },
                "linear-attn seq captures",
            )?],
            "linear_attn_seq_delta_captures",
        )?;
        set_u32_bytes(
            &encoder,
            18,
            &[u32::from(journal)],
            "linear_attn_seq_delta_journal",
        )?;
        // Unused slots point at the first capture (never read beyond
        // `capture_count`): all the kernel buffers stay bound.
        for slot in 0..Self::LINEAR_ATTN_SEQ_MAX_CAPTURES {
            let buffer = captures.get(slot).or(captures.first()).copied();
            encoder.set_buffer(10 + slot as u64, buffer.or(Some(ssm_state_buffer)), 0);
        }
        encoder.profile_dispatch();
        let value_head_dim = checked_nsuint(spec.value_head_dim, "linear-attn seq value dim")?;
        let tg_rows = self
            .kernel_profile
            .linear_delta_tg_rows(false)
            .min(value_head_dim);
        encoder.dispatch_threads(
            MTLSize::new(
                LINEAR_ATTN_TG_WIDTH,
                value_head_dim,
                checked_nsuint(spec.num_value_heads, "linear-attn seq value heads")?,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, tg_rows, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Gated-delta scan of a verification tree (f32, dk128, journal mode):
    /// row `t` starts from the state of `parents[t]` (input state for the root).
    /// Writes `y` and the delta/k/decay journal into `journal_buffer`; the input
    /// state `ssm_state_buffer` is only read.
    #[expect(
        clippy::too_many_arguments,
        reason = "buffers of a linear-attn step + journal and tree parents"
    )]
    pub(super) fn encode_linear_attn_gated_delta_tree_journal_dk128(
        &self,
        encoder: impl DispatchEncoder,
        conv_out_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        ssm_state_buffer: &BufferRef,
        y_buffer: &BufferRef,
        journal_buffer: &BufferRef,
        parents: &[u32],
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let steps = parents.len();
        if steps == 0
            || steps > super::linear_attention::LINEAR_ATTN_JOURNAL_ROWS
            || spec.key_head_dim != 128
        {
            return Err(InferError::Dimension(format!(
                "linear-attn tree scan: {steps} rows (max {}), key_head_dim={}",
                super::linear_attention::LINEAR_ATTN_JOURNAL_ROWS,
                spec.key_head_dim
            )));
        }
        let repeat = spec
            .num_value_heads
            .checked_div(spec.num_key_heads)
            .ok_or_else(|| InferError::Metal("linear-attn tree scan repeat is zero".to_string()))?;
        let dims = [
            checked_u32(spec.num_value_heads, "linear-attn tree scan value heads")?,
            checked_u32(spec.value_head_dim, "linear-attn tree scan value dim")?,
            checked_u32(spec.key_head_dim, "linear-attn tree scan key dim")?,
            checked_u32(repeat, "linear-attn tree scan repeat")?,
        ];
        encoder.bind_pipeline(&self.linear_attn_gated_delta_tree_journal_dk128_tg4_f32)?;
        if self.qwen_ops.scan && !spec.l2_qk_sigmoid_gate {
            ops::scan::qwen::check_journal(
                spec.num_value_heads,
                spec.value_head_dim,
                ssm_state_buffer,
                journal_buffer,
                ssm_state_buffer,
            )?;
            #[cfg(test)]
            ops::shadow::visit_rows("qwen_tree", steps);
        }
        ops::scan::qwen::bind_sequence(
            self.qwen_ops.scan,
            encoder,
            spec,
            steps,
            false,
            [
                conv_out_buffer,
                q_norm_buffer,
                k_norm_buffer,
                beta_buffer,
                decay_buffer,
                ssm_state_buffer,
                y_buffer,
            ],
        )?;
        set_u32_bytes(&encoder, 7, &dims, "linear_attn_tree_scan_dims")?;
        set_u32_bytes(
            &encoder,
            8,
            &[checked_u32(steps, "linear-attn tree scan steps")?],
            "linear_attn_tree_scan_steps",
        )?;
        encoder.set_buffer(9, Some(journal_buffer), 0);
        set_u32_bytes(&encoder, 10, parents, "linear_attn_tree_scan_parents")?;
        encoder.profile_dispatch();
        let value_head_dim =
            checked_nsuint(spec.value_head_dim, "linear-attn tree scan value dim")?;
        let tg_rows = self
            .kernel_profile
            .linear_delta_tg_rows(false)
            .min(value_head_dim);
        encoder.dispatch_threads(
            MTLSize::new(
                LINEAR_ATTN_TG_WIDTH,
                value_head_dim,
                checked_nsuint(spec.num_value_heads, "linear-attn tree scan value heads")?,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, tg_rows, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Journal-mode rollback: replays the journal rows `rows` (in that order:
    /// `0..n` as a chain, the accepted path of a tree) from the input state and
    /// writes the resulting state into `ssm_state_buffer`.
    pub(super) fn encode_linear_attn_gated_delta_replay_dk128(
        &self,
        encoder: &ComputeCommandEncoderRef,
        initial_buffer: &BufferRef,
        journal_buffer: &BufferRef,
        ssm_state_buffer: &BufferRef,
        num_value_heads: usize,
        value_head_dim: usize,
        rows: &[u32],
    ) -> Result<()> {
        let journal_rows = super::linear_attention::LINEAR_ATTN_JOURNAL_ROWS;
        if rows.is_empty() || rows.iter().any(|&row| row as usize >= journal_rows) {
            return Err(InferError::Dimension(format!(
                "linear-attn replay: rows {rows:?} outside the journal ({journal_rows} rows)"
            )));
        }
        let steps = rows.len();
        if self.qwen_ops.scan {
            ops::scan::qwen::check_journal(
                num_value_heads,
                value_head_dim,
                initial_buffer,
                journal_buffer,
                ssm_state_buffer,
            )?;
            #[cfg(test)]
            ops::shadow::visit_rows("qwen_replay", steps);
        }
        let dims = [
            checked_u32(num_value_heads, "linear-attn replay value heads")?,
            checked_u32(value_head_dim, "linear-attn replay value dim")?,
            128,
        ];
        encoder.set_compute_pipeline_state(&self.linear_attn_gated_delta_replay_dk128_tg4_f32);
        encoder.set_buffer(0, Some(initial_buffer), 0);
        encoder.set_buffer(1, Some(journal_buffer), 0);
        encoder.set_buffer(2, Some(ssm_state_buffer), 0);
        set_u32_bytes(encoder, 3, &dims, "linear_attn_replay_dims")?;
        set_u32_bytes(
            encoder,
            4,
            &[checked_u32(steps, "linear-attn replay steps")?],
            "linear_attn_replay_steps",
        )?;
        set_u32_bytes(encoder, 5, rows, "linear_attn_replay_rows")?;
        profile_dispatch();
        let value_head_dim = checked_nsuint(value_head_dim, "linear-attn replay value dim")?;
        let tg_rows = self
            .kernel_profile
            .linear_delta_tg_rows(false)
            .min(value_head_dim);
        encoder.dispatch_threads(
            MTLSize::new(
                LINEAR_ATTN_TG_WIDTH,
                value_head_dim,
                checked_nsuint(num_value_heads, "linear-attn replay value heads")?,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, tg_rows, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "encoding wrapper: explicit buffers"
    )]
    /// Gated delta recurrence of a linear layer through MLX's NAX kernel:
    /// q/k `[T, key_dim]`, v read from `conv_out` at `2 * key_dim`, SSM state
    /// `[Hv, Dv, Dk]` updated in place. `false` outside the kernel's scope.
    pub(super) fn encode_gated_delta_nax(
        &self,
        encoder: &ComputeCommandEncoderRef,
        conv_out_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        ssm_state_buffer: &BufferRef,
        y_buffer: &BufferRef,
        steps: usize,
        spec: LinearAttentionStepSpec,
    ) -> Result<bool> {
        #[cfg(test)]
        if NAX_TEST_DISABLED.with(Cell::get) {
            return Ok(false);
        }
        let pipeline = match (
            spec.num_key_heads,
            spec.num_value_heads,
            spec.key_head_dim,
            spec.value_head_dim,
        ) {
            (16, 32, 128, 128) => &self.gated_delta_nax_hk16_hv32,
            (16, 48, 128, 128) => &self.gated_delta_nax_hk16_hv48,
            _ => return Ok(false),
        };
        let Some(pso) = pipeline.as_ref() else {
            return Ok(false);
        };
        let key_dim = spec.num_key_heads * spec.key_head_dim;
        let conv_dim = 2 * key_dim + spec.num_value_heads * spec.value_head_dim;
        if self.qwen_ops.scan && !spec.l2_qk_sigmoid_gate {
            ops::scan::qwen::Delta::Sequence(steps).offsets(
                spec,
                [
                    conv_out_buffer,
                    q_norm_buffer,
                    k_norm_buffer,
                    beta_buffer,
                    decay_buffer,
                ],
                ssm_state_buffer,
                y_buffer,
            )?;
            #[cfg(test)]
            ops::shadow::visit_rows("qwen_scan_nax", steps);
        }
        let scan = StatefulScan::new(
            steps,
            [spec.num_value_heads, spec.value_head_dim, spec.key_head_dim],
            ssm_state_buffer,
            y_buffer,
        )?;
        let steps = checked_i32_bytes(steps, "gated delta NAX T")?;
        let v_ld = checked_i32_bytes(conv_dim, "gated delta NAX v_ld")?;
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(q_norm_buffer), 0);
        encoder.set_buffer(1, Some(k_norm_buffer), 0);
        encoder.set_buffer(
            2,
            Some(conv_out_buffer),
            byte_offset_f32(2 * key_dim, "gated delta NAX v offset")?,
        );
        scan.bind_in_place(encoder, [3, 7], 6);
        encoder.set_buffer(4, Some(decay_buffer), 0);
        encoder.set_buffer(5, Some(beta_buffer), 0);
        encoder.set_bytes(8, 4, (&steps as *const i32).cast());
        // Without a state cache (constant 200 is wrong): 9-11 are never read.
        for index in 9..12 {
            encoder.set_buffer(index, Some(ssm_state_buffer), 0);
        }
        encoder.set_bytes(12, 4, (&v_ld as *const i32).cast());
        profile_dispatch();
        // One column of 16 values per simdgroup, 4 simdgroups per group.
        encoder.dispatch_thread_groups(
            MTLSize::new(
                1,
                checked_nsuint(spec.value_head_dim / 64, "gated delta NAX dv")?,
                checked_nsuint(spec.num_value_heads, "gated delta NAX hv")?,
            ),
            MTLSize::new(32, 4, 1),
        );
        post_dispatch_barrier(encoder);
        #[cfg(test)]
        if spec.num_value_heads == 32 {
            NAX_HV32_CALLS.with(|v| v.set(v.get() + 1));
        }
        Ok(true)
    }

    /// Legacy entry kept to refuse LINEAR_CHUNKED explicitly. The scalar and
    /// tensor-core kernels were removed: unstable decay ratios, unmasked tails
    /// and insufficient device synchronization. No dispatch or state write is
    /// encoded.
    #[expect(
        clippy::too_many_arguments,
        reason = "legacy entry of the chunked encoder"
    )]
    pub(super) fn encode_chunk_delta_seq_layout(
        &self,
        _encoder: &ComputeCommandEncoderRef,
        _conv_out_buffer: &BufferRef,
        _q_norm_buffer: &BufferRef,
        _k_norm_buffer: &BufferRef,
        _beta_buffer: &BufferRef,
        _decay_buffer: &BufferRef,
        _ssm_state_buffer: &BufferRef,
        _y_buffer: &BufferRef,
        _steps: usize,
        _spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        Err(InferError::Config(
            "SARAGOSSA_RUST_LINEAR_CHUNKED: path removed (race, bounds and decay ratios); remove the flag to keep NAX or the sequential scan".into(),
        ))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "conv+norm linear-attn fusion: all the buffers of the pair stay explicit"
    )]
    pub(super) fn encode_linear_attn_conv_norm_gates_k4_dk128_with_offsets(
        &self,
        encoder: impl DispatchEncoder,
        qkv_buffer: &BufferRef,
        qkv_offset: u64,
        beta_input_buffer: &BufferRef,
        beta_input_offset: u64,
        gate_input_buffer: &BufferRef,
        gate_input_offset: u64,
        conv_weight_buffer: &BufferRef,
        conv_state_buffer: &BufferRef,
        a_log_buffer: &BufferRef,
        dt_bias_buffer: &BufferRef,
        conv_out_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        self.encode_linear_attn_conv_norm_gates_k4_dk128_with_all_offsets(
            encoder,
            qkv_buffer,
            qkv_offset,
            beta_input_buffer,
            beta_input_offset,
            gate_input_buffer,
            gate_input_offset,
            conv_weight_buffer,
            conv_state_buffer,
            a_log_buffer,
            dt_bias_buffer,
            conv_out_buffer,
            0,
            q_norm_buffer,
            0,
            k_norm_buffer,
            0,
            beta_buffer,
            0,
            decay_buffer,
            0,
            spec,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "conv+norm linear-attn fusion: batched buffers and offsets stay explicit"
    )]
    pub(super) fn encode_linear_attn_conv_norm_gates_k4_dk128_with_all_offsets(
        &self,
        encoder: impl DispatchEncoder,
        qkv_buffer: &BufferRef,
        qkv_offset: u64,
        beta_input_buffer: &BufferRef,
        beta_input_offset: u64,
        gate_input_buffer: &BufferRef,
        gate_input_offset: u64,
        conv_weight_buffer: &BufferRef,
        conv_state_buffer: &BufferRef,
        a_log_buffer: &BufferRef,
        dt_bias_buffer: &BufferRef,
        conv_out_buffer: &BufferRef,
        conv_out_offset: u64,
        q_norm_buffer: &BufferRef,
        q_norm_offset: u64,
        k_norm_buffer: &BufferRef,
        k_norm_offset: u64,
        beta_buffer: &BufferRef,
        beta_offset: u64,
        decay_buffer: &BufferRef,
        decay_offset: u64,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let dims = [
            checked_u32(spec.num_key_heads, "linear-attn fused key heads")?,
            checked_u32(spec.num_value_heads, "linear-attn fused value heads")?,
            checked_u32(spec.key_head_dim, "linear-attn fused key dim")?,
            checked_u32(spec.value_head_dim, "linear-attn fused value dim")?,
        ];
        let inv = (spec.key_head_dim as f32).powf(-0.5);
        let scales = [inv * inv, inv];
        let groups = spec.num_key_heads.max(spec.num_value_heads);
        if spec.l2_qk_sigmoid_gate {
            return Err(InferError::Metal(
                "linear-attn: l2/sigma variant (Flash-Next) not supported by this kernel"
                    .to_string(),
            ));
        }
        encoder.bind_pipeline(&self.linear_attn_conv_norm_gates_k4_dk128_f32)?;
        encoder.set_buffer(0, Some(qkv_buffer), qkv_offset);
        encoder.set_buffer(1, Some(beta_input_buffer), beta_input_offset);
        encoder.set_buffer(2, Some(gate_input_buffer), gate_input_offset);
        encoder.set_buffer(3, Some(conv_weight_buffer), 0);
        encoder.set_buffer(4, Some(conv_state_buffer), 0);
        encoder.set_buffer(5, Some(a_log_buffer), 0);
        encoder.set_buffer(6, Some(dt_bias_buffer), 0);
        encoder.set_buffer(7, Some(conv_out_buffer), conv_out_offset);
        encoder.set_buffer(8, Some(q_norm_buffer), q_norm_offset);
        encoder.set_buffer(9, Some(k_norm_buffer), k_norm_offset);
        encoder.set_buffer(10, Some(beta_buffer), beta_offset);
        encoder.set_buffer(11, Some(decay_buffer), decay_offset);
        set_u32_bytes(&encoder, 12, &dims, "linear_attn_fused_conv_norm_dims")?;
        set_f32_bytes(&encoder, 13, &scales, "linear_attn_fused_conv_norm_scales")?;
        #[cfg(feature = "devtools")]
        encoder.observe(|| {
            crate::runtime_flags::pairwise::mark(crate::runtime_flags::pairwise::Hit::P3)
        });
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(groups, "linear-attn fused conv norm groups")?,
                1,
                1,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Brick #8: BATCHED conv+norm+gates (1 `groups x batch` grid dispatch + a
    /// conv_state finalize) instead of the per-token loop. Contiguous `[batch, *]`
    /// buffers. The conv reads the initial conv_state (taps p<0), then `finalize`
    /// sets it to the last 3 tokens. Output byte-identical to per-token.
    /// value_head_dim=key_head_dim=128.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + dimensions"
    )]
    pub(super) fn encode_linear_attn_conv_norm_gates_k4_dk128_batch(
        &self,
        encoder: impl DispatchEncoder,
        qkv_buffer: &BufferRef,
        beta_input_buffer: &BufferRef,
        gate_input_buffer: &BufferRef,
        conv_weight_buffer: &BufferRef,
        conv_state_buffer: &BufferRef,
        a_log_buffer: &BufferRef,
        dt_bias_buffer: &BufferRef,
        conv_out_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        batch: usize,
        spec: LinearAttentionStepSpec,
        layout: LinearAttnBatchLayout,
        finalize_state: bool,
        tree: Option<&[u32]>,
    ) -> Result<()> {
        // Verification tree: `[parents..., depths...]` over `batch` rows; the
        // conv state does not advance (each row has its own window).
        if tree.is_some_and(|tree| tree.len() != 2 * batch || finalize_state) {
            return Err(InferError::Dimension(format!(
                "linear-attn tree conv: {} values for {batch} rows (finalize={finalize_state})",
                tree.map_or(0, <[u32]>::len)
            )));
        }
        let dims = [
            checked_u32(spec.num_key_heads, "linear-attn batch key heads")?,
            checked_u32(spec.num_value_heads, "linear-attn batch value heads")?,
            checked_u32(spec.key_head_dim, "linear-attn batch key dim")?,
            checked_u32(spec.value_head_dim, "linear-attn batch value dim")?,
        ];
        let inv = (spec.key_head_dim as f32).powf(-0.5);
        // Same scales as the single-row kernels: l2 (Flash-Next) q·d^-½, k·1.
        let scales = if spec.l2_qk_sigmoid_gate {
            [inv, 1.0]
        } else {
            [inv * inv, inv]
        };
        let groups = spec.num_key_heads.max(spec.num_value_heads);
        let key_dim = checked_len(spec.num_key_heads, spec.key_head_dim, "lin batch key_dim")?;
        let value_dim = checked_len(
            spec.num_value_heads,
            spec.value_head_dim,
            "lin batch value_dim",
        )?;
        let conv_dim = 2 * key_dim + value_dim;
        if spec.l2_qk_sigmoid_gate && tree.is_some() {
            return Err(InferError::Metal(
                "linear-attn: l2/sigma variant (Flash-Next) has no tree kernel".to_string(),
            ));
        }
        let batch_u32 = checked_u32(batch, "linear-attn batch")?;
        encoder.bind_pipeline(if tree.is_some() {
            &self.linear_attn_conv_norm_gates_k4_dk128_tree_f32
        } else if spec.l2_qk_sigmoid_gate {
            &self.linear_attn_conv_norm_gates_k4_dk128_l2_batch_f32
        } else {
            &self.linear_attn_conv_norm_gates_k4_dk128_batch_f32
        })?;
        if let Some(tree) = tree {
            set_u32_bytes(&encoder, 16, tree, "linear_attn_batch_conv_norm_tree")?;
        }
        encoder.set_buffer(0, Some(qkv_buffer), 0);
        encoder.set_buffer(1, Some(beta_input_buffer), layout.beta_offset);
        encoder.set_buffer(2, Some(gate_input_buffer), layout.gate_offset);
        encoder.set_buffer(3, Some(conv_weight_buffer), 0);
        encoder.set_buffer(4, Some(conv_state_buffer), 0);
        encoder.set_buffer(5, Some(a_log_buffer), 0);
        encoder.set_buffer(6, Some(dt_bias_buffer), 0);
        encoder.set_buffer(7, Some(conv_out_buffer), 0);
        encoder.set_buffer(8, Some(q_norm_buffer), 0);
        encoder.set_buffer(9, Some(k_norm_buffer), 0);
        encoder.set_buffer(10, Some(beta_buffer), 0);
        encoder.set_buffer(11, Some(decay_buffer), 0);
        set_u32_bytes(&encoder, 12, &dims, "linear_attn_batch_conv_norm_dims")?;
        set_f32_bytes(&encoder, 13, &scales, "linear_attn_batch_conv_norm_scales")?;
        set_u32_bytes(
            &encoder,
            14,
            &[batch_u32],
            "linear_attn_batch_conv_norm_batch",
        )?;
        let strides = [
            checked_u32(layout.qkv_stride, "linear-attn batch qkv stride")?,
            checked_u32(layout.gate_stride, "linear-attn batch gate stride")?,
        ];
        set_u32_bytes(
            &encoder,
            15,
            &strides,
            "linear_attn_batch_conv_norm_strides",
        )?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(groups, "linear-attn batch conv norm groups")?,
                checked_nsuint(batch, "linear-attn batch conv norm grid")?,
                1,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, 1, 1),
        );
        // The conv read the initial state; the slide sets it to the last 3 tokens.
        // MTP verification defers it: its captures still read the initial state.
        if finalize_state {
            memory_barrier_buffers(&encoder);
            self.encode_linear_attn_conv_state_shift(
                encoder,
                qkv_buffer,
                layout.qkv_stride,
                conv_state_buffer,
                conv_state_buffer,
                conv_dim,
                batch,
            )?;
        }
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Conv window after `batch` rows of `qkv`: into `state_out` (in place if it
    /// is `state_in`, otherwise a capture, the input state staying intact).
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + dimensions"
    )]
    pub(super) fn encode_linear_attn_conv_state_shift(
        &self,
        encoder: impl DispatchEncoder,
        qkv_buffer: &BufferRef,
        qkv_stride: usize,
        state_in: &BufferRef,
        state_out: &BufferRef,
        conv_dim: usize,
        batch: usize,
    ) -> Result<()> {
        let in_place = std::ptr::eq(state_in.as_ptr(), state_out.as_ptr());
        let dims = [
            checked_u32(conv_dim, "linear-attn shift conv_dim")?,
            checked_u32(batch, "linear-attn shift batch")?,
            checked_u32(qkv_stride, "linear-attn shift qkv stride")?,
            u32::from(in_place),
        ];
        encoder.bind_pipeline(&self.linear_attn_conv_state_shift_f32)?;
        encoder.set_buffer(0, Some(qkv_buffer), 0);
        encoder.set_buffer(1, Some(state_in), 0);
        encoder.set_buffer(2, Some(state_out), 0);
        set_u32_bytes(&encoder, 3, &dims, "linear_attn_shift_dims")?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(conv_dim.div_ceil(64), "linear-attn shift groups")?,
                1,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Conv window after row `row` of a verification tree (taps along the
    /// parents, `state_in` beyond the root) into `state_out`, distinct from
    /// `state_in`. `tree` = `[parents..., depths...]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + dimensions + tree"
    )]
    pub(super) fn encode_linear_attn_conv_state_tree(
        &self,
        encoder: impl DispatchEncoder,
        qkv_buffer: &BufferRef,
        qkv_stride: usize,
        state_in: &BufferRef,
        state_out: &BufferRef,
        conv_dim: usize,
        row: usize,
        tree: &[u32],
    ) -> Result<()> {
        let rows = tree.len() / 2;
        if std::ptr::eq(state_in.as_ptr(), state_out.as_ptr())
            || row >= rows
            || !tree.len().is_multiple_of(2)
        {
            return Err(InferError::Dimension(format!(
                "linear-attn tree conv window: row {row} of {rows}, in-place state forbidden"
            )));
        }
        let dims = [
            checked_u32(conv_dim, "linear-attn tree conv conv_dim")?,
            checked_u32(row, "linear-attn tree conv row")?,
            checked_u32(qkv_stride, "linear-attn tree conv qkv stride")?,
            checked_u32(rows, "linear-attn tree conv rows")?,
        ];
        encoder.bind_pipeline(&self.linear_attn_conv_state_tree_f32)?;
        encoder.set_buffer(0, Some(qkv_buffer), 0);
        encoder.set_buffer(1, Some(state_in), 0);
        encoder.set_buffer(2, Some(state_out), 0);
        set_u32_bytes(&encoder, 3, &dims, "linear_attn_conv_tree_dims")?;
        set_u32_bytes(&encoder, 4, tree, "linear_attn_conv_tree")?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(conv_dim.div_ceil(64), "linear-attn tree conv groups")?,
                1,
                1,
            ),
            MTLSize::new(64, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + offsets + dimensions"
    )]
    pub(super) fn encode_linear_attn_norm_gates_inv_dk128_with_offsets(
        &self,
        encoder: impl DispatchEncoder,
        conv_out_buffer: &BufferRef,
        beta_input_buffer: &BufferRef,
        beta_input_offset: u64,
        gate_input_buffer: &BufferRef,
        gate_input_offset: u64,
        a_log_buffer: &BufferRef,
        dt_bias_buffer: &BufferRef,
        q_inv_buffer: &BufferRef,
        k_inv_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let dims = [
            checked_u32(spec.num_key_heads, "linear-attn inv key heads")?,
            checked_u32(spec.num_value_heads, "linear-attn inv value heads")?,
            checked_u32(spec.key_head_dim, "linear-attn inv key dim")?,
            checked_u32(spec.value_head_dim, "linear-attn inv value dim")?,
        ];
        let inv = (spec.key_head_dim as f32).powf(-0.5);
        let scales = [inv * inv, inv];
        let groups = spec.num_key_heads.max(spec.num_value_heads);
        if spec.l2_qk_sigmoid_gate {
            return Err(InferError::Metal(
                "linear-attn: l2/sigma variant (Flash-Next) not supported by this kernel"
                    .to_string(),
            ));
        }
        encoder.bind_pipeline(&self.linear_attn_norm_gates_inv_dk128_f32)?;
        encoder.set_buffer(0, Some(conv_out_buffer), 0);
        encoder.set_buffer(1, Some(beta_input_buffer), beta_input_offset);
        encoder.set_buffer(2, Some(gate_input_buffer), gate_input_offset);
        encoder.set_buffer(3, Some(a_log_buffer), 0);
        encoder.set_buffer(4, Some(dt_bias_buffer), 0);
        encoder.set_buffer(5, Some(q_inv_buffer), 0);
        encoder.set_buffer(6, Some(k_inv_buffer), 0);
        encoder.set_buffer(7, Some(beta_buffer), 0);
        encoder.set_buffer(8, Some(decay_buffer), 0);
        set_u32_bytes(&encoder, 9, &dims, "linear_attn_inv_norm_dims")?;
        set_f32_bytes(&encoder, 10, &scales, "linear_attn_inv_norm_scales")?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(checked_nsuint(groups, "linear-attn inv norm groups")?, 1, 1),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    pub(super) fn encode_linear_attn_gated_delta(
        &self,
        encoder: impl DispatchEncoder,
        conv_out_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        ssm_state_buffer: &BufferRef,
        ssm_bf16: bool,
        y_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        self.encode_linear_attn_gated_delta_row(
            encoder,
            conv_out_buffer,
            q_norm_buffer,
            k_norm_buffer,
            beta_buffer,
            decay_buffer,
            ssm_state_buffer,
            ssm_bf16,
            y_buffer,
            spec,
            0,
        )
    }

    /// One delta step on row `row` of multi-row buffers
    /// (strides conv_dim, key_dim, value_heads, value_dim).
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + dimensions"
    )]
    pub(super) fn encode_linear_attn_gated_delta_row(
        &self,
        encoder: impl DispatchEncoder,
        conv_out_buffer: &BufferRef,
        q_norm_buffer: &BufferRef,
        k_norm_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        ssm_state_buffer: &BufferRef,
        ssm_bf16: bool,
        y_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
        row: usize,
    ) -> Result<()> {
        // The legacy encoder validates row offsets before repeat, dims and
        // pipeline selection. Keep the checked scan plan on its own path.
        let legacy_offsets = if self.qwen_ops.scan && !spec.l2_qk_sigmoid_gate {
            None
        } else {
            let key_dim = checked_len(spec.num_key_heads, spec.key_head_dim, "delta row key_dim")?;
            let value_dim = checked_len(
                spec.num_value_heads,
                spec.value_head_dim,
                "delta row value_dim",
            )?;
            let conv_offset = byte_offset_f32(row * (2 * key_dim + value_dim), "delta row conv")?;
            let qk_offset = byte_offset_f32(row * key_dim, "delta row q/k")?;
            let head_offset = byte_offset_f32(row * spec.num_value_heads, "delta row beta/decay")?;
            let y_offset = byte_offset_f32(row * value_dim, "delta row y")?;
            Some((conv_offset, qk_offset, head_offset, y_offset))
        };
        let repeat = spec
            .num_value_heads
            .checked_div(spec.num_key_heads)
            .ok_or_else(|| InferError::Metal("linear-attn repeat nul".to_string()))?;
        let dims = [
            checked_u32(spec.num_value_heads, "linear-attn value heads")?,
            checked_u32(spec.value_head_dim, "linear-attn value head dim")?,
            checked_u32(spec.key_head_dim, "linear-attn key head dim")?,
            checked_u32(repeat, "linear-attn repeat")?,
        ];
        let use_dk128 = linear_delta_dk128_enabled()
            && spec.key_head_dim == 128
            && spec.value_head_dim.is_multiple_of(4);
        if ssm_bf16 && !use_dk128 {
            return Err(InferError::Metal(
                "linear-attn SSM bf16 requires the dk128 fast path".to_string(),
            ));
        }
        let pipeline = if ssm_bf16 {
            encoder.choice(crate::chrome_trace::paths::Choice::Dk128Bf16);
            &self.linear_attn_gated_delta_dk128_bf16_tg4_f32
        } else if use_dk128 {
            encoder.choice(crate::chrome_trace::paths::Choice::Dk128);
            &self.linear_attn_gated_delta_dk128_tg4_f32
        } else {
            encoder.choice(crate::chrome_trace::paths::Choice::Generic);
            &self.linear_attn_gated_delta_f32
        };
        encoder.bind_pipeline(pipeline)?;
        if let Some((conv_offset, qk_offset, head_offset, y_offset)) = legacy_offsets {
            encoder.set_buffer(0, Some(conv_out_buffer), conv_offset);
            encoder.set_buffer(1, Some(q_norm_buffer), qk_offset);
            encoder.set_buffer(2, Some(k_norm_buffer), qk_offset);
            encoder.set_buffer(3, Some(beta_buffer), head_offset);
            encoder.set_buffer(4, Some(decay_buffer), head_offset);
            encoder.set_buffer(5, Some(ssm_state_buffer), 0);
            encoder.set_buffer(6, Some(y_buffer), y_offset);
        } else {
            ops::scan::qwen::Delta::Row(row).bind(
                encoder,
                spec,
                [
                    conv_out_buffer,
                    q_norm_buffer,
                    k_norm_buffer,
                    beta_buffer,
                    decay_buffer,
                ],
                ssm_state_buffer,
                ssm_bf16,
                y_buffer,
            )?;
        }
        set_u32_bytes(&encoder, 7, &dims, "linear_attn_delta_dims")?;
        encoder.profile_dispatch();
        if use_dk128 {
            let value_head_dim = checked_nsuint(spec.value_head_dim, "linear-attn value dim")?;
            let tg_rows = self
                .kernel_profile
                .linear_delta_tg_rows(ssm_bf16)
                .min(value_head_dim);
            encoder.dispatch_threads(
                MTLSize::new(
                    LINEAR_ATTN_TG_WIDTH,
                    value_head_dim,
                    checked_nsuint(spec.num_value_heads, "linear-attn value heads")?,
                ),
                MTLSize::new(LINEAR_ATTN_TG_WIDTH, tg_rows, 1),
            );
        } else {
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    checked_nsuint(spec.value_head_dim, "linear-attn value dim")?,
                    checked_nsuint(spec.num_value_heads, "linear-attn value heads")?,
                    1,
                ),
                MTLSize::new(LINEAR_ATTN_TG_WIDTH, 1, 1),
            );
        }
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + dimensions"
    )]
    pub(super) fn encode_linear_attn_gated_delta_inv_dk128(
        &self,
        encoder: impl DispatchEncoder,
        conv_out_buffer: &BufferRef,
        q_inv_buffer: &BufferRef,
        k_inv_buffer: &BufferRef,
        beta_buffer: &BufferRef,
        decay_buffer: &BufferRef,
        ssm_state_buffer: &BufferRef,
        _ssm_bf16: bool,
        y_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let repeat = spec
            .num_value_heads
            .checked_div(spec.num_key_heads)
            .ok_or_else(|| InferError::Metal("linear-attn inv repeat nul".to_string()))?;
        let dims = [
            checked_u32(spec.num_value_heads, "linear-attn inv value heads")?,
            checked_u32(spec.value_head_dim, "linear-attn inv value dim")?,
            checked_u32(spec.key_head_dim, "linear-attn inv key dim")?,
            checked_u32(repeat, "linear-attn inv repeat")?,
        ];
        let value_head_dim = checked_nsuint(spec.value_head_dim, "linear-attn inv value dim")?;
        let tg_rows = self
            .kernel_profile
            .linear_delta_tg_rows(false)
            .min(value_head_dim);
        encoder.choice(crate::chrome_trace::paths::Choice::Inverse);
        encoder.bind_pipeline(&self.linear_attn_gated_delta_inv_dk128_tg4_f32)?;
        if self.qwen_ops.scan && !spec.l2_qk_sigmoid_gate {
            ops::scan::qwen::Delta::Inverse.bind(
                encoder,
                spec,
                [
                    conv_out_buffer,
                    q_inv_buffer,
                    k_inv_buffer,
                    beta_buffer,
                    decay_buffer,
                ],
                ssm_state_buffer,
                false,
                y_buffer,
            )?;
        } else {
            encoder.set_buffer(0, Some(conv_out_buffer), 0);
            encoder.set_buffer(1, Some(q_inv_buffer), 0);
            encoder.set_buffer(2, Some(k_inv_buffer), 0);
            encoder.set_buffer(3, Some(beta_buffer), 0);
            encoder.set_buffer(4, Some(decay_buffer), 0);
            encoder.set_buffer(5, Some(ssm_state_buffer), 0);
            encoder.set_buffer(6, Some(y_buffer), 0);
        }
        set_u32_bytes(&encoder, 7, &dims, "linear_attn_inv_delta_dims")?;
        encoder.profile_dispatch();
        encoder.dispatch_threads(
            MTLSize::new(
                LINEAR_ATTN_TG_WIDTH,
                value_head_dim,
                checked_nsuint(spec.num_value_heads, "linear-attn inv value heads")?,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, tg_rows, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    pub(super) fn encode_linear_attn_rms_gate(
        &self,
        encoder: &ComputeCommandEncoderRef,
        y_buffer: &BufferRef,
        z_buffer: &BufferRef,
        norm_weight_buffer: &BufferRef,
        gated_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        self.encode_linear_attn_rms_gate_with_offset(
            encoder,
            y_buffer,
            z_buffer,
            0,
            norm_weight_buffer,
            gated_buffer,
            spec,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + offset + dimensions"
    )]
    pub(super) fn encode_linear_attn_rms_gate_with_offset(
        &self,
        encoder: impl DispatchEncoder,
        y_buffer: &BufferRef,
        z_buffer: &BufferRef,
        z_offset: u64,
        norm_weight_buffer: &BufferRef,
        gated_buffer: &BufferRef,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        self.encode_linear_attn_rms_gate_with_offsets(
            encoder,
            y_buffer,
            0,
            z_buffer,
            z_offset,
            norm_weight_buffer,
            gated_buffer,
            0,
            spec,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Metal encoding signature: buffers + offsets + dimensions"
    )]
    pub(super) fn encode_linear_attn_rms_gate_with_offsets(
        &self,
        encoder: impl DispatchEncoder,
        y_buffer: &BufferRef,
        y_offset: u64,
        z_buffer: &BufferRef,
        z_offset: u64,
        norm_weight_buffer: &BufferRef,
        gated_buffer: &BufferRef,
        gated_offset: u64,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        let dims = [
            checked_u32(spec.num_value_heads, "linear-attn value heads")?,
            checked_u32(spec.value_head_dim, "linear-attn value head dim")?,
        ];
        let use_dv128 = linear_rms_dv128_enabled() && spec.value_head_dim == 128;
        let pipeline = if spec.l2_qk_sigmoid_gate {
            if spec.value_head_dim != 128 {
                return Err(InferError::Metal(format!(
                    "linear-attn gate sigma: value_head_dim {} not supported (128 required)",
                    spec.value_head_dim
                )));
            }
            &self.linear_attn_rms_gate_sigmoid_dv128_f32
        } else if use_dv128 {
            &self.linear_attn_rms_gate_dv128_f32
        } else {
            &self.linear_attn_rms_gate_f32
        };
        encoder.bind_pipeline(pipeline)?;
        encoder.set_buffer(0, Some(y_buffer), y_offset);
        encoder.set_buffer(1, Some(z_buffer), z_offset);
        encoder.set_buffer(2, Some(norm_weight_buffer), 0);
        encoder.set_buffer(3, Some(gated_buffer), gated_offset);
        set_u32_bytes(&encoder, 4, &dims, "linear_attn_rms_dims")?;
        set_f32_bytes(&encoder, 5, &[spec.rms_eps], "linear_attn_rms_eps")?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(spec.num_value_heads, "linear-attn rms heads")?,
                1,
                1,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }

    /// Brick #8: BATCHED rms-gate (one `value_heads x batch` grid dispatch instead of
    /// a per-token loop). Contiguous `[batch, value_dim]` buffers. value_head_dim=128.
    pub(super) fn encode_linear_attn_rms_gate_batch(
        &self,
        encoder: impl DispatchEncoder,
        y_buffer: &BufferRef,
        z_buffer: &BufferRef,
        z_offset: u64,
        z_stride: usize,
        norm_weight_buffer: &BufferRef,
        gated_buffer: &BufferRef,
        batch: usize,
        spec: LinearAttentionStepSpec,
    ) -> Result<()> {
        self.encode_rms_gate_rows(
            encoder,
            [y_buffer, z_buffer, norm_weight_buffer, gated_buffer],
            (z_offset, z_stride),
            batch,
            spec,
            false,
        )
    }

    pub(super) fn encode_rms_gate_rows(
        &self,
        encoder: impl DispatchEncoder,
        [y_buffer, z_buffer, norm_weight_buffer, gated_buffer]: [&BufferRef; 4],
        (z_offset, z_stride): (u64, usize),
        batch: usize,
        spec: LinearAttentionStepSpec,
        bf16: bool,
    ) -> Result<()> {
        let dims = spec.rms_gate_batch_dims(batch, bf16)?;
        encoder.bind_pipeline(if bf16 {
            let name = "linear_attn_rms_gate_sigmoid_batch_dv128_bf16";
            encoder.observe(|| trace_dispatch_path(name, batch, spec.num_value_heads, 128));
            cached_pipeline(&self.dn_rms_gate_bf16, || {
                pipelines::pipeline(&self.library, &self.device, name)
            })?
        } else if spec.l2_qk_sigmoid_gate {
            &self.linear_attn_rms_gate_sigmoid_batch_dv128_f32
        } else {
            &self.linear_attn_rms_gate_batch_dv128_f32
        })?;
        encoder.set_buffer(0, Some(y_buffer), 0);
        encoder.set_buffer(1, Some(z_buffer), z_offset);
        encoder.set_buffer(2, Some(norm_weight_buffer), 0);
        encoder.set_buffer(3, Some(gated_buffer), 0);
        set_u32_bytes(&encoder, 4, &dims, "linear_attn_rms_batch_dims")?;
        set_f32_bytes(&encoder, 5, &[spec.rms_eps], "linear_attn_rms_eps")?;
        set_u32_bytes(
            &encoder,
            6,
            &[checked_u32(z_stride, "linear-attn rms z stride")?],
            "linear_attn_rms_z_stride",
        )?;
        encoder.profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(
                checked_nsuint(spec.num_value_heads, "linear-attn rms batch heads")?,
                checked_nsuint(batch, "linear-attn rms batch grid")?,
                1,
            ),
            MTLSize::new(LINEAR_ATTN_TG_WIDTH, 1, 1),
        );
        post_dispatch_barrier(&encoder);
        Ok(())
    }
}

fn checked_i32_bytes(value: usize, label: &'static str) -> Result<i32> {
    i32::try_from(value).map_err(|_| InferError::Dimension(format!("{label}={value} exceeds i32")))
}
