//! Qwen's RMS/SiLU recurrence. Convolution, journal slots and replay
//! remain with the caller. No Flash-Next prework or pipelining is implied.
use crate::metal_backend::*;

#[derive(Clone, Copy)]
pub(in crate::metal_backend) enum Delta {
    Sequence(usize),
    Row(usize),
    Inverse,
}

impl Delta {
    fn layout(self, spec: LinearAttentionStepSpec) -> Result<(usize, usize, [usize; 5])> {
        if spec.l2_qk_sigmoid_gate {
            return Err(InferError::Shape("unexpected L2 scan".into()));
        }
        let (keys, _, conv) = spec.dimensions()?;
        let qk = if matches!(self, Self::Inverse) {
            spec.num_key_heads
        } else {
            keys
        };
        let heads = spec.num_value_heads;
        let (start, count) = match self {
            Self::Sequence(rows) => (0, rows),
            Self::Row(row) => (row, 1),
            Self::Inverse => (0, 1),
        };
        let end = start
            .checked_add(count)
            .filter(|&n| n > 0 && u32::try_from(n).is_ok())
            .ok_or_else(|| InferError::Dimension("invalid DeltaNet rows".into()))?;
        Ok((start, end, [conv, qk, qk, heads, heads]))
    }

    pub(in crate::metal_backend) fn offsets(
        self,
        spec: LinearAttentionStepSpec,
        inputs: [&BufferRef; 5],
        state: &BufferRef,
        out: &BufferRef,
    ) -> Result<([u64; 5], u64, usize)> {
        let (start, end, widths) = self.layout(spec)?;
        let dims = [spec.num_value_heads, spec.value_head_dim, spec.key_head_dim];
        let value = checked_len(dims[0], dims[1], "DeltaNet value")?;
        let mut offsets = [0; 5];
        for (i, (buffer, width)) in inputs.into_iter().zip(widths).enumerate() {
            if buffer.length() < byte_len::<f32>(checked_len(end, width, "DeltaNet input")?)?
                || std::ptr::eq(buffer, out)
                || std::ptr::eq(buffer, state)
            {
                return Err(InferError::Dimension("invalid DeltaNet input".into()));
            }
            offsets[i] = byte_len::<f32>(checked_len(start, width, "DeltaNet offset")?)?;
        }
        let y = byte_len::<f32>(checked_len(start, value, "DeltaNet y offset")?)?;
        Ok((offsets, y, end))
    }

    pub(in crate::metal_backend) fn bind(
        self,
        enc: impl DispatchEncoder,
        spec: LinearAttentionStepSpec,
        inputs: [&BufferRef; 5],
        state: &BufferRef,
        bf16: bool,
        out: &BufferRef,
    ) -> Result<()> {
        let (offsets, y, end) = self.offsets(spec, inputs, state, out)?;
        let dims = [spec.num_value_heads, spec.value_head_dim, spec.key_head_dim];
        if bf16 {
            let value = checked_len(dims[0], dims[1], "DeltaNet value")?;
            if state.length()
                < byte_len::<u16>(checked_len(value, dims[2], "DeltaNet bf16 state")?)?
                || out.length() < byte_len::<f32>(checked_len(value, end, "DeltaNet output")?)?
                || std::ptr::eq(state, out)
            {
                return Err(InferError::Dimension("invalid bf16 scan storage".into()));
            }
        } else {
            StatefulScan::new(end, dims, state, out)?;
        }
        for (i, (input, offset)) in inputs.into_iter().zip(offsets).enumerate() {
            enc.set_buffer(i as u64, Some(input), offset);
        }
        enc.set_buffer(5, Some(state), 0);
        enc.set_buffer(6, Some(out), y);
        #[cfg(test)]
        ops::shadow::visit_rows(
            "qwen_scan",
            if matches!(self, Self::Sequence(_)) {
                end
            } else {
                1
            },
        );
        Ok(())
    }
}

/// Serial prefill, captured chains and verification trees have the same
/// seven leading arguments. The model still owns capture and parent slots.
pub(in crate::metal_backend) fn bind_sequence(
    enabled: bool,
    enc: impl DispatchEncoder,
    spec: LinearAttentionStepSpec,
    steps: usize,
    bf16: bool,
    buffers: [&BufferRef; 7],
) -> Result<()> {
    if enabled && !spec.l2_qk_sigmoid_gate {
        let [conv, q, k, beta, decay, state, y] = buffers;
        Delta::Sequence(steps).bind(enc, spec, [conv, q, k, beta, decay], state, bf16, y)
    } else {
        for (i, buf) in buffers.into_iter().enumerate() {
            enc.set_buffer(i as u64, Some(buf), 0);
        }
        Ok(())
    }
}

fn journal_spans(heads: usize, values: usize) -> Result<(u64, u64)> {
    let width = values
        .checked_add(128 + 1)
        .ok_or_else(|| InferError::Dimension("DeltaNet journal width overflow".into()))?;
    let per_row = checked_len(heads, width, "DeltaNet journal row")?;
    let words = checked_len(
        per_row,
        linear_attention::LINEAR_ATTN_JOURNAL_ROWS,
        "DeltaNet journal",
    )?;
    let state = checked_len(
        checked_len(heads, values, "DeltaNet values")?,
        128,
        "DeltaNet state",
    )?;
    if state == 0 || u32::try_from(words.max(state)).is_err() {
        return Err(InferError::Dimension(
            "invalid DeltaNet journal geometry".into(),
        ));
    }
    Ok((byte_len::<f32>(state)?, byte_len::<f32>(words)?))
}

/// The state may be updated in place for a tree. The journal must be
/// independent of both state views and uses a fixed stride even for a
/// one-row replay.
pub(in crate::metal_backend) fn check_journal(
    heads: usize,
    values: usize,
    initial: &BufferRef,
    journal: &BufferRef,
    state: &BufferRef,
) -> Result<()> {
    let (state_bytes, journal_bytes) = journal_spans(heads, values)?;
    if initial.length() < state_bytes
        || state.length() < state_bytes
        || journal.length() < journal_bytes
        || std::ptr::eq(initial, journal)
        || std::ptr::eq(state, journal)
    {
        return Err(InferError::Dimension(
            "invalid DeltaNet journal buffers".into(),
        ));
    }
    Ok(())
}

#[test]
fn qwen_scan_views_keep_rms_and_inverse_separate() -> Result<()> {
    let mut spec = LinearAttentionStepSpec {
        num_key_heads: 16,
        num_value_heads: 32,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1e-6,
        l2_qk_sigmoid_gate: false,
    };
    for rows in [
        1, 2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049,
    ] {
        assert_eq!(
            Delta::Sequence(rows).layout(spec)?,
            (0, rows, [8192, 2048, 2048, 32, 32])
        );
        assert_eq!(Delta::Row(rows - 1).layout(spec)?.1, rows);
    }
    assert_eq!(
        journal_spans(4, 128)?,
        (4 * 128 * 128 * 4, 4 * 257 * 16 * 4)
    );
    assert!(journal_spans(usize::MAX, 128).is_err());
    assert!(journal_spans(4, usize::MAX).is_err());
    assert_eq!(Delta::Inverse.layout(spec)?.2, [8192, 16, 16, 32, 32]);
    assert!(Delta::Sequence(0).layout(spec).is_err());
    assert!(Delta::Row(usize::MAX).layout(spec).is_err());
    spec.l2_qk_sigmoid_gate = true;
    assert!(Delta::Row(0).layout(spec).is_err());
    Ok(())
}
