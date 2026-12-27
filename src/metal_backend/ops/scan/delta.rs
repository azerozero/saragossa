//! Flash-Next's f32 DeltaNet sequence. The row driver owns convolution,
//! rollback, journals, and the final norm. Only a pipeline decline before
//! dispatch may fall back to the original sequence kernel.

use crate::metal_backend::byte_helpers::{byte_len, checked_len};
use crate::metal_backend::observer::DispatchEncoder;
use crate::metal_backend::{LinearAttentionStepSpec, MetalExecutor, StatefulScan};
use crate::{InferError, Result};
use metal::BufferRef;

pub(in crate::metal_backend) struct DeltaScan<'a> {
    scan: StatefulScan<'a>,
    spec: LinearAttentionStepSpec,
    inputs: [&'a BufferRef; 5],
    pipelined: bool,
}

pub(in crate::metal_backend) fn use_sequence(enabled: bool, fused: bool, rollback: bool) -> bool {
    enabled && fused && !rollback
}

fn input_widths(spec: LinearAttentionStepSpec, rows: usize) -> Result<[usize; 5]> {
    if rows < 2
        || !spec.l2_qk_sigmoid_gate
        || (spec.conv_kernel_dim, spec.key_head_dim, spec.value_head_dim) != (4, 128, 128)
    {
        return Err(InferError::Shape(
            "unsupported DeltaNet prefill geometry".into(),
        ));
    }
    let (keys, _, conv) = spec.dimensions()?;
    Ok([conv, keys, keys, spec.num_value_heads, spec.num_value_heads])
}

impl<'a> DeltaScan<'a> {
    pub(in crate::metal_backend) fn new(
        rows: usize,
        spec: LinearAttentionStepSpec,
        inputs: [&'a BufferRef; 5],
        state: &'a BufferRef,
        output: &'a BufferRef,
        pipelined: bool,
    ) -> Result<Self> {
        for (input, width) in inputs.into_iter().zip(input_widths(spec, rows)?) {
            let len = checked_len(rows, width, "DeltaNet scan input")?;
            if input.length() < byte_len::<f32>(len)?
                || std::ptr::eq(input, state)
                || std::ptr::eq(input, output)
            {
                return Err(InferError::Shape("invalid DeltaNet scan input".into()));
            }
        }
        let scan = StatefulScan::new(
            rows,
            [spec.num_value_heads, spec.value_head_dim, spec.key_head_dim],
            state,
            output,
        )?;
        Ok(Self {
            scan,
            spec,
            inputs,
            pipelined,
        })
    }

    pub(in crate::metal_backend) fn encode(
        self,
        executor: &MetalExecutor,
        encoder: impl DispatchEncoder,
    ) -> Result<()> {
        let (state, output) = self.scan.buffers();
        let rows = self.scan.steps as usize;
        if self.pipelined
            && executor.try_encode_dn_pipelined(
                encoder,
                self.inputs,
                state,
                output,
                rows,
                self.spec,
            )?
        {
            #[cfg(test)]
            super::super::shadow::visit_rows("delta_pipelined", rows);
            return Ok(());
        }
        let [conv, q, k, beta, decay] = self.inputs;
        executor.encode_linear_attn_gated_delta_seq_captures_dk128(
            encoder,
            conv,
            q,
            k,
            beta,
            decay,
            state,
            output,
            rows,
            &[],
            false,
            self.spec,
        )?;
        #[cfg(test)]
        super::super::shadow::visit_rows("delta_sequence", rows);
        Ok(())
    }
}

#[test]
fn delta_scan_policy_checks_geometry_and_capture_scope() -> Result<()> {
    for enabled in [false, true] {
        assert_eq!(use_sequence(enabled, true, false), enabled);
        assert!(!use_sequence(enabled, true, true));
        assert!(!use_sequence(enabled, false, false));
    }
    let spec = LinearAttentionStepSpec {
        num_key_heads: 16,
        num_value_heads: 32,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1e-6,
        l2_qk_sigmoid_gate: true,
    };
    for rows in [
        2, 8, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049,
    ] {
        assert_eq!(input_widths(spec, rows)?, [8192, 2048, 2048, 32, 32]);
    }
    for bad in [
        LinearAttentionStepSpec {
            l2_qk_sigmoid_gate: false,
            ..spec
        },
        LinearAttentionStepSpec {
            num_key_heads: 3,
            ..spec
        },
        LinearAttentionStepSpec {
            key_head_dim: 64,
            ..spec
        },
        LinearAttentionStepSpec {
            num_key_heads: 0,
            ..spec
        },
        LinearAttentionStepSpec {
            num_value_heads: usize::MAX,
            ..spec
        },
    ] {
        assert!(input_widths(bad, 2).is_err());
    }
    assert!(input_widths(spec, 1).is_err());
    Ok(())
}
