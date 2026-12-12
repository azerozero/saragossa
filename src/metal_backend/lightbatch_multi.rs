//! Dense multi-stream encoding (light-batch with N streams): linear-attn projections
//! batched over N rows (weights read once for the N streams), conv/SSM core
//! PER STREAM on the state of each stream.
//!
//! Each row goes through the same core as the solo path
//! ([`MetalExecutor::encode_linear_attn_row_core`]); only the projections
//! change kernel (rows=N instead of the single-row qmv), hence an f32 drift
//! of the order of 1e-6 measured by the multi-stream oracle.

use super::linear_attention::{LinearAttnCoreWeights, LinearAttnRowSources};
use super::*;

/// Row view of a projection output: row `row` starts at
/// element `row * stride + base`.
struct RowView<'a> {
    buffer: &'a BufferRef,
    stride: usize,
    base: usize,
}

impl<'a> RowView<'a> {
    fn at(&self, row: usize) -> Result<(&'a BufferRef, u64)> {
        let element = row
            .checked_mul(self.stride)
            .and_then(|value| value.checked_add(self.base))
            .ok_or_else(|| InferError::Dimension("multi linear-attn row overflows".to_string()))?;
        Ok((
            self.buffer,
            byte_offset_f32(element, "multi linear-attn row")?,
        ))
    }
}

impl MetalExecutor {
    /// Projects `[rows, in_dim]` by `weight` into a labeled scratch buffer and
    /// checks the output width.
    #[expect(
        clippy::too_many_arguments,
        reason = "row projection: input + dims + weights + scratch label"
    )]
    fn project_multi_rows(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        rows: usize,
        in_dim: usize,
        weight: &MetalLinearWeightBuffers,
        out_dim: usize,
        label: &'static str,
    ) -> Result<Buffer> {
        let output = self.private_f32_buffer(checked_len(rows, out_dim, label)?, label)?;
        let projected = self
            .encode_matmul_weight_buffers(encoder, input, rows, in_dim, weight, &output, false)?;
        if projected != out_dim {
            return Err(InferError::Dimension(format!(
                "{label} outputs {projected}, expected {out_dim}"
            )));
        }
        Ok(output)
    }

    /// Encodes ONE dense linear-attn layer for `states.len()` streams: input
    /// norm mirroring the solo path, batched input projections, conv/SSM core
    /// per stream (scratch namespaced by `slots`), batched out_proj.
    /// `input_buffer`/`output_buffer` = `[N, in_dim]`.
    ///
    /// # Errors
    ///
    /// Returns an error if fewer than two streams are provided, if a dimension
    /// is inconsistent or if a Metal encoding fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "multi-stream data flow: N states + weights + dims + ping-pong"
    )]
    pub(crate) fn encode_linear_attn_resident_multi_buffers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_buffer: &BufferRef,
        input_norm: (&BufferRef, f32),
        output_buffer: &BufferRef,
        weights: &MetalLinearAttnResidentDenseWeights,
        states: &[&LinearAttentionMetalState],
        slots: &[u64],
        spec: LinearAttentionStepSpec,
        dims: LinearAttnResidentDims,
    ) -> Result<()> {
        let rows = states.len();
        if rows < 2 || slots.len() != rows {
            return Err(InferError::Dimension(format!(
                "multi linear-attn: {rows} states for {} slots (at least 2)",
                slots.len()
            )));
        }
        let LinearAttnResidentDims {
            in_dim,
            conv_dim,
            value_dim,
            ..
        } = dims;
        let heads = spec.num_value_heads;
        let (norm_weight, eps) = input_norm;
        let normed = self.private_f32_buffer(
            checked_len(rows, in_dim, "multi linear-attn normed")?,
            "lightbatch_multi_la_normed",
        )?;
        let gated = self.private_f32_buffer(
            checked_len(rows, value_dim, "multi linear-attn gated")?,
            "lightbatch_multi_la_gated",
        )?;
        // The projection buffers live until the end of the encoding of the
        // rows; the views only reference them.
        let mut projections: Vec<Buffer> = Vec::with_capacity(2);
        // Same routing as the solo `encode_linear_attn_resident_dense_buffers`:
        // full concat, then z+beta+gate, then pairs.
        let full = weights
            .full
            .as_ref()
            .filter(|_| linear_full_concat_enabled());
        let z_beta_gate = match (&weights.qkv_z, weights.z_beta_gate.as_ref()) {
            (MetalLinearAttnResidentPairWeights::Split { first, .. }, Some(z_beta_gate))
                if linear_z_beta_gate_enabled() =>
            {
                Some((first, z_beta_gate))
            }
            _ => None,
        };
        if let Some(full) = full {
            // The solo path fuses the rms prologue into in_proj when the weight
            // allows it: the rows norm then reuses the same reduction.
            self.encode_rms_norm_rows_matching_solo(
                encoder,
                input_buffer,
                norm_weight,
                &normed,
                rows,
                in_dim,
                eps,
                &full.in_proj,
                false,
            )?;
        } else {
            self.encode_rms_norm_rows(
                encoder,
                input_buffer,
                norm_weight,
                &normed,
                rows,
                in_dim,
                eps,
            )?;
        }
        let out_proj = full.map_or(&weights.out_proj, |full| &full.out_proj);
        let core_weights = full.map_or(LinearAttnCoreWeights::from_dense(weights), |full| {
            LinearAttnCoreWeights::from_full(full)
        });
        let qkv_z_len = conv_dim
            .checked_add(value_dim)
            .ok_or_else(|| InferError::Dimension("multi qkv+z overflows".to_string()))?;
        let z_beta_gate_len = value_dim
            .checked_add(2 * heads)
            .ok_or_else(|| InferError::Dimension("multi z+beta+gate overflows".to_string()))?;
        // (projection index, stride, base) of qkv, z, beta, gate.
        let layout: [(usize, usize, usize); 4] = if let Some(full) = full {
            let in_proj_len = qkv_z_len
                .checked_add(2 * heads)
                .ok_or_else(|| InferError::Dimension("multi in_proj overflows".to_string()))?;
            projections.push(self.project_multi_rows(
                encoder,
                &normed,
                rows,
                in_dim,
                &full.in_proj,
                in_proj_len,
                "lightbatch_multi_la_in_proj",
            )?);
            [
                (0, in_proj_len, 0),
                (0, in_proj_len, conv_dim),
                (0, in_proj_len, qkv_z_len),
                (0, in_proj_len, qkv_z_len + heads),
            ]
        } else if let Some((qkv_weight, z_beta_gate_weight)) = z_beta_gate {
            projections.push(self.project_multi_rows(
                encoder,
                &normed,
                rows,
                in_dim,
                qkv_weight,
                conv_dim,
                "lightbatch_multi_la_qkv",
            )?);
            projections.push(self.project_multi_rows(
                encoder,
                &normed,
                rows,
                in_dim,
                z_beta_gate_weight,
                z_beta_gate_len,
                "lightbatch_multi_la_z_beta_gate",
            )?);
            [
                (0, conv_dim, 0),
                (1, z_beta_gate_len, 0),
                (1, z_beta_gate_len, value_dim),
                (1, z_beta_gate_len, value_dim + heads),
            ]
        } else {
            let [qkv, z] = match &weights.qkv_z {
                MetalLinearAttnResidentPairWeights::Concat(weight) => {
                    projections.push(self.project_multi_rows(
                        encoder,
                        &normed,
                        rows,
                        in_dim,
                        weight,
                        qkv_z_len,
                        "lightbatch_multi_la_qkv_z",
                    )?);
                    let index = projections.len() - 1;
                    [(index, qkv_z_len, 0), (index, qkv_z_len, conv_dim)]
                }
                MetalLinearAttnResidentPairWeights::Split { first, second } => {
                    projections.push(self.project_multi_rows(
                        encoder,
                        &normed,
                        rows,
                        in_dim,
                        first,
                        conv_dim,
                        "lightbatch_multi_la_qkv",
                    )?);
                    projections.push(self.project_multi_rows(
                        encoder,
                        &normed,
                        rows,
                        in_dim,
                        second,
                        value_dim,
                        "lightbatch_multi_la_z",
                    )?);
                    let index = projections.len() - 2;
                    [(index, conv_dim, 0), (index + 1, value_dim, 0)]
                }
            };
            let [beta, gate] = match &weights.beta_gate {
                MetalLinearAttnResidentPairWeights::Concat(weight) => {
                    projections.push(self.project_multi_rows(
                        encoder,
                        &normed,
                        rows,
                        in_dim,
                        weight,
                        2 * heads,
                        "lightbatch_multi_la_beta_gate",
                    )?);
                    let index = projections.len() - 1;
                    [(index, 2 * heads, 0), (index, 2 * heads, heads)]
                }
                MetalLinearAttnResidentPairWeights::Split { first, second } => {
                    projections.push(self.project_multi_rows(
                        encoder,
                        &normed,
                        rows,
                        in_dim,
                        first,
                        heads,
                        "lightbatch_multi_la_beta",
                    )?);
                    projections.push(self.project_multi_rows(
                        encoder,
                        &normed,
                        rows,
                        in_dim,
                        second,
                        heads,
                        "lightbatch_multi_la_gate",
                    )?);
                    let index = projections.len() - 2;
                    [(index, heads, 0), (index + 1, heads, 0)]
                }
            };
            [qkv, z, beta, gate]
        };
        let view = |(index, stride, base): (usize, usize, usize)| -> Result<RowView<'_>> {
            let buffer = projections.get(index).ok_or_else(|| {
                InferError::Dimension("multi linear-attn projection absente".to_string())
            })?;
            Ok(RowView {
                buffer,
                stride,
                base,
            })
        };
        let [qkv, z, beta, gate] = [
            view(layout[0])?,
            view(layout[1])?,
            view(layout[2])?,
            view(layout[3])?,
        ];
        let gated_rows = RowView {
            buffer: &gated,
            stride: value_dim,
            base: 0,
        };
        for (row, (state, slot)) in states.iter().zip(slots).enumerate() {
            // Same labels as the solo path: the stream namespace makes the core
            // scratch buffers disjoint across streams of one command buffer.
            let _namespace = install_scratch_namespace(*slot);
            self.encode_linear_attn_row_core(
                encoder,
                LinearAttnRowSources {
                    qkv: qkv.at(row)?,
                    z: z.at(row)?,
                    beta: beta.at(row)?,
                    gate: gate.at(row)?,
                },
                core_weights,
                state,
                spec,
                dims,
                gated_rows.at(row)?,
                full.is_some(),
            )?;
        }
        let out_dim = self.encode_matmul_weight_buffers(
            encoder,
            &gated,
            rows,
            value_dim,
            out_proj,
            output_buffer,
            false,
        )?;
        if out_dim != in_dim {
            return Err(InferError::Dimension(format!(
                "multi out_proj outputs {out_dim}, expected {in_dim}"
            )));
        }
        Ok(())
    }
}
