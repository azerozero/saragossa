//! One-row audio projections. The optional fusion adds a bias exactly once.
//! Nothing here owns a cache, a command buffer or a random draw.
use super::*;
use crate::metal_backend::{byte_len, checked_u32};
use metal::ComputeCommandEncoderRef;

type Weight = MetalLinearWeightBuffers;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Qkv {
    Concatenated,
    Merged,
    Separate,
}

fn select(parts: usize, merged: bool) -> Option<Qkv> {
    match (parts, merged) {
        (1, _) => Some(Qkv::Concatenated),
        (3, true) => Some(Qkv::Merged),
        (3, false) => Some(Qkv::Separate),
        _ => None,
    }
}

/// Checked storage views for one fused predictor layer. A declined plan
/// is safe to hand back to the general decoder before encoding the norm.
pub(crate) struct PredictorLayer<'a> {
    route: Qkv,
    parts: &'a [Weight],
    hidden: usize,
    width: usize,
}

impl<'a> PredictorLayer<'a> {
    pub(crate) fn plan(
        ex: &MetalExecutor,
        parts: &'a [Weight],
        [hidden, q, kv]: [usize; 3],
        [o, gate, up, down]: [&Weight; 4],
        merged: bool,
    ) -> Result<Option<Self>> {
        let Some(route) = select(parts.len(), merged) else {
            return Ok(None);
        };
        let width = q
            .checked_add(kv)
            .and_then(|v| v.checked_add(kv))
            .ok_or_else(|| InferError::Dimension("predictor QKV width overflow".into()))?;
        checked_u32(width, "predictor QKV width")?;
        let valid = |weight: &Weight, k, n| {
            MetalExecutor::is_aligned_u6_weight(weight, k)
                && ex.linear_weight_out_dim(weight) == n
                && ex.linear_weight_span_fits(weight)
        };
        let inter = ex.linear_weight_out_dim(gate);
        let qkv = match parts {
            [all] => valid(all, hidden, width),
            [a, b, c] => valid(a, hidden, q) && valid(b, hidden, kv) && valid(c, hidden, kv),
            _ => false,
        };
        if !qkv
            || !valid(o, q, hidden)
            || !valid(gate, hidden, inter)
            || !valid(up, hidden, inter)
            || !valid(down, inter, hidden)
        {
            return Ok(None);
        }
        Ok(Some(Self {
            route,
            parts,
            hidden,
            width,
        }))
    }

    pub(crate) fn encode_qkv(
        &self,
        ex: &MetalExecutor,
        enc: &ComputeCommandEncoderRef,
        input: &BufferRef,
        out: &BufferRef,
    ) -> Result<usize> {
        if input.length() < byte_len::<f32>(self.hidden)?
            || out.length() < byte_len::<f32>(self.width)?
        {
            return Err(InferError::Dimension("short predictor QKV buffer".into()));
        }
        let rejected = || InferError::Config("predictor QKV declined after admission".into());
        let rows = match (self.route, self.parts) {
            (Qkv::Concatenated, [all]) => {
                single(ex, enc, input, all, out, self.hidden)?;
                self.width
            }
            (Qkv::Merged, [q, k, v]) => ex
                .encode_qkv3_u6_buffers(enc, input, [q, k, v], out, self.hidden)?
                .ok_or_else(rejected)?,
            (Qkv::Separate, parts) => {
                let mut start = 0;
                for part in parts {
                    if !ex.encode_qmv_u6_at(
                        enc,
                        input,
                        part,
                        out,
                        byte_len::<f32>(start)?,
                        self.hidden,
                    )? {
                        return Err(rejected());
                    }
                    // NOTE: The three widths and their sum were checked before the norm.
                    start += ex.linear_weight_out_dim(part);
                }
                start
            }
            _ => return Err(rejected()),
        };
        #[cfg(test)]
        crate::metal_backend::ops::shadow::visit_rows(
            match self.route {
                Qkv::Concatenated => "shared_concat",
                Qkv::Merged => "shared_merged",
                Qkv::Separate => "shared_separate",
            },
            1,
        );
        Ok(rows)
    }
}

pub(crate) fn single(
    ex: &MetalExecutor,
    enc: &ComputeCommandEncoderRef,
    input: &BufferRef,
    weight: &Weight,
    out: &BufferRef,
    k: usize,
) -> Result<()> {
    ProjectionRows::new(1, 1, None, false)?.encode_resident(ex, enc, input, weight, out, k, false)
}

pub(crate) struct PredictorInput<'a> {
    pub(crate) weight: &'a Weight,
    pub(crate) bias: Option<&'a BufferRef>,
    pub(crate) dims: [usize; 2],
    pub(crate) merged: bool,
}

impl PredictorInput<'_> {
    /// Returns whether the bias was folded into the product.
    pub(crate) fn encode(
        &self,
        ex: &MetalExecutor,
        enc: &ComputeCommandEncoderRef,
        input: &BufferRef,
        out: &BufferRef,
    ) -> Result<bool> {
        let [k, n] = self.dims;
        let bytes = byte_len::<f32>(n)?;
        if ex.linear_weight_out_dim(self.weight) != n
            || self.bias.is_some_and(|b| b.length() < bytes)
        {
            return Err(InferError::Dimension(
                "invalid predictor projection or bias".into(),
            ));
        }
        ex.validate_linear_fallback_buffers(input, 1, k, self.weight, out)?;
        #[cfg(test)]
        crate::metal_backend::ops::shadow::visit_rows("shared_input", 1);
        if let Some(bias) = self.bias.filter(|_| self.merged) {
            if ex.encode_qmv_u6_residual_buffers(enc, input, self.weight, bias, out, k, n)? {
                return Ok(true);
            }
        }
        // NOTE: A failed fusion writes nothing. Keep the original resident
        // selector and apply the optional bias after this product only.
        single(ex, enc, input, self.weight, out, k)?;
        if let Some(bias) = self.bias {
            ex.encode_add_row_bias(enc, out, 0, bias, 1, n)?;
        }
        Ok(false)
    }
}

#[test]
fn predictor_routes_without_device() {
    for merged in [false, true] {
        assert_eq!(select(1, merged), Some(Qkv::Concatenated));
        for n in [0, 2, 4] {
            assert_eq!(select(n, merged), None);
        }
    }
    assert_eq!(select(3, false), Some(Qkv::Separate));
    assert_eq!(select(3, true), Some(Qkv::Merged));
}

#[test]
#[ignore = "Metal GPU, synthetic predictor input with and without bias"]
fn tts_input_bias_synthetic() -> Result<()> {
    use crate::metal_backend::{
        commit_and_wait, read_f32_buffer, tests::audio_u6, EncoderEndGuard,
    };
    let ex = MetalExecutor::new()?;
    let weight = audio_u6(&ex, 256, 64)?;
    let wrong_split = [
        audio_u6(&ex, 256, 64)?,
        audio_u6(&ex, 512, 128)?,
        audio_u6(&ex, 256, 192)?,
    ];
    let square = audio_u6(&ex, 512, 256)?;
    // The total width is right but K would start in Q. Reject before encoding.
    assert!(
        PredictorLayer::plan(&ex, &wrong_split, [512, 512, 256], [&square; 4], true)?.is_none()
    );
    let data = (0..512)
        .map(|i| (i % 31) as f32 / 64. - 0.25)
        .collect::<Vec<_>>();
    let x = ex.buffer_from_slice(&data, "input")?;
    let bias = (0..256)
        .map(|i| (i % 7 + 1) as f32 / 8.)
        .collect::<Vec<_>>();
    let b = ex.buffer_from_slice(&bias, "bias")?;
    let short = ex.buffer_from_slice(&bias[..255], "short")?;
    let run = |plan: Option<PredictorInput<'_>>| -> Result<Vec<f32>> {
        let out = ex.buffer_from_slice(&[-7.0_f32; 256], "output")?;
        let cb = ex.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(enc);
        if let Some(plan) = plan {
            let result = plan.encode(&ex, enc, &x, &out);
            if plan.bias.is_some_and(|buf| buf.length() < 1024) {
                assert!(result.is_err());
            } else {
                assert_eq!(result?, plan.merged && plan.bias.is_some());
            }
        } else {
            // The unfused resident product followed by a host f32 add is
            // independent of the planner and the GPU row-bias kernel.
            ex.encode_matmul_weight_buffers(enc, &x, 1, 512, &weight, &out, false)?;
        }
        guard.end();
        commit_and_wait(cb)?;
        read_f32_buffer(&out, 256)
    };
    let reference = run(None)?;
    for merged in [true, false] {
        let input = |bias| PredictorInput {
            weight: &weight,
            bias,
            merged,
            dims: [512, 256],
        };
        assert_eq!(run(Some(input(Some(&short))))?, [-7.; 256]);
        for add in [false, true] {
            let got = run(Some(input(add.then_some(&b))))?;
            for i in 0..256 {
                let expected = if add {
                    reference[i] + bias[i]
                } else {
                    reference[i]
                };
                assert!(expected.is_finite());
                assert_eq!(
                    got[i].to_bits(),
                    expected.to_bits(),
                    "row {i}, merged={merged} bias={add}"
                );
            }
        }
    }
    Ok(())
}

/// One matrix supplies all three views. K and V are deliberately distinct,
/// so swapping equal-width parts cannot pass the comparison.
#[test]
#[ignore = "Metal GPU, synthetic predictor split and concatenated QKV"]
fn tts_qkv_views_synthetic() -> Result<()> {
    use crate::metal_backend::{
        commit_and_wait, read_f32_buffer, tests::audio_u6, EncoderEndGuard,
    };
    let ex = MetalExecutor::new()?;
    let all = audio_u6(&ex, 1024, 128)?;
    let square = audio_u6(&ex, 512, 64)?;
    let view = |start: u64, rows| -> Result<Weight> {
        let mut part = all.clone();
        let Weight::AffineQuantized {
            packed_offset,
            scales_offset,
            biases_offset,
            packed_cols,
            groups,
            out_dim,
            ..
        } = &mut part
        else {
            return Err(InferError::Config("missing u6 view".into()));
        };
        // NOTE: offsets are bytes, packed words are u32 and affine parameters bf16.
        *packed_offset += start * *packed_cols as u64 * 4;
        *scales_offset += start * *groups as u64 * 2;
        *biases_offset += start * *groups as u64 * 2;
        *out_dim = rows;
        Ok(part)
    };
    let parts = [view(0, 512)?, view(512, 256)?, view(768, 256)?];
    let row = (0..512)
        .map(|i| (i % 37) as f32 / 32. - 0.5)
        .collect::<Vec<_>>();
    let x = ex.buffer_from_slice(&row, "qkv input")?;
    let run = |parts: &[Weight], merged, cells| -> Result<Vec<u32>> {
        let out = ex.buffer_from_slice(&vec![-7.0_f32; cells], "qkv output")?;
        let cb = ex.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(enc);
        if parts.is_empty() {
            ex.encode_matmul_weight_buffers(enc, &x, 1, 512, &all, &out, false)?;
        } else {
            let plan = PredictorLayer::plan(&ex, parts, [512, 512, 256], [&square; 4], merged)?
                .ok_or_else(|| InferError::Metal("declined valid QKV views".into()))?;
            let result = plan.encode_qkv(&ex, enc, &x, &out);
            if cells < 1024 {
                assert!(result.is_err());
            } else {
                assert_eq!(result?, 1024);
            }
        }
        guard.end();
        commit_and_wait(cb)?;
        let values = read_f32_buffer(&out, cells)?;
        assert!(values.iter().all(|v| v.is_finite()));
        Ok(values.into_iter().map(f32::to_bits).collect())
    };
    let reference = run(&[], false, 1025)?;
    assert_ne!(reference[512..768], reference[768..1024]);
    assert_eq!(reference[1024], (-7.0_f32).to_bits());
    for parts in [std::slice::from_ref(&all), parts.as_slice()] {
        for merged in [false, true] {
            assert_eq!(run(parts, merged, 1025)?, reference);
            assert_eq!(run(parts, merged, 1023)?, vec![(-7.0_f32).to_bits(); 1023]);
        }
    }
    Ok(())
}
