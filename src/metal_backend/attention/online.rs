//! Online GQA over a resident bf16 KV ring. The optional differential
//! output is a separate dispatch so exact attention can use it too.

use super::*;

mod tiled;
pub(crate) use tiled::TiledAttention;

const MAX_SPLITS: usize = 64;

#[derive(Clone, Copy, Debug)]
pub(crate) struct OnlineAttentionSpec {
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ring: usize,
    /// Previous positions in addition to the current token. None is full causal.
    pub(crate) lookback: Option<usize>,
    pub(crate) scale: f32,
    pub(crate) softcap: Option<f32>,
}

impl OnlineAttentionSpec {
    pub(crate) fn supports(d: usize, group: usize) -> bool {
        (1..=256).contains(&d)
            && d.is_multiple_of(4)
            && (1..=32).contains(&group)
            && group * d <= 4096
    }

    fn validate(self) -> Result<()> {
        if self.kv_heads == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || !Self::supports(self.head_dim, self.heads / self.kv_heads)
            || self.ring == 0
            || !self.scale.is_finite()
            || self.softcap.is_some_and(|s| !s.is_finite() || s <= 0.0)
        {
            return Err(InferError::Config(format!(
                "unsupported online attention: {self:?}"
            )));
        }
        checked_u32(self.heads, "online attention heads")?;
        checked_u32(self.ring, "online attention ring")?;
        checked_u32(self.lookback.unwrap_or(0), "online attention lookback")?;
        Ok(())
    }

    fn checked_past(self, pos: usize, rows: usize) -> Result<usize> {
        // The entire chunk is appended before any query is evaluated.
        // Even the first query must retain its oldest visible position.
        let past = pos.min(self.lookback.unwrap_or(pos));
        if rows == 0
            || rows > self.ring.saturating_sub(past)
            || pos.saturating_add(rows) > u32::MAX as usize
        {
            return Err(InferError::Shape(format!(
                "online attention: {past} past + {rows} rows at {pos} for ring {}",
                self.ring
            )));
        }
        Ok(past)
    }

    fn check_buffers(
        self,
        rows: usize,
        q: &BufferRef,
        [keys, values]: [&BufferRef; 2],
        context: &BufferRef,
    ) -> Result<()> {
        let q_width = self.heads * self.head_dim;
        let kv_width = self.kv_heads * self.head_dim;
        require_rows::<f32>(q, rows, q_width, "online Q")?;
        require_rows::<f32>(context, rows, q_width, "online context")?;
        require_rows::<u16>(keys, self.ring, kv_width, "online K")?;
        require_rows::<u16>(values, self.ring, kv_width, "online V")
    }

    fn splits(self, pos: usize, rows: usize) -> Result<usize> {
        let past = self.checked_past(pos, rows)?;
        // Prefill already supplies parallel query rows. Only decode uses scratch.
        Ok(if rows == 1 {
            (past + 1).div_ceil(64).min(MAX_SPLITS)
        } else {
            1
        })
    }
}

fn require_rows<T>(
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

/// One instance per serial encoder stream, shared across layers. Split-K
/// scratch is bounded by the head geometry, independent of context length.
pub(crate) struct OnlineAttention {
    spec: OnlineAttentionSpec,
    online: ComputePipelineState,
    merge: ComputePipelineState,
    partial: Buffer,
}

impl OnlineAttention {
    pub(crate) fn new(executor: &MetalExecutor, spec: OnlineAttentionSpec) -> Result<Self> {
        spec.validate()?;
        let device = executor.device();
        let lib = pipelines::compile_library(
            device,
            include_str!("online.metal"),
            false,
            "online attention",
        )?;
        let online = pipelines::pipeline(&lib, device, "attention_online_bf16")?;
        let merge = pipelines::pipeline(&lib, device, "attention_online_merge")?;
        if online.thread_execution_width() != 32 || merge.thread_execution_width() != 32 {
            return Err(InferError::Metal(
                "online attention requires 32-lane SIMD groups".into(),
            ));
        }
        check_threadgroup_size(
            &online,
            (32 * (spec.heads / spec.kv_heads)) as u64,
            "online attention",
        )?;
        check_threadgroup_size(
            &merge,
            spec.head_dim.next_multiple_of(32) as u64,
            "online merge",
        )?;
        // Each split stores max, sum, two padding floats, then D accumulators.
        let cells = spec.heads * MAX_SPLITS * (spec.head_dim + 4);
        let partial = checked_buffer(
            device,
            byte_len::<f32>(cells)?,
            MTLResourceOptions::StorageModePrivate,
        )?;
        Ok(Self {
            spec,
            online,
            merge,
            partial,
        })
    }

    /// Q and context are f32 [rows, heads, D], K/V bf16 [ring, kv_heads, D].
    /// The caller has already written positions pos..pos+rows modulo ring.
    pub(crate) fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        pos: usize,
        rows: usize,
        q: &BufferRef,
        [keys, values]: [&BufferRef; 2],
        context: &BufferRef,
    ) -> Result<()> {
        let spec = self.spec;
        let splits = spec.splits(pos, rows)?;
        spec.check_buffers(rows, q, [keys, values], context)?;

        let dims = [
            spec.heads as u32,
            spec.kv_heads as u32,
            spec.head_dim as u32,
            splits as u32,
        ];
        let ring = [
            pos as u32,
            spec.lookback.map_or(u32::MAX, |w| w as u32),
            spec.ring as u32,
            0,
        ];
        let group = spec.heads / spec.kv_heads;
        encoder.set_compute_pipeline_state(&self.online);
        encoder.set_buffer(0, Some(q), 0);
        encoder.set_buffer(1, Some(keys), 0);
        encoder.set_buffer(2, Some(values), 0);
        encoder.set_buffer(3, Some(&self.partial), 0);
        encoder.set_buffer(4, Some(context), 0);
        set_u32_bytes(encoder, 5, &dims, "online dims")?;
        set_u32_bytes(encoder, 6, &ring, "online ring")?;
        set_f32_bytes(
            encoder,
            7,
            &[spec.scale, spec.softcap.unwrap_or(0.0)],
            "online scale",
        )?;
        encoder.set_threadgroup_memory_length(0, byte_len::<f32>(group * spec.head_dim)?);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(spec.kv_heads as u64, rows as u64, splits as u64),
            MTLSize::new((32 * group) as u64, 1, 1),
        );
        post_dispatch_barrier(encoder);
        if splits > 1 {
            encoder.set_compute_pipeline_state(&self.merge);
            encoder.set_buffer(0, Some(&self.partial), 0);
            encoder.set_buffer(1, Some(context), 0);
            set_u32_bytes(encoder, 2, &dims, "online merge")?;
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(spec.heads as u64, 1, 1),
                MTLSize::new(spec.head_dim.next_multiple_of(32) as u64, 1, 1),
            );
            post_dispatch_barrier(encoder);
        }
        Ok(())
    }
}

/// Optional output stage. Each KV group's last head is noise. Round both
/// contexts to bf16 before subtraction, then apply the projected SiLU gate.
pub(crate) struct DifferentialOutput {
    pipeline: ComputePipelineState,
    dims: [u32; 4],
    offsets: [u32; 2],
    stride: u32,
    bias: f32,
}

impl DifferentialOutput {
    pub(crate) fn new(
        executor: &MetalExecutor,
        [heads, kv, d]: [usize; 3],
        [stride, lambda, gate]: [usize; 3],
        bias: f32,
    ) -> Result<Self> {
        let width = checked_len(heads, d, "differential context")?;
        checked_u32(width, "differential context")?;
        let stride = checked_u32(stride, "differential projection")?;
        if kv == 0
            || heads <= kv
            || !heads.is_multiple_of(kv)
            || d == 0
            || lambda.saturating_add(kv) > stride as usize
            || gate.saturating_add((heads - kv) * d) > stride as usize
        {
            return Err(InferError::Shape(
                "invalid differential attention layout".into(),
            ));
        }
        let device = executor.device();
        let lib = pipelines::compile_library(
            device,
            include_str!("differential.metal"),
            false,
            "differential output",
        )?;
        let pipeline = pipelines::pipeline(&lib, device, "attention_differential_gate")?;
        check_threadgroup_size(&pipeline, 256, "differential output")?;
        Ok(Self {
            pipeline,
            dims: [
                width as u32,
                (heads / kv) as u32,
                d as u32,
                ((heads - kv) * d) as u32,
            ],
            offsets: [lambda as u32, gate as u32],
            stride,
            bias,
        })
    }

    pub(crate) fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        rows: usize,
        context: &BufferRef,
        projection: &BufferRef,
        out: &BufferRef,
    ) -> Result<()> {
        if rows == 0 {
            return Err(InferError::Shape("empty differential output".into()));
        }
        let width = self.dims[3] as usize;
        let cells = checked_len(rows, width, "differential output")?;
        checked_u32(cells, "differential output")?;
        require_rows::<f32>(context, rows, self.dims[0] as usize, "differential context")?;
        require_rows::<f32>(
            projection,
            rows,
            self.stride as usize,
            "differential projection",
        )?;
        require_rows::<f32>(out, rows, width, "differential output")?;
        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(context), 0);
        encoder.set_buffer(1, Some(projection), 0);
        encoder.set_buffer(2, Some(out), 0);
        set_u32_bytes(encoder, 3, &self.dims, "differential dims")?;
        set_u32_bytes(encoder, 4, &self.offsets, "differential offsets")?;
        set_f32_bytes(encoder, 5, &[self.bias], "differential bias")?;
        set_u32_bytes(encoder, 6, &[rows as u32, self.stride], "differential rows")?;
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(cells.div_ceil(256) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        post_dispatch_barrier(encoder);
        Ok(())
    }
}

#[test]
fn online_attention_plan_checks_ring_and_split_boundaries() -> Result<()> {
    let mut spec = OnlineAttentionSpec {
        heads: 48,
        kv_heads: 12,
        head_dim: 128,
        ring: 32_768 + 256,
        lookback: Some(32_768),
        scale: 0.125,
        softcap: Some(150.0),
    };
    spec.validate()?;
    for (pos, expected) in [
        (0, 1),
        (63, 1),
        (64, 2),
        (2048, 33),
        (4095, 64),
        (90_000, 64),
    ] {
        assert_eq!(spec.splits(pos, 1)?, expected);
        assert_eq!(spec.splits(pos, 256)?, 1);
    }
    assert!(spec.splits(90_000, 257).is_err());
    assert!(spec.splits(u32::MAX as usize, 1).is_err());
    assert!(spec.splits(0, 0).is_err());
    spec.ring = 9;
    spec.lookback = Some(8);
    assert_eq!(spec.splits(7, 2)?, 1);
    assert!(spec.splits(8, 2).is_err());
    assert_eq!(spec.splits(99, 1)?, 1);
    spec.lookback = None;
    assert!(spec.splits(99, 1).is_err());
    spec.softcap = Some(0.0);
    assert!(spec.validate().is_err());
    spec.softcap = None;
    spec.validate()?;
    spec.kv_heads = 7;
    assert!(spec.validate().is_err());
    Ok(())
}
