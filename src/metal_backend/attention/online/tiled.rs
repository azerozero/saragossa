//! Tiled online prefill over the same bf16 ring as split-K decode.
//! Specialize the embedded Steel kernels only when this op is requested.
//! The ordinary Qwen, flint and Whisper pipelines keep their original ABI.

use super::*;
use crate::runtime_flags::TiledPrecision;

const ONLINE: &str = "#define SARAGOSSA_ONLINE_ATTENTION 1\n";

fn nax_source(precision: TiledPrecision) -> String {
    let split = match precision {
        TiledPrecision::Fast => "",
        TiledPrecision::Precise => "#define SARAGOSSA_ONLINE_SPLIT_P 1\n",
    };
    format!("{ONLINE}{split}{STEEL_ATTENTION_NAX_KERNELS}")
}

struct Span {
    first_slot: usize,
    kv_rows: usize,
    window: usize,
}

impl OnlineAttentionSpec {
    fn span(self, pos: usize, rows: usize) -> Result<Span> {
        let past = self.checked_past(pos, rows)?;
        let kv_rows = past + rows;
        // The Steel kernels use signed tile coordinates, including c + W
        // and the padded last tile. Absolute positions never enter the grid.
        if rows < 2 || kv_rows > (i32::MAX as usize - 128) / 2 {
            return Err(InferError::Shape(format!(
                "tiled attention: {rows} queries over {kv_rows} keys"
            )));
        }
        Ok(Span {
            first_slot: (pos - past) % self.ring,
            kv_rows,
            // Steel's window includes the current query, unlike lookback.
            window: self.lookback.unwrap_or(kv_rows).min(kv_rows - 1) + 1,
        })
    }
}

pub(crate) struct TiledAttention {
    spec: OnlineAttentionSpec,
    steel: ComputePipelineState,
    nax: Option<NaxCausalAttention>,
    #[cfg(test)]
    pub(crate) precision: TiledPrecision,
    #[cfg(test)]
    dispatches: Cell<(usize, usize)>,
}

impl TiledAttention {
    pub(crate) fn supports(d: usize, group: usize) -> bool {
        matches!(d, 16 | 128) && OnlineAttentionSpec::supports(d, group)
    }

    pub(crate) fn new(
        executor: &MetalExecutor,
        spec: OnlineAttentionSpec,
        precision: TiledPrecision,
    ) -> Result<Self> {
        spec.validate()?;
        // Fragment loads use signed strides within a query or key tile.
        checked_i32(
            spec.heads * spec.head_dim * NAX_CAUSAL_ATTN_D128.block_q,
            "tiled Q stride",
        )?;
        let device = executor.device();
        let name = match spec.head_dim {
            16 => "steel_attention_online_d16",
            128 => STEEL_SINK_ATTN_D128_KV_BF16,
            d => return Err(InferError::Config(format!("tiled attention head_dim {d}"))),
        };
        let library = pipelines::compile_library(
            device,
            &format!("{ONLINE}{STEEL_ATTENTION_KERNELS}"),
            true,
            "tiled online attention",
        )?;
        let steel = pipelines::steel_causal_function(device, &library, name, false)
            .ok_or_else(|| InferError::Metal(format!("tiled attention pipeline {name}")))?;
        let nax = if spec.head_dim == 128 && executor.causal_attention_prefill_nax_d128.is_some() {
            // A device that compiled the base d128 kernel should also compile
            // the specialization. Surface failures instead of timing a fallback.
            Some(
                pipelines::compile_nax_causal_attention(
                    device,
                    &nax_source(precision),
                    NAX_CAUSAL_ATTN_D128,
                    false,
                    true,
                )
                .ok_or_else(|| {
                    InferError::Metal(format!("tiled NAX attention pipeline ({precision:?})"))
                })?,
            )
        } else {
            None
        };
        for pipeline in std::iter::once(&steel).chain(nax.iter().map(|n| &n.pipeline)) {
            if pipeline.thread_execution_width() != 32 {
                return Err(InferError::Metal(
                    "tiled attention requires 32 lanes".into(),
                ));
            }
            check_threadgroup_size(pipeline, 128, "tiled attention")?;
        }
        Ok(Self {
            spec,
            steel,
            nax,
            #[cfg(test)]
            precision,
            #[cfg(test)]
            dispatches: Cell::default(),
        })
    }

    /// Counts (Steel, NAX) dispatches on this stream, across all mixer layers.
    #[cfg(test)]
    pub(crate) fn dispatches(&self) -> (usize, usize) {
        self.dispatches.get()
    }

    /// Q holds bf16-rounded values in f32. NAX narrows them losslessly on
    /// load. Only NAX's P @ V depends on precision. Steel uses f32 throughout.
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
        let span = spec.span(pos, rows)?;
        spec.check_buffers(rows, q, [keys, values], context)?;
        // NAX reads contiguous fragments. Steel remaps each row on load
        // when even one fragment could cross the end of the ring.
        let nax = self
            .nax
            .as_ref()
            .filter(|_| span.first_slot + span.kv_rows <= spec.ring);
        let (pipeline, bq, bk, offset) = if let Some(n) = nax {
            let cells = checked_len(
                span.first_slot,
                spec.kv_heads * spec.head_dim,
                "tiled KV offset",
            )?;
            (
                &n.pipeline,
                n.shape.block_q,
                n.shape.block_k,
                byte_len::<u16>(cells)?,
            )
        } else {
            (
                &self.steel,
                STEEL_SINK_ATTN_D128_BQ,
                STEEL_SINK_ATTN_D128_BK,
                0,
            )
        };
        let params = steel_attn_layout(
            [rows, span.kv_rows],
            [spec.heads, spec.kv_heads, spec.head_dim],
            [bq, bk],
            spec.scale,
            "tiled attention",
        )?;
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(q), 0);
        encoder.set_buffer(1, Some(keys), offset);
        encoder.set_buffer(2, Some(values), offset);
        encoder.set_buffer(3, Some(context), 0);
        encoder.set_bytes(
            4,
            std::mem::size_of::<SteelAttnParams>() as NSUInteger,
            (&params as *const SteelAttnParams).cast::<c_void>(),
        );
        set_u32_bytes(encoder, 9, &[span.window as u32], "tiled window")?;
        set_f32_bytes(encoder, 10, &[spec.softcap.unwrap_or(0.0)], "tiled softcap")?;
        if nax.is_none() {
            set_u32_bytes(
                encoder,
                11,
                &[span.first_slot as u32, spec.ring as u32],
                "tiled ring",
            )?;
        }
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(rows.div_ceil(bq) as u64, spec.heads as u64, 1),
            MTLSize::new(32, 4, 1),
        );
        post_dispatch_barrier(encoder);
        #[cfg(test)]
        {
            let (s, n) = self.dispatches.get();
            self.dispatches.set(if nax.is_some() {
                (s, n + 1)
            } else {
                (s + 1, n)
            });
        }
        Ok(())
    }
}

#[test]
fn tiled_attention_plan_preserves_absolute_windows_and_ring_slots() -> Result<()> {
    for lookback in [Some(0), Some(8), Some(32), Some(33), Some(32768), None] {
        let spec = OnlineAttentionSpec {
            heads: 48,
            kv_heads: 12,
            head_dim: 128,
            ring: lookback.unwrap_or(4096) + 256,
            lookback,
            scale: 1.0 / 128.0,
            softcap: Some(150.0),
        };
        spec.validate()?;
        assert!(spec.span(0, 1).is_err());
        assert!(spec.span(spec.ring, 257).is_err());
        assert!(spec.span(u32::MAX as usize - 1, 2).is_err());
        let w = lookback.unwrap_or(4096);
        for pos in [
            0,
            w.saturating_sub(1),
            w,
            w + 1,
            spec.ring - 1,
            3 * spec.ring + 9,
            u32::MAX as usize - 256,
        ] {
            for rows in [2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256] {
                if lookback.is_none() && pos + rows > spec.ring {
                    assert!(spec.span(pos, rows).is_err());
                    continue;
                }
                let span = spec.span(pos, rows)?;
                for (bq, bk) in [(32, 16), (64, 32)] {
                    let params = steel_attn_layout(
                        [rows, span.kv_rows],
                        [48, 12, 128],
                        [bq, bk],
                        spec.scale,
                        "tiled test",
                    )?;
                    assert_eq!(params.scale, spec.scale);
                    assert_eq!(params.gqa_factor, 4);
                    for t in 0..rows {
                        let p = pos + t;
                        let r = params.q_l_off as usize + t;
                        let first = (r + 1).saturating_sub(span.window);
                        let oldest = p.saturating_sub(lookback.unwrap_or(p));
                        assert_eq!(r - first, p - oldest);
                        assert_eq!((span.first_slot + first) % spec.ring, oldest % spec.ring);
                        assert_eq!((span.first_slot + r) % spec.ring, p % spec.ring);
                    }
                }
            }
        }
    }
    Ok(())
}
