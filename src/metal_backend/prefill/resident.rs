//! Orchestration of the resident Qwen MoE prefill.

use super::buffers::embedding_indices;
use super::*;
use crate::decode_resident::KvSegment;

/// `'q` is the queue-owned command buffer and encoder, swapped at each chunk
/// boundary under `--gpu-share` < 100; `'a` the borrowed profiling state.
pub(super) struct ResidentPrefillEncodeContext<'a, 'q> {
    profile_sections: bool,
    section_profile: &'a mut PrefillSectionProfile,
    kernel_timing: &'a mut Option<PrefillKernelTiming>,
    command_buffer: &'q metal::CommandBufferRef,
    fallback_encoder: Option<&'q ComputeCommandEncoderRef>,
    owned_buffers: &'a mut Vec<Buffer>,
}

#[cfg(test)]
thread_local! {
    /// Command buffers committed at a chunk boundary (share < 100) on this thread.
    pub(crate) static PREFILL_CHUNK_SPLITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Chunk of rows `[start, start + rows)` of a prefill of `total` rows.
#[derive(Clone, Copy)]
pub(super) struct ResidentPrefillChunk {
    pub(super) start: usize,
    pub(super) rows: usize,
    pub(super) total: usize,
}

/// K/V rows reserved beyond a cold prefill: the tail of a served
/// prompt (less than one block of the serve prefix cache, 256 by default) extends
/// in place there. Without it, the extension copied the whole f32 KV of the
/// prefix into a new buffer: +30 GB transient at 256k on the 27B.
// NOTE: minimal reserve, ~34 MB on the 27B; a longer tail
// (enlarged serve block, extension over several blocks) falls back to the copy.
const PREFILL_KV_RESERVE_ROWS: usize = 256;
/// Share of the prompt added to the reserve of an adoptable bf16 K/V: one copy
/// at most every `seq / 8` extended tokens (≈14k at 115k).
const PREFILL_KV_RESERVE_GROWTH_DIVISOR: usize = 8;

pub(super) fn prefill_kv_fresh_reserve(
    seq: usize,
    hint: usize,
    max_position_embeddings: Option<usize>,
) -> usize {
    let reserve = hint.max(PREFILL_KV_RESERVE_ROWS);
    let growth = seq / PREFILL_KV_RESERVE_GROWTH_DIVISOR;
    // NOTE: Only the conversation margin becomes useless beyond the context;
    // the decode and the speculation must keep the whole reserve of the caller.
    let growth = max_position_embeddings.map_or(growth, |ctx| {
        growth.min(ctx.saturating_sub(seq.saturating_add(reserve)))
    });
    reserve.saturating_add(growth)
}

thread_local! {
    /// Reserve requested by the caller of the current prefill on this thread, see
    /// [`with_prefill_kv_reserve`].
    static PREFILL_KV_RESERVE_HINT: Cell<usize> = const { Cell::new(0) };
}

/// Runs `run` with a K/V reserve of at least `rows` rows behind every
/// cold prefill stored in bf16 on this thread (an f32 K/V is never
/// adopted: its reserve stays minimal): the served tail and the decode that follow
/// (`max_tokens` + speculative margin) fit in it, and the decode arena can
/// adopt the buffers instead of copying them
/// (`FullAttentionMetalState`). Outside `run`, the reserve goes back to 256.
// NOTE: per-thread setting rather than a parameter threaded through serve,
// decoder and prefill; a prefill started elsewhere keeps the minimal reserve.
pub(crate) fn with_prefill_kv_reserve<R>(rows: usize, run: impl FnOnce() -> R) -> R {
    /// Restores the previous reserve, panic included.
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFILL_KV_RESERVE_HINT.with(|hint| hint.set(self.0));
        }
    }
    // Nested scopes: the largest requested reserve wins.
    let _restore = Restore(PREFILL_KV_RESERVE_HINT.with(|hint| hint.replace(hint.get().max(rows))));
    run()
}

#[cfg(test)]
thread_local! {
    /// Proves that the MTP seeding does not reserve a full-length hidden.
    pub(super) static FINAL_OUTPUT_FLOATS: Cell<usize> = const { Cell::new(0) };
    /// Chunks and threshold of the bf16 storage imposed by a decoder test,
    /// see [`with_prefill_kv_layout_override`].
    static PREFILL_KV_LAYOUT_OVERRIDE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// Runs `run` with, on this thread, prefill chunks of at most
/// `chunk_tokens` and the K/V stored in bf16 from `bf16_min_rows` rows (if
/// NAX exists): a synthetic model of a few hundred tokens
/// then takes, through the decoder, the paths that production only takes
/// beyond 4096 tokens and the bf16 threshold (`OnceLock` of
/// `runtime_flags`, not settable in the test process).
#[cfg(test)]
pub(crate) fn with_prefill_kv_layout_override<R>(
    chunk_tokens: usize,
    bf16_min_rows: usize,
    run: impl FnOnce() -> R,
) -> R {
    /// Restores the previous setting, panic included.
    struct Restore(Option<(usize, usize)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFILL_KV_LAYOUT_OVERRIDE.with(|layout| layout.set(self.0));
        }
    }
    let _restore = Restore(
        PREFILL_KV_LAYOUT_OVERRIDE
            .with(|layout| layout.replace(Some((chunk_tokens, bf16_min_rows)))),
    );
    run()
}

#[cfg(test)]
thread_local! {
    /// Routed MoE layers eligible for coop on this thread: (coop executed,
    /// qmv fallback for lack of MPP pipelines).
    static ROUTED_COOP_TRACE: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

#[cfg(test)]
thread_local! {
    /// Copies, per routed MoE layer, of the router logits `[rows, experts]`
    /// and of the top-k indices `[rows, top_k]` chosen by the kernel, active
    /// only under [`with_router_capture`].
    static ROUTER_CAPTURE: std::cell::RefCell<Option<Vec<RouterCaptureBuffers>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
struct RouterCaptureBuffers {
    logits: Buffer,
    logits_len: usize,
    indices: Buffer,
    indices_len: usize,
}

/// Router of a captured MoE layer: logits `[rows, experts]` and top-k
/// indices actually selected `[rows, top_k]`.
#[cfg(test)]
pub(crate) struct RouterCapture {
    pub logits: Vec<f32>,
    pub indices: Vec<u32>,
}

/// Runs `run` capturing, on this thread, the router of each routed MoE layer
/// of the resident prefill (one chunk: local rows), in layer
/// order. Used to trace the experts chosen by coop and qmv.
#[cfg(test)]
pub(crate) fn with_router_capture<R>(run: impl FnOnce() -> R) -> Result<(R, Vec<RouterCapture>)> {
    ROUTER_CAPTURE.with(|capture| capture.replace(Some(Vec::new())));
    let result = run();
    let captured = ROUTER_CAPTURE
        .with(|capture| capture.take())
        .unwrap_or_default();
    let layers = captured
        .iter()
        .map(|layer| {
            Ok(RouterCapture {
                logits: read_f32_buffer(&layer.logits, layer.logits_len)?,
                indices: read_u32_buffer(&layer.indices, layer.indices_len)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((result, layers))
}

/// Counters (coop executed, qmv fallback for lack of pipelines) of the eligible
/// routed MoE layers of the resident prefill on this thread: proves the path taken.
#[cfg(test)]
pub(crate) fn routed_coop_trace_for_test() -> (usize, usize) {
    ROUTED_COOP_TRACE.with(Cell::get)
}

/// Reserve of the K/V buffers of a prefix for an in-place extension
/// up to `seq` rows: `in_place` designates these buffers, the prefix is
/// the single view from their start, they have room for the new rows and,
/// **under the claim**, no live view of their allocation (longer
/// snapshot, concurrent extension already published) covers the reserve
/// ([`InPlaceClaim::try_after`]). Otherwise `None`: the caller copies.
///
/// Only a bf16 prefix returns a whole view `[0, seq)` of the same buffer
/// (`PrefillKvPlacement::ExtendedInPlace`), extensible in place on the next
/// turn.
// NOTE: these stay out of the in-place multi-turn extension, each one correct:
// - an f32 prefix re-reads its new rows into a `Vec` under the claim (two
//   segments, the next turn copies);
// - the state after decode (`release_suffix_arena`) adds an owned
//   f32 segment: it no longer has a single view and copies;
// - sliding sink layers bounded to their window always copy
//   their tail into a new buffer (`PrefillWindowKv`);
// - an exhausted reserve (tail or decode longer than the reserve) copies
//   into a new buffer.
fn prefix_kv_in_place(
    in_place: Option<&[Buffer; 2]>,
    key: &[KvSegment<'_>],
    value: &[KvSegment<'_>],
    seq: usize,
    (kv_dim, bf16): (usize, bool),
) -> Result<Option<([Buffer; 2], InPlaceReuse)>> {
    let Some(buffers @ [key_buffer, value_buffer]) = in_place else {
        return Ok(None);
    };
    let needed_len = checked_len(seq, kv_dim, "in-place extension")?;
    let needed = if bf16 {
        byte_len::<u16>(needed_len)?
    } else {
        byte_len::<f32>(needed_len)?
    };
    if key_buffer.length() < needed || value_buffer.length() < needed {
        return Ok(None);
    }
    // Identity of the object, also valid without a CPU pointer (private storage).
    let same = |view: &BufferRef, buffer: &Buffer| {
        allocation_identity(view) == allocation_identity(buffer)
    };
    let reuse = match (key, value, bf16) {
        ([KvSegment::SharedBf16(key)], [KvSegment::SharedBf16(value)], true)
            if same(key.buffer(), key_buffer) && same(value.buffer(), value_buffer) =>
        {
            InPlaceClaim::try_after([*key, *value]).map(|claim| InPlaceReuse {
                claim,
                bf16_prefix: Some([(*key).clone(), (*value).clone()]),
            })
        }
        ([KvSegment::Shared(key)], [KvSegment::Shared(value)], false)
            if same(key.buffer(), key_buffer) && same(value.buffer(), value_buffer) =>
        {
            InPlaceClaim::try_after([*key, *value]).map(|claim| InPlaceReuse {
                claim,
                bf16_prefix: None,
            })
        }
        _ => None,
    };
    Ok(reuse.map(|reuse| (buffers.clone(), reuse)))
}

/// GPU copy of a shared segment of the prefix into the K/V of a copied
/// extension (offsets in bytes for the copies, in elements for the
/// conversion).
enum PrefixCopy {
    Bf16 {
        source: Buffer,
        source_offset: u64,
        target: Buffer,
        target_offset: u64,
        len: usize,
    },
    F32 {
        source: Buffer,
        source_offset: u64,
        target: Buffer,
        target_offset: u64,
        len: usize,
    },
    F32ToBf16 {
        source: Buffer,
        source_start: usize,
        target: Buffer,
        target_start: usize,
        len: usize,
    },
}

/// Prefill input once on the GPU: complete embedded stream, or ids and
/// table to embed each chunk.
enum ResidentPrefillSource {
    Hidden(Buffer),
    Tokens {
        weights: MetalEmbeddingWeightBuffers,
        indices: Buffer,
        scale: f32,
        recast_bf16: bool,
    },
}

/// Absolute tail kept and its intersection with a chunk, in rows.
/// The offsets are relative to the source chunk and to the captures buffer.
fn resident_capture_range(
    start: usize,
    seq: usize,
    keep_rows: usize,
    chunk: std::ops::Range<usize>,
) -> (std::ops::Range<usize>, Option<(usize, usize, usize)>) {
    let kept = start.max(seq.saturating_sub(keep_rows))..seq;
    let from = chunk.start.max(kept.start);
    let to = chunk.end.min(kept.end);
    let copy = (from < to).then(|| (from - chunk.start, from - kept.start, to - from));
    (kept, copy)
}

pub(super) fn f32_byte_offset(len: usize) -> Result<u64> {
    len.checked_mul(std::mem::size_of::<f32>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| InferError::Shape(format!("f32 offset {len} overflows")))
}

#[expect(
    clippy::too_many_arguments,
    reason = "prefill orchestration: layers, dimensions and caches stay explicit"
)]
impl MetalExecutor {
    #[cfg(test)]
    pub(crate) fn qwen_moe_prefill_resident(
        &self,
        input: &Tensor,
        layers: &[PrefillMoeLayer<'_>],
        spec: PrefillAttentionSpec,
    ) -> Result<(Tensor, Vec<PrefillResidentLayerCache>)> {
        let (output, caches, _) = self.qwen_moe_prefill_resident_with_captures(
            PrefillInput::Hidden(input),
            layers,
            spec,
            None,
            &[],
            usize::MAX,
            0,
            false,
        )?;
        Ok((output.into_tensor(spec.hidden_dim)?, caches))
    }

    #[cfg(test)]
    pub(crate) fn qwen_moe_prefill_resident_with_captures(
        &self,
        input: PrefillInput<'_>,
        layers: &[PrefillMoeLayer<'_>],
        spec: PrefillAttentionSpec,
        max_position_embeddings: Option<usize>,
        capture_layer_ids: &[usize],
        keep_rows: usize,
        chunk_tokens: usize,
        last_row_only: bool,
    ) -> Result<(
        PrefillKvRows,
        Vec<PrefillResidentLayerCache>,
        Option<PrefillCaptures>,
    )> {
        self.qwen_moe_prefill_resident_from(
            input,
            layers,
            spec,
            max_position_embeddings,
            capture_layer_ids,
            keep_rows,
            chunk_tokens,
            None,
            last_row_only,
        )
    }

    /// Tells whether a prefill can extend a prefix: all the full attentions
    /// must go through an offset attention (Steel/NAX, or
    /// flint sink kernels).
    pub(crate) fn prefill_resident_extend_supported(&self, layers: &[PrefillMoeLayer<'_>]) -> bool {
        layers.iter().all(|layer| match layer.attention {
            // The two sink kernels (Steel d128, `attention_prefill_sink_f32`)
            // take the query offset; the shape is checked at
            // encoding.
            PrefillAttentionLayer::Full { sinks: Some(_), .. } => true,
            PrefillAttentionLayer::Full { .. } => {
                self.causal_attention_prefill_chunk_supported(layer.attention_spec)
            }
            PrefillAttentionLayer::Linear { .. } => true,
        })
    }

    /// Resident prefill with capture of the residual stream at the output of the layers
    /// `capture_layer_ids`, bounded to the last `keep_rows` positions. The
    /// captures are copied on the GPU during encoding, read back at the end as
    /// `(from, [kept, n * hidden])`, with an absolute `from` for the DFlash drafter.
    /// `None` when no layer is requested. `chunk_tokens` bounds the
    /// size of a chunk (0: a single chunk), see
    /// `prefill_resident_chunk_tokens`. With `prefix`, `input` only carries the
    /// `spec.seq - prefix.rows` new positions; returned outputs, captures and KV
    /// only cover those, the linear state of the prefix advances in
    /// place. `last_row_only` returns only the last row `[1, hidden]`: the
    /// last layer, if it is full attention and not captured, then
    /// only computes its K/V on the non-final chunks (its other outputs
    /// feed nothing), and only that row is read back.
    pub(crate) fn qwen_moe_prefill_resident_from(
        &self,
        input: PrefillInput<'_>,
        layers: &[PrefillMoeLayer<'_>],
        spec: PrefillAttentionSpec,
        max_position_embeddings: Option<usize>,
        capture_layer_ids: &[usize],
        keep_rows: usize,
        chunk_tokens: usize,
        prefix: Option<&PrefillResidentPrefix<'_>>,
        last_row_only: bool,
    ) -> Result<(
        PrefillKvRows,
        Vec<PrefillResidentLayerCache>,
        Option<PrefillCaptures>,
    )> {
        self.qwen_moe_prefill_resident_with_mtp(
            input,
            layers,
            spec,
            max_position_embeddings,
            capture_layer_ids,
            keep_rows,
            chunk_tokens,
            prefix,
            last_row_only,
            None,
        )
    }

    pub(crate) fn qwen_moe_prefill_resident_with_mtp(
        &self,
        input: PrefillInput<'_>,
        layers: &[PrefillMoeLayer<'_>],
        spec: PrefillAttentionSpec,
        max_position_embeddings: Option<usize>,
        capture_layer_ids: &[usize],
        keep_rows: usize,
        chunk_tokens: usize,
        prefix: Option<&PrefillResidentPrefix<'_>>,
        last_row_only: bool,
        mut mtp_seed: Option<&mut MtpPrefillSeed<'_>>,
    ) -> Result<(
        PrefillKvRows,
        Vec<PrefillResidentLayerCache>,
        Option<PrefillCaptures>,
    )> {
        let profile_sections = prefill_profile_sections_enabled();
        if profile_sections {
            reset_prefill_f32_to_bf16_shapes();
        }
        let start = prefix.map_or(0, |prefix| prefix.rows);
        let (rows, hidden_dim) = match input {
            PrefillInput::Hidden(hidden) | PrefillInput::PositionedHidden(hidden, _) => {
                hidden.as_matrix()?
            }
            PrefillInput::Tokens { ids, embedding, .. } => {
                (ids.len(), embedding.shape().get(1).copied().unwrap_or(0))
            }
        };
        if rows.checked_add(start) != Some(spec.seq) || hidden_dim != spec.hidden_dim {
            return Err(InferError::Dimension(format!(
                "resident prefill input=[{rows},{hidden_dim}] after {start}, spec seq={} hidden={}",
                spec.seq, spec.hidden_dim
            )));
        }
        if layers.is_empty() || rows == 0 {
            return Err(InferError::Config(
                "resident prefill without layer or without token".to_string(),
            ));
        }
        if prefix.is_some_and(|prefix| prefix.layers.len() != layers.len())
            || (start > 0 && !self.prefill_resident_extend_supported(layers))
        {
            return Err(InferError::Config(
                "resident prefill extended out of scope".to_string(),
            ));
        }
        #[cfg(test)]
        let layout_override = PREFILL_KV_LAYOUT_OVERRIDE.with(Cell::get);
        #[cfg(test)]
        let chunk_tokens = layout_override.map_or(chunk_tokens, |(chunk, _)| chunk);
        let chunk_rows = self.resident_prefill_chunk_rows(layers, rows, chunk_tokens);
        let chunk_count = rows.div_ceil(chunk_rows);
        if crate::runtime_flags::decision_noncausal()
            && (chunk_count != 1 || start != 0 || last_row_only || mtp_seed.is_some())
        {
            return Err(InferError::Config(
                "non-causal decision: whole prefill without required cache".into(),
            ));
        }
        // Packed decision sequences: a single chunk, with no prefix or
        // capture, each sequence with its own state (see `segments`).
        let segments = super::segments::decision_segments();
        if !segments.is_empty()
            && (!crate::runtime_flags::decision_noncausal()
                || segments.contains(&0)
                || segments.iter().sum::<usize>() != rows
                || chunk_count != 1
                || prefix.is_some()
                || !capture_layer_ids.is_empty())
        {
            return Err(InferError::Config(
                "packed decision: non-empty sequences covering a whole prefill".into(),
            ));
        }
        // With no shared output in the old path, the final norm was
        // on the CPU. Keeping this fallback avoids changing its bits on a single-chunk prefill.
        if mtp_seed.is_some() && chunk_count == 1 && !private_scratch_enabled() {
            return Err(InferError::Config(
                "single-chunk MTP seeding with CPU norm".to_string(),
            ));
        }
        let mut kernel_timing = if profile_sections {
            None
        } else {
            PrefillKernelTiming::try_new(&self.device, layers.len() * chunk_count)
        };
        let profile_total_started = profile_sections.then(std::time::Instant::now);
        let mut section_profile = PrefillSectionProfile::default();
        let trace = !profile_sections && trace_prefill_enabled();
        let total_started = trace.then(std::time::Instant::now);
        let hidden_len = checked_len(rows, hidden_dim, "resident prefill hidden")?;
        let chunk_hidden_capacity =
            checked_len(chunk_rows, hidden_dim, "resident prefill hidden chunk")?;
        let rope_positions = match input {
            PrefillInput::PositionedHidden(_, positions) => {
                if positions.len() != spec.seq
                    || start != 0
                    || mtp_seed.is_some()
                    || crate::runtime_flags::decision_noncausal()
                {
                    return Err(InferError::Config(
                        "M-RoPE positions incompatible with this prefill".into(),
                    ));
                }
                let ids = positions
                    .iter()
                    .flatten()
                    .map(|&p| checked_u32(p, "M-RoPE position"))
                    .collect::<Result<Vec<_>>>()?;
                Some(self.upload_u32_buffer(&ids, "mrope_positions")?)
            }
            _ => None,
        };
        let source = match input {
            PrefillInput::Hidden(hidden) | PrefillInput::PositionedHidden(hidden, _) => {
                ResidentPrefillSource::Hidden(
                    self.upload_f32_buffer(hidden.data(), "resident_input")?,
                )
            }
            PrefillInput::Tokens {
                ids,
                embedding,
                scale,
                recast_bf16,
            } => ResidentPrefillSource::Tokens {
                weights: self.resolve_embedding_weight_buffers(embedding)?,
                indices: self
                    .upload_u32_buffer(&embedding_indices(embedding, ids)?, "resident_input_ids")?,
                scale,
                recast_bf16,
            },
        };
        let hidden_a = self.private_f32_buffer(chunk_hidden_capacity, "resident_hidden_a")?;
        let hidden_b = self.private_f32_buffer(chunk_hidden_capacity, "resident_hidden_b")?;
        let chunk_input =
            if chunk_count > 1 || matches!(source, ResidentPrefillSource::Tokens { .. }) {
                Some(self.private_f32_buffer(chunk_hidden_capacity, "resident_chunk_input")?)
            } else {
                None
            };
        if let Some(bad) = capture_layer_ids.iter().find(|&&id| id >= layers.len()) {
            return Err(InferError::Config(format!(
                "resident prefill capture layer {bad} outside the {} layers",
                layers.len()
            )));
        }
        let capture_range = start.max(spec.seq.saturating_sub(keep_rows))..spec.seq;
        let capture_hidden_len = checked_len(
            capture_range.len(),
            hidden_dim,
            "resident prefill captured tail",
        )?;
        let capture_buffer = if capture_layer_ids.is_empty() || capture_range.is_empty() {
            None
        } else {
            let len = checked_len(
                capture_layer_ids.len(),
                capture_hidden_len,
                "resident prefill captures",
            )?;
            Some(self.uncached_f32_buffer(len, "resident_captures")?)
        };
        let final_output = if (chunk_count > 1 && !last_row_only) || private_scratch_enabled() {
            let len = if last_row_only {
                hidden_dim
            } else {
                hidden_len
            };
            Some(self.uncached_f32_buffer(len, "resident_final_output")?)
        } else {
            None
        };
        #[cfg(test)]
        FINAL_OUTPUT_FLOATS.with(|len| {
            len.set(final_output.as_ref().map_or(0, |buffer| {
                buffer.length() as usize / std::mem::size_of::<f32>()
            }))
        });
        // NOTE: only the full-length KV and the linear state survive the
        // chunks; everything else is scratch sized for one chunk.
        // The mirror only serves the chunked attention (several chunks
        // or prefix), and only if it goes through the bf16 NAX.
        let chunked = chunk_count > 1 || start > 0;
        let has_sinks = layers.iter().any(|layer| {
            matches!(
                layer.attention,
                PrefillAttentionLayer::Full { sinks: Some(_), .. }
            )
        });
        // The mirror only serves the NAX d128/d256 without sinks: the sink layers
        // (flint) read their K/V in its storage format, the NAX d128
        // with sinks only on bf16 storage.
        let bf16_mirror = self.prefill_kv_bf16_mirror
            && rope_positions.is_none()
            && chunked
            && !has_sinks
            && layers.iter().all(|layer| match layer.attention {
                PrefillAttentionLayer::Full { .. } => self
                    .causal_attention_prefill_nax(
                        layer.attention_spec.with_effective_window(spec.seq),
                    )
                    .is_some(),
                PrefillAttentionLayer::Linear { .. } => true,
            });
        // The bf16 storage applies to all layers: each needs a bf16
        // reader, the NAX d128/d256 without sinks; with sinks, the flint flag (active by default)
        // then the bf16 Steel d128 for a full layer, the naive bf16
        // (always compiled) being enough for a windowed one. The arena of a prompt of
        // this length will be bf16: without sinks, the NAX already read these
        // bytes; with sinks, the rounding changes the K/V read (drift measured by
        // `synthetic_flint_prefill_kv_bf16_store_drift` and
        // `flint_int4_prefill_kv_bf16_store_drift`).
        let kv_bf16_readable = layers.iter().all(|layer| match layer.attention {
            PrefillAttentionLayer::Full { sinks: Some(_), .. } => {
                self.prefill_kv_bf16_store_sinks
                    && (layer.attention_spec.window.is_some()
                        || self.attention_prefill_steel_sink_d128_kv_bf16.is_some()
                        || self.attention_prefill_nax_sink_d128.is_some())
            }
            PrefillAttentionLayer::Full { .. } => self
                .causal_attention_prefill_nax(layer.attention_spec.with_effective_window(spec.seq))
                .is_some(),
            PrefillAttentionLayer::Linear { .. } => true,
        });
        let bf16_min_rows = self.prefill_kv_bf16_store_min_rows;
        #[cfg(test)]
        let bf16_min_rows = layout_override.map_or(bf16_min_rows, |(_, min_rows)| Some(min_rows));
        let bf16_store = chunked
            && rope_positions.is_none()
            && kv_bf16_readable
            && bf16_min_rows.is_some_and(|min_rows| spec.seq >= min_rows);
        if trace_prefill_enabled() {
            stderrln!(
                "prefill layout rows={rows} chunk_rows={chunk_rows} chunks={chunk_count} kv_bf16_store={bf16_store}"
            );
        }
        // Reserve of a K/V written into a new buffer (cold prefill, copied
        // prefix): the caller's request for a bf16 K/V, adoptable by the
        // arena, plus an eighth of the prompt within the context limit.
        // A conversation turn adds
        // thousands of rows, well beyond `max_tokens`: without this
        // geometric margin (like a `Vec`), each turn copied the whole
        // K/V, the conversation existing twice at the peak (+8 GB at 115k on the
        // 27B). Measured: rows never written do not enter
        // `phys_footprint` (peak of turns 2-3 from 35 to 29 GB at 115k), but they
        // count in the byte caps of the prefix caches, which
        // read `buffer.length()`. Never adopted in f32, it keeps the minimal
        // reserve.
        let fresh_reserve = if bf16_store {
            prefill_kv_fresh_reserve(
                spec.seq,
                PREFILL_KV_RESERVE_HINT.with(Cell::get),
                max_position_embeddings,
            )
        } else {
            PREFILL_KV_RESERVE_ROWS
        };
        let plan_kv = |layer_index: usize, kv_dim: usize| -> Result<_> {
            let layer = &layers[layer_index];
            let prefix_layer = prefix.map(|prefix| &prefix.layers[layer_index]);
            // Sliding sink layer: K/V bounded to the window, with no reserve
            // or in-place extension; the prefix only contributes its tail.
            let window_keep = match layer.attention {
                PrefillAttentionLayer::Full { sinks: Some(_), .. } if self.prefill_window_kv => {
                    layer.attention_spec.window.filter(|window| *window > 0)
                }
                _ => None,
            };
            let window = if let Some(keep) = window_keep {
                let prefix_rows = start.min(keep);
                let capacity = keep
                    .checked_mul(2)
                    .and_then(|rows| rows.checked_add(chunk_rows))
                    .ok_or_else(|| InferError::Shape("windowed K/V overflows".to_string()))?
                    .min(prefix_rows + rows);
                Some(PrefillWindowKv {
                    keep,
                    capacity,
                    base: Cell::new(start - prefix_rows),
                })
            } else {
                None
            };
            let reuse = match prefix_layer {
                Some(PrefillResidentPrefixLayer::Full {
                    key,
                    value,
                    in_place,
                    base: 0,
                }) if window.is_none() => prefix_kv_in_place(
                    in_place.as_ref(),
                    key,
                    value,
                    spec.seq,
                    (kv_dim, bf16_store),
                )?,
                _ => None,
            };
            Ok((window, reuse))
        };
        // Only guarded extensions need a prepass. Hold every successful claim
        // through publication: capacity alone can race with another extension.
        let mut plans = Vec::new();
        if let Some(guard) = prefix.and_then(|prefix| prefix.copy_guard) {
            let mut extension_bytes = 0u64;
            plans.reserve(layers.len());
            for (index, layer) in layers.iter().enumerate() {
                let attn = layer.attention_spec;
                let kv_dim = checked_len(attn.kv_heads, attn.head_dim, "resident extension K/V")?;
                let (window, reuse) = plan_kv(index, kv_dim)?;
                if matches!(layer.attention, PrefillAttentionLayer::Full { .. }) {
                    // Fresh buffers hold the whole sequence (bounded for
                    // sinks). Unwritten growth reserve stays untouched.
                    let fresh = reuse
                        .is_none()
                        .then(|| window.as_ref().map_or(spec.seq, |w| w.capacity));
                    extension_bytes = extension_bytes.saturating_add(
                        crate::memory_guard::extension_kv_bytes(rows, kv_dim, fresh, bf16_store),
                    );
                }
                plans.push((window, reuse));
            }
            guard
                .check_allocation(extension_bytes)
                .map_err(InferError::MemoryGuard)?;
        }
        let mut plans = plans.into_iter();
        // GPU copies of the shared segments of the prefix, encoded before the
        // first chunk: a CPU write into the new buffer paid one
        // page fault per 16 KiB.
        let mut prefix_copies = Vec::new();
        let mut layer_cache_buffers = Vec::with_capacity(layers.len());
        for (layer_index, layer) in layers.iter().enumerate() {
            let (_, kv_dim, layer_shape) =
                self.resident_prefill_layer_shape(layer, layer_index, spec, hidden_dim)?;
            let prefix_layer = prefix.map(|prefix| &prefix.layers[layer_index]);
            let (window, reuse) = match plans.next() {
                Some(plan) => plan,
                None => plan_kv(layer_index, kv_dim)?,
            };
            let cache = match (window, prefix_layer, &layer_shape.attention) {
                (
                    Some(plan),
                    None | Some(PrefillResidentPrefixLayer::Full { .. }),
                    PrefillResidentAttentionShape::Full { .. },
                ) => {
                    let mut cache = self.allocate_prefill_resident_layer_cache(
                        &layer_shape,
                        plan.capacity,
                        kv_dim,
                        false,
                        bf16_store,
                        None,
                    )?;
                    if let PrefillResidentLayerCacheBuffer::Full { window, .. } = &mut cache {
                        *window = Some(plan);
                    }
                    cache
                }
                (_, prefix_layer, attention) => match (prefix_layer, attention) {
                    (
                        Some(PrefillResidentPrefixLayer::Linear { state }),
                        PrefillResidentAttentionShape::Linear { .. },
                    ) => PrefillResidentLayerCacheBuffer::Linear {
                        state: (*state).clone(),
                    },
                    (None, _) => self.allocate_prefill_resident_layer_cache(
                        &layer_shape,
                        // Reserve for the tail of a served prompt, extended in
                        // place (see `prefix_kv_in_place`).
                        spec.seq.saturating_add(fresh_reserve),
                        kv_dim,
                        bf16_mirror,
                        bf16_store,
                        None,
                    )?,
                    (
                        Some(PrefillResidentPrefixLayer::Full {
                            key,
                            value,
                            base: 0,
                            ..
                        }),
                        PrefillResidentAttentionShape::Full { .. },
                    ) => {
                        let (in_place, reuse) = reuse.unzip();
                        // Prefix copied into a new buffer: if it is already entirely
                        // bf16, the buffer takes the reserve of a cold prefill and
                        // replaces the cache prefix (whole view, adoptable and
                        // extensible in place on the next turn). A prefix with
                        // f32 keeps its values: only the new rows start over.
                        let replaces_prefix = in_place.is_none()
                            && bf16_store
                            && crate::runtime_flags::prefill_kv_shared_enabled()
                            && [key, value].iter().all(|segments| {
                                segments.iter().all(|segment| {
                                    matches!(
                                        segment,
                                        KvSegment::CpuBf16(_) | KvSegment::SharedBf16(_)
                                    )
                                })
                            });
                        let mut cache = self.allocate_prefill_resident_layer_cache(
                            &layer_shape,
                            if replaces_prefix {
                                spec.seq.saturating_add(fresh_reserve)
                            } else {
                                spec.seq
                            },
                            kv_dim,
                            bf16_mirror,
                            bf16_store,
                            in_place,
                        )?;
                        if let PrefillResidentLayerCacheBuffer::Full {
                            replaces_prefix: replaces,
                            in_place,
                            ..
                        } = &mut cache
                        {
                            *replaces = replaces_prefix;
                            *in_place = reuse;
                        }
                        cache
                    }
                    _ => {
                        return Err(InferError::Config(format!(
                            "resident prefix inconsistent layer {layer_index}"
                        )))
                    }
                },
            };
            if let (
                Some(PrefillResidentPrefixLayer::Full {
                    key,
                    value,
                    base: prefix_base,
                    ..
                }),
                PrefillResidentLayerCacheBuffer::Full {
                    key: key_cache,
                    value: value_cache,
                    bf16_store,
                    in_place,
                    window,
                    ..
                },
            ) = (prefix_layer, &cache)
            {
                // The prefix stores rows `[prefix_base, start)`; a
                // bounded layer only copies the tail `[window.base, start)`.
                let stored = start.checked_sub(*prefix_base).ok_or_else(|| {
                    InferError::Dimension(format!(
                        "resident prefix layer {layer_index}: base {prefix_base} > {start}"
                    ))
                })?;
                let first = window
                    .as_ref()
                    .map_or(*prefix_base, |window| window.base.get());
                let prefix_len = checked_len(stored, kv_dim, "resident prefix kv")?;
                let key_len: usize = key.iter().map(|segment| segment.len()).sum();
                let value_len: usize = value.iter().map(|segment| segment.len()).sum();
                if key_len != prefix_len || value_len != prefix_len || first < *prefix_base {
                    return Err(InferError::Dimension(format!(
                        "resident prefix KV layer {layer_index}: {key_len}/{value_len} expected {prefix_len}, rows {first}.. below the base {prefix_base}"
                    )));
                }
                let skip = checked_len(first - *prefix_base, kv_dim, "resident prefix kv")?;
                for (buffer, segments) in [(key_cache, key), (value_cache, value)] {
                    // In-place extension: the prefix is already at the start.
                    if in_place.is_some() {
                        continue;
                    }
                    let mut offset = 0;
                    let mut skip = skip;
                    for segment in segments {
                        // Segment entirely outside the kept window.
                        if skip >= segment.len() {
                            skip -= segment.len();
                            continue;
                        }
                        let from = std::mem::take(&mut skip);
                        let len = segment.len() - from;
                        match (*bf16_store, segment) {
                            (true, KvSegment::SharedBf16(rows)) => {
                                prefix_copies.push(PrefixCopy::Bf16 {
                                    source: rows.buffer().to_owned(),
                                    source_offset: rows.byte_offset() + byte_len::<u16>(from)?,
                                    target: buffer.clone(),
                                    target_offset: byte_len::<u16>(offset)?,
                                    len,
                                });
                            }
                            (true, KvSegment::Shared(rows)) => {
                                prefix_copies.push(PrefixCopy::F32ToBf16 {
                                    source: rows.buffer().to_owned(),
                                    source_start: usize::try_from(rows.byte_offset())
                                        .map_err(|_| InferError::Shape("prefix offset".into()))?
                                        / std::mem::size_of::<f32>()
                                        + from,
                                    target: buffer.clone(),
                                    target_start: offset,
                                    len,
                                });
                            }
                            (false, KvSegment::Shared(rows)) => {
                                prefix_copies.push(PrefixCopy::F32 {
                                    source: rows.buffer().to_owned(),
                                    source_offset: rows.byte_offset() + byte_len::<f32>(from)?,
                                    target: buffer.clone(),
                                    target_offset: byte_len::<f32>(offset)?,
                                    len,
                                });
                            }
                            (true, KvSegment::CpuBf16(data)) => {
                                write_u16_buffer_at(buffer, offset, &data[from..])?;
                            }
                            // RNE rounding, like `bfloat(x)` on the GPU.
                            (true, _) => write_u16_buffer_at(
                                buffer,
                                offset,
                                &super::buffers::f32_slice_to_bf16(&segment.as_f32()[from..]),
                            )?,
                            (false, _) => {
                                write_f32_buffer_at(buffer, offset, &segment.as_f32()[from..])?;
                            }
                        }
                        offset += len;
                    }
                }
            }
            layer_cache_buffers.push(cache);
        }
        // Fresh states of the packed sequences after the first, which
        // keeps `layer_cache_buffers` (returned to the caller, unused).
        let mut segment_caches = Vec::with_capacity(segments.len().saturating_sub(1));
        for &len in segments.iter().skip(1) {
            let mut caches = Vec::with_capacity(layers.len());
            for (layer_index, layer) in layers.iter().enumerate() {
                let (_, kv_dim, shape) =
                    self.resident_prefill_layer_shape(layer, layer_index, spec, hidden_dim)?;
                caches.push(self.allocate_prefill_resident_layer_cache(
                    &shape, len, kv_dim, false, false, None,
                )?);
            }
            segment_caches.push(caches);
        }
        let mut owned_buffers = Vec::new();
        // Published tail of each bounded layer: K/V buffers and first
        // absolute row.
        let mut window_tails: Vec<Option<([Buffer; 2], usize)>> =
            layer_cache_buffers.iter().map(|_| None).collect();

        let mut command_buffer = self.queue.new_command_buffer();
        let use_shared_encoder = kernel_timing
            .as_ref()
            .is_none_or(PrefillKernelTiming::uses_dispatch_boundary);
        // Only the plain shared-encoder path can be cut between chunks: the
        // section profile and the kernel timer own their command buffers.
        let chunk_split_supported =
            !profile_sections && kernel_timing.is_none() && use_shared_encoder;
        let encoder = if use_shared_encoder {
            Some(command_buffer.new_compute_command_encoder())
        } else {
            None
        };
        let mut encoder_guard = encoder.map(EncoderEndGuard::new);
        let fallback_encoder = encoder_guard.as_ref().map(EncoderEndGuard::encoder);
        if profile_sections {
            let guard = encoder_guard
                .take()
                .expect("invariant: encoder guard initialized");
            guard.end();
            crate::thermal_guard::commit(command_buffer)?;
            command_buffer.wait_until_completed();
            ensure_completed(command_buffer.status())?;
        }
        let encode_started = trace.then(std::time::Instant::now);
        let mut current_buffer = match &source {
            ResidentPrefillSource::Hidden(buffer) => buffer.clone(),
            ResidentPrefillSource::Tokens { .. } => chunk_input
                .clone()
                .expect("invariant: chunk_input allocated for token-id input"),
        };
        {
            let mut encode_context = ResidentPrefillEncodeContext {
                profile_sections,
                section_profile: &mut section_profile,
                kernel_timing: &mut kernel_timing,
                command_buffer,
                fallback_encoder,
                owned_buffers: &mut owned_buffers,
            };
            if !prefix_copies.is_empty() {
                self.run_resident_prefill_section(
                    &mut encode_context,
                    "prefix_copy",
                    |encoder, _owned| {
                        for copy in &prefix_copies {
                            match copy {
                                PrefixCopy::Bf16 {
                                    source,
                                    source_offset,
                                    target,
                                    target_offset,
                                    len,
                                } => self.encode_copy_u16_with_offsets(
                                    encoder,
                                    source,
                                    *source_offset,
                                    target,
                                    *target_offset,
                                    *len,
                                )?,
                                PrefixCopy::F32 {
                                    source,
                                    source_offset,
                                    target,
                                    target_offset,
                                    len,
                                } => self.encode_copy_with_offsets(
                                    encoder,
                                    source,
                                    *source_offset,
                                    target,
                                    *target_offset,
                                    *len,
                                )?,
                                PrefixCopy::F32ToBf16 {
                                    source,
                                    source_start,
                                    target,
                                    target_start,
                                    len,
                                } => self.encode_f32_to_bf16_offsets(
                                    encoder,
                                    source,
                                    *source_start,
                                    target,
                                    *target_start,
                                    *len,
                                )?,
                            }
                        }
                        Ok(())
                    },
                )?;
            }
            for chunk_start in (start..spec.seq).step_by(chunk_rows) {
                let chunk = ResidentPrefillChunk {
                    start: chunk_start,
                    rows: chunk_rows.min(spec.seq - chunk_start),
                    total: spec.seq,
                };
                // Shorter last chunk: its internal scratch reuses
                // that of the full chunks instead of a second set. The guard
                // also covers the layer scratch, already requested at
                // `chunk_rows` below: this is why the rounded length
                // is only probed in the cache, never allocated.
                let _scratch_rows = enter_scratch_row_capacity(chunk.rows, chunk_rows);
                let chunk_hidden_len =
                    checked_len(chunk.rows, hidden_dim, "resident prefill hidden chunk")?;
                let chunk_offset_bytes = f32_byte_offset(checked_len(
                    chunk.start - start,
                    hidden_dim,
                    "chunk offset",
                )?)?;
                if let Some(chunk_input) = chunk_input.as_ref() {
                    self.run_resident_prefill_section(
                        &mut encode_context,
                        "chunk_input",
                        |encoder, _owned| match &source {
                            ResidentPrefillSource::Hidden(input_buffer) => self
                                .encode_copy_with_offsets(
                                    encoder,
                                    input_buffer,
                                    chunk_offset_bytes,
                                    chunk_input,
                                    0,
                                    chunk_hidden_len,
                                ),
                            ResidentPrefillSource::Tokens {
                                weights,
                                indices,
                                scale,
                                recast_bf16,
                            } => self.encode_embedding_from_index_buffers_with_offset_scaled(
                                encoder,
                                weights,
                                indices,
                                byte_len::<u32>(chunk.start - start)?,
                                chunk_input,
                                hidden_dim,
                                chunk.rows,
                                *scale,
                                *recast_bf16,
                            ),
                        },
                    )?;
                    current_buffer = chunk_input.clone();
                }
                // Default scope of the single-product bf16 GEMM: layers of a fully bf16
                // dense Qwen LLM, excluding the MTP head (encoded afterwards).
                let x1_scope = crate::runtime_flags::DenseBf16X1Scope::enter(
                    all_dense_bf16_qwen_tails(layers),
                );
                for (layer_index, layer) in layers.iter().enumerate() {
                    let layer_spec = PrefillAttentionSpec {
                        seq: chunk.rows,
                        ..layer.attention_spec
                    };
                    let (q_dim, kv_dim, layer_shape) =
                        self.resident_prefill_layer_shape(layer, layer_index, spec, hidden_dim)?;
                    let kv_only = last_row_only
                        && mtp_seed.is_none()
                        && layer_index + 1 == layers.len()
                        && chunk.start + chunk.rows < spec.seq
                        && matches!(layer.attention, PrefillAttentionLayer::Full { .. })
                        && !capture_layer_ids.contains(&layer_index);
                    // Scratch sized on `chunk_rows`: the last, shorter
                    // chunk reuses the same buffers of the scratch cache.
                    let scratch = self.allocate_prefill_resident_layer_scratch(
                        &layer_shape,
                        PrefillAttentionSpec {
                            seq: chunk_rows,
                            ..layer_spec
                        },
                        hidden_dim,
                        q_dim,
                        kv_dim,
                        layer.tail.top_k(),
                    )?;
                    let tail_shape = layer_shape.tail;
                    let PrefillResidentLayerScratch {
                        input_norm: input_norm_buffer,
                        post_norm: post_norm_buffer,
                        normed: normed_buffer,
                        attention: attention_scratch,
                        attention_state: attention_state_buffer,
                        post_normed: post_normed_buffer,
                        tail: tail_scratch,
                    } = scratch;
                    let output_buffer = if layer_index % 2 == 0 {
                        hidden_a.clone()
                    } else {
                        hidden_b.clone()
                    };

                    self.encode_resident_input_norm_phase(
                        &mut encode_context,
                        &current_buffer,
                        &input_norm_buffer,
                        &normed_buffer,
                        layer_spec,
                        hidden_dim,
                    )?;
                    let attention_output_buffer = if segments.is_empty() {
                        self.encode_resident_attention_phase(
                            &mut encode_context,
                            layer.attention,
                            attention_scratch,
                            &normed_buffer,
                            &layer_cache_buffers[layer_index],
                            chunk,
                            layer_spec,
                            hidden_dim,
                            q_dim,
                            layer_index,
                            kv_only,
                            rope_positions.as_deref(),
                        )?
                    } else {
                        let caches: Vec<_> = std::iter::once(&layer_cache_buffers[layer_index])
                            .chain(segment_caches.iter().map(|caches| &caches[layer_index]))
                            .collect();
                        self.encode_decision_segment_attention(
                            &mut encode_context,
                            layer.attention,
                            &attention_scratch,
                            &normed_buffer,
                            &caches,
                            &segments,
                            layer_spec,
                            hidden_dim,
                            q_dim,
                            layer_index,
                        )?
                    };
                    if kv_only {
                        continue;
                    }
                    self.encode_resident_residual_phase(
                        &mut encode_context,
                        &current_buffer,
                        &attention_output_buffer,
                        &post_norm_buffer,
                        &attention_state_buffer,
                        &post_normed_buffer,
                        layer.post_norm_before_residual,
                        layer_spec,
                        hidden_dim,
                    )?;
                    self.encode_resident_moe_tail_phase(
                        &mut encode_context,
                        layer.tail,
                        tail_shape,
                        tail_scratch,
                        &post_normed_buffer,
                        &attention_state_buffer,
                        &output_buffer,
                        layer_spec,
                        hidden_dim,
                        chunk_hidden_len,
                        layer_index,
                    )?;
                    current_buffer = output_buffer;
                    let (_, capture_copy) = resident_capture_range(
                        start,
                        spec.seq,
                        keep_rows,
                        chunk.start..chunk.start + chunk.rows,
                    );
                    if let (Some(capture_buffer), Some((src_row, dst_row, copy_rows))) =
                        (capture_buffer.as_ref(), capture_copy)
                    {
                        for slot in capture_layer_ids
                            .iter()
                            .enumerate()
                            .filter_map(|(slot, &id)| (id == layer_index).then_some(slot))
                        {
                            // These products fit in the validated size of the buffer;
                            // no copy is encoded for a chunk outside the window.
                            let offset =
                                f32_byte_offset(slot * capture_hidden_len + dst_row * hidden_dim)?;
                            let source_offset = f32_byte_offset(src_row * hidden_dim)?;
                            self.run_resident_prefill_section(
                                &mut encode_context,
                                "capture_copy",
                                |encoder, _owned| {
                                    self.encode_copy_with_offsets(
                                        encoder,
                                        &current_buffer,
                                        source_offset,
                                        capture_buffer,
                                        offset,
                                        copy_rows * hidden_dim,
                                    )
                                },
                            )?;
                        }
                    }
                }
                drop(x1_scope);
                if let Some(seed) = mtp_seed.as_deref_mut() {
                    self.run_resident_prefill_section(
                        &mut encode_context,
                        "mtp_seed",
                        |encoder, _owned| {
                            seed.encode_chunk(
                                self,
                                encoder,
                                &current_buffer,
                                chunk.start,
                                chunk.rows,
                            )
                        },
                    )?;
                }
                if let Some(final_output) = final_output
                    .as_ref()
                    .filter(|_| !last_row_only || chunk.start + chunk.rows == spec.seq)
                {
                    self.run_resident_prefill_section(
                        &mut encode_context,
                        "final_copy",
                        |encoder, _owned| {
                            self.encode_copy_with_offsets(
                                encoder,
                                &current_buffer,
                                if last_row_only {
                                    f32_byte_offset((chunk.rows - 1) * hidden_dim)?
                                } else {
                                    0
                                },
                                final_output,
                                if last_row_only { 0 } else { chunk_offset_bytes },
                                if last_row_only {
                                    hidden_dim
                                } else {
                                    chunk_hidden_len
                                },
                            )
                        },
                    )?;
                }
                // NOTE: under `--gpu-share` < 100, commit at each chunk boundary so the
                // duty cycle and other GPU clients get a preemption point every chunk
                // instead of after the whole prompt. Kernels, order and buffers are
                // unchanged; at share 100 this is one atomic load per chunk.
                if chunk_split_supported
                    && chunk.start + chunk.rows < spec.seq
                    && crate::runtime_flags::effective_gpu_share() < 100
                {
                    if let Some(guard) = encoder_guard.take() {
                        guard.end();
                    }
                    let done = encode_context.command_buffer;
                    crate::thermal_guard::commit(done)?;
                    done.wait_until_completed();
                    crate::metal_backend::duty_pause(done);
                    ensure_completed(done.status())?;
                    let next = self.queue.new_command_buffer();
                    let encoder = next.new_compute_command_encoder();
                    encoder_guard = Some(EncoderEndGuard::new(encoder));
                    encode_context.command_buffer = next;
                    encode_context.fallback_encoder = Some(encoder);
                    #[cfg(test)]
                    PREFILL_CHUNK_SPLITS.with(|splits| splits.set(splits.get() + 1));
                }
            }
            // Bounded layers: the final window goes into a buffer of its
            // own size, which the cache and its snapshots hold alone; the
            // working buffer (2 × window + chunk) dies with this prefill.
            for (cache, tail) in layer_cache_buffers.iter().zip(window_tails.iter_mut()) {
                let PrefillResidentLayerCacheBuffer::Full {
                    key,
                    value,
                    kv_dim,
                    bf16_store,
                    window: Some(window),
                    ..
                } = cache
                else {
                    continue;
                };
                let stored = spec.seq - window.base.get();
                if stored <= window.keep {
                    continue;
                }
                let from = checked_len(stored - window.keep, *kv_dim, "windowed K/V tail")?;
                let len = checked_len(window.keep, *kv_dim, "windowed K/V tail")?;
                let buffers = if *bf16_store {
                    [
                        self.uncached_bf16_buffer(len, "resident_window_k_bf16")?,
                        self.uncached_bf16_buffer(len, "resident_window_v_bf16")?,
                    ]
                } else {
                    [
                        self.uncached_f32_buffer(len, "resident_window_k")?,
                        self.uncached_f32_buffer(len, "resident_window_v")?,
                    ]
                };
                self.run_resident_prefill_section(
                    &mut encode_context,
                    "window_tail",
                    |encoder, _owned| {
                        for (source, target) in [(key, &buffers[0]), (value, &buffers[1])] {
                            self.encode_kv_copy(
                                encoder,
                                source,
                                from,
                                target,
                                0,
                                len,
                                *bf16_store,
                            )?;
                        }
                        Ok(())
                    },
                )?;
                *tail = Some((buffers, spec.seq - window.keep));
            }
            command_buffer = encode_context.command_buffer;
        }
        let final_output_used = final_output.is_some();
        let final_read_buffer = final_output.unwrap_or(current_buffer);
        let encode_elapsed = encode_started.map(|started| started.elapsed());
        let wait_elapsed = if profile_sections {
            None
        } else {
            if let Some(guard) = encoder_guard.take() {
                guard.end();
            }
            if let Some(timing) = kernel_timing.as_ref() {
                timing.encode_resolve(command_buffer)?;
            }
            let wait_started = trace.then(std::time::Instant::now);
            crate::thermal_guard::commit(command_buffer)?;
            command_buffer.wait_until_completed();
            crate::metal_backend::duty_pause(command_buffer);
            ensure_completed(command_buffer.status())?;
            if let Some(timing) = kernel_timing.as_ref() {
                if let Err(error) = timing.dump_report() {
                    stderrln!("gpu_timestamps report_error={error}");
                }
            }
            wait_started.map(|started| started.elapsed())
        };

        if let Some(seed) = mtp_seed {
            seed.complete();
        }

        let read_started = trace.then(std::time::Instant::now);
        let profile_read_started = profile_sections.then(std::time::Instant::now);
        let output = if !last_row_only
            && final_output_used
            && crate::runtime_flags::prefill_kv_shared_enabled()
        {
            // SAFETY: `final_output` is an `uncached_f32_buffer` owned by this
            // prefill, outside the scratch; its command buffer is finished and nothing
            // writes it anymore.
            #[expect(unsafe_code, reason = "frozen in-place view of the final hidden")]
            let rows = unsafe { SharedF32Rows::new(final_read_buffer, 0, hidden_len)? };
            PrefillKvRows::Shared(rows)
        } else if last_row_only {
            // The private scratch only publishes the last row; the possible MTP
            // seeding has already consumed the other rows.
            let last_row = if final_output_used {
                0
            } else {
                (rows - 1) % chunk_rows
            };
            PrefillKvRows::Owned(read_f32_buffer_at(
                &final_read_buffer,
                checked_len(last_row, hidden_dim, "resident prefill last row")?,
                hidden_dim,
            )?)
        } else {
            PrefillKvRows::Owned(read_f32_buffer(&final_read_buffer, hidden_len)?)
        };
        let captures = if capture_layer_ids.is_empty() {
            None
        } else {
            let count = capture_layer_ids.len();
            let cols = checked_len(count, hidden_dim, "resident prefill captured columns")?;
            let len = checked_len(
                count,
                capture_hidden_len,
                "resident prefill returned captures",
            )?;
            let mut out = vec![0.0_f32; len];
            if let Some(buffer) = capture_buffer {
                // One layer re-read at a time: the reordering
                // [n, kept, hidden] -> [kept, n * hidden] avoids the full intermediate
                // copy and one allocation per row.
                for slot in 0..count {
                    let slot_rows =
                        read_f32_buffer_at(&buffer, slot * capture_hidden_len, capture_hidden_len)?;
                    for row in 0..capture_range.len() {
                        let src = row * hidden_dim;
                        let dst = row * cols + slot * hidden_dim;
                        out[dst..dst + hidden_dim]
                            .copy_from_slice(&slot_rows[src..src + hidden_dim]);
                    }
                }
            }
            Some(PrefillCaptures {
                from: capture_range.start,
                hidden: Tensor::from_vec(vec![capture_range.len(), cols], out)?,
            })
        };
        let mut layer_caches = Vec::with_capacity(layer_cache_buffers.len());
        for (cache_buffer, tail) in layer_cache_buffers.into_iter().zip(window_tails) {
            match cache_buffer {
                PrefillResidentLayerCacheBuffer::Full {
                    key,
                    value,
                    kv_dim,
                    bf16_store,
                    window: Some(window),
                    ..
                } => {
                    // Bounded layer: only the window `[base, seq)` is
                    // returned, and replaces the segments of a prefix.
                    let ([key, value], base) = tail.unwrap_or(([key, value], window.base.get()));
                    let kv_len = checked_len(spec.seq - base, kv_dim, "returned windowed K/V")?;
                    let (key, value) = if crate::runtime_flags::prefill_kv_shared_enabled() {
                        shared_kv_rows(key, value, kv_len, bf16_store)?
                    } else if bf16_store {
                        (
                            PrefillKvRows::OwnedBf16(read_u16_buffer_at(&key, 0, kv_len)?),
                            PrefillKvRows::OwnedBf16(read_u16_buffer_at(&value, 0, kv_len)?),
                        )
                    } else {
                        (
                            PrefillKvRows::Owned(read_f32_buffer_at(&key, 0, kv_len)?),
                            PrefillKvRows::Owned(read_f32_buffer_at(&value, 0, kv_len)?),
                        )
                    };
                    layer_caches.push(PrefillResidentLayerCache::Full {
                        key,
                        value,
                        kv_dim,
                        placement: if start == 0 {
                            PrefillKvPlacement::Appended
                        } else {
                            PrefillKvPlacement::CopiedPrefix
                        },
                        base,
                    });
                }
                PrefillResidentLayerCacheBuffer::Full {
                    key,
                    value,
                    kv_dim,
                    bf16_store,
                    replaces_prefix,
                    in_place,
                    ..
                } => {
                    // Only the new positions go back to the CPU: the prefix
                    // is already there.
                    let kv_len = checked_len(rows, kv_dim, "resident prefill readback kv")?;
                    let kv_offset = checked_len(start, kv_dim, "resident prefill readback kv")?;
                    // Full prefill: the buffer, which nothing writes anymore, becomes
                    // the CPU storage of the K/V. Extension: it also carries the
                    // prefix, only the new rows are read back.
                    let mut placement = PrefillKvPlacement::Appended;
                    let (key, value) = if let Some(InPlaceReuse {
                        claim,
                        bf16_prefix: Some([key_prefix, value_prefix]),
                    }) = in_place
                        .as_ref()
                        .filter(|_| crate::runtime_flags::prefill_kv_shared_enabled())
                    {
                        // In-place bf16 extension: whole view `[0, seq)`
                        // derived from that of the prefix (same registry), which
                        // replaces the segments of the cache. While it lives,
                        // no other extension of the same prefix writes
                        // in place anymore.
                        let whole = checked_len(spec.seq, kv_dim, "resident prefill in-place kv")?;
                        placement = PrefillKvPlacement::ExtendedInPlace;
                        extended_kv_rows([key_prefix, value_prefix], claim, whole)?
                    } else if replaces_prefix {
                        // New buffer, copied prefix: whole view of the entire K/V.
                        placement = PrefillKvPlacement::CopiedPrefix;
                        shared_kv_rows(
                            key,
                            value,
                            checked_len(spec.seq, kv_dim, "resident prefill readback kv")?,
                            true,
                        )?
                    } else if start == 0 && crate::runtime_flags::prefill_kv_shared_enabled() {
                        shared_kv_rows(key, value, kv_len, bf16_store)?
                    } else if bf16_store {
                        // Owned rows, outside any view: re-read under the
                        // claim of an f32 in-place extension or one without
                        // shared views; a later extension of the same prefix
                        // may rewrite the reserve.
                        (
                            PrefillKvRows::OwnedBf16(read_u16_buffer_at(&key, kv_offset, kv_len)?),
                            PrefillKvRows::OwnedBf16(read_u16_buffer_at(
                                &value, kv_offset, kv_len,
                            )?),
                        )
                    } else {
                        (
                            PrefillKvRows::Owned(read_f32_buffer_at(&key, kv_offset, kv_len)?),
                            PrefillKvRows::Owned(read_f32_buffer_at(&value, kv_offset, kv_len)?),
                        )
                    };
                    // End of the read-back or publication: the reserve
                    // is returned.
                    // NOTE: the claim (here, or at drop on an error exit)
                    // does not outlive any GPU write because nothing separates
                    // `commit` from `wait_until_completed`: no `?` exit
                    // between the two. Moving the wait (asynchronous
                    // submission) would require waiting before any drop of the claim,
                    // like `AdoptedKv`.
                    drop(in_place);
                    layer_caches.push(PrefillResidentLayerCache::Full {
                        key,
                        value,
                        kv_dim,
                        placement,
                        base: 0,
                    });
                }
                PrefillResidentLayerCacheBuffer::Linear { state } => {
                    layer_caches.push(PrefillResidentLayerCache::Linear { state });
                }
            }
        }
        let read_elapsed = read_started.map(|started| started.elapsed());
        if let Some(started) = profile_read_started {
            section_profile.add("readback", started.elapsed().as_micros(), 0);
        }
        if let Some(total_started) = total_started {
            stderrln!(
                "prefill_resident profile encode_us={} wait_us={} read_us={} total_us={}",
                encode_elapsed.map_or(0, |elapsed| elapsed.as_micros()),
                wait_elapsed.map_or(0, |elapsed| elapsed.as_micros()),
                read_elapsed.map_or(0, |elapsed| elapsed.as_micros()),
                total_started.elapsed().as_micros()
            );
        }
        if let Some(profile_total_started) = profile_total_started {
            let conversion_shapes = take_prefill_f32_to_bf16_shapes();
            self.profile_f32_to_bf16_conversions(&mut section_profile, &conversion_shapes)?;
            stderrln!(
                "prefill_section_run seq={} layers={} total_wall_us={}",
                spec.seq,
                layers.len(),
                profile_total_started.elapsed().as_micros()
            );
            section_profile.dump();
        }
        Ok((output, layer_caches, captures))
    }

    /// Rows per chunk: the `rows` positions to compute are cut into
    /// equal chunks of at most `target` rows, if all the full attentions
    /// go through the offset Steel/NAX path; otherwise a single
    /// chunk.
    fn resident_prefill_chunk_rows(
        &self,
        layers: &[PrefillMoeLayer<'_>],
        rows: usize,
        target: usize,
    ) -> usize {
        // NOTE: the GPU timestamps cap at 8192 samples; a single
        // chunk keeps the per-layer profile readable.
        if target == 0
            || rows <= target
            || crate::runtime_flags::gpu_timestamps_enabled()
            || !self.prefill_resident_extend_supported(layers)
        {
            return rows;
        }
        let balanced = rows.div_ceil(rows.div_ceil(target));
        // A split imposed by a test keeps its chunks as they are.
        #[cfg(test)]
        if PREFILL_KV_LAYOUT_OVERRIDE.with(Cell::get).is_some() {
            return balanced;
        }
        // Chunks smaller than the alignment (split tests) stay
        // balanced: production aims for at least 512.
        let Some((align, tail)) =
            crate::runtime_flags::prefix_align().filter(|&(align, _)| target >= align)
        else {
            return balanced;
        };
        // Chunks that are multiples of the alignment and a last chunk of at least
        // `tail` rows: an aligned prefix taken back from the cache gets back the
        // boundaries and the kernels of the cold prefill.
        let mut chunk = balanced.next_multiple_of(align);
        while chunk < rows && !rows.is_multiple_of(chunk) && rows % chunk < tail {
            chunk += align;
        }
        chunk.min(rows)
    }

    fn resident_prefill_layer_shape<'a>(
        &self,
        layer: &PrefillMoeLayer<'a>,
        layer_index: usize,
        spec: PrefillAttentionSpec,
        hidden_dim: usize,
    ) -> Result<(usize, usize, PrefillResidentLayerShape<'a>)> {
        let layer_spec = layer.attention_spec;
        if layer_spec.seq != spec.seq
            || layer_spec.hidden_dim != hidden_dim
            || layer_spec.q_heads != spec.q_heads
            || layer_spec.eps != spec.eps
        {
            return Err(InferError::Dimension(format!(
                "resident prefill layer spec inconsistent {layer_index}: {layer_spec:?}"
            )));
        }
        let q_dim = checked_len(
            layer_spec.q_heads,
            layer_spec.head_dim,
            "resident prefill q_dim layer",
        )?;
        let kv_dim = checked_len(
            layer_spec.kv_heads,
            layer_spec.head_dim,
            "resident prefill kv_dim layer",
        )?;
        let shape = self.check_prefill_resident_layer_shapes(
            *layer,
            layer_index,
            hidden_dim,
            q_dim,
            kv_dim,
            layer_spec,
        )?;
        Ok((q_dim, kv_dim, shape))
    }

    #[inline]
    pub(super) fn run_resident_prefill_section<F>(
        &self,
        context: &mut ResidentPrefillEncodeContext<'_, '_>,
        label: &'static str,
        encode: F,
    ) -> Result<()>
    where
        F: FnOnce(&ComputeCommandEncoderRef, &mut Vec<Buffer>) -> Result<()>,
    {
        if context.profile_sections {
            self.run_prefill_profile_section(context.section_profile, label, encode)
        } else {
            time_prefill_pass(
                context.kernel_timing.as_mut(),
                context.command_buffer,
                context.fallback_encoder,
                label,
                |encoder| encode(encoder, context.owned_buffers),
            )
        }
    }

    #[inline]
    fn encode_resident_input_norm_phase(
        &self,
        context: &mut ResidentPrefillEncodeContext<'_, '_>,
        current_buffer: &BufferRef,
        input_norm_buffer: &BufferRef,
        normed_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        hidden_dim: usize,
    ) -> Result<()> {
        self.run_resident_prefill_section(context, "input_norm", |encoder, _owned| {
            self.encode_rms_norm_rows(
                encoder,
                current_buffer,
                input_norm_buffer,
                normed_buffer,
                spec.seq,
                hidden_dim,
                spec.eps,
            )
        })
    }

    #[inline]
    fn encode_resident_residual_phase(
        &self,
        context: &mut ResidentPrefillEncodeContext<'_, '_>,
        current_buffer: &BufferRef,
        attention_output_buffer: &BufferRef,
        post_norm_buffer: &BufferRef,
        attention_state_buffer: &BufferRef,
        post_normed_buffer: &BufferRef,
        post_norm_before_residual: bool,
        spec: PrefillAttentionSpec,
        hidden_dim: usize,
    ) -> Result<()> {
        self.run_resident_prefill_section(context, "o_postnorm", |encoder, owned| {
            if post_norm_before_residual {
                self.encode_rms_norm_rows(
                    encoder,
                    attention_output_buffer,
                    post_norm_buffer,
                    post_normed_buffer,
                    spec.seq,
                    hidden_dim,
                    spec.eps,
                )?;
                return self.encode_add_scaled(
                    encoder,
                    owned,
                    current_buffer,
                    post_normed_buffer,
                    attention_state_buffer,
                    1.0,
                    checked_len(spec.seq, hidden_dim, "resident Gemma attention state")?,
                );
            }
            self.encode_add_rms_norm_rows(
                encoder,
                current_buffer,
                attention_output_buffer,
                post_norm_buffer,
                attention_state_buffer,
                post_normed_buffer,
                spec.seq,
                hidden_dim,
                spec.eps,
            )
        })
    }

    #[inline]
    fn encode_resident_moe_tail_phase(
        &self,
        context: &mut ResidentPrefillEncodeContext<'_, '_>,
        tail: PrefillMoeTail<'_>,
        tail_shape: PrefillResidentTailShape,
        tail_scratch: PrefillResidentTailScratch,
        post_normed_buffer: &BufferRef,
        attention_state_buffer: &BufferRef,
        output_buffer: &BufferRef,
        spec: PrefillAttentionSpec,
        hidden_dim: usize,
        hidden_len: usize,
        layer_index: usize,
    ) -> Result<()> {
        match (tail, tail_shape, tail_scratch) {
            (
                PrefillMoeTail::Dense { .. },
                PrefillResidentTailShape::Dense(mlp),
                PrefillResidentTailScratch::Dense(scratch),
            ) => self.run_resident_prefill_section(context, "tail_dense", |encoder, owned| {
                self.encode_resident_dense_mlp(
                    encoder,
                    owned,
                    post_normed_buffer,
                    &mlp,
                    &scratch,
                    spec.seq,
                    hidden_dim,
                )?;
                self.encode_copy(encoder, attention_state_buffer, output_buffer, hidden_len)?;
                self.encode_accumulate_scaled(
                    encoder,
                    owned,
                    &scratch.down,
                    output_buffer,
                    1.0,
                    hidden_len,
                )
            }),
            (
                PrefillMoeTail::GemmaDense { .. },
                PrefillResidentTailShape::GemmaDense {
                    gate_proj,
                    up_proj,
                    down_proj,
                    pre_feedforward_norm,
                    post_feedforward_norm,
                    layer_scalar,
                    inter_dim,
                },
                PrefillResidentTailScratch::GemmaDense {
                    ffn_input,
                    gate,
                    up,
                    geglu,
                    down,
                    ffn_normed,
                },
            ) => {
                self.run_resident_prefill_section(context, "tail_gemma_dense", |encoder, owned| {
                    self.encode_gemma_dense_tail_rows(
                        encoder,
                        owned,
                        attention_state_buffer,
                        output_buffer,
                        spec.seq,
                        hidden_dim,
                        spec.eps,
                        &gate_proj,
                        &up_proj,
                        &down_proj,
                        &pre_feedforward_norm,
                        &post_feedforward_norm,
                        layer_scalar,
                        inter_dim,
                        &ffn_input,
                        &gate,
                        &up,
                        &geglu,
                        &down,
                        &ffn_normed,
                    )
                })
            }
            (
                PrefillMoeTail::GemmaParallel { top_k, .. },
                PrefillResidentTailShape::GemmaParallel {
                    dense_gate_proj,
                    dense_up_proj,
                    dense_down_proj,
                    pre_feedforward_norm,
                    post_feedforward_norm_1,
                    moe,
                    router_norm,
                    per_expert_scale,
                    pre_feedforward_norm_2,
                    post_feedforward_norm_2,
                    post_feedforward_norm,
                    layer_scalar,
                    dense_inter_dim,
                },
                PrefillResidentTailScratch::GemmaParallel {
                    dense_input,
                    dense_gate,
                    dense_up,
                    dense_geglu,
                    dense_down,
                    dense_out,
                    moe_input,
                    moe_out,
                    ffn_out,
                    ffn_normed,
                },
            ) => self.run_resident_prefill_section(
                context,
                "tail_gemma_parallel",
                |encoder, owned| {
                    self.encode_gemma_parallel_tail_rows(
                        encoder,
                        owned,
                        attention_state_buffer,
                        output_buffer,
                        spec.seq,
                        hidden_dim,
                        spec.eps,
                        &dense_gate_proj,
                        &dense_up_proj,
                        &dense_down_proj,
                        &pre_feedforward_norm,
                        &post_feedforward_norm_1,
                        &moe,
                        top_k,
                        router_norm
                            .as_ref()
                            .map(|(weight, eps)| (weight.as_ref(), *eps)),
                        per_expert_scale.as_ref().map(Buffer::as_ref),
                        &pre_feedforward_norm_2,
                        &post_feedforward_norm_2,
                        &post_feedforward_norm,
                        layer_scalar,
                        dense_inter_dim,
                        &dense_input,
                        &dense_gate,
                        &dense_up,
                        &dense_geglu,
                        &dense_down,
                        &dense_out,
                        &moe_input,
                        &moe_out,
                        &ffn_out,
                        &ffn_normed,
                    )
                },
            ),
            (
                PrefillMoeTail::Routed { router, top_k, .. },
                PrefillResidentTailShape::Routed {
                    expert_count,
                    stacked,
                    sigmoid_shared,
                },
                PrefillResidentTailScratch::Routed {
                    router: router_buffer,
                    indices: indices_buffer,
                    scores: scores_buffer,
                    gate: gate_buffer,
                    up: up_buffer,
                    hidden: hidden_buffer,
                    down: down_buffer,
                    sigmoid_shared: sigmoid_shared_scratch,
                },
            ) => {
                let total_topk = checked_len(spec.seq, top_k, "resident topk total")?;
                let inter_dim = stacked.gate.out_dim;
                // flint (shared expert without gate) routes with sigmoid; Qwen with softmax.
                let router_score = if sigmoid_shared.is_some() {
                    crate::RouterScore::Sigmoid
                } else {
                    crate::RouterScore::Softmax
                };
                // Routed coop switch, default ON (see `moe_routed_coop_prefill_enabled`,
                // bf16 near-tie policy); flint has its own dedicated kill-switch. Falls back to
                // qmv gather if quantization or the MPP pipelines are missing. The
                // router is only resolved in the coop branch.
                let eligible = moe_routed_coop_prefill_enabled()
                    && (sigmoid_shared.is_none() || flint_moe_coop_enabled())
                    && MetalMoeRoutedWeights::stacked_coop_compatible(&stacked);
                let coop = eligible && self.routed_coop_pipelines_ready(&stacked);
                #[cfg(test)]
                if eligible {
                    ROUTED_COOP_TRACE.with(|trace| {
                        let (ran, fallback) = trace.get();
                        trace.set(if coop {
                            (ran + 1, fallback)
                        } else {
                            (ran, fallback + 1)
                        });
                    });
                }
                if coop {
                    let weights = MetalMoeRoutedWeights {
                        router: self.resolve_linear_weight_buffers(
                            router.weight(),
                            "resident_moe_router",
                        )?,
                        stacked,
                    };
                    self.run_resident_prefill_section(
                        context,
                        "moe_routed_coop",
                        |encoder, owned| {
                            self.encode_moe_routed_rows_coop(
                                encoder,
                                owned,
                                post_normed_buffer,
                                Some(attention_state_buffer),
                                output_buffer,
                                &router_buffer,
                                &indices_buffer,
                                &scores_buffer,
                                &down_buffer,
                                spec.seq,
                                hidden_dim,
                                &weights,
                                top_k,
                                router_score,
                            )
                        },
                    )?;
                } else {
                    self.run_resident_prefill_section(context, "router_topk", |encoder, owned| {
                        self.encode_matmul_weight(
                            encoder,
                            owned,
                            post_normed_buffer,
                            spec.seq,
                            hidden_dim,
                            router.weight(),
                            &router_buffer,
                        )?;
                        match router_score {
                            crate::RouterScore::Sigmoid => self.encode_topk_sigmoid_rows(
                                encoder,
                                &router_buffer,
                                &indices_buffer,
                                &scores_buffer,
                                spec.seq,
                                expert_count,
                                top_k,
                            ),
                            crate::RouterScore::Softmax => self.encode_topk_softmax_rows(
                                encoder,
                                &router_buffer,
                                &indices_buffer,
                                &scores_buffer,
                                spec.seq,
                                expert_count,
                                top_k,
                            ),
                        }
                    })?;
                    self.run_resident_prefill_section(context, "moe_gate_up", |encoder, owned| {
                        if !self.encode_gather_gate_up_swiglu(
                            encoder,
                            owned,
                            post_normed_buffer,
                            spec.seq,
                            &stacked.gate,
                            &stacked.up,
                            &indices_buffer,
                            total_topk,
                            &hidden_buffer,
                        )? {
                            self.encode_gather_matmul(
                                encoder,
                                owned,
                                post_normed_buffer,
                                spec.seq,
                                &stacked.gate,
                                &indices_buffer,
                                total_topk,
                                &gate_buffer,
                            )?;
                            self.encode_gather_matmul(
                                encoder,
                                owned,
                                post_normed_buffer,
                                spec.seq,
                                &stacked.up,
                                &indices_buffer,
                                total_topk,
                                &up_buffer,
                            )?;
                            self.encode_swiglu(
                                encoder,
                                owned,
                                &gate_buffer,
                                &up_buffer,
                                &hidden_buffer,
                                checked_len(total_topk, inter_dim, "resident swiglu")?,
                            )?;
                        }
                        Ok(())
                    })?;
                    self.run_resident_prefill_section(context, "moe_down", |encoder, owned| {
                        self.encode_gather_matmul(
                            encoder,
                            owned,
                            &hidden_buffer,
                            total_topk,
                            &stacked.down,
                            &indices_buffer,
                            total_topk,
                            &down_buffer,
                        )
                    })?;
                    self.run_resident_prefill_section(
                        context,
                        "moe_weighted_sum",
                        |encoder, owned| {
                            self.encode_weighted_sum_add_grouped_topk(
                                encoder,
                                owned,
                                &down_buffer,
                                &scores_buffer,
                                attention_state_buffer,
                                output_buffer,
                                spec.seq,
                                top_k,
                                hidden_dim,
                            )
                        },
                    )?;
                }
                #[cfg(test)]
                if ROUTER_CAPTURE.with(|capture| capture.borrow().is_some()) {
                    let logits_len = checked_len(spec.seq, expert_count, "router capture")?;
                    let logits = self.uncached_f32_buffer(logits_len, "router_logits_capture")?;
                    let indices = self.uncached_u32_buffer(total_topk, "router_indices_capture")?;
                    self.run_resident_prefill_section(context, "router_capture", |encoder, _| {
                        self.encode_copy(encoder, &router_buffer, &logits, logits_len)?;
                        // Half-word copy: small u32 values would be
                        // denormal f32, which an f32 copy might flatten.
                        self.encode_copy_u16(encoder, &indices_buffer, &indices, 2 * total_topk)
                    })?;
                    ROUTER_CAPTURE.with(|capture| {
                        if let Some(layers) = capture.borrow_mut().as_mut() {
                            layers.push(RouterCaptureBuffers {
                                logits,
                                logits_len,
                                indices,
                                indices_len: total_topk,
                            });
                        }
                    });
                }
                match (sigmoid_shared, sigmoid_shared_scratch) {
                    (None, None) => Ok(()),
                    // Flint shared expert, without gate: added as is to the stream
                    // that already carries residual and routed experts (both paths
                    // write `output = residual + Σ scores·down`).
                    (Some(mlp), Some(scratch)) => self.run_resident_prefill_section(
                        context,
                        "moe_shared_ungated",
                        |encoder, owned| {
                            self.encode_resident_dense_mlp(
                                encoder,
                                owned,
                                post_normed_buffer,
                                &mlp,
                                &scratch,
                                spec.seq,
                                hidden_dim,
                            )?;
                            self.encode_accumulate_scaled(
                                encoder,
                                owned,
                                &scratch.down,
                                output_buffer,
                                1.0,
                                hidden_len,
                            )
                        },
                    ),
                    _ => Err(InferError::Dimension(format!(
                        "resident prefill shared sigmoid expert inconsistent layer {layer_index}"
                    ))),
                }
            }
            (
                PrefillMoeTail::Shared { top_k, .. },
                PrefillResidentTailShape::Shared { weights },
                PrefillResidentTailScratch::Shared,
            ) => {
                if moe_coop_enabled() && weights.coop_compatible() {
                    self.run_resident_prefill_section(
                        context,
                        "moe_shared_coop",
                        |encoder, owned| {
                            self.encode_moe_shared_rows_coop(
                                encoder,
                                owned,
                                post_normed_buffer,
                                Some(attention_state_buffer),
                                output_buffer,
                                spec.seq,
                                hidden_dim,
                                &weights,
                                top_k,
                                false,
                                false,
                                None,
                                #[cfg(feature = "devtools")]
                                None,
                            )
                        },
                    )
                } else {
                    self.run_resident_prefill_section(
                        context,
                        "moe_shared_rows",
                        |encoder, owned| {
                            self.encode_moe_shared_buffers_rows(
                                encoder,
                                owned,
                                post_normed_buffer,
                                Some(attention_state_buffer),
                                output_buffer,
                                spec.seq,
                                hidden_dim,
                                &weights,
                                top_k,
                                None,
                            )
                        },
                    )
                }
            }
            _ => Err(InferError::Dimension(format!(
                "resident prefill MoE tail inconsistent layer {layer_index}"
            ))),
        }
    }
}

impl MetalExecutor {
    /// Dense SwiGLU MLP of `seq` rows `input` into `scratch.down`, fused
    /// or not depending on the allocated scratch.
    #[expect(
        clippy::too_many_arguments,
        reason = "resident dense MLP: buffers, weights and dimensions stay explicit"
    )]
    fn encode_resident_dense_mlp(
        &self,
        encoder: &ComputeCommandEncoderRef,
        owned: &mut Vec<Buffer>,
        input: &BufferRef,
        mlp: &PrefillResidentDenseMlp,
        scratch: &PrefillResidentDenseScratch,
        seq: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        let inter_dim = mlp.inter_dim;
        let Some((gate, up, hidden)) = &scratch.unfused else {
            return self.encode_fused_dense_mlp(
                encoder,
                input,
                seq,
                hidden_dim,
                &mlp.gate_proj,
                &mlp.up_proj,
                &mlp.down_proj,
                inter_dim,
                &scratch.down,
            );
        };
        let gate_dim = self.encode_matmul_weight_buffers(
            encoder,
            input,
            seq,
            hidden_dim,
            &mlp.gate_proj,
            gate,
            false,
        )?;
        let up_dim = self.encode_matmul_weight_buffers(
            encoder,
            input,
            seq,
            hidden_dim,
            &mlp.up_proj,
            up,
            false,
        )?;
        if gate_dim != inter_dim || up_dim != inter_dim {
            return Err(InferError::Dimension(format!(
                "resident prefill dense gate/up output gate={gate_dim} up={up_dim}, expected {inter_dim}"
            )));
        }
        let inter_len = checked_len(seq, inter_dim, "resident dense inter")?;
        self.encode_swiglu(encoder, owned, gate, up, hidden, inter_len)?;
        let down_dim = self.encode_matmul_weight_buffers(
            encoder,
            hidden,
            seq,
            inter_dim,
            &mlp.down_proj,
            &scratch.down,
            false,
        )?;
        if down_dim != hidden_dim {
            return Err(InferError::Dimension(format!(
                "resident prefill dense down outputs {down_dim}, expected {hidden_dim}"
            )));
        }
        Ok(())
    }
}

/// Whole views `[0, whole)` derived from the K and V `prefix` views of an
/// in-place bf16 extension, under the `claim` revalidated after them.
#[expect(unsafe_code, reason = "publication of the in-place extension")]
fn extended_kv_rows(
    [key, value]: [&SharedBf16Rows; 2],
    claim: &InPlaceClaim,
    whole: usize,
) -> Result<(PrefillKvRows, PrefillKvRows)> {
    // SAFETY: rows `[start, whole)` were written by this prefill under
    // `claim`, taken then revalidated after `key` and `value` (`prefix_kv_in_place`),
    // and its command buffer is finished; nothing writes them anymore.
    unsafe {
        Ok((
            PrefillKvRows::SharedBf16(key.extended(claim, whole)?),
            PrefillKvRows::SharedBf16(value.extended(claim, whole)?),
        ))
    }
}

impl MetalExecutor {
    /// GPU copy of `len` K/V elements (f32, or bf16 if `bf16`) from `source`
    /// starting at element `from` to `target` starting at `to`: tail
    /// of a bounded window (compaction between chunks, publication).
    #[expect(
        clippy::too_many_arguments,
        reason = "Metal copy: buffers, offsets, length and format explicit"
    )]
    pub(super) fn encode_kv_copy(
        &self,
        encoder: &ComputeCommandEncoderRef,
        source: &BufferRef,
        from: usize,
        target: &BufferRef,
        to: usize,
        len: usize,
        bf16: bool,
    ) -> Result<()> {
        if bf16 {
            self.encode_copy_u16_with_offsets(
                encoder,
                source,
                byte_len::<u16>(from)?,
                target,
                byte_len::<u16>(to)?,
                len,
            )
        } else {
            self.encode_copy_with_offsets(
                encoder,
                source,
                byte_len::<f32>(from)?,
                target,
                byte_len::<f32>(to)?,
                len,
            )
        }
    }
}

/// Hands the K/V buffers of a finished prefill back as shared views.
#[expect(
    unsafe_code,
    reason = "the K/V buffers of the prefill go to the CPU cache read-only"
)]
fn shared_kv_rows(
    key: metal::Buffer,
    value: metal::Buffer,
    kv_len: usize,
    bf16: bool,
) -> Result<(PrefillKvRows, PrefillKvRows)> {
    // SAFETY: new `uncached_f32_buffer` or `uncached_bf16_buffer` buffers,
    // owned by this prefill and outside scratch: no other view exists
    // (first view, registry created here), its command buffer is finished and
    // the caller yields them. Only the rows beyond any live view
    // will still be written, under a revalidated claim (`prefix_kv_in_place`,
    // adoption by the arena).
    unsafe {
        Ok(if bf16 {
            (
                PrefillKvRows::SharedBf16(SharedBf16Rows::new(key, 0, kv_len)?),
                PrefillKvRows::SharedBf16(SharedBf16Rows::new(value, 0, kv_len)?),
            )
        } else {
            (
                PrefillKvRows::Shared(SharedF32Rows::new(key, 0, kv_len)?),
                PrefillKvRows::Shared(SharedF32Rows::new(value, 0, kv_len)?),
            )
        })
    }
}

/// True if every layer carries the dense Qwen tail with bf16 weights: a
/// quantized model (residual bf16 tensors), Gemma or MoE keeps the hi + lo GEMM.
fn all_dense_bf16_qwen_tails(layers: &[PrefillMoeLayer<'_>]) -> bool {
    !layers.is_empty()
        && layers.iter().all(|layer| {
            matches!(
                layer.tail,
                PrefillMoeTail::Dense { gate_proj, up_proj, down_proj }
                    if [gate_proj, up_proj, down_proj]
                        .iter()
                        .all(|linear| matches!(linear.weight(), crate::LinearWeight::DenseBf16(_)))
            )
        })
}

#[cfg(test)]
mod capture_tests {
    use super::*;

    #[test]
    fn resident_capture_tail_ranges_cpu() {
        // The last chunk may be short; all offsets stay local.
        for (start, seq, keep, chunk, kept, copy) in [
            (0, 19, 30, 0..7, 0..19, Some((0, 0, 7))),
            (0, 19, 19, 14..19, 0..19, Some((0, 14, 5))),
            (0, 19, 2, 14..19, 17..19, Some((3, 0, 2))),
            (0, 19, 8, 0..7, 11..19, None),
            (0, 19, 8, 7..14, 11..19, Some((4, 0, 3))),
            (0, 19, 8, 14..19, 11..19, Some((0, 3, 5))),
            (0, 19, usize::MAX, 7..14, 0..19, Some((0, 7, 7))),
            (3, 19, 9, 3..11, 10..19, Some((7, 0, 1))),
            (3, 19, 9, 11..19, 10..19, Some((0, 1, 8))),
            (15, 19, 8, 15..19, 15..19, Some((0, 0, 4))),
            (15, 19, usize::MAX, 15..19, 15..19, Some((0, 0, 4))),
            (0, 19, 0, 14..19, 19..19, None),
        ] {
            assert_eq!(
                resident_capture_range(start, seq, keep, chunk),
                (kept, copy)
            );
        }
    }
}
