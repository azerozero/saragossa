//! Prefill-only views of original u8 weights. Expanded decode weights stay intact.
use super::*;

#[derive(Clone)]
pub(super) struct Resident {
    // Keep the resident allocation alive so its address cannot become a stale key.
    pub(super) _source: Buffer,
    // Affine aliases borrow resident storage; expanded projections own a small
    // original-u8 copy here. Mixed concatenations dispatch one GEMM per segment.
    pub(super) segments: Vec<MetalLinearWeightBuffers>,
    // Logical concatenation row, used only by the independent wiring check.
    #[cfg(test)]
    pub(super) row: usize,
}

/// Validate the actual dispatched view, including its byte offsets. The
/// logical concatenation row must never be added to these offsets again.
fn validate(weight: &MetalLinearWeightBuffers) -> Result<()> {
    let MetalLinearWeightBuffers::AffineQuantized {
        packed,
        packed_offset,
        scales,
        scales_offset,
        biases,
        biases_offset,
        out_dim: n,
        in_dim: k,
        packed_cols,
        group_size: gs,
        bits,
        groups,
    } = weight
    else {
        return Err(InferError::Config(
            "dense-exact requires resident affine u8 buffers".into(),
        ));
    };
    if *bits != 8
        || !matches!(*gs, 64 | 128)
        || *n == 0
        || *k == 0
        || *k > 8192
        || !k.is_multiple_of(*gs)
        || *packed_cols != k / 4
        || *groups != k / gs
    {
        return Err(InferError::Dimension(
            "dense-exact requires u8 gs64/128, K<=8192".into(),
        ));
    }
    let cells = checked_len(*n, *k, "dense-exact weights")?;
    let metadata = checked_len(cells / gs, 2, "dense-exact metadata")?;
    for (buffer, offset, bytes, alignment) in [
        (packed, *packed_offset, cells, 16),
        (scales, *scales_offset, metadata, 2),
        (biases, *biases_offset, metadata, 2),
    ] {
        if !offset.is_multiple_of(alignment)
            || offset
                .checked_add(bytes as u64)
                .is_none_or(|end| end > buffer.length())
        {
            return Err(InferError::Dimension(
                "dense-exact resident range/alignment mismatch".into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn kernel(gs: usize, k: usize, core: bool) -> Result<&'static str> {
    match (gs, k.is_multiple_of(128), core) {
        (64, false, false) => Ok("gemm_nax_w8a8_exact_g64_gs64_bk64"),
        (64, false, true) => Ok("gemm_nax_w8a8_exact_g64_gs64_bk64_core"),
        (64, true, false) => Ok("gemm_nax_w8a8_exact_g64_gs64_bk128"),
        (64, true, true) => Ok("gemm_nax_w8a8_exact_g64_gs64_bk128_core"),
        (128, true, false) => Ok("gemm_nax_w8a8_exact_g64_gs128_bk128"),
        (128, true, true) => Ok("gemm_nax_w8a8_exact_g64_gs128_bk128_core"),
        _ => Err(InferError::Dimension(
            "unsupported dense-exact group/tile".into(),
        )),
    }
}

/// Each source chooses its own supported group kernel; aliases may span them.
fn source_layout(sources: &[AffineQuantizedTensor]) -> Result<(usize, usize)> {
    let first = sources
        .first()
        .ok_or_else(|| InferError::Dimension("dense-exact has no sources".into()))?;
    let [_, width] = first.shape() else {
        return Err(InferError::Dimension(
            "dense-exact source must be a matrix".into(),
        ));
    };
    let mut rows = 0_usize;
    for source in sources {
        let [n, k] = source.shape() else {
            return Err(InferError::Dimension(
                "dense-exact source must be a matrix".into(),
            ));
        };
        if source.bits() != 8
            || *n == 0
            || *k == 0
            || *k > 8192
            || !matches!(source.group_size(), 64 | 128)
            || !k.is_multiple_of(source.group_size())
            || k != width
        {
            return Err(InferError::Dimension(
                "dense-exact concatenation format mismatch".into(),
            ));
        }
        kernel(source.group_size(), *k, false)?;
        rows = rows
            .checked_add(*n)
            .ok_or_else(|| InferError::Dimension("dense-exact rows overflow".into()))?;
    }
    Ok((*width, rows))
}

impl MetalExecutor {
    pub(super) fn prepare_qwen4_dense_exact(
        &self,
        sources: &[AffineQuantizedTensor],
        aliases: &[(&MetalLinearWeightBuffers, usize)],
    ) -> Result<()> {
        if aliases.is_empty() {
            return Ok(());
        }
        let (width, rows) = source_layout(sources)?;
        for &(target, row) in aliases {
            let (_, _, n, k) = linear_key(target)?;
            if n == 0 || k != width || row.checked_add(n).is_none_or(|end| end > rows) {
                return Err(InferError::Dimension(
                    "dense-exact alias shape mismatch".into(),
                ));
            }
            if let MetalLinearWeightBuffers::AffineQuantized { group_size, .. } = target {
                validate(target)?;
                let mut start = 0;
                for source in sources {
                    let end = start + source.shape()[0];
                    if row < end && start < row + n && *group_size != source.group_size() {
                        return Err(InferError::Dimension(
                            "dense-exact alias group mismatch".into(),
                        ));
                    }
                    start = end;
                }
            }
        }
        // Prefer an existing affine alias for each original projection. Only
        // b/a and shared_expert_gate lack one in the flag-off loading path.
        let mut original = Vec::with_capacity(sources.len());
        let mut row = 0;
        let mut bytes = 0_usize;
        for source in sources {
            let n = source.shape()[0];
            let mut resident = None;
            for &(target, start) in aliases {
                if let MetalLinearWeightBuffers::AffineQuantized {
                    out_dim,
                    group_size,
                    ..
                } = target
                {
                    if *group_size == source.group_size()
                        && start <= row
                        && row + n <= start + out_dim
                    {
                        resident = Some(resident_rows(target, row - start, n)?);
                        break;
                    }
                }
            }
            let weight = match resident {
                Some(weight) => weight,
                None => {
                    let weight = self.upload_dense_exact_source(source)?;
                    let cells = checked_len(n, width, "dense-exact copy cells")?;
                    let metadata =
                        checked_len(cells / source.group_size(), 4, "dense-exact copy metadata")?;
                    bytes = bytes
                        .checked_add(cells)
                        .and_then(|v| v.checked_add(metadata))
                        .ok_or_else(|| {
                            InferError::Dimension("dense-exact copy bytes overflow".into())
                        })?;
                    weight
                }
            };
            original.push((weight, row));
            row += n;
        }
        let mut entries = Vec::with_capacity(aliases.len());
        for &(target, row) in aliases {
            let (id, source, n, _) = linear_key(target)?;
            let segments = if matches!(target, MetalLinearWeightBuffers::AffineQuantized { .. }) {
                vec![target.clone()]
            } else {
                let mut segments = Vec::new();
                for (weight, start) in &original {
                    let (_, _, count, _) = linear_key(weight)?;
                    let lo = row.max(*start);
                    let hi = (row + n).min(start + count);
                    if lo < hi {
                        segments.push(resident_rows(weight, lo - start, hi - lo)?);
                    }
                }
                segments
            };
            // Preflight the actual dispatched segments: a concatenation can
            // contain both gs64 and gs128, with different BK requirements.
            for segment in &segments {
                if let MetalLinearWeightBuffers::AffineQuantized {
                    group_size, in_dim, ..
                } = segment
                {
                    self.preflight_qwen4_int8(
                        mode(),
                        preflight::Target::Dense {
                            group_size: *group_size,
                            k: *in_dim,
                        },
                    )?;
                }
            }
            // Sink replays the original alias, not the int8 segments. In
            // particular, an expanded f32 concatenation has no exact-NA replay.
            self.preflight_qwen4_sink_replay(mode(), target)?;
            entries.push((
                id,
                Resident {
                    _source: source,
                    segments,
                    #[cfg(test)]
                    row,
                },
            ));
        }
        let mut cache = self
            .na_int8_weights
            .lock()
            .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?;
        cache.dense_bytes = cache
            .dense_bytes
            .checked_add(bytes)
            .ok_or_else(|| InferError::Dimension("dense-exact cache bytes overflow".into()))?;
        cache.dense_exact.extend(entries);
        Ok(())
    }

    fn upload_dense_exact_source(
        &self,
        source: &AffineQuantizedTensor,
    ) -> Result<MetalLinearWeightBuffers> {
        let metadata = |values: &[f32]| -> Result<Vec<u16>> {
            values
                .iter()
                .map(|value| {
                    let bits = value.to_bits();
                    if bits & 0xffff != 0 {
                        return Err(InferError::Config(
                            "dense-exact requires original bf16 metadata".into(),
                        ));
                    }
                    Ok((bits >> 16) as u16)
                })
                .collect()
        };
        let n = source.shape()[0];
        let k = source.shape()[1];
        let weight = MetalLinearWeightBuffers::AffineQuantized {
            packed: self.int8_upload(source.packed_data())?,
            packed_offset: 0,
            scales: self.int8_upload(&metadata(&source.scales_f32())?)?,
            scales_offset: 0,
            biases: self.int8_upload(&metadata(&source.biases_f32())?)?,
            biases_offset: 0,
            out_dim: n,
            in_dim: k,
            packed_cols: k / 4,
            group_size: source.group_size(),
            bits: source.bits(),
            groups: k / source.group_size(),
        };
        validate(&weight)?;
        Ok(weight)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dense GEMM buffers, dimensions and original dispatch preference"
    )]
    pub(super) fn encode_qwen4_dense_exact(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        m: usize,
        k: usize,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        prefer_fast_affine: bool,
    ) -> Result<Option<usize>> {
        if !matches!(
            weight,
            MetalLinearWeightBuffers::AffineQuantized { .. }
                | MetalLinearWeightBuffers::Dense { .. }
        ) {
            return Ok(None);
        }
        let (id, _, n, in_dim) = linear_key(weight)?;
        let view = self
            .na_int8_weights
            .lock()
            .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?
            .dense_exact
            .get(&id)
            .cloned();
        let Some(view) = view else {
            return Ok(None);
        };
        if k != in_dim {
            return Err(InferError::Dimension(
                "dense-exact input width mismatch".into(),
            ));
        }
        for (buffer, cols) in [(input, k), (output, n)] {
            let bytes = checked_len(
                checked_len(m, cols, "dense-exact cells")?,
                4,
                "dense-exact bytes",
            )?;
            if buffer.length() < bytes as u64 {
                return Err(InferError::Dimension(
                    "short dense-exact input/output buffer".into(),
                ));
            }
        }
        let sink = self.qwen4_sink_mask(encoder, input, m, k, "int8_dense_sink_mask")?;
        self.record_qwen4_sink_dense(weight, m, sink.as_deref())?;
        let a = self.int8_activations(encoder, input, m, k, None)?;
        let mut column = 0;
        for segment in &view.segments {
            validate(segment)?;
            let MetalLinearWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                scales,
                scales_offset,
                biases,
                biases_offset,
                out_dim: count,
                group_size,
                ..
            } = segment
            else {
                return Err(InferError::Config("non-affine dense-exact segment".into()));
            };
            let name = kernel(*group_size, k, false)?;
            let p = self.na_int8_pipeline(name)?;
            encoder.set_compute_pipeline_state(&p);
            for (slot, (buffer, offset)) in [
                (&*a.q, 0),
                (&**packed, *packed_offset),
                (&**scales, *scales_offset),
                (&**scales, *scales_offset),
                (&**biases, *biases_offset),
                (&*a.scales, 0),
                (&*a.sums, 0),
                (
                    output,
                    checked_len(column, 4, "dense-exact output column")? as u64,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                encoder.set_buffer(slot as u64, Some(buffer), offset);
            }
            set_u32_bytes(
                encoder,
                8,
                &[
                    checked_u32(m, "dense-exact M")?,
                    checked_u32(*count, "dense-exact N")?,
                    checked_u32(k, "dense-exact K")?,
                    checked_u32(n, "dense-exact output stride")?,
                ],
                "dense-exact dimensions",
            )?;
            encoder.set_buffer(9, Some(output), 0);
            trace_dispatch_path(name, m, *count, k);
            profile_dispatch();
            encoder.dispatch_thread_groups(
                MTLSize::new(count.div_ceil(128) as u64, m.div_ceil(64) as u64, 1),
                MTLSize::new(256, 1, 1),
            );
            memory_barrier_buffers(encoder);
            column += count;
        }
        #[cfg(test)]
        wiring::dense(
            self,
            encoder,
            input,
            output,
            weight,
            m,
            (view.row, n, k),
            sink.as_deref(),
        )?;
        if let Some(mask) = sink {
            let original = self.private_f32_buffer(
                checked_len(m, n, "sink dense output")?,
                "int8_dense_sink_original",
            )?;
            sink::without_int8(|| {
                self.encode_matmul_weight_buffers(
                    encoder,
                    input,
                    m,
                    k,
                    weight,
                    &original,
                    prefer_fast_affine,
                )
            })?;
            self.encode_qwen4_sink_select(encoder, &mask, &original, output, m, n)?;
        }
        Ok(Some(n))
    }
}

fn resident_rows(
    weight: &MetalLinearWeightBuffers,
    row: usize,
    n: usize,
) -> Result<MetalLinearWeightBuffers> {
    validate(weight)?;
    let MetalLinearWeightBuffers::AffineQuantized {
        packed_offset,
        scales_offset,
        biases_offset,
        out_dim,
        in_dim,
        groups,
        ..
    } = weight
    else {
        return Err(InferError::Config(
            "dense-exact alias requires affine storage".into(),
        ));
    };
    if n == 0 || row.checked_add(n).is_none_or(|end| end > *out_dim) {
        return Err(InferError::Dimension(
            "dense-exact alias exceeds resident rows".into(),
        ));
    }
    let packed_row = checked_len(row, *in_dim, "dense-exact packed row")? as u64;
    let meta_row = checked_len(
        checked_len(row, *groups, "dense-exact metadata row")?,
        2,
        "dense-exact metadata offset",
    )? as u64;
    let offset = |base: u64, bytes: u64| {
        base.checked_add(bytes)
            .ok_or_else(|| InferError::Dimension("dense-exact alias offset overflow".into()))
    };
    let mut alias = weight.clone();
    if let MetalLinearWeightBuffers::AffineQuantized {
        packed_offset: p,
        scales_offset: s,
        biases_offset: b,
        out_dim: rows,
        ..
    } = &mut alias
    {
        *p = offset(*packed_offset, packed_row)?;
        *s = offset(*scales_offset, meta_row)?;
        *b = offset(*biases_offset, meta_row)?;
        *rows = n;
    }
    Ok(alias)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_dense_exact_source_layout_accepts_mixed_groups() -> Result<()> {
        let sources = [(64, 128), (48, 128), (32, 64), (32, 64)]
            .into_iter()
            .enumerate()
            .map(|(i, (n, gs))| super::super::tests::weight(n, 256, 8, gs, i as u32))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(source_layout(&sources)?, (256, 176));
        assert_ne!(kernel(64, 256, false)?, kernel(128, 256, false)?);
        Ok(())
    }
}
