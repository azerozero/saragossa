//! Flash-Next int8 copies and row-prefill dispatch. Dense-replace owns its
//! int8 weights directly; the other modes retain the original decode weights.
use super::na_int8::{convert_u4_gs64_to_w4a8, convert_u8_to_w8a8};
use super::*;
use crate::runtime_flags::qwen4_int8::{mode, PrefillInt8};

mod dense_exact;
mod preflight;
mod scratch;
pub(crate) mod sink;
pub(crate) use scratch::with_routed_capacity;

thread_local! {
    static PREFILL: Cell<PrefillInt8> = const { Cell::new(PrefillInt8::Off) };
}

pub(crate) fn with_prefill<R>(run: impl FnOnce() -> R) -> R {
    struct Restore(PrefillInt8);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFILL.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(PREFILL.with(|v| v.replace(mode())));
    run()
}

pub(crate) fn dense_enabled() -> bool {
    PREFILL.with(|v| v.get().dense())
}
pub(crate) fn moe_enabled() -> bool {
    PREFILL.with(|v| v.get().moe())
}

type Key = (usize, u64);
type DenseKey = (usize, u64, usize, usize);
fn key(buffer: &BufferRef, offset: u64) -> Key {
    (buffer.as_ptr() as usize, offset)
}
fn linear_key(weight: &MetalLinearWeightBuffers) -> Result<(DenseKey, Buffer, usize, usize)> {
    match weight {
        MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            out_dim,
            in_dim,
            ..
        } => Ok((
            (packed.as_ptr() as usize, *packed_offset, *out_dim, *in_dim),
            packed.clone(),
            *out_dim,
            *in_dim,
        )),
        MetalLinearWeightBuffers::Dense {
            rhs,
            out_dim,
            in_dim,
            ..
        } => Ok((
            (rhs.as_ptr() as usize, 0, *out_dim, *in_dim),
            rhs.clone(),
            *out_dim,
            *in_dim,
        )),
        _ => Err(InferError::Config(
            "int8 prefill expects affine or f32 source weights".into(),
        )),
    }
}

#[derive(Clone)]
struct DenseCopy {
    // Retaining the source prevents address reuse from matching a stale key.
    _source: Option<Buffer>,
    values: Buffer,
    scales: Buffer,
    row: usize,
    n: usize,
    k: usize,
}
#[derive(Clone)]
struct MoeCopy {
    _source: Buffer,
    kg: Buffer,
    scales: Buffer,
}
#[derive(Default)]
pub(super) struct Int8Weights {
    dense: HashMap<DenseKey, DenseCopy>,
    moe: HashMap<Key, MoeCopy>,
    dense_exact: HashMap<DenseKey, dense_exact::Resident>,
    sink_names: HashMap<DenseKey, String>,
    dense_bytes: usize,
    moe_bytes: usize,
    replaced_bytes: usize,
    replacement_bytes: usize,
}

fn conversion(error: super::na_int8::Int8Error) -> InferError {
    InferError::Config(format!("int8 prefill conversion: {error}"))
}

/// The loader owns immutable shared weights and has not submitted inference.
#[expect(
    unsafe_code,
    reason = "Validated immutable shared Metal weight read at load"
)]
fn read_shared<T: bytemuck::Pod>(buffer: &BufferRef, offset: u64, len: usize) -> Result<Vec<T>> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| InferError::Dimension("int8 weight bytes overflow".into()))?;
    if buffer.storage_mode() == metal::MTLStorageMode::Private
        || offset
            .checked_add(bytes as u64)
            .is_none_or(|end| end > buffer.length())
        || !(buffer.contents() as usize).is_multiple_of(std::mem::align_of::<T>())
        || !(offset as usize).is_multiple_of(std::mem::align_of::<T>())
        || buffer.contents().is_null()
    {
        return Err(InferError::Metal(
            "int8 conversion needs an aligned shared weight range".into(),
        ));
    }
    // SAFETY: the shared immutable Metal buffer outlives this copy; the byte
    // range and T alignment are checked above, and Pod admits every bit pattern.
    Ok(unsafe {
        std::slice::from_raw_parts(
            buffer
                .contents()
                .cast::<u8>()
                .add(offset as usize)
                .cast::<T>(),
            len,
        )
    }
    .to_vec())
}

/// Keep unsupported activation widths on the original matmul path at load.
fn dense_activation_widths_supported(sources: &[AffineQuantizedTensor]) -> Result<bool> {
    for source in sources {
        let [_, k] = source.shape() else {
            return Err(InferError::Dimension(
                "int8 dense source must be a matrix".into(),
            ));
        };
        if !crate::qwen_loader::qwen4_exp::prefill_int8_dense_width_supported(*k) {
            return Ok(false);
        }
    }
    Ok(true)
}

impl MetalExecutor {
    pub(crate) fn resolve_qwen4_replaced_moe(
        &self,
        experts: &[GatedMlp],
        dense: [MetalLinearWeightBuffers; 5],
    ) -> Result<MetalMoeSharedWeights> {
        let [router, shared_gate, shared_gate_proj, shared_up_proj, shared_down_proj] = dense;
        Ok(MetalMoeSharedWeights {
            router,
            shared_gate,
            shared_gate_proj,
            shared_up_proj,
            shared_down_proj,
            stacked: self.stacked_moe_buffers_with_context(
                experts,
                super::moe::MoeStackTraceContext::runtime(),
            )?,
        })
    }

    /// Convert before any affine GPU/cache upload. The temporary CPU source is
    /// dropped by the caller; the returned variant owns only int8 + f32 scales.
    pub(crate) fn replace_qwen4_dense_u8(
        &self,
        source: &AffineQuantizedTensor,
    ) -> Result<MetalLinearWeightBuffers> {
        let [n, k] = source.shape() else {
            return Err(InferError::Dimension(
                "dense-replace requires a matrix".into(),
            ));
        };
        if source.bits() != 8 || !k.is_multiple_of(64) || *k > 8192 {
            return Err(InferError::Config(
                "dense-replace requires u8, K%64=0 and K<=8192 for W8A8 prefill".into(),
            ));
        }
        let converted = convert_u8_to_w8a8(
            source.packed_data(),
            &source.scales_f32(),
            &source.biases_f32(),
            *n,
            *k,
            source.group_size(),
        )
        .map_err(conversion)?;
        // Resolve decode, prefill and quantization during load: unsupported devices fail here,
        // without ever retaining a u8 fallback for the replacement weights.
        self.preflight_qwen4_int8(
            PrefillInt8::DenseReplace,
            preflight::Target::Dense {
                group_size: source.group_size(),
                k: *k,
            },
        )?;
        let values = self.int8_upload(&converted.values)?;
        let scales = self.int8_upload(&converted.scales)?;
        let cells = converted.values.len();
        let mut cache = self
            .na_int8_weights
            .lock()
            .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?;
        cache.replaced_bytes += cells + 4 * (cells / source.group_size());
        cache.replacement_bytes += cells + 4 * *n;
        Ok(MetalLinearWeightBuffers::Int8 {
            values,
            scales,
            out_dim: *n,
            in_dim: *k,
        })
    }

    pub(crate) fn qwen4_int8_replacement_bytes(&self) -> Result<(usize, usize)> {
        let cache = self
            .na_int8_weights
            .lock()
            .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?;
        Ok((cache.replaced_bytes, cache.replacement_bytes))
    }

    #[expect(unsafe_code, reason = "Copy into a checked shared Metal allocation")]
    fn int8_upload<T: bytemuck::Pod>(&self, values: &[T]) -> Result<Buffer> {
        if values.is_empty() {
            return Err(InferError::Dimension("empty int8 weight upload".into()));
        }
        let buffer = checked_buffer(
            &self.device,
            std::mem::size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )?;
        if buffer.contents().is_null() {
            return Err(InferError::Metal(
                "int8 upload has no shared CPU pointer".into(),
            ));
        }
        // SAFETY: checked_buffer allocated exactly size_of_val(values) shared
        // bytes; both pointers are live, distinct and valid for this byte copy.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                buffer.contents().cast::<u8>(),
                std::mem::size_of_val(values),
            );
        }
        Ok(buffer)
    }

    /// Convert a list of output-channel segments once. Aliases describe the
    /// resident concatenations/splits that row prefill may dispatch; all views
    /// share one copy, so decode's concatenations do not multiply int8 memory.
    pub(crate) fn prepare_qwen4_int8_dense(
        &self,
        sources: &[AffineQuantizedTensor],
        aliases: &[(&MetalLinearWeightBuffers, usize)],
    ) -> Result<()> {
        if !mode().dense() || mode().replaces_dense() {
            return Ok(());
        }
        if sources.iter().any(|w| w.bits() != 8)
            || !dense_activation_widths_supported(sources)?
            || aliases.is_empty()
        {
            return Ok(());
        }
        if mode().dense_exact() {
            return self.prepare_qwen4_dense_exact(sources, aliases);
        }
        // The converted layout has one scale per channel, independent of the
        // original group size. Resolve its quantizer and GEMM before upload.
        self.preflight_qwen4_int8(
            mode(),
            preflight::Target::Dense {
                group_size: 0,
                k: 0,
            },
        )?;
        let mut values = Vec::new();
        let mut scales = Vec::new();
        let mut width = None;
        for source in sources {
            let [n, k] = source.shape() else {
                return Err(InferError::Dimension(
                    "int8 dense source must be a matrix".into(),
                ));
            };
            if width.is_some_and(|v| v != *k) {
                return Err(InferError::Dimension(
                    "int8 concatenation widths differ".into(),
                ));
            }
            width = Some(*k);
            let converted = convert_u8_to_w8a8(
                source.packed_data(),
                &source.scales_f32(),
                &source.biases_f32(),
                *n,
                *k,
                source.group_size(),
            )
            .map_err(conversion)?;
            values.extend(converted.values);
            scales.extend(converted.scales);
        }
        let width =
            width.ok_or_else(|| InferError::Dimension("int8 conversion has no sources".into()))?;
        let bytes = values.len() + scales.len() * 4;
        let q = self.int8_upload(&values)?;
        let s = self.int8_upload(&scales)?;
        let mut cache = self
            .na_int8_weights
            .lock()
            .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?;
        for &(target, row) in aliases {
            let (id, source, n, k) = linear_key(target)?;
            if k != width || row.checked_add(n).is_none_or(|end| end > scales.len()) {
                return Err(InferError::Dimension(
                    "int8 weight alias shape mismatch".into(),
                ));
            }
            cache.dense.insert(
                id,
                DenseCopy {
                    _source: Some(source),
                    values: q.clone(),
                    scales: s.clone(),
                    row,
                    n,
                    k,
                },
            );
        }
        cache.dense_bytes += bytes;
        Ok(())
    }

    /// Only trunk layers call this; MTP stacks retain their original format.
    pub(crate) fn prepare_qwen4_int8_moe(&self, weights: &MetalMoeSharedWeights) -> Result<()> {
        if !mode().moe() {
            return Ok(());
        }
        self.preflight_qwen4_int8(mode(), preflight::Target::Routed)?;
        // The routed sink replays shared projections even when the dense int8
        // keep policy excludes them. Whole-original chunks also run the router.
        for weight in [
            &weights.router,
            &weights.shared_gate,
            &weights.shared_gate_proj,
            &weights.shared_up_proj,
            &weights.shared_down_proj,
        ] {
            self.preflight_qwen4_sink_replay(mode(), weight)?;
        }
        for w in [
            &weights.stacked.gate,
            &weights.stacked.up,
            &weights.stacked.down,
        ] {
            if w.bits != 4 || w.group_size != 64 || !w.in_dim.is_multiple_of(128) || w.in_dim > 8192
            {
                return Err(InferError::Dimension(
                    "int8 routed prefill requires u4 gs64 and K%128=0, K<=8192".into(),
                ));
            }
            let cells = checked_len(w.out_dim, w.in_dim, "int8 expert cells")?;
            checked_len(w.experts, cells, "int8 expert stack cells")?;
            if mode().moe_exact() {
                // Original packed codes and bf16 metadata are already resident.
                // This path neither reads weights back nor creates a cache entry.
                continue;
            }
            let mut kg = Vec::new();
            let mut scales = Vec::new();
            // Convert one expert at a time; the packed S1 host copy is dropped
            // here. GPU residency adds only k_g and S_n, never a codes copy.
            for expert in 0..w.experts {
                let packed = read_shared::<u32>(
                    &w.packed,
                    w.packed_offset + (expert * cells / 2) as u64,
                    cells / 8,
                )?;
                let ss = read_shared::<u16>(
                    &w.scales,
                    w.scales_offset + (expert * cells / 32) as u64,
                    cells / 64,
                )?;
                let bb = read_shared::<u16>(
                    &w.biases,
                    w.biases_offset + (expert * cells / 32) as u64,
                    cells / 64,
                )?;
                let converted = convert_u4_gs64_to_w4a8(&packed, &ss, &bb, w.out_dim, w.in_dim)
                    .map_err(conversion)?;
                kg.extend(converted.k);
                scales.extend(converted.scales);
            }
            let entry = MoeCopy {
                _source: w.packed.clone(),
                kg: self.int8_upload(&kg)?,
                scales: self.int8_upload(&scales)?,
            };
            let mut cache = self
                .na_int8_weights
                .lock()
                .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?;
            cache.moe.insert(key(&w.packed, w.packed_offset), entry);
            cache.moe_bytes += kg.len() + scales.len() * 4;
        }
        Ok(())
    }

    pub(crate) fn qwen4_int8_extra_bytes(&self) -> Result<(usize, usize)> {
        let cache = self
            .na_int8_weights
            .lock()
            .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?;
        Ok((cache.moe_bytes, cache.dense_bytes))
    }

    fn na_int8_pipeline(&self, name: &str) -> Result<ComputePipelineState> {
        let mut cache = self
            .qmvt_pipelines
            .lock()
            .map_err(|_| InferError::Metal("int8 pipeline cache poisoned".into()))?;
        if let Some(p) = cache.get(name) {
            return Ok(p.clone());
        }
        let mut library = self
            .na_int8_library
            .lock()
            .map_err(|_| InferError::Metal("int8 library poisoned".into()))?;
        if library.is_none() {
            let source = format!(
                "{}{}\n{}\n{}",
                flags::nax_source_prelude(),
                include_str!("na_gemm.metal"),
                include_str!("na_int8.metal"),
                include_str!("na_int8_prefill/sink.metal")
            );
            *library = Some(pipelines::compile_library(
                &self.device,
                &source,
                false,
                "na_int8",
            )?);
        }
        let lib = library
            .as_ref()
            .ok_or_else(|| InferError::Metal("int8 library missing".into()))?;
        let p = pipelines::pipeline(lib, &self.device, name)?;
        cache.insert(name.to_owned(), p.clone());
        Ok(p)
    }

    fn int8_activations(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        m: usize,
        k: usize,
        gather: Option<(&BufferRef, usize, bool)>,
    ) -> Result<Int8Activations> {
        self.int8_activations_with_capacity(encoder, input, m, m, k, gather)
    }

    fn int8_activations_with_capacity(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        m: usize,
        capacity: usize,
        k: usize,
        gather: Option<(&BufferRef, usize, bool)>,
    ) -> Result<Int8Activations> {
        if m == 0 || k == 0 || !k.is_multiple_of(64) || k > 8192 {
            return Err(InferError::Dimension(
                "int8 activations require M>0, K%64=0, K<=8192".into(),
            ));
        }
        let g64 = PREFILL.with(|v| v.get().activation_g64());
        let layout = scratch::ActivationScratch::new(capacity.max(m), k, g64)?;
        // Four int8 elements occupy one aligned u32 scratch element.
        let q = self.private_u32_buffer(layout.q_words, "int8_activation_q")?;
        let scales = self.private_f32_buffer(layout.scales, "int8_activation_scales")?;
        let sums = self.private_f32_buffer(layout.sums, "int8_activation_sums")?;
        let totals = self.private_f32_buffer(layout.totals, "int8_activation_totals")?;
        let p = self.na_int8_pipeline(if g64 {
            "na_int8_quant_rows_gs64"
        } else {
            "na_int8_quant_rows"
        })?;
        encoder.set_compute_pipeline_state(&p);
        for (i, b) in [input, &q, &scales, &sums, &totals].into_iter().enumerate() {
            encoder.set_buffer(i as u64, Some(b), 0);
        }
        let (perm, top_k, kind) = match gather {
            Some((perm, top_k, padded)) => (perm, top_k, if padded { 2 } else { 1 }),
            None => (&*q, 1, 0),
        };
        encoder.set_buffer(5, Some(perm), 0);
        let dims = [
            checked_u32(m, "int8 rows")?,
            checked_u32(k, "int8 width")?,
            checked_u32(top_k, "int8 top k")?,
            kind,
        ];
        set_u32_bytes(encoder, 6, &dims, "int8 quant dimensions")?;
        profile_dispatch();
        encoder.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
        memory_barrier_buffers(encoder);
        Ok(Int8Activations {
            q,
            scales,
            sums,
            _totals: totals,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dense GEMM buffers, dimensions and original dispatch preference"
    )]
    pub(super) fn encode_qwen4_int8_dense(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        m: usize,
        k: usize,
        weight: &MetalLinearWeightBuffers,
        output: &BufferRef,
        prefer_fast_affine: bool,
    ) -> Result<Option<usize>> {
        if PREFILL.with(|v| v.get().dense_exact()) {
            return self.encode_qwen4_dense_exact(
                encoder,
                input,
                m,
                k,
                weight,
                output,
                prefer_fast_affine,
            );
        }
        let copy = if let MetalLinearWeightBuffers::Int8 {
            values,
            scales,
            out_dim,
            in_dim,
        } = weight
        {
            Some(DenseCopy {
                _source: None,
                values: values.clone(),
                scales: scales.clone(),
                row: 0,
                n: *out_dim,
                k: *in_dim,
            })
        } else {
            if !matches!(
                weight,
                MetalLinearWeightBuffers::Dense { .. }
                    | MetalLinearWeightBuffers::AffineQuantized { .. }
            ) {
                return Ok(None);
            }
            let (id, _, _, _) = linear_key(weight)?;
            self.na_int8_weights
                .lock()
                .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?
                .dense
                .get(&id)
                .cloned()
        };
        let Some(copy) = copy else {
            return Ok(None);
        };
        if copy.k != k {
            return Err(InferError::Dimension(
                "int8 dense input width mismatch".into(),
            ));
        }
        let a = self.int8_activations(encoder, input, m, k, None)?;
        let name = if PREFILL.with(|v| v.get().activation_g64()) {
            "gemm_nax_w8a8_g64"
        } else {
            "gemm_nax_w8a8"
        };
        let p = self.na_int8_pipeline(name)?;
        encoder.set_compute_pipeline_state(&p);
        encoder.set_buffer(0, Some(&a.q), 0);
        encoder.set_buffer(1, Some(&copy.values), (copy.row * k) as u64);
        encoder.set_buffer(2, Some(&copy.scales), (copy.row * 4) as u64);
        encoder.set_buffer(3, Some(&a.scales), 0);
        encoder.set_buffer(4, Some(output), 0);
        set_u32_bytes(
            encoder,
            5,
            &[
                checked_u32(m, "int8 M")?,
                checked_u32(copy.n, "int8 N")?,
                checked_u32(k, "int8 K")?,
                0,
            ],
            "int8 gemm dimensions",
        )?;
        encoder.set_buffer(6, Some(output), 0);
        trace_dispatch_path(name, m, copy.n, k);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(copy.n.div_ceil(128) as u64, m.div_ceil(64) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        memory_barrier_buffers(encoder);
        #[cfg(test)]
        wiring::dense(
            self,
            encoder,
            input,
            output,
            weight,
            m,
            (copy.row, copy.n, copy.k),
            None,
        )?;
        Ok(Some(copy.n))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Grouped GEMM buffers and routing dimensions"
    )]
    fn int8_grouped(
        &self,
        encoder: &ComputeCommandEncoderRef,
        a: &Int8Activations,
        w: &StackedAffineBuffers,
        output: &BufferRef,
        tile_expert: &BufferRef,
        perm: &BufferRef,
        m: usize,
        scatter: bool,
    ) -> Result<()> {
        let exact = PREFILL.with(|v| v.get().moe_exact());
        let copy = if exact {
            None
        } else {
            Some(
                self.na_int8_weights
                    .lock()
                    .map_err(|_| InferError::Metal("int8 weights poisoned".into()))?
                    .moe
                    .get(&key(&w.packed, w.packed_offset))
                    .cloned()
                    .ok_or_else(|| {
                        InferError::Config("int8 routed weights were not prepared at load".into())
                    })?,
            )
        };
        let g64 = PREFILL.with(|v| v.get().activation_g64());
        let name = match (exact, scatter) {
            (true, false) if g64 => "gemm_nax_w4a8_exact_g64_grouped",
            (true, true) if g64 => "gemm_nax_w4a8_exact_g64_grouped_scatter",
            (true, false) => "gemm_nax_w4a8_exact_grouped",
            (true, true) => "gemm_nax_w4a8_exact_grouped_scatter",
            (false, false) => "gemm_nax_w4a8_grouped",
            (false, true) => "gemm_nax_w4a8_grouped_scatter",
        };
        let p = self.na_int8_pipeline(name)?;
        encoder.set_compute_pipeline_state(&p);
        encoder.set_buffer(0, Some(&a.q), 0);
        encoder.set_buffer(1, Some(&w.packed), w.packed_offset);
        if let Some(copy) = &copy {
            encoder.set_buffer(2, Some(&copy.kg), 0);
            encoder.set_buffer(3, Some(&copy.scales), 0);
        } else {
            encoder.set_buffer(2, Some(&w.scales), w.scales_offset);
            // Slot 3 is reserved in the exact ABI; no per-channel scale exists.
            encoder.set_buffer(3, Some(&w.scales), w.scales_offset);
        }
        encoder.set_buffer(4, Some(&w.biases), w.biases_offset);
        encoder.set_buffer(5, Some(&a.scales), 0);
        encoder.set_buffer(6, Some(&a.sums), 0);
        encoder.set_buffer(7, Some(output), 0);
        set_u32_bytes(
            encoder,
            8,
            &[
                checked_u32(m, "int8 M")?,
                checked_u32(w.out_dim, "int8 N")?,
                checked_u32(w.in_dim, "int8 K")?,
                0,
            ],
            "int8 grouped dimensions",
        )?;
        encoder.set_buffer(9, Some(output), 0);
        encoder.set_buffer(10, Some(tile_expert), 0);
        encoder.set_buffer(11, Some(perm), 0);
        trace_dispatch_path(name, m, w.out_dim, w.in_dim);
        profile_dispatch();
        encoder.dispatch_thread_groups(
            MTLSize::new(w.out_dim.div_ceil(128) as u64, m.div_ceil(64) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
        memory_barrier_buffers(encoder);
        Ok(())
    }

    /// Padding is never read or written; valid cells use the original SwiGLU
    /// expression compiled in the same library with the same math options.
    #[expect(
        clippy::too_many_arguments,
        reason = "Routed scratch buffers and shape"
    )]
    fn encode_int8_routed_swiglu(
        &self,
        encoder: &ComputeCommandEncoderRef,
        gate: &BufferRef,
        up: &BufferRef,
        hidden: &BufferRef,
        perm: &BufferRef,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        if width == 0 {
            return Err(InferError::Dimension("int8 SwiGLU width is zero".into()));
        }
        let cells = checked_len(rows, width, "int8 SwiGLU cells")?;
        let dims = [
            checked_u32(cells, "int8 SwiGLU cells")?,
            checked_u32(width, "int8 SwiGLU width")?,
        ];
        // Use the main library's unchanged math options, but create this
        // int8-only pipeline only when routed weights are prepared or used.
        let pipeline = self.qmvt_pipeline("swiglu_routed_f32")?;
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(gate), 0);
        encoder.set_buffer(1, Some(up), 0);
        encoder.set_buffer(2, Some(hidden), 0);
        set_u32_bytes(encoder, 3, &dims, "int8 SwiGLU dimensions")?;
        encoder.set_buffer(4, Some(perm), 0);
        trace_dispatch_path("swiglu_routed_f32", cells, 1, 0);
        self.dispatch_1d(encoder, &pipeline, cells)
    }

    /// Keep the route's slot numbering for the existing weighted reduction.
    /// Padding is per expert and grouping is GPU-only, with no route readback.
    #[expect(
        clippy::too_many_arguments,
        reason = "Routed prefill buffers and shape"
    )]
    pub(super) fn encode_qwen4_int8_routed(
        &self,
        encoder: &ComputeCommandEncoderRef,
        _owned: &mut Vec<Buffer>,
        input: &BufferRef,
        indices: &BufferRef,
        output: &BufferRef,
        rows: usize,
        top_k: usize,
        weights: &MetalMoeSharedWeights,
        _sink: Option<&BufferRef>,
    ) -> Result<()> {
        let _barriers = install_dispatch_barrier_scope();
        let w = &weights.stacked;
        let (layout, capacity) = scratch::RoutedScratch::for_chunk(
            rows,
            top_k,
            w.gate.experts,
            w.gate.in_dim,
            w.gate.out_dim,
            PREFILL.with(|v| v.get().activation_g64()),
        )?;
        let (total, experts, tiles, m) = (layout.total, layout.experts, layout.tiles, layout.rows);
        let counts = self.private_u32_buffer(experts, "int8_route_counts")?;
        let offsets = self.private_u32_buffer(experts, "int8_route_offsets")?;
        let cursor = self.private_u32_buffer(experts, "int8_route_cursor")?;
        let tile_expert = self.private_u32_buffer(capacity.tiles, "int8_route_experts")?;
        let perm = self.private_u32_buffer(capacity.rows, "int8_route_perm")?;
        self.encode_moe_g_fill(encoder, &counts, experts, 0)?;
        self.encode_moe_g_fill(encoder, &tile_expert, tiles, u32::MAX)?;
        self.encode_moe_g_fill(encoder, &perm, m, u32::MAX)?;
        self.encode_moe_g_histogram(encoder, indices, &counts, total)?;
        self.encode_moe_g_offsets(
            encoder,
            &counts,
            &offsets,
            &tile_expert,
            &cursor,
            experts,
            64,
        )?;
        self.encode_moe_g_perm(encoder, indices, &cursor, &perm, total)?;
        let a = self.int8_activations_with_capacity(
            encoder,
            input,
            m,
            capacity.rows,
            w.gate.in_dim,
            Some((&perm, top_k, false)),
        )?;
        let cells = capacity.hidden_cells;
        let gate = self.private_f32_buffer(cells, "int8_expert_gate")?;
        let up = self.private_f32_buffer(cells, "int8_expert_up")?;
        let hidden = self.private_f32_buffer(cells, "int8_expert_hidden")?;
        self.int8_grouped(encoder, &a, &w.gate, &gate, &tile_expert, &perm, m, false)?;
        #[cfg(test)]
        wiring::routed(
            self,
            encoder,
            input,
            &gate,
            &w.gate,
            wiring::Routing {
                indices,
                sink: _sink,
                perm: &perm,
                tile_expert: &tile_expert,
                total,
                padded: m,
                top_k,
                scatter: false,
            },
        )?;
        self.int8_grouped(encoder, &a, &w.up, &up, &tile_expert, &perm, m, false)?;
        #[cfg(test)]
        wiring::routed(
            self,
            encoder,
            input,
            &up,
            &w.up,
            wiring::Routing {
                indices,
                sink: _sink,
                perm: &perm,
                tile_expert: &tile_expert,
                total,
                padded: m,
                top_k,
                scatter: false,
            },
        )?;
        self.encode_int8_routed_swiglu(encoder, &gate, &up, &hidden, &perm, m, w.gate.out_dim)?;
        let h = self.int8_activations_with_capacity(
            encoder,
            &hidden,
            m,
            capacity.rows,
            w.down.in_dim,
            Some((&perm, top_k, true)),
        )?;
        self.int8_grouped(encoder, &h, &w.down, output, &tile_expert, &perm, m, true)?;
        #[cfg(test)]
        wiring::routed(
            self,
            encoder,
            &hidden,
            output,
            &w.down,
            wiring::Routing {
                indices,
                sink: _sink,
                perm: &perm,
                tile_expert: &tile_expert,
                total,
                padded: m,
                top_k,
                scatter: true,
            },
        )?;
        Ok(())
    }
}

struct Int8Activations {
    q: Buffer,
    scales: Buffer,
    sums: Buffer,
    _totals: Buffer,
}

impl MetalMoeSharedWeights {
    /// Additional padded scratch that the row-prefill guard must reserve.
    pub(crate) fn int8_routed_scratch_bytes(
        &self,
        rows: usize,
        top_k: usize,
        g64: bool,
    ) -> Result<u64> {
        let gate = &self.stacked.gate;
        scratch::RoutedScratch::new(rows, top_k, gate.experts, gate.in_dim, gate.out_dim, g64)?
            .bytes()
    }

    pub(crate) fn int8_dense_targets(&self) -> [&MetalLinearWeightBuffers; 5] {
        [
            &self.router,
            &self.shared_gate,
            &self.shared_gate_proj,
            &self.shared_up_proj,
            &self.shared_down_proj,
        ]
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod wiring;

impl std::fmt::Debug for Int8Weights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Int8Weights")
            .field("dense", &self.dense.len())
            .field("moe", &self.moe.len())
            .finish()
    }
}
