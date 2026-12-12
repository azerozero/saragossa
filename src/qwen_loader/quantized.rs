//! Loading of Qwen quantized weights and FP8 scales.

use super::*;

pub(super) fn quantized_contract_shape(
    config: &ModelConfig,
    spec: &TensorSpec,
    entry: &ShardTensorEntry,
    entries: &HashMap<String, TensorEntryRef>,
) -> Result<Vec<usize>> {
    let quant = config.quantization.as_ref().ok_or_else(|| {
        InferError::Config(format!(
            "quantized weight {} without quantization_config",
            spec.source
        ))
    })?;
    if let Some(mode) = micro_mode_for(quant, &spec.source)? {
        validate_micro_params(quant, &spec.source, mode)?;
        return micro_contract_shape(spec, entry, entries, mode);
    }
    let scales_key = replace_weight_suffix(&spec.source, ".scales")?;
    let biases_key = replace_weight_suffix(&spec.source, ".biases")?;
    let (group_size, bits) = resolve_quant_params(quant, &spec.source, entry, entries)?;
    let scales = entries
        .get(&scales_key)
        .ok_or_else(|| InferError::MissingWeight(scales_key.clone()))?
        .entry
        .clone();
    let biases = entries
        .get(&biases_key)
        .ok_or_else(|| InferError::MissingWeight(biases_key.clone()))?
        .entry
        .clone();
    validate_dense_contract_dtype(&scales_key, scales.dtype)?;
    validate_dense_contract_dtype(&biases_key, biases.dtype)?;

    if is_moe_expert_weight(&spec.target) && entry.shape.len() == 3 {
        return quantized_expert_contract_shape(
            &entry.shape,
            &scales,
            &biases,
            group_size,
            bits,
            &scales_key,
            &biases_key,
        );
    }
    quantized_linear_contract_shape(
        &entry.shape,
        &scales,
        &biases,
        group_size,
        bits,
        &scales_key,
        &biases_key,
    )
}

/// U32 view of a packed affine weight, or `None` for a dense tensor.
///
/// MLX sometimes serializes the packing as `U8` (flint): same little-endian
/// bytes as the `U32`, only the last dimension changes
/// (`packed_cols / 4`). The reread then goes through the common U32 path,
/// with no extra copy.
pub(in crate::qwen_loader) fn packed_u32_entry(
    entry: &ShardTensorEntry,
    source: &str,
) -> Result<Option<ShardTensorEntry>> {
    if !source.ends_with(".weight") {
        return Ok(None);
    }
    match entry.dtype {
        Dtype::U32 => Ok(Some(entry.clone())),
        Dtype::U8 => {
            let mut shape = entry.shape.clone();
            let last = shape.last_mut().ok_or_else(|| {
                InferError::Dimension(format!("packed U8 weight {source} has no dimension"))
            })?;
            if *last % 4 != 0 {
                return Err(InferError::Shape(format!(
                    "packed U8 weight {source}: {} bytes per row, not a multiple of 4",
                    *last
                )));
            }
            *last /= 4;
            Ok(Some(ShardTensorEntry {
                dtype: Dtype::U32,
                shape,
                data_offsets: entry.data_offsets,
            }))
        }
        _ => Ok(None),
    }
}

/// Resolves `(group_size, bits)` of an affine weight.
///
/// A per-tensor override in the config takes precedence. Otherwise the bits are deduced
/// from the shapes: the config only describes one global width, while flint
/// mixes an 8-bit embedding and a 4-bit body (`mlx_export`). With
/// `group_size` fixed, `bits = packed_cols·32 / (groups·group_size)` is
/// unique. A deduction outside the known widths keeps the global value,
/// which the shape validation will then refuse.
fn resolve_quant_params(
    quant: &QuantConfig,
    source: &str,
    packed: &ShardTensorEntry,
    entries: &HashMap<String, TensorEntryRef>,
) -> Result<(usize, usize)> {
    let (group_size, bits) = quant_params_for(quant, source)?;
    let base = source.strip_suffix(".weight").unwrap_or(source);
    if quant_override_usize(quant, base, "bits")?.is_some() {
        return Ok((group_size, bits));
    }
    let scales_key = replace_weight_suffix(source, ".scales")?;
    let groups = entries
        .get(&scales_key)
        .and_then(|scales| scales.entry.shape.last().copied());
    let packed_cols = packed.shape.last().copied();
    Ok((
        group_size,
        deduce_affine_bits(packed_cols, groups, group_size).unwrap_or(bits),
    ))
}

fn deduce_affine_bits(
    packed_cols: Option<usize>,
    groups: Option<usize>,
    group_size: usize,
) -> Option<usize> {
    let packed_bits = packed_cols?.checked_mul(32)?;
    let cols = groups?.checked_mul(group_size).filter(|cols| *cols > 0)?;
    (packed_bits % cols == 0)
        .then_some(packed_bits / cols)
        .filter(|bits| matches!(bits, 2 | 3 | 4 | 5 | 6 | 8))
}

fn quantized_linear_contract_shape(
    packed_shape: &[usize],
    scales: &ShardTensorEntry,
    biases: &ShardTensorEntry,
    group_size: usize,
    bits: usize,
    scales_key: &str,
    biases_key: &str,
) -> Result<Vec<usize>> {
    let [rows, packed_cols] = packed_shape else {
        return Err(InferError::Dimension(format!(
            "quantized weight expected rank 2, got {packed_shape:?}"
        )));
    };
    let cols = unpacked_cols(*packed_cols, group_size, bits)?;
    let groups = cols / group_size;
    expect_entry_shape(scales_key, scales, &[*rows, groups])?;
    expect_entry_shape(biases_key, biases, &[*rows, groups])?;
    Ok(vec![*rows, cols])
}

fn quantized_expert_contract_shape(
    packed_shape: &[usize],
    scales: &ShardTensorEntry,
    biases: &ShardTensorEntry,
    group_size: usize,
    bits: usize,
    scales_key: &str,
    biases_key: &str,
) -> Result<Vec<usize>> {
    let [experts, rows, packed_cols] = packed_shape else {
        return Err(InferError::Dimension(format!(
            "quantized expert weight expected rank 3, got {packed_shape:?}"
        )));
    };
    let cols = unpacked_cols(*packed_cols, group_size, bits)?;
    let groups = cols / group_size;
    expect_entry_shape(scales_key, scales, &[*experts, *rows, groups])?;
    expect_entry_shape(biases_key, biases, &[*experts, *rows, groups])?;
    Ok(vec![*experts, *rows, cols])
}

fn unpacked_cols(packed_cols: usize, group_size: usize, bits: usize) -> Result<usize> {
    if bits == 0 || group_size == 0 {
        return Err(InferError::Shape(format!(
            "invalid quantization parameters: bits={bits}, group_size={group_size}"
        )));
    }
    let cols_times_bits = packed_cols
        .checked_mul(32)
        .ok_or_else(|| InferError::Shape("quantized weight too large".to_string()))?;
    if cols_times_bits % bits != 0 {
        return Err(InferError::Shape(format!(
            "packed_cols={packed_cols} incompatible with bits={bits}"
        )));
    }
    let cols = cols_times_bits / bits;
    if !cols.is_multiple_of(group_size) {
        return Err(InferError::Shape(format!(
            "cols={cols} not divisible by group_size={group_size}"
        )));
    }
    Ok(cols)
}

pub(super) fn validate_dense_contract_dtype(name: &str, dtype: Dtype) -> Result<()> {
    match dtype {
        Dtype::F32 | Dtype::BF16 | Dtype::F16 | Dtype::F8_E4M3 | Dtype::F8_E5M2 => Ok(()),
        _ => Err(InferError::UnsupportedDtype {
            name: name.to_string(),
            dtype,
        }),
    }
}

pub(super) fn validate_optional_fp8_scale_inv(
    spec: &TensorSpec,
    weight: &ShardTensorEntry,
    entries: &HashMap<String, TensorEntryRef>,
) -> Result<()> {
    let scale_key = replace_weight_suffix(&spec.source, ".weight_scale_inv")?;
    let Some(entry_ref) = entries.get(&scale_key) else {
        return Ok(());
    };
    let entry = &entry_ref.entry;
    validate_dense_contract_dtype(&scale_key, entry.dtype)?;
    validate_fp8_scale_shape(&weight.shape, &entry.shape, &scale_key, FP8_SCALE_BLOCK)
}

fn validate_fp8_scale_shape(
    weight_shape: &[usize],
    scale_shape: &[usize],
    scale_key: &str,
    block: usize,
) -> Result<()> {
    // A scalar (per-tensor) scale applies to any shape.
    if element_count(scale_shape, scale_key)? == 1 {
        return Ok(());
    }
    crate::safetensor::check_fp8_block_scale_shape(weight_shape, scale_shape, scale_key, block)
        .map(|_| ())
}

fn element_count(shape: &[usize], name: &str) -> Result<usize> {
    if shape.is_empty() {
        return Ok(1);
    }
    shape.iter().try_fold(1_usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| InferError::Shape(format!("shape too large for {name}")))
    })
}

fn expect_entry_shape(name: &str, entry: &ShardTensorEntry, expected: &[usize]) -> Result<()> {
    if entry.shape != expected {
        return Err(InferError::Dimension(format!(
            "{name} expected {:?}, got {:?}",
            expected, entry.shape
        )));
    }
    Ok(())
}

pub(super) fn read_entry_bytes(shard: &ShardHeader, entry: &ShardTensorEntry) -> Result<Vec<u8>> {
    let len = entry.payload_len("weight")?;
    let offset = shard
        .data_start
        .checked_add(entry.data_offsets[0] as u64)
        .ok_or_else(|| InferError::Shape("offset safetensors trop grand".to_string()))?;
    let mut file = std::fs::File::open(&shard.path).map_err(|source| InferError::Io {
        path: shard.path.clone(),
        source,
    })?;
    crate::safetensor::check_file_range(&file, offset, len, "weight")?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|source| InferError::Io {
            path: shard.path.clone(),
            source,
        })?;
    let mut bytes = vec![0_u8; len];
    file.read_exact(&mut bytes)
        .map_err(|source| InferError::Io {
            path: shard.path.clone(),
            source,
        })?;
    Ok(bytes)
}

pub(super) fn tensor_from_entry(
    config: &ModelConfig,
    spec: &TensorSpec,
    entry_ref: &TensorEntryRef,
    headers: &[ShardHeader],
    entries: &HashMap<String, TensorEntryRef>,
    context: &DecoderLoadContext<'_>,
) -> Result<DecoderTensor> {
    let entry = &entry_ref.entry;
    let shard = headers
        .get(entry_ref.shard_index)
        .ok_or_else(|| InferError::Shape("invalid shard index".to_string()))?;
    if let Some(module) = context.lora.and_then(|lora| lora.module(&spec.source)) {
        return lora_merged_tensor(spec, entry, shard, module, context);
    }
    if let Some(packed) = packed_u32_entry(entry, &spec.source)? {
        return quantized_tensor_from_entry(
            config, spec, &packed, shard, headers, entries, context,
        );
    }
    // Norms and convolutions are consumed as f32 Tensors. Only
    // projection/embedding matrices accept shared storage.
    #[cfg(gpu_metal)]
    if entry.dtype == Dtype::BF16
        && entry.shape.len() == 2
        && spec.target.ends_with(".weight")
        && !spec.target.ends_with("conv1d.weight")
        && !spec.target.ends_with("norm.weight")
        && crate::runtime_flags::single_copy_weights_enabled()
    {
        if let Some(metal) = context.metal {
            // NOTE: `DenseBf16Tensor` and its kernels bind the buffer at
            // offset 0: never an offset mmap view here, always the copy.
            let view = bf16_entry_to_metal(headers, entry_ref, &spec.source, metal, false)?;
            return Ok(DecoderTensor::LinearWeight(LinearWeight::DenseBf16(
                crate::DenseBf16Tensor::new(&view.shape, view.buffer)?,
            )));
        }
    }
    let bytes = read_entry_bytes(shard, entry)?;
    let mut tensor = tensor_from_safetensor_parts(&spec.source, entry.dtype, &entry.shape, &bytes)?;
    if is_fp8_weight(entry.dtype, &spec.source) {
        tensor = apply_fp8_weight_scale_inv(spec, tensor, headers, entries)?;
    }
    Ok(DecoderTensor::Dense(tensor))
}

/// Reads a dense base weight, adds `s·B·A` in f32, then stores it like the
/// non-LoRA path: single-copy bf16 on Metal for a BF16 base, f32 for
/// an F16 or F32 base and on CPU.
/// The target was validated by `validate_lora_targets` (2D, unquantized).
fn lora_merged_tensor(
    spec: &TensorSpec,
    entry: &ShardTensorEntry,
    shard: &ShardHeader,
    module: &super::lora::LoraModule,
    context: &DecoderLoadContext<'_>,
) -> Result<DecoderTensor> {
    let bytes = read_entry_bytes(shard, entry)?;
    let mut weight = crate::safetensor::bytes_to_dense_f32(&bytes, entry.dtype, &spec.source)?;
    drop(bytes);
    module.merge_into(&spec.source, &entry.shape, &mut weight)?;
    #[cfg(gpu_metal)]
    if entry.dtype == Dtype::BF16 && crate::runtime_flags::single_copy_weights_enabled() {
        if let Some(metal) = context.metal {
            let buffer = metal.weight_buffer_from_f32_as_bf16(&weight)?;
            return Ok(DecoderTensor::LinearWeight(LinearWeight::DenseBf16(
                crate::DenseBf16Tensor::new(&entry.shape, buffer)?,
            )));
        }
    }
    #[cfg(not(gpu_metal))]
    let _ = context;
    Ok(DecoderTensor::Dense(Tensor::from_vec(
        entry.shape.clone(),
        weight,
    )?))
}

pub(super) fn quantized_tensor_from_entry(
    config: &ModelConfig,
    spec: &TensorSpec,
    entry: &ShardTensorEntry,
    shard: &ShardHeader,
    headers: &[ShardHeader],
    entries: &HashMap<String, TensorEntryRef>,
    context: &DecoderLoadContext<'_>,
) -> Result<DecoderTensor> {
    let quant = config.quantization.as_ref().ok_or_else(|| {
        InferError::Config(format!(
            "quantized weight {} without quantization_config",
            spec.source
        ))
    })?;
    if let Some(mode) = micro_mode_for(quant, &spec.source)? {
        validate_micro_params(quant, &spec.source, mode)?;
        let shape = micro_contract_shape(spec, entry, entries, mode)?;
        let scale_name = replace_weight_suffix(&spec.source, ".scales")?;
        let scale_entry = named_entry(headers, entries, &scale_name)?;
        let scale_shard = headers
            .get(scale_entry.shard_index)
            .ok_or_else(|| InferError::Shape("invalid shard index".into()))?;
        // Single-copy: codes and scales are read directly into the shared
        // MTLBuffers that the kernels read, with no CPU vector.
        #[cfg(gpu_metal)]
        if crate::runtime_flags::single_copy_weights_enabled() {
            if let Some(metal) = context.metal {
                let file_offset = |header: &ShardHeader, entry: &ShardTensorEntry| {
                    header
                        .data_start
                        .checked_add(entry.data_offsets[0] as u64)
                        .ok_or_else(|| InferError::Shape("offset safetensors trop grand".into()))
                };
                let packed = metal.weight_buffer_from_u32_file(
                    &shard.path,
                    file_offset(shard, entry)?,
                    entry.payload_len(&spec.source)?,
                )?;
                let scales = metal.weight_buffer_from_u8_file(
                    &scale_shard.path,
                    file_offset(scale_shard, &scale_entry.entry)?,
                    scale_entry.entry.payload_len(&scale_name)?,
                )?;
                let weight = crate::MicroQuantizedTensor::new_metal_shared(
                    [shape[0], shape[1]],
                    packed,
                    scales,
                    mode,
                )?;
                return Ok(DecoderTensor::LinearWeight(LinearWeight::MicroScaled(
                    weight,
                )));
            }
        }
        let scales = read_entry_bytes(scale_shard, &scale_entry.entry)?;
        let bytes = read_entry_bytes(shard, entry)?;
        let packed = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let weight = crate::MicroQuantizedTensor::new([shape[0], shape[1]], packed, scales, mode)?;
        return Ok(DecoderTensor::LinearWeight(LinearWeight::MicroScaled(
            weight,
        )));
    }
    let (group_size, bits) = resolve_quant_params(quant, &spec.source, entry, entries)?;
    let scales_key = replace_weight_suffix(&spec.source, ".scales")?;
    let biases_key = replace_weight_suffix(&spec.source, ".biases")?;
    #[cfg(gpu_metal)]
    if crate::runtime_flags::single_copy_weights_enabled() {
        if let Some(metal) = context.metal {
            let scales_entry = named_entry(headers, entries, &scales_key)?;
            let biases_entry = named_entry(headers, entries, &biases_key)?;
            if scales_entry.entry.dtype == Dtype::BF16 && biases_entry.entry.dtype == Dtype::BF16 {
                let scales = bf16_entry_to_metal(headers, scales_entry, &scales_key, metal, true)?;
                let biases = bf16_entry_to_metal(headers, biases_entry, &biases_key, metal, true)?;
                let packed_len = element_count(&entry.shape, &spec.source)?;
                let packed_bytes = entry.payload_len(&spec.source)?;
                let packed_offset = shard
                    .data_start
                    .checked_add(entry.data_offsets[0] as u64)
                    .ok_or_else(|| {
                        InferError::Shape("offset safetensors trop grand".to_string())
                    })?;
                let (packed_buffer, packed_base) = metal.weight_view_from_file(
                    &shard.path,
                    packed_offset,
                    packed_bytes,
                    std::mem::size_of::<u32>(),
                )?;
                let packed_base = packed_base / std::mem::size_of::<u32>();
                if is_moe_expert_weight(&spec.target) && entry.shape.len() == 3 {
                    return quantized_expert_weights_from_metal_views(
                        &entry.shape,
                        packed_buffer,
                        packed_base,
                        packed_len,
                        scales,
                        biases,
                        group_size,
                        bits,
                    );
                }
                let weight = AffineQuantizedTensor::new_metal_shared_bf16(
                    &entry.shape,
                    packed_buffer,
                    packed_base,
                    packed_len,
                    &scales.shape,
                    scales.buffer,
                    scales.base,
                    scales.len,
                    &biases.shape,
                    biases.buffer,
                    biases.base,
                    biases.len,
                    group_size,
                    bits,
                )?;
                return Ok(DecoderTensor::LinearWeight(LinearWeight::AffineQuantized(
                    weight,
                )));
            }
        }
    }
    let scales = tensor_from_named_entry(headers, entries, &scales_key)?;
    let biases = tensor_from_named_entry(headers, entries, &biases_key)?;
    let packed_len = element_count(&entry.shape, &spec.source)?;
    let packed_bytes = entry.payload_len(&spec.source)?;
    #[cfg(gpu_metal)]
    let shared = if crate::runtime_flags::single_copy_weights_enabled() {
        context
            .metal
            .map(|metal| {
                let offset = shard
                    .data_start
                    .checked_add(entry.data_offsets[0] as u64)
                    .ok_or_else(|| {
                        InferError::Shape("offset safetensors trop grand".to_string())
                    })?;
                metal.weight_buffer_from_u32_file(&shard.path, offset, packed_bytes)
            })
            .transpose()?
    } else {
        None
    };
    #[cfg(not(gpu_metal))]
    let _ = (packed_len, packed_bytes);
    #[cfg(gpu_metal)]
    if let Some(buffer) = shared {
        if is_moe_expert_weight(&spec.target) && entry.shape.len() == 3 {
            return quantized_expert_weights_from_parts(
                &entry.shape,
                PackedWeight::Metal(buffer),
                scales,
                biases,
                group_size,
                bits,
            );
        }
        let weight = AffineQuantizedTensor::new_metal_shared(
            &entry.shape,
            buffer,
            0,
            packed_len,
            scales,
            biases,
            group_size,
            bits,
        )?;
        return Ok(DecoderTensor::LinearWeight(LinearWeight::AffineQuantized(
            weight,
        )));
    }
    let offset = shard
        .data_start
        .checked_add(entry.data_offsets[0] as u64)
        .ok_or_else(|| InferError::Shape("offset safetensors trop grand".to_string()))?;
    let file = std::fs::File::open(&shard.path).map_err(|source| InferError::Io {
        path: shard.path.clone(),
        source,
    })?;
    if is_moe_expert_weight(&spec.target) && entry.shape.len() == 3 {
        return quantized_expert_weights_from_parts(
            &entry.shape,
            PackedWeight::CpuFile { file, offset },
            scales,
            biases,
            group_size,
            bits,
        );
    }
    let packed = crate::safetensor::read_u32_at(&file, offset, packed_bytes, &spec.source)?;
    let weight =
        AffineQuantizedTensor::new(&entry.shape, packed, scales, biases, group_size, bits)?;
    Ok(DecoderTensor::LinearWeight(LinearWeight::AffineQuantized(
        weight,
    )))
}

#[cfg(gpu_metal)]
struct MetalBf16Entry {
    buffer: metal::Buffer,
    /// Start of the view in `buffer`, in bf16 elements.
    base: usize,
    shape: Vec<usize>,
    len: usize,
}

fn named_entry<'a>(
    headers: &[ShardHeader],
    entries: &'a HashMap<String, TensorEntryRef>,
    name: &str,
) -> Result<&'a TensorEntryRef> {
    let entry_ref = entries
        .get(name)
        .ok_or_else(|| InferError::MissingWeight(name.to_string()))?;
    if headers.get(entry_ref.shard_index).is_none() {
        return Err(InferError::Shape("invalid shard index".to_string()));
    }
    Ok(entry_ref)
}

#[cfg(gpu_metal)]
/// Loads a bf16 payload. `allow_view` allows an offset mmap view, which
/// only consumers that bind their offset (affine parameters) accept.
fn bf16_entry_to_metal(
    headers: &[ShardHeader],
    entry_ref: &TensorEntryRef,
    name: &str,
    metal: &crate::MetalExecutor,
    allow_view: bool,
) -> Result<MetalBf16Entry> {
    let shard = headers
        .get(entry_ref.shard_index)
        .ok_or_else(|| InferError::Shape("invalid shard index".to_string()))?;
    let entry = &entry_ref.entry;
    if entry.dtype != Dtype::BF16 {
        return Err(InferError::UnsupportedDtype {
            name: name.to_string(),
            dtype: entry.dtype,
        });
    }
    let len = element_count(&entry.shape, name)?;
    let expected_bytes = len
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| InferError::Shape(format!("bf16 payload too large for {name}")))?;
    let payload_bytes = entry.data_offsets[1]
        .checked_sub(entry.data_offsets[0])
        .ok_or_else(|| InferError::Shape(format!("bf16 offsets reversed for {name}")))?;
    if payload_bytes != expected_bytes {
        return Err(InferError::Shape(format!(
            "tensor {name} BF16 shape={:?} expects {expected_bytes} bytes, got {}",
            entry.shape, payload_bytes
        )));
    }
    let file_offset = shard
        .data_start
        .checked_add(entry.data_offsets[0] as u64)
        .ok_or_else(|| InferError::Shape(format!("bf16 offset too large for {name}")))?;
    let (buffer, base) = if allow_view {
        metal.weight_view_from_file(
            &shard.path,
            file_offset,
            expected_bytes,
            std::mem::size_of::<u16>(),
        )?
    } else {
        let buffer =
            metal.weight_buffer_from_bf16_file(&shard.path, file_offset, expected_bytes)?;
        (buffer, 0)
    };
    Ok(MetalBf16Entry {
        buffer,
        base: base / std::mem::size_of::<u16>(),
        shape: entry.shape.clone(),
        len,
    })
}

fn is_moe_expert_weight(target: &str) -> bool {
    (target.contains(".mlp.switch_mlp.") || target.contains(".experts.switch_glu."))
        && target.ends_with(".weight")
}

#[cfg(gpu_metal)]
#[expect(
    clippy::too_many_arguments,
    reason = "packed view (buffer, base, length) and affine parameters stay explicit"
)]
fn quantized_expert_weights_from_metal_views(
    packed_shape: &[usize],
    packed_buffer: metal::Buffer,
    packed_base: usize,
    packed_len: usize,
    scales: MetalBf16Entry,
    biases: MetalBf16Entry,
    group_size: usize,
    bits: usize,
) -> Result<DecoderTensor> {
    let [experts, rows, packed_cols] = packed_shape else {
        return Err(InferError::Dimension(format!(
            "quantized expert weight expected rank 3, got {packed_shape:?}"
        )));
    };
    if group_size == 0 || bits == 0 {
        return Err(InferError::Config(format!(
            "invalid expert quantization: group_size={group_size}, bits={bits}"
        )));
    }
    let cols = packed_cols
        .checked_mul(32)
        .and_then(|value| value.checked_div(bits))
        .ok_or_else(|| InferError::Shape("quantized expert weight too large".to_string()))?;
    if cols % group_size != 0 {
        return Err(InferError::Shape(format!(
            "expert cols={cols} not divisible by group_size={group_size}"
        )));
    }
    let groups = cols / group_size;
    let expected_affine_shape = [*experts, *rows, groups];
    if scales.shape != expected_affine_shape || biases.shape != expected_affine_shape {
        return Err(InferError::Dimension(format!(
            "expert scales/biases expected {expected_affine_shape:?}, got scales={:?}, biases={:?}",
            scales.shape, biases.shape
        )));
    }
    let packed_stride = rows
        .checked_mul(*packed_cols)
        .ok_or_else(|| InferError::Shape("stride expert packed trop grand".to_string()))?;
    let affine_stride = rows
        .checked_mul(groups)
        .ok_or_else(|| InferError::Shape("stride expert affine trop grand".to_string()))?;
    let expected_packed_len = experts
        .checked_mul(packed_stride)
        .ok_or_else(|| InferError::Shape("stack packed expert trop grand".to_string()))?;
    if packed_len != expected_packed_len {
        return Err(InferError::Shape(format!(
            "expert packed stack expects {expected_packed_len} u32, got {packed_len}"
        )));
    }
    let affine_shape = [*rows, groups];
    let mut weights = Vec::with_capacity(*experts);
    for expert in 0..*experts {
        let packed_offset = expert
            .checked_mul(packed_stride)
            .and_then(|offset| offset.checked_add(packed_base))
            .ok_or_else(|| InferError::Shape("offset expert packed trop grand".to_string()))?;
        let affine_offset = expert
            .checked_mul(affine_stride)
            .ok_or_else(|| InferError::Shape("offset expert affine trop grand".to_string()))?;
        let affine_at = |base: usize| {
            affine_offset
                .checked_add(base)
                .ok_or_else(|| InferError::Shape("offset expert affine trop grand".to_string()))
        };
        let weight = AffineQuantizedTensor::new_metal_shared_bf16(
            &[*rows, *packed_cols],
            packed_buffer.clone(),
            packed_offset,
            packed_stride,
            &affine_shape,
            scales.buffer.clone(),
            affine_at(scales.base)?,
            affine_stride,
            &affine_shape,
            biases.buffer.clone(),
            affine_at(biases.base)?,
            affine_stride,
            group_size,
            bits,
        )?;
        weights.push(LinearWeight::AffineQuantized(weight));
    }
    Ok(DecoderTensor::ExpertLinearWeights {
        shape: vec![*experts, *rows, cols],
        weights,
    })
}

enum PackedWeight {
    CpuFile {
        file: std::fs::File,
        offset: u64,
    },
    #[cfg(gpu_metal)]
    Metal(metal::Buffer),
}

fn quantized_expert_weights_from_parts(
    packed_shape: &[usize],
    packed: PackedWeight,
    scales: Tensor,
    biases: Tensor,
    group_size: usize,
    bits: usize,
) -> Result<DecoderTensor> {
    let [experts, rows, packed_cols] = packed_shape else {
        return Err(InferError::Dimension(format!(
            "quantized expert weight expected rank 3, got {packed_shape:?}"
        )));
    };
    if scales.shape().len() != 3 || biases.shape().len() != 3 {
        return Err(InferError::Dimension(format!(
            "expert scales/biases expected rank 3, got scales={:?}, biases={:?}",
            scales.shape(),
            biases.shape()
        )));
    }
    if group_size == 0 {
        return Err(InferError::Shape(
            "zero expert quantization group_size".to_string(),
        ));
    }
    let cols = packed_cols
        .checked_mul(32)
        .and_then(|value| value.checked_div(bits))
        .ok_or_else(|| InferError::Shape("quantized expert weight too large".to_string()))?;
    if cols % group_size != 0 {
        return Err(InferError::Shape(format!(
            "expert cols={cols} not divisible by group_size={group_size}"
        )));
    }
    let groups = cols / group_size;
    if scales.shape() != [*experts, *rows, groups] || biases.shape() != [*experts, *rows, groups] {
        return Err(InferError::Dimension(format!(
            "expert scales/biases expected [{experts},{rows},{groups}], got scales={:?}, biases={:?}",
            scales.shape(),
            biases.shape()
        )));
    }
    let packed_stride = rows
        .checked_mul(*packed_cols)
        .ok_or_else(|| InferError::Shape("stride expert packed trop grand".to_string()))?;
    let affine_stride = rows
        .checked_mul(groups)
        .ok_or_else(|| InferError::Shape("stride expert affine trop grand".to_string()))?;
    let mut weights = Vec::with_capacity(*experts);
    for expert in 0..*experts {
        let packed_start = expert
            .checked_mul(packed_stride)
            .ok_or_else(|| InferError::Shape("offset expert packed trop grand".to_string()))?;
        let affine_start = expert
            .checked_mul(affine_stride)
            .ok_or_else(|| InferError::Shape("offset expert affine trop grand".to_string()))?;
        let scales_slice = scales
            .data()
            .get(affine_start..affine_start + affine_stride)
            .ok_or_else(|| InferError::Shape(format!("invalid scales slice for expert {expert}")))?
            .to_vec();
        let biases_slice = biases
            .data()
            .get(affine_start..affine_start + affine_stride)
            .ok_or_else(|| InferError::Shape(format!("invalid biases slice for expert {expert}")))?
            .to_vec();
        let scales = Tensor::from_vec(vec![*rows, groups], scales_slice)
            .map_err(|err| InferError::Shape(format!("scales expert {expert} invalides: {err}")))?;
        let biases = Tensor::from_vec(vec![*rows, groups], biases_slice)
            .map_err(|err| InferError::Shape(format!("biases expert {expert} invalides: {err}")))?;
        let weight = match &packed {
            #[cfg(gpu_metal)]
            PackedWeight::Metal(buffer) => AffineQuantizedTensor::new_metal_shared(
                &[*rows, *packed_cols],
                buffer.clone(),
                packed_start,
                packed_stride,
                scales,
                biases,
                group_size,
                bits,
            )?,
            PackedWeight::CpuFile { file, offset } => AffineQuantizedTensor::new(
                &[*rows, *packed_cols],
                crate::safetensor::read_u32_at(
                    file,
                    offset
                        .checked_add((packed_start * 4) as u64)
                        .ok_or_else(|| InferError::Shape("offset expert trop grand".to_string()))?,
                    packed_stride * 4,
                    "expert packed",
                )?,
                scales,
                biases,
                group_size,
                bits,
            )?,
        };
        weights.push(LinearWeight::AffineQuantized(weight));
    }
    Ok(DecoderTensor::ExpertLinearWeights {
        shape: vec![*experts, *rows, cols],
        weights,
    })
}

fn tensor_from_named_entry(
    headers: &[ShardHeader],
    entries: &HashMap<String, TensorEntryRef>,
    name: &str,
) -> Result<Tensor> {
    let entry_ref = entries
        .get(name)
        .ok_or_else(|| InferError::MissingWeight(name.to_string()))?;
    let shard = headers
        .get(entry_ref.shard_index)
        .ok_or_else(|| InferError::Shape("invalid shard index".to_string()))?;
    let entry = &entry_ref.entry;
    let len = entry.payload_len(name)?;
    let offset = shard
        .data_start
        .checked_add(entry.data_offsets[0] as u64)
        .ok_or_else(|| InferError::Shape("offset safetensors trop grand".to_string()))?;
    let file = std::fs::File::open(&shard.path).map_err(|source| InferError::Io {
        path: shard.path.clone(),
        source,
    })?;
    Tensor::from_vec(
        entry.shape.clone(),
        crate::safetensor::read_dense_f32_at(&file, offset, len, entry.dtype, name)?,
    )
}

pub(super) fn is_fp8_weight(dtype: Dtype, source: &str) -> bool {
    matches!(dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2) && source.ends_with(".weight")
}

pub(super) fn apply_fp8_weight_scale_inv(
    spec: &TensorSpec,
    tensor: Tensor,
    headers: &[ShardHeader],
    entries: &HashMap<String, TensorEntryRef>,
) -> Result<Tensor> {
    let scale_key = replace_weight_suffix(&spec.source, ".weight_scale_inv")?;
    let Some(entry_ref) = entries.get(&scale_key) else {
        return Ok(tensor);
    };
    let shard = headers
        .get(entry_ref.shard_index)
        .ok_or_else(|| InferError::Shape("invalid shard index".to_string()))?;
    let entry = &entry_ref.entry;
    let bytes = read_entry_bytes(shard, entry)?;
    let scales = bytes_to_dense_f32(&bytes, entry.dtype, &scale_key)?;
    apply_fp8_scales(tensor, &scales, &entry.shape, &scale_key, FP8_SCALE_BLOCK)
}

pub(super) fn apply_fp8_scales(
    tensor: Tensor,
    scales: &[f32],
    scale_shape: &[usize],
    scale_key: &str,
    block: usize,
) -> Result<Tensor> {
    let shape = tensor.shape().to_vec();
    let mut data = tensor.into_data();
    crate::safetensor::apply_fp8_block_scales_in_place(
        &mut data,
        &shape,
        scales,
        scale_shape,
        scale_key,
        block,
    )?;
    Tensor::from_vec(shape, data)
}

fn replace_weight_suffix(source: &str, suffix: &str) -> Result<String> {
    let base = source.strip_suffix(".weight").ok_or_else(|| {
        InferError::Config(format!("quantized weight without .weight suffix: {source}"))
    })?;
    Ok(format!("{base}{suffix}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantization::bytes_to_u32;

    #[test]
    fn tiny_shard_rejects_large_payload_before_allocation() -> Result<()> {
        let file = tempfile::NamedTempFile::new().expect("invariant: temporary file");
        let len = usize::MAX - 3;
        let header = serde_json::json!({"x.weight": {
            "dtype": "F32", "shape": [1, len / 4], "data_offsets": [0, len]
        }})
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        std::fs::write(file.path(), bytes).expect("invariant: fixture written");
        let shard = super::super::read_shard_header(file.path())?;
        let error = read_entry_bytes(&shard, &shard.tensors["x.weight"]);
        assert!(matches!(error, Err(InferError::Shape(_))));
        Ok(())
    }

    #[test]
    fn unpacked_cols_rejects_zero_bits_or_group_size() {
        // Regression: a malformed quantization override (bits=0 or
        // group_size=0) must return an error, never panic (modulo by zero).
        assert!(unpacked_cols(64, 32, 0).is_err());
        assert!(unpacked_cols(64, 0, 4).is_err());
        // Nominal case: 64 packed_cols × 32 / 4 bits = 512 cols, divisible by 32.
        assert_eq!(
            unpacked_cols(64, 32, 4).expect("invariant: valid quant config"),
            512
        );
    }

    #[test]
    fn affine_bits_follow_scales_shape() {
        // flint: embedding [V, 2048] in 8 bits (512 u32, 32 groups of 64),
        // lm_head [V, 2048] in 4 bits (256 u32, 32 groups).
        assert_eq!(deduce_affine_bits(Some(512), Some(32), 64), Some(8));
        assert_eq!(deduce_affine_bits(Some(256), Some(32), 64), Some(4));
        assert_eq!(deduce_affine_bits(Some(96), Some(16), 64), Some(3));
        // Unknown width or missing shapes: no deduction.
        assert_eq!(deduce_affine_bits(Some(7), Some(1), 32), None);
        assert_eq!(deduce_affine_bits(Some(256), None, 64), None);
        assert_eq!(deduce_affine_bits(Some(256), Some(0), 64), None);
    }

    #[test]
    fn u8_packed_entry_reads_as_u32_view() {
        let entry = ShardTensorEntry {
            dtype: Dtype::U8,
            shape: vec![3, 256, 1024],
            data_offsets: [10, 10 + 3 * 256 * 1024],
        };
        let packed = packed_u32_entry(&entry, "x.weight")
            .expect("invariant: valid U8")
            .expect("invariant: packed weight");
        assert_eq!(packed.dtype, Dtype::U32);
        assert_eq!(packed.shape, vec![3, 256, 256]);
        assert_eq!(packed.data_offsets, entry.data_offsets);
        // The same bytes decoded as U32 give the little-endian words.
        let bytes = [0x21_u8, 0x43, 0x65, 0x87, 0xa9, 0xcb, 0xed, 0x0f];
        assert_eq!(
            bytes_to_u32(&bytes, "x.weight").expect("invariant: 8 bytes"),
            vec![0x8765_4321, 0x0fed_cba9]
        );
        let ragged = ShardTensorEntry {
            shape: vec![2, 6],
            ..entry.clone()
        };
        assert!(packed_u32_entry(&ragged, "x.weight").is_err());
        assert!(packed_u32_entry(&entry, "x.scales")
            .expect("invariant: non-weight")
            .is_none());
    }
}

fn micro_contract_shape(
    spec: &TensorSpec,
    entry: &ShardTensorEntry,
    entries: &HashMap<String, TensorEntryRef>,
    mode: crate::MicroMode,
) -> Result<Vec<usize>> {
    // `packed_u32_entry` already normalizes U8 packing. Any other dtype
    // would reread bytes at the wrong width.
    if entry.dtype != Dtype::U32 {
        return Err(InferError::UnsupportedDtype {
            name: spec.source.clone(),
            dtype: entry.dtype,
        });
    }
    let [rows, packed_cols] = entry.shape.as_slice() else {
        return Err(InferError::Dimension(format!(
            "weight {} expected rank 2, got {:?}",
            mode.name(),
            entry.shape
        )));
    };
    let cols = unpacked_cols(*packed_cols, mode.group_size(), mode.bits())?;
    if *rows == 0 || cols == 0 {
        return Err(InferError::Shape("empty micro matrix".into()));
    }
    let scales_key = replace_weight_suffix(&spec.source, ".scales")?;
    let scales = &entries
        .get(&scales_key)
        .ok_or_else(|| InferError::MissingWeight(scales_key.clone()))?
        .entry;
    if scales.dtype != Dtype::U8 {
        return Err(InferError::UnsupportedDtype {
            name: scales_key,
            dtype: scales.dtype,
        });
    }
    expect_entry_shape(&scales_key, scales, &[*rows, cols / mode.group_size()])?;
    let biases_key = replace_weight_suffix(&spec.source, ".biases")?;
    if entries.contains_key(&biases_key) {
        return Err(InferError::Config(format!(
            "{} forbids affine biases: {biases_key}",
            mode.name()
        )));
    }
    Ok(vec![*rows, cols])
}

#[cfg(test)]
mod micro_tests {
    use super::*;

    #[test]
    fn micro_headers_require_u8_scales_without_biases() -> Result<()> {
        let spec = TensorSpec {
            source: "model.proj.weight".into(),
            target: "proj.weight".into(),
            required: true,
        };
        for mode in [
            crate::MicroMode::Mxfp4,
            crate::MicroMode::Nvfp4,
            crate::MicroMode::Mxfp8,
        ] {
            let k = 64;
            let packed = ShardTensorEntry {
                dtype: Dtype::U32,
                shape: vec![3, k * mode.bits() / 32],
                data_offsets: [0, 3 * k * mode.bits() / 8],
            };
            let scales = ShardTensorEntry {
                dtype: Dtype::U8,
                shape: vec![3, k / mode.group_size()],
                data_offsets: [0, 3 * k / mode.group_size()],
            };
            let key = "model.proj.scales".to_owned();
            let mut entries = HashMap::from([(
                key.clone(),
                TensorEntryRef {
                    shard_index: 0,
                    entry: scales.clone(),
                },
            )]);
            assert_eq!(
                micro_contract_shape(&spec, &packed, &entries, mode)?,
                vec![3, 64]
            );
            let mut wrong = packed.clone();
            wrong.dtype = Dtype::I32;
            assert!(matches!(
                micro_contract_shape(&spec, &wrong, &entries, mode),
                Err(InferError::UnsupportedDtype { .. })
            ));
            entries
                .get_mut(&key)
                .expect("invariant: scales present")
                .entry
                .dtype = Dtype::BF16;
            assert!(matches!(
                micro_contract_shape(&spec, &packed, &entries, mode),
                Err(InferError::UnsupportedDtype { .. })
            ));
            entries
                .get_mut(&key)
                .expect("invariant: scales present")
                .entry = scales.clone();
            entries.insert(
                "model.proj.biases".into(),
                TensorEntryRef {
                    shard_index: 0,
                    entry: scales,
                },
            );
            assert!(micro_contract_shape(&spec, &packed, &entries, mode).is_err());
            entries.clear();
            assert!(matches!(
                micro_contract_shape(&spec, &packed, &entries, mode),
                Err(InferError::MissingWeight(_))
            ));
        }
        Ok(())
    }
    #[test]
    fn micro_loads_packed_weights_and_scales_from_distinct_shards() -> Result<()> {
        for mode in [
            crate::MicroMode::Mxfp4,
            crate::MicroMode::Nvfp4,
            crate::MicroMode::Mxfp8,
        ] {
            let k = mode.group_size();
            let words = 2 * k * mode.bits() / 32;
            let word = if mode.bits() == 4 {
                0x2222_2222u32
            } else {
                0x3838_3838u32
            };
            let data: Vec<u8> = (0..words).flat_map(|_| word.to_le_bytes()).collect();
            let scale_data = if mode == crate::MicroMode::Nvfp4 {
                vec![56u8, 64]
            } else {
                vec![127u8, 128]
            };
            let dir = tempfile::tempdir().expect("invariant: test directory");
            let weight_path = dir.path().join("weights.bin");
            let scales_path = dir.path().join("scales.bin");
            std::fs::write(&weight_path, &data).expect("invariant: synthetic weights");
            std::fs::write(&scales_path, &scale_data).expect("invariant: synthetic scales");
            let packed = ShardTensorEntry {
                dtype: Dtype::U32,
                shape: vec![2, words / 2],
                data_offsets: [0, data.len()],
            };
            let scales = ShardTensorEntry {
                dtype: Dtype::U8,
                shape: vec![2, 1],
                data_offsets: [0, 2],
            };
            let headers = vec![
                ShardHeader {
                    path: weight_path,
                    data_start: 0,
                    tensors: HashMap::new(),
                },
                ShardHeader {
                    path: scales_path,
                    data_start: 0,
                    tensors: HashMap::new(),
                },
            ];
            let entries = HashMap::from([(
                "model.proj.scales".into(),
                TensorEntryRef {
                    shard_index: 1,
                    entry: scales,
                },
            )]);
            let mut config = super::super::test_fixtures::test_config();
            config.quantization = Some(
                serde_json::from_value(
                    serde_json::json!({"mode":mode.name(),"bits":mode.bits(),"group_size":k}),
                )
                .expect("invariant: synthetic configuration"),
            );
            let spec = TensorSpec {
                source: "model.proj.weight".into(),
                target: "proj.weight".into(),
                required: true,
            };
            let loaded = quantized_tensor_from_entry(
                &config,
                &spec,
                &packed,
                &headers[0],
                &headers,
                &entries,
                &DecoderLoadContext::cpu(),
            )?;
            let DecoderTensor::LinearWeight(LinearWeight::MicroScaled(weight)) = loaded else {
                return Err(InferError::Config("mauvais stockage micro".into()));
            };
            assert_eq!(weight.row(0)?, vec![1.0; k]);
            assert_eq!(weight.row(1)?, vec![2.0; k]);
        }
        Ok(())
    }
}
