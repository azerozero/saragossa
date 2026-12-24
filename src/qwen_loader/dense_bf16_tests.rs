use super::*;

fn load_bits(bits: &[u16], context: &DecoderLoadContext<'_>) -> DecoderTensor {
    let bytes: Vec<u8> = bits.iter().flat_map(|value| value.to_le_bytes()).collect();
    let view = safetensors::tensor::TensorView::new(Dtype::BF16, vec![2, bits.len() / 2], &bytes)
        .expect("invariant: even bf16 fixture");
    let file = tempfile::NamedTempFile::new().expect("invariant: temporary file");
    let name = "lm_head.weight";
    std::fs::write(
        file.path(),
        safetensors::serialize([(name, view)], None).expect("invariant: serializable fixture"),
    )
    .expect("invariant: fixture write");
    let headers =
        read_shard_headers(&[file.path().to_path_buf()]).expect("invariant: valid header");
    let entries = index_shard_entries(&headers).expect("invariant: valid index");
    let spec = TensorSpec {
        source: name.to_string(),
        target: name.to_string(),
        required: true,
    };
    tensor_from_entry(
        &test_fixtures::test_config(),
        &spec,
        &entries[name],
        &headers,
        &entries,
        context,
    )
    .expect("invariant: loadable fixture")
}

#[test]
fn dense_bf16_cpu_fallback_preserves_file_bits() {
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    let DecoderTensor::Dense(tensor) = load_bits(&bits, &DecoderLoadContext::cpu()) else {
        panic!("the CPU context must keep f32 storage");
    };
    let actual: Vec<u32> = tensor.data().iter().map(|value| value.to_bits()).collect();
    let expected: Vec<u32> = bits.iter().map(|value| u32::from(*value) << 16).collect();
    assert_eq!(actual, expected);
}

#[cfg(gpu_metal)]
#[test]
#[ignore = "synthetic Metal file load requires SARAGOSSA_RUST_SINGLE_COPY_WEIGHTS=1"]
fn dense_bf16_file_storage_has_no_f32_copy() -> Result<()> {
    let metal = crate::MetalExecutor::new()?;
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    let DecoderTensor::LinearWeight(LinearWeight::DenseBf16(weight)) =
        load_bits(&bits, &DecoderLoadContext::metal(&metal))
    else {
        panic!("shared dense bf16 storage expected");
    };
    assert_eq!(weight.data(), bits);
    assert_eq!(weight.buffer().length(), (bits.len() * 2) as u64);
    assert_eq!(
        weight.clone().buffer().contents(),
        weight.buffer().contents()
    );
    let resolved = metal
        .resolve_linear_weight_buffers(&LinearWeight::DenseBf16(weight.clone()), "test_bf16")?;
    let crate::metal_backend::MetalLinearWeightBuffers::DenseBf16 { rhs, .. } = resolved else {
        panic!("the resident dispatch must keep bf16 storage");
    };
    assert_eq!(rhs.contents(), weight.buffer().contents());
    // The tied head also shares the same payload, without a matrix clone.
    let mut tensors = HashMap::from([(
        EMBED_TOKENS_WEIGHT.to_string(),
        DecoderTensor::LinearWeight(LinearWeight::DenseBf16(weight.clone())),
    )]);
    tie_lm_head_to_embeddings(&test_fixtures::tied_test_config(), &mut tensors);
    let DecoderTensor::LinearWeight(LinearWeight::DenseBf16(head)) = &tensors[LM_HEAD_WEIGHT]
    else {
        panic!("tied bf16 head expected");
    };
    assert_eq!(head.buffer().contents(), weight.buffer().contents());
    Ok(())
}

#[cfg(gpu_metal)]
#[test]
#[ignore = "synthetic Metal file load requires SARAGOSSA_RUST_SINGLE_COPY_WEIGHTS=0"]
fn dense_bf16_kill_switch_keeps_f32() -> Result<()> {
    let metal = crate::MetalExecutor::new()?;
    let DecoderTensor::Dense(tensor) =
        load_bits(&[0x3f80, 0xc000], &DecoderLoadContext::metal(&metal))
    else {
        panic!("the kill-switch must keep f32 storage");
    };
    assert_eq!(tensor.data(), &[1.0, -2.0]);
    Ok(())
}
