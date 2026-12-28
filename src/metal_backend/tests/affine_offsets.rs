// Both weights have the same bytes, never two distinct quantizations.
// The sentinels change between two attempts: a read of the prefix or of
// neighboring blocks that contributes to the result must break the bit-exact equality.
fn offset_weight(
    metal: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    offsets: [usize; 3],
    sentinel: u16,
) -> Result<AffineQuantizedTensor> {
    let data = [
        bytemuck::cast_slice::<u32, u16>(weight.packed_data()).to_vec(),
        super::buffers::f32_slice_to_bf16(weight.scales_f32().as_ref()),
        super::buffers::f32_slice_to_bf16(weight.biases_f32().as_ref()),
    ];
    let mut buffers = Vec::new();
    for (data, offset) in data.iter().zip(offsets) {
        let mut guarded = vec![sentinel; offset / 2];
        guarded.extend_from_slice(data);
        guarded.extend_from_slice(&[sentinel; 256]);
        buffers.push(metal.buffer_from_slice(&guarded, "offset_guarded_weight")?);
    }
    let mut alias = weight.clone();
    alias.set_packed_metal_view(buffers[0].clone(), offsets[0] / 4)?;
    alias.set_affine_metal_views(
        buffers[1].clone(),
        offsets[1] / 2,
        buffers[2].clone(),
        offsets[2] / 2,
    )?;
    Ok(alias)
}

struct OffsetKernelGuard;

impl Drop for OffsetKernelGuard {
    fn drop(&mut self) {
        super::matmul_select::OFFSET_TEST_KERNEL.with(|value| value.set(None));
        super::profiling::OFFSET_TEST_DISPATCHES.with(|value| *value.borrow_mut() = None);
    }
}

fn offset_dispatch(
    metal: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    batch: usize,
    resident: bool,
) -> Result<(Vec<u32>, Vec<String>)> {
    let (out_dim, in_dim) = (weight.shape()[0], weight.shape()[1]);
    let lhs = metal.upload_f32_buffer(
        &(0..batch * in_dim)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03125)
            .collect::<Vec<_>>(),
        "offset_lhs",
    )?;
    let count = batch * out_dim;
    let output = metal.upload_f32_buffer(&vec![-12345.0; count + 32], "offset_output")?;
    let weight = LinearWeight::AffineQuantized(weight.clone());
    let mut owned = Vec::new();
    let cb = metal.queue.new_command_buffer();
    let encoder = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(encoder);
    super::profiling::OFFSET_TEST_DISPATCHES.with(|value| *value.borrow_mut() = Some(Vec::new()));
    if resident {
        let buffers = metal.resolve_linear_weight_buffers(&weight, "offset_resident")?;
        metal
            .encode_matmul_weight_buffers(encoder, &lhs, batch, in_dim, &buffers, &output, false)?;
    } else {
        metal.encode_matmul_weight(encoder, &mut owned, &lhs, batch, in_dim, &weight, &output)?;
    }
    guard.end();
    commit_and_wait(cb)?;
    let trace = super::profiling::OFFSET_TEST_DISPATCHES
        .with(|value| value.borrow_mut().take())
        .expect("invariant: capture active");
    let mut bits = super::byte_helpers::read_u32_buffer(&output, count + 32)?;
    assert!(bits[count..].iter().all(|v| *v == (-12345.0_f32).to_bits()));
    bits.truncate(count);
    assert!(bits
        .iter()
        .all(|v| f32::from_bits(*v).is_finite() && *v != (-12345.0_f32).to_bits()));
    Ok((bits, trace))
}

#[test]
fn affine_offsets_alignment_without_device() {
    use AffineMatmulKernel::*;
    for kernel in [
        Qmm2,
        QmvT,
        Skinny,
        Qmm8,
        QmmNaFusedTiledU4,
        QmmNaFusedTiledU4Align64,
        QmmNaFusedTiledUb,
        FastQmvU4,
        FastQmvU4Align64,
        FastQmvU2,
        FastQmvU3,
        FastQmvU5,
        FastQmvU6,
        QmmBatchedU6,
        FastQmvOneU8,
        QmmNaFusedTiledU8,
        QmmNaU8Gs128,
        QmmNaDequant,
        FastQmvU8,
        FastQmvU8Align64,
    ] {
        assert_eq!(kernel.with_offsets(0, 0, 0), kernel);
        assert_eq!(kernel.with_offsets(64, 128, 192), kernel);
        assert_eq!(
            kernel.with_offsets(10240 * 2560, 10240 * 320, 10240 * 320),
            kernel
        );
        assert_eq!(kernel.with_offsets(1, 0, 0), Fallback);
        assert_eq!(kernel.with_offsets(0, 1, 0), Fallback);
        assert_eq!(kernel.with_offsets(0, 0, 1), Fallback);
        let vector = matches!(kernel, QmmNaFusedTiledU4 | QmmNaFusedTiledU4Align64);
        assert_eq!(
            kernel.with_offsets(4, 2, 6),
            if vector { Fallback } else { kernel }
        );
        assert_eq!(kernel.with_offsets(16, 2, 6), kernel);
    }
}

#[test]
#[ignore = "Metal device with NA pipelines required; synthetic weights"]
fn affine_offsets_fast_kernels_bit_exact() -> Result<()> {
    use AffineMatmulKernel::*;
    let mut metal = MetalExecutor::new()?;
    metal.qwen_ops = crate::runtime_flags::QwenOps::resolve();
    let _reset = OffsetKernelGuard;
    // (kernel, bits, group_size, M, N, K). Minimal sizes, N and K edges
    // included; the two bf16/x3 branches of tiled u4 are distinct.
    for (kernel, bits, gs, m, n, k) in [
        (Qmm2, 4, 64, 2, 64, 512),
        (Qmm2, 3, 64, 2, 64, 512),
        (Qmm2, 8, 64, 2, 64, 512),
        (Qmm2, 8, 128, 2, 64, 512),
        (Qmm8, 4, 64, 7, 64, 512),
        (QmvT, 4, 64, 3, 64, 512),
        (QmvT, 4, 64, 3, 64, 8704),
        (QmvT, 4, 64, 3, 65536, 512),
        (QmvT, 4, 64, 16, 64, 512),
        (Skinny, 4, 64, 7, 64, 512),
        (Skinny, 3, 64, 7, 64, 512),
        (Skinny, 3, 64, 9, 96, 1536),
        (Skinny, 2, 64, 7, 64, 512),
        (QmmNaFusedTiledU4, 4, 64, 17, 2048, 2048),
        (QmmNaFusedTiledU4, 4, 64, 17, 64, 512),
        (QmmNaFusedTiledU4Align64, 4, 64, 17, 64, 576),
        (QmmNaFusedTiledUb, 3, 64, 40, 2048, 2048),
        (QmmNaFusedTiledUb, 5, 64, 40, 2048, 2048),
        (QmmNaFusedTiledUb, 6, 64, 40, 2048, 2048),
        (FastQmvU4, 4, 64, 1, 64, 512),
        (FastQmvU4, 4, 64, 1, 13, 512),
        (FastQmvU4Align64, 4, 64, 1, 13, 576),
        (FastQmvU2, 2, 64, 1, 8, 256),
        (FastQmvU2, 2, 64, 1, 64, 512),
        (FastQmvU3, 3, 64, 1, 64, 512),
        (FastQmvU3, 3, 64, 1, 16, 768),
        (FastQmvU5, 5, 64, 3, 13, 192),
        (FastQmvU5, 5, 64, 1, 64, 512),
        (FastQmvU6, 6, 64, 1, 13, 512),
        (FastQmvU6, 6, 64, 1, 64, 512),
        (FastQmvU5, 5, 64, 3, 8, 1024),
        (FastQmvU6, 6, 64, 3, 8, 1024),
        (QmmBatchedU6, 6, 64, 2, 13, 512),
        (QmmBatchedU6, 6, 64, 7, 64, 512),
        (QmmBatchedU6, 6, 64, 8, 64, 512),
        (QmmBatchedU6, 6, 64, 9, 13, 512),
        (QmmBatchedU6, 6, 64, 17, 64, 512),
        (FastQmvOneU8, 8, 64, 1, 1, 512),
        (FastQmvU8, 8, 64, 1, 64, 512),
        (FastQmvU8, 8, 128, 1, 64, 512),
        (FastQmvU8, 8, 128, 1, 24, 512),
        (FastQmvU8, 8, 64, 1, 24, 512),
        (FastQmvU8Align64, 8, 64, 1, 24, 576),
        (QmmNaFusedTiledU8, 8, 64, 17, 64, 512),
        (QmmNaFusedTiledU8, 8, 128, 17, 64, 512),
        (QmmNaU8Gs128, 8, 128, 16, 64, 512),
        (QmmNaDequant, 8, 64, 16, 64, 512),
        (QmmNaDequant, 5, 64, 32, 13, 512),
        (QmmNaDequant, 6, 64, 33, 64, 512),
    ] {
        let weight = match (kernel, bits) {
            // The tiled u3/u5/u6 GEMM shares the weight of the dedicated CPU oracle.
            (QmmNaFusedTiledUb, _) => test_affine_varied_u356(bits, n, k)?,
            (_, 2) => test_affine_mlx_u2(n, k)?,
            (_, 3) => test_affine_mlx_u3(n, k)?,
            (_, 4) => test_affine_varied_group(n, k, gs)?,
            (_, 5) => test_affine_varied_u5(n, k)?,
            (_, 6) => test_affine_varied_u6(n, k)?,
            _ => test_affine_varied_u8_group(n, k, gs)?,
        };
        super::matmul_select::OFFSET_TEST_KERNEL.with(|value| value.set(Some(kernel)));
        for resident in [false, true] {
            // QmmNaDequant is an owned path only; the resident path keeps its
            // historical fallback. Testing it as fast would hide a regression.
            if resident && kernel == QmmNaDequant {
                continue;
            }
            let reference = offset_dispatch(&metal, &weight, m, resident)?;
            assert!(!reference.1.is_empty(), "{kernel:?}");
            assert!(
                reference
                    .1
                    .iter()
                    .all(|t| !t.starts_with("affine_matmul_rhs_t")),
                "{kernel:?}"
            );
            for sentinel in [0x7fc1, 0xdead] {
                let shifted = offset_weight(&metal, &weight, [64, 128, 192], sentinel)?;
                let views = [
                    shifted.packed_metal_view(),
                    shifted.scales_metal_view(),
                    shifted.biases_metal_view(),
                ];
                let snapshots = views
                    .iter()
                    .map(|v| {
                        let (b, _) = v.expect("invariant: vue Metal");
                        super::byte_helpers::read_u16_buffer(b, b.length() as usize / 2)
                    })
                    .collect::<Result<Vec<_>>>()?;
                assert_eq!(
                    offset_dispatch(&metal, &shifted, m, resident)?,
                    reference,
                    "{kernel:?} resident={resident} M={m} N={n} K={k}"
                );
                for (view, snapshot) in views.iter().zip(snapshots) {
                    let (b, _) = view.expect("invariant: vue Metal");
                    assert_eq!(
                        super::byte_helpers::read_u16_buffer(b, b.length() as usize / 2)?,
                        snapshot
                    );
                }
            }
            if matches!(
                kernel,
                QmmBatchedU6 | FastQmvU5 | FastQmvU6 | QmmNaDequant | Skinny | QmmNaFusedTiledUb
            ) {
                // Minimal uint/bfloat alignment, no vector alignment.
                let shifted = offset_weight(&metal, &weight, [4, 2, 6], 0xdead)?;
                assert_eq!(offset_dispatch(&metal, &shifted, m, resident)?, reference);
            }
            if matches!(kernel, QmmNaFusedTiledU4 | QmmNaFusedTiledU4Align64) {
                // 4 is valid for the uint* fallback, but not for the NA uint4.
                let misaligned = offset_weight(&metal, &weight, [4, 2, 6], 0x7fc1)?;
                let result = offset_dispatch(&metal, &misaligned, m, resident)?;
                assert_eq!(
                    result.1,
                    vec![format!("affine_matmul_rhs_t_u32_f32 M={m} N={n} K={k}")]
                );
                super::matmul_select::OFFSET_TEST_KERNEL.with(|value| value.set(Some(Fallback)));
                assert_eq!(result, offset_dispatch(&metal, &weight, m, resident)?);
                super::matmul_select::OFFSET_TEST_KERNEL.with(|value| value.set(Some(kernel)));
            }
        }
    }
    Ok(())
}

/// The MTP indexer needs only the key at the end of its fused projection.
/// Start with nonzero offsets so replacing an existing view is detectable.
#[test]
#[ignore = "synthetic Metal QMV with weight offsets"]
fn affine_qmv_suffix_matches_full_projection_bitwise() -> Result<()> {
    let mut metal = MetalExecutor::new()?;
    metal.qwen_ops = crate::runtime_flags::QwenOps::resolve();
    let _reset = OffsetKernelGuard;
    let (n, k, first) = (640, 2048, 512);
    let lhs = metal.upload_f32_buffer(
        &(0..66 * k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03125)
            .collect::<Vec<_>>(),
        "suffix_lhs",
    )?;
    let sentinel = -12345.0_f32;
    for (kernel, weight) in [
        (AffineMatmulKernel::FastQmvU8, test_affine_varied_u8(n, k)?),
        (AffineMatmulKernel::FastQmvU4, test_affine_varied(n, k)?),
        (AffineMatmulKernel::Fallback, test_affine_varied_u8(n, k)?),
    ] {
        super::matmul_select::OFFSET_TEST_KERNEL.with(|value| value.set(Some(kernel)));
        let shifted = offset_weight(&metal, &weight, [64, 128, 192], 0x7fc1)?;
        let buffers = metal.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(shifted),
            "suffix_weight",
        )?;
        for rows in [1, 2, 16, 32, 65, 66] {
            let (full, _) = offset_dispatch(&metal, &weight, rows, true)?;
            let len = rows * (n - first);
            let output = metal.upload_f32_buffer(&vec![sentinel; rows * n], "suffix_output")?;
            let cb = metal.queue.new_command_buffer();
            let encoder = cb.new_compute_command_encoder();
            let guard = EncoderEndGuard::new(encoder);
            let written =
                metal.encode_affine_qmv_rows(encoder, &lhs, rows, k, &buffers, &output, first)?;
            guard.end();
            commit_and_wait(cb)?;
            assert_eq!(written, n - first);
            let got = super::byte_helpers::read_u32_buffer(&output, rows * n)?;
            for (row, want) in got[..len].chunks_exact(written).zip(full.chunks_exact(n)) {
                assert_eq!(row, &want[first..], "{kernel:?}, rows={rows}");
            }
            assert!(got[len..].iter().all(|&v| v == sentinel.to_bits()));
        }
    }
    Ok(())
}

#[test]
#[ignore = "Metal device with NA pipelines required; synthetic weights, no override"]
fn affine_offsets_natural_selection_and_standalone() -> Result<()> {
    let mut metal = MetalExecutor::new()?;
    metal.qwen_ops = crate::runtime_flags::QwenOps::resolve();
    let _reset = OffsetKernelGuard;
    for bits in [2, 3, 4, 6, 8] {
        let weight = match bits {
            2 => test_affine_mlx_u2(64, 512)?,
            3 => test_affine_mlx_u3(64, 512)?,
            4 => test_affine_varied(64, 512)?,
            6 => test_affine_varied_u6(64, 512)?,
            _ => test_affine_varied_u8(64, 512)?,
        };
        let shifted = offset_weight(&metal, &weight, [64, 128, 192], 0x7fc1)?;
        for batch in [1, 2, 3, 8, 17] {
            for resident in [false, true] {
                let reference = offset_dispatch(&metal, &weight, batch, resident)?;
                assert!(reference
                    .1
                    .iter()
                    .all(|t| !t.starts_with("affine_matmul_rhs_t")));
                assert_eq!(
                    offset_dispatch(&metal, &shifted, batch, resident)?,
                    reference
                );
            }
            let input = Tensor::from_vec(
                vec![batch, 512],
                (0..batch * 512)
                    .map(|i| (i % 19) as f32 * 0.03125)
                    .collect(),
            )?;
            let standalone = |weight: &AffineQuantizedTensor| -> Result<(Vec<u32>, Vec<String>)> {
                super::profiling::OFFSET_TEST_DISPATCHES
                    .with(|value| *value.borrow_mut() = Some(Vec::new()));
                let output = metal.matmul_rhs_t_affine(&input, weight)?;
                let trace = super::profiling::OFFSET_TEST_DISPATCHES
                    .with(|value| value.borrow_mut().take())
                    .expect("invariant: capture active");
                assert!(!trace.is_empty());
                assert!(trace.iter().all(|t| !t.starts_with("affine_matmul_rhs_t")));
                Ok((output.data().iter().map(|v| v.to_bits()).collect(), trace))
            };
            assert_eq!(standalone(&weight)?, standalone(&shifted)?);
        }
    }
    // Shape of z large enough for the nominal NA prefill (not x3).
    let weight = test_affine_varied(2048, 5120)?;
    let shifted = offset_weight(&metal, &weight, [64, 128, 192], 0xdead)?;
    for resident in [false, true] {
        // The selector reserves the NA GEMM for batches of at least one tile.
        let reference = offset_dispatch(&metal, &weight, 128, resident)?;
        assert!(reference
            .1
            .iter()
            .any(|t| t.starts_with("gemm_nax_coop_qb_tiled_u4 ")));
        assert_eq!(offset_dispatch(&metal, &shifted, 128, resident)?, reference);
    }
    Ok(())
}

#[cfg(feature = "devtools")]
#[test]
#[ignore = "Metal device required; residual pairwise p2 path"]
fn affine_offsets_residual_bit_exact() -> Result<()> {
    use crate::runtime_flags::pairwise::{Case, Guard};
    let mut metal = MetalExecutor::new()?;
    metal.qwen_ops = crate::runtime_flags::QwenOps::resolve();
    let _p2 = Guard::set(
        Case {
            p2: true,
            ..Case::default()
        },
        false,
    )?;
    let weight = test_affine_varied(64, 512)?;
    let lhs = metal.upload_f32_buffer(&vec![0.125; 512], "offset_residual_lhs")?;
    let residual = metal.upload_f32_buffer(&vec![1.25; 64], "offset_residual")?;
    let run = |weight: &AffineQuantizedTensor| -> Result<Vec<u32>> {
        let buffers = metal.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(weight.clone()),
            "offset_residual_weight",
        )?;
        let output = metal.upload_f32_buffer(&[-12345.0; 96], "offset_residual_output")?;
        let cb = metal.queue.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        assert!(metal.encode_qmv_u4_residual_buffers(
            encoder, &lhs, &buffers, &residual, &output, 512, 64
        )?);
        guard.end();
        commit_and_wait(cb)?;
        let bits = super::byte_helpers::read_u32_buffer(&output, 96)?;
        assert!(bits[64..].iter().all(|v| *v == (-12345.0_f32).to_bits()));
        Ok(bits)
    };
    let reference = run(&weight)?;
    for sentinel in [0x7fc1, 0xdead] {
        let shifted = offset_weight(&metal, &weight, [64, 128, 192], sentinel)?;
        assert_eq!(run(&shifted)?, reference);
    }
    for part in 0..3 {
        let mut buffers = metal.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(weight.clone()),
            "offset_residual_misaligned",
        )?;
        if let MetalLinearWeightBuffers::AffineQuantized {
            packed_offset,
            scales_offset,
            biases_offset,
            ..
        } = &mut buffers
        {
            match part {
                0 => *packed_offset += 2,
                1 => *scales_offset += 1,
                _ => *biases_offset += 1,
            }
        }
        let output = metal.upload_f32_buffer(&[-12345.0; 64], "offset_residual_untouched")?;
        let cb = metal.queue.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        assert!(!metal.encode_qmv_u4_residual_buffers(
            encoder, &lhs, &buffers, &residual, &output, 512, 64
        )?);
        guard.end();
        commit_and_wait(cb)?;
        assert_eq!(read_f32_buffer(&output, 64)?, vec![-12345.0; 64]);
    }
    Ok(())
}

#[test]
fn fast_qmv_u4_owned_resident_selection_parity() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    for in_dim in [64, 448, 512, 576, 1024, 2048] {
        for out_dim in [8, 64, 512, 2048] {
            let weight = test_affine(out_dim, in_dim, 0.01)?;
            for batch in [0, 1, 2, 4, 8, 16, 33] {
                for prefer in [false, true] {
                    let old_predicate = (fast_affine_qmv_enabled(out_dim) || prefer)
                        && batch > 0
                        && in_dim % 512 == 0;
                    assert_eq!(
                        can_use_fast_affine_qmv_preferred(batch, in_dim, &weight, prefer),
                        old_predicate
                    );
                    assert_eq!(
                        executor.select_owned_affine_matmul_kernel(batch, in_dim, &weight, prefer),
                        executor.select_resident_affine_matmul_kernel(
                            batch, in_dim, out_dim, 64, 4, prefer
                        ),
                        "batch={batch}, in={in_dim}, out={out_dim}, prefer={prefer}"
                    );
                }
            }
            assert!(!can_use_fast_affine_qmv_preferred(
                1,
                in_dim + 512,
                &weight,
                true
            ));
        }
    }
    for bits in [2, 3, 4, 5, 6, 8] {
        for group_size in [32, 64, 128] {
            assert_eq!(
                can_use_fast_affine_qmv_buffers(1, 512, 64, group_size, bits, true),
                bits == 4 && group_size == 64
            );
        }
    }
    Ok(())
}
