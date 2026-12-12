#[test]
#[ignore = "requires a Metal NAX device: TTS u5/u6/u8 selection, no model"]
fn tts_qmm_na_dequant_scope_controls_selection() -> Result<()> {
    use crate::runtime_flags::install_tts_qmm_na_dequant_scope;

    let metal = MetalExecutor::new()?;
    assert!(metal.na_gemm_bf16.is_some());
    super::flags::with_qmm_u6_override(false, || -> Result<()> {
        // Odd N excludes the fused u8 GEMMs; the two branches of the
        // owned selector must respect the TTS scope.
        for weight in [
            test_affine_varied_u5(13, 512)?,
            test_affine_varied_u6(13, 512)?,
            test_affine_varied_u8(13, 512)?,
        ] {
            let select =
                || metal.select_owned_affine_matmul_kernel(qmm_na_min_batch(), 512, &weight, false);
            assert_eq!(select(), AffineMatmulKernel::QmmNaDequant);
            {
                let _tts = install_tts_qmm_na_dequant_scope(false);
                assert_ne!(select(), AffineMatmulKernel::QmmNaDequant);
                {
                    let _opt_in = install_tts_qmm_na_dequant_scope(true);
                    assert_eq!(select(), AffineMatmulKernel::QmmNaDequant);
                }
                assert_ne!(select(), AffineMatmulKernel::QmmNaDequant);
            }
            assert_eq!(select(), AffineMatmulKernel::QmmNaDequant);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires a Metal device: transposed bf16 u5/u6 dequant, no model"]
fn dequant_u56_bf16_transpose_matches_cpu() -> Result<()> {
    let metal = MetalExecutor::new()?;
    for bits in [5, 6] {
        for (n, k) in [(1, 64), (13, 192), (64, 512)] {
            let weight = test_affine_varied_u356(bits, n, k)?;
            let cpu = weight.dequantize()?;
            for offsets in [[0, 0, 0], [4, 2, 6], [64, 128, 192]] {
                let shifted = offset_weight(&metal, &weight, offsets, 0xdead)?;
                let (packed, po) = shifted.packed_metal_view().expect("invariant: vue packed");
                let (scales, so) = shifted.scales_metal_view().expect("invariant: vue scales");
                let (biases, bo) = shifted.biases_metal_view().expect("invariant: vue biases");
                let output =
                    metal.buffer_from_slice(&vec![0xdead_u16; n * k + 32], "dequant_out")?;
                let cb = metal.queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                metal.encode_dequant_qweight_to_bf16_t(
                    enc,
                    packed,
                    po as u64,
                    scales,
                    so as u64,
                    biases,
                    bo as u64,
                    &output,
                    n,
                    k,
                    k * bits / 32,
                    bits,
                )?;
                enc.end_encoding();
                commit_and_wait(cb)?;
                let actual = super::byte_helpers::read_u16_buffer(&output, n * k + 32)?;
                let expected = super::buffers::f32_slice_to_bf16(cpu.data());
                for row in 0..n {
                    for col in 0..k {
                        assert_eq!(
                            actual[col * n + row],
                            expected[row * k + col],
                            "u{bits} {n}x{k}, row={row}, col={col}, offsets={offsets:?}"
                        );
                    }
                }
                assert!(actual[n * k..].iter().all(|&v| v == 0xdead));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal NAX device: u5/u6 prefill, no model"]
fn qmm_u56_prefill_matches_bf16_cpu_and_routes() -> Result<()> {
    let metal = MetalExecutor::new()?;
    assert!(
        metal.na_gemm_bf16.is_some(),
        "oracle NAX explicite : pipeline requise"
    );
    super::flags::with_qmm_u6_override(false, || -> Result<()> {
        for bits in [5, 6] {
            for (m, n, k) in [(32, 13, 512), (33, 64, 1024), (524, 128, 512)] {
                let weight = test_affine_varied_u356(bits, n, k)?;
                assert_eq!(
                    metal.select_owned_affine_matmul_kernel(m, k, &weight, false),
                    AffineMatmulKernel::QmmNaDequant
                );
                assert_eq!(
                    metal.select_owned_affine_matmul_kernel(1, k, &weight, false),
                    if bits == 5 {
                        AffineMatmulKernel::FastQmvU5
                    } else {
                        AffineMatmulKernel::FastQmvU6
                    }
                );
                let strict = {
                    let _greedy = install_verify_greedy_scope(true);
                    with_verify_strict_override(true, || {
                        metal.select_owned_affine_matmul_kernel(m, k, &weight, false)
                    })
                };
                assert_ne!(strict, AffineMatmulKernel::QmmNaDequant);
                let lhs: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 37 % 31) as f32 - 15.0) / 64.0)
                    .collect();
                // u8 contract: both operands are rounded to bf16 before
                // MMA. The oracle tests this rounding separately from the f32 reduction.
                let cpu_weight = weight.dequantize()?.map(bf16_round);
                let cpu = Tensor::from_vec(vec![m, k], lhs.clone())?.matmul_rhs_t(&cpu_weight)?;
                let lhs = metal.upload_f32_buffer(&lhs, "prefill_u56_lhs")?;
                let out =
                    metal.upload_f32_buffer(&vec![-12345.0; m * n + 32], "prefill_u56_out")?;
                let weight = LinearWeight::AffineQuantized(weight);
                let mut scratch = Vec::new();
                let cb = metal.queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                super::profiling::OFFSET_TEST_DISPATCHES
                    .with(|v| *v.borrow_mut() = Some(Vec::new()));
                metal.encode_matmul_weight(enc, &mut scratch, &lhs, m, k, &weight, &out)?;
                enc.end_encoding();
                commit_and_wait(cb)?;
                let trace = super::profiling::OFFSET_TEST_DISPATCHES
                    .with(|v| v.borrow_mut().take())
                    .expect("invariant: capture active");
                assert!(trace
                    .iter()
                    .any(|v| v.starts_with(&format!("dequant_u{bits}_to_bf16_t_gs64"))));
                assert!(trace.iter().any(|v| v.starts_with("gemm_nax")));
                assert!(!trace.iter().any(|v| v.contains("qmv")));
                let actual = read_f32_buffer(&out, m * n + 32)?;
                assert!(actual[m * n..].iter().all(|&v| v == -12345.0));
                // Epsilon of the u4 align64 GEMM oracle, no widened tolerance.
                assert_close_eps(&actual[..m * n], cpu.data(), 1.0e-3);
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires a Metal NAX device: tiled u3/u5/u6 prefill, no model"]
fn qmm_ub_tiled_prefill_matches_bf16_cpu_and_routes() -> Result<()> {
    // The numeric oracle assumes the defaults NA=1, U6=0, whatever the env.
    super::flags::with_qmm_na_override(true, || {
        super::flags::with_qmm_u6_override(false, qmm_ub_tiled_prefill_oracle)
    })
}

fn qmm_ub_tiled_prefill_oracle() -> Result<()> {
    use crate::runtime_flags::install_tts_qmm_na_dequant_scope;

    let metal = MetalExecutor::new()?;
    for bits in [3, 5, 6] {
        assert!(
            metal.qmm_na_fused_tiled_ub_pipeline(bits).is_some(),
            "oracle NAX explicite : pipeline u{bits} requise"
        );
    }
    // Below the floor, owned and resident both keep the f32 u3 qmv:
    // no bf16 enters a path that the resident serves in f32.
    for (m, n, k) in [(32, 8, 512), (40, 1024, 2048), (524, 2048, 1536)] {
        let weight = test_affine_varied_u356(3, n, k)?;
        assert_eq!(
            metal.select_owned_affine_matmul_kernel(m, k, &weight, false),
            AffineMatmulKernel::FastQmvU3,
            "owned u3 {m}x{n}x{k}"
        );
        assert_eq!(
            metal.select_resident_affine_matmul_kernel(m, k, n, 64, 3, false),
            AffineMatmulKernel::FastQmvU3,
            "resident u3 {m}x{n}x{k}"
        );
    }
    // M covers a partial tile (40) and several tiles (130); N and K
    // reach the 2048 floor of the tiled GEMM.
    for (bits, (m, n, k)) in [3, 5, 6]
        .into_iter()
        .flat_map(|bits| [(40, 2048, 2048), (130, 2112, 2560)].map(|shape| (bits, shape)))
    {
        let weight = test_affine_varied_u356(bits, n, k)?;
        assert_eq!(
            metal.select_owned_affine_matmul_kernel(m, k, &weight, false),
            AffineMatmulKernel::QmmNaFusedTiledUb
        );
        assert_eq!(
            metal.select_resident_affine_matmul_kernel(m, k, n, 64, bits, false),
            AffineMatmulKernel::QmmNaFusedTiledUb
        );
        if bits != 3 {
            // The TTS scope without bf16 gives the qmv back to u5/u6.
            let _tts = install_tts_qmm_na_dequant_scope(false);
            assert_ne!(
                metal.select_resident_affine_matmul_kernel(m, k, n, 64, bits, false),
                AffineMatmulKernel::QmmNaFusedTiledUb
            );
        }
        assert_eq!(
            metal.select_owned_affine_matmul_kernel(1, k, &weight, false),
            match bits {
                3 => AffineMatmulKernel::FastQmvU3,
                5 => AffineMatmulKernel::FastQmvU5,
                _ => AffineMatmulKernel::FastQmvU6,
            }
        );
        let lhs: Vec<f32> = (0..m * k)
            .map(|i| ((i * 37 % 31) as f32 - 15.0) / 64.0)
            .collect();
        let cpu_weight = weight.dequantize()?.map(bf16_round);
        let cpu = Tensor::from_vec(vec![m, k], lhs.clone())?.matmul_rhs_t(&cpu_weight)?;
        let lhs = metal.upload_f32_buffer(&lhs, "prefill_ub_lhs")?;
        let weight = LinearWeight::AffineQuantized(weight);
        let buffers = metal.resolve_linear_weight_buffers(&weight, "prefill_ub_resident")?;
        // Both encoders (owned, resident) serve the same tiled GEMM.
        for resident in [false, true] {
            let out = metal.upload_f32_buffer(&vec![-12345.0; m * n + 32], "prefill_ub_out")?;
            let mut scratch = Vec::new();
            let cb = metal.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            super::profiling::OFFSET_TEST_DISPATCHES.with(|v| *v.borrow_mut() = Some(Vec::new()));
            let _ = super::profiling::take_dispatch_shapes_for_test();
            if resident {
                metal.encode_matmul_weight_buffers(enc, &lhs, m, k, &buffers, &out, false)?;
            } else {
                metal.encode_matmul_weight(enc, &mut scratch, &lhs, m, k, &weight, &out)?;
            }
            enc.end_encoding();
            commit_and_wait(cb)?;
            let trace = super::profiling::OFFSET_TEST_DISPATCHES
                .with(|v| v.borrow_mut().take())
                .expect("invariant: capture active");
            assert!(
                trace
                    .iter()
                    .any(|v| v.starts_with(&format!("gemm_nax_coop_qb_tiled_u{bits}"))),
                "u{bits} resident={resident} {trace:?}"
            );
            assert!(!trace
                .iter()
                .any(|v| v.contains("qmv") || v.contains("dequant")));
            // The profiling carries the real width, not that of the shared u4 dispatch.
            assert!(super::profiling::take_dispatch_shapes_for_test()
                .iter()
                .any(
                    |shape| shape.kind == format!("qmm_na_fused_tiled_u{bits}_gs64")
                        && shape.bits == bits
                        && (shape.batch, shape.in_dim, shape.out_dim) == (m, k, n)
                ));
            let actual = read_f32_buffer(&out, m * n + 32)?;
            assert!(actual[m * n..].iter().all(|&v| v == -12345.0));
            // Same epsilon as the u5/u6 oracle above.
            assert_close_eps(&actual[..m * n], cpu.data(), 1.0e-3);
        }
    }
    // Documented controls (docs/perf/qmv-u56.md) on a shape eligible for the
    // tiled path: `SARAGOSSA_RUST_QMM_NA=0` gives the qmv back to u5/u6 and
    // `SARAGOSSA_RUST_QMM_U6=1` keeps the priority of the scalar u6 qmm. The u3
    // stays governed by `SARAGOSSA_RUST_QMM_NA_FUSED_TILED` alone.
    let (m, n, k) = (32, 2048, 2048);
    assert!(m >= qmm_na_min_batch());
    for bits in [3, 5, 6] {
        let weight = test_affine_varied_u356(bits, n, k)?;
        for (na, u6) in [(true, false), (false, false), (true, true), (false, true)] {
            let expected = match (bits, na, u6) {
                (6, _, true) => AffineMatmulKernel::QmmBatchedU6,
                (3, _, _) | (_, true, _) => AffineMatmulKernel::QmmNaFusedTiledUb,
                (5, false, _) => AffineMatmulKernel::FastQmvU5,
                _ => AffineMatmulKernel::FastQmvU6,
            };
            super::flags::with_qmm_na_override(na, || {
                super::flags::with_qmm_u6_override(u6, || {
                    assert_eq!(
                        metal.select_owned_affine_matmul_kernel(m, k, &weight, false),
                        expected,
                        "owned u{bits} NA={na} U6={u6}"
                    );
                    assert_eq!(
                        metal.select_resident_affine_matmul_kernel(m, k, n, 64, bits, false),
                        expected,
                        "resident u{bits} NA={na} U6={u6}"
                    );
                });
            });
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device: strict single/batch identity u5/u6"]
fn qmv_u56_strict_rows_are_bit_exact() -> Result<()> {
    let metal = MetalExecutor::new()?;
    let _greedy = install_verify_greedy_scope(true);
    with_verify_strict_override(true, || {
        super::flags::with_qmm_u6_override(true, || -> Result<()> {
            for bits in [5, 6] {
                for (n, k) in [(13, 192), (16, 512), (8, 1024)] {
                    let weight = if bits == 5 {
                        test_affine_varied_u5(n, k)?
                    } else {
                        test_affine_varied_u6(n, k)?
                    };
                    let linear = LinearWeight::AffineQuantized(weight);
                    let lhs: Vec<_> = (0..9).flat_map(|r| varied_row(k, 53 + r)).collect();
                    let (owned, resident) =
                        routed_affine_outputs(&metal, &linear, &lhs, 9, "strict_u56")?;
                    let mut mono = Vec::new();
                    for row in lhs.chunks_exact(k) {
                        mono.extend(
                            routed_affine_outputs(&metal, &linear, row, 1, "strict_u56_mono")?.0,
                        );
                    }
                    for actual in [&owned, &resident] {
                        assert_eq!(
                            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            mono.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        );
                    }
                }
            }
            Ok(())
        })
    })
}

#[test]
#[ignore = "requires a Metal device: u3/u5/u6 rows qmv against single-row qmv, bit-exact"]
fn qmv_rows_match_mono_bitwise() -> Result<()> {
    let metal = MetalExecutor::new()?;
    // u3: 1536 and 1792 cover an incomplete 512 block and the half
    // final block; u5/u6: 1024 takes the 32-codes-per-lane branch, 1536 the 16 one.
    let cases: [(usize, &[(usize, usize)]); 3] = [
        (3, &[(16, 512), (8, 1536), (24, 1792)]),
        (5, &[(16, 512), (8, 1536), (24, 1024)]),
        (6, &[(16, 512), (8, 1536), (24, 1024)]),
    ];
    for (bits, shapes) in cases {
        for &(n, k) in shapes {
            let linear = LinearWeight::AffineQuantized(test_affine_varied_u356(bits, n, k)?);
            for batch in (3..=17).chain([31]) {
                let lhs: Vec<_> = (0..batch).flat_map(|r| varied_row(k, 71 + r)).collect();
                let mut mono = Vec::new();
                for row in lhs.chunks_exact(k) {
                    mono.extend(routed_affine_outputs(&metal, &linear, row, 1, "rows_mono")?.0);
                }
                let mono: Vec<_> = mono.iter().map(|v| v.to_bits()).collect();
                // Outside strict mode, the u3 skinny takes over from qmm_skinny_min_batch().
                let _greedy = install_verify_greedy_scope(true);
                super::profiling::OFFSET_TEST_DISPATCHES
                    .with(|v| *v.borrow_mut() = Some(Vec::new()));
                let (owned, resident) = with_verify_strict_override(true, || {
                    routed_affine_outputs(&metal, &linear, &lhs, batch, "rows")
                })?;
                let trace = super::profiling::OFFSET_TEST_DISPATCHES
                    .with(|v| v.borrow_mut().take())
                    .expect("invariant: capture active");
                // Owned then resident: two dispatches of the expected variant,
                // otherwise the test would compare the single-row path to itself.
                let rows = if batch <= 4 { 4 } else { 8 };
                let kernel = format!("affine_qmv_fast_rows_u{bits}_gs64_f32_r{rows}");
                assert_eq!(
                    trace.iter().filter(|v| v.starts_with(&kernel)).count(),
                    2,
                    "u{bits} batch={batch} : {trace:?}"
                );
                for actual in [&owned, &resident] {
                    assert_eq!(
                        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        mono,
                        "u{bits} {n}x{k} batch={batch}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// u3/u5/u6 gs64 weights in the MLX bitstream, with varied bf16 scales and biases.
fn test_affine_varied_u356(bits: usize, n: usize, k: usize) -> Result<AffineQuantizedTensor> {
    match bits {
        5 => test_affine_varied_u5(n, k),
        6 => test_affine_varied_u6(n, k),
        _ => {
            // Pseudo-random codes over the whole group: a half tile or a
            // badly indexed pack of eight changes the result.
            let packed_cols = k * 3 / 32;
            let mut packed = vec![0_u32; n * packed_cols];
            for row in 0..n {
                for col in 0..k {
                    let h = ((row * k + col) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let q = ((h >> 61) & 7) as u32;
                    let bit = col * 3;
                    let word = row * packed_cols + bit / 32;
                    packed[word] |= q << (bit % 32);
                    if bit % 32 > 29 {
                        packed[word + 1] |= q >> (32 - bit % 32);
                    }
                }
            }
            let groups = k / 64;
            let scales = Tensor::from_vec(
                vec![n, groups],
                (0..n * groups)
                    .map(|i| bf16_round(0.003 + 0.000_2 * ((i % 13) as f32)))
                    .collect(),
            )?;
            let biases = Tensor::from_vec(
                vec![n, groups],
                (0..n * groups)
                    .map(|i| bf16_round(-0.01 + 0.000_5 * ((i % 19) as f32)))
                    .collect(),
            )?;
            AffineQuantizedTensor::new(&[n, k * 3 / 32], packed, scales, biases, 64, 3)
        }
    }
}
