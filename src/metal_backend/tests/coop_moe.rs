// Port qmm_t_nax brique 3 : GEMM naïf + dé-quant B u8 gs64 EN kernel doit calculer juste.

impl MetalExecutor {
    /// Exécute le coop routé avec des poids et activations de modèle réels.
    #[cfg(feature = "devtools")]
    pub(crate) fn moe_routed_rows_coop_real_for_test(
        &self,
        input: &Tensor,
        router: &Linear,
        experts: &[GatedMlp],
        top_k: usize,
    ) -> Result<Tensor> {
        let (rows, hidden) = input.as_matrix()?;
        let stacked = self.stacked_moe_buffers(experts)?;
        if !MetalMoeRoutedWeights::stacked_coop_compatible(&stacked) {
            return Err(InferError::Config(
                "poids MoE réels incompatibles avec le coop routé".to_string(),
            ));
        }
        let expert_count = stacked.gate.experts;
        let out_dim = stacked.down.out_dim;
        let weights = MetalMoeRoutedWeights {
            router: self.resolve_linear_weight_buffers(
                router.weight(),
                "qwen35_oracle_router",
            )?,
            stacked,
        };
        let slots = rows
            .checked_mul(top_k)
            .ok_or_else(|| InferError::Dimension("oracle coop slots débordent".to_string()))?;
        let input_buffer = self.upload_f32_buffer(input.data(), "qwen35_oracle_input")?;
        let router_buffer =
            self.uncached_f32_buffer(rows * expert_count, "qwen35_oracle_router_out")?;
        let indices_buffer = self.uncached_u32_buffer(slots, "qwen35_oracle_indices")?;
        let scores_buffer = self.uncached_f32_buffer(slots, "qwen35_oracle_scores")?;
        let down_buffer =
            self.uncached_f32_buffer(slots * out_dim, "qwen35_oracle_down")?;
        let output_buffer =
            self.uncached_f32_buffer(rows * out_dim, "qwen35_oracle_output")?;

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        let mut owned = Vec::<metal::Buffer>::new();
        self.encode_moe_routed_rows_coop(
            encoder,
            &mut owned,
            &input_buffer,
            None,
            &output_buffer,
            &router_buffer,
            &indices_buffer,
            &scores_buffer,
            &down_buffer,
            rows,
            hidden,
            &weights,
            top_k,
            crate::RouterScore::Softmax,
        )?;
        guard.end();
        commit_and_wait(command_buffer)?;
        Tensor::from_vec(
            vec![rows, out_dim],
            read_f32_buffer(&output_buffer, rows * out_dim)?,
        )
    }
}

#[test]
fn coop_qb_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let Some(pso) = executor.na_gemm_coop_qb.clone() else {
        eprintln!("skip: coop qb indisponible (macOS < 26 ?)");
        return Ok(());
    };
    run_coop_qb_matches_cpu(&executor, &pso, 64)
}

// Chantier B : la variante dense gs128 doit utiliser le scale/bias par 128 colonnes K.
#[test]
fn coop_qb_gs128_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let Some(pso) = executor.na_gemm_coop_qb_gs128.clone() else {
        eprintln!("skip: coop qb gs128 indisponible (macOS < 26 ?)");
        return Ok(());
    };
    run_coop_qb_matches_cpu(&executor, &pso, 128)
}

#[test]
fn coop_qb_tiled_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let Some(pso) = executor.na_gemm_coop_qb_tiled.clone() else {
        eprintln!("skip: coop qb tiled indisponible (macOS < 26 ?)");
        return Ok(());
    };
    run_coop_qb_tiled_matches_cpu(&executor, &pso, 64)
}

#[test]
fn coop_qb_tiled_gs128_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let Some(pso) = executor.na_gemm_coop_qb_tiled_gs128.clone() else {
        eprintln!("skip: coop qb tiled gs128 indisponible (macOS < 26 ?)");
        return Ok(());
    };
    run_coop_qb_tiled_matches_cpu(&executor, &pso, 128)
}

fn run_coop_qb_tiled_matches_cpu(
    executor: &MetalExecutor,
    pso: &ComputePipelineState,
    group_size: usize,
) -> Result<()> {
    let (m, n, k) = (65usize, 128usize, 512usize);
    let weight = test_affine_varied_u8_group(n, k, group_size)?;
    let mut lhs = Vec::with_capacity(m * k);
    for row in 0..m {
        lhs.extend_from_slice(&varied_row(k, 71 + row));
    }
    let a_f32 = executor.upload_f32_buffer(&lhs, "qb_tiled_a")?;
    let packed = executor.buffer_from_slice(weight.packed_data(), "qb_tiled_packed")?;
    let scales = executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), "qb_tiled_scales")?;
    let biases = executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), "qb_tiled_biases")?;
    let a_bf16 = executor
        .device
        .new_buffer((m * k * 2) as u64, MTLResourceOptions::StorageModeShared);
    let out = executor.uncached_f32_buffer(m * n, "qb_tiled_out")?;
    let mnk = [m as u32, n as u32, k as u32, 0];
    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    executor.encode_f32_to_bf16(enc, &a_f32, &a_bf16, m * k)?;
    enc.set_compute_pipeline_state(pso);
    enc.set_buffer(0, Some(&a_bf16), 0);
    enc.set_buffer(1, Some(&packed), 0);
    enc.set_buffer(2, Some(&scales), 0);
    enc.set_buffer(3, Some(&biases), 0);
    enc.set_buffer(4, Some(&out), 0);
    enc.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
    let width = pso.thread_execution_width().max(1);
    enc.dispatch_thread_groups(
        MTLSize::new(m.div_ceil(64) as u64, (n / 64) as u64, 1),
        MTLSize::new(width * 4, 1, 1),
    );
    guard.end();
    commit_and_wait(cb)?;
    let gpu = read_f32_buffer(&out, m * n)?;
    let cpu = qmm_na_qb_reference(&weight, &lhs, m)?;
    assert_close_eps(&gpu, &cpu, 5.0e-2);
    Ok(())
}

fn run_coop_qb_matches_cpu(
    executor: &MetalExecutor,
    pso: &ComputePipelineState,
    group_size: usize,
) -> Result<()> {
    let m = if group_size == 128 { 17 } else { 16 };
    let (n, k) = (64usize, group_size * 2);
    let groups = k / group_size;
    let lhs: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
    let q: Vec<u8> = (0..n * k).map(|i| ((i * 7 + 3) % 256) as u8).collect();
    let scales: Vec<f32> = (0..n * groups)
        .map(|i| 0.001 + (i % 5) as f32 * 0.0003)
        .collect();
    let biases: Vec<f32> = (0..n * groups)
        .map(|i| -0.1 + (i % 7) as f32 * 0.02)
        .collect();
    let mut packed = vec![0u32; n * (k / 4)];
    for nn in 0..n {
        for kk in 0..k {
            packed[nn * (k / 4) + kk / 4] |= u32::from(q[nn * k + kk]) << ((kk % 4) * 8);
        }
    }
    let a_f32 = executor.upload_f32_buffer(&lhs, "qb_a")?;
    let s_f32 = executor.upload_f32_buffer(&scales, "qb_s")?;
    let bi_f32 = executor.upload_f32_buffer(&biases, "qb_b")?;
    let a_bf16 = executor
        .device
        .new_buffer((m * k * 2) as u64, MTLResourceOptions::StorageModeShared);
    let s_bf16 = executor.device.new_buffer(
        (n * groups * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let bi_bf16 = executor.device.new_buffer(
        (n * groups * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let packed_buf = executor.device.new_buffer_with_data(
        packed.as_ptr().cast::<std::ffi::c_void>(),
        (packed.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let out = executor
        .device
        .new_buffer((m * n * 4) as u64, MTLResourceOptions::StorageModeShared);
    let mnk = [m as u32, n as u32, k as u32, 0];
    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    executor.encode_f32_to_bf16(enc, &a_f32, &a_bf16, m * k)?;
    executor.encode_f32_to_bf16(enc, &s_f32, &s_bf16, n * groups)?;
    executor.encode_f32_to_bf16(enc, &bi_f32, &bi_bf16, n * groups)?;
    enc.set_compute_pipeline_state(pso);
    enc.set_buffer(0, Some(&a_bf16), 0);
    enc.set_buffer(1, Some(&packed_buf), 0);
    enc.set_buffer(2, Some(&s_bf16), 0);
    enc.set_buffer(3, Some(&bi_bf16), 0);
    enc.set_buffer(4, Some(&out), 0);
    enc.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
    enc.dispatch_thread_groups(
        MTLSize::new(m.div_ceil(16) as u64, (n / 32) as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    guard.end();
    commit_and_wait(cb)?;
    let gpu = read_f32_buffer(&out, m * n)?;
    let bf = |f: f32| {
        let b = f.to_bits();
        f32::from_bits((b + (0x7fff + ((b >> 16) & 1))) & 0xffff_0000)
    };
    let mut cpu = vec![0.0f32; m * n];
    for mm in 0..m {
        for nn in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let g = kk / group_size;
                let s = bf(scales[nn * groups + g]);
                let bi = bf(biases[nn * groups + g]);
                let deq = bf(f32::from(q[nn * k + kk]) * s + bi);
                acc += bf(lhs[mm * k + kk]) * deq;
            }
            cpu[mm * n + nn] = acc;
        }
    }
    assert_close_eps(&gpu, &cpu, 5.0e-2);
    Ok(())
}

#[ignore = "perf manuel, pas correctness"]
#[test]
fn coop_qb_perf() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let Some(pso) = executor.na_gemm_coop_qb.clone() else {
        return Ok(());
    };
    let (m, n, k) = (512usize, 512usize, 2048usize);
    let groups = k / 64;
    let lhs: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
    let q: Vec<u8> = (0..n * k).map(|i| ((i * 7 + 3) % 256) as u8).collect();
    let scales: Vec<f32> = (0..n * groups)
        .map(|i| 0.001 + (i % 5) as f32 * 0.0003)
        .collect();
    let biases: Vec<f32> = (0..n * groups)
        .map(|i| -0.1 + (i % 7) as f32 * 0.02)
        .collect();
    let mut packed = vec![0u32; n * (k / 4)];
    for nn in 0..n {
        for kk in 0..k {
            packed[nn * (k / 4) + kk / 4] |= u32::from(q[nn * k + kk]) << ((kk % 4) * 8);
        }
    }
    let a_f32 = executor.upload_f32_buffer(&lhs, "qbp_a")?;
    let s_f32 = executor.upload_f32_buffer(&scales, "qbp_s")?;
    let bi_f32 = executor.upload_f32_buffer(&biases, "qbp_b")?;
    let a_bf16 = executor
        .device
        .new_buffer((m * k * 2) as u64, MTLResourceOptions::StorageModeShared);
    let s_bf16 = executor.device.new_buffer(
        (n * groups * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let bi_bf16 = executor.device.new_buffer(
        (n * groups * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let packed_buf = executor.device.new_buffer_with_data(
        packed.as_ptr().cast::<std::ffi::c_void>(),
        (packed.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let out = executor
        .device
        .new_buffer((m * n * 4) as u64, MTLResourceOptions::StorageModeShared);
    {
        let cb = executor.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(enc);
        executor.encode_f32_to_bf16(enc, &a_f32, &a_bf16, m * k)?;
        executor.encode_f32_to_bf16(enc, &s_f32, &s_bf16, n * groups)?;
        executor.encode_f32_to_bf16(enc, &bi_f32, &bi_bf16, n * groups)?;
        guard.end();
        commit_and_wait(cb)?;
    }
    let mnk = [m as u32, n as u32, k as u32, 0];
    let iters = 200u32;
    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&a_bf16), 0);
    enc.set_buffer(1, Some(&packed_buf), 0);
    enc.set_buffer(2, Some(&s_bf16), 0);
    enc.set_buffer(3, Some(&bi_bf16), 0);
    enc.set_buffer(4, Some(&out), 0);
    enc.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
    for _ in 0..iters {
        enc.dispatch_thread_groups(
            MTLSize::new((m / 16) as u64, (n / 32) as u64, 1),
            MTLSize::new(32, 1, 1),
        );
    }
    guard.end();
    let t0 = std::time::Instant::now();
    commit_and_wait(cb)?;
    let dt = t0.elapsed().as_secs_f64() / f64::from(iters);
    let gflops = (2.0 * m as f64 * n as f64 * k as f64) / dt / 1.0e9;
    eprintln!(
        "[coop_qb_perf batched] {m}×{n}×{k} : {:.4} ms/GEMM, {gflops:.0} GFLOP/s (dense=13494)",
        dt * 1.0e3
    );
    Ok(())
}

// Port qmm_t_nax brique 4 : GEMM quantifié GROUPÉ MoE — chaque tuile M utilise l'expert
// désigné par tile_expert, poids empilé [experts,N,K]. Valide le gather par index/expert.
#[test]
fn coop_qb_grouped_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let Some(pso) = executor.na_gemm_coop_qb_grouped.clone() else {
        eprintln!("skip: coop qb grouped indisponible (macOS < 26 ?)");
        return Ok(());
    };
    let (experts, n, k) = (2usize, 64usize, 128usize);
    let groups = k / 64;
    let m_pad = experts * 16; // 1 tuile de 16 lignes par expert
    let tile_expert: Vec<u32> = vec![0, 1]; // tuile 0 → expert 0, tuile 1 → expert 1
    let lhs: Vec<f32> = (0..m_pad * k)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
        .collect();
    let q: Vec<u8> = (0..experts * n * k)
        .map(|i| ((i * 7 + 3) % 256) as u8)
        .collect();
    let scales: Vec<f32> = (0..experts * n * groups)
        .map(|i| 0.001 + (i % 5) as f32 * 0.0003)
        .collect();
    let biases: Vec<f32> = (0..experts * n * groups)
        .map(|i| -0.1 + (i % 7) as f32 * 0.02)
        .collect();
    let mut packed = vec![0u32; experts * n * (k / 4)];
    for e in 0..experts {
        for nn in 0..n {
            for kk in 0..k {
                let base = (e * n + nn) * (k / 4);
                packed[base + kk / 4] |= u32::from(q[(e * n + nn) * k + kk]) << ((kk % 4) * 8);
            }
        }
    }
    let a_f32 = executor.upload_f32_buffer(&lhs, "qbg_a")?;
    let s_f32 = executor.upload_f32_buffer(&scales, "qbg_s")?;
    let bi_f32 = executor.upload_f32_buffer(&biases, "qbg_b")?;
    let a_bf16 = executor.device.new_buffer(
        (m_pad * k * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let s_bf16 = executor.device.new_buffer(
        (experts * n * groups * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let bi_bf16 = executor.device.new_buffer(
        (experts * n * groups * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let packed_buf = executor.device.new_buffer_with_data(
        packed.as_ptr().cast::<std::ffi::c_void>(),
        (packed.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let te_buf = executor.device.new_buffer_with_data(
        tile_expert.as_ptr().cast::<std::ffi::c_void>(),
        (tile_expert.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let out = executor.device.new_buffer(
        (m_pad * n * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let mnk = [m_pad as u32, n as u32, k as u32, 0];
    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    executor.encode_f32_to_bf16(enc, &a_f32, &a_bf16, m_pad * k)?;
    executor.encode_f32_to_bf16(enc, &s_f32, &s_bf16, experts * n * groups)?;
    executor.encode_f32_to_bf16(enc, &bi_f32, &bi_bf16, experts * n * groups)?;
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&a_bf16), 0);
    enc.set_buffer(1, Some(&packed_buf), 0);
    enc.set_buffer(2, Some(&s_bf16), 0);
    enc.set_buffer(3, Some(&bi_bf16), 0);
    enc.set_buffer(4, Some(&out), 0);
    enc.set_buffer(5, Some(&te_buf), 0);
    enc.set_bytes(6, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
    enc.dispatch_thread_groups(
        MTLSize::new((m_pad / 16) as u64, (n / 32) as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    guard.end();
    commit_and_wait(cb)?;
    let gpu = read_f32_buffer(&out, m_pad * n)?;
    let bf = |f: f32| {
        let b = f.to_bits();
        f32::from_bits((b + (0x7fff + ((b >> 16) & 1))) & 0xffff_0000)
    };
    let mut cpu = vec![0.0f32; m_pad * n];
    for mm in 0..m_pad {
        let e = tile_expert[mm / 16] as usize;
        for nn in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let g = kk / 64;
                let s = bf(scales[(e * n + nn) * groups + g]);
                let bi = bf(biases[(e * n + nn) * groups + g]);
                let deq = bf(f32::from(q[(e * n + nn) * k + kk]) * s + bi);
                acc += bf(lhs[mm * k + kk]) * deq;
            }
            cpu[mm * n + nn] = acc;
        }
    }
    assert_close_eps(&gpu, &cpu, 5.0e-2);
    Ok(())
}

#[test]
fn coop_qb_grouped_u4_gate_up_swiglu_scatter_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (Some(pso_gate_up), Some(pso_scatter)) = (
        executor.na_gemm_coop_qb_grouped_gate_up_swiglu_u4.clone(),
        executor.na_gemm_coop_qb_grouped_scatter_u4.clone(),
    ) else {
        eprintln!("skip: coop qb grouped u4 indisponible (macOS < 26 ?)");
        return Ok(());
    };

    let (experts, rows, top_k, inter, hidden) = (2_usize, 16_usize, 2_usize, 64_usize, 64_usize);
    let max_m = rows * top_k;
    let groups = hidden / FAST_QMV_GROUP_SIZE;
    let tile_expert = vec![0_u32, 1_u32];
    let perm = (0..max_m as u32).collect::<Vec<_>>();
    let input = (0..rows * hidden)
        .map(|idx| ((idx % 29) as f32 - 14.0) * 0.02)
        .collect::<Vec<_>>();
    let q_gate = (0..experts * inter * hidden)
        .map(|idx| ((idx * 7 + 3) % 16) as u8)
        .collect::<Vec<_>>();
    let q_up = (0..experts * inter * hidden)
        .map(|idx| ((idx * 5 + 9) % 16) as u8)
        .collect::<Vec<_>>();
    let q_down = (0..experts * hidden * inter)
        .map(|idx| ((idx * 11 + 1) % 16) as u8)
        .collect::<Vec<_>>();
    let scales = (0..experts * inter * groups)
        .map(|idx| bf16_round(0.002 + (idx % 5) as f32 * 0.0002))
        .collect::<Vec<_>>();
    let biases = (0..experts * inter * groups)
        .map(|idx| bf16_round(-0.03 + (idx % 7) as f32 * 0.004))
        .collect::<Vec<_>>();
    let down_scales = (0..experts * hidden * groups)
        .map(|idx| bf16_round(0.0015 + (idx % 3) as f32 * 0.0003))
        .collect::<Vec<_>>();
    let down_biases = (0..experts * hidden * groups)
        .map(|idx| bf16_round(-0.02 + (idx % 5) as f32 * 0.003))
        .collect::<Vec<_>>();

    let pack_u4 = |q: &[u8], experts: usize, out_dim: usize, in_dim: usize| {
        let packed_cols = in_dim / 8;
        let mut packed = vec![0_u32; experts * out_dim * packed_cols];
        for e in 0..experts {
            for row in 0..out_dim {
                for col in 0..in_dim {
                    let word = (e * out_dim + row) * packed_cols + col / 8;
                    packed[word] |=
                        u32::from(q[(e * out_dim + row) * in_dim + col]) << ((col % 8) * 4);
                }
            }
        }
        packed
    };
    let gate_packed = pack_u4(&q_gate, experts, inter, hidden);
    let up_packed = pack_u4(&q_up, experts, inter, hidden);
    let down_packed = pack_u4(&q_down, experts, hidden, inter);

    let input_buf = executor.upload_f32_buffer(&input, "coop_u4_input")?;
    let gate_buf = executor.buffer_from_slice(&gate_packed, "coop_u4_gate")?;
    let up_buf = executor.buffer_from_slice(&up_packed, "coop_u4_up")?;
    let down_buf = executor.buffer_from_slice(&down_packed, "coop_u4_down")?;
    let scale_buf = executor.buffer_from_f32_as_bf16(&scales, "coop_u4_scales")?;
    let bias_buf = executor.buffer_from_f32_as_bf16(&biases, "coop_u4_biases")?;
    let down_scale_buf = executor.buffer_from_f32_as_bf16(&down_scales, "coop_u4_down_scales")?;
    let down_bias_buf = executor.buffer_from_f32_as_bf16(&down_biases, "coop_u4_down_biases")?;
    let tile_buf = executor.upload_u32_buffer(&tile_expert, "coop_u4_tile")?;
    let perm_buf = executor.upload_u32_buffer(&perm, "coop_u4_perm")?;
    let hidden_bf16 = executor.private_bf16_buffer(max_m * inter, "coop_u4_hidden")?;
    let out_buf = executor.uncached_f32_buffer(max_m * hidden, "coop_u4_out")?;

    let gate_dims = [max_m as u32, inter as u32, hidden as u32, top_k as u32];
    let down_dims = [max_m as u32, hidden as u32, inter as u32, 0];
    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    enc.set_compute_pipeline_state(&pso_gate_up);
    enc.set_buffer(0, Some(&input_buf), 0);
    enc.set_buffer(1, Some(&gate_buf), 0);
    enc.set_buffer(2, Some(&scale_buf), 0);
    enc.set_buffer(3, Some(&bias_buf), 0);
    enc.set_buffer(4, Some(&up_buf), 0);
    enc.set_buffer(5, Some(&scale_buf), 0);
    enc.set_buffer(6, Some(&bias_buf), 0);
    enc.set_buffer(7, Some(&hidden_bf16), 0);
    enc.set_buffer(8, Some(&tile_buf), 0);
    enc.set_buffer(9, Some(&perm_buf), 0);
    enc.set_bytes(10, 16, gate_dims.as_ptr().cast::<std::ffi::c_void>());
    enc.dispatch_thread_groups(
        MTLSize::new((max_m / 16) as u64, inter.div_ceil(32) as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    enc.set_compute_pipeline_state(&pso_scatter);
    enc.set_buffer(0, Some(&hidden_bf16), 0);
    enc.set_buffer(1, Some(&down_buf), 0);
    enc.set_buffer(2, Some(&down_scale_buf), 0);
    enc.set_buffer(3, Some(&down_bias_buf), 0);
    enc.set_buffer(4, Some(&out_buf), 0);
    enc.set_buffer(5, Some(&tile_buf), 0);
    enc.set_buffer(6, Some(&perm_buf), 0);
    enc.set_bytes(7, 16, down_dims.as_ptr().cast::<std::ffi::c_void>());
    enc.dispatch_thread_groups(
        MTLSize::new((max_m / 16) as u64, hidden.div_ceil(32) as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    guard.end();
    commit_and_wait(cb)?;
    let gpu = read_f32_buffer(&out_buf, max_m * hidden)?;

    let deq = |q: &[u8], e: usize, row: usize, col: usize, out_dim: usize, in_dim: usize| {
        let g = col / FAST_QMV_GROUP_SIZE;
        let s = scales[(e * out_dim + row) * groups + g];
        let b = biases[(e * out_dim + row) * groups + g];
        bf16_round(f32::from(q[(e * out_dim + row) * in_dim + col]) * s + b)
    };
    let deq_down = |e: usize, row: usize, col: usize| {
        let g = col / FAST_QMV_GROUP_SIZE;
        let s = down_scales[(e * hidden + row) * groups + g];
        let b = down_biases[(e * hidden + row) * groups + g];
        bf16_round(f32::from(q_down[(e * hidden + row) * inter + col]) * s + b)
    };
    let mut hidden_cpu = vec![0.0_f32; max_m * inter];
    for row in 0..max_m {
        let expert = tile_expert[row / 16] as usize;
        let token = perm[row] as usize / top_k;
        for col in 0..inter {
            let mut gate_acc = 0.0_f32;
            let mut up_acc = 0.0_f32;
            for kk in 0..hidden {
                let a = bf16_round(input[token * hidden + kk]);
                gate_acc += a * deq(&q_gate, expert, col, kk, inter, hidden);
                up_acc += a * deq(&q_up, expert, col, kk, inter, hidden);
            }
            hidden_cpu[row * inter + col] =
                bf16_round((gate_acc / (1.0 + (-gate_acc).exp())) * up_acc);
        }
    }
    let mut cpu = vec![0.0_f32; max_m * hidden];
    for row in 0..max_m {
        let expert = tile_expert[row / 16] as usize;
        let slot = perm[row] as usize;
        for out in 0..hidden {
            let mut acc = 0.0_f32;
            for kk in 0..inter {
                acc += hidden_cpu[row * inter + kk] * deq_down(expert, out, kk);
            }
            cpu[slot * hidden + out] = acc;
        }
    }
    assert_close_eps(&gpu, &cpu, 2.5e-1);
    Ok(())
}

/// Fused u4 gate/up/SwiGLU + scatter at the Qwen3-30B dims (inter = 768,
/// hidden = 2048, 32 groups): returns the GPU output and the CPU f32 oracle
/// whose x, dequantized weights and SwiGLU output go through `round` (the
/// operand type of the kernels under test).
fn grouped_u4_30b_scale(
    executor: &MetalExecutor,
    pso_gate_up: &ComputePipelineState,
    pso_scatter: &ComputePipelineState,
    round: impl Fn(f32) -> f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (experts, rows, top_k, inter, hidden) = (2_usize, 16_usize, 2_usize, 768_usize, 2048_usize);
    let max_m = rows * top_k;
    let groups = hidden / FAST_QMV_GROUP_SIZE;
    let tile_expert = vec![0_u32, 1_u32];
    let perm = (0..max_m as u32).collect::<Vec<_>>();
    let input = (0..rows * hidden)
        .map(|idx| ((idx % 29) as f32 - 14.0) * 0.02)
        .collect::<Vec<_>>();
    let q_gate = (0..experts * inter * hidden)
        .map(|idx| ((idx * 7 + 3) % 16) as u8)
        .collect::<Vec<_>>();
    let q_up = (0..experts * inter * hidden)
        .map(|idx| ((idx * 5 + 9) % 16) as u8)
        .collect::<Vec<_>>();
    let q_down = (0..experts * hidden * inter)
        .map(|idx| ((idx * 11 + 1) % 16) as u8)
        .collect::<Vec<_>>();
    let down_groups = inter / FAST_QMV_GROUP_SIZE;
    let scales = (0..experts * inter * groups)
        .map(|idx| bf16_round(0.002 + (idx % 5) as f32 * 0.0002))
        .collect::<Vec<_>>();
    let biases = (0..experts * inter * groups)
        .map(|idx| bf16_round(-0.03 + (idx % 7) as f32 * 0.004))
        .collect::<Vec<_>>();
    let down_scales = (0..experts * hidden * down_groups)
        .map(|idx| bf16_round(0.0015 + (idx % 3) as f32 * 0.0003))
        .collect::<Vec<_>>();
    let down_biases = (0..experts * hidden * down_groups)
        .map(|idx| bf16_round(-0.02 + (idx % 5) as f32 * 0.003))
        .collect::<Vec<_>>();

    let pack_u4 = |q: &[u8], experts: usize, out_dim: usize, in_dim: usize| {
        let packed_cols = in_dim / 8;
        let mut packed = vec![0_u32; experts * out_dim * packed_cols];
        for e in 0..experts {
            for row in 0..out_dim {
                for col in 0..in_dim {
                    let word = (e * out_dim + row) * packed_cols + col / 8;
                    packed[word] |=
                        u32::from(q[(e * out_dim + row) * in_dim + col]) << ((col % 8) * 4);
                }
            }
        }
        packed
    };
    let gate_packed = pack_u4(&q_gate, experts, inter, hidden);
    let up_packed = pack_u4(&q_up, experts, inter, hidden);
    let down_packed = pack_u4(&q_down, experts, hidden, inter);

    let input_buf = executor.upload_f32_buffer(&input, "coop_u4_30b_input")?;
    let gate_buf = executor.buffer_from_slice(&gate_packed, "coop_u4_30b_gate")?;
    let up_buf = executor.buffer_from_slice(&up_packed, "coop_u4_30b_up")?;
    let down_buf = executor.buffer_from_slice(&down_packed, "coop_u4_30b_down")?;
    let scale_buf = executor.buffer_from_f32_as_bf16(&scales, "coop_u4_30b_scales")?;
    let bias_buf = executor.buffer_from_f32_as_bf16(&biases, "coop_u4_30b_biases")?;
    let down_scale_buf = executor.buffer_from_f32_as_bf16(&down_scales, "coop_u4_30b_dscales")?;
    let down_bias_buf = executor.buffer_from_f32_as_bf16(&down_biases, "coop_u4_30b_dbiases")?;
    let tile_buf = executor.upload_u32_buffer(&tile_expert, "coop_u4_30b_tile")?;
    let perm_buf = executor.upload_u32_buffer(&perm, "coop_u4_30b_perm")?;
    let hidden_bf16 = executor.private_bf16_buffer(max_m * inter, "coop_u4_30b_hidden")?;
    let out_buf = executor.uncached_f32_buffer(max_m * hidden, "coop_u4_30b_out")?;

    let gate_dims = [max_m as u32, inter as u32, hidden as u32, top_k as u32];
    let down_dims = [max_m as u32, hidden as u32, inter as u32, 0];
    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    enc.set_compute_pipeline_state(pso_gate_up);
    enc.set_buffer(0, Some(&input_buf), 0);
    enc.set_buffer(1, Some(&gate_buf), 0);
    enc.set_buffer(2, Some(&scale_buf), 0);
    enc.set_buffer(3, Some(&bias_buf), 0);
    enc.set_buffer(4, Some(&up_buf), 0);
    enc.set_buffer(5, Some(&scale_buf), 0);
    enc.set_buffer(6, Some(&bias_buf), 0);
    enc.set_buffer(7, Some(&hidden_bf16), 0);
    enc.set_buffer(8, Some(&tile_buf), 0);
    enc.set_buffer(9, Some(&perm_buf), 0);
    enc.set_bytes(10, 16, gate_dims.as_ptr().cast::<std::ffi::c_void>());
    enc.dispatch_thread_groups(
        MTLSize::new((max_m / 16) as u64, inter.div_ceil(32) as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    enc.set_compute_pipeline_state(pso_scatter);
    enc.set_buffer(0, Some(&hidden_bf16), 0);
    enc.set_buffer(1, Some(&down_buf), 0);
    enc.set_buffer(2, Some(&down_scale_buf), 0);
    enc.set_buffer(3, Some(&down_bias_buf), 0);
    enc.set_buffer(4, Some(&out_buf), 0);
    enc.set_buffer(5, Some(&tile_buf), 0);
    enc.set_buffer(6, Some(&perm_buf), 0);
    enc.set_bytes(7, 16, down_dims.as_ptr().cast::<std::ffi::c_void>());
    enc.dispatch_thread_groups(
        MTLSize::new((max_m / 16) as u64, hidden.div_ceil(32) as u64, 1),
        MTLSize::new(32, 1, 1),
    );
    guard.end();
    commit_and_wait(cb)?;
    let gpu = read_f32_buffer(&out_buf, max_m * hidden)?;

    let deq = |q: &[u8], e: usize, row: usize, col: usize, out_dim: usize, in_dim: usize| {
        let g = col / FAST_QMV_GROUP_SIZE;
        let s = scales[(e * out_dim + row) * groups + g];
        let b = biases[(e * out_dim + row) * groups + g];
        round(f32::from(q[(e * out_dim + row) * in_dim + col]) * s + b)
    };
    let deq_down = |e: usize, row: usize, col: usize| {
        let g = col / FAST_QMV_GROUP_SIZE;
        let s = down_scales[(e * hidden + row) * down_groups + g];
        let b = down_biases[(e * hidden + row) * down_groups + g];
        round(f32::from(q_down[(e * hidden + row) * inter + col]) * s + b)
    };
    let mut hidden_cpu = vec![0.0_f32; max_m * inter];
    for row in 0..max_m {
        let expert = tile_expert[row / 16] as usize;
        let token = perm[row] as usize / top_k;
        for col in 0..inter {
            let mut gate_acc = 0.0_f32;
            let mut up_acc = 0.0_f32;
            for kk in 0..hidden {
                let a = round(input[token * hidden + kk]);
                gate_acc += a * deq(&q_gate, expert, col, kk, inter, hidden);
                up_acc += a * deq(&q_up, expert, col, kk, inter, hidden);
            }
            hidden_cpu[row * inter + col] =
                round((gate_acc / (1.0 + (-gate_acc).exp())) * up_acc);
        }
    }
    let mut cpu = vec![0.0_f32; max_m * hidden];
    for row in 0..max_m {
        let expert = tile_expert[row / 16] as usize;
        let slot = perm[row] as usize;
        for out in 0..hidden {
            let mut acc = 0.0_f32;
            for kk in 0..inter {
                acc += hidden_cpu[row * inter + kk] * deq_down(expert, out, kk);
            }
            cpu[slot * hidden + out] = acc;
        }
    }
    Ok((gpu, cpu))
}

/// f32 -> f16 -> f32 with ties to even (no overflow in these inputs).
fn f16_round(x: f32) -> f32 {
    let exp = ((x.to_bits() >> 23) & 0xff) as i32 - 127;
    // Normal f16 keeps 10 fraction bits; below 2^-14 the quantum is 2^-24.
    let quantum = 2.0_f32.powi(exp.max(-14) - 10);
    (x / quantum).round_ties_even() * quantum
}

fn max_rel_error(got: &[f32], want: &[f32]) -> (f32, f32) {
    got.iter().zip(want).fold((0.0_f32, 0.0_f32), |(abs, rel), (g, c)| {
        let d = (g - c).abs();
        (abs.max(d), rel.max(d / c.abs().max(1e-3)))
    })
}

/// D-30B — diagnostic : fused u4 gate/up/swiglu + scatter aux dims RÉELLES du
/// Qwen3-30B (inter=768, hidden=2048 → 32 groupes), vs oracle CPU f32. Le test
/// `..._matches_cpu` ne couvre que hidden=64 (1 groupe) ; celui-ci expose un
/// éventuel bug de group/stride u4 au vrai K.
#[test]
fn coop_qb_grouped_u4_gate_up_swiglu_scatter_matches_cpu_30b_scale() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (Some(pso_gate_up), Some(pso_scatter)) = (
        executor.na_gemm_coop_qb_grouped_gate_up_swiglu_u4.clone(),
        executor.na_gemm_coop_qb_grouped_scatter_u4.clone(),
    ) else {
        eprintln!("skip: coop qb grouped u4 indisponible (macOS < 26 ?)");
        return Ok(());
    };
    let (gpu, cpu) = grouped_u4_30b_scale(&executor, &pso_gate_up, &pso_scatter, bf16_round)?;
    let (max_abs, max_rel) = max_rel_error(&gpu, &cpu);
    eprintln!("coop_u4_30b_scale max_abs={max_abs:.6} max_rel={max_rel:.4}");
    // Tolérance bf16 tensor-core sur K=2048 : ~1e-2 rel attendu si correct.
    assert!(
        max_rel < 5.0e-2,
        "fused u4 grouped diverge de l'oracle f32 aux dims 30B: max_abs={max_abs} max_rel={max_rel}"
    );
    Ok(())
}

/// The f16 operand variants follow an oracle rounded to f16 as closely as the
/// bf16 kernels follow theirs, and land closer to the unrounded f32 oracle.
#[test]
fn coop_qb_grouped_u4_f16_is_closer_to_f32_than_bf16() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (Some(gu), Some(sc), Some(gu16), Some(sc16)) = (
        executor.na_gemm_coop_qb_grouped_gate_up_swiglu_u4.clone(),
        executor.na_gemm_coop_qb_grouped_scatter_u4.clone(),
        executor.na_gemm_coop_qb_grouped_gate_up_swiglu_u4_f16.clone(),
        executor.na_gemm_coop_qb_grouped_scatter_u4_f16.clone(),
    ) else {
        eprintln!("skip: coop qb grouped u4 indisponible (macOS < 26 ?)");
        return Ok(());
    };
    let (bf16_gpu, _) = grouped_u4_30b_scale(&executor, &gu, &sc, bf16_round)?;
    let (f16_gpu, f16_cpu) = grouped_u4_30b_scale(&executor, &gu16, &sc16, f16_round)?;
    let (_, exact) = grouped_u4_30b_scale(&executor, &gu, &sc, |x| x)?;
    let (_, own) = max_rel_error(&f16_gpu, &f16_cpu);
    let (_, bf16_err) = max_rel_error(&bf16_gpu, &exact);
    let (_, f16_err) = max_rel_error(&f16_gpu, &exact);
    eprintln!("coop_u4 f16 vs own oracle {own:.5}, vs f32: f16 {f16_err:.5} bf16 {bf16_err:.5}");
    assert!(own < 5.0e-2, "f16 grouped u4 diverges from its oracle: {own}");
    assert!(f16_err < bf16_err, "f16 {f16_err} not closer to f32 than bf16 {bf16_err}");
    Ok(())
}

/// D-30B — chemin routed-only coop COMPLET (`encode_moe_routed_rows_coop`) avec
/// routage RÉEL (router → topk → grouping GPU → experts → weighted-sum) vs oracle
/// CPU bâti sur les indices/scores lus DEPUIS le GPU. Isole grouping + weighted-sum
/// (l'expert GEMM est déjà prouvé exact). Reproduit le bug 30B si présent.
#[test]
fn moe_routed_rows_coop_full_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if executor.na_gemm_coop_qb_grouped_gate_up_swiglu_u4.is_none() {
        eprintln!("skip: coop qb grouped u4 indisponible (macOS < 26 ?)");
        return Ok(());
    }
    // gate/up SwiGLU fusé + u4 requis par coop_compatible.
    let _fused = moe_coop_fused_swiglu_enabled();

    // Échelle 30B : 128 experts, top_k=8, ≥256 lignes → nombreux experts en
    // multi-tuiles inégales, le régime du run réel divergent. inter/hidden réduits
    // pour un oracle CPU rapide (le bug ne reproduit PAS ici : il vit dans
    // l'intégration résidente 48 couches, cf. RAPPORT_D30B).
    let (experts, rows, top_k, inter, hidden) =
        (128_usize, 256_usize, 8_usize, 128_usize, 256_usize);
    let n_check = rows;
    let total = rows * top_k;
    let groups_gu = hidden / FAST_QMV_GROUP_SIZE;
    let groups_dn = inter / FAST_QMV_GROUP_SIZE;

    let input: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.03)
        .collect();
    // Router dense f32 [experts, hidden] : chaque token favorise des experts distincts.
    let router: Vec<f32> = (0..experts * hidden)
        .map(|i| {
            let e = i / hidden;
            let h = i % hidden;
            (((e * 13 + h * 7) % 19) as f32 - 9.0) * 0.02
        })
        .collect();

    let pack_u4 = |q: &[u8], e: usize, out_dim: usize, in_dim: usize| {
        let pc = in_dim / 8;
        let mut p = vec![0_u32; e * out_dim * pc];
        for ee in 0..e {
            for r in 0..out_dim {
                for c in 0..in_dim {
                    let w = (ee * out_dim + r) * pc + c / 8;
                    p[w] |= u32::from(q[(ee * out_dim + r) * in_dim + c]) << ((c % 8) * 4);
                }
            }
        }
        p
    };
    let q_gate: Vec<u8> = (0..experts * inter * hidden)
        .map(|i| ((i * 7 + 3) % 16) as u8)
        .collect();
    let q_up: Vec<u8> = (0..experts * inter * hidden)
        .map(|i| ((i * 5 + 9) % 16) as u8)
        .collect();
    let q_down: Vec<u8> = (0..experts * hidden * inter)
        .map(|i| ((i * 11 + 1) % 16) as u8)
        .collect();
    let s_gu: Vec<f32> = (0..experts * inter * groups_gu)
        .map(|i| bf16_round(0.002 + (i % 5) as f32 * 0.0002))
        .collect();
    let b_gu: Vec<f32> = (0..experts * inter * groups_gu)
        .map(|i| bf16_round(-0.03 + (i % 7) as f32 * 0.004))
        .collect();
    let s_dn: Vec<f32> = (0..experts * hidden * groups_dn)
        .map(|i| bf16_round(0.0015 + (i % 3) as f32 * 0.0003))
        .collect();
    let b_dn: Vec<f32> = (0..experts * hidden * groups_dn)
        .map(|i| bf16_round(-0.02 + (i % 5) as f32 * 0.003))
        .collect();

    let mk_stacked = |q: &[u8],
                      s: &[f32],
                      b: &[f32],
                      out_dim: usize,
                      in_dim: usize|
     -> Result<StackedAffineBuffers> {
        Ok(StackedAffineBuffers {
            packed: executor.buffer_from_slice(&pack_u4(q, experts, out_dim, in_dim), "st_p")?,
            packed_offset: 0,
            scales: executor.buffer_from_f32_as_bf16(s, "st_s")?,
            scales_offset: 0,
            biases: executor.buffer_from_f32_as_bf16(b, "st_b")?,
            biases_offset: 0,
            experts,
            out_dim,
            in_dim,
            packed_cols: in_dim / 8,
            group_size: FAST_QMV_GROUP_SIZE,
            bits: FAST_QMV_BITS,
            groups: in_dim / FAST_QMV_GROUP_SIZE,
        })
    };
    let stacked = StackedMoeBuffers {
        gate: mk_stacked(&q_gate, &s_gu, &b_gu, inter, hidden)?,
        up: mk_stacked(&q_up, &s_gu, &b_gu, inter, hidden)?,
        down: mk_stacked(&q_down, &s_dn, &b_dn, hidden, inter)?,
    };
    let router_buf_w = executor.upload_f32_buffer(&router, "rt_router_w")?;
    let weights = MetalMoeRoutedWeights {
        router: MetalLinearWeightBuffers::Dense {
            rhs: router_buf_w,
            rhs_bf16: None,
            out_dim: experts,
            in_dim: hidden,
        },
        stacked,
    };

    let input_buf = executor.upload_f32_buffer(&input, "rt_input")?;
    let router_buf = executor.uncached_f32_buffer(rows * experts, "rt_router")?;
    let indices_buf = executor.uncached_u32_buffer(total, "rt_indices")?;
    let scores_buf = executor.uncached_f32_buffer(total, "rt_scores")?;
    let down_buf = executor.uncached_f32_buffer(total * hidden, "rt_down")?;
    let output_buf = executor.uncached_f32_buffer(rows * hidden, "rt_out")?;

    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    let mut owned: Vec<metal::Buffer> = Vec::new();
    executor.encode_moe_routed_rows_coop(
        enc,
        &mut owned,
        &input_buf,
        None,
        &output_buf,
        &router_buf,
        &indices_buf,
        &scores_buf,
        &down_buf,
        rows,
        hidden,
        &weights,
        top_k,
        crate::RouterScore::Softmax,
    )?;
    guard.end();
    commit_and_wait(cb)?;
    let gpu = read_f32_buffer(&output_buf, rows * hidden)?;
    let indices = read_u32_buffer(&indices_buf, total)?;
    let scores = read_f32_buffer(&scores_buf, total)?;

    // Oracle CPU : experts sélectionnés par le GPU, arithmétique bf16 comme les kernels.
    let deq = |q: &[u8],
               s: &[f32],
               b: &[f32],
               e: usize,
               r: usize,
               c: usize,
               out_dim: usize,
               in_dim: usize,
               grp: usize| {
        let g = c / FAST_QMV_GROUP_SIZE;
        bf16_round(
            f32::from(q[(e * out_dim + r) * in_dim + c]) * s[(e * out_dim + r) * grp + g]
                + b[(e * out_dim + r) * grp + g],
        )
    };
    let mut cpu = vec![0.0_f32; n_check * hidden];
    for t in 0..n_check {
        for k in 0..top_k {
            let e = indices[t * top_k + k] as usize;
            let sc = scores[t * top_k + k];
            // hidden2 = silu(gate·x)·(up·x), en bf16.
            let mut h2 = vec![0.0_f32; inter];
            for (col, h2_value) in h2.iter_mut().enumerate().take(inter) {
                let mut ga = 0.0_f32;
                let mut ua = 0.0_f32;
                for kk in 0..hidden {
                    let a = bf16_round(input[t * hidden + kk]);
                    ga += a * deq(&q_gate, &s_gu, &b_gu, e, col, kk, inter, hidden, groups_gu);
                    ua += a * deq(&q_up, &s_gu, &b_gu, e, col, kk, inter, hidden, groups_gu);
                }
                *h2_value = bf16_round((ga / (1.0 + (-ga).exp())) * ua);
            }
            for o in 0..hidden {
                let mut acc = 0.0_f32;
                for (kk, &h2_value) in h2.iter().enumerate().take(inter) {
                    acc += h2_value
                        * deq(&q_down, &s_dn, &b_dn, e, o, kk, hidden, inter, groups_dn);
                }
                cpu[t * hidden + o] += sc * acc;
            }
        }
    }
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    for (g, c) in gpu.iter().zip(cpu.iter()) {
        let abs = (g - c).abs();
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(abs / c.abs().max(1e-3));
    }
    eprintln!(
        "moe_routed_coop_full max_abs={max_abs:.6} max_rel={max_rel:.4} indices[..8]={:?}",
        &indices[..8.min(indices.len())]
    );
    assert!(
        max_rel < 5.0e-2,
        "routed coop complet diverge de l'oracle f32: max_abs={max_abs} max_rel={max_rel}"
    );
    Ok(())
}

/// D-COOP-2 — oracle GPU gather vs coop groupé aux dimensions 30B réelles
/// (`hidden=2048`, `inter=768`, `experts=128`, `top_k=8`). Le routeur nul force
/// les mêmes 8 experts pour chaque row : avec 24 rows, chaque expert sélectionné
/// reçoit >16 lignes, donc le chemin coop exerce plusieurs tiles et du padding
/// sentinelle. Le contrat est numérique, pas bit-identique : gather QMV par ligne
/// et coop groupé tensor-core n'ont pas le même ordre de réduction.
#[test]
fn moe_routed_rows_coop_matches_gather_30b_multitile() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if executor.na_gemm_coop_qb_grouped_gate_up_swiglu_u4.is_none() {
        eprintln!("skip: coop qb grouped u4 indisponible (macOS < 26 ?)");
        return Ok(());
    }

    let (experts, rows, top_k, inter, hidden) =
        (128_usize, 24_usize, 8_usize, 768_usize, 2048_usize);
    let total = rows * top_k;

    let mut input = Vec::with_capacity(rows * hidden);
    for row in 0..rows {
        input.extend_from_slice(&varied_row(hidden, 200 + row));
    }
    let router = vec![0.0_f32; experts * hidden];
    let stacked = StackedMoeBuffers {
        gate: test_stacked_affine_varied_u4_group(&executor, experts, inter, hidden, 3)?,
        up: test_stacked_affine_varied_u4_group(&executor, experts, inter, hidden, 11)?,
        down: test_stacked_affine_varied_u4_group(&executor, experts, hidden, inter, 19)?,
    };
    let router_buf_w = executor.upload_f32_buffer(&router, "dcoop2_router_w")?;
    let weights = MetalMoeRoutedWeights {
        router: MetalLinearWeightBuffers::Dense {
            rhs: router_buf_w,
            rhs_bf16: None,
            out_dim: experts,
            in_dim: hidden,
        },
        stacked,
    };

    let input_buf = executor.upload_f32_buffer(&input, "dcoop2_input")?;
    let router_buf = executor.uncached_f32_buffer(rows * experts, "dcoop2_router")?;
    let indices_buf = executor.uncached_u32_buffer(total, "dcoop2_indices")?;
    let scores_buf = executor.uncached_f32_buffer(total, "dcoop2_scores")?;
    let coop_down = executor.uncached_f32_buffer(total * hidden, "dcoop2_coop_down")?;
    let coop_out = executor.uncached_f32_buffer(rows * hidden, "dcoop2_coop_out")?;

    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    let mut owned = Vec::new();
    executor.encode_moe_routed_rows_coop(
        enc,
        &mut owned,
        &input_buf,
        None,
        &coop_out,
        &router_buf,
        &indices_buf,
        &scores_buf,
        &coop_down,
        rows,
        hidden,
        &weights,
        top_k,
        crate::RouterScore::Softmax,
    )?;
    guard.end();
    commit_and_wait(cb)?;

    let indices = read_u32_buffer(&indices_buf, total)?;
    let mut counts = vec![0_usize; experts];
    for expert in &indices {
        let idx = usize::try_from(*expert)
            .map_err(|_| InferError::Metal(format!("expert hors usize: {expert}")))?;
        counts[idx] += 1;
    }
    let selected = counts
        .iter()
        .filter(|count| **count > 0)
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(
        selected.len(),
        top_k,
        "routeur nul attendu sur exactement top_k experts"
    );
    for count in selected {
        assert_eq!(
            count, rows,
            "chaque expert sélectionné reçoit une row par token"
        );
        assert!(count > 16, "le test doit forcer le régime multi-tile");
    }

    let gather_hidden = executor.private_f32_buffer(total * inter, "dcoop2_gather_hidden")?;
    let gather_down = executor.uncached_f32_buffer(total * hidden, "dcoop2_gather_down")?;
    let gather_out = executor.uncached_f32_buffer(rows * hidden, "dcoop2_gather_out")?;

    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    let mut owned = Vec::new();
    let used_fused = executor.encode_gather_gate_up_swiglu(
        enc,
        &mut owned,
        &input_buf,
        rows,
        &weights.stacked.gate,
        &weights.stacked.up,
        &indices_buf,
        total,
        &gather_hidden,
    )?;
    assert!(
        used_fused,
        "gather gate/up u4 rapide attendu aux dimensions 30B"
    );
    executor.encode_gather_matmul(
        enc,
        &mut owned,
        &gather_hidden,
        total,
        &weights.stacked.down,
        &indices_buf,
        total,
        &gather_down,
    )?;
    executor.encode_weighted_sum_grouped_topk(
        enc,
        &mut owned,
        &gather_down,
        &scores_buf,
        &gather_out,
        rows,
        top_k,
        hidden,
    )?;
    guard.end();
    commit_and_wait(cb)?;

    let coop = read_f32_buffer(&coop_out, rows * hidden)?;
    let gather = read_f32_buffer(&gather_out, rows * hidden)?;
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    for (left, right) in coop.iter().zip(gather.iter()) {
        let abs = (left - right).abs();
        max_abs = max_abs.max(abs);
        sum_abs += f64::from(abs);
    }
    let mean_abs = sum_abs / coop.len() as f64;
    eprintln!("dcoop2 gather_vs_coop max_abs={max_abs:.6} mean_abs={mean_abs:.6}");
    assert!(
        max_abs < 1.0 && mean_abs < 5.0e-3,
        "routed coop 30B multi-tile hors classe numérique: max_abs={max_abs} mean_abs={mean_abs}"
    );
    Ok(())
}

/// Parité BIT-À-BIT u4 vs u8 des kernels MoE coop groupés, à poids logiques
/// identiques (q ∈ [0,15], scales/biases identiques). Les deux chemins dé-quantifient
/// `bfloat(q*s+b)` et alimentent la MÊME MMA tensor-core ; ils ne diffèrent que par
/// l'extraction du nibble et le stride packed (K/8 vs K/4). Le chemin u8 est le
/// référentiel byte-identique en prod (défaut ON depuis 94c5a89). Une égalité
/// bit-à-bit prouve que le port u4 (packing, ordre des nibbles, offset de groupe) est
/// correct — donc toute divergence de l'oracle greedy 4-bit vient de la précision
/// bf16/tensor-core structurelle, PAS d'un bug du kernel u4.
#[test]
fn coop_qb_grouped_u4_bit_identical_to_u8_same_weights() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (Some(pso_gu_u4), Some(pso_sc_u4), Some(pso_gu_u8), Some(pso_sc_u8)) = (
        executor.na_gemm_coop_qb_grouped_gate_up_swiglu_u4.clone(),
        executor.na_gemm_coop_qb_grouped_scatter_u4.clone(),
        executor.na_gemm_coop_qb_grouped_gate_up_swiglu.clone(),
        executor.na_gemm_coop_qb_grouped_scatter.clone(),
    ) else {
        eprintln!("skip: kernels coop groupés indisponibles (macOS < 26 ?)");
        return Ok(());
    };

    let (experts, rows, top_k, inter, hidden) = (2_usize, 16_usize, 2_usize, 128_usize, 128_usize);
    let max_m = rows * top_k;
    let groups = hidden / FAST_QMV_GROUP_SIZE;
    let tile_expert = vec![0_u32, 1_u32];
    let perm = (0..max_m as u32).collect::<Vec<_>>();
    let input = (0..rows * hidden)
        .map(|idx| ((idx % 29) as f32 - 14.0) * 0.02)
        .collect::<Vec<_>>();
    // q ∈ [0,15] : valide pour u4 ET u8 (sous-ensemble), donc dé-quant identique.
    let q_gate = (0..experts * inter * hidden)
        .map(|idx| ((idx * 7 + 3) % 16) as u8)
        .collect::<Vec<_>>();
    let q_up = (0..experts * inter * hidden)
        .map(|idx| ((idx * 5 + 9) % 16) as u8)
        .collect::<Vec<_>>();
    let q_down = (0..experts * hidden * inter)
        .map(|idx| ((idx * 11 + 1) % 16) as u8)
        .collect::<Vec<_>>();
    let scales = (0..experts * inter * groups)
        .map(|idx| bf16_round(0.002 + (idx % 5) as f32 * 0.0002))
        .collect::<Vec<_>>();
    let biases = (0..experts * inter * groups)
        .map(|idx| bf16_round(-0.03 + (idx % 7) as f32 * 0.004))
        .collect::<Vec<_>>();
    let down_scales = (0..experts * hidden * groups)
        .map(|idx| bf16_round(0.0015 + (idx % 3) as f32 * 0.0003))
        .collect::<Vec<_>>();
    let down_biases = (0..experts * hidden * groups)
        .map(|idx| bf16_round(-0.02 + (idx % 5) as f32 * 0.003))
        .collect::<Vec<_>>();

    let pack_u4 = |q: &[u8], experts: usize, out_dim: usize, in_dim: usize| {
        let packed_cols = in_dim / 8;
        let mut packed = vec![0_u32; experts * out_dim * packed_cols];
        for e in 0..experts {
            for row in 0..out_dim {
                for col in 0..in_dim {
                    let word = (e * out_dim + row) * packed_cols + col / 8;
                    packed[word] |=
                        u32::from(q[(e * out_dim + row) * in_dim + col]) << ((col % 8) * 4);
                }
            }
        }
        packed
    };
    let pack_u8 = |q: &[u8], experts: usize, out_dim: usize, in_dim: usize| {
        let packed_cols = in_dim / 4;
        let mut packed = vec![0_u32; experts * out_dim * packed_cols];
        for e in 0..experts {
            for row in 0..out_dim {
                for col in 0..in_dim {
                    let word = (e * out_dim + row) * packed_cols + col / 4;
                    packed[word] |=
                        u32::from(q[(e * out_dim + row) * in_dim + col]) << ((col % 4) * 8);
                }
            }
        }
        packed
    };

    let input_buf = executor.upload_f32_buffer(&input, "coop_bid_input")?;
    let scale_buf = executor.buffer_from_f32_as_bf16(&scales, "coop_bid_scales")?;
    let bias_buf = executor.buffer_from_f32_as_bf16(&biases, "coop_bid_biases")?;
    let down_scale_buf = executor.buffer_from_f32_as_bf16(&down_scales, "coop_bid_dscales")?;
    let down_bias_buf = executor.buffer_from_f32_as_bf16(&down_biases, "coop_bid_dbiases")?;
    let tile_buf = executor.upload_u32_buffer(&tile_expert, "coop_bid_tile")?;
    let perm_buf = executor.upload_u32_buffer(&perm, "coop_bid_perm")?;

    let gate_dims = [max_m as u32, inter as u32, hidden as u32, top_k as u32];
    let down_dims = [max_m as u32, hidden as u32, inter as u32, 0];

    // Un chemin (gate_up_swiglu -> scatter) paramétré par les PSOs et le packing.
    let run_chain = |gate_packed: &[u32],
                     up_packed: &[u32],
                     down_packed: &[u32],
                     pso_gu: &metal::ComputePipelineState,
                     pso_sc: &metal::ComputePipelineState,
                     tag: &'static str|
     -> Result<Vec<f32>> {
        let gate_buf = executor.buffer_from_slice(gate_packed, "coop_bid_gate")?;
        let up_buf = executor.buffer_from_slice(up_packed, "coop_bid_up")?;
        let down_buf = executor.buffer_from_slice(down_packed, "coop_bid_down")?;
        let hidden_bf16 = executor.private_bf16_buffer(max_m * inter, "coop_bid_hidden")?;
        let out_buf = executor.uncached_f32_buffer(max_m * hidden, tag)?;
        let cb = executor.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(enc);
        enc.set_compute_pipeline_state(pso_gu);
        enc.set_buffer(0, Some(&input_buf), 0);
        enc.set_buffer(1, Some(&gate_buf), 0);
        enc.set_buffer(2, Some(&scale_buf), 0);
        enc.set_buffer(3, Some(&bias_buf), 0);
        enc.set_buffer(4, Some(&up_buf), 0);
        enc.set_buffer(5, Some(&scale_buf), 0);
        enc.set_buffer(6, Some(&bias_buf), 0);
        enc.set_buffer(7, Some(&hidden_bf16), 0);
        enc.set_buffer(8, Some(&tile_buf), 0);
        enc.set_buffer(9, Some(&perm_buf), 0);
        enc.set_bytes(10, 16, gate_dims.as_ptr().cast::<std::ffi::c_void>());
        enc.dispatch_thread_groups(
            MTLSize::new((max_m / 16) as u64, inter.div_ceil(32) as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.set_compute_pipeline_state(pso_sc);
        enc.set_buffer(0, Some(&hidden_bf16), 0);
        enc.set_buffer(1, Some(&down_buf), 0);
        enc.set_buffer(2, Some(&down_scale_buf), 0);
        enc.set_buffer(3, Some(&down_bias_buf), 0);
        enc.set_buffer(4, Some(&out_buf), 0);
        enc.set_buffer(5, Some(&tile_buf), 0);
        enc.set_buffer(6, Some(&perm_buf), 0);
        enc.set_bytes(7, 16, down_dims.as_ptr().cast::<std::ffi::c_void>());
        enc.dispatch_thread_groups(
            MTLSize::new((max_m / 16) as u64, hidden.div_ceil(32) as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        guard.end();
        commit_and_wait(cb)?;
        read_f32_buffer(&out_buf, max_m * hidden)
    };

    let out_u4 = run_chain(
        &pack_u4(&q_gate, experts, inter, hidden),
        &pack_u4(&q_up, experts, inter, hidden),
        &pack_u4(&q_down, experts, hidden, inter),
        &pso_gu_u4,
        &pso_sc_u4,
        "coop_bid_out_u4",
    )?;
    let out_u8 = run_chain(
        &pack_u8(&q_gate, experts, inter, hidden),
        &pack_u8(&q_up, experts, inter, hidden),
        &pack_u8(&q_down, experts, hidden, inter),
        &pso_gu_u8,
        &pso_sc_u8,
        "coop_bid_out_u8",
    )?;

    assert_eq!(out_u4.len(), out_u8.len());
    for (idx, (a, b)) in out_u4.iter().zip(out_u8.iter()).enumerate() {
        assert!(
            a.to_bits() == b.to_bits(),
            "divergence bit-à-bit u4/u8 index={idx} u4={a} u8={b}"
        );
    }
    Ok(())
}

/// Parité BIT-À-BIT u4 vs u8 du GEMM NA tuilé dense (`gemm_nax_coop_qb_tiled*`),
/// à poids logiques identiques (q ∈ [0,15], scales/biases identiques). Le chemin u4
/// dense est DÉFAUT ON (SARAGOSSA_RUST_QMM_NA_FUSED_TILED_U4) ; ce test prouve que le
/// dé-paquetage nibble/stride u4 est correct (aucun bug), donc sa sensibilité aux
/// near-ties de l'oracle greedy est PUREMENT la précision bf16 tensor-core, la même
/// que le chemin u8 promu en prod (6156f29).
#[test]
fn coop_qb_tiled_u4_gate_up_swiglu_bit_identical_to_separate_passes() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (Some(pso_fused), Some(pso_tiled)) = (
        executor.na_gemm_coop_qb_tiled_u4_gate_up_swiglu.clone(),
        executor.na_gemm_coop_qb_tiled_u4.clone(),
    ) else {
        eprintln!("skip: coop qb tiled u4 fusionné indisponible (macOS < 26 ?)");
        return Ok(());
    };
    // M non multiple de 32 : exerce les fragments A masqués et le store masqué.
    let (m, n, k) = (77_usize, 128_usize, 512_usize);
    let groups = k / FAST_QMV_GROUP_SIZE;
    let lhs = (0..m * k)
        .map(|idx| ((idx % 29) as f32 - 14.0) * 0.013)
        .collect::<Vec<_>>();
    let weight = |seed: usize| -> Result<(metal::Buffer, metal::Buffer, metal::Buffer)> {
        let mut packed = vec![0_u32; n * (k / 8)];
        for nn in 0..n {
            for kk in 0..k {
                let q = ((nn * k + kk) * 7 + seed) % 16;
                packed[nn * (k / 8) + kk / 8] |= (q as u32) << ((kk % 8) * 4);
            }
        }
        let scales = (0..n * groups)
            .map(|idx| bf16_round(0.002 + ((idx + seed) % 5) as f32 * 0.0002))
            .collect::<Vec<_>>();
        let biases = (0..n * groups)
            .map(|idx| bf16_round(-0.03 + ((idx + seed) % 7) as f32 * 0.004))
            .collect::<Vec<_>>();
        Ok((
            executor.buffer_from_slice(&packed, "fused_bid_packed")?,
            executor.buffer_from_f32_as_bf16(&scales, "fused_bid_s")?,
            executor.buffer_from_f32_as_bf16(&biases, "fused_bid_b")?,
        ))
    };
    let (gp, gs, gb) = weight(3)?;
    let (up, us, ub) = weight(11)?;
    let a_f32 = executor.upload_f32_buffer(&lhs, "fused_bid_a")?;
    let a_bf16 = executor.private_bf16_buffer(m * k, "fused_bid_a_bf16")?;
    let mnk = [m as u32, n as u32, k as u32, 0];
    let width = pso_tiled.thread_execution_width().max(1);
    let grid = MTLSize::new(m.div_ceil(64) as u64, (n / 64) as u64, 1);
    let tg = MTLSize::new(width * 4, 1, 1);

    // Référence : deux GEMM tuilés f32, swiglu_f32, f32_to_bf16.
    let gate_out = executor.uncached_f32_buffer(m * n, "fused_bid_gate")?;
    let up_out = executor.uncached_f32_buffer(m * n, "fused_bid_up")?;
    let swiglu_out = executor.uncached_f32_buffer(m * n, "fused_bid_swiglu")?;
    // Sorties bf16 partagées, comparées mot à mot (u32 = deux bf16).
    let reference_bf16 =
        executor.scratch_buffer(m * n, MetalBufferElement::Bf16, "fused_bid_ref_bf16")?;
    let fused_bf16 =
        executor.scratch_buffer(m * n, MetalBufferElement::Bf16, "fused_bid_fused_bf16")?;
    let cb = executor.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(enc);
    executor.encode_f32_to_bf16(enc, &a_f32, &a_bf16, m * k)?;
    for (packed, scales, biases, out) in [(&gp, &gs, &gb, &gate_out), (&up, &us, &ub, &up_out)] {
        enc.set_compute_pipeline_state(&pso_tiled);
        enc.set_buffer(0, Some(&a_bf16), 0);
        enc.set_buffer(1, Some(packed), 0);
        enc.set_buffer(2, Some(scales), 0);
        enc.set_buffer(3, Some(biases), 0);
        enc.set_buffer(4, Some(out), 0);
        enc.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        enc.dispatch_thread_groups(grid, tg);
        post_dispatch_barrier_buffer(enc, out);
    }
    let mut owned = Vec::new();
    executor.encode_swiglu(enc, &mut owned, &gate_out, &up_out, &swiglu_out, m * n)?;
    executor.encode_f32_to_bf16(enc, &swiglu_out, &reference_bf16, m * n)?;
    // Fusionné.
    enc.set_compute_pipeline_state(&pso_fused);
    enc.set_buffer(0, Some(&a_bf16), 0);
    enc.set_buffer(1, Some(&gp), 0);
    enc.set_buffer(2, Some(&gs), 0);
    enc.set_buffer(3, Some(&gb), 0);
    enc.set_buffer(4, Some(&up), 0);
    enc.set_buffer(5, Some(&us), 0);
    enc.set_buffer(6, Some(&ub), 0);
    enc.set_buffer(7, Some(&fused_bf16), 0);
    enc.set_bytes(8, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
    enc.dispatch_thread_groups(grid, tg);
    post_dispatch_barrier_buffer(enc, &fused_bf16);
    guard.end();
    commit_and_wait(cb)?;
    let reference = read_u32_buffer(&reference_bf16, m * n / 2)?;
    let fused = read_u32_buffer(&fused_bf16, m * n / 2)?;
    let mismatches = reference
        .iter()
        .zip(&fused)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        mismatches, 0,
        "MLP fusionné : {mismatches} mots bf16 diffèrent des passes séparées"
    );
    assert!(reference.iter().any(|word| *word != 0));
    Ok(())
}

#[test]
fn coop_qb_tiled_u4_bit_identical_to_u8_same_weights() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (Some(pso_u4), Some(pso_u8)) = (
        executor.na_gemm_coop_qb_tiled_u4.clone(),
        executor.na_gemm_coop_qb_tiled.clone(),
    ) else {
        eprintln!("skip: coop qb tiled indisponible (macOS < 26 ?)");
        return Ok(());
    };
    let (m, n, k) = (65_usize, 128_usize, 512_usize);
    let groups = k / FAST_QMV_GROUP_SIZE;
    let lhs = (0..m * k)
        .map(|idx| ((idx % 23) as f32 - 11.0) * 0.017)
        .collect::<Vec<_>>();
    // q ∈ [0,15] : valide pour u4 ET u8, donc dé-quant bf16 identique des deux côtés.
    let q = (0..n * k)
        .map(|idx| ((idx * 7 + 3) % 16) as u8)
        .collect::<Vec<_>>();
    let scales = (0..n * groups)
        .map(|idx| bf16_round(0.002 + (idx % 5) as f32 * 0.0002))
        .collect::<Vec<_>>();
    let biases = (0..n * groups)
        .map(|idx| bf16_round(-0.03 + (idx % 7) as f32 * 0.004))
        .collect::<Vec<_>>();
    let mut packed_u4 = vec![0_u32; n * (k / 8)];
    let mut packed_u8 = vec![0_u32; n * (k / 4)];
    for nn in 0..n {
        for kk in 0..k {
            packed_u4[nn * (k / 8) + kk / 8] |= u32::from(q[nn * k + kk]) << ((kk % 8) * 4);
            packed_u8[nn * (k / 4) + kk / 4] |= u32::from(q[nn * k + kk]) << ((kk % 4) * 8);
        }
    }
    let a_f32 = executor.upload_f32_buffer(&lhs, "tiled_bid_a")?;
    let scale_buf = executor.buffer_from_f32_as_bf16(&scales, "tiled_bid_s")?;
    let bias_buf = executor.buffer_from_f32_as_bf16(&biases, "tiled_bid_b")?;
    let a_bf16 = executor.private_bf16_buffer(m * k, "tiled_bid_a_bf16")?;
    let mnk = [m as u32, n as u32, k as u32, 0];
    let run = |packed: &[u32],
               pso: &metal::ComputePipelineState,
               tag: &'static str|
     -> Result<Vec<f32>> {
        let packed_buf = executor.buffer_from_slice(packed, "tiled_bid_packed")?;
        let out = executor.uncached_f32_buffer(m * n, tag)?;
        let cb = executor.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(enc);
        executor.encode_f32_to_bf16(enc, &a_f32, &a_bf16, m * k)?;
        enc.set_compute_pipeline_state(pso);
        enc.set_buffer(0, Some(&a_bf16), 0);
        enc.set_buffer(1, Some(&packed_buf), 0);
        enc.set_buffer(2, Some(&scale_buf), 0);
        enc.set_buffer(3, Some(&bias_buf), 0);
        enc.set_buffer(4, Some(&out), 0);
        enc.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        let width = pso.thread_execution_width().max(1);
        enc.dispatch_thread_groups(
            MTLSize::new(m.div_ceil(64) as u64, (n / 64) as u64, 1),
            MTLSize::new(width * 4, 1, 1),
        );
        guard.end();
        commit_and_wait(cb)?;
        read_f32_buffer(&out, m * n)
    };
    let out_u4 = run(&packed_u4, &pso_u4, "tiled_bid_out_u4")?;
    let out_u8 = run(&packed_u8, &pso_u8, "tiled_bid_out_u8")?;
    assert_eq!(out_u4.len(), out_u8.len());
    for (idx, (a, b)) in out_u4.iter().zip(out_u8.iter()).enumerate() {
        assert!(
            a.to_bits() == b.to_bits(),
            "divergence bit-à-bit tuilé u4/u8 index={idx} u4={a} u8={b}"
        );
    }
    Ok(())
}

/// Prédicat du MLP fusionné : accepte seulement trois poids u4 gs64 sans offset
/// aux bonnes dimensions ; un offset mal aligné (poids poolé, régression de
/// 9f23853), un poids dense ou une forme inattendue renvoient au chemin séparé.
#[test]
fn fused_dense_mlp_supported_rejects_offsets_dense_and_shape() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if executor.na_gemm_coop_qb_tiled_u4_gate_up_swiglu.is_none()
        || !executor.qmm_na_fused_tiled_u4_available(FAST_QMV_GROUP_SIZE)
    {
        eprintln!("skip: coop qb tiled u4 fusionné indisponible (macOS < 26 ?)");
        return Ok(());
    }
    // NOTE: l'assertion positive suppose les flags par défaut
    // (SARAGOSSA_RUST_PREFILL_FUSED_MLP, QMM_NA_FUSED_TILED, QMM_NA_MIN_BATCH ≤ 64).
    let (batch, in_dim, inter_dim) = (64_usize, 2048_usize, 2048_usize);
    // Le prédicat ne lit que les métadonnées : des buffers d'un mot suffisent.
    let word = executor.buffer_from_slice(&[0_u32], "fused_pred_word")?;
    let u4 = |out_dim: usize, in_dim: usize, offset: u64| MetalLinearWeightBuffers::AffineQuantized {
        packed: word.clone(),
        packed_offset: offset,
        scales: word.clone(),
        scales_offset: 0,
        biases: word.clone(),
        biases_offset: 0,
        out_dim,
        in_dim,
        packed_cols: in_dim / 8,
        group_size: FAST_QMV_GROUP_SIZE,
        bits: FAST_QMV_BITS,
        groups: in_dim / FAST_QMV_GROUP_SIZE,
    };
    let gate = u4(inter_dim, in_dim, 0);
    let up = u4(inter_dim, in_dim, 0);
    let down = u4(in_dim, inter_dim, 0);
    let supported = |g: &MetalLinearWeightBuffers, u: &MetalLinearWeightBuffers, d: &MetalLinearWeightBuffers| {
        executor.fused_dense_mlp_supported(batch, in_dim, g, u, d, inter_dim)
    };
    assert!(supported(&gate, &up, &down), "trois poids u4 gs64 sans offset doivent être acceptés");
    // Depuis f2331f6, les vues mmap décalées sont liées : un offset packed
    // aligné sur 16 octets passe, un offset mal aligné renvoie au chemin séparé.
    assert!(
        supported(&u4(inter_dim, in_dim, 64), &up, &down),
        "un offset aligné sur gate doit être accepté"
    );
    assert!(
        !supported(&u4(inter_dim, in_dim, 4), &up, &down),
        "un offset mal aligné sur gate doit renvoyer au chemin séparé"
    );
    assert!(
        !supported(&gate, &up, &u4(in_dim, inter_dim, 4)),
        "un offset mal aligné sur down doit renvoyer au chemin séparé"
    );
    assert!(
        !supported(&gate, &up, &u4(in_dim + 64, inter_dim, 0)),
        "un down de mauvaise sortie doit renvoyer au chemin séparé"
    );
    let dense = MetalLinearWeightBuffers::Dense {
        rhs: word.clone(),
        rhs_bf16: None,
        out_dim: inter_dim,
        in_dim,
    };
    assert!(!supported(&dense, &up, &down), "un poids dense doit renvoyer au chemin séparé");
    assert!(
        !executor.fused_dense_mlp_supported(1, in_dim, &gate, &up, &down, inter_dim),
        "batch 1 reste sur le chemin séparé (kernel NA réservé aux batches ≥ 32)"
    );
    Ok(())
}

/// Exécute le MoE routé coop flint (sigmoïde) avec un routeur identité sur
/// les `experts` premières colonnes : `select(t)` fixe exactement les experts
/// du token `t`. Renvoie (sortie, indices, appels tuilés).
#[expect(
    clippy::too_many_arguments,
    reason = "harnais de test : dimensions et sélection"
)]
fn run_routed_coop_selected(
    executor: &MetalExecutor,
    weights: &MetalMoeRoutedWeights,
    rows: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
    select: &dyn Fn(usize) -> Vec<usize>,
    tiled: bool,
    router_score: crate::RouterScore,
) -> Result<(Vec<f32>, Vec<u32>, usize)> {
    let total = rows * top_k;
    let mut input = Vec::with_capacity(rows * hidden);
    for t in 0..rows {
        let mut row = varied_row(hidden, 300 + t);
        let chosen = select(t);
        assert_eq!(chosen.len(), top_k, "sélection de {top_k} experts attendue");
        for (e, logit) in row.iter_mut().take(experts).enumerate() {
            *logit = if chosen.contains(&e) { 4.0 } else { -4.0 };
        }
        input.extend_from_slice(&row);
    }
    let input_buf = executor.upload_f32_buffer(&input, "tiled_input")?;
    let router_buf = executor.uncached_f32_buffer(rows * experts, "tiled_router")?;
    let indices_buf = executor.uncached_u32_buffer(total, "tiled_indices")?;
    let scores_buf = executor.uncached_f32_buffer(total, "tiled_scores")?;
    let down_buf = executor.uncached_f32_buffer(total * hidden, "tiled_down")?;
    let out_buf = executor.uncached_f32_buffer(rows * hidden, "tiled_out")?;
    let before = moe_coop_tiled_trace_for_test();
    with_flint_moe_coop_tiled_override(tiled, || -> Result<()> {
        let cb = executor.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(enc);
        let mut owned = Vec::new();
        executor.encode_moe_routed_rows_coop(
            enc,
            &mut owned,
            &input_buf,
            None,
            &out_buf,
            &router_buf,
            &indices_buf,
            &scores_buf,
            &down_buf,
            rows,
            hidden,
            weights,
            top_k,
            router_score,
        )?;
        guard.end();
        commit_and_wait(cb)
    })?;
    Ok((
        read_f32_buffer(&out_buf, rows * hidden)?,
        read_u32_buffer(&indices_buf, total)?,
        moe_coop_tiled_trace_for_test() - before,
    ))
}

/// Kernels groupés tuilés (BM × 64) contre les kernels 16 × 32 sur le MoE
/// routé coop flint complet (grouping GPU, gather, SwiGLU, scatter, somme).
/// Même arithmétique et même ordre de K par fragment : sorties bit à bit
/// identiques. Histogrammes : un expert sur toutes les lignes (tuiles pleines
/// et queue), un expert à une ligne, 64 lignes tout juste, de 60 à 299
/// lignes, experts vides ; puis un seul expert sur une tuile partielle.
#[test]
fn moe_routed_coop_tiled_matches_16x32() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if executor
        .na_gemm_coop_qb_grouped_gate_up_swiglu_u4_tiled
        .is_none()
    {
        assert!(
            !executor.na_library_available_for_test(),
            "bibliothèque NA présente mais kernels tuilés absents"
        );
        eprintln!("skip: coop tuilé indisponible (macOS < 26 ?)");
        return Ok(());
    }
    let (experts, inter, hidden) = (16_usize, 128_usize, 256_usize);
    let router = (0..experts * hidden)
        .map(|i| if i / hidden == i % hidden { 1.0 } else { 0.0 })
        .collect::<Vec<f32>>();
    let weights = MetalMoeRoutedWeights {
        router: MetalLinearWeightBuffers::Dense {
            rhs: executor.upload_f32_buffer(&router, "tiled_router_w")?,
            rhs_bf16: None,
            out_dim: experts,
            in_dim: hidden,
        },
        stacked: StackedMoeBuffers {
            gate: test_stacked_affine_varied_u4_group(&executor, experts, inter, hidden, 5)?,
            up: test_stacked_affine_varied_u4_group(&executor, experts, inter, hidden, 13)?,
            down: test_stacked_affine_varied_u4_group(&executor, experts, hidden, inter, 23)?,
        },
    };
    let unbalanced = |t: usize| {
        vec![
            0,
            if t == 0 { 1 } else { 7 },
            2 + t % 3,
            5 + t % 2,
            if t < 64 { 8 } else { 9 },
            if t.is_multiple_of(5) { 10 } else { 11 },
        ]
    };
    let single = |_t: usize| vec![3];
    type Select<'a> = &'a dyn Fn(usize) -> Vec<usize>;
    let cases: [(&str, usize, usize, Select); 2] = [
        ("déséquilibré", 300, 6, &unbalanced),
        ("un expert", 5, 1, &single),
    ];
    for score in [crate::RouterScore::Sigmoid, crate::RouterScore::Softmax] {
        for (label, rows, top_k, select) in cases {
            let run = |tiled| {
                run_routed_coop_selected(
                    &executor, &weights, rows, hidden, experts, top_k, select, tiled, score,
                )
            };
            let (base, base_idx, base_calls) = run(false)?;
            let (tiled, tiled_idx, tiled_calls) = run(true)?;
            assert_eq!((base_calls, tiled_calls), (0, 1), "{label}: chemin tuilé");
            assert_eq!(base_idx, tiled_idx, "{label}: routage");
            let mut counts = vec![0_usize; experts];
            for &e in &tiled_idx {
                counts[e as usize] += 1;
            }
            let mut expected = vec![0_usize; experts];
            for t in 0..rows {
                for e in select(t) {
                    expected[e] += 1;
                }
            }
            assert_eq!(counts, expected, "{label}: histogramme");
            let gap = base
                .iter()
                .zip(&tiled)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let scale = base.iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
            eprintln!("coop tuilé {label}: histogramme {counts:?} écart {gap} échelle {scale}");
            assert!(scale > 0.0, "{label}: sortie nulle");
            let same_bits = base
                .iter()
                .zip(&tiled)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same_bits, "{label}: tuilé != 16×32, écart {gap}");
        }
    }
    Ok(())
}
