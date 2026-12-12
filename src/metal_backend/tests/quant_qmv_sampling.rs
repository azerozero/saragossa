#[test]
fn dense_gemm_tiled_matches_cpu() -> Result<()> {
    let executor = match test_executor()? {
        Some(executor) => executor,
        None => return Ok(()),
    };
    // Dimensions that are not multiples of the 16 tile → exercises the edges (batch=20,
    // out=18, in=40).
    let (batch, out_dim, in_dim) = (20usize, 18usize, 40usize);
    let lhs: Vec<f32> = (0..batch * in_dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let rhs: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let x = Tensor::from_vec(vec![batch, in_dim], lhs).expect("invariant: lhs valide");
    let w = Tensor::from_vec(vec![out_dim, in_dim], rhs).expect("invariant: rhs valide");

    let cpu = x
        .matmul_rhs_t(&w)
        .expect("invariant: matmul CPU compatible");
    let gpu = executor
        .matmul_rhs_t_dense_tiled(&x, &w)
        .expect("invariant: gemm Metal compatible");

    assert_eq!(gpu.shape(), cpu.shape());
    assert_close(gpu.data(), cpu.data());
    Ok(())
}

#[test]
fn affine_matmul_matches_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let packed = vec![
        pack_lanes(&[255, 0, 0, 0], 8),
        pack_lanes(&[0, 255, 0, 0], 8),
    ];
    let scales = Tensor::from_vec(vec![2, 2], vec![bf16_round(1.0 / 255.0); 4])
        .expect("invariant: scales valides");
    let biases = Tensor::from_vec(vec![2, 2], vec![0.0; 4]).expect("invariant: biases valides");
    let compact = AffineQuantizedTensor::new(&[2, 1], packed, scales, biases, 2, 8)
        .expect("invariant: poids compact valide");
    let input = Tensor::from_vec(vec![1, 4], vec![2.0, 3.0, 5.0, 7.0]).expect("invariant: input");

    let cpu = compact
        .matmul_rhs_t(&input)
        .expect("invariant: matmul CPU compatible");
    let gpu = executor.matmul_rhs_t_affine(&input, &compact)?;

    assert_eq!(gpu.shape(), cpu.shape());
    assert_close(gpu.data(), cpu.data());
    Ok(())
}

#[test]
fn moe_gather_fast_matches_cpu_for_short_k() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let experts = vec![
        test_expert(0.001, 0.0005, -0.0003)?,
        test_expert(0.0007, -0.0004, 0.0002)?,
    ];
    let input = Tensor::from_vec(
        vec![1, 64],
        (0..64)
            .map(|idx| (idx as f32 - 31.0) / 32.0)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: input valide");
    let weighted_top = [(0_usize, 0.625_f32), (1_usize, 0.375_f32)];

    let mut cpu = vec![0.0_f32; 8];
    for (expert_index, scale) in weighted_top {
        let row = experts[expert_index]
            .forward(&input)
            .expect("invariant: expert CPU valide");
        for (dst, value) in cpu.iter_mut().zip(row.as_row()?) {
            *dst += value * scale;
        }
    }
    let gpu = executor.moe_gated_topk(&input, &experts, &weighted_top)?;

    assert_eq!(gpu.shape(), [1, 8]);
    assert_close_eps(gpu.data(), &cpu, 1.0e-4);
    Ok(())
}

#[test]
fn affine_argmax_matches_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let weight = test_affine(16, 512, 0.0009)?;
    let linear = Linear::from_weight(LinearWeight::AffineQuantized(weight), None)?;
    let input = Tensor::from_vec(
        vec![1, 512],
        (0..512)
            .map(|idx| ((idx % 31) as f32 - 15.0) / 16.0)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: input argmax valide");

    let logits = linear.forward(&input)?;
    let cpu = logits
        .as_row()?
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(idx, _)| idx)
        .expect("invariant: logits non vides");
    let gpu = executor.argmax_linear_biasless(&input, &linear)?;

    assert_eq!(gpu, cpu);
    Ok(())
}

#[test]
fn sample_topk_topp_matches_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let out_dim = 64_usize;
    let in_dim = 32_usize;
    let weight = Tensor::from_vec(
        vec![out_dim, in_dim],
        (0..out_dim * in_dim)
            .map(|idx| ((idx % 23) as f32 - 11.0) * 0.013 + (idx / in_dim) as f32 * 0.001)
            .collect::<Vec<_>>(),
    )?;
    let linear = Linear::new(weight, None)?;
    let input = Tensor::from_vec(
        vec![1, in_dim],
        (0..in_dim)
            .map(|idx| ((idx % 17) as f32 - 8.0) * 0.07)
            .collect::<Vec<_>>(),
    )?;
    let logits = linear.forward(&input)?;
    let mut sampler = crate::DeterministicSampler::new(1234);
    let cpu = crate::sample_token_top_k_top_p(logits.as_row()?, 0.7, 0.95, 20, &mut sampler)?;
    let gpu =
        executor.sample_linear_biasless_topk_topp(&input, &linear, 0.7, 0.95, 20, 1234, None)?;

    assert_eq!(gpu, cpu);
    Ok(())
}

#[test]
fn sample_topk32_topp_multiblock_matches_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let out_dim = 769_usize;
    let in_dim = 32_usize;
    let weight = Tensor::from_vec(
        vec![out_dim, in_dim],
        (0..out_dim * in_dim)
            .map(|idx| {
                let row = idx / in_dim;
                let col = idx % in_dim;
                ((col % 29) as f32 - 14.0) * 0.011 + (row % 257) as f32 * 0.0007
            })
            .collect::<Vec<_>>(),
    )?;
    let linear = Linear::new(weight, None)?;
    let input = Tensor::from_vec(
        vec![1, in_dim],
        (0..in_dim)
            .map(|idx| ((idx % 19) as f32 - 9.0) * 0.053)
            .collect::<Vec<_>>(),
    )?;
    let logits = linear.forward(&input)?;
    let mut sampler = crate::DeterministicSampler::new(0x5eed);
    let cpu = crate::sample_token_top_k_top_p(logits.as_row()?, 0.7, 0.95, 32, &mut sampler)?;
    let gpu =
        executor.sample_linear_biasless_topk_topp(&input, &linear, 0.7, 0.95, 32, 0x5eed, None)?;

    assert_eq!(gpu, cpu);
    Ok(())
}

fn splitmix_unit_f32_for_test(mut state: u64) -> f32 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let mantissa = (z >> 40) as u32 & 0x00ff_ffff;
    mantissa as f32 / 16_777_216.0
}

fn cpu_gumbel_argmax_for_test(logits: &[f32], temperature: f32, seed: u64) -> usize {
    let temperature = temperature.max(0.0001);
    let mut best = 0_usize;
    let mut best_score = f32::NEG_INFINITY;
    for (index, logit) in logits.iter().copied().enumerate() {
        let mixed = seed ^ (index as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
        let u = splitmix_unit_f32_for_test(mixed).clamp(5.960_464_5e-8, 0.999_999_94);
        let gumbel = -(-u.ln()).ln();
        let score = logit / temperature + gumbel;
        if score > best_score || (score == best_score && index < best) {
            best = index;
            best_score = score;
        }
    }
    best
}

#[test]
fn sample_gumbel_matches_cpu_and_distribution() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let logits = vec![1.1_f32, 0.4, -0.2, -0.8];
    let temperature = 0.9_f32;
    let weight = Tensor::from_vec(vec![logits.len(), 1], logits.clone())?;
    let linear = Linear::new(weight, None)?;
    let input = Tensor::from_vec(vec![1, 1], vec![1.0])?;
    let mut counts = vec![0_usize; logits.len()];

    for seed in 0..1024_u64 {
        let gpu =
            executor.sample_linear_biasless_gumbel(&input, &linear, temperature, seed, None)?;
        let repeat =
            executor.sample_linear_biasless_gumbel(&input, &linear, temperature, seed, None)?;
        let cpu = cpu_gumbel_argmax_for_test(&logits, temperature, seed);
        assert_eq!(gpu, repeat, "seed {seed}");
        assert_eq!(gpu, cpu, "seed {seed}");
        counts[gpu] += 1;
    }

    let expected = crate::softmax(&logits, temperature);
    let total = counts.iter().sum::<usize>() as f64;
    let chi2 = counts
        .iter()
        .zip(expected)
        .map(|(observed, prob)| {
            let expected = total * f64::from(prob);
            let delta = *observed as f64 - expected;
            delta * delta / expected.max(1.0)
        })
        .sum::<f64>();
    eprintln!("gumbel_stats counts={counts:?} chi2={chi2:.3}");
    assert!(
        chi2 < 24.0,
        "Gumbel distribution out of tolerance: counts={counts:?} chi2={chi2:.3}"
    );
    Ok(())
}

#[test]
fn shared_gate_up_swiglu_fast_matches_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    // Shared-expert dims: in_dim % 512 == 0, out_dim a multiple of 8, 4-bit gs64.
    let in_dim = 512_usize;
    let out_dim = 16_usize;
    let gate_affine = test_affine(out_dim, in_dim, 0.006)?;
    let up_affine = test_affine(out_dim, in_dim, 0.008)?;
    let input = Tensor::from_vec(
        vec![1, in_dim],
        (0..in_dim)
            .map(|idx| (idx as f32 - in_dim as f32 / 2.0) / in_dim as f32)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: input valide");
    // CPU reference: silu(gate·x) * (up·x) through the exact dequantization.
    let gate_cpu = gate_affine.matmul_rhs_t(&input)?;
    let up_cpu = up_affine.matmul_rhs_t(&input)?;
    let reference: Vec<f32> = gate_cpu
        .data()
        .iter()
        .zip(up_cpu.data())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let gate = Linear::new_quantized(gate_affine, None)?;
    let up = Linear::new_quantized(up_affine, None)?;
    let gpu = executor.gate_up_swiglu_fast(&input, &gate, &up)?;

    assert_eq!(gpu.shape(), [1, out_dim]);
    assert_close_eps(gpu.data(), &reference, 1.0e-4);
    Ok(())
}

#[test]
fn shared_gate_up_swiglu_fast_u8_matches_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;
    let out_dim = 16_usize;
    let input = Tensor::from_vec(vec![1, in_dim], varied_row(in_dim, 41))?;

    for group_size in [64_usize, 128] {
        let gate_affine = test_affine_varied_u8_group(out_dim, in_dim, group_size)?;
        let up_affine = {
            let affine = test_affine_varied_u8_group(out_dim, in_dim, group_size)?;
            let scales = affine
                .scales_f32()
                .as_ref()
                .iter()
                .map(|s| s * 1.25)
                .collect();
            AffineQuantizedTensor::new(
                &[out_dim, in_dim / 4],
                affine.packed_data().to_vec(),
                Tensor::from_vec(vec![out_dim, in_dim / group_size], scales)?,
                Tensor::from_vec(
                    affine.biases_shape().to_vec(),
                    affine.biases_f32().into_owned(),
                )?,
                group_size,
                8,
            )?
        };
        let gate_cpu = gate_affine.matmul_rhs_t(&input)?;
        let up_cpu = up_affine.matmul_rhs_t(&input)?;
        let reference: Vec<f32> = gate_cpu
            .data()
            .iter()
            .zip(up_cpu.data())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();

        let gate = Linear::from_weight(LinearWeight::AffineQuantized(gate_affine), None)?;
        let up = Linear::from_weight(LinearWeight::AffineQuantized(up_affine), None)?;
        let gpu = executor.gate_up_swiglu_fast(&input, &gate, &up)?;
        assert_eq!(gpu.shape(), [1, out_dim]);
        assert_close_eps(gpu.data(), &reference, 1.0e-3);

        let gate_buffers =
            executor.resolve_linear_weight_buffers(gate.weight(), "shared_gate_u8_buffers")?;
        let up_buffers =
            executor.resolve_linear_weight_buffers(up.weight(), "shared_up_u8_buffers")?;
        let input_buffer = executor.upload_f32_buffer(input.data(), "shared_gate_u8_input")?;
        let output_buffer = executor.uncached_f32_buffer(out_dim, "shared_gate_u8_output")?;
        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let used_fast = executor.encode_gate_up_swiglu_fast_buffers(
            encoder,
            &input_buffer,
            &gate_buffers,
            &up_buffers,
            &output_buffer,
            in_dim,
        )?;
        assert!(used_fast, "u8 gs{group_size} gate/up fusion must apply");
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let buffered = read_f32_buffer(&output_buffer, out_dim)?;
        assert_close_eps(&buffered, &reference, 1.0e-3);

        let shared_gate_affine = test_affine_varied_u8_group(1, in_dim, group_size)?;
        let shared_gate_cpu = shared_gate_affine.matmul_rhs_t(&input)?;
        let shared_gate =
            Linear::from_weight(LinearWeight::AffineQuantized(shared_gate_affine), None)?;
        let shared_gate_buffers =
            executor.resolve_linear_weight_buffers(shared_gate.weight(), "shared_gate_scalar")?;
        let fused_output = executor.uncached_f32_buffer(out_dim, "shared_gate_scalar_hidden")?;
        let fused_scalar = executor.uncached_f32_buffer(1, "shared_gate_scalar_out")?;
        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let used_fast = executor.encode_gate_up_swiglu_shared_gate_fast_buffers(
            encoder,
            &input_buffer,
            &gate_buffers,
            &up_buffers,
            &shared_gate_buffers,
            &fused_output,
            &fused_scalar,
            in_dim,
        )?;
        assert!(
            used_fast,
            "u8 gs{group_size} gate/up+scalar fusion must apply"
        );
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let fused_hidden = read_f32_buffer(&fused_output, out_dim)?;
        let fused_gate = read_f32_buffer(&fused_scalar, 1)?;
        assert_close_eps(&fused_hidden, &reference, 1.0e-3);
        assert_close_eps(&fused_gate, shared_gate_cpu.data(), 1.0e-3);

        if group_size == 64 {
            let qmv_output = executor.uncached_f32_buffer(out_dim, "shared_gate_qmv_proj")?;
            let qmv_scalar = executor.uncached_f32_buffer(1, "shared_gate_qmv_scalar")?;
            let command_buffer = executor.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let used_fast = executor.encode_qmv_plus_shared_gate_fast_buffers(
                encoder,
                &input_buffer,
                &gate_buffers,
                &shared_gate_buffers,
                &qmv_output,
                &qmv_scalar,
                in_dim,
            )?;
            assert!(used_fast, "u8 gs64 qmv+shared gate fusion must apply");
            encoder.end_encoding();
            commit_and_wait(command_buffer)?;
            let qmv_projected = read_f32_buffer(&qmv_output, out_dim)?;
            let qmv_gate = read_f32_buffer(&qmv_scalar, 1)?;
            assert_close_eps(&qmv_projected, gate_cpu.data(), 1.0e-3);
            assert_close_eps(&qmv_gate, shared_gate_cpu.data(), 1.0e-3);
        }
    }

    Ok(())
}

#[test]
#[ignore = "f32 CPU oracle too strict for stacked u8 gather; redo with a GPU qmv reference"]
fn moe_gather_u8_fast_paths_match_cpu() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let hidden = 512_usize;
    let inter = 512_usize;
    let topk = 2_usize;
    let indices = [0_u32, 2_u32];
    let input = Tensor::from_vec(vec![1, hidden], varied_row(hidden, 51))?;

    for group_size in [64_usize, 128] {
        let experts = vec![
            test_expert_u8_group(hidden, inter, group_size)?,
            test_expert_u8_group(hidden, inter, group_size)?,
            test_expert_u8_group(hidden, inter, group_size)?,
        ];
        let stacked = executor.stacked_moe_buffers(&experts)?;
        let input_buffer = executor.upload_f32_buffer(input.data(), "moe_gather_u8_input")?;
        let indices_buffer = executor.upload_u32_buffer(&indices, "moe_gather_u8_indices")?;
        let hidden_buffer = executor.uncached_f32_buffer(topk * inter, "moe_gather_u8_hidden")?;
        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let mut owned = Vec::new();
        let used_gate_up = executor.encode_gather_gate_up_swiglu(
            encoder,
            &mut owned,
            &input_buffer,
            1,
            &stacked.gate,
            &stacked.up,
            &indices_buffer,
            topk,
            &hidden_buffer,
        )?;
        assert!(
            used_gate_up,
            "gather gate/up u8 gs{group_size} must use the fast path"
        );
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let hidden_gpu = read_f32_buffer(&hidden_buffer, topk * inter)?;

        let mut hidden_ref = Vec::with_capacity(topk * inter);
        for &expert_idx in &indices {
            let expert = &experts[expert_idx as usize];
            let (gate, up, _) = expert.projections();
            let gate_cpu = gate.forward(&input)?;
            let up_cpu = up.forward(&input)?;
            hidden_ref.extend(
                gate_cpu
                    .data()
                    .iter()
                    .zip(up_cpu.data())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u),
            );
        }
        assert_close_eps(&hidden_gpu, &hidden_ref, 1.0e-4);

        let mut down_lhs = Vec::with_capacity(topk * inter);
        down_lhs.extend_from_slice(&varied_row(inter, 59));
        down_lhs.extend_from_slice(&varied_row(inter, 61));
        let down_lhs_buffer = executor.upload_f32_buffer(&down_lhs, "moe_gather_u8_down_lhs")?;
        let down_output_buffer =
            executor.uncached_f32_buffer(topk * hidden, "moe_gather_u8_down_out")?;
        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let mut owned = Vec::new();
        executor.encode_gather_matmul(
            encoder,
            &mut owned,
            &down_lhs_buffer,
            topk,
            &stacked.down,
            &indices_buffer,
            topk,
            &down_output_buffer,
        )?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let down_gpu = read_f32_buffer(&down_output_buffer, topk * hidden)?;

        let mut down_ref = Vec::with_capacity(topk * hidden);
        for (slot, &expert_idx) in indices.iter().enumerate() {
            let expert = &experts[expert_idx as usize];
            let (_, _, down) = expert.projections();
            let row = Tensor::from_vec(
                vec![1, inter],
                down_lhs[slot * inter..(slot + 1) * inter].to_vec(),
            )?;
            down_ref.extend_from_slice(down.forward(&row)?.data());
        }
        assert_close_eps(&down_gpu, &down_ref, 1.0e-4);
    }

    Ok(())
}

#[test]
fn moe_gather_u4_geglu_fused_matches_split_at_gemma4_shape() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let hidden = 2816_usize;
    let inter = 704_usize;
    let experts = 4_usize;
    let topk = 2_usize;
    let indices = [1_u32, 3_u32];
    let input = varied_row(hidden, 73);
    let gate = test_stacked_affine_varied_u4_group(&executor, experts, inter, hidden, 5)?;
    let up = test_stacked_affine_varied_u4_group(&executor, experts, inter, hidden, 17)?;
    let input_buffer = executor.upload_f32_buffer(&input, "gemma4_geglu_input")?;
    let indices_buffer = executor.upload_u32_buffer(&indices, "gemma4_geglu_indices")?;
    let gate_buffer = executor.uncached_f32_buffer(topk * inter, "gemma4_geglu_gate")?;
    let up_buffer = executor.uncached_f32_buffer(topk * inter, "gemma4_geglu_up")?;
    let split_buffer = executor.uncached_f32_buffer(topk * inter, "gemma4_geglu_split")?;
    let fused_buffer = executor.uncached_f32_buffer(topk * inter, "gemma4_geglu_fused")?;

    let split_command = executor.queue.new_command_buffer();
    let split_encoder = split_command.new_compute_command_encoder();
    let mut split_owned = Vec::new();
    executor.encode_gather_matmul(
        split_encoder,
        &mut split_owned,
        &input_buffer,
        1,
        &gate,
        &indices_buffer,
        topk,
        &gate_buffer,
    )?;
    executor.encode_gather_matmul(
        split_encoder,
        &mut split_owned,
        &input_buffer,
        1,
        &up,
        &indices_buffer,
        topk,
        &up_buffer,
    )?;
    executor.encode_geglu_tanh(
        split_encoder,
        &mut split_owned,
        &gate_buffer,
        &up_buffer,
        &split_buffer,
        topk * inter,
    )?;
    split_encoder.end_encoding();
    commit_and_wait(split_command)?;

    let fused_command = executor.queue.new_command_buffer();
    let fused_encoder = fused_command.new_compute_command_encoder();
    let mut fused_owned = Vec::new();
    let engaged = executor.encode_gather_gate_up_geglu(
        fused_encoder,
        &mut fused_owned,
        &input_buffer,
        1,
        &gate,
        &up,
        &indices_buffer,
        topk,
        &fused_buffer,
    )?;
    assert!(engaged, "the fused u4 GeGLU must accept K=2816");
    fused_encoder.end_encoding();
    commit_and_wait(fused_command)?;

    let split = read_f32_buffer(&split_buffer, topk * inter)?;
    let fused = read_f32_buffer(&fused_buffer, topk * inter)?;
    assert_close_eps(&fused, &split, 1.0e-6);
    Ok(())
}

#[test]
fn moe_shared_epilogue_fused_matches_two_step() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let topk = 3_usize;
    let out_dim = 64_usize;
    let down: Vec<f32> = (0..topk * out_dim)
        .map(|idx| ((idx % 37) as f32 - 18.0) / 41.0)
        .collect();
    let scores = vec![0.57_f32, 0.31, 0.12];
    let residual: Vec<f32> = (0..out_dim)
        .map(|idx| ((idx % 29) as f32 - 14.0) / 37.0)
        .collect();
    let shared: Vec<f32> = (0..out_dim)
        .map(|idx| ((idx % 31) as f32 - 15.0) / 43.0)
        .collect();
    let shared_gate = vec![0.42_f32];

    let down_buffer = executor.upload_f32_buffer(&down, "epilogue_down")?;
    let scores_buffer = executor.upload_f32_buffer(&scores, "epilogue_scores")?;
    let residual_buffer = executor.upload_f32_buffer(&residual, "epilogue_residual")?;
    let shared_buffer = executor.upload_f32_buffer(&shared, "epilogue_shared")?;
    let shared_gate_buffer = executor.upload_f32_buffer(&shared_gate, "epilogue_shared_gate")?;
    let two_step_buffer = executor.uncached_f32_buffer(out_dim, "epilogue_two_step")?;
    let fused_buffer = executor.uncached_f32_buffer(out_dim, "epilogue_fused")?;

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let mut owned = Vec::new();
    executor.encode_weighted_sum_add_topk(
        encoder,
        &mut owned,
        &down_buffer,
        &scores_buffer,
        &residual_buffer,
        &two_step_buffer,
        topk,
        out_dim,
    )?;
    executor.encode_add_sigmoid_scaled(
        encoder,
        &shared_buffer,
        &shared_gate_buffer,
        &two_step_buffer,
        out_dim,
    )?;
    executor.encode_weighted_sum_add_shared_topk(
        encoder,
        &down_buffer,
        &scores_buffer,
        &residual_buffer,
        &shared_buffer,
        &shared_gate_buffer,
        &fused_buffer,
        topk,
        out_dim,
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let two_step = read_f32_buffer(&two_step_buffer, out_dim)?;
    let fused = read_f32_buffer(&fused_buffer, out_dim)?;
    assert_bits_equal(&fused, &two_step, "moe shared epilogue fused");
    Ok(())
}

#[test]
fn moe_down_weighted_shared_fused_matches_two_step() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let hidden = 64_usize;
    let inter = 512_usize;
    let expert_count = 4_usize;
    let topk = 3_usize;
    let experts = (0..expert_count)
        .map(|_| test_expert_u8_group(hidden, inter, 64))
        .collect::<Result<Vec<_>>>()?;
    let stacked = executor.stacked_moe_buffers(&experts)?;
    let mut down_lhs = Vec::with_capacity(topk * inter);
    for salt in [13_usize, 17, 23] {
        down_lhs.extend_from_slice(&varied_row(inter, salt));
    }
    let indices = [3_u32, 1, 2];
    let scores = [0.48_f32, 0.33, 0.19];
    let residual: Vec<f32> = (0..hidden)
        .map(|idx| ((idx % 29) as f32 - 14.0) / 37.0)
        .collect();
    let shared: Vec<f32> = (0..hidden)
        .map(|idx| ((idx % 31) as f32 - 15.0) / 43.0)
        .collect();
    let shared_gate = [0.42_f32];

    let lhs_buffer = executor.upload_f32_buffer(&down_lhs, "down_weighted_lhs")?;
    let indices_buffer = executor.upload_u32_buffer(&indices, "down_weighted_indices")?;
    let scores_buffer = executor.upload_f32_buffer(&scores, "down_weighted_scores")?;
    let residual_buffer = executor.upload_f32_buffer(&residual, "down_weighted_residual")?;
    let shared_buffer = executor.upload_f32_buffer(&shared, "down_weighted_shared")?;
    let shared_gate_buffer =
        executor.upload_f32_buffer(&shared_gate, "down_weighted_shared_gate")?;
    let down_buffer = executor.uncached_f32_buffer(topk * hidden, "down_weighted_down")?;
    let two_step_buffer = executor.uncached_f32_buffer(hidden, "down_weighted_two_step")?;
    let fused_buffer = executor.uncached_f32_buffer(hidden, "down_weighted_fused")?;
    let dims = [
        topk as u32,
        hidden as u32,
        inter as u32,
        stacked.down.packed_cols as u32,
    ];
    let groups = stacked.down.groups as u32;

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let mut owned = Vec::new();
    executor.encode_gather_matmul(
        encoder,
        &mut owned,
        &lhs_buffer,
        topk,
        &stacked.down,
        &indices_buffer,
        topk,
        &down_buffer,
    )?;
    executor.encode_weighted_sum_add_shared_topk(
        encoder,
        &down_buffer,
        &scores_buffer,
        &residual_buffer,
        &shared_buffer,
        &shared_gate_buffer,
        &two_step_buffer,
        topk,
        hidden,
    )?;
    encoder
        .set_compute_pipeline_state(&executor.affine_gather_down_weighted_shared_fast_u8_gs64_f32);
    encoder.set_buffer(0, Some(&lhs_buffer), 0);
    encoder.set_buffer(1, Some(&stacked.down.packed), 0);
    encoder.set_buffer(2, Some(&stacked.down.scales), stacked.down.scales_offset);
    encoder.set_buffer(3, Some(&stacked.down.biases), stacked.down.biases_offset);
    encoder.set_buffer(4, Some(&indices_buffer), 0);
    encoder.set_buffer(5, Some(&scores_buffer), 0);
    encoder.set_buffer(6, Some(&residual_buffer), 0);
    encoder.set_buffer(7, Some(&shared_buffer), 0);
    encoder.set_buffer(8, Some(&shared_gate_buffer), 0);
    encoder.set_buffer(9, Some(&fused_buffer), 0);
    encoder.set_bytes(10, 16, dims.as_ptr().cast());
    encoder.set_bytes(11, 4, (&groups as *const u32).cast());
    encoder.dispatch_thread_groups(
        MTLSize::new((hidden as u64).div_ceil(8), 1, 1),
        MTLSize::new(64, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let two_step = read_f32_buffer(&two_step_buffer, hidden)?;
    let fused = read_f32_buffer(&fused_buffer, hidden)?;
    assert_bits_equal(&fused, &two_step, "moe down weighted shared fused");
    Ok(())
}

#[test]
fn dense_resident_tail_affine_matches_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };

    // Dimensions that are multiples of 64 but not of 512, to force
    // `affine_matmul_rhs_t_u32_f32` through `encode_matmul_weight`, not the 4bit-only
    // fast path.
    let hidden = 448_usize;
    let inter = 192_usize;
    let eps = 1.0e-6_f32;
    let residual = Tensor::from_vec(
        vec![1, hidden],
        (0..hidden)
            .map(|idx| ((idx % 53) as f32 - 26.0) / 32.0)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: valid dense residual");
    let attn = Tensor::from_vec(
        vec![1, hidden],
        (0..hidden)
            .map(|idx| ((idx % 37) as f32 - 18.0) / 48.0)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: sortie attention dense valide");
    let post_norm = Tensor::from_vec(
        vec![hidden],
        (0..hidden)
            .map(|idx| 0.85 + (idx % 11) as f32 * 0.01)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: poids post_norm valide");
    let mlp = GatedMlp::new(
        Linear::from_weight(
            LinearWeight::AffineQuantized(test_affine(inter, hidden, 0.004)?),
            None,
        )?,
        Linear::from_weight(
            LinearWeight::AffineQuantized(test_affine(inter, hidden, 0.006)?),
            None,
        )?,
        Linear::from_weight(
            LinearWeight::AffineQuantized(test_affine(hidden, inter, -0.003)?),
            None,
        )?,
    );

    let summed_cpu = residual.add(&attn)?;
    let post_normed_cpu = crate::rms_norm(&summed_cpu, &post_norm, eps)?;
    let dense_cpu = mlp.forward(&post_normed_cpu)?;
    let reference = summed_cpu.add(&dense_cpu)?;

    let residual_buf = executor.upload_f32_buffer(residual.data(), "dense_tail_residual")?;
    let attn_buf = executor.upload_f32_buffer(attn.data(), "dense_tail_attn")?;
    let post_norm_buf =
        executor.cached_buffer_from_f32(post_norm.data(), "dense_tail_post_norm")?;
    let summed_buf = executor.private_f32_buffer(hidden, "dense_tail_summed")?;
    let post_normed_buf = executor.private_f32_buffer(hidden, "dense_tail_post_normed")?;
    let gate_buf = executor.private_f32_buffer(inter, "dense_tail_gate")?;
    let up_buf = executor.private_f32_buffer(inter, "dense_tail_up")?;
    let swiglu_buf = executor.private_f32_buffer(inter, "dense_tail_swiglu")?;
    let down_buf = executor.private_f32_buffer(hidden, "dense_tail_down")?;
    let (gate_proj, up_proj, down_proj) = mlp.projections();
    let mut owned = Vec::new();

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    executor.encode_add_rms_norm_rows(
        encoder,
        &residual_buf,
        &attn_buf,
        &post_norm_buf,
        &summed_buf,
        &post_normed_buf,
        1,
        hidden,
        eps,
    )?;
    let gate_dim = executor.encode_matmul_weight(
        encoder,
        &mut owned,
        &post_normed_buf,
        1,
        hidden,
        gate_proj.weight(),
        &gate_buf,
    )?;
    let up_dim = executor.encode_matmul_weight(
        encoder,
        &mut owned,
        &post_normed_buf,
        1,
        hidden,
        up_proj.weight(),
        &up_buf,
    )?;
    assert_eq!(gate_dim, inter);
    assert_eq!(up_dim, inter);
    executor.encode_swiglu(encoder, &mut owned, &gate_buf, &up_buf, &swiglu_buf, inter)?;
    let down_dim = executor.encode_matmul_weight(
        encoder,
        &mut owned,
        &swiglu_buf,
        1,
        inter,
        down_proj.weight(),
        &down_buf,
    )?;
    assert_eq!(down_dim, hidden);
    executor.encode_accumulate_scaled(encoder, &mut owned, &down_buf, &summed_buf, 1.0, hidden)?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let gpu = read_f32_buffer(&summed_buf, hidden)?;
    assert_close_eps(&gpu, reference.data(), 1.0e-4);
    Ok(())
}

#[test]
fn dense_resident_tail_fast_gate_up_matches_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };

    let hidden = 512_usize;
    let inter = 512_usize;
    let eps = 1.0e-6_f32;
    let residual = Tensor::from_vec(
        vec![1, hidden],
        (0..hidden)
            .map(|idx| ((idx % 59) as f32 - 29.0) / 40.0)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: valid dense fast residual");
    let attn = Tensor::from_vec(
        vec![1, hidden],
        (0..hidden)
            .map(|idx| ((idx % 41) as f32 - 20.0) / 56.0)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: sortie attention dense fast valide");
    let post_norm = Tensor::from_vec(
        vec![hidden],
        (0..hidden)
            .map(|idx| 0.9 + (idx % 13) as f32 * 0.0075)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: poids post_norm dense fast valide");
    let mlp = GatedMlp::new(
        Linear::from_weight(
            LinearWeight::AffineQuantized(test_affine(inter, hidden, 0.0035)?),
            None,
        )?,
        Linear::from_weight(
            LinearWeight::AffineQuantized(test_affine(inter, hidden, 0.0055)?),
            None,
        )?,
        Linear::from_weight(
            LinearWeight::AffineQuantized(test_affine(hidden, inter, -0.0025)?),
            None,
        )?,
    );

    let summed_cpu = residual.add(&attn)?;
    let post_normed_cpu = crate::rms_norm(&summed_cpu, &post_norm, eps)?;
    let dense_cpu = mlp.forward(&post_normed_cpu)?;
    let reference = summed_cpu.add(&dense_cpu)?;

    let residual_buf = executor.upload_f32_buffer(residual.data(), "dense_tail_fast_residual")?;
    let attn_buf = executor.upload_f32_buffer(attn.data(), "dense_tail_fast_attn")?;
    let post_norm_buf =
        executor.cached_buffer_from_f32(post_norm.data(), "dense_tail_fast_post_norm")?;
    let summed_buf = executor.private_f32_buffer(hidden, "dense_tail_fast_summed")?;
    let post_normed_buf = executor.private_f32_buffer(hidden, "dense_tail_fast_post_normed")?;
    let swiglu_buf = executor.private_f32_buffer(inter, "dense_tail_fast_swiglu")?;
    let down_buf = executor.private_f32_buffer(hidden, "dense_tail_fast_down")?;
    let (gate_proj, up_proj, down_proj) = mlp.projections();
    let mut owned = Vec::new();

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    executor.encode_add_rms_norm_rows(
        encoder,
        &residual_buf,
        &attn_buf,
        &post_norm_buf,
        &summed_buf,
        &post_normed_buf,
        1,
        hidden,
        eps,
    )?;
    let used_fast = executor.encode_gate_up_swiglu_fast(
        encoder,
        &post_normed_buf,
        gate_proj,
        up_proj,
        &swiglu_buf,
        hidden,
    )?;
    assert!(used_fast, "dense fast gate/up must be eligible");
    let down_dim = executor.encode_matmul_weight(
        encoder,
        &mut owned,
        &swiglu_buf,
        1,
        inter,
        down_proj.weight(),
        &down_buf,
    )?;
    assert_eq!(down_dim, hidden);
    executor.encode_accumulate_scaled(encoder, &mut owned, &down_buf, &summed_buf, 1.0, hidden)?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let gpu = read_f32_buffer(&summed_buf, hidden)?;
    assert_close_eps(&gpu, reference.data(), 1.0e-4);
    Ok(())
}

#[test]
fn resident_dense_large_qmv_matches_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };

    let in_dim = 512_usize;
    let out_dim = 5120_usize;
    let input = Tensor::from_vec(
        vec![1, in_dim],
        (0..in_dim)
            .map(|idx| ((idx % 43) as f32 - 21.0) / 64.0)
            .collect::<Vec<_>>(),
    )
    .expect("invariant: valid resident dense qmv input");
    let linear = Linear::from_weight(
        LinearWeight::AffineQuantized(test_affine(out_dim, in_dim, 0.0025)?),
        None,
    )?;
    let reference = linear.forward(&input)?;

    let input_buf = executor.upload_f32_buffer(input.data(), "resident_dense_large_qmv_in")?;
    let output_buf = executor.private_f32_buffer(out_dim, "resident_dense_large_qmv_out")?;
    let weight =
        executor.resolve_linear_weight_buffers(linear.weight(), "resident_dense_large_qmv")?;
    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let actual_out = executor.encode_matmul_weight_buffers(
        encoder,
        &input_buf,
        1,
        in_dim,
        &weight,
        &output_buf,
        false,
    )?;
    assert_eq!(actual_out, out_dim);
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let gpu = read_f32_buffer(&output_buf, out_dim)?;
    assert_close_eps(&gpu, reference.data(), 1.0e-4);
    Ok(())
}

#[test]
fn qmm2_aligned_matches_cpu_both_rows() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    // Eligible shape: 4-bit gs64, in_dim%512==0, out_dim%8==0.
    let in_dim = 512_usize;
    let out_dim = 64_usize;
    // test_affine is deterministic → same weights on the CPU (Linear) and GPU (buffers) sides.
    let cpu = Linear::from_weight(
        LinearWeight::AffineQuantized(test_affine(out_dim, in_dim, 0.0025)?),
        None,
    )?;
    let gpu_w = test_affine(out_dim, in_dim, 0.0025)?;

    let row = |off: usize| -> Vec<f32> {
        (0..in_dim)
            .map(|i| (((i + off) % 43) as f32 - 21.0) / 64.0)
            .collect()
    };
    let x0 = row(0);
    let x1 = row(7);
    let ref0 = cpu.forward(&Tensor::from_vec(vec![1, in_dim], x0.clone())?)?;
    let ref1 = cpu.forward(&Tensor::from_vec(vec![1, in_dim], x1.clone())?)?;

    // lhs = [2, in_dim] contigu, out = [2, out_dim].
    let mut lhs2 = x0;
    lhs2.extend_from_slice(&x1);
    let lhs_buf = executor.upload_f32_buffer(&lhs2, "qmm2_lhs")?;
    let packed = executor.cached_buffer_from_u32(gpu_w.packed_data(), "qmm2_packed")?;
    let scales =
        executor.cached_buffer_from_f32_as_bf16(gpu_w.scales_f32().as_ref(), "qmm2_scales")?;
    let biases =
        executor.cached_buffer_from_f32_as_bf16(gpu_w.biases_f32().as_ref(), "qmm2_biases")?;
    let out_buf = executor.uncached_f32_buffer(2 * out_dim, "qmm2_out")?;
    let packed_cols = in_dim / 8;
    let groups = in_dim / 64;
    let dims: [u32; 4] = [
        out_dim as u32,
        in_dim as u32,
        packed_cols as u32,
        groups as u32,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&executor.affine_qmm2_fast_aligned_u4_gs64_f32);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&packed), 0);
    encoder.set_buffer(2, Some(&scales), 0);
    encoder.set_buffer(3, Some(&biases), 0);
    encoder.set_buffer(4, Some(&out_buf), 0);
    encoder.set_bytes(5, 16, dims.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(1, (out_dim as u64).div_ceil(8), 1),
        MTLSize::new(64, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let out = read_f32_buffer(&out_buf, 2 * out_dim)?;
    assert_close_eps(&out[0..out_dim], ref0.data(), 1.0e-4);
    assert_close_eps(&out[out_dim..2 * out_dim], ref1.data(), 1.0e-4);
    Ok(())
}

#[test]
fn qmm2_route_matches_cpu_both_rows() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;
    let out_dim = 64_usize;
    let affine = test_affine(out_dim, in_dim, 0.0025)?;
    let cpu = Linear::from_weight(LinearWeight::AffineQuantized(affine.clone()), None)?;
    let weight = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(affine),
        "qmm2_route_weight",
    )?;

    let row = |off: usize| -> Vec<f32> {
        (0..in_dim)
            .map(|i| (((i + off) % 47) as f32 - 23.0) / 64.0)
            .collect()
    };
    let x0 = row(0);
    let x1 = row(11);
    let ref0 = cpu.forward(&Tensor::from_vec(vec![1, in_dim], x0.clone())?)?;
    let ref1 = cpu.forward(&Tensor::from_vec(vec![1, in_dim], x1.clone())?)?;
    let mut lhs = x0;
    lhs.extend_from_slice(&x1);

    let lhs_buf = executor.upload_f32_buffer(&lhs, "qmm2_route_lhs")?;
    let out_buf = executor.uncached_f32_buffer(2 * out_dim, "qmm2_route_out")?;
    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let actual_out = executor
        .encode_matmul_weight_buffers(encoder, &lhs_buf, 2, in_dim, &weight, &out_buf, false)?;
    assert_eq!(actual_out, out_dim);
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let out = read_f32_buffer(&out_buf, 2 * out_dim)?;
    assert_close_eps(&out[0..out_dim], ref0.data(), 1.0e-4);
    assert_close_eps(&out[out_dim..2 * out_dim], ref1.data(), 1.0e-4);
    Ok(())
}

#[test]
#[ignore = "requires a Metal device; synthetic weights, no model"]
fn kernel_profiles_per_model_metal_parity() -> Result<()> {
    let a =
        crate::KernelProfile::without_overrides(std::path::Path::new("models/Qwen3.6-35B-A3B-oQ8"));
    let b = crate::KernelProfile::without_overrides(std::path::Path::new(
        "models/Qwen3.6-35B-A3B-4bit",
    ));
    assert_ne!(a, b);
    // Both executors stay alive to exercise the real alternation of
    // dispatches and of the SSM format, without reloading weights or changing the env.
    for profiles in [[a, b], [b, a]] {
        let executors = [
            MetalExecutor::new_with_kernel_profile(profiles[0])?,
            MetalExecutor::new_with_kernel_profile(profiles[1])?,
        ];
        for index in [0, 1, 0] {
            let executor = &executors[index];
            assert_eq!(executor.kernel_profile, profiles[index]);
            let spec = LinearAttentionStepSpec {
                num_key_heads: 1,
                num_value_heads: 1,
                key_head_dim: 128,
                value_head_dim: 128,
                conv_kernel_dim: 4,
                rms_eps: 1.0e-6,
                l2_qk_sigmoid_gate: false,
            };
            let mut state = None;
            let conv_dim = 384;
            let conv_seed = vec![0.0; 3 * conv_dim];
            let ssm_seed = vec![0.5; 128 * 128];
            executor.ensure_linear_attention_metal_state(
                &mut state,
                &conv_seed,
                &ssm_seed,
                conv_dim,
                conv_seed.len(),
                ssm_seed.len(),
                spec,
            )?;
            let state = state.expect("invariant: SSM state created");
            assert_eq!(
                state.ssm_bf16,
                profiles[index].linear_ssm_bf16 && linear_delta_dk128_enabled()
            );
            let bytes_per_value = if state.ssm_bf16 { 2 } else { 4 };
            assert_eq!(
                state.ssm.length() as usize,
                ssm_seed.len() * bytes_per_value
            );
            for group_size in [64, 128] {
                let weight = test_affine_varied_u8_group(64, 512, group_size)?;
                let input = Tensor::from_vec(vec![1, 512], varied_row(512, 41))?;
                let reference =
                    fast_qmv_u8_reference(executor, &weight, input.data(), 1, "profile_parity")?;
                assert!(matches!(
                    executor.select_owned_affine_matmul_kernel(1, 512, &weight, false),
                    AffineMatmulKernel::FastQmvU8
                ));
                let lhs = executor.upload_f32_buffer(input.data(), "profile_lhs")?;
                let output = executor.uncached_f32_buffer(64, "profile_output")?;
                let command_buffer = executor.queue.new_command_buffer();
                let encoder = command_buffer.new_compute_command_encoder();
                let mut owned = Vec::new();
                executor.encode_matmul_weight(
                    encoder,
                    &mut owned,
                    &lhs,
                    1,
                    512,
                    &LinearWeight::AffineQuantized(weight),
                    &output,
                )?;
                encoder.end_encoding();
                commit_and_wait(command_buffer)?;
                let actual = read_f32_buffer(&output, 64)?;
                assert_bits_equal(&actual, &reference, "model profile against qmv tg64");
            }
        }
    }
    Ok(())
}

#[test]
fn affine_u8_standalone_matches_fast_qmv_routes() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;
    let out_dim = 64_usize;
    let weights = [
        test_affine_varied_u8_group(out_dim, in_dim, 64)?,
        test_affine_varied_u8_group(out_dim, in_dim, 128)?,
    ];

    for weight in weights {
        for (batch, salts) in [(1_usize, [3_usize, 0_usize]), (2, [5, 17])] {
            let mut lhs = Vec::with_capacity(batch * in_dim);
            for salt in salts.into_iter().take(batch) {
                lhs.extend_from_slice(&varied_row(in_dim, salt));
            }
            let input = Tensor::from_vec(vec![batch, in_dim], lhs.clone())?;
            let actual = executor.matmul_rhs_t_affine(&input, &weight)?;
            let reference =
                fast_qmv_u8_reference(&executor, &weight, &lhs, batch, "standalone_u8")?;

            assert_eq!(actual.shape(), [batch, out_dim]);
            assert_bits_equal(
                actual.data(),
                &reference,
                &format!("standalone u8 gs{} batch={batch}", weight.group_size()),
            );
        }
    }

    Ok(())
}

#[test]
fn affine_qmv_u8_tg128_matches_tg64_route() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;

    for group_size in [64_usize, 128_usize] {
        for out_dim in [24_usize, 64_usize] {
            let weight = test_affine_varied_u8_group(out_dim, in_dim, group_size)?;
            for (batch, salts) in [(1_usize, [41_usize, 0_usize]), (2, [43, 47])] {
                let mut lhs = Vec::with_capacity(batch * in_dim);
                for salt in salts.into_iter().take(batch) {
                    lhs.extend_from_slice(&varied_row(in_dim, salt));
                }
                let reference =
                    fast_qmv_u8_reference(&executor, &weight, &lhs, batch, "tg128_ref")?;
                let tg128 = fast_qmv_u8_tg128(&executor, &weight, &lhs, batch, "tg128")?;

                assert_bits_equal(
                    &tg128,
                    &reference,
                    &format!("tg128 u8 gs{group_size} out_dim={out_dim} batch={batch}"),
                );
            }
        }
    }

    Ok(())
}

#[test]
fn affine_qmv_u8_tg256_matches_tg64_route() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;

    for group_size in [64_usize, 128_usize] {
        for out_dim in [24_usize, 64_usize] {
            let weight = test_affine_varied_u8_group(out_dim, in_dim, group_size)?;
            for (batch, salts) in [(1_usize, [73_usize, 0_usize]), (2, [79, 83])] {
                let mut lhs = Vec::with_capacity(batch * in_dim);
                for salt in salts.into_iter().take(batch) {
                    lhs.extend_from_slice(&varied_row(in_dim, salt));
                }
                let reference =
                    fast_qmv_u8_reference(&executor, &weight, &lhs, batch, "tg256_ref")?;
                let tg256 = fast_qmv_u8_tg256(&executor, &weight, &lhs, batch, "tg256")?;

                assert_bits_equal(
                    &tg256,
                    &reference,
                    &format!("tg256 u8 gs{group_size} out_dim={out_dim} batch={batch}"),
                );
            }
        }
    }

    Ok(())
}

#[test]
fn affine_qmv_u8_dot4_stays_close_to_tg64_route() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;

    for group_size in [64_usize, 128_usize] {
        for out_dim in [24_usize, 64_usize] {
            let weight = test_affine_varied_u8_group(out_dim, in_dim, group_size)?;
            for (batch, salts) in [(1_usize, [61_usize, 0_usize]), (2, [67, 71])] {
                let mut lhs = Vec::with_capacity(batch * in_dim);
                for salt in salts.into_iter().take(batch) {
                    lhs.extend_from_slice(&varied_row(in_dim, salt));
                }
                let reference = fast_qmv_u8_reference(&executor, &weight, &lhs, batch, "dot4_ref")?;
                let dot4 = fast_qmv_u8_dot4(&executor, &weight, &lhs, batch, "dot4")?;

                assert_close_eps(&dot4, &reference, 1.0e-4);
            }
        }
    }

    Ok(())
}

#[test]
fn gather_qmv_u8_tg128_matches_tg64_route() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;
    let out_dim = 24_usize;
    let topk = 3_usize;
    let indices = [0_u32, 2_u32, 1_u32];

    for group_size in [64_usize, 128_usize] {
        let weight =
            test_stacked_affine_varied_u8_group(&executor, 3, out_dim, in_dim, group_size)?;
        for lhs_rows in [1_usize, topk] {
            let mut lhs = Vec::with_capacity(lhs_rows * in_dim);
            for row in 0..lhs_rows {
                lhs.extend_from_slice(&varied_row(in_dim, 53 + row * 7));
            }
            let reference = gather_qmv_u8_values(
                &executor,
                &weight,
                &lhs,
                lhs_rows,
                &indices,
                GatherQmvU8Route::Tg64,
                "gather_tg64",
            )?;
            let tg128 = gather_qmv_u8_values(
                &executor,
                &weight,
                &lhs,
                lhs_rows,
                &indices,
                GatherQmvU8Route::Tg128,
                "gather_tg128",
            )?;

            assert_bits_equal(
                &tg128,
                &reference,
                &format!("gather tg128 u8 gs{group_size} lhs_rows={lhs_rows}"),
            );
        }
    }

    Ok(())
}

#[test]
fn gather_qmv_u8_tg256_matches_tg64_route() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;
    let out_dim = 24_usize;
    let topk = 3_usize;
    let indices = [0_u32, 2_u32, 1_u32];

    for group_size in [64_usize, 128_usize] {
        let weight =
            test_stacked_affine_varied_u8_group(&executor, 3, out_dim, in_dim, group_size)?;
        for lhs_rows in [1_usize, topk] {
            let mut lhs = Vec::with_capacity(lhs_rows * in_dim);
            for row in 0..lhs_rows {
                lhs.extend_from_slice(&varied_row(in_dim, 89 + row * 7));
            }
            let reference = gather_qmv_u8_values(
                &executor,
                &weight,
                &lhs,
                lhs_rows,
                &indices,
                GatherQmvU8Route::Tg64,
                "gather_tg64_ref",
            )?;
            let tg256 = gather_qmv_u8_values(
                &executor,
                &weight,
                &lhs,
                lhs_rows,
                &indices,
                GatherQmvU8Route::Tg256,
                "gather_tg256",
            )?;

            assert_bits_equal(
                &tg256,
                &reference,
                &format!("gather tg256 u8 gs{group_size} lhs_rows={lhs_rows}"),
            );
        }
    }

    Ok(())
}

#[allow(dead_code, reason = "harness kept in reserve for u8 routing")]
fn encode_matmul_weight_u8_matches_fast_qmv_route() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;
    let out_dim = 64_usize;
    let weights = [
        test_affine_varied_u8_group(out_dim, in_dim, 64)?,
        test_affine_varied_u8_group(out_dim, in_dim, 128)?,
    ];

    for weight in weights {
        let linear = LinearWeight::AffineQuantized(weight.clone());
        for (batch, salts) in [(1_usize, [11_usize, 0_usize]), (2, [13, 23])] {
            let mut lhs = Vec::with_capacity(batch * in_dim);
            for salt in salts.into_iter().take(batch) {
                lhs.extend_from_slice(&varied_row(in_dim, salt));
            }
            let lhs_buf = executor.upload_f32_buffer(&lhs, "encode_u8_lhs")?;
            let out_buf = executor.uncached_f32_buffer(batch * out_dim, "encode_u8_out")?;
            let reference =
                fast_qmv_u8_reference(&executor, &weight, &lhs, batch, "encode_u8_ref")?;

            let command_buffer = executor.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let mut owned_buffers = Vec::new();
            let actual_out = executor.encode_matmul_weight(
                encoder,
                &mut owned_buffers,
                &lhs_buf,
                batch,
                in_dim,
                &linear,
                &out_buf,
            )?;
            assert_eq!(actual_out, out_dim);
            encoder.end_encoding();
            commit_and_wait(command_buffer)?;

            let actual = read_f32_buffer(&out_buf, batch * out_dim)?;
            assert_bits_equal(
                &actual,
                &reference,
                &format!(
                    "encode_matmul_weight u8 gs{} batch={batch}",
                    weight.group_size()
                ),
            );
        }
    }

    Ok(())
}

#[test]
fn encode_matmul_weight_buffers_u8_gs128_matches_fast_qmv_route() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 512_usize;
    let out_dim = 64_usize;
    let weight = test_affine_varied_u8_group(out_dim, in_dim, 128)?;
    let buffers = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(weight.clone()),
        "encode_u8_gs128_buffers",
    )?;

    for (batch, salts) in [(1_usize, [29_usize, 0_usize]), (2, [31, 37])] {
        let mut lhs = Vec::with_capacity(batch * in_dim);
        for salt in salts.into_iter().take(batch) {
            lhs.extend_from_slice(&varied_row(in_dim, salt));
        }
        let lhs_buf = executor.upload_f32_buffer(&lhs, "encode_u8_gs128_lhs")?;
        let out_buf = executor.uncached_f32_buffer(batch * out_dim, "encode_u8_gs128_out")?;
        let reference =
            fast_qmv_u8_reference(&executor, &weight, &lhs, batch, "encode_u8_gs128_ref")?;

        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let actual_out = executor.encode_matmul_weight_buffers(
            encoder, &lhs_buf, batch, in_dim, &buffers, &out_buf, false,
        )?;
        assert_eq!(actual_out, out_dim);
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;

        let actual = read_f32_buffer(&out_buf, batch * out_dim)?;
        assert_bits_equal(
            &actual,
            &reference,
            &format!("encode_matmul_weight_buffers u8 gs128 batch={batch}"),
        );
    }

    Ok(())
}

#[test]
fn affine_qmv_u2_gs64_dequantizes_like_cpu_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    for in_dim in [256_usize, 512_usize] {
        let out_dim = 8_usize;
        let weight = test_affine_mlx_u2(out_dim, in_dim)?;
        assert!(matches!(
            executor.select_owned_affine_matmul_kernel(1, in_dim, &weight, false),
            AffineMatmulKernel::FastQmvU2
        ));

        let mut identity = vec![0.0_f32; in_dim * in_dim];
        for index in 0..in_dim {
            identity[index * in_dim + index] = 1.0;
        }
        let input = Tensor::from_vec(vec![in_dim, in_dim], identity)?;
        let gpu = executor.matmul_rhs_t_affine(&input, &weight)?;
        let cpu = weight.dequantize()?;

        for col in 0..in_dim {
            for row in 0..out_dim {
                let gpu_value = gpu.data()[col * out_dim + row];
                let cpu_value = cpu.data()[row * in_dim + col];
                assert_eq!(
                    gpu_value.to_bits(),
                    cpu_value.to_bits(),
                    "u2 dequant CPU/GPU mismatch in_dim={in_dim} row={row} col={col}: \
                     {gpu_value} vs {cpu_value}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn affine_qmv_u3_gs64_dequantizes_like_cpu_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    // 1536 and 1792: odd number of 512 blocks (last pair incomplete) and
    // a final half block, for the two-block loop.
    for in_dim in [256_usize, 512, 1024, 1536, 1792] {
        let out_dim = 8_usize;
        let weight = test_affine_mlx_u3(out_dim, in_dim)?;
        assert!(matches!(
            executor.select_owned_affine_matmul_kernel(1, in_dim, &weight, false),
            AffineMatmulKernel::FastQmvU3
        ));

        let mut identity = vec![0.0_f32; in_dim * in_dim];
        for index in 0..in_dim {
            identity[index * in_dim + index] = 1.0;
        }
        let input = Tensor::from_vec(vec![in_dim, in_dim], identity)?;
        let gpu = executor.matmul_rhs_t_affine(&input, &weight)?;
        let cpu = weight.dequantize()?;

        for col in 0..in_dim {
            for row in 0..out_dim {
                let gpu_value = gpu.data()[col * out_dim + row];
                let cpu_value = cpu.data()[row * in_dim + col];
                assert_eq!(
                    gpu_value.to_bits(),
                    cpu_value.to_bits(),
                    "u3 dequant CPU/GPU mismatch in_dim={in_dim} row={row} col={col}: \
                     {gpu_value} vs {cpu_value}"
                );
            }
        }
    }
    Ok(())
}

/// Computes `lhs[batch, in_dim] · Wᵀ` through the real kernel selector
/// (`encode_matmul_weight_buffers`), unlike `matmul_rhs_t_affine`, which has
/// its own qmv chain.
fn matmul_via_selected_kernel(
    executor: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>> {
    let buffers = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(weight.clone()),
        "selected_kernel_weight",
    )?;
    let lhs_buf = executor.upload_f32_buffer(lhs, "selected_kernel_lhs")?;
    let out_buf = executor.uncached_f32_buffer(batch * out_dim, "selected_kernel_out")?;
    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let actual_out = executor.encode_matmul_weight_buffers(
        encoder, &lhs_buf, batch, in_dim, &buffers, &out_buf, false,
    )?;
    assert_eq!(actual_out, out_dim);
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;
    read_f32_buffer(&out_buf, batch * out_dim)
}

#[test]
#[ignore = "kernel opt-in : SARAGOSSA_RUST_QMM8=1 cargo test --all-features qmm8 -- --ignored"]
fn affine_qmm8_u4_gs64_matches_qmv_for_3_to_31_rows() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 1024_usize;
    let out_dim = 40_usize;
    let weight = test_affine_varied(out_dim, in_dim)?;
    assert!(matches!(
        executor.select_owned_affine_matmul_kernel(8, in_dim, &weight, false),
        AffineMatmulKernel::Qmm8
    ));
    assert!(!matches!(
        executor.select_owned_affine_matmul_kernel(2, in_dim, &weight, false),
        AffineMatmulKernel::Qmm8
    ));
    for batch in [3_usize, 5, 8, 9, 16, 31] {
        let mut lhs = Vec::with_capacity(batch * in_dim);
        let mut expected = Vec::with_capacity(batch * out_dim);
        for row in 0..batch {
            let values = varied_row(in_dim, 101 + row);
            let reference = executor.matmul_rhs_t_affine(
                &Tensor::from_vec(vec![1, in_dim], values.clone())?,
                &weight,
            )?;
            expected.extend_from_slice(reference.data());
            lhs.extend_from_slice(&values);
        }
        let actual = matmul_via_selected_kernel(&executor, &weight, &lhs, batch, in_dim, out_dim)?;
        // Same accumulation order as qmv but a different FMA fusion: within
        // a few ULP, not bit for bit (observed once the test was routed through the
        // real selector; `matmul_rhs_t_affine` never dispatches qmm8).
        assert_all_close_scaled(&actual, &expected, &format!("qmm8 u4 batch={batch}"));
    }
    Ok(())
}

#[test]
fn qmm_skinny_u4_gs64_matches_qmv_for_5_to_31_rows() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let in_dim = 1024_usize;
    let out_dim = 64_usize;
    let weight = test_affine_varied(out_dim, in_dim)?;
    if !executor.qmm_skinny_available(4) {
        eprintln!("skip: GEMM NA skinny indisponible (macOS < 26 ?)");
        return Ok(());
    }
    assert!(matches!(
        executor.select_owned_affine_matmul_kernel(8, in_dim, &weight, false),
        AffineMatmulKernel::Skinny
    ));
    assert!(!matches!(
        executor.select_owned_affine_matmul_kernel(6, in_dim, &weight, false),
        AffineMatmulKernel::Skinny
    ));
    for batch in [5_usize, 8, 9, 16, 17, 31] {
        let mut lhs = Vec::with_capacity(batch * in_dim);
        let mut expected = Vec::with_capacity(batch * out_dim);
        for row in 0..batch {
            let values = varied_row(in_dim, 101 + row);
            let reference = executor.matmul_rhs_t_affine(
                &Tensor::from_vec(vec![1, in_dim], values.clone())?,
                &weight,
            )?;
            expected.extend_from_slice(reference.data());
            lhs.extend_from_slice(&values);
        }
        let actual = with_qmm_skinny_min_batch_override(5, || {
            matmul_via_selected_kernel(&executor, &weight, &lhs, batch, in_dim, out_dim)
        })?;
        let scale = expected.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        let worst = actual
            .iter()
            .zip(&expected)
            .map(|(a, e)| (a - e).abs() / scale)
            .fold(0.0f32, f32::max);
        // Default variant (x2, A in bf16 hi+lo): ~5e-6 of the scale (x3 1e-5, the reordered
        // f32 qmv is at 8e-7); 5e-5 leaves headroom for another GPU generation.
        eprintln!("qmm skinny batch={batch}: max error {worst:.2e} of the scale");
        assert!(
            worst <= 5.0e-5,
            "qmm skinny u4 batch={batch}: error {worst:e}"
        );
    }
    Ok(())
}

/// Pseudo-random u4 gs64 weight with the MLX profile (`b ≈ −7.5·s`, varied scales).
fn test_affine_random_u4(
    out_dim: usize,
    in_dim: usize,
    seed: u64,
) -> Result<AffineQuantizedTensor> {
    let mut state = seed;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let groups = in_dim / 64;
    let packed = (0..out_dim * in_dim / 8)
        .map(|_| {
            let lanes: Vec<u32> = (0..8).map(|_| (next() * 16.0) as u32 & 15).collect();
            pack_lanes(&lanes, 4)
        })
        .collect();
    let scales: Vec<f32> = (0..out_dim * groups)
        .map(|_| bf16_round((0.002 + 0.018 * next()) as f32))
        .collect();
    let biases = scales
        .iter()
        .map(|s| bf16_round(-s * (7.5 + (next() as f32 - 0.5))))
        .collect();
    AffineQuantizedTensor::new(
        &[out_dim, in_dim / 8],
        packed,
        Tensor::from_vec(vec![out_dim, groups], scales)?,
        Tensor::from_vec(vec![out_dim, groups], biases)?,
        64,
        4,
    )
}

/// Matmul through the skinny variant `kernel`, checking that the selector did
/// dispatch the skinny kernel (and not a qmv fallback).
fn skinny_matmul(
    executor: &MetalExecutor,
    kernel: SkinnyKernel,
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>> {
    let _guard = install_qmm_skinny_kernel_scope(kernel);
    let before = crate::metal_backend::matmul_encode::SKINNY_DISPATCHES.with(Cell::get);
    // The u4 default sends 5-6 rows to the qmv-T; keep the skinny kernel covered there.
    let out = with_qmm_skinny_min_batch_override(5, || {
        matmul_via_selected_kernel(executor, weight, lhs, batch, in_dim, out_dim)
    })?;
    assert_eq!(
        crate::metal_backend::matmul_encode::SKINNY_DISPATCHES.with(Cell::get),
        before + 1,
        "{kernel:?} M={batch} {in_dim}→{out_dim}: skinny kernel not dispatched"
    );
    // `f32::max` ignores NaNs in the callers' error reductions.
    assert!(
        out.iter().all(|value| value.is_finite()),
        "{kernel:?} M={batch} {in_dim}→{out_dim} : sortie non finie"
    );
    Ok(out)
}

fn skinny_pipelines_available(executor: &MetalExecutor) -> bool {
    let available =
        executor.na_gemm_skinny_u4_x2.is_some() && executor.na_gemm_skinny_u4_x3.is_some();
    if !available {
        eprintln!("skip: GEMM NA skinny indisponible (macOS < 26 ?)");
    }
    available
}

/// Cancellation counterexample (Astra review): s = 1, b = −8, q = 8 everywhere
/// except one 9 per row, constant activation not representable in bf16. The
/// exact result is x; a bias term computed on A instead of A_hi + A_lo
/// leaves b·Σ(A − Â) ≈ 3% error.
#[test]
fn qmm_skinny_u4_x2_cancels_bias_on_split_activation() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if !skinny_pipelines_available(&executor) {
        return Ok(());
    }
    let (in_dim, out_dim, batch) = (512_usize, 32_usize, 5_usize);
    let groups = in_dim / 64;
    let packed = (0..out_dim * in_dim / 8)
        .map(|word| {
            let mut lanes = [8_u32; 8];
            if word % (in_dim / 8) == 0 {
                lanes[0] = 9;
            }
            pack_lanes(&lanes, 4)
        })
        .collect();
    let weight = AffineQuantizedTensor::new(
        &[out_dim, in_dim / 8],
        packed,
        Tensor::from_vec(vec![out_dim, groups], vec![1.0; out_dim * groups])?,
        Tensor::from_vec(vec![out_dim, groups], vec![-8.0; out_dim * groups])?,
        64,
        4,
    )?;
    // 1,0038986206054688 : hi = 1,00390625, lo = −7,6e-6 (bits explicites).
    let x = f32::from_bits(0x3f80_7fc0);
    let lhs = vec![x; batch * in_dim];
    for kernel in [SkinnyKernel::X3, SkinnyKernel::X2] {
        let actual = skinny_matmul(&executor, kernel, &weight, &lhs, batch, in_dim, out_dim)?;
        let worst = actual
            .iter()
            .map(|v| (v - x).abs() / x)
            .fold(0.0f32, f32::max);
        eprintln!("skinny {kernel:?} cancellation: relative error {worst:.2e}");
        assert!(
            worst <= 1.0e-5,
            "{kernel:?} cancellation: relative error {worst:e}"
        );
    }
    Ok(())
}

/// f64 oracle in the cancellation regime: `s·q + b` is zero on 90% of the weights
/// (q = 8, b = −8·s), random activations. The error is reported against the sum
/// of |w·x| of an output, not the result, which is near zero by construction.
#[test]
fn qmm_skinny_u4_x2_matches_f64_under_cancellation() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if !skinny_pipelines_available(&executor) {
        return Ok(());
    }
    let (in_dim, out_dim, batch) = (5120_usize, 64_usize, 8_usize);
    let groups = in_dim / 64;
    let mut state = 0x2545_F491_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let packed = (0..out_dim * in_dim / 8)
        .map(|_| {
            let lanes: Vec<u32> = (0..8)
                .map(|_| {
                    if next() < 0.9 {
                        8
                    } else {
                        (next() * 16.0) as u32 & 15
                    }
                })
                .collect();
            pack_lanes(&lanes, 4)
        })
        .collect::<Vec<u32>>();
    let scales: Vec<f32> = (0..out_dim * groups)
        .map(|_| bf16_round((0.002 + 0.018 * next()) as f32))
        .collect();
    let biases: Vec<f32> = scales.iter().map(|s| -8.0 * s).collect();
    let lhs: Vec<f32> = (0..batch * in_dim)
        .map(|_| (next() * 8.0 - 4.0) as f32)
        .collect();
    let weight = AffineQuantizedTensor::new(
        &[out_dim, in_dim / 8],
        packed.clone(),
        Tensor::from_vec(vec![out_dim, groups], scales.clone())?,
        Tensor::from_vec(vec![out_dim, groups], biases.clone())?,
        64,
        4,
    )?;
    let mut reference = Vec::with_capacity(batch * out_dim);
    let mut magnitude = Vec::with_capacity(batch * out_dim);
    for row in 0..batch {
        for n in 0..out_dim {
            let (mut acc, mut abs) = (0.0f64, 0.0f64);
            for k in 0..in_dim {
                let q = (packed[n * in_dim / 8 + k / 8] >> (4 * (k % 8))) & 15;
                let g = n * groups + k / 64;
                let w = f64::from(q) * f64::from(scales[g]) + f64::from(biases[g]);
                let term = f64::from(lhs[row * in_dim + k]) * w;
                acc += term;
                abs += term.abs();
            }
            reference.push(acc);
            magnitude.push(abs);
        }
    }
    let mut errors = Vec::new();
    for kernel in [SkinnyKernel::X3, SkinnyKernel::X2] {
        let actual = skinny_matmul(&executor, kernel, &weight, &lhs, batch, in_dim, out_dim)?;
        let worst = actual
            .iter()
            .zip(reference.iter().zip(&magnitude))
            .map(|(&a, (&r, &m))| (f64::from(a) - r).abs() / m)
            .fold(0.0f64, f64::max);
        eprintln!("skinny {kernel:?} f64 cancellation: error {worst:.2e} of Σ|w·x|");
        errors.push(worst);
    }
    assert!(errors[0] <= 5.0e-5, "x3 annulation : {:e}", errors[0]);
    assert!(errors[1] <= 5.0e-5, "x2 annulation : {:e}", errors[1]);
    assert!(
        errors[1] <= errors[0] * 1.5,
        "x2 less accurate than x3: {errors:?}"
    );
    Ok(())
}

/// Skinny variant scopes nest and restore the previous choice.
#[test]
fn qmm_skinny_kernel_scopes_restore_nested_choice() {
    let initial = qmm_skinny_kernel();
    {
        let _outer = install_qmm_skinny_kernel_scope(SkinnyKernel::X3);
        assert_eq!(qmm_skinny_kernel(), SkinnyKernel::X3);
        {
            let _inner = install_qmm_skinny_bf16_scope(true);
            assert_eq!(qmm_skinny_kernel(), SkinnyKernel::Bf16);
            {
                let _precise = install_qmm_skinny_bf16_scope(false);
                assert_ne!(qmm_skinny_kernel(), SkinnyKernel::Bf16);
            }
            assert_eq!(qmm_skinny_kernel(), SkinnyKernel::Bf16);
        }
        assert_eq!(qmm_skinny_kernel(), SkinnyKernel::X3);
    }
    assert_eq!(qmm_skinny_kernel(), initial);
}

/// f64 oracle of the skinny x2 and x3 variants on the Qwen 27B shapes (MLP
/// 5120↔17408, linear projections 5120→10240 and 6144→5120), from 5 to 17 rows.
/// Activations with a few outliers, like real hidden states. The
/// x2 must stay in the f32 class and do no worse than the x3.
#[test]
fn qmm_skinny_u4_x2_and_x3_match_f64_on_qwen_shapes() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if !skinny_pipelines_available(&executor) {
        return Ok(());
    }
    for (index, (in_dim, out_dim)) in [
        (5120_usize, 17408_usize),
        (17408, 5120),
        (5120, 10240),
        (6144, 5120),
    ]
    .into_iter()
    .enumerate()
    {
        let weight = test_affine_random_u4(out_dim, in_dim, 0x9E37_79B9 + index as u64)?;
        let packed = weight.packed_data();
        let scales = weight.scales_f32();
        let biases = weight.biases_f32();
        let groups = in_dim / 64;
        for batch in [5_usize, 8, 16, 17] {
            let lhs: Vec<f32> = (0..batch * in_dim)
                .map(|i| {
                    let x = ((i * 2_654_435_761) % 10_007) as f32 / 10_007.0 - 0.5;
                    if i % 997 == 0 {
                        x * 40.0
                    } else {
                        x
                    }
                })
                .collect();
            // Column subset: the full f64 reference would cost billions
            // of operations in the test profile.
            let cols: Vec<usize> = (0..out_dim).step_by(37).collect();
            let mut reference = Vec::with_capacity(batch * cols.len());
            for row in 0..batch {
                let x = &lhs[row * in_dim..(row + 1) * in_dim];
                for &n in &cols {
                    let mut acc = 0.0f64;
                    for (k, &xk) in x.iter().enumerate() {
                        let q = (packed[n * in_dim / 8 + k / 8] >> (4 * (k % 8))) & 15;
                        let g = n * groups + k / 64;
                        acc += f64::from(xk)
                            * (f64::from(q) * f64::from(scales[g]) + f64::from(biases[g]));
                    }
                    reference.push(acc);
                }
            }
            let scale = reference.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
            let mut errors = Vec::new();
            for kernel in [SkinnyKernel::X3, SkinnyKernel::X2] {
                let actual =
                    skinny_matmul(&executor, kernel, &weight, &lhs, batch, in_dim, out_dim)?;
                let mut worst = 0.0f64;
                for row in 0..batch {
                    for (c, &n) in cols.iter().enumerate() {
                        let value = f64::from(actual[row * out_dim + n]);
                        assert!(value.is_finite(), "{kernel:?} {in_dim}→{out_dim} non fini");
                        worst = worst.max((value - reference[row * cols.len() + c]).abs() / scale);
                    }
                }
                eprintln!("skinny {kernel:?} {in_dim}→{out_dim} M={batch}: max error {worst:.2e} of the scale");
                errors.push(worst);
            }
            assert!(
                errors[0] <= 5.0e-5,
                "x3 {in_dim}→{out_dim} M={batch}: {:e}",
                errors[0]
            );
            assert!(
                errors[1] <= 5.0e-5,
                "x2 {in_dim}→{out_dim} M={batch}: {:e}",
                errors[1]
            );
            assert!(
                errors[1] <= errors[0] * 1.5,
                "x2 less accurate than x3 {in_dim}→{out_dim} M={batch}: {errors:?}"
            );
        }
    }
    Ok(())
}

/// Pseudo-random u2/u3 gs64 weight, codes kept for the f64 oracle. In
/// `cancel` mode, 90% of the codes equal the middle of the range and the bias
/// cancels it (`s·q + b ≈ 0`), like the skinny u4 cancellation oracle.
fn test_affine_random_low_bits(
    out_dim: usize,
    in_dim: usize,
    bits: usize,
    seed: u64,
    cancel: bool,
) -> Result<(AffineQuantizedTensor, Vec<u32>)> {
    let mut state = seed;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let levels = 1u32 << bits;
    let mid = levels / 2;
    let codes: Vec<u32> = (0..out_dim * in_dim)
        .map(|_| {
            if cancel && next() < 0.9 {
                mid
            } else {
                (next() * f64::from(levels)) as u32 & (levels - 1)
            }
        })
        .collect();
    let packed_cols = in_dim * bits / 32;
    let mut packed = vec![0_u32; out_dim * packed_cols];
    for (index, &q) in codes.iter().enumerate() {
        let (row, col) = (index / in_dim, index % in_dim);
        let bit = col * bits;
        let word = row * packed_cols + bit / 32;
        packed[word] |= q << (bit % 32);
        if bit % 32 + bits > 32 {
            packed[word + 1] |= q >> (32 - bit % 32);
        }
    }
    let groups = in_dim / 64;
    let scales: Vec<f32> = (0..out_dim * groups)
        .map(|_| bf16_round((0.004 + 0.036 * next()) as f32))
        .collect();
    let biases = scales
        .iter()
        .map(|s| {
            let offset = if cancel { 0.0 } else { next() as f32 - 0.5 };
            bf16_round(-s * (mid as f32 + offset))
        })
        .collect();
    let weight = AffineQuantizedTensor::new(
        &[out_dim, packed_cols],
        packed,
        Tensor::from_vec(vec![out_dim, groups], scales)?,
        Tensor::from_vec(vec![out_dim, groups], biases)?,
        64,
        bits,
    )?;
    Ok((weight, codes))
}

/// f64 oracle of the skinny x2 u2/u3 (same bound as the u4 x2): 27B shapes,
/// odd sizes (N = 96, K = 1536, batches 5 to 31), cancellation regime. The
/// replicated qmv (f32, ~1e-7) is printed as a witness; the x2 carries the
/// 2⁻¹⁶ error of the split activation (~4e-6). In u3, the codes straddle two words.
#[test]
fn qmm_skinny_u2_u3_x2_match_f64() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if !executor.qmm_skinny_available(3) || !executor.qmm_skinny_available(2) {
        eprintln!("skip: GEMM NA skinny indisponible (macOS < 26 ?)");
        return Ok(());
    }
    let cases: [(usize, usize, &[usize], bool); 6] = [
        (5120, 17408, &[5, 16], false),
        (17408, 5120, &[8, 17], false),
        (6144, 5120, &[5, 16], false),
        (1536, 96, &[5, 9, 31], false),
        (512, 32, &[5, 7], false),
        (5120, 64, &[8, 16], true),
    ];
    for bits in [2_usize, 3] {
        for (index, &(in_dim, out_dim, batches, cancel)) in cases.iter().enumerate() {
            let (weight, codes) = test_affine_random_low_bits(
                out_dim,
                in_dim,
                bits,
                0x51ED_270B + (bits * 16 + index) as u64,
                cancel,
            )?;
            let scales = weight.scales_f32();
            let biases = weight.biases_f32();
            let groups = in_dim / 64;
            for &batch in batches {
                assert!(matches!(
                    executor.select_owned_affine_matmul_kernel(batch, in_dim, &weight, false),
                    AffineMatmulKernel::Skinny
                ));
                let lhs: Vec<f32> = (0..batch * in_dim)
                    .map(|i| {
                        let x = ((i * 2_654_435_761) % 10_007) as f32 / 10_007.0 - 0.5;
                        if i % 997 == 0 {
                            x * 40.0
                        } else {
                            x
                        }
                    })
                    .collect();
                let cols: Vec<usize> = (0..out_dim).step_by(37.min(out_dim / 8)).collect();
                let mut reference = Vec::with_capacity(batch * cols.len());
                let mut magnitude = Vec::with_capacity(batch * cols.len());
                for row in 0..batch {
                    let x = &lhs[row * in_dim..(row + 1) * in_dim];
                    for &n in &cols {
                        let (mut acc, mut abs) = (0.0f64, 0.0f64);
                        for (k, &xk) in x.iter().enumerate() {
                            let g = n * groups + k / 64;
                            let w = f64::from(codes[n * in_dim + k]) * f64::from(scales[g])
                                + f64::from(biases[g]);
                            acc += f64::from(xk) * w;
                            abs += (f64::from(xk) * w).abs();
                        }
                        reference.push(acc);
                        magnitude.push(abs);
                    }
                }
                let scale = reference.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
                let error = |actual: &[f32]| {
                    let mut worst = 0.0f64;
                    for row in 0..batch {
                        for (c, &n) in cols.iter().enumerate() {
                            let r = row * cols.len() + c;
                            let denom = if cancel { magnitude[r] } else { scale };
                            let value = f64::from(actual[row * out_dim + n]);
                            worst = worst.max((value - reference[r]).abs() / denom);
                        }
                    }
                    worst
                };
                let skinny = skinny_matmul(
                    &executor,
                    SkinnyKernel::X2,
                    &weight,
                    &lhs,
                    batch,
                    in_dim,
                    out_dim,
                )?;
                let replicated = with_qmm_skinny_min_batch_override(usize::MAX, || {
                    matmul_via_selected_kernel(&executor, &weight, &lhs, batch, in_dim, out_dim)
                })?;
                let (worst, witness) = (error(&skinny), error(&replicated));
                eprintln!(
                    "skinny x2 u{bits} {in_dim}→{out_dim} M={batch} cancel={cancel}: \
                     error {worst:.2e} (qmv {witness:.2e})"
                );
                assert!(
                    worst <= 5.0e-5,
                    "u{bits} {in_dim}→{out_dim} M={batch}: {worst:e}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn affine_qmm2_u3_gs64_matches_two_qmv_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    // 1792: three and a half blocks, the two-block qmv loop ends on a single block.
    for in_dim in [256_usize, 1792] {
        let out_dim = 40_usize;
        let weight = test_affine_mlx_u3(out_dim, in_dim)?;
        assert!(matches!(
            executor.select_owned_affine_matmul_kernel(2, in_dim, &weight, false),
            AffineMatmulKernel::Qmm2
        ));
        let row0 = varied_row(in_dim, 71);
        let row1 = varied_row(in_dim, 73);
        let reference0 = executor
            .matmul_rhs_t_affine(&Tensor::from_vec(vec![1, in_dim], row0.clone())?, &weight)?;
        let reference1 = executor
            .matmul_rhs_t_affine(&Tensor::from_vec(vec![1, in_dim], row1.clone())?, &weight)?;
        let mut lhs = row0;
        lhs.extend_from_slice(&row1);
        let actual =
            executor.matmul_rhs_t_affine(&Tensor::from_vec(vec![2, in_dim], lhs)?, &weight)?;

        assert_bits_equal(
            &actual.data()[..out_dim],
            reference0.data(),
            "qmm2 u3 row 0",
        );
        assert_bits_equal(
            &actual.data()[out_dim..],
            reference1.data(),
            "qmm2 u3 row 1",
        );
    }
    Ok(())
}

#[test]
fn affine_qkv_split_u3_matches_qmv_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (q_heads, head_dim) = (2_usize, 8_usize);
    let q_dim = q_heads * head_dim;
    let q_gate_dim = q_dim * 2;
    let (out_dim, in_dim) = (40_usize, 256_usize);
    let affine = test_affine_mlx_u3(out_dim, in_dim)?;
    let reference = executor.matmul_rhs_t_affine(
        &Tensor::from_vec(vec![1, in_dim], varied_row(in_dim, 79))?,
        &affine,
    )?;
    let weight = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(affine),
        "qkv_split_u3_weight",
    )?;
    let lhs = varied_row(in_dim, 79);
    let lhs_buffer = executor.upload_f32_buffer(&lhs, "qkv_split_u3_lhs")?;
    let qkv_output = executor.uncached_f32_buffer(out_dim, "qkv_split_u3_qkv")?;
    let q_output = executor.uncached_f32_buffer(q_dim, "qkv_split_u3_q")?;
    let gate_output = executor.uncached_f32_buffer(q_dim, "qkv_split_u3_gate")?;

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let fused = executor.encode_full_attn_qkv_split_buffers(
        encoder,
        &lhs_buffer,
        in_dim,
        &weight,
        &qkv_output,
        &q_output,
        &gate_output,
        q_heads,
        head_dim,
    )?;
    assert_eq!(fused, Some(out_dim));
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let q = read_f32_buffer(&q_output, q_dim)?;
    let gate = read_f32_buffer(&gate_output, q_dim)?;
    let qkv = read_f32_buffer(&qkv_output, out_dim)?;
    for head in 0..q_heads {
        for col in 0..head_dim {
            let interleaved = head * 2 * head_dim + col;
            assert_eq!(
                q[head * head_dim + col].to_bits(),
                reference.data()[interleaved].to_bits()
            );
            assert_eq!(
                gate[head * head_dim + col].to_bits(),
                reference.data()[interleaved + head_dim].to_bits()
            );
        }
    }
    assert_bits_equal(
        &qkv[q_gate_dim..],
        &reference.data()[q_gate_dim..],
        "qkv split u3 k/v",
    );
    Ok(())
}

#[test]
fn affine_qkv_split_rms_u3_matches_split_route_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (q_heads, head_dim) = (2_usize, 8_usize);
    let q_dim = q_heads * head_dim;
    let q_gate_dim = q_dim * 2;
    let (out_dim, in_dim) = (40_usize, 256_usize);
    let eps = 1.0e-6_f32;
    let affine = test_affine_mlx_u3(out_dim, in_dim)?;
    let weight = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(affine),
        "qkv_split_rms_u3_weight",
    )?;
    let lhs = varied_row(in_dim, 83);
    let gamma = (0..in_dim)
        .map(|index| 0.9 + 0.002 * (index % 31) as f32)
        .collect::<Vec<_>>();
    let lhs_buffer = executor.upload_f32_buffer(&lhs, "qkv_split_rms_u3_lhs")?;
    let gamma_buffer = executor.upload_f32_buffer(&gamma, "qkv_split_rms_u3_gamma")?;
    let normed = executor.uncached_f32_buffer(in_dim, "qkv_split_rms_u3_normed")?;
    let reference = executor.uncached_f32_buffer(out_dim, "qkv_split_rms_u3_ref")?;
    let qkv_output = executor.uncached_f32_buffer(out_dim, "qkv_split_rms_u3_qkv")?;
    let q_output = executor.uncached_f32_buffer(q_dim, "qkv_split_rms_u3_q")?;
    let gate_output = executor.uncached_f32_buffer(q_dim, "qkv_split_rms_u3_gate")?;

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    executor.encode_rms_norm_simd_u3_rows(
        encoder,
        &lhs_buffer,
        &gamma_buffer,
        &normed,
        1,
        in_dim,
        eps,
    )?;
    executor
        .encode_matmul_weight_buffers(encoder, &normed, 1, in_dim, &weight, &reference, false)?;
    let fused = executor.encode_full_attn_qkv_split_rms_buffers(
        encoder,
        &lhs_buffer,
        &gamma_buffer,
        eps,
        in_dim,
        &weight,
        &qkv_output,
        &q_output,
        &gate_output,
        q_heads,
        head_dim,
    )?;
    assert_eq!(fused, Some(out_dim));
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let reference = read_f32_buffer(&reference, out_dim)?;
    let q = read_f32_buffer(&q_output, q_dim)?;
    let gate = read_f32_buffer(&gate_output, q_dim)?;
    let qkv = read_f32_buffer(&qkv_output, out_dim)?;
    for head in 0..q_heads {
        for col in 0..head_dim {
            let interleaved = head * 2 * head_dim + col;
            assert_eq!(
                q[head * head_dim + col].to_bits(),
                reference[interleaved].to_bits()
            );
            assert_eq!(
                gate[head * head_dim + col].to_bits(),
                reference[interleaved + head_dim].to_bits()
            );
        }
    }
    assert_bits_equal(
        &qkv[q_gate_dim..],
        &reference[q_gate_dim..],
        "qkv split rms u3 k/v",
    );
    Ok(())
}

#[test]
fn affine_gather_u3_prefill_fallback_dequantizes_like_cpu_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (out_dim, in_dim) = (8_usize, 64_usize);
    let weight = test_affine_mlx_u3(out_dim, in_dim)?;
    let dense = weight.dequantize()?;
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(
            "gather u3 weight expected rank 2".to_string(),
        ));
    };
    let groups = in_dim / weight.group_size();
    let stacked = StackedAffineBuffers {
        packed: executor.buffer_from_slice(weight.packed_data(), "gather_u3_packed")?,
        packed_offset: 0,
        scales: executor
            .buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), "gather_u3_scales")?,
        scales_offset: 0,
        biases: executor
            .buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), "gather_u3_biases")?,
        biases_offset: 0,
        experts: 1,
        out_dim,
        in_dim,
        packed_cols: *packed_cols,
        group_size: weight.group_size(),
        bits: weight.bits(),
        groups,
    };
    assert!(!can_use_fast_gather_qmv(in_dim, &stacked));

    let mut identity = vec![0.0_f32; in_dim * in_dim];
    for index in 0..in_dim {
        identity[index * in_dim + index] = 1.0;
    }
    let indices = vec![0_u32; in_dim];
    let lhs = executor.upload_f32_buffer(&identity, "gather_u3_lhs")?;
    let indices = executor.upload_u32_buffer(&indices, "gather_u3_indices")?;
    let output = executor.uncached_f32_buffer(in_dim * out_dim, "gather_u3_output")?;
    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let mut owned = Vec::new();
    executor.encode_gather_matmul(
        encoder, &mut owned, &lhs, in_dim, &stacked, &indices, in_dim, &output,
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let actual = read_f32_buffer(&output, in_dim * out_dim)?;
    for col in 0..in_dim {
        for row in 0..out_dim {
            assert_eq!(
                actual[col * out_dim + row].to_bits(),
                dense.data()[row * in_dim + col].to_bits(),
                "gather u3 row={row} col={col}"
            );
        }
    }
    Ok(())
}

#[test]
fn affine_gather_qmv_fast_u3_gs64_matches_cpu_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (experts, out_dim, in_dim) = (3_usize, 9_usize, 512_usize);
    let (stacked, affine_experts) =
        test_stacked_affine_varied_u3_group(&executor, experts, out_dim, in_dim, 5)?;
    assert!(can_use_fast_gather_qmv(in_dim, &stacked));

    let mut identity = vec![0.0_f32; in_dim * in_dim];
    for index in 0..in_dim {
        identity[index * in_dim + index] = 1.0;
    }
    let indices = (0..in_dim)
        .map(|slot| (slot % experts) as u32)
        .collect::<Vec<_>>();
    let actual = gather_qmv_u3_values(
        &executor,
        &stacked,
        &identity,
        in_dim,
        &indices,
        GatherQmvU3Route::Full,
        "gather_qmv_u3_full",
    )?;
    let dense = affine_experts
        .iter()
        .map(AffineQuantizedTensor::dequantize)
        .collect::<Result<Vec<_>>>()?;

    for (slot, expert) in indices.iter().copied().enumerate() {
        for row in 0..out_dim {
            let gpu = actual[slot * out_dim + row];
            let cpu = dense[expert as usize].data()[row * in_dim + slot];
            assert_eq!(
                gpu.to_bits(),
                cpu.to_bits(),
                "gather qmv u3 full CPU/GPU mismatch slot={slot} row={row}: \
                 {gpu} vs {cpu}"
            );
        }
    }

    let mut lhs = varied_row(in_dim, 41);
    lhs.extend_from_slice(&varied_row(in_dim, 43));
    let indices = [2_u32, 0_u32];
    let actual = gather_qmv_u3_values(
        &executor,
        &stacked,
        &lhs,
        indices.len(),
        &indices,
        GatherQmvU3Route::Full,
        "gather_qmv_u3_full_varied",
    )?;
    let generic = generic_gather_qmv_u3_values(
        &executor,
        &stacked,
        &lhs,
        indices.len(),
        &indices,
        "gather_qmv_u3_generic_full",
    )?;
    assert_all_close_scaled(&actual, &generic, "gather qmv u3 full/generic");
    Ok(())
}

#[test]
fn affine_gather_qmv_tail_u3_gs64_matches_cpu_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (experts, out_dim, in_dim) = (3_usize, 9_usize, 768_usize);
    let (stacked, affine_experts) =
        test_stacked_affine_varied_u3_group(&executor, experts, out_dim, in_dim, 11)?;
    assert!(can_use_fast_gather_qmv(in_dim, &stacked));

    let mut identity = vec![0.0_f32; in_dim * in_dim];
    for index in 0..in_dim {
        identity[index * in_dim + index] = 1.0;
    }
    let indices = (0..in_dim)
        .map(|slot| ((slot + 1) % experts) as u32)
        .collect::<Vec<_>>();
    let actual = gather_qmv_u3_values(
        &executor,
        &stacked,
        &identity,
        in_dim,
        &indices,
        GatherQmvU3Route::Tail,
        "gather_qmv_u3_tail",
    )?;
    let dense = affine_experts
        .iter()
        .map(AffineQuantizedTensor::dequantize)
        .collect::<Result<Vec<_>>>()?;

    for (slot, expert) in indices.iter().copied().enumerate() {
        for row in 0..out_dim {
            let gpu = actual[slot * out_dim + row];
            let cpu = dense[expert as usize].data()[row * in_dim + slot];
            assert_eq!(
                gpu.to_bits(),
                cpu.to_bits(),
                "gather qmv u3 tail CPU/GPU mismatch slot={slot} row={row}: \
                 {gpu} vs {cpu}"
            );
        }
    }

    let mut lhs = varied_row(in_dim, 47);
    lhs.extend_from_slice(&varied_row(in_dim, 53));
    let indices = [1_u32, 2_u32];
    let actual = gather_qmv_u3_values(
        &executor,
        &stacked,
        &lhs,
        indices.len(),
        &indices,
        GatherQmvU3Route::Tail,
        "gather_qmv_u3_tail_varied",
    )?;
    let generic = generic_gather_qmv_u3_values(
        &executor,
        &stacked,
        &lhs,
        indices.len(),
        &indices,
        "gather_qmv_u3_generic_tail",
    )?;
    assert_all_close_scaled(&actual, &generic, "gather qmv u3 tail/generic");
    Ok(())
}

#[test]
fn affine_gather_gate_up_swiglu_fast_u3_gs64_matches_split_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (experts, out_dim, topk) = (3_usize, 9_usize, 2_usize);
    let indices = [2_u32, 0_u32];

    for in_dim in [512_usize, 768_usize] {
        let (gate, _) =
            test_stacked_affine_varied_u3_group(&executor, experts, out_dim, in_dim, 17)?;
        let (up, _) = test_stacked_affine_varied_u3_group(&executor, experts, out_dim, in_dim, 29)?;
        assert!(executor.can_use_fast_gather_pair_qmv(topk, &gate, &up));
        let mut lhs = varied_row(in_dim, 31);
        lhs.extend_from_slice(&varied_row(in_dim, 37));
        let lhs_buffer = executor.upload_f32_buffer(&lhs, "gather_gate_up_u3_lhs")?;
        let indices_buffer = executor.upload_u32_buffer(&indices, "gather_gate_up_u3_indices")?;
        let gate_generic = generic_gather_qmv_u3_values(
            &executor,
            &gate,
            &lhs,
            topk,
            &indices,
            "gather_gate_u3_generic",
        )?;
        let up_generic = generic_gather_qmv_u3_values(
            &executor,
            &up,
            &lhs,
            topk,
            &indices,
            "gather_up_u3_generic",
        )?;
        let gate_buffer =
            executor.upload_f32_buffer(&gate_generic, "gather_gate_u3_generic_output")?;
        let up_buffer = executor.upload_f32_buffer(&up_generic, "gather_up_u3_generic_output")?;
        let split_buffer =
            executor.uncached_f32_buffer(topk * out_dim, "gather_swiglu_u3_split")?;
        let fused_buffer =
            executor.uncached_f32_buffer(topk * out_dim, "gather_swiglu_u3_fused")?;

        let split_command = executor.queue.new_command_buffer();
        let split_encoder = split_command.new_compute_command_encoder();
        let mut split_owned = Vec::new();
        executor.encode_swiglu(
            split_encoder,
            &mut split_owned,
            &gate_buffer,
            &up_buffer,
            &split_buffer,
            topk * out_dim,
        )?;
        split_encoder.end_encoding();
        commit_and_wait(split_command)?;

        let fused_command = executor.queue.new_command_buffer();
        let fused_encoder = fused_command.new_compute_command_encoder();
        let mut fused_owned = Vec::new();
        let engaged = executor.encode_gather_gate_up_swiglu(
            fused_encoder,
            &mut fused_owned,
            &lhs_buffer,
            topk,
            &gate,
            &up,
            &indices_buffer,
            topk,
            &fused_buffer,
        )?;
        assert!(engaged, "the fused gather u3 must accept in_dim={in_dim}");
        fused_encoder.end_encoding();
        commit_and_wait(fused_command)?;

        let split = read_f32_buffer(&split_buffer, topk * out_dim)?;
        let fused = read_f32_buffer(&fused_buffer, topk * out_dim)?;
        assert_all_close_scaled(
            &fused,
            &split,
            &format!("gather gate/up u3 fusion/split in_dim={in_dim}"),
        );
    }
    Ok(())
}

/// PROD routing: `encode_gather_matmul` must select the fast u3
/// kernels (full at in_dim%512==0, tail at the 256 remainder) and produce the same
/// values as the generic path, including the hot shape of the MoE decode
/// (`lhs_rows == 1`, broadcast over topk). Closes the two blind spots of
/// the audit: a regression of the dispatcher's else-if ladder (u3 falling
/// into a u4/u8 branch) or of the copied `lhs_row` block would be caught here.
#[test]
fn encode_gather_matmul_routes_u3_full_and_tail_shapes() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let out_dim = 9_usize;
    let experts = 3_usize;
    let indices = [2_u32, 0_u32];
    let topk = indices.len();
    for in_dim in [512_usize, 768_usize] {
        let (stacked, _tensors) =
            test_stacked_affine_varied_u3_group(&executor, experts, out_dim, in_dim, 29)?;
        for lhs_rows in [1_usize, topk] {
            let mut lhs = Vec::with_capacity(lhs_rows * in_dim);
            for row in 0..lhs_rows {
                lhs.extend_from_slice(&varied_row(in_dim, 59 + row * 11));
            }
            let input_buffer = executor.upload_f32_buffer(&lhs, "route_u3_input")?;
            let indices_buffer = executor.upload_u32_buffer(&indices, "route_u3_indices")?;
            let out_buffer = executor.uncached_f32_buffer(topk * out_dim, "route_u3_out")?;
            let command = executor.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            let mut owned = Vec::new();
            executor.encode_gather_matmul(
                encoder,
                &mut owned,
                &input_buffer,
                lhs_rows,
                &stacked,
                &indices_buffer,
                topk,
                &out_buffer,
            )?;
            encoder.end_encoding();
            commit_and_wait(command)?;
            let routed = read_f32_buffer(&out_buffer, topk * out_dim)?;
            let generic = generic_gather_qmv_u3_values(
                &executor,
                &stacked,
                &lhs,
                lhs_rows,
                &indices,
                "route_u3_generic",
            )?;
            assert_all_close_scaled(
                &routed,
                &generic,
                &format!("routage gather u3 in_dim={in_dim} lhs_rows={lhs_rows}"),
            );
        }
    }
    Ok(())
}

#[test]
fn affine_embedding_u3_fallback_dequantizes_like_cpu_bit_exact() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (vocab, dim) = (8_usize, 256_usize);
    let token = 5_usize;
    let weight = test_affine_mlx_u3(vocab, dim)?;
    let dense = weight.dequantize()?;
    let embedding =
        executor.resolve_embedding_weight_buffers(&EmbeddingWeight::AffineQuantized(weight))?;
    let index = executor.upload_u32_buffer(&[token as u32], "embedding_u3_index")?;
    let output = executor.uncached_f32_buffer(dim, "embedding_u3_output")?;
    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    executor.encode_embedding_from_index_buffers(encoder, &embedding, &index, &output, dim)?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let actual = read_f32_buffer(&output, dim)?;
    assert_bits_equal(
        &actual,
        &dense.data()[token * dim..(token + 1) * dim],
        "embedding u3",
    );
    Ok(())
}

#[test]
#[ignore = "Metal GPU: scalar qmm u6 bit for bit, aligned qmv u4 epsilon"]
fn affine_qmm_u6_matches_qmv_bitwise_and_routes() -> Result<()> {
    use super::flags::with_qmm_u6_override;
    use super::profiling::take_dispatch_shapes_for_test;

    // An explicit run must fail without a device, not succeed without computing.
    let mut executor = MetalExecutor::new()?;
    executor.na_gemm_bf16 = None;
    // NOTE: 2048×2048 would otherwise go through the tiled u6 NA GEMM, covered by
    // `qmm_ub_tiled_prefill_matches_bf16_cpu_and_routes`; here it is the scalar qmm.
    executor.na_gemm_coop_qb_tiled_u6 = None;
    let assert_exact = |actual: &[f32], expected: &[f32], context: &str| {
        assert_eq!(actual.len(), expected.len(), "{context}");
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            // No assert_bits_equal: its fallback outside M5 allows a tolerance.
            assert_eq!(a.to_bits(), e.to_bits(), "{context}, index={index}");
        }
    };
    for (out_dim, in_dim) in [
        (1, 64),
        (2, 128),
        (65, 192),
        (64, 512),
        (256, 1024),
        (2048, 2048),
    ] {
        let weight = test_affine_varied_u6(out_dim, in_dim)?;
        let owned_weight = LinearWeight::AffineQuantized(weight.clone());
        let packed = executor.buffer_from_slice(weight.packed_data(), "qmm_u6_packed")?;
        let scales =
            executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), "qmm_u6_scales")?;
        let biases =
            executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), "qmm_u6_biases")?;
        let buffers = executor.resolve_linear_weight_buffers(&owned_weight, "qmm_u6_weight")?;
        // The batches below are prefixes of the same 33 rows: this
        // CPU oracle covers each shape, not only the batches of the QMV test.
        let cpu = Tensor::from_vec(
            vec![33, in_dim],
            (0..33)
                .flat_map(|row| varied_row(in_dim, 53 + row))
                .collect(),
        )?
        .matmul_rhs_t(&weight.dequantize()?)?;
        // All tile tails, several tiles and odd outputs.
        for batch in [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 31, 32, 33] {
            let cpu_expected = &cpu.data()[..batch * out_dim];
            assert!(can_use_fast_affine_qmv_u6_buffers(
                batch, in_dim, out_dim, 64, 6
            ));
            let lhs: Vec<f32> = (0..batch)
                .flat_map(|row| varied_row(in_dim, 53 + row))
                .collect();
            let expected =
                generic_affine_reference(&executor, &weight, &lhs, batch, "qmm_u6_qmv_ref")?;
            // Each row must detect an encoder that leaves its output at zero.
            assert!(expected
                .chunks_exact(out_dim)
                .all(|row| row.iter().any(|&value| value != 0.0)));
            let lhs_buf = executor.upload_f32_buffer(&lhs, "qmm_u6_lhs")?;
            let output = executor.uncached_f32_buffer(batch * out_dim, "qmm_u6_out")?;
            let zeros = vec![0.0; batch * out_dim];
            write_f32_buffer(&output, &zeros)?;
            take_dispatch_shapes_for_test();
            let command_buffer = executor.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            // Direct dispatch even with the kill-switch: the oracle does not depend on routing.
            executor.encode_affine_qmm_batched_u6_buffers(
                encoder,
                &lhs_buf,
                &packed,
                0,
                &scales,
                0,
                &biases,
                0,
                &output,
                batch,
                in_dim,
                out_dim,
                in_dim * 6 / 32,
                in_dim / 64,
            )?;
            encoder.end_encoding();
            commit_and_wait(command_buffer)?;
            let context = format!("qmm u6 batch={batch}, out={out_dim}, in={in_dim}");
            assert_exact(
                &read_f32_buffer(&output, batch * out_dim)?,
                &expected,
                &context,
            );
            assert_eq!(
                take_dispatch_shapes_for_test(),
                [DispatchProfileShape::matmul(
                    "affine_qmm_batched_u6_gs64",
                    batch,
                    in_dim,
                    out_dim,
                    64,
                    6,
                )],
                "{context}, kernel direct"
            );

            let input = Tensor::from_vec(vec![batch, in_dim], lhs)?;
            for enabled in [true, false] {
                with_qmm_u6_override(enabled, || -> Result<()> {
                    assert_eq!(qmm_u6_enabled(), enabled);
                    let kind = if enabled && batch > 1 {
                        "affine_qmm_batched_u6_gs64"
                    } else if out_dim % 8 == 0 && in_dim % 512 == 0 {
                        "affine_qmv_u6_aligned_gs64"
                    } else {
                        "affine_qmv_u6_tail_gs64"
                    };
                    let dispatch =
                        DispatchProfileShape::matmul(kind, batch, in_dim, out_dim, 64, 6);
                    for resident in [false, true] {
                        let context = format!("{context}, flag={enabled}, resident={resident}");
                        // The previous path would otherwise mask a missing write.
                        write_f32_buffer(&output, &zeros)?;
                        take_dispatch_shapes_for_test();
                        let mut owned_buffers = Vec::new();
                        let command_buffer = executor.queue.new_command_buffer();
                        let encoder = command_buffer.new_compute_command_encoder();
                        let actual_out = if resident {
                            executor.encode_matmul_weight_buffers(
                                encoder, &lhs_buf, batch, in_dim, &buffers, &output, false,
                            )?
                        } else {
                            executor.encode_matmul_weight(
                                encoder,
                                &mut owned_buffers,
                                &lhs_buf,
                                batch,
                                in_dim,
                                &owned_weight,
                                &output,
                            )?
                        };
                        assert_eq!(actual_out, out_dim, "{context}");
                        encoder.end_encoding();
                        commit_and_wait(command_buffer)?;
                        assert_eq!(take_dispatch_shapes_for_test(), [dispatch], "{context}");
                        let actual = read_f32_buffer(&output, batch * out_dim)?;
                        if kind == "affine_qmv_u6_aligned_gs64" {
                            // The vectorized kernel sums 16/32 products per lane
                            // before scale/bias and the SIMD reduction: the f32
                            // summation order differs from the scalar generic. Only
                            // this comparison uses 1e-3 (like u4 align64);
                            // the CPU oracle below keeps 1e-5 of the scale.
                            assert_close_eps(&actual, &expected, 1.0e-3);
                        } else {
                            assert_exact(&actual, &expected, &context);
                        }
                        assert_all_close_scaled(&actual, cpu_expected, &context);
                    }

                    // The Tensor API allocates its own fresh output on each call.
                    take_dispatch_shapes_for_test();
                    let direct = executor.matmul_rhs_t_affine(&input, &weight)?;
                    assert_eq!(
                        take_dispatch_shapes_for_test(),
                        [dispatch],
                        "{context}, API Tensor, flag={enabled}"
                    );
                    if kind == "affine_qmv_u6_aligned_gs64" {
                        // Same vectorized order as the owned/resident routes;
                        // the strict CPU comparison also covers this API.
                        assert_close_eps(direct.data(), &expected, 1.0e-3);
                    } else {
                        assert_exact(direct.data(), &expected, &context);
                    }
                    assert_all_close_scaled(direct.data(), cpu_expected, &context);
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

#[test]
fn affine_qmv_u6_gs64_matches_generic_and_routes() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    for (out_dim, in_dim, batch) in [
        (64_usize, 512_usize, 1_usize),
        (65, 512, 2),
        (256, 1024, 1),
        (2048, 2048, 1),
        (8, 5120, 3),
        (16, 17408, 2),
    ] {
        let weight = test_affine_varied_u6(out_dim, in_dim)?;
        let mut lhs = Vec::with_capacity(batch * in_dim);
        for row in 0..batch {
            lhs.extend_from_slice(&varied_row(in_dim, 53 + row));
        }

        let generic =
            generic_affine_reference(&executor, &weight, &lhs, batch, "qmv_u6_generic_ref")?;
        let fast = fast_qmv_u6_reference(&executor, &weight, &lhs, batch, "qmv_u6_fast_ref")?;
        // The aligned vectorized kernel sums 16/32 products per lane before
        // scale/bias then reduces the SIMD lanes: this f32 summation order
        // differs from the scalar generic. Absolute epsilon 1e-3 like u4 align64;
        // the CPU right after keeps 1e-5 of the scale on the same N/K/batch.
        if out_dim % 8 == 0 && in_dim % 512 == 0 {
            assert_close_eps(&fast, &generic, 1.0e-3);
        } else {
            assert_bits_equal(&fast, &generic, "qmv u6 tail/generic");
        }
        let cpu = Tensor::from_vec(vec![batch, in_dim], lhs.clone())?
            .matmul_rhs_t(&weight.dequantize()?)?;
        assert_all_close_scaled(&fast, cpu.data(), "qmv u6/CPU");

        let input = Tensor::from_vec(vec![batch, in_dim], lhs.clone())?;
        let direct = executor.matmul_rhs_t_affine(&input, &weight)?;
        assert_bits_equal(
            direct.data(),
            &fast,
            &format!("matmul_rhs_t_affine u6 route ({out_dim}x{in_dim}) batch={batch}"),
        );

        let buffers = executor.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(weight),
            "qmv_u6_buffers_route",
        )?;
        let lhs_buf = executor.upload_f32_buffer(&lhs, "qmv_u6_buffers_lhs")?;
        let out_buf = executor.uncached_f32_buffer(batch * out_dim, "qmv_u6_buffers_out")?;
        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let actual_out = executor.encode_matmul_weight_buffers(
            encoder, &lhs_buf, batch, in_dim, &buffers, &out_buf, false,
        )?;
        assert_eq!(actual_out, out_dim);
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;

        let routed = read_f32_buffer(&out_buf, batch * out_dim)?;
        assert_bits_equal(
            &routed,
            &fast,
            &format!("encode_matmul_weight_buffers u6 route ({out_dim}x{in_dim}) batch={batch}"),
        );
    }
    Ok(())
}

#[test]
fn encode_matmul_weight_buffers_na_gs128_matches_cpu_when_enabled() -> Result<()> {
    if !matches!(
        crate::runtime_flags::env_var("SARAGOSSA_RUST_QMM_NA_GS128").as_deref(),
        Some("1" | "true" | "on" | "yes")
    ) {
        eprintln!("skip: SARAGOSSA_RUST_QMM_NA_GS128 disabled");
        return Ok(());
    }
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if executor.na_gemm_coop_qb_gs128.is_none() {
        eprintln!("skip: coop qb gs128 indisponible (macOS < 26 ?)");
        return Ok(());
    }
    let batch = 17_usize;
    let in_dim = 512_usize;
    let out_dim = 64_usize;
    let weight = test_affine_varied_u8_group(out_dim, in_dim, 128)?;
    let buffers = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(weight.clone()),
        "encode_na_gs128_buffers",
    )?;
    let mut lhs = Vec::with_capacity(batch * in_dim);
    for row in 0..batch {
        lhs.extend_from_slice(&varied_row(in_dim, 41 + row));
    }
    let lhs_buf = executor.upload_f32_buffer(&lhs, "encode_na_gs128_lhs")?;
    let out_buf = executor.uncached_f32_buffer(batch * out_dim, "encode_na_gs128_out")?;
    let reference = qmm_na_qb_reference(&weight, &lhs, batch)?;

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let actual_out = executor.encode_matmul_weight_buffers(
        encoder, &lhs_buf, batch, in_dim, &buffers, &out_buf, false,
    )?;
    assert_eq!(actual_out, out_dim);
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let actual = read_f32_buffer(&out_buf, batch * out_dim)?;
    assert_close_eps(&actual, &reference, 5.0e-2);
    Ok(())
}

#[test]
fn encode_matmul_weight_buffers_na_fused_tiled_matches_cpu_when_enabled() -> Result<()> {
    if !matches!(
        crate::runtime_flags::env_var("SARAGOSSA_RUST_QMM_NA_FUSED_TILED").as_deref(),
        Some("1" | "true" | "on" | "yes")
    ) {
        eprintln!("skip: SARAGOSSA_RUST_QMM_NA_FUSED_TILED disabled");
        return Ok(());
    }
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let cases = [
        (
            8_usize,
            64_usize,
            65_usize,
            512_usize,
            128_usize,
            executor.na_gemm_coop_qb_tiled.is_some(),
            "qmm_na_fused_tiled_u8_gs64",
        ),
        (
            8_usize,
            128_usize,
            65_usize,
            512_usize,
            128_usize,
            executor.na_gemm_coop_qb_tiled_gs128.is_some(),
            "qmm_na_fused_tiled_u8_gs128",
        ),
        (
            4_usize,
            64_usize,
            17_usize,
            2048_usize,
            2048_usize,
            qmm_na_fused_tiled_u4_enabled() && executor.na_gemm_coop_qb_tiled_u4.is_some(),
            "qmm_na_fused_tiled_u4_gs64",
        ),
    ];
    for (bits, group_size, batch, in_dim, out_dim, available, profile_kind) in cases {
        if !available {
            eprintln!("skip: coop qb tiled u{bits} gs{group_size} indisponible (macOS < 26 ?)");
            continue;
        }
        let weight = if bits == 4 {
            test_affine_varied(out_dim, in_dim)?
        } else {
            test_affine_varied_u8_group(out_dim, in_dim, group_size)?
        };
        let buffers = executor.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(weight.clone()),
            "encode_na_fused_tiled_buffers",
        )?;
        let mut lhs = Vec::with_capacity(batch * in_dim);
        for row in 0..batch {
            lhs.extend_from_slice(&varied_row(in_dim, 91 + row));
        }
        let lhs_buf = executor.upload_f32_buffer(&lhs, "encode_na_fused_tiled_lhs")?;
        let out_buf = executor.uncached_f32_buffer(batch * out_dim, "encode_na_fused_tiled_out")?;
        let reference = qmm_na_qb_reference(&weight, &lhs, batch)?;
        let profile_key =
            DispatchProfileShape::matmul(profile_kind, batch, in_dim, out_dim, group_size, bits);
        let before_profile = decode_profile_dispatch_shapes_snapshot()
            .get(&profile_key)
            .copied()
            .unwrap_or_default();

        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let actual_out = executor.encode_matmul_weight_buffers(
            encoder, &lhs_buf, batch, in_dim, &buffers, &out_buf, false,
        )?;
        assert_eq!(actual_out, out_dim);
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;

        let actual = read_f32_buffer(&out_buf, batch * out_dim)?;
        // The u4 NA passes the byte-identical greedy oracle; this test stays a numerical
        // smoke test of the tensor-core dispatch, whose bf16 order diverges from the CPU.
        let eps = if bits == 4 { 3.0e-1 } else { 5.0e-2 };
        assert_close_eps(&actual, &reference, eps);
        if matches!(
            crate::runtime_flags::env_var("SARAGOSSA_RUST_DECODE_PROFILE").as_deref(),
            Some("1" | "true" | "on" | "yes")
        ) && matches!(
            crate::runtime_flags::env_var("SARAGOSSA_RUST_DECODE_PROFILE_SITES").as_deref(),
            Some("1" | "true" | "on" | "yes")
        ) {
            let after_profile = decode_profile_dispatch_shapes_snapshot()
                .get(&profile_key)
                .copied()
                .unwrap_or_default();
            assert!(
                after_profile > before_profile,
                "fused-tiled dispatch missing for u{bits} gs{group_size}: {profile_kind}"
            );
        }
    }
    Ok(())
}

#[test]
fn qmm_na_fused_tiled_u4_accepts_dense_and_rejects_shared_shapes() {
    let eligible = |batch, in_dim, out_dim, min_dim| {
        can_use_qmm_na_fused_tiled_u4_buffers(
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            FAST_QMV_BITS,
            min_dim,
        )
    };
    let default = QMM_NA_U4_DEFAULT_MIN_DIM;
    // Measured width threshold (qmm_na_min_batch, default 32): 33 rows pass, 31 do not.
    assert!(eligible(33, 2048, 2048, default));
    assert!(!eligible(31, 2048, 2048, default));
    // Default floor (Qwen, Gemma): small projections stay on qmv.
    assert!(!eligible(33, 2048, 512, default));
    assert!(!eligible(33, 512, 2048, default));
    assert!(!eligible(33, 2048, 1024, default));
    assert!(!eligible(33, 1024, 2048, default));
    // Flint floor: shared expert 2048↔1024 and k/v 2048→512 go to NA,
    // the minimum width and the floor itself still apply.
    let flint = QMM_NA_U4_FLINT_MIN_DIM;
    assert!(eligible(33, 2048, 512, flint));
    assert!(eligible(33, 2048, 1024, flint));
    assert!(eligible(33, 1024, 2048, flint));
    assert!(!eligible(31, 2048, 512, flint));
    assert!(!eligible(33, 2048, 448, flint));
}

/// Round-to-nearest unit of bf16: 8 mantissa bits, so
/// u = 2⁻⁸. Edge case: 1 + 2⁻⁸ falls on a tie and rounds to 1, with a
/// relative error of 1/257, above 2⁻⁹ but below 2⁻⁸.
const BF16_UNIT_ROUNDOFF: f32 = 1.0 / 256.0;

#[test]
fn bf16_unit_roundoff_covers_halfway_case() {
    let x = 1.0_f32 + BF16_UNIT_ROUNDOFF;
    let rounded = bf16_round(x);
    assert_eq!(rounded, 1.0);
    let rel = (x - rounded).abs() / x;
    assert!(
        rel > 2.0_f32.powi(-9) && rel <= BF16_UNIT_ROUNDOFF,
        "error {rel}"
    );
}

/// Computes `lhs · deq(W)ᵀ` without bf16 rounding, accumulated in f64, and `Σ|x·w|`
/// per output: pure f32 reference of the u4 NA GEMM bounds.
fn qmm_u4_f64_reference(
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (out_dim, in_dim) = (weight.shape()[0], weight.shape()[1]);
    let scales = weight.scales_f32();
    let biases = weight.biases_f32();
    let packed = weight.packed_data();
    let (packed_cols, groups) = (in_dim / 8, in_dim / 64);
    let mut dot = vec![0.0_f64; batch * out_dim];
    let mut abs_dot = vec![0.0_f64; batch * out_dim];
    for bb in 0..batch {
        for nn in 0..out_dim {
            for kk in 0..in_dim {
                let q = (packed[nn * packed_cols + kk / 8] >> ((kk % 8) * 4)) & 0xf;
                let g = nn * groups + kk / 64;
                let w = f64::from(q as f32 * scales.as_ref()[g] + biases.as_ref()[g]);
                let term = f64::from(lhs[bb * in_dim + kk]) * w;
                dot[bb * out_dim + nn] += term;
                abs_dot[bb * out_dim + nn] += term.abs();
            }
        }
    }
    (dot, abs_dot)
}

/// Flint shapes (shared expert 2048↔1024, k/v 2048→512) under the
/// flint floor: the tiled bf16×3 GEMM against the pure f32 reference. An
/// empirical guard, not an analytic bound: hi·hi + hi·lo + lo·hi leaves ~3u² of
/// representation error (u = 2⁻⁸) and the tensor-core f32 accumulation adds its own slack.
/// The 2048→2048 shape, above the floor, keeps the bf16 GEMM: stuck to its
/// oracle that rounds in bf16, and within `(2u + u²)·Σ|x·w|` of the
/// f32 reference.
#[test]
fn qmm_na_fused_tiled_u4_flint_shapes_x3_match_f32_reference() -> Result<()> {
    let Some(mut executor) = test_executor()? else {
        return Ok(());
    };
    if !qmm_na_fused_tiled_u4_enabled()
        || executor.na_gemm_coop_qb_tiled_u4.is_none()
        || executor.na_gemm_coop_qb_tiled_u4_x3.is_none()
    {
        eprintln!("skip: GEMM NA u4 indisponible (macOS < 26 ?)");
        return Ok(());
    }
    // 65 rows: one 64 tile and a partial tail.
    let batch = 65;
    let u = f64::from(BF16_UNIT_ROUNDOFF);
    let encode = |executor: &MetalExecutor,
                  in_dim: usize,
                  out_dim: usize,
                  buffers: &MetalLinearWeightBuffers,
                  lhs: &[f32]|
     -> Result<Vec<f32>> {
        let lhs_buf = executor.upload_f32_buffer(lhs, "flint_small_nax_lhs")?;
        let out_buf = executor.uncached_f32_buffer(batch * out_dim, "flint_small_nax_out")?;
        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        executor.encode_matmul_weight_buffers(
            encoder, &lhs_buf, batch, in_dim, buffers, &out_buf, false,
        )?;
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        read_f32_buffer(&out_buf, batch * out_dim)
    };
    let select = |executor: &MetalExecutor, in_dim: usize, out_dim: usize| {
        executor.select_resident_affine_matmul_kernel(
            batch,
            in_dim,
            out_dim,
            FAST_QMV_GROUP_SIZE,
            FAST_QMV_BITS,
            false,
        )
    };
    let shapes = [
        (2048_usize, 512_usize),
        (2048, 1024),
        (1024, 2048),
        (2048, 2048),
    ];
    for &(in_dim, out_dim) in &shapes[..3] {
        assert!(
            matches!(
                select(&executor, in_dim, out_dim),
                AffineMatmulKernel::FastQmvU4
            ),
            "default floor: {in_dim}→{out_dim} must stay on qmv"
        );
    }
    executor.enable_flint_small_nax_gemm();
    for (in_dim, out_dim) in shapes {
        let small = in_dim.min(out_dim) < QMM_NA_U4_DEFAULT_MIN_DIM;
        let weight = test_affine_varied(out_dim, in_dim)?;
        let buffers = executor.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(weight.clone()),
            "flint_small_nax_weight",
        )?;
        let mut lhs = Vec::with_capacity(batch * in_dim);
        for row in 0..batch {
            lhs.extend_from_slice(&varied_row(in_dim, 17 + row));
        }
        assert!(
            matches!(
                select(&executor, in_dim, out_dim),
                AffineMatmulKernel::QmmNaFusedTiledU4
            ),
            "{in_dim}→{out_dim} must go to the NA GEMM"
        );
        let nax = encode(&executor, in_dim, out_dim, &buffers, &lhs)?;
        let (exact, abs_dot) = qmm_u4_f64_reference(&weight, &lhs, batch);
        let qb = if small {
            None
        } else {
            Some(qmm_na_qb_reference(&weight, &lhs, batch)?)
        };
        let mut worst = 0.0_f64;
        for idx in 0..batch * out_dim {
            // `f64::max` ignores a NaN: a non-finite output would otherwise pass.
            assert!(
                nax[idx].is_finite(),
                "{in_dim}→{out_dim} [{idx}] : sortie non finie {}",
                nax[idx]
            );
            let rel = (f64::from(nax[idx]) - exact[idx]).abs() / abs_dot[idx].max(1e-30);
            worst = worst.max(rel);
            if let Some(qb) = &qb {
                // f32 slack: `in_dim · ε` on Σ|x·w| (naive summation bound).
                let accum = in_dim as f64 * f64::from(f32::EPSILON) * abs_dot[idx];
                assert!(
                    f64::from((nax[idx] - qb[idx]).abs()) <= accum,
                    "{in_dim}→{out_dim} [{idx}]: error against the bf16 oracle > {accum}"
                );
            }
        }
        let budget = if small { 1e-5 } else { 2.0 * u + u * u + 1e-6 };
        eprintln!(
            "flint NAX {in_dim}→{out_dim} ({}): max relative error {worst:.3e}, budget {budget:.3e}",
            if small { "x3" } else { "bf16" }
        );
        assert!(
            worst <= budget,
            "{in_dim}→{out_dim}: relative error {worst:.3e} > {budget:.3e}"
        );
    }
    Ok(())
}

/// bf16×3 and bf16×4 kernels (lo·lo added) dispatched directly on the
/// small shapes of the 35B-A3B and of flint, against the pure f32 reference (f64).
/// Same empirical budget as the x3; the x4 must stay within it too.
#[test]
fn qmm_na_fused_tiled_u4_x4_matches_f32_reference() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (Some(x3), Some(x4)) = (
        executor.na_gemm_coop_qb_tiled_u4_x3.as_ref(),
        executor.na_gemm_coop_qb_tiled_u4_x4.as_ref(),
    ) else {
        eprintln!("skip: GEMM NA u4 indisponible (macOS < 26 ?)");
        return Ok(());
    };
    let batch = 65;
    for (in_dim, out_dim) in [(2048_usize, 512_usize), (2048, 1024), (1024, 2048)] {
        let weight = test_affine_varied(out_dim, in_dim)?;
        let MetalLinearWeightBuffers::AffineQuantized {
            packed,
            packed_offset,
            scales,
            scales_offset,
            biases,
            biases_offset,
            ..
        } = executor.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(weight.clone()),
            "x4_weight",
        )?
        else {
            panic!("affine weight expected");
        };
        let mut lhs = Vec::with_capacity(batch * in_dim);
        for row in 0..batch {
            lhs.extend_from_slice(&varied_row(in_dim, 17 + row));
        }
        let lhs_buf = executor.upload_f32_buffer(&lhs, "x4_lhs")?;
        let (exact, abs_dot) = qmm_u4_f64_reference(&weight, &lhs, batch);
        for (name, pso) in [("x3", x3), ("x4", x4)] {
            let out_buf = executor.uncached_f32_buffer(batch * out_dim, "x4_out")?;
            let command_buffer = executor.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            executor.dispatch_affine_qmm_na_fused_tiled_u4(
                encoder,
                pso,
                &lhs_buf,
                &packed,
                packed_offset,
                &scales,
                scales_offset,
                &biases,
                biases_offset,
                &out_buf,
                batch,
                in_dim,
                out_dim,
                "x4_test",
                "x4_test",
                4,
            )?;
            encoder.end_encoding();
            commit_and_wait(command_buffer)?;
            let out = read_f32_buffer(&out_buf, batch * out_dim)?;
            let mut worst = 0.0_f64;
            for idx in 0..batch * out_dim {
                assert!(
                    out[idx].is_finite(),
                    "{name} {in_dim}→{out_dim} [{idx}] non fini"
                );
                let rel = (f64::from(out[idx]) - exact[idx]).abs() / abs_dot[idx].max(1e-30);
                worst = worst.max(rel);
            }
            eprintln!("{name} {in_dim}→{out_dim}: max relative error {worst:.3e}");
            assert!(
                worst <= 1e-5,
                "{name} {in_dim}→{out_dim} : {worst:.3e} > 1e-5"
            );
        }
    }
    Ok(())
}

/// k/v of a dense Qwen 5120→1024 opened by weight identity: only the
/// registered weight goes to the bf16×3 NA GEMM through the owned selector (path of the
/// target prefill), and its output sticks to the pure f32 reference (f64), finite
/// everywhere. An unregistered weight of the same shape (MTP head) and the same
/// buffers through the resident path (DFlash drafter) keep the qmv.
#[test]
fn qmm_na_fused_tiled_u4_qwen_kv_x3_matches_f32_reference() -> Result<()> {
    let Some(mut executor) = test_executor()? else {
        return Ok(());
    };
    if !qmm_na_fused_tiled_u4_enabled() || executor.na_gemm_coop_qb_tiled_u4_x3.is_none() {
        eprintln!("skip: GEMM NA u4 x3 indisponible (macOS < 26 ?)");
        return Ok(());
    }
    // 65 rows: one 64 tile and a partial tail.
    let (batch, in_dim, out_dim) = (65_usize, 5120_usize, 1024_usize);
    let target = test_affine_varied(out_dim, in_dim)?;
    let other = test_affine_varied(out_dim, in_dim)?;
    let is_na = |kernel| matches!(kernel, AffineMatmulKernel::QmmNaFusedTiledU4);
    assert!(!is_na(executor.select_owned_affine_matmul_kernel(
        batch, in_dim, &target, false
    )));
    executor.allow_qmm_na_u4_x3_weight(&target);
    assert!(is_na(executor.select_owned_affine_matmul_kernel(
        batch, in_dim, &target, false
    )));
    let mut lhs = Vec::with_capacity(batch * in_dim);
    for row in 0..batch {
        lhs.extend_from_slice(&varied_row(in_dim, 29 + row));
    }
    let lhs_buf = executor.upload_f32_buffer(&lhs, "qwen_kv_x3_lhs")?;
    let out_buf = executor.uncached_f32_buffer(batch * out_dim, "qwen_kv_x3_out")?;
    // Encodes then returns (output, x3 dispatches); `resident` forces the
    // buffer path, the one used by the DFlash drafter.
    let run = |weight: &AffineQuantizedTensor, resident: bool| -> Result<(Vec<f32>, usize)> {
        let linear = LinearWeight::AffineQuantized(weight.clone());
        let before = crate::metal_backend::qmm_na_u4_x3_dispatches_for_test();
        let command_buffer = executor.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let mut owned = Vec::new();
        if resident {
            let buffers = executor.resolve_linear_weight_buffers(&linear, "qwen_kv_x3_weight")?;
            executor.encode_matmul_weight_buffers(
                encoder, &lhs_buf, batch, in_dim, &buffers, &out_buf, false,
            )?;
        } else {
            executor.encode_matmul_weight(
                encoder, &mut owned, &lhs_buf, batch, in_dim, &linear, &out_buf,
            )?;
        }
        encoder.end_encoding();
        commit_and_wait(command_buffer)?;
        let dispatched = crate::metal_backend::qmm_na_u4_x3_dispatches_for_test() - before;
        Ok((read_f32_buffer(&out_buf, batch * out_dim)?, dispatched))
    };
    assert_eq!(run(&other, false)?.1, 0, "unregistered weight (MTP) at x3");
    assert_eq!(run(&target, true)?.1, 0, "resident path (DFlash) at x3");
    let (nax, dispatched) = run(&target, false)?;
    assert_eq!(dispatched, 1, "the bf16×3 must serve the registered weight");
    let (exact, abs_dot) = qmm_u4_f64_reference(&target, &lhs, batch);
    let mut worst = 0.0_f64;
    for idx in 0..batch * out_dim {
        // `f64::max` ignores a NaN: a non-finite output would otherwise pass.
        assert!(
            nax[idx].is_finite(),
            "[{idx}] : sortie non finie {}",
            nax[idx]
        );
        let rel = (f64::from(nax[idx]) - exact[idx]).abs() / abs_dot[idx].max(1e-30);
        worst = worst.max(rel);
    }
    // Same empirical guard as the flint shapes (≈3u² of representation,
    // plus the f32 accumulation slack at K = 5120).
    let budget = 1e-5;
    eprintln!(
        "Qwen k/v NAX x3 {in_dim}→{out_dim}: max relative error {worst:.3e}, budget {budget:.3e}"
    );
    assert!(worst <= budget, "relative error {worst:.3e} > {budget:.3e}");
    Ok(())
}

/// Negative matrix of the per-weight authorization, on both selectors:
/// u6, u4 gs128, small batch, shape above the floor and unregistered weight
/// never take the NA GEMM; the resident path ignores
/// the authorization.
#[test]
fn qmm_na_u4_x3_weight_allowance_rejects_other_cases() -> Result<()> {
    let Some(mut executor) = test_executor()? else {
        return Ok(());
    };
    if !qmm_na_fused_tiled_u4_enabled() || executor.na_gemm_coop_qb_tiled_u4_x3.is_none() {
        eprintln!("skip: GEMM NA u4 x3 indisponible (macOS < 26 ?)");
        return Ok(());
    }
    let is_na = |kernel| {
        matches!(
            kernel,
            AffineMatmulKernel::QmmNaFusedTiledU4 | AffineMatmulKernel::QmmNaFusedTiledU4Align64
        )
    };
    let (in_dim, out_dim) = (5120_usize, 1024_usize);
    let kv = test_affine_varied(out_dim, in_dim)?;
    let u6 = test_affine_varied_u6(out_dim, in_dim)?;
    let gs128 = test_affine_varied_group(out_dim, in_dim, 128)?;
    // Shape above the floor: refused at registration, its
    // eligibility stays that of the default bf16 GEMM.
    let large = test_affine_varied(2048, 2048)?;
    let unregistered = test_affine_varied(out_dim, in_dim)?;
    for weight in [&kv, &u6, &gs128, &large] {
        executor.allow_qmm_na_u4_x3_weight(weight);
    }
    assert_eq!(executor.qmm_na_u4_x3_weights, vec![kv.weight_id()]);
    for (label, weight) in [
        ("u6", &u6),
        ("gs128", &gs128),
        ("unregistered", &unregistered),
    ] {
        assert!(
            !is_na(executor.select_owned_affine_matmul_kernel(65, in_dim, weight, false)),
            "owned {label} on the NA GEMM"
        );
    }
    // Small batch, under the NA width threshold.
    assert!(!is_na(
        executor.select_owned_affine_matmul_kernel(31, in_dim, &kv, false)
    ));
    assert!(is_na(
        executor.select_owned_affine_matmul_kernel(33, in_dim, &kv, false)
    ));
    for (batch, bits, group_size) in [(65, 4, 64), (65, 6, 64), (65, 4, 128), (31, 4, 64)] {
        assert!(
            !is_na(executor.select_resident_affine_matmul_kernel(
                batch, in_dim, out_dim, group_size, bits, false,
            )),
            "resident {batch}×{in_dim}→{out_dim} u{bits} gs{group_size} on the NA GEMM"
        );
    }
    Ok(())
}

#[test]
fn affine_qmv_one_u8_gs64_matches_cpu_on_shared_gate_shape() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let batch = 2_usize;
    let in_dim = 2048_usize;
    let out_dim = 1_usize;
    let weight = test_affine_varied_u8_group(out_dim, in_dim, 64)?;
    let mut lhs = varied_row(in_dim, 41);
    lhs.extend_from_slice(&varied_row(in_dim, 43));
    let input = Tensor::from_vec(vec![batch, in_dim], lhs.clone())?;
    let cpu = weight.matmul_rhs_t(&input)?;
    let lhs_buf = executor.upload_f32_buffer(&lhs, "qmv_one_u8_lhs")?;
    let packed = executor.buffer_from_slice(weight.packed_data(), "qmv_one_u8_packed")?;
    let scales =
        executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), "qmv_one_u8_scales")?;
    let biases =
        executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), "qmv_one_u8_biases")?;
    let out_buf = executor.uncached_f32_buffer(batch * out_dim, "qmv_one_u8_out")?;
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(format!(
            "qmv_one packed_shape expected rank 2, got {:?}",
            weight.packed_shape()
        )));
    };
    let dims = [
        out_dim as u32,
        in_dim as u32,
        *packed_cols as u32,
        (in_dim / 64) as u32,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&executor.affine_qmv_one_fast_u8_gs64_f32);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&packed), 0);
    encoder.set_buffer(2, Some(&scales), 0);
    encoder.set_buffer(3, Some(&biases), 0);
    encoder.set_buffer(4, Some(&out_buf), 0);
    encoder.set_bytes(5, 16, dims.as_ptr().cast());
    encoder.dispatch_thread_groups(MTLSize::new(batch as u64, 1, 1), MTLSize::new(32, 1, 1));
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let gpu = read_f32_buffer(&out_buf, batch * out_dim)?;
    assert_close_eps(&gpu, cpu.data(), 1.0e-4);
    Ok(())
}

/// Deterministic affine 4-bit gs64 with VARIED scales/biases (bf16-rounded like
/// the GPU buffers); `test_affine` (constant scale, zero bias) would cancel the
/// `sum * bias` term and hide an accumulation divergence.
fn test_affine_varied(out_dim: usize, in_dim: usize) -> Result<AffineQuantizedTensor> {
    test_affine_varied_group(out_dim, in_dim, 64)
}

/// Deterministic affine 4-bit with varied scales/biases, groups of `group_size`.
fn test_affine_varied_group(
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
) -> Result<AffineQuantizedTensor> {
    let bits = 4;
    let values_per_word = 32 / bits;
    let packed_cols = in_dim / values_per_word;
    let groups = in_dim / group_size;
    let mut packed = Vec::with_capacity(out_dim * packed_cols);
    for row in 0..out_dim {
        for word in 0..packed_cols {
            let mut lanes = [0_u32; 8];
            for (lane, value) in lanes.iter_mut().enumerate() {
                *value = ((row * 7 + word * 3 + lane) % 16) as u32;
            }
            packed.push(pack_lanes(&lanes, bits));
        }
    }
    let scales = Tensor::from_vec(
        vec![out_dim, groups],
        (0..out_dim * groups)
            .map(|i| bf16_round(0.002 + 0.000_1 * ((i % 7) as f32)))
            .collect(),
    )?;
    let biases = Tensor::from_vec(
        vec![out_dim, groups],
        (0..out_dim * groups)
            .map(|i| bf16_round(-0.01 + 0.000_5 * ((i % 11) as f32)))
            .collect(),
    )?;
    AffineQuantizedTensor::new(
        &[out_dim, packed_cols],
        packed,
        scales,
        biases,
        group_size,
        bits,
    )
}

/// Deterministic affine 8-bit gs64 with varied scales/biases (DWQ weights:
/// attention/LA/lm_head of the prod 35B are 8-bit).
fn test_affine_varied_u8(out_dim: usize, in_dim: usize) -> Result<AffineQuantizedTensor> {
    test_affine_varied_u8_group(out_dim, in_dim, 64)
}

fn test_affine_varied_u8_group(
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
) -> Result<AffineQuantizedTensor> {
    let bits = 8;
    let values_per_word = 32 / bits;
    let packed_cols = in_dim / values_per_word;
    let groups = in_dim / group_size;
    let mut packed = Vec::with_capacity(out_dim * packed_cols);
    for row in 0..out_dim {
        for word in 0..packed_cols {
            let mut value = 0_u32;
            for lane in 0..values_per_word {
                value |= (((row * 7 + word * 3 + lane) % 251) as u32) << (lane * bits);
            }
            packed.push(value);
        }
    }
    let scales = Tensor::from_vec(
        vec![out_dim, groups],
        (0..out_dim * groups)
            .map(|i| bf16_round(0.001 + 0.000_05 * ((i % 13) as f32)))
            .collect(),
    )?;
    let biases = Tensor::from_vec(
        vec![out_dim, groups],
        (0..out_dim * groups)
            .map(|i| bf16_round(-0.08 + 0.001 * ((i % 19) as f32)))
            .collect(),
    )?;
    AffineQuantizedTensor::new(
        &[out_dim, packed_cols],
        packed,
        scales,
        biases,
        group_size,
        bits,
    )
}

fn test_affine_mlx_u2(out_dim: usize, in_dim: usize) -> Result<AffineQuantizedTensor> {
    let bits = 2;
    let values_per_word = 32 / bits;
    let packed_cols = in_dim / values_per_word;
    let groups = in_dim / 64;
    let mut packed = Vec::with_capacity(out_dim * packed_cols);
    for row in 0..out_dim {
        for word in 0..packed_cols {
            let mut value = 0_u32;
            for lane in 0..values_per_word {
                let col = word * values_per_word + lane;
                let q = ((row * 5 + col * 3 + col / 64) % 4) as u32;
                value |= q << (lane * bits);
            }
            packed.push(value);
        }
    }
    let scales = Tensor::from_vec(vec![out_dim, groups], vec![1.0; out_dim * groups])?;
    let biases = Tensor::from_vec(vec![out_dim, groups], vec![0.0; out_dim * groups])?;
    AffineQuantizedTensor::new(&[out_dim, packed_cols], packed, scales, biases, 64, bits)
}

fn test_affine_mlx_u3(out_dim: usize, in_dim: usize) -> Result<AffineQuantizedTensor> {
    let bits = 3;
    let packed_cols = in_dim * bits / 32;
    let groups = in_dim / 64;
    let mut packed = vec![0_u32; out_dim * packed_cols];
    for row in 0..out_dim {
        for col in 0..in_dim {
            let q = ((row * 5 + col * 3 + col / 64) % 8) as u32;
            let bit_offset = col * bits;
            let word_col = bit_offset / 32;
            let shift = bit_offset % 32;
            let row_word = row * packed_cols + word_col;
            packed[row_word] |= q << shift;
            if shift + bits > 32 {
                packed[row_word + 1] |= q >> (32 - shift);
            }
        }
    }
    let scales = Tensor::from_vec(vec![out_dim, groups], vec![1.0; out_dim * groups])?;
    let biases = Tensor::from_vec(vec![out_dim, groups], vec![0.0; out_dim * groups])?;
    AffineQuantizedTensor::new(&[out_dim, packed_cols], packed, scales, biases, 64, bits)
}

fn test_affine_varied_u6(out_dim: usize, in_dim: usize) -> Result<AffineQuantizedTensor> {
    let bits = 6;
    let packed_cols = in_dim * bits / 32;
    let groups = in_dim / 64;
    let mut packed = vec![0_u32; out_dim * packed_cols];
    for row in 0..out_dim {
        for col in 0..in_dim {
            let q = ((row * 11 + col * 7 + (col / 64) * 13) % 64) as u32;
            let bit_offset = col * bits;
            let word_col = bit_offset / 32;
            let shift = bit_offset - word_col * 32;
            let row_word = row * packed_cols + word_col;
            packed[row_word] |= q << shift;
            if shift + bits > 32 && word_col + 1 < packed_cols {
                packed[row_word + 1] |= q >> (32 - shift);
            }
        }
    }
    let scales = Tensor::from_vec(
        vec![out_dim, groups],
        (0..out_dim * groups)
            .map(|i| bf16_round(0.000_7 + 0.000_03 * ((i % 17) as f32)))
            .collect(),
    )?;
    let biases = Tensor::from_vec(
        vec![out_dim, groups],
        (0..out_dim * groups)
            .map(|i| bf16_round(-0.035 + 0.000_4 * ((i % 23) as f32)))
            .collect(),
    )?;
    AffineQuantizedTensor::new(&[out_dim, packed_cols], packed, scales, biases, 64, bits)
}

/// Deterministic varied activation row (non-trivial signed values).
/// Numerical equality with a TIGHT tolerance, relative to the VECTOR SCALE, to
/// compare the fast path with the generic/split path: their floating-point
/// accumulation orders differ (`scale·Σ(x·c)` per gs64 group vs
/// sequential `Σ(scale·x·c)`) → bit-for-bit equality is structurally
/// unreachable, as for the prod u4 gathers. A per-element tolerance
/// would be trapped by catastrophic cancellation (a dot product near 0 has
/// an unbounded RELATIVE error while the absolute error stays ~1 ulp of
/// the scale of the partial sums). The u3 unpacking/indexing, however, stays
/// tested bit-exact (`…dequantizes_like_cpu_bit_exact`): a u3 code error
/// would shift by a factor ≥ 1/7 ≈ 0.14, invisible at 1e-5 of scale, glaring
/// in the bit-exact unpacking test.
fn assert_all_close_scaled(actual: &[f32], expected: &[f32], context: &str) {
    let scale = expected
        .iter()
        .fold(0.0f32, |acc, value| acc.max(value.abs()))
        .max(1e-6);
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= 1e-5 * scale,
            "{context} index={index}: {a} vs {e} (diff {diff:e}, scale {scale:e})"
        );
    }
}

fn varied_row(in_dim: usize, variant: usize) -> Vec<f32> {
    (0..in_dim)
        .map(|i| ((((i * 37 + variant * 101) % 113) as f32) - 56.0) / 71.0)
        .collect()
}

fn generic_affine_reference(
    executor: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
    label: &'static str,
) -> Result<Vec<f32>> {
    let [out_dim, weight_in_dim] = weight.shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: weight expected rank 2, got {:?}",
            weight.shape()
        )));
    };
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: packed_shape expected rank 2, got {:?}",
            weight.packed_shape()
        )));
    };
    if lhs.len() != batch * *weight_in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible batch={batch} in_dim={}",
            lhs.len(),
            weight_in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let packed = executor.buffer_from_slice(weight.packed_data(), label)?;
    let scales = executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), label)?;
    let biases = executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), label)?;
    let out_buf = executor.uncached_f32_buffer(batch * *out_dim, label)?;
    let groups = *weight_in_dim / weight.group_size();
    let dims: [u32; 4] = [
        batch as u32,
        *out_dim as u32,
        *weight_in_dim as u32,
        *packed_cols as u32,
    ];
    let quant: [u32; 4] = [
        weight.group_size() as u32,
        weight.bits() as u32,
        groups as u32,
        0,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&executor.affine_matmul_rhs_t_u32_f32);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&packed), 0);
    encoder.set_buffer(2, Some(&scales), 0);
    encoder.set_buffer(3, Some(&biases), 0);
    encoder.set_buffer(4, Some(&out_buf), 0);
    encoder.set_bytes(5, 16, dims.as_ptr().cast());
    encoder.set_bytes(6, 16, quant.as_ptr().cast());
    let threads_per_group = executor
        .affine_matmul_rhs_t_u32_f32
        .thread_execution_width()
        .max(1);
    encoder.dispatch_thread_groups(
        MTLSize::new(*out_dim as u64, batch as u64, 1),
        MTLSize::new(threads_per_group, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, batch * *out_dim)
}

fn fast_qmv_u6_reference(
    executor: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
    label: &'static str,
) -> Result<Vec<f32>> {
    let [out_dim, weight_in_dim] = weight.shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: weight expected rank 2, got {:?}",
            weight.shape()
        )));
    };
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: packed_shape expected rank 2, got {:?}",
            weight.packed_shape()
        )));
    };
    if lhs.len() != batch * *weight_in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible batch={batch} in_dim={}",
            lhs.len(),
            weight_in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let packed = executor.buffer_from_slice(weight.packed_data(), label)?;
    let scales = executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), label)?;
    let biases = executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), label)?;
    let out_buf = executor.uncached_f32_buffer(batch * *out_dim, label)?;
    let groups = *weight_in_dim / weight.group_size();
    let dims: [u32; 4] = [
        *out_dim as u32,
        *weight_in_dim as u32,
        *packed_cols as u32,
        groups as u32,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let aligned = *out_dim % 8 == 0 && *weight_in_dim % 512 == 0;
    let pipeline = if aligned {
        &executor.affine_qmv_fast_aligned_u6_gs64_f32
    } else {
        &executor.affine_qmv_fast_u6_gs64_f32
    };
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&packed), 0);
    encoder.set_buffer(2, Some(&scales), 0);
    encoder.set_buffer(3, Some(&biases), 0);
    encoder.set_buffer(4, Some(&out_buf), 0);
    encoder.set_bytes(5, 16, dims.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(
            batch as u64,
            (*out_dim as u64).div_ceil(if aligned { 8 } else { 2 }),
            1,
        ),
        MTLSize::new(64, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, batch * *out_dim)
}

fn fast_qmv_u8_reference(
    executor: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
    label: &'static str,
) -> Result<Vec<f32>> {
    let [out_dim, weight_in_dim] = weight.shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: weight expected rank 2, got {:?}",
            weight.shape()
        )));
    };
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: packed_shape expected rank 2, got {:?}",
            weight.packed_shape()
        )));
    };
    if lhs.len() != batch * *weight_in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible batch={batch} in_dim={}",
            lhs.len(),
            weight_in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let packed = executor.buffer_from_slice(weight.packed_data(), label)?;
    let scales = executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), label)?;
    let biases = executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), label)?;
    let out_buf = executor.uncached_f32_buffer(batch * *out_dim, label)?;
    let groups = *weight_in_dim / weight.group_size();
    let dims: [u32; 4] = [
        *out_dim as u32,
        *weight_in_dim as u32,
        *packed_cols as u32,
        groups as u32,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let pipeline = match weight.group_size() {
        64 => &executor.affine_qmv_fast_aligned_u8_gs64_f32,
        128 => &executor.affine_qmv_fast_aligned_u8_gs128_f32,
        group_size => {
            return Err(InferError::Dimension(format!(
                "{label}: unsupported fast u8 group_size {group_size}"
            )));
        }
    };
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&packed), 0);
    encoder.set_buffer(2, Some(&scales), 0);
    encoder.set_buffer(3, Some(&biases), 0);
    encoder.set_buffer(4, Some(&out_buf), 0);
    encoder.set_bytes(5, 16, dims.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(batch as u64, (*out_dim as u64).div_ceil(8), 1),
        MTLSize::new(64, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, batch * *out_dim)
}

fn qmm_na_qb_reference(
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
) -> Result<Vec<f32>> {
    let [out_dim, in_dim] = weight.shape() else {
        return Err(InferError::Dimension(format!(
            "qmm na qb reference: weight expected rank 2, got {:?}",
            weight.shape()
        )));
    };
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(format!(
            "qmm na qb reference: packed_shape expected rank 2, got {:?}",
            weight.packed_shape()
        )));
    };
    if !matches!(weight.bits(), 4 | 8) {
        return Err(InferError::Dimension(format!(
            "qmm na qb reference expects bits=4 or bits=8, got {}",
            weight.bits()
        )));
    }
    if lhs.len() != batch * *in_dim {
        return Err(InferError::Dimension(format!(
            "qmm na qb reference: lhs len={} incompatible with batch={batch} in_dim={in_dim}",
            lhs.len()
        )));
    }
    let groups = *in_dim / weight.group_size();
    let bits = weight.bits();
    let values_per_word = 32 / bits;
    let mask = (1_u32 << bits) - 1;
    let mut out = vec![0.0f32; batch * *out_dim];
    for bb in 0..batch {
        for nn in 0..*out_dim {
            let mut acc = 0.0f32;
            for kk in 0..*in_dim {
                let word = weight.packed_data()[nn * *packed_cols + kk / values_per_word];
                let q = (word >> ((kk % values_per_word) * bits)) & mask;
                let group = kk / weight.group_size();
                let scale = bf16_round(weight.scales_f32().as_ref()[nn * groups + group]);
                let bias = bf16_round(weight.biases_f32().as_ref()[nn * groups + group]);
                let deq = bf16_round(q as f32 * scale + bias);
                acc += bf16_round(lhs[bb * *in_dim + kk]) * deq;
            }
            out[bb * *out_dim + nn] = acc;
        }
    }
    Ok(out)
}

#[allow(dead_code, reason = "raw oracle kept for qmm u8 diagnostics")]
struct RawAffineU8 {
    out_dim: usize,
    in_dim: usize,
    packed_cols: usize,
    groups: usize,
    packed: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

#[allow(dead_code, reason = "raw oracle kept for qmm u8 diagnostics")]
fn raw_affine_varied_u8(out_dim: usize, in_dim: usize) -> Result<RawAffineU8> {
    let values_per_word = 4_usize;
    let packed_cols = in_dim.div_ceil(values_per_word);
    let groups = in_dim.div_ceil(64);
    let mut packed = Vec::with_capacity(out_dim * packed_cols);
    for row in 0..out_dim {
        for word in 0..packed_cols {
            let mut value = 0_u32;
            for lane in 0..values_per_word {
                value |= (((row * 7 + word * 3 + lane) % 251) as u32) << (lane * 8);
            }
            packed.push(value);
        }
    }
    let scales = (0..out_dim * groups)
        .map(|i| bf16_round(0.001 + 0.000_05 * ((i % 13) as f32)))
        .collect();
    let biases = (0..out_dim * groups)
        .map(|i| bf16_round(-0.08 + 0.001 * ((i % 19) as f32)))
        .collect();
    Ok(RawAffineU8 {
        out_dim,
        in_dim,
        packed_cols,
        groups,
        packed,
        scales,
        biases,
    })
}

#[allow(dead_code, reason = "raw oracle kept for qmm u8 diagnostics")]
fn raw_qmm_u8_cpu(weight: &RawAffineU8, lhs: &[f32], batch: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; batch * weight.out_dim];
    for row in 0..batch {
        for out_col in 0..weight.out_dim {
            let mut acc = 0.0_f32;
            for k in 0..weight.in_dim {
                let word = weight.packed[out_col * weight.packed_cols + (k >> 2)];
                let q = ((word >> ((k & 3) * 8)) & 0xff) as f32;
                let group = k / 64;
                let affine = out_col * weight.groups + group;
                acc += lhs[row * weight.in_dim + k]
                    * (q * weight.scales[affine] + weight.biases[affine]);
            }
            out[row * weight.out_dim + out_col] = acc;
        }
    }
    out
}

fn fast_qmv_u8_tg128(
    executor: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
    label: &'static str,
) -> Result<Vec<f32>> {
    let [out_dim, weight_in_dim] = weight.shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: weight expected rank 2, got {:?}",
            weight.shape()
        )));
    };
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: packed_shape expected rank 2, got {:?}",
            weight.packed_shape()
        )));
    };
    if lhs.len() != batch * *weight_in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible batch={batch} in_dim={}",
            lhs.len(),
            weight_in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let packed = executor.buffer_from_slice(weight.packed_data(), label)?;
    let scales = executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), label)?;
    let biases = executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), label)?;
    let out_buf = executor.uncached_f32_buffer(batch * *out_dim, label)?;
    let groups = *weight_in_dim / weight.group_size();
    let dims: [u32; 4] = [
        *out_dim as u32,
        *weight_in_dim as u32,
        *packed_cols as u32,
        groups as u32,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let pipeline = match weight.group_size() {
        64 => &executor.affine_qmv_fast_aligned_u8_gs64_tg128_f32,
        128 => &executor.affine_qmv_fast_aligned_u8_gs128_tg128_f32,
        group_size => {
            return Err(InferError::Dimension(format!(
                "{label}: unsupported u8 tg128 group_size {group_size}"
            )));
        }
    };
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&packed), 0);
    encoder.set_buffer(2, Some(&scales), 0);
    encoder.set_buffer(3, Some(&biases), 0);
    encoder.set_buffer(4, Some(&out_buf), 0);
    encoder.set_bytes(5, 16, dims.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(batch as u64, (*out_dim as u64).div_ceil(16), 1),
        MTLSize::new(128, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, batch * *out_dim)
}

fn fast_qmv_u8_tg256(
    executor: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
    label: &'static str,
) -> Result<Vec<f32>> {
    let [out_dim, weight_in_dim] = weight.shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: weight expected rank 2, got {:?}",
            weight.shape()
        )));
    };
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: packed_shape expected rank 2, got {:?}",
            weight.packed_shape()
        )));
    };
    if lhs.len() != batch * *weight_in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible batch={batch} in_dim={}",
            lhs.len(),
            weight_in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let packed = executor.buffer_from_slice(weight.packed_data(), label)?;
    let scales = executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), label)?;
    let biases = executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), label)?;
    let out_buf = executor.uncached_f32_buffer(batch * *out_dim, label)?;
    let groups = *weight_in_dim / weight.group_size();
    let dims: [u32; 4] = [
        *out_dim as u32,
        *weight_in_dim as u32,
        *packed_cols as u32,
        groups as u32,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let pipeline = match weight.group_size() {
        64 => &executor.affine_qmv_fast_aligned_u8_gs64_tg256_f32,
        128 => &executor.affine_qmv_fast_aligned_u8_gs128_tg256_f32,
        group_size => {
            return Err(InferError::Dimension(format!(
                "{label}: unsupported u8 tg256 group_size {group_size}"
            )));
        }
    };
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&packed), 0);
    encoder.set_buffer(2, Some(&scales), 0);
    encoder.set_buffer(3, Some(&biases), 0);
    encoder.set_buffer(4, Some(&out_buf), 0);
    encoder.set_bytes(5, 16, dims.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(batch as u64, (*out_dim as u64).div_ceil(32), 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, batch * *out_dim)
}

fn fast_qmv_u8_dot4(
    executor: &MetalExecutor,
    weight: &AffineQuantizedTensor,
    lhs: &[f32],
    batch: usize,
    label: &'static str,
) -> Result<Vec<f32>> {
    let [out_dim, weight_in_dim] = weight.shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: weight expected rank 2, got {:?}",
            weight.shape()
        )));
    };
    let [_, packed_cols] = weight.packed_shape() else {
        return Err(InferError::Dimension(format!(
            "{label}: packed_shape expected rank 2, got {:?}",
            weight.packed_shape()
        )));
    };
    if lhs.len() != batch * *weight_in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible batch={batch} in_dim={}",
            lhs.len(),
            weight_in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let packed = executor.buffer_from_slice(weight.packed_data(), label)?;
    let scales = executor.buffer_from_f32_as_bf16(weight.scales_f32().as_ref(), label)?;
    let biases = executor.buffer_from_f32_as_bf16(weight.biases_f32().as_ref(), label)?;
    let out_buf = executor.uncached_f32_buffer(batch * *out_dim, label)?;
    let groups = *weight_in_dim / weight.group_size();
    let dims: [u32; 4] = [
        *out_dim as u32,
        *weight_in_dim as u32,
        *packed_cols as u32,
        groups as u32,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    let pipeline = match weight.group_size() {
        64 => &executor.affine_qmv_fast_aligned_u8_gs64_dot4_f32,
        128 => &executor.affine_qmv_fast_aligned_u8_gs128_dot4_f32,
        group_size => {
            return Err(InferError::Dimension(format!(
                "{label}: unsupported u8 dot4 group_size {group_size}"
            )));
        }
    };
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&packed), 0);
    encoder.set_buffer(2, Some(&scales), 0);
    encoder.set_buffer(3, Some(&biases), 0);
    encoder.set_buffer(4, Some(&out_buf), 0);
    encoder.set_bytes(5, 16, dims.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(batch as u64, (*out_dim as u64).div_ceil(8), 1),
        MTLSize::new(64, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, batch * *out_dim)
}

fn test_stacked_affine_varied_u8_group(
    executor: &MetalExecutor,
    experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
) -> Result<StackedAffineBuffers> {
    let mut packed = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut packed_cols = 0_usize;
    let mut groups = 0_usize;
    for expert in 0..experts {
        let affine = test_affine_varied_u8_group(out_dim, in_dim, group_size)?;
        let [_, affine_packed_cols] = affine.packed_shape() else {
            return Err(InferError::Dimension(format!(
                "stacked packed_shape expected rank 2, got {:?}",
                affine.packed_shape()
            )));
        };
        packed_cols = *affine_packed_cols;
        groups = in_dim / group_size;
        packed.extend_from_slice(affine.packed_data());
        scales.extend(
            affine
                .scales_f32()
                .iter()
                .map(|value| bf16_round(*value * (1.0 + 0.03 * expert as f32))),
        );
        biases.extend(
            affine
                .biases_f32()
                .iter()
                .map(|value| bf16_round(*value + 0.002 * expert as f32)),
        );
    }

    Ok(StackedAffineBuffers {
        packed: executor.buffer_from_slice(&packed, "stacked_u8_packed")?,
        packed_offset: 0,
        scales: executor.buffer_from_f32_as_bf16(&scales, "stacked_u8_scales")?,
        scales_offset: 0,
        biases: executor.buffer_from_f32_as_bf16(&biases, "stacked_u8_biases")?,
        biases_offset: 0,
        experts,
        out_dim,
        in_dim,
        packed_cols,
        group_size,
        bits: 8,
        groups,
    })
}

fn test_stacked_affine_varied_u3_group(
    executor: &MetalExecutor,
    experts: usize,
    out_dim: usize,
    in_dim: usize,
    variant: usize,
) -> Result<(StackedAffineBuffers, Vec<AffineQuantizedTensor>)> {
    let bits = FAST_QMV_U3_BITS;
    let group_size = FAST_QMV_GROUP_SIZE;
    let packed_cols = in_dim * bits / 32;
    let groups = in_dim / group_size;
    let mut stacked_packed = Vec::with_capacity(experts * out_dim * packed_cols);
    let mut stacked_scales = Vec::with_capacity(experts * out_dim * groups);
    let mut stacked_biases = Vec::with_capacity(experts * out_dim * groups);
    let mut affine_experts = Vec::with_capacity(experts);

    for expert in 0..experts {
        let mut packed = vec![0_u32; out_dim * packed_cols];
        for row in 0..out_dim {
            for col in 0..in_dim {
                let q = ((expert * 11 + row * 7 + col * 3 + col / 64 + variant) % 8) as u32;
                let bit_offset = col * bits;
                let word_col = bit_offset / 32;
                let shift = bit_offset % 32;
                let row_word = row * packed_cols + word_col;
                packed[row_word] |= q << shift;
                if shift + bits > 32 {
                    packed[row_word + 1] |= q >> (32 - shift);
                }
            }
        }
        let scales = (0..out_dim * groups)
            .map(|index| bf16_round(0.0018 + 0.000_04 * ((expert + index + variant) % 17) as f32))
            .collect::<Vec<_>>();
        let biases = (0..out_dim * groups)
            .map(|index| {
                bf16_round(-0.018 + 0.000_5 * ((expert * 3 + index + variant) % 23) as f32)
            })
            .collect::<Vec<_>>();
        stacked_packed.extend_from_slice(&packed);
        stacked_scales.extend_from_slice(&scales);
        stacked_biases.extend_from_slice(&biases);
        affine_experts.push(AffineQuantizedTensor::new(
            &[out_dim, packed_cols],
            packed,
            Tensor::from_vec(vec![out_dim, groups], scales)?,
            Tensor::from_vec(vec![out_dim, groups], biases)?,
            group_size,
            bits,
        )?);
    }

    let stacked = StackedAffineBuffers {
        packed: executor.buffer_from_slice(&stacked_packed, "stacked_u3_packed")?,
        packed_offset: 0,
        scales: executor.buffer_from_f32_as_bf16(&stacked_scales, "stacked_u3_scales")?,
        scales_offset: 0,
        biases: executor.buffer_from_f32_as_bf16(&stacked_biases, "stacked_u3_biases")?,
        biases_offset: 0,
        experts,
        out_dim,
        in_dim,
        packed_cols,
        group_size,
        bits,
        groups,
    };
    Ok((stacked, affine_experts))
}

fn test_stacked_affine_varied_u4_group(
    executor: &MetalExecutor,
    experts: usize,
    out_dim: usize,
    in_dim: usize,
    variant: usize,
) -> Result<StackedAffineBuffers> {
    let bits = FAST_QMV_BITS;
    let group_size = FAST_QMV_GROUP_SIZE;
    let values_per_word = 32 / bits;
    let packed_cols = in_dim / values_per_word;
    let groups = in_dim / group_size;
    let mut packed = Vec::with_capacity(experts * out_dim * packed_cols);
    let mut scales = Vec::with_capacity(experts * out_dim * groups);
    let mut biases = Vec::with_capacity(experts * out_dim * groups);

    for expert in 0..experts {
        for row in 0..out_dim {
            for word in 0..packed_cols {
                let mut lanes = [0_u32; 8];
                for (lane, value) in lanes.iter_mut().enumerate() {
                    *value = ((expert * 11 + row * 7 + word * 3 + lane * 5 + variant) % 16) as u32;
                }
                packed.push(pack_lanes(&lanes, bits));
            }
            for group in 0..groups {
                scales.push(bf16_round(
                    0.0018 + 0.000_04 * ((expert + row + group + variant) % 17) as f32,
                ));
                biases.push(bf16_round(
                    -0.018 + 0.000_5 * ((expert * 3 + row + group + variant) % 23) as f32,
                ));
            }
        }
    }

    Ok(StackedAffineBuffers {
        packed: executor.buffer_from_slice(&packed, "stacked_u4_packed")?,
        packed_offset: 0,
        scales: executor.buffer_from_f32_as_bf16(&scales, "stacked_u4_scales")?,
        scales_offset: 0,
        biases: executor.buffer_from_f32_as_bf16(&biases, "stacked_u4_biases")?,
        biases_offset: 0,
        experts,
        out_dim,
        in_dim,
        packed_cols,
        group_size,
        bits,
        groups,
    })
}

#[derive(Clone, Copy)]
enum GatherQmvU8Route {
    Tg64,
    Tg128,
    Tg256,
}

#[derive(Clone, Copy)]
enum GatherQmvU3Route {
    Full,
    Tail,
}

fn gather_qmv_u3_values(
    executor: &MetalExecutor,
    weight: &StackedAffineBuffers,
    lhs: &[f32],
    lhs_rows: usize,
    indices: &[u32],
    route: GatherQmvU3Route,
    label: &'static str,
) -> Result<Vec<f32>> {
    let topk = indices.len();
    if lhs.len() != lhs_rows * weight.in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible lhs_rows={lhs_rows} in_dim={}",
            lhs.len(),
            weight.in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let indices_buf = executor.upload_u32_buffer(indices, label)?;
    let out_buf = executor.uncached_f32_buffer(topk * weight.out_dim, label)?;
    let dims = [
        topk as u32,
        weight.out_dim as u32,
        weight.in_dim as u32,
        weight.packed_cols as u32,
    ];
    let quant = [
        weight.group_size as u32,
        weight.bits as u32,
        weight.groups as u32,
        lhs_rows as u32,
    ];
    let pipeline = match route {
        GatherQmvU3Route::Full => &executor.affine_gather_qmv_fast_u3_gs64_f32,
        GatherQmvU3Route::Tail => &executor.affine_gather_qmv_tail_u3_gs64_f32,
    };

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&weight.packed), weight.packed_offset);
    encoder.set_buffer(2, Some(&weight.scales), weight.scales_offset);
    encoder.set_buffer(3, Some(&weight.biases), weight.biases_offset);
    encoder.set_buffer(4, Some(&indices_buf), 0);
    encoder.set_buffer(5, Some(&out_buf), 0);
    encoder.set_bytes(6, 16, dims.as_ptr().cast());
    encoder.set_bytes(7, 16, quant.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(topk as u64, (weight.out_dim as u64).div_ceil(8), 1),
        MTLSize::new(64, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, topk * weight.out_dim)
}

fn generic_gather_qmv_u3_values(
    executor: &MetalExecutor,
    weight: &StackedAffineBuffers,
    lhs: &[f32],
    lhs_rows: usize,
    indices: &[u32],
    label: &'static str,
) -> Result<Vec<f32>> {
    let topk = indices.len();
    if lhs.len() != lhs_rows * weight.in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible lhs_rows={lhs_rows} in_dim={}",
            lhs.len(),
            weight.in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let indices_buf = executor.upload_u32_buffer(indices, label)?;
    let out_buf = executor.uncached_f32_buffer(topk * weight.out_dim, label)?;
    let dims = [
        topk as u32,
        weight.out_dim as u32,
        weight.in_dim as u32,
        weight.packed_cols as u32,
    ];
    let quant = [
        weight.group_size as u32,
        weight.bits as u32,
        weight.groups as u32,
        lhs_rows as u32,
    ];

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&executor.affine_gather_matmul_rhs_t_u32_f32);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&weight.packed), weight.packed_offset);
    encoder.set_buffer(2, Some(&weight.scales), weight.scales_offset);
    encoder.set_buffer(3, Some(&weight.biases), weight.biases_offset);
    encoder.set_buffer(4, Some(&indices_buf), 0);
    encoder.set_buffer(5, Some(&out_buf), 0);
    encoder.set_bytes(6, 16, dims.as_ptr().cast());
    encoder.set_bytes(7, 16, quant.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(weight.out_dim as u64, topk as u64, 1),
        MTLSize::new(
            executor
                .affine_gather_matmul_rhs_t_u32_f32
                .thread_execution_width()
                .max(1),
            1,
            1,
        ),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, topk * weight.out_dim)
}

fn gather_qmv_u8_values(
    executor: &MetalExecutor,
    weight: &StackedAffineBuffers,
    lhs: &[f32],
    lhs_rows: usize,
    indices: &[u32],
    route: GatherQmvU8Route,
    label: &'static str,
) -> Result<Vec<f32>> {
    let topk = indices.len();
    if lhs.len() != lhs_rows * weight.in_dim {
        return Err(InferError::Dimension(format!(
            "{label}: lhs len={} incompatible lhs_rows={lhs_rows} in_dim={}",
            lhs.len(),
            weight.in_dim
        )));
    }
    let lhs_buf = executor.upload_f32_buffer(lhs, label)?;
    let indices_buf = executor.upload_u32_buffer(indices, label)?;
    let out_buf = executor.uncached_f32_buffer(topk * weight.out_dim, label)?;
    let dims = [
        topk as u32,
        weight.out_dim as u32,
        weight.in_dim as u32,
        weight.packed_cols as u32,
    ];
    let quant = [
        weight.group_size as u32,
        weight.bits as u32,
        weight.groups as u32,
        lhs_rows as u32,
    ];
    let pipeline = match (weight.group_size, route) {
        (64, GatherQmvU8Route::Tg64) => &executor.affine_gather_qmv_fast_u8_gs64_f32,
        (128, GatherQmvU8Route::Tg64) => &executor.affine_gather_qmv_fast_u8_gs128_f32,
        (64, GatherQmvU8Route::Tg128) => &executor.affine_gather_qmv_fast_u8_gs64_tg128_f32,
        (128, GatherQmvU8Route::Tg128) => &executor.affine_gather_qmv_fast_u8_gs128_tg128_f32,
        (64, GatherQmvU8Route::Tg256) => &executor.affine_gather_qmv_fast_u8_gs64_tg256_f32,
        (128, GatherQmvU8Route::Tg256) => &executor.affine_gather_qmv_fast_u8_gs128_tg256_f32,
        (group_size, _) => {
            return Err(InferError::Dimension(format!(
                "{label}: unsupported gather u8 group_size {group_size}"
            )));
        }
    };
    let (rows_per_threadgroup, threads_per_threadgroup) = match route {
        GatherQmvU8Route::Tg64 => (8, 64),
        GatherQmvU8Route::Tg128 => (16, 128),
        GatherQmvU8Route::Tg256 => (32, 256),
    };

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(0, Some(&lhs_buf), 0);
    encoder.set_buffer(1, Some(&weight.packed), 0);
    encoder.set_buffer(2, Some(&weight.scales), weight.scales_offset);
    encoder.set_buffer(3, Some(&weight.biases), weight.biases_offset);
    encoder.set_buffer(4, Some(&indices_buf), 0);
    encoder.set_buffer(5, Some(&out_buf), 0);
    encoder.set_bytes(6, 16, dims.as_ptr().cast());
    encoder.set_bytes(7, 16, quant.as_ptr().cast());
    encoder.dispatch_thread_groups(
        MTLSize::new(
            topk as u64,
            (weight.out_dim as u64).div_ceil(rows_per_threadgroup),
            1,
        ),
        MTLSize::new(threads_per_threadgroup, 1, 1),
    );
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    read_f32_buffer(&out_buf, topk * weight.out_dim)
}

fn assert_bits_equal(left: &[f32], right: &[f32], label: &str) {
    assert_eq!(left.len(), right.len(), "{label}: longueurs");
    for (idx, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert_bits_portable(*a, *b, &|| format!("{label}: bits differ at index {idx}"));
    }
}

/// Pairwise p2: `out = residual + W·x` must equal, bit for bit, aligned qmv u4 +
/// `weighted_sum_add_topk(score=1.0)`, and stay close to the CPU reference.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "strict Metal GPU: run explicitly with --ignored"]
fn qmv_u4_residual_matches_two_step_and_cpu() -> Result<()> {
    use crate::runtime_flags::pairwise::{Case, Guard};
    let Some(executor) = test_executor()? else {
        return Err(InferError::Metal(
            "no Metal device for strict p2 test".into(),
        ));
    };
    let _p2 = Guard::set(
        Case {
            p2: true,
            ..Case::default()
        },
        false,
    )?;
    let (in_dim, out_dim) = (1024_usize, 72_usize);
    let affine = test_affine_varied(out_dim, in_dim)?;
    let cpu = Linear::from_weight(LinearWeight::AffineQuantized(affine.clone()), None)?;
    let weight = executor.resolve_linear_weight_buffers(
        &LinearWeight::AffineQuantized(affine),
        "qmv_u4_residual_weight",
    )?;
    let x: Vec<f32> = (0..in_dim)
        .map(|i| ((i % 37) as f32 - 18.0) / 32.0)
        .collect();
    let residual: Vec<f32> = (0..out_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.375)
        .collect();
    let projected = cpu.forward(&Tensor::from_vec(vec![1, in_dim], x.clone())?)?;
    let reference: Vec<f32> = residual
        .iter()
        .zip(projected.data())
        .map(|(r, p)| r + p)
        .collect();

    let lhs = executor.upload_f32_buffer(&x, "qmv_u4_residual_lhs")?;
    let res = executor.upload_f32_buffer(&residual, "qmv_u4_residual_res")?;
    let score = executor.upload_f32_buffer(&[1.0], "qmv_u4_residual_score")?;
    let fused = executor.uncached_f32_buffer(out_dim, "qmv_u4_residual_fused")?;
    let down = executor.uncached_f32_buffer(out_dim, "qmv_u4_residual_down")?;
    let split = executor.uncached_f32_buffer(out_dim, "qmv_u4_residual_split")?;
    let mut owned = Vec::new();
    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    assert!(executor
        .encode_qmv_u4_residual_buffers(encoder, &lhs, &weight, &res, &fused, in_dim, out_dim)?);
    assert_eq!(
        executor.encode_matmul_weight_buffers(encoder, &lhs, 1, in_dim, &weight, &down, false)?,
        out_dim
    );
    executor.encode_weighted_sum_add_topk(
        encoder, &mut owned, &down, &score, &res, &split, 1, out_dim,
    )?;
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;

    let fused = read_f32_buffer(&fused, out_dim)?;
    let split = read_f32_buffer(&split, out_dim)?;
    let fused_bits: Vec<u32> = fused.iter().map(|v| v.to_bits()).collect();
    let split_bits: Vec<u32> = split.iter().map(|v| v.to_bits()).collect();
    assert_eq!(fused_bits, split_bits);
    assert_close_eps(&fused, &reference, 1.0e-3);
    Ok(())
}

/// Pairwise p2: ineligible dimensions/buffers → `Ok(false)` without encoding
/// (output untouched), and p2 OFF outside the harness even on an eligible shape.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "strict Metal GPU: run explicitly with --ignored"]
fn qmv_u4_residual_falls_back_without_mutation() -> Result<()> {
    use crate::runtime_flags::pairwise::{Case, Guard};
    let Some(executor) = test_executor()? else {
        return Err(InferError::Metal(
            "no Metal device for strict p2 test".into(),
        ));
    };
    let resolve = |out_dim: usize, in_dim: usize| {
        executor.resolve_linear_weight_buffers(
            &LinearWeight::AffineQuantized(test_affine_varied(out_dim, in_dim)?),
            "qmv_u4_residual_fallback_weight",
        )
    };
    let eligible = resolve(64, 512)?;
    let short_k = resolve(64, 64)?;
    let ragged_out = resolve(60, 512)?;
    let lhs = executor.upload_f32_buffer(&[0.5; 512], "qmv_u4_residual_fb_lhs")?;
    let res = executor.upload_f32_buffer(&[1.0; 64], "qmv_u4_residual_fb_res")?;
    let tiny_res = executor.upload_f32_buffer(&[1.0; 8], "qmv_u4_residual_fb_tiny")?;
    let sentinel = [-7.25_f32; 64];
    let out = executor.upload_f32_buffer(&sentinel, "qmv_u4_residual_fb_out")?;

    let command_buffer = executor.queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    assert!(
        !executor.encode_qmv_u4_residual_buffers(encoder, &lhs, &eligible, &res, &out, 512, 64)?
    );
    {
        let _p2 = Guard::set(
            Case {
                p2: true,
                ..Case::default()
            },
            false,
        )?;
        for (weight, in_dim, out_dim, residual) in [
            (&short_k, 64, 64, &res),
            (&ragged_out, 512, 60, &res),
            (&eligible, 512, 128, &res),
            (&eligible, 1024, 64, &res),
            (&eligible, 512, 64, &tiny_res),
        ] {
            assert!(!executor.encode_qmv_u4_residual_buffers(
                encoder, &lhs, weight, residual, &out, in_dim, out_dim,
            )?);
        }
    }
    encoder.end_encoding();
    commit_and_wait(command_buffer)?;
    assert_eq!(read_f32_buffer(&out, 64)?, sentinel);
    Ok(())
}

/// Row-wise sampler (head of the sampled DFlash verification): each
/// row, at its offset and with its state (repeated depths like tree
/// siblings), returns the token of the same sampler called alone on the same row, and
/// that of the CPU reference; the sentinel cells around stay untouched.
/// Replayed in a serial encoder and in a concurrent encoder under the
/// production barrier scope: the partial buffers reused between rows
/// hold only thanks to the barriers.
#[test]
fn sample_rows_with_states_match_isolated_and_cpu() -> Result<()> {
    let executor = match MetalExecutor::new() {
        Ok(executor) => executor,
        Err(InferError::Metal(message)) if message.contains("no Metal device") => return Ok(()),
        Err(error) => return Err(error),
    };
    let vocab = 300_usize;
    let depths = [0_usize, 1, 1, 2, 3, 3];
    let rows = depths.len();
    let logits: Vec<f32> = (0..rows * vocab)
        .map(|idx| {
            let (row, col) = (idx / vocab, idx % vocab);
            ((col * 37 + row * 11) % 101) as f32 * 0.05 - 2.0
        })
        .collect();
    const SENTINEL: u32 = u32::MAX;
    for softcap in [None, Some(0.0_f32), Some(-1.0), Some(0.75), Some(30.0)] {
        for (temperature, top_p, top_k) in [
            (0.7_f32, 1.0_f32, 0_usize),
            (0.7, 0.9, 20),
            (1.3, 0.5, 2),
            (0.7, 0.9, 1),
            (0.7, 1.0, 32),
        ] {
            for seed in [1_u64, 0xdead_beef] {
                let states: Vec<u64> = depths
                    .iter()
                    .map(|&depth| crate::sampling::rng_state_for_draw(seed, 5 + depth))
                    .collect();
                let logits_buffer = executor.upload_f32_buffer(&logits, "rows_test_logits")?;
                let index_buffer =
                    executor.upload_u32_buffer(&vec![SENTINEL; rows + 2], "rows_test_index")?;
                for concurrent in [false, true] {
                    let command_buffer = executor.queue.new_command_buffer();
                    let _barrier_guard = concurrent.then(install_dispatch_barrier_scope);
                    let encoder = if concurrent {
                        command_buffer.compute_command_encoder_with_dispatch_type(
                            metal::MTLDispatchType::Concurrent,
                        )
                    } else {
                        command_buffer.new_compute_command_encoder()
                    };
                    executor.encode_sample_rows_with_states(
                        encoder,
                        &logits_buffer,
                        vocab,
                        &index_buffer,
                        4,
                        (temperature, top_p, top_k),
                        &states,
                        softcap,
                    )?;
                    encoder.end_encoding();
                    commit_and_wait(command_buffer)?;
                    let out = read_u32_buffer(&index_buffer, rows + 2)?;
                    write_u32_buffer(&index_buffer, &vec![SENTINEL; rows + 2])?;
                    assert_eq!(out[0], SENTINEL);
                    assert_eq!(out[rows + 1], SENTINEL);
                    for (row, &state) in states.iter().enumerate() {
                        let line = &logits[row * vocab..(row + 1) * vocab];
                        let single_logits = executor.upload_f32_buffer(line, "rows_test_single")?;
                        let single_index = executor.new_u32_buffer(1, "rows_test_single_index")?;
                        let command_buffer = executor.queue.new_command_buffer();
                        let encoder = command_buffer.new_compute_command_encoder();
                        executor.encode_sample_topk_topp_with_offsets(
                            encoder,
                            &single_logits,
                            0,
                            &single_index,
                            0,
                            vocab,
                            top_k,
                            temperature,
                            top_p,
                            state,
                            softcap,
                        )?;
                        encoder.end_encoding();
                        commit_and_wait(command_buffer)?;
                        let isolated = read_u32_buffer(&single_index, 1)?[0];
                        let capped: Vec<f32> = line
                            .iter()
                            .map(|&x| match softcap {
                                Some(cap) if cap > 0.0 => cap * (x / cap).tanh(),
                                _ => x,
                            })
                            .collect();
                        let line = &capped;
                        let cpu = if top_k == 0 {
                            cpu_gumbel_argmax_for_test(line, temperature, state)
                        } else {
                            let mut sampler = crate::DeterministicSampler::new(state);
                            crate::sample_token_top_k_top_p(
                                line,
                                temperature,
                                top_p,
                                top_k,
                                &mut sampler,
                            )?
                        };
                        let params = format!(
                            "T={temperature} top_p={top_p} top_k={top_k} seed={seed} \
                             concurrent={concurrent} softcap={softcap:?}"
                        );
                        assert_eq!(out[row + 1], isolated, "row {row} {params}");
                        assert_eq!(out[row + 1] as usize, cpu, "row {row} {params}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device; no model weights"]
#[allow(deprecated)]
fn legacy_public_preset_api_applies_to_executor(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "SARAGOSSA_TEST_LEGACY_PRESET_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Each case starts with a clean process state, without modifying
        // the test process environment or the other Metal tests.
        for override_name in [
            None,
            Some("SARAGOSSA_RUST_OPT_PROFILE"),
            Some("RETI_RUST_OPT_PROFILE"),
            Some("SARAGOSSA_RUST_LINEAR_SSM_BF16"),
        ] {
            let mut child = std::process::Command::new(std::env::current_exe()?);
            child
                .args([
                    "metal_backend::tests::legacy_public_preset_api_applies_to_executor",
                    "--exact",
                    "--ignored",
                    "--test-threads=1",
                ])
                .env(CHILD, "1");
            for (key, _) in std::env::vars_os() {
                let name = key.to_string_lossy();
                if name.starts_with("SARAGOSSA_RUST_") || name.starts_with("RETI_RUST_") {
                    child.env_remove(key);
                }
            }
            if let Some(name) = override_name {
                child.env(name, "0");
            }
            assert!(child.status()?.success(), "surcharge {override_name:?}");
        }
        return Ok(());
    }

    let model = std::path::Path::new("models/Qwen3.6-35B-A3B-oQ8");
    let other = std::path::Path::new("models/Qwen3.6-35B-A3B-4bit");
    let before: Vec<_> = std::env::vars_os().collect();
    let initial = MetalExecutor::new()?;
    // The application must also be visible from another thread.
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let _ = crate::apply_runtime_preset_for_model_dir(model);
        });
    });
    let legacy = MetalExecutor::new()?;
    let expected = crate::KernelProfile::for_model_dir(model);
    assert_eq!(legacy.kernel_profile, expected);
    if !crate::runtime_flags::env_present("SARAGOSSA_RUST_OPT_PROFILE") {
        assert!(legacy.kernel_profile.qmv_u8_tg128);
        assert!(legacy.kernel_profile.fused_moe_down_weighted_u8);
    }
    let explicit =
        MetalExecutor::new_with_kernel_profile(crate::KernelProfile::for_model_dir(other))?;
    assert_eq!(
        explicit.kernel_profile,
        crate::KernelProfile::for_model_dir(other)
    );
    assert_eq!(initial.kernel_profile, explicit.kernel_profile);
    assert_eq!(before, std::env::vars_os().collect::<Vec<_>>());
    Ok(())
}

#[test]
fn readback_logits_reuse_pool_without_aliasing_or_changing_bits() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let arena = crate::decode_resident::DecodeResidentState::new(executor.device.clone())?;
    let vocab = 257;
    let linear = Linear::new(
        Tensor::from_vec(
            vec![vocab, 2],
            (0..vocab * 2).map(|i| (i as f32 - 100.0) / 32.0).collect(),
        )?,
        None,
    )?;
    let weights = executor.resolve_linear_weight_buffers(linear.weight(), "readback_test")?;
    let project = |input: &BufferRef, output: &BufferRef| -> Result<Vec<f32>> {
        let command = executor.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        let len =
            executor.encode_lm_head_logits_readback_buffers(encoder, input, &weights, 2, output)?;
        encoder.end_encoding();
        commit_and_wait(command)?;
        read_f32_buffer(output, len)
    };
    let mut pointer = None;
    for values in [[1.0, 2.0], [-3.0, 0.5], [0.0, -1.0]] {
        let input = executor.buffer_from_f32(&values, "readback_input")?;
        let lease = arena
            .scratch()
            .lease(vocab, crate::decode_resident::GpuElement::F32)?;
        let buffer = lease.tensor().buffer();
        if let Some(pointer) = pointer {
            assert_eq!(buffer.contents(), pointer);
        }
        pointer = Some(buffer.contents());
        let overlapping = arena
            .scratch()
            .lease(vocab, crate::decode_resident::GpuElement::F32)?;
        assert_ne!(buffer.contents(), overlapping.tensor().buffer().contents());
        let fresh = executor.uncached_f32_buffer(vocab, "readback_reference")?;
        let expected = project(&input, &fresh)?;
        let actual = project(&input, buffer)?;
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(crate::argmax(&actual)?, crate::argmax(&expected)?);
    }
    Ok(())
}
