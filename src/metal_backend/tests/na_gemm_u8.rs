use super::*;

const GUARD_WORDS: usize = 16;
const SENTINEL: u32 = 0x7fc0_dead;

struct U8LoaderRng(u64);

impl U8LoaderRng {
    fn word(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    fn signed(&mut self) -> f32 {
        (self.word() >> 16) as f32 / 32768.0 - 1.0
    }
}

struct U8LoaderWeights {
    packed: metal::Buffer,
    scales: metal::Buffer,
    biases: metal::Buffer,
    offsets: [u64; 3],
}

impl U8LoaderWeights {
    fn new(
        executor: &MetalExecutor,
        n: usize,
        k: usize,
        offsets: [usize; 3],
        rng: &mut U8LoaderRng,
    ) -> Result<Self> {
        // The scalar ABI uses floor row strides even for partial groups/words.
        // Allocate through its last read, preserving those aliases rather than
        // silently testing a different, ceil-strided weight layout.
        let packed_len = (n - 1) * (k / 4) + k.div_ceil(4);
        let affine_len = (n - 1) * (k / 64) + k.div_ceil(64);
        let packed: Vec<u32> = (0..offsets[0] + packed_len).map(|_| rng.word()).collect();
        let scales: Vec<f32> = (0..offsets[1] + affine_len)
            .map(|_| rng.signed() * 0.03125)
            .collect();
        let biases: Vec<f32> = (0..offsets[2] + affine_len)
            .map(|_| rng.signed() * 2.0)
            .collect();
        Ok(Self {
            packed: executor.buffer_from_slice(&packed, "u8_loader_packed")?,
            scales: executor.buffer_from_f32_as_bf16(&scales, "u8_loader_scales")?,
            biases: executor.buffer_from_f32_as_bf16(&biases, "u8_loader_biases")?,
            offsets: [
                (offsets[0] * 4) as u64,
                (offsets[1] * 2) as u64,
                (offsets[2] * 2) as u64,
            ],
        })
    }

    fn bind(&self, encoder: &ComputeCommandEncoderRef, first: u64) {
        encoder.set_buffer(first, Some(&self.packed), self.offsets[0]);
        encoder.set_buffer(first + 1, Some(&self.scales), self.offsets[1]);
        encoder.set_buffer(first + 2, Some(&self.biases), self.offsets[2]);
    }
}

fn assert_u8_loader_words(label: &str, reference: &[u32], actual: &[u32]) {
    assert_eq!(reference.len(), actual.len(), "{label}: output size");
    let end = reference.len() - GUARD_WORDS;
    for words in [reference, actual] {
        assert!(
            words[..GUARD_WORDS]
                .iter()
                .chain(&words[end..])
                .all(|&word| word == SENTINEL),
            "{label}: output guard overwritten"
        );
        assert!(
            words[GUARD_WORDS..end].iter().all(|&word| word != SENTINEL),
            "{label}: output not fully written"
        );
    }
    if let Some(i) = reference.iter().zip(actual).position(|(a, b)| a != b) {
        assert_eq!(reference[i], actual[i], "{label}: output word {i}");
    }
}

fn check_u8_loader_gemm(
    executor: &MetalExecutor,
    pipelines: [&metal::ComputePipelineState; 2],
    shape: (&str, usize, usize, usize),
    offsets: [usize; 3],
) -> Result<()> {
    let (label, m, n, k) = shape;
    let seed = label.bytes().fold(0x0025_2026_1214_u64, |seed, byte| {
        seed.wrapping_mul(31).wrapping_add(u64::from(byte))
    });
    let mut rng = U8LoaderRng(seed ^ m as u64 ^ ((n as u64) << 16) ^ k as u64);
    let weights = U8LoaderWeights::new(executor, n, k, offsets, &mut rng)?;
    let a: Vec<f32> = (0..m * k).map(|_| rng.signed()).collect();
    let a = executor.buffer_from_f32_as_bf16(&a, "u8_loader_a")?;
    let initial = vec![SENTINEL; m * n + 2 * GUARD_WORDS];
    let outputs = [
        executor.buffer_from_slice(&initial, "u8_loader_scalar_out")?,
        executor.buffer_from_slice(&initial, "u8_loader_vector_out")?,
    ];
    let mnk = [m as u32, n as u32, k as u32, 0];
    let cb = executor.queue.new_command_buffer();
    let encoder = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(encoder);
    for (pso, output) in pipelines.into_iter().zip(&outputs) {
        assert_eq!(pso.thread_execution_width(), 32);
        encoder.set_compute_pipeline_state(pso);
        encoder.set_buffer(0, Some(&a), 0);
        weights.bind(encoder, 1);
        encoder.set_buffer(4, Some(output), (GUARD_WORDS * 4) as u64);
        encoder.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
        encoder.dispatch_thread_groups(
            MTLSize::new(m.div_ceil(64) as u64, n.div_ceil(64) as u64, 1),
            MTLSize::new(128, 1, 1),
        );
    }
    guard.end();
    commit_and_wait(cb)?;
    let reference = read_u32_buffer(&outputs[0], initial.len())?;
    let actual = read_u32_buffer(&outputs[1], initial.len())?;
    let case = format!("{label} M={m} N={n} K={k} offsets={offsets:?}");
    assert_u8_loader_words(&case, &reference, &actual);
    assert!(
        actual[GUARD_WORDS..GUARD_WORDS + m * n]
            .iter()
            .all(|&word| f32::from_bits(word).is_finite()),
        "{case}: non-finite GEMM output"
    );
    Ok(())
}

#[test]
fn coop_qb_tiled_u8_loader_bit_identical() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let options = super::pipelines::compile_options(true);
    // Match na_gemm_src_compiles: an old SDK may lack MPP, but a broken loader
    // on a supported SDK must fail instead of silently skipping the comparison.
    if executor
        .device
        .new_library_with_source(
            "#include <metal_tensor>\nkernel void mpp_probe() {}\n",
            &options,
        )
        .is_err()
    {
        eprintln!("metal_tensor unavailable on this SDK, u8 loader test skipped");
        return Ok(());
    }
    let source = format!(
        "{}\n{}\n{}",
        super::flags::nax_source_prelude(),
        NA_GEMM_SRC,
        include_str!("na_gemm_u8_oracle.metal")
    );
    let library = executor
        .device
        .new_library_with_source(&source, &options)
        .map_err(InferError::Metal)?;
    let pipeline = |name| super::pipelines::pipeline(&library, &executor.device, name);
    let scalar = pipeline("gemm_nax_coop_qb_tiled_u8_scalar")?;
    let vector = executor.na_gemm_coop_qb_tiled.as_ref().ok_or_else(|| {
        InferError::Metal("production tiled u8 pipeline unavailable on an MPP SDK".into())
    })?;

    // linear_attention.rs batches qkv|z and out_proj; flash_next/attention.rs
    // batches q|gate and o_proj. Keep the two out stages independently seeded.
    // QSA also dispatches k, v and indexer qk separately, not as the combined
    // k+v+qk shape used by a throughput-only benchmark.
    let shapes = [
        ("DeltaNet in_proj qkv|z", 12288, 2048),
        ("DeltaNet out_proj", 2048, 4096),
        ("QSA q_proj q|gate", 8192, 2048),
        ("QSA out_proj", 2048, 4096),
        ("QSA k/v_proj", 512, 2048),
        ("QSA indexer qk_proj", 640, 2048),
        ("DeltaNet split z", 4096, 2048),
    ];
    for (label, n, k) in shapes {
        for m in [1_usize, 7, 1023, 1024] {
            // These legal element offsets deliberately defeat uint4 alignment.
            let offsets = if m.is_multiple_of(2) {
                [0, 0, 0]
            } else {
                [1, 3, 5]
            };
            check_u8_loader_gemm(&executor, [&scalar, vector], (label, m, n, k), offsets)?;
        }
    }

    let tail_scalar = pipeline("gemm_nax_coop_qb_tiled_u8_tail_scalar")?;
    let tail_vector = pipeline("gemm_nax_coop_qb_tiled_u8_tail_vector")?;
    for m in [1, 7, 1023, 1024] {
        // N=65/127 mixes vectorized full tiles with scalar N tails. K tails
        // also cover odd word/group row strides and a sub-tile K dimension.
        for (n, k) in [
            (65, 128),
            (127, 192),
            (64, 68),
            (67, 132),
            (7, 31),
            (65, 65),
        ] {
            check_u8_loader_gemm(
                &executor,
                [&tail_scalar, &tail_vector],
                ("masked tail harness", m, n, k),
                [3, 1, 7],
            )?;
        }
    }
    check_u8_loader_tiles(&executor, &library)
}

fn check_u8_loader_tiles(executor: &MetalExecutor, library: &metal::Library) -> Result<()> {
    let pipelines = [
        super::pipelines::pipeline(library, &executor.device, "load_u8_tile_scalar")?,
        super::pipelines::pipeline(library, &executor.device, "load_u8_tile_vector")?,
    ];
    let mut rng = U8LoaderRng(0x0025_bf16);
    // Probe bf16 words directly: GEMM cancellation must not hide a changed
    // dequantized element. Offset tile origins also exercise the scalar guard.
    for (n, k, n0, k0) in [
        (128, 192, 0, 0),
        (128, 192, 1, 64),
        (128, 192, 5, 128),
        (128, 192, 0, 1),
        (128, 192, 0, 60),
        (65, 128, 64, 64),
        (67, 132, 0, 64),
        (67, 132, 64, 128),
        (7, 31, 0, 0),
        (65, 65, 64, 64),
    ] {
        let weights = U8LoaderWeights::new(executor, n, k, [1, 3, 5], &mut rng)?;
        let initial = vec![SENTINEL; 64 * 64 / 2 + 2 * GUARD_WORDS];
        let outputs = [
            executor.buffer_from_slice(&initial, "u8_tile_scalar_out")?,
            executor.buffer_from_slice(&initial, "u8_tile_vector_out")?,
        ];
        let dims = [n as u32, k as u32, n0 as u32, k0 as u32];
        let cb = executor.queue.new_command_buffer();
        let encoder = cb.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        for (pso, output) in pipelines.iter().zip(&outputs) {
            encoder.set_compute_pipeline_state(pso);
            weights.bind(encoder, 0);
            encoder.set_buffer(3, Some(output), (GUARD_WORDS * 4) as u64);
            encoder.set_bytes(4, 16, dims.as_ptr().cast::<std::ffi::c_void>());
            encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(128, 1, 1));
        }
        guard.end();
        commit_and_wait(cb)?;
        assert_u8_loader_words(
            &format!("bf16 tile N={n} K={k} n0={n0} k0={k0}"),
            &read_u32_buffer(&outputs[0], initial.len())?,
            &read_u32_buffer(&outputs[1], initial.len())?,
        );
    }
    Ok(())
}
