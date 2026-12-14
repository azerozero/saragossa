// Exact-weight NA GEMM (`na_exact.metal`), measurement stage: error of the
// variants a (3 bf16 pieces), b (2 f16 pieces, prescaled) and c (2 bf16
// pieces) against an f64 reference, next to the current f32 qmm path and the
// plain tiled NA (bf16 x and w), plus the cost of each against the plain NA.
//
//   SARAGOSSA_EXACT_NA_M=4096 cargo test --release --features metal \
//     na_exact_error_and_cost -- --ignored --nocapture

/// Synthetic affine weight: codes in an LSB-first bitstream per row, bf16
/// scales, biases b ≈ −s·2^(bits−1) (cancellation regime of MLX affine
/// quantization). Returns (packed, scales bf16 bits, biases bf16 bits, dense).
fn na_exact_weight(
    n: usize,
    k: usize,
    bits: usize,
    gs: usize,
    seed: u64,
) -> (Vec<u32>, Vec<u16>, Vec<u16>, Vec<f64>) {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    let groups = k / gs;
    let row_words = k * bits / 32;
    let mut packed = vec![0_u32; n * row_words];
    let mut scales = Vec::with_capacity(n * groups);
    let mut biases = Vec::with_capacity(n * groups);
    let mut dense = vec![0.0_f64; n * k];
    for row in 0..n {
        let mut row_affine = Vec::with_capacity(groups);
        for _ in 0..groups {
            let s = bf16_round(1.0e-3 + (next() % 1000) as f32 * 2.0e-5);
            let spread = 0.9 + (next() % 200) as f32 * 1.0e-3;
            let b = bf16_round(-s * (1_u32 << (bits - 1)) as f32 * spread);
            scales.push((s.to_bits() >> 16) as u16);
            biases.push((b.to_bits() >> 16) as u16);
            row_affine.push((f64::from(s), f64::from(b)));
        }
        for col in 0..k {
            let q = next() & ((1 << bits) - 1);
            let bit = col * bits;
            let (word, shift) = (row * row_words + bit / 32, bit % 32);
            packed[word] |= q << shift;
            if shift + bits > 32 {
                packed[word + 1] |= q >> (32 - shift);
            }
            let (s, b) = row_affine[col / gs];
            dense[row * k + col] = s * f64::from(q) + b;
        }
    }
    (packed, scales, biases, dense)
}

/// Activations with outliers (×20 on one column in 64), as post-norm states.
fn na_exact_input(m: usize, k: usize) -> Vec<f32> {
    (0..m * k)
        .map(|i| {
            let base = (((i * 2_654_435_761) % 2001) as f32 - 1000.0) * 1.0e-3;
            if i % k % 64 == 7 {
                base * 20.0
            } else {
                base
            }
        })
        .collect()
}

fn na_exact_shared<T: Copy>(device: &metal::Device, data: &[T]) -> metal::Buffer {
    device.new_buffer_with_data(
        data.as_ptr().cast::<std::ffi::c_void>(),
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn na_exact_zeroed(device: &metal::Device, bytes: usize) -> metal::Buffer {
    device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared)
}

/// (max |err| / max |ref|, rms err / rms ref).
fn na_exact_error(out: &[f32], reference: &[f64]) -> (f64, f64) {
    let scale = reference.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let (mut max, mut sq, mut rsq) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (o, r) in out.iter().zip(reference) {
        let d = f64::from(*o) - r;
        max = max.max(d.abs());
        sq += d * d;
        rsq += r * r;
    }
    (max / scale, (sq / rsq).sqrt())
}

#[test]
#[ignore = "exact NA: synthetic error and cost (Metal, run under the GPU lock)"]
fn na_exact_error_and_cost() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    // Same probe as the production selection: without the NA library
    // (no `metal_tensor`, MPP), the exact path is never selected.
    if executor.na_gemm_coop_qb_tiled.is_none() {
        eprintln!("exact NA unavailable (no NA library / metal_tensor): test skipped");
        return Ok(());
    }
    let device = &executor.device;
    let library = super::pipelines::compile_library(
        device,
        &format!(
            "{}{}\n{}",
            super::flags::nax_source_prelude(),
            include_str!("../na_gemm.metal"),
            include_str!("../na_exact.metal")
        ),
        false,
        "na_exact",
    )?;
    let pso = |name: &str| super::pipelines::pipeline(&library, device, name);
    let m_err = 128;
    let m_time: usize = std::env::var("SARAGOSSA_EXACT_NA_M")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let m_all = m_time.max(m_err);
    // (bits, gs, n, k): Qwen4-35B dense projections (hidden 2048) and the
    // other widths and group sizes of the generic kernel.
    let cases = [
        (8, 64, 8192, 2048),
        (8, 64, 2048, 8192),
        (8, 128, 8192, 2048),
        (8, 32, 8192, 2048),
        (6, 64, 8192, 2048),
        (5, 64, 8192, 2048),
        (4, 64, 8192, 2048),
        (4, 128, 8192, 2048),
        (3, 64, 8192, 2048),
    ];
    let time = |encode: &dyn Fn(&ComputeCommandEncoderRef) -> Result<()>| -> Result<f64> {
        let mut ms = Vec::new();
        for _ in 0..7 {
            let cb = executor.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            for _ in 0..5 {
                encode(guard.encoder())?;
            }
            guard.end();
            let t = std::time::Instant::now();
            commit_and_wait(cb)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3 / 5.0);
        }
        ms.sort_by(f64::total_cmp);
        Ok(ms[3])
    };
    let once = |encode: &dyn Fn(&ComputeCommandEncoderRef) -> Result<()>| -> Result<()> {
        let cb = executor.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        encode(guard.encoder())?;
        guard.end();
        commit_and_wait(cb)
    };
    for (bits, gs, n, k) in cases {
        let (packed, scales, biases, dense) = na_exact_weight(n, k, bits, gs, 7);
        let bp = na_exact_shared(device, &packed);
        let bs = na_exact_shared(device, &scales);
        let bb = na_exact_shared(device, &biases);
        let x = na_exact_input(m_all, k);
        let xb = na_exact_shared(device, &x);
        let out = na_exact_zeroed(device, m_all * n * 4);
        let sums = na_exact_zeroed(device, m_all * (k / gs) * 4);
        let rscale = na_exact_zeroed(device, m_all * 4);
        let pieces = na_exact_zeroed(device, 3 * m_all * k * 2);
        let reference: Vec<f64> = (0..m_err * n)
            .map(|i| {
                let (row, col) = (i / n, i % n);
                dense[col * k..(col + 1) * k]
                    .iter()
                    .zip(&x[row * k..(row + 1) * k])
                    .map(|(w, a)| w * f64::from(*a))
                    .sum()
            })
            .collect();
        let flops = 2.0 * (m_time * n * k) as f64;
        eprintln!("u{bits} gs{gs} {k}->{n} (M err {m_err}, M time {m_time})");
        let report = |what: &str,
                      run: &dyn Fn(&ComputeCommandEncoderRef, usize) -> Result<()>|
         -> Result<()> {
            once(&|enc| run(enc, m_err))?;
            let got = read_f32_buffer(&out, m_err * n)?;
            let (max_rel, rms_rel) = na_exact_error(&got, &reference);
            let ms = time(&|enc| run(enc, m_time))?;
            eprintln!(
                "  {what:<34} max rel {max_rel:.2e} rms rel {rms_rel:.2e} | {ms:.3} ms {:.1} TFLOP/s",
                flops / ms / 1e9
            );
            Ok(())
        };
        for (variant, what) in [
            ("a", "a: 3 bf16 pieces"),
            ("b", "b: 2 f16 pieces, 2^e prescale"),
            ("c", "c: 2 bf16 pieces"),
            ("d", "d: 1 bf16 piece (epilogue cost)"),
        ] {
            let split = pso(&format!("na_exact_split_{variant}_gs{gs}"))?;
            let gemm = pso(&format!("gemm_nax_qb_exact_{variant}_u{bits}_gs{gs}"))?;
            report(what, &|enc, m| {
                let mk = [m as u32, k as u32];
                enc.set_compute_pipeline_state(&split);
                for (slot, buf) in [&xb, &pieces, &sums, &rscale].into_iter().enumerate() {
                    enc.set_buffer(slot as u64, Some(buf), 0);
                }
                enc.set_bytes(4, 8, mk.as_ptr().cast::<std::ffi::c_void>());
                enc.dispatch_thread_groups(MTLSize::new(m as u64, 1, 1), MTLSize::new(256, 1, 1));
                super::barriers::memory_barrier_buffers(enc);
                let mnk = [m as u32, n as u32, k as u32, 0];
                enc.set_compute_pipeline_state(&gemm);
                for (slot, buf) in [&pieces, &bp, &bs, &bb, &out].into_iter().enumerate() {
                    enc.set_buffer(slot as u64, Some(buf), 0);
                }
                enc.set_bytes(5, 16, mnk.as_ptr().cast::<std::ffi::c_void>());
                enc.set_buffer(6, Some(&sums), 0);
                enc.set_buffer(7, Some(&rscale), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(m.div_ceil(64) as u64, (n / 64) as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                Ok(())
            })?;
        }
        if bits == 8 && (gs == 64 || gs == 128) {
            report("plain tiled NA (bf16 x and w)", &|enc, m| {
                executor.encode_affine_qmm_na_fused_tiled_u8_buffers(
                    enc, &xb, &bp, 0, &bs, 0, &bb, 0, &out, m, k, n, gs,
                )
            })?;
        }
    }
    Ok(())
}

/// Production entry of the exact NA GEMM (split + GEMM through the executor
/// scratch and pipeline cache), each variant against an f64 reference, with
/// a partial last M tile. Variant b must stay at f32-level error.
#[test]
fn na_exact_encode_matches_f64() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    // Same probe as the production selection: without the NA library
    // (no `metal_tensor`, MPP), the exact path is never selected.
    if executor.na_gemm_coop_qb_tiled.is_none() {
        eprintln!("exact NA unavailable (no NA library / metal_tensor): test skipped");
        return Ok(());
    }
    let (m, n, k) = (70, 128, 512);
    for (bits, gs) in [(8, 64), (4, 128), (5, 32)] {
        let (packed, scales, biases, dense) = na_exact_weight(n, k, bits, gs, 11);
        let mut x = na_exact_input(m, k);
        // One row far below f16 range: the f16 prescale must stay finite.
        for v in &mut x[3 * k..4 * k] {
            *v *= 1.0e-36;
        }
        let device = &executor.device;
        let (bp, bs, bb) = (
            na_exact_shared(device, &packed),
            na_exact_shared(device, &scales),
            na_exact_shared(device, &biases),
        );
        let xb = na_exact_shared(device, &x);
        let out = na_exact_zeroed(device, m * n * 4);
        let reference: Vec<f64> = (0..m * n)
            .map(|i| {
                let (row, col) = (i / n, i % n);
                dense[col * k..(col + 1) * k]
                    .iter()
                    .zip(&x[row * k..(row + 1) * k])
                    .map(|(w, a)| w * f64::from(*a))
                    .sum()
            })
            .collect();
        for (variant, bound) in [('a', 2.0e-6), ('b', 2.0e-6), ('c', 1.0e-5)] {
            let previous = super::flags::NA_EXACT_TEST_OVERRIDE.with(|v| v.replace(Some(Some(variant))));
            let result = (|| -> Result<Vec<f32>> {
                let cb = executor.queue.new_command_buffer();
                let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
                executor.encode_affine_qmm_na_exact_buffers(
                    guard.encoder(), &xb, &bp, 0, &bs, 0, &bb, 0, &out, m, k, n, gs, bits,
                )?;
                guard.end();
                commit_and_wait(cb)?;
                read_f32_buffer(&out, m * n)
            })();
            super::flags::NA_EXACT_TEST_OVERRIDE.with(|v| v.set(previous));
            let (max_rel, _) = na_exact_error(&result?, &reference);
            assert!(
                max_rel < bound,
                "u{bits} gs{gs} variant {variant}: max rel {max_rel:.2e} >= {bound:.0e}"
            );
        }
    }
    Ok(())
}

#[test]
fn qwen4_in_proj_selects_tiled_na_in_fast_scope() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    if executor.na_gemm_coop_qb_tiled.is_none() {
        return Ok(());
    }
    let select = || executor.select_resident_affine_matmul_kernel(1024, 2048, 12288, 64, 8, false);
    with_row_exact_matmuls(|| {
        assert_eq!(select(), AffineMatmulKernel::QmmNaExact);
        assert_eq!(
            with_fast_matmuls(true, select),
            AffineMatmulKernel::QmmNaFusedTiledU8
        );
        assert_eq!(select(), AffineMatmulKernel::QmmNaExact);
    });
    Ok(())
}

#[test]
fn na_exact_flag_forces_or_leaves_the_row_prefill_default() {
    use super::flags::parse_na_exact;
    assert_eq!(parse_na_exact(Some("b")), Some(Some('b')));
    assert_eq!(parse_na_exact(Some(" 1 ")), Some(Some('b')));
    assert_eq!(parse_na_exact(Some("a")), Some(Some('a')));
    assert_eq!(parse_na_exact(Some("c")), Some(Some('c')));
    assert_eq!(parse_na_exact(Some("off")), Some(None));
    assert_eq!(parse_na_exact(Some("0")), Some(None));
    assert_eq!(parse_na_exact(None), None);
    assert_eq!(parse_na_exact(Some("yes")), None);
    if crate::runtime_flags::env_var("SARAGOSSA_RUST_NA_EXACT").is_some() {
        return;
    }
    // Unset: b in the row-exact scope (Flash-Next row prefill), off elsewhere.
    assert_eq!(super::flags::na_exact_variant(), None);
    with_row_exact_matmuls(|| assert_eq!(super::flags::na_exact_variant(), Some('b')));
    assert_eq!(super::flags::na_exact_variant(), None);
}
