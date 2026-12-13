//! Amendment 9 information line in the existing interleaved g64 microbench.
//! It includes activation quantization and rotates the original u8 triplets.
use super::*;

fn weights(f: &Fixture) -> cpu::dense_exact::Weights<'_> {
    cpu::dense_exact::Weights {
        packed: &f.packed,
        scales: &f.scales,
        biases: &f.biases,
        n: f.n,
        k: f.k,
        gs: 64,
    }
}

pub(super) fn variant(
    rt: &Runtime,
    f: &Fixture,
    debug: bool,
    copies: usize,
) -> TestResult<Variant> {
    if f.bits != 8 || !f.k.is_multiple_of(128) {
        return Err("dense-exact timing requires u8 gs64, K%128=0".into());
    }
    let name = format!(
        "gemm_nax_w8a8_exact_g64_gs64_bk128{}",
        if debug { "_core" } else { "" }
    );
    let gemm = pipelines::pipeline(&rt.int8, &rt.device, &name)?;
    if gemm.max_total_threads_per_threadgroup() < 256
        || gemm.static_threadgroup_memory_length() > rt.device.max_threadgroup_memory_length()
    {
        return Err(format!("{name}: compiled resource limits exceeded").into());
    }
    eprintln!(
        "KERNEL_DENSE_EXACT,{name},compiled_tg={}",
        gemm.static_threadgroup_memory_length()
    );
    Ok(Variant {
        name,
        tile: exact::TILES[1],
        gemm,
        split: None,
        exact_scales: true,
        activation_g64: true,
        weights: (0..copies)
            .map(|_| WeightBuffers::new(&rt.device, f, true))
            .collect(),
        times: Vec::new(),
        errors: [(0.0, 0.0); 2],
    })
}

pub(super) fn integer_validity(rt: &Runtime) -> TestResult {
    let (m, n, k) = (200, 136, 2048);
    let f = Fixture::synthetic(n, k, 8)?;
    assert_eq!(weights(&f).weight_error(&(0..n).collect::<Vec<_>>())?, 0.0);
    let mut x = na_exact_input(m, k);
    x[..64].fill(0.0);
    x[k + 3] = 127.0 * 1024.0;
    let a = cpu::g64::quantize(&x, m, k)?;
    let reference = cpu::dense_exact::reference(&weights(&f), &a, m)?;
    let v = variant(rt, &f, true, 1)?;
    let mut scratch = Scratch::new(&rt.device, &x, m, n, k);
    let len = (m + 128) * n * (k / 64);
    scratch.out = na_exact_shared(&rt.device, &vec![CANARY; len]);
    rt.once(|enc| v.encode(enc, rt, &scratch, [m, n, k], 0))?;
    assert_eq!(read_shared::<i8>(&scratch.q, m * k)?, a.values);
    assert_eq!(read_shared::<f32>(&scratch.sa_g64, m * (k / 64))?, a.scales);
    assert_eq!(read_shared::<f32>(&scratch.sums, m * (k / 64))?, a.sums);
    let core = read_shared::<i32>(&scratch.out, len)?;
    assert!(core
        .iter()
        .zip(&reference.core)
        .all(|(&gpu, &cpu)| i64::from(gpu) == cpu));
    assert!(core[reference.core.len()..].iter().all(|&v| v == CANARY));
    let v = variant(rt, &f, false, 1)?;
    let scratch = Scratch::new(&rt.device, &x, m, n, k);
    rt.once(|enc| v.encode(enc, rt, &scratch, [m, n, k], 0))?;
    let got = read_shared::<f32>(&scratch.out, (m + 128) * n)?;
    let norm = reference
        .output
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0, f64::max);
    for (&gpu, &cpu) in got.iter().zip(&reference.output) {
        assert!(gpu.is_finite() && (f64::from(gpu) - cpu).abs() <= 1e-6 * norm);
    }
    assert!(got[m * n..].iter().all(|v| v.to_bits() == CANARY as u32));
    eprintln!("VALID,dense-exact,per_group_integer_core_and_ragged_stores,pass,weight_error=0,extra_bytes=0");
    Ok(())
}
