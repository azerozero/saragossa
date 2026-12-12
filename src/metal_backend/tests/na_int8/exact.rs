//! C-a variants share S1 timing, rotation, quantization and exact-b control.
use super::*;

pub(super) const TILES: [Tile; 2] = [
    Tile {
        suffix: "_device_a_bk64_vec4",
        bm: 64,
        bn: 128,
        threads: 256,
        separate: false,
        bk: 64,
        device_a: true,
    },
    Tile {
        suffix: "_device_a_bk128_vec4",
        bm: 64,
        bn: 128,
        threads: 256,
        separate: false,
        bk: 128,
        device_a: true,
    },
];

pub(super) fn weights(f: &Fixture) -> cpu::exact::Weights<'_> {
    cpu::exact::Weights {
        packed: &f.packed,
        scales: &f.scales,
        biases: &f.biases,
        n: f.n,
        k: f.k,
    }
}

pub(super) fn variant(
    rt: &Runtime,
    f: &Fixture,
    tile: Tile,
    debug: bool,
    copies: usize,
) -> TestResult<Variant> {
    if f.bits != 4 || !f.k.is_multiple_of(tile.bk) {
        return Err("C-a requires u4 gs64 and K divisible by BK".into());
    }
    let name = format!(
        "gemm_nax_w4a8_exact_gs64{}{}",
        tile.suffix,
        if debug { "_core" } else { "" }
    );
    let gemm = pipelines::pipeline(&rt.int8, &rt.device, &name)?;
    if gemm.max_total_threads_per_threadgroup() < tile.threads as u64
        || gemm.static_threadgroup_memory_length() > rt.device.max_threadgroup_memory_length()
    {
        return Err(format!("{name}: compiled resource limits exceeded").into());
    }
    let groups = tile.bk / 64;
    let explicit_tg = tile.bn * tile.bk + tile.bn * groups * 4;
    eprintln!(
        "KERNEL_EXACT,{name},BM={},BN={},BK={},groups_per_flush={groups},threads={},explicit_tg={explicit_tg},compiled_tg={}",
        tile.bm, tile.bn, tile.bk, tile.threads, gemm.static_threadgroup_memory_length()
    );
    Ok(Variant {
        name,
        tile,
        gemm,
        split: None,
        exact_scales: true,
        weights: (0..copies)
            .map(|_| WeightBuffers::new(&rt.device, f, true))
            .collect(),
        times: Vec::new(),
        errors: [(0.0, 0.0); 2],
    })
}

#[test]
#[ignore = "C-a per-group integer validity and f64 oracle; run under gpulock"]
fn na_int8_exact_integer_core_matches_cpu() -> TestResult {
    integer_validity(&Runtime::new()?)
}

pub(super) fn integer_validity(rt: &Runtime) -> TestResult {
    let (m, n, k) = (200, 136, 2048);
    let f = Fixture::synthetic(n, k, 4)?;
    let mut x = na_exact_input(m, k);
    x[..k].fill(0.0);
    x[k..2 * k].fill(0.0);
    x[k..k + 7].copy_from_slice(&[127.0, -127.0, 0.5, 1.5, 2.5, -1.5, -2.5]);
    let a = cpu::quantize_activations(&x, m, k)?;
    let w = weights(&f);
    assert_eq!(w.weight_error(), 0.0);
    let reference = w.reference(&a, m)?;
    let direct = w.dequantized_reference(&a, m)?;
    let norm = reference
        .output
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0, f64::max);
    for (&grouped, &dequantized) in reference.output.iter().zip(&direct) {
        assert!((grouped - dequantized).abs() <= 1e-12 * norm.max(1e-30));
    }
    for tile in TILES {
        let v = variant(rt, &f, tile, true, 1)?;
        let mut s = Scratch::new(&rt.device, &x, m, n, k);
        let core_len = (m + 128) * n * (k / 64);
        s.out = na_exact_shared(&rt.device, &vec![CANARY; core_len]);
        rt.once(|enc| v.encode(enc, rt, &s, [m, n, k], 0))?;
        assert_eq!(read_shared::<i8>(&s.q, m * k)?, a.values);
        assert_eq!(read_shared::<f32>(&s.sa, m)?, a.scales);
        assert_eq!(read_shared::<f32>(&s.sums, m * (k / 64))?, a.sums);
        let got = read_shared::<i32>(&s.out, core_len)?;
        for (i, (&gpu, &cpu)) in got.iter().zip(&reference.core).enumerate() {
            assert_eq!(i64::from(gpu), cpu, "{} group core {i}", v.name);
        }
        assert!(
            got[reference.core.len()..].iter().all(|&v| v == CANARY),
            "{} integer canary",
            v.name
        );
        let v = variant(rt, &f, tile, false, 1)?;
        let s = Scratch::new(&rt.device, &x, m, n, k);
        rt.once(|enc| v.encode(enc, rt, &s, [m, n, k], 0))?;
        let got = read_shared::<f32>(&s.out, (m + 128) * n)?;
        for (i, (&gpu, &cpu)) in got.iter().zip(&reference.output).enumerate() {
            assert!(
                gpu.is_finite() && (f64::from(gpu) - cpu).abs() <= 1e-6 * norm,
                "{} epilogue {i}: {gpu} vs {cpu}",
                v.name
            );
        }
        assert!(
            got[m * n..].iter().all(|v| v.to_bits() == CANARY as u32),
            "{} float canary",
            v.name
        );
    }
    eprintln!("VALID,C-a,per_group_integer_core_and_ragged_stores,pass,weight_error=0");
    Ok(())
}
