//! Cards 37/39 G0: synthetic checkpoint shapes, no model files. Run explicitly
//! under the campaign GPU lock; these cases include full 2048-row outputs.

use super::*;
use crate::metal_backend::matmul_linear::LinearNaxInput;
use crate::metal_backend::matmul_u8::{U8TiledPlan, U8TiledWeight, U8_PIPELINES};
use crate::runtime_flags::{with_qwen4_prefill_fast, with_qwen4_u8_flags, TiledPrecision};

const ROW_PATTERNS: usize = 7;
const GUARD: u32 = 0x7fc0_dead;

// N,K,group_size from Qwen4-35B. Gate and up use independent seeds even
// though they share a shape. QSA k/v are likewise independent cases.
const SHAPES: [(&str, usize, usize, usize); 12] = [
    ("HC down", 256, 8192, 64),
    ("HC up", 8192, 256, 64),
    ("shared gate", 512, 2048, 128),
    ("shared up", 512, 2048, 128),
    ("shared down", 2048, 512, 128),
    ("DeltaNet qkv|z", 12288, 2048, 64),
    ("DeltaNet out", 2048, 4096, 64),
    ("QSA q|gate", 8192, 2048, 64),
    ("QSA k", 512, 2048, 64),
    ("QSA v", 512, 2048, 64),
    ("QSA index qk", 640, 2048, 64),
    ("QSA out", 2048, 4096, 64),
];

struct Rng(u64);

impl Rng {
    fn word(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((v ^ (v >> 31)) >> 32) as u32
    }

    fn signed(&mut self) -> f32 {
        (self.word() >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

struct Case {
    weight: MetalLinearWeightBuffers,
    inputs: Vec<f32>,
    reference: Vec<f32>,
    n: usize,
    k: usize,
}

impl Case {
    fn new(executor: &MetalExecutor, shape: (&str, usize, usize, usize)) -> Result<Self> {
        let (label, n, k, gs) = shape;
        let seed = label
            .bytes()
            .fold(37_u64, |s, b| s.wrapping_mul(31).wrapping_add(u64::from(b)));
        let mut rng = Rng(seed);
        let packed: Vec<u32> = (0..n * k / 4).map(|_| rng.word()).collect();
        let scales: Vec<f32> = (0..n * k / gs)
            .map(|_| bf16_round((1.0 + rng.signed() * 0.5) / 2048.0))
            .collect();
        let biases: Vec<f32> = scales
            .iter()
            .map(|&s| bf16_round(-128.0 * s + rng.signed() / 128.0))
            .collect();
        // The same K has the same activations, so independently seeded gate
        // and up weights can also exercise the prepared-input path together.
        let mut input_rng = Rng(0x0037_a11c ^ k as u64);
        let inputs: Vec<f32> = (0..ROW_PATTERNS * k).map(|_| input_rng.signed()).collect();
        let mut reference = vec![0.0; ROW_PATTERNS * n];
        // Full f32 dot products, without bf16 activation/weight rounding. The
        // seven distinct input rows repeat in M, letting a CPU oracle cover
        // every output element without recomputing identical dot products.
        for nn in 0..n {
            for kk in 0..k {
                let q = (packed[nn * (k / 4) + kk / 4] >> ((kk % 4) * 8)) & 255;
                let group = nn * (k / gs) + kk / gs;
                let w = q as f32 * scales[group] + biases[group];
                for row in 0..ROW_PATTERNS {
                    reference[row * n + nn] += inputs[row * k + kk] * w;
                }
            }
        }
        // Prefix guards permit testing legal but non-vector-aligned views.
        let mut packed_view = vec![0_u32; 4];
        packed_view.extend_from_slice(&packed);
        let mut scale_view = vec![0.0_f32; 8];
        scale_view.extend_from_slice(&scales);
        let mut bias_view = vec![0.0_f32; 8];
        bias_view.extend_from_slice(&biases);
        let weight = MetalLinearWeightBuffers::AffineQuantized {
            packed: executor.buffer_from_slice(&packed_view, "u8_g0_packed")?,
            packed_offset: 16,
            scales: executor.buffer_from_f32_as_bf16(&scale_view, "u8_g0_scales")?,
            scales_offset: 16,
            biases: executor.buffer_from_f32_as_bf16(&bias_view, "u8_g0_biases")?,
            biases_offset: 16,
            out_dim: n,
            in_dim: k,
            packed_cols: k / 4,
            group_size: gs,
            bits: 8,
            groups: k / gs,
        };
        Ok(Self {
            weight,
            inputs,
            reference,
            n,
            k,
        })
    }

    fn input(&self, executor: &MetalExecutor, m: usize) -> Result<Buffer> {
        let values: Vec<f32> = (0..m)
            .flat_map(|row| {
                let start = (row % ROW_PATTERNS) * self.k;
                self.inputs[start..start + self.k].iter().copied()
            })
            .collect();
        executor.upload_f32_buffer(&values, "u8_g0_lhs")
    }

    fn assert_cpu(&self, label: &str, values: &[f32]) {
        let expected: Vec<f32> = (0..values.len() / self.n)
            .flat_map(|row| {
                let start = (row % ROW_PATTERNS) * self.n;
                self.reference[start..start + self.n].iter().copied()
            })
            .collect();
        assert_error(label, &expected, values, 0.01, 0.05);
    }
}

fn executor() -> Result<Option<MetalExecutor>> {
    let Some(executor) = test_executor()? else {
        return Ok(None);
    };
    let available =
        executor.qwen4_u8_tiled.iter().all(Option::is_some) && executor.qwen4_u8_reduce.is_some();
    assert!(
        available || !executor.device.supports_family(metal::MTLGPUFamily::Metal4),
        "FAST u8 pipeline compilation failed on a Metal 4 device"
    );
    Ok(available.then_some(executor))
}

fn assert_error(label: &str, expected: &[f32], actual: &[f32], rel: f64, max: f64) {
    assert_eq!(expected.len(), actual.len());
    let mut norm = 0.0_f64;
    let mut error = 0.0_f64;
    let mut peak = 0.0_f64;
    for (&a, &b) in expected.iter().zip(actual) {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite output");
        let diff = f64::from(a) - f64::from(b);
        norm += f64::from(a).powi(2);
        error += diff * diff;
        peak = peak.max(diff.abs());
    }
    let relative = (error / norm.max(f64::MIN_POSITIVE)).sqrt();
    let rms = (norm / expected.len() as f64).sqrt();
    eprintln!("{label}: rel_l2={relative:.8} max={peak:.8} ref_rms={rms:.8}");
    assert!(relative <= rel, "{label}: rel L2 {relative} > {rel}");
    assert!(peak <= max * rms.max(1.0), "{label}: max error {peak}");
}

fn run_plan(
    executor: &MetalExecutor,
    case: &Case,
    m: usize,
    plan: U8TiledPlan,
) -> Result<Vec<f32>> {
    let input = case.input(executor, m)?;
    let lhs = executor.private_bf16_buffer(m * case.k, "u8_g0_input_bf16")?;
    let out = executor.buffer_from_slice(&vec![GUARD; m * case.n + 16], "u8_g0_output")?;
    let cb = executor.queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    executor.encode_f32_to_bf16(guard.encoder(), &input, &lhs, m * case.k)?;
    let view = U8TiledWeight::from_weight(&case.weight).expect("invariant: G0 u8 weight");
    executor.dispatch_u8_tiled(guard.encoder(), &lhs, &view, &out, m.into(), plan)?;
    guard.end();
    commit_and_wait(cb)?;
    let mut words = read_u32_buffer(&out, m * case.n + 16)?;
    assert!(words[m * case.n..].iter().all(|&w| w == GUARD));
    words.truncate(m * case.n);
    Ok(words.into_iter().map(f32::from_bits).collect())
}

#[test]
#[ignore = "synthetic DeltaNet u8 projections require Metal 4 NAX"]
fn dn_u8_gemm_matches_fast_and_cpu() -> Result<()> {
    use crate::runtime_flags::{with_dn_u8_gemm, DnU8Gemm};
    let ex = executor()?
        .filter(|ex| ex.native_nax)
        .ok_or_else(|| InferError::Metal("DeltaNet u8 requires native NAX".into()))?;
    let run = |case: &Case, m: usize, mode, label: &str| -> Result<Vec<f32>> {
        let input = case.input(&ex, m)?;
        let len = m * case.n;
        let out = ex.buffer_from_slice(&vec![GUARD; len + 16], "dn_u8_output")?;
        let cb = ex.queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let paths = capture_dispatch_paths(|| {
            ex.encode_dn_projection(
                guard.encoder(),
                &mut LinearNaxInput::new(&input, m, case.k),
                &case.weight,
                &out,
                mode,
            )
        })?;
        assert_eq!(
            paths,
            [
                format!("f32_to_bf16 M={} N=1 K=0", m * case.k),
                format!("{label}M={m} N={} K={}", case.n, case.k),
            ]
        );
        guard.end();
        commit_and_wait(cb)?;
        let mut words = read_u32_buffer(&out, len + 16)?;
        assert!(words[len..].iter().all(|&w| w == GUARD));
        words.truncate(len);
        Ok(words.into_iter().map(f32::from_bits).collect())
    };
    let check = || -> Result<()> {
        for shape in [
            SHAPES[5],
            SHAPES[6],
            ("DeltaNet qkv", 8192, 2048, 64),
            ("DeltaNet z", 4096, 2048, 64),
        ] {
            let case = Case::new(&ex, shape)?;
            if shape == SHAPES[5] {
                with_qwen4_u8_flags([true, true, true, true, false], || {
                    run(
                        &case,
                        32,
                        Some(DnU8Gemm::Simd4x1),
                        "gemm_nax_u8_gs64_m64n64_vec ",
                    )
                })?;
                assert!(ex.dn_u8_library.get().is_none());
                assert!(ex.dn_u8_gemm.iter().all(|slot| slot.get().is_none()));
            }
            let rows: &[usize] = if shape == SHAPES[5] || shape == SHAPES[6] {
                &[32, 47, 63, 64, 65, 2047, 2048]
            } else {
                &[33, 127]
            };
            for &m in rows {
                let reference = run(&case, m, None, "gemm_nax_u8_gs64_m64n64_vec_unroll ")?;
                for (mode, label) in [
                    (DnU8Gemm::Simd4x1, "dn_u8_gemm_4x1 "),
                    (DnU8Gemm::Simd2x2, "dn_u8_gemm_2x2 "),
                ] {
                    let values = with_dn_u8_gemm(Some(mode), || run(&case, m, Some(mode), label))?;
                    let name = format!("{} {label}M={m}", shape.0);
                    for (i, (&a, &b)) in reference.iter().zip(&values).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{name} output[{i}]");
                    }
                    case.assert_cpu(&name, &values);
                }
            }
        }
        Ok(())
    };
    with_qwen4_prefill_fast(true, || {
        with_qwen4_u8_flags([true; 5], || with_fast_matmuls(true, check))
    })
}

#[test]
#[ignore = "synthetic full Qwen4 shapes require tiled u8 NA pipelines"]
fn qwen4_u8_g0_cpu_shapes() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    for shape in SHAPES {
        let case = Case::new(&executor, shape)?;
        let view = U8TiledWeight::from_weight(&case.weight).expect("invariant: G0 u8 weight");
        for m in [1, 31, 1024, 2048] {
            // A and C independently switchable: both scalar and vector family
            // members must pass G0, not just the default vector loader.
            for vector in [false, true] {
                let plan = executor
                    .u8_tiled_plan(&view, m, true, vector, true)
                    .expect("invariant: G0 aligned checkpoint shape");
                let label = format!(
                    "{} M={m} {} split={}",
                    shape.0, U8_PIPELINES[plan.pipeline], plan.split_k
                );
                case.assert_cpu(&label, &run_plan(&executor, &case, m, plan)?);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic split-K bound requires tiled u8 NA pipelines"]
fn qwen4_u8_g0_split_k_bound() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    // Include gs128 N32 geometry as well as both production narrow geometries.
    for shape in [SHAPES[0], SHAPES[2], ("gs128 narrow", 256, 8192, 128)] {
        let case = Case::new(&executor, shape)?;
        let view = U8TiledWeight::from_weight(&case.weight).expect("invariant: G0 u8 weight");
        for m in [1, 31, 1024, 2048] {
            for vector in [false, true] {
                let plan = executor
                    .u8_tiled_plan(&view, m, true, vector, false)
                    .expect("invariant: G0 narrow shape");
                let no_split = run_plan(&executor, &case, m, plan)?;
                let split_plan = U8TiledPlan { split_k: 2, ..plan };
                let split = run_plan(&executor, &case, m, split_plan)?;
                case.assert_cpu("no split", &no_split);
                case.assert_cpu("split", &split);
                // Only f32 accumulation association changes, not bf16 inputs.
                // Bound is 100x tighter than G0's relative tolerance.
                assert_error("split vs no split", &no_split, &split, 1e-4, 1e-4);
                let repeated = run_plan(&executor, &case, m, split_plan)?;
                assert!(split
                    .iter()
                    .zip(repeated)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic loader identity requires tiled u8 NA pipelines"]
fn qwen4_u8_g0_loader_matches_t() -> Result<()> {
    let Some(executor) = executor()? else {
        return Ok(());
    };
    for shape in SHAPES {
        let case = Case::new(&executor, shape)?;
        let view = U8TiledWeight::from_weight(&case.weight).expect("invariant: G0 u8 weight");
        let legacy = if view.gs == 64 {
            executor.na_gemm_coop_qb_tiled.as_ref()
        } else {
            executor.na_gemm_coop_qb_tiled_gs128.as_ref()
        }
        .expect("invariant: T pipeline exists on a G0 device");
        for m in [1, 31, 1024, 2048] {
            let input = case.input(&executor, m)?;
            let lhs = executor.private_bf16_buffer(m * case.k, "u8_g0_input_bf16")?;
            let out = executor.uncached_f32_buffer(m * case.n, "u8_g0_T")?;
            let cb = executor.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            let enc = guard.encoder();
            executor.encode_f32_to_bf16(enc, &input, &lhs, m * case.k)?;
            enc.set_compute_pipeline_state(legacy);
            enc.set_buffer(0, Some(&lhs), 0);
            enc.set_buffer(1, Some(view.packed), view.offsets[0]);
            enc.set_buffer(2, Some(view.scales), view.offsets[1]);
            enc.set_buffer(3, Some(view.biases), view.offsets[2]);
            enc.set_buffer(4, Some(&out), 0);
            set_u32_bytes(
                enc,
                5,
                &[m as u32, case.n as u32, case.k as u32, 0],
                "T dims",
            )?;
            enc.dispatch_thread_groups(
                MTLSize::new(m.div_ceil(64) as u64, (case.n / 64) as u64, 1),
                MTLSize::new(128, 1, 1),
            );
            guard.end();
            commit_and_wait(cb)?;
            let reference = read_u32_buffer(&out, m * case.n)?;
            for narrow in [false, true] {
                let plan = executor
                    .u8_tiled_plan(&view, m, narrow, true, false)
                    .expect("invariant: G0 T geometry");
                let values = run_plan(&executor, &case, m, plan)?;
                assert!(
                    reference.iter().zip(values).all(|(&a, b)| a == b.to_bits()),
                    "{} M={m} narrow={narrow}: no-split loader changed T output",
                    shape.0
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic unroll identity requires tiled u8 NA pipelines"]
fn qwen4_u8_g0_unroll_matches_vec() -> Result<()> {
    let Some(mut executor) = executor()? else {
        return Ok(());
    };
    // Include DeltaNet N12288/K2048 and N2048/K4096, HC N8192/K256,
    // all QSA projections, and gs128 affine reuse. Force the 128-thread
    // 64x64 geometry even for narrow N and M=1/31; never split K.
    for shape in SHAPES {
        let case = Case::new(&executor, shape)?;
        let view = U8TiledWeight::from_weight(&case.weight).expect("invariant: G0 u8 weight");
        for m in [1, 31, 2047, 2048] {
            let select = |executor: &MetalExecutor, fast: bool, unroll: bool| {
                with_qwen4_prefill_fast(fast, || {
                    with_qwen4_u8_flags([true, true, true, false, unroll], || {
                        executor
                            .u8_tiled_plan(&view, m, false, true, false)
                            .expect("invariant: G0 aligned checkpoint shape")
                    })
                })
            };
            let reference_plan = select(&executor, true, false);
            let unrolled_plan = select(&executor, true, true);
            let reference_name = format!("gemm_nax_u8_gs{}_m64n64_vec", shape.3);
            assert_eq!(U8_PIPELINES[reference_plan.pipeline], reference_name);
            assert_eq!(
                U8_PIPELINES[unrolled_plan.pipeline],
                format!("{reference_name}_unroll")
            );
            for plan in [reference_plan, unrolled_plan] {
                assert_eq!((plan.bm, plan.bn, plan.split_k), (64, 64, 1));
            }
            assert_eq!(select(&executor, false, true), reference_plan);

            // An unavailable variant must retain the vec pipeline, with the
            // same geometry and scratch requirements, even when enabled.
            let pipeline = executor.qwen4_u8_tiled[unrolled_plan.pipeline].take();
            let fallback = select(&executor, true, true);
            executor.qwen4_u8_tiled[unrolled_plan.pipeline] = pipeline;
            assert_eq!(fallback, reference_plan);

            // run_plan also checks the output guard after masked edge stores.
            let reference = run_plan(&executor, &case, m, reference_plan)?;
            let actual = run_plan(&executor, &case, m, unrolled_plan)?;
            assert_eq!(reference.len(), actual.len());
            for (index, (&expected, &value)) in reference.iter().zip(&actual).enumerate() {
                assert!(expected.is_finite() && value.is_finite());
                assert_eq!(
                    expected.to_bits(),
                    value.to_bits(),
                    "{} M={m} output[{index}]: unrolling changed vec output",
                    shape.0
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic dispatch and scratch require tiled u8 NA pipelines"]
fn qwen4_u8_g0_flags_and_scratch() -> Result<()> {
    let Some(mut executor) = executor()? else {
        return Ok(());
    };
    let hc = Case::new(&executor, SHAPES[0])?;
    let gate = Case::new(&executor, SHAPES[2])?;
    let up = Case::new(&executor, SHAPES[3])?;
    let down = Case::new(&executor, SHAPES[4])?;
    with_qwen4_u8_flags([true; 5], || {
        with_qwen4_prefill_fast(false, || {
            for case in [&hc, &gate, &up, &down] {
                assert!(executor.fast_u8_linear_plan(&case.weight, 1024).is_none());
            }
        });
    });
    with_qwen4_prefill_fast(true, || -> Result<()> {
        for (flags, hc_geometry, shared_geometry) in [
            ([false; 5], None, None),
            ([true, false, false, true, false], Some((32, 32, 2)), None),
            ([false, true, false, true, false], None, Some((64, 64, 1))),
            ([false, false, true, true, false], Some((64, 64, 1)), None),
            (
                [true, true, true, false, false],
                Some((32, 32, 1)),
                Some((32, 64, 1)),
            ),
        ] {
            with_qwen4_u8_flags(flags, || {
                let geometry = |case: &Case| {
                    executor
                        .fast_u8_linear_plan(&case.weight, 1024)
                        .map(|p| (p.bm, p.bn, p.split_k))
                };
                assert_eq!(geometry(&hc), hc_geometry);
                assert_eq!(geometry(&gate), shared_geometry);
            });
        }
        with_qwen4_u8_flags([true; 5], || -> Result<()> {
            for m in [1, 31] {
                assert!(executor.fast_u8_linear_plan(&hc.weight, m).is_none());
            }
            assert_eq!(
                executor
                    .fast_u8_linear_plan(&hc.weight, 2048)
                    .map(|p| p.split_k),
                Some(1)
            );
            let m = 1024;
            let mut keys = std::collections::HashSet::new();
            for case in [&hc, &gate, &up, &down] {
                executor.linear_by_quant_shape_scratch_keys(&case.weight, m, true, &mut keys);
            }
            // Distinct buffers avoid claiming that a conversion of different
            // activations is reusable. Gate/up really share the unchanged input.
            let hc_input = hc.input(&executor, m)?;
            let shared_input = gate.input(&executor, m)?;
            let down_input = down.input(&executor, m)?;
            let hc_out = executor.uncached_f32_buffer(m * hc.n, "u8_g0_hc_out")?;
            let gate_out = executor.uncached_f32_buffer(m * gate.n, "u8_g0_gate_out")?;
            let up_out = executor.uncached_f32_buffer(m * up.n, "u8_g0_up_out")?;
            let down_out = executor.uncached_f32_buffer(m * down.n, "u8_g0_down_out")?;
            let budget = executor.missing_scratch_bytes(&keys)?;
            let (_, before_bytes) = executor.scratch_buffer_stats()?;
            let conversions = executor.linear_by_quant_shape_lhs_conversions();
            let cb = executor.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            assert!(executor.encode_linear_by_quant_shape(
                guard.encoder(),
                &hc_input,
                m,
                hc.k,
                &hc.weight,
                &hc_out,
                true,
            )?);
            let mut prepared = LinearNaxInput::new(&shared_input, m, gate.k);
            for (case, output) in [(&gate, &gate_out), (&up, &up_out)] {
                assert!(executor.encode_linear_by_quant_shape_with_precision(
                    guard.encoder(),
                    &mut prepared,
                    &case.weight,
                    output,
                    Some(TiledPrecision::Fast),
                )?);
            }
            assert!(executor.encode_linear_by_quant_shape(
                guard.encoder(),
                &down_input,
                m,
                down.k,
                &down.weight,
                &down_out,
                true,
            )?);
            assert_eq!(
                executor.linear_by_quant_shape_lhs_conversions() - conversions,
                3
            );
            let (_, after_bytes) = executor.scratch_buffer_stats()?;
            assert!(
                after_bytes - before_bytes <= budget,
                "unbudgeted FAST u8 scratch"
            );
            assert_eq!(
                executor.missing_scratch_bytes(&keys)?,
                0,
                "unused scratch requests"
            );
            guard.end();
            commit_and_wait(cb)?;
            hc.assert_cpu("HC route", &read_f32_buffer(&hc_out, m * hc.n)?);
            gate.assert_cpu(
                "shared gate route",
                &read_f32_buffer(&gate_out, m * gate.n)?,
            );
            up.assert_cpu("shared up route", &read_f32_buffer(&up_out, m * up.n)?);
            down.assert_cpu(
                "shared down route",
                &read_f32_buffer(&down_out, m * down.n)?,
            );

            // Strict/approximate-off decline without conversion or allocation.
            let before = executor.scratch_buffer_stats()?;
            let conversions = executor.linear_by_quant_shape_lhs_conversions();
            let cb = executor.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            for approximate in [false, true] {
                with_verify_strict_override(approximate, || -> Result<()> {
                    let _greedy = install_verify_greedy_scope(true);
                    assert!(!executor.encode_linear_by_quant_shape(
                        guard.encoder(),
                        &hc_input,
                        m,
                        hc.k,
                        &hc.weight,
                        &hc_out,
                        approximate,
                    )?);
                    Ok(())
                })?;
            }
            guard.end();
            commit_and_wait(cb)?;
            assert_eq!(executor.scratch_buffer_stats()?, before);
            assert_eq!(
                executor.linear_by_quant_shape_lhs_conversions(),
                conversions
            );

            let mut shifted = Case {
                weight: hc.weight.clone(),
                inputs: hc.inputs.clone(),
                reference: hc.reference.clone(),
                n: hc.n,
                k: hc.k,
            };
            if let MetalLinearWeightBuffers::AffineQuantized {
                packed,
                packed_offset,
                ..
            } = &mut shifted.weight
            {
                let words = read_u32_buffer(packed, hc.n * hc.k / 4 + 4)?;
                // Preserve all codes, moving the view from +16 to +4 bytes.
                *packed = executor.buffer_from_slice(&words[3..], "u8_g0_shifted_packed")?;
                *packed_offset = 4;
            }
            let view =
                U8TiledWeight::from_weight(&shifted.weight).expect("invariant: shifted u8 weight");
            let scalar = executor
                .u8_tiled_plan(&view, 31, true, true, true)
                .expect("invariant: four-byte alignment accepts scalar member");
            assert_eq!(
                scalar.pipeline % 2,
                0,
                "unaligned uint4 must never be selected"
            );
            shifted.assert_cpu(
                "unaligned scalar",
                &run_plan(&executor, &shifted, 31, scalar)?,
            );

            // Alignment, group metadata, short spans and missing pipelines are
            // checked before scratch allocation or conversion.
            let mut invalid = hc.weight.clone();
            if let MetalLinearWeightBuffers::AffineQuantized { packed_offset, .. } = &mut invalid {
                *packed_offset = 1;
            }
            assert!(executor.fast_u8_linear_plan(&invalid, m).is_none());
            if let MetalLinearWeightBuffers::AffineQuantized { packed_offset, .. } = &mut invalid {
                *packed_offset = 20;
            }
            assert!(
                executor.fast_u8_linear_plan(&invalid, m).is_none(),
                "short view"
            );
            invalid = hc.weight.clone();
            if let MetalLinearWeightBuffers::AffineQuantized { groups, .. } = &mut invalid {
                *groups -= 1;
            }
            assert!(executor.fast_u8_linear_plan(&invalid, m).is_none());
            let plan = executor
                .fast_u8_linear_plan(&hc.weight, m)
                .expect("invariant: eligible HC shape");
            executor.qwen4_u8_tiled[plan.pipeline] = None;
            assert!(executor.fast_u8_linear_plan(&hc.weight, m).is_none());
            let cb = executor.queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            assert!(
                executor.encode_linear_by_quant_shape(
                    guard.encoder(),
                    &hc_input,
                    m,
                    hc.k,
                    &hc.weight,
                    &hc_out,
                    true,
                )?,
                "missing A pipeline must fall back to the existing T kernel"
            );
            guard.end();
            commit_and_wait(cb)?;
            hc.assert_cpu("HC fallback", &read_f32_buffer(&hc_out, m * hc.n)?);
            Ok(())
        })
    })
}
