//! Production launch and complete-store checks for the exact-b S1 control.
use super::*;

pub(super) struct ExactControl {
    library: metal::Library,
    split: ComputePipelineState,
}

impl ExactControl {
    pub(super) fn new(rt: &Runtime) -> TestResult<Self> {
        let library = pipelines::compile_library(
            &rt.device,
            &format!(
                "{}{}\n{}",
                flags::nax_source_prelude(),
                include_str!("../../na_gemm.metal"),
                include_str!("../../na_exact.metal")
            ),
            false,
            "na_int8 exact b control",
        )?;
        let split = pipelines::pipeline(&library, &rt.device, "na_exact_split_b_gs64")?;
        Ok(Self { library, split })
    }

    pub(super) fn variant(&self, rt: &Runtime, f: &Fixture, copies: usize) -> TestResult<Variant> {
        let name = format!("gemm_nax_qb_exact_b_u{}_gs64", f.bits);
        Ok(Variant {
            gemm: pipelines::pipeline(&self.library, &rt.device, &name)?,
            name,
            tile: Tile {
                suffix: "",
                bm: 64,
                bn: 64,
                threads: 256,
                separate: false,
                bk: 64,
                device_a: false,
            },
            split: Some(self.split.clone()),
            exact_scales: false,
            activation_g64: false,
            weights: (0..copies)
                .map(|_| WeightBuffers::new(&rt.device, f, true))
                .collect(),
            times: Vec::new(),
            errors: [(0.0, 0.0); 2],
        })
    }
}

/// Fill the entire allocation, including guard rows, before each variant run.
/// All-one bytes are a NaN sentinel; the blit is never part of a timed sample.
pub(super) fn reset_output(rt: &Runtime, output: &BufferRef) -> TestResult {
    let cb = rt.queue.new_command_buffer();
    let blit = cb.new_blit_command_encoder();
    blit.fill_buffer(output, metal::NSRange::new(0, output.length()), 0xff);
    blit.end_encoding();
    commit_and_wait(cb)?;
    Ok(())
}

pub(super) fn written_output(
    output: &BufferRef,
    cells: usize,
    label: &str,
) -> TestResult<Vec<f32>> {
    let values = read_shared::<f32>(output, output.length() as usize / 4)?;
    for (i, value) in values[..cells].iter().enumerate() {
        assert!(
            value.is_finite(),
            "{label}: unwritten/nonfinite output cell {i}"
        );
    }
    assert!(
        values[cells..].iter().all(|v| v.to_bits() == u32::MAX),
        "{label}: wrote past the logical output"
    );
    Ok(values[..cells].to_vec())
}

pub(super) fn validate(rt: &Runtime, control: &ExactControl) -> TestResult {
    let executor = MetalExecutor::new()?;
    let _barriers = install_dispatch_barrier_scope();
    crate::runtime_flags::metal_flags::with_na_exact_variant(Some('b'), || -> TestResult {
        for bits in [4, 8] {
            for (n, k) in ROUTED_SHAPES {
                let f = Fixture::synthetic(n, k, bits)?;
                let variant = control.variant(rt, &f, 1)?;
                let WeightBuffers::Exact {
                    packed,
                    scales,
                    biases,
                } = &variant.weights[0]
                else {
                    return Err("exact-b control needs original affine weights".into());
                };
                for m in [32, 64, 65, 128] {
                    let scratch = Scratch::new(&rt.device, &na_exact_input(m, k), m, n, k);
                    let production = na_exact_zeroed(&rt.device, scratch.out.length() as usize);
                    reset_output(rt, &production)?;
                    let cb = rt.queue.new_command_buffer();
                    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
                    executor.encode_affine_qmm_na_exact_buffers(
                        guard.encoder(),
                        &scratch.x,
                        packed,
                        0,
                        scales,
                        0,
                        biases,
                        0,
                        &production,
                        m,
                        k,
                        n,
                        64,
                        bits,
                    )?;
                    guard.end();
                    commit_and_wait(cb)?;
                    let expected = written_output(&production, m * n, "production exact-b")?;
                    // Both timed stages must agree with the complete production dispatch.
                    for gemm_only in [false, true] {
                        reset_output(rt, &scratch.out)?;
                        if gemm_only {
                            rt.once(|enc| variant.prepare(enc, rt, &scratch, [m, n, k]))?;
                            rt.once(|enc| variant.encode_gemm(enc, rt, &scratch, [m, n, k], 0))?;
                        } else {
                            rt.once(|enc| variant.encode(enc, rt, &scratch, [m, n, k], 0))?;
                        }
                        let actual = written_output(&scratch.out, m * n, &variant.name)?;
                        for (i, (got, want)) in actual.iter().zip(&expected).enumerate() {
                            assert_eq!(got.to_bits(), want.to_bits(),
                                "exact-b u{bits}, M={m}, N={n}, K={k}, cell={i}, GEMM-only={gemm_only}");
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "S1 exact-b complete stores and production identity; GPU lock required"]
fn na_int8_exact_b_control_matches_production() -> TestResult {
    let rt = Runtime::new()?;
    validate(&rt, &ExactControl::new(&rt)?)
}
