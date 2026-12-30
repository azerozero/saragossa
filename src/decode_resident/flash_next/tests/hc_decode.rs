//! Decode parity against the separate HC dispatches. A missing device or
//! checkpoint must fail an explicitly requested identity run.

use super::*;
use crate::decode_resident::flash_next::hc::{DOWN_CHUNKS, HC_DECODE_DISPATCHES, INJECT_CHUNKS};
use crate::decode_resident::flash_next::session::{MtpInput, StepOutput};
use crate::runtime_flags::{with_qwen4_hc_boundary, with_qwen4_hc_decode_fusion};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Fusion,
    Boundary,
}

impl Mode {
    fn run<R>(self, enabled: bool, run: impl FnOnce() -> R) -> R {
        with_qwen4_hc_boundary(enabled && self == Self::Boundary, || {
            with_qwen4_hc_decode_fusion(enabled && self == Self::Fusion, run)
        })
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Counts {
    fusion: (usize, usize),
    boundary: (usize, usize, usize),
}

fn take_counts() -> Counts {
    Counts {
        fusion: HC_DECODE_DISPATCHES.with(|counts| counts.take()),
        boundary: super::super::hc_boundary::DISPATCHES.with(|counts| counts.take()),
    }
}

fn assert_bits(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] is nonfinite");
        assert_eq!(a.to_bits(), b.to_bits(), "{label}[{i}]");
    }
}

#[test]
#[ignore = "Metal HC identity on synthetic inputs"]
fn hc_decode_fusion_intermediates_bitwise() -> Result<()> {
    check_intermediates(Mode::Fusion)
}

#[test]
#[ignore = "Metal HC boundary identity on synthetic inputs"]
fn hc_boundary_intermediates_bitwise() -> Result<()> {
    for fast in [true, false] {
        crate::metal_backend::with_metal_fast_math_override(fast, || {
            check_intermediates(Mode::Boundary)
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "Metal HC verification identity on synthetic inputs"]
fn hc_boundary_verify_rows_bitwise() -> Result<()> {
    for fast in [true, false] {
        crate::metal_backend::with_metal_fast_math_override(fast, || {
            with_qwen4_hc_boundary(true, || {
                crate::metal_backend::with_row_exact_matmuls(check_verify_rows)
            })
        })?;
    }
    Ok(())
}

fn check_verify_rows() -> Result<()> {
    use super::super::hc::{encode_hc_combine_rows_contig, encode_hc_mix_rows_contig};
    use super::super::hc_boundary::Site;

    let executor = MetalExecutor::new()?;
    let kernels = FlashNextKernels::new(executor.device())?;
    let boundary = kernels
        .hc_boundary
        .as_ref()
        .expect("invariant: HC requested");
    let queue = executor.device().new_command_queue();
    let mut rng = DeterministicF32::new(0x431d_0042);
    for (hidden, lowrank) in [(2048, 256), (2560, 320)] {
        let dims = HcDims {
            hidden,
            hc: 4,
            lowrank,
            eps: 1e-6,
        };
        let width = dims.width();
        let mut weights = HcWeights {
            norm: buffer(&executor, &rng.fill(width, -0.3, 0.3)),
            down: u8_weight(&executor, &mut rng, lowrank + 1, width, 0.02)?.0,
            up: u8_weight(&executor, &mut rng, width + 1, lowrank, 0.05)?.0,
            inject: None,
            up_mix: None,
            inject_bf16: None,
        };
        skip_first_row(&mut weights.down);
        skip_first_row(&mut weights.up);
        for (rows, combine, mixer) in [
            (2, true, false),
            (2, false, false),
            (2, true, true),
            (3, true, false),
            (8, true, false),
        ] {
            weights.inject = (!mixer).then(|| buffer(&executor, &rng.fill(4 * width, -0.02, 0.02)));
            let h = buffer(&executor, &rng.fill(rows * width, -2.0, 2.0));
            let f = buffer(&executor, &rng.fill(rows * hidden, -1.0, 1.0));
            let initial = rng.fill(rows * 4 * INJECT_CHUNKS, -1.0, 1.0);
            let run = |fused: bool| -> Result<_> {
                let mut scratch = super::ple_hc_rows::row_scratch(&executor, rows, dims);
                scratch.inject = buffer(&executor, &initial);
                let out = zeros(&executor, rows * width);
                let x = zeros(&executor, rows * hidden);
                let command = queue.new_command_buffer();
                let encoder = command.new_compute_command_encoder();
                if fused {
                    let site = Site::new(boundary, &executor, dims, &weights, rows)
                        .expect("invariant: eligible verification shape");
                    site.down(encoder, &scratch, &h, combine.then_some((&f, &out)))?;
                    site.mix(encoder, &scratch, &x)?;
                } else {
                    if combine {
                        encode_hc_combine_rows_contig(
                            &kernels, encoder, &scratch, dims, rows, &h, &f, &out,
                        )?;
                    }
                    encode_hc_mix_rows_contig(
                        &kernels,
                        &executor,
                        encoder,
                        &weights,
                        &scratch,
                        dims,
                        rows,
                        if combine { &out } else { &h },
                        &x,
                        false,
                        None,
                        #[cfg(feature = "devtools")]
                        None,
                    )?;
                }
                encoder.end_encoding();
                commit_and_wait(command)?;
                Ok((scratch, out, x))
            };
            let (old, old_h, old_x) = run(false)?;
            let (new, new_h, new_x) = run(true)?;
            for (name, a, b) in [
                ("residual", &new_h, &old_h),
                ("norm", &new.normed, &old.normed),
                ("down", &new.down_partial, &old.down_partial),
                ("injection", &new.inject, &old.inject),
                ("SiLU", &new.low, &old.low),
                ("up", &new.up, &old.up),
                ("mix", &new_x, &old_x),
            ] {
                let n = b.length() as usize / 4;
                assert_bits(
                    &format!("{name} R={rows} H={hidden} combine={combine} mixer={mixer}"),
                    &read_f32_buffer(a, n)?,
                    &read_f32_buffer(b, n)?,
                );
            }
        }
    }
    Ok(())
}

// The oracle and the fused kernels must bind the same byte offsets. Skip
// a sentinel row in each backing allocation on the rank-320 case.
fn skip_first_row(weight: &mut MetalLinearWeightBuffers) {
    let MetalLinearWeightBuffers::AffineQuantized {
        packed_offset,
        scales_offset,
        biases_offset,
        out_dim,
        packed_cols,
        groups,
        ..
    } = weight
    else {
        unreachable!("synthetic u8 projection");
    };
    *out_dim -= 1;
    *packed_offset += (*packed_cols * 4) as u64;
    *scales_offset += (*groups * 2) as u64;
    *biases_offset += (*groups * 2) as u64;
}

fn check_intermediates(mode: Mode) -> Result<()> {
    #[derive(Debug, PartialEq, Eq)]
    enum Case {
        Standard,
        FinalMixer,
        DenseDown,
        DenseUp,
        NoNextNorm,
        NonResident,
    }

    let executor = MetalExecutor::new()?;
    let kernels = mode.run(true, || FlashNextKernels::new(executor.device()))?;
    let mut rng = DeterministicF32::new(0x4843_0035);
    // Each fusion can fall back independently of the other.
    for (hidden, lowrank, case, expected_counts) in [
        (2048, 256, Case::Standard, (1, 1)),
        (2560, 320, Case::Standard, (1, 1)),
        (4096, 64, Case::Standard, (1, 1)),
        (4112, 64, Case::Standard, (0, 1)),
        (2048, 256, Case::FinalMixer, (1, 0)),
        (2048, 256, Case::DenseDown, (1, 0)),
        (2048, 256, Case::DenseUp, (1, 1)),
        (2048, 256, Case::NoNextNorm, (0, 1)),
        (2048, 256, Case::NonResident, (0, 0)),
    ] {
        let dims = HcDims {
            hidden,
            hc: 4,
            lowrank,
            eps: 1.0e-6,
        };
        let width = dims.width();
        let norm = buffer(&executor, &rng.fill(width, -0.3, 0.3));
        let prefix = usize::from(lowrank == 320);
        let (mut down, dense) = u8_weight(&executor, &mut rng, lowrank + prefix, width, 0.02)?;
        let (mut up, dense_up) = u8_weight(&executor, &mut rng, width + prefix, lowrank, 0.05)?;
        if prefix != 0 {
            skip_first_row(&mut down);
            skip_first_row(&mut up);
        }
        let weights = HcWeights {
            norm,
            down: if case == Case::DenseDown {
                executor.resolve_linear_weight_buffers(
                    &LinearWeight::Dense(dense),
                    "flash_next_down_dense",
                )?
            } else {
                down
            },
            up: if case == Case::DenseUp {
                executor.resolve_linear_weight_buffers(
                    &LinearWeight::Dense(dense_up),
                    "flash_next_up_dense",
                )?
            } else {
                up
            },
            inject: (case != Case::FinalMixer)
                .then(|| buffer(&executor, &rng.fill(dims.hc * width, -0.02, 0.02))),
            up_mix: None,
            inject_bf16: None,
        };
        let h = buffer(&executor, &rng.fill(width, -2.0, 2.0));
        let f = buffer(&executor, &rng.fill(hidden, -1.0, 1.0));
        let initial = rng.fill(dims.hc * INJECT_CHUNKS, -1.0, 1.0);
        let run = || -> Result<_> {
            let scratch = HcScratch {
                normed_bf16: None,
                normed: zeros(&executor, width),
                low: zeros(&executor, lowrank),
                up: zeros(&executor, width),
                inject: buffer(&executor, &initial),
                down_partial: zeros(&executor, lowrank * DOWN_CHUNKS),
            };
            let residual = zeros(&executor, width);
            let x = zeros(&executor, hidden);
            let mut decode = HcDecode::new(&kernels, case != Case::NonResident);
            let queue = executor.device().new_command_queue();
            let command = queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            take_counts();
            decode.combine(
                &kernels,
                &executor,
                encoder,
                &scratch,
                dims,
                &h,
                &f,
                &residual,
                (case != Case::NoNextNorm).then_some(&weights),
            )?;
            encode_hc_mix(
                &kernels,
                &executor,
                encoder,
                &weights,
                &scratch,
                dims,
                &residual,
                &x,
                &mut decode,
                #[cfg(feature = "devtools")]
                None,
            )?;
            encoder.end_encoding();
            commit_and_wait(command)?;
            Ok((scratch, residual, x))
        };
        let (old, old_h, old_x) = mode.run(false, run)?;
        assert_eq!(take_counts(), Counts::default(), "{case:?} hidden={hidden}");
        let (new, new_h, new_x) = mode.run(true, run)?;
        let mut expected = Counts::default();
        if mode == Mode::Fusion {
            expected.fusion = expected_counts;
        } else if hidden == 2048 || hidden == 2560 {
            expected.boundary = match case {
                Case::Standard | Case::FinalMixer => (1, 0, 1),
                Case::NoNextNorm => (0, 1, 1),
                Case::DenseDown | Case::DenseUp | Case::NonResident => (0, 0, 0),
            };
        }
        assert_eq!(take_counts(), expected, "{case:?} hidden={hidden}");
        for (label, got, expected) in [
            ("residual", &new_h, &old_h),
            ("norm", &new.normed, &old.normed),
            ("down partials", &new.down_partial, &old.down_partial),
            ("injection partials", &new.inject, &old.inject),
            ("SiLU", &new.low, &old.low),
            ("up", &new.up, &old.up),
            ("mix", &new_x, &old_x),
        ] {
            let len = (expected.length() / 4) as usize;
            assert_bits(
                &format!("{case:?} hidden={hidden} {label}"),
                &read_f32_buffer(got, len)?,
                &read_f32_buffer(expected, len)?,
            );
        }
    }
    Ok(())
}

fn expected_dispatches(layers: usize, ple_layer: usize) -> (usize, usize) {
    let sites = 2 * layers;
    let boundary = usize::from((1..layers).contains(&ple_layer));
    (sites - boundary, sites)
}

fn trunk_counts(mode: Mode, layers: usize, ple: usize) -> Counts {
    let (combined, sites) = expected_dispatches(layers, ple);
    let mut counts = Counts::default();
    match mode {
        Mode::Fusion => counts.fusion = (combined, sites),
        Mode::Boundary => counts.boundary = (combined, sites + 1 - combined, sites + 1),
    }
    counts
}

#[test]
fn hc_boundary_counts_include_the_final_mixer() {
    assert_eq!(trunk_counts(Mode::Boundary, 40, 1).boundary, (79, 2, 81));
    assert_eq!(trunk_counts(Mode::Boundary, 40, 0).boundary, (80, 1, 81));
}

#[test]
fn hc_decode_counts_only_interior_ple_boundaries() {
    assert_eq!(expected_dispatches(4, 0), (8, 8));
    assert_eq!(expected_dispatches(4, 1), (7, 8));
    assert_eq!(expected_dispatches(4, 3), (7, 8));
    assert_eq!(expected_dispatches(4, 4), (8, 8));
    assert_eq!(expected_dispatches(4, 5), (8, 8));
}

pub(super) fn assert_step(got: &StepOutput, expected: &StepOutput) {
    assert_eq!(got.argmax, expected.argmax);
    assert!(got.routing.is_some());
    assert_eq!(got.routing, expected.routing);
    assert_bits(
        "logits",
        got.logits.as_deref().expect("invariant: logits requested"),
        expected
            .logits
            .as_deref()
            .expect("invariant: logits requested"),
    );
    let layers = got.layers.as_ref().expect("invariant: layers requested");
    let reference = expected
        .layers
        .as_ref()
        .expect("invariant: layers requested");
    assert_eq!(layers.len(), reference.len());
    for (i, (a, b)) in layers.iter().zip(reference).enumerate() {
        assert_bits(&format!("layer {i}"), a, b);
    }
    let qsa = got.qsa.as_ref().expect("invariant: QSA captures requested");
    let expected_qsa = expected
        .qsa
        .as_ref()
        .expect("invariant: QSA captures requested");
    assert_eq!(qsa.len(), expected_qsa.len());
    for (a, b) in qsa.iter().zip(expected_qsa) {
        assert_eq!(a.is_some(), b.is_some());
        if let (Some((ids, scores)), Some((want_ids, want_scores))) = (a, b) {
            assert_eq!(ids, want_ids);
            assert_bits("QSA scores", scores, want_scores);
        }
    }
}

#[test]
#[ignore = "Metal HC identity with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn hc_decode_fusion_trunk_and_rollback_bitwise() -> DiagResult {
    check_trunk(Mode::Fusion)
}

#[test]
#[ignore = "Metal HC boundary identity with SARAGOSSA_QWEN4EXP_DIR and SARAGOSSA_QWEN4_DIAG_IDS"]
fn hc_boundary_trunk_and_rollback_bitwise() -> DiagResult {
    check_trunk(Mode::Boundary)
}

fn check_trunk(mode: Mode) -> DiagResult {
    use crate::qwen_loader::qwen4_exp::Qwen4ExpCheckpoint;

    let ids = diag_ids()?;
    let (&last, prefix) = ids
        .split_last()
        .filter(|(_, prefix)| !prefix.is_empty())
        .ok_or("HC identity needs a prefill prefix and a decode token")?;
    let dir = crate::test_support::local_dir("SARAGOSSA_QWEN4EXP_DIR")
        .ok_or("SARAGOSSA_QWEN4EXP_DIR is not set")?;
    let checkpoint = Qwen4ExpCheckpoint::open(&dir)?;
    let expected = trunk_counts(
        mode,
        checkpoint.config.layer_kinds.len(),
        checkpoint.config.ple_layer,
    );
    let guard = crate::MemoryGuard::process();
    let mut session = mode.run(true, || {
        FlashNextSession::open(checkpoint, ids.len() + 2, Some(&guard))
    })?;
    take_counts();
    mode.run(true, || session.prefill(prefix))?;
    assert_eq!(take_counts(), Counts::default(), "prefill");
    let base = session.checkpoint(Some(&guard))?;
    take_counts();
    let reference = mode.run(false, || session.step(last, true, true))?;
    let state = session.state_digest()?;
    let rings = session.raw_ring_bits()?;
    let next = reference.argmax as usize;
    let continuation = mode.run(false, || session.step(next, true, true))?;
    assert_eq!(take_counts(), Counts::default());

    mode.run(true, || -> DiagResult {
        session.restore(&base)?;
        let got = session.step(last, true, true)?;
        assert_eq!(take_counts(), expected);
        assert_step(&got, &reference);
        assert!(session.state_digest()? == state);
        assert!(session.raw_ring_bits()? == rings);
        assert_step(&session.step(next, true, true)?, &continuation);
        assert_eq!(take_counts(), expected);

        // Reject a divergent second row. Sequential verification is a
        // separate reference path even when the decode flag is enabled.
        session.restore(&base)?;
        session.verify_batched = Some(false);
        let rows = session.verify(&[last, usize::from(next == 0)])?;
        assert_eq!(rows[0].argmax, reference.argmax);
        assert_bits(
            "verified residual",
            &rows[0].residual,
            reference
                .layers
                .as_ref()
                .and_then(|v| v.last())
                .ok_or("missing residual")?,
        );
        session.accept(0)?;
        assert_eq!(take_counts(), Counts::default());
        assert!(session.state_digest()? == state);
        assert!(session.raw_ring_bits()? == rings);
        session.mtp_step(MtpInput::Host(&rows[0].residual), next, false, false)?;
        assert_eq!(take_counts(), Counts::default(), "MTP head");
        assert_step(&session.step(next, true, true)?, &continuation);
        assert_eq!(take_counts(), expected);
        Ok(())
    })
}
