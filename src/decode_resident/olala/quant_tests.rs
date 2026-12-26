//! Oracles of the load-time affine quantization (`quant.rs`).
//!
//! Tolerances pre-registered on 9 Dec. 2026, before any comparison:
//!
//! - kernels (synthetic, no weights): each affine expert kernel equals, bit
//!   for bit, the f32 kernel it mirrors run on the dequantized weights (same
//!   sums, same order; the dequantized value is `OlalaAffine::dequantize`);
//! - session (real weights, ignored): the quantized default (affine dense
//!   matmuls and experts) against the exact kernels on the same dequantized
//!   weights, prefill of 600 tokens in chunks of 256 then 8 decode steps:
//!   KL < 5e-3 per call, mean < 1e-4, argmax identical unless the exact
//!   top-2 margin is under 0.51 nat. Only the dense affine matmuls change the
//!   order of sums there; thresholds are the v2/v3 ones of the bf16 levers.

use metal::Buffer;

use super::{bind, dispatch, moe, pipelines, set_value, upload as buffer};
use crate::metal_backend::{commit_and_wait, read_f32_buffer, EncoderEndGuard, MetalExecutor};
use crate::qwen_loader::olala::{quantize_rows, OlalaAffine};

/// Deterministic values in [-1, 1) (xorshift), a few outliers per group.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
            if i % 61 == 0 {
                4.0 * v
            } else {
                v
            }
        })
        .collect()
}

/// Runs one dispatch of `pipeline` over `buffers` (bound from 0), `dims` at
/// `dims_at`, then `extra` buffers after it.
#[allow(clippy::too_many_arguments)]
fn run(
    executor: &MetalExecutor,
    pipeline: &metal::ComputePipelineState,
    buffers: &[&Buffer],
    dims: [u32; 4],
    extra: &[&Buffer],
    groups: (usize, usize),
    threads: usize,
) {
    let queue = executor.device().new_command_queue();
    let command_buffer = queue.new_command_buffer().to_owned();
    let encoder = command_buffer.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(encoder);
    encoder.set_compute_pipeline_state(pipeline);
    bind(encoder, buffers);
    let at = buffers.len() as u64;
    set_value(encoder, at, &dims);
    for (k, b) in extra.iter().enumerate() {
        encoder.set_buffer(at + 1 + k as u64, Some(b), 0);
    }
    dispatch(encoder, groups, threads);
    drop(guard);
    commit_and_wait(&command_buffer).expect("invariant: command buffer");
}

fn bits_of(buffer: &Buffer, len: usize) -> Vec<u32> {
    read_f32_buffer(buffer, len)
        .expect("invariant: readable buffer")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn affine_projection_rejects_mismatched_buffer_lengths() -> crate::Result<()> {
    // Three rows of two groups each. Only the packed stride depends on bits.
    for bits in [4, 8] {
        let layout = |words, scales, biases| {
            let a = OlalaAffine {
                rows: 3,
                cols: 128,
                bits,
                packed: vec![0; words],
                scales: vec![0; scales],
                biases: vec![0; biases],
            };
            super::affine_layout(&a, 3, 128)
        };
        let words = 3 * 128 * bits / 32;
        assert_eq!(layout(words, 6, 6)?, (4 * bits, 2));
        for (p, s, b) in [
            (words - 1, 6, 6),
            (words + 1, 6, 6),
            (words, 5, 6),
            (words, 7, 6),
            (words, 6, 5),
            (words, 6, 7),
        ] {
            assert!(
                matches!(layout(p, s, b), Err(crate::InferError::Shape(_))),
                "{bits} bits, {p} packed words, {s} scales, {b} biases"
            );
        }
    }
    Ok(())
}

#[test]
fn affine_concat_and_dequantize_match_fused_quantization() {
    let (a, b) = (values(3 * 128, 1), values(5 * 128, 2));
    for bits in [4, 8] {
        let qa = quantize_rows(&a, 128, bits, false).expect("invariant: quantize a");
        let qb = quantize_rows(&b, 128, bits, false).expect("invariant: quantize b");
        let fused: Vec<f32> = a.iter().chain(&b).copied().collect();
        let whole = quantize_rows(&fused, 128, bits, false).expect("invariant: quantize fused");
        let cat = OlalaAffine::concat(&[&qa, &qb], 10).expect("invariant: concat");
        assert_eq!(cat.packed[..whole.packed.len()], whole.packed[..]);
        assert_eq!(cat.scales[..whole.scales.len()], whole.scales[..]);
        let deq = cat.dequantize(0..10);
        assert!(
            deq[8 * 128..].iter().all(|&v| v == 0.0),
            "zero padding rows"
        );
        let err = deq[..8 * 128]
            .iter()
            .zip(&fused)
            .map(|(d, w)| (d - w).abs())
            .fold(0.0_f32, f32::max);
        // Max error of one step on a [-4, 4] group: 8/15 at 4 bits, 8/255 at 8.
        assert!(err <= 8.0 / ((1 << bits) - 1) as f32, "{bits} bits: {err}");
    }
}

#[test]
#[ignore = "Metal GPU, synthetic bf16 and affine weights"]
fn olala_linear_ragged_tiles_synthetic() -> crate::Result<()> {
    check_ragged_tiles()
}

pub(super) fn check_ragged_tiles() -> crate::Result<()> {
    use crate::quantization::bf16_bits;
    use crate::runtime_flags::metal_flags::qmm_na_fused_tiled_enabled;

    let executor = MetalExecutor::new()?;
    let nax = executor.linear_nax_test_pipelines_available();
    let queue = executor.device().new_command_queue();
    // Select the last K element with a distinct multiplier per input row.
    // Small integers are exact in bf16, including at the last partial tile.
    let rows = 33;
    for (k, n) in [(1536, 7344_usize), (1536, 11908), (384, 1536)] {
        let mut x = vec![0.0_f32; rows * k];
        for (i, row) in x.chunks_exact_mut(k).enumerate() {
            row[k - 1] = (i + 1) as f32;
        }
        let input = buffer(&executor, &x);
        let value = |j: usize| (1 + j % 127) as f32;
        for bits in [16, 4, 8] {
            let weight = if bits == 16 {
                let mut data = vec![0.0; n * k];
                for (j, row) in data.chunks_exact_mut(k).enumerate() {
                    row[k - 1] = value(j);
                }
                super::weights(&executor, n, k, &data, true, None)?
            } else {
                let groups = k / 64;
                let affine = OlalaAffine {
                    rows: n,
                    cols: k,
                    bits,
                    packed: vec![0; n * k * bits / 32],
                    scales: vec![0; n * groups],
                    biases: (0..n * groups)
                        .map(|g| bf16_bits(value(g / groups)))
                        .collect(),
                };
                super::weights(&executor, n, k, &[], true, Some(&affine))?
            };
            let capacity = 64 * n.next_multiple_of(64);
            let out = buffer(&executor, &vec![-1.0_f32; capacity]);
            let cb = queue.new_command_buffer();
            let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
            let before = executor.linear_by_quant_shape_dispatches();
            let mode = super::ProjectionMode {
                nax: Some(super::TiledPrecision::Fast),
                continuous_f32: false,
            };
            super::Projections::new(&executor, rows, 64, mode)?.encode(
                guard.encoder(),
                &input,
                k,
                &weight,
                &out,
            )?;
            guard.end();
            commit_and_wait(cb)?;
            let gemm = bits == 16 || (bits == 8 && n == 1536 && qmm_na_fused_tiled_enabled());
            assert_eq!(
                executor.linear_by_quant_shape_dispatches() - before,
                usize::from(nax && gemm)
            );
            let got = read_f32_buffer(&out, capacity)?;
            for (i, &v) in got[..rows * n].iter().enumerate() {
                assert_eq!(
                    v,
                    (1 + i / n) as f32 * value(i % n),
                    "{bits} bits N={n} at {i}"
                );
            }
            assert!(got[rows * n..].iter().all(|&v| v == -1.0));
        }
    }
    Ok(())
}

#[test]
fn affine_expert_kernels_match_f32_on_dequantized_bitwise() -> crate::Result<()> {
    let executor = MetalExecutor::new()?;
    let (experts, top_k, rows) = (8_usize, 2_usize, 20_usize);
    let (latent, inter) = (192_usize, 128_usize);
    let w_in = values(experts * inter * latent, 3);
    let w_out = values(experts * latent * inter, 4);
    let x = values(rows * latent, 5);
    let h = values(rows * top_k * inter, 6);
    // Expert 0 gets more than 8 slots (several passes of the grouped tile),
    // experts 5 to 7 none; offsets and slots grouped by expert.
    let ids: Vec<u32> = (0..rows * top_k)
        .map(|s| if s % 3 == 0 { 0 } else { (s * 7 % 5) as u32 })
        .collect();
    let mut slots: Vec<u32> = (0..(rows * top_k) as u32).collect();
    slots.sort_by_key(|&s| ids[s as usize]);
    let mut offsets = vec![0_u32; experts + 1];
    for &id in &ids {
        offsets[id as usize + 1] += 1;
    }
    for e in 0..experts {
        offsets[e + 1] += offsets[e];
    }
    let (packed, counts) =
        crate::decode_resident::kernels::count_compiles(|| moe::packed_pipelines(&executor));
    let packed = packed?;
    let grouped = crate::runtime_flags::shared_ops().expert_compile;
    assert_eq!(counts, [if grouped { 1 } else { 2 }, 8, 0]);
    for (bits, [q_in, q_parts, q_in_seq, q_out_seq]) in [4, 8].into_iter().zip(packed) {
        let qi = quantize_rows(&w_in, latent, bits, false).expect("invariant: quantize in");
        let qo = quantize_rows(&w_out, inter, bits, false).expect("invariant: quantize out");
        let di = qi.dequantize(0..qi.rows);
        let dq = qo.dequantize(0..qo.rows);
        let [f_in, f_parts, f_in_seq, f_out_seq] = pipelines(
            &executor,
            moe::SOURCE,
            [
                "olala_expert_in_f32",
                "olala_expert_out_parts_f32",
                "olala_expert_in_seq_f32",
                "olala_expert_out_seq_f32",
            ],
        )?;
        let b = |d: &[f32]| buffer(&executor, d);
        let (xb, hb, idb) = (b(&x), b(&h), buffer(&executor, &ids));
        let (offb, slb) = (buffer(&executor, &offsets), buffer(&executor, &slots));
        let (fib, fob) = (b(&di), b(&dq));
        let (pib, pob) = (buffer(&executor, &qi.packed), buffer(&executor, &qo.packed));
        let (sib, bib) = (buffer(&executor, &qi.scales), buffer(&executor, &qi.biases));
        let (sob, bob) = (buffer(&executor, &qo.scales), buffer(&executor, &qo.biases));
        let moe_dims = [latent as u32, inter as u32, top_k as u32, rows as u32];
        let pairs = rows * top_k;
        let mut failures = Vec::new();
        let mut check = |name: &str, want: &Buffer, got: &Buffer, len: usize| {
            let (w, g) = (bits_of(want, len), bits_of(got, len));
            let n = w.iter().zip(&g).filter(|(a, b)| a != b).count();
            if n > 0 {
                failures.push(format!("{bits} bits {name}: {n} / {len} differ"));
            }
        };
        // Decode in: one thread per (t, j, i).
        let (want, got) = (b(&vec![0.0; pairs * inter]), b(&vec![0.0; pairs * inter]));
        let grid = ((pairs * inter).div_ceil(256), 1);
        run(
            &executor,
            &f_in,
            &[&xb, &fib, &idb, &want],
            moe_dims,
            &[],
            grid,
            256,
        );
        run(
            &executor,
            &q_in,
            &[&xb, &pib, &idb, &got],
            moe_dims,
            &[&sib, &bib],
            grid,
            256,
        );
        check("expert_in", &want, &got, pairs * inter);
        // Decode out parts: one thread per (t, j, c).
        let (want, got) = (b(&vec![0.0; pairs * latent]), b(&vec![0.0; pairs * latent]));
        let grid = ((pairs * latent).div_ceil(256), 1);
        run(
            &executor,
            &f_parts,
            &[&hb, &fob, &idb, &want],
            moe_dims,
            &[],
            grid,
            256,
        );
        run(
            &executor,
            &q_parts,
            &[&hb, &pob, &idb, &got],
            moe_dims,
            &[&sob, &bob],
            grid,
            256,
        );
        check("expert_out_parts", &want, &got, pairs * latent);
        // Prefill grouped in and out.
        let seq_in = [latent as u32, inter as u32, top_k as u32, 0];
        let (want, got) = (b(&vec![0.0; pairs * inter]), b(&vec![0.0; pairs * inter]));
        let grid = (experts, inter.div_ceil(128));
        let fixed = [&xb, &fib, &offb, &slb, &want];
        run(&executor, &f_in_seq, &fixed, seq_in, &[], grid, 128);
        let fixed = [&xb, &pib, &offb, &slb, &got];
        run(
            &executor,
            &q_in_seq,
            &fixed,
            seq_in,
            &[&sib, &bib],
            grid,
            128,
        );
        check("expert_in_seq", &want, &got, pairs * inter);
        let seq_out = [inter as u32, latent as u32, top_k as u32, 0];
        let (want, got) = (b(&vec![0.0; pairs * latent]), b(&vec![0.0; pairs * latent]));
        let grid = (experts, latent.div_ceil(128));
        let fixed = [&hb, &fob, &offb, &slb, &want];
        run(&executor, &f_out_seq, &fixed, seq_out, &[], grid, 128);
        let fixed = [&hb, &pob, &offb, &slb, &got];
        run(
            &executor,
            &q_out_seq,
            &fixed,
            seq_out,
            &[&sob, &bob],
            grid,
            128,
        );
        check("expert_out_seq", &want, &got, pairs * latent);
        assert!(failures.is_empty(), "{failures:?}");
    }
    Ok(())
}

#[test]
#[ignore = "Metal GPU, synthetic u4 and u8 experts"]
fn grouped_affine_experts_match_dequantized_synthetic() -> crate::Result<()> {
    use crate::runtime_flags::{with_shared_ops, SharedOps};
    let ops = SharedOps {
        expert_compile: true,
        ..SharedOps::default()
    };
    with_shared_ops(ops, affine_expert_kernels_match_f32_on_dequantized_bitwise)
}

/// Real weights: quantized default against the exact kernels on the same
/// dequantized weights (tolerances in the module header).
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR, SARAGOSSA_OLALA_GREEDY, SARAGOSSA_OLALA_QUANT_TEST=4|8"]
fn olala_quantized_session_matches_dequantized_exact_real() -> crate::Result<()> {
    use super::session_tests::fingerprint;
    use super::{OlalaFast, OlalaSession, OlalaStateMode};
    use crate::olala_ref::tests::{argmax, env_dir, kl};
    use crate::olala_ref::OlalaReference;
    use crate::qwen_loader::olala::OlalaCheckpoint;
    use crate::MemoryGuard;

    let bits: usize = std::env::var("SARAGOSSA_OLALA_QUANT_TEST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let reference = OlalaReference::new(
        OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR"))?.with_quant_bits(bits)?,
    );
    let text: Vec<usize> = super::session_tests::real_text()
        .into_iter()
        .cycle()
        .take(609)
        .collect();
    let mut calls = vec![text[..600].to_vec()];
    calls.extend(text[600..608].iter().map(|&t| vec![t]));
    assert!(matches!(bits, 4 | 8));
    let play = |fast: OlalaFast| -> crate::Result<Vec<Vec<f32>>> {
        let mut gpu = OlalaSession::with_chunk(
            &reference,
            OlalaStateMode::Upstream,
            &MemoryGuard::disabled(),
            256,
            fast,
        )?;
        let mut logits = Vec::new();
        let mut states = Vec::new();
        let mut token = None;
        gpu.blocks.moe.capture_routes(text.len());
        let paths = super::witness_paths::capture(|| {
            for ids in &calls {
                let output = gpu.logits(ids)?;
                assert!(output.iter().all(|v| v.is_finite()));
                logits.push(output);
                states.push(fingerprint(&gpu.snapshot()?));
            }
            token = Some(gpu.next_token(&text[608..], None)?);
            states.push(fingerprint(&gpu.snapshot()?));
            Ok(())
        })?;
        assert_eq!(gpu.position(), text.len());
        let routes = gpu.blocks.moe.take_routes()?;
        let arm = if fast == OlalaFast::BASELINE {
            for product in ["gather", "scatter"] {
                for (path, count) in [("GroupedSeq", 3), ("Parts", 9)] {
                    let prefix = format!("u{bits}.{product}.{path} ");
                    assert_eq!(
                        paths.iter().filter(|s| s.starts_with(&prefix)).count(),
                        count * reference.checkpoint().config.layer_kinds.len(),
                        "{prefix}"
                    );
                }
            }
            "packed"
        } else {
            "exact"
        };
        let forced: Vec<Vec<_>> = logits
            .iter()
            .map(|row| row.iter().map(|x| x.to_bits()).collect())
            .collect();
        let words = fingerprint(&(forced, states, routes, token));
        eprintln!(
            "olala-quant u{bits} {arm} {words:016x} {:016x}",
            fingerprint(&paths)
        );
        Ok(logits)
    };
    let (exact, quant) = (play(OlalaFast::EXACT)?, play(OlalaFast::BASELINE)?);
    assert_eq!(exact.len(), quant.len());
    let mut kls = Vec::new();
    let mut failures = Vec::new();
    for (call, (e, q)) in exact.iter().zip(&quant).enumerate() {
        assert_eq!(e.len(), q.len(), "call {call}: logits length");
        let d = kl(e, q);
        kls.push(d);
        let (ae, aq) = (argmax(e), argmax(q));
        let mut sorted = e.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let margin = sorted[0] - sorted[1];
        if !d.is_finite() || d >= 5e-3 {
            failures.push(format!("call {call}: KL {d:.3e} ≥ 5e-3"));
        }
        if ae != aq && margin >= 0.51 {
            failures.push(format!(
                "call {call}: argmax {aq} ≠ {ae}, margin {margin:.3}"
            ));
        }
    }
    let mean = kls.iter().sum::<f64>() / kls.len() as f64;
    let max = kls.iter().copied().fold(0.0, f64::max);
    eprintln!(
        "u{bits}: KL mean {mean:.3e} max {max:.3e} over {} calls",
        kls.len()
    );
    if !mean.is_finite() || mean >= 1e-4 {
        failures.push(format!("KL mean {mean:.3e} ≥ 1e-4"));
    }
    assert!(failures.is_empty(), "{failures:?}");
    Ok(())
}

/// Converted checkpoint (`saragossa convert <hf> <out> --bits B --keep-bf16
/// model.embedding.weight,lm_head.weight`) against load-time quantization of
/// the source: same quantized set, identical codes, scales and biases (both
/// go through `quantize_as_convert`).
#[test]
#[ignore = "real weights: SARAGOSSA_OLALA_DIR and SARAGOSSA_OLALA_CONVERTED"]
fn olala_converted_matches_load_time_real() {
    use crate::olala_ref::tests::env_dir;
    use crate::qwen_loader::olala::OlalaCheckpoint;

    let converted = OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_CONVERTED"))
        .expect("invariant: converted checkpoint");
    let bits = converted
        .quant_bits()
        .expect("invariant: quantized checkpoint");
    let live = OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR"))
        .and_then(|c| c.with_quant_bits(bits))
        .expect("invariant: source checkpoint");
    let names: Vec<String> = live.tensor_shapes().map(|(n, _)| n.to_string()).collect();
    let mut failures = Vec::new();
    let mut quantized = 0;
    for name in &names {
        let (a, b) = (
            live.affine(name).expect("invariant: live affine"),
            converted.affine(name).expect("invariant: stored affine"),
        );
        match (a, b) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                quantized += 1;
                if (a.rows, a.cols, a.bits) != (b.rows, b.cols, b.bits)
                    || a.packed != b.packed
                    || a.scales != b.scales
                    || a.biases != b.biases
                {
                    failures.push(format!("{name}: affine differs"));
                }
            }
            (a, b) => failures.push(format!(
                "{name}: quantized live {} converted {}",
                a.is_some(),
                b.is_some()
            )),
        }
    }
    eprintln!("u{bits}: {quantized} quantized tensors compared");
    assert!(failures.is_empty(), "{failures:#?}");
}
