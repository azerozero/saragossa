use super::*;

// Both final channel tiles are short and fewer than eight SIMD groups
// have slices to sum in either reduction.
const SHORT_TAIL: Dims = Dims {
    hidden: 68,
    experts: 256,
    top_k: 6,
    latent: 36,
    inter: 32,
    shared_inter: 48,
};

/// Mirror the eight SIMD groups and the pairwise tree in olala_decode_reduce.
fn reduce_slices(parts: impl Iterator<Item = f32>) -> f32 {
    let mut sums = [0.0; 8];
    for (i, partial) in parts.enumerate() {
        sums[i % 8] += partial;
    }
    let [a, b, c, d, e, f, g, h] = sums;
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

/// Keep the same ReLU² activations for the ordered tree, two possible
/// arrival orders of the old atomics and the per-expert reference.
#[test]
fn olala_moe_decode_slice_drift_cpu() {
    use crate::olala_ref::tests::gemm::{relative_l2, rhs, samples};

    for (width, slice, slots) in [(768, ROUTED_SLICE, 6), (1536, SHARED_SLICE, 1)] {
        let activations: Vec<_> = samples(width * slots, 17)
            .into_iter()
            .map(|x| x.max(0.0).powi(2))
            .collect();
        let out = rhs(64 * width * slots, 23);
        let mut reference = Vec::new();
        let mut forward = Vec::new();
        let mut reverse = Vec::new();
        let mut ordered = Vec::new();
        for channel in out.chunks_exact(width * slots) {
            let mut partials = Vec::new();
            let mut sum = 0.0;
            for (slot, (h, w)) in activations
                .chunks_exact(width)
                .zip(channel.chunks_exact(width))
                .enumerate()
            {
                let weight = if slots == 1 {
                    1.0
                } else {
                    (slot + 1) as f32 / 21.0
                };
                sum += weight * h.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
                for (hs, ws) in h.chunks_exact(slice).zip(w.chunks_exact(slice)) {
                    let mut v = [0.0_f32; 4];
                    for (i, (&a, &b)) in hs.iter().zip(ws).enumerate() {
                        v[i % 4] = a.mul_add(b, v[i % 4]);
                    }
                    partials.push(weight * ((v[0] + v[1]) + (v[2] + v[3])));
                }
            }
            reference.push(sum);
            forward.push(partials.iter().sum());
            reverse.push(partials.iter().rev().sum());
            ordered.push(reduce_slices(partials.into_iter()));
        }
        let a = relative_l2(&forward, &reference);
        let b = relative_l2(&reverse, &reference);
        let c = relative_l2(&ordered, &reference);
        eprintln!("CPU MoE {slots} x {width}, slices of {slice}, relative L2 forward={a:.3e}, reverse={b:.3e}, tree={c:.3e}");
        assert!(a < 5e-6 && b < 5e-6 && c < 5e-6);
    }
}

#[test]
fn olala_moe_decode_grid_guards() {
    let d = Dims {
        hidden: 1536,
        experts: 256,
        top_k: 6,
        latent: 384,
        inter: 768,
        shared_inter: 1536,
    };
    assert_eq!(d.fused_grid(Pass::new(1, false)), Some([80, 240, 60, 192]));
    assert_eq!(d.slice_counts(), [144, 96]);
    assert_eq!(d.activation_rows(1, true), [12, 96]);
    assert_eq!(d.activation_rows(1, false), [1, 1]);
    assert_eq!(d.activation_rows(1024, true), [1024, 1024]);
    assert_eq!(SHORT_TAIL.fused_grid(Pass::Decode), Some([37, 9, 5, 9]));
    assert_eq!(SHORT_TAIL.slice_counts(), [6, 3]);
    assert_eq!(SHORT_TAIL.activation_rows(1, true), [2, 5]);
    for rows in [1, 2, 256, 1024] {
        assert_eq!(d.fused_grid(Pass::new(rows, true)), None);
    }
    assert_eq!(d.fused_grid(Pass::new(2, false)), None);
    for unsupported in [
        Dims { hidden: 1535, ..d },
        Dims { latent: 513, ..d },
        Dims { experts: 257, ..d },
        Dims { top_k: 9, ..d },
        Dims { inter: 752, ..d },
        Dims {
            shared_inter: 1512,
            ..d
        },
    ] {
        assert_eq!(unsupported.fused_grid(Pass::Decode), None);
        assert_eq!(unsupported.activation_rows(1, true), [1, 1]);
    }
}

/// Exercise both production widths and short channel tiles with all 256 gate rows.
#[cfg(feature = "devtools")]
#[test]
#[ignore = "Metal GPU, synthetic Olala expert slices and dispatch counts"]
fn olala_moe_decode_dispatches_synthetic() -> Result<()> {
    // Limit synthetic weights to three slices per routed expert.
    check_decode_dispatches(Dims {
        hidden: 1536,
        experts: 256,
        top_k: 6,
        latent: 384,
        inter: 96,
        shared_inter: 1536,
    })?;
    check_decode_dispatches(SHORT_TAIL)
}

#[cfg(feature = "devtools")]
fn check_decode_dispatches(d: Dims) -> Result<()> {
    use super::super::{experts_buffers, upload, weights, Kernels, OlalaFast, ScratchPool};
    use crate::metal_backend::{
        commit_and_wait, decode_profile_thread_dispatches, read_f32_buffer, EncoderEndGuard,
    };
    use crate::olala_ref::tests::gemm::{relative_l2, rhs, samples};
    use crate::runtime_flags::pairwise::{Case, Guard};

    let fast = OlalaFast {
        moe_decode: true,
        ..OlalaFast::XP
    };
    let executor = MetalExecutor::new()?;
    let kernels = Kernels::new(&executor, fast, false)?;
    let queue = executor.device().new_command_queue();
    let dense =
        |rows, cols, seed| weights(&executor, rows, cols, &rhs(rows * cols, seed), true, None);
    let x = upload(&executor, &samples(d.hidden, 101));
    let y = upload(&executor, &samples(d.hidden, 102));
    // Five guaranteed choices in reverse ID order. The sixth and seventh
    // are tied across SIMD lanes. A selection bias must never enter the sum.
    let mut bias = vec![0.0; d.experts];
    let mut gate = samples(d.hidden * d.experts, 47);
    for (rank, e) in [255, 159, 97, 64, 32].into_iter().enumerate() {
        bias[e] = 15.0 - 2.0 * rank as f32;
    }
    for e in [31, 33] {
        bias[e] = 3.0;
        gate[e * d.hidden..(e + 1) * d.hidden].fill(0.0);
    }
    let len = d.experts * d.inter * d.latent;
    let layer = Layer {
        gate: upload(&executor, &gate),
        expert_bias: upload(&executor, &bias),
        down: dense(d.latent, d.hidden, 13)?,
        up: dense(d.hidden, d.latent, 17)?,
        fc_1: dense(d.shared_inter, d.hidden, 19)?,
        fc_2: dense(d.hidden, d.shared_inter, 23)?,
        experts: experts_buffers(&executor, &rhs(len, 37), &rhs(len, 41)),
        geo: [(0.8, 0.02), (0.7, -0.01)],
    };
    let mut moe =
        OlalaMoeMetal::from_layers(executor.into(), kernels, d, 2.45, vec![layer], 1, fast);
    let scratch = moe.scratch(&mut ScratchPool::default())?;
    let _trace = Guard::set(Case::default(), true)?;
    let run = |moe: &OlalaMoeMetal, expected| -> Result<_> {
        let out = upload(&moe.executor, &vec![f32::NAN; d.hidden]);
        let cb = queue.new_command_buffer();
        let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
        let before = decode_profile_thread_dispatches();
        moe.encode(guard.encoder(), 0, [&x, &y, &out], &scratch, Pass::Decode)?;
        guard.end();
        let count = decode_profile_thread_dispatches() - before;
        assert_eq!(count, expected);
        commit_and_wait(cb)?;
        assert_eq!(moe.route(&scratch)?, (vec![31, 32, 64, 97, 159, 255], 0.0));
        Ok((
            read_f32_buffer(&scratch.weights, d.top_k + 1)?,
            read_f32_buffer(&scratch.routed_latent, d.latent)?,
            read_f32_buffer(&scratch.shared, d.hidden)?,
            read_f32_buffer(&out, d.hidden)?,
        ))
    };
    // Share all weights and scratch across the control and repeats.
    let fused = moe.kernels.fused.take();
    let control = run(&moe, 11)?;
    moe.kernels.fused = fused;
    let mut first = None;
    for iteration in 0..8 {
        let got = run(&moe, 4)?;
        assert_eq!(got.0, control.0);
        let routed = relative_l2(&got.1, &control.1);
        let shared = relative_l2(&got.2, &control.2);
        let out = relative_l2(&got.3, &control.3);
        eprintln!("MoE decode {iteration}, dispatches 11 -> 4, relative L2 routed={routed:.3e}, shared={shared:.3e}, residual={out:.3e}");
        assert!(routed < 5e-6 && shared < 5e-6 && out < 5e-6);
        let bits: Vec<_> = [&got.0, &got.1, &got.2, &got.3]
            .into_iter()
            .flatten()
            .map(|x| x.to_bits())
            .collect();
        if let Some(expected) = &first {
            assert_eq!(bits, *expected, "repeat {iteration}");
        } else {
            first = Some(bits);
            let [routed, shared] = d.slice_counts();
            for (buffer, count, output) in [
                (&scratch.h, routed, &got.1),
                (&scratch.shared_h, shared, &got.2),
            ] {
                let width = output.len();
                let parts = read_f32_buffer(buffer, count * width)?;
                for (c, value) in output.iter().enumerate() {
                    let want = reduce_slices(parts.chunks_exact(width).map(|row| row[c]));
                    assert_eq!(
                        value.to_bits(),
                        want.to_bits(),
                        "width {width}, channel {c}"
                    );
                }
            }
        }
    }
    Ok(())
}
