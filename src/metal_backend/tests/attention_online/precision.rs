//! Isolate P rounding from the dot, softcap, normalizer and final bf16 gate.

use super::*;

const D: usize = 128;
const BK: usize = 32;
const CAP: f32 = 150.0;
const SCALE: f32 = 1.0 / D as f32;
type Row = [f32; D];

fn capped(dot: f32) -> f32 {
    (dot * SCALE / CAP).tanh() * CAP
}

/// One full K tile, exact one-term dots and V = [I | 0]. On the last query
/// the first key wins with P[0] = 1, so O[0] exposes 1/sum and O[j]/O[0]
/// exposes the actual MMA operand without instrumenting the shader.
pub(super) fn recover_nax_numerators(
    executor: &MetalExecutor,
    precision: TiledPrecision,
) -> Result<()> {
    let spec = OnlineAttentionSpec {
        heads: 1,
        kv_heads: 1,
        head_dim: D,
        ring: BK,
        lookback: None,
        scale: SCALE,
        softcap: Some(CAP),
    };
    let op = TiledAttention::new(executor, spec, precision)?;
    let mut q = vec![0.0; BK * D];
    let mut k = q.clone();
    let mut v = q.clone();
    let mut p = [0.0; BK];
    for (j, weight) in p.iter_mut().enumerate() {
        q[j * D] = D as f32;
        k[j * D] = -(j as f32) / 8.0;
        v[j * D + j] = 1.0;
        *weight = capped(q[j * D] * k[j * D]).exp();
    }
    let query = executor.buffer_from_f32(&q, "one-term Q")?;
    let keys = executor.buffer_from_f32_as_bf16(&k, "one-term K")?;
    let values = executor.buffer_from_f32_as_bf16(&v, "identity V")?;
    let out = executor.new_f32_buffer(q.len(), "normalized P")?;
    let queue = executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let encoder = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(encoder);
    op.encode(encoder, 0, BK, &query, [&keys, &values], &out)?;
    guard.end();
    commit_and_wait(cb)?;
    assert_eq!(op.dispatches(), (0, 1));
    let data = read_f32_buffer(&out, q.len())?;
    let row = &data[(BK - 1) * D..];
    let got: [f32; BK] = std::array::from_fn(|j| row[j] / row[0]);
    let max_gap = |model: fn(f32) -> f32| {
        got.iter()
            .zip(p)
            .map(|(&a, b)| (a - model(b)).abs())
            .fold(0.0_f32, f32::max)
    };
    let inv_sum = 1.0 / p.iter().sum::<f32>();
    eprintln!(
        "{precision:?}: |1/sum error|={:.3e}, max P error vs f32={:.3e}, vs bf16={:.3e}, vs split={:.3e}",
        (row[0] - inv_sum).abs(), max_gap(std::convert::identity), max_gap(bf16_round),
        max_gap(|x| bf16_round(x) + bf16_round(x - bf16_round(x))),
    );
    assert!((row[0] - inv_sum).abs() < 3e-6);
    let tolerance = match precision {
        TiledPrecision::Fast => 1.0 / 256.0 + 3e-5,
        TiledPrecision::Precise => 3e-5,
    };
    assert_close_eps(&got, &p, tolerance);
    Ok(())
}

/// CPU ablation. The 16-wide partial dots and exp2 model the tile order,
/// not the device's exact reduction tree or transcendental approximations.
/// All three tiled arms share identical f32 scores and running statistics.
fn contexts(q: &Row, keys: &[Row], values: &[Row]) -> [Row; 4] {
    let dot = |k: &Row| q.iter().zip(k).map(|(x, y)| x * y).sum::<f32>();
    let mut exact = [0.0; D];
    let mut weights: Vec<_> = keys.iter().map(|k| capped(dot(k))).collect();
    let peak = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    weights.iter_mut().for_each(|s| *s = (*s - peak).exp());
    let sum = weights.iter().sum::<f32>();
    for (p, v) in weights.iter().zip(values) {
        for c in 0..D {
            exact[c] += (p / sum) * v[c];
        }
    }

    let (mut max, mut total) = (f32::NEG_INFINITY, 0.0);
    let mut full = [0.0; D];
    let mut fast = full;
    let mut split = full;
    for (ks, vs) in keys.chunks(BK).zip(values.chunks(BK)) {
        let scores: Vec<_> = ks
            .iter()
            .map(|k| {
                let dot = q
                    .chunks_exact(16)
                    .zip(k.chunks_exact(16))
                    .map(|(x, y)| x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>())
                    .sum::<f32>();
                (dot * SCALE / CAP).tanh() * (CAP * std::f32::consts::LOG2_E)
            })
            .collect();
        let next = scores.iter().copied().fold(max, f32::max);
        let factor = (max - next).exp2();
        max = next;
        total *= factor;
        for x in full.iter_mut().chain(&mut fast).chain(&mut split) {
            *x *= factor;
        }
        // The kernel adds the correction after the high product for each
        // 16-key fragment, before loading the next V fragment.
        for (frag, v) in scores.chunks(16).zip(vs.chunks(16)) {
            let mut residual = [0.0; 16];
            let mut subtotal = 0.0;
            for ((s, row), lo) in frag.iter().zip(v).zip(&mut residual) {
                let p = (s - max).exp2();
                subtotal += p;
                let hi = bf16_round(p);
                *lo = bf16_round(p - hi);
                for c in 0..D {
                    full[c] += p * row[c];
                    fast[c] += hi * row[c];
                    split[c] += hi * row[c];
                }
            }
            total += subtotal;
            for (lo, row) in residual.iter().zip(v) {
                for c in 0..D {
                    split[c] += lo * row[c];
                }
            }
        }
    }
    [
        exact,
        full.map(|x| x / total),
        fast.map(|x| x / total),
        split.map(|x| x / total),
    ]
}

#[test]
fn tiled_attention_precision_stages_cpu() {
    // Two correlated heads over the same K/V make cancellation visible.
    // All inputs are bf16 before either dot, just like the resident ring.
    let mut state = 0x5eed_u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state as i32 as f32) / 2147483648.0
    };
    let keys: Vec<Row> = (0..512)
        .map(|_| std::array::from_fn(|_| bf16_round(2.0 * sample())))
        .collect();
    let values: Vec<Row> = (0..512)
        .map(|_| std::array::from_fn(|_| bf16_round(sample())))
        .collect();
    let mut ctx = [0.0_f64; 4];
    let mut diff = ctx;
    let mut flips = [0_usize; 4];
    for _ in 0..16 {
        let q = std::array::from_fn(|_| bf16_round(16.0 * sample()));
        let noise = q.map(|x| bf16_round(x + 0.5 * sample()));
        let a = contexts(&q, &keys, &values);
        let b = contexts(&noise, &keys, &values);
        for c in 0..D {
            let delta = |i: usize| bf16_round(a[i][c]) - 0.98 * bf16_round(b[i][c]);
            // Index 0 holds the reference norm, 1..4 the error norms.
            ctx[0] += f64::from(a[0][c]).powi(2);
            diff[0] += f64::from(delta(0)).powi(2);
            for i in 1..4 {
                ctx[i] += f64::from(a[i][c] - a[0][c]).powi(2);
                diff[i] += f64::from(delta(i) - delta(0)).powi(2);
                flips[i] += usize::from(bf16_round(a[i][c]) != bf16_round(a[0][c]));
            }
        }
    }
    for (i, label) in [(1, "f32"), (2, "bf16"), (3, "split")] {
        eprintln!(
            "{label} P: context rel L2={:.3e}, bf16 crossings={}/{}, differential rel L2={:.3e}",
            (ctx[i] / ctx[0]).sqrt(),
            flips[i],
            16 * D,
            (diff[i] / diff[0]).sqrt()
        );
    }
    // Check an order-of-magnitude separation, not a particular CPU's ulps.
    assert!(ctx[1] < ctx[2] * 0.01, "ctx={ctx:?}");
    assert!(ctx[3] < ctx[2] * 0.01, "ctx={ctx:?}");
    assert!(flips[3] * 10 < flips[2], "flips={flips:?}");
    assert!(diff[3] < diff[2] * 0.1, "diff={diff:?}");
}
