//! Isolate activation rounding from f32 reduction order at the two GEMMs.

use crate::quantization::bf16_round;

pub(crate) fn samples(n: usize, mut state: u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608.0 - 1.0
        })
        .collect()
}

pub(crate) fn rhs(n: usize, seed: u32) -> Vec<f32> {
    samples(n, seed)
        .into_iter()
        .map(|x| bf16_round(x / 16.0))
        .collect()
}

pub(crate) fn relative_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let err: f64 = got
        .iter()
        .zip(want)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum();
    let norm: f64 = want.iter().map(|&y| f64::from(y).powi(2)).sum();
    (err / norm).sqrt()
}

#[derive(Clone, Copy)]
enum Operand {
    Exact,
    TiledF32,
    Fast,
    Split,
}

// Sequential f32 oracle and 16-wide partials. The latter model the fragment
// boundaries, not the device's internal addition tree. Both stores are f32.
fn project(x: &[f32], w: &[f32], k: usize, mode: Operand) -> Vec<f32> {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let mut out = Vec::new();
    for row in x.chunks_exact(k) {
        let hi: Vec<_> = row.iter().map(|&v| bf16_round(v)).collect();
        let lo: Vec<_> = row
            .iter()
            .zip(&hi)
            .map(|(v, h)| bf16_round(v - h))
            .collect();
        for b in w.chunks_exact(k) {
            if matches!(mode, Operand::Exact) {
                out.push(dot(row, b));
                continue;
            }
            let a = if matches!(mode, Operand::TiledF32) {
                row
            } else {
                &hi
            };
            let mut sum = 0.0;
            for i in (0..k).step_by(16) {
                let tile = &b[i..i + 16];
                sum += dot(&a[i..i + 16], tile);
                if matches!(mode, Operand::Split) {
                    sum += dot(&lo[i..i + 16], tile);
                }
            }
            out.push(sum);
        }
    }
    out
}

#[test]
fn olala_gemm_precision_stages_cpu() {
    use Operand::{Exact, Fast, Split, TiledF32};
    let (latent, inter) = (384, 768);
    let x = samples(4 * latent, 41);
    let w_in = rhs(inter * latent, 42);
    let w_out = rhs(latent * inter, 43);
    let first = |mode| project(&x, &w_in, latent, mode);
    let expert = |input, hidden| {
        let h: Vec<_> = first(input)
            .into_iter()
            .map(|v| v.max(0.0).powi(2))
            .collect();
        project(&h, &w_out, inter, hidden)
    };
    let exact = first(Exact);
    let linear = |p| relative_l2(&first(p), &exact);
    let (order, fast, split) = (linear(TiledF32), linear(Fast), linear(Split));
    eprintln!("linear relative L2: f32 tiles={order:.3e}, bf16={fast:.3e}, split={split:.3e}");
    assert!(order < 2e-6, "order={order:.3e}");
    assert!(fast > 1e-3, "fast={fast:.3e}");
    assert!(split < fast / 100.0, "split={split:.3e}, fast={fast:.3e}");
    let exact = expert(Exact, Exact);
    let error = |a, b| relative_l2(&expert(a, b), &exact);
    let order = error(TiledF32, TiledF32);
    let latent_only = error(Fast, TiledF32);
    let hidden_only = error(TiledF32, Fast);
    let fast = error(Fast, Fast);
    let split = error(Split, Split);
    eprintln!("expert relative L2: f32 tiles={order:.3e}, latent only={latent_only:.3e}, ReLU2 only={hidden_only:.3e}, both={fast:.3e}, split both={split:.3e}");
    assert!(order < 3e-6, "order={order:.3e}");
    assert!(latent_only > 1e-3, "latent_only={latent_only:.3e}");
    assert!(hidden_only > 1e-3, "hidden_only={hidden_only:.3e}");
    assert!(split < fast / 100.0, "split={split:.3e}, fast={fast:.3e}");
    assert!(split < 3e-5, "split={split:.3e}");
}
