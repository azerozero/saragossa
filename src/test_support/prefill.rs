//! Single-head CPU oracle for the common prefix of the dense Metal fixtures.

/// Promote the actual f32 inputs before the dot, scale, softmax and V sum.
/// The caller can supply a prefix even when the device sees a longer sequence.
pub(crate) fn attention_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d: usize,
    window: Option<u32>,
) -> Vec<f64> {
    assert!(d > 0 && q.len().is_multiple_of(d));
    assert!(k.len() >= q.len() && v.len() >= q.len() && window != Some(0));
    let scale = (d as f64).sqrt().recip();
    let mut output = vec![0.0; q.len()];
    for (pos, query) in q.chunks_exact(d).enumerate() {
        let start = window.map_or(0, |w| (pos + 1).saturating_sub(w as usize));
        let range = start * d..(pos + 1) * d;
        let mut scores: Vec<_> = k[range.clone()]
            .chunks_exact(d)
            .map(|key| {
                query
                    .iter()
                    .zip(key)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for score in &mut scores {
            *score = (*score - peak).exp();
        }
        let sum = scores.iter().sum::<f64>();
        let row = &mut output[pos * d..(pos + 1) * d];
        for (score, value) in scores.into_iter().zip(v[range].chunks_exact(d)) {
            let weight = score / sum;
            for (out, &x) in row.iter_mut().zip(value) {
                *out += weight * f64::from(x);
            }
        }
    }
    output
}

#[test]
fn causal_and_evicted_uniform_rows() {
    let v = [1., 3., 3., 5., 8., 10., 99., 99.];
    let run = |window| attention_f64(&[0.; 6], &[1.; 8], &v, 2, window);
    assert_eq!(run(None), [1., 3., 2., 4., 4., 6.]);
    assert_eq!(run(Some(2)), [1., 3., 2., 4., 5.5, 7.5]);
}

#[test]
fn scaled_dot_and_stable_softmax() {
    // At position one the scaled scores are 1000 and 1001.
    let k = [2000., 0., 0., 0., 2002., 0., 0., 0.];
    let v = [0., 0., 0., 0., 1., 0., 0., 0.];
    let out = attention_f64(&[1.; 8], &k, &v, 4, None);
    assert!((out[4] - 1.0 / (1.0 + (-1.0_f64).exp())).abs() < 1e-15);
}
