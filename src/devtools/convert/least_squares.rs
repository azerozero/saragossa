//! Affine scale and bias fitted by least squares, MLX gs64 format unchanged.
//!
//! Port of `tools/quant/opt_quant.py`. Per group, three candidates are
//! compared on the squared error of the reconstruction `q·scale + bias` read by
//! the loader, and the best is kept (tie: order below):
//!
//! 1. the bf16 min-max of [`quantize_affine_bitstream_bf16`] (output of `--minmax`);
//! 2. the `mx.quantize` grid (`affine_quantize`,
//!    `mlx/backend/metal/kernels/quantized.h`), parameters rounded to bf16 and codes
//!    recomputed against them, like the `e0` of `opt_quant.fit`;
//! 3. 8 alternations codes ↔ normal equations starting from (2), rounded to bf16;
//! 4. the "zero grid" of [`zero_grid`]: bias −k·s, k an integer, fitted
//!    from (2) and (3), kept only if it reduces the error.
//!
//! The result is therefore never worse than either min-max. Known differences
//! from `opt_quant.py`: normal equations in f64 (f32 in MLX) and
//! candidate (1) in addition. The alternation is a local descent: on a grid
//! where some codes stay unused, it can stop before the exact
//! optimum. The scale can be negative (MLX produces such scales): only zero is
//! degenerate.

use crate::quantization::{bf16_bits, bf16_value, quantize_affine_bitstream_bf16, QuantError};
use crate::{InferError, Result};

/// Codes ↔ parameters iterations, as in `opt_quant.fit`.
const ITERS: usize = 8;

/// Codes `clip(round((w − b)/s), 0, levels)` of a group, division in f64
/// like the min-max; a zero scale gives zero codes.
pub(super) fn codes(values: &[f32], scale: f64, bias: f64, levels: f64, out: &mut [u32]) {
    for (code, &value) in out.iter_mut().zip(values) {
        *code = if scale == 0.0 {
            0
        } else {
            ((f64::from(value) - bias) / scale)
                .round()
                .clamp(0.0, levels) as u32
        };
    }
}

/// `Σ(w − (q·s + b))²`, f32 reconstruction like the loader.
fn group_error(values: &[f32], codes: &[u32], scale: f32, bias: f32) -> f64 {
    values
        .iter()
        .zip(codes)
        .map(|(&value, &code)| f64::from(value - (code as f32 * scale + bias)).powi(2))
        .sum()
}

/// `(scale, bias)` f32 of `affine_quantize` (MLX, bits ≥ 2), to the letter:
/// `w_max` starts at 0, the scale takes the sign of the edge with the largest
/// absolute value and the bias is that edge, unless it falls on code 0.
pub(super) fn mlx_params(values: &[f32], levels: f32) -> (f32, f32) {
    let (w_min, w_max) = values
        .iter()
        .fold((f32::MAX, 0.0_f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let scale = ((w_max - w_min) / levels).max(1.0e-7);
    let side = w_min.abs() > w_max.abs();
    let scale = if side { scale } else { -scale };
    let edge = if side { w_min } else { w_max };
    let q0 = (edge / scale).round();
    if q0 == 0.0 {
        (scale, 0.0)
    } else {
        (edge / q0, edge)
    }
}

/// Rounds `x` to `p` significant bits (1 ≤ p ≤ 24), to nearest.
fn round_significand(x: f32, p: u32) -> f32 {
    let drop = 24 - p;
    if drop == 0 {
        return x;
    }
    f32::from_bits((x.to_bits() + (1 << (drop - 1))) & !((1 << drop) - 1))
}

/// "Zero grid" candidate: bias constrained to −k·s (k an integer), so that
/// code k reconstructs 0. An input column with near-zero weights but a
/// super-activation (Mistral-7B v0.3, `layers.1.mlp.down_proj`, column 7310)
/// otherwise pays for every bias shift at `E[x²]` ≈ 2290 times its weight.
///
/// For each k taken from the starts `starts` (`round(−b/s)`), the scale is
/// fitted by least squares (weighted by `weight`) with k fixed, then two
/// roundings are evaluated by `eval`: bf16 scale and bias −k·s rounded to bf16
/// (zero within half an ulp), or a truncated scale so that −k·s is exact in
/// bf16 (exact zero). Returns the best according to `eval`, codes in `q`.
pub(super) fn zero_grid(
    values: &[f32],
    weight: Option<&[f64]>,
    starts: [(f64, f64); 2],
    levels: f64,
    q: &mut [u32],
    mut eval: impl FnMut(f32, f32, &mut [u32]) -> Option<(u16, u16, f64)>,
) -> Option<(u16, u16, f64)> {
    let mut best: Option<((f32, f32), f64)> = None;
    let mut seen = [f64::NAN; 2];
    for (slot, (s0, b0)) in starts.into_iter().enumerate() {
        if s0 == 0.0 || !s0.is_finite() || !b0.is_finite() {
            continue;
        }
        let k = (-b0 / s0).round().clamp(0.0, levels);
        if seen.contains(&k) {
            continue;
        }
        seen[slot] = k;
        let mut s = s0;
        for _ in 0..ITERS {
            codes(values, s, -k * s, levels, q);
            let (mut num, mut den) = (0.0, 0.0);
            for (j, (&code, &value)) in q.iter().zip(values).enumerate() {
                let (a, d) = (weight.map_or(1.0, |w| w[j]), f64::from(code) - k);
                num += a * d * f64::from(value);
                den += a * d * d;
            }
            let s1 = num / den;
            if den > 0.0 && s1 != 0.0 && s1.is_finite() {
                s = s1;
            }
        }
        let s = s as f32;
        // Exact zero: k = 2^t·odd; scale with 8 − bits(odd) significant
        // bits (at least 1: a power of two only shifts
        // the odd part, even at 8 bits), product k·s exact on the 8 bits of bf16.
        let odd = (k as u32) >> (k as u32).trailing_zeros().min(31);
        let p = 8_u32.saturating_sub(32 - odd.leading_zeros()).max(1);
        let exact = round_significand(s, p);
        for scale in [bf16_value(bf16_bits(s)), exact] {
            let bias = -(k as f32 * scale);
            if let Some(cand) = eval(scale, bias, q) {
                if best.is_none_or(|(_, e)| cand.2 < e) {
                    best = Some(((scale, bias), cand.2));
                }
            }
        }
    }
    let ((scale, bias), _) = best?;
    eval(scale, bias, q)
}

/// Finite bf16 parameters `(scale bits, bias bits, codes, error)` of a group.
fn candidate(
    values: &[f32],
    scale: f32,
    bias: f32,
    levels: f64,
    q: &mut [u32],
) -> Option<(u16, u16, f64)> {
    let (s_bits, b_bits) = (bf16_bits(scale), bf16_bits(bias));
    let (s, b) = (bf16_value(s_bits), bf16_value(b_bits));
    if !(s.is_finite() && b.is_finite() && (levels as f32 * s + b).is_finite()) {
        return None;
    }
    codes(values, f64::from(s), f64::from(b), levels, q);
    Some((s_bits, b_bits, group_error(values, q, s, b)))
}

/// Quantizes `data` (`[rows, cols]`) to affine u4/u8 gs64: best of the
/// candidates described at the top of the module, group by group. Same outputs as
/// [`quantize_affine_bitstream_bf16`]; the reported error is that of the
/// retained output.
///
/// # Errors
///
/// Returns the min-max error, or rejects a width other than 4 or 8 bits.
pub(crate) fn quantize_affine_ls_bf16(
    data: &[f32],
    cols: usize,
    group_size: usize,
    bits: usize,
    packed: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
) -> Result<QuantError> {
    ls_impl(data, cols, group_size, bits, packed, scales, biases, true)
}

/// Body of [`quantize_affine_ls_bf16`]; `zero = false` removes candidate
/// (4), to compare bit for bit in tests.
#[allow(clippy::too_many_arguments)]
fn ls_impl(
    data: &[f32],
    cols: usize,
    group_size: usize,
    bits: usize,
    packed: &mut [u32],
    scales: &mut [u16],
    biases: &mut [u16],
    zero: bool,
) -> Result<QuantError> {
    if !matches!(bits, 4 | 8) {
        return Err(InferError::Config(format!(
            "least squares: unsupported width {bits} bits (4 or 8)"
        )));
    }
    quantize_affine_bitstream_bf16(data, cols, group_size, bits, packed, scales, biases)?;
    let levels = f64::from((1_u32 << bits) - 1);
    let lanes = 32 / bits;
    let mask = (1_u32 << bits) - 1;
    let words_per_group = group_size / lanes;
    let groups = cols / group_size;
    let n = group_size as f64;
    let mut best_q = vec![0_u32; group_size];
    let mut q = vec![0_u32; group_size];
    let mut error = QuantError::default();
    for (index, values) in data.chunks_exact(group_size).enumerate() {
        let (row, group) = (index / groups, index % groups);
        let word0 = row * (cols / lanes) + group * words_per_group;
        let words = &mut packed[word0..word0 + words_per_group];
        for (lane, code) in best_q.iter_mut().enumerate() {
            *code = (words[lane / lanes] >> ((lane % lanes) * bits)) & mask;
        }
        let mut best = (
            scales[index],
            biases[index],
            group_error(
                values,
                &best_q,
                bf16_value(scales[index]),
                bf16_value(biases[index]),
            ),
        );
        let minmax = best;
        let mut keep = |cand: Option<(u16, u16, f64)>, q: &[u32], best_q: &mut [u32]| {
            if let Some(cand) = cand.filter(|cand| cand.2 < best.2) {
                best = cand;
                best_q.copy_from_slice(q);
            }
        };
        let (ms, mb) = mlx_params(values, levels as f32);
        keep(candidate(values, ms, mb, levels, &mut q), &q, &mut best_q);
        // Start of the alternation: the MLX grid rounded to bf16, like opt_quant.
        let (mut s, mut b) = (
            f64::from(bf16_value(bf16_bits(ms))),
            f64::from(bf16_value(bf16_bits(mb))),
        );
        for _ in 0..ITERS {
            codes(values, s, b, levels, &mut q);
            let (mut sq, mut sqq, mut sw, mut sqw) = (0.0, 0.0, 0.0, 0.0);
            for (&code, &value) in q.iter().zip(values) {
                let (code, value) = (f64::from(code), f64::from(value));
                sq += code;
                sqq += code * code;
                sw += value;
                sqw += code * value;
            }
            let det = n * sqq - sq * sq;
            if det > 0.0 {
                let s1 = (n * sqw - sq * sw) / det;
                if s1 != 0.0 && s1.is_finite() {
                    s = s1;
                    b = (sw - s1 * sq) / n;
                }
            }
        }
        keep(
            candidate(values, s as f32, b as f32, levels, &mut q),
            &q,
            &mut best_q,
        );
        if zero {
            let starts = [(s, b), (f64::from(ms), f64::from(mb))];
            let cand = zero_grid(values, None, starts, levels, &mut q, |s, b, q| {
                candidate(values, s, b, levels, q)
            });
            keep(cand, &q, &mut best_q);
        }
        if best != minmax {
            scales[index] = best.0;
            biases[index] = best.1;
            words.fill(0);
            for (lane, &code) in best_q.iter().enumerate() {
                words[lane / lanes] |= code << ((lane % lanes) * bits);
            }
        }
        error.sum_sq_err += best.2;
        error.sum_sq += values.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    }
    Ok(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dequant(packed: &[u32], scales: &[u16], biases: &[u16], bits: usize) -> Vec<f32> {
        let lanes = 32 / bits;
        let mask = (1_u32 << bits) - 1;
        (0..packed.len() * lanes)
            .map(|i| {
                let code = (packed[i / lanes] >> ((i % lanes) * bits)) & mask;
                code as f32 * bf16_value(scales[i / 64]) + bf16_value(biases[i / 64])
            })
            .collect()
    }

    fn quantize(data: &[f32], bits: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>, QuantError) {
        let groups = data.len() / 64;
        let (mut p, mut s, mut b) = (
            vec![0; data.len() * bits / 32],
            vec![0; groups],
            vec![0; groups],
        );
        let error = quantize_affine_ls_bf16(data, data.len(), 64, bits, &mut p, &mut s, &mut b)
            .expect("invariant: valid group");
        (p, s, b, error)
    }

    /// Exact grids covering the extreme codes, exact bf16 parameters: the optimum
    /// (zero error) is unique up to the symmetry `q ↔ L − q`. Independent
    /// oracle: regression of the values on the constructed codes.
    #[test]
    fn recovers_exact_grids_like_regression_oracle() {
        for (scale, bias, bits) in [(-0.5_f32, 4.0_f32, 4), (0.375, -2.25, 4), (0.0625, -8.0, 8)] {
            let levels = (1_u32 << bits) - 1;
            // u4: all 16 codes (7 coprime with 16); u8: 0, 4, …, 248 then 255.
            let q: Vec<f32> = (0..64_u32)
                .map(|i| match bits {
                    4 => (i * 7) % 16,
                    _ if i == 63 => levels,
                    _ => i * 4,
                } as f32)
                .collect();
            let data: Vec<f32> = q.iter().map(|&q| q * scale + bias).collect();
            let n = 64.0_f64;
            let (sq, sqq): (f64, f64) = q.iter().fold((0.0, 0.0), |(a, b), &v| {
                (a + f64::from(v), b + f64::from(v * v))
            });
            let (sw, sqw): (f64, f64) = q.iter().zip(&data).fold((0.0, 0.0), |(a, b), (&c, &w)| {
                (a + f64::from(w), b + f64::from(c * w))
            });
            let oracle = (n * sqw - sq * sw) / (n * sqq - sq * sq);
            assert_eq!(oracle as f32, scale, "oracle");
            let (p, s, b, error) = quantize(&data, bits);
            assert_eq!(error.sum_sq_err, 0.0, "{scale} {bias}");
            assert_eq!(dequant(&p, &s, &b, bits), data);
            let got = (bf16_value(s[0]), bf16_value(b[0]));
            let mirror = (-scale, bias + levels as f32 * scale);
            assert!(got == (scale, bias) || got == mirror, "{got:?}");
        }
    }

    /// Sparse grids (extreme codes unused): neither bf16 min-max nor the
    /// MLX grid is exact, least squares finds the zero error again.
    /// Independent oracle: the closed regression on the constructed codes gives
    /// the scale up to sign (the solution found may be the mirrored grid
    /// or a shifted one, with the same reconstruction).
    #[test]
    fn least_squares_reach_optimum_missed_by_both_minmax() {
        for (codes_used, scale, bias) in [
            (&[7_u32, 8, 10, 11, 12][..], -0.5_f32, -1.0_f32),
            (&[5, 7, 9, 10][..], -0.25, -1.0),
        ] {
            let q: Vec<f32> = (0..64)
                .map(|i| codes_used[i % codes_used.len()] as f32)
                .collect();
            let data: Vec<f32> = q.iter().map(|&q| q * scale + bias).collect();
            let n = 64.0_f64;
            let (mut sq, mut sqq, mut sw, mut sqw) = (0.0, 0.0, 0.0, 0.0);
            for (&c, &w) in q.iter().zip(&data) {
                let (c, w) = (f64::from(c), f64::from(w));
                (sq, sqq, sw, sqw) = (sq + c, sqq + c * c, sw + w, sqw + c * w);
            }
            let oracle = ((n * sqw - sq * sw) / (n * sqq - sq * sq)) as f32;
            assert_eq!(oracle, scale, "oracle");

            let (mut p0, mut s0, mut b0) = (vec![0; 8], vec![0; 1], vec![0; 1]);
            let mm = quantize_affine_bitstream_bf16(&data, 64, 64, 4, &mut p0, &mut s0, &mut b0)
                .expect("invariant: valid min-max");
            assert!(mm.sum_sq_err > 0.0, "min-max already exact");
            let (ms, mb) = mlx_params(&data, 15.0);
            let mlx = candidate(&data, ms, mb, 15.0, &mut [0; 64]).map_or(f64::INFINITY, |c| c.2);
            assert!(mlx > 0.0, "MLX grid already exact");

            let (p, s, b, error) = quantize(&data, 4);
            assert_eq!(error.sum_sq_err, 0.0, "{codes_used:?}");
            assert_eq!(dequant(&p, &s, &b, 4), data);
            assert_eq!(bf16_value(s[0]).abs(), oracle.abs());
        }
    }

    /// Constant group: reconstructed exactly (zero codes or bias only).
    #[test]
    fn constant_group_is_exact() {
        let (p, s, b, error) = quantize(&[2.0; 64], 4);
        assert_eq!(error.sum_sq_err, 0.0);
        assert_eq!(dequant(&p, &s, &b, 4), vec![2.0; 64]);
    }

    /// The MLX grid is that of `affine_quantize` (edge with the largest absolute
    /// value, negative scale), values computed by hand.
    #[test]
    fn mlx_params_follow_metal_kernel() {
        let values: Vec<f32> = (0..64).map(|i| -3.0 + 0.5 * (i % 15) as f32).collect();
        // w_min = −3, w_max = 4: edge 4, scale −7/15, q0 = round(4 / −7/15) = −9.
        assert_eq!(mlx_params(&values, 15.0), (4.0 / -9.0, 4.0));
        // All positive: w_max starts at 0 but w_min stays the true minimum.
        let positive: Vec<f32> = (0..64).map(|i| 1.0 + (i % 4) as f32).collect();
        let (scale, bias) = mlx_params(&positive, 15.0);
        assert_eq!(bias, 4.0);
        assert_eq!(scale, 4.0 / (4.0_f32 / (-3.0 / 15.0)).round());
    }

    /// Never worse than both min-max variants, group by group, in u4 as in u8.
    #[test]
    fn never_worse_than_either_minmax() {
        let data: Vec<f32> = (0..4 * 256)
            .map(|i| ((i as f32 * 0.37).sin() * 3.0).powi(3) + (i % 7) as f32 * 0.01)
            .collect();
        for bits in [4, 8] {
            let levels = (1_u32 << bits) - 1;
            let words = data.len() * bits / 32;
            let groups = data.len() / 64;
            let (mut p0, mut s0, mut b0) = (vec![0; words], vec![0; groups], vec![0; groups]);
            let mm =
                quantize_affine_bitstream_bf16(&data, 256, 64, bits, &mut p0, &mut s0, &mut b0)
                    .expect("invariant: valid min-max");
            let (p1, s1, b1, ls) = quantize(&data, bits);
            assert!(ls.sum_sq_err < mm.sum_sq_err, "{bits} bits");
            let (d0, d1) = (dequant(&p0, &s0, &b0, bits), dequant(&p1, &s1, &b1, bits));
            for (g, values) in data.chunks(64).enumerate() {
                let err = |d: &[f32]| -> f64 {
                    values
                        .iter()
                        .zip(&d[g * 64..])
                        .map(|(&v, &x)| f64::from(v - x).powi(2))
                        .sum()
                };
                let mut q = vec![0; 64];
                let (ms, mb) = mlx_params(values, levels as f32);
                let mlx = candidate(values, ms, mb, f64::from(levels), &mut q)
                    .map_or(f64::INFINITY, |c| c.2);
                assert!(err(&d1) <= err(&d0), "{bits} bits, group {g}");
                assert!(err(&d1) <= mlx, "{bits} bits, group {g} vs MLX");
            }
            let total: f64 = data
                .iter()
                .zip(&d1)
                .map(|(&v, &x)| f64::from(v - x).powi(2))
                .sum();
            assert!((total - ls.sum_sq_err).abs() <= 1e-9 * total.max(1.0));
        }
    }

    /// With no zero grid retained, each group comes out bit-identical;
    /// when one is, the error strictly drops and a code reconstructs 0
    /// (to within half a bf16 ulp of the bias, exactly on the "exact
    /// zero" branch, which must be retained at least once).
    #[test]
    fn zero_grid_changes_only_groups_it_improves() {
        let data: Vec<f32> = (0..64 * 256)
            .map(|i| ((i as f32 * 0.37).sin() * 3.0).powi(3) + (i % 7) as f32 * 0.01)
            .collect();
        for bits in [4, 8] {
            let run = |zero: bool| {
                let groups = data.len() / 64;
                let (mut p, mut s, mut b) = (
                    vec![0; data.len() * bits / 32],
                    vec![0; groups],
                    vec![0; groups],
                );
                ls_impl(&data, 256, 64, bits, &mut p, &mut s, &mut b, zero)
                    .expect("invariant: valid input");
                (dequant(&p, &s, &b, bits), p, s, b)
            };
            let (d0, p0, s0, b0) = run(false);
            let (d1, p1, s1, b1) = run(true);
            let words = 2 * bits;
            let (mut same, mut changed, mut exact) = (0, 0, 0);
            for (g, values) in data.chunks(64).enumerate() {
                let range = g * 64..(g + 1) * 64;
                let err = |d: &[f32]| -> f64 {
                    values
                        .iter()
                        .zip(&d[range.clone()])
                        .map(|(&v, &x)| f64::from(v - x).powi(2))
                        .sum()
                };
                if (s0[g], b0[g]) == (s1[g], b1[g]) {
                    assert_eq!(
                        p0[g * words..(g + 1) * words],
                        p1[g * words..(g + 1) * words]
                    );
                    same += 1;
                    continue;
                }
                changed += 1;
                assert!(err(&d1) < err(&d0), "{bits} bits, group {g}");
                let (s, b) = (bf16_value(s1[g]), bf16_value(b1[g]));
                let k = (-b / s).round();
                assert!((0.0..=((1 << bits) - 1) as f32).contains(&k));
                assert!(
                    (k * s + b).abs() <= b.abs() / 256.0,
                    "{bits} bits, group {g}"
                );
                // "Exact zero" branch: code k reconstructs 0 bit for bit.
                if k * s + b == 0.0 && d1[range.clone()].contains(&0.0) {
                    exact += 1;
                }
            }
            assert!(same > 0, "{bits} bits: {changed} groups changed");
            assert!(changed > 0, "{bits} bits: zero grid never retained");
            assert!(exact > 0, "{bits} bits: exact zero never reconstructed");
        }
    }
}
