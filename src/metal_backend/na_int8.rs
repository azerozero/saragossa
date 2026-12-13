//! Int8 prefill CPU conversions and oracles. No Metal calls or environment reads.
//!
//! W4A8 retains the MLX codes. In real arithmetic its only weight approximation
//! is `s_g -> S*k_g`: `S*(k_g*q+c) - S*c + b_g`, with `c=-128` for nonnegative k and `c=127` for negative k.
//! Thus `|dw| = q*|S*k_g-s_g| <= 15*|S*k_g-s_g|`, and, for an unclipped
//! nearest integer scale, `|dw| <= 7.5*S`. Original bf16 biases are reused;
//! no per-group zero or residual is stored. Both original bf16 scales and
//! biases stay resident for decode and count in the memory gate.

use thiserror::Error;

#[cfg(test)]
pub(crate) mod dense_exact;
#[cfg(test)]
pub(crate) mod exact;
#[cfg(test)]
pub(crate) mod g64;

#[derive(Debug, Error, PartialEq)]
pub(crate) enum Int8Error {
    #[error("unsupported int8 shape n={n}, k={k}, group_size={gs}")]
    Shape { n: usize, k: usize, gs: usize },
    #[error("int8 dimension product overflow")]
    Overflow,
    #[error("{name}: expected {expected} elements, got {actual}")]
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("scale {index} must be finite, got {value}")]
    Scale { index: usize, value: f32 },
    #[error("{name}[{index}] is not representable as a finite f32")]
    NonFinite { name: &'static str, index: usize },
}

type Result<T> = std::result::Result<T, Int8Error>;

pub(crate) fn w4_zero(k: i8) -> i16 {
    if k < 0 {
        127
    } else {
        -128
    }
}

#[derive(Debug)]
pub(crate) struct W4a8Weights {
    #[cfg(test)]
    pub packed: Vec<u32>,
    pub k: Vec<i8>,
    pub scales: Vec<f32>,
    #[cfg(test)]
    pub n: usize,
    #[cfg(test)]
    pub width: usize,
}

#[cfg(test)]
impl W4a8Weights {
    pub fn integer(&self, n: usize, j: usize) -> i8 {
        let g = n * (self.width / 64) + j / 64;
        (i16::from(self.k[g]) * i16::from(code(&self.packed, n * self.width + j, 4))
            + w4_zero(self.k[g])) as i8
    }

    /// Borrow decode's original biases; the conversion owns no second copy.
    pub fn represented(&self, biases_bf16: &[u16], n: usize, j: usize) -> f64 {
        f64::from(self.scales[n])
            * (f64::from(self.integer(n, j))
                - f64::from(w4_zero(self.k[n * (self.width / 64) + j / 64])))
            + f64::from(bf16(biases_bf16[n * (self.width / 64) + j / 64]))
    }

    /// Shared codes, original bf16 s,b (4 bytes/group), k (1/group), S (4/channel).
    pub fn resident_bytes(&self) -> usize {
        self.packed.len() * 4 + self.k.len() * 5 + self.scales.len() * 4
    }
}

#[derive(Debug)]
pub(crate) struct W8a8Weights {
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
    #[cfg(test)]
    pub n: usize,
    #[cfg(test)]
    pub width: usize,
}

#[cfg(test)]
impl W8a8Weights {
    pub fn represented(&self, n: usize, j: usize) -> f64 {
        f64::from(self.scales[n]) * f64::from(self.values[n * self.width + j])
    }

    pub fn extra_bytes(&self) -> usize {
        self.values.len() + self.scales.len() * 4
    }
}

pub(crate) fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(crate) fn code(packed: &[u32], index: usize, bits: usize) -> u8 {
    ((packed[index / (32 / bits)] >> ((index % (32 / bits)) * bits)) & ((1 << bits) - 1)) as u8
}

fn length(name: &'static str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Int8Error::Length {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}

fn dimensions(n: usize, k: usize, gs: usize) -> Result<usize> {
    if n == 0 || k == 0 || !matches!(gs, 64 | 128) || !k.is_multiple_of(gs) {
        return Err(Int8Error::Shape { n, k, gs });
    }
    n.checked_mul(k).ok_or(Int8Error::Overflow)
}

fn validate_affine(scales: &[f32], biases: &[f32]) -> Result<()> {
    for (index, &value) in scales.iter().enumerate() {
        if !value.is_finite() {
            return Err(Int8Error::Scale { index, value });
        }
    }
    for (index, value) in biases.iter().enumerate() {
        if !value.is_finite() {
            return Err(Int8Error::NonFinite {
                name: "bias",
                index,
            });
        }
    }
    Ok(())
}

fn integer_scale(s: f64, scale: f64) -> i8 {
    if s == 0.0 {
        return 0;
    }
    let magnitude = (s.abs() / scale).round_ties_even().clamp(1.0, 17.0) as i8;
    if s < 0.0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Global piecewise-quadratic search, with deterministic smaller-S tie breaks.
/// Q_g = sum(q^2) makes the objective the actual channel weight SSE, rather
/// than unweighted scale error. abs(k) changes only at S = abs(s)/(j+1/2), j=1..16.
/// Sweep all intervals, minimize A*S^2-2*B*S+C within each, and test the nearest
/// f32 and its two neighbors. This also covers boundary/ties-to-even changes.
fn channel_scale(scales: &[f32], q2: &[f64]) -> f32 {
    if scales.iter().all(|&s| s == 0.0) {
        return 0.0;
    }
    let mut breaks = Vec::with_capacity(scales.len() * 16);
    let (mut a, mut b) = (0.0, 0.0);
    for (g, (&s, &q)) in scales.iter().zip(q2).enumerate() {
        if s == 0.0 {
            continue;
        }
        let s = s.abs();
        a += q * 17.0 * 17.0;
        b += q * f64::from(s) * 17.0;
        for j in 1..17 {
            breaks.push((f64::from(s) / (f64::from(j) + 0.5), g, j));
        }
    }
    breaks.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    let mut best = scales.iter().copied().map(f32::abs).fold(0.0_f32, f32::max) / 17.0;
    best = best.max(f32::from_bits(1));
    let objective = |v: f32| -> f64 {
        scales
            .iter()
            .zip(q2)
            .map(|(&s, &q)| {
                let d = f64::from(s)
                    - f64::from(v) * f64::from(integer_scale(f64::from(s), f64::from(v)));
                q * d * d
            })
            .sum()
    };
    let mut cost = objective(best);
    let mut consider = |v: f64| {
        let mid = v as f32;
        for candidate in [mid.next_down(), mid, mid.next_up()] {
            if candidate <= 0.0 || !candidate.is_finite() {
                continue;
            }
            let error = objective(candidate);
            if error < cost || (error == cost && candidate < best) {
                best = candidate;
                cost = error;
            }
        }
    };
    let mut lower = 0.0_f64;
    for (upper, g, j) in breaks {
        if a > 0.0 {
            consider((b / a).clamp(lower, upper));
        }
        // On the right of this breakpoint k changes from j+1 to j.
        a -= q2[g] * f64::from(2 * j + 1);
        b -= q2[g] * f64::from(scales[g].abs());
        lower = upper;
    }
    if a > 0.0 {
        consider((b / a).max(lower));
    }
    best
}

pub(crate) fn convert_u4_gs64_to_w4a8(
    packed: &[u32],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    n: usize,
    k: usize,
) -> Result<W4a8Weights> {
    let cells = dimensions(n, k, 64)?;
    length("packed u4", packed.len(), cells / 8)?;
    length("scales", scales_bf16.len(), cells / 64)?;
    length("biases", biases_bf16.len(), cells / 64)?;
    let scales: Vec<_> = scales_bf16.iter().map(|&s| bf16(s)).collect();
    let biases: Vec<_> = biases_bf16.iter().map(|&b| bf16(b)).collect();
    validate_affine(&scales, &biases)?;
    let groups = k / 64;
    let mut result = W4a8Weights {
        #[cfg(test)]
        packed: packed.to_vec(),
        k: Vec::with_capacity(cells / 64),
        scales: Vec::with_capacity(n),
        #[cfg(test)]
        n,
        #[cfg(test)]
        width: k,
    };
    for row in 0..n {
        let ss = &scales[row * groups..(row + 1) * groups];
        let q2: Vec<f64> = (0..groups)
            .map(|g| {
                (0..64)
                    .map(|j| f64::from(code(packed, row * k + g * 64 + j, 4)).powi(2))
                    .sum()
            })
            .collect();
        let scale = channel_scale(ss, &q2);
        result.scales.push(scale);
        for (g, &s) in ss.iter().enumerate() {
            let index = row * groups + g;
            let kg = integer_scale(f64::from(s), f64::from(scale));
            // Signed k and its implicit zero put every q in [0,15] inside int8.
            // Keep the correction and represented endpoints finite in f32.
            if !(scale * -f32::from(w4_zero(kg))).is_finite()
                || (f64::from(scale) * f64::from(kg) * 15.0 + f64::from(biases[index])).abs()
                    > f64::from(f32::MAX)
                || (f64::from(s) * 15.0 + f64::from(biases[index])).abs() > f64::from(f32::MAX)
            {
                return Err(Int8Error::NonFinite {
                    name: "represented weight/correction",
                    index,
                });
            }
            result.k.push(kg);
        }
    }
    Ok(result)
}

/// u8 has no general integer-scale representation. Dequantize in f64 and
/// requantize the entire channel to signed int8, RNE, with S=max|w|/127.
/// scales/biases are f32 so callers may losslessly expand bf16 or f16 metadata.
pub(crate) fn convert_u8_to_w8a8(
    packed: &[u32],
    scales: &[f32],
    biases: &[f32],
    n: usize,
    k: usize,
    gs: usize,
) -> Result<W8a8Weights> {
    let cells = dimensions(n, k, gs)?;
    length("packed u8", packed.len(), cells / 4)?;
    length("scales", scales.len(), cells / gs)?;
    length("biases", biases.len(), cells / gs)?;
    validate_affine(scales, biases)?;
    let groups = k / gs;
    let mut result = W8a8Weights {
        values: Vec::with_capacity(cells),
        scales: Vec::with_capacity(n),
        #[cfg(test)]
        n,
        #[cfg(test)]
        width: k,
    };
    for row in 0..n {
        let weights: Vec<f64> = (0..k)
            .map(|j| {
                let g = row * groups + j / gs;
                f64::from(scales[g]) * f64::from(code(packed, row * k + j, 8))
                    + f64::from(biases[g])
            })
            .collect();
        let max = weights
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        if max > f64::from(f32::MAX) {
            return Err(Int8Error::NonFinite {
                name: "weight",
                index: row,
            });
        }
        let scale = if max == 0.0 {
            0.0
        } else {
            ((max / 127.0) as f32).max(f32::from_bits(1))
        };
        result.scales.push(scale);
        result.values.extend(weights.into_iter().map(|w| {
            if scale == 0.0 {
                0
            } else {
                (w / f64::from(scale))
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i8
            }
        }));
    }
    Ok(result)
}

#[cfg(test)]
pub(crate) struct QuantizedActivations {
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
    pub sums: Vec<f32>,
}

/// Same fixed group sum as Metal: sequential ascending j=0..63, one lane
/// per group (no reassociation). Activations must be finite; K is a multiple of 64.
#[cfg(test)]
pub(crate) fn quantize_activations(x: &[f32], m: usize, k: usize) -> Result<QuantizedActivations> {
    let cells = dimensions(m, k, 64)?;
    length("activations", x.len(), cells)?;
    if let Some(index) = x.iter().position(|v| !v.is_finite()) {
        return Err(Int8Error::NonFinite {
            name: "activation",
            index,
        });
    }
    let mut out = QuantizedActivations {
        values: Vec::with_capacity(cells),
        scales: Vec::with_capacity(m),
        sums: Vec::with_capacity(cells / 64),
    };
    for row in x.chunks_exact(k) {
        let max = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = max / 127.0;
        out.scales.push(scale);
        out.values.extend(row.iter().map(|&v| {
            if scale == 0.0 {
                0
            } else {
                (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8
            }
        }));
        for group in row.chunks_exact(64) {
            out.sums.push(group.iter().fold(0.0_f32, |sum, &v| sum + v));
        }
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn reference_integer_gemm(
    x: &[i8],
    w: &[i8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<i64>> {
    if m == 0 || n == 0 || k == 0 {
        return Err(Int8Error::Shape { n, k, gs: 64 });
    }
    length(
        "integer activations",
        x.len(),
        m.checked_mul(k).ok_or(Int8Error::Overflow)?,
    )?;
    length(
        "integer weights",
        w.len(),
        n.checked_mul(k).ok_or(Int8Error::Overflow)?,
    )?;
    let cells = m.checked_mul(n).ok_or(Int8Error::Overflow)?;
    Ok((0..cells)
        .map(|i| {
            x[i / n * k..(i / n + 1) * k]
                .iter()
                .zip(&w[i % n * k..(i % n + 1) * k])
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum()
        })
        .collect())
}

/// Original dequantized f64 oracle and per-output sum|w*x| for stable error
/// normalization, including outputs whose signed dot product nearly cancels.
#[cfg(test)]
pub(crate) fn reference_f64_gemm(
    x: &[f32],
    w: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if m == 0 || n == 0 || k == 0 {
        return Err(Int8Error::Shape { n, k, gs: 64 });
    }
    length(
        "activations",
        x.len(),
        m.checked_mul(k).ok_or(Int8Error::Overflow)?,
    )?;
    length(
        "weights",
        w.len(),
        n.checked_mul(k).ok_or(Int8Error::Overflow)?,
    )?;
    let cells = m.checked_mul(n).ok_or(Int8Error::Overflow)?;
    let mut out = Vec::with_capacity(cells);
    let mut norms = Vec::with_capacity(cells);
    for row in x.chunks_exact(k) {
        for weight in w.chunks_exact(k) {
            let (mut dot, mut norm) = (0.0, 0.0);
            for (&a, &b) in row.iter().zip(weight) {
                let p = f64::from(a) * b;
                dot += p;
                norm += p.abs();
            }
            out.push(dot);
            norms.push(norm);
        }
    }
    Ok((out, norms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn na_int8_g64_cpu_oracles() -> Result<()> {
        let (m, n, k) = (4, 3, 256);
        let mut x: Vec<_> = (0..m * k).map(|i| (i % 31) as f32 / 64.0 - 0.125).collect();
        x[..64].fill(0.0);
        x[64] = 127.0 * 1024.0;
        x[k..k + 64].fill(0.0);
        x[k..k + 7].copy_from_slice(&[127.0, -127.0, 0.5, 1.5, 2.5, -1.5, -2.5]);
        let a = g64::quantize(&x, m, k)?;
        assert_eq!(a.scales.len(), m * (k / 64));
        assert_eq!(a.scales[0], 0.0);
        assert!(a.values[..64].iter().all(|&v| v == 0));
        assert_eq!(a.scales[1], 1024.0);
        assert_eq!(a.values[64], 127);
        assert!(a.values[65..128].iter().all(|&v| v == 0));
        assert_eq!(&a.values[k..k + 7], &[127, -127, 0, 2, 2, -2, -2]);
        assert_eq!(a.sums, quantize_activations(&x, m, k)?.sums);
        let packed = [0x7654_3210, 0xfedc_ba98].repeat(n * k / 16);
        let scales = [0xbc80, 0, 0x3d12, 0x8000].repeat(n);
        let biases = [0x3e80, 0xbd21, 0xbc80, 0x3d80].repeat(n);
        let w = exact::Weights {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            n,
            k,
        };
        let r = g64::moe_reference(&w, &a, m)?;
        let dense = W8a8Weights {
            values: (0..n * k)
                .map(|i| (i % 255) as i16 - 127)
                .map(|v| v as i8)
                .collect(),
            scales: vec![0.125, -0.25, 0.0],
            n,
            width: k,
        };
        let d = g64::dense_reference(&dense, &a, m)?;
        let groups = k / 64;
        for row in 0..m {
            for col in 0..n {
                let (mut moe_dot, mut dense_dot) = (0.0, 0.0);
                for g in 0..groups {
                    let sa = f64::from(a.scales[row * groups + g]);
                    let s = f64::from(bf16(scales[col * groups + g]));
                    let b = f64::from(bf16(biases[col * groups + g]));
                    let (mut sum, mut pc, mut pd) = (0.0, 0_i64, 0_i64);
                    for j in g * 64..(g + 1) * 64 {
                        let xi = a.values[row * k + j];
                        let xq = sa * f64::from(xi);
                        let q = code(&packed, col * k + j, 4);
                        moe_dot += (s * f64::from(q) + b) * xq;
                        dense_dot += dense.represented(col, j) * xq;
                        sum += xq;
                        pc += (i64::from(q) - 8) * i64::from(xi);
                        pd += i64::from(dense.values[col * k + j]) * i64::from(xi);
                    }
                    moe_dot += (b + 8.0 * s) * (f64::from(a.sums[row * groups + g]) - sum);
                    let index = (row * n + col) * groups + g;
                    assert_eq!(r.core[index], pc);
                    assert_eq!(d.core[index], pd);
                }
                assert!(
                    (r.output[row * n + col] - moe_dot).abs() <= 1e-12 * moe_dot.abs().max(1.0)
                );
                assert!(
                    (d.output[row * n + col] - dense_dot).abs() <= 1e-12 * dense_dot.abs().max(1.0)
                );
            }
        }
        assert!(g64::quantize(&x[..7], m, k).is_err());
        assert!(g64::quantize(&x, m, 65).is_err());
        x[0] = f32::NAN;
        assert!(g64::quantize(&x, m, k).is_err());
        let invalid = QuantizedActivations {
            values: vec![],
            scales: vec![],
            sums: vec![],
        };
        assert!(g64::moe_reference(&w, &invalid, m).is_err());
        assert!(g64::dense_reference(&dense, &invalid, m).is_err());
        Ok(())
    }

    #[test]
    fn na_int8_u4_range_identity_and_error_bound() -> Result<()> {
        let (n, width) = (3, 256);
        let packed = [0x7654_3210, 0xfedc_ba98].repeat(n * width / 16);
        let scales: Vec<u16> = (0..n * width / 64)
            .map(|g| ((0.01 * (g as i32 - 5) as f32).to_bits() >> 16) as u16)
            .collect();
        let biases: Vec<u16> = scales
            .iter()
            .map(|&s| ((-8.0 * bf16(s)).to_bits() >> 16) as u16)
            .collect();
        let w = convert_u4_gs64_to_w4a8(&packed, &scales, &biases, n, width)?;
        let again = convert_u4_gs64_to_w4a8(&packed, &scales, &biases, n, width)?;
        assert_eq!(w.scales, again.scales);
        for row in 0..w.n {
            for j in 0..width {
                let g = row * (width / 64) + j / 64;
                let q = code(&packed, row * width + j, 4);
                let integer = i32::from(w.k[g]) * i32::from(q) + i32::from(w4_zero(w.k[g]));
                assert!((-128..=127).contains(&integer));
                let b = f64::from(bf16(biases[g]));
                let represented = w.represented(&biases, row, j);
                assert_eq!(
                    represented,
                    f64::from(w.scales[row]) * f64::from(integer)
                        - f64::from(w.scales[row]) * f64::from(w4_zero(w.k[g]))
                        + b
                );
                assert_eq!(
                    represented,
                    f64::from(w.scales[row]) * f64::from(w.k[g]) * f64::from(q) + b
                );
                let s = f64::from(bf16(scales[g]));
                let scale_error = (f64::from(w.scales[row]) * f64::from(w.k[g]) - s).abs();
                assert!((represented - (s * f64::from(q) + b)).abs() <= 15.0 * scale_error + 1e-14);
                let unclipped = s.abs() / f64::from(w.scales[row]);
                if (1.0..=17.0).contains(&unclipped) {
                    assert!(scale_error <= f64::from(w.scales[row]) * 0.5 + 1e-14);
                }
            }
        }
        // Exhaust the legal parameter range, including the k=17 endpoint.
        for kg in -17..=17_i32 {
            for q in 0..=15 {
                assert!((-128..=127).contains(&(kg * q + i32::from(w4_zero(kg as i8)))));
            }
        }
        Ok(())
    }

    #[test]
    fn na_int8_scale_search_beats_dense_grid() {
        let scales = [-0.01, 0.023, -0.11, 0.0];
        let q2 = [2300.0, 120.0, 4000.0, 800.0];
        let objective = |s: f32| {
            scales
                .iter()
                .zip(q2)
                .map(|(&v, q)| {
                    q * (f64::from(v)
                        - f64::from(s) * f64::from(integer_scale(f64::from(v), f64::from(s))))
                    .powi(2)
                })
                .sum::<f64>()
        };
        let best = objective(channel_scale(&scales, &q2));
        for j in 1..=10000 {
            assert!(best <= objective(j as f32 * 0.00002) + 1e-12);
        }
        // The interval optimum also dominates a search over every s_g/k.
        for s in scales.into_iter().filter(|s| *s != 0.0) {
            for k in 1..=17 {
                assert!(best <= objective(s.abs() / k as f32) + 1e-12);
            }
        }
    }

    #[test]
    fn na_int8_u4_memory_and_dot_identity() -> Result<()> {
        for width in [512, 2048, 4096] {
            let n = 2;
            let packed = [0x7654_3210, 0xfedc_ba98].repeat(n * width / 16);
            let scales: Vec<_> = (0..n * width / 64)
                .map(|g| [0x3c80, 0xbc80, 0][g % 3])
                .collect();
            let biases = vec![0xbd80; n * width / 64];
            let w = convert_u4_gs64_to_w4a8(&packed, &scales, &biases, n, width)?;
            let original = packed.len() * 4 + scales.len() * 2 + biases.len() * 2;
            assert_eq!(w.resident_bytes(), original + w.k.len() + 4 * n);
            assert!(w.resident_bytes() as f64 / original as f64 <= 1.05);
            let x: Vec<_> = (0..width).map(|j| (j % 7) as f32 - 3.0).collect();
            let groups: Vec<f64> = x
                .chunks_exact(64)
                .map(|g| g.iter().map(|&v| f64::from(v)).sum())
                .collect();
            for row in 0..n {
                let acc: f64 = x
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| f64::from(v) * f64::from(w.integer(row, j)))
                    .sum();
                let bias: f64 = groups
                    .iter()
                    .enumerate()
                    .map(|(g, &sum)| {
                        let idx = row * (width / 64) + g;
                        (f64::from(bf16(biases[idx]))
                            - f64::from(w.scales[row]) * f64::from(w4_zero(w.k[idx])))
                            * sum
                    })
                    .sum();
                let corrected = f64::from(w.scales[row]) * acc + bias;
                let direct: f64 = x
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| f64::from(v) * w.represented(&biases, row, j))
                    .sum();
                assert!((corrected - direct).abs() < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn na_int8_all_zero_scales_and_signed_endpoints() -> Result<()> {
        let w =
            convert_u4_gs64_to_w4a8(&[0xfedc_ba98; 16], &[0, 0x8000], &[0x3f80, 0xbf80], 1, 128)?;
        assert_eq!(w.scales, [0.0]);
        assert_eq!(w.k, [0, 0]);
        assert_eq!(w.represented(&[0x3f80, 0xbf80], 0, 0), 1.0);
        assert_eq!(w.represented(&[0x3f80, 0xbf80], 0, 64), -1.0);
        assert_eq!(integer_scale(-17.0, 1.0), -17);
        assert_eq!(integer_scale(17.0, 1.0), 17);
        assert_eq!(integer_scale(0.0, 1.0), 0);
        Ok(())
    }

    #[test]
    fn na_int8_typed_bad_inputs() {
        assert!(matches!(
            convert_u4_gs64_to_w4a8(&[], &[], &[], 0, 64),
            Err(Int8Error::Shape { .. })
        ));
        assert!(matches!(
            convert_u4_gs64_to_w4a8(&[], &[], &[], usize::MAX, 64),
            Err(Int8Error::Overflow)
        ));
        assert!(matches!(
            convert_u4_gs64_to_w4a8(&[], &[1], &[0], 1, 64),
            Err(Int8Error::Length { .. })
        ));
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(matches!(
                convert_u4_gs64_to_w4a8(&[0; 8], &[(bad.to_bits() >> 16) as u16], &[0], 1, 64),
                Err(Int8Error::Scale { .. })
            ));
        }
        assert!(matches!(
            convert_u8_to_w8a8(&[0; 16], &[1.0], &[f32::NAN], 1, 64, 64),
            Err(Int8Error::NonFinite { .. })
        ));
        assert!(matches!(
            convert_u8_to_w8a8(&[0; 16], &[1.0], &[0.0], 1, 64, 32),
            Err(Int8Error::Shape { .. })
        ));
        assert!(matches!(
            quantize_activations(&[f32::NAN; 64], 1, 64),
            Err(Int8Error::NonFinite { .. })
        ));
    }

    #[test]
    fn na_int8_u8_round_trip_and_zero_channel() -> Result<()> {
        for gs in [64, 128] {
            let packed: Vec<u32> = (0..64)
                .map(|word| (0..4).fold(0, |p, j| p | (((word * 4 + j) % 255) as u32) << (j * 8)))
                .collect();
            let w = convert_u8_to_w8a8(
                &packed,
                &vec![0.125; 256 / gs],
                &vec![-15.875; 256 / gs],
                1,
                256,
                gs,
            )?;
            assert_eq!(w.n, 1);
            assert_eq!(w.scales, [0.125]);
            for j in 0..256 {
                assert_eq!(
                    w.represented(0, j),
                    f64::from(code(&packed, j, 8)) * 0.125 - 15.875
                );
            }
            let zero = convert_u8_to_w8a8(&vec![0; gs / 4], &[1.0], &[0.0], 1, gs, gs)?;
            assert_eq!(zero.scales, [0.0]);
            assert!(zero.values.iter().all(|&q| q == 0));
        }
        Ok(())
    }

    #[test]
    fn na_int8_u8_lossy_error_bound() -> Result<()> {
        for gs in [64, 128] {
            let k = 4 * gs;
            let packed: Vec<u32> = (0..k / 4)
                .map(|j| (j as u32).wrapping_mul(0x9e37_79b9))
                .collect();
            let ss = [-0.031, 0.13, 0.0, -0.072];
            let bb = [-1.4, -15.1, 0.03, -0.7];
            let w = convert_u8_to_w8a8(&packed, &ss, &bb, 1, k, gs)?;
            for j in 0..k {
                let original =
                    f64::from(ss[j / gs]) * f64::from(code(&packed, j, 8)) + f64::from(bb[j / gs]);
                // RNE has half-step error; the f32 channel scale adds at most
                // one rounding ULP at the maximum-magnitude endpoint.
                let bound = 0.5 * f64::from(w.scales[0]) + original.abs() * f64::from(f32::EPSILON);
                assert!((w.represented(0, j) - original).abs() <= bound);
            }
        }
        Ok(())
    }

    #[test]
    fn na_int8_activation_rounding_and_oracles() -> Result<()> {
        let mut x = vec![0.0; 128];
        x[..7].copy_from_slice(&[127.0, -127.0, 0.5, 1.5, 2.5, -1.5, -2.5]);
        let a = quantize_activations(&x, 2, 64)?;
        assert_eq!(&a.values[..7], &[127, -127, 0, 2, 2, -2, -2]);
        assert_eq!(a.scales, [1.0, 0.0]);
        assert!(a.values[64..].iter().all(|&v| v == 0));
        assert_eq!(a.sums, [0.5, 0.0]);
        let core = reference_integer_gemm(&a.values, &[1; 64], 2, 1, 64)?;
        assert_eq!(core, [0, 0]);
        let (f64_out, norm) = reference_f64_gemm(&x, &[1.0; 64], 2, 1, 64)?;
        assert_eq!(f64_out, [0.5, 0.0]);
        assert_eq!(norm, [262.5, 0.0]);
        Ok(())
    }
}
