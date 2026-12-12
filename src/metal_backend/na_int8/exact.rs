//! C-a oracle: borrowed original weights, i64 group dots and f64 epilogue.
use super::{bf16, code, dimensions, length, Int8Error, QuantizedActivations, Result};

pub(crate) struct Weights<'a> {
    pub packed: &'a [u32],
    pub scales: &'a [u16],
    pub biases: &'a [u16],
    pub n: usize,
    pub k: usize,
}

pub(crate) struct Reference {
    /// [M][N][K/64], matching the GPU debug ABI.
    pub core: Vec<i64>,
    pub output: Vec<f64>,
}

impl Weights<'_> {
    fn validate(&self, a: &QuantizedActivations, m: usize) -> Result<usize> {
        let cells = dimensions(self.n, self.k, 64)?;
        let inputs = dimensions(m, self.k, 64)?;
        length("packed u4", self.packed.len(), cells / 8)?;
        length("scales", self.scales.len(), cells / 64)?;
        length("biases", self.biases.len(), cells / 64)?;
        length("integer activations", a.values.len(), inputs)?;
        length("activation scales", a.scales.len(), m)?;
        length("activation sums", a.sums.len(), inputs / 64)?;
        for (name, values) in [("weight scale", self.scales), ("weight bias", self.biases)] {
            if let Some(index) = values.iter().position(|&v| !bf16(v).is_finite()) {
                return Err(Int8Error::NonFinite { name, index });
            }
        }
        for (name, values) in [("activation scale", &a.scales), ("activation sum", &a.sums)] {
            if let Some(index) = values.iter().position(|v| !v.is_finite()) {
                return Err(Int8Error::NonFinite { name, index });
            }
        }
        let outputs = m.checked_mul(self.n).ok_or(Int8Error::Overflow)?;
        outputs
            .checked_mul(self.k / 64)
            .ok_or(Int8Error::Overflow)?;
        Ok(outputs)
    }

    pub(crate) fn reference(&self, a: &QuantizedActivations, m: usize) -> Result<Reference> {
        let outputs = self.validate(a, m)?;
        let groups = self.k / 64;
        let mut core = Vec::with_capacity(outputs * groups);
        let mut output = Vec::with_capacity(outputs);
        for row in 0..m {
            for col in 0..self.n {
                let (mut scaled, mut bias) = (0.0, 0.0);
                for g in 0..groups {
                    let p: i64 = (g * 64..(g + 1) * 64)
                        .map(|j| {
                            (i64::from(code(self.packed, col * self.k + j, 4)) - 8)
                                * i64::from(a.values[row * self.k + j])
                        })
                        .sum();
                    core.push(p);
                    let s = f64::from(bf16(self.scales[col * groups + g]));
                    let b = f64::from(bf16(self.biases[col * groups + g]));
                    scaled += s * p as f64;
                    bias += (b + 8.0 * s) * f64::from(a.sums[row * groups + g]);
                }
                output.push(f64::from(a.scales[row]) * scaled + bias);
            }
        }
        Ok(Reference { core, output })
    }

    /// Independent original-weight dot using the SAME int8 activations.
    /// Xsum is the original f32 group sum, not sum(sa*x_int). Thus a plain
    /// W*x_quantized differs from C-a by (b+8*s)*(Xsum-sum(x_quantized)).
    /// Include that prescribed affine residual, without using integer P_g.
    pub(crate) fn dequantized_reference(
        &self,
        a: &QuantizedActivations,
        m: usize,
    ) -> Result<Vec<f64>> {
        let outputs = self.validate(a, m)?;
        let groups = self.k / 64;
        let mut output = Vec::with_capacity(outputs);
        for row in 0..m {
            for col in 0..self.n {
                let mut dot = 0.0;
                for g in 0..groups {
                    let s = f64::from(bf16(self.scales[col * groups + g]));
                    let b = f64::from(bf16(self.biases[col * groups + g]));
                    let mut sum = 0.0;
                    for j in g * 64..(g + 1) * 64 {
                        let x = f64::from(a.scales[row]) * f64::from(a.values[row * self.k + j]);
                        let q = f64::from(code(self.packed, col * self.k + j, 4));
                        dot += (s * q + b) * x;
                        sum += x;
                    }
                    dot += (b + 8.0 * s) * (f64::from(a.sums[row * groups + g]) - sum);
                }
                output.push(dot);
            }
        }
        Ok(output)
    }

    pub(crate) fn weight_error(&self) -> f64 {
        (0..self.n * self.k)
            .map(|i| {
                let s = f64::from(bf16(self.scales[i / 64]));
                let b = f64::from(bf16(self.biases[i / 64]));
                let q = f64::from(code(self.packed, i, 4));
                (s * (q - 8.0) + (b + 8.0 * s) - (s * q + b)).abs()
            })
            .fold(0.0, f64::max)
    }
}

#[test]
fn na_int8_exact_cpu_oracle() -> Result<()> {
    let (m, n, k) = (3, 3, 256);
    let packed = [0x7654_3210, 0xfedc_ba98].repeat(n * k / 16);
    let scales = [0xbc80, 0, 0x3d12, 0x8000].repeat(n);
    let biases = [0x3e80, 0xbd21, 0xbc80, 0x3d80].repeat(n);
    let w = Weights {
        packed: &packed,
        scales: &scales,
        biases: &biases,
        n,
        k,
    };
    assert_eq!(w.weight_error(), 0.0);
    for exact_activation in [true, false] {
        let mut x: Vec<_> = (0..m * k).map(|i| (i % 255) as f32 - 127.0).collect();
        x[..k].fill(0.0);
        if !exact_activation {
            for value in &mut x[k..] {
                *value = *value / 93.0 + 0.037;
            }
        }
        let a = super::quantize_activations(&x, m, k)?;
        let r = w.reference(&a, m)?;
        let dequantized = w.dequantized_reference(&a, m)?;
        assert_eq!(r.core.len(), m * n * (k / 64));
        assert!(r.core.iter().all(|p| p.abs() <= 65024));
        assert!(r.output[..n].iter().all(|&v| v == 0.0));
        for (&integer_formula, &direct) in r.output.iter().zip(&dequantized) {
            assert!((integer_formula - direct).abs() <= 1e-12 * direct.abs().max(1.0));
        }
        if exact_activation {
            let weights: Vec<_> = (0..n * k)
                .map(|i| {
                    f64::from(bf16(scales[i / 64])) * f64::from(code(&packed, i, 4))
                        + f64::from(bf16(biases[i / 64]))
                })
                .collect();
            let (plain, _) = super::reference_f64_gemm(&x, &weights, m, n, k)?;
            assert_eq!(r.output, plain, "exact activations need no affine residual");
        }
    }
    let invalid = QuantizedActivations {
        values: vec![],
        scales: vec![],
        sums: vec![],
    };
    assert!(w.reference(&invalid, m).is_err());
    Ok(())
}
