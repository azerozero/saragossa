//! Amendment 9 CPU oracle. Borrow the original packed codes and bf16 metadata.
use super::{
    bf16, code, dimensions, exact::Reference, g64, length, Int8Error, QuantizedActivations, Result,
};

pub(crate) struct Weights<'a> {
    pub packed: &'a [u32],
    pub scales: &'a [u16],
    pub biases: &'a [u16],
    pub n: usize,
    pub k: usize,
    pub gs: usize,
}

impl Weights<'_> {
    fn validate(&self) -> Result<()> {
        let cells = dimensions(self.n, self.k, self.gs)?;
        length("packed u8", self.packed.len(), cells / 4)?;
        length("scales", self.scales.len(), cells / self.gs)?;
        length("biases", self.biases.len(), cells / self.gs)?;
        for (name, values) in [("weight scale", self.scales), ("weight bias", self.biases)] {
            if let Some(index) = values.iter().position(|&v| !bf16(v).is_finite()) {
                return Err(Int8Error::NonFinite { name, index });
            }
        }
        Ok(())
    }

    pub(crate) fn weight_error(&self, rows: &[usize]) -> Result<f64> {
        self.validate()?;
        let mut maximum = 0.0_f64;
        for &row in rows {
            if row >= self.n {
                return Err(Int8Error::Shape {
                    n: row,
                    k: self.k,
                    gs: self.gs,
                });
            }
            for j in 0..self.k {
                let i = row * self.k + j;
                let s = f64::from(bf16(self.scales[i / self.gs]));
                let b = f64::from(bf16(self.biases[i / self.gs]));
                let q = f64::from(code(self.packed, i, 8));
                let original = s * q + b;
                let represented = s * (q - 128.0) + (b + 128.0 * s);
                maximum = maximum.max((represented - original).abs());
            }
        }
        Ok(maximum)
    }
}

pub(crate) fn reference(w: &Weights<'_>, a: &QuantizedActivations, m: usize) -> Result<Reference> {
    w.validate()?;
    let outputs = g64::validate(a, m, w.n, w.k)?;
    let groups = w.k / 64;
    let mut core = Vec::with_capacity(outputs * groups);
    let mut output = Vec::with_capacity(outputs);
    for row in 0..m {
        for col in 0..w.n {
            let (mut scaled, mut bias) = (0.0_f64, 0.0_f64);
            for g64 in 0..groups {
                let p: i64 = (g64 * 64..(g64 + 1) * 64)
                    .map(|j| {
                        (i64::from(code(w.packed, col * w.k + j, 8)) - 128)
                            * i64::from(a.values[row * w.k + j])
                    })
                    .sum();
                core.push(p);
                let g = col * (w.k / w.gs) + g64 * 64 / w.gs;
                let s = f64::from(bf16(w.scales[g]));
                let b = f64::from(bf16(w.biases[g]));
                scaled += s * f64::from(a.scales[row * groups + g64]) * p as f64;
                bias += (b + 128.0 * s) * f64::from(a.sums[row * groups + g64]);
            }
            output.push(scaled + bias);
        }
    }
    Ok(Reference { core, output })
}

#[test]
fn na_int8_dense_exact_cpu_oracle() -> Result<()> {
    for gs in [64, 128] {
        let (m, n, k) = (3, 5, 256);
        let packed: Vec<_> = (0..n * k / 4)
            .map(|i| (i as u32).wrapping_mul(0x9e37_79b9))
            .collect();
        let scales: Vec<_> = (0..n * k / gs)
            .map(|i| [0x3c00, 0xbc80, 0, 0x3b80][i % 4])
            .collect();
        let biases: Vec<_> = (0..n * k / gs)
            .map(|i| [0x3e00, 0xbe80, 0x3d80][i % 3])
            .collect();
        let w = Weights {
            packed: &packed,
            scales: &scales,
            biases: &biases,
            n,
            k,
            gs,
        };
        assert_eq!(w.weight_error(&(0..n).collect::<Vec<_>>())?, 0.0);
        // Exactly representable activations let the second oracle use only
        // original dequantized weights, with no affine correction machinery.
        let mut x = vec![0.0_f32; m * k];
        for (g, group) in x.chunks_exact_mut(64).enumerate() {
            let scale = (1 << (g % 4)) as f32;
            for (j, v) in group.iter_mut().enumerate() {
                *v = (j as f32 - 31.0) * scale;
            }
            group[0] = 127.0 * scale;
            group[63] = -127.0 * scale;
        }
        x[..64].fill(0.0);
        let a = g64::quantize(&x, m, k)?;
        let r = reference(&w, &a, m)?;
        for row in 0..m {
            for col in 0..n {
                let direct: f64 = (0..k)
                    .map(|j| {
                        let i = col * k + j;
                        let original = f64::from(bf16(scales[i / gs]))
                            * f64::from(code(&packed, i, 8))
                            + f64::from(bf16(biases[i / gs]));
                        original * f64::from(x[row * k + j])
                    })
                    .sum();
                assert_eq!(r.output[row * n + col], direct);
                for g in 0..k / 64 {
                    let dot: i64 = (g * 64..g * 64 + 64)
                        .map(|j| {
                            let q = ((packed[(col * k + j) / 4] >> (8 * (j % 4))) & 255) as i64;
                            (q - 128) * i64::from(a.values[row * k + j])
                        })
                        .sum();
                    assert_eq!(r.core[(row * n + col) * (k / 64) + g], dot);
                }
            }
        }
        let invalid = Weights { gs: 32, ..w };
        assert!(reference(&invalid, &a, m).is_err());
        let invalid = Weights {
            packed: &packed[..1],
            gs,
            ..invalid
        };
        assert!(reference(&invalid, &a, m).is_err());
    }
    Ok(())
}
