//! Amendment 8 CPU oracles: i64 dots per group and an f64 epilogue.
use super::{
    bf16, code, dimensions, exact, length, quantize_activations, Int8Error, QuantizedActivations,
    Result, W8a8Weights,
};

pub(crate) fn quantize(x: &[f32], m: usize, k: usize) -> Result<QuantizedActivations> {
    let cells = dimensions(m, k, 64)?;
    length("activations", x.len(), cells)?;
    // Each consecutive 64-element group is an independent quantizer row.
    quantize_activations(x, cells / 64, 64)
}

pub(super) fn validate(a: &QuantizedActivations, m: usize, n: usize, k: usize) -> Result<usize> {
    let inputs = dimensions(m, k, 64)?;
    dimensions(n, k, 64)?;
    length("integer activations", a.values.len(), inputs)?;
    length("activation scales", a.scales.len(), inputs / 64)?;
    length("activation sums", a.sums.len(), inputs / 64)?;
    for (name, values) in [("activation scale", &a.scales), ("activation sum", &a.sums)] {
        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(Int8Error::NonFinite { name, index });
        }
    }
    let outputs = m.checked_mul(n).ok_or(Int8Error::Overflow)?;
    outputs.checked_mul(k / 64).ok_or(Int8Error::Overflow)?;
    Ok(outputs)
}

pub(crate) fn moe_reference(
    w: &exact::Weights<'_>,
    a: &QuantizedActivations,
    m: usize,
) -> Result<exact::Reference> {
    let outputs = validate(a, m, w.n, w.k)?;
    let cells = dimensions(w.n, w.k, 64)?;
    length("packed u4", w.packed.len(), cells / 8)?;
    length("scales", w.scales.len(), cells / 64)?;
    length("biases", w.biases.len(), cells / 64)?;
    for (name, values) in [("weight scale", w.scales), ("weight bias", w.biases)] {
        if let Some(index) = values.iter().position(|&v| !bf16(v).is_finite()) {
            return Err(Int8Error::NonFinite { name, index });
        }
    }
    let groups = w.k / 64;
    let mut core = Vec::with_capacity(outputs * groups);
    let mut output = Vec::with_capacity(outputs);
    for row in 0..m {
        for col in 0..w.n {
            let (mut scaled, mut bias) = (0.0, 0.0);
            for g in 0..groups {
                let p: i64 = (g * 64..(g + 1) * 64)
                    .map(|j| {
                        (i64::from(code(w.packed, col * w.k + j, 4)) - 8)
                            * i64::from(a.values[row * w.k + j])
                    })
                    .sum();
                core.push(p);
                let s = f64::from(bf16(w.scales[col * groups + g]));
                let b = f64::from(bf16(w.biases[col * groups + g]));
                scaled += s * f64::from(a.scales[row * groups + g]) * p as f64;
                bias += (b + 8.0 * s) * f64::from(a.sums[row * groups + g]);
            }
            output.push(scaled + bias);
        }
    }
    Ok(exact::Reference { core, output })
}

pub(crate) fn dense_reference(
    w: &W8a8Weights,
    a: &QuantizedActivations,
    m: usize,
) -> Result<exact::Reference> {
    let outputs = validate(a, m, w.n, w.width)?;
    length(
        "integer weights",
        w.values.len(),
        dimensions(w.n, w.width, 64)?,
    )?;
    length("weight scales", w.scales.len(), w.n)?;
    if let Some(index) = w.scales.iter().position(|v| !v.is_finite()) {
        return Err(Int8Error::NonFinite {
            name: "weight scale",
            index,
        });
    }
    let groups = w.width / 64;
    let mut core = Vec::with_capacity(outputs * groups);
    let mut output = Vec::with_capacity(outputs);
    for row in 0..m {
        for col in 0..w.n {
            let mut scaled = 0.0;
            for g in 0..groups {
                let p: i64 = (g * 64..(g + 1) * 64)
                    .map(|j| {
                        i64::from(w.values[col * w.width + j])
                            * i64::from(a.values[row * w.width + j])
                    })
                    .sum();
                core.push(p);
                scaled += f64::from(a.scales[row * groups + g]) * p as f64;
            }
            output.push(scaled * f64::from(w.scales[col]));
        }
    }
    Ok(exact::Reference { core, output })
}
