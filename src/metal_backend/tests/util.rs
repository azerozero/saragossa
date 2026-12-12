fn test_executor() -> Result<Option<MetalExecutor>> {
    match MetalExecutor::new() {
        Ok(executor) => Ok(Some(executor)),
        Err(InferError::Metal(message)) if message.contains("no Metal device") => Ok(None),
        Err(error) => Err(error),
    }
}

fn test_dense_linear(out_dim: usize, in_dim: usize) -> Result<Linear> {
    let data = vec![0.0; out_dim * in_dim];
    Linear::new(Tensor::from_vec(vec![out_dim, in_dim], data)?, None)
}

fn test_affine(out_dim: usize, in_dim: usize, scale: f32) -> Result<AffineQuantizedTensor> {
    let bits = 4;
    let values_per_word = 32 / bits;
    let packed_cols = in_dim / values_per_word;
    let groups = in_dim / 64;
    let mut packed = Vec::with_capacity(out_dim * packed_cols);
    for row in 0..out_dim {
        for word in 0..packed_cols {
            let mut lanes = [0_u32; 8];
            for (lane, value) in lanes.iter_mut().enumerate() {
                *value = ((row + word + lane) % 15 + 1) as u32;
            }
            packed.push(pack_lanes(&lanes, bits));
        }
    }
    let scales = Tensor::from_vec(
        vec![out_dim, groups],
        vec![bf16_round(scale); out_dim * groups],
    )?;
    let biases = Tensor::from_vec(vec![out_dim, groups], vec![0.0; out_dim * groups])?;
    AffineQuantizedTensor::new(&[out_dim, packed_cols], packed, scales, biases, 64, bits)
}

fn pack_lanes(values: &[u32], bits: usize) -> u32 {
    values
        .iter()
        .enumerate()
        .fold(0_u32, |word, (idx, value)| word | (value << (idx * bits)))
}

/// Rounds `v` to bf16 then back to f32 (RNE), identical to the production
/// conversion of scales/biases. The GPU-vs-CPU oracles use scales that are
/// already bf16-representable: the GPU (which reads scales as bf16) and the CPU
/// (which computes in f32) then share exactly the same value, so tolerances are
/// unchanged.
fn bf16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    f32::from_bits(((bits + rounding) >> 16) << 16)
}

fn assert_close(left: &[f32], right: &[f32]) {
    assert_close_eps(left, right, 1.0e-5);
}

#[test]
fn legacy_util_comparison_diagnostics() {
    use crate::oracle::assert_panics_with;
    assert_close(&[], &[]);
    assert_close_eps(&[f32::INFINITY], &[1.0], f32::INFINITY);
    for value in [2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_panics_with(&format!("index=1 left={value} right=0"), || {
            assert_close(&[0.0, value], &[0.0, 0.0]);
        });
        assert_panics_with(&format!("index=1 left=0 right={value}"), || {
            assert_close_eps(&[0.0, 0.0], &[0.0, value], 0.1);
        });
    }
    assert_panics_with(
        "assertion `left == right` failed\n  left: 1\n right: 0",
        || assert_close_eps(&[f32::NAN], &[], 0.1),
    );
}

fn assert_close_eps(left: &[f32], right: &[f32], eps: f32) {
    assert_eq!(left.len(), right.len());
    for (idx, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert!((a - b).abs() <= eps, "index={idx} left={a} right={b}");
    }
}

/// True if the local GPU is the byte-identity reference for the kernels (M5
/// family, the campaign machine): qmm2/qmv/fused bit-exactness is proven there.
/// Other generations (CI runners M1/M2) round within +-ULP, so they are checked
/// with a tight ULP tolerance, not bit equality.
pub(crate) fn bitwise_reference_gpu() -> bool {
    metal::Device::system_default()
        .map(|device| device.name().contains("M5"))
        .unwrap_or(false)
}

/// Distance in ULP between two f32 (consecutive bits), for portable asserts.
pub(crate) fn ulp_diff(a: f32, b: f32) -> u32 {
    let (x, y) = (a.to_bits() as i64, b.to_bits() as i64);
    (x - y).unsigned_abs() as u32
}

/// Bit-exact assert on the reference machine, relative tolerance elsewhere.
///
/// On M5 (the campaign machine) the qmm2/qmv/fused variants are PROVEN
/// bit-identical, so strict bit equality applies. Elsewhere (CI runners M1/M2),
/// two kernels with different reduction orders legitimately diverge: up to
/// 48 ULP measured on qmm2/rms/shared-expert (run 28847172905), about 3.6e-6 in
/// relative error, consistent with floating-point accumulation over K
/// reductions up to ~9216 (about sqrt(K)*eps_f32). ULP does not scale with
/// magnitude or with K, so the bound is RELATIVE (5e-5, ~14x the observed
/// margin) plus an absolute floor for values near zero. A real kernel bug
/// deviates by several orders of magnitude above this.
pub(crate) fn assert_bits_portable(a: f32, b: f32, context: &dyn Fn() -> String) {
    if bitwise_reference_gpu() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{} (bits {a:e} vs {b:e})",
            context()
        );
    } else {
        let tol = 5.0e-5 * a.abs().max(b.abs()) + 2.0e-6;
        let d = ulp_diff(a, b);
        assert!(
            (a - b).abs() <= tol,
            "{} (gap {:e} > tol {tol:e} ; ULP {d} : {a:e} vs {b:e})",
            context(),
            (a - b).abs()
        );
    }
}
