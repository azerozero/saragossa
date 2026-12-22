//! Compare the FAST kernels to the actual no-capture row path.

use super::*;

fn spec() -> LinearAttentionStepSpec {
    LinearAttentionStepSpec {
        num_key_heads: 2,
        num_value_heads: 4,
        key_head_dim: 128,
        value_head_dim: 128,
        conv_kernel_dim: 4,
        rms_eps: 1e-6,
        l2_qk_sigmoid_gate: true,
    }
}

#[test]
fn dn_prefill_scope_cpu() {
    use crate::metal_backend::dn_prefill::eligible;
    let s = spec();
    assert!(!eligible(s, 12, false, false));
    with_fast_matmuls(true, || {
        assert!(eligible(s, 12, false, false));
        assert!(!eligible(s, 1, false, false));
        assert!(!eligible(s, 12, true, false));
        assert!(!eligible(s, 12, false, true));
        assert!(!eligible(
            LinearAttentionStepSpec {
                l2_qk_sigmoid_gate: false,
                ..s
            },
            12,
            false,
            false
        ));
        assert!(!eligible(
            LinearAttentionStepSpec {
                num_key_heads: 3,
                ..s
            },
            12,
            false,
            false
        ));
        with_row_exact_matmuls(|| assert!(!eligible(s, 12, false, false)));
        let _greedy = install_verify_greedy_scope(true);
        with_verify_strict_override(true, || assert!(!eligible(s, 12, false, false)));
    });
    crate::runtime_flags::with_qwen4_prefill_fast(false, || {
        assert!(!crate::runtime_flags::qwen4_dn_pipelined());
    });
}

// One nonzero channel removes any ambiguity about the SIMD reduction tree.
// The old scan rounds the product to 1 before the add. FMA keeps -eps².
#[test]
fn dn_update_rounding_cpu() {
    let eps = f32::EPSILON;
    let k = 1.0 - eps;
    let delta = 2.0 * eps - (-k);
    assert_eq!(delta * k - 1.0, 0.0);
    assert_eq!(delta.mul_add(k, -1.0), -eps * eps);
}

fn samples(len: usize, mut seed: u32, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32 / 2147483648.0) * scale + bias
        })
        .collect()
}

fn compare(label: &str, reference: &[f32], actual: &[f32], tolerance: f64) {
    assert_eq!(reference.len(), actual.len());
    let (mut bits, mut peak, mut sq, mut norm) = (0, 0.0_f64, 0.0, 0.0);
    for (&a, &b) in reference.iter().zip(actual) {
        assert!(a.is_finite() && b.is_finite(), "{label} non-finite {a} {b}");
        bits += usize::from(a.to_bits() != b.to_bits());
        let delta = f64::from(a) - f64::from(b);
        peak = peak.max(delta.abs());
        sq += delta * delta;
        norm += f64::from(a).powi(2);
    }
    let rel = (sq / norm.max(f64::MIN_POSITIVE)).sqrt();
    eprintln!(
        "{label} changed={bits}/{} max_abs={peak:.4e} rel_l2={rel:.4e}",
        reference.len()
    );
    assert!(peak <= tolerance && rel <= tolerance, "{label}");
}

fn scan(
    ex: &MetalExecutor,
    inputs: [&BufferRef; 5],
    seed: &[f32],
    rows: usize,
    s: LinearAttentionStepSpec,
    pipelined: bool,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let state = ex.upload_f32_buffer(seed, "dn_state")?;
    let len = rows * s.num_value_heads * 128;
    let y = ex.upload_f32_buffer(&vec![f32::NAN; len + 16], "dn_y")?;
    let cb = ex.queue.new_command_buffer();
    let guard = EncoderEndGuard::new(cb.new_compute_command_encoder());
    if pipelined {
        ex.encode_dn_pipelined(guard.encoder(), inputs, &state, &y, rows, s)?;
    } else {
        let [v, q, k, b, d] = inputs;
        ex.encode_linear_attn_gated_delta_seq_captures_dk128(
            guard.encoder(),
            v,
            q,
            k,
            b,
            d,
            &state,
            &y,
            rows,
            &[],
            false,
            s,
        )?;
    }
    guard.end();
    commit_and_wait(cb)?;
    let mut out = read_f32_buffer(&y, len + 16)?;
    assert!(out[len..].iter().all(|v| v.is_nan()));
    out.truncate(len);
    Ok((out, read_f32_buffer(&state, seed.len())?))
}

#[test]
#[ignore = "synthetic Metal DeltaNet scan, no weights"]
fn dn_pipelined_matches_current_scan() -> Result<()> {
    let ex = MetalExecutor::new()?;
    // Exercise every remainder, multiple complete tiles and production GQA.
    for rows in (2..=25).chain([127, 2048]) {
        let s = match rows {
            25 => LinearAttentionStepSpec {
                num_key_heads: 16,
                num_value_heads: 32,
                ..spec()
            },
            13 => LinearAttentionStepSpec {
                num_key_heads: 4,
                ..spec()
            },
            _ => spec(),
        };
        let kd = s.num_key_heads * 128;
        let vd = s.num_value_heads * 128;
        let mut v = samples(rows * (2 * kd + vd), 7, 0.8, 0.0);
        let mut q = samples(rows * kd, 11, 0.013, 0.0);
        let mut k = samples(rows * kd, 13, 0.15, 0.0);
        let mut b = samples(rows * s.num_value_heads, 17, 0.4, 0.5);
        let mut d = samples(rows * s.num_value_heads, 19, 0.01, 0.99);
        let mut seed = samples(vd * 128, 23, 0.1, 0.0);
        if rows == 12 {
            k[..128].fill(0.0);
            k[0] = 1.0 - f32::EPSILON;
            q[..128].fill(0.0);
            q[0] = 1.0;
            seed[0] = -1.0;
            v[2 * kd] = 2.0 * f32::EPSILON;
            b[0] = 1.0;
            d[0] = 1.0;
        }
        let buffers = [
            ex.upload_f32_buffer(&v, "dn_v")?,
            ex.upload_f32_buffer(&q, "dn_q")?,
            ex.upload_f32_buffer(&k, "dn_k")?,
            ex.upload_f32_buffer(&b, "dn_beta")?,
            ex.upload_f32_buffer(&d, "dn_decay")?,
        ];
        let inputs = buffers.each_ref().map(|b| b.as_ref());
        let (y, state) = scan(&ex, inputs, &seed, rows, s, false)?;
        let (actual, next) = scan(&ex, inputs, &seed, rows, s, true)?;
        compare(&format!("scan rows={rows} y"), &y, &actual, 1e-5);
        compare(&format!("scan rows={rows} state"), &state, &next, 1e-5);
        if rows == 12 {
            assert_eq!(y[0], 0.0);
            assert_eq!(actual[0], -f32::EPSILON * f32::EPSILON);
        }
    }
    Ok(())
}
