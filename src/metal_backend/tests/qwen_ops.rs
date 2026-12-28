//! Historical entry points have different reduction orders. Compare each
//! one only to its own witness from the same device and math policy.

use super::*;
use sha2::{Digest, Sha256};

fn projections(ex: &mut MetalExecutor, label: &str, weight: LinearWeight) -> Result<()> {
    let n = weight.shape()[0];
    let k = weight.shape()[1];
    let linear = Linear::from_weight(weight, None)?;
    let view = ex.resolve_linear_weight_buffers(linear.weight(), "qwen_witness")?;
    let _reset = OffsetKernelGuard;
    for rows in [1, 2, 8, 31, 32, 33] {
        let x = Tensor::from_vec(vec![rows, k], rows_exact_lhs(rows, k, 7, 0.125))?;
        let lhs = ex.buffer_from_f32(x.data(), "witness_input")?;
        for entry in ["standalone", "owned", "resident", "suffix"] {
            if entry == "suffix" && !matches!(linear.weight(), LinearWeight::AffineQuantized(_)) {
                continue;
            }
            let run = |ex: &MetalExecutor| -> Result<_> {
                profiling::OFFSET_TEST_DISPATCHES.with_borrow_mut(|v| *v = Some(Vec::new()));
                let bits = if entry == "standalone" {
                    let y = linear.forward_with_runtime(&x, crate::ForwardRuntime::metal(ex))?;
                    y.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                } else {
                    let width = if entry == "suffix" { n - 32 } else { n };
                    let len = rows * width;
                    let out =
                        ex.buffer_from_slice(&vec![0x7fc0_dead_u32; len + 32], "witness_out")?;
                    let mut owned = Vec::new();
                    run_verify_rows_cb(ex, |enc| {
                        let written = match entry {
                            "owned" => ex.encode_matmul_weight(
                                enc,
                                &mut owned,
                                &lhs,
                                rows,
                                k,
                                linear.weight(),
                                &out,
                            )?,
                            "suffix" => {
                                ex.encode_affine_qmv_rows(enc, &lhs, rows, k, &view, &out, 32)?
                            }
                            _ => ex.encode_matmul_weight_buffers(
                                enc, &lhs, rows, k, &view, &out, false,
                            )?,
                        };
                        assert_eq!(written, width);
                        Ok(())
                    })?;
                    let mut words = read_u32_buffer(&out, len + 32)?;
                    assert_eq!(&words[len..], &[0x7fc0_dead; 32]);
                    words.truncate(len);
                    words
                };
                assert!(bits.iter().all(|v| f32::from_bits(*v).is_finite()));
                let path = profiling::OFFSET_TEST_DISPATCHES
                    .take()
                    .expect("invariant: active trace");
                if matches!(linear.weight(), LinearWeight::AffineQuantized(_)) {
                    assert!(!path.is_empty(), "{entry} {label} {rows}");
                }
                Ok((bits, path))
            };
            let (bits, path) = run(ex)?;
            let previous = ex.qwen_ops.linear;
            ex.qwen_ops.linear = !previous;
            let other = ops::shadow::capture(|| run(ex))?;
            ex.qwen_ops.linear = previous;
            assert_eq!(other.output.0, bits, "{entry} {label} {rows}");
            assert_eq!(other.output.1, path, "{entry} {label} {rows}");
            assert_eq!(other.visited.is_empty(), previous, "{entry} {label}");
            eprintln!(
                "ops7-bit {entry} {label} {rows} {path:?} {:02x?}",
                Sha256::digest(bytemuck::cast_slice(&bits))
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal projections with shifted affine views"]
fn qwen_projection_witness_synthetic() -> Result<()> {
    let mut ex = MetalExecutor::new()?;
    ex.qwen_ops = crate::runtime_flags::QwenOps::resolve();
    let (n, k) = (64, 512);
    for (name, weight) in [
        ("u2", test_affine_mlx_u2(n, k)?),
        ("u3", test_affine_mlx_u3(n, k)?),
        ("u4", test_affine_varied(n, k)?),
        ("u5", test_affine_varied_u5(n, k)?),
        ("u6", test_affine_varied_u6(n, k)?),
        ("u8", test_affine_varied_u8(n, k)?),
        ("u8gs128", test_affine_varied_u8_group(n, k, 128)?),
    ] {
        let view = offset_weight(&ex, &weight, [64, 128, 192], 0x7fc1)?;
        projections(&mut ex, name, LinearWeight::AffineQuantized(view))?;
    }
    let data = varied_row(n * k, 7);
    let bf16 = buffers::f32_slice_to_bf16(&data);
    let native = ex.weight_buffer_from_bf16_bytes(bytemuck::cast_slice(&bf16))?;
    let shared = ex.buffer_from_f32(&data, "witness_dense")?;
    projections(
        &mut ex,
        "bf16",
        LinearWeight::DenseBf16(crate::DenseBf16Tensor::new(&[n, k], native)?),
    )?;
    projections(
        &mut ex,
        "shared",
        LinearWeight::DenseShared(crate::linear::DenseSharedTensor::new(&[n, k], shared)?),
    )?;
    projections(
        &mut ex,
        "dense",
        LinearWeight::Dense(Tensor::from_vec(vec![n, k], data)?),
    )?;
    // NOTE: Compiling the micro library requires a tensor-capable host.
    if std::env::var("OPS7_MICRO").as_deref() == Ok("1") {
        use crate::MicroMode::*;
        for mode in [Nvfp4, Mxfp4, Mxfp8] {
            projections(
                &mut ex,
                &format!("{mode:?}"),
                LinearWeight::MicroScaled(micro::weight(mode, n, k)?),
            )?;
        }
    }
    Ok(())
}
