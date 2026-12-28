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
    for &rows in ops::shadow::qwen_witness_rows() {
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
    ops::shadow::qwen_witness_policy()?;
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
    if crate::runtime_flags::env_var_exact("OPS7_MICRO").as_deref() == Some("1") {
        use crate::MicroMode::*;
        // NOTE: Both independent products already use the rounded GEMM input.
        let pair = [Nvfp4, Mxfp4].map(|mode| -> Result<_> {
            let w = LinearWeight::MicroScaled(micro::weight(mode, n, k)?);
            ex.resolve_linear_weight_buffers(&w, "paired_micro")
        });
        let [gate, up] = pair;
        let (gate, up) = (gate?, up?);
        let rows = 32;
        let x = ex.buffer_from_f32(&varied_row(rows * k, 13), "pair_x")?;
        let alloc = || ex.uncached_f32_buffer(rows * n, "pair_out");
        let (a, b, c, d) = (alloc()?, alloc()?, alloc()?, alloc()?);
        let before = ex.linear_by_quant_shape_lhs_conversions();
        let short = ex.buffer_from_slice(&[0xface_feed_u32], "pair_short")?;
        run_verify_rows_cb(&ex, |enc| {
            let layout = LinearLayout::rhs_t(rows, k, n);
            assert!(ops::linear::projection::try_pair(
                &ex,
                enc,
                &x,
                layout,
                [(&gate, &a), (&up, &short)]
            )
            .is_err());
            assert!(!ops::linear::projection::try_pair(
                &ex,
                enc,
                &x,
                LinearLayout::rhs_t(1, k, n),
                [(&gate, &a), (&up, &b)]
            )?);
            Ok(())
        })?;
        assert_eq!(read_u32_buffer(&short, 1)?, [0xface_feed]);
        assert_eq!(ex.linear_by_quant_shape_lhs_conversions(), before);
        run_verify_rows_cb(&ex, |enc| {
            ex.encode_matmul_weight_buffers(enc, &x, rows, k, &gate, &a, false)?;
            ex.encode_matmul_weight_buffers(enc, &x, rows, k, &up, &b, false)?;
            assert!(ops::linear::projection::try_pair(
                &ex,
                enc,
                &x,
                LinearLayout::rhs_t(rows, k, n),
                [(&gate, &c), (&up, &d)]
            )?);
            Ok(())
        })?;
        assert_eq!(ex.linear_by_quant_shape_lhs_conversions() - before, 1);
        for (reference, shared) in [(&a, &c), (&b, &d)] {
            assert_eq!(
                read_u32_buffer(reference, rows * n)?,
                read_u32_buffer(shared, rows * n)?
            );
        }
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

/// Independent recurrent states and nonzero residuals for both arms.
/// Shadow copies cannot be read until the producing submission completes.
#[test]
#[ignore = "synthetic Metal DeltaNet state and shared expert replay"]
fn qwen_state_shadow_synthetic() -> Result<()> {
    ops::shadow::qwen_witness_policy()?;
    let mut ex = MetalExecutor::new()?;
    let hidden = 512;
    let layer = RowsExactLinear::new(&ex, hidden, 16, false)?;
    let norm = ex.buffer_from_slice(&varied_row(hidden, 17), "gain")?;
    let experts = (0..8)
        .map(|i| {
            Ok(GatedMlp::new(
                rows_exact_u4(hidden, hidden, 3 * i + 1)?,
                rows_exact_u4(hidden, hidden, 3 * i + 2)?,
                rows_exact_u4(hidden, hidden, 3 * i + 3)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let router = Linear::new_quantized(rows_exact_router_u8(8, hidden)?, None)?;
    let gate = Linear::new_quantized(test_affine_varied_u8_group(1, hidden, 64)?, None)?;
    let moe = ex.resolve_moe_shared_weights(&router, &experts, &experts[0], &gate)?;
    for &rows in ops::shadow::qwen_witness_rows() {
        let len = rows * hidden;
        let x = ex.buffer_from_slice(&rows_exact_lhs(rows, hidden, 7, 0.125), "x")?;
        let residual = ex.buffer_from_slice(&rows_exact_lhs(rows, hidden, 31, 0.25), "residual")?;
        let run = |ex: &MetalExecutor| {
            ops::shadow::capture(|| -> Result<_> {
                let state = layer.state(ex)?;
                let alloc = || ex.uncached_f32_buffer(len, "output");
                let (y, sum, z, out) = (alloc()?, alloc()?, alloc()?, alloc()?);
                let mut owned = Vec::new();
                run_verify_rows_cb(ex, |enc| {
                    if rows == 1 {
                        ex.encode_linear_attn_resident_dense_buffers(
                            enc,
                            &x,
                            Some((&norm, 1e-6)),
                            &y,
                            &layer.weights,
                            &state,
                            layer.spec,
                            layer.dims,
                        )?;
                    } else {
                        ex.encode_linear_attn_resident_dense_buffers_rows(
                            enc,
                            &x,
                            Some((&norm, 1e-6)),
                            &y,
                            rows,
                            &layer.weights,
                            &state,
                            None,
                            layer.spec,
                            layer.dims,
                            None,
                            #[cfg(feature = "devtools")]
                            None,
                        )?;
                    }
                    ex.encode_add_rms_norm_rows(
                        enc, &residual, &y, &norm, &sum, &z, rows, hidden, 1e-6,
                    )?;
                    ops::shadow::save(
                        ex,
                        enc,
                        &[("delta", &y, len), ("sum", &sum, len), ("norm", &z, len)],
                    )?;
                    ex.encode_moe_shared_buffers_verify_rows(
                        enc, &mut owned, &z, &sum, &out, rows, hidden, &moe, 4, false, None, None,
                    )
                })?;
                let output = read_u32_buffer(&out, len)?;
                assert!(output.iter().all(|v| f32::from_bits(*v).is_finite()));
                Ok((output, state.state_bits()?))
            })
        };
        ex.qwen_ops = Default::default();
        let old = run(&ex)?;
        assert!(old.visited.is_empty());
        for [linear, norm, scan, moe] in [
            [true, false, false, false],
            [false, true, false, false],
            [false, false, true, false],
            [false, false, false, true],
            [true; 4],
        ] {
            ex.qwen_ops = crate::runtime_flags::QwenOps {
                linear,
                norm,
                scan,
                moe,
                encode_ahead: false,
            };
            let new = run(&ex)?;
            for (enabled, name) in [(norm, "qwen_norm"), (scan, "qwen_scan"), (moe, "qwen_moe")] {
                assert_eq!(enabled, new.visited.contains(name), "{name} rows={rows}");
            }
            assert_eq!(old.words, new.words, "intermediates rows={rows}");
            assert_eq!(old.output.0, new.output.0, "residual rows={rows}");
            assert_eq!(old.output.1, new.output.1, "conv and SSM rows={rows}");
        }
    }
    Ok(())
}
