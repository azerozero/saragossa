use super::*;
use ops::shadow::audio;

#[test]
#[ignore = "Metal GPU, synthetic Whisper NA expansion"]
fn whisper_na_fc1_synthetic() -> Result<()> {
    check_na_projection(64, 256)
}

#[test]
#[ignore = "Metal GPU, synthetic Whisper NA contraction"]
fn whisper_na_fc2_synthetic() -> Result<()> {
    check_na_projection(256, 64)
}

fn check_na_projection(k: usize, n: usize) -> Result<()> {
    let m = 65;
    let mut ex = MetalExecutor::new()?;
    let native = ex.na_gemm_bf16.is_some();
    if !native {
        install_test_gemm(&mut ex)?;
    }
    let mut rng = crate::sampling::DeterministicSampler::new(0x9_a0d1);
    let mut dense = |len| {
        (0..len)
            .map(|_| 2. * rng.next_unit_f32() - 1.)
            .collect::<Vec<_>>()
    };
    let x = dense(m * k);
    let w = Tensor::from_vec(vec![n, k], dense(n * k))?;
    let lhs = ex.buffer_from_slice(&x, "lhs")?;
    let bf16 = ex.buffer_from_f32_as_bf16(&x, "lhs_bf16")?;
    let proj = WhisperResidentProj {
        weight: None,
        weight_na: Some(ex.cached_rhs_t_bf16(&w)?),
        weight_bf16: None,
        bias: None,
    };
    let run = |shared| -> Result<_> {
        let out = ex.buffer_from_slice(&vec![f32::NAN; m * n], "out")?;
        let trace = ops::shadow::capture(|| {
            let cb = ex.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let guard = EncoderEndGuard::new(enc);
            ex.encode_proj_gemm(
                enc,
                WhisperGemm { na: true, shared },
                &lhs,
                &bf16,
                &proj,
                &out,
                m,
                n,
                k,
            )?;
            guard.end();
            commit_and_wait(cb)
        })?;
        assert!(trace.visited.contains("gemm_na"));
        assert_eq!(trace.visited.contains("shared_whisper"), shared);
        read_f32_buffer(&out, m * n)
    };
    let control = run(false)?;
    let shared = run(true)?;
    // Both arms use the loader's transposed bf16 buffer. Independently
    // check its orientation against the original [N,K] rows.
    let rounded = |data: &[f32]| {
        buffers::f32_slice_to_bf16(data)
            .into_iter()
            .map(|v| f32::from_bits(u32::from(v) << 16))
            .collect::<Vec<_>>()
    };
    let x = rounded(&x);
    let w = rounded(w.data());
    for (i, (&a, &b)) in control.iter().zip(&shared).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "NA output {i}");
        let row = &x[(i / n) * k..][..k];
        let col = &w[(i % n) * k..][..k];
        let expected = row.iter().zip(col).map(|(x, w)| x * w).sum::<f32>();
        assert!(
            (a - expected).abs() < 1e-3,
            "NA output {i}: {a} vs {expected}"
        );
    }
    eprintln!("ops9-na native={native} m={m} k={k} n={n}");
    Ok(())
}

// macOS 15 CI lacks metal_tensor. Exercise the real GemmNa selector, spans,
// argument bindings and 64x32 grid there with a scalar Metal implementation.
// Never mask a missing native pipeline when the SDK supports the header.
fn install_test_gemm(ex: &mut MetalExecutor) -> Result<()> {
    let probe = "#include <metal_tensor>\nkernel void probe() {}\n";
    assert!(compile_library(&ex.device, probe, true, "metal_tensor").is_err());
    let source = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void test_gemm(device const ushort *a [[buffer(0)]],
                              device const ushort *b [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              constant uint3 &mnk [[buffer(3)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]],
                              uint2 size [[threads_per_threadgroup]]) {
            for (uint i = lane; i < 64 * 32; i += size.x) {
                uint r = tile.x * 64 + i / 32, c = tile.y * 32 + i % 32;
                if (r >= mnk.x || c >= mnk.y) continue;
                float sum = 0;
                for (uint j = 0; j < mnk.z; ++j)
                    sum += as_type<float>(uint(a[r * mnk.z + j]) << 16)
                         * as_type<float>(uint(b[j * mnk.y + c]) << 16);
                out[r * mnk.y + c] = sum;
            }
        }
    "#;
    let lib = compile_library(&ex.device, source, false, "test_gemm")?;
    ex.na_gemm_bf16 = Some(pipeline(&lib, &ex.device, "test_gemm")?);
    Ok(())
}

/// Exact powers of two make the oracle independent of reduction order.
#[test]
#[ignore = "Metal GPU, synthetic dense projections"]
fn whisper_projection_synthetic() -> Result<()> {
    check_projection_rows("whisper-synthetic", &[1, 2, 8, 31, 32, 33])
}

#[test]
#[ignore = "Metal GPU, synthetic dense projections across block boundaries"]
fn whisper_projection_edges_synthetic() -> Result<()> {
    check_projection_rows(
        "whisper-edges-synthetic",
        &[255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049],
    )
}

fn check_projection_rows(family: &str, sizes: &[usize]) -> Result<()> {
    audio::replay(family, || {
        let ex = MetalExecutor::new()?;
        let d = 64;
        let w = (0..d * d)
            .map(|i| if i % d == (i / d + 3) % d { 0.5 } else { 0.0 })
            .collect::<Vec<_>>();
        let bias = (0..d).map(|i| (i + 1) as f32 / 128.).collect::<Vec<_>>();
        let proj = WhisperResidentProj {
            weight: Some(ex.buffer_from_slice(&w, "weight")?),
            weight_na: None,
            weight_bf16: Some(ex.buffer_from_f32_as_bf16(&w, "bf16")?),
            bias: Some(ex.buffer_from_slice(&bias, "bias")?),
        };
        for &rows in sizes {
            let data = (0..rows * d)
                .map(|i| (1 + i % 97) as f32 / 16.)
                .collect::<Vec<_>>();
            let lhs = ex.buffer_from_slice(&data, "lhs")?;
            let out = ex.uncached_f32_buffer(data.len(), "out")?;
            let kv = ex.buffer_from_slice(&vec![-7.0_f32; 3 * d], "kv")?;
            let ffn = ex.uncached_f32_buffer(d, "ffn")?;
            let cb = ex.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            let guard = EncoderEndGuard::new(enc);
            ex.encode_proj_gemm(
                enc,
                WhisperGemm {
                    na: false,
                    shared: AudioOps::resolve().whisper,
                },
                &lhs,
                &lhs,
                &proj,
                &out,
                rows,
                d,
                d,
            )?;
            ex.encode_proj_bias(enc, &out, proj.bias.as_ref(), rows, d)?;
            let offset = byte_len::<f32>(d)?;
            ex.encode_decode_attn_qmv(enc, &lhs, &proj, &kv, offset, d, d)?;
            ex.encode_decode_ffn_qmv(enc, &lhs, &proj, &ffn, d, d)?;
            guard.end();
            commit_and_wait(cb)?;
            let got = read_f32_buffer(&out, rows * d)?;
            let key = read_f32_buffer(&kv, 3 * d)?;
            let ff = read_f32_buffer(&ffn, d)?;
            let expected = |i: usize| data[(i / d) * d + (i + 3) % d] * 0.5;
            for (i, &value) in got.iter().enumerate() {
                assert_eq!(value.to_bits(), (expected(i) + bias[i % d]).to_bits());
            }
            for i in 0..d {
                assert_eq!([key[i], key[2 * d + i]], [-7.0; 2]);
                assert_eq!(key[d + i].to_bits(), expected(i).to_bits());
                assert_eq!(ff[i].to_bits(), expected(i).to_bits());
            }
            audio::floats(&format!("gemm {rows}"), &got);
            audio::floats(&format!("kv {rows}"), &key);
            audio::floats(&format!("ffn {rows}"), &ff);
        }
        Ok(())
    })
}
