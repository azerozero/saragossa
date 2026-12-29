use super::*;
use ops::shadow::audio;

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
