use super::*;
use crate::metal_backend::{ops::shadow::audio::floats, tests::audio_u6};

#[test]
#[ignore = "Metal GPU, synthetic u6 predictor and KV append"]
fn tts_predictor_synthetic() -> Result<()> {
    shadow::audio::replay("tts-synthetic", || {
        let mut ex = MetalExecutor::new()?;
        ex.tts_predictor_ops = crate::runtime_flags::AudioOps::resolve().predictor;
        let state = try_state()?.ok_or_else(|| InferError::Metal("missing device".into()))?;
        let norm = ex.cached_buffer_from_f32(&[1.; 512], "norm")?;
        let freq = create_rope_frequencies(state.device(), 10000., 128)?;
        let qkv = [
            audio_u6(&ex, 512, 64)?,
            audio_u6(&ex, 256, 128)?,
            audio_u6(&ex, 256, 192)?,
        ];
        let o = audio_u6(&ex, 512, 256)?;
        let gate = audio_u6(&ex, 512, 320)?;
        let up = audio_u6(&ex, 512, 384)?;
        let down = audio_u6(&ex, 512, 448)?;
        let weights = TtsCpLayerWeights {
            rope_frequencies: &freq,
            input_norm: &norm,
            qkv_proj: &qkv,
            q_norm: &norm,
            k_norm: &norm,
            o_proj: &o,
            post_norm: &norm,
            gate_proj: &gate,
            up_proj: &up,
            down_proj: &down,
        };
        let mut kv = state.full_attention_f32_for_test(3, 4, 2, 128)?;
        for position in 0..3 {
            let dims = FullAttnLayerDims {
                hidden: 512,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 128,
                attn_scalar: 128.,
                rope_dims: 128,
                rope_frequency_dim: 128,
                position,
                window_start: 0,
                eps: 1e-6,
                theta: 10000.,
                attn_output_gate: false,
            };
            let data = (0..512)
                .map(|i| pseudo(i + position * 512))
                .collect::<Vec<_>>();
            let input = lease_with(&state, &data)?;
            let output = lease_with(&state, &[-7.; 512])?;
            let mut owned = Vec::new();
            for reject in [true, false] {
                let cb = state.queue().new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                let guard = EncoderEndGuard::new(enc);
                let used = state.encode_tts_cp_layer(
                    &ex,
                    enc,
                    &mut owned,
                    &mut kv,
                    weights,
                    FullAttnLayerDims {
                        attn_output_gate: reject,
                        ..dims
                    },
                    input.tensor().buffer(),
                    output.tensor().buffer(),
                )?;
                guard.end();
                commit_and_wait(cb)?;
                assert_eq!(used, !reject);
                assert_eq!(kv.len(), position + usize::from(used));
                if reject {
                    assert_eq!(read_f32(output.tensor()), [-7.; 512]);
                }
            }
            let (k, v) = kv.read_rows(0, kv.len())?;
            floats(&format!("k {position}"), &k);
            floats(&format!("v {position}"), &v);
            floats(&format!("output {position}"), &read_f32(output.tensor()));
        }
        Ok(())
    })
}
