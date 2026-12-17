use super::*;

// Exact binary fractions survive the bf16 upload. Use absolute positions
// for the oracle and physically wrap only the GPU inputs.
fn sample(pos: usize, channel: usize, seed: usize) -> f32 {
    let x = pos * 317 + channel * 67 + pos * channel * 17 + seed;
    ((x % 251) as f32 - 125.0) / 128.0
}

fn reference(spec: OnlineAttentionSpec, pos: usize, q: &[f32]) -> Vec<f32> {
    let d = spec.head_dim;
    let mut out = Vec::with_capacity(q.len());
    for (i, query) in q.chunks_exact(d).enumerate() {
        let p = pos + i / spec.heads;
        let kv = i % spec.heads / (spec.heads / spec.kv_heads);
        let first = p.saturating_sub(spec.lookback.unwrap_or(p));
        let mut scores: Vec<_> = (first..=p)
            .map(|s| {
                let dot = query
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| f64::from(v) * f64::from(sample(s, kv * d + c, 31)))
                    .sum::<f64>();
                let score = dot * f64::from(spec.scale);
                match spec.softcap.map(f64::from) {
                    Some(cap) => cap * (score / cap).tanh(),
                    None => score,
                }
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        scores.iter_mut().for_each(|s| *s = (*s - max).exp());
        let sum: f64 = scores.iter().sum();
        out.extend((0..d).map(|c| {
            let acc: f64 = scores
                .iter()
                .enumerate()
                .map(|(j, &w)| w * f64::from(sample(first + j, kv * d + c, 109)))
                .sum();
            (acc / sum) as f32
        }));
    }
    out
}

fn check_online(
    executor: &MetalExecutor,
    spec: OnlineAttentionSpec,
    pos: usize,
    rows: usize,
) -> Result<()> {
    let width = spec.heads * spec.head_dim;
    let kv_width = spec.kv_heads * spec.head_dim;
    let q: Vec<_> = (0..rows * width)
        .map(|i| sample(pos + i / width, i % width, 7))
        .collect();
    let ring = |seed| {
        let mut data = vec![f32::NAN; spec.ring * kv_width];
        for p in (pos + rows).saturating_sub(spec.ring)..pos + rows {
            let start = p % spec.ring * kv_width;
            for c in 0..kv_width {
                data[start + c] = sample(p, c, seed);
            }
        }
        executor.buffer_from_f32_as_bf16(&data, "test KV ring")
    };
    let query = executor.buffer_from_f32(&q, "test query")?;
    let (keys, values) = (ring(31)?, ring(109)?);
    let context = executor.new_f32_buffer(q.len(), "test context")?;
    let op = OnlineAttention::new(executor, spec)?;
    let queue = executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let encoder = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(encoder);
    op.encode(encoder, pos, rows, &query, [&keys, &values], &context)?;
    guard.end();
    commit_and_wait(cb)?;
    let got = read_f32_buffer(&context, q.len())?;
    assert_close_eps(&got, &reference(spec, pos, &q), 3.0e-5);
    Ok(())
}

#[test]
fn online_attention_ring_window_and_softcap() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let spec = OnlineAttentionSpec {
        heads: 8,
        kv_heads: 2,
        head_dim: 128,
        ring: 13,
        lookback: Some(8),
        scale: 0.375,
        softcap: Some(0.75),
    };
    // Cross p=W, the first eviction, then wrap inside a full chunk.
    for pos in [0, 7, 11, 42] {
        check_online(&executor, spec, pos, 5)?;
    }
    check_online(
        &executor,
        OnlineAttentionSpec {
            lookback: Some(0),
            ..spec
        },
        12,
        5,
    )?;
    for softcap in [None, Some(0.75)] {
        check_online(
            &executor,
            OnlineAttentionSpec {
                lookback: None,
                softcap,
                ring: 68,
                head_dim: 16,
                ..spec
            },
            63,
            5,
        )?;
    }
    Ok(())
}

#[test]
fn online_attention_split_decode_matches_full_softmax() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    // One and two slices, non-SIMD D, both vector halves, then a ragged
    // second SIMD reduction and the 64-split cap at the profile length.
    for (window, head_dim) in [(63, 128), (64, 20), (128, 256), (2048, 128), (4096, 128)] {
        let spec = OnlineAttentionSpec {
            heads: 4,
            kv_heads: 1,
            head_dim,
            ring: window + 1,
            lookback: Some(window),
            scale: 0.125,
            softcap: Some(2.0),
        };
        check_online(&executor, spec, 3 * spec.ring + 9, 1)?;
    }
    Ok(())
}

#[test]
fn online_attention_differential_rounds_before_gating() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    let (rows, heads, kv, d) = (3, 8, 2, 16);
    let group = heads / kv;
    let width = (heads - kv) * d;
    let (stride, lambda, gate, bias) = (width + 11, 2, 7, -0.375);
    let context: Vec<_> = (0..rows * heads * d)
        .map(|i| sample(i / d, i % d, 17) * 1.013)
        .collect();
    let projection: Vec<_> = (0..rows * stride)
        .map(|i| sample(i / stride, i % stride, 83))
        .collect();
    let mut expected = Vec::new();
    for (ctx, proj) in context
        .chunks_exact(heads * d)
        .zip(projection.chunks_exact(stride))
    {
        for (g, chunk) in ctx.chunks_exact(group * d).enumerate() {
            let lam = 1.0 / (1.0 + (-proj[lambda + g]).exp());
            let (signal, noise) = chunk.split_at((group - 1) * d);
            for (j, &value) in signal.iter().enumerate() {
                let gv = proj[gate + g * signal.len() + j] + bias;
                let diff = bf16_round(value) - lam * bf16_round(noise[j % d]);
                expected.push(diff * (gv / (1.0 + (-gv).exp())));
            }
        }
    }
    let op = DifferentialOutput::new(&executor, [heads, kv, d], [stride, lambda, gate], bias)?;
    let ctx = executor.buffer_from_f32(&context, "test context")?;
    let proj = executor.buffer_from_f32(&projection, "test projection")?;
    let out = executor.new_f32_buffer(expected.len(), "test differential output")?;
    let queue = executor.device().new_command_queue();
    let cb = queue.new_command_buffer();
    let encoder = cb.new_compute_command_encoder();
    let guard = EncoderEndGuard::new(encoder);
    op.encode(encoder, rows, &ctx, &proj, &out)?;
    guard.end();
    commit_and_wait(cb)?;
    assert_close_eps(&read_f32_buffer(&out, expected.len())?, &expected, 1.0e-6);
    Ok(())
}
