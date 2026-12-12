//! Contracts of the MTP loop without a GPU device or external weights.

use super::*;

fn model() -> Result<CausalDecoder> {
    let mut model = CausalDecoder::from_tensors(test_weights(), CausalDecoderConfig::default())?;
    let layer = &model.layers[0];
    let AttentionBlock::Full(attention) = &layer.attention else {
        return Err(InferError::Config(
            "MTP fixture without full attention".into(),
        ));
    };
    let projection = || Linear::new(identity2()?, None);
    model.mtp = Some(MtpHead {
        pre_fc_norm_embedding: layer.input_norm.clone(),
        pre_fc_norm_hidden: model.final_norm.clone(),
        fc: Linear::new(
            Tensor::from_vec(vec![2, 4], vec![-0.7, 0.3, 0.8, -0.2, 0.4, -0.9, 0.1, 0.6])?,
            None,
        )?,
        layer: MtpLayer {
            input_norm: layer.input_norm.clone(),
            attention: attention.as_ref().clone(),
            post_attention_norm: model.final_norm.clone(),
            mlp: FeedForward::Dense(Box::new(GatedMlp::new(
                projection()?,
                projection()?,
                projection()?,
            ))),
        },
        norm: model.final_norm.clone(),
    });
    Ok(model)
}

#[test]
fn mtp_cpu_greedy_depths_budgets_and_rejections_match_ar() -> Result<()> {
    let model = model()?;
    let options = GenerationOptions::default();
    let mut accepted = 0;
    let mut rejected = 0;
    for prompt in [&[0][..], &[1][..], &[0, 1, 2][..]] {
        for budget in [0, 1, 2, 3, 9] {
            let ar = model.generate_greedy_cached_with_options(prompt, budget, &options)?;
            for depth in [1, 2, 4, 16] {
                model.clear_prefix_cache();
                let mut seen = Vec::new();
                let output =
                    model.generate_greedy_mtp_core(prompt, budget, &options, depth, |token| {
                        seen.push(token);
                        true
                    })?;
                assert_eq!(
                    output.tokens, ar,
                    "prompt={prompt:?}, budget={budget}, D{depth}"
                );
                assert_eq!(seen, output.tokens, "streaming duplicated or incomplete");
                assert_eq!(
                    output.stats.proposed,
                    output.stats.accepted + output.stats.rejected
                );
                assert_eq!(
                    output.stats.proposed,
                    output.stats.proposed_by_position.iter().sum::<usize>()
                );
                assert_eq!(
                    output.stats.accepted,
                    output.stats.accepted_by_position.iter().sum::<usize>()
                );
                accepted += output.stats.accepted;
                rejected += output.stats.rejected;
            }
        }
    }
    assert!(accepted > 0, "fixture without acceptance");
    assert!(rejected > 0, "fixture without rejection");
    Ok(())
}

#[test]
fn mtp_cpu_cancellation_and_stop_sequences_match_the_stream() -> Result<()> {
    let model = model()?;
    let prompt = [0, 1, 2];
    let options = GenerationOptions::default();
    let ar = model.generate_greedy_cached_with_options(&prompt, 12, &options)?;
    for depth in [1, 2, 4] {
        for cancel_at in [1, 2, 3, 7, 12] {
            model.clear_prefix_cache();
            let mut seen = Vec::new();
            let out = model.generate_greedy_mtp_core(&prompt, 12, &options, depth, |token| {
                seen.push(token);
                seen.len() < cancel_at
            })?;
            assert_eq!(seen, ar[..cancel_at]);
            assert_eq!(out.tokens, seen);
        }
        for stop in [vec![ar[0]], ar[..2].to_vec(), ar[..3].to_vec()] {
            let stopped = GenerationOptions {
                stop_sequences: vec![stop],
                ..options.clone()
            };
            let expected = model.generate_greedy_cached_with_options(&prompt, 12, &stopped)?;
            model.clear_prefix_cache();
            let mut seen = Vec::new();
            let out = model.generate_greedy_mtp_core(&prompt, 12, &stopped, depth, |token| {
                seen.push(token);
                true
            })?;
            assert_eq!(out.tokens, expected);
            assert_eq!(seen, out.tokens);
        }
        let eos = GenerationOptions {
            stop_token_ids: vec![ar[0]],
            ..options.clone()
        };
        let out = model.generate_greedy_mtp_core(&prompt, 12, &eos, depth, |_| {
            panic!("an EOS must not be streamed")
        })?;
        assert!(out.tokens.is_empty());
    }
    Ok(())
}

#[test]
fn mtp_cpu_sampling_replay_and_prefix_reuse() -> Result<()> {
    let model = model()?;
    let prompt = [0, 1, 2];
    for (top_k, top_p) in [(0, 1.0), (2, 0.8)] {
        for seed in [1, 42] {
            let options = GenerationOptions {
                temperature: 0.8,
                top_k,
                top_p,
                seed,
                ..Default::default()
            };
            for depth in [1, 2, 4] {
                model.clear_prefix_cache();
                let first =
                    model.generate_greedy_mtp_core(&prompt, 12, &options, depth, |_| true)?;
                let mut seen = Vec::new();
                let second =
                    model.generate_greedy_mtp_core(&prompt, 12, &options, depth, |token| {
                        seen.push(token);
                        true
                    })?;
                assert_eq!(first.tokens, second.tokens);
                assert_eq!(seen, second.tokens);
                assert_eq!(second.stats.reused_prefix_tokens, prompt.len());
                let mut stats = first.stats.clone();
                stats.reused_prefix_tokens = second.stats.reused_prefix_tokens;
                assert_eq!(stats, second.stats);
                eprintln!("MTP_GOLDEN k={top_k} p={top_p} seed={seed} depth={depth} tokens={:?} stats={:?}", first.tokens, first.stats);
                for cancel_at in [1, 2, 7] {
                    let mut seen = Vec::new();
                    let cancelled =
                        model.generate_greedy_mtp_core(&prompt, 12, &options, depth, |token| {
                            seen.push(token);
                            seen.len() < cancel_at
                        })?;
                    assert_eq!(cancelled.tokens, first.tokens[..cancel_at]);
                    assert_eq!(seen, cancelled.tokens);
                }
            }
        }
    }
    Ok(())
}

/// Snapshots taken on a7ecf8b before extraction: draw order and
/// counters of the CPU path, with the default runtime flags.
#[cfg(not(gpu_metal))]
#[test]
fn mtp_cpu_sampled_baseline_tokens_and_stats() -> Result<()> {
    let cases = [
        (
            0,
            1.0,
            1,
            1,
            [2, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0],
            [9, 3, 6, 11, 0],
        ),
        (
            0,
            1.0,
            1,
            2,
            [2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0],
            [9, 7, 2, 11, 1],
        ),
        (
            0,
            1.0,
            1,
            4,
            [2, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0],
            [8, 4, 4, 11, 2],
        ),
        (
            2,
            0.8,
            42,
            2,
            [0, 2, 2, 2, 0, 0, 2, 0, 2, 2, 2, 2],
            [8, 5, 3, 11, 0],
        ),
    ];
    for (top_k, top_p, seed, depth, tokens, counters) in cases {
        let model = model()?;
        let options = GenerationOptions {
            temperature: 0.8,
            top_k,
            top_p,
            seed,
            ..Default::default()
        };
        let out = model.generate_greedy_mtp_core(&[0, 1, 2], 12, &options, depth, |_| true)?;
        assert_eq!(out.tokens, tokens);
        let stats = out.stats;
        assert_eq!(
            [
                stats.proposed,
                stats.accepted,
                stats.rejected,
                stats.verifications,
                stats.rollbacks
            ],
            counters
        );
    }
    Ok(())
}

#[test]
fn mtp_cpu_reentrant_callback_and_invalid_requests() -> Result<()> {
    let model = model()?;
    let options = GenerationOptions::default();
    let expected = model.generate_greedy_cached_with_options(&[0, 1, 2], 8, &options)?;
    let mut nested = Vec::new();
    let out = model.generate_greedy_mtp_core(&[0, 1, 2], 8, &options, 2, |_| {
        nested.push(model.generate_greedy_cached_with_options(&[1], 2, &options));
        true
    })?;
    assert_eq!(out.tokens, expected);
    assert_eq!(nested.len(), 8);
    for result in nested {
        assert_eq!(result?, vec![2, 2]);
    }
    assert!(model
        .generate_greedy_mtp_core(&[], 0, &options, 1, |_| true)
        .is_err());
    assert!(model
        .generate_greedy_mtp_core(&[0], 0, &options, 0, |_| true)
        .is_err());
    let without_head = CausalDecoder::from_tensors(test_weights(), CausalDecoderConfig::default())?;
    assert!(without_head
        .generate_greedy_mtp_core(&[0], 0, &options, 1, |_| true)
        .is_err());
    Ok(())
}
