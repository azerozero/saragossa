//! One committed greedy Qwen MoE step and one inert recording. The input
//! of every successor is a GPU index, so recording never reads a prediction.
use super::super::*;
use super::types::*;
use crate::decode_resident::KvCursor;
use crate::metal_backend::ops::encode_ahead;

/// Move only the host cursors. The encoder has already validated each
/// append against its capacity. No KV, convolution or SSM bytes move here.
fn cursor<'a>(
    published: &mut usize,
    full: impl Iterator<Item = KvCursor<'a>>,
    position: usize,
) -> Result<()> {
    for kv in full {
        kv.truncate(position)?;
    }
    *published = position;
    Ok(())
}

fn move_cursor(cache: &mut CausalDecoderCache, position: usize) -> Result<()> {
    let full = cache
        .layers
        .iter_mut()
        .filter_map(|layer| layer.full.as_mut().map(FullAttentionMetalState::cursor));
    cursor(&mut cache.position, full, position)
}

#[test]
fn cursor_restores_every_host_length_without_device() -> Result<()> {
    // Absolute position 11, including a bounded KV and an adopted prefix.
    // A failed layer can leave only some of the per-layer appends recorded.
    let mut published = 11;
    let mut lengths = [11, 6, 11];
    let initial = (published, lengths);
    let seek = |published: &mut usize, lengths: &mut [usize; 3], position| {
        let full = lengths
            .iter_mut()
            .zip([(0, 0), (5, 0), (0, 11)])
            .map(|(len, (base, floor))| KvCursor {
                len,
                base,
                floor,
                capacity: 16,
            });
        cursor(published, full, position)
    };
    for appended in 0..=lengths.len() {
        seek(&mut published, &mut lengths, 12)?;
        assert_eq!((published, lengths), (12, [12, 7, 12]));
        for len in &mut lengths[..appended] {
            *len += 1;
        }
        seek(&mut published, &mut lengths, initial.0)?;
        assert_eq!((published, lengths), initial);
    }
    assert!(seek(&mut published, &mut lengths, 10).is_err());
    assert_eq!(published, initial.0);
    seek(&mut published, &mut lengths, initial.0)?;
    assert_eq!((published, lengths), initial);
    Ok(())
}

fn greedy(options: &GenerationOptions, budget: usize) -> bool {
    budget >= 3
        && options.temperature <= f32::EPSILON
        && options.token_constraint.is_none()
        && options.stop_sequences.is_empty()
}

impl CausalDecoder {
    pub(super) fn qwen_moe_ahead_enabled(&self) -> bool {
        self.config.is_qwen
            && self.config.num_experts.is_some()
            && !self.config.parallel_moe
            && self
                .resident_metal()
                .is_some_and(|ex| ex.qwen_ops.encode_ahead)
    }

    pub(super) fn qwen_ahead_eligible(
        &self,
        cache: &CausalDecoderCache,
        options: &GenerationOptions,
        budget: usize,
    ) -> bool {
        self.qwen_moe_ahead_enabled()
            && greedy(options, budget)
            && !crate::metal_backend::resident_concurrent_enabled()
            && !crate::runtime_flags::commit_components_enabled()
            && !crate::runtime_flags::decode_profile_enabled()
            && crate::decoder::flags::oracle_dump_logits_topk().is_none()
            && cache.resident.as_ref().is_some_and(|a| {
                a.state.gpu_timer().is_none()
                    && a.index_ring.len() >= 2
                    && a.pipeline_hidden_ring.len() >= 2
                    && a.layers.iter().all(|l| {
                        matches!(
                            l,
                            ResidentLayerBuffers::FullMoe(_) | ResidentLayerBuffers::LinearMoe(_)
                        )
                    })
            })
            && cache
                .layers
                .iter()
                .filter_map(|l| l.full.as_ref())
                .all(|kv| kv.len() == cache.position)
    }

    fn record_qwen_token(
        &self,
        cache: &mut CausalDecoderCache,
        input: ResidentDecodeInput<'_>,
        position: usize,
        slot: usize,
    ) -> Result<ResidentDecodeInflight<false>> {
        let index = cache
            .resident
            .as_ref()
            .and_then(|a| a.index_ring.get(slot))
            .ok_or_else(|| InferError::Metal("missing Qwen index slot".into()))?
            .buffer()
            .clone();
        let published = cache.position;
        // NOTE: Restore every cursor even if a layer failed part-way through.
        // The exclusive cache borrow prevents publication during encoding.
        let result = metal::objc::rc::autoreleasepool(|| {
            move_cursor(cache, position)?;
            self.encode_resident_token::<false>(cache, input, Some(&index), Some(slot), None)
        });
        move_cursor(cache, published)?;
        result
    }

    pub(super) fn decode_qwen_ahead(
        &self,
        cache: &mut CausalDecoderCache,
        first: usize,
        budget: usize,
        options: &GenerationOptions,
    ) -> Result<ResidentPipelineOutput> {
        let mut tokens = Vec::with_capacity(budget);
        let mut submitted = 0;
        let start = Instant::now();
        if !options.stop_token_ids.contains(&first) {
            tokens.push(first);
            let mut current = self.record_qwen_token(
                cache,
                ResidentDecodeInput::CpuToken(first),
                cache.position,
                0,
            )?;
            loop {
                let end = cache
                    .position
                    .checked_add(1)
                    .ok_or_else(|| InferError::Dimension("Qwen position overflow".into()))?;
                let need_next = tokens.len() + 1 < budget;
                let next = encode_ahead::submit_one(&current.command_buffer, || {
                    need_next.then(|| {
                        #[cfg(test)]
                        crate::metal_backend::ops::shadow::visit("qwen_ahead");
                        self.record_qwen_token(
                            cache,
                            ResidentDecodeInput::GpuIndex(&current.index),
                            end,
                            (submitted + 1) % 2,
                        )
                    })
                })?;
                submitted += 1;
                move_cursor(cache, end)?;
                let token = crate::metal_backend::read_u32_buffer(&current.index, 1)?
                    .first()
                    .copied()
                    .ok_or_else(|| InferError::Metal("missing Qwen token".into()))?
                    as usize;
                if options.stop_token_ids.contains(&token) {
                    break;
                }
                tokens.push(token);
                let Some(next) = next else { break };
                current = next?;
            }
        }
        Ok(ResidentPipelineOutput {
            tokens,
            decode: start.elapsed(),
            decode_tokens: submitted,
            drained: false,
        })
    }
}

#[test]
fn qwen_ahead_keeps_sampling_and_short_requests_on_their_driver() {
    let mut options = GenerationOptions::default();
    assert!(!greedy(&options, 2));
    assert!(greedy(&options, 3));
    options.stop_token_ids.push(1);
    assert!(greedy(&options, 3));
    options.temperature = 0.1;
    assert!(!greedy(&options, 3));
    options.temperature = 0.0;
    options.stop_sequences.push(vec![1, 2]);
    assert!(!greedy(&options, 3));
}

/// Compare valid storage after a ring wrap, early stop and refused second
/// submission. The continuation also reads the real recurrent state.
#[cfg(all(test, feature = "devtools"))]
#[test]
#[ignore = "requires a real Qwen MoE model and Metal"]
fn qwen_ahead_wrap_stop_and_rejection_real() -> Result<()> {
    crate::metal_backend::ops::shadow::qwen_witness_policy()?;
    let dir = crate::runtime_flags::env_var_os("SARAGOSSA_RUST_MTP_VERIFIER_TEST_MODEL")
        .ok_or_else(|| InferError::Config("missing Qwen MoE target".into()))?;
    let assets = crate::ModelAssets::load_local(std::path::Path::new(&dir))?;
    let model = crate::load_causal_decoder(&assets)?.with_metal_runtime()?;
    let prompt: Vec<_> = (0..33).map(|i| 7 + i * 31).collect();
    check_ahead(&model, &prompt)
}

#[cfg(all(test, feature = "devtools"))]
mod fixture;

#[cfg(all(test, feature = "devtools"))]
#[test]
#[ignore = "synthetic hybrid Qwen MoE requires Metal"]
fn qwen_ahead_wrap_stop_and_rejection_synthetic() -> Result<()> {
    let model = fixture::hybrid_moe()?.with_metal_runtime()?;
    let prompt: Vec<_> = (0..33).map(|i| (7 + i * 31) % 97).collect();
    fixture::with_resident_prefill(|| check_ahead(&model, &prompt))
}

#[cfg(all(test, feature = "devtools"))]
fn check_ahead(model: &CausalDecoder, prompt: &[usize]) -> Result<()> {
    use crate::metal_backend::ops::shadow;
    fn snapshot(cache: &CausalDecoderCache) -> Result<Vec<u32>> {
        let mut words = Vec::new();
        for layer in &cache.layers {
            if let Some(kv) = &layer.full {
                assert_eq!(kv.len(), cache.position);
                let (k, v) = kv.read_rows(0, kv.len())?;
                words.extend(k.into_iter().chain(v).map(f32::to_bits));
            } else if let Some(linear) = layer.linear.metal_state() {
                words.extend(linear.state_bits()?);
            } else {
                return Err(InferError::Metal("missing Qwen state".into()));
            }
        }
        assert!(!words.is_empty());
        Ok(words)
    }
    let options = GenerationOptions::default();
    let fresh = || {
        model
            .resident_reference_start(prompt, 16, false)
            .map(|(cache, _)| cache)
    };
    let mut reference = fresh()?;
    assert!(model.qwen_ahead_eligible(&reference, &options, 10));
    let first = 31;
    let original = model
        .decode_tokens_resident_pipelined_until(
            &mut reference,
            first,
            10,
            &options,
            &mut DeterministicSampler::new(7),
            |_| false,
        )?
        .ok_or_else(|| InferError::Metal("missing reference".into()))?;
    assert_eq!(original.tokens.len(), 10);
    let run = |cache: &mut CausalDecoderCache, opts: &GenerationOptions| {
        model
            .decode_tokens_resident_pipelined(
                cache,
                first,
                10,
                opts,
                &mut DeterministicSampler::new(7),
            )?
            .ok_or_else(|| InferError::Metal("missing pipeline".into()))
    };
    let mut cache = fresh()?;
    // Discard a recording at a future position. Its slot and logical
    // cursors must be reusable, even after a later layer refuses an append.
    let before = snapshot(&cache)?;
    let base = cache.position;
    drop(model.record_qwen_token(&mut cache, ResidentDecodeInput::CpuToken(17), base + 1, 1)?);
    assert_eq!(cache.position, base);
    assert!(snapshot(&cache)? == before);
    let capacity = cache
        .layers
        .iter()
        .find_map(|l| l.full.as_ref())
        .expect("invariant: full attention")
        .capacity();
    assert!(matches!(
        model.record_qwen_token(&mut cache, ResidentDecodeInput::CpuToken(17), capacity, 0),
        Err(InferError::Dimension(message)) if message.contains("resident KV append: capacity")
    ));
    assert_eq!(cache.position, base);
    assert!(snapshot(&cache)? == before);
    let trace = shadow::capture_routes(|| run(&mut cache, &options))?;
    assert!(trace.visited.contains("qwen_ahead"));
    let ops = crate::runtime_flags::QwenOps::resolve();
    for (enabled, route) in [
        (ops.linear, "qwen_resident"),
        (ops.norm, "qwen_norm"),
        (ops.scan, "qwen_scan"),
        (ops.moe, "qwen_moe"),
    ] {
        assert_eq!(trace.visited.contains(route), enabled, "{route}");
    }
    assert_eq!(trace.output.tokens, original.tokens);
    assert_eq!(trace.output.decode_tokens, 9);
    assert_eq!(cache.position, prompt.len() + 9);
    assert!(snapshot(&cache)? == snapshot(&reference)?);
    let continuation = |cache: &mut CausalDecoderCache| -> Result<_> {
        Ok(model
            .resident_reference_step(cache, 42)?
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>())
    };
    assert_eq!(continuation(&mut cache)?, continuation(&mut reference)?);
    drop((cache, reference));

    let mut one = fresh()?;
    let stop = model.decode_token_resident(&mut one, first)?;
    assert_ne!(stop, first, "fixture must reach a successor");
    let expected = snapshot(&one)?;
    let logits = continuation(&mut one)?;
    drop(one);
    for reject in [false, true] {
        let mut cache = fresh()?;
        if reject {
            let result =
                crate::thermal_guard::reject_after_for_test(1, || run(&mut cache, &options));
            assert!(matches!(result, Err(InferError::ThermalPaused)));
        } else {
            let opts = GenerationOptions {
                stop_token_ids: vec![stop],
                ..Default::default()
            };
            let stopped = run(&mut cache, &opts)?;
            assert_eq!(stopped.tokens, [first]);
            assert_eq!(stopped.decode_tokens, 1);
        }
        assert_eq!(cache.position, prompt.len() + 1);
        assert!(snapshot(&cache)? == expected);
        assert_eq!(continuation(&mut cache)?, logits);
    }
    Ok(())
}
