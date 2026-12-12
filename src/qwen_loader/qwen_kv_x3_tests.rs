//! Real-model oracle for the dense Qwen 27B k/v served by the NA u4 bf16×3 GEMM.

use super::flint_tests::{
    argmax, centered_max_gap, synthetic_long_prompt, MAX_GAP_MLX_BF16, MEAN_GAP_MLX_BF16,
};
use super::*;

/// k/v 5120→1024 of the Qwen 27B prefill at bf16×3 against the f32 qmv of the
/// 2048 floor, on the real model (`SARAGOSSA_QWEN27B_MODEL_DIR`). For each
/// length in `SARAGOSSA_QWEN_KV_X3_LENS` (4096,16384,32000 by default),
/// text from `SARAGOSSA_QWEN_KV_X3_PROMPT` or synthetic, then
/// `SARAGOSSA_QWEN_KV_X3_STEPS` greedy tokens (128 by default). The logits
/// drift is tracked at each step along the qmv continuation. A greedy
/// divergence is reported with its margin and the noise of qmv
/// against itself (prefill chunks half the size; bit-identical
/// on Qwen, so it locates nothing). Only the wide drift guard and the
/// counter proof (bf16×3 served, off under a forced floor) make the
/// test fail: this is not a quality budget.
#[test]
#[ignore = "real Qwen 27B 4-bit weights (≈15 GB) required; drift measurement, not a gate"]
fn qwen27b_kv_nax_x3_greedy_matches_qmv() {
    let Some(model_dir) = std::env::var_os("SARAGOSSA_QWEN27B_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("Qwen k/v x3 test skipped: set SARAGOSSA_QWEN27B_MODEL_DIR");
        return;
    };
    // The prefix cache would return the first run's state to the second run: both
    // greedy runs would share the qmv K/V and be identical by construction.
    assert!(
        !crate::runtime_flags::prefix_cache_enabled(),
        "run with SARAGOSSA_RUST_PREFIX_CACHE=0"
    );
    assert!(
        crate::runtime_flags::qwen_kv_nax_x3_enabled(),
        "SARAGOSSA_RUST_QWEN_KV_NAX_X3=0: nothing to compare"
    );
    let steps = std::env::var("SARAGOSSA_QWEN_KV_X3_STEPS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(128);
    let lens = std::env::var("SARAGOSSA_QWEN_KV_X3_LENS")
        .unwrap_or_else(|_| "4096,16384,32000".into())
        .split(',')
        .map(|value| value.trim().parse::<usize>().expect("invariant: length"))
        .collect::<Vec<_>>();
    let assets = ModelAssets::load_local(&model_dir).expect("invariant: assets Qwen 27B");
    let text = std::env::var_os("SARAGOSSA_QWEN_KV_X3_PROMPT")
        .map(|path| std::fs::read_to_string(path).expect("invariant: prompt readable"));
    let executor = crate::MetalExecutor::new().expect("invariant: Metal device");
    let model = crate::load_causal_decoder_for_metal(&assets, &executor)
        .expect("invariant: Qwen 27B loadable on Metal")
        .with_metal_executor(executor)
        .expect("invariant: Metal runtime attached");
    let target = crate::runtime_flags::prefill_resident_chunk_tokens();
    // `None`: executor path (k/v at bf16×3); `Some(2048)`: forced floor,
    // k/v at qmv f32.
    let with_floor = |floor: Option<usize>, run: &mut dyn FnMut()| {
        let before = crate::metal_backend::qmm_na_u4_x3_dispatches_for_test();
        match floor {
            Some(min_dim) => crate::metal_backend::with_qmm_na_u4_min_dim_override(min_dim, run),
            None => run(),
        }
        let dispatched = crate::metal_backend::qmm_na_u4_x3_dispatches_for_test() - before;
        match floor {
            Some(_) => assert_eq!(dispatched, 0, "bf16×3 dispatched under a forced floor"),
            None => assert!(dispatched > 0, "bf16×3 never dispatched"),
        }
        dispatched
    };
    for len in lens {
        let prompt = match &text {
            Some(text) => {
                let ids = assets
                    .tokenizer
                    .encode(text)
                    .expect("invariant: tokenization");
                assert!(ids.len() >= len, "prompt of {} tokens < {len}", ids.len());
                ids[..len].iter().map(|&id| id as usize).collect::<Vec<_>>()
            }
            None => synthetic_long_prompt(&assets, len),
        };
        let greedy = |floor: Option<usize>| {
            let mut tokens = Vec::new();
            let dispatched = with_floor(floor, &mut || {
                let output = model
                    .generate_greedy_timed_with_options(
                        &prompt,
                        steps,
                        &crate::GenerationOptions::default(),
                    )
                    .expect("invariant: resident generation");
                println!(
                    "{len} tokens, floor {floor:?}: prefill {:.1?}, start {:?}",
                    output.timings.prefill,
                    &output.tokens[..output.tokens.len().min(8)]
                );
                tokens = output.tokens;
            });
            (tokens, dispatched)
        };
        // Logits of the last prompt row then of each forced step: row
        // `i` predicts token `i` of the continuation.
        let forced_rows = |floor: Option<usize>, forced: &[usize]| {
            let mut rows = Vec::new();
            with_floor(floor, &mut || {
                let hidden = model
                    .prefill_hidden_for_test(&prompt, Some(target))
                    .expect("invariant: resident prefill")
                    .expect("invariant: resident Metal prefill expected for Qwen 27B");
                rows = model
                    .logits_of_hidden_rows_for_test(&hidden, &[len - 1])
                    .expect("invariant: prefill logits");
                drop(hidden);
                rows.extend(
                    model
                        .resident_forced_logits_for_test(&prompt, forced, false)
                        .expect("invariant: resident logits"),
                );
            });
            rows
        };
        let (qmv_tokens, _) = greedy(Some(2048));
        let (x3_tokens, dispatched) = greedy(None);
        assert_eq!(qmv_tokens.len(), steps, "qmv greedy cut short");
        assert_eq!(x3_tokens.len(), steps, "x3 greedy cut short");
        let forced = &qmv_tokens[..steps - 1];
        let qmv_rows = forced_rows(Some(2048), forced);
        let x3_rows = forced_rows(None, forced);
        let (mut max, mut mean, mut argmax_ok) = (0.0_f32, 0.0_f32, 0_usize);
        let mut step_gaps = Vec::with_capacity(qmv_rows.len());
        for (step, (x3, qmv)) in x3_rows.iter().zip(&qmv_rows).enumerate() {
            // `f32::max` ignores NaN: an invalid row would pass for a zero
            // gap in the reductions below.
            assert!(
                x3.iter().chain(qmv).all(|value| value.is_finite()),
                "non-finite logits at step {step}"
            );
            let width = qmv.len() as f32;
            let shift = x3.iter().zip(qmv).map(|(a, b)| a - b).sum::<f32>() / width;
            let centered = x3.iter().zip(qmv).map(|(a, b)| (a - b - shift).abs());
            let row_max = centered.clone().fold(0.0_f32, f32::max);
            max = max.max(row_max);
            mean = mean.max(centered.sum::<f32>() / width);
            argmax_ok += usize::from(argmax(x3) == argmax(qmv));
            step_gaps.push(row_max);
        }
        let half = (target / 2).max(512);
        let mut qmv_half = Vec::new();
        with_floor(Some(2048), &mut || {
            let hidden = model
                .prefill_hidden_for_test(&prompt, Some(half))
                .expect("invariant: resident prefill")
                .expect("invariant: resident Metal prefill expected for Qwen 27B");
            qmv_half = model
                .logits_of_hidden_rows_for_test(&hidden, &[len - 1])
                .expect("invariant: prefill logits")
                .remove(0);
        });
        let noise = centered_max_gap(&qmv_half, &qmv_rows[0]);
        println!(
            "{len} tokens: {dispatched} x3 dispatches; x3 vs qmv drift over {} forced steps: \
             max {max:.4}, worst mean {mean:.5}, argmax {argmax_ok}/{}; qmv noise at step 0 \
             (chunks {target} vs {half}): max {noise:.5}, argmax {:?} / {:?}",
            qmv_rows.len(),
            qmv_rows.len(),
            argmax(&qmv_rows[0]),
            argmax(&qmv_half)
        );
        match qmv_tokens.iter().zip(&x3_tokens).position(|(a, b)| a != b) {
            None => println!("{len} tokens: greedy {steps} tokens identical x3/qmv"),
            Some(step) => {
                let row = &qmv_rows[step];
                println!(
                    "{len} tokens: first divergence at step {step}: qmv {} / x3 {}, \
                     qmv margin {:.5}, step drift {:.5}",
                    qmv_tokens[step],
                    x3_tokens[step],
                    row[qmv_tokens[step]] - row[x3_tokens[step]],
                    step_gaps[step]
                );
            }
        }
        // NOTE: Thresholds 17 / 2.6 inherited from the flint oracle (mlx bf16 against
        // f32): a wide guard against broken output, not a Qwen quality
        // budget. Quality validation of the ON default is the long-context
        // serve ON/OFF integrity matrix, outside this test.
        assert!(max < MAX_GAP_MLX_BF16, "max gap {max} ≥ {MAX_GAP_MLX_BF16}");
        assert!(
            mean < MEAN_GAP_MLX_BF16,
            "mean gap {mean} ≥ {MEAN_GAP_MLX_BF16}"
        );
    }
}
